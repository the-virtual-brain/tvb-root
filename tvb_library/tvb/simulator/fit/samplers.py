# -*- coding: utf-8 -*-
"""Bayesian posterior sampling for :mod:`tvb.simulator.fit`: Stan Pathfinder, Laplace, and NUTS HMC."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
from scipy import sparse as sp_sparse

from ._ext import _cpp
from .inference_bridge import InferencePrior
from .params import Identity, Log, SigmoidBox, Simplex, Softplus, SoftplusSigma
from .priors import (
    BasePrior,
    GaussianPrior,
    GraphLaplacianPrior,
    LaplacePrior,
    RegularizedHorseshoePrior,
)
from .problem import FitProblem, _is_builtin_cpp_target
from .result import LaplaceResult, NutsResult, PathfinderResult
from .shooting import ShootingProblem

_ir = _cpp.ir
_fit = _cpp.fit

_BUILTIN_SCALAR_BIJECTOR_TYPES = (Identity, Log, Softplus, SigmoidBox, SoftplusSigma)

_BW_PARAM_DEFAULTS = np.array(
    [0.65, 0.41, 0.98, 0.32, 0.4, 0.5, 40.3, 25.0, 0.04, 0.04],
    dtype=np.float64,
)


def _validate_bool(val: Any, name: str) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    raise ValueError(f"{name} must be a bool, got {val!r}")


def _validate_int(
    val: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = 0x7FFFFFFF,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    out = int(val)
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")
    return out


def _check_float_lower(out: float, name: str, min_val: float, *, exclusive: bool) -> None:
    if exclusive:
        if out <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {out}")
    elif out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")


def _check_float_upper(out: float, name: str, max_val: float, *, exclusive: bool) -> None:
    if exclusive:
        if out >= max_val:
            raise ValueError(f"{name} must be < {max_val}, got {out}")
    elif out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")


def _validate_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    exclusive_min: bool = False,
    max_val: Optional[float] = None,
    exclusive_max: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    out = float(val)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        _check_float_lower(out, name, min_val, exclusive=exclusive_min)
    if max_val is not None:
        _check_float_upper(out, name, max_val, exclusive=exclusive_max)
    return out


def _has_bool_object_elem(arr: np.ndarray) -> bool:
    try:
        flat_elems = arr.ravel().tolist() if arr.ndim > 0 else [arr.item()]
    except Exception:
        return False
    return any(isinstance(el, (bool, np.bool_)) for el in flat_elems)


def _reject_non_real_or_bool_array(arr: np.ndarray, name: str) -> None:
    if arr.dtype == np.bool_:
        raise ValueError(f"{name} must be numeric, not boolean")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real-valued, got dtype {arr.dtype}")
    if np.issubdtype(arr.dtype, np.number):
        return
    if _has_bool_object_elem(arr):
        raise ValueError(f"{name} must be numeric, not boolean")


def _validate_float_array(val: Any, name: str, *, ravel: bool = False) -> np.ndarray:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean")
    arr = np.asarray(val)
    _reject_non_real_or_bool_array(arr, name)
    try:
        out = np.ascontiguousarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to float64: {exc}") from exc
    if ravel:
        out = out.ravel()
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _validate_seed(seed: Any) -> int:
    return _validate_int(seed, "seed", min_val=0, max_val=0xFFFFFFFFFFFFFFFF)


def _validate_loss_scale(loss_scale: Any) -> float:
    return _validate_float(loss_scale, "loss_scale", min_val=0.0)


def _metric_name_to_enum() -> Dict[str, Any]:
    return {
        "unit": _fit.MetricKind.UnitE,
        "diag": _fit.MetricKind.DiagE,
        "dense": _fit.MetricKind.DenseE,
    }


def _validate_metric_name(metric: Union[str, Any]) -> Tuple[str, Optional[Any]]:
    if isinstance(metric, str):
        key = metric.strip().lower()
        if key not in ("unit", "diag", "dense"):
            raise ValueError(
                f"Unknown metric {metric!r}; expected one of 'unit', 'diag', 'dense'."
            )
        return key, None
    return _resolve_metric_kind(metric)


def _map_simplex_slot(
    sl: Any, frozen_indices: set, u_cursor: int
) -> Tuple[Optional[Tuple[Any, int, int]], int]:
    fmask = [1 if i in frozen_indices else 0 for i in range(sl.z_start, sl.z_stop)]
    if any(fmask):
        if not all(fmask):
            raise ValueError(
                f"Simplex parameter {sl.spec.path!r} cannot be partially frozen."
            )
        return None, u_cursor
    k = int(sl.z_stop - sl.z_start)
    return (sl, u_cursor, k), u_cursor + k - 1


def _map_active_index_range(
    start: int, stop: int, frozen_indices: set, u_cursor: int
) -> Tuple[List[int], List[int], int]:
    u_idx: List[int] = []
    th_idx: List[int] = []
    for j in range(start, stop):
        if j not in frozen_indices:
            u_idx.append(u_cursor)
            th_idx.append(j)
            u_cursor += 1
    return u_idx, th_idx, u_cursor


def _compute_u_mapping(
    layout: Any, total_dim: int, frozen_indices: set
) -> Tuple[List[Tuple[Any, List[int], List[int]]], List[Tuple[Any, int, int]], List[int], List[int], int]:
    """Build identical active u -> theta index map matching CppFitPosterior."""
    scalar_slots: List[Tuple[Any, List[int], List[int]]] = []
    simplex_slots: List[Tuple[Any, int, int]] = []
    u_cursor = 0
    for sl in layout.slots:
        if isinstance(sl.bijector, Simplex):
            mapped, u_cursor = _map_simplex_slot(sl, frozen_indices, u_cursor)
            if mapped is not None:
                simplex_slots.append(mapped)
        else:
            u_idx, th_idx, u_cursor = _map_active_index_range(
                sl.z_start, sl.z_stop, frozen_indices, u_cursor
            )
            if u_idx:
                scalar_slots.append((sl, u_idx, th_idx))
    trailing_u_idx, trailing_th_idx, u_cursor = _map_active_index_range(
        int(layout.dim), total_dim, frozen_indices, u_cursor
    )
    return scalar_slots, simplex_slots, trailing_u_idx, trailing_th_idx, u_cursor


def _slot_kind_map() -> Dict[str, Any]:
    return {
        "subnet_param": _fit.CppFitSlotKind.SubnetParam,
        "codim3_arc": _fit.CppFitSlotKind.Codim3Arc,
        "coupling_param": _fit.CppFitSlotKind.CouplingParam,
        "proj_scale": _fit.CppFitSlotKind.ProjScale,
        "proj_cv": _fit.CppFitSlotKind.ProjCv,
        "proj_lengths": _fit.CppFitSlotKind.ProjLengths,
        "neural_ode_weights": _fit.CppFitSlotKind.NeuralOdeWeights,
        "stim_scale": _fit.CppFitSlotKind.StimScale,
        "x0": _fit.CppFitSlotKind.InitialState,
        "mon_gain": _fit.CppFitSlotKind.MonGain,
        "mon_hrf": _fit.CppFitSlotKind.MonHrf,
        "mon_bw_vec": _fit.CppFitSlotKind.MonBwVec,
        "mon_bw_field": _fit.CppFitSlotKind.MonBwField,
        "horseshoe_aux": _fit.CppFitSlotKind.HorseshoeAux,
    }


def _resolve_metric_kind(metric: Union[str, Any]) -> Tuple[str, Any]:
    metric_map = _metric_name_to_enum()
    if isinstance(metric, str):
        key = metric.strip().lower()
        if key not in metric_map:
            raise ValueError(
                f"Unknown metric {metric!r}; expected one of 'unit', 'diag', 'dense'."
            )
        return key, metric_map[key]
    for k, enum_val in metric_map.items():
        if metric == enum_val:
            return k, enum_val
    raise ValueError(f"Unsupported metric specification: {metric!r}")


def _resolve_cpp_slot_kind(sl: Any) -> Optional[Any]:
    if sl.kind == "proj_weights":
        wm = getattr(sl.spec, "weight_mode", "direct")
        weight_kind_map = {
            "additive": _fit.CppFitSlotKind.ProjWeightsAdditive,
            "multiplicative": _fit.CppFitSlotKind.ProjWeightsMultiplicative,
        }
        return weight_kind_map.get(wm, _fit.CppFitSlotKind.ProjWeightsDirect)
    return _slot_kind_map().get(sl.kind)


def _apply_cpp_slot_frozen_mask(
    sp: Any,
    sl: Any,
    frozen_indices: set,
    theta0: np.ndarray,
    *,
    is_simplex: bool,
) -> None:
    fmask = [1 if idx in frozen_indices else 0 for idx in range(sl.z_start, sl.z_stop)]
    if not any(fmask):
        return
    if is_simplex and not all(fmask):
        raise ValueError(
            f"Simplex parameter {sl.spec.path!r} cannot be partially frozen."
        )
    sp.frozen_mask = fmask
    sp.frozen_theta = np.ascontiguousarray(
        theta0[sl.z_start : sl.z_stop], dtype=np.float64
    )


def _build_cpp_slot_spec(
    sl: Any,
    frozen_indices: set,
    theta0: np.ndarray,
) -> Optional[Any]:
    is_simplex = type(sl.bijector) is Simplex
    is_builtin_scalar = type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES
    if not (is_simplex or is_builtin_scalar):
        return None

    skind = _resolve_cpp_slot_kind(sl)
    if skind is None:
        return None

    sp = _fit.CppFitSlotSpec()
    sp.kind = skind
    sp.index = int(sl.index)
    sp.sub_idx = int(sl.sub_idx)
    sp.node_idx = int(sl.node_idx)
    sp.proj_indices = [int(p) for p in (sl.proj_indices or ())]
    sp.shape = [int(d) for d in sl.shape]
    sp.z_start = int(sl.z_start)
    sp.z_stop = int(sl.z_stop)
    sp.is_simplex = bool(is_simplex)

    _apply_cpp_slot_frozen_mask(sp, sl, frozen_indices, theta0, is_simplex=is_simplex)

    if not is_simplex:
        cpp_bij = sl.bijector.to_cpp_spec(int(sl.z_stop - sl.z_start))
        if cpp_bij is None:
            return None
        sp.bijectors = cpp_bij

    if sl.base_values is not None and sl.kind == "proj_weights":
        sp.base_values = np.ascontiguousarray(sl.base_values, dtype=np.float64).ravel()

    return sp


def _populate_graph_laplacian_prior(ps: Any, pr: GraphLaplacianPrior) -> Any:
    ps.scalar_a = float(pr.alpha)
    if sp_sparse.issparse(pr.laplacian):
        lap_csr = pr.laplacian.tocsr()
        if not np.all(np.isfinite(lap_csr.data)):
            raise ValueError("GraphLaplacianPrior sparse matrix contains non-finite values")
        ps.kind = _fit.CppFitPriorKind.GraphLaplacianCsr
        ps.csr_indptr = np.ascontiguousarray(lap_csr.indptr, dtype=np.int32)
        ps.csr_indices = np.ascontiguousarray(lap_csr.indices, dtype=np.int32)
        ps.vec_b = np.ascontiguousarray(lap_csr.data, dtype=np.float64)
    else:
        lap_dense = np.ascontiguousarray(pr.laplacian, dtype=np.float64)
        ps.kind = _fit.CppFitPriorKind.GraphLaplacianDense
        ps.vec_a = lap_dense.ravel()
    return ps


def _populate_horseshoe_prior(
    ps: Any, pr: RegularizedHorseshoePrior, sl: Any, layout: Any
) -> Any:
    if pr.mode == "collapsed":
        ps.kind = _fit.CppFitPriorKind.HorseshoeCollapsed
        ps.scalar_a = float(pr.tau)
        ps.scalar_b = float(pr.c_slab)
        ps.scalar_c = float(pr.alpha)
        return ps
    aux_sl = layout.slot_by_path.get(f"__hs_aux__.{sl.spec.path}")
    if aux_sl is None:
        aux_sl = layout.slot_by_path.get(f"__hs_aux__.{pr.param}")
    if aux_sl is None:
        raise ValueError(f"Missing auxiliary slot for joint horseshoe prior on {pr.param!r}")
    ps.kind = _fit.CppFitPriorKind.HorseshoeJoint
    ps.aux_theta_start = int(aux_sl.z_start)
    ps.aux_theta_len = int(aux_sl.z_stop - aux_sl.z_start)
    ps.scalar_a = float(pr.scale_0)
    ps.scalar_b = float(pr.slab_df)
    ps.scalar_c = float(pr.slab_scale)
    ps.scalar_d = float(pr.eps_scale)
    return ps


def _build_cpp_prior_spec(pr: BasePrior, layout: Any) -> Optional[Any]:
    sl = layout.find_slot(pr.param)
    if sl is None:
        raise ValueError(f"Prior parameter {pr.param!r} not in layout")
    ps = _fit.CppFitPriorSpec()
    ps.theta_start = int(sl.z_start)
    ps.theta_len = int(sl.z_stop - sl.z_start)
    ps.weight = float(pr.weight)

    if type(pr) is GaussianPrior:
        ps.kind = _fit.CppFitPriorKind.Gaussian
        ps.vec_a = np.asarray(pr.mean, dtype=np.float64).ravel()
        ps.vec_b = np.asarray(pr.std, dtype=np.float64).ravel()
        return ps

    if type(pr) is LaplacePrior:
        ps.kind = _fit.CppFitPriorKind.Laplace
        ps.vec_a = np.asarray(pr.loc, dtype=np.float64).ravel()
        ps.vec_b = np.asarray(pr.scale, dtype=np.float64).ravel()
        ps.scalar_a = float(pr.eps)
        return ps

    if type(pr) is GraphLaplacianPrior:
        return _populate_graph_laplacian_prior(ps, pr)

    if type(pr) is RegularizedHorseshoePrior:
        return _populate_horseshoe_prior(ps, pr, sl, layout)

    if type(pr) is InferencePrior:
        spec = pr._get_active_cpp_spec()
        if spec is None:
            return None
        ps.kind = _fit.CppFitPriorKind.InferenceMarginal
        ps.infer_spec = spec
        return ps

    return None


def _theta_batch_to_z(layout: Any, theta_batch: np.ndarray) -> np.ndarray:
    n_rows, _ = theta_batch.shape
    if len(getattr(layout, "slots", ())) == 0:
        return np.ascontiguousarray(theta_batch, dtype=np.float64)
    z_out = np.ascontiguousarray(theta_batch, dtype=np.float64).copy()
    for sl in layout.slots:
        th_sl = theta_batch[:, sl.z_start : sl.z_stop]
        if type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES:
            specs = sl.bijector.to_cpp_spec(sl.z_stop - sl.z_start)
            for r in range(n_rows):
                z_out[r, sl.z_start : sl.z_stop] = _fit.bijector_inverse(th_sl[r], specs)
        else:
            for r in range(n_rows):
                z_out[r, sl.z_start : sl.z_stop] = np.asarray(
                    sl.bijector.inverse(th_sl[r]), dtype=np.float64
                ).ravel()
    return z_out


def _compute_theta_mean(
    theta: np.ndarray, weights: Optional[np.ndarray]
) -> np.ndarray:
    flat_th = theta.reshape(-1, theta.shape[-1])
    if flat_th.shape[0] == 0:
        return np.full(theta.shape[-1], np.nan, dtype=np.float64)
    if weights is None:
        return np.mean(flat_th, axis=0)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.shape[0] != flat_th.shape[0]:
        return np.mean(flat_th, axis=0)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    ws = float(np.sum(w))
    if ws > 0.0 and np.isfinite(ws):
        return np.sum((w / ws)[:, np.newaxis] * flat_th, axis=0)
    return np.mean(flat_th, axis=0)


def _theta_to_draws_params(
    layout: Optional[Any],
    theta: np.ndarray,
    leading_shape: Tuple[int, ...],
    *,
    weights: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    theta_mean = _compute_theta_mean(theta, weights)

    if layout is None or not getattr(layout, "slots", ()):
        draws = {"u": np.ascontiguousarray(theta, dtype=np.float64).copy()}
        means = {"u": np.ascontiguousarray(theta_mean, dtype=np.float64).copy()}
        return means, draws
    means = layout.params_dict(theta_mean[: int(layout.dim)])
    draws: Dict[str, np.ndarray] = {}
    for sl in layout.slots:
        if sl.kind == "horseshoe_aux":
            continue
        trailing = (1,) if sl.shape == (1,) else tuple(sl.shape)
        sl_vals = theta[..., sl.z_start : sl.z_stop].reshape(leading_shape + trailing)
        draws[sl.spec.path] = np.ascontiguousarray(sl_vals, dtype=np.float64)
    return means, draws


@dataclass
class _ForwardUState:
    """Mutable accumulator for mapping unconstrained *u* -> constrained *theta* and log|det J|."""

    u_arr: np.ndarray
    theta: np.ndarray
    z_prob: np.ndarray
    need_jac: bool
    need_grad_info: bool
    total_lj: float = 0.0
    grad_lj_u: Optional[np.ndarray] = None
    stick_cache: List[Tuple[Any, int, int, np.ndarray]] = field(default_factory=list)


def _fd_logdet_jac_grad_2d(
    bijector: Any,
    sl_u: np.ndarray,
    rel_idx: List[int],
    eps_fd: float = 1e-6,
) -> Optional[np.ndarray]:
    """Central finite-difference gradient of log|det J| for a custom 2D bijector."""
    glj = np.zeros(len(rel_idx), dtype=np.float64)
    for ii, r_i in enumerate(rel_idx):
        h_step = eps_fd * max(1.0, abs(float(sl_u[r_i])))
        up = sl_u.copy()
        um = sl_u.copy()
        up[r_i] += h_step
        um[r_i] -= h_step
        _, jp = bijector.forward_and_jac(up)
        _, jm = bijector.forward_and_jac(um)
        sp, lp_p = np.linalg.slogdet(np.asarray(jp)[np.ix_(rel_idx, rel_idx)])
        sm, lp_m = np.linalg.slogdet(np.asarray(jm)[np.ix_(rel_idx, rel_idx)])
        if (
            abs(sp) <= 0.0
            or abs(sm) <= 0.0
            or not np.isfinite(sp)
            or not np.isfinite(sm)
            or not np.isfinite(lp_p)
            or not np.isfinite(lp_m)
        ):
            return None
        glj[ii] = (lp_p - lp_m) / (2.0 * h_step)
    return glj


def _fd_log_abs_jac_grad_1d(
    bijector: Any,
    sl_u: np.ndarray,
    rel_idx: List[int],
    eps_fd: float = 1e-6,
) -> Optional[np.ndarray]:
    """Central finite-difference gradient of sum log|J_i| for a custom 1D bijector."""
    glj = np.zeros(len(rel_idx), dtype=np.float64)
    for ii, r_i in enumerate(rel_idx):
        h_step = eps_fd * max(1.0, abs(float(sl_u[r_i])))
        up = sl_u.copy()
        um = sl_u.copy()
        up[r_i] += h_step
        um[r_i] -= h_step
        _, jp = bijector.forward_and_jac(up)
        _, jm = bijector.forward_and_jac(um)
        jp_i = abs(float(np.asarray(jp).ravel()[r_i]))
        jm_i = abs(float(np.asarray(jm).ravel()[r_i]))
        if jp_i <= 0.0 or jm_i <= 0.0 or not np.isfinite(jp_i) or not np.isfinite(jm_i):
            return None
        glj[ii] = (np.log(jp_i) - np.log(jm_i)) / (2.0 * h_step)
    return glj


def _eval_custom_bijector_jac_2d(
    bijector: Any,
    sl_u: np.ndarray,
    jac_arr: np.ndarray,
    rel_idx: List[int],
    *,
    need_grad_info: bool,
) -> Optional[Tuple[float, Optional[np.ndarray]]]:
    sub_j = jac_arr[np.ix_(rel_idx, rel_idx)]
    sign, logdet = np.linalg.slogdet(sub_j)
    if abs(sign) <= 0.0 or not np.isfinite(sign) or not np.isfinite(logdet):
        return None
    if not need_grad_info:
        return float(logdet), None
    glj = _fd_logdet_jac_grad_2d(bijector, sl_u, rel_idx)
    if glj is None:
        return None
    return float(logdet), glj


def _eval_custom_bijector_jac_1d(
    bijector: Any,
    sl_u: np.ndarray,
    jac_arr: np.ndarray,
    rel_idx: List[int],
    *,
    need_grad_info: bool,
) -> Optional[Tuple[float, Optional[np.ndarray]]]:
    jac_act = np.asarray(jac_arr, dtype=np.float64).ravel()[rel_idx]
    if np.any(np.abs(jac_act) <= 0.0) or not np.all(np.isfinite(jac_act)):
        return None
    lj_val = float(np.sum(np.log(np.abs(jac_act))))
    if not need_grad_info:
        return lj_val, None
    glj = _fd_log_abs_jac_grad_1d(bijector, sl_u, rel_idx)
    if glj is None:
        return None
    return lj_val, glj


def _apply_builtin_scalar_slot(
    sl: Any,
    sl_u: np.ndarray,
    rel_idx: List[int],
    u_idx: List[int],
    th_idx: List[int],
    st: _ForwardUState,
) -> bool:
    specs = sl.bijector.to_cpp_spec(sl.z_stop - sl.z_start)
    th_full, _ = _fit.bijector_forward(sl_u, specs)
    th_full_arr = np.asarray(th_full, dtype=np.float64)
    if not np.all(np.isfinite(th_full_arr[rel_idx])):
        return False
    st.theta[th_idx] = th_full_arr[rel_idx]
    if not st.need_jac:
        return True
    active_specs = [specs[r] for r in rel_idx]
    lj_act, glj_act = _fit.bijector_log_abs_det_jac_and_grad(st.u_arr[u_idx], active_specs)
    if not np.isfinite(lj_act):
        return False
    st.total_lj += float(lj_act)
    if st.need_grad_info:
        glj_arr = np.asarray(glj_act, dtype=np.float64)
        if not np.all(np.isfinite(glj_arr)):
            return False
        st.grad_lj_u[u_idx] = glj_arr
    return True


def _apply_custom_scalar_slot(
    sl: Any,
    sl_u: np.ndarray,
    rel_idx: List[int],
    u_idx: List[int],
    th_idx: List[int],
    st: _ForwardUState,
) -> bool:
    th_full, jac_full = sl.bijector.forward_and_jac(sl_u)
    th_arr = np.asarray(th_full, dtype=np.float64).ravel()
    if not np.all(np.isfinite(th_arr[rel_idx])):
        return False
    st.theta[th_idx] = th_arr[rel_idx]
    if not st.need_jac:
        return True
    jac_arr = np.asarray(jac_full, dtype=np.float64)
    if jac_arr.ndim == 2:
        parsed = _eval_custom_bijector_jac_2d(
            sl.bijector, sl_u, jac_arr, rel_idx, need_grad_info=st.need_grad_info
        )
    else:
        parsed = _eval_custom_bijector_jac_1d(
            sl.bijector, sl_u, jac_arr, rel_idx, need_grad_info=st.need_grad_info
        )
    if parsed is None:
        return False
    lj_val, glj = parsed
    st.total_lj += lj_val
    if st.need_grad_info:
        st.grad_lj_u[u_idx] = glj
    return True


def _apply_simplex_slot(sl: Any, u_start: int, k: int, st: _ForwardUState) -> bool:
    u_blk = st.u_arr[u_start : u_start + k - 1]
    th_blk, z_stick = _fit.stick_breaking_simplex_forward(u_blk)
    th_blk = np.asarray(th_blk, dtype=np.float64)
    st.theta[sl.z_start : sl.z_stop] = th_blk
    if np.any(th_blk <= 0.0) or not np.all(np.isfinite(th_blk)):
        return False
    # Unclamped log-probability shift avoids Simplex.inverse 1e-12 floor,
    # preserving parity with C++ stick-breaking down to <= 1e-200.
    log_p = np.log(np.maximum(th_blk, 1e-300))
    z_sl = log_p - np.max(log_p)
    if not np.all(np.isfinite(z_sl)) or np.min(z_sl) < -500.0:
        return False
    st.z_prob[sl.z_start : sl.z_stop] = z_sl
    if st.need_jac:
        lj_sp, glj_sp = _fit.stick_breaking_simplex_log_abs_det_jac_and_grad(u_blk)
        if not np.isfinite(lj_sp):
            return False
        st.total_lj += float(lj_sp)
        if st.need_grad_info:
            glj_sp_arr = np.asarray(glj_sp, dtype=np.float64)
            if not np.all(np.isfinite(glj_sp_arr)):
                return False
            st.grad_lj_u[u_start : u_start + k - 1] = glj_sp_arr
    if st.need_grad_info:
        st.stick_cache.append((sl, u_start, k, np.asarray(z_stick, dtype=np.float64)))
    return True


class _PyLayoutPosteriorBridge:
    """Python posterior bridge matching CppFitPosterior parameterization & Jacobian."""

    def __init__(
        self,
        problem: Any,
        z0: np.ndarray,
        *,
        loss_scale: float,
        include_bijector_log_jac: bool = True,
    ):
        self.problem = problem
        self.layout = problem.layout
        self.loss_scale = float(loss_scale)
        self.include_bijector_log_jac = bool(include_bijector_log_jac)
        self.theta_dim = int(problem.dim)
        self.param_dim = int(self.layout.dim)
        self.z0 = np.ascontiguousarray(z0, dtype=np.float64).ravel()
        self.theta0 = np.empty(self.theta_dim, dtype=np.float64)
        self.theta0[: self.param_dim] = np.ascontiguousarray(
            self.layout.unpack(self.z0[: self.param_dim])["theta"], dtype=np.float64
        )
        if self.theta_dim > self.param_dim:
            self.theta0[self.param_dim :] = self.z0[self.param_dim :]

        frozen = getattr(problem, "_frozen_indices", None)
        if frozen is None:
            frozen = getattr(getattr(problem, "base_problem", None), "_frozen_indices", set())
        self.frozen_indices = set(frozen or ())
        self.prior_eval_fn = (
            getattr(problem, "_eval_priors", None)
            or getattr(getattr(problem, "base_problem", None), "_eval_priors", None)
        )

        # Build identical active u -> theta layout as CppFitPosterior.
        (
            self._scalar_slots,
            self._simplex_slots,
            self._trailing_u_idx,
            self._trailing_th_idx,
            self.active_dim,
        ) = _compute_u_mapping(self.layout, self.theta_dim, self.frozen_indices)
        if self.active_dim <= 0:
            raise ValueError("Cannot run MCMC/Pathfinder with 0 free parameters.")

    def _u_to_theta_impl(
        self, u: np.ndarray, *, need_grad_info: bool, need_jac: bool = True
    ) -> Tuple[np.ndarray, float, Optional[Dict[str, Any]]]:
        u_arr = np.ascontiguousarray(u, dtype=np.float64).ravel()
        if not np.all(np.isfinite(u_arr)):
            return self.theta0.copy(), -float("inf"), None
        st = _ForwardUState(
            u_arr=u_arr,
            theta=self.theta0.copy(),
            z_prob=self.z0.copy(),
            need_jac=need_jac,
            need_grad_info=need_grad_info,
            grad_lj_u=np.zeros(self.active_dim, dtype=np.float64) if need_grad_info else None,
        )
        for sl, u_idx, th_idx in self._scalar_slots:
            rel_idx = [j - sl.z_start for j in th_idx]
            sl_u = st.z_prob[sl.z_start : sl.z_stop].copy()
            sl_u[rel_idx] = u_arr[u_idx]
            st.z_prob[sl.z_start : sl.z_stop] = sl_u
            if type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES:
                ok = _apply_builtin_scalar_slot(sl, sl_u, rel_idx, u_idx, th_idx, st)
            else:
                ok = _apply_custom_scalar_slot(sl, sl_u, rel_idx, u_idx, th_idx, st)
            if not ok:
                return st.theta, -float("inf"), None

        for sl, u_start, k in self._simplex_slots:
            if not _apply_simplex_slot(sl, u_start, k, st):
                return st.theta, -float("inf"), None

        if self._trailing_u_idx:
            st.theta[self._trailing_th_idx] = u_arr[self._trailing_u_idx]
            st.z_prob[self._trailing_th_idx] = u_arr[self._trailing_u_idx]

        info: Dict[str, Any] = {"z_prob": st.z_prob}
        if need_grad_info:
            info.update(
                {
                    "grad_lj_u": st.grad_lj_u,
                    "stick_cache": st.stick_cache,
                }
            )
        return st.theta, float(st.total_lj), info

    def u_to_theta(self, u: np.ndarray) -> np.ndarray:
        th, _, _ = self._u_to_theta_impl(u, need_grad_info=False, need_jac=False)
        return th

    def theta_to_u(self, theta: np.ndarray) -> np.ndarray:
        th = np.ascontiguousarray(theta, dtype=np.float64).ravel()
        u_out = np.zeros(self.active_dim, dtype=np.float64)
        for sl, u_idx, th_idx in self._scalar_slots:
            if type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES:
                specs = sl.bijector.to_cpp_spec(sl.z_stop - sl.z_start)
                z_full = np.asarray(
                    _fit.bijector_inverse(th[sl.z_start : sl.z_stop], specs),
                    dtype=np.float64,
                ).ravel()
            else:
                z_full = np.asarray(
                    sl.bijector.inverse(th[sl.z_start : sl.z_stop]), dtype=np.float64
                ).ravel()
            rel = [j - sl.z_start for j in th_idx]
            u_out[u_idx] = z_full[rel]
        for sl, u_start, k in self._simplex_slots:
            u_out[u_start : u_start + k - 1] = _fit.stick_breaking_simplex_inverse(
                th[sl.z_start : sl.z_stop]
            )
        if self._trailing_u_idx:
            u_out[self._trailing_u_idx] = th[self._trailing_th_idx]
        return u_out

    def u_batch_to_theta(self, u_batch: np.ndarray) -> np.ndarray:
        n = u_batch.shape[0]
        out = np.empty((n, self.theta_dim), dtype=np.float64)
        for i in range(n):
            out[i] = self.u_to_theta(u_batch[i])
        return out

    def log_prob(self, u: np.ndarray) -> float:
        if not np.all(np.isfinite(u)):
            return -float("inf")
        _, lj, info = self._u_to_theta_impl(
            u, need_grad_info=False, need_jac=self.include_bijector_log_jac
        )
        if not np.isfinite(lj) or info is None:
            return -float("inf")
        ev = self.problem.evaluate(info["z_prob"], compute_grad=False)
        data_loss = float(ev.data_loss)
        prior_loss = float(ev.prior_loss)
        lp = -self.loss_scale * data_loss - prior_loss + lj
        return lp if np.isfinite(lp) else -float("inf")

    def _scaled_neg_grad_z(
        self, grad_z: np.ndarray, theta: np.ndarray, z_prob: np.ndarray
    ) -> np.ndarray:
        grad_arr = np.asarray(grad_z, dtype=np.float64)
        if math.isclose(self.loss_scale, 1.0, rel_tol=0.0, abs_tol=0.0):
            return grad_arr
        if self.prior_eval_fn is None:
            return self.loss_scale * grad_arr
        _, g_pr_th = self.prior_eval_fn(theta[: self.param_dim])
        unpacked = self.layout.unpack(z_prob[: self.param_dim])
        g_pr_z = np.zeros(self.theta_dim, dtype=np.float64)
        g_pr_z[: self.param_dim] = self.layout.pullback_theta_grad(g_pr_th, unpacked)
        return self.loss_scale * grad_arr + (1.0 - self.loss_scale) * g_pr_z

    def log_prob_and_grad(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        zero_g = np.zeros(self.active_dim, dtype=np.float64)
        if not np.all(np.isfinite(u)):
            return -float("inf"), zero_g
        theta, lj, info = self._u_to_theta_impl(
            u, need_grad_info=True, need_jac=self.include_bijector_log_jac
        )
        if not np.isfinite(lj) or info is None:
            return -float("inf"), zero_g

        z_prob = info["z_prob"]
        ev = self.problem.evaluate(z_prob, compute_grad=True)
        data_loss = float(ev.data_loss)
        prior_loss = float(ev.prior_loss)
        lp = -self.loss_scale * data_loss - prior_loss + lj
        if not np.isfinite(lp) or not np.all(np.isfinite(ev.grad_z)):
            return -float("inf"), zero_g

        neg_grad_z = self._scaled_neg_grad_z(ev.grad_z, theta, z_prob)

        grad_u = np.array(info["grad_lj_u"], dtype=np.float64, copy=True)
        for _, u_idx, th_idx in self._scalar_slots:
            grad_u[u_idx] -= neg_grad_z[th_idx]
        for sl, u_start, k, z_stick in info["stick_cache"]:
            p = theta[sl.z_start : sl.z_stop]
            if np.any(p <= 0.0):
                return -float("inf"), zero_g
            # Because sum_i dtheta_i/du_j = 0, (grad_z_softmax / p) gives exact stick-breaking VJP.
            g_equiv = neg_grad_z[sl.z_start : sl.z_stop] / p
            g_u = _fit.stick_breaking_simplex_vjp(p, z_stick, g_equiv)
            grad_u[u_start : u_start + k - 1] -= np.asarray(g_u, dtype=np.float64)
        if self._trailing_u_idx:
            grad_u[self._trailing_u_idx] -= neg_grad_z[self._trailing_th_idx]

        if not np.all(np.isfinite(grad_u)):
            return -float("inf"), zero_g
        return lp, grad_u


class _PyCallablePosteriorBridge:
    """Adapter for duck-typed custom unconstrained log-posterior objects/tuples."""

    def __init__(self, obj: Any):
        self.layout = None
        if isinstance(obj, tuple) and len(obj) in (2, 3):
            self.active_dim = int(obj[0])
            self.lpg_fn = obj[1]
            self.lp_fn = obj[2] if len(obj) == 3 else None
            self.u0 = np.zeros(self.active_dim, dtype=np.float64)
        elif hasattr(obj, "dim") and hasattr(obj, "log_prob_and_grad"):
            self.active_dim = int(obj.dim)
            self.lpg_fn = obj.log_prob_and_grad
            self.lp_fn = getattr(obj, "log_prob", None)
            self.u0 = (
                np.ascontiguousarray(obj.initial_u(), dtype=np.float64).ravel()
                if hasattr(obj, "initial_u")
                else np.zeros(self.active_dim, dtype=np.float64)
            )
        else:
            raise TypeError(
                f"Expected FitProblem, ShootingProblem, CppFitPosterior, or custom posterior object; got {type(obj).__name__}"
            )
        self.theta_dim = self.active_dim

    def initial_u(self, z0: Optional[Union[np.ndarray, Mapping[str, Any]]]) -> np.ndarray:
        if z0 is None:
            return self.u0.copy()
        arr = _validate_float_array(z0, "z0", ravel=True)
        if arr.size != self.active_dim:
            raise ValueError(f"Expected initial vector of length {self.active_dim}, got {arr.size}")
        return arr

    def u_batch_to_theta(self, u_batch: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(u_batch, dtype=np.float64).copy()

    def theta_batch_to_z(self, theta_batch: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(theta_batch, dtype=np.float64).copy()

    def log_prob(self, u: np.ndarray) -> float:
        if self.lp_fn is not None:
            return float(self.lp_fn(u))
        return float(self.lpg_fn(u)[0])

    def log_prob_and_grad(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        lp, g = self.lpg_fn(u)
        return float(lp), np.ascontiguousarray(g, dtype=np.float64).ravel()


def _build_cpp_slots_and_priors(
    problem: FitProblem, theta0: np.ndarray, frozen: set
) -> Optional[Tuple[List[Any], List[Any]]]:
    cpp_slots: List[Any] = []
    for sl in problem.layout.slots:
        sp = _build_cpp_slot_spec(sl, frozen, theta0)
        if sp is None:
            return None
        cpp_slots.append(sp)

    cpp_priors: List[Any] = []
    for pr in problem.priors:
        ps = _build_cpp_prior_spec(pr, problem.layout)
        if ps is None:
            return None
        cpp_priors.append(ps)
    return cpp_slots, cpp_priors


def _populate_cpp_posterior_defaults(cfg: Any, problem: FitProblem) -> None:
    bw_mon_indices = {
        sl.index for sl in problem.layout.slots if sl.kind == "mon_bw_field"
    }
    for mi in sorted(bw_mon_indices):
        ms = problem.mon_specs[mi]
        bw_p = (
            np.asarray(ms.bw_params, dtype=np.float64)
            if len(ms.bw_params) == 10
            else _BW_PARAM_DEFAULTS
        )
        cfg.add_bw_default(int(mi), bw_p)

    if problem.layout._codim3_slots_by_subnet:
        for si, arc in sorted(problem.layout._codim3_base_arcs.items()):
            cfg.add_codim3_base_arc(int(si), np.asarray(arc, dtype=np.float64))


def _frozen_cache_key(
    frozen: set, z_arr: np.ndarray, loss_scale: float, include_log_jac: bool, extra: tuple = ()
) -> Tuple[Any, ...]:
    frz = tuple(sorted(frozen))
    fvals = (
        np.ascontiguousarray(z_arr[list(frz)], dtype=np.float64).tobytes()
        if frz
        else b""
    )
    return (frz, fvals, float(loss_scale), bool(include_log_jac)) + extra


def _cache_put(cache: Optional[Dict[Any, Any]], key: Any, value: Any, max_entries: int = 16) -> None:
    """Insert *value* into *cache* with bounded FIFO eviction."""
    if cache is None:
        return
    if len(cache) >= max_entries:
        cache.pop(next(iter(cache)), None)
    cache[key] = value


def _try_build_cpp_posterior(
    problem: FitProblem,
    z0_arr: np.ndarray,
    *,
    loss_scale: float,
    include_bijector_log_jac: bool = True,
) -> Optional[Any]:
    if not problem._all_cpp_targets():
        return None
    cache = getattr(problem, "_cpp_posterior_cache", None)
    key = _frozen_cache_key(
        set(problem._frozen_indices),
        z0_arr,
        loss_scale,
        include_bijector_log_jac,
        extra=(
            id(problem),
            int(problem.n_steps),
            int(problem.burn_in_steps),
            int(getattr(problem, "segment_length", 0)),
            int(getattr(problem, "max_checkpoints", 0)),
            int(getattr(problem, "pool_memory_budget_bytes", 0)),
            len(getattr(problem, "targets", ())),
            len(getattr(problem, "priors", ())),
            len(getattr(problem, "seeds", ()) or ()),
            id(problem.compiled_net),
        ),
    )
    if cache is not None and key in cache:
        return cache[key]

    theta0 = np.ascontiguousarray(problem.layout.unpack(z0_arr)["theta"], dtype=np.float64)
    built = _build_cpp_slots_and_priors(problem, theta0, set(problem._frozen_indices))
    if built is None:
        return None
    cpp_slots, cpp_priors = built

    seed_list = problem.seeds if (problem.seeds is not None and len(problem.seeds) > 0) else [None]
    seed_nets = []
    seed_plans = []
    for sd in seed_list:
        net_s, plan_s = problem._seed_compiled_net(sd)
        seed_nets.append(net_s)
        seed_plans.append(plan_s)

    base_cfg = _ir.AdjointConfig(
        n_steps=problem.n_steps,
        burn_in_steps=problem.burn_in_steps,
        segment_length=problem.segment_length,
        max_checkpoints=problem.max_checkpoints,
        worker_scratch_budget_bytes=problem.worker_scratch_budget_bytes,
        collect_outputs=True,
        collect_final_states=False,
        initial_states=(
            [np.ascontiguousarray(x, dtype=np.float32) for x in problem.layout.base_x0]
            if problem.layout.base_x0 is not None
            else []
        ),
        initial_histories=list(problem._initial_histories),
        derived_recompute=list(problem.layout.derived_recompute),
        want_grad_initial_states=bool(problem.layout.want_grad_initial_states),
        want_grad_subnet_params=bool(problem.layout.want_grad_subnet_params),
        want_grad_neural_ode_weights=bool(problem.layout.want_grad_neural_ode_weights),
        want_grad_coupling_params=bool(problem.layout.want_grad_coupling_params),
        want_grad_coupling_scale=bool(problem.layout.want_grad_coupling_scale),
        want_grad_proj_weights=bool(problem.layout.want_grad_proj_weights),
        want_grad_proj_cv=bool(problem.layout.want_grad_proj_cv),
        want_grad_proj_lengths=bool(problem.layout.want_grad_proj_lengths),
        want_grad_monitor_params=bool(problem.layout.want_grad_monitor_params),
        want_grad_stim_scales=bool(problem.layout.want_grad_stim_scales),
    )

    cfg = _fit.CppFitPosteriorConfig()
    cfg.base_config = base_cfg
    cfg.seed_nets = seed_nets
    cfg.seed_plans = seed_plans
    cfg.targets = problem._build_cpp_target_specs()
    cfg.slots = cpp_slots
    cfg.priors = cpp_priors
    cfg.theta_dim = int(problem.dim)
    cfg.loss_scale = float(loss_scale)
    cfg.include_bijector_log_jac = bool(include_bijector_log_jac)
    cfg.pool_memory_budget_bytes = int(problem.pool_memory_budget_bytes)
    _populate_cpp_posterior_defaults(cfg, problem)
    post = _fit.CppFitPosterior(cfg)
    _cache_put(cache, key, post)
    return post


def _try_build_cpp_shooting_posterior(
    problem: ShootingProblem,
    z0_arr: np.ndarray,
    *,
    loss_scale: float,
    include_bijector_log_jac: bool = True,
) -> Optional[Any]:
    if not all(_is_builtin_cpp_target(t) for t in problem._win_targets):
        return None
    p_dim = int(problem.param_dim)
    s_dim = int(problem.state_flat_dim)
    frozen_all = set(problem._frozen_indices)
    expected_state_frz = (
        set(range(p_dim, p_dim + s_dim)) if getattr(problem, "_freeze_x0_active", False) else set()
    )
    actual_state_frz = {i for i in frozen_all if i >= p_dim}
    if actual_state_frz != expected_state_frz:
        return None

    cache = getattr(problem, "_cpp_shooting_posterior_cache", None)
    key = _frozen_cache_key(
        frozen_all,
        z0_arr,
        loss_scale,
        include_bijector_log_jac,
        extra=(
            id(problem),
            bool(problem._freeze_x0_active),
            int(problem.steps_per_window),
            float(getattr(problem, "continuity_weight", 0.0)),
            float(getattr(problem, "anchor_x0_weight", 0.0)),
            len(getattr(problem, "_win_targets", ())),
        ),
    )
    if cache is not None and key in cache:
        return cache[key]

    base = problem.base_problem
    param_frozen = {i for i in frozen_all if i < p_dim}
    if p_dim > 0:
        theta0_p = np.ascontiguousarray(problem.layout.unpack(z0_arr[:p_dim])["theta"], dtype=np.float64)
        built = _build_cpp_slots_and_priors(base, theta0_p, param_frozen)
        if built is None:
            return None
        cpp_slots, cpp_priors = built
    else:
        cpp_slots, cpp_priors = [], []

    base_cfg = _ir.AdjointConfig(
        n_steps=int(problem.steps_per_window),
        segment_length=int(base.segment_length),
        max_checkpoints=int(base.max_checkpoints),
        worker_scratch_budget_bytes=int(base.worker_scratch_budget_bytes),
        collect_outputs=True,
        collect_final_states=True,
        initial_histories=list(base._initial_histories),
        derived_recompute=list(problem.layout.derived_recompute),
        want_grad_initial_states=True,
        want_grad_subnet_params=bool(problem.layout.want_grad_subnet_params),
        want_grad_neural_ode_weights=bool(problem.layout.want_grad_neural_ode_weights),
        want_grad_coupling_params=bool(problem.layout.want_grad_coupling_params),
        want_grad_coupling_scale=bool(problem.layout.want_grad_coupling_scale),
        want_grad_proj_weights=bool(problem.layout.want_grad_proj_weights),
        want_grad_proj_cv=bool(problem.layout.want_grad_proj_cv),
        want_grad_proj_lengths=bool(problem.layout.want_grad_proj_lengths),
        want_grad_monitor_params=bool(problem.layout.want_grad_monitor_params),
        want_grad_stim_scales=bool(problem.layout.want_grad_stim_scales),
    )

    cfg = _fit.CppShootingPosteriorConfig()
    cfg.base_config = base_cfg
    cfg.window_nets = [np_pair[0] for np_pair in problem._window_net_plans]
    cfg.window_plans = [np_pair[1] for np_pair in problem._window_net_plans]
    cfg.resize_window_targets(int(problem.n_windows))
    for w, wt in enumerate(problem._win_targets):
        cfg.set_window_targets(w, [wt.to_cpp_spec()])
    cfg.param_slots = cpp_slots
    cfg.priors = cpp_priors
    cfg.param_theta_dim = p_dim
    cfg.n_windows = int(problem.n_windows)
    cfg.state_flat_dim = s_dim
    cfg.subnet_state_sizes = [int(np.prod(sh)) for sh in problem.state_shapes]
    cfg.continuity_weight = float(problem.continuity_weight)
    cfg.anchor_x0_weight = float(problem.anchor_x0_weight)
    if problem.anchor_x0_weight > 0.0 and problem._x0_anchor:
        cfg.x0_anchor = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in problem._x0_anchor])
    cfg.freeze_x0 = bool(problem._freeze_x0_active)
    if cfg.freeze_x0:
        cfg.frozen_x0_win0 = np.ascontiguousarray(z0_arr[p_dim : p_dim + s_dim], dtype=np.float64)
    cfg.loss_scale = float(loss_scale)
    cfg.include_bijector_log_jac = bool(include_bijector_log_jac)
    cfg.pool_memory_budget_bytes = int(problem.pool_memory_budget_bytes)
    cfg.max_workers = int(problem.max_workers)
    _populate_cpp_posterior_defaults(cfg, base)

    sp = _fit.CppShootingPosterior(cfg)
    _cache_put(cache, key, sp)
    return sp


def _coerce_shooting_z0(problem: ShootingProblem, z0: Any) -> np.ndarray:
    z_def = problem.initial_z()
    if z0 is None:
        return z_def
    p_dim = int(problem.param_dim)
    if isinstance(z0, Mapping):
        z0_arr = z_def.copy()
        z0_arr[:p_dim] = problem.base_problem._coerce_z_arg(z0)
        return z0_arr
    z_in = _validate_float_array(z0, "z0", ravel=True)
    if z_in.size == int(problem.dim):
        return z_in
    if z_in.size == p_dim:
        z0_arr = z_def.copy()
        z0_arr[:p_dim] = z_in
        return z0_arr
    raise ValueError(
        f"Expected initial vector of length {problem.dim} (or {p_dim} params), got {z_in.size}"
    )


class _PosteriorHandle:
    """Unified runner interface across CppFitPosterior, Python problem bridge, and callables."""

    def __init__(self, problem: Any, z0: Optional[Union[np.ndarray, Mapping[str, Any]]], *, loss_scale: float):
        self.problem = problem
        self.loss_scale = _validate_loss_scale(loss_scale)
        self.cpp_posterior: Optional[Any] = None
        self.py_bridge: Optional[Any] = None
        self.z0_arr: Optional[np.ndarray] = None
        self._frozen_indices: set = set()
        self._active_scalar_u_idx: List[int] = []
        self._active_scalar_th_idx: List[int] = []
        self._simplex_slots: List[Tuple[Any, int, int]] = []

        if isinstance(problem, (_fit.CppFitPosterior, _fit.CppShootingPosterior)):
            self._init_from_cpp_posterior(problem, z0)
        elif isinstance(problem, FitProblem):
            self._init_from_fit_problem(problem, z0)
        elif isinstance(problem, ShootingProblem):
            self._init_from_shooting_problem(problem, z0)
        else:
            self._init_from_callable(problem, z0)

    def _init_from_cpp_posterior(self, problem: Any, z0: Any) -> None:
        self.cpp_posterior = problem
        self.layout = None
        self.active_dim = int(problem.dim)
        self.theta_dim = int(problem.theta_dim)
        self.u0 = (
            np.zeros(self.active_dim, dtype=np.float64)
            if z0 is None
            else _validate_float_array(z0, "z0", ravel=True)
        )
        if self.u0.size != self.active_dim:
            raise ValueError(f"Expected initial vector of length {self.active_dim}, got {self.u0.size}")

    def _init_from_fit_problem(self, problem: FitProblem, z0: Any) -> None:
        if z0 is not None and not isinstance(z0, Mapping):
            _validate_float_array(z0, "z0")
        z0_arr = problem._coerce_z_arg(z0)
        _validate_float_array(z0_arr, "z0")
        self.z0_arr = z0_arr.copy()
        self.layout = problem.layout
        self._frozen_indices = set(getattr(problem, "_frozen_indices", set()) or ())
        self._init_u_map(self.layout, int(problem.dim))
        cpp_post = _try_build_cpp_posterior(problem, z0_arr, loss_scale=self.loss_scale)
        theta0 = np.ascontiguousarray(problem.layout.unpack(z0_arr)["theta"], dtype=np.float64)
        if cpp_post is not None:
            self.cpp_posterior = cpp_post
            self.active_dim = int(cpp_post.dim)
            self.theta_dim = int(cpp_post.theta_dim)
            self.u0 = np.asarray(cpp_post.theta_to_u(theta0), dtype=np.float64)
        else:
            self.py_bridge = _PyLayoutPosteriorBridge(problem, z0_arr, loss_scale=self.loss_scale)
            self.active_dim = int(self.py_bridge.active_dim)
            self.theta_dim = int(self.py_bridge.theta_dim)
            self.u0 = np.asarray(self.py_bridge.theta_to_u(theta0), dtype=np.float64)

    def _init_from_shooting_problem(self, problem: ShootingProblem, z0: Any) -> None:
        z0_arr = _coerce_shooting_z0(problem, z0)
        p_dim = int(problem.param_dim)
        self.z0_arr = z0_arr.copy()
        self.layout = problem.layout
        self._frozen_indices = set(getattr(problem, "_frozen_indices", set()) or ())
        self._init_u_map(self.layout, int(problem.dim))
        theta0 = np.empty(int(problem.dim), dtype=np.float64)
        theta0[:p_dim] = np.ascontiguousarray(
            problem.layout.unpack(z0_arr[:p_dim])["theta"], dtype=np.float64
        )
        if int(problem.dim) > p_dim:
            theta0[p_dim:] = z0_arr[p_dim:]
        cpp_sp = _try_build_cpp_shooting_posterior(
            problem, z0_arr, loss_scale=self.loss_scale
        )
        if cpp_sp is not None:
            self.cpp_posterior = cpp_sp
            self.active_dim = int(cpp_sp.dim)
            self.theta_dim = int(cpp_sp.theta_dim)
            self.u0 = np.asarray(cpp_sp.theta_to_u(theta0), dtype=np.float64)
        else:
            self.py_bridge = _PyLayoutPosteriorBridge(
                problem, z0_arr, loss_scale=self.loss_scale
            )
            self.active_dim = int(self.py_bridge.active_dim)
            self.theta_dim = int(self.py_bridge.theta_dim)
            self.u0 = np.asarray(self.py_bridge.theta_to_u(theta0), dtype=np.float64)

    def _init_from_callable(self, problem: Any, z0: Any) -> None:
        cb = _PyCallablePosteriorBridge(problem)
        self.layout = None
        self.py_bridge = cb
        self.active_dim = cb.active_dim
        self.theta_dim = cb.theta_dim
        self.u0 = cb.initial_u(z0)

    def _init_u_map(self, layout: Any, total_dim: int) -> None:
        sc_slots, sx_slots, tr_u, tr_th, _ = _compute_u_mapping(
            layout, total_dim, self._frozen_indices
        )
        self._simplex_slots.extend(sx_slots)
        for _, u_idx, th_idx in sc_slots:
            self._active_scalar_u_idx.extend(u_idx)
            self._active_scalar_th_idx.extend(th_idx)
        self._active_scalar_u_idx.extend(tr_u)
        self._active_scalar_th_idx.extend(tr_th)

    def run_lbfgs(self, cfg: Any, u_init: np.ndarray) -> Any:
        if self.cpp_posterior is not None:
            return _fit.run_lbfgs_cpp(self.cpp_posterior, cfg, u_init)
        return _fit.run_lbfgs_py(
            self.active_dim,
            self.py_bridge.log_prob_and_grad,
            self.py_bridge.log_prob,
            cfg,
            u_init,
        )

    def run_pathfinder(self, cfg: Any, u_inits: np.ndarray) -> Any:
        if self.cpp_posterior is not None:
            return _fit.run_pathfinder_cpp(self.cpp_posterior, cfg, u_inits)
        return _fit.run_pathfinder_py(
            self.active_dim,
            self.py_bridge.log_prob_and_grad,
            self.py_bridge.log_prob,
            cfg,
            u_inits,
        )

    def run_laplace(self, cfg: Any, u_inits: np.ndarray) -> Any:
        if self.cpp_posterior is not None:
            return _fit.run_laplace_cpp(self.cpp_posterior, cfg, u_inits)
        return _fit.run_laplace_py(
            self.active_dim,
            self.py_bridge.log_prob_and_grad,
            self.py_bridge.log_prob,
            cfg,
            u_inits,
        )

    def run_nuts(self, cfg: Any, u_inits: np.ndarray, inv_metric_init: Optional[np.ndarray]) -> Any:
        if self.cpp_posterior is not None:
            return _fit.run_nuts_cpp(self.cpp_posterior, cfg, u_inits, inv_metric_init)
        return _fit.run_nuts_py(
            self.active_dim,
            self.py_bridge.log_prob_and_grad,
            self.py_bridge.log_prob,
            cfg,
            u_inits,
            inv_metric_init,
        )

    def u_batch_to_theta(self, u_batch: np.ndarray) -> np.ndarray:
        if self.cpp_posterior is not None:
            return np.asarray(self.cpp_posterior.u_batch_to_theta(u_batch), dtype=np.float64)
        return np.asarray(self.py_bridge.u_batch_to_theta(u_batch), dtype=np.float64)

    def u_batch_to_z(self, u_batch: np.ndarray, theta_batch: np.ndarray) -> np.ndarray:
        if self.layout is None or self.z0_arr is None:
            return np.ascontiguousarray(theta_batch, dtype=np.float64).copy()
        n_rows = u_batch.shape[0]
        z_out = np.broadcast_to(self.z0_arr, (n_rows, self.theta_dim)).copy()
        if self._active_scalar_u_idx:
            z_out[:, self._active_scalar_th_idx] = u_batch[:, self._active_scalar_u_idx]
        for sl, _, _ in self._simplex_slots:
            th_sl = theta_batch[:, sl.z_start : sl.z_stop]
            for r in range(n_rows):
                z_out[r, sl.z_start : sl.z_stop] = np.asarray(
                    sl.bijector.inverse(th_sl[r]), dtype=np.float64
                ).ravel()
        return z_out

    def theta_batch_to_z(self, theta_batch: np.ndarray) -> np.ndarray:
        if self.layout is not None:
            return _theta_batch_to_z(self.layout, theta_batch)
        return np.ascontiguousarray(theta_batch, dtype=np.float64).copy()


def _try_laplace_mode_fallback(
    approx_res: Any, num_chains: int, expected_dim: Optional[int] = None
) -> Optional[np.ndarray]:
    if not isinstance(approx_res, LaplaceResult) or approx_res.u_mode.size == 0:
        return None
    if expected_dim is not None and approx_res.u_mode.size != expected_dim:
        return None
    if not np.all(np.isfinite(approx_res.u_mode)):
        return None
    u_m = np.asarray(approx_res.u_mode, dtype=np.float64).reshape(1, -1)
    return np.ascontiguousarray(np.repeat(u_m, num_chains, axis=0), dtype=np.float64)


def _select_approx_scores(
    approx_res: Any, u_pool: np.ndarray, lp_pool: np.ndarray, u_finite: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    finite_lp_mask = np.isfinite(lp_pool) & u_finite
    if np.any(finite_lp_mask):
        return finite_lp_mask, lp_pool
    if isinstance(approx_res, LaplaceResult):
        lp_approx_pool = np.asarray(approx_res.lp_approx, dtype=np.float64)
        finite_approx_mask = (
            (lp_approx_pool.shape == (u_pool.shape[0],))
            & np.isfinite(lp_approx_pool)
            & u_finite
        )
        if np.any(finite_approx_mask):
            return finite_approx_mask, lp_approx_pool
    return u_finite, np.zeros(u_pool.shape[0], dtype=np.float64)


def _extract_unresampled_weights(
    approx_res: Any, finite_mask: np.ndarray, n_pool: int
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    is_resampled = bool(getattr(approx_res, "psis_resampled", True))
    has_calc_lp = bool(getattr(approx_res, "calculate_lp", True))
    if not (has_calc_lp and not is_resampled):
        return finite_mask, None
    pw = approx_res.psis_weights
    if pw.ndim != 1 or pw.shape[0] != n_pool:
        return finite_mask, None
    w_raw = np.asarray(pw, dtype=np.float64)
    pos_mask = finite_mask & np.isfinite(w_raw) & (w_raw > 0.0)
    if np.any(pos_mask):
        return pos_mask, w_raw[pos_mask]
    return finite_mask, None


def _draw_chain_inits_from_valid(
    u_valid: np.ndarray,
    lp_valid: np.ndarray,
    weights: Optional[np.ndarray],
    num_chains: int,
) -> np.ndarray:
    n_avail = u_valid.shape[0]
    order = np.argsort(lp_valid, kind="stable")
    if weights is not None:
        w_ord = weights[order]
        w_sum = float(np.sum(w_ord))
        if w_sum > 0.0 and np.isfinite(w_sum):
            if num_chains == 1:
                return np.ascontiguousarray(u_valid[order[-1:]], dtype=np.float64)
            cdf = np.cumsum(w_ord / w_sum)
            probs = np.linspace(0.25, 0.95, num_chains)
            idx_in_ord = np.clip(np.searchsorted(cdf, probs), 0, n_avail - 1)
            return np.ascontiguousarray(u_valid[order[idx_in_ord]], dtype=np.float64)
    if n_avail >= num_chains:
        sel = (
            np.array([order[-1]], dtype=np.intp)
            if num_chains == 1
            else order[np.linspace(n_avail // 4, n_avail - 1, num_chains, dtype=np.intp)]
        )
        return np.ascontiguousarray(u_valid[sel], dtype=np.float64)
    sel = np.arange(num_chains, dtype=np.intp) % n_avail
    return np.ascontiguousarray(u_valid[sel], dtype=np.float64)


def _select_dispersed_inits(
    approx_res: Union[PathfinderResult, LaplaceResult], num_chains: int
) -> np.ndarray:
    u_pool = np.asarray(approx_res.u, dtype=np.float64)
    lp_pool = np.asarray(approx_res.lp, dtype=np.float64)
    if u_pool.ndim != 2 or u_pool.shape[0] == 0:
        mode_fb = _try_laplace_mode_fallback(approx_res, num_chains)
        if mode_fb is not None:
            return mode_fb
        raise RuntimeError("Approximation returned no valid draws to warm-start NUTS.")
    if lp_pool.shape != (u_pool.shape[0],):
        raise RuntimeError(
            f"Approximation lp shape {lp_pool.shape} does not match u shape {u_pool.shape}."
        )
    u_finite = np.all(np.isfinite(u_pool), axis=1)
    if not np.any(u_finite):
        mode_fb = _try_laplace_mode_fallback(approx_res, num_chains, expected_dim=u_pool.shape[1])
        if mode_fb is not None:
            return mode_fb
        raise RuntimeError("Approximation returned no valid finite draws to warm-start NUTS.")
    finite_mask, score_pool = _select_approx_scores(approx_res, u_pool, lp_pool, u_finite)
    finite_mask, weights = _extract_unresampled_weights(approx_res, finite_mask, u_pool.shape[0])
    if not np.any(finite_mask):
        raise RuntimeError("Approximation returned no valid finite draws to warm-start NUTS.")
    u_valid = u_pool[finite_mask]
    lp_valid = score_pool[finite_mask]
    if u_valid.shape[0] == 0:
        raise RuntimeError("Approximation returned no valid draws to warm-start NUTS.")
    return _draw_chain_inits_from_valid(u_valid, lp_valid, weights, num_chains)


class StanPathfinderSampler:
    """Stan Multi-Path Pathfinder variational posterior approximator.

    Combines L-BFGS optimization trajectories, factored dense/sparse QR-Cholesky
    inverse-Hessian Gaussian approximations selected via forward ELBO, and
    Pareto Smoothed Importance Sampling (PSIS) resampling.

    Parameters
    ----------
    num_paths : int, default=4
        Number of independent L-BFGS optimization trajectories.
    num_draws : int, default=1000
        Candidate draws per path before pooling and importance weighting.
    num_psis_draws : int, default=1000
        Output draw count when ``psis_resample=True``.
    num_elbo_draws : int, default=25
        Monte Carlo samples used to score ELBO along each L-BFGS trajectory.
    max_lbfgs_iters, history_size : int
        Iteration cap and L-BFGS inverse-Hessian window size per path.
    init_radius : float, default=2.0
        Uniform unconstrained perturbation radius around ``z0`` for restarts.
    psis_resample : bool, default=True
        Resample candidate draws proportionally to PSIS weights when ``True``.
    loss_scale : float, default=1.0
        Positive likelihood multiplier applied to unnormalized log-posterior.
    n_threads : int, default=0
        Worker thread limit (``0`` uses hardware concurrency safely bounded).
    seed : int, default=0
        64-bit deterministic RNG seed.
    """

    def __init__(
        self,
        *,
        num_paths: int = 4,
        num_draws: int = 1000,
        num_psis_draws: int = 1000,
        num_elbo_draws: int = 25,
        max_lbfgs_iters: int = 200,
        history_size: int = 5,
        init_radius: float = 2.0,
        psis_resample: bool = True,
        loss_scale: float = 1.0,
        n_threads: int = 0,
        seed: int = 0,
    ):
        self.num_paths = _validate_int(num_paths, "StanPathfinderSampler num_paths", min_val=1)
        self.num_draws = _validate_int(num_draws, "StanPathfinderSampler num_draws", min_val=1)
        self.num_psis_draws = _validate_int(num_psis_draws, "StanPathfinderSampler num_psis_draws", min_val=1)
        self.num_elbo_draws = _validate_int(num_elbo_draws, "StanPathfinderSampler num_elbo_draws", min_val=1)
        self.max_lbfgs_iters = _validate_int(max_lbfgs_iters, "StanPathfinderSampler max_lbfgs_iters", min_val=1)
        self.history_size = _validate_int(history_size, "StanPathfinderSampler history_size", min_val=1)
        self.init_radius = _validate_float(init_radius, "StanPathfinderSampler init_radius", min_val=0.0)
        self.psis_resample = _validate_bool(psis_resample, "StanPathfinderSampler psis_resample")
        self.loss_scale = _validate_loss_scale(loss_scale)
        self.n_threads = _validate_int(n_threads, "StanPathfinderSampler n_threads", min_val=0)
        self.seed = _validate_seed(seed)

    def sample(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any]]] = None,
        *,
        loss_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> PathfinderResult:
        """Approximate the posterior of *problem* and return importance-weighted draws."""
        eff_loss_scale = _validate_loss_scale(self.loss_scale if loss_scale is None else loss_scale)
        eff_seed = _validate_seed(self.seed if seed is None else seed)
        handle = _PosteriorHandle(problem, z0, loss_scale=eff_loss_scale)
        return self._sample_with_handle(handle, loss_scale=eff_loss_scale, seed=eff_seed)

    def _sample_with_handle(
        self,
        handle: _PosteriorHandle,
        *,
        loss_scale: float,
        seed: int,
    ) -> PathfinderResult:
        t0 = time.perf_counter()
        cfg = _fit.PathfinderConfig()
        cfg.num_paths = self.num_paths
        cfg.num_draws = self.num_draws
        cfg.num_psis_draws = self.num_psis_draws
        cfg.num_elbo_draws = self.num_elbo_draws
        cfg.max_lbfgs_iters = self.max_lbfgs_iters
        cfg.history_size = self.history_size
        cfg.init_radius = self.init_radius
        cfg.psis_resample = self.psis_resample
        cfg.n_threads = self.n_threads
        cfg.seed = seed

        cpp_res = handle.run_pathfinder(cfg, handle.u0)

        u_draws = np.ascontiguousarray(cpp_res.draws, dtype=np.float64)
        psis_w = np.ascontiguousarray(cpp_res.psis_weights, dtype=np.float64)
        theta_draws = handle.u_batch_to_theta(u_draws)
        z_draws = handle.u_batch_to_z(u_draws, theta_draws)
        params_mean, draws_params = _theta_to_draws_params(
            handle.layout,
            theta_draws,
            (u_draws.shape[0],),
            weights=psis_w if not self.psis_resample else None,
        )
        elapsed = time.perf_counter() - t0

        return PathfinderResult(
            params=params_mean,
            draws_params=draws_params,
            theta=theta_draws,
            u=u_draws,
            z=z_draws,
            lp=np.ascontiguousarray(cpp_res.lp, dtype=np.float64),
            lp_approx=np.ascontiguousarray(cpp_res.lp_approx, dtype=np.float64),
            elbo=float(cpp_res.elbo),
            path_elbos=np.ascontiguousarray(cpp_res.path_elbos, dtype=np.float64),
            pareto_k=float(cpp_res.pareto_k),
            psis_weights=psis_w,
            inv_metric_diag=np.ascontiguousarray(cpp_res.inv_metric_diag, dtype=np.float64),
            inv_metric_dense=np.ascontiguousarray(cpp_res.inv_metric_dense, dtype=np.float64),
            num_paths_succeeded=int(cpp_res.num_paths_succeeded),
            n_grad_evals=int(cpp_res.n_grad_evals),
            n_lp_evals=int(cpp_res.n_lp_evals),
            psis_resampled=self.psis_resample,
            elapsed_seconds=float(elapsed),
            extra={
                "backend": "cpp" if handle.cpp_posterior is not None else "python",
                "active_dim": int(handle.active_dim),
                "theta_dim": int(handle.theta_dim),
                "loss_scale": loss_scale,
            },
        )


_LAPLACE_EXTRA_DEFAULTS: Dict[str, Any] = {
    "history_size": 5,
    "init_alpha": 1e-3,
    "tol_obj": 1e-12,
    "tol_rel_obj": 1e4,
    "tol_grad": 1e-8,
    "tol_rel_grad": 1e3,
    "tol_param": 1e-8,
    "init_radius": 0.0,
    "eigen_floor": 1e-8,
}

_NUTS_EXTRA_DEFAULTS: Dict[str, Any] = {
    "thin": 1,
    "save_warmup": False,
    "adapt_engaged": True,
    "stepsize": 1.0,
    "pathfinder_kwargs": None,
    "laplace_kwargs": None,
}


def _pop_extra_options(
    cls_name: str, options: Mapping[str, Any], defaults: Mapping[str, Any]
) -> Dict[str, Any]:
    unknown = sorted(set(options) - set(defaults))
    if unknown:
        raise TypeError(
            f"{cls_name}.__init__() got an unexpected keyword argument {unknown[0]!r}"
        )
    return {k: options.get(k, default_v) for k, default_v in defaults.items()}


class StanLaplaceSampler:
    """Stan Mode-Centered Laplace posterior approximator.

    Locates the unconstrained MAP mode with L-BFGS (or evaluates at a supplied
    point when ``optimize=False``), computes the central finite-difference
    Hessian in ``2 * active_dim`` gradient calls, regularizes non-concave
    curvatures via spectral flooring, estimates Laplace and importance-sampled
    log-evidence, and optionally returns MVN + PSIS importance draws.

    Parameters
    ----------
    num_draws : int, default=1000
        Gaussian posterior draws to generate around ``u_mode`` (``0`` skips sampling
        and returns only mode, Hessian, covariance, and analytical ``log_evidence``).
    calculate_lp : bool, default=True
        Evaluate exact target ``lp``, ``log_evidence_is``, ``elbo``, and PSIS diagnostics
        over generated draws (``False`` skips ``n_lp_evals`` and keeps uniform weights).
    psis_resample : bool, default=False
        When ``True`` (requires ``calculate_lp=True``), resamples draws according to PSIS weights.
    optimize : bool, default=True
        Run L-BFGS mode finding (``False`` evaluates curvature directly at ``u_init``/``z0``).
    num_starts : int, default=1
        Number of L-BFGS restarts; starts beyond the first perturb by radius ``2.0`` when
        ``init_radius == 0`` and a single start vector was provided.
    max_lbfgs_iters, history_size : int
        L-BFGS iteration limit and quasi-Newton history length.
    init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param : float
        Initial L-BFGS step size and convergence tolerances (for ``float32`` ODE rollouts,
        relaxing ``tol_grad`` e.g. ``1e-5 * max(1, loss_scale)`` avoids premature stalling).
    init_radius : float, default=0.0
        Unconstrained uniform jitter radius applied at initialization.
    hessian_eps : float, default=1e-3
        Relative central-difference step ``hessian_eps * max(1, |u_j|)`` for the Hessian.
    eigen_floor : float, default=1e-8
        Minimum eigenvalue enforced on ``-hessian_u`` when constructing ``cov_u``.
    save_trajectory : bool, default=False
        Record ``trajectory_u``, ``trajectory_lp``, and ``trajectory_grad`` of the winning start.
    loss_scale : float, default=1.0
        Non-negative likelihood scale multiplier passed to ``_PosteriorHandle``.
    n_threads : int, default=0
        Worker thread limit (``0`` selects memory-budget-safe hardware concurrency).
    seed : int, default=0
        64-bit deterministic RNG seed.
    """

    def __init__(
        self,
        *,
        num_draws: int = 1000,
        calculate_lp: bool = True,
        psis_resample: bool = False,
        optimize: bool = True,
        num_starts: int = 1,
        max_lbfgs_iters: int = 500,
        hessian_eps: float = 1e-3,
        save_trajectory: bool = False,
        loss_scale: float = 1.0,
        n_threads: int = 0,
        seed: int = 0,
        **options: Any,
    ):
        opts = _pop_extra_options("StanLaplaceSampler", options, _LAPLACE_EXTRA_DEFAULTS)
        self.num_draws = _validate_int(num_draws, "StanLaplaceSampler num_draws", min_val=0)
        self.calculate_lp = _validate_bool(calculate_lp, "StanLaplaceSampler calculate_lp")
        self.psis_resample = _validate_bool(psis_resample, "StanLaplaceSampler psis_resample")
        self.optimize = _validate_bool(optimize, "StanLaplaceSampler optimize")
        self.num_starts = _validate_int(num_starts, "StanLaplaceSampler num_starts", min_val=1)
        self.max_lbfgs_iters = _validate_int(max_lbfgs_iters, "StanLaplaceSampler max_lbfgs_iters", min_val=1)
        self.history_size = _validate_int(opts["history_size"], "StanLaplaceSampler history_size", min_val=1)
        self.init_alpha = _validate_float(opts["init_alpha"], "StanLaplaceSampler init_alpha", min_val=0.0, exclusive_min=True)
        self.tol_obj = _validate_float(opts["tol_obj"], "StanLaplaceSampler tol_obj", min_val=0.0)
        self.tol_rel_obj = _validate_float(opts["tol_rel_obj"], "StanLaplaceSampler tol_rel_obj", min_val=0.0)
        self.tol_grad = _validate_float(opts["tol_grad"], "StanLaplaceSampler tol_grad", min_val=0.0)
        self.tol_rel_grad = _validate_float(opts["tol_rel_grad"], "StanLaplaceSampler tol_rel_grad", min_val=0.0)
        self.tol_param = _validate_float(opts["tol_param"], "StanLaplaceSampler tol_param", min_val=0.0)
        self.init_radius = _validate_float(opts["init_radius"], "StanLaplaceSampler init_radius", min_val=0.0)
        self.hessian_eps = _validate_float(hessian_eps, "StanLaplaceSampler hessian_eps", min_val=0.0, exclusive_min=True)
        self.eigen_floor = _validate_float(opts["eigen_floor"], "StanLaplaceSampler eigen_floor", min_val=0.0, exclusive_min=True)
        self.save_trajectory = _validate_bool(save_trajectory, "StanLaplaceSampler save_trajectory")
        self.loss_scale = _validate_loss_scale(loss_scale)
        self.n_threads = _validate_int(n_threads, "StanLaplaceSampler n_threads", min_val=0)
        self.seed = _validate_seed(seed)

        if self.psis_resample and not self.calculate_lp:
            raise ValueError("StanLaplaceSampler psis_resample=True requires calculate_lp=True")

    def _coerce_laplace_u_init(
        self, u_init: Optional[np.ndarray], d_act: int
    ) -> Optional[np.ndarray]:
        if u_init is None:
            return None
        arr = _validate_float_array(u_init, "u_init")
        if arr.ndim == 0 and d_act == 1:
            return arr.reshape(1)
        if arr.ndim == 1 and arr.size == d_act:
            return arr
        if arr.ndim == 2 and arr.shape[1] == d_act and (
            arr.shape[0] == 1 or (self.optimize and arr.shape[0] == self.num_starts)
        ):
            return arr
        extra_shape = (
            f", or ({self.num_starts}, {d_act})"
            if (self.optimize and self.num_starts > 1)
            else ""
        )
        raise ValueError(
            f"u_init has shape {arr.shape}, expected ({d_act},), (1, {d_act}){extra_shape}"
        )

    def sample(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any]]] = None,
        *,
        u_init: Optional[np.ndarray] = None,
        loss_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LaplaceResult:
        """Fit a mode-centered Laplace approximation to *problem*."""
        eff_loss_scale = _validate_loss_scale(self.loss_scale if loss_scale is None else loss_scale)
        eff_seed = _validate_seed(self.seed if seed is None else seed)
        handle = _PosteriorHandle(problem, z0, loss_scale=eff_loss_scale)
        eff_u_inits = self._coerce_laplace_u_init(u_init, handle.active_dim)
        return self._sample_with_handle(
            handle, loss_scale=eff_loss_scale, seed=eff_seed, u_inits=eff_u_inits
        )

    def _sample_with_handle(
        self,
        handle: _PosteriorHandle,
        *,
        loss_scale: float,
        seed: int,
        u_inits: Optional[np.ndarray] = None,
    ) -> LaplaceResult:
        t0 = time.perf_counter()
        cfg = _fit.LaplaceConfig()
        cfg.num_draws = self.num_draws
        cfg.calculate_lp = self.calculate_lp
        cfg.psis_resample = self.psis_resample
        cfg.optimize = self.optimize
        cfg.num_starts = self.num_starts
        cfg.max_lbfgs_iters = self.max_lbfgs_iters
        cfg.history_size = self.history_size
        cfg.init_alpha = self.init_alpha
        cfg.tol_obj = self.tol_obj
        cfg.tol_rel_obj = self.tol_rel_obj
        cfg.tol_grad = self.tol_grad
        cfg.tol_rel_grad = self.tol_rel_grad
        cfg.tol_param = self.tol_param
        cfg.init_radius = self.init_radius
        cfg.hessian_eps = self.hessian_eps
        cfg.eigen_floor = self.eigen_floor
        cfg.save_trajectory = self.save_trajectory
        cfg.n_threads = self.n_threads
        cfg.seed = seed

        cpp_res = handle.run_laplace(cfg, handle.u0 if u_inits is None else u_inits)

        u_mode = np.ascontiguousarray(cpp_res.u_mode, dtype=np.float64)
        theta_mode_2d = handle.u_batch_to_theta(u_mode[np.newaxis, :])
        z_mode_2d = handle.u_batch_to_z(u_mode[np.newaxis, :], theta_mode_2d)
        theta_mode = np.ascontiguousarray(theta_mode_2d[0], dtype=np.float64)
        z_mode = np.ascontiguousarray(z_mode_2d[0], dtype=np.float64)
        mode_params, _ = _theta_to_draws_params(
            handle.layout, theta_mode_2d, (1,)
        )

        u_draws = np.ascontiguousarray(cpp_res.draws, dtype=np.float64)
        psis_w = np.ascontiguousarray(cpp_res.psis_weights, dtype=np.float64)
        if u_draws.shape[0] > 0:
            theta_draws = handle.u_batch_to_theta(u_draws)
            z_draws = handle.u_batch_to_z(u_draws, theta_draws)
            draw_weights = (
                psis_w if (self.calculate_lp and not bool(cpp_res.psis_resampled)) else None
            )
            params_mean, draws_params = _theta_to_draws_params(
                handle.layout,
                theta_draws,
                (u_draws.shape[0],),
                weights=draw_weights,
            )
        else:
            theta_draws = np.empty((0, handle.theta_dim), dtype=np.float64)
            z_draws = np.empty((0, handle.theta_dim), dtype=np.float64)
            _, draws_params = _theta_to_draws_params(handle.layout, theta_draws, (0,))
            params_mean = {k: np.array(v, copy=True) for k, v in mode_params.items()}

        if self.save_trajectory:
            traj_u = np.ascontiguousarray(cpp_res.trajectory_u, dtype=np.float64)
            traj_lp = np.ascontiguousarray(cpp_res.trajectory_lp, dtype=np.float64)
            traj_grad = np.ascontiguousarray(cpp_res.trajectory_grad, dtype=np.float64)
        else:
            traj_u = None
            traj_lp = None
            traj_grad = None

        elapsed = time.perf_counter() - t0
        return LaplaceResult(
            params=params_mean,
            mode=mode_params,
            draws_params=draws_params,
            theta=theta_draws,
            u=u_draws,
            z=z_draws,
            u_mode=u_mode,
            theta_mode=theta_mode,
            z_mode=z_mode,
            lp_mode=float(cpp_res.lp_mode),
            grad_mode=np.ascontiguousarray(cpp_res.grad_mode, dtype=np.float64),
            hessian_u=np.ascontiguousarray(cpp_res.hessian_u, dtype=np.float64),
            hessian_eigenvalues=np.ascontiguousarray(
                cpp_res.hessian_eigenvalues, dtype=np.float64
            ),
            cov_u=np.ascontiguousarray(cpp_res.cov_u, dtype=np.float64),
            chol_cov_u=np.ascontiguousarray(cpp_res.chol_cov_u, dtype=np.float64),
            inv_metric_diag=np.ascontiguousarray(
                cpp_res.inv_metric_diag, dtype=np.float64
            ),
            log_det_cov=float(cpp_res.log_det_cov),
            log_evidence=float(cpp_res.log_evidence),
            log_evidence_is=float(cpp_res.log_evidence_is),
            elbo=float(cpp_res.elbo),
            pareto_k=float(cpp_res.pareto_k),
            lp=np.ascontiguousarray(cpp_res.lp, dtype=np.float64),
            lp_approx=np.ascontiguousarray(cpp_res.lp_approx, dtype=np.float64),
            psis_weights=psis_w,
            trajectory_u=traj_u,
            trajectory_lp=traj_lp,
            trajectory_grad=traj_grad,
            hessian_regularized=bool(cpp_res.hessian_regularized),
            converged=bool(cpp_res.converged),
            lbfgs_iters=int(cpp_res.lbfgs_iters),
            lbfgs_term_code=int(cpp_res.lbfgs_term_code),
            num_starts_succeeded=int(cpp_res.num_starts_succeeded),
            n_grad_evals=int(cpp_res.n_grad_evals),
            n_lp_evals=int(cpp_res.n_lp_evals),
            psis_resampled=bool(cpp_res.psis_resampled),
            calculate_lp=bool(self.calculate_lp),
            elapsed_seconds=float(elapsed),
            extra={
                "backend": "cpp" if handle.cpp_posterior is not None else "python",
                "active_dim": int(handle.active_dim),
                "theta_dim": int(handle.theta_dim),
                "loss_scale": loss_scale,
            },
        )


class StanNutsSampler:
    """Stan Adaptive Multinomial NUTS Hamiltonian Monte Carlo sampler.

    Supports ``UnitE``, ``DiagE``, and ``DenseE`` Euclidean metrics with three-stage
    windowed Welford metric adaptation, Nesterov dual-averaging stepsize tuning,
    E-BFMI energy diagnostics, split-Rhat, and rank-normalized bulk/tail ESS.
    Supports warm-starting via ``init="pathfinder"`` (default), ``init="laplace"``,
    or directly from a precomputed ``PathfinderResult`` or ``LaplaceResult``.

    Parameters
    ----------
    num_chains : int, default=4
        Number of independent MCMC chains.
    num_warmup, num_samples : int, default=500
        Warmup adaptation transitions and retained post-warmup draws per chain.
    thin : int, default=1
        Thinning stride applied to sampling iterations.
    save_warmup : bool, default=False
        Include warmup unconstrained draws in ``NutsResult.warmup_u``.
    metric : str, default="dense"
        Euclidean mass matrix metric: ``"unit"``, ``"diag"``, or ``"dense"``.
    adapt_engaged : bool, default=True
        Enable dual-averaging stepsize and windowed metric adaptation.
    adapt_delta : float, default=0.8
        Target Metropolis acceptance statistic in ``(0, 1)``.
    max_treedepth : int, default=10
        Maximum binary tree depth per transition.
    stepsize : float, default=1.0
        Initial leapfrog step size (``0`` adapts automatically on iteration 0).
    init : str | PathfinderResult | LaplaceResult | np.ndarray, default="pathfinder"
        Warm-start mode (``"pathfinder"``, ``"laplace"``, ``"map"``, ``"z0"``,
        ``"random"``, unconstrained vector/matrix, or precomputed approx result).
    init_radius : float, default=2.0
        Unconstrained jitter radius for ``"random"``/``"map"``/0-draw fallback starts.
    pathfinder_kwargs, laplace_kwargs : Optional[Mapping[str, Any]]
        Optional keyword arguments forwarded when auto-running ``StanPathfinderSampler``
        or ``StanLaplaceSampler``.
    loss_scale : float, default=1.0
        Non-negative likelihood scale multiplier.
    n_threads : int, default=0
        Worker thread limit (``0`` selects memory-budget-safe hardware concurrency).
    seed : int, default=0
        64-bit deterministic RNG seed.
    """

    def __init__(
        self,
        *,
        num_chains: int = 4,
        num_warmup: int = 500,
        num_samples: int = 500,
        metric: str = "dense",
        adapt_delta: float = 0.8,
        max_treedepth: int = 10,
        init: Union[str, PathfinderResult, LaplaceResult, np.ndarray] = "pathfinder",
        init_radius: float = 2.0,
        loss_scale: float = 1.0,
        n_threads: int = 0,
        seed: int = 0,
        **options: Any,
    ):
        opts = _pop_extra_options("StanNutsSampler", options, _NUTS_EXTRA_DEFAULTS)
        self.num_chains = _validate_int(num_chains, "StanNutsSampler num_chains", min_val=1)
        self.num_warmup = _validate_int(num_warmup, "StanNutsSampler num_warmup", min_val=0)
        self.num_samples = _validate_int(num_samples, "StanNutsSampler num_samples", min_val=0)
        self.thin = _validate_int(opts["thin"], "StanNutsSampler thin", min_val=1)
        self.save_warmup = _validate_bool(opts["save_warmup"], "StanNutsSampler save_warmup")
        self.metric_name, self._metric_enum = _validate_metric_name(metric)
        self.adapt_engaged = _validate_bool(opts["adapt_engaged"], "StanNutsSampler adapt_engaged")
        self.adapt_delta = _validate_float(
            adapt_delta, "StanNutsSampler adapt_delta", min_val=0.0, exclusive_min=True, max_val=1.0, exclusive_max=True
        )
        self.max_treedepth = _validate_int(max_treedepth, "StanNutsSampler max_treedepth", min_val=1)
        self.stepsize = _validate_float(opts["stepsize"], "StanNutsSampler stepsize", min_val=0.0)
        self.init = init
        self.init_radius = _validate_float(init_radius, "StanNutsSampler init_radius", min_val=0.0)
        self.pathfinder_kwargs = dict(opts["pathfinder_kwargs"]) if opts["pathfinder_kwargs"] else {}
        self.laplace_kwargs = dict(opts["laplace_kwargs"]) if opts["laplace_kwargs"] else {}
        self.loss_scale = _validate_loss_scale(loss_scale)
        self.n_threads = _validate_int(n_threads, "StanNutsSampler n_threads", min_val=0)
        self.seed = _validate_seed(seed)

    @staticmethod
    def _validate_warmstart_types(
        pathfinder_result: Any, laplace_result: Any
    ) -> None:
        if pathfinder_result is not None and not isinstance(pathfinder_result, PathfinderResult):
            raise TypeError(
                f"pathfinder_result must be a PathfinderResult, got {type(pathfinder_result).__name__}"
            )
        if laplace_result is not None and not isinstance(laplace_result, LaplaceResult):
            raise TypeError(
                f"laplace_result must be a LaplaceResult, got {type(laplace_result).__name__}"
            )
        if pathfinder_result is not None and laplace_result is not None:
            raise ValueError(
                "Cannot supply both pathfinder_result and laplace_result; choose one warm-start result."
            )

    @staticmethod
    def _validate_approx_dim(
        res: Union[PathfinderResult, LaplaceResult], d_act: int
    ) -> None:
        if isinstance(res, PathfinderResult):
            if res.u.ndim != 2 or res.u.shape[1] != d_act:
                raise ValueError(
                    f"PathfinderResult u has shape {res.u.shape}, expected (*, {d_act})"
                )
        elif isinstance(res, LaplaceResult):
            if res.u_mode.size != d_act or (res.u.ndim == 2 and res.u.shape[1] != d_act):
                raise ValueError(
                    f"LaplaceResult u has shape {res.u.shape} (u_mode size {res.u_mode.size}), expected dim {d_act}"
                )

    def _prepare_approx_warmstart(
        self, res: Union[PathfinderResult, LaplaceResult], d_act: int
    ) -> Tuple[np.ndarray, float]:
        self._validate_approx_dim(res, d_act)
        u_inits = _select_dispersed_inits(res, self.num_chains)
        if isinstance(res, LaplaceResult) and (res.u.ndim != 2 or res.u.shape[0] == 0):
            radius = min(self.init_radius, 0.1) if self.init_radius > 0.0 else 0.0
        else:
            radius = 0.0
        return u_inits, radius

    def _run_warmstart_sampler(
        self,
        sampler_cls: Any,
        extra_kwargs: Mapping[str, Any],
        xor_mask: int,
        problem: Any,
        z0: Any,
        handle: _PosteriorHandle,
        eff_loss_scale: float,
        eff_seed: int,
    ) -> Tuple[Any, np.ndarray, float]:
        kw = dict(extra_kwargs)
        ws_ls = _validate_loss_scale(kw.pop("loss_scale", eff_loss_scale))
        ws_sd = _validate_seed(kw.pop("seed", (eff_seed ^ xor_mask) & 0xFFFFFFFFFFFFFFFF))
        kw.setdefault("n_threads", self.n_threads)
        ws_sampler = sampler_cls(loss_scale=ws_ls, seed=ws_sd, **kw)
        ws_handle = (
            handle
            if math.isclose(ws_ls, eff_loss_scale, rel_tol=0.0, abs_tol=0.0)
            else _PosteriorHandle(problem, z0, loss_scale=ws_ls)
        )
        ws_res = ws_sampler._sample_with_handle(ws_handle, loss_scale=ws_ls, seed=ws_sd)
        u_inits, radius = self._prepare_approx_warmstart(ws_res, handle.active_dim)
        return ws_res, u_inits, radius

    def _resolve_effective_init(
        self, init: Any, lap_res: Optional[LaplaceResult]
    ) -> Any:
        eff_init = self.init if init is None else init
        if (
            init is None
            and isinstance(eff_init, str)
            and eff_init.strip().lower() == "pathfinder"
            and lap_res is not None
        ):
            return "laplace"
        return eff_init

    def _init_from_simple_mode(
        self,
        mode: str,
        eff_init: str,
        handle: _PosteriorHandle,
        eff_seed: int,
        has_approx_arg: bool,
    ) -> Tuple[np.ndarray, float]:
        if has_approx_arg:
            raise ValueError(
                f"Cannot supply pathfinder_result/laplace_result with init={eff_init!r}."
            )
        if mode == "map":
            lcfg = _fit.LbfgsConfig()
            lcfg.seed = eff_seed
            lres = handle.run_lbfgs(lcfg, handle.u0)
            radius = min(self.init_radius, 0.1) if self.init_radius > 0.0 else 0.0
            return np.ascontiguousarray(lres.u_opt, dtype=np.float64), radius
        if mode == "z0":
            return handle.u0, 0.0
        return handle.u0, self.init_radius

    def _coerce_array_init(
        self, eff_init: Any, d_act: int, has_approx_arg: bool
    ) -> Tuple[np.ndarray, float]:
        if has_approx_arg:
            raise ValueError(
                "Cannot supply pathfinder_result/laplace_result alongside an array init."
            )
        arr = _validate_float_array(eff_init, "init")
        if arr.ndim == 1:
            if arr.size != d_act:
                raise ValueError(f"Expected 1D init array of length {d_act}, got {arr.size}")
            return arr, 0.0
        if arr.ndim == 2 and arr.shape in ((1, d_act), (self.num_chains, d_act)):
            return arr, 0.0
        raise ValueError(
            f"Expected init array of shape ({d_act},) or ({self.num_chains}, {d_act}), got {arr.shape}"
        )

    def _resolve_approx_mode_warmstart(
        self,
        mode: str,
        problem: Any,
        z0: Any,
        handle: _PosteriorHandle,
        pf_res: Optional[PathfinderResult],
        lap_res: Optional[LaplaceResult],
        eff_loss_scale: float,
        eff_seed: int,
    ) -> Tuple[
        np.ndarray,
        float,
        Optional[PathfinderResult],
        Optional[LaplaceResult],
        Union[PathfinderResult, LaplaceResult],
    ]:
        is_pf = mode == "pathfinder"
        if is_pf and lap_res is not None:
            raise ValueError(
                "Cannot supply laplace_result when init='pathfinder'; pass init='laplace' or init=lap_res."
            )
        if not is_pf and pf_res is not None:
            raise ValueError(
                "Cannot supply pathfinder_result when init='laplace'; pass init='pathfinder' or init=pf_res."
            )
        cur_res: Optional[Union[PathfinderResult, LaplaceResult]] = pf_res if is_pf else lap_res
        if cur_res is not None:
            u_inits, radius = self._prepare_approx_warmstart(cur_res, handle.active_dim)
        else:
            sampler_cls = StanPathfinderSampler if is_pf else StanLaplaceSampler
            extra_kw = self.pathfinder_kwargs if is_pf else self.laplace_kwargs
            xor_mask = 0x5046494E if is_pf else 0x4C415049
            cur_res, u_inits, radius = self._run_warmstart_sampler(
                sampler_cls, extra_kw, xor_mask, problem, z0, handle, eff_loss_scale, eff_seed
            )
        out_pf = cur_res if is_pf else pf_res
        out_lap = cur_res if not is_pf else lap_res
        return u_inits, radius, out_pf, out_lap, cur_res

    def _resolve_string_warmstart(
        self,
        eff_init: str,
        problem: Any,
        z0: Any,
        handle: _PosteriorHandle,
        pf_res: Optional[PathfinderResult],
        lap_res: Optional[LaplaceResult],
        eff_loss_scale: float,
        eff_seed: int,
    ) -> Tuple[
        np.ndarray,
        float,
        Optional[PathfinderResult],
        Optional[LaplaceResult],
        Optional[Union[PathfinderResult, LaplaceResult]],
    ]:
        mode = eff_init.strip().lower()
        if mode in ("pathfinder", "laplace"):
            return self._resolve_approx_mode_warmstart(
                mode, problem, z0, handle, pf_res, lap_res, eff_loss_scale, eff_seed
            )
        if mode in ("map", "z0", "random"):
            u_inits, radius = self._init_from_simple_mode(
                mode, eff_init, handle, eff_seed, (pf_res is not None or lap_res is not None)
            )
            return u_inits, radius, pf_res, lap_res, None
        raise ValueError(
            f"Unknown init mode {eff_init!r}; expected 'pathfinder', 'laplace', 'map', 'z0', 'random', array, PathfinderResult, or LaplaceResult."
        )

    def _resolve_warmstart_state(
        self,
        eff_init: Any,
        problem: Any,
        z0: Any,
        handle: _PosteriorHandle,
        pf_res: Optional[PathfinderResult],
        lap_res: Optional[LaplaceResult],
        eff_loss_scale: float,
        eff_seed: int,
    ) -> Tuple[
        np.ndarray,
        float,
        Optional[PathfinderResult],
        Optional[LaplaceResult],
        Optional[Union[PathfinderResult, LaplaceResult]],
    ]:
        d_act = handle.active_dim
        if isinstance(eff_init, PathfinderResult):
            if pf_res is not None and pf_res is not eff_init:
                raise ValueError("Conflicting PathfinderResult values passed in init and pathfinder_result.")
            if lap_res is not None:
                raise ValueError("Cannot pass laplace_result when init is a PathfinderResult.")
            u_inits, radius = self._prepare_approx_warmstart(eff_init, d_act)
            return u_inits, radius, eff_init, lap_res, eff_init
        if isinstance(eff_init, LaplaceResult):
            if lap_res is not None and lap_res is not eff_init:
                raise ValueError("Conflicting LaplaceResult values passed in init and laplace_result.")
            if pf_res is not None:
                raise ValueError("Cannot pass pathfinder_result when init is a LaplaceResult.")
            u_inits, radius = self._prepare_approx_warmstart(eff_init, d_act)
            return u_inits, radius, pf_res, eff_init, eff_init
        if isinstance(eff_init, str):
            return self._resolve_string_warmstart(
                eff_init, problem, z0, handle, pf_res, lap_res, eff_loss_scale, eff_seed
            )
        u_inits, radius = self._coerce_array_init(
            eff_init, d_act, (pf_res is not None or lap_res is not None)
        )
        return u_inits, radius, pf_res, lap_res, None

    def _extract_warmstart_inv_metric(
        self,
        metric_source: Optional[Union[PathfinderResult, LaplaceResult]],
        d_act: int,
    ) -> Optional[np.ndarray]:
        if metric_source is None:
            return None
        if self.metric_name == "dense":
            if metric_source.inv_metric_dense.shape == (d_act, d_act):
                return np.ascontiguousarray(metric_source.inv_metric_dense, dtype=np.float64)
            if metric_source.inv_metric_diag.size == d_act:
                return np.ascontiguousarray(metric_source.inv_metric_diag, dtype=np.float64).ravel()
        if self.metric_name == "diag" and metric_source.inv_metric_diag.size == d_act:
            return np.ascontiguousarray(metric_source.inv_metric_diag, dtype=np.float64).ravel()
        return None

    def _build_nuts_config(self, nuts_init_radius: float, eff_seed: int) -> Any:
        eff_metric_enum = (
            _metric_name_to_enum()[self.metric_name]
            if self._metric_enum is None
            else self._metric_enum
        )
        cfg = _fit.NutsConfig()
        cfg.num_chains = self.num_chains
        cfg.num_warmup = self.num_warmup
        cfg.num_samples = self.num_samples
        cfg.thin = self.thin
        cfg.save_warmup = self.save_warmup
        cfg.metric = eff_metric_enum
        cfg.adapt_engaged = self.adapt_engaged
        cfg.adapt_delta = self.adapt_delta
        cfg.max_treedepth = self.max_treedepth
        cfg.stepsize = self.stepsize
        cfg.init_radius = nuts_init_radius
        cfg.n_threads = self.n_threads
        cfg.seed = eff_seed
        return cfg

    def sample(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any]]] = None,
        *,
        init: Optional[Union[str, PathfinderResult, LaplaceResult, np.ndarray]] = None,
        pathfinder_result: Optional[PathfinderResult] = None,
        laplace_result: Optional[LaplaceResult] = None,
        loss_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> NutsResult:
        """Draw multi-chain MCMC posterior samples from *problem*."""
        t0 = time.perf_counter()
        eff_loss_scale = _validate_loss_scale(self.loss_scale if loss_scale is None else loss_scale)
        eff_seed = _validate_seed(self.seed if seed is None else seed)
        self._validate_warmstart_types(pathfinder_result, laplace_result)

        handle = _PosteriorHandle(problem, z0, loss_scale=eff_loss_scale)
        d_act = handle.active_dim
        if pathfinder_result is not None:
            self._validate_approx_dim(pathfinder_result, d_act)
        if laplace_result is not None:
            self._validate_approx_dim(laplace_result, d_act)

        eff_init = self._resolve_effective_init(init, laplace_result)
        u_inits, nuts_init_radius, pf_res, lap_res, metric_source = self._resolve_warmstart_state(
            eff_init, problem, z0, handle, pathfinder_result, laplace_result, eff_loss_scale, eff_seed
        )
        inv_metric_init = self._extract_warmstart_inv_metric(metric_source, d_act)
        cfg = self._build_nuts_config(nuts_init_radius, eff_seed)

        cpp_res = handle.run_nuts(cfg, u_inits, inv_metric_init)

        raw_draws = np.ascontiguousarray(cpp_res.draws, dtype=np.float64)
        n_w = int(cpp_res.num_warmup_saved)
        warmup_u = np.ascontiguousarray(raw_draws[:, :n_w, :], dtype=np.float64) if n_w > 0 else None
        post_u = np.ascontiguousarray(raw_draws[:, n_w:, :], dtype=np.float64)

        c, n_s, _ = post_u.shape
        theta_post = handle.u_batch_to_theta(post_u.reshape(-1, d_act)).reshape(
            c, n_s, handle.theta_dim
        )
        z_post = handle.u_batch_to_z(
            post_u.reshape(-1, d_act), theta_post.reshape(-1, handle.theta_dim)
        ).reshape(c, n_s, handle.theta_dim)
        params_mean, draws_params = _theta_to_draws_params(handle.layout, theta_post, (c, n_s))
        elapsed = time.perf_counter() - t0

        return NutsResult(
            params=params_mean,
            draws_params=draws_params,
            theta=theta_post,
            u=post_u,
            z=z_post,
            log_prob=np.ascontiguousarray(cpp_res.log_prob[:, n_w:], dtype=np.float64),
            accept_stat=np.ascontiguousarray(cpp_res.accept_stat[:, n_w:], dtype=np.float64),
            stepsize=np.ascontiguousarray(cpp_res.stepsize_trace[:, n_w:], dtype=np.float64),
            adapted_stepsize=np.ascontiguousarray(cpp_res.adapted_stepsize, dtype=np.float64),
            treedepth=np.ascontiguousarray(cpp_res.treedepth[:, n_w:], dtype=np.int32),
            n_leapfrog=np.ascontiguousarray(cpp_res.n_leapfrog[:, n_w:], dtype=np.int32),
            divergent=np.ascontiguousarray(cpp_res.divergent[:, n_w:], dtype=bool),
            energy=np.ascontiguousarray(cpp_res.energy[:, n_w:], dtype=np.float64),
            inv_metric=np.ascontiguousarray(cpp_res.inv_metric, dtype=np.float64),
            rhat=np.ascontiguousarray(cpp_res.rhat, dtype=np.float64),
            ess_bulk=np.ascontiguousarray(cpp_res.ess_bulk, dtype=np.float64),
            ess_tail=np.ascontiguousarray(cpp_res.ess_tail, dtype=np.float64),
            ebfmi=np.ascontiguousarray(cpp_res.ebfmi, dtype=np.float64),
            n_divergent=np.ascontiguousarray(cpp_res.n_divergent, dtype=np.int64),
            n_max_treedepth=np.ascontiguousarray(cpp_res.n_max_treedepth, dtype=np.int64),
            pathfinder_result=pf_res,
            laplace_result=lap_res,
            warmup_u=warmup_u,
            elapsed_seconds=float(elapsed),
            extra={
                "backend": "cpp" if handle.cpp_posterior is not None else "python",
                "metric": self.metric_name,
                "active_dim": int(handle.active_dim),
                "theta_dim": int(handle.theta_dim),
                "loss_scale": eff_loss_scale,
            },
        )
