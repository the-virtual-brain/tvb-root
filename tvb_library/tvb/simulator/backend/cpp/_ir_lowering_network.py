# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Network, model, coupling, noise, integrator, classic and mosaic IR lowering."""

from __future__ import annotations

from collections.abc import Sequence as _AbcSequence
import copy
import dataclasses
import math
import sys
import warnings
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.simulator.backend.cpp import dfungen
from tvb.simulator.backend.mosaic_common import (
    _CFUN_PARAM_ATTRS,
    _NAMED_PARAM_ALIASES,
    _is_classic_simulator,
    _is_mosaic_simulator,
    _resolve_sweep_steps,
    _validate_multi_dt,
)
from ._ir_lowering_monitors import (
    _ANALYTIC_STIM_EQUATION_NAMES,
    _BW_PARAM_DEFAULTS,
    _CLASSIC_STOCK_MONITOR_KIND_NAMES,
    _CLASSIC_UNSUPPORTED_MONITOR_NAMES,
    _EQUATION_PARAM_TABLE,
    _F32_MAX,
    _HAS_CPP_IR,
    _PROJECTION_MONITOR_KIND_NAMES,
    _WINDOW_ACCUM_MONITOR_KIND_NAMES,
    TvbGpuAvailableWarning,
    _bold_monitor_kinds,
    _broadcast_obs_eta,
    _build_spatial_mean_from_mask,
    _classic_stock_monitor_kinds,
    _extract_bold_hrf_kernel,
    _extract_eeg_ref_vec,
    _extract_mt_state,
    _extract_projection_gain,
    _is_stock_analytic_temporal_equation,
    _lower_equation,
    _lower_monitor,
    _lower_obsnoise,
    _monitor_voi_indices,
    _noise_kind_disabled,
    _projection_monitor_kinds,
    _resolve_spatial_mean,
    _rng_kind_disabled,
    _validate_classic_equation_params,
    _window_accum_monitor_kinds,
    balloon_windkessel_nominal_params,
    ir,
)

_TVB_EQUATIONS_MOD_PREFIX = "tvb.datatypes.equations"
_TVB_MODELS_MOD_PREFIX = "tvb.simulator.models."

_IR_CFUN_PARAM_ATTRS = dict(_CFUN_PARAM_ATTRS)
_IR_CFUN_PARAM_ATTRS["PreSigmoidal"] = (
    list(_CFUN_PARAM_ATTRS["PreSigmoidal"]) + [("globalT", 5)]
)
_IR_CFUN_ATTR_TO_IDX = {
    (cls_name, attr_name): idx
    for cls_name, attrs in _IR_CFUN_PARAM_ATTRS.items()
    for attr_name, idx in attrs
}

# Derived scalar parameter slots recomputed by Model.update_derived_parameters().
_MODEL_DERIVED_PARAM_SLOTS = {
    "EpileptorCodim3": ("E0", "E1", "E2", "F0", "F1", "F2"),
    "EpileptorCodim3SlowMod": (
        "G0", "G1", "G2",
        "H0", "H1", "H2",
        "L0", "L1", "L2",
        "M0", "M1", "M2",
    ),
}

# Models that actually consume `local_coupling` in Python dfun (17 generated
# models in dfungen._LOCAL_COUPLING_SPEC + 2 hand-written Zerlaut models).
_LOCAL_COUPLING_MODELS = frozenset(dfungen._LOCAL_COUPLING_SPEC.keys()) | frozenset(
    {"ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder"}
)

# Classic single-mode models (formerly ModelNumbaDfun subclasses).
_SINGLE_MODE_CLASSIC_MODELS = frozenset(
    {
        "CerebellarMF",
        "DecoBalancedExcInh",
        "Epileptor",
        "Epileptor2D",
        "EpileptorCodim3",
        "EpileptorCodim3SlowMod",
        "EpileptorRestingState",
        "Generic2dOscillator",
        "JansenRit",
        "ReducedWongWang",
        "ReducedWongWangExcInh",
        "SupHopf",
        "WilsonCowan",
    }
)


def _coupling_kind_none():
    """Return ``ir.CouplingKind.None`` without colliding with Python's ``None`` keyword."""
    for attr in ("None", "None_", "Passthrough"):
        val = getattr(ir.CouplingKind, attr, None)
        if val is not None:
            return val
    raise AttributeError("ir.CouplingKind does not define a None/Passthrough value")



def _model_uses_local_coupling(model_info) -> bool:
    """Return ``True`` iff the model's C++/Python ``dfun`` consumes ``local_coupling``."""
    n_lc = int(getattr(model_info, "n_lc_channels", 0) or 0)
    if n_lc > 0:
        return True
    return str(getattr(model_info, "name", "")) in _LOCAL_COUPLING_MODELS


def _model_has_nonint_vars(model) -> bool:
    """Safely check whether *model* defines non-integrated state variables."""
    try:
        if bool(getattr(model, "has_nonint_vars", False)):
            return True
    except TypeError:
        pass
    nonint = getattr(model, "non_integrated_variables", None)
    if nonint is not None and len(nonint) > 0:
        return True
    sv_mask = getattr(model, "state_variable_mask", None)
    if sv_mask is not None:
        mb = np.asarray(sv_mask, dtype=bool).ravel()
        if mb.size > 0 and not np.all(mb):
            return True
    return False


def _expected_derived_size(model_info, n_modes: int) -> int:
    """Compute expected ``derived_data`` length, supporting dynamic ``n_modes`` for ReducedSet*."""
    name = str(getattr(model_info, "name", ""))
    nm = int(n_modes)
    if name == "ReducedSetFitzHughNagumo":
        if nm < 1:
            raise ValueError(f"{name}: number_of_modes must be >= 1, got {nm}")
        return 6 * nm + 3 * nm * nm
    if name == "ReducedSetHindmarshRose":
        if nm < 1:
            raise ValueError(f"{name}: number_of_modes must be >= 1, got {nm}")
        return 12 * nm + 3 * nm * nm
    return int(getattr(model_info, "derived_size", 0) or 0)


def _apply_mt_state(rs, mt) -> None:
    """Write a ``NumPyMT19937State`` struct back into a NumPy ``RandomState``."""
    rs.set_state(
        (
            "MT19937",
            np.ascontiguousarray(mt.key, dtype=np.uint32),
            int(mt.pos),
            int(mt.has_gauss),
            float(mt.cached_gauss),
        )
    )


def _sync_noise_from_runner(
    nz, runner, si: int, compiled_sn, model, *, sync_mt: bool = True
) -> None:
    """Write ``IrRunner`` NumPyMT19937 and coloured OU ``_eta`` state back to *nz*."""
    if nz is None:
        return
    if sync_mt:
        rs = getattr(nz, "random_stream", None)
        if rs is not None and hasattr(runner, "get_mt_state"):
            _apply_mt_state(rs, runner.get_mt_state(si))
    ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
    if ntau > 0.0 and hasattr(runner, "get_ou_eta"):
        eta_flat = np.asarray(runner.get_ou_eta(si), dtype=np.float64).ravel()
        if eta_flat.size > 0:
            n_int_svar = int(
                getattr(compiled_sn, "n_int_svar", getattr(model, "nintvar", model.nvar))
            )
            n_nodes = int(compiled_sn.n_nodes)
            n_modes = int(compiled_sn.n_modes)
            expected_shape = (n_int_svar, n_nodes, n_modes)
            if eta_flat.size == int(np.prod(expected_shape)):
                nz._eta = eta_flat.reshape(expected_shape).copy()
            elif (
                getattr(nz, "_eta", None) is not None
                and eta_flat.size == np.asarray(nz._eta).size
            ):
                nz._eta = eta_flat.reshape(np.asarray(nz._eta).shape).copy()
            else:
                nz._eta = eta_flat.copy()


def _expected_observe_code(model) -> str:
    """Reconstruct the exact ``observe.code`` generated by ``Model._build_observer``."""
    svars = ",".join(str(s) for s in model.state_variables)
    if len(model.state_variables) == 1:
        svars += ","
    vois = ",".join(str(v) for v in model.variables_of_interest)
    return (
        "def observe(state):\n"
        f"    {svars} = state\n"
        f"    return numpy.array([{vois}])"
    )


def _resolve_stock_coupling_base(cfun):
    """Resolve the most specific stock TVB coupling base class in ``type(cfun).__mro__``.

    Returns ``(stock_base_cls, stock_base_name)`` or ``(None, type(cfun).__name__)``.
    Shared between ``check_classic_cpp_support``, ``_extract_cfun_params_array``,
    and ``_pack_classic_coupling`` so passive subclasses resolve identically everywhere.
    """
    from tvb.simulator import coupling as tvb_coupling

    supported_couplings = (
        tvb_coupling.Linear,
        tvb_coupling.Scaling,
        tvb_coupling.HyperbolicTangent,
        tvb_coupling.Sigmoidal,
        tvb_coupling.SigmoidalJansenRit,
        tvb_coupling.PreSigmoidal,
        tvb_coupling.Difference,
        tvb_coupling.Kuramoto,
    )
    c_cls = type(cfun)
    c_base = next((b for b in c_cls.__mro__ if b in supported_couplings), None)
    if c_base is None:
        return None, c_cls.__name__
    return c_base, c_base.__name__


def _bump_classic_run_epoch(sim) -> int:
    """Increment and return the monotonic classic C++ run epoch on *sim*."""
    epoch = int(getattr(sim, "_cpp_run_epoch", 0)) + 1
    sim._cpp_run_epoch = epoch
    return epoch


def _check_classic_history_hooks(sim) -> Optional[str]:
    """Validate Simulator.history class, shape, and absence of overridden hooks (R5-M1)."""
    from tvb.simulator import history as tvb_history

    hist = getattr(sim, "history", None)
    if hist is None or getattr(hist, "buffer", None) is None:
        return "Simulator.history is not configured (call sim.configure() first)"
    if type(hist) is not tvb_history.SparseHistory:
        return (
            f"Custom Simulator.history class {type(hist).__name__} is not supported by TVB C++ IR"
        )
    if np.asarray(hist.buffer).ndim != 4:
        return (
            f"Simulator.history.buffer must be 4D, got shape {np.asarray(hist.buffer).shape}"
        )
    h_cls = type(hist)
    h_ov = [
        meth
        for meth in ("query", "query_sparse", "update")
        if getattr(h_cls, meth, None) is not getattr(tvb_history.SparseHistory, meth, None)
        or meth in vars(hist)
    ]
    if h_ov:
        return (
            f"Simulator.history overrides {', '.join(h_ov)} relative to SparseHistory"
        )
    return None


def _check_classic_coupling_hooks(cfun) -> Optional[str]:
    """Validate that a stock coupling does not override __call__/pre/post (R5-M1)."""
    c_cls = type(cfun)
    c_base, _ = _resolve_stock_coupling_base(cfun)
    if c_base is None:
        return f"Coupling {c_cls.__name__} is not supported by TVB C++ IR"
    c_ov = [
        meth
        for meth in ("__call__", "pre", "post")
        if getattr(c_cls, meth, None) is not getattr(c_base, meth, None)
        or meth in vars(cfun)
    ]
    if c_ov:
        return (
            f"Custom coupling subclass {c_cls.__name__} overrides "
            f"{', '.join(c_ov)} relative to {c_base.__name__}"
        )
    return None


def _check_classic_stimulus_hooks(stim) -> Optional[str]:
    """Validate classic stimulus class/equation without calling user evaluate() hooks (R8-M1)."""
    from tvb.datatypes import equations as tvb_equations, patterns as tvb_patterns

    s_cls = type(stim)
    supported_stims = (tvb_patterns.StimuliRegion, tvb_patterns.StimuliSurface)
    s_base = next((b for b in s_cls.__mro__ if b in supported_stims), None)
    if s_base is None:
        return (
            f"Stimulus {s_cls.__name__} is not supported by TVB C++ IR; "
            "expected StimuliRegion or StimuliSurface"
        )
    s_ov = [
        meth
        for meth in ("configure_time", "configure_space", "__call__")
        if getattr(s_cls, meth, None) is not getattr(s_base, meth, None)
        or meth in vars(stim)
    ]
    if s_ov:
        return (
            f"Custom stimulus subclass {s_cls.__name__} overrides "
            f"{', '.join(s_ov)} relative to {s_base.__name__}"
        )
    t_eq = getattr(stim, "temporal", None)
    if t_eq is not None:
        eq_cls = type(t_eq)
        if (
            not eq_cls.__module__.startswith(_TVB_EQUATIONS_MOD_PREFIX)
            or getattr(eq_cls, "evaluate", None) is not tvb_equations.Equation.evaluate
            or "evaluate" in vars(t_eq)
        ):
            return (
                f"Stimulus temporal equation {eq_cls.__name__} uses custom or "
                "non-stock evaluation; deferring to Python"
            )
    return None


def _reshape_nsig_for_broadcast(arr: np.ndarray, n_svar: int, n_nodes: int, n_modes: int) -> np.ndarray:
    if arr.ndim == 1:
        shape_map = {
            n_svar: (n_svar, 1, 1),
            n_nodes: (1, n_nodes, 1),
            n_modes: (1, 1, n_modes),
        }
        new_shape = shape_map.get(arr.shape[0])
        return arr.reshape(new_shape) if new_shape is not None else arr
    if arr.ndim == 2:
        shape_map_2d = {
            (n_svar, n_nodes): (n_svar, n_nodes, 1),
            (n_svar, 1): (n_svar, 1, 1),
            (1, n_nodes): (1, n_nodes, 1),
            (n_nodes, n_modes): (1, n_nodes, n_modes),
        }
        new_shape = shape_map_2d.get(arr.shape)
        return arr.reshape(new_shape) if new_shape is not None else arr
    return arr


def _broadcast_masked_nsig(
    arr: np.ndarray, n_svar: int, n_nodes: int, n_modes: int, state_variable_mask, classic_broadcast: bool
) -> Optional[np.ndarray]:
    if state_variable_mask is None:
        return None
    mb = np.asarray(state_variable_mask, dtype=bool).ravel()
    if mb.size != int(n_svar) or np.all(mb):
        return None
    n_int = int(mb.sum())
    if classic_broadcast and not (arr.ndim == 3 and arr.shape[0] == n_int):
        return None
    if not classic_broadcast and arr.shape[0] != n_int:
        return None
    sub = _broadcast_nsig_array(arr, n_int, n_nodes, n_modes, None, classic_broadcast=classic_broadcast)
    full = np.zeros((int(n_svar), int(n_nodes), int(n_modes)), dtype=np.float32)
    full[mb, :, :] = sub
    return np.ascontiguousarray(full, dtype=np.float32)


def _broadcast_nsig_array(
    nsig_raw,
    n_svar: int,
    n_nodes: int,
    n_modes: int,
    state_variable_mask=None,
    *,
    classic_broadcast: bool = False,
) -> np.ndarray:
    """Broadcast TVB ``noise.nsig`` cleanly to ``(n_svar, n_nodes, n_modes)`` float32.

    When ``classic_broadcast=True`` (configured classic ``Simulator`` after
    ``_configure_integrator_noise``), uses exact NumPy right-aligned broadcasting
    matching Python ``noise.gfun(X) * dW`` without ambiguous axis guessing.
    """
    target_shape = (int(n_svar), int(n_nodes), int(n_modes))
    arr_f64 = np.asarray(nsig_raw, dtype=np.float64)
    if arr_f64.size == 0 or not np.all(np.isfinite(arr_f64)) or np.any(arr_f64 < 0.0):
        raise ValueError("noise.nsig entries must be non-empty, finite, and >= 0.")
    arr = arr_f64.astype(np.float32, copy=False)
    if arr.ndim == 0 or arr.size == 1:
        return np.full(target_shape, float(arr.ravel()[0]), dtype=np.float32)
    masked = _broadcast_masked_nsig(arr, n_svar, n_nodes, n_modes, state_variable_mask, classic_broadcast)
    if masked is not None:
        return masked
    if not classic_broadcast:
        arr = _reshape_nsig_for_broadcast(arr, n_svar, n_nodes, n_modes)
    try:
        out = np.broadcast_to(arr, target_shape).copy()
    except ValueError as exc:
        raise ValueError(
            f"Incompatible noise.nsig shape {np.asarray(nsig_raw).shape} for target shape {target_shape}."
        ) from exc
    return np.ascontiguousarray(out, dtype=np.float32)


def _lower_noise_rng(noise, spec: ir.NoiseSpec, rng_mode: str) -> None:
    if rng_mode == "numpy":
        spec.rng_kind = ir.RngKind.NumPyMT19937
        rs = getattr(noise, "random_stream", None)
        if rs is not None:
            spec.mt_state = _extract_mt_state(rs)
            spec.has_mt_state = True
        else:
            spec.has_mt_state = False
        return
    spec.rng_kind = ir.RngKind.Philox4x32
    spec.has_mt_state = False


def _lower_noise(
    noise,
    n_svar: int,
    n_nodes: int,
    n_modes: int,
    rng_mode: str = "numpy",
    *,
    state_variable_mask=None,
    classic_broadcast: bool = False,
) -> ir.NoiseSpec:
    """Lower a TVB ``Noise`` instance to a typed ``ir.NoiseSpec``."""
    spec = ir.NoiseSpec()
    if noise is None:
        spec.kind = _noise_kind_disabled()
        spec.rng_kind = _rng_kind_disabled()
        return spec
    if isinstance(noise, ir.NoiseSpec):
        return noise
    if rng_mode not in ("numpy", "philox"):
        raise ValueError(f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'.")

    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import noise as tvb_noise

    if isinstance(noise, tvb_noise.Multiplicative):
        eq = getattr(noise, "b", None)
        if isinstance(eq, tvb_eq.HRFKernelEquation):
            raise NotImplementedError(
                f"HRFKernelEquation {type(eq).__name__!r} cannot be used as pointwise "
                "Multiplicative.b noise equation (array-wide normalization is ill-defined pointwise)."
            )
        spec.kind = ir.NoiseKind.Multiplicative
        spec.mul_equation = _lower_equation(eq)
    elif isinstance(noise, tvb_noise.Additive):
        spec.kind = ir.NoiseKind.Additive
    else:
        raise NotImplementedError(f"Unsupported noise class {type(noise).__name__} for TVB C++ IR.")

    spec.nsig = _broadcast_nsig_array(
        noise.nsig, int(n_svar), int(n_nodes), int(n_modes),
        state_variable_mask=state_variable_mask, classic_broadcast=classic_broadcast,
    ).ravel()
    ntau_arr = np.asarray(getattr(noise, "ntau", 0.0), dtype=np.float64).ravel()
    if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
        raise ValueError(f"noise.ntau must be a finite scalar >= 0, got {getattr(noise, 'ntau', None)!r}.")
    ntau = float(ntau_arr[0])
    spec.ntau = ntau
    spec.seed = int(getattr(noise, "noise_seed", 42))
    _lower_noise_rng(noise, spec, rng_mode)
    if ntau > 0.0 and getattr(noise, "_eta", None) is not None:
        spec.init_eta = np.ascontiguousarray(noise._eta, dtype=np.float64).ravel()
    return spec



@dataclasses.dataclass(frozen=True)
class _CustomModelInfo:
    """Model metadata adapter for runtime ``dfungen``-compiled custom models or NeuralODE."""

    name: str
    id: int
    n_svar: int
    n_cvar: int
    n_parm: int
    parm_names: Tuple[str, ...]
    derived_size: int = 0
    n_lc_channels: int = 0
    custom_kernel: object = None
    neural_ode_spec: object = None


def _is_neural_ode_model(model) -> bool:
    """Return True if *model* is a built-in ``tvb.simulator.models.NeuralODE`` instance."""
    from tvb.simulator.models.neural_ode import NeuralODE

    return isinstance(model, NeuralODE)


def _neural_ode_model_info(model) -> _CustomModelInfo:
    spec = model.to_neural_ode_spec()
    return _CustomModelInfo(
        name="NeuralODE",
        id=13,
        n_svar=int(model.nvar),
        n_cvar=int(model.n_cvar),
        n_parm=int(model.n_parm),
        parm_names=tuple(str(p) for p in model.param_names),
        derived_size=0,
        n_lc_channels=int(model.n_lc_channels),
        custom_kernel=None,
        neural_ode_spec=spec,
    )


_CUSTOM_DFUN_CACHE: Dict[Tuple[str, int], object] = {}



def _lookup_model_info(model, *, allow_custom: bool = False):
    """Resolve a TVB model instance against ``ir.ModelRegistry`` (or NeuralODE / ExprVm)."""
    if _is_neural_ode_model(model):
        return _neural_ode_model_info(model)
    model_name = type(model).__name__
    info = ir.find_model_by_name(model_name)
    if info is not None:
        if info.id < ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID:
            if allow_custom:
                from . import expr_compiler

                expr_compiler._validate_against_builtin(model, info)
            return info
        if not allow_custom:
            raise NotImplementedError(
                f"Custom model {model_name!r} requires allow_custom=True."
            )
        from . import expr_compiler

        return expr_compiler.ensure_custom_expr_model(model)
    if not allow_custom:
        raise NotImplementedError(
            f"Model {model_name!r} is not registered in TVB C++ ModelRegistry."
        )
    # Lazy import avoids circularity between expr_compiler and _ir_lowering_network.
    from . import expr_compiler

    return expr_compiler.ensure_custom_expr_model(model)



def _pack_indexed_param(
    model_work, model_name: str, key: str, n_nodes: int, indexed_counts: Dict[str, int], out_dtype
):
    base, idx_s = key.split(":", 1)
    idx = int(idx_s)
    n_coeff = indexed_counts.get(base, idx + 1)
    raw = np.asarray(getattr(model_work, base), dtype=out_dtype)
    if model_name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder") and base in ("P_e", "P_i"):
        if raw.shape == (10,):
            return float(raw[idx])
        if raw.shape == (10, 1):
            return float(raw[idx, 0])
        raise ValueError(f"{model_name}.{base}: expected shape (10,) or (10, 1), got {raw.shape}")
    if raw.ndim == 1:
        if idx >= raw.size:
            raise ValueError(f"{model_name}.{base}: index {idx} out of range for shape {raw.shape}")
        return float(raw[idx])
    if raw.ndim == 2 and raw.shape[1] == 1 and n_coeff > 1 and raw.shape[0] >= n_coeff and raw.shape[0] > idx:
        return float(raw[idx, 0])
    if raw.ndim == 2 and raw.shape[0] == n_nodes and raw.shape[1] > idx:
        return raw[:, idx]
    if raw.ndim == 2 and raw.shape[0] == 1 and raw.shape[1] > idx:
        return float(raw[0, idx])
    raise ValueError(
        f"{model_name}.{base}: expected 1D coefficient array or (n_nodes={n_nodes}, n_coeff) with n_coeff > {idx}, got shape {raw.shape}"
    )


def _pack_scalar_param(model, model_work, model_name: str, key: str, n_nodes: int, out_dtype):
    val = getattr(model_work, key, None)
    if val is None and hasattr(model_work, "update_derived_parameters"):
        if model_work is model:
            model_work = copy.copy(model)
        model_work.update_derived_parameters()
        val = getattr(model_work, key, None)
    if val is None:
        raise ValueError(f"{model_name}.{key}: parameter attribute is missing or None (did you call model.configure()?)")
    raw = np.asarray(val, dtype=out_dtype)
    flat = raw.ravel()
    if flat.size == 1:
        return float(flat[0]), model_work
    if flat.size == n_nodes and (raw.ndim <= 1 or raw.squeeze().ndim <= 1):
        return flat, model_work
    raise ValueError(
        f"{model_name}.{key}: expected length 1 or {n_nodes} (n_nodes), got shape {raw.shape} (size {flat.size})"
    )


def _pack_model_params(model, n_nodes: int, model_info=None, dtype=np.float32) -> np.ndarray:
    """Pack model parameters in ``model_info.parm_names`` order to ``(n_nodes, n_parm)``.

    Supports ``'<attr>:<idx>'`` array-element expansion (Zerlaut ``P_e:k`` / ``P_i:k``,
    CerebellarMF ``P_grc:k`` / etc.), broadcasts scalar/length-1 attributes across
    *n_nodes*, and preserves per-node spatial parameter vectors.
    """
    if _is_neural_ode_model(model):
        return model.pack_conditioning_params(int(n_nodes))
    if model_info is None:
        model_info = _lookup_model_info(model, allow_custom=True)
    names = [str(p) for p in model_info.parm_names]
    n_nodes = int(n_nodes)
    out_dtype = np.dtype(dtype)
    out = np.empty((n_nodes, len(names)), dtype=out_dtype)
    model_work = model
    model_name = type(model).__name__
    indexed_counts: Dict[str, int] = {}
    for key in names:
        if ":" in key:
            base, idx_s = key.split(":", 1)
            indexed_counts[base] = max(indexed_counts.get(base, 0), int(idx_s) + 1)

    for col_i, key in enumerate(names):
        if ":" in key:
            out[:, col_i] = _pack_indexed_param(model_work, model_name, key, n_nodes, indexed_counts, out_dtype)
        else:
            out[:, col_i], model_work = _pack_scalar_param(model, model_work, model_name, key, n_nodes, out_dtype)
    return np.ascontiguousarray(out, dtype=out_dtype)


def pack_model_params(model, n_nodes: int = 1, model_info=None, dtype=np.float32) -> np.ndarray:
    """Pack model parameters in ``model_info.parm_names`` order to ``(n_nodes, n_parm)``."""
    return _pack_model_params(model, int(n_nodes), model_info=model_info, dtype=dtype)


def _parse_voi_expr(voi, svar_names: Tuple[str, ...], model_name: str) -> ir.VoiTerm:
    if isinstance(voi, (int, np.integer)):
        return ir.VoiTerm(ir.VoiOp.Select, int(voi), 0)
    expr = str(voi).replace(" ", "")
    if expr in svar_names:
        return ir.VoiTerm(ir.VoiOp.Select, svar_names.index(expr), 0)
    for sep, op in (("+", ir.VoiOp.Sum), ("-", ir.VoiOp.Diff)):
        if sep in expr[1:]:
            lhs, rhs = expr.split(sep, 1)
            if lhs in svar_names and rhs in svar_names:
                return ir.VoiTerm(op, svar_names.index(lhs), svar_names.index(rhs))
            break
    raise ValueError(
        f"Unsupported variables_of_interest expression {voi!r} for {model_name} (state_variables={svar_names})"
    )


def _extract_voi_specs(model) -> List[ir.VoiTerm]:
    """Parse ``model.variables_of_interest`` into typed ``ir.VoiTerm`` entries."""
    svar_names = tuple(str(s) for s in model.state_variables)
    model_name = type(model).__name__
    return [_parse_voi_expr(voi, svar_names, model_name) for voi in model.variables_of_interest]


def _extract_cfun_param_scalar(
    cfun_name: str, attr_name: str, val, n_src_cvars: int, broadcast_shape: Optional[Tuple[int, int, int]]
) -> float:
    if val is None:
        if cfun_name == "Kuramoto" and attr_name == "inv_N":
            return (1.0 / float(n_src_cvars)) if n_src_cvars > 0 else 1.0
        return 1.0
    arr = np.asarray(val)
    flat = arr.ravel()
    if flat.size == 0:
        raise ValueError(f"Coupling {cfun_name}.{attr_name} must be non-empty.")
    if flat.size > 1 and not np.all(flat == flat[0]):
        raise NotImplementedError(
            f"Coupling {cfun_name}.{attr_name} has non-uniform array values (shape {arr.shape}); "
            "spatialized/per-node coupling parameters are not supported by TVB C++ IR."
        )
    if broadcast_shape is not None and arr.ndim > 0 and flat.size > 1:
        try:
            np.broadcast_to(arr, broadcast_shape)
        except ValueError as exc:
            raise ValueError(
                f"Coupling {cfun_name}.{attr_name} shape {arr.shape} is not broadcast-compatible with {broadcast_shape}."
            ) from exc
    fval = float(flat[0])
    if not math.isfinite(fval):
        raise ValueError(f"Coupling {cfun_name}.{attr_name} must be finite, got {fval!r}.")
    return fval


def _extract_cfun_params_array(
    cfun,
    n_src_cvars: int = 1,
    *,
    broadcast_shape: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Pack coupling function scalar parameters in C++ kernel slot order.

    Rejects non-uniform per-node/spatialized coupling parameter arrays instead
    of silently truncating to element ``[0]``. When *broadcast_shape* is given,
    also verifies NumPy broadcast compatibility of uniform multi-element arrays
    against ``(n_cvar, n_nodes, n_modes)``.
    """
    _, cfun_name = _resolve_stock_coupling_base(cfun)
    if cfun_name not in _IR_CFUN_PARAM_ATTRS:
        raise NotImplementedError(f"Unsupported coupling class {type(cfun).__name__!r} for TVB C++ IR.")
    attrs = _IR_CFUN_PARAM_ATTRS[cfun_name]
    params = np.zeros(max(idx for _, idx in attrs) + 1, dtype=np.float32)
    for attr_name, idx in attrs:
        params[idx] = _extract_cfun_param_scalar(
            cfun_name, attr_name, getattr(cfun, attr_name, None), n_src_cvars, broadcast_shape
        )
    return np.ascontiguousarray(params, dtype=np.float32)


def _simple_coupling_kind(cfun_name: str):
    return {
        "Linear": ir.CouplingKind.Linear,
        "Scaling": ir.CouplingKind.Scaling,
        "Sigmoidal": ir.CouplingKind.Sigmoidal,
        "Difference": ir.CouplingKind.Difference,
        "Kuramoto": ir.CouplingKind.Kuramoto,
        "HyperbolicTangent": ir.CouplingKind.HyperbolicTangent,
    }.get(cfun_name)


def _pack_presigmoidal_classic(cfun, params: np.ndarray, n_src_cvars: int) -> Tuple[ir.CouplingKind, np.ndarray]:
    dyn_arr = np.asarray(getattr(cfun, "dynamic", False)).ravel()
    if dyn_arr.size == 0 or (dyn_arr.size > 1 and not np.all(dyn_arr == dyn_arr[0])):
        raise NotImplementedError("PreSigmoidal.dynamic must be a uniform scalar boolean.")
    if bool(dyn_arr[0]):
        if int(n_src_cvars) != 2:
            raise ValueError(f"PreSigmoidal(dynamic=True) requires exactly 2 coupling variables (len(model.cvar) == 2), got {int(n_src_cvars)}.")
        return ir.CouplingKind.PreSigmoidalClassicDynamic, params
    params_static = params.copy()
    params_static[5] = 0.0
    return ir.CouplingKind.PreSigmoidal, params_static


def _pack_classic_coupling(
    cfun,
    n_src_cvars: int = 1,
    *,
    broadcast_shape: Optional[Tuple[int, int, int]] = None,
) -> Tuple[ir.CouplingKind, np.ndarray]:
    """Map a classic ``tvb.simulator.coupling`` instance to ``(CouplingKind, params)``."""
    if cfun is None:
        return _coupling_kind_none(), np.zeros(0, dtype=np.float32)
    hook_err = _check_classic_coupling_hooks(cfun)
    if hook_err is not None:
        raise ValueError(hook_err)
    _, cfun_name = _resolve_stock_coupling_base(cfun)
    params = _extract_cfun_params_array(cfun, n_src_cvars=n_src_cvars, broadcast_shape=broadcast_shape)
    simple = _simple_coupling_kind(cfun_name)
    if simple is not None:
        return simple, params
    if cfun_name == "SigmoidalJansenRit":
        if int(n_src_cvars) != 2:
            raise ValueError(f"SigmoidalJansenRit requires exactly 2 coupling variables (len(model.cvar) == 2), got {int(n_src_cvars)}.")
        return ir.CouplingKind.SigmoidalJansenRit, params
    if cfun_name == "PreSigmoidal":
        return _pack_presigmoidal_classic(cfun, params, n_src_cvars)
    raise NotImplementedError(f"Unsupported classic coupling class {cfun_name!r} for TVB C++ IR.")


def _pack_mosaic_coupling(cfun, n_src_cvars: int = 1) -> Tuple[ir.CouplingKind, np.ndarray]:
    """Map a mosaic ``tvb.simulator.mosaic.coupling`` instance to ``(CouplingKind, params)``."""
    if cfun is None:
        return _coupling_kind_none(), np.zeros(0, dtype=np.float32)
    cfun_name = type(cfun).__name__
    params = _extract_cfun_params_array(cfun, n_src_cvars=n_src_cvars)
    simple = _simple_coupling_kind(cfun_name)
    if simple is not None:
        return simple, params
    if cfun_name == "SigmoidalJansenRit":
        use_classic = bool(np.asarray(getattr(cfun, "use_classic", 1)).ravel()[0])
        if use_classic and int(n_src_cvars) == 2:
            return ir.CouplingKind.SigmoidalJansenRit, params
        if use_classic:
            params = params.copy()
            params[0] *= params[0]
        return ir.CouplingKind.SigmoidalJansenRitLegacy, params
    if cfun_name == "PreSigmoidal":
        is_dynamic = bool(np.asarray(getattr(cfun, "dynamic", 0)).ravel()[0])
        if is_dynamic and int(n_src_cvars) >= 2:
            return ir.CouplingKind.PreSigmoidalMosaicDynamic, params
        return ir.CouplingKind.PreSigmoidal, params[:5].copy()
    raise NotImplementedError(f"Unsupported mosaic coupling class {cfun_name!r} for TVB C++ IR.")


def _lower_integrator(integ) -> ir.IntegratorKind:
    """Map a TVB integrator instance to ``ir.IntegratorKind``."""
    from tvb.simulator import integrators as tvb_integ

    if isinstance(integ, tvb_integ.SciPyODEBase):
        raise NotImplementedError(
            f"TVB C++ IR does not support SciPy adaptive integrator {type(integ).__name__}."
        )
    if isinstance(integ, tvb_integ.EulerStochastic):
        return ir.IntegratorKind.EulerStochastic
    if isinstance(integ, tvb_integ.EulerDeterministic):
        return ir.IntegratorKind.Euler
    if isinstance(integ, tvb_integ.HeunStochastic):
        return ir.IntegratorKind.HeunStochastic
    if isinstance(integ, tvb_integ.HeunDeterministic):
        return ir.IntegratorKind.Heun
    if isinstance(integ, tvb_integ.RungeKutta4thOrderDeterministic):
        return ir.IntegratorKind.RK4
    if isinstance(integ, tvb_integ.IdentityStochastic):
        return ir.IntegratorKind.IdentityStochastic
    if isinstance(integ, tvb_integ.Identity):
        return ir.IntegratorKind.Identity
    raise NotImplementedError(
        f"Unsupported integrator {type(integ).__name__} for TVB C++ IR."
    )


def _parse_scalar_bound(raw, label: str) -> Optional[float]:
    """Validate a single scalar state-variable bound entry (``None`` / ``NaN`` => unbounded)."""
    if raw is None:
        return None
    arr = np.asarray(raw)
    if arr.ndim > 0 and arr.size != 1:
        raise NotImplementedError(
            f"{label}: non-scalar per-node/per-mode state_variable_boundaries "
            f"(shape {arr.shape}) are not supported by TVB C++ IR."
        )
    if arr.size == 0:
        raise ValueError(f"{label}: empty bound entry.")
    val = float(arr.ravel()[0])
    if math.isnan(val):
        return None
    return val


def _assign_single_sv_bound(arr: np.ndarray, idx: int, val: Optional[float], bad_inf_sign: float, err_msg: str) -> bool:
    if val is None:
        return False
    if math.isinf(val) and (val * bad_inf_sign) > 0.0:
        raise ValueError(err_msg)
    if math.isfinite(val) and abs(val) <= _F32_MAX:
        arr[idx] = np.float32(val)
        return True
    return False


def _apply_sv_bound_pair(
    sv_lo: np.ndarray, sv_hi: np.ndarray, idx: int, lo_val: Optional[float], hi_val: Optional[float], key_label
) -> bool:
    b_lo = _assign_single_sv_bound(sv_lo, idx, lo_val, 1.0, f"Invalid +inf lower bound for {key_label!r}.")
    b_hi = _assign_single_sv_bound(sv_hi, idx, hi_val, -1.0, f"Invalid -inf upper bound for {key_label!r}.")
    if np.isfinite(sv_lo[idx]) and np.isfinite(sv_hi[idx]) and sv_lo[idx] > sv_hi[idx]:
        raise ValueError(f"Inverted state variable bounds for {key_label!r}: lo={sv_lo[idx]} > hi={sv_hi[idx]}.")
    return b_lo or b_hi


def _read_integ_bounds_raw(integrator, prefer_cached: bool):
    use_cached = prefer_cached and "_integration_state_variable_boundaries" in vars(integrator)
    if use_cached:
        return (
            getattr(integrator, "_integration_state_variable_boundaries", None),
            getattr(integrator, "_bounded_integration_state_variable_indices", None),
            True,
        )
    return (
        getattr(integrator, "state_variable_boundaries", None),
        getattr(integrator, "bounded_state_variable_indices", None),
        False,
    )


def _extract_integrator_sv_bounds(
    integrator, n_svar_i: int, sv_lo: np.ndarray, sv_hi: np.ndarray, prefer_cached: bool
) -> tuple[bool, bool]:
    integ_bounds, integ_idx, use_cached = _read_integ_bounds_raw(integrator, prefer_cached)
    if integ_bounds is None:
        return False, use_cached
    bounds_arr = np.asarray(integ_bounds, dtype=object)
    if integ_idx is None:
        if bounds_arr.size > 0:
            raise ValueError("integrator.state_variable_boundaries is set without bounded_state_variable_indices.")
        return False, False
    idx_arr = np.asarray(integ_idx).ravel()
    if idx_arr.size == 0:
        if bounds_arr.size > 0:
            raise ValueError("integrator.state_variable_boundaries is non-empty while bounded_state_variable_indices is empty.")
        return False, use_cached
    if bounds_arr.ndim != 2 or bounds_arr.shape != (idx_arr.size, 2):
        raise NotImplementedError(
            f"integrator.state_variable_boundaries has unsupported shape {bounds_arr.shape} "
            f"for {idx_arr.size} bounded indices; expected 2D (n_bounded, 2) scalar bounds."
        )
    any_bound = False
    for pos, raw_idx in enumerate(idx_arr):
        idx = int(raw_idx)
        if idx < 0 or idx >= n_svar_i:
            raise ValueError(f"integrator.bounded_state_variable_indices[{pos}]={idx} out of range [0, {n_svar_i}).")
        lo_val = _parse_scalar_bound(bounds_arr[pos, 0], f"integrator.state_variable_boundaries[{pos}, 0]")
        hi_val = _parse_scalar_bound(bounds_arr[pos, 1], f"integrator.state_variable_boundaries[{pos}, 1]")
        any_bound = _apply_sv_bound_pair(sv_lo, sv_hi, idx, lo_val, hi_val, idx) or any_bound
    return any_bound, True


def _extract_sv_bounds(
    model,
    n_svar: int,
    integrator=None,
    *,
    prefer_cached: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract float32 state variable bounds (NaN = unbounded).

    When *prefer_cached* is ``True`` (configured classic ``Simulator``), reads
    Python's cached ``integrator._bounded_integration_state_variable_indices`` /
    ``integrator._integration_state_variable_boundaries`` first when present so
    post-``configure()`` mutations match classic Python's
    ``integration_bound_and_clamp()``. Otherwise reads
    ``integrator.bounded_state_variable_indices`` /
    ``integrator.state_variable_boundaries`` and falls back to
    ``model.state_variable_boundaries``.
    """
    n_svar_i = int(n_svar)
    sv_lo = np.full(n_svar_i, np.nan, dtype=np.float32)
    sv_hi = np.full(n_svar_i, np.nan, dtype=np.float32)
    if integrator is not None:
        any_bound, handled = _extract_integrator_sv_bounds(integrator, n_svar_i, sv_lo, sv_hi, prefer_cached)
        if handled:
            return (sv_lo, sv_hi) if any_bound else (None, None)

    svb = getattr(model, "state_variable_boundaries", None)
    if not svb:
        return None, None
    any_bound = False
    svar_names = tuple(str(s) for s in model.state_variables)
    for sv_name, bounds in svb.items():
        idx = svar_names.index(sv_name)
        lo_val = _parse_scalar_bound(bounds[0], f"model.state_variable_boundaries[{sv_name!r}][0]")
        hi_val = _parse_scalar_bound(bounds[1], f"model.state_variable_boundaries[{sv_name!r}][1]")
        any_bound = _apply_sv_bound_pair(sv_lo, sv_hi, idx, lo_val, hi_val, sv_name) or any_bound
    return (sv_lo, sv_hi) if any_bound else (None, None)


def _read_raw_clamps(integrator, prefer_cached: bool):
    use_cached = prefer_cached and (
        "_clamped_integration_state_variable_values" in vars(integrator)
        or "_integration_state_variable_clamp" in vars(integrator)
    )
    if not use_cached:
        return (
            getattr(integrator, "clamped_state_variable_values", None),
            getattr(integrator, "clamped_state_variable_indices", None),
        )
    vals = getattr(integrator, "_clamped_integration_state_variable_values", None)
    if vals is None and "_integration_state_variable_clamp" in vars(integrator):
        vals = getattr(integrator, "_integration_state_variable_clamp", None)
    return vals, getattr(integrator, "_clamped_integration_state_variable_indices", None)


def _validate_clamp_indices(vals, raw_idx, n_svar: Optional[int]) -> Optional[np.ndarray]:
    cidx = np.asarray(raw_idx, dtype=np.int32).ravel() if raw_idx is not None else np.zeros(0, dtype=np.int32)
    if cidx.size == 0:
        if np.asarray(vals).size > 0:
            msg = (
                "integrator.clamped_state_variable_values is set without clamped_state_variable_indices."
                if raw_idx is None
                else "integrator.clamped_state_variable_values is non-empty while clamped_state_variable_indices is empty."
            )
            raise ValueError(msg)
        return None
    if n_svar is not None:
        for pos, sv_i in enumerate(cidx):
            if not (0 <= int(sv_i) < int(n_svar)):
                raise ValueError(f"integrator.clamped_state_variable_indices[{pos}]={int(sv_i)} out of range [0, {int(n_svar)}).")
    return cidx


def _extract_clamps(
    integrator,
    n_nodes: int,
    n_modes: int,
    n_svar: Optional[int] = None,
    *,
    prefer_cached: bool = False,
) -> Tuple[List[int], np.ndarray]:
    """Extract optional state variable clamps from an integrator."""
    vals, raw_idx = _read_raw_clamps(integrator, prefer_cached)
    if vals is None:
        return [], np.zeros(0, dtype=np.float32)
    cidx = _validate_clamp_indices(vals, raw_idx, n_svar)
    if cidx is None:
        return [], np.zeros(0, dtype=np.float32)
    vals_arr = np.asarray(vals, dtype=np.float32)
    if not np.all(np.isfinite(vals_arr)):
        raise ValueError("integrator.clamped_state_variable_values must be finite.")
    cval = np.broadcast_to(vals_arr, (int(cidx.size), int(n_nodes), int(n_modes))).copy()
    return [int(i) for i in cidx], np.ascontiguousarray(cval, dtype=np.float32).ravel()


def _nnz_history_to_csr(hist, n_rois: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    nnz_w = getattr(hist, "nnz_weights", None)
    nnz_d = getattr(hist, "nnz_idelays", None)
    nnz_r = getattr(hist, "nnz_row_el_idx", None)
    nnz_c = getattr(hist, "nnz_col_el_idx", None)
    if nnz_w is None or nnz_d is None or nnz_r is None or nnz_c is None:
        return None
    w_arr = np.asarray(nnz_w, dtype=np.float32).ravel()
    d_arr = np.asarray(nnz_d, dtype=np.int32).ravel()
    r_arr = np.asarray(nnz_r, dtype=np.int32).ravel()
    c_arr = np.asarray(nnz_c, dtype=np.int32).ravel()
    if not (w_arr.size == d_arr.size == r_arr.size == c_arr.size):
        return None
    nz = w_arr.astype(bool)
    if not np.all(nz):
        w_arr, d_arr, r_arr, c_arr = w_arr[nz], d_arr[nz], r_arr[nz], c_arr[nz]
    if r_arr.size > 1 and not np.all(r_arr[:-1] <= r_arr[1:]):
        order = np.lexsort((c_arr, r_arr))
        w_arr, d_arr, r_arr, c_arr = w_arr[order], d_arr[order], r_arr[order], c_arr[order]
    counts = np.bincount(r_arr, minlength=n_rois).astype(np.int32)
    indptr = np.zeros(n_rois + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return (
        np.ascontiguousarray(w_arr, dtype=np.float32),
        np.ascontiguousarray(c_arr, dtype=np.int32),
        indptr,
        np.ascontiguousarray(d_arr, dtype=np.int32),
    )


def _classic_history_to_csr(sim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract CSR ``(weights, indices, indptr, idelays)`` from configured classic history."""
    from tvb.simulator import coupling as tvb_coupling

    hist = getattr(sim, "history", None)
    conn = sim.connectivity
    if hist is not None and not isinstance(sim.coupling, tvb_coupling.PreSigmoidal):
        res = _nnz_history_to_csr(hist, int(conn.number_of_regions))
        if res is not None:
            return res
    w_src = getattr(hist, "weights", None) if hist is not None else None
    d_src = getattr(hist, "delays", None) if hist is not None else None
    return _dense_to_csr(conn.weights if w_src is None else w_src, conn.idelays if d_src is None else d_src)


def _dense_to_csr(weights: np.ndarray, idelays: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert dense ``(n_tgt, n_src)`` weights and integer delays into zero-stripped CSR."""
    w = np.asarray(weights, dtype=np.float32)
    d = np.asarray(idelays, dtype=np.int32)
    if w.ndim != 2 or d.shape != w.shape:
        raise ValueError(
            f"Expected matching 2D weights and idelays matrices, got {w.shape} and {d.shape}."
        )
    n_tgt = int(w.shape[0])
    indptr = np.zeros(n_tgt + 1, dtype=np.int32)
    idx_chunks = []
    w_chunks = []
    d_chunks = []
    for row in range(n_tgt):
        cols = np.flatnonzero(w[row])
        if cols.size:
            idx_chunks.append(cols.astype(np.int32, copy=False))
            w_chunks.append(w[row, cols].astype(np.float32, copy=False))
            d_chunks.append(d[row, cols].astype(np.int32, copy=False))
        indptr[row + 1] = indptr[row] + int(cols.size)

    if idx_chunks:
        indices = np.ascontiguousarray(np.concatenate(idx_chunks), dtype=np.int32)
        w_data = np.ascontiguousarray(np.concatenate(w_chunks), dtype=np.float32)
        d_data = np.ascontiguousarray(np.concatenate(d_chunks), dtype=np.int32)
    else:
        indices = np.zeros(0, dtype=np.int32)
        w_data = np.zeros(0, dtype=np.float32)
        d_data = np.zeros(0, dtype=np.int32)
    return w_data, indices, indptr, d_data



def _resolve_classic_n_steps(sim, simulation_length: Optional[float], n_steps: Optional[int]) -> int:
    """Resolve integration step count matching ``tvb.simulator.Simulator.__call__``."""
    if n_steps is not None:
        if not np.issubdtype(type(n_steps), np.integer):
            raise TypeError(f"Incorrect type for n_steps: {type(n_steps)}, expected integer")
        resolved = int(n_steps)
        if resolved < 0:
            raise ValueError(f"n_steps must be >= 0, got {resolved}")
        return resolved
    sim_len = float(simulation_length) if simulation_length is not None else float(sim.simulation_length)
    dt = float(sim.integrator.dt)
    return int(math.ceil(sim_len / dt))


def _lower_classic_derived_and_masks(sn: ir.SubnetSpec, model, model_info, n_nodes: int, n_modes: int, sim, rng_mode: str) -> None:
    from tvb.simulator import integrators as tvb_integ
    expected_derived = _expected_derived_size(model_info, n_modes)
    if expected_derived > 0:
        packed_derived = np.ascontiguousarray(dfungen.pack_derived_data(model), dtype=np.float32).ravel()
        if packed_derived.size != expected_derived:
            raise ValueError(
                f"{model_info.name}: packed derived_data size ({packed_derived.size}) "
                f"!= expected ({expected_derived}) for number_of_modes={n_modes}."
            )
        if not np.all(np.isfinite(packed_derived)):
            raise ValueError(f"{model_info.name}: packed derived_data contains non-finite values.")
        sn.derived_data = packed_derived

    sv_mask = getattr(model, "state_variable_mask", None)
    if sv_mask is not None:
        mask_bool = np.asarray(sv_mask, dtype=bool).ravel()
        if mask_bool.size == int(model_info.n_svar) and not np.all(mask_bool):
            sn.state_variable_mask = np.ascontiguousarray(mask_bool, dtype=np.uint8)

    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        sn.noise = _lower_noise(
            sim.integrator.noise, int(model_info.n_svar), n_nodes, n_modes,
            rng_mode=rng_mode, state_variable_mask=sv_mask, classic_broadcast=True,
        )

    sv_lo, sv_hi = _extract_sv_bounds(model, int(model_info.n_svar), integrator=sim.integrator, prefer_cached=True)
    if sv_lo is not None:
        sn.sv_lo, sn.sv_hi = sv_lo, sv_hi

    clamp_idx, clamp_val = _extract_clamps(
        sim.integrator, n_nodes, n_modes, n_svar=int(model_info.n_svar), prefer_cached=True
    )
    if clamp_idx:
        sn.clamp_idx, sn.clamp_val = clamp_idx, clamp_val


def _lower_classic_surface(sn: ir.SubnetSpec, sim, model_info, region_mapping, n_nodes: int, n_rois: int) -> None:
    sn.surface_map = ir.SurfaceRegionMapSpec(
        n_rois=n_rois, n_vertices=int(sim.surface.number_of_vertices), region_mapping=region_mapping,
    )
    if not _model_uses_local_coupling(model_info):
        return
    lc_mat = sim.surface.prepare_local_coupling(n_nodes)
    if lc_mat is None or isinstance(lc_mat, (int, float)):
        return
    lc_csr = lc_mat.tocsr().copy()
    lc_csr.sum_duplicates()
    lc_csr.sort_indices()
    lc_csr.eliminate_zeros()
    if lc_csr.nnz > 0:
        sn.local_coupling = ir.LocalCouplingSpec(
            weights=np.ascontiguousarray(lc_csr.data, dtype=np.float32),
            indices=np.ascontiguousarray(lc_csr.indices, dtype=np.int32),
            indptr=np.ascontiguousarray(lc_csr.indptr, dtype=np.int32),
        )


def _classic_stim_time_grid(sim, n_steps_resolved: int, dt: float, t0: float, step_offset: int, cont_flag: bool, stim_t0) -> np.ndarray:
    if not cont_flag and stim_t0 is None:
        py_time = np.r_[0.0 : float(sim.simulation_length) : dt]
        if len(py_time) >= n_steps_resolved:
            return py_time
    return t0 + (step_offset + np.arange(n_steps_resolved, dtype=np.float64)) * dt


def _prepare_classic_stim_spatial(stim, sim, is_surface: bool, n_nodes: int) -> np.ndarray:
    from tvb.datatypes import patterns as tvb_patterns
    if getattr(stim, "_spatial_pattern", None) is None and hasattr(stim, "configure_space"):
        stim.configure_space(region_mapping=sim.surface.region_mapping) if is_surface else stim.configure_space()
    spatial = np.ascontiguousarray(stim.spatial_pattern, dtype=np.float32).ravel()
    if is_surface and isinstance(stim, tvb_patterns.StimuliSurface) and spatial.size == int(sim.surface.number_of_vertices) and spatial.size < n_nodes:
        padded = np.zeros(n_nodes, dtype=np.float32)
        padded[: spatial.size] = spatial
        spatial = padded
    if spatial.size != n_nodes:
        raise ValueError(f"Classic stimulus spatial_pattern size {spatial.size} != n_nodes ({n_nodes}).")
    return spatial


def _lower_classic_stimulus(
    sn: ir.SubnetSpec, sim, model, is_surface: bool, n_nodes: int,
    n_steps_resolved: int, dt: float, continuous_stimulus: bool, stim_t0: Optional[float],
) -> None:
    stim = getattr(sim, "stimulus", None)
    if stim is None:
        return
    stim_err = _check_classic_stimulus_hooks(stim)
    if stim_err is not None:
        raise NotImplementedError(stim_err)
    spatial = _prepare_classic_stim_spatial(stim, sim, is_surface, n_nodes)
    cont_flag = bool(continuous_stimulus)
    t0 = float(stim_t0) if stim_t0 is not None else 0.0
    step_offset = int(sim.current_step) if cont_flag else 0
    target_indices = list(dict.fromkeys(int(i) for i in np.atleast_1d(model.stvar)))
    temporal_eq_obj = getattr(stim, "temporal", None)
    use_analytic_stim = _is_stock_analytic_temporal_equation(temporal_eq_obj) and (
        cont_flag or type(temporal_eq_obj).__name__ != "PulseTrain"
    )
    if n_steps_resolved > 0 and (not use_analytic_stim or hasattr(stim, "configure_time")):
        stim.configure_time(_classic_stim_time_grid(sim, n_steps_resolved, dt, t0, step_offset, cont_flag, stim_t0).reshape((1, -1)))
    if use_analytic_stim:
        sn.stimuli = [
            ir.StimSpec(
                target=ir.StimTarget.StateDerivative, target_indices=target_indices,
                spatial_weights=spatial, discrete_temporal=np.zeros(0, dtype=np.float32),
                continuous_time=cont_flag, use_analytic_temporal=True,
                temporal_eq=_lower_equation(temporal_eq_obj), stim_dt=dt, stim_t0=t0,
            )
        ]
        return
    temporal = np.ascontiguousarray(stim.temporal_pattern, dtype=np.float32).ravel() if n_steps_resolved > 0 else np.zeros(0, dtype=np.float32)
    if n_steps_resolved > 0 and not cont_flag and stim_t0 is None and temporal.size > n_steps_resolved:
        temporal = np.ascontiguousarray(temporal[:n_steps_resolved], dtype=np.float32)
    st_spec = ir.StimSpec(ir.StimTarget.StateDerivative, target_indices, spatial, temporal, cont_flag)
    st_spec.discrete_step_offset = int(step_offset)
    sn.stimuli = [st_spec]


def _classic_lengths_and_cv(sim, indices: np.ndarray, indptr: np.ndarray, n_rois: int, w_size: int) -> tuple[np.ndarray, float]:
    from tvb.simulator import coupling as tvb_coupling
    lengths_data = np.empty(0, dtype=np.float32)
    cv_val = 0.0
    if isinstance(sim.coupling, tvb_coupling.PreSigmoidal) and w_size == 0:
        return lengths_data, cv_val
    conn_obj = getattr(sim, "connectivity", None)
    tl = getattr(conn_obj, "tract_lengths", None)
    if tl is not None and tl.ndim == 2 and tl.shape[0] == n_rois and w_size > 0:
        l_chunks = [np.asarray(tl[r_idx, indices[indptr[r_idx] : indptr[r_idx + 1]]], dtype=np.float32)
                    for r_idx in range(n_rois) if indptr[r_idx + 1] > indptr[r_idx]]
        if l_chunks:
            lengths_data = np.ascontiguousarray(np.concatenate(l_chunks), dtype=np.float32)
    sp_raw = getattr(conn_obj, "speed", None) if conn_obj is not None else None
    if sp_raw is not None:
        sp_val = float(np.asarray(sp_raw).ravel()[0])
        if np.isfinite(sp_val) and 0.0 < sp_val <= _F32_MAX:
            cv_val = float(np.float32(sp_val))
    return lengths_data, cv_val


def _classic_projection_channels(coupling_kind: ir.CouplingKind, model_cvars: List[int]) -> List[ir.ChannelSpec]:
    if coupling_kind == ir.CouplingKind.PreSigmoidalClassicDynamic:
        return [ir.ChannelSpec([int(model_cvars[0]), int(model_cvars[1])], 0, 1.0, int(model_cvars[0]))]
    if coupling_kind == ir.CouplingKind.SigmoidalJansenRit:
        return [
            ir.ChannelSpec(list(model_cvars), ci, 1.0, model_cvars[0] if model_cvars else 0)
            for ci in range(len(model_cvars))
        ]
    return [ir.ChannelSpec([sv], slot_i, 1.0, sv) for slot_i, sv in enumerate(model_cvars)]


def _lower_classic_projection(sim, model, model_info, n_rois: int, n_modes: int, is_surface: bool) -> ir.ProjectionSpec:
    model_cvars = [int(c) for c in np.atleast_1d(model.cvar)]
    if len(set(model_cvars)) != len(model_cvars):
        raise ValueError(f"Model {type(model).__name__}.cvar contains duplicate indices {model_cvars}.")
    if type(model).__name__ != "Hopfield" and len(model_cvars) < len(getattr(model, "coupling_terms", ())):
        raise ValueError(
            f"Model {type(model).__name__}.cvar length ({len(model_cvars)}) is less than "
            f"coupling_terms ({len(getattr(model, 'coupling_terms', ()))})."
        )
    if len(model_cvars) > int(model_info.n_cvar):
        raise ValueError(f"Model {type(model).__name__}.cvar length ({len(model_cvars)}) exceeds compiled n_cvar ({int(model_info.n_cvar)}).")
    if getattr(sim, "history", None) is not None and getattr(sim.history, "cvars", None) is not None:
        hist_cvars_cfg = [int(c) for c in np.atleast_1d(sim.history.cvars).ravel()]
        if list(model_cvars) != hist_cvars_cfg:
            raise ValueError(f"Simulator.model.cvar ({list(model_cvars)}) does not match configured history.cvars ({hist_cvars_cfg}); re-run sim.configure().")

    coupling_kind, coupling_params = _pack_classic_coupling(
        sim.coupling, n_src_cvars=len(model_cvars), broadcast_shape=(len(model_cvars), n_rois, n_modes)
    )
    if coupling_kind == ir.CouplingKind.PreSigmoidalClassicDynamic and int(model_info.n_cvar) != 2:
        raise ValueError(
            f"PreSigmoidal(dynamic=True) requires model compiled n_cvar == 2, got {int(model_info.n_cvar)} for {type(model).__name__}."
        )
    w_data, indices, indptr, idelays = _classic_history_to_csr(sim)
    lengths_data, cv_val = _classic_lengths_and_cv(sim, indices, indptr, n_rois, w_data.size)

    proj = ir.ProjectionSpec()
    proj.name = "connectivity"
    proj.src_subnet, proj.tgt_subnet = 0, 0
    proj.weights, proj.indices, proj.indptr, proj.idelays = w_data, indices, indptr, idelays
    if (
        lengths_data.size == w_data.size and lengths_data.size > 0
        and np.any(lengths_data != 0) and np.all(np.isfinite(lengths_data)) and np.all(lengths_data >= 0.0)
    ):
        proj.lengths = lengths_data
    proj.cv = float(cv_val)
    proj.channels = _classic_projection_channels(coupling_kind, model_cvars)
    proj.coupling_kind, proj.coupling_params = coupling_kind, coupling_params
    proj.scale = 1.0
    if n_modes > 1:
        proj.mode_map = np.eye(n_modes, dtype=np.float32).ravel()
    if is_surface:
        proj.src_history_space = ir.SpaceKind.RoiPooled
        proj.tgt_state_space = ir.SpaceKind.RoiPooled
        proj.csr_row_space = ir.SpaceKind.RoiPooled
        proj.csr_col_space = ir.SpaceKind.RoiPooled
        proj.broadcast_space = ir.SpaceKind.Node
    return proj


def lower_classic_simulator(
    sim,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Optional[ir.ScientificProfile] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
) -> Tuple[ir.NetworkSpec, List[ir.MonitorSpec], int]:
    """Lower a configured classic :class:`tvb.simulator.simulator.Simulator` to Layer 1 IR specs.

    Returns ``(network_spec, monitor_specs, n_steps)``.
    """
    profile = profile or ir.ScientificProfile.ClassicCompat
    coupling_schedule = coupling_schedule or ir.CouplingStageMode.OncePerStep
    is_surface = getattr(sim, "surface", None) is not None
    n_steps_resolved = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    model = sim.model
    if _model_has_nonint_vars(model):
        raise NotImplementedError(
            f"Model {type(model).__name__} has non-integrated state variables "
            "(has_nonint_vars=True), which are not supported by classic TVB C++ IR."
        )
    hist_err = _check_classic_history_hooks(sim)
    if hist_err is not None:
        raise ValueError(hist_err)
    model_info = _lookup_model_info(model)
    n_rois = int(sim.connectivity.number_of_regions)
    region_mapping = np.ascontiguousarray(sim.surface.region_mapping, dtype=np.int32).ravel() if is_surface else None
    if is_surface:
        n_nodes = int(sim.number_of_nodes) if getattr(sim, "number_of_nodes", None) is not None else int(region_mapping.size)
    else:
        n_nodes = n_rois
    n_modes = int(getattr(model, "number_of_modes", 1))
    dt = float(sim.integrator.dt)

    sn = ir.SubnetSpec()
    sn.name, sn.model_name, sn.model_id = "classic", model_info.name, int(model_info.id)
    if getattr(model_info, "neural_ode_spec", None) is not None:
        sn.neural_ode = model_info.neural_ode_spec
    sn.n_nodes, sn.n_modes, sn.dt = n_nodes, n_modes, dt
    if getattr(sim, "history", None) is not None and getattr(sim.history, "buffer", None) is not None:
        sn.min_horizon = int(sim.history.buffer.shape[0])
    sn.integrator = _lower_integrator(sim.integrator)
    sn.params = _pack_model_params(model, n_nodes, model_info).ravel()
    _lower_classic_derived_and_masks(sn, model, model_info, n_nodes, n_modes, sim, rng_mode)
    sn.voi_specs = _extract_voi_specs(model)
    if is_surface:
        _lower_classic_surface(sn, sim, model_info, region_mapping, n_nodes, n_rois)
    _lower_classic_stimulus(sn, sim, model, is_surface, n_nodes, n_steps_resolved, dt, continuous_stimulus, stim_t0)

    proj = _lower_classic_projection(sim, model, model_info, n_rois, n_modes, is_surface)
    net_spec = ir.NetworkSpec()
    net_spec.subnets, net_spec.projections = [sn], [proj]
    net_spec.coupling_schedule, net_spec.profile = coupling_schedule, profile

    mon_specs: List[ir.MonitorSpec] = [
        _lower_monitor(
            mon, profile=profile, scope=ir.MonitorScope.Global, subnet_idx=0,
            mode_reduction=ir.ModeReduction.Preserve, sim=sim, dt_fallback=dt,
            rng_mode=rng_mode, total_global_nodes=n_nodes,
        )
        for mon in (sim.monitors or ())
    ]
    return net_spec, mon_specs, n_steps_resolved


def _seed_classic_proj_monitor(
    sim, runner, mon, mspec: ir.MonitorSpec, cm, mi: int, init_step: int, cur_calls: int, rng_mode: str
) -> None:
    n_voi_m, n_sens_m, istep_m = int(cm.n_voi), int(cm.n_sensors), max(1, int(cm.istep))
    accum_in, accum_count_in, m_step_in = None, 0, 0
    if mspec.sample_mode == ir.SampleMode.WindowAverage:
        saved_ps = getattr(mon, "_cpp_proj_state", None)
        if (
            isinstance(saved_ps, dict) and saved_ps.get("sim_id") == id(sim)
            and saved_ps.get("step") == init_step and saved_ps.get("sample_mode") == mspec.sample_mode
            and cur_calls >= int(saved_ps.get("calls", 0))
        ):
            accum_in = np.ascontiguousarray(saved_ps["accum"], dtype=np.float64)
            accum_count_in, m_step_in = int(saved_ps["accum_count"]), int(saved_ps["m_step"])
    else:
        raw_state = getattr(mon, "_state", None)
        if raw_state is not None:
            st_arr = np.asarray(raw_state, dtype=np.float64)
            if st_arr.shape == (n_sens_m, n_voi_m):
                accum_in = np.ascontiguousarray(st_arr.T, dtype=np.float64)
            elif st_arr.shape == (n_voi_m, n_sens_m):
                accum_in = np.ascontiguousarray(st_arr, dtype=np.float64)
        accum_count_in, m_step_in = init_step % istep_m, init_step

    mt_in, eta_in = _seed_proj_obsnoise(getattr(mon, "obsnoise", None), n_voi_m, n_sens_m, rng_mode)
    saved_pm = getattr(mon, "_cpp_philox_meta", None)
    is_philox_cont = (
        isinstance(saved_pm, dict) and saved_pm.get("sim_id") == id(sim)
        and saved_pm.get("step") == init_step and cur_calls >= int(saved_pm.get("calls", 0))
    )
    runner.set_monitor_projection_state(
        mi, accum=accum_in, accum_count=accum_count_in, m_step=m_step_in,
        mt_state=mt_in, ou_eta=eta_in,
        philox_step=int(getattr(mon, "_cpp_philox_step", 0)) if is_philox_cont else 0,
    )


def _seed_proj_obsnoise(obs, n_voi_m: int, n_sens_m: int, rng_mode: str):
    if obs is None:
        return None, None
    mt_in = None
    if rng_mode == "numpy" and getattr(obs, "random_stream", None) is not None:
        mt_in = _extract_mt_state(obs.random_stream)
    eta_in = None
    ntau_obs = float(np.asarray(getattr(obs, "ntau", 0.0)).ravel()[0])
    raw_eta = getattr(obs, "_eta", None) if ntau_obs > 0.0 else None
    if raw_eta is not None:
        eta_arr = np.asarray(raw_eta, dtype=np.float64)
        eta_in = _broadcast_obs_eta(eta_arr, n_sens_m, n_voi_m) if (n_voi_m > 0 and n_sens_m > 0) else np.ascontiguousarray(eta_arr, dtype=np.float64)
    return mt_in, eta_in


def _seed_classic_window_state(sim, runner, mon, mspec: ir.MonitorSpec, mi: int, init_step: int, cur_calls: int) -> None:
    saved_ws = getattr(mon, "_cpp_window_state", None)
    if not isinstance(saved_ws, dict):
        return
    matches = (
        saved_ws.get("sim_id") == id(sim)
        and saved_ws.get("step") == init_step
        and saved_ws.get("sample_mode") == mspec.sample_mode
        and cur_calls >= int(saved_ws.get("calls", 0))
    )
    if matches and saved_ws.get("state") is not None:
        runner.set_monitor_window_state(mi, saved_ws["state"])


def _seed_single_classic_monitor(
    sim, runner, mon, mspec: ir.MonitorSpec, compiled_mon, mi: int, init_step: int, cur_calls: int,
    rng_mode: str, classic_stock_kinds, bold_kinds, proj_kinds,
) -> None:
    if mspec.sample_mode == ir.SampleMode.ClassicZeroInitWindow and mspec.kind in classic_stock_kinds:
        runner.set_monitor_classic_stock(mi, np.ascontiguousarray(mon._stock, dtype=np.float32), init_step)
        return
    if mspec.sample_mode == ir.SampleMode.WindowAverage and mspec.kind in classic_stock_kinds and hasattr(runner, "set_monitor_window_state"):
        _seed_classic_window_state(sim, runner, mon, mspec, mi, init_step, cur_calls)
        return
    if mspec.kind in bold_kinds and hasattr(runner, "set_monitor_bold_state"):
        raw_hrf, raw_int = getattr(mon, "_stock", None), getattr(mon, "_interim_stock", None)
        if raw_hrf is not None and raw_int is not None:
            ii = int(getattr(compiled_mon, "interim_istep", 0) or 0)
            runner.set_monitor_bold_state(
                mi, np.ascontiguousarray(raw_hrf, dtype=np.float64),
                np.ascontiguousarray(raw_int, dtype=np.float64), init_step, (init_step % ii) if ii > 0 else 0,
            )
        return
    if mspec.kind in proj_kinds and hasattr(runner, "set_monitor_projection_state"):
        _seed_classic_proj_monitor(sim, runner, mon, mspec, compiled_mon, mi, init_step, cur_calls, rng_mode)


def _seed_classic_monitors(sim, runner, mon_specs: Sequence[ir.MonitorSpec], init_step: int, rng_mode: str) -> None:
    classic_stock_kinds = _classic_stock_monitor_kinds()
    bold_kinds = _bold_monitor_kinds()
    proj_kinds = _projection_monitor_kinds()
    compiled_mons = list(runner.monitor_plan.monitors)
    cur_calls = int(getattr(sim, "calls", 0))
    for mi, (mon, mspec) in enumerate(zip(sim.monitors or (), mon_specs)):
        _seed_single_classic_monitor(
            sim, runner, mon, mspec, compiled_mons[mi], mi, init_step, cur_calls,
            rng_mode, classic_stock_kinds, bold_kinds, proj_kinds,
        )


def _build_classic_init_history(sim, compiled_sn) -> np.ndarray:
    sim_cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    hist_cvars = list(getattr(compiled_sn, "hist_cvars", sorted(set(sim_cvars))))
    hist_n_nodes = int(getattr(compiled_sn, "hist_n_nodes", sim.connectivity.number_of_regions))
    if not hist_cvars:
        return np.zeros((int(sim.history.n_time), 0, hist_n_nodes, int(sim.model.number_of_modes)), dtype=np.float32)
    return np.ascontiguousarray(sim.history.buffer[:, [sim_cvars.index(sv) for sv in hist_cvars], :, :], dtype=np.float32)


def _seed_classic_noise_state(sim, runner, rng_mode: str) -> None:
    from tvb.simulator import integrators as tvb_integ
    if not isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        return
    nz = sim.integrator.noise
    if rng_mode == "numpy" and getattr(nz, "random_stream", None) is not None and hasattr(runner, "set_mt_state"):
        runner.set_mt_state(0, _extract_mt_state(nz.random_stream))
    ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
    if ntau > 0.0 and getattr(nz, "_eta", None) is not None and hasattr(runner, "set_ou_eta"):
        runner.set_ou_eta(0, np.ascontiguousarray(nz._eta, dtype=np.float64).ravel())


def _prepare_classic_runner(
    sim,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Optional[ir.ScientificProfile] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
):
    """Compile and seed an ``IrRunner`` from authoritative classic ``Simulator`` attributes."""
    profile = profile or ir.ScientificProfile.ClassicCompat
    coupling_schedule = coupling_schedule or ir.CouplingStageMode.OncePerStep
    if simulation_length is not None:
        sim.simulation_length = float(simulation_length)
    net_spec, mon_specs, n_steps_resolved = lower_classic_simulator(
        sim, simulation_length=simulation_length, n_steps=n_steps,
        profile=profile, coupling_schedule=coupling_schedule,
        continuous_stimulus=continuous_stimulus, stim_t0=stim_t0, rng_mode=rng_mode,
    )
    compiled_net = ir.compile_network(net_spec)
    runner = ir.IrRunner(compiled_net, ir.plan_monitors(compiled_net, mon_specs))
    init_step = int(sim.current_step)
    runner.set_initial_history(
        0, _build_classic_init_history(sim, compiled_net.subnets[0]),
        np.ascontiguousarray(sim.current_state, dtype=np.float32),
        init_step, stim_step_init=0, hist_is_cvars_only=True, classic_circular=True,
    )
    _seed_classic_monitors(sim, runner, mon_specs, init_step, rng_mode)
    _seed_classic_noise_state(sim, runner, rng_mode)
    return runner, compiled_net, mon_specs, n_steps_resolved


def _sync_classic_history_from_runner(sim, runner, compiled_sn, st_f64: np.ndarray, steps_since_sync: Optional[int]) -> None:
    sim_cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    hist_cvars = list(getattr(compiled_sn, "hist_cvars", sorted(set(sim_cvars))))
    if not hist_cvars or steps_since_sync == 0:
        return
    n_time = int(sim.history.buffer.shape[0])
    h_cap = getattr(compiled_sn, "H_cap", None)
    if steps_since_sync == 1 and getattr(sim, "surface", None) is None and sim.history.buffer.shape[2] == st_f64.shape[1]:
        cur_slot = int(runner.t_abs) % n_time
        for k, sv in enumerate(sim_cvars):
            sim.history.buffer[cur_slot, k, :, :] = st_f64[sv, :, :].astype(sim.history.buffer.dtype, copy=False)
        return
    if h_cap is None or n_time <= int(h_cap):
        exported = np.asarray(runner.export_classic_history(0, n_time), dtype=sim.history.buffer.dtype)
        for k, sv in enumerate(sim_cvars):
            sim.history.buffer[:, k, :, :] = exported[:, hist_cvars.index(sv), :, :]
        return
    n_export = int(h_cap)
    exported = np.asarray(runner.export_classic_history(0, n_export), dtype=sim.history.buffer.dtype)
    cur_s = int(runner.t_abs)
    for d in range(n_export):
        src_slot, dst_slot = (cur_s - d) % n_export, (cur_s - d) % n_time
        for k, sv in enumerate(sim_cvars):
            sim.history.buffer[dst_slot, k, :, :] = exported[src_slot, hist_cvars.index(sv), :, :]


def _sync_classic_proj_monitor(sim, runner, mon, mspec: ir.MonitorSpec, mi: int, cur_step: int, cur_calls: int, rng_mode: str) -> None:
    ps = runner.export_monitor_projection_state(mi)
    acc_arr = np.asarray(ps.accum, dtype=np.float64)
    if getattr(mon, "_state", None) is not None:
        mon._state[:] = np.asarray(acc_arr.T, dtype=mon._state.dtype).reshape(mon._state.shape)
    if mspec.sample_mode == ir.SampleMode.WindowAverage:
        mon._cpp_proj_state = {
            "sim_id": id(sim), "step": cur_step, "calls": cur_calls, "sample_mode": mspec.sample_mode,
            "accum": acc_arr.copy(), "accum_count": int(ps.accum_count), "m_step": int(ps.m_step),
        }
    mon._cpp_philox_step = int(getattr(ps, "philox_step", 0))
    mon._cpp_philox_meta = {"sim_id": id(sim), "step": cur_step, "calls": cur_calls}
    obs = getattr(mon, "obsnoise", None)
    if obs is None:
        return
    if rng_mode == "numpy" and bool(getattr(ps, "has_mt", False)) and getattr(obs, "random_stream", None) is not None:
        _apply_mt_state(obs.random_stream, ps.mt_state)
    eta_out = np.asarray(ps.ou_eta, dtype=np.float64)
    if eta_out.size > 0:
        obs._eta = eta_out.copy()


def _sync_single_classic_monitor(
    sim, runner, mon, mspec: ir.MonitorSpec, mi: int, cur_step: int, cur_calls: int,
    rng_mode: str, classic_stock_kinds, bold_kinds, proj_kinds,
) -> None:
    if mspec.sample_mode == ir.SampleMode.ClassicZeroInitWindow and mspec.kind in classic_stock_kinds:
        mon._stock[:] = np.asarray(runner.export_monitor_classic_stock(mi), dtype=mon._stock.dtype).reshape(mon._stock.shape)
        return
    if mspec.sample_mode == ir.SampleMode.WindowAverage and mspec.kind in classic_stock_kinds and hasattr(runner, "export_monitor_window_state"):
        mon._cpp_window_state = {
            "sim_id": id(sim), "step": cur_step, "calls": cur_calls,
            "sample_mode": mspec.sample_mode, "state": runner.export_monitor_window_state(mi),
        }
        return
    if mspec.kind in bold_kinds and hasattr(runner, "export_monitor_bold_state"):
        bs = runner.export_monitor_bold_state(mi)
        if getattr(mon, "_stock", None) is not None:
            mon._stock[:] = np.asarray(bs.hrf_stock, dtype=mon._stock.dtype).reshape(mon._stock.shape)
        if getattr(mon, "_interim_stock", None) is not None:
            mon._interim_stock[:] = np.asarray(bs.interim_stock, dtype=mon._interim_stock.dtype).reshape(mon._interim_stock.shape)
        return
    if mspec.kind in proj_kinds and hasattr(runner, "export_monitor_projection_state"):
        _sync_classic_proj_monitor(sim, runner, mon, mspec, mi, cur_step, cur_calls, rng_mode)


def _sync_classic_monitors_from_runner(sim, runner, mon_specs: Sequence[ir.MonitorSpec], rng_mode: str) -> None:
    classic_stock_kinds = _classic_stock_monitor_kinds()
    bold_kinds = _bold_monitor_kinds()
    proj_kinds = _projection_monitor_kinds()
    cur_calls, cur_step = int(getattr(sim, "calls", 0)), int(runner.t_abs)
    for mi, (mon, mspec) in enumerate(zip(sim.monitors or (), mon_specs)):
        _sync_single_classic_monitor(
            sim, runner, mon, mspec, mi, cur_step, cur_calls, rng_mode, classic_stock_kinds, bold_kinds, proj_kinds,
        )


def _sync_classic_simulator_from_runner(
    sim,
    runner,
    compiled_net,
    mon_specs: Sequence[ir.MonitorSpec],
    rng_mode: str,
    *,
    steps_since_sync: Optional[int] = None,
) -> None:
    """Write authoritative state back from ``IrRunner`` into a classic ``Simulator``."""
    tvb_integ = sys.modules.get("tvb.simulator.integrators")
    if tvb_integ is None:
        if sys.meta_path is None:
            return
        from tvb.simulator import integrators as tvb_integ

    compiled_sn = compiled_net.subnets[0]
    sim.current_step = int(runner.t_abs)
    st_f64 = np.asarray(runner.state(0), dtype=np.float64)
    if sim.current_state is not None and np.asarray(sim.current_state).shape == st_f64.shape:
        sim.current_state[...] = st_f64.astype(sim.current_state.dtype, copy=False)
    else:
        sim.current_state = st_f64.copy()

    _sync_classic_history_from_runner(sim, runner, compiled_sn, st_f64, steps_since_sync)
    _sync_classic_monitors_from_runner(sim, runner, mon_specs, rng_mode)
    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        _sync_noise_from_runner(
            sim.integrator.noise, runner, 0, compiled_sn, sim.model, sync_mt=(rng_mode == "numpy")
        )


def run_classic_slice(
    sim,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Optional[ir.ScientificProfile] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
    progress_cb=None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Run a configured classic ``Simulator`` via the Layer 1-3 C++ IR engine.

    Enforces the Authoritative-Attribute Adapter Rule (see tvb/simulator/backend/cpp/README.md):
    seeds ``IrRunner`` from ``sim.history.buffer``, ``sim.current_state``,
    ``sim.current_step``, stateful monitor buffers (``_stock``, ``_interim_stock``,
    ``_state``, ``obsnoise`` RNG/``_eta``), and stochastic ``noise.random_stream`` /
    ``noise._eta`` on entry, and always writes all of them back on exit (including
    early cancellation or callback exceptions). When ``n_steps == 0``, skips the
    ``float32`` state/history round-trip so ``float64`` initial conditions remain
    unperturbed.
    """
    if profile is None:
        profile = ir.ScientificProfile.ClassicCompat
    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    _resolve_classic_n_steps(sim, simulation_length, n_steps)
    prev_epoch = int(getattr(sim, "_cpp_run_epoch", 0))
    run_epoch = _bump_classic_run_epoch(sim)
    try:
        runner, compiled_net, mon_specs, n_steps_resolved = _prepare_classic_runner(
            sim,
            simulation_length=simulation_length,
            n_steps=n_steps,
            profile=profile,
            coupling_schedule=coupling_schedule,
            continuous_stimulus=continuous_stimulus,
            stim_t0=stim_t0,
            rng_mode=rng_mode,
        )
    except Exception:
        if int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch:
            sim._cpp_run_epoch = prev_epoch
        raise

    if int(n_steps_resolved) == 0:
        return runner.drain()

    try:
        if progress_cb is None:
            outputs = runner.run(int(n_steps_resolved))
        else:
            runner.advance(int(n_steps_resolved), progress_cb=progress_cb)
            outputs = runner.drain()
    finally:
        if (
            int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch
            and not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error())
        ):
            _sync_classic_simulator_from_runner(
                sim, runner, compiled_net, mon_specs, rng_mode
            )

    return outputs


def _should_sync_classic_runner(sim, runner, run_epoch: int) -> bool:
    return int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch and not (
        hasattr(runner, "has_terminal_error") and runner.has_terminal_error()
    )


def _assert_classic_slice_epoch(sim, run_epoch: int) -> None:
    if int(getattr(sim, "_cpp_run_epoch", 0)) != run_epoch:
        raise RuntimeError("Classic C++ slice iterator was superseded by a newer run on the same Simulator instance.")


def stream_classic_slice(
    sim,
    n_steps: Optional[int] = None,
    chunk_steps: int = 1,
    simulation_length: Optional[float] = None,
    profile: Optional[ir.ScientificProfile] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
    progress_cb=None,
) -> Iterator[List[Tuple[np.ndarray, np.ndarray]]]:
    """Bounded streaming generator over a classic ``Simulator`` via ``IrRunner``.

    Advances ``IrRunner`` in bounded ``chunk_steps`` increments and yields
    ``runner.drain()`` monitor-output chunks. A ``try ... finally`` guard ensures
    authoritative ``sim`` attributes (``history.buffer``, ``current_state``,
    ``current_step``, monitor buffers, ``random_stream``, and ``_eta``) are
    always synced back at the exact committed ``t_abs`` even if the consumer
    breaks early, closes the generator, or raises inside ``progress_cb``.
    """
    profile = profile or ir.ScientificProfile.ClassicCompat
    coupling_schedule = coupling_schedule or ir.CouplingStageMode.OncePerStep
    chunk = int(chunk_steps)
    if chunk <= 0:
        raise ValueError(f"chunk_steps must be >= 1, got {chunk}")
    n_steps_check = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    prev_epoch = int(getattr(sim, "_cpp_run_epoch", 0))
    run_epoch = _bump_classic_run_epoch(sim)
    if n_steps_check == 0:
        if simulation_length is not None:
            sim.simulation_length = float(simulation_length)
        return
    try:
        runner, compiled_net, mon_specs, n_steps_resolved = _prepare_classic_runner(
            sim, simulation_length=simulation_length, n_steps=n_steps,
            profile=profile, coupling_schedule=coupling_schedule,
            continuous_stimulus=continuous_stimulus, stim_t0=stim_t0, rng_mode=rng_mode,
        )
    except Exception:
        if int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch:
            sim._cpp_run_epoch = prev_epoch
        raise
    remaining = int(n_steps_resolved)
    try:
        while remaining > 0:
            _assert_classic_slice_epoch(sim, run_epoch)
            take = min(chunk, remaining)
            before = int(runner.t_abs)
            runner.advance(take) if progress_cb is None else runner.advance(take, progress_cb=progress_cb)
            done = int(runner.t_abs) - before
            yield runner.drain()
            _assert_classic_slice_epoch(sim, run_epoch)
            remaining -= done
            if done < take:
                break
    finally:
        if _should_sync_classic_runner(sim, runner, run_epoch):
            _sync_classic_simulator_from_runner(sim, runner, compiled_net, mon_specs, rng_mode)



def resolve_classic_profile(
    profile: Union[str, ir.ScientificProfile],
) -> Tuple[ir.ScientificProfile, str]:
    """Resolve a classic ``Simulator`` scientific profile to ``(ScientificProfile, canonical_name)``.

    Accepts ``"classic_compat"`` / ``"ClassicCompat"`` / ``ir.ScientificProfile.ClassicCompat``
    and ``"unified_v2"`` / ``"UnifiedV2"`` / ``ir.ScientificProfile.UnifiedV2``.
    Raises :class:`ValueError` for any other value.
    """
    if isinstance(profile, ir.ScientificProfile):
        if profile == ir.ScientificProfile.ClassicCompat:
            return ir.ScientificProfile.ClassicCompat, "classic_compat"
        if profile == ir.ScientificProfile.UnifiedV2:
            return ir.ScientificProfile.UnifiedV2, "unified_v2"
        raise ValueError(
            f"Unsupported classic scientific_profile {profile!r}; "
            "expected 'classic_compat' or 'unified_v2'."
        )
    if isinstance(profile, str):
        if profile in ("classic_compat", "ClassicCompat"):
            return ir.ScientificProfile.ClassicCompat, "classic_compat"
        if profile in ("unified_v2", "UnifiedV2"):
            return ir.ScientificProfile.UnifiedV2, "unified_v2"
    raise ValueError(
        f"Unsupported classic scientific_profile {profile!r}; "
        "expected 'classic_compat' or 'unified_v2'."
    )


def resolve_classic_coupling_schedule(
    schedule: Union[str, ir.CouplingStageMode],
) -> Tuple[ir.CouplingStageMode, str]:
    """Resolve a classic ``Simulator`` coupling schedule to ``(CouplingStageMode, canonical_name)``.

    Accepts ``"once_per_step"`` / ``"OncePerStep"`` / ``ir.CouplingStageMode.OncePerStep``
    and ``"per_stage"`` / ``"PerStage"`` / ``ir.CouplingStageMode.PerStage``.
    Raises :class:`ValueError` for any other value.
    """
    if isinstance(schedule, ir.CouplingStageMode):
        if schedule == ir.CouplingStageMode.OncePerStep:
            return ir.CouplingStageMode.OncePerStep, "once_per_step"
        if schedule == ir.CouplingStageMode.PerStage:
            return ir.CouplingStageMode.PerStage, "per_stage"
        raise ValueError(
            f"Unsupported classic coupling_schedule {schedule!r}; "
            "expected 'once_per_step' or 'per_stage'."
        )
    if isinstance(schedule, str):
        if schedule in ("once_per_step", "OncePerStep"):
            return ir.CouplingStageMode.OncePerStep, "once_per_step"
        if schedule in ("per_stage", "PerStage"):
            return ir.CouplingStageMode.PerStage, "per_stage"
    raise ValueError(
        f"Unsupported classic coupling_schedule {schedule!r}; "
        "expected 'once_per_step' or 'per_stage'."
    )


def _check_noise_class_and_hooks(noise, label: str, reasons: List[str]):
    from tvb.simulator import noise as tvb_noise
    n_cls = type(noise)
    supported = (tvb_noise.Additive, tvb_noise.Multiplicative)
    n_base = next((b for b in n_cls.__mro__ if b in supported), None)
    if n_base is None:
        reasons.append(f"Unsupported {label} class {n_cls.__name__}; expected Additive or Multiplicative")
        return None
    overridden = [
        attr for attr in ("generate", "gfun", "white", "coloured", "configure_white", "configure_coloured")
        if getattr(n_cls, attr, None) is not getattr(n_base, attr, None) or attr in vars(noise)
    ]
    if overridden:
        reasons.append(f"Custom {label} subclass {n_cls.__name__} overrides {', '.join(overridden)} relative to {n_base.__name__}")
        return None
    return n_base


def _check_noise_random_stream(noise, label: str, reasons: List[str]) -> bool:
    rs = getattr(noise, "random_stream", None)
    if rs is None:
        return True
    if type(rs) is not np.random.RandomState:
        reasons.append(f"{label}.random_stream is custom subclass {type(rs).__name__} (expected exact numpy.random.RandomState under rng_mode='numpy')")
        return False
    rs_dict = getattr(rs, "__dict__", None)
    if rs_dict and ("normal" in rs_dict or "standard_normal" in rs_dict):
        reasons.append(f"{label}.random_stream has instance-level override of normal/standard_normal")
        return False
    try:
        mt_algo, mt_key, mt_pos, mt_hg, mt_cg = rs.get_state()
        if mt_algo != "MT19937":
            reasons.append(f"{label}.random_stream algorithm {mt_algo!r} != 'MT19937'")
            return False
        if int(mt_pos) < 0 or int(mt_pos) > 624 or len(mt_key) != 624:
            reasons.append(f"{label}.random_stream has invalid MT19937 pos/key state")
            return False
        if int(mt_hg) not in (0, 1):
            reasons.append(f"{label}.random_stream has unsupported has_gauss={mt_hg!r}")
            return False
        if int(mt_hg) == 1 and not math.isfinite(float(mt_cg)):
            reasons.append(f"{label}.random_stream has non-finite active cached_gauss={mt_cg!r}")
            return False
    except Exception as exc:
        reasons.append(f"Invalid {label}.random_stream state: {exc}")
        return False
    return True


def _check_noise_eta_shape(
    eta_val, label: str, reasons: List[str], expected_shape, is_obsnoise: bool, obs_shape
) -> None:
    if eta_val is None:
        reasons.append(f"Coloured {label}._eta is not configured (call configure_coloured/sim.configure())")
        return
    eta_arr = np.asarray(eta_val)
    if not np.all(np.isfinite(eta_arr)):
        reasons.append(f"Coloured {label}._eta contains non-finite values")
    elif expected_shape is not None and tuple(eta_arr.shape) != tuple(expected_shape):
        reasons.append(f"Coloured {label}._eta shape {tuple(eta_arr.shape)} != expected {tuple(expected_shape)}")
    elif is_obsnoise and obs_shape is not None and obs_shape[1] > 0:
        n_voi_o, n_sens_o = int(obs_shape[0]), int(obs_shape[1])
        valid = {(n_sens_o, n_voi_o), (n_sens_o, 1), (1, n_voi_o), (1, 1)}
        if n_voi_o == 1:
            valid.add((n_sens_o,))
        if tuple(eta_arr.shape) not in valid:
            reasons.append(f"Coloured {label}._eta shape {tuple(eta_arr.shape)} incompatible with obsnoise shape {obs_shape}")


def _parse_noise_ntau_scalar(noise, label: str, reasons: List[str]) -> Optional[float]:
    ntau_raw = getattr(noise, "ntau", 0.0)
    try:
        ntau_arr = np.asarray(ntau_raw, dtype=np.float64).ravel()
        if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
            reasons.append(f"{label}.ntau must be a finite scalar >= 0, got {ntau_raw!r}")
            return None
        return float(ntau_arr[0])
    except (ValueError, TypeError) as exc:
        reasons.append(f"Invalid {label}.ntau: {exc}")
        return None


def _check_noise_dt_match(noise, label: str, dt_val: Optional[float], reasons: List[str]) -> None:
    noise_dt = getattr(noise, "dt", None)
    if dt_val is None or noise_dt is None:
        return
    try:
        ndt_f = float(noise_dt)
        if not math.isfinite(ndt_f) or abs(ndt_f - float(dt_val)) > 1e-12 * max(1.0, float(dt_val)):
            reasons.append(f"{label}.dt ({ndt_f}) != expected dt ({float(dt_val)}); re-run sim.configure()")
    except (ValueError, TypeError):
        reasons.append(f"Invalid {label}.dt: {noise_dt!r}")


def _check_noise_ntau_and_eta(
    noise, label: str, reasons: List[str], expected_shape, is_obsnoise: bool, obs_shape, dt_val: Optional[float]
) -> None:
    ntau_f = _parse_noise_ntau_scalar(noise, label, reasons)
    _check_noise_dt_match(noise, label, dt_val, reasons)
    if ntau_f is None or ntau_f <= 0.0:
        return
    _check_noise_eta_shape(getattr(noise, "_eta", None), label, reasons, expected_shape, is_obsnoise, obs_shape)
    if dt_val is None or getattr(noise, "_E", None) is None:
        return
    try:
        e_cached = float(np.asarray(noise._E).ravel()[0])
        e_expected = math.exp(-float(dt_val) / ntau_f)
        if not math.isfinite(e_cached) or abs(e_cached - e_expected) > 1e-6 * max(1.0, abs(e_expected)):
            reasons.append(f"Coloured {label}._E ({e_cached}) is stale relative to dt/ntau; re-run sim.configure()")
    except (ValueError, TypeError, IndexError):
        reasons.append(f"Invalid coloured {label}._E")


def _check_noise_nsig(
    noise, label: str, reasons: List[str], ir_mod, expected_shape,
    state_variable_mask, classic_broadcast: bool, is_obsnoise: bool, obs_profile, obs_shape,
) -> None:
    nsig_raw = getattr(noise, "nsig", None)
    if nsig_raw is None:
        if not (is_obsnoise and obs_profile == ir_mod.ScientificProfile.ClassicCompat):
            reasons.append(f"{label}.nsig is not configured")
        return
    try:
        nsig_arr = np.asarray(nsig_raw, dtype=np.float64)
        if nsig_arr.size == 0:
            reasons.append(f"{label}.nsig must be non-empty")
        elif not np.all(np.isfinite(nsig_arr)):
            reasons.append(f"{label}.nsig contains non-finite values")
        elif np.any(nsig_arr < 0.0):
            reasons.append(f"{label}.nsig must be >= 0")
        elif expected_shape is not None:
            _broadcast_nsig_array(
                nsig_raw, expected_shape[0], expected_shape[1], expected_shape[2],
                state_variable_mask=state_variable_mask, classic_broadcast=classic_broadcast,
            )
        elif is_obsnoise and obs_profile != ir_mod.ScientificProfile.ClassicCompat and obs_shape is not None and obs_shape[0] > 0 and obs_shape[1] > 0:
            n_voi_o, n_sens_o = obs_shape
            if nsig_arr.size != 1 and not (nsig_arr.ndim == 1 and nsig_arr.size in (n_sens_o, n_voi_o)) and nsig_arr.shape != (n_sens_o, n_voi_o):
                np.broadcast_to(nsig_arr, (n_voi_o, n_sens_o))
    except (ValueError, TypeError) as exc:
        reasons.append(f"Invalid {label}.nsig: {exc}")


def _check_noise_mul_equation(noise, label: str, reasons: List[str], ir_mod) -> None:
    from tvb.datatypes import equations as tvb_eq
    eq = getattr(noise, "b", None)
    if eq is None or isinstance(eq, ir_mod.EquationSpec):
        return
    if isinstance(eq, tvb_eq.HRFKernelEquation):
        reasons.append(f"HRFKernelEquation {type(eq).__name__} cannot be used as pointwise Multiplicative {label}.b equation")
        return
    eq_cls = type(eq)
    if not eq_cls.__module__.startswith(_TVB_EQUATIONS_MOD_PREFIX):
        stock_eq = next((b for b in eq_cls.__mro__[1:] if b.__module__.startswith(_TVB_EQUATIONS_MOD_PREFIX)), None)
        if stock_eq is None or getattr(eq_cls, "evaluate", None) is not getattr(stock_eq, "evaluate", None) or "evaluate" in vars(eq):
            reasons.append(f"Unsupported custom Multiplicative {label}.b equation {eq_cls.__name__}")
            return
    try:
        _lower_equation(eq)
        eq_err = _validate_classic_equation_params(eq, label=f"Multiplicative {label}.b")
        if eq_err is not None:
            reasons.append(eq_err)
    except (NotImplementedError, ValueError, TypeError) as exc:
        reasons.append(f"Unsupported Multiplicative {label}.b equation: {exc}")


def _check_noise_support(
    noise,
    *,
    label: str,
    reasons: List[str],
    ir_mod,
    expected_shape: Optional[Tuple[int, int, int]] = None,
    state_variable_mask=None,
    classic_broadcast: bool = True,
    is_obsnoise: bool = False,
    obs_profile: Optional[ir.ScientificProfile] = None,
    obs_shape: Optional[Tuple[int, int]] = None,
    rng_mode: str = "numpy",
    dt_val: Optional[float] = None,
) -> None:
    """Validate a TVB ``Noise`` object for classic C++ IR execution without mutating it."""
    from tvb.simulator import noise as tvb_noise
    if noise is None:
        reasons.append(f"{label} is not configured")
        return
    if isinstance(noise, ir_mod.NoiseSpec):
        return
    n_base = _check_noise_class_and_hooks(noise, label, reasons)
    if n_base is None:
        return
    if rng_mode == "numpy" and not _check_noise_random_stream(noise, label, reasons):
        return
    _check_noise_ntau_and_eta(noise, label, reasons, expected_shape, is_obsnoise, obs_shape, dt_val)
    _check_noise_nsig(
        noise, label, reasons, ir_mod, expected_shape,
        state_variable_mask, classic_broadcast, is_obsnoise, obs_profile, obs_shape,
    )
    if n_base is tvb_noise.Multiplicative:
        _check_noise_mul_equation(noise, label, reasons, ir_mod)


def _check_cpp_executor_available() -> Optional[List[str]]:
    try:
        from tvb.simulator.backend.cpp import _cpp as _ext
        _ir = getattr(_ext, "ir", None)
        if _ir is None:
            return ["C++ extension (_cpp) is not available"]
        exec_sup_fn = getattr(_ext, "cpp_executor_supported", None) or getattr(_ir, "cpp_executor_supported", None)
        if callable(exec_sup_fn) and not bool(exec_sup_fn()):
            return ["C++ IR executor is not supported on this CPU (requires SSE4.2 or higher)"]
    except ImportError:
        return ["C++ extension (_cpp) is not available"]
    return None


def _check_sim_integrate_next_step_override(sim, sim_cls, stock_sim_cls) -> bool:
    if getattr(sim_cls, "integrate_next_step", None) is not getattr(stock_sim_cls, "integrate_next_step", None):
        return True
    if "integrate_next_step" not in vars(sim):
        return False
    inst_ins = vars(sim)["integrate_next_step"]
    if inst_ins is None:
        return False
    sim_integ, sim_model = getattr(sim, "integrator", None), getattr(sim, "model", None)
    if sim_integ is None:
        return False
    if sim_model is not None and _model_has_nonint_vars(sim_model):
        expected_ins = getattr(sim_integ, "integrate_with_update", None)
    else:
        expected_ins = getattr(sim_integ, "integrate", None)
    return inst_ins != expected_ins


def _check_sim_hooks_and_state(sim, reasons: List[str]) -> None:
    from tvb.simulator.simulator import Simulator as _StockSimulator
    sim_cls = type(sim)
    overrides = ["integrate_next_step"] if _check_sim_integrate_next_step_override(sim, sim_cls, _StockSimulator) else []
    for s_hook in (
        "_loop_update_stimulus", "_loop_update_history", "_loop_compute_node_coupling",
        "_loop_monitor_output", "_prepare_stimulus", "_prepare_local_coupling",
        "_prepare_history", "_prepare_monitors",
    ):
        if getattr(sim_cls, s_hook, None) is not getattr(_StockSimulator, s_hook, None) or s_hook in vars(sim):
            overrides.append(s_hook)
    if overrides:
        reasons.append(f"Custom Simulator subclass {sim_cls.__name__} overrides {', '.join(overrides)}")

    hist_err = _check_classic_history_hooks(sim)
    if hist_err is not None:
        reasons.append(hist_err)
    if getattr(sim, "current_state", None) is None:
        reasons.append("Simulator.current_state is not configured (call sim.configure() first)")
    if getattr(sim, "number_of_nodes", None) is None:
        reasons.append("Simulator.number_of_nodes is not configured (call sim.configure() first)")
    raw_cur_step = getattr(sim, "current_step", None)
    if raw_cur_step is not None and (
        isinstance(raw_cur_step, (bool, np.bool_))
        or not isinstance(raw_cur_step, (int, np.integer))
        or int(raw_cur_step) < 0
    ):
        reasons.append(f"Simulator.current_step must be a non-negative integer (got {raw_cur_step!r})")


def _check_connectivity_support(conn, reasons: List[str]) -> Optional[int]:
    if conn is None or getattr(conn, "weights", None) is None:
        reasons.append("Simulator.connectivity is not configured (missing weights)")
        return None
    w_arr = np.asarray(conn.weights)
    n_rois = None
    if w_arr.ndim != 2 or w_arr.shape[0] != w_arr.shape[1] or w_arr.shape[0] <= 0:
        reasons.append(f"Simulator.connectivity.weights has invalid shape {w_arr.shape}")
    else:
        n_rois = int(w_arr.shape[0])
        if not np.all(np.isfinite(w_arr)):
            reasons.append("Simulator.connectivity.weights contains non-finite values")
    idelays_raw = getattr(conn, "idelays", None)
    if idelays_raw is None:
        reasons.append("Simulator.connectivity.idelays is not configured")
    else:
        d_arr = np.asarray(idelays_raw)
        if d_arr.shape != w_arr.shape:
            reasons.append(f"Simulator.connectivity.idelays shape {d_arr.shape} != weights shape {w_arr.shape}")
        elif not np.all(np.isfinite(d_arr)) or np.any(d_arr < 0):
            reasons.append("Simulator.connectivity.idelays must be finite and >= 0")
    return n_rois


def _check_surface_region_mapping(rm_surf_arr: np.ndarray, n_rois_surf: Optional[int], resolved_profile, reasons: List[str]) -> None:
    if rm_surf_arr.size == 0 or not np.all(np.isfinite(rm_surf_arr)):
        reasons.append("Simulator.surface.region_mapping must be non-empty and finite")
    elif not np.issubdtype(rm_surf_arr.dtype, np.integer):
        reasons.append("Simulator.surface.region_mapping must have integer dtype")
    elif n_rois_surf is not None:
        rm_min, rm_max = int(np.min(rm_surf_arr)), int(np.max(rm_surf_arr))
        if rm_min < 0 or rm_max >= n_rois_surf:
            reasons.append(f"Simulator.surface.region_mapping entries [{rm_min}, {rm_max}] out of range [0, {n_rois_surf})")
        elif rm_surf_arr.size == n_rois_surf and not np.array_equal(rm_surf_arr, np.arange(rm_surf_arr.size)):
            reasons.append("Surface simulation with n_vertices == n_rois and non-identity region_mapping uses unpooled history in classic Python")
        elif resolved_profile == ir.ScientificProfile.ClassicCompat and rm_surf_arr.size > n_rois_surf:
            if np.any(np.bincount(rm_surf_arr.astype(np.int64), minlength=n_rois_surf) == 0):
                reasons.append("Classic surface simulation has empty ROI(s) with 0 mapped vertices (Python surface_state_to_rois divides by zero -> NaN vs 0.0 in C++)")


def _check_surface_support(surf, n_rois_surf: Optional[int], resolved_profile, reasons: List[str]) -> Optional[int]:
    rm = getattr(surf, "region_mapping", None)
    if rm is None:
        reasons.append("Simulator.surface is missing region_mapping")
        return None
    rm_surf_arr = np.asarray(rm).ravel()
    n_nodes_hint = int(rm_surf_arr.size)
    _check_surface_region_mapping(rm_surf_arr, n_rois_surf, resolved_profile, reasons)
    n_verts_surf = getattr(surf, "number_of_vertices", None)
    if n_verts_surf is not None and int(n_verts_surf) > n_nodes_hint:
        reasons.append(f"Simulator.surface.number_of_vertices ({int(n_verts_surf)}) > region_mapping length ({n_nodes_hint})")
    lc_obj = getattr(surf, "local_connectivity", None)
    lc_data = getattr(getattr(lc_obj, "matrix", None), "data", None) if lc_obj is not None else None
    if lc_data is not None and not np.all(np.isfinite(lc_data)):
        reasons.append("Simulator.surface.local_connectivity.matrix contains non-finite values")
    cs_surf = getattr(surf, "coupling_strength", None)
    if cs_surf is not None and not np.all(np.isfinite(np.asarray(cs_surf))):
        reasons.append("Simulator.surface.coupling_strength contains non-finite values")
    return n_nodes_hint


def _has_custom_instance_dfun(m_obj, m_cls) -> bool:
    from tvb.simulator import models as tvb_models
    if "dfun" not in vars(m_obj):
        return False
    return not (m_cls is tvb_models.Hopfield and vars(m_obj).get("dfun") == getattr(m_obj, "dfunDyn", None))


def _has_custom_instance_observe(m_obj) -> bool:
    if "observe" not in vars(m_obj):
        return False
    code = getattr(vars(m_obj)["observe"], "code", None)
    if not isinstance(code, str):
        return True
    try:
        return code != _expected_observe_code(m_obj)
    except Exception:
        return True


def _collect_model_overrides(model, cls, stock_base, ref_base) -> List[str]:
    overridden = []
    cls_ov_dfun = stock_base is not None and getattr(cls, "dfun", None) is not getattr(stock_base, "dfun", None)
    if cls_ov_dfun or _has_custom_instance_dfun(model, cls):
        overridden.append("dfun")
    cls_ov_obs = stock_base is not None and getattr(cls, "observe", None) is not getattr(stock_base, "observe", None)
    if cls_ov_obs or _has_custom_instance_observe(model):
        overridden.append("observe")
    if getattr(cls, "update_derived_parameters", None) is not getattr(ref_base, "update_derived_parameters", None):
        overridden.append("update_derived_parameters")
    return overridden


def _check_model_subclass_registration(model, cls, cls_name: str, _ir, reasons: List[str]):
    from tvb.simulator import models as tvb_models
    from tvb.simulator.models import base as tvb_model_base
    stock_base = next((b for b in cls.__mro__[1:] if b.__module__.startswith(_TVB_MODELS_MOD_PREFIX)), None)
    ref_base = stock_base if stock_base is not None else tvb_model_base.Model
    overridden = _collect_model_overrides(model, cls, stock_base, ref_base)
    info_lookup = _neural_ode_model_info(model) if _is_neural_ode_model(model) else _ir.find_model_by_name(cls_name)
    stock_cls = getattr(tvb_models, cls_name, None)
    shadows_stock = isinstance(stock_cls, type) and stock_cls is not cls and stock_cls.__module__.startswith(_TVB_MODELS_MOD_PREFIX)
    if info_lookup is None:
        msg = (
            f"Custom model subclass {cls_name} overrides {', '.join(overridden)} and is not registered in TVB C++ ModelRegistry"
            if overridden
            else f"Model {cls_name!r} is not registered in TVB C++ ModelRegistry"
        )
        reasons.append(msg)
        return None
    if shadows_stock and (overridden or not issubclass(cls, stock_cls)):
        detail = (
            f"Custom model subclass {cls_name} overrides {', '.join(overridden)} relative to stock {stock_cls.__name__}"
            if overridden
            else f"Custom model class {cls_name} shadows stock tvb.simulator.models.{cls_name}"
        )
        reasons.append(f"{detail} and cannot be lowered as {info_lookup.name}")
        return None
    if overridden and stock_base is not None and stock_base is not tvb_model_base.Model and stock_base.__name__ == cls_name:
        reasons.append(f"Custom model subclass {cls_name} overrides {', '.join(overridden)} relative to stock {stock_base.__name__} and cannot be lowered as {info_lookup.name}")
        return None
    return info_lookup


def _check_model_hooks_and_lookup(model, _ir, reasons: List[str]):
    from tvb.simulator.models import base as tvb_model_base
    cls = type(model)
    cls_name = cls.__name__
    rejected = False
    if _model_has_nonint_vars(model):
        reasons.append(f"Model {cls_name} has non-integrated state variables (has_nonint_vars=True)")
        rejected = True
    for hook_name in ("update_state_variables_before_integration", "update_state_variables_after_integration"):
        if getattr(cls, hook_name, None) is not getattr(tvb_model_base.Model, hook_name, None) or hook_name in vars(model):
            reasons.append(f"Model {cls_name} overrides {hook_name}, which is not supported by TVB C++ IR")
            rejected = True
    if "update_derived_parameters" in vars(model):
        reasons.append(f"Model {cls_name} has instance-level override of update_derived_parameters")
        rejected = True
    if rejected:
        return None
    if cls.__module__.startswith(_TVB_MODELS_MOD_PREFIX):
        inst_ov = [n for n, flag in (("dfun", _has_custom_instance_dfun(model, cls)), ("observe", _has_custom_instance_observe(model))) if flag]
        if inst_ov:
            reasons.append(f"Model {cls_name} has instance-level override of {', '.join(inst_ov)}")
            return None
        try:
            return _lookup_model_info(model)
        except (KeyError, ValueError, RuntimeError) as exc:
            reasons.append(str(exc))
            return None
    return _check_model_subclass_registration(model, cls, cls_name, _ir, reasons)


def _check_hopfield_dynamic(model, resolved_profile, reasons: List[str]) -> None:
    dyn_raw = getattr(model, "dynamic", None)
    if dyn_raw is None:
        return
    dyn_arr = np.asarray(dyn_raw, dtype=np.float64).ravel()
    dfun_name = getattr(getattr(model, "dfun", None), "__name__", "")
    if resolved_profile == ir.ScientificProfile.ClassicCompat:
        if dfun_name == "dfunDyn":
            if not np.all(dyn_arr > 0.5):
                reasons.append("Hopfield.dfun is bound to dfunDyn but Hopfield.dynamic contains values <= 0.5 (C++ branches on dynamic > 0.5f)")
        elif dfun_name == "dfun":
            if not np.all(dyn_arr <= 0.5):
                reasons.append("Hopfield.dfun is bound to static dfun but Hopfield.dynamic contains values > 0.5 (call model.configure() first)")
        else:
            reasons.append(f"Hopfield has unexpected bound dfun {dfun_name!r}")
    elif dyn_arr.size > 1 and np.any(dyn_arr > 0.5) and np.any(dyn_arr <= 0.5):
        reasons.append("Hopfield.dynamic mixes static and dynamic values across nodes")


def _check_zetterberg_cached_derived(model, reasons: List[str]) -> None:
    try:
        he, hi = np.asarray(model.He, dtype=np.float64), np.asarray(model.Hi, dtype=np.float64)
        ke, ki = np.asarray(model.ke, dtype=np.float64), np.asarray(model.ki, dtype=np.float64)
        checks = (("Heke", he * ke), ("Hiki", hi * ki), ("ke_2", 2.0 * ke), ("ki_2", 2.0 * ki), ("keke", ke * ke), ("kiki", ki * ki))
        for attr_d, expected_d in checks:
            cached_d = getattr(model, attr_d, None)
            if cached_d is not None:
                c_arr = np.asarray(cached_d, dtype=np.float64)
                if c_arr.shape != expected_d.shape or not np.allclose(c_arr, expected_d, rtol=1e-6, atol=1e-12):
                    reasons.append(f"ZetterbergJansen.{attr_d} is stale relative to live He/Hi/ke/ki (call model.configure() after mutating parameters)")
                    break
    except (ValueError, TypeError, AttributeError):
        pass


def _check_epileptor_codim3_invariants(model, cls_name: str, reasons: List[str]) -> None:
    n_val = getattr(model, "N", None)
    if n_val is not None:
        n_arr = np.asarray(n_val).ravel()
        if n_arr.size == 0 or not np.all(np.isfinite(n_arr)) or not all(int(v) in (1, 2, 3) and float(v) == int(v) for v in n_arr):
            reasons.append(f"{cls_name}.N must be in {{1, 2, 3}} under ClassicCompat (got {n_arr.tolist()})")
    vec_names = ("E", "F") if cls_name == "EpileptorCodim3" else ("E", "F", "G", "H", "L", "M")
    for vname in vec_names:
        cached_v = getattr(model, vname, None)
        if cached_v is None:
            continue
        try:
            exp_v = np.concatenate([np.asarray(getattr(model, f"{vname}{k}"), dtype=np.float64).ravel() for k in range(3)])
            c_arr = np.asarray(cached_v, dtype=np.float64).ravel()
            if c_arr.size != exp_v.size or not np.allclose(c_arr, exp_v, rtol=1e-6, atol=1e-12):
                reasons.append(f"{cls_name}.{vname} is stale relative to {vname}0..{vname}2 (call model.configure() after mutating parameters)")
                break
        except (ValueError, TypeError, AttributeError):
            pass


def _check_cerebellar_mf_booleans(model, reasons: List[str]) -> None:
    for b_attr in ("use_legacy_goc_e_e", "add_noise_mli_pc"):
        b_val = getattr(model, b_attr, None)
        if b_val is None:
            continue
        b_arr = np.asarray(b_val).ravel()
        if b_arr.size > 1 and not np.all(b_arr == b_arr[0]):
            reasons.append(f"CerebellarMF.{b_attr} mixes values across nodes (Python branches globally on element [0] vs per-node in C++)")


def _check_model_specific_invariants(model, cls, cls_name: str, model_n_modes: int, resolved_profile, reasons: List[str]) -> None:
    from tvb.simulator import models as tvb_models
    if cls_name in _SINGLE_MODE_CLASSIC_MODELS and model_n_modes > 1:
        reasons.append(f"Model {cls_name} does not support number_of_modes > 1 (got {model_n_modes})")
    if cls is tvb_models.Hopfield or issubclass(cls, tvb_models.Hopfield):
        _check_hopfield_dynamic(model, resolved_profile, reasons)
    if resolved_profile == ir.ScientificProfile.ClassicCompat:
        if cls_name == "ZetterbergJansen":
            _check_zetterberg_cached_derived(model, reasons)
        elif cls_name in ("EpileptorCodim3", "EpileptorCodim3SlowMod"):
            _check_epileptor_codim3_invariants(model, cls_name, reasons)
        elif cls_name == "CerebellarMF":
            _check_cerebellar_mf_booleans(model, reasons)
    if cls_name == "KIonEx" and model_n_modes > 1:
        reasons.append(f"KIonEx does not support number_of_modes > 1 in classic Python (got {model_n_modes})")


def _check_model_cvar_values(model, cls_name: str, model_n_svar: int, hist, reasons: List[str]) -> Optional[List[int]]:
    raw_cvar = getattr(model, "cvar", None)
    if raw_cvar is None:
        reasons.append(f"Model {cls_name}.cvar is not configured")
        return None
    try:
        cvar_arr = np.atleast_1d(np.asarray(raw_cvar)).ravel()
    except (ValueError, TypeError) as exc:
        reasons.append(f"Invalid {cls_name}.cvar: {exc}")
        return None
    if cvar_arr.size == 0:
        reasons.append(f"Model {cls_name}.cvar must be non-empty")
        return None
    if not np.issubdtype(cvar_arr.dtype, np.integer):
        reasons.append(f"Model {cls_name}.cvar must contain integers")
        return None
    model_cvars = [int(c) for c in cvar_arr]
    bad_c = [c for c in model_cvars if c < 0 or c >= model_n_svar]
    if len(set(model_cvars)) != len(model_cvars):
        reasons.append(f"Model {cls_name}.cvar contains duplicate indices {model_cvars}")
    if cls_name != "Hopfield" and len(model_cvars) < len(getattr(model, "coupling_terms", ())):
        reasons.append(f"Model {cls_name}.cvar length ({len(model_cvars)}) is less than coupling_terms ({len(getattr(model, 'coupling_terms', ()))})")
    if bad_c:
        reasons.append(f"Model {cls_name}.cvar contains out-of-range indices {bad_c} for n_svar={model_n_svar}")
    elif hist is not None and getattr(hist, "cvars", None) is not None:
        hist_cvars_list = [int(c) for c in np.atleast_1d(hist.cvars).ravel()]
        if list(model_cvars) != hist_cvars_list:
            reasons.append(f"Simulator.model.cvar ({list(model_cvars)}) does not match configured history.cvars ({hist_cvars_list})")
    return model_cvars


def _check_model_stvar_values(model, cls_name: str, model_n_svar: int, reasons: List[str]) -> None:
    raw_stvar = getattr(model, "stvar", None)
    if raw_stvar is None:
        return
    try:
        stvar_arr = np.atleast_1d(np.asarray(raw_stvar)).ravel()
    except (ValueError, TypeError) as exc:
        reasons.append(f"Invalid {cls_name}.stvar: {exc}")
        return
    if not np.issubdtype(stvar_arr.dtype, np.integer):
        reasons.append(f"Model {cls_name}.stvar must contain integers")
        return
    bad_st = [int(s) for s in stvar_arr if int(s) < 0 or int(s) >= model_n_svar]
    if bad_st:
        reasons.append(f"Model {cls_name}.stvar contains out-of-range indices {bad_st} for n_svar={model_n_svar}")


def _check_model_cvar_and_stvar(model, cls_name: str, model_n_svar: int, hist, reasons: List[str]) -> Optional[List[int]]:
    model_cvars = _check_model_cvar_values(model, cls_name, model_n_svar, hist, reasons)
    _check_model_stvar_values(model, cls_name, model_n_svar, reasons)
    return model_cvars


def _check_model_state_shapes(sim, hist, conn, model_n_svar: int, n_nodes_hint: Optional[int], model_n_modes: int, model_cvars: Optional[List[int]], reasons: List[str]) -> None:
    if n_nodes_hint is None:
        return
    exp_cs_shape = (int(model_n_svar), int(n_nodes_hint), int(model_n_modes))
    cs_obj = getattr(sim, "current_state", None)
    if cs_obj is not None and tuple(np.asarray(cs_obj).shape) != exp_cs_shape:
        reasons.append(f"Simulator.current_state shape {tuple(np.asarray(cs_obj).shape)} != expected 3D shape {exp_cs_shape}")
    if hist is None or getattr(hist, "buffer", None) is None or np.asarray(hist.buffer).ndim != 4 or model_cvars is None or conn is None:
        return
    w = getattr(conn, "weights", None)
    if w is None or np.asarray(w).ndim != 2:
        return
    hb_shape = tuple(np.asarray(hist.buffer).shape)
    exp_hist_nodes = int(np.asarray(w).shape[0])
    if hb_shape[0] < 1 or hb_shape[1] != len(model_cvars) or hb_shape[2] != exp_hist_nodes or hb_shape[3] != int(model_n_modes):
        reasons.append(f"Simulator.history.buffer shape {hb_shape} incompatible with (*, {len(model_cvars)}, {exp_hist_nodes}, {int(model_n_modes)})")


def _check_indexed_2d_param(raw: np.ndarray, cls_name: str, base_attr: str, idx: int, n_coeff: int, n_nodes_hint: Optional[int]) -> Optional[str]:
    if raw.shape[1] == 1 and n_coeff > 1 and raw.shape[0] >= n_coeff and raw.shape[0] > idx:
        return None
    if raw.shape[1] <= idx or (n_nodes_hint is not None and raw.shape[0] not in (1, n_nodes_hint)):
        return f"Model parameter {cls_name}.{base_attr} has incompatible shape {raw.shape} for n_nodes={n_nodes_hint}"
    return None


def _check_indexed_model_param(model, cls_name: str, model_info, key: str, indexed_counts: Dict[str, int], n_nodes_hint: Optional[int]) -> Optional[str]:
    base_attr, idx_s = key.split(":", 1)
    idx, n_coeff = int(idx_s), indexed_counts.get(base_attr, int(idx_s) + 1)
    raw_attr = getattr(model, base_attr, None)
    if raw_attr is None:
        return f"Model parameter {cls_name}.{base_attr} is missing or None"
    raw = np.asarray(raw_attr, dtype=np.float32)
    if not np.all(np.isfinite(raw)):
        return f"Model parameter {cls_name}.{base_attr} contains non-finite values"
    if str(model_info.name) in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder") and base_attr in ("P_e", "P_i"):
        return None if raw.shape in ((10,), (10, 1)) else f"Model parameter {cls_name}.{base_attr} has unsupported shape {raw.shape}; expected (10,) or (10, 1)"
    if raw.ndim == 1:
        return f"Model parameter {cls_name}.{base_attr} index {idx} out of range for shape {raw.shape}" if idx >= raw.size else None
    if raw.ndim == 2:
        return _check_indexed_2d_param(raw, cls_name, base_attr, idx, n_coeff, n_nodes_hint)
    return f"Model parameter {cls_name}.{base_attr} has unsupported shape {raw.shape}"


def _check_scalar_model_param(model, cls_name: str, key: str, derived_slots, n_nodes_hint: Optional[int]) -> Optional[str]:
    val = getattr(model, key, None)
    if val is None:
        if key in derived_slots and hasattr(model, "update_derived_parameters"):
            return None
        return f"Model parameter {cls_name}.{key} is missing or None"
    raw = np.asarray(val, dtype=np.float32)
    if not np.all(np.isfinite(raw)):
        return f"Model parameter {cls_name}.{key} contains non-finite values"
    flat = raw.ravel()
    if flat.size != 1 and n_nodes_hint is not None and not (flat.size == n_nodes_hint and (raw.ndim <= 1 or raw.squeeze().ndim <= 1)):
        return f"Model parameter {cls_name}.{key} has incompatible shape {raw.shape} for n_nodes={n_nodes_hint}"
    return None


def _check_model_params_and_derived(model, cls_name: str, model_info, model_n_modes: int, n_nodes_hint: Optional[int], reasons: List[str]) -> None:
    parm_names_list = [str(p) for p in model_info.parm_names]
    indexed_counts: Dict[str, int] = {}
    for key in parm_names_list:
        if ":" in key:
            b_attr, idx_s = key.split(":", 1)
            indexed_counts[b_attr] = max(indexed_counts.get(b_attr, 0), int(idx_s) + 1)
    derived_slots = _MODEL_DERIVED_PARAM_SLOTS.get(cls_name, ())
    for key in parm_names_list:
        err = (
            _check_indexed_model_param(model, cls_name, model_info, key, indexed_counts, n_nodes_hint)
            if ":" in key
            else _check_scalar_model_param(model, cls_name, key, derived_slots, n_nodes_hint)
        )
        if err is not None:
            reasons.append(err)
            break

    if model_n_modes < 1:
        reasons.append(f"Model {cls_name} has invalid number_of_modes={model_n_modes}")
        return
    try:
        expected_derived = _expected_derived_size(model_info, model_n_modes)
    except ValueError as exc:
        reasons.append(str(exc))
        return
    if expected_derived <= 0:
        return
    try:
        packed_derived = np.ascontiguousarray(dfungen.pack_derived_data(model), dtype=np.float32).ravel()
        if packed_derived.size != expected_derived:
            reasons.append(f"Model {cls_name} derived_data size ({packed_derived.size}) != expected ({expected_derived}) for number_of_modes={model_n_modes}")
        elif not np.all(np.isfinite(packed_derived)):
            reasons.append(f"Model {cls_name} derived_data contains non-finite values")
    except (KeyError, ValueError, RuntimeError, AttributeError) as exc:
        reasons.append(f"Failed to pack derived data for {cls_name}: {exc}")


def _check_model_support(sim, hist, conn, resolved_profile, n_nodes_hint: Optional[int], _ir, reasons: List[str]):
    model = getattr(sim, "model", None)
    if model is None:
        reasons.append("Simulator.model is not configured")
        return None, None, 1, None
    cls = type(model)
    cls_name = cls.__name__
    model_n_modes = int(getattr(model, "number_of_modes", 1))
    model_info = _check_model_hooks_and_lookup(model, _ir, reasons)
    if model_info is None:
        return None, None, model_n_modes, None
    model_n_svar = int(model_info.n_svar)
    _check_model_specific_invariants(model, cls, cls_name, model_n_modes, resolved_profile, reasons)
    try:
        if len(_extract_voi_specs(model)) == 0:
            reasons.append(f"Model {cls_name}.variables_of_interest must be non-empty")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        reasons.append(f"Unsupported variables_of_interest on {cls_name}: {exc}")
    model_cvars = _check_model_cvar_and_stvar(model, cls_name, model_n_svar, hist, reasons)
    _check_model_state_shapes(sim, hist, conn, model_n_svar, n_nodes_hint, model_n_modes, model_cvars, reasons)
    _check_model_params_and_derived(model, cls_name, model_info, model_n_modes, n_nodes_hint, reasons)
    return model_info, model_n_svar, model_n_modes, model_cvars


def _check_integrator_bounds_and_clamps(
    integ, model, model_n_svar: Optional[int], n_nodes_hint: Optional[int], model_n_modes: int, reasons: List[str]
) -> None:
    if model is not None and model_n_svar is not None:
        try:
            _extract_sv_bounds(model, model_n_svar, integrator=integ, prefer_cached=True)
        except (ValueError, NotImplementedError, TypeError, IndexError) as exc:
            reasons.append(f"Unsupported state_variable_boundaries: {exc}")
    if model_n_svar is not None and n_nodes_hint is not None:
        try:
            _extract_clamps(integ, n_nodes_hint, model_n_modes, n_svar=model_n_svar, prefer_cached=True)
        except (ValueError, TypeError, IndexError) as exc:
            reasons.append(f"Unsupported clamped_state_variables: {exc}")


def _check_integrator_hooks_and_schedule(integ, integ_cls, integ_base, resolved_schedule, _ir, reasons: List[str]) -> None:
    from tvb.simulator import integrators as tvb_integ
    hook_names = (
        "scheme", "integrate", "integrate_with_update", "bound_state", "clamp_state",
        "bound_and_clamp", "bound_integration_state", "clamp_integration_state",
        "integration_bound_and_clamp", "_bound_state",
    )
    integ_ov = [m for m in hook_names if getattr(integ_cls, m, None) is not getattr(integ_base, m, None) or m in vars(integ)]
    if integ_ov:
        reasons.append(f"Custom integrator subclass {integ_cls.__name__} overrides {', '.join(integ_ov)} relative to {integ_base.__name__}")
    if resolved_schedule == _ir.CouplingStageMode.PerStage and integ_base is tvb_integ.RungeKutta4thOrderDeterministic:
        reasons.append("CouplingStageMode.PerStage is not supported with RungeKutta4thOrderDeterministic")


def _check_integrator_support(
    sim, model, model_n_svar: Optional[int], n_nodes_hint: Optional[int],
    model_n_modes: int, resolved_schedule, rng_mode: str, _ir, reasons: List[str],
) -> Optional[float]:
    from tvb.simulator import integrators as tvb_integ
    integ = getattr(sim, "integrator", None)
    if integ is None:
        reasons.append("Simulator.integrator is not configured")
        return None
    raw_dt = getattr(integ, "dt", None)
    dt_val: Optional[float] = None
    if raw_dt is None or not math.isfinite(float(raw_dt)) or float(raw_dt) <= 0.0:
        reasons.append(f"Simulator.integrator.dt must be finite and > 0, got {raw_dt!r}")
    else:
        dt_val = float(raw_dt)
    integ_cls = type(integ)
    if isinstance(integ, tvb_integ.SciPyODEBase):
        reasons.append(f"SciPy adaptive integrator {integ_cls.__name__} is not supported by TVB C++ IR")
        return dt_val
    supported = (
        tvb_integ.EulerDeterministic, tvb_integ.EulerStochastic,
        tvb_integ.HeunDeterministic, tvb_integ.HeunStochastic,
        tvb_integ.RungeKutta4thOrderDeterministic, tvb_integ.Identity, tvb_integ.IdentityStochastic,
    )
    integ_base = next((b for b in integ_cls.__mro__ if b in supported), None)
    if integ_base is None:
        reasons.append(f"Integrator {integ_cls.__name__} is not supported by TVB C++ IR")
        return dt_val
    _check_integrator_hooks_and_schedule(integ, integ_cls, integ_base, resolved_schedule, _ir, reasons)
    _check_integrator_bounds_and_clamps(integ, model, model_n_svar, n_nodes_hint, model_n_modes, reasons)
    if isinstance(integ, tvb_integ.IntegratorStochastic):
        exp_shape = (model_n_svar, n_nodes_hint, model_n_modes) if (model_n_svar is not None and n_nodes_hint is not None) else None
        _check_noise_support(
            getattr(integ, "noise", None), label="integrator.noise", reasons=reasons, ir_mod=_ir,
            expected_shape=exp_shape, state_variable_mask=getattr(model, "state_variable_mask", None) if model is not None else None,
            classic_broadcast=True, rng_mode=rng_mode, dt_val=dt_val,
        )
    return dt_val


def _check_single_coupling_param(cfun, c_cls, attr_name: str, cfun_bcast_shape, reasons: List[str]) -> None:
    val = getattr(cfun, attr_name, None)
    if val is None:
        return
    arr = np.asarray(val)
    flat = arr.ravel()
    if flat.size == 0:
        reasons.append(f"Coupling {c_cls.__name__}.{attr_name} is empty")
        return
    if flat.size > 1 and not np.all(flat == flat[0]):
        reasons.append(f"Coupling {c_cls.__name__}.{attr_name} has non-uniform spatialized/array values (shape {arr.shape})")
        return
    if cfun_bcast_shape is not None and arr.ndim > 0 and flat.size > 1:
        try:
            np.broadcast_to(arr, cfun_bcast_shape)
        except ValueError:
            reasons.append(f"Coupling {c_cls.__name__}.{attr_name} shape {arr.shape} is not broadcast-compatible with {cfun_bcast_shape}")
            return
    try:
        if not math.isfinite(float(flat[0])):
            reasons.append(f"Coupling {c_cls.__name__}.{attr_name} must be finite")
    except (ValueError, TypeError):
        reasons.append(f"Coupling {c_cls.__name__}.{attr_name} is not numeric")


def _check_coupling_params_support(cfun, c_cls, c_base, cfun_bcast_shape, reasons: List[str]) -> None:
    for attr_name, _ in _IR_CFUN_PARAM_ATTRS.get(c_base.__name__, ()):
        _check_single_coupling_param(cfun, c_cls, attr_name, cfun_bcast_shape, reasons)


def _check_presigmoidal_coupling(cfun, model_info, model_cvars, model_n_modes: int, resolved_profile, _ir, reasons: List[str]) -> None:
    dyn_arr = np.asarray(getattr(cfun, "dynamic", False)).ravel()
    if dyn_arr.size == 0 or (dyn_arr.size > 1 and not np.all(dyn_arr == dyn_arr[0])):
        reasons.append("PreSigmoidal.dynamic must be a uniform scalar boolean")
        return
    is_dynamic = bool(dyn_arr[0])
    if not is_dynamic:
        if resolved_profile == _ir.ScientificProfile.ClassicCompat:
            reasons.append("Classic PreSigmoidal(dynamic=False) uses legacy transposed-axis reduction; use dynamic=True or Python backend")
        return
    if model_cvars is not None and len(model_cvars) != 2:
        reasons.append(f"PreSigmoidal(dynamic=True) requires len(model.cvar) == 2, got {len(model_cvars)}")
    if model_info is not None and int(model_info.n_cvar) != 2:
        reasons.append(f"PreSigmoidal(dynamic=True) requires compiled model n_cvar == 2, got {int(model_info.n_cvar)} on {model_info.name}")
    if resolved_profile == _ir.ScientificProfile.ClassicCompat and model_n_modes > 1:
        reasons.append(f"Classic PreSigmoidal(dynamic=True) does not support number_of_modes > 1 (got {model_n_modes})")
    g_arr = np.asarray(getattr(cfun, "globalT", False)).ravel()
    if g_arr.size != 1:
        return
    expected_sliceT = 0 if bool(g_arr[0]) else slice(None)
    actual_sliceT = getattr(cfun, "sliceT", expected_sliceT)
    if actual_sliceT != expected_sliceT:
        reasons.append(f"PreSigmoidal.sliceT ({actual_sliceT!r}) is stale relative to globalT={bool(g_arr[0])}; call cfun.configure()/sim.configure()")


def _check_coupling_support(sim, conn, model_info, model_cvars, model_n_modes: int, resolved_profile, _ir, reasons: List[str]) -> None:
    from tvb.simulator import coupling as tvb_coupling
    cfun = getattr(sim, "coupling", None)
    if cfun is None:
        reasons.append("Simulator.coupling is not configured")
        return
    c_cls = type(cfun)
    c_base, _ = _resolve_stock_coupling_base(cfun)
    if c_base is None:
        reasons.append(f"Coupling {c_cls.__name__} is not supported by TVB C++ IR")
        return
    c_ov = [m for m in ("__call__", "pre", "post") if getattr(c_cls, m, None) is not getattr(c_base, m, None) or m in vars(cfun)]
    if c_ov:
        reasons.append(f"Custom coupling subclass {c_cls.__name__} overrides {', '.join(c_ov)} relative to {c_base.__name__}")
    cfun_bcast_shape = None
    if model_cvars is not None and conn is not None and getattr(conn, "weights", None) is not None and np.asarray(conn.weights).ndim == 2 and np.asarray(conn.weights).shape[0] > 0:
        cfun_bcast_shape = (len(model_cvars), int(np.asarray(conn.weights).shape[0]), model_n_modes)
    _check_coupling_params_support(cfun, c_cls, c_base, cfun_bcast_shape, reasons)
    if c_base is tvb_coupling.PreSigmoidal:
        _check_presigmoidal_coupling(cfun, model_info, model_cvars, model_n_modes, resolved_profile, _ir, reasons)
    elif c_base is tvb_coupling.SigmoidalJansenRit and model_cvars is not None and len(model_cvars) != 2:
        reasons.append(f"SigmoidalJansenRit requires len(model.cvar) == 2, got {len(model_cvars)}")
    if model_info is not None and model_cvars is not None and len(model_cvars) > int(model_info.n_cvar):
        reasons.append(f"Model {model_info.name}.cvar length ({len(model_cvars)}) exceeds compiled n_cvar ({int(model_info.n_cvar)})")


def _check_monitor_dt_and_period(mon, m_base, m_name: str, dt_val: Optional[float], periodic_monitors, reasons: List[str]):
    m_dt = getattr(mon, "dt", None)
    if m_dt is None or not math.isfinite(float(m_dt)) or float(m_dt) <= 0.0:
        reasons.append(f"Monitor {m_name}.dt is not configured (got {m_dt!r}; call sim.configure() first)")
    elif dt_val is not None and abs(float(m_dt) - dt_val) > 1e-12 * max(1.0, dt_val):
        reasons.append(f"Monitor {m_name}.dt ({float(m_dt)}) != integrator.dt ({dt_val}); re-run sim.configure()")
    if m_base not in periodic_monitors:
        return None, None
    m_period = getattr(mon, "period", None)
    if m_period is None or not math.isfinite(float(m_period)) or float(m_period) <= 0.0:
        reasons.append(f"Monitor {m_name}.period must be finite and > 0, got {m_period!r}")
    m_istep = getattr(mon, "istep", None)
    if m_istep is None or int(m_istep) < 1:
        reasons.append(f"Monitor {m_name}.istep is not configured (got {m_istep!r})")
    return m_period, m_istep


def _check_monitor_vois(mon, m_base, m_name: str, model_info, model_cvars, n_model_vois: Optional[int], reasons: List[str]) -> List[int]:
    from tvb.simulator import monitors as tvb_mon
    if m_base is tvb_mon.Raw:
        return []
    try:
        m_vois = _monitor_voi_indices(mon)
    except (ValueError, TypeError) as exc:
        reasons.append(f"Monitor {m_name} has invalid variables_of_interest: {exc}")
        return []
    if not m_vois:
        return m_vois
    is_aff = m_base in (tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage)
    voi_limit = n_model_vois
    if is_aff and model_cvars is not None:
        voi_limit = min(len(model_cvars), int(model_info.n_cvar)) if model_info is not None else len(model_cvars)
    if voi_limit is not None:
        bad_v = [v for v in m_vois if v < 0 or v >= voi_limit]
        if bad_v:
            reasons.append(f"Monitor {m_name} variables_of_interest {bad_v} out of range [0, {voi_limit})")
    return m_vois


def _check_monitor_base_and_vois(
    mon, m_base, m_name: str, dt_val: Optional[float], periodic_monitors,
    model_info, model_cvars, n_model_vois: Optional[int], reasons: List[str],
):
    m_period, m_istep = _check_monitor_dt_and_period(mon, m_base, m_name, dt_val, periodic_monitors, reasons)
    m_vois = _check_monitor_vois(mon, m_base, m_name, model_info, model_cvars, n_model_vois, reasons)
    return m_period, m_istep, m_vois


def _unmask_cached_eeg_ref(mon, n_sens_m: int) -> Optional[np.ndarray]:
    raw_cached_rv = getattr(mon, "_ref_vec", None)
    if raw_cached_rv is None:
        return None
    cached_rv = np.asarray(raw_cached_rv, dtype=np.float32).ravel()
    rmask = getattr(mon, "_ref_vec_mask", None)
    if rmask is None:
        return cached_rv
    mb = np.asarray(rmask, dtype=bool).ravel()
    if mb.size == n_sens_m and int(mb.sum()) == cached_rv.size:
        full_cached = np.zeros(n_sens_m, dtype=np.float32)
        full_cached[mb] = cached_rv
        return full_cached
    return cached_rv


def _check_eeg_monitor_ref(mon, n_sens_m: int, gain_arr, resolved_profile, _ir, reasons: List[str]) -> None:
    try:
        rv = _extract_eeg_ref_vec(mon, n_sens_m, profile=resolved_profile or _ir.ScientificProfile.ClassicCompat, gain=gain_arr)
        if rv is not None and not np.all(np.isfinite(rv)):
            reasons.append("EEG ref_vec contains non-finite values")
        elif resolved_profile == _ir.ScientificProfile.ClassicCompat:
            cached_rv = _unmask_cached_eeg_ref(mon, n_sens_m)
            if cached_rv is None:
                return
            exp_rv = np.zeros(n_sens_m, dtype=np.float32) if rv is None else rv
            if cached_rv.size != n_sens_m or not np.allclose(cached_rv, exp_rv, rtol=1e-6, atol=1e-7):
                reasons.append("EEG._ref_vec is stale relative to live EEG.reference (call sim.configure() after changing EEG.reference)")
    except (ValueError, TypeError) as exc:
        reasons.append(f"Invalid EEG reference configuration: {exc}")


def _check_proj_gain_matrix(mon, m_name: str, n_nodes_hint: Optional[int], reasons: List[str]):
    try:
        gain_arr = _extract_projection_gain(mon)
    except (ValueError, TypeError, AttributeError) as exc:
        reasons.append(f"Monitor {m_name} gain is not configured: {exc}")
        return None, None
    n_sens_m = int(gain_arr.shape[0])
    if not np.all(np.isfinite(gain_arr)):
        reasons.append(f"Monitor {m_name}.gain contains non-finite values")
    if n_nodes_hint is not None and int(gain_arr.shape[1]) != n_nodes_hint:
        reasons.append(f"Monitor {m_name}.gain cols ({gain_arr.shape[1]}) != n_nodes ({n_nodes_hint})")
    return n_sens_m, gain_arr


def _check_proj_period_and_gain(
    mon, m_name: str, m_period, m_vois: List[int], n_nodes_hint: Optional[int],
    n_model_vois: Optional[int], dt_val: Optional[float], reasons: List[str],
):
    p_steps = getattr(mon, "_period_in_steps", None)
    if p_steps is None or int(p_steps) < 1:
        reasons.append(f"Monitor {m_name}._period_in_steps is not configured (got {p_steps!r})")
    elif dt_val is not None and m_period is not None and math.isfinite(float(m_period)) and float(m_period) > 0.0:
        exp_p = int(float(m_period) / dt_val)
        if exp_p >= 1 and int(p_steps) != exp_p:
            reasons.append(f"Monitor {m_name}._period_in_steps ({int(p_steps)}) != int(period / dt) ({exp_p}); re-run sim.configure()")
    proj_state = getattr(mon, "_state", None)
    if proj_state is None:
        reasons.append(f"Monitor {m_name}._state is not configured")
    n_sens_m, gain_arr = _check_proj_gain_matrix(mon, m_name, n_nodes_hint, reasons)
    if proj_state is not None and n_sens_m is not None:
        exp_p_voi = len(m_vois) if m_vois else n_model_vois
        if exp_p_voi is not None and tuple(np.asarray(proj_state).shape) != (int(n_sens_m), int(exp_p_voi)):
            reasons.append(f"Monitor {m_name}._state shape {tuple(np.asarray(proj_state).shape)} != expected ({int(n_sens_m)}, {int(exp_p_voi)}); re-run sim.configure()")
    return n_sens_m, gain_arr


def _check_proj_usable_sensors(mon, m_name: str, n_sens_m: int, gain_arr, resolved_profile, _ir, reasons: List[str]) -> None:
    sensors = getattr(mon, "sensors", None)
    usable = getattr(sensors, "usable", None) if sensors is not None else None
    if usable is None:
        return
    u_arr = np.asarray(usable, dtype=bool).ravel()
    if u_arr.size > 0 and u_arr.size != n_sens_m:
        reasons.append(f"Monitor {m_name}.sensors.usable length ({u_arr.size}) != n_sensors ({n_sens_m})")
    elif u_arr.size == n_sens_m and gain_arr is not None and resolved_profile == _ir.ScientificProfile.ClassicCompat and np.any(~u_arr) and np.any(gain_arr[~u_arr]):
        reasons.append(f"Monitor {m_name}.sensors.usable was modified after configure() (unusable sensor rows still non-zero in gain)")


def _check_proj_sensors_and_obs(
    mon, m_base, m_name: str, m_vois: List[int], n_sens_m: Optional[int], gain_arr,
    n_model_vois: Optional[int], dt_val: Optional[float], resolved_profile, rng_mode: str, _ir, reasons: List[str],
) -> None:
    from tvb.simulator import monitors as tvb_mon
    if n_sens_m is not None:
        _check_proj_usable_sensors(mon, m_name, n_sens_m, gain_arr, resolved_profile, _ir, reasons)
        if m_base is tvb_mon.EEG:
            _check_eeg_monitor_ref(mon, n_sens_m, gain_arr, resolved_profile, _ir, reasons)
    obs = getattr(mon, "obsnoise", None)
    if obs is not None:
        obs_shape = (len(m_vois) or (n_model_vois or 0), n_sens_m) if n_sens_m is not None else None
        _check_noise_support(
            obs, label=f"{m_name}.obsnoise", reasons=reasons, ir_mod=_ir, is_obsnoise=True,
            obs_profile=resolved_profile, obs_shape=obs_shape, rng_mode=rng_mode, dt_val=dt_val,
        )


def _check_proj_monitor_support(
    mon, m_base, m_name: str, m_period, m_vois: List[int], n_nodes_hint: Optional[int],
    n_model_vois: Optional[int], dt_val: Optional[float], resolved_profile, rng_mode: str, _ir, reasons: List[str],
) -> None:
    n_sens_m, gain_arr = _check_proj_period_and_gain(
        mon, m_name, m_period, m_vois, n_nodes_hint, n_model_vois, dt_val, reasons
    )
    _check_proj_sensors_and_obs(
        mon, m_base, m_name, m_vois, n_sens_m, gain_arr, n_model_vois, dt_val, resolved_profile, rng_mode, _ir, reasons
    )


def _check_bold_hrf_kernel(mon, m_name: str, _ir, reasons: List[str]) -> None:
    hrf_eq = getattr(mon, "hrf_kernel", None)
    if hrf_eq is None:
        reasons.append(f"Monitor {m_name}.hrf_kernel is not configured")
        return
    if isinstance(hrf_eq, _ir.EquationSpec):
        return
    eq_cls = type(hrf_eq)
    if not eq_cls.__module__.startswith(_TVB_EQUATIONS_MOD_PREFIX):
        stock_eq = next((b for b in eq_cls.__mro__[1:] if b.__module__.startswith(_TVB_EQUATIONS_MOD_PREFIX)), None)
        if stock_eq is None or getattr(eq_cls, "evaluate", None) is not getattr(stock_eq, "evaluate", None) or "evaluate" in vars(hrf_eq):
            reasons.append(f"Monitor {m_name} uses custom hrf_kernel {eq_cls.__name__}")
    try:
        _lower_equation(hrf_eq)
        eq_err = _validate_classic_equation_params(hrf_eq, label=f"{m_name}.hrf_kernel")
        if eq_err is not None:
            reasons.append(eq_err)
    except (NotImplementedError, ValueError, TypeError) as exc:
        reasons.append(f"Monitor {m_name} has unsupported hrf_kernel: {exc}")


def _check_bold_stock_pair(
    mon, m_name: str, ii_val, hrf_len_b: Optional[int], exp_bv: Optional[int],
    n_nodes_hint: Optional[int], model_n_modes: int, reasons: List[str],
) -> None:
    b_stock, b_istk = getattr(mon, "_stock", None), getattr(mon, "_interim_stock", None)
    if b_stock is None or np.asarray(b_stock).ndim != 4:
        reasons.append(f"Monitor {m_name}._stock is not configured")
    elif hrf_len_b is not None and n_nodes_hint is not None and exp_bv is not None:
        exp_bs = (hrf_len_b, int(exp_bv), int(n_nodes_hint), int(model_n_modes))
        if tuple(np.asarray(b_stock).shape) != exp_bs:
            reasons.append(f"Monitor {m_name}._stock shape {tuple(np.asarray(b_stock).shape)} != expected {exp_bs}")
    if b_istk is None or np.asarray(b_istk).ndim != 4:
        reasons.append(f"Monitor {m_name}._interim_stock is not configured")
    elif ii_val is not None and int(ii_val) >= 1 and n_nodes_hint is not None and exp_bv is not None:
        exp_is = (int(ii_val), int(exp_bv), int(n_nodes_hint), int(model_n_modes))
        if tuple(np.asarray(b_istk).shape) != exp_is:
            reasons.append(f"Monitor {m_name}._interim_stock shape {tuple(np.asarray(b_istk).shape)} != expected {exp_is}")


def _check_bold_monitor_support(
    mon, m_name: str, m_vois: List[int], n_nodes_hint: Optional[int],
    n_model_vois: Optional[int], model_n_modes: int, dt_val: Optional[float], _ir, reasons: List[str],
) -> None:
    if dt_val is not None and dt_val > 4.0:
        reasons.append(f"Monitor {m_name} requires integrator.dt <= 4.0 ms (got dt={dt_val})")
    ii_val = getattr(mon, "_interim_istep", None)
    if ii_val is None or int(ii_val) < 1:
        reasons.append(f"Monitor {m_name}._interim_istep is not configured or < 1 (got {ii_val!r})")
    elif dt_val is not None:
        sample_rate_b = float(getattr(mon, "_stock_sample_rate", 2.0 ** -2))
        exp_ii = max(1, int(round((1.0 / sample_rate_b) / dt_val)))
        if int(ii_val) != exp_ii:
            reasons.append(f"Monitor {m_name}._interim_istep ({int(ii_val)}) != round({1.0 / sample_rate_b}/{dt_val}) ({exp_ii}); re-run sim.configure()")
    hrf_raw = getattr(mon, "hemodynamic_response_function", None)
    hrf_len_b = None
    if hrf_raw is None:
        reasons.append(f"Monitor {m_name}.hemodynamic_response_function is not configured")
    else:
        hrf_arr = np.asarray(hrf_raw, dtype=np.float64).ravel()
        hrf_len_b = int(hrf_arr.size)
        if hrf_arr.size == 0 or not np.all(np.isfinite(hrf_arr)):
            reasons.append(f"Monitor {m_name}.hemodynamic_response_function must be non-empty and finite")
    exp_bv = len(m_vois) if m_vois else n_model_vois
    _check_bold_stock_pair(mon, m_name, ii_val, hrf_len_b, exp_bv, n_nodes_hint, model_n_modes, reasons)
    _check_bold_hrf_kernel(mon, m_name, _ir, reasons)


def _check_bold_roi_mapping_entries(rm_arr: np.ndarray, n_rois_b: Optional[int], resolved_profile, _ir, reasons: List[str]) -> None:
    if n_rois_b is None or int(n_rois_b) <= 0:
        reasons.append("BoldRegionROI requires no_regions > 0")
        return
    if rm_arr.size == 0:
        return
    if not np.all(np.isfinite(rm_arr)) or not np.issubdtype(rm_arr.dtype, np.integer):
        reasons.append("BoldRegionROI region_mapping must contain finite integers")
        return
    if int(np.min(rm_arr)) < 0 or int(np.max(rm_arr)) >= int(n_rois_b):
        reasons.append(f"BoldRegionROI region_mapping entries out of range [0, {int(n_rois_b)})")
        return
    if resolved_profile == _ir.ScientificProfile.ClassicCompat and np.any(np.bincount(rm_arr.astype(np.int64), minlength=int(n_rois_b)) == 0):
        reasons.append("Classic BoldRegionROI has empty ROI(s) with 0 mapped vertices (Python emits NaN vs 0.0 in C++)")


def _check_bold_roi_monitor_support(
    mon, surf, conn, m_vois: List[int], n_nodes_hint: Optional[int], resolved_profile, _ir, reasons: List[str]
) -> None:
    if resolved_profile == _ir.ScientificProfile.ClassicCompat and m_vois and m_vois != list(range(len(m_vois))):
        reasons.append(f"Classic BoldRegionROI with non-identity variables_of_interest {m_vois} applies double VOI indexing in Python")
    rm_b = getattr(mon, "region_mapping", None)
    if rm_b is None and surf is not None:
        rm_b = getattr(surf, "region_mapping", None)
    if rm_b is None:
        reasons.append("BoldRegionROI requires a surface simulation or explicit region_mapping")
        return
    rm_arr = np.asarray(getattr(rm_b, "array_data", rm_b)).ravel()
    n_rois_b = getattr(mon, "no_regions", None)
    if n_rois_b is None and conn is not None:
        n_rois_b = getattr(conn, "number_of_regions", None)
    if n_nodes_hint is not None and rm_arr.size != n_nodes_hint:
        reasons.append(f"BoldRegionROI region_mapping length ({rm_arr.size}) != n_nodes ({n_nodes_hint})")
    _check_bold_roi_mapping_entries(rm_arr, n_rois_b, resolved_profile, _ir, reasons)


def _resolve_monitor_base(m_cls, supported_monitors, base_mon_cls):
    for b in m_cls.__mro__:
        if b.__name__ in _CLASSIC_UNSUPPORTED_MONITOR_NAMES:
            return None
        if b in supported_monitors:
            return b
        if b.__module__.startswith("tvb.simulator.monitors") and b is not base_mon_cls:
            return None
    return None


def _check_single_monitor_support(
    mon, mi_idx: int, sim, surf, conn, model_info, model_cvars, n_nodes_hint, n_model_vois, model_n_modes,
    dt_val, resolved_profile, rng_mode, _ir, seen_stateful_mon_ids, supported_monitors, periodic_monitors, proj_monitors, reasons,
) -> None:
    from tvb.simulator import monitors as tvb_mon
    m_cls = type(mon)
    m_name = m_cls.__name__
    m_base = None if m_name in _CLASSIC_UNSUPPORTED_MONITOR_NAMES else _resolve_monitor_base(m_cls, supported_monitors, tvb_mon.Monitor)
    if m_base is None:
        reasons.append(f"Monitor {m_name} is not supported by classic C++ execution")
        return
    if m_base not in (tvb_mon.Raw, tvb_mon.AfferentCoupling):
        mid_key = id(mon)
        if mid_key in seen_stateful_mon_ids:
            reasons.append(f"Duplicate stateful monitor instance {m_name} shared between {seen_stateful_mon_ids[mid_key]} and monitors[{mi_idx}]")
        else:
            seen_stateful_mon_ids[mid_key] = f"monitors[{mi_idx}]({m_name})"
    m_ov = [m for m in ("record", "sample") if getattr(m_cls, m, None) is not getattr(m_base, m, None) or m in vars(mon)]
    if m_ov:
        reasons.append(f"Custom monitor subclass {m_name} overrides {', '.join(m_ov)} relative to {m_base.__name__}")
        return
    m_period, m_istep, m_vois = _check_monitor_base_and_vois(
        mon, m_base, m_name, dt_val, periodic_monitors, model_info, model_cvars, n_model_vois, reasons
    )
    if m_base in (tvb_mon.TemporalAverage, tvb_mon.AfferentCouplingTemporalAverage):
        _check_tavg_stock_shape(mon, m_base, m_name, m_istep, m_vois, n_nodes_hint, model_cvars, n_model_vois, model_n_modes, reasons)
    if m_base is tvb_mon.SpatialAverage:
        _check_spatial_avg_monitor(mon, sim, n_nodes_hint, reasons)
    if m_base in proj_monitors:
        _check_proj_monitor_support(mon, m_base, m_name, m_period, m_vois, n_nodes_hint, n_model_vois, dt_val, resolved_profile, rng_mode, _ir, reasons)
    if m_base in (tvb_mon.Bold, tvb_mon.BoldRegionROI):
        _check_bold_monitor_support(mon, m_name, m_vois, n_nodes_hint, n_model_vois, model_n_modes, dt_val, _ir, reasons)
    if m_base is tvb_mon.BoldRegionROI:
        _check_bold_roi_monitor_support(mon, surf, conn, m_vois, n_nodes_hint, resolved_profile, _ir, reasons)


def _check_tavg_stock_shape(mon, m_base, m_name: str, m_istep, m_vois: List[int], n_nodes_hint, model_cvars, n_model_vois, model_n_modes: int, reasons: List[str]) -> None:
    from tvb.simulator import monitors as tvb_mon
    st_buf = getattr(mon, "_stock", None)
    if st_buf is None or np.asarray(st_buf).ndim != 4:
        reasons.append(f"Monitor {m_name}._stock is not configured")
        return
    if m_istep is None or int(m_istep) < 1 or n_nodes_hint is None:
        return
    is_aff_t = m_base is tvb_mon.AfferentCouplingTemporalAverage
    if m_vois:
        exp_v = len(m_vois)
    elif is_aff_t and model_cvars is not None:
        exp_v = len(model_cvars)
    else:
        exp_v = n_model_vois
    if exp_v is not None:
        exp_shape = (int(m_istep), int(exp_v), int(n_nodes_hint), int(model_n_modes))
        if tuple(np.asarray(st_buf).shape) != exp_shape:
            reasons.append(f"Monitor {m_name}._stock shape {tuple(np.asarray(st_buf).shape)} != expected {exp_shape}")


def _check_spatial_avg_monitor(mon, sim, n_nodes_hint: Optional[int], reasons: List[str]) -> None:
    if getattr(mon, "spatial_mean", None) is None:
        reasons.append("SpatialAverage.spatial_mean is not configured")
        return
    try:
        sm_arr = _resolve_spatial_mean(mon, sim=sim)
        if sm_arr.shape[0] <= 0:
            reasons.append("SpatialAverage.spatial_mean has 0 rows")
        elif n_nodes_hint is not None and sm_arr.shape[1] != n_nodes_hint:
            reasons.append(f"SpatialAverage.spatial_mean cols ({sm_arr.shape[1]}) != n_nodes ({n_nodes_hint})")
        elif not np.all(np.isfinite(sm_arr)):
            reasons.append("SpatialAverage.spatial_mean contains non-finite values")
    except (ValueError, TypeError, AttributeError) as exc:
        reasons.append(f"Invalid SpatialAverage configuration: {exc}")


def _check_monitors_support(
    sim, surf, conn, model, model_info, model_cvars, n_nodes_hint: Optional[int],
    model_n_modes: int, dt_val: Optional[float], resolved_profile, rng_mode: str, _ir, reasons: List[str],
):
    from tvb.simulator import monitors as tvb_mon
    raw_mons = getattr(sim, "monitors", None)
    if raw_mons is None:
        mons_seq = ()
    elif isinstance(raw_mons, _AbcSequence):
        mons_seq = raw_mons
    else:
        mons_seq = (raw_mons,)
    supported_monitors = (
        tvb_mon.Raw, tvb_mon.SubSample, tvb_mon.TemporalAverage, tvb_mon.GlobalAverage,
        tvb_mon.SpatialAverage, tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage,
        tvb_mon.Projection, tvb_mon.EEG, tvb_mon.MEG, tvb_mon.iEEG, tvb_mon.Bold, tvb_mon.BoldRegionROI,
    )
    proj_monitors = (tvb_mon.Projection, tvb_mon.EEG, tvb_mon.MEG, tvb_mon.iEEG)
    periodic_monitors = (
        tvb_mon.SubSample, tvb_mon.TemporalAverage, tvb_mon.GlobalAverage, tvb_mon.SpatialAverage,
        tvb_mon.AfferentCouplingTemporalAverage, tvb_mon.Projection, tvb_mon.EEG, tvb_mon.MEG,
        tvb_mon.iEEG, tvb_mon.Bold, tvb_mon.BoldRegionROI,
    )
    n_model_vois = len(getattr(model, "variables_of_interest", ())) if model is not None else None
    seen_stateful_mon_ids: Dict[int, str] = {}
    for mi_idx, mon in enumerate(mons_seq):
        _check_single_monitor_support(
            mon, mi_idx, sim, surf, conn, model_info, model_cvars, n_nodes_hint, n_model_vois, model_n_modes,
            dt_val, resolved_profile, rng_mode, _ir, seen_stateful_mon_ids, supported_monitors, periodic_monitors, proj_monitors, reasons,
        )
    return mons_seq


def _check_shared_rng_streams(integ, mons_seq, reasons: List[str]) -> None:
    from tvb.simulator import integrators as tvb_integ
    seen_rng_streams: Dict[int, str] = {}
    if integ is not None and isinstance(integ, tvb_integ.IntegratorStochastic):
        integ_nz = getattr(integ, "noise", None)
        integ_rs = getattr(integ_nz, "random_stream", None) if integ_nz is not None else None
        if integ_rs is not None:
            seen_rng_streams[id(integ_rs)] = "integrator.noise.random_stream"
    for mi, mon in enumerate(mons_seq):
        obs = getattr(mon, "obsnoise", None)
        obs_rs = getattr(obs, "random_stream", None) if obs is not None else None
        if obs_rs is not None:
            owner_lbl = f"monitors[{mi}]({type(mon).__name__}).obsnoise.random_stream"
            rs_id = id(obs_rs)
            if rs_id in seen_rng_streams:
                reasons.append(f"Shared RandomState instance between {seen_rng_streams[rs_id]} and {owner_lbl} is not supported by TVB C++ IR")
            else:
                seen_rng_streams[rs_id] = owner_lbl


def _check_stimulus_support(sim, surf, n_nodes_hint: Optional[int], resolved_profile, dt_val: Optional[float], _ir, reasons: List[str]) -> None:
    from tvb.datatypes import equations as tvb_eq, patterns as tvb_patterns
    stim = getattr(sim, "stimulus", None)
    if stim is None:
        return
    s_cls = type(stim)
    stim_err = _check_classic_stimulus_hooks(stim)
    if stim_err is not None:
        reasons.append(stim_err)
        return
    sp_pat = getattr(stim, "_spatial_pattern", None)
    if sp_pat is None:
        reasons.append(f"Stimulus {s_cls.__name__} spatial_pattern is not configured")
    else:
        sp_arr = np.asarray(sp_pat, dtype=np.float64).ravel()
        eff_size = sp_arr.size
        can_pad = (
            (resolved_profile != _ir.ScientificProfile.ClassicCompat or getattr(sim, "backend", "auto") == "cpp")
            and surf is not None and isinstance(stim, tvb_patterns.StimuliSurface)
            and n_nodes_hint is not None and sp_arr.size == int(getattr(surf, "number_of_vertices", 0))
            and sp_arr.size < n_nodes_hint
        )
        if can_pad:
            eff_size = n_nodes_hint
        if n_nodes_hint is not None and eff_size != n_nodes_hint:
            reasons.append(f"Stimulus spatial_pattern size ({sp_arr.size}) != n_nodes ({n_nodes_hint})")
        if not np.all(np.isfinite(sp_arr)):
            reasons.append("Stimulus spatial_pattern contains non-finite values")
    _check_stimulus_temporal(sim, s_cls, stim, dt_val, reasons)


def _check_stimulus_temporal_eq(sim, s_cls, t_eq, t_pat, dt_val: Optional[float], reasons: List[str]) -> None:
    from tvb.datatypes import equations as tvb_eq
    if _is_stock_analytic_temporal_equation(t_eq):
        try:
            _lower_equation(t_eq)
            eq_err = _validate_classic_equation_params(t_eq, label=f"{s_cls.__name__}.temporal")
            if eq_err is not None:
                reasons.append(eq_err)
        except (NotImplementedError, ValueError, TypeError) as exc:
            reasons.append(f"Invalid stimulus temporal equation: {exc}")
        return
    if not callable(getattr(t_eq, "evaluate", None)):
        reasons.append(f"Stimulus temporal equation {type(t_eq).__name__} is not callable (missing evaluate)")
        return
    if t_pat is not None or dt_val is None:
        return
    try:
        t_grid = np.r_[0.0 : float(getattr(sim, "simulation_length", 1.0)) : float(dt_val)].reshape((1, -1))
        t_probe = np.asarray(tvb_eq.Equation.evaluate(t_eq, t_grid), dtype=np.float64)
        if not np.all(np.isfinite(t_probe)):
            reasons.append(f"Stimulus temporal equation {type(t_eq).__name__} evaluates to non-finite values")
    except Exception as exc:
        reasons.append(f"Failed to evaluate stimulus temporal equation {type(t_eq).__name__}: {exc}")


def _check_stimulus_temporal(sim, s_cls, stim, dt_val: Optional[float], reasons: List[str]) -> None:
    t_eq, t_pat = getattr(stim, "temporal", None), getattr(stim, "_temporal_pattern", None)
    if t_eq is None and t_pat is None:
        reasons.append(f"Stimulus {s_cls.__name__} has no temporal equation or pattern")
        return
    if t_eq is not None:
        _check_stimulus_temporal_eq(sim, s_cls, t_eq, t_pat, dt_val, reasons)
    if t_pat is not None and not np.all(np.isfinite(np.asarray(t_pat, dtype=np.float64))):
        reasons.append("Stimulus temporal_pattern contains non-finite values")


def check_classic_cpp_support(
    sim,
    *,
    profile: Union[str, ir.ScientificProfile] = "classic_compat",
    coupling_schedule: Union[str, ir.CouplingStageMode] = "once_per_step",
    rng_mode: str = "numpy",
) -> Tuple[bool, List[str]]:
    """Inspect a classic ``Simulator`` and report whether C++ IR execution is supported.

    Pure inspection: never mutates ``sim`` or executes any simulation steps.
    Returns ``(is_supported, reasons)`` where ``reasons`` lists a human-readable
    diagnostic for every unsupported component or option.
    """
    unavail = _check_cpp_executor_available()
    if unavail is not None:
        return False, unavail
    from tvb.simulator.backend.cpp import _cpp as _ext
    _ir = getattr(_ext, "ir", None)

    reasons: List[str] = []
    _check_sim_hooks_and_state(sim, reasons)

    resolved_profile: Optional[ir.ScientificProfile] = None
    try:
        resolved_profile, _ = resolve_classic_profile(profile)
    except ValueError as exc:
        reasons.append(str(exc))

    resolved_schedule: Optional[ir.CouplingStageMode] = None
    try:
        resolved_schedule, _ = resolve_classic_coupling_schedule(coupling_schedule)
    except ValueError as exc:
        reasons.append(str(exc))

    if rng_mode not in ("numpy", "philox"):
        reasons.append(f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'")

    conn, surf = getattr(sim, "connectivity", None), getattr(sim, "surface", None)
    n_rois = _check_connectivity_support(conn, reasons)
    n_nodes_hint = _check_surface_support(surf, n_rois, resolved_profile, reasons) if surf is not None else n_rois
    if getattr(sim, "number_of_nodes", None) is not None:
        n_nodes_hint = int(sim.number_of_nodes)

    hist = getattr(sim, "history", None)
    model_info, model_n_svar, model_n_modes, model_cvars = _check_model_support(
        sim, hist, conn, resolved_profile, n_nodes_hint, _ir, reasons
    )
    dt_val = _check_integrator_support(
        sim, getattr(sim, "model", None), model_n_svar, n_nodes_hint,
        model_n_modes, resolved_schedule, rng_mode, _ir, reasons,
    )
    _check_coupling_support(sim, conn, model_info, model_cvars, model_n_modes, resolved_profile, _ir, reasons)
    mons_seq = _check_monitors_support(
        sim, surf, conn, getattr(sim, "model", None), model_info, model_cvars, n_nodes_hint,
        model_n_modes, dt_val, resolved_profile, rng_mode, _ir, reasons,
    )
    _check_shared_rng_streams(getattr(sim, "integrator", None), mons_seq, reasons)
    _check_stimulus_support(sim, surf, n_nodes_hint, resolved_profile, dt_val, _ir, reasons)
    return len(reasons) == 0, reasons


def _steps_until_next_monitor_emit(
    cm,
    cur_t_abs: int,
    steps_elapsed: int,
    window_accum_kinds,
) -> int:
    """Return exact steps until compiled monitor ``cm`` next emits (>= 1)."""
    istep = max(1, int(cm.istep))
    if cm.sample_mode == ir.SampleMode.WindowAverage and cm.kind in window_accum_kinds:
        return istep - (steps_elapsed % istep)
    return istep - (cur_t_abs % istep)


def _check_classic_stream_ownership(sim, run_epoch: int) -> None:
    if int(getattr(sim, "_cpp_run_epoch", 0)) != run_epoch:
        raise RuntimeError("Classic C++ simulator iterator was superseded by a newer run on the same Simulator instance.")


def _resync_live_state_after_yield(sim, runner, state_shape: tuple, prev_snap: np.ndarray, run_epoch: int) -> None:
    _check_classic_stream_ownership(sim, run_epoch)
    cur_st = sim.current_state
    if cur_st is None:
        raise TypeError("sim.current_state cannot be None during simulation")
    cur_arr = np.asarray(cur_st)
    if np.iscomplexobj(cur_arr) or not (np.issubdtype(cur_arr.dtype, np.floating) or np.issubdtype(cur_arr.dtype, np.integer)):
        raise TypeError(f"Unsupported sim.current_state dtype {cur_arr.dtype}")
    if np.array_equal(cur_arr, prev_snap, equal_nan=True):
        return
    if cur_arr.shape != state_shape:
        raise ValueError(f"Mutated sim.current_state shape {cur_arr.shape} != expected {state_shape}")
    runner.set_live_state(0, np.ascontiguousarray(cur_arr, dtype=np.float32))


def _next_classic_stream_take(runner, remaining: int, n_mons: int, compiled_mons, steps_elapsed: int, window_accum_kinds) -> int:
    if n_mons == 0:
        return remaining
    if hasattr(runner, "steps_to_next_emit"):
        next_emit = int(runner.steps_to_next_emit())
        return min(remaining, remaining if next_emit <= 0 else next_emit)
    cur_t = int(runner.t_abs)
    next_emit = min(_steps_until_next_monitor_emit(cm, cur_t, steps_elapsed, window_accum_kinds) for cm in compiled_mons)
    return min(remaining, next_emit)


def _group_drained_events(drained, n_mons: int, out_dtype) -> List[List[Optional[Tuple[float, np.ndarray]]]]:
    events: List[Tuple[float, int, np.ndarray]] = [
        (float(ts[k]), mi, np.asarray(arr[k], dtype=out_dtype))
        for mi, (ts, arr) in enumerate(drained)
        for k in range(len(ts))
    ]
    events.sort(key=lambda item: (item[0], item[1]))
    rows: List[List[Optional[Tuple[float, np.ndarray]]]] = []
    idx, n_events = 0, len(events)
    while idx < n_events:
        t_cur = events[idx][0]
        row: List[Optional[Tuple[float, np.ndarray]]] = [None] * n_mons
        while idx < n_events and abs(events[idx][0] - t_cur) <= 1e-12:
            ev_t, ev_mi, ev_arr = events[idx]
            if row[ev_mi] is not None:
                break
            row[ev_mi] = (ev_t, ev_arr)
            idx += 1
        rows.append(row)
    return rows


def _yield_rows_from_drained(drained, n_mons: int, out_dtype) -> List[List[Optional[Tuple[float, np.ndarray]]]]:
    if n_mons == 0:
        return []
    max_emit = max((len(ts) for ts, _ in drained), default=0)
    if max_emit == 1:
        return [[
            (float(ts[0]), np.asarray(arr[0], dtype=out_dtype)) if len(ts) > 0 else None
            for ts, arr in drained
        ]]
    if max_emit > 1:
        return _group_drained_events(drained, n_mons, out_dtype)
    return []


def _restore_classic_stream_on_exit(
    sim, runner, compiled_net, mon_specs, rng_mode: str, run_epoch: int,
    last_yield_snap: Optional[np.ndarray], last_synced_t_abs: int,
) -> None:
    if not _should_sync_classic_runner(sim, runner, run_epoch):
        return
    preserved = None
    if last_yield_snap is not None and sim.current_state is not None and not np.array_equal(sim.current_state, last_yield_snap, equal_nan=True):
        preserved = np.asarray(sim.current_state).copy()
    _sync_classic_simulator_from_runner(
        sim, runner, compiled_net, mon_specs, rng_mode, steps_since_sync=(int(runner.t_abs) - last_synced_t_abs)
    )
    if preserved is not None:
        if sim.current_state is not None and sim.current_state.shape == preserved.shape:
            sim.current_state[...] = preserved
        else:
            sim.current_state = preserved


def _init_classic_stream_session(sim, simulation_length, n_steps, prof_enum, sched_enum, rng_mode: str, _run_epoch: Optional[int]):
    n_steps_check = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    prev_epoch = int(getattr(sim, "_cpp_run_epoch", 0))
    run_epoch = int(_run_epoch) if _run_epoch is not None else _bump_classic_run_epoch(sim)
    if n_steps_check == 0:
        if simulation_length is not None:
            sim.simulation_length = float(simulation_length)
        return None
    try:
        runner, compiled_net, mon_specs, n_steps_resolved = _prepare_classic_runner(
            sim, simulation_length=simulation_length, n_steps=n_steps,
            profile=prof_enum, coupling_schedule=sched_enum, rng_mode=rng_mode,
        )
    except Exception:
        if _run_epoch is None and int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch:
            sim._cpp_run_epoch = prev_epoch
        raise
    return runner, compiled_net, mon_specs, int(n_steps_resolved), run_epoch


def _classic_stream_generator(
    sim, simulation_length, n_steps, prof_enum, sched_enum, rng_mode: str, _run_epoch: Optional[int],
) -> Iterator[List[Optional[Tuple[float, np.ndarray]]]]:
    init_res = _init_classic_stream_session(sim, simulation_length, n_steps, prof_enum, sched_enum, rng_mode, _run_epoch)
    if init_res is None:
        return
    runner, compiled_net, mon_specs, remaining, run_epoch = init_res
    compiled_mons = list(runner.monitor_plan.monitors)
    n_mons = len(compiled_mons)
    window_accum_kinds = _window_accum_monitor_kinds()
    steps_elapsed = 0
    out_dtype = np.float64 if prof_enum == ir.ScientificProfile.ClassicCompat else np.float32
    csn = compiled_net.subnets[0]
    state_shape = (int(csn.n_svar), int(csn.n_nodes), int(csn.n_modes))
    last_yield_snap: Optional[np.ndarray] = None
    last_synced_t_abs: int = int(runner.t_abs)
    try:
        while remaining > 0:
            _check_classic_stream_ownership(sim, run_epoch)
            take = _next_classic_stream_take(runner, remaining, n_mons, compiled_mons, steps_elapsed, window_accum_kinds)
            before = int(runner.t_abs)
            runner.advance(take)
            done = int(runner.t_abs) - before
            steps_elapsed += done
            remaining -= done
            rows = _yield_rows_from_drained(runner.drain(), n_mons, out_dtype)
            for row_i, out_row in enumerate(rows):
                _check_classic_stream_ownership(sim, run_epoch)
                cur_t_now = int(runner.t_abs)
                delta = cur_t_now - last_synced_t_abs
                _sync_classic_simulator_from_runner(
                    sim, runner, compiled_net, mon_specs, rng_mode, steps_since_sync=(delta if delta > 0 else None),
                )
                last_synced_t_abs = cur_t_now
                prev_snap = np.asarray(sim.current_state).copy()
                last_yield_snap = prev_snap
                yield out_row
                if remaining > 0 and row_i == len(rows) - 1:
                    last_yield_snap = None
                    _resync_live_state_after_yield(sim, runner, state_shape, prev_snap, run_epoch)
            if done < take:
                break
    finally:
        _restore_classic_stream_on_exit(
            sim, runner, compiled_net, mon_specs, rng_mode, run_epoch, last_yield_snap, last_synced_t_abs
        )


def stream_classic_simulator(
    sim,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Union[str, ir.ScientificProfile] = "classic_compat",
    coupling_schedule: Union[str, ir.CouplingStageMode] = "once_per_step",
    rng_mode: str = "numpy",
    _run_epoch: Optional[int] = None,
) -> Iterator[List[Optional[Tuple[float, np.ndarray]]]]:
    """Stream classic ``Simulator.__call__`` monitor records from ``IrRunner``.

    Advances ``IrRunner`` to the exact next monitor emission step on each
    iteration and yields ``[None | (float(t), arr_3d), ...]`` of length
    ``len(sim.monitors)`` with ``arr_3d`` of shape ``(n_voi, n_space, n_modes)``.
    Breaking out of the loop or closing the generator always commits
    authoritative state back into ``sim`` at the exact ``runner.t_abs``.
    """
    prof_enum, _ = resolve_classic_profile(profile)
    sched_enum, _ = resolve_classic_coupling_schedule(coupling_schedule)
    if rng_mode not in ("numpy", "philox"):
        raise ValueError(f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'.")
    return _classic_stream_generator(sim, simulation_length, n_steps, prof_enum, sched_enum, rng_mode, _run_epoch)


def run_classic_simulator(
    sim,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Union[str, ir.ScientificProfile] = "classic_compat",
    coupling_schedule: Union[str, ir.CouplingStageMode] = "once_per_step",
    rng_mode: str = "numpy",
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Bulk fast-path execution for classic ``Simulator.run()`` via C++ IR."""
    prof_enum, _ = resolve_classic_profile(profile)
    sched_enum, _ = resolve_classic_coupling_schedule(coupling_schedule)
    if rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )
    out_dtype = (
        np.float64
        if prof_enum == ir.ScientificProfile.ClassicCompat
        else np.float32
    )

    n_steps_check = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    if n_steps_check == 0:
        if simulation_length is not None:
            sim.simulation_length = float(simulation_length)
        return [
            (np.array([], dtype=np.float64), np.array([], dtype=out_dtype))
            for _ in (sim.monitors or ())
        ]

    raw_outputs = run_classic_slice(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        profile=prof_enum,
        coupling_schedule=sched_enum,
        rng_mode=rng_mode,
    )
    formatted: List[Tuple[np.ndarray, np.ndarray]] = []
    for ts, xs in raw_outputs:
        if len(ts) == 0:
            formatted.append(
                (np.array([], dtype=np.float64), np.array([], dtype=out_dtype))
            )
        else:
            formatted.append(
                (np.asarray(ts, dtype=np.float64), np.asarray(xs, dtype=out_dtype))
            )
    return formatted


def _target_scales_raw(proj) -> Optional[np.ndarray]:
    ts = getattr(proj, "target_scales", None)
    if ts is None:
        return None
    arr = np.atleast_1d(np.asarray(ts, dtype=np.float32))
    return arr if arr.size else None


def _resolve_mosaic_profile(
    profile: Optional[Union[str, ir.ScientificProfile]],
) -> ir.ScientificProfile:
    """Resolve mosaic scientific profile (defaults to ``UnifiedV2`` when ``None``)."""
    if profile is None:
        return ir.ScientificProfile.UnifiedV2
    if isinstance(profile, ir.ScientificProfile):
        return profile
    if isinstance(profile, str):
        key = profile.strip()
        if key in ("unified_v2", "UnifiedV2"):
            return ir.ScientificProfile.UnifiedV2
        if key in ("mosaic_legacy", "MosaicLegacy"):
            return ir.ScientificProfile.MosaicLegacy
        if key in ("classic_compat", "ClassicCompat"):
            return ir.ScientificProfile.ClassicCompat
    raise ValueError(
        f"Unsupported mosaic scientific profile {profile!r}; "
        "expected 'unified_v2', 'mosaic_legacy', or 'classic_compat'."
    )


def _compute_init_voi_obs(
    x0: np.ndarray,
    voi_specs: Sequence[ir.VoiTerm],
    mode_reduction: ir.ModeReduction,
    voi_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Evaluate observed VOIs on an initial state ``(..., n_svar, n_nodes, n_modes)``."""
    arr = np.asarray(x0, dtype=np.float32)
    is_batched = arr.ndim == 4
    svar_axis = 1 if is_batched else 0
    obs_terms = []
    for term in voi_specs:
        if term.op == ir.VoiOp.Select:
            v = np.take(arr, int(term.a), axis=svar_axis)
        elif term.op == ir.VoiOp.Sum:
            v = np.take(arr, int(term.a), axis=svar_axis) + np.take(
                arr, int(term.b), axis=svar_axis
            )
        else:
            v = np.take(arr, int(term.a), axis=svar_axis) - np.take(
                arr, int(term.b), axis=svar_axis
            )
        obs_terms.append(v)
    if not obs_terms:
        n_nodes = arr.shape[2] if is_batched else arr.shape[1]
        n_modes = 1 if mode_reduction == ir.ModeReduction.Sum else arr.shape[-1]
        shape = ((arr.shape[0], 0, n_nodes, n_modes) if is_batched else (0, n_nodes, n_modes))
        return np.zeros(shape, dtype=np.float32)
    obs = np.stack(obs_terms, axis=svar_axis)
    if voi_indices:
        obs = np.take(obs, [int(i) for i in voi_indices], axis=svar_axis)
    if mode_reduction == ir.ModeReduction.Sum:
        obs = obs.sum(axis=-1, keepdims=True)
    return np.ascontiguousarray(obs, dtype=np.float32)


def _zoh_fill_point_with_init(
    expanded: np.ndarray, d_arr: np.ndarray, ticks: np.ndarray, K: int, base_k: int,
    nstep: int, n_emit: int, time_axis: int, init_obs: np.ndarray,
) -> None:
    n_pre = int(np.sum((ticks // K) == base_k))
    if n_pre > 0:
        init_b = np.asarray(init_obs, dtype=d_arr.dtype)
        if time_axis == 0:
            expanded[:n_pre] = init_b[np.newaxis, ...]
        else:
            if init_b.ndim == 3:
                init_b = np.broadcast_to(init_b[np.newaxis, ...], (d_arr.shape[0],) + init_b.shape)
            expanded[:, :n_pre] = init_b[:, np.newaxis, ...]
    if n_pre >= nstep:
        return
    if n_emit > 0:
        src_idx = np.minimum((ticks[n_pre:] // K) - base_k - 1, n_emit - 1)
        if time_axis == 0:
            expanded[n_pre:] = d_arr[src_idx]
        else:
            expanded[:, n_pre:] = d_arr[:, src_idx]
    elif time_axis == 0:
        expanded[n_pre:] = 0.0
    else:
        expanded[:, n_pre:] = 0.0


def _zoh_expand_point_raw(
    d_arr: np.ndarray, K: int, nstep: int, dt0_eff: float, time_axis: int,
    init_obs: Optional[np.ndarray], step_offset: int,
) -> Tuple[np.ndarray, np.ndarray]:
    so = int(step_offset)
    base_k = so // K
    n_emit = int(d_arr.shape[time_axis])
    out_shape = list(d_arr.shape)
    out_shape[time_axis] = int(nstep)
    expanded = np.empty(out_shape, dtype=d_arr.dtype)
    ticks = np.arange(so + 1, so + int(nstep) + 1, dtype=np.int64)
    if init_obs is not None:
        _zoh_fill_point_with_init(expanded, d_arr, ticks, K, base_k, nstep, n_emit, time_axis, init_obs)
    elif n_emit > 0:
        src_idx = np.clip((ticks // K) - base_k - 1, 0, n_emit - 1)
        if time_axis == 0:
            expanded[:] = d_arr[src_idx]
        else:
            expanded[:] = d_arr[:, src_idx]
    else:
        expanded.fill(0.0)
    return ticks.astype(np.float64) * dt0_eff, expanded


def _zoh_expand_trace(
    t_arr: np.ndarray,
    d_arr: np.ndarray,
    *,
    K: int,
    nstep: int,
    dt0: float,
    profile: ir.ScientificProfile,
    time_axis: int,
    init_obs: Optional[np.ndarray] = None,
    is_point_raw: bool = True,
    step_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-order-hold expand a slow-subnet trace (``K > 1``) onto the master grid."""
    if K <= 1 or nstep <= 0:
        return t_arr, d_arr
    n_emit = int(d_arr.shape[time_axis])
    so = int(step_offset)
    expected_emit = (so + int(nstep)) // K - (so // K)
    dt0_eff = float(np.float32(dt0)) if profile == ir.ScientificProfile.MosaicLegacy else float(dt0)
    if is_point_raw and n_emit == expected_emit:
        return _zoh_expand_point_raw(d_arr, K, nstep, dt0_eff, time_axis, init_obs, step_offset)

    if n_emit == 0:
        return t_arr, d_arr
    expanded = np.repeat(d_arr, K, axis=time_axis)
    if expanded.shape[time_axis] > nstep:
        sl = [slice(None)] * expanded.ndim
        sl[time_axis] = slice(0, nstep)
        expanded = expanded[tuple(sl)]
    n_out = int(expanded.shape[time_axis])
    if n_out == nstep:
        t_out = np.arange(so + 1, so + int(nstep) + 1, dtype=np.float64) * dt0_eff
    elif t_arr.size == n_emit:
        t_out = np.repeat(np.asarray(t_arr, dtype=np.float64), K)[:n_out]
    else:
        t_out = np.arange(so + 1, so + n_out + 1, dtype=np.float64) * dt0_eff
    return t_out, np.ascontiguousarray(expanded, dtype=d_arr.dtype)



def _lower_mosaic_subnet_derived_and_masks(sn_spec: ir.SubnetSpec, sn, model, model_info, n_nodes: int, n_modes: int, rng_mode: str) -> None:
    from tvb.simulator import integrators as tvb_integ
    expected_derived = _expected_derived_size(model_info, n_modes)
    if expected_derived > 0:
        packed_derived = np.ascontiguousarray(dfungen.pack_derived_data(model), dtype=np.float32).ravel()
        if packed_derived.size == 0 and hasattr(model, "configure"):
            model.configure()
            packed_derived = np.ascontiguousarray(dfungen.pack_derived_data(model), dtype=np.float32).ravel()
        if packed_derived.size != expected_derived:
            raise ValueError(f"{model_info.name}: packed derived_data size ({packed_derived.size}) != expected ({expected_derived}) for number_of_modes={n_modes}.")
        if not np.all(np.isfinite(packed_derived)):
            raise ValueError(f"{model_info.name}: packed derived_data contains non-finite values.")
        sn_spec.derived_data = packed_derived

    sv_mask = getattr(model, "state_variable_mask", None)
    if sv_mask is not None:
        mask_bool = np.asarray(sv_mask, dtype=bool).ravel()
        if mask_bool.size == int(model_info.n_svar) and not np.all(mask_bool):
            sn_spec.state_variable_mask = np.ascontiguousarray(mask_bool, dtype=np.uint8)
    if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
        sn_spec.noise = _lower_noise(sn.scheme.noise, int(model_info.n_svar), n_nodes, n_modes, rng_mode=rng_mode, state_variable_mask=sv_mask)
    sv_lo, sv_hi = _extract_sv_bounds(model, int(model_info.n_svar), integrator=sn.scheme)
    if sv_lo is not None:
        sn_spec.sv_lo, sn_spec.sv_hi = sv_lo, sv_hi
    clamp_idx, clamp_val = _extract_clamps(sn.scheme, n_nodes, n_modes, n_svar=int(model_info.n_svar))
    if clamp_idx:
        sn_spec.clamp_idx, sn_spec.clamp_val = clamp_idx, clamp_val


def _lower_mosaic_local_coupling(sn_spec: ir.SubnetSpec, sn, model_info) -> None:
    lc_obj = getattr(sn, "local_connectivity", None)
    if lc_obj is None or not _model_uses_local_coupling(model_info):
        return
    lc_mat = getattr(lc_obj, "effective_matrix", lc_obj)
    if lc_mat is None or isinstance(lc_mat, (int, float)):
        return
    lc_csr = lc_mat.tocsr().copy()
    lc_csr.sum_duplicates()
    lc_csr.sort_indices()
    lc_csr.eliminate_zeros()
    if lc_csr.nnz > 0:
        sn_spec.local_coupling = ir.LocalCouplingSpec(
            weights=np.ascontiguousarray(lc_csr.data, dtype=np.float32),
            indices=np.ascontiguousarray(lc_csr.indices, dtype=np.int32),
            indptr=np.ascontiguousarray(lc_csr.indptr, dtype=np.int32),
        )


def _lower_mosaic_subnet_surface_and_idx(sn_spec: ir.SubnetSpec, sn, model_info, n_nodes: int) -> None:
    node_idx = getattr(sn, "node_indices", None)
    if node_idx is not None:
        raw = np.asarray(node_idx)
        in_i32 = raw.size == 0 or (int(np.min(raw)) >= np.iinfo(np.int32).min and int(np.max(raw)) <= np.iinfo(np.int32).max)
        if raw.dtype.kind in "iu" and raw.size == n_nodes and in_i32:
            sn_spec.node_indices = np.ascontiguousarray(raw, dtype=np.int32).ravel()
    sn_rm = getattr(sn, "surface_region_mapping", None)
    sn_n_rois = int(getattr(sn, "n_rois", 0) or 0)
    sn_n_vertices = int(getattr(sn, "n_vertices", 0) or 0)
    if sn_rm is not None and sn_n_rois > 0:
        sn_spec.surface_map = ir.SurfaceRegionMapSpec(
            n_rois=sn_n_rois, n_vertices=sn_n_vertices if sn_n_vertices > 0 else n_nodes,
            region_mapping=np.ascontiguousarray(sn_rm, dtype=np.int32).ravel(),
        )
    _lower_mosaic_local_coupling(sn_spec, sn, model_info)


def _pad_or_slice_mosaic_stim_spatial(sp_arr: np.ndarray, pat, sn, n_nodes: int) -> np.ndarray:
    from tvb.datatypes import patterns as tvb_patterns
    if isinstance(pat, tvb_patterns.StimuliSurface) and sp_arr.shape[0] < n_nodes:
        sn_n_vertices = int(getattr(sn, "n_vertices", 0) or 0)
        pat_surf = getattr(pat, "surface", None)
        pat_nv = int(pat_surf.number_of_vertices) if pat_surf is not None else 0
        if (sn_n_vertices > 0 and sp_arr.shape[0] == sn_n_vertices) or (pat_nv > 0 and sp_arr.shape[0] == pat_nv):
            padded_sp = np.zeros((n_nodes, sp_arr.shape[1]), dtype=np.float64)
            padded_sp[: sp_arr.shape[0], :] = sp_arr
            return padded_sp
    if sp_arr.shape[0] == n_nodes:
        return sp_arr
    node_idx = getattr(sn, "node_indices", None)
    node_idx_arr = np.asarray(node_idx, dtype=np.int32).ravel() if node_idx is not None else None
    can_slice = (
        node_idx_arr is not None and sp_arr.shape[0] > n_nodes and node_idx_arr.size == n_nodes
        and int(np.min(node_idx_arr)) >= 0 and int(np.max(node_idx_arr)) < sp_arr.shape[0]
    )
    if can_slice:
        return sp_arr[node_idx_arr]
    raise ValueError(
        f"Stimulus spatial size {sp_arr.shape[0]} != n_nodes ({n_nodes}) "
        f"for subnetwork {sn.name!r}; set matching node_indices to slice a full-connectome stimulus."
    )


def _lower_mosaic_stim_spatial(st, pat, sn, n_nodes: int) -> np.ndarray:
    from tvb.datatypes import patterns as tvb_patterns
    sn_rm = getattr(sn, "surface_region_mapping", None)
    if getattr(pat, "_spatial_pattern", None) is None and hasattr(pat, "configure_space"):
        if sn_rm is not None and isinstance(pat, (tvb_patterns.StimuliRegion, tvb_patterns.StimuliSurface)):
            pat.configure_space(region_mapping=sn_rm)
        else:
            pat.configure_space()
    sp_arr = np.asarray(pat.spatial_pattern, dtype=np.float64)
    if sp_arr.ndim == 1:
        sp_arr = sp_arr[:, np.newaxis]
    sp_arr = _pad_or_slice_mosaic_stim_spatial(sp_arr, pat, sn, n_nodes)
    if getattr(st, "weights", None) is not None:
        sp_arr = st.weights @ sp_arr
    spatial = np.ascontiguousarray(sp_arr * float(getattr(st, "projection_scale", 1.0)), dtype=np.float32).ravel()
    if spatial.size != n_nodes:
        raise ValueError(f"Stimulus spatial size {spatial.size} != n_nodes ({n_nodes}) for subnetwork {sn.name!r}.")
    return spatial


def _lower_mosaic_single_stim(st, sn, model_info, n_nodes: int, dt0: float, nstep: Optional[int]) -> ir.StimSpec:
    pat = getattr(st, "stimulus", None)
    if pat is None or getattr(pat, "temporal", None) is None:
        raise NotImplementedError(f"Unsupported mosaic stimulus {st!r} for subnetwork {sn.name!r}.")
    spatial = _lower_mosaic_stim_spatial(st, pat, sn, n_nodes)
    target_slots = np.asarray(st.target_cvar)
    if target_slots.ndim != 1 or target_slots.size == 0:
        raise ValueError(f"Stimulus for subnetwork {sn.name!r} must have a non-empty 1D target_cvar array; got shape {target_slots.shape}.")
    if target_slots.dtype.kind not in "iu":
        raise ValueError(f"Stimulus for subnetwork {sn.name!r} has non-integer target_cvar {target_slots.tolist()}.")
    target_indices = [int(i) for i in target_slots]
    if any(i < 0 or i >= int(model_info.n_cvar) for i in target_indices):
        raise ValueError(f"Stimulus for subnetwork {sn.name!r} has target slots {target_indices} outside [0, {int(model_info.n_cvar) - 1}].")
    temporal_eq_obj = getattr(pat, "temporal", None)
    if _is_stock_analytic_temporal_equation(temporal_eq_obj):
        return ir.StimSpec(
            target=ir.StimTarget.CouplingSlot, target_indices=target_indices,
            spatial_weights=spatial, discrete_temporal=np.zeros(0, dtype=np.float32),
            continuous_time=False, use_analytic_temporal=True,
            temporal_eq=_lower_equation(temporal_eq_obj), stim_dt=dt0, stim_t0=0.0,
        )
    if nstep is not None:
        total_steps = int(nstep)
    elif getattr(st, "time", None) is not None and len(st.time) > 0:
        total_steps = max(0, len(st.time) - 1)
    else:
        raise ValueError("nstep must be provided to lower mosaic stimuli without preconfigured time.")
    t_grid = np.arange(0, total_steps + 1, dtype=np.float64) * dt0
    temporal = np.ascontiguousarray(pat.temporal.evaluate(t_grid), dtype=np.float32).ravel()
    return ir.StimSpec(ir.StimTarget.CouplingSlot, target_indices, spatial, temporal, False)


def _lower_mosaic_subnet(sn, dt0: float, nstep: Optional[int], rng_mode: str) -> ir.SubnetSpec:
    model = sn.model
    model_info = _lookup_model_info(model, allow_custom=True)
    n_nodes, n_modes = int(sn.nnodes), int(getattr(model, "number_of_modes", 1))
    sn_spec = ir.SubnetSpec()
    sn_spec.name, sn_spec.model_name, sn_spec.model_id = str(sn.name), model_info.name, int(model_info.id)
    if getattr(model_info, "custom_kernel", None) is not None:
        sn_spec.custom_kernel = model_info.custom_kernel
    if getattr(model_info, "neural_ode_spec", None) is not None:
        sn_spec.neural_ode = model_info.neural_ode_spec
    sn_spec.n_nodes, sn_spec.n_modes, sn_spec.dt = n_nodes, n_modes, float(sn.scheme.dt)
    sn_spec.integrator = _lower_integrator(sn.scheme)
    sn_spec.params = _pack_model_params(model, n_nodes, model_info).ravel()
    _lower_mosaic_subnet_derived_and_masks(sn_spec, sn, model, model_info, n_nodes, n_modes, rng_mode)
    sn_spec.voi_specs = _extract_voi_specs(model)
    _lower_mosaic_subnet_surface_and_idx(sn_spec, sn, model_info, n_nodes)
    stims_in = list(getattr(sn, "stimuli", None) or ())
    if stims_in:
        sn_spec.stimuli = [_lower_mosaic_single_stim(st, sn, model_info, n_nodes, dt0, nstep) for st in stims_in]
    return sn_spec


def _mosaic_proj_idelays(p, weights_csr, nz_mask: np.ndarray) -> np.ndarray:
    idelays_raw = np.atleast_1d(p.idelays).astype(np.int32)
    if weights_csr.nnz == 0:
        return np.zeros(0, dtype=np.int32)
    if idelays_raw.size == nz_mask.size:
        return np.ascontiguousarray(idelays_raw[nz_mask], dtype=np.int32)
    if idelays_raw.size == weights_csr.nnz:
        return np.ascontiguousarray(idelays_raw, dtype=np.int32)
    if idelays_raw.size == 1:
        return np.full(weights_csr.nnz, int(idelays_raw[0]), dtype=np.int32)
    raise ValueError(f"Projection idelays size {idelays_raw.size} does not match nnz {weights_csr.nnz}.")


def _channel_target_scale(tsc: Optional[np.ndarray], ch_i: int) -> float:
    if tsc is None or tsc.size == 0:
        return 1.0
    if ch_i < tsc.size:
        return float(tsc[ch_i])
    return float(tsc[0]) if tsc.size == 1 else 1.0


def _mosaic_proj_channels(p, src_cvars_list, tgt_cvars_list, tgt_model, coupling_kind) -> List[ir.ChannelSpec]:
    is_collapsing = coupling_kind in (
        ir.CouplingKind.SigmoidalJansenRit, ir.CouplingKind.PreSigmoidalMosaicDynamic, ir.CouplingKind.PreSigmoidalClassicDynamic,
    )
    tgt_model_cvar = np.asarray(tgt_model.cvar, dtype=np.int32).ravel()
    tsc = _target_scales_raw(p)
    if len(tgt_cvars_list) == 1:
        tgt = tgt_cvars_list[0]
        tgt_sv = int(tgt_model_cvar[tgt]) if tgt < tgt_model_cvar.size else 0
        ts = _channel_target_scale(tsc, 0)
        if is_collapsing or len(src_cvars_list) == 1:
            return [ir.ChannelSpec(list(src_cvars_list), tgt, ts, tgt_sv)]
        return [ir.ChannelSpec([sc], tgt, ts, tgt_sv) for sc in src_cvars_list]
    channels: List[ir.ChannelSpec] = []
    for ch_i, tgt in enumerate(tgt_cvars_list):
        srcs = list(src_cvars_list) if (is_collapsing or len(src_cvars_list) == 1) else [src_cvars_list[ch_i]]
        tgt_sv = int(tgt_model_cvar[tgt]) if tgt < tgt_model_cvar.size else 0
        channels.append(ir.ChannelSpec(srcs, tgt, _channel_target_scale(tsc, ch_i), tgt_sv))
    return channels


def _mosaic_proj_lengths(p, weights_csr, nz_mask: np.ndarray) -> Optional[np.ndarray]:
    p_lengths = getattr(p, "lengths", None)
    if p_lengths is None or weights_csr.nnz == 0:
        return None
    lengths_vec = None
    if (
        getattr(p_lengths, "nnz", 0) == weights_csr.nnz
        and np.array_equal(p_lengths.indptr, weights_csr.indptr)
        and np.array_equal(p_lengths.indices, weights_csr.indices)
    ):
        lengths_vec = np.ascontiguousarray(p_lengths.data, dtype=np.float32)
    elif getattr(p_lengths, "nnz", 0) == nz_mask.size and nz_mask.size > 0:
        lengths_vec = np.ascontiguousarray(p_lengths.data[nz_mask], dtype=np.float32)
    elif getattr(p_lengths, "nnz", 0) > 0:
        w_coo = weights_csr.tocoo()
        lengths_vec = np.ascontiguousarray(np.asarray(p_lengths[w_coo.row, w_coo.col], dtype=np.float32).ravel(), dtype=np.float32)
    if lengths_vec is not None and lengths_vec.size > 0 and np.any(lengths_vec != 0) and np.all(np.isfinite(lengths_vec)) and np.all(lengths_vec >= 0.0):
        return lengths_vec
    return None


def _set_mosaic_proj_spaces(pspec: ir.ProjectionSpec, is_inter: bool, src_sn, tgt_sn, weights_shape: tuple) -> None:
    src_rm, src_n_rois = getattr(src_sn, "surface_region_mapping", None), int(getattr(src_sn, "n_rois", 0) or 0)
    tgt_rm, tgt_n_rois = getattr(tgt_sn, "surface_region_mapping", None), int(getattr(tgt_sn, "n_rois", 0) or 0)
    if not is_inter:
        if src_rm is not None and src_n_rois > 0 and weights_shape == (src_n_rois, src_n_rois):
            pspec.src_history_space = ir.SpaceKind.RoiPooled
            pspec.tgt_state_space = ir.SpaceKind.RoiPooled
            pspec.csr_row_space = ir.SpaceKind.RoiPooled
            pspec.csr_col_space = ir.SpaceKind.RoiPooled
            pspec.broadcast_space = ir.SpaceKind.Node
        return
    if src_rm is not None and src_n_rois > 0 and weights_shape[1] == src_n_rois and src_n_rois != int(src_sn.nnodes):
        pspec.src_history_space = ir.SpaceKind.RoiPooled
        pspec.csr_col_space = ir.SpaceKind.RoiPooled
    if tgt_rm is not None and tgt_n_rois > 0 and weights_shape[0] == tgt_n_rois and tgt_n_rois != int(tgt_sn.nnodes):
        pspec.tgt_state_space = ir.SpaceKind.RoiPooled
        pspec.csr_row_space = ir.SpaceKind.RoiPooled
        pspec.broadcast_space = ir.SpaceKind.Node


def _needs_cvar_resolve(raw_cvar) -> bool:
    if isinstance(raw_cvar, str):
        return True
    return isinstance(raw_cvar, (list, tuple, np.ndarray)) and any(isinstance(v, (str, np.str_)) for v in np.atleast_1d(raw_cvar))


def _lower_mosaic_projection(entry, subnet_index, subnets_in, src_models, tgt_models) -> ir.ProjectionSpec:
    from tvb.simulator.mosaic.cvar_utils import resolve_source_cvar, resolve_target_cvar
    p, src_name, tgt_name, is_inter = entry["proj"], entry["src_name"], entry["tgt_name"], entry["is_inter"]
    weights_csr = p.weights.tocsr().copy().astype(np.float32)
    nz_mask = weights_csr.data.astype(bool)
    weights_csr.eliminate_zeros()
    idelays = _mosaic_proj_idelays(p, weights_csr, nz_mask)

    raw_src_cvar = resolve_source_cvar(src_models[src_name], p.source_cvar) if _needs_cvar_resolve(p.source_cvar) else p.source_cvar
    raw_tgt_cvar = resolve_target_cvar(tgt_models[tgt_name], p.target_cvar) if _needs_cvar_resolve(p.target_cvar) else p.target_cvar
    src_cvars_list = [int(v) for v in np.atleast_1d(raw_src_cvar)]
    tgt_cvars_list = [int(v) for v in np.atleast_1d(raw_tgt_cvar)]
    coupling_kind, coupling_params = _pack_mosaic_coupling(p.cfun, n_src_cvars=len(src_cvars_list))

    pspec = ir.ProjectionSpec()
    pspec.name = str(entry["canonical"])
    pspec.src_subnet, pspec.tgt_subnet = subnet_index[src_name], subnet_index[tgt_name]
    pspec.weights = np.ascontiguousarray(weights_csr.data, dtype=np.float32)
    pspec.indices = np.ascontiguousarray(weights_csr.indices, dtype=np.int32)
    pspec.indptr = np.ascontiguousarray(weights_csr.indptr, dtype=np.int32)
    pspec.idelays = idelays
    lengths_vec = _mosaic_proj_lengths(p, weights_csr, nz_mask)
    if lengths_vec is not None:
        pspec.lengths = lengths_vec
    p_cv = getattr(p, "cv", None)
    if p_cv is not None:
        cv_f = float(np.asarray(p_cv).ravel()[0])
        if np.isfinite(cv_f) and 0.0 < cv_f <= _F32_MAX:
            pspec.cv = float(np.float32(cv_f))
    pspec.channels = _mosaic_proj_channels(p, src_cvars_list, tgt_cvars_list, tgt_models[tgt_name], coupling_kind)
    pspec.coupling_kind, pspec.coupling_params = coupling_kind, coupling_params
    pspec.scale = float(p.scale)
    if is_inter:
        mm = getattr(p, "mode_map", None)
        if mm is not None:
            pspec.mode_map = np.ascontiguousarray(mm, dtype=np.float32).ravel()
        else:
            nms = int(getattr(src_models[src_name], "number_of_modes", 1))
            nmt = int(getattr(tgt_models[tgt_name], "number_of_modes", 1))
            pspec.mode_map = np.ones(nms * nmt, dtype=np.float32)
    _set_mosaic_proj_spaces(pspec, is_inter, subnets_in[pspec.src_subnet], subnets_in[pspec.tgt_subnet], weights_csr.shape)
    return pspec


def _mosaic_mode_reduction_for(mon_obj, profile: ir.ScientificProfile) -> ir.ModeReduction:
    from tvb.simulator import monitors as tvb_mon
    if profile == ir.ScientificProfile.ClassicCompat or isinstance(mon_obj, (tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage)):
        return ir.ModeReduction.Preserve
    return ir.ModeReduction.Sum


def _default_mosaic_raw_monitors(n_subnets: int, profile: ir.ScientificProfile) -> List[ir.MonitorSpec]:
    mode_red = ir.ModeReduction.Preserve if profile == ir.ScientificProfile.ClassicCompat else ir.ModeReduction.Sum
    is_mosaic_legacy = profile == ir.ScientificProfile.MosaicLegacy
    mon_specs: List[ir.MonitorSpec] = []
    for si in range(n_subnets):
        ms = ir.MonitorSpec()
        ms.kind, ms.scope, ms.subnet_idx = ir.MonitorKind.Raw, ir.MonitorScope.Local, si
        ms.sample_mode, ms.mode_reduction, ms.mosaic_legacy_timestamps = ir.SampleMode.Point, mode_red, is_mosaic_legacy
        mon_specs.append(ms)
    return mon_specs


def _lower_mosaic_subnet_monitors_map(
    subnet_monitors, subnet_index, subnets_in, profile: ir.ScientificProfile, rng_mode: str,
) -> List[ir.MonitorSpec]:
    out: List[ir.MonitorSpec] = []
    for sname, mon_list in (subnet_monitors or {}).items():
        if sname not in subnet_index:
            raise ValueError(f"Unknown subnetwork {sname!r} in subnet_monitors; expected one of {list(subnet_index.keys())}.")
        si = subnet_index[sname]
        sn_obj = subnets_in[si]
        for mon in (mon_list or ()):
            out.append(_lower_monitor(
                mon, profile=profile, scope=ir.MonitorScope.Local, subnet_idx=si,
                mode_reduction=_mosaic_mode_reduction_for(mon, profile), dt_fallback=float(sn_obj.scheme.dt), rng_mode=rng_mode, subnet_hint=sn_obj,
            ))
    return out


def _lower_mosaic_monitors(
    network_set, subnets_in, subnet_specs, subnet_index, monitors, subnet_monitors,
    profile: ir.ScientificProfile, dt0: float, rng_mode: str, split_per_subnet: bool,
) -> List[ir.MonitorSpec]:
    from tvb.simulator import monitors as tvb_mon
    if monitors is None and subnet_monitors is None:
        return _default_mosaic_raw_monitors(len(subnet_specs), profile)
    total_global_nodes = (
        max(int(ix) for sn in subnets_in for ix in sn.node_indices) + 1
        if network_set._is_merged_mode()
        else sum(int(sn.nnodes) for sn in subnets_in)
    )
    default_sn = subnets_in[0] if len(subnets_in) == 1 else None
    per_sn_types = (tvb_mon.Raw, tvb_mon.SubSample, tvb_mon.TemporalAverage, tvb_mon.Bold, tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage)
    mon_specs: List[ir.MonitorSpec] = []
    for mon in (monitors or ()):
        mon_mode_red = _mosaic_mode_reduction_for(mon, profile)
        should_split = split_per_subnet and len(subnets_in) > 1 and not isinstance(mon, ir.MonitorSpec) and isinstance(mon, per_sn_types) and not isinstance(mon, tvb_mon.BoldRegionROI)
        if should_split:
            mon_specs.extend(
                _lower_monitor(
                    mon, profile=profile, scope=ir.MonitorScope.Local, subnet_idx=si,
                    mode_reduction=mon_mode_red, dt_fallback=float(sn_obj.scheme.dt), rng_mode=rng_mode, subnet_hint=sn_obj,
                )
                for si, sn_obj in enumerate(subnets_in)
            )
        else:
            mon_specs.append(_lower_monitor(
                mon, profile=profile, scope=ir.MonitorScope.Global, subnet_idx=0,
                mode_reduction=mon_mode_red, dt_fallback=dt0, rng_mode=rng_mode, subnet_hint=default_sn, total_global_nodes=total_global_nodes,
            ))
    mon_specs.extend(_lower_mosaic_subnet_monitors_map(subnet_monitors, subnet_index, subnets_in, profile, rng_mode))
    return mon_specs


def lower_mosaic_network(
    network_set,
    monitors: Optional[Sequence] = None,
    profile: Optional[Union[str, ir.ScientificProfile]] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    *,
    nstep: Optional[int] = None,
    rng_mode: str = "numpy",
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    split_per_subnet: bool = False,
) -> Tuple[ir.NetworkSpec, List[ir.MonitorSpec]]:
    """Lower a mosaic :class:`tvb.simulator.mosaic.network.NetworkSet` to Layer 1 IR specs.

    Returns ``(network_spec, monitor_specs)``.
    """
    from tvb.simulator.backend.mosaic_common import _build_projection_registry

    coupling_schedule = coupling_schedule or ir.CouplingStageMode.OncePerStep
    profile = _resolve_mosaic_profile(profile)
    subnets_in = list(network_set.subnets)
    if not subnets_in:
        raise ValueError("NetworkSet must contain at least one subnetwork.")
    subnet_index = {sn.name: i for i, sn in enumerate(subnets_in)}
    dt0 = min(float(sn.scheme.dt) for sn in subnets_in)

    subnet_specs = [_lower_mosaic_subnet(sn, dt0, nstep, rng_mode) for sn in subnets_in]
    models_by_name = {sn.name: sn.model for sn in subnets_in}
    proj_specs = [
        _lower_mosaic_projection(entry, subnet_index, subnets_in, models_by_name, models_by_name)
        for entry in _build_projection_registry(network_set)
    ]

    net_spec = ir.NetworkSpec()
    net_spec.subnets, net_spec.projections = subnet_specs, proj_specs
    net_spec.coupling_schedule, net_spec.profile = coupling_schedule, profile
    mon_specs = _lower_mosaic_monitors(
        network_set, subnets_in, subnet_specs, subnet_index, monitors, subnet_monitors, profile, dt0, rng_mode, split_per_subnet
    )
    return net_spec, mon_specs


_ZOH_POINT_RAW_KINDS = ("Raw", "AfferentCoupling")
_ZOH_PERIODIC_KINDS = ("TemporalAverage", "SubSample", "AfferentCouplingTemporalAverage")


def _mosaic_mspec_cat(ms) -> str:
    if ms.kind in (ir.MonitorKind.AfferentCoupling, ir.MonitorKind.AfferentCouplingTemporalAverage):
        return "ctavg"
    if ms.kind in (ir.MonitorKind.Raw, ir.MonitorKind.SubSample):
        return "raw"
    return "tavg"


def _mosaic_mspec_emit_ticks(ms, net_spec, dt0: float, point_raw_kinds: set) -> Tuple[int, int]:
    si_m = int(ms.subnet_idx)
    use_mc_m = bool(getattr(ms, "use_master_clock", False))
    sn_dt_m = dt0 if use_mc_m else float(net_spec.subnets[si_m].dt)
    k_m = 1 if use_mc_m else max(1, int(round(sn_dt_m / dt0)))
    if ms.kind in point_raw_kinds:
        return k_m, 1
    p_m = float(getattr(ms, "period", 0.0) or 0.0)
    istep_m = max(1, int(round(p_m / sn_dt_m))) if (p_m > 0.0 and sn_dt_m > 0.0) else 1
    return k_m, istep_m


def _zoh_expand_mosaic_outputs(
    outputs, mon_specs, net_spec, x0_list, network_set, nstep_int: int, prof_enum: ir.ScientificProfile
) -> List[Tuple[np.ndarray, np.ndarray]]:
    dt0 = min(float(sn.scheme.dt) for sn in network_set.subnets)
    point_raw_kinds = {getattr(ir.MonitorKind, name) for name in _ZOH_POINT_RAW_KINDS}
    zoh_kinds = point_raw_kinds | {getattr(ir.MonitorKind, name) for name in _ZOH_PERIODIC_KINDS}
    state_raw_kinds = {ir.MonitorKind.Raw, ir.MonitorKind.SubSample, ir.MonitorKind.TemporalAverage}
    master_rate_cats = {
        _mosaic_mspec_cat(ms)
        for ms in mon_specs
        if ms.scope == ir.MonitorScope.Local and ms.kind in zoh_kinds
        and _mosaic_mspec_emit_ticks(ms, net_spec, dt0, point_raw_kinds) == (1, 1)
    }
    expanded_outs: List[Tuple[np.ndarray, np.ndarray]] = []
    for mspec, (t_arr, d_arr) in zip(mon_specs, outputs):
        t_np, d_np = np.asarray(t_arr, dtype=np.float64), np.asarray(d_arr, dtype=np.float32)
        if mspec.scope == ir.MonitorScope.Local and mspec.kind in zoh_kinds:
            si = int(mspec.subnet_idx)
            K_j, istep_local = _mosaic_mspec_emit_ticks(mspec, net_spec, dt0, point_raw_kinds)
            if K_j > 1 and istep_local == 1 and (mspec.kind in point_raw_kinds or _mosaic_mspec_cat(mspec) in master_rate_cats):
                init_obs = (
                    _compute_init_voi_obs(x0_list[si], net_spec.subnets[si].voi_specs, mspec.mode_reduction, mspec.voi_indices)
                    if mspec.kind in state_raw_kinds
                    else None
                )
                t_np, d_np = _zoh_expand_trace(
                    t_np, d_np, K=K_j, nstep=nstep_int, dt0=dt0, profile=prof_enum,
                    time_axis=0, init_obs=init_obs, is_point_raw=True,
                )
        expanded_outs.append((t_np, d_np))
    return expanded_outs


def run_mosaic_slice(
    network_set,
    nstep: int,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    monitors: Optional[Sequence] = None,
    profile: Optional[Union[str, ir.ScientificProfile]] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    *,
    rng_mode: str = "numpy",
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    master_grid_zoh: bool = False,
    split_per_subnet: bool = False,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Lower a mosaic ``NetworkSet`` to Layer 1-3 IR and execute for *nstep* master ticks."""
    from tvb.simulator import integrators as tvb_integ

    coupling_schedule = coupling_schedule or ir.CouplingStageMode.OncePerStep
    prof_enum = _resolve_mosaic_profile(profile)
    nstep_int = int(nstep)
    net_spec, mon_specs = lower_mosaic_network(
        network_set, monitors=monitors, profile=prof_enum, coupling_schedule=coupling_schedule,
        nstep=nstep_int, rng_mode=rng_mode, subnet_monitors=subnet_monitors, split_per_subnet=split_per_subnet,
    )
    compiled_net = ir.compile_network(net_spec)
    runner = ir.IrRunner(compiled_net, ir.plan_monitors(compiled_net, mon_specs))

    x0_list: List[np.ndarray] = []
    for si, sn_spec in enumerate(net_spec.subnets):
        shape = (int(compiled_net.subnets[si].n_svar), int(sn_spec.n_nodes), int(sn_spec.n_modes))
        has_init = initial_states is not None and si < len(initial_states) and initial_states[si] is not None
        x0 = np.ascontiguousarray(initial_states[si], dtype=np.float32).reshape(shape) if has_init else np.zeros(shape, dtype=np.float32)
        x0_list.append(x0)
        runner.set_initial_state(si, x0)

    try:
        outputs = runner.run(nstep_int)
    finally:
        if not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error()):
            for si, sn in enumerate(network_set.subnets):
                if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                    _sync_noise_from_runner(
                        getattr(sn.scheme, "noise", None), runner, si, compiled_net.subnets[si],
                        sn.model, sync_mt=(rng_mode == "numpy"),
                    )

    if master_grid_zoh and nstep_int > 0:
        return _zoh_expand_mosaic_outputs(outputs, mon_specs, net_spec, x0_list, network_set, nstep_int, prof_enum)
    return outputs


def _build_local_coupling_f32(model, model_info, sv_f64: np.ndarray, local_coupling, n_node: int):
    n_lc = int(getattr(model_info, "n_lc_channels", 0) or 0)
    is_zero = isinstance(local_coupling, (int, float, np.floating, np.integer)) and not bool(local_coupling)
    if n_lc <= 0 or is_zero or n_node <= 0:
        return None
    mname = str(model_info.name)
    if mname == "ZetterbergJansen":
        chans = [local_coupling * sv_f64[10]]
    elif mname == "JansenRit":
        chans = [local_coupling * (sv_f64[1] - sv_f64[2])]
    elif mname in ("WilsonCowan", "ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder"):
        chans = [local_coupling * sv_f64[0], local_coupling * sv_f64[1]]
    elif mname == "EpileptorRestingState":
        chans = [local_coupling * sv_f64[0], local_coupling * sv_f64[6]]
    elif mname == "LarterBreakspear":
        chans = [local_coupling * (0.5 * model.QV_max * (1.0 + np.tanh((sv_f64[0] - model.VT) / model.d_V)))]
    else:
        chans = [local_coupling * sv_f64[0]]
    return np.ascontiguousarray(np.stack(chans, axis=0), dtype=np.float32)


def eval_model_dfun(model, state_variables, coupling, local_coupling=0.0):
    """Evaluate a compiled C++ built-in ``dfun`` kernel on a single state array.

    Translates the classic ``model.dfun(state_variables, coupling, local_coupling)``
    signature onto :func:`_cpp.ir.eval_model_dfun` for registered stock models.
    Returns derivatives in ``float64`` with shape ``(n_svar, n_node, n_modes)``.
    """
    model_info = _lookup_model_info(model, allow_custom=False)
    sv_f64 = np.asarray(state_variables, dtype=np.float64)
    if sv_f64.ndim != 3:
        raise ValueError(f"state_variables must be 3D (n_svar, n_node, n_modes), got {sv_f64.shape}")
    n_svar, n_node, n_modes = sv_f64.shape
    if n_svar != int(model_info.n_svar):
        raise ValueError(f"{model_info.name}: expected {int(model_info.n_svar)} state variables, got {n_svar}")

    c_f64 = np.asarray(coupling, dtype=np.float64)
    expected_cvar = int(model_info.n_cvar)
    if c_f64.ndim != 3 or c_f64.shape[1] != n_node or c_f64.shape[2] != n_modes:
        raise ValueError(f"{model_info.name}: coupling must have shape ({expected_cvar}, {n_node}, {n_modes}), got {c_f64.shape}")
    if model_info.name == "Hopfield" and c_f64.shape[0] == 1 and expected_cvar == 2:
        c_f32 = np.zeros((2, n_node, n_modes), dtype=np.float32)
        c_f32[0] = c_f64[0].astype(np.float32, copy=False)
    else:
        if c_f64.shape[0] != expected_cvar:
            raise ValueError(f"{model_info.name}: expected {expected_cvar} coupling vars, got {c_f64.shape[0]}")
        c_f32 = np.ascontiguousarray(c_f64, dtype=np.float32)

    x_f32 = np.ascontiguousarray(sv_f64, dtype=np.float32)
    params_f32 = np.ascontiguousarray(_pack_model_params(model, n_node, model_info), dtype=np.float32)
    expected_derived = _expected_derived_size(model_info, n_modes)
    derived_f32 = np.ascontiguousarray(dfungen.pack_derived_data(model), dtype=np.float32) if expected_derived > 0 else None
    lc_f32 = _build_local_coupling_f32(model, model_info, sv_f64, local_coupling, n_node)

    if getattr(model_info, "neural_ode_spec", None) is not None:
        out_f32 = ir.eval_neural_ode_dfun(
            model_info.neural_ode_spec, x_f32,
            c=c_f32 if expected_cvar > 0 else None,
            params=params_f32 if int(model_info.n_parm) > 0 else None,
            lc=lc_f32,
        )
        return np.asarray(out_f32, dtype=np.float64)

    out_f32 = ir.eval_model_dfun(int(model_info.id), x_f32, c_f32, params_f32, derived=derived_f32, lc=lc_f32)
    return np.asarray(out_f32, dtype=np.float64)
