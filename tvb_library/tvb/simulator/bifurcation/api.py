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
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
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

"""First-class headless single-node bifurcation and continuation API for TVB models."""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from tvb.simulator.bifurcation._ext import HAS_CPP, bif_ext
from tvb.simulator.bifurcation.types import (
    BifurcationBranch,
    Equilibrium,
    SpecialPoint,
)

# Discrete / boolean model parameters that cannot be continued smoothly
# (mirrors is_discrete_param_by_name in tvb_model_node_ad.hpp).
_DISCRETE_MODEL_PARAMS: dict[str, frozenset[str]] = {
    "Hopfield": frozenset({"dynamic"}),
    "WilsonCowan": frozenset({"shift_sigmoid"}),
    "Epileptor": frozenset({"modification", "N"}),
    "Epileptor2D": frozenset({"modification", "N"}),
    "EpileptorCodim3": frozenset({"modification", "N"}),
    "EpileptorCodim3SlowMod": frozenset({"modification", "N"}),
    "EpileptorRestingState": frozenset({"modification", "N"}),
    "CerebellarMF": frozenset({"use_legacy_goc_e_e", "add_noise_mli_pc"}),
}

# Great-arc source parameter names appended after n_parm for EpileptorCodim3*.
_CODIM3_ARC_PARAMS: dict[str, tuple[str, ...]] = {
    "EpileptorCodim3": (
        "mu1_start",
        "mu2_start",
        "nu_start",
        "mu1_stop",
        "mu2_stop",
        "nu_stop",
    ),
    "EpileptorCodim3SlowMod": (
        "mu1_Ain",
        "mu2_Ain",
        "nu_Ain",
        "mu1_Aend",
        "mu2_Aend",
        "nu_Aend",
        "mu1_Bin",
        "mu2_Bin",
        "nu_Bin",
        "mu1_Bend",
        "mu2_Bend",
        "nu_Bend",
    ),
}

_EXCLUDED_MODEL_ATTRS = frozenset(
    {
        "state_variable_range",
        "state_variable_boundaries",
        "variables_of_interest",
        "noise",
        "psi_table",
        "nerf_table",
        "gid",
        "state_variable_dfuns",
        "parameter_names",
        "coupling_terms",
        "dfun_constants",
        "dfun_helpers",
        "dfun_intermediates",
        "param_names",
        "param_values",
        "hidden_dims",
        "activation",
        "leaky_slope",
        "n_lc_channels",
        "number_of_modes",
        "weights",
        "in_mean",
        "in_inv_std",
        "out_scale",
        "out_bias",
        "cvar",
        "stvar",
        "state_variables",
        "non_integrated_variables",
        "state_variable_mask",
    }
)

_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
    59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131,
)

_AUTO_NPARX = 150
_AUTO_INF = 1e30
_CODIM2_POINT_KINDS = frozenset({"CP", "BT", "GH", "ZH", "HH"})


@dataclass
class _ModelSpec:
    """Internal unpacked representation of a TVB ``Model`` for bifurcation calls."""

    model: Any
    model_name: str
    use_cpp: bool
    n_svar: int
    n_modes: int
    ndim: int
    base_state_names: tuple[str, ...]
    state_names: tuple[str, ...]
    parm_names: tuple[str, ...]
    params_vec: np.ndarray | None  # float64 vector for C++ path
    params_dict: dict[str, float]
    coupling_cpp: np.ndarray | None
    local_coupling_cpp: np.ndarray | None
    coupling_py: np.ndarray
    local_coupling_py: Any
    nu: int = 1500
    nv: int = 1500
    neural_ode_spec: dict[str, Any] | None = None


def _cpp_model_registry_names() -> frozenset[str]:
    """Return the set of compiled-in model names from ``_cpp.bifurcation``."""
    if not HAS_CPP:
        return frozenset()
    return frozenset(str(m["name"]) for m in bif_ext.list_models())


def _is_neural_ode_model(model: Any) -> bool:
    """Return True iff *model* is an unmodified :class:`tvb.simulator.models.NeuralODE`."""
    if not HAS_CPP:
        return False
    import tvb.simulator.models as tvb_models

    neural_ode_cls = getattr(tvb_models, "NeuralODE", None)
    if neural_ode_cls is None or type(model) is not neural_ode_cls:
        return False
    if "dfun" in vars(model):
        return False
    return True


def _pack_neural_ode_dict(model: Any) -> dict[str, Any]:
    """Pack a :class:`tvb.simulator.models.NeuralODE` into a ``_cpp.bifurcation`` dict."""
    spec: dict[str, Any] = {
        "n_svar": int(model._nvar),
        "n_cvar": int(model.n_cvar),
        "n_lc": int(model.n_lc_channels),
        "n_parm": int(model.n_parm),
        "n_modes": int(getattr(model, "number_of_modes", 1) or 1),
        "hidden_dims": [int(h) for h in model.hidden_dims],
        "activation": str(model.activation),
        "leaky_slope": float(model.leaky_slope),
        "weights": np.ascontiguousarray(model.weights, dtype=np.float64),
        "parm_names": [str(p) for p in model.param_names],
    }
    if model.in_mean is not None and model.in_inv_std is not None:
        spec["in_mean"] = np.ascontiguousarray(model.in_mean, dtype=np.float32)
        spec["in_inv_std"] = np.ascontiguousarray(model.in_inv_std, dtype=np.float32)
    if model.out_scale is not None and model.out_bias is not None:
        spec["out_scale"] = np.ascontiguousarray(model.out_scale, dtype=np.float32)
        spec["out_bias"] = np.ascontiguousarray(model.out_bias, dtype=np.float32)
    return spec


def _is_stock_cpp_model(model: Any) -> bool:
    """Return True iff *model* is an unmodified stock TVB model compiled into C++."""
    if not HAS_CPP:
        return False
    cls = type(model)
    cls_name = cls.__name__
    if cls_name not in _cpp_model_registry_names():
        return False
    import tvb.simulator.models as tvb_models

    stock_cls = getattr(tvb_models, cls_name, None)
    if stock_cls is None or cls is not stock_cls:
        return False
    if "dfun" in vars(model):
        return False
    return True


def _ensure_model_configured(model: Any) -> None:
    """Safely configure *model* if needed and refresh derived parameters."""
    needs_cfg = (
        getattr(model, "state_variable_mask", None) is None
        or getattr(model, "observe", None) is None
        or (getattr(model, "cvar", None) is not None and getattr(model, "stvar", None) is None)
    )
    if needs_cfg and hasattr(model, "configure"):
        model.configure()
    elif hasattr(model, "update_derived_parameters"):
        model.update_derived_parameters()


def _pack_scalar_attr(model: Any, key: str) -> float:
    """Extract a scalar float64 parameter value (supporting ``'base:idx'`` indexing)."""
    if ":" in key:
        base, idx_s = key.split(":", 1)
        idx = int(idx_s)
        raw = np.asarray(getattr(model, base), dtype=np.float64).ravel()
        if idx >= raw.size:
            raise ValueError(
                f"{type(model).__name__}.{base}: index {idx} out of range for size {raw.size}."
            )
        return float(raw[idx])
    val = getattr(model, key, None)
    if val is None and hasattr(model, "update_derived_parameters"):
        model.update_derived_parameters()
        val = getattr(model, key, None)
    if val is None:
        raise ValueError(
            f"{type(model).__name__}.{key}: parameter is missing or None."
        )
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size != 1:
        raise ValueError(
            f"{type(model).__name__}.{key}: single-node bifurcation analysis requires "
            f"scalar parameters (size 1), got shape {np.asarray(val).shape}."
        )
    return float(arr[0])


def _pack_coupling_vector(
    value: Any,
    n_channels: int,
    n_modes: int,
    label: str,
    allow_zero_channels: bool = False,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Pack constant coupling / local_coupling for both C++ and Python paths."""
    nm = int(n_modes)
    if allow_zero_channels and int(n_channels) == 0:
        if value is None:
            return None, np.zeros((0, 1, nm), dtype=np.float64)
        arr = np.asarray(value, dtype=np.float64)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float64), np.zeros((0, 1, nm), dtype=np.float64)
        raise ValueError(
            f"{label} cannot be non-empty when the model has 0 {label} channels."
        )

    eff_ch = max(1, int(n_channels))
    expected = eff_ch * nm

    if value is None:
        return None, np.zeros((eff_ch, 1, nm), dtype=np.float64)

    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite numbers.")
    flat = arr.ravel()
    if flat.size == 1:
        cpp_vec = np.full(expected, float(flat[0]), dtype=np.float64)
    elif flat.size == eff_ch:
        cpp_vec = np.repeat(flat, nm).astype(np.float64, copy=False)
    elif flat.size == expected:
        cpp_vec = np.ascontiguousarray(flat, dtype=np.float64)
    else:
        raise ValueError(
            f"{label} length ({flat.size}) is incompatible with "
            f"n_channels={eff_ch}, n_modes={nm} (expected 1, {eff_ch}, or {expected})."
        )
    py_arr = cpp_vec.reshape(eff_ch, 1, nm).copy()
    return cpp_vec, py_arr


def _extract_model_spec(
    model: Any,
    coupling: Any = None,
    local_coupling: Any = None,
) -> _ModelSpec:
    """Inspect a TVB ``Model`` instance and pack parameters for C++ or Python."""
    _ensure_model_configured(model)

    cls = type(model)
    model_name = cls.__name__
    base_state_names = tuple(str(s) for s in getattr(model, "state_variables", ()))
    n_svar = int(getattr(model, "nvar", None) or len(base_state_names))
    if not base_state_names:
        base_state_names = tuple(f"u{i}" for i in range(n_svar))
    n_modes = int(getattr(model, "number_of_modes", 1) or 1)
    ndim = n_svar * n_modes
    if n_modes == 1:
        state_names = base_state_names
    else:
        state_names = tuple(
            f"{s}[{m}]" for s in base_state_names for m in range(n_modes)
        )

    use_neural_ode = _is_neural_ode_model(model)
    use_cpp = use_neural_ode or _is_stock_cpp_model(model)
    cvar = getattr(model, "cvar", None)
    n_cvar_py = int(len(cvar)) if cvar is not None else 1

    if use_neural_ode:
        node_spec = _pack_neural_ode_dict(model)
        n_cvar_cpp = int(node_spec["n_cvar"])
        n_lc_cpp = int(node_spec["n_lc"])
        all_parm_names = list(node_spec["parm_names"])

        values: list[float] = []
        params_dict: dict[str, float] = {}
        for pname in all_parm_names:
            val = _pack_scalar_attr(model, pname)
            values.append(val)
            params_dict[pname] = val

        params_vec = np.asarray(values, dtype=np.float64)
        coupling_cpp, coupling_py = _pack_coupling_vector(
            coupling, n_cvar_cpp, n_modes, "coupling", allow_zero_channels=True
        )
        if local_coupling is None:
            local_coupling_cpp = None
            local_coupling_py: Any = 0.0
        elif n_lc_cpp > 0:
            local_coupling_cpp, lc_arr = _pack_coupling_vector(
                local_coupling, n_lc_cpp, n_modes, "local_coupling"
            )
            local_coupling_py = (
                float(lc_arr.ravel()[0]) if lc_arr.size == 1 else lc_arr
            )
        else:
            arr_lc = np.asarray(local_coupling, dtype=np.float64).ravel()
            if arr_lc.size > 0 and (
                not np.all(np.isfinite(arr_lc)) or np.any(np.abs(arr_lc) > 0)
            ):
                raise ValueError(
                    "local_coupling cannot be non-zero when NeuralODE has n_lc_channels=0."
                )
            local_coupling_cpp = None
            local_coupling_py = 0.0

        return _ModelSpec(
            model=model,
            model_name="NeuralODE",
            use_cpp=True,
            n_svar=n_svar,
            n_modes=n_modes,
            ndim=ndim,
            base_state_names=base_state_names,
            state_names=state_names,
            parm_names=tuple(all_parm_names),
            params_vec=params_vec,
            params_dict=params_dict,
            coupling_cpp=coupling_cpp,
            local_coupling_cpp=local_coupling_cpp,
            coupling_py=coupling_py,
            local_coupling_py=local_coupling_py,
            neural_ode_spec=node_spec,
        )

    if use_cpp:
        mi = bif_ext.model_info(model_name)
        n_cvar_cpp = int(mi["n_cvar"])
        n_lc_cpp = int(mi["n_lc_channels"])
        parm_names_list = [str(p) for p in mi["parm_names"]]

        extra_arcs = _CODIM3_ARC_PARAMS.get(model_name, ())
        all_parm_names = parm_names_list + list(extra_arcs)

        values: list[float] = []
        params_dict: dict[str, float] = {}
        for pname in all_parm_names:
            val = _pack_scalar_attr(model, pname)
            values.append(val)
            params_dict[pname] = val

        params_vec = np.asarray(values, dtype=np.float64)
        coupling_cpp, coupling_py = _pack_coupling_vector(
            coupling, n_cvar_cpp, n_modes, "coupling"
        )
        if local_coupling is None:
            local_coupling_cpp = None
            local_coupling_py: Any = 0.0
        elif n_lc_cpp > 0:
            local_coupling_cpp, lc_arr = _pack_coupling_vector(
                local_coupling, n_lc_cpp, n_modes, "local_coupling"
            )
            local_coupling_py = (
                float(lc_arr.ravel()[0]) if lc_arr.size == 1 else lc_arr
            )
        else:
            arr_lc = np.asarray(local_coupling, dtype=np.float64).ravel()
            local_coupling_cpp = None
            local_coupling_py = float(arr_lc[0]) if arr_lc.size == 1 else arr_lc

        nu = int(getattr(model, "nu", 1500))
        nv = int(getattr(model, "nv", 1500))

        return _ModelSpec(
            model=model,
            model_name=model_name,
            use_cpp=True,
            n_svar=n_svar,
            n_modes=n_modes,
            ndim=ndim,
            base_state_names=base_state_names,
            state_names=state_names,
            parm_names=tuple(all_parm_names),
            params_vec=params_vec,
            params_dict=params_dict,
            coupling_cpp=coupling_cpp,
            local_coupling_cpp=local_coupling_cpp,
            coupling_py=coupling_py,
            local_coupling_py=local_coupling_py,
            nu=nu,
            nv=nv,
        )

    # Custom Python Model subclass path
    params_dict = {}
    cand_names: list[str] = []
    if hasattr(cls, "declarative_attrs"):
        cand_names.extend(str(a) for a in cls.declarative_attrs)
    for k in vars(model):
        if k not in cand_names and not k.startswith("_"):
            cand_names.append(str(k))

    for pname in cand_names:
        if pname in _EXCLUDED_MODEL_ATTRS:
            continue
        val = getattr(model, pname, None)
        if val is None or callable(val) or isinstance(val, (str, bytes, dict)):
            continue
        try:
            arr = np.asarray(val)
        except Exception:
            continue
        if arr.dtype == object:
            continue
        if arr.size == 1 and (
            np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_
        ):
            params_dict[pname] = float(arr.ravel()[0])

    _, coupling_py = _pack_coupling_vector(
        coupling,
        n_cvar_py,
        n_modes,
        "coupling",
        allow_zero_channels=(n_cvar_py == 0),
    )
    if local_coupling is None:
        local_coupling_py = 0.0
    else:
        arr_lc = np.asarray(local_coupling, dtype=np.float64)
        local_coupling_py = float(arr_lc.ravel()[0]) if arr_lc.size == 1 else arr_lc

    return _ModelSpec(
        model=model,
        model_name=model_name,
        use_cpp=False,
        n_svar=n_svar,
        n_modes=n_modes,
        ndim=ndim,
        base_state_names=base_state_names,
        state_names=state_names,
        parm_names=tuple(params_dict.keys()),
        params_vec=None,
        params_dict=params_dict,
        coupling_cpp=None,
        local_coupling_cpp=None,
        coupling_py=coupling_py,
        local_coupling_py=local_coupling_py,
    )


def _is_discrete_param(model: Any, param: str) -> bool:
    """Return True if *param* is a boolean, integer, or structural discrete flag."""
    model_name = type(model).__name__
    if param in _DISCRETE_MODEL_PARAMS.get(model_name, ()):
        return True
    base = param.split(":", 1)[0]
    if base in _DISCRETE_MODEL_PARAMS.get(model_name, ()):
        return True

    trait = getattr(type(model), base, None)
    if trait is not None:
        dtype = getattr(trait, "dtype", None)
        if dtype is bool or dtype is np.bool_ or (
            isinstance(dtype, type) and issubclass(dtype, (bool, np.bool_, int, np.integer))
        ):
            return True
        if dtype is not None:
            try:
                np_dt = np.dtype(dtype)
                if np_dt == np.bool_ or np.issubdtype(np_dt, np.integer):
                    return True
                if np.issubdtype(np_dt, np.floating):
                    return False
            except TypeError:
                pass
        field_type = getattr(trait, "field_type", None)
        if field_type in (bool, int):
            return True
        if field_type is float:
            return False

    val = getattr(model, base, None)
    if isinstance(val, (bool, np.bool_)):
        return True
    if isinstance(val, (int, np.integer)):
        return True
    if isinstance(val, np.ndarray) and (
        val.dtype == np.bool_ or np.issubdtype(val.dtype, np.integer)
    ):
        return True
    return False


def _validate_continuation_param(spec: _ModelSpec, param: str) -> int:
    """Validate that *param* exists on the model and is continuous; return its index."""
    if not isinstance(param, str) or not param:
        raise ValueError(f"Continuation parameter name must be a non-empty str, got {param!r}.")
    if param not in spec.parm_names:
        raise ValueError(
            f"Unknown continuation parameter {param!r} for model {spec.model_name!r}; "
            f"available parameters: {list(spec.parm_names)}."
        )
    if _is_discrete_param(spec.model, param):
        raise ValueError(
            f"Parameter {param!r} on model {spec.model_name!r} is discrete/boolean "
            f"and cannot be used as a numerical continuation parameter."
        )
    return spec.parm_names.index(param)


def _default_param_lim(
    model: Any,
    param: str,
    current_val: float,
) -> tuple[float, float]:
    """Derive sensible default ``(rl0, rl1)`` from the model trait's ``domain``."""
    base = param.split(":", 1)[0]
    trait = getattr(type(model), base, None)
    dom = getattr(trait, "domain", None) if trait is not None else None
    lo_raw = getattr(dom, "lo", None) if dom is not None else None
    hi_raw = getattr(dom, "hi", None) if dom is not None else None

    lo = float(lo_raw) if lo_raw is not None and math.isfinite(float(lo_raw)) else -_AUTO_INF
    hi = float(hi_raw) if hi_raw is not None and math.isfinite(float(hi_raw)) else _AUTO_INF

    if lo > hi:
        lo, hi = hi, lo

    # Ensure the starting parameter value sits strictly within [lo, hi] so AUTO starts cleanly.
    margin = max(1.0, abs(current_val) * 0.5)
    if math.isfinite(lo) and current_val < lo:
        lo = current_val - margin
    if math.isfinite(hi) and current_val > hi:
        hi = current_val + margin
    return lo, hi


def _is_lim_pair_like(obj: Any) -> bool:
    """Return True if *obj* looks like a 1D ``(lo, hi)`` pair (sequence or 1D ndarray)."""
    if isinstance(obj, np.ndarray):
        return obj.ndim == 1
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))


def _normalize_lim_pair(lim: Any) -> tuple[float, float]:
    """Normalize a 1D ``(lo, hi)`` pair into finite AUTO2000 ``(rl0, rl1)``."""
    if not _is_lim_pair_like(lim) or len(lim) != 2:
        raise ValueError(f"lim must be a (lo, hi) pair, got {lim!r}.")
    lo = -_AUTO_INF if lim[0] is None else float(lim[0])
    hi = _AUTO_INF if lim[1] is None else float(lim[1])
    if not math.isfinite(lo):
        lo = -_AUTO_INF
    if not math.isfinite(hi):
        hi = _AUTO_INF
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


def _build_default_bounds(
    spec: _ModelSpec,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return ``(hard_bounds, sample_bounds)`` from ``state_variable_range`` and ``state_variable_boundaries``."""
    svr = getattr(spec.model, "state_variable_range", None) or {}
    svb = getattr(spec.model, "state_variable_boundaries", None)
    if not isinstance(svb, Mapping):
        svb = {}

    hard_bounds: list[tuple[float, float]] = []
    sample_bounds: list[tuple[float, float]] = []

    for sv in spec.base_state_names:
        if sv in svr:
            raw_r = svr[sv]
            slo = float(raw_r[0])
            shi = float(raw_r[1])
        else:
            slo, shi = -5.0, 5.0
        if not math.isfinite(slo):
            slo = -5.0
        if not math.isfinite(shi):
            shi = 5.0

        hlo, hhi = -math.inf, math.inf
        if sv in svb:
            raw_b = svb[sv]
            blo = -math.inf if raw_b[0] is None else float(raw_b[0])
            bhi = math.inf if raw_b[1] is None else float(raw_b[1])
            # TVB's _setup_sv_boundaries replaces +/-inf with +/-1.797e308
            if math.isfinite(blo) and abs(blo) < 1e100:
                hlo = blo
                slo = max(slo, blo)
            if math.isfinite(bhi) and abs(bhi) < 1e100:
                hhi = bhi
                shi = min(shi, bhi)

        if slo > shi:
            slo, shi = shi, slo

        for _ in range(spec.n_modes):
            hard_bounds.append((hlo, hhi))
            sample_bounds.append((slo, shi))

    return hard_bounds, sample_bounds


def _parse_user_bounds(
    spec: _ModelSpec,
    bounds: Any,
) -> list[tuple[float, float]]:
    """Parse user-supplied sequence or dict bounds into length-``ndim`` ``(lo, hi)`` pairs."""
    if isinstance(bounds, Mapping):
        out: list[tuple[float, float]] = []
        default_hard, default_sample = _build_default_bounds(spec)
        for i, sv in enumerate(spec.base_state_names):
            for m in range(spec.n_modes):
                idx = i * spec.n_modes + m
                key = spec.state_names[idx]
                if key in bounds:
                    pair = bounds[key]
                elif sv in bounds:
                    pair = bounds[sv]
                else:
                    pair = (
                        default_sample[idx][0] if not math.isfinite(default_hard[idx][0]) else max(default_sample[idx][0], default_hard[idx][0]),
                        default_sample[idx][1] if not math.isfinite(default_hard[idx][1]) else min(default_sample[idx][1], default_hard[idx][1]),
                    )
                lo = -math.inf if pair[0] is None else float(pair[0])
                hi = math.inf if pair[1] is None else float(pair[1])
                if lo > hi:
                    lo, hi = hi, lo
                out.append((lo, hi))
        return out

    bseq = list(bounds)
    if len(bseq) != spec.ndim:
        raise ValueError(
            f"bounds length ({len(bseq)}) != model state dimension ({spec.ndim})."
        )
    out = []
    for pair in bseq:
        if len(pair) != 2:
            raise ValueError(f"Each bound entry must be a (lo, hi) pair, got {pair!r}.")
        lo = -math.inf if pair[0] is None else float(pair[0])
        hi = math.inf if pair[1] is None else float(pair[1])
        if lo > hi:
            lo, hi = hi, lo
        out.append((lo, hi))
    return out


def _halton_starts(
    sample_bounds: list[tuple[float, float]],
    n_starts: int,
    seed: int,
) -> list[list[float]]:
    """Generate deterministic shifted Halton starts inside *sample_bounds*."""
    if n_starts <= 0:
        return []
    ndim = len(sample_bounds)
    finite_box: list[tuple[float, float]] = []
    for lo, hi in sample_bounds:
        fin_lo = math.isfinite(lo)
        fin_hi = math.isfinite(hi)
        if fin_lo and fin_hi:
            finite_box.append((lo, hi))
        elif fin_lo:
            finite_box.append((lo, lo + 20.0))
        elif fin_hi:
            finite_box.append((hi - 20.0, hi))
        else:
            finite_box.append((-10.0, 10.0))

    starts: list[list[float]] = []
    # 1) Box midpoint
    starts.append([0.5 * (lo + hi) for lo, hi in finite_box])
    # 2) Lower corner (helps nonnegative rate models whose resting equilibrium is at 0)
    if n_starts >= 2:
        starts.append([lo for lo, _ in finite_box])
    # 3) Cranley-Patterson shifted Halton sequence
    rng = np.random.default_rng(int(seed))
    shift = rng.random(ndim)
    n_extra = n_starts - len(starts)
    for s in range(1, n_extra + 1):
        pt: list[float] = []
        for i in range(ndim):
            base = _PRIMES[i % len(_PRIMES)]
            f = 1.0
            r = 0.0
            idx = s
            while idx > 0:
                f /= base
                r += f * (idx % base)
                idx //= base
            h = (r + float(shift[i])) % 1.0
            lo, hi = finite_box[i]
            pt.append(lo + h * (hi - lo))
        starts.append(pt)
    return starts


def _classify_stability(
    eigenvalues: np.ndarray,
    zero_tol: float = 1e-7,
) -> tuple[str, bool, int]:
    """Classify equilibrium stability from eigenvalues (matching C++ logic)."""
    if eigenvalues.size == 0 or not np.all(np.isfinite(eigenvalues)):
        return "unknown", False, 0
    wr = eigenvalues.real
    wi = eigenvalues.imag
    n_pos = int(np.sum(wr > zero_tol))
    n_neg = int(np.sum(wr < -zero_tol))
    n_zero = int(wr.size - n_pos - n_neg)
    has_imag = bool(np.any(np.abs(wi) > zero_tol))
    stable = (n_pos == 0 and n_zero == 0)
    if n_pos > 0 and n_neg > 0:
        label = "saddle"
    elif n_pos == 0 and n_neg > 0:
        label = "stable_focus" if has_imag else "stable_node"
    elif n_pos > 0 and n_neg == 0:
        label = "unstable_focus" if has_imag else "unstable_node"
    else:
        label = "center"
    return label, stable, n_pos


def _make_python_rhs(
    spec: _ModelSpec,
    active_params: Sequence[str] = (),
) -> tuple[Any, Callable[[np.ndarray, np.ndarray | None], np.ndarray]]:
    """Build a side-effect-free single-node RHS callable on a deep copy of *model*."""
    model_copy = spec.model.clone() if hasattr(spec.model, "clone") else copy.deepcopy(spec.model)
    _ensure_model_configured(model_copy)
    orig_shapes: dict[str, tuple[bool, tuple[int, ...], Any]] = {}
    for pname in active_params:
        base = pname.split(":", 1)[0]
        raw = getattr(model_copy, base)
        if isinstance(raw, np.ndarray):
            orig_shapes[pname] = (True, raw.shape, raw.dtype)
        else:
            orig_shapes[pname] = (False, (), type(raw))

    n_svar = spec.n_svar
    n_modes = spec.n_modes
    ndim = spec.ndim
    coupling = spec.coupling_py
    lc = spec.local_coupling_py

    def _set_active(par: np.ndarray | None) -> None:
        if par is None or not active_params:
            return
        changed = False
        for slot, pname in enumerate(active_params):
            val = float(par[slot])
            if ":" in pname:
                base, idx_s = pname.split(":", 1)
                arr = np.array(getattr(model_copy, base), dtype=np.float64, copy=True)
                arr.ravel()[int(idx_s)] = val
                setattr(model_copy, base, arr)
            else:
                is_arr, shape, dtype = orig_shapes[pname]
                new_val: Any = np.full(shape, val, dtype=np.float64) if is_arr else val
                if hasattr(model_copy, "set_param") and pname in getattr(
                    model_copy, "param_names", ()
                ):
                    model_copy.set_param(pname, new_val)
                else:
                    setattr(model_copy, pname, new_val)
            changed = True
        if changed and hasattr(model_copy, "update_derived_parameters"):
            model_copy.update_derived_parameters()

    def rhs(u: np.ndarray, par: np.ndarray | None = None) -> np.ndarray:
        _set_active(par)
        state_3d = np.asarray(u, dtype=np.float64).reshape(n_svar, 1, n_modes)
        dx = model_copy.dfun(state_3d, coupling, lc)
        return np.asarray(dx, dtype=np.float64).reshape(ndim)

    return model_copy, rhs


def _fd_jacobian(
    rhs: Callable[[np.ndarray], np.ndarray],
    u: np.ndarray,
) -> np.ndarray:
    """Central finite-difference Jacobian df/du for Python fallback models."""
    n = int(u.size)
    J = np.empty((n, n), dtype=np.float64)
    u_work = u.astype(np.float64, copy=True)
    for j in range(n):
        h = 1e-6 * max(1.0, abs(float(u_work[j])))
        orig = u_work[j]
        u_work[j] = orig + h
        fp = rhs(u_work)
        u_work[j] = orig - h
        fm = rhs(u_work)
        u_work[j] = orig
        J[:, j] = (fp - fm) / (2.0 * h)
    return J


def _find_equilibria_python(
    spec: _ModelSpec,
    hard_bounds: list[tuple[float, float]],
    starts: list[list[float]],
    max_iter: int,
    tol: float,
    merge_tol: float,
) -> list[Equilibrium]:
    """Multi-start damped Newton equilibrium finder for custom Python ``Model`` subclasses."""
    _, rhs_full = _make_python_rhs(spec)
    rhs = lambda u: rhs_full(u, None)
    ndim = spec.ndim

    lo_b = np.array([b[0] for b in hard_bounds], dtype=np.float64)
    hi_b = np.array([b[1] for b in hard_bounds], dtype=np.float64)

    def clamp(u: np.ndarray) -> np.ndarray:
        return np.clip(u, lo_b, hi_b)

    def within_bounds(u: np.ndarray) -> bool:
        if not np.all(np.isfinite(u)):
            return False
        eps_b = 1e-6
        if np.any(np.isfinite(lo_b) & (u < lo_b - eps_b)):
            return False
        if np.any(np.isfinite(hi_b) & (u > hi_b + eps_b)):
            return False
        return True

    found: list[Equilibrium] = []

    for guess in starts:
        u = clamp(np.asarray(guess, dtype=np.float64).ravel())
        converged = False
        for _ in range(max(1, int(max_iter))):
            try:
                f = rhs(u)
                if not np.all(np.isfinite(f)):
                    break
            except Exception:
                break
            res_inf = float(np.max(np.abs(f)))
            res_l2 = float(np.linalg.norm(f))
            if res_inf <= tol and res_l2 <= tol * math.sqrt(ndim):
                converged = True
                break
            try:
                J = _fd_jacobian(rhs, u)
                if not np.all(np.isfinite(J)):
                    break
            except Exception:
                break
            try:
                du = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                jtj = J.T @ J
                diag_sc = float(np.max(np.diag(jtj))) if ndim > 0 else 1.0
                lam = max(1e-8, 1e-6 * diag_sc)
                try:
                    du = np.linalg.solve(jtj + lam * np.eye(ndim), -(J.T @ f))
                except np.linalg.LinAlgError:
                    break
            if not np.all(np.isfinite(du)):
                break

            alpha = 1.0
            accepted = False
            for _ in range(14):
                u_trial = clamp(u + alpha * du)
                try:
                    f_trial = rhs(u_trial)
                except Exception:
                    f_trial = None
                if f_trial is not None and np.all(np.isfinite(f_trial)):
                    trial_l2 = float(np.linalg.norm(f_trial))
                    if trial_l2 < (1.0 - 1e-4 * alpha) * res_l2 or float(np.max(np.abs(f_trial))) <= tol:
                        u = u_trial
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                break
            if float(np.max(np.abs(rhs(u)))) <= tol:
                converged = True
                break

        if not converged or not within_bounds(u):
            continue

        try:
            f_final = rhs(u)
            J_final = _fd_jacobian(rhs, u)
        except Exception:
            continue
        if not np.all(np.isfinite(f_final)) or not np.all(np.isfinite(J_final)):
            continue
        if float(np.max(np.abs(f_final))) > tol * 10.0:
            continue
        res_norm = float(np.linalg.norm(f_final))

        dup_idx = -1
        for idx, existing in enumerate(found):
            if float(np.linalg.norm(u - existing.state)) <= merge_tol:
                dup_idx = idx
                break
        if dup_idx >= 0:
            if res_norm < found[dup_idx].residual_norm:
                eigs = np.linalg.eigvals(J_final).astype(np.complex128)
                stab_lbl, is_stab, n_unst = _classify_stability(eigs)
                found[dup_idx] = Equilibrium(
                    state=u.copy(),
                    state_names=spec.state_names,
                    residual_norm=res_norm,
                    eigenvalues=eigs,
                    stability=stab_lbl,
                    stable=is_stab,
                    model_name=spec.model_name,
                    params=dict(spec.params_dict),
                    n_unstable=n_unst,
                )
            continue

        eigs = np.linalg.eigvals(J_final).astype(np.complex128)
        stab_lbl, is_stab, n_unst = _classify_stability(eigs)
        found.append(
            Equilibrium(
                state=u.copy(),
                state_names=spec.state_names,
                residual_norm=res_norm,
                eigenvalues=eigs,
                stability=stab_lbl,
                stable=is_stab,
                model_name=spec.model_name,
                params=dict(spec.params_dict),
                n_unstable=n_unst,
            )
        )

    found.sort(key=lambda ep: tuple(ep.state.tolist()))
    return found


def find_equilibria(
    model: Any,
    *,
    bounds: Any = None,
    initial_guesses: Sequence[Sequence[float]] | None = None,
    n_starts: int = 64,
    max_iter: int = 60,
    tol: float = 1e-10,
    merge_tol: float = 1e-5,
    seed: int = 42,
    coupling: Any = None,
    local_coupling: Any = None,
) -> list[Equilibrium]:
    """Find single-node equilibria of any TVB ``Model`` instance.

    Uses multi-start damped Newton with exact forward-mode ``Dual<double>``
    Jacobians in C++ for all 30 compiled TVB models, and transparently falls
    back to damped Newton with finite-difference Jacobians for arbitrary custom
    Python ``Model`` subclasses.

    Parameters
    ----------
    model : tvb.simulator.models.Model
        TVB neural mass model instance.
    bounds : sequence of (lo, hi) or dict, optional
        Hard state-variable bounds. If ``None``, hard physical boundaries are
        taken from ``model.state_variable_boundaries`` while multi-start
        guesses are sampled inside ``model.state_variable_range`` clipped by
        ``model.state_variable_boundaries``.
    initial_guesses : sequence of 1D arrays, optional
        Additional explicit initial guesses (each of length ``ndim``).
    n_starts : int, optional
        Number of deterministic Halton multi-start points (default ``64``).
    max_iter : int, optional
        Maximum damped Newton iterations per start (default ``60``).
    tol : float, optional
        Convergence tolerance on the RHS residual (default ``1e-10``).
    merge_tol : float, optional
        Euclidean distance threshold for deduplicating converged roots
        (default ``1e-5``).
    seed : int, optional
        Seed for the deterministic Cranley-Patterson Halton shift (default ``42``).
    coupling : float or sequence, optional
        Constant afferent coupling input pinned during single-node analysis
        (defaults to zeros).
    local_coupling : float or sequence, optional
        Constant local coupling input pinned during single-node analysis
        (defaults to zeros).

    Returns
    -------
    list of Equilibrium
        Unique equilibria sorted lexicographically by state vector.
    """
    spec = _extract_model_spec(
        model, coupling=coupling, local_coupling=local_coupling
    )

    extra_guesses: list[list[float]] = []
    if initial_guesses is not None:
        for g in initial_guesses:
            arr = np.asarray(g, dtype=np.float64).ravel()
            if arr.size != spec.ndim:
                raise ValueError(
                    f"initial_guess length ({arr.size}) != model state dimension ({spec.ndim})."
                )
            extra_guesses.append(arr.tolist())

    if bounds is None:
        hard_bounds, sample_bounds = _build_default_bounds(spec)
        all_guesses = extra_guesses + _halton_starts(
            sample_bounds, int(n_starts), int(seed)
        )
        if spec.use_cpp:
            raw_eqs = bif_ext.find_equilibria(
                spec.model_name,
                spec.params_vec,
                bounds=hard_bounds,
                initial_guesses=all_guesses,
                n_starts=0,
                max_iter=int(max_iter),
                tol=float(tol),
                merge_tol=float(merge_tol),
                seed=int(seed),
                coupling=spec.coupling_cpp,
                local_coupling=spec.local_coupling_cpp,
                nu=spec.nu,
                nv=spec.nv,
                neural_ode=spec.neural_ode_spec,
            )
            return _convert_cpp_equilibria(raw_eqs, spec)
        return _find_equilibria_python(
            spec, hard_bounds, all_guesses, max_iter, tol, merge_tol
        )

    user_bounds = _parse_user_bounds(spec, bounds)
    if spec.use_cpp:
        raw_eqs = bif_ext.find_equilibria(
            spec.model_name,
            spec.params_vec,
            bounds=user_bounds,
            initial_guesses=extra_guesses if extra_guesses else None,
            n_starts=int(n_starts),
            max_iter=int(max_iter),
            tol=float(tol),
            merge_tol=float(merge_tol),
            seed=int(seed),
            coupling=spec.coupling_cpp,
            local_coupling=spec.local_coupling_cpp,
            nu=spec.nu,
            nv=spec.nv,
            neural_ode=spec.neural_ode_spec,
        )
        return _convert_cpp_equilibria(raw_eqs, spec)

    all_guesses = extra_guesses + _halton_starts(user_bounds, int(n_starts), int(seed))
    return _find_equilibria_python(
        spec, user_bounds, all_guesses, max_iter, tol, merge_tol
    )


def _convert_cpp_equilibria(
    raw_eqs: list[dict[str, Any]],
    spec: _ModelSpec,
) -> list[Equilibrium]:
    out: list[Equilibrium] = []
    for item in raw_eqs:
        wr = np.asarray(item["eig_real"], dtype=np.float64)
        wi = np.asarray(item["eig_imag"], dtype=np.float64)
        eigs = wr + 1j * wi
        out.append(
            Equilibrium(
                state=np.asarray(item["u"], dtype=np.float64),
                state_names=spec.state_names,
                residual_norm=float(item["residual_norm"]),
                eigenvalues=eigs,
                stability=str(item["stability"]),
                stable=bool(item["stable"]),
                model_name=spec.model_name,
                params=dict(spec.params_dict),
                n_unstable=int(item.get("n_unstable", 0)),
            )
        )
    return out


def _convert_continuation_result(
    res: dict[str, Any],
    *,
    kind: str,
    param_names: tuple[str, ...],
    state_names: tuple[str, ...],
    model_name: str,
) -> BifurcationBranch:
    """Convert raw ``_cpp.bifurcation`` continuation dict to ``BifurcationBranch``."""
    pts = res.get("points") or []
    is_2d = bool(res.get("is_2d", False)) or kind.endswith("2")
    is_lc = kind == "LC" or int(res.get("ips", 1)) == 2
    ndim = len(state_names)
    n = len(pts)

    param1 = np.empty(n, dtype=np.float64)
    param2 = np.empty(n, dtype=np.float64) if is_2d else None
    has_period = is_lc or kind == "HB2" or any(
        float(p.get("period", 0.0)) > 0.0 for p in pts
    )
    period = np.full(n, np.nan, dtype=np.float64) if has_period else None
    u = np.full((n, ndim), np.nan, dtype=np.float64)
    u_min = np.full((n, ndim), np.nan, dtype=np.float64) if (kind == "LC") else None
    stable = np.zeros(n, dtype=bool)
    n_unstable = np.zeros(n, dtype=np.int64)
    has_stab = np.zeros(n, dtype=bool)
    eigenvalues: list[np.ndarray] = []

    for i, pt in enumerate(pts):
        param1[i] = float(pt["par1"])
        if param2 is not None:
            param2[i] = float(pt["par2"])
        if period is not None:
            period[i] = float(pt.get("period", 0.0))
        u_arr = np.asarray(pt["u"], dtype=np.float64).ravel()
        u[i, : u_arr.size] = u_arr[:ndim]
        if u_min is not None:
            um_raw = pt.get("u_min")
            if um_raw is not None:
                um_arr = np.asarray(um_raw, dtype=np.float64).ravel()
                u_min[i, : um_arr.size] = um_arr[:ndim]
            else:
                u_min[i] = u[i]
        st = pt.get("stable")
        if st is not None:
            stable[i] = bool(st)
            n_unstable[i] = int(pt.get("n_unstable", 0))
            has_stab[i] = True
        wr = np.asarray(pt.get("eig_real", ()), dtype=np.float64)
        wi = np.asarray(pt.get("eig_imag", ()), dtype=np.float64)
        eigenvalues.append((wr + 1j * wi).astype(np.complex128))

    # AUTO2000 leaves step-0 eigenvalues unpopulated; inherit stability from
    # the nearest neighbor with computed eigenvalues so curves have no false blip.
    if not is_2d and np.any(has_stab) and not np.all(has_stab):
        valid_idx = np.flatnonzero(has_stab)
        for i in np.flatnonzero(~has_stab):
            nearest = int(valid_idx[np.argmin(np.abs(valid_idx - i))])
            stable[i] = stable[nearest]
            n_unstable[i] = n_unstable[nearest]

    sp_list: list[SpecialPoint] = []
    for raw_sp in res.get("special_points") or []:
        sp_period_val = float(raw_sp.get("period", 0.0))
        sp_period = sp_period_val if (is_lc or sp_period_val > 0.0) else None
        sp_par2 = float(raw_sp["par2"]) if is_2d else None
        sp_u = np.asarray(raw_sp.get("u", ()), dtype=np.float64).ravel()
        sp_list.append(
            SpecialPoint(
                lab=int(raw_sp.get("lab", 0)),
                itp=int(raw_sp.get("itp", 0)),
                kind=str(raw_sp.get("ty", "")),
                param1=float(raw_sp.get("par1", 0.0)),
                param2=sp_par2,
                period=sp_period,
                state=sp_u,
                param_names=param_names,
                state_names=state_names,
                _restart=dict(raw_sp),
            )
        )

    return BifurcationBranch(
        kind=kind,
        param_names=param_names,
        state_names=state_names,
        param1=param1,
        param2=param2,
        period=period,
        u=u,
        u_min=u_min,
        stable=stable,
        n_unstable=n_unstable,
        eigenvalues=eigenvalues,
        special_points_list=sp_list,
        model_name=model_name,
    )


def _reverse_branch(branch: BifurcationBranch) -> BifurcationBranch:
    """Return a reversed copy of *branch* for bidirectional stitching."""
    return BifurcationBranch(
        kind=branch.kind,
        param_names=branch.param_names,
        state_names=branch.state_names,
        param1=branch.param1[::-1].copy(),
        param2=None if branch.param2 is None else branch.param2[::-1].copy(),
        period=None if branch.period is None else branch.period[::-1].copy(),
        u=branch.u[::-1].copy(),
        u_min=None if branch.u_min is None else branch.u_min[::-1].copy(),
        stable=branch.stable[::-1].copy(),
        n_unstable=branch.n_unstable[::-1].copy(),
        eigenvalues=list(reversed(branch.eigenvalues)),
        special_points_list=list(reversed(branch.special_points_list)),
        model_name=branch.model_name,
    )


def _stitch_branches(
    bwd: BifurcationBranch | None,
    fwd: BifurcationBranch | None,
    *,
    dsmin: float = 1e-4,
) -> BifurcationBranch:
    """Stitch backward (``-ds``) and forward (``+ds``) half-branches into one smooth curve."""
    if bwd is None and fwd is None:
        raise RuntimeError("Both forward and backward continuation directions failed.")
    if bwd is None or len(bwd) == 0:
        assert fwd is not None
        return fwd
    if fwd is None or len(fwd) == 0:
        return _reverse_branch(bwd)

    bwd_rev = _reverse_branch(bwd)

    # Drop duplicate seam point at index 0 of fwd if it matches bwd_rev[-1].
    drop_first = False
    if len(bwd_rev) > 0 and len(fwd) > 0:
        dp1 = abs(float(bwd_rev.param1[-1] - fwd.param1[0]))
        dp2 = (
            abs(float(bwd_rev.param2[-1] - fwd.param2[0]))
            if (bwd_rev.param2 is not None and fwd.param2 is not None)
            else 0.0
        )
        du = float(np.linalg.norm(bwd_rev.u[-1] - fwd.u[0]))
        if math.hypot(dp1, dp2) < 1e-7 and du < 1e-6:
            drop_first = True

    sl = slice(1, None) if drop_first else slice(None)

    param1 = np.concatenate([bwd_rev.param1, fwd.param1[sl]])
    param2 = (
        np.concatenate([bwd_rev.param2, fwd.param2[sl]])
        if (bwd_rev.param2 is not None and fwd.param2 is not None)
        else None
    )
    if bwd_rev.period is not None and fwd.period is not None:
        period: np.ndarray | None = np.concatenate([bwd_rev.period, fwd.period[sl]])
    elif bwd_rev.period is not None:
        period = np.concatenate(
            [bwd_rev.period, np.full(fwd.param1[sl].shape, np.nan, dtype=np.float64)]
        )
    elif fwd.period is not None:
        bwd_fill = np.full(bwd_rev.param1.shape, np.nan, dtype=np.float64)
        if drop_first and bwd_fill.size > 0 and fwd.period.size > 0:
            bwd_fill[-1] = fwd.period[0]
        period = np.concatenate([bwd_fill, fwd.period[sl]])
    else:
        period = None

    u = np.concatenate([bwd_rev.u, fwd.u[sl]], axis=0)
    if bwd_rev.u_min is not None and fwd.u_min is not None:
        u_min: np.ndarray | None = np.concatenate([bwd_rev.u_min, fwd.u_min[sl]], axis=0)
    elif bwd_rev.u_min is not None:
        u_min = np.concatenate(
            [bwd_rev.u_min, np.full(fwd.u[sl].shape, np.nan, dtype=np.float64)], axis=0
        )
    elif fwd.u_min is not None:
        bwd_umin_fill = np.full(bwd_rev.u.shape, np.nan, dtype=np.float64)
        if drop_first and bwd_umin_fill.shape[0] > 0 and fwd.u_min.shape[0] > 0:
            bwd_umin_fill[-1] = fwd.u_min[0]
        u_min = np.concatenate([bwd_umin_fill, fwd.u_min[sl]], axis=0)
    else:
        u_min = None

    stable = np.concatenate([bwd_rev.stable, fwd.stable[sl]])
    n_unstable = np.concatenate([bwd_rev.n_unstable, fwd.n_unstable[sl]])
    eigenvalues = list(bwd_rev.eigenvalues) + list(fwd.eigenvalues[sl])

    # Scale deduplication tolerances from actual branch spans / dsmin rather than
    # a fixed 1.0 floor so small-parameter models (e.g. Zerlaut ~1e-3) keep distinct points.
    p1_fin = param1[np.isfinite(param1)]
    p1_span = float(np.ptp(p1_fin)) if p1_fin.size > 1 else 0.0
    p2_span = 0.0
    if param2 is not None:
        p2_fin = param2[np.isfinite(param2)]
        p2_span = float(np.ptp(p2_fin)) if p2_fin.size > 1 else 0.0
    branch_p_scale = max(p1_span, p2_span, abs(float(dsmin)), 1e-9)
    u_fin = u[np.all(np.isfinite(u), axis=1)] if u.ndim == 2 and u.shape[0] > 0 else u
    u_span = (
        float(np.max(np.ptp(u_fin, axis=0)))
        if u_fin.ndim == 2 and u_fin.shape[0] > 1 and u_fin.shape[1] > 0
        else 0.0
    )

    # Merge special points, deduplicating identical seam bifurcations and
    # keeping each SpecialPoint's lab synchronized with its _restart handle.
    merged_sps: list[SpecialPoint] = []
    next_lab = 1
    for sp in list(bwd_rev.special_points_list) + list(fwd.special_points_list):
        is_dup = False
        for prev in merged_sps:
            if prev.kind != sp.kind:
                continue
            dp1 = abs(prev.param1 - sp.param1)
            dp2 = (
                abs((prev.param2 or 0.0) - (sp.param2 or 0.0))
                if (prev.param2 is not None and sp.param2 is not None)
                else 0.0
            )
            du = (
                float(np.linalg.norm(prev.state - sp.state))
                if prev.state.shape == sp.state.shape
                else math.inf
            )
            p_scale = max(branch_p_scale, abs(prev.param1), abs(prev.param2 or 0.0))
            u_scale = max(u_span, float(np.linalg.norm(prev.state)), 1e-9)
            if math.hypot(dp1, dp2) <= 1e-4 * p_scale and du <= 1e-4 * u_scale:
                is_dup = True
                break
        if is_dup:
            continue
        restart_copy = dict(sp._restart)
        restart_copy["lab"] = next_lab
        merged_sps.append(
            SpecialPoint(
                lab=next_lab,
                itp=sp.itp,
                kind=sp.kind,
                param1=sp.param1,
                param2=sp.param2,
                period=sp.period,
                state=sp.state.copy(),
                param_names=sp.param_names,
                state_names=sp.state_names,
                _restart=restart_copy,
            )
        )
        next_lab += 1

    return BifurcationBranch(
        kind=fwd.kind,
        param_names=fwd.param_names,
        state_names=fwd.state_names,
        param1=param1,
        param2=param2,
        period=period,
        u=u,
        u_min=u_min,
        stable=stable,
        n_unstable=n_unstable,
        eigenvalues=eigenvalues,
        special_points_list=merged_sps,
        model_name=fwd.model_name or bwd.model_name,
    )


def _run_model_continuation_single(
    spec: _ModelSpec,
    active_params: list[str],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Execute one single-direction AUTO2000 call via C++ or custom Python callback."""
    if spec.use_cpp:
        c = dict(cfg)
        c["active_param_indices"] = [spec.parm_names.index(p) for p in active_params]
        return bif_ext.continue_node(
            spec.model_name,
            spec.params_vec,
            c,
            coupling=spec.coupling_cpp,
            local_coupling=spec.local_coupling_cpp,
            nu=spec.nu,
            nv=spec.nv,
            neural_ode=spec.neural_ode_spec,
        )

    # Custom Python Model subclass -> route through _cpp.bifurcation.continue_custom
    _, rhs_full = _make_python_rhs(spec, active_params=active_params)

    c = dict(cfg)
    c.pop("active_param_indices", None)
    c["use_analytic_jac"] = False

    if "restart_sp" not in c or c["restart_sp"] is None:
        par0 = np.zeros(_AUTO_NPARX, dtype=np.float64)
        for m_idx, pname in enumerate(active_params):
            par0[m_idx] = spec.params_dict[pname]
        c["par0"] = par0
    else:
        rsp = dict(c["restart_sp"])
        par_arr = np.zeros(_AUTO_NPARX, dtype=np.float64)
        if "par" in rsp and rsp["par"] is not None:
            src = np.asarray(rsp["par"], dtype=np.float64).ravel()
            n_copy = min(_AUTO_NPARX, src.size)
            par_arr[:n_copy] = src[:n_copy]
        if len(active_params) >= 2:
            ritp = int(rsp.get("itp", 0))
            if ritp in (1, 2, 3, 4, 5, 6, 7, 8, 9, -4, -9):
                par_arr[1] = spec.params_dict[active_params[1]]
        rsp["par"] = par_arr
        c["restart_sp"] = rsp

    return bif_ext.continue_custom(spec.ndim, rhs_full, c, jac=None)


def _run_bidirectional_or_single(
    runner: Callable[[float], dict[str, Any]],
    ds: float,
    bidirectional: bool,
    *,
    kind: str,
    param_names: tuple[str, ...],
    state_names: tuple[str, ...],
    model_name: str,
    dsmin: float = 1e-4,
) -> BifurcationBranch:
    """Run either single-direction or stitched bidirectional continuation."""
    if not bidirectional:
        raw = runner(float(ds))
        return _convert_continuation_result(
            raw,
            kind=kind,
            param_names=param_names,
            state_names=state_names,
            model_name=model_name,
        )

    ds_abs = abs(float(ds))
    step = ds_abs if ds_abs > 0 else 0.05
    fwd_branch: BifurcationBranch | None = None
    bwd_branch: BifurcationBranch | None = None
    fwd_err: Exception | None = None
    bwd_err: Exception | None = None

    try:
        raw_fwd = runner(+step)
        fwd_branch = _convert_continuation_result(
            raw_fwd,
            kind=kind,
            param_names=param_names,
            state_names=state_names,
            model_name=model_name,
        )
    except Exception as exc:
        fwd_err = exc

    try:
        raw_bwd = runner(-step)
        bwd_branch = _convert_continuation_result(
            raw_bwd,
            kind=kind,
            param_names=param_names,
            state_names=state_names,
            model_name=model_name,
        )
    except Exception as exc:
        bwd_err = exc

    if fwd_branch is None and bwd_branch is None:
        raise RuntimeError(
            f"Bidirectional continuation failed in both directions "
            f"(+ds: {fwd_err}; -ds: {bwd_err})."
        ) from (fwd_err or bwd_err)

    if fwd_err is not None and bwd_branch is not None:
        warnings.warn(
            f"Bidirectional continuation failed in the +ds direction ({fwd_err}); "
            f"returning the -ds branch only.",
            RuntimeWarning,
            stacklevel=3,
        )
    elif bwd_err is not None and fwd_branch is not None:
        warnings.warn(
            f"Bidirectional continuation failed in the -ds direction ({bwd_err}); "
            f"returning the +ds branch only.",
            RuntimeWarning,
            stacklevel=3,
        )

    return _stitch_branches(bwd_branch, fwd_branch, dsmin=dsmin)


def continue_equilibria(
    model: Any,
    param: str,
    *,
    start: Equilibrium | Sequence[float] | np.ndarray | None = None,
    lim: tuple[float | None, float | None] | None = None,
    ds: float = 0.05,
    dsmin: float = 1e-4,
    dsmax: float = 0.2,
    nmx: int = 500,
    bidirectional: bool = True,
    uz: Sequence[float] | None = None,
    coupling: Any = None,
    local_coupling: Any = None,
    use_analytic_jac: bool = True,
    **auto_kwargs: Any,
) -> BifurcationBranch:
    """Continue a 1-parameter equilibrium branch of *model* along *param*.

    Parameters
    ----------
    model : tvb.simulator.models.Model
        TVB neural mass model instance.
    param : str
        Name of the continuous scalar model parameter to vary.
    start : Equilibrium, 1D array-like, or None, optional
        Starting equilibrium state. If ``None``, :func:`find_equilibria` is
        called automatically and the first stable equilibrium (or first
        equilibrium if none are stable) is selected.
    lim : (lo, hi), optional
        Continuation parameter limits ``(rl0, rl1)``. Defaults to the model
        parameter trait's ``domain`` range.
    ds, dsmin, dsmax : float, optional
        Initial, minimum, and maximum pseudo-arclength step sizes.
    nmx : int, optional
        Maximum continuation steps per direction (default ``500``).
    bidirectional : bool, optional
        If ``True`` (default), continue in both ``+ds`` and ``-ds`` directions
        and stitch the two halves into a single continuous branch.
    uz : sequence of float, optional
        User-specified parameter values at which AUTO2000 records ``UZ`` points.
    coupling, local_coupling : float or sequence, optional
        Optional constant coupling values pinned for single-node analysis.
    use_analytic_jac : bool, optional
        Use exact C++ ``Dual<double>`` Jacobians for compiled models (default ``True``).
    **auto_kwargs
        Additional AUTO2000 configuration keys (e.g. ``ilp``, ``isp``, ``npr``,
        ``epsl``, ``epsu``, ``epss``, ``itmx``, ``itnw``).

    Returns
    -------
    BifurcationBranch
        Equilibrium branch (``kind="EP"``) with stability, eigenvalues, and
        detected bifurcation points (``LP``, ``HB``, ``BP``, ``UZ``, ...).
    """
    spec = _extract_model_spec(
        model, coupling=coupling, local_coupling=local_coupling
    )
    _validate_continuation_param(spec, param)

    if isinstance(start, Equilibrium):
        u0 = np.asarray(start.state, dtype=np.float64).ravel()
    elif start is not None:
        u0 = np.asarray(start, dtype=np.float64).ravel()
    else:
        eqs = find_equilibria(
            model, coupling=coupling, local_coupling=local_coupling
        )
        if not eqs:
            raise ValueError(
                f"No equilibrium found for {spec.model_name}; provide an explicit `start` state."
            )
        stable_eqs = [ep for ep in eqs if ep.stable]
        chosen = stable_eqs[0] if stable_eqs else eqs[0]
        u0 = chosen.state

    if u0.size != spec.ndim:
        raise ValueError(
            f"start state length ({u0.size}) != model state dimension ({spec.ndim})."
        )

    p0 = spec.params_dict[param]
    rl0, rl1 = _default_param_lim(model, param, p0) if lim is None else _normalize_lim_pair(lim)

    iuz_list = list(auto_kwargs.pop("iuz", []) or [])
    vuz_list = list(auto_kwargs.pop("vuz", []) or [])
    if uz is not None:
        for val in uz:
            iuz_list.append(0)
            vuz_list.append(float(val))

    base_cfg: dict[str, Any] = {
        "ips": 1,
        "irs": 0,
        "isw": 1,
        "ilp": 1,
        "isp": 2,
        "nmx": int(nmx),
        "npr": int(auto_kwargs.pop("npr", nmx)),
        "dsmin": float(dsmin),
        "dsmax": float(dsmax),
        "rl0": rl0,
        "rl1": rl1,
        "u0": u0,
        "use_analytic_jac": bool(use_analytic_jac),
    }
    if iuz_list:
        base_cfg["iuz"] = iuz_list
        base_cfg["vuz"] = vuz_list
    base_cfg.update(auto_kwargs)

    def _run_dir(step_ds: float) -> dict[str, Any]:
        cfg = dict(base_cfg)
        cfg["ds"] = step_ds
        return _run_model_continuation_single(spec, [param], cfg)

    return _run_bidirectional_or_single(
        _run_dir,
        ds,
        bidirectional,
        kind="EP",
        param_names=(param,),
        state_names=spec.state_names,
        model_name=spec.model_name,
        dsmin=float(dsmin),
    )


def continue_limit_cycles(
    model: Any,
    from_point: SpecialPoint,
    *,
    param: str | None = None,
    lim: tuple[float | None, float | None] | None = None,
    ds: float = 0.05,
    dsmin: float = 1e-4,
    dsmax: float = 0.2,
    nmx: int = 300,
    ntst: int = 50,
    ncol: int = 4,
    stop_period: float | None = None,
    uz: Sequence[float] | None = None,
    coupling: Any = None,
    local_coupling: Any = None,
    use_analytic_jac: bool = True,
    **auto_kwargs: Any,
) -> BifurcationBranch:
    """Continue a 1-parameter branch of periodic orbits (limit cycles).

    Branch-switches automatically from a detected Hopf bifurcation point
    (``HB``, ``ips=2, isw=-1``) or continues directly from an existing limit-cycle
    restart point (``ips=2, isw=1``).

    Parameters
    ----------
    model : tvb.simulator.models.Model
        TVB neural mass model instance.
    from_point : SpecialPoint
        Hopf point (``HB``) or periodic-orbit restart point with AUTO2000
        restart metadata.
    param : str, optional
        Continuation parameter name. Defaults to ``from_point.param_names[0]``.
    lim : (lo, hi), optional
        Parameter bounds ``(rl0, rl1)``. Defaults to trait ``domain``.
    ds, dsmin, dsmax : float, optional
        Initial, minimum, and maximum pseudo-arclength step sizes.
    nmx : int, optional
        Maximum continuation steps (default ``300``).
    ntst, ncol : int, optional
        Collocation mesh intervals and degree per interval (defaults ``50``, ``4``).
    stop_period : float, optional
        If provided, adds a stopping user-zero condition (``iuz=-10, vuz=stop_period``)
        to halt cleanly as the orbit period grows toward a homoclinic orbit.
    uz : sequence of float, optional
        Additional parameter values at which to record ``UZ`` points.
    coupling, local_coupling : float or sequence, optional
        Optional constant coupling values.
    use_analytic_jac : bool, optional
        Use exact C++ ``Dual<double>`` Jacobians for compiled models.
    **auto_kwargs
        Additional AUTO2000 configuration keys.

    Returns
    -------
    BifurcationBranch
        Limit-cycle branch (``kind="LC"``) with upper envelope ``u``, lower
        envelope ``u_min``, ``period``, Floquet multipliers in ``eigenvalues``,
        and detected bifurcations (``LPC``, ``PD``, ``TR``, ``UZ``, ...).
    """
    if not isinstance(from_point, SpecialPoint) or not from_point._restart:
        raise ValueError(
            "from_point must be a SpecialPoint produced by a previous continuation run."
        )

    spec = _extract_model_spec(
        model, coupling=coupling, local_coupling=local_coupling
    )

    if param is None:
        if not from_point.param_names:
            raise ValueError(
                "Could not infer continuation parameter from from_point; pass `param` explicitly."
            )
        param = from_point.param_names[0]
    _validate_continuation_param(spec, param)

    kind = from_point.kind.strip().upper()
    has_mesh = bool(from_point._restart.get("has_mesh", False))
    itp = int(from_point.itp)
    if kind in _CODIM2_POINT_KINDS:
        raise ValueError(
            f"Cannot start limit-cycle continuation from codim-2 SpecialPoint of kind "
            f"{from_point.kind!r}; expected a Hopf point ('HB') or a periodic-orbit "
            f"restart point with mesh data."
        )
    is_hopf = kind == "HB" or (not kind and itp == 3 and not has_mesh)
    if not is_hopf and not has_mesh:
        raise ValueError(
            f"Cannot start limit-cycle continuation from SpecialPoint of kind "
            f"{from_point.kind!r} (itp={itp}, has_mesh={has_mesh}); expected a Hopf "
            f"point ('HB') or a periodic-orbit restart point with mesh data."
        )
    default_isw = -1 if is_hopf else 1
    isw = int(auto_kwargs.pop("isw", default_isw))

    rl0, rl1 = (
        _default_param_lim(model, param, from_point.param1)
        if lim is None
        else _normalize_lim_pair(lim)
    )

    iuz_list = list(auto_kwargs.pop("iuz", []) or [])
    vuz_list = list(auto_kwargs.pop("vuz", []) or [])
    if stop_period is not None:
        if float(stop_period) <= 0.0:
            raise ValueError(f"stop_period must be positive, got {stop_period!r}.")
        iuz_list.append(-10)
        vuz_list.append(float(stop_period))
    if uz is not None:
        for val in uz:
            iuz_list.append(0)
            vuz_list.append(float(val))

    restart_copy = dict(from_point._restart)
    irs = int(restart_copy.get("lab", from_point.lab) or 1)
    restart_copy["lab"] = irs

    cfg: dict[str, Any] = {
        "ips": 2,
        "irs": irs,
        "isw": isw,
        "ilp": 1,
        "isp": 2,
        "nmx": int(nmx),
        "npr": int(auto_kwargs.pop("npr", nmx)),
        "ntst": int(ntst),
        "ncol": int(ncol),
        "ds": float(ds),
        "dsmin": float(dsmin),
        "dsmax": float(dsmax),
        "rl0": rl0,
        "rl1": rl1,
        "restart_sp": restart_copy,
        "use_analytic_jac": bool(use_analytic_jac),
    }
    if iuz_list:
        cfg["iuz"] = iuz_list
        cfg["vuz"] = vuz_list
    cfg.update(auto_kwargs)

    raw = _run_model_continuation_single(spec, [param], cfg)
    return _convert_continuation_result(
        raw,
        kind="LC",
        param_names=(param,),
        state_names=spec.state_names,
        model_name=spec.model_name,
    )


def _infer_codim2_mode(from_point: SpecialPoint) -> tuple[int, int, str, list[int] | None]:
    """Infer ``(ips, isw, branch_kind, icp_override)`` for 2-parameter continuation."""
    kind = from_point.kind.strip().upper()
    has_mesh = bool(from_point._restart.get("has_mesh", False))
    itp = int(from_point.itp)

    if kind in _CODIM2_POINT_KINDS:
        raise ValueError(
            f"Cannot start 2-parameter continuation from codim-2 SpecialPoint of kind "
            f"{from_point.kind!r}. Expected a codim-1 bifurcation point "
            f"(LP, HB, BP, LPC, BPC, PD, TR) or a periodic-orbit point with mesh data."
        )

    if kind == "LP" or (not kind and not has_mesh and itp == 2):
        return 1, 2, "LP2", None
    if kind == "HB" or (not kind and not has_mesh and itp == 3):
        return 1, 2, "HB2", None
    if kind == "BP" or (not kind and not has_mesh and itp == 1):
        return 1, 2, "LP2", None
    if kind == "LPC" or (not kind and has_mesh and itp == 5):
        return 2, 2, "LPC2", None
    if kind == "BPC" or (not kind and has_mesh and itp == 6):
        return 2, 2, "BPC2", None
    if kind == "PD" or (not kind and has_mesh and itp == 7):
        return 2, 2, "PD2", None
    if kind == "TR" or (not kind and has_mesh and itp == 8):
        return 2, 2, "TR2", None
    if has_mesh:
        # Large-period limit cycle (e.g. UZ from stop_period) -> fixed-period HOM2
        return 2, 1, "HOM2", [0, 1]

    raise ValueError(
        f"Cannot start 2-parameter continuation from SpecialPoint of kind {from_point.kind!r} "
        f"(itp={from_point.itp}, has_mesh={has_mesh}). Expected LP, HB, BP, LPC, BPC, PD, TR, "
        f"or a periodic-orbit UZ/EP point with mesh data."
    )


def _swap_restart_params(restart: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a ``SpecialPoint._restart`` dict and swap parameter slots 0 and 1."""
    rc = copy.deepcopy(restart)
    if "par" in rc and rc["par"] is not None:
        par = np.array(rc["par"], dtype=np.float64, copy=True)
        if par.size >= 2:
            par[0], par[1] = par[1], par[0]
        rc["par"] = par
    if "par1" in rc and "par2" in rc:
        rc["par1"], rc["par2"] = rc["par2"], rc["par1"]
    return rc


def _swap_branch_params(branch: BifurcationBranch) -> BifurcationBranch:
    """Swap ``param1`` and ``param2`` on a 2D branch and its special points."""
    assert branch.param2 is not None and len(branch.param_names) >= 2
    swapped_names = (branch.param_names[1], branch.param_names[0])
    swapped_sps = [
        SpecialPoint(
            lab=sp.lab,
            itp=sp.itp,
            kind=sp.kind,
            param1=float(sp.param2 if sp.param2 is not None else 0.0),
            param2=float(sp.param1),
            period=sp.period,
            state=sp.state.copy(),
            param_names=swapped_names,
            state_names=sp.state_names,
            _restart=_swap_restart_params(sp._restart),
        )
        for sp in branch.special_points_list
    ]
    return BifurcationBranch(
        kind=branch.kind,
        param_names=swapped_names,
        state_names=branch.state_names,
        param1=branch.param2.copy(),
        param2=branch.param1.copy(),
        period=None if branch.period is None else branch.period.copy(),
        u=branch.u.copy(),
        u_min=None if branch.u_min is None else branch.u_min.copy(),
        stable=branch.stable.copy(),
        n_unstable=branch.n_unstable.copy(),
        eigenvalues=list(branch.eigenvalues),
        special_points_list=swapped_sps,
        model_name=branch.model_name,
    )


def continue_codim2(
    model: Any,
    from_point: SpecialPoint,
    params: tuple[str, str],
    *,
    lim: (
        tuple[float | None, float | None]
        | tuple[tuple[float | None, float | None], tuple[float | None, float | None]]
        | None
    ) = None,
    ds: float = 0.05,
    dsmin: float = 1e-4,
    dsmax: float = 0.2,
    nmx: int = 300,
    ntst: int = 50,
    ncol: int = 4,
    bidirectional: bool = True,
    coupling: Any = None,
    local_coupling: Any = None,
    use_analytic_jac: bool = True,
    **auto_kwargs: Any,
) -> BifurcationBranch:
    """Continue a 2-parameter bifurcation curve (``LP``, ``HB``, ``LPC``, ``PD``, ``TR``, ``HOM``).

    Detects codimension-2 points (``CP``, ``BT``, ``GH``, ``ZH``, ``HH``)
    automatically along 2D ``LP2`` and ``HB2`` curves.

    Parameters
    ----------
    model : tvb.simulator.models.Model
        TVB neural mass model instance.
    from_point : SpecialPoint
        Codim-1 bifurcation point (``LP``, ``HB``, ``LPC``, ``PD``, ``TR``) or
        a large-period limit-cycle point (for ``HOM2``).
    params : (str, str)
        Pair of distinct continuous model parameter names ``(p1, p2)``.
    lim : (lo1, hi1) or ((lo1, hi1), (lo2, hi2)), optional
        Limits on ``p1`` (and optionally ``p2`` via AUTO2000 stopping functions).
        Defaults to ``p1``'s trait ``domain``.
    ds, dsmin, dsmax : float, optional
        Pseudo-arclength step sizes.
    nmx : int, optional
        Maximum steps per direction (default ``300``).
    ntst, ncol : int, optional
        Collocation mesh settings for 2D periodic-orbit bifurcation curves.
    bidirectional : bool, optional
        Continue in both ``+ds`` and ``-ds`` directions and stitch (default ``True``).
    coupling, local_coupling : float or sequence, optional
        Optional constant coupling values.
    use_analytic_jac : bool, optional
        Use exact C++ ``Dual<double>`` Jacobians for compiled models.
    **auto_kwargs
        Additional AUTO2000 configuration keys.

    Returns
    -------
    BifurcationBranch
        Two-parameter branch (``kind`` in ``{"LP2", "HB2", "LPC2", "BPC2", "PD2", "TR2", "HOM2"}``)
        with ``param1``, ``param2``, and detected codim-2 special points.
    """
    if not isinstance(from_point, SpecialPoint) or not from_point._restart:
        raise ValueError(
            "from_point must be a SpecialPoint produced by a previous continuation run."
        )
    if len(params) != 2:
        raise ValueError(f"params must be a 2-tuple (p1, p2), got {params!r}.")
    p1, p2 = str(params[0]), str(params[1])
    if p1 == p2:
        raise ValueError(f"2-parameter continuation requires two distinct parameters, got {params!r}.")

    spec = _extract_model_spec(
        model, coupling=coupling, local_coupling=local_coupling
    )
    _validate_continuation_param(spec, p1)
    _validate_continuation_param(spec, p2)

    ips, isw, branch_kind, icp_override = _infer_codim2_mode(from_point)

    # Align AUTO par[0] with the parameter that generated from_point when needed.
    swapped = False
    active_params = [p1, p2]
    if from_point.param_names:
        if from_point.param_names[0] not in (p1, p2):
            raise ValueError(
                f"from_point was continued along {from_point.param_names[0]!r}, which is "
                f"not in params={(p1, p2)!r}. One of params must match the continuation "
                f"parameter of from_point."
            )
        if from_point.param_names[0] == p2:
            active_params = [p2, p1]
            swapped = True

    # Parse 1D or 2D limits (accepting any 2-element Sequence / 1D ndarray or None per slot)
    lim1: tuple[float, float] | None = None
    lim2: tuple[float, float] | None = None
    if lim is not None:
        if not (isinstance(lim, (Sequence, np.ndarray)) and not isinstance(lim, (str, bytes))) or len(lim) != 2:
            raise ValueError(
                f"lim must be a 1D (lo, hi) pair or 2D ((lo1, hi1), (lo2, hi2)) pair, got {lim!r}."
            )
        slot0, slot1 = lim[0], lim[1]
        if _is_lim_pair_like(slot0) or _is_lim_pair_like(slot1):
            lim1 = None if slot0 is None else _normalize_lim_pair(slot0)
            lim2 = None if slot1 is None else _normalize_lim_pair(slot1)
        else:
            lim1 = _normalize_lim_pair(lim)

    if swapped:
        auto_lim0 = (
            lim2
            if lim2 is not None
            else _default_param_lim(model, active_params[0], from_point.param1)
        )
        auto_lim1 = lim1
    else:
        auto_lim0 = (
            lim1
            if lim1 is not None
            else _default_param_lim(model, active_params[0], from_point.param1)
        )
        auto_lim1 = lim2

    iuz_list = list(auto_kwargs.pop("iuz", []) or [])
    vuz_list = list(auto_kwargs.pop("vuz", []) or [])
    if auto_lim1 is not None:
        lo2, hi2 = auto_lim1
        if abs(lo2) < _AUTO_INF * 0.5:
            iuz_list.append(-1)
            vuz_list.append(lo2)
        if abs(hi2) < _AUTO_INF * 0.5:
            iuz_list.append(-1)
            vuz_list.append(hi2)

    restart_copy = dict(from_point._restart)
    irs = int(restart_copy.get("lab", from_point.lab) or 1)
    restart_copy["lab"] = irs

    base_cfg: dict[str, Any] = {
        "ips": ips,
        "irs": irs,
        "isw": int(auto_kwargs.pop("isw", isw)),
        "ilp": 1,
        "isp": 2,
        "nmx": int(nmx),
        "npr": int(auto_kwargs.pop("npr", nmx)),
        "ntst": int(ntst),
        "ncol": int(ncol),
        "dsmin": float(dsmin),
        "dsmax": float(dsmax),
        "rl0": auto_lim0[0],
        "rl1": auto_lim0[1],
        "restart_sp": restart_copy,
        "use_analytic_jac": bool(use_analytic_jac),
    }
    if icp_override is not None and "icp" not in auto_kwargs:
        base_cfg["icp"] = list(icp_override)
    if iuz_list:
        base_cfg["iuz"] = iuz_list
        base_cfg["vuz"] = vuz_list
    base_cfg.update(auto_kwargs)

    def _run_dir(step_ds: float) -> dict[str, Any]:
        cfg = dict(base_cfg)
        cfg["ds"] = step_ds
        return _run_model_continuation_single(spec, active_params, cfg)

    branch = _run_bidirectional_or_single(
        _run_dir,
        ds,
        bidirectional,
        kind=branch_kind,
        param_names=(active_params[0], active_params[1]),
        state_names=spec.state_names,
        model_name=spec.model_name,
        dsmin=float(dsmin),
    )
    if swapped:
        branch = _swap_branch_params(branch)
    return branch


def continue_custom(
    ndim: int,
    func: Callable[[np.ndarray, np.ndarray], Sequence[float] | np.ndarray],
    start_u: Sequence[float] | np.ndarray | None,
    start_params: float | Sequence[float] | Mapping[str, float],
    *,
    lim: tuple[float | None, float | None] = (-_AUTO_INF, _AUTO_INF),
    jac: Callable[..., Any] | None = None,
    param_names: Sequence[str] | None = None,
    state_names: Sequence[str] | None = None,
    bidirectional: bool = False,
    **auto_kwargs: Any,
) -> BifurcationBranch:
    """Run AUTO2000 continuation on an arbitrary Python ODE ``func(u, par) -> f``.

    Parameters
    ----------
    ndim : int
        State-space dimension.
    func : callable
        Vector field ``func(u, par) -> f``, where ``u`` has shape ``(ndim,)``
        and ``par`` is the AUTO2000 parameter vector (with ``par[0]``,
        ``par[1]``, ... initialized from *start_params*).
    start_u : 1D array-like or None
        Initial state vector of length *ndim* (may be ``None`` when restarting
        from a ``restart_sp`` / ``SpecialPoint`` passed in *auto_kwargs*).
    start_params : float, sequence of float, or dict[str, float]
        Initial parameter value(s) placed into ``par[0], par[1], ...``.
    lim : (lo, hi), optional
        Continuation bounds ``(rl0, rl1)`` on the primary active parameter.
    jac : callable, optional
        Optional Jacobian callback ``jac(u, par) -> (dfdu, dfdp)`` or
        ``(f, dfdu, dfdp)``.
    param_names : sequence of str, optional
        Names for the active continuation parameter(s).
    state_names : sequence of str, optional
        Names for the state variables (default ``("u0", "u1", ...)``).
    bidirectional : bool, optional
        If ``True``, run both ``+ds`` and ``-ds`` and stitch (default ``False``).
    **auto_kwargs
        Additional AUTO2000 configuration keys (``ips``, ``isw``, ``irs``,
        ``ds``, ``dsmin``, ``dsmax``, ``nmx``, ``ntst``, ``ncol``, ``icp``,
        ``iuz``, ``vuz``, ``restart_sp``, ...).

    Returns
    -------
    BifurcationBranch
        Continuation branch with stability, eigenvalues, and special points.
    """
    ndim_i = int(ndim)
    if ndim_i <= 0:
        raise ValueError(f"ndim must be > 0, got {ndim!r}.")

    inferred_pnames: tuple[str, ...]
    par0 = np.zeros(_AUTO_NPARX, dtype=np.float64)
    if isinstance(start_params, Mapping):
        inferred_pnames = tuple(str(k) for k in start_params.keys())
        for idx, val in enumerate(start_params.values()):
            if idx < _AUTO_NPARX:
                par0[idx] = float(val)
    elif isinstance(start_params, (int, float, np.number)):
        par0[0] = float(start_params)
        inferred_pnames = ("p0",)
    else:
        pseq = np.asarray(start_params, dtype=np.float64).ravel()
        n_copy = min(_AUTO_NPARX, pseq.size)
        par0[:n_copy] = pseq[:n_copy]
        inferred_pnames = tuple(f"p{i}" for i in range(max(1, n_copy)))

    s_names = (
        tuple(str(s) for s in state_names)
        if state_names is not None
        else tuple(f"u{i}" for i in range(ndim_i))
    )
    if len(s_names) != ndim_i:
        raise ValueError(
            f"state_names length ({len(s_names)}) != ndim ({ndim_i})."
        )

    rl0, rl1 = _normalize_lim_pair(lim)

    cfg = dict(auto_kwargs)
    restart_sp_orig = cfg.get("restart_sp")
    restart_kind = ""
    restart_itp = 0
    if isinstance(restart_sp_orig, SpecialPoint):
        restart_kind = restart_sp_orig.kind.strip().upper()
        restart_itp = int(restart_sp_orig.itp)
        rsp = dict(restart_sp_orig._restart)
        irs = int(rsp.get("lab", restart_sp_orig.lab) or 1)
        rsp["lab"] = irs
        cfg["restart_sp"] = rsp
        cfg.setdefault("irs", irs)
    elif isinstance(restart_sp_orig, Mapping):
        restart_kind = str(restart_sp_orig.get("ty", "")).strip().upper()
        restart_itp = int(restart_sp_orig.get("itp", 0))

    if start_u is not None and "u0" not in cfg:
        u0 = np.asarray(start_u, dtype=np.float64).ravel()
        if u0.size != ndim_i:
            raise ValueError(f"start_u length ({u0.size}) != ndim ({ndim_i}).")
        cfg["u0"] = u0

    cfg.setdefault("par0", par0)
    cfg.setdefault("rl0", rl0)
    cfg.setdefault("rl1", rl1)
    ds = float(cfg.pop("ds", 0.05))
    ips = int(cfg.get("ips", 1))
    isw = int(cfg.get("isw", 1))
    icp = cfg.get("icp")
    is_2d = abs(isw) == 2 or (
        ips == 2 and icp is not None and len(icp) >= 2 and int(icp[1]) != 10
    )

    if is_2d:
        if ips == 2:
            if restart_kind in ("LPC", "BPC", "PD", "TR"):
                kind = f"{restart_kind}2"
            else:
                kind = "HOM2" if isw == 1 else "LPC2"
        else:
            if restart_kind == "HB" or (not restart_kind and restart_itp == 3):
                kind = "HB2"
            else:
                kind = "LP2"
        p_names = (
            tuple(str(p) for p in param_names)
            if param_names is not None
            else (
                inferred_pnames[:2]
                if len(inferred_pnames) >= 2
                else (inferred_pnames[0], "p1")
            )
        )
    else:
        kind = "LC" if ips == 2 else "EP"
        p_names = (
            tuple(str(p) for p in param_names)
            if param_names is not None
            else (inferred_pnames[0],)
        )

    def _run_dir(step_ds: float) -> dict[str, Any]:
        run_cfg = dict(cfg)
        run_cfg["ds"] = step_ds
        return bif_ext.continue_custom(ndim_i, func, run_cfg, jac=jac)

    return _run_bidirectional_or_single(
        _run_dir,
        ds,
        bidirectional,
        kind=kind,
        param_names=p_names,
        state_names=s_names,
        model_name="custom",
        dsmin=float(cfg.get("dsmin", 1e-4)),
    )


__all__ = [
    "find_equilibria",
    "continue_equilibria",
    "continue_limit_cycles",
    "continue_codim2",
    "continue_custom",
]
