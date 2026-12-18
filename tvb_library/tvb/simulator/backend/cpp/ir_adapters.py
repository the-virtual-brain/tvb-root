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

"""Layer 4 typed IR adapters for ``cpp`` v2 (Milestones M1–M3b).

Translates configured classic :class:`tvb.simulator.simulator.Simulator`
(regional and surface) and mosaic :class:`tvb.simulator.mosaic.network.NetworkSet`
instances into typed Layer 1 ``_cpp.ir`` specifications, compiles them
via Layer 2, and executes them via Layer 3 :class:`_cpp.ir.IrRunner`
and :class:`_cpp.ir.SweepRunner`.
"""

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
try:
    from tvb.simulator.backend.cpp._cpp import balloon_windkessel_nominal_params, ir
    _HAS_CPP_IR = True
except ImportError:
    _HAS_CPP_IR = False
    class _MissingIr:
        def __getattr__(self, name: str):
            raise RuntimeError(
                "tvb.simulator.backend.cpp._cpp is required for C++ IR execution "
                f"(accessed '_cpp.ir.{name}'), which is not available in this Python environment "
                "(requires Python >= 3.11 with the C++ extension built)."
            )

    def balloon_windkessel_nominal_params(*args, **kwargs):
        raise RuntimeError(
            "tvb.simulator.backend.cpp._cpp is required for C++ IR execution "
            "(accessed 'balloon_windkessel_nominal_params'), which is not available in this Python environment "
            "(requires Python >= 3.11 with the C++ extension built)."
        )

    ir = _MissingIr()
TvbGpuAvailableWarning = (
    getattr(ir, "TvbGpuAvailableWarning", None) if _HAS_CPP_IR else None
)
if TvbGpuAvailableWarning is None:
    class TvbGpuAvailableWarning(UserWarning):
        """Warning raised when running CPU sweeps while a hardware GPU is available."""
from tvb.simulator.backend.mosaic_common import (
    _CFUN_PARAM_ATTRS,
    _NAMED_PARAM_ALIASES,
    _is_classic_simulator,
    _is_mosaic_simulator,
    _resolve_sweep_steps,
    _validate_multi_dt,
)

__all__ = [
    "_pack_model_params",
    "pack_model_params",
    "eval_model_dfun",
    "_extract_voi_specs",
    "_pack_classic_coupling",
    "_lower_equation",
    "_lower_noise",
    "resolve_classic_profile",
    "resolve_classic_coupling_schedule",
    "check_classic_cpp_support",
    "lower_classic_simulator",
    "run_classic_slice",
    "stream_classic_slice",
    "stream_classic_simulator",
    "run_classic_simulator",
    "lower_mosaic_network",
    "run_mosaic_slice",
    "classify_sweep_override",
    "lower_sweep_overrides",
    "run_ir_sweep",
    "run_ir_sweep_result",
    "TvbGpuAvailableWarning",
]


_F32_MAX = float(np.finfo(np.float32).max)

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

# Exact slot mapping for all 17 tvb.datatypes.equations classes derived from C++ IR.
_EQUATION_PARAM_TABLE = (
    {
        eq.name: (eq.name, tuple(eq.param_names), tuple(eq.param_defaults))
        for eq in ir.list_equations()
    }
    if _HAS_CPP_IR
    else {}
)

# Nominal Balloon-Windkessel parameter attributes derived from C++ defaults.
_BW_PARAM_DEFAULTS = (
    tuple(balloon_windkessel_nominal_params().items())
    if _HAS_CPP_IR
    else ()
)

_CLASSIC_STOCK_MONITOR_KIND_NAMES = (
    "TemporalAverage",
    "AfferentCouplingTemporalAverage",
    "GlobalAverage",
    "SpatialAverage",
)

_BOLD_MONITOR_KIND_NAMES = (
    "Bold",
    "BoldRegionROI",
)

_PROJECTION_MONITOR_KIND_NAMES = (
    "Projection",
    "EEG",
    "MEG",
    "iEEG",
)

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


# Stock separable analytic temporal equations evaluated on-the-fly in C++ (O(1) memory).
_ANALYTIC_STIM_EQUATION_NAMES = frozenset(
    {
        "Linear",
        "Sinusoid",
        "Cosine",
        "PulseTrain",
        "Alpha",
        "GeneralizedSigmoid",
        "Gaussian",
        "DoubleGaussian",
        "Sigmoid",
    }
)


def _coupling_kind_none():
    """Return ``ir.CouplingKind.None`` without colliding with Python's ``None`` keyword."""
    for attr in ("None", "None_", "Passthrough"):
        val = getattr(ir.CouplingKind, attr, None)
        if val is not None:
            return val
    raise AttributeError("ir.CouplingKind does not define a None/Passthrough value")


def _noise_kind_disabled():
    """Return ``ir.NoiseKind.Disabled`` (with fallback to ``None``)."""
    for attr in ("Disabled", "None", "None_"):
        val = getattr(ir.NoiseKind, attr, None)
        if val is not None:
            return val
    raise AttributeError("ir.NoiseKind does not define Disabled/None")


def _rng_kind_disabled():
    """Return ``ir.RngKind.Disabled`` (with fallback to ``None``)."""
    for attr in ("Disabled", "None", "None_"):
        val = getattr(ir.RngKind, attr, None)
        if val is not None:
            return val
    raise AttributeError("ir.RngKind does not define Disabled/None")


def _classic_stock_monitor_kinds():
    """Return the set of ``ir.MonitorKind`` values backed by ``WindowAvgMon``."""
    kinds = set()
    for name in _CLASSIC_STOCK_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


def _bold_monitor_kinds():
    """Return the set of ``ir.MonitorKind`` values backed by ``HrfBoldMon``."""
    kinds = set()
    for name in _BOLD_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


def _projection_monitor_kinds():
    """Return the set of ``ir.MonitorKind`` values backed by ``ProjectionMon``."""
    kinds = set()
    for name in _PROJECTION_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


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


def _is_stock_analytic_temporal_equation(eq) -> bool:
    """Return ``True`` iff *eq* is an unmodified stock separable analytic stimulus equation."""
    if eq is None:
        return False
    eq_cls = type(eq)
    if eq_cls.__name__ not in _ANALYTIC_STIM_EQUATION_NAMES:
        return False
    if not eq_cls.__module__.startswith("tvb.datatypes.equations"):
        return False
    if "evaluate" in vars(eq):
        return False
    return True


def _extract_mt_state(random_stream) -> ir.NumPyMT19937State:
    """Convert a ``numpy.random.RandomState`` into ``ir.NumPyMT19937State``."""
    algo, key, pos, has_gauss, cached_gauss = random_stream.get_state()
    if algo != "MT19937":
        raise ValueError(
            f"Unsupported RandomState algorithm {algo!r}; expected 'MT19937'."
        )
    hg = int(has_gauss)
    # R4-M5: NumPy ignores cached_gauss whenever has_gauss == 0; canonicalize
    # inactive slots to 0.0 so legal MT states (e.g. cached_gauss=NaN when
    # has_gauss==0) interoperate cleanly with strict C++ validation.
    cg = 0.0 if hg == 0 else float(cached_gauss)
    return ir.NumPyMT19937State(
        key=np.ascontiguousarray(key, dtype=np.uint32),
        pos=int(pos),
        has_gauss=hg,
        cached_gauss=cg,
    )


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


def _validate_classic_equation_params(eq, *, label: str) -> Optional[str]:
    """Validate classic equation parameter keys and reject degenerate limits.

    Returns an error reason string if classic Python and C++ would diverge
    (e.g. missing key raising KeyError in Python or NaN-producing division by
    zero where C++ returns a finite limit), or ``None`` if valid.
    """
    from tvb.datatypes import equations as tvb_eq

    if eq is None or isinstance(eq, ir.EquationSpec):
        return None
    eq_cls = type(eq)
    eq_name = eq_cls.__name__
    entry = _EQUATION_PARAM_TABLE.get(eq_name)
    if entry is None:
        return f"Unsupported {label} equation class {eq_name!r}"
    stock_eq_cls = getattr(tvb_eq, eq_name, None)
    if stock_eq_cls is None or eq_cls is not stock_eq_cls:
        return (
            f"Unsupported custom/subclassed {label} equation class "
            f"{eq_cls.__module__}.{eq_name}"
        )
    if "evaluate" in getattr(eq, "__dict__", {}):
        return (
            f"Unsupported {label} equation {eq_name} with instance-overridden evaluate()"
        )
    _, param_names, _ = entry
    eq_params = getattr(eq, "parameters", None)
    if not isinstance(eq_params, dict):
        return f"{label} equation {eq_name}.parameters is not a dict"
    missing = [p for p in param_names if p not in eq_params]
    if missing:
        return f"{label} equation {eq_name}.parameters is missing key(s) {missing}"
    if isinstance(eq, tvb_eq.FirstOrderVolterra):
        for k in ("k_1", "V_0"):
            if k not in eq_params:
                return f"{label} FirstOrderVolterra.parameters is missing key {k!r}"
    try:
        vals = {p: float(np.asarray(eq_params[p]).ravel()[0]) for p in param_names}
    except (ValueError, TypeError, IndexError) as exc:
        return f"{label} equation {eq_name} has non-scalar/non-numeric parameter: {exc}"
    if eq_name == "Alpha" and math.isclose(vals["alpha"], vals["beta"], rel_tol=0.0, abs_tol=0.0):
        return f"{label} Alpha equation has degenerate alpha == beta"
    if eq_name in ("Gaussian", "Sigmoid", "GeneralizedSigmoid") and math.isclose(
        vals["sigma"], 0.0, rel_tol=0.0, abs_tol=0.0
    ):
        return f"{label} {eq_name} equation has degenerate sigma == 0"
    if eq_name == "DoubleGaussian" and (
        math.isclose(vals["sigma_1"], 0.0, rel_tol=0.0, abs_tol=0.0)
        or math.isclose(vals["sigma_2"], 0.0, rel_tol=0.0, abs_tol=0.0)
    ):
        return f"{label} DoubleGaussian equation has degenerate sigma_1 == 0 or sigma_2 == 0"
    if eq_name == "RescaleInterval" and math.isclose(vals["oldMin"], vals["oldMax"], rel_tol=0.0, abs_tol=0.0):
        return f"{label} RescaleInterval equation has degenerate oldMin == oldMax"
    if eq_name == "PulseTrain" and vals["T"] <= 0.0:
        return f"{label} PulseTrain equation has degenerate T <= 0"
    return None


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
            not eq_cls.__module__.startswith("tvb.datatypes.equations")
            or getattr(eq_cls, "evaluate", None) is not tvb_equations.Equation.evaluate
            or "evaluate" in vars(t_eq)
        ):
            return (
                f"Stimulus temporal equation {eq_cls.__name__} uses custom or "
                "non-stock evaluation; deferring to Python"
            )
    return None


def _lower_equation(eq) -> ir.EquationSpec:
    """Lower a ``tvb.datatypes.equations`` instance to a typed ``ir.EquationSpec``."""
    if isinstance(eq, ir.EquationSpec):
        return eq
    if eq is None:
        return ir.EquationSpec(
            kind=ir.EquationKind.Linear,
            params=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )

    from tvb.datatypes import equations as tvb_eq

    eq_cls = type(eq)
    eq_name = eq_cls.__name__
    entry = _EQUATION_PARAM_TABLE.get(eq_name)
    if entry is None:
        raise NotImplementedError(
            f"Unsupported equation class {eq_name!r} for TVB C++ IR."
        )
    stock_eq_cls = getattr(tvb_eq, eq_name, None)
    if stock_eq_cls is None or eq_cls is not stock_eq_cls:
        raise NotImplementedError(
            f"Custom equation class {eq_cls.__module__}.{eq_name} shadows stock "
            f"tvb.datatypes.equations.{eq_name} and is not supported by TVB C++ IR."
        )
    if "evaluate" in getattr(eq, "__dict__", {}):
        raise NotImplementedError(
            f"Equation {eq_name} has an instance-overridden evaluate() and cannot be lowered analytically."
        )
    stock_expr = getattr(stock_eq_cls, "equation", None)
    stock_expr_default = getattr(stock_expr, "default", stock_expr)
    eq_expr = getattr(eq, "equation", None)
    if (
        isinstance(stock_expr_default, str)
        and isinstance(eq_expr, str)
        and eq_expr != stock_expr_default
    ):
        raise NotImplementedError(
            f"Equation {eq_name} has custom equation string {eq_expr!r} != stock {stock_expr_default!r}."
        )
    kind_name, param_names, defaults = entry
    eq_params = getattr(eq, "parameters", None) or {}
    packed = [0.0] * 8
    for idx, (pname, default_val) in enumerate(zip(param_names, defaults)):
        raw = eq_params.get(pname, default_val)
        arr = np.asarray(raw)
        if arr.size != 1:
            raise ValueError(
                f"Equation {eq_name}.{pname} must be scalar, got shape {arr.shape}."
            )
        fval = float(arr.ravel()[0])
        if not math.isfinite(fval):
            raise ValueError(
                f"Equation {eq_name}.{pname} must be finite, got {fval!r}."
            )
        packed[idx] = fval
    return ir.EquationSpec(
        kind=getattr(ir.EquationKind, kind_name),
        params=packed,
    )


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
    if arr_f64.size == 0:
        raise ValueError("noise.nsig must be non-empty.")
    if not np.all(np.isfinite(arr_f64)):
        raise ValueError("noise.nsig entries must be finite.")
    if np.any(arr_f64 < 0.0):
        raise ValueError("noise.nsig entries must be >= 0.")
    arr = arr_f64.astype(np.float32, copy=False)

    if arr.ndim == 0 or arr.size == 1:
        val = float(arr.ravel()[0])
        return np.full(target_shape, val, dtype=np.float32)

    mask_bool = None
    if state_variable_mask is not None:
        mb = np.asarray(state_variable_mask, dtype=bool).ravel()
        if mb.size == int(n_svar) and not np.all(mb):
            mask_bool = mb

    if mask_bool is not None:
        n_int = int(mask_bool.sum())
        if (not classic_broadcast and arr.shape[0] == n_int) or (
            classic_broadcast and arr.ndim == 3 and arr.shape[0] == n_int
        ):
            sub = _broadcast_nsig_array(
                arr, n_int, n_nodes, n_modes, None, classic_broadcast=classic_broadcast
            )
            full = np.zeros(target_shape, dtype=np.float32)
            full[mask_bool, :, :] = sub
            return np.ascontiguousarray(full, dtype=np.float32)

    if not classic_broadcast:
        if arr.ndim == 1:
            if arr.shape == (n_svar,):
                arr = arr.reshape((n_svar, 1, 1))
            elif arr.shape == (n_nodes,):
                arr = arr.reshape((1, n_nodes, 1))
            elif arr.shape == (n_modes,):
                arr = arr.reshape((1, 1, n_modes))
        elif arr.ndim == 2:
            if arr.shape == (n_svar, n_nodes):
                arr = arr.reshape((n_svar, n_nodes, 1))
            elif arr.shape == (n_svar, 1):
                arr = arr.reshape((n_svar, 1, 1))
            elif arr.shape == (1, n_nodes):
                arr = arr.reshape((1, n_nodes, 1))
            elif arr.shape == (n_nodes, n_modes):
                arr = arr.reshape((1, n_nodes, n_modes))

    try:
        out = np.broadcast_to(arr, target_shape).copy()
    except ValueError as exc:
        raise ValueError(
            f"Incompatible noise.nsig shape {np.asarray(nsig_raw).shape} "
            f"for target shape {target_shape}."
        ) from exc
    return np.ascontiguousarray(out, dtype=np.float32)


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
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )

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
        raise NotImplementedError(
            f"Unsupported noise class {type(noise).__name__} for TVB C++ IR."
        )

    nsig_full = _broadcast_nsig_array(
        noise.nsig,
        int(n_svar),
        int(n_nodes),
        int(n_modes),
        state_variable_mask=state_variable_mask,
        classic_broadcast=classic_broadcast,
    )
    spec.nsig = nsig_full.ravel()

    ntau_arr = np.asarray(getattr(noise, "ntau", 0.0), dtype=np.float64).ravel()
    if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
        raise ValueError(f"noise.ntau must be a finite scalar >= 0, got {getattr(noise, 'ntau', None)!r}.")
    ntau = float(ntau_arr[0])
    spec.ntau = ntau
    spec.seed = int(getattr(noise, "noise_seed", 42))

    if rng_mode == "numpy":
        spec.rng_kind = ir.RngKind.NumPyMT19937
        rs = getattr(noise, "random_stream", None)
        if rs is not None:
            spec.mt_state = _extract_mt_state(rs)
            spec.has_mt_state = True
        else:
            spec.has_mt_state = False
    else:
        spec.rng_kind = ir.RngKind.Philox4x32
        spec.has_mt_state = False

    if ntau > 0.0:
        eta = getattr(noise, "_eta", None)
        if eta is not None:
            spec.init_eta = np.ascontiguousarray(eta, dtype=np.float64).ravel()

    return spec


def _broadcast_obs_eta(eta_arr: np.ndarray, n_sensors: int, n_voi: int) -> np.ndarray:
    """Validate and broadcast coloured ``obsnoise._eta`` to ``(n_sensors, n_voi)``."""
    if eta_arr.shape == (n_sensors, n_voi):
        return np.ascontiguousarray(eta_arr, dtype=np.float64)
    if (
        eta_arr.shape in ((n_sensors, 1), (1, n_voi), (1, 1))
        or (n_voi == 1 and eta_arr.shape == (n_sensors,))
    ):
        src = eta_arr.reshape((n_sensors, 1)) if eta_arr.ndim == 1 else eta_arr
        return np.ascontiguousarray(
            np.broadcast_to(src, (n_sensors, n_voi)).copy(),
            dtype=np.float64,
        )
    raise ValueError(
        f"Coloured obsnoise._eta shape {tuple(eta_arr.shape)} incompatible with "
        f"({n_sensors}, {n_voi})."
    )


def _lower_obsnoise(
    obsnoise,
    n_voi: int,
    n_sensors: int,
    *,
    profile: ir.ScientificProfile,
    rng_mode: str = "numpy",
) -> ir.NoiseSpec:
    """Lower a ``Projection``/``EEG``/``MEG``/``iEEG`` ``obsnoise`` instance."""
    spec = ir.NoiseSpec()
    if obsnoise is None:
        spec.kind = _noise_kind_disabled()
        spec.rng_kind = _rng_kind_disabled()
        return spec

    if isinstance(obsnoise, ir.NoiseSpec):
        return obsnoise

    if rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )

    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import noise as tvb_noise

    if profile == ir.ScientificProfile.ClassicCompat:
        # Classic Projection.sample() adds obsnoise.generate(shape=sample.shape)
        # directly without multiplying by obsnoise.gfun(); leaving nsig empty
        # signals ProjectionMon to use unit gain g = 1.0.
        spec.kind = ir.NoiseKind.Additive
        spec.nsig = np.zeros(0, dtype=np.float32)
    else:
        if isinstance(obsnoise, tvb_noise.Multiplicative):
            eq = getattr(obsnoise, "b", None)
            if isinstance(eq, tvb_eq.HRFKernelEquation):
                raise NotImplementedError(
                    f"HRFKernelEquation {type(eq).__name__!r} cannot be used as pointwise "
                    "Multiplicative.b observation noise equation."
                )
            spec.kind = ir.NoiseKind.Multiplicative
            spec.mul_equation = _lower_equation(eq)
        elif isinstance(obsnoise, tvb_noise.Additive):
            spec.kind = ir.NoiseKind.Additive
        else:
            raise NotImplementedError(
                f"Unsupported obsnoise class {type(obsnoise).__name__} for TVB C++ IR."
            )
        nsig_raw = getattr(obsnoise, "nsig", None)
        if nsig_raw is None:
            spec.nsig = np.zeros(0, dtype=np.float32)
        else:
            arr_f64 = np.asarray(nsig_raw, dtype=np.float64)
            if arr_f64.size == 0 or not np.all(np.isfinite(arr_f64)) or np.any(arr_f64 < 0.0):
                raise ValueError("obsnoise.nsig entries must be non-empty, finite, and >= 0.")
            arr = arr_f64.astype(np.float32, copy=False)
            if arr.size == 1:
                spec.nsig = np.ascontiguousarray(arr.ravel(), dtype=np.float32)
            elif n_voi > 0 and n_sensors > 0:
                # Projection samples have shape (n_sensors, n_voi) in Python and
                # (n_voi, n_sensors) in C++ ProjectionMon. Materializing non-scalar
                # nsig into (n_voi, n_sensors) avoids axis ambiguity when
                # n_sensors == n_voi (where C++ checks nsig_sz == n_sensors first).
                if arr.ndim == 2 and arr.shape == (n_sensors, n_voi):
                    spec.nsig = np.ascontiguousarray(arr.T, dtype=np.float32).ravel()
                elif arr.ndim == 2 and arr.shape == (n_sensors, 1):
                    spec.nsig = np.ascontiguousarray(
                        np.broadcast_to(arr, (n_sensors, n_voi)).T.copy(),
                        dtype=np.float32,
                    ).ravel()
                elif arr.ndim == 2 and arr.shape == (1, n_voi):
                    spec.nsig = np.ascontiguousarray(
                        np.broadcast_to(arr, (n_sensors, n_voi)).T.copy(),
                        dtype=np.float32,
                    ).ravel()
                elif arr.ndim == 1 and arr.size == n_voi:
                    # 1-D length n_voi broadcasts along the trailing VOI axis of
                    # (n_sensors, n_voi) in NumPy.
                    spec.nsig = np.ascontiguousarray(
                        np.broadcast_to(arr[:, None], (n_voi, n_sensors)).copy(),
                        dtype=np.float32,
                    ).ravel()
                elif arr.ndim == 1 and arr.size == n_sensors:
                    spec.nsig = np.ascontiguousarray(
                        np.broadcast_to(arr[None, :], (n_voi, n_sensors)).copy(),
                        dtype=np.float32,
                    ).ravel()
                else:
                    spec.nsig = np.ascontiguousarray(
                        np.broadcast_to(arr, (n_voi, n_sensors)).copy(),
                        dtype=np.float32,
                    ).ravel()
            elif arr.ndim == 1 and (arr.size == n_sensors or arr.size == n_voi):
                spec.nsig = np.ascontiguousarray(arr, dtype=np.float32)
            else:
                spec.nsig = np.ascontiguousarray(arr.ravel(), dtype=np.float32)

    ntau_arr = np.asarray(getattr(obsnoise, "ntau", 0.0), dtype=np.float64).ravel()
    if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
        raise ValueError(f"obsnoise.ntau must be a finite scalar >= 0, got {getattr(obsnoise, 'ntau', None)!r}.")
    ntau = float(ntau_arr[0])
    spec.ntau = ntau
    spec.seed = int(getattr(obsnoise, "noise_seed", 42))

    if rng_mode == "numpy":
        spec.rng_kind = ir.RngKind.NumPyMT19937
        rs = getattr(obsnoise, "random_stream", None)
        if rs is not None:
            spec.mt_state = _extract_mt_state(rs)
            spec.has_mt_state = True
        else:
            spec.has_mt_state = False
    else:
        spec.rng_kind = ir.RngKind.Philox4x32
        spec.has_mt_state = False

    if ntau > 0.0:
        eta = getattr(obsnoise, "_eta", None)
        if eta is not None:
            eta_arr = np.asarray(eta, dtype=np.float64)
            if n_voi > 0 and n_sensors > 0:
                spec.init_eta = _broadcast_obs_eta(eta_arr, n_sensors, n_voi).ravel()
            else:
                spec.init_eta = np.ascontiguousarray(eta_arr, dtype=np.float64).ravel()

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
    """Resolve a TVB model instance against ``ir.ModelRegistry`` (or NeuralODE / runtime ``dfungen``)."""
    if _is_neural_ode_model(model):
        return _neural_ode_model_info(model)
    model_name = type(model).__name__
    info = ir.find_model_by_name(model_name)
    if info is not None:
        return info
    if not allow_custom:
        raise NotImplementedError(
            f"Model {model_name!r} is not registered in TVB C++ ModelRegistry."
        )
    # Lazy import avoids circularity between backend.py and ir_adapters.py.
    from tvb.simulator.backend.cpp.backend import CppBackend

    entry = CppBackend._ensure_generic_dfuns(model)
    if model_name not in entry.ids:
        raise NotImplementedError(
            f"CppBackend does not support {model_name}"
        )
    model_id = int(entry.ids[model_name])
    meta = entry.metadata[model_name]
    parm_names = CppBackend._packing_parm_names(model, meta)
    CppBackend._check_dfun_signature(model, meta)
    n_svar = int(meta["n_svar"])
    n_cvar = int(meta["n_cvar"])
    n_parm = len(parm_names)
    signature = str(meta.get("signature") or "")
    lib_path = str(entry.lib_path)

    cache_key = (lib_path, model_id)
    custom_handle = _CUSTOM_DFUN_CACHE.get(cache_key)
    if custom_handle is None:
        custom_handle = ir.CustomDfunHandle.load(
            lib_path,
            "tvb_generic_dfun",
            model_name,
            model_id,
            n_svar,
            n_cvar,
            n_parm,
            signature,
        )
        _CUSTOM_DFUN_CACHE[cache_key] = custom_handle

    return _CustomModelInfo(
        name=model_name,
        id=model_id,
        n_svar=n_svar,
        n_cvar=n_cvar,
        n_parm=n_parm,
        parm_names=tuple(str(p) for p in parm_names),
        derived_size=0,
        n_lc_channels=0,
        custom_kernel=custom_handle,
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
    n_parm = len(names)
    out_dtype = np.dtype(dtype)
    out = np.empty((n_nodes, n_parm), dtype=out_dtype)
    model_work = model
    model_name = type(model).__name__

    # Track total coefficient counts for indexed polynomial tables (e.g. Zerlaut
    # P_e/P_i with 10 entries, CerebellarMF P_* with 5 entries) so a column vector
    # reshaped by Simulator._spatialize_model_parameters() when n_nodes == n_coeff
    # is unpacked as coefficient `raw[idx, 0]` rather than misread as per-node.
    indexed_counts: Dict[str, int] = {}
    for key in names:
        if ":" in key:
            base, idx_s = key.split(":", 1)
            indexed_counts[base] = max(indexed_counts.get(base, 0), int(idx_s) + 1)

    for col_i, key in enumerate(names):
        if ":" in key:
            base, idx_s = key.split(":", 1)
            idx = int(idx_s)
            n_coeff = indexed_counts.get(base, idx + 1)
            raw = np.asarray(getattr(model_work, base), dtype=out_dtype)
            is_zerlaut_poly = (
                model_name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder")
                and base in ("P_e", "P_i")
            )
            if is_zerlaut_poly:
                if raw.shape == (10,):
                    out[:, col_i] = float(raw[idx])
                elif raw.shape == (10, 1):
                    out[:, col_i] = float(raw[idx, 0])
                else:
                    raise ValueError(
                        f"{model_name}.{base}: expected shape (10,) or (10, 1), "
                        f"got {raw.shape}"
                    )
                continue
            if raw.ndim == 1:
                if idx >= raw.size:
                    raise ValueError(
                        f"{model_name}.{base}: index {idx} out of range "
                        f"for shape {raw.shape}"
                    )
                out[:, col_i] = float(raw[idx])
            elif (
                raw.ndim == 2
                and raw.shape[1] == 1
                and n_coeff > 1
                and raw.shape[0] >= n_coeff
                and raw.shape[0] > idx
            ):
                out[:, col_i] = float(raw[idx, 0])
            elif raw.ndim == 2 and raw.shape[0] == n_nodes and raw.shape[1] > idx:
                out[:, col_i] = raw[:, idx]
            elif raw.ndim == 2 and raw.shape[0] == 1 and raw.shape[1] > idx:
                out[:, col_i] = float(raw[0, idx])
            else:
                raise ValueError(
                    f"{model_name}.{base}: expected 1D coefficient array "
                    f"or (n_nodes={n_nodes}, n_coeff) with n_coeff > {idx}, "
                    f"got shape {raw.shape}"
                )
        else:
            val = getattr(model_work, key, None)
            if val is None and hasattr(model_work, "update_derived_parameters"):
                if model_work is model:
                    model_work = copy.copy(model)
                model_work.update_derived_parameters()
                val = getattr(model_work, key, None)
            if val is None:
                raise ValueError(
                    f"{model_name}.{key}: parameter attribute is missing or None "
                    f"(did you call model.configure()?)"
                )
            raw = np.asarray(val, dtype=out_dtype)
            flat = raw.ravel()
            if flat.size == 1:
                out[:, col_i] = float(flat[0])
            elif flat.size == n_nodes and (
                raw.ndim <= 1 or raw.squeeze().ndim <= 1
            ):
                out[:, col_i] = flat
            else:
                raise ValueError(
                    f"{model_name}.{key}: expected length 1 or {n_nodes} "
                    f"(n_nodes), got shape {raw.shape} (size {flat.size})"
                )

    return np.ascontiguousarray(out, dtype=out_dtype)


def pack_model_params(model, n_nodes: int = 1, model_info=None, dtype=np.float32) -> np.ndarray:
    """Pack model parameters in ``model_info.parm_names`` order to ``(n_nodes, n_parm)``."""
    return _pack_model_params(model, int(n_nodes), model_info=model_info, dtype=dtype)


def _extract_voi_specs(model) -> List[ir.VoiTerm]:
    """Parse ``model.variables_of_interest`` into typed ``ir.VoiTerm`` entries."""
    svar_names = tuple(str(s) for s in model.state_variables)
    terms: List[ir.VoiTerm] = []
    for voi in model.variables_of_interest:
        if isinstance(voi, (int, np.integer)):
            terms.append(ir.VoiTerm(ir.VoiOp.Select, int(voi), 0))
            continue
        expr = str(voi).replace(" ", "")
        if expr in svar_names:
            terms.append(ir.VoiTerm(ir.VoiOp.Select, svar_names.index(expr), 0))
        elif "+" in expr[1:]:
            lhs, rhs = expr.split("+", 1)
            if lhs not in svar_names or rhs not in svar_names:
                raise ValueError(
                    f"Unsupported variables_of_interest expression {voi!r} "
                    f"for {type(model).__name__} (state_variables={svar_names})"
                )
            terms.append(
                ir.VoiTerm(ir.VoiOp.Sum, svar_names.index(lhs), svar_names.index(rhs))
            )
        elif "-" in expr[1:]:
            lhs, rhs = expr.split("-", 1)
            if lhs not in svar_names or rhs not in svar_names:
                raise ValueError(
                    f"Unsupported variables_of_interest expression {voi!r} "
                    f"for {type(model).__name__} (state_variables={svar_names})"
                )
            terms.append(
                ir.VoiTerm(ir.VoiOp.Diff, svar_names.index(lhs), svar_names.index(rhs))
            )
        else:
            raise ValueError(
                f"Unsupported variables_of_interest expression {voi!r} "
                f"for {type(model).__name__} (state_variables={svar_names})"
            )
    return terms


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
        raise NotImplementedError(
            f"Unsupported coupling class {type(cfun).__name__!r} for TVB C++ IR."
        )
    attrs = _IR_CFUN_PARAM_ATTRS[cfun_name]
    params = np.zeros(max(idx for _, idx in attrs) + 1, dtype=np.float32)
    for attr_name, idx in attrs:
        val = getattr(cfun, attr_name, None)
        if val is None:
            if cfun_name == "Kuramoto" and attr_name == "inv_N":
                params[idx] = (1.0 / float(n_src_cvars)) if n_src_cvars > 0 else 1.0
            else:
                params[idx] = 1.0
        else:
            arr = np.asarray(val)
            flat = arr.ravel()
            if flat.size == 0:
                raise ValueError(
                    f"Coupling {cfun_name}.{attr_name} must be non-empty."
                )
            if flat.size > 1 and not np.all(flat == flat[0]):
                raise NotImplementedError(
                    f"Coupling {cfun_name}.{attr_name} has non-uniform array values "
                    f"(shape {arr.shape}); spatialized/per-node coupling parameters "
                    "are not supported by TVB C++ IR."
                )
            if broadcast_shape is not None and arr.ndim > 0 and flat.size > 1:
                try:
                    np.broadcast_to(arr, broadcast_shape)
                except ValueError as exc:
                    raise ValueError(
                        f"Coupling {cfun_name}.{attr_name} shape {arr.shape} is not "
                        f"broadcast-compatible with {broadcast_shape}."
                    ) from exc
            fval = float(flat[0])
            if not math.isfinite(fval):
                raise ValueError(
                    f"Coupling {cfun_name}.{attr_name} must be finite, got {fval!r}."
                )
            params[idx] = fval
    return np.ascontiguousarray(params, dtype=np.float32)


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
    params = _extract_cfun_params_array(
        cfun, n_src_cvars=n_src_cvars, broadcast_shape=broadcast_shape
    )

    if cfun_name == "Linear":
        return ir.CouplingKind.Linear, params
    if cfun_name == "Scaling":
        return ir.CouplingKind.Scaling, params
    if cfun_name == "Sigmoidal":
        return ir.CouplingKind.Sigmoidal, params
    if cfun_name == "Difference":
        return ir.CouplingKind.Difference, params
    if cfun_name == "Kuramoto":
        return ir.CouplingKind.Kuramoto, params
    if cfun_name == "HyperbolicTangent":
        return ir.CouplingKind.HyperbolicTangent, params
    if cfun_name == "SigmoidalJansenRit":
        if int(n_src_cvars) != 2:
            raise ValueError(
                f"SigmoidalJansenRit requires exactly 2 coupling variables (len(model.cvar) == 2), "
                f"got {int(n_src_cvars)}."
            )
        return ir.CouplingKind.SigmoidalJansenRit, params
    if cfun_name == "PreSigmoidal":
        dyn_arr = np.asarray(getattr(cfun, "dynamic", False)).ravel()
        if dyn_arr.size == 0 or (dyn_arr.size > 1 and not np.all(dyn_arr == dyn_arr[0])):
            raise NotImplementedError(
                "PreSigmoidal.dynamic must be a uniform scalar boolean."
            )
        is_dynamic = bool(dyn_arr[0])
        if is_dynamic:
            if int(n_src_cvars) != 2:
                raise ValueError(
                    f"PreSigmoidal(dynamic=True) requires exactly 2 coupling variables "
                    f"(len(model.cvar) == 2), got {int(n_src_cvars)}."
                )
            return ir.CouplingKind.PreSigmoidalClassicDynamic, params
        params_static = params.copy()
        params_static[5] = 0.0
        return ir.CouplingKind.PreSigmoidal, params_static

    raise NotImplementedError(
        f"Unsupported classic coupling class {cfun_name!r} for TVB C++ IR."
    )


def _pack_mosaic_coupling(cfun, n_src_cvars: int = 1) -> Tuple[ir.CouplingKind, np.ndarray]:
    """Map a mosaic ``tvb.simulator.mosaic.coupling`` instance to ``(CouplingKind, params)``."""
    if cfun is None:
        return _coupling_kind_none(), np.zeros(0, dtype=np.float32)

    cfun_name = type(cfun).__name__
    params = _extract_cfun_params_array(cfun, n_src_cvars=n_src_cvars)

    if cfun_name == "Linear":
        return ir.CouplingKind.Linear, params
    if cfun_name == "Scaling":
        return ir.CouplingKind.Scaling, params
    if cfun_name == "Sigmoidal":
        return ir.CouplingKind.Sigmoidal, params
    if cfun_name == "Difference":
        return ir.CouplingKind.Difference, params
    if cfun_name == "Kuramoto":
        return ir.CouplingKind.Kuramoto, params
    if cfun_name == "HyperbolicTangent":
        return ir.CouplingKind.HyperbolicTangent, params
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

    raise NotImplementedError(
        f"Unsupported mosaic coupling class {cfun_name!r} for TVB C++ IR."
    )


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
    any_bound = False

    if integrator is not None:
        use_cached_bounds = (
            prefer_cached
            and "_integration_state_variable_boundaries" in vars(integrator)
        )
        if use_cached_bounds:
            integ_bounds = getattr(
                integrator, "_integration_state_variable_boundaries", None
            )
            integ_idx = getattr(
                integrator, "_bounded_integration_state_variable_indices", None
            )
            if integ_bounds is None:
                return None, None
        else:
            integ_bounds = getattr(integrator, "state_variable_boundaries", None)
            integ_idx = getattr(integrator, "bounded_state_variable_indices", None)
        if integ_bounds is not None:
            bounds_arr = np.asarray(integ_bounds, dtype=object)
            if integ_idx is None:
                if bounds_arr.size > 0:
                    raise ValueError(
                        "integrator.state_variable_boundaries is set without "
                        "bounded_state_variable_indices."
                    )
            else:
                idx_arr = np.asarray(integ_idx).ravel()
                if idx_arr.size > 0:
                    if bounds_arr.ndim != 2 or bounds_arr.shape != (idx_arr.size, 2):
                        raise NotImplementedError(
                            f"integrator.state_variable_boundaries has unsupported shape "
                            f"{bounds_arr.shape} for {idx_arr.size} bounded indices; "
                            "expected 2D (n_bounded, 2) scalar bounds."
                        )
                    for pos, raw_idx in enumerate(idx_arr):
                        idx = int(raw_idx)
                        if idx < 0 or idx >= n_svar_i:
                            raise ValueError(
                                f"integrator.bounded_state_variable_indices[{pos}]={idx} "
                                f"out of range [0, {n_svar_i})."
                            )
                        lo_val = _parse_scalar_bound(
                            bounds_arr[pos, 0], f"integrator.state_variable_boundaries[{pos}, 0]"
                        )
                        hi_val = _parse_scalar_bound(
                            bounds_arr[pos, 1], f"integrator.state_variable_boundaries[{pos}, 1]"
                        )
                        if lo_val is not None:
                            if math.isinf(lo_val) and lo_val > 0.0:
                                raise ValueError("Invalid +inf lower state variable bound.")
                            if math.isfinite(lo_val) and abs(lo_val) <= _F32_MAX:
                                sv_lo[idx] = np.float32(lo_val)
                                any_bound = True
                        if hi_val is not None:
                            if math.isinf(hi_val) and hi_val < 0.0:
                                raise ValueError("Invalid -inf upper state variable bound.")
                            if math.isfinite(hi_val) and abs(hi_val) <= _F32_MAX:
                                sv_hi[idx] = np.float32(hi_val)
                                any_bound = True
                        if (
                            np.isfinite(sv_lo[idx])
                            and np.isfinite(sv_hi[idx])
                            and sv_lo[idx] > sv_hi[idx]
                        ):
                            raise ValueError(
                                f"Inverted state variable bounds for index {idx}: "
                                f"lo={sv_lo[idx]} > hi={sv_hi[idx]}."
                            )
                    if not any_bound:
                        return None, None
                    return sv_lo, sv_hi
                elif bounds_arr.size > 0:
                    raise ValueError(
                        "integrator.state_variable_boundaries is non-empty while "
                        "bounded_state_variable_indices is empty."
                    )
                elif use_cached_bounds:
                    return None, None

    svb = getattr(model, "state_variable_boundaries", None)
    if not svb:
        return None, None
    svar_names = tuple(str(s) for s in model.state_variables)
    for sv_name, bounds in svb.items():
        idx = svar_names.index(sv_name)
        lo_val = _parse_scalar_bound(bounds[0], f"model.state_variable_boundaries[{sv_name!r}][0]")
        hi_val = _parse_scalar_bound(bounds[1], f"model.state_variable_boundaries[{sv_name!r}][1]")
        if lo_val is not None:
            if math.isinf(lo_val) and lo_val > 0.0:
                raise ValueError(f"Invalid +inf lower bound for {sv_name!r}.")
            if math.isfinite(lo_val) and abs(lo_val) <= _F32_MAX:
                sv_lo[idx] = np.float32(lo_val)
                any_bound = True
        if hi_val is not None:
            if math.isinf(hi_val) and hi_val < 0.0:
                raise ValueError(f"Invalid -inf upper bound for {sv_name!r}.")
            if math.isfinite(hi_val) and abs(hi_val) <= _F32_MAX:
                sv_hi[idx] = np.float32(hi_val)
                any_bound = True
        if np.isfinite(sv_lo[idx]) and np.isfinite(sv_hi[idx]) and sv_lo[idx] > sv_hi[idx]:
            raise ValueError(
                f"Inverted state variable bounds for {sv_name!r}: "
                f"lo={sv_lo[idx]} > hi={sv_hi[idx]}."
            )
    if not any_bound:
        return None, None
    return sv_lo, sv_hi


def _extract_clamps(
    integrator,
    n_nodes: int,
    n_modes: int,
    n_svar: Optional[int] = None,
    *,
    prefer_cached: bool = False,
) -> Tuple[List[int], np.ndarray]:
    """Extract optional state variable clamps from an integrator."""
    use_cached_clamps = prefer_cached and (
        "_clamped_integration_state_variable_values" in vars(integrator)
        or "_integration_state_variable_clamp" in vars(integrator)
    )
    if use_cached_clamps:
        vals = getattr(integrator, "_clamped_integration_state_variable_values", None)
        if vals is None and "_integration_state_variable_clamp" in vars(integrator):
            vals = getattr(integrator, "_integration_state_variable_clamp", None)
        raw_idx = getattr(
            integrator, "_clamped_integration_state_variable_indices", None
        )
    else:
        vals = getattr(integrator, "clamped_state_variable_values", None)
        raw_idx = getattr(integrator, "clamped_state_variable_indices", None)
    if vals is None:
        return [], np.zeros(0, dtype=np.float32)
    if raw_idx is None:
        if np.asarray(vals).size > 0:
            raise ValueError(
                "integrator.clamped_state_variable_values is set without "
                "clamped_state_variable_indices."
            )
        return [], np.zeros(0, dtype=np.float32)
    cidx = np.asarray(raw_idx, dtype=np.int32).ravel()
    if cidx.size == 0:
        if np.asarray(vals).size > 0:
            raise ValueError(
                "integrator.clamped_state_variable_values is non-empty while "
                "clamped_state_variable_indices is empty."
            )
        return [], np.zeros(0, dtype=np.float32)
    if n_svar is not None:
        for pos, sv_i in enumerate(cidx):
            if int(sv_i) < 0 or int(sv_i) >= int(n_svar):
                raise ValueError(
                    f"integrator.clamped_state_variable_indices[{pos}]={int(sv_i)} "
                    f"out of range [0, {int(n_svar)})."
                )
    vals_arr = np.asarray(vals, dtype=np.float32)
    if not np.all(np.isfinite(vals_arr)):
        raise ValueError("integrator.clamped_state_variable_values must be finite.")
    cval = np.broadcast_to(
        vals_arr,
        (int(cidx.size), int(n_nodes), int(n_modes)),
    ).copy()
    return [int(i) for i in cidx], np.ascontiguousarray(cval, dtype=np.float32).ravel()


def _classic_history_to_csr(sim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract CSR ``(weights, indices, indptr, idelays)`` from configured classic history."""
    from tvb.simulator import coupling as tvb_coupling

    hist = getattr(sim, "history", None)
    conn = sim.connectivity
    n_rois = int(conn.number_of_regions)

    # SparseCoupling subclasses read cached SparseHistory.nnz_weights / nnz_idelays
    # from sim.configure(); PreSigmoidal reads history.es_weights (a view of weights).
    if hist is not None and not isinstance(sim.coupling, tvb_coupling.PreSigmoidal):
        nnz_w = getattr(hist, "nnz_weights", None)
        nnz_d = getattr(hist, "nnz_idelays", None)
        nnz_r = getattr(hist, "nnz_row_el_idx", None)
        nnz_c = getattr(hist, "nnz_col_el_idx", None)
        if (
            nnz_w is not None
            and nnz_d is not None
            and nnz_r is not None
            and nnz_c is not None
        ):
            w_arr = np.asarray(nnz_w, dtype=np.float32).ravel()
            d_arr = np.asarray(nnz_d, dtype=np.int32).ravel()
            r_arr = np.asarray(nnz_r, dtype=np.int32).ravel()
            c_arr = np.asarray(nnz_c, dtype=np.int32).ravel()
            if w_arr.size == d_arr.size == r_arr.size == c_arr.size:
                nz = w_arr.astype(bool)
                if not np.all(nz):
                    w_arr = w_arr[nz]
                    d_arr = d_arr[nz]
                    r_arr = r_arr[nz]
                    c_arr = c_arr[nz]
                if r_arr.size > 1 and not np.all(r_arr[:-1] <= r_arr[1:]):
                    order = np.lexsort((c_arr, r_arr))
                    w_arr = w_arr[order]
                    d_arr = d_arr[order]
                    r_arr = r_arr[order]
                    c_arr = c_arr[order]
                counts = np.bincount(r_arr, minlength=n_rois).astype(np.int32)
                indptr = np.zeros(n_rois + 1, dtype=np.int32)
                np.cumsum(counts, out=indptr[1:])
                return (
                    np.ascontiguousarray(w_arr, dtype=np.float32),
                    np.ascontiguousarray(c_arr, dtype=np.int32),
                    indptr,
                    np.ascontiguousarray(d_arr, dtype=np.int32),
                )

    w_src = getattr(hist, "weights", None) if hist is not None else None
    d_src = getattr(hist, "delays", None) if hist is not None else None
    if w_src is None:
        w_src = conn.weights
    if d_src is None:
        d_src = conn.idelays
    return _dense_to_csr(w_src, d_src)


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


def _monitor_voi_indices(mon, *, is_raw_base: bool = False) -> List[int]:
    """Resolve monitor VOI index selection (empty => all observed VOIs)."""
    if is_raw_base:
        return []
    voi = getattr(mon, "voi", None)
    if isinstance(voi, slice) or voi is None or np.asarray(voi).size == 0:
        voi = getattr(mon, "variables_of_interest", None)
    if isinstance(voi, slice) or voi is None or np.asarray(voi).size == 0:
        return []
    return [int(v) for v in np.asarray(voi).ravel()]


def _build_spatial_mean_from_mask(mask_raw) -> np.ndarray:
    """Build ``(n_areas, n_nodes)`` float32 spatial average matrix from a 1D integer mask."""
    mask = np.asarray(mask_raw, dtype=np.int64).ravel()
    n_nodes = int(mask.size)
    if n_nodes == 0:
        raise ValueError("SpatialAverage spatial_mask must be non-empty.")
    areas = np.unique(mask)
    n_areas = int(areas.size)
    if not np.all(areas == np.arange(n_areas)):
        raise ValueError(
            "SpatialAverage spatial_mask areas must be contiguous integers starting from 0."
        )
    spatial_sum = np.zeros((n_nodes, n_areas), dtype=np.float64)
    spatial_sum[np.arange(n_nodes), mask] = 1.0
    spatial_sum = spatial_sum.T
    nodes_per_area = np.sum(spatial_sum, axis=1, keepdims=True)
    return np.ascontiguousarray(spatial_sum / nodes_per_area, dtype=np.float32)


def _resolve_spatial_mean(mon, sim=None, subnet_hint=None) -> np.ndarray:
    """Resolve ``SpatialAverage`` ``(n_areas, n_nodes)`` float32 weights."""
    sm = getattr(mon, "spatial_mean", None)
    if sm is not None:
        sm_arr = np.ascontiguousarray(sm, dtype=np.float32)
        if sm_arr.ndim != 2:
            raise ValueError(
                f"SpatialAverage spatial_mean must be 2D, got shape {sm_arr.shape}."
            )
        return sm_arr

    mask = getattr(mon, "spatial_mask", None)
    if mask is None and sim is not None:
        from tvb.simulator.monitors import DefaultMasks

        if getattr(sim, "surface", None) is not None:
            mask = sim.surface.region_mapping
        else:
            conn = sim.connectivity
            default_mask = getattr(mon, "default_mask", DefaultMasks.CORTICAL)
            if default_mask == DefaultMasks.CORTICAL:
                mask = mon._support_bool_mask(conn.cortical)
            elif default_mask == DefaultMasks.HEMISPHERES:
                mask = mon._support_bool_mask(conn.hemispheres)
    if mask is None and subnet_hint is not None:
        mask = getattr(subnet_hint, "surface_region_mapping", None)
    if mask is None:
        raise ValueError(
            "SpatialAverage monitor must be configured before lowering "
            "(missing spatial_mean and spatial_mask)."
        )
    return _build_spatial_mean_from_mask(mask)


def _extract_projection_gain(mon) -> np.ndarray:
    """Extract 2D ``(n_sensors, n_src_nodes)`` float32 gain matrix from a Projection monitor.

    Always reads ``mon.gain`` explicitly without guessing ROI-vs-vertex source
    space from matrix shape.
    """
    gain_raw = getattr(mon, "_gain", None)
    if gain_raw is None:
        try:
            gain_raw = mon.gain
        except AttributeError:
            proj_obj = getattr(mon, "projection", None)
            if proj_obj is not None:
                gain_raw = getattr(proj_obj, "projection_data", None)
    if gain_raw is None:
        raise ValueError(
            f"{type(mon).__name__} monitor must be configured with a gain matrix before lowering."
        )
    gain_arr = np.ascontiguousarray(gain_raw, dtype=np.float32)
    if gain_arr.ndim != 2 or gain_arr.shape[0] <= 0 or gain_arr.shape[1] <= 0:
        raise ValueError(
            f"{type(mon).__name__} gain must be a non-empty 2D array, got shape {gain_arr.shape}."
        )
    return gain_arr


def _extract_eeg_ref_vec(
    mon,
    n_sensors: int,
    *,
    profile: Optional[ir.ScientificProfile] = None,
    gain: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Build full length-``n_sensors`` EEG reference subtraction vector (or None)."""
    from tvb.simulator import monitors as tvb_mon

    if profile is None:
        profile = ir.ScientificProfile.ClassicCompat
    is_classic = profile == ir.ScientificProfile.ClassicCompat
    is_mosaic_legacy = profile == ir.ScientificProfile.MosaicLegacy
    use_legacy_ref = is_classic or is_mosaic_legacy
    valid_usable: Optional[np.ndarray] = None
    if not use_legacy_ref:
        valid_usable = np.ones(n_sensors, dtype=bool)
        sensors_obj = getattr(mon, "sensors", None)
        if sensors_obj is not None and getattr(sensors_obj, "usable", None) is not None:
            u_arr = np.asarray(sensors_obj.usable, dtype=bool).ravel()
            if u_arr.size == n_sensors:
                valid_usable &= u_arr
        if gain is not None:
            g_arr = np.asarray(gain)
            if g_arr.ndim == 2 and g_arr.shape[0] == n_sensors:
                valid_usable &= np.all(np.isfinite(g_arr), axis=1)

    ref_name = getattr(mon, "reference", None)
    if ref_name:
        ref = np.zeros(n_sensors, dtype=np.float32)
        if str(ref_name).lower() == "average":
            if use_legacy_ref:
                ref[:] = 1.0 / float(n_sensors)
            else:
                n_valid = int(np.sum(valid_usable))
                if n_valid <= 0:
                    raise ValueError(
                        "EEG reference='average' has no usable finite sensors."
                    )
                ref[valid_usable] = np.float32(1.0 / float(n_valid))
            return ref
        sensors = getattr(mon, "sensors", None)
        if sensors is None or getattr(sensors, "labels", None) is None:
            raise ValueError(
                f"EEG reference {ref_name!r} requires sensors with ordered labels."
            )
        labels = [str(lbl) for lbl in np.asarray(sensors.labels).ravel()]
        if len(labels) != n_sensors:
            raise ValueError(
                f"EEG sensor labels length ({len(labels)}) != n_sensors ({n_sensors})."
            )
        if str(ref_name) not in labels:
            raise ValueError(
                f"EEG reference {ref_name!r} not found in sensor labels."
            )
        ref_idx = labels.index(str(ref_name))
        if not use_legacy_ref and valid_usable is not None and not bool(valid_usable[ref_idx]):
            raise ValueError(
                f"EEG reference electrode {ref_name!r} (index {ref_idx}) is unusable or non-finite."
            )
        ref[ref_idx] = 1.0
        return ref

    if is_mosaic_legacy and isinstance(mon, tvb_mon.EEG):
        return None

    raw_ref = getattr(mon, "_ref_vec", None)
    if raw_ref is None:
        return None
    rv = np.asarray(raw_ref, dtype=np.float32).ravel()
    if rv.size == 0 or not np.any(rv):
        return None
    if rv.size == n_sensors:
        return np.ascontiguousarray(rv, dtype=np.float32)
    rmask = getattr(mon, "_ref_vec_mask", None)
    if rmask is not None:
        mb = np.asarray(rmask, dtype=bool).ravel()
        if mb.size == n_sensors and int(mb.sum()) == rv.size:
            full_rv = np.zeros(n_sensors, dtype=np.float32)
            full_rv[mb] = rv
            return full_rv
    raise ValueError(
        f"EEG _ref_vec length ({rv.size}) incompatible with n_sensors ({n_sensors})."
    )


def _extract_bold_hrf_kernel(mon, dt_fallback: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """Return ``(hrf_kernel_1d_f64, interim_istep)`` matching ``tvb.simulator.monitors.Bold``."""
    hrf = getattr(mon, "hemodynamic_response_function", None)
    interim_istep = getattr(mon, "_interim_istep", None)
    if hrf is not None:
        hrf_arr = np.ascontiguousarray(hrf, dtype=np.float64).ravel()
        ii = int(interim_istep) if interim_istep is not None else 0
        return hrf_arr, ii

    # Fallback when Bold has not had compute_hrf() run yet (e.g. mosaic lowering).
    sample_rate = float(getattr(mon, "_stock_sample_rate", 2.0 ** -2))
    hrf_length = float(mon.hrf_length)
    stock_steps = int(math.ceil(sample_rate * hrf_length))
    stock_time_max = hrf_length / 1000.0
    stock_time_step = stock_time_max / float(stock_steps)
    stock_time = np.arange(stock_steps, dtype=np.float64) * stock_time_step
    g = np.asarray(mon.hrf_kernel.evaluate(stock_time), dtype=np.float64).ravel()
    hrf_arr = np.ascontiguousarray(g[::-1], dtype=np.float64)
    if dt_fallback is not None and dt_fallback > 0.0:
        interim_period = 1.0 / sample_rate
        ii = max(1, int(round(interim_period / float(dt_fallback))))
    else:
        ii = 0
    return hrf_arr, ii


def _lower_monitor(
    mon,
    *,
    profile: ir.ScientificProfile,
    scope: Optional[ir.MonitorScope] = None,
    subnet_idx: int = 0,
    mode_reduction: Optional[ir.ModeReduction] = None,
    t0_offset: float = 0.0,
    sim=None,
    dt_fallback: Optional[float] = None,
    rng_mode: str = "numpy",
    subnet_hint=None,
    total_global_nodes: Optional[int] = None,
) -> ir.MonitorSpec:
    """Lower any supported TVB monitor instance to a typed ``ir.MonitorSpec``."""
    if isinstance(mon, ir.MonitorSpec):
        return mon

    if scope is None:
        scope = ir.MonitorScope.Global
    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import monitors as tvb_mon

    if mode_reduction is None:
        mode_reduction = (
            ir.ModeReduction.Preserve
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.ModeReduction.Sum
        )

    spec = ir.MonitorSpec()
    spec.scope = scope
    spec.subnet_idx = int(subnet_idx)
    spec.mode_reduction = mode_reduction
    spec.t0_offset = float(t0_offset)
    is_mosaic_legacy = profile == ir.ScientificProfile.MosaicLegacy

    def _effective_periodic_period(m_obj) -> float:
        raw_p = float(m_obj.period)
        if sim is not None:
            cfg_istep = getattr(m_obj, "istep", None)
            if cfg_istep is not None and int(cfg_istep) >= 1:
                dt_eff = float(getattr(m_obj, "dt", None) or sim.integrator.dt)
                return float(int(cfg_istep)) * dt_eff
        return raw_p

    # Check AfferentCoupling subclasses BEFORE TemporalAverage / RawVoi / Raw.
    if isinstance(mon, tvb_mon.AfferentCouplingTemporalAverage):
        spec.kind = ir.MonitorKind.AfferentCouplingTemporalAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.ClassicZeroInitWindow
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        spec.post_step = profile == ir.ScientificProfile.ClassicCompat
        return spec

    if isinstance(mon, tvb_mon.AfferentCoupling):
        spec.kind = ir.MonitorKind.AfferentCoupling
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = ir.SampleMode.Point
        spec.post_step = profile == ir.ScientificProfile.ClassicCompat
        spec.mosaic_legacy_timestamps = is_mosaic_legacy
        return spec

    if isinstance(mon, tvb_mon.RawVoi):
        spec.kind = ir.MonitorKind.Raw
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = _monitor_voi_indices(mon, is_raw_base=False)
        spec.sample_mode = ir.SampleMode.Point
        spec.mosaic_legacy_timestamps = is_mosaic_legacy
        return spec

    if isinstance(mon, tvb_mon.Raw):
        spec.kind = ir.MonitorKind.Raw
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = []
        spec.sample_mode = ir.SampleMode.Point
        spec.mosaic_legacy_timestamps = is_mosaic_legacy
        return spec

    if isinstance(mon, tvb_mon.SubSample):
        spec.kind = ir.MonitorKind.SubSample
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = ir.SampleMode.Point
        spec.mosaic_legacy_timestamps = is_mosaic_legacy
        return spec

    if isinstance(mon, tvb_mon.TemporalAverage):
        spec.kind = ir.MonitorKind.TemporalAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.ClassicZeroInitWindow
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        return spec

    if isinstance(mon, tvb_mon.GlobalAverage):
        spec.kind = ir.MonitorKind.GlobalAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.Point
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        return spec

    if isinstance(mon, tvb_mon.SpatialAverage):
        sm_arr = _resolve_spatial_mean(mon, sim=sim, subnet_hint=subnet_hint)
        spec.kind = ir.MonitorKind.SpatialAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.Point
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        spec.spatial_rows = int(sm_arr.shape[0])
        spec.spatial_cols = int(sm_arr.shape[1])
        spec.spatial_mean = sm_arr.ravel()
        return spec

    # Check Projection subclasses (EEG, MEG, iEEG) BEFORE base Projection.
    if isinstance(mon, tvb_mon.Projection):
        if isinstance(mon, tvb_mon.EEG):
            spec.kind = ir.MonitorKind.EEG
        elif isinstance(mon, tvb_mon.MEG):
            spec.kind = ir.MonitorKind.MEG
        elif isinstance(mon, tvb_mon.iEEG):
            spec.kind = ir.MonitorKind.iEEG
        else:
            spec.kind = ir.MonitorKind.Projection

        gain_arr = _extract_projection_gain(mon)
        if profile == ir.ScientificProfile.UnifiedV2:
            expected_n = (
                int(subnet_hint.nnodes)
                if (scope == ir.MonitorScope.Local and subnet_hint is not None)
                else (int(total_global_nodes) if total_global_nodes is not None else None)
            )
            did_rmap_pool = False
            if expected_n is not None and int(gain_arr.shape[1]) != expected_n:
                rmap = getattr(mon, "region_mapping", None)
                if rmap is not None:
                    rm_arr = np.asarray(
                        getattr(rmap, "array_data", rmap), dtype=np.intp
                    ).ravel()
                    if rm_arr.size == int(gain_arr.shape[1]) and rm_arr.size > 0:
                        valid_v = rm_arr >= 0
                        n_mapped = (
                            int(rm_arr[valid_v].max()) + 1 if np.any(valid_v) else 0
                        )
                        if n_mapped > 0:
                            pooled = np.zeros(
                                (int(gain_arr.shape[0]), n_mapped), dtype=np.float32
                            )
                            np.add.at(
                                pooled.T, rm_arr[valid_v], gain_arr[:, valid_v].T
                            )
                            gain_arr = np.ascontiguousarray(pooled, dtype=np.float32)
                            did_rmap_pool = True
            if scope == ir.MonitorScope.Local and subnet_hint is not None:
                nn_local = int(subnet_hint.nnodes)
                if int(gain_arr.shape[1]) != nn_local:
                    nidx = getattr(subnet_hint, "node_indices", None)
                    if nidx is not None:
                        nidx_arr = np.asarray(nidx, dtype=np.intp).ravel()
                        if (
                            nidx_arr.size == nn_local
                            and nidx_arr.size > 0
                            and int(nidx_arr.min()) >= 0
                            and int(nidx_arr.max()) < int(gain_arr.shape[1])
                        ):
                            gain_arr = np.ascontiguousarray(
                                gain_arr[:, nidx_arr], dtype=np.float32
                            )
            elif (
                scope == ir.MonitorScope.Global
                and expected_n is not None
                and int(gain_arr.shape[1]) < expected_n
                and did_rmap_pool
            ):
                padded = np.zeros(
                    (int(gain_arr.shape[0]), expected_n), dtype=np.float32
                )
                padded[:, : int(gain_arr.shape[1])] = gain_arr
                gain_arr = padded
        n_sensors = int(gain_arr.shape[0])
        voi_indices = _monitor_voi_indices(mon)

        raw_proj_period = float(mon.period)
        if sim is not None:
            p_steps = getattr(mon, "_period_in_steps", None)
            if p_steps is not None and int(p_steps) >= 1:
                dt_eff = float(getattr(mon, "dt", None) or sim.integrator.dt)
                p_steps_i = int(p_steps)
                if profile == ir.ScientificProfile.ClassicCompat:
                    if int(raw_proj_period / dt_eff) != p_steps_i:
                        raw_proj_period = (float(p_steps_i) + 0.25) * dt_eff
                else:
                    raw_proj_period = float(p_steps_i) * dt_eff
        spec.period = raw_proj_period
        spec.voi_indices = voi_indices
        spec.mode_reduction = ir.ModeReduction.Sum
        spec.sample_mode = (
            ir.SampleMode.ClassicZeroInitWindow
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        spec.classic_truncate_period = profile == ir.ScientificProfile.ClassicCompat
        spec.mosaic_legacy_timestamps = is_mosaic_legacy and (type(mon) is tvb_mon.Projection)
        spec.n_sensors = n_sensors
        spec.gain = gain_arr.ravel()

        sensors = getattr(mon, "sensors", None)
        if sensors is not None and getattr(sensors, "usable", None) is not None:
            usable = np.asarray(sensors.usable, dtype=np.uint8).ravel()
            if usable.size == n_sensors:
                spec.usable_sensors = np.ascontiguousarray(usable, dtype=np.uint8)
            elif usable.size > 0:
                raise ValueError(
                    f"{type(mon).__name__} sensors.usable length ({usable.size}) "
                    f"!= n_sensors ({n_sensors})."
                )

        if spec.kind == ir.MonitorKind.EEG:
            ref_vec = _extract_eeg_ref_vec(
                mon, n_sensors, profile=profile, gain=gain_arr
            )
            if ref_vec is not None:
                spec.ref_vec = ref_vec
        elif is_mosaic_legacy and type(mon) is tvb_mon.Projection:
            ref_vec = _extract_eeg_ref_vec(
                mon, n_sensors, profile=profile, gain=gain_arr
            )
            if ref_vec is not None:
                spec.kind = ir.MonitorKind.EEG
                spec.ref_vec = ref_vec

        obs = getattr(mon, "obsnoise", None)
        if obs is not None:
            n_voi_hint = len(voi_indices)
            if n_voi_hint == 0 and sim is not None:
                n_voi_hint = len(sim.model.variables_of_interest)
            elif n_voi_hint == 0 and subnet_hint is not None:
                n_voi_hint = len(subnet_hint.model.variables_of_interest)
            spec.obsnoise = _lower_obsnoise(
                obs,
                n_voi_hint,
                n_sensors,
                profile=profile,
                rng_mode=rng_mode,
            )
        return spec

    # Check BoldRegionROI BEFORE Bold.
    if isinstance(mon, tvb_mon.Bold):
        is_roi = isinstance(mon, tvb_mon.BoldRegionROI)
        spec.kind = ir.MonitorKind.BoldRegionROI if is_roi else ir.MonitorKind.Bold
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = ir.SampleMode.Point

        hrf_arr, interim_istep = _extract_bold_hrf_kernel(
            mon,
            dt_fallback=(
                float(sim.integrator.dt)
                if sim is not None
                else dt_fallback
            ),
        )
        spec.hrf_kernel = hrf_arr
        spec.interim_istep = int(interim_istep)

        hrf_eq = getattr(mon, "hrf_kernel", None)
        if isinstance(hrf_eq, tvb_eq.FirstOrderVolterra):
            params = getattr(hrf_eq, "parameters", None) or {}
            k1 = float(params.get("k_1", 5.6))
            v0 = float(params.get("V_0", 0.02))
            spec.hrf_first_order = True
            spec.hrf_k1_v0 = k1 * v0
        else:
            spec.hrf_first_order = False
            spec.hrf_k1_v0 = 1.0

        if is_roi:
            rm = getattr(mon, "region_mapping", None)
            if rm is None and sim is not None and getattr(sim, "surface", None) is not None:
                rm = sim.surface.region_mapping
            if rm is None and subnet_hint is not None:
                rm = getattr(subnet_hint, "surface_region_mapping", None)
            if rm is None:
                raise ValueError(
                    "BoldRegionROI requires region_mapping (configure monitor on a surface Simulator or surface Subnetwork)."
                )
            rm_conn = getattr(rm, "connectivity", None)
            rm = getattr(rm, "array_data", rm)
            n_rois = getattr(mon, "no_regions", None)
            if n_rois is None and sim is not None:
                n_rois = sim.connectivity.number_of_regions
            if n_rois is None and subnet_hint is not None:
                hint_rois = int(getattr(subnet_hint, "n_rois", 0) or 0)
                if hint_rois > 0:
                    n_rois = hint_rois
            if n_rois is None and rm_conn is not None:
                n_rois = rm_conn.number_of_regions
            if n_rois is None:
                raise ValueError(
                    "BoldRegionROI requires no_regions / connectivity.number_of_regions / Subnetwork.n_rois."
                )
            spec.roi_mapping = np.ascontiguousarray(rm, dtype=np.int32).ravel()
            spec.n_rois = int(n_rois)
        return spec

    if isinstance(mon, tvb_mon.BalloonWindkessel):
        if mon.period is None:
            raise ValueError("BalloonWindkessel monitor requires an explicit period.")
        if mon.drive_baseline is None or mon.drive_scale is None:
            raise ValueError(
                "BalloonWindkessel monitor requires explicit drive_baseline and drive_scale."
            )
        spec.kind = ir.MonitorKind.BalloonWindkessel
        spec.period = float(mon.period)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.mode_reduction = ir.ModeReduction.Sum
        spec.sample_mode = ir.SampleMode.WindowAverage
        spec.bw_drive_baseline = float(mon.drive_baseline)
        spec.bw_drive_scale = float(mon.drive_scale)
        bw_params = [
            float(getattr(mon, attr_name, default_val))
            for attr_name, default_val in _BW_PARAM_DEFAULTS
        ]
        spec.bw_params = np.ascontiguousarray(bw_params, dtype=np.float64)
        return spec

    raise NotImplementedError(
        f"Monitor {type(mon).__name__} is not supported by TVB C++ IR."
    )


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
    from tvb.simulator import integrators as tvb_integ

    if profile is None:
        profile = ir.ScientificProfile.ClassicCompat
    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    is_surface = getattr(sim, "surface", None) is not None
    n_steps_resolved = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    model = sim.model
    if _model_has_nonint_vars(model):
        raise NotImplementedError(
            f"Model {type(model).__name__} has non-integrated state variables "
            "(has_nonint_vars=True), which are not supported by classic TVB C++ IR."
        )
    # R5-M1: Enforce history hook/type validation at the direct lowering boundary too.
    hist_err = _check_classic_history_hooks(sim)
    if hist_err is not None:
        raise ValueError(hist_err)
    model_info = _lookup_model_info(model)
    n_rois = int(sim.connectivity.number_of_regions)
    if is_surface:
        region_mapping = np.ascontiguousarray(
            sim.surface.region_mapping, dtype=np.int32
        ).ravel()
        n_nodes = (
            int(sim.number_of_nodes)
            if getattr(sim, "number_of_nodes", None) is not None
            else int(region_mapping.size)
        )
    else:
        region_mapping = None
        n_nodes = n_rois
    n_modes = int(getattr(model, "number_of_modes", 1))
    dt = float(sim.integrator.dt)

    # ---- SubnetSpec ----
    sn = ir.SubnetSpec()
    sn.name = "classic"
    sn.model_name = model_info.name
    sn.model_id = int(model_info.id)
    if getattr(model_info, "neural_ode_spec", None) is not None:
        sn.neural_ode = model_info.neural_ode_spec
    sn.n_nodes = n_nodes
    sn.n_modes = n_modes
    sn.dt = dt
    if getattr(sim, "history", None) is not None and getattr(sim.history, "buffer", None) is not None:
        sn.min_horizon = int(sim.history.buffer.shape[0])
    sn.integrator = _lower_integrator(sim.integrator)
    sn.params = _pack_model_params(model, n_nodes, model_info).ravel()

    expected_derived = _expected_derived_size(model_info, n_modes)
    if expected_derived > 0:
        packed_derived = np.ascontiguousarray(
            dfungen.pack_derived_data(model), dtype=np.float32
        ).ravel()
        if packed_derived.size != expected_derived:
            raise ValueError(
                f"{model_info.name}: packed derived_data size ({packed_derived.size}) "
                f"!= expected ({expected_derived}) for number_of_modes={n_modes}."
            )
        if not np.all(np.isfinite(packed_derived)):
            raise ValueError(
                f"{model_info.name}: packed derived_data contains non-finite values."
            )
        sn.derived_data = packed_derived

    sv_mask = getattr(model, "state_variable_mask", None)
    if sv_mask is not None:
        mask_bool = np.asarray(sv_mask, dtype=bool).ravel()
        if mask_bool.size == int(model_info.n_svar) and not np.all(mask_bool):
            sn.state_variable_mask = np.ascontiguousarray(mask_bool, dtype=np.uint8)

    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        sn.noise = _lower_noise(
            sim.integrator.noise,
            int(model_info.n_svar),
            n_nodes,
            n_modes,
            rng_mode=rng_mode,
            state_variable_mask=sv_mask,
            classic_broadcast=True,
        )

    sv_lo, sv_hi = _extract_sv_bounds(
        model, int(model_info.n_svar), integrator=sim.integrator, prefer_cached=True
    )
    if sv_lo is not None:
        sn.sv_lo = sv_lo
        sn.sv_hi = sv_hi

    clamp_idx, clamp_val = _extract_clamps(
        sim.integrator,
        n_nodes,
        n_modes,
        n_svar=int(model_info.n_svar),
        prefer_cached=True,
    )
    if clamp_idx:
        sn.clamp_idx = clamp_idx
        sn.clamp_val = clamp_val

    sn.voi_specs = _extract_voi_specs(model)

    if is_surface:
        sn.surface_map = ir.SurfaceRegionMapSpec(
            n_rois=n_rois,
            n_vertices=int(sim.surface.number_of_vertices),
            region_mapping=region_mapping,
        )
        if _model_uses_local_coupling(model_info):
            lc_mat = sim.surface.prepare_local_coupling(n_nodes)
            if lc_mat is not None and not isinstance(lc_mat, (int, float)):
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

    # Optional classic stimulus -> StimTarget.StateDerivative
    if getattr(sim, "stimulus", None) is not None:
        from tvb.datatypes import patterns as tvb_patterns

        stim = sim.stimulus
        stim_err = _check_classic_stimulus_hooks(stim)
        if stim_err is not None:
            raise NotImplementedError(stim_err)
        if getattr(stim, "_spatial_pattern", None) is None and hasattr(stim, "configure_space"):
            if is_surface:
                stim.configure_space(region_mapping=sim.surface.region_mapping)
            else:
                stim.configure_space()
        spatial = np.ascontiguousarray(stim.spatial_pattern, dtype=np.float32).ravel()
        if (
            is_surface
            and isinstance(stim, tvb_patterns.StimuliSurface)
            and spatial.size == int(sim.surface.number_of_vertices)
            and spatial.size < n_nodes
        ):
            padded = np.zeros(n_nodes, dtype=np.float32)
            padded[: spatial.size] = spatial
            spatial = padded
        if spatial.size != n_nodes:
            raise ValueError(
                f"Classic stimulus spatial_pattern size {spatial.size} != n_nodes ({n_nodes})."
            )
        start_step = int(sim.current_step)
        cont_flag = bool(continuous_stimulus)
        t0 = float(stim_t0) if stim_t0 is not None else 0.0
        step_offset = start_step if cont_flag else 0
        target_indices = list(dict.fromkeys(int(i) for i in np.atleast_1d(model.stvar)))
        temporal_eq_obj = getattr(stim, "temporal", None)
        # R5-B1: For ordinary non-continuous ClassicCompat runs, pack Python's
        # prepared `stim.temporal_pattern` for discontinuous/modulo PulseTrain
        # so C++ consumes the exact same stimulus samples at onset/period/
        # pulse-width boundaries (avoiding std::fmod vs NumExpr discrepancies),
        # while keeping analytic evaluation for smooth analytic equations and
        # explicitly continuous IR paths.
        use_analytic_stim = _is_stock_analytic_temporal_equation(temporal_eq_obj) and (
            cont_flag or type(temporal_eq_obj).__name__ != "PulseTrain"
        )
        if use_analytic_stim:
            if n_steps_resolved > 0 and hasattr(stim, "configure_time"):
                if not cont_flag and stim_t0 is None:
                    py_time = np.r_[0.0 : float(sim.simulation_length) : dt]
                    if len(py_time) >= n_steps_resolved:
                        time_grid = py_time
                    else:
                        time_grid = t0 + (
                            step_offset + np.arange(n_steps_resolved, dtype=np.float64)
                        ) * dt
                else:
                    time_grid = t0 + (
                        step_offset + np.arange(n_steps_resolved, dtype=np.float64)
                    ) * dt
                stim.configure_time(time_grid.reshape((1, -1)))
            sn.stimuli = [
                ir.StimSpec(
                    target=ir.StimTarget.StateDerivative,
                    target_indices=target_indices,
                    spatial_weights=spatial,
                    discrete_temporal=np.zeros(0, dtype=np.float32),
                    continuous_time=cont_flag,
                    use_analytic_temporal=True,
                    temporal_eq=_lower_equation(temporal_eq_obj),
                    stim_dt=dt,
                    stim_t0=t0,
                )
            ]
        else:
            if n_steps_resolved > 0:
                if not cont_flag and stim_t0 is None:
                    py_time = np.r_[0.0 : float(sim.simulation_length) : dt]
                    if len(py_time) >= n_steps_resolved:
                        time_grid = py_time
                    else:
                        time_grid = t0 + (
                            step_offset + np.arange(n_steps_resolved, dtype=np.float64)
                        ) * dt
                else:
                    time_grid = t0 + (
                        step_offset + np.arange(n_steps_resolved, dtype=np.float64)
                    ) * dt
                stim.configure_time(time_grid.reshape((1, -1)))
                temporal = np.ascontiguousarray(stim.temporal_pattern, dtype=np.float32).ravel()
                if not cont_flag and stim_t0 is None and temporal.size > n_steps_resolved:
                    temporal = np.ascontiguousarray(temporal[:n_steps_resolved], dtype=np.float32)
            else:
                temporal = np.zeros(0, dtype=np.float32)
            st_spec = ir.StimSpec(
                ir.StimTarget.StateDerivative,
                target_indices,
                spatial,
                temporal,
                cont_flag,
            )
            st_spec.discrete_step_offset = int(step_offset)
            sn.stimuli = [st_spec]

    # ---- ProjectionSpec (long-range connectivity) ----
    model_cvars = [int(c) for c in np.atleast_1d(model.cvar)]
    if len(set(model_cvars)) != len(model_cvars):
        raise ValueError(
            f"Model {type(model).__name__}.cvar contains duplicate indices {model_cvars}."
        )
    if (
        type(model).__name__ != "Hopfield"
        and len(model_cvars) < len(getattr(model, "coupling_terms", ()))
    ):
        raise ValueError(
            f"Model {type(model).__name__}.cvar length ({len(model_cvars)}) is less than "
            f"coupling_terms ({len(getattr(model, 'coupling_terms', ()))})."
        )
    if len(model_cvars) > int(model_info.n_cvar):
        raise ValueError(
            f"Model {type(model).__name__}.cvar length ({len(model_cvars)}) exceeds "
            f"compiled n_cvar ({int(model_info.n_cvar)})."
        )
    if getattr(sim, "history", None) is not None and getattr(sim.history, "cvars", None) is not None:
        hist_cvars_cfg = [int(c) for c in np.atleast_1d(sim.history.cvars).ravel()]
        if list(model_cvars) != hist_cvars_cfg:
            raise ValueError(
                f"Simulator.model.cvar ({list(model_cvars)}) does not match "
                f"configured history.cvars ({hist_cvars_cfg}); re-run sim.configure()."
            )
    coupling_kind, coupling_params = _pack_classic_coupling(
        sim.coupling,
        n_src_cvars=len(model_cvars),
        broadcast_shape=(len(model_cvars), n_rois, n_modes),
    )
    if (
        coupling_kind == ir.CouplingKind.PreSigmoidalClassicDynamic
        and int(model_info.n_cvar) != 2
    ):
        raise ValueError(
            f"PreSigmoidal(dynamic=True) requires model compiled n_cvar == 2, "
            f"got {int(model_info.n_cvar)} for {type(model).__name__}."
        )
    w_data, indices, indptr, idelays = _classic_history_to_csr(sim)
    from tvb.simulator import coupling as tvb_coupling

    lengths_data = np.empty(0, dtype=np.float32)
    cv_val = 0.0
    if not isinstance(sim.coupling, tvb_coupling.PreSigmoidal) or w_data.size > 0:
        conn_obj = getattr(sim, "connectivity", None)
        tl = getattr(conn_obj, "tract_lengths", None)
        if tl is not None and tl.ndim == 2 and tl.shape[0] == n_rois and w_data.size > 0:
            l_chunks = []
            for r_idx in range(n_rois):
                cols = indices[indptr[r_idx] : indptr[r_idx + 1]]
                if cols.size:
                    l_chunks.append(np.asarray(tl[r_idx, cols], dtype=np.float32))
            if l_chunks:
                lengths_data = np.ascontiguousarray(np.concatenate(l_chunks), dtype=np.float32)
        sp_raw = getattr(conn_obj, "speed", None) if conn_obj is not None else None
        if sp_raw is not None:
            sp_val = float(np.asarray(sp_raw).ravel()[0])
            if np.isfinite(sp_val) and 0.0 < sp_val <= _F32_MAX:
                cv_val = float(np.float32(sp_val))

    channels: List[ir.ChannelSpec] = []
    if coupling_kind == ir.CouplingKind.PreSigmoidalClassicDynamic:
        channels.append(
            ir.ChannelSpec(
                [int(model_cvars[0]), int(model_cvars[1])],
                0,
                1.0,
                int(model_cvars[0]),
            )
        )
    elif coupling_kind == ir.CouplingKind.SigmoidalJansenRit:
        # Match classic Coupling.__call__ broadcasting (to, 1, from, mode) across all cvar slots.
        for ci in range(len(model_cvars)):
            channels.append(
                ir.ChannelSpec(
                    list(model_cvars),
                    ci,
                    1.0,
                    model_cvars[0] if model_cvars else 0,
                )
            )
    else:
        for slot_i, sv in enumerate(model_cvars):
            channels.append(ir.ChannelSpec([sv], slot_i, 1.0, sv))

    proj = ir.ProjectionSpec()
    proj.name = "connectivity"
    proj.src_subnet = 0
    proj.tgt_subnet = 0
    proj.weights = w_data
    proj.indices = indices
    proj.indptr = indptr
    proj.idelays = idelays
    if (
        lengths_data.size == w_data.size
        and lengths_data.size > 0
        and np.any(lengths_data != 0)
        and np.all(np.isfinite(lengths_data))
        and np.all(lengths_data >= 0.0)
    ):
        proj.lengths = lengths_data
    proj.cv = float(cv_val)
    proj.channels = channels
    proj.coupling_kind = coupling_kind
    proj.coupling_params = coupling_params
    proj.scale = 1.0
    if n_modes > 1:
        proj.mode_map = np.eye(n_modes, dtype=np.float32).ravel()
    if is_surface:
        proj.src_history_space = ir.SpaceKind.RoiPooled
        proj.tgt_state_space = ir.SpaceKind.RoiPooled
        proj.csr_row_space = ir.SpaceKind.RoiPooled
        proj.csr_col_space = ir.SpaceKind.RoiPooled
        proj.broadcast_space = ir.SpaceKind.Node

    net_spec = ir.NetworkSpec()
    net_spec.subnets = [sn]
    net_spec.projections = [proj]
    net_spec.coupling_schedule = coupling_schedule
    net_spec.profile = profile

    # ---- MonitorSpecs ----
    mon_mode_red = ir.ModeReduction.Preserve
    mon_specs: List[ir.MonitorSpec] = [
        _lower_monitor(
            mon,
            profile=profile,
            scope=ir.MonitorScope.Global,
            subnet_idx=0,
            mode_reduction=mon_mode_red,
            sim=sim,
            dt_fallback=dt,
            rng_mode=rng_mode,
            total_global_nodes=n_nodes,
        )
        for mon in (sim.monitors or ())
    ]

    return net_spec, mon_specs, n_steps_resolved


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
    from tvb.simulator import integrators as tvb_integ

    if profile is None:
        profile = ir.ScientificProfile.ClassicCompat
    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    if simulation_length is not None:
        sim.simulation_length = float(simulation_length)

    net_spec, mon_specs, n_steps_resolved = lower_classic_simulator(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        profile=profile,
        coupling_schedule=coupling_schedule,
        continuous_stimulus=continuous_stimulus,
        stim_t0=stim_t0,
        rng_mode=rng_mode,
    )

    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    runner = ir.IrRunner(compiled_net, mon_plan)

    # Seed state and circular history buffer from classic Simulator attributes.
    x0 = np.ascontiguousarray(sim.current_state, dtype=np.float32)
    sim_cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    compiled_sn = compiled_net.subnets[0]
    hist_cvars = list(getattr(compiled_sn, "hist_cvars", sorted(set(sim_cvars))))
    hist_n_nodes = int(
        getattr(compiled_sn, "hist_n_nodes", sim.connectivity.number_of_regions)
    )

    if hist_cvars:
        src_idx = [sim_cvars.index(sv) for sv in hist_cvars]
        hist_in = np.ascontiguousarray(
            sim.history.buffer[:, src_idx, :, :], dtype=np.float32
        )
    else:
        hist_in = np.zeros(
            (
                int(sim.history.n_time),
                0,
                hist_n_nodes,
                int(sim.model.number_of_modes),
            ),
            dtype=np.float32,
        )

    init_step = int(sim.current_step)
    runner.set_initial_history(
        0,
        hist_in,
        x0,
        init_step,
        stim_step_init=0,
        hist_is_cvars_only=True,
        classic_circular=True,
    )

    # Seed stateful monitors from their authoritative Python buffers:
    #  - WindowAvgMon (ClassicZeroInitWindow): mon._stock
    #  - WindowAvgMon (WindowAverage / UnifiedV2): mon._cpp_window_state on continuation
    #  - HrfBoldMon (Bold / BoldRegionROI): mon._stock + mon._interim_stock (B1)
    #  - ProjectionMon (Projection / EEG / MEG / iEEG): mon._state / _cpp_proj_state
    #    + obsnoise RNG/philox_step/_eta (B2 / R1-B4 / R1-B5)
    classic_stock_kinds = _classic_stock_monitor_kinds()
    bold_kinds = _bold_monitor_kinds()
    proj_kinds = _projection_monitor_kinds()
    compiled_mons = list(runner.monitor_plan.monitors)
    cur_calls = int(getattr(sim, "calls", 0))
    for mi, (mon, mspec) in enumerate(zip(sim.monitors or (), mon_specs)):
        if (
            mspec.sample_mode == ir.SampleMode.ClassicZeroInitWindow
            and mspec.kind in classic_stock_kinds
        ):
            stock_in = np.ascontiguousarray(mon._stock, dtype=np.float32)
            runner.set_monitor_classic_stock(mi, stock_in, init_step)
        elif (
            mspec.sample_mode == ir.SampleMode.WindowAverage
            and mspec.kind in classic_stock_kinds
            and hasattr(runner, "set_monitor_window_state")
        ):
            saved_ws = getattr(mon, "_cpp_window_state", None)
            if (
                isinstance(saved_ws, dict)
                and saved_ws.get("sim_id") == id(sim)
                and saved_ws.get("step") == init_step
                and saved_ws.get("sample_mode") == mspec.sample_mode
                and cur_calls >= int(saved_ws.get("calls", 0))
                and saved_ws.get("state") is not None
            ):
                runner.set_monitor_window_state(mi, saved_ws["state"])
        elif mspec.kind in bold_kinds and hasattr(runner, "set_monitor_bold_state"):
            raw_hrf_stock = getattr(mon, "_stock", None)
            raw_interim_stock = getattr(mon, "_interim_stock", None)
            if raw_hrf_stock is not None and raw_interim_stock is not None:
                cm = compiled_mons[mi]
                ii = int(getattr(cm, "interim_istep", 0) or 0)
                interim_cnt = (init_step % ii) if ii > 0 else 0
                runner.set_monitor_bold_state(
                    mi,
                    np.ascontiguousarray(raw_hrf_stock, dtype=np.float64),
                    np.ascontiguousarray(raw_interim_stock, dtype=np.float64),
                    init_step,
                    interim_cnt,
                )
        elif mspec.kind in proj_kinds and hasattr(runner, "set_monitor_projection_state"):
            cm = compiled_mons[mi]
            n_voi_m = int(cm.n_voi)
            n_sens_m = int(cm.n_sensors)
            istep_m = max(1, int(cm.istep))
            accum_in = None
            if mspec.sample_mode == ir.SampleMode.WindowAverage:
                saved_ps = getattr(mon, "_cpp_proj_state", None)
                if (
                    isinstance(saved_ps, dict)
                    and saved_ps.get("sim_id") == id(sim)
                    and saved_ps.get("step") == init_step
                    and saved_ps.get("sample_mode") == mspec.sample_mode
                    and cur_calls >= int(saved_ps.get("calls", 0))
                ):
                    accum_in = np.ascontiguousarray(
                        saved_ps["accum"], dtype=np.float64
                    )
                    accum_count_in = int(saved_ps["accum_count"])
                    m_step_in = int(saved_ps["m_step"])
                else:
                    # Fresh UnifiedV2 run: start complete-window accumulation at 0.
                    accum_in = None
                    accum_count_in = 0
                    m_step_in = 0
            else:
                raw_state = getattr(mon, "_state", None)
                if raw_state is not None:
                    st_arr = np.asarray(raw_state, dtype=np.float64)
                    if st_arr.shape == (n_sens_m, n_voi_m):
                        accum_in = np.ascontiguousarray(st_arr.T, dtype=np.float64)
                    elif st_arr.shape == (n_voi_m, n_sens_m):
                        accum_in = np.ascontiguousarray(st_arr, dtype=np.float64)
                accum_count_in = init_step % istep_m
                m_step_in = init_step

            mt_in = None
            eta_in = None
            obs = getattr(mon, "obsnoise", None)
            if obs is not None:
                if rng_mode == "numpy":
                    rs_obs = getattr(obs, "random_stream", None)
                    if rs_obs is not None:
                        mt_in = _extract_mt_state(rs_obs)
                ntau_obs = float(np.asarray(getattr(obs, "ntau", 0.0)).ravel()[0])
                if ntau_obs > 0.0:
                    raw_eta = getattr(obs, "_eta", None)
                    if raw_eta is not None:
                        eta_arr = np.asarray(raw_eta, dtype=np.float64)
                        if n_voi_m > 0 and n_sens_m > 0:
                            eta_in = _broadcast_obs_eta(eta_arr, n_sens_m, n_voi_m)
                        else:
                            eta_in = np.ascontiguousarray(eta_arr, dtype=np.float64)
            saved_pm = getattr(mon, "_cpp_philox_meta", None)
            is_philox_cont = (
                isinstance(saved_pm, dict)
                and saved_pm.get("sim_id") == id(sim)
                and saved_pm.get("step") == init_step
                and cur_calls >= int(saved_pm.get("calls", 0))
            )
            philox_step_in = (
                int(getattr(mon, "_cpp_philox_step", 0)) if is_philox_cont else 0
            )
            runner.set_monitor_projection_state(
                mi,
                accum=accum_in,
                accum_count=accum_count_in,
                m_step=m_step_in,
                mt_state=mt_in,
                ou_eta=eta_in,
                philox_step=philox_step_in,
            )

    # Seed stochastic NumPyMT19937 RNG (numpy mode) and coloured OU _eta (both modes) on entry.
    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        nz = sim.integrator.noise
        if rng_mode == "numpy":
            rs = getattr(nz, "random_stream", None)
            if rs is not None and hasattr(runner, "set_mt_state"):
                runner.set_mt_state(0, _extract_mt_state(rs))
        ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
        if ntau > 0.0 and hasattr(runner, "set_ou_eta"):
            eta = getattr(nz, "_eta", None)
            if eta is not None:
                runner.set_ou_eta(0, np.ascontiguousarray(eta, dtype=np.float64).ravel())

    return runner, compiled_net, mon_specs, n_steps_resolved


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
    sim_cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    hist_cvars = list(getattr(compiled_sn, "hist_cvars", sorted(set(sim_cvars))))

    sim.current_step = int(runner.t_abs)
    st_f64 = np.asarray(runner.state(0), dtype=np.float64)
    if (
        sim.current_state is not None
        and np.asarray(sim.current_state).shape == st_f64.shape
    ):
        sim.current_state[...] = st_f64.astype(sim.current_state.dtype, copy=False)
    else:
        sim.current_state = st_f64.copy()

    n_time = int(sim.history.buffer.shape[0])
    h_cap = getattr(compiled_sn, "H_cap", None)
    if hist_cvars:
        # O(1) incremental history update on single-step Raw yields (non-surface):
        # only slot `cur_step % n_time` changed and equals `current_state[sim_cvars]`.
        if (
            steps_since_sync == 1
            and getattr(sim, "surface", None) is None
            and sim.history.buffer.shape[2] == st_f64.shape[1]
        ):
            cur_slot = int(runner.t_abs) % n_time
            for k, sv in enumerate(sim_cvars):
                sim.history.buffer[cur_slot, k, :, :] = st_f64[sv, :, :].astype(
                    sim.history.buffer.dtype, copy=False
                )
        elif steps_since_sync == 0:
            pass
        elif h_cap is None or n_time <= int(h_cap):
            exported = np.asarray(
                runner.export_classic_history(0, n_time), dtype=sim.history.buffer.dtype
            )
            for k, sv in enumerate(sim_cvars):
                hc_i = hist_cvars.index(sv)
                sim.history.buffer[:, k, :, :] = exported[:, hc_i, :, :]
        else:
            n_export = int(h_cap)
            exported = np.asarray(
                runner.export_classic_history(0, n_export), dtype=sim.history.buffer.dtype
            )
            cur_s = int(runner.t_abs)
            for d in range(n_export):
                src_slot = (cur_s - d) % n_export
                dst_slot = (cur_s - d) % n_time
                for k, sv in enumerate(sim_cvars):
                    hc_i = hist_cvars.index(sv)
                    sim.history.buffer[dst_slot, k, :, :] = exported[src_slot, hc_i, :, :]

    classic_stock_kinds = _classic_stock_monitor_kinds()
    bold_kinds = _bold_monitor_kinds()
    proj_kinds = _projection_monitor_kinds()
    cur_calls = int(getattr(sim, "calls", 0))
    cur_step = int(runner.t_abs)
    for mi, (mon, mspec) in enumerate(zip(sim.monitors or (), mon_specs)):
        if (
            mspec.sample_mode == ir.SampleMode.ClassicZeroInitWindow
            and mspec.kind in classic_stock_kinds
        ):
            exported_stock = runner.export_monitor_classic_stock(mi)
            mon._stock[:] = np.asarray(
                exported_stock, dtype=mon._stock.dtype
            ).reshape(mon._stock.shape)
        elif (
            mspec.sample_mode == ir.SampleMode.WindowAverage
            and mspec.kind in classic_stock_kinds
            and hasattr(runner, "export_monitor_window_state")
        ):
            ws = runner.export_monitor_window_state(mi)
            mon._cpp_window_state = {
                "sim_id": id(sim),
                "step": cur_step,
                "calls": cur_calls,
                "sample_mode": mspec.sample_mode,
                "state": ws,
            }
        elif mspec.kind in bold_kinds and hasattr(runner, "export_monitor_bold_state"):
            bs = runner.export_monitor_bold_state(mi)
            if getattr(mon, "_stock", None) is not None:
                mon._stock[:] = np.asarray(
                    bs.hrf_stock, dtype=mon._stock.dtype
                ).reshape(mon._stock.shape)
            if getattr(mon, "_interim_stock", None) is not None:
                mon._interim_stock[:] = np.asarray(
                    bs.interim_stock, dtype=mon._interim_stock.dtype
                ).reshape(mon._interim_stock.shape)
        elif mspec.kind in proj_kinds and hasattr(runner, "export_monitor_projection_state"):
            ps = runner.export_monitor_projection_state(mi)
            acc_arr = np.asarray(ps.accum, dtype=np.float64)
            if getattr(mon, "_state", None) is not None:
                mon._state[:] = np.asarray(
                    acc_arr.T, dtype=mon._state.dtype
                ).reshape(mon._state.shape)
            if mspec.sample_mode == ir.SampleMode.WindowAverage:
                mon._cpp_proj_state = {
                    "sim_id": id(sim),
                    "step": cur_step,
                    "calls": cur_calls,
                    "sample_mode": mspec.sample_mode,
                    "accum": acc_arr.copy(),
                    "accum_count": int(ps.accum_count),
                    "m_step": int(ps.m_step),
                }
            mon._cpp_philox_step = int(getattr(ps, "philox_step", 0))
            mon._cpp_philox_meta = {
                "sim_id": id(sim),
                "step": cur_step,
                "calls": cur_calls,
            }
            obs = getattr(mon, "obsnoise", None)
            if obs is not None:
                if rng_mode == "numpy" and bool(getattr(ps, "has_mt", False)):
                    rs_obs = getattr(obs, "random_stream", None)
                    if rs_obs is not None:
                        mt = ps.mt_state
                        rs_obs.set_state(
                            (
                                "MT19937",
                                np.ascontiguousarray(mt.key, dtype=np.uint32),
                                int(mt.pos),
                                int(mt.has_gauss),
                                float(mt.cached_gauss),
                            )
                        )
                eta_out = np.asarray(ps.ou_eta, dtype=np.float64)
                if eta_out.size > 0:
                    obs._eta = eta_out.copy()

    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        _sync_noise_from_runner(
            sim.integrator.noise,
            runner,
            0,
            compiled_sn,
            sim.model,
            sync_mt=(rng_mode == "numpy"),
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
    if profile is None:
        profile = ir.ScientificProfile.ClassicCompat
    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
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

    remaining = int(n_steps_resolved)
    try:
        while remaining > 0:
            if int(getattr(sim, "_cpp_run_epoch", 0)) != run_epoch:
                raise RuntimeError(
                    "Classic C++ slice iterator was superseded by a newer run "
                    "on the same Simulator instance."
                )
            take = min(chunk, remaining)
            before = int(runner.t_abs)
            if progress_cb is None:
                runner.advance(take)
            else:
                runner.advance(take, progress_cb=progress_cb)
            done = int(runner.t_abs) - before
            drained = runner.drain()
            yield drained
            if int(getattr(sim, "_cpp_run_epoch", 0)) != run_epoch:
                raise RuntimeError(
                    "Classic C++ slice iterator was superseded by a newer run "
                    "on the same Simulator instance."
                )
            remaining -= done
            if done < take:
                break
    finally:
        if (
            int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch
            and not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error())
        ):
            _sync_classic_simulator_from_runner(
                sim, runner, compiled_net, mon_specs, rng_mode
            )


_CLASSIC_UNSUPPORTED_MONITOR_NAMES = frozenset(
    {
        "RawVoi",
        "ProgressLogger",
        "SphericalEEG",
        "SphericalMEG",
        "SphericaliEEG",
        "BalloonWindkessel",
    }
)

_WINDOW_ACCUM_MONITOR_KIND_NAMES = (
    "TemporalAverage",
    "GlobalAverage",
    "SpatialAverage",
    "AfferentCouplingTemporalAverage",
)


def _window_accum_monitor_kinds():
    """Return ``ir.MonitorKind`` values whose ``SampleMode.WindowAverage`` counts from 0."""
    kinds = set()
    for name in _WINDOW_ACCUM_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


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
    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import noise as tvb_noise

    if noise is None:
        reasons.append(f"{label} is not configured")
        return
    if isinstance(noise, ir_mod.NoiseSpec):
        return

    n_cls = type(noise)
    supported_noise = (tvb_noise.Additive, tvb_noise.Multiplicative)
    n_base = None
    for base in n_cls.__mro__:
        if base in supported_noise:
            n_base = base
            break
    if n_base is None:
        reasons.append(
            f"Unsupported {label} class {n_cls.__name__}; expected Additive or Multiplicative"
        )
        return

    overridden = [
        attr
        for attr in (
            "generate",
            "gfun",
            "white",
            "coloured",
            "configure_white",
            "configure_coloured",
        )
        if getattr(n_cls, attr, None) is not getattr(n_base, attr, None)
        or attr in vars(noise)
    ]
    if overridden:
        reasons.append(
            f"Custom {label} subclass {n_cls.__name__} overrides "
            f"{', '.join(overridden)} relative to {n_base.__name__}"
        )
        return

    # R2-07: Require exact stock np.random.RandomState under rng_mode='numpy'.
    if rng_mode == "numpy":
        rs = getattr(noise, "random_stream", None)
        if rs is not None:
            if type(rs) is not np.random.RandomState:
                reasons.append(
                    f"{label}.random_stream is custom subclass {type(rs).__name__} "
                    "(expected exact numpy.random.RandomState under rng_mode='numpy')"
                )
                return
            rs_dict = getattr(rs, "__dict__", None)
            if rs_dict and ("normal" in rs_dict or "standard_normal" in rs_dict):
                reasons.append(
                    f"{label}.random_stream has instance-level override of normal/standard_normal"
                )
                return
            try:
                mt_algo, mt_key, mt_pos, mt_hg, mt_cg = rs.get_state()
                if mt_algo != "MT19937":
                    reasons.append(
                        f"{label}.random_stream algorithm {mt_algo!r} != 'MT19937'"
                    )
                    return
                if int(mt_pos) < 0 or int(mt_pos) > 624 or len(mt_key) != 624:
                    reasons.append(
                        f"{label}.random_stream has invalid MT19937 pos/key state"
                    )
                    return
                if int(mt_hg) not in (0, 1):
                    reasons.append(
                        f"{label}.random_stream has unsupported has_gauss={mt_hg!r}"
                    )
                    return
                if int(mt_hg) == 1 and not math.isfinite(float(mt_cg)):
                    reasons.append(
                        f"{label}.random_stream has non-finite active cached_gauss={mt_cg!r}"
                    )
                    return
            except Exception as exc:
                reasons.append(f"Invalid {label}.random_stream state: {exc}")
                return

    # Validate ntau (finite, >= 0, scalar) and configured dt / _eta consistency (M-05).
    ntau_raw = getattr(noise, "ntau", 0.0)
    ntau_f: Optional[float] = None
    try:
        ntau_arr = np.asarray(ntau_raw, dtype=np.float64).ravel()
        if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
            reasons.append(f"{label}.ntau must be a finite scalar >= 0, got {ntau_raw!r}")
        else:
            ntau_f = float(ntau_arr[0])
    except (ValueError, TypeError) as exc:
        reasons.append(f"Invalid {label}.ntau: {exc}")

    noise_dt = getattr(noise, "dt", None)
    if dt_val is not None and noise_dt is not None:
        try:
            ndt_f = float(noise_dt)
            if not math.isfinite(ndt_f) or abs(ndt_f - float(dt_val)) > 1e-12 * max(1.0, float(dt_val)):
                reasons.append(
                    f"{label}.dt ({ndt_f}) != expected dt ({float(dt_val)}); re-run sim.configure()"
                )
        except (ValueError, TypeError):
            reasons.append(f"Invalid {label}.dt: {noise_dt!r}")

    if ntau_f is not None and ntau_f > 0.0:
        eta_val = getattr(noise, "_eta", None)
        if eta_val is None:
            reasons.append(f"Coloured {label}._eta is not configured (call configure_coloured/sim.configure())")
        else:
            eta_arr = np.asarray(eta_val)
            if not np.all(np.isfinite(eta_arr)):
                reasons.append(f"Coloured {label}._eta contains non-finite values")
            elif expected_shape is not None and tuple(eta_arr.shape) != tuple(expected_shape):
                reasons.append(
                    f"Coloured {label}._eta shape {tuple(eta_arr.shape)} != expected {tuple(expected_shape)}"
                )
            elif is_obsnoise and obs_shape is not None and obs_shape[1] > 0:
                n_voi_o, n_sens_o = int(obs_shape[0]), int(obs_shape[1])
                valid_obs_shapes = {
                    (n_sens_o, n_voi_o),
                    (n_sens_o, 1),
                    (1, n_voi_o),
                    (1, 1),
                }
                if n_voi_o == 1:
                    valid_obs_shapes.add((n_sens_o,))
                if tuple(eta_arr.shape) not in valid_obs_shapes:
                    reasons.append(
                        f"Coloured {label}._eta shape {tuple(eta_arr.shape)} incompatible with obsnoise shape {obs_shape}"
                    )
        if dt_val is not None and getattr(noise, "_E", None) is not None:
            try:
                e_cached = float(np.asarray(noise._E).ravel()[0])
                e_expected = math.exp(-float(dt_val) / ntau_f)
                if not math.isfinite(e_cached) or abs(e_cached - e_expected) > 1e-6 * max(1.0, abs(e_expected)):
                    reasons.append(
                        f"Coloured {label}._E ({e_cached}) is stale relative to dt/ntau; re-run sim.configure()"
                    )
            except (ValueError, TypeError, IndexError):
                reasons.append(f"Invalid coloured {label}._E")

    # Validate nsig (finite, >= 0, and broadcast-compatible).
    nsig_raw = getattr(noise, "nsig", None)
    if nsig_raw is None:
        if not (is_obsnoise and obs_profile == ir_mod.ScientificProfile.ClassicCompat):
            reasons.append(f"{label}.nsig is not configured")
    else:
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
                    nsig_raw,
                    expected_shape[0],
                    expected_shape[1],
                    expected_shape[2],
                    state_variable_mask=state_variable_mask,
                    classic_broadcast=classic_broadcast,
                )
            elif (
                is_obsnoise
                and obs_profile != ir_mod.ScientificProfile.ClassicCompat
                and obs_shape is not None
                and obs_shape[0] > 0
                and obs_shape[1] > 0
            ):
                n_voi_o, n_sens_o = obs_shape
                if (
                    nsig_arr.size != 1
                    and not (nsig_arr.ndim == 1 and nsig_arr.size in (n_sens_o, n_voi_o))
                    and nsig_arr.shape != (n_sens_o, n_voi_o)
                ):
                    np.broadcast_to(nsig_arr, (n_voi_o, n_sens_o))
        except (ValueError, TypeError) as exc:
            reasons.append(f"Invalid {label}.nsig: {exc}")

    if n_base is tvb_noise.Multiplicative:
        eq = getattr(noise, "b", None)
        if eq is not None and not isinstance(eq, ir_mod.EquationSpec):
            if isinstance(eq, tvb_eq.HRFKernelEquation):
                reasons.append(
                    f"HRFKernelEquation {type(eq).__name__} cannot be used as pointwise "
                    f"Multiplicative {label}.b equation"
                )
                return
            eq_cls = type(eq)
            if not eq_cls.__module__.startswith("tvb.datatypes.equations"):
                stock_eq = next(
                    (
                        b
                        for b in eq_cls.__mro__[1:]
                        if b.__module__.startswith("tvb.datatypes.equations")
                    ),
                    None,
                )
                if stock_eq is None or (
                    getattr(eq_cls, "evaluate", None) is not getattr(stock_eq, "evaluate", None)
                    or "evaluate" in vars(eq)
                ):
                    reasons.append(
                        f"Unsupported custom Multiplicative {label}.b equation {eq_cls.__name__}"
                    )
                    return
            try:
                _lower_equation(eq)
                eq_err = _validate_classic_equation_params(eq, label=f"Multiplicative {label}.b")
                if eq_err is not None:
                    reasons.append(eq_err)
            except (NotImplementedError, ValueError, TypeError) as exc:
                reasons.append(f"Unsupported Multiplicative {label}.b equation: {exc}")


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
    try:
        from tvb.simulator.backend.cpp import _cpp as _ext

        _ir = getattr(_ext, "ir", None)
        if _ir is None:
            return False, ["C++ extension (_cpp) is not available"]
        exec_sup_fn = getattr(_ext, "cpp_executor_supported", None) or getattr(
            _ir, "cpp_executor_supported", None
        )
        if callable(exec_sup_fn) and not bool(exec_sup_fn()):
            return False, [
                "C++ IR executor is not supported on this CPU (requires SSE4.2 or higher)"
            ]
    except ImportError:
        return False, ["C++ extension (_cpp) is not available"]

    from tvb.datatypes import equations as tvb_eq
    from tvb.datatypes import patterns as tvb_patterns
    from tvb.simulator import coupling as tvb_coupling
    from tvb.simulator import integrators as tvb_integ
    from tvb.simulator import models as tvb_models
    from tvb.simulator import monitors as tvb_mon
    from tvb.simulator.models import base as tvb_model_base
    from tvb.simulator.simulator import Simulator as _StockSimulator

    reasons: List[str] = []

    # 0. Simulator subclass / instance hook overrides (Sol-B2)
    sim_cls = type(sim)
    sim_hook_overrides: List[str] = []
    if getattr(sim_cls, "integrate_next_step", None) is not getattr(
        _StockSimulator, "integrate_next_step", None
    ):
        sim_hook_overrides.append("integrate_next_step")
    elif "integrate_next_step" in vars(sim):
        inst_ins = vars(sim)["integrate_next_step"]
        if inst_ins is not None:
            sim_integ = getattr(sim, "integrator", None)
            sim_model = getattr(sim, "model", None)
            expected_ins = None
            if sim_integ is not None and sim_model is not None:
                expected_ins = (
                    getattr(sim_integ, "integrate_with_update", None)
                    if _model_has_nonint_vars(sim_model)
                    else getattr(sim_integ, "integrate", None)
                )
            elif sim_integ is not None:
                expected_ins = getattr(sim_integ, "integrate", None)
            if inst_ins != expected_ins:
                sim_hook_overrides.append("integrate_next_step")
    for s_hook in (
        "_loop_update_stimulus",
        "_loop_update_history",
        "_loop_compute_node_coupling",
        "_loop_monitor_output",
        "_prepare_stimulus",
        "_prepare_local_coupling",
        "_prepare_history",
        "_prepare_monitors",
    ):
        if (
            getattr(sim_cls, s_hook, None) is not getattr(_StockSimulator, s_hook, None)
            or s_hook in vars(sim)
        ):
            sim_hook_overrides.append(s_hook)
    if sim_hook_overrides:
        reasons.append(
            f"Custom Simulator subclass {sim_cls.__name__} overrides "
            f"{', '.join(sim_hook_overrides)}"
        )

    # a. Simulator configuration state (must be configured before C++ execution)
    hist = getattr(sim, "history", None)
    hist_err = _check_classic_history_hooks(sim)
    if hist_err is not None:
        reasons.append(hist_err)
    if getattr(sim, "current_state", None) is None:
        reasons.append("Simulator.current_state is not configured (call sim.configure() first)")
    if getattr(sim, "number_of_nodes", None) is None:
        reasons.append("Simulator.number_of_nodes is not configured (call sim.configure() first)")
    raw_cur_step = getattr(sim, "current_step", None)
    if raw_cur_step is not None:
        if (
            isinstance(raw_cur_step, (bool, np.bool_))
            or not isinstance(raw_cur_step, (int, np.integer))
            or int(raw_cur_step) < 0
        ):
            reasons.append(
                f"Simulator.current_step must be a non-negative integer (got {raw_cur_step!r})"
            )

    # b. Profile, coupling_schedule, rng_mode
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
        reasons.append(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'"
        )

    # h. Connectivity & Surface (compute n_nodes_hint early for read-only param checks)
    conn = getattr(sim, "connectivity", None)
    surf = getattr(sim, "surface", None)
    n_nodes_hint: Optional[int] = None
    if conn is None or getattr(conn, "weights", None) is None:
        reasons.append("Simulator.connectivity is not configured (missing weights)")
    else:
        w_arr = np.asarray(conn.weights)
        if w_arr.ndim != 2 or w_arr.shape[0] != w_arr.shape[1] or w_arr.shape[0] <= 0:
            reasons.append(f"Simulator.connectivity.weights has invalid shape {w_arr.shape}")
        else:
            n_nodes_hint = int(w_arr.shape[0])
            if not np.all(np.isfinite(w_arr)):
                reasons.append("Simulator.connectivity.weights contains non-finite values")
        idelays_raw = getattr(conn, "idelays", None)
        if idelays_raw is None:
            reasons.append("Simulator.connectivity.idelays is not configured")
        else:
            d_arr = np.asarray(idelays_raw)
            if d_arr.shape != w_arr.shape:
                reasons.append(
                    f"Simulator.connectivity.idelays shape {d_arr.shape} != weights shape {w_arr.shape}"
                )
            elif not np.all(np.isfinite(d_arr)) or np.any(d_arr < 0):
                reasons.append("Simulator.connectivity.idelays must be finite and >= 0")

    if surf is not None:
        rm = getattr(surf, "region_mapping", None)
        if rm is None:
            reasons.append("Simulator.surface is missing region_mapping")
        else:
            rm_surf_arr = np.asarray(rm).ravel()
            n_nodes_hint = int(rm_surf_arr.size)
            n_rois_surf = (
                int(np.asarray(conn.weights).shape[0])
                if (
                    conn is not None
                    and getattr(conn, "weights", None) is not None
                    and np.asarray(conn.weights).ndim == 2
                )
                else None
            )
            if rm_surf_arr.size == 0 or not np.all(np.isfinite(rm_surf_arr)):
                reasons.append("Simulator.surface.region_mapping must be non-empty and finite")
            elif not np.issubdtype(rm_surf_arr.dtype, np.integer):
                reasons.append("Simulator.surface.region_mapping must have integer dtype")
            elif n_rois_surf is not None:
                rm_min = int(np.min(rm_surf_arr))
                rm_max = int(np.max(rm_surf_arr))
                if rm_min < 0 or rm_max >= n_rois_surf:
                    reasons.append(
                        f"Simulator.surface.region_mapping entries [{rm_min}, {rm_max}] "
                        f"out of range [0, {n_rois_surf})"
                    )
                elif (
                    rm_surf_arr.size == n_rois_surf
                    and not np.array_equal(rm_surf_arr, np.arange(rm_surf_arr.size))
                ):
                    # R2-09: Equal vertex/ROI count with non-identity mapping uses unpooled
                    # history in classic Python (state.shape[1] > connectivity.number_of_regions is False).
                    reasons.append(
                        "Surface simulation with n_vertices == n_rois and non-identity "
                        "region_mapping uses unpooled history in classic Python"
                    )
                elif (
                    resolved_profile == _ir.ScientificProfile.ClassicCompat
                    and rm_surf_arr.size > n_rois_surf
                ):
                    surf_roi_counts = np.bincount(
                        rm_surf_arr.astype(np.int64), minlength=n_rois_surf
                    )
                    if np.any(surf_roi_counts == 0):
                        reasons.append(
                            "Classic surface simulation has empty ROI(s) with 0 mapped vertices "
                            "(Python surface_state_to_rois divides by zero -> NaN vs 0.0 in C++)"
                        )
            n_verts_surf = getattr(surf, "number_of_vertices", None)
            if n_verts_surf is not None and int(n_verts_surf) > n_nodes_hint:
                reasons.append(
                    f"Simulator.surface.number_of_vertices ({int(n_verts_surf)}) > "
                    f"region_mapping length ({n_nodes_hint})"
                )
            lc_obj = getattr(surf, "local_connectivity", None)
            if lc_obj is not None and getattr(lc_obj, "matrix", None) is not None:
                lc_mat = lc_obj.matrix
                lc_data = getattr(lc_mat, "data", None)
                if lc_data is not None and not np.all(np.isfinite(lc_data)):
                    reasons.append("Simulator.surface.local_connectivity.matrix contains non-finite values")
            cs_surf = getattr(surf, "coupling_strength", None)
            if cs_surf is not None and not np.all(np.isfinite(np.asarray(cs_surf))):
                reasons.append("Simulator.surface.coupling_strength contains non-finite values")
    if getattr(sim, "number_of_nodes", None) is not None:
        n_nodes_hint = int(sim.number_of_nodes)

    # c. Model
    model = getattr(sim, "model", None)
    model_info = None
    model_n_svar: Optional[int] = None
    model_n_modes: int = 1
    model_cvars: Optional[List[int]] = None
    if model is None:
        reasons.append("Simulator.model is not configured")
    else:
        cls = type(model)
        cls_name = cls.__name__
        is_stock_module = cls.__module__.startswith("tvb.simulator.models.")
        model_rejected = False
        model_n_modes = int(getattr(model, "number_of_modes", 1))

        def _has_custom_instance_dfun(m_obj, m_cls) -> bool:
            if "dfun" not in vars(m_obj):
                return False
            # Stock Hopfield.configure() binds self.dfun = self.dfunDyn when np.any(dynamic).
            if (
                m_cls is tvb_models.Hopfield
                and vars(m_obj).get("dfun") == getattr(m_obj, "dfunDyn", None)
            ):
                return False
            return True

        def _has_custom_instance_observe(m_obj) -> bool:
            if "observe" not in vars(m_obj):
                return False
            obs = vars(m_obj)["observe"]
            code = getattr(obs, "code", None)
            if not isinstance(code, str):
                return True
            try:
                expected_code = _expected_observe_code(m_obj)
            except Exception:
                return True
            return code != expected_code

        # B6: reject non-integrated state variables and update_state_variables_* hooks.
        if _model_has_nonint_vars(model):
            reasons.append(
                f"Model {cls_name} has non-integrated state variables (has_nonint_vars=True)"
            )
            model_rejected = True

        for hook_name in (
            "update_state_variables_before_integration",
            "update_state_variables_after_integration",
        ):
            if (
                getattr(cls, hook_name, None) is not getattr(tvb_model_base.Model, hook_name, None)
                or hook_name in vars(model)
            ):
                reasons.append(
                    f"Model {cls_name} overrides {hook_name}, which is not supported by TVB C++ IR"
                )
                model_rejected = True

        if "update_derived_parameters" in vars(model):
            reasons.append(
                f"Model {cls_name} has instance-level override of update_derived_parameters"
            )
            model_rejected = True

        if not model_rejected:
            if is_stock_module:
                inst_overrides = []
                if _has_custom_instance_dfun(model, cls):
                    inst_overrides.append("dfun")
                if _has_custom_instance_observe(model):
                    inst_overrides.append("observe")
                if inst_overrides:
                    reasons.append(
                        f"Model {cls_name} has instance-level override of {', '.join(inst_overrides)}"
                    )
                    model_rejected = True
                else:
                    try:
                        model_info = _lookup_model_info(model)
                    except (KeyError, ValueError, RuntimeError, NotImplementedError) as exc:
                        reasons.append(str(exc))
                        model_rejected = True
            else:
                stock_base = next(
                    (
                        b
                        for b in cls.__mro__[1:]
                        if b.__module__.startswith("tvb.simulator.models.")
                    ),
                    None,
                )
                overridden = []
                if stock_base is not None:
                    if (
                        getattr(cls, "dfun", None) is not getattr(stock_base, "dfun", None)
                        or _has_custom_instance_dfun(model, cls)
                    ):
                        overridden.append("dfun")
                    if (
                        getattr(cls, "observe", None) is not getattr(stock_base, "observe", None)
                        or _has_custom_instance_observe(model)
                    ):
                        overridden.append("observe")
                    if (
                        getattr(cls, "update_derived_parameters", None)
                        is not getattr(stock_base, "update_derived_parameters", None)
                    ):
                        overridden.append("update_derived_parameters")
                else:
                    if _has_custom_instance_dfun(model, cls):
                        overridden.append("dfun")
                    if _has_custom_instance_observe(model):
                        overridden.append("observe")
                    if (
                        getattr(cls, "update_derived_parameters", None)
                        is not getattr(tvb_model_base.Model, "update_derived_parameters", None)
                    ):
                        overridden.append("update_derived_parameters")

                info_lookup = (
                    _neural_ode_model_info(model)
                    if _is_neural_ode_model(model)
                    else _ir.find_model_by_name(cls_name)
                )
                stock_cls_with_name = getattr(tvb_models, cls_name, None)
                shadows_stock = (
                    isinstance(stock_cls_with_name, type)
                    and stock_cls_with_name is not cls
                    and stock_cls_with_name.__module__.startswith("tvb.simulator.models.")
                )
                if info_lookup is None:
                    if overridden:
                        reasons.append(
                            f"Custom model subclass {cls_name} overrides {', '.join(overridden)} "
                            "and is not registered in TVB C++ ModelRegistry"
                        )
                    else:
                        reasons.append(
                            f"Model {cls_name!r} is not registered in TVB C++ ModelRegistry"
                        )
                    model_rejected = True
                elif shadows_stock and (overridden or not issubclass(cls, stock_cls_with_name)):
                    if overridden:
                        reasons.append(
                            f"Custom model subclass {cls_name} overrides {', '.join(overridden)} "
                            f"relative to stock {stock_cls_with_name.__name__} and cannot be lowered as {info_lookup.name}"
                        )
                    else:
                        reasons.append(
                            f"Custom model class {cls_name} shadows stock tvb.simulator.models.{cls_name} "
                            f"and cannot be lowered as {info_lookup.name}"
                        )
                    model_rejected = True
                elif (
                    overridden
                    and stock_base is not None
                    and stock_base is not tvb_model_base.Model
                    and stock_base.__name__ == cls_name
                ):
                    reasons.append(
                        f"Custom model subclass {cls_name} overrides {', '.join(overridden)} "
                        f"relative to stock {stock_base.__name__} and cannot be lowered as {info_lookup.name}"
                    )
                    model_rejected = True
                else:
                    model_info = info_lookup

        if not model_rejected and model_info is not None:
            model_n_svar = int(model_info.n_svar)
            # R1-B13: Single-mode classic models do not support number_of_modes > 1.
            if cls_name in _SINGLE_MODE_CLASSIC_MODELS and model_n_modes > 1:
                reasons.append(
                    f"Model {cls_name} does not support "
                    f"number_of_modes > 1 (got {model_n_modes})"
                )
            # R2-04: Hopfield dynamic-branch consistency with configured model.dfun.
            if cls is tvb_models.Hopfield or issubclass(cls, tvb_models.Hopfield):
                dyn_raw = getattr(model, "dynamic", None)
                if dyn_raw is not None:
                    dyn_arr = np.asarray(dyn_raw, dtype=np.float64).ravel()
                    dfun_name = getattr(getattr(model, "dfun", None), "__name__", "")
                    if resolved_profile == _ir.ScientificProfile.ClassicCompat:
                        if dfun_name == "dfunDyn":
                            if not np.all(dyn_arr > 0.5):
                                reasons.append(
                                    "Hopfield.dfun is bound to dfunDyn but Hopfield.dynamic "
                                    "contains values <= 0.5 (C++ branches on dynamic > 0.5f)"
                                )
                        elif dfun_name == "dfun":
                            if not np.all(dyn_arr <= 0.5):
                                reasons.append(
                                    "Hopfield.dfun is bound to static dfun but Hopfield.dynamic "
                                    "contains values > 0.5 (call model.configure() first)"
                                )
                        else:
                            reasons.append(
                                f"Hopfield has unexpected bound dfun {dfun_name!r}"
                            )
                    elif dyn_arr.size > 1 and np.any(dyn_arr > 0.5) and np.any(dyn_arr <= 0.5):
                        reasons.append(
                            "Hopfield.dynamic mixes static and dynamic values across nodes"
                        )

            # R2-05: Cached derived-parameter consistency on ZetterbergJansen & EpileptorCodim3*.
            if cls_name == "ZetterbergJansen" and resolved_profile == _ir.ScientificProfile.ClassicCompat:
                try:
                    he = np.asarray(model.He, dtype=np.float64)
                    hi = np.asarray(model.Hi, dtype=np.float64)
                    ke = np.asarray(model.ke, dtype=np.float64)
                    ki = np.asarray(model.ki, dtype=np.float64)
                    checks_zj = (
                        ("Heke", he * ke),
                        ("Hiki", hi * ki),
                        ("ke_2", 2.0 * ke),
                        ("ki_2", 2.0 * ki),
                        ("keke", ke * ke),
                        ("kiki", ki * ki),
                    )
                    for attr_d, expected_d in checks_zj:
                        cached_d = getattr(model, attr_d, None)
                        if cached_d is not None:
                            c_arr = np.asarray(cached_d, dtype=np.float64)
                            if c_arr.shape != expected_d.shape or not np.allclose(
                                c_arr, expected_d, rtol=1e-6, atol=1e-12
                            ):
                                reasons.append(
                                    f"ZetterbergJansen.{attr_d} is stale relative to live He/Hi/ke/ki "
                                    "(call model.configure() after mutating parameters)"
                                )
                                break
                except (ValueError, TypeError, AttributeError):
                    pass

            if cls_name in ("EpileptorCodim3", "EpileptorCodim3SlowMod") and resolved_profile == _ir.ScientificProfile.ClassicCompat:
                # R2-11 / N-05: EpileptorCodim3* N not in {1, 2, 3} sets xs=0 in Python vs N==3 root in C++.
                n_val = getattr(model, "N", None)
                if n_val is not None:
                    n_arr = np.asarray(n_val).ravel()
                    if (
                        n_arr.size == 0
                        or not np.all(np.isfinite(n_arr))
                        or not all(int(v) in (1, 2, 3) and float(v) == int(v) for v in n_arr)
                    ):
                        reasons.append(
                            f"{cls_name}.N must be in {{1, 2, 3}} under ClassicCompat (got {n_arr.tolist()})"
                        )
                # R2-05: Check cached derived vectors (E, F[, G, H, L, M]) match live scalars.
                vec_names = ("E", "F") if cls_name == "EpileptorCodim3" else ("E", "F", "G", "H", "L", "M")
                for vname in vec_names:
                    cached_v = getattr(model, vname, None)
                    if cached_v is not None:
                        try:
                            exp_v = np.concatenate(
                                [
                                    np.asarray(getattr(model, f"{vname}{k}"), dtype=np.float64).ravel()
                                    for k in range(3)
                                ]
                            )
                            c_arr = np.asarray(cached_v, dtype=np.float64).ravel()
                            if c_arr.size != exp_v.size or not np.allclose(
                                c_arr, exp_v, rtol=1e-6, atol=1e-12
                            ):
                                reasons.append(
                                    f"{cls_name}.{vname} is stale relative to {vname}0..{vname}2 "
                                    "(call model.configure() after mutating parameters)"
                                )
                                break
                        except (ValueError, TypeError, AttributeError):
                            pass

            # R2-11: CerebellarMF mixed per-node boolean flags branch globally on [0] in Python.
            if cls_name == "CerebellarMF" and resolved_profile == _ir.ScientificProfile.ClassicCompat:
                for b_attr in ("use_legacy_goc_e_e", "add_noise_mli_pc"):
                    b_val = getattr(model, b_attr, None)
                    if b_val is not None:
                        b_arr = np.asarray(b_val).ravel()
                        if b_arr.size > 1 and not np.all(b_arr == b_arr[0]):
                            reasons.append(
                                f"CerebellarMF.{b_attr} mixes values across nodes "
                                "(Python branches globally on element [0] vs per-node in C++)"
                            )

            # R2-11: KIonEx raises ValueError in Python when number_of_modes > 1.
            if cls_name == "KIonEx" and model_n_modes > 1:
                reasons.append(
                    f"KIonEx does not support number_of_modes > 1 in classic Python (got {model_n_modes})"
                )

            try:
                vspecs = _extract_voi_specs(model)
                if len(vspecs) == 0:
                    reasons.append(f"Model {cls_name}.variables_of_interest must be non-empty")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                reasons.append(f"Unsupported variables_of_interest on {cls_name}: {exc}")

            # Validate model.cvar and model.stvar index bounds (B10), non-emptiness (M-05), and history.cvars sync (R1-B13).
            raw_cvar = getattr(model, "cvar", None)
            if raw_cvar is None:
                reasons.append(f"Model {cls_name}.cvar is not configured")
            else:
                try:
                    cvar_arr = np.atleast_1d(np.asarray(raw_cvar)).ravel()
                    if cvar_arr.size == 0:
                        reasons.append(f"Model {cls_name}.cvar must be non-empty")
                    elif not np.issubdtype(cvar_arr.dtype, np.integer):
                        reasons.append(f"Model {cls_name}.cvar must contain integers")
                    else:
                        model_cvars = [int(c) for c in cvar_arr]
                        bad_c = [c for c in model_cvars if c < 0 or c >= model_n_svar]
                        if len(set(model_cvars)) != len(model_cvars):
                            reasons.append(
                                f"Model {cls_name}.cvar contains duplicate indices {model_cvars}"
                            )
                        if (
                            cls_name != "Hopfield"
                            and len(model_cvars) < len(getattr(model, "coupling_terms", ()))
                        ):
                            reasons.append(
                                f"Model {cls_name}.cvar length ({len(model_cvars)}) is less than "
                                f"coupling_terms ({len(getattr(model, 'coupling_terms', ()))})"
                            )
                        if bad_c:
                            reasons.append(
                                f"Model {cls_name}.cvar contains out-of-range indices {bad_c} "
                                f"for n_svar={model_n_svar}"
                            )
                        elif hist is not None and getattr(hist, "cvars", None) is not None:
                            hist_cvars_list = [
                                int(c) for c in np.atleast_1d(hist.cvars).ravel()
                            ]
                            if list(model_cvars) != hist_cvars_list:
                                reasons.append(
                                    f"Simulator.model.cvar ({list(model_cvars)}) does not match "
                                    f"configured history.cvars ({hist_cvars_list})"
                                )
                except (ValueError, TypeError) as exc:
                    reasons.append(f"Invalid {cls_name}.cvar: {exc}")

            # M-05: Validate current_state 3D shape & history.buffer 4D shape against model/nodes/modes.
            if n_nodes_hint is not None and model_n_svar is not None:
                exp_cs_shape = (int(model_n_svar), int(n_nodes_hint), int(model_n_modes))
                cs_obj = getattr(sim, "current_state", None)
                if cs_obj is not None and tuple(np.asarray(cs_obj).shape) != exp_cs_shape:
                    reasons.append(
                        f"Simulator.current_state shape {tuple(np.asarray(cs_obj).shape)} "
                        f"!= expected 3D shape {exp_cs_shape}"
                    )
                if (
                    hist is not None
                    and getattr(hist, "buffer", None) is not None
                    and np.asarray(hist.buffer).ndim == 4
                    and model_cvars is not None
                    and conn is not None
                    and getattr(conn, "weights", None) is not None
                    and np.asarray(conn.weights).ndim == 2
                ):
                    hb_shape = tuple(np.asarray(hist.buffer).shape)
                    exp_hist_nodes = int(np.asarray(conn.weights).shape[0])
                    if (
                        hb_shape[0] < 1
                        or hb_shape[1] != len(model_cvars)
                        or hb_shape[2] != exp_hist_nodes
                        or hb_shape[3] != int(model_n_modes)
                    ):
                        reasons.append(
                            f"Simulator.history.buffer shape {hb_shape} incompatible with "
                            f"(*, {len(model_cvars)}, {exp_hist_nodes}, {int(model_n_modes)})"
                        )

            raw_stvar = getattr(model, "stvar", None)
            if raw_stvar is not None:
                try:
                    stvar_arr = np.atleast_1d(np.asarray(raw_stvar)).ravel()
                    if not np.issubdtype(stvar_arr.dtype, np.integer):
                        reasons.append(f"Model {cls_name}.stvar must contain integers")
                    else:
                        bad_st = [int(s) for s in stvar_arr if int(s) < 0 or int(s) >= model_n_svar]
                        if bad_st:
                            reasons.append(
                                f"Model {cls_name}.stvar contains out-of-range indices {bad_st} "
                                f"for n_svar={model_n_svar}"
                            )
                except (ValueError, TypeError) as exc:
                    reasons.append(f"Invalid {cls_name}.stvar: {exc}")

            # Read-only parameter check matching _pack_model_params without mutating model.
            parm_names_list = [str(p) for p in model_info.parm_names]
            indexed_counts: Dict[str, int] = {}
            for key in parm_names_list:
                if ":" in key:
                    b_attr, idx_s = key.split(":", 1)
                    indexed_counts[b_attr] = max(indexed_counts.get(b_attr, 0), int(idx_s) + 1)

            derived_slots = _MODEL_DERIVED_PARAM_SLOTS.get(cls_name, ())
            for key in parm_names_list:
                if ":" in key:
                    base_attr, idx_s = key.split(":", 1)
                    idx = int(idx_s)
                    n_coeff = indexed_counts.get(base_attr, idx + 1)
                    raw_attr = getattr(model, base_attr, None)
                    if raw_attr is None:
                        reasons.append(
                            f"Model parameter {cls_name}.{base_attr} is missing or None"
                        )
                        break
                    raw = np.asarray(raw_attr, dtype=np.float32)
                    if not np.all(np.isfinite(raw)):
                        reasons.append(
                            f"Model parameter {cls_name}.{base_attr} contains non-finite values"
                        )
                        break
                    is_zerlaut_poly = (
                        str(model_info.name)
                        in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder")
                        and base_attr in ("P_e", "P_i")
                    )
                    if is_zerlaut_poly:
                        if raw.shape not in ((10,), (10, 1)):
                            reasons.append(
                                f"Model parameter {cls_name}.{base_attr} has unsupported "
                                f"shape {raw.shape}; expected (10,) or (10, 1)"
                            )
                            break
                    elif raw.ndim == 1:
                        if idx >= raw.size:
                            reasons.append(
                                f"Model parameter {cls_name}.{base_attr} index {idx} "
                                f"out of range for shape {raw.shape}"
                            )
                            break
                    elif (
                        raw.ndim == 2
                        and raw.shape[1] == 1
                        and n_coeff > 1
                        and raw.shape[0] >= n_coeff
                        and raw.shape[0] > idx
                    ):
                        # Column vector reshaped by _spatialize_model_parameters when n_nodes == n_coeff (B14).
                        pass
                    elif raw.ndim == 2:
                        if raw.shape[1] <= idx or (
                            n_nodes_hint is not None and raw.shape[0] not in (1, n_nodes_hint)
                        ):
                            reasons.append(
                                f"Model parameter {cls_name}.{base_attr} has incompatible "
                                f"shape {raw.shape} for n_nodes={n_nodes_hint}"
                            )
                            break
                    else:
                        reasons.append(
                            f"Model parameter {cls_name}.{base_attr} has unsupported shape {raw.shape}"
                        )
                        break
                else:
                    val = getattr(model, key, None)
                    if val is None:
                        if key in derived_slots and hasattr(model, "update_derived_parameters"):
                            continue
                        reasons.append(
                            f"Model parameter {cls_name}.{key} is missing or None"
                        )
                        break
                    raw = np.asarray(val, dtype=np.float32)
                    if not np.all(np.isfinite(raw)):
                        reasons.append(
                            f"Model parameter {cls_name}.{key} contains non-finite values"
                        )
                        break
                    flat = raw.ravel()
                    if flat.size != 1 and n_nodes_hint is not None:
                        if not (
                            flat.size == n_nodes_hint
                            and (raw.ndim <= 1 or raw.squeeze().ndim <= 1)
                        ):
                            reasons.append(
                                f"Model parameter {cls_name}.{key} has incompatible "
                                f"shape {raw.shape} for n_nodes={n_nodes_hint}"
                            )
                            break

            # B9: Dynamic derived_data size validation (handles ReducedSet* for any n_modes >= 1).
            if model_n_modes < 1:
                reasons.append(
                    f"Model {cls_name} has invalid number_of_modes={model_n_modes}"
                )
            else:
                try:
                    expected_derived = _expected_derived_size(model_info, model_n_modes)
                except ValueError as exc:
                    reasons.append(str(exc))
                    expected_derived = 0
                if expected_derived > 0:
                    try:
                        packed_derived = np.ascontiguousarray(
                            dfungen.pack_derived_data(model), dtype=np.float32
                        ).ravel()
                        if packed_derived.size != expected_derived:
                            reasons.append(
                                f"Model {cls_name} derived_data size ({packed_derived.size}) "
                                f"!= expected ({expected_derived}) for number_of_modes={model_n_modes}"
                            )
                        elif not np.all(np.isfinite(packed_derived)):
                            reasons.append(
                                f"Model {cls_name} derived_data contains non-finite values"
                            )
                    except (KeyError, ValueError, RuntimeError, AttributeError, NotImplementedError) as exc:
                        reasons.append(
                            f"Failed to pack derived data for {cls_name}: {exc}"
                        )

    # d. Integrator
    integ = getattr(sim, "integrator", None)
    dt_val: Optional[float] = None
    if integ is None:
        reasons.append("Simulator.integrator is not configured")
    else:
        raw_dt = getattr(integ, "dt", None)
        if raw_dt is None or not math.isfinite(float(raw_dt)) or float(raw_dt) <= 0.0:
            reasons.append(f"Simulator.integrator.dt must be finite and > 0, got {raw_dt!r}")
        else:
            dt_val = float(raw_dt)
        integ_cls = type(integ)
        supported_integrators = (
            tvb_integ.EulerDeterministic,
            tvb_integ.EulerStochastic,
            tvb_integ.HeunDeterministic,
            tvb_integ.HeunStochastic,
            tvb_integ.RungeKutta4thOrderDeterministic,
            tvb_integ.Identity,
            tvb_integ.IdentityStochastic,
        )
        if isinstance(integ, tvb_integ.SciPyODEBase):
            reasons.append(
                f"SciPy adaptive integrator {integ_cls.__name__} is not supported by TVB C++ IR"
            )
        else:
            integ_base = next(
                (b for b in integ_cls.__mro__ if b in supported_integrators),
                None,
            )
            if integ_base is None:
                reasons.append(
                    f"Integrator {integ_cls.__name__} is not supported by TVB C++ IR"
                )
            else:
                integ_ov = [
                    meth
                    for meth in (
                        "scheme",
                        "integrate",
                        "integrate_with_update",
                        "bound_state",
                        "clamp_state",
                        "bound_and_clamp",
                        "bound_integration_state",
                        "clamp_integration_state",
                        "integration_bound_and_clamp",
                        "_bound_state",
                    )
                    if getattr(integ_cls, meth, None) is not getattr(integ_base, meth, None)
                    or meth in vars(integ)
                ]
                if integ_ov:
                    reasons.append(
                        f"Custom integrator subclass {integ_cls.__name__} overrides "
                        f"{', '.join(integ_ov)} relative to {integ_base.__name__}"
                    )
                if (
                    resolved_schedule == _ir.CouplingStageMode.PerStage
                    and integ_base is tvb_integ.RungeKutta4thOrderDeterministic
                ):
                    reasons.append(
                        "CouplingStageMode.PerStage is not supported with RungeKutta4thOrderDeterministic"
                    )

                # B5 / R1-B13: Validate integrator/model state_variable_boundaries (prefer cached).
                if model is not None and model_n_svar is not None:
                    try:
                        _extract_sv_bounds(
                            model, model_n_svar, integrator=integ, prefer_cached=True
                        )
                    except (ValueError, NotImplementedError, TypeError, IndexError) as exc:
                        reasons.append(f"Unsupported state_variable_boundaries: {exc}")

                # B10 / R1-B13: Validate integrator clamped_state_variable_indices/values (prefer cached).
                if model_n_svar is not None and n_nodes_hint is not None:
                    try:
                        _extract_clamps(
                            integ,
                            n_nodes_hint,
                            model_n_modes,
                            n_svar=model_n_svar,
                            prefer_cached=True,
                        )
                    except (ValueError, TypeError, IndexError) as exc:
                        reasons.append(f"Unsupported clamped_state_variables: {exc}")

                if isinstance(integ, tvb_integ.IntegratorStochastic):
                    exp_noise_shape = (
                        (model_n_svar, n_nodes_hint, model_n_modes)
                        if (model_n_svar is not None and n_nodes_hint is not None)
                        else None
                    )
                    _check_noise_support(
                        getattr(integ, "noise", None),
                        label="integrator.noise",
                        reasons=reasons,
                        ir_mod=_ir,
                        expected_shape=exp_noise_shape,
                        state_variable_mask=getattr(model, "state_variable_mask", None)
                        if model is not None
                        else None,
                        classic_broadcast=True,
                        rng_mode=rng_mode,
                        dt_val=dt_val,
                    )

    # e. Coupling
    cfun = getattr(sim, "coupling", None)
    if cfun is None:
        reasons.append("Simulator.coupling is not configured")
    else:
        c_cls = type(cfun)
        c_base, _ = _resolve_stock_coupling_base(cfun)
        if c_base is None:
            reasons.append(
                f"Coupling {c_cls.__name__} is not supported by TVB C++ IR"
            )
        else:
            c_ov = [
                meth
                for meth in ("__call__", "pre", "post")
                if getattr(c_cls, meth, None) is not getattr(c_base, meth, None)
                or meth in vars(cfun)
            ]
            if c_ov:
                reasons.append(
                    f"Custom coupling subclass {c_cls.__name__} overrides "
                    f"{', '.join(c_ov)} relative to {c_base.__name__}"
                )

            # B4 / R1-B13: Reject spatialized / non-uniform, non-finite, or broadcast-incompatible coupling parameters.
            cfun_bcast_shape = None
            if (
                model_cvars is not None
                and conn is not None
                and getattr(conn, "weights", None) is not None
                and np.asarray(conn.weights).ndim == 2
                and np.asarray(conn.weights).shape[0] > 0
            ):
                cfun_bcast_shape = (
                    len(model_cvars),
                    int(np.asarray(conn.weights).shape[0]),
                    model_n_modes,
                )
            cfun_attrs = _IR_CFUN_PARAM_ATTRS.get(c_base.__name__, ())
            for attr_name, _ in cfun_attrs:
                val = getattr(cfun, attr_name, None)
                if val is None:
                    continue
                arr = np.asarray(val)
                flat = arr.ravel()
                if flat.size == 0:
                    reasons.append(f"Coupling {c_cls.__name__}.{attr_name} is empty")
                elif flat.size > 1 and not np.all(flat == flat[0]):
                    reasons.append(
                        f"Coupling {c_cls.__name__}.{attr_name} has non-uniform "
                        f"spatialized/array values (shape {arr.shape})"
                    )
                else:
                    if cfun_bcast_shape is not None and arr.ndim > 0 and flat.size > 1:
                        try:
                            np.broadcast_to(arr, cfun_bcast_shape)
                        except ValueError:
                            reasons.append(
                                f"Coupling {c_cls.__name__}.{attr_name} shape {arr.shape} "
                                f"is not broadcast-compatible with {cfun_bcast_shape}"
                            )
                            continue
                    try:
                        if not math.isfinite(float(flat[0])):
                            reasons.append(
                                f"Coupling {c_cls.__name__}.{attr_name} must be finite"
                            )
                    except (ValueError, TypeError):
                        reasons.append(
                            f"Coupling {c_cls.__name__}.{attr_name} is not numeric"
                        )

            # B10 / R2-02 / B-01 / M-05: Coupling arity, mode, and sliceT compatibility.
            if c_base is tvb_coupling.PreSigmoidal:
                dyn_arr = np.asarray(getattr(cfun, "dynamic", False)).ravel()
                if dyn_arr.size == 0 or (dyn_arr.size > 1 and not np.all(dyn_arr == dyn_arr[0])):
                    reasons.append("PreSigmoidal.dynamic must be a uniform scalar boolean")
                else:
                    is_dynamic = bool(dyn_arr[0])
                    if not is_dynamic and resolved_profile == _ir.ScientificProfile.ClassicCompat:
                        reasons.append(
                            "Classic PreSigmoidal(dynamic=False) uses legacy transposed-axis "
                            "reduction; use dynamic=True or Python backend"
                        )
                    elif is_dynamic:
                        if model_cvars is not None and len(model_cvars) != 2:
                            reasons.append(
                                "PreSigmoidal(dynamic=True) requires len(model.cvar) == 2, "
                                f"got {len(model_cvars)}"
                            )
                        if model_info is not None and int(model_info.n_cvar) != 2:
                            reasons.append(
                                f"PreSigmoidal(dynamic=True) requires compiled model n_cvar == 2, "
                                f"got {int(model_info.n_cvar)} on {model_info.name}"
                            )
                        if (
                            resolved_profile == _ir.ScientificProfile.ClassicCompat
                            and model_n_modes > 1
                        ):
                            reasons.append(
                                "Classic PreSigmoidal(dynamic=True) does not support "
                                f"number_of_modes > 1 (got {model_n_modes})"
                            )
                        # M-05: Check PreSigmoidal.sliceT matches live globalT (post-configure mutation).
                        g_raw = getattr(cfun, "globalT", False)
                        g_arr = np.asarray(g_raw).ravel()
                        if g_arr.size == 1:
                            expected_sliceT = 0 if bool(g_arr[0]) else slice(None)
                            actual_sliceT = getattr(cfun, "sliceT", expected_sliceT)
                            if actual_sliceT != expected_sliceT:
                                reasons.append(
                                    f"PreSigmoidal.sliceT ({actual_sliceT!r}) is stale relative to "
                                    f"globalT={bool(g_arr[0])}; call cfun.configure()/sim.configure()"
                                )
            elif c_base is tvb_coupling.SigmoidalJansenRit:
                if model_cvars is not None and len(model_cvars) != 2:
                    reasons.append(
                        "SigmoidalJansenRit requires len(model.cvar) == 2, "
                        f"got {len(model_cvars)}"
                    )

            if (
                model_info is not None
                and model_cvars is not None
                and len(model_cvars) > int(model_info.n_cvar)
            ):
                reasons.append(
                    f"Model {model_info.name}.cvar length ({len(model_cvars)}) exceeds "
                    f"compiled n_cvar ({int(model_info.n_cvar)})"
                )

    # f. Monitors
    raw_mons = getattr(sim, "monitors", None)
    if raw_mons is None:
        mons_seq = ()
    elif isinstance(raw_mons, _AbcSequence):
        mons_seq = raw_mons
    else:
        mons_seq = (raw_mons,)

    supported_monitors = (
        tvb_mon.Raw,
        tvb_mon.SubSample,
        tvb_mon.TemporalAverage,
        tvb_mon.GlobalAverage,
        tvb_mon.SpatialAverage,
        tvb_mon.AfferentCoupling,
        tvb_mon.AfferentCouplingTemporalAverage,
        tvb_mon.Projection,
        tvb_mon.EEG,
        tvb_mon.MEG,
        tvb_mon.iEEG,
        tvb_mon.Bold,
        tvb_mon.BoldRegionROI,
    )
    proj_monitors = (tvb_mon.Projection, tvb_mon.EEG, tvb_mon.MEG, tvb_mon.iEEG)
    periodic_monitors = (
        tvb_mon.SubSample,
        tvb_mon.TemporalAverage,
        tvb_mon.GlobalAverage,
        tvb_mon.SpatialAverage,
        tvb_mon.AfferentCouplingTemporalAverage,
        tvb_mon.Projection,
        tvb_mon.EEG,
        tvb_mon.MEG,
        tvb_mon.iEEG,
        tvb_mon.Bold,
        tvb_mon.BoldRegionROI,
    )

    n_model_vois = (
        len(getattr(model, "variables_of_interest", ()))
        if model is not None
        else None
    )

    seen_stateful_mon_ids: Dict[int, str] = {}
    for mi_idx, mon in enumerate(mons_seq):
        m_cls = type(mon)
        m_name = m_cls.__name__
        if m_name in _CLASSIC_UNSUPPORTED_MONITOR_NAMES:
            reasons.append(
                f"Monitor {m_name} is not supported by classic C++ execution"
            )
            continue

        # Walk MRO to find the most specific stock TVB monitor class (preserving
        # AfferentCoupling < RawVoi < Raw precedence).
        m_base = None
        rejected_base = None
        for b in m_cls.__mro__:
            if b.__name__ in _CLASSIC_UNSUPPORTED_MONITOR_NAMES:
                rejected_base = b
                break
            if b in supported_monitors:
                m_base = b
                break
            if b.__module__.startswith("tvb.simulator.monitors") and b is not tvb_mon.Monitor:
                rejected_base = b
                break

        if rejected_base is not None or m_base is None:
            reasons.append(
                f"Monitor {m_name} is not supported by classic C++ execution"
            )
            continue

        # R2-08: Reject duplicate stateful monitor object identities (e.g. [eeg, eeg]).
        if m_base not in (tvb_mon.Raw, tvb_mon.AfferentCoupling):
            mid_key = id(mon)
            if mid_key in seen_stateful_mon_ids:
                reasons.append(
                    f"Duplicate stateful monitor instance {m_name} shared between "
                    f"{seen_stateful_mon_ids[mid_key]} and monitors[{mi_idx}]"
                )
            else:
                seen_stateful_mon_ids[mid_key] = f"monitors[{mi_idx}]({m_name})"

        m_ov = [
            meth
            for meth in ("record", "sample")
            if getattr(m_cls, meth, None) is not getattr(m_base, meth, None)
            or meth in vars(mon)
        ]
        if m_ov:
            reasons.append(
                f"Custom monitor subclass {m_name} overrides {', '.join(m_ov)} "
                f"relative to {m_base.__name__}"
            )
            continue

        # B10 / R1-B13 / R2-05: Check monitor configuration (dt, istep, period, VOIs, and per-kind buffers).
        m_dt = getattr(mon, "dt", None)
        if m_dt is None or not math.isfinite(float(m_dt)) or float(m_dt) <= 0.0:
            reasons.append(
                f"Monitor {m_name}.dt is not configured (got {m_dt!r}; call sim.configure() first)"
            )
        elif dt_val is not None and abs(float(m_dt) - dt_val) > 1e-12 * max(1.0, dt_val):
            reasons.append(
                f"Monitor {m_name}.dt ({float(m_dt)}) != integrator.dt ({dt_val}); re-run sim.configure()"
            )
        m_period = None
        m_istep = None
        if m_base in periodic_monitors:
            m_period = getattr(mon, "period", None)
            if m_period is None or not math.isfinite(float(m_period)) or float(m_period) <= 0.0:
                reasons.append(f"Monitor {m_name}.period must be finite and > 0, got {m_period!r}")
            m_istep = getattr(mon, "istep", None)
            if m_istep is None or int(m_istep) < 1:
                reasons.append(f"Monitor {m_name}.istep is not configured (got {m_istep!r})")

        m_vois: List[int] = []
        if m_base is not tvb_mon.Raw:
            try:
                m_vois = _monitor_voi_indices(mon)
            except (ValueError, TypeError) as exc:
                reasons.append(f"Monitor {m_name} has invalid variables_of_interest: {exc}")
                m_vois = []
            if m_vois:
                is_aff_mon = m_base in (
                    tvb_mon.AfferentCoupling,
                    tvb_mon.AfferentCouplingTemporalAverage,
                )
                voi_limit = (
                    min(len(model_cvars), int(model_info.n_cvar))
                    if (is_aff_mon and model_cvars is not None and model_info is not None)
                    else (
                        len(model_cvars)
                        if (is_aff_mon and model_cvars is not None)
                        else n_model_vois
                    )
                )
                if voi_limit is not None:
                    bad_v = [v for v in m_vois if v < 0 or v >= voi_limit]
                    if bad_v:
                        reasons.append(
                            f"Monitor {m_name} variables_of_interest {bad_v} out of range [0, {voi_limit})"
                        )

        if m_base in (tvb_mon.TemporalAverage, tvb_mon.AfferentCouplingTemporalAverage):
            st_buf = getattr(mon, "_stock", None)
            if st_buf is None or np.asarray(st_buf).ndim != 4:
                reasons.append(f"Monitor {m_name}._stock is not configured")
            elif m_istep is not None and int(m_istep) >= 1 and n_nodes_hint is not None:
                is_aff_t = m_base is tvb_mon.AfferentCouplingTemporalAverage
                exp_v = (
                    len(m_vois)
                    if m_vois
                    else (
                        len(model_cvars)
                        if (is_aff_t and model_cvars is not None)
                        else n_model_vois
                    )
                )
                if exp_v is not None:
                    exp_shape = (int(m_istep), int(exp_v), int(n_nodes_hint), int(model_n_modes))
                    if tuple(np.asarray(st_buf).shape) != exp_shape:
                        reasons.append(
                            f"Monitor {m_name}._stock shape {tuple(np.asarray(st_buf).shape)} != expected {exp_shape}"
                        )

        if m_base is tvb_mon.SpatialAverage:
            sm_attr = getattr(mon, "spatial_mean", None)
            if sm_attr is None:
                reasons.append("SpatialAverage.spatial_mean is not configured")
            else:
                try:
                    sm_arr = _resolve_spatial_mean(mon, sim=sim)
                    if sm_arr.shape[0] <= 0:
                        reasons.append("SpatialAverage.spatial_mean has 0 rows")
                    elif n_nodes_hint is not None and sm_arr.shape[1] != n_nodes_hint:
                        reasons.append(
                            f"SpatialAverage.spatial_mean cols ({sm_arr.shape[1]}) != n_nodes ({n_nodes_hint})"
                        )
                    elif not np.all(np.isfinite(sm_arr)):
                        reasons.append("SpatialAverage.spatial_mean contains non-finite values")
                except (ValueError, TypeError, AttributeError) as exc:
                    reasons.append(f"Invalid SpatialAverage configuration: {exc}")

        if m_base in proj_monitors:
            p_steps = getattr(mon, "_period_in_steps", None)
            if p_steps is None or int(p_steps) < 1:
                reasons.append(
                    f"Monitor {m_name}._period_in_steps is not configured (got {p_steps!r})"
                )
            elif (
                dt_val is not None
                and m_period is not None
                and math.isfinite(float(m_period))
                and float(m_period) > 0.0
            ):
                exp_p_steps = int(float(m_period) / dt_val)
                if exp_p_steps >= 1 and int(p_steps) != exp_p_steps:
                    reasons.append(
                        f"Monitor {m_name}._period_in_steps ({int(p_steps)}) != int(period / dt) ({exp_p_steps}); "
                        "re-run sim.configure()"
                    )
            proj_state = getattr(mon, "_state", None)
            if proj_state is None:
                reasons.append(f"Monitor {m_name}._state is not configured")
            n_sens_m: Optional[int] = None
            gain_arr = None
            try:
                gain_arr = _extract_projection_gain(mon)
                n_sens_m = int(gain_arr.shape[0])
                if not np.all(np.isfinite(gain_arr)):
                    reasons.append(f"Monitor {m_name}.gain contains non-finite values")
                if n_nodes_hint is not None and int(gain_arr.shape[1]) != n_nodes_hint:
                    reasons.append(
                        f"Monitor {m_name}.gain cols ({gain_arr.shape[1]}) != n_nodes ({n_nodes_hint})"
                    )
            except (ValueError, TypeError, AttributeError) as exc:
                reasons.append(f"Monitor {m_name} gain is not configured: {exc}")

            if proj_state is not None and n_sens_m is not None:
                exp_p_voi = len(m_vois) if m_vois else n_model_vois
                if exp_p_voi is not None:
                    p_st_shape = tuple(np.asarray(proj_state).shape)
                    if p_st_shape != (int(n_sens_m), int(exp_p_voi)):
                        reasons.append(
                            f"Monitor {m_name}._state shape {p_st_shape} != expected "
                            f"({int(n_sens_m)}, {int(exp_p_voi)}); re-run sim.configure()"
                        )

            if n_sens_m is not None:
                sensors = getattr(mon, "sensors", None)
                if sensors is not None and getattr(sensors, "usable", None) is not None:
                    u_arr = np.asarray(sensors.usable, dtype=bool).ravel()
                    if u_arr.size > 0 and u_arr.size != n_sens_m:
                        reasons.append(
                            f"Monitor {m_name}.sensors.usable length ({u_arr.size}) != n_sensors ({n_sens_m})"
                        )
                    elif (
                        u_arr.size == n_sens_m
                        and gain_arr is not None
                        and resolved_profile == _ir.ScientificProfile.ClassicCompat
                        and np.any(~u_arr)
                        and np.any(gain_arr[~u_arr])
                    ):
                        reasons.append(
                            f"Monitor {m_name}.sensors.usable was modified after configure() "
                            "(unusable sensor rows still non-zero in gain)"
                        )
                if m_base is tvb_mon.EEG:
                    try:
                        rv = _extract_eeg_ref_vec(
                            mon,
                            n_sens_m,
                            profile=resolved_profile or _ir.ScientificProfile.ClassicCompat,
                            gain=gain_arr,
                        )
                        if rv is not None and not np.all(np.isfinite(rv)):
                            reasons.append("EEG ref_vec contains non-finite values")
                        elif resolved_profile == _ir.ScientificProfile.ClassicCompat:
                            raw_cached_rv = getattr(mon, "_ref_vec", None)
                            if raw_cached_rv is not None:
                                cached_rv = np.asarray(raw_cached_rv, dtype=np.float32).ravel()
                                rmask = getattr(mon, "_ref_vec_mask", None)
                                if rmask is not None:
                                    mb = np.asarray(rmask, dtype=bool).ravel()
                                    if mb.size == n_sens_m and int(mb.sum()) == cached_rv.size:
                                        full_cached = np.zeros(n_sens_m, dtype=np.float32)
                                        full_cached[mb] = cached_rv
                                        cached_rv = full_cached
                                exp_rv = np.zeros(n_sens_m, dtype=np.float32) if rv is None else rv
                                if cached_rv.size != n_sens_m or not np.allclose(
                                    cached_rv, exp_rv, rtol=1e-6, atol=1e-7
                                ):
                                    reasons.append(
                                        "EEG._ref_vec is stale relative to live EEG.reference "
                                        "(call sim.configure() after changing EEG.reference)"
                                    )
                    except (ValueError, TypeError) as exc:
                        reasons.append(f"Invalid EEG reference configuration: {exc}")

            obs = getattr(mon, "obsnoise", None)
            if obs is not None:
                m_voi_cnt = len(m_vois) or (n_model_vois or 0)
                _check_noise_support(
                    obs,
                    label=f"{m_name}.obsnoise",
                    reasons=reasons,
                    ir_mod=_ir,
                    is_obsnoise=True,
                    obs_profile=resolved_profile,
                    obs_shape=(m_voi_cnt, n_sens_m) if n_sens_m is not None else None,
                    rng_mode=rng_mode,
                    dt_val=dt_val,
                )

        if m_base in (tvb_mon.Bold, tvb_mon.BoldRegionROI):
            if dt_val is not None and dt_val > 4.0:
                reasons.append(
                    f"Monitor {m_name} requires integrator.dt <= 4.0 ms (got dt={dt_val})"
                )
            ii_val = getattr(mon, "_interim_istep", None)
            if ii_val is None or int(ii_val) < 1:
                reasons.append(
                    f"Monitor {m_name}._interim_istep is not configured or < 1 (got {ii_val!r})"
                )
            elif dt_val is not None:
                sample_rate_b = float(getattr(mon, "_stock_sample_rate", 2.0 ** -2))
                exp_ii = max(1, int(round((1.0 / sample_rate_b) / dt_val)))
                if int(ii_val) != exp_ii:
                    reasons.append(
                        f"Monitor {m_name}._interim_istep ({int(ii_val)}) != round({1.0 / sample_rate_b}/{dt_val}) ({exp_ii}); "
                        "re-run sim.configure()"
                    )
            hrf_raw = getattr(mon, "hemodynamic_response_function", None)
            hrf_len_b = None
            if hrf_raw is None:
                reasons.append(f"Monitor {m_name}.hemodynamic_response_function is not configured")
            else:
                hrf_arr = np.asarray(hrf_raw, dtype=np.float64).ravel()
                hrf_len_b = int(hrf_arr.size)
                if hrf_arr.size == 0 or not np.all(np.isfinite(hrf_arr)):
                    reasons.append(
                        f"Monitor {m_name}.hemodynamic_response_function must be non-empty and finite"
                    )
            b_stock = getattr(mon, "_stock", None)
            b_istk = getattr(mon, "_interim_stock", None)
            if b_stock is None or np.asarray(b_stock).ndim != 4:
                reasons.append(f"Monitor {m_name}._stock is not configured")
            elif hrf_len_b is not None and n_nodes_hint is not None:
                exp_bv = len(m_vois) if m_vois else n_model_vois
                if exp_bv is not None:
                    exp_bs = (hrf_len_b, int(exp_bv), int(n_nodes_hint), int(model_n_modes))
                    if tuple(np.asarray(b_stock).shape) != exp_bs:
                        reasons.append(
                            f"Monitor {m_name}._stock shape {tuple(np.asarray(b_stock).shape)} != expected {exp_bs}"
                        )
            if b_istk is None or np.asarray(b_istk).ndim != 4:
                reasons.append(f"Monitor {m_name}._interim_stock is not configured")
            elif ii_val is not None and int(ii_val) >= 1 and n_nodes_hint is not None:
                exp_bv = len(m_vois) if m_vois else n_model_vois
                if exp_bv is not None:
                    exp_is = (int(ii_val), int(exp_bv), int(n_nodes_hint), int(model_n_modes))
                    if tuple(np.asarray(b_istk).shape) != exp_is:
                        reasons.append(
                            f"Monitor {m_name}._interim_stock shape {tuple(np.asarray(b_istk).shape)} != expected {exp_is}"
                        )
            hrf_eq = getattr(mon, "hrf_kernel", None)
            if hrf_eq is None:
                reasons.append(f"Monitor {m_name}.hrf_kernel is not configured")
            elif not isinstance(hrf_eq, _ir.EquationSpec):
                eq_cls = type(hrf_eq)
                if not eq_cls.__module__.startswith("tvb.datatypes.equations"):
                    stock_eq = next(
                        (
                            b
                            for b in eq_cls.__mro__[1:]
                            if b.__module__.startswith("tvb.datatypes.equations")
                        ),
                        None,
                    )
                    if stock_eq is None or (
                        getattr(eq_cls, "evaluate", None) is not getattr(stock_eq, "evaluate", None)
                        or "evaluate" in vars(hrf_eq)
                    ):
                        reasons.append(
                            f"Monitor {m_name} uses custom hrf_kernel {eq_cls.__name__}"
                        )
                try:
                    _lower_equation(hrf_eq)
                    eq_err = _validate_classic_equation_params(hrf_eq, label=f"{m_name}.hrf_kernel")
                    if eq_err is not None:
                        reasons.append(eq_err)
                except (NotImplementedError, ValueError, TypeError) as exc:
                    reasons.append(f"Monitor {m_name} has unsupported hrf_kernel: {exc}")

        if m_base is tvb_mon.BoldRegionROI:
            # R2-10: Classic BoldRegionROI applies double-VOI indexing and emits NaN on empty ROIs.
            if resolved_profile == _ir.ScientificProfile.ClassicCompat:
                if m_vois and m_vois != list(range(len(m_vois))):
                    reasons.append(
                        f"Classic BoldRegionROI with non-identity variables_of_interest {m_vois} "
                        "applies double VOI indexing in Python"
                    )
            rm_b = getattr(mon, "region_mapping", None)
            if rm_b is None and surf is not None:
                rm_b = getattr(surf, "region_mapping", None)
            if rm_b is None:
                reasons.append(
                    "BoldRegionROI requires a surface simulation or explicit region_mapping"
                )
            else:
                rm_arr = np.asarray(getattr(rm_b, "array_data", rm_b)).ravel()
                n_rois_b = getattr(mon, "no_regions", None)
                if n_rois_b is None and conn is not None:
                    n_rois_b = getattr(conn, "number_of_regions", None)
                if n_nodes_hint is not None and rm_arr.size != n_nodes_hint:
                    reasons.append(
                        f"BoldRegionROI region_mapping length ({rm_arr.size}) != n_nodes ({n_nodes_hint})"
                    )
                if n_rois_b is None or int(n_rois_b) <= 0:
                    reasons.append("BoldRegionROI requires no_regions > 0")
                elif rm_arr.size > 0 and (
                    not np.all(np.isfinite(rm_arr))
                    or not np.issubdtype(rm_arr.dtype, np.integer)
                ):
                    reasons.append("BoldRegionROI region_mapping must contain finite integers")
                elif rm_arr.size > 0 and (
                    int(np.min(rm_arr)) < 0 or int(np.max(rm_arr)) >= int(n_rois_b)
                ):
                    reasons.append(
                        f"BoldRegionROI region_mapping entries out of range [0, {int(n_rois_b)})"
                    )
                elif (
                    resolved_profile == _ir.ScientificProfile.ClassicCompat
                    and rm_arr.size > 0
                ):
                    roi_counts = np.bincount(rm_arr.astype(np.int64), minlength=int(n_rois_b))
                    if np.any(roi_counts == 0):
                        reasons.append(
                            "Classic BoldRegionROI has empty ROI(s) with 0 mapped vertices "
                            "(Python emits NaN vs 0.0 in C++)"
                        )

    # f2. Shared RandomState identity check across stochastic integrator & monitors (Sol-B2)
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
                reasons.append(
                    f"Shared RandomState instance between {seen_rng_streams[rs_id]} and "
                    f"{owner_lbl} is not supported by TVB C++ IR"
                )
            else:
                seen_rng_streams[rs_id] = owner_lbl

    # g. Stimulus
    stim = getattr(sim, "stimulus", None)
    if stim is not None:
        s_cls = type(stim)
        stim_err = _check_classic_stimulus_hooks(stim)
        if stim_err is not None:
            reasons.append(stim_err)
        else:
            sp_pat = getattr(stim, "_spatial_pattern", None)
            if sp_pat is None:
                reasons.append(
                    f"Stimulus {s_cls.__name__} spatial_pattern is not configured"
                )
            else:
                sp_arr = np.asarray(sp_pat, dtype=np.float64).ravel()
                eff_size = sp_arr.size
                if (
                    (
                        resolved_profile != _ir.ScientificProfile.ClassicCompat
                        or getattr(sim, "backend", "auto") == "cpp"
                    )
                    and surf is not None
                    and isinstance(stim, tvb_patterns.StimuliSurface)
                    and n_nodes_hint is not None
                    and sp_arr.size == int(getattr(surf, "number_of_vertices", 0))
                    and sp_arr.size < n_nodes_hint
                ):
                    eff_size = n_nodes_hint
                if n_nodes_hint is not None and eff_size != n_nodes_hint:
                    reasons.append(
                        f"Stimulus spatial_pattern size ({sp_arr.size}) != n_nodes ({n_nodes_hint})"
                    )
                if not np.all(np.isfinite(sp_arr)):
                    reasons.append("Stimulus spatial_pattern contains non-finite values")

            t_eq = getattr(stim, "temporal", None)
            t_pat = getattr(stim, "_temporal_pattern", None)
            if t_eq is None and t_pat is None:
                reasons.append(f"Stimulus {s_cls.__name__} has no temporal equation or pattern")
            elif t_eq is not None:
                if _is_stock_analytic_temporal_equation(t_eq):
                    try:
                        _lower_equation(t_eq)
                        eq_err = _validate_classic_equation_params(
                            t_eq, label=f"{s_cls.__name__}.temporal"
                        )
                        if eq_err is not None:
                            reasons.append(eq_err)
                    except (NotImplementedError, ValueError, TypeError) as exc:
                        reasons.append(f"Invalid stimulus temporal equation: {exc}")
                elif not callable(getattr(t_eq, "evaluate", None)):
                    reasons.append(
                        f"Stimulus temporal equation {type(t_eq).__name__} is not callable (missing evaluate)"
                    )
                elif t_pat is None and dt_val is not None:
                    try:
                        t_grid = np.r_[
                            0.0 : float(getattr(sim, "simulation_length", 1.0)) : float(dt_val)
                        ].reshape((1, -1))
                        t_probe = np.asarray(
                            tvb_eq.Equation.evaluate(t_eq, t_grid), dtype=np.float64
                        )
                        if not np.all(np.isfinite(t_probe)):
                            reasons.append(
                                f"Stimulus temporal equation {type(t_eq).__name__} evaluates to non-finite values"
                            )
                    except Exception as exc:
                        reasons.append(
                            f"Failed to evaluate stimulus temporal equation {type(t_eq).__name__}: {exc}"
                        )
            if t_pat is not None and not np.all(np.isfinite(np.asarray(t_pat, dtype=np.float64))):
                reasons.append("Stimulus temporal_pattern contains non-finite values")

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
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )

    def _generate() -> Iterator[List[Optional[Tuple[float, np.ndarray]]]]:
        n_steps_check = _resolve_classic_n_steps(sim, simulation_length, n_steps)
        prev_epoch = int(getattr(sim, "_cpp_run_epoch", 0))
        run_epoch = (
            int(_run_epoch)
            if _run_epoch is not None
            else _bump_classic_run_epoch(sim)
        )
        if n_steps_check == 0:
            if simulation_length is not None:
                sim.simulation_length = float(simulation_length)
            return

        try:
            runner, compiled_net, mon_specs, n_steps_resolved = _prepare_classic_runner(
                sim,
                simulation_length=simulation_length,
                n_steps=n_steps,
                profile=prof_enum,
                coupling_schedule=sched_enum,
                rng_mode=rng_mode,
            )
        except Exception:
            if _run_epoch is None and int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch:
                sim._cpp_run_epoch = prev_epoch
            raise

        compiled_mons = list(runner.monitor_plan.monitors)
        n_mons = len(compiled_mons)
        window_accum_kinds = _window_accum_monitor_kinds()
        remaining = int(n_steps_resolved)
        steps_elapsed = 0
        out_dtype = (
            np.float64
            if prof_enum == ir.ScientificProfile.ClassicCompat
            else np.float32
        )

        compiled_sn = compiled_net.subnets[0]
        state_shape = (
            int(compiled_sn.n_svar),
            int(compiled_sn.n_nodes),
            int(compiled_sn.n_modes),
        )

        last_yield_snap: Optional[np.ndarray] = None
        last_synced_t_abs: int = int(runner.t_abs)

        def _check_ownership() -> None:
            if int(getattr(sim, "_cpp_run_epoch", 0)) != run_epoch:
                raise RuntimeError(
                    "Classic C++ simulator iterator was superseded by a newer run "
                    "on the same Simulator instance."
                )

        def _sync_live_state_before_yield() -> np.ndarray:
            nonlocal last_yield_snap, last_synced_t_abs
            _check_ownership()
            # R4-B1 / R5-B2: Commit full authoritative state (current_step,
            # current_state, history.buffer, monitor stock, and RNG/OU state)
            # before every yield; use O(1) incremental slot write when 1 step elapsed.
            cur_t_now = int(runner.t_abs)
            delta_steps = cur_t_now - last_synced_t_abs
            _sync_classic_simulator_from_runner(
                sim,
                runner,
                compiled_net,
                mon_specs,
                rng_mode,
                steps_since_sync=(delta_steps if delta_steps > 0 else None),
            )
            last_synced_t_abs = cur_t_now
            snap = np.asarray(sim.current_state).copy()
            last_yield_snap = snap
            return snap

        def _maybe_resync_after_yield(prev_state_snap: np.ndarray) -> None:
            nonlocal last_yield_snap
            last_yield_snap = None
            _check_ownership()
            cur_st = sim.current_state
            if cur_st is None:
                raise TypeError("sim.current_state cannot be None during simulation")
            cur_arr = np.asarray(cur_st)
            if np.iscomplexobj(cur_arr) or not (
                np.issubdtype(cur_arr.dtype, np.floating)
                or np.issubdtype(cur_arr.dtype, np.integer)
            ):
                raise TypeError(f"Unsupported sim.current_state dtype {cur_arr.dtype}")
            if np.array_equal(cur_arr, prev_state_snap, equal_nan=True):
                return
            # B-02: User mutated/replaced sim.current_state inside `for data in sim():`:
            # update IrRunner's live state in-place without rebuilding the runner,
            # preserving stim_step_, sim.stimulus.time, monitor accumulators, and RNG.
            if cur_arr.shape != state_shape:
                raise ValueError(
                    f"Mutated sim.current_state shape {cur_arr.shape} != expected {state_shape}"
                )
            runner.set_live_state(0, np.ascontiguousarray(cur_arr, dtype=np.float32))

        try:
            while remaining > 0:
                _check_ownership()
                if n_mons == 0:
                    take = remaining
                else:
                    if hasattr(runner, "steps_to_next_emit"):
                        next_emit = int(runner.steps_to_next_emit())
                        if next_emit <= 0:
                            next_emit = remaining
                    else:
                        cur_t = int(runner.t_abs)
                        next_emit = min(
                            _steps_until_next_monitor_emit(
                                cm, cur_t, steps_elapsed, window_accum_kinds
                            )
                            for cm in compiled_mons
                        )
                    take = min(remaining, next_emit)

                before = int(runner.t_abs)
                runner.advance(take)
                done = int(runner.t_abs) - before
                steps_elapsed += done
                remaining -= done

                drained = runner.drain()
                if n_mons > 0:
                    max_emit = max((len(ts) for ts, _ in drained), default=0)
                    if max_emit == 1:
                        out: List[Optional[Tuple[float, np.ndarray]]] = [
                            (float(ts[0]), np.asarray(arr[0], dtype=out_dtype))
                            if len(ts) > 0
                            else None
                            for ts, arr in drained
                        ]
                        prev_snap = _sync_live_state_before_yield()
                        yield out
                        if remaining > 0:
                            _maybe_resync_after_yield(prev_snap)
                    elif max_emit > 1:
                        events: List[Tuple[float, int, np.ndarray]] = []
                        for mi, (ts, arr) in enumerate(drained):
                            for k in range(len(ts)):
                                events.append(
                                    (float(ts[k]), mi, np.asarray(arr[k], dtype=out_dtype))
                                )
                        events.sort(key=lambda item: (item[0], item[1]))
                        idx = 0
                        n_events = len(events)
                        while idx < n_events:
                            t_cur = events[idx][0]
                            out_row: List[Optional[Tuple[float, np.ndarray]]] = [
                                None
                            ] * n_mons
                            while (
                                idx < n_events
                                and abs(events[idx][0] - t_cur) <= 1e-12
                            ):
                                ev_t, ev_mi, ev_arr = events[idx]
                                if out_row[ev_mi] is not None:
                                    break
                                out_row[ev_mi] = (ev_t, ev_arr)
                                idx += 1
                            prev_snap = _sync_live_state_before_yield()
                            yield out_row
                            if remaining > 0 and idx >= n_events:
                                _maybe_resync_after_yield(prev_snap)

                if done < take:
                    break
        finally:
            if (
                int(getattr(sim, "_cpp_run_epoch", 0)) == run_epoch
                and not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error())
            ):
                # B-03: Preserve user closed-loop mutations made on the final yielded
                # step (remaining == 0) or immediately before `break` / `GeneratorExit`.
                preserved_mutated_state = None
                if (
                    last_yield_snap is not None
                    and sim.current_state is not None
                    and not np.array_equal(
                        sim.current_state, last_yield_snap, equal_nan=True
                    )
                ):
                    preserved_mutated_state = np.asarray(sim.current_state).copy()
                _sync_classic_simulator_from_runner(
                    sim,
                    runner,
                    compiled_net,
                    mon_specs,
                    rng_mode,
                    steps_since_sync=(int(runner.t_abs) - last_synced_t_abs),
                )
                if preserved_mutated_state is not None:
                    if (
                        sim.current_state is not None
                        and sim.current_state.shape == preserved_mutated_state.shape
                    ):
                        sim.current_state[...] = preserved_mutated_state
                    else:
                        sim.current_state = preserved_mutated_state

    return _generate()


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
    base_k = so // K
    expected_emit = (so + int(nstep)) // K - base_k
    dt0_eff = (
        float(np.float32(dt0))
        if profile == ir.ScientificProfile.MosaicLegacy
        else float(dt0)
    )
    if is_point_raw and n_emit == expected_emit:
        out_shape = list(d_arr.shape)
        out_shape[time_axis] = int(nstep)
        expanded = np.empty(out_shape, dtype=d_arr.dtype)
        # 1-based master ticks m = step_offset + 1 .. step_offset + nstep:
        #   (m // K) == base_k hold initial/snapshot state (if provided) or first sample
        #   (m // K) > base_k hold sample index (m // K) - base_k - 1
        ticks = np.arange(so + 1, so + int(nstep) + 1, dtype=np.int64)
        if init_obs is not None:
            pre_mask = (ticks // K) == base_k
            n_pre = int(np.sum(pre_mask))
            if n_pre > 0:
                init_b = np.asarray(init_obs, dtype=d_arr.dtype)
                if time_axis == 0:
                    expanded[:n_pre] = init_b[np.newaxis, ...]
                else:
                    if init_b.ndim == 3:
                        init_b = np.broadcast_to(
                            init_b[np.newaxis, ...],
                            (d_arr.shape[0],) + init_b.shape,
                        )
                    expanded[:, :n_pre] = init_b[:, np.newaxis, ...]
            if n_pre < nstep and n_emit > 0:
                src_idx = np.minimum((ticks[n_pre:] // K) - base_k - 1, n_emit - 1)
                if time_axis == 0:
                    expanded[n_pre:] = d_arr[src_idx]
                else:
                    expanded[:, n_pre:] = d_arr[:, src_idx]
            elif n_pre < nstep:
                if time_axis == 0:
                    expanded[n_pre:] = 0.0
                else:
                    expanded[:, n_pre:] = 0.0
        else:
            if n_emit > 0:
                src_idx = np.clip((ticks // K) - base_k - 1, 0, n_emit - 1)
                if time_axis == 0:
                    expanded[:] = d_arr[src_idx]
                else:
                    expanded[:] = d_arr[:, src_idx]
            else:
                expanded.fill(0.0)
        t_out = ticks.astype(np.float64) * dt0_eff
        return t_out, expanded

    # Periodic monitors (TemporalAverage / SubSample / AfferentCouplingTemporalAverage):
    # repeat each slow-clock sample K times along time_axis, clamped to nstep.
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


def _normalize_sweep_feature_dict(
    fdict: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Normalize v2 ``SweepFeatureOutput`` arrays to ``mosaic_common.SweepResult`` shapes.

    Squeezes the singleton ``n_modes == 1`` axis (except on ``stft_tokens`` whose
    last axis is ``d_tok``) while preserving any ``n_windows`` axis and
    ``n_modes > 1``.
    """
    out: Dict[str, np.ndarray] = {}
    for fname, raw in fdict.items():
        arr = np.asarray(raw, dtype=np.float64)
        if fname == "stft_tokens":
            pass
        elif fname == "psd_raw":
            if arr.ndim == 6 and arr.shape[4] == 1:
                arr = arr[:, :, :, :, 0, :]
            elif arr.ndim == 5 and arr.shape[3] == 1:
                arr = arr[:, :, :, 0, :]
        elif arr.ndim in (4, 5, 6) and arr.shape[-1] == 1:
            arr = arr[..., 0]
        out[str(fname)] = arr
    return out


_ONLINE_FEATURE_SPECS = (
    tuple(sp for sp in ir.list_features() if sp.supports_online)
    if _HAS_CPP_IR
    else ()
)
_FS_DEPENDENT_FEATURES = frozenset(
    sp.canonical_name for sp in _ONLINE_FEATURE_SPECS if sp.scales_with_fs
)
_WELCH_FEATURES = frozenset(
    sp.canonical_name for sp in _ONLINE_FEATURE_SPECS if (sp.is_welch or sp.is_coherence)
)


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
    from tvb.simulator import integrators as tvb_integ

    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    profile = _resolve_mosaic_profile(profile)
    subnets_in = list(network_set.subnets)
    if not subnets_in:
        raise ValueError("NetworkSet must contain at least one subnetwork.")

    subnet_index = {sn.name: i for i, sn in enumerate(subnets_in)}
    dt0 = min(float(sn.scheme.dt) for sn in subnets_in)

    subnet_specs: List[ir.SubnetSpec] = []
    for sn in subnets_in:
        model = sn.model
        model_info = _lookup_model_info(model, allow_custom=True)
        n_nodes = int(sn.nnodes)
        n_modes = int(getattr(model, "number_of_modes", 1))

        sn_spec = ir.SubnetSpec()
        sn_spec.name = str(sn.name)
        sn_spec.model_name = model_info.name
        sn_spec.model_id = int(model_info.id)
        if getattr(model_info, "custom_kernel", None) is not None:
            sn_spec.custom_kernel = model_info.custom_kernel
        if getattr(model_info, "neural_ode_spec", None) is not None:
            sn_spec.neural_ode = model_info.neural_ode_spec
        sn_spec.n_nodes = n_nodes
        sn_spec.n_modes = n_modes
        sn_spec.dt = float(sn.scheme.dt)
        sn_spec.integrator = _lower_integrator(sn.scheme)
        sn_spec.params = _pack_model_params(model, n_nodes, model_info).ravel()

        expected_derived = _expected_derived_size(model_info, n_modes)
        if expected_derived > 0:
            packed_derived = np.ascontiguousarray(
                dfungen.pack_derived_data(model), dtype=np.float32
            ).ravel()
            if packed_derived.size == 0 and hasattr(model, "configure"):
                model.configure()
                packed_derived = np.ascontiguousarray(
                    dfungen.pack_derived_data(model), dtype=np.float32
                ).ravel()
            if packed_derived.size != expected_derived:
                raise ValueError(
                    f"{model_info.name}: packed derived_data size ({packed_derived.size}) "
                    f"!= expected ({expected_derived}) for number_of_modes={n_modes}."
                )
            if not np.all(np.isfinite(packed_derived)):
                raise ValueError(
                    f"{model_info.name}: packed derived_data contains non-finite values."
                )
            sn_spec.derived_data = packed_derived

        sv_mask = getattr(model, "state_variable_mask", None)
        if sv_mask is not None:
            mask_bool = np.asarray(sv_mask, dtype=bool).ravel()
            if mask_bool.size == int(model_info.n_svar) and not np.all(mask_bool):
                sn_spec.state_variable_mask = np.ascontiguousarray(
                    mask_bool, dtype=np.uint8
                )

        if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
            sn_spec.noise = _lower_noise(
                sn.scheme.noise,
                int(model_info.n_svar),
                n_nodes,
                n_modes,
                rng_mode=rng_mode,
                state_variable_mask=sv_mask,
            )

        sv_lo, sv_hi = _extract_sv_bounds(
            model, int(model_info.n_svar), integrator=sn.scheme
        )
        if sv_lo is not None:
            sn_spec.sv_lo = sv_lo
            sn_spec.sv_hi = sv_hi

        clamp_idx, clamp_val = _extract_clamps(
            sn.scheme, n_nodes, n_modes, n_svar=int(model_info.n_svar)
        )
        if clamp_idx:
            sn_spec.clamp_idx = clamp_idx
            sn_spec.clamp_val = clamp_val

        sn_spec.voi_specs = _extract_voi_specs(model)

        node_idx = getattr(sn, "node_indices", None)
        if node_idx is not None:
            node_idx_raw = np.asarray(node_idx)
            if (
                node_idx_raw.dtype.kind in "iu"
                and node_idx_raw.size == n_nodes
                and (
                    node_idx_raw.size == 0
                    or (
                        int(np.min(node_idx_raw)) >= np.iinfo(np.int32).min
                        and int(np.max(node_idx_raw)) <= np.iinfo(np.int32).max
                    )
                )
            ):
                sn_spec.node_indices = np.ascontiguousarray(
                    node_idx_raw, dtype=np.int32
                ).ravel()

        # Optional mosaic surface region map & local connectivity
        sn_rm = getattr(sn, "surface_region_mapping", None)
        sn_n_rois = int(getattr(sn, "n_rois", 0) or 0)
        sn_n_vertices = int(getattr(sn, "n_vertices", 0) or 0)
        if sn_rm is not None and sn_n_rois > 0:
            sn_spec.surface_map = ir.SurfaceRegionMapSpec(
                n_rois=sn_n_rois,
                n_vertices=sn_n_vertices if sn_n_vertices > 0 else n_nodes,
                region_mapping=np.ascontiguousarray(sn_rm, dtype=np.int32).ravel(),
            )

        lc_obj = getattr(sn, "local_connectivity", None)
        if lc_obj is not None and _model_uses_local_coupling(model_info):
            lc_mat = getattr(lc_obj, "effective_matrix", lc_obj)
            if lc_mat is not None and not isinstance(lc_mat, (int, float)):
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

        # Optional mosaic stimuli -> StimTarget.CouplingSlot (1-based master grid)
        stims_in = list(getattr(sn, "stimuli", None) or ())
        if stims_in:
            from tvb.datatypes import patterns as tvb_patterns

            stim_specs: List[ir.StimSpec] = []
            for st in stims_in:
                pat = getattr(st, "stimulus", None)
                if pat is None or getattr(pat, "temporal", None) is None:
                    raise NotImplementedError(
                        f"Unsupported mosaic stimulus {st!r} for subnetwork {sn.name!r}."
                    )
                if getattr(pat, "_spatial_pattern", None) is None and hasattr(
                    pat, "configure_space"
                ):
                    if sn_rm is not None and isinstance(
                        pat, (tvb_patterns.StimuliRegion, tvb_patterns.StimuliSurface)
                    ):
                        pat.configure_space(region_mapping=sn_rm)
                    else:
                        pat.configure_space()
                sp_arr = np.asarray(pat.spatial_pattern, dtype=np.float64)
                if sp_arr.ndim == 1:
                    sp_arr = sp_arr[:, np.newaxis]
                if isinstance(pat, tvb_patterns.StimuliSurface) and sp_arr.shape[0] < n_nodes:
                    pat_surf = getattr(pat, "surface", None)
                    pat_n_verts = (
                        int(pat_surf.number_of_vertices)
                        if pat_surf is not None
                        else 0
                    )
                    if (sn_n_vertices > 0 and sp_arr.shape[0] == sn_n_vertices) or (
                        pat_n_verts > 0 and sp_arr.shape[0] == pat_n_verts
                    ):
                        padded_sp = np.zeros((n_nodes, sp_arr.shape[1]), dtype=np.float64)
                        padded_sp[: sp_arr.shape[0], :] = sp_arr
                        sp_arr = padded_sp
                node_idx_arr = (
                    np.asarray(node_idx, dtype=np.int32).ravel()
                    if node_idx is not None
                    else None
                )
                if sp_arr.shape[0] == n_nodes:
                    pass
                elif (
                    node_idx_arr is not None
                    and sp_arr.shape[0] > n_nodes
                    and node_idx_arr.size == n_nodes
                    and int(np.min(node_idx_arr)) >= 0
                    and int(np.max(node_idx_arr)) < sp_arr.shape[0]
                ):
                    sp_arr = sp_arr[node_idx_arr]
                else:
                    raise ValueError(
                        f"Stimulus spatial size {sp_arr.shape[0]} != n_nodes ({n_nodes}) "
                        f"for subnetwork {sn.name!r}; set matching node_indices to "
                        "slice a full-connectome stimulus."
                    )
                if getattr(st, "weights", None) is not None:
                    sp_arr = st.weights @ sp_arr
                spatial = np.ascontiguousarray(
                    sp_arr * float(getattr(st, "projection_scale", 1.0)),
                    dtype=np.float32,
                ).ravel()
                if spatial.size != n_nodes:
                    raise ValueError(
                        f"Stimulus spatial size {spatial.size} != n_nodes ({n_nodes}) "
                        f"for subnetwork {sn.name!r}."
                    )
                target_slots = np.asarray(st.target_cvar)
                if target_slots.ndim != 1 or target_slots.size == 0:
                    raise ValueError(
                        f"Stimulus for subnetwork {sn.name!r} must have a "
                        f"non-empty 1D target_cvar array; got shape {target_slots.shape}."
                    )
                if target_slots.dtype.kind not in "iu":
                    raise ValueError(
                        f"Stimulus for subnetwork {sn.name!r} has "
                        f"non-integer target_cvar {target_slots.tolist()}."
                    )
                target_indices = [int(i) for i in target_slots]
                if any(i < 0 or i >= int(model_info.n_cvar) for i in target_indices):
                    raise ValueError(
                        f"Stimulus for subnetwork {sn.name!r} has target "
                        f"slots {target_indices} outside [0, {int(model_info.n_cvar) - 1}]."
                    )
                temporal_eq_obj = getattr(pat, "temporal", None)
                if _is_stock_analytic_temporal_equation(temporal_eq_obj):
                    stim_specs.append(
                        ir.StimSpec(
                            target=ir.StimTarget.CouplingSlot,
                            target_indices=target_indices,
                            spatial_weights=spatial,
                            discrete_temporal=np.zeros(0, dtype=np.float32),
                            continuous_time=False,
                            use_analytic_temporal=True,
                            temporal_eq=_lower_equation(temporal_eq_obj),
                            stim_dt=dt0,
                            stim_t0=0.0,
                        )
                    )
                else:
                    if nstep is not None:
                        total_steps = int(nstep)
                    elif getattr(st, "time", None) is not None and len(st.time) > 0:
                        total_steps = max(0, len(st.time) - 1)
                    else:
                        raise ValueError(
                            "nstep must be provided to lower mosaic stimuli without preconfigured time."
                        )
                    t_grid = np.arange(0, total_steps + 1, dtype=np.float64) * dt0
                    temporal = np.ascontiguousarray(
                        pat.temporal.evaluate(t_grid), dtype=np.float32
                    ).ravel()
                    stim_specs.append(
                        ir.StimSpec(
                            ir.StimTarget.CouplingSlot,
                            target_indices,
                            spatial,
                            temporal,
                            False,
                        )
                    )
            sn_spec.stimuli = stim_specs

        subnet_specs.append(sn_spec)

    # ---- Projections (intra then inter) ----
    from tvb.simulator.backend.mosaic_common import _build_projection_registry
    from tvb.simulator.mosaic.cvar_utils import (
        resolve_source_cvar,
        resolve_target_cvar,
    )

    proj_registry = _build_projection_registry(network_set)

    tgt_models = {sn.name: sn.model for sn in subnets_in}
    src_models = tgt_models

    proj_specs: List[ir.ProjectionSpec] = []
    for entry in proj_registry:
        p = entry["proj"]
        src_name = entry["src_name"]
        tgt_name = entry["tgt_name"]
        is_inter = entry["is_inter"]
        weights_csr = p.weights.tocsr().copy().astype(np.float32)
        nz_mask = weights_csr.data.astype(bool)
        weights_csr.eliminate_zeros()
        idelays_raw = np.atleast_1d(p.idelays).astype(np.int32)
        if weights_csr.nnz == 0:
            idelays = np.zeros(0, dtype=np.int32)
        elif idelays_raw.size == nz_mask.size:
            idelays = np.ascontiguousarray(idelays_raw[nz_mask], dtype=np.int32)
        elif idelays_raw.size == weights_csr.nnz:
            idelays = np.ascontiguousarray(idelays_raw, dtype=np.int32)
        elif idelays_raw.size == 1:
            idelays = np.full(weights_csr.nnz, int(idelays_raw[0]), dtype=np.int32)
        else:
            raise ValueError(
                f"Projection idelays size {idelays_raw.size} does not match nnz {weights_csr.nnz}."
            )

        raw_src_cvar = p.source_cvar
        if isinstance(raw_src_cvar, str) or (
            isinstance(raw_src_cvar, (list, tuple, np.ndarray))
            and any(isinstance(v, (str, np.str_)) for v in np.atleast_1d(raw_src_cvar))
        ):
            raw_src_cvar = resolve_source_cvar(src_models[src_name], raw_src_cvar)
        raw_tgt_cvar = p.target_cvar
        if isinstance(raw_tgt_cvar, str) or (
            isinstance(raw_tgt_cvar, (list, tuple, np.ndarray))
            and any(isinstance(v, (str, np.str_)) for v in np.atleast_1d(raw_tgt_cvar))
        ):
            raw_tgt_cvar = resolve_target_cvar(tgt_models[tgt_name], raw_tgt_cvar)

        src_cvars_list = [int(v) for v in np.atleast_1d(raw_src_cvar)]
        tgt_cvars_list = [int(v) for v in np.atleast_1d(raw_tgt_cvar)]
        coupling_kind, coupling_params = _pack_mosaic_coupling(
            p.cfun, n_src_cvars=len(src_cvars_list)
        )

        is_collapsing = coupling_kind in (
            ir.CouplingKind.SigmoidalJansenRit,
            ir.CouplingKind.PreSigmoidalMosaicDynamic,
            ir.CouplingKind.PreSigmoidalClassicDynamic,
        )
        tgt_model = tgt_models[tgt_name]
        tgt_model_cvar = np.asarray(tgt_model.cvar, dtype=np.int32).ravel()
        tsc = _target_scales_raw(p)

        channels: List[ir.ChannelSpec] = []
        if len(tgt_cvars_list) == 1:
            tgt = tgt_cvars_list[0]
            tgt_state_cvar = int(tgt_model_cvar[tgt]) if tgt < tgt_model_cvar.size else 0
            ts = float(tsc[0]) if (tsc is not None and tsc.size > 0) else 1.0
            if is_collapsing or len(src_cvars_list) == 1:
                channels.append(
                    ir.ChannelSpec(list(src_cvars_list), tgt, ts, tgt_state_cvar)
                )
            else:
                for sc in src_cvars_list:
                    channels.append(ir.ChannelSpec([sc], tgt, ts, tgt_state_cvar))
        else:
            for ch_i, tgt in enumerate(tgt_cvars_list):
                if is_collapsing or len(src_cvars_list) == 1:
                    srcs = list(src_cvars_list)
                else:
                    srcs = [src_cvars_list[ch_i]]
                if tsc is not None and ch_i < tsc.size:
                    ts = float(tsc[ch_i])
                elif tsc is not None and tsc.size == 1:
                    ts = float(tsc[0])
                else:
                    ts = 1.0
                tgt_state_cvar = (
                    int(tgt_model_cvar[tgt]) if tgt < tgt_model_cvar.size else 0
                )
                channels.append(ir.ChannelSpec(srcs, tgt, ts, tgt_state_cvar))

        pspec = ir.ProjectionSpec()
        pspec.name = str(entry["canonical"])
        pspec.src_subnet = subnet_index[src_name]
        pspec.tgt_subnet = subnet_index[tgt_name]
        pspec.weights = np.ascontiguousarray(weights_csr.data, dtype=np.float32)
        pspec.indices = np.ascontiguousarray(weights_csr.indices, dtype=np.int32)
        pspec.indptr = np.ascontiguousarray(weights_csr.indptr, dtype=np.int32)
        pspec.idelays = idelays
        p_lengths = getattr(p, "lengths", None)
        if p_lengths is not None and weights_csr.nnz > 0:
            lengths_vec = None
            if (
                getattr(p_lengths, "nnz", 0) == weights_csr.nnz
                and np.array_equal(p_lengths.indptr, weights_csr.indptr)
                and np.array_equal(p_lengths.indices, weights_csr.indices)
            ):
                lengths_vec = np.ascontiguousarray(p_lengths.data, dtype=np.float32)
            elif getattr(p_lengths, "nnz", 0) == nz_mask.size and nz_mask.size > 0:
                lengths_vec = np.ascontiguousarray(
                    p_lengths.data[nz_mask], dtype=np.float32
                )
            elif getattr(p_lengths, "nnz", 0) > 0:
                w_coo = weights_csr.tocoo()
                lengths_vec = np.ascontiguousarray(
                    np.asarray(p_lengths[w_coo.row, w_coo.col], dtype=np.float32).ravel(),
                    dtype=np.float32,
                )
            if (
                lengths_vec is not None
                and lengths_vec.size > 0
                and np.any(lengths_vec != 0)
                and np.all(np.isfinite(lengths_vec))
                and np.all(lengths_vec >= 0.0)
            ):
                pspec.lengths = lengths_vec
        p_cv = getattr(p, "cv", None)
        if p_cv is not None:
            cv_f = float(np.asarray(p_cv).ravel()[0])
            if np.isfinite(cv_f) and 0.0 < cv_f <= _F32_MAX:
                pspec.cv = float(np.float32(cv_f))
        pspec.channels = channels
        pspec.coupling_kind = coupling_kind
        pspec.coupling_params = coupling_params
        pspec.scale = float(p.scale)

        if is_inter:
            mm = getattr(p, "mode_map", None)
            if mm is not None:
                pspec.mode_map = np.ascontiguousarray(mm, dtype=np.float32).ravel()
            else:
                nms = int(getattr(src_models[src_name], "number_of_modes", 1))
                nmt = int(getattr(tgt_model, "number_of_modes", 1))
                pspec.mode_map = np.ones(nms * nmt, dtype=np.float32)

        src_sn = subnets_in[subnet_index[src_name]]
        tgt_sn = subnets_in[subnet_index[tgt_name]]
        src_rm = getattr(src_sn, "surface_region_mapping", None)
        src_n_rois = int(getattr(src_sn, "n_rois", 0) or 0)
        tgt_rm = getattr(tgt_sn, "surface_region_mapping", None)
        tgt_n_rois = int(getattr(tgt_sn, "n_rois", 0) or 0)

        if not is_inter:
            if (
                src_rm is not None
                and src_n_rois > 0
                and weights_csr.shape == (src_n_rois, src_n_rois)
            ):
                pspec.src_history_space = ir.SpaceKind.RoiPooled
                pspec.tgt_state_space = ir.SpaceKind.RoiPooled
                pspec.csr_row_space = ir.SpaceKind.RoiPooled
                pspec.csr_col_space = ir.SpaceKind.RoiPooled
                pspec.broadcast_space = ir.SpaceKind.Node
        else:
            if (
                src_rm is not None
                and src_n_rois > 0
                and weights_csr.shape[1] == src_n_rois
                and src_n_rois != int(src_sn.nnodes)
            ):
                pspec.src_history_space = ir.SpaceKind.RoiPooled
                pspec.csr_col_space = ir.SpaceKind.RoiPooled
            if (
                tgt_rm is not None
                and tgt_n_rois > 0
                and weights_csr.shape[0] == tgt_n_rois
                and tgt_n_rois != int(tgt_sn.nnodes)
            ):
                pspec.tgt_state_space = ir.SpaceKind.RoiPooled
                pspec.csr_row_space = ir.SpaceKind.RoiPooled
                pspec.broadcast_space = ir.SpaceKind.Node

        proj_specs.append(pspec)

    net_spec = ir.NetworkSpec()
    net_spec.subnets = subnet_specs
    net_spec.projections = proj_specs
    net_spec.coupling_schedule = coupling_schedule
    net_spec.profile = profile

    # ---- MonitorSpecs ----
    from tvb.simulator import monitors as tvb_mon

    def _mosaic_mode_reduction(mon_obj) -> ir.ModeReduction:
        if profile == ir.ScientificProfile.ClassicCompat:
            return ir.ModeReduction.Preserve
        if isinstance(
            mon_obj,
            (tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage),
        ):
            return ir.ModeReduction.Preserve
        return ir.ModeReduction.Sum

    mode_red = (
        ir.ModeReduction.Preserve
        if profile == ir.ScientificProfile.ClassicCompat
        else ir.ModeReduction.Sum
    )
    is_mosaic_legacy = profile == ir.ScientificProfile.MosaicLegacy
    if network_set._is_merged_mode():
        total_global_nodes = (
            max(int(ix) for sn in subnets_in for ix in sn.node_indices) + 1
        )
    else:
        total_global_nodes = sum(int(sn.nnodes) for sn in subnets_in)
    mon_specs: List[ir.MonitorSpec] = []
    if monitors is None and subnet_monitors is None:
        for si in range(len(subnet_specs)):
            ms = ir.MonitorSpec()
            ms.kind = ir.MonitorKind.Raw
            ms.scope = ir.MonitorScope.Local
            ms.subnet_idx = si
            ms.sample_mode = ir.SampleMode.Point
            ms.mode_reduction = mode_red
            ms.mosaic_legacy_timestamps = is_mosaic_legacy
            mon_specs.append(ms)
    else:
        default_sn = subnets_in[0] if len(subnets_in) == 1 else None
        per_sn_types = (
            tvb_mon.Raw,
            tvb_mon.SubSample,
            tvb_mon.TemporalAverage,
            tvb_mon.Bold,
            tvb_mon.AfferentCoupling,
            tvb_mon.AfferentCouplingTemporalAverage,
        )
        for mon in (monitors or ()):
            mon_mode_red = _mosaic_mode_reduction(mon)
            if (
                split_per_subnet
                and len(subnets_in) > 1
                and not isinstance(mon, ir.MonitorSpec)
                and isinstance(mon, per_sn_types)
                and not isinstance(mon, tvb_mon.BoldRegionROI)
            ):
                for si, sn_obj in enumerate(subnets_in):
                    mon_specs.append(
                        _lower_monitor(
                            mon,
                            profile=profile,
                            scope=ir.MonitorScope.Local,
                            subnet_idx=si,
                            mode_reduction=mon_mode_red,
                            dt_fallback=float(sn_obj.scheme.dt),
                            rng_mode=rng_mode,
                            subnet_hint=sn_obj,
                        )
                    )
            else:
                mon_specs.append(
                    _lower_monitor(
                        mon,
                        profile=profile,
                        scope=ir.MonitorScope.Global,
                        subnet_idx=0,
                        mode_reduction=mon_mode_red,
                        dt_fallback=dt0,
                        rng_mode=rng_mode,
                        subnet_hint=default_sn,
                        total_global_nodes=total_global_nodes,
                    )
                )
        if subnet_monitors is not None:
            for sname, mon_list in subnet_monitors.items():
                if sname not in subnet_index:
                    raise ValueError(
                        f"Unknown subnetwork {sname!r} in subnet_monitors; "
                        f"expected one of {list(subnet_index.keys())}."
                    )
                si = subnet_index[sname]
                sn_obj = subnets_in[si]
                sn_dt = float(sn_obj.scheme.dt)
                for mon in (mon_list or ()):
                    mon_specs.append(
                        _lower_monitor(
                            mon,
                            profile=profile,
                            scope=ir.MonitorScope.Local,
                            subnet_idx=si,
                            mode_reduction=_mosaic_mode_reduction(mon),
                            dt_fallback=sn_dt,
                            rng_mode=rng_mode,
                            subnet_hint=sn_obj,
                        )
                    )

    return net_spec, mon_specs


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

    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    prof_enum = _resolve_mosaic_profile(profile)
    nstep_int = int(nstep)
    net_spec, mon_specs = lower_mosaic_network(
        network_set,
        monitors=monitors,
        profile=prof_enum,
        coupling_schedule=coupling_schedule,
        nstep=nstep_int,
        rng_mode=rng_mode,
        subnet_monitors=subnet_monitors,
        split_per_subnet=split_per_subnet,
    )

    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    runner = ir.IrRunner(compiled_net, mon_plan)

    x0_list: List[np.ndarray] = []
    for si, sn_spec in enumerate(net_spec.subnets):
        n_svar = int(compiled_net.subnets[si].n_svar)
        shape = (n_svar, int(sn_spec.n_nodes), int(sn_spec.n_modes))
        if initial_states is not None and si < len(initial_states) and initial_states[si] is not None:
            x0 = np.ascontiguousarray(initial_states[si], dtype=np.float32).reshape(shape)
        else:
            x0 = np.zeros(shape, dtype=np.float32)
        x0_list.append(x0)
        runner.set_initial_state(si, x0)

    try:
        outputs = runner.run(nstep_int)
    finally:
        if not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error()):
            for si, sn in enumerate(network_set.subnets):
                if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                    _sync_noise_from_runner(
                        getattr(sn.scheme, "noise", None),
                        runner,
                        si,
                        compiled_net.subnets[si],
                        sn.model,
                        sync_mt=(rng_mode == "numpy"),
                    )

    if master_grid_zoh and nstep_int > 0:
        dt0 = min(float(sn.scheme.dt) for sn in network_set.subnets)
        point_raw_kinds = {
            ir.MonitorKind.Raw,
            ir.MonitorKind.AfferentCoupling,
        }
        periodic_zoh_kinds = {
            ir.MonitorKind.TemporalAverage,
            ir.MonitorKind.SubSample,
            ir.MonitorKind.AfferentCouplingTemporalAverage,
        }
        zoh_kinds = point_raw_kinds | periodic_zoh_kinds

        def _mspec_cat(ms) -> str:
            if ms.kind in (
                ir.MonitorKind.AfferentCoupling,
                ir.MonitorKind.AfferentCouplingTemporalAverage,
            ):
                return "ctavg"
            if ms.kind in (ir.MonitorKind.Raw, ir.MonitorKind.SubSample):
                return "raw"
            return "tavg"

        def _mspec_emit_ticks(ms) -> Tuple[int, int]:
            si_m = int(ms.subnet_idx)
            use_mc_m = bool(getattr(ms, "use_master_clock", False))
            sn_dt_m = dt0 if use_mc_m else float(net_spec.subnets[si_m].dt)
            k_m = 1 if use_mc_m else max(1, int(round(sn_dt_m / dt0)))
            if ms.kind in point_raw_kinds:
                istep_m = 1
            else:
                p_m = float(getattr(ms, "period", 0.0) or 0.0)
                istep_m = (
                    max(1, int(round(p_m / sn_dt_m)))
                    if (p_m > 0.0 and sn_dt_m > 0.0)
                    else 1
                )
            return k_m, istep_m

        master_rate_cats = {
            _mspec_cat(ms)
            for ms in mon_specs
            if ms.scope == ir.MonitorScope.Local
            and ms.kind in zoh_kinds
            and _mspec_emit_ticks(ms) == (1, 1)
        }
        expanded_outs: List[Tuple[np.ndarray, np.ndarray]] = []
        for mspec, (t_arr, d_arr) in zip(mon_specs, outputs):
            t_np = np.asarray(t_arr, dtype=np.float64)
            d_np = np.asarray(d_arr, dtype=np.float32)
            if mspec.scope == ir.MonitorScope.Local and mspec.kind in zoh_kinds:
                si = int(mspec.subnet_idx)
                K_j, istep_local = _mspec_emit_ticks(mspec)
                is_pt = mspec.kind in point_raw_kinds
                # Only expand slow-step (istep_local == 1) traces when they are
                # point-raw or aligned against a master-rate sibling monitor;
                # periodic monitors (e.g. period > sn_dt or shared period) already
                # emit on their target grid and must not be duplicated.
                if K_j > 1 and istep_local == 1 and (
                    is_pt or _mspec_cat(mspec) in master_rate_cats
                ):
                    is_state_raw = mspec.kind in (
                        ir.MonitorKind.Raw,
                        ir.MonitorKind.SubSample,
                        ir.MonitorKind.TemporalAverage,
                    )
                    init_obs = (
                        _compute_init_voi_obs(
                            x0_list[si],
                            net_spec.subnets[si].voi_specs,
                            mspec.mode_reduction,
                            mspec.voi_indices,
                        )
                        if is_state_raw
                        else None
                    )
                    t_np, d_np = _zoh_expand_trace(
                        t_np,
                        d_np,
                        K=K_j,
                        nstep=nstep_int,
                        dt0=dt0,
                        profile=prof_enum,
                        time_axis=0,
                        init_obs=init_obs,
                        is_point_raw=True,
                    )
            expanded_outs.append((t_np, d_np))
        return expanded_outs

    return outputs


# ---------------------------------------------------------------------------
# Layer 4 Sweep Adapter (Milestone M3b)
# ---------------------------------------------------------------------------


def classify_sweep_override(model, param_name: str) -> ir.SweepParamClass:
    """Classify a model parameter sweep override via Layer 0 ``ir.classify_sweep_param``.

    Accepts a TVB :class:`~tvb.simulator.models.base.Model` instance, a model
    subclass, or a model class name string.
    """
    if isinstance(model, str):
        model_name = model
    elif isinstance(model, type):
        model_name = model.__name__
    else:
        model_name = type(model).__name__
    if not isinstance(model, (str, type)) and ir.find_model_by_name(model_name) is None:
        svd = getattr(model, "state_variable_dfuns", None)
        if isinstance(svd, dict) and svd:
            custom_info = _lookup_model_info(model, allow_custom=True)
            return (
                ir.SweepParamClass.LanePatchable
                if str(param_name) in custom_info.parm_names
                else ir.SweepParamClass.Structural
            )
    return ir.classify_sweep_param(model_name, str(param_name))


def _clone_model(model):
    """Create an independent TVB ``Model`` clone safe for ``configure()``."""
    cls = type(model)
    kwargs = {}
    for attr in getattr(cls, "declarative_attrs", ()):
        if attr in ("gid", "title"):
            continue
        desc = getattr(cls, attr, None)
        if getattr(desc, "final", False):
            continue
        val = getattr(model, attr, None)
        if val is None:
            continue
        if isinstance(val, np.ndarray):
            kwargs[attr] = val.copy()
        elif isinstance(val, list):
            kwargs[attr] = list(val)
        elif isinstance(val, dict):
            kwargs[attr] = copy.deepcopy(val)
        else:
            kwargs[attr] = val
    clone = cls(**kwargs)
    for extra in ("number_of_modes", "nu", "nv"):
        if extra in vars(model):
            setattr(clone, extra, getattr(model, extra))
    return clone


def _set_model_param_scalar(model_clone, param_name: str, value: float) -> None:
    """Assign a scalar sweep value to *param_name* on a cloned TVB Model."""
    if ":" in param_name:
        base, idx_s = param_name.split(":", 1)
        idx = int(idx_s)
        cur = np.array(getattr(model_clone, base), dtype=np.float64, copy=True)
        if cur.ndim == 1:
            cur[idx] = float(value)
        else:
            cur[..., idx] = float(value)
        setattr(model_clone, base, cur)
        return

    cur = getattr(model_clone, param_name, None)
    if isinstance(cur, np.ndarray):
        if np.issubdtype(cur.dtype, np.bool_):
            arr = np.array([bool(value)], dtype=cur.dtype)
        elif np.issubdtype(cur.dtype, np.integer):
            arr = np.array([int(round(float(value)))], dtype=cur.dtype)
        else:
            arr = np.array([float(value)], dtype=cur.dtype)
        setattr(model_clone, param_name, arr)
    else:
        setattr(model_clone, param_name, np.array([float(value)], dtype=np.float64))


def _parse_subnet_param_key(raw_param: str) -> Tuple[str, int]:
    """Parse optional ``param[node_idx]`` syntax, returning ``(param_name, node_idx)``.

    Returns ``-1`` only when no bracketed index is present. Explicit negative
    indices (such as ``param[-1]``) raise :class:`ValueError` rather than
    colliding with the whole-subnet sentinel.
    """
    if raw_param.endswith("]") and "[" in raw_param:
        base, idx_part = raw_param[:-1].rsplit("[", 1)
        if base and idx_part:
            try:
                node_idx = int(idx_part)
            except ValueError:
                pass
            else:
                if node_idx < 0:
                    raise ValueError(
                        f"Negative node index {node_idx} is not supported in sweep key {raw_param!r}."
                    )
                return base, node_idx
    return raw_param, -1


def _lower_feature_params(
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]],
) -> ir.FeatureParams:
    """Normalize ``feature_params`` (``ir.FeatureParams``, mapping, or ``None``)."""
    return ir.FeatureParams.from_options(feature_params)


def lower_sweep_overrides(
    network_set,
    net_spec: ir.NetworkSpec,
    compiled_net: ir.CompiledNetwork,
    param_grid: Optional[Mapping[str, Sequence[float]]],
    *,
    monitors: Optional[Sequence] = None,
    mon_specs: Optional[Sequence[ir.MonitorSpec]] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
) -> List[ir.SweepOverrideSpec]:
    """Lower a named parameter-sweep grid into typed ``ir.SweepOverrideSpec`` entries.

    Supported key formats (matching :class:`CppBackend` conventions):
      - ``"<subnet>.<param>"`` (or ``"<subnet>.<param>[<node_idx>]"``): subnet model
        parameter classified via ``ir.classify_sweep_param`` into ``LanePatchable``,
        ``DerivedRecompute``, or ``Structural`` (raising ``ValueError`` before execution).
      - ``"<proj>.<cfun_attr>"``: coupling function parameter (``OverrideTarget.CouplingParam``).
      - ``"<proj>.scale"``: projection output scale (``OverrideTarget.CouplingScale``).
      - ``"<subnet>.stim.<stim_idx>.scale"`` (or ``"<subnet>.stim.scale"``):
        per-lane stimulus scale (``OverrideTarget.StimScale``).
      - ``"<subnet>.nsig"``, ``"<subnet>.nsig.<svar>"`` (with optional ``[<node>]``):
        subnet noise diffusion override (``OverrideTarget.SubnetNsig``).
      - ``"<subnet>.noise_scale"`` / ``"noise_scale"`` (when unambiguous):
        linear noise amplitude multiplier (``OverrideTarget.SubnetNoiseScale``).
      - ``"<monitor>.obsnoise_scale"`` / ``"<subnet>.<monitor>.obsnoise_scale"``:
        projection monitor observation noise scale (``OverrideTarget.MonitorObsNoiseScale``).
      - Legacy top-level coupling aliases (``"coupling_scale"``, ``"coupling_a"``,
        ``"coupling_b"``, ``"scale"``, ``"sigma"``, ``"midpoint"``).
    """
    if not param_grid:
        return []

    parsed_grid: List[Tuple[str, np.ndarray]] = []
    n_sweep: Optional[int] = None
    for key, raw_vals in param_grid.items():
        arr = np.ascontiguousarray(raw_vals, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(
                f"Sweep parameter {key!r} values must be 1D, got shape {arr.shape}."
            )
        if n_sweep is None:
            n_sweep = int(arr.shape[0])
        elif int(arr.shape[0]) != n_sweep:
            raise ValueError(
                f"All sweep parameters must have the same length: {key!r} has "
                f"length {arr.shape[0]}, expected {n_sweep}."
            )
        parsed_grid.append((str(key), arr))

    if n_sweep is None or n_sweep == 0:
        return []

    import types

    from tvb.simulator.backend.mosaic_common import (
        _build_monitor_registry,
        _build_projection_registry,
        _lookup_monitor_entry,
        _lookup_projection_entry,
    )

    if _is_mosaic_simulator(network_set):
        network_set = network_set.nets

    is_classic = _is_classic_simulator(network_set)
    if is_classic:
        m_cl = getattr(network_set, "model", None)
        scheme_cl = getattr(network_set, "integrator", None)
        subnets_in = [types.SimpleNamespace(name="classic", model=m_cl, scheme=scheme_cl)]
        subnet_index = {"classic": 0}
        if len(net_spec.projections) == 1:
            pspec0 = net_spec.projections[0]
            cfun_cl = getattr(network_set, "coupling", None)
            lengths_cl = (
                pspec0.lengths
                if (
                    len(pspec0.lengths) == len(pspec0.weights)
                    and len(pspec0.lengths) > 0
                    and bool(np.any(np.asarray(pspec0.lengths) != 0))
                )
                else None
            )
            proj_obj = types.SimpleNamespace(cfun=cfun_cl, lengths=lengths_cl)
            aliases0 = {str(pspec0.name), "connectivity", "coupling"}
            entry0 = {
                "index": 0,
                "proj": proj_obj,
                "canonical": str(pspec0.name),
                "aliases": aliases0,
                "is_inter": True,
            }
            proj_registry = [entry0]
            proj_lookup = [(0, proj_obj, pspec0, aliases0, True)]
        else:
            proj_registry = []
            proj_lookup = []

        def _find_projection(proj_key: str):
            pk = str(proj_key)
            for idx_e, entry in enumerate(proj_registry):
                if pk == entry["canonical"] or pk in entry["aliases"]:
                    return proj_lookup[idx_e]
            return None
    else:
        subnets_in = list(network_set.subnets)
        subnet_index = {str(sn.name): si for si, sn in enumerate(subnets_in)}

        # Collect projections via the shared registry (exact lower_mosaic_network order).
        proj_registry = _build_projection_registry(network_set)
        if len(proj_registry) != len(net_spec.projections):
            raise ValueError(
                f"Projection count mismatch between NetworkSet ({len(proj_registry)}) "
                f"and NetworkSpec ({len(net_spec.projections)})."
            )

        proj_lookup = []
        for entry in proj_registry:
            pi = int(entry["index"])
            p = entry["proj"]
            pspec = net_spec.projections[pi]
            aliases = set(entry["aliases"])
            aliases.add(str(pspec.name))
            proj_lookup.append((pi, p, pspec, aliases, bool(entry["is_inter"])))

        def _find_projection(proj_key: str):
            entry = _lookup_projection_entry(proj_registry, proj_key)
            if entry is None:
                return None
            return proj_lookup[int(entry["index"])]

    has_py_monitors = monitors is not None or subnet_monitors is not None
    mon_registry = _build_monitor_registry(
        monitors=(monitors if has_py_monitors else mon_specs),
        subnet_monitors=(subnet_monitors if has_py_monitors else None),
        network_set=(None if is_classic else network_set),
    )
    stoch_subnet_indices = [
        si
        for si, sn in enumerate(subnets_in)
        if getattr(sn, "scheme", None) is not None
        and "Stochastic" in type(sn.scheme).__name__
        and getattr(sn.scheme, "noise", None) is not None
    ]

    proj_lookup_inter = [e for e in proj_lookup if e[4]]
    proj_lookup_intra = [e for e in proj_lookup if not e[4]]

    raw_keys_only = [k for k, _ in parsed_grid]
    if "cv" in raw_keys_only and "conduction_speed" in raw_keys_only:
        raise ValueError(
            "Cannot specify both 'cv' and 'conduction_speed' in the same sweep."
        )
    explicit_cv_pis = set()
    for rk in raw_keys_only:
        eff_rk = rk
        if "." in eff_rk:
            h_rk, t_rk = eff_rk.split(".", 1)
            if (
                h_rk == "coupling"
                and "coupling" not in subnet_index
                and _find_projection("coupling") is None
                and len(proj_lookup) == 1
            ):
                eff_rk = f"{proj_registry[0]['canonical']}.{t_rk}"
        if "." in eff_rk:
            p_rk, a_rk = eff_rk.rsplit(".", 1)
            if a_rk == "cv":
                found_rk = _find_projection(p_rk)
                if found_rk is not None:
                    explicit_cv_pis.add(found_rk[0])

    overrides: List[ir.SweepOverrideSpec] = []
    subnet_lane_overrides: Dict[int, List[Tuple[str, np.ndarray, int]]] = {}
    subnet_derived_overrides: Dict[int, List[Tuple[str, np.ndarray]]] = {}

    for key, vals_f32 in parsed_grid:
        eff_key = key
        parts = eff_key.split(".")

        # 0. Noise overrides ("noise_scale", "{subnet}.noise_scale", "{subnet}.nsig*",
        #    and "{monitor}.obsnoise_scale")
        if key == "noise_scale":
            if len(stoch_subnet_indices) != 1:
                if not stoch_subnet_indices:
                    raise ValueError(
                        "Cannot resolve 'noise_scale': no subnetwork has a stochastic "
                        "integrator with noise."
                    )
                cand_names = [subnets_in[i].name for i in stoch_subnet_indices]
                raise ValueError(
                    f"Ambiguous sweep key 'noise_scale': multiple stochastic subnetworks "
                    f"{cand_names}; specify '<subnet>.noise_scale'."
                )
            if np.any(~np.isfinite(vals_f32)) or np.any(vals_f32 < 0.0):
                raise ValueError(f"Sweep key {key!r} values must be finite and >= 0.")
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.SubnetNoiseScale,
                    index=stoch_subnet_indices[0],
                    param_idx=0,
                    node_idx=-1,
                    stim_idx=0,
                    values=vals_f32,
                )
            )
            continue

        if parts[0] in subnet_index and len(parts) in (2, 3):
            sname = parts[0]
            si = subnet_index[sname]

            def _require_stochastic_subnet():
                sn_obj = subnets_in[si]
                sn_spec = net_spec.subnets[si]
                if (
                    getattr(sn_obj, "scheme", None) is None
                    or "Stochastic" not in type(sn_obj.scheme).__name__
                    or sn_spec.noise.kind == _noise_kind_disabled()
                ):
                    raise ValueError(
                        f"Sweep key {key!r} requires stochastic integrator with noise on subnet {sname!r}."
                    )
                return sn_obj

            if len(parts) == 2 and parts[1] == "noise_scale":
                if np.any(~np.isfinite(vals_f32)) or np.any(vals_f32 < 0.0):
                    raise ValueError(f"Sweep key {key!r} values must be finite and >= 0.")
                _require_stochastic_subnet()
                overrides.append(
                    ir.SweepOverrideSpec(
                        target=ir.OverrideTarget.SubnetNoiseScale,
                        index=si,
                        param_idx=0,
                        node_idx=-1,
                        stim_idx=0,
                        values=vals_f32,
                    )
                )
                continue
            head1, nidx1 = _parse_subnet_param_key(parts[1])
            if (len(parts) == 2 and head1 == "nsig") or (
                len(parts) == 3 and parts[1] == "nsig"
            ):
                if np.any(~np.isfinite(vals_f32)) or np.any(vals_f32 < 0.0):
                    raise ValueError(f"Sweep key {key!r} values must be finite and >= 0.")
                sn_obj = _require_stochastic_subnet()
                n_nodes = int(compiled_net.subnets[si].n_nodes)
                if len(parts) == 2:
                    pidx = -1
                    node_idx = nidx1
                else:
                    sv_name, node_idx = _parse_subnet_param_key(parts[2])
                    sv_names = list(getattr(sn_obj.model, "state_variables", None) or ())
                    if sv_name not in sv_names:
                        raise ValueError(
                            f"Unknown state variable {sv_name!r} for subnet {sname!r} "
                            f"in sweep key {key!r}; expected one of {sv_names}."
                        )
                    nonint = set(
                        getattr(sn_obj.model, "non_integrated_variables", None) or ()
                    )
                    if sv_name in nonint:
                        raise ValueError(
                            f"State variable {sv_name!r} on subnet {sname!r} is "
                            "non-integrated and cannot receive noise."
                        )
                    pidx = sv_names.index(sv_name)
                if node_idx != -1 and (node_idx < 0 or node_idx >= n_nodes):
                    raise ValueError(
                        f"Node index {node_idx} out of range for subnet {sname!r} "
                        f"(n_nodes={n_nodes}) in sweep key {key!r}."
                    )
                overrides.append(
                    ir.SweepOverrideSpec(
                        target=ir.OverrideTarget.SubnetNsig,
                        index=si,
                        param_idx=pidx,
                        node_idx=node_idx,
                        stim_idx=0,
                        values=vals_f32,
                    )
                )
                continue

        if len(parts) >= 2 and parts[-1] == "obsnoise_scale":
            if np.any(~np.isfinite(vals_f32)) or np.any(vals_f32 < 0.0):
                raise ValueError(f"Sweep key {key!r} values must be finite and >= 0.")
            mon_key = key.rsplit(".", 1)[0]
            mentry = _lookup_monitor_entry(mon_registry, mon_key)
            if mentry is None:
                raise ValueError(
                    f"Unknown monitor {mon_key!r} in sweep key {key!r}; "
                    f"available monitors: {[e['canonical'] for e in mon_registry]}."
                )
            mi = int(mentry["index"])
            if mon_specs is not None and 0 <= mi < len(mon_specs):
                if mon_specs[mi].obsnoise.kind == _noise_kind_disabled():
                    raise ValueError(
                        f"Monitor {mon_key!r} does not have observation noise configured."
                    )
            elif getattr(mentry["monitor"], "obsnoise", None) is None:
                raise ValueError(
                    f"Monitor {mon_key!r} does not have observation noise configured."
                )
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.MonitorObsNoiseScale,
                    index=mi,
                    param_idx=0,
                    node_idx=-1,
                    stim_idx=0,
                    values=vals_f32,
                )
            )
            continue

        # 1. Stimulus scale: "<subnet>.stim.<idx>.scale", "<subnet>.stim.scale",
        #    or 1-subnet aliases "stimulus.scale", "stim.scale", "stim.<idx>.scale"
        if (
            parts[-1] == "scale"
            and (
                (len(parts) == 2 and parts[0] in ("stim", "stimulus") and parts[0] not in subnet_index)
                or (len(parts) == 3 and parts[0] in ("stim", "stimulus") and parts[0] not in subnet_index)
            )
        ):
            if len(subnets_in) != 1:
                raise ValueError(
                    f"Ambiguous stimulus key {key!r} on multi-subnet network; "
                    "use '<subnet>.stim.<idx>.scale'."
                )
            si = 0
            n_stims = len(net_spec.subnets[si].stimuli)
            if len(parts) == 3:
                try:
                    stim_idx = int(parts[1])
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid stimulus index in sweep key {key!r}."
                    ) from exc
                if stim_idx < 0 or stim_idx >= n_stims:
                    raise ValueError(
                        f"Stimulus index {stim_idx} out of range for subnet {subnets_in[si].name!r} "
                        f"(has {n_stims} stimuli)."
                    )
            else:
                if n_stims == 0:
                    raise ValueError(
                        f"Subnet {subnets_in[si].name!r} has no stimuli for sweep key {key!r}."
                    )
                if n_stims != 1:
                    raise ValueError(
                        f"Ambiguous stimulus key {key!r} on subnet {subnets_in[si].name!r} "
                        f"with {n_stims} stimuli; specify '{subnets_in[si].name}.stim.<idx>.scale'."
                    )
                stim_idx = 0
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.StimScale,
                    index=si,
                    param_idx=0,
                    node_idx=-1,
                    stim_idx=stim_idx,
                    values=vals_f32,
                )
            )
            continue
        if (
            len(parts) == 4
            and parts[0] in subnet_index
            and parts[1] in ("stim", "stimulus")
            and parts[3] == "scale"
        ):
            si = subnet_index[parts[0]]
            try:
                stim_idx = int(parts[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid stimulus index in sweep key {key!r}."
                ) from exc
            n_stims = len(net_spec.subnets[si].stimuli)
            if stim_idx < 0 or stim_idx >= n_stims:
                raise ValueError(
                    f"Stimulus index {stim_idx} out of range for subnet {parts[0]!r} "
                    f"(has {n_stims} stimuli)."
                )
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.StimScale,
                    index=si,
                    param_idx=0,
                    node_idx=-1,
                    stim_idx=stim_idx,
                    values=vals_f32,
                )
            )
            continue

        if (
            len(parts) == 3
            and parts[0] in subnet_index
            and parts[1] in ("stim", "stimulus")
            and parts[2] == "scale"
        ):
            si = subnet_index[parts[0]]
            n_stims = len(net_spec.subnets[si].stimuli)
            if n_stims == 0:
                raise ValueError(
                    f"Subnet {parts[0]!r} has no stimuli for sweep key {key!r}."
                )
            if n_stims != 1:
                raise ValueError(
                    f"Ambiguous stimulus key {key!r} on subnet {parts[0]!r} "
                    f"with {n_stims} stimuli; specify '{parts[0]}.stim.<idx>.scale'."
                )
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.StimScale,
                    index=si,
                    param_idx=0,
                    node_idx=-1,
                    stim_idx=0,
                    values=vals_f32,
                )
            )
            continue

        # 2. Bare "cv" / "conduction_speed" broadcasts across all delayed projections
        #    (explicit "<proj>.cv" overrides take precedence), and legacy coupling
        #    aliases prefer inter-subnet projections when unambiguous.
        if "." not in eff_key and eff_key in ("cv", "conduction_speed"):
            all_delayed = [
                e for e in proj_lookup
                if (
                    len(e[2].lengths) == len(e[2].weights)
                    and len(e[2].lengths) > 0
                    and bool(np.any(np.asarray(e[2].lengths) != 0))
                    and getattr(e[1], "lengths", None) is not None
                )
            ]
            if not all_delayed:
                raise ValueError(
                    f"Cannot sweep {key!r}: network has no projections with non-zero tract lengths."
                )
            targets = [e for e in all_delayed if e[0] not in explicit_cv_pis]
            if not targets:
                raise ValueError(
                    f"Sweep key {key!r} has no remaining delayed projections because explicit "
                    "'<proj>.cv' overrides already cover all delayed projections."
                )
            if len(all_delayed) > 1 or bool(explicit_cv_pis):
                target_names = [net_spec.projections[e[0]].name for e in targets]
                if explicit_cv_pis:
                    ov_names = [
                        net_spec.projections[pi].name for pi in sorted(explicit_cv_pis)
                    ]
                    warnings.warn(
                        f"Sweep key {key!r} broadcasts conduction speed across delayed "
                        f"projections {target_names} (explicit '<proj>.cv' takes precedence "
                        f"for {ov_names}).",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    warnings.warn(
                        f"Sweep key {key!r} broadcasts conduction speed across all delayed "
                        f"projections {target_names}; specify '<proj>.cv' explicitly to "
                        "target one projection.",
                        UserWarning,
                        stacklevel=2,
                    )
            for e in targets:
                overrides.append(
                    ir.SweepOverrideSpec(
                        target=ir.OverrideTarget.ProjectionCv,
                        index=e[0],
                        param_idx=0,
                        node_idx=-1,
                        stim_idx=0,
                        values=vals_f32,
                    )
                )
            continue

        if "." not in eff_key and eff_key in _NAMED_PARAM_ALIASES:
            alias_attr = _NAMED_PARAM_ALIASES[eff_key]["attr"]
            inter_cf = []
            intra_cf = []
            saw_static_global_t = False
            for e in proj_lookup_inter:
                p_e = e[1]
                if getattr(p_e, "cfun", None) is None:
                    continue
                _, cfun_cls = _resolve_stock_coupling_base(p_e.cfun)
                if (cfun_cls, alias_attr) in _IR_CFUN_ATTR_TO_IDX:
                    pidx_e = _IR_CFUN_ATTR_TO_IDX[(cfun_cls, alias_attr)]
                    if (
                        cfun_cls == "PreSigmoidal"
                        and pidx_e == 5
                        and (
                            e[2].coupling_kind == ir.CouplingKind.PreSigmoidal
                            or pidx_e >= len(e[2].coupling_params)
                        )
                    ):
                        saw_static_global_t = True
                        continue
                    inter_cf.append((e, pidx_e))
            for e in proj_lookup_intra:
                p_e = e[1]
                if getattr(p_e, "cfun", None) is None:
                    continue
                _, cfun_cls = _resolve_stock_coupling_base(p_e.cfun)
                if (cfun_cls, alias_attr) in _IR_CFUN_ATTR_TO_IDX:
                    pidx_e = _IR_CFUN_ATTR_TO_IDX[(cfun_cls, alias_attr)]
                    if (
                        cfun_cls == "PreSigmoidal"
                        and pidx_e == 5
                        and (
                            e[2].coupling_kind == ir.CouplingKind.PreSigmoidal
                            or pidx_e >= len(e[2].coupling_params)
                        )
                    ):
                        saw_static_global_t = True
                        continue
                    intra_cf.append((e, pidx_e))
            matches = inter_cf if inter_cf else intra_cf
            if not matches and saw_static_global_t:
                raise ValueError(
                    f"Cannot sweep {key!r}: PreSigmoidal.globalT requires dynamic=True."
                )
            if len(matches) == 1:
                (pi, p, pspec, _aliases, _is_inter), pidx = matches[0]
                vals_use = vals_f32
                if (
                    pspec.coupling_kind == ir.CouplingKind.SigmoidalJansenRitLegacy
                    and pidx == 0
                    and bool(np.asarray(getattr(p.cfun, "use_classic", 1)).ravel()[0])
                ):
                    vals_use = np.ascontiguousarray(vals_f32 * vals_f32, dtype=np.float32)
                overrides.append(
                    ir.SweepOverrideSpec(
                        target=ir.OverrideTarget.CouplingParam,
                        index=pi,
                        param_idx=pidx,
                        node_idx=-1,
                        stim_idx=0,
                        values=vals_use,
                    )
                )
                continue
            if len(matches) > 1:
                cands = [f"{net_spec.projections[e[0]].name}.{alias_attr}" for e, _ in matches]
                raise ValueError(
                    f"Ambiguous coupling alias {key!r} across projections {cands}; "
                    f"specify '<proj>.{alias_attr}' explicitly."
                )

        # Expand unambiguous 1-subnet 'model.<param>' and 1-projection 'coupling.<attr>' shorthands.
        if "." in eff_key:
            head_k, tail_k = eff_key.split(".", 1)
            if (
                head_k == "model"
                and "model" not in subnet_index
                and _find_projection("model") is None
            ):
                if len(subnets_in) != 1:
                    raise ValueError(
                        f"Ambiguous model sweep parameter {key!r} on multi-subnet network; "
                        "use '<subnet>.<param>'."
                    )
                eff_key = f"{subnets_in[0].name}.{tail_k}"
            elif (
                head_k == "coupling"
                and "coupling" not in subnet_index
                and _find_projection("coupling") is None
            ):
                if len(proj_lookup) != 1:
                    raise ValueError(
                        f"Ambiguous coupling sweep parameter {key!r} across projections "
                        f"{[e['canonical'] for e in proj_registry]}; use '<proj>.{tail_k}'."
                    )
                eff_key = f"{proj_registry[0]['canonical']}.{tail_k}"

        # 3. Projection overrides: "<proj>.scale", "<proj>.cv", or "<proj>.<cfun_attr>"
        if "." in eff_key:
            proj_key, attr = eff_key.rsplit(".", 1)
            found_proj = _find_projection(proj_key)
            if found_proj is not None:
                pi, p, pspec, _aliases, _is_inter = found_proj
                if attr == "scale":
                    overrides.append(
                        ir.SweepOverrideSpec(
                            target=ir.OverrideTarget.CouplingScale,
                            index=pi,
                            param_idx=0,
                            node_idx=-1,
                            stim_idx=0,
                            values=vals_f32,
                        )
                    )
                    continue
                if attr == "cv":
                    if (
                        len(pspec.lengths) != len(pspec.weights)
                        or len(pspec.lengths) == 0
                        or not bool(np.any(np.asarray(pspec.lengths) != 0))
                    ):
                        raise ValueError(
                            f"Cannot sweep {key!r}: projection {proj_key!r} has no non-zero tract lengths matching weights."
                        )
                    overrides.append(
                        ir.SweepOverrideSpec(
                            target=ir.OverrideTarget.ProjectionCv,
                            index=pi,
                            param_idx=0,
                            node_idx=-1,
                            stim_idx=0,
                            values=vals_f32,
                        )
                    )
                    continue
                if p.cfun is not None:
                    _, cfun_cls = _resolve_stock_coupling_base(p.cfun)
                    if (cfun_cls, attr) in _IR_CFUN_ATTR_TO_IDX:
                        pidx = _IR_CFUN_ATTR_TO_IDX[(cfun_cls, attr)]
                        if (
                            cfun_cls == "PreSigmoidal"
                            and pidx == 5
                            and (
                                pspec.coupling_kind == ir.CouplingKind.PreSigmoidal
                                or pidx >= len(pspec.coupling_params)
                            )
                        ):
                            raise ValueError(
                                f"Cannot sweep {key!r}: PreSigmoidal.globalT requires dynamic=True "
                                f"on projection {proj_key!r}."
                            )
                        vals_use = vals_f32
                        if (
                            pspec.coupling_kind == ir.CouplingKind.SigmoidalJansenRitLegacy
                            and pidx == 0
                            and bool(np.asarray(getattr(p.cfun, "use_classic", 1)).ravel()[0])
                        ):
                            vals_use = np.ascontiguousarray(
                                vals_f32 * vals_f32, dtype=np.float32
                            )
                        overrides.append(
                            ir.SweepOverrideSpec(
                                target=ir.OverrideTarget.CouplingParam,
                                index=pi,
                                param_idx=pidx,
                                node_idx=-1,
                                stim_idx=0,
                                values=vals_use,
                            )
                        )
                        continue
                if proj_key not in subnet_index:
                    cfun_desc = type(p.cfun).__name__ if p.cfun is not None else "None"
                    raise ValueError(
                        f"Unknown coupling parameter {attr!r} for projection "
                        f"{proj_key!r} (coupling={cfun_desc})."
                    )

        # 4. Subnet model parameter: "<subnet>.<param>" or "<subnet>.<param>[<node>]"
        if "." in eff_key:
            sname, raw_param = eff_key.split(".", 1)
            if sname in subnet_index and "." not in raw_param:
                si = subnet_index[sname]
                param, node_idx = _parse_subnet_param_key(raw_param)
                n_nodes = int(compiled_net.subnets[si].n_nodes)
                if node_idx != -1 and (node_idx < 0 or node_idx >= n_nodes):
                    raise ValueError(
                        f"Node index {node_idx} out of range for subnet {sname!r} "
                        f"(n_nodes={n_nodes}) in sweep key {key!r}."
                    )
                model = subnets_in[si].model
                model_name = type(model).__name__
                base_attr = param.split(":", 1)[0]
                if not hasattr(model, base_attr) and not hasattr(type(model), base_attr):
                    raise ValueError(
                        f"Unknown parameter {param!r} on model {model_name} (subnet {sname!r})."
                    )
                if ir.find_model_by_name(model_name) is not None:
                    pclass = ir.classify_sweep_param(model_name, param)
                else:
                    custom_info = _lookup_model_info(model, allow_custom=True)
                    pclass = (
                        ir.SweepParamClass.LanePatchable
                        if param in custom_info.parm_names
                        else ir.SweepParamClass.Structural
                    )
                if pclass == ir.SweepParamClass.Structural:
                    raise ValueError(
                        f"Cannot sweep structural parameter {model_name}.{param!r} "
                        f"on subnet {sname!r}; structural parameters require "
                        "recompiling the network."
                    )
                if pclass == ir.SweepParamClass.DerivedRecompute:
                    if node_idx != -1:
                        raise ValueError(
                            f"Per-node sweep override is not supported for "
                            f"DerivedRecompute parameter {model_name}.{param!r}."
                        )
                    subnet_derived_overrides.setdefault(si, []).append((param, vals_f32))
                else:
                    subnet_lane_overrides.setdefault(si, []).append(
                        (param, vals_f32, node_idx)
                    )
                continue

        raise ValueError(
            f"Cannot resolve sweep parameter {key!r}. Expected '<subnet>.<param>', "
            f"'<proj>.<cfun_attr>', '<proj>.scale', or '<subnet>.stim.<idx>.scale'. "
            f"Subnets: {list(subnet_index.keys())}; "
            f"Projections: {[e['canonical'] for e in proj_registry]}."
        )

    # Emit subnet overrides (LanePatchable + DerivedRecompute).
    affected_subnets = sorted(
        set(subnet_lane_overrides.keys()) | set(subnet_derived_overrides.keys())
    )
    for si in affected_subnets:
        sn = subnets_in[si]
        model = sn.model
        model_name = type(model).__name__
        model_info = _lookup_model_info(model, allow_custom=True)
        parm_names = [str(p) for p in model_info.parm_names]
        parm_to_idx = {p: idx for idx, p in enumerate(parm_names)}
        emitted_param_keys = set()

        lane_list = subnet_lane_overrides.get(si, [])
        derived_list = subnet_derived_overrides.get(si, [])
        whole_lanes = [entry for entry in lane_list if entry[2] == -1]
        node_lanes = [entry for entry in lane_list if entry[2] != -1]

        # Emit whole-subnet overrides BEFORE per-node overrides and derived recomputes
        # so node-specific slots are never overwritten by whole-subnet broadcasts.
        for param, vals_f32, node_idx in whole_lanes:
            if param not in parm_to_idx:
                raise ValueError(
                    f"Parameter {param!r} is not in compiled parameter table "
                    f"for {model_name} (available: {parm_names})."
                )
            pidx = parm_to_idx[param]
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.SubnetParam,
                    index=si,
                    param_idx=pidx,
                    node_idx=node_idx,
                    stim_idx=0,
                    values=vals_f32,
                )
            )
            emitted_param_keys.add((pidx, node_idx))

        if derived_list:
            # Also patch any DerivedRecompute parameter that appears directly in
            # parm_names (e.g., r and s in ReducedSetHindmarshRose, mu/sigma/a in
            # ReducedSetFitzHughNagumo).
            for param, vals_f32 in derived_list:
                if param in parm_to_idx:
                    pidx = parm_to_idx[param]
                    if (pidx, -1) not in emitted_param_keys:
                        overrides.append(
                            ir.SweepOverrideSpec(
                                target=ir.OverrideTarget.SubnetParam,
                                index=si,
                                param_idx=pidx,
                                node_idx=-1,
                                stim_idx=0,
                                values=vals_f32,
                            )
                        )
                        emitted_param_keys.add((pidx, -1))

            derived_size = _expected_derived_size(
                model_info, int(getattr(model, "number_of_modes", 1))
            )
            derived_rows = (
                np.empty((n_sweep, derived_size), dtype=np.float32)
                if derived_size > 0
                else None
            )

            # Collapse any uniform spatialized DerivedRecompute parameters onto 1D
            # scalars before running m_clone.configure(), or reject non-uniform ones.
            swept_derived_names = {p for p, _ in derived_list} | {
                p for p, _, _ in whole_lanes
            }
            derived_collapse_attrs: List[str] = []
            if ir.find_model_by_name(model_name) is not None:
                for p in parm_names:
                    if ":" in p or p in swept_derived_names:
                        continue
                    if (
                        ir.classify_sweep_param(model_name, p)
                        == ir.SweepParamClass.DerivedRecompute
                    ):
                        raw_d = getattr(model, p, None)
                        if isinstance(raw_d, np.ndarray) and raw_d.size > 1:
                            d_f64 = raw_d.astype(np.float64, copy=False)
                            if not np.allclose(
                                d_f64, float(d_f64.ravel()[0]), rtol=1e-6, atol=1e-8
                            ):
                                raise ValueError(
                                    f"DerivedRecompute sweep on {model_name} requires uniform "
                                    f"parameter {p!r} across nodes."
                                )
                            derived_collapse_attrs.append(p)

            # Determine scalar derived parameter slots to extract per row
            # (EpileptorCodim3 E0..F2, EpileptorCodim3SlowMod G0..M2, or any
            # scalar parameter slot that changes after configure()).
            explicit_slots = [
                p for p in _MODEL_DERIVED_PARAM_SLOTS.get(model_name, ())
                if p in parm_to_idx and (parm_to_idx[p], -1) not in emitted_param_keys
            ]
            # Track candidate scalar slots so any derived slot is captured cleanly.
            candidate_slots = list(explicit_slots)
            if not candidate_slots and derived_size == 0:
                for p in parm_names:
                    if ":" in p or (parm_to_idx[p], -1) in emitted_param_keys:
                        continue
                    raw_attr = getattr(model, p, None)
                    if raw_attr is not None and np.asarray(raw_attr).size == 1:
                        candidate_slots.append(p)

            slot_values = {
                p: np.empty(n_sweep, dtype=np.float32) for p in candidate_slots
            }
            base_slot_vals = {}
            if not explicit_slots and candidate_slots:
                for p in candidate_slots:
                    base_slot_vals[p] = float(np.asarray(getattr(model, p)).ravel()[0])

            for row_i in range(n_sweep):
                m_clone = _clone_model(model)
                for dc_attr in derived_collapse_attrs:
                    cur_d = getattr(m_clone, dc_attr)
                    setattr(
                        m_clone,
                        dc_attr,
                        np.array([cur_d.ravel()[0]], dtype=cur_d.dtype),
                    )
                for param, vals_f32, node_idx in whole_lanes:
                    _set_model_param_scalar(m_clone, param, float(vals_f32[row_i]))
                for param, vals_f32 in derived_list:
                    _set_model_param_scalar(m_clone, param, float(vals_f32[row_i]))
                m_clone.configure()

                if derived_rows is not None:
                    packed = np.ascontiguousarray(
                        dfungen.pack_derived_data(m_clone), dtype=np.float32
                    ).ravel()
                    if packed.size != derived_size:
                        raise ValueError(
                            f"Recomputed derived_data size ({packed.size}) != "
                            f"expected derived_size ({derived_size}) for {model_name}."
                        )
                    derived_rows[row_i, :] = packed

                for p in candidate_slots:
                    slot_values[p][row_i] = float(
                        np.asarray(getattr(m_clone, p)).ravel()[0]
                    )

            if derived_rows is not None:
                overrides.append(
                    ir.SweepOverrideSpec(
                        target=ir.OverrideTarget.DerivedData,
                        index=si,
                        param_idx=0,
                        node_idx=-1,
                        stim_idx=0,
                        values=np.ascontiguousarray(derived_rows, dtype=np.float32).ravel(),
                    )
                )

            for p in candidate_slots:
                vals_arr = slot_values[p]
                if not explicit_slots:
                    if np.all(vals_arr == np.float32(base_slot_vals[p])):
                        continue
                pidx = parm_to_idx[p]
                if (pidx, -1) not in emitted_param_keys:
                    overrides.append(
                        ir.SweepOverrideSpec(
                            target=ir.OverrideTarget.SubnetParam,
                            index=si,
                            param_idx=pidx,
                            node_idx=-1,
                            stim_idx=0,
                            values=np.ascontiguousarray(vals_arr, dtype=np.float32),
                        )
                    )
                    emitted_param_keys.add((pidx, -1))

        for param, vals_f32, node_idx in node_lanes:
            if param not in parm_to_idx:
                raise ValueError(
                    f"Parameter {param!r} is not in compiled parameter table "
                    f"for {model_name} (available: {parm_names})."
                )
            pidx = parm_to_idx[param]
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.SubnetParam,
                    index=si,
                    param_idx=pidx,
                    node_idx=node_idx,
                    stim_idx=0,
                    values=vals_f32,
                )
            )
            emitted_param_keys.add((pidx, node_idx))

    return overrides


def _validate_u64_seed(val, name: str = "seed") -> int:
    """Validate a scalar uint64 seed without lossy bool/float coercion."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [0, 2**64 - 1], got {val!r}")
    iv = int(val)
    if iv < 0 or iv > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{name} must be in [0, 2**64 - 1], got {iv!r}")
    return iv


def _validate_u64_seed_seq(seeds, name: str = "row_seeds") -> List[int]:
    """Validate a 1D sequence/array of uint64 integer seeds element-wise."""
    if isinstance(seeds, np.ndarray):
        if seeds.ndim != 1:
            raise ValueError(f"{name} must be a 1D array, got shape {seeds.shape}.")
        if np.issubdtype(seeds.dtype, np.bool_) or not (
            np.issubdtype(seeds.dtype, np.integer) or seeds.dtype == object
        ):
            raise ValueError(
                f"{name} must contain integers in [0, 2**64 - 1], got dtype {seeds.dtype}."
            )
        raw_items = [seeds[i] for i in range(seeds.shape[0])]
    else:
        if isinstance(seeds, (str, bytes, bytearray)):
            raise ValueError(f"{name} must be a 1D sequence of uint64 integers.")
        try:
            raw_items = list(seeds)
        except TypeError as exc:
            raise ValueError(
                f"{name} must be a 1D sequence of uint64 integers, got {type(seeds).__name__}."
            ) from exc
    return [_validate_u64_seed(v, f"{name} entry") for v in raw_items]


def run_ir_sweep(
    network_set,
    nstep: Optional[int] = None,
    param_grid: Optional[Mapping[str, Sequence[float]]] = None,
    *,
    monitors: Optional[Sequence] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    width: int = 8,
    n_threads: int = 0,
    n_workers: Optional[int] = None,
    retain_traces: bool = True,
    features: Optional[Sequence[str]] = None,
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]] = None,
    feature_monitor_idx: int = 0,
    feature_monitor_indices: Optional[Sequence[int]] = None,
    shared_noise: bool = False,
    seed: Optional[int] = None,
    row_seeds: Optional[Sequence[int]] = None,
    rng_mode: Optional[str] = None,
    worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
    profile: Optional[Union[str, ir.ScientificProfile]] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    n_sweep: Optional[int] = None,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    device: Optional[str] = None,
) -> ir.SweepResult:
    """Lower a mosaic ``NetworkSet`` / ``mosaic.Simulator`` or classic ``Simulator`` and run a SIMD IR sweep."""
    from collections.abc import Mapping as _MappingABC

    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    if isinstance(nstep, _MappingABC) and param_grid is None:
        param_grid = nstep
        nstep = None

    validated_seed = _validate_u64_seed(seed, "seed") if seed is not None else None
    validated_row_seeds = (
        _validate_u64_seed_seq(row_seeds, "row_seeds")
        if row_seeds is not None
        else None
    )

    eff_threads = int(n_threads)
    if n_workers is not None:
        nw_int = int(n_workers)
        if eff_threads != 0 and eff_threads != nw_int:
            raise ValueError(
                f"Conflicting n_threads={eff_threads} and n_workers={nw_int}; specify only one."
            )
        eff_threads = nw_int

    if param_grid:
        first_vals = np.asarray(next(iter(param_grid.values())))
        if first_vals.ndim != 1:
            raise ValueError(
                f"Sweep parameter arrays must be 1D, got shape {first_vals.shape}."
            )
        eff_n_sweep = int(first_vals.shape[0])
        if n_sweep is not None and int(n_sweep) != eff_n_sweep:
            raise ValueError(
                f"Explicit n_sweep={n_sweep} does not match param_grid length {eff_n_sweep}."
            )
    elif n_sweep is not None:
        eff_n_sweep = int(n_sweep)
        if eff_n_sweep <= 0:
            raise ValueError(f"n_sweep must be >= 1, got {eff_n_sweep}")
    else:
        eff_n_sweep = 1

    orig_target = network_set
    is_classic = _is_classic_simulator(orig_target)
    if is_classic:
        sim = orig_target
        if subnet_monitors is not None:
            raise ValueError(
                "subnet_monitors is only supported for mosaic NetworkSet / mosaic.Simulator; "
                "pass monitors=[...] for a classic tvb.simulator.Simulator."
            )
        if getattr(sim, "history", None) is None or getattr(sim, "current_state", None) is None:
            sim.configure()
        prof_enum = (
            resolve_classic_profile(profile)[0]
            if profile is not None
            else ir.ScientificProfile.ClassicCompat
        )
        eff_rng_mode = str(rng_mode) if rng_mode is not None else "numpy"
        if monitors is not None:
            orig_mons = sim.monitors
            sim.monitors = ()
            try:
                sup_ok, sup_reasons = check_classic_cpp_support(
                    sim,
                    profile=prof_enum,
                    coupling_schedule=coupling_schedule,
                    rng_mode=eff_rng_mode,
                )
            finally:
                sim.monitors = orig_mons
        else:
            sup_ok, sup_reasons = check_classic_cpp_support(
                sim,
                profile=prof_enum,
                coupling_schedule=coupling_schedule,
                rng_mode=eff_rng_mode,
            )
        if not sup_ok:
            raise NotImplementedError(
                "Classic Simulator is not supported by run_ir_sweep: "
                + "; ".join(sup_reasons)
            )
        given_dur = [
            k
            for k, v in (
                ("nstep", nstep),
                ("n_steps", n_steps),
                ("simulation_length", simulation_length),
            )
            if v is not None
        ]
        if len(given_dur) > 1:
            raise ValueError(
                f"Specify at most one of nstep, n_steps, or simulation_length; got {given_dur}."
            )
        dt_cl = float(sim.integrator.dt)
        if nstep is not None or n_steps is not None:
            resolved_steps = _resolve_sweep_steps(
                dt_cl, nstep=nstep, n_steps=n_steps, min_steps=0
            )
            net_spec, mon_specs, nstep_int = lower_classic_simulator(
                sim,
                n_steps=resolved_steps,
                profile=prof_enum,
                coupling_schedule=coupling_schedule,
                rng_mode=eff_rng_mode,
            )
        else:
            if simulation_length is not None:
                _resolve_sweep_steps(dt_cl, simulation_length=simulation_length, min_steps=0)
            net_spec, mon_specs, nstep_int = lower_classic_simulator(
                sim,
                simulation_length=simulation_length,
                profile=prof_enum,
                coupling_schedule=coupling_schedule,
                rng_mode=eff_rng_mode,
            )
        if monitors is not None:
            n_nodes_cl = int(net_spec.subnets[0].n_nodes)
            mon_specs = [
                _lower_monitor(
                    m,
                    profile=prof_enum,
                    scope=ir.MonitorScope.Global,
                    subnet_idx=0,
                    mode_reduction=ir.ModeReduction.Preserve,
                    sim=sim,
                    dt_fallback=dt_cl,
                    rng_mode=eff_rng_mode,
                    total_global_nodes=n_nodes_cl,
                )
                for m in monitors
            ]
        if initial_states is None:
            cv_swept = any(
                str(k) in ("cv", "conduction_speed") or str(k).endswith(".cv")
                for k in (param_grid or ())
            ) and any(
                len(pr.lengths) > 0 and bool(np.any(np.asarray(pr.lengths) != 0))
                for pr in net_spec.projections
            )
            has_delays = any(
                np.any(np.asarray(pr.idelays) > 0) for pr in net_spec.projections
            ) or cv_swept
            sim_hist = getattr(sim, "history", None)
            if cv_swept and int(getattr(sim, "current_step", 0)) > 0:
                if (
                    sim_hist is None
                    or getattr(sim_hist, "buffer", None) is None
                    or np.asarray(sim_hist.buffer).shape[0] <= 1
                ):
                    raise ValueError(
                        "Classic Simulator has already advanced (current_step > 0) with a "
                        "scalar/1-step history buffer while sweeping conduction velocity; "
                        "pass initial_states=[x0] explicitly or reset/configure the simulator."
                    )
            if (
                has_delays
                and sim_hist is not None
                and getattr(sim_hist, "buffer", None) is not None
                and int(getattr(sim_hist, "n_time", 0)) > 0
            ):
                buf = np.asarray(sim_hist.buffer, dtype=np.float64)
                sim_cvars = [int(c) for c in np.atleast_1d(sim_hist.cvars)]
                idx0 = int(getattr(sim, "current_step", 0)) % buf.shape[0]
                ref_slice = buf[idx0 : idx0 + 1]
                non_constant_buf = buf.shape[0] > 1 and not np.allclose(
                    buf, ref_slice, rtol=1e-5, atol=1e-6
                )
                mismatch_state = False
                if bool(sim_cvars):
                    cur_cvar = np.asarray(sim.current_state, dtype=np.float64)[sim_cvars]
                    surf = getattr(sim, "surface", None)
                    if surf is not None and cur_cvar.shape[1] != buf.shape[2]:
                        rm = np.asarray(surf.region_mapping, dtype=np.intp)
                        n_reg = int(buf.shape[2])
                        pooled = np.zeros(
                            (cur_cvar.shape[0], n_reg, cur_cvar.shape[2]),
                            dtype=np.float64,
                        )
                        for cv_i in range(cur_cvar.shape[0]):
                            for mode_i in range(cur_cvar.shape[2]):
                                np.add.at(
                                    pooled[cv_i, :, mode_i],
                                    rm,
                                    cur_cvar[cv_i, :, mode_i],
                                )
                        counts = np.bincount(rm, minlength=n_reg).astype(np.float64)
                        counts[counts == 0] = 1.0
                        cur_cvar = pooled / counts[None, :, None]
                    mismatch_state = not np.allclose(
                        cur_cvar,
                        buf[idx0],
                        rtol=1e-4,
                        atol=1e-4,
                    )
                if non_constant_buf or mismatch_state:
                    raise ValueError(
                        "Classic Simulator has a non-constant delayed sim.history.buffer "
                        "(e.g. from default random initial_conditions=None or mid-run state), "
                        "whereas SIMD run_ir_sweep broadcasts a constant t<=0 initial state. "
                        "Pass initial_states=[x0] explicitly to opt into constant pre-t0 "
                        "history, or configure sim.initial_conditions with a constant array "
                        "matching sim.current_state."
                    )
            initial_states = [np.ascontiguousarray(sim.current_state, dtype=np.float32)]
        override_target = sim
    else:
        mosaic_rng_default: Optional[str] = None
        if _is_mosaic_simulator(orig_target):
            msim = orig_target
            if not getattr(msim, "_configured", False):
                msim.configure()
            if monitors is None and subnet_monitors is None:
                if msim.monitors:
                    monitors = list(msim.monitors)
                if any(getattr(sn, "monitors", None) for sn in msim.nets.subnets):
                    subnet_monitors = {
                        sn.name: [rec.monitor for rec in sn.monitors]
                        for sn in msim.nets.subnets
                        if sn.monitors
                    }
            if (
                nstep is None
                and n_steps is None
                and simulation_length is None
                and float(getattr(msim, "simulation_length", 0.0) or 0.0) > 0.0
            ):
                simulation_length = float(msim.simulation_length)
            mosaic_rng_default = getattr(msim, "rng_mode", None)
            network_set = msim.nets

        prof_enum = (
            _resolve_mosaic_profile(profile)
            if profile is not None
            else ir.ScientificProfile.UnifiedV2
        )
        eff_rng_mode = (
            str(rng_mode)
            if rng_mode is not None
            else str(mosaic_rng_default or "philox")
        )
        nstep_int = _resolve_sweep_steps(
            lambda: _validate_multi_dt(network_set),
            nstep=nstep,
            n_steps=n_steps,
            simulation_length=simulation_length,
            default_nstep=None,
            min_steps=0,
        )
        net_spec, mon_specs = lower_mosaic_network(
            network_set,
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            profile=prof_enum,
            coupling_schedule=coupling_schedule,
            nstep=nstep_int,
            rng_mode=eff_rng_mode,
        )
        override_target = network_set

    # Explicit seed / row_seeds override takes precedence over captured live
    # Python MT state & OU _eta (both subnet noise and Projection obsnoise).
    if seed is not None or row_seeds is not None:
        subnets_s = list(net_spec.subnets)
        for sn_s in subnets_s:
            sn_s.noise.has_mt_state = False
            sn_s.noise.init_eta = np.empty(0, dtype=np.float64)
        net_spec.subnets = subnets_s
        for ms in mon_specs:
            if ms.obsnoise.kind != _noise_kind_disabled():
                ms.obsnoise.has_mt_state = False
                ms.obsnoise.init_eta = np.empty(0, dtype=np.float64)
    # Ensure swept conduction velocities pre-size projection cv_min / H_cap BEFORE compile_network.
    if param_grid:
        projs_cv = list(net_spec.projections)
        if projs_cv:
            name_to_pi: Dict[str, int] = {
                str(pr.name): pi for pi, pr in enumerate(projs_cv)
            }
            if not is_classic:
                from tvb.simulator.backend.mosaic_common import (
                    _build_projection_registry,
                    _lookup_projection_entry,
                )

                cv_registry = _build_projection_registry(override_target)
                cv_subnet_names = {str(sn.name) for sn in override_target.subnets}
            else:
                cv_registry = []
                cv_subnet_names = {"classic"}
            def _resolve_cv_pi(raw_k_str: str) -> Optional[int]:
                if "." not in raw_k_str:
                    return None
                head, attr = raw_k_str.rsplit(".", 1)
                if attr != "cv":
                    return None
                if head in name_to_pi:
                    return name_to_pi[head]
                if head == "coupling" and head not in cv_subnet_names and len(projs_cv) == 1:
                    return 0
                if is_classic and head == "connectivity":
                    return 0
                if not is_classic:
                    entry_cv = _lookup_projection_entry(cv_registry, head)
                    if entry_cv is not None:
                        return int(entry_cv["index"])
                return None

            explicit_cv_pis_pre = {
                pi for pi in (_resolve_cv_pi(str(rk)) for rk in param_grid)
                if pi is not None
            }
            cv_changed = False
            for raw_k, raw_vals in param_grid.items():
                key = str(raw_k)
                target_pis: List[int] = []
                if "." not in key and key in ("cv", "conduction_speed"):
                    target_pis = [
                        pi for pi, pr in enumerate(projs_cv)
                        if (
                            len(pr.lengths) == len(pr.weights)
                            and len(pr.lengths) > 0
                            and bool(np.any(np.asarray(pr.lengths) != 0))
                            and pi not in explicit_cv_pis_pre
                        )
                    ]
                else:
                    single_pi = _resolve_cv_pi(key)
                    if single_pi is not None:
                        target_pis = [single_pi]
                if target_pis:
                    arr_cv = np.asarray(raw_vals, dtype=np.float64).ravel()
                    pos_cv = arr_cv[np.isfinite(arr_cv) & (arr_cv > 0.0)]
                    if pos_cv.size > 0:
                        min_pos = float(np.min(pos_cv))
                        for target_pi in target_pis:
                            pr_t = projs_cv[target_pi]
                            cur_min = float(getattr(pr_t, "cv_min", 0.0) or 0.0)
                            if cur_min <= 0.0 or min_pos < cur_min:
                                pr_t.cv_min = min_pos
                                projs_cv[target_pi] = pr_t
                                cv_changed = True
            if cv_changed:
                net_spec.projections = projs_cv

    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    overrides = lower_sweep_overrides(
        override_target,
        net_spec,
        compiled_net,
        param_grid,
        monitors=monitors,
        mon_specs=mon_specs,
        subnet_monitors=subnet_monitors,
    )

    cfg = ir.SweepConfig()
    cfg.n_sweep = int(eff_n_sweep)
    cfg.width = int(width)
    cfg.n_threads = eff_threads
    cfg.n_steps = nstep_int
    cfg.retain_traces = bool(retain_traces)
    cfg.shared_noise = bool(shared_noise)
    cfg.seed = 42 if validated_seed is None else validated_seed
    if hasattr(cfg, "has_seed"):
        cfg.has_seed = validated_seed is not None
    if validated_row_seeds is not None:
        cfg.row_seeds = validated_row_seeds
    cfg.feature_names = [str(f) for f in features] if features is not None else []
    cfg.feature_params = _lower_feature_params(feature_params)
    if feature_monitor_indices is not None:
        fmi_list = [int(i) for i in feature_monitor_indices]
        cfg.feature_monitor_indices = fmi_list
        cfg.feature_monitor_idx = fmi_list[0] if fmi_list else int(feature_monitor_idx)
    else:
        cfg.feature_monitor_idx = int(feature_monitor_idx)
    cfg.overrides = overrides
    cfg.worker_scratch_budget_bytes = int(worker_scratch_budget_bytes)
    if device is not None:
        cfg.device = str(device)

    if initial_states is not None:
        init_list: List[np.ndarray] = []
        for si, sn_spec in enumerate(net_spec.subnets):
            n_svar = int(compiled_net.subnets[si].n_svar)
            shape = (n_svar, int(sn_spec.n_nodes), int(sn_spec.n_modes))
            if si < len(initial_states) and initial_states[si] is not None:
                arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
                if arr.ndim == 4 and arr.shape == (eff_n_sweep,) + shape:
                    x0 = arr
                else:
                    x0 = arr.reshape(shape)
            else:
                x0 = np.zeros(shape, dtype=np.float32)
            init_list.append(x0)
        cfg.initial_states = init_list

    runner = ir.SweepRunner(compiled_net, mon_plan, cfg)
    return runner.run()


def _clone_feature_params_with_fs(
    eff_fp: ir.FeatureParams,
    fs: float,
) -> ir.FeatureParams:
    """Clone an ``ir.FeatureParams`` preserving all fields while overriding ``fs``."""
    cloned = ir.FeatureParams.from_options(eff_fp)
    cloned.fs = float(fs)
    return cloned


def _recompute_banded_welch_from_trace(
    trace_5d: np.ndarray,
    welch_names: Sequence[str],
    fs: float,
    fp: ir.FeatureParams,
    *,
    times_ms: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Recompute spectral/coherence features from a retained 5D trace with per-subnet *fs*."""
    from tvb.simulator.backend.cpp import features as _feat_mod

    arr = np.asarray(trace_5d, dtype=np.float64)
    n_sweep = arr.shape[0]
    kw: Dict[str, object] = {
        "fs": float(fs),
        "order": int(fp.order),
        "bins": int(fp.bins),
        "burn_in_ms": float(fp.burn_in_ms),
        "windows_ms": list(fp.windows_ms),
        "fc_shrinkage": float(fp.fc_shrinkage),
        "welch_nperseg": int(fp.welch_nperseg),
        "welch_noverlap": int(fp.welch_noverlap),
        "welch_log": bool(fp.welch_log),
        "soft_peak_temp": float(fp.soft_peak_temp),
        "spatial_reduction": fp.spatial_reduction,
        "roi_indices": list(fp.roi_indices),
        "stft_win_samples": int(fp.stft_win_samples),
        "stft_hop_samples": int(fp.stft_hop_samples),
        "stft_f_max_hz": float(fp.stft_f_max_hz),
    }
    if times_ms is not None:
        kw["times_ms"] = np.asarray(times_ms, dtype=np.float64)
    if fp.has_band:
        kw["lo"] = float(fp.lo)
        kw["hi"] = float(fp.hi)

    has_windows = bool(fp.windows_ms)
    per_sweep: Dict[str, List[np.ndarray]] = {str(fn): [] for fn in welch_names}
    for si in range(n_sweep):
        # arr[si] is 4D (n_emit, n_voi, n_space, n_modes): matches _unpack_time_first_layout(had_4d=True).
        res_pairs = _feat_mod.compute_features(arr[si], list(welch_names), **kw)
        for fn, val in res_pairs:
            v_arr = np.asarray(val, dtype=np.float64)
            if fn == "psd_raw" and not has_windows:
                # Row 0 along axis 0 is freqs when unwindowed -> strip to (n_voi, n_sp_out, n_modes, n_freq).
                if v_arr.ndim >= 2 and v_arr.shape[0] == arr.shape[2] + 1:
                    v_arr = v_arr[1:]
            per_sweep[str(fn)].append(v_arr)
    return {
        fn: np.stack(chunks, axis=0)
        for fn, chunks in per_sweep.items()
        if chunks
    }


def _rescale_spectrum_stats_and_moments(
    fdict: Dict[str, np.ndarray], ratio: float, has_windows: bool
) -> None:
    """Rescale unbanded spectrum_stats / spectrum_moments along the component axis."""
    if "spectrum_stats" in fdict:
        ss = fdict["spectrum_stats"].copy()
        ax = 2 if (has_windows and ss.ndim >= 6) else 1
        view = np.moveaxis(ss, ax, 0)
        view[0] *= ratio
        view[1] *= ratio
        view[2] /= ratio
        fdict["spectrum_stats"] = ss
    if "spectrum_moments" in fdict:
        sm = fdict["spectrum_moments"].copy()
        ax = 2 if (has_windows and sm.ndim >= 6) else 1
        view = np.moveaxis(sm, ax, 0)
        view[0] /= ratio
        for k_ord in range(1, view.shape[0]):
            view[k_ord] *= ratio ** k_ord
        fdict["spectrum_moments"] = sm


def run_ir_sweep_result(
    network_set,
    nstep: Optional[int] = None,
    param_grid: Optional[Mapping[str, Sequence[float]]] = None,
    *,
    monitors: Optional[Sequence] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    monitor: Optional[str] = None,
    monitor_period: Optional[Union[int, float]] = None,
    bold_period: Optional[float] = None,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    width: int = 8,
    n_threads: int = 0,
    n_workers: Optional[int] = None,
    retain_traces: bool = True,
    features: Optional[Sequence[str]] = None,
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]] = None,
    feature_monitor_idx: int = 0,
    feature_monitor_indices: Optional[Sequence[int]] = None,
    shared_noise: bool = False,
    seed: Optional[int] = None,
    row_seeds: Optional[Sequence[int]] = None,
    rng_mode: Optional[str] = None,
    worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
    profile: Optional[Union[str, ir.ScientificProfile]] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    node_indices: Optional[Mapping[str, Sequence[int]]] = None,
    merge: Optional[bool] = None,
    progress=None,
    want_ctavg: bool = False,
    master_grid_zoh: bool = False,
    master_clock_local: bool = False,
    n_sweep: Optional[int] = None,
    flush_partial_tail: bool = False,
    prefer_raw_feature_monitor: bool = False,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    device: Optional[str] = None,
):
    """Run ``run_ir_sweep`` and package outputs into a unified ``mosaic_common.SweepResult``.

    Enforces Multi-dt Rule 12: merging per-subnet traces into ``merged_tavg``
    requires equal ``dt`` and equal VOI/mode shapes across subnetworks. When
    subnetworks have unequal ``dt``, ``merged_tavg`` stays ``None`` if
    ``merge`` is ``None``/``False``, and raises :class:`ValueError` if
    ``merge=True`` is explicitly requested.
    """
    import time as _time_mod
    from collections.abc import Mapping as _MappingABC
    from tvb.simulator import monitors as tvb_mon
    from tvb.simulator.backend.mosaic_common import SweepResult as UnifiedSweepResult

    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    if isinstance(nstep, _MappingABC) and param_grid is None:
        param_grid = nstep
        nstep = None

    if _is_classic_simulator(network_set):
        raise TypeError(
            "run_ir_sweep_result() returns a mosaic SweepResult for NetworkSet / mosaic.Simulator. "
            "For a classic tvb.simulator.Simulator, use run_ir_sweep(sim, ...) or FitProblem(sim, ...)."
        )
    mosaic_rng_default: Optional[str] = None
    if _is_mosaic_simulator(network_set):
        msim = network_set
        if not getattr(msim, "_configured", False):
            msim.configure()
        if monitors is None and subnet_monitors is None and monitor is None:
            if msim.monitors:
                monitors = list(msim.monitors)
            if any(getattr(sn, "monitors", None) for sn in msim.nets.subnets):
                subnet_monitors = {
                    sn.name: [rec.monitor for rec in sn.monitors]
                    for sn in msim.nets.subnets
                    if sn.monitors
                }
        if (
            nstep is None
            and n_steps is None
            and simulation_length is None
            and float(getattr(msim, "simulation_length", 0.0) or 0.0) > 0.0
        ):
            simulation_length = float(msim.simulation_length)
        mosaic_rng_default = getattr(msim, "rng_mode", None)
        network_set = msim.nets

    eff_rng_mode = (
        str(rng_mode)
        if rng_mode is not None
        else str(mosaic_rng_default or "philox")
    )
    prof_enum = _resolve_mosaic_profile(profile)
    subnets_in = list(network_set.subnets)
    if not subnets_in:
        raise ValueError("NetworkSet must contain at least one subnetwork.")
    subnet_index = {sn.name: i for i, sn in enumerate(subnets_in)}
    dt0 = _validate_multi_dt(network_set)
    nstep = _resolve_sweep_steps(
        dt0,
        nstep=nstep,
        n_steps=n_steps,
        simulation_length=simulation_length,
        default_nstep=None,
        min_steps=0,
    )

    eff_threads = int(n_threads)
    if n_workers is not None:
        nw_int = int(n_workers)
        if eff_threads != 0 and eff_threads != nw_int:
            raise ValueError(
                f"Conflicting n_threads={eff_threads} and n_workers={nw_int}; specify only one."
            )
        eff_threads = nw_int

    eff_monitors = monitors
    eff_subnet_monitors = (
        {str(k): list(v or ()) for k, v in subnet_monitors.items()}
        if subnet_monitors is not None
        else None
    )
    eff_retain_traces = bool(retain_traces)
    auto_per_subnet_monitors = False

    if monitor is not None and eff_monitors is None and eff_subnet_monitors is None:
        mon_mode = str(monitor).lower()
        if mon_mode == "raw":
            auto_per_subnet_monitors = True
        elif mon_mode == "tavg":
            mp = 1 if monitor_period is None else int(monitor_period)
            if mp <= 1:
                auto_per_subnet_monitors = True
            else:
                eff_subnet_monitors = {
                    sn.name: [
                        tvb_mon.TemporalAverage(
                            period=float(mp) * (dt0 if master_clock_local else float(sn.scheme.dt))
                        )
                    ]
                    for sn in subnets_in
                }
                auto_per_subnet_monitors = True
        elif mon_mode == "subsample":
            mp = max(1, 1 if monitor_period is None else int(monitor_period))
            eff_subnet_monitors = {
                sn.name: [
                    tvb_mon.SubSample(
                        period=float(mp) * (dt0 if master_clock_local else float(sn.scheme.dt))
                    )
                ]
                for sn in subnets_in
            }
            auto_per_subnet_monitors = True
        elif mon_mode == "bold":
            bp = float(bold_period) if bold_period is not None else 2000.0
            eff_subnet_monitors = {
                sn.name: [tvb_mon.Bold(period=bp)] for sn in subnets_in
            }
            auto_per_subnet_monitors = True
        elif mon_mode in ("features", "none"):
            eff_retain_traces = False
            auto_per_subnet_monitors = True
        else:
            raise ValueError(
                f"Unsupported monitor={monitor!r}; expected one of "
                "'tavg', 'raw', 'subsample', 'bold', 'features', or 'none'."
            )

    same_dt = len({float(sn.scheme.dt) for sn in subnets_in}) <= 1
    if merge is True and len(subnets_in) > 1 and not same_dt:
        raise ValueError(
            "Cannot merge subnetworks with unequal dt into a single SweepResult "
            "trace (multi-dt Rule 12)."
        )

    # Optional afferent coupling monitors (matching v1 SweepResult.ctavg).
    auto_ctavg_mon_ids: set = set()
    if want_ctavg and eff_retain_traces:
        if eff_monitors is None and eff_subnet_monitors is None:
            eff_subnet_monitors = {sn.name: [tvb_mon.Raw()] for sn in subnets_in}
        elif eff_subnet_monitors is None:
            eff_subnet_monitors = {}
        else:
            eff_subnet_monitors = {
                k: list(v) if v is not None else []
                for k, v in eff_subnet_monitors.items()
            }

        # On multi-dt networks, v1 accumulates afferent coupling on every master
        # tick dt0 (even on slow-subnet off-ticks, e.g. for master-grid stimuli).
        # Use a single Global afferent monitor (cadence_K == 1) whenever global
        # gather layout is valid, then slice back per subnet.
        can_global_ctavg = False
        if not same_dt and len(subnets_in) > 1:
            same_cvar_cnt = (
                len({len(np.atleast_1d(sn.model.cvar)) for sn in subnets_in}) == 1
            )
            if same_cvar_cnt:
                n_idx_raw = [getattr(sn, "node_indices", None) for sn in subnets_in]
                if all(idx is None for idx in n_idx_raw):
                    can_global_ctavg = True
                elif all(idx is not None for idx in n_idx_raw):
                    total_n = sum(int(sn.nnodes) for sn in subnets_in)
                    flat_idx = np.concatenate(
                        [np.asarray(idx, dtype=np.int64).ravel() for idx in n_idx_raw]
                    )
                    if (
                        flat_idx.size == total_n
                        and np.array_equal(np.sort(flat_idx), np.arange(total_n))
                    ):
                        can_global_ctavg = True

        if can_global_ctavg:
            fast_ta_period = None
            for sn in subnets_in:
                if abs(float(sn.scheme.dt) - dt0) <= 1e-12 * max(1.0, dt0):
                    for existing_m in eff_subnet_monitors.get(sn.name, ()):
                        if isinstance(existing_m, tvb_mon.TemporalAverage) and not isinstance(
                            existing_m, tvb_mon.AfferentCouplingTemporalAverage
                        ):
                            fast_ta_period = float(existing_m.period)
                            break
                    break
            if fast_ta_period is not None and fast_ta_period > dt0 * (1.0 + 1e-6):
                c_mon = tvb_mon.AfferentCouplingTemporalAverage(period=fast_ta_period)
            else:
                c_mon = tvb_mon.AfferentCoupling()
            auto_ctavg_mon_ids.add(id(c_mon))
            eff_monitors = list(eff_monitors or ()) + [c_mon]
        else:
            # R5-B3: When global afferent gather is unavailable on a multi-dt
            # network (e.g. heterogeneous cvar counts), observe local afferent
            # coupling natively on the master clock dt0 (use_master_clock=True)
            # so off-tick stimuli and master-grid coupling are never dropped.
            master_ta_period = None
            if not same_dt and (master_grid_zoh or master_clock_local):
                for sn_f in subnets_in:
                    if abs(float(sn_f.scheme.dt) - dt0) <= 1e-12 * max(1.0, dt0):
                        for existing_m in eff_subnet_monitors.get(sn_f.name, ()):
                            if isinstance(existing_m, tvb_mon.TemporalAverage) and not isinstance(
                                existing_m, tvb_mon.AfferentCouplingTemporalAverage
                            ):
                                master_ta_period = float(existing_m.period)
                                break
                        break
            for sn in subnets_in:
                sn_list = eff_subnet_monitors.setdefault(sn.name, [])
                ta_period = master_ta_period
                if ta_period is None:
                    for existing_m in sn_list:
                        if isinstance(existing_m, tvb_mon.TemporalAverage) and not isinstance(
                            existing_m, tvb_mon.AfferentCouplingTemporalAverage
                        ):
                            ta_period = float(existing_m.period)
                            break
                use_mc_ac = (not same_dt) and (master_grid_zoh or master_clock_local)
                eff_dt_ac = dt0 if use_mc_ac else float(sn.scheme.dt)
                if ta_period is not None and ta_period > eff_dt_ac * (1.0 + 1e-6):
                    c_mon = tvb_mon.AfferentCouplingTemporalAverage(period=ta_period)
                else:
                    c_mon = tvb_mon.AfferentCoupling()
                if use_mc_ac and prof_enum != ir.ScientificProfile.MosaicLegacy:
                    c_mon = _lower_monitor(
                        c_mon,
                        profile=prof_enum,
                        scope=ir.MonitorScope.Local,
                        subnet_idx=subnet_index[sn.name],
                        mode_reduction=ir.ModeReduction.Preserve,
                        dt_fallback=dt0,
                        rng_mode=eff_rng_mode,
                        subnet_hint=sn,
                    )
                    c_mon.use_master_clock = True
                    if c_mon.kind == ir.MonitorKind.AfferentCouplingTemporalAverage and flush_partial_tail:
                        c_mon.flush_partial_tail = True
                auto_ctavg_mon_ids.add(id(c_mon))
                sn_list.append(c_mon)

    # Under MosaicLegacy, sweep monitors use legacy float32(dt) midpoint timestamps
    # and flush partial tail chunks on TemporalAverage / AfferentCouplingTemporalAverage
    # so (nstep + chunk_size - 1) // chunk_size chunks emit cleanly matching v1.
    if prof_enum == ir.ScientificProfile.MosaicLegacy:
        _legacy_sweep_mon_types = (
            tvb_mon.Raw,
            tvb_mon.SubSample,
            tvb_mon.TemporalAverage,
            tvb_mon.AfferentCoupling,
            tvb_mon.AfferentCouplingTemporalAverage,
        )
        _tail_flush_kinds = (
            ir.MonitorKind.TemporalAverage,
            ir.MonitorKind.AfferentCouplingTemporalAverage,
        )

        def _lower_mosaic_legacy_sweep_mon(mon_obj, *, scope, si_idx, dt_fb, sn_hint):
            if isinstance(mon_obj, ir.MonitorSpec) or not isinstance(
                mon_obj, _legacy_sweep_mon_types
            ):
                return mon_obj
            was_ac = id(mon_obj) in auto_ctavg_mon_ids
            use_mc = (
                scope == ir.MonitorScope.Local
                and (
                    master_clock_local
                    or (was_ac and not same_dt and master_grid_zoh)
                )
            )
            mon_mode_red = (
                ir.ModeReduction.Preserve
                if isinstance(
                    mon_obj,
                    (tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage),
                )
                else ir.ModeReduction.Sum
            )
            spec = _lower_monitor(
                mon_obj,
                profile=prof_enum,
                scope=scope,
                subnet_idx=si_idx,
                mode_reduction=mon_mode_red,
                dt_fallback=(dt0 if use_mc else dt_fb),
                rng_mode=eff_rng_mode,
                subnet_hint=sn_hint,
            )
            spec.mosaic_legacy_timestamps = True
            if use_mc:
                spec.use_master_clock = True
            if spec.kind in _tail_flush_kinds and (
                was_ac or auto_per_subnet_monitors or flush_partial_tail
            ):
                spec.flush_partial_tail = True
            if was_ac:
                auto_ctavg_mon_ids.add(id(spec))
            return spec

        if eff_monitors is not None:
            default_sn_hint = subnets_in[0] if len(subnets_in) == 1 else None
            eff_monitors = [
                _lower_mosaic_legacy_sweep_mon(
                    m,
                    scope=ir.MonitorScope.Global,
                    si_idx=0,
                    dt_fb=dt0,
                    sn_hint=default_sn_hint,
                )
                for m in eff_monitors
            ]
        if eff_subnet_monitors is not None:
            eff_subnet_monitors = {
                sname: [
                    _lower_mosaic_legacy_sweep_mon(
                        m,
                        scope=ir.MonitorScope.Local,
                        si_idx=subnet_index[sname],
                        dt_fb=float(subnets_in[subnet_index[sname]].scheme.dt),
                        sn_hint=subnets_in[subnet_index[sname]],
                    )
                    for m in (mlist or ())
                ]
                for sname, mlist in eff_subnet_monitors.items()
            }

    # Build tagged monitor inventory in exact lower_mosaic_network order BEFORE execution
    # so we can select feature_monitor_indices for ALL subnets and compute per-subnet dt_samp.
    # Each entry is (mon_obj, is_local, subnet_idx, is_auto_ctavg).
    tagged_mons: List[Tuple[object, bool, int, bool]] = []
    is_default_auto_raw = eff_monitors is None and eff_subnet_monitors is None
    if is_default_auto_raw:
        for si in range(len(subnets_in)):
            tagged_mons.append((None, True, si, False))
    else:
        for mon in (eff_monitors or ()):
            is_ac = id(mon) in auto_ctavg_mon_ids
            if isinstance(mon, ir.MonitorSpec):
                tagged_mons.append(
                    (mon, mon.scope == ir.MonitorScope.Local, int(mon.subnet_idx), is_ac)
                )
            else:
                tagged_mons.append((mon, False, 0, is_ac))
        if eff_subnet_monitors is not None:
            for sname, mon_list in eff_subnet_monitors.items():
                si = subnet_index[sname]
                for mon in (mon_list or ()):
                    is_ac = id(mon) in auto_ctavg_mon_ids
                    if isinstance(mon, ir.MonitorSpec):
                        tagged_mons.append(
                            (mon, mon.scope == ir.MonitorScope.Local, int(mon.subnet_idx), is_ac)
                        )
                    else:
                        tagged_mons.append((mon, True, si, is_ac))

    def _is_bw_mon(mon_obj) -> bool:
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind == ir.MonitorKind.BalloonWindkessel
        return isinstance(mon_obj, tvb_mon.BalloonWindkessel)

    def _is_bold_mon(mon_obj) -> bool:
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (ir.MonitorKind.Bold, ir.MonitorKind.BoldRegionROI)
        return isinstance(mon_obj, tvb_mon.Bold)

    def _is_raw_mon(mon_obj) -> bool:
        if mon_obj is None:
            return True
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.SubSample)
        return isinstance(mon_obj, (tvb_mon.Raw, tvb_mon.SubSample)) and not isinstance(
            mon_obj, tvb_mon.AfferentCoupling
        )

    def _is_zoh_mon(mon_obj) -> bool:
        if mon_obj is None:
            return True
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (
                ir.MonitorKind.Raw,
                ir.MonitorKind.TemporalAverage,
                ir.MonitorKind.SubSample,
                ir.MonitorKind.AfferentCoupling,
                ir.MonitorKind.AfferentCouplingTemporalAverage,
            )
        return isinstance(
            mon_obj,
            (
                tvb_mon.Raw,
                tvb_mon.TemporalAverage,
                tvb_mon.SubSample,
                tvb_mon.AfferentCoupling,
                tvb_mon.AfferentCouplingTemporalAverage,
            ),
        )

    def _is_point_raw_mon(mon_obj) -> bool:
        if mon_obj is None:
            return True
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.AfferentCoupling)
        return (
            isinstance(mon_obj, tvb_mon.Raw)
            and not isinstance(mon_obj, tvb_mon.AfferentCouplingTemporalAverage)
        )

    def _mon_dt_samp(mon_obj, is_local: bool, si: int) -> float:
        use_mc = isinstance(mon_obj, ir.MonitorSpec) and bool(
            getattr(mon_obj, "use_master_clock", False)
        )
        base_dt = dt0 if (not is_local or use_mc) else float(subnets_in[si].scheme.dt)
        if mon_obj is None:
            return base_dt
        if isinstance(mon_obj, ir.MonitorSpec):
            if mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.AfferentCoupling):
                return base_dt
            p_val = float(getattr(mon_obj, "period", 0.0) or 0.0)
            if p_val > 0.0 and base_dt > 0.0:
                istep = max(1, int(round(p_val / base_dt)))
                return float(istep) * base_dt
            return base_dt
        if isinstance(mon_obj, tvb_mon.Raw) and not isinstance(
            mon_obj, tvb_mon.AfferentCouplingTemporalAverage
        ):
            return base_dt
        p_val = float(getattr(mon_obj, "period", 0.0) or 0.0)
        if p_val > 0.0 and base_dt > 0.0:
            istep = max(1, int(round(p_val / base_dt)))
            return float(istep) * base_dt
        return base_dt

    # Select feature_monitor_indices covering ALL subnets when not explicitly specified.
    eff_feature_monitor_indices: Optional[List[int]] = None
    if feature_monitor_indices is not None:
        eff_feature_monitor_indices = [int(i) for i in feature_monitor_indices]
    elif features is not None and len(features) > 0 and int(feature_monitor_idx) == 0:
        if is_default_auto_raw:
            eff_feature_monitor_indices = list(range(len(subnets_in)))
        else:
            raw_by_sn: Dict[int, int] = {}
            primary_by_sn: Dict[int, int] = {}
            fallback_bold_by_sn: Dict[int, int] = {}
            for mi, (mon_obj, is_local, si, is_ac) in enumerate(tagged_mons):
                if not is_local or is_ac or _is_bw_mon(mon_obj):
                    continue
                if prefer_raw_feature_monitor and _is_raw_mon(mon_obj):
                    raw_by_sn.setdefault(si, mi)
                elif _is_bold_mon(mon_obj):
                    fallback_bold_by_sn.setdefault(si, mi)
                else:
                    primary_by_sn.setdefault(si, mi)
            per_sn_fmis: List[int] = []
            for si in range(len(subnets_in)):
                if prefer_raw_feature_monitor and si in raw_by_sn:
                    per_sn_fmis.append(raw_by_sn[si])
                elif si in primary_by_sn:
                    per_sn_fmis.append(primary_by_sn[si])
                elif si in fallback_bold_by_sn:
                    per_sn_fmis.append(fallback_bold_by_sn[si])
            if per_sn_fmis:
                eff_feature_monitor_indices = per_sn_fmis

    # Compute per-monitor dt_samp so Welch / auc_trapz use each subnet's own sn.dt.
    used_fmis_planned = (
        eff_feature_monitor_indices
        if eff_feature_monitor_indices is not None
        else ([int(feature_monitor_idx)] if (features is not None and len(features) > 0) else [])
    )
    mon_dt_samps: Dict[int, float] = {}
    for fmi in used_fmis_planned:
        if 0 <= fmi < len(tagged_mons):
            mon_obj, is_local_f, si_f, _ = tagged_mons[fmi]
            mon_dt_samps[fmi] = _mon_dt_samp(mon_obj, is_local_f, si_f)

    eff_fp = _lower_feature_params(feature_params)
    min_dt_samp = min(mon_dt_samps.values()) if mon_dt_samps else dt0
    explicit_fs_given = (
        isinstance(feature_params, ir.FeatureParams)
        or (isinstance(feature_params, Mapping) and "fs" in feature_params)
    )
    if not explicit_fs_given and min_dt_samp > 0.0:
        eff_fp.fs = 1.0 / float(min_dt_samp)

    t0 = _time_mod.perf_counter()
    ir_res = run_ir_sweep(
        network_set,
        nstep,
        param_grid,
        monitors=eff_monitors,
        subnet_monitors=eff_subnet_monitors,
        initial_states=initial_states,
        width=width,
        n_threads=eff_threads,
        retain_traces=eff_retain_traces,
        features=features,
        feature_params=eff_fp,
        feature_monitor_idx=feature_monitor_idx,
        feature_monitor_indices=eff_feature_monitor_indices,
        shared_noise=shared_noise,
        seed=seed,
        row_seeds=row_seeds,
        rng_mode=eff_rng_mode,
        worker_scratch_budget_bytes=worker_scratch_budget_bytes,
        profile=prof_enum,
        coupling_schedule=coupling_schedule,
        n_sweep=n_sweep,
        device=device,
    )
    elapsed = _time_mod.perf_counter() - t0

    if progress is not None and progress is not False:
        n_done = int(getattr(ir_res, "n_completed", ir_res.n_sweep))
        n_tot = int(ir_res.n_sweep)
        if callable(progress):
            try:
                progress(n_done, n_tot)
            except TypeError:
                progress(n_done)
        elif progress is True:
            try:
                import tqdm.auto

                with tqdm.auto.tqdm(
                    total=n_tot,
                    desc=f"cpp-ir(width={int(width)})",
                    unit="row",
                ) as pbar:
                    pbar.update(n_done)
            except Exception:
                pass

    if param_grid:
        param_keys = [str(k) for k in param_grid.keys()]
        cols = [np.asarray(v, dtype=np.float32).ravel() for v in param_grid.values()]
        sweep_values = (
            np.column_stack(cols).astype(np.float32)
            if len(cols) > 1
            else cols[0].reshape(-1, 1)
        )
    else:
        param_keys = None
        sweep_values = np.zeros((int(ir_res.n_sweep), 0), dtype=np.float32)

    tavg: Dict[str, np.ndarray] = {}
    ctavg: Dict[str, np.ndarray] = {}
    raw_out: Optional[Dict[str, np.ndarray]] = None
    raw_times: Optional[np.ndarray] = None
    raw_times_map: Dict[str, np.ndarray] = {}
    bold_out: Optional[Dict[str, np.ndarray]] = None
    bw_global: Optional[Tuple[np.ndarray, np.ndarray]] = None
    bw_local: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    times: Optional[np.ndarray] = None
    global_trace: Optional[np.ndarray] = None

    # Precompute per-subnet initial VOI observations if master_grid_zoh is requested.
    mode_red_eff = (
        ir.ModeReduction.Preserve
        if prof_enum == ir.ScientificProfile.ClassicCompat
        else ir.ModeReduction.Sum
    )
    n_sweep_eff = int(ir_res.n_sweep)
    sn_init_states_cache: Dict[int, np.ndarray] = {}

    def _get_sn_init_obs(si: int, mon_obj) -> np.ndarray:
        if si not in sn_init_states_cache:
            sn_obj = subnets_in[si]
            m_info = _lookup_model_info(sn_obj.model, allow_custom=True)
            shape = (
                int(m_info.n_svar),
                int(sn_obj.nnodes),
                int(getattr(sn_obj.model, "number_of_modes", 1)),
            )
            if (
                initial_states is not None
                and si < len(initial_states)
                and initial_states[si] is not None
            ):
                arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
                if arr.ndim == 4 and arr.shape == (n_sweep_eff,) + shape:
                    sn_init_states_cache[si] = arr
                else:
                    sn_init_states_cache[si] = arr.reshape(shape)
            else:
                sn_init_states_cache[si] = np.zeros(shape, dtype=np.float32)
        voi_specs = _extract_voi_specs(subnets_in[si].model)
        voi_idx = (
            list(mon_obj.voi_indices)
            if isinstance(mon_obj, ir.MonitorSpec)
            else (
                _monitor_voi_indices(mon_obj, is_raw_base=isinstance(mon_obj, tvb_mon.Raw))
                if mon_obj is not None
                else []
            )
        )
        return _compute_init_voi_obs(
            sn_init_states_cache[si], voi_specs, mode_red_eff, voi_idx
        )

    mon_outputs = list(ir_res.monitor_outputs)
    if is_default_auto_raw:
        raw_out = {}
        for si, sn in enumerate(subnets_in):
            t_arr, d_arr = mon_outputs[si]
            t_np = np.asarray(t_arr, dtype=np.float64)
            d_np = np.asarray(d_arr, dtype=np.float32)
            if master_grid_zoh and eff_retain_traces and int(nstep) > 0:
                K_j = max(1, int(round(float(sn.scheme.dt) / dt0)))
                if K_j > 1:
                    t_np, d_np = _zoh_expand_trace(
                        t_np,
                        d_np,
                        K=K_j,
                        nstep=int(nstep),
                        dt0=dt0,
                        profile=prof_enum,
                        time_axis=1,
                        init_obs=_get_sn_init_obs(si, None),
                        is_point_raw=True,
                    )
            if times is None:
                times = t_np
            if eff_retain_traces:
                tavg[sn.name] = d_np
                raw_out[sn.name] = d_np
                raw_times_map[sn.name] = t_np
    else:
        import math as _math_mod

        def _mon_local_istep(mon_obj, sn_dt_val: float) -> int:
            if _is_point_raw_mon(mon_obj):
                return 1
            p_val = float(getattr(mon_obj, "period", 0.0) or 0.0)
            if p_val > 0.0 and sn_dt_val > 0.0:
                return max(1, int(round(p_val / sn_dt_val)))
            return 1

        def _zoh_cat(mon_obj, is_ac_flag: bool) -> str:
            if is_ac_flag:
                return "ctavg"
            if _is_raw_mon(mon_obj):
                return "raw"
            return "tavg"

        min_emit_ticks_by_cat: Dict[str, int] = {}
        master_emit_ticks_by_cat: Dict[str, int] = {}
        has_tail_by_cat: Dict[str, bool] = {}
        for mon_c, is_local_c, si_c, is_ac_c in tagged_mons:
            if _is_bw_mon(mon_c) or _is_bold_mon(mon_c) or not _is_zoh_mon(mon_c):
                continue
            use_mc_c = isinstance(mon_c, ir.MonitorSpec) and bool(
                getattr(mon_c, "use_master_clock", False)
            )
            k_c = (
                1
                if (not is_local_c or use_mc_c)
                else max(1, int(round(float(subnets_in[si_c].scheme.dt) / dt0)))
            )
            dt_c = dt0 if (not is_local_c or use_mc_c) else float(subnets_in[si_c].scheme.dt)
            et_c = k_c * _mon_local_istep(mon_c, dt_c)
            cat_c = _zoh_cat(mon_c, is_ac_c)
            if cat_c not in min_emit_ticks_by_cat or et_c < min_emit_ticks_by_cat[cat_c]:
                min_emit_ticks_by_cat[cat_c] = et_c
            if k_c == 1:
                if cat_c not in master_emit_ticks_by_cat or et_c < master_emit_ticks_by_cat[cat_c]:
                    master_emit_ticks_by_cat[cat_c] = et_c
            if isinstance(mon_c, ir.MonitorSpec) and getattr(mon_c, "flush_partial_tail", False):
                has_tail_by_cat[cat_c] = True
        target_emit_ticks_by_cat = {**min_emit_ticks_by_cat, **master_emit_ticks_by_cat}
        times_is_master = False
        stream_times_by_cat: Dict[str, List[Tuple[str, np.ndarray]]] = {}

        for (mon, is_local, si, is_ac), (t_arr, d_arr) in zip(tagged_mons, mon_outputs):
            t_np = np.asarray(t_arr, dtype=np.float64)
            d_np = np.asarray(d_arr, dtype=np.float32)
            is_bw = _is_bw_mon(mon)
            is_bold = _is_bold_mon(mon)
            is_raw = _is_raw_mon(mon)
            use_mc_mon = isinstance(mon, ir.MonitorSpec) and bool(
                getattr(mon, "use_master_clock", False)
            )
            aligned_to_master = (
                (not is_local)
                or use_mc_mon
                or (max(1, int(round(float(subnets_in[si].scheme.dt) / dt0))) == 1)
            )

            if is_bw:
                if is_local:
                    bw_local[subnets_in[si].name] = (t_np, d_np)
                else:
                    bw_global = (t_np, d_np)
                continue

            if (
                master_grid_zoh
                and eff_retain_traces
                and is_local
                and not use_mc_mon
                and _is_zoh_mon(mon)
                and int(nstep) > 0
            ):
                K_j = max(1, int(round(float(subnets_in[si].scheme.dt) / dt0)))
                sn_dt_j = float(subnets_in[si].scheme.dt)
                istep_local = _mon_local_istep(mon, sn_dt_j)
                cat_j = _zoh_cat(mon, is_ac)
                target_ticks = target_emit_ticks_by_cat.get(cat_j, 1)
                if K_j > 1 and istep_local == 1:
                    is_pt = _is_point_raw_mon(mon)
                    is_unit_tavg = (
                        isinstance(mon, ir.MonitorSpec)
                        and mon.kind == ir.MonitorKind.TemporalAverage
                        and float(mon.period) <= sn_dt_j * (1.0 + 1e-6)
                    ) or (
                        isinstance(mon, tvb_mon.TemporalAverage)
                        and not isinstance(mon, tvb_mon.AfferentCouplingTemporalAverage)
                        and float(mon.period) <= sn_dt_j * (1.0 + 1e-6)
                    )
                    is_pt_eff = is_pt or is_unit_tavg
                    is_state_raw = is_pt_eff and not is_ac and not (
                        isinstance(mon, tvb_mon.AfferentCoupling)
                        or (
                            isinstance(mon, ir.MonitorSpec)
                            and mon.kind == ir.MonitorKind.AfferentCoupling
                        )
                    )
                    init_obs = _get_sn_init_obs(si, mon) if is_state_raw else None
                    # R4-B4: Always expand slow (K_j > 1, istep_local == 1) streams onto
                    # the exact nstep master grid first, then average target_ticks-wide
                    # windows (including partial tail when category flushes tails),
                    # even when target_ticks % K_j == 0.
                    t_m, d_m = _zoh_expand_trace(
                        t_np,
                        d_np,
                        K=K_j,
                        nstep=int(nstep),
                        dt0=dt0,
                        profile=prof_enum,
                        time_axis=1,
                        init_obs=init_obs,
                        is_point_raw=is_pt_eff,
                    )
                    if target_ticks == 1:
                        t_np, d_np = t_m, d_m
                    else:
                        has_tail = bool(
                            has_tail_by_cat.get(cat_j, False)
                            or (
                                isinstance(mon, ir.MonitorSpec)
                                and getattr(mon, "flush_partial_tail", False)
                            )
                        )
                        n_tot = int(d_m.shape[1])
                        n_full = n_tot // target_ticks
                        rem = n_tot % target_ticks
                        t_parts = []
                        d_parts = []
                        if n_full > 0:
                            full_end = n_full * target_ticks
                            t_full = (
                                t_m[:full_end]
                                .reshape(n_full, target_ticks)
                                .mean(axis=1)
                                .astype(np.float64)
                            )
                            d_full = (
                                d_m[:, :full_end, ...]
                                .reshape(
                                    d_m.shape[0],
                                    n_full,
                                    target_ticks,
                                    *d_m.shape[2:],
                                )
                                .mean(axis=2)
                                .astype(np.float32)
                            )
                            t_parts.append(t_full)
                            d_parts.append(d_full)
                        if has_tail and rem > 0:
                            tail_start = n_full * target_ticks
                            t_parts.append(
                                np.array([float(t_m[tail_start:].mean())], dtype=np.float64)
                            )
                            d_parts.append(
                                d_m[:, tail_start:, ...]
                                .mean(axis=1, keepdims=True)
                                .astype(np.float32)
                            )
                        if t_parts:
                            t_np = np.concatenate(t_parts, axis=0)
                            d_np = np.ascontiguousarray(
                                np.concatenate(d_parts, axis=1), dtype=np.float32
                            )
                        else:
                            t_np = np.array([], dtype=np.float64)
                            d_np = np.empty(
                                (d_m.shape[0], 0, *d_m.shape[2:]), dtype=np.float32
                            )
                    aligned_to_master = True

            if eff_retain_traces and not is_bold and _is_zoh_mon(mon):
                lbl_s = subnets_in[si].name if is_local else "global"
                stream_times_by_cat.setdefault(_zoh_cat(mon, is_ac), []).append((lbl_s, t_np))

            if is_ac:
                if eff_retain_traces:
                    if is_local:
                        ctavg[subnets_in[si].name] = d_np
                    else:
                        if all(
                            getattr(sn, "node_indices", None) is not None
                            for sn in subnets_in
                        ):
                            for sn in subnets_in:
                                idx_arr = np.asarray(sn.node_indices, dtype=np.intp).ravel()
                                ctavg[sn.name] = np.ascontiguousarray(
                                    d_np[:, :, :, idx_arr, :]
                                )
                        else:
                            off = 0
                            for sn in subnets_in:
                                nn = int(sn.nnodes)
                                ctavg[sn.name] = np.ascontiguousarray(
                                    d_np[:, :, :, off : off + nn, :]
                                )
                                off += nn
                continue

            if times is None or (not times_is_master and aligned_to_master and not is_bold):
                times = t_np
                if aligned_to_master and not is_bold:
                    times_is_master = True
            if not eff_retain_traces:
                continue

            if is_bold:
                bold_out = bold_out or {}
                key = subnets_in[si].name if (is_local or len(subnets_in) == 1) else "global"
                bold_out[key] = d_np
            elif is_local:
                sname = subnets_in[si].name
                if is_raw:
                    raw_out = raw_out or {}
                    raw_out[sname] = d_np
                    raw_times_map[sname] = t_np
                    if sname not in tavg:
                        tavg[sname] = d_np
                else:
                    tavg[sname] = d_np
            else:
                global_trace = d_np
                if len(subnets_in) == 1 and (
                    not is_raw or subnets_in[0].name not in tavg
                ):
                    tavg[subnets_in[0].name] = d_np
                if is_raw:
                    raw_out = raw_out or {}
                    raw_key = "global" if len(subnets_in) > 1 else subnets_in[0].name
                    raw_out[raw_key] = d_np
                    raw_times_map[raw_key] = t_np

        # R4-B4: Reject unalignable multi-rate windowed grids under master_grid_zoh=True
        # rather than silently attaching mismatched traces to a single SweepResult.times.
        if master_grid_zoh and eff_retain_traces:
            for cat_chk, entries_chk in stream_times_by_cat.items():
                if len(entries_chk) <= 1:
                    continue
                ref_lbl, ref_t = entries_chk[0]
                for oth_lbl, oth_t in entries_chk[1:]:
                    if ref_t.shape != oth_t.shape or (
                        ref_t.size > 0 and not np.allclose(ref_t, oth_t, rtol=1e-5, atol=1e-5)
                    ):
                        raise ValueError(
                            f"master_grid_zoh=True cannot align mismatched multi-rate "
                            f"{cat_chk!r} monitor grids ({ref_lbl!r}: len={len(ref_t)} vs "
                            f"{oth_lbl!r}: len={len(oth_t)}); use commensurate periods, "
                            f"master-rate monitors, or master_grid_zoh=False."
                        )

    merged: Optional[np.ndarray] = None
    if eff_retain_traces and merge is not False:
        if tavg:
            same_shape = (
                len({(v.shape[1], v.shape[2], v.shape[4]) for v in tavg.values()}) == 1
            )
            if len(subnets_in) == 1 and subnets_in[0].name in tavg:
                merged = tavg[subnets_in[0].name]
            elif len(tavg) == len(subnets_in) and same_dt and same_shape:
                if node_indices:
                    n_global = max(max(idx) for idx in node_indices.values()) + 1
                    ref = next(iter(tavg.values()))
                    merged = np.zeros(
                        (ref.shape[0], ref.shape[1], ref.shape[2], n_global, ref.shape[4]),
                        dtype=ref.dtype,
                    )
                    for sn in subnets_in:
                        if sn.name in node_indices:
                            merged[:, :, :, node_indices[sn.name], :] = tavg[sn.name]
                elif all(getattr(sn, "node_indices", None) is not None for sn in subnets_in):
                    n_global = max(int(np.max(sn.node_indices)) for sn in subnets_in) + 1
                    ref = next(iter(tavg.values()))
                    merged = np.zeros(
                        (ref.shape[0], ref.shape[1], ref.shape[2], n_global, ref.shape[4]),
                        dtype=ref.dtype,
                    )
                    for sn in subnets_in:
                        merged[:, :, :, np.asarray(sn.node_indices, dtype=np.intp), :] = tavg[sn.name]
                else:
                    merged = np.concatenate([tavg[sn.name] for sn in subnets_in], axis=3)
            elif merge is True:
                raise ValueError(
                    "Cannot merge subnetworks with unequal VOI/mode shapes or dt "
                    "into a single SweepResult trace."
                )
        elif global_trace is not None:
            if same_dt:
                merged = global_trace
            elif merge is True:
                raise ValueError(
                    "Cannot merge subnetworks with unequal dt into a single "
                    "SweepResult trace (multi-dt Rule 12)."
                )

    online_features = None
    mon_feats = list(getattr(ir_res, "monitor_features", ()) or ())
    if mon_feats:
        used_fmis = (
            eff_feature_monitor_indices
            if eff_feature_monitor_indices is not None
            else [int(feature_monitor_idx)]
        )
        feat_map: Dict[str, Dict[str, np.ndarray]] = {}
        # Group any banded Welch secondary dt_samp monitors when traces were not retained.
        banded_rerun_groups: Dict[float, List[Tuple[int, str, List[str]]]] = {}
        for fmi, fdict_raw in zip(used_fmis, mon_feats):
            if not fdict_raw:
                continue
            fdict = {str(k): np.asarray(v, dtype=np.float64) for k, v in fdict_raw.items()}
            if is_default_auto_raw and 0 <= fmi < len(subnets_in):
                feat_key = subnets_in[fmi].name
            elif 0 <= fmi < len(tagged_mons):
                _, is_local_f, si_f, _ = tagged_mons[fmi]
                if is_local_f or len(subnets_in) == 1:
                    feat_key = subnets_in[si_f].name
                else:
                    feat_key = "global" if "global" not in feat_map else f"monitor_{fmi}"
            else:
                feat_key = f"monitor_{fmi}"

            # Per-subnet dt_samp adjustment for multi-dt networks (uses sn.dt, not dt0).
            dt_i = mon_dt_samps.get(fmi, min_dt_samp)
            ratio = (min_dt_samp / dt_i) if (dt_i > 0.0 and min_dt_samp > 0.0) else 1.0
            if abs(ratio - 1.0) > 1e-12 and any(k in _FS_DEPENDENT_FEATURES for k in fdict):
                fs_i = float(eff_fp.fs) * ratio
                if "auc_trapz" in fdict:
                    fdict["auc_trapz"] = fdict["auc_trapz"] / ratio
                welch_present = [k for k in fdict if k in _WELCH_FEATURES]
                stft_present = "stft_tokens" in fdict
                if welch_present or stft_present:
                    recomp_needed: List[str] = []
                    if welch_present:
                        if not eff_fp.has_band:
                            if "psd_raw" in fdict:
                                fdict["psd_raw"] = fdict["psd_raw"] / ratio
                            if "welch_psd" in fdict:
                                if eff_fp.welch_log:
                                    recomp_needed.append("welch_psd")
                                else:
                                    fdict["welch_psd"] = fdict["welch_psd"] / ratio
                            if "spectral_centroid" in fdict:
                                fdict["spectral_centroid"] = fdict["spectral_centroid"] * ratio
                            if "soft_peak_freq" in fdict:
                                recomp_needed.append("soft_peak_freq")
                            if "spectrum_auc" in fdict:
                                fdict["spectrum_auc"] = fdict["spectrum_auc"] / ratio
                            _rescale_spectrum_stats_and_moments(
                                fdict, ratio, bool(eff_fp.windows_ms)
                            )
                        else:
                            recomp_needed = list(welch_present)
                    if stft_present:
                        recomp_needed.append("stft_tokens")

                    if recomp_needed:
                        if eff_retain_traces and 0 <= fmi < len(mon_outputs):
                            t_raw_fmi = np.asarray(mon_outputs[fmi][0], dtype=np.float64)
                            raw_tr = np.asarray(mon_outputs[fmi][1], dtype=np.float32)
                            recomp = _recompute_banded_welch_from_trace(
                                raw_tr,
                                recomp_needed,
                                fs_i,
                                eff_fp,
                                times_ms=t_raw_fmi,
                            )
                            for wk, wv in recomp.items():
                                fdict[wk] = wv
                        else:
                            banded_rerun_groups.setdefault(fs_i, []).append(
                                (fmi, feat_key, recomp_needed)
                            )

            feat_map[feat_key] = _normalize_sweep_feature_dict(fdict)

        for fs_i, entries in banded_rerun_groups.items():
            grp_fmis = [e[0] for e in entries]
            grp_welch = sorted({fn for _, _, wlist in entries for fn in wlist})
            grp_fp = _clone_feature_params_with_fs(eff_fp, float(fs_i))
            _dev = str(getattr(ir_res, "device_used", None) or "cpu")
            if bool(getattr(ir_res, "gpu_ds64", False)) and not _dev.endswith("ds64"):
                _rerun_dev = _dev
                for _gpu_pfx in ("vulkan", "metal", "webgpu"):
                    if _dev.startswith(f"{_gpu_pfx}:"):
                        _rerun_dev = f"{_dev}:ds64"
                        break
                    if _dev == _gpu_pfx:
                        _rerun_dev = f"{_gpu_pfx}-ds64"
                        break
            else:
                _rerun_dev = _dev
            sub_res = run_ir_sweep(
                network_set,
                nstep,
                param_grid,
                monitors=eff_monitors,
                subnet_monitors=eff_subnet_monitors,
                initial_states=initial_states,
                width=width,
                n_threads=eff_threads,
                retain_traces=False,
                features=grp_welch,
                feature_params=grp_fp,
                feature_monitor_indices=grp_fmis,
                shared_noise=shared_noise,
                seed=seed,
                row_seeds=row_seeds,
                rng_mode=eff_rng_mode,
                worker_scratch_budget_bytes=worker_scratch_budget_bytes,
                profile=prof_enum,
                coupling_schedule=coupling_schedule,
                n_sweep=n_sweep,
                device=_rerun_dev,
            )
            sub_mfeats = list(getattr(sub_res, "monitor_features", ()) or ())
            for (_, fkey, wlist), sub_fdict in zip(entries, sub_mfeats):
                norm_sub = _normalize_sweep_feature_dict(sub_fdict)
                for wk in wlist:
                    if wk in norm_sub:
                        feat_map[fkey][wk] = norm_sub[wk]

        if feat_map:
            online_features = feat_map
    else:
        raw_feats = dict(ir_res.features) if ir_res.features else None
        if raw_feats:
            feat_key = (
                subnets_in[feature_monitor_idx].name
                if (is_default_auto_raw and feature_monitor_idx < len(subnets_in))
                else (subnets_in[0].name if len(subnets_in) == 1 else "global")
            )
            online_features = {feat_key: _normalize_sweep_feature_dict(raw_feats)}

    raw_times_by_subnet = raw_times_map if raw_times_map else None
    if raw_times_map:
        rt_iter = iter(raw_times_map.values())
        ref_rt = next(rt_iter)
        if all(
            oth_rt.shape == ref_rt.shape
            and (ref_rt.size == 0 or np.allclose(oth_rt, ref_rt, rtol=1e-5, atol=1e-5))
            for oth_rt in rt_iter
        ):
            raw_times = ref_rt
        else:
            raw_times = None
    else:
        raw_times = None

    hnf = getattr(ir_res, "had_non_finite", None)
    stft_sh = getattr(ir_res, "stft_token_shape", None)
    dev_used = str(getattr(ir_res, "device_used", "cpu-openmp"))
    _gpu_prefix = next((p for p in ("vulkan", "metal", "webgpu") if dev_used.startswith(p)), None)
    if _gpu_prefix is not None:
        backend_label = (
            f"cpp-{_gpu_prefix}(device={ir_res.device_name},"
            f"batch={int(ir_res.gpu_batch_size)})"
        )
    else:
        backend_label = f"cpp-ir(width={int(width)},threads={eff_threads})"

    return UnifiedSweepResult(
        tavg=tavg,
        merged_tavg=merged,
        ctavg=ctavg,
        times=times if times is not None else np.zeros(0, dtype=np.float64),
        sweep_values=sweep_values,
        backend=backend_label,
        elapsed=float(elapsed),
        raw=raw_out,
        raw_times=raw_times,
        raw_times_by_subnet=raw_times_by_subnet,
        bold=bold_out,
        param_keys=param_keys,
        online_features=online_features,
        bw_global=bw_global,
        bw_local=bw_local,
        had_non_finite=(np.asarray(hnf, dtype=bool) if hnf is not None else None),
        stft_token_shape=(tuple(stft_sh) if stft_sh and stft_sh[1] > 0 else None),
        device_used=dev_used,
        gpu_hybrid_feature_readback=bool(
            getattr(ir_res, "gpu_hybrid_feature_readback", False)
        ),
        online_feature_windows=(
            [tuple(map(float, w)) for w in eff_fp.windows_ms]
            if eff_fp.windows_ms
            else None
        ),
    )


def eval_model_dfun(model, state_variables, coupling, local_coupling=0.0):
    """Evaluate a compiled C++ built-in ``dfun`` kernel on a single state array.

    Translates the classic ``model.dfun(state_variables, coupling, local_coupling)``
    signature onto :func:`_cpp.ir.eval_model_dfun` for registered stock models.
    Returns derivatives in ``float64`` with shape ``(n_svar, n_node, n_modes)``.
    """
    model_info = _lookup_model_info(model, allow_custom=False)
    sv_f64 = np.asarray(state_variables, dtype=np.float64)
    if sv_f64.ndim != 3:
        raise ValueError(
            f"state_variables must be 3D (n_svar, n_node, n_modes), got {sv_f64.shape}"
        )
    n_svar, n_node, n_modes = sv_f64.shape
    if n_svar != int(model_info.n_svar):
        raise ValueError(
            f"{model_info.name}: expected {int(model_info.n_svar)} state variables, got {n_svar}"
        )

    c_f64 = np.asarray(coupling, dtype=np.float64)
    expected_cvar = int(model_info.n_cvar)
    if c_f64.ndim != 3 or c_f64.shape[1] != n_node or c_f64.shape[2] != n_modes:
        raise ValueError(
            f"{model_info.name}: coupling must have shape ({expected_cvar}, {n_node}, {n_modes}), "
            f"got {c_f64.shape}"
        )
    if model_info.name == "Hopfield" and c_f64.shape[0] == 1 and expected_cvar == 2:
        c_padded = np.zeros((2, n_node, n_modes), dtype=np.float32)
        c_padded[0] = c_f64[0].astype(np.float32, copy=False)
        c_f32 = np.ascontiguousarray(c_padded, dtype=np.float32)
    else:
        if c_f64.shape[0] != expected_cvar:
            raise ValueError(
                f"{model_info.name}: expected {expected_cvar} coupling vars, got {c_f64.shape[0]}"
            )
        c_f32 = np.ascontiguousarray(c_f64, dtype=np.float32)

    x_f32 = np.ascontiguousarray(sv_f64, dtype=np.float32)
    params_f32 = np.ascontiguousarray(
        _pack_model_params(model, n_node, model_info), dtype=np.float32
    )

    expected_derived = _expected_derived_size(model_info, n_modes)
    derived_f32 = (
        np.ascontiguousarray(dfungen.pack_derived_data(model), dtype=np.float32)
        if expected_derived > 0
        else None
    )

    n_lc = int(getattr(model_info, "n_lc_channels", 0) or 0)
    lc_f32 = None
    is_zero_scalar_lc = (
        isinstance(local_coupling, (int, float, np.floating, np.integer))
        and not bool(local_coupling)
    )
    if n_lc > 0 and not is_zero_scalar_lc and n_node > 0:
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
            qv = 0.5 * model.QV_max * (1.0 + np.tanh((sv_f64[0] - model.VT) / model.d_V))
            chans = [local_coupling * qv]
        else:
            chans = [local_coupling * sv_f64[0]]
        lc_f32 = np.ascontiguousarray(np.stack(chans, axis=0), dtype=np.float32)

    if getattr(model_info, "neural_ode_spec", None) is not None:
        out_f32 = ir.eval_neural_ode_dfun(
            model_info.neural_ode_spec,
            x_f32,
            c=c_f32 if expected_cvar > 0 else None,
            params=params_f32 if int(model_info.n_parm) > 0 else None,
            lc=lc_f32,
        )
        return np.asarray(out_f32, dtype=np.float64)

    out_f32 = ir.eval_model_dfun(
        int(model_info.id),
        x_f32,
        c_f32,
        params_f32,
        derived=derived_f32,
        lc=lc_f32,
    )
    return np.asarray(out_f32, dtype=np.float64)
