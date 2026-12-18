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

"""Monitor and observation-noise lowering helpers for ``cpp`` v2 IR."""

from __future__ import annotations

from collections.abc import Sequence as _AbcSequence
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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

_F32_MAX = float(np.finfo(np.float32).max)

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

# Exact slot mapping for all 17 tvb.datatypes.equations classes derived from C++ IR.
_EQUATION_PARAM_TABLE = (
    {
        eq.name: (eq.name, tuple(eq.param_names), tuple(eq.param_defaults))
        for eq in ir.list_equations()
    }
    if _HAS_CPP_IR
    else {}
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


def _validate_equation_degenerate_params(eq_name: str, vals: dict[str, float], label: str) -> Optional[str]:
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
    return _validate_equation_degenerate_params(eq_name, vals, label)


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


def _lower_obsnoise_nsig(nsig_raw, n_voi: int, n_sensors: int) -> np.ndarray:
    if nsig_raw is None:
        return np.zeros(0, dtype=np.float32)
    arr_f64 = np.asarray(nsig_raw, dtype=np.float64)
    if arr_f64.size == 0 or not np.all(np.isfinite(arr_f64)) or np.any(arr_f64 < 0.0):
        raise ValueError("obsnoise.nsig entries must be non-empty, finite, and >= 0.")
    arr = arr_f64.astype(np.float32, copy=False)
    if arr.size == 1:
        return np.ascontiguousarray(arr.ravel(), dtype=np.float32)
    if n_voi > 0 and n_sensors > 0:
        return _broadcast_obs_nsig_2d(arr, n_voi, n_sensors)
    if arr.ndim == 1 and (arr.size == n_sensors or arr.size == n_voi):
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr.ravel(), dtype=np.float32)


def _broadcast_obs_nsig_2d(arr: np.ndarray, n_voi: int, n_sensors: int) -> np.ndarray:
    # Projection samples have shape (n_sensors, n_voi) in Python and
    # (n_voi, n_sensors) in C++ ProjectionMon. Materializing non-scalar
    # nsig into (n_voi, n_sensors) avoids axis ambiguity when n_sensors == n_voi.
    if arr.ndim == 2 and arr.shape == (n_sensors, n_voi):
        return np.ascontiguousarray(arr.T, dtype=np.float32).ravel()
    if arr.ndim == 2 and arr.shape in ((n_sensors, 1), (1, n_voi)):
        return np.ascontiguousarray(np.broadcast_to(arr, (n_sensors, n_voi)).T.copy(), dtype=np.float32).ravel()
    if arr.ndim == 1 and arr.size == n_voi:
        return np.ascontiguousarray(np.broadcast_to(arr[:, None], (n_voi, n_sensors)).copy(), dtype=np.float32).ravel()
    if arr.ndim == 1 and arr.size == n_sensors:
        return np.ascontiguousarray(np.broadcast_to(arr[None, :], (n_voi, n_sensors)).copy(), dtype=np.float32).ravel()
    return np.ascontiguousarray(np.broadcast_to(arr, (n_voi, n_sensors)).copy(), dtype=np.float32).ravel()


def _lower_obsnoise_rng(obsnoise, spec: ir.NoiseSpec, rng_mode: str) -> None:
    if rng_mode == "numpy":
        spec.rng_kind = ir.RngKind.NumPyMT19937
        rs = getattr(obsnoise, "random_stream", None)
        if rs is not None:
            spec.mt_state = _extract_mt_state(rs)
            spec.has_mt_state = True
        else:
            spec.has_mt_state = False
        return
    spec.rng_kind = ir.RngKind.Philox4x32
    spec.has_mt_state = False


def _validate_obsnoise_ntau(obsnoise) -> float:
    ntau_arr = np.asarray(getattr(obsnoise, "ntau", 0.0), dtype=np.float64).ravel()
    if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
        raise ValueError(f"obsnoise.ntau must be a finite scalar >= 0, got {getattr(obsnoise, 'ntau', None)!r}.")
    return float(ntau_arr[0])


def _lower_obsnoise_kind(obsnoise, spec: ir.NoiseSpec, n_voi: int, n_sensors: int, profile: ir.ScientificProfile) -> None:
    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import noise as tvb_noise

    if profile == ir.ScientificProfile.ClassicCompat:
        spec.kind = ir.NoiseKind.Additive
        spec.nsig = np.zeros(0, dtype=np.float32)
        return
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
        raise NotImplementedError(f"Unsupported obsnoise class {type(obsnoise).__name__} for TVB C++ IR.")
    spec.nsig = _lower_obsnoise_nsig(getattr(obsnoise, "nsig", None), n_voi, n_sensors)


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
        raise ValueError(f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'.")

    _lower_obsnoise_kind(obsnoise, spec, n_voi, n_sensors, profile)
    ntau = _validate_obsnoise_ntau(obsnoise)
    spec.ntau = ntau
    spec.seed = int(getattr(obsnoise, "noise_seed", 42))
    _lower_obsnoise_rng(obsnoise, spec, rng_mode)

    eta = getattr(obsnoise, "_eta", None) if ntau > 0.0 else None
    if eta is not None:
        eta_arr = np.asarray(eta, dtype=np.float64)
        if n_voi > 0 and n_sensors > 0:
            spec.init_eta = _broadcast_obs_eta(eta_arr, n_sensors, n_voi).ravel()
        else:
            spec.init_eta = np.ascontiguousarray(eta_arr, dtype=np.float64).ravel()
    return spec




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


def _compute_valid_usable_sensors(mon, n_sensors: int, gain: Optional[np.ndarray]) -> np.ndarray:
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
    return valid_usable


def _extract_named_eeg_ref(
    mon, ref_name: str, n_sensors: int, use_legacy_ref: bool, valid_usable: Optional[np.ndarray]
) -> np.ndarray:
    ref = np.zeros(n_sensors, dtype=np.float32)
    if str(ref_name).lower() == "average":
        if use_legacy_ref:
            ref[:] = 1.0 / float(n_sensors)
            return ref
        n_valid = int(np.sum(valid_usable))
        if n_valid <= 0:
            raise ValueError("EEG reference='average' has no usable finite sensors.")
        ref[valid_usable] = np.float32(1.0 / float(n_valid))
        return ref
    sensors = getattr(mon, "sensors", None)
    if sensors is None or getattr(sensors, "labels", None) is None:
        raise ValueError(f"EEG reference {ref_name!r} requires sensors with ordered labels.")
    labels = [str(lbl) for lbl in np.asarray(sensors.labels).ravel()]
    if len(labels) != n_sensors:
        raise ValueError(f"EEG sensor labels length ({len(labels)}) != n_sensors ({n_sensors}).")
    if str(ref_name) not in labels:
        raise ValueError(f"EEG reference {ref_name!r} not found in sensor labels.")
    ref_idx = labels.index(str(ref_name))
    if not use_legacy_ref and valid_usable is not None and not bool(valid_usable[ref_idx]):
        raise ValueError(f"EEG reference electrode {ref_name!r} (index {ref_idx}) is unusable or non-finite.")
    ref[ref_idx] = 1.0
    return ref


def _extract_raw_eeg_ref(mon, n_sensors: int) -> Optional[np.ndarray]:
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
    raise ValueError(f"EEG _ref_vec length ({rv.size}) incompatible with n_sensors ({n_sensors}).")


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
    is_mosaic_legacy = profile == ir.ScientificProfile.MosaicLegacy
    use_legacy_ref = (profile == ir.ScientificProfile.ClassicCompat) or is_mosaic_legacy
    valid_usable = None if use_legacy_ref else _compute_valid_usable_sensors(mon, n_sensors, gain)

    ref_name = getattr(mon, "reference", None)
    if ref_name:
        return _extract_named_eeg_ref(mon, ref_name, n_sensors, use_legacy_ref, valid_usable)
    if is_mosaic_legacy and isinstance(mon, tvb_mon.EEG):
        return None
    return _extract_raw_eeg_ref(mon, n_sensors)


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


def _effective_periodic_period(m_obj, sim) -> float:
    raw_p = float(m_obj.period)
    if sim is not None:
        cfg_istep = getattr(m_obj, "istep", None)
        if cfg_istep is not None and int(cfg_istep) >= 1:
            dt_eff = float(getattr(m_obj, "dt", None) or sim.integrator.dt)
            return float(int(cfg_istep)) * dt_eff
    return raw_p


def _pool_gain_by_rmap(mon, gain_arr: np.ndarray, expected_n: Optional[int]) -> tuple[np.ndarray, bool]:
    if expected_n is None or int(gain_arr.shape[1]) == expected_n:
        return gain_arr, False
    rmap = getattr(mon, "region_mapping", None)
    if rmap is None:
        return gain_arr, False
    rm_arr = np.asarray(getattr(rmap, "array_data", rmap), dtype=np.intp).ravel()
    if rm_arr.size != int(gain_arr.shape[1]) or rm_arr.size == 0:
        return gain_arr, False
    valid_v = rm_arr >= 0
    n_mapped = int(rm_arr[valid_v].max()) + 1 if np.any(valid_v) else 0
    if n_mapped <= 0:
        return gain_arr, False
    pooled = np.zeros((int(gain_arr.shape[0]), n_mapped), dtype=np.float32)
    np.add.at(pooled.T, rm_arr[valid_v], gain_arr[:, valid_v].T)
    return np.ascontiguousarray(pooled, dtype=np.float32), True


def _adjust_projection_gain_v2(
    mon, gain_arr: np.ndarray, scope: ir.MonitorScope, subnet_hint, total_global_nodes: Optional[int]
) -> np.ndarray:
    if scope == ir.MonitorScope.Local and subnet_hint is not None:
        expected_n = int(subnet_hint.nnodes)
    elif total_global_nodes is not None:
        expected_n = int(total_global_nodes)
    else:
        expected_n = None
    gain_arr, did_rmap_pool = _pool_gain_by_rmap(mon, gain_arr, expected_n)
    if scope == ir.MonitorScope.Local and subnet_hint is not None:
        nn_local = int(subnet_hint.nnodes)
        nidx = getattr(subnet_hint, "node_indices", None)
        if int(gain_arr.shape[1]) != nn_local and nidx is not None:
            nidx_arr = np.asarray(nidx, dtype=np.intp).ravel()
            if (
                nidx_arr.size == nn_local
                and nidx_arr.size > 0
                and int(nidx_arr.min()) >= 0
                and int(nidx_arr.max()) < int(gain_arr.shape[1])
            ):
                return np.ascontiguousarray(gain_arr[:, nidx_arr], dtype=np.float32)
    elif scope == ir.MonitorScope.Global and expected_n is not None and int(gain_arr.shape[1]) < expected_n and did_rmap_pool:
        padded = np.zeros((int(gain_arr.shape[0]), expected_n), dtype=np.float32)
        padded[:, : int(gain_arr.shape[1])] = gain_arr
        return padded
    return gain_arr


def _resolve_projection_period(mon, sim, profile: ir.ScientificProfile) -> float:
    raw_proj_period = float(mon.period)
    if sim is None:
        return raw_proj_period
    p_steps = getattr(mon, "_period_in_steps", None)
    if p_steps is None or int(p_steps) < 1:
        return raw_proj_period
    dt_eff = float(getattr(mon, "dt", None) or sim.integrator.dt)
    p_steps_i = int(p_steps)
    if profile == ir.ScientificProfile.ClassicCompat:
        if int(raw_proj_period / dt_eff) != p_steps_i:
            return (float(p_steps_i) + 0.25) * dt_eff
        return raw_proj_period
    return float(p_steps_i) * dt_eff


def _attach_projection_ref_vec(
    mon, spec: ir.MonitorSpec, gain_arr: np.ndarray, n_sensors: int, profile: ir.ScientificProfile
) -> None:
    from tvb.simulator import monitors as tvb_mon
    is_eeg = spec.kind == ir.MonitorKind.EEG
    is_mosaic_proj = profile == ir.ScientificProfile.MosaicLegacy and type(mon) is tvb_mon.Projection
    if not (is_eeg or is_mosaic_proj):
        return
    ref_vec = _extract_eeg_ref_vec(mon, n_sensors, profile=profile, gain=gain_arr)
    if ref_vec is not None:
        if is_mosaic_proj:
            spec.kind = ir.MonitorKind.EEG
        spec.ref_vec = ref_vec


def _attach_projection_sensors_and_obs(
    mon, spec: ir.MonitorSpec, gain_arr: np.ndarray, n_sensors: int,
    voi_indices: List[int], profile: ir.ScientificProfile, sim, subnet_hint, rng_mode: str,
) -> None:
    sensors = getattr(mon, "sensors", None)
    usable_raw = getattr(sensors, "usable", None) if sensors is not None else None
    if usable_raw is not None:
        usable = np.asarray(usable_raw, dtype=np.uint8).ravel()
        if usable.size == n_sensors:
            spec.usable_sensors = np.ascontiguousarray(usable, dtype=np.uint8)
        elif usable.size > 0:
            raise ValueError(f"{type(mon).__name__} sensors.usable length ({usable.size}) != n_sensors ({n_sensors}).")

    _attach_projection_ref_vec(mon, spec, gain_arr, n_sensors, profile)
    obs = getattr(mon, "obsnoise", None)
    if obs is None:
        return
    n_voi_hint = len(voi_indices)
    if n_voi_hint == 0 and sim is not None:
        n_voi_hint = len(sim.model.variables_of_interest)
    elif n_voi_hint == 0 and subnet_hint is not None:
        n_voi_hint = len(subnet_hint.model.variables_of_interest)
    spec.obsnoise = _lower_obsnoise(obs, n_voi_hint, n_sensors, profile=profile, rng_mode=rng_mode)


def _lower_projection_monitor(
    mon, spec: ir.MonitorSpec, profile: ir.ScientificProfile, scope: ir.MonitorScope,
    sim, rng_mode: str, subnet_hint, total_global_nodes: Optional[int],
) -> ir.MonitorSpec:
    from tvb.simulator import monitors as tvb_mon
    for cls, kind in (
        (tvb_mon.EEG, ir.MonitorKind.EEG),
        (tvb_mon.MEG, ir.MonitorKind.MEG),
        (tvb_mon.iEEG, ir.MonitorKind.iEEG),
    ):
        if isinstance(mon, cls):
            spec.kind = kind
            break
    else:
        spec.kind = ir.MonitorKind.Projection

    gain_arr = _extract_projection_gain(mon)
    if profile == ir.ScientificProfile.UnifiedV2:
        gain_arr = _adjust_projection_gain_v2(mon, gain_arr, scope, subnet_hint, total_global_nodes)
    n_sensors = int(gain_arr.shape[0])
    voi_indices = _monitor_voi_indices(mon)
    is_classic = profile == ir.ScientificProfile.ClassicCompat
    spec.period = _resolve_projection_period(mon, sim, profile)
    spec.voi_indices = voi_indices
    spec.mode_reduction = ir.ModeReduction.Sum
    spec.sample_mode = ir.SampleMode.ClassicZeroInitWindow if is_classic else ir.SampleMode.WindowAverage
    spec.classic_truncate_period = is_classic
    spec.mosaic_legacy_timestamps = (profile == ir.ScientificProfile.MosaicLegacy) and (type(mon) is tvb_mon.Projection)
    spec.n_sensors = n_sensors
    spec.gain = gain_arr.ravel()
    _attach_projection_sensors_and_obs(mon, spec, gain_arr, n_sensors, voi_indices, profile, sim, subnet_hint, rng_mode)
    return spec


def _resolve_bold_roi_mapping(mon, sim, subnet_hint) -> tuple[np.ndarray, int]:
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
    rm_data = getattr(rm, "array_data", rm)
    n_rois = getattr(mon, "no_regions", None)
    if n_rois is None and sim is not None:
        n_rois = sim.connectivity.number_of_regions
    if n_rois is None and subnet_hint is not None:
        n_rois = int(getattr(subnet_hint, "n_rois", 0) or 0) or None
    if n_rois is None and rm_conn is not None:
        n_rois = rm_conn.number_of_regions
    if n_rois is None:
        raise ValueError("BoldRegionROI requires no_regions / connectivity.number_of_regions / Subnetwork.n_rois.")
    return np.ascontiguousarray(rm_data, dtype=np.int32).ravel(), int(n_rois)


def _lower_bold_monitor(mon, spec: ir.MonitorSpec, sim, dt_fallback: Optional[float], subnet_hint) -> ir.MonitorSpec:
    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import monitors as tvb_mon

    is_roi = isinstance(mon, tvb_mon.BoldRegionROI)
    spec.kind = ir.MonitorKind.BoldRegionROI if is_roi else ir.MonitorKind.Bold
    spec.period = _effective_periodic_period(mon, sim)
    spec.voi_indices = _monitor_voi_indices(mon)
    spec.sample_mode = ir.SampleMode.Point
    hrf_arr, interim_istep = _extract_bold_hrf_kernel(
        mon, dt_fallback=(float(sim.integrator.dt) if sim is not None else dt_fallback)
    )
    spec.hrf_kernel = hrf_arr
    spec.interim_istep = int(interim_istep)
    hrf_eq = getattr(mon, "hrf_kernel", None)
    if isinstance(hrf_eq, tvb_eq.FirstOrderVolterra):
        params = getattr(hrf_eq, "parameters", None) or {}
        spec.hrf_first_order = True
        spec.hrf_k1_v0 = float(params.get("k_1", 5.6)) * float(params.get("V_0", 0.02))
    else:
        spec.hrf_first_order = False
        spec.hrf_k1_v0 = 1.0
    if is_roi:
        spec.roi_mapping, spec.n_rois = _resolve_bold_roi_mapping(mon, sim, subnet_hint)
    return spec


def _lower_balloon_windkessel_monitor(mon, spec: ir.MonitorSpec) -> ir.MonitorSpec:
    if mon.period is None:
        raise ValueError("BalloonWindkessel monitor requires an explicit period.")
    if mon.drive_baseline is None or mon.drive_scale is None:
        raise ValueError("BalloonWindkessel monitor requires explicit drive_baseline and drive_scale.")
    spec.kind = ir.MonitorKind.BalloonWindkessel
    spec.period = float(mon.period)
    spec.voi_indices = _monitor_voi_indices(mon)
    spec.mode_reduction = ir.ModeReduction.Sum
    spec.sample_mode = ir.SampleMode.WindowAverage
    spec.bw_drive_baseline = float(mon.drive_baseline)
    spec.bw_drive_scale = float(mon.drive_scale)
    spec.bw_params = np.ascontiguousarray(
        [float(getattr(mon, attr_name, default_val)) for attr_name, default_val in _BW_PARAM_DEFAULTS],
        dtype=np.float64,
    )
    return spec


def _lower_simple_monitor(mon, spec: ir.MonitorSpec, profile: ir.ScientificProfile, sim, subnet_hint) -> Optional[ir.MonitorSpec]:
    from tvb.simulator import monitors as tvb_mon
    is_classic = profile == ir.ScientificProfile.ClassicCompat
    is_mosaic_legacy = profile == ir.ScientificProfile.MosaicLegacy

    if isinstance(mon, tvb_mon.AfferentCouplingTemporalAverage):
        spec.kind = ir.MonitorKind.AfferentCouplingTemporalAverage
        spec.period = _effective_periodic_period(mon, sim)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = ir.SampleMode.ClassicZeroInitWindow if is_classic else ir.SampleMode.WindowAverage
        spec.post_step = is_classic
        return spec
    if isinstance(mon, (tvb_mon.AfferentCoupling, tvb_mon.RawVoi, tvb_mon.Raw, tvb_mon.SubSample)):
        return _lower_point_monitor(mon, spec, is_classic, is_mosaic_legacy, sim)
    if isinstance(mon, (tvb_mon.TemporalAverage, tvb_mon.GlobalAverage, tvb_mon.SpatialAverage)):
        return _lower_avg_monitor(mon, spec, is_classic, sim, subnet_hint)
    return None


def _lower_point_monitor(mon, spec: ir.MonitorSpec, is_classic: bool, is_mosaic_legacy: bool, sim) -> ir.MonitorSpec:
    from tvb.simulator import monitors as tvb_mon
    spec.sample_mode = ir.SampleMode.Point
    spec.mosaic_legacy_timestamps = is_mosaic_legacy
    if isinstance(mon, tvb_mon.AfferentCoupling):
        spec.kind = ir.MonitorKind.AfferentCoupling
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.post_step = is_classic
    elif isinstance(mon, tvb_mon.SubSample):
        spec.kind = ir.MonitorKind.SubSample
        spec.period = _effective_periodic_period(mon, sim)
        spec.voi_indices = _monitor_voi_indices(mon)
    else:
        spec.kind = ir.MonitorKind.Raw
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = _monitor_voi_indices(mon, is_raw_base=not isinstance(mon, tvb_mon.RawVoi))
    return spec


def _lower_avg_monitor(mon, spec: ir.MonitorSpec, is_classic: bool, sim, subnet_hint) -> ir.MonitorSpec:
    from tvb.simulator import monitors as tvb_mon
    spec.period = _effective_periodic_period(mon, sim)
    spec.voi_indices = _monitor_voi_indices(mon)
    if isinstance(mon, tvb_mon.TemporalAverage):
        spec.kind = ir.MonitorKind.TemporalAverage
        spec.sample_mode = ir.SampleMode.ClassicZeroInitWindow if is_classic else ir.SampleMode.WindowAverage
        return spec
    spec.sample_mode = ir.SampleMode.Point if is_classic else ir.SampleMode.WindowAverage
    if isinstance(mon, tvb_mon.GlobalAverage):
        spec.kind = ir.MonitorKind.GlobalAverage
        return spec
    sm_arr = _resolve_spatial_mean(mon, sim=sim, subnet_hint=subnet_hint)
    spec.kind = ir.MonitorKind.SpatialAverage
    spec.spatial_rows, spec.spatial_cols = int(sm_arr.shape[0]), int(sm_arr.shape[1])
    spec.spatial_mean = sm_arr.ravel()
    return spec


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

    simple = _lower_simple_monitor(mon, spec, profile, sim, subnet_hint)
    if simple is not None:
        return simple
    if isinstance(mon, tvb_mon.Projection):
        return _lower_projection_monitor(mon, spec, profile, scope, sim, rng_mode, subnet_hint, total_global_nodes)
    if isinstance(mon, tvb_mon.Bold):
        return _lower_bold_monitor(mon, spec, sim, dt_fallback, subnet_hint)
    if isinstance(mon, tvb_mon.BalloonWindkessel):
        return _lower_balloon_windkessel_monitor(mon, spec)
    raise NotImplementedError(f"Monitor {type(mon).__name__} is not supported by TVB C++ IR.")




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

