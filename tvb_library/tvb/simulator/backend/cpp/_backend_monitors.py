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

"""Monitor validation, fingerprinting, and IR capability helpers for CppBackend."""

from __future__ import annotations

import hashlib

import numpy as np

from tvb.simulator.monitors import EEG, MEG, iEEG

from . import _cpp

_REGIONAL_PROJECTION_MONITORS = (EEG, MEG, iEEG)
_RECORDER_SLOT_BASE = 10000

# Scalars shared by all regions; lower region-specific parameters here once supported.
_BALLOON_WINDKESSEL_NOMINAL_FALLBACK = {
    "signal_decay_s": 0.65,
    "flow_feedback_s2": 0.41,
    "transit_time_s": 0.98,
    "grubb_exponent": 0.32,
    "resting_extraction": 0.4,
    "intravascular_ratio": 0.5,
    "frequency_offset_hz": 40.3,
    "relaxation_rate_per_s": 25.0,
    "echo_time_s": 0.04,
    "resting_blood_volume": 0.04,
}
_bw_nominal_getter = getattr(_cpp, "balloon_windkessel_nominal_params", None)
_BALLOON_WINDKESSEL_NOMINAL = (
    dict(_bw_nominal_getter())
    if _bw_nominal_getter is not None
    else dict(_BALLOON_WINDKESSEL_NOMINAL_FALLBACK)
)


def _complete_window_istep(
    m, dt: float, scope: str = "regional", clock_name: str = "source"
) -> int:
    """Validate that monitor *m*'s period is an exact positive integer multiple of *dt*."""
    ticks = float(m.period) / float(dt)
    if np.isfinite(ticks):
        nearest = round(ticks)
        if (
            1 <= nearest <= np.iinfo(np.int32).max
            and abs(ticks - nearest) <= 8 * np.spacing(float(nearest))
        ):
            return int(nearest)
    raise ValueError(
        f"C++ {scope} {type(m).__name__} period {m.period!r} must be "
        f"commensurate with {clock_name} dt {dt!r} (a positive integer number of ticks)"
    )


def _checked_voi_list(m, n_src_v: int, scope: str) -> list:
    """Validate monitor variables_of_interest before narrowing to C++ int32."""
    voi = getattr(m, "variables_of_interest", None)
    if voi is None:
        return []
    arr = np.asarray(voi)
    if (
        arr.ndim != 1
        or arr.dtype.kind not in "iu"
        or np.any(arr < 0)
        or np.any(arr >= n_src_v)
    ):
        raise ValueError(f"C++ {scope} require valid observed VOI indices")
    return [int(v) for v in arr.tolist()]


def _validate_spatial_mean_complete(
    m, n_space: int, scope: str, *, check_real_dtype: bool = True
) -> np.ndarray:
    """Validate preconfigured finite 2D spatial_mean weights for complete-window SpatialAverage."""
    weights = getattr(m, "spatial_mean", None)
    if check_real_dtype and weights is not None and np.asarray(weights).dtype.kind not in "fiu":
        raise ValueError(
            f"C++ {scope} SpatialAverage requires real spatial_mean weights"
        )
    if weights is not None:
        with np.errstate(over="ignore"):
            weights_arr = np.asarray(weights, dtype=np.float32, order="C")
    else:
        weights_arr = None
    if (
        weights_arr is None
        or weights_arr.ndim != 2
        or not weights_arr.shape[0]
        or weights_arr.shape[1] != n_space
        or not np.isfinite(weights_arr).all()
    ):
        raise ValueError(
            f"C++ {scope} SpatialAverage complete windows require finite "
            "preconfigured spatial_mean weights with one column per source node"
        )
    return weights_arr


def _validate_projection_sensors(m, n_sensors: int):
    """Validate sensor labels/usable masks and return labels array."""
    sensors = getattr(m, "sensors", None)
    if sensors is None:
        return None
    labels = getattr(sensors, "labels", None)
    usable = getattr(sensors, "usable", None)
    if labels is None or np.asarray(labels).shape != (n_sensors,):
        raise ValueError("C++ projection sensor labels must align with gain rows")
    if usable is not None and np.asarray(usable).shape != (n_sensors,):
        raise ValueError("C++ projection usable sensor mask must align with gain rows")
    return labels


def _validate_regional_projection(m, n_src_v: int, n_space: int) -> None:
    """Validate regional EEG/MEG/iEEG monitor operator and sensor metadata."""
    if getattr(m, "obsnoise", None) is not None:
        raise NotImplementedError("C++ EEG/MEG/iEEG require obsnoise=None")
    _checked_voi_list(m, n_src_v, "EEG/MEG/iEEG")

    gain_raw = m._gain if getattr(m, "_gain_is_explicit", False) else None
    gain = np.asarray(gain_raw)
    if (
        gain.dtype.kind not in "fiu"
        or gain.ndim != 2
        or not gain.shape[0]
        or gain.shape[1] != n_space
    ):
        raise ValueError(
            "C++ EEG/MEG/iEEG require a finite preconfigured sensor-by-local-region gain"
        )
    with np.errstate(over="ignore"):
        gain_f32 = np.array(gain, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(gain_f32).all():
        raise ValueError(
            "C++ EEG/MEG/iEEG require a finite preconfigured sensor-by-local-region gain"
        )

    labels = _validate_projection_sensors(m, int(gain_f32.shape[0]))
    if isinstance(m, EEG) and getattr(m, "reference", None):
        if labels is None:
            raise ValueError("C++ EEG reference requires ordered sensor labels")
        if str(m.reference).lower() != "average":
            if np.flatnonzero(np.asarray(labels) == m.reference).size != 1:
                raise ValueError(f"C++ EEG reference {m.reference!r} must name one sensor")


def _arr_digest(values):
    if values is None:
        return None
    arr = np.asarray(values, dtype="<f4", order="C")
    if not arr.size:
        return None
    return arr.shape, hashlib.sha256(arr).hexdigest()


def _extract_projection_ref_vec(m, n_sensors: int):
    rv = getattr(m, "_ref_vec", None)
    if rv is None:
        return None
    rv_mask = getattr(m, "_ref_vec_mask", None)
    if rv_mask is None:
        return np.ascontiguousarray(rv, dtype=np.float32).ravel()
    ref_vec = np.zeros(n_sensors, dtype=np.float32)
    ref_vec[np.asarray(rv_mask, dtype=bool)] = np.asarray(rv, dtype=np.float32)
    return ref_vec


def _projection_companion_identity(m, dt: float, n_src_v: int) -> tuple:
    """Fingerprint a bare Projection companion monitor for snapshot resume verification."""
    istep = (
        max(1, int(round(float(m.period) / float(dt))))
        if getattr(m, "period", None)
        else 1
    )
    voi_raw = getattr(m, "variables_of_interest", None)
    voi_tuple = (
        tuple(range(n_src_v))
        if (voi_raw is None or np.asarray(voi_raw).size == 0)
        else tuple(int(v) for v in np.asarray(voi_raw).ravel())
    )
    gain_arr = np.ascontiguousarray(m.gain, dtype=np.float32)
    ref_vec = _extract_projection_ref_vec(m, gain_arr.shape[0])
    sensors = getattr(m, "sensors", None)
    usable = getattr(sensors, "usable", None) if sensors is not None else None
    usable_id = None
    if usable is not None:
        usable_arr = np.ascontiguousarray(usable, dtype=bool)
        if usable_arr.size:
            usable_id = (usable_arr.shape, hashlib.sha256(usable_arr).hexdigest())
    base_id = (
        istep,
        1,
        float(dt),
        voi_tuple,
        _arr_digest(gain_arr),
        _arr_digest(ref_vec),
    )
    return base_id + (usable_id,) if usable_id is not None else base_id


def _is_stock_v2_monitor(m) -> bool:
    """True when *m* is a stock TVB monitor lowerable directly to ``ir.MonitorSpec``."""
    from tvb.simulator import monitors as tvb_mon

    ir = _cpp.ir
    if isinstance(m, ir.MonitorSpec):
        return True
    stock_types = (
        tvb_mon.BalloonWindkessel,
        tvb_mon.EEG,
        tvb_mon.MEG,
        tvb_mon.iEEG,
        tvb_mon.Projection,
        tvb_mon.BoldRegionROI,
        tvb_mon.Bold,
        tvb_mon.AfferentCouplingTemporalAverage,
        tvb_mon.AfferentCoupling,
        tvb_mon.RawVoi,
        tvb_mon.Raw,
        tvb_mon.SubSample,
        tvb_mon.TemporalAverage,
        tvb_mon.GlobalAverage,
        tvb_mon.SpatialAverage,
    )
    m_cls = type(m)
    base = next((b for b in m_cls.__mro__ if b in stock_types), None)
    if base is None:
        return False
    for meth in ("record", "sample"):
        if getattr(m_cls, meth, None) is not getattr(base, meth, None) or meth in vars(m):
            return False
    return True


def _extract_voi_term_names(model, voi_specs) -> list:
    """Return canonical observed VOI term strings for homogeneous gather checks."""
    ir = _cpp.ir
    svar_names = tuple(str(s) for s in model.state_variables)
    out = []
    for vt in voi_specs:
        if vt.op == ir.VoiOp.Select:
            out.append(svar_names[int(vt.a)])
        elif vt.op == ir.VoiOp.Sum:
            out.append(f"{svar_names[int(vt.a)]}+{svar_names[int(vt.b)]}")
        else:
            out.append(f"{svar_names[int(vt.a)]}-{svar_names[int(vt.b)]}")
    return out


def validate_monitors(monitors, chunk_size) -> None:
    """Validate monitor compatibility with *chunk_size*."""
    from tvb.simulator.monitors import AfferentCoupling, Raw, SubSample

    cs = chunk_size or 1
    for m in (monitors or ()):
        if isinstance(m, SubSample) and cs != 1:
            raise ValueError(
                f"SubSample monitor requires chunk_size=1 (got chunk_size={chunk_size})"
            )
        if isinstance(m, Raw) and not isinstance(m, AfferentCoupling) and cs != 1:
            raise ValueError(
                "Raw monitor requires chunk_size=1; pass chunk_size=1 to run_network()"
            )
