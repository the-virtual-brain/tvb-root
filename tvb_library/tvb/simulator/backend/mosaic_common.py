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

"""Backend-neutral mosaic clock, coupling, monitor and parameter helpers.

Keep compiler imports out of this module: both compiled backends and the
public mosaic Simulator use these Python/NumPy operations.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Optional

import numpy as np

from tvb.simulator.mosaic.network import NetworkSet


@dataclasses.dataclass
class SweepResult:
    """Sweep results, including optional fractional BW and secondary raw/subsample streams.

    ``times`` is the primary / averaged time axis (e.g. ``tavg`` / ``ctavg``, or
    ``bold`` when ``monitor='bold'``). When a secondary ``raw`` or ``subsample``
    stream is retained alongside ``tavg``, ``raw_times_by_subnet`` maps each
    stream key to its exact timestamp vector, and ``raw_times`` carries the
    shared timestamp vector when all retained ``raw`` / ``subsample`` streams
    share the same axis (``None`` when not collected or when multiple streams
    have distinct non-master grids).

    ``bw_global`` and each value of ``bw_local`` are ``(times, data)`` pairs.
    Times are physical midpoint milliseconds; data axes are sweep row, time,
    VOI, node, mode. Multi-source global nodes are canonical; single-source
    global and local nodes retain source order. BW grids are independent of
    the legacy ``times`` field and incomplete periods are not emitted.
    """

    tavg: dict = dataclasses.field(default_factory=dict)
    merged_tavg: np.ndarray = None
    ctavg: dict = dataclasses.field(default_factory=dict)
    times: np.ndarray = None
    sweep_values: np.ndarray = None
    snapshot: Optional[dict] = None
    backend: str = ""
    elapsed: float = 0.0
    raw: Optional[dict] = None
    raw_times: Optional[np.ndarray] = None
    raw_times_by_subnet: Optional[dict] = None
    bold: Optional[dict] = None
    param_keys: Optional[list] = None
    online_features: Optional[dict] = None
    bw_global: Optional[tuple] = None
    bw_local: dict = dataclasses.field(default_factory=dict)
    had_non_finite: Optional[np.ndarray] = None
    stft_token_shape: Optional[tuple] = None
    device_used: Optional[str] = None
    gpu_hybrid_feature_readback: bool = False
    online_feature_windows: Optional[list] = None

    @property
    def elapsed_seconds(self) -> float:
        """Alias for ``elapsed`` matching ``FitResult.elapsed_seconds``."""
        return float(self.elapsed)

    # --- notebook sugar --------------------------------------------------
    def squeezed(self, subnet=None):
        """(sweep, time, svar, node) view for one subnet (or the merged).

        The trailing ``[..., 1]`` lane axis is dropped; ``subnet`` selects a
        named subnet, defaulting to the merged table for multi-subnet nets.
        """
        if subnet is None:
            return np.asarray(self.merged_tavg)[..., 0]
        return np.asarray(self.tavg[subnet])[..., 0]

    def ts(self, svar=0, subnet=None):
        """(sweep, node, time) time series for one state variable.

        Convenience for feeding straight to :func:`features` / feature
        computation: time is moved to the last axis.
        """
        a = self.squeezed(subnet)                      # (sweep, time, svar, node)
        return np.moveaxis(a[:, :, svar, :], 1, -1)    # (sweep, node, time)

    def to_dataframe(self, svar=0, subnet=None, average_time=True):
        """pandas DataFrame, one row per sweep member.

        Columns are the swept parameters then per-node values of ``svar``
        (time-averaged by default, as ``{node}``).  Requires pandas.
        """
        import pandas as pd
        sv = np.asarray(self.sweep_values)
        if sv.ndim == 1:
            sv = sv[:, None]
        n = sv.shape[0]
        keys = self.param_keys or [f"param{i}" for i in range(sv.shape[1])]
        data = {k: sv[:, j] for j, k in enumerate(keys)}
        a = self.squeezed(subnet)              # (sweep, time, svar, node)
        va = a[:, :, svar, :]
        for node in range(va.shape[2]):
            col = va[:, :, node]
            data[str(node)] = col.mean(axis=1) if average_time else col[:, -1]
        return pd.DataFrame(data, index=range(n))

    def features(self, feature_names, svar=0, subnet=None, fs=1.0, **params):
        """Compute data-features over the per-sweep time series.

        Returns a dict ``{feature: ndarray}`` computed over the time axis of
        ``svar`` for every sweep member -- ideal for sweeping a parameter and
        plotting each feature against it.

        Handles both v1 (3D/4D) and v2 ``SweepFeatureOutput`` (4D/5D with
        trailing ``n_modes`` axis) online feature arrays, squeezing a
        trailing singleton mode axis (``n_modes == 1``) while preserving it
        when ``n_modes > 1``.
        """
        _multi_comp_features = frozenset({
            "moments",
            "temporal_moments",
            "spectrum_stats",
            "spectrum_moments",
            "order_stats",
            "fc_summary",
            "fcd_summary",
            "kuramoto_sync",
            "kuramoto",
            "welch_psd",
            "spectral_coherence",
            "coherence",
        })
        out = {}
        remaining = []
        # Fast path: reuse precomputed online/sweep features when available.
        _custom_ext_keys = frozenset({
            "burn_in_ms", "windows_ms", "peak_threshold",
            "peak_min_distance_ms", "sc_tril", "fcd_win_samples",
            "fcd_step_samples", "stft_win_samples", "stft_hop_samples",
            "stft_f_max_hz", "spatial_reduction", "roi_indices",
        })
        custom_ext = _custom_ext_keys.intersection(params)
        if "windows_ms" in custom_ext:
            w_req = params.get("windows_ms")
            if w_req is None:
                if self.online_feature_windows is None:
                    custom_ext = custom_ext - {"windows_ms"}
            elif (
                self.online_feature_windows is not None
                and [tuple(map(float, w)) for w in w_req]
                == [tuple(map(float, w)) for w in self.online_feature_windows]
            ):
                custom_ext = custom_ext - {"windows_ms"}
        has_custom_ext = bool(custom_ext)
        onl_src = None
        if (
            self.online_features is not None
            and not params.get("indices")
            and not has_custom_ext
        ):
            if subnet is not None and subnet in self.online_features:
                onl_src = self.online_features[subnet]
            elif subnet is None and len(self.online_features) == 1:
                onl_src = next(iter(self.online_features.values()))
        order_req = int(params.get("order", 4))
        has_win = bool(self.online_feature_windows)
        has_traces = bool(self.tavg) or (self.merged_tavg is not None)
        for k in feature_names:
            if onl_src is not None and isinstance(k, str) and k in onl_src:
                arr = np.asarray(onl_src[k], dtype=np.float64)
                if k == "spectrum_auc" and has_traces and (
                    params.get("lo") is not None or params.get("hi") is not None
                ):
                    remaining.append(k)
                    continue
                val = self._extract_online_feature(
                    k, arr, svar, has_win, order_req, _multi_comp_features,
                    has_traces=has_traces,
                )
                if val is None:
                    remaining.append(k)
                    continue
                out[k] = val
            elif (
                onl_src is not None
                and not isinstance(k, str)
                and not has_traces
                and k in onl_src
            ):
                arr = np.asarray(onl_src[k], dtype=np.float64)
                out[k] = arr[:, svar, ...]
            else:
                remaining.append(k)
        if not remaining:
            return out

        from tvb.simulator.backend.cpp import features as _feat
        ts = self.ts(svar=svar, subnet=subnet)   # (sweep, node, time)
        str_feats = [k for k in remaining if isinstance(k, str)]
        call_feats = [k for k in remaining if not isinstance(k, str)]
        if str_feats:
            # Batch C++ path over (time, sweep, node)
            ts_t = np.moveaxis(ts, -1, 0)        # (time, sweep, node)
            has_req_win = bool(params.get("windows_ms"))
            for k, val in _feat.compute_features(
                    ts_t, str_feats, fs=fs, **params):
                arr = np.asarray(val, dtype=np.float64)
                if k == "psd_raw" and not has_req_win and arr.ndim >= 2 and arr.shape[0] >= 1:
                    arr = arr[1:]
                out[k] = arr
        for k in call_feats:
            res = np.empty(ts.shape[:2], dtype=np.float64)
            for si in range(ts.shape[0]):
                cur = np.moveaxis(ts[si], -1, 0)     # (time, node)
                res[si] = _feat.compute_feature(cur, k, fs=fs, **params)
            out[k] = res
        return out

    @staticmethod
    def _slice_online_layout(k, category, arr, svar, is_win):
        svar_axis, mode_ndim, plain_ndim, mode_axis, move_axes = (
            _ONLINE_FEATURE_LAYOUTS[(category, is_win)]
        )
        if arr.ndim not in (mode_ndim, plain_ndim):
            raise ValueError(
                f"Unexpected rank {arr.ndim} for {category} online "
                f"feature {k!r} with shape {arr.shape}"
            )
        sub = arr[(slice(None),) * svar_axis + (svar,)]
        if arr.ndim == mode_ndim and sub.shape[mode_axis] == 1:
            sub = np.squeeze(sub, axis=mode_axis)
        return np.moveaxis(sub, *move_axes) if move_axes else sub

    @staticmethod
    def _online_feature_category(k, multi_comp_features) -> str:
        if k in multi_comp_features:
            return "multi"
        return "psd" if k == "psd_raw" else "scalar"

    @staticmethod
    def _valid_moments_feature_shape(arr, is_win: bool, order_req: int) -> bool:
        comp_axis, valid_ranks = (2, (5, 6)) if is_win else (1, (4, 5))
        return arr.ndim in valid_ranks and arr.shape[comp_axis] == order_req + 1

    @classmethod
    def _extract_online_feature(
        cls, k, arr, svar, has_win, order_req, multi_comp_features, has_traces=False
    ):
        category = cls._online_feature_category(k, multi_comp_features)
        is_win = bool(has_win) or arr.ndim == (6 if category != "scalar" else 5)
        if k in ("moments", "spectrum_moments"):
            if not cls._valid_moments_feature_shape(arr, is_win, order_req):
                return None
        if k == "stft_tokens":
            if has_traces and int(svar) != 0:
                return None
            return np.moveaxis(arr, 1, 0) if (has_win and arr.ndim >= 4) else arr
        return cls._slice_online_layout(k, category, arr, svar, is_win)


_ONLINE_FEATURE_LAYOUTS: dict = {
    ("multi", True): (3, 6, 5, -1, ((1, 2), (0, 1))),
    ("multi", False): (2, 5, 4, -1, (1, 0)),
    ("psd", True): (2, 6, 5, -2, (1, 0)),
    ("psd", False): (1, 5, 4, -2, None),
    ("scalar", True): (2, 5, 4, -1, (1, 0)),
    ("scalar", False): (1, 4, 3, -1, None),
}


_CFUN_PARAM_ATTRS: dict = {
    "Linear":            [("a", 0), ("b", 1)],
    "Scaling":           [("a", 0)],
    "Sigmoidal":         [("a", 0), ("sigma", 1), ("midpoint", 2),
                          ("cmin", 3), ("cmax", 4)],
    "SigmoidalJansenRit":[("a", 0), ("e0", 1), ("r", 2), ("v0", 3),
                          ("cmin", 4), ("cmax", 5), ("midpoint", 6)],
    "Kuramoto":          [("a", 0), ("inv_N", 1)],
    "Difference":        [("a", 0)],
    "HyperbolicTangent": [("a", 0), ("midpoint", 1), ("sigma", 2),
                          ("b", 3)],
    "PreSigmoidal":      [("H", 0), ("Q", 1), ("G", 2), ("P", 3), ("theta", 4)],
}

_CFUN_ATTR_TO_IDX: dict = {}
for _cls, _attrs in _CFUN_PARAM_ATTRS.items():
    for _attr, _idx in _attrs:
        _CFUN_ATTR_TO_IDX[(_cls, _attr)] = _idx

_NAMED_PARAM_ALIASES: dict = {
    "coupling_scale": {"attr": "a", "idx": 0},
    "scale":         {"attr": "a", "idx": 0},
    "coupling_a":    {"attr": "a", "idx": 0},
    "coupling_b":    {"attr": "b", "idx": 1},
    "sigma":         {"attr": "sigma", "idx": 1},
    "midpoint":      {"attr": "midpoint", "idx": 2},
}


def _is_classic_simulator(obj) -> bool:
    """Return True if *obj* is a classic ``tvb.simulator.simulator.Simulator``."""
    try:
        from tvb.simulator.simulator import Simulator as ClassicSimulator
    except Exception:
        return False
    return isinstance(obj, ClassicSimulator)


def _is_mosaic_simulator(obj) -> bool:
    """Return True if *obj* is a ``tvb.simulator.mosaic.simulator.Simulator``."""
    try:
        from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
    except Exception:
        return False
    return isinstance(obj, MosaicSimulator)


def _resolve_sweep_steps(
    dt0,
    *,
    nstep=None,
    n_steps=None,
    simulation_length=None,
    default_nstep: Optional[int] = None,
    min_steps: int = 1,
) -> int:
    """Resolve mutually-exclusive ``nstep`` / ``n_steps`` / ``simulation_length`` arguments."""
    import math

    given = [
        name
        for name, val in (
            ("nstep", nstep),
            ("n_steps", n_steps),
            ("simulation_length", simulation_length),
        )
        if val is not None
    ]
    if len(given) > 1:
        raise ValueError(
            f"Specify at most one of nstep, n_steps, or simulation_length; got {given}."
        )
    if n_steps is not None:
        if isinstance(n_steps, (bool, np.bool_)) or not isinstance(
            n_steps, (int, np.integer)
        ):
            raise TypeError(
                f"Incorrect type for n_steps: {type(n_steps)}, expected integer"
            )
        resolved = int(n_steps)
        if resolved < min_steps:
            raise ValueError(f"n_steps must be >= {min_steps}, got {resolved}")
        return resolved
    if nstep is not None:
        if isinstance(nstep, (bool, np.bool_)) or not isinstance(
            nstep, (int, np.integer)
        ):
            msg = (
                "nstep must be a positive integer"
                if min_steps >= 1
                else "nstep must be an integer"
            )
            raise ValueError(msg)
        resolved = int(nstep)
        if resolved < min_steps:
            if min_steps == 1:
                raise ValueError(f"nstep must be a positive integer, got {resolved}")
            raise ValueError(f"nstep must be >= {min_steps}, got {resolved}")
        return resolved
    if simulation_length is not None:
        if isinstance(simulation_length, (bool, np.bool_)):
            raise ValueError("simulation_length must be a finite positive number")
        try:
            sim_len = float(simulation_length)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"simulation_length must be numeric, got {simulation_length!r}"
            ) from exc
        if not np.isfinite(sim_len) or (
            sim_len <= 0.0 if min_steps >= 1 else sim_len < 0.0
        ):
            cmp_str = "> 0" if min_steps >= 1 else ">= 0"
            raise ValueError(
                f"simulation_length must be finite and {cmp_str}, got {sim_len}"
            )
        dt_val = float(dt0() if callable(dt0) else dt0)
        if not np.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(
                f"dt0 must be positive to resolve simulation_length, got {dt_val}"
            )
        return int(math.ceil(sim_len / dt_val))
    if default_nstep is not None:
        return int(default_nstep)
    raise ValueError("Specify one of nstep, n_steps, or simulation_length.")



def _compute_chunk_size(monitors, dt):
    """Compute the optimal chunk_size from monitor periods.

    For each monitor with a period, the number of integration steps per sample
    is ``istep = round(period / dt)``.  The chunk_size must divide evenly into
    every monitor's istep so that temporal averages align with sampling periods.

    Returns the GCD of all monitor isteps unless a Raw/RawVoi or SubSample
    monitor requires a single-step chunk. AfferentCoupling has no such
    restriction. Returns 1 when no monitors have a meaningful period.

    Parameters
    ----------
    monitors : list
        TVB monitor instances.
    dt : float
        Integration time step.

    Returns
    -------
    int
        The computed chunk_size.
    """
    import math
    from tvb.simulator.monitors import AfferentCoupling, Raw, SubSample

    isteps = []
    for m in monitors:
        if isinstance(m, SubSample) or (
            isinstance(m, Raw) and not isinstance(m, AfferentCoupling)
        ):
            return 1
        # Base AfferentCoupling has no period constraint.
        # AfferentCouplingTemporalAverage (subclass) HAS a period, so check it first.
        from tvb.simulator.monitors import AfferentCouplingTemporalAverage
        if isinstance(m, AfferentCouplingTemporalAverage):
            if hasattr(m, 'period') and m.period is not None:
                istep = max(1, int(round(float(m.period) / dt)))
                isteps.append(istep)
            continue
        if isinstance(m, AfferentCoupling):
            continue
        if hasattr(m, 'period') and m.period is not None:
            istep = max(1, int(round(float(m.period) / dt)))
            isteps.append(istep)
    if not isteps:
        return 1
    result = isteps[0]
    for s in isteps[1:]:
        result = math.gcd(result, s)
    return max(1, result)


def _aggregate_chunks_to_period(times, data, period, dt, chunk_size):
    """Aggregate per-chunk data into period-sized windows.

    When chunk_size < monitor period (in steps), the compiled kernel produces more chunks
    than monitor samples. This function groups consecutive chunks into windows
    of `istep / chunk_size` chunks each, averages each window, and returns
    the downsampled result with midpoint times.

    Parameters
    ----------
    times : ndarray (n_chunks,)
        Per-chunk midpoint times.
    data : ndarray (n_chunks, ...)
        Per-chunk averaged data.
    period : float
        Monitor sampling period in ms.
    dt : float
        Integration time step in ms.
    chunk_size : int
        Number of integration steps per chunk.

    Returns
    -------
    new_times : ndarray (n_samples,)
    new_data : ndarray (n_samples, ...)
    """
    istep = max(1, int(round(period / dt)))
    chunks_per_period = max(1, istep // chunk_size)
    n_chunks = len(times)
    n_periods = n_chunks // chunks_per_period
    if n_periods == 0:
        return (
            np.array([], dtype=np.float64),
            np.empty((0, *data.shape[1:]), dtype=data.dtype),
        )
    # Reshape and average over chunks_per_period
    truncated = n_periods * chunks_per_period
    reshaped = data[:truncated].reshape(n_periods, chunks_per_period, *data.shape[1:])
    avg_data = reshaped.mean(axis=1)
    # Preserve start offset (e.g. on resume()) by averaging chunk timestamps per period
    times_arr = np.asarray(times[:truncated], dtype=np.float64)
    new_times = times_arr.reshape(n_periods, chunks_per_period).mean(axis=1).astype(np.float64)
    return new_times, avg_data


def _aggregate_raw_outputs(raw_outputs, chunk_size):
    """Restore the requested chunk view after a per-step BOLD run."""
    if chunk_size == 1:
        return raw_outputs
    aggregated = []
    for times, data, ctavg in raw_outputs:
        slices = [slice(start, min(start + chunk_size, len(times)))
                  for start in range(0, len(times), chunk_size)]
        aggregated.append((
            np.asarray([(times[part.start] + times[part.stop - 1]) * 0.5
                        for part in slices]),
            np.stack([data[part].mean(axis=0) for part in slices]),
            np.stack([ctavg[part].mean(axis=0) for part in slices]),
        ))
    return aggregated


def _copy_monitor_states(states):
    """Copy configured monitor runtimes without losing transient TVB fields."""
    if states is None:
        return None
    copied = {}
    for key, runtime in states.items():
        monitor = copy.copy(runtime["monitor"])
        for name, value in vars(runtime["monitor"]).items():
            setattr(monitor, name, value.copy() if isinstance(value, np.ndarray) else value)
        # R4-M4: Strip non-picklable identity weakrefs from portable snapshot copies.
        entry = {k: v for k, v in runtime.items() if k != "source_ref"}
        copied[key] = {**entry, "monitor": monitor, "from_snapshot": True}
    return copied


def _hrf_kernel_sig(k_obj):
    """Return an immutable value signature for a Bold HRF kernel (R5-M4 / R6-M1)."""
    if k_obj is None:
        return (None, None, ())
    p_raw = getattr(k_obj, "parameters", None) or {}
    p_sig = tuple(
        sorted(
            (
                str(kp),
                tuple(
                    float(x)
                    for x in np.asarray(kv, dtype=np.float64).ravel()
                ),
            )
            for kp, kv in p_raw.items()
        )
    )
    return (type(k_obj), getattr(k_obj, "equation", None), p_sig)


def _validate_host_monitor_snapshot_compat(
    monitors,
    saved_states: Optional[dict],
    n_voi_list,
    n_nodes_list,
    n_modes_list,
    *,
    py_global_indices=None,
    n_cvar_list=None,
    ctavg_modes_list=None,
) -> None:
    """Preflight-validate saved host Bold/TemporalAverage snapshots before stepping (R6-M1 / R8-M2 / R8-M3)."""
    monitors = list(monitors) if monitors else []
    if not monitors and not saved_states:
        return
    from tvb.simulator.monitors import (
        AfferentCouplingTemporalAverage,
        Bold,
        TemporalAverage,
    )

    saved_states = saved_states or {}
    n_sn = len(n_voi_list)
    py_set = (
        set(range(len(monitors)))
        if py_global_indices is None
        else set(py_global_indices)
    )

    saved_bold_mis = {
        k[1]
        for k in saved_states
        if isinstance(k, tuple) and len(k) >= 2 and k[0] == "bold"
    }
    req_bold_mis = {
        mi
        for mi in py_set
        if 0 <= mi < len(monitors) and isinstance(monitors[mi], Bold)
    }
    if req_bold_mis != saved_bold_mis:
        raise ValueError(
            "Incompatible snapshot host Bold monitor state "
            "(requested Bold monitors do not match snapshot)"
        )

    saved_ta_mis = {
        k[1]
        for k in saved_states
        if isinstance(k, tuple) and len(k) >= 2 and k[0] == "temporal_average"
    }
    req_ta_mis = {
        mi
        for mi in py_set
        if 0 <= mi < len(monitors) and isinstance(monitors[mi], TemporalAverage)
    }
    if (saved_ta_mis or req_ta_mis) and req_ta_mis != saved_ta_mis:
        raise ValueError(
            "Incompatible snapshot host TemporalAverage monitor state "
            "(requested TemporalAverage monitors do not match snapshot)"
        )

    for mi in sorted(req_bold_mis):
        m = monitors[mi]
        cur_hrf_sig = _hrf_kernel_sig(getattr(m, "hrf_kernel", None))
        for si in range(n_sn):
            runtime = saved_states.get(("bold", mi, si))
            if runtime is None:
                raise ValueError(
                    "Incompatible snapshot host Bold monitor state (missing saved state)"
                )
            prev_b = runtime["monitor"]
            src_n_voi = int(n_voi_list[si])
            voi_raw = getattr(m, "variables_of_interest", None)
            exp_voi = (
                np.arange(src_n_voi, dtype=int)
                if (voi_raw is None or np.asarray(voi_raw).size == 0)
                else np.asarray(voi_raw, dtype=int).ravel()
            )
            if np.any(exp_voi < 0) or np.any(exp_voi >= src_n_voi):
                raise ValueError(
                    "Incompatible snapshot host Bold monitor state "
                    "(variables_of_interest out of range)"
                )
            prev_voi = np.asarray(getattr(prev_b, "voi", ()), dtype=int).ravel()
            prev_hrf_sig = runtime.get("hrf_sig")
            if prev_hrf_sig is None:
                prev_hrf_sig = _hrf_kernel_sig(getattr(prev_b, "hrf_kernel", None))
            compat = (
                type(prev_b) is type(m)
                and abs(float(getattr(prev_b, "period", -1.0)) - float(m.period)) <= 1e-9
                and abs(float(getattr(prev_b, "hrf_length", -1.0)) - float(m.hrf_length)) <= 1e-9
                and np.array_equal(prev_voi, exp_voi)
                and prev_hrf_sig == cur_hrf_sig
                and getattr(prev_b, "_stock", None) is not None
                and tuple(prev_b._stock.shape[1:])
                == (len(exp_voi), int(n_nodes_list[si]), int(n_modes_list[si]))
            )
            if not compat:
                raise ValueError(
                    "Incompatible snapshot host Bold monitor state "
                    "(period, hrf_length, variables_of_interest, hrf_kernel, or stock shape mismatch)"
                )

    for mi in sorted(req_ta_mis):
        m = monitors[mi]
        is_acta = isinstance(m, AfferentCouplingTemporalAverage)
        req_stream = "ctavg" if is_acta else "state"
        for si in range(n_sn):
            runtime = saved_states.get(("temporal_average", mi, si))
            if runtime is None:
                raise ValueError(
                    "Incompatible snapshot host TemporalAverage monitor state"
                )
            prev_ta = runtime["monitor"]
            prev_stream = runtime.get(
                "source_stream",
                "ctavg" if isinstance(prev_ta, AfferentCouplingTemporalAverage) else "state",
            )
            src_n_voi = (
                int(n_cvar_list[si])
                if (is_acta and n_cvar_list is not None)
                else int(n_voi_list[si])
            )
            eff_n_modes = (
                int(ctavg_modes_list[si])
                if (is_acta and ctavg_modes_list is not None)
                else int(n_modes_list[si])
            )
            voi_raw = getattr(m, "variables_of_interest", None)
            exp_voi_ta = (
                np.arange(src_n_voi, dtype=int)
                if (voi_raw is None or np.asarray(voi_raw).size == 0)
                else np.asarray(voi_raw, dtype=int).ravel()
            )
            if np.any(exp_voi_ta < 0) or np.any(exp_voi_ta >= src_n_voi):
                raise ValueError(
                    "Incompatible snapshot host TemporalAverage monitor state"
                )
            prev_voi_ta = np.asarray(getattr(prev_ta, "voi", ()), dtype=int).ravel()
            compat_ta = (
                type(prev_ta) is type(m)
                and prev_stream == req_stream
                and abs(float(getattr(prev_ta, "period", -1.0)) - float(m.period)) <= 1e-9
                and np.array_equal(prev_voi_ta, exp_voi_ta)
                and getattr(prev_ta, "_stock", None) is not None
                and tuple(prev_ta._stock.shape[1:])
                == (len(exp_voi_ta), int(n_nodes_list[si]), eff_n_modes)
            )
            if not compat_ta:
                raise ValueError(
                    "Incompatible snapshot host TemporalAverage monitor state"
                )


def _select_voi(arr: np.ndarray, m) -> np.ndarray:
    """Slice axis 1 of ``arr`` by ``m.variables_of_interest`` when non-empty."""
    voi_raw = getattr(m, "variables_of_interest", None)
    if voi_raw is not None and np.asarray(voi_raw).size > 0:
        return arr[:, np.asarray(voi_raw, dtype=np.intp).ravel(), ...]
    return arr


def _apply_eeg_reference(out: np.ndarray, monitor) -> np.ndarray:
    """Subtract EEG reference signal from projected sensor data when configured."""
    ref_vec = getattr(monitor, "_ref_vec", None) if monitor is not None else None
    if ref_vec is None:
        return out
    from tvb.simulator.monitors import EEG

    if not isinstance(monitor, EEG):
        return out
    ref_arr = np.asarray(ref_vec, dtype=out.dtype).ravel()
    mask = getattr(monitor, "_ref_vec_mask", None)
    ref_sub = out
    if mask is not None:
        mask_b = np.asarray(mask, dtype=bool)
        if mask_b.shape == (out.shape[2],) and ref_arr.size == int(np.count_nonzero(mask_b)):
            ref_sub = out[:, :, mask_b, :]
    if ref_arr.size == ref_sub.shape[2]:
        ref_val = np.einsum("i,tkiw->tkw", ref_arr, ref_sub)
        return out - ref_val[:, :, np.newaxis, :]
    return out


def _project_gain(gain: np.ndarray, data_sel: np.ndarray, is_wide: bool, monitor=None) -> np.ndarray:
    """Apply 2D sensor gain to ``(T, V, S, ...)`` while preserving wide sweep lanes."""
    gain_arr = np.asarray(gain, dtype=data_sel.dtype)
    if not is_wide:
        data_2d = data_sel.sum(axis=-1)
        out = np.einsum("ij,tkj->tki", gain_arr, data_2d)[..., np.newaxis]
    else:
        if data_sel.ndim == 5:
            data_sel = data_sel.sum(axis=-2)
        out = np.einsum("ij,tkjw->tkiw", gain_arr, data_sel)
    return _apply_eeg_reference(out, monitor)


def _maybe_aggregate_to_period(times, data, monitor, dt: float, chunk_size: int):
    """Downsample ``(times, data)`` into monitor-period windows when ``chunk_size < istep``."""
    period = getattr(monitor, "period", None)
    if chunk_size > 0 and period:
        istep = max(1, int(round(float(period) / dt)))
        if chunk_size < istep:
            return _aggregate_chunks_to_period(
                times, data, float(period), dt, chunk_size
            )
    return times, data


def _apply_monitors(
    raw_outputs: list,
    monitors: list,
    dt: float,
    chunk_size: int = 1,
    monitor_data: Optional[dict] = None,
    subnet_infos: Optional[list] = None,
    bold_states: Optional[dict] = None,
    bold_raw_outputs: Optional[list] = None,
    temporal_raw_outputs: Optional[list] = None,
    kernel_streams: Optional[dict] = None,
    step1_raw_outputs: Optional[list] = None,
    step_offset: int = 0,
    is_wide: bool = False,
) -> list:
    """Transform per-subnet (times, data, ctavg) tuples into monitor-dispatched output.

    Parameters
    ----------
    raw_outputs : list of (times, data, ctavg)
        One tuple per subnetwork, as returned by the compiled kernel.
    monitors : list of Monitor instances
        Each monitor determines which view / transform of the raw data to return.
    dt : float
        Integration time step (ms).
    kernel_streams : dict, optional
        ``{monitor_index: [(times, data), ... per subnet]}`` produced by the
        C++ kernel monitor engines (Bold HRF convolution, Raw/SubSample
        collection).  When present for a monitor, the kernel stream is used
        directly; otherwise this pure-Python path remains the reference
        implementation every backend shares.

    Returns
    -------
    list[list[tuple[ndarray, ndarray]]]
        Outer list indexed by monitor, inner list by subnetwork.
        Each element is (times, data).
    """
    from tvb.simulator.monitors import (
        TemporalAverage,
        Raw,
        SubSample,
        GlobalAverage,
        AfferentCoupling,
        AfferentCouplingTemporalAverage,
        SpatialAverage,
        Projection,
        Bold,
    )

    # Cache merge check — invariant for the entire call
    should_merge = bool(subnet_infos) and _can_merge_subnets(subnet_infos)

    for m in monitors:
        if isinstance(m, Raw):
            pass
        elif isinstance(
            m,
            (TemporalAverage, SubSample, GlobalAverage, AfferentCoupling,
             SpatialAverage),
        ):
            pass
        elif isinstance(m, Projection):
            if not hasattr(m, '_gain') or m._gain is None:
                raise ValueError(
                    f"Projection monitor {type(m).__name__} has no gain matrix "
                    "configured. Set the gain matrix before running (e.g. via "
                    "config_for_sim or by setting m._gain directly)."
                )
            # R4-M3: Host fallback only computes gain projection + windowing;
            # never silently drop configured obsnoise.
            if getattr(m, "obsnoise", None) is not None:
                raise NotImplementedError(
                    f"Host fallback for {type(m).__name__} does not support obsnoise; "
                    "use native kernel monitors (enable_kernel_monitors=True) or set obsnoise=None."
                )
        elif isinstance(m, Bold):
            # Bold: ensure dt and istep are set (used by stock allocation)
            if not hasattr(m, 'istep') or m.istep is None:
                m.dt = dt
                m._config_dt(dt)
        else:
            raise NotImplementedError(
                f"Monitor {type(m).__name__} is not yet supported by the compiled mosaic backend. "
                "Supported: TemporalAverage, Raw, SubSample, GlobalAverage, "
                "AfferentCoupling, SpatialAverage, Projection (EEG/MEG/iEEG), Bold."
            )

    # Extract pre-computed kernel monitor data if available
    spatial_per_sn = monitor_data.get('spatial', []) if monitor_data else []
    proj_per_sn = monitor_data.get('proj', []) if monitor_data else []

    results: list = []
    for monitor_index, m in enumerate(monitors):
        per_subnet: list = []
        for si, (times, data, ctavg) in enumerate(raw_outputs):
            if isinstance(m, AfferentCoupling) and not isinstance(
                m, AfferentCouplingTemporalAverage
            ):
                per_subnet.append((times, _select_voi(ctavg, m)))
            elif isinstance(m, Projection):
                if should_merge:
                    # In merged mode, each subnet has fewer nodes than the
                    # full gain matrix. Defer projection to the merge step,
                    # which operates on connectome-ordered data.
                    per_subnet.append((times, data))
                else:
                    # Non-merged: project this subnet's data
                    use_step1 = (
                        step1_raw_outputs is not None
                        and getattr(m, "period", None)
                        and si < len(step1_raw_outputs)
                    )
                    if si < len(proj_per_sn) and proj_per_sn[si].ndim == 4 and proj_per_sn[si].shape[1] > 0:
                        proj_times, proj_data, eff_cs = times, proj_per_sn[si], chunk_size
                    else:
                        src_t, src_d = (
                            (step1_raw_outputs[si][0], step1_raw_outputs[si][1])
                            if use_step1
                            else (times, data)
                        )
                        eff_cs = 1 if use_step1 else chunk_size
                        data_sel = _select_voi(src_d, m)
                        proj_times, proj_data = src_t, _project_gain(m.gain, data_sel, is_wide, monitor=m)
                    # Aggregate to exact complete monitor periods (M-04)
                    if eff_cs > 0 and getattr(m, 'period', None):
                        istep = max(1, int(round(float(m.period) / dt)))
                        if eff_cs < istep or (use_step1 and istep >= 1):
                            t, d = _aggregate_chunks_to_period(proj_times, proj_data, float(m.period), dt, eff_cs)
                            per_subnet.append((t, d))
                            continue
                    per_subnet.append((proj_times, proj_data))
            elif isinstance(m, GlobalAverage):
                # In merged mode, defer averaging until after merge
                if should_merge:
                    per_subnet.append((times, _select_voi(data, m)))
                else:
                    ga_data = _select_voi(data, m).mean(axis=2, keepdims=True)
                    per_subnet.append(
                        _maybe_aggregate_to_period(times, ga_data, m, dt, chunk_size)
                    )
            elif isinstance(m, Bold):
                # Kernel engine stream (C++ side convolution) when available
                if kernel_streams and monitor_index in kernel_streams:
                    per_subnet.append(kernel_streams[monitor_index][si])
                    continue
                # Keep the mutable HRF stocks outside the topology-specific
                # compiled kernel and drive TVB's monitor with every state.
                import weakref as _weakref

                if bold_raw_outputs is not None:
                    _, data, _ = bold_raw_outputs[si]
                orig_extra_shape = data.shape[3:]
                if data.ndim == 5:
                    data_4d = data.reshape(
                        data.shape[0],
                        data.shape[1],
                        data.shape[2],
                        data.shape[3] * data.shape[4],
                    )
                else:
                    data_4d = data
                state_key = ("bold", monitor_index, si)
                runtime = bold_states.get(state_key) if bold_states is not None else None
                from_snap = bool(runtime.get("from_snapshot", False)) if runtime is not None else False
                if runtime is not None and not from_snap:
                    sref = runtime.get("source_ref")
                    if sref is not None and sref() is not m:
                        runtime = None
                cur_hrf_sig = _hrf_kernel_sig(getattr(m, "hrf_kernel", None))
                if runtime is not None:
                    # R4-M4 / R5-M4 / R8-M2: Verify full host Bold compatibility:
                    # monitor class, period, hrf_length, exact ordered VOIs,
                    # immutable HRF kernel signature, and stock shape.
                    prev_b = runtime["monitor"]
                    exp_voi = (
                        np.arange(data_4d.shape[1], dtype=int)
                        if (m.variables_of_interest is None or m.variables_of_interest.size == 0)
                        else np.asarray(m.variables_of_interest, dtype=int).ravel()
                    )
                    prev_voi = np.asarray(getattr(prev_b, "voi", ()), dtype=int).ravel()
                    prev_hrf_sig = runtime.get("hrf_sig")
                    if prev_hrf_sig is None:
                        prev_hrf_sig = _hrf_kernel_sig(getattr(prev_b, "hrf_kernel", None))

                    compat = (
                        type(prev_b) is type(m)
                        and abs(float(getattr(prev_b, "period", -1.0)) - float(m.period)) <= 1e-9
                        and abs(float(getattr(prev_b, "hrf_length", -1.0)) - float(m.hrf_length)) <= 1e-9
                        and np.array_equal(prev_voi, exp_voi)
                        and prev_hrf_sig == cur_hrf_sig
                        and getattr(prev_b, "_stock", None) is not None
                        and tuple(prev_b._stock.shape[1:]) == (len(exp_voi), data_4d.shape[2], data_4d.shape[3])
                    )
                    if not compat:
                        if from_snap:
                            raise ValueError(
                                "Incompatible snapshot host Bold monitor state "
                                "(period, hrf_length, variables_of_interest, hrf_kernel, or stock shape mismatch)"
                            )
                        runtime = None
                if runtime is None:
                    bold = copy.deepcopy(m)
                    if getattr(bold, "hrf_kernel", None) is not None and getattr(bold.hrf_kernel, "parameters", None) is not None:
                        bold.hrf_kernel.parameters = copy.deepcopy(bold.hrf_kernel.parameters)
                    bold._config_dt(dt)
                    if bold.variables_of_interest is None or bold.variables_of_interest.size == 0:
                        bold.voi = np.arange(data_4d.shape[1], dtype=int)
                    else:
                        bold.voi = np.asarray(bold.variables_of_interest, dtype=int)
                    bold.compute_hrf()
                    bold._config_stock(
                        num_vars=len(bold.voi),
                        num_nodes=data_4d.shape[2],
                        num_modes=data_4d.shape[3],
                    )
                    try:
                        m_ref = _weakref.ref(m)
                    except TypeError:
                        m_ref = None
                    runtime = {
                        "monitor": bold,
                        "step": 0,
                        "source_ref": m_ref,
                        "from_snapshot": False,
                        "hrf_sig": cur_hrf_sig,
                        "monitor_cls": type(m).__name__,
                    }
                    if bold_states is not None:
                        bold_states[state_key] = runtime
                else:
                    bold = runtime["monitor"]
                    runtime["from_snapshot"] = False
                    try:
                        runtime["source_ref"] = _weakref.ref(m)
                    except TypeError:
                        pass

                samples = [
                    sample
                    for step, state in enumerate(data_4d, start=runtime["step"] + 1)
                    if (sample := bold.sample(step, state)) is not None
                ]
                runtime["step"] += len(data_4d)
                if samples:
                    out_d = np.stack([sample[1] for sample in samples])
                    if data.ndim == 5:
                        out_d = out_d.reshape(
                            out_d.shape[0],
                            len(bold.voi),
                            data.shape[2],
                            *orig_extra_shape,
                        )
                    per_subnet.append((
                        np.asarray([sample[0] for sample in samples]),
                        out_d,
                    ))
                else:
                    per_subnet.append((
                        np.array([], dtype=np.float64),
                        np.empty(
                            (0, len(bold.voi), data.shape[2], *orig_extra_shape),
                            dtype=np.float64,
                        ),
                    ))
            elif isinstance(m, SpatialAverage):
                # In merged mode, spatial_mean covers all connectome nodes,
                # so per-subnet kernel spatial is wrong. Use merged data instead.
                data_sel = _select_voi(data, m)
                spatial_mean = getattr(m, "spatial_mean", None)
                if should_merge and spatial_mean is not None:
                    # Defer: store VOI-selected raw data, compute spatial after merge
                    per_subnet.append((times, data_sel))
                else:
                    # Use kernel-precomputed if available
                    if si < len(spatial_per_sn) and spatial_per_sn[si].ndim == 4 and spatial_per_sn[si].shape[2] > 0:
                        sa_data = spatial_per_sn[si]
                    elif spatial_mean is not None:
                        sa_data = np.einsum('ij,tkj...->tki...', spatial_mean, data_sel)
                    else:
                        sa_data = data_sel
                    # Aggregate chunks to match monitor period
                    per_subnet.append(
                        _maybe_aggregate_to_period(times, sa_data, m, dt, chunk_size)
                    )
            elif isinstance(m, SubSample):
                if kernel_streams and monitor_index in kernel_streams:
                    per_subnet.append(kernel_streams[monitor_index][si])
                    continue
                data_sel = _select_voi(data, m)
                period = float(m.period)
                istep = max(1, int(round(period / dt)))
                # Step-based selection (1-indexed) to match Python monitor semantics
                # chunk i corresponds to step (offset + i + 1)
                n_chunks = len(times)
                step_numbers = np.arange(
                    int(step_offset) + 1, int(step_offset) + n_chunks + 1
                )
                mask = step_numbers % istep == 0
                if np.any(mask):
                    per_subnet.append((times[mask], data_sel[mask]))
                else:
                    per_subnet.append((
                        np.array([], dtype=times.dtype),
                        np.empty((0,) + data_sel.shape[1:], dtype=data_sel.dtype),
                    ))
            elif isinstance(m, TemporalAverage):
                if temporal_raw_outputs is None:
                    src_arr = ctavg if isinstance(m, AfferentCouplingTemporalAverage) else data
                    sel = _select_voi(src_arr, m)
                    per_subnet.append(
                        _maybe_aggregate_to_period(times, sel, m, dt, chunk_size)
                    )
                    continue
                import weakref as _weakref

                _, sample_data, sample_ctavg = temporal_raw_outputs[si]
                if isinstance(m, AfferentCouplingTemporalAverage):
                    sample_data = sample_ctavg
                orig_extra_shape = sample_data.shape[3:]
                if sample_data.ndim == 5:
                    sample_data_4d = sample_data.reshape(
                        sample_data.shape[0],
                        sample_data.shape[1],
                        sample_data.shape[2],
                        sample_data.shape[3] * sample_data.shape[4],
                    )
                else:
                    sample_data_4d = sample_data
                state_key = ("temporal_average", monitor_index, si)
                runtime = bold_states.get(state_key) if bold_states is not None else None
                from_snap_ta = bool(runtime.get("from_snapshot", False)) if runtime is not None else False
                if runtime is not None and not from_snap_ta:
                    sref = runtime.get("source_ref")
                    if sref is not None and sref() is not m:
                        runtime = None
                is_acta_m = isinstance(m, AfferentCouplingTemporalAverage)
                req_stream = "ctavg" if is_acta_m else "state"
                voi_raw = getattr(m, "variables_of_interest", None)
                exp_voi_ta = (
                    np.arange(sample_data_4d.shape[1], dtype=int)
                    if (voi_raw is None or np.asarray(voi_raw).size == 0)
                    else np.asarray(voi_raw, dtype=int).ravel()
                )
                if runtime is not None:
                    prev_ta = runtime["monitor"]
                    prev_stream = runtime.get(
                        "source_stream",
                        "ctavg" if isinstance(prev_ta, AfferentCouplingTemporalAverage) else "state",
                    )
                    prev_voi_ta = np.asarray(getattr(prev_ta, "voi", ()), dtype=int).ravel()
                    compat_ta = (
                        type(prev_ta) is type(m)
                        and prev_stream == req_stream
                        and abs(float(getattr(prev_ta, "period", -1.0)) - float(m.period)) <= 1e-9
                        and np.array_equal(prev_voi_ta, exp_voi_ta)
                        and getattr(prev_ta, "_stock", None) is not None
                        and tuple(prev_ta._stock.shape[1:])
                        == (len(exp_voi_ta), sample_data_4d.shape[2], sample_data_4d.shape[3])
                    )
                    if not compat_ta:
                        if from_snap_ta:
                            raise ValueError(
                                "Incompatible snapshot host TemporalAverage monitor state"
                            )
                        runtime = None
                if runtime is None:
                    temporal_average = copy.deepcopy(m)
                    temporal_average._config_dt(dt)
                    temporal_average.voi = exp_voi_ta
                    temporal_average._config_stock(
                        len(temporal_average.voi),
                        sample_data_4d.shape[2],
                        sample_data_4d.shape[3],
                    )
                    try:
                        m_ref = _weakref.ref(m)
                    except TypeError:
                        m_ref = None
                    runtime = {
                        "monitor": temporal_average,
                        "step": 0,
                        "source_ref": m_ref,
                        "from_snapshot": False,
                        "monitor_cls": type(m).__name__,
                        "source_stream": req_stream,
                    }
                    if bold_states is not None:
                        bold_states[state_key] = runtime
                else:
                    temporal_average = runtime["monitor"]
                    runtime["from_snapshot"] = False
                    try:
                        runtime["source_ref"] = _weakref.ref(m)
                    except TypeError:
                        pass
                samples = [
                    sample
                    for step, state in enumerate(
                        sample_data_4d, start=runtime["step"] + 1
                    )
                    if (sample := temporal_average.sample(step, state)) is not None
                ]
                runtime["step"] += len(sample_data_4d)
                if samples:
                    out_d = np.stack([sample[1] for sample in samples])
                    if sample_data.ndim == 5:
                        out_d = out_d.reshape(
                            out_d.shape[0],
                            len(temporal_average.voi),
                            sample_data.shape[2],
                            *orig_extra_shape,
                        )
                    per_subnet.append((
                        np.asarray([sample[0] for sample in samples]),
                        out_d,
                    ))
                else:
                    per_subnet.append((
                        np.array([], dtype=np.float64),
                        np.empty(
                            (0, len(temporal_average.voi), sample_data.shape[2], *orig_extra_shape),
                            dtype=np.float64,
                        ),
                    ))
            elif isinstance(m, Raw):
                if kernel_streams and monitor_index in kernel_streams:
                    per_subnet.append(kernel_streams[monitor_index][si])
                    continue
                per_subnet.append((times, _select_voi(data, m)))
            else:
                raise NotImplementedError(
                    f"Monitor {type(m).__name__} is not yet supported by the compiled mosaic backend. "
                    "Supported: TemporalAverage, Raw, SubSample, GlobalAverage, "
                    "AfferentCoupling, SpatialAverage, Projection (EEG/MEG/iEEG)."
                )
        results.append(per_subnet)

    # Merge subnets when node_indices are available (connectome-ordered output)
    if should_merge:
        merged_results = []
        for mi, m in enumerate(monitors):
            if isinstance(m, (TemporalAverage, Raw, SubSample, Bold)):
                # Per-subnet monitors: no merging needed
                merged_results.append(results[mi])
                continue
            if isinstance(m, GlobalAverage):
                # Merge raw data first, then average over all nodes
                times_m, avg_data = _merge_and_global_average(results[mi], subnet_infos)[0]
                merged_results.append(
                    [_maybe_aggregate_to_period(times_m, avg_data, m, dt, chunk_size)]
                )
                continue
            if isinstance(m, SpatialAverage) and getattr(m, "spatial_mean", None) is not None:
                # Merge raw data, then apply spatial_mean on the merged output
                times_m, spatial_data = _merge_and_spatial_average(
                    results[mi], subnet_infos, m.spatial_mean
                )[0]
                merged_results.append(
                    [_maybe_aggregate_to_period(times_m, spatial_data, m, dt, chunk_size)]
                )
                continue
            if isinstance(m, Projection):
                # Merge raw data into connectome order, then apply gain matrix.
                # Each subnet stored raw data (not projected) in the per-subnet loop,
                # because the full gain spans all connectome nodes.
                use_step1_m = (
                    step1_raw_outputs is not None
                    and getattr(m, "period", None)
                    and len(step1_raw_outputs) == len(subnet_infos)
                )
                src_per_sn = (
                    [(r[0], r[1]) for r in step1_raw_outputs]
                    if use_step1_m
                    else results[mi]
                )
                eff_cs_m = 1 if use_step1_m else chunk_size
                merged = _merge_subnet_outputs(src_per_sn, subnet_infos)
                times_m, data_m = merged[0]
                data_m = _select_voi(data_m, m)
                proj_data = _project_gain(m.gain, data_m, is_wide, monitor=m)
                if eff_cs_m > 0 and getattr(m, 'period', None):
                    istep = max(1, int(round(float(m.period) / dt)))
                    if eff_cs_m < istep or (use_step1_m and istep >= 1):
                        times_m, proj_data = _aggregate_chunks_to_period(
                            times_m, proj_data, float(m.period), dt, eff_cs_m
                        )
                merged_results.append([(times_m, proj_data)])
                continue
            # Fallback: merge by placing data at node_indices
            merged = _merge_subnet_outputs(results[mi], subnet_infos)
            merged_results.append(merged)
        results = merged_results

    return results


def _validate_multi_dt(network_set: NetworkSet) -> float:
    """Validate per-subnetwork dts; return the master-clock base dt (dt0).

    Every subnetwork's dt must be an integer multiple of the smallest dt
    (dt0 = min over subnets); ``k_j = round(dt_j / dt0) >= 1`` is the number
    of master ticks per subnet step.  Raises ValueError otherwise.  The
    single-dt case (all equal) trivially satisfies the rule with all k = 1.
    An explicit projection dt must match its source clock (the owning
    subnetwork for intra-projections), since integer delays use source steps.
    """
    import numpy as _np

    dts = [float(sn.scheme.dt) for sn in network_set.subnets]
    dt0 = min(dts)
    for sn, dt_j in zip(network_set.subnets, dts):
        k = int(round(dt_j / dt0))
        if k < 1 or not _np.isclose(dt_j, k * dt0, rtol=1e-9, atol=1e-12):
            raise ValueError(
                "All subnetworks must use dts that are integer multiples of "
                f"the smallest dt {dt0}. Got dt={dt_j} in '{sn.name}' "
                f"({dt_j / dt0:.6g} master ticks, not an integer >= 1)."
            )
    projections_with_source = [(p, p.source) for p in network_set.projections]
    projections_with_source.extend(
        (p, sn) for sn in network_set.subnets for p in sn.projections)
    for projection, source in projections_with_source:
        if projection.dt is not None and not _np.isclose(
                float(projection.dt), float(source.scheme.dt),
                rtol=1e-9, atol=1e-12):
            raise ValueError(
                f"Projection dt={projection.dt} must match source subnetwork "
                f"'{source.name}' dt={source.scheme.dt}; integer delays are "
                "measured in source steps."
            )
    return dt0


def _stim_master_grid(stim, dt0: float, last_step: int):
    """Return a Stim whose temporal pattern is configured on the master grid.

    Multi-dt rule 7: stimuli are evaluated on the
    master dt0 grid, one evaluation per master step, indexed by the global
    step.  ``Stim.configure`` builds the pattern's time axis on the target
    subnet's own dt (``target.scheme.dt``), which for a slow subnet
    (dt_j = k_j * dt0, k_j > 1) is the wrong resolution for master-step
    indexing: step indices would sample the wrong times and outrun the
    axis (IndexError).  This returns a deep copy whose pattern is
    configured on a dt0-resolution axis covering step indices
    0..last_step.  The original object is returned unchanged when its
    axis is already dt0-resolution and long enough — the single-dt case,
    so degenerate (all k_j = 1) runs keep bit-identical stimulus values.
    """
    import copy

    n_needed = int(last_step) + 1
    time = getattr(stim, "time", None)
    if (getattr(stim, "dt", None) is not None
            and float(stim.dt) == float(dt0)
            and time is not None
            and len(np.asarray(time)) >= n_needed):
        return stim
    # neotraits arrays do not survive a full Stim deepcopy (NArray traits
    # come back object-dtype), so copy shallowly and give the copy its own
    # (deep-copied) pattern; the pattern's lazily-configured caches are
    # rebuilt by the same configure sequence Stim.configure performs.
    stim = copy.copy(stim)
    stim.stimulus = copy.deepcopy(stim.stimulus)
    stim.dt = float(dt0)
    stim.time = np.arange(0.0, n_needed * dt0, dt0)
    if hasattr(stim.stimulus, "configure_time"):
        stim.stimulus.configure_time(
            np.asarray(stim.time).reshape((1, -1)))
    if hasattr(stim.stimulus, "configure_space"):
        stim.stimulus.configure_space()
    return stim


def _can_merge_subnets(subnet_infos: list) -> bool:
    """Check if all subnets have node_indices and same voi count."""
    if not subnet_infos:
        return False
    # All must have node_indices
    if not all(si.node_indices is not None for si in subnet_infos):
        return False
    # All must have same voi count
    voi_counts = [len(si.model.variables_of_interest) for si in subnet_infos]
    if len(set(voi_counts)) != 1:
        return False
    # All must share the same dt (multi-dt rule 9): merging per-subnet outputs
    # onto one node axis would silently erase the per-subnet dt distinction, so
    # merged views require provably equal dt (equal k_j).  A subnet info without
    # a dt cannot be proven equal, so it refuses the merge as well (no silent
    # 0.0 default).
    dts = [getattr(si, "dt", None) for si in subnet_infos]
    if any(dt_val is None for dt_val in dts):
        return False
    return len({float(dt_val) for dt_val in dts}) == 1


def _merge_subnet_outputs(
    per_subnet: list,
    subnet_infos: list,
) -> list:
    """Merge per-subnet (times, data) outputs into connectome-ordered output.

    Each subnet's data has shape (T, n_voi, n_subnet_nodes, 1). The merged
    output has shape (T, n_voi, total_nodes, 1) with each subnet placed at
    its node_indices positions.

    Returns a single-element list [(merged_times, merged_data)] to match
    the per-monitor list-of-subnet format.
    """
    total_nodes = max(int(ix.max()) for ix in [si.node_indices for si in subnet_infos]) + 1
    # Use the first subnet's times (all should be aligned after aggregation)
    merged_times = per_subnet[0][0]
    n_chunks = len(merged_times)
    n_voi = per_subnet[0][1].shape[1]

    trailing_shape = per_subnet[0][1].shape[3:]
    merged_data = np.zeros((n_chunks, n_voi, total_nodes, *trailing_shape), dtype=np.float32)
    for si, (t, d) in zip(subnet_infos, per_subnet):
        # d shape: (T, n_voi, n_subnet_nodes, 1)
        merged_data[:, :, si.node_indices, :] = d

    return [(merged_times, merged_data)]


def _merge_and_global_average(
    per_subnet: list,
    subnet_infos: list,
) -> list:
    """Merge per-subnet data then compute global average across all nodes.

    Returns a single-element list [(times, averaged_data)] where
    averaged_data has shape (T, n_voi, 1, 1).
    """
    merged = _merge_subnet_outputs(per_subnet, subnet_infos)
    times, data = merged[0]
    # Average over nodes axis (axis 2)
    averaged = data.mean(axis=2, keepdims=True)
    return [(times, averaged)]


def _merge_and_spatial_average(
    per_subnet: list,
    subnet_infos: list,
    spatial_mean: np.ndarray,
) -> list:
    """Merge per-subnet data then apply spatial_mean on merged connectome data.

    Returns a single-element list [(times, spatial_data)].
    """
    merged = _merge_subnet_outputs(per_subnet, subnet_infos)
    times, data = merged[0]
    # data: (T, n_voi, total_nodes, 1)
    # spatial_mean: (n_areas, total_nodes)
    sm = np.asarray(spatial_mean, dtype=data.dtype)
    # einsum: (n_areas, total_nodes) @ (T, n_voi, total_nodes, 1) -> (T, n_voi, n_areas, 1)
    spatial = np.einsum('ij,tkj...->tki...', sm, data)
    return [(times, spatial)]


def _cfun_type(p: "ProjectionInfo") -> str:
    """Return the supported coupling type, rejecting unimplemented behavior."""
    from tvb.simulator.mosaic.coupling import (
        Linear,
        Scaling,
        Sigmoidal,
        SigmoidalJansenRit,
        Kuramoto as KuramotoCfun,
        Difference,
        HyperbolicTangent,
        PreSigmoidal,
    )

    cfun = p.cfun
    if cfun is None:
        return "none"
    cfun_class = type(cfun)
    if cfun_class is Linear:
        return "linear"
    if cfun_class is Scaling:
        return "scaling"
    if cfun_class is Sigmoidal:
        return "sigmoidal"
    if cfun_class is SigmoidalJansenRit:
        if (getattr(cfun, 'use_classic', 1)
                and p.source_cvar.shape[0] == 2):
            return "sigmoidal_jr"
        return "sigmoidal_jr_legacy"
    if cfun_class is KuramotoCfun:
        return "kuramoto"
    if cfun_class is Difference:
        return "difference"
    if cfun_class is HyperbolicTangent:
        return "tanh"
    if cfun_class is PreSigmoidal:
        if (getattr(cfun, 'dynamic', 0)
                and p.source_cvar.shape[0] == 2):
            return "pre_sigmoidal_dynamic"
        return "pre_sigmoidal"
    raise NotImplementedError(
        f"Mosaic backend does not support coupling {cfun_class.__name__}. "
        "Use one of the explicitly supported mosaic coupling classes: Linear, "
        "Scaling, Sigmoidal, SigmoidalJansenRit, Kuramoto, Difference, "
        "HyperbolicTangent, PreSigmoidal, or None."
    )


def _build_projection_registry(network_set) -> list:
    """Build deterministic projection entries with collision-free canonical names.

    Order matches ``lower_mosaic_network``: intra-subnetwork projections (in
    subnetwork order), followed by inter-subnetwork projections.

    Each entry is a dict with keys:
      - ``index``: int index in ``lower_mosaic_network`` projection order
      - ``proj``: projection object
      - ``is_inter``: bool
      - ``src_name`` / ``tgt_name``: str
      - ``canonical``: unique str name (disambiguated with ``#k`` on duplicates)
      - ``aliases``: set[str] of lookup aliases (includes unindexed base name)
      - ``ambiguous_aliases``: set[str] of aliases shared by multiple projections
    """
    raw_entries = []
    subnets = list(getattr(network_set, "subnets", None) or ())
    explicit_name_counts = {}
    for sn in subnets:
        for p in (getattr(sn, "projections", None) or ()):
            rn = getattr(p, "name", None)
            if rn:
                explicit_name_counts[str(rn)] = explicit_name_counts.get(str(rn), 0) + 1
    for p in (getattr(network_set, "projections", None) or ()):
        rn = getattr(p, "name", None)
        if rn:
            explicit_name_counts[str(rn)] = explicit_name_counts.get(str(rn), 0) + 1

    for sn in subnets:
        sn_name = str(sn.name)
        sn_projs = list(getattr(sn, "projections", None) or ())
        for p in sn_projs:
            raw_name = getattr(p, "name", None)
            base_rname = str(raw_name) if raw_name else "intra"
            if raw_name and explicit_name_counts.get(str(raw_name), 0) == 1:
                base_key = str(raw_name)
            else:
                base_key = f"{sn_name}.{base_rname}"
            raw_entries.append((p, sn_name, sn_name, False, raw_name, base_key, len(sn_projs)))
    for p in (getattr(network_set, "projections", None) or ()):
        src_name = str(getattr(getattr(p, "source", None), "name", ""))
        tgt_name = str(getattr(getattr(p, "target", None), "name", ""))
        raw_name = getattr(p, "name", None)
        default_name = f"{src_name}_to_{tgt_name}"
        base_key = str(raw_name) if raw_name else default_name
        raw_entries.append((p, src_name, tgt_name, True, raw_name, base_key, 0))

    # Count duplicates per base_key so colliding unnamed/same-named projections
    # receive deterministic indexed canonical names ("...#0", "...#1", ...).
    base_counts = {}
    for _p, _s, _t, _inter, _rn, bkey, _n_intra in raw_entries:
        base_counts[bkey] = base_counts.get(bkey, 0) + 1
    base_seen = {}

    registry = []
    for idx, (p, src_name, tgt_name, is_inter, raw_name, bkey, n_sn_intra) in enumerate(raw_entries):
        occ = base_seen.get(bkey, 0)
        base_seen[bkey] = occ + 1
        canonical = f"{bkey}#{occ}" if base_counts[bkey] > 1 else bkey
        aliases = {canonical, bkey}
        if is_inter:
            default_name = f"{src_name}_to_{tgt_name}"
            aliases.add(default_name)
            if raw_name:
                aliases.add(str(raw_name))
        else:
            rname = str(raw_name) if raw_name else "intra"
            aliases.add(f"{src_name}.{rname}")
            if rname == "intra" or n_sn_intra == 1:
                aliases.add(f"{src_name}.intra")
            if raw_name and str(raw_name) != "intra":
                aliases.add(str(raw_name))
        registry.append({
            "index": idx,
            "proj": p,
            "is_inter": is_inter,
            "src_name": src_name,
            "tgt_name": tgt_name,
            "canonical": canonical,
            "aliases": aliases,
        })

    return registry


def _lookup_projection_entry(registry: list, proj_key: str):
    """Resolve *proj_key* against *registry*, raising ``ValueError`` if ambiguous."""
    key = str(proj_key)
    # 1. Exact canonical match first (always unique).
    for entry in registry:
        if key == entry["canonical"]:
            return entry

    # 2. Exact alias match (preferring inter projections only when unambiguous
    #    within the matching scope; raise if multiple projections share the alias).
    exact_matches = [e for e in registry if key in e["aliases"]]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        inter_matches = [e for e in exact_matches if e["is_inter"]]
        if len(inter_matches) == 1 and len(exact_matches) > len(inter_matches):
            # Inter-projection explicitly named matching an intra alias: still ambiguous
            pass
        cands = [e["canonical"] for e in exact_matches]
        raise ValueError(
            f"Ambiguous projection name {key!r}: matches multiple projections "
            f"{cands}. Give each projection a distinct name or use an explicit "
            f"indexed name (e.g. {cands[0]!r})."
        )

    # 3. Suffix match (".<key>") for unqualified intra names.
    suffix = "." + key
    suffix_matches = [
        e for e in registry if any(a.endswith(suffix) for a in e["aliases"])
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        cands = [e["canonical"] for e in suffix_matches]
        raise ValueError(
            f"Ambiguous projection name {key!r}: matches multiple projections "
            f"{cands}. Give each projection a distinct name or use an explicit "
            f"indexed name (e.g. {cands[0]!r})."
        )
    return None


def _build_monitor_registry(
    monitors=None,
    subnet_monitors=None,
    network_set=None,
) -> list:
    """Build deterministic monitor registry with collision-safe canonical names.

    Ordering matches ``ir_adapters.lower_mosaic_network``:
      1. Global monitors in ``monitors``
      2. Per-subnetwork monitors in ``subnet_monitors``
    """
    subnets = list(getattr(network_set, "subnets", None) or ()) if network_set is not None else []
    subnet_names = [str(getattr(sn, "name", "")) for sn in subnets]

    raw_entries = []
    explicit_name_counts: dict[str, int] = {}

    def _explicit_mon_name(mon_obj) -> Optional[str]:
        nm = getattr(mon_obj, "name", None)
        if nm is not None and str(nm).strip():
            return str(nm).strip()
        return None

    for mon in (monitors or ()):
        en = _explicit_mon_name(mon)
        if en:
            explicit_name_counts[en] = explicit_name_counts.get(en, 0) + 1
    if subnet_monitors:
        for _sname, mlist in subnet_monitors.items():
            for mon in (mlist or ()):
                en = _explicit_mon_name(mon)
                if en:
                    explicit_name_counts[en] = explicit_name_counts.get(en, 0) + 1

    for mon in (monitors or ()):
        cls_name = type(mon).__name__
        en = _explicit_mon_name(mon)
        sn_name = None
        if hasattr(mon, "subnet_idx") and isinstance(getattr(mon, "subnet_idx"), int):
            sidx = int(getattr(mon, "subnet_idx"))
            if 0 <= sidx < len(subnet_names):
                scope = getattr(mon, "scope", None)
                if scope is not None and "Local" in str(scope):
                    sn_name = subnet_names[sidx]
        bkey = en if en else cls_name
        raw_entries.append((mon, sn_name, cls_name, en, bkey))

    if subnet_monitors:
        for sname, mlist in subnet_monitors.items():
            for mon in (mlist or ()):
                cls_name = type(mon).__name__
                en = _explicit_mon_name(mon)
                base = en if en else cls_name
                if en and explicit_name_counts.get(en, 0) == 1:
                    bkey = en
                else:
                    bkey = f"{sname}.{base}"
                raw_entries.append((mon, str(sname), cls_name, en, bkey))

    base_counts: dict[str, int] = {}
    for _m, _sn, _cn, _en, bkey in raw_entries:
        base_counts[bkey] = base_counts.get(bkey, 0) + 1
    base_seen: dict[str, int] = {}

    registry = []
    for idx, (mon, sn_name, cls_name, en, bkey) in enumerate(raw_entries):
        occ = base_seen.get(bkey, 0)
        base_seen[bkey] = occ + 1
        canonical = f"{bkey}#{occ}" if base_counts[bkey] > 1 else bkey
        aliases = {canonical, bkey, f"monitor_{idx}"}
        if en:
            aliases.add(en)
        if cls_name:
            aliases.add(cls_name)
        if sn_name:
            aliases.add(f"{sn_name}.{cls_name}")
            aliases.add(f"{sn_name}.monitor_{idx}")
            if en:
                aliases.add(f"{sn_name}.{en}")
        registry.append({
            "index": idx,
            "monitor": mon,
            "subnet_name": sn_name,
            "canonical": canonical,
            "aliases": aliases,
        })
    return registry


def _lookup_monitor_entry(registry: list, mon_key: str):
    """Resolve *mon_key* against monitor *registry*, raising ``ValueError`` if ambiguous."""
    key = str(mon_key)
    for entry in registry:
        if key == entry["canonical"]:
            return entry

    exact_matches = [e for e in registry if key in e["aliases"]]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        cands = [e["canonical"] for e in exact_matches]
        raise ValueError(
            f"Ambiguous monitor name {key!r}: matches multiple monitors "
            f"{cands}. Give each monitor a distinct '.name' or qualify with '<subnet>.<monitor>'."
        )

    suffix = "." + key
    suffix_matches = [
        e for e in registry if any(a.endswith(suffix) for a in e["aliases"])
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        cands = [e["canonical"] for e in suffix_matches]
        raise ValueError(
            f"Ambiguous monitor name {key!r}: matches multiple monitors {cands}."
        )
    return None


def _parse_indexed_param_name(raw_name: str):
    """Parse ``'<name>'`` or ``'<name>[<node_idx>]'``.

    Returns ``-1`` only when no bracketed index is present; explicit negative
    indices raise :class:`ValueError`.
    """
    raw = str(raw_name)
    if raw.endswith("]") and "[" in raw:
        head, tail = raw[:-1].rsplit("[", 1)
        try:
            node_idx = int(tail)
        except ValueError:
            return raw, -1
        if node_idx < 0:
            raise ValueError(
                f"Negative node index {node_idx} is not supported in parameter key {raw!r}."
            )
        return head, node_idx
    return raw, -1


def _resolve_named_params(
    network_set,
    params,
    monitors=None,
    subnet_monitors=None,
):
    """Resolve a named-parameter dict to ``(sweep_descriptor, sweep_values)``."""
    subnets = list(getattr(network_set, "subnets", None) or ())
    subnet_by_name = {str(sn.name): sn for sn in subnets}

    registry = _build_projection_registry(network_set)
    # Inter-first view for top-level alias fallback ('coupling_scale', etc.)
    reg_inter_first = [e for e in registry if e["is_inter"]] + [
        e for e in registry if not e["is_inter"]
    ]
    has_mon_info = monitors is not None or subnet_monitors is not None
    mon_registry = (
        _build_monitor_registry(
            monitors=monitors, subnet_monitors=subnet_monitors, network_set=network_set
        )
        if has_mon_info
        else []
    )

    from tvb.simulator.integrators import IntegratorStochastic

    stoch_subnets = [
        sn
        for sn in subnets
        if isinstance(getattr(sn, "scheme", None), IntegratorStochastic)
        and getattr(getattr(sn, "scheme", None), "noise", None) is not None
    ]

    dims = []
    for pname, values in params.items():
        dims.append(np.asarray(values, dtype=np.float32))

    n_sweeps = len(dims[0])
    for i, d in enumerate(dims):
        if len(d) != n_sweeps:
            raise ValueError(f"All param arrays must be same length; param {i} has {len(d)} vs {n_sweeps}")

    sweep_values = (np.column_stack(dims).astype(np.float32)
                    if len(dims) > 1 else dims[0].reshape(-1, 1))
    sweep_descriptor = []

    for dim_idx, (key, _values) in enumerate(params.items()):
        resolved = False
        eff_key = str(key)
        parts = eff_key.split(".")

        # Stimulus scale: "{subnet}.stim.{idx}.scale", "{subnet}.stim.scale",
        # or 1-subnet aliases "stimulus.scale", "stim.scale", "stim.{idx}.scale"
        if (
            parts[-1] == "scale"
            and (
                (len(parts) == 2 and parts[0] in ("stim", "stimulus") and parts[0] not in subnet_by_name)
                or (len(parts) == 3 and parts[0] in ("stim", "stimulus") and parts[0] not in subnet_by_name)
            )
        ):
            if len(subnets) != 1:
                raise ValueError(
                    f"Ambiguous stimulus sweep parameter '{eff_key}' on multi-subnet network; "
                    "use '<subnet>.stim.<idx>.scale'."
                )
            sn0 = subnets[0]
            n_stims = len(getattr(sn0, "stimuli", None) or ())
            if len(parts) == 3:
                try:
                    stim_idx = int(parts[1])
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid stimulus index in sweep parameter '{eff_key}'."
                    ) from exc
                if stim_idx < 0 or stim_idx >= n_stims:
                    raise ValueError(
                        f"Stimulus index {stim_idx} out of range for subnet '{sn0.name}' "
                        f"(has {n_stims} stimuli)."
                    )
            else:
                if n_stims == 0:
                    raise ValueError(
                        f"Subnet '{sn0.name}' has no stimuli for sweep parameter '{eff_key}'."
                    )
                if n_stims != 1:
                    raise ValueError(
                        f"Ambiguous stimulus sweep parameter '{eff_key}' on subnet '{sn0.name}' "
                        f"with {n_stims} stimuli; specify '{sn0.name}.stim.<idx>.scale'."
                    )
                stim_idx = 0
            sweep_descriptor.append({
                "type": "stim_scale", "subnet": sn0.name, "stim_idx": stim_idx,
            })
            continue

        # Top-level noise_scale shorthand when unambiguously targeting a single stochastic subnet
        if key == "noise_scale":
            if len(stoch_subnets) == 1:
                sweep_descriptor.append({
                    "type": "noise_scale", "subnet": stoch_subnets[0].name,
                })
                continue
            if len(stoch_subnets) == 0:
                raise ValueError(
                    "Cannot resolve 'noise_scale': no subnetwork has a stochastic "
                    "integrator with noise."
                )
            raise ValueError(
                f"Ambiguous sweep parameter 'noise_scale': multiple stochastic "
                f"subnetworks {[sn.name for sn in stoch_subnets]}. "
                f"Specify '<subnet>.noise_scale'."
            )

        # Subnet noise overrides: "{subnet}.noise_scale", "{subnet}.nsig", "{subnet}.nsig.{svar}"
        if parts[0] in subnet_by_name and len(parts) in (2, 3):
            sname = parts[0]
            if len(parts) == 2 and parts[1] == "noise_scale":
                sweep_descriptor.append({
                    "type": "noise_scale", "subnet": sname,
                })
                continue
            base1, node_idx1 = _parse_indexed_param_name(parts[1])
            if len(parts) == 2 and base1 == "nsig":
                sweep_descriptor.append({
                    "type": "nsig", "subnet": sname, "svar": None, "node_idx": node_idx1,
                })
                continue
            if len(parts) == 3 and parts[1] == "nsig":
                sv_name, node_idx2 = _parse_indexed_param_name(parts[2])
                sweep_descriptor.append({
                    "type": "nsig", "subnet": sname, "svar": sv_name, "node_idx": node_idx2,
                })
                continue

        # Monitor observation noise scale: "{monitor}.obsnoise_scale" / "{subnet}.{monitor}.obsnoise_scale"
        if len(parts) >= 2 and parts[-1] == "obsnoise_scale":
            mon_key = key.rsplit(".", 1)[0]
            if has_mon_info:
                mentry = _lookup_monitor_entry(mon_registry, mon_key)
                if mentry is None:
                    raise ValueError(
                        f"Unknown monitor {mon_key!r} for '{key}'. "
                        f"Monitors: {[e['canonical'] for e in mon_registry]}."
                    )
                sweep_descriptor.append({
                    "type": "obsnoise_scale",
                    "monitor": mentry["canonical"],
                    "monitor_idx": int(mentry["index"]),
                })
            else:
                sweep_descriptor.append({
                    "type": "obsnoise_scale",
                    "monitor": mon_key,
                })
            continue

        # Stimulus scale: "{subnet}.stim.{idx}.scale" or "{subnet}.stim.scale"
        if (
            len(parts) == 4
            and parts[0] in subnet_by_name
            and parts[1] in ("stim", "stimulus")
            and parts[3] == "scale"
        ):
            try:
                stim_idx = int(parts[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid stimulus index in sweep parameter '{eff_key}'."
                ) from exc
            n_stims = len(getattr(subnet_by_name[parts[0]], "stimuli", None) or ())
            if stim_idx < 0 or stim_idx >= n_stims:
                raise ValueError(
                    f"Stimulus index {stim_idx} out of range for subnet '{parts[0]}' "
                    f"(has {n_stims} stimuli)."
                )
            sweep_descriptor.append({
                "type": "stim_scale", "subnet": parts[0], "stim_idx": stim_idx,
            })
            continue
        if (
            len(parts) == 3
            and parts[0] in subnet_by_name
            and parts[1] in ("stim", "stimulus")
            and parts[2] == "scale"
        ):
            n_stims = len(getattr(subnet_by_name[parts[0]], "stimuli", None) or ())
            if n_stims == 0:
                raise ValueError(
                    f"Subnet '{parts[0]}' has no stimuli for sweep parameter '{eff_key}'."
                )
            if n_stims != 1:
                raise ValueError(
                    f"Ambiguous stimulus sweep parameter '{eff_key}' on subnet '{parts[0]}' "
                    f"with {n_stims} stimuli; specify '{parts[0]}.stim.<idx>.scale'."
                )
            sweep_descriptor.append({
                "type": "stim_scale", "subnet": parts[0], "stim_idx": 0,
            })
            continue

        # Try conduction velocity shortcut ('cv' / 'conduction_speed'):
        # apply uniformly to all delayed projections except those with explicit '<proj>.cv'
        # overrides (with a warning when > 1 delayed projection or explicit overrides exist).
        if eff_key in ("cv", "conduction_speed"):
            if "cv" in params and "conduction_speed" in params:
                raise ValueError(
                    "Specify at most one of bare 'cv' or 'conduction_speed' in sweep parameters."
                )

            def _has_nonzero_len(proj_obj) -> bool:
                lengths = getattr(proj_obj, "lengths", None)
                w = getattr(proj_obj, "weights", None)
                if lengths is None:
                    return False
                nnz = getattr(lengths, "nnz", None)
                if nnz is not None:
                    return bool(nnz > 0 and getattr(w, "nnz", 1) > 0 and np.any(lengths.data != 0))
                arr_l = np.asarray(lengths)
                return bool(arr_l.size > 0 and np.any(arr_l != 0))

            delayed_entries = [e for e in registry if _has_nonzero_len(e["proj"])]
            if not delayed_entries:
                raise ValueError(
                    f"Cannot sweep {eff_key!r}: network has no projections with non-zero tract lengths."
                )
            explicit_canon = set()
            for raw_k in params.keys():
                ks = str(raw_k)
                if "." in ks:
                    pk, attr_k = ks.rsplit(".", 1)
                    if attr_k == "cv":
                        if pk == "coupling" and "coupling" not in subnet_by_name and len(registry) == 1:
                            explicit_canon.add(registry[0]["canonical"])
                        else:
                            ent_e = _lookup_projection_entry(registry, pk)
                            if ent_e is not None:
                                explicit_canon.add(ent_e["canonical"])
            target_entries = [e for e in delayed_entries if e["canonical"] not in explicit_canon]
            if not target_entries:
                raise ValueError(
                    f"Bare sweep parameter {eff_key!r} has no remaining delayed projections: "
                    f"explicit '<proj>.cv' already covers {sorted(explicit_canon)}."
                )
            if len(delayed_entries) > 1 or explicit_canon:
                import warnings
                t_names = [e["canonical"] for e in target_entries]
                msg = (
                    f"Bare {eff_key!r} sets conduction velocity uniformly on delayed projections "
                    f"{t_names}; specify '<proj>.cv' for per-projection speeds."
                )
                if explicit_canon:
                    msg += f" Explicit '.cv' overrides take precedence for {sorted(explicit_canon)}."
                warnings.warn(msg, UserWarning, stacklevel=2)
            sweep_descriptor.append({
                "type": "proj_cv",
                "projection": target_entries[0]["canonical"],
                "projections": [e["canonical"] for e in target_entries],
            })
            continue

        # Try alias first ('coupling_scale', 'scale', etc.)
        if eff_key in _NAMED_PARAM_ALIASES:
            alias = _NAMED_PARAM_ALIASES[eff_key]
            attr = alias["attr"]
            inter_cfun = []
            intra_cfun = []
            for entry in registry:
                cfun = getattr(entry["proj"], "cfun", None)
                if cfun is None:
                    continue
                if (type(cfun).__name__, attr) in _CFUN_ATTR_TO_IDX:
                    (inter_cfun if entry["is_inter"] else intra_cfun).append(
                        (entry, _CFUN_ATTR_TO_IDX[(type(cfun).__name__, attr)])
                    )
            matches = inter_cfun if inter_cfun else intra_cfun
            if len(matches) == 1:
                entry, pidx = matches[0]
                sweep_descriptor.append({
                    "type": "cfun", "projection": entry["canonical"],
                    "param_idx": pidx,
                })
                continue
            if len(matches) > 1:
                cands = [f"{e['canonical']}.{attr}" for e, _ in matches]
                raise ValueError(
                    f"Ambiguous coupling alias {eff_key!r} across projections {cands}; "
                    f"specify '<proj>.{attr}' explicitly."
                )

        # Expand 1-subnet 'model.<param>' and 1-projection 'coupling.<attr>' when unambiguous
        if "." in eff_key:
            head_k, tail_k = eff_key.split(".", 1)
            if (
                head_k == "model"
                and "model" not in subnet_by_name
                and _lookup_projection_entry(registry, "model") is None
            ):
                if len(subnets) != 1:
                    raise ValueError(
                        f"Ambiguous sweep parameter {eff_key!r} on multi-subnet network; "
                        "use '<subnet>.<param>'."
                    )
                eff_key = f"{subnets[0].name}.{tail_k}"
            elif (
                head_k == "coupling"
                and "coupling" not in subnet_by_name
                and _lookup_projection_entry(registry, "coupling") is None
            ):
                if len(registry) == 0:
                    raise ValueError(
                        f"Cannot sweep {eff_key!r}: network has no projections."
                    )
                if len(registry) != 1:
                    raise ValueError(
                        f"Ambiguous sweep parameter {eff_key!r} across projections "
                        f"{[e['canonical'] for e in registry]}; use '<proj>.{tail_k}'."
                    )
                eff_key = f"{registry[0]['canonical']}.{tail_k}"

        # Projection scale, cv, or cfun attr: try "{proj}.scale" / "{proj}.cv" / "{proj}.{attr}"
        # before model params so "ctx.intra.b" or "ctx.intra.scale" resolves
        # to the projection rather than treating "intra.*" as a model param.
        if "." in eff_key:
            proj_name, attr = eff_key.rsplit(".", 1)
            entry = _lookup_projection_entry(registry, proj_name)
            if entry is not None:
                proj = entry["proj"]
                actual = entry["canonical"]
                if attr == "scale":
                    sweep_descriptor.append({
                        "type": "proj_scale", "projection": actual,
                    })
                    resolved = True
                elif attr == "cv":
                    lengths = getattr(proj, "lengths", None)
                    has_nz = (
                        lengths is not None
                        and (
                            (hasattr(lengths, "data") and getattr(lengths, "nnz", 0) > 0 and np.any(lengths.data != 0))
                            or (not hasattr(lengths, "data") and np.asarray(lengths).size > 0 and np.any(np.asarray(lengths) != 0))
                        )
                    )
                    if not has_nz:
                        raise ValueError(
                            f"Cannot sweep {eff_key!r}: projection has empty or all-zero lengths."
                        )
                    sweep_descriptor.append({
                        "type": "proj_cv", "projection": actual,
                    })
                    resolved = True
                elif proj.cfun is not None:
                    cfun_cls = type(proj.cfun).__name__
                    if (cfun_cls, attr) in _CFUN_ATTR_TO_IDX:
                        sweep_descriptor.append({
                            "type": "cfun", "projection": actual,
                            "param_idx": _CFUN_ATTR_TO_IDX[(cfun_cls, attr)],
                        })
                        resolved = True
            if resolved:
                continue

        # Model param: "subnet.param" (never misclassify dotted sub-paths such
        # as "subnet.stim.bad.scale" as a model parameter).
        if "." in eff_key:
            sname, param = eff_key.split(".", 1)
            if sname in subnet_by_name and "." not in param:
                sweep_descriptor.append({"type": "model", "subnet": sname, "param": param})
                continue

        raise ValueError(
            f"Cannot resolve sweep parameter '{key}'. Use 'coupling_scale', "
            f"'noise_scale', '{{subnet}}.nsig', '{{subnet}}.noise_scale', "
            f"'{{monitor}}.obsnoise_scale', '{{proj}}.{{attr}}', '{{proj}}.scale', "
            f"'{{subnet}}.{{param}}', or '{{subnet}}.stim.{{idx}}.scale'. "
            f"Projections: {[e['canonical'] for e in registry]}. "
            f"Subnets: {[sn.name for sn in subnets]}."
        )

    return sweep_descriptor, sweep_values
