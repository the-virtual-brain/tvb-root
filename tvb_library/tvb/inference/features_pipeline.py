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

"""
Feature extraction pipeline and Monte Carlo simulator compilation helpers for
TVB Simulation-Based Inference.
"""

from __future__ import annotations

import copy
import math
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.basic.repr_html import ReprHTMLMixin, VisualBlock, format_value
from tvb.simulator.backend.feature_schema import (
    DEFAULT_FC_SHRINKAGE,
    DEFAULT_SOFT_PEAK_TEMP,
    DEFAULT_WELCH_LOG,
    DEFAULT_WELCH_NOVERLAP,
    DEFAULT_WELCH_NPERSEG,
    _get_cpp_ir,
    canonicalize_feature_name,
    normalize_feature_options,
)

__all__ = [
    "FeaturePipeline",
    "available_inference_params",
    "compile_simulator_for_mc",
]

_PY_SCALAR_FEATURES = frozenset({
    "abs_energy",
    "average_power",
    "log_power",
    "temporal_centroid",
    "spectral_centroid",
    "soft_peak_freq",
    "auc",
    "auc_trapz",
    "var",
    "std",
    "mean",
    "max",
    "min",
    "median",
    "skewness",
    "kurtosis",
    "centroid",
    "rms",
    "mad",
    "median_abs_dev",
    "iqr",
    "zero_crossing",
    "burstiness",
    "entropy",
    "n_peaks",
    "first_peak_time",
    "mean_ibi",
    "spectrum_auc",
})


def _load_scalar_features() -> frozenset:
    ir_mod = _get_cpp_ir()
    if ir_mod is not None and hasattr(ir_mod, "list_features"):
        return frozenset(
            sp.canonical_name
            for sp in ir_mod.list_features()
            if sp.supports_pipeline
            and not sp.is_multi_component
            and not sp.is_pair_feature
            and sp.fixed_n_components == 1
            and sp.min_space == 1
        )
    return _PY_SCALAR_FEATURES


_SCALAR_FEATURES = _load_scalar_features()


def _get_cpp():
    if (
        ("tvb.simulator.backend.cpp" in sys.modules and sys.modules["tvb.simulator.backend.cpp"] is None)
        or (
            "tvb.simulator.backend.cpp._cpp" in sys.modules
            and sys.modules["tvb.simulator.backend.cpp._cpp"] is None
        )
    ):
        return None
    try:
        from tvb.simulator.backend.cpp import _cpp

        return _cpp
    except Exception:
        return None


def _norm_sr_str(spatial_reduction) -> Optional[str]:
    if spatial_reduction is None:
        return None
    s = str(spatial_reduction).strip().lower()
    if s in ("none", "spatialreduction.none", "0"):
        return None
    if s in ("mean", "regionmean", "region_mean", "spatialreduction.mean", "1"):
        return "mean"
    if s in ("mean_std", "regionmeanstd", "region_mean_std", "spatialreduction.meanstd", "2"):
        return "mean_std"
    if s in ("roi_subset", "roisubset", "spatialreduction.roisubset", "3"):
        return "roi_subset"
    raise ValueError(
        f"Invalid spatial_reduction {spatial_reduction!r}; expected None, 'mean', 'mean_std', or 'roi_subset'."
    )


def _eff_space(sr: Optional[str], n_space: int, roi_indices: Optional[Sequence[int]]) -> int:
    if n_space <= 0:
        return 0
    if sr is None:
        return n_space
    if sr == "mean":
        return 1
    if sr == "mean_std":
        return 2
    if sr == "roi_subset":
        return len(roi_indices or ())
    return n_space


def _normalize_feature_spec_entries(
    features,
    monitor_names,
    voi_indices,
) -> List[Dict[str, Any]]:
    """Normalize ``features`` / ``monitor_names`` / ``voi_indices`` into spec entries."""
    entries: List[Dict[str, Any]] = []
    if isinstance(features, Mapping):
        for mkey, flist in features.items():
            fnames = [flist] if isinstance(flist, str) else list(flist)
            if not fnames:
                raise ValueError(f"Feature list for monitor {mkey!r} must not be empty.")
            if isinstance(voi_indices, Mapping):
                vois = _lookup_map_key(voi_indices, [mkey])
            else:
                vois = voi_indices
            entries.append(
                {
                    "monitor": mkey,
                    "features": [
                        f if callable(f) else canonicalize_feature_name(str(f))
                        for f in fnames
                    ],
                    "voi_indices": None if vois is None else [int(v) for v in vois],
                }
            )
        if not entries:
            raise ValueError("features mapping must not be empty.")
        return entries

    fnames = [features] if isinstance(features, str) else list(features)
    if not fnames:
        raise ValueError("features must not be empty.")
    norm_fnames = [
        f if callable(f) else canonicalize_feature_name(str(f))
        for f in fnames
    ]

    if monitor_names is None:
        mon_list: List[Any] = [None]
    elif isinstance(monitor_names, (str, int)):
        mon_list = [monitor_names]
    else:
        mon_list = list(monitor_names) or [None]

    for mkey in mon_list:
        if isinstance(voi_indices, Mapping):
            vois = _lookup_map_key(voi_indices, [mkey])
        else:
            vois = voi_indices
        entries.append(
            {
                "monitor": mkey,
                "features": list(norm_fnames),
                "voi_indices": None if vois is None else [int(v) for v in vois],
            }
        )
    return entries


def _is_time_trace_pair(obj: Any) -> bool:
    """Return True if ``obj`` is a ``(t_ms, data)`` tuple with matching leading axis."""
    if not isinstance(obj, tuple) or len(obj) != 2:
        return False
    try:
        a0 = np.asarray(obj[0])
        a1 = np.asarray(obj[1])
    except (ValueError, TypeError):
        return False
    return (
        a0.ndim == 1
        and a0.size >= 1
        and np.issubdtype(a0.dtype, np.number)
        and a1.ndim >= 2
        and np.issubdtype(a1.dtype, np.number)
        and int(a0.shape[0]) == int(a1.shape[0])
    )


def _lookup_map_key(mapping: Mapping[Any, Any], keys: Sequence[Any], *, allow_sole: bool = False):
    """Look up first matching monitor key in ``mapping`` handling int/str JSON keys."""
    if not mapping:
        return None
    for k in keys:
        if k in mapping:
            return mapping[k]
        if isinstance(k, (int, np.integer)):
            sk = str(int(k))
            if sk in mapping:
                return mapping[sk]
        elif isinstance(k, str):
            try:
                ik = int(k)
            except ValueError:
                ik = None
            if ik is not None and ik in mapping:
                return mapping[ik]
    if allow_sole and len(mapping) == 1:
        return next(iter(mapping.values()))
    return None


def _normalize_fs_spec(raw_fs: Any) -> Optional[Union[float, Dict[Any, float]]]:
    if raw_fs is None:
        return None
    if isinstance(raw_fs, Mapping):
        out: Dict[Any, float] = {}
        for k, v in raw_fs.items():
            if isinstance(k, (int, np.integer)):
                out[int(k)] = float(v)
            else:
                out[str(k)] = float(v)
        return out
    return float(raw_fs)


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy arrays/scalars and mapping keys to JSON-safe Python objects."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_json_sanitize(v) for v in sorted(obj, key=str)]
    return obj


def _to_fp_array(arr_like: Any, *, preserve_f32: bool = False) -> np.ndarray:
    """Convert ``arr_like`` to contiguous-compatible float64, or keep float32 when allowed."""
    arr = np.asarray(arr_like)
    if preserve_f32 and arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float64:
        return arr
    return np.asarray(arr, dtype=np.float64)


def _append_feature_names(out_names: List[str], lbl: str, width: int) -> None:
    """Append flattened feature label(s) matching C++ ``extract_pipeline_batch`` ordering."""
    if width == 1:
        out_names.append(lbl)
    else:
        out_names.extend(f"{lbl}_{k}" for k in range(width))


def _unwrap_py_feature_val(
    fname, val, has_windows: bool
) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
    """Normalize a Python ``compute_features`` output entry and extract optional STFT shape."""
    v_arr = np.asarray(val, dtype=np.float64)
    if fname == "psd_raw" and not has_windows:
        # compute_features prepends frequency header row when not windowed
        if v_arr.ndim >= 2 and v_arr.shape[0] > 1:
            v_arr = v_arr[1:]
    token_shape = None
    if fname == "stft_tokens" and not has_windows and v_arr.ndim == 2:
        token_shape = (int(v_arr.shape[0]), int(v_arr.shape[1]))
    return v_arr.ravel(), token_shape


def _normalize_times_spec(raw_times: Any) -> Optional[Union[np.ndarray, Dict[Any, np.ndarray]]]:
    if raw_times is None:
        return None
    if isinstance(raw_times, Mapping):
        out: Dict[Any, np.ndarray] = {}
        for k, v in raw_times.items():
            key = int(k) if isinstance(k, (int, np.integer)) else str(k)
            out[key] = np.asarray(v, dtype=np.float64).ravel()
        return out
    return np.asarray(raw_times, dtype=np.float64).ravel()


class FeaturePipeline(ReprHTMLMixin):
    """Unified offline + online C++ Monte Carlo feature extraction pipeline.

    Supports Tier-1 streaming stats, peak metrics, FC/FC-SC, Tier-2 FCD,
    Kuramoto synchrony, STFT tokens, temporal windows, burn-in, and spatial
    reductions, matching C++ ``MonteCarloSweepRunner`` flattening order.
    """

    def __init__(
        self,
        features,
        feature_params: Optional[Mapping[str, Any]] = None,
        monitor_names: Optional[Union[str, Sequence[Union[str, int]]]] = None,
        voi_indices: Optional[Union[Sequence[int], Mapping[Any, Sequence[int]]]] = None,
        burn_in_ms: float = 0.0,
        windows_ms: Optional[Sequence[Tuple[float, float]]] = None,
        peak_threshold: float = 0.0,
        peak_min_distance_ms: float = 10.0,
        sc_tril: Optional[Sequence[float]] = None,
        fcd_win_samples: int = 10,
        fcd_step_samples: int = 2,
        stft_win_samples: int = 64,
        stft_hop_samples: int = 32,
        stft_f_max_hz: float = 60.0,
        spatial_reduction: Optional[str] = None,
        roi_indices: Optional[Sequence[int]] = None,
        fs: Optional[Union[float, Mapping[Any, float]]] = None,
        times_ms: Optional[Union[Sequence[float], np.ndarray, Mapping[Any, Any]]] = None,
        nan_fill_value: Optional[float] = None,
        fc_shrinkage: float = DEFAULT_FC_SHRINKAGE,
        welch_nperseg: int = DEFAULT_WELCH_NPERSEG,
        welch_noverlap: int = DEFAULT_WELCH_NOVERLAP,
        welch_log: bool = DEFAULT_WELCH_LOG,
        soft_peak_temp: float = DEFAULT_SOFT_PEAK_TEMP,
    ):
        fp = normalize_feature_options(feature_params) if feature_params is not None else {}

        def _pick(key: str, val, default):
            if default is None:
                if val is not None:
                    return val
                return fp.get(key, None)
            if isinstance(val, np.ndarray) or val != default:
                return val
            fp_val = fp.get(key)
            return val if fp_val is None else fp_val

        self.features = (
            dict(features)
            if isinstance(features, Mapping)
            else ([features] if isinstance(features, str) else list(features))
        )
        self.monitor_names = (
            None
            if monitor_names is None
            else ([monitor_names] if isinstance(monitor_names, (str, int)) else list(monitor_names))
        )
        self.voi_indices = (
            dict(voi_indices)
            if isinstance(voi_indices, Mapping)
            else (None if voi_indices is None else [int(v) for v in voi_indices])
        )
        self._entries = _normalize_feature_spec_entries(
            self.features, self.monitor_names, self.voi_indices
        )

        self.fs = _normalize_fs_spec(_pick("fs", fs, None))
        raw_mon_fs = fp.get("monitor_fs")
        self.monitor_fs: Dict[Any, float] = (
            _normalize_fs_spec(raw_mon_fs) if isinstance(raw_mon_fs, Mapping) else {}
        )
        self._entry_monitor_aliases: Dict[int, List[Any]] = {}
        self.times_ms = _normalize_times_spec(_pick("times_ms", times_ms, None))
        raw_fill = _pick("nan_fill_value", nan_fill_value, None)
        self.nan_fill_value: Optional[float] = None if raw_fill is None else float(raw_fill)
        self.bins = int(fp["bins"]) if fp.get("bins") is not None else 20
        self.order = int(fp["order"]) if fp.get("order") is not None else 4
        self.lo = float(fp["lo"]) if fp.get("lo") is not None else None
        self.hi = float(fp["hi"]) if fp.get("hi") is not None else None
        self.has_band = (
            bool(fp["has_band"])
            if fp.get("has_band") is not None
            else (self.lo is not None and self.hi is not None)
        )

        self.burn_in_ms = float(_pick("burn_in_ms", burn_in_ms, 0.0))
        raw_win = _pick("windows_ms", windows_ms, None)
        self.windows_ms = (
            [(float(a), float(b)) for a, b in raw_win] if raw_win is not None else None
        )
        self.peak_threshold = float(_pick("peak_threshold", peak_threshold, 0.0))
        self.peak_min_distance_ms = float(
            _pick("peak_min_distance_ms", peak_min_distance_ms, 10.0)
        )
        raw_sc = _pick("sc_tril", sc_tril, None)
        self.sc_tril = np.asarray(raw_sc, dtype=np.float64).ravel() if raw_sc is not None else None
        self.fcd_win_samples = int(_pick("fcd_win_samples", fcd_win_samples, 10))
        self.fcd_step_samples = int(_pick("fcd_step_samples", fcd_step_samples, 2))
        self.stft_win_samples = int(_pick("stft_win_samples", stft_win_samples, 64))
        self.stft_hop_samples = int(_pick("stft_hop_samples", stft_hop_samples, 32))
        self.stft_f_max_hz = float(_pick("stft_f_max_hz", stft_f_max_hz, 60.0))
        self.spatial_reduction = _norm_sr_str(_pick("spatial_reduction", spatial_reduction, None))
        raw_roi = _pick("roi_indices", roi_indices, None)
        self.roi_indices = [int(i) for i in raw_roi] if raw_roi is not None else None
        self.fc_shrinkage = float(_pick("fc_shrinkage", fc_shrinkage, DEFAULT_FC_SHRINKAGE))
        self.welch_nperseg = int(_pick("welch_nperseg", welch_nperseg, DEFAULT_WELCH_NPERSEG))
        self.welch_noverlap = int(_pick("welch_noverlap", welch_noverlap, DEFAULT_WELCH_NOVERLAP))
        self.welch_log = bool(_pick("welch_log", welch_log, DEFAULT_WELCH_LOG))
        self.soft_peak_temp = float(_pick("soft_peak_temp", soft_peak_temp, DEFAULT_SOFT_PEAK_TEMP))

        self.feature_params = dict(fp)
        self.last_token_shape: Optional[Tuple[int, int]] = None
        self.last_feature_names: Optional[List[str]] = None

        self._validate()

    def _validate(self):
        if not np.isfinite(self.burn_in_ms) or self.burn_in_ms < 0.0:
            raise ValueError("burn_in_ms must be finite and >= 0.")
        if self.windows_ms is not None:
            for w0, w1 in self.windows_ms:
                if not np.isfinite(w0) or w0 < 0.0 or np.isnan(w1) or not (w0 < w1):
                    raise ValueError(f"Invalid window [{w0}, {w1}); require 0 <= start < end.")
        if self.spatial_reduction == "roi_subset" and not self.roi_indices:
            raise ValueError("roi_indices must be non-empty when spatial_reduction='roi_subset'.")
        if self.fcd_win_samples < 2 or self.fcd_step_samples < 1:
            raise ValueError("fcd_win_samples >= 2 and fcd_step_samples >= 1 required.")
        if self.stft_win_samples < 2 or self.stft_hop_samples < 1 or self.stft_f_max_hz <= 0.0:
            raise ValueError("Invalid STFT parameters.")
        if not np.isfinite(self.fc_shrinkage) or self.fc_shrinkage < 0.0 or self.fc_shrinkage >= 1.0:
            raise ValueError("fc_shrinkage must be finite and in [0, 1).")
        if self.welch_nperseg < 1:
            raise ValueError("welch_nperseg must be >= 1.")
        if not (self.welch_noverlap == -1 or (0 <= self.welch_noverlap < self.welch_nperseg)):
            raise ValueError("welch_noverlap must be -1 or in [0, welch_nperseg).")
        if not np.isfinite(self.soft_peak_temp) or self.soft_peak_temp <= 0.0:
            raise ValueError("soft_peak_temp must be finite and > 0.")

    def _build_params_dict(self, fs_val: float, times_ms=None) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "fs": float(fs_val),
            "bins": self.bins,
            "order": self.order,
            "burn_in_ms": self.burn_in_ms,
            "peak_threshold": self.peak_threshold,
            "peak_min_distance_ms": self.peak_min_distance_ms,
            "fcd_win_samples": self.fcd_win_samples,
            "fcd_step_samples": self.fcd_step_samples,
            "stft_win_samples": self.stft_win_samples,
            "stft_hop_samples": self.stft_hop_samples,
            "stft_f_max_hz": self.stft_f_max_hz,
            "fc_shrinkage": self.fc_shrinkage,
            "welch_nperseg": self.welch_nperseg,
            "welch_noverlap": self.welch_noverlap,
            "welch_log": self.welch_log,
            "soft_peak_temp": self.soft_peak_temp,
        }
        if self.has_band and self.lo is not None and self.hi is not None:
            d["lo"] = self.lo
            d["hi"] = self.hi
        if self.windows_ms is not None:
            d["windows_ms"] = self.windows_ms
        if self.sc_tril is not None:
            d["sc_tril"] = self.sc_tril
        if self.spatial_reduction is not None:
            d["spatial_reduction"] = self.spatial_reduction
        if self.roi_indices is not None:
            d["roi_indices"] = self.roi_indices
        if times_ms is not None:
            d["times_ms"] = times_ms
        return d

    def has_only_callables(self) -> bool:
        return any(callable(f) for ent in self._entries for f in ent["features"])

    def is_stft_only(self) -> bool:
        return (
            len(self._entries) == 1
            and self._entries[0]["features"] == ["stft_tokens"]
            and not self.windows_ms
        )

    def _has_high_order_moments(self) -> bool:
        """Return True if any entry requests ``moments`` with ``order > 4`` (Python-only)."""
        for ent in self._entries:
            ent_fp = ent.get("feature_params")
            ent_order = (
                int(ent_fp["order"])
                if isinstance(ent_fp, Mapping) and ent_fp.get("order") is not None
                else int(self.order)
            )
            if ent_order > 4 and any(f == "moments" for f in ent["features"]):
                return True
        return False

    def _normalize_single_trace(
        self,
        trace: np.ndarray,
        batch_first: Optional[bool],
        *,
        preserve_f32: bool = False,
    ) -> np.ndarray:
        """Normalize ``traces`` input to 5D ``(N, n_time, n_voi, n_space, n_modes)``."""
        if isinstance(trace, (list, tuple)):
            arrs = [
                self._normalize_single_trace(
                    np.asarray(x), batch_first=False, preserve_f32=preserve_f32
                )
                for x in trace
            ]
            return np.concatenate(arrs, axis=0)
        arr = _to_fp_array(trace, preserve_f32=preserve_f32)
        if arr.ndim == 5:
            return arr
        if arr.ndim == 4:
            # Standard TVB monitor output: (n_time, n_voi, n_space, n_modes)
            return arr[None, ...]
        if arr.ndim == 3:
            bf = True if batch_first is None else bool(batch_first)
            if bf:
                # (N, n_time, n_space)
                return arr[:, :, None, :, None]
            # (n_time, n_voi, n_space)
            return arr[None, :, :, :, None]
        if arr.ndim == 2:
            # (n_time, n_space)
            return arr[None, :, None, :, None]
        if arr.ndim == 1:
            return arr[None, :, None, None, None]
        raise ValueError(f"Unsupported trace shape {arr.shape}; expected 1D..5D.")

    def _entry_lookup_keys(self, entry_idx: int, ent: Mapping[str, Any]) -> List[Any]:
        keys: List[Any] = []
        mkey = ent["monitor"]
        if mkey is not None:
            keys.append(mkey)
        for ak in self._entry_monitor_aliases.get(entry_idx, ()):
            if ak not in keys:
                keys.append(ak)
        if mkey is None:
            if None not in keys:
                keys.append(None)
            if 0 not in keys:
                keys.append(0)
        elif entry_idx not in keys:
            keys.append(entry_idx)
        return keys

    def _resolve_fs_for_entry(
        self,
        entry_idx: int,
        ent: Mapping[str, Any],
        explicit_fs: Optional[Union[float, Mapping[Any, float]]] = None,
    ) -> float:
        mkey = ent["monitor"]
        keys = self._entry_lookup_keys(entry_idx, ent)
        allow_sole = mkey is None and len(self._entries) == 1
        if explicit_fs is not None:
            if isinstance(explicit_fs, Mapping):
                val = _lookup_map_key(explicit_fs, keys, allow_sole=allow_sole)
                if val is not None:
                    return float(val)
            else:
                return float(explicit_fs)
        if self.fs is not None:
            if isinstance(self.fs, Mapping):
                val = _lookup_map_key(self.fs, keys, allow_sole=allow_sole)
                if val is not None:
                    return float(val)
            else:
                return float(self.fs)
        if self.monitor_fs:
            val = _lookup_map_key(self.monitor_fs, keys, allow_sole=allow_sole)
            if val is not None:
                return float(val)
        return 1000.0

    def _resolve_times_for_entry(
        self,
        entry_idx: int,
        ent: Mapping[str, Any],
        sim_idx: int,
        tuple_times: Optional[Union[List[np.ndarray], Dict[Any, Any]]],
        explicit_times: Optional[Any],
    ) -> Optional[np.ndarray]:
        mkey = ent["monitor"]
        keys = self._entry_lookup_keys(entry_idx, ent)
        allow_sole = mkey is None and len(self._entries) == 1
        if isinstance(tuple_times, Mapping):
            t_entry = _lookup_map_key(tuple_times, keys, allow_sole=allow_sole)
            if t_entry is not None:
                return t_entry[sim_idx] if isinstance(t_entry, list) else t_entry
        elif isinstance(tuple_times, list) and tuple_times:
            return tuple_times[sim_idx]
        if explicit_times is not None:
            if isinstance(explicit_times, Mapping):
                t_entry = _lookup_map_key(explicit_times, keys, allow_sole=allow_sole)
                if t_entry is not None:
                    return np.asarray(t_entry, dtype=np.float64).ravel()
            else:
                return np.asarray(explicit_times, dtype=np.float64).ravel()
        if self.times_ms is not None:
            if isinstance(self.times_ms, Mapping):
                t_entry = _lookup_map_key(self.times_ms, keys, allow_sole=allow_sole)
                if t_entry is not None:
                    return np.asarray(t_entry, dtype=np.float64).ravel()
            else:
                return self.times_ms
        return None

    def _normalize_trace_and_times(
        self,
        obj: Any,
        batch_first: Optional[bool],
        *,
        preserve_f32: bool = False,
    ) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
        if _is_time_trace_pair(obj):
            t_arr = np.asarray(obj[0], dtype=np.float64).ravel()
            d_arr = _to_fp_array(obj[1], preserve_f32=preserve_f32)
            eff_bf = False if (batch_first is None and d_arr.ndim == 3) else batch_first
            return self._normalize_single_trace(d_arr, eff_bf, preserve_f32=preserve_f32), [t_arr]
        if isinstance(obj, (list, tuple)) and len(obj) > 0 and all(_is_time_trace_pair(el) for el in obj):
            arrs = []
            t_list = []
            for t_el, d_el in obj:
                t_list.append(np.asarray(t_el, dtype=np.float64).ravel())
                d_arr = _to_fp_array(d_el, preserve_f32=preserve_f32)
                eff_bf = False if (batch_first is None and d_arr.ndim == 3) else batch_first
                arrs.append(self._normalize_single_trace(d_arr, eff_bf, preserve_f32=preserve_f32))
            return np.concatenate(arrs, axis=0), t_list
        return self._normalize_single_trace(obj, batch_first, preserve_f32=preserve_f32), None

    def _normalize_transform_inputs(
        self,
        traces,
        batch_first: Optional[bool],
        *,
        preserve_f32: bool = False,
    ) -> Tuple[
        int,
        Optional[np.ndarray],
        Optional[Dict[Any, np.ndarray]],
        Optional[Union[List[np.ndarray], Dict[Any, List[np.ndarray]]]],
    ]:
        """Normalize scalar or mapping ``traces`` into 5D arrays and optional tuple times."""
        if isinstance(traces, Mapping):
            norm_traces: Dict[Any, np.ndarray] = {}
            t_map: Dict[Any, List[np.ndarray]] = {}
            for k, v in traces.items():
                arr_5d, t_list = self._normalize_trace_and_times(
                    v, batch_first, preserve_f32=preserve_f32
                )
                norm_traces[k] = np.ascontiguousarray(arr_5d) if preserve_f32 else arr_5d
                if t_list is not None:
                    t_map[k] = t_list
            n_sims = int(next(iter(norm_traces.values())).shape[0]) if norm_traces else 0
            return n_sims, None, norm_traces, (t_map if t_map else None)
        norm_single, t_list = self._normalize_trace_and_times(
            traces, batch_first, preserve_f32=preserve_f32
        )
        if preserve_f32:
            norm_single = np.ascontiguousarray(norm_single)
        return int(norm_single.shape[0]), norm_single, None, t_list

    def _resolve_entry_traces(
        self,
        entry_idx: int,
        ent: Mapping[str, Any],
        norm_single: Optional[np.ndarray],
        norm_traces: Optional[Dict[Any, np.ndarray]],
    ) -> np.ndarray:
        """Select the normalized 5D trace array corresponding to pipeline entry ``entry_idx``."""
        if norm_traces is None:
            assert norm_single is not None
            return norm_single
        mkey = ent["monitor"]
        ts_5d = _lookup_map_key(
            norm_traces,
            self._entry_lookup_keys(entry_idx, ent),
            allow_sole=(mkey is None and len(norm_traces) == 1),
        )
        if ts_5d is None:
            raise KeyError(
                f"Monitor {mkey!r} not found in traces mapping keys {list(norm_traces.keys())}."
            )
        return ts_5d

    def _resolve_entry_times_batch(
        self,
        entry_idx: int,
        ent: Mapping[str, Any],
        n_sims: int,
        n_time: int,
        tuple_times: Optional[Union[List[np.ndarray], Dict[Any, Any]]],
        explicit_times: Optional[Any],
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Resolve ``(times_ms, times_shared)`` for C++ ``PipelineBatchEntry``."""
        mkey = ent["monitor"]
        keys = self._entry_lookup_keys(entry_idx, ent)
        allow_sole = mkey is None and len(self._entries) == 1

        t_entry = None
        if isinstance(tuple_times, Mapping):
            t_entry = _lookup_map_key(tuple_times, keys, allow_sole=allow_sole)
        elif isinstance(tuple_times, list) and tuple_times:
            t_entry = tuple_times

        if t_entry is not None:
            if isinstance(t_entry, list):
                if n_sims == 0:
                    return None, True
                if len(t_entry) == 1 and n_sims == 1:
                    return np.ascontiguousarray(t_entry[0], dtype=np.float64).ravel(), True
                if len(t_entry) != n_sims:
                    raise ValueError(
                        f"Per-simulation tuple_times length {len(t_entry)} != n_sims {n_sims}."
                    )
                rows = []
                for t_el in t_entry:
                    t_1d = np.asarray(t_el, dtype=np.float64).ravel()
                    if t_1d.shape[0] != n_time:
                        raise ValueError(
                            f"times_ms length {t_1d.shape[0]} != n_time {n_time}."
                        )
                    rows.append(t_1d)
                return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float64), False
            return np.ascontiguousarray(t_entry, dtype=np.float64).ravel(), True

        t_shared = self._resolve_times_for_entry(entry_idx, ent, 0, None, explicit_times)
        if t_shared is None:
            return None, True
        return np.ascontiguousarray(t_shared, dtype=np.float64).ravel(), True

    @staticmethod
    def _segment_entry_features(feats: Sequence[Any]) -> List[Tuple[str, Any]]:
        """Partition entry features into contiguous built-in string runs and Python callables."""
        segments: List[Tuple[str, Any]] = []
        cur_cpp: List[str] = []
        for f in feats:
            if isinstance(f, str):
                cur_cpp.append(f)
            else:
                if cur_cpp:
                    segments.append(("cpp", cur_cpp))
                    cur_cpp = []
                segments.append(("py", f))
        if cur_cpp:
            segments.append(("cpp", cur_cpp))
        return segments

    def _finalize_transform_output(
        self,
        out_2d: np.ndarray,
        n_sims: int,
        feat_names_out: List[str],
        token_shape_out: Optional[Tuple[int, int]],
        flatten: Union[str, bool],
    ) -> np.ndarray:
        """Record pipeline metadata and optionally reshape unwindowed STFT tokens to 3D."""
        self.last_feature_names = feat_names_out
        self.last_token_shape = token_shape_out
        want_3d = flatten is False or (flatten == "auto" and self.is_stft_only())
        if (
            want_3d
            and token_shape_out is not None
            and token_shape_out[0] > 0
            and token_shape_out[1] > 0
        ):
            t_seq, d_tok = token_shape_out
            if out_2d.shape[1] == t_seq * d_tok:
                return out_2d.reshape(n_sims, t_seq, d_tok)
        return out_2d

    def _transform_python(
        self,
        traces,
        fs: Optional[Union[float, Mapping[Any, float]]] = None,
        times_ms=None,
        *,
        use_cpp: bool = True,
        batch_first: Optional[bool] = None,
        flatten: Union[str, bool] = "auto",
        nan_fill_value: Optional[float] = None,
    ) -> np.ndarray:
        """Evaluate all pipeline entries row-by-row via ``features.compute_features``."""
        from tvb.simulator.backend.cpp import features as feat_mod

        eff_fill = self.nan_fill_value if nan_fill_value is None else float(nan_fill_value)
        has_windows = bool(self.windows_ms)
        n_sims, norm_single, norm_traces, tuple_times = self._normalize_transform_inputs(
            traces, batch_first, preserve_f32=False
        )

        rows_out = []
        feat_names_out: Optional[List[str]] = None
        token_shape_out: Optional[Tuple[int, int]] = None

        for i in range(n_sims):
            row_chunks = []
            cur_names: List[str] = []
            sim_traces_finite = True
            for ei, ent in enumerate(self._entries):
                ts_5d = self._resolve_entry_traces(ei, ent, norm_single, norm_traces)

                ts_4d = ts_5d[i]  # (n_time, n_voi, n_space, n_modes)
                vois = ent["voi_indices"]
                if vois is not None:
                    ts_4d = np.take(ts_4d, vois, axis=1)
                if not np.all(np.isfinite(ts_4d)):
                    sim_traces_finite = False

                fs_ei = self._resolve_fs_for_entry(ei, ent, explicit_fs=fs)
                t_ei = self._resolve_times_for_entry(ei, ent, i, tuple_times, times_ms)
                pdict_ei = self._build_params_dict(fs_ei, times_ms=t_ei)

                res_pairs = feat_mod.compute_features(
                    ts_4d, ent["features"], use_cpp=use_cpp, **pdict_ei
                )
                for fname, val in res_pairs:
                    flat, tok_sh = _unwrap_py_feature_val(fname, val, has_windows)
                    if tok_sh is not None:
                        token_shape_out = tok_sh
                    row_chunks.append(flat)
                    if feat_names_out is None:
                        lbl = fname if isinstance(fname, str) else getattr(fname, "__name__", f"feat_{ei}")
                        _append_feature_names(cur_names, lbl, flat.size)
            if feat_names_out is None:
                feat_names_out = cur_names
            row_vec = np.concatenate(row_chunks) if row_chunks else np.empty(0, dtype=np.float64)
            if eff_fill is not None and sim_traces_finite:
                row_vec = np.where(np.isfinite(row_vec), row_vec, eff_fill)
            rows_out.append(row_vec)

        out_2d = np.vstack(rows_out).astype(np.float32) if rows_out else np.empty((0, 0), dtype=np.float32)
        return self._finalize_transform_output(
            out_2d,
            n_sims,
            feat_names_out or [],
            token_shape_out,
            flatten,
        )

    def _transform_cpp_batch(
        self,
        cpp_mod,
        traces,
        fs: Optional[Union[float, Mapping[Any, float]]],
        times_ms,
        *,
        use_cpp: bool,
        n_threads: int,
        batch_first: Optional[bool],
        flatten: Union[str, bool],
        nan_fill_value: Optional[float],
    ) -> np.ndarray:
        """Execute batched built-in features in C++ and interleave any Python callables."""
        eff_fill = self.nan_fill_value if nan_fill_value is None else float(nan_fill_value)
        n_sims, norm_single, norm_traces, tuple_times = self._normalize_transform_inputs(
            traces, batch_first, preserve_f32=True
        )
        if n_sims == 0:
            return self._finalize_transform_output(
                np.empty((0, 0), dtype=np.float32),
                0,
                [],
                None,
                flatten,
            )

        entry_segments = [
            self._segment_entry_features(ent["features"]) for ent in self._entries
        ]
        any_callables = any(
            kind == "py" for segs in entry_segments for kind, _ in segs
        )

        cpp_entries: List[Dict[str, Any]] = []
        ordered_slots: List[Tuple[str, Any, Any]] = []
        entry_runtime: List[Tuple[np.ndarray, Optional[List[int]], float, List[Tuple[int, Any]]]] = []

        for ei, ent in enumerate(self._entries):
            ts_5d = self._resolve_entry_traces(ei, ent, norm_single, norm_traces)
            vois = ent["voi_indices"]
            fs_ei = self._resolve_fs_for_entry(ei, ent, explicit_fs=fs)
            n_time = int(ts_5d.shape[1])
            t_arr, t_shared = self._resolve_entry_times_batch(
                ei, ent, n_sims, n_time, tuple_times, times_ms
            )

            segs = entry_segments[ei]
            if not any(kind == "cpp" for kind, _ in segs):
                # Callable-only monitor entry: check VOI-sliced finiteness in the C++ pass.
                fin_entry: Dict[str, Any] = {
                    "data": ts_5d,
                    "check_only_finiteness": True,
                }
                if vois is not None:
                    fin_entry["voi_indices"] = vois
                cpp_entries.append(fin_entry)

            py_slots_for_entry: List[Tuple[int, Any]] = []
            for kind, payload in segs:
                if kind == "cpp":
                    cpp_idx = len(cpp_entries)
                    fp_cpp = self._to_cpp_feature_params(
                        fs_ei, features=payload, cpp_mod=cpp_mod
                    )
                    c_entry: Dict[str, Any] = {
                        "data": ts_5d,
                        "feature_names": payload,
                        "feature_params": fp_cpp,
                        "times_shared": t_shared,
                    }
                    if vois is not None:
                        c_entry["voi_indices"] = vois
                    if t_arr is not None:
                        c_entry["times_ms"] = t_arr
                    cpp_entries.append(c_entry)
                    ordered_slots.append(("cpp", cpp_idx, payload))
                else:
                    slot_idx = len(ordered_slots)
                    ordered_slots.append(("py", ei, payload))
                    py_slots_for_entry.append((slot_idx, payload))

            entry_runtime.append((ts_5d, vois, fs_ei, py_slots_for_entry))

        res = cpp_mod.ir.extract_pipeline_batch(
            cpp_entries,
            n_sims,
            has_nan_fill=(not any_callables and eff_fill is not None),
            nan_fill_value=(0.0 if eff_fill is None else float(eff_fill)),
            n_threads=n_threads,
        )

        widths_all = res["entry_feature_widths"]
        if not any_callables:
            feat_names_out: List[str] = []
            for _kind, cpp_idx, seg_feats in ordered_slots:
                for lbl, w in zip(seg_feats, widths_all[cpp_idx]):
                    _append_feature_names(feat_names_out, lbl, int(w))
            return self._finalize_transform_output(
                res["features"],
                n_sims,
                feat_names_out,
                res["stft_token_shape"],
                flatten,
            )

        # Lazily import pure-Python/wrapped feature evaluator only when callables are present.
        from tvb.simulator.backend.cpp import features as feat_mod

        py_slot_rows: Dict[int, List[np.ndarray]] = {
            slot_idx: []
            for slot_idx, (kind, _a, _b) in enumerate(ordered_slots)
            if kind == "py"
        }
        has_windows = bool(self.windows_ms)
        py_token_shape: Optional[Tuple[int, int]] = None

        for i in range(n_sims):
            for ei, ent in enumerate(self._entries):
                ts_5d, vois, fs_ei, py_slots_for_entry = entry_runtime[ei]
                if not py_slots_for_entry:
                    continue
                ts_4d = np.asarray(ts_5d[i], dtype=np.float64)
                if vois is not None:
                    ts_4d = np.take(ts_4d, vois, axis=1)
                t_ei = self._resolve_times_for_entry(ei, ent, i, tuple_times, times_ms)
                pdict_ei = self._build_params_dict(fs_ei, times_ms=t_ei)
                for slot_idx, fn in py_slots_for_entry:
                    res_pairs = feat_mod.compute_features(
                        ts_4d, [fn], use_cpp=use_cpp, **pdict_ei
                    )
                    fname, val = res_pairs[0]
                    flat, tok_sh = _unwrap_py_feature_val(fname, val, has_windows)
                    if tok_sh is not None:
                        py_token_shape = tok_sh
                    py_slot_rows[slot_idx].append(flat)

        cpp_feats = res["features"]
        cpp_offsets = res["entry_offsets"]
        cpp_dims = res["entry_dims"]

        feat_names_out = []
        col_blocks: List[np.ndarray] = []
        for slot_idx, (kind, ref, payload) in enumerate(ordered_slots):
            if kind == "cpp":
                cpp_idx = ref
                off = int(cpp_offsets[cpp_idx])
                dim = int(cpp_dims[cpp_idx])
                col_blocks.append(cpp_feats[:, off : off + dim])
                for lbl, w in zip(payload, widths_all[cpp_idx]):
                    _append_feature_names(feat_names_out, lbl, int(w))
            else:
                ei = ref
                fn = payload
                block_f64 = np.vstack(py_slot_rows[slot_idx])
                col_blocks.append(block_f64.astype(np.float32))
                w_py = int(block_f64.shape[1])
                lbl = fn if isinstance(fn, str) else getattr(fn, "__name__", f"feat_{ei}")
                _append_feature_names(feat_names_out, lbl, w_py)

        out_2d = (
            np.concatenate(col_blocks, axis=1)
            if col_blocks
            else np.empty((n_sims, 0), dtype=np.float32)
        )
        if out_2d.dtype != np.float32:
            out_2d = out_2d.astype(np.float32)

        if eff_fill is not None:
            fin_mask = np.asarray(res["sim_finite"], dtype=bool)
            if np.any(fin_mask):
                fill_f32 = np.float32(eff_fill)
                out_2d[fin_mask] = np.where(
                    np.isfinite(out_2d[fin_mask]), out_2d[fin_mask], fill_f32
                )

        token_shape_out = (
            res["stft_token_shape"]
            if res["stft_token_shape"] is not None
            else py_token_shape
        )
        return self._finalize_transform_output(
            out_2d,
            n_sims,
            feat_names_out,
            token_shape_out,
            flatten,
        )

    def transform(
        self,
        traces,
        fs: Optional[Union[float, Mapping[Any, float]]] = None,
        times_ms=None,
        *,
        use_cpp: bool = True,
        backend: Optional[str] = None,
        n_threads: int = 0,
        batch_first: Optional[bool] = None,
        flatten: Union[str, bool] = "auto",
        nan_fill_value: Optional[float] = None,
    ) -> np.ndarray:
        """Extract flattened ``[N, F]`` features or ``[N, T, d_tok]`` tokens offline.

        Supports scalar or per-monitor mappings for ``fs`` and ``times_ms``,
        direct ``(t_ms, data)`` tuples in ``traces`` or mapping values, and
        optional ``nan_fill_value`` replacement on finite simulations.

        When ``backend`` is ``"cpp"`` or ``"auto"`` (with ``use_cpp=True``)
        and ``_cpp.ir.extract_pipeline_batch`` is available, dispatches
        built-in features in a single GIL-released C++ batch call (preserving
        ``float32`` inputs zero-copy), interleaving any custom Python
        callables if present. Otherwise falls back to
        ``tvb.simulator.backend.cpp.features.compute_features``.
        """
        if isinstance(n_threads, (bool, np.bool_)):
            raise TypeError(f"n_threads must be a non-negative integer, got {n_threads!r}.")
        n_threads = int(n_threads)
        if n_threads < 0:
            raise ValueError(f"n_threads must be >= 0, got {n_threads}.")
        if backend not in (None, "auto", "cpp", "numpy"):
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'auto', 'cpp', or 'numpy'."
            )
        if backend == "cpp" and not use_cpp:
            raise ValueError(
                "Conflicting arguments: backend='cpp' cannot be combined with use_cpp=False."
            )

        cpp_mod = _get_cpp()
        has_batch_cpp = (
            cpp_mod is not None
            and hasattr(cpp_mod, "ir")
            and hasattr(cpp_mod.ir, "extract_pipeline_batch")
        )
        if backend == "cpp":
            if not has_batch_cpp:
                raise RuntimeError(
                    "Requested backend='cpp', but C++ extension '_cpp.ir.extract_pipeline_batch' is unavailable."
                )
            use_cpp_eff = True
            run_cpp_batch = True
        elif backend == "numpy" or not use_cpp:
            use_cpp_eff = False
            run_cpp_batch = False
        else:
            use_cpp_eff = True
            run_cpp_batch = has_batch_cpp and not self._has_high_order_moments()

        if run_cpp_batch:
            return self._transform_cpp_batch(
                cpp_mod,
                traces,
                fs=fs,
                times_ms=times_ms,
                use_cpp=use_cpp_eff,
                n_threads=n_threads,
                batch_first=batch_first,
                flatten=flatten,
                nan_fill_value=nan_fill_value,
            )
        return self._transform_python(
            traces,
            fs=fs,
            times_ms=times_ms,
            use_cpp=use_cpp_eff,
            batch_first=batch_first,
            flatten=flatten,
            nan_fill_value=nan_fill_value,
        )

    def _to_cpp_feature_params(
        self,
        fs_val: float,
        features: Optional[Sequence[Any]] = None,
        cpp_mod=None,
    ):
        cpp = cpp_mod if cpp_mod is not None else _get_cpp()
        if cpp is None:
            raise ImportError("C++ extension '_cpp.ir' is unavailable.")
        ir = cpp.ir
        opts = self._build_params_dict(fs_val)
        has_band = bool(self.has_band and self.lo is not None and self.hi is not None)
        opts["has_band"] = has_band
        if not has_band:
            if self.lo is not None:
                opts["lo"] = self.lo
            if self.hi is not None:
                opts["hi"] = self.hi
        if self.feature_params.get("feature") == "surrogates" or (
            features is not None and len(features) == 1 and features[0] == "surrogates"
        ):
            opts["feature"] = "surrogates"
            if "temp" in self.feature_params:
                opts["temp"] = self.feature_params["temp"]
        return ir.FeatureParams.from_options(opts, features=features)

    def _estimate_spec_dim(self, cm, fnames: Sequence[str], vois: Optional[Sequence[int]]) -> int:
        """Compute static flattened feature width when independent of ``n_steps``; else ``-1``."""
        if any(fn in ("psd_raw", "welch_psd", "spectral_coherence", "stft_tokens") for fn in fnames):
            return -1
        n_voi = len(vois) if vois else int(cm.n_voi)
        n_sp = _eff_space(self.spatial_reduction, int(cm.n_space), self.roi_indices)
        n_modes = int(cm.n_out_modes)
        n_pairs = (n_sp * (n_sp - 1) // 2) if n_sp >= 2 else 0
        n_win = max(1, len(self.windows_ms)) if self.windows_ms else 1

        cpp = _get_cpp()
        ir = getattr(cpp, "ir", None) if cpp is not None else None
        if (
            ir is not None
            and hasattr(ir, "resolve_feature_layout")
            and hasattr(ir, "get_feature_spec")
            and int(self.order) >= 0
            and n_sp >= 0
        ):
            ns_eff = max(0, n_voi * n_sp * n_modes)
            ng = max(0, n_voi * n_modes)
            total = 0
            for fn in fnames:
                if not isinstance(fn, str):
                    return -1
                sp = ir.get_feature_spec(fn)
                if (
                    sp is None
                    or not sp.supports_pipeline
                    or sp.canonical_name != fn
                    or (fn == "moments" and int(self.order) > 4)
                ):
                    return -1
                fl = ir.resolve_feature_layout(
                    fn,
                    order=int(self.order),
                    n_sp_eff=int(n_sp),
                    n_pairs_eff=int(n_pairs),
                    ns_eff=int(ns_eff),
                    ng=int(ng),
                )
                total += n_win * int(fl.per_win)
            return int(total)

        total = 0
        for fn in fnames:
            if not isinstance(fn, str):
                return -1
            if fn in _SCALAR_FEATURES:
                d_f = n_win * n_voi * n_sp * n_modes
            elif fn in ("fc_tril", "fc_fisher_z", "band_coherence"):
                d_f = n_win * n_voi * n_pairs * n_modes
            elif fn == "fc_eigenspectrum":
                d_f = n_win * n_voi * n_sp * n_modes
            elif fn == "fc_sc_corr":
                d_f = n_win * n_voi * n_modes
            elif fn in ("fc_summary", "fcd_summary"):
                d_f = n_win * 5 * n_voi * n_modes
            elif fn == "kuramoto_sync":
                d_f = n_win * 2 * n_voi * n_modes
            elif fn == "temporal_moments":
                d_f = n_win * 5 * n_voi * n_sp * n_modes
            elif fn in ("moments", "spectrum_moments"):
                d_f = n_win * (self.order + 1) * n_voi * n_sp * n_modes
            elif fn == "spectrum_stats":
                d_f = n_win * 3 * n_voi * n_sp * n_modes
            else:
                return -1
            total += d_f
        return int(total)

    def _ensure_mc_cpp_supported(self) -> None:
        """Raise NotImplementedError when the pipeline requires Python-only execution."""
        if self.has_only_callables():
            raise NotImplementedError(
                "Custom Python callable features cannot run online in C++ MonteCarloSweepRunner."
            )
        if self._has_high_order_moments():
            raise NotImplementedError(
                "Feature 'moments' with order > 4 is Python-only and cannot run online in C++ MonteCarloSweepRunner."
            )

    def compile_mc_specs(
        self,
        *,
        mon_plan=None,
        monitor_registry: Optional[list] = None,
    ) -> list:
        """Build ``list[_cpp.infer.McFeatureSpec]`` with resolved monitor indices and dims."""
        cpp = _get_cpp()
        if cpp is None:
            raise ImportError("C++ extension '_cpp.infer' is unavailable.")
        self._ensure_mc_cpp_supported()

        specs = []
        offset = 0
        offset_known = mon_plan is not None

        resolved_mon_fs: Dict[Any, float] = {}
        self._entry_monitor_aliases = {}

        for ei, ent in enumerate(self._entries):
            mkey = ent["monitor"]
            resolved = self._resolve_entry_monitor(
                ei, mkey, monitor_registry, strict=True
            )
            mi, canonical_name, raw_name = resolved

            aliases: List[Any] = [mi]
            for cand in (canonical_name, raw_name):
                if cand is not None and cand not in aliases:
                    aliases.append(cand)
            self._entry_monitor_aliases[ei] = aliases

            if mon_plan is not None and (mi < 0 or mi >= len(mon_plan.monitors)):
                raise IndexError(
                    f"Monitor index {mi} out of range for MonitorPlan (len={len(mon_plan.monitors)})."
                )

            explicit_fs_val = None
            if isinstance(self.fs, Mapping):
                lookup_keys = [mkey] if mkey is not None else []
                lookup_keys.extend(aliases)
                explicit_fs_val = _lookup_map_key(
                    self.fs, lookup_keys, allow_sole=(mkey is None and len(self._entries) == 1)
                )
            elif self.fs is not None:
                explicit_fs_val = float(self.fs)

            if explicit_fs_val is not None:
                eff_fs = float(explicit_fs_val)
            elif mon_plan is not None:
                cm = mon_plan.monitors[mi]
                period_ms = float(cm.period) if float(cm.period) > 0.0 else float(cm.clock_dt)
                eff_fs = (1000.0 / period_ms) if period_ms > 0.0 else 1.0
            else:
                eff_fs = 1000.0

            resolved_mon_fs[mi] = float(eff_fs)
            if mkey is not None and not isinstance(mkey, (int, np.integer)):
                resolved_mon_fs[str(mkey)] = float(eff_fs)
            if canonical_name is not None:
                resolved_mon_fs[str(canonical_name)] = float(eff_fs)

            fp = self._to_cpp_feature_params(eff_fs, features=ent["features"])
            vois = ent["voi_indices"] or []

            if mon_plan is not None:
                cm = mon_plan.monitors[mi]
                spec_dim = self._estimate_spec_dim(cm, ent["features"], vois)
            else:
                spec_dim = -1

            if offset_known and spec_dim >= 0:
                exp_off = offset
                exp_dim = spec_dim
                offset += spec_dim
            else:
                exp_off = offset if offset_known else -1
                exp_dim = spec_dim
                offset_known = False

            specs.append(
                cpp.infer.McFeatureSpec(
                    monitor_idx=mi,
                    voi_indices=vois,
                    feature_names=ent["features"],
                    feature_params=fp,
                    expected_offset=exp_off,
                    expected_dim=exp_dim,
                )
            )
        if resolved_mon_fs:
            self.monitor_fs.update(resolved_mon_fs)
        return specs

    @staticmethod
    def _parse_int_monitor_key(mkey: Any) -> Optional[int]:
        if isinstance(mkey, (int, np.integer)) and not isinstance(mkey, bool):
            return int(mkey)
        if isinstance(mkey, str):
            s = mkey.strip()
            if s.isdigit():
                return int(s)
        return None

    @staticmethod
    def _entry_from_registry_index(
        idx: int, monitor_registry: Optional[list]
    ) -> Tuple[int, Optional[str], Optional[str]]:
        if monitor_registry and 0 <= idx < len(monitor_registry):
            entry = monitor_registry[idx]
            return idx, entry.get("canonical"), entry.get("raw_name")
        return idx, None, None

    @classmethod
    def _resolve_named_monitor_with_registry(
        cls,
        mkey: Any,
        monitor_registry: list,
        *,
        strict: bool,
    ) -> Optional[Tuple[int, Optional[str], Optional[str]]]:
        from tvb.simulator.backend.mosaic_common import _lookup_monitor_entry

        found = _lookup_monitor_entry(monitor_registry, str(mkey))
        if found is not None:
            return int(found["index"]), found.get("canonical"), found.get("raw_name")
        parsed_idx = cls._parse_int_monitor_key(mkey)
        if parsed_idx is not None:
            return cls._entry_from_registry_index(parsed_idx, monitor_registry)
        if strict:
            raise ValueError(
                f"Unknown monitor {mkey!r} in FeaturePipeline; "
                f"available: {[e['canonical'] for e in monitor_registry]}."
            )
        return None

    @classmethod
    def _resolve_entry_monitor(
        cls,
        entry_idx: int,
        mkey: Any,
        monitor_registry: Optional[list],
        *,
        strict: bool,
    ) -> Optional[Tuple[int, Optional[str], Optional[str]]]:
        """Resolve a pipeline entry monitor key to ``(index, canonical_name, raw_name)``."""
        if mkey is None:
            return cls._entry_from_registry_index(0, monitor_registry)
        if isinstance(mkey, (int, np.integer)) and not isinstance(mkey, bool):
            return cls._entry_from_registry_index(int(mkey), monitor_registry)
        if monitor_registry is not None:
            return cls._resolve_named_monitor_with_registry(
                mkey, monitor_registry, strict=strict
            )
        parsed_idx = cls._parse_int_monitor_key(mkey)
        if parsed_idx is not None:
            return parsed_idx, None, None
        if strict:
            raise ValueError(
                f"Cannot resolve monitor name {mkey!r} without monitor_registry."
            )
        return entry_idx, None, None

    def _record_monitor_fs(
        self,
        monitor_fs_by_idx: Mapping[int, float],
        monitor_registry: Optional[list] = None,
    ) -> None:
        """Persist per-monitor sampling rates resolved during Python execution."""
        for ei, ent in enumerate(self._entries):
            mkey = ent["monitor"]
            resolved = self._resolve_entry_monitor(
                ei, mkey, monitor_registry, strict=False
            )
            if resolved is None:
                continue
            mi, canonical_name, raw_name = resolved

            aliases: List[Any] = [mi]
            for cand in (canonical_name, raw_name):
                if cand is not None and cand not in aliases:
                    aliases.append(cand)
            self._entry_monitor_aliases[ei] = aliases
            if mi in monitor_fs_by_idx:
                fs_val = float(monitor_fs_by_idx[mi])
                self.monitor_fs[mi] = fs_val
                if mkey is not None and not isinstance(mkey, (int, np.integer)):
                    self.monitor_fs[str(mkey)] = fs_val
                if canonical_name is not None:
                    self.monitor_fs[str(canonical_name)] = fs_val

    def to_dict(self) -> dict:
        """Serialize this feature pipeline to a JSON-compatible dictionary."""
        fs_ser = (
            {str(k): float(v) for k, v in self.fs.items()}
            if isinstance(self.fs, Mapping)
            else self.fs
        )
        mon_fs_ser = (
            {str(k): float(v) for k, v in self.monitor_fs.items()}
            if self.monitor_fs
            else None
        )
        if isinstance(self.times_ms, Mapping):
            times_ser = {str(k): np.asarray(v, dtype=np.float64).tolist() for k, v in self.times_ms.items()}
        elif self.times_ms is not None:
            times_ser = self.times_ms.tolist()
        else:
            times_ser = None
        return _json_sanitize({
            "features": self.features,
            "feature_params": dict(self.feature_params),
            "monitor_names": self.monitor_names,
            "voi_indices": self.voi_indices,
            "fs": fs_ser,
            "monitor_fs": mon_fs_ser,
            "times_ms": times_ser,
            "nan_fill_value": self.nan_fill_value,
            "bins": self.bins,
            "order": self.order,
            "lo": self.lo,
            "hi": self.hi,
            "has_band": self.has_band,
            "burn_in_ms": self.burn_in_ms,
            "windows_ms": [list(w) for w in self.windows_ms] if self.windows_ms is not None else None,
            "peak_threshold": self.peak_threshold,
            "peak_min_distance_ms": self.peak_min_distance_ms,
            "sc_tril": self.sc_tril.tolist() if self.sc_tril is not None else None,
            "fcd_win_samples": self.fcd_win_samples,
            "fcd_step_samples": self.fcd_step_samples,
            "stft_win_samples": self.stft_win_samples,
            "stft_hop_samples": self.stft_hop_samples,
            "stft_f_max_hz": self.stft_f_max_hz,
            "fc_shrinkage": self.fc_shrinkage,
            "welch_nperseg": self.welch_nperseg,
            "welch_noverlap": self.welch_noverlap,
            "welch_log": self.welch_log,
            "soft_peak_temp": self.soft_peak_temp,
            "spatial_reduction": self.spatial_reduction,
            "roi_indices": self.roi_indices,
        })

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeaturePipeline":
        """Reconstruct a :class:`FeaturePipeline` from :meth:`to_dict` output."""
        fp = dict(data.get("feature_params") or {})
        for k in ("fs", "monitor_fs", "times_ms", "nan_fill_value", "bins", "order", "lo", "hi", "has_band"):
            if data.get(k) is not None and k not in fp:
                fp[k] = data[k]
        return cls(
            features=data["features"],
            feature_params=fp or None,
            monitor_names=data.get("monitor_names"),
            voi_indices=data.get("voi_indices"),
            burn_in_ms=data.get("burn_in_ms", 0.0),
            windows_ms=data.get("windows_ms"),
            peak_threshold=data.get("peak_threshold", 0.0),
            peak_min_distance_ms=data.get("peak_min_distance_ms", 10.0),
            sc_tril=data.get("sc_tril"),
            fcd_win_samples=data.get("fcd_win_samples", 10),
            fcd_step_samples=data.get("fcd_step_samples", 2),
            stft_win_samples=data.get("stft_win_samples", 64),
            stft_hop_samples=data.get("stft_hop_samples", 32),
            stft_f_max_hz=data.get("stft_f_max_hz", 60.0),
            spatial_reduction=data.get("spatial_reduction"),
            roi_indices=data.get("roi_indices"),
            fs=data.get("fs"),
            times_ms=data.get("times_ms"),
            nan_fill_value=data.get("nan_fill_value"),
            fc_shrinkage=data.get("fc_shrinkage", DEFAULT_FC_SHRINKAGE),
            welch_nperseg=data.get("welch_nperseg", DEFAULT_WELCH_NPERSEG),
            welch_noverlap=data.get("welch_noverlap", DEFAULT_WELCH_NOVERLAP),
            welch_log=data.get("welch_log", DEFAULT_WELCH_LOG),
            soft_peak_temp=data.get("soft_peak_temp", DEFAULT_SOFT_PEAK_TEMP),
        )

    def _visual_entry_blocks(self):
        entry_blocks = []
        total_feats = 0
        single_unlabeled = len(self._entries) == 1
        for entry in self._entries:
            mon = entry.get("monitor")
            feats = entry.get("features", [])
            vois = entry.get("voi_indices")
            feat_labels = [
                getattr(f, "__name__", type(f).__name__) if callable(f) else str(f)
                for f in feats
            ]
            total_feats += len(feat_labels)
            if single_unlabeled and mon is None:
                entry_blocks.extend(VisualBlock("single", (), names=fname, status="neutral") for fname in feat_labels)
                continue
            e_details: Dict[str, Any] = {"features": ", ".join(feat_labels)}
            if vois is not None:
                e_details["voi_indices"] = format_value(vois)
            extra = f" (+{len(feat_labels) - 3})" if len(feat_labels) > 3 else ""
            entry_blocks.append(
                VisualBlock(
                    "single",
                    (),
                    names=f"monitor: {mon}" if mon is not None else "default monitor",
                    subtitles=", ".join(feat_labels[:3]) + extra,
                    details=e_details,
                    status="neutral",
                )
            )
        return entry_blocks, total_feats

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        details: Dict[str, Any] = {"burn_in_ms": f"{format_value(self.burn_in_ms)} ms"}
        for attr in ("windows_ms", "fs", "nan_fill_value", "roi_indices", "voi_indices"):
            val = getattr(self, attr, None)
            if val is not None:
                details[attr] = format_value(val)
        if self.spatial_reduction is not None:
            details["spatial_reduction"] = self.spatial_reduction
        if self.last_token_shape is not None:
            details["last_token_shape"] = str(self.last_token_shape)

        entry_blocks, total_feats = self._visual_entry_blocks()

        sub_parts = [f"{total_feats} features"]
        if self.burn_in_ms > 0:
            sub_parts.append(f"burn_in={format_value(self.burn_in_ms)} ms")
        if self.spatial_reduction:
            sub_parts.append(self.spatial_reduction)

        return VisualBlock(
            "parallel",
            entry_blocks,
            title="FeaturePipeline",
            subtitles=", ".join(sub_parts),
            details=details,
            status="neutral",
            dash_wrapped=True,
        )


def _is_mosaic_simulator(obj) -> bool:
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

    return isinstance(obj, MosaicSimulator)


def _is_network_set(obj) -> bool:
    from tvb.simulator.mosaic.network import NetworkSet

    return isinstance(obj, NetworkSet)


def _is_classic_simulator(obj) -> bool:
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    return isinstance(obj, ClassicSimulator)


def _normalize_classic_mc_param_key(sim, key: str) -> str:
    """Map Classic ``Simulator`` parameter shorthands onto ``ir_adapters`` canonical keys."""
    from tvb.simulator.backend.mosaic_common import _NAMED_PARAM_ALIASES

    k = str(key)
    if k in _NAMED_PARAM_ALIASES or k in ("cv", "conduction_speed", "noise_scale"):
        return k
    if "." not in k:
        return f"classic.{k}"
    head, _rest = k.split(".", 1)
    if head == "nsig" and len(k.split(".")) == 2:
        return f"classic.{k}"
    return k


def _resolve_mc_override_targets(
    target_obj,
    net_spec,
    compiled_net,
    mon_specs,
    pnames: Sequence[str],
    *,
    is_classic: bool,
    monitors=None,
    subnet_monitors=None,
) -> list:
    """Resolve parameter names into ``McOverrideTarget``s via ``lower_sweep_overrides``."""
    cpp = _get_cpp()
    ir = cpp.ir
    McOverrideTarget = cpp.infer.McOverrideTarget
    from tvb.simulator.backend.cpp import ir_adapters

    targets = []
    for raw_k in pnames:
        k_str = str(raw_k)
        eff_k = _normalize_classic_mc_param_key(target_obj, k_str) if is_classic else k_str
        ovs_k = ir_adapters.lower_sweep_overrides(
            target_obj,
            net_spec,
            compiled_net,
            {eff_k: [1.0]},
            monitors=monitors,
            mon_specs=mon_specs,
            subnet_monitors=subnet_monitors,
        )
        if not ovs_k:
            raise ValueError(f"Parameter {k_str!r} did not resolve to any override.")
        if any(ov.target == ir.OverrideTarget.DerivedData for ov in ovs_k):
            raise NotImplementedError(
                f"Parameter {k_str!r} requires DerivedData recomputation unsupported by C++ MonteCarloSweepRunner."
            )
        for ov in ovs_k:
            if ov.target == ir.OverrideTarget.CouplingParam and ov.param_idx == 0:
                pspec = net_spec.projections[ov.index]
                if pspec.coupling_kind == ir.CouplingKind.SigmoidalJansenRitLegacy:
                    if is_classic:
                        cfun_obj = getattr(target_obj, "coupling", None)
                    else:
                        proj_obj = next(
                            (
                                e["proj"]
                                for e in _build_projection_registry_safe(target_obj)
                                if e["index"] == ov.index
                            ),
                            None,
                        )
                        cfun_obj = getattr(proj_obj, "cfun", None) if proj_obj is not None else None
                    if cfun_obj is not None and bool(
                        np.asarray(getattr(cfun_obj, "use_classic", 1)).ravel()[0]
                    ):
                        raise NotImplementedError(
                            "SigmoidalJansenRit(use_classic=True).a requires squared pre-scaling; use Python fallback or use_classic=False."
                        )

        if len(ovs_k) > 1:
            if not all(ov.target == ir.OverrideTarget.ProjectionCv for ov in ovs_k):
                raise ValueError(
                    f"Parameter {k_str!r} resolved to multiple overrides {[ov.target for ov in ovs_k]}; "
                    "expected a single target per prior dimension."
                )
            ov0 = ovs_k[0]
            targets.append(
                McOverrideTarget(
                    target=ov0.target,
                    target_idx=ov0.index,
                    param_idx=ov0.param_idx,
                    node_idx=ov0.node_idx,
                    stim_idx=ov0.stim_idx,
                    extra_target_indices=[int(o.index) for o in ovs_k[1:]],
                )
            )
        else:
            ov = ovs_k[0]
            targets.append(
                McOverrideTarget(
                    target=ov.target,
                    target_idx=ov.index,
                    param_idx=ov.param_idx,
                    node_idx=ov.node_idx,
                    stim_idx=ov.stim_idx,
                )
            )
    return targets


def available_inference_params(
    simulator_or_net,
    *,
    monitors: Optional[Sequence] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
):
    """List valid SBI parameter names for a Mosaic or Classic TVB simulator.

    Returns a grouped :class:`~tvb.simulator.backend.params_catalog.ParamsCatalog`.
    """
    from tvb.simulator.backend.cpp import ir_adapters
    from tvb.simulator.backend.mosaic_common import (
        _NAMED_PARAM_ALIASES,
        _build_monitor_registry,
    )
    from tvb.simulator.backend.params_catalog import ParamsCatalog
    from tvb.simulator.integrators import IntegratorStochastic
    from tvb.simulator.mosaic.network import (
        _CFUN_SWEEP_ATTRS,
        _STRUCTURAL_MODEL_SWEEP_PARAMS,
    )

    cpp = _get_cpp()
    ir = cpp.ir if cpp is not None else None

    if _is_mosaic_simulator(simulator_or_net) or _is_network_set(simulator_or_net):
        if _is_mosaic_simulator(simulator_or_net):
            net = simulator_or_net.nets
            if net is None:
                raise ValueError("mosaic.Simulator.nets must be set.")
            eff_mons = list(monitors) if monitors is not None else (
                list(simulator_or_net.monitors) if simulator_or_net.monitors else None
            )
        else:
            net = simulator_or_net
            eff_mons = list(monitors) if monitors is not None else None
        net.configure()
        eff_sm = dict(subnet_monitors) if subnet_monitors is not None else (
            {
                sn.name: [rec.monitor for rec in sn.monitors]
                for sn in net.subnets
                if getattr(sn, "monitors", None)
            }
            or None
        )
        raw_cat = net.available_sweep_params(monitors=eff_mons, subnet_monitors=eff_sm)
        acc = {
            "coupling": list(raw_cat.get("coupling", [])),
            "projection": list(raw_cat.get("projection", [])),
            "model": list(raw_cat.get("model", [])),
            "stimulus": list(raw_cat.get("stimulus", [])),
            "noise": list(raw_cat.get("noise", [])),
        }
        annotations: Dict[str, str] = {}
        section_notes: Dict[str, str] = {}
        for p in acc["projection"]:
            if p.endswith(".cv"):
                annotations[p] = "conduction velocity"
        for p in acc["coupling"]:
            if p in ("cv", "conduction_speed"):
                annotations[p] = "conduction velocity broadcast"
        if ir is not None:
            for sn in net.subnets:
                mname = type(sn.model).__name__
                if ir.find_model_by_name(mname) is None:
                    continue
                prefix = f"{sn.name}."
                for mp in acc["model"]:
                    if mp.startswith(prefix):
                        pname = mp[len(prefix) :]
                        if ir.classify_sweep_param(mname, pname) == ir.SweepParamClass.DerivedRecompute:
                            annotations[mp] = "Python MC only: derived recompute"
        if len(net.subnets) == 1:
            section_notes["model"] = "[note: 'model.<param>' and '<param>[i]' also accepted]"
        else:
            section_notes["model"] = "[note: per-node '<subnet>.<param>[i]' supported]"
        return ParamsCatalog(
            acc,
            annotations=annotations,
            section_notes=section_notes,
            title="Available inference parameters",
        )

    if _is_classic_simulator(simulator_or_net):
        sim = simulator_or_net
        model = getattr(sim, "model", None)
        cfun = getattr(sim, "coupling", None)
        conn = getattr(sim, "connectivity", None)
        eff_mons = list(monitors) if monitors is not None else list(getattr(sim, "monitors", None) or ())

        acc = {
            "coupling": [],
            "projection": [],
            "model": [],
            "stimulus": [],
            "noise": [],
        }
        annotations = {}
        section_notes = {
            "model": "[note: bare '<param>', 'classic.<param>', and '<param>[i]' also accepted]",
            "projection": "[note: single-projection 'coupling.<attr>' aliases also accepted]",
        }

        if model is not None:
            mname = type(model).__name__
            structural = set()
            for cls in type(model).__mro__:
                structural.update(_STRUCTURAL_MODEL_SWEEP_PARAMS.get(cls.__name__, ()))
            p_all = getattr(model, "parameter_names", None)
            g_names = list(getattr(model, "global_parameter_names", None) or ())
            s_names = list(getattr(model, "spatial_parameter_names", None) or ())
            if g_names or s_names:
                gs = set(g_names) | set(s_names)
                names = (
                    [p for p in p_all if p in gs]
                    if p_all is not None
                    else g_names + [p for p in s_names if p not in set(g_names)]
                )
            else:
                names = p_all or ()
            has_ir = ir is not None and ir.find_model_by_name(mname) is not None
            for p in names:
                if p in structural:
                    continue
                if has_ir and ir.is_discrete_param(ir.find_model_by_name(mname).id, p):
                    continue
                mpath = f"model.{p}"
                acc["model"].append(mpath)
                if has_ir and ir.classify_sweep_param(mname, p) == ir.SweepParamClass.DerivedRecompute:
                    annotations[mpath] = "Python MC only: derived recompute"

        avail_cfun_attrs = set()
        if cfun is not None:
            cfun_cls = type(cfun).__name__
            known_attrs = _CFUN_SWEEP_ATTRS.get(cfun_cls)
            attrs = known_attrs if known_attrs is not None else (getattr(cfun, "parameter_names", None) or ())
            for attr in attrs:
                avail_cfun_attrs.add(attr)
                acc["projection"].append(f"connectivity.{attr}")
        acc["projection"].append("connectivity.scale")

        tlen = getattr(conn, "tract_lengths", None) if conn is not None else None
        has_delays = tlen is not None and bool(np.any(np.asarray(tlen) != 0))
        if has_delays:
            avail_cfun_attrs.add("cv")
            cvp = "connectivity.cv"
            acc["projection"].append(cvp)
            annotations[cvp] = "conduction velocity"

        for alias, spec in _NAMED_PARAM_ALIASES.items():
            if spec["attr"] in avail_cfun_attrs:
                acc["coupling"].append(alias)
        if has_delays:
            for cva in ("cv", "conduction_speed"):
                acc["coupling"].append(cva)
                annotations[cva] = "conduction velocity"

        if getattr(sim, "stimulus", None) is not None:
            acc["stimulus"].extend(["stim.scale", "stimulus.scale"])

        integ = getattr(sim, "integrator", None)
        if isinstance(integ, IntegratorStochastic) and getattr(integ, "noise", None) is not None:
            acc["noise"].extend(["noise_scale", "nsig"])
            if model is not None:
                nonint = set(getattr(model, "non_integrated_variables", None) or ())
                for sv in (getattr(model, "state_variables", None) or ()):
                    if sv not in nonint:
                        acc["noise"].append(f"nsig.{sv}")

        if eff_mons:
            mon_reg = _build_monitor_registry(monitors=eff_mons)
            for me in mon_reg:
                if getattr(me["monitor"], "obsnoise", None) is not None:
                    acc["noise"].append(f"{me['canonical']}.obsnoise_scale")

        return ParamsCatalog(
            acc,
            annotations=annotations,
            section_notes=section_notes,
            title="Available inference parameters",
        )

    raise TypeError(
        "available_inference_params() expects a mosaic.NetworkSet, mosaic.Simulator, or "
        f"classic tvb.simulator.Simulator, got {type(simulator_or_net).__name__}."
    )


def _prepare_mosaic_mc_lowering(
    net,
    *,
    monitors,
    fallback_monitors,
    n_steps: Optional[int],
    eff_len: float,
    profile,
    ir,
    ir_adapters,
    validate_multi_dt,
):
    """Configure a Mosaic ``NetworkSet``, normalize monitor overrides, and lower to C++ IR."""
    net.configure()
    dt0 = validate_multi_dt(net)
    if n_steps is not None:
        eff_steps = int(n_steps)
    elif eff_len > 0.0:
        eff_steps = int(math.ceil(eff_len / dt0))
    else:
        eff_steps = 0
    if monitors is not None:
        eff_monitors = list(monitors)
    elif fallback_monitors:
        eff_monitors = list(fallback_monitors)
    else:
        eff_monitors = None
    subnet_monitors = {
        sn.name: [rec.monitor for rec in sn.monitors]
        for sn in net.subnets
        if getattr(sn, "monitors", None)
    } or None
    if eff_monitors is not None and len(eff_monitors) == 0 and subnet_monitors is None:
        eff_monitors = None
    prof = ir_adapters._resolve_mosaic_profile(profile or ir.ScientificProfile.UnifiedV2)
    net_spec, mon_specs = ir_adapters.lower_mosaic_network(
        net,
        monitors=eff_monitors,
        subnet_monitors=subnet_monitors,
        profile=prof,
        nstep=eff_steps,
        rng_mode="philox",
    )
    return dt0, eff_steps, eff_monitors, subnet_monitors, net_spec, mon_specs


def _clone_monitors_preserving_gain(monitors: Sequence[Any]) -> List[Any]:
    """Deep-copy monitors while preserving any explicit ``_gain`` matrix."""
    cloned: List[Any] = []
    for m_obj in monitors:
        m_copy = copy.deepcopy(m_obj)
        if getattr(m_obj, "_gain", None) is not None:
            m_copy.gain = np.asarray(m_obj._gain).copy()
            m_copy._gain_is_explicit = bool(getattr(m_obj, "_gain_is_explicit", True))
        cloned.append(m_copy)
    return cloned


def compile_simulator_for_mc(
    simulator_or_net,
    param_names: Sequence[str],
    feature_pipeline: Optional[FeaturePipeline] = None,
    *,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    monitors: Optional[Sequence] = None,
    profile=None,
) -> Tuple[Any, list, list, Dict[str, Any]]:
    """Compile a Mosaic ``NetworkSet``/``Simulator`` or classic ``Simulator``
    for C++ ``MonteCarloSweepRunner`` execution.

    Returns
    -------
    compiled_net : _cpp.ir.CompiledNetwork
    override_targets : list[_cpp.infer.McOverrideTarget]
    mc_feature_specs : list[_cpp.infer.McFeatureSpec]
    sim_config_dict : dict
        Contains ``monitor_plan``, ``n_steps``, ``dt``, ``simulation_length``,
        ``param_names``, ``monitor_names``, ``initial_states``, ``kind``,
        and ``simulator_gid``.
    """
    cpp = _get_cpp()
    if cpp is None:
        raise ImportError(
            "C++ extension '_cpp' is required by compile_simulator_for_mc."
        )
    ir = cpp.ir
    McOverrideTarget = cpp.infer.McOverrideTarget
    from tvb.simulator.backend.cpp import ir_adapters
    from tvb.simulator.backend.mosaic_common import _build_monitor_registry, _validate_multi_dt

    if feature_pipeline is None:
        feature_pipeline = FeaturePipeline(["mean", "std"])
    feature_pipeline._ensure_mc_cpp_supported()

    pnames = [str(p) for p in param_names]
    if not pnames:
        raise ValueError("param_names must not be empty.")

    if _is_mosaic_simulator(simulator_or_net):
        sim = simulator_or_net
        if sim.nets is None:
            raise ValueError("mosaic.Simulator.nets must be set.")
        net = sim.nets
        eff_len = (
            float(simulation_length)
            if simulation_length is not None
            else float(sim.simulation_length)
        )
        dt0, eff_steps, eff_monitors, subnet_monitors, net_spec, mon_specs = (
            _prepare_mosaic_mc_lowering(
                net,
                monitors=monitors,
                fallback_monitors=sim.monitors,
                n_steps=n_steps,
                eff_len=eff_len,
                profile=profile,
                ir=ir,
                ir_adapters=ir_adapters,
                validate_multi_dt=_validate_multi_dt,
            )
        )
        kind = "mosaic"
        init_states = None
        sim_gid = str(getattr(sim, "gid", "") or getattr(net, "gid", ""))
    elif _is_network_set(simulator_or_net):
        net = simulator_or_net
        eff_len = float(simulation_length) if simulation_length is not None else 0.0
        dt0, eff_steps, eff_monitors, subnet_monitors, net_spec, mon_specs = (
            _prepare_mosaic_mc_lowering(
                net,
                monitors=monitors,
                fallback_monitors=None,
                n_steps=n_steps,
                eff_len=eff_len,
                profile=profile,
                ir=ir,
                ir_adapters=ir_adapters,
                validate_multi_dt=_validate_multi_dt,
            )
        )
        kind = "mosaic"
        init_states = None
        sim_gid = str(getattr(net, "gid", ""))
    elif _is_classic_simulator(simulator_or_net):
        sim = simulator_or_net
        if getattr(sim, "history", None) is None or getattr(sim, "current_state", None) is None:
            sim.configure()
        sim_eff = sim
        if monitors is not None:
            sim_eff = copy.copy(sim)
            sim_eff.monitors = _clone_monitors_preserving_gain(monitors)
            sim_eff._configure_monitors()
        dt0 = float(sim_eff.integrator.dt)
        eff_len = float(simulation_length) if simulation_length is not None else float(sim_eff.simulation_length)
        eff_steps = int(n_steps) if n_steps is not None else (int(math.ceil(eff_len / dt0)) if eff_len > 0.0 else 0)
        prof = (
            ir_adapters.resolve_classic_profile(profile)[0]
            if profile is not None
            else ir.ScientificProfile.UnifiedV2
        )
        ok, reasons = ir_adapters.check_classic_cpp_support(
            sim_eff, profile=prof, rng_mode="philox"
        )
        if not ok:
            raise NotImplementedError(
                f"Classic Simulator is not supported by C++ IR: {'; '.join(reasons)}"
            )
        net_spec, mon_specs, eff_steps = ir_adapters.lower_classic_simulator(
            sim_eff,
            simulation_length=eff_len if eff_len > 0.0 else None,
            n_steps=n_steps,
            profile=prof,
            rng_mode="philox",
        )
        # Clear captured MT state & init_eta so Philox MC noise is deterministic per row.
        sns = list(net_spec.subnets)
        sns[0].noise.has_mt_state = False
        sns[0].noise.init_eta = np.empty(0, dtype=np.float64)
        net_spec.subnets = sns
        for ms in mon_specs:
            if ms.obsnoise.kind != ir_adapters._noise_kind_disabled():
                ms.obsnoise.has_mt_state = False
                ms.obsnoise.init_eta = np.empty(0, dtype=np.float64)
        compiled_net = ir.compile_network(net_spec)
        mon_plan = ir.plan_monitors(compiled_net, mon_specs)
        eff_cl_mons = list(sim_eff.monitors or ())
        override_targets = _resolve_mc_override_targets(
            sim_eff,
            net_spec,
            compiled_net,
            mon_specs,
            pnames,
            is_classic=True,
            monitors=eff_cl_mons,
        )
        mon_reg = _build_monitor_registry(monitors=eff_cl_mons)
        mc_feature_specs = feature_pipeline.compile_mc_specs(
            mon_plan=mon_plan,
            monitor_registry=mon_reg,
        )
        init_states = None
        if getattr(sim_eff, "current_state", None) is not None and np.all(np.isfinite(sim_eff.current_state)):
            init_states = [np.ascontiguousarray(sim_eff.current_state, dtype=np.float32)]
        sim_cfg = {
            "kind": "classic",
            "dt": dt0,
            "n_steps": int(eff_steps),
            "simulation_length": float(eff_steps * dt0) if eff_steps > 0 else float(eff_len),
            "param_names": pnames,
            "monitor_names": [e["canonical"] for e in mon_reg],
            "monitor_plan": mon_plan,
            "initial_states": init_states,
            "simulator_gid": str(getattr(sim, "gid", "")),
            "monitor_periods": [float(cm.period) for cm in mon_plan.monitors],
        }
        return compiled_net, override_targets, mc_feature_specs, sim_cfg
    else:
        raise TypeError(
            "simulator_or_net must be a mosaic.NetworkSet, mosaic.Simulator, or classic tvb.simulator.Simulator; "
            f"got {type(simulator_or_net).__name__}."
        )

    # Clear MT state & init_eta for deterministic per-row Philox execution.
    subnets_s = list(net_spec.subnets)
    for sn_s in subnets_s:
        sn_s.noise.has_mt_state = False
        sn_s.noise.init_eta = np.empty(0, dtype=np.float64)
    net_spec.subnets = subnets_s
    for ms in mon_specs:
        if ms.obsnoise.kind != ir_adapters._noise_kind_disabled():
            ms.obsnoise.has_mt_state = False
            ms.obsnoise.init_eta = np.empty(0, dtype=np.float64)

    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)

    override_targets = _resolve_mc_override_targets(
        net,
        net_spec,
        compiled_net,
        mon_specs,
        pnames,
        is_classic=False,
        monitors=eff_monitors,
        subnet_monitors=subnet_monitors,
    )

    has_py_monitors = eff_monitors is not None or subnet_monitors is not None
    mon_reg = _build_monitor_registry(
        monitors=(eff_monitors if has_py_monitors else mon_specs),
        subnet_monitors=(subnet_monitors if has_py_monitors else None),
        network_set=net,
    )
    mc_feature_specs = feature_pipeline.compile_mc_specs(
        mon_plan=mon_plan,
        monitor_registry=mon_reg,
    )

    sim_cfg = {
        "kind": kind,
        "dt": dt0,
        "n_steps": int(eff_steps),
        "simulation_length": float(eff_steps * dt0) if eff_steps > 0 else float(eff_len),
        "param_names": pnames,
        "monitor_names": [e["canonical"] for e in mon_reg],
        "monitor_plan": mon_plan,
        "initial_states": init_states,
        "simulator_gid": sim_gid,
        "monitor_periods": [float(cm.period) for cm in mon_plan.monitors],
    }
    return compiled_net, override_targets, mc_feature_specs, sim_cfg


def _build_projection_registry_safe(net):
    from tvb.simulator.backend.mosaic_common import _build_projection_registry

    return _build_projection_registry(net)
