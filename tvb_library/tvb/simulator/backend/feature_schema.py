# -*- coding: utf-8 -*-
"""Canonical feature schema shared across TVB backend, inference, and fitting.

Queries ``tvb.simulator.backend.cpp._cpp.ir`` when the compiled C++ extension is
available, with an identical pure-Python (stdlib + NumPy) fallback when absent.
To preserve strict import isolation, this module MUST NOT trigger imports of
``tvb.simulator.backend.cpp.backend``, ``tvb.simulator.backend.cpp.ir_adapters``,
``tvb.simulator.mosaic``, ``tvb.simulator.fit``, ``tvb.inference``,
``tvb.interfaces``, or ``tvb.core``.
It provides a single source of truth for feature names, canonical defaults,
differentiability metadata, option-alias normalization, Welch window resolution,
and sampling-rate inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Canonical defaults shared by C++, FeaturePipeline, features.py & Fit
# ---------------------------------------------------------------------------

DEFAULT_FC_SHRINKAGE: float = 0.05
DEFAULT_WELCH_NPERSEG: int = 256
DEFAULT_WELCH_NOVERLAP: int = -1  # < 0 => eff_nperseg // 2
DEFAULT_WELCH_LOG: bool = False
DEFAULT_SOFT_PEAK_TEMP: float = 1.0
DEFAULT_FCD_WIN_SAMPLES: int = 10
DEFAULT_FCD_STEP_SAMPLES: int = 2
DEFAULT_LOG_EPS: float = 1e-12
DEFAULT_REG_EPS: float = 1e-6


@dataclass(frozen=True)
class FeatureSpec:
    """Canonical metadata entry for a TVB summary / fitting feature."""

    canonical_name: str
    supports_pipeline: bool = True
    supports_fit_target: bool = True
    is_differentiable: bool = True
    min_space: int = 1
    differentiable_alternative: Optional[str] = None


_PY_SPECS = (
    # Tier-1 time-domain scalars & multi-component moments
    FeatureSpec("mean", True, True, True, 1),
    FeatureSpec("var", True, True, True, 1),
    FeatureSpec("std", True, True, True, 1),
    FeatureSpec("min", True, False, False, 1, "surrogates"),
    FeatureSpec("max", True, False, False, 1, "surrogates"),
    FeatureSpec("rms", True, True, True, 1),
    FeatureSpec("abs_energy", True, True, True, 1),
    FeatureSpec("average_power", True, True, True, 1),
    FeatureSpec("log_power", True, True, True, 1),
    FeatureSpec("auc", True, True, True, 1),
    FeatureSpec("auc_trapz", True, True, True, 1),
    FeatureSpec("zero_crossing", True, False, False, 1, "surrogates"),
    FeatureSpec("burstiness", True, False, False, 1, "temporal_moments"),
    FeatureSpec("skewness", True, True, True, 1),
    FeatureSpec("kurtosis", True, True, True, 1),
    FeatureSpec("centroid", True, True, True, 1),
    FeatureSpec("temporal_centroid", True, True, True, 1),
    FeatureSpec("spectral_centroid", True, True, True, 1),
    FeatureSpec("moments", True, True, True, 1),
    FeatureSpec("temporal_moments", True, True, True, 1),
    # Order / histogram statistics
    FeatureSpec("median", True, False, False, 1, "surrogates"),
    FeatureSpec("mad", True, True, True, 1),
    FeatureSpec("median_abs_dev", True, True, True, 1),
    FeatureSpec("iqr", True, True, True, 1),
    FeatureSpec("entropy", True, False, False, 1, "temporal_moments or welch_psd"),
    # Peak statistics
    FeatureSpec("n_peaks", True, False, False, 1, "soft_peak_freq or surrogates"),
    FeatureSpec("first_peak_time", True, False, False, 1, "soft_peak_freq or temporal_centroid"),
    FeatureSpec("mean_ibi", True, False, False, 1, "soft_peak_freq"),
    # Connectivity / synchrony
    FeatureSpec("fc", False, True, True, 2),
    FeatureSpec("fc_tril", True, True, True, 2),
    FeatureSpec("fc_corrcoef_tril", False, True, True, 2),
    FeatureSpec("fc_fisher_z", True, True, True, 2),
    FeatureSpec("fc_summary", True, True, True, 2),
    FeatureSpec("fc_sc_corr", True, True, True, 2),
    FeatureSpec("fc_eigenspectrum", True, True, True, 2),
    FeatureSpec("fcd_summary", True, True, True, 3),
    FeatureSpec("fcd_wasserstein", False, True, True, 3),
    FeatureSpec("kuramoto_sync", True, True, True, 2),
    FeatureSpec("kuramoto", False, True, True, 2),
    # Frequency / time-frequency
    FeatureSpec("welch_psd", True, True, True, 1),
    FeatureSpec("psd_raw", True, True, True, 1),
    FeatureSpec("periodogram_psd", False, True, True, 1),
    FeatureSpec("psd", False, True, True, 1),
    FeatureSpec("spectrum_stats", True, False, False, 1, "temporal_moments or welch_psd"),
    FeatureSpec("spectrum_auc", True, False, False, 1, "welch_psd"),
    FeatureSpec("spectrum_moments", True, False, False, 1, "welch_psd"),
    FeatureSpec("soft_peak_freq", True, True, True, 1),
    FeatureSpec("spectral_coherence", True, True, True, 2),
    FeatureSpec("coherence", False, True, True, 2),
    FeatureSpec("band_coherence", True, True, True, 2),
    FeatureSpec("stft_tokens", True, False, False, 1, "welch_psd or spectral_coherence"),
    # Fit-only differentiable surrogates
    FeatureSpec("surrogates", False, True, True, 1),
)

_PY_FEATURE_SPECS: Dict[str, FeatureSpec] = {sp.canonical_name: sp for sp in _PY_SPECS}

_PY_CANONICAL_ALIASES: Dict[str, str] = {
    "mean_abs_dev": "mad",
    "kuramoto": "kuramoto_sync",
    "coherence": "spectral_coherence",
    "fc_corrcoef_tril": "fc_tril",
}

_PY_FS_REQUIRED_FEATURES = frozenset({
    "welch_psd",
    "psd_raw",
    "periodogram_psd",
    "psd",
    "spectrum_stats",
    "spectrum_auc",
    "spectrum_moments",
    "spectral_centroid",
    "soft_peak_freq",
    "spectral_coherence",
    "coherence",
    "band_coherence",
    "stft_tokens",
})


def _get_cpp_ir() -> Any:
    """Return ``_cpp.ir`` when the C++ extension is available, else ``None``."""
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

        return getattr(_cpp, "ir", None)
    except Exception:
        return None


def _spec_from_cpp(cpp_sp: Any) -> FeatureSpec:
    """Convert a ``_cpp.ir.FeatureSpec`` binding into :class:`FeatureSpec`."""
    return FeatureSpec(
        canonical_name=str(cpp_sp.canonical_name),
        supports_pipeline=bool(cpp_sp.supports_pipeline),
        supports_fit_target=bool(cpp_sp.supports_fit_target),
        is_differentiable=bool(cpp_sp.is_differentiable),
        min_space=int(cpp_sp.min_space),
        differentiable_alternative=cpp_sp.differentiable_alternative,
    )


def _load_schema_tables() -> Tuple[Tuple[FeatureSpec, ...], Dict[str, FeatureSpec], Dict[str, str], frozenset]:
    ir_mod = _get_cpp_ir()
    if (
        ir_mod is not None
        and hasattr(ir_mod, "list_features")
        and hasattr(ir_mod, "feature_aliases")
    ):
        cpp_list = ir_mod.list_features()
        specs = tuple(_spec_from_cpp(sp) for sp in cpp_list)
        spec_map = {sp.canonical_name: sp for sp in specs}
        aliases = {str(k): str(v) for k, v in ir_mod.feature_aliases().items()}
        fs_req = frozenset(str(sp.canonical_name) for sp in cpp_list if sp.requires_fs)
        return specs, spec_map, aliases, fs_req
    return (
        _PY_SPECS,
        dict(_PY_FEATURE_SPECS),
        dict(_PY_CANONICAL_ALIASES),
        _PY_FS_REQUIRED_FEATURES,
    )


_SPECS, FEATURE_SPECS, _CANONICAL_ALIASES, _FS_REQUIRED_FEATURES = _load_schema_tables()


def get_feature_spec(name: str) -> Optional[FeatureSpec]:
    """Return :class:`FeatureSpec` for *name* (or ``None`` if unknown)."""
    key = str(name)
    ir_mod = _get_cpp_ir()
    if ir_mod is not None and hasattr(ir_mod, "get_feature_spec"):
        cpp_sp = ir_mod.get_feature_spec(key)
        if cpp_sp is None:
            return None
        return FEATURE_SPECS.get(cpp_sp.canonical_name) or _spec_from_cpp(cpp_sp)
    if key in FEATURE_SPECS:
        return FEATURE_SPECS[key]
    canon = _CANONICAL_ALIASES.get(key)
    return FEATURE_SPECS.get(canon) if canon is not None else None


def canonicalize_feature_name(name: str) -> str:
    """Resolve thin aliases to their canonical feature name."""
    key = str(name)
    ir_mod = _get_cpp_ir()
    if ir_mod is not None and hasattr(ir_mod, "canonicalize_feature_name"):
        return str(ir_mod.canonicalize_feature_name(key))
    return _CANONICAL_ALIASES.get(key, key)


def _numeric_equal(a: Any, b: Any) -> bool:
    """Compare two converted option values (with small tolerance for finite floats)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        if np.isfinite(fa) and np.isfinite(fb):
            return abs(fa - fb) <= 1e-12
        return fa == fb
    return a == b


def _sync_option_pair(
    opt: Dict[str, Any],
    canon_key: str,
    alias_key: str,
    converter: Any,
) -> None:
    """Synchronize ``canon_key`` and ``alias_key`` in-place, treating ``None`` as unset.

    Raises ``ValueError`` when both keys are explicitly set (non-``None``) to
    conflicting values.
    """
    c_raw = opt.get(canon_key)
    a_raw = opt.get(alias_key)
    if c_raw is not None and a_raw is not None:
        c_val = converter(c_raw)
        a_val = converter(a_raw)
        if not _numeric_equal(c_val, a_val):
            raise ValueError(
                f"Conflicting feature options: {canon_key}={c_raw!r} vs {alias_key}={a_raw!r}"
            )
        opt[canon_key] = c_val
        opt[alias_key] = c_val
    elif c_raw is not None:
        c_val = converter(c_raw)
        opt[canon_key] = c_val
        opt[alias_key] = c_val
    elif a_raw is not None:
        a_val = converter(a_raw)
        opt[canon_key] = a_val
        opt[alias_key] = a_val


def normalize_feature_options(
    options: Optional[Mapping[str, Any]],
    feature: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize interchangeable option aliases between C++ pipeline & Fit.

    Bidirectionally populates paired option keys so downstream C++ and Python
    layers see consistent values regardless of caller spelling:
    - ``shrinkage`` <-> ``fc_shrinkage`` (defaults to ``0.05`` for ``fc_fisher_z``)
    - ``nperseg`` <-> ``welch_nperseg``
    - ``noverlap`` <-> ``welch_noverlap``
    - ``log_psd`` <-> ``welch_log``
    - ``temp`` <-> ``soft_peak_temp`` (except when feature is ``surrogates``)
    - ``window_len`` <-> ``fcd_win_samples``
    - ``window_step`` <-> ``fcd_step_samples``
    - ``band=(lo, hi)`` -> ``lo``, ``hi``

    ``None`` values are treated as unset. Conflicting non-``None`` values across
    an alias pair raise :class:`ValueError`.
    """
    opt: Dict[str, Any] = dict(options or {})

    # band=(lo, hi) -> lo, hi (None treated as unset; conflicts raise ValueError)
    band_raw = opt.get("band")
    if band_raw is not None:
        if isinstance(band_raw, (str, bytes)):
            raise ValueError(f"band option must be a 2-tuple (lo, hi), got {band_raw!r}")
        try:
            band_seq = list(band_raw)
        except TypeError as exc:
            raise ValueError(
                f"band option must be a 2-tuple (lo, hi), got {band_raw!r}"
            ) from exc
        if len(band_seq) != 2:
            raise ValueError(f"band option must be a 2-tuple (lo, hi), got {band_raw!r}")
        b_lo = float(band_seq[0])
        b_hi = float(band_seq[1])
        lo_raw = opt.get("lo")
        hi_raw = opt.get("hi")
        if lo_raw is not None:
            lo_val = float(lo_raw)
            if not _numeric_equal(lo_val, b_lo):
                raise ValueError(
                    f"Conflicting feature options: band[0]={b_lo!r} vs lo={lo_raw!r}"
                )
            opt["lo"] = lo_val
        else:
            opt["lo"] = b_lo
        if hi_raw is not None:
            hi_val = float(hi_raw)
            if not _numeric_equal(hi_val, b_hi):
                raise ValueError(
                    f"Conflicting feature options: band[1]={b_hi!r} vs hi={hi_raw!r}"
                )
            opt["hi"] = hi_val
        else:
            opt["hi"] = b_hi

    # Shrinkage <-> fc_shrinkage
    _sync_option_pair(opt, "fc_shrinkage", "shrinkage", float)

    fname = str(feature) if feature is not None else ""
    if fname == "fc_fisher_z":
        sh_raw = opt.get("fc_shrinkage")
        if sh_raw is None:
            sh_raw = opt.get("shrinkage")
        sh = DEFAULT_FC_SHRINKAGE if sh_raw is None else float(sh_raw)
        opt["shrinkage"] = sh
        opt["fc_shrinkage"] = sh

    # Welch nperseg / noverlap / log_psd <-> welch_*
    _sync_option_pair(opt, "welch_nperseg", "nperseg", int)
    _sync_option_pair(opt, "welch_noverlap", "noverlap", int)
    _sync_option_pair(opt, "welch_log", "log_psd", bool)

    # Softmax temperature (do not conflate with surrogates' own temperature)
    if fname != "surrogates":
        _sync_option_pair(opt, "soft_peak_temp", "temp", float)

    # FCD windowing
    _sync_option_pair(opt, "fcd_win_samples", "window_len", int)
    _sync_option_pair(opt, "fcd_step_samples", "window_step", int)

    # Spatial reduction normalization (preserve non-string enum values)
    sr_raw = opt.get("spatial_reduction")
    if isinstance(sr_raw, str):
        sr = sr_raw.strip().lower()
        opt["spatial_reduction"] = None if sr in ("", "none") else sr

    return opt


def validate_feature_options(
    options: Optional[Mapping[str, Any]],
    features: Optional[Union[str, Iterable[Any]]] = None,
) -> Dict[str, Any]:
    """Normalize and validate canonical feature options shared across C++ and Python.

    Checks:
    - ``0.0 <= fc_shrinkage < 1.0`` (finite)
    - ``soft_peak_temp > 0.0`` (finite)
    - ``welch_nperseg >= 1``
    - ``welch_noverlap == -1`` or ``0 <= welch_noverlap < welch_nperseg``
    - ``fs > 0.0`` (finite) when spectral or coherence features are requested
    """
    opt = normalize_feature_options(options)

    sh_raw = opt.get("fc_shrinkage")
    fc_shrinkage = DEFAULT_FC_SHRINKAGE if sh_raw is None else float(sh_raw)
    if not np.isfinite(fc_shrinkage) or fc_shrinkage < 0.0 or fc_shrinkage >= 1.0:
        raise ValueError(
            f"fc_shrinkage must be finite and in [0, 1); got {fc_shrinkage!r}"
        )

    temp_raw = opt.get("soft_peak_temp")
    soft_peak_temp = DEFAULT_SOFT_PEAK_TEMP if temp_raw is None else float(temp_raw)
    if not np.isfinite(soft_peak_temp) or soft_peak_temp <= 0.0:
        raise ValueError(
            f"soft_peak_temp must be finite and > 0; got {soft_peak_temp!r}"
        )

    np_raw = opt.get("welch_nperseg")
    welch_nperseg = DEFAULT_WELCH_NPERSEG if np_raw is None else int(np_raw)
    if welch_nperseg < 1:
        raise ValueError(f"welch_nperseg must be >= 1; got {welch_nperseg!r}")

    nov_raw = opt.get("welch_noverlap")
    welch_noverlap = DEFAULT_WELCH_NOVERLAP if nov_raw is None else int(nov_raw)
    if not (welch_noverlap == -1 or (0 <= welch_noverlap < welch_nperseg)):
        raise ValueError(
            f"welch_noverlap must be -1 or in [0, welch_nperseg); "
            f"got welch_noverlap={welch_noverlap!r}, welch_nperseg={welch_nperseg!r}"
        )

    fcd_win_raw = opt.get("fcd_win_samples")
    fcd_win_samples = DEFAULT_FCD_WIN_SAMPLES if fcd_win_raw is None else int(fcd_win_raw)
    if fcd_win_samples < 2:
        raise ValueError(
            f"fcd_win_samples must be >= 2; got {fcd_win_samples!r}"
        )

    fcd_step_raw = opt.get("fcd_step_samples")
    fcd_step_samples = DEFAULT_FCD_STEP_SAMPLES if fcd_step_raw is None else int(fcd_step_raw)
    if fcd_step_samples < 1:
        raise ValueError(
            f"fcd_step_samples must be >= 1; got {fcd_step_samples!r}"
        )

    stft_win_raw = opt.get("stft_win_samples")
    if stft_win_raw is not None:
        stft_win_samples = int(stft_win_raw)
        if stft_win_samples < 2:
            raise ValueError(
                f"stft_win_samples must be >= 2; got {stft_win_samples!r}"
            )

    stft_hop_raw = opt.get("stft_hop_samples")
    if stft_hop_raw is not None:
        stft_hop_samples = int(stft_hop_raw)
        if stft_hop_samples < 1:
            raise ValueError(
                f"stft_hop_samples must be >= 1; got {stft_hop_samples!r}"
            )

    stft_fmax_raw = opt.get("stft_f_max_hz")
    if stft_fmax_raw is not None:
        stft_f_max_hz = float(stft_fmax_raw)
        if not np.isfinite(stft_f_max_hz) or stft_f_max_hz <= 0.0:
            raise ValueError(
                f"stft_f_max_hz must be finite and > 0; got {stft_fmax_raw!r}"
            )

    if features is not None:
        feat_iter = [features] if isinstance(features, str) else list(features)
        needs_fs = any(
            isinstance(f, str)
            and (f in _FS_REQUIRED_FEATURES or canonicalize_feature_name(f) in _FS_REQUIRED_FEATURES)
            for f in feat_iter
        )
        if needs_fs:
            fs_raw = opt.get("fs")
            if isinstance(fs_raw, Mapping):
                for fk, fv in fs_raw.items():
                    fval = float(fv)
                    if not np.isfinite(fval) or fval <= 0.0:
                        raise ValueError(
                            f"fs for {fk!r} must be finite and > 0 for spectral/coherence features; got {fv!r}"
                        )
            else:
                fs_val = 1.0 if fs_raw is None else float(fs_raw)
                if not np.isfinite(fs_val) or fs_val <= 0.0:
                    raise ValueError(
                        f"fs must be finite and > 0 for spectral/coherence features; got {fs_raw!r}"
                    )

    return opt


def _py_resolve_welch_window(
    n_time: int,
    nperseg: int = DEFAULT_WELCH_NPERSEG,
    noverlap: int = DEFAULT_WELCH_NOVERLAP,
) -> Tuple[int, int]:
    """Pure-Python fallback for Welch window resolution."""
    nt = max(1, int(n_time))
    req_np = int(nperseg) if int(nperseg) > 0 else DEFAULT_WELCH_NPERSEG
    eff_nperseg = max(1, min(nt, req_np))
    if int(noverlap) < 0:
        eff_noverlap = eff_nperseg // 2
    else:
        eff_noverlap = min(int(noverlap), max(0, eff_nperseg - 1))
    return eff_nperseg, eff_noverlap


def resolve_welch_window(
    n_time: int,
    nperseg: int = DEFAULT_WELCH_NPERSEG,
    noverlap: int = DEFAULT_WELCH_NOVERLAP,
) -> Tuple[int, int]:
    """Resolve effective ``(nperseg, noverlap)`` for a time series of length ``n_time``."""
    ir_mod = _get_cpp_ir()
    if ir_mod is not None and hasattr(ir_mod, "resolve_welch_window"):
        eff_np, eff_nov = ir_mod.resolve_welch_window(
            int(n_time), int(nperseg), int(noverlap)
        )
        return int(eff_np), int(eff_nov)
    return _py_resolve_welch_window(n_time, nperseg=nperseg, noverlap=noverlap)


def select_freq_band_mask(
    freqs: np.ndarray,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Return boolean mask over *freqs* matching ``lo <= freqs <= hi`` if bounded."""
    if lo is None or hi is None:
        return None
    f = np.asarray(freqs, dtype=np.float64)
    return (f >= float(lo) - 1e-12) & (f <= float(hi) + 1e-12)


def infer_fs_hz_from_times_ms(times_ms: Any, default_fs: float = 1000.0) -> float:
    """Infer sampling rate in Hz from a millisecond time grid ``times_ms``."""
    if times_ms is None:
        return float(default_fs)
    t = np.asarray(times_ms, dtype=np.float64).ravel()
    if t.size < 2:
        return float(default_fs)
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0.0)]
    if dt.size == 0:
        return float(default_fs)
    med_dt = float(np.median(dt))
    return (1000.0 / med_dt) if (np.isfinite(med_dt) and med_dt > 0.0) else float(default_fs)
