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

"""Data-feature computation over monitor / time-series output.

Chosen subset of the feature taxonomy in the VBI project
(https://github.com/ins-amu/vbi, Apache-2.0) that is easiest to vendor --
all pure NumPy/SciPy, no Java/JIDT jar and no external ML package.  The
functions operate on a time series produced by a monitor and return one
scalar per (region, mode[, lane]) so results can be indexed into a
feature table aligned with a sweep.

Authorization note
------------------
The *taxonomy* and *semantics* follow VBI's ``vbi/feature_extraction``
(Apache License 2.0).  The implementations below are written for this
backend (they operate directly on the backend's monitor-output layout) and
are intentionally dependency-free.  Skipped from VBI as "not easiest to
vendor": Java/JIDT-backed ``calc_te``/``calc_mi``, ``catch22``, ``hmm_stat``.
"""

from __future__ import annotations

from collections.abc import Mapping
import sys

import numpy as np

__all__ = [
    "FEATURES",
    "EXTENDED_FEATURES",
    "ALL_FEATURES",
    "compute_feature",
    "compute_features",
    "feature_table",
    "abs_energy", "average_power", "log_power", "auc", "auc_trapz", "calc_var", "calc_std",
    "calc_mean", "calc_centroid", "temporal_centroid", "spectral_centroid",
    "calc_kurtosis", "calc_skewness",
    "calc_max", "calc_min", "calc_median", "mean_abs_dev",
    "median_abs_dev", "rms", "interq_range", "zero_crossing",
    "calc_entropy", "calc_moments", "temporal_moments", "burstiness",
    "spectrum_stats", "spectrum_auc", "spectrum_moments", "psd_raw",
    "welch_psd", "soft_peak_freq", "spectral_coherence", "band_coherence",
    "n_peaks", "first_peak_time", "mean_ibi",
    "fc_tril", "fc_fisher_z", "fc_summary", "fc_sc_corr", "fc_eigenspectrum",
    "fcd_summary", "kuramoto_sync", "stft_tokens",
]


# ------------------------------------------------------------------ #
# layout helpers
# ------------------------------------------------------------------ #
def _as_timeremoved(ts, indices=None):
    """Normalize a time series to (leading..., n_samples) over the LAST axis.

    Monitor output arrives as (n_samples, ...) with TIME first (the TVB
    convention); the VBI taxonomy wants time last.  We move the time axis
    to the end so every feature reduces along ``axis=-1`` and returns one
    scalar per leading element (region, mode, lane, ...).

    Parameters
    ----------
    ts : np.ndarray
        Either ``(n_samples, ...)`` (time first) or ``(..., n_samples)``
        (time last).  Ambiguity is resolved by treating the input as time
        first (TVB monitor convention), which is what this package feeds in.
    indices : list of int, optional
        Subset of regions to retain over the leading region axis.
    """
    ts = np.asarray(ts, dtype=np.float64)
    if ts.ndim == 1:
        # a single time series (time first): give it a singleton region
        # axis so the series stays ONE element after the move below and
        # every feature reduces over the whole series (not per sample)
        ts = ts[:, None]
    if indices is not None:
        # regions live on axis 1 of the time-first layout (axis 0 is time)
        ts = np.take(ts, indices, axis=1)
    # move time axis (0) to the end
    ts = np.moveaxis(ts, 0, -1)
    if ts.shape[-1] == 0:
        return None
    return ts


def _sanitize_series(d):
    """Isolate nonfinite series along the trailing axis.

    Returns ``(d_clean, bad_mask)`` where ``bad_mask`` is ``None`` when every
    series is finite, or a boolean array of shape ``d.shape[:-1]`` marking
    series containing at least one ``NaN`` or ``Inf`` (replaced with ``0.0``
    in ``d_clean`` so vectorized reducers run cleanly without corrupting
    finite siblings).
    """
    bad = ~np.all(np.isfinite(d), axis=-1)
    if not np.any(bad):
        return d, None
    return np.where(bad[..., None], 0.0, d), bad


def _mask_nonfinite(res, bad, component_axis=None):
    """Write ``np.nan`` into output entries corresponding to nonfinite series."""
    out = np.asarray(res, dtype=np.float64)
    if bad is None:
        return out
    out = out.copy()
    if component_axis is None:
        out[bad] = np.nan
    elif component_axis == 0:
        out[:, bad] = np.nan
    elif component_axis == -1:
        out[bad, :] = np.nan
    else:
        raise ValueError(f"Unsupported component_axis {component_axis!r}")
    return out


def _safe(fn=None, *, component_axis=None):
    """Wrap fn(c, **kw) so empty inputs yield NaN and nonfinite series are
    isolated per series without tainting finite siblings."""
    import functools

    def _decorator(func):
        @functools.wraps(func)
        def _wrapped(ts, indices=None, **kw):
            d = _as_timeremoved(ts, indices)
            if d is None:
                return np.nan
            d_clean, bad = _sanitize_series(d)
            return _mask_nonfinite(
                func(d_clean, **kw), bad, component_axis=component_axis
            )
        return _wrapped

    if fn is None:
        return _decorator
    return _decorator(fn)


def _apply(fn, ts, indices=None):
    """Reduce along the (moved) trailing time axis for every leading element."""
    d = _as_timeremoved(ts, indices)
    if d is None:
        return np.array(np.nan)
    d_clean, bad = _sanitize_series(d)
    return _mask_nonfinite(fn(d_clean, axis=-1), bad)


# ------------------------------------------------------------------ #
# simple statistics  (univariate, per series)
# ------------------------------------------------------------------ #
@_safe
def abs_energy(c):
    return np.nansum(np.abs(c) ** 2, axis=-1)


@_safe
def average_power(c):
    return np.nanmean(np.abs(c) ** 2, axis=-1)


@_safe
def auc(c):
    N = c.shape[-1]
    return np.nansum(c, axis=-1) / (1 if N == 0 else N)


@_safe
def calc_var(c):
    return np.nanvar(c, axis=-1)


@_safe
def calc_std(c):
    return np.nanstd(c, axis=-1)


@_safe
def calc_mean(c):
    return np.nanmean(c, axis=-1)


@_safe
def calc_max(c):
    return np.nanmax(c, axis=-1)


@_safe
def calc_min(c):
    return np.nanmin(c, axis=-1)


@_safe
def calc_median(c):
    return np.nanmedian(c, axis=-1)


@_safe
def calc_skewness(c):
    from scipy import stats
    return stats.skew(c, axis=-1, nan_policy="omit")


@_safe
def calc_kurtosis(c):
    from scipy import stats
    return stats.kurtosis(c, axis=-1, nan_policy="omit")


@_safe
def rms(c):
    return np.sqrt(np.nanmean(c ** 2, axis=-1))


@_safe
def mean_abs_dev(c):
    return np.nanmean(np.abs(c - c.mean(axis=-1, keepdims=True)), axis=-1)


@_safe
def median_abs_dev(c):
    med = np.nanmedian(c, axis=-1, keepdims=True)
    return np.nanmedian(np.abs(c - med), axis=-1)


@_safe
def interq_range(c):
    q75 = np.nanpercentile(c, 75, axis=-1)
    q25 = np.nanpercentile(c, 25, axis=-1)
    return q75 - q25


@_safe
def calc_centroid(c):
    N = c.shape[-1]
    idx = np.arange(N, dtype=np.float64)
    s = np.nansum(np.abs(c), axis=-1)
    return np.nansum(idx * c, axis=-1) / np.where(s == 0, 1, s)


@_safe
def log_power(c):
    """Logarithm of regularized mean squared amplitude ``log(mean(x^2) + 1e-12)``."""
    return np.log(np.nanmean(c ** 2, axis=-1) + 1e-12)


@_safe(component_axis=0)
def temporal_moments(c):
    """Differentiable 5-component moments ``[mean, std, skewness, kurtosis, log_power]``."""
    eps2 = 1e-12
    mu = np.mean(c, axis=-1)
    diff = c - mu[..., None]
    m2 = np.mean(diff * diff, axis=-1)
    m3 = np.mean((diff * diff) * diff, axis=-1)
    m4 = np.mean((diff * diff) ** 2, axis=-1)
    v_reg = m2 + eps2
    sig = np.sqrt(v_reg)
    skew = m3 / (v_reg * sig)
    kurt = m4 / (v_reg * v_reg) - 3.0
    lpwr = np.log(np.mean(c * c, axis=-1) + eps2)
    return np.stack([mu, sig, skew, kurt, lpwr], axis=0)


@_safe(component_axis=0)
def calc_moments(c, order=4):
    """Central moments up to *order* (stacked on a new leading axis)."""
    mom = c.mean(axis=-1, keepdims=True)
    center = c - mom
    out = [np.ones_like(c[..., 0])]
    for k in range(1, int(order) + 1):
        out.append(np.nanmean(center ** k, axis=-1))
    return np.stack(out, axis=0)


@_safe
def zero_crossing(c):
    signs = np.signbit(c[..., :-1]) != np.signbit(c[..., 1:])
    return np.sum(signs, axis=-1).astype(np.float64)


@_safe
def burstiness(c):
    """Burstiness coefficient from the coefficient of variation (k=0 none)."""
    mu = np.nanmean(c, axis=-1)
    sigma = np.nanstd(c, axis=-1)
    den = mu + sigma
    return np.where(den == 0, 0.0, (sigma - mu) / den)


@_safe
def calc_entropy(c, bins=20):
    """Binned (discrete) Shannon entropy per series (any leading dims)."""
    lo = np.nanmin(c, axis=-1, keepdims=True)
    hi = np.nanmax(c, axis=-1, keepdims=True)
    rng = hi - lo
    rng = np.where(rng == 0, 1.0, rng)
    norm = np.clip(((c - lo) / rng * bins).astype(np.int64), 0, bins - 1)
    flat = norm.reshape(-1, norm.shape[-1])
    H = np.array([_entropy_of_bins(flat[i]) for i in range(flat.shape[0])])
    return H.reshape(norm.shape[:-1])


def _entropy_of_bins(idxs):
    vals, counts = np.unique(idxs, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log(p + 1e-15))


# ------------------------------------------------------------------ #
# frequency-domain  (scipy welch)
# ------------------------------------------------------------------ #
def _spec(c, fs, nperseg=256, noverlap=-1):
    from scipy import signal
    from ..feature_schema import resolve_welch_window
    c_clean, bad = _sanitize_series(c)
    eff_np, eff_nov = resolve_welch_window(c.shape[-1], nperseg, noverlap)
    if c_clean.size == 0:
        freqs = np.arange(eff_np // 2 + 1, dtype=np.float64) * (float(fs) / float(eff_np))
        psd = np.empty(c_clean.shape[:-1] + (freqs.shape[0],), dtype=np.float64)
    elif eff_np == 1:
        freqs = np.array([0.0], dtype=np.float64)
        psd = np.mean(c_clean * c_clean, axis=-1, keepdims=True) / float(fs)
    else:
        freqs, psd = signal.welch(
            c_clean, fs=fs, nperseg=eff_np, noverlap=eff_nov, detrend=False
        )
    if bad is not None:
        psd = np.array(psd, dtype=np.float64, copy=True)
        psd[bad, :] = np.nan
    return freqs, psd  # psd: (leading..., n_freq)


def _compute_welch_coherence_2d(mat_n_t, fs, nperseg, noverlap, sel):
    """Compute Welch magnitude-squared coherence matching C++ ``compute_welch_coherence_group``."""
    N, T_w = mat_n_t.shape
    n_pairs = N * (N - 1) // 2 if N >= 2 else 0
    n_sel = len(sel)
    out = np.full((n_sel, n_pairs), np.nan, dtype=np.float64)
    if N < 2 or T_w < 1 or n_sel == 0 or not np.all(np.isfinite(mat_n_t)):
        return out
    from ..feature_schema import resolve_welch_window
    eff_np, eff_nov = resolve_welch_window(T_w, nperseg, noverlap)
    step = max(1, eff_np - eff_nov)
    n_seg = (T_w - eff_np) // step + 1
    if n_seg < 1:
        return out
    if eff_np == 1:
        win = np.ones(1, dtype=np.float64)
    else:
        win = 0.5 - 0.5 * np.cos(
            2.0 * np.pi * np.arange(eff_np, dtype=np.float64) / float(eff_np)
        )
    sel_arr = np.asarray(sel, dtype=np.intp)
    specs = np.empty((n_seg, N, n_sel), dtype=np.complex128)
    for s_idx in range(n_seg):
        t0 = s_idx * step
        seg = mat_n_t[:, t0 : t0 + eff_np] * win[None, :]
        specs[s_idx] = np.fft.rfft(seg, axis=1)[:, sel_arr]
    pxx = np.sum(specs.real ** 2 + specs.imag ** 2, axis=0)
    idx_i, idx_j = np.tril_indices(N, -1)
    pxy = np.sum(specs[:, idx_i, :] * np.conj(specs[:, idx_j, :]), axis=0)
    eps2 = 1e-24
    num = pxy.real ** 2 + pxy.imag ** 2
    denom = (pxx[idx_i, :] + eps2) * (pxx[idx_j, :] + eps2)
    return (num / denom).T


def _spec_apply(fn, ts, fs=1.0, indices=None):
    d = _as_timeremoved(ts, indices)
    if d is None:
        return np.array(np.nan)
    freqs, psd = _spec(d, fs)
    return fn(freqs, psd)


def _psd_raw_from_spec(freqs, psd):
    # prepend the frequency grid as axis-0 row 0, broadcast across psd's
    # other leading (mode, ...) axes so concatenation works for any rank
    # (welch returns (leading..., n_freq))
    frow = np.broadcast_to(
        freqs.reshape((1,) * (psd.ndim - 1) + (-1,)),
        (1,) + psd.shape[1:-1] + psd.shape[-1:])
    return np.concatenate([frow, psd], axis=0)


def _spectrum_stats_from_spec(freqs, psd):
    # weighted mean frequency, dominant freq, total power
    psd_clean, bad = _sanitize_series(psd)
    total = np.nansum(psd_clean, axis=-1)
    fmean = np.nansum(freqs * psd_clean, axis=-1) / np.where(total == 0, 1, total)
    fpeak = freqs[np.argmax(psd_clean, axis=-1)]
    res = np.stack([fmean, fpeak.astype(np.float64), total], axis=0)
    return _mask_nonfinite(res, bad, component_axis=0)


def _spectrum_auc_from_spec(freqs, psd, lo=None, hi=None):
    psd_clean, bad = _sanitize_series(psd)
    if lo is not None and hi is not None:
        m = (freqs >= lo) & (freqs <= hi)
        res = np.nansum(psd_clean[..., m], axis=-1)
    else:
        res = np.nansum(psd_clean, axis=-1)
    return _mask_nonfinite(res, bad)


def _spectrum_moments_from_spec(freqs, psd, order=4):
    psd_clean, bad = _sanitize_series(psd)
    total = np.nansum(psd_clean, axis=-1, keepdims=True)
    denom = np.where(total == 0, 1.0, total)
    moments = [total[..., 0]]
    for k in range(1, int(order) + 1):
        moments.append(np.nansum((freqs ** k) * psd_clean, axis=-1) / denom[..., 0])
    res = np.stack(moments, axis=0)
    return _mask_nonfinite(res, bad, component_axis=0)


def psd_raw(ts, fs=1.0, indices=None):
    d = _as_timeremoved(ts, indices)
    if d is None:
        return np.array([np.nan])
    freqs, psd = _spec(d, fs)
    return _psd_raw_from_spec(freqs, psd)


def spectrum_stats(ts, fs=1.0, indices=None):
    return _spec_apply(_spectrum_stats_from_spec, ts, fs, indices)


def spectrum_auc(ts, fs=1.0, indices=None, lo=None, hi=None):
    return _spec_apply(
        lambda freqs, psd: _spectrum_auc_from_spec(freqs, psd, lo=lo, hi=hi),
        ts, fs, indices)


def spectrum_moments(ts, fs=1.0, indices=None, order=4):
    return _spec_apply(
        lambda freqs, psd: _spectrum_moments_from_spec(freqs, psd, order=order),
        ts, fs, indices)


# ------------------------------------------------------------------ #
# registry + batch
# ------------------------------------------------------------------ #
# Extended SBI & Tier-1/2 feature reference implementations (pure NumPy/SciPy)
# ------------------------------------------------------------------ #

def _normalize_spatial_reduction(spatial_reduction) -> str:
    if spatial_reduction is None:
        return "none"
    s = str(spatial_reduction)
    low = s.strip().lower()
    if low in ("none", "spatialreduction.none", "0"):
        return "none"
    if low in ("mean", "regionmean", "region_mean", "spatialreduction.mean", "1"):
        return "mean"
    if low in ("mean_std", "regionmeanstd", "region_mean_std", "spatialreduction.meanstd", "2"):
        return "mean_std"
    if low in ("roi_subset", "roisubset", "spatialreduction.roisubset", "3"):
        return "roi_subset"
    raise ValueError(
        f"Invalid spatial_reduction {spatial_reduction!r}; expected None, 'mean', "
        "'mean_std', or 'roi_subset'."
    )


def _unpack_time_first_layout(ts, indices=None, space_axis=None):
    """Return ``(arr_4d, outer_shape, had_4d, was_3d)`` for time-first ``ts``.

    ``arr_4d`` has shape ``(n_outer, n_space, n_modes, n_time)`` float64/float32.
    """
    arr = np.asarray(ts)
    if arr.ndim == 0:
        raise ValueError("ts must have at least 1 dimension")
    was_1d = arr.ndim == 1
    was_3d = arr.ndim == 3
    had_4d = arr.ndim == 4
    if was_1d:
        arr = arr[:, None]
    if indices is not None:
        arr = np.take(arr, indices, axis=1)
    if arr.shape[0] == 0:
        return None, (), had_4d, was_3d

    moved = np.moveaxis(arr, 0, -1)  # (*leading, n_time)
    leading = moved.shape[:-1]
    n_time = moved.shape[-1]
    if had_4d:
        if space_axis is None or int(space_axis) == 2:
            # (n_voi, n_space, n_modes)
            outer_shape = (leading[0],)
            n_space = int(leading[1])
            n_modes = int(leading[2])
        else:
            # Treat last leading axis as space: (*outer, n_space) with n_modes=1
            outer_shape = leading[:-1]
            n_space = int(leading[-1])
            n_modes = 1
            moved = moved[..., None, :]
    else:
        outer_shape = () if len(leading) <= 1 else leading[:-1]
        n_space = int(leading[-1])
        n_modes = 1
        moved = moved[..., None, :]

    n_outer = int(np.prod(outer_shape)) if outer_shape else 1
    arr_4d = moved.reshape(n_outer, n_space, n_modes, n_time)
    return arr_4d, (() if was_1d else outer_shape), had_4d, was_3d


def _opt_val(params, key, default):
    val = params.get(key)
    return default if val is None else val


def _apply_window_and_spatial_reduction_4d(arr_4d, times_ms, params):
    """Extract per-window spatially reduced `(n_outer, n_space_eff, n_modes, T_w)` blocks."""
    n_outer, n_space, n_modes, n_time = arr_4d.shape
    fs = float(_opt_val(params, "fs", 1.0))
    burn_in_ms = float(_opt_val(params, "burn_in_ms", 0.0))
    if not np.isfinite(burn_in_ms) or burn_in_ms < 0.0:
        raise ValueError("burn_in_ms must be finite and >= 0")

    windows_ms = params.get("windows_ms", None)
    if windows_ms:
        win_bounds = []
        for pair in windows_ms:
            w0, w1 = float(pair[0]), float(pair[1])
            if not np.isfinite(w0) or w0 < 0.0 or np.isnan(w1) or not (w0 < w1):
                raise ValueError(f"Invalid window [{w0}, {w1}); require 0 <= start < end")
            win_bounds.append((max(burn_in_ms, w0), w1))
        has_windows = True
    else:
        win_bounds = [(burn_in_ms, np.inf)]
        has_windows = False

    if times_ms is None:
        dt_ms = (1000.0 / fs) if fs > 0.0 else 1.0
        t_arr = np.arange(n_time, dtype=np.float64) * dt_ms
    else:
        t_arr = np.asarray(times_ms, dtype=np.float64).ravel()
        if t_arr.size != n_time:
            raise ValueError(f"times_ms length {t_arr.size} != n_time {n_time}")

    sr = _normalize_spatial_reduction(params.get("spatial_reduction", None))
    roi_indices = params.get("roi_indices", None)
    if sr == "roi_subset":
        if not roi_indices:
            raise ValueError("roi_indices must be non-empty for spatial_reduction='roi_subset'")
        roi_idx = np.asarray(roi_indices, dtype=np.int64)
        if np.any(roi_idx < 0) or np.any(roi_idx >= n_space):
            raise IndexError(f"roi_indices out of [0, {n_space}) range")

    blocks = []
    for w0, w1 in win_bounds:
        mask = (t_arr >= w0) & (t_arr < w1)
        idx = np.flatnonzero(mask)
        sub = np.asarray(arr_4d[..., idx], dtype=np.float64)
        if sr == "roi_subset":
            sub = np.take(sub, roi_idx, axis=1)
        elif sr in ("mean", "mean_std"):
            all_fin = np.all(np.isfinite(sub), axis=1, keepdims=True)
            mu = np.where(all_fin, np.mean(sub, axis=1, keepdims=True), np.nan)
            if sr == "mean":
                sub = mu
            else:
                sd = np.where(all_fin, np.std(sub, axis=1, ddof=0, keepdims=True), np.nan)
                sub = np.concatenate([mu, sd], axis=1)
        blocks.append((sub, t_arr[idx]))
    return blocks, has_windows


def _peak_metrics_block(block, t_ms, peak_threshold=0.0, peak_min_distance_ms=10.0):
    n_o, n_sp, n_m, T_w = block.shape
    n_peaks_arr = np.full((n_o, n_sp, n_m), np.nan, dtype=np.float64)
    first_arr = np.full((n_o, n_sp, n_m), np.nan, dtype=np.float64)
    ibi_arr = np.full((n_o, n_sp, n_m), np.nan, dtype=np.float64)
    if T_w == 0:
        return n_peaks_arr, first_arr, ibi_arr
    for o in range(n_o):
        for s in range(n_sp):
            for m in range(n_m):
                row = block[o, s, m]
                if not np.all(np.isfinite(row)) or not np.all(np.isfinite(t_ms)):
                    continue
                cnt = 0
                first_t = np.nan
                last_t = np.nan
                for t in range(2, T_w):
                    xm2, xm1, x = row[t - 2], row[t - 1], row[t]
                    if xm2 < xm1 and xm1 >= x and xm1 >= peak_threshold:
                        tp = float(t_ms[t - 1])
                        if cnt == 0:
                            cnt = 1
                            first_t = tp
                            last_t = tp
                        elif tp - last_t >= peak_min_distance_ms:
                            cnt += 1
                            last_t = tp
                n_peaks_arr[o, s, m] = float(cnt)
                if cnt >= 1:
                    first_arr[o, s, m] = first_t
                if cnt >= 2:
                    ibi_arr[o, s, m] = (last_t - first_t) / float(cnt - 1)
    return n_peaks_arr, first_arr, ibi_arr


def _fc_tril_matrix_2d(mat_n_t):
    """Pearson strict lower-triangle correlation vector over ``(N, T)`` matrix
    matching ``np.tril_indices(N, k=-1)``."""
    N, T = mat_n_t.shape
    n_pairs = N * (N - 1) // 2 if N >= 2 else 0
    if N < 2 or T < 2 or not np.all(np.isfinite(mat_n_t)):
        return np.full(n_pairs, np.nan, dtype=np.float64)
    centered = mat_n_t - mat_n_t.mean(axis=1, keepdims=True)
    m2 = np.sum(centered * centered, axis=1)
    cov = centered @ centered.T
    denom2 = np.outer(m2, m2)
    tril_i, tril_j = np.tril_indices(N, k=-1)
    c_l = cov[tril_i, tril_j]
    d2_l = denom2[tril_i, tril_j]
    valid = (m2[tril_i] > 0.0) & (m2[tril_j] > 0.0) & np.isfinite(d2_l)
    out = np.full(n_pairs, np.nan, dtype=np.float64)
    if np.any(valid):
        out[valid] = np.clip(c_l[valid] / np.sqrt(d2_l[valid]), -1.0, 1.0)
    return out


def _fc_summary_from_tril(N, tril):
    if N < 2 or tril.size == 0 or not np.all(np.isfinite(tril)):
        return np.full(5, np.nan, dtype=np.float64)
    M = tril.size
    mu = float(np.mean(tril))
    d = tril - mu
    m2 = float(np.mean(d * d))
    m3 = float(np.mean(d * d * d))
    m4 = float(np.mean((d * d) ** 2))
    sd = float(np.sqrt(max(m2, 0.0)))
    skew = float(m3 / (m2 * np.sqrt(m2))) if (M >= 2 and m2 > 1e-30) else 0.0
    kurt = float(m4 / (m2 * m2) - 3.0) if (M >= 2 and m2 > 1e-30) else 0.0
    R = np.eye(N, dtype=np.float64)
    tril_i, tril_j = np.tril_indices(N, k=-1)
    R[tril_i, tril_j] = tril
    R[tril_j, tril_i] = tril
    lam_max = float(np.linalg.eigvalsh(R)[-1])
    return np.array([mu, sd, skew, kurt, lam_max / float(N)], dtype=np.float64)


def _fc_sc_corr_from_tril(tril, sc_tril):
    if sc_tril is None or len(sc_tril) == 0:
        return np.nan
    sc = np.asarray(sc_tril, dtype=np.float64).ravel()
    if tril.size < 2 or sc.size != tril.size:
        return np.nan
    if not (np.all(np.isfinite(tril)) and np.all(np.isfinite(sc))):
        return np.nan
    df = tril - np.mean(tril)
    ds = sc - np.mean(sc)
    ssf = float(np.sum(df * df))
    sss = float(np.sum(ds * ds))
    if not (ssf > 0.0 and sss > 0.0):
        return np.nan
    return float(np.clip(np.sum(df * ds) / np.sqrt(ssf * sss), -1.0, 1.0))


def _fcd_summary_2d(mat_n_t, win_samples, step_samples):
    N, T = mat_n_t.shape
    if N < 3 or T < win_samples or win_samples < 2 or step_samples < 1:
        return np.full(5, np.nan, dtype=np.float64)
    n_win = (T - win_samples) // step_samples + 1
    if n_win < 2 or not np.all(np.isfinite(mat_n_t)):
        return np.full(5, np.nan, dtype=np.float64)
    fc_vecs = []
    for k in range(n_win):
        s = k * step_samples
        v = _fc_tril_matrix_2d(mat_n_t[:, s : s + win_samples])
        if not np.all(np.isfinite(v)):
            return np.full(5, np.nan, dtype=np.float64)
        dv = v - np.mean(v)
        ss = float(np.sum(dv * dv))
        if not (ss > 1e-30 and np.isfinite(ss)):
            return np.full(5, np.nan, dtype=np.float64)
        fc_vecs.append(dv / np.sqrt(ss))
    fc_mat = np.stack(fc_vecs, axis=0)
    corr_mat = np.clip(fc_mat @ fc_mat.T, -1.0, 1.0)
    li, lj = np.tril_indices(n_win, k=-1)
    vals = corr_mat[li, lj]
    return np.array([
        float(np.mean(vals)),
        float(np.std(vals, ddof=0)),
        float(np.percentile(vals, 25.0)),
        float(np.median(vals)),
        float(np.percentile(vals, 75.0)),
    ], dtype=np.float64)


def _kuramoto_sync_2d(mat_n_t):
    N, T = mat_n_t.shape
    if N < 2 or T < 2 or not np.all(np.isfinite(mat_n_t)):
        return np.full(2, np.nan, dtype=np.float64)
    mu = mat_n_t.mean(axis=1, keepdims=True)
    centered = mat_n_t - mu
    energy = np.sum(centered * centered, axis=1)
    thresh = 1e-30 * np.maximum(1.0, float(T) * (mu[:, 0] ** 2))
    if not (np.all(np.isfinite(energy)) and np.all(energy > thresh)):
        return np.full(2, np.nan, dtype=np.float64)
    # Exact Discrete Hilbert Transform matching scipy.signal.hilbert without mandatory SciPy
    Xf = np.fft.fft(centered, axis=1)
    h = np.zeros(T, dtype=np.float64)
    if T % 2 == 0:
        h[0] = h[T // 2] = 1.0
        h[1 : T // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (T + 1) // 2] = 2.0
    ana = np.fft.ifft(Xf * h[None, :], axis=1)
    phi = np.arctan2(ana.imag, ana.real)
    z_mean = np.mean(np.cos(phi) + 1j * np.sin(phi), axis=0)
    R = np.abs(z_mean)
    return np.array([float(np.mean(R)), float(np.std(R, ddof=0))], dtype=np.float64)


def _stft_tokens_block(block, fs, win_samples, hop_samples, f_max_hz):
    n_o, n_sp, n_m, T_w = block.shape
    freqs_all = np.arange(win_samples // 2 + 1, dtype=np.float64) * (fs / float(win_samples))
    mask = freqs_all <= float(f_max_hz) + 1e-12
    freqs_tok = freqs_all[mask]
    if freqs_tok.size == 0:
        freqs_tok = freqs_all[:1]
    n_f_tok = int(freqs_tok.size)
    n_tok = ((T_w - win_samples) // hop_samples + 1) if T_w >= win_samples else 0
    ns = n_o * n_sp * n_m
    d_tok = ns * n_f_tok
    if n_tok == 0 or d_tok == 0:
        return freqs_tok, np.empty((n_tok, d_tok), dtype=np.float64)

    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_samples, dtype=np.float64) / float(win_samples))
    scale = 1.0 / (fs * float(np.sum(win * win)))
    n_freq_full = win_samples // 2 + 1
    mult = np.full(n_freq_full, 2.0 * scale, dtype=np.float64)
    mult[0] = scale
    if win_samples % 2 == 0:
        mult[-1] = scale
    mult_tok = mult[:n_f_tok]

    flat = block.reshape(ns, T_w)
    out = np.full((n_tok, ns, n_f_tok), np.nan, dtype=np.float64)
    for s in range(ns):
        row = flat[s]
        if not np.all(np.isfinite(row)):
            continue
        frames = np.lib.stride_tricks.sliding_window_view(row, win_samples)[::hop_samples]
        spec = np.fft.rfft(frames * win[None, :], axis=1)[:, :n_f_tok]
        psd = (spec.real ** 2 + spec.imag ** 2) * mult_tok[None, :]
        out[:, s, :] = np.log10(np.maximum(psd, 1e-12))
    return freqs_tok, out.reshape(n_tok, d_tok)


def auc_trapz(ts, fs=1.0, indices=None):
    """Trapezoidal integral over time scaled by ``1 / fs``."""
    d = _as_timeremoved(ts, indices)
    if d is None:
        return np.array(np.nan)
    d_clean, bad = _sanitize_series(d)
    dt = (1.0 / float(fs)) if float(fs) > 0.0 else 1.0
    if d_clean.shape[-1] < 2:
        res = np.zeros(d_clean.shape[:-1], dtype=np.float64)
    else:
        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        res = trapz_fn(d_clean, dx=dt, axis=-1)
    return _mask_nonfinite(res, bad)


def _single_ext_wrapper(feat_name):
    def _fn(ts, **kwargs):
        return compute_features(ts, [feat_name], use_cpp=False, **kwargs)[0][1]
    _fn.__name__ = feat_name
    return _fn


n_peaks = _single_ext_wrapper("n_peaks")
first_peak_time = _single_ext_wrapper("first_peak_time")
mean_ibi = _single_ext_wrapper("mean_ibi")
fc_tril = _single_ext_wrapper("fc_tril")
fc_fisher_z = _single_ext_wrapper("fc_fisher_z")
fc_summary = _single_ext_wrapper("fc_summary")
fc_sc_corr = _single_ext_wrapper("fc_sc_corr")
fc_eigenspectrum = _single_ext_wrapper("fc_eigenspectrum")
fcd_summary = _single_ext_wrapper("fcd_summary")
kuramoto_sync = _single_ext_wrapper("kuramoto_sync")
stft_tokens = _single_ext_wrapper("stft_tokens")
temporal_centroid = _single_ext_wrapper("temporal_centroid")
welch_psd = _single_ext_wrapper("welch_psd")
spectral_centroid = _single_ext_wrapper("spectral_centroid")
soft_peak_freq = _single_ext_wrapper("soft_peak_freq")
spectral_coherence = _single_ext_wrapper("spectral_coherence")
band_coherence = _single_ext_wrapper("band_coherence")


# ------------------------------------------------------------------ #
FEATURES = {
    "abs_energy": abs_energy,
    "average_power": average_power,
    "auc": auc,
    "var": calc_var,
    "std": calc_std,
    "mean": calc_mean,
    "max": calc_max,
    "min": calc_min,
    "median": calc_median,
    "skewness": calc_skewness,
    "kurtosis": calc_kurtosis,
    "centroid": calc_centroid,
    "rms": rms,
    "mad": mean_abs_dev,
    "median_abs_dev": median_abs_dev,
    "iqr": interq_range,
    "zero_crossing": zero_crossing,
    "burstiness": burstiness,
    "entropy": calc_entropy,
    "moments": calc_moments,
    "psd_raw": psd_raw,
    "spectrum_stats": spectrum_stats,
    "spectrum_auc": spectrum_auc,
    "spectrum_moments": spectrum_moments,
}

EXTENDED_FEATURES = {
    "log_power": log_power,
    "temporal_moments": temporal_moments,
    "temporal_centroid": temporal_centroid,
    "auc_trapz": auc_trapz,
    "n_peaks": n_peaks,
    "first_peak_time": first_peak_time,
    "mean_ibi": mean_ibi,
    "fc_tril": fc_tril,
    "fc_fisher_z": fc_fisher_z,
    "fc_summary": fc_summary,
    "fc_sc_corr": fc_sc_corr,
    "fc_eigenspectrum": fc_eigenspectrum,
    "fcd_summary": fcd_summary,
    "kuramoto_sync": kuramoto_sync,
    "stft_tokens": stft_tokens,
    "welch_psd": welch_psd,
    "spectral_centroid": spectral_centroid,
    "soft_peak_freq": soft_peak_freq,
    "spectral_coherence": spectral_coherence,
    "band_coherence": band_coherence,
}

ALL_FEATURES = {**FEATURES, **EXTENDED_FEATURES}

_PY_SPECTRAL_FEATURES = frozenset({
    "psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments",
    "welch_psd", "spectral_centroid", "soft_peak_freq",
})
_PY_ENSEMBLE_MULTI_FEATURES = frozenset({
    "fc_summary", "fcd_summary", "kuramoto_sync",
})
_PY_PAIR_FEATURES = frozenset({
    "fc_tril", "fc_fisher_z", "band_coherence",
})
_PY_NODE_OR_COH_MULTI_FEATURES = frozenset({
    "moments", "temporal_moments", "spectrum_stats",
    "spectrum_moments", "welch_psd", "spectral_coherence",
})


def _get_cpp_ext():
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


def _get_cpp_ir():
    return getattr(_get_cpp_ext(), "ir", None)


def _load_feature_groups():
    ir_mod = _get_cpp_ir()
    if ir_mod is not None and hasattr(ir_mod, "list_features"):
        online = [sp for sp in ir_mod.list_features() if sp.supports_online]
        spectral = frozenset(sp.canonical_name for sp in online if sp.is_welch)
        ensemble_multi = frozenset(
            sp.canonical_name
            for sp in online
            if sp.is_multi_component and sp.min_space >= 2 and not sp.is_pair_feature
        )
        pair = frozenset(
            sp.canonical_name
            for sp in online
            if sp.is_pair_feature and not sp.is_multi_component
        )
        node_or_coh_multi = frozenset(
            sp.canonical_name
            for sp in online
            if sp.is_multi_component and (sp.min_space < 2 or sp.is_pair_feature)
        )
        return spectral, ensemble_multi, pair, node_or_coh_multi
    return (
        _PY_SPECTRAL_FEATURES,
        _PY_ENSEMBLE_MULTI_FEATURES,
        _PY_PAIR_FEATURES,
        _PY_NODE_OR_COH_MULTI_FEATURES,
    )


(
    _SPECTRAL_FEATURES,
    _ENSEMBLE_MULTI_FEATURES,
    _PAIR_FEATURES,
    _NODE_OR_COH_MULTI_FEATURES,
) = _load_feature_groups()

_EXTENDED_PARAM_KEYS = frozenset({
    "burn_in_ms", "windows_ms", "peak_threshold", "peak_min_distance_ms",
    "sc_tril", "fcd_win_samples", "fcd_step_samples",
    "window_len", "window_step",
    "stft_win_samples", "stft_hop_samples", "stft_f_max_hz",
    "fc_shrinkage", "shrinkage", "welch_nperseg", "nperseg",
    "welch_noverlap", "noverlap", "welch_log", "log_psd",
    "soft_peak_temp", "temp", "band",
    "spatial_reduction", "roi_indices", "times_ms", "space_axis",
})


def _get_cpp_compute_features():
    return getattr(_get_cpp_ext(), "compute_features", None)


def _get_cpp_compute_features_v2():
    return getattr(_get_cpp_ext(), "compute_features_v2", None)


def _accepted(fn, params):
    import inspect
    try:
        sig = inspect.signature(fn)
        ok = {}
        for k, v in params.items():
            # 'indices' is a universal option: the _safe wrapper and every
            # spectral feature accept it even though the underlying fn does
            # not declare it (functools.wraps shows fn's signature)
            if k == "indices" or (
                    k in sig.parameters
                    and sig.parameters[k].kind is not inspect.Parameter.VAR_POSITIONAL):
                ok[k] = v
        return ok
    except (TypeError, ValueError):
        return params


def _reshape_nd_feature_out(
    k: str,
    raw_val,
    outer_shape: tuple,
    had_4d: bool,
    was_3d: bool,
    has_windows: bool,
):
    """Reshape raw output from ``compute_features_v2`` or pure-Python blocks."""
    def _drop_mode(shape):
        return shape[:-1] if (not had_4d and shape[-1] == 1) else shape

    if k == "psd_raw":
        freqs, psd = raw_val
        freqs = np.asarray(freqs, dtype=np.float64)
        psd = np.asarray(psd, dtype=np.float64)
        if not has_windows:
            n_sp_out = psd.shape[1]
            n_m = psd.shape[2]
            n_f = psd.shape[3]
            psd_r = psd.reshape(outer_shape + (n_sp_out, n_m, n_f))
            if not had_4d and n_m == 1:
                psd_r = psd_r[..., 0, :]
            if psd_r.ndim == 2:
                return _psd_raw_from_spec(freqs, psd_r)
            return _psd_raw_from_spec(freqs, psd_r)
        # Windowed: preserve (n_windows, ..., n_freq) after stacking _psd_raw_from_spec or raw
        n_w, _, n_sp_out, n_m, n_f = psd.shape
        psd_r = psd.reshape((n_w,) + outer_shape + (n_sp_out, n_m, n_f))
        if not had_4d and n_m == 1:
            psd_r = psd_r[..., 0, :]
        return psd_r

    if k == "stft_tokens":
        _freqs, tok = raw_val
        tok = np.asarray(tok, dtype=np.float64)
        n_outer = int(np.prod(outer_shape)) if outer_shape else 1
        if was_3d and n_outer > 0:
            # (..., n_tokens, n_outer * n_sp * n_f) -> (..., *outer_shape, n_tokens, d_tok_single)
            if has_windows:
                n_w, n_tok, d_tot = tok.shape
                d_single = d_tot // n_outer
                tok = tok.reshape(n_w, n_tok, n_outer, d_single)
                tok = np.moveaxis(tok, 2, 1).reshape((n_w,) + outer_shape + (n_tok, d_single))
            else:
                n_tok, d_tot = tok.shape
                d_single = d_tot // n_outer
                tok = tok.reshape(n_tok, n_outer, d_single)
                tok = np.moveaxis(tok, 1, 0).reshape(outer_shape + (n_tok, d_single))
        return tok

    arr = np.asarray(raw_val, dtype=np.float64)
    w_off = 1 if has_windows else 0
    win_sh = arr.shape[:w_off]
    if k in _NODE_OR_COH_MULTI_FEATURES:
        n_comp = arr.shape[w_off]
        n_sp_out = arr.shape[w_off + 2]
        n_m = arr.shape[w_off + 3]
        target = win_sh + (n_comp,) + outer_shape + (n_sp_out, n_m)
        res = arr.reshape(target)
        return res if had_4d or n_m != 1 else res[..., 0]
    if k in _ENSEMBLE_MULTI_FEATURES:
        n_comp = arr.shape[w_off]
        n_m = arr.shape[w_off + 3]
        target = win_sh + (n_comp,) + outer_shape + (n_m,)
        res = arr.reshape(target)
        return res if had_4d or n_m != 1 else res[..., 0]
    if k in _PAIR_FEATURES:
        n_p = arr.shape[w_off + 1]
        n_m = arr.shape[w_off + 2]
        target = win_sh + outer_shape + (n_p, n_m)
        res = arr.reshape(target)
        return res if had_4d or n_m != 1 else res[..., 0]
    if k == "fc_sc_corr":
        n_m = arr.shape[w_off + 2]
        target = win_sh + outer_shape + (n_m,)
        res = arr.reshape(target)
        return res if had_4d or n_m != 1 else res[..., 0]

    # Scalar per-node features
    n_sp_out = arr.shape[w_off + 1]
    n_m = arr.shape[w_off + 2]
    target = win_sh + outer_shape + (n_sp_out, n_m)
    res = arr.reshape(target)
    return res if had_4d or n_m != 1 else res[..., 0]


def _compute_feature_py(ts, feature, **params):
    if isinstance(feature, str) and feature in EXTENDED_FEATURES:
        return compute_features(ts, [feature], use_cpp=False, **params)[0][1]
    fn = FEATURES.get(feature, feature)
    if not callable(fn):
        raise KeyError(f"unknown feature {feature!r}; choices: {sorted(ALL_FEATURES)}")
    return np.asarray(fn(ts, **_accepted(fn, params)), dtype=np.float64)


def _pad_window_axis(win_raw, axis):
    """Pad variable-length window outputs along ``axis`` with NaNs up to max length."""
    max_len = max(v.shape[axis] for v in win_raw)
    padded = []
    for v in win_raw:
        cur = v.shape[axis]
        if cur == max_len:
            padded.append(v)
        else:
            pad_widths = [(0, 0)] * v.ndim
            pad_widths[axis] = (0, max_len - cur)
            padded.append(np.pad(v, pad_widths, mode="constant", constant_values=np.nan))
    return padded


def _resolve_band_bounds(params):
    """Resolve effective ``(lo, hi)`` honoring ``has_band`` consistently with C++."""
    has_band = params.get("has_band", None)
    lo_raw = params.get("lo", None)
    hi_raw = params.get("hi", None)
    if has_band is not None:
        if not bool(has_band):
            return None, None
        if lo_raw is None or hi_raw is None:
            raise ValueError("has_band=True requires both 'lo' and 'hi' frequency bounds.")
        return float(lo_raw), float(hi_raw)
    if lo_raw is not None and hi_raw is not None:
        return float(lo_raw), float(hi_raw)
    return None, None


def _compute_features_py(ts, features, **params):
    """Pure NumPy/SciPy path with single-Welch and extended feature support."""
    from ..feature_schema import (
        DEFAULT_FCD_STEP_SAMPLES,
        DEFAULT_FCD_WIN_SAMPLES,
        DEFAULT_FC_SHRINKAGE,
        DEFAULT_SOFT_PEAK_TEMP,
        DEFAULT_WELCH_LOG,
        DEFAULT_WELCH_NOVERLAP,
        DEFAULT_WELCH_NPERSEG,
        validate_feature_options,
    )

    feat_list = list(features)
    params = validate_feature_options(params, features=feat_list)
    lo, hi = _resolve_band_bounds(params)
    if (
        params.get("has_band") is not None
        and not bool(params.get("has_band"))
        and ("lo" in params or "hi" in params)
    ):
        params = dict(params)
        params["lo"] = None
        params["hi"] = None
    use_extended = any(
        isinstance(k, str) and k in EXTENDED_FEATURES for k in feat_list
    ) or any(k in _EXTENDED_PARAM_KEYS for k in params)

    if not use_extended:
        n_spec = sum(1 for k in feat_list if isinstance(k, str) and k in _SPECTRAL_FEATURES)
        if n_spec <= 1:
            return [(k, _compute_feature_py(ts, k, **params)) for k in feat_list]

        indices = params.get("indices", None)
        fs = float(_opt_val(params, "fs", 1.0))
        d = _as_timeremoved(ts, indices)
        spec_cache = None if d is None else _spec(d, fs)

        out = []
        for k in feat_list:
            if isinstance(k, str) and k in _SPECTRAL_FEATURES:
                if spec_cache is None:
                    val = np.array([np.nan]) if k == "psd_raw" else np.array(np.nan)
                else:
                    freqs, psd = spec_cache
                    if k == "psd_raw":
                        val = _psd_raw_from_spec(freqs, psd)
                    elif k == "spectrum_stats":
                        val = _spectrum_stats_from_spec(freqs, psd)
                    elif k == "spectrum_auc":
                        val = _spectrum_auc_from_spec(freqs, psd, lo=lo, hi=hi)
                    else:  # spectrum_moments
                        val = _spectrum_moments_from_spec(
                            freqs, psd, order=int(_opt_val(params, "order", 4)))
                out.append((k, np.asarray(val, dtype=np.float64)))
            else:
                out.append((k, _compute_feature_py(ts, k, **params)))
        return out

    # Extended / windowed / spatially-reduced pure-Python evaluation
    unpacked = _unpack_time_first_layout(
        ts, indices=params.get("indices", None), space_axis=params.get("space_axis", None)
    )
    arr_4d, outer_shape, had_4d, was_3d = unpacked
    if arr_4d is None:
        return [(k, np.array(np.nan, dtype=np.float64)) for k in feat_list]

    blocks, has_windows = _apply_window_and_spatial_reduction_4d(
        arr_4d, params.get("times_ms", None), params
    )
    fs = float(_opt_val(params, "fs", 1.0))
    bins = int(_opt_val(params, "bins", 20))
    order = int(_opt_val(params, "order", 4))
    peak_thr = float(_opt_val(params, "peak_threshold", 0.0))
    peak_dist = float(_opt_val(params, "peak_min_distance_ms", 10.0))
    sc_tril = params.get("sc_tril", None)
    fcd_win = int(_opt_val(params, "fcd_win_samples", DEFAULT_FCD_WIN_SAMPLES))
    fcd_step = int(_opt_val(params, "fcd_step_samples", DEFAULT_FCD_STEP_SAMPLES))
    stft_win = int(_opt_val(params, "stft_win_samples", 64))
    stft_hop = int(_opt_val(params, "stft_hop_samples", 32))
    stft_fmax = float(_opt_val(params, "stft_f_max_hz", 60.0))
    fc_shrinkage = float(_opt_val(params, "fc_shrinkage", DEFAULT_FC_SHRINKAGE))
    welch_np = int(_opt_val(params, "welch_nperseg", DEFAULT_WELCH_NPERSEG))
    welch_nov = int(_opt_val(params, "welch_noverlap", DEFAULT_WELCH_NOVERLAP))
    welch_log = bool(_opt_val(params, "welch_log", DEFAULT_WELCH_LOG))
    soft_peak_temp = float(_opt_val(params, "soft_peak_temp", DEFAULT_SOFT_PEAK_TEMP))

    if sc_tril is not None and len(sc_tril) > 0 and "fc_sc_corr" in feat_list:
        n_sp_eff = blocks[0][0].shape[1]
        n_pairs_eff = (n_sp_eff * (n_sp_eff - 1) // 2) if n_sp_eff >= 2 else 0
        if n_pairs_eff > 0 and len(sc_tril) != n_pairs_eff:
            raise ValueError(
                f"sc_tril size ({len(sc_tril)}) != n_pairs ({n_pairs_eff})"
            )

    blk_params = {pk: pv for pk, pv in params.items() if pk != "indices"}

    out = []
    for k in feat_list:
        if not isinstance(k, str) or k not in ALL_FEATURES:
            if callable(k):
                win_vals = []
                for blk, _wt in blocks:
                    w_tf = np.moveaxis(blk, -1, 0)
                    win_vals.append(np.asarray(k(w_tf, **_accepted(k, blk_params)), dtype=np.float64))
                out.append((k, np.stack(win_vals, axis=0) if has_windows else win_vals[0]))
                continue
            raise KeyError(f"unknown feature {k!r}; choices: {sorted(ALL_FEATURES)}")

        win_raw = []
        freqs_saved = None
        for blk, t_w in blocks:
            n_o, n_sp_eff, n_m, T_w = blk.shape
            if k == "auc_trapz":
                if T_w == 0:
                    val = np.full((n_o, n_sp_eff, n_m), np.nan)
                else:
                    clean, bad = _sanitize_series(blk)
                    dt = (1.0 / fs) if fs > 0.0 else 1.0
                    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
                    res = np.zeros((n_o, n_sp_eff, n_m)) if T_w < 2 else trapz_fn(clean, dx=dt, axis=-1)
                    val = _mask_nonfinite(res, bad)
            elif k in ("n_peaks", "first_peak_time", "mean_ibi"):
                npk, fpk, ibi = _peak_metrics_block(blk, t_w, peak_thr, peak_dist)
                val = npk if k == "n_peaks" else (fpk if k == "first_peak_time" else ibi)
            elif k in ("fc_tril", "fc_fisher_z", "fc_summary", "fc_sc_corr", "fc_eigenspectrum"):
                n_pairs = n_sp_eff * (n_sp_eff - 1) // 2 if n_sp_eff >= 2 else 0
                if k in ("fc_tril", "fc_fisher_z"):
                    val = np.full((n_o, n_pairs, n_m), np.nan, dtype=np.float64)
                elif k == "fc_eigenspectrum":
                    val = np.full((n_o, n_sp_eff, n_m), np.nan, dtype=np.float64)
                elif k == "fc_summary":
                    val = np.full((5, n_o, 1, n_m), np.nan, dtype=np.float64)
                else:
                    val = np.full((n_o, 1, n_m), np.nan, dtype=np.float64)
                for o in range(n_o):
                    for m in range(n_m):
                        tril = _fc_tril_matrix_2d(blk[o, :, m, :])
                        if k == "fc_tril":
                            if n_pairs > 0:
                                val[o, :, m] = tril
                        elif k == "fc_fisher_z":
                            if n_pairs > 0:
                                scale = 1.0 - fc_shrinkage
                                clip_r = np.clip(scale * tril, -0.999999, 0.999999)
                                val[o, :, m] = np.where(np.isfinite(tril), np.arctanh(clip_r), np.nan)
                        elif k == "fc_eigenspectrum":
                            if n_sp_eff >= 2 and np.all(np.isfinite(tril)):
                                R = np.eye(n_sp_eff, dtype=np.float64)
                                idx_tril = np.tril_indices(n_sp_eff, -1)
                                R[idx_tril] = tril
                                R[(idx_tril[1], idx_tril[0])] = tril
                                val[o, :, m] = np.linalg.eigvalsh(R)
                        elif k == "fc_summary":
                            val[:, o, 0, m] = _fc_summary_from_tril(n_sp_eff, tril)
                        else:
                            val[o, 0, m] = _fc_sc_corr_from_tril(tril, sc_tril)
            elif k == "fcd_summary":
                val = np.full((5, n_o, 1, n_m), np.nan, dtype=np.float64)
                for o in range(n_o):
                    for m in range(n_m):
                        val[:, o, 0, m] = _fcd_summary_2d(blk[o, :, m, :], fcd_win, fcd_step)
            elif k == "kuramoto_sync":
                val = np.full((2, n_o, 1, n_m), np.nan, dtype=np.float64)
                for o in range(n_o):
                    for m in range(n_m):
                        val[:, o, 0, m] = _kuramoto_sync_2d(blk[o, :, m, :])
            elif k == "stft_tokens":
                freqs_saved, val = _stft_tokens_block(blk, fs, stft_win, stft_hop, stft_fmax)
            elif k == "psd_raw":
                if T_w == 0:
                    val = np.empty((n_o, n_sp_eff, n_m, 0), dtype=np.float64)
                    if freqs_saved is None:
                        freqs_saved = np.empty(0, dtype=np.float64)
                else:
                    from ..feature_schema import resolve_welch_window
                    eff_np, eff_nov = resolve_welch_window(T_w, welch_np, welch_nov)
                    freqs_w, psd = _spec(blk, fs, nperseg=eff_np, noverlap=eff_nov)
                    if freqs_saved is None or freqs_w.shape[0] > freqs_saved.shape[0]:
                        freqs_saved = freqs_w
                    val = psd
            elif k in _SPECTRAL_FEATURES:
                from ..feature_schema import resolve_welch_window, select_freq_band_mask
                if T_w == 0:
                    val = (
                        np.full((3, n_o, n_sp_eff, n_m), np.nan)
                        if k == "spectrum_stats"
                        else (
                            np.full((order + 1, n_o, n_sp_eff, n_m), np.nan)
                            if k == "spectrum_moments"
                            else (
                                np.full((0, n_o, n_sp_eff, n_m), np.nan)
                                if k == "welch_psd"
                                else np.full((n_o, n_sp_eff, n_m), np.nan)
                            )
                        )
                    )
                else:
                    eff_np, eff_nov = resolve_welch_window(T_w, welch_np, welch_nov)
                    freqs_w, psd_w = _spec(blk, fs, nperseg=eff_np, noverlap=eff_nov)
                    bmask = select_freq_band_mask(freqs_w, lo, hi)
                    sel = np.nonzero(bmask)[0] if bmask is not None else np.arange(freqs_w.shape[0])
                    if k == "spectrum_stats":
                        val = _spectrum_stats_from_spec(freqs_w, psd_w)
                    elif k == "spectrum_auc":
                        val = _spectrum_auc_from_spec(freqs_w, psd_w, lo=lo, hi=hi)
                    elif k == "spectrum_moments":
                        val = _spectrum_moments_from_spec(freqs_w, psd_w, order=order)
                    elif k == "welch_psd":
                        p_s = psd_w[..., sel]
                        if welch_log:
                            p_s = np.log(p_s + 1e-12)
                        val = np.moveaxis(p_s, -1, 0)
                    elif k == "spectral_centroid":
                        if sel.size == 0:
                            val = np.full((n_o, n_sp_eff, n_m), np.nan)
                        else:
                            psd_clean, bad = _sanitize_series(psd_w)
                            p_s = psd_clean[..., sel]
                            f_s = freqs_w[sel]
                            tot = np.sum(p_s, axis=-1)
                            fsum = np.sum(f_s * p_s, axis=-1)
                            pos_tot = tot > 0.0
                            res_sc = np.where(pos_tot, fsum / np.where(pos_tot, tot, 1.0), 0.0)
                            val = _mask_nonfinite(res_sc, bad)
                    else:  # soft_peak_freq
                        if sel.size == 0:
                            val = np.full((n_o, n_sp_eff, n_m), np.nan)
                        else:
                            psd_clean, bad = _sanitize_series(psd_w)
                            p_s = psd_clean[..., sel]
                            f_s = freqs_w[sel]
                            max_p = np.max(p_s, axis=-1, keepdims=True)
                            w_s = np.exp((p_s - max_p) / soft_peak_temp)
                            res_pk = np.sum(w_s * f_s, axis=-1) / np.sum(w_s, axis=-1)
                            val = _mask_nonfinite(res_pk, bad)
            elif k in ("spectral_coherence", "band_coherence"):
                from ..feature_schema import resolve_welch_window, select_freq_band_mask
                n_pairs = n_sp_eff * (n_sp_eff - 1) // 2 if n_sp_eff >= 2 else 0
                if T_w == 0:
                    val = (
                        np.full((0, n_o, n_pairs, n_m), np.nan)
                        if k == "spectral_coherence"
                        else np.full((n_o, n_pairs, n_m), np.nan)
                    )
                else:
                    eff_np, eff_nov = resolve_welch_window(T_w, welch_np, welch_nov)
                    freqs_c = np.arange(eff_np // 2 + 1, dtype=np.float64) * (fs / float(eff_np))
                    bmask = select_freq_band_mask(freqs_c, lo, hi)
                    sel = np.nonzero(bmask)[0] if bmask is not None else np.arange(freqs_c.shape[0])
                    if k == "spectral_coherence":
                        val = np.full((len(sel), n_o, n_pairs, n_m), np.nan, dtype=np.float64)
                    else:
                        val = np.full((n_o, n_pairs, n_m), np.nan, dtype=np.float64)
                    for o in range(n_o):
                        for m in range(n_m):
                            coh_sp = _compute_welch_coherence_2d(blk[o, :, m, :], fs, eff_np, eff_nov, sel)
                            if k == "spectral_coherence":
                                val[:, o, :, m] = coh_sp
                            elif coh_sp.shape[0] > 0:
                                val[o, :, m] = np.mean(coh_sp, axis=0)
            elif k == "temporal_centroid":
                if T_w == 0:
                    val = np.full((n_o, n_sp_eff, n_m), np.nan)
                else:
                    w_tf = np.moveaxis(blk, -1, 0)
                    val = np.asarray(calc_centroid(w_tf), dtype=np.float64)
            else:
                if T_w == 0:
                    val = (
                        np.full((order + 1, n_o, n_sp_eff, n_m), np.nan)
                        if k == "moments"
                        else (
                            np.full((5, n_o, n_sp_eff, n_m), np.nan)
                            if k == "temporal_moments"
                            else np.full((n_o, n_sp_eff, n_m), np.nan)
                        )
                    )
                else:
                    w_tf = np.moveaxis(blk, -1, 0)  # (T_w, n_o, n_sp_eff, n_m)
                    val = np.asarray(ALL_FEATURES[k](w_tf, **_accepted(ALL_FEATURES[k], blk_params)), dtype=np.float64)
            win_raw.append(val)

        if has_windows and k in ("welch_psd", "spectral_coherence", "stft_tokens"):
            win_raw = _pad_window_axis(win_raw, axis=0)
        elif has_windows and k == "psd_raw":
            win_raw = _pad_window_axis(win_raw, axis=-1)

        if k in ("psd_raw", "stft_tokens"):
            stacked = np.stack(win_raw, axis=0) if has_windows else win_raw[0]
            res = _reshape_nd_feature_out(
                k, (freqs_saved if freqs_saved is not None else np.empty(0), stacked),
                outer_shape, had_4d, was_3d, has_windows,
            )
        else:
            stacked = np.stack(win_raw, axis=0) if has_windows else win_raw[0]
            res = _reshape_nd_feature_out(k, stacked, outer_shape, had_4d, was_3d, has_windows)
        out.append((k, np.asarray(res, dtype=np.float64)))
    return out


def _build_cpp_feature_params(params):
    ir_mod = _get_cpp_ir()
    fp_cls = getattr(ir_mod, "FeatureParams", None)
    from_opts = getattr(fp_cls, "from_options", None)
    if from_opts is None:
        return None
    return from_opts(params)


def _try_compute_features_cpp(ts, feat_list, params):
    """Optional C++ fast path delegating to ``_cpp.compute_features`` or ``compute_features_v2``."""
    if not feat_list:
        return None
    if any(not isinstance(k, str) or k not in ALL_FEATURES for k in feat_list):
        return None
    order = int(_opt_val(params, "order", 4))
    bins = int(_opt_val(params, "bins", 20))
    if bins <= 0 or order < 0 or ("moments" in feat_list and order > 4):
        return None

    lo, hi = _resolve_band_bounds(params)
    use_v2 = any(k in EXTENDED_FEATURES for k in feat_list) or any(
        k in _EXTENDED_PARAM_KEYS for k in params
    )
    if not use_v2:
        cpp_fn = _get_cpp_compute_features()
        if cpp_fn is None:
            return None
        indices = params.get("indices", None)
        arr = np.asarray(ts)
        if arr.ndim == 1:
            arr = arr[:, None]
        if indices is not None:
            arr = np.take(arr, indices, axis=1)
        if arr.shape[0] == 0:
            return None

        moved = np.moveaxis(arr, 0, -1)
        leading = moved.shape[:-1]
        n_time = moved.shape[-1]
        n_series = int(np.prod(leading))
        if n_series == 0:
            return None

        dtype = np.float32 if arr.dtype == np.float32 else np.float64
        flat = np.ascontiguousarray(moved, dtype=dtype).reshape(n_series, n_time)

        fs = float(_opt_val(params, "fs", 1.0))
        raw = cpp_fn(flat, feat_list, fs=fs, bins=bins, order=order, lo=lo, hi=hi)
        raw_map = dict(raw) if not isinstance(raw, dict) else raw

        out = []
        for k in feat_list:
            val = raw_map[k]
            if k == "psd_raw":
                if isinstance(val, tuple):
                    freqs, psd_2d = np.asarray(val[0], dtype=np.float64), np.asarray(val[1], dtype=np.float64)
                else:
                    v_arr = np.asarray(val, dtype=np.float64)
                    freqs = v_arr[0]
                    psd_2d = v_arr[1:]
                psd_r = psd_2d.reshape(leading + (freqs.shape[0],))
                res = _psd_raw_from_spec(freqs, psd_r)
            elif k in ("moments", "spectrum_stats", "spectrum_moments"):
                v_arr = np.asarray(val, dtype=np.float64)
                res = v_arr.reshape((v_arr.shape[0],) + leading)
            else:
                v_arr = np.asarray(val, dtype=np.float64)
                res = v_arr.reshape(leading)
            out.append((k, np.asarray(res, dtype=np.float64)))
        return out

    cpp_v2 = _get_cpp_compute_features_v2()
    if cpp_v2 is None:
        return None
    fp = _build_cpp_feature_params(params)
    if fp is None:
        return None
    unpacked = _unpack_time_first_layout(
        ts, indices=params.get("indices", None), space_axis=params.get("space_axis", None)
    )
    arr_4d, outer_shape, had_4d, was_3d = unpacked
    if arr_4d is None:
        return None
    dtype = np.float32 if np.asarray(ts).dtype == np.float32 else np.float64
    arr_c = np.ascontiguousarray(arr_4d, dtype=dtype)
    times_ms = params.get("times_ms", None)
    raw = cpp_v2(arr_c, feat_list, params=fp, times_ms=times_ms)
    raw_map = dict(raw) if not isinstance(raw, dict) else raw
    has_windows = bool(fp.windows_ms)
    return [
        (
            k,
            np.asarray(
                _reshape_nd_feature_out(
                    k, raw_map[k], outer_shape, had_4d, was_3d, has_windows
                ),
                dtype=np.float64,
            ),
        )
        for k in feat_list
    ]


def compute_feature(ts, feature, **params):
    """Compute one feature over ``ts``, returned as a raw array.

    ``ts`` is time-first ``(n_samples, leading...)`` (monitor layout);
    ``feature`` is a key in :data:`ALL_FEATURES` or a callable.  Keyword args
    (``fs``, ``bins``, ``burn_in_ms``, ``windows_ms``, ...) are forwarded.
    """
    from ..feature_schema import canonicalize_feature_name

    use_cpp = params.pop("use_cpp", True)
    if isinstance(feature, str):
        canon = canonicalize_feature_name(feature)
        if canon in ALL_FEATURES:
            return compute_features(ts, [canon], use_cpp=use_cpp, **params)[0][1]
    return _compute_feature_py(ts, feature, **params)


def compute_features(ts, features, **params):
    """Compute several features over ``ts``.

    Returns a list of ``(feature_name, array)`` where each array has the
    reduced per-(region, mode[, lane]) shape for the moved time axis.
    """
    from ..feature_schema import canonicalize_feature_name, validate_feature_options

    use_cpp = params.pop("use_cpp", True)
    feat_list = [
        canonicalize_feature_name(f) if isinstance(f, str) else f
        for f in features
    ]
    params = validate_feature_options(params, features=feat_list)
    if use_cpp:
        cpp_out = _try_compute_features_cpp(ts, feat_list, params)
        if cpp_out is not None:
            return cpp_out
    return _compute_features_py(ts, feat_list, **params)


def feature_table(ts, features=None, **params):
    """Return a tidy ``(n_regions, n_components)`` float table for a single
    time-first series, best for one network / one monitor channel.  Only
    scalar-per-region features are included by default; ``psd_raw``,
    ``moments`` and ``spectrum_stats`` (which are multi-output) must be
    requested explicitly.

    Layout: one row per region; each feature contributes one column per
    output component (scalar features contribute one column).  Supplied
    options (``fs``, ``bins``, ``order``, ``lo``/``hi``, ...) are forwarded
    to every feature, which accepts the ones it knows.  ``psd_raw``'s
    leading frequency header row is stripped (frequencies are implicit in
    the column order, ``fs`` sets the spacing); its remaining per-region
    spectra become one column per frequency bin.  Feature results are
    never truncated: a feature whose region count disagrees with the table
    raises instead.
    """
    if features is None:
        features = [k for k in FEATURES
                    if k not in ("psd_raw", "moments", "spectrum_stats",
                                 "spectrum_moments")]
    computed = compute_features(ts, features, **params)
    cols = []
    n_regions = None
    for k, v in computed:
        v = np.asarray(v, dtype=np.float64)
        if k == "psd_raw":
            # axis-0 row 0 is the shared frequency grid header; the rest are
            # per-region (per region-mode for higher-rank input) spectra,
            # flattened to rows and transposed into frequency columns
            if v.ndim < 2 or v.shape[0] < 1:
                raise ValueError(f"psd_raw returned {v.shape}; expected "
                                 "(1 + n_regions, ..., n_freq)")
            v1 = v[1:]
            v = v1.reshape(int(np.prod(v1.shape[:-1])), v1.shape[-1])   # (regions..., n_freq) columns
        elif k in (
            "moments",
            "temporal_moments",
            "spectrum_stats",
            "spectrum_moments",
            "welch_psd",
        ):
            # these stack their components on a NEW axis 0:
            # (n_components, regions...) -> (regions..., n_components) columns
            if v.ndim < 2:
                v = v.reshape(-1, 1)
            else:
                v = v.reshape(v.shape[0], int(np.prod(v.shape[1:]))).T
        else:
            # scalar per region(-mode) element: the leading shape IS the
            # region-mode row space (time already reduced), so every
            # element becomes a row and the single scalar a column
            v = v.reshape(-1, 1)
        if v.ndim != 2:
            raise ValueError(f"feature {k!r} produced rank-{v.ndim} output")
        if n_regions is None:
            n_regions = v.shape[0]
        elif v.shape[0] != n_regions:
            raise ValueError(
                f"feature {k!r} returned {v.shape[0]} region rows; the "
                f"table has {n_regions} — refusing to truncate")
        cols.append(v)
    if not cols:
        return np.empty((0, 0), dtype=np.float64)
    return np.concatenate(cols, axis=1)
