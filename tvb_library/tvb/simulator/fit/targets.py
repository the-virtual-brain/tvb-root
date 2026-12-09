# -*- coding: utf-8 -*-
"""Differentiable fitting targets backed by C++ VJP kernels in ``_cpp.fit``."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ._ext import _cpp
from tvb.simulator.backend.feature_schema import (
    DEFAULT_FC_SHRINKAGE,
    get_feature_spec,
    infer_fs_hz_from_times_ms,
    normalize_feature_options,
    resolve_welch_window,
    select_freq_band_mask,
)

_cpp_fit = _cpp.fit


def _align_target_shape(target: np.ndarray, ref: np.ndarray, name: str) -> np.ndarray:
    """Align singleton axes of *target* to *ref*, rejecting axis transpositions or non-finite values."""
    tgt = np.ascontiguousarray(target, dtype=np.float64)
    if not np.all(np.isfinite(tgt)):
        raise ValueError(f"{name}: target contains non-finite values")
    if tgt.shape == ref.shape:
        return tgt
    if ref.ndim == 1 and tgt.ndim in (2, 3) and tgt.size == ref.size:
        return tgt.reshape(ref.shape)
    tgt_ns = tuple(d for d in tgt.shape if d != 1)
    ref_ns = tuple(d for d in ref.shape if d != 1)
    if tgt_ns != ref_ns:
        raise ValueError(
            f"{name} shape mismatch: simulated {ref.shape} vs target {tgt.shape}"
        )
    if tgt.ndim >= 2 and ref.ndim >= 2 and tgt.shape[0] > 1 and ref.shape[0] > 1:
        if tgt.shape[0] != ref.shape[0]:
            raise ValueError(
                f"{name} leading-axis mismatch: simulated {ref.shape} vs target {tgt.shape}"
            )
    return tgt.reshape(ref.shape)


def _broadcast_weights(weights: np.ndarray, ref: np.ndarray, name: str) -> np.ndarray:
    """Broadcast or singleton-align *weights* to match *ref.shape*."""
    w = np.ascontiguousarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{name}: weights contain non-finite values")
    if w.shape == ref.shape:
        return w
    if w.ndim <= ref.ndim:
        try:
            return np.ascontiguousarray(np.broadcast_to(w, ref.shape), dtype=np.float64)
        except ValueError:
            pass
    return _align_target_shape(w, ref, name)


def _fft_psd_and_backprop(
    y: np.ndarray, opt: Dict[str, Any], *, taper_default: str
) -> Tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Evaluate periodogram ``(freqs_sel, P_sel)`` over ``axis=0`` and return its VJP wrt ``y``."""
    T, _ = y.shape
    dt_ms = float(opt.get("dt", 1.0))
    fs = float(opt["fs"]) if "fs" in opt else (1000.0 / max(dt_ms, 1e-12))
    detrend_mean = bool(opt.get("detrend_mean", True))
    taper = str(opt.get("taper", taper_default)).lower()
    use_normalize = bool(opt.get("normalize", False))
    eps = float(opt.get("eps", 1e-12))

    yd = y - np.mean(y, axis=0, keepdims=True) if detrend_mean else y
    if taper == "hann" and T > 1:
        win = np.hanning(T).reshape(-1, 1)
    else:
        win = np.ones((T, 1), dtype=np.float64)
    w_norm = max(float(np.sum(win[:, 0] ** 2)) * max(fs, 1e-12), 1e-24)
    yw = yd * win
    spec = np.fft.rfft(yw, axis=0)
    freqs_all = np.fft.rfftfreq(T, d=1.0 / max(fs, 1e-12))
    P_full = (spec.real * spec.real + spec.imag * spec.imag) / w_norm

    lo = opt.get("lo", None)
    hi = opt.get("hi", None)
    mask = opt.get("freq_mask", None)
    if mask is not None:
        freq_mask = np.asarray(mask, dtype=bool)
    else:
        freq_mask = np.ones(freqs_all.shape, dtype=bool)
        if lo is not None:
            freq_mask &= freqs_all >= float(lo)
        if hi is not None:
            freq_mask &= freqs_all <= float(hi)
    freqs_sel = freqs_all[freq_mask]
    P_band = P_full[freq_mask]
    if use_normalize:
        tot = np.sum(P_band, axis=0, keepdims=True) + eps
        P_out = P_band / tot
    else:
        tot = None
        P_out = P_band

    def _backprop(g_p_out: np.ndarray) -> np.ndarray:
        gp_band = np.asarray(g_p_out, dtype=np.float64).reshape(P_band.shape)
        if use_normalize and tot is not None:
            gp_band = (gp_band - np.sum(gp_band * P_out, axis=0, keepdims=True)) / tot
        gp_full = np.zeros_like(P_full)
        gp_full[freq_mask] = gp_band
        z_adj = gp_full * spec
        z_adj[0, :] *= 2.0
        if T % 2 == 0 and z_adj.shape[0] > 1:
            z_adj[-1, :] *= 2.0
        gyw = float(T) * np.fft.irfft(z_adj, n=T, axis=0) / w_norm
        gyd = gyw * win
        if detrend_mean:
            gyd = gyd - np.mean(gyd, axis=0, keepdims=True)
        return gyd

    return freqs_sel, P_out, _backprop


def _linear_quantile_and_weights(
    col: np.ndarray, q: float
) -> Tuple[float, Tuple[int, float, int, float]]:
    """Return linear quantile value and ``(i_lo, w_lo, i_hi, w_hi)`` subgradient indices/weights."""
    n = int(col.size)
    order = np.argsort(col, kind="stable")
    pos = float(q) * float(n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - float(lo)
    i_lo = int(order[lo])
    i_hi = int(order[hi])
    if hi == lo:
        return float(col[i_lo]), (i_lo, 1.0, i_hi, 0.0)
    val = (1.0 - frac) * float(col[i_lo]) + frac * float(col[i_hi])
    return val, (i_lo, 1.0 - frac, i_hi, frac)


_SPATIAL_FEATURES = frozenset({
    "fc",
    "fc_tril",
    "fc_corrcoef_tril",
    "fc_fisher_z",
    "fc_eigenspectrum",
    "fc_summary",
    "fc_sc_corr",
    "fcd",
    "fcd_wasserstein",
    "fcd_summary",
    "coherence",
    "spectral_coherence",
    "band_coherence",
    "kuramoto",
    "kuramoto_sync",
})

_MOMENT_ROW_IDX = {
    "mean": 0,
    "auc": 0,
    "std": 1,
    "skewness": 2,
    "skew": 2,
    "kurtosis": 3,
    "log_power": 4,
}

_NON_DIFFERENTIABLE_VBI_HINTS = {
    "zero_crossing": (
        "FeatureTarget('zero_crossing') is piecewise constant and non-differentiable; "
        "use FeatureTarget('surrogates') (smooth zero-crossing surrogate) instead."
    ),
    "peak_freq": (
        "FeatureTarget('peak_freq') uses discrete argmax; "
        "use FeatureTarget('soft_peak_freq') instead."
    ),
    "n_peaks": (
        "FeatureTarget('n_peaks') uses discrete threshold peak counting; "
        "use FeatureTarget('soft_peak_freq') or FeatureTarget('surrogates') instead."
    ),
    "first_peak_time": (
        "FeatureTarget('first_peak_time') uses discrete peak indexing; "
        "use FeatureTarget('temporal_centroid') or FeatureTarget('soft_peak_freq') instead."
    ),
    "mean_ibi": (
        "FeatureTarget('mean_ibi') uses discrete peak detection; "
        "use FeatureTarget('soft_peak_freq') instead."
    ),
    "stft_tokens": (
        "FeatureTarget('stft_tokens') produces high-dimensional spectrogram tokens; "
        "use FeatureTarget('welch_psd') or FeatureTarget('spectral_coherence') instead."
    ),
    "spectrum_stats": (
        "FeatureTarget('spectrum_stats') includes discrete argmax peak frequency; "
        "use FeatureTarget('spectral_centroid') or FeatureTarget('soft_peak_freq') instead."
    ),
    "spectrum_auc": (
        "FeatureTarget('spectrum_auc') is exposed for SBI sweeps; "
        "use FeatureTarget('welch_psd') with lo/hi band options instead."
    ),
    "spectrum_moments": (
        "FeatureTarget('spectrum_moments') is exposed for SBI sweeps; "
        "use FeatureTarget('welch_psd') or FeatureTarget('spectral_centroid') instead."
    ),
    "min": (
        "FeatureTarget('min') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "calc_min": (
        "FeatureTarget('calc_min') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "max": (
        "FeatureTarget('max') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "calc_max": (
        "FeatureTarget('calc_max') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "median": (
        "FeatureTarget('median') is an order statistic; "
        "use FeatureTarget('mean') or FeatureTarget('temporal_moments') instead."
    ),
    "calc_median": (
        "FeatureTarget('calc_median') is an order statistic; "
        "use FeatureTarget('mean') or FeatureTarget('temporal_moments') instead."
    ),
    "interq_range": (
        "FeatureTarget('interq_range') is a quantile difference; "
        "use FeatureTarget('iqr'), FeatureTarget('std'), or FeatureTarget('var') instead."
    ),
    "entropy": (
        "FeatureTarget('entropy') uses discontinuous histogram binning; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('welch_psd') instead."
    ),
    "calc_entropy": (
        "FeatureTarget('calc_entropy') uses discontinuous histogram binning; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('welch_psd') instead."
    ),
    "burstiness": (
        "FeatureTarget('burstiness') is event-threshold based; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
}


def _combine_feature_loss(
    feat: np.ndarray,
    target: np.ndarray,
    loss_kind: str,
    delta: float = 1.0,
    eps: float = 1e-6,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Compute scalar loss and ``d(loss)/d(feat)`` via ``_cpp.fit`` loss kernels."""
    f = np.ascontiguousarray(feat, dtype=np.float64)
    t = _align_target_shape(target, f, "FeatureTarget")
    if loss_kind == "mse":
        w = (
            None
            if weights is None
            else _align_target_shape(weights, f, "FeatureTarget weights")
        )
        loss, g = _cpp_fit.loss_mse_vjp(f, t, w)
        return float(loss), np.asarray(g, dtype=np.float64)
    if loss_kind == "l1":
        loss, g = _cpp_fit.loss_l1_vjp(f, t, float(eps))
        return float(loss), np.asarray(g, dtype=np.float64)
    if loss_kind == "huber":
        loss, g = _cpp_fit.loss_huber_vjp(f, t, float(delta))
        return float(loss), np.asarray(g, dtype=np.float64)
    if loss_kind == "cosine":
        loss, g = _cpp_fit.loss_cosine_distance_vjp(f, t, float(eps))
        return float(loss), np.asarray(g, dtype=np.float64)
    if loss_kind == "pearson":
        f2 = f.reshape(-1, 1) if f.ndim == 1 else f
        t2 = t.reshape(-1, 1) if t.ndim == 1 else t
        loss, g = _cpp_fit.loss_pearson_corr_vjp(f2, t2, float(eps))
        return float(loss), np.asarray(g, dtype=np.float64).reshape(f.shape)
    if loss_kind == "zscore_mse":
        f2 = f.reshape(-1, 1) if f.ndim == 1 else f
        t2 = t.reshape(-1, 1) if t.ndim == 1 else t
        loss, g = _cpp_fit.loss_zscore_mse_vjp(f2, t2, float(eps))
        return float(loss), np.asarray(g, dtype=np.float64).reshape(f.shape)
    raise ValueError(f"Unsupported loss kind {loss_kind!r}")


class BaseTarget:
    """Base objective target mapping one monitor array -> ``(loss, cotan_f32)``."""

    monitor_idx: int = 0
    weight: float = 1.0

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        raise NotImplementedError


@dataclass
class TrajectoryTarget(BaseTarget):
    """Direct time-series discrepancy target on monitor emission ``(T, ...)``."""

    target_data: np.ndarray
    monitor_idx: int = 0
    loss: str = "mse"
    weight: float = 1.0
    weights: Optional[np.ndarray] = None
    delta: float = 1.0
    w_env: float = 1.0
    w_phase: float = 1.0
    eps: float = 1e-6
    voi: Optional[int] = None
    mode: Optional[int] = None

    def __post_init__(self):
        arr = np.asarray(self.target_data, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("TrajectoryTarget.target_data contains non-finite values")

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        full_y = np.ascontiguousarray(data, dtype=np.float64)
        if full_y.shape[0] == 0:
            raise ValueError(
                "TrajectoryTarget received 0 post-burn samples; reduce burn_in or increase simulation_length."
            )
        w_eff = self.weights
        if (self.voi is not None or self.mode is not None) and full_y.ndim == 4:
            v_sl = slice(None) if self.voi is None else int(self.voi)
            m_sl = slice(None) if self.mode is None else int(self.mode)
            y_slice = np.ascontiguousarray(full_y[:, v_sl, :, m_sl], dtype=np.float64)
            tgt = _align_target_shape(self.target_data, y_slice, "TrajectoryTarget")
            if w_eff is not None:
                w_arr = np.asarray(w_eff, dtype=np.float64)
                if w_arr.ndim == 4 and w_arr.shape[1] == full_y.shape[1] and w_arr.shape[3] == full_y.shape[3]:
                    w_eff = w_arr[:, v_sl, :, m_sl]
                elif w_arr.ndim == 4 and w_arr.shape[1] in (1, y_slice.shape[1]):
                    w_eff = w_arr
            y = np.ascontiguousarray(y_slice.reshape(full_y.shape[0], -1), dtype=np.float64)
            tgt = np.ascontiguousarray(tgt.reshape(y.shape), dtype=np.float64)
            w_ref = y_slice
        else:
            tgt = _align_target_shape(self.target_data, full_y, "TrajectoryTarget")
            y = full_y
            w_ref = tgt
        if self.loss == "mse":
            w = (
                None
                if w_eff is None
                else np.ascontiguousarray(
                    _broadcast_weights(w_eff, w_ref, "TrajectoryTarget weights").reshape(tgt.shape),
                    dtype=np.float64,
                )
            )
            l_val, g = _cpp_fit.loss_mse_vjp(y, tgt, w)
        elif self.loss == "l1":
            l_val, g = _cpp_fit.loss_l1_vjp(y, tgt, float(self.eps))
        elif self.loss == "huber":
            l_val, g = _cpp_fit.loss_huber_vjp(y, tgt, float(self.delta))
        elif self.loss == "zscore_mse":
            l_val, g = _cpp_fit.loss_zscore_mse_vjp(y, tgt, float(self.eps))
        elif self.loss == "pearson":
            l_val, g = _cpp_fit.loss_pearson_corr_vjp(y, tgt, float(self.eps))
        elif self.loss == "cosine":
            l_val, g = _cpp_fit.loss_cosine_distance_vjp(y, tgt, float(self.eps))
        elif self.loss == "envelope_phase":
            l_val, g = _cpp_fit.loss_envelope_phase_vjp(
                y, tgt, float(self.w_env), float(self.w_phase), float(self.eps)
            )
        else:
            raise ValueError(f"Unsupported TrajectoryTarget loss {self.loss!r}")
        loss_w = float(self.weight) * float(l_val)
        if not compute_grad:
            return loss_w, None
        g_arr = float(self.weight) * np.asarray(g, dtype=np.float64)
        if (self.voi is not None or self.mode is not None) and full_y.ndim == 4:
            cot_full = np.zeros_like(full_y, dtype=np.float32)
            v_sl = slice(None) if self.voi is None else int(self.voi)
            m_sl = slice(None) if self.mode is None else int(self.mode)
            cot_full[:, v_sl, :, m_sl] = g_arr.reshape(cot_full[:, v_sl, :, m_sl].shape).astype(np.float32)
            return loss_w, cot_full
        return loss_w, np.ascontiguousarray(g_arr, dtype=np.float32)


def _eff_space_count(sr: Optional[str], n_space: int, roi_indices: Optional[Sequence[int]]) -> int:
    if sr == "mean":
        return 1
    if sr == "mean_std":
        return 2
    if sr == "roi_subset":
        return len(roi_indices) if roi_indices is not None else n_space
    return n_space


def _select_spectral_bins(
    freqs: np.ndarray, opt: Mapping[str, Any]
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return ``(freqs_sel, selector)`` honoring ``freq_mask`` and/or ``[lo, hi]``."""
    raw_mask = opt.get("freq_mask", None)
    bmask = select_freq_band_mask(freqs, opt.get("lo"), opt.get("hi"))
    if raw_mask is not None:
        m_arr = np.asarray(raw_mask)
        if m_arr.dtype == bool and bmask is not None:
            m_arr = m_arr & bmask
        freqs_sel = freqs[m_arr]
        if freqs_sel.size == 0:
            raise ValueError("Spectral frequency selection matched 0 bins.")
        return freqs_sel, m_arr
    if bmask is not None:
        if not np.any(bmask):
            raise ValueError(
                f"Frequency band [{opt.get('lo')}, {opt.get('hi')}] matched 0 bins."
            )
        return freqs[bmask], bmask
    return freqs, None


def _welch_psd_and_backprop(
    y: np.ndarray, opt: Mapping[str, Any]
) -> Tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Evaluate Welch PSD over selected bins and return its VJP wrt ``y``."""
    eff_np, eff_nov = resolve_welch_window(
        y.shape[0], opt.get("nperseg", 256), opt.get("noverlap", -1)
    )
    fs = float(opt.get("fs", 1000.0))
    freqs, psd_raw, _ = _cpp_fit.welch_psd_vjp(y, eff_np, eff_nov, fs, None)
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    psd_full = np.asarray(psd_raw, dtype=np.float64)
    freqs_sel, sel = _select_spectral_bins(freqs_arr, opt)
    psd_sel = psd_full[sel] if sel is not None else psd_full

    def _backprop(g_sel: np.ndarray) -> np.ndarray:
        gs = np.asarray(g_sel, dtype=np.float64).reshape(psd_sel.shape)
        if sel is not None:
            g_full = np.zeros_like(psd_full)
            np.add.at(g_full, sel, gs)
        else:
            g_full = gs
        _, _, gy = _cpp_fit.welch_psd_vjp(
            y, eff_np, eff_nov, fs, np.ascontiguousarray(g_full).ravel()
        )
        return np.asarray(gy, dtype=np.float64)

    return freqs_sel, psd_sel, _backprop


def _coherence_and_backprop(
    y: np.ndarray, opt: Mapping[str, Any]
) -> Tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Evaluate Welch coherence over selected bins and return its VJP wrt ``y``."""
    eff_np, eff_nov = resolve_welch_window(
        y.shape[0], opt.get("nperseg", 256), opt.get("noverlap", -1)
    )
    fs = float(opt.get("fs", 1000.0))
    eps = float(opt.get("eps", 1e-12))
    freqs, coh_raw, _ = _cpp_fit.spectral_coherence_vjp(
        y, eff_np, eff_nov, fs, None, eps
    )
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    coh_full = np.asarray(coh_raw, dtype=np.float64)
    freqs_sel, sel = _select_spectral_bins(freqs_arr, opt)
    coh_sel = coh_full[sel] if sel is not None else coh_full

    def _backprop(g_sel: np.ndarray) -> np.ndarray:
        gs = np.asarray(g_sel, dtype=np.float64).reshape(coh_sel.shape)
        if sel is not None:
            g_full = np.zeros_like(coh_full)
            np.add.at(g_full, sel, gs)
        else:
            g_full = gs
        _, _, gy = _cpp_fit.spectral_coherence_vjp(
            y, eff_np, eff_nov, fs, np.ascontiguousarray(g_full).ravel(), eps
        )
        return np.asarray(gy, dtype=np.float64)

    return freqs_sel, coh_sel, _backprop


def _fc_sc_corr_and_backprop(
    y: np.ndarray, opt: Mapping[str, Any]
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Evaluate Pearson correlation between ``fc_tril`` and ``sc_tril`` + VJP."""
    sc_raw = opt.get("sc_tril", None)
    if sc_raw is None:
        raise ValueError("FeatureTarget('fc_sc_corr') requires options['sc_tril'].")
    sc = np.asarray(sc_raw, dtype=np.float64).ravel()
    eps = float(opt.get("eps", 1e-6))
    r_tril, _ = _cpp_fit.fc_corrcoef_tril_vjp(y, None, False, 0.0, eps)
    r_arr = np.asarray(r_tril, dtype=np.float64).ravel()
    if sc.size != r_arr.size or r_arr.size < 2:
        raise ValueError(
            f"fc_sc_corr sc_tril size ({sc.size}) must match n_pairs ({r_arr.size}) >= 2."
        )
    dr = r_arr - np.mean(r_arr)
    ds = sc - np.mean(sc)
    nr = math.sqrt(float(np.sum(dr * dr)) + eps * eps)
    ns = math.sqrt(float(np.sum(ds * ds)))
    if ns <= 0.0 or not math.isfinite(ns):
        raise ValueError("FeatureTarget('fc_sc_corr') requires non-constant sc_tril.")
    corr = float(np.sum(dr * ds)) / (nr * ns)
    feat = np.array([corr], dtype=np.float64)

    def _backprop(g_feat: np.ndarray) -> np.ndarray:
        gc = float(np.asarray(g_feat, dtype=np.float64).ravel()[0])
        g_dr = gc * (ds / (nr * ns) - corr * dr / (nr * nr))
        g_r = np.ascontiguousarray(g_dr - np.mean(g_dr), dtype=np.float64)
        _, gy = _cpp_fit.fc_corrcoef_tril_vjp(y, g_r, False, 0.0, eps)
        return np.asarray(gy, dtype=np.float64)

    return feat, _backprop


def _fc_summary_and_backprop(
    y: np.ndarray, opt: Mapping[str, Any]
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Evaluate 5-component FC summary ``[mean, std, skew, kurt, lambda_max/C]`` + VJP."""
    C_dim = y.shape[1]
    if C_dim < 2:
        raise ValueError("FeatureTarget('fc_summary') requires >= 2 spatial channels.")
    eps = float(opt.get("eps", 1e-6))
    r_tril, _ = _cpp_fit.fc_corrcoef_tril_vjp(y, None, False, 0.0, eps)
    r_arr = np.asarray(r_tril, dtype=np.float64).ravel()
    r_col = np.ascontiguousarray(r_arr, dtype=np.float64).reshape(-1, 1)
    mom5, _ = _cpp_fit.temporal_moments_vjp(r_col, None, eps)
    m5 = np.asarray(mom5, dtype=np.float64).ravel()
    m2_fc = float(np.mean((r_arr - np.mean(r_arr)) ** 2))
    degenerate_moments = (r_arr.size < 2) or (m2_fc <= 1e-30)
    skew_v = 0.0 if degenerate_moments else float(m5[2])
    kurt_v = 0.0 if degenerate_moments else float(m5[3])
    evals, _ = _cpp_fit.fc_eigenspectrum_vjp(y, None, eps)
    lam_norm = float(np.asarray(evals, dtype=np.float64)[-1]) / float(C_dim)
    feat = np.array([m5[0], m5[1], skew_v, kurt_v, lam_norm], dtype=np.float64)

    def _backprop(g_feat: np.ndarray) -> np.ndarray:
        g5 = np.asarray(g_feat, dtype=np.float64).ravel()
        gm = np.zeros((5, 1), dtype=np.float64)
        gm[0, 0] = g5[0]
        gm[1, 0] = g5[1]
        if not degenerate_moments:
            gm[2, 0] = g5[2]
            gm[3, 0] = g5[3]
        _, g_r = _cpp_fit.temporal_moments_vjp(r_col, gm.ravel(), eps)
        _, gy_fc = _cpp_fit.fc_corrcoef_tril_vjp(
            y, np.ascontiguousarray(g_r, dtype=np.float64).ravel(), False, 0.0, eps
        )
        ge = np.zeros(C_dim, dtype=np.float64)
        ge[-1] = g5[4] / float(C_dim)
        _, gy_eig = _cpp_fit.fc_eigenspectrum_vjp(y, ge, eps)
        return np.asarray(gy_fc, dtype=np.float64) + np.asarray(gy_eig, dtype=np.float64)

    return feat, _backprop


def _fcd_summary_and_backprop(
    y: np.ndarray, opt: Mapping[str, Any]
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Evaluate 5-component FCD summary ``[mean, std, q25, median, q75]`` + VJP."""
    win_len = int(opt.get("fcd_win_samples", opt.get("window_len", 10)))
    win_step = int(
        opt.get("fcd_step_samples", opt.get("window_step", max(1, win_len // 2)))
    )
    eps = float(opt.get("eps", 1e-6))
    T_len, C_len = y.shape
    if C_len < 3 or win_len < 2 or win_step < 1 or win_len > T_len:
        raise ValueError(
            "FeatureTarget('fcd_summary') requires C >= 3 and 2 <= fcd_win_samples <= T."
        )
    W = (T_len - win_len) // win_step + 1
    if W < 2:
        raise ValueError("FeatureTarget('fcd_summary') requires >= 2 sliding windows.")
    M = C_len * (C_len - 1) // 2
    r_wins = np.empty((W, M), dtype=np.float64)
    V_mat = np.empty((W, M), dtype=np.float64)
    norms = np.empty(W, dtype=np.float64)
    for w_idx in range(W):
        yw = y[w_idx * win_step : w_idx * win_step + win_len]
        rw, _ = _cpp_fit.fc_corrcoef_tril_vjp(yw, None, False, 0.0, eps)
        r_arr = np.asarray(rw, dtype=np.float64)
        r_wins[w_idx] = r_arr
        uw = r_arr - np.mean(r_arr)
        nw = math.sqrt(float(np.sum(uw * uw)) + eps * eps)
        norms[w_idx] = nw
        V_mat[w_idx] = uw / nw

    fcd_mat = V_mat @ V_mat.T
    idx_a, idx_b = np.tril_indices(W, -1)
    f_vec = np.ascontiguousarray(fcd_mat[idx_a, idx_b], dtype=np.float64)
    n_fcd = f_vec.size
    mean_f = float(np.mean(f_vec))
    df = f_vec - mean_f
    std_f = math.sqrt(float(np.mean(df * df)) + eps * eps)
    q25, w25 = _linear_quantile_and_weights(f_vec, 0.25)
    q50, w50 = _linear_quantile_and_weights(f_vec, 0.50)
    q75, w75 = _linear_quantile_and_weights(f_vec, 0.75)
    feat = np.array([mean_f, std_f, q25, q50, q75], dtype=np.float64)

    def _backprop(g_feat: np.ndarray) -> np.ndarray:
        g5 = np.asarray(g_feat, dtype=np.float64).ravel()
        gf = np.full(n_fcd, g5[0] / float(n_fcd), dtype=np.float64)
        gf += g5[1] * df / (float(n_fcd) * std_f)
        for gq, (il, wl, ih, wh) in ((g5[2], w25), (g5[3], w50), (g5[4], w75)):
            gf[il] += float(gq) * wl
            gf[ih] += float(gq) * wh
        G_mat = np.zeros((W, W), dtype=np.float64)
        G_mat[idx_a, idx_b] = gf
        G_mat[idx_b, idx_a] = gf
        g_V = G_mat @ V_mat
        gy = np.zeros_like(y, dtype=np.float64)
        for w_idx in range(W):
            gv = g_V[w_idx]
            vw = V_mat[w_idx]
            gu = (gv - float(np.dot(gv, vw)) * vw) / norms[w_idx]
            gr = np.ascontiguousarray(gu - np.mean(gu), dtype=np.float64)
            yw = y[w_idx * win_step : w_idx * win_step + win_len]
            _, gy_w = _cpp_fit.fc_corrcoef_tril_vjp(yw, gr, False, 0.0, eps)
            gy[w_idx * win_step : w_idx * win_step + win_len] += np.asarray(
                gy_w, dtype=np.float64
            )
        return gy

    return feat, _backprop


def _extract_fc_tril(y: np.ndarray, opt: Mapping[str, Any], fn: str, target_val: Any) -> Tuple[np.ndarray, bool]:
    fz = bool(opt.get("fisher_z", fn == "fc_fisher_z"))
    sh = float(opt.get("shrinkage", DEFAULT_FC_SHRINKAGE if fz else 0.0))
    eps = float(opt.get("eps", 1e-6))
    feat, _ = _cpp_fit.fc_corrcoef_tril_vjp(y, None, fz, sh, eps)
    tril_arr = np.asarray(feat, dtype=np.float64)
    as_matrix = bool(opt.get("matrix", fn == "fc" and np.asarray(target_val).ndim == 2))
    return tril_arr, as_matrix


@dataclass
class FeatureTarget(BaseTarget):
    """Differentiable summary-feature discrepancy target evaluated in C++."""

    feature: str
    target_value: np.ndarray
    monitor_idx: int = 0
    loss: str = "mse"
    weight: float = 1.0
    options: Dict[str, Any] = field(default_factory=dict)
    voi: Optional[Union[int, Sequence[int]]] = None
    mode: Optional[int] = None

    def __post_init__(self):
        if self.feature in _NON_DIFFERENTIABLE_VBI_HINTS:
            raise ValueError(_NON_DIFFERENTIABLE_VBI_HINTS[self.feature])
        self.options = normalize_feature_options(self.options, feature=self.feature)
        arr = np.asarray(self.target_value, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("FeatureTarget.target_value contains non-finite values")

    def _effective_options(self, times: Optional[np.ndarray]) -> Dict[str, Any]:
        opt = dict(self.options)
        if "fs" not in opt:
            if "dt" in opt:
                opt["fs"] = 1000.0 / max(float(opt["dt"]), 1e-12)
            elif times is not None:
                opt["fs"] = infer_fs_hz_from_times_ms(times, default_fs=1000.0)
        return opt

    def _slice_input(
        self,
        data: np.ndarray,
        times: Optional[np.ndarray] = None,
        opt: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        arr = np.ascontiguousarray(data, dtype=np.float64)
        if arr.shape[0] == 0:
            raise ValueError(
                f"FeatureTarget({self.feature!r}) received 0 post-burn samples; "
                "reduce burn_in or increase simulation_length."
            )
        o = opt if opt is not None else self.options
        orig_shape = arr.shape
        t_start = o.get("t_start", None)
        t_stop = o.get("t_stop", None)
        t_mask = None
        if t_start is not None or t_stop is not None:
            if times is None:
                fs_val = float(o.get("fs", 1000.0))
                if not math.isfinite(fs_val) or fs_val <= 0.0:
                    raise ValueError(
                        f"FeatureTarget({self.feature!r}) requires positive finite fs to slice window without times, got {fs_val!r}."
                    )
                t_arr = np.arange(arr.shape[0], dtype=np.float64) * (1000.0 / fs_val)
            else:
                t_arr = np.asarray(times, dtype=np.float64).ravel()
                if t_arr.shape[0] != arr.shape[0]:
                    raise ValueError(
                        f"FeatureTarget({self.feature!r}) times length ({t_arr.shape[0]}) "
                        f"does not match data length ({arr.shape[0]})."
                    )
            m_t = np.ones(t_arr.shape[0], dtype=bool)
            if t_start is not None:
                m_t &= t_arr >= float(t_start)
            if t_stop is not None:
                m_t &= t_arr < float(t_stop)
            if not np.any(m_t):
                raise ValueError(
                    f"FeatureTarget({self.feature!r}) window [{t_start}, {t_stop}) selected 0 samples."
                )
            t_mask = m_t
            arr = arr[m_t]

        sr = o.get("spatial_reduction", None)
        if isinstance(sr, str):
            sr = sr.strip().lower()
            if sr in ("", "none"):
                sr = None
        roi_raw = o.get("roi_indices", None)
        if sr == "roi_subset" and (roi_raw is None or len(roi_raw) == 0):
            raise ValueError("roi_indices must be non-empty when spatial_reduction='roi_subset'.")
        roi_idx = np.asarray([int(i) for i in roi_raw], dtype=np.intp) if roi_raw is not None else None

        if arr.ndim == 4:
            v_sel = self.voi if self.voi is not None else o.get("voi", None)
            if isinstance(v_sel, (list, tuple, np.ndarray)):
                v_list = [int(v) for v in v_sel]
                eff_voi = len(v_list)
                v_sl: Any = np.asarray(v_list, dtype=np.intp)
            elif v_sel is None:
                eff_voi = arr.shape[1]
                v_sl = slice(None)
            else:
                eff_voi = 1
                v_sl = np.asarray([int(v_sel)], dtype=np.intp)
            m_sel = self.mode if self.mode is not None else o.get("mode", None)
            if m_sel is None:
                eff_modes = arr.shape[3]
                m_sl: Any = slice(None)
            else:
                eff_modes = 1
                m_sl = np.asarray([int(m_sel)], dtype=np.intp)

            if self.feature in _SPATIAL_FEATURES and (eff_voi > 1 or eff_modes > 1):
                raise ValueError(
                    f"FeatureTarget({self.feature!r}) requires single VOI and single mode "
                    f"(got n_voi={arr.shape[1]}, n_modes={arr.shape[3]}); pass voi=0 / mode=0 to select one."
                )
            sub = np.ascontiguousarray(arr[:, v_sl, :, :][:, :, :, m_sl], dtype=np.float64)
            is_4d = True
        elif arr.ndim == 2 and (sr is not None or t_mask is not None):
            v_sl = slice(None)
            m_sl = slice(None)
            sub = arr[:, None, :, None]
            is_4d = False
        elif sr is None and t_mask is None:
            return arr, {}
        else:
            raise ValueError(f"Unsupported input shape {orig_shape} for spatial/time slicing.")

        sub_shape = sub.shape
        n_sp = sub_shape[2]
        sr_meta: Optional[Tuple[Any, ...]] = None
        if sr is None:
            reduced = sub
        elif sr == "roi_subset":
            reduced = sub[:, :, roi_idx, :]
            sr_meta = ("roi_subset", roi_idx)
        elif sr == "mean":
            reduced = np.mean(sub, axis=2, keepdims=True)
            sr_meta = ("mean", n_sp)
        elif sr == "mean_std":
            mu = np.mean(sub, axis=2, keepdims=True)
            diff = sub - mu
            std = np.sqrt(np.mean(diff * diff, axis=2, keepdims=True) + 1e-12)
            reduced = np.concatenate([mu, std], axis=2)
            sr_meta = ("mean_std", n_sp, diff, std)
        else:
            raise ValueError(f"Unsupported spatial_reduction {sr!r}.")

        y_2d = np.ascontiguousarray(reduced.reshape(sub_shape[0], -1), dtype=np.float64)
        meta = {
            "orig_shape": orig_shape,
            "is_4d": is_4d,
            "t_mask": t_mask,
            "v_sl": v_sl,
            "m_sl": m_sl,
            "sub_shape": sub_shape,
            "red_shape": reduced.shape,
            "sr_meta": sr_meta,
        }
        return y_2d, meta

    @staticmethod
    def _embed_cotan(
        gy: np.ndarray, slice_meta: Dict[str, Any], weight: float
    ) -> np.ndarray:
        g_w = weight * np.asarray(gy, dtype=np.float64)
        if not slice_meta:
            return np.ascontiguousarray(g_w, dtype=np.float32)

        g_red = g_w.reshape(slice_meta["red_shape"])
        sr_meta = slice_meta["sr_meta"]
        sub_shape = slice_meta["sub_shape"]
        if sr_meta is None:
            g_sub = g_red
        elif sr_meta[0] == "roi_subset":
            g_sub = np.zeros(sub_shape, dtype=np.float64)
            np.add.at(g_sub, (slice(None), slice(None), sr_meta[1], slice(None)), g_red)
        elif sr_meta[0] == "mean":
            n_sp = sr_meta[1]
            g_sub = np.broadcast_to(g_red / float(n_sp), sub_shape)
        else:  # mean_std
            _, n_sp, diff, std = sr_meta
            g_mu = g_red[:, :, :1, :]
            g_std = g_red[:, :, 1:2, :]
            g_sub = g_mu / float(n_sp) + g_std * diff / (float(n_sp) * std)

        orig_shape = slice_meta["orig_shape"]
        t_mask = slice_meta["t_mask"]
        out = np.zeros(orig_shape, dtype=np.float32)
        g_sub_f32 = np.asarray(g_sub, dtype=np.float32)
        if not slice_meta["is_4d"]:
            g2 = g_sub_f32[:, 0, :, 0]
            if t_mask is not None:
                out[t_mask, :] = g2
            else:
                out[:] = g2
            return out

        v_sl = slice_meta["v_sl"]
        m_sl = slice_meta["m_sl"]
        t_idx = np.nonzero(t_mask)[0] if t_mask is not None else np.arange(orig_shape[0])
        v_idx = np.asarray(v_sl, dtype=np.intp) if isinstance(v_sl, np.ndarray) else np.arange(orig_shape[1])
        m_idx = np.asarray(m_sl, dtype=np.intp) if isinstance(m_sl, np.ndarray) else np.arange(orig_shape[3])
        np.add.at(out, np.ix_(t_idx, v_idx, np.arange(orig_shape[2]), m_idx), g_sub_f32)
        return out

    def _extract_single_moment(self, y: np.ndarray, fn: str, opt: Dict[str, Any]) -> np.ndarray:
        eps = float(opt.get("eps", 1e-6))
        if fn in _MOMENT_ROW_IDX:
            feat, _ = _cpp_fit.temporal_moments_vjp(y, None, eps)
            row = _MOMENT_ROW_IDX[fn]
            out = np.ascontiguousarray(
                np.asarray(feat, dtype=np.float64).reshape(5, -1)[row],
                dtype=np.float64,
            )
            if fn == "kurtosis" and not bool(opt.get("fisher", True)):
                out = out + 3.0
            return out
        if fn == "var":
            diff = y - np.mean(y, axis=0, keepdims=True)
            return np.ascontiguousarray(np.mean(diff * diff, axis=0), dtype=np.float64)
        if fn == "rms":
            return np.ascontiguousarray(
                np.sqrt(np.mean(y * y, axis=0) + eps * eps), dtype=np.float64
            )
        raise ValueError(f"Unsupported single-moment feature {fn!r}")

    def extract(self, data: Any, times: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute summary feature array without gradient."""
        if isinstance(data, tuple) and len(data) == 2 and times is None:
            times, data = data
        fn = self.feature
        if fn in _NON_DIFFERENTIABLE_VBI_HINTS:
            raise ValueError(_NON_DIFFERENTIABLE_VBI_HINTS[fn])
        opt = self._effective_options(times)
        y, _ = self._slice_input(data, times=times, opt=opt)

        if fn in ("fc", "fc_tril", "fc_corrcoef_tril", "fc_fisher_z"):
            tril_arr, as_matrix = _extract_fc_tril(y, opt, fn, self.target_value)
            if as_matrix:
                C = y.shape[1]
                mat = np.eye(C, dtype=np.float64)
                idx_tril = np.tril_indices(C, -1)
                mat[idx_tril] = tril_arr
                mat = mat + mat.T - np.diag(np.diag(mat))
                return mat
            return tril_arr
        if fn == "fc_eigenspectrum":
            feat, _ = _cpp_fit.fc_eigenspectrum_vjp(y, None, float(opt.get("eps", 1e-6)))
            return np.asarray(feat, dtype=np.float64)
        if fn == "fc_sc_corr":
            feat, _ = _fc_sc_corr_and_backprop(y, opt)
            return feat
        if fn == "fc_summary":
            feat, _ = _fc_summary_and_backprop(y, opt)
            return feat
        if fn == "fcd_summary":
            feat, _ = _fcd_summary_and_backprop(y, opt)
            return feat
        if fn in ("fcd", "fcd_wasserstein"):
            win_len = int(opt["window_len"])
            win_step = int(opt.get("window_step", max(1, win_len // 2)))
            eps = float(opt.get("eps", 1e-6))
            T_len, C_len = y.shape[0], y.shape[1]
            if C_len < 3 or win_len < 2 or win_step < 1 or win_len > T_len:
                raise ValueError("fcd_wasserstein.extract: requires C >= 3 and 2 <= window_len <= T")
            W = (T_len - win_len) // win_step + 1
            if W < 2:
                raise ValueError("fcd_wasserstein.extract: requires >= 2 windows")
            M = C_len * (C_len - 1) // 2
            fcs = np.empty((M, W), dtype=np.float64)
            for w_idx in range(W):
                yw = y[w_idx * win_step : w_idx * win_step + win_len]
                fc_w, _ = _cpp_fit.fc_corrcoef_tril_vjp(yw, None, False, 0.0, eps)
                fcs[:, w_idx] = fc_w
            fcd_vals, _ = _cpp_fit.fc_corrcoef_tril_vjp(fcs, None, False, 0.0, eps)
            return np.sort(np.asarray(fcd_vals, dtype=np.float64))
        if fn == "temporal_moments":
            feat, _ = _cpp_fit.temporal_moments_vjp(y, None, float(opt.get("eps", 1e-6)))
            return np.asarray(feat, dtype=np.float64)
        if fn == "moments":
            order = int(opt.get("order", 4))
            if order < 0 or order > 4:
                raise ValueError(f"FeatureTarget('moments') order must be in [0, 4], got {order}")
            diff = y - np.mean(y, axis=0, keepdims=True)
            rows = [np.ones(y.shape[1], dtype=np.float64)]
            for k in range(1, order + 1):
                rows.append(np.mean(diff ** k, axis=0))
            return np.stack(rows, axis=0)
        if fn in _MOMENT_ROW_IDX or fn in ("var", "rms"):
            return self._extract_single_moment(y, fn, opt)
        if fn == "average_power":
            return np.ascontiguousarray(np.mean(y * y, axis=0), dtype=np.float64)
        if fn == "abs_energy":
            return np.ascontiguousarray(np.sum(y * y, axis=0), dtype=np.float64)
        if fn == "auc_trapz":
            if y.shape[0] < 2:
                return np.zeros(y.shape[1], dtype=np.float64)
            dx = 1.0 / max(float(opt.get("fs", 1000.0)), 1e-12)
            trapz_fn = getattr(np, "trapezoid", None) or np.trapz
            return np.ascontiguousarray(trapz_fn(y, dx=dx, axis=0), dtype=np.float64)
        if fn in ("centroid", "temporal_centroid"):
            idx = np.arange(y.shape[0], dtype=np.float64)[:, None]
            eps = float(opt.get("eps", 1e-12))
            abs_y = np.sqrt(y * y + eps * eps)
            den = np.sum(abs_y, axis=0)
            num = np.sum(idx * y, axis=0)
            return np.where(den > eps, num / np.maximum(den, eps), 0.0)
        if fn == "mad":
            eps = float(opt.get("eps", 1e-12))
            diff = y - np.mean(y, axis=0, keepdims=True)
            return np.ascontiguousarray(np.mean(np.sqrt(diff * diff + eps * eps), axis=0), dtype=np.float64)
        if fn == "surrogates":
            feat, _ = _cpp_fit.smooth_surrogates_vjp(
                y,
                None,
                float(opt.get("temp", 0.05)),
                float(opt.get("huber_delta", 1.0)),
                float(opt.get("eps", 1e-6)),
            )
            return np.asarray(feat, dtype=np.float64)
        if fn == "welch_psd":
            _, psd_sel, _ = _welch_psd_and_backprop(y, opt)
            if opt.get("log_psd", False):
                log_eps = float(opt.get("log_eps", 1e-12))
                return np.log(psd_sel + log_eps)
            return psd_sel
        if fn == "psd_raw":
            raw_opt = {k: v for k, v in opt.items() if k not in ("lo", "hi")}
            _, psd_sel, _ = _welch_psd_and_backprop(y, raw_opt)
            return psd_sel
        if fn == "spectral_centroid":
            freqs_sel, psd_sel, _ = _welch_psd_and_backprop(y, opt)
            eps = float(opt.get("eps", 1e-12))
            den = np.sum(psd_sel, axis=0) + eps
            return np.ascontiguousarray(
                np.sum(freqs_sel[:, None] * psd_sel, axis=0) / den, dtype=np.float64
            )
        if fn == "soft_peak_freq":
            temp = float(opt.get("temp", 1.0))
            if not (np.isfinite(temp) and temp > 0.0):
                raise ValueError(
                    f"FeatureTarget('soft_peak_freq') requires finite temp > 0, got {temp!r}."
                )
            if opt.get("lo") is not None or opt.get("hi") is not None or opt.get("freq_mask") is not None:
                freqs_sel, psd_sel, _ = _welch_psd_and_backprop(y, opt)
                max_p = np.max(psd_sel, axis=0, keepdims=True)
                w = np.exp((psd_sel - max_p) / temp)
                return np.ascontiguousarray(
                    np.sum(w * freqs_sel[:, None], axis=0) / np.sum(w, axis=0), dtype=np.float64
                )
            eff_np, eff_nov = resolve_welch_window(
                y.shape[0], opt.get("nperseg", 256), opt.get("noverlap", -1)
            )
            fs = float(opt.get("fs", 1000.0))
            feat, _ = _cpp_fit.soft_peak_freq_vjp(y, eff_np, eff_nov, fs, temp, None)
            return np.asarray(feat, dtype=np.float64)
        if fn in ("coherence", "spectral_coherence"):
            _, coh_sel, _ = _coherence_and_backprop(y, opt)
            return coh_sel
        if fn == "band_coherence":
            _, coh_sel, _ = _coherence_and_backprop(y, opt)
            return np.ascontiguousarray(np.mean(coh_sel, axis=0), dtype=np.float64)
        if fn in ("psd", "periodogram_psd"):
            _, p_out, _ = _fft_psd_and_backprop(
                y, opt, taper_default=("hann" if fn == "psd" else "rect")
            )
            if opt.get("log_psd", False):
                log_eps = float(opt.get("log_eps", 1e-12))
                return np.log(p_out + log_eps)
            return p_out
        if fn == "iqr":
            out = np.empty(y.shape[1], dtype=np.float64)
            for c_i in range(y.shape[1]):
                q75, _ = _linear_quantile_and_weights(y[:, c_i], 0.75)
                q25, _ = _linear_quantile_and_weights(y[:, c_i], 0.25)
                out[c_i] = q75 - q25
            return out
        if fn == "median_abs_dev":
            out = np.empty(y.shape[1], dtype=np.float64)
            for c_i in range(y.shape[1]):
                col = y[:, c_i]
                med, _ = _linear_quantile_and_weights(col, 0.5)
                mad, _ = _linear_quantile_and_weights(np.abs(col - med), 0.5)
                out[c_i] = mad
            return out
        if fn in ("kuramoto", "kuramoto_sync"):
            feat, _ = _cpp_fit.kuramoto_sync_vjp(
                y, None, None, float(opt.get("eps", 1e-6))
            )
            return np.asarray(feat, dtype=np.float64)
        raise ValueError(f"Unsupported extractable FeatureTarget {fn!r}")

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        fn = self.feature
        if fn in _NON_DIFFERENTIABLE_VBI_HINTS:
            raise ValueError(_NON_DIFFERENTIABLE_VBI_HINTS[fn])
        opt = self._effective_options(times)
        y, slice_meta = self._slice_input(data, times=times, opt=opt)
        tgt = np.ascontiguousarray(self.target_value, dtype=np.float64)
        if not np.all(np.isfinite(tgt)):
            raise ValueError("FeatureTarget.target_value contains non-finite values")
        l_delta = float(opt.get("delta", 1.0))
        l_eps = float(opt.get("loss_eps", opt.get("eps", 1e-6)))
        l_weights = opt.get("weights", None)

        def _finish(feat: np.ndarray, backprop_fn: Callable[[np.ndarray], np.ndarray]):
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            loss_w = float(self.weight) * float(l_val)
            if not compute_grad:
                return loss_w, None
            gy = float(self.weight) * np.asarray(backprop_fn(g_feat), dtype=np.float64)
            return loss_w, self._embed_cotan(gy, slice_meta, 1.0)

        if fn in ("fcd", "fcd_wasserstein"):
            win_len = int(opt["window_len"])
            win_step = int(opt.get("window_step", max(1, win_len // 2)))
            p_ord = int(opt.get("p_order", 2))
            eps = float(opt.get("eps", 1e-6))
            l_val, gy = _cpp_fit.fcd_wasserstein_loss_vjp(
                y, win_len, win_step, tgt.ravel(), p_ord, eps
            )
            loss_w = float(self.weight) * float(l_val)
            cot = self._embed_cotan(gy, slice_meta, float(self.weight)) if compute_grad else None
            return loss_w, cot

        if fn in ("fc", "fc_tril", "fc_corrcoef_tril", "fc_fisher_z"):
            fz = bool(opt.get("fisher_z", fn == "fc_fisher_z"))
            sh = float(opt.get("shrinkage", DEFAULT_FC_SHRINKAGE if fz else 0.0))
            eps = float(opt.get("eps", 1e-6))
            tril_arr, as_matrix = _extract_fc_tril(y, opt, fn, tgt)
            if as_matrix:
                C = y.shape[1]
                mat = np.eye(C, dtype=np.float64)
                idx_tril = np.tril_indices(C, -1)
                mat[idx_tril] = tril_arr
                mat = mat + mat.T - np.diag(np.diag(mat))
                return _finish(
                    mat,
                    lambda gm: _cpp_fit.fc_corrcoef_tril_vjp(
                        y, np.ascontiguousarray((gm + gm.T)[idx_tril], dtype=np.float64), fz, sh, eps
                    )[1],
                )
            return _finish(tril_arr, lambda gf: _cpp_fit.fc_corrcoef_tril_vjp(y, gf, fz, sh, eps)[1])

        if fn == "fc_eigenspectrum":
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.fc_eigenspectrum_vjp(y, None, eps)
            return _finish(np.asarray(feat), lambda gf: _cpp_fit.fc_eigenspectrum_vjp(y, gf, eps)[1])

        if fn == "fc_sc_corr":
            feat, bp = _fc_sc_corr_and_backprop(y, opt)
            return _finish(feat, bp)

        if fn == "fc_summary":
            feat, bp = _fc_summary_and_backprop(y, opt)
            return _finish(feat, bp)

        if fn == "fcd_summary":
            feat, bp = _fcd_summary_and_backprop(y, opt)
            return _finish(feat, bp)

        if fn == "temporal_moments":
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.temporal_moments_vjp(y, None, eps)
            return _finish(
                np.asarray(feat),
                lambda gf: _cpp_fit.temporal_moments_vjp(y, np.asarray(gf).ravel(), eps)[1],
            )

        if fn == "moments":
            order = int(opt.get("order", 4))
            if order < 0 or order > 4:
                raise ValueError(f"FeatureTarget('moments') order must be in [0, 4], got {order}")
            T_len = y.shape[0]
            diff = y - np.mean(y, axis=0, keepdims=True)
            rows = [np.ones(y.shape[1], dtype=np.float64)]
            for k in range(1, order + 1):
                rows.append(np.mean(diff ** k, axis=0))
            feat = np.stack(rows, axis=0)

            def _bp_moments(gf: np.ndarray) -> np.ndarray:
                gf2 = np.asarray(gf, dtype=np.float64).reshape(order + 1, y.shape[1])
                g_d = np.zeros_like(y, dtype=np.float64)
                inv_t = 1.0 / float(T_len)
                for k in range(2, order + 1):
                    g_d += gf2[k : k + 1, :] * (float(k) * inv_t) * (diff ** (k - 1))
                return g_d - np.mean(g_d, axis=0, keepdims=True)

            return _finish(feat, _bp_moments)

        if fn in _MOMENT_ROW_IDX:
            eps = float(opt.get("eps", 1e-6))
            feat_row = self._extract_single_moment(y, fn, opt)
            c_dim = y.shape[1]

            def _bp_row(gf: np.ndarray) -> np.ndarray:
                g_all = np.zeros((5, c_dim), dtype=np.float64)
                g_all[_MOMENT_ROW_IDX[fn], :] = np.asarray(gf, dtype=np.float64).ravel()
                return np.asarray(_cpp_fit.temporal_moments_vjp(y, g_all.ravel(), eps)[1])

            return _finish(feat_row, _bp_row)

        if fn == "var":
            diff = y - np.mean(y, axis=0, keepdims=True)
            feat = np.mean(diff * diff, axis=0)
            return _finish(feat, lambda gf: diff * ((2.0 / float(y.shape[0])) * np.asarray(gf).reshape(1, -1)))

        if fn == "rms":
            eps = float(opt.get("eps", 1e-6))
            feat = np.sqrt(np.mean(y * y, axis=0) + eps * eps)
            return _finish(feat, lambda gf: y * (np.asarray(gf).ravel() / (float(y.shape[0]) * feat)).reshape(1, -1))

        if fn == "average_power":
            feat = np.mean(y * y, axis=0)
            return _finish(feat, lambda gf: y * ((2.0 / float(y.shape[0])) * np.asarray(gf).reshape(1, -1)))

        if fn == "abs_energy":
            feat = np.sum(y * y, axis=0)
            return _finish(feat, lambda gf: 2.0 * y * np.asarray(gf).reshape(1, -1))

        if fn == "auc_trapz":
            T_len = y.shape[0]
            if T_len < 2:
                return _finish(np.zeros(y.shape[1], dtype=np.float64), lambda _gf: np.zeros_like(y))
            dx = 1.0 / max(float(opt.get("fs", 1000.0)), 1e-12)
            w_t = np.full((T_len, 1), dx, dtype=np.float64)
            w_t[0] *= 0.5
            w_t[-1] *= 0.5
            feat = np.sum(y * w_t, axis=0)
            return _finish(feat, lambda gf: w_t * np.asarray(gf, dtype=np.float64).reshape(1, -1))

        if fn in ("centroid", "temporal_centroid"):
            T_len = y.shape[0]
            idx = np.arange(T_len, dtype=np.float64)[:, None]
            eps = float(opt.get("eps", 1e-12))
            abs_y = np.sqrt(y * y + eps * eps)
            num = np.sum(idx * y, axis=0)
            den = np.sum(abs_y, axis=0)
            feat = np.where(den > eps, num / np.maximum(den, eps), 0.0)

            def _bp_tc(gf: np.ndarray) -> np.ndarray:
                g1 = np.asarray(gf, dtype=np.float64).reshape(1, -1)
                den2 = np.maximum(den[None, :] ** 2, 1e-30)
                raw_g = g1 * (idx * den[None, :] - num[None, :] * (y / abs_y)) / den2
                return np.where(den[None, :] > eps, raw_g, 0.0)

            return _finish(feat, _bp_tc)

        if fn == "mad":
            eps = float(opt.get("eps", 1e-12))
            diff = y - np.mean(y, axis=0, keepdims=True)
            abs_d = np.sqrt(diff * diff + eps * eps)
            feat = np.mean(abs_d, axis=0)

            def _bp_mad(gf: np.ndarray) -> np.ndarray:
                g_d = (np.asarray(gf, dtype=np.float64).reshape(1, -1) / float(y.shape[0])) * (diff / abs_d)
                return g_d - np.mean(g_d, axis=0, keepdims=True)

            return _finish(feat, _bp_mad)

        if fn == "surrogates":
            temp = float(opt.get("temp", 0.05))
            hd = float(opt.get("huber_delta", 1.0))
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.smooth_surrogates_vjp(y, None, temp, hd, eps)
            return _finish(
                np.asarray(feat),
                lambda gf: _cpp_fit.smooth_surrogates_vjp(y, np.asarray(gf).ravel(), temp, hd, eps)[1],
            )

        if fn == "welch_psd":
            _, psd_sel, bp = _welch_psd_and_backprop(y, opt)
            use_log = bool(opt.get("log_psd", False))
            log_eps = float(opt.get("log_eps", 1e-12))
            feat = np.log(psd_sel + log_eps) if use_log else psd_sel
            return _finish(feat, lambda gf: bp(gf / (psd_sel + log_eps) if use_log else gf))

        if fn == "psd_raw":
            raw_opt = {k: v for k, v in opt.items() if k not in ("lo", "hi")}
            _, psd_sel, bp = _welch_psd_and_backprop(y, raw_opt)
            return _finish(psd_sel, bp)

        if fn == "spectral_centroid":
            freqs_sel, psd_sel, bp = _welch_psd_and_backprop(y, opt)
            eps = float(opt.get("eps", 1e-12))
            den = np.sum(psd_sel, axis=0) + eps
            feat = np.ascontiguousarray(np.sum(freqs_sel[:, None] * psd_sel, axis=0) / den, dtype=np.float64)
            return _finish(feat, lambda gf: bp((freqs_sel[:, None] - feat[None, :]) * (np.asarray(gf).ravel() / den)[None, :]))

        if fn == "soft_peak_freq":
            temp = float(opt.get("temp", 1.0))
            if not (np.isfinite(temp) and temp > 0.0):
                raise ValueError(
                    f"FeatureTarget('soft_peak_freq') requires finite temp > 0, got {temp!r}."
                )
            if opt.get("lo") is not None or opt.get("hi") is not None or opt.get("freq_mask") is not None:
                freqs_sel, psd_sel, bp = _welch_psd_and_backprop(y, opt)
                max_p = np.max(psd_sel, axis=0, keepdims=True)
                w = np.exp((psd_sel - max_p) / temp)
                prob = w / np.sum(w, axis=0, keepdims=True)
                feat = np.ascontiguousarray(np.sum(prob * freqs_sel[:, None], axis=0), dtype=np.float64)
                return _finish(feat, lambda gf: bp((np.asarray(gf).ravel()[None, :] / temp) * prob * (freqs_sel[:, None] - feat[None, :])))
            eff_np, eff_nov = resolve_welch_window(y.shape[0], opt.get("nperseg", 256), opt.get("noverlap", -1))
            fs = float(opt.get("fs", 1000.0))
            feat, _ = _cpp_fit.soft_peak_freq_vjp(y, eff_np, eff_nov, fs, temp, None)
            return _finish(
                np.asarray(feat),
                lambda gf: _cpp_fit.soft_peak_freq_vjp(y, eff_np, eff_nov, fs, temp, np.asarray(gf).ravel())[1],
            )

        if fn in ("coherence", "spectral_coherence"):
            _, coh_sel, bp = _coherence_and_backprop(y, opt)
            return _finish(coh_sel, bp)

        if fn == "band_coherence":
            _, coh_sel, bp = _coherence_and_backprop(y, opt)
            n_f = coh_sel.shape[0]
            feat = np.ascontiguousarray(np.mean(coh_sel, axis=0), dtype=np.float64)
            return _finish(feat, lambda gf: bp(np.broadcast_to(np.asarray(gf).reshape(1, -1) / float(n_f), coh_sel.shape)))

        if fn in ("psd", "periodogram_psd"):
            _, p_out, backprop_p = _fft_psd_and_backprop(
                y, opt, taper_default=("hann" if fn == "psd" else "rect")
            )
            use_log = bool(opt.get("log_psd", False))
            log_eps = float(opt.get("log_eps", 1e-12))
            feat = np.log(p_out + log_eps) if use_log else p_out
            return _finish(feat, lambda gf: backprop_p(gf / (p_out + log_eps) if use_log else gf))

        if fn == "iqr":
            n_c = y.shape[1]
            feat = np.empty(n_c, dtype=np.float64)
            meta_q = []
            for c_i in range(n_c):
                q75, w75 = _linear_quantile_and_weights(y[:, c_i], 0.75)
                q25, w25 = _linear_quantile_and_weights(y[:, c_i], 0.25)
                feat[c_i] = q75 - q25
                meta_q.append((w75, w25))

            def _bp_iqr(gf: np.ndarray) -> np.ndarray:
                gy = np.zeros_like(y)
                g1 = np.asarray(gf, dtype=np.float64).ravel()
                for c_i, ((i75l, w75l, i75h, w75h), (i25l, w25l, i25h, w25h)) in enumerate(meta_q):
                    gc = float(g1[c_i])
                    gy[i75l, c_i] += gc * w75l
                    gy[i75h, c_i] += gc * w75h
                    gy[i25l, c_i] -= gc * w25l
                    gy[i25h, c_i] -= gc * w25h
                return gy

            return _finish(feat, _bp_iqr)

        if fn == "median_abs_dev":
            n_c = y.shape[1]
            feat = np.empty(n_c, dtype=np.float64)
            meta_m = []
            for c_i in range(n_c):
                col = y[:, c_i]
                med, wm = _linear_quantile_and_weights(col, 0.5)
                diff = col - med
                mad, wd = _linear_quantile_and_weights(np.abs(diff), 0.5)
                feat[c_i] = mad
                meta_m.append((diff, wm, wd))

            def _bp_mad_ord(gf: np.ndarray) -> np.ndarray:
                gy = np.zeros_like(y)
                g1 = np.asarray(gf, dtype=np.float64).ravel()
                for c_i, (diff, (iml, wml, imh, wmh), (idl, wdl, idh, wdh)) in enumerate(meta_m):
                    gc = float(g1[c_i])
                    sl_g = gc * wdl * float(np.sign(diff[idl]))
                    sh_g = gc * wdh * float(np.sign(diff[idh]))
                    gy[idl, c_i] += sl_g
                    gy[idh, c_i] += sh_g
                    g_med = -(sl_g + sh_g)
                    gy[iml, c_i] += g_med * wml
                    gy[imh, c_i] += g_med * wmh
                return gy

            return _finish(feat, _bp_mad_ord)

        if fn in ("kuramoto", "kuramoto_sync"):
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.kuramoto_sync_vjp(y, None, None, eps)
            return _finish(
                np.asarray(feat),
                lambda gf: _cpp_fit.kuramoto_sync_vjp(
                    y, float(np.asarray(gf).ravel()[0]), float(np.asarray(gf).ravel()[1]), eps
                )[1],
            )

        raise ValueError(f"Unsupported FeatureTarget feature {fn!r}")

    @classmethod
    def from_pipeline(
        cls,
        pipeline: Any,
        target: Any,
        *,
        times: Optional[np.ndarray] = None,
        trace_shape: Optional[Union[Tuple[int, ...], Mapping[Any, Tuple[int, ...]]]] = None,
        monitor_map: Optional[Mapping[Any, int]] = None,
        weights: Optional[Union[float, Mapping[str, float], Sequence[float]]] = None,
        loss: str = "mse",
        options: Optional[Mapping[str, Any]] = None,
    ) -> List["FeatureTarget"]:
        """Convert an inference ``FeaturePipeline`` + observation into differentiable ``FeatureTarget``s.

        ``target`` may be either raw simulation trace(s) (``ndarray``, ``(times, trace)``, or
        ``{monitor: trace}``) or a flat feature vector ``x_obs`` returned by
        ``pipeline.transform(...)`` (in which case ``trace_shape`` must be provided).
        """
        if pipeline.has_only_callables():
            raise ValueError(
                "FeatureTarget.from_pipeline cannot lower custom Python callable features."
            )
        extra_opts = dict(options or {})

        # Validate differentiability of every pipeline feature upfront
        for ent in pipeline._entries:
            for fn in ent["features"]:
                spec = get_feature_spec(fn)
                if spec is None or not spec.supports_fit_target or not spec.is_differentiable:
                    alt = (
                        f" Use {spec.differentiable_alternative!r} instead."
                        if spec is not None and spec.differentiable_alternative
                        else ""
                    )
                    raise ValueError(
                        f"Feature {fn!r} in FeaturePipeline is not differentiable in FeatureTarget.{alt}"
                    )

        def _resolve_mon_idx(mkey: Any) -> int:
            if mkey is None:
                return 0
            if isinstance(mkey, (int, np.integer)):
                return int(mkey)
            if monitor_map is not None and mkey in monitor_map:
                return int(monitor_map[mkey])
            if pipeline.monitor_names is not None and mkey in pipeline.monitor_names:
                return int(pipeline.monitor_names.index(mkey))
            if len(pipeline._entries) == 1:
                return 0
            raise ValueError(
                f"Cannot map monitor {mkey!r} to integer monitor_idx; pass monitor_map={{...}}."
            )

        def _lookup_fs_map(
            mapping: Mapping[Any, Any], keys: Sequence[Any], *, allow_sole: bool
        ) -> Optional[float]:
            if not mapping:
                return None
            for k in keys:
                if k in mapping:
                    return float(mapping[k])
                if isinstance(k, (int, np.integer)):
                    sk = str(int(k))
                    if sk in mapping:
                        return float(mapping[sk])
                elif isinstance(k, str):
                    try:
                        ik = int(k)
                    except ValueError:
                        ik = None
                    if ik is not None and ik in mapping:
                        return float(mapping[ik])
            if allow_sole and len(mapping) == 1:
                return float(next(iter(mapping.values())))
            return None

        def _entry_fs(
            ei: int, ent: Mapping[str, Any], mon_idx: int, t_arr: Optional[np.ndarray]
        ) -> float:
            mkey = ent["monitor"]
            keys: List[Any] = []
            if mkey is not None:
                keys.append(mkey)
            for ak in getattr(pipeline, "_entry_monitor_aliases", {}).get(ei, ()):
                if ak not in keys:
                    keys.append(ak)
            for k in (mon_idx, str(mon_idx)):
                if k not in keys:
                    keys.append(k)
            if mkey is None:
                for k in (None, 0, "0"):
                    if k not in keys:
                        keys.append(k)
            allow_sole = mkey is None and len(pipeline._entries) == 1
            if pipeline.fs is not None:
                if isinstance(pipeline.fs, Mapping):
                    val = _lookup_fs_map(pipeline.fs, keys, allow_sole=allow_sole)
                    if val is not None:
                        return val
                else:
                    return float(pipeline.fs)
            if pipeline.monitor_fs:
                val = _lookup_fs_map(pipeline.monitor_fs, keys, allow_sole=allow_sole)
                if val is not None:
                    return val
            if t_arr is not None:
                return float(infer_fs_hz_from_times_ms(t_arr))
            return 1000.0

        if pipeline.windows_ms is not None:
            win_specs: List[Tuple[Optional[float], Optional[float]]] = [
                (max(float(pipeline.burn_in_ms), float(w0)), float(w1))
                for w0, w1 in pipeline.windows_ms
            ]
        elif float(pipeline.burn_in_ms) > 0.0:
            win_specs = [(float(pipeline.burn_in_ms), None)]
        else:
            win_specs = [(None, None)]

        def _make_base_opts(fn: str, eff_fs: Optional[float], w0: Optional[float], w1: Optional[float]) -> Dict[str, Any]:
            opt_d: Dict[str, Any] = {}
            if eff_fs is not None:
                opt_d["fs"] = float(eff_fs)
            if fn != "psd_raw" and pipeline.has_band and pipeline.lo is not None and pipeline.hi is not None:
                opt_d["lo"] = float(pipeline.lo)
                opt_d["hi"] = float(pipeline.hi)
            if fn == "moments":
                opt_d["order"] = int(pipeline.order)
            if fn == "fc_fisher_z":
                opt_d["shrinkage"] = float(pipeline.fc_shrinkage)
            if fn in ("welch_psd", "psd_raw", "spectral_centroid", "soft_peak_freq", "spectral_coherence", "band_coherence"):
                opt_d["nperseg"] = int(pipeline.welch_nperseg)
                opt_d["noverlap"] = int(pipeline.welch_noverlap)
            if fn == "welch_psd":
                opt_d["log_psd"] = bool(pipeline.welch_log)
            if fn == "soft_peak_freq":
                opt_d["temp"] = float(pipeline.soft_peak_temp)
            if fn == "fc_sc_corr" and pipeline.sc_tril is not None:
                opt_d["sc_tril"] = pipeline.sc_tril
            if fn == "fcd_summary":
                opt_d["fcd_win_samples"] = int(pipeline.fcd_win_samples)
                opt_d["fcd_step_samples"] = int(pipeline.fcd_step_samples)
            if pipeline.spatial_reduction is not None:
                opt_d["spatial_reduction"] = pipeline.spatial_reduction
            if pipeline.roi_indices is not None:
                opt_d["roi_indices"] = list(pipeline.roi_indices)
            if w0 is not None:
                opt_d["t_start"] = float(w0)
            if w1 is not None:
                opt_d["t_stop"] = float(w1)
            opt_d.update(extra_opts)
            return opt_d

        is_seq_weights = (
            weights is not None
            and not isinstance(weights, (Mapping, int, float, np.floating, np.integer))
        )
        weights_seq = [float(w) for w in weights] if is_seq_weights else None

        def _weight_for(fn: str) -> float:
            if weights is None or weights_seq is not None:
                return 1.0
            if isinstance(weights, Mapping):
                return float(weights.get(fn, 1.0))
            return float(weights)

        def _apply_seq_weights(targets_list: List["FeatureTarget"]) -> List["FeatureTarget"]:
            if weights_seq is not None:
                if len(weights_seq) != len(targets_list):
                    raise ValueError(
                        f"weights sequence length ({len(weights_seq)}) must match "
                        f"number of emitted targets ({len(targets_list)})."
                    )
                for tgt_obj, w_val in zip(targets_list, weights_seq):
                    tgt_obj.weight = w_val
            return targets_list

        # Determine whether target is raw trace(s) vs flat feature vector x_obs
        is_trace_mode = (
            isinstance(target, (tuple, Mapping))
            or (isinstance(target, np.ndarray) and target.ndim >= 2 and not (target.ndim == 2 and target.shape[0] == 1 and trace_shape is not None))
        )
        if not is_trace_mode and trace_shape is None and times is not None:
            arr_t = np.asarray(target)
            if arr_t.ndim >= 2:
                is_trace_mode = True

        out_targets: List[FeatureTarget] = []
        if is_trace_mode:
            for ei, ent in enumerate(pipeline._entries):
                mon_idx = _resolve_mon_idx(ent["monitor"])
                vois = ent["voi_indices"]
                voi_arg: Optional[Union[int, List[int]]] = (
                    None if vois is None else (int(vois[0]) if len(vois) == 1 else [int(v) for v in vois])
                )
                if isinstance(target, Mapping):
                    raw_ent = None
                    for k in (ent["monitor"], mon_idx, str(mon_idx)):
                        if k in target:
                            raw_ent = target[k]
                            break
                    if raw_ent is None:
                        raise KeyError(f"Monitor {ent['monitor']!r} missing from target dict.")
                else:
                    raw_ent = target
                if isinstance(raw_ent, tuple) and len(raw_ent) == 2:
                    t_mon, arr_mon = raw_ent
                else:
                    t_mon, arr_mon = times, raw_ent
                arr_mon_nd = np.asarray(arr_mon)
                t_arr_m = np.asarray(t_mon, dtype=np.float64).ravel() if t_mon is not None else None
                eff_fs = _entry_fs(ei, ent, mon_idx, t_arr_m)
                if arr_mon_nd.ndim == 4:
                    v_list_tr = [int(v) for v in vois] if vois is not None else list(range(int(arr_mon_nd.shape[1])))
                    m_list_tr = list(range(int(arr_mon_nd.shape[3])))
                else:
                    v_list_tr = [0]
                    m_list_tr = [0]
                for fn in ent["features"]:
                    fan_vm = (
                        arr_mon_nd.ndim == 4
                        and fn in _SPATIAL_FEATURES
                        and (len(v_list_tr) > 1 or len(m_list_tr) > 1)
                    )
                    for w0, w1 in win_specs:
                        opt_d = _make_base_opts(fn, eff_fs, w0, w1)
                        if fan_vm:
                            for v_i in v_list_tr:
                                for m_i in m_list_tr:
                                    probe = cls(
                                        feature=fn,
                                        target_value=np.zeros(1, dtype=np.float64),
                                        monitor_idx=mon_idx,
                                        loss=loss,
                                        weight=_weight_for(fn),
                                        options=dict(opt_d),
                                        voi=int(v_i),
                                        mode=int(m_i),
                                    )
                                    val = probe.extract(arr_mon, times=t_arr_m)
                                    probe.target_value = np.ascontiguousarray(val, dtype=np.float64)
                                    out_targets.append(probe)
                        else:
                            probe = cls(
                                feature=fn,
                                target_value=np.zeros(1, dtype=np.float64),
                                monitor_idx=mon_idx,
                                loss=loss,
                                weight=_weight_for(fn),
                                options=opt_d,
                                voi=voi_arg,
                            )
                            val = probe.extract(arr_mon, times=t_arr_m)
                            probe.target_value = np.ascontiguousarray(val, dtype=np.float64)
                            out_targets.append(probe)
            return _apply_seq_weights(out_targets)

        # Flat x_obs mode
        x_flat = np.asarray(target, dtype=np.float64).ravel()
        if trace_shape is None:
            raise ValueError(
                "FeatureTarget.from_pipeline received a 1D/flat feature vector; pass trace_shape=(T, V, S, M)."
            )
        cursor = 0
        for ei, ent in enumerate(pipeline._entries):
            mon_idx = _resolve_mon_idx(ent["monitor"])
            vois = ent["voi_indices"]
            voi_arg = (
                None if vois is None else (int(vois[0]) if len(vois) == 1 else [int(v) for v in vois])
            )
            if isinstance(trace_shape, Mapping):
                sh = None
                for k in (ent["monitor"], mon_idx, str(mon_idx)):
                    if k in trace_shape:
                        sh = tuple(trace_shape[k])
                        break
                if sh is None:
                    raise KeyError(f"Monitor {ent['monitor']!r} missing from trace_shape mapping.")
            else:
                sh = tuple(trace_shape)
            if len(sh) == 4:
                T_tot, V_raw, S_raw, M_eff = sh
            elif len(sh) == 3:
                T_tot, V_raw, S_raw = sh
                M_eff = 1
            elif len(sh) == 2:
                T_tot, S_raw = sh
                V_raw, M_eff = 1, 1
            else:
                raise ValueError(f"Expected 2D..4D trace_shape, got {sh!r}.")
            v_indices = [int(v) for v in vois] if vois is not None else list(range(int(V_raw)))
            V_eff = len(v_indices)
            S_eff = _eff_space_count(pipeline.spatial_reduction, S_raw, pipeline.roi_indices)
            C_dim = V_eff * S_eff * M_eff
            n_pairs = (S_eff * (S_eff - 1) // 2) if S_eff >= 2 else 0

            if isinstance(times, Mapping):
                t_raw = next((times[k] for k in (ent["monitor"], mon_idx, str(mon_idx)) if k in times), None)
            else:
                t_raw = times
            t_arr_m = np.asarray(t_raw, dtype=np.float64).ravel() if t_raw is not None else None
            eff_fs = _entry_fs(ei, ent, mon_idx, t_arr_m)
            fs_for_grid = float(eff_fs)
            if win_specs != [(None, None)]:
                if t_arr_m is None:
                    t_arr_m = np.arange(T_tot, dtype=np.float64) * (1000.0 / fs_for_grid)
                elif t_arr_m.shape[0] != T_tot:
                    raise ValueError(
                        f"FeatureTarget.from_pipeline times length ({t_arr_m.shape[0]}) "
                        f"does not match trace_shape time axis ({T_tot})."
                    )

            win_lengths: List[int] = []
            for w0, w1 in win_specs:
                if w0 is None and w1 is None:
                    win_lengths.append(T_tot)
                else:
                    m_t = np.ones(T_tot, dtype=bool)
                    if w0 is not None:
                        m_t &= t_arr_m >= float(w0)
                    if w1 is not None:
                        m_t &= t_arr_m < float(w1)
                    win_lengths.append(int(np.sum(m_t)))

            n_win = len(win_specs)
            for fn in ent["features"]:
                # Determine per-window output shape matching FeaturePipeline.transform layout
                n_f_per_win: Optional[List[int]] = None
                if fn in ("welch_psd", "psd_raw", "spectral_coherence"):
                    n_f_per_win = []
                    for T_w in win_lengths:
                        if T_w <= 0:
                            n_f_per_win.append(0)
                            continue
                        eff_np, _ = resolve_welch_window(T_w, pipeline.welch_nperseg, pipeline.welch_noverlap)
                        freqs_w = np.arange(eff_np // 2 + 1, dtype=np.float64) * (fs_for_grid / float(eff_np))
                        if fn == "psd_raw":
                            n_f_per_win.append(int(freqs_w.shape[0]))
                        else:
                            bmask = select_freq_band_mask(
                                freqs_w,
                                pipeline.lo if pipeline.has_band else None,
                                pipeline.hi if pipeline.has_band else None,
                            )
                            n_f_per_win.append(
                                int(np.sum(bmask)) if bmask is not None else int(freqs_w.shape[0])
                            )
                    max_n_f = max(n_f_per_win) if n_f_per_win else 0
                    if fn == "psd_raw":
                        per_win_shape: Tuple[int, ...] = (C_dim, max_n_f)
                    elif fn == "welch_psd":
                        per_win_shape = (max_n_f, C_dim)
                    else:  # spectral_coherence
                        per_win_shape = (max_n_f, V_eff, n_pairs, M_eff)
                elif fn == "temporal_moments":
                    per_win_shape = (5, C_dim)
                elif fn == "moments":
                    per_win_shape = (int(pipeline.order) + 1, C_dim)
                elif fn in ("fc_tril", "fc_fisher_z", "band_coherence"):
                    per_win_shape = (V_eff, n_pairs, M_eff)
                elif fn == "fc_eigenspectrum":
                    per_win_shape = (V_eff, S_eff, M_eff)
                elif fn in ("fc_summary", "fcd_summary"):
                    per_win_shape = (5, V_eff, M_eff)
                elif fn == "kuramoto_sync":
                    per_win_shape = (2, V_eff, M_eff)
                elif fn == "fc_sc_corr":
                    per_win_shape = (V_eff, M_eff)
                else:
                    per_win_shape = (C_dim,)

                per_win_size = int(np.prod(per_win_shape))
                chunk = x_flat[cursor : cursor + n_win * per_win_size]
                if chunk.size != n_win * per_win_size:
                    raise ValueError(
                        f"Feature vector x_obs ended early at cursor={cursor} while reading {fn!r}."
                    )
                cursor += n_win * per_win_size
                is_spatial = fn in _SPATIAL_FEATURES
                fan_vm = is_spatial and (V_eff > 1 or M_eff > 1)
                for wi, (w0, w1) in enumerate(win_specs):
                    w_slice = chunk[wi * per_win_size : (wi + 1) * per_win_size].reshape(per_win_shape)
                    opt_d = _make_base_opts(fn, eff_fs, w0, w1)
                    if is_spatial:
                        vm_pairs = (
                            [(vp, v_indices[vp], mi) for vp in range(V_eff) for mi in range(M_eff)]
                            if fan_vm
                            else [(0, None, None)]
                        )
                        for vp, v_t, m_t in vm_pairs:
                            mi_idx = 0 if m_t is None else m_t
                            if fn == "spectral_coherence":
                                nf_w = n_f_per_win[wi] if n_f_per_win is not None else w_slice.shape[0]
                                tgt_val = w_slice[:nf_w, vp, :, mi_idx]
                            elif fn in ("fc_tril", "fc_fisher_z", "band_coherence", "fc_eigenspectrum"):
                                tgt_val = w_slice[vp, :, mi_idx]
                            elif fn in ("fc_summary", "fcd_summary", "kuramoto_sync"):
                                tgt_val = w_slice[:, vp, mi_idx]
                            elif fn == "fc_sc_corr":
                                tgt_val = np.array([w_slice[vp, mi_idx]], dtype=np.float64)
                            else:
                                tgt_val = w_slice
                            out_targets.append(
                                cls(
                                    feature=fn,
                                    target_value=np.ascontiguousarray(tgt_val, dtype=np.float64),
                                    monitor_idx=mon_idx,
                                    loss=loss,
                                    weight=_weight_for(fn),
                                    options=dict(opt_d),
                                    voi=(int(v_t) if fan_vm else voi_arg),
                                    mode=(int(m_t) if fan_vm else None),
                                )
                            )
                    else:
                        if fn == "psd_raw":
                            nf_w = n_f_per_win[wi] if n_f_per_win is not None else w_slice.shape[1]
                            tgt_val = w_slice[:, :nf_w].T  # pipeline packs (C, max_n_f); FeatureTarget uses (n_f, C)
                        elif fn == "welch_psd":
                            nf_w = n_f_per_win[wi] if n_f_per_win is not None else w_slice.shape[0]
                            tgt_val = w_slice[:nf_w, :]
                        else:
                            tgt_val = w_slice
                        out_targets.append(
                            cls(
                                feature=fn,
                                target_value=np.ascontiguousarray(tgt_val, dtype=np.float64),
                                monitor_idx=mon_idx,
                                loss=loss,
                                weight=_weight_for(fn),
                                options=opt_d,
                                voi=voi_arg,
                            )
                        )

        if cursor != x_flat.size:
            raise ValueError(
                f"Feature vector length mismatch: consumed {cursor} elements, expected {x_flat.size}."
            )
        return _apply_seq_weights(out_targets)


@dataclass
class CustomTarget(BaseTarget):
    """User-supplied differentiable loss ``fn(data_f64) -> (loss, grad_f64)``."""

    fn: Callable[[np.ndarray], Tuple[float, np.ndarray]]
    monitor_idx: int = 0
    weight: float = 1.0

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        y = np.ascontiguousarray(data, dtype=np.float64)
        if y.shape[0] == 0:
            raise ValueError(
                "CustomTarget received 0 post-burn samples; reduce burn_in or increase simulation_length."
            )
        l_val, g = self.fn(y)
        if not compute_grad:
            return float(self.weight) * float(l_val), None
        g_arr = np.asarray(g, dtype=np.float64)
        if g_arr.shape != y.shape:
            raise ValueError(
                f"CustomTarget gradient shape {g_arr.shape} != monitor data shape {y.shape}"
            )
        if not np.all(np.isfinite(g_arr)):
            raise ValueError("CustomTarget gradient contains non-finite values")
        cot = np.ascontiguousarray(float(self.weight) * g_arr, dtype=np.float32)
        return float(self.weight) * float(l_val), cot
