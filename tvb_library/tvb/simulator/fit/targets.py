# -*- coding: utf-8 -*-
"""Differentiable fitting targets backed by C++ VJP kernels in ``_cpp.fit``."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from tvb.simulator.backend.cpp import _cpp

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
    "fcd",
    "fcd_wasserstein",
    "coherence",
    "spectral_coherence",
    "kuramoto",
    "kuramoto_sync",
})

_MOMENT_ROW_IDX = {
    "mean": 0,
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
    "min": (
        "FeatureTarget('min') is pointwise non-smooth; "
        "use FeatureTarget('moments') or FeatureTarget('surrogates') instead."
    ),
    "calc_min": (
        "FeatureTarget('calc_min') is pointwise non-smooth; "
        "use FeatureTarget('moments') or FeatureTarget('surrogates') instead."
    ),
    "max": (
        "FeatureTarget('max') is pointwise non-smooth; "
        "use FeatureTarget('moments') or FeatureTarget('surrogates') instead."
    ),
    "calc_max": (
        "FeatureTarget('calc_max') is pointwise non-smooth; "
        "use FeatureTarget('moments') or FeatureTarget('surrogates') instead."
    ),
    "median": (
        "FeatureTarget('median') is an order statistic; "
        "use FeatureTarget('mean') or FeatureTarget('moments') instead."
    ),
    "calc_median": (
        "FeatureTarget('calc_median') is an order statistic; "
        "use FeatureTarget('mean') or FeatureTarget('moments') instead."
    ),
    "interq_range": (
        "FeatureTarget('interq_range') is a quantile difference; "
        "use FeatureTarget('std') or FeatureTarget('var') instead."
    ),
    "entropy": (
        "FeatureTarget('entropy') uses discontinuous histogram binning; "
        "use FeatureTarget('moments') or FeatureTarget('welch_psd') instead."
    ),
    "calc_entropy": (
        "FeatureTarget('calc_entropy') uses discontinuous histogram binning; "
        "use FeatureTarget('moments') or FeatureTarget('welch_psd') instead."
    ),
    "burstiness": (
        "FeatureTarget('burstiness') is event-threshold based; "
        "use FeatureTarget('moments') or FeatureTarget('surrogates') instead."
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


@dataclass
class FeatureTarget(BaseTarget):
    """Differentiable summary-feature discrepancy target evaluated in C++."""

    feature: str
    target_value: np.ndarray
    monitor_idx: int = 0
    loss: str = "mse"
    weight: float = 1.0
    options: Dict[str, Any] = field(default_factory=dict)
    voi: Optional[int] = None
    mode: Optional[int] = None

    def __post_init__(self):
        if self.feature in _NON_DIFFERENTIABLE_VBI_HINTS:
            raise ValueError(_NON_DIFFERENTIABLE_VBI_HINTS[self.feature])
        arr = np.asarray(self.target_value, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("FeatureTarget.target_value contains non-finite values")

    def _slice_input(self, data: np.ndarray) -> Tuple[np.ndarray, Tuple[Any, ...]]:
        arr = np.ascontiguousarray(data, dtype=np.float64)
        if arr.shape[0] == 0:
            raise ValueError(
                f"FeatureTarget({self.feature!r}) received 0 post-burn samples; "
                "reduce burn_in or increase simulation_length."
            )
        if arr.ndim != 4:
            return arr, ()
        v_sel = self.voi if self.voi is not None else self.options.get("voi", None)
        m_sel = self.mode if self.mode is not None else self.options.get("mode", None)
        n_voi, n_space, n_modes = arr.shape[1], arr.shape[2], arr.shape[3]
        v_sl = slice(None) if v_sel is None else int(v_sel)
        m_sl = slice(None) if m_sel is None else int(m_sel)
        eff_voi = n_voi if v_sel is None else 1
        eff_modes = n_modes if m_sel is None else 1
        if self.feature in _SPATIAL_FEATURES and (eff_voi > 1 or eff_modes > 1):
            raise ValueError(
                f"FeatureTarget({self.feature!r}) requires single VOI and single mode "
                f"(got n_voi={n_voi}, n_modes={n_modes}); pass voi=0 / mode=0 to select one."
            )
        y_view = arr[:, v_sl, :, m_sl]
        y_2d = np.ascontiguousarray(y_view.reshape(arr.shape[0], -1), dtype=np.float64)
        return y_2d, (arr.shape, v_sl, m_sl)

    @staticmethod
    def _embed_cotan(
        gy: np.ndarray, slice_meta: Tuple[Any, ...], weight: float
    ) -> np.ndarray:
        g_w = weight * np.asarray(gy, dtype=np.float64)
        if not slice_meta:
            return np.ascontiguousarray(g_w, dtype=np.float32)
        orig_shape, v_sl, m_sl = slice_meta
        out = np.zeros(orig_shape, dtype=np.float32)
        sub_shape = out[:, v_sl, :, m_sl].shape
        out[:, v_sl, :, m_sl] = g_w.reshape(sub_shape).astype(np.float32)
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

    def extract(self, data: np.ndarray) -> np.ndarray:
        """Compute summary feature array without gradient."""
        fn = self.feature
        if fn in _NON_DIFFERENTIABLE_VBI_HINTS:
            raise ValueError(_NON_DIFFERENTIABLE_VBI_HINTS[fn])
        y, _ = self._slice_input(data)
        opt = self.options
        if fn in ("fc", "fc_tril", "fc_corrcoef_tril", "fc_fisher_z"):
            fz = bool(opt.get("fisher_z", fn == "fc_fisher_z"))
            sh = float(opt.get("shrinkage", 0.05 if fz else 0.0))
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.fc_corrcoef_tril_vjp(y, None, fz, sh, eps)
            tril_arr = np.asarray(feat, dtype=np.float64)
            as_matrix = bool(opt.get("matrix", fn == "fc" and np.asarray(self.target_value).ndim == 2))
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
        if fn == "moments":
            feat, _ = _cpp_fit.temporal_moments_vjp(y, None, float(opt.get("eps", 1e-6)))
            return np.asarray(feat, dtype=np.float64)
        if fn in _MOMENT_ROW_IDX or fn in ("var", "rms"):
            return self._extract_single_moment(y, fn, opt)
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
            nperseg = int(opt["nperseg"])
            noverlap = int(opt.get("noverlap", nperseg // 2))
            fs = float(opt.get("fs", 1000.0))
            freqs, psd, _ = _cpp_fit.welch_psd_vjp(y, nperseg, noverlap, fs, None)
            mask = opt.get("freq_mask", None)
            psd_arr = np.asarray(psd, dtype=np.float64)
            if mask is not None:
                psd_arr = psd_arr[np.asarray(mask)]
            if opt.get("log_psd", False):
                log_eps = float(opt.get("log_eps", 1e-12))
                psd_arr = np.log(psd_arr + log_eps)
            return psd_arr
        if fn == "soft_peak_freq":
            nperseg = int(opt["nperseg"])
            noverlap = int(opt.get("noverlap", nperseg // 2))
            fs = float(opt.get("fs", 1000.0))
            temp = float(opt.get("temp", 1.0))
            feat, _ = _cpp_fit.soft_peak_freq_vjp(y, nperseg, noverlap, fs, temp, None)
            return np.asarray(feat, dtype=np.float64)
        if fn in ("coherence", "spectral_coherence"):
            nperseg = int(opt["nperseg"])
            noverlap = int(opt.get("noverlap", nperseg // 2))
            fs = float(opt.get("fs", 1000.0))
            _, coh, _ = _cpp_fit.spectral_coherence_vjp(
                y, nperseg, noverlap, fs, None, float(opt.get("eps", 1e-12))
            )
            return np.asarray(coh, dtype=np.float64)
        if fn in ("psd", "psd_raw"):
            _, p_out, _ = _fft_psd_and_backprop(
                y, opt, taper_default=("hann" if fn == "psd" else "rect")
            )
            if opt.get("log_psd", False):
                log_eps = float(opt.get("log_eps", 1e-12))
                return np.log(p_out + log_eps)
            return p_out
        if fn == "centroid":
            freqs_sel, p_out, _ = _fft_psd_and_backprop(y, opt, taper_default="rect")
            eps = float(opt.get("eps", 1e-12))
            den = np.sum(p_out, axis=0) + eps
            return np.ascontiguousarray(np.sum(freqs_sel[:, None] * p_out, axis=0) / den, dtype=np.float64)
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
        y, slice_meta = self._slice_input(data)
        opt = self.options
        tgt = np.ascontiguousarray(self.target_value, dtype=np.float64)
        if not np.all(np.isfinite(tgt)):
            raise ValueError("FeatureTarget.target_value contains non-finite values")
        l_delta = float(opt.get("delta", 1.0))
        l_eps = float(opt.get("loss_eps", opt.get("eps", 1e-6)))
        l_weights = opt.get("weights", None)

        if fn in ("fcd", "fcd_wasserstein"):
            win_len = int(opt["window_len"])
            win_step = int(opt.get("window_step", max(1, win_len // 2)))
            p_ord = int(opt.get("p_order", 2))
            eps = float(opt.get("eps", 1e-6))
            l_val, gy = _cpp_fit.fcd_wasserstein_loss_vjp(
                y, win_len, win_step, tgt.ravel(), p_ord, eps
            )
            loss_w = float(self.weight) * float(l_val)
            cot = (
                self._embed_cotan(gy, slice_meta, float(self.weight))
                if compute_grad
                else None
            )
            return loss_w, cot

        if fn in ("fc", "fc_tril", "fc_corrcoef_tril", "fc_fisher_z"):
            fz = bool(opt.get("fisher_z", fn == "fc_fisher_z"))
            sh = float(opt.get("shrinkage", 0.05 if fz else 0.0))
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.fc_corrcoef_tril_vjp(y, None, fz, sh, eps)
            tril_arr = np.asarray(feat, dtype=np.float64)
            as_matrix = bool(opt.get("matrix", fn == "fc" and tgt.ndim == 2))
            if as_matrix:
                C = y.shape[1]
                mat = np.eye(C, dtype=np.float64)
                idx_tril = np.tril_indices(C, -1)
                mat[idx_tril] = tril_arr
                mat = mat + mat.T - np.diag(np.diag(mat))
                l_val, g_mat = _combine_feature_loss(
                    mat, tgt, self.loss, l_delta, l_eps, l_weights
                )
                if not compute_grad:
                    return float(self.weight) * l_val, None
                g_m = np.asarray(g_mat, dtype=np.float64)
                g_tril = np.ascontiguousarray((g_m + g_m.T)[idx_tril], dtype=np.float64)
                _, gy = _cpp_fit.fc_corrcoef_tril_vjp(
                    y, float(self.weight) * g_tril, fz, sh, eps
                )
                return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)
            l_val, g_feat = _combine_feature_loss(
                tril_arr, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            _, gy = _cpp_fit.fc_corrcoef_tril_vjp(
                y, float(self.weight) * g_feat, fz, sh, eps
            )
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "fc_eigenspectrum":
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.fc_eigenspectrum_vjp(y, None, eps)
            l_val, g_feat = _combine_feature_loss(
                np.asarray(feat), tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            _, gy = _cpp_fit.fc_eigenspectrum_vjp(y, float(self.weight) * g_feat, eps)
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "moments":
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.temporal_moments_vjp(y, None, eps)
            l_val, g_feat = _combine_feature_loss(
                np.asarray(feat), tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            _, gy = _cpp_fit.temporal_moments_vjp(
                y, float(self.weight) * g_feat.ravel(), eps
            )
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn in _MOMENT_ROW_IDX:
            eps = float(opt.get("eps", 1e-6))
            feat_row = self._extract_single_moment(y, fn, opt)
            l_val, g_feat = _combine_feature_loss(
                feat_row, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            c_dim = y.shape[1]
            g_all = np.zeros((5, c_dim), dtype=np.float64)
            g_all[_MOMENT_ROW_IDX[fn], :] = float(self.weight) * np.asarray(g_feat, dtype=np.float64).ravel()
            _, gy = _cpp_fit.temporal_moments_vjp(y, g_all.ravel(), eps)
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "var":
            diff = y - np.mean(y, axis=0, keepdims=True)
            feat = np.mean(diff * diff, axis=0)
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            gw = (2.0 / float(y.shape[0])) * float(self.weight) * np.asarray(g_feat, dtype=np.float64).reshape(1, -1)
            gy = diff * gw
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "rms":
            eps = float(opt.get("eps", 1e-6))
            feat = np.sqrt(np.mean(y * y, axis=0) + eps * eps)
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            gw = (float(self.weight) * np.asarray(g_feat, dtype=np.float64).ravel() / (float(y.shape[0]) * feat)).reshape(1, -1)
            gy = y * gw
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "surrogates":
            temp = float(opt.get("temp", 0.05))
            hd = float(opt.get("huber_delta", 1.0))
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.smooth_surrogates_vjp(y, None, temp, hd, eps)
            l_val, g_feat = _combine_feature_loss(
                np.asarray(feat), tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            _, gy = _cpp_fit.smooth_surrogates_vjp(
                y, float(self.weight) * g_feat.ravel(), temp, hd, eps
            )
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "welch_psd":
            nperseg = int(opt["nperseg"])
            noverlap = int(opt.get("noverlap", nperseg // 2))
            fs = float(opt.get("fs", 1000.0))
            _, psd_raw, _ = _cpp_fit.welch_psd_vjp(y, nperseg, noverlap, fs, None)
            psd_raw = np.asarray(psd_raw, dtype=np.float64)
            mask = opt.get("freq_mask", None)
            mask_arr = None if mask is None else np.asarray(mask)
            use_log = bool(opt.get("log_psd", False))
            log_eps = float(opt.get("log_eps", 1e-12))
            psd_sel = psd_raw[mask_arr] if mask_arr is not None else psd_raw
            feat = np.log(psd_sel + log_eps) if use_log else psd_sel
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            g_sel = g_feat
            if use_log:
                g_sel = g_sel / (psd_sel + log_eps)
            if mask_arr is not None:
                g_full = np.zeros_like(psd_raw)
                g_full[mask_arr] = g_sel
            else:
                g_full = g_sel
            _, _, gy = _cpp_fit.welch_psd_vjp(
                y, nperseg, noverlap, fs, float(self.weight) * g_full.ravel()
            )
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "soft_peak_freq":
            nperseg = int(opt["nperseg"])
            noverlap = int(opt.get("noverlap", nperseg // 2))
            fs = float(opt.get("fs", 1000.0))
            temp = float(opt.get("temp", 1.0))
            feat, _ = _cpp_fit.soft_peak_freq_vjp(y, nperseg, noverlap, fs, temp, None)
            l_val, g_feat = _combine_feature_loss(
                np.asarray(feat), tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            _, gy = _cpp_fit.soft_peak_freq_vjp(
                y, nperseg, noverlap, fs, temp, float(self.weight) * g_feat.ravel()
            )
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn in ("coherence", "spectral_coherence"):
            nperseg = int(opt["nperseg"])
            noverlap = int(opt.get("noverlap", nperseg // 2))
            fs = float(opt.get("fs", 1000.0))
            eps = float(opt.get("eps", 1e-12))
            _, coh, _ = _cpp_fit.spectral_coherence_vjp(
                y, nperseg, noverlap, fs, None, eps
            )
            l_val, g_feat = _combine_feature_loss(
                np.asarray(coh), tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            _, _, gy = _cpp_fit.spectral_coherence_vjp(
                y, nperseg, noverlap, fs, float(self.weight) * g_feat.ravel(), eps
            )
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn in ("psd", "psd_raw"):
            _, p_out, backprop_p = _fft_psd_and_backprop(
                y, opt, taper_default=("hann" if fn == "psd" else "rect")
            )
            use_log = bool(opt.get("log_psd", False))
            log_eps = float(opt.get("log_eps", 1e-12))
            feat = np.log(p_out + log_eps) if use_log else p_out
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            g_p = g_feat / (p_out + log_eps) if use_log else g_feat
            gy = float(self.weight) * backprop_p(g_p)
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "centroid":
            freqs_sel, p_out, backprop_p = _fft_psd_and_backprop(y, opt, taper_default="rect")
            eps = float(opt.get("eps", 1e-12))
            den = np.sum(p_out, axis=0) + eps
            feat = np.ascontiguousarray(np.sum(freqs_sel[:, None] * p_out, axis=0) / den, dtype=np.float64)
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            gf = np.asarray(g_feat, dtype=np.float64).ravel()
            g_p = (freqs_sel[:, None] - feat[None, :]) * (gf / den)[None, :]
            gy = float(self.weight) * backprop_p(g_p)
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn == "iqr":
            n_c = y.shape[1]
            feat = np.empty(n_c, dtype=np.float64)
            meta_q = []
            for c_i in range(n_c):
                q75, w75 = _linear_quantile_and_weights(y[:, c_i], 0.75)
                q25, w25 = _linear_quantile_and_weights(y[:, c_i], 0.25)
                feat[c_i] = q75 - q25
                meta_q.append((w75, w25))
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            gy = np.zeros_like(y)
            gf = float(self.weight) * np.asarray(g_feat, dtype=np.float64).ravel()
            for c_i, ((i75l, w75l, i75h, w75h), (i25l, w25l, i25h, w25h)) in enumerate(meta_q):
                gc = float(gf[c_i])
                gy[i75l, c_i] += gc * w75l
                gy[i75h, c_i] += gc * w75h
                gy[i25l, c_i] -= gc * w25l
                gy[i25h, c_i] -= gc * w25h
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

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
            l_val, g_feat = _combine_feature_loss(
                feat, tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            gy = np.zeros_like(y)
            gf = float(self.weight) * np.asarray(g_feat, dtype=np.float64).ravel()
            for c_i, (diff, (iml, wml, imh, wmh), (idl, wdl, idh, wdh)) in enumerate(meta_m):
                gc = float(gf[c_i])
                sl_g = gc * wdl * float(np.sign(diff[idl]))
                sh_g = gc * wdh * float(np.sign(diff[idh]))
                gy[idl, c_i] += sl_g
                gy[idh, c_i] += sh_g
                g_med = -(sl_g + sh_g)
                gy[iml, c_i] += g_med * wml
                gy[imh, c_i] += g_med * wmh
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        if fn in ("kuramoto", "kuramoto_sync"):
            eps = float(opt.get("eps", 1e-6))
            feat, _ = _cpp_fit.kuramoto_sync_vjp(y, None, None, eps)
            l_val, g_feat = _combine_feature_loss(
                np.asarray(feat), tgt, self.loss, l_delta, l_eps, l_weights
            )
            if not compute_grad:
                return float(self.weight) * l_val, None
            gf = np.asarray(g_feat, dtype=np.float64).ravel()
            _, gy = _cpp_fit.kuramoto_sync_vjp(
                y, float(self.weight) * float(gf[0]), float(self.weight) * float(gf[1]), eps
            )
            return float(self.weight) * l_val, self._embed_cotan(gy, slice_meta, 1.0)

        raise ValueError(f"Unsupported FeatureTarget feature {fn!r}")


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
