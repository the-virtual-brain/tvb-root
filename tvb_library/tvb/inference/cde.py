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
Conditional density estimators (MDN, MAF, NSF, AttnMAF) for TVB
Simulation-Based Inference.

Supports both the native C++17 SIMD/nanobind backend (``_cpp.cde``) and a
complete dependency-free pure-NumPy backend (``backend="numpy"``).
"""

from __future__ import annotations

import abc
import io
import json
import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import numpy as np

from tvb.basic.repr_html import (
    PlotGallery,
    ReprHTMLMixin,
    VisualBlock,
    format_value,
    svg_loss_curve,
)

__all__ = [
    "ConditionalDensityEstimator",
    "MDNEstimator",
    "MAFEstimator",
    "NSFEstimator",
    "AttnMAFEstimator",
    "estimator_from_bytes",
]

_CPP_CDE_MAGIC = b"TVBC"
_NP_CDE_MAGIC = b"TVBC_NP1"
_LN_EPS = 1e-5
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_MIN_BIN_WIDTH = 1e-3
_MIN_BIN_HEIGHT = 1e-3
_MIN_DERIVATIVE = 1e-3
_RQS_SOFTPLUS_SHIFT = math.log(math.expm1(1.0 - _MIN_DERIVATIVE))


def _get_cpp_cde():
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

        return getattr(_cpp, "cde", None)
    except Exception:
        return None


def _resolve_backend(backend: str) -> str:
    b = str(backend or "auto").strip().lower()
    if b not in ("auto", "cpp", "numpy"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'cpp', or 'numpy'.")
    if b == "numpy":
        return "numpy"
    cpp_cde = _get_cpp_cde()
    if b == "cpp":
        if cpp_cde is None:
            raise RuntimeError("Requested backend='cpp', but tvb.simulator.backend.cpp._cpp.cde is unavailable.")
        return "cpp"
    return "cpp" if cpp_cde is not None else "numpy"


def _resolve_hidden_dims(
    hidden_dims: Optional[Sequence[int]],
    hidden_units: Optional[int],
    n_hidden_layers: Optional[int],
) -> Tuple[int, ...]:
    if hidden_dims is not None:
        dims = tuple(int(h) for h in hidden_dims)
        if not dims or any(h <= 0 for h in dims):
            raise ValueError(f"hidden_dims must contain positive ints, got {hidden_dims!r}.")
        return dims
    units = 32 if hidden_units is None else int(hidden_units)
    layers = 2 if n_hidden_layers is None else int(n_hidden_layers)
    if units <= 0 or layers <= 0:
        raise ValueError("hidden_units and n_hidden_layers must be positive.")
    return tuple([units] * layers)


def _normalize_permute(permute: Optional[Any]) -> str:
    if permute is None:
        return "alternating"
    s = str(permute).split(".")[-1].strip().lower()
    if s not in ("alternating", "random", "none"):
        raise ValueError(f"Unsupported permute mode {permute!r}; expected 'alternating', 'random', or 'none'.")
    return s


def _normalize_attn_type(attn_type: Optional[Any]) -> str:
    if attn_type is None:
        return "softmax"
    s = str(attn_type).split(".")[-1].strip().lower()
    if s not in ("softmax", "linear"):
        raise ValueError(f"Unsupported attn_type {attn_type!r}; expected 'softmax' or 'linear'.")
    return s


def _parse_train_kwargs(config: Any = None, **kwargs: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "n_epochs": 200,
        "batch_size": 256,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "clip_norm": 5.0,
        "validation_fraction": 0.1,
        "eval_every": 1,
        "patience": 10,
        "seed": 0,
        "n_threads": 0,
        "verbose": False,
        "use_tqdm": False,
    }
    if config is not None:
        if isinstance(config, dict):
            for k, v in config.items():
                if k in cfg and v is not None:
                    cfg[k] = v
        else:
            for k in list(cfg.keys()):
                if hasattr(config, k):
                    cfg[k] = getattr(config, k)

    # Compatibility aliases (tvbl/cde.py -> Step 4)
    alias_map = {
        "n_iter": "n_epochs",
        "lr": "learning_rate",
        "val_frac": "validation_fraction",
        "grad_clip": "clip_norm",
    }
    for src, dst in alias_map.items():
        if src in kwargs and dst not in kwargs:
            kwargs[dst] = kwargs.pop(src)
        else:
            kwargs.pop(src, None)

    if "early_stopping" in kwargs:
        es = kwargs.pop("early_stopping")
        if "patience" not in kwargs:
            if isinstance(es, bool):
                kwargs["patience"] = cfg["patience"] if es else 0
            else:
                kwargs["patience"] = int(es)

    for k in list(cfg.keys()):
        if k in kwargs and kwargs[k] is not None:
            cfg[k] = kwargs[k]

    n_epochs = int(cfg["n_epochs"])
    if n_epochs <= 0:
        raise ValueError(f"CDE::fit: n_epochs must be > 0, got {cfg['n_epochs']!r}.")
    lr = float(cfg["learning_rate"])
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(
            f"CDE::fit: learning_rate must be finite > 0, got {cfg['learning_rate']!r}."
        )
    val_frac = float(cfg["validation_fraction"])
    if not math.isfinite(val_frac) or val_frac < 0.0 or val_frac >= 1.0:
        raise ValueError(
            f"CDE::fit: validation_fraction must be in [0, 1), got {cfg['validation_fraction']!r}."
        )
    eval_every = int(cfg["eval_every"])
    if eval_every <= 0:
        raise ValueError(f"CDE::fit: eval_every must be >= 1, got {cfg['eval_every']!r}.")
    weight_decay = float(cfg["weight_decay"])
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(
            f"CDE::fit: weight_decay must be >= 0, got {cfg['weight_decay']!r}."
        )
    return cfg


def _to_cpp_train_config(cpp_cde: Any, cfg: Dict[str, Any]) -> Any:
    return cpp_cde.TrainConfig(
        n_epochs=int(cfg["n_epochs"]),
        batch_size=int(cfg["batch_size"]),
        learning_rate=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
        clip_norm=float(cfg["clip_norm"]),
        validation_fraction=float(cfg["validation_fraction"]),
        eval_every=int(cfg["eval_every"]),
        patience=int(cfg["patience"]),
        seed=int(cfg["seed"]),
        n_threads=int(cfg["n_threads"]),
        verbose=bool(cfg["verbose"]),
    )


def _logsumexp(a: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    finite_m = np.where(np.isfinite(m), m, 0.0)
    out = finite_m + np.log(np.sum(np.exp(a - finite_m), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def _softmax(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    finite_m = np.where(m == -np.inf, 0.0, m)
    e = np.exp(a - finite_m)
    den = np.sum(e, axis=axis, keepdims=True)
    safe_den = np.where(den > 0.0, den, 1.0)
    return np.where(den > 0.0, e / safe_den, 1.0 / float(a.shape[axis]))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(
        x >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0))),
        np.exp(np.clip(x, -500.0, 500.0)) / (1.0 + np.exp(np.clip(x, -500.0, 500.0))),
    )


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _elu_plus1(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pos = x > 0.0
    exp_x = np.exp(np.minimum(x, 0.0))
    out = np.where(pos, x + 1.0, exp_x)
    deriv = np.where(pos, 1.0, exp_x)
    return out, deriv


def _ln_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = _LN_EPS
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = xc * inv_std
    y = x_hat * gamma + beta
    return y, (x_hat, inv_std, gamma)


def _ln_backward(
    bar_y: np.ndarray, cache: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std, gamma = cache
    reduce_axes = tuple(range(bar_y.ndim - 1))
    bar_gamma = np.sum(bar_y * x_hat, axis=reduce_axes)
    bar_beta = np.sum(bar_y, axis=reduce_axes)
    d = float(bar_y.shape[-1])
    bar_xhat = bar_y * gamma
    mean_bxh = np.mean(bar_xhat, axis=-1, keepdims=True)
    mean_bxh_xh = np.mean(bar_xhat * x_hat, axis=-1, keepdims=True)
    bar_x = inv_std * (bar_xhat - mean_bxh - x_hat * mean_bxh_xh)
    # exact d_model divisor already matches mean above
    _ = d
    return bar_x, bar_gamma, bar_beta


def _make_perm(dim: int, block_idx: int, permute: str, rng: np.random.Generator) -> np.ndarray:
    if permute == "none":
        return np.arange(dim, dtype=np.int64)
    if permute == "alternating":
        if block_idx % 2 == 0:
            return np.arange(dim, dtype=np.int64)
        return np.arange(dim - 1, -1, -1, dtype=np.int64)
    return rng.permutation(dim).astype(np.int64)


# ---------------------------------------------------------------------------
# Pure-NumPy neural network building blocks
# ---------------------------------------------------------------------------


class _TanhMLP:
    """Dense MLP with tanh hidden activations and linear output."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        rng: np.random.Generator,
        out_scale: float = 0.5,
    ) -> None:
        dims = [int(in_dim)] + [int(h) for h in hidden_dims] + [int(out_dim)]
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        for idx in range(len(dims) - 1):
            d_in, d_out = dims[idx], dims[idx + 1]
            is_last = idx == len(dims) - 2
            scale = math.sqrt(2.0 / (d_in + d_out))
            if is_last:
                scale *= out_scale
            self.weights.append(
                rng.normal(0.0, scale, size=(d_in, d_out)).astype(np.float64)
            )
            self.biases.append(np.zeros(d_out, dtype=np.float64))

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        out: List[Tuple[np.ndarray, bool]] = []
        for w, b in zip(self.weights, self.biases):
            out.append((w, True))
            out.append((b, False))
        return out

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        caches: List[Tuple[np.ndarray, np.ndarray]] = []
        h = x
        n_layers = len(self.weights)
        for idx in range(n_layers):
            z = h @ self.weights[idx] + self.biases[idx]
            if idx < n_layers - 1:
                h_next = np.tanh(z)
            else:
                h_next = z
            caches.append((h, h_next))
            h = h_next
        return h, caches

    def backward(
        self, bar_out: np.ndarray, caches: List[Tuple[np.ndarray, np.ndarray]]
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        bar = bar_out
        n_layers = len(self.weights)
        grads_rev: List[np.ndarray] = []
        for idx in range(n_layers - 1, -1, -1):
            h_in, h_out = caches[idx]
            if idx < n_layers - 1:
                bar = bar * (1.0 - h_out * h_out)
            gw = h_in.T @ bar
            gb = np.sum(bar, axis=0)
            bar = bar @ self.weights[idx].T
            grads_rev.append(gb)
            grads_rev.append(gw)
        grads_rev.reverse()
        return bar, grads_rev


class _ContextNet:
    """Optional 2-layer tanh context encoder matching C++ ContextNet."""

    def __init__(
        self, feature_dim: int, context_units: int, rng: np.random.Generator
    ) -> None:
        self.feature_dim = int(feature_dim)
        self.context_units = int(context_units)
        if self.context_units > 0:
            self.mlp: Optional[_TanhMLP] = _TanhMLP(
                self.feature_dim, (self.context_units,), self.context_units, rng, out_scale=1.0
            )
            self.out_dim = self.context_units
        else:
            self.mlp = None
            self.out_dim = self.feature_dim

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        return [] if self.mlp is None else self.mlp.parameters()

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Any]:
        if self.mlp is None:
            return x, None
        return self.mlp.forward(x)

    def backward(self, bar_ctx: np.ndarray, cache: Any) -> Tuple[np.ndarray, List[np.ndarray]]:
        if self.mlp is None:
            return bar_ctx, []
        return self.mlp.backward(bar_ctx, cache)


class _MadeNet:
    """Masked Autoencoder for Distribution Estimation with degree-0 context."""

    def __init__(
        self,
        param_dim: int,
        ctx_dim: int,
        hidden_dims: Sequence[int],
        out_mult: int,
        perm: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        self.param_dim = int(param_dim)
        self.ctx_dim = int(ctx_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.out_mult = int(out_mult)
        self.perm = np.asarray(perm, dtype=np.int64).copy()

        in_degrees = np.concatenate(
            [
                np.arange(1, self.param_dim + 1, dtype=np.int64),
                np.zeros(self.ctx_dim, dtype=np.int64),
            ]
        )
        out_degrees = np.repeat(np.arange(1, self.param_dim + 1, dtype=np.int64), self.out_mult)

        layer_degrees: List[np.ndarray] = [in_degrees]
        for h in self.hidden_dims:
            # Cover degrees 0..D-1 so p_0 can still nonlinearly depend on degree-0 context.
            deg_h = np.arange(h, dtype=np.int64) % max(1, self.param_dim)
            layer_degrees.append(deg_h)
        layer_degrees.append(out_degrees)

        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        n_layers = len(layer_degrees) - 1
        for idx in range(n_layers):
            d_prev = layer_degrees[idx]
            d_next = layer_degrees[idx + 1]
            is_last = idx == n_layers - 1
            if is_last:
                mask = (d_prev[:, None] < d_next[None, :]).astype(np.float64)
            else:
                mask = (d_prev[:, None] <= d_next[None, :]).astype(np.float64)
            fan_in = max(1, int(d_prev.size))
            fan_out = max(1, int(d_next.size))
            scale = math.sqrt(2.0 / (fan_in + fan_out)) * (0.25 if is_last else 1.0)
            w = rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64) * mask
            b = np.zeros(fan_out, dtype=np.float64)
            self.weights.append(w)
            self.biases.append(b)
            self.masks.append(mask)

        # Direct linear skip from context to output ensures full conditioning even when H < D.
        self.w_ctx_out = rng.normal(
            0.0,
            0.25 * math.sqrt(2.0 / (max(1, self.ctx_dim) + self.param_dim * self.out_mult)),
            size=(self.ctx_dim, self.param_dim * self.out_mult),
        ).astype(np.float64)

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        out: List[Tuple[np.ndarray, bool]] = []
        for w, b in zip(self.weights, self.biases):
            out.append((w, True))
            out.append((b, False))
        out.append((self.w_ctx_out, True))
        return out

    def forward(
        self, p: np.ndarray, ctx: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]]:
        x_in = np.concatenate([p, ctx], axis=1)
        h = x_in
        caches: List[Tuple[np.ndarray, np.ndarray]] = []
        n_layers = len(self.weights)
        for idx in range(n_layers):
            w_eff = self.weights[idx] * self.masks[idx]
            z = h @ w_eff + self.biases[idx]
            if idx < n_layers - 1:
                h_next = np.tanh(z)
            else:
                h_next = z + ctx @ self.w_ctx_out
            caches.append((h, h_next))
            h = h_next
        return h, (ctx, caches)

    def backward(
        self,
        bar_out: np.ndarray,
        cache: Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]],
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        ctx, caches = cache
        bar = bar_out
        gw_ctx_out = ctx.T @ bar
        bar_ctx_direct = bar @ self.w_ctx_out.T

        n_layers = len(self.weights)
        grads_rev: List[np.ndarray] = []
        for idx in range(n_layers - 1, -1, -1):
            h_in, h_out = caches[idx]
            if idx < n_layers - 1:
                bar = bar * (1.0 - h_out * h_out)
            gw = (h_in.T @ bar) * self.masks[idx]
            gb = np.sum(bar, axis=0)
            w_eff = self.weights[idx] * self.masks[idx]
            bar = bar @ w_eff.T
            grads_rev.append(gb)
            grads_rev.append(gw)
        grads_rev.reverse()
        grads_rev.append(gw_ctx_out)

        d = self.param_dim
        bar_p = bar[:, :d]
        bar_ctx = bar[:, d:] + bar_ctx_direct
        return bar_p, bar_ctx, grads_rev


# ---------------------------------------------------------------------------
# Pure-NumPy CDE core implementations
# ---------------------------------------------------------------------------


def _run_adam_fit(
    model: Any,
    theta: np.ndarray,
    x: np.ndarray,
    cfg: Dict[str, Any],
    loss_and_grads_fn: Any,
    eval_nll_fn: Any,
    attn_bias: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n_total = theta.shape[0]
    rng = np.random.default_rng(int(cfg["seed"]))

    val_frac = float(cfg["validation_fraction"])
    if not math.isfinite(val_frac) or val_frac < 0.0 or val_frac >= 1.0:
        raise ValueError(
            f"CDE::fit: validation_fraction must be in [0, 1), got {val_frac!r}."
        )
    if val_frac > 0.0 and n_total >= 4:
        n_val = max(1, min(n_total - 1, int(round(n_total * val_frac))))
    else:
        n_val = 0

    perm_all = rng.permutation(n_total)
    if n_val > 0:
        val_idx = perm_all[:n_val]
        train_idx = perm_all[n_val:]
    else:
        val_idx = np.empty(0, dtype=np.int64)
        train_idx = perm_all

    n_train = train_idx.size
    batch_size = max(1, min(int(cfg["batch_size"]), n_train))
    n_epochs = int(cfg["n_epochs"])
    if n_epochs <= 0:
        raise ValueError(f"CDE::fit: n_epochs must be > 0, got {n_epochs!r}.")
    lr = float(cfg["learning_rate"])
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"CDE::fit: learning_rate must be finite > 0, got {lr!r}.")
    weight_decay = float(cfg["weight_decay"])
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"CDE::fit: weight_decay must be >= 0, got {weight_decay!r}.")
    clip_norm = float(cfg["clip_norm"])
    eval_every = int(cfg["eval_every"])
    if eval_every <= 0:
        raise ValueError(f"CDE::fit: eval_every must be >= 1, got {eval_every!r}.")
    patience = int(cfg["patience"])

    params_info = model.parameters()
    m_buf = [np.zeros_like(p) for p, _ in params_info]
    v_buf = [np.zeros_like(p) for p, _ in params_info]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    best_val = math.inf
    best_weights: Optional[List[np.ndarray]] = None
    no_improve = 0
    loss_hist: List[float] = []
    val_hist: List[float] = []

    pbar = None
    if cfg.get("use_tqdm"):
        try:
            from tqdm import tqdm

            pbar = tqdm(range(n_epochs), desc="Training", leave=False)
            epoch_iter = pbar
        except ImportError:
            epoch_iter = range(n_epochs)
    else:
        epoch_iter = range(n_epochs)

    for epoch in epoch_iter:
        rng.shuffle(train_idx)
        epoch_loss = 0.0
        n_seen = 0

        for start in range(0, n_train, batch_size):
            b_idx = train_idx[start : start + batch_size]
            xb = x[b_idx]
            tb = theta[b_idx]
            loss_val, grads = loss_and_grads_fn(tb, xb, attn_bias)
            if not math.isfinite(loss_val) or any(not np.all(np.isfinite(g)) for g in grads):
                continue

            if clip_norm > 0.0:
                sq_sum = sum(float(np.sum(g * g)) for g in grads)
                gnorm = math.sqrt(sq_sum)
                if gnorm > clip_norm:
                    scale = clip_norm / gnorm
                    grads = [g * scale for g in grads]

            step += 1
            b1_corr = 1.0 - (beta1 ** step)
            b2_corr = 1.0 - (beta2 ** step)
            for idx, (p, is_weight) in enumerate(params_info):
                g = grads[idx]
                m_buf[idx] = beta1 * m_buf[idx] + (1.0 - beta1) * g
                v_buf[idx] = beta2 * v_buf[idx] + (1.0 - beta2) * (g * g)
                m_hat = m_buf[idx] / b1_corr
                v_hat = v_buf[idx] / b2_corr
                if weight_decay > 0.0 and is_weight:
                    p *= (1.0 - lr * weight_decay)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

            epoch_loss += loss_val * b_idx.size
            n_seen += b_idx.size

        train_nll = epoch_loss / max(1, n_seen)
        loss_hist.append(float(train_nll))

        if n_val > 0 and ((epoch + 1) % eval_every == 0 or epoch == n_epochs - 1):
            val_nll = float(eval_nll_fn(theta[val_idx], x[val_idx], attn_bias))
            val_hist.append(val_nll)
            if val_nll < best_val:
                best_val = val_nll
                best_weights = [p.copy() for p, _ in params_info]
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    break

    if best_weights is not None:
        for (p, _), bw in zip(params_info, best_weights):
            p[...] = bw

    if pbar is not None:
        pbar.close()

    return np.asarray(loss_hist, dtype=np.float64), np.asarray(val_hist, dtype=np.float64)


class _NumpyMDN:
    kind = "MDN"

    def __init__(
        self,
        param_dim: int,
        feature_dim: int,
        n_components: int = 5,
        hidden_dims: Sequence[int] = (32, 32),
        diag_floor: float = 1e-4,
        log_diag_limit: float = 20.0,
        seed: int = 0,
    ) -> None:
        self.param_dim = int(param_dim)
        self.feature_dim = int(feature_dim)
        self.n_components = int(n_components)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.diag_floor = float(diag_floor)
        self.log_diag_limit = float(log_diag_limit)
        self.n_off = self.param_dim * (self.param_dim - 1) // 2
        if self.n_off > 0:
            self._triu_r, self._triu_c = np.triu_indices(self.param_dim, k=1)
        else:
            self._triu_r = np.empty(0, dtype=np.intp)
            self._triu_c = np.empty(0, dtype=np.intp)
        rng = np.random.default_rng(int(seed))
        out_dim = self.n_components * (1 + 2 * self.param_dim + self.n_off)
        self.mlp = _TanhMLP(self.feature_dim, self.hidden_dims, out_dim, rng, out_scale=0.5)
        self.is_trained = False
        self.loss_history = np.empty(0, dtype=np.float64)
        self.val_loss_history = np.empty(0, dtype=np.float64)

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        return self.mlp.parameters()

    def _split_outputs(
        self, raw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = raw.shape[0]
        k = self.n_components
        d = self.param_dim
        off0 = k + 2 * k * d
        logits = raw[:, :k]
        means = raw[:, k : k + k * d].reshape(n, k, d)
        ld_raw = raw[:, k + k * d : off0].reshape(n, k, d)
        off = raw[:, off0:].reshape(n, k, self.n_off) if self.n_off > 0 else np.empty((n, k, 0), dtype=np.float64)
        lim = self.log_diag_limit
        ld_mask = ((ld_raw > -lim) & (ld_raw < lim)).astype(np.float64)
        lc = np.clip(ld_raw, -lim, lim)
        exp_ld = np.exp(lc)
        diag = exp_ld + self.diag_floor
        l_prec = np.zeros((n, k, d, d), dtype=np.float64)
        idx_d = np.arange(d)
        l_prec[:, :, idx_d, idx_d] = diag
        if self.n_off > 0:
            l_prec[:, :, self._triu_r, self._triu_c] = off
        log_w = logits - _logsumexp(logits, axis=1, keepdims=True)
        return log_w, means, diag, exp_ld, ld_mask, l_prec

    def _eval_batch(
        self, theta: np.ndarray, x: np.ndarray, compute_grad_theta: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[Any, ...]]:
        raw, mlp_cache = self.mlp.forward(x)
        log_w, means, diag, exp_ld, ld_mask, l_prec = self._split_outputs(raw)
        delta = theta[:, None, :] - means
        z = np.einsum("nkij,nkj->nki", l_prec, delta)
        log_det = np.sum(np.log(diag), axis=2)
        comp_lp = log_det - 0.5 * (
            self.param_dim * math.log(2.0 * math.pi) + np.sum(z * z, axis=2)
        )
        joint = log_w + comp_lp
        total_lp = _logsumexp(joint, axis=1)
        resp = np.exp(joint - total_lp[:, None])
        grad_theta = None
        if compute_grad_theta:
            bz_pos = -resp[:, :, None] * z
            bd_pos = np.einsum("nkij,nki->nkj", l_prec, bz_pos)
            grad_theta = np.sum(bd_pos, axis=1)
        return total_lp, grad_theta, (mlp_cache, log_w, diag, exp_ld, ld_mask, l_prec, delta, z, resp)

    def _loss_and_grads(
        self, theta: np.ndarray, x: np.ndarray, attn_bias: Optional[np.ndarray] = None
    ) -> Tuple[float, List[np.ndarray]]:
        _ = attn_bias
        total_lp, _, cache = self._eval_batch(theta, x, compute_grad_theta=False)
        mlp_cache, log_w, diag, exp_ld, ld_mask, l_prec, delta, z, resp = cache
        n = theta.shape[0]
        g = -1.0 / float(n)
        loss = -float(np.mean(total_lp))

        ba = g * resp
        bz = -ba[:, :, None] * z
        bd = np.einsum("nkij,nki->nkj", l_prec, bz)
        bar_logits = g * (resp - np.exp(log_w))
        bar_means = -bd
        bar_diag = ba[:, :, None] / diag + bz * delta
        bar_ld = bar_diag * exp_ld * ld_mask

        parts = [bar_logits, bar_means.reshape(n, -1), bar_ld.reshape(n, -1)]
        if self.n_off > 0:
            bar_off = bz[:, :, self._triu_r] * delta[:, :, self._triu_c]
            parts.append(bar_off.reshape(n, -1))
        bar_raw = np.concatenate(parts, axis=1)
        _, grads = self.mlp.backward(bar_raw, mlp_cache)
        return loss, grads

    def fit(self, theta: np.ndarray, x: np.ndarray, cfg: Dict[str, Any], attn_bias: Any = None) -> "_NumpyMDN":
        _ = attn_bias
        self.loss_history, self.val_loss_history = _run_adam_fit(
            self,
            theta,
            x,
            cfg,
            self._loss_and_grads,
            lambda tb, xb, ab: float(-np.mean(self.log_prob(tb, xb))),
        )
        self.is_trained = True
        return self

    def log_prob(self, theta: np.ndarray, x: np.ndarray, attn_bias: Any = None) -> np.ndarray:
        _ = attn_bias
        lp, _, _ = self._eval_batch(theta, x, compute_grad_theta=False)
        return lp

    def grad_log_prob_theta(
        self, theta: np.ndarray, x: np.ndarray, attn_bias: Any = None
    ) -> np.ndarray:
        _ = attn_bias
        _, gth, _ = self._eval_batch(theta, x, compute_grad_theta=True)
        return gth

    def sample_batch(
        self, x: np.ndarray, n_samples: int, seed: int, attn_bias: Any = None
    ) -> np.ndarray:
        _ = attn_bias
        rng = np.random.default_rng(int(seed))
        m = x.shape[0]
        d = self.param_dim
        raw, _ = self.mlp.forward(x)
        log_w, means, _, _, _, l_prec = self._split_outputs(raw)
        probs = np.exp(log_w)
        out = np.empty((m, n_samples, d), dtype=np.float64)
        for i in range(m):
            p = probs[i]
            p = p / np.sum(p)
            comp = rng.choice(self.n_components, size=n_samples, p=p)
            eps = rng.normal(size=(n_samples, d))
            l_sel = l_prec[i, comp]
            delta = np.empty((n_samples, d), dtype=np.float64)
            for j in range(d - 1, -1, -1):
                rhs = eps[:, j]
                if j + 1 < d:
                    rhs = rhs - np.sum(l_sel[:, j, j + 1 :] * delta[:, j + 1 :], axis=1)
                delta[:, j] = rhs / l_sel[:, j, j]
            out[i] = means[i, comp] + delta
        return out

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "param_dim": self.param_dim,
            "feature_dim": self.feature_dim,
            "n_components": self.n_components,
            "hidden_dims": list(self.hidden_dims),
            "diag_floor": self.diag_floor,
            "log_diag_limit": self.log_diag_limit,
            "is_trained": bool(self.is_trained),
            "loss_history": self.loss_history.tolist(),
            "val_loss_history": self.val_loss_history.tolist(),
        }

    @classmethod
    def from_arrays(cls, meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> "_NumpyMDN":
        obj = cls(
            param_dim=int(meta["param_dim"]),
            feature_dim=int(meta["feature_dim"]),
            n_components=int(meta["n_components"]),
            hidden_dims=tuple(meta["hidden_dims"]),
            diag_floor=float(meta["diag_floor"]),
            log_diag_limit=float(meta["log_diag_limit"]),
        )
        for idx, (p, _) in enumerate(obj.parameters()):
            p[...] = arrays[f"p_{idx}"]
        obj.is_trained = bool(meta["is_trained"])
        obj.loss_history = np.asarray(meta["loss_history"], dtype=np.float64)
        obj.val_loss_history = np.asarray(meta["val_loss_history"], dtype=np.float64)
        return obj


class _NumpyMAF:
    kind = "MAF"

    def __init__(
        self,
        param_dim: int,
        feature_dim: int,
        n_blocks: int = 5,
        hidden_dims: Sequence[int] = (32, 32),
        context_units: int = 16,
        alpha_limit: float = 7.0,
        permute: str = "alternating",
        seed: int = 0,
    ) -> None:
        self.param_dim = int(param_dim)
        self.feature_dim = int(feature_dim)
        self.n_blocks = int(n_blocks)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.context_units = int(context_units)
        self.alpha_limit = float(alpha_limit)
        self.permute = _normalize_permute(permute)

        rng = np.random.default_rng(int(seed))
        self.ctx_net = _ContextNet(self.feature_dim, self.context_units, rng)
        self.mades: List[_MadeNet] = []
        for b in range(self.n_blocks):
            perm = _make_perm(self.param_dim, b, self.permute, rng)
            self.mades.append(
                _MadeNet(
                    self.param_dim,
                    self.ctx_net.out_dim,
                    self.hidden_dims,
                    out_mult=2,
                    perm=perm,
                    rng=rng,
                )
            )
        self.is_trained = False
        self.loss_history = np.empty(0, dtype=np.float64)
        self.val_loss_history = np.empty(0, dtype=np.float64)

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        out = list(self.ctx_net.parameters())
        for made in self.mades:
            out.extend(made.parameters())
        return out

    def forward_from_ctx(
        self, theta: np.ndarray, ctx: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray, Any]]]:
        n = theta.shape[0]
        u = theta
        total_log_det = np.zeros(n, dtype=np.float64)
        block_caches: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []
        d = self.param_dim
        lim = self.alpha_limit
        for made in self.mades:
            p = u[:, made.perm]
            out, made_cache = made.forward(p, ctx)
            out_pair = out.reshape(n, d, 2)
            mu = out_pair[:, :, 0]
            raw_alpha = out_pair[:, :, 1]
            if lim > 0.0:
                tanh_a = np.tanh(raw_alpha / lim)
                alpha = lim * tanh_a
            else:
                tanh_a = None
                alpha = raw_alpha
            z = (p - mu) * np.exp(-alpha)
            total_log_det -= np.sum(alpha, axis=1)
            block_caches.append((z, alpha, tanh_a, made_cache))
            u = z
        base_lp = -0.5 * (d * math.log(2.0 * math.pi) + np.sum(u * u, axis=1))
        total_lp = base_lp + total_log_det
        return u, total_lp, block_caches

    def backward_from_ctx(
        self,
        z_final: np.ndarray,
        block_caches: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Any]],
        g_scale: np.ndarray,
        need_param_grads: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        bar_z = g_scale[:, None] * (-z_final)
        bar_ctx = np.zeros((z_final.shape[0], self.ctx_net.out_dim), dtype=np.float64)
        made_grads_per_block: List[List[np.ndarray]] = [[] for _ in range(self.n_blocks)]
        lim = self.alpha_limit

        for b in range(self.n_blocks - 1, -1, -1):
            made = self.mades[b]
            z, alpha, tanh_a, made_cache = block_caches[b]
            exp_neg_alpha = np.exp(-alpha)
            bar_p_flow = bar_z * exp_neg_alpha
            bar_mu = -bar_z * exp_neg_alpha
            bar_alpha = -bar_z * z - g_scale[:, None]
            if lim > 0.0:
                bar_raw_alpha = bar_alpha * (1.0 - tanh_a * tanh_a)
            else:
                bar_raw_alpha = bar_alpha
            bar_out = np.stack([bar_mu, bar_raw_alpha], axis=-1).reshape(z_final.shape[0], -1)
            bar_p_net, bar_ctx_b, made_grads = made.backward(bar_out, made_cache)
            bar_ctx += bar_ctx_b
            if need_param_grads:
                made_grads_per_block[b] = made_grads
            bar_p_total = bar_p_flow + bar_p_net
            bar_u = np.empty_like(bar_p_total)
            bar_u[:, made.perm] = bar_p_total
            bar_z = bar_u

        flat_made_grads: List[np.ndarray] = []
        if need_param_grads:
            for mg in made_grads_per_block:
                flat_made_grads.extend(mg)
        return bar_z, bar_ctx, flat_made_grads

    def _loss_and_grads(
        self, theta: np.ndarray, x: np.ndarray, attn_bias: Optional[np.ndarray] = None
    ) -> Tuple[float, List[np.ndarray]]:
        _ = attn_bias
        ctx, ctx_cache = self.ctx_net.forward(x)
        z_final, total_lp, caches = self.forward_from_ctx(theta, ctx)
        n = theta.shape[0]
        g_scale = np.full(n, -1.0 / float(n), dtype=np.float64)
        _, bar_ctx, made_grads = self.backward_from_ctx(
            z_final, caches, g_scale, need_param_grads=True
        )
        _, ctx_grads = self.ctx_net.backward(bar_ctx, ctx_cache)
        loss = -float(np.mean(total_lp))
        return loss, ctx_grads + made_grads

    def fit(self, theta: np.ndarray, x: np.ndarray, cfg: Dict[str, Any], attn_bias: Any = None) -> "_NumpyMAF":
        _ = attn_bias
        self.loss_history, self.val_loss_history = _run_adam_fit(
            self,
            theta,
            x,
            cfg,
            self._loss_and_grads,
            lambda tb, xb, ab: float(-np.mean(self.log_prob(tb, xb))),
        )
        self.is_trained = True
        return self

    def log_prob(self, theta: np.ndarray, x: np.ndarray, attn_bias: Any = None) -> np.ndarray:
        _ = attn_bias
        ctx, _ = self.ctx_net.forward(x)
        _, total_lp, _ = self.forward_from_ctx(theta, ctx)
        return total_lp

    def grad_log_prob_theta(
        self, theta: np.ndarray, x: np.ndarray, attn_bias: Any = None
    ) -> np.ndarray:
        _ = attn_bias
        ctx, _ = self.ctx_net.forward(x)
        z_final, _, caches = self.forward_from_ctx(theta, ctx)
        g_scale = np.ones(theta.shape[0], dtype=np.float64)
        bar_theta, _, _ = self.backward_from_ctx(
            z_final, caches, g_scale, need_param_grads=False
        )
        return bar_theta

    def sample_from_ctx(self, ctx: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        m = ctx.shape[0]
        d = self.param_dim
        ctx_rep = np.repeat(ctx, n_samples, axis=0)
        u = rng.normal(size=(m * n_samples, d))
        lim = self.alpha_limit
        for b in range(self.n_blocks - 1, -1, -1):
            made = self.mades[b]
            p = np.zeros_like(u)
            for dim_idx in range(d):
                out, _ = made.forward(p, ctx_rep)
                out_pair = out.reshape(m * n_samples, d, 2)
                mu_i = out_pair[:, dim_idx, 0]
                raw_a_i = out_pair[:, dim_idx, 1]
                alpha_i = lim * np.tanh(raw_a_i / lim) if lim > 0.0 else raw_a_i
                p[:, dim_idx] = mu_i + np.exp(alpha_i) * u[:, dim_idx]
            u_prev = np.empty_like(p)
            u_prev[:, made.perm] = p
            u = u_prev
        return u.reshape(m, n_samples, d)

    def sample_batch(
        self, x: np.ndarray, n_samples: int, seed: int, attn_bias: Any = None
    ) -> np.ndarray:
        _ = attn_bias
        ctx, _ = self.ctx_net.forward(x)
        return self.sample_from_ctx(ctx, n_samples, seed)

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "param_dim": self.param_dim,
            "feature_dim": self.feature_dim,
            "n_blocks": self.n_blocks,
            "hidden_dims": list(self.hidden_dims),
            "context_units": self.context_units,
            "alpha_limit": self.alpha_limit,
            "permute": self.permute,
            "perms": [m.perm.tolist() for m in self.mades],
            "is_trained": bool(self.is_trained),
            "loss_history": self.loss_history.tolist(),
            "val_loss_history": self.val_loss_history.tolist(),
        }

    @classmethod
    def from_arrays(cls, meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> "_NumpyMAF":
        obj = cls(
            param_dim=int(meta["param_dim"]),
            feature_dim=int(meta["feature_dim"]),
            n_blocks=int(meta["n_blocks"]),
            hidden_dims=tuple(meta["hidden_dims"]),
            context_units=int(meta["context_units"]),
            alpha_limit=float(meta["alpha_limit"]),
            permute=str(meta["permute"]),
        )
        for made, perm in zip(obj.mades, meta["perms"]):
            made.perm = np.asarray(perm, dtype=np.int64)
        for idx, (p, _) in enumerate(obj.parameters()):
            p[...] = arrays[f"p_{idx}"]
        obj.is_trained = bool(meta["is_trained"])
        obj.loss_history = np.asarray(meta["loss_history"], dtype=np.float64)
        obj.val_loss_history = np.asarray(meta["val_loss_history"], dtype=np.float64)
        return obj


class _NumpyNSF:
    """Autoregressive Rational-Quadratic Spline flow matching C++ NsfEstimator."""

    kind = "NSF"

    def __init__(
        self,
        param_dim: int,
        feature_dim: int,
        n_blocks: int = 4,
        hidden_dims: Sequence[int] = (32, 32),
        context_units: int = 16,
        n_bins: int = 8,
        tail_bound: float = 4.0,
        permute: str = "alternating",
        seed: int = 0,
    ) -> None:
        self.param_dim = int(param_dim)
        self.feature_dim = int(feature_dim)
        self.n_blocks = int(n_blocks)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.context_units = int(context_units)
        self.n_bins = int(n_bins)
        self.tail_bound = float(tail_bound)
        self.permute = _normalize_permute(permute)
        if self.n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
        if self.tail_bound <= 0.0:
            raise ValueError(f"tail_bound must be positive, got {tail_bound}.")

        rng = np.random.default_rng(int(seed))
        self.ctx_net = _ContextNet(self.feature_dim, self.context_units, rng)
        out_mult = 3 * self.n_bins - 1
        self.mades: List[_MadeNet] = []
        for b in range(self.n_blocks):
            perm = _make_perm(self.param_dim, b, self.permute, rng)
            self.mades.append(
                _MadeNet(
                    self.param_dim,
                    self.ctx_net.out_dim,
                    self.hidden_dims,
                    out_mult=out_mult,
                    perm=perm,
                    rng=rng,
                )
            )
        self.is_trained = False
        self.loss_history = np.empty(0, dtype=np.float64)
        self.val_loss_history = np.empty(0, dtype=np.float64)

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        out = list(self.ctx_net.parameters())
        for made in self.mades:
            out.extend(made.parameters())
        return out

    def _decode_spline_params(
        self, out: np.ndarray, param_dim: Optional[int] = None
    ) -> Tuple[np.ndarray, ...]:
        n = out.shape[0]
        d = self.param_dim if param_dim is None else int(param_dim)
        k = self.n_bins
        b = self.tail_bound
        raw = out.reshape(n, d, 3 * k - 1)
        raw_w = raw[:, :, :k]
        raw_h = raw[:, :, k : 2 * k]
        raw_d = raw[:, :, 2 * k :]

        sm_w = _softmax(raw_w, axis=-1)
        sm_h = _softmax(raw_h, axis=-1)
        scale_w = 1.0 - k * _MIN_BIN_WIDTH
        scale_h = 1.0 - k * _MIN_BIN_HEIGHT
        widths = 2.0 * b * (_MIN_BIN_WIDTH + scale_w * sm_w)
        heights = 2.0 * b * (_MIN_BIN_HEIGHT + scale_h * sm_h)

        d_int_pre = raw_d + _RQS_SOFTPLUS_SHIFT
        d_int = _MIN_DERIVATIVE + _softplus(d_int_pre)
        ones = np.ones((n, d, 1), dtype=np.float64)
        knots_d = np.concatenate([ones, d_int, ones], axis=-1)

        zeros = np.zeros((n, d, 1), dtype=np.float64)
        cum_w = np.concatenate([zeros, np.cumsum(widths, axis=-1)], axis=-1) - b
        cum_h = np.concatenate([zeros, np.cumsum(heights, axis=-1)], axis=-1) - b
        cum_w[..., 0] = -b
        cum_w[..., -1] = b
        cum_h[..., 0] = -b
        cum_h[..., -1] = b
        return widths, heights, knots_d, cum_w, cum_h, sm_w, sm_h, d_int_pre

    def _rqs_forward_pass(
        self, p: np.ndarray, out: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[Any, ...]]:
        widths, heights, knots_d, cum_w, cum_h, sm_w, sm_h, d_int_pre = (
            self._decode_spline_params(out)
        )
        b = self.tail_bound
        k_bins = self.n_bins
        inside = (p > -b) & (p < b)

        # Clamp indices cleanly for outside elements; outside positions are masked afterwards.
        bin_idx = np.sum(cum_w[..., 1:-1] <= p[..., None], axis=-1)
        bin_idx = np.clip(bin_idx, 0, k_bins - 1)
        idx_e = bin_idx[..., None]
        idx_e1 = idx_e + 1

        x_k = np.take_along_axis(cum_w, idx_e, axis=-1)[..., 0]
        y_k = np.take_along_axis(cum_h, idx_e, axis=-1)[..., 0]
        w_k = np.take_along_axis(widths, idx_e, axis=-1)[..., 0]
        h_k = np.take_along_axis(heights, idx_e, axis=-1)[..., 0]
        d_k = np.take_along_axis(knots_d, idx_e, axis=-1)[..., 0]
        d_k1 = np.take_along_axis(knots_d, idx_e1, axis=-1)[..., 0]

        s_k = h_k / w_k
        xi = np.where(inside, (p - x_k) / w_k, 0.5)
        om_xi = 1.0 - xi
        xi2 = xi * xi
        xi_om = xi * om_xi
        m = d_k1 + d_k - 2.0 * s_k

        a_num = s_k * xi2 + d_k * xi_om
        den = s_k + m * xi_om
        z_in = y_k + h_k * a_num / den

        b_der = d_k1 * xi2 + 2.0 * s_k * xi_om + d_k * (om_xi * om_xi)
        deriv = (s_k * s_k * b_der) / (den * den)
        log_deriv_in = np.log(np.maximum(deriv, 1e-30))

        z = np.where(inside, z_in, p)
        log_deriv = np.where(inside, log_deriv_in, 0.0)
        cache = (
            inside,
            bin_idx,
            widths,
            heights,
            sm_w,
            sm_h,
            d_int_pre,
            x_k,
            y_k,
            w_k,
            h_k,
            d_k,
            d_k1,
            s_k,
            xi,
            om_xi,
            xi2,
            xi_om,
            m,
            a_num,
            den,
            z_in,
            b_der,
        )
        return z, log_deriv, cache

    def _rqs_backward_pass(
        self,
        bar_z: np.ndarray,
        g_scale: np.ndarray,
        cache: Tuple[Any, ...],
        need_out_grad: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        (
            inside,
            bin_idx,
            widths,
            heights,
            sm_w,
            sm_h,
            d_int_pre,
            x_k,
            y_k,
            w_k,
            h_k,
            d_k,
            d_k1,
            s_k,
            xi,
            om_xi,
            xi2,
            xi_om,
            m,
            a_num,
            den,
            z_in,
            b_der,
        ) = cache

        b_ld = g_scale[:, None]
        bar_a = bar_z * (h_k / den)
        bar_den = -bar_z * (z_in - y_k) / den - b_ld * (2.0 / den)
        bar_bd = b_ld / b_der

        bar_sk = (
            b_ld * (2.0 / s_k)
            + bar_den * (1.0 - 2.0 * xi_om)
            + bar_a * xi2
            + bar_bd * (2.0 * xi_om)
        )
        bar_dk = bar_den * xi_om + bar_a * xi_om + bar_bd * (om_xi * om_xi)
        bar_dk1 = bar_den * xi_om + bar_bd * xi2

        one_minus_2xi = 1.0 - 2.0 * xi
        bar_xi = (
            bar_a * (2.0 * s_k * xi + d_k * one_minus_2xi)
            + bar_den * m * one_minus_2xi
            + bar_bd * (2.0 * d_k1 * xi + 2.0 * s_k * one_minus_2xi - 2.0 * d_k * om_xi)
        )

        bar_p_in = bar_xi / w_k
        bar_p_flow = np.where(inside, bar_p_in, bar_z)
        if not need_out_grad:
            return bar_p_flow, None

        mask_f = inside.astype(np.float64)
        bar_xk = -bar_p_in * mask_f
        bar_yk = bar_z * mask_f
        bar_hk = (bar_z * (a_num / den) + bar_sk / w_k) * mask_f
        bar_wk = (-bar_p_in * xi - bar_sk * (s_k / w_k)) * mask_f
        bar_dk = bar_dk * mask_f
        bar_dk1 = bar_dk1 * mask_f

        n, d, k_bins = widths.shape
        bar_w = np.zeros_like(widths)
        bar_h = np.zeros_like(heights)
        g_xk = np.zeros_like(widths)
        g_yk = np.zeros_like(heights)
        bar_d = np.zeros((n, d, k_bins + 1), dtype=np.float64)

        idx_e = bin_idx[..., None]
        idx_e1 = idx_e + 1
        np.put_along_axis(bar_w, idx_e, bar_wk[..., None], axis=-1)
        np.put_along_axis(bar_h, idx_e, bar_hk[..., None], axis=-1)
        np.put_along_axis(g_xk, idx_e, bar_xk[..., None], axis=-1)
        np.put_along_axis(g_yk, idx_e, bar_yk[..., None], axis=-1)

        # Accumulate into knots_d[..., k] and knots_d[..., k+1] cleanly without index aliasing.
        d_k_arr = np.zeros_like(bar_d)
        d_k1_arr = np.zeros_like(bar_d)
        np.put_along_axis(d_k_arr, idx_e, bar_dk[..., None], axis=-1)
        np.put_along_axis(d_k1_arr, idx_e1, bar_dk1[..., None], axis=-1)
        bar_d_int = (d_k_arr + d_k1_arr)[..., 1:-1]

        # x_k = -B + sum_{j < k} W_j => W_j gets sum_{m > j} g_xk[..., m].
        rev_xk = np.cumsum(g_xk[..., ::-1], axis=-1)[..., ::-1]
        rev_yk = np.cumsum(g_yk[..., ::-1], axis=-1)[..., ::-1]
        bar_w[..., :-1] += rev_xk[..., 1:]
        bar_h[..., :-1] += rev_yk[..., 1:]

        b = self.tail_bound
        scale_w_2b = 2.0 * b * (1.0 - k_bins * _MIN_BIN_WIDTH)
        scale_h_2b = 2.0 * b * (1.0 - k_bins * _MIN_BIN_HEIGHT)
        bar_sm_w = scale_w_2b * bar_w
        bar_sm_h = scale_h_2b * bar_h
        bar_raw_w = sm_w * (bar_sm_w - np.sum(sm_w * bar_sm_w, axis=-1, keepdims=True))
        bar_raw_h = sm_h * (bar_sm_h - np.sum(sm_h * bar_sm_h, axis=-1, keepdims=True))
        bar_raw_d = bar_d_int * _sigmoid(d_int_pre)

        bar_out = np.concatenate([bar_raw_w, bar_raw_h, bar_raw_d], axis=-1).reshape(n, -1)
        return bar_p_flow, bar_out

    def _rqs_inverse_1d(self, z_d: np.ndarray, out_d: np.ndarray) -> np.ndarray:
        """Vectorized quadratic inverse for a single dimension d, shape (M, 3*K - 1)."""
        widths, heights, knots_d, cum_w, cum_h, _, _, _ = self._decode_spline_params(
            out_d[:, None, :], param_dim=1
        )
        widths = widths[:, 0, :]
        heights = heights[:, 0, :]
        knots_d = knots_d[:, 0, :]
        cum_w = cum_w[:, 0, :]
        cum_h = cum_h[:, 0, :]

        b = self.tail_bound
        k_bins = self.n_bins
        inside = (z_d > -b) & (z_d < b)
        bin_idx = np.sum(cum_h[:, 1:-1] <= z_d[:, None], axis=-1)
        bin_idx = np.clip(bin_idx, 0, k_bins - 1)
        idx_e = bin_idx[:, None]
        idx_e1 = idx_e + 1

        x_k = np.take_along_axis(cum_w, idx_e, axis=-1)[:, 0]
        y_k = np.take_along_axis(cum_h, idx_e, axis=-1)[:, 0]
        w_k = np.take_along_axis(widths, idx_e, axis=-1)[:, 0]
        h_k = np.take_along_axis(heights, idx_e, axis=-1)[:, 0]
        d_k = np.take_along_axis(knots_d, idx_e, axis=-1)[:, 0]
        d_k1 = np.take_along_axis(knots_d, idx_e1, axis=-1)[:, 0]

        s_k = h_k / w_k
        dy = np.where(inside, z_d - y_k, 0.0)
        m = d_k1 + d_k - 2.0 * s_k
        a = h_k * (s_k - d_k) + dy * m
        b_q = h_k * d_k - dy * m
        c_q = -s_k * dy
        disc = np.maximum(b_q * b_q - 4.0 * a * c_q, 0.0)
        denom = -b_q - np.sqrt(disc)
        xi = np.where(
            np.isclose(dy, 0.0, rtol=0.0, atol=0.0),
            0.0,
            np.clip((2.0 * c_q) / np.where(denom < -1e-30, denom, -1e-30), 0.0, 1.0),
        )
        p_in = x_k + xi * w_k
        return np.where(inside, p_in, z_d)

    def _forward_and_caches(
        self, theta: np.ndarray, ctx: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[Any, Any]]]:
        u = theta
        total_log_det = np.zeros(theta.shape[0], dtype=np.float64)
        caches: List[Tuple[Any, Any]] = []
        for made in self.mades:
            p = u[:, made.perm]
            out, made_cache = made.forward(p, ctx)
            z, log_deriv, rqs_cache = self._rqs_forward_pass(p, out)
            total_log_det += np.sum(log_deriv, axis=1)
            caches.append((rqs_cache, made_cache))
            u = z
        base_lp = -0.5 * (self.param_dim * math.log(2.0 * math.pi) + np.sum(u * u, axis=1))
        return u, base_lp + total_log_det, caches

    def _backward_from_ctx(
        self,
        z_final: np.ndarray,
        caches: List[Tuple[Any, Any]],
        g_scale: np.ndarray,
        need_param_grads: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        bar_z = g_scale[:, None] * (-z_final)
        bar_ctx = np.zeros((z_final.shape[0], self.ctx_net.out_dim), dtype=np.float64)
        made_grads_per_block: List[List[np.ndarray]] = [[] for _ in range(self.n_blocks)]

        for b in range(self.n_blocks - 1, -1, -1):
            made = self.mades[b]
            rqs_cache, made_cache = caches[b]
            bar_p_flow, bar_out = self._rqs_backward_pass(
                bar_z, g_scale, rqs_cache, need_out_grad=True
            )
            bar_p_net, bar_ctx_b, made_grads = made.backward(bar_out, made_cache)
            bar_ctx += bar_ctx_b
            if need_param_grads:
                made_grads_per_block[b] = made_grads
            bar_p_total = bar_p_flow + bar_p_net
            bar_u = np.empty_like(bar_p_total)
            bar_u[:, made.perm] = bar_p_total
            bar_z = bar_u

        flat_made_grads: List[np.ndarray] = []
        if need_param_grads:
            for mg in made_grads_per_block:
                flat_made_grads.extend(mg)
        return bar_z, bar_ctx, flat_made_grads

    def _loss_and_grads(
        self, theta: np.ndarray, x: np.ndarray, attn_bias: Optional[np.ndarray] = None
    ) -> Tuple[float, List[np.ndarray]]:
        _ = attn_bias
        ctx, ctx_cache = self.ctx_net.forward(x)
        z_final, total_lp, caches = self._forward_and_caches(theta, ctx)
        n = theta.shape[0]
        g_scale = np.full(n, -1.0 / float(n), dtype=np.float64)
        _, bar_ctx, made_grads = self._backward_from_ctx(
            z_final, caches, g_scale, need_param_grads=True
        )
        _, ctx_grads = self.ctx_net.backward(bar_ctx, ctx_cache)
        loss = -float(np.mean(total_lp))
        return loss, ctx_grads + made_grads

    def fit(self, theta: np.ndarray, x: np.ndarray, cfg: Dict[str, Any], attn_bias: Any = None) -> "_NumpyNSF":
        _ = attn_bias
        self.loss_history, self.val_loss_history = _run_adam_fit(
            self,
            theta,
            x,
            cfg,
            self._loss_and_grads,
            lambda tb, xb, ab: float(-np.mean(self.log_prob(tb, xb))),
        )
        self.is_trained = True
        return self

    def log_prob(self, theta: np.ndarray, x: np.ndarray, attn_bias: Any = None) -> np.ndarray:
        _ = attn_bias
        ctx, _ = self.ctx_net.forward(x)
        _, total_lp, _ = self._forward_and_caches(theta, ctx)
        return total_lp

    def grad_log_prob_theta(
        self, theta: np.ndarray, x: np.ndarray, attn_bias: Any = None
    ) -> np.ndarray:
        _ = attn_bias
        ctx, _ = self.ctx_net.forward(x)
        z_final, _, caches = self._forward_and_caches(theta, ctx)
        g_scale = np.ones(theta.shape[0], dtype=np.float64)
        bar_theta, _, _ = self._backward_from_ctx(
            z_final, caches, g_scale, need_param_grads=False
        )
        return bar_theta

    def sample_batch(
        self, x: np.ndarray, n_samples: int, seed: int, attn_bias: Any = None
    ) -> np.ndarray:
        _ = attn_bias
        rng = np.random.default_rng(int(seed))
        m = x.shape[0]
        d = self.param_dim
        ctx, _ = self.ctx_net.forward(x)
        ctx_rep = np.repeat(ctx, n_samples, axis=0)
        u = rng.normal(size=(m * n_samples, d))
        out_mult = 3 * self.n_bins - 1
        for b in range(self.n_blocks - 1, -1, -1):
            made = self.mades[b]
            p = np.zeros_like(u)
            for dim_idx in range(d):
                out, _ = made.forward(p, ctx_rep)
                s0 = dim_idx * out_mult
                s1 = (dim_idx + 1) * out_mult
                p[:, dim_idx] = self._rqs_inverse_1d(u[:, dim_idx], out[:, s0:s1])
            u_prev = np.empty_like(p)
            u_prev[:, made.perm] = p
            u = u_prev
        return u.reshape(m, n_samples, d)

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "param_dim": self.param_dim,
            "feature_dim": self.feature_dim,
            "n_blocks": self.n_blocks,
            "hidden_dims": list(self.hidden_dims),
            "context_units": self.context_units,
            "n_bins": self.n_bins,
            "tail_bound": self.tail_bound,
            "permute": self.permute,
            "perms": [m.perm.tolist() for m in self.mades],
            "is_trained": bool(self.is_trained),
            "loss_history": self.loss_history.tolist(),
            "val_loss_history": self.val_loss_history.tolist(),
        }

    @classmethod
    def from_arrays(cls, meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> "_NumpyNSF":
        obj = cls(
            param_dim=int(meta["param_dim"]),
            feature_dim=int(meta["feature_dim"]),
            n_blocks=int(meta["n_blocks"]),
            hidden_dims=tuple(meta["hidden_dims"]),
            context_units=int(meta["context_units"]),
            n_bins=int(meta["n_bins"]),
            tail_bound=float(meta["tail_bound"]),
            permute=str(meta["permute"]),
        )
        for made, perm in zip(obj.mades, meta["perms"]):
            made.perm = np.asarray(perm, dtype=np.int64)
        for idx, (p, _) in enumerate(obj.parameters()):
            p[...] = arrays[f"p_{idx}"]
        obj.is_trained = bool(meta["is_trained"])
        obj.loss_history = np.asarray(meta["loss_history"], dtype=np.float64)
        obj.val_loss_history = np.asarray(meta["val_loss_history"], dtype=np.float64)
        return obj


def _normalize_attn_bias(
    attn_bias: Optional[np.ndarray], seq_len: int, n_heads: int, attn_type: str
) -> Optional[np.ndarray]:
    if attn_bias is None:
        return None
    if attn_type == "linear":
        raise ValueError("attn_bias is only supported when attn_type='softmax', not 'linear'.")
    arr = np.asarray(attn_bias, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape != (seq_len, seq_len):
            raise ValueError(
                f"Expected 2D attn_bias shape ({seq_len}, {seq_len}), got {arr.shape}."
            )
        return np.broadcast_to(arr[None, None, :, :], (1, n_heads, seq_len, seq_len)).copy()
    if arr.ndim == 3:
        if arr.shape[1:] != (seq_len, seq_len) or arr.shape[0] not in (1, n_heads):
            raise ValueError(
                f"Expected 3D attn_bias shape (1|{n_heads}, {seq_len}, {seq_len}), got {arr.shape}."
            )
        return np.broadcast_to(arr[None, :, :, :], (1, n_heads, seq_len, seq_len)).copy()
    raise ValueError(f"Expected 2D or 3D attn_bias, got {arr.ndim}D.")


class _AttnEncoderBlock:
    """Single pre-LN self-attention + FFN Transformer encoder block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int,
        attn_type: str,
        rng: np.random.Generator,
    ) -> None:
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.ffn_dim = self.d_model * int(ffn_mult)
        self.attn_type = attn_type

        s_qkv = math.sqrt(1.0 / max(1, self.d_model))
        self.w_q = rng.normal(0.0, s_qkv, (self.d_model, self.d_model)).astype(np.float64)
        self.b_q = np.zeros(self.d_model, dtype=np.float64)
        self.w_k = rng.normal(0.0, s_qkv, (self.d_model, self.d_model)).astype(np.float64)
        self.b_k = np.zeros(self.d_model, dtype=np.float64)
        self.w_v = rng.normal(0.0, s_qkv, (self.d_model, self.d_model)).astype(np.float64)
        self.b_v = np.zeros(self.d_model, dtype=np.float64)
        self.w_o = rng.normal(0.0, s_qkv * 0.5, (self.d_model, self.d_model)).astype(np.float64)
        self.b_o = np.zeros(self.d_model, dtype=np.float64)

        self.e_bias_scale = np.ones(self.n_heads, dtype=np.float64)
        self.gamma1 = np.ones(self.d_model, dtype=np.float64)
        self.beta1 = np.zeros(self.d_model, dtype=np.float64)
        self.gamma2 = np.ones(self.d_model, dtype=np.float64)
        self.beta2 = np.zeros(self.d_model, dtype=np.float64)

        s_ff1 = math.sqrt(2.0 / (self.d_model + self.ffn_dim))
        self.w_ff1 = rng.normal(0.0, s_ff1, (self.d_model, self.ffn_dim)).astype(np.float64)
        self.b_ff1 = np.zeros(self.ffn_dim, dtype=np.float64)
        self.w_ff2 = rng.normal(0.0, s_ff1 * 0.5, (self.ffn_dim, self.d_model)).astype(np.float64)
        self.b_ff2 = np.zeros(self.d_model, dtype=np.float64)

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        out = [
            (self.w_q, True),
            (self.b_q, False),
            (self.w_k, True),
            (self.b_k, False),
            (self.w_v, True),
            (self.b_v, False),
            (self.w_o, True),
            (self.b_o, False),
            (self.gamma1, False),
            (self.beta1, False),
            (self.gamma2, False),
            (self.beta2, False),
            (self.w_ff1, True),
            (self.b_ff1, False),
            (self.w_ff2, True),
            (self.b_ff2, False),
        ]
        if self.attn_type == "softmax":
            out.append((self.e_bias_scale, False))
        return out

    def forward(
        self, h: np.ndarray, bias_4d: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Tuple[Any, ...]]:
        n, t, dm = h.shape
        nh = self.n_heads
        dh = self.d_head

        n1, ln1_cache = _ln_forward(h, self.gamma1, self.beta1)
        q = (n1 @ self.w_q + self.b_q).reshape(n, t, nh, dh).transpose(0, 2, 1, 3)
        k = (n1 @ self.w_k + self.b_k).reshape(n, t, nh, dh).transpose(0, 2, 1, 3)
        v = (n1 @ self.w_v + self.b_v).reshape(n, t, nh, dh).transpose(0, 2, 1, 3)

        if self.attn_type == "softmax":
            inv_sqrt_d = 1.0 / math.sqrt(float(dh))
            scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * inv_sqrt_d
            if bias_4d is not None:
                with np.errstate(invalid="ignore"):
                    scaled_bias = np.where(
                        np.isfinite(bias_4d),
                        self.e_bias_scale[None, :, None, None] * bias_4d,
                        bias_4d,
                    )
                scores = scores + scaled_bias
            probs = _softmax(scores, axis=-1)
            attn_h = np.matmul(probs, v)
            attn_cache = (probs, bias_4d)
        else:
            phi_q, d_phi_q = _elu_plus1(q)
            phi_k, d_phi_k = _elu_plus1(k)
            kv = np.matmul(phi_k.transpose(0, 1, 3, 2), v)
            k_sum = np.sum(phi_k, axis=2)  # (n, nh, dh)
            z_raw = np.einsum("nhtd,nhd->nht", phi_q, k_sum)
            z_safe = np.maximum(z_raw, 1e-6)
            num = np.matmul(phi_q, kv)
            attn_h = num / z_safe[..., None]
            attn_cache = (phi_q, d_phi_q, phi_k, d_phi_k, kv, k_sum, z_raw, z_safe, num)

        attn_cat = attn_h.transpose(0, 2, 1, 3).reshape(n, t, dm)
        h1 = h + (attn_cat @ self.w_o + self.b_o)

        n2, ln2_cache = _ln_forward(h1, self.gamma2, self.beta2)
        ff_pre = n2 @ self.w_ff1 + self.b_ff1
        ff_act = np.tanh(ff_pre)
        h2 = h1 + (ff_act @ self.w_ff2 + self.b_ff2)

        cache = (h, n1, ln1_cache, q, k, v, attn_cat, attn_cache, h1, n2, ln2_cache, ff_act)
        return h2, cache

    def backward(
        self, bar_h2: np.ndarray, cache: Tuple[Any, ...]
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        (
            _,
            n1,
            ln1_cache,
            q,
            k,
            v,
            attn_cat,
            attn_cache,
            _,
            n2,
            ln2_cache,
            ff_act,
        ) = cache
        n, t, dm = bar_h2.shape
        nh = self.n_heads
        dh = self.d_head

        gw_ff2 = np.einsum("ntf,ntd->fd", ff_act, bar_h2)
        gb_ff2 = np.sum(bar_h2, axis=(0, 1))
        bar_ff_act = bar_h2 @ self.w_ff2.T
        bar_ff_pre = bar_ff_act * (1.0 - ff_act * ff_act)
        gw_ff1 = np.einsum("ntd,ntf->df", n2, bar_ff_pre)
        gb_ff1 = np.sum(bar_ff_pre, axis=(0, 1))
        bar_n2 = bar_ff_pre @ self.w_ff1.T
        bar_h1_from_ff, g_gamma2, g_beta2 = _ln_backward(bar_n2, ln2_cache)
        bar_h1 = bar_h2 + bar_h1_from_ff

        gw_o = np.einsum("ntd,nte->de", attn_cat, bar_h1)
        gb_o = np.sum(bar_h1, axis=(0, 1))
        bar_attn_h = (bar_h1 @ self.w_o.T).reshape(n, t, nh, dh).transpose(0, 2, 1, 3)

        g_bias_scale = None
        if self.attn_type == "softmax":
            probs, bias_4d = attn_cache
            inv_sqrt_d = 1.0 / math.sqrt(float(dh))
            bar_probs = np.matmul(bar_attn_h, v.transpose(0, 1, 3, 2))
            bar_v = np.matmul(probs.transpose(0, 1, 3, 2), bar_attn_h)
            dot = np.sum(bar_probs * probs, axis=-1, keepdims=True)
            bar_scores = probs * (bar_probs - dot)
            if bias_4d is not None:
                # Rows where every entry is non-finite (e.g. all -inf) or any entry is +inf
                # hit the constant fallback in _softmax, so d(probs)/d(scores) == 0.
                row_const = (~np.any(np.isfinite(bias_4d), axis=-1, keepdims=True)) | np.any(
                    np.isposinf(bias_4d), axis=-1, keepdims=True
                )
                bar_scores = np.where(row_const, 0.0, bar_scores)
                with np.errstate(invalid="ignore"):
                    g_bias_scale = np.sum(
                        np.where(np.isfinite(bias_4d), bar_scores * bias_4d, 0.0),
                        axis=(0, 2, 3),
                    )
            else:
                g_bias_scale = np.zeros(nh, dtype=np.float64)
            bar_qk = bar_scores * inv_sqrt_d
            bar_q = np.matmul(bar_qk, k)
            bar_k = np.matmul(bar_qk.transpose(0, 1, 3, 2), q)
        else:
            phi_q, d_phi_q, phi_k, d_phi_k, kv, k_sum, z_raw, z_safe, num = attn_cache
            bar_num = bar_attn_h / z_safe[..., None]
            bar_zsafe = -np.sum(bar_attn_h * num, axis=-1) / (z_safe * z_safe)
            bar_zraw = np.where(z_raw >= 1e-6, bar_zsafe, 0.0)

            bar_phi_q = np.matmul(bar_num, kv.transpose(0, 1, 3, 2)) + np.einsum(
                "nht,nhd->nhtd", bar_zraw, k_sum
            )
            bar_kv = np.matmul(phi_q.transpose(0, 1, 3, 2), bar_num)
            bar_ksum = np.einsum("nht,nhtd->nhd", bar_zraw, phi_q)

            bar_phi_k = np.matmul(v, bar_kv.transpose(0, 1, 3, 2)) + bar_ksum[:, :, None, :]
            bar_v = np.matmul(phi_k, bar_kv)
            bar_q = bar_phi_q * d_phi_q
            bar_k = bar_phi_k * d_phi_k

        bq_flat = bar_q.transpose(0, 2, 1, 3).reshape(n, t, dm)
        bk_flat = bar_k.transpose(0, 2, 1, 3).reshape(n, t, dm)
        bv_flat = bar_v.transpose(0, 2, 1, 3).reshape(n, t, dm)

        gw_q = np.einsum("ntd,nte->de", n1, bq_flat)
        gb_q = np.sum(bq_flat, axis=(0, 1))
        gw_k = np.einsum("ntd,nte->de", n1, bk_flat)
        gb_k = np.sum(bk_flat, axis=(0, 1))
        gw_v = np.einsum("ntd,nte->de", n1, bv_flat)
        gb_v = np.sum(bv_flat, axis=(0, 1))

        bar_n1 = bq_flat @ self.w_q.T + bk_flat @ self.w_k.T + bv_flat @ self.w_v.T
        bar_h_from_attn, g_gamma1, g_beta1 = _ln_backward(bar_n1, ln1_cache)
        bar_h = bar_h1 + bar_h_from_attn

        grads = [
            gw_q,
            gb_q,
            gw_k,
            gb_k,
            gw_v,
            gb_v,
            gw_o,
            gb_o,
            g_gamma1,
            g_beta1,
            g_gamma2,
            g_beta2,
            gw_ff1,
            gb_ff1,
            gw_ff2,
            gb_ff2,
        ]
        if self.attn_type == "softmax":
            grads.append(g_bias_scale)
        return bar_h, grads


class _AttnEncoder:
    """Transformer encoder mapping token sequences (N, T, d_tok) to (N, d_model)."""

    def __init__(
        self,
        seq_len: int,
        token_dim: int,
        d_model: int,
        n_heads: int,
        enc_blocks: int,
        ffn_mult: int,
        attn_type: str,
        rng: np.random.Generator,
    ) -> None:
        self.seq_len = int(seq_len)
        self.token_dim = int(token_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.enc_blocks = int(enc_blocks)
        self.ffn_mult = int(ffn_mult)
        self.attn_type = attn_type

        s_in = math.sqrt(2.0 / (self.token_dim + self.d_model))
        self.w_in = rng.normal(0.0, s_in, (self.token_dim, self.d_model)).astype(np.float64)
        self.b_in = np.zeros(self.d_model, dtype=np.float64)
        self.pos = rng.normal(0.0, 0.02, (self.seq_len, self.d_model)).astype(np.float64)
        self.blocks = [
            _AttnEncoderBlock(self.d_model, self.n_heads, self.ffn_mult, self.attn_type, rng)
            for _ in range(self.enc_blocks)
        ]
        self.gamma_f = np.ones(self.d_model, dtype=np.float64)
        self.beta_f = np.zeros(self.d_model, dtype=np.float64)

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        out: List[Tuple[np.ndarray, bool]] = [
            (self.w_in, True),
            (self.b_in, False),
            (self.pos, False),
        ]
        for blk in self.blocks:
            out.extend(blk.parameters())
        out.extend([(self.gamma_f, False), (self.beta_f, False)])
        return out

    def forward(
        self, x_seq: np.ndarray, bias_4d: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Tuple[Any, ...]]:
        h = x_seq @ self.w_in + self.b_in + self.pos[None, :, :]
        block_caches: List[Any] = []
        for blk in self.blocks:
            h, bc = blk.forward(h, bias_4d)
            block_caches.append(bc)
        h_ln, ln_f_cache = _ln_forward(h, self.gamma_f, self.beta_f)
        ctx = np.mean(h_ln, axis=1)
        return ctx, (x_seq, block_caches, ln_f_cache)

    def backward(self, bar_ctx: np.ndarray, cache: Tuple[Any, ...]) -> List[np.ndarray]:
        x_seq, block_caches, ln_f_cache = cache
        t = x_seq.shape[1]
        bar_h_ln = np.repeat(bar_ctx[:, None, :], t, axis=1) / float(t)
        bar_h, g_gamma_f, g_beta_f = _ln_backward(bar_h_ln, ln_f_cache)

        block_grads_rev: List[List[np.ndarray]] = []
        for idx in range(self.enc_blocks - 1, -1, -1):
            bar_h, bg = self.blocks[idx].backward(bar_h, block_caches[idx])
            block_grads_rev.append(bg)
        block_grads_rev.reverse()

        gw_in = np.einsum("ntk,ntd->kd", x_seq, bar_h)
        gb_in = np.sum(bar_h, axis=(0, 1))
        g_pos = np.sum(bar_h, axis=0)

        grads: List[np.ndarray] = [gw_in, gb_in, g_pos]
        for bg in block_grads_rev:
            grads.extend(bg)
        grads.extend([g_gamma_f, g_beta_f])
        return grads


class _NumpyAttnMAF:
    kind = "AttnMAF"

    def __init__(
        self,
        param_dim: int,
        seq_len: int,
        token_dim: int,
        d_model: int = 32,
        n_heads: int = 2,
        enc_blocks: int = 2,
        ffn_mult: int = 2,
        flow_blocks: int = 4,
        hidden_dims: Sequence[int] = (32, 32),
        attn_type: str = "softmax",
        attn_bias: Optional[np.ndarray] = None,
        alpha_limit: float = 7.0,
        permute: str = "alternating",
        seed: int = 0,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.param_dim = int(param_dim)
        self.seq_len = int(seq_len)
        self.token_dim = int(token_dim)
        self.feature_dim = self.seq_len * self.token_dim
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.enc_blocks = int(enc_blocks)
        self.ffn_mult = int(ffn_mult)
        self.flow_blocks = int(flow_blocks)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.attn_type = _normalize_attn_type(attn_type)
        self.attn_bias_raw = (
            None if attn_bias is None else np.asarray(attn_bias, dtype=np.float64).copy()
        )
        self.bias_4d = _normalize_attn_bias(
            self.attn_bias_raw, self.seq_len, self.n_heads, self.attn_type
        )
        self.alpha_limit = float(alpha_limit)
        self.permute = _normalize_permute(permute)

        rng = np.random.default_rng(int(seed))
        self.encoder = _AttnEncoder(
            self.seq_len,
            self.token_dim,
            self.d_model,
            self.n_heads,
            self.enc_blocks,
            self.ffn_mult,
            self.attn_type,
            rng,
        )
        self.flow = _NumpyMAF(
            param_dim=self.param_dim,
            feature_dim=self.d_model,
            n_blocks=self.flow_blocks,
            hidden_dims=self.hidden_dims,
            context_units=0,
            alpha_limit=self.alpha_limit,
            permute=self.permute,
            seed=int(seed) + 17,
        )
        self.is_trained = False
        self.loss_history = np.empty(0, dtype=np.float64)
        self.val_loss_history = np.empty(0, dtype=np.float64)

    def parameters(self) -> List[Tuple[np.ndarray, bool]]:
        return self.encoder.parameters() + self.flow.parameters()

    def _resolve_bias(self, attn_bias: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if attn_bias is None:
            return self.bias_4d
        return _normalize_attn_bias(attn_bias, self.seq_len, self.n_heads, self.attn_type)

    def _loss_and_grads(
        self, theta: np.ndarray, x_seq: np.ndarray, attn_bias: Optional[np.ndarray] = None
    ) -> Tuple[float, List[np.ndarray]]:
        bias_4d = self._resolve_bias(attn_bias)
        ctx, enc_cache = self.encoder.forward(x_seq, bias_4d)
        z_final, total_lp, flow_caches = self.flow.forward_from_ctx(theta, ctx)
        n = theta.shape[0]
        g_scale = np.full(n, -1.0 / float(n), dtype=np.float64)
        _, bar_ctx, flow_grads = self.flow.backward_from_ctx(
            z_final, flow_caches, g_scale, need_param_grads=True
        )
        enc_grads = self.encoder.backward(bar_ctx, enc_cache)
        loss = -float(np.mean(total_lp))
        return loss, enc_grads + flow_grads

    def fit(
        self,
        theta: np.ndarray,
        x_seq: np.ndarray,
        cfg: Dict[str, Any],
        attn_bias: Optional[np.ndarray] = None,
    ) -> "_NumpyAttnMAF":
        if attn_bias is not None:
            self.attn_bias_raw = np.asarray(attn_bias, dtype=np.float64).copy()
            self.bias_4d = _normalize_attn_bias(
                self.attn_bias_raw, self.seq_len, self.n_heads, self.attn_type
            )
        self.loss_history, self.val_loss_history = _run_adam_fit(
            self,
            theta,
            x_seq,
            cfg,
            self._loss_and_grads,
            lambda tb, xb, ab: float(-np.mean(self.log_prob(tb, xb, attn_bias=ab))),
            attn_bias=None,
        )
        self.is_trained = True
        return self

    def log_prob(
        self,
        theta: np.ndarray,
        x_seq: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        bias_4d = self._resolve_bias(attn_bias)
        ctx, _ = self.encoder.forward(x_seq, bias_4d)
        _, total_lp, _ = self.flow.forward_from_ctx(theta, ctx)
        return total_lp

    def grad_log_prob_theta(
        self,
        theta: np.ndarray,
        x_seq: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        bias_4d = self._resolve_bias(attn_bias)
        ctx, _ = self.encoder.forward(x_seq, bias_4d)
        z_final, _, caches = self.flow.forward_from_ctx(theta, ctx)
        g_scale = np.ones(theta.shape[0], dtype=np.float64)
        bar_theta, _, _ = self.flow.backward_from_ctx(
            z_final, caches, g_scale, need_param_grads=False
        )
        return bar_theta

    def sample_batch(
        self,
        x_seq: np.ndarray,
        n_samples: int,
        seed: int,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        bias_4d = self._resolve_bias(attn_bias)
        ctx, _ = self.encoder.forward(x_seq, bias_4d)
        return self.flow.sample_from_ctx(ctx, n_samples, seed)

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "param_dim": self.param_dim,
            "seq_len": self.seq_len,
            "token_dim": self.token_dim,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "enc_blocks": self.enc_blocks,
            "ffn_mult": self.ffn_mult,
            "flow_blocks": self.flow_blocks,
            "hidden_dims": list(self.hidden_dims),
            "attn_type": self.attn_type,
            "alpha_limit": self.alpha_limit,
            "permute": self.permute,
            "perms": [m.perm.tolist() for m in self.flow.mades],
            "has_attn_bias": self.attn_bias_raw is not None,
            "is_trained": bool(self.is_trained),
            "loss_history": self.loss_history.tolist(),
            "val_loss_history": self.val_loss_history.tolist(),
        }

    @classmethod
    def from_arrays(
        cls, meta: Dict[str, Any], arrays: Dict[str, np.ndarray]
    ) -> "_NumpyAttnMAF":
        bias = arrays["attn_bias"] if meta.get("has_attn_bias") else None
        obj = cls(
            param_dim=int(meta["param_dim"]),
            seq_len=int(meta["seq_len"]),
            token_dim=int(meta["token_dim"]),
            d_model=int(meta["d_model"]),
            n_heads=int(meta["n_heads"]),
            enc_blocks=int(meta["enc_blocks"]),
            ffn_mult=int(meta["ffn_mult"]),
            flow_blocks=int(meta["flow_blocks"]),
            hidden_dims=tuple(meta["hidden_dims"]),
            attn_type=str(meta["attn_type"]),
            attn_bias=bias,
            alpha_limit=float(meta["alpha_limit"]),
            permute=str(meta["permute"]),
        )
        for made, perm in zip(obj.flow.mades, meta["perms"]):
            made.perm = np.asarray(perm, dtype=np.int64)
        for idx, (p, _) in enumerate(obj.parameters()):
            p[...] = arrays[f"p_{idx}"]
        obj.is_trained = bool(meta["is_trained"])
        obj.loss_history = np.asarray(meta["loss_history"], dtype=np.float64)
        obj.val_loss_history = np.asarray(meta["val_loss_history"], dtype=np.float64)
        return obj


def _serialize_numpy_cde(impl: Any) -> bytes:
    meta = impl.metadata_dict()
    arrays: Dict[str, np.ndarray] = {
        "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    }
    for idx, (p, _) in enumerate(impl.parameters()):
        arrays[f"p_{idx}"] = p
    if getattr(impl, "attn_bias_raw", None) is not None:
        arrays["attn_bias"] = impl.attn_bias_raw
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return _NP_CDE_MAGIC + buf.getvalue()


def _deserialize_numpy_cde(blob: bytes) -> Any:
    if not blob.startswith(_NP_CDE_MAGIC):
        raise ValueError("Invalid NumPy CDE byte stream header.")
    buf = io.BytesIO(blob[len(_NP_CDE_MAGIC) :])
    with np.load(buf, allow_pickle=False) as zf:
        meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
        arrays = {k: np.array(zf[k]) for k in zf.files if k != "meta_json"}
    kind = meta["kind"]
    cls_map = {
        "MDN": _NumpyMDN,
        "MAF": _NumpyMAF,
        "NSF": _NumpyNSF,
        "AttnMAF": _NumpyAttnMAF,
    }
    if kind not in cls_map:
        raise ValueError(f"Unknown NumPy CDE kind {kind!r}.")
    return cls_map[kind].from_arrays(meta, arrays)


# ---------------------------------------------------------------------------
# Public unified wrapper API (backend="auto" | "cpp" | "numpy")
# ---------------------------------------------------------------------------


class ConditionalDensityEstimator(ReprHTMLMixin, abc.ABC):
    """Unified interface over C++17 (``_cpp.cde``) and pure-NumPy CDEs."""

    estimator_kind: str = ""

    def __init__(self, param_dim: int, feature_dim: int, backend: str = "auto") -> None:
        self.param_dim = int(param_dim)
        self.feature_dim = int(feature_dim)
        if self.param_dim <= 0 or self.feature_dim <= 0:
            raise ValueError("param_dim and feature_dim must be positive.")
        self.backend = _resolve_backend(backend)
        self._impl: Any = None

    @property
    def is_trained(self) -> bool:
        return bool(getattr(self._impl, "is_trained", False))

    @property
    def loss_history(self) -> np.ndarray:
        return np.asarray(self._impl.loss_history, dtype=np.float64)

    @property
    def val_loss_history(self) -> np.ndarray:
        return np.asarray(self._impl.val_loss_history, dtype=np.float64)

    def _validate_theta(self, theta: Any) -> np.ndarray:
        arr = np.asarray(theta, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != self.param_dim:
                raise ValueError(
                    f"Expected theta dim {self.param_dim}, got shape {arr.shape}."
                )
            arr = arr[None, :]
        elif arr.ndim == 2:
            if arr.shape[1] != self.param_dim:
                raise ValueError(
                    f"Expected theta shape (N, {self.param_dim}), got {arr.shape}."
                )
        else:
            raise ValueError(f"theta must be 1D or 2D, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("theta contains NaN or Inf values.")
        return np.ascontiguousarray(arr)

    def _validate_x_fit(self, x: Any, n_rows: int) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (n_rows, self.feature_dim):
            raise ValueError(
                f"Expected x shape ({n_rows}, {self.feature_dim}), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or Inf values.")
        return np.ascontiguousarray(arr)

    def _prepare_x_eval(self, x: Any, n_rows: int) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or Inf values.")
        if arr.ndim == 1:
            if arr.shape[0] != self.feature_dim:
                raise ValueError(
                    f"Expected 1D x of length {self.feature_dim}, got {arr.shape}."
                )
            return np.ascontiguousarray(np.broadcast_to(arr[None, :], (n_rows, self.feature_dim))), True
        if arr.ndim == 2:
            if arr.shape[1] != self.feature_dim:
                raise ValueError(
                    f"Expected 2D x shape (*, {self.feature_dim}), got {arr.shape}."
                )
            if arr.shape[0] == 1 and n_rows > 1:
                return np.ascontiguousarray(np.broadcast_to(arr, (n_rows, self.feature_dim))), True
            if arr.shape[0] != n_rows:
                raise ValueError(
                    f"Batch size mismatch: theta has {n_rows} rows, x has {arr.shape[0]} rows."
                )
            return np.ascontiguousarray(arr), False
        raise ValueError(f"x must be 1D or 2D, got shape {arr.shape}.")

    def _prepare_x_sample(self, x: Any) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or Inf values.")
        if arr.ndim == 1:
            if arr.shape[0] != self.feature_dim:
                raise ValueError(
                    f"Expected 1D x of length {self.feature_dim}, got {arr.shape}."
                )
            return np.ascontiguousarray(arr[None, :]), True
        if arr.ndim == 2:
            if arr.shape[1] != self.feature_dim:
                raise ValueError(
                    f"Expected 2D x shape (M, {self.feature_dim}), got {arr.shape}."
                )
            return np.ascontiguousarray(arr), False
        raise ValueError(f"x must be 1D or 2D, got shape {arr.shape}.")

    def _check_no_attn_bias(self, attn_bias: Optional[np.ndarray]) -> None:
        if attn_bias is not None:
            raise ValueError(
                f"attn_bias is only supported for AttnMAFEstimator, not {type(self).__name__}."
            )

    def fit(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        *,
        config: Any = None,
        attn_bias: Optional[np.ndarray] = None,
        **train_kwargs: Any,
    ) -> "ConditionalDensityEstimator":
        self._check_no_attn_bias(attn_bias)
        th = self._validate_theta(theta)
        xf = self._validate_x_fit(x, th.shape[0])
        cfg = _parse_train_kwargs(config=config, **train_kwargs)
        if self.backend == "cpp":
            cpp_cde = _get_cpp_cde()
            self._impl.fit(th, xf, _to_cpp_train_config(cpp_cde, cfg))
        else:
            self._impl.fit(th, xf, cfg)
        return self

    def train(
        self,
        params: np.ndarray,
        features: np.ndarray,
        **kwargs: Any,
    ) -> "ConditionalDensityEstimator":
        """Compatibility alias for ``fit(theta, x, **kwargs)``."""
        return self.fit(params, features, **kwargs)

    def log_prob(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._check_no_attn_bias(attn_bias)
        if not self.is_trained:
            raise RuntimeError(f"{type(self).__name__}: estimator is not trained.")
        th = self._validate_theta(theta)
        xe, is_single = self._prepare_x_eval(x, th.shape[0])
        if self.backend == "cpp":
            x_pass = np.asarray(x, dtype=np.float64) if is_single and np.asarray(x).ndim == 1 else xe
            out = self._impl.log_prob(th, x_pass)
        else:
            out = self._impl.log_prob(th, xe)
        return np.asarray(out, dtype=np.float64)

    def grad_log_prob_theta(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._check_no_attn_bias(attn_bias)
        if not self.is_trained:
            raise RuntimeError(f"{type(self).__name__}: estimator is not trained.")
        th = self._validate_theta(theta)
        xe, is_single = self._prepare_x_eval(x, th.shape[0])
        if self.backend == "cpp":
            x_pass = np.asarray(x, dtype=np.float64) if is_single and np.asarray(x).ndim == 1 else xe
            out = self._impl.grad_log_prob_theta(th, x_pass)
        else:
            out = self._impl.grad_log_prob_theta(th, xe)
        return np.asarray(out, dtype=np.float64)

    def sample(
        self,
        x: np.ndarray,
        n_samples: int = 1,
        seed: int = 0,
        attn_bias: Optional[np.ndarray] = None,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        self._check_no_attn_bias(attn_bias)
        if not self.is_trained:
            raise RuntimeError(f"{type(self).__name__}: estimator is not trained.")
        n_samp = int(n_samples)
        if n_samp <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}.")
        actual_seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else int(seed)
        xs, is_single = self._prepare_x_sample(x)
        if self.backend == "cpp":
            x_pass = xs[0] if is_single else xs
            out = self._impl.sample(x_pass, n_samp, actual_seed)
            return np.asarray(out, dtype=np.float64)
        out = self._impl.sample_batch(xs, n_samp, actual_seed)
        return np.asarray(out[0] if is_single else out, dtype=np.float64)

    def to_bytes(self) -> bytes:
        if self.backend == "cpp":
            return bytes(self._impl.to_bytes())
        return _serialize_numpy_cde(self._impl)

    @classmethod
    def from_bytes(cls, blob: bytes, backend: str = "auto") -> "ConditionalDensityEstimator":
        return estimator_from_bytes(blob, backend=backend, expected_cls=cls)

    def _attach_visual_loss_curve(self, details: Dict[str, Any], sub_parts: List[str]) -> None:
        if not self.is_trained or self._impl is None:
            return
        try:
            lh = self.loss_history
            vh = self.val_loss_history
            if lh.size > 0:
                details["final_train_loss"] = format_value(float(lh[-1]))
                sub_parts.append(f"loss={format_value(float(lh[-1]))}")
            if vh.size > 0:
                details["final_val_loss"] = format_value(float(vh[-1]))
            if lh.size >= 2:
                lc = svg_loss_curve(
                    lh,
                    secondary=vh if vh.size >= 2 else None,
                    title="train NLL",
                    secondary_label="val",
                    x_label="epoch",
                )
                if lc is not None:
                    details["_plots"] = PlotGallery((lc,))
        except Exception:
            pass

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        status = ("ready", "Trained") if self.is_trained else ("unready", "Untrained")

        details: Dict[str, Any] = {
            "estimator_kind": self.estimator_kind or type(self).__name__,
            "param_dim": self.param_dim,
            "feature_dim": self.feature_dim,
            "backend": self.backend,
        }
        for attr in (
            "n_components",
            "n_blocks",
            "flow_blocks",
            "enc_blocks",
            "seq_len",
            "token_dim",
            "d_model",
            "n_heads",
            "ffn_mult",
            "attn_type",
            "hidden_dims",
            "context_units",
            "n_bins",
            "tail_bound",
            "permute",
        ):
            val = getattr(self, attr, None)
            if val is not None:
                details[attr] = format_value(val)

        sub_parts = [f"p={self.param_dim}", f"x={self.feature_dim}", self.backend]
        self._attach_visual_loss_curve(details, sub_parts)

        return VisualBlock(
            "single",
            (),
            names=type(self).__name__,
            subtitles=", ".join(sub_parts),
            details=details,
            status=status,
        )


class MDNEstimator(ConditionalDensityEstimator):
    """Mixture Density Network conditional density estimator."""

    estimator_kind = "MDN"

    def __init__(
        self,
        param_dim: int,
        feature_dim: int,
        n_components: int = 5,
        hidden_dims: Optional[Sequence[int]] = None,
        *,
        hidden_units: Optional[int] = None,
        n_hidden_layers: Optional[int] = None,
        diag_floor: float = 1e-4,
        log_diag_limit: float = 20.0,
        backend: str = "auto",
    ) -> None:
        super().__init__(param_dim, feature_dim, backend=backend)
        hdims = _resolve_hidden_dims(hidden_dims, hidden_units, n_hidden_layers)
        self.n_components = int(n_components)
        self.hidden_dims = hdims
        self.diag_floor = float(diag_floor)
        self.log_diag_limit = float(log_diag_limit)
        if self.backend == "cpp":
            cpp_cde = _get_cpp_cde()
            self._impl = cpp_cde.MDNEstimator(
                self.param_dim,
                self.feature_dim,
                n_components=self.n_components,
                hidden_dims=list(hdims),
                diag_floor=self.diag_floor,
                log_diag_limit=self.log_diag_limit,
            )
        else:
            self._impl = _NumpyMDN(
                self.param_dim,
                self.feature_dim,
                n_components=self.n_components,
                hidden_dims=hdims,
                diag_floor=self.diag_floor,
                log_diag_limit=self.log_diag_limit,
            )


class MAFEstimator(ConditionalDensityEstimator):
    """Masked Autoregressive Flow conditional density estimator."""

    estimator_kind = "MAF"

    def __init__(
        self,
        param_dim: int,
        feature_dim: int,
        n_blocks: int = 5,
        hidden_dims: Optional[Sequence[int]] = None,
        *,
        n_flows: Optional[int] = None,
        hidden_units: Optional[int] = None,
        n_hidden_layers: Optional[int] = None,
        context_units: Union[int, bool] = 16,
        alpha_limit: float = 7.0,
        permute: Optional[str] = "alternating",
        backend: str = "auto",
    ) -> None:
        super().__init__(param_dim, feature_dim, backend=backend)
        hdims = _resolve_hidden_dims(hidden_dims, hidden_units, n_hidden_layers)
        blocks = int(n_flows) if n_flows is not None else int(n_blocks)
        if isinstance(context_units, bool):
            ctx_u = 16 if context_units else 0
        else:
            ctx_u = int(context_units)
        perm_str = _normalize_permute(permute)
        self.n_blocks = blocks
        self.hidden_dims = hdims
        self.context_units = ctx_u
        self.alpha_limit = float(alpha_limit)
        self.permute = perm_str

        if self.backend == "cpp":
            cpp_cde = _get_cpp_cde()
            self._impl = cpp_cde.MAFEstimator(
                self.param_dim,
                self.feature_dim,
                n_blocks=self.n_blocks,
                hidden_dims=list(hdims),
                context_units=self.context_units,
                alpha_limit=self.alpha_limit,
                permute=perm_str,
            )
        else:
            self._impl = _NumpyMAF(
                self.param_dim,
                self.feature_dim,
                n_blocks=self.n_blocks,
                hidden_dims=hdims,
                context_units=self.context_units,
                alpha_limit=self.alpha_limit,
                permute=perm_str,
            )


class NSFEstimator(ConditionalDensityEstimator):
    """Neural Spline Flow (Rational-Quadratic Spline) conditional density estimator."""

    estimator_kind = "NSF"

    def __init__(
        self,
        param_dim: int,
        feature_dim: int,
        n_blocks: int = 4,
        hidden_dims: Optional[Sequence[int]] = None,
        *,
        n_flows: Optional[int] = None,
        hidden_units: Optional[int] = None,
        n_hidden_layers: Optional[int] = None,
        context_units: Union[int, bool] = 16,
        n_bins: int = 8,
        tail_bound: float = 4.0,
        permute: Optional[str] = "alternating",
        backend: str = "auto",
    ) -> None:
        super().__init__(param_dim, feature_dim, backend=backend)
        hdims = _resolve_hidden_dims(hidden_dims, hidden_units, n_hidden_layers)
        blocks = int(n_flows) if n_flows is not None else int(n_blocks)
        if isinstance(context_units, bool):
            ctx_u = 16 if context_units else 0
        else:
            ctx_u = int(context_units)
        perm_str = _normalize_permute(permute)
        self.n_blocks = blocks
        self.hidden_dims = hdims
        self.context_units = ctx_u
        self.n_bins = int(n_bins)
        self.tail_bound = float(tail_bound)
        self.permute = perm_str

        if self.backend == "cpp":
            cpp_cde = _get_cpp_cde()
            self._impl = cpp_cde.NSFEstimator(
                self.param_dim,
                self.feature_dim,
                n_blocks=self.n_blocks,
                hidden_dims=list(hdims),
                context_units=self.context_units,
                n_bins=self.n_bins,
                tail_bound=self.tail_bound,
                permute=perm_str,
            )
        else:
            self._impl = _NumpyNSF(
                self.param_dim,
                self.feature_dim,
                n_blocks=self.n_blocks,
                hidden_dims=hdims,
                context_units=self.context_units,
                n_bins=self.n_bins,
                tail_bound=self.tail_bound,
                permute=perm_str,
            )


class AttnMAFEstimator(ConditionalDensityEstimator):
    """Self-attention set/sequence encoder + MAF conditional density estimator."""

    estimator_kind = "AttnMAF"

    def __init__(
        self,
        param_dim: int,
        seq_len: Optional[int] = None,
        token_dim: Optional[int] = None,
        d_model: int = 32,
        n_heads: int = 2,
        enc_blocks: Optional[int] = None,
        ffn_mult: int = 2,
        flow_blocks: Optional[int] = None,
        hidden_dims: Optional[Sequence[int]] = None,
        *,
        n_tokens: Optional[int] = None,
        enc_n_blocks: Optional[int] = None,
        n_flows: Optional[int] = None,
        hidden_units: Optional[int] = None,
        n_hidden_layers: Optional[int] = None,
        attn_type: Optional[str] = "softmax",
        attn_bias: Optional[np.ndarray] = None,
        alpha_limit: float = 7.0,
        permute: Optional[str] = "alternating",
        backend: str = "auto",
    ) -> None:
        sl = n_tokens if seq_len is None else seq_len
        if sl is None or token_dim is None:
            raise ValueError("seq_len (or n_tokens) and token_dim must be provided for AttnMAFEstimator.")
        self.seq_len = int(sl)
        self.token_dim = int(token_dim)
        if self.seq_len <= 0 or self.token_dim <= 0:
            raise ValueError("seq_len and token_dim must be positive.")

        super().__init__(param_dim, self.seq_len * self.token_dim, backend=backend)
        hdims = _resolve_hidden_dims(hidden_dims, hidden_units, n_hidden_layers)
        eb = enc_n_blocks if enc_blocks is None else enc_blocks
        self.enc_blocks = 2 if eb is None else int(eb)
        fb = n_flows if flow_blocks is None else flow_blocks
        self.flow_blocks = 4 if fb is None else int(fb)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.ffn_mult = int(ffn_mult)
        self.hidden_dims = hdims
        self.attn_type = _normalize_attn_type(attn_type)
        self.alpha_limit = float(alpha_limit)
        self.permute = _normalize_permute(permute)
        self.attn_bias = None if attn_bias is None else np.asarray(attn_bias, dtype=np.float64).copy()

        self._build_impl()

    def _build_impl(self) -> None:
        if self.backend == "cpp":
            cpp_cde = _get_cpp_cde()
            kwargs: Dict[str, Any] = dict(
                d_model=self.d_model,
                n_heads=self.n_heads,
                enc_blocks=self.enc_blocks,
                ffn_mult=self.ffn_mult,
                flow_blocks=self.flow_blocks,
                hidden_dims=list(self.hidden_dims),
                attn_type=self.attn_type,
                alpha_limit=self.alpha_limit,
                permute=self.permute,
            )
            if self.attn_bias is not None:
                kwargs["attn_bias"] = np.ascontiguousarray(self.attn_bias, dtype=np.float64)
            self._impl = cpp_cde.AttnMAFEstimator(
                self.param_dim, self.seq_len, self.token_dim, **kwargs
            )
        else:
            self._impl = _NumpyAttnMAF(
                self.param_dim,
                self.seq_len,
                self.token_dim,
                d_model=self.d_model,
                n_heads=self.n_heads,
                enc_blocks=self.enc_blocks,
                ffn_mult=self.ffn_mult,
                flow_blocks=self.flow_blocks,
                hidden_dims=self.hidden_dims,
                attn_type=self.attn_type,
                attn_bias=self.attn_bias,
                alpha_limit=self.alpha_limit,
                permute=self.permute,
            )

    def _validate_x_fit(self, x: Any, n_rows: int) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 2 and arr.shape == (n_rows, self.seq_len * self.token_dim):
            arr = arr.reshape(n_rows, self.seq_len, self.token_dim)
        elif arr.ndim != 3 or arr.shape != (n_rows, self.seq_len, self.token_dim):
            raise ValueError(
                f"Expected x shape ({n_rows}, {self.seq_len}, {self.token_dim}) "
                f"or ({n_rows}, {self.feature_dim}), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or Inf values.")
        return np.ascontiguousarray(arr)

    def _prepare_x_eval(self, x: Any, n_rows: int) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or Inf values.")
        if arr.ndim == 1:
            if arr.shape[0] != self.feature_dim:
                raise ValueError(
                    f"Expected 1D x length {self.feature_dim}, got {arr.shape}."
                )
            seq = arr.reshape(1, self.seq_len, self.token_dim)
            return np.ascontiguousarray(np.broadcast_to(seq, (n_rows, self.seq_len, self.token_dim))), True
        if arr.ndim == 2:
            if arr.shape == (self.seq_len, self.token_dim):
                seq = arr[None, :, :]
                return np.ascontiguousarray(np.broadcast_to(seq, (n_rows, self.seq_len, self.token_dim))), True
            if arr.shape[1] == self.feature_dim:
                if arr.shape[0] == 1 and n_rows > 1:
                    seq = arr.reshape(1, self.seq_len, self.token_dim)
                    return np.ascontiguousarray(np.broadcast_to(seq, (n_rows, self.seq_len, self.token_dim))), True
                if arr.shape[0] == n_rows:
                    return np.ascontiguousarray(arr.reshape(n_rows, self.seq_len, self.token_dim)), False
        if arr.ndim == 3 and arr.shape[1:] == (self.seq_len, self.token_dim):
            if arr.shape[0] == 1 and n_rows > 1:
                return np.ascontiguousarray(np.broadcast_to(arr, (n_rows, self.seq_len, self.token_dim))), True
            if arr.shape[0] == n_rows:
                return np.ascontiguousarray(arr), False
        raise ValueError(
            f"Incompatible x shape {arr.shape} for AttnMAFEstimator({self.seq_len}, {self.token_dim})."
        )

    def _prepare_x_sample(self, x: Any) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or Inf values.")
        if arr.ndim == 1 and arr.shape[0] == self.feature_dim:
            return np.ascontiguousarray(arr.reshape(1, self.seq_len, self.token_dim)), True
        if arr.ndim == 2:
            if arr.shape == (self.seq_len, self.token_dim):
                return np.ascontiguousarray(arr[None, :, :]), True
            if arr.shape[1] == self.feature_dim:
                return np.ascontiguousarray(arr.reshape(arr.shape[0], self.seq_len, self.token_dim)), False
        if arr.ndim == 3 and arr.shape[1:] == (self.seq_len, self.token_dim):
            return np.ascontiguousarray(arr), False
        raise ValueError(
            f"Incompatible x shape {arr.shape} for AttnMAFEstimator({self.seq_len}, {self.token_dim})."
        )

    def fit(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        *,
        config: Any = None,
        attn_bias: Optional[np.ndarray] = None,
        **train_kwargs: Any,
    ) -> "AttnMAFEstimator":
        th = self._validate_theta(theta)
        xf = self._validate_x_fit(x, th.shape[0])
        cfg = _parse_train_kwargs(config=config, **train_kwargs)
        if self.backend == "cpp":
            cpp_cde = _get_cpp_cde()
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            self._impl.fit(th, xf, _to_cpp_train_config(cpp_cde, cfg), attn_bias=ab)
        else:
            self._impl.fit(th, xf, cfg, attn_bias=attn_bias)
        if attn_bias is not None:
            self.attn_bias = np.asarray(attn_bias, dtype=np.float64).copy()
        return self

    def log_prob(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("AttnMAFEstimator: estimator is not trained.")
        th = self._validate_theta(theta)
        xe, _ = self._prepare_x_eval(x, th.shape[0])
        if self.backend == "cpp":
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            return np.asarray(
                self._impl.log_prob(th, xe, attn_bias=ab), dtype=np.float64
            )
        return np.asarray(self._impl.log_prob(th, xe, attn_bias=attn_bias), dtype=np.float64)

    def grad_log_prob_theta(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("AttnMAFEstimator: estimator is not trained.")
        th = self._validate_theta(theta)
        xe, _ = self._prepare_x_eval(x, th.shape[0])
        if self.backend == "cpp":
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            return np.asarray(
                self._impl.grad_log_prob_theta(th, xe, attn_bias=ab),
                dtype=np.float64,
            )
        return np.asarray(
            self._impl.grad_log_prob_theta(th, xe, attn_bias=attn_bias), dtype=np.float64
        )

    def sample(
        self,
        x: np.ndarray,
        n_samples: int = 1,
        seed: int = 0,
        attn_bias: Optional[np.ndarray] = None,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("AttnMAFEstimator: estimator is not trained.")
        n_samp = int(n_samples)
        if n_samp <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}.")
        actual_seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else int(seed)
        xs, is_single = self._prepare_x_sample(x)
        if self.backend == "cpp":
            x_pass = xs[0] if is_single else xs
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            return np.asarray(
                self._impl.sample(x_pass, n_samp, actual_seed, attn_bias=ab),
                dtype=np.float64,
            )
        out = self._impl.sample_batch(xs, n_samp, actual_seed, attn_bias=attn_bias)
        return np.asarray(out[0] if is_single else out, dtype=np.float64)


def _wrap_cpp_cde(cpp_impl: Any) -> ConditionalDensityEstimator:
    cpp_cde = _get_cpp_cde()
    if isinstance(cpp_impl, cpp_cde.MDNEstimator):
        obj = MDNEstimator.__new__(MDNEstimator)
        obj.param_dim = int(cpp_impl.param_dim)
        obj.feature_dim = int(cpp_impl.feature_dim)
        obj.backend = "cpp"
        obj._impl = cpp_impl
        return obj
    if isinstance(cpp_impl, cpp_cde.MAFEstimator):
        obj = MAFEstimator.__new__(MAFEstimator)
        obj.param_dim = int(cpp_impl.param_dim)
        obj.feature_dim = int(cpp_impl.feature_dim)
        obj.backend = "cpp"
        obj._impl = cpp_impl
        return obj
    if isinstance(cpp_impl, cpp_cde.NSFEstimator):
        obj = NSFEstimator.__new__(NSFEstimator)
        obj.param_dim = int(cpp_impl.param_dim)
        obj.feature_dim = int(cpp_impl.feature_dim)
        obj.backend = "cpp"
        obj._impl = cpp_impl
        return obj
    if isinstance(cpp_impl, cpp_cde.AttnMAFEstimator):
        obj = AttnMAFEstimator.__new__(AttnMAFEstimator)
        obj.seq_len = int(cpp_impl.seq_len)
        obj.token_dim = int(cpp_impl.token_dim)
        obj.param_dim = int(cpp_impl.param_dim)
        obj.feature_dim = obj.seq_len * obj.token_dim
        obj.n_heads = int(cpp_impl.n_heads)
        obj.attn_type = str(cpp_impl.attn_type).split(".")[-1].lower()
        obj.attn_bias = None
        obj.backend = "cpp"
        obj._impl = cpp_impl
        return obj
    raise TypeError(f"Unsupported C++ CDE instance: {type(cpp_impl)!r}.")


def _wrap_numpy_cde(np_impl: Any) -> ConditionalDensityEstimator:
    if isinstance(np_impl, _NumpyMDN):
        obj = MDNEstimator.__new__(MDNEstimator)
        obj.param_dim = np_impl.param_dim
        obj.feature_dim = np_impl.feature_dim
        obj.n_components = np_impl.n_components
        obj.hidden_dims = np_impl.hidden_dims
        obj.diag_floor = np_impl.diag_floor
        obj.log_diag_limit = np_impl.log_diag_limit
    elif isinstance(np_impl, _NumpyMAF):
        obj = MAFEstimator.__new__(MAFEstimator)
        obj.param_dim = np_impl.param_dim
        obj.feature_dim = np_impl.feature_dim
        obj.n_blocks = np_impl.n_blocks
        obj.hidden_dims = np_impl.hidden_dims
        obj.context_units = np_impl.context_units
        obj.alpha_limit = np_impl.alpha_limit
        obj.permute = np_impl.permute
    elif isinstance(np_impl, _NumpyNSF):
        obj = NSFEstimator.__new__(NSFEstimator)
        obj.param_dim = np_impl.param_dim
        obj.feature_dim = np_impl.feature_dim
        obj.n_blocks = np_impl.n_blocks
        obj.hidden_dims = np_impl.hidden_dims
        obj.context_units = np_impl.context_units
        obj.n_bins = np_impl.n_bins
        obj.tail_bound = np_impl.tail_bound
        obj.permute = np_impl.permute
    elif isinstance(np_impl, _NumpyAttnMAF):
        obj = AttnMAFEstimator.__new__(AttnMAFEstimator)
        obj.seq_len = np_impl.seq_len
        obj.token_dim = np_impl.token_dim
        obj.param_dim = np_impl.param_dim
        obj.feature_dim = np_impl.feature_dim
        obj.d_model = np_impl.d_model
        obj.n_heads = np_impl.n_heads
        obj.enc_blocks = np_impl.enc_blocks
        obj.ffn_mult = np_impl.ffn_mult
        obj.flow_blocks = np_impl.flow_blocks
        obj.hidden_dims = np_impl.hidden_dims
        obj.attn_type = np_impl.attn_type
        obj.alpha_limit = np_impl.alpha_limit
        obj.permute = np_impl.permute
        obj.attn_bias = None if np_impl.attn_bias_raw is None else np_impl.attn_bias_raw.copy()
    else:
        raise TypeError(f"Unsupported NumPy CDE instance: {type(np_impl)!r}.")
    obj.backend = "numpy"
    obj._impl = np_impl
    return obj


def estimator_from_bytes(
    blob: bytes,
    backend: str = "auto",
    expected_cls: Optional[Type[ConditionalDensityEstimator]] = None,
) -> ConditionalDensityEstimator:
    """Deserialize a ConditionalDensityEstimator from TVBC (C++) or TVBC_NP1 (NumPy) bytes."""
    raw = bytes(blob)
    b_req = str(backend or "auto").strip().lower()
    if b_req not in ("auto", "cpp", "numpy"):
        raise ValueError(f"Unsupported backend {backend!r}.")

    if raw.startswith(_NP_CDE_MAGIC):
        if b_req == "cpp":
            raise ValueError("TVBC_NP1 blobs were serialized with backend='numpy' and cannot load as backend='cpp'.")
        impl = _deserialize_numpy_cde(raw)
        wrapped = _wrap_numpy_cde(impl)
        if expected_cls is not None and expected_cls is not ConditionalDensityEstimator:
            if not isinstance(wrapped, expected_cls):
                raise TypeError(
                    f"Blob contains {type(wrapped).__name__}, expected {expected_cls.__name__}."
                )
        return wrapped

    if raw.startswith(_CPP_CDE_MAGIC):
        if b_req == "numpy":
            raise ValueError("TVBC blobs require backend='cpp' (or backend='auto' with _cpp available).")
        cpp_cde = _get_cpp_cde()
        if cpp_cde is None:
            raise RuntimeError("TVBC blob requires tvb.simulator.backend.cpp._cpp.cde, which is unavailable.")
        candidates = (
            [cpp_cde.MDNEstimator, cpp_cde.MAFEstimator, cpp_cde.NSFEstimator, cpp_cde.AttnMAFEstimator]
            if expected_cls in (None, ConditionalDensityEstimator)
            else [
                {
                    MDNEstimator: cpp_cde.MDNEstimator,
                    MAFEstimator: cpp_cde.MAFEstimator,
                    NSFEstimator: cpp_cde.NSFEstimator,
                    AttnMAFEstimator: cpp_cde.AttnMAFEstimator,
                }[expected_cls]
            ]
        )
        last_err: Optional[Exception] = None
        for cpp_cls in candidates:
            try:
                return _wrap_cpp_cde(cpp_cls.from_bytes(raw))
            except Exception as exc:
                last_err = exc
        raise ValueError(f"Failed to deserialize TVBC CDE blob: {last_err}")

    raise ValueError("Unrecognized CDE blob header; expected TVBC or TVBC_NP1.")
