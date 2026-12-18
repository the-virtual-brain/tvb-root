# -*- coding: utf-8 -*-
"""Training utilities for :class:`tvb.simulator.models.NeuralODE` neural mass models.

Provides two complementary, zero-JAX training stages backed directly by TVB's
C++17 analytical MLP VJP and bounded-memory ``AdjointRunner``:

1. **Stage 1 — Derivative / Vector-Field Matching** (:func:`fit_neural_ode_derivatives`):
   Matches ``NeuralODE(x, c, p)`` to target derivatives ``dx`` (either estimated
   from time series via :func:`estimate_time_derivatives` or evaluated from a
   teacher model) using GIL-free C++ ``neural_ode_deriv_loss_grad`` + ``CppAdamW``.
2. **Stage 2 — End-to-End ODE Trajectory Fine-Tuning** (:func:`fit_neural_ode_trajectories`):
   Integrates the ``NeuralODE`` through TVB's C++ ODE integrator (``Heun``,
   ``RK4``, or ``Euler``) across a vectorized batch of trajectories (mapped onto
   a single uncoupled ``n_nodes = B`` subnet) and backpropagates through the
   ODE steps via ``AdjointRunner`` with optional curriculum horizons.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import functools
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize as sp_optimize

from ._ext import _cpp
from .result import FitResult
from tvb.simulator.models.neural_ode import NeuralODE

_MODEL_WEIGHTS_KEY = "model.weights"

_DERIV_OPTION_DEFAULTS: Dict[str, Any] = {
    "local_coupling": None,
    "batch_size": None,
    "weight_decay": 1e-4,
    "l2_reg": 0.0,
    "max_grad_norm": 10.0,
    "warmup_steps": 50,
    "seed": 42,
    "callback": None,
}

_TRAJ_OPTION_DEFAULTS: Dict[str, Any] = {
    "svar_weights": None,
    "weight_decay": 1e-4,
    "l2_reg": 0.0,
    "max_grad_norm": 5.0,
    "warmup_steps": 10,
    "segment_length": 64,
    "polish_lbfgs": False,
    "lbfgs_maxiter": 40,
    "update_model": True,
    "callback": None,
}

_WB_OPTION_DEFAULTS: Dict[str, Any] = {
    "subnet_name": None,
    "weights_path": None,
    "anchor_weight": 1e-3,
    "priors": (),
    "weight_decay": 0.0,
    "max_grad_norm": 2.0,
    "lbfgs_maxiter": 30,
    "callback": None,
}


@dataclass
class _AdamConfig:
    weight_decay: float
    max_grad_norm: float
    warmup_steps: int
    callback: Optional[Callable[[int, float, np.ndarray], None]] = None


@dataclass
class _DerivEvalCtx:
    spec: Any
    x_f: np.ndarray
    y_f: np.ndarray
    c_f: Optional[np.ndarray]
    p_f: Optional[np.ndarray]
    lc_f: Optional[np.ndarray]
    sw_f: Optional[np.ndarray]
    l2_reg: float
    history_loss: List[float]
    history_gnorm: List[float]


@dataclass
class _RolloutEvalCtx:
    net: Any
    plan: Any
    x0: np.ndarray
    tgt_steps: np.ndarray
    loss_mode: str
    w_sv: Optional[np.ndarray]
    l2_reg: float
    segment_length: int
    history_loss: List[float]
    history_gnorm: List[float]


def _extract_options(
    fn_name: str,
    options: Dict[str, Any],
    defaults: Mapping[str, Any],
    *,
    allow_extra: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    resolved = dict(defaults)
    extra: Dict[str, Any] = {}
    for key, val in options.items():
        if key in defaults:
            resolved[key] = val
        elif allow_extra:
            extra[key] = val
        else:
            raise TypeError(f"{fn_name}() got an unexpected keyword argument {key!r}")
    return resolved, extra


def estimate_time_derivatives(
    states: np.ndarray, dt: float, *, order: int = 4
) -> np.ndarray:
    """Estimate ``dx/dt`` along ``axis=0`` from uniformly sampled time series.

    Parameters
    ----------
    states : ndarray, shape ``(T, ...)``
        State time series sampled at uniform step ``dt``.
    dt : float
        Sampling interval (in ms).
    order : {2, 4}, optional
        Interior central finite-difference accuracy order (default ``4``).
    """
    x = np.asarray(states, dtype=np.float64)
    if x.ndim < 1 or x.shape[0] < 2:
        raise ValueError(f"states must have T >= 2 along axis 0, got shape {x.shape}")
    h = float(dt)
    if not (np.isfinite(h) and h > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt!r}")
    n_time = x.shape[0]
    if order not in (2, 4):
        raise ValueError(f"order must be 2 or 4, got {order!r}")
    if order == 2 or n_time < 5:
        return np.gradient(x, h, axis=0, edge_order=2 if n_time >= 3 else 1)

    dx = np.empty_like(x)
    # 4th-order central stencil on interior [2 .. n_time-3]
    dx[2:-2] = (-x[4:] + 8.0 * x[3:-1] - 8.0 * x[1:-3] + x[:-4]) / (12.0 * h)
    # 2nd-order central at indices 1 and n_time-2
    dx[1] = (x[2] - x[0]) / (2.0 * h)
    dx[-2] = (x[-1] - x[-3]) / (2.0 * h)
    # 2nd-order one-sided at boundaries 0 and n_time-1
    dx[0] = (-3.0 * x[0] + 4.0 * x[1] - x[2]) / (2.0 * h)
    dx[-1] = (3.0 * x[-1] - 4.0 * x[-2] + x[-3]) / (2.0 * h)
    return dx


def _flatten_state_deriv_pair(
    states: np.ndarray, derivatives: np.ndarray, n_svar: int
) -> Tuple[np.ndarray, np.ndarray, int, int, bool]:
    x_arr = np.asarray(states, dtype=np.float32)
    y_arr = np.asarray(derivatives, dtype=np.float32)
    if x_arr.shape != y_arr.shape:
        raise ValueError(
            f"states shape {x_arr.shape} must match derivatives shape {y_arr.shape}"
        )
    if x_arr.ndim == 2:
        if x_arr.shape[1] != n_svar:
            raise ValueError(
                f"2D states must have shape (N, n_svar={n_svar}), got {x_arr.shape}"
            )
        return (
            np.ascontiguousarray(x_arr, dtype=np.float32),
            np.ascontiguousarray(y_arr, dtype=np.float32),
            x_arr.shape[0],
            1,
            False,
        )
    if x_arr.ndim not in (3, 4):
        raise ValueError(
            f"states must be 2D (N, n_svar) or 3D/4D (T, n_svar, B[, M]), got shape {x_arr.shape}"
        )
    if x_arr.shape[1] != n_svar:
        raise ValueError(
            f"Time-series states must have shape (T, n_svar={n_svar}, B[, M]), got {x_arr.shape}"
        )
    n_time = int(x_arr.shape[0])
    n_batch = int(np.prod(x_arr.shape[2:]))
    n_samples = n_time * n_batch
    x_flat = np.ascontiguousarray(
        np.moveaxis(x_arr, 1, -1).reshape(n_samples, n_svar), dtype=np.float32
    )
    y_flat = np.ascontiguousarray(
        np.moveaxis(y_arr, 1, -1).reshape(n_samples, n_svar), dtype=np.float32
    )
    return x_flat, y_flat, n_time, n_batch, True


def _align_ts_aux(
    arr: np.ndarray, dim: int, n_time: int, n_batch: int
) -> Optional[np.ndarray]:
    n_samples = n_time * n_batch
    if arr.ndim == 2 and arr.shape == (n_batch, dim):
        return np.ascontiguousarray(
            np.broadcast_to(arr[np.newaxis, :, :], (n_time, n_batch, dim)).reshape(n_samples, dim),
            dtype=np.float32,
        )
    if arr.ndim == 2 and arr.shape == (dim, n_batch):
        return np.ascontiguousarray(
            np.broadcast_to(arr.T[np.newaxis, :, :], (n_time, n_batch, dim)).reshape(n_samples, dim),
            dtype=np.float32,
        )
    if arr.ndim in (3, 4) and arr.shape[0] == n_time and arr.shape[1] == dim:
        if int(np.prod(arr.shape[2:])) == n_batch:
            return np.ascontiguousarray(
                np.moveaxis(arr, 1, -1).reshape(n_samples, dim), dtype=np.float32
            )
    return None


def _align_deriv_aux_input(
    arr_in: Optional[np.ndarray],
    dim: int,
    label: str,
    n_time: int,
    n_batch: int,
    is_ts: bool,
) -> Optional[np.ndarray]:
    if dim == 0 or arr_in is None:
        return None
    n_samples = n_time * n_batch
    arr = np.asarray(arr_in, dtype=np.float32)
    if arr.ndim == 1 and arr.size == dim:
        return np.ascontiguousarray(
            np.broadcast_to(arr[np.newaxis, :], (n_samples, dim)), dtype=np.float32
        )
    if arr.ndim == 2 and arr.shape == (n_samples, dim):
        return np.ascontiguousarray(arr, dtype=np.float32)
    if is_ts:
        aligned = _align_ts_aux(arr, dim, n_time, n_batch)
        if aligned is not None:
            return aligned
    raise ValueError(
        f"Cannot align {label} of shape {arr.shape} to N={n_samples} samples with dim={dim}"
    )


def _flatten_sample_weights(
    sample_weights: Optional[np.ndarray],
    n_time: int,
    n_batch: int,
    is_ts: bool,
) -> Optional[np.ndarray]:
    if sample_weights is None:
        return None
    n_samples = n_time * n_batch
    sw = np.asarray(sample_weights, dtype=np.float32)
    if sw.size == n_samples:
        return np.ascontiguousarray(sw.ravel(), dtype=np.float32)
    if is_ts and sw.ndim == 1 and sw.size == n_time:
        return np.ascontiguousarray(
            np.broadcast_to(sw[:, np.newaxis], (n_time, n_batch)).ravel(),
            dtype=np.float32,
        )
    raise ValueError(
        f"sample_weights size ({sw.size}) incompatible with N={n_samples}"
    )


def _flatten_deriv_samples(
    model: NeuralODE,
    states: np.ndarray,
    derivatives: np.ndarray,
    coupling: Optional[np.ndarray],
    params: Optional[np.ndarray],
    local_coupling: Optional[np.ndarray],
    sample_weights: Optional[np.ndarray],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """Normalize ``(N, n_svar)`` or ``(T, n_svar, B[, M])`` inputs to ``(N, dim)`` float32."""
    x_flat, y_flat, n_time, n_batch, is_ts = _flatten_state_deriv_pair(
        states, derivatives, int(model.nvar)
    )
    c_flat = _align_deriv_aux_input(
        coupling, int(model.n_cvar), "coupling", n_time, n_batch, is_ts
    )
    lc_flat = _align_deriv_aux_input(
        local_coupling, int(model.n_lc_channels), "local_coupling", n_time, n_batch, is_ts
    )
    if int(model.n_parm) > 0:
        n_param_rows = n_batch if is_ts else n_time
        if params is None:
            params = model.pack_conditioning_params(n_param_rows)
        elif isinstance(params, Mapping):
            params = _pack_neural_ode_mapping_params(model, params, n_param_rows)
    p_flat = _align_deriv_aux_input(
        params, int(model.n_parm), "params", n_time, n_batch, is_ts
    )
    sw_flat = _flatten_sample_weights(sample_weights, n_time, n_batch, is_ts)
    return x_flat, y_flat, c_flat, p_flat, lc_flat, sw_flat


def _snapshot_normalization(model: NeuralODE) -> Tuple[Optional[np.ndarray], ...]:
    return (
        None if model.in_mean is None else model.in_mean.copy(),
        None if model.in_inv_std is None else model.in_inv_std.copy(),
        None if model.out_scale is None else model.out_scale.copy(),
        None if model.out_bias is None else model.out_bias.copy(),
    )


def _restore_normalization(
    model: NeuralODE, saved_norm: Tuple[Optional[np.ndarray], ...]
) -> None:
    model.in_mean, model.in_inv_std, model.out_scale, model.out_bias = saved_norm


def _select_or_zeros(arr: Optional[np.ndarray], n_samples: int, dim: int) -> np.ndarray:
    return arr if arr is not None else np.zeros((n_samples, dim), dtype=np.float32)


def _compute_and_apply_deriv_norm(
    model: NeuralODE,
    x_f: np.ndarray,
    y_f: np.ndarray,
    c_f: Optional[np.ndarray],
    p_f: Optional[np.ndarray],
    lc_f: Optional[np.ndarray],
) -> Dict[str, np.ndarray]:
    n_samples = int(x_f.shape[0])
    in_parts = [x_f]
    if model.n_cvar > 0:
        in_parts.append(_select_or_zeros(c_f, n_samples, model.n_cvar))
    if model.n_lc_channels > 0:
        in_parts.append(_select_or_zeros(lc_f, n_samples, model.n_lc_channels))
    if model.n_parm > 0:
        in_parts.append(_select_or_zeros(p_f, n_samples, model.n_parm))
    u_all = np.concatenate(in_parts, axis=1).astype(np.float64)
    in_mean = np.mean(u_all, axis=0)
    in_std = np.maximum(np.std(u_all, axis=0), 1e-3)
    y_f64 = y_f.astype(np.float64)
    out_bias = np.mean(y_f64, axis=0)
    out_scale = np.maximum(np.std(y_f64, axis=0), 1e-3)
    model.set_normalization(
        in_mean=in_mean, in_std=in_std, out_scale=out_scale, out_bias=out_bias
    )
    return {
        "in_mean": model.in_mean.copy(),
        "in_inv_std": model.in_inv_std.copy(),
        "out_scale": model.out_scale.copy(),
        "out_bias": model.out_bias.copy(),
    }


def _slice_deriv_batch(
    ctx: _DerivEvalCtx, idx: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if idx is None:
        return ctx.x_f, ctx.y_f, ctx.c_f, ctx.p_f, ctx.lc_f, ctx.sw_f
    return (
        np.ascontiguousarray(ctx.x_f[idx], dtype=np.float32),
        np.ascontiguousarray(ctx.y_f[idx], dtype=np.float32),
        np.ascontiguousarray(ctx.c_f[idx], dtype=np.float32) if ctx.c_f is not None else None,
        np.ascontiguousarray(ctx.p_f[idx], dtype=np.float32) if ctx.p_f is not None else None,
        np.ascontiguousarray(ctx.lc_f[idx], dtype=np.float32) if ctx.lc_f is not None else None,
        np.ascontiguousarray(ctx.sw_f[idx], dtype=np.float32) if ctx.sw_f is not None else None,
    )


def _eval_deriv_batch(
    ctx: _DerivEvalCtx, w_vec: np.ndarray, idx: Optional[np.ndarray] = None
) -> Tuple[float, np.ndarray]:
    xb, yb, cb, pb, lcb, swb = _slice_deriv_batch(ctx, idx)
    lv, gw = _cpp.fit.neural_ode_deriv_loss_grad(
        ctx.spec,
        np.ascontiguousarray(w_vec, dtype=np.float32),
        xb,
        yb,
        c=cb,
        params=pb,
        lc=lcb,
        sample_weights=swb,
        l2_reg=float(ctx.l2_reg),
    )
    return float(lv), np.ascontiguousarray(gw, dtype=np.float64)


def _deriv_lbfgs_step(
    ctx: _DerivEvalCtx, w_vec: np.ndarray
) -> Tuple[float, np.ndarray]:
    lv_f, gv = _eval_deriv_batch(ctx, w_vec, None)
    ctx.history_loss.append(lv_f)
    ctx.history_gnorm.append(float(np.linalg.norm(gv)))
    return lv_f, gv


def _resolve_minibatch_size(
    n_samples: int, batch_size: Optional[int]
) -> Tuple[bool, int]:
    if batch_size is not None and 0 < int(batch_size) < n_samples:
        return True, int(batch_size)
    return False, n_samples


def _track_best_full_batch(
    best_loss: float,
    best_w: np.ndarray,
    loss_f: float,
    w_cur: np.ndarray,
    use_mb: bool,
) -> Tuple[float, np.ndarray]:
    if not use_mb and np.isfinite(loss_f) and loss_f < best_loss:
        return loss_f, w_cur.copy()
    return best_loss, best_w


def _run_deriv_adamw(
    ctx: _DerivEvalCtx,
    w0: np.ndarray,
    *,
    lr: float,
    n_steps: int,
    batch_size: Optional[int],
    seed: int,
    opt_cfg: _AdamConfig,
) -> Tuple[float, np.ndarray]:
    n_samples = int(ctx.x_f.shape[0])
    use_mb, bsz = _resolve_minibatch_size(n_samples, batch_size)
    rng = np.random.default_rng(int(seed))
    opt = _cpp.fit.CppAdamW(
        w0,
        lr=float(lr),
        weight_decay=float(opt_cfg.weight_decay),
        max_grad_norm=float(opt_cfg.max_grad_norm),
        warmup_steps=int(opt_cfg.warmup_steps),
        total_steps=int(max(1, n_steps)),
    )

    best_loss = float("inf")
    best_w = w0.copy()
    for step_i in range(int(n_steps)):
        w_cur = np.asarray(opt.params, dtype=np.float64)
        idx = rng.integers(0, n_samples, size=bsz) if use_mb else None
        loss_f, grad_w = _eval_deriv_batch(ctx, w_cur, idx)
        ctx.history_loss.append(loss_f)
        best_loss, best_w = _track_best_full_batch(
            best_loss, best_w, loss_f, w_cur, use_mb
        )
        if opt_cfg.callback is not None:
            opt_cfg.callback(step_i, loss_f, w_cur)
        if not np.all(np.isfinite(grad_w)):
            ctx.history_gnorm.append(float("nan"))
            break
        gnorm, _ = opt.step(grad_w)
        ctx.history_gnorm.append(float(gnorm))

    w_post = np.asarray(opt.params, dtype=np.float64).copy()
    full_loss_post, _ = _eval_deriv_batch(ctx, w_post, None)
    if use_mb or full_loss_post <= best_loss:
        best_loss = full_loss_post
        best_w = w_post
    return best_loss, best_w


def _polish_deriv_lbfgs(
    ctx: _DerivEvalCtx, best_loss: float, best_w: np.ndarray, maxiter: int
) -> Tuple[float, np.ndarray]:
    if int(maxiter) <= 0:
        return best_loss, best_w
    res = sp_optimize.minimize(
        functools.partial(_deriv_lbfgs_step, ctx),
        best_w,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-9},
    )
    w_cand = np.asarray(res.x, dtype=np.float64)
    cand_loss, _ = _eval_deriv_batch(ctx, w_cand, None)
    if np.isfinite(cand_loss) and cand_loss < best_loss:
        return cand_loss, w_cand
    return best_loss, best_w


def fit_neural_ode_derivatives(
    model: NeuralODE,
    states: np.ndarray,
    derivatives: np.ndarray,
    *,
    coupling: Optional[np.ndarray] = None,
    params: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
    auto_normalize: bool = True,
    lr: float = 1e-2,
    n_steps: int = 1000,
    polish_lbfgs: bool = False,
    lbfgs_maxiter: int = 100,
    update_model: bool = True,
    **options: Any,
) -> FitResult:
    """Stage-1 vector-field fitting: match ``NeuralODE(x, c, p)`` to target ``dx``.

    Runs GIL-free C++ ``neural_ode_deriv_loss_grad`` paired with ``CppAdamW``
    (and optional SciPy ``L-BFGS-B`` polish). When ``auto_normalize=True``,
    computes fixed affine input/output standardization from the training set
    and stores it on ``model``.

    Additional optional keyword arguments: ``local_coupling=None``,
    ``batch_size=None``, ``weight_decay=1e-4``, ``l2_reg=0.0``,
    ``max_grad_norm=10.0``, ``warmup_steps=50``, ``seed=42``,
    ``callback=None``.
    """
    opts, _ = _extract_options(
        "fit_neural_ode_derivatives", options, _DERIV_OPTION_DEFAULTS
    )
    t0 = time.perf_counter()
    x_f, y_f, c_f, p_f, lc_f, sw_f = _flatten_deriv_samples(
        model,
        states,
        derivatives,
        coupling,
        params,
        opts["local_coupling"],
        sample_weights,
    )

    saved_norm = _snapshot_normalization(model)
    computed_norm: Optional[Dict[str, np.ndarray]] = None
    if auto_normalize:
        computed_norm = _compute_and_apply_deriv_norm(model, x_f, y_f, c_f, p_f, lc_f)

    spec = model.to_neural_ode_spec()
    if auto_normalize and not update_model:
        _restore_normalization(model, saved_norm)

    ctx = _DerivEvalCtx(
        spec=spec,
        x_f=x_f,
        y_f=y_f,
        c_f=c_f,
        p_f=p_f,
        lc_f=lc_f,
        sw_f=sw_f,
        l2_reg=float(opts["l2_reg"]),
        history_loss=[],
        history_gnorm=[],
    )
    w0 = np.ascontiguousarray(model.weights, dtype=np.float64).copy()
    adam_cfg = _AdamConfig(
        weight_decay=float(opts["weight_decay"]),
        max_grad_norm=float(opts["max_grad_norm"]),
        warmup_steps=int(opts["warmup_steps"]),
        callback=opts["callback"],
    )
    best_loss, best_w = _run_deriv_adamw(
        ctx,
        w0,
        lr=float(lr),
        n_steps=int(n_steps),
        batch_size=opts["batch_size"],
        seed=int(opts["seed"]),
        opt_cfg=adam_cfg,
    )
    if polish_lbfgs:
        best_loss, best_w = _polish_deriv_lbfgs(
            ctx, best_loss, best_w, int(lbfgs_maxiter)
        )
    if update_model:
        model.set_weights(best_w.astype(np.float32))

    elapsed = time.perf_counter() - t0
    return FitResult(
        params={_MODEL_WEIGHTS_KEY: best_w.copy()},
        theta=best_w.copy(),
        z=best_w.copy(),
        loss=float(best_loss),
        data_loss=float(best_loss),
        prior_loss=0.0,
        success=bool(np.isfinite(best_loss)),
        n_iter=len(ctx.history_loss),
        message="fit_neural_ode_derivatives completed",
        history_loss=ctx.history_loss,
        history_grad_norm=ctx.history_gnorm,
        outputs=[],
        elapsed_seconds=elapsed,
        extra=({"normalization": computed_norm} if computed_norm is not None else {}),
    )


def _resolve_integrator_kind(integrator: Any):
    ir = _cpp.ir
    if isinstance(integrator, ir.IntegratorKind):
        return integrator
    if isinstance(integrator, str):
        key = integrator.lower().strip()
        mapping = {
            "euler": ir.IntegratorKind.Euler,
            "heun": ir.IntegratorKind.Heun,
            "rk4": ir.IntegratorKind.RK4,
        }
        if key in mapping:
            return mapping[key]
        raise ValueError(
            f"Unsupported integrator {integrator!r}; expected 'euler', 'heun', 'rk4', or IntegratorKind"
        )
    from tvb.simulator.backend.cpp.ir_adapters import _lower_integrator

    return _lower_integrator(integrator)


def make_horizon_curriculum(
    total_steps: int,
    *,
    initial: int = 5,
    factor: float = 2.0,
) -> Tuple[int, ...]:
    """Build a geometric growing-horizon schedule ``(h_0, h_1, ..., total_steps)``.

    Starts with short rollouts (``initial`` steps) from initial conditions and
    multiplies the horizon by ``factor`` until reaching ``total_steps``.
    """
    t_steps = int(total_steps)
    if t_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps!r}")
    if float(factor) <= 1.0:
        raise ValueError(f"factor must be > 1.0, got {factor!r}")
    h = max(1, min(t_steps, int(initial)))
    seq: List[int] = [h]
    while seq[-1] < t_steps:
        nxt = min(t_steps, max(seq[-1] + 1, int(round(seq[-1] * float(factor)))))
        # Avoid tiny final tail stage (< 15% jump) by jumping straight to t_steps
        if nxt < t_steps and (t_steps - nxt) <= max(2, int(0.15 * nxt)):
            nxt = t_steps
        seq.append(nxt)
    return tuple(seq)


def _extract_sv_bounds(model: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract float32 ``(sv_lo, sv_hi)`` arrays from ``model.state_variable_boundaries``."""
    bounds = getattr(model, "state_variable_boundaries", None)
    if not (isinstance(bounds, dict) and bounds):
        return None, None
    sv_lo = np.full(int(model.nvar), np.nan, dtype=np.float32)
    sv_hi = np.full(int(model.nvar), np.nan, dtype=np.float32)
    svars = list(model.state_variables)
    for sv_name, bvals in bounds.items():
        if sv_name not in svars:
            continue
        idx = svars.index(sv_name)
        lo_v, hi_v = bvals[0], bvals[1]
        if lo_v is not None and np.isfinite(lo_v) and lo_v > -1e30:
            sv_lo[idx] = float(lo_v)
        if hi_v is not None and np.isfinite(hi_v) and hi_v < 1e30:
            sv_hi[idx] = float(hi_v)
    if np.any(np.isfinite(sv_lo)) or np.any(np.isfinite(sv_hi)):
        return sv_lo, sv_hi
    return None, None


def _make_discrete_coupling_stim(
    cv: int, spatial_weights: np.ndarray, temporal: np.ndarray
) -> Any:
    ir = _cpp.ir
    st = ir.StimSpec()
    st.target = ir.StimTarget.CouplingSlot
    st.target_indices = [cv]
    st.spatial_weights = np.ascontiguousarray(spatial_weights, dtype=np.float32)
    st.use_analytic_temporal = False
    st.discrete_step_offset = 1
    st.discrete_temporal = np.ascontiguousarray(temporal, dtype=np.float32)
    return st


def _coerce_time_varying_coupling(
    c_arr: np.ndarray,
    n_cvar: int,
    n_batch: int,
    n_steps_hint: Optional[int],
    allow_partial_channels: bool,
) -> np.ndarray:
    if c_arr.ndim == 4:
        if c_arr.shape[3] != 1:
            raise ValueError(
                f"4D time-varying coupling must have trailing mode dim 1, got {c_arr.shape}"
            )
        c_ts = c_arr[:, :, :, 0]
    else:
        c_ts = c_arr
    n_ch = int(c_ts.shape[1])
    valid_ch = (1 <= n_ch <= n_cvar) if allow_partial_channels else (n_ch == n_cvar)
    if not valid_ch or int(c_ts.shape[2]) != n_batch:
        raise ValueError(
            f"Time-varying coupling must have shape (T, {n_cvar}, {n_batch}[, 1]), "
            f"got {c_arr.shape}"
        )
    if n_steps_hint is not None and int(c_ts.shape[0]) < int(n_steps_hint):
        raise ValueError(
            f"Time-varying coupling length ({c_ts.shape[0]}) < n_steps ({n_steps_hint})"
        )
    return c_ts


def _emit_channel_discrete_stims(
    c_cv: np.ndarray, cv: int, n_batch: int, stims: List[Any]
) -> None:
    if np.count_nonzero(c_cv) == 0:
        return
    if n_batch == 1 or np.allclose(c_cv, c_cv[:, :1], rtol=0.0, atol=0.0):
        stims.append(
            _make_discrete_coupling_stim(cv, np.ones(n_batch, dtype=np.float32), c_cv[:, 0])
        )
        return
    for b_i in range(n_batch):
        col_t = np.ascontiguousarray(c_cv[:, b_i], dtype=np.float32)
        if np.count_nonzero(col_t) == 0:
            continue
        sw_vec = np.zeros(n_batch, dtype=np.float32)
        sw_vec[b_i] = 1.0
        stims.append(_make_discrete_coupling_stim(cv, sw_vec, col_t))


def _build_time_varying_coupling_stims(
    c_arr: np.ndarray,
    n_cvar: int,
    n_batch: int,
    n_steps_hint: Optional[int],
    allow_partial_channels: bool,
) -> List[Any]:
    c_ts = _coerce_time_varying_coupling(
        c_arr, n_cvar, n_batch, n_steps_hint, allow_partial_channels
    )
    stims: List[Any] = []
    for cv in range(int(c_ts.shape[1])):
        c_cv = np.ascontiguousarray(c_ts[:, cv, :], dtype=np.float32)
        _emit_channel_discrete_stims(c_cv, cv, n_batch, stims)
    return stims


def _coerce_1d_coupling(
    c_arr: np.ndarray, n_cvar: int, n_batch: int, allow_partial_channels: bool
) -> np.ndarray:
    if allow_partial_channels and c_arr.size == n_batch:
        return c_arr[:, np.newaxis]
    if c_arr.size == n_cvar:
        return np.broadcast_to(c_arr[np.newaxis, :], (n_batch, n_cvar))
    if allow_partial_channels and c_arr.size == 1:
        return np.broadcast_to(c_arr[np.newaxis, :], (n_batch, 1))
    raise ValueError(
        f"1D coupling must have length {n_batch} or {n_cvar}, got shape {c_arr.shape}"
    )


def _coerce_2d_coupling(
    c_arr: np.ndarray, n_cvar: int, n_batch: int, allow_partial_channels: bool
) -> np.ndarray:
    r0, r1 = int(c_arr.shape[0]), int(c_arr.shape[1])
    min_ch = 1 if allow_partial_channels else n_cvar
    if r0 == n_batch and min_ch <= r1 <= n_cvar:
        return c_arr
    if r1 == n_batch and min_ch <= r0 <= n_cvar:
        return c_arr.T
    raise ValueError(
        f"coupling must have shape ({n_batch}, {n_cvar}), ({n_cvar}, {n_batch}), "
        f"({n_cvar},), or (T, {n_cvar}, {n_batch}[, 1]), got {c_arr.shape}"
    )


def _coerce_constant_coupling_matrix(
    c_arr: np.ndarray, n_cvar: int, n_batch: int, allow_partial_channels: bool
) -> np.ndarray:
    if c_arr.ndim == 0:
        if allow_partial_channels or n_cvar == 1:
            return np.full((n_batch, 1), float(c_arr), dtype=np.float32)
        raise ValueError(f"Scalar coupling requires n_cvar=1 (model has n_cvar={n_cvar})")
    if c_arr.ndim == 1:
        return _coerce_1d_coupling(c_arr, n_cvar, n_batch, allow_partial_channels)
    if c_arr.ndim == 2:
        return _coerce_2d_coupling(c_arr, n_cvar, n_batch, allow_partial_channels)
    raise ValueError(f"Unsupported coupling ndim={c_arr.ndim} (shape {c_arr.shape})")


def _build_constant_coupling_stims(c_mat: np.ndarray, dt: float) -> List[Any]:
    ir = _cpp.ir
    const_eq = ir.EquationSpec(ir.EquationKind.Linear, [0.0, 1.0])
    stims: List[Any] = []
    for cv in range(int(c_mat.shape[1])):
        col = np.ascontiguousarray(c_mat[:, cv], dtype=np.float32)
        if np.count_nonzero(col) > 0:
            st = ir.StimSpec()
            st.target = ir.StimTarget.CouplingSlot
            st.target_indices = [cv]
            st.spatial_weights = col
            st.use_analytic_temporal = True
            st.temporal_eq = const_eq
            st.stim_dt = float(dt)
            st.stim_t0 = 0.0
            stims.append(st)
    return stims


def _build_coupling_stimuli(
    coupling: Optional[np.ndarray],
    n_cvar: int,
    n_batch: int,
    dt: float,
    *,
    n_steps_hint: Optional[int] = None,
    allow_partial_channels: bool = False,
) -> List[Any]:
    """Build C++ IR ``StimSpec`` list driving coupling slots for an uncoupled batch."""
    if coupling is None:
        return []
    c_arr = np.asarray(coupling, dtype=np.float32)
    if n_cvar <= 0:
        if c_arr.size > 0 and np.count_nonzero(c_arr) > 0:
            raise ValueError(
                f"coupling was provided with shape {c_arr.shape}, but model has n_cvar=0"
            )
        return []
    if c_arr.ndim in (3, 4):
        return _build_time_varying_coupling_stims(
            c_arr, n_cvar, n_batch, n_steps_hint, allow_partial_channels
        )
    c_mat = _coerce_constant_coupling_matrix(
        c_arr, n_cvar, n_batch, allow_partial_channels
    )
    return _build_constant_coupling_stims(c_mat, dt)


def _compile_single_subnet_raw_network(sn: Any, dt: float) -> Tuple[Any, Any]:
    ir = _cpp.ir
    ns = ir.NetworkSpec()
    ns.profile = ir.ScientificProfile.UnifiedV2
    ns.coupling_schedule = ir.CouplingStageMode.OncePerStep
    ns.subnets = [sn]

    ms = ir.MonitorSpec()
    ms.kind = ir.MonitorKind.Raw
    ms.scope = ir.MonitorScope.Global
    ms.subnet_idx = 0
    ms.period = float(dt)

    net = ir.compile_network(ns)
    plan = ir.plan_monitors(net, [ms])
    return net, plan


def _validate_empty_neural_ode_params(params: Any) -> None:
    if params is None:
        return
    if isinstance(params, Mapping):
        if params:
            raise ValueError(
                f"Unknown NeuralODE conditioning parameter(s) {sorted(params.keys())}; "
                "model has no conditioning parameters (n_parm=0)"
            )
        return
    p_chk = np.asarray(params)
    if p_chk.size > 0:
        raise ValueError(
            f"params was provided with shape {p_chk.shape}, but NeuralODE has n_parm=0"
        )


def _pack_neural_ode_mapping_params(
    model: NeuralODE, params: Mapping[str, Any], n_batch: int
) -> np.ndarray:
    unknown = [k for k in params if k not in model.param_names]
    if unknown:
        raise ValueError(
            f"Unknown NeuralODE conditioning parameter(s) {unknown}; "
            f"available: {model.param_names}"
        )
    p_mat = model.pack_conditioning_params(n_batch).copy()
    for j, pname in enumerate(model.param_names):
        if pname not in params:
            continue
        val = np.asarray(params[pname], dtype=np.float32).ravel()
        if not np.all(np.isfinite(val)):
            raise ValueError(f"Parameter '{pname}' must contain only finite values")
        if val.size == 1:
            p_mat[:, j] = val[0]
        elif val.size == n_batch:
            p_mat[:, j] = val
        else:
            raise ValueError(
                f"Parameter '{pname}' must have length 1 or {n_batch}, got {val.size}"
            )
    return p_mat


def _pack_neural_ode_array_params(
    model: NeuralODE, params: Any, n_batch: int
) -> np.ndarray:
    p_arr = np.asarray(params, dtype=np.float32)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("params must contain only finite values")
    if p_arr.ndim == 1 and model.n_parm == 1 and p_arr.size == n_batch:
        return p_arr[:, np.newaxis]
    if p_arr.ndim == 1 and p_arr.size == model.n_parm:
        return np.broadcast_to(p_arr[np.newaxis, :], (n_batch, model.n_parm))
    if p_arr.shape == (n_batch, model.n_parm):
        return p_arr
    raise ValueError(
        f"params must have shape ({n_batch}, {model.n_parm}) or ({model.n_parm},), got {p_arr.shape}"
    )


def _resolve_neural_ode_batch_params(
    model: NeuralODE, params: Any, n_batch: int
) -> Optional[np.ndarray]:
    if model.n_parm == 0:
        _validate_empty_neural_ode_params(params)
        return None
    if params is None:
        p_mat = model.pack_conditioning_params(n_batch)
    elif isinstance(params, Mapping):
        p_mat = _pack_neural_ode_mapping_params(model, params, n_batch)
    else:
        p_mat = _pack_neural_ode_array_params(model, params, n_batch)
    return np.ascontiguousarray(p_mat, dtype=np.float32).ravel()


def _build_batch_ode_network(
    model: NeuralODE,
    n_batch: int,
    dt: float,
    integrator_kind: Any,
    coupling: Optional[np.ndarray],
    params: Optional[Any],
    *,
    n_steps_hint: Optional[int] = None,
    allow_partial_channels: bool = False,
):
    """Build an uncoupled ``n_nodes = n_batch`` C++ IR network for vectorized ODE execution."""
    ir = _cpp.ir
    sn = ir.SubnetSpec()
    sn.name = "node"
    sn.model_name = "NeuralODE"
    sn.model_id = 13
    sn.n_nodes = int(n_batch)
    sn.n_modes = 1
    sn.dt = float(dt)
    sn.integrator = integrator_kind
    sn.neural_ode = model.to_neural_ode_spec()

    packed_params = _resolve_neural_ode_batch_params(model, params, n_batch)
    if packed_params is not None:
        sn.params = packed_params

    sv_lo, sv_hi = _extract_sv_bounds(model)
    if sv_lo is not None:
        sn.sv_lo = sv_lo
        sn.sv_hi = sv_hi

    stims = _build_coupling_stimuli(
        coupling,
        int(model.n_cvar),
        n_batch,
        dt,
        n_steps_hint=n_steps_hint,
        allow_partial_channels=allow_partial_channels,
    )
    if stims:
        sn.stimuli = stims

    return _compile_single_subnet_raw_network(sn, dt)


def _coerce_batch_initial_states(initial_states: Any, n_svar: int) -> np.ndarray:
    x0_arr = np.asarray(initial_states, dtype=np.float32)
    if x0_arr.ndim == 1:
        if x0_arr.shape[0] != n_svar:
            raise ValueError(
                f"1D initial_states must have length n_svar={n_svar}, got {x0_arr.shape}"
            )
        x0 = x0_arr[:, np.newaxis, np.newaxis]
    elif x0_arr.ndim == 2:
        if x0_arr.shape[0] != n_svar:
            raise ValueError(
                f"2D initial_states must have shape (n_svar={n_svar}, B), got {x0_arr.shape}"
            )
        x0 = x0_arr[:, :, np.newaxis]
    elif x0_arr.ndim == 3 and x0_arr.shape[0] == n_svar and x0_arr.shape[2] == 1:
        x0 = x0_arr
    elif x0_arr.ndim == 3:
        raise ValueError(
            f"3D initial_states must have shape (n_svar={n_svar}, B, 1), got {x0_arr.shape}"
        )
    else:
        raise ValueError(
            f"initial_states must be 1D, 2D, or 3D, got shape {x0_arr.shape}"
        )
    x0 = np.ascontiguousarray(x0, dtype=np.float32)
    if not np.all(np.isfinite(x0)):
        raise ValueError("initial_states must contain only finite values")
    return x0


def _apply_analytical_model_params(model: Any, params: Any, n_batch: int) -> Any:
    work_model = copy.deepcopy(model)
    if params is None:
        work_model.configure()
        return work_model
    if not isinstance(params, Mapping):
        raise TypeError(
            "For analytical TVB models, params must be a mapping "
            f"{{param_name: values}}, got {type(params).__name__}"
        )
    for pname, pval in params.items():
        if not hasattr(work_model, pname):
            raise ValueError(
                f"Model {type(work_model).__name__} has no parameter '{pname}'"
            )
        arr = np.asarray(pval, dtype=np.float64).ravel()
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Parameter '{pname}' must contain only finite values")
        if arr.size not in (1, n_batch):
            raise ValueError(
                f"Parameter '{pname}' must have length 1 or {n_batch}, got {arr.size}"
            )
        setattr(work_model, pname, arr)
    work_model.configure()
    return work_model


def _build_analytical_batch_network(
    model: Any,
    n_batch: int,
    dt_f: float,
    ikind: Any,
    coupling: Optional[np.ndarray],
    params: Any,
    n_steps_hint: int,
):
    from tvb.simulator.backend.cpp.ir_adapters import pack_model_params

    work_model = _apply_analytical_model_params(model, params, n_batch)
    ir = _cpp.ir
    sn = ir.SubnetSpec()
    sn.name = "node"
    sn.model_name = type(work_model).__name__
    sn.n_nodes = n_batch
    sn.n_modes = 1
    sn.dt = dt_f
    sn.integrator = ikind
    sn.params = np.ascontiguousarray(
        pack_model_params(work_model, n_batch), dtype=np.float32
    ).ravel()

    sv_lo, sv_hi = _extract_sv_bounds(work_model)
    if sv_lo is not None:
        sn.sv_lo = sv_lo
        sn.sv_hi = sv_hi

    n_cvar = int(len(getattr(work_model, "cvar", ())))
    stims = _build_coupling_stimuli(
        coupling,
        n_cvar,
        n_batch,
        dt_f,
        n_steps_hint=n_steps_hint,
        allow_partial_channels=True,
    )
    if stims:
        sn.stimuli = stims
    return _compile_single_subnet_raw_network(sn, dt_f)


def simulate_neural_mass_batch(
    model: Any,
    initial_states: np.ndarray,
    dt: float,
    n_steps: int,
    *,
    coupling: Optional[np.ndarray] = None,
    params: Optional[Union[np.ndarray, Mapping[str, Any]]] = None,
    integrator: Any = "heun",
    include_initial: bool = True,
) -> np.ndarray:
    """Simulate a batch of ``B`` independent uncoupled neural mass trajectories.

    Works uniformly for both built-in analytical TVB models (e.g.
    :class:`~tvb.simulator.models.MontbrioPazoRoxin`,
    :class:`~tvb.simulator.models.ReducedWongWang`,
    :class:`~tvb.simulator.models.Generic2dOscillator`) and
    :class:`~tvb.simulator.models.NeuralODE`, running vectorized on TVB's C++17
    SIMD engine without exposing internal IR plumbing.

    Parameters
    ----------
    model : tvb.simulator.models.Model or NeuralODE
        Neural mass model to integrate. Not mutated in place.
    initial_states : array_like
        Initial state tensor of shape ``(n_svar, B, 1)``, ``(n_svar, B)``, or
        ``(n_svar,)`` (single trajectory, ``B = 1``).
    dt : float
        Integration time step in ms (must be finite and ``> 0``).
    n_steps : int
        Number of integration steps (must be ``>= 1``).
    coupling : array_like, optional
        Constant or time-varying afferent coupling input per trajectory:

        - ``(B,)`` or scalar — drives coupling slot ``0``;
        - ``(B, k)`` or ``(k, B)`` with ``1 <= k <= n_cvar`` — constant
          coupling across ``k`` channels;
        - ``(T, k, B)`` or ``(T, k, B, 1)`` with ``T >= n_steps`` —
          time-varying coupling per step.
    params : array_like or Mapping[str, array_like], optional
        Per-trajectory parameter overrides. Any TVB model accepts a
        ``{param_name: values}`` mapping (length ``1`` or ``B`` per key).
        :class:`NeuralODE` also accepts a conditioning array of shape
        ``(B, n_parm)``, ``(n_parm,)``, or ``(B,)`` (when ``n_parm == 1``).
    integrator : str or Integrator, default ``"heun"``
        Deterministic ODE integrator (``"euler"``, ``"heun"``, ``"rk4"``, or a
        TVB integrator instance).
    include_initial : bool, default ``True``
        If ``True``, prepend ``initial_states`` so the output has shape
        ``(n_steps + 1, n_svar, B, 1)`` (ready for
        :func:`estimate_time_derivatives` and
        :func:`fit_neural_ode_trajectories`). Otherwise shape is
        ``(n_steps, n_svar, B, 1)``.

    Returns
    -------
    ndarray, float32
        Simulated state trajectories of shape ``(n_steps + 1, n_svar, B, 1)``
        (or ``(n_steps, n_svar, B, 1)`` when ``include_initial=False``).
    """
    dt_f = float(dt)
    if not (np.isfinite(dt_f) and dt_f > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt!r}")
    n_st = int(n_steps)
    if n_st < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")

    x0 = _coerce_batch_initial_states(initial_states, int(model.nvar))
    if coupling is not None and not np.all(np.isfinite(np.asarray(coupling, dtype=np.float32))):
        raise ValueError("coupling must contain only finite values")
    n_modes_model = int(getattr(model, "number_of_modes", 1))
    if n_modes_model != 1:
        raise ValueError(
            f"simulate_neural_mass_batch currently supports single-mode models (number_of_modes=1), "
            f"got {type(model).__name__} with number_of_modes={n_modes_model}"
        )
    n_batch = int(x0.shape[1])
    if n_batch < 1:
        raise ValueError(f"Batch size B must be >= 1, got {n_batch}")

    ikind = _resolve_integrator_kind(integrator)
    if isinstance(model, NeuralODE):
        net, plan = _build_batch_ode_network(
            model,
            n_batch,
            dt_f,
            ikind,
            coupling,
            params,
            n_steps_hint=n_st,
            allow_partial_channels=True,
        )
    else:
        net, plan = _build_analytical_batch_network(
            model, n_batch, dt_f, ikind, coupling, params, n_st
        )

    runner = _cpp.ir.IrRunner(net, plan)
    runner.set_initial_state(0, x0)
    (_, y_out), = runner.run(n_st)
    if include_initial:
        return np.concatenate([x0[np.newaxis, ...], y_out], axis=0)
    return y_out


def _prepare_trajectory_targets(
    target_states: np.ndarray, initial_states: Optional[np.ndarray], n_svar: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tgt = np.asarray(target_states, dtype=np.float64)
    if tgt.ndim == 2:
        tgt = tgt[:, :, np.newaxis, np.newaxis]
    elif tgt.ndim == 3:
        tgt = tgt[:, :, :, np.newaxis]
    elif tgt.ndim != 4 or tgt.shape[3] != 1:
        raise ValueError(
            f"target_states must have shape (T, n_svar, B[, 1]), got {tgt.shape}"
        )
    if tgt.shape[1] != n_svar:
        raise ValueError(
            f"target_states state dim ({tgt.shape[1]}) != model.nvar ({n_svar})"
        )
    if initial_states is None:
        if tgt.shape[0] < 2:
            raise ValueError("target_states must have T >= 2 when initial_states is None")
        x0 = np.ascontiguousarray(tgt[0], dtype=np.float32)
        tgt_steps = np.ascontiguousarray(tgt[1:], dtype=np.float64)
        return tgt, x0, tgt_steps

    x0_arr = np.asarray(initial_states, dtype=np.float32)
    if x0_arr.ndim == 2:
        x0_arr = x0_arr[:, :, np.newaxis]
    if x0_arr.shape != (n_svar, tgt.shape[2], 1):
        raise ValueError(
            f"initial_states shape {x0_arr.shape} != expected {(n_svar, tgt.shape[2], 1)}"
        )
    x0 = np.ascontiguousarray(x0_arr, dtype=np.float32)
    tgt_steps = np.ascontiguousarray(tgt, dtype=np.float64)
    return tgt, x0, tgt_steps


def _resolve_horizon_list(horizons: Any, t_total: int) -> List[int]:
    if horizons is None:
        return [t_total]
    if isinstance(horizons, str):
        if horizons.lower().strip() != "auto":
            raise ValueError(
                f"Unsupported horizons string {horizons!r}; expected 'auto', sequence of int, or None"
            )
        return list(make_horizon_curriculum(t_total))
    seq = [min(t_total, max(1, int(h))) for h in horizons]
    return seq if seq else [t_total]


def _broadcast_or_validate_stage_seq(
    values: Sequence[Any], n_stages: int, name: str, cast: Any
) -> List[Any]:
    seq = [cast(v) for v in values]
    if len(seq) != n_stages:
        raise ValueError(
            f"len({name})={len(seq)} must match len(horizons)={n_stages}"
        )
    return seq


def _distribute_stage_steps(n_steps: int, n_stages: int) -> List[int]:
    if n_stages <= 0:
        return []
    if n_steps <= 0:
        return [0 for _ in range(n_stages)]
    if n_steps < n_stages:
        return [0] * (n_stages - n_steps) + [1] * n_steps
    per_stage = n_steps // n_stages
    stage_iters = [per_stage for _ in range(n_stages)]
    stage_iters[-1] += n_steps - sum(stage_iters)
    return stage_iters


def _resolve_stage_steps(
    n_steps: Union[int, Sequence[int]], n_stages: int
) -> List[int]:
    if isinstance(n_steps, (int, np.integer)):
        return _distribute_stage_steps(int(n_steps), n_stages)
    return _broadcast_or_validate_stage_seq(n_steps, n_stages, "n_steps", int)


def _resolve_stage_lrs(
    lr: Union[float, Sequence[float]], n_stages: int
) -> List[float]:
    if isinstance(lr, (int, float, np.floating, np.integer)):
        return [float(lr) for _ in range(n_stages)]
    return _broadcast_or_validate_stage_seq(lr, n_stages, "lr", float)


def _resolve_stage_schedule(
    horizons: Any,
    n_steps: Union[int, Sequence[int]],
    lr: Union[float, Sequence[float]],
    t_total: int,
) -> Tuple[List[int], List[int], List[float]]:
    stage_horizons = _resolve_horizon_list(horizons, t_total)
    n_stages = len(stage_horizons)
    stage_iters = _resolve_stage_steps(n_steps, n_stages)
    stage_lrs = _resolve_stage_lrs(lr, n_stages)
    return stage_horizons, stage_iters, stage_lrs


def _align_trajectory_coupling(
    coupling: Optional[np.ndarray], initial_states: Optional[np.ndarray], t_total: int
) -> Optional[np.ndarray]:
    if coupling is None or initial_states is not None:
        return coupling
    c_raw = np.asarray(coupling, dtype=np.float32)
    if c_raw.ndim in (3, 4) and c_raw.shape[0] == t_total + 1:
        return c_raw[:t_total]
    return coupling


def _auto_normalize_from_trajectories(
    model: NeuralODE,
    tgt: np.ndarray,
    x0: np.ndarray,
    dt: float,
    coupling_eff: Optional[np.ndarray],
    initial_states: Optional[np.ndarray],
    params: Optional[np.ndarray],
) -> Dict[str, np.ndarray]:
    full_traj = (
        tgt
        if initial_states is None
        else np.concatenate([x0[np.newaxis, ...].astype(np.float64), tgt], axis=0)
    )
    order = 4 if full_traj.shape[0] >= 5 else 2
    dx_est = estimate_time_derivatives(full_traj, dt, order=order)
    c_for_norm = coupling_eff
    if c_for_norm is not None:
        c_na = np.asarray(c_for_norm, dtype=np.float32)
        if c_na.ndim in (3, 4) and c_na.shape[0] == full_traj.shape[0] - 1:
            c_for_norm = np.concatenate([c_na, c_na[-1:]], axis=0)
    x_f, y_f, c_f, p_f, lc_f, _ = _flatten_deriv_samples(
        model, full_traj, dx_est, c_for_norm, params, None, None
    )
    return _compute_and_apply_deriv_norm(model, x_f, y_f, c_f, p_f, lc_f)


def _validate_svar_weights(
    svar_weights: Optional[np.ndarray], n_svar: int
) -> Optional[np.ndarray]:
    if svar_weights is None:
        return None
    ws = np.asarray(svar_weights, dtype=np.float64).ravel()
    if ws.size != n_svar or np.any(ws < 0.0) or not np.all(np.isfinite(ws)):
        raise ValueError(f"svar_weights must have length {n_svar} and be finite >= 0")
    if float(np.sum(ws)) <= 0.0:
        raise ValueError("svar_weights must have positive sum")
    return ws.reshape(1, n_svar, 1, 1)


def _weighted_huber_loss_vjp(
    y_sim: np.ndarray, y_ref: np.ndarray, w_sv: np.ndarray
) -> Tuple[float, np.ndarray]:
    delta = 1.0
    diff = y_sim - y_ref
    abs_d = np.abs(diff)
    quad = abs_d <= delta
    elem_loss = np.where(quad, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta))
    elem_grad = np.where(quad, diff, delta * np.sign(diff))
    w_full = np.broadcast_to(w_sv, y_sim.shape)
    w_sum = float(np.sum(w_full))
    return float(np.sum(w_full * elem_loss) / w_sum), (w_full * elem_grad) / w_sum


def _trajectory_loss_and_grad(
    loss_mode: str, y_sim: np.ndarray, y_ref: np.ndarray, w_sv: Optional[np.ndarray]
) -> Tuple[float, np.ndarray]:
    cpp_fit = _cpp.fit
    if loss_mode == "mse":
        w_arr = None if w_sv is None else np.broadcast_to(w_sv, y_sim.shape)
        lv, g_y = cpp_fit.loss_mse_vjp(y_sim, y_ref, w_arr)
        return float(lv), np.asarray(g_y, dtype=np.float64)
    if loss_mode == "huber":
        if w_sv is None:
            lv, g_y = cpp_fit.loss_huber_vjp(y_sim, y_ref, 1.0)
            return float(lv), np.asarray(g_y, dtype=np.float64)
        return _weighted_huber_loss_vjp(y_sim, y_ref, w_sv)
    raise ValueError(f"Unsupported loss {loss_mode!r}; expected 'mse' or 'huber'")


def _eval_rollout_horizon(
    ctx: _RolloutEvalCtx, w_vec: np.ndarray, horizon: int, compute_grad: bool
) -> Tuple[float, Optional[np.ndarray]]:
    ir = _cpp.ir
    cfg = ir.AdjointConfig(
        n_steps=int(horizon),
        segment_length=int(min(ctx.segment_length, horizon)),
        initial_states=[ctx.x0],
        neural_ode_weight_overrides=[
            ir.SubnetFloatOverride(0, np.ascontiguousarray(w_vec, dtype=np.float32))
        ],
        want_grad_initial_states=False,
        want_grad_subnet_params=False,
        want_grad_neural_ode_weights=bool(compute_grad),
        want_grad_coupling_params=False,
        want_grad_coupling_scale=False,
        want_grad_proj_weights=False,
        want_grad_proj_cv=False,
        want_grad_proj_lengths=False,
        want_grad_monitor_params=False,
        want_grad_stim_scales=False,
    )
    runner = ir.AdjointRunner(ctx.net, ctx.plan, cfg)
    fwd = runner.forward()
    y_sim = np.asarray(fwd.outputs[0][1], dtype=np.float64)
    if not np.all(np.isfinite(y_sim)):
        return float("inf"), (np.zeros_like(w_vec) if compute_grad else None)

    lv, g_y = _trajectory_loss_and_grad(
        ctx.loss_mode, y_sim, ctx.tgt_steps[:horizon], ctx.w_sv
    )
    total_loss = lv + (
        0.5 * ctx.l2_reg * float(np.dot(w_vec, w_vec)) if ctx.l2_reg > 0.0 else 0.0
    )
    if not compute_grad:
        return total_loss, None

    adj_res = runner.backward_from_forward(
        [], [np.ascontiguousarray(g_y, dtype=np.float32)]
    )
    gw = np.asarray(adj_res.grad_neural_ode_weights[0], dtype=np.float64).copy()
    if ctx.l2_reg > 0.0:
        gw += ctx.l2_reg * w_vec
    return total_loss, gw


def _rollout_lbfgs_step(
    ctx: _RolloutEvalCtx, h_full: int, w_vec: np.ndarray
) -> Tuple[float, np.ndarray]:
    lv, gw = _eval_rollout_horizon(
        ctx, np.asarray(w_vec, dtype=np.float64), h_full, True
    )
    if not np.isfinite(lv) or gw is None or not np.all(np.isfinite(gw)):
        return 1e30, np.zeros_like(w_vec, dtype=np.float64)
    ctx.history_loss.append(float(lv))
    ctx.history_gnorm.append(float(np.linalg.norm(gw)))
    return float(lv), gw


def _run_rollout_adamw_stage(
    ctx: _RolloutEvalCtx,
    w_cur: np.ndarray,
    horizon: int,
    n_it: int,
    lr_stage: float,
    opt_cfg: _AdamConfig,
    global_step: int,
) -> Tuple[float, np.ndarray, int]:
    opt = _cpp.fit.CppAdamW(
        w_cur,
        lr=float(lr_stage),
        weight_decay=float(opt_cfg.weight_decay),
        max_grad_norm=float(opt_cfg.max_grad_norm),
        warmup_steps=int(min(opt_cfg.warmup_steps, max(0, n_it // 4))),
        total_steps=int(max(1, n_it)),
    )
    best_loss = float("inf")
    best_w = w_cur.copy()
    for _ in range(int(n_it)):
        w_now = np.asarray(opt.params, dtype=np.float64).copy()
        lv, gw = _eval_rollout_horizon(ctx, w_now, horizon, True)
        ctx.history_loss.append(float(lv))
        if np.isfinite(lv) and lv < best_loss:
            best_loss = float(lv)
            best_w = w_now.copy()
        if opt_cfg.callback is not None:
            opt_cfg.callback(global_step, float(lv), w_now)
        global_step += 1
        if not np.isfinite(lv) or gw is None or not np.all(np.isfinite(gw)):
            opt.set_params(best_w)
            ctx.history_gnorm.append(float("nan"))
            break
        gnorm, _ = opt.step(gw)
        ctx.history_gnorm.append(float(gnorm))

    w_post = np.asarray(opt.params, dtype=np.float64).copy()
    post_loss, _ = _eval_rollout_horizon(ctx, w_post, horizon, False)
    if np.isfinite(post_loss) and post_loss < best_loss:
        best_loss = float(post_loss)
        best_w = w_post
    return best_loss, best_w, global_step


def _polish_rollout_lbfgs(
    ctx: _RolloutEvalCtx, best_loss: float, best_w: np.ndarray, h_full: int, maxiter: int
) -> Tuple[float, np.ndarray]:
    if int(maxiter) <= 0:
        return best_loss, best_w
    res = sp_optimize.minimize(
        functools.partial(_rollout_lbfgs_step, ctx, h_full),
        best_w,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-8},
    )
    w_cand = np.asarray(res.x, dtype=np.float64)
    cand_loss, _ = _eval_rollout_horizon(ctx, w_cand, h_full, False)
    if np.isfinite(cand_loss) and cand_loss < best_loss:
        return float(cand_loss), w_cand
    return best_loss, best_w


def fit_neural_ode_trajectories(
    model: NeuralODE,
    target_states: np.ndarray,
    dt: float,
    *,
    initial_states: Optional[np.ndarray] = None,
    coupling: Optional[np.ndarray] = None,
    params: Optional[np.ndarray] = None,
    integrator: Any = "heun",
    horizons: Optional[Union[str, Sequence[int]]] = None,
    auto_normalize: bool = False,
    loss: str = "mse",
    lr: Union[float, Sequence[float]] = 2e-3,
    n_steps: Union[int, Sequence[int]] = 200,
    **options: Any,
) -> FitResult:
    """End-to-end ODE trajectory training via TVB's C++ ``AdjointRunner``.

    Integrates ``model`` across a batch of ``B`` independent trajectories (with
    different initial conditions, constant or time-varying coupling, and
    conditioning params) using a single uncoupled ``n_nodes = B`` C++ subnet,
    and optimizes ``model.weights`` with optional growing-horizon curriculum.

    Parameters
    ----------
    model : NeuralODE
        Neural ODE model to train.
    target_states : ndarray, shape ``(T, n_svar, B)`` or ``(T, n_svar, B, 1)``
        Target state trajectories. If ``initial_states is None``,
        ``target_states[0]`` is used as ``x(0)`` and ``target_states[1:]`` is
        matched over ``T - 1`` integration steps. If ``initial_states`` is
        provided, all ``T`` steps of ``target_states`` are matched.
    dt : float
        Integration time step (in ms).
    initial_states : ndarray or None, optional
        Explicit initial states ``(n_svar, B)`` or ``(n_svar, B, 1)``.
    coupling : ndarray or None, optional
        Constant per-trajectory coupling of shape ``(B, n_cvar)``,
        ``(n_cvar, B)``, or ``(n_cvar,)``, **or** time-varying coupling of shape
        ``(T_steps, n_cvar, B)`` or ``(T_steps, n_cvar, B, 1)`` (also accepts
        length ``T_steps + 1`` when ``initial_states is None``, aligning
        ``coupling[:T_steps]`` to integration steps ``0..T_steps-1``).
    params : ndarray or None, optional
        Per-trajectory conditioning parameters of shape ``(B, n_parm)`` or
        ``(n_parm,)``.
    integrator : str or Integrator, optional
        ``"heun"`` (default), ``"rk4"``, ``"euler"``, or a TVB Integrator.
    horizons : ``"auto"``, sequence of int, or None, optional
        Curriculum rollout lengths (in steps). Pass ``"auto"`` for a geometric
        short-to-long schedule via :func:`make_horizon_curriculum` (recommended
        when training from scratch without Stage-1 derivative warm-start), an
        explicit sequence like ``(5, 10, 25, 50, 100)``, or ``None`` for full
        horizon.
    auto_normalize : bool, optional
        If ``True``, compute and install input/output normalization statistics
        on ``model`` from ``target_states`` (and finite-difference derivatives)
        before training. Recommended when training from scratch.
    loss : {"mse", "huber"}, optional
        Trajectory loss function (default ``"mse"``).
    lr : float or sequence of float, optional
        AdamW learning rate (shared across stages if scalar, or per-stage if
        sequence matching ``len(horizons)``).
    n_steps : int or sequence of int, optional
        Optimizer iterations (total if int, or per horizon stage if sequence).

    Additional optional keyword arguments: ``svar_weights=None``,
    ``weight_decay=1e-4``, ``l2_reg=0.0``, ``max_grad_norm=5.0``,
    ``warmup_steps=10``, ``segment_length=64``, ``polish_lbfgs=False``,
    ``lbfgs_maxiter=40``, ``update_model=True``, ``callback=None``.
    """
    opts, _ = _extract_options(
        "fit_neural_ode_trajectories", options, _TRAJ_OPTION_DEFAULTS
    )
    t0 = time.perf_counter()
    tgt, x0, tgt_steps = _prepare_trajectory_targets(
        target_states, initial_states, int(model.nvar)
    )
    t_total = int(tgt_steps.shape[0])
    n_batch = int(tgt_steps.shape[2])
    stage_horizons, stage_iters, stage_lrs = _resolve_stage_schedule(
        horizons, n_steps, lr, t_total
    )
    coupling_eff = _align_trajectory_coupling(coupling, initial_states, t_total)

    saved_norm = _snapshot_normalization(model)
    computed_norm: Optional[Dict[str, np.ndarray]] = None
    if auto_normalize:
        computed_norm = _auto_normalize_from_trajectories(
            model, tgt, x0, dt, coupling_eff, initial_states, params
        )

    w_sv = _validate_svar_weights(opts["svar_weights"], int(model.nvar))
    net, plan = _build_batch_ode_network(
        model,
        n_batch,
        dt,
        _resolve_integrator_kind(integrator),
        coupling_eff,
        params,
        n_steps_hint=t_total,
    )
    update_model = bool(opts["update_model"])
    if auto_normalize and not update_model:
        _restore_normalization(model, saved_norm)

    ctx = _RolloutEvalCtx(
        net=net,
        plan=plan,
        x0=x0,
        tgt_steps=tgt_steps,
        loss_mode=str(loss).lower(),
        w_sv=w_sv,
        l2_reg=float(opts["l2_reg"]),
        segment_length=int(opts["segment_length"]),
        history_loss=[],
        history_gnorm=[],
    )
    opt_cfg = _AdamConfig(
        weight_decay=float(opts["weight_decay"]),
        max_grad_norm=float(opts["max_grad_norm"]),
        warmup_steps=int(opts["warmup_steps"]),
        callback=opts["callback"],
    )

    w_cur = np.ascontiguousarray(model.weights, dtype=np.float64).copy()
    global_step = 0
    best_final_loss = float("inf")
    best_final_w = w_cur.copy()
    for horizon, n_it, lr_stage in zip(stage_horizons, stage_iters, stage_lrs):
        best_final_loss, best_final_w, global_step = _run_rollout_adamw_stage(
            ctx, w_cur, horizon, n_it, lr_stage, opt_cfg, global_step
        )
        w_cur = best_final_w.copy()

    if opts["polish_lbfgs"]:
        best_final_loss, best_final_w = _polish_rollout_lbfgs(
            ctx, best_final_loss, best_final_w, stage_horizons[-1], int(opts["lbfgs_maxiter"])
        )
    if update_model:
        model.set_weights(best_final_w.astype(np.float32))

    elapsed = time.perf_counter() - t0
    return FitResult(
        params={_MODEL_WEIGHTS_KEY: best_final_w.copy()},
        theta=best_final_w.copy(),
        z=best_final_w.copy(),
        loss=float(best_final_loss),
        data_loss=float(best_final_loss),
        prior_loss=0.0,
        success=bool(np.isfinite(best_final_loss)),
        n_iter=len(ctx.history_loss),
        message="fit_neural_ode_trajectories completed",
        history_loss=ctx.history_loss,
        history_grad_norm=ctx.history_gnorm,
        outputs=[],
        elapsed_seconds=elapsed,
        extra=({"normalization": computed_norm} if computed_norm is not None else {}),
    )


def _matching_neural_ode_subnets(
    subnets: Sequence[Any], subnet_name: Optional[str]
) -> List[Tuple[str, NeuralODE]]:
    matches: List[Tuple[str, NeuralODE]] = []
    for sn in subnets:
        mod = getattr(sn, "model", None)
        if not isinstance(mod, NeuralODE):
            continue
        if subnet_name is not None and sn.name != subnet_name:
            continue
        matches.append((sn.name, mod))
    return matches


def _locate_neural_ode_on_sim(
    sim_or_net: Any, subnet_name: Optional[str] = None
) -> Tuple[NeuralODE, str, Optional[str]]:
    """Locate a :class:`NeuralODE` instance on a classic Simulator, Mosaic Simulator, or NetworkSet."""
    direct_model = getattr(sim_or_net, "model", None)
    if isinstance(direct_model, NeuralODE):
        w_path = _MODEL_WEIGHTS_KEY if subnet_name is None else f"{subnet_name}.weights"
        return direct_model, w_path, subnet_name

    nets = getattr(sim_or_net, "nets", sim_or_net)
    subnets = getattr(nets, "subnets", None)
    matches = (
        _matching_neural_ode_subnets(subnets, subnet_name)
        if subnets is not None
        else []
    )
    if len(matches) == 1:
        sname, mod = matches[0]
        return mod, f"{sname}.weights", sname
    if len(matches) > 1:
        names = [m[0] for m in matches]
        raise ValueError(
            f"Multiple NeuralODE subnets found ({names}); pass subnet_name= explicitly."
        )
    raise ValueError(
        "Could not locate a NeuralODE model on sim_or_net; pass a configured Simulator or NetworkSet containing a NeuralODE."
    )


def _resolve_whole_brain_params_and_priors(
    node_model: NeuralODE,
    default_w_path: str,
    resolved_sname: Optional[str],
    weights_path: Optional[str],
    extra_params: Sequence[Any],
) -> Tuple[str, List[Any], bool]:
    from .params import FitParameter

    w_path = str(weights_path) if weights_path is not None else default_w_path
    extra_list = list(extra_params)
    weight_aliases = {w_path}
    if resolved_sname is None:
        weight_aliases.update({_MODEL_WEIGHTS_KEY, "classic.weights"})
    else:
        weight_aliases.add(f"{resolved_sname}.weights")
    matched_w = [
        str(getattr(p, "path", ""))
        for p in extra_list
        if str(getattr(p, "path", "")) in weight_aliases
    ]
    if matched_w:
        w_path = matched_w[0]
        all_params = list(extra_list)
    else:
        all_params = [FitParameter(w_path)] + extra_list
    has_macro = any(getattr(p, "path", None) != w_path for p in all_params)
    return w_path, all_params, has_macro


def _run_macro_warmup_phase(
    prob: Any,
    w_path: str,
    z_cur: np.ndarray,
    warmup_macro_steps: int,
    lr_macro: float,
    opt_cfg: _AdamConfig,
    hist_loss: List[float],
    hist_gnorm: List[float],
) -> Tuple[np.ndarray, Optional[FitResult]]:
    from .optimizers import AdamWOptimizer

    if int(warmup_macro_steps) <= 0:
        return z_cur, None
    prob.freeze([w_path])
    res_macro = AdamWOptimizer(
        lr=float(lr_macro),
        weight_decay=float(opt_cfg.weight_decay),
        max_grad_norm=float(opt_cfg.max_grad_norm),
        warmup_steps=min(5, max(0, int(warmup_macro_steps) // 4)),
    ).run(prob, z0=z_cur, n_steps=int(warmup_macro_steps), callback=opt_cfg.callback)
    hist_loss.extend(res_macro.history_loss)
    hist_gnorm.extend(res_macro.history_grad_norm)
    prob.unfreeze([w_path])
    return res_macro.z.copy(), res_macro


def _run_joint_finetune_phase(
    prob: Any,
    w_path: str,
    has_macro_params: bool,
    z_cur: np.ndarray,
    joint_steps: int,
    lr_macro: float,
    lr_weights: float,
    opt_cfg: _AdamConfig,
    hist_loss: List[float],
    hist_gnorm: List[float],
    last_res: Optional[FitResult],
) -> Tuple[np.ndarray, Optional[FitResult]]:
    from .optimizers import AdamWOptimizer

    if int(joint_steps) <= 0:
        return z_cur, last_res
    if has_macro_params and float(lr_macro) > 0.0:
        base_lr = float(lr_macro)
        mults = {w_path: float(lr_weights) / base_lr}
    else:
        base_lr = float(lr_weights)
        mults = None
    res_joint = AdamWOptimizer(
        lr=base_lr,
        weight_decay=float(opt_cfg.weight_decay),
        max_grad_norm=float(opt_cfg.max_grad_norm),
        warmup_steps=min(5, max(0, int(joint_steps) // 4)),
        lr_multipliers=mults,
    ).run(prob, z0=z_cur, n_steps=int(joint_steps), callback=opt_cfg.callback)
    hist_loss.extend(res_joint.history_loss)
    hist_gnorm.extend(res_joint.history_grad_norm)
    return res_joint.z.copy(), res_joint


def _run_whole_brain_lbfgs_phase(
    prob: Any,
    z_cur: np.ndarray,
    lbfgs_maxiter: int,
    callback: Any,
    hist_loss: List[float],
    hist_gnorm: List[float],
    last_res: Optional[FitResult],
) -> Tuple[np.ndarray, Optional[FitResult]]:
    from .optimizers import ScipyOptimizer

    if int(lbfgs_maxiter) <= 0:
        return z_cur, last_res
    res_lb = ScipyOptimizer("L-BFGS-B", maxiter=int(lbfgs_maxiter)).run(
        prob, z0=z_cur, callback=callback
    )
    hist_loss.extend(res_lb.history_loss)
    hist_gnorm.extend(res_lb.history_grad_norm)
    if last_res is None or (np.isfinite(res_lb.loss) and res_lb.loss <= last_res.loss):
        return res_lb.z.copy(), res_lb
    return z_cur, last_res


def _finalize_whole_brain_result(
    prob: Any,
    z_cur: np.ndarray,
    last_res: Optional[FitResult],
    hist_loss: List[float],
    hist_gnorm: List[float],
    t0: float,
) -> FitResult:
    elapsed = time.perf_counter() - t0
    if last_res is None:
        ev = prob.evaluate(z_cur, compute_grad=False)
        return FitResult(
            params=prob.params_dict(z_cur),
            theta=ev.theta,
            z=z_cur,
            loss=ev.loss,
            data_loss=ev.data_loss,
            prior_loss=ev.prior_loss,
            success=bool(np.isfinite(ev.loss)),
            n_iter=0,
            message="fine_tune_neural_ode_whole_brain evaluated",
            history_loss=[],
            history_grad_norm=[],
            outputs=ev.outputs,
            elapsed_seconds=elapsed,
        )
    return FitResult(
        params=last_res.params,
        theta=last_res.theta,
        z=last_res.z,
        loss=last_res.loss,
        data_loss=last_res.data_loss,
        prior_loss=last_res.prior_loss,
        success=bool(np.isfinite(last_res.loss)),
        n_iter=len(hist_loss),
        message="fine_tune_neural_ode_whole_brain completed",
        history_loss=hist_loss,
        history_grad_norm=hist_gnorm,
        outputs=last_res.outputs,
        elapsed_seconds=elapsed,
    )


def fine_tune_neural_ode_whole_brain(
    sim_or_net: Any,
    targets: Sequence[Any],
    *,
    extra_params: Sequence[Any] = (),
    trainable_layers: Optional[Sequence[int]] = None,
    anchor_std: Optional[float] = 0.05,
    warmup_macro_steps: int = 0,
    joint_steps: int = 80,
    lr_macro: float = 1e-2,
    lr_weights: float = 2e-4,
    polish_lbfgs: bool = False,
    update_model: bool = True,
    **options: Any,
) -> FitResult:
    """Fine-tune a pre-trained :class:`NeuralODE` inside a whole-brain network simulation.

    Adapts a single-node pre-trained ``NeuralODE`` (and optional macro network
    parameters such as ``coupling.a``, ``cv``, or regional ``model.tau``) to
    whole-brain / empirical targets (``TrajectoryTarget``, ``FeatureTarget`` for
    FC/FCD/PSD, etc.) with:

    - an optional elastic anchor prior ``GaussianPrior(w_path, mean=w_pre, std=anchor_std)``
      so weights relax smoothly around the single-node dynamics without drifting off-manifold,
    - optional layer-selective adaptation via ``trainable_layers`` (e.g. ``(-1,)``
      to adapt only the output head while keeping hidden representations frozen),
    - optional Phase-1 macro warm-up (``warmup_macro_steps > 0``) holding MLP
      weights frozen while macro parameters align first, and
    - true per-group AdamW learning rates (``lr_macro`` vs ``lr_weights``) during
      joint fine-tuning.

    Additional optional keyword arguments include ``subnet_name=None``,
    ``weights_path=None``, ``anchor_weight=1e-3``, ``priors=()``,
    ``weight_decay=0.0``, ``max_grad_norm=2.0``, ``lbfgs_maxiter=30``,
    ``callback=None``, plus any ``FitProblem`` keyword arguments (e.g.
    ``n_steps``, ``initial_states``, ``seeds``).
    """
    from .priors import GaussianPrior
    from .problem import FitProblem

    opts, problem_kwargs = _extract_options(
        "fine_tune_neural_ode_whole_brain", options, _WB_OPTION_DEFAULTS, allow_extra=True
    )
    t0 = time.perf_counter()
    node_model, default_w_path, resolved_sname = _locate_neural_ode_on_sim(
        sim_or_net, subnet_name=opts["subnet_name"]
    )
    w_path, all_params, has_macro = _resolve_whole_brain_params_and_priors(
        node_model, default_w_path, resolved_sname, opts["weights_path"], extra_params
    )

    all_priors = list(opts["priors"])
    if anchor_std is not None and float(anchor_std) > 0.0:
        w_pre = np.asarray(node_model.weights, dtype=np.float64).copy()
        all_priors.append(
            GaussianPrior(
                w_path, mean=w_pre, std=float(anchor_std), weight=float(opts["anchor_weight"])
            )
        )

    prob = FitProblem(
        sim_or_net,
        targets=list(targets),
        params=all_params,
        priors=all_priors,
        **problem_kwargs,
    )
    opt_cfg = _AdamConfig(
        weight_decay=float(opts["weight_decay"]),
        max_grad_norm=float(opts["max_grad_norm"]),
        warmup_steps=0,
        callback=opts["callback"],
    )
    hist_loss: List[float] = []
    hist_gnorm: List[float] = []
    z_cur = prob.initial_z()
    last_res: Optional[FitResult] = None

    if has_macro:
        z_cur, last_res = _run_macro_warmup_phase(
            prob, w_path, z_cur, warmup_macro_steps, lr_macro, opt_cfg, hist_loss, hist_gnorm
        )
    if trainable_layers is not None:
        prob.set_neural_ode_trainable_layers(w_path, trainable_layers)

    z_cur, last_res = _run_joint_finetune_phase(
        prob, w_path, has_macro, z_cur, joint_steps, lr_macro, lr_weights, opt_cfg, hist_loss, hist_gnorm, last_res
    )
    if polish_lbfgs:
        z_cur, last_res = _run_whole_brain_lbfgs_phase(
            prob, z_cur, int(opts["lbfgs_maxiter"]), opts["callback"], hist_loss, hist_gnorm, last_res
        )

    result = _finalize_whole_brain_result(prob, z_cur, last_res, hist_loss, hist_gnorm, t0)
    if update_model:
        node_model.apply_fit_result(result, subnet_name=resolved_sname, weights_path=w_path)
    return result
