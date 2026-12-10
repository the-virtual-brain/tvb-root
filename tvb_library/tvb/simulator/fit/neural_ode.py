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
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize as sp_optimize

from ._ext import _cpp
from .result import FitResult
from tvb.simulator.models.neural_ode import NeuralODE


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
    T = x.shape[0]
    if order not in (2, 4):
        raise ValueError(f"order must be 2 or 4, got {order!r}")
    if order == 2 or T < 5:
        return np.gradient(x, h, axis=0, edge_order=2 if T >= 3 else 1)

    dx = np.empty_like(x)
    # 4th-order central stencil on interior [2 .. T-3]
    dx[2:-2] = (-x[4:] + 8.0 * x[3:-1] - 8.0 * x[1:-3] + x[:-4]) / (12.0 * h)
    # 2nd-order central at indices 1 and T-2
    dx[1] = (x[2] - x[0]) / (2.0 * h)
    dx[-2] = (x[-1] - x[-3]) / (2.0 * h)
    # 2nd-order one-sided at boundaries 0 and T-1
    dx[0] = (-3.0 * x[0] + 4.0 * x[1] - x[2]) / (2.0 * h)
    dx[-1] = (3.0 * x[-1] - 4.0 * x[-2] + x[-3]) / (2.0 * h)
    return dx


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
    n_svar = int(model.nvar)
    n_cvar = int(model.n_cvar)
    n_lc = int(model.n_lc_channels)
    n_parm = int(model.n_parm)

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
        T, B = x_arr.shape[0], 1
        x_flat = np.ascontiguousarray(x_arr, dtype=np.float32)
        y_flat = np.ascontiguousarray(y_arr, dtype=np.float32)
        is_ts = False
    elif x_arr.ndim in (3, 4):
        if x_arr.shape[1] != n_svar:
            raise ValueError(
                f"Time-series states must have shape (T, n_svar={n_svar}, B[, M]), got {x_arr.shape}"
            )
        T = int(x_arr.shape[0])
        B = int(np.prod(x_arr.shape[2:]))
        x_flat = np.ascontiguousarray(
            np.moveaxis(x_arr, 1, -1).reshape(T * B, n_svar), dtype=np.float32
        )
        y_flat = np.ascontiguousarray(
            np.moveaxis(y_arr, 1, -1).reshape(T * B, n_svar), dtype=np.float32
        )
        is_ts = True
    else:
        raise ValueError(
            f"states must be 2D (N, n_svar) or 3D/4D (T, n_svar, B[, M]), got shape {x_arr.shape}"
        )

    N = int(x_flat.shape[0])

    def _align_aux(arr_in: Optional[np.ndarray], dim: int, label: str) -> Optional[np.ndarray]:
        if dim == 0 or arr_in is None:
            return None
        a = np.asarray(arr_in, dtype=np.float32)
        if a.ndim == 1 and a.size == dim:
            return np.ascontiguousarray(np.broadcast_to(a[np.newaxis, :], (N, dim)), dtype=np.float32)
        if a.ndim == 2 and a.shape == (N, dim):
            return np.ascontiguousarray(a, dtype=np.float32)
        if is_ts:
            if a.ndim == 2 and a.shape == (B, dim):
                return np.ascontiguousarray(
                    np.broadcast_to(a[np.newaxis, :, :], (T, B, dim)).reshape(N, dim),
                    dtype=np.float32,
                )
            if a.ndim == 2 and a.shape == (dim, B):
                return np.ascontiguousarray(
                    np.broadcast_to(a.T[np.newaxis, :, :], (T, B, dim)).reshape(N, dim),
                    dtype=np.float32,
                )
            if a.ndim in (3, 4) and a.shape[0] == T and a.shape[1] == dim and int(np.prod(a.shape[2:])) == B:
                return np.ascontiguousarray(
                    np.moveaxis(a, 1, -1).reshape(N, dim), dtype=np.float32
                )
        raise ValueError(
            f"Cannot align {label} of shape {a.shape} to N={N} samples with dim={dim}"
        )

    c_flat = _align_aux(coupling, n_cvar, "coupling")
    lc_flat = _align_aux(local_coupling, n_lc, "local_coupling")
    p_flat = _align_aux(params, n_parm, "params")

    sw_flat = None
    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float32)
        if sw.size == N:
            sw_flat = np.ascontiguousarray(sw.ravel(), dtype=np.float32)
        elif is_ts and sw.ndim == 1 and sw.size == T:
            sw_flat = np.ascontiguousarray(
                np.broadcast_to(sw[:, np.newaxis], (T, B)).ravel(), dtype=np.float32
            )
        else:
            raise ValueError(
                f"sample_weights size ({sw.size}) incompatible with N={N}"
            )

    return x_flat, y_flat, c_flat, p_flat, lc_flat, sw_flat


def fit_neural_ode_derivatives(
    model: NeuralODE,
    states: np.ndarray,
    derivatives: np.ndarray,
    *,
    coupling: Optional[np.ndarray] = None,
    params: Optional[np.ndarray] = None,
    local_coupling: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
    auto_normalize: bool = True,
    lr: float = 1e-2,
    n_steps: int = 1000,
    batch_size: Optional[int] = None,
    weight_decay: float = 1e-4,
    l2_reg: float = 0.0,
    max_grad_norm: float = 10.0,
    warmup_steps: int = 50,
    polish_lbfgs: bool = False,
    lbfgs_maxiter: int = 100,
    seed: int = 42,
    update_model: bool = True,
    callback: Optional[Callable[[int, float, np.ndarray], None]] = None,
) -> FitResult:
    """Stage-1 vector-field fitting: match ``NeuralODE(x, c, p)`` to target ``dx``.

    Runs GIL-free C++ ``neural_ode_deriv_loss_grad`` paired with ``CppAdamW``
    (and optional SciPy ``L-BFGS-B`` polish). When ``auto_normalize=True``,
    computes fixed affine input/output standardization from the training set
    and stores it on ``model``.
    """
    t0 = time.perf_counter()
    x_f, y_f, c_f, p_f, lc_f, sw_f = _flatten_deriv_samples(
        model, states, derivatives, coupling, params, local_coupling, sample_weights
    )
    N = int(x_f.shape[0])

    # Snapshot normalization so update_model=False never mutates model in-place
    saved_norm = (
        None if model.in_mean is None else model.in_mean.copy(),
        None if model.in_inv_std is None else model.in_inv_std.copy(),
        None if model.out_scale is None else model.out_scale.copy(),
        None if model.out_bias is None else model.out_bias.copy(),
    )
    computed_norm: Optional[Dict[str, np.ndarray]] = None

    if auto_normalize:
        in_parts = [x_f]
        if model.n_cvar > 0:
            in_parts.append(
                c_f if c_f is not None else np.zeros((N, model.n_cvar), dtype=np.float32)
            )
        if model.n_lc_channels > 0:
            in_parts.append(
                lc_f
                if lc_f is not None
                else np.zeros((N, model.n_lc_channels), dtype=np.float32)
            )
        if model.n_parm > 0:
            in_parts.append(
                p_f if p_f is not None else np.zeros((N, model.n_parm), dtype=np.float32)
            )
        u_all = np.concatenate(in_parts, axis=1).astype(np.float64)
        in_mean = np.mean(u_all, axis=0)
        in_std = np.maximum(np.std(u_all, axis=0), 1e-3)
        y_f64 = y_f.astype(np.float64)
        out_bias = np.mean(y_f64, axis=0)
        out_scale = np.maximum(np.std(y_f64, axis=0), 1e-3)
        model.set_normalization(
            in_mean=in_mean,
            in_std=in_std,
            out_scale=out_scale,
            out_bias=out_bias,
        )
        computed_norm = {
            "in_mean": model.in_mean.copy(),
            "in_inv_std": model.in_inv_std.copy(),
            "out_scale": model.out_scale.copy(),
            "out_bias": model.out_bias.copy(),
        }

    spec = model.to_neural_ode_spec()
    if auto_normalize and not update_model:
        model.in_mean, model.in_inv_std, model.out_scale, model.out_bias = saved_norm
    cpp_fit = _cpp.fit
    w0 = np.ascontiguousarray(model.weights, dtype=np.float64).copy()

    opt = cpp_fit.CppAdamW(
        w0,
        lr=float(lr),
        weight_decay=float(weight_decay),
        max_grad_norm=float(max_grad_norm),
        warmup_steps=int(warmup_steps),
        total_steps=int(max(1, n_steps)),
    )

    rng = np.random.default_rng(int(seed))
    use_mb = batch_size is not None and 0 < int(batch_size) < N
    bsz = int(batch_size) if use_mb else N

    best_loss = float("inf")
    best_w = w0.copy()
    history_loss: List[float] = []
    history_gnorm: List[float] = []

    for step_i in range(int(n_steps)):
        w_cur = np.asarray(opt.params, dtype=np.float64)
        if use_mb:
            idx = rng.integers(0, N, size=bsz)
            xb = np.ascontiguousarray(x_f[idx], dtype=np.float32)
            yb = np.ascontiguousarray(y_f[idx], dtype=np.float32)
            cb = np.ascontiguousarray(c_f[idx], dtype=np.float32) if c_f is not None else None
            pb = np.ascontiguousarray(p_f[idx], dtype=np.float32) if p_f is not None else None
            lcb = np.ascontiguousarray(lc_f[idx], dtype=np.float32) if lc_f is not None else None
            swb = np.ascontiguousarray(sw_f[idx], dtype=np.float32) if sw_f is not None else None
        else:
            xb, yb, cb, pb, lcb, swb = x_f, y_f, c_f, p_f, lc_f, sw_f

        loss_val, grad_w = cpp_fit.neural_ode_deriv_loss_grad(
            spec,
            w_cur.astype(np.float32),
            xb,
            yb,
            c=cb,
            params=pb,
            lc=lcb,
            sample_weights=swb,
            l2_reg=float(l2_reg),
        )
        loss_f = float(loss_val)
        history_loss.append(loss_f)
        if np.isfinite(loss_f) and loss_f < best_loss and not use_mb:
            best_loss = loss_f
            best_w = w_cur.copy()
        if callback is not None:
            callback(step_i, loss_f, w_cur)
        if np.all(np.isfinite(grad_w)):
            gnorm, _ = opt.step(grad_w)
            history_gnorm.append(float(gnorm))
        else:
            history_gnorm.append(float("nan"))
            break

    w_post = np.asarray(opt.params, dtype=np.float64).copy()
    full_loss_post, _ = cpp_fit.neural_ode_deriv_loss_grad(
        spec,
        w_post.astype(np.float32),
        x_f,
        y_f,
        c=c_f,
        params=p_f,
        lc=lc_f,
        sample_weights=sw_f,
        l2_reg=float(l2_reg),
    )
    if use_mb or float(full_loss_post) <= best_loss:
        best_loss = float(full_loss_post)
        best_w = w_post

    if polish_lbfgs and int(lbfgs_maxiter) > 0:
        def _obj(wv: np.ndarray) -> Tuple[float, np.ndarray]:
            lv, gv = cpp_fit.neural_ode_deriv_loss_grad(
                spec,
                np.ascontiguousarray(wv, dtype=np.float32),
                x_f,
                y_f,
                c=c_f,
                params=p_f,
                lc=lc_f,
                sample_weights=sw_f,
                l2_reg=float(l2_reg),
            )
            lv_f = float(lv)
            history_loss.append(lv_f)
            history_gnorm.append(float(np.linalg.norm(gv)))
            return lv_f, np.ascontiguousarray(gv, dtype=np.float64)

        res = sp_optimize.minimize(
            _obj,
            best_w,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(lbfgs_maxiter), "ftol": 1e-12, "gtol": 1e-9},
        )
        w_cand = np.asarray(res.x, dtype=np.float64)
        cand_loss, _ = cpp_fit.neural_ode_deriv_loss_grad(
            spec,
            w_cand.astype(np.float32),
            x_f,
            y_f,
            c=c_f,
            params=p_f,
            lc=lc_f,
            sample_weights=sw_f,
            l2_reg=float(l2_reg),
        )
        if np.isfinite(cand_loss) and float(cand_loss) < best_loss:
            best_loss = float(cand_loss)
            best_w = w_cand

    if update_model:
        model.set_weights(best_w.astype(np.float32))

    elapsed = time.perf_counter() - t0
    return FitResult(
        params={"model.weights": best_w.copy()},
        theta=best_w.copy(),
        z=best_w.copy(),
        loss=float(best_loss),
        data_loss=float(best_loss),
        prior_loss=0.0,
        success=bool(np.isfinite(best_loss)),
        n_iter=len(history_loss),
        message="fit_neural_ode_derivatives completed",
        history_loss=history_loss,
        history_grad_norm=history_gnorm,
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
    T = int(total_steps)
    if T < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps!r}")
    if float(factor) <= 1.0:
        raise ValueError(f"factor must be > 1.0, got {factor!r}")
    h = max(1, min(T, int(initial)))
    seq: List[int] = [h]
    while seq[-1] < T:
        nxt = min(T, max(seq[-1] + 1, int(round(seq[-1] * float(factor)))))
        # Avoid tiny final tail stage (< 15% jump) by jumping straight to T
        if nxt < T and (T - nxt) <= max(2, int(0.15 * nxt)):
            nxt = T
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
        if sv_name in svars:
            idx = svars.index(sv_name)
            lo_v, hi_v = bvals[0], bvals[1]
            if lo_v is not None and np.isfinite(lo_v) and lo_v > -1e30:
                sv_lo[idx] = float(lo_v)
            if hi_v is not None and np.isfinite(hi_v) and hi_v < 1e30:
                sv_hi[idx] = float(hi_v)
    if np.any(np.isfinite(sv_lo)) or np.any(np.isfinite(sv_hi)):
        return sv_lo, sv_hi
    return None, None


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
    ir = _cpp.ir
    c_arr = np.asarray(coupling, dtype=np.float32)
    if n_cvar <= 0:
        if c_arr.size > 0 and np.any(c_arr != 0.0):
            raise ValueError(
                f"coupling was provided with shape {c_arr.shape}, but model has n_cvar=0"
            )
        return []

    stims: List[Any] = []
    if c_arr.ndim in (3, 4):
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
        for cv in range(n_ch):
            c_cv = np.ascontiguousarray(c_ts[:, cv, :], dtype=np.float32)  # (T_c, B)
            if not np.any(c_cv != 0.0):
                continue
            if n_batch == 1 or np.allclose(c_cv, c_cv[:, :1], rtol=0.0, atol=0.0):
                st = ir.StimSpec()
                st.target = ir.StimTarget.CouplingSlot
                st.target_indices = [cv]
                st.spatial_weights = np.ones(n_batch, dtype=np.float32)
                st.use_analytic_temporal = False
                st.discrete_step_offset = 1
                st.discrete_temporal = np.ascontiguousarray(c_cv[:, 0], dtype=np.float32)
                stims.append(st)
            else:
                for b_i in range(n_batch):
                    col_t = np.ascontiguousarray(c_cv[:, b_i], dtype=np.float32)
                    if not np.any(col_t != 0.0):
                        continue
                    sw_vec = np.zeros(n_batch, dtype=np.float32)
                    sw_vec[b_i] = 1.0
                    st = ir.StimSpec()
                    st.target = ir.StimTarget.CouplingSlot
                    st.target_indices = [cv]
                    st.spatial_weights = sw_vec
                    st.use_analytic_temporal = False
                    st.discrete_step_offset = 1
                    st.discrete_temporal = col_t
                    stims.append(st)
        return stims

    # Constant-in-time coupling
    if c_arr.ndim == 0:
        if allow_partial_channels or n_cvar == 1:
            c_mat = np.full((n_batch, 1), float(c_arr), dtype=np.float32)
        else:
            raise ValueError(
                f"Scalar coupling requires n_cvar=1 (model has n_cvar={n_cvar})"
            )
    elif c_arr.ndim == 1:
        if allow_partial_channels and c_arr.size == n_batch:
            c_mat = c_arr[:, np.newaxis]
        elif c_arr.size == n_cvar:
            c_mat = np.broadcast_to(c_arr[np.newaxis, :], (n_batch, n_cvar))
        elif allow_partial_channels and c_arr.size == 1:
            c_mat = np.broadcast_to(c_arr[np.newaxis, :], (n_batch, 1))
        else:
            raise ValueError(
                f"1D coupling must have length {n_batch} or {n_cvar}, got shape {c_arr.shape}"
            )
    elif c_arr.ndim == 2:
        r0, r1 = int(c_arr.shape[0]), int(c_arr.shape[1])
        if r0 == n_batch and ((1 <= r1 <= n_cvar) if allow_partial_channels else (r1 == n_cvar)):
            c_mat = c_arr
        elif r1 == n_batch and ((1 <= r0 <= n_cvar) if allow_partial_channels else (r0 == n_cvar)):
            c_mat = c_arr.T
        else:
            raise ValueError(
                f"coupling must have shape ({n_batch}, {n_cvar}), ({n_cvar}, {n_batch}), "
                f"({n_cvar},), or (T, {n_cvar}, {n_batch}[, 1]), got {c_arr.shape}"
            )
    else:
        raise ValueError(f"Unsupported coupling ndim={c_arr.ndim} (shape {c_arr.shape})")

    const_eq = ir.EquationSpec(ir.EquationKind.Linear, [0.0, 1.0])
    for cv in range(int(c_mat.shape[1])):
        col = np.ascontiguousarray(c_mat[:, cv], dtype=np.float32)
        if np.any(col != 0.0):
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


def _build_batch_ode_network(
    model: NeuralODE,
    n_batch: int,
    dt: float,
    integrator_kind: Any,
    coupling: Optional[np.ndarray],
    params: Optional[np.ndarray],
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

    if model.n_parm == 0:
        if params is not None:
            if isinstance(params, Mapping):
                if len(params) > 0:
                    raise ValueError(
                        f"Unknown NeuralODE conditioning parameter(s) {sorted(params.keys())}; "
                        "model has no conditioning parameters (n_parm=0)"
                    )
            else:
                p_chk = np.asarray(params)
                if p_chk.size > 0:
                    raise ValueError(
                        f"params was provided with shape {p_chk.shape}, but NeuralODE has n_parm=0"
                    )
    else:
        if params is None:
            p_mat = model.pack_conditioning_params(n_batch)
        elif isinstance(params, Mapping):
            unknown = [k for k in params if k not in model.param_names]
            if unknown:
                raise ValueError(
                    f"Unknown NeuralODE conditioning parameter(s) {unknown}; "
                    f"available: {model.param_names}"
                )
            p_mat = model.pack_conditioning_params(n_batch).copy()
            for j, pname in enumerate(model.param_names):
                if pname in params:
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
        else:
            p_arr = np.asarray(params, dtype=np.float32)
            if not np.all(np.isfinite(p_arr)):
                raise ValueError("params must contain only finite values")
            if p_arr.ndim == 1 and model.n_parm == 1 and p_arr.size == n_batch:
                p_mat = p_arr[:, np.newaxis]
            elif p_arr.ndim == 1 and p_arr.size == model.n_parm:
                p_mat = np.broadcast_to(p_arr[np.newaxis, :], (n_batch, model.n_parm))
            elif p_arr.shape == (n_batch, model.n_parm):
                p_mat = p_arr
            else:
                raise ValueError(
                    f"params must have shape ({n_batch}, {model.n_parm}) or ({model.n_parm},), got {p_arr.shape}"
                )
        sn.params = np.ascontiguousarray(p_mat, dtype=np.float32).ravel()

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

    n_svar = int(model.nvar)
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
    elif x0_arr.ndim == 3:
        if x0_arr.shape[0] != n_svar or x0_arr.shape[2] != 1:
            raise ValueError(
                f"3D initial_states must have shape (n_svar={n_svar}, B, 1), got {x0_arr.shape}"
            )
        x0 = x0_arr
    else:
        raise ValueError(
            f"initial_states must be 1D, 2D, or 3D, got shape {x0_arr.shape}"
        )
    x0 = np.ascontiguousarray(x0, dtype=np.float32)
    if not np.all(np.isfinite(x0)):
        raise ValueError("initial_states must contain only finite values")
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
    ir = _cpp.ir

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
        from tvb.simulator.backend.cpp.ir_adapters import pack_model_params

        work_model = copy.deepcopy(model)
        if params is not None:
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
            n_steps_hint=n_st,
            allow_partial_channels=True,
        )
        if stims:
            sn.stimuli = stims

        ns = ir.NetworkSpec()
        ns.profile = ir.ScientificProfile.UnifiedV2
        ns.coupling_schedule = ir.CouplingStageMode.OncePerStep
        ns.subnets = [sn]

        ms = ir.MonitorSpec()
        ms.kind = ir.MonitorKind.Raw
        ms.scope = ir.MonitorScope.Global
        ms.subnet_idx = 0
        ms.period = dt_f

        net = ir.compile_network(ns)
        plan = ir.plan_monitors(net, [ms])

    runner = ir.IrRunner(net, plan)
    runner.set_initial_state(0, x0)
    (_, y_out), = runner.run(n_st)
    if include_initial:
        return np.concatenate([x0[np.newaxis, ...], y_out], axis=0)
    return y_out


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
    svar_weights: Optional[np.ndarray] = None,
    lr: Union[float, Sequence[float]] = 2e-3,
    n_steps: Union[int, Sequence[int]] = 200,
    weight_decay: float = 1e-4,
    l2_reg: float = 0.0,
    max_grad_norm: float = 5.0,
    warmup_steps: int = 10,
    segment_length: int = 64,
    polish_lbfgs: bool = False,
    lbfgs_maxiter: int = 40,
    update_model: bool = True,
    callback: Optional[Callable[[int, float, np.ndarray], None]] = None,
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
    svar_weights : ndarray or None, optional
        Optional per-state-variable weights of length ``n_svar``.
    lr : float or sequence of float, optional
        AdamW learning rate (shared across stages if scalar, or per-stage if
        sequence matching ``len(horizons)``).
    n_steps : int or sequence of int, optional
        Optimizer iterations (total if int, or per horizon stage if sequence).
    """
    t0 = time.perf_counter()
    tgt = np.asarray(target_states, dtype=np.float64)
    if tgt.ndim == 2:
        tgt = tgt[:, :, np.newaxis, np.newaxis]
    elif tgt.ndim == 3:
        tgt = tgt[:, :, :, np.newaxis]
    elif tgt.ndim != 4 or tgt.shape[3] != 1:
        raise ValueError(
            f"target_states must have shape (T, n_svar, B[, 1]), got {tgt.shape}"
        )
    if tgt.shape[1] != model.nvar:
        raise ValueError(
            f"target_states state dim ({tgt.shape[1]}) != model.nvar ({model.nvar})"
        )

    if initial_states is None:
        if tgt.shape[0] < 2:
            raise ValueError("target_states must have T >= 2 when initial_states is None")
        x0 = np.ascontiguousarray(tgt[0], dtype=np.float32)  # (n_svar, B, 1)
        tgt_steps = np.ascontiguousarray(tgt[1:], dtype=np.float64)
    else:
        x0_arr = np.asarray(initial_states, dtype=np.float32)
        if x0_arr.ndim == 2:
            x0_arr = x0_arr[:, :, np.newaxis]
        if x0_arr.shape != (model.nvar, tgt.shape[2], 1):
            raise ValueError(
                f"initial_states shape {x0_arr.shape} != expected {(model.nvar, tgt.shape[2], 1)}"
            )
        x0 = np.ascontiguousarray(x0_arr, dtype=np.float32)
        tgt_steps = np.ascontiguousarray(tgt, dtype=np.float64)

    T_total = int(tgt_steps.shape[0])
    n_batch = int(tgt_steps.shape[2])

    if horizons is None:
        stage_horizons = [T_total]
    elif isinstance(horizons, str):
        if horizons.lower().strip() != "auto":
            raise ValueError(
                f"Unsupported horizons string {horizons!r}; expected 'auto', sequence of int, or None"
            )
        stage_horizons = list(make_horizon_curriculum(T_total))
    else:
        stage_horizons = [min(T_total, max(1, int(h))) for h in horizons]
        if not stage_horizons:
            stage_horizons = [T_total]

    if isinstance(n_steps, (int, np.integer)):
        per_stage = max(1, int(n_steps) // len(stage_horizons))
        stage_iters = [per_stage for _ in stage_horizons]
        stage_iters[-1] += int(n_steps) - sum(stage_iters)
    else:
        stage_iters = [int(k) for k in n_steps]
        if len(stage_iters) != len(stage_horizons):
            raise ValueError(
                f"len(n_steps)={len(stage_iters)} must match len(horizons)={len(stage_horizons)}"
            )

    if isinstance(lr, (int, float, np.floating, np.integer)):
        stage_lrs = [float(lr) for _ in stage_horizons]
    else:
        stage_lrs = [float(v) for v in lr]
        if len(stage_lrs) != len(stage_horizons):
            raise ValueError(
                f"len(lr)={len(stage_lrs)} must match len(horizons)={len(stage_horizons)}"
            )

    # Align time-varying coupling if provided with full length T_total + 1
    coupling_eff = coupling
    if coupling is not None:
        c_raw = np.asarray(coupling, dtype=np.float32)
        if c_raw.ndim in (3, 4) and initial_states is None and c_raw.shape[0] == T_total + 1:
            coupling_eff = c_raw[:T_total]

    # Optional auto-normalization directly from target trajectories (enables from-scratch training)
    saved_norm = (
        None if model.in_mean is None else model.in_mean.copy(),
        None if model.in_inv_std is None else model.in_inv_std.copy(),
        None if model.out_scale is None else model.out_scale.copy(),
        None if model.out_bias is None else model.out_bias.copy(),
    )
    computed_norm: Optional[Dict[str, np.ndarray]] = None
    if auto_normalize:
        full_traj = (
            tgt
            if initial_states is None
            else np.concatenate([x0[np.newaxis, ...].astype(np.float64), tgt], axis=0)
        )
        dx_est = estimate_time_derivatives(full_traj, dt, order=4 if full_traj.shape[0] >= 5 else 2)
        c_for_norm = coupling_eff
        if c_for_norm is not None:
            c_na = np.asarray(c_for_norm, dtype=np.float32)
            if c_na.ndim in (3, 4) and c_na.shape[0] == full_traj.shape[0] - 1:
                c_for_norm = np.concatenate([c_na, c_na[-1:]], axis=0)
        x_f, y_f, c_f, p_f, lc_f, _ = _flatten_deriv_samples(
            model, full_traj, dx_est, c_for_norm, params, None, None
        )
        u_cols = [x_f]
        if c_f is not None:
            u_cols.append(c_f)
        elif model.n_cvar > 0:
            u_cols.append(np.zeros((x_f.shape[0], model.n_cvar), dtype=np.float32))
        if lc_f is not None:
            u_cols.append(lc_f)
        elif model.n_lc_channels > 0:
            u_cols.append(np.zeros((x_f.shape[0], model.n_lc_channels), dtype=np.float32))
        if p_f is not None:
            u_cols.append(p_f)
        elif model.n_parm > 0:
            u_cols.append(np.zeros((x_f.shape[0], model.n_parm), dtype=np.float32))
        u_mat = np.concatenate(u_cols, axis=1)
        in_mean = np.mean(u_mat, axis=0)
        in_std = np.maximum(np.std(u_mat, axis=0), 1e-3)
        out_bias = np.mean(y_f, axis=0)
        out_scale = np.maximum(np.std(y_f, axis=0), 1e-3)
        model.set_normalization(
            in_mean=in_mean,
            in_std=in_std,
            out_scale=out_scale,
            out_bias=out_bias,
        )
        computed_norm = {
            "in_mean": model.in_mean.copy(),
            "in_inv_std": model.in_inv_std.copy(),
            "out_scale": model.out_scale.copy(),
            "out_bias": model.out_bias.copy(),
        }

    w_sv = None
    if svar_weights is not None:
        ws = np.asarray(svar_weights, dtype=np.float64).ravel()
        if ws.size != model.nvar or np.any(ws < 0.0) or not np.all(np.isfinite(ws)):
            raise ValueError(f"svar_weights must have length {model.nvar} and be finite >= 0")
        if float(np.sum(ws)) <= 0.0:
            raise ValueError("svar_weights must have positive sum")
        w_sv = ws.reshape(1, model.nvar, 1, 1)

    integ_kind = _resolve_integrator_kind(integrator)
    net, plan = _build_batch_ode_network(
        model, n_batch, dt, integ_kind, coupling_eff, params, n_steps_hint=T_total
    )
    if auto_normalize and not update_model:
        model.in_mean, model.in_inv_std, model.out_scale, model.out_bias = saved_norm

    ir = _cpp.ir
    cpp_fit = _cpp.fit

    def _eval_horizon(w_vec: np.ndarray, H: int, compute_grad: bool) -> Tuple[float, Optional[np.ndarray]]:
        w_f32 = np.ascontiguousarray(w_vec, dtype=np.float32)
        cfg = ir.AdjointConfig(
            n_steps=int(H),
            segment_length=int(min(segment_length, H)),
            initial_states=[x0],
            neural_ode_weight_overrides=[ir.SubnetFloatOverride(0, w_f32)],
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
        runner = ir.AdjointRunner(net, plan, cfg)
        fwd = runner.forward()
        y_sim = np.asarray(fwd.outputs[0][1], dtype=np.float64)
        if not np.all(np.isfinite(y_sim)):
            return float("inf"), (np.zeros_like(w_vec) if compute_grad else None)

        y_ref = tgt_steps[:H]
        if loss == "mse":
            w_arr = None if w_sv is None else np.broadcast_to(w_sv, y_sim.shape)
            lv, g_y = cpp_fit.loss_mse_vjp(y_sim, y_ref, w_arr)
        elif loss == "huber":
            if w_sv is None:
                lv, g_y = cpp_fit.loss_huber_vjp(y_sim, y_ref, 1.0)
            else:
                delta = 1.0
                diff = y_sim - y_ref
                abs_d = np.abs(diff)
                quad = abs_d <= delta
                elem_loss = np.where(quad, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta))
                elem_grad = np.where(quad, diff, delta * np.sign(diff))
                w_full = np.broadcast_to(w_sv, y_sim.shape)
                w_sum = float(np.sum(w_full))
                lv = float(np.sum(w_full * elem_loss) / w_sum)
                g_y = (w_full * elem_grad) / w_sum
        else:
            raise ValueError(f"Unsupported loss {loss!r}; expected 'mse' or 'huber'")

        total_loss = float(lv)
        if l2_reg > 0.0:
            total_loss += 0.5 * float(l2_reg) * float(np.dot(w_vec, w_vec))

        if not compute_grad:
            return total_loss, None

        adj_res = runner.backward_from_forward(
            [], [np.ascontiguousarray(g_y, dtype=np.float32)]
        )
        gw = np.asarray(adj_res.grad_neural_ode_weights[0], dtype=np.float64).copy()
        if l2_reg > 0.0:
            gw += float(l2_reg) * w_vec
        return total_loss, gw

    w_cur = np.ascontiguousarray(model.weights, dtype=np.float64).copy()
    history_loss: List[float] = []
    history_gnorm: List[float] = []
    global_step = 0
    best_final_loss = float("inf")
    best_final_w = w_cur.copy()

    for stage_idx, (H, n_it, lr_stage) in enumerate(zip(stage_horizons, stage_iters, stage_lrs)):
        opt = cpp_fit.CppAdamW(
            w_cur,
            lr=float(lr_stage),
            weight_decay=float(weight_decay),
            max_grad_norm=float(max_grad_norm),
            warmup_steps=int(min(warmup_steps, max(0, n_it // 4))),
            total_steps=int(max(1, n_it)),
        )
        stage_best_loss = float("inf")
        stage_best_w = w_cur.copy()

        for _ in range(int(n_it)):
            w_now = np.asarray(opt.params, dtype=np.float64).copy()
            lv, gw = _eval_horizon(w_now, H, compute_grad=True)
            history_loss.append(float(lv))
            if np.isfinite(lv) and lv < stage_best_loss:
                stage_best_loss = float(lv)
                stage_best_w = w_now.copy()
            if callback is not None:
                callback(global_step, float(lv), w_now)
            global_step += 1

            if not np.isfinite(lv) or gw is None or not np.all(np.isfinite(gw)):
                # Recover cleanly to best weights in this stage with reduced step
                opt.set_params(stage_best_w)
                history_gnorm.append(float("nan"))
                break
            gnorm, _ = opt.step(gw)
            history_gnorm.append(float(gnorm))

        w_post = np.asarray(opt.params, dtype=np.float64).copy()
        post_loss, _ = _eval_horizon(w_post, H, compute_grad=False)
        if np.isfinite(post_loss) and post_loss < stage_best_loss:
            stage_best_loss = float(post_loss)
            stage_best_w = w_post
        w_cur = stage_best_w.copy()
        if stage_idx == len(stage_horizons) - 1:
            best_final_loss = stage_best_loss
            best_final_w = stage_best_w.copy()

    if polish_lbfgs and int(lbfgs_maxiter) > 0:
        H_full = stage_horizons[-1]

        def _lbfgs_obj(wv: np.ndarray) -> Tuple[float, np.ndarray]:
            lv, gw = _eval_horizon(np.asarray(wv, dtype=np.float64), H_full, compute_grad=True)
            if not np.isfinite(lv) or gw is None or not np.all(np.isfinite(gw)):
                return 1e30, np.zeros_like(wv, dtype=np.float64)
            history_loss.append(float(lv))
            history_gnorm.append(float(np.linalg.norm(gw)))
            return float(lv), gw

        res = sp_optimize.minimize(
            _lbfgs_obj,
            best_final_w,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(lbfgs_maxiter), "ftol": 1e-12, "gtol": 1e-8},
        )
        w_cand = np.asarray(res.x, dtype=np.float64)
        cand_loss, _ = _eval_horizon(w_cand, H_full, compute_grad=False)
        if np.isfinite(cand_loss) and cand_loss < best_final_loss:
            best_final_loss = float(cand_loss)
            best_final_w = w_cand

    if update_model:
        model.set_weights(best_final_w.astype(np.float32))

    elapsed = time.perf_counter() - t0
    return FitResult(
        params={"model.weights": best_final_w.copy()},
        theta=best_final_w.copy(),
        z=best_final_w.copy(),
        loss=float(best_final_loss),
        data_loss=float(best_final_loss),
        prior_loss=0.0,
        success=bool(np.isfinite(best_final_loss)),
        n_iter=len(history_loss),
        message="fit_neural_ode_trajectories completed",
        history_loss=history_loss,
        history_grad_norm=history_gnorm,
        outputs=[],
        elapsed_seconds=elapsed,
        extra=({"normalization": computed_norm} if computed_norm is not None else {}),
    )


def _locate_neural_ode_on_sim(
    sim_or_net: Any, subnet_name: Optional[str] = None
) -> Tuple[NeuralODE, str, Optional[str]]:
    """Locate a :class:`NeuralODE` instance on a classic Simulator, Mosaic Simulator, or NetworkSet."""
    # Classic Simulator
    if hasattr(sim_or_net, "model") and isinstance(getattr(sim_or_net, "model"), NeuralODE):
        w_path = "model.weights" if subnet_name is None else f"{subnet_name}.weights"
        return sim_or_net.model, w_path, subnet_name

    # Mosaic Simulator or NetworkSet
    nets = getattr(sim_or_net, "nets", sim_or_net)
    subnets = getattr(nets, "subnets", None)
    if subnets is not None:
        matches = [
            (sn.name, sn.model)
            for sn in subnets
            if isinstance(getattr(sn, "model", None), NeuralODE)
            and (subnet_name is None or sn.name == subnet_name)
        ]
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


def fine_tune_neural_ode_whole_brain(
    sim_or_net: Any,
    targets: Sequence[Any],
    *,
    extra_params: Sequence[Any] = (),
    subnet_name: Optional[str] = None,
    weights_path: Optional[str] = None,
    trainable_layers: Optional[Sequence[int]] = None,
    anchor_std: Optional[float] = 0.05,
    anchor_weight: float = 1e-3,
    priors: Sequence[Any] = (),
    warmup_macro_steps: int = 0,
    joint_steps: int = 80,
    lr_macro: float = 1e-2,
    lr_weights: float = 2e-4,
    weight_decay: float = 0.0,
    max_grad_norm: float = 2.0,
    polish_lbfgs: bool = False,
    lbfgs_maxiter: int = 30,
    update_model: bool = True,
    callback: Optional[Callable[[int, float, np.ndarray], None]] = None,
    **problem_kwargs: Any,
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
    """
    from .optimizers import AdamWOptimizer, ScipyOptimizer
    from .params import FitParameter
    from .priors import GaussianPrior
    from .problem import FitProblem

    t0 = time.perf_counter()
    node_model, default_w_path, resolved_sname = _locate_neural_ode_on_sim(
        sim_or_net, subnet_name=subnet_name
    )
    w_path = str(weights_path) if weights_path is not None else default_w_path
    w_pre = np.asarray(node_model.weights, dtype=np.float64).copy()

    # Build parameter list: recognize any alias of the target subnet's weights in extra_params
    extra_list = list(extra_params)
    weight_aliases = {w_path}
    if resolved_sname is None:
        weight_aliases.update({"model.weights", "classic.weights"})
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
    has_macro_params = any(getattr(p, "path", None) != w_path for p in all_params)

    all_priors = list(priors)
    if anchor_std is not None and float(anchor_std) > 0.0:
        all_priors.append(
            GaussianPrior(
                w_path,
                mean=w_pre,
                std=float(anchor_std),
                weight=float(anchor_weight),
            )
        )

    prob = FitProblem(
        sim_or_net,
        targets=list(targets),
        params=all_params,
        priors=all_priors,
        **problem_kwargs,
    )

    z_cur = prob.initial_z()
    hist_loss: List[float] = []
    hist_gnorm: List[float] = []
    last_res: Optional[FitResult] = None

    # Optional Phase 1: warm up macro network params with MLP weights frozen
    if int(warmup_macro_steps) > 0 and has_macro_params:
        prob.freeze([w_path])
        res_macro = AdamWOptimizer(
            lr=float(lr_macro),
            weight_decay=float(weight_decay),
            max_grad_norm=float(max_grad_norm),
            warmup_steps=min(5, max(0, int(warmup_macro_steps) // 4)),
        ).run(prob, z0=z_cur, n_steps=int(warmup_macro_steps), callback=callback)
        z_cur = res_macro.z.copy()
        hist_loss.extend(res_macro.history_loss)
        hist_gnorm.extend(res_macro.history_grad_norm)
        last_res = res_macro
        prob.unfreeze([w_path])

    # Apply layer-selective freeze if requested (e.g., trainable_layers=(-1,))
    if trainable_layers is not None:
        prob.set_neural_ode_trainable_layers(w_path, trainable_layers)

    # Phase 2: Joint fine-tuning with distinct LR for weights vs macro parameters
    if int(joint_steps) > 0:
        if has_macro_params and float(lr_macro) > 0.0:
            base_lr = float(lr_macro)
            mults = {w_path: float(lr_weights) / base_lr}
        else:
            base_lr = float(lr_weights)
            mults = None
        res_joint = AdamWOptimizer(
            lr=base_lr,
            weight_decay=float(weight_decay),
            max_grad_norm=float(max_grad_norm),
            warmup_steps=min(5, max(0, int(joint_steps) // 4)),
            lr_multipliers=mults,
        ).run(prob, z0=z_cur, n_steps=int(joint_steps), callback=callback)
        z_cur = res_joint.z.copy()
        hist_loss.extend(res_joint.history_loss)
        hist_gnorm.extend(res_joint.history_grad_norm)
        last_res = res_joint

    if polish_lbfgs and int(lbfgs_maxiter) > 0:
        res_lb = ScipyOptimizer("L-BFGS-B", maxiter=int(lbfgs_maxiter)).run(
            prob, z0=z_cur, callback=callback
        )
        if last_res is None or (np.isfinite(res_lb.loss) and res_lb.loss <= last_res.loss):
            z_cur = res_lb.z.copy()
            last_res = res_lb
        hist_loss.extend(res_lb.history_loss)
        hist_gnorm.extend(res_lb.history_grad_norm)

    if last_res is None:
        ev = prob.evaluate(z_cur, compute_grad=False)
        last_res = FitResult(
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
            elapsed_seconds=time.perf_counter() - t0,
        )
    else:
        last_res = FitResult(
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
            elapsed_seconds=time.perf_counter() - t0,
        )

    if update_model:
        node_model.apply_fit_result(
            last_res, subnet_name=resolved_sname, weights_path=w_path
        )

    return last_res
