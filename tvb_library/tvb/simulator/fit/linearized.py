# -*- coding: utf-8 -*-
"""Analytical fixed-point, Lyapunov FC, and delay-resolvent PSD warm-starts."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg as sp_linalg
from scipy import optimize as sp_optimize
from scipy import sparse as sp_sparse

from tvb.simulator.backend.cpp import _cpp

_ir = _cpp.ir


def _static_linear_coupling(weights: np.ndarray, a_gain: float, b_shift: float, x_cvar: np.ndarray) -> np.ndarray:
    """Evaluate zero-delay static linear coupling ``a_gain * (W @ x_cvar) + b_shift``."""
    return float(a_gain) * (weights @ x_cvar) + float(b_shift)


def _dense_sq_matrix(mat: Optional[Any], n_nodes: int) -> Optional[np.ndarray]:
    if mat is None:
        return None
    if sp_sparse.issparse(mat):
        arr = np.asarray(mat.toarray(), dtype=np.float64)
    else:
        arr = np.ascontiguousarray(mat, dtype=np.float64)
    if arr.shape != (n_nodes, n_nodes):
        raise ValueError(f"Expected ({n_nodes}, {n_nodes}) matrix, got {arr.shape}")
    return arr


class LinearizedMoments:
    """Millisecond linearized Phase-0 warm-starts using ``_cpp.ir.eval_model_jacobian``.

    Uses forward-mode C++ model Jacobians in ``float64`` to find equilibrium points
    $f(x^*, c^*) = 0$, construct the linearized network Jacobian $A(\\theta)$,
    solve continuous Lyapunov covariance equations for resting FC, and compute
    frequency-domain delay-resolvent PSDs $S_{xx}(\\omega)$.
    """

    @staticmethod
    def find_fixed_point(
        model_name: str,
        x_init: np.ndarray,
        params: np.ndarray,
        *,
        weights: Optional[np.ndarray] = None,
        local_coupling: Optional[Any] = None,
        cvar_idx: int = 0,
        coupling_a: float = 1.0,
        coupling_b: float = 0.0,
        coupling_scale: float = 1.0,
        state_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
        tol: float = 1e-9,
        max_iter: int = 40,
        damping: float = 1e-6,
    ) -> Tuple[np.ndarray, bool]:
        """Damped Newton solver for ``dfun(x*, c(x*), lc(x*)) = 0`` using C++ Jacobians."""
        info = _ir.find_model_by_name(model_name)
        if info is None:
            raise ValueError(f"Unknown model {model_name!r}")
        x = np.ascontiguousarray(x_init, dtype=np.float64).copy()
        if x.ndim != 3:
            raise ValueError(f"x_init must be 3D (n_svar, n_nodes, n_modes), got {x.shape}")
        n_svar, n_nodes, n_modes = x.shape
        if n_modes != 1:
            raise ValueError("LinearizedMoments.find_fixed_point supports single-mode models")
        p_arr = np.ascontiguousarray(params, dtype=np.float64)
        w_mat = (
            _dense_sq_matrix(weights, n_nodes)
            if weights is not None
            else np.zeros((n_nodes, n_nodes), dtype=np.float64)
        )
        lc_mat = _dense_sq_matrix(local_coupling, n_nodes)
        cvar_idx_i = int(cvar_idx)
        if cvar_idx_i < 0 or cvar_idx_i >= n_svar:
            raise ValueError(f"cvar_idx={cvar_idx_i} out of range [0, {n_svar})")
        dim = n_svar * n_nodes

        def _clip_state(arr: np.ndarray) -> np.ndarray:
            if state_bounds is None:
                return arr
            lo, hi = state_bounds
            return np.clip(arr, -np.inf if lo is None else float(lo), np.inf if hi is None else float(hi))

        def _make_c_lc(x_cur: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
            c_arr = np.zeros((max(1, int(info.n_cvar)), n_nodes, 1), dtype=np.float64)
            c_arr[0, :, 0] = coupling_scale * (
                coupling_a * (w_mat @ x_cur[cvar_idx_i, :, 0]) + coupling_b
            )
            lc_arr = None
            if lc_mat is not None and int(info.n_lc_channels) > 0:
                lc_arr = np.zeros((int(info.n_lc_channels), n_nodes, 1), dtype=np.float64)
                lc_arr[0, :, 0] = lc_mat @ x_cur[cvar_idx_i, :, 0]
            return c_arr, lc_arr

        x = _clip_state(x)
        for _ in range(max_iter):
            c_arr, lc_arr = _make_c_lc(x)
            res = _ir.eval_model_jacobian(
                model_name, x, c_arr, p_arr, lc=lc_arr, wrt="all", dtype="float64"
            )
            f = np.asarray(res["dx"], dtype=np.float64)[:, :, 0].ravel()  # (S*N,)
            if not np.all(np.isfinite(f)):
                return x, False
            norm_f = float(np.linalg.norm(f))
            if norm_f < tol:
                return x, True

            Jx = np.asarray(res["J_x"], dtype=np.float64)  # (N, M, S, S)
            Jc = np.asarray(res["J_c"], dtype=np.float64)  # (N, M, S, C)
            Jlc = (
                np.asarray(res["J_lc"], dtype=np.float64)
                if "J_lc" in res and lc_mat is not None
                else None
            )
            A = np.zeros((dim, dim), dtype=np.float64)
            for j in range(n_nodes):
                for r in range(n_svar):
                    for s_col in range(n_svar):
                        A[r * n_nodes + j, s_col * n_nodes + j] += float(Jx[j, 0, r, s_col])
                    jc_val = float(Jc[j, 0, r, 0]) * coupling_scale * coupling_a
                    if jc_val != 0.0:
                        for k in range(n_nodes):
                            A[r * n_nodes + j, cvar_idx_i * n_nodes + k] += jc_val * w_mat[j, k]
                    if Jlc is not None and lc_mat is not None:
                        jlc_val = float(Jlc[j, 0, r, 0])
                        if jlc_val != 0.0:
                            for k in range(n_nodes):
                                A[r * n_nodes + j, cvar_idx_i * n_nodes + k] += jlc_val * lc_mat[j, k]

            reg = damping * np.eye(dim, dtype=np.float64)
            try:
                step = np.linalg.solve(A - reg, -f)
            except np.linalg.LinAlgError:
                step, _, _, _ = np.linalg.lstsq(A - reg, -f, rcond=None)
            if not np.all(np.isfinite(step)):
                return x, False

            # Backtracking line search ensuring finite Jacobian progress
            alpha = 1.0
            accepted = False
            while alpha >= 1e-4:
                x_cand = x.copy()
                x_cand[:, :, 0] += alpha * step.reshape(n_svar, n_nodes)
                x_cand = _clip_state(x_cand)
                c_cand, lc_cand = _make_c_lc(x_cand)
                r_c = _ir.eval_model_jacobian(
                    model_name, x_cand, c_cand, p_arr, lc=lc_cand, wrt="state", dtype="float64"
                )
                f_c = np.asarray(r_c["dx"], dtype=np.float64)[:, :, 0].ravel()
                if np.all(np.isfinite(f_c)) and float(np.linalg.norm(f_c)) < norm_f:
                    x = x_cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                return x, False

        return x, False

    @staticmethod
    def network_jacobian(
        model_name: str,
        x_star: np.ndarray,
        params: np.ndarray,
        weights: np.ndarray,
        *,
        local_coupling: Optional[Any] = None,
        cvar_idx: int = 0,
        coupling_a: float = 1.0,
        coupling_b: float = 0.0,
        coupling_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(A0_local_and_diag, A_coupling)`` in ms^-1 such that ``A = A0 + A_coupling``."""
        info = _ir.find_model_by_name(model_name)
        if info is None:
            raise ValueError(f"Unknown model {model_name!r}")
        x = np.ascontiguousarray(x_star, dtype=np.float64)
        if x.ndim != 3:
            raise ValueError(f"x_star must be 3D (n_svar, n_nodes, n_modes), got {x.shape}")
        n_svar, n_nodes, n_modes = x.shape
        if n_modes != 1:
            raise ValueError("LinearizedMoments.network_jacobian requires n_modes == 1")
        p_arr = np.ascontiguousarray(params, dtype=np.float64)
        w_mat = _dense_sq_matrix(weights, n_nodes)
        lc_mat = _dense_sq_matrix(local_coupling, n_nodes)
        cvar_idx_i = int(cvar_idx)
        if cvar_idx_i < 0 or cvar_idx_i >= n_svar:
            raise ValueError(f"cvar_idx={cvar_idx_i} out of range [0, {n_svar})")

        c_arr = np.zeros((max(1, int(info.n_cvar)), n_nodes, 1), dtype=np.float64)
        c_arr[0, :, 0] = coupling_scale * (
            coupling_a * (w_mat @ x[cvar_idx_i, :, 0]) + coupling_b
        )
        lc_arr = None
        if lc_mat is not None and int(info.n_lc_channels) > 0:
            lc_arr = np.zeros((int(info.n_lc_channels), n_nodes, 1), dtype=np.float64)
            lc_arr[0, :, 0] = lc_mat @ x[cvar_idx_i, :, 0]
        res = _ir.eval_model_jacobian(
            model_name, x, c_arr, p_arr, lc=lc_arr, wrt="all", dtype="float64"
        )
        Jx = np.asarray(res["J_x"], dtype=np.float64)
        if Jx.ndim != 4:
            raise ValueError("network_jacobian does not support mode-coupled 3D Jacobians")
        Jc = np.asarray(res["J_c"], dtype=np.float64)
        Jlc = (
            np.asarray(res["J_lc"], dtype=np.float64)
            if "J_lc" in res and lc_mat is not None
            else None
        )
        dim = n_svar * n_nodes
        A0 = np.zeros((dim, dim), dtype=np.float64)
        Ac = np.zeros((dim, dim), dtype=np.float64)
        for j in range(n_nodes):
            for r in range(n_svar):
                for sc in range(n_svar):
                    A0[r * n_nodes + j, sc * n_nodes + j] = float(Jx[j, 0, r, sc])
                jc_val = float(Jc[j, 0, r, 0]) * coupling_scale * coupling_a
                if jc_val != 0.0:
                    for k in range(n_nodes):
                        Ac[r * n_nodes + j, cvar_idx_i * n_nodes + k] += jc_val * w_mat[j, k]
                if Jlc is not None and lc_mat is not None:
                    jlc_val = float(Jlc[j, 0, r, 0])
                    if jlc_val != 0.0:
                        for k in range(n_nodes):
                            A0[r * n_nodes + j, cvar_idx_i * n_nodes + k] += jlc_val * lc_mat[j, k]
        return A0, Ac

    @staticmethod
    def lyapunov_fc(
        A: np.ndarray,
        noise_cov: np.ndarray,
        *,
        obs_svar: int = 0,
        n_nodes: Optional[int] = None,
    ) -> np.ndarray:
        """Solve ``A Sigma + Sigma A^T + Q = 0`` and return normalized FC matrix."""
        A64 = np.ascontiguousarray(A, dtype=np.float64)
        Q64 = np.ascontiguousarray(noise_cov, dtype=np.float64)
        dim = A64.shape[0]
        if A64.ndim != 2 or A64.shape[1] != dim:
            raise ValueError(f"lyapunov_fc requires square 2D A matrix, got {A64.shape}")
        if Q64.shape != (dim, dim):
            raise ValueError(f"lyapunov_fc noise_cov shape {Q64.shape} != ({dim}, {dim})")
        N = int(n_nodes) if n_nodes is not None else dim
        if N <= 0 or dim % N != 0:
            raise ValueError(f"lyapunov_fc invalid n_nodes={N} for Jacobian dim={dim}")
        n_svar_eff = dim // N
        obs_svar_i = int(obs_svar)
        if obs_svar_i < 0 or obs_svar_i >= n_svar_eff:
            raise ValueError(f"obs_svar={obs_svar_i} out of range [0, {n_svar_eff})")
        sigma = sp_linalg.solve_continuous_lyapunov(A64, -Q64)
        sigma = 0.5 * (sigma + sigma.T)
        i0 = obs_svar_i * N
        sub = sigma[i0 : i0 + N, i0 : i0 + N]
        d = np.sqrt(np.maximum(np.diag(sub), 1e-12))
        fc = sub / np.outer(d, d)
        np.fill_diagonal(fc, 1.0)
        return fc

    @staticmethod
    def analytical_psd(
        A0: np.ndarray,
        noise_cov: np.ndarray,
        freqs_hz: np.ndarray,
        *,
        A_delayed_edges: Optional[Sequence[Tuple[int, int, float, float]]] = None,
        Ac_full: Optional[np.ndarray] = None,
        obs_svar: int = 0,
        n_nodes: Optional[int] = None,
        time_unit: str = "ms",
    ) -> np.ndarray:
        """Compute two-sided frequency-domain auto-PSD via delay resolvent.

        Args:
            A0: Intrinsic node Jacobian matrix. By default (``time_unit="ms"``),
                units are ms^-1 matching TVB ``dfun`` Jacobians, which are scaled
                by 10^3 to s^-1 to match ``freqs_hz`` in Hz.
            noise_cov: Process noise covariance matrix (units matching ``A0``).
            freqs_hz: Frequencies in Hz.
            A_delayed_edges: Optional delayed coupling edges ``(row, col, gain, delay)``.
                Added additively to ``Ac_full`` if both are supplied. ``gain`` uses
                ``time_unit^-1`` and ``delay`` uses ``time_unit`` (ms by default).
            Ac_full: Optional instantaneous coupling Jacobian (same units as ``A0``).
            time_unit: ``"ms"`` (default for TVB Jacobians) or ``"s"``.
        """
        if time_unit == "ms":
            unit_scale = 1e3
            tau_scale = 1e-3
        elif time_unit == "s":
            unit_scale = 1.0
            tau_scale = 1.0
        else:
            raise ValueError(f"time_unit must be 'ms' or 's', got {time_unit!r}")

        A0_64 = np.ascontiguousarray(A0, dtype=np.complex128) * unit_scale
        Q64 = np.ascontiguousarray(noise_cov, dtype=np.complex128) * unit_scale
        Ac_mat = (
            np.asarray(Ac_full, dtype=np.complex128) * unit_scale
            if Ac_full is not None
            else None
        )
        dim = A0_64.shape[0]
        if A0_64.ndim != 2 or A0_64.shape[1] != dim:
            raise ValueError(f"analytical_psd requires square 2D A0 matrix, got {A0_64.shape}")
        if Q64.shape != (dim, dim):
            raise ValueError(f"analytical_psd noise_cov shape {Q64.shape} != ({dim}, {dim})")
        N = int(n_nodes) if n_nodes is not None else dim
        if N <= 0 or dim % N != 0:
            raise ValueError(f"analytical_psd invalid n_nodes={N} for Jacobian dim={dim}")
        n_svar_eff = dim // N
        obs_svar_i = int(obs_svar)
        if obs_svar_i < 0 or obs_svar_i >= n_svar_eff:
            raise ValueError(f"obs_svar={obs_svar_i} out of range [0, {n_svar_eff})")
        i0 = obs_svar_i * N
        freqs = np.asarray(freqs_hz, dtype=np.float64)
        eye = np.eye(dim, dtype=np.complex128)
        psd = np.zeros((freqs.size, N), dtype=np.float64)

        for fi, f in enumerate(freqs):
            w = 2.0 * np.pi * float(f)
            Aw = A0_64.copy()
            if Ac_mat is not None:
                Aw += Ac_mat
            if A_delayed_edges is not None:
                for row_i, col_j, gain_val, tau_val in A_delayed_edges:
                    Aw[row_i, col_j] += (
                        float(gain_val) * unit_scale * np.exp(-1j * w * (float(tau_val) * tau_scale))
                    )
            R = (1j * w) * eye - Aw
            Rinv = np.linalg.solve(R, eye)
            Sxx = Rinv @ Q64 @ Rinv.conj().T
            psd[fi, :] = np.real(np.diag(Sxx))[i0 : i0 + N]
        return psd

    @classmethod
    def warmstart_fc(
        cls,
        model_name: str,
        target_fc: np.ndarray,
        weights: np.ndarray,
        base_params: np.ndarray,
        x_guess: np.ndarray,
        *,
        optimize_param_indices: Sequence[int] = (),
        fit_coupling_a: bool = True,
        init_coupling_a: float = 0.5,
        cvar_idx: int = 0,
        obs_svar: int = 0,
        noise_var: float = 1e-4,
        noise_cov: Optional[np.ndarray] = None,
        local_coupling: Optional[Any] = None,
        maxiter: int = 40,
    ) -> Dict[str, Any]:
        """Fast Phase-0 linearized FC parameter warm-start using Nelder-Mead."""
        info = _ir.find_model_by_name(model_name)
        if info is None:
            raise ValueError(f"Unknown model {model_name!r}")
        target_fc = np.asarray(target_fc, dtype=np.float64)
        w_mat = np.asarray(weights, dtype=np.float64)
        N = w_mat.shape[0]
        if w_mat.shape != (N, N) or target_fc.shape != (N, N):
            raise ValueError(f"weights and target_fc must have shape ({N}, {N})")
        x_arr = np.asarray(x_guess, dtype=np.float64)
        if x_arr.ndim != 3 or x_arr.shape[1] != N or x_arr.shape[2] != 1:
            raise ValueError(f"x_guess must have shape (n_svar, {N}, 1), got {x_arr.shape}")
        tril = np.tril_indices(N, -1)
        tgt_vec = target_fc[tril]
        opt_pidx = [int(i) for i in optimize_param_indices]

        bp_in = np.asarray(base_params, dtype=np.float64)
        is_1d = bp_in.ndim == 1
        bp_2d = (
            np.broadcast_to(bp_in[None, :], (N, bp_in.shape[0])).copy()
            if is_1d
            else np.ascontiguousarray(bp_in, dtype=np.float64).copy()
        )
        for idx in opt_pidx:
            if idx < 0 or idx >= bp_2d.shape[1]:
                raise IndexError(f"optimize_param_indices entry {idx} out of range for n_parm={bp_2d.shape[1]}")
        dim_a = x_arr.shape[0] * N
        Q_fixed = (
            _dense_sq_matrix(noise_cov, dim_a)
            if noise_cov is not None
            else (float(noise_var) * np.eye(dim_a, dtype=np.float64))
        )

        v0: List[float] = []
        for idx in opt_pidx:
            v0.append(float(np.mean(bp_2d[:, idx])))
        if fit_coupling_a:
            v0.append(float(init_coupling_a))
        theta_init = np.array(v0, dtype=np.float64)

        def _loss(v):
            p = bp_2d.copy()
            for k, pidx in enumerate(opt_pidx):
                p[:, pidx] = float(v[k])
            ca = float(v[len(opt_pidx)]) if fit_coupling_a else float(init_coupling_a)
            try:
                xs, ok = cls.find_fixed_point(
                    model_name,
                    x_arr,
                    p,
                    weights=w_mat,
                    local_coupling=local_coupling,
                    cvar_idx=cvar_idx,
                    coupling_a=ca,
                )
                if not ok:
                    return 1e6
                A0, Ac = cls.network_jacobian(
                    model_name,
                    xs,
                    p,
                    w_mat,
                    local_coupling=local_coupling,
                    cvar_idx=cvar_idx,
                    coupling_a=ca,
                )
                A = A0 + Ac
                evals = np.linalg.eigvals(A)
                if np.max(np.real(evals)) >= -1e-4:
                    return 1e6 + 1e3 * float(np.max(np.real(evals)))
                fc = cls.lyapunov_fc(A, Q_fixed, obs_svar=obs_svar, n_nodes=N)
                diff = fc[tril] - tgt_vec
                return float(np.mean(diff * diff))
            except (np.linalg.LinAlgError, ValueError):
                return 1e6

        res = sp_optimize.minimize(
            _loss, theta_init, method="Nelder-Mead", options={"maxiter": int(maxiter)}
        )
        out_p_2d = bp_2d.copy()
        for k, pidx in enumerate(opt_pidx):
            out_p_2d[:, pidx] = float(res.x[k])
        ca_out = float(res.x[len(opt_pidx)]) if fit_coupling_a else float(init_coupling_a)
        return {
            "params": out_p_2d[0].copy() if is_1d else out_p_2d,
            "param_vector": out_p_2d[0].copy(),
            "coupling_a": ca_out,
            "fc_mse": float(res.fun),
            "success": bool(res.success),
        }
