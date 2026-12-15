# -*- coding: utf-8 -*-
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

"""NumPy reference interpreter for the 20-op PR #820 training tape.

Supports both ``dtype=np.float32`` (CPU backend) and ``dtype=np.float64``
(central finite-difference gradient oracle). All intermediate reductions,
exponentials, logarithms, and softplus evaluations stay in ``arena.dtype``.

Conventions
-----------
* ``PID_ROPE`` rotates interleaved adjacent pairs ``(2k, 2k + 1)`` along the
  head dimension ``D`` of ``(B, T, H, D)`` using ``theta = (t + t_offset) *
  base_freq ** (-2k / D)``.
* ``PID_CONV2D_3X3`` uses NCHW layout with zero-padding ``pad = 1``, so
  ``H_out = (H_in - 1) // stride + 1`` and ``W_out = (W_in - 1) // stride + 1``.
* ``PID_FOVEA_POLAR`` samples ``img (B, C, H_img, W_img)`` around ``gaze (B, 2)``
  in normalized ``[-1, 1]`` ``(x, y)`` coordinates (``align_corners=True``),
  with ring midpoints ``u = (r + 0.5) / n_rings`` and exponential/linear
  mapping ``r = r_max * expm1(alpha_r * u) / expm1(alpha_r)``.
* ``PID_BOLD_STEP`` uses SoA state layout ``(5, N)``:
  ``state_in = [x, s, f, v, q]`` -> ``state_out = [s', f', v', q', bold]``,
  with smooth positive floor ``0.5 * (u + sqrt(u^2 + 1e-6)) + 1e-3`` and
  classical Friston/Obata readout ``k1 = 7 * E0, k2 = 2, k3 = 2 * E0 - 0.2``.
* ``PID_HAZARD_NLL`` takes logits ``z (B, T)`` and ``obs (B, 2)`` holding
  ``(t_obs, censored)`` per row (where ``t_obs < 0`` gives zero NLL/grad).
"""

from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

from . import ops as O

_GELU_C = np.sqrt(2.0 / np.pi)
_BW_K1_FACTOR = 4.3 * 40.3 * 0.04
_BW_K2_FACTOR = 0.5 * 25.0 * 0.04
_BW_K3 = 0.5


def _gelu(x: np.ndarray) -> np.ndarray:
    c = x.dtype.type(_GELU_C)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = x.dtype.type(_GELU_C)
    u = c * (x + 0.044715 * x * x * x)
    t = np.tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0.0
    z = np.where(pos, np.exp(-np.where(pos, x, 0.0)), np.exp(np.where(pos, 0.0, x)))
    return np.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def _bcast_slice(arena: np.ndarray, off: int, n_src: int, n: int) -> np.ndarray:
    src = arena[off : off + n_src]
    if n_src == n:
        return src
    if n % n_src == 0:
        return np.tile(src, n // n_src)
    return src[np.arange(n) % n_src]


def _write_or_acc(dst: np.ndarray, val: np.ndarray, acc: bool) -> None:
    val_dt = np.asarray(val, dtype=dst.dtype)
    if acc:
        dst += val_dt
    else:
        dst[...] = val_dt


def _conv2d_pad_x(x: np.ndarray, H_out: int, W_out: int, stride: int) -> np.ndarray:
    _, _, H_in, W_in = x.shape
    pad_h_hi = max(1, (H_out - 1) * stride + 2 - H_in)
    pad_w_hi = max(1, (W_out - 1) * stride + 2 - W_in)
    return np.pad(x, ((0, 0), (0, 0), (1, pad_h_hi), (1, pad_w_hi)), mode="constant")


def _fovea_offsets(
    n_rings: int, n_rays: int, r_max: float, alpha_r: float, dt: type
) -> tuple[np.ndarray, np.ndarray]:
    u = (np.arange(n_rings, dtype=dt) + dt(0.5)) / dt(max(1, n_rings))
    if abs(alpha_r) > 1e-4:
        a = dt(alpha_r)
        radii = dt(r_max) * np.expm1(a * u) / np.expm1(a)
    else:
        radii = dt(r_max) * u
    angles = (dt(2.0 * np.pi) / dt(max(1, n_rays))) * np.arange(n_rays, dtype=dt)
    dx = radii[:, None] * np.cos(angles)[None, :]
    dy = radii[:, None] * np.sin(angles)[None, :]
    return dx, dy


def _pos_floor(u: np.ndarray, dt: type) -> np.ndarray:
    return dt(0.5) * (u + np.sqrt(u * u + dt(1.0e-6))) + dt(1.0e-3)


def _pos_floor_grad(u: np.ndarray, dt: type) -> np.ndarray:
    return dt(0.5) * (dt(1.0) + u / np.sqrt(u * u + dt(1.0e-6)))


def _bold_coeffs(E0: float, dt: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e0 = dt(E0)
    k1 = dt(7.0) * e0
    k2 = dt(2.0)
    k3 = dt(2.0) * e0 - dt(0.2)
    return k1, k2, k3


def run_cmds(
    cmds: Sequence[O.Cmd],
    static: np.ndarray,
    arena: np.ndarray,
    mf: np.ndarray,
    out: np.ndarray,
) -> None:
    """Execute a 20-op command stream over NumPy arenas (float32 or float64)."""
    f = O.bits_f
    dt = arena.dtype.type
    for c in cmds:
        a = c.args
        p = c.pid

        if p == O.PID_UN:
            oa, oc, n, op_flags, al, be = a[:6]
            alpha = dt(f(al))
            beta = dt(f(be))
            acc = (op_flags & O.ACC) != 0
            op = op_flags & 0xFF
            if op == O.U_AFFINE:
                if math.isclose(float(alpha), 0.0, abs_tol=0.0):
                    r = np.full(n, beta, dtype=dt)
                else:
                    r = alpha * arena[oa : oa + n] + beta
            else:
                x = arena[oa : oa + n]
                if op == O.U_TANH:
                    r = np.tanh(x)
                elif op == O.U_RELU:
                    r = np.maximum(x, 0.0)
                elif op == O.U_GELU:
                    r = _gelu(x)
                elif op == O.U_SIGMOID:
                    r = _sigmoid(x)
                elif op == O.U_SILU:
                    r = x * _sigmoid(x)
                elif op == O.U_EXP:
                    r = np.exp(x)
                elif op == O.U_LOG:
                    r = np.log(x)
                elif op == O.U_SQUARE:
                    r = x * x
                elif op == O.U_SQRT:
                    r = np.sqrt(x)
                elif op == O.U_SOFTPLUS:
                    r = _softplus(x)
                else:
                    raise ValueError(f"Unknown UN sub-op {op}")
            _write_or_acc(arena[oc : oc + n], r, acc)

        elif p == O.PID_BIN:
            oa, ob, oc, n, op_flags, nb, al, na = a[:8]
            alpha = dt(f(al))
            acc = (op_flags & O.ACC) != 0
            op = op_flags & 0xFF
            na = na or n
            nb = nb or n
            x = _bcast_slice(arena, oa, na, n)
            y = _bcast_slice(arena, ob, nb, n)
            if op == O.B_ADD:
                r = x + alpha * y
            elif op == O.B_SUB:
                r = x - alpha * y
            elif op == O.B_MUL:
                r = alpha * x * y
            elif op == O.B_DIV:
                r = alpha * x / y
            elif op == O.B_TANH_BWD:
                r = alpha * x * (1.0 - y * y)
            elif op == O.B_RELU_BWD:
                r = alpha * x * (y > 0.0)
            elif op == O.B_GELU_BWD:
                r = alpha * x * _gelu_grad(y)
            elif op == O.B_SIG_BWD:
                r = alpha * x * y * (1.0 - y)
            elif op == O.B_SILU_BWD:
                s = _sigmoid(y)
                r = alpha * x * s * (1.0 + y * (1.0 - s))
            elif op == O.B_SOFTPLUS_BWD:
                r = alpha * x * _sigmoid(y)
            else:
                raise ValueError(f"Unknown BIN sub-op {op}")
            _write_or_acc(arena[oc : oc + n], r, acc)

        elif p == O.PID_LN:
            ox, og, ob, oy, os_, rows, cols, eps_bits = a[:8]
            eps = dt(O.LN_EPS if eps_bits == 0 else f(eps_bits))
            x = arena[ox : ox + rows * cols].reshape(rows, cols)
            mu = x.mean(axis=1, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
            rs = 1.0 / np.sqrt(var + eps)
            gamma = arena[og : og + cols] if og != O.NO_BIAS else np.ones(cols, dtype=dt)
            beta = arena[ob : ob + cols] if ob != O.NO_BIAS else np.zeros(cols, dtype=dt)
            y = (x - mu) * rs * gamma + beta
            arena[oy : oy + rows * cols] = y.reshape(-1).astype(dt)
            st = arena[os_ : os_ + 2 * rows].reshape(rows, 2)
            st[:, 0] = mu[:, 0]
            st[:, 1] = rs[:, 0]

        elif p == O.PID_LN_BWD:
            ox, og, ody, odx_or_odg, ostats, rows, cols, mode, acc, odb = a[:10]
            x = arena[ox : ox + rows * cols].reshape(rows, cols)
            st = arena[ostats : ostats + 2 * rows].reshape(rows, 2)
            dy = arena[ody : ody + rows * cols].reshape(rows, cols)
            xh = (x - st[:, :1]) * st[:, 1:2]
            if mode == 0:
                gamma = arena[og : og + cols] if og != O.NO_BIAS else np.ones(cols, dtype=dt)
                g = dy * gamma
                dx = st[:, 1:2] * (
                    g - g.mean(axis=1, keepdims=True) - xh * (g * xh).mean(axis=1, keepdims=True)
                )
                _write_or_acc(arena[odx_or_odg : odx_or_odg + rows * cols], dx.reshape(-1), bool(acc))
            elif mode == 1:
                if odx_or_odg != O.NO_BIAS:
                    dg = (dy * xh).sum(axis=0)
                    _write_or_acc(arena[odx_or_odg : odx_or_odg + cols], dg, bool(acc))
                if odb != O.NO_BIAS:
                    db = dy.sum(axis=0)
                    _write_or_acc(arena[odb : odb + cols], db, bool(acc))
            else:
                raise ValueError(f"Unknown LN_BWD mode {mode}")

        elif p == O.PID_SMAX:
            mode_flags, ox_or_oy, oy_or_ody, odx, rows, cols, sc_bits, seq_q, acc = a[:9]
            mode = mode_flags & 1
            causal = (mode_flags & O.SMAX_CAUSAL) != 0
            scale = dt(f(sc_bits))
            if causal:
                sq = seq_q if seq_q > 0 else cols
                r_idx = np.arange(rows)[:, None] % sq
                c_idx = np.arange(cols)[None, :]
                masked = c_idx > r_idx
            else:
                masked = None

            if mode == 0:
                x = arena[ox_or_oy : ox_or_oy + rows * cols].reshape(rows, cols) * scale
                if masked is not None:
                    x_eff = np.where(masked, -np.inf, x)
                    mx = x_eff.max(axis=1, keepdims=True)
                    e = np.where(masked, 0.0, np.exp(x_eff - mx))
                else:
                    e = np.exp(x - x.max(axis=1, keepdims=True))
                y = e / e.sum(axis=1, keepdims=True)
                arena[oy_or_ody : oy_or_ody + rows * cols] = y.reshape(-1).astype(dt)
            else:
                y = arena[ox_or_oy : ox_or_oy + rows * cols].reshape(rows, cols)
                dy = arena[oy_or_ody : oy_or_ody + rows * cols].reshape(rows, cols)
                if masked is not None:
                    y_eff = np.where(masked, 0.0, y)
                    dot = (dy * y_eff).sum(axis=1, keepdims=True)
                    dx = np.where(masked, 0.0, scale * y_eff * (dy - dot))
                else:
                    dx = scale * y * (dy - (dy * y).sum(axis=1, keepdims=True))
                _write_or_acc(arena[odx : odx + rows * cols], dx.reshape(-1), bool(acc))

        elif p == O.PID_GEMM:
            oa, ob, oc, M, N, K, batch, fl, al_bits = a[:9]
            alpha = dt(f(al_bits))
            bA = 1 if (fl & O.G_BCAST_A) else batch
            bB = 1 if (fl & O.G_BCAST_B) else batch
            A = arena[oa : oa + bA * M * K]
            A = A.reshape(bA, K, M).transpose(0, 2, 1) if (fl & O.G_TA) else A.reshape(bA, M, K)
            B = arena[ob : ob + bB * K * N]
            B = B.reshape(bB, N, K).transpose(0, 2, 1) if (fl & O.G_TB) else B.reshape(bB, K, N)
            R = alpha * np.matmul(A, B)
            C = arena[oc : oc + batch * M * N].reshape(batch, M, N)
            _write_or_acc(C, R, bool(fl & O.G_ACC))

        elif p == O.PID_ROPE:
            ox, oy, B, T, H, D, base_freq_bits, mode_acc, t_offset = a[:9]
            mode = mode_acc & 1
            acc = (mode_acc & O.ACC) != 0
            base_freq = dt(10000.0 if base_freq_bits == 0 else f(base_freq_bits))
            half = D // 2
            k = np.arange(half, dtype=dt)
            inv_freq = np.power(base_freq, -2.0 * k / dt(D))
            pos = np.arange(T, dtype=dt) + dt(t_offset)
            theta = pos[:, None] * inv_freq[None, :]
            cs = np.cos(theta)[None, :, None, :]
            sn = np.sin(theta)[None, :, None, :]
            x_arr = arena[ox : ox + B * T * H * D].reshape(B, T, H, D)
            x0 = x_arr[..., 0::2]
            x1 = x_arr[..., 1::2]
            out_arr = np.empty_like(x_arr)
            if mode == 0:
                out_arr[..., 0::2] = x0 * cs - x1 * sn
                out_arr[..., 1::2] = x0 * sn + x1 * cs
            else:
                out_arr[..., 0::2] = x0 * cs + x1 * sn
                out_arr[..., 1::2] = -x0 * sn + x1 * cs
            _write_or_acc(arena[oy : oy + B * T * H * D], out_arr.reshape(-1), acc)

        elif p == O.PID_XFER_EMB:
            mode, src_a, src_idx_or_dst, out_off, n_elems, table_V, dim_D, acc = a[:8]
            if mode == O.X_STATIC_TO_SIM:
                arena[out_off : out_off + n_elems] = static[src_a : src_a + n_elems]
            elif mode == O.X_SIM_TO_OUT:
                out[out_off : out_off + n_elems] = arena[src_a : src_a + n_elems]
            elif mode == O.X_SIM_TO_SIM:
                _write_or_acc(arena[out_off : out_off + n_elems], arena[src_a : src_a + n_elems].copy(), bool(acc))
            elif mode == O.X_EMB_GATHER:
                idx = np.round(arena[src_idx_or_dst : src_idx_or_dst + n_elems]).astype(np.int64)
                table = arena[src_a : src_a + table_V * dim_D].reshape(table_V, dim_D)
                valid = (idx >= 0) & (idx < table_V)
                safe_idx = np.clip(idx, 0, max(0, table_V - 1))
                gathered = np.where(valid[:, None], table[safe_idx], dt(0.0))
                _write_or_acc(arena[out_off : out_off + n_elems * dim_D], gathered.reshape(-1), bool(acc))
            elif mode == O.X_EMB_SCATTER_ADD:
                dy = arena[src_a : src_a + n_elems * dim_D].reshape(n_elems, dim_D)
                idx = np.round(arena[src_idx_or_dst : src_idx_or_dst + n_elems]).astype(np.int64)
                d_tab = np.zeros((table_V, dim_D), dtype=dt)
                valid = (idx >= 0) & (idx < table_V)
                if np.any(valid):
                    np.add.at(d_tab, idx[valid], dy[valid])
                _write_or_acc(arena[out_off : out_off + table_V * dim_D], d_tab.reshape(-1), bool(acc))
            else:
                raise ValueError(f"Unknown XFER_EMB mode {mode}")

        elif p == O.PID_XENT:
            ol, olab, odl, oloss, rows, cols, sc_bits = a[:7]
            if rows > 0 and cols > 0:
                scale = dt(f(sc_bits))
                z = arena[ol : ol + rows * cols].reshape(rows, cols)
                lab_raw = arena[olab : olab + rows]
                lab_round = np.round(lab_raw)
                valid = np.isfinite(lab_raw) & (lab_round >= 0.0) & (lab_round < float(cols))
                safe_lab = np.where(valid, lab_round, 0.0).astype(np.int64)
                zm = z - z.max(axis=1, keepdims=True)
                e = np.exp(zm)
                s = e.sum(axis=1, keepdims=True)
                idx = np.arange(rows)
                arena[oloss : oloss + rows] = np.where(
                    valid, np.log(s[:, 0]) - zm[idx, safe_lab], dt(0.0)
                ).astype(dt)
                d = e / s
                d[idx, safe_lab] -= 1.0
                d[~valid, :] = 0.0
                arena[odl : odl + rows * cols] = (d * scale).reshape(-1).astype(dt)

        elif p == O.PID_RED_AXIS:
            oi, oo, outer, axis_len, inner, acc, al_bits = a[:7]
            alpha = dt(f(al_bits))
            arr = arena[oi : oi + outer * axis_len * inner].reshape(outer, axis_len, inner)
            r = alpha * arr.sum(axis=1)
            _write_or_acc(arena[oo : oo + outer * inner], r.reshape(-1), bool(acc))

        elif p == O.PID_TRANSPOSE:
            ox, oy, D0, D1, D2, D3, acc = a[:7]
            n = D0 * D1 * D2 * D3
            x_t = arena[ox : ox + n].reshape(D0, D1, D2, D3).transpose(0, 2, 1, 3).reshape(-1)
            _write_or_acc(arena[oy : oy + n], x_t, bool(acc))

        elif p == O.PID_ADAMW:
            ow, og, om, ov, n, lr_b, b1_b, b2_b, eps_b, wd_b, bc1_b, bc2_b = a[:12]
            lr, b1, b2, eps, wd, bc1, bc2 = (
                dt(f(u)) for u in (lr_b, b1_b, b2_b, eps_b, wd_b, bc1_b, bc2_b)
            )
            g = arena[og : og + n]
            m = mf[om : om + n]
            v = mf[ov : ov + n]
            m[...] = b1 * m + (1.0 - b1) * g
            v[...] = b2 * v + (1.0 - b2) * g * g
            w = arena[ow : ow + n]
            w -= (lr * ((m * bc1) / (np.sqrt(v * bc2) + eps) + wd * w)).astype(dt)

        elif p == O.PID_CONV2D_3X3:
            mode_acc, ox, oW, ob, oy, B, C_in, H_in, W_in, C_out, stride = a[:11]
            mode = mode_acc & 0xFF
            acc = (mode_acc & O.ACC) != 0
            H_out = (H_in - 1) // stride + 1
            W_out = (W_in - 1) // stride + 1
            has_bias = ob != O.NO_BIAS

            if mode == 0:
                x = arena[ox : ox + B * C_in * H_in * W_in].reshape(B, C_in, H_in, W_in)
                W = arena[oW : oW + C_out * C_in * 9].reshape(C_out, C_in, 3, 3)
                xp = _conv2d_pad_x(x, H_out, W_out, stride)
                y_out = np.zeros((B, C_out, H_out, W_out), dtype=dt)
                if has_bias:
                    y_out[...] = arena[ob : ob + C_out][None, :, None, None]
                for kh in range(3):
                    h_sl = slice(kh, kh + H_out * stride, stride)
                    for kw in range(3):
                        w_sl = slice(kw, kw + W_out * stride, stride)
                        y_out += np.einsum("bchw,oc->bohw", xp[:, :, h_sl, w_sl], W[:, :, kh, kw])
                _write_or_acc(arena[oy : oy + B * C_out * H_out * W_out], y_out.reshape(-1), acc)
            elif mode == 1:
                dy = arena[oy : oy + B * C_out * H_out * W_out].reshape(B, C_out, H_out, W_out)
                W = arena[oW : oW + C_out * C_in * 9].reshape(C_out, C_in, 3, 3)
                pad_h_hi = max(1, (H_out - 1) * stride + 2 - H_in)
                pad_w_hi = max(1, (W_out - 1) * stride + 2 - W_in)
                dx_pad = np.zeros((B, C_in, H_in + 1 + pad_h_hi, W_in + 1 + pad_w_hi), dtype=dt)
                for kh in range(3):
                    h_sl = slice(kh, kh + H_out * stride, stride)
                    for kw in range(3):
                        w_sl = slice(kw, kw + W_out * stride, stride)
                        dx_pad[:, :, h_sl, w_sl] += np.einsum("bohw,oc->bchw", dy, W[:, :, kh, kw])
                dx_val = dx_pad[:, :, 1 : 1 + H_in, 1 : 1 + W_in]
                _write_or_acc(arena[ox : ox + B * C_in * H_in * W_in], dx_val.reshape(-1), acc)
            elif mode == 2:
                x = arena[ox : ox + B * C_in * H_in * W_in].reshape(B, C_in, H_in, W_in)
                dy = arena[oy : oy + B * C_out * H_out * W_out].reshape(B, C_out, H_out, W_out)
                xp = _conv2d_pad_x(x, H_out, W_out, stride)
                dW = np.zeros((C_out, C_in, 3, 3), dtype=dt)
                for kh in range(3):
                    h_sl = slice(kh, kh + H_out * stride, stride)
                    for kw in range(3):
                        w_sl = slice(kw, kw + W_out * stride, stride)
                        dW[:, :, kh, kw] = np.einsum("bohw,bchw->oc", dy, xp[:, :, h_sl, w_sl])
                _write_or_acc(arena[oW : oW + C_out * C_in * 9], dW.reshape(-1), acc)
                if has_bias:
                    db = dy.sum(axis=(0, 2, 3))
                    _write_or_acc(arena[ob : ob + C_out], db, acc)
            else:
                raise ValueError(f"Unknown CONV2D_3X3 mode {mode}")

        elif p == O.PID_MAXPOOL2D_2X2:
            mode_acc, ox, oy, oidx, B_C, H_in, W_in = a[:7]
            mode = mode_acc & 0xFF
            acc = (mode_acc & O.ACC) != 0
            H_out = H_in // 2
            W_out = W_in // 2
            He = H_out * 2
            We = W_out * 2
            if mode == 0:
                x = arena[ox : ox + B_C * H_in * W_in].reshape(B_C, H_in, W_in)
                if H_out == 0 or W_out == 0:
                    continue
                x_blocks = (
                    x[:, :He, :We]
                    .reshape(B_C, H_out, 2, W_out, 2)
                    .transpose(0, 1, 3, 2, 4)
                    .reshape(B_C, H_out, W_out, 4)
                )
                local_idx = np.argmax(x_blocks, axis=-1)
                y_val = np.take_along_axis(x_blocks, local_idx[..., None], axis=-1)[..., 0]
                _write_or_acc(arena[oy : oy + B_C * H_out * W_out], y_val.reshape(-1), acc)
                arena[oidx : oidx + B_C * H_out * W_out] = local_idx.reshape(-1).astype(dt)
            elif mode == 1:
                dx = np.zeros((B_C, H_in, W_in), dtype=dt)
                if H_out > 0 and W_out > 0:
                    dy = arena[oy : oy + B_C * H_out * W_out].reshape(B_C, H_out, W_out)
                    local_idx = np.round(arena[oidx : oidx + B_C * H_out * W_out]).astype(np.int64).reshape(
                        B_C, H_out, W_out
                    )
                    for dh in range(2):
                        for dw in range(2):
                            dx[:, dh:He:2, dw:We:2] = np.where(local_idx == (dh * 2 + dw), dy, dt(0.0))
                _write_or_acc(arena[ox : ox + B_C * H_in * W_in], dx.reshape(-1), acc)
            else:
                raise ValueError(f"Unknown MAXPOOL2D_2X2 mode {mode}")

        elif p == O.PID_FOVEA_POLAR:
            mode_acc, oimg, ogaze, oout, odest, B, C, H_img, W_img, n_rr, rm_b, ar_b = a[:12]
            mode = mode_acc & 0xFF
            acc = (mode_acc & O.ACC) != 0
            n_rings = n_rr & 0xFFFF
            n_rays = (n_rr >> 16) & 0xFFFF
            r_max = f(rm_b)
            alpha_r = f(ar_b)
            dx_off, dy_off = _fovea_offsets(n_rings, n_rays, r_max, alpha_r, dt)
            gaze = arena[ogaze : ogaze + B * 2].reshape(B, 2)
            sx = gaze[:, 0:1, None] + dx_off[None, :, :]
            sy = gaze[:, 1:2, None] + dy_off[None, :, :]
            scale_x = dt(0.5 * (W_img - 1)) if W_img > 1 else dt(0.0)
            scale_y = dt(0.5 * (H_img - 1)) if H_img > 1 else dt(0.0)
            px = (sx + 1.0) * scale_x
            py = (sy + 1.0) * scale_y
            in_grid = (px > -1.0) & (px < dt(W_img)) & (py > -1.0) & (py < dt(H_img))
            px_s = np.where(in_grid, px, dt(0.0))
            py_s = np.where(in_grid, py, dt(0.0))
            x0 = np.floor(px_s).astype(np.int64)
            y0 = np.floor(py_s).astype(np.int64)
            x1 = x0 + 1
            y1 = y0 + 1
            fx = px_s - x0.astype(dt)
            fy = py_s - y0.astype(dt)

            def _gather_corner(yi: np.ndarray, xi: np.ndarray, img_arr: np.ndarray) -> np.ndarray:
                valid = in_grid & (yi >= 0) & (yi < H_img) & (xi >= 0) & (xi < W_img)
                ys = np.clip(yi, 0, max(0, H_img - 1))[:, None, :, :]
                xs = np.clip(xi, 0, max(0, W_img - 1))[:, None, :, :]
                b_idx = np.arange(B)[:, None, None, None]
                c_idx = np.arange(C)[None, :, None, None]
                vals = img_arr[b_idx, c_idx, ys, xs]
                return np.where(valid[:, None, :, :], vals, dt(0.0))

            if mode == 0:
                img = arena[oimg : oimg + B * C * H_img * W_img].reshape(B, C, H_img, W_img)
                v00 = _gather_corner(y0, x0, img)
                v01 = _gather_corner(y0, x1, img)
                v10 = _gather_corner(y1, x0, img)
                v11 = _gather_corner(y1, x1, img)
                om_fx = 1.0 - fx[:, None, :, :]
                om_fy = 1.0 - fy[:, None, :, :]
                fx_b = fx[:, None, :, :]
                fy_b = fy[:, None, :, :]
                y_out = (
                    om_fy * om_fx * v00
                    + om_fy * fx_b * v01
                    + fy_b * om_fx * v10
                    + fy_b * fx_b * v11
                )
                _write_or_acc(arena[oout : oout + B * C * n_rings * n_rays], y_out.reshape(-1), acc)
            elif mode == 1:
                img = arena[oimg : oimg + B * C * H_img * W_img].reshape(B, C, H_img, W_img)
                dout = arena[oout : oout + B * C * n_rings * n_rays].reshape(B, C, n_rings, n_rays)
                v00 = _gather_corner(y0, x0, img)
                v01 = _gather_corner(y0, x1, img)
                v10 = _gather_corner(y1, x0, img)
                v11 = _gather_corner(y1, x1, img)
                om_fx = 1.0 - fx[:, None, :, :]
                om_fy = 1.0 - fy[:, None, :, :]
                fx_b = fx[:, None, :, :]
                fy_b = fy[:, None, :, :]
                dgx = (dout * (om_fy * (v01 - v00) + fy_b * (v11 - v10))).sum(axis=(1, 2, 3)) * scale_x
                dgy = (dout * (om_fx * (v10 - v00) + fx_b * (v11 - v01))).sum(axis=(1, 2, 3)) * scale_y
                dg = np.stack([dgx, dgy], axis=1)
                _write_or_acc(arena[odest : odest + B * 2], dg.reshape(-1), acc)
            elif mode == 2:
                dout = arena[oout : oout + B * C * n_rings * n_rays].reshape(B, C, n_rings, n_rays)
                d_img = np.zeros((B, C, H_img, W_img), dtype=dt)
                om_fx = 1.0 - fx[:, None, :, :]
                om_fy = 1.0 - fy[:, None, :, :]
                fx_b = fx[:, None, :, :]
                fy_b = fy[:, None, :, :]
                b_idx = np.broadcast_to(np.arange(B)[:, None, None, None], dout.shape)
                c_idx = np.broadcast_to(np.arange(C)[None, :, None, None], dout.shape)
                for yi, xi, wt in (
                    (y0, x0, om_fy * om_fx),
                    (y0, x1, om_fy * fx_b),
                    (y1, x0, fy_b * om_fx),
                    (y1, x1, fy_b * fx_b),
                ):
                    valid = np.broadcast_to(
                        (in_grid & (yi >= 0) & (yi < H_img) & (xi >= 0) & (xi < W_img))[:, None, :, :],
                        dout.shape,
                    )
                    if np.any(valid):
                        yi_b = np.broadcast_to(yi[:, None, :, :], dout.shape)[valid]
                        xi_b = np.broadcast_to(xi[:, None, :, :], dout.shape)[valid]
                        np.add.at(
                            d_img,
                            (b_idx[valid], c_idx[valid], yi_b, xi_b),
                            (dout * wt)[valid],
                        )
                _write_or_acc(arena[odest : odest + B * C * H_img * W_img], d_img.reshape(-1), acc)
            else:
                raise ValueError(f"Unknown FOVEA_POLAR mode {mode}")

        elif p == O.PID_CONN_KL:
            mode_acc, omu, olv, omu0, olv0, oout_or_odout, odmu, odlv, n, sc_b = a[:10]
            mode = mode_acc & 1
            acc = (mode_acc & O.ACC) != 0
            scale = dt(f(sc_b))
            mu = arena[omu : omu + n]
            lv = arena[olv : olv + n]
            mu0 = arena[omu0 : omu0 + n] if omu0 != O.NO_BIAS else np.zeros(n, dtype=dt)
            lv0 = arena[olv0 : olv0 + n] if olv0 != O.NO_BIAS else np.zeros(n, dtype=dt)
            if mode == 0:
                diff = mu - mu0
                kl = scale * 0.5 * (
                    (lv0 - lv) + np.exp(lv - lv0) + (diff * diff) * np.exp(-lv0) - 1.0
                )
                _write_or_acc(arena[oout_or_odout : oout_or_odout + n], kl, acc)
            else:
                dout = (
                    arena[oout_or_odout : oout_or_odout + n]
                    if oout_or_odout != O.NO_BIAS
                    else np.ones(n, dtype=dt)
                )
                w = scale * dout
                if odmu != O.NO_BIAS:
                    dmu = w * (mu - mu0) * np.exp(-lv0)
                    _write_or_acc(arena[odmu : odmu + n], dmu, acc)
                if odlv != O.NO_BIAS:
                    dlv = w * 0.5 * (np.exp(lv - lv0) - 1.0)
                    _write_or_acc(arena[odlv : odlv + n], dlv, acc)

        elif p == O.PID_HAZARD_NLL:
            mode_acc, oz, oobs, oout_or_odout, odz, B, T, sc_b = a[:8]
            mode = mode_acc & 1
            acc = (mode_acc & O.ACC) != 0
            scale = dt(f(sc_b))
            z = arena[oz : oz + B * T].reshape(B, T)
            obs_pair = arena[oobs : oobs + 2 * B].reshape(B, 2)
            t_obs_i = np.round(obs_pair[:, 0]).astype(np.int64)
            censored = obs_pair[:, 1] > 0.5
            valid_row = t_obs_i >= 0
            t_end = np.clip(t_obs_i, 0, max(0, T - 1))[:, None]
            t_idx = np.arange(T)[None, :]
            before_end = valid_row[:, None] & (t_idx < t_end)
            at_end = valid_row[:, None] & (t_idx == t_end)
            if mode == 0:
                sp_pos = _softplus(z)
                sp_neg = _softplus(-z)
                sp_end = np.where(censored[:, None], sp_pos, sp_neg)
                nll = scale * (
                    np.where(before_end, sp_pos, dt(0.0)).sum(axis=1)
                    + np.where(at_end, sp_end, dt(0.0)).sum(axis=1)
                )
                _write_or_acc(arena[oout_or_odout : oout_or_odout + B], nll, acc)
            else:
                dout = (
                    arena[oout_or_odout : oout_or_odout + B]
                    if oout_or_odout != O.NO_BIAS
                    else np.ones(B, dtype=dt)
                )[:, None]
                sig_pos = _sigmoid(z)
                sig_neg = _sigmoid(-z)
                g_end = np.where(censored[:, None], sig_pos, -sig_neg)
                dz = np.where(before_end, sig_pos, np.where(at_end, g_end, dt(0.0)))
                dz = scale * dout * dz
                _write_or_acc(arena[odz : odz + B * T], dz.reshape(-1), acc)

        elif p == O.PID_EXPECTED_RT:
            mode_acc, oz, oout_or_odout, odz, B, T, t0_b, dt_rt_b = a[:8]
            mode = mode_acc & 1
            acc = (mode_acc & O.ACC) != 0
            t0_v = dt(f(t0_b))
            dt_rt = dt(f(dt_rt_b))
            z = arena[oz : oz + B * T].reshape(B, T)
            h = _sigmoid(z)
            one_m_h = 1.0 - h
            S = np.empty((B, T + 1), dtype=dt)
            S[:, 0] = 1.0
            for t in range(T):
                S[:, t + 1] = S[:, t] * one_m_h[:, t]
            if mode == 0:
                rt = t0_v + dt_rt * S[:, 1:].sum(axis=1)
                _write_or_acc(arena[oout_or_odout : oout_or_odout + B], rt, acc)
            else:
                dout = (
                    arena[oout_or_odout : oout_or_odout + B]
                    if oout_or_odout != O.NO_BIAS
                    else np.ones(B, dtype=dt)
                )[:, None]
                suf = np.cumsum(S[:, 1:][:, ::-1], axis=1)[:, ::-1]
                dz = -dout * dt_rt * h * suf
                _write_or_acc(arena[odz : odz + B * T], dz.reshape(-1), acc)

        elif p == O.PID_RL_LIK:
            mode_acc, ologits, oact_adv, oout_or_odout, odlogits, B, A, ent_b, sc_b = a[:9]
            mode = mode_acc & 1
            acc = (mode_acc & O.ACC) != 0
            ent_coef = dt(f(ent_b))
            scale = dt(f(sc_b))
            logits = arena[ologits : ologits + B * A].reshape(B, A)
            act_adv = arena[oact_adv : oact_adv + B * 2].reshape(B, 2)
            act = np.round(act_adv[:, 0]).astype(np.int64)
            adv = act_adv[:, 1]
            valid = (act >= 0) & (act < A)
            safe_act = np.clip(act, 0, max(0, A - 1))

            zm = logits - logits.max(axis=1, keepdims=True)
            e = np.exp(zm)
            s = e.sum(axis=1, keepdims=True)
            pi = e / s
            log_pi = zm - np.log(s)
            H_ent = -(pi * log_pi).sum(axis=1)

            if mode == 0:
                chosen_lp = np.where(valid, log_pi[np.arange(B), safe_act], dt(0.0))
                loss = scale * (-adv * chosen_lp - ent_coef * H_ent)
                _write_or_acc(arena[oout_or_odout : oout_or_odout + B], loss, acc)
            else:
                dout = (
                    arena[oout_or_odout : oout_or_odout + B]
                    if oout_or_odout != O.NO_BIAS
                    else np.ones(B, dtype=dt)
                )[:, None]
                one_hot = np.zeros((B, A), dtype=dt)
                if np.any(valid):
                    one_hot[np.arange(B)[valid], safe_act[valid]] = 1.0
                d_pg = adv[:, None] * (pi - one_hot)
                d_ent = ent_coef * pi * (log_pi + H_ent[:, None])
                dz = scale * dout * (d_pg + d_ent)
                _write_or_acc(arena[odlogits : odlogits + B * A], dz.reshape(-1), acc)

        elif p == O.PID_BOLD_STEP:
            mode_acc, os_in, os_out, od_in, N, dt_b, kap_b, gam_b, tau_b, alp_b, E0_b, V0_b = a[:12]
            mode = mode_acc & 1
            acc = (mode_acc & O.ACC) != 0
            dt_step = dt(f(dt_b))
            kappa = dt(f(kap_b))
            gamma_bw = dt(f(gam_b))
            tau = dt(f(tau_b))
            alpha_bw = dt(f(alp_b))
            E0 = dt(f(E0_b))
            V0 = dt(f(V0_b))

            st_in = arena[os_in : os_in + 5 * N].reshape(5, N)
            x, s, f_v, v, q = st_in[0], st_in[1], st_in[2], st_in[3], st_in[4]
            fp = _pos_floor(f_v, dt)
            vp = _pos_floor(v, dt)
            inv_alpha = dt(1.0) / alpha_bw
            inv_tau = dt(1.0) / tau
            inv_E0 = dt(1.0) / E0
            log_1mE0 = np.log1p(-E0)
            rho_arg = log_1mE0 / fp
            exp_rho = np.exp(np.clip(rho_arg, dt(-60.0), dt(60.0)))
            rho_e = dt(1.0) - exp_rho
            vout_arg = np.log(vp) * inv_alpha
            v_out = np.exp(np.clip(vout_arg, dt(-60.0), dt(60.0)))

            dv_dt = (fp - v_out) * inv_tau
            v_n = v + dt_step * dv_dt
            v_np = _pos_floor(v_n, dt)
            dq_dt = (fp * rho_e * inv_E0 - v_out * q / vp) * inv_tau
            q_n = q + dt_step * dq_dt
            k1, k2, k3 = _bold_coeffs(float(E0), dt)

            if mode == 0:
                ds_dt = x - kappa * s - gamma_bw * (f_v - dt(1.0))
                df_dt = s
                s_n = s + dt_step * ds_dt
                f_n = f_v + dt_step * df_dt
                y_bold = V0 * (
                    k1 * (dt(1.0) - q_n) + k2 * (dt(1.0) - q_n / v_np) + k3 * (dt(1.0) - v_n)
                )
                st_out = np.stack([s_n, f_n, v_n, q_n, y_bold], axis=0)
                _write_or_acc(arena[os_out : os_out + 5 * N], st_out.reshape(-1), acc)
            else:
                d_out = arena[os_out : os_out + 5 * N].reshape(5, N)
                g_sn, g_fn, g_vn, g_qn, g_y = d_out[0], d_out[1], d_out[2], d_out[3], d_out[4]
                d_vnp = _pos_floor_grad(v_n, dt)
                g_qn = g_qn + g_y * V0 * (-k1 - k2 / v_np)
                g_vn = g_vn + g_y * V0 * (k2 * (q_n / (v_np * v_np)) * d_vnp - k3)

                a_s = dt_step * g_sn
                a_f = dt_step * g_fn
                a_v = dt_step * g_vn * inv_tau
                a_q = dt_step * g_qn * inv_tau

                g_x = a_s
                g_s = g_sn - kappa * a_s + a_f
                g_f = g_fn - gamma_bw * a_s
                g_v = g_vn
                g_q = g_qn - a_q * (v_out / vp)

                g_rho = a_q * fp * inv_E0
                rho_active = np.where((rho_arg > dt(-60.0)) & (rho_arg < dt(60.0)), dt(1.0), dt(0.0))
                g_fp = a_v + a_q * rho_e * inv_E0 + g_rho * (exp_rho * log_1mE0 / (fp * fp)) * rho_active

                g_vout = -a_v - a_q * (q / vp)
                vout_active = np.where((vout_arg > dt(-60.0)) & (vout_arg < dt(60.0)), dt(1.0), dt(0.0))
                g_vp = a_q * (v_out * q / (vp * vp)) + g_vout * (v_out * inv_alpha / vp) * vout_active

                g_f = g_f + g_fp * _pos_floor_grad(f_v, dt)
                g_v = g_v + g_vp * _pos_floor_grad(v, dt)

                d_in = np.stack([g_x, g_s, g_f, g_v, g_q], axis=0)
                _write_or_acc(arena[od_in : od_in + 5 * N], d_in.reshape(-1), acc)

        else:
            raise ValueError(f"Unknown pipeline id {p}")


def run_tape(tape, dtype=np.float32) -> dict:
    """Execute a built ``Tape`` on the NumPy CPU interpreter."""
    t0 = time.perf_counter()
    arena = np.zeros(max(1, int(tape.sim_total)), dtype=dtype)
    if tape.sim_init.size:
        arena[: tape.sim_init.size] = tape.sim_init
    mf = np.zeros(max(1, int(tape.mf_total)), dtype=dtype)
    out = np.zeros(max(1, int(tape.out_total)), dtype=dtype)
    static = np.asarray(tape.static, dtype=dtype)
    cmds = tape.expand()
    run_cmds(cmds, static, arena, mf, out)
    return {
        "out": out.astype(np.float32),
        "arena": arena,
        "device_used": "cpu",
        "device_name": "numpy-cpu",
        "wall_s": time.perf_counter() - t0,
    }
