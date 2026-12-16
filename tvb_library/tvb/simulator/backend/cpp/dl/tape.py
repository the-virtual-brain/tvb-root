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

"""Tape builder with reverse-mode autodiff over the 20-op PR #820 ABI."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from . import ops as O
from .ops import Cmd, fbits

_U_NAME_TO_OP = {
    "affine": O.U_AFFINE,
    "tanh": O.U_TANH,
    "relu": O.U_RELU,
    "gelu": O.U_GELU,
    "sigmoid": O.U_SIGMOID,
    "silu": O.U_SILU,
    "exp": O.U_EXP,
    "log": O.U_LOG,
    "square": O.U_SQUARE,
    "sqrt": O.U_SQRT,
    "softplus": O.U_SOFTPLUS,
}

_ACT_FWD_BWD = {
    "tanh": (O.U_TANH, O.B_TANH_BWD, False),
    "relu": (O.U_RELU, O.B_RELU_BWD, True),
    "gelu": (O.U_GELU, O.B_GELU_BWD, True),
    "sigmoid": (O.U_SIGMOID, O.B_SIG_BWD, False),
    "silu": (O.U_SILU, O.B_SILU_BWD, True),
    "softplus": (O.U_SOFTPLUS, O.B_SOFTPLUS_BWD, True),
}

_B_NAME_TO_OP = {
    "add": O.B_ADD,
    "sub": O.B_SUB,
    "mul": O.B_MUL,
    "div": O.B_DIV,
}


def _gemm_total(batch: int, M: int, N: int) -> int:
    return int(batch) * ((int(M) + 7) // 8) * ((int(N) + 7) // 8) * 64


class T:
    """Tensor descriptor referencing a contiguous slice in the ``sim`` arena."""

    __slots__ = ("off", "shape", "size", "rg", "name", "grad")

    def __init__(self, off: int, shape: Sequence[int], rg: bool = False, name: str = ""):
        self.off = int(off)
        self.shape = tuple(int(s) for s in shape)
        self.size = int(np.prod(self.shape)) if self.shape else 1
        self.rg = bool(rg)
        self.name = str(name)
        self.grad: T | None = None


Tensor = T


class Tape:
    """Compiled multi-iteration command tape ready for CPU or GPU execution."""

    def __init__(self):
        self.pre: list[Cmd] = []
        self.iter_cmds: list[Cmd] = []
        self.post: list[Cmd] = []
        self.n_iter = 1
        self.static = np.zeros(1, np.float32)
        self.sim_init = np.zeros(0, np.float32)
        self.sim_total = 0
        self.mf_total = 0
        self.out_total = 0
        self.meta: dict = {}

    def expand(self) -> list[Cmd]:
        cmds = list(self.pre)
        for k in range(self.n_iter):
            for c in self.iter_cmds:
                if c.patch is None:
                    cmds.append(c)
                else:
                    a = list(c.args)
                    c.patch(k, a)
                    cmds.append(Cmd(c.pid, a, c.total))
        cmds.extend(self.post)
        return cmds

    def n_cmds(self) -> int:
        return len(self.pre) + self.n_iter * len(self.iter_cmds) + len(self.post)


class Graph:
    """Imperative tape graph recorder with reverse-mode VJP emission."""

    def __init__(self):
        self.cur = 0
        self.cmds: list[Cmd] = []
        self.nodes: list[tuple[T, Callable[[], None]]] = []
        self.params: list[T] = []
        self._init: list[tuple[int, np.ndarray]] = []
        self.P: int | None = None
        self.data_tensors: list[tuple[T, int]] = []
        self.data_block = 0
        self._blk_stride = 0
        self._bwd_refs: list[list[object]] = []

    def _save_for_bwd(self, t: T) -> list[int]:
        box: list[int] = [t.off]
        if t.size > 0:
            self._bwd_refs.append([t.off, t.off + t.size, box])
        return box

    def _prepare_inplace_write(self, t: T) -> None:
        if t.size <= 0:
            return
        w_lo, w_hi = t.off, t.off + t.size
        snaps: dict[tuple[int, int], int] = {}
        for entry in self._bwd_refs:
            lo, hi, box = entry[0], entry[1], entry[2]
            if box[0] != lo or w_hi <= lo or hi <= w_lo:
                continue
            key = (int(lo), int(hi))
            snap_off = snaps.get(key)
            if snap_off is None:
                sz = int(hi - lo)
                snap_off = self._alloc(sz)
                self._e(O.PID_XFER_EMB, [O.X_SIM_TO_SIM, lo, 0, snap_off, sz], sz)
                snaps[key] = snap_off
            box[0] = snap_off
            entry[0] = snap_off
            entry[1] = snap_off + (hi - lo)

    # ---- allocation -------------------------------------------------------
    def _alloc(self, n: int) -> int:
        off = self.cur
        self.cur += (int(n) + 3) & ~3
        return off

    def param(self, name: str, shape: Sequence[int], init) -> T:
        if self.P is not None:
            raise RuntimeError("params must precede seal()")
        t = T(self._alloc(int(np.prod(shape))), shape, True, name)
        self.params.append(t)
        arr = np.asarray(init, np.float32).reshape(-1)
        if arr.size != t.size:
            raise ValueError(f"param {name!r} init size {arr.size} != shape size {t.size}")
        self._init.append((t.off, arr))
        return t

    def seal(self) -> None:
        if self.P is not None:
            return
        self.P = self.cur
        self.cur += self.P  # param-grad block [P, 2P)
        for p in self.params:
            p.grad = T(p.off + self.P, p.shape, False, p.name + ".g")

    def tensor(self, shape: Sequence[int], name: str = "", rg: bool = False) -> T:
        if self.P is None:
            raise RuntimeError("seal() must be called before allocating activations/tensors")
        return T(self._alloc(int(np.prod(shape))), shape, rg, name)

    def data(self, name: str, shape: Sequence[int]) -> T:
        t = self.tensor(shape, name, False)
        off = self.data_block
        self.data_block += t.size
        self.data_tensors.append((t, off))
        self._emit_load(t, off)
        return t

    def _emit_load(self, t: T, blk_off: int) -> None:
        def patch(k, a, _b=blk_off):
            a[1] = _b + k * self._blk_stride

        self._e(
            O.PID_XFER_EMB,
            [O.X_STATIC_TO_SIM, blk_off, 0, t.off, t.size],
            t.size,
            patch,
        )

    def finalize_data(self) -> None:
        self._blk_stride = self.data_block

    # ---- raw emitters -----------------------------------------------------
    def _e(self, pid: int, args: Sequence[int], total: int, patch=None) -> None:
        self.cmds.append(Cmd(pid, args, total, patch))

    def zero(self, off: int, n: int) -> None:
        if n > 0:
            self._e(O.PID_UN, [off, off, n, O.U_AFFINE, fbits(0.0), fbits(0.0)], n)

    def fill(self, off: int, n: int, val: float) -> None:
        if n > 0:
            self._e(O.PID_UN, [off, off, n, O.U_AFFINE, fbits(0.0), fbits(val)], n)

    def _gemm(self, oa: int, ob: int, oc: int, M: int, N: int, K: int, batch: int, fl: int, alpha: float) -> None:
        self._e(
            O.PID_GEMM,
            [oa, ob, oc, M, N, K, batch, fl, fbits(alpha)],
            _gemm_total(batch, M, N),
        )

    def _acc_copy(self, src_off: int, dst_off: int, n: int, alpha: float = 1.0) -> None:
        if n > 0:
            self._e(O.PID_UN, [src_off, dst_off, n, O.U_AFFINE | O.ACC, fbits(alpha), fbits(0.0)], n)

    def _g(self, t: T) -> T:
        if t.grad is None:
            t.grad = T(self._alloc(t.size), t.shape, False, t.name + ".g")
        return t.grad

    # ---- structural / data movement --------------------------------------
    def view(self, t: T, elem_off: int, shape: Sequence[int]) -> T:
        v = T(t.off + elem_off, shape, t.rg, t.name + ".view")
        if elem_off < 0 or elem_off + v.size > t.size:
            raise ValueError(f"view [{elem_off}:{elem_off + v.size}] out of bounds for size {t.size}")
        if t.rg:
            def bwd():
                self._acc_copy(v.grad.off, self._g(t).off + elem_off, v.size)

            self.nodes.append((v, bwd))
        return v

    def concat(self, tensors: Sequence[T], shape: Sequence[int] | None = None, name: str = "") -> T:
        """Concatenate flattened tensors contiguously into a single tensor."""
        total_elems = sum(t.size for t in tensors)
        out_shape = tuple(shape) if shape is not None else (total_elems,)
        out = self.tensor(out_shape, name, any(t.rg for t in tensors))
        if out.size != total_elems:
            raise ValueError(f"concat target shape size {out.size} != sum of inputs {total_elems}")
        off = 0
        offsets = []
        for t in tensors:
            self._e(O.PID_XFER_EMB, [O.X_SIM_TO_SIM, t.off, 0, out.off + off, t.size], t.size)
            offsets.append(off)
            off += t.size

        def bwd():
            dy = out.grad
            for t, t_off in zip(tensors, offsets):
                if t.rg:
                    self._acc_copy(dy.off + t_off, self._g(t).off, t.size)

        self.nodes.append((out, bwd))
        return out

    # ---- unary & binary ops ----------------------------------------------
    def unary(self, x: T, op, alpha: float = 1.0, beta: float = 0.0, name: str = "") -> T:
        uop = _U_NAME_TO_OP[op] if isinstance(op, str) else int(op)
        y = self.tensor(x.shape, name, x.rg)
        self._e(O.PID_UN, [x.off, y.off, x.size, uop, fbits(alpha), fbits(beta)], x.size)
        x_ref = self._save_for_bwd(x) if x.rg else [x.off]
        y_ref = self._save_for_bwd(y) if x.rg else [y.off]

        def bwd():
            if not x.rg:
                return
            dx = self._g(x)
            dy = y.grad
            n = x.size
            x_off = x_ref[0]
            y_off = y_ref[0]
            if uop == O.U_AFFINE:
                if not math.isclose(float(alpha), 0.0, abs_tol=0.0):
                    self._acc_copy(dy.off, dx.off, n, alpha)
            elif uop == O.U_TANH:
                self._e(O.PID_BIN, [dy.off, y_off, dx.off, n, O.B_TANH_BWD | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_RELU:
                self._e(O.PID_BIN, [dy.off, x_off, dx.off, n, O.B_RELU_BWD | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_GELU:
                self._e(O.PID_BIN, [dy.off, x_off, dx.off, n, O.B_GELU_BWD | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_SIGMOID:
                self._e(O.PID_BIN, [dy.off, y_off, dx.off, n, O.B_SIG_BWD | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_SILU:
                self._e(O.PID_BIN, [dy.off, x_off, dx.off, n, O.B_SILU_BWD | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_SOFTPLUS:
                self._e(O.PID_BIN, [dy.off, x_off, dx.off, n, O.B_SOFTPLUS_BWD | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_EXP:
                self._e(O.PID_BIN, [dy.off, y_off, dx.off, n, O.B_MUL | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_LOG:
                self._e(O.PID_BIN, [dy.off, x_off, dx.off, n, O.B_DIV | O.ACC, n, fbits(1.0), n], n)
            elif uop == O.U_SQUARE:
                self._e(O.PID_BIN, [dy.off, x_off, dx.off, n, O.B_MUL | O.ACC, n, fbits(2.0), n], n)
            elif uop == O.U_SQRT:
                self._e(O.PID_BIN, [dy.off, y_off, dx.off, n, O.B_DIV | O.ACC, n, fbits(0.5), n], n)
            else:
                raise ValueError(f"Unsupported unary op {uop}")

        self.nodes.append((y, bwd))
        return y

    def act(self, x: T, kind: str, name: str = "") -> T:
        if kind not in _ACT_FWD_BWD:
            raise ValueError(f"Unknown activation {kind!r}")
        uop, _, _ = _ACT_FWD_BWD[kind]
        return self.unary(x, uop, name=name)

    def scale(self, a: T, alpha: float, name: str = "") -> T:
        return self.unary(a, O.U_AFFINE, alpha=alpha, beta=0.0, name=name)

    def exp(self, x: T, name: str = "") -> T:
        return self.unary(x, O.U_EXP, name=name)

    def log(self, x: T, name: str = "") -> T:
        return self.unary(x, O.U_LOG, name=name)

    def square(self, x: T, name: str = "") -> T:
        return self.unary(x, O.U_SQUARE, name=name)

    def sqrt(self, x: T, name: str = "") -> T:
        return self.unary(x, O.U_SQRT, name=name)

    def _emit_bcast_acc(self, src: T, dst: T, n: int, alpha: float = 1.0) -> None:
        if dst.size == n:
            self._acc_copy(src.off, dst.off, n, alpha)
        elif n % dst.size == 0:
            self._e(O.PID_RED_AXIS, [src.off, dst.off, 1, n // dst.size, dst.size, 1, fbits(alpha)], dst.size)
        else:
            raise ValueError(f"Cannot reduce gradient of size {n} into {dst.size}")

    def binary(self, a: T, b: T, op, alpha: float = 1.0, name: str = "") -> T:
        bop = _B_NAME_TO_OP[op] if isinstance(op, str) else int(op)
        out_shape = np.broadcast_shapes(a.shape, b.shape)
        n = int(np.prod(out_shape)) if out_shape else 1
        big_shape = a.shape if a.size >= b.size else b.shape
        small_shape = b.shape if a.size >= b.size else a.shape
        trimmed = small_shape
        while len(trimmed) > 0 and trimmed[0] == 1:
            trimmed = trimmed[1:]
        if not (
            n == max(a.size, b.size)
            and n % a.size == 0
            and n % b.size == 0
            and (
                len(trimmed) == 0
                or (len(big_shape) >= len(trimmed) and big_shape[-len(trimmed):] == trimmed)
            )
        ):
            raise ValueError(
                f"Incompatible broadcast shapes {a.shape} and {b.shape} "
                "(expected trailing suffix broadcast)"
            )
        c = self.tensor(out_shape, name, a.rg or b.rg)
        self._e(O.PID_BIN, [a.off, b.off, c.off, n, bop, b.size, fbits(alpha), a.size], n)
        a_ref = self._save_for_bwd(a) if (bop in (O.B_MUL, O.B_DIV) and b.rg) else [a.off]
        b_ref = self._save_for_bwd(b) if (
            (bop == O.B_MUL and a.rg) or (bop == O.B_DIV and (a.rg or b.rg))
        ) else [b.off]

        def bwd():
            dc = c.grad
            a_off = a_ref[0]
            b_off = b_ref[0]
            if bop == O.B_ADD:
                if a.rg:
                    self._emit_bcast_acc(dc, self._g(a), n, 1.0)
                if b.rg:
                    self._emit_bcast_acc(dc, self._g(b), n, alpha)
            elif bop == O.B_SUB:
                if a.rg:
                    self._emit_bcast_acc(dc, self._g(a), n, 1.0)
                if b.rg:
                    self._emit_bcast_acc(dc, self._g(b), n, -alpha)
            elif bop == O.B_MUL:
                if a.rg:
                    if a.size == n:
                        self._e(O.PID_BIN, [dc.off, b_off, self._g(a).off, n, O.B_MUL | O.ACC, b.size, fbits(alpha), n], n)
                    else:
                        tmp = self.tensor(out_shape, name + ".da")
                        self._e(O.PID_BIN, [dc.off, b_off, tmp.off, n, O.B_MUL, b.size, fbits(alpha), n], n)
                        self._emit_bcast_acc(tmp, self._g(a), n, 1.0)
                if b.rg:
                    if b.size == n:
                        self._e(O.PID_BIN, [dc.off, a_off, self._g(b).off, n, O.B_MUL | O.ACC, a.size, fbits(alpha), n], n)
                    else:
                        tmp = self.tensor(out_shape, name + ".db")
                        self._e(O.PID_BIN, [dc.off, a_off, tmp.off, n, O.B_MUL, a.size, fbits(alpha), n], n)
                        self._emit_bcast_acc(tmp, self._g(b), n, 1.0)
            elif bop == O.B_DIV:
                if a.rg:
                    if a.size == n:
                        self._e(O.PID_BIN, [dc.off, b_off, self._g(a).off, n, O.B_DIV | O.ACC, b.size, fbits(alpha), n], n)
                    else:
                        tmp = self.tensor(out_shape, name + ".da")
                        self._e(O.PID_BIN, [dc.off, b_off, tmp.off, n, O.B_DIV, b.size, fbits(alpha), n], n)
                        self._emit_bcast_acc(tmp, self._g(a), n, 1.0)
                if b.rg:
                    dc_a = self.tensor(out_shape, name + ".dca")
                    self._e(O.PID_BIN, [dc.off, a_off, dc_a.off, n, O.B_MUL, a.size, fbits(-alpha), n], n)
                    b2 = self.tensor(b.shape, name + ".b2")
                    self._e(O.PID_UN, [b_off, b2.off, b.size, O.U_SQUARE, 0, 0], b.size)
                    if b.size == n:
                        self._e(O.PID_BIN, [dc_a.off, b2.off, self._g(b).off, n, O.B_DIV | O.ACC, b.size, fbits(1.0), n], n)
                    else:
                        tmp = self.tensor(out_shape, name + ".db")
                        self._e(O.PID_BIN, [dc_a.off, b2.off, tmp.off, n, O.B_DIV, b.size, fbits(1.0), n], n)
                        self._emit_bcast_acc(tmp, self._g(b), n, 1.0)
            else:
                raise ValueError(f"Unsupported binary op {bop}")

        self.nodes.append((c, bwd))
        return c

    def add(self, a: T, b: T, alpha: float = 1.0, name: str = "") -> T:
        return self.binary(a, b, O.B_ADD, alpha=alpha, name=name)

    def sub(self, a: T, b: T, alpha: float = 1.0, name: str = "") -> T:
        return self.binary(a, b, O.B_SUB, alpha=alpha, name=name)

    def mul(self, a: T, b: T, alpha: float = 1.0, name: str = "") -> T:
        return self.binary(a, b, O.B_MUL, alpha=alpha, name=name)

    def div(self, a: T, b: T, alpha: float = 1.0, name: str = "") -> T:
        return self.binary(a, b, O.B_DIV, alpha=alpha, name=name)

    # ---- matrix & linear ops ---------------------------------------------
    def matmul_acc(
        self, C: T, A: T, B: T, M: int, N: int, K: int,
        batch: int = 1, tA: bool = False, tB: bool = False, alpha: float = 1.0,
        bcast_a: bool = False, bcast_b: bool = False,
    ) -> T:
        """C += alpha * op(A) @ op(B) in place (C keeps its identity for autodiff)."""
        return self.matmul(A, B, M, N, K, batch=batch, tA=tA, tB=tB, alpha=alpha,
                           bcast_a=bcast_a, bcast_b=bcast_b, out=C)

    def matmul(
        self, A: T, B: T, M: int, N: int, K: int,
        batch: int = 1, tA: bool = False, tB: bool = False, alpha: float = 1.0,
        bcast_a: bool = False, bcast_b: bool = False, name: str = "", out: T | None = None,
    ) -> T:
        if out is None:
            C = self.tensor((batch, M, N), name, A.rg or B.rg)
        else:
            C = out
            if not (C.off + C.size <= A.off or A.off + A.size <= C.off) or not (
                C.off + C.size <= B.off or B.off + B.size <= C.off
            ):
                raise ValueError("matmul out tensor cannot overlap input A or B")
            self._prepare_inplace_write(C)
            C.rg = C.rg or A.rg or B.rg
        fl = (
            (O.G_TA if tA else 0)
            | (O.G_TB if tB else 0)
            | (O.G_ACC if out is not None else 0)
            | (O.G_BCAST_A if bcast_a else 0)
            | (O.G_BCAST_B if bcast_b else 0)
        )
        self._gemm(A.off, B.off, C.off, M, N, K, batch, fl, alpha)
        a_ref = self._save_for_bwd(A) if B.rg else [A.off]
        b_ref = self._save_for_bwd(B) if A.rg else [B.off]

        def bwd():
            dC = C.grad
            a_off = a_ref[0]
            b_off = b_ref[0]
            if A.rg:
                dA = self._g(A)
                if bcast_a and batch > 1:
                    dA_tmp = self.tensor((batch, M, K), name + ".dA_b")
                    acc_fl = 0
                    dst_off = dA_tmp.off
                else:
                    dA_tmp = None
                    acc_fl = O.G_ACC
                    dst_off = dA.off
                if not tA:
                    gfl = acc_fl | (0 if tB else O.G_TB) | (O.G_BCAST_B if bcast_b else 0)
                    self._gemm(dC.off, b_off, dst_off, M, K, N, batch, gfl, alpha)
                else:
                    gfl = acc_fl | (O.G_TA if tB else 0) | O.G_TB | (O.G_BCAST_A if bcast_b else 0)
                    self._gemm(b_off, dC.off, dst_off, K, M, N, batch, gfl, alpha)
                if dA_tmp is not None:
                    self._e(O.PID_RED_AXIS, [dA_tmp.off, dA.off, 1, batch, M * K, 1, fbits(1.0)], M * K)

            if B.rg:
                dB = self._g(B)
                if bcast_b and batch > 1:
                    dB_tmp = self.tensor((batch, K, N), name + ".dB_b")
                    acc_fl = 0
                    dst_off = dB_tmp.off
                else:
                    dB_tmp = None
                    acc_fl = O.G_ACC
                    dst_off = dB.off
                if not tB:
                    gfl = acc_fl | (0 if tA else O.G_TA) | (O.G_BCAST_A if bcast_a else 0)
                    self._gemm(a_off, dC.off, dst_off, K, N, M, batch, gfl, alpha)
                else:
                    gfl = acc_fl | O.G_TA | (O.G_TB if tA else 0) | (O.G_BCAST_B if bcast_a else 0)
                    self._gemm(dC.off, a_off, dst_off, N, K, M, batch, gfl, alpha)
                if dB_tmp is not None:
                    self._e(O.PID_RED_AXIS, [dB_tmp.off, dB.off, 1, batch, K * N, 1, fbits(1.0)], K * N)

        self.nodes.append((C, bwd))
        return C

    def linear(self, x: T, W: T, b: T | None = None, name: str = "") -> T:
        K = x.shape[-1]
        rows = x.size // K
        N = W.shape[-1]
        y = self.matmul(x, W, rows, N, K, 1, name=name)
        y.shape = x.shape[:-1] + (N,)
        if b is not None:
            self._e(O.PID_BIN, [y.off, b.off, y.off, y.size, O.B_ADD, N, fbits(1.0), y.size], y.size)

            def bwd_b():
                if b.rg:
                    self._e(O.PID_RED_AXIS, [y.grad.off, self._g(b).off, 1, rows, N, 1, fbits(1.0)], N)

            self.nodes.append((y, bwd_b))
            y.rg = y.rg or b.rg
        return y

    # ---- layout & reductions ---------------------------------------------
    def transpose(
        self, x: T, D0: int | None = None, D1: int | None = None,
        D2: int | None = None, D3: int | None = None, name: str = "",
    ) -> T:
        if D0 is None:
            if len(x.shape) == 2:
                d0, d1, d2, d3 = 1, x.shape[0], x.shape[1], 1
                out_shape = (d2, d1)
            elif len(x.shape) == 4:
                d0, d1, d2, d3 = x.shape
                out_shape = (d0, d2, d1, d3)
            else:
                raise ValueError(f"transpose without explicit dims expects 2D or 4D tensor, got {x.shape}")
        else:
            d0, d1, d2, d3 = int(D0), int(D1), int(D2), int(D3)
            if d0 * d1 * d2 * d3 != x.size:
                raise ValueError(f"transpose dims {(d0, d1, d2, d3)} != size {x.size}")
            out_shape = (d0, d2, d1, d3)
        y = self.tensor(out_shape, name, x.rg)
        self._e(O.PID_TRANSPOSE, [x.off, y.off, d0, d1, d2, d3, 0], x.size)

        def bwd():
            if x.rg:
                self._e(O.PID_TRANSPOSE, [y.grad.off, self._g(x).off, d0, d2, d1, d3, 1], x.size)

        self.nodes.append((y, bwd))
        return y

    def reduce_sum(
        self, x: T, axis: int | None = None, scale: float = 1.0,
        keepdims: bool = False, name: str = "",
    ) -> T:
        if axis is None:
            outer, axis_len, inner = 1, x.size, 1
            out_shape = (1,) * len(x.shape) if keepdims else (1,)
        else:
            ax = axis if axis >= 0 else len(x.shape) + axis
            if ax < 0 or ax >= len(x.shape):
                raise ValueError(f"axis {axis} out of range for shape {x.shape}")
            outer = int(np.prod(x.shape[:ax])) if ax > 0 else 1
            axis_len = x.shape[ax]
            inner = int(np.prod(x.shape[ax + 1 :])) if ax + 1 < len(x.shape) else 1
            if keepdims:
                out_shape = x.shape[:ax] + (1,) + x.shape[ax + 1 :]
            else:
                out_shape = x.shape[:ax] + x.shape[ax + 1 :]
                if not out_shape:
                    out_shape = (1,)

        y = self.tensor(out_shape, name, x.rg)
        total = outer * inner
        self._e(O.PID_RED_AXIS, [x.off, y.off, outer, axis_len, inner, 0, fbits(scale)], total)

        def bwd():
            if not x.rg:
                return
            dx = self._g(x)
            dy = y.grad
            if outer == 1:
                self._e(
                    O.PID_BIN,
                    [dx.off, dy.off, dx.off, x.size, O.B_ADD, inner, fbits(scale), x.size],
                    x.size,
                )
            else:
                if not math.isclose(float(scale), 1.0, rel_tol=0.0, abs_tol=0.0):
                    dy_s = self.tensor(y.shape, name + ".dys")
                    self._e(O.PID_UN, [dy.off, dy_s.off, y.size, O.U_AFFINE, fbits(scale), fbits(0.0)], y.size)
                else:
                    dy_s = dy
                tmp = self.tensor((axis_len, outer * inner), name + ".bcast")
                oi = outer * inner
                self._e(O.PID_BIN, [dy_s.off, dy_s.off, tmp.off, x.size, O.B_ADD, oi, fbits(0.0), oi], x.size)
                self._e(O.PID_TRANSPOSE, [tmp.off, dx.off, 1, axis_len, outer, inner, 1], x.size)

        self.nodes.append((y, bwd))
        return y

    # ---- normalization, attention, RoPE, embedding, xent ------------------
    def layernorm(self, x: T, gamma: T, beta: T, eps: float = O.LN_EPS, name: str = "") -> T:
        cols = x.shape[-1]
        rows = x.size // cols
        y = self.tensor(x.shape, name, x.rg or gamma.rg or beta.rg)
        stats = self._alloc(2 * rows)
        self._e(O.PID_LN, [x.off, gamma.off, beta.off, y.off, stats, rows, cols, fbits(eps)], rows)
        x_ref = self._save_for_bwd(x) if (x.rg or gamma.rg or beta.rg) else [x.off]
        g_ref = self._save_for_bwd(gamma) if (x.rg or gamma.rg or beta.rg) else [gamma.off]

        def bwd():
            dy = y.grad
            if x.rg:
                self._e(O.PID_LN_BWD, [x_ref[0], g_ref[0], dy.off, self._g(x).off, stats, rows, cols, 0, 1, 0], rows)
            if gamma.rg or beta.rg:
                odg = self._g(gamma).off if gamma.rg else O.NO_BIAS
                odb = self._g(beta).off if beta.rg else O.NO_BIAS
                self._e(O.PID_LN_BWD, [x_ref[0], g_ref[0], dy.off, odg, stats, rows, cols, 1, 1, odb], cols)

        self.nodes.append((y, bwd))
        return y

    def softmax(self, x: T, scale: float = 1.0, causal: bool = False, seq_q: int = 0, name: str = "") -> T:
        cols = x.shape[-1]
        rows = x.size // cols
        eff_sq = int(seq_q) if seq_q > 0 else (x.shape[-2] if len(x.shape) >= 2 else rows)
        cflag = O.SMAX_CAUSAL if causal else 0
        y = self.tensor(x.shape, name, x.rg)
        self._e(O.PID_SMAX, [O.SMAX_FWD | cflag, x.off, y.off, 0, rows, cols, fbits(scale), eff_sq, 0], rows)
        y_ref = self._save_for_bwd(y) if x.rg else [y.off]

        def bwd():
            if x.rg:
                self._e(
                    O.PID_SMAX,
                    [O.SMAX_BWD | cflag, y_ref[0], y.grad.off, self._g(x).off, rows, cols, fbits(scale), eff_sq, 1],
                    rows,
                )

        self.nodes.append((y, bwd))
        return y

    def rope(self, x: T, base_freq: float = 10000.0, t_offset: int = 0, name: str = "") -> T:
        if len(x.shape) != 4:
            raise ValueError(f"rope expects 4D tensor (B, T, H, D), got {x.shape}")
        B, T_len, H, D = x.shape
        if D % 2 != 0:
            raise ValueError(f"rope head dim D must be even, got {D}")
        y = self.tensor(x.shape, name, x.rg)
        tot = B * T_len * H * (D // 2)
        self._e(O.PID_ROPE, [x.off, y.off, B, T_len, H, D, fbits(base_freq), 0, t_offset], tot)

        def bwd():
            if x.rg:
                self._e(
                    O.PID_ROPE,
                    [y.grad.off, self._g(x).off, B, T_len, H, D, fbits(base_freq), 1 | O.ACC, t_offset],
                    tot,
                )

        self.nodes.append((y, bwd))
        return y

    def embedding(self, table: T, idx: T, name: str = "") -> T:
        if len(table.shape) != 2:
            raise ValueError(f"embedding table must be 2D (V, D), got {table.shape}")
        V, D = table.shape
        n_elems = idx.size
        y = self.tensor(idx.shape + (D,), name, table.rg)
        self._e(O.PID_XFER_EMB, [O.X_EMB_GATHER, table.off, idx.off, y.off, n_elems, V, D, 0], n_elems * D)

        def bwd():
            if table.rg:
                self._e(
                    O.PID_XFER_EMB,
                    [O.X_EMB_SCATTER_ADD, y.grad.off, idx.off, self._g(table).off, n_elems, V, D, 1],
                    V * D,
                )

        self.nodes.append((y, bwd))
        return y

    def xent(self, logits: T, labels: T, name: str = "loss", weight: float = 1.0) -> T:
        """Weighted mean cross-entropy; returns scalar loss tensor (size 1)."""
        cols = logits.shape[-1]
        rows = logits.size // cols
        dl = self.tensor((rows, cols), name + ".dlogits")
        lrow = self.tensor((rows,), name + ".rows")
        loss = self.tensor((1,), name, logits.rg)
        self._e(O.PID_XENT, [logits.off, labels.off, dl.off, lrow.off, rows, cols, fbits(weight / rows)], rows)
        self._e(O.PID_RED_AXIS, [lrow.off, loss.off, 1, rows, 1, 0, fbits(weight / rows)], 1)

        def bwd():
            if logits.rg:
                d_up = loss.grad
                self._e(
                    O.PID_BIN,
                    [dl.off, d_up.off, self._g(logits).off, rows * cols, O.B_MUL | O.ACC, 1, fbits(1.0), rows * cols],
                    rows * cols,
                )

        self.nodes.append((loss, bwd))
        return loss

    # ---- vision / spatial ops (PR #820) ----------------------------------
    def conv2d_3x3(self, x: T, W: T, b: T | None = None, stride: int = 1, name: str = "") -> T:
        B, C_in, H_in, W_in = x.shape
        C_out, C_in_w, kh, kw = W.shape
        if C_in != C_in_w or kh != 3 or kw != 3:
            raise ValueError(f"conv2d_3x3 weight shape mismatch: x={x.shape}, W={W.shape}")
        H_out = (H_in - 1) // stride + 1
        W_out = (W_in - 1) // stride + 1
        ob = b.off if b is not None else O.NO_BIAS
        rg = x.rg or W.rg or (b is not None and b.rg)
        y = self.tensor((B, C_out, H_out, W_out), name, rg)
        self._e(
            O.PID_CONV2D_3X3,
            [0, x.off, W.off, ob, y.off, B, C_in, H_in, W_in, C_out, stride],
            B * C_out * H_out * W_out,
        )
        w_ref = self._save_for_bwd(W) if x.rg else [W.off]
        x_ref = self._save_for_bwd(x) if (W.rg or (b is not None and b.rg)) else [x.off]

        def bwd():
            dy = y.grad
            if x.rg:
                self._e(
                    O.PID_CONV2D_3X3,
                    [1 | O.ACC, self._g(x).off, w_ref[0], O.NO_BIAS, dy.off, B, C_in, H_in, W_in, C_out, stride],
                    B * C_in * H_in * W_in,
                )
            if W.rg or (b is not None and b.rg):
                odW = self._g(W).off if W.rg else self._alloc(W.size)
                odb = self._g(b).off if (b is not None and b.rg) else O.NO_BIAS
                tot = C_out * C_in * 9 + (0 if odb == O.NO_BIAS else C_out)
                self._e(
                    O.PID_CONV2D_3X3,
                    [2 | O.ACC, x_ref[0], odW, odb, dy.off, B, C_in, H_in, W_in, C_out, stride],
                    tot,
                )

        self.nodes.append((y, bwd))
        return y

    def maxpool2d_2x2(self, x: T, name: str = "") -> T:
        if len(x.shape) == 4:
            B, C, H_in, W_in = x.shape
            B_C = B * C
            out_shape = (B, C, H_in // 2, W_in // 2)
        elif len(x.shape) == 3:
            B_C, H_in, W_in = x.shape
            out_shape = (B_C, H_in // 2, W_in // 2)
        else:
            raise ValueError(f"maxpool2d_2x2 expects 3D or 4D tensor, got {x.shape}")
        y = self.tensor(out_shape, name, x.rg)
        oidx = self._alloc(y.size)
        self._e(O.PID_MAXPOOL2D_2X2, [0, x.off, y.off, oidx, B_C, H_in, W_in], y.size)

        def bwd():
            if x.rg:
                self._e(
                    O.PID_MAXPOOL2D_2X2,
                    [1 | O.ACC, self._g(x).off, y.grad.off, oidx, B_C, H_in, W_in],
                    x.size,
                )

        self.nodes.append((y, bwd))
        return y

    def fovea_polar(
        self, img: T, gaze: T, n_rings: int, n_rays: int,
        r_max: float = 0.6, alpha_r: float = 1.5, name: str = "",
    ) -> T:
        B, C, H_img, W_img = img.shape
        if gaze.shape != (B, 2):
            raise ValueError(f"fovea_polar expects gaze shape ({B}, 2), got {gaze.shape}")
        n_rr = (int(n_rings) & 0xFFFF) | ((int(n_rays) & 0xFFFF) << 16)
        y = self.tensor((B, C, n_rings, n_rays), name, img.rg or gaze.rg)
        tot = B * C * int(n_rings) * int(n_rays)
        self._e(
            O.PID_FOVEA_POLAR,
            [0, img.off, gaze.off, y.off, 0, B, C, H_img, W_img, n_rr, fbits(r_max), fbits(alpha_r)],
            tot,
        )
        img_ref = self._save_for_bwd(img) if (img.rg or gaze.rg) else [img.off]
        gaze_ref = self._save_for_bwd(gaze) if (img.rg or gaze.rg) else [gaze.off]

        def bwd():
            dy = y.grad
            if gaze.rg:
                self._e(
                    O.PID_FOVEA_POLAR,
                    [1 | O.ACC, img_ref[0], gaze_ref[0], dy.off, self._g(gaze).off, B, C, H_img, W_img, n_rr, fbits(r_max), fbits(alpha_r)],
                    B * 2,
                )
            if img.rg:
                self._e(
                    O.PID_FOVEA_POLAR,
                    [2 | O.ACC, img_ref[0], gaze_ref[0], dy.off, self._g(img).off, B, C, H_img, W_img, n_rr, fbits(r_max), fbits(alpha_r)],
                    tot,
                )

        self.nodes.append((y, bwd))
        return y

    # ---- neuro / cognitive heads (PR #820) -------------------------------
    def conn_kl(self, mu: T, lv: T, mu0: T, lv0: T, scale: float = 1.0, name: str = "") -> T:
        n = mu.size
        if lv.size != n or mu0.size != n or lv0.size != n:
            raise ValueError("conn_kl inputs must all have matching element counts")
        y = self.tensor(mu.shape, name, mu.rg or lv.rg)
        self._e(O.PID_CONN_KL, [0, mu.off, lv.off, mu0.off, lv0.off, y.off, 0, 0, n, fbits(scale)], n)
        mu_ref = self._save_for_bwd(mu) if (mu.rg or lv.rg) else [mu.off]
        lv_ref = self._save_for_bwd(lv) if (mu.rg or lv.rg) else [lv.off]
        mu0_ref = self._save_for_bwd(mu0) if (mu.rg or lv.rg) else [mu0.off]
        lv0_ref = self._save_for_bwd(lv0) if (mu.rg or lv.rg) else [lv0.off]

        def bwd():
            if mu.rg or lv.rg:
                odmu = self._g(mu).off if mu.rg else self._alloc(n)
                odlv = self._g(lv).off if lv.rg else self._alloc(n)
                self._e(
                    O.PID_CONN_KL,
                    [1 | O.ACC, mu_ref[0], lv_ref[0], mu0_ref[0], lv0_ref[0], y.grad.off, odmu, odlv, n, fbits(scale)],
                    n,
                )

        self.nodes.append((y, bwd))
        return y

    def hazard_nll(self, z: T, obs: T, scale: float = 1.0, name: str = "") -> T:
        B, T_steps = z.shape
        if obs.shape != (B, 2):
            raise ValueError(f"hazard_nll obs expected shape ({B}, 2), got {obs.shape}")
        y = self.tensor((B,), name, z.rg)
        self._e(O.PID_HAZARD_NLL, [0, z.off, obs.off, y.off, 0, B, T_steps, fbits(scale)], B)
        z_ref = self._save_for_bwd(z) if z.rg else [z.off]
        obs_ref = self._save_for_bwd(obs) if z.rg else [obs.off]

        def bwd():
            if z.rg:
                self._e(
                    O.PID_HAZARD_NLL,
                    [1 | O.ACC, z_ref[0], obs_ref[0], y.grad.off, self._g(z).off, B, T_steps, fbits(scale)],
                    B,
                )

        self.nodes.append((y, bwd))
        return y

    def expected_rt(self, z: T, t0: float = 0.0, dt_rt: float = 1.0, name: str = "") -> T:
        B, T_steps = z.shape
        y = self.tensor((B,), name, z.rg)
        self._e(O.PID_EXPECTED_RT, [0, z.off, y.off, 0, B, T_steps, fbits(t0), fbits(dt_rt)], B)
        z_ref = self._save_for_bwd(z) if z.rg else [z.off]

        def bwd():
            if z.rg:
                self._e(
                    O.PID_EXPECTED_RT,
                    [1 | O.ACC, z_ref[0], y.grad.off, self._g(z).off, B, T_steps, fbits(t0), fbits(dt_rt)],
                    B,
                )

        self.nodes.append((y, bwd))
        return y

    def rl_lik(self, logits: T, act_adv: T, ent_coef: float = 0.01, scale: float = 1.0, name: str = "") -> T:
        B, A = logits.shape
        if act_adv.shape != (B, 2):
            raise ValueError(f"rl_lik act_adv expected ({B}, 2), got {act_adv.shape}")
        y = self.tensor((B,), name, logits.rg)
        self._e(
            O.PID_RL_LIK,
            [0, logits.off, act_adv.off, y.off, 0, B, A, fbits(ent_coef), fbits(scale)],
            B,
        )
        logits_ref = self._save_for_bwd(logits) if logits.rg else [logits.off]
        act_ref = self._save_for_bwd(act_adv) if logits.rg else [act_adv.off]

        def bwd():
            if logits.rg:
                self._e(
                    O.PID_RL_LIK,
                    [1 | O.ACC, logits_ref[0], act_ref[0], y.grad.off, self._g(logits).off, B, A, fbits(ent_coef), fbits(scale)],
                    B,
                )

        self.nodes.append((y, bwd))
        return y

    def bold_step(
        self, state_in: T, dt: float = 0.05, kappa: float = 0.65, gamma_bw: float = 0.41,
        tau: float = 0.98, alpha_bw: float = 0.32, E0: float = 0.4, V0: float = 0.04,
        u: T | None = None, name: str = "",
    ) -> T:
        if u is not None:
            if len(state_in.shape) != 2 or state_in.shape[0] != 4:
                raise ValueError(f"When u is given, state_in must have shape (4, N), got {state_in.shape}")
            N = state_in.shape[1]
            if u.size != N:
                raise ValueError(f"bold_step drive u size {u.size} != N={N}")
            st_in = self.concat([u, state_in], shape=(5, N), name=(name or "bold") + ".in")
        else:
            if len(state_in.shape) != 2 or state_in.shape[0] != 5:
                raise ValueError(f"bold_step state_in must have shape (5, N), got {state_in.shape}")
            st_in = state_in
            N = st_in.shape[1]

        y = self.tensor((5, N), name, st_in.rg)
        self._e(
            O.PID_BOLD_STEP,
            [0, st_in.off, y.off, 0, N, fbits(dt), fbits(kappa), fbits(gamma_bw),
             fbits(tau), fbits(alpha_bw), fbits(E0), fbits(V0)],
            N,
        )
        st_ref = self._save_for_bwd(st_in) if st_in.rg else [st_in.off]

        def bwd():
            if st_in.rg:
                self._e(
                    O.PID_BOLD_STEP,
                    [1 | O.ACC, st_ref[0], y.grad.off, self._g(st_in).off, N,
                     fbits(dt), fbits(kappa), fbits(gamma_bw), fbits(tau), fbits(alpha_bw),
                     fbits(E0), fbits(V0)],
                    N,
                )

        self.nodes.append((y, bwd))
        return y

    # ---- backward / optimizer --------------------------------------------
    def backward(self, loss: T | None = None) -> None:
        gb = self.cur
        zero_idx = len(self.cmds)
        self._e(O.PID_UN, [0, 0, 1, O.U_AFFINE, 0, 0], 1)  # placeholder zeroing [gb, cur_end)
        if self.P:
            self.zero(self.P, self.P)
        if loss is not None:
            param_grad_hi = 2 * self.P if self.P is not None else 0
            for t, _ in self.nodes:
                if t.grad is not None and t.grad.off >= param_grad_hi and t.grad.off < gb:
                    self.zero(t.grad.off, t.grad.size)
            g_loss = self._g(loss)
            self.fill(g_loss.off, loss.size, 1.0)
        else:
            has_seed = any(isinstance(t.grad, T) for t, _ in self.nodes)
            if not has_seed:
                target = None
                for t, _ in reversed(self.nodes):
                    if t.size == 1 and t.rg:
                        target = t
                        break
                if target is None:
                    for t, _ in reversed(self.nodes):
                        if t.size == 1:
                            target = t
                            break
                if target is not None:
                    g_t = self._g(target)
                    self.fill(g_t.off, target.size, 1.0)
        for t, fn in reversed(self.nodes):
            if t.grad is not None:
                fn()
        n = self.cur - gb
        if n > 0:
            self.cmds[zero_idx] = Cmd(O.PID_UN, [gb, gb, n, O.U_AFFINE, fbits(0.0), fbits(0.0)], n)
        else:
            del self.cmds[zero_idx]

    def adam(self, lr_fn: Callable[[int], float], betas=(0.9, 0.99), eps: float = 1e-8, wd: float = 0.0) -> None:
        if self.P is None or self.P == 0:
            return
        b1, b2 = betas
        P = self.P

        def patch(k, a):
            t = k + 1
            a[5] = fbits(lr_fn(k))
            a[10] = fbits(1.0 / (1.0 - b1 ** t))
            a[11] = fbits(1.0 / (1.0 - b2 ** t))

        self._e(
            O.PID_ADAMW,
            [0, P, 0, P, P, fbits(1e-3), fbits(b1), fbits(b2), fbits(eps), fbits(wd), 0, 0],
            P,
            patch,
        )

    def log_loss(self, loss: T) -> None:
        """Append per-iteration scalar loss to ``out[k]``."""
        self._e(
            O.PID_XFER_EMB,
            [O.X_SIM_TO_OUT, loss.off, 0, 0, 1],
            1,
            lambda k, a: a.__setitem__(3, k),
        )

    # ---- packaging --------------------------------------------------------
    def build(self, static_blocks: Sequence[dict], n_iter: int, final_out: T | None = None, store_params: bool = True) -> Tape:
        if self.P is None:
            raise RuntimeError("seal() must be called before build()")
        self.finalize_data()
        tp = Tape()
        tp.n_iter = int(n_iter)
        names = [t.name for t, _ in self.data_tensors]
        if n_iter and static_blocks and names:
            rows = []
            for k in range(n_iter):
                blk = static_blocks[k % len(static_blocks)]
                rows.append(np.concatenate([np.asarray(blk[nm], np.float32).reshape(-1) for nm in names]))
            tp.static = np.concatenate(rows).astype(np.float32)
        init = np.zeros(self.P, np.float32)
        for off, arr in self._init:
            init[off : off + arr.size] = arr
        tp.sim_init = init
        tp.iter_cmds = list(self.cmds)
        out_total = int(n_iter)
        if store_params and self.P > 0:
            tp.post = [Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 0, 0, out_total, self.P], self.P)]
            out_total += self.P
        if final_out is not None:
            tp.post.append(
                Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, final_out.off, 0, out_total, final_out.size], final_out.size)
            )
            tp.meta["final_out_off"] = out_total
            out_total += final_out.size
        tp.sim_total = max(1, self.cur)
        tp.mf_total = max(1, 2 * self.P)
        tp.out_total = max(out_total, 1)
        tp.meta.update(P=self.P, n_iter=n_iter)
        return tp
