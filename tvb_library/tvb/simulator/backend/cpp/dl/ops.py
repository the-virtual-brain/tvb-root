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

"""20-op PR #820 autodiff training-tape ABI (shared across CPU / WGSL / Metal / WebGPU).

One command = (pipeline id, grid size, 12 u32 args, total thread count).
All tensors live in the ``sim`` arena (f32 words). ``static`` holds per-iteration
data, ``mf`` holds AdamW moments, and ``out`` receives exported scalars/tensors.
"""

from __future__ import annotations

import struct
from typing import Sequence

import numpy as np

# ---- 20-op pipeline IDs (must match shaders_dl/00..19 bit-for-bit) --------
PID_UN = 0
PID_BIN = 1
PID_LN = 2
PID_LN_BWD = 3
PID_SMAX = 4
PID_GEMM = 5
PID_ROPE = 6
PID_XFER_EMB = 7
PID_XENT = 8
PID_RED_AXIS = 9
PID_TRANSPOSE = 10
PID_ADAMW = 11
PID_CONV2D_3X3 = 12
PID_MAXPOOL2D_2X2 = 13
PID_FOVEA_POLAR = 14
PID_CONN_KL = 15
PID_HAZARD_NLL = 16
PID_EXPECTED_RT = 17
PID_RL_LIK = 18
PID_BOLD_STEP = 19
N_PIDS = 20

PID_NAMES = (
    "un",
    "bin",
    "ln",
    "ln_bwd",
    "smax",
    "gemm",
    "rope",
    "xfer_emb",
    "xent",
    "red_axis",
    "transpose",
    "adamw",
    "conv2d_3x3",
    "maxpool2d_2x2",
    "fovea_polar",
    "conn_kl",
    "hazard_nll",
    "expected_rt",
    "rl_lik",
    "bold_step",
)

# ---- Common accumulate flag bit -------------------------------------------
ACC = 256

# ---- Op 0: UN sub-ops (bit 8 = ACC) --------------------------------------
# U_AFFINE with alpha == 0.0 short-circuits to exact beta fill (no NaN read).
(
    U_AFFINE,
    U_TANH,
    U_RELU,
    U_GELU,
    U_SIGMOID,
    U_SILU,
    U_EXP,
    U_LOG,
    U_SQUARE,
    U_SQRT,
    U_SOFTPLUS,
) = range(11)

# ---- Op 1: BIN sub-ops (bit 8 = ACC) -------------------------------------
(
    B_ADD,
    B_SUB,
    B_MUL,
    B_DIV,
    B_TANH_BWD,
    B_RELU_BWD,
    B_GELU_BWD,
    B_SIG_BWD,
    B_SILU_BWD,
    B_SOFTPLUS_BWD,
) = range(10)

# ---- Op 4: SMAX mode_flags bits ------------------------------------------
SMAX_FWD = 0
SMAX_BWD = 1
SMAX_CAUSAL = 2

# ---- Op 5: GEMM flag bits ------------------------------------------------
G_TA = 1
G_TB = 2
G_ACC = 4
G_BCAST_A = 8
G_BCAST_B = 16

# ---- Op 7: XFER_EMB modes ------------------------------------------------
(
    X_STATIC_TO_SIM,
    X_SIM_TO_OUT,
    X_SIM_TO_SIM,
    X_EMB_GATHER,
    X_EMB_SCATTER_ADD,
) = range(5)

LN_EPS = 1e-5
MAX_ARGS = 12
PC_WORDS = 16
NO_BIAS = 0xFFFFFFFF


def fbits(x: float) -> int:
    """Pack a Python float as an IEEE-754 float32 uint32 bit pattern."""
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_f(u: int) -> float:
    """Unpack an IEEE-754 float32 uint32 bit pattern into a Python float."""
    return struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0]


class Cmd:
    """One tape command; ``patch`` lets multi-iteration replication vary args."""

    __slots__ = ("pid", "args", "total", "patch")

    def __init__(self, pid: int, args: Sequence[int], total: int, patch=None):
        a = [int(v) & 0xFFFFFFFF for v in args]
        if len(a) > MAX_ARGS:
            raise ValueError(f"Command pid={pid} received {len(a)} args > MAX_ARGS={MAX_ARGS}")
        a += [0] * (MAX_ARGS - len(a))
        self.pid = int(pid)
        self.args = a
        self.total = max(1, int(total))
        self.patch = patch  # callable(iter_index, args_list) -> None


def pack_cmds(cmds: Sequence[Cmd], max_wg_x: int = 65535) -> tuple[np.ndarray, np.ndarray]:
    """Pack a command sequence into ``(meta: u32[n, 4], pc: u32[n, 16])``.

    ``meta[i] = [pid, min((total + 63) // 64, max_wg_x), i, 0]``
    ``pc[i]   = [*args(12), total, 0, 0, 0]``
    """
    expanded: list[Cmd] = []
    for c in cmds:
        if c.pid == PID_FOVEA_POLAR and len(c.args) >= 9:
            mode_acc = int(c.args[0])
            if (mode_acc & 0xFF) == 2 and (mode_acc & ACC) == 0:
                odest = int(c.args[4])
                n_img = int(c.args[5]) * int(c.args[6]) * int(c.args[7]) * int(c.args[8])
                if n_img > 0:
                    expanded.append(Cmd(PID_UN, [odest, odest, n_img, U_AFFINE, 0, 0], n_img))
        expanded.append(c)

    n = len(expanded)
    meta = np.zeros((n, 4), dtype=np.uint32)
    pc = np.zeros((n, PC_WORDS), dtype=np.uint32)
    for i, c in enumerate(expanded):
        meta[i, 0] = c.pid
        meta[i, 1] = min((c.total + 63) // 64, max_wg_x)
        meta[i, 2] = i
        meta[i, 3] = 0
        pc[i, :MAX_ARGS] = c.args
        pc[i, 12] = c.total
    return meta, pc
