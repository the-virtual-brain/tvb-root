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

"""Cortico-Thalamic Multi-Head Self-Attention (CT-MHSA) neural mass model and
variational structural-effective connectivity helpers for TVB + cpp."""

from __future__ import annotations

from typing import Any, Dict, List as PyList, Optional, Sequence, Tuple
import numpy
import numpy as np

from tvb.basic.neotraits.api import Attr, Int, List, NArray, Range
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.models.base import Model


ACT_KIND_MAP: Dict[str, int] = {
    "relu": 0,
    "elup1": 1,
    "linear": 2,
    "tanh": 3,
}


def make_apical_matrix(sigma: float, d_k: int, n_heads: int = 1) -> np.ndarray:
    """Build Gaussian apical-afferent matrix ``A`` of shape ``(H, d_k, d_k)``."""
    if sigma <= 0.0:
        eye = np.eye(int(d_k), dtype=np.float32)
        return np.broadcast_to(eye, (int(n_heads), int(d_k), int(d_k))).copy()
    idx = np.arange(int(d_k), dtype=np.float32)
    diff = idx[:, None] - idx[None, :]
    kernel = np.exp(-(diff ** 2) / (2.0 * float(sigma) ** 2)).astype(np.float32)
    return np.broadcast_to(kernel, (int(n_heads), int(d_k), int(d_k))).copy()


def _as_scalar_array(val: Any, n_nodes: int) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size == 1:
        return np.full(n_nodes, float(arr[0]), dtype=np.float64)
    if arr.size == n_nodes:
        return arr
    raise ValueError(f"Expected parameter size 1 or {n_nodes}, got {arr.size}")


def _lecun_normal(rng: np.random.RandomState, shape: Tuple[int, ...], fan_in: int) -> np.ndarray:
    std = 1.0 / np.sqrt(max(1, int(fan_in)))
    return (rng.randn(*shape) * std).astype(np.float32)


class CorticoThalamicMHSA(Model):
    """Whole-brain Cortico-Thalamic Multi-Head Self-Attention (CT-MHSA) model.

    Maps each brain region to a multi-head linear self-attention block with
    fast synaptic plasticity (L2/3 key-value memory matrix ``M``), L5 query
    retrieval through optional apical Gaussian smoothing ``A``, and two scalar
    biophysical summary VOIs (`eeg_dipole`, `bw_drive`) so standard TVB
    ``EEG`` projection and ``BalloonWindkessel`` monitors attach directly.
    """

    n_heads = Int(label="Attention heads", default=2)
    d_k = Int(label="Key/query dimension", default=32)
    d_v = Int(label="Value dimension", default=32)
    d_model = Int(label="Model embedding dimension", default=64)

    lam = NArray(
        label="Memory update rate",
        default=numpy.array([0.40]),
        domain=Range(lo=0.0, hi=1.0, step=0.01),
        doc="Plasticity step factor u (used directly when tau <= 0).",
    )
    leak = NArray(
        label="Memory leak factor",
        default=numpy.array([0.05]),
        domain=Range(lo=0.0, hi=1.0, step=0.01),
        doc="Multiplicative memory decay coefficient.",
    )
    tau = NArray(
        label="Memory time constant",
        default=numpy.array([0.0]),
        domain=Range(lo=0.0, hi=500.0, step=1.0),
        doc="Continuous-time memory time constant; <=0 uses discrete Identity update.",
    )
    tau_y = NArray(
        label="Readout time constant",
        default=numpy.array([0.0]),
        domain=Range(lo=0.0, hi=100.0, step=0.5),
        doc="Output relaxation time constant; <=0 uses discrete Identity readout.",
    )
    act = Attr(
        field_type=str,
        default="relu",
        doc="Key/query feature map ('relu', 'elup1', 'linear', or 'tanh').",
    )
    delta_rule = NArray(
        label="Error-gated delta plasticity",
        default=numpy.array([1.0]),
        domain=Range(lo=0.0, hi=1.0, step=1.0),
        doc="1.0 => store residual (v - M k) k^T; 0.0 => plain outer product.",
    )
    norm_kq = NArray(
        label="L2-normalize keys and queries",
        default=numpy.array([1.0]),
        domain=Range(lo=0.0, hi=1.0, step=1.0),
        doc="1.0 => divide phi(k), phi(q) by ||.||_2 + 1e-3.",
    )
    use_block_residual = NArray(
        label="In-block input residual",
        default=numpy.array([1.0]),
        domain=Range(lo=0.0, hi=1.0, step=1.0),
        doc="1.0 => add x_in residual after head aggregation.",
    )
    use_ln = NArray(
        label="Apply layer normalization",
        default=numpy.array([0.0]),
        domain=Range(lo=0.0, hi=1.0, step=1.0),
        doc="1.0 => apply post-residual LayerNorm with (ln_gamma, ln_beta).",
    )
    input_sat = NArray(
        label="Input saturation scale",
        default=numpy.array([0.0]),
        domain=Range(lo=0.0, hi=20.0, step=0.5),
        doc="If > 0, apply input_sat * tanh(c / input_sat) to raw afferent coupling.",
    )
    bw_alpha = NArray(
        label="BW neural activity scale",
        default=numpy.array([0.5]),
        domain=Range(lo=-10.0, hi=10.0, step=0.05),
        doc="Coefficient on ||y_n||_2 / sqrt(d_model) in bw_drive.",
    )
    bw_beta = NArray(
        label="BW surprise scale",
        default=numpy.array([0.25]),
        domain=Range(lo=-10.0, hi=10.0, step=0.05),
        doc="Coefficient on mean_h(s_{n,h}) in bw_drive.",
    )
    sigma_a = Attr(field_type=float, default=0.0, doc="Apical Gaussian width sigma_A.")
    per_region_weights = Attr(
        field_type=bool, default=False, doc="Use per-region W_Q/W_K/W_V/W_Y when True."
    )
    weight_seed = Int(label="Default weight seed", default=0)

    W_Q = NArray(required=False, label="Query projection weights")
    W_K = NArray(required=False, label="Key projection weights")
    W_V = NArray(required=False, label="Value projection weights")
    W_Y = NArray(required=False, label="Output projection weights")
    A = NArray(required=False, label="Apical afferent matrices")
    ln_gamma = NArray(required=False, label="LayerNorm scale")
    ln_beta = NArray(required=False, label="LayerNorm bias")
    w_eeg = NArray(required=False, label="Linear EEG dipole readout vector")
    w_bw = NArray(required=False, label="Linear BOLD drive readout vector")

    state_variable_range = Attr(
        field_type=dict,
        default={},
        doc="State variable bounds for random initial conditions.",
    )
    variables_of_interest = List(
        of=str,
        label="Variables watched by Monitors",
        default=("eeg_dipole", "bw_drive"),
        doc="Default observed scalar VOIs (EEG dipole and Balloon-Windkessel drive).",
    )
    coupling_terms = ["Coupling_Term"]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._sync_dynamic_layout()

    def _sync_dynamic_layout(self) -> None:
        H = int(self.n_heads)
        dk = int(self.d_k)
        dv = int(self.d_v)
        D = int(self.d_model)
        if not (1 <= H <= 32 and 1 <= dk <= 128 and 1 <= dv <= 128 and 1 <= D <= 256):
            raise ValueError(
                f"CorticoThalamicMHSA dimensions out of range: "
                f"H={H}, d_k={dk}, d_v={dv}, d_model={D}"
            )
        if str(self.act) not in ACT_KIND_MAP:
            raise ValueError(
                f"Unknown act={self.act!r}; expected one of {tuple(ACT_KIND_MAP)}"
            )

        sv_names = tuple(
            [f"y_{d}" for d in range(D)]
            + [f"M_{k}" for k in range(H * dv * dk)]
            + [f"s_{h}" for h in range(H)]
            + ["eeg_dipole", "bw_drive"]
        )
        self.state_variables = sv_names
        self._nvar = len(sv_names)
        self.cvar = numpy.arange(D, dtype=numpy.int32)
        self.stvar = numpy.arange(D, dtype=numpy.int32)
        self.coupling_terms = [f"c_{d}" for d in range(D)]

        rng_range = {}
        for d in range(D):
            rng_range[f"y_{d}"] = numpy.array([-0.05, 0.05])
        for k in range(H * dv * dk):
            rng_range[f"M_{k}"] = numpy.array([0.0, 0.0])
        for h in range(H):
            rng_range[f"s_{h}"] = numpy.array([0.0, 0.0])
        rng_range["eeg_dipole"] = numpy.array([0.0, 0.0])
        rng_range["bw_drive"] = numpy.array([0.0, 0.0])
        self.state_variable_range = rng_range

    @property
    def act_kind(self) -> float:
        """Numeric activation code expected by ``cpp`` C++ IR."""
        return float(ACT_KIND_MAP[str(self.act)])

    _SPATIALIZED_ATTRS = (
        "lam",
        "leak",
        "tau",
        "tau_y",
        "delta_rule",
        "norm_kq",
        "use_block_residual",
        "use_ln",
        "input_sat",
        "bw_alpha",
        "bw_beta",
    )

    def _spatialize_model_parameters(self, sim):
        """Spatialize only the scalar dynamical NArray traits, skipping ints/flags and matrices."""
        spatial_reshape = self.spatial_param_reshape
        for param in self._SPATIALIZED_ATTRS:
            region_parameters = getattr(self, param)
            self._map_roi_param_to_surface(sim, param, region_parameters, spatial_reshape)
            self._reshape_model_param_for_modes(sim, param, spatial_reshape)

    def configure(self):
        self._sync_dynamic_layout()
        valid_set = set(self.state_variables)
        for vname in self.variables_of_interest:
            if vname not in valid_set:
                raise ValueError(
                    f"CorticoThalamicMHSA variable_of_interest {vname!r} not in state_variables"
                )
        self._ensure_weights()
        super().configure()

    def _ensure_weights(self, n_nodes: Optional[int] = None) -> None:
        H = int(self.n_heads)
        dk = int(self.d_k)
        dv = int(self.d_v)
        D = int(self.d_model)
        rng = np.random.RandomState(int(self.weight_seed))
        per_reg = bool(self.per_region_weights)

        prefix = (n_nodes, H) if (per_reg and n_nodes is not None) else (H,)
        need_per_reg_reinit = per_reg and n_nodes is not None
        auto_ids = getattr(self, "_auto_init_weight_ids", None)
        if auto_ids is None:
            auto_ids = {}
            self._auto_init_weight_ids = auto_ids

        for attr, tail, fan_in in (
            ("W_Q", (D, dk), D),
            ("W_K", (D, dk), D),
            ("W_V", (D, dv), D),
            ("W_Y", (dv, D), H * dv),
        ):
            cur = getattr(self, attr)
            cur_arr = None if cur is None else np.asarray(cur)
            is_unset = cur_arr is None or cur_arr.size == 0
            is_auto_3d_upgrade = (
                need_per_reg_reinit
                and not is_unset
                and cur_arr.ndim == 3
                and id(cur) == auto_ids.get(attr)
            )
            if is_unset or is_auto_3d_upgrade:
                arr = _lecun_normal(rng, prefix + tail, fan_in)
                setattr(self, attr, arr)
                if per_reg and n_nodes is None:
                    auto_ids[attr] = id(getattr(self, attr))
                else:
                    auto_ids.pop(attr, None)
            elif id(cur) != auto_ids.get(attr):
                auto_ids.pop(attr, None)

        if self.A is None or self.A.size == 0:
            self.A = make_apical_matrix(float(self.sigma_a), dk, H)
        else:
            self.A = np.asarray(self.A, dtype=np.float32)

        if self.ln_gamma is None or self.ln_gamma.size == 0:
            self.ln_gamma = np.ones((D,), dtype=np.float32)
        else:
            self.ln_gamma = np.asarray(self.ln_gamma, dtype=np.float32)
        if self.ln_beta is None or self.ln_beta.size == 0:
            self.ln_beta = np.zeros((D,), dtype=np.float32)
        else:
            self.ln_beta = np.asarray(self.ln_beta, dtype=np.float32)

        if self.w_eeg is None or self.w_eeg.size == 0:
            v = np.sin(np.arange(D, dtype=np.float32) * 0.7 + 0.3)
            self.w_eeg = (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
        else:
            self.w_eeg = np.asarray(self.w_eeg, dtype=np.float32)

        if self.w_bw is None or self.w_bw.size == 0:
            self.w_bw = np.zeros((D,), dtype=np.float32)
        else:
            self.w_bw = np.asarray(self.w_bw, dtype=np.float32)

    @property
    def y_slice(self) -> slice:
        return slice(0, int(self.d_model))

    @property
    def m_slice(self) -> slice:
        D = int(self.d_model)
        H = int(self.n_heads)
        return slice(D, D + H * int(self.d_v) * int(self.d_k))

    @property
    def s_slice(self) -> slice:
        D = int(self.d_model)
        H = int(self.n_heads)
        M_sz = H * int(self.d_v) * int(self.d_k)
        return slice(D + M_sz, D + M_sz + H)

    @property
    def eeg_index(self) -> int:
        return int(self.d_model) + int(self.n_heads) * int(self.d_v) * int(self.d_k) + int(self.n_heads)

    @property
    def bw_index(self) -> int:
        return self.eeg_index + 1

    def pack_state(
        self,
        y: np.ndarray,
        M: np.ndarray,
        s: Optional[np.ndarray] = None,
        eeg: Optional[np.ndarray] = None,
        bw: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Pack structured ``y (N, D)`` and ``M (N, H, d_v, d_k)`` into TVB state ``(nvar, N, 1)``."""
        y_arr = np.asarray(y, dtype=np.float32)
        M_arr = np.asarray(M, dtype=np.float32)
        N = int(y_arr.shape[0])
        H = int(self.n_heads)
        dk = int(self.d_k)
        dv = int(self.d_v)
        D = int(self.d_model)
        if y_arr.shape != (N, D):
            raise ValueError(f"Expected y shape ({N}, {D}), got {y_arr.shape}")
        if M_arr.shape != (N, H, dv, dk):
            raise ValueError(f"Expected M shape ({N}, {H}, {dv}, {dk}), got {M_arr.shape}")
        out = np.zeros((self.nvar, N, 1), dtype=np.float32)
        out[0:D, :, 0] = y_arr.T
        out[self.m_slice, :, 0] = M_arr.reshape(N, H * dv * dk).T
        if s is not None:
            out[self.s_slice, :, 0] = np.asarray(s, dtype=np.float32).reshape(N, H).T
        if eeg is not None:
            out[self.eeg_index, :, 0] = np.asarray(eeg, dtype=np.float32).reshape(N)
        if bw is not None:
            out[self.bw_index, :, 0] = np.asarray(bw, dtype=np.float32).reshape(N)
        return out

    def unpack_state(self, state_arr: np.ndarray) -> Dict[str, np.ndarray]:
        """Unpack TVB state ``(nvar, N, 1)`` into ``y``, ``M``, ``s``, ``eeg_dipole``, ``bw_drive``."""
        x = np.asarray(state_arr, dtype=np.float32)
        if x.ndim == 3:
            x = x[:, :, 0]
        N = int(x.shape[1])
        H = int(self.n_heads)
        dk = int(self.d_k)
        dv = int(self.d_v)
        D = int(self.d_model)
        return {
            "y": np.ascontiguousarray(x[0:D].T),
            "M": np.ascontiguousarray(x[self.m_slice].T.reshape(N, H, dv, dk)),
            "s": np.ascontiguousarray(x[self.s_slice].T),
            "eeg_dipole": np.ascontiguousarray(x[self.eeg_index]),
            "bw_drive": np.ascontiguousarray(x[self.bw_index]),
        }

    def expected_cpp_derived_size(self, n_nodes: Optional[int] = None) -> int:
        H = int(self.n_heads)
        dk = int(self.d_k)
        dv = int(self.d_v)
        D = int(self.d_model)
        if self.per_region_weights:
            if n_nodes is None and self.W_Q is not None and self.W_Q.ndim == 4:
                n_nodes = int(self.W_Q.shape[0])
            if n_nodes is None:
                raise ValueError("n_nodes is required when per_region_weights=True and W_Q is unset")
            N_w = int(n_nodes)
        else:
            N_w = 1
        return 1 + N_w * H * 2 * D * (dk + dv) + H * dk * dk + 4 * D

    def pack_cpp_derived_data(self, n_nodes: Optional[int] = None) -> np.ndarray:
        """Serialize weights/readouts for C++ ``MOD_CT_MHSA`` ``derived_data``."""
        self._ensure_weights(n_nodes=n_nodes)
        H = int(self.n_heads)
        dk = int(self.d_k)
        dv = int(self.d_v)
        D = int(self.d_model)
        per_reg = bool(self.per_region_weights)
        N_w = int(n_nodes) if (per_reg and n_nodes is not None) else (
            int(self.W_Q.shape[0]) if (per_reg and self.W_Q.ndim == 4) else 1
        )

        def _norm_w(w: np.ndarray, tail: Tuple[int, ...], name: str) -> np.ndarray:
            arr = np.asarray(w, dtype=np.float32)
            if per_reg:
                if arr.shape == tail:
                    arr = np.broadcast_to(arr[None, ...], (N_w,) + tail)
                elif arr.shape != (N_w,) + tail:
                    raise ValueError(f"{name}: expected shape {(N_w,) + tail}, got {arr.shape}")
            else:
                if arr.shape != tail:
                    raise ValueError(f"{name}: expected shape {tail}, got {arr.shape}")
            return np.ascontiguousarray(arr, dtype=np.float32).ravel()

        wq = _norm_w(self.W_Q, (H, D, dk), "W_Q")
        wk = _norm_w(self.W_K, (H, D, dk), "W_K")
        wv = _norm_w(self.W_V, (H, D, dv), "W_V")
        wy = _norm_w(self.W_Y, (H, dv, D), "W_Y")

        A_arr = np.asarray(self.A, dtype=np.float32)
        if A_arr.shape != (H, dk, dk):
            raise ValueError(f"A: expected shape {(H, dk, dk)}, got {A_arr.shape}")
        lg = np.ascontiguousarray(self.ln_gamma, dtype=np.float32).ravel()
        lb = np.ascontiguousarray(self.ln_beta, dtype=np.float32).ravel()
        we = np.ascontiguousarray(self.w_eeg, dtype=np.float32).ravel()
        wb = np.ascontiguousarray(self.w_bw, dtype=np.float32).ravel()
        for vec, nm in ((lg, "ln_gamma"), (lb, "ln_beta"), (we, "w_eeg"), (wb, "w_bw")):
            if vec.size != D:
                raise ValueError(f"{nm}: expected length {D}, got {vec.size}")

        flag = np.array([1.0 if per_reg else 0.0], dtype=np.float32)
        return np.concatenate(
            [flag, wq, wk, wv, wy, A_arr.ravel(), lg, lb, we, wb]
        ).astype(np.float32, copy=False)

    def cpp_param_vector(self, node: int = 0) -> np.ndarray:
        """Return the 16 scalar model parameters in C++ ``ModelRegistry`` order for ``node``."""
        act_code = float(ACT_KIND_MAP[str(self.act)])

        def _val(attr_val: Any) -> float:
            arr = np.asarray(attr_val, dtype=np.float32).ravel()
            if arr.size == 0:
                return 0.0
            return float(arr[node] if node < arr.size else arr[0])

        return np.array(
            [
                float(self.n_heads),
                float(self.d_k),
                float(self.d_v),
                float(self.d_model),
                _val(self.lam),
                _val(self.leak),
                _val(self.tau),
                _val(self.tau_y),
                act_code,
                _val(self.delta_rule),
                _val(self.norm_kq),
                _val(self.use_block_residual),
                _val(self.use_ln),
                _val(self.input_sat),
                _val(self.bw_alpha),
                _val(self.bw_beta),
            ],
            dtype=np.float32,
        )

    def _activate_kq(self, z: np.ndarray) -> np.ndarray:
        act = str(self.act)
        if act == "relu":
            return np.maximum(z, 0.0)
        if act == "elup1":
            return np.where(z >= 0.0, z + 1.0, np.exp(z))
        if act == "tanh":
            return np.tanh(z)
        return z

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """Evaluate CT-MHSA microcircuit update / ODE derivative for all regions.

        Matches C++ ``dfun_ct_mhsa``: returns next state directly when
        ``tau <= 0`` / ``tau_y <= 0`` (discrete map for ``Identity``), or the
        continuous derivative when ``tau > 0`` / ``tau_y > 0`` (for ``Euler``/``Heun``).
        """
        x_sv = np.asarray(state_variables, dtype=np.float64)
        c_arr = np.asarray(coupling, dtype=np.float64)
        was_2d = x_sv.ndim == 2
        if was_2d:
            x_sv = x_sv[:, :, None]
        if c_arr.ndim == 2:
            c_arr = c_arr[:, :, None]

        H = int(self.n_heads)
        dk = int(self.d_k)
        dv = int(self.d_v)
        D = int(self.d_model)
        n_nodes = int(x_sv.shape[1])
        n_modes = int(x_sv.shape[2])
        self._ensure_weights(n_nodes=n_nodes)

        lam = _as_scalar_array(self.lam, n_nodes)[:, None]
        leak = _as_scalar_array(self.leak, n_nodes)[:, None]
        tau = _as_scalar_array(self.tau, n_nodes)[:, None]
        tau_y = _as_scalar_array(self.tau_y, n_nodes)[:, None]
        delta_rule = _as_scalar_array(self.delta_rule, n_nodes)[:, None] != 0.0
        norm_kq = _as_scalar_array(self.norm_kq, n_nodes)[:, None] != 0.0
        use_res = _as_scalar_array(self.use_block_residual, n_nodes)[:, None] != 0.0
        use_ln = _as_scalar_array(self.use_ln, n_nodes)[:, None] != 0.0
        input_sat = _as_scalar_array(self.input_sat, n_nodes)[:, None]
        bw_alpha = _as_scalar_array(self.bw_alpha, n_nodes)[:, None]
        bw_beta = _as_scalar_array(self.bw_beta, n_nodes)[:, None]

        # Re-shape per mode cleanly (typically n_modes == 1).
        dx_out = np.zeros_like(x_sv, dtype=np.float64)
        for m_idx in range(n_modes):
            c_m = c_arr[:D, :, m_idx].T + (
                np.asarray(local_coupling, dtype=np.float64).T
                if np.ndim(local_coupling) > 0
                else float(local_coupling)
            )
            sat = input_sat[:, 0:1]
            x_in = np.where(sat > 0.0, sat * np.tanh(c_m / np.where(sat > 0.0, sat, 1.0)), c_m)

            M_old = x_sv[self.m_slice, :, m_idx].T.reshape(n_nodes, H, dv, dk)
            if self.per_region_weights:
                W_Q = self.W_Q.astype(np.float64)
                W_K = self.W_K.astype(np.float64)
                W_V = self.W_V.astype(np.float64)
                W_Y = self.W_Y.astype(np.float64)
                if W_Q.ndim == 3:
                    W_Q = np.broadcast_to(W_Q[None], (n_nodes, H, D, dk))
                if W_K.ndim == 3:
                    W_K = np.broadcast_to(W_K[None], (n_nodes, H, D, dk))
                if W_V.ndim == 3:
                    W_V = np.broadcast_to(W_V[None], (n_nodes, H, D, dv))
                if W_Y.ndim == 3:
                    W_Y = np.broadcast_to(W_Y[None], (n_nodes, H, dv, D))
                q = np.einsum("nd,nhdk->nhk", x_in, W_Q)
                k = np.einsum("nd,nhdk->nhk", x_in, W_K)
                v = np.einsum("nd,nhdv->nhv", x_in, W_V)
            else:
                q = np.einsum("nd,hdk->nhk", x_in, self.W_Q.astype(np.float64))
                k = np.einsum("nd,hdk->nhk", x_in, self.W_K.astype(np.float64))
                v = np.einsum("nd,hdv->nhv", x_in, self.W_V.astype(np.float64))

            k = self._activate_kq(k)
            q = self._activate_kq(q)
            if np.any(norm_kq):
                k_norm = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-3)
                q_norm = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-3)
                nk_mask = norm_kq[:, :, None]
                k = np.where(nk_mask, k_norm, k)
                q = np.where(nk_mask, q_norm, q)

            tau_2 = tau[:, :, None, None]
            lam_2 = lam[:, :, None, None]
            leak_2 = leak[:, :, None, None]
            u_rate = np.where(tau_2 > 0.0, 1.0 / np.where(tau_2 > 0.0, tau_2, 1.0), lam_2)

            o_pred = np.einsum("nhvk,nhk->nhv", M_old, k)
            v_err = np.where(delta_rule[:, :, None], v - o_pred, v)
            target = np.einsum("nhv,nhk->nhvk", v_err, k)
            dM = u_rate * (target - leak_2 * M_old)
            discrete_m = tau <= 0.0
            M_eval = np.where(discrete_m[:, :, None, None], M_old + dM, M_old)
            s_raw = np.linalg.norm(dM, axis=(-2, -1))  # (N, H)

            Aq = np.einsum("hik,nhk->nhi", self.A.astype(np.float64), q)
            o = np.einsum("nhvk,nhk->nhv", M_eval, Aq)
            if self.per_region_weights:
                y_raw = np.einsum("nhv,nhvd->nd", o, W_Y)
            else:
                y_raw = np.einsum("nhv,hvd->nd", o, self.W_Y.astype(np.float64))

            y_raw = np.where(use_res, y_raw + x_in, y_raw)
            if np.any(use_ln):
                mean = np.mean(y_raw, axis=-1, keepdims=True)
                var = np.var(y_raw, axis=-1, keepdims=True)
                y_ln = self.ln_gamma.astype(np.float64) * (y_raw - mean) / np.sqrt(var + 1e-5) + self.ln_beta.astype(np.float64)
                y_raw = np.where(use_ln, y_ln, y_raw)

            eeg_raw = y_raw @ self.w_eeg.astype(np.float64)
            bw_raw = (
                bw_alpha[:, 0] * np.sqrt(np.mean(y_raw ** 2, axis=-1))
                + bw_beta[:, 0] * np.mean(s_raw, axis=-1)
                + (y_raw @ self.w_bw.astype(np.float64))
            )

            discrete_y = tau_y[:, 0] <= 0.0
            inv_ty = np.where(discrete_y, 1.0, 1.0 / np.where(~discrete_y, tau_y[:, 0], 1.0))

            y_old = x_sv[0:D, :, m_idx].T
            s_old = x_sv[self.s_slice, :, m_idx].T
            eeg_old = x_sv[self.eeg_index, :, m_idx]
            bw_old = x_sv[self.bw_index, :, m_idx]

            dy = np.where(discrete_y[:, None], y_raw, (y_raw - y_old) * inv_ty[:, None])
            dM_out = np.where(discrete_m[:, :, None, None], M_eval, dM)
            ds = np.where(discrete_y[:, None], s_raw, (s_raw - s_old) * inv_ty[:, None])
            deeg = np.where(discrete_y, eeg_raw, (eeg_raw - eeg_old) * inv_ty)
            dbw = np.where(discrete_y, bw_raw, (bw_raw - bw_old) * inv_ty)

            dx_out[0:D, :, m_idx] = dy.T
            dx_out[self.m_slice, :, m_idx] = dM_out.reshape(n_nodes, H * dv * dk).T
            dx_out[self.s_slice, :, m_idx] = ds.T
            dx_out[self.eeg_index, :, m_idx] = deeg
            dx_out[self.bw_index, :, m_idx] = dbw

        return dx_out[:, :, 0] if was_2d else dx_out

    @classmethod
    def from_vbjax(
        cls,
        core_params: Any,
        hp: Any,
        *,
        tau_y: float = 0.0,
        input_sat: float = 0.0,
        bw_alpha: float = 0.5,
        bw_beta: float = 0.25,
        w_eeg: Optional[np.ndarray] = None,
        w_bw: Optional[np.ndarray] = None,
        discrete_tau: bool = True,
    ) -> "CorticoThalamicMHSA":
        """Construct a configured ``CorticoThalamicMHSA`` from ``vbjax`` ``CTMHSAParams`` & ``Hyperparameters``."""
        hp_lam = float(np.asarray(getattr(hp, "memory_update_rate", hp.lam)))
        tau_eff = 0.0 if discrete_tau else float(hp.tau)
        per_reg = bool(getattr(hp, "per_region_weights", False))
        wq = np.asarray(core_params.W_Q, dtype=np.float32)
        wk = np.asarray(core_params.W_K, dtype=np.float32)
        wv = np.asarray(core_params.W_V, dtype=np.float32)
        wy = np.asarray(core_params.W_Y, dtype=np.float32)
        A_arr = np.asarray(core_params.A, dtype=np.float32)
        ln_g = (
            np.asarray(core_params.ln_gamma, dtype=np.float32)
            if getattr(core_params, "ln_gamma", None) is not None
            else None
        )
        ln_b = (
            np.asarray(core_params.ln_beta, dtype=np.float32)
            if getattr(core_params, "ln_beta", None) is not None
            else None
        )
        model = cls(
            n_heads=int(hp.n_heads),
            d_k=int(hp.d_k),
            d_v=int(hp.d_v),
            d_model=int(hp.d_model),
            lam=np.array([hp_lam]),
            leak=np.array([float(hp.leak)]),
            tau=np.array([tau_eff]),
            tau_y=np.array([float(tau_y)]),
            act=str(hp.act),
            delta_rule=np.array([float(int(bool(getattr(hp, "delta_rule", 0))))]),
            norm_kq=np.array([float(int(bool(getattr(hp, "norm_kq", False))))]),
            use_block_residual=np.array([float(int(bool(hp.use_block_residual)))]),
            use_ln=np.array([float(int(bool(hp.use_ln)))]),
            input_sat=np.array([float(input_sat)]),
            bw_alpha=np.array([float(bw_alpha)]),
            bw_beta=np.array([float(bw_beta)]),
            sigma_a=float(getattr(hp, "sigma_a", 0.0)),
            per_region_weights=per_reg or wq.ndim == 4,
            W_Q=wq,
            W_K=wk,
            W_V=wv,
            W_Y=wy,
            A=A_arr,
            ln_gamma=ln_g,
            ln_beta=ln_b,
            w_eeg=w_eeg,
            w_bw=w_bw,
        )
        model.configure()
        return model

    def to_vbjax(self, weights: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        """Export model weights and hyperparams as plain dicts matching ``vbjax`` layouts."""
        N_w = int(np.asarray(weights).shape[0])
        self._ensure_weights(n_nodes=N_w)

        def _exp_w(w: np.ndarray) -> np.ndarray:
            arr = np.asarray(w, dtype=np.float32)
            if self.per_region_weights and arr.ndim == 3:
                return np.broadcast_to(arr[None, ...], (N_w,) + arr.shape).copy()
            return arr.copy()

        hp_dict = dict(
            n_heads=int(self.n_heads),
            d_k=int(self.d_k),
            d_v=int(self.d_v),
            d_model=int(self.d_model),
            lam=float(np.asarray(self.lam).flat[0]),
            leak=float(np.asarray(self.leak).flat[0]),
            tau=float(np.asarray(self.tau).flat[0]),
            act=str(self.act),
            use_block_residual=bool(np.asarray(self.use_block_residual).flat[0] != 0.0),
            use_ln=bool(np.asarray(self.use_ln).flat[0] != 0.0),
            sigma_a=float(self.sigma_a),
            delta_rule=int(np.asarray(self.delta_rule).flat[0] != 0.0),
            per_region_weights=bool(self.per_region_weights),
            norm_kq=bool(np.asarray(self.norm_kq).flat[0] != 0.0),
        )
        params_dict = {
            "W_Q": _exp_w(self.W_Q),
            "W_K": _exp_w(self.W_K),
            "W_V": _exp_w(self.W_V),
            "W_Y": _exp_w(self.W_Y),
            "C": np.asarray(weights, dtype=np.float32).copy(),
            "A": self.A.copy(),
            "ln_gamma": self.ln_gamma.copy(),
            "ln_beta": self.ln_beta.copy(),
        }
        return hp_dict, params_dict

    @staticmethod
    def compute_laminar_dipole(x_trace: np.ndarray, y_trace: np.ndarray, surprise_trace: np.ndarray) -> np.ndarray:
        """Compute L2/3-basal vs L5-apical cortical dipole proxy (delegates to ``vsearch.forward_monitors``)."""
        from tvb.simulator.active.vsearch.forward_monitors import compute_laminar_dipole

        return compute_laminar_dipole(x_trace, y_trace, surprise_trace)

    @staticmethod
    def compute_bold_drive(
        x_seq: np.ndarray, y_seq: np.ndarray, surprise_seq: np.ndarray, mode: str = "metabolic"
    ) -> np.ndarray:
        """Compute bounded Balloon-Windkessel drive proxy (delegates to ``vsearch.forward_monitors``)."""
        from tvb.simulator.active.vsearch.forward_monitors import compute_bold_drive

        return compute_bold_drive(x_seq, y_seq, surprise_seq, mode=mode)


class VariationalConnectivity(Connectivity):
    """TVB ``Connectivity`` subclass with learned log-normal edge posteriors and
    causal integer tract lags matching ``vbjax`` (`[post, pre]`, no transpose)."""

    conn_mu = NArray(required=False, label="Posterior edge mean")
    conn_logvar = NArray(required=False, label="Posterior edge log-variance")
    coupling_g = Attr(field_type=float, default=0.7)
    allow_new_pos_edges = Attr(field_type=bool, default=True)
    prior_anat_std = Attr(field_type=float, default=0.35)
    prior_new_mean = Attr(field_type=float, default=-7.5)
    prior_new_std = Attr(field_type=float, default=1.2)
    causal_lags = Attr(field_type=bool, default=True)

    def configure(self):
        super().configure()
        w = np.asarray(self.weights, dtype=np.float32)
        N = int(w.shape[0])
        m_anat = (w > 0).astype(np.float32)
        m_new = (1.0 - np.eye(N, dtype=np.float32)) * (1.0 - m_anat)
        if self.conn_mu is None or self.conn_mu.size == 0:
            self.conn_mu = (m_new * float(self.prior_new_mean)).astype(np.float32)
        else:
            self.conn_mu = np.asarray(self.conn_mu, dtype=np.float32)
        if self.conn_logvar is None or self.conn_logvar.size == 0:
            self.conn_logvar = np.full((N, N), np.log(0.05 ** 2), dtype=np.float32)
        else:
            self.conn_logvar = np.asarray(self.conn_logvar, dtype=np.float32)

    def causal_idelays(
        self, dt: float, v_c: Optional[float] = None
    ) -> np.ndarray:
        """Compute causal integer ring-buffer delays ``idelays = max(0, floor(L / (v_c * dt)) - 1)``.

        Because TVB / C++ IR pre-step projections read ``t_abs - 1 - idelay``,
        ``idelay = 0`` matches 1-step causal delay (`lag = 1`).
        """
        eff_v = (
            float(np.asarray(self.speed).flat[0])
            if v_c is None
            else float(v_c)
        )
        raw = np.floor(np.asarray(self.tract_lengths, dtype=np.float64) / (eff_v * float(dt))).astype(np.int32)
        return np.maximum(0, raw - 1)

    def set_idelays(self, dt):
        if bool(self.causal_lags):
            self.delays = np.asarray(self.tract_lengths, dtype=np.float64) / np.asarray(self.speed, dtype=np.float64)
            self.idelays = self.causal_idelays(float(dt))
            self.has_delays = self.idelays.any()
            self._horizon = int(self.idelays.max()) + 1
            nn = int(self.idelays.shape[0])
            self.inodes = numpy.tile(numpy.r_[:nn], (nn, 1))
            self.delay_indices = self.idelays * nn + self.inodes
        else:
            super().set_idelays(dt)

    def _kl_and_masks(
        self,
        prior_new_mean_override: Optional[float] = None,
        new_edge_scale_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float]:
        c_anat = np.asarray(self.weights, dtype=np.float32)
        N = int(c_anat.shape[0])
        m_anat = (c_anat > 0).astype(np.float32)
        if self.allow_new_pos_edges:
            m_new = (1.0 - np.eye(N, dtype=np.float32)) * (1.0 - m_anat)
        else:
            m_new = np.zeros((N, N), dtype=np.float32)
        scale_new = 1.0 if new_edge_scale_override is None else float(new_edge_scale_override)
        active = m_anat + m_new * np.float32(scale_new)
        prior_mask = m_anat + m_new

        logvar = np.clip(np.asarray(self.conn_logvar, dtype=np.float32), -12.0, 2.0)
        var = np.exp(logvar)
        std = np.sqrt(var)
        mu = np.asarray(self.conn_mu, dtype=np.float32)

        prior_new_m = (
            float(self.prior_new_mean)
            if prior_new_mean_override is None
            else float(prior_new_mean_override)
        )
        mu_0 = m_new * np.float32(prior_new_m)
        var_0 = (
            m_anat * (float(self.prior_anat_std) ** 2)
            + m_new * (float(self.prior_new_std) ** 2)
            + (1.0 - prior_mask) * 1.0
        )
        kl_edge = 0.5 * ((var + (mu - mu_0) ** 2) / var_0 - 1.0 - logvar + np.log(var_0))
        kl_total = float(np.sum(kl_edge * active))
        return c_anat, m_anat, m_new, scale_new, std, mu, kl_total

    def sample_weights(
        self,
        rng: Optional[np.random.RandomState] = None,
        batch_size: int = 1,
        deterministic: bool = False,
        prior_new_mean_override: Optional[float] = None,
        new_edge_scale_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """Sample ``(B, N, N)`` positive effective connectivity matrices and scalar KL."""
        if self.conn_mu is None or self.conn_logvar is None:
            self.configure()
        c_anat, m_anat, m_new, scale_new, std, mu, kl_total = self._kl_and_masks(
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )
        B = int(batch_size)
        N = int(c_anat.shape[0])
        if deterministic or rng is None:
            z = np.broadcast_to(mu[None, :, :], (B, N, N))
        else:
            eps = rng.randn(B, N, N).astype(np.float32)
            z = mu[None, :, :] + std[None, :, :] * eps
        c_batch = float(self.coupling_g) * (
            c_anat[None, :, :] * np.exp(np.clip(z, -10.0, 4.0)) * m_anat[None, :, :]
            + np.float32(scale_new) * np.exp(np.clip(z, -12.0, 2.0)) * m_new[None, :, :]
        )
        return c_batch.astype(np.float32, copy=False), kl_total

    def sample_csr_weights(
        self,
        indptr: np.ndarray,
        indices: np.ndarray,
        rng: Optional[np.random.RandomState] = None,
        batch_size: int = 1,
        deterministic: bool = False,
        prior_new_mean_override: Optional[float] = None,
        new_edge_scale_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """Sample batched CSR edge weights ``(B, nnz)`` matching compiled IR topology."""
        c_batch, kl = self.sample_weights(
            rng=rng,
            batch_size=batch_size,
            deterministic=deterministic,
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )
        ind = np.asarray(indptr, dtype=np.int32)
        col = np.asarray(indices, dtype=np.int32)
        row = np.repeat(np.arange(ind.size - 1, dtype=np.int32), np.diff(ind))
        return np.ascontiguousarray(c_batch[:, row, col], dtype=np.float32), kl

    def summarize_posterior(
        self,
        top_k: int = 10,
        prior_new_mean_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return posterior edge modification SNR & 95% credible intervals."""
        if self.conn_mu is None or self.conn_logvar is None:
            self.configure()
        c_anat = np.asarray(self.weights, dtype=np.float32)
        mu = np.asarray(self.conn_mu, dtype=np.float32)
        logvar = np.clip(np.asarray(self.conn_logvar, dtype=np.float32), -12.0, 2.0)
        std = np.exp(0.5 * logvar)
        N = int(c_anat.shape[0])
        labels = [str(x) for x in self.region_labels]
        m_anat = c_anat > 0
        m_new = (~np.eye(N, dtype=bool)) & (~m_anat)
        g = float(self.coupling_g)
        eff_pnm = float(self.prior_new_mean if prior_new_mean_override is None else prior_new_mean_override)

        anat_rows: PyList[Dict[str, Any]] = []
        for i in range(N):
            for j in range(N):
                if m_anat[i, j]:
                    snr = float(abs(mu[i, j]) / (std[i, j] + 1e-8))
                    anat_rows.append(
                        {
                            "src": labels[j],
                            "dst": labels[i],
                            "c_anat": float(c_anat[i, j]),
                            "mu": float(mu[i, j]),
                            "std": float(std[i, j]),
                            "snr": snr,
                            "med_mult": float(np.exp(mu[i, j])),
                            "ci95_mult": (
                                float(np.exp(mu[i, j] - 1.96 * std[i, j])),
                                float(np.exp(mu[i, j] + 1.96 * std[i, j])),
                            ),
                            "med_eff": float(g * c_anat[i, j] * np.exp(mu[i, j])),
                        }
                    )
        anat_rows.sort(key=lambda r: r["snr"], reverse=True)

        new_rows: PyList[Dict[str, Any]] = []
        if self.allow_new_pos_edges:
            for i in range(N):
                for j in range(N):
                    if m_new[i, j]:
                        snr = float(abs(mu[i, j] - eff_pnm) / (std[i, j] + 1e-8))
                        new_rows.append(
                            {
                                "src": labels[j],
                                "dst": labels[i],
                                "mu": float(mu[i, j]),
                                "std": float(std[i, j]),
                                "snr": snr,
                                "med_weight": float(g * np.exp(mu[i, j])),
                                "ci95_weight": (
                                    float(g * np.exp(mu[i, j] - 1.96 * std[i, j])),
                                    float(g * np.exp(mu[i, j] + 1.96 * std[i, j])),
                                ),
                            }
                        )
            new_rows.sort(key=lambda r: r["snr"], reverse=True)

        return {
            "top_modified_anatomical": anat_rows[:top_k],
            "top_new_positive_edges": new_rows[:top_k],
            "mean_anat_snr": float(np.mean([r["snr"] for r in anat_rows])) if anat_rows else 0.0,
            "max_anat_snr": float(anat_rows[0]["snr"]) if anat_rows else 0.0,
            "mean_new_snr": float(np.mean([r["snr"] for r in new_rows])) if new_rows else 0.0,
            "max_new_snr": float(new_rows[0]["snr"]) if new_rows else 0.0,
        }
