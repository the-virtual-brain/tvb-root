# -*- coding: utf-8 -*-
"""Standalone ``_cpp_train`` Brain-IR compute & autodiff bridge (cpu-openmp / vulkan / metal)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_IMPORT_ERROR: Optional[BaseException] = None

try:
    from . import _cpp_train  # type: ignore[attr-defined]

    _HAS_CPP_TRAIN = True
except BaseException as exc:  # pragma: no cover - build without TVB_CPP_TRAIN
    _cpp_train = None  # type: ignore[assignment]
    _HAS_CPP_TRAIN = False
    _IMPORT_ERROR = exc


def is_available() -> bool:
    """Return True if the standalone ``_cpp_train`` native extension is available."""
    return bool(_HAS_CPP_TRAIN)


def require_cpp_train() -> Any:
    """Return the ``_cpp_train`` extension module or raise a clear ImportError."""
    if not _HAS_CPP_TRAIN or _cpp_train is None:
        raise ImportError(
            "tvb.simulator.backend.cpp._cpp_train is not built in this environment "
            f"(build with -DTVB_CPP_TRAIN=ON; detail: {_IMPORT_ERROR!r})"
        )
    return _cpp_train


def list_devices() -> List[Dict[str, Any]]:
    """Enumerate available standalone compute devices (cpu-openmp / vulkan / metal)."""
    mod = require_cpp_train()
    return [dict(d) for d in mod.list_devices()]


def verify_ir_ops(backend: str = "auto", n_threads: int = 0) -> Dict[str, Any]:
    """Run elementwise / LayerNorm / MatMul numerical verification on ``backend``."""
    mod = require_cpp_train()
    return dict(mod.verify_ir_ops(backend=str(backend), n_threads=int(n_threads)))


def benchmark_ct_mhsa_scan(
    *,
    backend: str = "auto",
    batch_size: int = 16,
    n_regions: int = 38,
    n_heads: int = 2,
    d_k: int = 32,
    d_v: int = 32,
    n_steps: int = 10,
    act_kind: int = 0,
    delta_rule: bool = True,
    norm_kq: bool = True,
    warmup: int = 2,
    iters: int = 5,
    n_threads: int = 0,
    check_parity: bool = True,
) -> Dict[str, Any]:
    """Benchmark standalone CT-MHSA forward+backward fast-weight scan on ``backend``."""
    mod = require_cpp_train()
    return dict(
        mod.benchmark_ct_mhsa_scan(
            backend=str(backend),
            batch_size=int(batch_size),
            n_regions=int(n_regions),
            n_heads=int(n_heads),
            d_k=int(d_k),
            d_v=int(d_v),
            n_steps=int(n_steps),
            act_kind=int(act_kind),
            delta_rule=bool(delta_rule),
            norm_kq=bool(norm_kq),
            warmup=int(warmup),
            iters=int(iters),
            n_threads=int(n_threads),
            check_parity=bool(check_parity),
        )
    )


class CtMhsaIrSession:
    """Persistent execution session for TVB ``CorticoThalamicMHSA`` + causal lags.

    Consumes compiled TVB C++ IR (``_cpp.ir.CompiledNetwork``) and runs on
    standalone ``cpu-openmp``, ``vulkan``, or ``metal``. Classic continuous/stiff ODEs, surface
    simulations, and biophysical monitors remain on ``_cpp``'s ``IrRunner``.
    """

    def __init__(
        self,
        *,
        backend: str,
        n_nodes: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_model: int,
        batch_size: int,
        horizon: int,
        act_kind: int,
        delta_rule: bool,
        norm_kq: bool,
        use_block_residual: bool,
        use_ln: bool,
        per_region_weights: bool,
        input_sat: float,
        proj_scale: float,
        lam: np.ndarray,
        leak: np.ndarray,
        derived_data: np.ndarray,
        csr_weights: np.ndarray,
        csr_indices: np.ndarray,
        csr_indptr: np.ndarray,
        csr_idelays: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        mod = require_cpp_train()
        self.n_nodes = int(n_nodes)
        self.n_heads = int(n_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.d_model = int(d_model)
        self.batch_size = int(batch_size)
        self.horizon = int(horizon)
        self._csr_indptr = np.ascontiguousarray(csr_indptr, dtype=np.int32)
        self._csr_indices = np.ascontiguousarray(csr_indices, dtype=np.int32)
        self._csr_rows = self._expand_csr_rows(self._csr_indptr)
        self._sess = mod.CtMhsaIrSession(
            backend=str(backend),
            n_nodes=self.n_nodes,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            d_model=self.d_model,
            batch_size=self.batch_size,
            horizon=self.horizon,
            act_kind=int(act_kind),
            delta_rule=bool(delta_rule),
            norm_kq=bool(norm_kq),
            use_block_residual=bool(use_block_residual),
            use_ln=bool(use_ln),
            per_region_weights=bool(per_region_weights),
            input_sat=float(input_sat),
            proj_scale=float(proj_scale),
            lam=np.ascontiguousarray(lam, dtype=np.float32),
            leak=np.ascontiguousarray(leak, dtype=np.float32),
            derived_data=np.ascontiguousarray(derived_data, dtype=np.float32),
            csr_weights=np.ascontiguousarray(csr_weights, dtype=np.float32),
            csr_indices=self._csr_indices,
            csr_indptr=self._csr_indptr,
            csr_idelays=np.ascontiguousarray(csr_idelays, dtype=np.int32),
            n_threads=int(n_threads),
        )

    @staticmethod
    def _expand_csr_rows(indptr: np.ndarray) -> np.ndarray:
        counts = np.diff(indptr)
        return np.repeat(np.arange(counts.size, dtype=np.int32), counts)

    @property
    def backend_family(self) -> str:
        return str(self._sess.backend_family)

    @property
    def device_name(self) -> str:
        return str(self._sess.device_name)

    @property
    def device_desc(self) -> str:
        return str(self._sess.device_desc)

    @property
    def primary_is_cpu(self) -> bool:
        return bool(self._sess.primary_is_cpu)

    @property
    def last_fallback_nodes(self) -> int:
        return int(self._sess.last_fallback_nodes)

    @classmethod
    def from_simulator(
        cls,
        mosaic_sim: Any,
        *,
        backend: str = "auto",
        batch_size: int = 1,
        n_threads: int = 0,
    ) -> "CtMhsaIrSession":
        """Lower a configured TVB :class:`~tvb.simulator.mosaic.Simulator` via C++ IR."""
        from tvb.simulator.models.ct_mhsa import CorticoThalamicMHSA
        from . import ir_adapters
        from ._cpp import ir

        if getattr(mosaic_sim, "monitors", None):
            if len(mosaic_sim.monitors) > 0:
                raise NotImplementedError(
                    "TVB monitors (EEG/MEG/BalloonWindkessel/Raw) stay on _cpp; "
                    "CtMhsaIrSession executes monitor-free CorticoThalamicMHSA networks."
                )

        nets = getattr(mosaic_sim, "nets", None)
        if nets is None or len(getattr(nets, "subnets", ())) != 1:
            raise NotImplementedError(
                "CtMhsaIrSession requires a single-subnet CorticoThalamicMHSA NetworkSet; "
                "multi-subnet/biophysical networks execute on _cpp."
            )

        sn = nets.subnets[0]
        if not isinstance(sn.model, CorticoThalamicMHSA):
            raise NotImplementedError(
                f"Model {type(sn.model).__name__} runs on _cpp SIMD/scalar kernels; "
                "standalone _cpp_train targets CorticoThalamicMHSA."
            )

        net_spec, _ = ir_adapters.lower_mosaic_network(
            nets, monitors=[], profile=ir.ScientificProfile.MosaicLegacy, nstep=0
        )
        cnet = ir.compile_network(net_spec)
        csn = cnet.subnets[0]

        if csn.integrator != ir.IntegratorKind.Identity:
            raise NotImplementedError(
                "Stiff/continuous integrators execute on _cpp; "
                "standalone _cpp_train targets discrete Identity CorticoThalamicMHSA networks."
            )
        if csn.has_surface_map or csn.has_local_coupling or csn.n_modes != 1:
            raise NotImplementedError(
                "Surface/local-coupling and multi-mode networks stay on _cpp."
            )

        n_nodes = int(csn.n_nodes)
        params_mat = np.asarray(net_spec.subnets[0].params, dtype=np.float32).reshape(n_nodes, csn.n_parm)
        if np.any(params_mat[:, 6] > 0.0) or np.any(params_mat[:, 7] > 0.0):
            raise NotImplementedError(
                "Continuous-time tau > 0 / tau_y > 0 ODE mode stays on _cpp."
            )
        for col, nm in (
            (8, "act_kind"),
            (9, "delta_rule"),
            (10, "norm_kq"),
            (11, "use_block_residual"),
            (12, "use_ln"),
            (13, "input_sat"),
        ):
            if np.any(params_mat[:, col] != params_mat[0, col]):
                raise NotImplementedError(
                    f"Per-region varying {nm} is handled by _cpp."
                )

        if len(cnet.projections) > 1:
            raise NotImplementedError(
                "Multiple projections execute on _cpp; expected <= 1 IntraProjection."
            )
        if len(cnet.projections) == 1:
            cproj = cnet.projections[0]
            pspec = net_spec.projections[0]
            n_cvar = int(csn.n_cvar)
            identity_chans = (
                len(pspec.channels) == n_cvar
                and all(
                    list(ch.src_cvars) == [k]
                    and int(ch.tgt_cvar) == k
                    and abs(float(ch.target_scale) - 1.0) < 1e-6
                    for k, ch in enumerate(pspec.channels)
                )
            )
            ck_none = getattr(ir.CouplingKind, "None")
            if (
                not cproj.is_intra
                or cproj.coupling_kind not in (ck_none, ir.CouplingKind.Linear)
                or not identity_chans
            ):
                raise NotImplementedError(
                    "Non-linear / non-identity-channel projections execute on _cpp."
                )
            proj_scale = float(cproj.scale)
            if cproj.coupling_kind == ir.CouplingKind.Linear:
                c_params = np.asarray(pspec.coupling_params, dtype=np.float64).ravel()
                if c_params.size >= 2 and abs(float(c_params[1])) > 1e-6:
                    raise NotImplementedError(
                        "Affine Linear coupling (b != 0) executes on _cpp."
                    )
                if c_params.size >= 1:
                    proj_scale *= float(c_params[0])
            csr_w = np.asarray(cproj.weights, dtype=np.float32)
            csr_idx = np.asarray(cproj.indices, dtype=np.int32)
            csr_ptr = np.asarray(cproj.indptr, dtype=np.int32)
            csr_del = np.asarray(cproj.idelays, dtype=np.int32)
            horizon = max(int(csn.horizon), int(np.max(csr_del) + 1) if csr_del.size else 1)
        else:
            csr_w = np.empty((0,), dtype=np.float32)
            csr_idx = np.empty((0,), dtype=np.int32)
            csr_ptr = np.zeros((n_nodes + 1,), dtype=np.int32)
            csr_del = np.empty((0,), dtype=np.int32)
            proj_scale = 1.0
            horizon = 1

        derived_arr = np.asarray(csn.derived_data, dtype=np.float32)
        return cls(
            backend=backend,
            n_nodes=n_nodes,
            n_heads=int(round(float(params_mat[0, 0]))),
            d_k=int(round(float(params_mat[0, 1]))),
            d_v=int(round(float(params_mat[0, 2]))),
            d_model=int(round(float(params_mat[0, 3]))),
            batch_size=int(batch_size),
            horizon=horizon,
            act_kind=int(round(float(params_mat[0, 8]))),
            delta_rule=bool(params_mat[0, 9] != 0.0),
            norm_kq=bool(params_mat[0, 10] != 0.0),
            use_block_residual=bool(params_mat[0, 11] != 0.0),
            use_ln=bool(params_mat[0, 12] != 0.0),
            per_region_weights=bool(derived_arr.size > 0 and derived_arr[0] >= 0.5),
            input_sat=float(params_mat[0, 13]),
            proj_scale=proj_scale,
            lam=params_mat[:, 4],
            leak=params_mat[:, 5],
            derived_data=derived_arr,
            csr_weights=csr_w,
            csr_indices=csr_idx,
            csr_indptr=csr_ptr,
            csr_idelays=csr_del,
            n_threads=n_threads,
        )

    def reset(
        self,
        *,
        projection_weights: Optional[np.ndarray] = None,
        y_init: Optional[np.ndarray] = None,
        m_init: Optional[np.ndarray] = None,
    ) -> None:
        """Reset state and optionally update dense ``(N,N)/(B,N,N)`` or CSR projection weights."""
        cw: Optional[np.ndarray] = None
        if projection_weights is not None:
            w = np.asarray(projection_weights, dtype=np.float32)
            N = self.n_nodes
            if w.ndim == 2 and w.shape == (N, N):
                cw = np.ascontiguousarray(w[self._csr_rows, self._csr_indices], dtype=np.float32)
            elif w.ndim == 3 and w.shape == (self.batch_size, N, N):
                cw = np.ascontiguousarray(w[:, self._csr_rows, self._csr_indices], dtype=np.float32)
            elif w.ndim == 1 and w.size == self._csr_indices.size:
                cw = np.ascontiguousarray(w, dtype=np.float32)
            elif w.ndim == 2 and w.shape == (self.batch_size, self._csr_indices.size):
                cw = np.ascontiguousarray(w, dtype=np.float32)
            else:
                raise ValueError(
                    f"Invalid projection_weights shape {w.shape}; expected (N,N), (B,N,N), (nnz,), or (B,nnz)"
                )
        yi = None if y_init is None else np.ascontiguousarray(y_init, dtype=np.float32)
        mi = None if m_init is None else np.ascontiguousarray(m_init, dtype=np.float32)
        self._sess.reset(cw, yi, mi)

    def step(
        self, n_steps: int, drive: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Advance ``n_steps`` micro-steps with drive ``(B, N, D)`` or ``(N, D)`` (returns ``y, s``)."""
        drv: Optional[np.ndarray] = None
        if drive is not None:
            arr = np.asarray(drive, dtype=np.float32)
            if arr.ndim == 4 and arr.shape == (self.batch_size, self.d_model, self.n_nodes, 1):
                arr = np.transpose(arr[:, :, :, 0], (0, 2, 1))
            elif arr.ndim == 3 and arr.shape == (self.d_model, self.n_nodes, 1):
                arr = np.broadcast_to(
                    np.transpose(arr[:, :, 0])[None, :, :],
                    (self.batch_size, self.n_nodes, self.d_model),
                )
            elif arr.ndim == 2 and arr.shape == (self.n_nodes, self.d_model):
                arr = np.broadcast_to(arr[None, :, :], (self.batch_size, self.n_nodes, self.d_model))
            elif arr.shape != (self.batch_size, self.n_nodes, self.d_model):
                raise ValueError(
                    f"Expected drive shape ({self.batch_size}, {self.n_nodes}, {self.d_model}), got {arr.shape}"
                )
            drv = np.ascontiguousarray(arr, dtype=np.float32)
        y_out, s_out = self._sess.step(int(n_steps), drv)
        return np.asarray(y_out, dtype=np.float32), np.asarray(s_out, dtype=np.float32)


def init_visual_search_np(
    hp: Any,
    seed: int = 42,
    connectome_weights: Optional[np.ndarray] = None,
    connectome_lengths: Optional[np.ndarray] = None,
) -> Tuple[Any, Any, np.ndarray]:
    """Initialize :class:`VisualSearchParams` and causal lags in pure NumPy (zero JAX import)."""
    from tvb.simulator.active.vsearch.agent import (
        CTMHSAParams,
        NetworkState,
        VisualSearchParams,
        load_right_connectome,
        make_causal_lags_np,
    )
    from tvb.simulator.models.ct_mhsa import make_apical_matrix

    if getattr(hp, "bilateral_mode", False) and int(hp.mhsa.n_regions) < 76:
        raise ValueError(f"bilateral_mode requires n_regions >= 76, got {hp.mhsa.n_regions}")

    if connectome_weights is None or connectome_lengths is None:
        c_anat_np, lengths_np, _ = load_right_connectome(int(hp.mhsa.n_regions))
        c_anat = np.asarray(c_anat_np, dtype=np.float32)
        lengths = np.asarray(lengths_np, dtype=np.float32)
    else:
        c_anat = np.asarray(connectome_weights, dtype=np.float32)
        lengths = np.asarray(connectome_lengths, dtype=np.float32)

    rs = np.random.RandomState(int(seed))

    def _init_linear(shape: Tuple[int, ...]) -> np.ndarray:
        lim = float(np.sqrt(6.0 / (shape[-2] + shape[-1])))
        return rs.uniform(-lim, lim, size=shape).astype(np.float32)

    def _dense(n_in: int, n_out: int, scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        lim = float(np.sqrt(6.0 / (n_in + n_out)) * scale)
        w = rs.uniform(-lim, lim, size=(n_in, n_out)).astype(np.float32)
        b = np.zeros((n_out,), dtype=np.float32)
        return w, b

    def _conv(kh: int, kw: int, cin: int, cout: int) -> Tuple[np.ndarray, np.ndarray]:
        lim = float(np.sqrt(6.0 / (cin * kh * kw + cout)))
        w = rs.uniform(-lim, lim, size=(kh, kw, cin, cout)).astype(np.float32)
        b = np.zeros((cout,), dtype=np.float32)
        return w, b

    N = int(hp.mhsa.n_regions)
    H = int(hp.mhsa.n_heads)
    dk = int(hp.mhsa.d_k)
    dv = int(hp.mhsa.d_v)
    D = int(hp.mhsa.d_model)
    prefix = (N, H) if hp.mhsa.per_region_weights else (H,)
    W_Q = _init_linear(prefix + (D, dk))
    W_K = _init_linear(prefix + (D, dk))
    W_V = _init_linear(prefix + (D, dv))
    W_Y = _init_linear(prefix + (dv, D))
    A_arr = np.asarray(make_apical_matrix(hp.mhsa.sigma_a, dk, H), dtype=np.float32)

    core_params = CTMHSAParams(
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_Y=W_Y,
        C=c_anat,
        A=A_arr,
        ln_gamma=np.ones((D,), dtype=np.float32),
        ln_beta=np.zeros((D,), dtype=np.float32),
    )

    lags_np, max_lag = make_causal_lags_np(lengths, dt=float(hp.mhsa.dt), v_c=float(hp.mhsa.v_c))
    core_state = NetworkState(
        M=np.zeros((1, N, H, dv, dk), dtype=np.float32),
        history=np.zeros((max_lag, 1, N, D), dtype=np.float32),
        step=0,
        y_prev=np.zeros((1, N, D), dtype=np.float32),
    )

    m_anat = (c_anat > 0).astype(np.float32)
    m_new = (1.0 - np.eye(N, dtype=np.float32)) * (1.0 - m_anat)
    conn_mu = (m_new * float(hp.prior_new_mean)).astype(np.float32)
    conn_logvar = np.full((N, N), np.float32(np.log(0.05 ** 2)), dtype=np.float32)

    c1, c2 = int(hp.fovea_channels[0]), int(hp.fovea_channels[1])
    fc1_w, fc1_b = _conv(3, 3, 3, c1)
    fc2_w, fc2_b = _conv(3, 3, c1, c2)
    fo_w, fo_b = _dense(c2 * 4, D)
    periph_ch = 17 if getattr(hp, "use_periph_radial", False) else 15
    pc_w, pc_b = _conv(1, 1, periph_ch, int(hp.periph_channels))
    po_w, po_b = _dense(2 * int(hp.periph_channels), D)
    pe_w, pe_b = _dense(2, D)
    task_embed = (rs.randn(int(hp.n_tasks), D).astype(np.float32) * np.float32(0.15))

    hm = 2 if getattr(hp, "bilateral_mode", False) else 1
    ha_w, ha_b = _dense(2 * hm * D, int(hp.n_classes), scale=0.1)
    hs_w, hs_b = _dense(hm * D, 2, scale=0.05)
    hv_w, hv_b = _dense(hm * D, 1, scale=0.1)
    cf_w, cf_b = _dense(D, c2, scale=0.2)
    cp_w, cp_b = _dense(D, int(hp.periph_channels), scale=0.2)
    hpri_w, hpri_b = _dense(2 * hm * D, int(hp.periph_grid) ** 2, scale=0.1)

    params = VisualSearchParams(
        core=core_params,
        conn_mu=conn_mu,
        conn_logvar=conn_logvar,
        fovea_conv1_w=fc1_w,
        fovea_conv1_b=fc1_b,
        fovea_conv2_w=fc2_w,
        fovea_conv2_b=fc2_b,
        fovea_out_w=fo_w,
        fovea_out_b=fo_b,
        fovea_ln_gamma=np.ones((D,), dtype=np.float32),
        fovea_ln_beta=np.zeros((D,), dtype=np.float32),
        periph_conv_w=pc_w,
        periph_conv_b=pc_b,
        periph_out_w=po_w,
        periph_out_b=po_b,
        periph_ln_gamma=np.ones((D,), dtype=np.float32),
        periph_ln_beta=np.zeros((D,), dtype=np.float32),
        pos_embed_w=pe_w,
        pos_embed_b=pe_b,
        task_embed=task_embed,
        head_answer_w=ha_w,
        head_answer_b=ha_b,
        head_saccade_w=hs_w,
        head_saccade_b=hs_b,
        saccade_log_std=np.full((2,), np.float32(np.log(0.40)), dtype=np.float32),
        head_value_w=hv_w,
        head_value_b=hv_b,
        cue_fovea_w=cf_w,
        cue_fovea_b=cf_b,
        cue_periph_w=cp_w,
        cue_periph_b=cp_b,
        head_priority_w=hpri_w,
        head_priority_b=hpri_b,
    )
    return params, core_state, lags_np


def _make_vsearch_cfg(
    hp: Any,
    *,
    kl_beta: float = 1e-4,
    info_reward: float = 2.0,
    foveate_reward: float = 0.0,
    term_reward: float = 1.5,
    step_cost: float = 0.02,
    pol_coef: float = 1.0,
    val_coef: float = 0.25,
    ent_coef: float = 0.005,
    gamma: float = 0.99,
    gae_lam: float = 0.95,
    grad_clip: float = 1.0,
) -> Any:
    from tvb.simulator.models.ct_mhsa import ACT_KIND_MAP

    mod = require_cpp_train()
    cfg = mod.VisualSearchConfig()
    cfg.n_regions = int(hp.mhsa.n_regions)
    cfg.n_heads = int(hp.mhsa.n_heads)
    cfg.d_k = int(hp.mhsa.d_k)
    cfg.d_v = int(hp.mhsa.d_v)
    cfg.d_model = int(hp.mhsa.d_model)
    cfg.act_kind = int(ACT_KIND_MAP[str(hp.mhsa.act)])
    cfg.delta_rule = bool(hp.mhsa.delta_rule)
    cfg.norm_kq = bool(hp.mhsa.norm_kq)
    cfg.use_block_residual = bool(hp.mhsa.use_block_residual)
    cfg.use_ln = bool(hp.mhsa.use_ln)
    cfg.per_region_weights = bool(hp.mhsa.per_region_weights)
    cfg.steps_per_token = int(hp.mhsa.steps_per_token)
    cfg.patch_size = int(hp.patch_size)
    cfg.periph_grid = int(hp.periph_grid)
    cfg.n_tasks = int(hp.n_tasks)
    cfg.n_classes = int(hp.n_classes)
    cfg.fovea_c1 = int(hp.fovea_channels[0])
    cfg.fovea_c2 = int(hp.fovea_channels[1])
    cfg.periph_channels = int(hp.periph_channels)
    cfg.coupling_g = float(hp.coupling_g)
    cfg.saccade_max_step = float(hp.saccade_max_step)
    cfg.prior_anat_std = float(hp.prior_anat_std)
    cfg.allow_new_pos_edges = bool(hp.allow_new_pos_edges)
    cfg.prior_new_mean = float(hp.prior_new_mean)
    cfg.prior_new_std = float(hp.prior_new_std)
    cfg.freeze_kv = bool(hp.freeze_kv)
    cfg.use_topdown_gain = bool(hp.use_topdown_gain)
    cfg.action_mode = str(hp.action_mode)
    cfg.use_periph_radial = bool(getattr(hp, "use_periph_radial", False))
    cfg.freeze_conn = bool(getattr(hp, "freeze_conn", False))
    cfg.transient_precue = bool(getattr(hp, "cue_mode", "persistent") == "transient_precue")
    cfg.bilateral_mode = bool(getattr(hp, "bilateral_mode", False))
    cfg.kl_beta = float(kl_beta)
    cfg.info_reward = float(info_reward)
    cfg.foveate_reward = float(foveate_reward)
    cfg.term_reward = float(term_reward)
    cfg.step_cost = float(step_cost)
    cfg.pol_coef = float(pol_coef)
    cfg.val_coef = float(val_coef)
    cfg.ent_coef = float(ent_coef)
    cfg.gamma = float(gamma)
    cfg.gae_lam = float(gae_lam)
    cfg.grad_clip = float(grad_clip)
    return cfg


def _params_to_flat_dict(params: Any) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k in ("W_Q", "W_K", "W_V", "W_Y", "ln_gamma", "ln_beta"):
        v = getattr(params.core, k)
        if v is not None:
            out[f"core.{k}"] = np.ascontiguousarray(v, dtype=np.float32).ravel()
    for f in params._fields:
        if f == "core":
            continue
        v = getattr(params, f)
        if v is not None:
            out[f] = np.ascontiguousarray(v, dtype=np.float32).ravel()
    return out


def _flat_dict_to_params(
    raw: Dict[str, np.ndarray], template: Any, *, zero_missing: bool = False
) -> Any:
    core_repl = {}
    for k in template.core._fields:
        fk = f"core.{k}"
        t_arr = getattr(template.core, k)
        if t_arr is not None:
            shape = np.asarray(t_arr).shape
            if fk in raw:
                core_repl[k] = np.asarray(raw[fk], dtype=np.float32).reshape(shape)
            elif zero_missing:
                core_repl[k] = np.zeros(shape, dtype=np.float32)
    core_new = template.core._replace(**core_repl)
    repl = {"core": core_new}
    for f in template._fields:
        if f == "core":
            continue
        t_arr = getattr(template, f)
        if t_arr is not None and f in raw:
            shape = np.asarray(t_arr).shape
            repl[f] = np.asarray(raw[f], dtype=np.float32).reshape(shape)
        elif f in raw:
            repl[f] = np.asarray(raw[f], dtype=np.float32)
        elif t_arr is not None and zero_missing:
            repl[f] = np.zeros(np.asarray(t_arr).shape, dtype=np.float32)
    return template._replace(**repl)


class CppVisualSearchTrainer:
    """High-level wrapper around standalone C++ ``VisualSearchTrainer`` (cpu-openmp / vulkan / metal)."""

    def __init__(
        self,
        params: Any,
        hp: Any,
        lags: np.ndarray,
        *,
        backend: str = "auto",
        n_threads: int = 0,
        **train_kwargs: Any,
    ) -> None:
        from tvb.simulator.active.vsearch.agent import make_cortical_timescale_vectors_np

        mod = require_cpp_train()
        self.hp = hp
        self.lags = np.ascontiguousarray(lags, dtype=np.int32)
        self._template_params = params

        u_vec, leak_vec = make_cortical_timescale_vectors_np(hp)
        N = int(hp.mhsa.n_regions)
        lam_n = (
            np.full((N,), float(hp.mhsa.lam), dtype=np.float32)
            if u_vec is None
            else np.ascontiguousarray(u_vec, dtype=np.float32)
        )
        leak_n = (
            np.full((N,), float(hp.mhsa.leak), dtype=np.float32)
            if leak_vec is None
            else np.ascontiguousarray(leak_vec, dtype=np.float32)
        )
        c_anat = np.ascontiguousarray(params.core.C, dtype=np.float32)
        A_hdk = np.ascontiguousarray(params.core.A, dtype=np.float32)

        cfg = _make_vsearch_cfg(hp, **train_kwargs)
        self._trainer = mod.VisualSearchTrainer(
            cfg=cfg,
            backend=str(backend),
            c_anat=c_anat,
            lags=self.lags,
            A_hdk=A_hdk,
            lam_n=lam_n,
            leak_n=leak_n,
            n_threads=int(n_threads),
        )
        self.set_params(params)

    @property
    def backend_family(self) -> str:
        return str(self._trainer.backend_family)

    @property
    def device_name(self) -> str:
        return str(self._trainer.device_name)

    @property
    def device_desc(self) -> str:
        return str(self._trainer.device_desc)

    @property
    def is_software_device(self) -> bool:
        return bool(self._trainer.is_software_device)

    def zero_moments(self) -> None:
        self._trainer.zero_moments()

    def set_params(self, params: Any) -> None:
        self._trainer.set_params(_params_to_flat_dict(params))

    def get_params(self) -> Any:
        return _flat_dict_to_params(dict(self._trainer.get_params()), self._template_params)

    def forward_passive(
        self,
        images: np.ndarray,
        task_ids: np.ndarray,
        scanpaths: np.ndarray,
        eps_conn: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        imgs = np.ascontiguousarray(images, dtype=np.float32)
        tids = np.ascontiguousarray(task_ids, dtype=np.int32)
        scans = np.ascontiguousarray(scanpaths, dtype=np.float32)
        ec = None if eps_conn is None else np.ascontiguousarray(eps_conn, dtype=np.float32)
        logits_bt, kl = self._trainer.forward_passive(imgs, tids, scans, ec)
        return np.asarray(logits_bt, dtype=np.float32), float(kl)

    def passive_loss_and_grads(
        self,
        images: np.ndarray,
        task_ids: np.ndarray,
        labels: np.ndarray,
        scanpaths: np.ndarray,
        eps_conn: Optional[np.ndarray] = None,
        kl_scale: float = 1.0,
    ) -> Tuple[float, Dict[str, Any], Any]:
        imgs = np.ascontiguousarray(images, dtype=np.float32)
        tids = np.ascontiguousarray(task_ids, dtype=np.int32)
        lbls = np.ascontiguousarray(labels, dtype=np.int32)
        scans = np.ascontiguousarray(scanpaths, dtype=np.float32)
        ec = None if eps_conn is None else np.ascontiguousarray(eps_conn, dtype=np.float32)
        raw = self._trainer.passive_loss_and_grads(imgs, tids, lbls, scans, ec, float(kl_scale))
        grads_tree = _flat_dict_to_params(
            dict(raw["grads"]), self._template_params, zero_missing=True
        )
        aux = {
            "cls_loss": float(raw["cls_loss"]),
            "acc_0": float(raw["acc_0"]),
            "acc_T": float(raw["acc_T"]),
            "seen_rate": float(raw["seen_rate"]),
        }
        return float(raw["loss"]), aux, grads_tree

    def active_loss_and_grads(
        self,
        images: np.ndarray,
        task_ids: np.ndarray,
        labels: np.ndarray,
        n_saccades: int,
        eps_actions: np.ndarray,
        eps_conn: Optional[np.ndarray] = None,
        kl_scale: float = 1.0,
        min_log_std: float = -2.2,
        deterministic: bool = False,
    ) -> Tuple[float, Dict[str, Any], Any]:
        imgs = np.ascontiguousarray(images, dtype=np.float32)
        tids = np.ascontiguousarray(task_ids, dtype=np.int32)
        lbls = np.ascontiguousarray(labels, dtype=np.int32)
        ea = np.ascontiguousarray(eps_actions, dtype=np.float32)
        ec = None if eps_conn is None else np.ascontiguousarray(eps_conn, dtype=np.float32)
        raw = self._trainer.active_loss_and_grads(
            imgs, tids, lbls, int(n_saccades), ec, ea, float(kl_scale), float(min_log_std), bool(deterministic)
        )
        grads_tree = _flat_dict_to_params(
            dict(raw["grads"]), self._template_params, zero_missing=True
        )
        aux = {
            "cls_loss": float(raw["cls_loss"]),
            "policy_loss": float(raw["policy_loss"]),
            "value_loss": float(raw["value_loss"]),
            "kl_conn": float(raw["kl_conn"]),
            "acc_0": float(raw["acc_0"]),
            "acc_T": float(raw["acc_T"]),
            "seen_rate": float(raw["seen_rate"]),
            "mean_reward": float(raw["mean_reward"]),
        }
        return float(raw["loss"]), aux, grads_tree


def train_visual_search_cpp(
    *,
    train_steps: int = 3000,
    passive_warmup_steps: int = 1500,
    batch_size: int = 64,
    n_saccades: int = 6,
    n_objects: int = 4,
    curriculum: str = "2,4,4",
    search_mode: str = "feature",
    lr: float = 6e-4,
    kl_beta: float = 1e-4,
    info_reward: float = 2.0,
    foveate_reward: float = 0.0,
    term_reward: float = 1.5,
    step_cost: float = 0.02,
    ent_coef: float = 0.005,
    coupling_g: float = 0.7,
    allow_new_pos_edges: bool = True,
    steps_per_token: int = 10,
    action_mode: str = "delta",
    use_topdown_gain: bool = False,
    freeze_kv: bool = True,
    use_periph_radial: bool = False,
    timescale_mode: str = "uniform",
    cue_mode: str = "persistent",
    seed: int = 42,
    checkpoint: Optional[str] = None,
    log_every: int = 100,
    out_dir: Optional[str] = None,
    save_artifacts: bool = True,
    verbose: bool = False,
    cpp_backend_name: str = "auto",
    n_threads: int = 0,
) -> Tuple[Any, Any, np.ndarray, Dict[str, List[Dict[str, float]]]]:
    """Run two-stage CT-MHSA Active Visual Search training in standalone C++ (zero JAX)."""
    import json
    import os
    from tvb.simulator.active.vsearch.agent import (
        default_visual_search_hp,
        load_checkpoint,
        load_right_connectome,
        save_checkpoint,
        summarize_connectome_posterior,
    )

    _, _, region_names = load_right_connectome(38)
    if checkpoint is not None:
        params, hp, lags, _ = load_checkpoint(checkpoint, as_jax=False)
        if lags is None:
            raise ValueError(f"Checkpoint {checkpoint!r} has lags=None")
    else:
        hp = default_visual_search_hp(
            coupling_g=coupling_g,
            allow_new_pos_edges=bool(allow_new_pos_edges),
            steps_per_token=steps_per_token,
            action_mode=action_mode,
            use_topdown_gain=bool(use_topdown_gain),
            freeze_kv=bool(freeze_kv),
            use_periph_radial=bool(use_periph_radial),
            timescale_mode=timescale_mode,
            cue_mode=cue_mode,
        )
        params, _, lags = init_visual_search_np(hp, seed=int(seed))

    stages = [int(x.strip()) for x in curriculum.split(",") if x.strip()] if curriculum else [int(n_objects)]
    trainer = CppVisualSearchTrainer(
        params,
        hp,
        lags,
        backend=cpp_backend_name,
        n_threads=int(n_threads),
        kl_beta=kl_beta,
        info_reward=info_reward,
        foveate_reward=foveate_reward,
        term_reward=term_reward,
        step_cost=step_cost,
        ent_coef=ent_coef,
    )
    if verbose:
        print(
            f"_cpp_train backend: {trainer.backend_family} ({trainer.device_desc})",
            flush=True,
        )

    passive_history: List[Dict[str, float]] = []
    if passive_warmup_steps > 0 and checkpoint is None:
        if verbose:
            print(
                f"Stage 1 — Zero-Oracle Passive Babbling {trainer.backend_family} "
                f"({search_mode}, N={max(stages)}): steps={passive_warmup_steps}, T=8 uniform scanpaths",
                flush=True,
            )
        p_rows = trainer._trainer.run_passive_stage(
            int(passive_warmup_steps),
            int(batch_size),
            int(max(stages)),
            str(search_mode),
            8e-4,
            8e-5,
            min(150, max(1, int(passive_warmup_steps) // 10)),
            max(int(passive_warmup_steps), 2),
            int(log_every),
            int(seed) + 101,
        )
        for row in p_rows:
            rec = {
                "step": float(row[0]),
                "cls_loss": float(row[1]),
                "acc_0": float(row[2]),
                "acc_T": float(row[3]),
                "seen_rate": float(row[4]),
            }
            passive_history.append(rec)
            if verbose:
                print(
                    f"  Warmup {int(rec['step']):04d} [N={max(stages)}]: "
                    f"Cls={rec['cls_loss']:.4f} Acc0={rec['acc_0']:.3f} "
                    f"AccT={rec['acc_T']:.3f} Seen={rec['seen_rate']:.3f}",
                    flush=True,
                )

    active_history: List[Dict[str, float]] = []
    if train_steps > 0:
        steps_per_stage = max(1, int(train_steps) // len(stages))
        if verbose:
            print(
                f"Stage 2 — Active RL {trainer.backend_family} ({search_mode}): steps={train_steps}, "
                f"batch={batch_size}, saccades={n_saccades}, curriculum={stages} ({steps_per_stage}/stage)",
                flush=True,
            )
        a_rows = trainer._trainer.run_active_stage(
            int(train_steps),
            int(batch_size),
            int(n_saccades),
            stages,
            str(search_mode),
            float(lr),
            float(lr) * 0.1,
            min(200, max(1, int(train_steps) // 10)),
            max(int(train_steps), 2),
            int(log_every),
            int(seed) + 202,
        )
        for row in a_rows:
            rec = {
                "step": float(row[0]),
                "n_objects": float(row[1]),
                "loss": float(row[2]),
                "cls_loss": float(row[3]),
                "policy_loss": float(row[4]),
                "value_loss": float(row[5]),
                "acc_0": float(row[6]),
                "acc_T": float(row[7]),
                "seen_rate": float(row[8]),
                "mean_reward": float(row[9]),
                "kl_conn": float(row[10]),
            }
            active_history.append(rec)
            if verbose:
                print(
                    f"  Step {int(rec['step']):04d} [N={int(rec['n_objects'])}]: "
                    f"Loss={rec['loss']:.4f} Cls={rec['cls_loss']:.4f} "
                    f"Pol={rec['policy_loss']:.4f} Val={rec['value_loss']:.4f} "
                    f"KL={rec['kl_conn']:.1f} | Acc0={rec['acc_0']:.3f} "
                    f"AccT={rec['acc_T']:.3f} Seen={rec['seen_rate']:.3f} "
                    f"Rew={rec['mean_reward']:.3f}",
                    flush=True,
                )

    params_out = trainer.get_params()
    history = {"passive": passive_history, "active": active_history}
    if out_dir is not None and save_artifacts:
        os.makedirs(out_dir, exist_ok=True)
        train_args = {
            "engine": trainer.backend_family,
            "cpp_backend": trainer.backend_family,
            "train_steps": int(train_steps),
            "passive_warmup_steps": int(passive_warmup_steps),
            "batch_size": int(batch_size),
            "n_saccades": int(n_saccades),
            "n_objects": int(n_objects),
            "curriculum": curriculum,
            "search_mode": search_mode,
            "lr": float(lr),
            "kl_beta": float(kl_beta),
            "info_reward": float(info_reward),
            "foveate_reward": float(foveate_reward),
            "term_reward": float(term_reward),
            "step_cost": float(step_cost),
            "ent_coef": float(ent_coef),
            "coupling_g": float(coupling_g),
            "allow_new_pos_edges": bool(allow_new_pos_edges),
            "steps_per_token": int(steps_per_token),
            "action_mode": action_mode,
            "use_topdown_gain": bool(use_topdown_gain),
            "freeze_kv": bool(freeze_kv),
            "use_periph_radial": bool(use_periph_radial),
            "timescale_mode": timescale_mode,
            "cue_mode": cue_mode,
            "seed": int(seed),
        }
        ckpt_path = os.path.join(out_dir, "checkpoint.pkl")
        save_checkpoint(
            ckpt_path,
            params_out,
            hp,
            lags,
            extra={"args": train_args, "history": history},
        )
        with open(os.path.join(out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        post_summary = summarize_connectome_posterior(params_out, hp, region_names, top_k=10)
        with open(os.path.join(out_dir, "connectome_posterior.json"), "w") as f:
            json.dump(post_summary, f, indent=2)
        if verbose:
            print(
                f"Saved checkpoint to {ckpt_path} | "
                f"mean_anat_snr={post_summary['mean_anat_snr']:.3f}, "
                f"max_anat_snr={post_summary['max_anat_snr']:.3f}, "
                f"max_new_snr={post_summary['max_new_snr']:.3f}",
                flush=True,
            )
    return params_out, hp, np.asarray(lags), history
