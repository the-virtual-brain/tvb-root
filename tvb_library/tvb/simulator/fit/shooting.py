# -*- coding: utf-8 -*-
"""Parallel multiple-shooting trajectory fitting via ``_cpp.ir.run_adjoint_batch``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from tvb.basic.repr_html import ReprHTMLMixin, VisualBlock, format_value
from ._ext import HAS_CPP, _cpp

from .params import FitParameter, ParamLayout
from .priors import BasePrior
from .problem import FitProblem
from .result import FitEvalResult
from .targets import TrajectoryTarget

_ir = _cpp.ir

if TYPE_CHECKING:
    from tvb.simulator.backend.cpp._cpp.ir import AdjointConfig
else:
    AdjointConfig = Any

if HAS_CPP:
    _HEMODYNAMIC_MONITOR_KINDS = frozenset({
        _ir.MonitorKind.Bold,
        _ir.MonitorKind.BoldRegionROI,
        _ir.MonitorKind.BalloonWindkessel,
    })
else:
    _HEMODYNAMIC_MONITOR_KINDS = frozenset()


class ShootingProblem(ReprHTMLMixin):
    """Multiple-shooting solver splitting long series into ``n_windows`` chunks.

    Each window ``w = 0..W-1`` owns its unconstrained initial state block
    ``x_w_0`` inside ``z`` (following shared dynamics parameters ``theta``).
    Window trajectories & adjoints execute concurrently across C++ worker threads
    via :func:`_cpp.ir.run_adjoint_batch` with exact continuity defect
    ``continuity_weight * sum_{w < W-1} ||x_w(T_w) - x_{w+1, 0}||_2^2``.
    """

    def __init__(
        self,
        model_or_sim: Any,
        target_data: np.ndarray,
        params: Sequence[FitParameter],
        *,
        n_windows: int = 4,
        continuity_weight: float = 10.0,
        loss: str = "mse",
        monitor_idx: int = 0,
        priors: Sequence[BasePrior] = (),
        monitors: Optional[Sequence[Any]] = None,
        subnet_monitors: Optional[Mapping[str, Sequence[Any]]] = None,
        steps_per_window: Optional[int] = None,
        initial_states: Optional[Sequence[np.ndarray]] = None,
        initial_states_per_window: Optional[Sequence[Sequence[np.ndarray]]] = None,
        continuity_x0_guess: Optional[Sequence[Sequence[np.ndarray]]] = None,
        pool_memory_budget_bytes: int = 1024 * 1024 * 1024,
        max_workers: int = 0,
        profile: Optional[Any] = None,
        anchor_x0_weight: float = 0.0,
        freeze_x0: bool = False,
        seed: Optional[int] = None,
    ):
        W = int(n_windows)
        if W < 2:
            raise ValueError("ShootingProblem requires n_windows >= 2")
        if float(anchor_x0_weight) < 0.0 or not np.isfinite(float(anchor_x0_weight)):
            raise ValueError("anchor_x0_weight must be finite and >= 0")
        for fp in params:
            p_str = str(fp.path)
            if p_str == "x0" or p_str.startswith("x0."):
                raise ValueError(
                    f"ShootingProblem manages per-window initial states directly; omit FitParameter({p_str!r})"
                )

        self.n_windows = W
        self.continuity_weight = float(continuity_weight)
        self.anchor_x0_weight = float(anchor_x0_weight)
        self.freeze_x0 = bool(freeze_x0)
        self._freeze_x0_active = bool(freeze_x0)
        self.monitor_idx = int(monitor_idx)
        self.loss_kind = str(loss)
        self.target_data = np.ascontiguousarray(target_data, dtype=np.float64)
        if not np.all(np.isfinite(self.target_data)):
            raise ValueError("ShootingProblem target_data must contain only finite values")
        total_emit = int(self.target_data.shape[0])
        if total_emit < W or total_emit % W != 0:
            raise ValueError(
                f"target_data length ({total_emit}) must be cleanly divisible by n_windows ({W})"
            )
        self.emit_per_window = total_emit // W

        # Build base problem over 1 window to inspect lowered spec & monitor period
        probe = FitProblem(
            model_or_sim,
            targets=[
                TrajectoryTarget(
                    monitor_idx=monitor_idx,
                    target_data=self.target_data[: self.emit_per_window],
                    loss=loss,
                )
            ],
            params=params,
            priors=priors,
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            n_steps=steps_per_window
            if steps_per_window is not None
            else total_emit // W,
            initial_states=initial_states,
            profile=profile,
            pool_memory_budget_bytes=pool_memory_budget_bytes,
            seed=seed,
        )
        # Reject stateful hemodynamic monitors & time-dependent stimuli across windows
        for mi_chk, ms_chk in enumerate(probe.mon_specs):
            if ms_chk.kind in _HEMODYNAMIC_MONITOR_KINDS:
                raise ValueError(
                    f"ShootingProblem cannot split stateful hemodynamic monitor {mi_chk} ({ms_chk.kind}) "
                    "across independent shooting windows without full hemodynamic state shooting."
                )
        for sn_chk in probe.net_spec.subnets:
            if len(sn_chk.stimuli) > 0:
                raise ValueError(
                    f"ShootingProblem does not support time-dependent stimuli on subnet {sn_chk.name!r} "
                    "because window runs reset stimulus time to t=0."
                )
            if (
                W > 1
                and sn_chk.noise.kind != _ir.NoiseKind.Disabled
                and float(getattr(sn_chk.noise, "ntau", 0.0) or 0.0) > 0.0
            ):
                raise ValueError(
                    f"ShootingProblem does not support colored OU noise (ntau > 0) on subnet {sn_chk.name!r} "
                    "across multiple windows because OU state is not continuous across windows."
                )
        for mi_chk, ms_chk in enumerate(probe.mon_specs):
            if (
                W > 1
                and ms_chk.obsnoise.kind != _ir.NoiseKind.Disabled
                and float(getattr(ms_chk.obsnoise, "ntau", 0.0) or 0.0) > 0.0
            ):
                raise ValueError(
                    f"ShootingProblem does not support colored OU obsnoise (ntau > 0) on monitor {mi_chk} "
                    "across multiple windows."
                )

        # Ensure steps_per_window yields exactly emit_per_window monitor emissions!
        self.base_problem = probe
        self.layout: ParamLayout = probe.layout
        self.compiled_net = probe.compiled_net
        self.monitor_plan = probe.monitor_plan
        self.priors = list(priors)
        self.pool_memory_budget_bytes = int(pool_memory_budget_bytes)
        self.max_workers = int(max_workers)

        if steps_per_window is None:
            cm_mon = probe.monitor_plan.monitors[self.monitor_idx]
            istep_master = max(1, int(getattr(cm_mon, "cadence_K", 1) or 1)) * max(
                1, int(getattr(cm_mon, "istep", 1) or 1)
            )
            self.steps_per_window = int(self.emit_per_window) * int(istep_master)
            probe.n_steps = self.steps_per_window
        else:
            self.steps_per_window = int(probe.n_steps)

        # Verify emission count on 1 window matches emit_per_window
        test_out = probe.predict(probe.initial_z())[self.monitor_idx][1]
        if int(test_out.shape[0]) != self.emit_per_window:
            raise ValueError(
                f"Monitor {self.monitor_idx} produces {int(test_out.shape[0])} emissions "
                f"at n_steps={self.steps_per_window}, expected {self.emit_per_window}; pass explicit steps_per_window."
            )

        self.param_dim = self.layout.dim
        self.state_shapes = [
            np.asarray(x).shape for x in (self.layout.base_x0 or [])
        ]
        self.state_flat_dim = sum(int(np.prod(sh)) for sh in self.state_shapes)
        self.dim = self.param_dim + W * self.state_flat_dim

        guess_x = (
            initial_states_per_window
            if initial_states_per_window is not None
            else continuity_x0_guess
        )
        self._init_win_x0: List[List[np.ndarray]] = []
        base_x0 = self.layout.base_x0 or [
            np.zeros(sh, dtype=np.float32) for sh in self.state_shapes
        ]
        self._x0_anchor = [np.asarray(x, dtype=np.float64).copy() for x in base_x0]
        if guess_x is not None:
            if len(guess_x) != W:
                raise ValueError(
                    f"Expected {W} per-window initial state entries, got {len(guess_x)}"
                )
            for w in range(W):
                win_list = guess_x[w]
                if len(win_list) != len(self.state_shapes):
                    raise ValueError(
                        f"Window {w} expected {len(self.state_shapes)} subnet states, got {len(win_list)}"
                    )
                validated_win: List[np.ndarray] = []
                for s_i, (arr_raw, exp_sh) in enumerate(zip(win_list, self.state_shapes)):
                    arr_f32 = np.ascontiguousarray(arr_raw, dtype=np.float32)
                    if arr_f32.shape != exp_sh:
                        raise ValueError(
                            f"Window {w} subnet {s_i} state shape {arr_f32.shape} != expected {exp_sh}"
                        )
                    if not np.all(np.isfinite(arr_f32)):
                        raise ValueError(
                            f"Window {w} subnet {s_i} initial state contains non-finite values"
                        )
                    validated_win.append(arr_f32)
                self._init_win_x0.append(validated_win)
        else:
            for _ in range(W):
                self._init_win_x0.append([x.copy() for x in base_x0])

        # Precompute per-window TrajectoryTarget specs (independent immutable objects)
        self._win_targets = [
            TrajectoryTarget(
                monitor_idx=self.monitor_idx,
                target_data=self.target_data[w * self.emit_per_window : (w + 1) * self.emit_per_window],
                loss=self.loss_kind,
                weight=1.0 / float(W),
            )
            for w in range(W)
        ]

        # Precompute per-window seeded networks if any stochastic noise is active
        has_noise = any(
            sn.noise.kind != _ir.NoiseKind.Disabled for sn in probe.net_spec.subnets
        ) or any(
            ms.obsnoise.kind != _ir.NoiseKind.Disabled for ms in probe.mon_specs
        )
        self._has_noise = has_noise
        if has_noise:
            base_sd = int(seed) if seed is not None else (
                int(probe.seeds[0]) if (probe.seeds is not None and len(probe.seeds) > 0) else 0
            )
            self._window_net_plans = [
                probe._seed_compiled_net(base_sd + w * 10007) for w in range(W)
            ]
        else:
            self._window_net_plans = [
                (self.compiled_net, self.monitor_plan) for _ in range(W)
            ]

        self._frozen_indices: set[int] = set()
        if self._freeze_x0_active:
            self._frozen_indices.update(range(self.param_dim, self.param_dim + self.state_flat_dim))
        self._cpp_shooting_posterior_cache: Dict[Any, Any] = {}

    def initial_z(self) -> np.ndarray:
        z = np.zeros(self.dim, dtype=np.float64)
        z[: self.param_dim] = self.layout.initial_z()
        off = self.param_dim
        for w in range(self.n_windows):
            for x in self._init_win_x0[w]:
                xf = np.asarray(x, dtype=np.float64).ravel()
                z[off : off + xf.size] = xf
                off += xf.size
        return z

    def _split_z(self, z: np.ndarray) -> Tuple[np.ndarray, List[List[np.ndarray]]]:
        z_arr = np.ascontiguousarray(z, dtype=np.float64).ravel()
        if z_arr.size != self.dim:
            raise ValueError(f"Expected z of length {self.dim}, got {z_arr.size}")
        z_param = z_arr[: self.param_dim]
        win_x0: List[List[np.ndarray]] = []
        off = self.param_dim
        for _ in range(self.n_windows):
            s_list = []
            for sh in self.state_shapes:
                sz = int(np.prod(sh))
                s_list.append(
                    np.ascontiguousarray(
                        z_arr[off : off + sz].reshape(sh), dtype=np.float32
                    )
                )
                off += sz
            win_x0.append(s_list)
        return z_param, win_x0

    def freeze(self, paths: Sequence[str]) -> List[int]:
        other_paths = []
        for p in paths:
            if p == "x0":
                self._freeze_x0_active = True
                self._frozen_indices.update(
                    range(self.param_dim, self.param_dim + self.state_flat_dim)
                )
            else:
                other_paths.append(p)
        if other_paths:
            for idx in self.base_problem.freeze(other_paths):
                self._frozen_indices.add(idx)
        self._cpp_shooting_posterior_cache.clear()
        return sorted(self._frozen_indices)

    def unfreeze(self, paths: Optional[Sequence[str]] = None) -> List[int]:
        if paths is None:
            self._freeze_x0_active = False
            self._frozen_indices.clear()
            self.base_problem.unfreeze(None)
        else:
            other_paths = []
            for p in paths:
                if p == "x0":
                    self._freeze_x0_active = False
                    for idx in range(self.param_dim, self.param_dim + self.state_flat_dim):
                        self._frozen_indices.discard(idx)
                else:
                    other_paths.append(p)
            if other_paths:
                self.base_problem.unfreeze(other_paths)
                x0_kept = (
                    set(range(self.param_dim, self.param_dim + self.state_flat_dim))
                    if self._freeze_x0_active
                    else set()
                )
                self._frozen_indices = set(self.base_problem.frozen_indices) | x0_kept
        self._cpp_shooting_posterior_cache.clear()
        return sorted(self._frozen_indices)

    @property
    def frozen_indices(self) -> List[int]:
        return sorted(self._frozen_indices)

    @property
    def frozen_mask(self) -> np.ndarray:
        mask = np.zeros(self.dim, dtype=bool)
        if self._frozen_indices:
            mask[list(self._frozen_indices)] = True
        return mask

    def _build_win_config(
        self,
        unpacked: Dict[str, Any],
        x0_w: List[np.ndarray],
        *,
        with_grad_checkpoints: bool,
        win_idx: int = -1,
        collect_outputs: bool = True,
        collect_final_states: bool = True,
    ) -> AdjointConfig:
        derived_spec = unpacked.get("derived_recompute", self.layout.derived_recompute)
        init_hists = self.base_problem._initial_histories if win_idx == 0 else []
        return _ir.AdjointConfig(
            n_steps=self.steps_per_window,
            segment_length=self.base_problem.segment_length,
            max_checkpoints=self.base_problem.max_checkpoints,
            worker_scratch_budget_bytes=self.base_problem.worker_scratch_budget_bytes,
            collect_outputs=collect_outputs,
            collect_final_states=collect_final_states,
            initial_states=x0_w,
            initial_histories=init_hists,
            overrides=unpacked["overrides"],
            proj_weight_overrides=unpacked["proj_weight_overrides"],
            proj_length_overrides=unpacked["proj_length_overrides"],
            neural_ode_weight_overrides=unpacked["neural_ode_weight_overrides"],
            derived_recompute=derived_spec,
            monitor_gain_overrides=unpacked["monitor_gain_overrides"],
            monitor_hrf_overrides=unpacked["monitor_hrf_overrides"],
            monitor_bw_overrides=unpacked["monitor_bw_overrides"],
            want_grad_initial_states=with_grad_checkpoints,
            want_grad_subnet_params=with_grad_checkpoints and self.layout.want_grad_subnet_params,
            want_grad_neural_ode_weights=with_grad_checkpoints and self.layout.want_grad_neural_ode_weights,
            want_grad_coupling_params=with_grad_checkpoints and self.layout.want_grad_coupling_params,
            want_grad_coupling_scale=with_grad_checkpoints and self.layout.want_grad_coupling_scale,
            want_grad_proj_weights=with_grad_checkpoints and self.layout.want_grad_proj_weights,
            want_grad_proj_cv=with_grad_checkpoints and self.layout.want_grad_proj_cv,
            want_grad_proj_lengths=with_grad_checkpoints and self.layout.want_grad_proj_lengths,
            want_grad_monitor_params=with_grad_checkpoints and self.layout.want_grad_monitor_params,
            want_grad_stim_scales=with_grad_checkpoints and self.layout.want_grad_stim_scales,
        )

    def evaluate(
        self, z: Optional[np.ndarray] = None, *, compute_grad: bool = True
    ) -> FitEvalResult:
        z_arr = self.initial_z() if z is None else np.ascontiguousarray(z, dtype=np.float64).ravel()
        z_param, win_x0 = self._split_z(z_arr)
        unpacked = self.layout.unpack(z_param)

        cfgs_fwd = [
            self._build_win_config(
                unpacked, win_x0[w], with_grad_checkpoints=compute_grad, win_idx=w
            )
            for w in range(self.n_windows)
        ]
        probe_est = _ir.AdjointRunner.estimate_memory_bytes(
            self._window_net_plans[0][0], self._window_net_plans[0][1], cfgs_fwd[0]
        )
        per_worker_bytes = max(1, int(probe_est.total_bytes))
        user_cap = self.max_workers if self.max_workers > 0 else self.n_windows
        mem_cap = max(1, int(self.pool_memory_budget_bytes // per_worker_bytes))
        n_workers = max(1, min(self.n_windows, user_cap, mem_cap))

        # Retain forward Revolve checkpoints directly for single-pass backward_from_forward when within pool budget
        retain_fwd_for_bwd = bool(
            compute_grad and (self.n_windows * per_worker_bytes <= self.pool_memory_budget_bytes)
        )
        if compute_grad and not retain_fwd_for_bwd:
            cfgs_fwd = [
                self._build_win_config(
                    unpacked, win_x0[w], with_grad_checkpoints=False, win_idx=w
                )
                for w in range(self.n_windows)
            ]

        runners = [
            _ir.AdjointRunner(self._window_net_plans[w][0], self._window_net_plans[w][1], cfgs_fwd[w])
            for w in range(self.n_windows)
        ]
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                fwd_results = list(pool.map(lambda r: r.forward(), runners))
        else:
            fwd_results = [r.forward() for r in runners]

        fwd_outputs: List[Any] = []
        fwd_finals: List[List[np.ndarray]] = []
        data_loss = 0.0
        win_data_cotans: List[List[np.ndarray]] = []

        for w, fr in enumerate(fwd_results):
            fwd_outputs.append(fr.outputs)
            fwd_finals.append([np.asarray(fs, dtype=np.float64) for fs in fr.final_states])
            times_w, data_w = fr.outputs[self.monitor_idx]
            lw, cot_w = self._win_targets[w].loss_and_cotangent(
                times_w, data_w, compute_grad=compute_grad
            )
            data_loss += float(lw)
            mc = [
                cot_w if mi == self.monitor_idx else np.zeros_like(fr.outputs[mi][1], dtype=np.float32)
                for mi in range(len(fr.outputs))
            ]
            win_data_cotans.append(mc)

        # Continuity defect + optional window-0 x0 anchor
        cont_loss = 0.0
        grad_z = np.zeros(self.dim, dtype=np.float64)
        final_cotans_per_win: List[List[np.ndarray]] = [
            [np.zeros(sh, dtype=np.float32) for sh in self.state_shapes]
            for _ in range(self.n_windows)
        ]

        for w in range(self.n_windows - 1):
            off_next = self.param_dim + (w + 1) * self.state_flat_dim
            for s, _ in enumerate(self.state_shapes):
                diff = fwd_finals[w][s] - win_x0[w + 1][s].astype(np.float64)
                cont_loss += self.continuity_weight * float(np.sum(diff * diff))
                if compute_grad:
                    g_diff = 2.0 * self.continuity_weight * diff
                    final_cotans_per_win[w][s] = np.ascontiguousarray(g_diff, dtype=np.float32)
                    grad_z[off_next : off_next + diff.size] -= g_diff.ravel()
                off_next += diff.size

        if self.anchor_x0_weight > 0.0 and self._x0_anchor:
            off_0 = self.param_dim
            for s, x_ref in enumerate(self._x0_anchor):
                diff0 = win_x0[0][s].astype(np.float64) - x_ref
                cont_loss += self.anchor_x0_weight * float(np.sum(diff0 * diff0))
                if compute_grad:
                    grad_z[off_0 : off_0 + diff0.size] += (2.0 * self.anchor_x0_weight * diff0).ravel()
                off_0 += diff0.size

        if compute_grad:
            if retain_fwd_for_bwd:
                if n_workers > 1:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        b_res = list(
                            pool.map(
                                lambda args: args[0].backward_from_forward(args[1], args[2]),
                                zip(runners, final_cotans_per_win, win_data_cotans),
                            )
                        )
                else:
                    b_res = [
                        runners[w].backward_from_forward(final_cotans_per_win[w], win_data_cotans[w])
                        for w in range(self.n_windows)
                    ]
            else:
                if getattr(self, "_has_noise", False):
                    def _run_win_adj(w_idx: int):
                        cfg_w = self._build_win_config(
                            unpacked,
                            win_x0[w_idx],
                            with_grad_checkpoints=True,
                            win_idx=w_idx,
                            collect_outputs=False,
                            collect_final_states=False,
                        )
                        net_w, plan_w = self._window_net_plans[w_idx]
                        return _ir.AdjointRunner(net_w, plan_w, cfg_w).run_adjoint(
                            final_cotans_per_win[w_idx], win_data_cotans[w_idx]
                        )

                    if n_workers > 1:
                        with ThreadPoolExecutor(max_workers=n_workers) as pool:
                            b_res = list(pool.map(_run_win_adj, range(self.n_windows)))
                    else:
                        b_res = [_run_win_adj(w_idx) for w_idx in range(self.n_windows)]
                else:
                    tasks = [
                        _ir.AdjointBatchTask(
                            self._build_win_config(
                                unpacked,
                                win_x0[w],
                                with_grad_checkpoints=True,
                                win_idx=w,
                                collect_outputs=False,
                                collect_final_states=False,
                            ),
                            final_cotans_per_win[w],
                            win_data_cotans[w],
                        )
                        for w in range(self.n_windows)
                    ]
                    b_cfg = _ir.AdjointBatchConfig(
                        pool_memory_budget_bytes=self.pool_memory_budget_bytes,
                        max_workers=self.max_workers,
                    )
                    b_res = _ir.run_adjoint_batch(
                        self.compiled_net, self.monitor_plan, tasks, b_cfg
                    )

            for w, ar in enumerate(b_res):
                grad_z[: self.param_dim] += self.layout.pack_grad_z(ar, unpacked)
                off_w = self.param_dim + w * self.state_flat_dim
                for s, sh in enumerate(self.state_shapes):
                    sz = int(np.prod(sh))
                    grad_z[off_w : off_w + sz] += np.asarray(
                        ar.grad_initial_states[s], dtype=np.float64
                    ).ravel()
                    off_w += sz

        prior_loss, grad_prior_theta = self.base_problem._eval_priors(unpacked["theta"])
        if compute_grad:
            grad_z[: self.param_dim] += self.layout.pullback_theta_grad(
                grad_prior_theta, unpacked
            )
            for idx in self._frozen_indices:
                grad_z[idx] = 0.0

        return FitEvalResult(
            loss=float(data_loss + cont_loss + prior_loss),
            grad_z=np.ascontiguousarray(grad_z, dtype=np.float64) if compute_grad else np.zeros(0),
            theta=unpacked["theta"],
            data_loss=float(data_loss + cont_loss),
            prior_loss=float(prior_loss),
            target_losses=[float(data_loss), float(cont_loss)],
            outputs=fwd_outputs,
            final_states=fwd_finals[-1],
            adjoint_result={"win_final_states": fwd_finals},
        )

    def predict(self, z: Optional[np.ndarray] = None) -> List[Any]:
        return self.evaluate(z, compute_grad=False).outputs

    def loss_and_grad(self, z: np.ndarray) -> Tuple[float, np.ndarray]:
        ev = self.evaluate(z, compute_grad=True)
        return ev.loss, ev.grad_z

    def params_dict(self, z: np.ndarray) -> Dict[str, np.ndarray]:
        z_param, _ = self._split_z(z)
        return self.base_problem.params_dict(z_param)

    def available_params(self):
        """Return a pretty-printable :class:`FitParamsCatalog` scoped for ShootingProblem."""
        from .params import available_fit_params

        return available_fit_params(self)

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        details: Dict[str, Any] = {
            "n_windows": self.n_windows,
            "emit_per_window": self.emit_per_window,
            "continuity_weight": format_value(self.continuity_weight),
            "loss_kind": self.loss_kind,
            "freeze_x0": self.freeze_x0,
            "anchor_x0_weight": format_value(self.anchor_x0_weight),
            "monitor_idx": self.monitor_idx,
            "target_data": format_value(self.target_data),
        }
        subtitle = (
            f"{self.n_windows} windows \u00d7 {self.emit_per_window} emits, "
            f"loss={self.loss_kind}"
        )

        bottom_items: List[Any] = [self.layout]
        if self.priors:
            bottom_items.append(
                VisualBlock(
                    "serial",
                    self.priors,
                    title=f"Priors ({len(self.priors)})",
                    status="neutral",
                    dash_wrapped=True,
                )
            )

        serial_children: List[Any] = []
        source = getattr(self.base_problem, "source", None)
        if source is not None:
            serial_children.append(source)
        if bottom_items:
            serial_children.append(
                VisualBlock("parallel", bottom_items, dash_wrapped=False)
            )

        return VisualBlock(
            "serial",
            serial_children,
            title="ShootingProblem",
            subtitles=subtitle,
            details=details,
            status=("ready", "Compiled"),
            dash_wrapped=True,
        )
