# -*- coding: utf-8 -*-
"""Core ``FitProblem`` orchestrating differentiable C++ simulations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import re
import threading
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from tvb.basic.repr_html import ReprHTMLMixin, VisualBlock, format_value
from ._ext import _cpp
from tvb.simulator.backend.cpp.ir_adapters import (
    lower_mosaic_network,
    resolve_classic_coupling_schedule,
    resolve_classic_profile,
)
from tvb.simulator.backend.mosaic_common import (
    _build_projection_registry,
    _validate_multi_dt,
)

from .inference_bridge import coerce_fit_priors
from .params import (
    FitParameter,
    ParamLayout,
    _CODIM3_ARC_NAMES,
    _clamp_theta_for_bijector,
    _coerce_theta_with_bijector,
    _lower_classic_sim_compat,
    _sanitize_gain_base,
)
from .priors import BasePrior
from .result import FitEvalResult
from .targets import BaseTarget, FeatureTarget, TrajectoryTarget

_ir = _cpp.ir
_fit = _cpp.fit

if TYPE_CHECKING:
    from tvb.simulator.backend.cpp._cpp.ir import AdjointConfig
else:
    AdjointConfig = Any


def _is_builtin_cpp_target(tgt: BaseTarget) -> bool:
    """Return ``True`` if *tgt* executes natively via ``_cpp.fit`` without Python overrides."""
    inst_dict = getattr(tgt, "__dict__", None)
    if inst_dict is not None and (
        "loss_and_cotangent" in inst_dict or "to_cpp_spec" in inst_dict
    ):
        return False
    cls = type(tgt)
    if cls is TrajectoryTarget or cls is FeatureTarget:
        return True
    if isinstance(tgt, TrajectoryTarget):
        return (
            cls.loss_and_cotangent is TrajectoryTarget.loss_and_cotangent
            and cls.to_cpp_spec is TrajectoryTarget.to_cpp_spec
        )
    if isinstance(tgt, FeatureTarget):
        return (
            cls.loss_and_cotangent is FeatureTarget.loss_and_cotangent
            and cls.to_cpp_spec is FeatureTarget.to_cpp_spec
        )
    return False


def _clone_ir_obj(cls: Any, src: Any) -> Any:
    dst = cls()
    for attr in dir(src):
        if attr.startswith("_"):
            continue
        val = getattr(src, attr)
        if attr in ("custom_kernel", "neural_ode") and val is None:
            continue
        try:
            setattr(dst, attr, val)
        except Exception:
            pass
    return dst


def _clone_network_spec(net_spec: Any) -> Any:
    ns_copy = _ir.NetworkSpec()
    ns_copy.profile = net_spec.profile
    ns_copy.coupling_schedule = net_spec.coupling_schedule
    ns_copy.projections = list(net_spec.projections)
    cloned_subnets = []
    for sn in net_spec.subnets:
        sn_c = _clone_ir_obj(_ir.SubnetSpec, sn)
        sn_c.noise = _clone_ir_obj(_ir.NoiseSpec, sn.noise)
        cloned_subnets.append(sn_c)
    ns_copy.subnets = cloned_subnets
    return ns_copy


def _extract_subnet_model_meta(model: Any) -> Dict[str, Any]:
    if model is None:
        return {}
    mname = type(model).__name__
    meta: Dict[str, Any] = {}
    if mname in ("ReducedSetFitzHughNagumo", "ReducedSetHindmarshRose"):
        meta["nu"] = int(getattr(model, "nu", 1500))
        meta["nv"] = int(getattr(model, "nv", 1500))
        if mname == "ReducedSetHindmarshRose":
            meta["corrected_d_p"] = bool(getattr(model, "corrected_d_p", True))
    elif mname == "EpileptorCodim3":
        if all(hasattr(model, k) for k in _CODIM3_ARC_NAMES):
            meta["codim3_arc"] = [
                float(np.asarray(getattr(model, k), dtype=np.float64).ravel()[0])
                for k in _CODIM3_ARC_NAMES
            ]
    return meta


def _is_classic_simulator(obj: Any) -> bool:
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    return isinstance(obj, ClassicSimulator)


def _is_mosaic_simulator(obj: Any) -> bool:
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

    return isinstance(obj, MosaicSimulator)


class FitProblem(ReprHTMLMixin):
    """First-class non-JAX differentiable fitting problem backed by ``_cpp``.

    Accepts either a classic :class:`tvb.simulator.simulator.Simulator`, a
    :class:`tvb.simulator.mosaic.NetworkSet`, or a
    :class:`tvb.simulator.mosaic.Simulator`.
    """

    def __init__(
        self,
        model_or_sim: Any,
        targets: Sequence[BaseTarget],
        params: Sequence[FitParameter],
        priors: Sequence[BasePrior] = (),
        *,
        monitors: Optional[Sequence[Any]] = None,
        subnet_monitors: Optional[Mapping[str, Sequence[Any]]] = None,
        simulation_length: Optional[float] = None,
        n_steps: Optional[int] = None,
        nstep: Optional[int] = None,
        burn_in: float = 0.0,
        burn_in_steps: Optional[int] = None,
        segment_length: int = 0,
        max_checkpoints: int = 0,
        worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
        pool_memory_budget_bytes: int = 1024 * 1024 * 1024,
        profile: Optional[Any] = None,
        coupling_schedule: Optional[Any] = None,
        initial_states: Optional[Sequence[np.ndarray]] = None,
        rng_mode: Optional[str] = None,
        seed: Optional[int] = None,
        seeds: Optional[Sequence[int]] = None,
        default_cv_min: float = 0.05,
        use_simulator_history: Optional[bool] = None,
        _allow_empty: bool = False,
    ):
        if not _allow_empty:
            if not targets:
                raise ValueError("FitProblem requires at least one target")
            if not params:
                raise ValueError("FitProblem requires at least one FitParameter")

        if n_steps is not None and nstep is not None and int(n_steps) != int(nstep):
            raise ValueError(
                f"Conflicting n_steps={n_steps} and nstep={nstep}; pass only one."
            )
        eff_n_steps_arg = n_steps if n_steps is not None else nstep

        self.source = model_or_sim
        self.targets = list(targets)
        self.priors = coerce_fit_priors(priors)
        self.segment_length = int(segment_length)
        self.max_checkpoints = int(max_checkpoints)
        self.worker_scratch_budget_bytes = int(worker_scratch_budget_bytes)
        self.pool_memory_budget_bytes = int(pool_memory_budget_bytes)
        self.seeds = [int(s) for s in seeds] if seeds is not None else (
            [int(seed)] if seed is not None else None
        )

        # Lower source model/simulator into (net_spec, mon_specs, n_steps, base_x0, dt0)
        recorder_names: Dict[str, int] = {}
        proj_aliases: Dict[str, int] = {}
        subnet_model_meta: Dict[int, Dict[str, Any]] = {}
        classic_hist_ctx: Optional[Any] = None

        if _is_classic_simulator(model_or_sim):
            if subnet_monitors is not None:
                raise ValueError(
                    "subnet_monitors is only supported for Mosaic NetworkSet / Simulator, not classic Simulator"
                )
            sim = model_or_sim
            if getattr(sim, "current_state", None) is None or getattr(sim, "history", None) is None:
                sim.configure()
            prof = (
                resolve_classic_profile(profile)[0]
                if profile is not None
                else _ir.ScientificProfile.ClassicCompat
            )
            sched = (
                resolve_classic_coupling_schedule(coupling_schedule)[0]
                if coupling_schedule is not None
                else _ir.CouplingStageMode.OncePerStep
            )
            eff_rng_mode = rng_mode if rng_mode is not None else "numpy"
            subnet_model_meta[0] = _extract_subnet_model_meta(getattr(sim, "model", None))
            net_spec, mon_specs, resolved_steps = _lower_classic_sim_compat(
                sim,
                monitors=monitors,
                simulation_length=simulation_length,
                n_steps=eff_n_steps_arg,
                profile=prof,
                coupling_schedule=sched,
                rng_mode=eff_rng_mode,
            )
            self.n_steps = int(resolved_steps)
            self.dt0 = float(sim.integrator.dt)
            if initial_states is not None:
                base_x0 = [np.ascontiguousarray(x, dtype=np.float32) for x in initial_states]
            else:
                cs = np.ascontiguousarray(sim.current_state, dtype=np.float32)
                base_x0 = [cs]

            use_hist = False
            sim_hist = getattr(sim, "history", None)
            if sim_hist is not None and getattr(sim_hist, "buffer", None) is not None:
                if use_simulator_history is True:
                    use_hist = True
                elif use_simulator_history is None and initial_states is None:
                    cur_calls = int(getattr(sim, "calls", 0))
                    has_ic = getattr(sim, "initial_conditions", None) is not None
                    matches_buf = False
                    try:
                        sim_cvars = [int(c) for c in np.atleast_1d(sim_hist.cvars)]
                        if sim_cvars and int(sim_hist.n_time) > 0:
                            idx0 = int(getattr(sim, "current_step", 0)) % int(sim_hist.n_time)
                            matches_buf = bool(
                                np.allclose(
                                    np.asarray(sim.current_state, dtype=np.float64)[sim_cvars],
                                    np.asarray(sim_hist.buffer[idx0], dtype=np.float64),
                                    rtol=1e-4,
                                    atol=1e-4,
                                )
                            )
                    except Exception:
                        matches_buf = False
                    use_hist = cur_calls > 0 or has_ic or matches_buf
            if use_hist:
                classic_hist_ctx = sim
        else:
            prof = profile if profile is not None else _ir.ScientificProfile.UnifiedV2
            sched = (
                coupling_schedule
                if coupling_schedule is not None
                else _ir.CouplingStageMode.OncePerStep
            )
            if _is_mosaic_simulator(model_or_sim):
                msim = model_or_sim
                if not getattr(msim, "_configured", False):
                    msim.configure()
                nets = msim.nets
                mons = list(monitors) if monitors is not None else list(msim.monitors)
                sim_len = (
                    float(simulation_length)
                    if simulation_length is not None
                    else float(msim.simulation_length)
                )
                eff_rng_mode = (
                    rng_mode
                    if rng_mode is not None
                    else str(getattr(msim, "rng_mode", "philox"))
                )
            else:
                nets = model_or_sim
                if monitors is None:
                    mons = []
                else:
                    mons = list(monitors)
                if simulation_length is None and eff_n_steps_arg is None:
                    raise ValueError(
                        "FitProblem with NetworkSet requires simulation_length, n_steps, or nstep"
                    )
                sim_len = float(simulation_length) if simulation_length is not None else 0.0
                eff_rng_mode = rng_mode if rng_mode is not None else "philox"

            self.dt0 = float(_validate_multi_dt(nets))
            if eff_n_steps_arg is not None:
                self.n_steps = int(eff_n_steps_arg)
            else:
                self.n_steps = int(math.ceil(sim_len / self.dt0))

            for si, sn_py in enumerate(nets.subnets):
                subnet_model_meta[si] = _extract_subnet_model_meta(getattr(sn_py, "model", None))

            has_recs = any(sn.monitors for sn in nets.subnets)
            if subnet_monitors is not None:
                if has_recs:
                    raise ValueError(
                        "Specify either subnet_monitors=... or Subnetwork.monitors recorders, not both."
                    )
                valid_sn = {sn.name for sn in nets.subnets}
                unknown_sn = set(subnet_monitors.keys()) - valid_sn
                if unknown_sn:
                    raise ValueError(
                        f"Unknown subnet name(s) in subnet_monitors: {sorted(unknown_sn)} "
                        f"(expected subset of {sorted(valid_sn)})."
                    )
                eff_subnet_monitors: Optional[Dict[str, List[Any]]] = {
                    str(k): list(v or ()) for k, v in subnet_monitors.items()
                }
            elif has_recs:
                eff_subnet_monitors = {
                    sn.name: [rec.monitor for rec in sn.monitors]
                    for sn in nets.subnets
                    if sn.monitors
                }
            else:
                eff_subnet_monitors = None
            net_spec, mon_specs = lower_mosaic_network(
                nets,
                monitors=mons if mons else None,
                profile=prof,
                coupling_schedule=sched,
                nstep=self.n_steps,
                rng_mode=eff_rng_mode,
                subnet_monitors=eff_subnet_monitors,
            )
            reg = _build_projection_registry(nets)
            for entry in reg:
                idx_e = int(entry["index"])
                can_s = str(entry["canonical"])
                proj_aliases[can_s] = idx_e
                proj_aliases.setdefault(can_s.replace(".", "_"), idx_e)
                for alias in entry["aliases"]:
                    if not any(
                        entry["canonical"] != other["canonical"]
                        and alias in other["aliases"]
                        for other in reg
                    ):
                        al_s = str(alias)
                        proj_aliases[al_s] = idx_e
                        proj_aliases.setdefault(al_s.replace(".", "_"), idx_e)
            global_count = len(mons) if mons else 0
            rec_idx = global_count
            if eff_subnet_monitors:
                for sn in nets.subnets:
                    for ri, _ in enumerate(eff_subnet_monitors.get(sn.name, ())):
                        recorder_names[f"{sn.name}_{ri}"] = rec_idx
                        rec_idx += 1

            if initial_states is not None:
                base_x0 = [np.ascontiguousarray(x, dtype=np.float32) for x in initial_states]
            else:
                base_x0 = [sn.zero_states(dtype=np.float32) for sn in nets.subnets]

        if burn_in_steps is not None:
            self.burn_in_steps = int(burn_in_steps)
        else:
            self.burn_in_steps = max(0, int(round(float(burn_in) / self.dt0)))
        if self.burn_in_steps >= self.n_steps:
            raise ValueError(
                f"burn_in_steps ({self.burn_in_steps}) must be < n_steps ({self.n_steps})"
            )

        self.layout = ParamLayout(
            net_spec,
            mon_specs,
            params,
            base_x0=base_x0,
            priors=self.priors,
            recorder_names=recorder_names,
            proj_aliases=proj_aliases,
            default_cv_min=default_cv_min,
            subnet_model_meta=subnet_model_meta,
        )
        self.net_spec = self.layout.net_spec
        self.mon_specs = self.layout.mon_specs
        self.compiled_net = _ir.compile_network(self.net_spec)
        self.monitor_plan = _ir.plan_monitors(self.compiled_net, self.mon_specs)

        # Sanitize mon_gain base_values using compiled_plan (handles usable_sensors / non-finite rows)
        for sl in self.layout.slots:
            if sl.kind == "mon_gain":
                sl.base_values = _sanitize_gain_base(
                    self.mon_specs[sl.index], self.monitor_plan, sl.index
                )

        # Extract initial history buffer for delayed classic Simulators
        self._initial_histories: List[Any] = []
        if classic_hist_ctx is not None:
            sim_h = classic_hist_ctx
            sim_cvars = [int(c) for c in np.atleast_1d(sim_h.history.cvars)]
            compiled_sn = self.compiled_net.subnets[0]
            hist_cvars = list(getattr(compiled_sn, "hist_cvars", sorted(set(sim_cvars))))
            hist_n_nodes = int(
                getattr(compiled_sn, "hist_n_nodes", sim_h.connectivity.number_of_regions)
            )
            if hist_cvars:
                src_idx = [sim_cvars.index(sv) for sv in hist_cvars]
                hist_in = np.ascontiguousarray(
                    sim_h.history.buffer[:, src_idx, :, :], dtype=np.float32
                )
            else:
                hist_in = np.zeros(
                    (
                        int(sim_h.history.n_time),
                        0,
                        hist_n_nodes,
                        int(sim_h.model.number_of_modes),
                    ),
                    dtype=np.float32,
                )
            self._initial_histories = [
                _ir.InitialHistoryOverride(
                    subnet_idx=0,
                    history=hist_in,
                    t_hist=int(hist_in.shape[0]),
                    hist_is_cvars_only=True,
                    classic_circular=True,
                    hist_n_nodes=hist_n_nodes,
                    abs_step=int(sim_h.current_step),
                    stim_step_init=0,
                )
            ]

        # Snapshot base lowered IR specs so seeded clones never depend on mutable Python objects
        self._base_net_spec = _clone_network_spec(self.net_spec)
        self._base_mon_specs = [_clone_ir_obj(_ir.MonitorSpec, ms) for ms in self.mon_specs]
        self._seed_lock = threading.Lock()
        self._seed_cache: Dict[int, Any] = {}
        self._cpp_posterior_cache: Dict[Any, Any] = {}
        self._frozen_indices: set[int] = set()

        for tgt in self.targets:
            if tgt.monitor_idx < 0 or tgt.monitor_idx >= len(self.mon_specs):
                raise ValueError(
                    f"Target monitor_idx={tgt.monitor_idx} out of range (n_monitors={len(self.mon_specs)})"
                )

    @property
    def dim(self) -> int:
        return self.layout.dim

    @property
    def frozen_indices(self) -> List[int]:
        return sorted(self._frozen_indices)

    @property
    def frozen_mask(self) -> np.ndarray:
        mask = np.zeros(self.dim, dtype=bool)
        if self._frozen_indices:
            mask[list(self._frozen_indices)] = True
        return mask

    def initial_z(self) -> np.ndarray:
        return self.layout.initial_z()

    def freeze(self, paths: Sequence[str]) -> List[int]:
        for p in paths:
            self._frozen_indices.update(self.layout.resolve_z_indices(str(p)))
        self._cpp_posterior_cache.clear()
        return self.frozen_indices

    def unfreeze(self, paths: Optional[Sequence[str]] = None) -> List[int]:
        if paths is None:
            self._frozen_indices.clear()
        else:
            for p in paths:
                for idx in self.layout.resolve_z_indices(str(p)):
                    self._frozen_indices.discard(idx)
        self._cpp_posterior_cache.clear()
        return self.frozen_indices

    def _neural_ode_layer_z_indices(self, path: str, layers: Sequence[int]) -> List[int]:
        if path not in self.layout.slot_by_path:
            raise ValueError(f"Unknown parameter path {path!r}")
        sl = self.layout.slot_by_path[path]
        if sl.kind != "neural_ode_weights":
            raise ValueError(
                f"Parameter path {path!r} is kind={sl.kind!r}, expected 'neural_ode_weights'"
            )
        node_spec = self._base_net_spec.subnets[sl.index].neural_ode
        if node_spec is None:
            raise ValueError(f"Subnet {sl.index} has no NeuralOdeSpec")
        d_in = (
            int(node_spec.n_svar)
            + int(node_spec.n_cvar)
            + int(node_spec.n_lc)
            + int(node_spec.n_parm)
        )
        dims = [d_in] + [int(h) for h in node_spec.hidden_dims] + [int(node_spec.n_svar)]
        n_layers = len(dims) - 1
        offsets = []
        off = 0
        for i in range(n_layers):
            sz = dims[i + 1] * dims[i] + dims[i + 1]
            offsets.append((off, off + sz))
            off += sz
        z_idxs: Set[int] = set()
        for l_raw in layers:
            li = int(l_raw)
            if li < 0:
                li += n_layers
            if li < 0 or li >= n_layers:
                raise IndexError(
                    f"Layer index {l_raw} out of range for NeuralODE with {n_layers} affine layers"
                )
            lo, hi = offsets[li]
            z_idxs.update(range(sl.z_start + lo, sl.z_start + hi))
        return sorted(z_idxs)

    def freeze_neural_ode_layers(self, path: str, layers: Sequence[int]) -> List[int]:
        """Freeze specific affine layers of a ``NeuralODE`` weight parameter (supports negative indices)."""
        self._frozen_indices.update(self._neural_ode_layer_z_indices(path, layers))
        self._cpp_posterior_cache.clear()
        return self.frozen_indices

    def unfreeze_neural_ode_layers(self, path: str, layers: Sequence[int]) -> List[int]:
        """Unfreeze specific affine layers of a ``NeuralODE`` weight parameter (supports negative indices)."""
        for idx in self._neural_ode_layer_z_indices(path, layers):
            self._frozen_indices.discard(idx)
        self._cpp_posterior_cache.clear()
        return self.frozen_indices

    def set_neural_ode_trainable_layers(
        self, path: str, trainable_layers: Sequence[int]
    ) -> List[int]:
        """Freeze all layers of ``NeuralODE`` slot *path* except *trainable_layers* (e.g. ``(-1,)``)."""
        if path not in self.layout.slot_by_path:
            raise ValueError(f"Unknown parameter path {path!r}")
        sl = self.layout.slot_by_path[path]
        if sl.kind != "neural_ode_weights":
            raise ValueError(
                f"Parameter path {path!r} is kind={sl.kind!r}, expected 'neural_ode_weights'"
            )
        trainable = set(self._neural_ode_layer_z_indices(path, trainable_layers))
        for idx in range(sl.z_start, sl.z_stop):
            if idx in trainable:
                self._frozen_indices.discard(idx)
            else:
                self._frozen_indices.add(idx)
        self._cpp_posterior_cache.clear()
        return self.frozen_indices

    def _build_config(
        self,
        unpacked: Dict[str, Any],
        *,
        compute_grad: bool,
        override_initial_states: Optional[Sequence[np.ndarray]] = None,
    ) -> Any:
        init_states = (
            [np.ascontiguousarray(x, dtype=np.float32) for x in override_initial_states]
            if override_initial_states is not None
            else unpacked["initial_states"]
        )
        init_hists = self._initial_histories if override_initial_states is None else []
        return _ir.AdjointConfig(
            n_steps=self.n_steps,
            burn_in_steps=self.burn_in_steps,
            segment_length=self.segment_length,
            max_checkpoints=self.max_checkpoints,
            worker_scratch_budget_bytes=self.worker_scratch_budget_bytes,
            collect_outputs=True,
            collect_final_states=True,
            initial_states=init_states,
            initial_histories=init_hists,
            overrides=unpacked["overrides"],
            proj_weight_overrides=unpacked["proj_weight_overrides"],
            proj_length_overrides=unpacked["proj_length_overrides"],
            neural_ode_weight_overrides=unpacked["neural_ode_weight_overrides"],
            derived_recompute=unpacked.get("derived_recompute", self.layout.derived_recompute),
            monitor_gain_overrides=unpacked["monitor_gain_overrides"],
            monitor_hrf_overrides=unpacked["monitor_hrf_overrides"],
            monitor_bw_overrides=unpacked["monitor_bw_overrides"],
            want_grad_initial_states=compute_grad and self.layout.want_grad_initial_states,
            want_grad_subnet_params=compute_grad and self.layout.want_grad_subnet_params,
            want_grad_neural_ode_weights=compute_grad and self.layout.want_grad_neural_ode_weights,
            want_grad_coupling_params=compute_grad and self.layout.want_grad_coupling_params,
            want_grad_coupling_scale=compute_grad and self.layout.want_grad_coupling_scale,
            want_grad_proj_weights=compute_grad and self.layout.want_grad_proj_weights,
            want_grad_proj_cv=compute_grad and self.layout.want_grad_proj_cv,
            want_grad_proj_lengths=compute_grad and self.layout.want_grad_proj_lengths,
            want_grad_monitor_params=compute_grad and self.layout.want_grad_monitor_params,
            want_grad_stim_scales=compute_grad and self.layout.want_grad_stim_scales,
        )

    def _eval_priors(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        prior_loss = 0.0
        grad_theta = np.zeros(self.dim, dtype=np.float64)
        for pr in self.priors:
            sl = self.layout.find_slot(pr.param)
            if sl is None:
                raise ValueError(f"Prior parameter {pr.param!r} not in layout")
            theta_sl = theta[sl.z_start : sl.z_stop].reshape(sl.shape)
            aux = None
            aux_slot = None
            aux_key = f"__hs_aux__.{sl.spec.path}"
            if aux_key in self.layout.slot_by_path:
                aux_slot = self.layout.slot_by_path[aux_key]
                aux = theta[aux_slot.z_start : aux_slot.z_stop]
            elif f"__hs_aux__.{pr.param}" in self.layout.slot_by_path:
                aux_slot = self.layout.slot_by_path[f"__hs_aux__.{pr.param}"]
                aux = theta[aux_slot.z_start : aux_slot.z_stop]
            nll, g_th, g_aux = pr.nll_and_grad(theta_sl, aux)
            prior_loss += float(nll)
            grad_theta[sl.z_start : sl.z_stop] += np.asarray(g_th, dtype=np.float64).ravel()
            if aux_slot is not None and g_aux is not None:
                grad_theta[aux_slot.z_start : aux_slot.z_stop] += np.asarray(
                    g_aux, dtype=np.float64
                ).ravel()
        return prior_loss, grad_theta

    def _eval_targets(
        self, outputs: Sequence[Tuple[np.ndarray, np.ndarray]], *, compute_grad: bool
    ) -> Tuple[float, List[float], List[np.ndarray]]:
        total_data = 0.0
        target_losses: List[float] = []
        mon_cotans: List[Optional[np.ndarray]] = [None for _ in self.mon_specs]

        for tgt in self.targets:
            times, data = outputs[tgt.monitor_idx]
            l_val, cot = tgt.loss_and_cotangent(times, data, compute_grad=compute_grad)
            total_data += float(l_val)
            target_losses.append(float(l_val))
            if compute_grad and cot is not None:
                if mon_cotans[tgt.monitor_idx] is None:
                    mon_cotans[tgt.monitor_idx] = np.ascontiguousarray(cot, dtype=np.float32).copy()
                else:
                    mon_cotans[tgt.monitor_idx] = (
                        mon_cotans[tgt.monitor_idx] + np.asarray(cot, dtype=np.float32)
                    )

        final_cotans: List[np.ndarray] = []
        for mi, (_, data) in enumerate(outputs):
            if mon_cotans[mi] is None:
                final_cotans.append(np.zeros_like(data, dtype=np.float32))
            else:
                final_cotans.append(np.ascontiguousarray(mon_cotans[mi], dtype=np.float32))
        return total_data, target_losses, final_cotans

    def _seed_compiled_net(self, seed_val: Optional[int]):
        if seed_val is not None:
            sd = int(seed_val)
            with self._seed_lock:
                if sd not in self._seed_cache:
                    ns_copy = _clone_network_spec(self._base_net_spec)
                    subnets_copy = list(ns_copy.subnets)
                    for si, sn in enumerate(subnets_copy):
                        nz = _clone_ir_obj(_ir.NoiseSpec, sn.noise)
                        nz.seed = int((sd + si * 1000003) & 0x7FFFFFFF)
                        nz.has_mt_state = False
                        nz.init_eta = np.empty(0, dtype=np.float64)
                        sn.noise = nz
                    ns_copy.subnets = subnets_copy

                    mons_copy = [_clone_ir_obj(_ir.MonitorSpec, ms) for ms in self._base_mon_specs]
                    for mi, ms in enumerate(mons_copy):
                        if ms.obsnoise.kind != _ir.NoiseKind.Disabled:
                            onz = _clone_ir_obj(_ir.NoiseSpec, ms.obsnoise)
                            onz.seed = int((sd + 7000003 + mi * 1000003) & 0x7FFFFFFF)
                            onz.has_mt_state = False
                            onz.init_eta = np.empty(0, dtype=np.float64)
                            ms.obsnoise = onz

                    cnet = _ir.compile_network(ns_copy)
                    cplan = _ir.plan_monitors(cnet, mons_copy)
                    self._seed_cache[sd] = (cnet, cplan)
                return self._seed_cache[sd]
        return self.compiled_net, self.monitor_plan

    def _all_cpp_targets(self) -> bool:
        return bool(self.targets) and all(_is_builtin_cpp_target(t) for t in self.targets)

    def _build_cpp_target_specs(self) -> List[Any]:
        specs: List[Any] = []
        for tgt in self.targets:
            if isinstance(tgt, TrajectoryTarget):
                specs.append(tgt.to_cpp_spec())
            elif isinstance(tgt, FeatureTarget):
                # Leave fs unset unless configured in options so C++ infers it from monitor times.
                specs.append(tgt.to_cpp_spec(auto_fs=False))
            else:
                raise TypeError(
                    f"Target {type(tgt).__name__} cannot be lowered to a C++ target spec"
                )
        return specs

    def _coerce_z_arg(self, z: Optional[Union[np.ndarray, Mapping[str, Any]]]) -> np.ndarray:
        if z is None:
            return self.initial_z()
        if isinstance(z, Mapping):
            return self.z_from_params(z)
        return np.ascontiguousarray(z, dtype=np.float64).ravel()

    def z_from_params(
        self,
        mapping: Mapping[str, Any],
        *,
        base_z: Optional[np.ndarray] = None,
        clamp_bounds: bool = False,
    ) -> np.ndarray:
        """Convert a ``{param_name: value}`` mapping (including aliases and arrays) into ``z``."""
        z = (
            self.initial_z()
            if base_z is None
            else np.ascontiguousarray(base_z, dtype=np.float64).ravel().copy()
        )
        if z.size != self.dim:
            raise ValueError(f"Expected base_z of length {self.dim}, got {z.size}")
        if not mapping:
            return z

        valid_paths = [sl.spec.path for sl in self.layout.slots if sl.kind != "horseshoe_aux"]
        scalar_items: List[Tuple[str, float]] = []
        vector_items: List[Tuple[str, np.ndarray]] = []
        for raw_k, raw_v in mapping.items():
            key = str(raw_k)
            arr = np.asarray(raw_v, dtype=np.float64)
            if arr.size == 0:
                raise ValueError(f"Empty array provided for parameter {key!r}")
            if arr.ndim >= 1 and arr.size > 1:
                vector_items.append((key, arr.ravel()))
            else:
                scalar_items.append((key, float(arr.ravel()[0])))

        # Strictly verify scalar keys match at least one active slot so typos fail loudly
        if scalar_items:
            for key, _ in scalar_items:
                if key in ("cv", "conduction_speed"):
                    if not any(sl.kind == "proj_cv" for sl in self.layout.slots):
                        raise ValueError(
                            f"Unknown FitProblem parameter {key!r}; valid paths: {valid_paths}"
                        )
                    continue
                canon = self.layout.resolve_key_canon(key)
                matched = canon is not None and any(
                    (sl.kind == "proj_cv" and canon[0] == "proj_cv" and (sl.proj_indices or (sl.index,)) == (canon[1],))
                    or (
                        (sl.kind, sl.index, sl.sub_idx) == canon[:3]
                        and (
                            sl.node_idx == canon[3]
                            or (sl.kind == "subnet_param" and sl.node_idx == -2)
                            or (sl.kind == "subnet_param" and sl.node_idx >= 0 and canon[3] == -1)
                        )
                    )
                    for sl in self.layout.slots
                )
                if not matched:
                    raise ValueError(
                        f"Unknown FitProblem parameter {key!r}; valid paths: {valid_paths}"
                    )
            z = self.layout.z_from_param_values(
                scalar_items, base_z=z, clamp_bounds=clamp_bounds
            )

        for key, vec in vector_items:
            slot = self.layout.slot_by_path.get(key)
            if slot is None:
                canon = self.layout.resolve_key_canon(key)
                if canon is not None:
                    for sl in self.layout.slots:
                        if (sl.kind, sl.index, sl.sub_idx) != canon[:3]:
                            continue
                        if sl.node_idx == canon[3] or (
                            sl.kind == "subnet_param" and sl.node_idx == -2 and canon[3] in (-1, -2)
                        ):
                            slot = sl
                            break
            if slot is None or slot.kind == "horseshoe_aux":
                raise ValueError(
                    f"Unknown FitProblem parameter {key!r}; valid paths: {valid_paths}"
                )
            d = slot.z_stop - slot.z_start
            if vec.size != d:
                raise ValueError(
                    f"Parameter {key!r} expects vector of length {d}, got {vec.size}"
                )
            vec_use = vec
            if clamp_bounds:
                if not np.all(np.isfinite(vec_use)):
                    raise ValueError(f"Non-finite value for {slot.spec.path!r}")
                vec_use, _ = _clamp_theta_for_bijector(slot.bijector, vec_use)
            coerced = _coerce_theta_with_bijector(
                slot.spec.path, slot.bijector, vec_use, has_explicit=True
            )
            z[slot.z_start : slot.z_stop] = slot.bijector.inverse(coerced)
        return z

    def evaluate(
        self, z: Optional[Union[np.ndarray, Mapping[str, Any]]] = None, *, compute_grad: bool = True
    ) -> FitEvalResult:
        z_arr = self._coerce_z_arg(z)
        unpacked = self.layout.unpack(z_arr)
        theta = unpacked["theta"]

        seed_list = self.seeds if (self.seeds is not None and len(self.seeds) > 0) else [None]
        n_seeds = len(seed_list)

        if self._all_cpp_targets():
            cpp_targets = self._build_cpp_target_specs()
            tasks: List[Any] = []
            per_w = 1
            for si, sd in enumerate(seed_list):
                net_s, plan_s = self._seed_compiled_net(sd)
                cfg_s = self._build_config(unpacked, compute_grad=compute_grad)
                est_s = _ir.AdjointRunner.estimate_memory_bytes(net_s, plan_s, cfg_s)
                per_w = max(per_w, int(est_s.total_bytes))
                keep_last = si == (n_seeds - 1)
                cfg_s.collect_outputs = keep_last
                cfg_s.collect_final_states = keep_last
                tasks.append(
                    _fit.FusedAdjointSeedTask(net=net_s, plan=plan_s, config=cfg_s)
                )
            max_w = max(1, min(n_seeds, int(self.pool_memory_budget_bytes // per_w)))
            batch_cfg = _fit.AdjointBatchConfig(
                pool_memory_budget_bytes=max(self.pool_memory_budget_bytes, per_w),
                max_workers=max_w,
            )
            fused = _fit.run_fused_adjoint_targets(
                self.compiled_net,
                self.monitor_plan,
                tasks,
                cpp_targets,
                compute_grad=compute_grad,
                batch_cfg=batch_cfg,
            )
            data_loss = float(fused.data_loss)
            target_losses = [float(tl) for tl in fused.target_losses]
            last_seed = fused.seed_results[-1]
            last_outputs = list(last_seed.outputs)
            last_finals = list(last_seed.final_states)
            last_adj = last_seed if compute_grad else None
            acc_grad_z = np.zeros(self.dim, dtype=np.float64)
            if compute_grad:
                for sr in fused.seed_results:
                    acc_grad_z += self.layout.pack_grad_z(sr, unpacked)
                acc_grad_z *= 1.0 / float(n_seeds)
        else:
            def _eval_one_seed(net_plan_pair):
                net_s, plan_s = net_plan_pair
                cfg = self._build_config(unpacked, compute_grad=compute_grad)
                runner = _ir.AdjointRunner(net_s, plan_s, cfg)
                fwd = runner.forward()
                outputs_s = list(fwd.outputs)
                finals_s = list(fwd.final_states)
                d_loss, t_losses, mon_cotans = self._eval_targets(
                    outputs_s, compute_grad=compute_grad
                )
                adj_s = None
                grad_s = None
                if compute_grad:
                    adj_s = runner.backward_from_forward([], mon_cotans)
                    grad_s = self.layout.pack_grad_z(adj_s, unpacked)
                return d_loss, t_losses, outputs_s, finals_s, adj_s, grad_s

            if n_seeds == 1:
                seed_results = [_eval_one_seed(self._seed_compiled_net(seed_list[0]))]
            else:
                net_plans = [self._seed_compiled_net(sd) for sd in seed_list]
                probe_cfg = self._build_config(unpacked, compute_grad=compute_grad)
                est = _ir.AdjointRunner.estimate_memory_bytes(
                    net_plans[0][0], net_plans[0][1], probe_cfg
                )
                per_w = max(1, int(est.total_bytes))
                max_w = max(1, min(n_seeds, int(self.pool_memory_budget_bytes // per_w)))
                with ThreadPoolExecutor(max_workers=max_w) as pool:
                    seed_results = list(pool.map(_eval_one_seed, net_plans))

            acc_data = 0.0
            acc_target_losses = [0.0 for _ in self.targets]
            acc_grad_z = np.zeros(self.dim, dtype=np.float64)
            for d_loss, t_losses, _, _, _, grad_s in seed_results:
                acc_data += d_loss
                for i, tl in enumerate(t_losses):
                    acc_target_losses[i] += tl
                if compute_grad and grad_s is not None:
                    acc_grad_z += grad_s

            _, _, last_outputs, last_finals, last_adj, _ = seed_results[-1]

            inv_n = 1.0 / float(n_seeds)
            data_loss = acc_data * inv_n
            target_losses = [tl * inv_n for tl in acc_target_losses]
            acc_grad_z *= inv_n

        prior_loss, grad_prior_theta = self._eval_priors(theta)
        grad_z = (
            acc_grad_z + self.layout.pullback_theta_grad(grad_prior_theta, unpacked)
            if compute_grad
            else np.zeros(0, dtype=np.float64)
        )
        if compute_grad and self._frozen_indices:
            for idx in self._frozen_indices:
                grad_z[idx] = 0.0

        return FitEvalResult(
            loss=float(data_loss + prior_loss),
            grad_z=np.ascontiguousarray(grad_z, dtype=np.float64),
            theta=theta,
            data_loss=float(data_loss),
            prior_loss=float(prior_loss),
            target_losses=target_losses,
            outputs=last_outputs,
            final_states=last_finals,
            adjoint_result=last_adj,
        )

    def loss_and_grad(self, z: Union[np.ndarray, Mapping[str, Any]]) -> Tuple[float, np.ndarray]:
        ev = self.evaluate(z, compute_grad=True)
        return ev.loss, ev.grad_z

    def predict(
        self, z: Optional[Union[np.ndarray, Mapping[str, Any]]] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Run forward simulation only and return monitor outputs without target/prior evaluation."""
        z_arr = self._coerce_z_arg(z)
        unpacked = self.layout.unpack(z_arr)
        seed_list = self.seeds if (self.seeds is not None and len(self.seeds) > 0) else [None]
        net_s, plan_s = self._seed_compiled_net(seed_list[-1])
        cfg = self._build_config(unpacked, compute_grad=False)
        runner = _ir.AdjointRunner(net_s, plan_s, cfg)
        fwd = runner.forward()
        return list(fwd.outputs)

    def params_dict(self, z: Union[np.ndarray, Mapping[str, Any]]) -> Dict[str, np.ndarray]:
        unpacked = self.layout.unpack(self._coerce_z_arg(z))
        return self.layout.params_dict(unpacked["theta"])

    def available_params(self, *, for_shooting: bool = False):
        """Return a pretty-printable :class:`FitParamsCatalog` for this problem."""
        from .params import available_fit_params

        return available_fit_params(self, for_shooting=for_shooting)

    def _sweep_param_table(
        self,
        sweep_result: Any,
        param_grid: Optional[Mapping[str, Sequence[float]]],
    ) -> Optional[Tuple[List[str], np.ndarray]]:
        if param_grid is not None:
            keys = [str(k) for k in param_grid.keys()]
            cols = [np.asarray(v, dtype=np.float64).ravel() for v in param_grid.values()]
            if not keys:
                return None
            n_rows = int(cols[0].size)
            for k, col in zip(keys, cols):
                if col.size != n_rows:
                    raise ValueError(
                        f"param_grid column {k!r} has length {col.size}, expected {n_rows}"
                    )
            table = np.column_stack(cols) if len(cols) > 1 else cols[0].reshape(-1, 1)
            return keys, table
        if (
            sweep_result is not None
            and getattr(sweep_result, "param_keys", None)
            and getattr(sweep_result, "sweep_values", None) is not None
        ):
            keys = [str(k) for k in sweep_result.param_keys]
            sv = np.asarray(sweep_result.sweep_values, dtype=np.float64)
            if sv.ndim == 1:
                sv = sv[:, None]
            return keys, sv
        return None

    def z_from_sweep(
        self,
        sweep_result: Any,
        row_idx: int = 0,
        *,
        param_grid: Optional[Mapping[str, Sequence[float]]] = None,
        clamp_bounds: bool = False,
        _clamped_params: Optional[Set[str]] = None,
    ) -> np.ndarray:
        """Convert row *row_idx* of a ``SweepResult`` / ``param_grid`` into unconstrained ``z``."""
        tbl_info = self._sweep_param_table(sweep_result, param_grid)
        if tbl_info is None:
            raise ValueError(
                "z_from_sweep requires a SweepResult with param_keys/sweep_values or explicit param_grid=..."
            )
        keys, table = tbl_info
        n_rows = int(table.shape[0])
        if row_idx < -n_rows or row_idx >= n_rows:
            raise IndexError(f"row_idx={row_idx} out of range for sweep of length {n_rows}")
        vals = table[row_idx]
        return self.layout.z_from_param_values(
            list(zip(keys, vals)),
            clamp_bounds=clamp_bounds,
            clamped_out=_clamped_params,
        )

    def _collect_sweep_traces(
        self, sweep_result: Any
    ) -> Tuple[int, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
        """Return ``(n_sweep, {mon_idx: (times_post_burn, data_5d)})`` for needed targets."""
        needed_mons = sorted({tgt.monitor_idx for tgt in self.targets})

        def _monitor_period_ticks(mi_idx: int) -> int:
            cm = self.monitor_plan.monitors[mi_idx]
            if cm.kind == _ir.MonitorKind.BalloonWindkessel:
                cad_k = max(1, int(getattr(cm, "cadence_K", 1) or 1))
                bw_d = max(1, int(getattr(cm, "bw_drive_steps", 0) or 1))
                bw_b = max(1, int(getattr(cm, "bw_bold_steps", 0) or 1))
                return cad_k * bw_d * bw_b
            return max(1, int(getattr(cm, "cadence_K", 1) or 1)) * max(
                1, int(getattr(cm, "istep", 1) or 1)
            )

        def _validate_and_slice_burn(
            mi_idx: int, t_vec: np.ndarray, arr_5d: np.ndarray
        ) -> Tuple[np.ndarray, np.ndarray]:
            cm = self.monitor_plan.monitors[mi_idx]
            ms_spec = self.mon_specs[mi_idx]
            t_arr = np.asarray(t_vec, dtype=np.float64).ravel()
            a5 = np.asarray(arr_5d, dtype=np.float32)
            if a5.ndim != 5:
                raise ValueError(
                    f"score_sweep expected 5D sweep trace (n_sweep, T, V, S, M) for monitor {mi_idx}, "
                    f"got shape {a5.shape}"
                )
            if ms_spec.kind == _ir.MonitorKind.GlobalAverage and a5.shape[3] > 1:
                a5 = np.mean(a5, axis=3, keepdims=True, dtype=np.float32)
            exp_shape = (int(cm.n_voi), int(cm.n_space), int(cm.n_out_modes))
            if a5.shape[2:] != exp_shape:
                raise ValueError(
                    f"score_sweep trace shape mismatch for monitor {mi_idx} ({ms_spec.kind}): "
                    f"got per-sample shape {a5.shape[2:]}, expected {exp_shape}"
                )
            if self.burn_in_steps > 0 and a5.shape[1] > 0:
                n_em = int(a5.shape[1])
                pticks = _monitor_period_ticks(mi_idx)
                close_steps = np.arange(1, n_em + 1, dtype=np.int64) * int(pticks)
                if getattr(cm, "flush_partial_tail", False) and self.n_steps > 0:
                    close_steps = np.minimum(close_steps, int(self.n_steps))
                mask = close_steps > int(self.burn_in_steps)
                if t_arr.size == n_em:
                    t_arr = t_arr[mask]
                a5 = a5[:, mask, ...]
            return t_arr, a5

        traces: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if hasattr(sweep_result, "monitor_outputs"):
            mon_outs = list(sweep_result.monitor_outputs)
            n_sw_raw = int(getattr(sweep_result, "n_sweep", 0))
            n_comp = int(getattr(sweep_result, "n_completed", n_sw_raw))
            n_sw = min(n_sw_raw, n_comp) if hasattr(sweep_result, "n_sweep") else n_comp
            if n_sw <= 0:
                return 0, traces
            for mi in needed_mons:
                if mi >= len(mon_outs):
                    raise ValueError(
                        f"SweepResult has {len(mon_outs)} monitor output(s); missing monitor_idx={mi}"
                    )
                t_m, d_m = mon_outs[mi]
                d_arr = np.asarray(d_m, dtype=np.float32)
                if d_arr.shape[0] == 0:
                    raise ValueError(
                        f"score_sweep requires retained monitor traces (retain_traces=True) for monitor {mi}"
                    )
                traces[mi] = _validate_and_slice_burn(mi, t_m, d_arr)
            return n_sw, traces

        # mosaic_common.SweepResult
        if not hasattr(sweep_result, "sweep_values"):
            raise TypeError(
                f"Expected SweepResult from nb.sweep / run_ir_sweep, got {type(sweep_result).__name__}"
            )
        sv = np.asarray(sweep_result.sweep_values)
        n_sw = int(sv.shape[0]) if sv.ndim >= 1 else 1
        for mi in needed_mons:
            ms = self.mon_specs[mi]
            sname = (
                self.net_spec.subnets[ms.subnet_idx].name
                if 0 <= int(ms.subnet_idx) < len(self.net_spec.subnets)
                else None
            )
            t_vec = None
            data_5d = None
            is_local = ms.scope == _ir.MonitorScope.Local
            if ms.kind in (
                _ir.MonitorKind.TemporalAverage,
                _ir.MonitorKind.GlobalAverage,
                _ir.MonitorKind.SpatialAverage,
            ):
                t_vec = getattr(sweep_result, "times", None)
                if not is_local:
                    data_5d = getattr(sweep_result, "merged_tavg", None)
                    tavg_dict = getattr(sweep_result, "tavg", {}) or {}
                    if data_5d is None and len(tavg_dict) == 1 and len(self.net_spec.subnets) == 1:
                        data_5d = next(iter(tavg_dict.values()))
                    elif (
                        data_5d is None
                        and ms.kind == _ir.MonitorKind.GlobalAverage
                        and len(tavg_dict) == len(self.net_spec.subnets)
                        and all(sn.name in tavg_dict for sn in self.net_spec.subnets)
                    ):
                        arrs = [np.asarray(tavg_dict[sn.name], dtype=np.float32) for sn in self.net_spec.subnets]
                        if all(a.shape[:3] == arrs[0].shape[:3] and a.shape[4:] == arrs[0].shape[4:] for a in arrs):
                            data_5d = np.concatenate(arrs, axis=3)
                elif sname is not None:
                    data_5d = (getattr(sweep_result, "tavg", {}) or {}).get(sname)
            elif ms.kind in (_ir.MonitorKind.Raw, _ir.MonitorKind.SubSample):
                raw_dict = getattr(sweep_result, "raw", None) or {}
                raw_tmap = getattr(sweep_result, "raw_times_by_subnet", None) or {}
                if not is_local:
                    if "global" in raw_dict:
                        data_5d = raw_dict["global"]
                        t_vec = raw_tmap.get("global", getattr(sweep_result, "raw_times", None))
                    elif len(raw_dict) == 1 and len(self.net_spec.subnets) == 1:
                        only_k = next(iter(raw_dict.keys()))
                        data_5d = raw_dict[only_k]
                        t_vec = raw_tmap.get(only_k, getattr(sweep_result, "raw_times", None))
                    elif (
                        len(raw_dict) >= len(self.net_spec.subnets)
                        and all(sn.name in raw_dict for sn in self.net_spec.subnets)
                    ):
                        arrs = [np.asarray(raw_dict[sn.name], dtype=np.float32) for sn in self.net_spec.subnets]
                        if all(a.shape[:3] == arrs[0].shape[:3] and a.shape[4:] == arrs[0].shape[4:] for a in arrs):
                            data_5d = np.concatenate(arrs, axis=3)
                            t_vec = raw_tmap.get(
                                self.net_spec.subnets[0].name,
                                getattr(sweep_result, "raw_times", None),
                            )
                elif sname is not None and sname in raw_dict:
                    data_5d = raw_dict[sname]
                    t_vec = raw_tmap.get(sname, getattr(sweep_result, "raw_times", None))
            elif ms.kind in (_ir.MonitorKind.Bold, _ir.MonitorKind.BoldRegionROI):
                bold_dict = getattr(sweep_result, "bold", None) or {}
                t_vec = getattr(sweep_result, "times", None)
                if not is_local and "global" in bold_dict:
                    data_5d = bold_dict["global"]
                elif not is_local and len(bold_dict) == 1 and len(self.net_spec.subnets) == 1:
                    data_5d = next(iter(bold_dict.values()))
                elif is_local and sname is not None:
                    data_5d = bold_dict.get(sname)
            elif ms.kind == _ir.MonitorKind.BalloonWindkessel:
                if not is_local and getattr(sweep_result, "bw_global", None) is not None:
                    t_vec, data_5d = sweep_result.bw_global
                elif is_local and sname is not None and sname in (getattr(sweep_result, "bw_local", None) or {}):
                    t_vec, data_5d = sweep_result.bw_local[sname]

            if data_5d is None or np.asarray(data_5d).shape[0] == 0:
                raise ValueError(
                    f"score_sweep could not extract retained sweep traces for monitor {mi} ({ms.kind}); "
                    "run nb.sweep with matching monitors and retain_traces=True, or use run_ir_sweep(..., retain_traces=True)."
                )
            if t_vec is None:
                n_em = int(np.asarray(data_5d).shape[1])
                t_vec = np.arange(1, n_em + 1, dtype=np.float64) * float(self.dt0)
            traces[mi] = _validate_and_slice_burn(mi, t_vec, np.asarray(data_5d))
        return n_sw, traces

    def score_sweep(
        self,
        sweep_result: Any,
        *,
        param_grid: Optional[Mapping[str, Sequence[float]]] = None,
        include_priors: bool = True,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evaluate ``FitProblem`` targets (and optional priors) across every row of a sweep."""
        tbl_info = self._sweep_param_table(sweep_result, param_grid)
        if isinstance(sweep_result, _ir.SweepResult) and self._all_cpp_targets():
            n_sw_raw = int(getattr(sweep_result, "n_sweep", 0))
            n_comp = int(getattr(sweep_result, "n_completed", n_sw_raw))
            n_sw = min(n_sw_raw, n_comp)
            if n_sw <= 0:
                raise ValueError("score_sweep received an empty sweep (n_sweep=0)")
            if include_priors and self.priors and tbl_info is None:
                raise ValueError(
                    "score_sweep(..., include_priors=True) with priors requires param_keys on SweepResult or explicit param_grid=..."
                )
            cpp_targets = self._build_cpp_target_specs()
            sw_score = _fit.score_targets_on_sweep(
                sweep_result,
                cpp_targets,
                plan=self.monitor_plan,
                burn_in_steps=self.burn_in_steps,
                n_steps=self.n_steps,
            )
            n_sw = int(sw_score.n_sweep)
            data_losses = np.asarray(sw_score.data_losses, dtype=np.float64).copy()
        else:
            n_sw, traces = self._collect_sweep_traces(sweep_result)
            if n_sw <= 0:
                raise ValueError("score_sweep received an empty sweep (n_sweep=0)")
            if include_priors and self.priors and tbl_info is None:
                raise ValueError(
                    "score_sweep(..., include_priors=True) with priors requires param_keys on SweepResult or explicit param_grid=..."
                )
            had_nf_raw = getattr(sweep_result, "had_non_finite", None)
            had_nf = np.asarray(had_nf_raw).ravel() if had_nf_raw is not None else None
            empty_t = np.zeros((0,), dtype=np.float64)
            empty_d = np.zeros((0, 1, 1, 1), dtype=np.float32)
            data_losses = np.empty(n_sw, dtype=np.float64)
            for ri in range(n_sw):
                if had_nf is not None and ri < had_nf.size and bool(had_nf[ri]):
                    data_losses[ri] = np.inf
                    continue
                outputs_row: List[Tuple[np.ndarray, np.ndarray]] = []
                for mi in range(len(self.mon_specs)):
                    if mi in traces:
                        t_m, a5_m = traces[mi]
                        outputs_row.append((t_m, np.ascontiguousarray(a5_m[ri], dtype=np.float32)))
                    else:
                        outputs_row.append((empty_t, empty_d))
                d_loss, _, _ = self._eval_targets(outputs_row, compute_grad=False)
                data_losses[ri] = float(d_loss)

        prior_losses = np.zeros(n_sw, dtype=np.float64)
        z_rows: Optional[List[np.ndarray]] = [] if tbl_info is not None else None
        clamped_params: Set[str] = set()
        if z_rows is not None:
            for ri in range(n_sw):
                z_r = self.z_from_sweep(
                    sweep_result,
                    ri,
                    param_grid=param_grid,
                    clamp_bounds=True,
                    _clamped_params=clamped_params,
                )
                z_rows.append(z_r)
                if include_priors and self.priors:
                    unp_r = self.layout.unpack(z_r)
                    p_loss, _ = self._eval_priors(unp_r["theta"])
                    prior_losses[ri] = float(p_loss)

        if clamped_params:
            warnings.warn(
                f"score_sweep clamped out-of-bounds sweep values into bijector interior for "
                f"parameters {sorted(clamped_params)}; call prob.z_from_sweep(..., clamp_bounds=False) "
                "for strict bounds errors.",
                UserWarning,
                stacklevel=2,
            )

        losses = data_losses + prior_losses
        sort_key = np.where(np.isfinite(losses), losses, np.inf)
        ranking = np.argsort(sort_key, kind="stable")
        best_index = int(ranking[0])
        k_top = max(1, min(n_sw, int(top_k) if top_k is not None else 1))
        top_z = [z_rows[int(idx)].copy() for idx in ranking[:k_top]] if z_rows is not None else []
        return {
            "losses": losses,
            "data_losses": data_losses,
            "prior_losses": prior_losses,
            "ranking": ranking,
            "best_index": best_index,
            "best_loss": float(losses[best_index]),
            "best_z": top_z[0] if top_z else None,
            "top_z": top_z,
        }

    def z_from_prior_samples(
        self,
        prior: Any,
        samples: np.ndarray,
        *,
        clamp_bounds: bool = True,
    ) -> np.ndarray:
        """Convert 1D ``(D,)`` or 2D ``(K, D)`` samples in *prior* support space into unconstrained ``z``."""
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim == 1:
            arr2 = arr.reshape(1, -1)
            was_1d = True
        elif arr.ndim == 2:
            arr2 = arr
            was_1d = False
        else:
            raise ValueError(
                f"z_from_prior_samples expected 1D or 2D samples array, got shape {arr.shape}."
            )
        pnames = [str(n) for n in prior.names]
        if int(arr2.shape[1]) != len(pnames):
            raise ValueError(
                f"Sample column count ({arr2.shape[1]}) must match prior.dim ({len(pnames)})."
            )
        phys_2d = np.asarray(prior.apply_transform_batch(arr2), dtype=np.float64)
        z_rows = np.empty((int(arr2.shape[0]), self.dim), dtype=np.float64)
        clamped_params: Set[str] = set()
        for r_i in range(int(arr2.shape[0])):
            z_rows[r_i] = self.layout.z_from_param_values(
                list(zip(pnames, phys_2d[r_i])),
                clamp_bounds=clamp_bounds,
                clamped_out=clamped_params,
            )
        if clamped_params:
            warnings.warn(
                f"z_from_prior_samples clamped boundary values into bijector interior for "
                f"parameters {sorted(clamped_params)}.",
                UserWarning,
                stacklevel=2,
            )
        return z_rows[0] if was_1d else z_rows

    def prior_samples_from_z(
        self,
        prior: Any,
        z: np.ndarray,
    ) -> np.ndarray:
        """Convert unconstrained ``z`` (``(dim,)`` or ``(K, dim)``) into *prior* support space."""
        from .inference_bridge import _invert_prior_transform_1d

        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim == 1:
            z2 = z_arr.reshape(1, -1)
            was_1d = True
        elif z_arr.ndim == 2:
            z2 = z_arr
            was_1d = False
        else:
            raise ValueError(
                f"prior_samples_from_z expected 1D or 2D z array, got shape {z_arr.shape}."
            )
        if int(z2.shape[1]) != self.dim:
            raise ValueError(
                f"Unconstrained vector width ({z2.shape[1]}) must match FitProblem.dim ({self.dim})."
            )

        pnames = [str(n) for n in prior.names]
        transforms = [str(t) for t in prior.transforms]
        matched_slots = []
        for pname in pnames:
            sl = self.layout.find_slot(pname)
            if sl is None:
                raise ValueError(f"Prior parameter {pname!r} not found in FitProblem layout.")
            if (sl.z_stop - sl.z_start) != 1:
                raise ValueError(
                    f"Prior parameter {pname!r} maps to non-scalar FitParameter slot of size {sl.z_stop - sl.z_start}."
                )
            matched_slots.append(sl)

        out = np.empty((int(z2.shape[0]), len(pnames)), dtype=np.float64)
        for r_i in range(int(z2.shape[0])):
            th = self.layout.unpack(z2[r_i])["theta"]
            for d_i, (sl, tk) in enumerate(zip(matched_slots, transforms)):
                phys_val = np.array([float(th[sl.z_start])], dtype=np.float64)
                out[r_i, d_i] = float(_invert_prior_transform_1d(tk, phys_val)[0])
        return out[0] if was_1d else out

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        burn_in_ms = float(self.burn_in_steps) * float(self.dt0)
        details: Dict[str, Any] = {
            "n_steps": self.n_steps,
            "dt0": f"{format_value(self.dt0)} ms",
            "dim(z)": self.dim,
            "burn_in": f"{self.burn_in_steps} steps ({format_value(burn_in_ms)} ms)",
        }
        if self.segment_length:
            details["segment_length"] = self.segment_length
        if self.seeds is not None:
            details["seeds"] = format_value(self.seeds)
        if self._frozen_indices:
            details["frozen_indices"] = len(self._frozen_indices)

        subtitle = f"dim(z)={self.dim}, {self.n_steps} steps, dt={format_value(self.dt0)} ms"

        bottom_items: List[Any] = [self.layout]
        if self.targets:
            bottom_items.append(
                VisualBlock(
                    "serial",
                    self.targets,
                    title=f"Targets ({len(self.targets)})",
                    status="neutral",
                    dash_wrapped=True,
                )
            )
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
        if self.source is not None:
            serial_children.append(self.source)
        if bottom_items:
            serial_children.append(
                VisualBlock("parallel", bottom_items, dash_wrapped=False)
            )

        return VisualBlock(
            "serial",
            serial_children,
            title="FitProblem",
            subtitles=subtitle,
            details=details,
            status=("ready", "Compiled"),
            dash_wrapped=True,
        )


def simulate(
    model_or_sim: Any,
    *,
    monitors: Optional[Sequence[Any]] = None,
    subnet_monitors: Optional[Mapping[str, Sequence[Any]]] = None,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    nstep: Optional[int] = None,
    burn_in: float = 0.0,
    burn_in_steps: Optional[int] = None,
    initial_states: Optional[Sequence[np.ndarray]] = None,
    params: Optional[Union[Mapping[str, Any], Sequence[FitParameter]]] = None,
    seed: Optional[int] = None,
    seeds: Optional[Sequence[int]] = None,
    rng_mode: Optional[str] = None,
    cubic_delays: bool = False,
    profile: Optional[Any] = None,
    coupling_schedule: Optional[Any] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Run a single C++ IR forward pass directly without dummy FitProblem boilerplate."""
    param_map: Optional[Mapping[str, Any]] = None
    if params is None:
        fit_params: List[FitParameter] = []
    elif isinstance(params, Mapping):
        param_map = params
        if _is_classic_simulator(model_or_sim):
            subnet_names = {"classic"}
            proj_names = {"connectivity", "coupling"}
            single_model_parms = set(
                getattr(model_or_sim.model, "global_parameter_names", ())
            ) | set(getattr(model_or_sim.model, "spatial_parameter_names", ()))
        elif _is_mosaic_simulator(model_or_sim) or hasattr(model_or_sim, "subnets"):
            net_obj = (
                model_or_sim.nets
                if _is_mosaic_simulator(model_or_sim)
                else model_or_sim
            )
            subnets = list(getattr(net_obj, "subnets", ()))
            subnet_names = {sn.name for sn in subnets}
            proj_names = {"coupling"}
            for pr in getattr(net_obj, "projections", ()):
                pname = getattr(pr, "name", None)
                if (
                    not pname
                    and getattr(pr, "source", None) is not None
                    and getattr(pr, "target", None) is not None
                ):
                    pname = f"{pr.source.name}_to_{pr.target.name}"
                if pname:
                    proj_names.add(str(pname))
            for sn in subnets:
                for pr in getattr(sn, "projections", ()):
                    pname = getattr(pr, "name", None)
                    if pname:
                        proj_names.add(str(pname))
            single_model_parms = (
                set(getattr(subnets[0].model, "global_parameter_names", ()))
                | set(getattr(subnets[0].model, "spatial_parameter_names", ()))
                if len(subnets) == 1
                else set()
            )
        else:
            subnet_names = set()
            proj_names = {"coupling"}
            single_model_parms = set(
                getattr(model_or_sim, "global_parameter_names", ())
            ) | set(getattr(model_or_sim, "spatial_parameter_names", ()))

        fit_params = []
        for k, v in params.items():
            key_s = str(k)
            arr_v = np.asarray(v)
            is_model_per_node = False
            if arr_v.ndim == 1 and arr_v.size > 1:
                if key_s in single_model_parms:
                    is_model_per_node = True
                else:
                    m_key = re.match(r"^([^.\[\]]+)\.([A-Za-z_0-9:]+)$", key_s)
                    if m_key:
                        head_k, attr_k = m_key.group(1), m_key.group(2)
                        if (
                            (head_k == "model" or head_k in subnet_names)
                            and head_k not in proj_names
                            and head_k not in ("x0", "mon")
                            and attr_k
                            not in ("weights", "lengths", "cv", "scale", "gain", "hrf", "bw")
                            and not attr_k.startswith("stim")
                        ):
                            is_model_per_node = True
            fit_params.append(FitParameter(key_s, initial=v, per_node=is_model_per_node))
    else:
        fit_params = [FitParameter(str(p)) if isinstance(p, str) else p for p in params]

    prob = FitProblem(
        model_or_sim,
        targets=[],
        params=fit_params,
        monitors=monitors,
        subnet_monitors=subnet_monitors,
        simulation_length=simulation_length,
        n_steps=n_steps,
        nstep=nstep,
        burn_in=burn_in,
        burn_in_steps=burn_in_steps,
        initial_states=initial_states,
        rng_mode=rng_mode,
        seed=seed,
        seeds=seeds,
        profile=profile,
        coupling_schedule=coupling_schedule,
        _allow_empty=True,
    )
    if cubic_delays:
        updated_projs = []
        for pr in prob.net_spec.projections:
            pr.delay_interp = _ir.DelayInterp.CubicHermite
            updated_projs.append(pr)
        prob.net_spec.projections = updated_projs
        prob.compiled_net = _ir.compile_network(prob.net_spec)
        prob.monitor_plan = _ir.plan_monitors(prob.compiled_net, prob.mon_specs)
        prob._base_net_spec = _clone_network_spec(prob.net_spec)
        prob._seed_cache.clear()
        prob._cpp_posterior_cache.clear()
    return prob.predict(param_map)


def make_eeg_monitor(
    gain: np.ndarray,
    *,
    period: float = 1.0,
    labels: Optional[Sequence[str]] = None,
    locations: Optional[np.ndarray] = None,
    reference: Optional[str] = "average",
    obsnoise: Optional[Any] = None,
    region_mapping: Optional[Any] = None,
):
    """Build a configured :class:`tvb.simulator.monitors.EEG` from a leadfield matrix."""
    from tvb.datatypes import projections, sensors
    from tvb.simulator import monitors

    gain_arr = np.asarray(gain, dtype=np.float64)
    if gain_arr.ndim != 2 or gain_arr.shape[0] <= 0 or gain_arr.shape[1] <= 0:
        raise ValueError(
            f"gain must be a non-empty 2D (n_sensors, n_regions) array, got shape {gain_arr.shape}"
        )
    if not np.all(np.isfinite(gain_arr)):
        raise ValueError("gain contains non-finite values")
    n_sens = int(gain_arr.shape[0])
    eff_labels = (
        np.array([f"E{i + 1}" for i in range(n_sens)])
        if labels is None
        else np.asarray(labels)
    )
    if eff_labels.shape != (n_sens,):
        raise ValueError(
            f"labels must have shape ({n_sens},), got {eff_labels.shape}"
        )
    if locations is None:
        idx = np.arange(n_sens, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx / float(n_sens))
        theta = np.pi * (1.0 + math.sqrt(5.0)) * idx
        r_mm = 85.0
        eff_locs = np.column_stack(
            [
                r_mm * np.sin(phi) * np.cos(theta),
                r_mm * np.sin(phi) * np.sin(theta),
                r_mm * np.cos(phi),
            ]
        )
    else:
        eff_locs = np.asarray(locations, dtype=np.float64)
    if eff_locs.shape != (n_sens, 3) or not np.all(np.isfinite(eff_locs)):
        raise ValueError(
            f"locations must be finite with shape ({n_sens}, 3), got shape {eff_locs.shape}"
        )
    sens = sensors.SensorsEEG(labels=eff_labels, locations=eff_locs)
    proj = projections.ProjectionSurfaceEEG(projection_data=gain_arr.copy())
    mon_kwargs: Dict[str, Any] = dict(
        period=float(period),
        sensors=sens,
        reference=reference,
        projection=proj,
        obsnoise=obsnoise,
    )
    if region_mapping is None:
        from tvb.datatypes.region_mapping import RegionMapping

        rm = RegionMapping()
        rm.array_data = np.arange(gain_arr.shape[1], dtype=np.int32)
        mon_kwargs["region_mapping"] = rm
    else:
        mon_kwargs["region_mapping"] = region_mapping
    mon = monitors.EEG(**mon_kwargs)
    mon.gain = gain_arr.copy()
    mon._preserve_explicit_gain = True
    mon.configure()
    return mon
