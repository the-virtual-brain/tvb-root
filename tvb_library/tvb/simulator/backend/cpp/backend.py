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
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""C++ backend for the Mosaic Simulator.

Lowers the Python/NumPy mosaic implementation into tight, SIMD-enabled C++
with the simulation control flow in C++ (no monolithic static codegen).
Python keeps control of the simulation; data arrays stay in NumPy float32.
"""

from __future__ import annotations

import copy
import dataclasses
import sys
import weakref
from typing import Any, List, Optional, Sequence

import numpy as np

from . import _cpp
from . import _backend_models
from . import _backend_monitors
from . import expr_compiler
from ._backend_models import (
    TVB_MODEL_TABLE,
    _BUILTIN_TABLE,
    _CPP_CFUN_PARAM_ATTRS,
    _GENERIC_BASE,
    _MODEL_CRBL_RUNTIME,
    _MODEL_IDS,
    _MODEL_PARM_NAMES,
    _MODEL_ZERLAUT_BASE,
    _MODEL_ZERLAUT_POLY,
    _STRUCTURAL_MODEL_SWEEP_PARAMS,
    _build_tvb_model_table,
)
from ._backend_monitors import (
    _BALLOON_WINDKESSEL_NOMINAL,
    _BALLOON_WINDKESSEL_NOMINAL_FALLBACK,
    _RECORDER_SLOT_BASE,
    _REGIONAL_PROJECTION_MONITORS,
    _checked_voi_list,
    _complete_window_istep,
    _extract_voi_term_names,
    _is_stock_v2_monitor,
    _projection_companion_identity,
    _validate_regional_projection,
    _validate_spatial_mean_complete,
)
from tvb.simulator.backend.mosaic_common import (
    SweepResult,
    _CFUN_PARAM_ATTRS,
    _cfun_type,
    _apply_monitors,
    _aggregate_raw_outputs,
    _can_merge_subnets,
    _compute_chunk_size,
    _copy_monitor_states,
    _resolve_named_params,
    _validate_host_monitor_snapshot_compat,
)
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.monitors import BalloonWindkessel, EEG, MEG, iEEG, _reject_balloon_windkessel_sweep
from tvb.simulator.integrators import (
    HeunDeterministic,
    EulerDeterministic,
    HeunStochastic,
    EulerStochastic,
)

__all__ = [
    "CppBackend",
    "CompiledCppSim",
    "NetworkAnalysis",
    "SubnetworkInfo",
    "ProjectionInfo",
    "SweepResult",
    "TVB_MODEL_TABLE",
    "_build_tvb_model_table",
    "_builtin_model_table",
]


def _squeeze_lane(a):
    """Drop a trailing singleton SIMD-lane dim (keep 3-dim states)."""
    if a.ndim == 4 and a.shape[-1] == 1:
        return a[..., 0]
    return a


def _builtin_model_table():
    """Return the build-time generic model metadata table from ``_cpp``."""
    return _backend_models._builtin_model_table()


@dataclasses.dataclass
class ProjectionInfo:
    name: str = ""
    lookup: str = ""
    is_inter: bool = False
    src_sn: int = 0
    tgt_sn: int = 0
    w: np.ndarray = None
    idx: np.ndarray = None
    ptr: np.ndarray = None
    idelays: np.ndarray = None
    horizon: int = 1
    cfun_id: int = 0
    src_cvar: int = 0
    src_cvars_list: list = dataclasses.field(default_factory=lambda: [0])
    n_src_cvars: int = 1
    tgt_cvar: int = 0
    n_cfun_parm: int = 0
    scale: float = 1.0
    ts: float = 1.0
    tgt_state_cvar: int = 0
    cfun_params: np.ndarray = None
    cfun_use_classic: bool = False
    mode_map: np.ndarray = None
    target_scales: np.ndarray = None
    target_cvars_list: list = dataclasses.field(default_factory=lambda: None)

    @property
    def n_tgt_nodes(self):
        return int(self.ptr.shape[0] - 1) if self.ptr is not None else 0


@dataclasses.dataclass
class SubnetworkInfo:
    name: str = ""
    n_nodes: int = 0
    n_svar: int = 0
    n_parm: int = 0
    n_cvar: int = 0
    model_id: int = 0
    model_name: str = ""
    model: object = None
    params: np.ndarray = None
    voi: list = dataclasses.field(default_factory=list)
    dt: float = 0.0
    k: int = 1  # steps per master tick: dt == k * dt0 (multi-dt)
    horizon: int = 1
    n_modes: int = 1
    is_stochastic: bool = False
    noise_nsig: np.ndarray = None
    noise_seed: int = 0
    noise_ntau: float = 0.0
    stimuli: list = dataclasses.field(default_factory=list)
    node_indices: np.ndarray = None

    @property
    def has_stimulus(self):
        return bool(self.stimuli)
    parm_index: dict = dataclasses.field(default_factory=dict)
    integ_id: int = 1
    sv_lo: Optional[np.ndarray] = None
    sv_hi: Optional[np.ndarray] = None
    clamp_indices: Optional[np.ndarray] = None
    clamp_values: Optional[np.ndarray] = None
    runtime_library: Optional[Any] = None  # deprecated legacy slot


@dataclasses.dataclass
class NetworkAnalysis:
    subnets: list = dataclasses.field(default_factory=list)
    projections: list = dataclasses.field(default_factory=list)
    dt: float = 0.0

    @property
    def all_projections(self) -> List[ProjectionInfo]:
        return list(self.projections)

    @property
    def subnetworks(self):
        return self.subnets


def _network_has_discrete_stim(network_set) -> bool:
    """True if any subnetwork carries a stimulus that requires discrete temporal arrays."""
    from . import ir_adapters as _ir_adapters

    for sn in network_set.subnets:
        for st in (getattr(sn, "stimuli", None) or ()):
            pat = getattr(st, "stimulus", None)
            temp = getattr(pat, "temporal", None) if pat is not None else None
            if not _ir_adapters._is_stock_analytic_temporal_equation(temp):
                return True
    return False


def _extract_subnet_noise_analysis(sn, csn) -> tuple:
    is_stoch = isinstance(sn.scheme, (HeunStochastic, EulerStochastic))
    if not is_stoch:
        return False, None, 0, 0.0
    nz = getattr(sn.scheme, "noise", None)
    if nz is None:
        return True, None, 0, 0.0
    nsig = np.asarray(nz.nsig, dtype=np.float64).ravel()
    if nsig.size == 1:
        nsig = np.full(int(csn.n_svar), float(nsig[0]))
    seed = int(getattr(nz, "noise_seed", 0) or 0)
    ntau = float(getattr(nz, "ntau", 0.0) or 0.0)
    return True, nsig, seed, ntau


def _build_subnet_analysis_info(sn, sn_spec, csn, ir) -> SubnetworkInfo:
    """Build one ``SubnetworkInfo`` entry from lowered subnet metadata."""
    voi_flat = []
    for vt in sn_spec.voi_specs:
        kind = 0 if vt.op == ir.VoiOp.Select else (2 if vt.op == ir.VoiOp.Sum else 1)
        voi_flat.extend([kind, int(vt.a), int(vt.b)])
    is_stoch, nsig, seed, ntau = _extract_subnet_noise_analysis(sn, csn)
    integ_id = 1 if isinstance(sn.scheme, (HeunDeterministic, HeunStochastic)) else 0
    raw_idx = getattr(sn, "node_indices", None)
    if raw_idx is None:
        node_idx = None
    else:
        arr_idx = np.asarray(raw_idx)
        node_idx = arr_idx.astype(np.int64, copy=False) if arr_idx.dtype.kind in "iu" else arr_idx
    return SubnetworkInfo(
        name=str(csn.name),
        n_nodes=int(csn.n_nodes),
        n_svar=int(csn.n_svar),
        n_parm=int(csn.n_parm),
        n_cvar=int(csn.n_cvar),
        model_id=int(csn.model_id),
        model_name=str(csn.model_name),
        model=sn.model,
        voi=voi_flat,
        dt=float(csn.dt),
        k=int(csn.K),
        horizon=int(csn.horizon),
        n_modes=int(csn.n_modes),
        is_stochastic=is_stoch,
        noise_nsig=nsig,
        noise_seed=seed,
        noise_ntau=ntau,
        stimuli=list(getattr(sn, "stimuli", None) or ()),
        node_indices=node_idx,
        integ_id=integ_id,
    )


def _build_lightweight_analysis(
    network_set: NetworkSet, net_spec, compiled_net
) -> NetworkAnalysis:
    """Build a lightweight ``NetworkAnalysis`` view directly from v2 ``CompiledNetwork``."""
    ir = _cpp.ir
    subnets_out = [
        _build_subnet_analysis_info(sn, sn_spec, csn, ir)
        for sn, sn_spec, csn in zip(network_set.subnets, net_spec.subnets, compiled_net.subnets)
    ]
    return NetworkAnalysis(
        subnets=subnets_out,
        projections=[],
        dt=float(compiled_net.dt0),
    )


class CompiledCppSim:
    """A compiled v2 IR simulation for a NetworkSet; run without re-building."""

    def __init__(
        self,
        backend,
        network_set: NetworkSet,
        net_spec,
        compiled_net,
        width: int = 1,
    ):
        self._backend = backend
        self._network_set = network_set
        self.network_set = network_set
        self._width = int(width)
        self.width = int(width)
        self._enable_kernel_monitors_override = None

        self._net_spec = net_spec
        self._compiled_net = compiled_net
        self.compiled_net = compiled_net
        self._dt0 = float(compiled_net.dt0)
        self.dt0 = self._dt0
        self.subnets = list(compiled_net.subnets)

        self._subnet_names = [str(csn.name) for csn in compiled_net.subnets]
        self._K_list = [int(csn.K) for csn in compiled_net.subnets]
        self._n_svar_list = [int(csn.n_svar) for csn in compiled_net.subnets]
        self._n_nodes_list = [int(csn.n_nodes) for csn in compiled_net.subnets]
        self._n_modes_list = [int(csn.n_modes) for csn in compiled_net.subnets]
        self._n_voi_list = [int(csn.n_voi) for csn in compiled_net.subnets]
        self._n_cvar_list = [int(csn.n_cvar) for csn in compiled_net.subnets]
        self._custom_libs = [
            csn.custom_kernel
            for csn in compiled_net.subnets
            if csn.custom_kernel is not None
        ]
        self._voi_specs = [list(sn_s.voi_specs) for sn_s in net_spec.subnets]
        self._voi_term_names = [
            _extract_voi_term_names(sn.model, vs)
            for sn, vs in zip(network_set.subnets, self._voi_specs)
        ]

        from tvb.simulator import integrators as tvb_integ
        self._has_stochastic = any(
            isinstance(sn.scheme, tvb_integ.IntegratorStochastic)
            for sn in network_set.subnets
        )
        self._has_discrete_stim = _network_has_discrete_stim(network_set)
        self._compiled_nets = {("numpy", 0, None, False): (net_spec, compiled_net)}
        self._session = None

        self._analysis = _build_lightweight_analysis(network_set, net_spec, compiled_net)
        self._bold_states = None
        self._cached_key = None
        self._cached_plan = None
        self._cached_runner = None
        self._cached_bold_slots = ()
        self._cached_bold_mon_refs = {}
        self._last_runner = None

    @property
    def enable_kernel_monitors(self) -> bool:
        if self._enable_kernel_monitors_override is not None:
            return bool(self._enable_kernel_monitors_override)
        return bool(getattr(self._backend, "enable_kernel_monitors", True))

    @enable_kernel_monitors.setter
    def enable_kernel_monitors(self, value: bool) -> None:
        self._enable_kernel_monitors_override = bool(value)

    def warmup(self) -> float:
        return 0.0  # no JIT: nothing to warm up

    def _find_cached_compiled_net(
        self, eff_rng: str, eff_steps: int, eff_seed: Optional[int], clear_mt_state: bool
    ):
        key = (eff_rng, eff_steps, eff_seed, clear_mt_state)
        cached = self._compiled_nets.get(key)
        if cached is not None or not self._has_discrete_stim:
            return key, cached
        for (k_rng, k_steps, k_seed, k_clear_mt), val in self._compiled_nets.items():
            if k_rng == eff_rng and k_seed == eff_seed and k_clear_mt == clear_mt_state and k_steps >= eff_steps:
                return key, val
        return key, None

    @staticmethod
    def _apply_seed_override_to_net_spec(ns_spec, eff_seed: Optional[int], clear_mt_state: bool) -> None:
        from . import ir_adapters as _ir_adapters

        if eff_seed is None and not clear_mt_state:
            return
        subnets_s = list(ns_spec.subnets)
        for sn_s in subnets_s:
            if sn_s.noise.kind == _ir_adapters._noise_kind_disabled():
                continue
            if eff_seed is not None:
                sn_s.noise.seed = int(eff_seed) & 0xFFFFFFFFFFFFFFFF
            if clear_mt_state:
                sn_s.noise.has_mt_state = False
            # B-05: Clear captured live OU _eta whenever an explicit seed is used.
            sn_s.noise.init_eta = np.empty(0, dtype=np.float64)
        ns_spec.subnets = subnets_s

    def _store_compiled_net_cache(self, key: tuple, ns_spec, c_net) -> None:
        eff_rng, eff_steps, eff_seed, clear_mt_state = key
        if self._has_discrete_stim:
            stale_keys = [
                k for k in self._compiled_nets
                if k[0] == eff_rng and k[2] == eff_seed and k[3] == clear_mt_state and k[1] < eff_steps
            ]
            for sk in stale_keys:
                self._compiled_nets.pop(sk, None)
        while len(self._compiled_nets) >= 32:
            self._compiled_nets.pop(next(iter(self._compiled_nets)), None)
        self._compiled_nets[key] = (ns_spec, c_net)

    def _get_compiled_net(
        self,
        rng_mode: str,
        total_steps: int,
        seed_override: Optional[int] = None,
    ):
        """Return ``(net_spec, compiled_net)`` for the requested RNG mode & discrete stim horizon."""
        from . import ir_adapters as _ir_adapters

        ir = _cpp.ir
        eff_rng = rng_mode if self._has_stochastic else "numpy"
        eff_steps = int(total_steps) if self._has_discrete_stim else 0
        clear_mt_state = bool(seed_override is not None and self._has_stochastic and eff_rng == "numpy")
        eff_seed = (
            int(seed_override)
            if (seed_override is not None and self._has_stochastic and eff_rng == "philox")
            else None
        )
        key, cached = self._find_cached_compiled_net(eff_rng, eff_steps, eff_seed, clear_mt_state)
        if cached is not None:
            return cached
        ns_spec, _ = _ir_adapters.lower_mosaic_network(
            self._network_set, monitors=[], profile=ir.ScientificProfile.MosaicLegacy, nstep=eff_steps, rng_mode=eff_rng,
        )
        self._apply_seed_override_to_net_spec(ns_spec, eff_seed, clear_mt_state)
        c_net = ir.compile_network(ns_spec)
        self._store_compiled_net_cache(key, ns_spec, c_net)
        return ns_spec, c_net

    def _validate_gathered_sources(self, *, strict_for_bw: bool = False) -> bool:
        """Check whether multi-subnet sources form a valid homogeneous canonical regional gather."""
        subnets = list(self._network_set.subnets)
        n_sn = len(subnets)
        if n_sn <= 1:
            return False
        raw_indices = [getattr(sn, "node_indices", None) for sn in subnets]
        if (
            any(ix is None for ix in raw_indices)
            or any(nm != 1 for nm in self._n_modes_list)
            or not self._voi_term_names[0]
            or any(vt != self._voi_term_names[0] for vt in self._voi_term_names[1:])
        ):
            if strict_for_bw:
                raise ValueError(
                    "BalloonWindkessel requires compatible regional sources and explicit node_indices"
                )
            return False

        total_nodes = sum(self._n_nodes_list)
        if total_nodes > np.iinfo(np.int32).max:
            raise ValueError(
                "C++ gathered global complete windows: node gather extent out of range"
            )
        seen = set()
        for nn, ix in zip(self._n_nodes_list, raw_indices):
            arr = np.asarray(ix)
            if (
                nn < 1
                or arr.shape != (nn,)
                or arr.dtype.kind not in "iu"
                or np.any(arr < 0)
                or np.any(arr >= total_nodes)
            ):
                raise ValueError(
                    "C++ gathered global complete windows: invalid node_indices"
                )
            seen.update(int(v) for v in arr.tolist())
        if len(seen) != total_nodes:
            raise ValueError(
                "C++ gathered global complete windows require complete, disjoint node_indices"
            )
        return True

    def _can_global_gather_layout(self) -> tuple:
        """Return ``(layout_ok, has_indices)`` for multi-subnet Global-and-slice execution."""
        subnets = list(self._network_set.subnets)
        if len(subnets) <= 1:
            return False, False
        raw_indices = [getattr(sn, "node_indices", None) for sn in subnets]
        if all(ix is None for ix in raw_indices):
            return True, False
        if any(ix is None for ix in raw_indices):
            return False, False
        total_nodes = sum(self._n_nodes_list)
        seen = set()
        for nn, ix in zip(self._n_nodes_list, raw_indices):
            arr = np.asarray(ix)
            if (
                arr.shape != (nn,)
                or arr.dtype.kind not in "iu"
                or np.any(arr < 0)
                or np.any(arr >= total_nodes)
            ):
                return False, True
            seen.update(int(v) for v in arr.tolist())
        return (len(seen) == total_nodes), True

    def _slice_global_per_subnet(self, d_global: np.ndarray, has_indices: bool) -> list:
        """Slice a Global monitor output ``(T, V, total_nodes, ...)`` back into local subnet order."""
        out = []
        if has_indices:
            for sn in self._network_set.subnets:
                idx = np.asarray(sn.node_indices, dtype=np.intp).ravel()
                out.append(np.ascontiguousarray(d_global[:, :, idx, ...]))
        else:
            off = 0
            for nn in self._n_nodes_list:
                out.append(np.ascontiguousarray(d_global[:, :, off : off + nn, ...]))
                off += nn
        return out

    def _normalize_subnet_monitors(self, subnet_monitors) -> Optional[dict]:
        """Normalize optional per-subnet Recorder monitors into ``{sn.name: [Monitor, ...]}``."""
        if subnet_monitors is None:
            return None
        local_lists = (
            subnet_monitors.values()
            if isinstance(subnet_monitors, dict)
            else subnet_monitors
        )
        if any(
            isinstance(getattr(m, "monitor", m), _REGIONAL_PROJECTION_MONITORS)
            for ms in local_lists
            for m in (ms or ())
        ):
            raise NotImplementedError(
                "C++ EEG/MEG/iEEG cannot be local or Recorder monitors"
            )
        if isinstance(subnet_monitors, dict):
            valid_names = set(self._subnet_names)
            unknown = set(subnet_monitors.keys()) - valid_names
            if unknown:
                raise ValueError(
                    f"Unknown subnetwork(s) {sorted(unknown)} in subnet_monitors; "
                    f"expected subset of {self._subnet_names}."
                )
            return {
                sname: [getattr(m, "monitor", m) for m in (subnet_monitors.get(sname) or ())]
                for sname in self._subnet_names
            }
        return {
            sname: [
                getattr(m, "monitor", m)
                for m in (subnet_monitors[si] if si < len(subnet_monitors) else ())
            ]
            for si, sname in enumerate(self._subnet_names)
        }

    @staticmethod
    def _append_planned_spec(
        state: dict, sp, *, is_bold_global: bool = False, bold_mon=None, proj_mon=None
    ) -> int:
        idx = len(state["ir_specs"])
        state["ir_specs"].append(sp)
        if is_bold_global:
            state["bold_spec_slots"].append(idx)
            if bold_mon is not None:
                state["bold_spec_monitors"][idx] = bold_mon
        if proj_mon is not None:
            state["proj_spec_monitors"][idx] = proj_mon
        return idx

    def _validate_bw_single_subnet_nodes(self, subnet) -> None:
        if self._K_list[0] != 1 or float(subnet.scheme.dt) != self._dt0:
            raise NotImplementedError("BalloonWindkessel requires one source clock")
        indices = getattr(subnet, "node_indices", None)
        if indices is None:
            return
        idx_arr = np.asarray(indices)
        n_nodes = self._n_nodes_list[0]
        bad_idx = (
            n_nodes < 1
            or idx_arr.shape != (n_nodes,)
            or idx_arr.dtype.kind not in "iu"
            or not np.array_equal(np.sort(idx_arr), np.arange(n_nodes))
        )
        if bad_idx:
            raise ValueError("BalloonWindkessel requires a full regional node permutation when node_indices are supplied")

    def _validate_bw_monitor_attrs(self, m) -> None:
        m._output_ticks(self._dt0)
        voi = getattr(m, "variables_of_interest", None)
        voi_arr = None if voi is None else np.asarray(voi)
        if voi_arr is None or voi_arr.shape != (1,) or voi_arr.dtype.kind not in "iu" or not 0 <= int(voi_arr[0]) < self._n_voi_list[0]:
            raise ValueError("BalloonWindkessel requires exactly one valid observed VOI index")
        baseline, scale = getattr(m, "drive_baseline", None), getattr(m, "drive_scale", None)
        if baseline is None or scale is None or not np.isfinite(baseline) or not np.isfinite(scale):
            raise ValueError("BalloonWindkessel requires explicit finite drive_baseline and drive_scale")

    def _plan_global_bw_monitor(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> None:
        from . import ir_adapters as _ir_adapters

        if not state["enable_native"]:
            raise NotImplementedError("BalloonWindkessel requires native monitor collection")
        if self._width not in (1, 4, 8, 16) or any(nm != 1 for nm in self._n_modes_list):
            raise NotImplementedError("BalloonWindkessel requires a supported SIMD width and one source mode")
        subnets = state["subnets"]
        if len(subnets) == 1:
            self._validate_bw_single_subnet_nodes(subnets[0])
        elif state["gathered_sources_checked"] is None:
            state["gathered_sources_checked"] = self._validate_gathered_sources(strict_for_bw=True)
        elif not state["gathered_sources_checked"]:
            raise ValueError("BalloonWindkessel requires compatible regional sources and explicit node_indices")
        self._validate_bw_monitor_attrs(m)
        sp = _ir_adapters._lower_monitor(
            m, profile=profile, scope=_cpp.ir.MonitorScope.Global, subnet_idx=0,
            mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode,
            subnet_hint=subnets[0] if len(subnets) == 1 else None,
        )
        sidx = self._append_planned_spec(state, sp)
        state["global_dispatch"][mi] = ("single", sidx)
        state["has_strict_global"] = True
        state["has_strict_global_bw"] = True
        state["bw_global_slots"].append(mi)

    def _plan_global_reg_proj_monitor(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> None:
        from . import ir_adapters as _ir_adapters

        subnets = state["subnets"]
        if not state["enable_native"]:
            raise NotImplementedError("C++ EEG/MEG/iEEG require native monitor collection")
        if len(subnets) != 1:
            raise NotImplementedError("C++ EEG/MEG/iEEG require one regional subnetwork")
        if self._width != 1 or self._K_list[0] != 1 or self._n_modes_list[0] != 1 or float(subnets[0].scheme.dt) != self._dt0:
            raise NotImplementedError("C++ EEG/MEG/iEEG require width 1 and one source clock and mode")
        indices = getattr(subnets[0], "node_indices", None)
        if indices is not None and not np.array_equal(indices, np.arange(self._n_nodes_list[0])):
            raise ValueError("C++ EEG/MEG/iEEG require absent or identity node_indices")
        _complete_window_istep(m, self._dt0)
        _validate_regional_projection(m, self._n_voi_list[0], self._n_nodes_list[0])
        sp = _ir_adapters._lower_monitor(
            m, profile=profile, scope=_cpp.ir.MonitorScope.Global, subnet_idx=0,
            mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode, subnet_hint=subnets[0],
        )
        sidx = self._append_planned_spec(state, sp, proj_mon=m)
        state["global_dispatch"][mi] = ("single", sidx)
        state["has_strict_global"] = True

    def _has_bold_tavg_state(self, mi: int, m) -> bool:
        from tvb.simulator.monitors import TemporalAverage

        if not (isinstance(m, TemporalAverage) and self._bold_states):
            return False
        return any(k[0] == "temporal_average" and k[1] == mi for k in self._bold_states)

    def _try_plan_gathered_global_window(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> bool:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import SpatialAverage

        if isinstance(m, SpatialAverage) and getattr(m, "spatial_mean", None) is None:
            return False
        if not (state["enable_native"] and self._width == 1) or self._has_bold_tavg_state(mi, m):
            return False
        if state["gathered_sources_checked"] is None:
            state["gathered_sources_checked"] = self._validate_gathered_sources(strict_for_bw=False)
        if not state["gathered_sources_checked"]:
            return False
        _complete_window_istep(m, self._dt0, scope="gathered global", clock_name="master")
        _checked_voi_list(m, self._n_voi_list[0], "gathered global complete windows")
        if isinstance(m, SpatialAverage):
            _validate_spatial_mean_complete(m, state["total_nodes"], "gathered global", check_real_dtype=True)
        sp = _ir_adapters._lower_monitor(
            m, profile=profile, scope=_cpp.ir.MonitorScope.Global, subnet_idx=0,
            mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode, subnet_hint=None,
        )
        state["global_dispatch"][mi] = ("single", self._append_planned_spec(state, sp))
        state["has_strict_global"] = True
        state["has_gathered_windows"] = True
        return True

    def _try_plan_regional_global_window(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> bool:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import SpatialAverage

        subnet0 = state["subnets"][0]
        if self._n_modes_list[0] != 1:
            return False
        if not state["enable_native"]:
            raise NotImplementedError("C++ regional complete windows require native monitor collection")
        if self._width != 1 or self._K_list[0] != 1 or float(subnet0.scheme.dt) != self._dt0:
            raise NotImplementedError("C++ regional complete windows require width 1 and one source clock and mode")
        _complete_window_istep(m, self._dt0)
        _checked_voi_list(m, self._n_voi_list[0], "regional complete windows")
        if isinstance(m, SpatialAverage):
            _validate_spatial_mean_complete(m, self._n_nodes_list[0], "regional", check_real_dtype=False)
        sp = _ir_adapters._lower_monitor(
            m, profile=profile, scope=_cpp.ir.MonitorScope.Global, subnet_idx=0,
            mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode, subnet_hint=subnet0,
        )
        state["global_dispatch"][mi] = ("single", self._append_planned_spec(state, sp))
        state["has_strict_global"] = True
        return True

    def _try_plan_global_window_monitor(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> bool:
        from tvb.simulator.monitors import AfferentCouplingTemporalAverage, GlobalAverage, SpatialAverage, TemporalAverage

        is_window_cls = (
            isinstance(m, (TemporalAverage, GlobalAverage, SpatialAverage))
            and not isinstance(m, AfferentCouplingTemporalAverage)
            and _is_stock_v2_monitor(m)
        )
        if not is_window_cls:
            return False
        n_sn = len(state["subnets"])
        if n_sn > 1:
            return self._try_plan_gathered_global_window(state, mi, m, rng_mode, profile)
        if n_sn == 1:
            return self._try_plan_regional_global_window(state, mi, m, rng_mode, profile)
        return False

    def _plan_global_bold_roi_monitor(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> None:
        from . import ir_adapters as _ir_adapters

        subnets = state["subnets"]
        if len(subnets) == 1:
            sp = _ir_adapters._lower_monitor(
                m, profile=profile, scope=_cpp.ir.MonitorScope.Global, subnet_idx=0,
                mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode, subnet_hint=subnets[0],
            )
            state["global_dispatch"][mi] = ("single", self._append_planned_spec(state, sp, is_bold_global=True, bold_mon=m))
        else:
            sidxs = []
            for si, sn_obj in enumerate(subnets):
                sp = _ir_adapters._lower_monitor(
                    m, profile=profile, scope=_cpp.ir.MonitorScope.Local, subnet_idx=si,
                    mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode, subnet_hint=sn_obj,
                )
                sp.use_master_clock = True
                sidxs.append(self._append_planned_spec(state, sp, is_bold_global=True, bold_mon=m))
            state["global_dispatch"][mi] = ("per_sn", sidxs)
        state["has_strict_global"] = True

    def _make_identity_spatial_avg_spec(self, m, scope, si: int, n_nodes: int):
        from . import ir_adapters as _ir_adapters

        sm_eye = np.eye(max(1, n_nodes), dtype=np.float32)
        sp = _cpp.ir.MonitorSpec()
        sp.kind = _cpp.ir.MonitorKind.SpatialAverage
        sp.scope = scope
        sp.subnet_idx = si
        sp.period = float(m.period) if getattr(m, "period", None) else self._dt0
        sp.voi_indices = _ir_adapters._monitor_voi_indices(m)
        sp.sample_mode = _cpp.ir.SampleMode.WindowAverage
        sp.mode_reduction = _cpp.ir.ModeReduction.Sum
        sp.spatial_rows, sp.spatial_cols = int(sm_eye.shape[0]), int(sm_eye.shape[1])
        sp.spatial_mean = sm_eye.ravel()
        return sp

    def _spatial_or_proj_matches_nodes(self, m, expected_nodes: int, *, require_global_state: bool = False) -> bool:
        from tvb.simulator.monitors import Projection, SpatialAverage

        if isinstance(m, SpatialAverage):
            sm_raw = getattr(m, "spatial_mean", None)
            if sm_raw is None:
                return True
            sm_arr = np.asarray(sm_raw)
            return sm_arr.ndim == 2 and sm_arr.shape[1] == expected_nodes
        if isinstance(m, Projection):
            if require_global_state:
                return False
            g_arr = np.asarray(m.gain)
            return g_arr.ndim == 2 and g_arr.shape[1] == expected_nodes
        return True

    def _plan_merged_spatial_or_proj(
        self, state: dict, mi: int, m, rng_mode: str, profile, is_bare_proj: bool
    ) -> tuple:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import Projection, SpatialAverage

        n_sn = len(state["subnets"])
        t_nodes = state["total_nodes"] if state["should_merge"] else self._n_nodes_list[0]
        need_global_state = isinstance(m, Projection) and n_sn > 1 and not state["can_global_state"]
        if not self._spatial_or_proj_matches_nodes(m, t_nodes, require_global_state=need_global_state):
            return False, False
        if is_bare_proj:
            _complete_window_istep(m, self._dt0, scope="global", clock_name=("master" if n_sn > 1 else "source"))
        if isinstance(m, SpatialAverage) and getattr(m, "spatial_mean", None) is None:
            sp = self._make_identity_spatial_avg_spec(m, _cpp.ir.MonitorScope.Global, 0, t_nodes)
        else:
            subnet_hint = state["subnets"][0] if (n_sn == 1 or state["should_merge"]) else None
            sp = _ir_adapters._lower_monitor(
                m, profile=profile, scope=_cpp.ir.MonitorScope.Global, subnet_idx=0,
                mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode,
                subnet_hint=subnet_hint,
            )
        proj_mon = m if isinstance(m, Projection) else None
        state["global_dispatch"][mi] = ("single", self._append_planned_spec(state, sp, proj_mon=proj_mon))
        return True, True

    def _all_subnets_match_spatial_or_proj(self, m) -> bool:
        from tvb.simulator.monitors import Projection, SpatialAverage

        if isinstance(m, SpatialAverage):
            sm_raw = getattr(m, "spatial_mean", None)
            if sm_raw is None:
                return True
            sm_arr = np.asarray(sm_raw)
            return sm_arr.ndim == 2 and all(nn == sm_arr.shape[1] for nn in self._n_nodes_list)
        if isinstance(m, Projection):
            g_arr = np.asarray(m.gain)
            return g_arr.ndim == 2 and all(nn == g_arr.shape[1] for nn in self._n_nodes_list)
        return True

    @staticmethod
    def _make_global_spatial_identity_slice_spec(m, dt0: float):
        from . import ir_adapters as _ir_adapters

        sp = _cpp.ir.MonitorSpec()
        sp.kind = _cpp.ir.MonitorKind.TemporalAverage
        sp.scope = _cpp.ir.MonitorScope.Global
        sp.subnet_idx = 0
        sp.period = float(m.period) if getattr(m, "period", None) else dt0
        sp.voi_indices = _ir_adapters._monitor_voi_indices(m)
        sp.sample_mode = _cpp.ir.SampleMode.WindowAverage
        sp.mode_reduction = _cpp.ir.ModeReduction.Sum
        return sp

    def _plan_unmerged_spatial_or_proj(
        self, state: dict, mi: int, m, rng_mode: str, profile, is_bare_proj: bool
    ) -> tuple:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import Projection, SpatialAverage

        if not self._all_subnets_match_spatial_or_proj(m):
            return False, False
        if state["same_dt"]:
            if is_bare_proj:
                _complete_window_istep(m, self._dt0, scope="global", clock_name="master")
            sidxs = []
            proj_mon = m if isinstance(m, Projection) else None
            is_id_spatial = isinstance(m, SpatialAverage) and getattr(m, "spatial_mean", None) is None
            for si, sn_obj in enumerate(state["subnets"]):
                sp = (
                    self._make_identity_spatial_avg_spec(m, _cpp.ir.MonitorScope.Local, si, self._n_nodes_list[si])
                    if is_id_spatial
                    else _ir_adapters._lower_monitor(
                        m, profile=profile, scope=_cpp.ir.MonitorScope.Local, subnet_idx=si,
                        mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=self._dt0, rng_mode=rng_mode, subnet_hint=sn_obj,
                    )
                )
                sidxs.append(self._append_planned_spec(state, sp, proj_mon=proj_mon))
            state["global_dispatch"][mi] = ("per_sn", sidxs)
            return True, True
        if isinstance(m, SpatialAverage) and getattr(m, "spatial_mean", None) is None and state["can_global_state"]:
            sp = self._make_global_spatial_identity_slice_spec(m, self._dt0)
            state["global_dispatch"][mi] = ("global_slice", self._append_planned_spec(state, sp))
            return True, True
        return False, False

    def _try_plan_global_spatial_or_bare_proj(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> tuple:
        from tvb.simulator.monitors import Projection

        n_sn = len(state["subnets"])
        is_bare_proj = isinstance(m, Projection) and not isinstance(m, _REGIONAL_PROJECTION_MONITORS)
        if state["should_merge"] or n_sn == 1:
            return self._plan_merged_spatial_or_proj(state, mi, m, rng_mode, profile, is_bare_proj)
        return self._plan_unmerged_spatial_or_proj(state, mi, m, rng_mode, profile, is_bare_proj)

    def _lower_per_subnet_monitor_specs(
        self, state: dict, m, m_mode_red, rng_mode: str, profile,
        *, dt_from_subnet: bool = False, use_master_clock: bool = False, is_bold_m: bool = False,
    ) -> list:
        from . import ir_adapters as _ir_adapters

        bold_mon = m if is_bold_m else None
        sidxs = []
        for si, sn_obj in enumerate(state["subnets"]):
            dt_fb = float(sn_obj.scheme.dt) if dt_from_subnet else self._dt0
            sp = _ir_adapters._lower_monitor(
                m, profile=profile, scope=_cpp.ir.MonitorScope.Local, subnet_idx=si,
                mode_reduction=m_mode_red, dt_fallback=dt_fb, rng_mode=rng_mode, subnet_hint=sn_obj,
            )
            if use_master_clock:
                sp.use_master_clock = True
            sidxs.append(self._append_planned_spec(state, sp, is_bold_global=is_bold_m, bold_mon=bold_mon))
        return sidxs

    def _plan_global_native_slice(
        self, state: dict, mi: int, m, m_mode_red, is_bold_m: bool, rng_mode: str, profile
    ) -> None:
        from . import ir_adapters as _ir_adapters

        sp = _ir_adapters._lower_monitor(
            m, profile=profile, scope=_cpp.ir.MonitorScope.Global, subnet_idx=0,
            mode_reduction=m_mode_red, dt_fallback=self._dt0, rng_mode=rng_mode, subnet_hint=None,
        )
        bold_mon = m if is_bold_m else None
        state["global_dispatch"][mi] = ("global_slice", self._append_planned_spec(state, sp, is_bold_global=is_bold_m, bold_mon=bold_mon))
        if is_bold_m:
            state["has_strict_global"] = True

    def _plan_global_native_generic(
        self, state: dict, mi: int, m, rng_mode: str, profile
    ) -> None:
        from tvb.simulator.monitors import AfferentCoupling, AfferentCouplingTemporalAverage, Bold, BoldRegionROI, Raw, RawVoi

        subnets = state["subnets"]
        is_aff = isinstance(m, (AfferentCoupling, AfferentCouplingTemporalAverage))
        is_bold_m = isinstance(m, Bold) and not isinstance(m, BoldRegionROI)
        m_mode_red = _cpp.ir.ModeReduction.Preserve if is_aff else _cpp.ir.ModeReduction.Sum
        if state["same_dt"] or len(subnets) == 1:
            sidxs = self._lower_per_subnet_monitor_specs(state, m, m_mode_red, rng_mode, profile, is_bold_m=is_bold_m)
            state["global_dispatch"][mi] = ("per_sn", sidxs)
            if is_bold_m:
                state["has_strict_global"] = True
            return
        if (is_aff and state["can_global_cvar"]) or (not is_aff and state["can_global_state"]):
            self._plan_global_native_slice(state, mi, m, m_mode_red, is_bold_m, rng_mode, profile)
            return
        if is_aff:
            state["global_dispatch"][mi] = ("per_sn", self._lower_per_subnet_monitor_specs(state, m, m_mode_red, rng_mode, profile, use_master_clock=True))
            return
        if isinstance(m, (Raw, RawVoi)):
            state["global_dispatch"][mi] = ("local_zoh", self._lower_per_subnet_monitor_specs(state, m, m_mode_red, rng_mode, profile, dt_from_subnet=True))
            return
        self._record_py_global_fallback(state, mi, m)

    def _can_run_global_monitor_native(self, mi: int, m, enable_native: bool) -> bool:
        from tvb.simulator.monitors import AfferentCouplingTemporalAverage, Bold, TemporalAverage

        if not (enable_native and _is_stock_v2_monitor(m)):
            return False
        if self._bold_states is None:
            return True
        if isinstance(m, Bold) and any(k[0] == "bold" and k[1] == mi for k in self._bold_states):
            return False
        if isinstance(m, TemporalAverage) and not isinstance(m, AfferentCouplingTemporalAverage):
            if any(k[0] == "temporal_average" and k[1] == mi for k in self._bold_states):
                return False
        return True

    @staticmethod
    def _record_py_global_fallback(state: dict, mi: int, m) -> None:
        from tvb.simulator.monitors import Bold, TemporalAverage

        state["py_global_indices"].add(mi)
        state["global_dispatch"][mi] = ("python", None)
        if isinstance(m, Bold):
            state["has_py_bold"] = True
        if isinstance(m, TemporalAverage):
            state["has_py_tavg"] = True

    def _plan_single_global_monitor(self, state: dict, mi: int, m, rng_mode: str, profile) -> None:
        from tvb.simulator.monitors import BoldRegionROI, GlobalAverage, Projection, SpatialAverage

        if isinstance(m, _cpp.ir.MonitorSpec):
            state["global_dispatch"][mi] = ("single", self._append_planned_spec(state, m))
            return
        if isinstance(m, BalloonWindkessel):
            self._plan_global_bw_monitor(state, mi, m, rng_mode, profile)
            return
        if isinstance(m, _REGIONAL_PROJECTION_MONITORS):
            self._plan_global_reg_proj_monitor(state, mi, m, rng_mode, profile)
            return
        if self._try_plan_global_window_monitor(state, mi, m, rng_mode, profile):
            return
        if isinstance(m, Projection) and getattr(m, "_gain", None) is None and getattr(m, "projection", None) is None:
            raise ValueError(
                f"Projection monitor {type(m).__name__} has no gain matrix configured. "
                "Set the gain matrix before running (e.g. via config_for_sim or by setting m._gain directly)."
            )
        if isinstance(m, BoldRegionROI) and _is_stock_v2_monitor(m):
            self._plan_global_bold_roi_monitor(state, mi, m, rng_mode, profile)
            return
        can_native = self._can_run_global_monitor_native(mi, m, state["enable_native"])
        is_bare_proj = isinstance(m, Projection) and not isinstance(m, _REGIONAL_PROJECTION_MONITORS)
        if can_native and (isinstance(m, (GlobalAverage, SpatialAverage)) or is_bare_proj):
            planned, can_native = self._try_plan_global_spatial_or_bare_proj(state, mi, m, rng_mode, profile)
            if planned:
                return
        if can_native:
            self._plan_global_native_generic(state, mi, m, rng_mode, profile)
            return
        self._record_py_global_fallback(state, mi, m)

    @staticmethod
    def _validate_py_global_projections(monitors: list, py_global_indices: set) -> None:
        from tvb.simulator.monitors import Projection

        for mi in py_global_indices:
            m_py = monitors[mi]
            if not isinstance(m_py, Projection):
                continue
            if getattr(m_py, "_gain", None) is None:
                raise ValueError(f"Projection monitor {type(m_py).__name__} has no gain matrix configured. Set the gain matrix before running.")
            if getattr(m_py, "obsnoise", None) is not None:
                raise NotImplementedError(
                    f"Host fallback for {type(m_py).__name__} does not support obsnoise; "
                    "use native kernel monitors (enable_kernel_monitors=True) or set obsnoise=None."
                )

    def _collect_checked_proj_identities(self, state: dict, monitors: list) -> None:
        from tvb.simulator.monitors import Projection

        state["checked_proj_key"] = "bw_projection_identities" if state["has_bw_global"] else "coclock_projection_identities"
        for mi, m in enumerate(monitors):
            if isinstance(m, Projection) and not isinstance(m, _REGIONAL_PROJECTION_MONITORS):
                if getattr(m, "obsnoise", None) is not None:
                    raise NotImplementedError("C++ checked global Projection companions require obsnoise=None")
                state["checked_proj_identities"][mi] = _projection_companion_identity(m, self._dt0, self._n_voi_list[0])

    def _plan_global_monitors(self, state: dict, monitors: list, rng_mode: str, profile) -> None:
        for mi, m in enumerate(monitors):
            self._plan_single_global_monitor(state, mi, m, rng_mode, profile)
        self._validate_py_global_projections(monitors, state["py_global_indices"])
        if state["has_bw_global"] or (state["has_gathered_windows"] and state["should_merge"]):
            self._collect_checked_proj_identities(state, monitors)

    def _plan_local_bw_monitor(self, state: dict, si: int, sn, sn_dt: float, ri: int, rm, rng_mode: str, profile) -> None:
        from . import ir_adapters as _ir_adapters

        if not state["enable_native"]:
            raise NotImplementedError("BalloonWindkessel requires native monitor collection for local Recorders")
        if self._width not in (1, 4, 8, 16):
            raise NotImplementedError("BalloonWindkessel local Recorders require one of the SIMD widths 1, 4, 8 or 16")
        if self._n_modes_list[si] != 1:
            raise NotImplementedError("BalloonWindkessel local Recorders require one source mode")
        rm._output_ticks(sn_dt)
        voi = getattr(rm, "variables_of_interest", None)
        if voi is None or np.shape(voi) != (1,) or np.asarray(voi).dtype.kind not in "iu" or not 0 <= int(voi[0]) < self._n_voi_list[si]:
            raise ValueError("BalloonWindkessel local Recorders require exactly one valid observed VOI index")
        baseline, scale = getattr(rm, "drive_baseline", None), getattr(rm, "drive_scale", None)
        if baseline is None or scale is None or not np.isfinite(baseline) or not np.isfinite(scale):
            raise ValueError("BalloonWindkessel local Recorders require explicit finite drive_baseline and drive_scale")
        sp = _ir_adapters._lower_monitor(
            rm, profile=profile, scope=_cpp.ir.MonitorScope.Local, subnet_idx=si,
            mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=sn_dt, rng_mode=rng_mode, subnet_hint=sn,
        )
        state["local_dispatch"][sn.name][ri] = self._append_planned_spec(state, sp)
        state["has_strict_local"] = True

    def _plan_local_complete_window_monitor(
        self, state: dict, si: int, sn, sn_dt: float, ri: int, rm, rng_mode: str, profile
    ) -> None:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import SpatialAverage

        if not state["enable_native"] or self._width != 1 or self._n_modes_list[si] != 1:
            raise NotImplementedError("C++ Recorder complete windows require native collection, width 1 and one source mode")
        _complete_window_istep(rm, sn_dt, scope="Recorder")
        _checked_voi_list(rm, self._n_voi_list[si], "Recorder complete windows")
        if isinstance(rm, SpatialAverage):
            _validate_spatial_mean_complete(rm, self._n_nodes_list[si], "Recorder", check_real_dtype=True)
        sp = _ir_adapters._lower_monitor(
            rm, profile=profile, scope=_cpp.ir.MonitorScope.Local, subnet_idx=si,
            mode_reduction=_cpp.ir.ModeReduction.Sum, dt_fallback=sn_dt, rng_mode=rng_mode, subnet_hint=sn,
        )
        state["local_dispatch"][sn.name][ri] = self._append_planned_spec(state, sp)
        state["has_strict_local"] = True

    @staticmethod
    def _record_local_py_fallback(state: dict, sn, ri: int, rm) -> None:
        from tvb.simulator.monitors import AfferentCoupling, Projection

        if isinstance(rm, Projection):
            if getattr(rm, "_gain", None) is None:
                raise ValueError(f"Projection monitor {type(rm).__name__} has no gain matrix configured. Set the gain matrix before running.")
            if getattr(rm, "obsnoise", None) is not None:
                raise NotImplementedError(
                    f"Host fallback for {type(rm).__name__} does not support obsnoise; "
                    "use native kernel monitors (enable_kernel_monitors=True) or set obsnoise=None."
                )
        state["sn_py_fallbacks"][sn.name].append((ri, rm))
        state["need_py_sn_tavg"] = True
        if isinstance(rm, AfferentCoupling):
            state["need_py_sn_ctavg"] = True

    def _plan_single_local_monitor(self, state: dict, si: int, sn, sn_dt: float, ri: int, rm, rng_mode: str, profile) -> None:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import AfferentCoupling, AfferentCouplingTemporalAverage, Bold, GlobalAverage, Projection, SpatialAverage, TemporalAverage

        if isinstance(rm, _cpp.ir.MonitorSpec):
            state["local_dispatch"][sn.name][ri] = self._append_planned_spec(state, rm)
            return
        if isinstance(rm, BalloonWindkessel):
            self._plan_local_bw_monitor(state, si, sn, sn_dt, ri, rm, rng_mode, profile)
            return
        if isinstance(rm, (TemporalAverage, GlobalAverage, SpatialAverage)) and not isinstance(rm, AfferentCouplingTemporalAverage) and _is_stock_v2_monitor(rm):
            self._plan_local_complete_window_monitor(state, si, sn, sn_dt, ri, rm, rng_mode, profile)
            return
        if state["enable_native"] and _is_stock_v2_monitor(rm):
            rm_mode_red = _cpp.ir.ModeReduction.Preserve if isinstance(rm, (AfferentCoupling, AfferentCouplingTemporalAverage)) else _cpp.ir.ModeReduction.Sum
            sp = _ir_adapters._lower_monitor(
                rm, profile=profile, scope=_cpp.ir.MonitorScope.Local, subnet_idx=si,
                mode_reduction=rm_mode_red, dt_fallback=sn_dt, rng_mode=rng_mode, subnet_hint=sn,
            )
            state["local_dispatch"][sn.name][ri] = self._append_planned_spec(state, sp, proj_mon=(rm if isinstance(rm, Projection) else None))
            if isinstance(rm, Bold):
                state["has_strict_local"] = True
            return
        self._record_local_py_fallback(state, sn, ri, rm)

    @staticmethod
    def _make_raw_stream_spec(kind, scope, si: int, mode_red, *, is_coupling: bool, use_master_clock: bool = False):
        ir = _cpp.ir
        sp = ir.MonitorSpec()
        sp.kind, sp.scope, sp.subnet_idx = kind, scope, si
        sp.sample_mode, sp.mode_reduction, sp.mosaic_legacy_timestamps = ir.SampleMode.Point, mode_red, True
        if is_coupling:
            sp.post_step = False
            if use_master_clock:
                sp.use_master_clock = True
        return sp

    def _plan_raw_stream_specs(self, state: dict, *, is_coupling: bool) -> tuple:
        ir = _cpp.ir
        n_sn = len(state["subnets"])
        kind = ir.MonitorKind.AfferentCoupling if is_coupling else ir.MonitorKind.Raw
        mode_red = ir.ModeReduction.Preserve if is_coupling else ir.ModeReduction.Sum
        can_global = state["can_global_cvar"] if is_coupling else state["can_global_state"]
        if state["same_dt"] or n_sn == 1:
            sidxs = [
                self._append_planned_spec(state, self._make_raw_stream_spec(kind, ir.MonitorScope.Local, si, mode_red, is_coupling=is_coupling))
                for si in range(n_sn)
            ]
            return ("local", sidxs)
        if can_global:
            sp = self._make_raw_stream_spec(kind, ir.MonitorScope.Global, 0, mode_red, is_coupling=is_coupling)
            return ("global_slice", self._append_planned_spec(state, sp))
        sidxs = [
            self._append_planned_spec(state, self._make_raw_stream_spec(kind, ir.MonitorScope.Local, si, mode_red, is_coupling=is_coupling, use_master_clock=True))
            for si in range(n_sn)
        ]
        return ("local" if is_coupling else "local_zoh", sidxs)

    def _resolve_plan_chunk_size(self, monitors: Optional[list], chunk_size: Optional[int], has_bw_global: bool, nstep: int) -> int:
        if chunk_size is not None:
            return int(chunk_size) or 1
        if has_bw_global and monitors is not None:
            companions = [m for m in monitors if not isinstance(m, BalloonWindkessel)]
            if companions:
                return int(_compute_chunk_size(companions, self._dt0)) or 1
            bw_isteps = [m._output_ticks(self._dt0) for m in monitors if isinstance(m, BalloonWindkessel)]
            return int(min(nstep or 1, *bw_isteps)) or 1
        return int(_compute_chunk_size(monitors, self._dt0) if monitors is not None else 1) or 1

    def _init_plan_state(self, monitors: Optional[list], sn_mons_map: Optional[dict]) -> dict:
        subnets = list(self._network_set.subnets)
        gather_ok, gather_has_idx = self._can_global_gather_layout()
        return {
            "subnets": subnets,
            "same_dt": len({float(sn.scheme.dt) for sn in subnets}) <= 1,
            "enable_native": bool(self.enable_kernel_monitors),
            "should_merge": (len(subnets) > 1) and _can_merge_subnets(self._analysis.subnets),
            "can_global_state": gather_ok and len(set(self._n_voi_list)) == 1,
            "can_global_cvar": gather_ok and len(set(self._n_cvar_list)) == 1,
            "total_nodes": sum(self._n_nodes_list),
            "ir_specs": [],
            "sn_mons_map": sn_mons_map,
            "global_dispatch": {},
            "local_dispatch": {sname: {} for sname in self._subnet_names},
            "py_global_indices": set(),
            "sn_py_fallbacks": {sname: [] for sname in self._subnet_names},
            "has_py_bold": False,
            "has_py_tavg": False,
            "need_py_sn_tavg": False,
            "need_py_sn_ctavg": False,
            "gather_has_idx": gather_has_idx,
            "has_strict_global": False,
            "has_strict_global_bw": False,
            "has_strict_local": False,
            "has_gathered_windows": False,
            "bw_global_slots": [],
            "checked_proj_identities": {},
            "checked_proj_key": None,
            "bold_spec_slots": [],
            "bold_spec_monitors": {},
            "proj_spec_monitors": {},
            "gathered_sources_checked": None,
            "has_bw_global": bool(monitors and any(isinstance(m, BalloonWindkessel) for m in monitors)),
        }

    def _plan_local_monitors(self, state: dict, sn_mons_map: dict, rng_mode: str, profile) -> None:
        for si, sn in enumerate(state["subnets"]):
            sn_dt = float(sn.scheme.dt)
            for ri, rm in enumerate(sn_mons_map.get(sn.name, ())):
                self._plan_single_local_monitor(state, si, sn, sn_dt, ri, rm, rng_mode, profile)

    def _plan_run(
        self,
        *,
        nstep: int,
        chunk_size: Optional[int],
        monitors: Optional[list],
        subnet_monitors,
        rng_mode: str,
        kwargs: dict,
    ) -> dict:
        """Validate and lower global + local monitors into v2 ``ir.MonitorSpec`` + Python fallbacks."""
        profile = _cpp.ir.ScientificProfile.MosaicLegacy
        sn_mons_map = self._normalize_subnet_monitors(subnet_monitors)
        state = self._init_plan_state(monitors, sn_mons_map)
        if monitors is not None:
            self._plan_global_monitors(state, monitors, rng_mode, profile)
        eff_chunk_size = self._resolve_plan_chunk_size(monitors, chunk_size, state["has_bw_global"], nstep)
        if monitors is not None:
            self._backend._validate_monitors(monitors, eff_chunk_size)
        if sn_mons_map is not None:
            self._plan_local_monitors(state, sn_mons_map, rng_mode, profile)

        no_mons = monitors is None and subnet_monitors is None
        need_raw = no_mons or bool(state["py_global_indices"]) or state["need_py_sn_tavg"]
        need_ctavg = no_mons or bool(state["py_global_indices"]) or state["need_py_sn_ctavg"]
        return {
            "ir_specs": state["ir_specs"],
            "sn_mons_map": sn_mons_map,
            "global_dispatch": state["global_dispatch"],
            "local_dispatch": state["local_dispatch"],
            "py_global_indices": state["py_global_indices"],
            "sn_py_fallbacks": state["sn_py_fallbacks"],
            "has_py_bold": state["has_py_bold"],
            "has_py_tavg": state["has_py_tavg"],
            "need_py_sn_tavg": state["need_py_sn_tavg"],
            "need_py_sn_ctavg": state["need_py_sn_ctavg"],
            "need_raw": need_raw,
            "need_ctavg": need_ctavg,
            "raw_state_plan": self._plan_raw_stream_specs(state, is_coupling=False) if need_raw else None,
            "raw_coup_plan": self._plan_raw_stream_specs(state, is_coupling=True) if need_ctavg else None,
            "chunk_size": int(eff_chunk_size),
            "gather_has_idx": state["gather_has_idx"],
            "has_strict_global": state["has_strict_global"],
            "has_strict_global_bw": state["has_strict_global_bw"],
            "has_strict_local": state["has_strict_local"],
            "checked_proj_identities": state["checked_proj_identities"],
            "checked_proj_key": state["checked_proj_key"],
            "bold_spec_slots": tuple(state["bold_spec_slots"]),
            "bold_spec_monitors": state["bold_spec_monitors"],
            "proj_spec_monitors": state["proj_spec_monitors"],
        }

    def _normalize_initial_states_w1(self, initial_states) -> List[np.ndarray]:
        """Normalize per-subnet initial states to ``(n_svar, n_nodes, n_modes)`` float32."""
        out: List[np.ndarray] = []
        for si in range(len(self._subnet_names)):
            shape = (self._n_svar_list[si], self._n_nodes_list[si], self._n_modes_list[si])
            if initial_states is not None and si < len(initial_states) and initial_states[si] is not None:
                arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
                if arr.ndim == 4 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                out.append(np.ascontiguousarray(arr.reshape(shape), dtype=np.float32))
            else:
                out.append(np.zeros(shape, dtype=np.float32))
        return out

    @staticmethod
    def _normalize_single_subnet_ic_wide(shape: tuple, raw, width: int) -> tuple:
        if raw is None:
            base = np.zeros(shape, dtype=np.float32)
            return base, [base] * width, True
        arr = np.ascontiguousarray(raw, dtype=np.float32)
        if arr.ndim == 4 and arr.shape == shape + (width,):
            sweep_ic = np.ascontiguousarray(np.moveaxis(arr, -1, 0), dtype=np.float32)
            lane_ics = [np.ascontiguousarray(arr[..., lane], dtype=np.float32) for lane in range(width)]
            identical = all(np.array_equal(arr[..., lane], arr[..., 0]) for lane in range(1, width))
            return sweep_ic, lane_ics, identical
        base = np.ascontiguousarray(arr.reshape(shape), dtype=np.float32)
        return base, [base] * width, True

    def _normalize_initial_states_wide(self, initial_states):
        """Normalize per-subnet initial states for ``width > 1``.

        Returns ``(sweep_ics, per_lane_ics, all_lanes_identical)``.
        """
        W = self._width
        sweep_ics = []
        per_lane_ics = [[] for _ in range(W)]
        all_identical = True
        for si in range(len(self._subnet_names)):
            shape = (self._n_svar_list[si], self._n_nodes_list[si], self._n_modes_list[si])
            raw = initial_states[si] if (initial_states is not None and si < len(initial_states)) else None
            sweep_ic, lane_ics, identical = self._normalize_single_subnet_ic_wide(shape, raw, W)
            sweep_ics.append(sweep_ic)
            for lane, lane_ic in enumerate(lane_ics):
                per_lane_ics[lane].append(lane_ic)
            all_identical = all_identical and identical
        return sweep_ics, per_lane_ics, all_identical

    @staticmethod
    def _wrap_progress(progress):
        if progress is None or progress is False or not callable(progress):
            return None

        def _cb(done, total, cur_t):
            try:
                res = progress(done, total, cur_t)
            except TypeError:
                try:
                    res = progress(done, total)
                except TypeError:
                    res = progress(done)
            if isinstance(res, bool) and not res:
                return False
            return True

        return _cb

    @staticmethod
    def _mix_mt_seed_value(seed: int, row_arg: int, si: int, sn_seed: int) -> int:
        ir = _cpp.ir
        if hasattr(ir, "_mix_mt_seed"):
            return int(ir._mix_mt_seed(
                int(seed) & 0xFFFFFFFFFFFFFFFF,
                row_arg & 0xFFFFFFFFFFFFFFFF,
                int(si),
                sn_seed & 0xFFFFFFFFFFFFFFFF,
            ))
        return (int(seed) + si) & 0xFFFFFFFF

    @staticmethod
    def _seed_single_subnet_ou_eta(runner, si: int, eta) -> None:
        if eta is not None:
            runner.set_ou_eta(si, np.ascontiguousarray(eta, dtype=np.float64).ravel())

    def _seed_subnet_rng_state(
        self, runner, compiled_net, si: int, sn, rng_mode: str, seed: Optional[int], mt_seed_row: Optional[int], init_ou_etas: Optional[dict]
    ) -> None:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator import integrators as tvb_integ

        if not isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
            return
        nz = getattr(sn.scheme, "noise", None)
        if nz is None:
            return
        ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
        eta_live = init_ou_etas.get(si) if init_ou_etas is not None else getattr(nz, "_eta", None)
        if rng_mode != "numpy":
            if seed is None and ntau > 0.0:
                self._seed_single_subnet_ou_eta(runner, si, eta_live)
            return
        if seed is not None:
            mixed = self._mix_mt_seed_value(seed, 0 if mt_seed_row is None else int(mt_seed_row), si, int(getattr(nz, "noise_seed", 42)))
            rs = np.random.RandomState(mixed)
            if ntau > 0.0:
                csn = compiled_net.subnets[si]
                eta0 = rs.normal(size=int(csn.n_int_svar) * int(csn.n_nodes) * int(csn.n_modes))
                runner.set_ou_eta(si, np.ascontiguousarray(eta0, dtype=np.float64))
            runner.set_mt_state(si, _ir_adapters._extract_mt_state(rs))
            return
        rs = getattr(nz, "random_stream", None)
        if rs is not None:
            runner.set_mt_state(si, _ir_adapters._extract_mt_state(rs))
        if ntau > 0.0:
            self._seed_single_subnet_ou_eta(runner, si, eta_live)

    def _seed_runner_rng_states(
        self, runner, compiled_net, rng_mode: str, seed: Optional[int], mt_seed_row: Optional[int], init_ou_etas: Optional[dict]
    ) -> None:
        if not self._has_stochastic:
            return
        for si, sn in enumerate(self._network_set.subnets):
            self._seed_subnet_rng_state(runner, compiled_net, si, sn, rng_mode, seed, mt_seed_row, init_ou_etas)

    @staticmethod
    def _sync_proj_obsnoise_eta(obs, pst) -> None:
        ou_eta_p = getattr(pst, "ou_eta", None)
        if ou_eta_p is None or len(ou_eta_p) == 0:
            return
        cur_eta = getattr(obs, "_eta", None)
        eta_arr = np.asarray(ou_eta_p, dtype=np.float64)
        n_sens_p = int(getattr(pst, "n_sensors", 0))
        n_voi_p = int(getattr(pst, "n_voi", 1))
        has_sensor_layout = n_sens_p > 0 and n_voi_p > 0 and eta_arr.size == n_sens_p * n_voi_p
        if cur_eta is None:
            obs._eta = eta_arr.reshape(n_sens_p, n_voi_p).copy() if has_sensor_layout else eta_arr.copy()
            return
        cur_arr = np.asarray(cur_eta)
        if cur_arr.size == eta_arr.size:
            obs._eta = eta_arr.reshape(cur_arr.shape).copy()
        elif has_sensor_layout and cur_arr.size == n_sens_p:
            obs._eta = eta_arr.reshape(n_sens_p, n_voi_p)[:, 0].reshape(cur_arr.shape).copy()

    @staticmethod
    def _sync_single_proj_obsnoise(runner, p_slot: int, p_mon, rng_mode: str) -> None:
        from . import ir_adapters as _ir_adapters

        obs = getattr(p_mon, "obsnoise", None)
        if obs is None:
            return
        try:
            pst = runner.export_monitor_projection_state(int(p_slot))
        except Exception:
            return
        if rng_mode == "numpy" and getattr(pst, "has_mt", False):
            obs_rs = getattr(obs, "random_stream", None)
            if obs_rs is not None:
                _ir_adapters._apply_mt_state(obs_rs, pst.mt_state)
        CompiledCppSim._sync_proj_obsnoise_eta(obs, pst)

    def _sync_runner_back_to_py(self, runner, compiled_net, rng_mode: str, proj_spec_monitors: Optional[dict]) -> None:
        from . import ir_adapters as _ir_adapters
        from tvb.simulator import integrators as tvb_integ

        if hasattr(runner, "has_terminal_error") and runner.has_terminal_error():
            return
        if self._has_stochastic:
            for si, sn in enumerate(self._network_set.subnets):
                if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                    _ir_adapters._sync_noise_from_runner(
                        getattr(sn.scheme, "noise", None), runner, si,
                        compiled_net.subnets[si], sn.model, sync_mt=(rng_mode == "numpy"),
                    )
        for p_slot, p_mon in (proj_spec_monitors or {}).items():
            self._sync_single_proj_obsnoise(runner, p_slot, p_mon, rng_mode)

    @staticmethod
    def _advance_ir_runner_steps(runner, nstep: int, cb, finalize_on_complete: bool):
        if cb is not None and int(nstep) > 0:
            done = runner.advance(int(nstep), cb)
            if finalize_on_complete and done == int(nstep) and hasattr(runner, "finalize_partial_tails"):
                runner.finalize_partial_tails()
            return runner.drain()
        if not finalize_on_complete:
            if int(nstep) > 0:
                runner.advance(int(nstep))
            return runner.drain()
        return runner.run(int(nstep))

    def _run_ir_runner(
        self,
        runner,
        compiled_net,
        nstep: int,
        rng_mode: str,
        *,
        resuming: bool,
        x0_list: Optional[List[np.ndarray]],
        seed: Optional[int],
        progress,
        sync_noise: bool = True,
        mt_seed_row: Optional[int] = None,
        init_ou_etas: Optional[dict] = None,
        proj_spec_monitors: Optional[dict] = None,
        finalize_on_complete: bool = True,
    ):
        """Seed RNG / OU state (if fresh run), advance ``IrRunner``, and sync back."""
        if not resuming:
            for si, x0 in enumerate(x0_list or ()):
                runner.set_initial_state(si, x0)
            self._seed_runner_rng_states(runner, compiled_net, rng_mode, seed, mt_seed_row, init_ou_etas)
        cb = self._wrap_progress(progress)
        try:
            return self._advance_ir_runner_steps(runner, nstep, cb, finalize_on_complete)
        finally:
            if sync_noise and seed is None:
                self._sync_runner_back_to_py(runner, compiled_net, rng_mode, proj_spec_monitors)

    @staticmethod
    def _as_stream_arrays(raw_streams: list, idx: int):
        t_arr, d_arr = raw_streams[idx]
        return np.asarray(t_arr, dtype=np.float64), np.asarray(d_arr, dtype=np.float32)

    def _compute_zoh_stream_init_obs(self, si: int, ms, d_np: np.ndarray, x_start_list: List[np.ndarray], is_wide: bool):
        from . import ir_adapters as _ir_adapters

        if is_wide and isinstance(x_start_list[si], list):
            lane_obs = [
                _ir_adapters._compute_init_voi_obs(x_l, self._voi_specs[si], ms.mode_reduction, ms.voi_indices)
                for x_l in x_start_list[si]
            ]
            if d_np.ndim == 4 and lane_obs[0].shape[-1] == 1:
                return np.ascontiguousarray(np.concatenate(lane_obs, axis=-1))
            return np.ascontiguousarray(np.stack(lane_obs, axis=-1))
        init_obs = _ir_adapters._compute_init_voi_obs(x_start_list[si], self._voi_specs[si], ms.mode_reduction, ms.voi_indices)
        if is_wide and d_np.ndim == 4:
            return np.broadcast_to(init_obs[..., 0:1], init_obs.shape[:2] + (d_np.shape[-1],))
        if is_wide and d_np.ndim == 5:
            return np.broadcast_to(init_obs[..., np.newaxis], init_obs.shape[:3] + (d_np.shape[-1],))
        return init_obs

    def _zoh_local_stream(
        self, raw_streams: list, ir_specs: list, idx: int, si: int, is_state_raw: bool,
        nstep: int, step_offset: int, x_start_list: List[np.ndarray], is_wide: bool,
    ):
        from . import ir_adapters as _ir_adapters

        t_np, d_np = self._as_stream_arrays(raw_streams, idx)
        k_j = self._K_list[si]
        if not (k_j > 1 and int(nstep) > 0):
            return t_np, d_np
        ms = ir_specs[idx]
        init_obs = self._compute_zoh_stream_init_obs(si, ms, d_np, x_start_list, is_wide) if is_state_raw else None
        return _ir_adapters._zoh_expand_trace(
            t_np, d_np, K=k_j, nstep=int(nstep), dt0=self._dt0,
            profile=_cpp.ir.ScientificProfile.MosaicLegacy, time_axis=0,
            init_obs=init_obs, is_point_raw=True, step_offset=int(step_offset),
        )

    def _unpack_plan_stream_group(
        self, plan: tuple, raw_streams: list, ir_specs: list, gather_has_idx: bool,
        is_state_raw: bool, nstep: int, step_offset: int, x_start_list: List[np.ndarray], is_wide: bool,
    ) -> list:
        mode, payload = plan
        if mode == "local":
            return [self._as_stream_arrays(raw_streams, sidx) for sidx in payload]
        if mode == "global_slice":
            t_g, d_g = self._as_stream_arrays(raw_streams, payload)
            return [(t_g.copy(), d_sub) for d_sub in self._slice_global_per_subnet(d_g, gather_has_idx)]
        return [
            self._zoh_local_stream(raw_streams, ir_specs, sidx, si, is_state_raw, nstep, step_offset, x_start_list, is_wide)
            for si, sidx in enumerate(payload)
        ]

    def _unpack_raw_outputs_block(
        self, plan_info: dict, raw_streams: list, nstep: int, step_offset: int, x_start_list: List[np.ndarray], is_wide: bool
    ) -> Optional[list]:
        if not plan_info["need_raw"]:
            return None
        ir_specs, gather_has_idx = plan_info["ir_specs"], plan_info["gather_has_idx"]
        state_per_sn = self._unpack_plan_stream_group(
            plan_info["raw_state_plan"], raw_streams, ir_specs, gather_has_idx, True, nstep, step_offset, x_start_list, is_wide
        )
        n_sn = len(self._subnet_names)
        coup_per_sn = [None] * n_sn
        if plan_info["need_ctavg"] and plan_info["raw_coup_plan"] is not None:
            coup_pairs = self._unpack_plan_stream_group(
                plan_info["raw_coup_plan"], raw_streams, ir_specs, gather_has_idx, False, nstep, step_offset, x_start_list, is_wide
            )
            coup_per_sn = [pair[1] for pair in coup_pairs]
        return [(state_per_sn[si][0], state_per_sn[si][1], coup_per_sn[si]) for si in range(n_sn)]

    @staticmethod
    def _configure_py_monitor_instance(mon_inst, dt_val: float, src_shape: tuple) -> None:
        if hasattr(mon_inst, "_config_dt"):
            mon_inst._config_dt(dt_val)
        if hasattr(mon_inst, "compute_hrf"):
            mon_inst.compute_hrf()
        voi_a = getattr(mon_inst, "variables_of_interest", None)
        if hasattr(mon_inst, "_config_stock"):
            mon_inst.voi = (
                np.asarray(voi_a, dtype=int)
                if voi_a is not None and np.asarray(voi_a).size > 0
                else np.arange(src_shape[1], dtype=int)
            )
            mon_inst._config_stock(*src_shape[1:])
        elif getattr(mon_inst, "voi", None) is None:
            mon_inst.voi = (
                np.asarray(voi_a, dtype=int)
                if voi_a is not None and np.asarray(voi_a).size > 0
                else np.arange(src_shape[1], dtype=int)
            )

    def _run_py_subnet_recorder_fallback(self, rm, raw_triple: tuple, si: int, nstep: int, step_offset: int) -> tuple:
        from tvb.simulator.monitors import AfferentCoupling

        _, tavg_s, ctavg_s = raw_triple
        k_j = self._K_list[si]
        sn_dt = float(self._network_set.subnets[si].scheme.dt)
        mon_inst = copy.deepcopy(rm)
        src_arr = ctavg_s if isinstance(mon_inst, AfferentCoupling) else tavg_s
        self._configure_py_monitor_instance(mon_inst, sn_dt, src_arr.shape)
        ts_l, ds_l = [], []
        for step1 in range(1, int(nstep) + 1):
            abs_tick = int(step_offset) + step1
            if abs_tick % k_j != 0:
                continue
            ty = mon_inst.sample(abs_tick // k_j, src_arr[step1 - 1])
            if ty is not None:
                ts_l.append(ty[0])
                ds_l.append(ty[1])
        if ts_l:
            return np.asarray(ts_l, dtype=np.float64), np.stack(ds_l).astype(np.float32)
        return np.zeros(0, dtype=np.float64), np.empty((0,) + src_arr.shape[1:], dtype=np.float32)

    def _unpack_subnet_recorder_results(self, plan_info: dict, raw_streams: list, raw_outputs, nstep: int, step_offset: int) -> Optional[dict]:
        sn_mons_map = plan_info["sn_mons_map"]
        if sn_mons_map is None:
            return None
        subnet_results = {}
        for si, sname in enumerate(self._subnet_names):
            res_list = [None] * len(sn_mons_map.get(sname, ()))
            for ri, sidx in plan_info["local_dispatch"][sname].items():
                res_list[ri] = self._as_stream_arrays(raw_streams, sidx)
            for ri, rm in plan_info["sn_py_fallbacks"][sname]:
                res_list[ri] = self._run_py_subnet_recorder_fallback(rm, raw_outputs[si], si, nstep, step_offset)
            subnet_results[sname] = res_list
        return subnet_results

    def _build_global_kernel_streams(
        self, plan_info: dict, raw_streams: list, monitors: list, nstep: int, step_offset: int, x_start_list: List[np.ndarray], is_wide: bool
    ) -> dict:
        from tvb.simulator.monitors import AfferentCoupling

        ir_specs, gather_has_idx = plan_info["ir_specs"], plan_info["gather_has_idx"]
        kernel_streams = {}
        for mi, (mode, payload) in plan_info["global_dispatch"].items():
            if mode == "single":
                kernel_streams[mi] = [self._as_stream_arrays(raw_streams, payload)]
            elif mode == "per_sn":
                kernel_streams[mi] = [self._as_stream_arrays(raw_streams, sidx) for sidx in payload]
            elif mode == "global_slice":
                t_g, d_g = self._as_stream_arrays(raw_streams, payload)
                kernel_streams[mi] = [(t_g.copy(), d_sub) for d_sub in self._slice_global_per_subnet(d_g, gather_has_idx)]
            elif mode == "local_zoh":
                is_st = not isinstance(monitors[mi], AfferentCoupling)
                kernel_streams[mi] = [
                    self._zoh_local_stream(raw_streams, ir_specs, sidx, si, is_st, nstep, step_offset, x_start_list, is_wide)
                    for si, sidx in enumerate(payload)
                ]
        return kernel_streams

    def _drive_single_custom_py_subnet_monitor(
        self, mi: int, si: int, m, raw_triple: tuple, step_offset: int
    ) -> tuple:
        from tvb.simulator.monitors import AfferentCoupling

        _, data_s, ctavg_s = raw_triple
        state_key = ("custom_py", mi, si)
        runtime = self._bold_states.get(state_key)
        src_arr = ctavg_s if isinstance(m, AfferentCoupling) else data_s
        if runtime is None:
            mon_inst = copy.deepcopy(m)
            self._configure_py_monitor_instance(mon_inst, self._dt0, src_arr.shape)
            runtime = {"monitor": mon_inst, "step": int(step_offset)}
            self._bold_states[state_key] = runtime
        else:
            mon_inst = runtime["monitor"]
        ts_l, ds_l = [], []
        for step_idx, row in enumerate(src_arr, start=runtime["step"] + 1):
            res_s = mon_inst.sample(step_idx, row)
            if res_s is not None:
                ts_l.append(res_s[0])
                ds_l.append(res_s[1])
        runtime["step"] += len(src_arr)
        if ts_l:
            return (np.asarray(ts_l, dtype=np.float64), np.stack(ds_l).astype(np.float32))
        return (np.zeros(0, dtype=np.float64), np.empty((0,) + src_arr.shape[1:], dtype=np.float32))

    def _drive_custom_py_global_monitors(
        self, monitors: list, custom_py_indices: set, raw_outputs: list, step_offset: int, outputs: list
    ) -> None:
        if not custom_py_indices:
            return
        if self._bold_states is None:
            self._bold_states = {}
        for mi in sorted(custom_py_indices):
            m = monitors[mi]
            outputs[mi] = [
                self._drive_single_custom_py_subnet_monitor(mi, si, m, raw_triple, step_offset)
                for si, raw_triple in enumerate(raw_outputs)
            ]

    @staticmethod
    def _partition_py_fallback_monitors(monitors: list, kernel_streams: dict) -> tuple:
        from tvb.simulator.monitors import (
            AfferentCoupling, Bold, BoldRegionROI, GlobalAverage, Projection, Raw, SpatialAverage, SubSample, TemporalAverage,
        )

        apply_known_types = (Raw, SubSample, TemporalAverage, GlobalAverage, SpatialAverage, AfferentCoupling, Projection, Bold)
        custom_py_indices = set()
        proxy_mons = []
        for mi, m in enumerate(monitors):
            if mi in kernel_streams:
                use_orig = isinstance(m, (Raw, SubSample, Bold)) and not isinstance(m, (AfferentCoupling, BoldRegionROI)) and _is_stock_v2_monitor(m)
                proxy_mons.append(m if use_orig else Raw())
            elif isinstance(m, apply_known_types) and _is_stock_v2_monitor(m):
                proxy_mons.append(m)
            else:
                custom_py_indices.add(mi)
                proxy_mons.append(Raw())
        return proxy_mons, custom_py_indices

    def _unpack_py_fallback_global_outputs(
        self, monitors: list, plan_info: dict, raw_outputs: list, kernel_streams: dict,
        nstep: int, step_offset: int, is_wide: bool = False,
    ) -> list:
        cs = plan_info["chunk_size"]
        agg_raw = _aggregate_raw_outputs(raw_outputs, cs) if (cs > 1 and int(nstep) > 0) else raw_outputs
        proxy_mons, custom_py_indices = self._partition_py_fallback_monitors(monitors, kernel_streams)
        n_sn = len(self._subnet_names)
        host_shortcuts = {mi: stream for mi, stream in kernel_streams.items() if len(stream) == n_sn}
        outputs = _apply_monitors(
            agg_raw, proxy_mons, self._dt0, chunk_size=cs, monitor_data=None, subnet_infos=self._analysis.subnets,
            bold_states=self._bold_states,
            bold_raw_outputs=(raw_outputs if plan_info["has_py_bold"] else None),
            temporal_raw_outputs=(raw_outputs if plan_info["has_py_tavg"] else None),
            kernel_streams=(host_shortcuts or None), step1_raw_outputs=raw_outputs, step_offset=int(step_offset),
            is_wide=is_wide,
        )
        for mi, stream in kernel_streams.items():
            outputs[mi] = stream
        self._drive_custom_py_global_monitors(monitors, custom_py_indices, raw_outputs, step_offset, outputs)
        return outputs

    def _unpack_outputs(
        self,
        *,
        plan_info: dict,
        raw_streams: list,
        monitors: Optional[list],
        nstep: int,
        step_offset: int,
        x_start_list: List[np.ndarray],
        is_wide: bool = False,
    ):
        """Unpack C++ IR monitor streams + Python fallbacks into exact public return shapes."""
        from tvb.simulator.monitors import AfferentCoupling, Bold, BoldRegionROI, Raw, SubSample

        raw_outputs = self._unpack_raw_outputs_block(plan_info, raw_streams, nstep, step_offset, x_start_list, is_wide)
        subnet_results = self._unpack_subnet_recorder_results(plan_info, raw_streams, raw_outputs, nstep, step_offset)
        if monitors is None:
            if plan_info["sn_mons_map"] is not None:
                return [], subnet_results
            cs = plan_info["chunk_size"]
            if cs > 1 and int(nstep) > 0:
                raw_outputs = _aggregate_raw_outputs(raw_outputs, cs)
            return raw_outputs, subnet_results
        if len(monitors) == 0:
            return [], subnet_results
        kernel_streams = self._build_global_kernel_streams(plan_info, raw_streams, monitors, nstep, step_offset, x_start_list, is_wide)
        if not plan_info["py_global_indices"]:
            all_shortcut = all(
                isinstance(m, (Raw, SubSample, Bold)) and not isinstance(m, (AfferentCoupling, BoldRegionROI)) and _is_stock_v2_monitor(m)
                for m in monitors
            )
            if all_shortcut:
                dummy_raw = [(np.empty(0, dtype=np.float64), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)) for _ in self._subnet_names]
                outputs = _apply_monitors(
                    dummy_raw, monitors, self._dt0, chunk_size=plan_info["chunk_size"], monitor_data=None,
                    subnet_infos=self._analysis.subnets, bold_states=self._bold_states,
                    kernel_streams=(kernel_streams or None), step_offset=int(step_offset),
                    is_wide=is_wide,
                )
                return outputs, subnet_results
            return [kernel_streams[mi] for mi in range(len(monitors))], subnet_results
        return self._unpack_py_fallback_global_outputs(
            monitors, plan_info, raw_outputs, kernel_streams, nstep, step_offset, is_wide=is_wide,
        ), subnet_results

    def _build_monitor_sig(self, compiled_net, mon_plan, plan_info: dict) -> dict:
        """Build canonical snapshot monitor signature for strict resume verification."""
        return {
            "plan_hash": int(mon_plan.plan_hash),
            "network_hash": int(compiled_net.network_hash),
            "has_strict_global": bool(plan_info["has_strict_global"]),
            "has_strict_global_bw": bool(plan_info["has_strict_global_bw"]),
            "has_strict_local": bool(plan_info["has_strict_local"]),
            "checked_proj_key": plan_info["checked_proj_key"],
            "checked_proj_identities": dict(plan_info["checked_proj_identities"]),
            "subnet_voi_terms": [list(v) for v in self._voi_term_names],
        }

    @staticmethod
    def _pack_run_return(
        outputs,
        snap,
        subnet_results,
        return_snapshot: bool,
        has_subnet_monitors: bool,
    ):
        if not return_snapshot and not has_subnet_monitors:
            return outputs
        parts = [outputs]
        if return_snapshot:
            parts.append(snap)
        if has_subnet_monitors:
            parts.append(subnet_results)
        return tuple(parts)

    @staticmethod
    def _native_bold_meta_tuple(b_cm_obj, m_obj_cur) -> tuple:
        k_obj = getattr(m_obj_cur, "hrf_kernel", None)
        k_params_raw = getattr(k_obj, "parameters", None) or {}
        k_params = tuple(
            sorted((str(kp), tuple(float(x) for x in np.asarray(kv, dtype=np.float64).ravel())) for kp, kv in k_params_raw.items())
        )
        return (
            round(float(b_cm_obj.period), 12),
            round(float(getattr(m_obj_cur, "hrf_length", 0.0)), 12),
            type(k_obj),
            getattr(k_obj, "equation", None),
            k_params,
            tuple(int(v) for v in b_cm_obj.voi_indices),
            int(b_cm_obj.n_voi),
            int(b_cm_obj.n_space),
            int(b_cm_obj.n_out_modes),
        )

    def _validate_run_inputs(self, nstep: int, rng_mode: str, seed, noise_seeds, kwargs: dict):
        if "width" in kwargs:
            raise TypeError("CompiledCppSim.run() does not accept 'width'; pass width=... to CppBackend.compile() instead.")
        if isinstance(nstep, (bool, np.bool_)) or not isinstance(nstep, (int, np.integer)) or int(nstep) < 0:
            raise ValueError("nstep must be a non-negative integer")
        if rng_mode not in ("numpy", "philox"):
            raise ValueError(f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'.")
        eff_seed = self._validate_uint64_seed(seed, "seed") if seed is not None else None
        eff_noise_seeds = None
        if noise_seeds is not None:
            if self._width == 1:
                raise ValueError("noise_seeds is only supported when compiled with width > 1; pass seed=... for width == 1.")
            eff_noise_seeds = self._validate_noise_seeds(noise_seeds, self._width)
        return int(nstep), eff_seed, eff_noise_seeds

    def _collect_prior_w1_bold_states(self, runner, bold_spec_slots, bold_spec_monitors: dict) -> dict:
        saved = {}
        if hasattr(runner, "has_terminal_error") and runner.has_terminal_error():
            return saved
        cached_meta = getattr(self, "_cached_bold_mon_meta", {})
        for b_slot in bold_spec_slots:
            m_obj = bold_spec_monitors.get(b_slot)
            prev_ref = self._cached_bold_mon_refs.get(b_slot)
            if m_obj is not None and prev_ref is not None and prev_ref() is m_obj:
                try:
                    saved[b_slot] = (runner.export_monitor_bold_state(b_slot), cached_meta.get(b_slot))
                except Exception:
                    pass
        return saved

    def _collect_mismatched_prior_bold_states(self, bold_spec_slots, bold_spec_monitors: dict) -> dict:
        saved = {}
        if self._cached_runner is None or (hasattr(self._cached_runner, "has_terminal_error") and self._cached_runner.has_terminal_error()):
            return saved
        cached_meta = getattr(self, "_cached_bold_mon_meta", {})
        prev_by_mon = {}
        for prev_slot, prev_ref in self._cached_bold_mon_refs.items():
            pm = prev_ref()
            if pm is not None:
                try:
                    prev_by_mon[id(pm)] = (pm, self._cached_runner.export_monitor_bold_state(prev_slot), cached_meta.get(prev_slot))
                except Exception:
                    pass
        for b_slot in bold_spec_slots:
            m_obj = bold_spec_monitors.get(b_slot)
            if m_obj is not None and id(m_obj) in prev_by_mon and prev_by_mon[id(m_obj)][0] is m_obj:
                _, bst, prev_meta = prev_by_mon[id(m_obj)]
                saved[b_slot] = (bst, prev_meta)
        return saved

    def _obtain_w1_runner(
        self, compiled_net, mon_plan, plan_info: dict, cache_key: tuple, resuming: bool,
        allow_reuse: bool = True,
    ):
        bold_spec_monitors = plan_info.get("bold_spec_monitors") or {}
        if allow_reuse and self._cached_runner is not None and self._cached_key == cache_key:
            runner = self._cached_runner
            saved = {} if resuming else self._collect_prior_w1_bold_states(runner, plan_info["bold_spec_slots"], bold_spec_monitors)
            return runner, True, saved
        saved = {} if resuming else self._collect_mismatched_prior_bold_states(plan_info["bold_spec_slots"], bold_spec_monitors)
        return _cpp.ir.IrRunner(compiled_net, mon_plan), False, saved

    def _restore_w1_bold_stocks(self, runner, mon_plan, saved_bold_states: dict, bold_spec_monitors: dict) -> None:
        for b_slot, (bst, prev_meta) in saved_bold_states.items():
            try:
                cur_bst = runner.export_monitor_bold_state(b_slot)
                same_shape = (
                    np.asarray(cur_bst.hrf_stock).shape == np.asarray(bst.hrf_stock).shape
                    and np.asarray(cur_bst.interim_stock).shape == np.asarray(bst.interim_stock).shape
                )
                if not same_shape:
                    continue
                new_meta = self._native_bold_meta_tuple(mon_plan.monitors[b_slot], bold_spec_monitors.get(b_slot))
                if prev_meta is None or prev_meta == new_meta:
                    runner.set_monitor_bold_state(b_slot, bst.hrf_stock, bst.interim_stock, int(bst.m_step), int(bst.interim_count))
            except Exception:
                pass

    def _commit_w1_bold_cache_meta(self, runner, mon_plan, plan_info: dict, cache_key: tuple, reused_runner: bool) -> None:
        if not reused_runner:
            self._cached_key, self._cached_plan = cache_key, mon_plan
            self._cached_runner, self._cached_bold_slots = runner, plan_info["bold_spec_slots"]
        new_bold_refs, new_bold_meta = {}, {}
        for b_slot, m_obj in (plan_info.get("bold_spec_monitors") or {}).items():
            try:
                new_bold_refs[b_slot] = weakref.ref(m_obj)
                new_bold_meta[b_slot] = self._native_bold_meta_tuple(mon_plan.monitors[b_slot], m_obj)
            except (TypeError, IndexError):
                pass
        self._cached_bold_mon_refs = new_bold_refs
        self._cached_bold_mon_meta = new_bold_meta

    def _build_w1_snapshot(self, runner, compiled_net, monitor_sig: dict, plan_info: dict, rng_mode: str, seed: Optional[int]) -> dict:
        ckpt = runner.snapshot()
        snap = {
            "states": [np.asarray(runner.state(si), dtype=np.float32).copy() for si in range(len(self._subnet_names))],
            "step": int(runner.t_abs),
            "ir_checkpoint": bytes(ckpt.to_bytes()),
            "plan_hash": int(ckpt.plan_hash),
            "network_hash": int(compiled_net.network_hash),
            "monitor_sig": monitor_sig,
            "monitor_states": _copy_monitor_states(self._bold_states),
            "rng_mode": str(rng_mode),
            "seed": int(seed) if seed is not None else None,
            "width": 1,
            "dt0": float(self._dt0),
            "K_list": list(self._K_list),
        }
        if plan_info["checked_proj_key"] and plan_info["checked_proj_identities"]:
            snap[plan_info["checked_proj_key"]] = dict(plan_info["checked_proj_identities"])
        if self._has_stochastic and rng_mode == "numpy":
            snap["rng_states"] = [
                sn.scheme.noise.random_stream.get_state()
                for sn in self._network_set.subnets
                if isinstance(sn.scheme, (HeunStochastic, EulerStochastic))
            ]
        return snap

    def _resolve_run_mon_plan(
        self, compiled_net, plan_info: dict, nstep_i: int, monitors, subnet_monitors, rng_mode: str, seed
    ):
        ir = _cpp.ir
        proj_spec_monitors = plan_info.get("proj_spec_monitors") or {}
        has_seeded_proj_obs = self._width == 1 and seed is not None and any(
            getattr(pm, "obsnoise", None) is not None for pm in proj_spec_monitors.values()
        )
        if not has_seeded_proj_obs:
            return ir.plan_monitors(compiled_net, plan_info["ir_specs"])
        eff_specs = self._make_wide_lane_ir_specs(
            plan_info=plan_info, nstep=nstep_i, monitors=monitors, subnet_monitors=subnet_monitors,
            rng_mode=rng_mode, lane_idx=0, seed=seed, noise_seeds=None,
        )
        return ir.plan_monitors(compiled_net, eff_specs)

    def _prepare_w1_runner_state(
        self, runner, mon_plan, plan_info: dict, initial_states: Optional[list],
        resuming: bool, reused_runner: bool, saved_bold_states: dict, kwargs: dict,
    ) -> list:
        n_sn = len(self._subnet_names)
        if resuming:
            ckpt = kwargs.get("_resume_ckpt")
            runner.restore(ckpt) if kwargs.get("_resume_mode") == "full" else runner.restore_neural(ckpt)
            return [np.asarray(runner.state(si), dtype=np.float32).copy() for si in range(n_sn)]
        x_start_list = self._normalize_initial_states_w1(initial_states)
        if reused_runner:
            runner.reset()
        for si, x0 in enumerate(x_start_list):
            runner.set_initial_state(si, x0)
        self._restore_w1_bold_stocks(runner, mon_plan, saved_bold_states, plan_info.get("bold_spec_monitors") or {})
        return x_start_list

    def _run_width1(
        self, *, compiled_net, mon_plan, plan_info: dict, monitor_sig: dict, nstep_i: int,
        initial_states: Optional[list], monitors: Optional[list], subnet_monitors: Optional[dict],
        return_snapshot: bool, step_offset: int, resuming: bool, rng_mode: str, seed: Optional[int],
        progress, kwargs: dict,
    ):
        proj_spec_monitors_w1 = plan_info.get("proj_spec_monitors") or {}
        has_proj_obs_w1 = any(
            getattr(pm, "obsnoise", None) is not None
            for pm in proj_spec_monitors_w1.values()
        )
        has_live_proj_obs_w1 = bool(seed is None and has_proj_obs_w1)
        is_full_resume = resuming and kwargs.get("_resume_mode") == "full"
        cache_key = (
            int(compiled_net.network_hash),
            int(mon_plan.plan_hash),
            str(rng_mode),
            id(compiled_net) if self._has_discrete_stim else 0,
            bool(seed is not None and has_proj_obs_w1),
        )
        runner, reused_runner, saved_bold_states = self._obtain_w1_runner(
            compiled_net, mon_plan, plan_info, cache_key, resuming,
            allow_reuse=(is_full_resume or not has_live_proj_obs_w1),
        )
        x_start_list = self._prepare_w1_runner_state(
            runner, mon_plan, plan_info, initial_states, resuming, reused_runner, saved_bold_states, kwargs,
        )

        t_before_w1 = int(runner.t_abs)
        raw_streams = self._run_ir_runner(
            runner, compiled_net, nstep_i, rng_mode, resuming=resuming, x0_list=None,
            seed=seed, progress=progress, proj_spec_monitors=proj_spec_monitors_w1,
        )
        self._commit_w1_bold_cache_meta(runner, mon_plan, plan_info, cache_key, reused_runner)
        self._last_runner = runner
        outputs, subnet_results = self._unpack_outputs(
            plan_info=plan_info, raw_streams=raw_streams, monitors=monitors,
            nstep=int(runner.t_abs) - t_before_w1, step_offset=step_offset, x_start_list=x_start_list, is_wide=False,
        )
        if not return_snapshot:
            return self._pack_run_return(outputs, None, subnet_results, False, subnet_monitors is not None)
        snap = self._build_w1_snapshot(runner, compiled_net, monitor_sig, plan_info, rng_mode, seed)
        return self._pack_run_return(outputs, snap, subnet_results, True, subnet_monitors is not None)

    def run(
        self,
        nstep: int,
        chunk_size: int = None,
        initial_states: Optional[list] = None,
        monitors: Optional[list] = None,
        return_snapshot: bool = False,
        _step_offset: int = 0,
        _resuming: bool = False,
        rng_mode: str = "numpy",
        subnet_monitors: Optional[dict] = None,
        *,
        progress=None,
        seed: Optional[int] = None,
        noise_seeds: Optional[np.ndarray] = None,
        **kwargs,
    ):
        """Run the simulation for *nstep* master steps on the v2 IR engine.

        With no monitors returns a list per subnetwork of ``(times, data, ctavg)``.
        With monitors returns ``list[monitor][subnetwork]`` of ``(times, data)``.
        When *subnet_monitors* is provided, returns ``(outputs, subnet_results)``
        (or ``(outputs, snapshot, subnet_results)`` if *return_snapshot* is True).
        """
        nstep_i, seed, noise_seeds = self._validate_run_inputs(nstep, rng_mode, seed, noise_seeds, kwargs)
        if kwargs.get("_monitor_states") is not None:
            self._bold_states = _copy_monitor_states(kwargs["_monitor_states"])
        plan_info = self._plan_run(
            nstep=nstep_i, chunk_size=chunk_size, monitors=monitors, subnet_monitors=subnet_monitors, rng_mode=rng_mode, kwargs=kwargs,
        )
        if (plan_info["has_py_bold"] or plan_info["has_py_tavg"] or plan_info["need_py_sn_tavg"]) and self._bold_states is None:
            self._bold_states = {}

        _, compiled_net = self._get_compiled_net(rng_mode=rng_mode, total_steps=int(_step_offset) + nstep_i, seed_override=seed)
        mon_plan = self._resolve_run_mon_plan(compiled_net, plan_info, nstep_i, monitors, subnet_monitors, rng_mode, seed)
        monitor_sig = self._build_monitor_sig(compiled_net, mon_plan, plan_info)

        if self._width > 1:
            return self._run_wide(
                compiled_net=compiled_net, mon_plan=mon_plan, plan_info=plan_info, monitor_sig=monitor_sig,
                nstep=nstep_i, initial_states=initial_states, monitors=monitors, subnet_monitors=subnet_monitors,
                return_snapshot=return_snapshot, step_offset=int(_step_offset), resuming=_resuming,
                rng_mode=rng_mode, seed=seed, noise_seeds=noise_seeds, progress=progress,
                resume_ckpts=kwargs.get("_resume_ckpts"), resume_mode=kwargs.get("_resume_mode"),
            )
        return self._run_width1(
            compiled_net=compiled_net, mon_plan=mon_plan, plan_info=plan_info, monitor_sig=monitor_sig,
            nstep_i=nstep_i, initial_states=initial_states, monitors=monitors, subnet_monitors=subnet_monitors,
            return_snapshot=return_snapshot, step_offset=int(_step_offset), resuming=_resuming,
            rng_mode=rng_mode, seed=seed, progress=progress, kwargs=kwargs,
        )

    @staticmethod
    def _validate_uint64_seed(val, name: str = "seed") -> int:
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{name} must be an integer in [0, 2**64 - 1], got {val!r}")
        iv = int(val)
        if iv < 0 or iv > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f"{name} must be in [0, 2**64 - 1], got {iv!r}")
        return iv

    @staticmethod
    def _coerce_ndarray_noise_seeds(noise_seeds: np.ndarray, width: Optional[int]) -> list:
        if noise_seeds.ndim != 1 or (width is not None and noise_seeds.shape[0] != width):
            width_msg = f" of length {width}" if width is not None else ""
            raise ValueError(f"noise_seeds must be a 1D array{width_msg}, got shape {noise_seeds.shape}.")
        valid_dtype = not np.issubdtype(noise_seeds.dtype, np.bool_) and (
            np.issubdtype(noise_seeds.dtype, np.integer) or noise_seeds.dtype == object
        )
        if not valid_dtype:
            raise ValueError(f"noise_seeds must contain integers in [0, 2**64 - 1], got dtype {noise_seeds.dtype}.")
        return [noise_seeds[i] for i in range(noise_seeds.shape[0])]

    @classmethod
    def _coerce_raw_noise_seed_items(cls, noise_seeds, width: Optional[int]) -> list:
        if isinstance(noise_seeds, np.ndarray):
            return cls._coerce_ndarray_noise_seeds(noise_seeds, width)
        if isinstance(noise_seeds, (str, bytes, bytearray)):
            raise ValueError("noise_seeds must be a 1D sequence of uint64 integers.")
        try:
            raw_items = list(noise_seeds)
        except TypeError as exc:
            raise ValueError(f"noise_seeds must be a 1D sequence of uint64 integers, got {type(noise_seeds).__name__}.") from exc
        if width is not None and len(raw_items) != width:
            raise ValueError(f"noise_seeds must be a 1D array of length {width}, got length {len(raw_items)}.")
        return raw_items

    @classmethod
    def _validate_noise_seeds(cls, noise_seeds, width: Optional[int]) -> np.ndarray:
        """Validate 1D uint64 seeds without lossy NumPy coercion (R5-M2).

        Inspects original element types before conversion so mixed-magnitude
        uint64 lists (e.g. ``[0, 2**64 - 1, 22, 44]``) are accepted while mixed
        booleans (e.g. ``[True, 22, 33, 44]``) or floats are strictly rejected.
        """
        raw_items = cls._coerce_raw_noise_seed_items(noise_seeds, width)
        return np.array([cls._validate_uint64_seed(v, "noise_seeds entry") for v in raw_items], dtype=np.uint64)

    def _make_wide_lane_ir_specs(
        self,
        *,
        plan_info: dict,
        nstep: int,
        monitors,
        subnet_monitors,
        rng_mode: str,
        lane_idx: int,
        seed,
        noise_seeds,
    ):
        ir = _cpp.ir
        l_pi = self._plan_run(
            nstep=int(nstep),
            chunk_size=plan_info["chunk_size"],
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            rng_mode=rng_mode,
            kwargs={},
        )
        l_specs = list(l_pi["ir_specs"])
        l_rseed = (
            int(np.asarray(noise_seeds).ravel()[lane_idx])
            if noise_seeds is not None
            else int(seed)
        )
        for p_slot, p_mon in (l_pi.get("proj_spec_monitors") or {}).items():
            if getattr(p_mon, "obsnoise", None) is None:
                continue
            sp_p = l_specs[int(p_slot)]
            orig_s = int(sp_p.obsnoise.seed)
            sp_p.obsnoise.has_mt_state = False
            sp_p.obsnoise.init_eta = np.empty(0, dtype=np.float64)
            if rng_mode == "numpy" and hasattr(ir, "_mix_mt_seed"):
                sp_p.obsnoise.seed = int(
                    ir._mix_mt_seed(
                        l_rseed & 0xFFFFFFFFFFFFFFFF,
                        0,
                        int(p_slot),
                        orig_s & 0xFFFFFFFFFFFFFFFF,
                    )
                )
            elif hasattr(ir, "_philox4x32_sweep_key"):
                sp_p.obsnoise.seed = int(
                    ir._philox4x32_sweep_key(
                        l_rseed & 0xFFFFFFFFFFFFFFFF,
                        (orig_s ^ (int(p_slot) << 32)) & 0xFFFFFFFFFFFFFFFF,
                    )
                )
            else:
                sp_p.obsnoise.seed = (
                    (l_rseed ^ ((int(p_slot) + 1) * 0x9E3779B97F4A7C15) ^ orig_s)
                    & 0xFFFFFFFFFFFFFFFF
                )
        return l_specs

    def _default_subnet_base_seed(self) -> int:
        for sn in self._network_set.subnets:
            if isinstance(sn.scheme, (HeunStochastic, EulerStochastic)):
                sn_seed = getattr(sn.scheme.noise, "noise_seed", None)
                if sn_seed is not None:
                    return int(sn_seed)
        return 42

    def _replan_fast_sweep_proj_obs_specs(
        self, plan_info: dict, nstep: int, monitors, subnet_monitors, rng_mode: str
    ) -> list:
        f_pi = self._plan_run(
            nstep=int(nstep), chunk_size=plan_info["chunk_size"], monitors=monitors,
            subnet_monitors=subnet_monitors, rng_mode=rng_mode, kwargs={},
        )
        fast_specs = list(f_pi["ir_specs"])
        for p_slot, p_mon in (f_pi.get("proj_spec_monitors") or {}).items():
            if getattr(p_mon, "obsnoise", None) is not None:
                fast_specs[int(p_slot)].obsnoise.has_mt_state = False
                fast_specs[int(p_slot)].obsnoise.init_eta = np.empty(0, dtype=np.float64)
        return fast_specs

    def _prepare_fast_sweep_net_and_plan(
        self, *, compiled_net, mon_plan, plan_info: dict, nstep: int, step_offset: int,
        monitors, subnet_monitors, rng_mode: str, seed, noise_seeds,
    ) -> tuple:
        fast_cnet, fast_specs, fast_plan = compiled_net, plan_info["ir_specs"], mon_plan
        has_seed_ov = noise_seeds is not None or seed is not None
        has_proj_obs = any(
            getattr(pm, "obsnoise", None) is not None for pm in (plan_info.get("proj_spec_monitors") or {}).values()
        )
        need_replan = False
        if self._has_stochastic and has_seed_ov:
            fast_seed_ov = int(np.asarray(noise_seeds).ravel()[0]) if noise_seeds is not None else int(seed)
            _, fast_cnet = self._get_compiled_net(rng_mode=rng_mode, total_steps=step_offset + nstep, seed_override=fast_seed_ov)
            need_replan = True
        if has_proj_obs and has_seed_ov:
            fast_specs = self._replan_fast_sweep_proj_obs_specs(plan_info, nstep, monitors, subnet_monitors, rng_mode)
            need_replan = True
        if need_replan:
            fast_plan = _cpp.ir.plan_monitors(fast_cnet, fast_specs)
        return fast_cnet, fast_plan

    def _build_fast_sweep_config(self, sweep_ics, nstep: int, seed, noise_seeds, base_seed: int):
        ir = _cpp.ir
        W = self._width
        cfg = ir.SweepConfig()
        cfg.n_sweep, cfg.width, cfg.n_threads, cfg.n_steps = W, W, 1, int(nstep)
        cfg.retain_traces, cfg.overrides, cfg.initial_states, cfg.device = True, [], sweep_ics, "cpu"
        if noise_seeds is not None:
            cfg.row_seeds = [int(s) & 0xFFFFFFFFFFFFFFFF for s in np.asarray(noise_seeds).ravel()[:W]]
            cfg.shared_noise = False
            if hasattr(cfg, "has_seed"):
                cfg.has_seed = False
            return cfg
        cfg.seed = (int(seed) if seed is not None else base_seed) & 0xFFFFFFFFFFFFFFFF
        cfg.shared_noise = True
        if hasattr(cfg, "has_seed"):
            cfg.has_seed = seed is not None
        return cfg

    def _run_wide_fast_sweep(
        self, *, compiled_net, mon_plan, plan_info: dict, nstep: int, step_offset: int,
        initial_states, monitors, subnet_monitors, rng_mode: str, seed, noise_seeds, base_seed: int,
    ):
        W, n_sn = self._width, len(self._subnet_names)
        fast_cnet, fast_plan = self._prepare_fast_sweep_net_and_plan(
            compiled_net=compiled_net, mon_plan=mon_plan, plan_info=plan_info, nstep=nstep, step_offset=step_offset,
            monitors=monitors, subnet_monitors=subnet_monitors, rng_mode=rng_mode, seed=seed, noise_seeds=noise_seeds,
        )
        sweep_ics, per_lane_ics, _ = self._normalize_initial_states_wide(initial_states)
        cfg = self._build_fast_sweep_config(sweep_ics, nstep, seed, noise_seeds, base_seed)
        s_res = _cpp.ir.SweepRunner(fast_cnet, fast_plan, cfg).run()
        wide_streams = []
        for t_arr, d_arr in s_res.monitor_outputs:
            t_np = np.asarray(t_arr, dtype=np.float64)
            d_np = np.asarray(d_arr, dtype=np.float32)
            d_src = d_np[..., 0] if (d_np.ndim == 5 and d_np.shape[-1] == 1) else d_np
            wide_streams.append((t_np, np.ascontiguousarray(np.moveaxis(d_src, 0, -1))))

        outputs, subnet_results = self._unpack_outputs(
            plan_info=plan_info, raw_streams=wide_streams, monitors=monitors, nstep=nstep, step_offset=step_offset,
            x_start_list=[[per_lane_ics[l][si] for l in range(W)] for si in range(n_sn)], is_wide=True,
        )
        return self._pack_run_return(outputs, None, subnet_results, False, subnet_monitors is not None)

    def _build_single_wide_lane_runner(
        self, *, lane: int, compiled_net, mon_plan, plan_info: dict, nstep: int, step_offset: int,
        monitors, subnet_monitors, rng_mode: str, seed, noise_seeds, base_seed: int, has_seeded_proj_obs: bool,
    ) -> tuple:
        ir = _cpp.ir
        if self._has_stochastic and rng_mode == "philox":
            if noise_seeds is not None:
                l_seed = int(np.asarray(noise_seeds).ravel()[lane])
            elif seed is not None:
                l_seed = int(seed)
            else:
                l_seed = base_seed
            _, l_cnet = self._get_compiled_net(rng_mode=rng_mode, total_steps=step_offset + nstep, seed_override=l_seed)
        else:
            l_cnet = compiled_net
        l_specs = (
            self._make_wide_lane_ir_specs(
                plan_info=plan_info, nstep=int(nstep), monitors=monitors, subnet_monitors=subnet_monitors,
                rng_mode=rng_mode, lane_idx=lane, seed=seed, noise_seeds=noise_seeds,
            )
            if has_seeded_proj_obs else plan_info["ir_specs"]
        )
        l_plan = mon_plan if (l_cnet is compiled_net and l_specs is plan_info["ir_specs"]) else ir.plan_monitors(l_cnet, l_specs)
        return ir.IrRunner(l_cnet, l_plan), l_cnet

    def _build_wide_lane_runners(
        self, *, compiled_net, mon_plan, plan_info: dict, nstep: int, step_offset: int,
        monitors, subnet_monitors, rng_mode: str, seed, noise_seeds, base_seed: int,
    ):
        proj_spec_monitors = plan_info.get("proj_spec_monitors") or {}
        has_seeded_proj_obs = bool(
            (noise_seeds is not None or seed is not None)
            and any(getattr(pm, "obsnoise", None) is not None for pm in proj_spec_monitors.values())
        )
        runners, lane_cnets = [], []
        for lane in range(self._width):
            r_l, c_l = self._build_single_wide_lane_runner(
                lane=lane, compiled_net=compiled_net, mon_plan=mon_plan, plan_info=plan_info, nstep=nstep,
                step_offset=step_offset, monitors=monitors, subnet_monitors=subnet_monitors, rng_mode=rng_mode,
                seed=seed, noise_seeds=noise_seeds, base_seed=base_seed, has_seeded_proj_obs=has_seeded_proj_obs,
            )
            runners.append(r_l)
            lane_cnets.append(c_l)
        return runners, lane_cnets

    def _init_wide_lane_runners_state(
        self, runners: list, initial_states, resuming: bool, resume_ckpts, resume_mode
    ):
        n_sn, W = len(self._subnet_names), self._width
        if resuming:
            for lane, r in enumerate(runners):
                r.restore(resume_ckpts[lane]) if resume_mode == "full" else r.restore_neural(resume_ckpts[lane])
            return [[np.asarray(r.state(si), dtype=np.float32).copy() for r in runners] for si in range(n_sn)]
        _, per_lane_ics, _ = self._normalize_initial_states_wide(initial_states)
        for lane, r in enumerate(runners):
            for si, x0 in enumerate(per_lane_ics[lane]):
                r.set_initial_state(si, x0)
        return [[per_lane_ics[l][si] for l in range(W)] for si in range(n_sn)]

    def _snapshot_wide_live_py_rng(self, resuming: bool, seed, noise_seeds, live_numpy_rng: bool):
        from . import ir_adapters as _ir_adapters
        from tvb.simulator import integrators as tvb_integ

        saved_py_mt, saved_py_eta = {}, {}
        if resuming or seed is not None or noise_seeds is not None or not self._has_stochastic:
            return saved_py_mt, saved_py_eta
        for si, sn in enumerate(self._network_set.subnets):
            if not isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                continue
            nz = getattr(sn.scheme, "noise", None)
            if nz is None:
                continue
            if live_numpy_rng and getattr(nz, "random_stream", None) is not None:
                saved_py_mt[si] = _ir_adapters._extract_mt_state(nz.random_stream)
            ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
            if ntau > 0.0 and getattr(nz, "_eta", None) is not None:
                saved_py_eta[si] = np.ascontiguousarray(nz._eta, dtype=np.float64).ravel().copy()
        return saved_py_mt, saved_py_eta

    def _advance_wide_lane(
        self, r, l_cnet, lane: int, step_target: int, nstep: int, finalize_flag: bool, resuming: bool,
        live_numpy_rng: bool, saved_py_mt: dict, saved_py_eta: dict, cb_progress, rng_mode: str,
        seed, noise_seeds, progress,
    ):
        if not resuming and live_numpy_rng:
            for si, mt_st in saved_py_mt.items():
                r.set_mt_state(si, mt_st)
            for si, eta_arr in saved_py_eta.items():
                r.set_ou_eta(si, eta_arr)
            return self._advance_ir_runner_steps(r, step_target, cb_progress if lane == 0 else None, finalize_flag and (step_target == int(nstep) or lane > 0))
        lane_seed = None
        if noise_seeds is not None:
            lane_seed = int(np.asarray(noise_seeds).ravel()[lane])
        elif seed is not None:
            lane_seed = int(seed)
        return self._run_ir_runner(
            r, l_cnet, step_target, rng_mode, resuming=resuming, x0_list=None, seed=lane_seed,
            progress=(progress if lane == 0 else None), sync_noise=False, mt_seed_row=0,
            init_ou_etas=(saved_py_eta if lane_seed is None else None), proj_spec_monitors=None,
            finalize_on_complete=finalize_flag,
        )

    def _build_wide_snapshot(
        self, runners: list, lane_cnets: list, monitor_sig: dict, plan_info: dict, rng_mode: str, seed, noise_seeds
    ) -> dict:
        W, n_sn = self._width, len(self._subnet_names)
        ckpts = [r.snapshot() for r in runners]
        ckpt_bytes = [bytes(ck.to_bytes()) for ck in ckpts]
        snap = {
            "states": [
                np.ascontiguousarray(np.stack([np.asarray(r.state(si), dtype=np.float32) for r in runners], axis=-1))
                for si in range(n_sn)
            ],
            "step": int(runners[0].t_abs),
            "ir_checkpoint": ckpt_bytes[0],
            "ir_checkpoints": ckpt_bytes,
            "plan_hash": int(ckpts[0].plan_hash),
            "network_hash": int(lane_cnets[0].network_hash),
            "monitor_sig": monitor_sig,
            "monitor_states": _copy_monitor_states(self._bold_states),
            "rng_mode": str(rng_mode),
            "seed": int(seed) if seed is not None else None,
            "noise_seeds": [int(s) for s in np.asarray(noise_seeds).ravel()[:W]] if noise_seeds is not None else None,
            "width": int(W),
            "dt0": float(self._dt0),
            "K_list": list(self._K_list),
        }
        if plan_info["checked_proj_key"] and plan_info["checked_proj_identities"]:
            snap[plan_info["checked_proj_key"]] = dict(plan_info["checked_proj_identities"])
        return snap

    def _can_use_wide_fast_sweep(
        self, *, proj_spec_monitors: dict, return_snapshot: bool, resuming: bool,
        live_numpy_rng: bool, rng_mode: str, seed, noise_seeds, cb_progress,
    ) -> bool:
        if return_snapshot or resuming or live_numpy_rng or cb_progress is not None:
            return False
        has_live_ou_philox = (
            self._has_stochastic and rng_mode == "philox" and seed is None and noise_seeds is None
            and any(
                isinstance(sn.scheme, (HeunStochastic, EulerStochastic))
                and float(np.asarray(getattr(sn.scheme.noise, "ntau", 0.0)).ravel()[0]) > 0.0
                for sn in self._network_set.subnets
            )
        )
        if has_live_ou_philox:
            return False
        has_live_proj_obs = bool(
            seed is None and noise_seeds is None
            and any(getattr(pm, "obsnoise", None) is not None for pm in proj_spec_monitors.values())
        )
        return not has_live_proj_obs

    @staticmethod
    def _gather_wide_lane_streams(lane_streams: list, width: int) -> list:
        n_streams = len(lane_streams[0]) if lane_streams else 0
        wide_streams = []
        for sidx in range(n_streams):
            t_np = np.asarray(lane_streams[0][sidx][0], dtype=np.float64)
            d_list = [np.asarray(lane_streams[l][sidx][1], dtype=np.float32) for l in range(width)]
            if d_list[0].ndim == 4 and d_list[0].shape[-1] == 1:
                d_w = np.ascontiguousarray(np.concatenate(d_list, axis=-1))
            else:
                d_w = np.ascontiguousarray(np.stack(d_list, axis=-1))
            wide_streams.append((t_np, d_w))
        return wide_streams

    def _run_wide(
        self,
        *,
        compiled_net,
        mon_plan,
        plan_info: dict,
        monitor_sig: dict,
        nstep: int,
        initial_states: Optional[list],
        monitors: Optional[list],
        subnet_monitors,
        return_snapshot: bool,
        step_offset: int,
        resuming: bool,
        rng_mode: str,
        seed: Optional[int],
        noise_seeds: Optional[np.ndarray],
        progress,
        resume_ckpts,
        resume_mode,
    ):
        """Execute ``width > 1`` via ``ir.SweepRunner`` (or per-lane ``IrRunner`` for snapshots/resume)."""
        live_numpy_rng = self._has_stochastic and rng_mode == "numpy" and seed is None and noise_seeds is None
        base_seed = self._default_subnet_base_seed()
        proj_spec_monitors = plan_info.get("proj_spec_monitors") or {}
        cb_progress = self._wrap_progress(progress)

        if self._can_use_wide_fast_sweep(
            proj_spec_monitors=proj_spec_monitors, return_snapshot=return_snapshot, resuming=resuming,
            live_numpy_rng=live_numpy_rng, rng_mode=rng_mode, seed=seed, noise_seeds=noise_seeds, cb_progress=cb_progress,
        ):
            return self._run_wide_fast_sweep(
                compiled_net=compiled_net, mon_plan=mon_plan, plan_info=plan_info, nstep=nstep,
                step_offset=step_offset, initial_states=initial_states, monitors=monitors,
                subnet_monitors=subnet_monitors, rng_mode=rng_mode, seed=seed, noise_seeds=noise_seeds, base_seed=base_seed,
            )

        runners, lane_cnets = self._build_wide_lane_runners(
            compiled_net=compiled_net, mon_plan=mon_plan, plan_info=plan_info, nstep=nstep,
            step_offset=step_offset, monitors=monitors, subnet_monitors=subnet_monitors,
            rng_mode=rng_mode, seed=seed, noise_seeds=noise_seeds, base_seed=base_seed,
        )
        x_start_list = self._init_wide_lane_runners_state(runners, initial_states, resuming, resume_ckpts, resume_mode)
        saved_py_mt, saved_py_eta = self._snapshot_wide_live_py_rng(resuming, seed, noise_seeds, live_numpy_rng)

        lane_streams = []
        done_steps = int(nstep)
        r0 = runners[0]
        try:
            for lane, r in enumerate(runners):
                t_before = int(r.t_abs)
                step_target = int(nstep) if lane == 0 else done_steps
                finalize_flag = (done_steps == int(nstep)) if lane > 0 else True
                lane_streams.append(
                    self._advance_wide_lane(
                        r, lane_cnets[lane], lane, step_target, nstep, finalize_flag, resuming,
                        live_numpy_rng, saved_py_mt, saved_py_eta, cb_progress, rng_mode, seed, noise_seeds, progress,
                    )
                )
                if lane == 0:
                    done_steps = int(r.t_abs) - t_before
        finally:
            if seed is None and noise_seeds is None:
                self._sync_runner_back_to_py(r0, lane_cnets[0], rng_mode, proj_spec_monitors)
        self._last_runner = r0
        wide_streams = self._gather_wide_lane_streams(lane_streams, self._width)

        outputs, subnet_results = self._unpack_outputs(
            plan_info=plan_info, raw_streams=wide_streams, monitors=monitors, nstep=done_steps,
            step_offset=step_offset, x_start_list=x_start_list, is_wide=True,
        )
        if not return_snapshot:
            return self._pack_run_return(outputs, None, subnet_results, False, subnet_monitors is not None)
        snap = self._build_wide_snapshot(runners, lane_cnets, monitor_sig, plan_info, rng_mode, seed, noise_seeds)
        return self._pack_run_return(outputs, snap, subnet_results, True, subnet_monitors is not None)

    def _validate_resume_header_and_ckpt(self, snapshot: dict, nstep: int, rng_mode: Optional[str]):
        ir = _cpp.ir
        if not isinstance(snapshot, dict):
            raise ValueError("snapshot must be a dict returned by run(..., return_snapshot=True)")
        snap_rng = snapshot.get("rng_mode")
        if rng_mode is not None:
            eff_rng = rng_mode
        elif snap_rng is not None:
            eff_rng = str(snap_rng)
        else:
            eff_rng = "numpy"
        if eff_rng not in ("numpy", "philox"):
            raise ValueError(f"Unsupported rng_mode {eff_rng!r}; expected 'numpy' or 'philox'.")
        if snap_rng is not None and str(snap_rng) != str(eff_rng):
            raise ValueError(f"Incompatible snapshot rng_mode: requested {eff_rng!r}, snapshot recorded {snap_rng!r}")
        if isinstance(nstep, (bool, np.bool_)) or not isinstance(nstep, (int, np.integer)) or int(nstep) < 0:
            raise ValueError("nstep must be a non-negative integer")
        step = snapshot.get("step")
        if "step" not in snapshot or isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)) or not 0 <= int(step) <= np.iinfo(np.uint64).max:
            raise ValueError("Invalid snapshot step: expected an integer snapshot master tick in uint64 range")
        step_offset = int(step)
        raw_ckpt = snapshot.get("ir_checkpoint")
        if not isinstance(raw_ckpt, (bytes, bytearray)):
            raise ValueError("Invalid snapshot: missing 'ir_checkpoint' bytes")
        try:
            ckpt = ir.IrCheckpoint.from_bytes(bytes(raw_ckpt))
        except Exception as exc:
            raise ValueError(f"Corrupted snapshot ir_checkpoint: {exc}") from exc
        if int(ckpt.t_abs) != step_offset:
            raise ValueError(f"Snapshot step ({step_offset}) does not match checkpoint master tick ({int(ckpt.t_abs)}) (master cadence phase mismatch)")
        snap_width = snapshot.get("width", 1)
        if int(snap_width) != self._width:
            raise ValueError(f"Snapshot width ({snap_width}) does not match compiled width ({self._width})")
        return eff_rng, step_offset, ckpt

    def _resolve_resume_scalar_seed(self, snapshot: dict, kwargs: dict) -> None:
        snap_seed = snapshot.get("seed")
        if snap_seed is not None:
            snap_seed = self._validate_uint64_seed(snap_seed, "snapshot seed")
        req_raw = kwargs.get("seed")
        if req_raw is not None:
            req_seed = self._validate_uint64_seed(req_raw, "seed")
            if "seed" in snapshot and (snap_seed is None or req_seed != snap_seed):
                raise ValueError(f"Incompatible snapshot seed: requested {req_raw!r}, snapshot recorded {snap_seed!r}")
            kwargs["seed"] = req_seed
        elif snap_seed is not None:
            kwargs["seed"] = snap_seed

    def _resolve_resume_noise_seeds(self, snapshot: dict, kwargs: dict) -> None:
        snap_nseeds = snapshot.get("noise_seeds")
        snap_nseeds_arr = self._validate_noise_seeds(snap_nseeds, self._width) if snap_nseeds is not None else None
        req_ns_raw = kwargs.get("noise_seeds")
        if req_ns_raw is not None:
            if self._width == 1:
                raise ValueError("noise_seeds is only supported when compiled with width > 1")
            req_ns = self._validate_noise_seeds(req_ns_raw, self._width)
            if snap_nseeds_arr is None or not np.array_equal(req_ns, snap_nseeds_arr):
                raise ValueError("Incompatible snapshot noise_seeds: requested noise_seeds do not match snapshot")
            kwargs["noise_seeds"] = req_ns
        elif snap_nseeds_arr is not None:
            kwargs["noise_seeds"] = snap_nseeds_arr

    def _resolve_resume_seeds(self, snapshot: dict, kwargs: dict) -> None:
        self._resolve_resume_scalar_seed(snapshot, kwargs)
        self._resolve_resume_noise_seeds(snapshot, kwargs)

    def _validate_wide_resume_ckpts(self, snapshot: dict, ckpt, step_offset: int) -> Optional[list]:
        if self._width <= 1:
            return None
        raw_ckpts = snapshot.get("ir_checkpoints")
        if raw_ckpts is None:
            raise ValueError(f"Wide snapshot (width={self._width}) is missing required per-lane 'ir_checkpoints'")
        if len(raw_ckpts) != self._width:
            raise ValueError(f"Snapshot ir_checkpoints count ({len(raw_ckpts)}) != width ({self._width})")
        try:
            resume_ckpts = [_cpp.ir.IrCheckpoint.from_bytes(bytes(b)) for b in raw_ckpts]
        except Exception as exc:
            raise ValueError(f"Corrupted snapshot ir_checkpoints: {exc}") from exc
        if int(resume_ckpts[0].plan_hash) != int(ckpt.plan_hash) or int(resume_ckpts[0].network_hash) != int(ckpt.network_hash):
            raise ValueError("Snapshot lane 0 ir_checkpoints[0] does not match top-level ir_checkpoint")
        for lane_i, ck_l in enumerate(resume_ckpts):
            if int(ck_l.t_abs) != step_offset:
                raise ValueError(f"Snapshot lane {lane_i} checkpoint master tick ({int(ck_l.t_abs)}) does not match snapshot step ({step_offset}) (master cadence phase mismatch)")
        return resume_ckpts

    def _validate_resume_network_hashes(
        self, snapshot: dict, ckpt, resume_ckpts: Optional[list], rng_mode: str, total_steps: int, lane0_seed, eff_noise_seeds
    ):
        _, compiled_net = self._get_compiled_net(rng_mode=rng_mode, total_steps=total_steps, seed_override=lane0_seed)
        if int(ckpt.network_hash) != int(compiled_net.network_hash):
            raise ValueError("Incompatible snapshot: network topology or configuration mismatch")
        if "network_hash" in snapshot and int(snapshot["network_hash"]) != int(compiled_net.network_hash):
            raise ValueError("Incompatible snapshot: network_hash does not match compiled network")
        if resume_ckpts is None:
            return compiled_net, None
        lane_cnets_val = []
        for lane_i, ck_l in enumerate(resume_ckpts):
            if self._has_stochastic and rng_mode == "philox" and eff_noise_seeds is not None:
                l_seed = int(np.asarray(eff_noise_seeds).ravel()[lane_i])
                _, l_cnet = self._get_compiled_net(rng_mode=rng_mode, total_steps=total_steps, seed_override=l_seed)
            else:
                l_cnet = compiled_net
            if int(ck_l.network_hash) != int(l_cnet.network_hash):
                raise ValueError(f"Incompatible snapshot: lane {lane_i} network_hash does not match compiled network")
            lane_cnets_val.append(l_cnet)
        return compiled_net, lane_cnets_val

    @staticmethod
    def _select_resume_mode(
        ckpt, mon_plan, req_sig: dict, saved_sig: dict, has_requested_global: bool, has_requested_local: bool
    ) -> str:
        if int(mon_plan.plan_hash) == int(ckpt.plan_hash):
            return "full"
        if not has_requested_global and not has_requested_local:
            return "neural"
        if req_sig["has_strict_global"] or req_sig["has_strict_global_bw"] or saved_sig.get("has_strict_global") or saved_sig.get("has_strict_global_bw"):
            raise ValueError("Incompatible snapshot configuration: requested global monitors do not match snapshot monitor plan")
        if req_sig["has_strict_local"] or saved_sig.get("has_strict_local"):
            raise ValueError("Incompatible snapshot configuration: requested Recorder complete window monitors do not match snapshot monitor plan")
        return "neural"

    def _validate_single_wide_lane_plan_hash(
        self, lane_i: int, ck_l, l_cnet, compiled_net, mon_plan, ckpt,
        resume_mode: str, has_seeded_proj_obs_any: bool, plan_info: dict, nstep: int,
        monitors, subnet_monitors, rng_mode: str, eff_seed, eff_noise_seeds,
    ) -> None:
        if resume_mode != "full":
            if l_cnet is compiled_net and not has_seeded_proj_obs_any and int(ck_l.plan_hash) != int(ckpt.plan_hash):
                raise ValueError(f"Snapshot lane {lane_i} plan_hash ({int(ck_l.plan_hash)}) does not match lane 0 plan_hash ({int(ckpt.plan_hash)})")
            return
        if l_cnet is compiled_net and not has_seeded_proj_obs_any:
            expected_ph = int(mon_plan.plan_hash)
        else:
            l_specs_v = (
                self._make_wide_lane_ir_specs(
                    plan_info=plan_info, nstep=int(nstep), monitors=monitors, subnet_monitors=subnet_monitors,
                    rng_mode=rng_mode, lane_idx=lane_i, seed=eff_seed, noise_seeds=eff_noise_seeds,
                )
                if has_seeded_proj_obs_any else plan_info["ir_specs"]
            )
            expected_ph = int(_cpp.ir.plan_monitors(l_cnet, l_specs_v).plan_hash)
        if int(ck_l.plan_hash) != expected_ph:
            raise ValueError(f"Snapshot lane {lane_i} plan_hash ({int(ck_l.plan_hash)}) does not match expected monitor plan ({expected_ph})")

    def _validate_wide_lane_plan_hashes(
        self, resume_ckpts: Optional[list], lane_cnets_val: Optional[list], compiled_net, mon_plan, ckpt,
        resume_mode: str, has_seeded_proj_obs_any: bool, plan_info: dict, nstep: int,
        monitors, subnet_monitors, rng_mode: str, eff_seed, eff_noise_seeds,
    ) -> None:
        if resume_ckpts is None or lane_cnets_val is None:
            return
        for lane_i, (ck_l, l_cnet) in enumerate(zip(resume_ckpts, lane_cnets_val)):
            self._validate_single_wide_lane_plan_hash(
                lane_i, ck_l, l_cnet, compiled_net, mon_plan, ckpt, resume_mode,
                has_seeded_proj_obs_any, plan_info, nstep, monitors, subnet_monitors, rng_mode, eff_seed, eff_noise_seeds,
            )

    def _preflight_host_bold_tavg_compat(
        self, snapshot: dict, plan_info: dict, monitors, has_requested_global: bool, has_requested_local: bool
    ):
        snap_mon_states = snapshot.get("monitor_states")
        has_host_state = any(
            isinstance(k, tuple) and len(k) >= 1 and k[0] in ("bold", "temporal_average")
            for k in (snap_mon_states or {})
        )
        if (has_requested_global or has_requested_local) and (plan_info["has_py_bold"] or plan_info["has_py_tavg"] or has_host_state):
            _validate_host_monitor_snapshot_compat(
                monitors or [], snap_mon_states, self._n_voi_list, self._n_nodes_list, [int(nm) * int(self._width) for nm in self._n_modes_list],
                py_global_indices=plan_info["py_global_indices"], n_cvar_list=self._n_cvar_list,
                ctavg_modes_list=[int(self._n_modes_list[si]) * int(self._width) for si in range(len(self._n_modes_list))],
            )
        return snap_mon_states

    def _resolve_resume_lane0_seed(self, rng_mode: str, eff_seed, eff_noise_seeds):
        if not (self._width > 1 and self._has_stochastic and rng_mode == "philox"):
            return eff_seed
        if eff_noise_seeds is not None:
            return int(np.asarray(eff_noise_seeds).ravel()[0])
        return eff_seed if eff_seed is not None else self._default_subnet_base_seed()

    def _validate_resume_snapshot_sig(self, snapshot: dict, monitors) -> dict:
        saved_sig = snapshot.get("monitor_sig")
        if saved_sig is not None and not isinstance(saved_sig, dict):
            raise ValueError("Invalid snapshot monitor_sig")
        saved_sig = saved_sig or {}
        if not monitors and saved_sig.get("has_strict_global_bw"):
            raise ValueError("BalloonWindkessel resume requires the compatible global monitors")
        saved_voi_terms = saved_sig.get("subnet_voi_terms")
        if saved_voi_terms is not None and saved_voi_terms != [list(v) for v in self._voi_term_names]:
            raise ValueError("Incompatible snapshot configuration: observed VOI terms mismatch")
        return saved_sig

    def _build_resume_mon_plan_and_sig(
        self, snapshot: dict, compiled_net, plan_info: dict, nstep: int,
        monitors, subnet_monitors, rng_mode: str, eff_seed, eff_noise_seeds, has_seeded_proj_obs_any: bool,
    ) -> tuple:
        lane0_specs = (
            self._make_wide_lane_ir_specs(
                plan_info=plan_info, nstep=int(nstep), monitors=monitors, subnet_monitors=subnet_monitors,
                rng_mode=rng_mode, lane_idx=0, seed=eff_seed, noise_seeds=eff_noise_seeds,
            )
            if has_seeded_proj_obs_any else plan_info["ir_specs"]
        )
        mon_plan = _cpp.ir.plan_monitors(compiled_net, lane0_specs)
        req_sig = self._build_monitor_sig(compiled_net, mon_plan, plan_info)
        proj_key = req_sig.get("checked_proj_key")
        if proj_key and req_sig.get("checked_proj_identities") and snapshot.get(proj_key) != req_sig["checked_proj_identities"]:
            scope_lbl = "BalloonWindkessel" if proj_key == "bw_projection_identities" else "C++ co-clock global complete windows"
            raise ValueError(f"{scope_lbl} resume requires matching Projection snapshot identities")
        return mon_plan, req_sig

    def _prepare_resume_validation(
        self, snapshot: dict, nstep: int, chunk_size, monitors, rng_mode: Optional[str], subnet_monitors, kwargs: dict
    ) -> tuple:
        rng_mode, step_offset, ckpt = self._validate_resume_header_and_ckpt(snapshot, nstep, rng_mode)
        self._resolve_resume_seeds(snapshot, kwargs)
        resume_ckpts = self._validate_wide_resume_ckpts(snapshot, ckpt, step_offset)
        saved_sig = self._validate_resume_snapshot_sig(snapshot, monitors)

        eff_noise_seeds, eff_seed = kwargs.get("noise_seeds"), kwargs.get("seed")
        lane0_seed = self._resolve_resume_lane0_seed(rng_mode, eff_seed, eff_noise_seeds)
        compiled_net, lane_cnets_val = self._validate_resume_network_hashes(
            snapshot, ckpt, resume_ckpts, rng_mode, step_offset + int(nstep), lane0_seed, eff_noise_seeds
        )
        plan_info = self._plan_run(
            nstep=int(nstep), chunk_size=chunk_size, monitors=monitors, subnet_monitors=subnet_monitors, rng_mode=rng_mode, kwargs=kwargs,
        )
        has_seeded_proj_obs_any = bool(
            (eff_noise_seeds is not None or eff_seed is not None)
            and any(getattr(pm, "obsnoise", None) is not None for pm in (plan_info.get("proj_spec_monitors") or {}).values())
        )
        mon_plan, req_sig = self._build_resume_mon_plan_and_sig(
            snapshot, compiled_net, plan_info, nstep, monitors, subnet_monitors, rng_mode, eff_seed, eff_noise_seeds, has_seeded_proj_obs_any,
        )
        has_requested_global = bool(monitors)
        has_requested_local = bool(subnet_monitors) and any(
            subnet_monitors.values() if isinstance(subnet_monitors, dict) else subnet_monitors
        )
        resume_mode = self._select_resume_mode(ckpt, mon_plan, req_sig, saved_sig, has_requested_global, has_requested_local)
        if "plan_hash" in snapshot and int(snapshot["plan_hash"]) != int(ckpt.plan_hash):
            raise ValueError(f"Incompatible snapshot plan_hash ({int(snapshot['plan_hash'])}) does not match ir_checkpoint plan_hash ({int(ckpt.plan_hash)})")
        self._validate_wide_lane_plan_hashes(
            resume_ckpts, lane_cnets_val, compiled_net, mon_plan, ckpt, resume_mode,
            has_seeded_proj_obs_any, plan_info, nstep, monitors, subnet_monitors, rng_mode, eff_seed, eff_noise_seeds,
        )
        snap_mon_states = self._preflight_host_bold_tavg_compat(snapshot, plan_info, monitors, has_requested_global, has_requested_local)
        return rng_mode, step_offset, ckpt, resume_ckpts, resume_mode, snap_mon_states

    def resume(
        self,
        snapshot: dict,
        nstep: int,
        chunk_size: int = None,
        return_snapshot: bool = False,
        monitors: Optional[list] = None,
        rng_mode: Optional[str] = None,
        subnet_monitors: Optional[dict] = None,
        **kwargs,
    ):
        """Resume from a snapshot returned by :meth:`run`."""
        rng_mode, step_offset, ckpt, resume_ckpts, resume_mode, snap_mon_states = self._prepare_resume_validation(
            snapshot, nstep, chunk_size, monitors, rng_mode, subnet_monitors, kwargs
        )
        prev_bold_states = self._bold_states
        if monitors and snap_mon_states is not None:
            self._bold_states = _copy_monitor_states(snap_mon_states)
        succeeded = False
        try:
            res = self.run(
                int(nstep), chunk_size, initial_states=None, monitors=monitors, return_snapshot=return_snapshot,
                _step_offset=step_offset, _resuming=True, rng_mode=rng_mode, subnet_monitors=subnet_monitors,
                _resume_ckpt=ckpt, _resume_ckpts=resume_ckpts, _resume_mode=resume_mode, **kwargs,
            )
            succeeded = True
            return res
        except Exception:
            self._bold_states = prev_bold_states
            raise
        finally:
            if succeeded and self._bold_states:
                for runtime in self._bold_states.values():
                    if isinstance(runtime, dict) and runtime.get("from_snapshot"):
                        runtime["from_snapshot"] = False


class CppBackend:
    """SIMD C++ backend for mosaic NetworkSet simulations."""

    _CACHE_DIR = None

    _RUN_FN_CACHE = {}  # topology-key -> cached _run_network_fn token

    def __init__(self):
        # Kernel-side monitor engines (Bold HRF convolution, Raw/SubSample
        # collection) are on by default; disable to force the shared Python
        # reference path (used by the parity tests).
        self.enable_kernel_monitors = True

    # ---- cache / misc helpers ----

    @classmethod
    def get_cache_dir(cls):
        import os
        import tempfile
        from pathlib import Path
        if cls._CACHE_DIR is None:
            d = os.environ.get("TVB_CPP_CACHE_DIR")
            if d:
                cls._CACHE_DIR = Path(d)
            else:
                xdg = os.environ.get("XDG_CACHE_HOME")
                if xdg:
                    cls._CACHE_DIR = Path(xdg) / "tvb" / "cpp"
                else:
                    cls._CACHE_DIR = Path(tempfile.gettempdir()) / "tvb_cpp_cache"
            cls._CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return cls._CACHE_DIR

    @classmethod
    def clear_cache(cls):
        import shutil
        from . import ir_adapters as _ir_adapters, session_cache as _session_cache

        if cls._CACHE_DIR is not None:
            try:
                shutil.rmtree(cls._CACHE_DIR)
            except OSError:
                pass
        cls._CACHE_DIR = None
        cls._RUN_FN_CACHE.clear()
        expr_compiler.clear_custom_expr_cache()
        legacy_cache = getattr(_ir_adapters, "_CUSTOM_DFUN_CACHE", None)
        if legacy_cache is not None:
            legacy_cache.clear()
        _session_cache.clear_session_cache()

    @classmethod
    def _stim_estimate_mb(cls, sn_info, nstep):
        n_cvar = len(sn_info.model.cvar)
        n_bytes = n_cvar * sn_info.n_nodes * sn_info.n_modes * nstep * 4
        return n_bytes / (1024 * 1024)

    def _resolve_named_params(self, network_set, params):
        return _resolve_named_params(network_set, params)

    @staticmethod
    def _model_supported(name: str) -> bool:
        """Whether *name* has a kernel: hand-written, built-in generated, or ExprVm."""
        return _backend_models.model_supported(name, builtin_table=_builtin_model_table())

    @staticmethod
    def _packing_parm_names(model, meta) -> list:
        """Parameter names to pack, taken from the table the kernel came from."""
        return _backend_models.packing_parm_names(model, meta)

    @staticmethod
    def _check_dfun_signature(model, meta):
        """Raise when a model's dfun fingerprint differs from its kernel's."""
        _backend_models.check_dfun_signature(model, meta)

    def _model_key(self, model):
        """Return (model_id, n_parm, n_cvar, n_svar, parm_names) for *model*."""
        return _backend_models.model_key(model, builtin_table=_builtin_model_table())

    # ------------------------------------------------------------------
    # build / run (v2 typed IR engine)
    # ------------------------------------------------------------------

    def get_session(
        self,
        network_set: NetworkSet,
        monitors: Sequence[Any] = (),
        *,
        profile: Optional[Any] = None,
        rng_mode: str = "numpy",
    ):
        """Acquire a cached C++ ``NetworkSession`` for *network_set*."""
        from . import session_cache as _session_cache

        return _session_cache.get_or_create_session(
            network_set,
            monitors=monitors,
            profile=profile,
            rng_mode=rng_mode,
        )

    def compile(
        self,
        network_set: NetworkSet,
        print_source: bool = False,
        debug_nojit: bool = False,
        eager: bool = True,
        width: int = 1,
    ) -> CompiledCppSim:
        """Build the C++ v2 IR simulation for *network_set*.

        *width* is the SIMD lane count (batch members packed per lane):
        use 1 for single simulations, 4/8/16 for SIMD batch lanes.
        """
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.backend.mosaic_common import _validate_multi_dt

        if isinstance(width, (bool, np.bool_)) or width not in (1, 4, 8, 16):
            raise ValueError(
                f"Unsupported SIMD width {width!r}; expected one of (1, 4, 8, 16)."
            )
        width = int(width)
        _validate_multi_dt(network_set)

        ir = _cpp.ir
        session = None
        if not _network_has_discrete_stim(network_set):
            session = self.get_session(
                network_set,
                monitors=(),
                profile=ir.ScientificProfile.MosaicLegacy,
                rng_mode="numpy",
            )
            session.ensure_compiled()
            net_spec = session.network_spec
            compiled_net = session.compiled_network
        else:
            net_spec, _ = _ir_adapters.lower_mosaic_network(
                network_set,
                monitors=[],
                profile=ir.ScientificProfile.MosaicLegacy,
                nstep=0,
                rng_mode="numpy",
            )
            compiled_net = ir.compile_network(net_spec)

        key = (int(compiled_net.network_hash), width)
        token = self._RUN_FN_CACHE.get(key)
        if token is None:
            token = object()
            self._RUN_FN_CACHE[key] = token
        cc = CompiledCppSim(self, network_set, net_spec, compiled_net, width)
        cc._session = session
        cc._run_network_fn = token
        return cc

    def _validate_monitors(self, monitors, chunk_size):
        _backend_monitors.validate_monitors(monitors, chunk_size)

    @classmethod
    def _collect_projection_aliases(cls, network_set) -> set:
        return _backend_models.collect_projection_aliases(network_set)

    @classmethod
    def _check_structural_model_param(cls, model, raw_param: str, display_key: str) -> None:
        _backend_models.check_structural_model_param(model, raw_param, display_key)

    @classmethod
    def _validate_no_structural_sweep_params(cls, network_set, param_grid) -> None:
        """Raise ValueError upfront if any sweep key classifies as Structural."""
        _backend_models.validate_no_structural_sweep_params(network_set, param_grid)

    @classmethod
    def _validate_no_structural_sweep_descriptor(
        cls,
        network_set,
        sweep_descriptor,
        *,
        reject_derived_recompute: bool = False,
    ) -> None:
        """Raise ValueError upfront if any legacy sweep_descriptor entry is unsupported."""
        _backend_models.validate_no_structural_sweep_descriptor(
            network_set,
            sweep_descriptor,
            reject_derived_recompute=reject_derived_recompute,
        )

    def run_network(
        self,
        network_set: NetworkSet,
        nstep: int,
        chunk_size: int = None,
        print_source: bool = False,
        initial_states: Optional[list] = None,
        debug_nojit: bool = False,
        monitors: Optional[list] = None,
        rng_mode: str = "numpy",
        subnet_monitors: Optional[dict] = None,
        **kwargs,
    ):
        """Run a mosaic simulation on the C++ v2 IR backend.

        Equivalent to ``self.compile(network_set).run(nstep, ...)``.
        """
        if monitors is not None and any(isinstance(m, BalloonWindkessel) for m in monitors):
            # Reject unsupported topology before compiling a model that might
            # itself be unsupported. Compiled runs also check native geometry.
            if any(sn.model.number_of_modes != 1 for sn in network_set.subnets):
                raise NotImplementedError("BalloonWindkessel requires one source mode")
        width = kwargs.pop("width", 1)
        cn = self.compile(
            network_set, print_source=print_source, debug_nojit=debug_nojit, width=width
        )
        return cn.run(
            nstep, chunk_size, initial_states, monitors,
            rng_mode=rng_mode, subnet_monitors=subnet_monitors, **kwargs,
        )

    def run_ir(
        self,
        network_set,
        nstep: int,
        *,
        monitors: Optional[list] = None,
        initial_states: Optional[list] = None,
        rng_mode: str = "numpy",
        coupling_schedule=None,
        profile=None,
        subnet_monitors: Optional[dict] = None,
    ):
        """Execute *network_set* via the Layer 1-3 typed IR runner."""
        from . import ir_adapters as _ir_adapters

        ir_kwargs = {
            "initial_states": initial_states,
            "monitors": monitors,
            "rng_mode": rng_mode,
        }
        if coupling_schedule is not None:
            ir_kwargs["coupling_schedule"] = coupling_schedule
        if profile is not None:
            ir_kwargs["profile"] = profile
        if subnet_monitors is not None:
            ir_kwargs["subnet_monitors"] = subnet_monitors
        return _ir_adapters.run_mosaic_slice(network_set, int(nstep), **ir_kwargs)

    def sweep_ir(
        self,
        network_set,
        nstep: Optional[int] = None,
        param_grid=None,
        **kwargs,
    ):
        """Execute a parameter sweep on *network_set* via the Layer 4 IR sweep runner."""
        from . import ir_adapters as _ir_adapters

        return _ir_adapters.run_ir_sweep(network_set, nstep, param_grid, **kwargs)

    # ------------------------------------------------------------------
    # sweeps: multithreaded SIMD batches (lanes = sweep members)
    # ------------------------------------------------------------------

    _ONLINE_FEATURE_NAMES = (
        frozenset(
            sp.canonical_name
            for sp in _cpp.ir.list_features()
            if sp.supports_online
        )
        if hasattr(_cpp, "ir") and hasattr(_cpp.ir, "list_features")
        else frozenset({
            "mean", "var", "std", "min", "max", "rms", "abs_energy", "log_power",
            "average_power", "auc", "auc_trapz", "zero_crossing",
            "burstiness", "moments", "temporal_moments", "skewness", "kurtosis",
            "centroid", "temporal_centroid",
            "n_peaks", "first_peak_time", "mean_ibi",
            "fc_tril", "fc_fisher_z", "fc_summary", "fc_sc_corr",
            "fc_eigenspectrum", "fcd_summary", "kuramoto_sync", "stft_tokens",
            "psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments",
            "welch_psd", "spectral_centroid", "soft_peak_freq",
            "spectral_coherence", "band_coherence",
            "median", "mad", "median_abs_dev", "iqr", "entropy",
        })
    )

    @staticmethod
    def _split_sweep_features(features: Optional[list], want_traces: bool):
        str_feats, call_feats = [], []
        for f in (features or ()):
            if isinstance(f, str):
                str_feats.append(f)
            elif callable(f):
                call_feats.append(f)
            else:
                raise TypeError(f"Unsupported sweep feature {f!r}; expected a feature name string or callable.")
        if call_feats and not want_traces:
            raise ValueError(
                "Callable feature extractors require retain_traces=True with a "
                "trace monitor (e.g. monitor='tavg', 'raw', 'subsample', or 'bold'); "
                "cannot evaluate callables when traces are not retained."
            )
        return str_feats, call_feats

    @staticmethod
    def _make_v2_subnet_monitor_list(
        monitor: str, monitor_period: int, eff_bold_period: float, dt0: float, ta_period: float,
        cs: int, want_traces: bool, str_feats: list,
    ) -> Optional[list]:
        from tvb.simulator.monitors import Bold, Raw, SubSample, TemporalAverage

        if monitor == "tavg" and (want_traces or str_feats):
            return [TemporalAverage(period=ta_period)]
        if monitor == "raw":
            return [TemporalAverage(period=ta_period), Raw()] if (cs > 1 and want_traces) else [Raw()]
        if monitor == "subsample":
            sub_mon = SubSample(period=float(dt0) * int(monitor_period))
            return [TemporalAverage(period=ta_period), sub_mon] if want_traces else [sub_mon]
        if monitor == "bold":
            return [Bold(period=eff_bold_period)]
        if monitor == "features" or (monitor == "none" and str_feats):
            return [TemporalAverage(period=ta_period)]
        return None

    @classmethod
    def _build_v2_base_subnet_monitors(
        cls, subnets: list, monitor: str, monitor_period: int, eff_bold_period: float,
        dt0: float, cs: int, want_traces: bool, str_feats: list,
    ) -> dict:
        ta_period = float(dt0) * cs
        ir_subnet_monitors = {}
        for sn in subnets:
            mons = cls._make_v2_subnet_monitor_list(
                monitor, monitor_period, eff_bold_period, dt0, ta_period, cs, want_traces, str_feats
            )
            if mons is not None:
                ir_subnet_monitors[sn.name] = mons
        return ir_subnet_monitors

    @staticmethod
    def _collect_v2_primary_mon_indices(subnets: list, start_cursor: int, ir_subnet_monitors: dict) -> list:
        primary_mon_indices, mon_cursor = [], start_cursor
        for sn in subnets:
            sn_mons = ir_subnet_monitors.get(sn.name)
            if sn_mons:
                primary_mon_indices.append(mon_cursor)
                mon_cursor += len(sn_mons)
        return primary_mon_indices

    @classmethod
    def _build_v2_sweep_monitors(
        cls, subnets: list, monitor: str, monitor_period: int, eff_bold_period: float,
        dt0: float, cs: int, want_traces: bool, str_feats: list, bold_period: Optional[float], bw: Optional[dict],
    ):
        from tvb.simulator.monitors import Bold

        ir_monitors = []
        ir_subnet_monitors = cls._build_v2_base_subnet_monitors(
            subnets, monitor, monitor_period, eff_bold_period, dt0, cs, want_traces, str_feats
        )
        if bold_period is not None and monitor not in ("bold", "none", "features"):
            for sn in subnets:
                ir_subnet_monitors.setdefault(sn.name, []).append(Bold(period=eff_bold_period))
        if bw is not None:
            if bw.get("global") is not None:
                ir_monitors.append(bw["global"])
            for sname, bw_mon in (bw.get("local") or {}).items():
                ir_subnet_monitors.setdefault(sname, []).append(bw_mon)

        primary_mon_indices = cls._collect_v2_primary_mon_indices(subnets, len(ir_monitors), ir_subnet_monitors)
        if not ir_monitors and not ir_subnet_monitors:
            return [], None, primary_mon_indices
        return (ir_monitors or None), (ir_subnet_monitors or None), primary_mon_indices

    @staticmethod
    def _resolve_v2_sweep_seeds(subnets: list, seed, noise_seeds, rng_mode: Optional[str]):
        eff_row_seeds = CompiledCppSim._validate_noise_seeds(noise_seeds, None) if noise_seeds is not None else None
        eff_rng_mode = rng_mode if rng_mode is not None else "philox"
        if seed is not None:
            eff_seed = CompiledCppSim._validate_uint64_seed(seed, "seed")
        elif eff_row_seeds is not None and eff_row_seeds.size > 0:
            eff_seed = int(eff_row_seeds[0])
        elif eff_rng_mode == "numpy":
            eff_seed = None
        else:
            eff_seed = next(
                (
                    int(getattr(sn.scheme.noise, "noise_seed"))
                    for sn in subnets
                    if isinstance(sn.scheme, (HeunStochastic, EulerStochastic))
                    and getattr(sn.scheme.noise, "noise_seed", None) is not None
                ),
                42,
            )
        return eff_seed, eff_row_seeds, eff_rng_mode

    @staticmethod
    def _resolve_callable_feature_trace_source(
        res: "SweepResult", monitor: str, dt0: float, cs: int, monitor_period: int, eff_bold_period: float
    ) -> tuple:
        if monitor == "bold" and res.bold:
            return res.bold, eff_bold_period
        if monitor == "subsample" and res.raw:
            return res.raw, dt0 * int(monitor_period)
        if monitor == "raw" and res.raw:
            return res.raw, dt0
        return res.tavg, dt0 * cs

    @staticmethod
    def _eval_subnet_callable_features(
        sn_name: str, raw_trace, call_feats: list, fs_val: float, online_features: dict
    ) -> None:
        from . import features as _feat_mod

        arr = np.asarray(raw_trace)
        if arr.ndim == 5:
            arr_4d = arr[..., 0]
        elif arr.ndim == 4:
            arr_4d = arr
        else:
            return
        n_sw, _n_t, n_voi, _n_space = arr_4d.shape
        if n_sw == 0 or n_voi == 0:
            return
        sn_feats = online_features.setdefault(sn_name, {})
        for fn in call_feats:
            sample0 = np.asarray(_feat_mod.compute_feature(arr_4d[0, :, 0, :], fn, fs=fs_val), dtype=np.float64)
            buf = np.empty((n_sw, n_voi) + sample0.shape, dtype=np.float64)
            for si in range(n_sw):
                for vi in range(n_voi):
                    buf[si, vi] = _feat_mod.compute_feature(arr_4d[si, :, vi, :], fn, fs=fs_val)
            sn_feats[fn] = buf

    @classmethod
    def _eval_callable_sweep_features(
        cls, res: "SweepResult", call_feats: list, subnets: list, monitor: str,
        dt0: float, cs: int, monitor_period: int, eff_bold_period: float,
    ) -> None:
        if not call_feats:
            return
        trace_map, call_dt_samp = cls._resolve_callable_feature_trace_source(
            res, monitor, dt0, cs, monitor_period, eff_bold_period
        )
        if not trace_map:
            return
        if res.online_features is None:
            res.online_features = {}
        fs_val = (1.0 / call_dt_samp) if call_dt_samp > 0.0 else 1.0
        for sn in subnets:
            if sn.name in trace_map:
                cls._eval_subnet_callable_features(sn.name, trace_map[sn.name], call_feats, fs_val, res.online_features)

    @staticmethod
    def _resolve_sweep_v2_sampling_dt(
        monitor: str, dt0: float, cs: int, monitor_period: int, eff_bold_period: float
    ) -> float:
        if monitor == "bold":
            return eff_bold_period
        if monitor == "subsample":
            return dt0 * int(monitor_period)
        if monitor == "raw":
            return dt0
        return dt0 * cs

    @staticmethod
    def _resolve_sweep_v2_threads(n_workers: Optional[int]) -> int:
        if sys.platform == "emscripten":
            return 1
        return max(1, int(n_workers)) if n_workers is not None else 0

    @staticmethod
    def _build_v2_feat_params(str_feats: list, feature_params: Optional[dict], dt_samp: float) -> Optional[dict]:
        if not str_feats:
            return None
        feat_params = dict(feature_params) if feature_params is not None else {}
        feat_params.setdefault("fs", (1.0 / dt_samp) if dt_samp > 0.0 else 1.0)
        return feat_params

    def _sweep_v2(
        self,
        network_set,
        params,
        nstep: int,
        *,
        n_workers: Optional[int],
        monitor: str,
        monitor_period: int,
        bold_period: Optional[float],
        chunk_size: Optional[int],
        initial_states: Optional[list],
        node_indices: Optional[dict],
        width: int,
        progress: bool,
        features: Optional[list],
        noise_seeds: Optional[np.ndarray],
        shared_noise: bool,
        rng_mode: Optional[str],
        seed: Optional[int],
        bw: Optional[dict],
        retain_traces: bool,
        n_sweep: Optional[int] = None,
        feature_params: Optional[dict] = None,
        device: Optional[str] = None,
    ) -> "SweepResult":
        """Execute ``sweep(...)`` via Layer 4 ``ir_adapters.run_ir_sweep_result``."""
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.backend.mosaic_common import _validate_multi_dt

        dt0 = _validate_multi_dt(network_set)
        subnets = list(network_set.subnets)
        cs = int(chunk_size) if chunk_size is not None else 1
        eff_bold_period = float(bold_period) if bold_period is not None else 2000.0
        want_traces = bool(retain_traces) and monitor not in ("none", "features")
        str_feats, call_feats = self._split_sweep_features(features, want_traces)
        pass_monitors, pass_subnet_monitors, primary_mon_indices = self._build_v2_sweep_monitors(
            subnets, monitor, monitor_period, eff_bold_period, dt0, cs, want_traces, str_feats, bold_period, bw
        )
        eff_seed, eff_row_seeds, eff_rng_mode = self._resolve_v2_sweep_seeds(subnets, seed, noise_seeds, rng_mode)
        eff_threads = self._resolve_sweep_v2_threads(n_workers)
        dt_samp = self._resolve_sweep_v2_sampling_dt(monitor, dt0, cs, monitor_period, eff_bold_period)
        want_ctavg = bool(want_traces) and monitor in ("tavg", "raw", "subsample")
        if want_ctavg or not (str_feats and primary_mon_indices):
            fmis = None
        else:
            fmis = primary_mon_indices

        res = _ir_adapters.run_ir_sweep_result(
            network_set, int(nstep), params, monitors=pass_monitors, subnet_monitors=pass_subnet_monitors,
            initial_states=initial_states, width=int(width), n_threads=eff_threads, retain_traces=(want_traces or (bw is not None)),
            features=(str_feats or None), feature_params=self._build_v2_feat_params(str_feats, feature_params, dt_samp),
            feature_monitor_indices=fmis, shared_noise=(False if eff_row_seeds is not None else bool(shared_noise)),
            seed=eff_seed, row_seeds=eff_row_seeds, rng_mode=eff_rng_mode,
            profile=_cpp.ir.ScientificProfile.MosaicLegacy, progress=bool(progress), want_ctavg=want_ctavg,
            master_grid_zoh=True, master_clock_local=True, node_indices=node_indices, n_sweep=n_sweep,
            flush_partial_tail=True, prefer_raw_feature_monitor=(monitor in ("raw", "subsample")), device=device,
        )
        if not str(getattr(res, "backend", "")).startswith(("cpp-vulkan", "cpp-metal", "cpp-webgpu")):
            workers_disp = eff_threads if eff_threads > 0 else _default_workers()
            res.backend = f"cpp-simd(width={int(width)},workers={workers_disp})"
        self._eval_callable_sweep_features(res, call_feats, subnets, monitor, dt0, cs, monitor_period, eff_bold_period)
        return res

    @staticmethod
    def _unwrap_sweep_target(network_set, nstep, n_steps, simulation_length, rng_mode):
        from tvb.simulator.backend.mosaic_common import _is_classic_simulator, _is_mosaic_simulator

        if _is_classic_simulator(network_set):
            raise TypeError(
                "CppBackend.sweep() supports mosaic NetworkSet and mosaic.Simulator. "
                "For a classic tvb.simulator.Simulator, use "
                "tvb.simulator.backend.cpp.ir_adapters.run_ir_sweep(sim, ...) or tvb.simulator.fit.FitProblem(sim, ...)."
            )
        if _is_mosaic_simulator(network_set):
            msim = network_set
            if not getattr(msim, "_configured", False):
                msim.configure()
            network_set = msim.nets
            if nstep is None and n_steps is None and simulation_length is None and getattr(msim, "simulation_length", None) is not None and float(msim.simulation_length) > 0.0:
                simulation_length = float(msim.simulation_length)
            if rng_mode is None:
                rng_mode = str(getattr(msim, "rng_mode", "philox"))
        return network_set, simulation_length, rng_mode

    @staticmethod
    def _is_positive_int(val) -> bool:
        return not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer)) and int(val) > 0

    @staticmethod
    def _is_positive_finite(val) -> bool:
        try:
            return not isinstance(val, (bool, np.bool_)) and bool(np.isfinite(float(val))) and float(val) > 0
        except (TypeError, ValueError):
            return False

    @classmethod
    def _validate_sweep_scalar_args(cls, backend, width, monitor, chunk_size, monitor_period, bold_period, nstep, rng_mode, seed):
        if backend is not None and backend not in ("cpp", "auto"):
            raise ValueError(f"CppBackend.sweep() only supports backend='cpp' (or 'auto'), got {backend!r}")
        if monitor not in ("tavg", "raw", "subsample", "bold", "none", "features"):
            raise ValueError(f"Unsupported sweep monitor {monitor!r}; expected 'tavg', 'raw', 'subsample', 'bold', 'features', or 'none'.")
        if chunk_size is not None and not cls._is_positive_int(chunk_size):
            raise ValueError("chunk_size must be a positive integer")
        if not cls._is_positive_int(monitor_period):
            raise ValueError("monitor_period must be a positive integer")
        if bold_period is not None and not cls._is_positive_finite(bold_period):
            raise ValueError("bold_period must be positive")
        if not cls._is_positive_int(nstep):
            raise ValueError("nstep must be a positive integer")
        if rng_mode is not None and rng_mode not in ("philox", "numpy"):
            raise ValueError(f"Unsupported rng_mode {rng_mode!r}; expected 'philox' or 'numpy'.")
        if seed is None:
            return None
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        return int(seed)

    def _validate_sweep_feature_list(self, features) -> None:
        if features is None:
            return
        from . import features as _feat_mod
        for f in features:
            if isinstance(f, str):
                if f not in self._ONLINE_FEATURE_NAMES and f not in _feat_mod.ALL_FEATURES:
                    raise KeyError(f"unknown feature {f!r}; choices: {sorted(_feat_mod.ALL_FEATURES)}")
            elif not callable(f):
                raise TypeError(f"Unsupported sweep feature {f!r}; expected a feature name string or callable.")

    @staticmethod
    def _validate_sweep_bw(network_set, bw, features, monitor: str, bold_period) -> None:
        if bw is None:
            return
        if not isinstance(bw, dict) or not bw or set(bw) - {"global", "local"}:
            raise ValueError("bw must contain global and/or local placements")
        local_bw, global_bw = bw.get("local", {}), bw.get("global")
        if not isinstance(local_bw, dict) or (not local_bw and global_bw is None):
            raise ValueError("bw requires at least one global or local monitor")
        if set(local_bw) - {sn.name for sn in network_set.subnets}:
            raise ValueError("bw local contains unknown subnetwork names")
        if (global_bw is not None and not isinstance(global_bw, BalloonWindkessel)) or any(not isinstance(m, BalloonWindkessel) for m in local_bw.values()):
            raise TypeError("bw placements require BalloonWindkessel monitors")
        if monitor not in ("none", "tavg") or bold_period is not None or features:
            raise ValueError("bw supports only monitor='none' or 'tavg', without bold_period or features")

    def _validate_sweep_features_and_bw(self, network_set, features, bw, monitor: str, bold_period) -> None:
        self._validate_sweep_feature_list(features)
        self._validate_sweep_bw(network_set, bw, features, monitor, bold_period)

    def sweep(
        self,
        network_set,
        params,
        nstep: Optional[int] = None,
        *,
        backend: str = "cpp",
        n_workers: int = None,
        monitor: str = "tavg",
        monitor_period: int = 1,
        bold_period: Optional[float] = None,
        chunk_size: Optional[int] = None,
        initial_states: Optional[list] = None,
        node_indices: Optional[dict] = None,
        width: Optional[int] = None,
        progress: bool = False,
        features: Optional[list] = None,
        noise_seeds: Optional[np.ndarray] = None,
        shared_noise: bool = False,
        rng_mode: Optional[str] = None,
        seed: Optional[int] = None,
        bw: Optional[dict] = None,
        retain_traces: bool = True,
        n_steps: Optional[int] = None,
        simulation_length: Optional[float] = None,
        feature_params: Optional[dict] = None,
        device: Optional[str] = None,
    ) -> "SweepResult":
        """Run a parameter sweep as multithreaded SIMD batches.

        Each SIMD lane (width in ``{1, 4, 8, 16}``) carries one sweep member;
        lane groups run concurrently in Python threads (the C++ kernel releases
        the GIL).  Supports deterministic and stochastic sweeps (via C++
        Philox4x32-10), separable stimuli, ``monitor`` in
        ``('tavg', 'raw', 'subsample', 'bold', 'none', 'features')``,
        ``bold_period``, ``chunk_size``, ``retain_traces``, and optional
        streaming ``features``.  Executes all sweeps on the v2 typed IR
        ``SweepRunner`` engine.

        ``bw`` is an additive mapping with optional ``global`` BW monitor and
        ``local`` mapping from subnetwork names to BW monitors. Each monitor
        supplies its VOI, period and explicit finite drive calibration. BW
        currently coexists with ``monitor='none'`` or ``'tavg'`` only, without
        ``bold_period`` or features. It does not change HRF ``monitor='bold'``.
        Each BW result uses its own physical midpoint grid; sweep rows align
        with ``sweep_values`` and padded SIMD lanes are omitted.
        """
        from . import notebook as _nb_sugar
        from tvb.simulator.backend.mosaic_common import _resolve_sweep_steps, _validate_multi_dt

        network_set, simulation_length, rng_mode = self._unwrap_sweep_target(
            network_set, nstep, n_steps, simulation_length, rng_mode
        )
        nstep = _resolve_sweep_steps(
            lambda: _validate_multi_dt(network_set), nstep=nstep, n_steps=n_steps,
            simulation_length=simulation_length, default_nstep=100, min_steps=1,
        )
        _reject_balloon_windkessel_sweep(monitor, bold_period)
        if width is None or width == "auto":
            n_preview = len(next(iter(params.values()))) if isinstance(params, dict) and params else 1
            width = _nb_sugar.default_width(n_preview, network_set)
        if isinstance(width, bool) or width not in (1, 4, 8, 16):
            raise ValueError(f"Unsupported SIMD width {width!r}; expected one of (1, 4, 8, 16).")
        width = int(width)
        monitor = "none" if monitor is None else monitor
        seed = self._validate_sweep_scalar_args(backend, width, monitor, chunk_size, monitor_period, bold_period, nstep, rng_mode, seed)
        self._validate_sweep_features_and_bw(network_set, features, bw, monitor, bold_period)
        self._validate_no_structural_sweep_params(network_set, params)

        return self._sweep_v2(
            network_set, params, int(nstep), n_workers=n_workers, monitor=monitor, monitor_period=int(monitor_period),
            bold_period=bold_period, chunk_size=chunk_size, initial_states=initial_states, node_indices=node_indices,
            width=width, progress=bool(progress), features=features, noise_seeds=noise_seeds, shared_noise=shared_noise,
            rng_mode=rng_mode, seed=seed, bw=bw, retain_traces=bool(retain_traces), feature_params=feature_params, device=device,
        )

    @staticmethod
    def _reject_unsupported_run_sweep_monitors(monitors: dict, bold_period) -> None:
        _reject_balloon_windkessel_sweep(bold_period, *monitors.values())
        projection_names = {monitor.__name__.lower() for monitor in _REGIONAL_PROJECTION_MONITORS}
        has_proj = bool(projection_names.intersection(name.lower() for name in monitors)) or any(
            isinstance(m, _REGIONAL_PROJECTION_MONITORS) or (isinstance(m, str) and m.lower() in projection_names)
            for option in monitors.values()
            for m in (option if isinstance(option, (list, tuple)) else (option,))
        )
        if has_proj:
            raise NotImplementedError("C++ EEG/MEG/iEEG are not supported in sweeps")
        if bold_period is not None or monitors:
            raise NotImplementedError("run_sweep() does not support bold_period or monitor keyword arguments; use sweep() instead.")

    @staticmethod
    def _resolve_cfun_desc_target(desc: dict, proj_registry: list) -> str:
        from tvb.simulator.backend.mosaic_common import _lookup_projection_entry

        pname, pidx = str(desc["projection"]), int(desc.get("param_idx", 0))
        entry = _lookup_projection_entry(proj_registry, pname)
        if entry is None:
            raise ValueError(f"Projection '{pname}' not found in sweep")
        proj_obj = entry["proj"]
        if proj_obj.cfun is None:
            raise ValueError(f"Projection '{pname}' has cfun=None; cannot sweep cfun param_idx={pidx}")
        cfun_cls = type(proj_obj.cfun).__name__
        attr_name = next((aname for aname, idx in _CPP_CFUN_PARAM_ATTRS.get(cfun_cls, ()) if idx == pidx), None)
        if attr_name is None:
            raise ValueError(f"Unknown cfun param_idx={pidx} for projection '{pname}' ({cfun_cls})")
        return f"{entry['canonical']}.{attr_name}"

    @staticmethod
    def _resolve_proj_scale_desc_target(desc: dict, proj_registry: list) -> str:
        from tvb.simulator.backend.mosaic_common import _lookup_projection_entry

        pname = str(desc["projection"])
        entry = _lookup_projection_entry(proj_registry, pname)
        if entry is None:
            raise ValueError(f"Projection '{pname}' not found in sweep")
        return f"{entry['canonical']}.scale"

    @staticmethod
    def _resolve_nsig_desc_target(desc: dict) -> str:
        sname, svar, nidx = str(desc["subnet"]), desc.get("svar"), int(desc.get("node_idx", -1))
        suffix = f"[{nidx}]" if nidx != -1 else ""
        return f"{sname}.nsig.{svar}{suffix}" if svar else f"{sname}.nsig{suffix}"

    @classmethod
    def _resolve_single_run_sweep_target(cls, desc: dict, proj_registry: list) -> str:
        dtype = desc.get("type")
        if dtype == "cfun":
            return cls._resolve_cfun_desc_target(desc, proj_registry)
        if dtype == "proj_scale":
            return cls._resolve_proj_scale_desc_target(desc, proj_registry)
        if dtype == "nsig":
            return cls._resolve_nsig_desc_target(desc)
        simple_resolvers = {
            "stim_scale": lambda d: f"{str(d['subnet'])}.stim.{int(d.get('stim_idx', 0))}.scale",
            "model": lambda d: f"{d['subnet']}.{d['param']}",
            "noise_scale": lambda d: f"{d['subnet']}.noise_scale",
            "obsnoise_scale": lambda d: f"{d['monitor']}.obsnoise_scale",
        }
        fn = simple_resolvers.get(dtype)
        if fn is None:
            raise ValueError(
                f"Unsupported sweep_descriptor type {dtype!r}; expected one of "
                "'cfun', 'proj_scale', 'stim_scale', 'model', 'noise_scale', 'nsig', or 'obsnoise_scale'."
            )
        return fn(desc)

    @classmethod
    def _add_run_sweep_descriptor_entry(cls, desc: dict, vals_col: np.ndarray, proj_registry: list, param_grid: dict) -> None:
        from tvb.simulator.backend.mosaic_common import _lookup_projection_entry

        if desc.get("type") == "proj_cv":
            for pname in (desc.get("projections") or [desc["projection"]]):
                entry = _lookup_projection_entry(proj_registry, str(pname))
                if entry is None:
                    raise ValueError(f"Projection '{str(pname)}' not found in sweep")
                tk = f"{entry['canonical']}.cv"
                if tk in param_grid:
                    raise ValueError(f"Duplicate sweep target {tk!r} in sweep_descriptor.")
                param_grid[tk] = vals_col
            return
        target_key = cls._resolve_single_run_sweep_target(desc, proj_registry)
        if target_key in param_grid:
            raise ValueError(f"Duplicate sweep target {target_key!r} in sweep_descriptor.")
        param_grid[target_key] = vals_col

    @staticmethod
    def _validate_run_sweep_dims(network_set, nstep, chunk_size, width, n_sweeps: int) -> int:
        from . import notebook as _nb_sugar

        if isinstance(nstep, (bool, np.bool_)) or not isinstance(nstep, (int, np.integer)) or int(nstep) < 0:
            raise ValueError(f"nstep must be a non-negative integer, got {nstep!r}.")
        if chunk_size is not None and (isinstance(chunk_size, (bool, np.bool_)) or not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) < 1):
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
        if width is None:
            width = _nb_sugar.default_width(n_sweeps, network_set)
        elif isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)):
            raise ValueError(f"width must be an integer in (1, 4, 8, 16), got {width!r}.")
        width = int(width)
        if width not in (1, 4, 8, 16):
            raise ValueError(f"width must be one of (1, 4, 8, 16), got {width!r}.")
        return width

    def run_sweep(
        self,
        network_set,
        sweep_values: np.ndarray,
        nstep: int = 100,
        initial_states: Optional[list] = None,
        sweep_descriptor: Optional[list] = None,
        chunk_size: Optional[int] = None,
        bold_period: Optional[float] = None,
        print_source: bool = False,
        width: Optional[int] = None,
        device: Optional[str] = None,
        **monitors,
    ):
        """Legacy mosaic sweep entry point (executed via v2 IR SweepRunner)."""
        from tvb.simulator.backend.mosaic_common import _build_projection_registry

        self._reject_unsupported_run_sweep_monitors(monitors, bold_period)
        sweep_values = np.asarray(sweep_values, dtype=np.float32)
        if sweep_values.ndim == 1:
            sweep_values = sweep_values.reshape(-1, 1)
        elif sweep_values.ndim != 2:
            raise ValueError(f"sweep_values must be 1D or 2D, got shape {sweep_values.shape}.")

        proj_registry = _build_projection_registry(network_set)
        if sweep_descriptor is None:
            if network_set.projections:
                first_inter = next((e for e in proj_registry if e["is_inter"]), None)
                if first_inter is None:
                    raise ValueError("No inter-subnetwork projection found in projection registry.")
                sweep_descriptor = [{"type": "cfun", "projection": first_inter["canonical"], "param_idx": 0}]
            else:
                sweep_descriptor = []
        if len(sweep_descriptor) != int(sweep_values.shape[1]):
            raise ValueError(f"sweep_descriptor length ({len(sweep_descriptor)}) does not match sweep_values column count ({sweep_values.shape[1]}).")

        self._validate_no_structural_sweep_descriptor(network_set, sweep_descriptor, reject_derived_recompute=True)
        param_grid: dict = {}
        for d, desc in enumerate(sweep_descriptor):
            self._add_run_sweep_descriptor_entry(desc, np.ascontiguousarray(sweep_values[:, d], dtype=np.float32), proj_registry, param_grid)

        n_sweeps = int(sweep_values.shape[0])
        width = self._validate_run_sweep_dims(network_set, nstep, chunk_size, width, n_sweeps)
        res = self._sweep_v2(
            network_set, param_grid, int(nstep), n_workers=None, monitor="tavg", monitor_period=1,
            bold_period=None, chunk_size=(int(chunk_size) if chunk_size is not None else 1),
            initial_states=initial_states, node_indices=None, width=width, progress=False, features=None,
            noise_seeds=None, shared_noise=False, rng_mode=None, seed=None, bw=None,
            retain_traces=True, n_sweep=n_sweeps, device=device,
        )
        subnets = list(network_set.subnets)
        times = np.asarray(res.times, dtype=np.float64)
        return [
            [(times.copy(), np.asarray(res.tavg[sn.name][tid], dtype=np.float32), np.asarray(res.ctavg[sn.name][tid], dtype=np.float32)) for sn in subnets]
            for tid in range(n_sweeps)
        ]


def _default_workers():
    if sys.platform == "emscripten":
        return 1
    import os
    return max(1, (os.cpu_count() or 2) // 2)
