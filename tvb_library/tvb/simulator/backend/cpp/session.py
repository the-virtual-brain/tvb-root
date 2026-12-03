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

"""Persistent closed-loop C++ IR simulation sessions (``IrRunner`` / ``IrBatchRunner``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.simulator.backend.cpp._cpp import ir


@dataclass
class SessionStepResult:
    """Output of :meth:`CppSession.step` (supports unpacking ``monitors, state``)."""

    monitors: List[Tuple[np.ndarray, np.ndarray]]
    state: Optional[np.ndarray]
    t_abs: int

    def __iter__(self):
        yield self.monitors
        yield self.state

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int):
        if idx == 0:
            return self.monitors
        if idx == 1:
            return self.state
        raise IndexError(idx)


class CppSession:
    """Persistent closed-loop C++ simulation session wrapping ``IrRunner`` or ``IrBatchRunner``.

    Keeps delay history, adaptive state (e.g., CT-MHSA memory ``M``), and live
    monitors (e.g., ``BalloonWindkessel`` and ``EEG``) resident in C++ memory
    across consecutive environment interactions without recompiling.
    """

    def __init__(
        self,
        *,
        compiled_net: ir.CompiledNetwork,
        monitor_plan: ir.MonitorPlan,
        subnet_names: Sequence[str] = (),
        proj_names: Sequence[str] = (),
        batch_size: int = 1,
        batched_weights: bool = False,
        n_threads: int = 0,
        seed: Optional[int] = None,
        width: int = 0,
        default_initial_states: Optional[Sequence[np.ndarray]] = None,
        initial_states: Optional[Sequence[np.ndarray]] = None,
        projection_weights: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
    ) -> None:
        self.compiled_net = compiled_net
        self.monitor_plan = monitor_plan
        self.subnet_names = list(subnet_names)
        self.proj_names = list(proj_names)
        self._subnet_index: Dict[str, int] = {n: i for i, n in enumerate(self.subnet_names)}
        self._proj_index: Dict[str, int] = {n: i for i, n in enumerate(self.proj_names)}
        self.batch_size = max(1, int(batch_size))
        self.n_threads = int(n_threads)
        self.seed = seed
        self.width = int(width)
        self._closed = False
        self._derived_overrides: Dict[int, np.ndarray] = {}

        # Precompute CSR (row, col) coordinates so dense (n_rows, n_cols) or
        # (B, n_rows, n_cols) weights can be gathered cleanly even with structural epsilon padding.
        self._proj_csr: List[Tuple[np.ndarray, np.ndarray, int, int, int]] = []
        for proj in self.compiled_net.projections:
            indptr = np.asarray(proj.indptr, dtype=np.int32)
            indices = np.asarray(proj.indices, dtype=np.int32)
            n_rows = int(indptr.size - 1) if indptr.size > 0 else 0
            src_sn = self.compiled_net.subnets[int(proj.src_subnet)]
            n_cols = int(src_sn.hist_n_nodes)
            if n_rows > 0:
                counts = np.diff(indptr)
                rows = np.repeat(np.arange(n_rows, dtype=np.int32), counts)
            else:
                rows = np.empty((0,), dtype=np.int32)
            self._proj_csr.append((rows, indices, n_rows, n_cols, int(indices.size)))

        self._default_initial_states = self._normalize_default_ics(default_initial_states)
        use_batch = bool(self.batch_size > 1 or batched_weights or projection_weights is not None)
        self._is_batch = use_batch
        self._runner = self._build_runner(use_batch=use_batch)
        self.reset(initial_states=initial_states, projection_weights=projection_weights)

    def __enter__(self) -> "CppSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def t_abs(self) -> int:
        self._check_open()
        return int(self._runner.t_abs)

    @property
    def is_batched(self) -> bool:
        return self._is_batch

    def _check_open(self) -> None:
        if self._closed or self._runner is None:
            raise RuntimeError("CppSession is closed.")

    def _build_runner(self, *, use_batch: bool):
        if not use_batch:
            return ir.IrRunner(self.compiled_net, self.monitor_plan)
        cfg = ir.BatchConfig()
        cfg.batch_size = int(self.batch_size)
        if self.n_threads > 0:
            cfg.n_threads = int(self.n_threads)
        if self.width > 0:
            cfg.width = int(self.width)
        if self.seed is not None:
            cfg.seed = int(self.seed)
            cfg.has_seed = True
        return ir.IrBatchRunner(self.compiled_net, self.monitor_plan, cfg)

    def _normalize_default_ics(
        self, default_ics: Optional[Sequence[np.ndarray]]
    ) -> List[np.ndarray]:
        n_sn = len(self.compiled_net.subnets)
        if default_ics is None:
            return [
                np.zeros((sn.n_svar, sn.n_nodes, sn.n_modes), dtype=np.float32)
                for sn in self.compiled_net.subnets
            ]
        if len(default_ics) != n_sn:
            raise ValueError(
                f"Expected {n_sn} initial state arrays (one per subnet), got {len(default_ics)}"
            )
        return [np.ascontiguousarray(ic, dtype=np.float32) for ic in default_ics]

    def _resolve_subnet_idx(self, subnet_idx: Union[int, str]) -> int:
        if isinstance(subnet_idx, str):
            if subnet_idx not in self._subnet_index:
                raise KeyError(
                    f"Unknown subnet {subnet_idx!r}; available {self.subnet_names}"
                )
            si = self._subnet_index[subnet_idx]
        else:
            si = int(subnet_idx)
        n_sn = len(self.compiled_net.subnets)
        if not (0 <= si < n_sn):
            raise IndexError(f"subnet_idx {si} out of range [0, {n_sn})")
        return si

    def _resolve_proj_idx(self, proj_idx: Union[int, str]) -> int:
        if isinstance(proj_idx, str):
            if proj_idx not in self._proj_index:
                raise KeyError(
                    f"Unknown projection {proj_idx!r}; available {self.proj_names}"
                )
            pi = self._proj_index[proj_idx]
        else:
            pi = int(proj_idx)
        n_pr = len(self.compiled_net.projections)
        if not (0 <= pi < n_pr):
            raise IndexError(f"proj_idx {pi} out of range [0, {n_pr})")
        return pi

    def _coerce_init_state(self, si: int, arr: np.ndarray) -> np.ndarray:
        sn = self.compiled_net.subnets[si]
        x = np.asarray(arr, dtype=np.float32)
        shape3 = (int(sn.n_svar), int(sn.n_nodes), int(sn.n_modes))
        shape4 = (self.batch_size,) + shape3
        if not self._is_batch:
            if x.ndim == 4 and x.shape[0] == 1 and x.shape[1:] == shape3:
                x = x[0]
            if x.shape != shape3:
                raise ValueError(
                    f"Subnet {si}: expected initial state shape {shape3}, got {x.shape}"
                )
            return np.ascontiguousarray(x, dtype=np.float32)
        if x.shape == shape3 or x.shape == shape4:
            return np.ascontiguousarray(x, dtype=np.float32)
        raise ValueError(
            f"Subnet {si}: expected initial state shape {shape3} or {shape4}, got {x.shape}"
        )

    def _coerce_proj_weights(self, pi: int, weights: Any) -> np.ndarray:
        rows, cols, n_rows, n_cols, nnz = self._proj_csr[pi]
        w = np.asarray(weights, dtype=np.float32)
        B = self.batch_size
        if w.ndim == 1 and w.size == nnz:
            vec = np.broadcast_to(w[None, :], (B, nnz))
        elif w.ndim == 2 and w.shape == (B, nnz) and (B, nnz) != (n_rows, n_cols):
            vec = w
        elif w.ndim == 2 and w.shape == (n_rows, n_cols):
            gathered = w[rows, cols]
            vec = np.broadcast_to(gathered[None, :], (B, nnz))
        elif w.ndim == 3 and w.shape == (B, n_rows, n_cols):
            vec = w[:, rows, cols]
        else:
            raise ValueError(
                f"Projection {pi}: cannot coerce weights of shape {w.shape} "
                f"to CSR shape ({n_rows}, {n_cols}) / (B={B}, nnz={nnz})"
            )
        return np.ascontiguousarray(vec, dtype=np.float32)

    def reset(
        self,
        initial_states: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
        *,
        projection_weights: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
    ) -> "CppSession":
        """Reset C++ runner, delay ring buffers, monitors, and optional initial state / weights."""
        self._check_open()
        if projection_weights is not None and not self._is_batch:
            self._is_batch = True
            self._runner = self._build_runner(use_batch=True)

        self._runner.reset()
        self._derived_overrides.clear()
        n_sn = len(self.compiled_net.subnets)
        for si in range(n_sn):
            self._runner.clear_coupling_drive(si)
            self._runner.clear_node_mask(si)

        if self._is_batch:
            for pi in range(len(self.compiled_net.projections)):
                self._runner.clear_projection_weights_batch(pi)

        if initial_states is None:
            ics = self._default_initial_states
        elif isinstance(initial_states, np.ndarray):
            if n_sn != 1:
                raise ValueError(
                    f"Network has {n_sn} subnets; pass a sequence of {n_sn} initial state arrays"
                )
            ics = [initial_states]
        else:
            ics = list(initial_states)
            if len(ics) != n_sn:
                raise ValueError(f"Expected {n_sn} initial state arrays, got {len(ics)}")

        for si, ic in enumerate(ics):
            coerced = self._coerce_init_state(si, ic)
            if self._is_batch:
                self._runner.set_initial_states(si, coerced)
            else:
                self._runner.set_initial_state(si, coerced)

        if projection_weights is not None:
            self.update_weights(projection_weights=projection_weights)
        return self

    def update_weights(
        self,
        *,
        derived_data: Optional[Any] = None,
        projection_weights: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
        subnet_idx: Union[int, str] = 0,
        proj_idx: Union[int, str] = 0,
    ) -> None:
        """Hot-swap subnet derived weights (e.g., ``W_Q/W_K/W_V/W_Y``) or projection weights."""
        self._check_open()
        if derived_data is not None:
            si = self._resolve_subnet_idx(subnet_idx)
            sn = self.compiled_net.subnets[si]
            if hasattr(derived_data, "pack_cpp_derived_data"):
                arr = np.ascontiguousarray(
                    derived_data.pack_cpp_derived_data(n_nodes=int(sn.n_nodes)),
                    dtype=np.float32,
                ).ravel()
            else:
                arr = np.ascontiguousarray(derived_data, dtype=np.float32).ravel()
            self._runner.update_derived_data(si, arr)
            self._derived_overrides[si] = arr.copy()

        if projection_weights is not None:
            if not self._is_batch:
                if int(self._runner.t_abs) > 0:
                    raise RuntimeError(
                        "Cannot switch a non-batched CppSession (IrRunner) to mutable "
                        "projection_weights after t_abs > 0 because delay ring history, "
                        "drives, and live monitor states cannot be migrated mid-run. "
                        "Pass batched_weights=True or initial projection_weights=... at "
                        "session construction, or call reset(projection_weights=...)."
                    )
                saved_states = [
                    np.asarray(self._runner.state(si), dtype=np.float32).copy()
                    for si in range(len(self.compiled_net.subnets))
                ]
                self._is_batch = True
                self._runner = self._build_runner(use_batch=True)
                self._runner.reset()
                for si, ov in self._derived_overrides.items():
                    self._runner.update_derived_data(si, ov)
                for si, st in enumerate(saved_states):
                    self._runner.set_initial_states(si, st)

            if isinstance(projection_weights, (list, tuple)):
                if len(projection_weights) != len(self.compiled_net.projections):
                    raise ValueError(
                        f"Expected {len(self.compiled_net.projections)} projection weight arrays, "
                        f"got {len(projection_weights)}"
                    )
                for pi, pw in enumerate(projection_weights):
                    if pw is not None:
                        self._runner.set_projection_weights_batch(
                            pi, self._coerce_proj_weights(pi, pw)
                        )
            else:
                pi = self._resolve_proj_idx(proj_idx)
                self._runner.set_projection_weights_batch(
                    pi, self._coerce_proj_weights(pi, projection_weights)
                )

    def clear_drive(self, subnet_idx: Union[int, str] = 0) -> None:
        self._check_open()
        si = self._resolve_subnet_idx(subnet_idx)
        self._runner.clear_coupling_drive(si)

    def set_node_mask(self, mask: np.ndarray, subnet_idx: Union[int, str] = 0) -> None:
        """Apply a per-region activity mask ``(n_nodes,)`` or ``(B, n_nodes)`` cleanly in C++."""
        self._check_open()
        si = self._resolve_subnet_idx(subnet_idx)
        sn = self.compiled_net.subnets[si]
        N = int(sn.n_nodes)
        arr = np.asarray(mask, dtype=np.float32)
        if not self._is_batch:
            if arr.ndim == 2 and arr.shape == (1, N):
                arr = arr[0]
            if arr.shape != (N,):
                raise ValueError(f"Expected node mask shape {(N,)}, got {arr.shape}")
        else:
            if arr.shape not in ((N,), (self.batch_size, N)):
                raise ValueError(
                    f"Expected node mask shape {(N,)} or {(self.batch_size, N)}, got {arr.shape}"
                )
        self._runner.set_node_mask(si, np.ascontiguousarray(arr, dtype=np.float32))

    def clear_node_mask(self, subnet_idx: Union[int, str] = 0) -> None:
        self._check_open()
        si = self._resolve_subnet_idx(subnet_idx)
        self._runner.clear_node_mask(si)

    def get_state(
        self,
        *,
        subnet_idx: Union[int, str] = 0,
        slice_svars: Optional[Union[slice, Tuple[int, int]]] = None,
    ) -> np.ndarray:
        """Read full state or a contiguous state-variable slice without Python copies inside C++."""
        self._check_open()
        si = self._resolve_subnet_idx(subnet_idx)
        sn = self.compiled_net.subnets[si]
        if slice_svars is None:
            return np.asarray(self._runner.state(si), dtype=np.float32)
        if isinstance(slice_svars, slice):
            start, stop, step = slice_svars.indices(int(sn.n_svar))
            if step != 1:
                raise ValueError("slice_svars requires step=1")
            sv_begin, sv_end = int(start), int(stop)
        else:
            sv_begin, sv_end = int(slice_svars[0]), int(slice_svars[1])
        return np.asarray(self._runner.get_svar_slice(si, sv_begin, sv_end), dtype=np.float32)

    def step(
        self,
        n_steps: int = 1,
        *,
        drive: Optional[np.ndarray] = None,
        drain_monitors: bool = True,
        slice_svars: Optional[Union[slice, Tuple[int, int]]] = None,
        subnet_idx: Union[int, str] = 0,
    ) -> SessionStepResult:
        """Advance persistent C++ session by ``n_steps`` micro-steps."""
        self._check_open()
        si = self._resolve_subnet_idx(subnet_idx)
        sn = self.compiled_net.subnets[si]

        if drive is not None:
            d = np.asarray(drive, dtype=np.float32)
            C = int(sn.n_cvar)
            N = int(sn.n_nodes)
            M = int(sn.n_modes)
            if not self._is_batch:
                if d.ndim == 2 and d.shape == (C, N) and M == 1:
                    d = d[:, :, None]
                elif d.ndim == 4 and d.shape[0] == 1 and d.shape[1:] == (C, N, M):
                    d = d[0]
                if d.shape != (C, N, M):
                    raise ValueError(
                        f"Expected drive shape {(C, N, M)}, got {d.shape}"
                    )
            else:
                if d.ndim == 2 and d.shape == (C, N) and M == 1:
                    d = d[:, :, None]
                elif d.ndim == 3 and d.shape == (self.batch_size, C, N) and M == 1:
                    d = d[:, :, :, None]
                elif d.shape not in ((C, N, M), (self.batch_size, C, N, M)):
                    raise ValueError(
                        f"Expected drive shape {(C, N, M)} or {(self.batch_size, C, N, M)}, got {d.shape}"
                    )
            self._runner.set_coupling_drive(si, np.ascontiguousarray(d, dtype=np.float32))

        steps_int = int(n_steps)
        if steps_int < 0:
            raise ValueError(f"n_steps must be >= 0, got {steps_int}")
        if steps_int > 0:
            self._runner.advance(steps_int)
            if self._runner.has_terminal_error():
                raise RuntimeError("C++ session runner encountered a terminal/non-finite error.")

        mons: List[Tuple[np.ndarray, np.ndarray]] = []
        if drain_monitors:
            raw_drained = self._runner.drain()
            mons = [(np.asarray(t), np.asarray(arr)) for t, arr in raw_drained]

        st_out = (
            self.get_state(subnet_idx=si, slice_svars=slice_svars)
            if slice_svars is not None
            else None
        )
        return SessionStepResult(monitors=mons, state=st_out, t_abs=int(self._runner.t_abs))

    def close(self) -> None:
        """Release the underlying C++ runner and buffers."""
        self._runner = None
        self._closed = True

    @classmethod
    def from_classic_simulator(
        cls,
        sim,
        *,
        batch_size: int = 1,
        projection_weights: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
        n_threads: int = 0,
        seed: Optional[int] = None,
        width: int = 0,
        initial_states: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
    ) -> "CppSession":
        from tvb.simulator.backend.cpp.ir_adapters import (
            lower_classic_simulator,
            resolve_classic_coupling_schedule,
            resolve_classic_profile,
        )

        sim._reject_balloon_windkessel()
        if getattr(sim, "backend", None) != "cpp":
            raise ValueError(
                f"Persistent C++ sessions require Simulator(..., backend='cpp'), got {sim.backend!r}"
            )
        if (
            getattr(sim, "number_of_nodes", None) is None
            or getattr(sim, "history", None) is None
        ):
            sim.configure()

        profile, _ = resolve_classic_profile(getattr(sim, "scientific_profile", "classic_compat"))
        csched, _ = resolve_classic_coupling_schedule(getattr(sim, "coupling_schedule", "once_per_step"))
        net_spec, mon_specs, _ = lower_classic_simulator(
            sim,
            n_steps=1,
            profile=profile,
            coupling_schedule=csched,
            rng_mode=getattr(sim, "rng_mode", "numpy"),
        )
        compiled_net = ir.compile_network(net_spec)
        mon_plan = ir.plan_monitors(compiled_net, mon_specs)

        cur_state = getattr(sim, "current_state", None)
        if cur_state is not None and np.all(np.isfinite(cur_state)):
            default_ics = [np.ascontiguousarray(cur_state, dtype=np.float32)]
        else:
            default_ics = None

        ics_seq = [initial_states] if isinstance(initial_states, np.ndarray) else initial_states
        sess = cls(
            compiled_net=compiled_net,
            monitor_plan=mon_plan,
            subnet_names=[sn.name for sn in net_spec.subnets],
            proj_names=[pr.name for pr in net_spec.projections],
            batch_size=batch_size,
            batched_weights=(projection_weights is not None),
            n_threads=n_threads,
            seed=seed,
            width=width,
            default_initial_states=default_ics,
            initial_states=ics_seq,
            projection_weights=projection_weights,
        )

        # Preserve non-constant classic history / non-zero step when inheriting from an active sim.
        sim_hist = getattr(sim, "history", None)
        init_step = int(getattr(sim, "current_step", 0))
        has_hist_buf = (
            initial_states is None
            and sim_hist is not None
            and getattr(sim_hist, "buffer", None) is not None
            and np.asarray(sim_hist.buffer).size > 0
        )
        if has_hist_buf:
            hb = np.asarray(sim_hist.buffer, dtype=np.float32)
            non_const_hist = (
                hb.shape[0] > 1 and not np.allclose(hb, hb[0:1], rtol=0.0, atol=0.0)
            )
            if init_step > 0 or non_const_hist:
                if sess.is_batched:
                    sess.close()
                    raise ValueError(
                        "CppSession.from_classic_simulator cannot inherit non-constant "
                        "sim.history or current_step > 0 when batched (IrBatchRunner); pass "
                        "batch_size=1 without projection_weights or supply initial_states."
                    )
                if cur_state is None or not np.all(np.isfinite(cur_state)):
                    sess.close()
                    raise ValueError(
                        "CppSession.from_classic_simulator requires finite sim.current_state "
                        "to preserve non-constant sim.history."
                    )
                sim_cvars = [int(c) for c in np.atleast_1d(sim_hist.cvars)]
                sn0 = compiled_net.subnets[0]
                hist_cvars = list(sn0.hist_cvars)
                if hist_cvars:
                    src_idx = [sim_cvars.index(sv) for sv in hist_cvars]
                    hist_in = np.ascontiguousarray(hb[:, src_idx, :, :], dtype=np.float32)
                else:
                    hist_in = np.zeros(
                        (int(hb.shape[0]), 0, int(sn0.hist_n_nodes), int(sn0.n_modes)),
                        dtype=np.float32,
                    )
                x0 = np.ascontiguousarray(cur_state, dtype=np.float32)
                sess._runner.reset()
                sess._runner.set_initial_history(
                    0,
                    hist_in,
                    x0,
                    init_step,
                    stim_step_init=0,
                    hist_is_cvars_only=True,
                    classic_circular=True,
                )
        return sess

    @classmethod
    def from_mosaic_simulator(
        cls,
        hsim,
        *,
        batch_size: int = 1,
        projection_weights: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
        n_threads: int = 0,
        seed: Optional[int] = None,
        width: int = 0,
        initial_states: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
    ) -> "CppSession":
        from tvb.simulator.backend.cpp.ir_adapters import lower_mosaic_network

        if getattr(hsim, "backend", None) != "cpp":
            raise ValueError(
                f"Persistent C++ sessions require mosaic Simulator(..., backend='cpp'), got {hsim.backend!r}"
            )
        if not hasattr(hsim, "_dt0"):
            hsim.configure()

        has_recorders = any(sn.monitors for sn in hsim.nets.subnets)
        subnet_monitors = (
            {
                sn.name: [rec.monitor for rec in sn.monitors]
                for sn in hsim.nets.subnets
                if sn.monitors
            }
            if has_recorders
            else None
        )
        monitors = list(hsim.monitors) if getattr(hsim, "monitors", None) else []
        net_spec, mon_specs = lower_mosaic_network(
            hsim.nets,
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            rng_mode=getattr(hsim, "rng_mode", "numpy"),
        )
        compiled_net = ir.compile_network(net_spec)
        mon_plan = ir.plan_monitors(compiled_net, mon_specs)

        # Default zero states unless explicit initial_states provided; matches neural zero reset
        default_ics = [
            np.zeros((sn.n_svar, sn.n_nodes, sn.n_modes), dtype=np.float32)
            for sn in compiled_net.subnets
        ]
        ics_seq = [initial_states] if isinstance(initial_states, np.ndarray) else initial_states
        return cls(
            compiled_net=compiled_net,
            monitor_plan=mon_plan,
            subnet_names=[sn.name for sn in net_spec.subnets],
            proj_names=[pr.name for pr in net_spec.projections],
            batch_size=batch_size,
            batched_weights=(projection_weights is not None),
            n_threads=n_threads,
            seed=seed,
            width=width,
            default_initial_states=default_ics,
            initial_states=ics_seq,
            projection_weights=projection_weights,
        )

CppHybridSession = CppSession
