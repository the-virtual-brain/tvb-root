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

"""Execution and C++/Python parity harness (``run``, ``compare_cpp``, ``ParityReport``)."""

from __future__ import annotations

import dataclasses
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .emitter import (
    emit,
)
from .lowering import (
    _ensure_configured,
    _is_classic_simulator,
    _resolve_ics_for_sim,
    lower_simulator,
)
from .script import (
    GeneratedScript,
    _run_generated_source,
)


def run(
    sim: Any,
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    random_state: Any = None,
    isolated: bool = False,
    return_trajectories: bool = False,
    **emit_kwargs: Any,
) -> Any:
    """Emit and execute the standalone pure-NumPy reference for a configured simulator."""
    _ensure_configured(sim)
    ics = _resolve_ics_for_sim(sim, initial_conditions, random_state)
    src = emit(sim, initial_conditions=ics, include_main=isolated, **emit_kwargs)
    if _is_classic_simulator(sim):
        ics_dict = {"classic": ics[0]}
    else:
        ics_dict = {sn.name: ic for sn, ic in zip(sim.nets.subnets, ics)}
    trajs, outs, l_outs, _ = _run_generated_source(src, ics_dict, isolated=isolated)
    if return_trajectories:
        return (trajs, outs, l_outs) if l_outs else (trajs, outs)
    return (outs, l_outs) if l_outs else outs


@dataclasses.dataclass
class MonitorComparison:
    """Per-monitor error metrics from :func:`compare_cpp`."""

    index: int
    kind: str
    n_samples: int
    cpp_vs_gen_rel: float
    cpp_vs_gen_abs: float
    cpp_vs_gen_time_abs: float
    passed: bool
    gen_vs_py_rel: Optional[float] = None
    cpp_vs_py_rel: Optional[float] = None
    note: Optional[str] = None


@dataclasses.dataclass
class ParityReport:
    """Structured result from :func:`compare_cpp` (renders cleanly in terminal and Jupyter)."""

    passed: bool
    monitors: List[MonitorComparison]
    seconds: Dict[str, float]
    generated_lines: int
    source: GeneratedScript
    script_path: Optional[str] = None
    switch_attribution: Dict[str, List[Dict[str, Any]]] = dataclasses.field(default_factory=dict)

    def summary(self) -> str:
        t_parts = [f"{k} {v:.2f}s" for k, v in self.seconds.items()]
        has_py = any(m.gen_vs_py_rel is not None for m in self.monitors)
        lines = [
            f"ParityReport: {'PASS' if self.passed else 'FAIL'}  "
            f"({', '.join(t_parts)}; {self.generated_lines} generated lines)",
            f"  {'monitor':<32}{'n':>6}  {'cpp-gen':>10}  {'max|dt|':>9}"
            + (f"  {'gen-py':>10}" if has_py else "")
            + "  status",
        ]
        for m in self.monitors:
            if m.gen_vs_py_rel is not None:
                py_col = f"  {m.gen_vs_py_rel:>10.2e}"
            elif has_py:
                py_col = "  " + "-".rjust(10)
            else:
                py_col = ""
            lines.append(
                f"  {m.kind:<32}{m.n_samples:>6}  {m.cpp_vs_gen_rel:>10.2e}  {m.cpp_vs_gen_time_abs:>9.1e}"
                f"{py_col}  {'PASS' if m.passed else 'FAIL'}"
                + (f"  ({m.note})" if m.note else "")
            )
        for sw, rows in self.switch_attribution.items():
            parts = [f"{r['monitor']}: effect {r['effect']:.1e}, C++ -> {r['cpp_follows']}" for r in rows]
            lines.append(f"  switch {sw}: " + "; ".join(parts))
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        t_parts = ", ".join(f"{k}: {v:.2f}s" for k, v in self.seconds.items())
        has_py = any(m.gen_vs_py_rel is not None for m in self.monitors)
        hdr = "| Monitor | n | C++ vs Gen (rel) | max \\|dt\\| |" + (" Gen vs Py |" if has_py else "") + " Status |"
        sep = "|---|---:|---:|---:|" + ("---:|" if has_py else "") + "---|"
        rows = [f"**ParityReport: {status}** ({t_parts}; `{self.generated_lines}` lines)", "", hdr, sep]
        for m in self.monitors:
            if m.gen_vs_py_rel is not None:
                py_c = f" `{m.gen_vs_py_rel:.2e}` |"
            elif has_py:
                py_c = " - |"
            else:
                py_c = ""
            st_c = "PASS" if m.passed else "FAIL"
            rows.append(f"| `{m.kind}` | {m.n_samples} | `{m.cpp_vs_gen_rel:.2e}` | `{m.cpp_vs_gen_time_abs:.1e}` |{py_c} {st_c} |")
        return "\n".join(rows)

    def to_dict(self) -> Dict[str, Any]:
        # ``source`` is excluded up-front: dataclasses.asdict deep-copies every field and a
        # GeneratedScript (str subclass with a keyword-only constructor) is not deep-copyable.
        d = {f.name: dataclasses.asdict(getattr(self, f.name)) if dataclasses.is_dataclass(getattr(self, f.name)) else getattr(self, f.name)
             for f in dataclasses.fields(self) if f.name != "source"}
        d["monitors"] = [dataclasses.asdict(m) for m in self.monitors]
        return d


def _cmp_arrays(
    a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray], mask: Optional[np.ndarray] = None
) -> Tuple[bool, int, float, float, float, Optional[str]]:
    (ta, da), (tb, db) = a, b
    ta, tb = np.asarray(ta, float), np.asarray(tb, float)
    da, db = np.asarray(da, float), np.asarray(db, float)
    if ta.shape != tb.shape:
        return False, int(ta.size), math.inf, math.inf, math.inf, f"n_samples {ta.shape} vs {tb.shape}"
    if da.size != db.size:
        return False, int(ta.size), math.inf, math.inf, math.inf, f"shape {da.shape} vs {db.shape}"
    da = da.reshape(db.shape)
    if mask is not None:
        da, db = da[:, mask], db[:, mask]
    if ta.size == 0:
        return True, 0, 0.0, 0.0, 0.0, None
    t_abs = float(np.abs(ta - tb).max())
    d_abs = float(np.abs(da - db).max())
    scale = max(float(np.abs(db).max()), 1e-300)
    return True, int(ta.size), t_abs, d_abs, d_abs / scale, None


def _snapshot_rng_mosaic(nets: Any) -> List[Tuple[Any, Any]]:
    from tvb.simulator import integrators as tvb_integ

    snap = []
    for sn in nets.subnets:
        if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
            n = sn.scheme.noise
            rs = n.random_stream.get_state() if getattr(n, "random_stream", None) is not None else None
            eta = None if getattr(n, "_eta", None) is None else np.array(n._eta, copy=True)
            snap.append((rs, eta))
        else:
            snap.append((None, None))
    return snap


def _restore_rng_mosaic(nets: Any, snap: List[Tuple[Any, Any]]) -> None:
    from tvb.simulator import integrators as tvb_integ

    for sn, (rs, eta) in zip(nets.subnets, snap):
        if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
            n = sn.scheme.noise
            if rs is not None and getattr(n, "random_stream", None) is not None:
                n.random_stream.set_state(rs)
            if eta is not None:
                n._eta = np.array(eta, copy=True)


def _run_fresh_mosaic(
    sim_template: Any,
    backend: str,
    ics: List[np.ndarray],
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]], float]:
    from tvb.simulator.mosaic import Simulator

    rng_snap = _snapshot_rng_mosaic(sim_template.nets)
    try:
        dt0 = min(float(s.scheme.dt) for s in sim_template.nets.subnets)
        eff_len = float(simulation_length) if simulation_length is not None else float(sim_template.simulation_length)
        nstep = int(n_steps) if n_steps is not None else int(math.ceil(eff_len / dt0))
        if backend == "cpp" and coupling_schedule == "per_stage":
            from tvb.simulator.backend.cpp import CppBackend, _cpp

            be = CppBackend()
            subnet_monitors = {
                sn.name: [rec.monitor for rec in sn.monitors]
                for sn in sim_template.nets.subnets
                if sn.monitors
            }
            n_global = len(sim_template.monitors)
            t0 = time.perf_counter()
            raw = be.run_ir(
                sim_template.nets,
                nstep=nstep,
                monitors=sim_template.monitors,
                initial_states=[ic.copy() for ic in ics],
                rng_mode=getattr(sim_template, "rng_mode", "numpy"),
                coupling_schedule=_cpp.ir.CouplingStageMode.PerStage,
                profile=_cpp.ir.ScientificProfile.MosaicLegacy,
                subnet_monitors=subnet_monitors or None,
            )
            elapsed = time.perf_counter() - t0
            global_outs = [(np.asarray(t, float), np.asarray(d, float)) for t, d in raw[:n_global]]
            local_outs = [(np.asarray(t, float), np.asarray(d, float)) for t, d in raw[n_global:]]
            return global_outs, local_outs, elapsed

        run_len = (max(0.0, (nstep - 1e-9) * dt0) if n_steps is not None else eff_len)
        sim = Simulator(
            nets=sim_template.nets,
            monitors=sim_template.monitors,
            simulation_length=run_len,
            backend=backend,
            rng_mode=getattr(sim_template, "rng_mode", "numpy"),
        )
        sim.configure()
        _restore_rng_mosaic(sim_template.nets, rng_snap)
        t0 = time.perf_counter()
        raw = sim.run(initial_conditions=[ic.copy() for ic in ics])
        elapsed = time.perf_counter() - t0
        local_outs = []
        for sn in sim.nets.subnets:
            for rec in getattr(sn, "monitors", None) or ():
                lt, ld = rec.to_arrays()
                local_outs.append((np.asarray(lt, float), np.asarray(ld, float)))
        return [(np.asarray(t, float), np.asarray(d, float)) for t, d in raw], local_outs, elapsed
    finally:
        _restore_rng_mosaic(sim_template.nets, rng_snap)


def _snapshot_rng_classic(integrator: Any) -> Tuple[Any, Any]:
    from tvb.simulator import integrators as tvb_integ

    if not isinstance(integrator, tvb_integ.IntegratorStochastic):
        return None, None
    noise_obj = integrator.noise
    rs = noise_obj.random_stream.get_state() if getattr(noise_obj, "random_stream", None) is not None else None
    eta = None if getattr(noise_obj, "_eta", None) is None else np.array(noise_obj._eta, copy=True)
    return rs, eta


def _restore_rng_classic(integrator: Any, snap: Tuple[Any, Any]) -> None:
    from tvb.simulator import integrators as tvb_integ

    if not isinstance(integrator, tvb_integ.IntegratorStochastic):
        return
    rs, eta = snap
    noise_obj = integrator.noise
    if rs is not None:
        noise_obj.random_stream.set_state(rs)
    if eta is not None:
        noise_obj._eta = np.array(eta, copy=True)


def _run_fresh_classic(
    sim_template: Any,
    backend: str,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    """Run classic ``Simulator`` on ``backend`` while preserving history, current_state, and RNG."""
    orig_backend = sim_template.backend
    orig_sched = getattr(sim_template, "coupling_schedule", "once_per_step")
    orig_state = np.array(sim_template.current_state, copy=True)
    orig_step = int(sim_template.current_step)
    orig_hist = np.array(sim_template.history.buffer, copy=True)
    rng_snap = _snapshot_rng_classic(sim_template.integrator)

    try:
        sim_template.backend = backend
        if coupling_schedule is not None:
            sim_template.coupling_schedule = coupling_schedule
        # Re-configure monitors cleanly without touching history/RNG
        sim_template._configure_monitors()
        sim_template.current_state = np.array(orig_state, copy=True)
        sim_template.current_step = orig_step
        sim_template.history.buffer[:] = orig_hist
        _restore_rng_classic(sim_template.integrator, rng_snap)
        t0 = time.perf_counter()
        raw = sim_template.run(simulation_length=simulation_length, n_steps=n_steps)
        elapsed = time.perf_counter() - t0
        return [(np.asarray(t, float), np.asarray(d, float)) for t, d in raw], elapsed
    finally:
        sim_template.backend = orig_backend
        sim_template.coupling_schedule = orig_sched
        sim_template.current_state = orig_state
        sim_template.current_step = orig_step
        sim_template.history.buffer[:] = orig_hist
        _restore_rng_classic(sim_template.integrator, rng_snap)


_PY_POINT_SAMPLE_NOTE = "py uses point-sample vs C++/gen window-average"
_POINT_SAMPLE_MONITORS = ("GlobalAverage", "SpatialAverage")


@dataclasses.dataclass
class _CompareCppOptions:
    also_python: bool = False
    isolated: bool = True
    rtol_cpp: float = 5e-4
    atol_cpp: float = 5e-4
    time_tol: float = 1e-3
    rtol_py: float = 1e-7
    check_switches: bool = False
    inline_limit: int = 16
    legacy_python_quirks: bool = False

    @classmethod
    def from_kwargs(cls, kwargs: Dict[str, Any]) -> "_CompareCppOptions":
        valid = {f.name for f in dataclasses.fields(cls)}
        for key in kwargs:
            if key not in valid:
                raise TypeError(f"compare_cpp() got an unexpected keyword argument {key!r}")
        return cls(**kwargs)


def _append_note(note: Optional[str], extra: str) -> str:
    return f"{note}; {extra}" if note else extra


def _run_backend_outputs(
    sim: Any,
    backend: str,
    *,
    is_classic: bool,
    ics: List[np.ndarray],
    simulation_length: Optional[float],
    n_steps: Optional[int],
    coupling_schedule: Optional[str] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]], float]:
    if is_classic:
        outs, elapsed = _run_fresh_classic(
            sim,
            backend,
            simulation_length=simulation_length,
            n_steps=n_steps,
            coupling_schedule=coupling_schedule,
        )
        return outs, [], elapsed
    return _run_fresh_mosaic(
        sim,
        backend,
        ics,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
    )


def _compare_block_diag_py(
    cpp_pair: Tuple[np.ndarray, np.ndarray],
    gen_pair: Tuple[np.ndarray, np.ndarray],
    py_pair: Tuple[np.ndarray, np.ndarray],
    subs: Sequence[Dict[str, Any]],
) -> Tuple[float, float]:
    p_t, p_d = py_pair
    g_t, g_d = gen_pair
    k_v = len(subs[0]["voi"])
    mask = np.zeros(p_d.shape[1:3], dtype=bool)
    g_bd = np.zeros(p_d.shape, dtype=float)
    c_bd = np.zeros(p_d.shape, dtype=float)
    c_arr = cpp_pair[1].reshape(g_d.shape)
    c0 = 0
    for s_i, sn in enumerate(subs):
        n_nodes = sn["n"]
        v_slice = slice(s_i * k_v, (s_i + 1) * k_v)
        n_slice = slice(c0, c0 + n_nodes)
        g_bd[:, v_slice, n_slice, 0] = g_d[:, :, n_slice]
        c_bd[:, v_slice, n_slice, 0] = c_arr[:, :, n_slice]
        mask[v_slice, n_slice] = True
        c0 += n_nodes
    _, _, _, _, gen_py_rel, _ = _cmp_arrays((g_t, g_bd), (p_t, p_d), mask=mask)
    _, _, _, _, cpp_py_rel, _ = _cmp_arrays((cpp_pair[0], c_bd), (p_t, p_d), mask=mask)
    return gen_py_rel, cpp_py_rel


def _compare_global_monitor_py(
    cpp_pair: Tuple[np.ndarray, np.ndarray],
    gen_pair: Tuple[np.ndarray, np.ndarray],
    py_pair: Tuple[np.ndarray, np.ndarray],
    kind: str,
    *,
    is_classic: bool,
    net: Dict[str, Any],
    rtol_py: float,
    note: Optional[str],
) -> Tuple[bool, Optional[float], Optional[float], Optional[str]]:
    if not is_classic and kind in _POINT_SAMPLE_MONITORS:
        return True, None, None, _append_note(note, _PY_POINT_SAMPLE_NOTE)

    gen_py_rel: Optional[float] = None
    cpp_py_rel: Optional[float] = None
    subs = net["subnets"]
    if py_pair[1].size == gen_pair[1].size:
        _, _, _, _, gen_py_rel, _ = _cmp_arrays(gen_pair, py_pair)
        _, _, _, _, cpp_py_rel, _ = _cmp_arrays(cpp_pair, py_pair)
    elif not is_classic and net["all_same_voi"] and not net["merged"] and len(subs) > 1:
        gen_py_rel, cpp_py_rel = _compare_block_diag_py(cpp_pair, gen_pair, py_pair, subs)

    if gen_py_rel is not None and gen_py_rel > rtol_py:
        return False, gen_py_rel, cpp_py_rel, _append_note(note, f"gen-py {gen_py_rel:.2e} > {rtol_py:.1e}")
    return True, gen_py_rel, cpp_py_rel, note


def _compare_global_monitors(
    net: Dict[str, Any],
    cpp_outs: List[Tuple[np.ndarray, np.ndarray]],
    gen_outs: List[Tuple[np.ndarray, np.ndarray]],
    py_outs: Optional[List[Tuple[np.ndarray, np.ndarray]]],
    *,
    is_classic: bool,
    opts: _CompareCppOptions,
) -> List[MonitorComparison]:
    results: List[MonitorComparison] = []
    for i, m in enumerate(net["monitors"]):
        ok_shape, n_s, t_err, d_abs, d_rel, note = _cmp_arrays(cpp_outs[i], gen_outs[i])
        ok = ok_shape and t_err <= opts.time_tol and (d_rel <= opts.rtol_cpp or d_abs <= opts.atol_cpp)
        gen_py_rel = cpp_py_rel = None
        if py_outs is not None:
            py_ok, gen_py_rel, cpp_py_rel, note = _compare_global_monitor_py(
                cpp_outs[i],
                gen_outs[i],
                py_outs[i],
                m["kind"],
                is_classic=is_classic,
                net=net,
                rtol_py=opts.rtol_py,
                note=note,
            )
            ok = ok and py_ok
        results.append(
            MonitorComparison(
                index=i,
                kind=m["kind"],
                n_samples=n_s,
                cpp_vs_gen_rel=d_rel,
                cpp_vs_gen_abs=d_abs,
                cpp_vs_gen_time_abs=t_err,
                passed=ok,
                gen_vs_py_rel=gen_py_rel,
                cpp_vs_py_rel=cpp_py_rel,
                note=note,
            )
        )
    return results


def _compare_local_monitor_py(
    cpp_pair: Tuple[np.ndarray, np.ndarray],
    gen_pair: Tuple[np.ndarray, np.ndarray],
    py_pair: Tuple[np.ndarray, np.ndarray],
    kind: str,
    *,
    rtol_py: float,
    note: Optional[str],
) -> Tuple[bool, Optional[float], Optional[float], Optional[str]]:
    if kind in _POINT_SAMPLE_MONITORS:
        return True, None, None, _append_note(note, _PY_POINT_SAMPLE_NOTE)
    _, _, _, _, gen_py_rel, _ = _cmp_arrays(gen_pair, py_pair)
    _, _, _, _, cpp_py_rel, _ = _cmp_arrays(cpp_pair, py_pair)
    if gen_py_rel > rtol_py:
        return False, gen_py_rel, cpp_py_rel, _append_note(note, f"gen-py {gen_py_rel:.2e} > {rtol_py:.1e}")
    return True, gen_py_rel, cpp_py_rel, note


def _compare_local_monitors(
    net: Dict[str, Any],
    cpp_local: List[Tuple[np.ndarray, np.ndarray]],
    gen_local: List[Tuple[np.ndarray, np.ndarray]],
    py_local: Optional[List[Tuple[np.ndarray, np.ndarray]]],
    *,
    opts: _CompareCppOptions,
) -> List[MonitorComparison]:
    results: List[MonitorComparison] = []
    base_idx = len(net["monitors"])
    for li, lm in enumerate(net["local_monitors"]):
        label = f"{lm['subnet_name']}:{lm['kind']}"
        if li >= len(cpp_local):
            results.append(
                MonitorComparison(
                    index=base_idx + li,
                    kind=label,
                    n_samples=0,
                    cpp_vs_gen_rel=0.0,
                    cpp_vs_gen_abs=0.0,
                    cpp_vs_gen_time_abs=0.0,
                    passed=False,
                    note="missing C++ local recorder output",
                )
            )
            continue
        ok_shape, n_s, t_err, d_abs, d_rel, note = _cmp_arrays(cpp_local[li], gen_local[li])
        ok = ok_shape and t_err <= opts.time_tol and (d_rel <= opts.rtol_cpp or d_abs <= opts.atol_cpp)
        gen_py_rel = cpp_py_rel = None
        if py_local is not None and li < len(py_local):
            py_ok, gen_py_rel, cpp_py_rel, note = _compare_local_monitor_py(
                cpp_local[li],
                gen_local[li],
                py_local[li],
                lm["kind"],
                rtol_py=opts.rtol_py,
                note=note,
            )
            ok = ok and py_ok
        results.append(
            MonitorComparison(
                index=base_idx + li,
                kind=label,
                n_samples=n_s,
                cpp_vs_gen_rel=d_rel,
                cpp_vs_gen_abs=d_abs,
                cpp_vs_gen_time_abs=t_err,
                passed=ok,
                gen_vs_py_rel=gen_py_rel,
                cpp_vs_py_rel=cpp_py_rel,
                note=note,
            )
        )
    return results


def _classify_switch_effect(err_on: float, err_off: float) -> str:
    if err_on < err_off / 3.0:
        return "legacy"
    if err_off < err_on / 3.0:
        return "textbook"
    return "indistinguishable"


def _attribute_switches(
    src: GeneratedScript,
    ics_dict: Dict[str, np.ndarray],
    monitors: Sequence[Dict[str, Any]],
    cpp_outs: List[Tuple[np.ndarray, np.ndarray]],
    gen_outs: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, List[Dict[str, Any]]]:
    switch_attr: Dict[str, List[Dict[str, Any]]] = {}
    with tempfile.TemporaryDirectory(prefix="tvb_npref_sw_") as tmp:
        sp = Path(tmp) / "sw.py"
        src.save(sp, overwrite=True)
        ns: Dict[str, Any] = {"__file__": str(sp)}
        exec(compile(sp.read_text(encoding="utf-8"), str(sp), "exec"), ns)
        for sw in sorted(k for k in ns if k.startswith("LEGACY_") and ns[k] is True):
            ns[sw] = False
            alt_outs = ns["simulate"](ics_dict)[1]
            ns[sw] = True
            rows = []
            for i, m in enumerate(monitors):
                _, _, _, _, eff, _ = _cmp_arrays(alt_outs[i], gen_outs[i])
                _, _, _, _, err_on, _ = _cmp_arrays(cpp_outs[i], gen_outs[i])
                _, _, _, _, err_off, _ = _cmp_arrays(cpp_outs[i], alt_outs[i])
                rows.append(
                    {
                        "monitor": m["kind"],
                        "effect": eff,
                        "err_on": err_on,
                        "err_off": err_off,
                        "cpp_follows": _classify_switch_effect(err_on, err_off),
                    }
                )
            switch_attr[sw] = rows
    return switch_attr


def _save_compare_outputs(
    save_dir: str,
    cpp_outs: List[Tuple[np.ndarray, np.ndarray]],
    gen_outs: List[Tuple[np.ndarray, np.ndarray]],
    py_outs: Optional[List[Tuple[np.ndarray, np.ndarray]]],
) -> None:
    _save_npz(os.path.join(save_dir, "cpp.npz"), cpp_outs)
    _save_npz(os.path.join(save_dir, "gen.npz"), gen_outs)
    if py_outs is not None:
        _save_npz(os.path.join(save_dir, "py.npz"), py_outs)


def compare_cpp(
    sim: Any,
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
    delay_interp: str = "nearest",
    random_state: Any = None,
    save_dir: Optional[str] = None,
    **options: Any,
) -> ParityReport:
    """Compare C++ backend outputs against the standalone pure-NumPy generated reference.

    Works for both mosaic and classic simulators. By default executes the
    generated script in an isolated ``python -I`` subprocess (zero ``tvb`` imports).

    Additional keyword ``options``:
    - ``also_python`` (bool, default ``False``): also run the pure-Python backend.
    - ``isolated`` (bool, default ``True``): run the generated script in ``python -I``.
    - ``rtol_cpp`` (float, default ``5e-4``): relative tolerance for C++ vs generated.
    - ``atol_cpp`` (float, default ``5e-4``): absolute tolerance for C++ vs generated.
    - ``time_tol`` (float, default ``1e-3``): absolute tolerance on monitor timestamps.
    - ``rtol_py`` (float, default ``1e-7``): relative tolerance for generated vs Python.
    - ``check_switches`` (bool, default ``False``): toggle ``LEGACY_*`` switches to attribute diffs.
    - ``inline_limit`` (int, default ``16``): max array size inlined in the generated script.
    - ``legacy_python_quirks`` (bool, default ``False``): enable legacy Python parity quirks.
    """
    from tvb.simulator.backend import has_cpp

    opts = _CompareCppOptions.from_kwargs(options)
    if not has_cpp():
        raise RuntimeError(
            "compare_cpp requires the compiled C++ backend (_cpp), which is not available"
        )
    is_classic = _is_classic_simulator(sim)
    _ensure_configured(sim)
    ics = _resolve_ics_for_sim(sim, initial_conditions, random_state)
    ics_dict = {"classic": ics[0]} if is_classic else {sn.name: ic for sn, ic in zip(sim.nets.subnets, ics)}
    net = lower_simulator(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
        delay_interp=delay_interp,
    )

    script_path = None
    sidecar_path = None
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        script_path = os.path.join(save_dir, "generated_ref.py")
        sidecar_path = os.path.join(save_dir, "generated_ref_data.npz")

    src = emit(
        sim,
        initial_conditions=ics,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
        delay_interp=delay_interp,
        inline_limit=opts.inline_limit,
        sidecar_path=sidecar_path,
        include_main=True,
        legacy_python_quirks=opts.legacy_python_quirks,
    )
    _, gen_outs, gen_local, t_gen = _run_generated_source(
        src, ics_dict, isolated=opts.isolated, script_path=script_path
    )
    cpp_outs, cpp_local, t_cpp = _run_backend_outputs(
        sim,
        "cpp",
        is_classic=is_classic,
        ics=ics,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
    )

    seconds: Dict[str, float] = {"cpp": t_cpp, "gen": t_gen}
    py_outs = py_local = None
    if opts.also_python:
        py_outs, py_local, t_py = _run_backend_outputs(
            sim,
            "python",
            is_classic=is_classic,
            ics=ics,
            simulation_length=simulation_length,
            n_steps=n_steps,
        )
        seconds["py"] = t_py

    mon_results = _compare_global_monitors(net, cpp_outs, gen_outs, py_outs, is_classic=is_classic, opts=opts)
    mon_results.extend(_compare_local_monitors(net, cpp_local, gen_local, py_local, opts=opts))

    switch_attr = (
        _attribute_switches(src, ics_dict, net["monitors"], cpp_outs, gen_outs) if opts.check_switches else {}
    )
    if save_dir is not None:
        _save_compare_outputs(save_dir, cpp_outs, gen_outs, py_outs)

    return ParityReport(
        passed=all(m.passed for m in mon_results),
        monitors=mon_results,
        seconds=seconds,
        generated_lines=len(src.splitlines()),
        source=src,
        script_path=script_path,
        switch_attribution=switch_attr,
    )


def _save_npz(path: str, outs: List[Tuple[np.ndarray, np.ndarray]]) -> None:
    np.savez(
        path,
        **{f"monitor{i}_{k}": v for i, (t, d) in enumerate(outs) for k, v in (("times", t), ("data", d))},
    )
