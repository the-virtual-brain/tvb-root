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

"""Execution and Octave / NumPy / Python / C++ parity harness for ``matlab_ref``."""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..numpy_ref import emit as np_emit
from ..numpy_ref.harness import (
    _cmp_arrays,
    _run_fresh_classic,
    _run_fresh_mosaic,
)
from ..numpy_ref.lowering import (
    _ensure_configured,
    _is_classic_simulator,
    _resolve_ics_for_sim,
    lower_simulator,
)
from ..numpy_ref.script import _run_generated_source
from .emitter import emit
from .script import GeneratedMatlabScript, _run_generated_matlab


@dataclasses.dataclass
class MatlabMonitorComparison:
    """Per-monitor error metrics comparing GNU Octave/MATLAB against TVB backends."""

    index: int
    kind: str
    n_samples: int
    oct_vs_np_rel: float
    oct_vs_np_abs: float
    oct_vs_np_time_abs: float
    passed: bool
    oct_vs_cpp_rel: Optional[float] = None
    oct_vs_py_rel: Optional[float] = None
    note: Optional[str] = None


@dataclasses.dataclass
class MatlabParityReport:
    """Structured parity report from :func:`matlab_ref.compare`."""

    passed: bool
    monitors: List[MatlabMonitorComparison]
    seconds: Dict[str, float]
    generated_lines: int
    source: GeneratedMatlabScript
    script_path: Optional[str] = None

    def summary(self) -> str:
        t_parts = [f"{k} {v:.2f}s" for k, v in self.seconds.items()]
        has_cpp = any(m.oct_vs_cpp_rel is not None for m in self.monitors)
        has_py = any(m.oct_vs_py_rel is not None for m in self.monitors)
        cols = f"  {'monitor':<28}{'n':>6}  {'oct-np':>10}  {'max|dt|':>9}"
        if has_cpp:
            cols += f"  {'oct-cpp':>10}"
        if has_py:
            cols += f"  {'oct-py':>10}"
        lines = [
            f"MatlabParityReport: {'PASS' if self.passed else 'FAIL'}  "
            f"({', '.join(t_parts)}; {self.generated_lines} generated lines)",
            cols + "  status",
        ]
        for m in self.monitors:
            row = f"  {m.kind:<28}{m.n_samples:>6}  {m.oct_vs_np_rel:>10.2e}  {m.oct_vs_np_time_abs:>9.1e}"
            if has_cpp:
                row += f"  {m.oct_vs_cpp_rel:>10.2e}" if m.oct_vs_cpp_rel is not None else "  " + "-".rjust(10)
            if has_py:
                row += f"  {m.oct_vs_py_rel:>10.2e}" if m.oct_vs_py_rel is not None else "  " + "-".rjust(10)
            lines.append(row + f"  {'PASS' if m.passed else 'FAIL'}" + (f"  ({m.note})" if m.note else ""))
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        t_parts = ", ".join(f"{k}: {v:.2f}s" for k, v in self.seconds.items())
        has_cpp = any(m.oct_vs_cpp_rel is not None for m in self.monitors)
        has_py = any(m.oct_vs_py_rel is not None for m in self.monitors)
        hdr = "| Monitor | n | Oct vs NumPy (rel) | max \\|dt\\| |"
        sep = "|---|---:|---:|---:|"
        if has_cpp:
            hdr += " Oct vs C++ |"
            sep += "---:|"
        if has_py:
            hdr += " Oct vs Py |"
            sep += "---:|"
        rows = [f"**MatlabParityReport: {status}** ({t_parts}; `{self.generated_lines}` lines)", "", hdr + " Status |", sep + "---|"]
        for m in self.monitors:
            cpp_c = f" `{m.oct_vs_cpp_rel:.2e}` |" if m.oct_vs_cpp_rel is not None else (" - |" if has_cpp else "")
            py_c = f" `{m.oct_vs_py_rel:.2e}` |" if m.oct_vs_py_rel is not None else (" - |" if has_py else "")
            rows.append(
                f"| `{m.kind}` | {m.n_samples} | `{m.oct_vs_np_rel:.2e}` | `{m.oct_vs_np_time_abs:.1e}` |{cpp_c}{py_c} {'PASS' if m.passed else 'FAIL'} |"
            )
        return "\n".join(rows)


def run(
    sim: Any,
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    random_state: Any = None,
    engine: str = "auto",
    return_trajectories: bool = False,
    **emit_kwargs: Any,
) -> Any:
    """Emit and execute the standalone MATLAB/Octave reference for a simulator."""
    _ensure_configured(sim)
    ics = _resolve_ics_for_sim(sim, initial_conditions, random_state)
    src = emit(sim, initial_conditions=ics, **emit_kwargs)
    ics_dict = (
        {"classic": ics[0]}
        if _is_classic_simulator(sim)
        else {sn.name: ic for sn, ic in zip(sim.nets.subnets, ics)}
    )
    trajs, outs, l_outs, _ = _run_generated_matlab(src, ics_dict, engine=engine)
    if return_trajectories:
        return (trajs, outs, l_outs) if l_outs else (trajs, outs)
    return (outs, l_outs) if l_outs else outs


def compare(
    sim: Any,
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
    delay_interp: str = "nearest",
    random_state: Any = None,
    also_cpp: bool = True,
    also_python: bool = True,
    rtol_numpy: float = 1e-11,
    rtol_cpp: float = 5e-4,
    atol_cpp: float = 5e-4,
    rtol_py: float = 1e-7,
    time_tol: float = 1e-3,
    inline_limit: int = 16,
    engine: str = "auto",
    numpy_rng: bool = True,
    save_dir: Optional[str] = None,
) -> MatlabParityReport:
    """Compare generated Octave/MATLAB outputs against ``numpy_ref``, Python, and C++ (``numpy_rng=True`` by default for exact PRNG parity)."""
    from tvb.simulator.backend import has_cpp

    is_classic = _is_classic_simulator(sim)
    _ensure_configured(sim)
    ics = _resolve_ics_for_sim(sim, initial_conditions, random_state)
    ics_dict = (
        {"classic": ics[0]}
        if is_classic
        else {sn.name: ic for sn, ic in zip(sim.nets.subnets, ics)}
    )
    net = lower_simulator(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
        delay_interp=delay_interp,
    )

    script_path = sidecar_path = None
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        script_path = os.path.join(save_dir, "tvb_matlab_ref.m")
        sidecar_path = os.path.join(save_dir, "tvb_matlab_ref_data.mat")

    m_src = emit(
        sim,
        initial_conditions=ics,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
        delay_interp=delay_interp,
        inline_limit=inline_limit,
        sidecar_path=sidecar_path,
        include_main=True,
        numpy_rng=numpy_rng,
    )
    _, oct_outs, oct_local, t_oct = _run_generated_matlab(
        m_src, ics_dict, engine=engine, script_path=script_path
    )

    np_src = np_emit(
        sim,
        initial_conditions=ics,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
        delay_interp=delay_interp,
        inline_limit=inline_limit,
        include_main=True,
    )
    _, np_outs, np_local, t_np = _run_generated_source(np_src, ics_dict, isolated=False)
    seconds: Dict[str, float] = {"oct": t_oct, "np": t_np}

    cpp_outs = cpp_local = None
    if also_cpp and has_cpp():
        if is_classic:
            cpp_outs, t_cpp = _run_fresh_classic(
                sim,
                "cpp",
                simulation_length=simulation_length,
                n_steps=n_steps,
                coupling_schedule=coupling_schedule,
            )
            cpp_local = []
        else:
            cpp_outs, cpp_local, t_cpp = _run_fresh_mosaic(
                sim,
                "cpp",
                ics,
                simulation_length=simulation_length,
                n_steps=n_steps,
                coupling_schedule=coupling_schedule,
            )
        seconds["cpp"] = t_cpp

    py_outs = py_local = None
    if also_python:
        if is_classic:
            py_outs, t_py = _run_fresh_classic(
                sim, "python", simulation_length=simulation_length, n_steps=n_steps
            )
            py_local = []
        else:
            py_outs, py_local, t_py = _run_fresh_mosaic(
                sim, "python", ics, simulation_length=simulation_length, n_steps=n_steps
            )
        seconds["py"] = t_py

    subs = net["subnets"]
    results: List[MatlabMonitorComparison] = []

    def _compare_python_layout(oct_item, py_item):
        if py_item[1].size == oct_item[1].size:
            return _cmp_arrays(oct_item, py_item)[4]
        if not is_classic and net["all_same_voi"] and not net["merged"] and len(subs) > 1:
            k_v = len(subs[0]["voi"])
            mask = np.zeros(py_item[1].shape[1:3], dtype=bool)
            o_bd = np.zeros(py_item[1].shape, dtype=float)
            c0 = 0
            for s_i, sn in enumerate(subs):
                o_bd[:, s_i * k_v : (s_i + 1) * k_v, c0 : c0 + sn["n"], 0] = oct_item[1][:, :, c0 : c0 + sn["n"]]
                mask[s_i * k_v : (s_i + 1) * k_v, c0 : c0 + sn["n"]] = True
                c0 += sn["n"]
            return _cmp_arrays((oct_item[0], o_bd), py_item, mask=mask)[4]
        return None

    def _check_one(index: int, kind: str, oct_it, np_it, cpp_it, py_it) -> MatlabMonitorComparison:
        ok_shape, n_s, t_err, d_abs, d_rel, msg = _cmp_arrays(oct_it, np_it)
        ok = ok_shape and t_err <= time_tol and d_rel <= rtol_numpy
        note = msg
        cpp_rel = py_rel = None
        if cpp_it is not None:
            ok_c, _, _, c_abs, cpp_rel, c_msg = _cmp_arrays(oct_it, cpp_it)
            if not (ok_c and (cpp_rel <= rtol_cpp or c_abs <= atol_cpp)):
                ok = False
                note = (note + "; " if note else "") + (c_msg or f"oct-cpp {cpp_rel:.2e} > {rtol_cpp:.1e}")
        if py_it is not None:
            py_rel = _compare_python_layout(oct_it, py_it)
            if py_rel is not None and py_rel > rtol_py:
                ok = False
                note = (note + "; " if note else "") + f"oct-py {py_rel:.2e} > {rtol_py:.1e}"
        return MatlabMonitorComparison(
            index=index, kind=kind, n_samples=n_s,
            oct_vs_np_rel=d_rel, oct_vs_np_abs=d_abs, oct_vs_np_time_abs=t_err,
            passed=ok, oct_vs_cpp_rel=cpp_rel, oct_vs_py_rel=py_rel, note=note,
        )

    for i, m in enumerate(net["monitors"]):
        results.append(_check_one(
            i,
            m["kind"],
            oct_outs[i],
            np_outs[i],
            cpp_outs[i] if cpp_outs is not None else None,
            py_outs[i] if py_outs is not None else None,
        ))
    for li, lm in enumerate(net["local_monitors"]):
        results.append(_check_one(
            len(net["monitors"]) + li,
            f"{lm['subnet_name']}:{lm['kind']}",
            oct_local[li],
            np_local[li],
            cpp_local[li] if cpp_local is not None and li < len(cpp_local) else None,
            py_local[li] if py_local is not None and li < len(py_local) else None,
        ))

    return MatlabParityReport(
        passed=all(r.passed for r in results),
        monitors=results,
        seconds=seconds,
        generated_lines=len(m_src.preview().splitlines()),
        source=m_src,
        script_path=script_path,
    )
