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
class _CompareOptions:
    """Optional tolerance and backend flags accepted as kwargs by :func:`compare`."""

    also_cpp: bool = True
    also_python: bool = True
    rtol_numpy: float = 1e-11
    rtol_cpp: float = 5e-4
    atol_cpp: float = 5e-4
    rtol_py: float = 1e-7
    time_tol: float = 1e-3
    inline_limit: int = 16


_COMPARE_OPTION_FIELDS = frozenset(f.name for f in dataclasses.fields(_CompareOptions))


def _parse_compare_options(options: Dict[str, Any]) -> _CompareOptions:
    for key in options:
        if key not in _COMPARE_OPTION_FIELDS:
            raise TypeError(f"compare() got an unexpected keyword argument {key!r}")
    return _CompareOptions(**options)


def _fmt_opt_metric(val: Optional[float]) -> str:
    return f"  {val:>10.2e}" if val is not None else "  " + "-".rjust(10)


def _fmt_summary_row(m: MatlabMonitorComparison, has_cpp: bool, has_py: bool) -> str:
    row = f"  {m.kind:<28}{m.n_samples:>6}  {m.oct_vs_np_rel:>10.2e}  {m.oct_vs_np_time_abs:>9.1e}"
    if has_cpp:
        row += _fmt_opt_metric(m.oct_vs_cpp_rel)
    if has_py:
        row += _fmt_opt_metric(m.oct_vs_py_rel)
    status = "PASS" if m.passed else "FAIL"
    note_s = f"  ({m.note})" if m.note else ""
    return f"{row}  {status}{note_s}"


def _fmt_md_opt_cell(val: Optional[float], include: bool) -> str:
    if not include:
        return ""
    if val is not None:
        return f" `{val:.2e}` |"
    return " - |"


def _fmt_md_row(m: MatlabMonitorComparison, has_cpp: bool, has_py: bool) -> str:
    cpp_c = _fmt_md_opt_cell(m.oct_vs_cpp_rel, has_cpp)
    py_c = _fmt_md_opt_cell(m.oct_vs_py_rel, has_py)
    status = "PASS" if m.passed else "FAIL"
    return (
        f"| `{m.kind}` | {m.n_samples} | `{m.oct_vs_np_rel:.2e}` "
        f"| `{m.oct_vs_np_time_abs:.1e}` |{cpp_c}{py_c} {status} |"
    )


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
        lines.extend(_fmt_summary_row(m, has_cpp, has_py) for m in self.monitors)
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
        rows = [
            f"**MatlabParityReport: {status}** ({t_parts}; `{self.generated_lines}` lines)",
            "",
            hdr + " Status |",
            sep + "---|",
        ]
        rows.extend(_fmt_md_row(m, has_cpp, has_py) for m in self.monitors)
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


def _run_reference_backend(
    sim: Any,
    is_classic: bool,
    backend: str,
    ics: Sequence[np.ndarray],
    *,
    simulation_length: Optional[float],
    n_steps: Optional[int],
    coupling_schedule: Optional[str] = None,
) -> Tuple[List[Any], List[Any], float]:
    kwargs: Dict[str, Any] = {
        "simulation_length": simulation_length,
        "n_steps": n_steps,
    }
    if coupling_schedule is not None:
        kwargs["coupling_schedule"] = coupling_schedule
    if is_classic:
        outs, elapsed = _run_fresh_classic(sim, backend, **kwargs)
        return outs, [], elapsed
    return _run_fresh_mosaic(sim, backend, ics, **kwargs)


def _compare_python_layout(
    oct_item: Tuple[np.ndarray, np.ndarray],
    py_item: Tuple[np.ndarray, np.ndarray],
    is_classic: bool,
    net: Dict[str, Any],
) -> Optional[float]:
    if py_item[1].size == oct_item[1].size:
        return _cmp_arrays(oct_item, py_item)[4]
    subs = net["subnets"]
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


def _append_note(note: Optional[str], extra: str) -> str:
    return f"{note}; {extra}" if note else extra


def _check_cpp_parity(
    oct_it: Tuple[np.ndarray, np.ndarray],
    cpp_it: Optional[Tuple[np.ndarray, np.ndarray]],
    opts: _CompareOptions,
) -> Tuple[Optional[float], Optional[str]]:
    if cpp_it is None:
        return None, None
    ok_c, _, _, c_abs, cpp_rel, c_msg = _cmp_arrays(oct_it, cpp_it)
    if ok_c and (cpp_rel <= opts.rtol_cpp or c_abs <= opts.atol_cpp):
        return cpp_rel, None
    return cpp_rel, c_msg or f"oct-cpp {cpp_rel:.2e} > {opts.rtol_cpp:.1e}"


def _check_py_parity(
    oct_it: Tuple[np.ndarray, np.ndarray],
    py_it: Optional[Tuple[np.ndarray, np.ndarray]],
    opts: _CompareOptions,
    is_classic: bool,
    net: Dict[str, Any],
) -> Tuple[Optional[float], Optional[str]]:
    if py_it is None:
        return None, None
    py_rel = _compare_python_layout(oct_it, py_it, is_classic, net)
    if py_rel is not None and py_rel > opts.rtol_py:
        return py_rel, f"oct-py {py_rel:.2e} > {opts.rtol_py:.1e}"
    return py_rel, None


def _check_one_monitor(
    index: int,
    kind: str,
    oct_it: Tuple[np.ndarray, np.ndarray],
    np_it: Tuple[np.ndarray, np.ndarray],
    cpp_it: Optional[Tuple[np.ndarray, np.ndarray]],
    py_it: Optional[Tuple[np.ndarray, np.ndarray]],
    opts: _CompareOptions,
    is_classic: bool,
    net: Dict[str, Any],
) -> MatlabMonitorComparison:
    ok_shape, n_s, t_err, d_abs, d_rel, msg = _cmp_arrays(oct_it, np_it)
    ok = ok_shape and t_err <= opts.time_tol and d_rel <= opts.rtol_numpy
    note = msg
    cpp_rel, cpp_err = _check_cpp_parity(oct_it, cpp_it, opts)
    if cpp_err is not None:
        ok = False
        note = _append_note(note, cpp_err)
    py_rel, py_err = _check_py_parity(oct_it, py_it, opts, is_classic, net)
    if py_err is not None:
        ok = False
        note = _append_note(note, py_err)
    return MatlabMonitorComparison(
        index=index, kind=kind, n_samples=n_s,
        oct_vs_np_rel=d_rel, oct_vs_np_abs=d_abs, oct_vs_np_time_abs=t_err,
        passed=ok, oct_vs_cpp_rel=cpp_rel, oct_vs_py_rel=py_rel, note=note,
    )


def _opt_item(items: Optional[Sequence[Any]], idx: int) -> Any:
    if items is not None and idx < len(items):
        return items[idx]
    return None


def _collect_comparisons(
    net: Dict[str, Any],
    oct_pair: Tuple[List[Any], List[Any]],
    np_pair: Tuple[List[Any], List[Any]],
    cpp_pair: Tuple[Optional[List[Any]], Optional[List[Any]]],
    py_pair: Tuple[Optional[List[Any]], Optional[List[Any]]],
    opts: _CompareOptions,
    is_classic: bool,
) -> List[MatlabMonitorComparison]:
    oct_outs, oct_local = oct_pair
    np_outs, np_local = np_pair
    cpp_outs, cpp_local = cpp_pair
    py_outs, py_local = py_pair
    results: List[MatlabMonitorComparison] = []
    for i, m in enumerate(net["monitors"]):
        results.append(_check_one_monitor(
            i,
            m["kind"],
            oct_outs[i],
            np_outs[i],
            _opt_item(cpp_outs, i),
            _opt_item(py_outs, i),
            opts,
            is_classic,
            net,
        ))
    offset = len(net["monitors"])
    for li, lm in enumerate(net["local_monitors"]):
        results.append(_check_one_monitor(
            offset + li,
            f"{lm['subnet_name']}:{lm['kind']}",
            oct_local[li],
            np_local[li],
            _opt_item(cpp_local, li),
            _opt_item(py_local, li),
            opts,
            is_classic,
            net,
        ))
    return results


def compare(
    sim: Any,
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
    delay_interp: str = "nearest",
    random_state: Any = None,
    engine: str = "auto",
    numpy_rng: bool = True,
    save_dir: Optional[str] = None,
    **options: Any,
) -> MatlabParityReport:
    """Compare generated Octave/MATLAB outputs against ``numpy_ref``, Python, and C++.

    Uses ``numpy_rng=True`` by default for exact PRNG parity.

    Additional keyword options:
        also_cpp (bool): Compare against the C++ backend when available (default ``True``).
        also_python (bool): Compare against the Python backend (default ``True``).
        rtol_numpy (float): Relative tolerance vs ``numpy_ref`` (default ``1e-11``).
        rtol_cpp (float): Relative tolerance vs C++ (default ``5e-4``).
        atol_cpp (float): Absolute tolerance vs C++ (default ``5e-4``).
        rtol_py (float): Relative tolerance vs Python (default ``1e-7``).
        time_tol (float): Max absolute timestamp difference (default ``1e-3``).
        inline_limit (int): Max inline array dimension before sidecar ``.mat`` (default ``16``).
    """
    from tvb.simulator.backend import has_cpp

    opts = _parse_compare_options(options)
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
        inline_limit=opts.inline_limit,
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
        inline_limit=opts.inline_limit,
        include_main=True,
    )
    _, np_outs, np_local, t_np = _run_generated_source(np_src, ics_dict, isolated=False)
    seconds: Dict[str, float] = {"oct": t_oct, "np": t_np}

    cpp_outs = cpp_local = None
    if opts.also_cpp and has_cpp():
        cpp_outs, cpp_local, seconds["cpp"] = _run_reference_backend(
            sim,
            is_classic,
            "cpp",
            ics,
            simulation_length=simulation_length,
            n_steps=n_steps,
            coupling_schedule=coupling_schedule,
        )

    py_outs = py_local = None
    if opts.also_python:
        py_outs, py_local, seconds["py"] = _run_reference_backend(
            sim,
            is_classic,
            "python",
            ics,
            simulation_length=simulation_length,
            n_steps=n_steps,
        )

    results = _collect_comparisons(
        net,
        (oct_outs, oct_local),
        (np_outs, np_local),
        (cpp_outs, cpp_local),
        (py_outs, py_local),
        opts,
        is_classic,
    )

    return MatlabParityReport(
        passed=all(r.passed for r in results),
        monitors=results,
        seconds=seconds,
        generated_lines=len(m_src.preview().splitlines()),
        source=m_src,
        script_path=script_path,
    )
