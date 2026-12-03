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

"""Real two-process ``tvb_framework`` ``SimulationHistoryH5`` persistence tests.

Each test executes Process A as a standalone child interpreter
(``subprocess.run([sys.executable, ...])``) that runs a ``Simulator(backend="cpp")``
segment, serializes state via ``SimulationHistory`` / ``SimulationHistoryH5``,
closes the HDF5 file, and exits. After Process A terminates, each test spawns a
fresh Process B interpreter that loads the persisted ``SimulationHistoryH5`` file,
calls ``SimulationHistory.fill_into(sim)`` on freshly configured decoy-initialized
simulators, and verifies resumed parity between ``backend="python"`` and
``backend="cpp"`` (as well as uninterrupted runs where H5 captures full state).

Requires ``tvb_framework`` (skipped cleanly in library-only environments).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
import pytest

pytest.importorskip("tvb.core.entities.file.simulator.simulation_history_h5")


# ---------------------------------------------------------------------------
# Lazy TVB imports (keeps parent pytest collection fast; loaded in workers)
# ---------------------------------------------------------------------------


def _tvb_core_modules():
    from tvb.core.entities.file.simulator.simulation_history_h5 import (
        SimulationHistory,
        SimulationHistoryH5,
    )
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors, noise
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    return (
        SimulationHistory,
        SimulationHistoryH5,
        Connectivity,
        coupling,
        integrators,
        models,
        monitors,
        noise,
        ClassicSimulator,
    )


# ---------------------------------------------------------------------------
# Shared deterministic builders (zero external data files)
# ---------------------------------------------------------------------------


def _make_connectivity(
    weights: np.ndarray,
    delay_steps: np.ndarray,
    dt: float,
    speed: float = 1.0,
):
    from tvb.datatypes.connectivity import Connectivity

    n = int(weights.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    centres = np.stack(
        [np.cos(angles), np.sin(angles), np.linspace(0.0, 1.0, n)],
        axis=1,
    )
    conn = Connectivity(
        weights=np.asarray(weights, dtype=np.float64).copy(),
        tract_lengths=(
            np.asarray(delay_steps, dtype=np.float64) * float(speed) * float(dt)
        ),
        speed=np.array([float(speed)], dtype=np.float64),
        centres=centres,
        cortical=np.ones(n, dtype=bool),
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _make_manifold_surface_6():
    """Valid 6-vertex 2-manifold triangle mesh compatible with ``gdist``."""
    from tvb.datatypes.surfaces import CorticalSurface

    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.1],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.15],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [2, 3, 4],
            [3, 5, 4],
        ],
        dtype=np.int32,
    )
    surf = CorticalSurface(vertices=vertices, triangles=triangles)
    surf.configure()
    try:
        import gdist as _gdist  # noqa: F401
    except ImportError:
        def _euclid_geodesic(sources, max_distance=None, targets=None):
            src_pts = surf.vertices[np.asarray(sources, dtype=np.intp)]
            dists = np.linalg.norm(
                surf.vertices[:, None, :] - src_pts[None, :, :], axis=2
            ).min(axis=1)
            if targets is not None:
                dists = dists[np.asarray(targets, dtype=np.intp)]
            return dists.astype(np.float64)

        surf.geodesic_distance = _euclid_geodesic
    return surf


_SURF_LOCAL_DENSE_6 = np.array(
    [
        [0.0, 0.35, 0.15, 0.0, 0.10, 0.0],
        [0.20, 0.0, 0.0, 0.40, 0.0, 0.12],
        [0.25, 0.10, 0.0, 0.30, 0.18, 0.0],
        [0.0, 0.15, 0.45, 0.0, 0.0, 0.22],
        [0.14, 0.0, 0.28, 0.0, 0.0, 0.36],
        [0.08, 0.30, 0.0, 0.16, 0.24, 0.0],
    ],
    dtype=np.float64,
)

_SURF_VERTEX_RM = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)


def _make_synthetic_cortex(
    conn,
    coupling_strength: float = 0.35,
    vertex_rm: np.ndarray = _SURF_VERTEX_RM,
):
    import scipy.sparse as sp
    from tvb.datatypes.cortex import Cortex
    from tvb.datatypes.local_connectivity import LocalConnectivity
    from tvb.datatypes.region_mapping import RegionMapping

    surf = _make_manifold_surface_6()
    rm = RegionMapping(
        array_data=np.asarray(vertex_rm, dtype=np.int32).copy(),
        connectivity=conn,
        surface=surf,
    )
    lc = LocalConnectivity(
        surface=surf,
        matrix=sp.csr_matrix(_SURF_LOCAL_DENSE_6.copy()),
    )
    return Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([float(coupling_strength)], dtype=np.float64),
    )


def _save_sim_history(sim, h5_path: Path) -> None:
    from tvb.core.entities.file.simulator.simulation_history_h5 import (
        SimulationHistory,
        SimulationHistoryH5,
    )

    sh = SimulationHistory()
    sh.populate_from(sim)
    with SimulationHistoryH5(str(h5_path)) as h5:
        h5.store(sh)


def _load_sim_history_into(sim, h5_path: Path):
    from tvb.core.entities.file.simulator.simulation_history_h5 import (
        SimulationHistory,
        SimulationHistoryH5,
    )

    sh = SimulationHistory()
    with SimulationHistoryH5(str(h5_path)) as h5:
        h5.load_into(sh)
    sh.fill_into(sim)
    return sh


def _assert_mt_state_equal(st_a, st_b, msg: str = "") -> None:
    assert st_a[0] == st_b[0], f"{msg}: RNG algo mismatch"
    np.testing.assert_array_equal(st_a[1], st_b[1], err_msg=f"{msg}: RNG keys mismatch")
    assert int(st_a[2]) == int(st_b[2]), f"{msg}: RNG pos mismatch"
    assert int(st_a[3]) == int(st_b[3]), f"{msg}: RNG has_gauss mismatch"
    assert float(st_a[4]) == float(st_b[4]), f"{msg}: RNG cached_gauss mismatch"


def _subprocess_env() -> dict[str, str]:
    """Build child env while skipping redundant editable CMake rebuild checks."""
    env = os.environ.copy()
    skip_paths: list[str] = []
    existing = env.get("SKBUILD_EDITABLE_SKIP", "")
    if existing:
        skip_paths.extend(p for p in existing.split(os.pathsep) if p)
    for finder in sys.meta_path:
        if type(finder).__name__.startswith("ScikitBuild"):
            fpath = getattr(finder, "path", None)
            if fpath and fpath not in skip_paths:
                skip_paths.append(str(fpath))
    if skip_paths:
        env["SKBUILD_EDITABLE_SKIP"] = os.pathsep.join(skip_paths)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    return env


def _execute_two_process_batch(
    selected: list[tuple[str, str, list[str]]],
    root_dir: Path,
) -> dict[str, dict]:
    """Run Process A (serialize + exit) then fresh Process B (reload + verify) for selected cases."""
    script = str(Path(__file__).resolve())
    env = _subprocess_env()

    manifest: list[dict] = []
    for test_name, case_id, expected_h5 in selected:
        case_dir = root_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        manifest.append(
            {
                "test_name": test_name,
                "case_id": case_id,
                "work_dir": str(case_dir),
                "expected_h5": list(expected_h5),
            }
        )
    manifest_path = root_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    # Process A: run Phase A for each selected case, store SimulationHistoryH5, close, exit.
    res_a_path = root_dir / "results_a.json"
    proc_a = subprocess.run(
        [sys.executable, script, "process_a", str(manifest_path), str(res_a_path)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    data_a = json.loads(res_a_path.read_text()) if res_a_path.is_file() else {}
    cases_a = data_a.get("cases", {})

    # Verify H5 artifacts exist on disk after Process A has exited.
    ready_manifest: list[dict] = []
    missing_by_case: dict[str, list[str]] = {}
    for entry in manifest:
        cid = entry["case_id"]
        cdir = Path(entry["work_dir"])
        if proc_a.returncode == 0 and cases_a.get(cid, {}).get("ok"):
            missing = [
                rel
                for rel in entry["expected_h5"]
                if not ((cdir / rel).is_file() and (cdir / rel).stat().st_size > 0)
            ]
            missing_by_case[cid] = missing
            if not missing:
                ready_manifest.append(entry)
        else:
            missing_by_case[cid] = []

    # Process B: fresh interpreter opens SimulationHistoryH5, calls fill_into, verifies parity.
    res_b_path = root_dir / "results_b.json"
    proc_b = None
    data_b: dict = {}
    if ready_manifest:
        ready_path = root_dir / "manifest_b.json"
        ready_path.write_text(json.dumps(ready_manifest))
        proc_b = subprocess.run(
            [sys.executable, script, "process_b", str(ready_path), str(res_b_path)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if res_b_path.is_file():
            data_b = json.loads(res_b_path.read_text())
    cases_b = data_b.get("cases", {})

    out: dict[str, dict] = {}
    for entry in manifest:
        cid = entry["case_id"]
        out[entry["test_name"]] = {
            "case_name": cid,
            "work_dir": Path(entry["work_dir"]),
            "proc_a": proc_a,
            "pid_a": data_a.get("pid"),
            "case_a": cases_a.get(cid),
            "missing_h5": missing_by_case[cid],
            "proc_b": proc_b,
            "pid_b": data_b.get("pid"),
            "case_b": cases_b.get(cid),
        }
    return out


def _assert_two_process_result(res: dict) -> None:
    case_name = res["case_name"]
    proc_a = res["proc_a"]
    assert proc_a.returncode == 0, (
        f"[{case_name} Process A] exited with rc={proc_a.returncode}\n"
        f"STDOUT:\n{proc_a.stdout}\nSTDERR:\n{proc_a.stderr}"
    )
    case_a = res["case_a"]
    assert case_a is not None and case_a.get("ok"), (
        f"[{case_name} Process A] failed:\n{(case_a or {}).get('error', 'missing result')}"
    )
    assert not res["missing_h5"], (
        f"[{case_name}] missing/empty H5 files in {res['work_dir']}: {res['missing_h5']}"
    )
    proc_b = res["proc_b"]
    assert proc_b is not None and proc_b.returncode == 0, (
        f"[{case_name} Process B] exited with rc={proc_b.returncode if proc_b else None}\n"
        f"STDOUT:\n{proc_b.stdout if proc_b else ''}\n"
        f"STDERR:\n{proc_b.stderr if proc_b else ''}"
    )
    case_b = res["case_b"]
    assert case_b is not None and case_b.get("ok"), (
        f"[{case_name} Process B] failed:\n{(case_b or {}).get('error', 'missing result')}"
    )
    pid_parent = os.getpid()
    pid_a = int(res["pid_a"])
    pid_b = int(res["pid_b"])
    assert pid_a != pid_parent
    assert pid_b != pid_parent
    assert pid_a != pid_b


# ---------------------------------------------------------------------------
# Case 1: Delayed ramp + HeunStochastic (white Additive, numpy MT19937)
#         + Raw & non-integer-ratio TemporalAverage
# ---------------------------------------------------------------------------

_C1_DT = 0.0625
_C1_PERIOD = 0.45  # period / dt = 7.2 (non-integer ratio -> istep = 7)
_C1_N_PART1 = 17  # mid-window ((6 + 17) % 7 == 2)
_C1_N_PART2 = 17
_C1_SEED = 202611
_C1_DECOY_SEED = 999991
_C1_WEIGHTS = np.array(
    [
        [0.0, 0.42, 0.18],
        [0.31, 0.0, 0.27],
        [0.22, 0.36, 0.0],
    ],
    dtype=np.float64,
)
_C1_DELAYS = np.array(
    [
        [0.0, 1.0, 4.0],
        [3.0, 0.0, 6.0],
        [5.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)


def _c1_ic_main(horizon: int) -> np.ndarray:
    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([-0.35, 0.25, 0.55]) + 0.065 * t
        ic[t, 1, :, 0] = np.array([0.40, -0.20, 0.15]) - 0.045 * t
    return ic


def _c1_build_sim(ic: np.ndarray, backend: str, seed: int):
    _, _, _, coupling, integrators, models, monitors, noise, ClassicSimulator = (
        _tvb_core_modules()
    )
    nz = noise.Additive(
        nsig=np.array([0.02, 0.015], dtype=np.float64),
        ntau=0.0,
        random_stream=np.random.RandomState(seed),
    )
    return ClassicSimulator(
        connectivity=_make_connectivity(_C1_WEIGHTS, _C1_DELAYS, _C1_DT),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.12]), b=np.array([0.01])),
        integrator=integrators.HeunStochastic(dt=_C1_DT, noise=nz),
        initial_conditions=ic.copy(),
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=_C1_PERIOD)],
        simulation_length=(_C1_N_PART1 + _C1_N_PART2) * _C1_DT,
        backend=backend,
        rng_mode="numpy",
    ).configure()


def _case1_process_a(work_dir: Path) -> None:
    conn_probe = _make_connectivity(_C1_WEIGHTS, _C1_DELAYS, _C1_DT)
    conn_probe.set_idelays(_C1_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 7

    ic_main = _c1_ic_main(horizon)
    sim_a = _c1_build_sim(ic_main, backend="cpp", seed=_C1_SEED)
    assert sim_a.current_step == horizon - 1 == 6
    assert sim_a.monitors[1].istep == 7

    part1_out = sim_a.run(n_steps=_C1_N_PART1)
    assert sim_a.last_run_diagnostics["executor"] == "cpp"
    assert sim_a.last_run_diagnostics["rng"] == "numpy_mt19937"
    assert sim_a.current_step == (horizon - 1) + _C1_N_PART1 == 23

    _save_sim_history(sim_a, work_dir / "hist.h5")
    np.savez(
        work_dir / "part1.npz",
        t0=part1_out[0][0],
        y0=part1_out[0][1],
        t1=part1_out[1][0],
        y1=part1_out[1][1],
    )


def _case1_process_b(work_dir: Path) -> None:
    h5_path = work_dir / "hist.h5"
    conn_probe = _make_connectivity(_C1_WEIGHTS, _C1_DELAYS, _C1_DT)
    conn_probe.set_idelays(_C1_DT)
    horizon = int(conn_probe.horizon)
    ic_main = _c1_ic_main(horizon)
    ic_decoy = np.full((horizon, 2, 3, 1), -7.25, dtype=np.float64)

    sim_py = _c1_build_sim(ic_decoy, backend="python", seed=_C1_DECOY_SEED)
    sim_cpp = _c1_build_sim(ic_decoy, backend="cpp", seed=_C1_DECOY_SEED)
    sh_py = _load_sim_history_into(sim_py, h5_path)
    sh_cpp = _load_sim_history_into(sim_cpp, h5_path)

    assert sh_py.current_step == sh_cpp.current_step == (horizon - 1) + _C1_N_PART1
    assert sh_cpp.monitor_stock_2.shape == (7, 2, 3, 1)
    assert sh_cpp.integrator_noise_rng_state_algo == "MT19937"

    out2_py = sim_py.run(n_steps=_C1_N_PART2)
    out2_cpp = sim_cpp.run(n_steps=_C1_N_PART2)
    assert sim_py.last_run_diagnostics["executor"] == "python"
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    assert sim_cpp.last_run_diagnostics["rng"] == "numpy_mt19937"

    # 1. Python-resumed vs C++-resumed parity on outputs, state, ALL history slots,
    #    monitor _stock, MT19937 state, and next random draw.
    for mi, ((t_py, y_py), (t_cpp, y_cpp)) in enumerate(zip(out2_py, out2_cpp)):
        np.testing.assert_allclose(
            t_cpp, t_py, rtol=1e-12, atol=1e-12, err_msg=f"mon {mi} t mismatch"
        )
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=5e-4, atol=5e-4, err_msg=f"mon {mi} data mismatch"
        )

    assert sim_cpp.current_step == sim_py.current_step == (horizon - 1) + _C1_N_PART1 + _C1_N_PART2
    np.testing.assert_allclose(sim_cpp.current_state, sim_py.current_state, rtol=5e-4, atol=5e-4)
    assert sim_cpp.history.buffer.shape == sim_py.history.buffer.shape == (horizon, 1, 3, 1)
    np.testing.assert_allclose(sim_cpp.history.buffer, sim_py.history.buffer, rtol=5e-4, atol=5e-4)
    for slot in range(horizon):
        assert float(np.max(np.abs(sim_cpp.history.buffer[slot] - ic_decoy[slot, :1]))) > 1.0
    np.testing.assert_allclose(
        sim_cpp.monitors[1]._stock, sim_py.monitors[1]._stock, rtol=5e-4, atol=5e-4
    )

    _assert_mt_state_equal(
        sim_cpp.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg="Case 1 resumed Python vs C++",
    )
    next_py = sim_py.integrator.noise.random_stream.normal(size=8)
    next_cpp = sim_cpp.integrator.noise.random_stream.normal(size=8)
    np.testing.assert_array_equal(next_cpp, next_py)

    # 2. C++-resumed (Process A + Process B) vs uninterrupted full C++ run (bit-exact!).
    p1 = np.load(work_dir / "part1.npz")
    combined_cpp = [
        (np.concatenate([p1["t0"], out2_cpp[0][0]]), np.concatenate([p1["y0"], out2_cpp[0][1]], axis=0)),
        (np.concatenate([p1["t1"], out2_cpp[1][0]]), np.concatenate([p1["y1"], out2_cpp[1][1]], axis=0)),
    ]

    sim_cpp_full = _c1_build_sim(ic_main, backend="cpp", seed=_C1_SEED)
    full_cpp = sim_cpp_full.run(n_steps=_C1_N_PART1 + _C1_N_PART2)
    assert sim_cpp_full.last_run_diagnostics["executor"] == "cpp"

    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(full_cpp, combined_cpp)):
        np.testing.assert_array_equal(t_c, t_u, err_msg=f"uninterrupted mon {mi} t mismatch")
        np.testing.assert_array_equal(y_c, y_u, err_msg=f"uninterrupted mon {mi} data mismatch")

    assert sim_cpp.current_step == sim_cpp_full.current_step
    np.testing.assert_array_equal(sim_cpp.current_state, sim_cpp_full.current_state)
    np.testing.assert_array_equal(sim_cpp.history.buffer, sim_cpp_full.history.buffer)
    np.testing.assert_array_equal(sim_cpp.monitors[1]._stock, sim_cpp_full.monitors[1]._stock)
    next_full = sim_cpp_full.integrator.noise.random_stream.normal(size=8)
    np.testing.assert_array_equal(next_cpp, next_full)


# ---------------------------------------------------------------------------
# Case 2: Delayed Generic2dOscillator + Bold stopped at interim-only,
#         mid-interim (non-persisted _interim_stock), and normal boundaries
# ---------------------------------------------------------------------------

_C2_DT = 0.5
_C2_PERIOD = 20.0  # istep = 40; _interim_istep = 8 (since _stock_sample_rate = 0.25/ms)
_C2_HRF_LEN = 80.0  # _stock_steps = 20
_C2_TOTAL_END_STEP = 80
_C2_WEIGHTS = np.array(
    [
        [0.0, 0.35, 0.15],
        [0.25, 0.0, 0.30],
        [0.18, 0.28, 0.0],
    ],
    dtype=np.float64,
)
_C2_DELAYS = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 4.0],
        [3.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)
# horizon = 5 -> init_step = 4.
# Three boundary stops (label, n_part1):
#   - interim_only:    end_step = 24 (24 % 8 == 0, 24 % 40 != 0)
#   - mid_interim:     end_step = 29 (29 % 8 == 5, 29 % 40 != 0 -> _interim_stock lost on H5 reload)
#   - normal_emission: end_step = 40 (40 % 40 == 0)
_C2_BOUNDARIES = (
    ("interim_only", 20),
    ("mid_interim", 25),
    ("normal_emission", 36),
)


def _c2_ic_main(horizon: int) -> np.ndarray:
    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([-0.4, 0.15, 0.55]) + 0.05 * t
        ic[t, 1, :, 0] = np.array([0.45, -0.10, -0.35]) - 0.03 * t
    return ic


def _c2_build_sim(ic: np.ndarray, backend: str):
    from tvb.datatypes import equations

    _, _, _, coupling, integrators, models, monitors, _, ClassicSimulator = (
        _tvb_core_modules()
    )
    return ClassicSimulator(
        connectivity=_make_connectivity(_C2_WEIGHTS, _C2_DELAYS, _C2_DT),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.08]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=_C2_DT),
        initial_conditions=ic.copy(),
        monitors=[
            monitors.Bold(
                period=_C2_PERIOD,
                hrf_length=_C2_HRF_LEN,
                hrf_kernel=equations.FirstOrderVolterra(),
                variables_of_interest=np.array([0]),
            )
        ],
        simulation_length=_C2_TOTAL_END_STEP * _C2_DT,
        backend=backend,
    ).configure()


def _case2_process_a(work_dir: Path) -> None:
    conn_probe = _make_connectivity(_C2_WEIGHTS, _C2_DELAYS, _C2_DT)
    conn_probe.set_idelays(_C2_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 5
    ic_main = _c2_ic_main(horizon)

    for label, n_part1 in _C2_BOUNDARIES:
        sim_a = _c2_build_sim(ic_main, backend="cpp")
        mon = sim_a.monitors[0]
        assert mon.istep == 40
        assert mon._interim_istep == 8
        assert sim_a.current_step == horizon - 1 == 4

        [(t1, y1)] = sim_a.run(n_steps=n_part1)
        assert sim_a.last_run_diagnostics["executor"] == "cpp"
        end_step = sim_a.current_step
        assert end_step == (horizon - 1) + n_part1

        if label == "interim_only":
            assert end_step % mon._interim_istep == 0
            assert end_step % mon.istep != 0
            assert t1.size == 0
        elif label == "mid_interim":
            assert end_step % mon._interim_istep != 0
            assert end_step % mon.istep != 0
            assert t1.size == 0
            assert float(np.max(np.abs(mon._interim_stock))) > 1e-3
        elif label == "normal_emission":
            assert end_step % mon.istep == 0
            assert t1.size == 1 and y1.shape == (1, 1, 3, 1)

        _save_sim_history(sim_a, work_dir / f"bold_{label}.h5")


def _case2_process_b(work_dir: Path) -> None:
    conn_probe = _make_connectivity(_C2_WEIGHTS, _C2_DELAYS, _C2_DT)
    conn_probe.set_idelays(_C2_DT)
    horizon = int(conn_probe.horizon)
    ic_decoy = np.full((horizon, 2, 3, 1), -6.5, dtype=np.float64)

    for label, n_part1 in _C2_BOUNDARIES:
        h5_path = work_dir / f"bold_{label}.h5"
        end_step = (horizon - 1) + n_part1
        n_part2 = _C2_TOTAL_END_STEP - end_step

        sim_py = _c2_build_sim(ic_decoy, backend="python")
        sim_cpp = _c2_build_sim(ic_decoy, backend="cpp")
        _load_sim_history_into(sim_py, h5_path)
        _load_sim_history_into(sim_cpp, h5_path)

        # Verify H5 does NOT store _interim_stock (freshly zero in both) while _stock IS restored.
        assert np.all(sim_py.monitors[0]._interim_stock == 0.0)
        assert np.all(sim_cpp.monitors[0]._interim_stock == 0.0)
        assert float(np.max(np.abs(sim_cpp.monitors[0]._stock))) > 1e-3
        np.testing.assert_array_equal(sim_cpp.monitors[0]._stock, sim_py.monitors[0]._stock)

        [(t_py, y_py)] = sim_py.run(n_steps=n_part2)
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_part2)
        assert sim_py.last_run_diagnostics["executor"] == "python"
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"

        expected_samples = 1 if label == "normal_emission" else 2
        assert t_py.size == expected_samples
        assert t_cpp.size == expected_samples

        np.testing.assert_allclose(
            t_cpp, t_py, rtol=1e-12, atol=1e-12, err_msg=f"BOLD {label}: time mismatch"
        )
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=5e-4, atol=1e-4, err_msg=f"BOLD {label}: output mismatch"
        )
        assert sim_cpp.current_step == sim_py.current_step == _C2_TOTAL_END_STEP
        np.testing.assert_allclose(
            sim_cpp.current_state,
            sim_py.current_state,
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"BOLD {label}: current_state mismatch",
        )
        np.testing.assert_allclose(
            sim_cpp.history.buffer,
            sim_py.history.buffer,
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"BOLD {label}: history.buffer mismatch",
        )
        np.testing.assert_allclose(
            sim_cpp.monitors[0]._stock,
            sim_py.monitors[0]._stock,
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"BOLD {label}: _stock mismatch",
        )
        np.testing.assert_allclose(
            sim_cpp.monitors[0]._interim_stock,
            sim_py.monitors[0]._interim_stock,
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"BOLD {label}: _interim_stock mismatch",
        )


# ---------------------------------------------------------------------------
# Case 3: StimuliRegion (PulseTrain) & cortical StimuliSurface (mapped &
#         unmapped/padded vertex weights + PulseTrain) pulse-restart parity
# ---------------------------------------------------------------------------

_C3_DT = 0.05
_C3_N_PART1 = 15  # 0.75 ms (mid pulse train)
_C3_N_PART2 = 16  # 0.80 ms (restarts pulse clock from 0.0 on new call)
_C3_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.30, 0.0, 0.35],
        [0.15, 0.40, 0.0],
    ],
    dtype=np.float64,
)
_C3_DELAYS_3 = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
        [3.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)
_C3_WEIGHTS_5 = np.array(
    [
        [0.0, 0.40, 0.20, 0.15, 0.05],
        [0.30, 0.0, 0.35, 0.0, 0.25],
        [0.10, 0.25, 0.0, 0.45, 0.15],
        [0.20, 0.0, 0.30, 0.0, 0.35],
        [0.15, 0.35, 0.10, 0.20, 0.0],
    ],
    dtype=np.float64,
)
_C3_DELAYS_5 = np.array(
    [
        [0.0, 1.0, 3.0, 2.0, 4.0],
        [2.0, 0.0, 1.0, 3.0, 2.0],
        [3.0, 2.0, 0.0, 1.0, 4.0],
        [1.0, 4.0, 2.0, 0.0, 3.0],
        [4.0, 2.0, 3.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def _c3_pulse_train():
    from tvb.datatypes import equations

    return equations.PulseTrain(
        parameters={"onset": 0.1, "T": 0.5, "tau": 0.25, "amp": 1.4}
    )


def _c3_ic(horizon: int, n_nodes: int) -> np.ndarray:
    ic = np.zeros((horizon, 2, n_nodes, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.linspace(-0.4, 0.5, n_nodes) + 0.04 * t
        ic[t, 1, :, 0] = np.linspace(0.3, -0.2, n_nodes) - 0.03 * t
    return ic


def _c3_build_region_sim(
    ic: np.ndarray,
    backend: str,
    with_stim: bool = True,
):
    from tvb.datatypes import patterns

    _, _, _, coupling, integrators, models, monitors, _, ClassicSimulator = (
        _tvb_core_modules()
    )
    conn = _make_connectivity(_C3_WEIGHTS_3, _C3_DELAYS_3, _C3_DT)
    stim = None
    if with_stim:
        stim = patterns.StimuliRegion(
            connectivity=conn,
            weight=np.array([1.2, 0.0, 0.65], dtype=np.float64),
            temporal=_c3_pulse_train(),
        )
    return ClassicSimulator(
        connectivity=conn,
        stimulus=stim,
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.18]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=_C3_DT),
        initial_conditions=ic.copy(),
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=4 * _C3_DT)],
        simulation_length=(_C3_N_PART1 + _C3_N_PART2) * _C3_DT,
        backend=backend,
    ).configure()


def _c3_build_surface_sim(
    ic: np.ndarray,
    backend: str,
    *,
    padded_unmapped: bool = False,
    with_stim: bool = True,
):
    from tvb.datatypes import equations, patterns

    _, _, _, coupling, integrators, models, monitors, _, ClassicSimulator = (
        _tvb_core_modules()
    )
    if padded_unmapped:
        conn = _make_connectivity(_C3_WEIGHTS_5, _C3_DELAYS_5, _C3_DT)
    else:
        conn = _make_connectivity(_C3_WEIGHTS_3, _C3_DELAYS_3, _C3_DT)
    ctx = _make_synthetic_cortex(conn, coupling_strength=0.35, vertex_rm=_SURF_VERTEX_RM)
    stim = None
    if with_stim:
        stim = patterns.StimuliSurface(
            surface=ctx.surface,
            focal_points_triangles=np.array([0], dtype=np.int32),
            spatial=equations.Gaussian(
                parameters={"amp": 1.5, "sigma": 1.2, "midpoint": 0.0, "offset": 0.0}
            ),
            temporal=_c3_pulse_train(),
        )
    return ClassicSimulator(
        connectivity=conn,
        surface=ctx,
        stimulus=stim,
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.18]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=_C3_DT),
        initial_conditions=ic.copy(),
        monitors=[monitors.Raw()],
        simulation_length=(_C3_N_PART1 + _C3_N_PART2) * _C3_DT,
        backend=backend,
    ).configure()


def _case3_process_a(work_dir: Path) -> None:
    from tvb.simulator.backend.cpp.ir_adapters import lower_classic_simulator
    # 3a. StimuliRegion (PulseTrain)
    sim_reg = _c3_build_region_sim(_c3_ic(4, 3), backend="cpp")
    sim_reg.run(n_steps=_C3_N_PART1)
    assert sim_reg.last_run_diagnostics["executor"] == "cpp"
    _save_sim_history(sim_reg, work_dir / "stim_region.h5")

    # 3b. Cortical StimuliSurface (all-mapped 6-vertex / 3-ROI)
    sim_surf = _c3_build_surface_sim(_c3_ic(4, 6), backend="cpp", padded_unmapped=False)
    sim_surf.run(n_steps=_C3_N_PART1)
    assert sim_surf.last_run_diagnostics["executor"] == "cpp"
    _save_sim_history(sim_surf, work_dir / "stim_surface_mapped.h5")

    # 3c. Cortical StimuliSurface with unmapped subcortical ROIs (6 cortical + 2 padded -> 8 nodes)
    sim_pad = _c3_build_surface_sim(_c3_ic(5, 8), backend="cpp", padded_unmapped=True)
    net_spec_pad, _, _ = lower_classic_simulator(sim_pad, n_steps=_C3_N_PART1)
    sp_w = np.asarray(net_spec_pad.subnets[0].stimuli[0].spatial_weights)
    assert sp_w.shape == (8,)
    assert np.any(sp_w[:6] > 0.0)
    np.testing.assert_array_equal(sp_w[6:], np.zeros(2, dtype=np.float32))
    sim_pad.run(n_steps=_C3_N_PART1)
    assert sim_pad.last_run_diagnostics["executor"] == "cpp"
    _save_sim_history(sim_pad, work_dir / "stim_surface_padded.h5")


def _case3_process_b(work_dir: Path) -> None:
    # 3a. StimuliRegion: Python-reloaded vs C++-reloaded parity on pulse restart
    ic_decoy_reg = np.full((4, 2, 3, 1), -5.5, dtype=np.float64)
    reg_py = _c3_build_region_sim(ic_decoy_reg, backend="python", with_stim=True)
    reg_cpp = _c3_build_region_sim(ic_decoy_reg, backend="cpp", with_stim=True)
    reg_nostim = _c3_build_region_sim(ic_decoy_reg, backend="cpp", with_stim=False)
    _load_sim_history_into(reg_py, work_dir / "stim_region.h5")
    _load_sim_history_into(reg_cpp, work_dir / "stim_region.h5")
    _load_sim_history_into(reg_nostim, work_dir / "stim_region.h5")

    out_reg_py = reg_py.run(n_steps=_C3_N_PART2)
    out_reg_cpp = reg_cpp.run(n_steps=_C3_N_PART2)
    out_reg_nostim = reg_nostim.run(n_steps=_C3_N_PART2)
    assert reg_py.last_run_diagnostics["executor"] == "python"
    assert reg_cpp.last_run_diagnostics["executor"] == "cpp"

    # Restarted pulse train (onset=0.1 ms = 2 steps into resumed call) must strongly
    # affect resumed trajectory relative to no-stimulus control.
    assert float(np.max(np.abs(out_reg_cpp[0][1] - out_reg_nostim[0][1]))) > 5e-2
    for mi, ((t_py, y_py), (t_cpp, y_cpp)) in enumerate(zip(out_reg_py, out_reg_cpp)):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=5e-4, atol=5e-4, err_msg=f"StimuliRegion mon {mi} mismatch"
        )
    assert reg_cpp.current_step == reg_py.current_step == 3 + _C3_N_PART1 + _C3_N_PART2
    np.testing.assert_allclose(reg_cpp.current_state, reg_py.current_state, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(reg_cpp.history.buffer, reg_py.history.buffer, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(
        reg_cpp.monitors[1]._stock, reg_py.monitors[1]._stock, rtol=5e-4, atol=5e-4
    )

    # 3b. Cortical StimuliSurface (mapped 6-vertex / 3-ROI): Python-reloaded vs C++-reloaded
    ic_decoy_s6 = np.full((4, 2, 6, 1), -5.5, dtype=np.float64)
    s6_py = _c3_build_surface_sim(ic_decoy_s6, backend="python", padded_unmapped=False, with_stim=True)
    s6_cpp = _c3_build_surface_sim(ic_decoy_s6, backend="cpp", padded_unmapped=False, with_stim=True)
    s6_nostim = _c3_build_surface_sim(ic_decoy_s6, backend="cpp", padded_unmapped=False, with_stim=False)
    _load_sim_history_into(s6_py, work_dir / "stim_surface_mapped.h5")
    _load_sim_history_into(s6_cpp, work_dir / "stim_surface_mapped.h5")
    _load_sim_history_into(s6_nostim, work_dir / "stim_surface_mapped.h5")

    [(t_s6_py, y_s6_py)] = s6_py.run(n_steps=_C3_N_PART2)
    [(t_s6_cpp, y_s6_cpp)] = s6_cpp.run(n_steps=_C3_N_PART2)
    [(_, y_s6_nostim)] = s6_nostim.run(n_steps=_C3_N_PART2)
    assert s6_py.last_run_diagnostics["executor"] == "python"
    assert s6_cpp.last_run_diagnostics["executor"] == "cpp"

    assert float(np.max(np.abs(y_s6_cpp - y_s6_nostim))) > 5e-2
    np.testing.assert_allclose(t_s6_cpp, t_s6_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_s6_cpp, y_s6_py, rtol=5e-4, atol=5e-4)
    assert s6_cpp.current_step == s6_py.current_step == 3 + _C3_N_PART1 + _C3_N_PART2
    np.testing.assert_allclose(s6_cpp.current_state, s6_py.current_state, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(s6_cpp.history.buffer, s6_py.history.buffer, rtol=5e-4, atol=5e-4)

    # 3c. Cortical StimuliSurface (unmapped/padded 6 cortical + 2 subcortical = 8 nodes):
    #     verify padded weights, two-process reload parity vs in-process C++ restart,
    #     and exact parity with a Python-reloaded simulator whose spatial_pattern is
    #     explicitly zero-padded to match the 8-node space.
    ic_decoy_s8 = np.full((5, 2, 8, 1), -5.5, dtype=np.float64)
    s8_cpp = _c3_build_surface_sim(ic_decoy_s8, backend="cpp", padded_unmapped=True, with_stim=True)
    s8_py = _c3_build_surface_sim(ic_decoy_s8, backend="python", padded_unmapped=True, with_stim=True)
    # Pad classic Python's StimuliSurface spatial_pattern to 8 nodes to mirror C++ zero-padding.
    s8_py.stimulus._spatial_pattern = np.vstack(
        [s8_py.stimulus.spatial_pattern, np.zeros((2, 1), dtype=np.float64)]
    )
    _load_sim_history_into(s8_cpp, work_dir / "stim_surface_padded.h5")
    _load_sim_history_into(s8_py, work_dir / "stim_surface_padded.h5")

    [(t_s8_cpp, y_s8_cpp)] = s8_cpp.run(n_steps=_C3_N_PART2)
    [(t_s8_py, y_s8_py)] = s8_py.run(n_steps=_C3_N_PART2)
    assert s8_cpp.last_run_diagnostics["executor"] == "cpp"
    assert s8_py.last_run_diagnostics["executor"] == "python"

    assert y_s8_cpp.shape == (_C3_N_PART2, 2, 8, 1)
    np.testing.assert_allclose(t_s8_cpp, t_s8_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_s8_cpp, y_s8_py, rtol=5e-4, atol=5e-4)
    assert s8_cpp.current_step == s8_py.current_step == 4 + _C3_N_PART1 + _C3_N_PART2
    np.testing.assert_allclose(s8_cpp.current_state, s8_py.current_state, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(s8_cpp.history.buffer, s8_py.history.buffer, rtol=5e-4, atol=5e-4)

    # Also verify bit-exact parity against an in-process two-call C++ restart.
    s8_ref = _c3_build_surface_sim(_c3_ic(5, 8), backend="cpp", padded_unmapped=True, with_stim=True)
    s8_ref.run(n_steps=_C3_N_PART1)
    [(t_s8_ref, y_s8_ref)] = s8_ref.run(n_steps=_C3_N_PART2)
    np.testing.assert_array_equal(t_s8_cpp, t_s8_ref)
    np.testing.assert_array_equal(y_s8_cpp, y_s8_ref)
    np.testing.assert_array_equal(s8_cpp.current_state, s8_ref.current_state)
    np.testing.assert_array_equal(s8_cpp.history.buffer, s8_ref.history.buffer)


# ---------------------------------------------------------------------------
# Case 4: Retained streaming iterator it.close() + zero-weight long-delay
#         history buffer (horizon=9 > max non-zero edge delay=2)
# ---------------------------------------------------------------------------

_C4_DT = 0.0625
_C4_N_TOTAL = 24
_C4_K_YIELDS = 11  # > horizon=9 so every slot wraps, and mid-window for TemporalAverage(istep=4)
_C4_WEIGHTS = np.array(
    [
        [0.0, 0.35, 0.0],
        [0.25, 0.0, 0.0],
        [0.0, 0.20, 0.0],
    ],
    dtype=np.float64,
)
# Zero-weight edge (0, 2) has delay = 8 steps -> horizon = 9 slots, whereas max
# non-zero weight edge has delay = 2 steps (retained-edge horizon would only be 3).
_C4_DELAYS = np.array(
    [
        [0.0, 1.0, 8.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def _c4_ic_main(horizon: int) -> np.ndarray:
    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.30, -0.45, 0.55]) + 0.06 * t
        ic[t, 1, :, 0] = np.array([-0.20, 0.35, -0.15]) - 0.04 * t
    return ic


def _c4_build_sim(ic: np.ndarray, backend: str):
    _, _, _, coupling, integrators, models, monitors, _, ClassicSimulator = (
        _tvb_core_modules()
    )
    return ClassicSimulator(
        connectivity=_make_connectivity(_C4_WEIGHTS, _C4_DELAYS, _C4_DT),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.16]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=_C4_DT),
        initial_conditions=ic.copy(),
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=4 * _C4_DT)],
        simulation_length=_C4_N_TOTAL * _C4_DT,
        backend=backend,
    ).configure()


def _case4_process_a(work_dir: Path) -> None:
    conn_probe = _make_connectivity(_C4_WEIGHTS, _C4_DELAYS, _C4_DT)
    conn_probe.set_idelays(_C4_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 9

    ic_main = _c4_ic_main(horizon)
    sim_a = _c4_build_sim(ic_main, backend="cpp")
    assert sim_a.history.buffer.shape == (9, 1, 3, 1)
    assert sim_a.current_step == 8

    # Stream via iter(sim(simulation_length=...)), take k yields, retain `it`, call it.close().
    it = iter(sim_a(simulation_length=_C4_N_TOTAL * _C4_DT))
    taken = [next(it) for _ in range(_C4_K_YIELDS)]
    it.close()

    # While `it` is still retained in local scope, state must already be committed.
    assert it is not None
    assert sim_a.last_run_diagnostics["executor"] == "cpp"
    assert sim_a.current_step == (horizon - 1) + _C4_K_YIELDS == 19
    for slot in range(horizon):
        assert float(np.max(np.abs(sim_a.history.buffer[slot] - ic_main[slot, :1]))) > 1e-3

    _save_sim_history(sim_a, work_dir / "stream_zero_weight.h5")

    t0_early = np.asarray([r[0][0] for r in taken if r[0] is not None], dtype=np.float64)
    y0_early = np.stack([r[0][1] for r in taken if r[0] is not None], axis=0)
    t1_early = np.asarray([r[1][0] for r in taken if r[1] is not None], dtype=np.float64)
    y1_early = np.stack([r[1][1] for r in taken if r[1] is not None], axis=0)
    np.savez(
        work_dir / "early.npz",
        t0=t0_early,
        y0=y0_early,
        t1=t1_early,
        y1=y1_early,
    )


def _case4_process_b(work_dir: Path) -> None:
    h5_path = work_dir / "stream_zero_weight.h5"
    horizon = 9
    ic_main = _c4_ic_main(horizon)
    ic_decoy = np.full((horizon, 2, 3, 1), -8.25, dtype=np.float64)

    sim_py = _c4_build_sim(ic_decoy, backend="python")
    sim_cpp = _c4_build_sim(ic_decoy, backend="cpp")
    _load_sim_history_into(sim_py, h5_path)
    _load_sim_history_into(sim_cpp, h5_path)

    # Pre-resume check against classic Python run for exactly k steps: ALL 9 history
    # buffer slots (including slots > max non-zero edge delay) must match!
    sim_py_p1_ref = _c4_build_sim(ic_main, backend="python")
    sim_py_p1_ref.run(n_steps=_C4_K_YIELDS)
    assert sim_cpp.current_step == sim_py.current_step == sim_py_p1_ref.current_step == 19
    assert sim_cpp.history.buffer.shape == (9, 1, 3, 1)
    np.testing.assert_allclose(
        sim_cpp.current_state, sim_py_p1_ref.current_state, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_cpp.history.buffer, sim_py_p1_ref.history.buffer, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_cpp.monitors[1]._stock, sim_py_p1_ref.monitors[1]._stock, rtol=5e-4, atol=5e-4
    )

    # Resume remaining steps on both Python and C++.
    n_rem = _C4_N_TOTAL - _C4_K_YIELDS
    rem_py = sim_py.run(simulation_length=n_rem * _C4_DT)
    rem_cpp = sim_cpp.run(simulation_length=n_rem * _C4_DT)
    assert sim_py.last_run_diagnostics["executor"] == "python"
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"

    # Python-resumed vs C++-resumed parity on outputs, state, ALL 9 history slots, _stock.
    for mi, ((t_py, y_py), (t_cpp, y_cpp)) in enumerate(zip(rem_py, rem_cpp)):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=5e-4, atol=5e-4, err_msg=f"Case 4 resumed mon {mi} mismatch"
        )
    assert sim_cpp.current_step == sim_py.current_step == (horizon - 1) + _C4_N_TOTAL == 32
    np.testing.assert_allclose(sim_cpp.current_state, sim_py.current_state, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(sim_cpp.history.buffer, sim_py.history.buffer, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(
        sim_cpp.monitors[1]._stock, sim_py.monitors[1]._stock, rtol=5e-4, atol=5e-4
    )

    # Bit-exactness of Process A streamed early yields + Process B C++-resumed vs full C++ run.
    early = np.load(work_dir / "early.npz")
    combined_cpp = [
        (np.concatenate([early["t0"], rem_cpp[0][0]]), np.concatenate([early["y0"], rem_cpp[0][1]], axis=0)),
        (np.concatenate([early["t1"], rem_cpp[1][0]]), np.concatenate([early["y1"], rem_cpp[1][1]], axis=0)),
    ]
    sim_cpp_full = _c4_build_sim(ic_main, backend="cpp")
    full_cpp = sim_cpp_full.run(simulation_length=_C4_N_TOTAL * _C4_DT)
    assert sim_cpp_full.last_run_diagnostics["executor"] == "cpp"

    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(full_cpp, combined_cpp)):
        np.testing.assert_array_equal(t_c, t_u, err_msg=f"Case 4 full mon {mi} t mismatch")
        np.testing.assert_array_equal(y_c, y_u, err_msg=f"Case 4 full mon {mi} data mismatch")
    assert sim_cpp.current_step == sim_cpp_full.current_step
    np.testing.assert_array_equal(sim_cpp.current_state, sim_cpp_full.current_state)
    np.testing.assert_array_equal(sim_cpp.history.buffer, sim_cpp_full.history.buffer)
    np.testing.assert_array_equal(sim_cpp.monitors[1]._stock, sim_cpp_full.monitors[1]._stock)


# ---------------------------------------------------------------------------
# Subprocess dispatcher
# ---------------------------------------------------------------------------

_WORKERS = {
    ("case1", "process_a"): _case1_process_a,
    ("case1", "process_b"): _case1_process_b,
    ("case2", "process_a"): _case2_process_a,
    ("case2", "process_b"): _case2_process_b,
    ("case3", "process_a"): _case3_process_a,
    ("case3", "process_b"): _case3_process_b,
    ("case4", "process_a"): _case4_process_a,
    ("case4", "process_b"): _case4_process_b,
}


# ---------------------------------------------------------------------------
# Pytest test entry points
# ---------------------------------------------------------------------------

_CASE_SPECS = {
    "test_two_process_h5_delayed_ramp_stochastic_python_vs_cpp_and_uninterrupted": (
        "case1",
        ["hist.h5"],
    ),
    "test_two_process_h5_bold_interim_and_normal_boundary_reload_parity": (
        "case2",
        [f"bold_{label}.h5" for label, _ in _C2_BOUNDARIES],
    ),
    "test_two_process_h5_stimuli_region_and_surface_pulse_restart_parity": (
        "case3",
        [
            "stim_region.h5",
            "stim_surface_mapped.h5",
            "stim_surface_padded.h5",
        ],
    ),
    "test_two_process_h5_retained_iterator_close_and_zero_weight_history": (
        "case4",
        ["stream_zero_weight.h5"],
    ),
}


@pytest.fixture(scope="module")
def _two_process_results(request, tmp_path_factory):
    """Run Process A (serialize + exit) then fresh Process B (reload + verify) for selected tests."""
    selected: list[tuple[str, str, list[str]]] = []
    seen: set[str] = set()
    for item in request.session.items:
        name = item.originalname or item.name
        if name in _CASE_SPECS and name not in seen:
            seen.add(name)
            case_id, expected_h5 = _CASE_SPECS[name]
            selected.append((name, case_id, expected_h5))

    if not selected:
        return {}

    root_dir = tmp_path_factory.mktemp("two_process_h5")
    return _execute_two_process_batch(selected, root_dir)


def test_two_process_h5_delayed_ramp_stochastic_python_vs_cpp_and_uninterrupted(
    _two_process_results,
):
    """Two-process H5 round-trip: delayed ramp, white HeunStochastic MT19937,
    Raw + non-integer-ratio TemporalAverage (Python-resumed vs C++-resumed & uninterrupted)."""
    _assert_two_process_result(
        _two_process_results[
            "test_two_process_h5_delayed_ramp_stochastic_python_vs_cpp_and_uninterrupted"
        ]
    )


def test_two_process_h5_bold_interim_and_normal_boundary_reload_parity(
    _two_process_results,
):
    """Two-process H5 round-trip: delayed Generic2dOscillator + Bold stopped at
    interim-only, mid-interim (non-persisted _interim_stock), and normal emission boundaries."""
    _assert_two_process_result(
        _two_process_results[
            "test_two_process_h5_bold_interim_and_normal_boundary_reload_parity"
        ]
    )


def test_two_process_h5_stimuli_region_and_surface_pulse_restart_parity(
    _two_process_results,
):
    """Two-process H5 round-trip: StimuliRegion & cortical StimuliSurface (mapped &
    padded vertex weights) with PulseTrain restart parity between Python and C++."""
    _assert_two_process_result(
        _two_process_results[
            "test_two_process_h5_stimuli_region_and_surface_pulse_restart_parity"
        ]
    )


def test_two_process_h5_retained_iterator_close_and_zero_weight_history(
    _two_process_results,
):
    """Two-process H5 round-trip: streaming iter(sim(simulation_length=...)),
    retained iterator it.close(), and zero-weight long-delay history buffer."""
    _assert_two_process_result(
        _two_process_results[
            "test_two_process_h5_retained_iterator_close_and_zero_weight_history"
        ]
    )


def _run_worker_main(phase: str, manifest_path: Path, results_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text())
    cases_out: dict[str, dict] = {}
    for entry in manifest:
        cid = entry["case_id"]
        cdir = Path(entry["work_dir"])
        try:
            _WORKERS[(cid, phase)](cdir)
            cases_out[cid] = {"ok": True}
        except BaseException:
            cases_out[cid] = {"ok": False, "error": traceback.format_exc()}
    results_path.write_text(json.dumps({"pid": os.getpid(), "cases": cases_out}))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            f"Usage: {sys.argv[0]} <process_a|process_b> <manifest.json> <results.json>"
        )
    _run_worker_main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
