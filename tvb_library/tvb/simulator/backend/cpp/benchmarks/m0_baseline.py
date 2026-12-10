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

"""M0 baseline benchmark and oracle fixture capture for tvb.simulator.backend.cpp v2.

Captures cold setup, steady-state wall time, peak RSS (bytes), extension binary
size, and deterministic reference checksums across 6 bounded workloads sized
safely for 8 GB RAM machines.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.simulator.backend.cpp import CppBackend
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.mosaic import (
    InterProjection,
    IntraProjection,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
)
from tvb.simulator.mosaic.coupling import Linear as MosaicLinear


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    return int(ru if sys.platform == "darwin" else ru * 1024)


def _arr_checksum(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _make_small_connectivity() -> Connectivity:
    w = np.array(
        [[0.0, 0.25, 0.15], [0.30, 0.0, 0.20], [0.10, 0.35, 0.0]],
        dtype=np.float64,
    )
    tracts = np.array(
        [[0.2, 1.2, 3.8], [2.8, 0.2, 8.2], [5.2, 6.8, 0.2]],
        dtype=np.float64,
    )
    conn = Connectivity(
        weights=w,
        tract_lengths=tracts,
        speed=np.array([1.0]),
        region_labels=np.array(["r0", "r1", "r2"]),
        centres=np.zeros((3, 3)),
    )
    conn.configure()
    return conn


def _workload_1_small_w1_regional() -> dict:
    """W=1 small delayed regional Linear: ClassicCompat Python vs MosaicLegacy C++."""
    conn = _make_small_connectivity()
    dt = 0.0625
    conn.set_idelays(dt)
    sim_len = 16.0  # 256 steps
    ic = np.array([[[0.2], [0.5], [-0.3]]], dtype=np.float64)

    # Classic Python oracle
    t0 = time.perf_counter()
    csim = simulator.Simulator(
        model=models.Linear(gamma=np.array([-0.2])),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.15])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.TemporalAverage(period=0.5),),
        initial_conditions=np.repeat(ic[None, ...], conn.horizon, axis=0),
        simulation_length=sim_len,
    ).configure()
    t1 = time.perf_counter()
    [(ct, cd)] = csim.run()
    t2 = time.perf_counter()

    # Mosaic C++ (W=1)
    t3 = time.perf_counter()
    sn = Subnetwork(
        name="reg",
        model=models.Linear(gamma=np.array([-0.2])),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=3,
        node_indices=np.arange(3),
    )
    sn.projections = [
        IntraProjection(
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            weights=sp.csr_matrix(conn.weights),
            lengths=sp.csr_matrix(conn.tract_lengths),
            cv=1.0,
            dt=dt,
            cfun=MosaicLinear(a=np.array([0.15])),
        )
    ]
    ns = NetworkSet(subnets=[sn], projections=[])
    hsim = MosaicSimulator(
        nets=ns,
        monitors=[monitors.TemporalAverage(period=0.5)],
        simulation_length=sim_len,
        backend="cpp",
    )
    hsim.configure()
    t4 = time.perf_counter()
    [(ht, hd)] = hsim.run(initial_conditions=[ic])
    t5 = time.perf_counter()

    max_diff = float(np.max(np.abs(cd - hd)))
    return {
        "name": "W1_small_regional_delayed_linear",
        "classic_setup_ms": round((t1 - t0) * 1e3, 3),
        "classic_run_ms": round((t2 - t1) * 1e3, 3),
        "classic_shape": list(cd.shape),
        "classic_checksum": _arr_checksum(cd),
        "cpp_setup_ms": round((t4 - t3) * 1e3, 3),
        "cpp_run_ms": round((t5 - t4) * 1e3, 3),
        "cpp_shape": list(hd.shape),
        "cpp_checksum": _arr_checksum(hd),
        "max_abs_diff": max_diff,
        "peak_rss_bytes": _peak_rss_bytes(),
    }


def _make_76_mpr_network(dt: float = 0.1) -> tuple[NetworkSet, np.ndarray]:
    conn = Connectivity.from_file()
    conn.speed = np.array([4.0])
    conn.configure()
    n = conn.number_of_regions
    sn = Subnetwork(
        name="cortex",
        model=models.MontbrioPazoRoxin(),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=n,
        node_indices=np.arange(n),
    )
    sn.projections = [
        IntraProjection(
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            weights=sp.csr_matrix(conn.weights * 0.01),
            lengths=sp.csr_matrix(conn.tract_lengths),
            cv=4.0,
            dt=dt,
            cfun=MosaicLinear(a=np.array([0.5])),
        )
    ]
    ns = NetworkSet(subnets=[sn], projections=[])
    sn.configure()
    ns.configure()
    rng = np.random.RandomState(42)
    ic = np.stack(
        [
            rng.uniform(0.1, 0.5, size=(n, 1)),
            rng.uniform(-2.0, -1.0, size=(n, 1)),
        ],
        axis=0,
    ).astype(np.float32)
    return ns, ic


def _workload_2_large_sparse_w1() -> dict:
    """W=1 76-node tvb-data MPR regional run (1000 steps = 100 ms)."""
    ns, ic = _make_76_mpr_network(dt=0.1)
    be = CppBackend()
    mon = [monitors.TemporalAverage(period=1.0)]
    t0 = time.perf_counter()
    comp = be.compile(ns, width=1)
    t1 = time.perf_counter()
    out = comp.run(nstep=1000, initial_states=[ic], monitors=mon)
    t2 = time.perf_counter()
    out2 = comp.run(nstep=1000, initial_states=[ic], monitors=mon)
    t3 = time.perf_counter()
    times, data = out2[0][0]
    return {
        "name": "W1_76node_mpr_regional",
        "compile_ms": round((t1 - t0) * 1e3, 3),
        "first_run_ms": round((t2 - t1) * 1e3, 3),
        "steady_run_ms": round((t3 - t2) * 1e3, 3),
        "out_shape": list(data.shape),
        "checksum": _arr_checksum(data),
        "peak_rss_bytes": _peak_rss_bytes(),
    }


def _workload_3_multirate_sweep() -> dict:
    """Multi-rate 2:1 sweep (16 points, W=4, 1000 master steps)."""
    rng = np.random.RandomState(7)
    n_fast, n_slow = 8, 8
    sn_fast = Subnetwork(
        name="fast",
        model=models.MontbrioPazoRoxin(),
        scheme=integrators.HeunDeterministic(dt=0.05),
        nnodes=n_fast,
    )
    sn_slow = Subnetwork(
        name="slow",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=n_slow,
    )
    w_fs = sp.csr_matrix(rng.uniform(0.0, 0.05, size=(n_slow, n_fast)))
    d_fs = sp.csr_matrix(rng.uniform(1.0, 5.0, size=(n_slow, n_fast)))
    w_sf = sp.csr_matrix(rng.uniform(0.0, 0.05, size=(n_fast, n_slow)))
    d_sf = sp.csr_matrix(rng.uniform(1.0, 5.0, size=(n_fast, n_slow)))
    p1 = InterProjection(
        source=sn_fast,
        target=sn_slow,
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
        weights=w_fs,
        lengths=d_fs,
        cv=2.0,
        dt=0.05,
        cfun=MosaicLinear(a=np.array([0.2])),
    )
    p2 = InterProjection(
        source=sn_slow,
        target=sn_fast,
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
        weights=w_sf,
        lengths=d_sf,
        cv=2.0,
        dt=0.1,
        cfun=MosaicLinear(a=np.array([0.2])),
    )
    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[p1, p2])
    sn_fast.configure()
    sn_slow.configure()
    ns.configure()
    ic_f = np.full((2, n_fast, 1), 0.3, dtype=np.float32)
    ic_s = np.full((2, n_slow, 1), 0.1, dtype=np.float32)
    be = CppBackend()
    grid = {"fast_to_slow.a": np.linspace(0.05, 0.4, 16)}
    t0 = time.perf_counter()
    res = be.sweep(
        ns,
        grid,
        nstep=1000,
        chunk_size=10,
        width=4,
        n_workers=2,
        initial_states=[ic_f, ic_s],
        monitor="tavg",
    )
    t1 = time.perf_counter()
    return {
        "name": "sweep_multirate_2to1_16pts_W4",
        "wall_ms": round((t1 - t0) * 1e3, 3),
        "fast_shape": list(res.tavg["fast"].shape),
        "slow_shape": list(res.tavg["slow"].shape),
        "checksum": _arr_checksum(res.tavg["fast"]),
        "peak_rss_bytes": _peak_rss_bytes(),
    }


def _workload_4_and_5_sweeps() -> tuple[dict, dict]:
    """76-node MPR sweeps (16 pts, W=4, 1000 steps): features-only vs retained tavg."""
    ns, ic = _make_76_mpr_network(dt=0.1)
    be = CppBackend()
    grid = {"cortex.intra.a": np.linspace(0.1, 1.0, 16)}

    t0 = time.perf_counter()
    res_feat = be.sweep(
        ns,
        grid,
        nstep=1000,
        chunk_size=10,
        width=4,
        n_workers=2,
        initial_states=[ic],
        monitor="none",
        features=["mean", "std", "rms"],
    )
    t1 = time.perf_counter()
    w4 = {
        "name": "sweep_76node_mpr_features_only_16pts_W4",
        "wall_ms": round((t1 - t0) * 1e3, 3),
        "feature_keys": sorted(res_feat.online_features["cortex"].keys()),
        "mean_shape": list(res_feat.online_features["cortex"]["mean"].shape),
        "checksum": _arr_checksum(res_feat.online_features["cortex"]["mean"]),
        "peak_rss_bytes": _peak_rss_bytes(),
    }

    t2 = time.perf_counter()
    res_tavg = be.sweep(
        ns,
        grid,
        nstep=1000,
        chunk_size=10,
        width=4,
        n_workers=2,
        initial_states=[ic],
        monitor="tavg",
    )
    t3 = time.perf_counter()
    w5 = {
        "name": "sweep_76node_mpr_retained_tavg_16pts_W4",
        "wall_ms": round((t3 - t2) * 1e3, 3),
        "tavg_shape": list(res_tavg.tavg["cortex"].shape),
        "checksum": _arr_checksum(res_tavg.tavg["cortex"]),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    return w4, w5


def _workload_6_classic_surface() -> dict:
    """Bounded classic surface workload (synthetic 2048-vertex mesh, 200 steps)."""
    rng = np.random.RandomState(123)
    n_roi = 8
    n_vert = 2048
    w = rng.uniform(0.0, 0.1, size=(n_roi, n_roi))
    np.fill_diagonal(w, 0.0)
    tracts = rng.uniform(5.0, 20.0, size=(n_roi, n_roi))
    np.fill_diagonal(tracts, 0.0)
    conn = Connectivity(
        weights=w,
        tract_lengths=tracts,
        speed=np.array([4.0]),
        region_labels=np.array([f"r{i}" for i in range(n_roi)]),
        centres=np.zeros((n_roi, 3)),
    )
    conn.configure()

    # Build a banded sparse local connectivity matrix (avoids geodesic build cost)
    diags = [
        np.full(n_vert, 0.5),
        np.full(n_vert - 1, 0.25),
        np.full(n_vert - 1, 0.25),
    ]
    lc_mat = sp.diags(diags, [0, -1, 1], format="csc")
    surf = CorticalSurface(
        vertices=rng.uniform(-10.0, 10.0, size=(n_vert, 3)),
        triangles=np.array([[0, 1, 2]], dtype=np.int32),
    )
    rm = RegionMapping(
        array_data=np.repeat(np.arange(n_roi, dtype=np.int32), n_vert // n_roi),
        connectivity=conn,
        surface=surf,
    )
    lc = LocalConnectivity(surface=surf, matrix=lc_mat)
    cortex = Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([0.05]),
    )

    dt = 0.25
    t0 = time.perf_counter()
    sim = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=dt),
        surface=cortex,
        monitors=(monitors.TemporalAverage(period=2.0),),
        simulation_length=50.0,  # 200 steps
    ).configure()
    t1 = time.perf_counter()
    [(st, sd)] = sim.run()
    t2 = time.perf_counter()
    return {
        "name": "classic_surface_2048vert_g2d_200steps",
        "n_vertices": n_vert,
        "n_roi": n_roi,
        "setup_ms": round((t1 - t0) * 1e3, 3),
        "run_ms": round((t2 - t1) * 1e3, 3),
        "out_shape": list(sd.shape),
        "checksum": _arr_checksum(sd),
        "peak_rss_bytes": _peak_rss_bytes(),
    }


def main() -> None:
    ext_path = Path(_cpp.__file__)
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "extension_file": str(ext_path),
        "extension_bytes": ext_path.stat().st_size,
        "generic_model_count": len(_cpp.generic_model_table()),
        "workloads": [],
    }
    report["workloads"].append(_workload_1_small_w1_regional())
    report["workloads"].append(_workload_2_large_sparse_w1())
    report["workloads"].append(_workload_3_multirate_sweep())
    w4, w5 = _workload_4_and_5_sweeps()
    report["workloads"].append(w4)
    report["workloads"].append(w5)
    report["workloads"].append(_workload_6_classic_surface())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
