#!/usr/bin/env python3
"""Verify Python 3.10 pure-Python imports (mosaic, simulator, features) and Simulator(backend='auto')."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import tvb
import tvb.simulator.mosaic  # noqa: F401
import tvb.simulator.simulator  # noqa: F401
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.backend.cpp import features
from tvb.simulator.simulator import Simulator


def main() -> int:
    assert sys.version_info[:2] == (3, 10), sys.version_info
    ext_dir = Path(tvb.__file__).resolve().parent / "simulator" / "backend" / "cpp"
    binaries = list(ext_dir.glob("*.so")) + list(ext_dir.glob("*.pyd"))
    assert not binaries, f"Unexpected compiled extension(s) on Python 3.10: {binaries}"

    w = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    tracts = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
    conn = Connectivity(
        weights=w,
        tract_lengths=tracts,
        speed=np.array([1.0]),
        centres=np.zeros((2, 3), dtype=np.float64),
        region_labels=np.array(["r0", "r1"]),
    )
    conn.configure()
    conn.set_idelays(0.05)
    h = int(conn.horizon)
    ic = np.full((h, 1, 2, 1), 0.25, dtype=np.float64)
    sim = Simulator(
        connectivity=conn,
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=0.05),
        monitors=[monitors.Raw()],
        initial_conditions=ic,
        simulation_length=0.5,
        backend="auto",
    ).configure()
    (_t_auto, y_auto), = sim.run(n_steps=10)
    assert np.all(np.isfinite(y_auto))
    assert sim.last_run_diagnostics["executor"] == "python", sim.last_run_diagnostics

    feat_res = dict(features.compute_features(y_auto, ["mean", "std"]))
    assert set(feat_res) == {"mean", "std"}, feat_res
    for name, arr in feat_res.items():
        assert np.all(np.isfinite(arr)), (name, arr)

    print("Python 3.10 pure-Python import & Simulator(backend='auto') smoke OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
