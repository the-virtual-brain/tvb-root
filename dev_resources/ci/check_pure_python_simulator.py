#!/usr/bin/env python3
"""Verify pure-Python Simulator(python/auto/cpp), mosaic, and features work without extension."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import numpy as np
import tvb
import tvb.simulator.mosaic  # noqa: F401
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.backend.cpp import features
from tvb.simulator.simulator import Simulator


def _build_sim(backend: str) -> Simulator:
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
    return Simulator(
        connectivity=conn,
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=0.05),
        monitors=[monitors.Raw()],
        initial_conditions=ic,
        simulation_length=0.5,
        backend=backend,
    ).configure()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-venv-substr", default="noext-venv")
    args = parser.parse_args(argv)

    if args.expected_venv_substr:
        assert args.expected_venv_substr in tvb.__file__, tvb.__file__
    ext_dir = Path(tvb.__file__).resolve().parent / "simulator" / "backend" / "cpp"
    binaries = list(ext_dir.glob("*.so")) + list(ext_dir.glob("*.pyd"))
    assert not binaries, f"Unexpected compiled extension(s) present: {binaries}"

    try:
        importlib.import_module("tvb.simulator.backend.cpp._cpp")
    except ImportError:
        pass
    else:
        raise AssertionError("_cpp should not be importable when TVB_CPP_BUILD_EXTENSION=OFF")

    sim_py = _build_sim("python")
    (t_py, y_py), = sim_py.run(n_steps=10)
    assert np.all(np.isfinite(y_py))
    assert sim_py.last_run_diagnostics["executor"] == "python", sim_py.last_run_diagnostics

    feat_res = dict(features.compute_features(y_py, ["mean", "std", "rms"]))
    assert set(feat_res) == {"mean", "std", "rms"}, feat_res
    for name, arr in feat_res.items():
        assert arr.shape == (1, 2, 1), (name, arr.shape)
        assert np.all(np.isfinite(arr)), (name, arr)

    sim_auto = _build_sim("auto")
    (t_auto, y_auto), = sim_auto.run(n_steps=10)
    np.testing.assert_allclose(t_auto, t_py)
    np.testing.assert_allclose(y_auto, y_py)
    diag_auto = sim_auto.last_run_diagnostics
    assert diag_auto["executor"] == "python", diag_auto
    assert diag_auto["state_precision"] == "float64", diag_auto
    assert diag_auto["fallback_reason"], diag_auto
    assert diag_auto["unsupported_reasons"], diag_auto

    sim_cpp = _build_sim("cpp")
    try:
        sim_cpp.run(n_steps=10)
    except NotImplementedError as exc:
        print("Simulator(backend='cpp') cleanly raised NotImplementedError:", exc)
    else:
        raise AssertionError("Simulator(backend='cpp') must raise NotImplementedError without extension")

    print("Pure-Python no-extension verification OK (incl. features fallback)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
