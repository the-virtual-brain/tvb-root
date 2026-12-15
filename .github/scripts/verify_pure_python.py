#!/usr/bin/env python3
"""Pure-Python (no _cpp extension and Python 3.10 auto-skip) CI checks."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import numpy as np


def _build_linear_sim(backend: str):
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors
    from tvb.simulator.simulator import Simulator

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


def verify_mosaic_no_cpp() -> None:
    from tvb.simulator.integrators import HeunDeterministic
    from tvb.simulator.models import Linear
    from tvb.simulator.monitors import Raw
    from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork

    model = Linear(gamma=np.array([-0.5]))
    model.configure()
    sn = Subnetwork(name="S", model=model, scheme=HeunDeterministic(dt=0.05), nnodes=2)
    sn.configure()
    nets = NetworkSet(subnets=[sn], projections=[])
    nets.configure()
    hsim = MosaicSimulator(nets=nets, simulation_length=0.5, monitors=[Raw()], backend="python")
    hsim.configure()
    (ht, hy), = hsim.run()
    assert hy.shape[1:] == (1, 2, 1) and hy.shape[0] > 0, hy.shape
    assert np.all(np.isfinite(ht)) and np.all(np.isfinite(hy))

    bad_imports = sorted(
        name for name in sys.modules
        if "backend.cpp" in name or "._cpp" in name or name == "_cpp"
    )
    assert not bad_imports, f"Unexpected compiled-backend imports in sys.modules: {bad_imports}"
    print("Pure-Python MosaicSimulator / NetworkSet OK with zero backend.cpp imports:", hy.shape)


def verify_no_ext() -> None:
    import tvb
    import tvb.simulator.mosaic  # noqa: F401
    from tvb.simulator.backend.cpp import features

    assert "noext-venv" in tvb.__file__, tvb.__file__
    ext_dir = Path(tvb.__file__).resolve().parent / "simulator" / "backend" / "cpp"
    binaries = list(ext_dir.glob("*.so")) + list(ext_dir.glob("*.pyd"))
    assert not binaries, f"Unexpected compiled extension(s) present: {binaries}"

    try:
        importlib.import_module("tvb.simulator.backend.cpp._cpp")
    except ImportError:
        pass
    else:
        raise AssertionError("_cpp should not be importable when TVB_CPP_BUILD_EXTENSION=OFF")

    sim_py = _build_linear_sim("python")
    (t_py, y_py), = sim_py.run(n_steps=10)
    assert np.all(np.isfinite(y_py))
    assert sim_py.last_run_diagnostics["executor"] == "python", sim_py.last_run_diagnostics

    feat_res = dict(features.compute_features(y_py, ["mean", "std", "rms"]))
    assert set(feat_res) == {"mean", "std", "rms"}, feat_res
    for name, arr in feat_res.items():
        assert arr.shape == (1, 2, 1), (name, arr.shape)
        assert np.all(np.isfinite(arr)), (name, arr)

    sim_auto = _build_linear_sim("auto")
    (t_auto, y_auto), = sim_auto.run(n_steps=10)
    np.testing.assert_allclose(t_auto, t_py)
    np.testing.assert_allclose(y_auto, y_py)
    diag_auto = sim_auto.last_run_diagnostics
    assert diag_auto["executor"] == "python", diag_auto
    assert diag_auto["state_precision"] == "float64", diag_auto
    assert diag_auto["fallback_reason"], diag_auto
    assert diag_auto["unsupported_reasons"], diag_auto

    sim_cpp = _build_linear_sim("cpp")
    try:
        sim_cpp.run(n_steps=10)
    except NotImplementedError as exc:
        print("Simulator(backend='cpp') cleanly raised NotImplementedError:", exc)
    else:
        raise AssertionError("Simulator(backend='cpp') must raise NotImplementedError without extension")

    print("Pure-Python no-extension verification OK (incl. features fallback)")


def verify_py310() -> None:
    import tvb
    import tvb.simulator.mosaic  # noqa: F401
    import tvb.simulator.simulator  # noqa: F401
    from tvb.simulator.backend.cpp import features

    assert sys.version_info[:2] == (3, 10), sys.version_info
    ext_dir = Path(tvb.__file__).resolve().parent / "simulator" / "backend" / "cpp"
    binaries = list(ext_dir.glob("*.so")) + list(ext_dir.glob("*.pyd"))
    assert not binaries, f"Unexpected compiled extension(s) on Python 3.10: {binaries}"

    sim = _build_linear_sim("auto")
    (_, y_auto), = sim.run(n_steps=10)
    assert np.all(np.isfinite(y_auto))
    assert sim.last_run_diagnostics["executor"] == "python", sim.last_run_diagnostics

    feat_res = dict(features.compute_features(y_auto, ["mean", "std"]))
    assert set(feat_res) == {"mean", "std"}, feat_res
    for name, arr in feat_res.items():
        assert np.all(np.isfinite(arr)), (name, arr)

    print("Python 3.10 pure-Python import & Simulator(backend='auto') smoke OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("mosaic-no-cpp", "no-ext", "py310"),
        required=True,
    )
    args = parser.parse_args()
    if args.mode == "mosaic-no-cpp":
        verify_mosaic_no_cpp()
    elif args.mode == "no-ext":
        verify_no_ext()
    elif args.mode == "py310":
        verify_py310()


if __name__ == "__main__":
    main()
