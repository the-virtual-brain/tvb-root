#!/usr/bin/env python3
"""Verify pure-Python MosaicSimulator / NetworkSet executes with zero backend.cpp imports."""

from __future__ import annotations

import sys
import numpy as np
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models import Linear
from tvb.simulator.monitors import Raw
from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork


def main() -> int:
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
