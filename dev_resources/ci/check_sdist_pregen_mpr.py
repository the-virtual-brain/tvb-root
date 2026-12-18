#!/usr/bin/env python3
"""Verify pre-generated _cpp extension in wheel loads and runs MontbrioPazoRoxin."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import sys
import zipfile
import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", default="pregen-wheels")
    parser.add_argument("--unpack-dir", default="unpacked")
    args = parser.parse_args(argv)

    wheels = glob.glob(os.path.join(args.wheel_dir, "tvb_library-*.whl"))
    assert wheels, f"No wheel found under {args.wheel_dir}"
    whl = wheels[0]
    os.makedirs(args.unpack_dir, exist_ok=True)
    with zipfile.ZipFile(whl) as zf:
        so_members = [n for n in zf.namelist() if n.endswith((".so", ".pyd"))]
        assert so_members, "No compiled extension found in pregen wheel"
        so_path = zf.extract(so_members[0], args.unpack_dir)

    spec = importlib.util.spec_from_file_location("_cpp", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    table = mod.generic_model_table()
    assert len(table) == 27, f"Expected 27 built-in generated models, got {len(table)}"
    info = mod.ir.find_model_by_name("MontbrioPazoRoxin")
    assert info is not None and int(info.id) >= 100, info

    sn = mod.ir.SubnetSpec()
    sn.name = "mpr"
    sn.model_name = "MontbrioPazoRoxin"
    sn.n_nodes = 2
    sn.n_modes = 1
    sn.dt = 0.01
    sn.integrator = mod.ir.IntegratorKind.Heun
    sn.params = np.tile(np.array([1.0, 1.0, -5.0, 15.0, 0.0, 0.5, 0.5], dtype=np.float32), 2)

    net = mod.ir.NetworkSpec()
    net.subnets = [sn]
    net.projections = []
    net.coupling_schedule = mod.ir.CouplingStageMode.OncePerStep
    net.profile = mod.ir.ScientificProfile.ClassicCompat
    compiled = mod.ir.compile_network(net)

    ms = mod.ir.MonitorSpec()
    ms.kind = mod.ir.MonitorKind.Raw
    ms.scope = mod.ir.MonitorScope.Local
    ms.subnet_idx = 0
    ms.sample_mode = mod.ir.SampleMode.Point
    ms.mode_reduction = mod.ir.ModeReduction.Preserve
    plan = mod.ir.plan_monitors(compiled, [ms])

    runner = mod.ir.IrRunner(compiled, plan)
    x0 = np.array([[[0.25], [0.4]], [[-0.8], [-0.4]]], dtype=np.float32)
    runner.set_initial_state(0, x0)
    (_t_arr, y_arr), = runner.run(20)
    assert y_arr.shape == (20, 2, 2, 1), y_arr.shape
    assert np.all(np.isfinite(y_arr)) and np.any(y_arr != 0.0)
    print("Standalone sdist pregen _cpp IrRunner OK (no numba/scipy/six):", y_arr.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
