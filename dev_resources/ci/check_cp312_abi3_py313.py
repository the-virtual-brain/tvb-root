#!/usr/bin/env python3
"""Verify cp312-abi3 wheel loads and runs on Python 3.13 (CPU + Vulkan sweep)."""

from __future__ import annotations

import sys
import numpy as np
import tvb.simulator.backend.cpp._cpp as m
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.simulator import Simulator


def main() -> int:
    assert sys.version_info[:2] == (3, 13), sys.version_info
    assert m.cpp_executor_supported() is True
    assert len(m.ir.list_models()) == 30

    w = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    tr = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
    conn = Connectivity(
        weights=w,
        tract_lengths=tr,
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
    (_t_a, y_a), = sim.run(n_steps=10)
    assert sim.last_run_diagnostics["executor"] == "cpp", sim.last_run_diagnostics
    assert np.all(np.isfinite(y_a))
    assert m.ir.has_vulkan_device(), m.ir.available_sweep_devices()

    sn = m.ir.SubnetSpec()
    sn.name = "lin"
    sn.model_name = "Linear"
    sn.n_nodes = 2
    sn.n_modes = 1
    sn.dt = 0.05
    sn.integrator = m.ir.IntegratorKind.Heun
    sn.params = np.tile(np.array([-0.5], dtype=np.float32), 2)
    net_vk = m.ir.NetworkSpec()
    net_vk.subnets = [sn]
    net_vk.projections = []
    c_vk = m.ir.compile_network(net_vk)

    ms_vk = m.ir.MonitorSpec()
    ms_vk.kind = m.ir.MonitorKind.Raw
    ms_vk.scope = m.ir.MonitorScope.Local
    ms_vk.subnet_idx = 0
    ms_vk.sample_mode = m.ir.SampleMode.Point
    ms_vk.mode_reduction = m.ir.ModeReduction.Preserve
    p_vk = m.ir.plan_monitors(c_vk, [ms_vk])

    ov_vk = m.ir.SweepOverrideSpec()
    ov_vk.target = m.ir.OverrideTarget.SubnetParam
    ov_vk.index = 0
    ov_vk.param_idx = 0
    ov_vk.values = np.linspace(-0.8, -0.2, 4, dtype=np.float32)
    x0_vk = np.array([0.25, -0.25], dtype=np.float32)
    cfg_vk = m.ir.SweepConfig()
    cfg_vk.n_sweep = 4
    cfg_vk.width = 4
    cfg_vk.n_steps = 10
    cfg_vk.retain_traces = True
    cfg_vk.overrides = [ov_vk]
    cfg_vk.initial_states = [x0_vk]

    cfg_vk.device = "vulkan"
    res_vk = m.ir.SweepRunner(c_vk, p_vk, cfg_vk).run()
    assert res_vk.device_used.startswith("vulkan:"), res_vk.device_used
    assert np.all(np.isfinite(res_vk.monitor_outputs[0][1]))

    cfg_vk.device = "cpu"
    res_cpu = m.ir.SweepRunner(c_vk, p_vk, cfg_vk).run()
    np.testing.assert_allclose(
        res_vk.monitor_outputs[0][1],
        res_cpu.monitor_outputs[0][1],
        rtol=1e-4,
        atol=1e-4,
    )
    print("cp312-abi3 wheel smoke on Python 3.13 OK:", m.active_isa(), res_vk.device_used)
    return 0


if __name__ == "__main__":
    sys.exit(main())
