#!/usr/bin/env python3
"""Wheel smoke tests shared by cpp-backend.yml and wheels.yml."""

from __future__ import annotations

import argparse
import sys
import numpy as np


def run_cibw_smoke() -> None:
    import tvb.simulator.backend.cpp._cpp as m
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors
    from tvb.simulator.simulator import Simulator

    isa = m.active_isa()
    print(m.__file__, isa)
    assert m.__file__.endswith((".so", ".pyd")), m.__file__
    assert isa in ("avx2", "sse42", "neon"), isa
    assert m.cpp_executor_supported() is True
    assert len(m.generic_model_table()) == 27

    reg_names = {mi.name for mi in m.ir.list_models()}
    assert len(reg_names) == 30, len(reg_names)
    assert {
        "MontbrioPazoRoxin",
        "ZerlautAdaptationFirstOrder",
        "ZerlautAdaptationSecondOrder",
        "CerebellarMF",
    }.issubset(reg_names)
    info = m.ir.find_model_by_name("MontbrioPazoRoxin")
    assert info is not None and int(info.id) >= 100, info

    sn = m.ir.SubnetSpec()
    sn.name = "mpr"
    sn.model_name = "MontbrioPazoRoxin"
    sn.n_nodes = 2
    sn.n_modes = 1
    sn.dt = 0.01
    sn.integrator = m.ir.IntegratorKind.Heun
    sn.params = np.tile(np.array([1.0, 1.0, -5.0, 15.0, 0.0, 0.5, 0.5], dtype=np.float32), 2)

    net = m.ir.NetworkSpec()
    net.subnets = [sn]
    net.projections = []
    net.coupling_schedule = m.ir.CouplingStageMode.OncePerStep
    net.profile = m.ir.ScientificProfile.ClassicCompat
    compiled = m.ir.compile_network(net)

    ms = m.ir.MonitorSpec()
    ms.kind = m.ir.MonitorKind.Raw
    ms.scope = m.ir.MonitorScope.Local
    ms.subnet_idx = 0
    ms.sample_mode = m.ir.SampleMode.Point
    ms.mode_reduction = m.ir.ModeReduction.Preserve
    plan = m.ir.plan_monitors(compiled, [ms])

    x0 = np.array([[[0.25], [0.4]], [[-0.8], [-0.4]]], dtype=np.float32)
    runner = m.ir.IrRunner(compiled, plan)
    runner.set_initial_state(0, x0)
    (t_arr, y_arr), = runner.run(20)
    assert y_arr.shape == (20, 2, 2, 1) and np.all(np.isfinite(y_arr)) and np.any(y_arr != 0.0)

    ov = m.ir.SweepOverrideSpec()
    ov.target = m.ir.OverrideTarget.SubnetParam
    ov.index = 0
    ov.param_idx = 2
    ov.values = np.linspace(-5.0, -3.25, 8, dtype=np.float32)
    cfg = m.ir.SweepConfig()
    cfg.n_sweep = 8
    cfg.width = 4
    cfg.n_threads = 2
    cfg.n_steps = 20
    cfg.retain_traces = True
    cfg.overrides = [ov]
    cfg.initial_states = [x0.ravel()]
    sres = m.ir.SweepRunner(compiled, plan, cfg).run()
    _, y_sw = sres.monitor_outputs[0]
    assert y_sw.shape == (8, 20, 2, 2, 1) and np.all(np.isfinite(y_sw))
    np.testing.assert_allclose(y_sw[0], y_arr, rtol=1e-5, atol=1e-5)
    assert not np.allclose(y_sw[0], y_sw[-1])

    w = np.array([[0.0, 0.4, 0.2], [0.5, 0.0, 0.3], [0.2, 0.45, 0.0]], dtype=np.float64)
    tr = np.array([[0.0, 0.02, 0.04], [0.03, 0.0, 0.01], [0.02, 0.03, 0.0]], dtype=np.float64)
    conn = Connectivity(
        weights=w,
        tract_lengths=tr,
        speed=np.array([1.0]),
        centres=np.zeros((3, 3), dtype=np.float64),
        region_labels=np.array(["r0", "r1", "r2"]),
    )
    conn.configure()
    conn.set_idelays(0.01)
    h = int(conn.horizon)
    ic = np.zeros((h, 2, 3, 1), dtype=np.float64)
    ic[:, 0, :, 0] = np.array([0.2, 0.35, 0.45])
    ic[:, 1, :, 0] = np.array([-0.8, -0.5, -0.3])

    def run_sim(backend: str):
        sim = Simulator(
            connectivity=conn,
            model=models.MontbrioPazoRoxin(variables_of_interest=("r", "V")),
            coupling=coupling.Linear(a=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=0.01),
            monitors=[monitors.Raw()],
            initial_conditions=ic.copy(),
            simulation_length=0.2,
            backend=backend,
        ).configure()
        (t_out, y_out), = sim.run(n_steps=20)
        return t_out, y_out, sim.last_run_diagnostics

    ta, ya, diag_a = run_sim("auto")
    assert diag_a["executor"] == "cpp", diag_a
    tp, yp, _ = run_sim("python")
    np.testing.assert_allclose(ta, tp, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ya, yp, rtol=1e-4, atol=1e-4)
    print("wheel smoke OK (30 models, IrRunner, SweepRunner W=4 x 2 threads, Simulator auto parity):", isa, y_sw.shape)


def run_generic_kernels_smoke(expected_venv_substr: str = "wheel-venv") -> None:
    import tvb
    from tvb.simulator.backend.cpp import _cpp, dfungen
    from tvb.simulator.backend.cpp.backend import CppBackend
    from tvb.simulator.integrators import HeunDeterministic
    from tvb.simulator.models.infinite_theta import CoombesByrne
    from tvb.simulator.mosaic.network import NetworkSet
    from tvb.simulator.mosaic.subnetwork import Subnetwork

    print("tvb package:", tvb.__file__)
    print("extension:", _cpp.__file__)
    assert expected_venv_substr in tvb.__file__, tvb.__file__
    assert _cpp.__file__.endswith((".so", ".pyd")), _cpp.__file__

    table = _cpp.generic_model_table()
    assert table, "wheel extension carries no built-in generic model table"
    ids = sorted(int(m["mid"]) for m in table.values())
    print(f"built-in generic models: {len(table)}, ids {ids[0]}..{ids[-1]}")
    assert ids == list(range(100, 100 + len(ids))), ids
    assert len(table) == 27, f"expected 27 built-in models, got {len(table)}"

    discovered = dfungen.collect_models(only_supported=True)
    missing = sorted(set(discovered) - set(table))
    assert not missing, f"models with no built-in kernel: {missing}"

    def no_runtime_generation(*args, **kwargs):
        raise AssertionError(
            "wheel backend fell back to runtime dfun generation "
            "(needs a compiler); the built-in kernels are missing"
        )

    dfungen.generate_lib = no_runtime_generation

    model = CoombesByrne()
    model.configure()
    subnet = Subnetwork(name="S", model=model, scheme=HeunDeterministic(dt=0.01), nnodes=3)
    subnet.configure()
    net = NetworkSet(subnets=[subnet], projections=[])
    net.configure()
    data = np.asarray(CppBackend().run_network(net, 20)[0][1])
    assert data.shape == (20, 2, 3, 1), data.shape
    assert np.all(np.isfinite(data)) and np.any(data != 0.0)
    print("wheel generic model run OK:", data.shape)


def run_py313_smoke() -> None:
    import tvb.simulator.backend.cpp._cpp as m
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors
    from tvb.simulator.simulator import Simulator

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
    (t_a, y_a), = sim.run(n_steps=10)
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
    np.testing.assert_allclose(res_vk.monitor_outputs[0][1], res_cpu.monitor_outputs[0][1], rtol=1e-4, atol=1e-4)
    print("cp312-abi3 wheel smoke on Python 3.13 OK:", m.active_isa(), res_vk.device_used)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("cibw", "generic-kernels", "py313"),
        default="cibw",
    )
    args = parser.parse_args()
    if args.mode == "cibw":
        run_cibw_smoke()
    elif args.mode == "generic-kernels":
        run_generic_kernels_smoke()
    elif args.mode == "py313":
        run_py313_smoke()


if __name__ == "__main__":
    main()
