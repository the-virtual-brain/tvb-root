#!/usr/bin/env python3
"""Multi-ISA symbol hygiene and portable wheel runtime dispatch verification."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import subprocess
import sys


def check_isa_symbols(build_dir: str) -> None:
    for isa in ("sse42", "avx2"):
        objs = glob.glob(f"{build_dir}/**/tvb_isa_{isa}.cpp.o", recursive=True)
        assert objs, f"Missing object file for tvb_isa_{isa}.cpp"
        out = subprocess.check_output(
            ["nm", "--defined-only", "--extern-only", objs[0]],
            text=True,
        )
        syms = [line.split()[-1] for line in out.splitlines() if line.strip()]
        bad = [s for s in syms if not s.endswith(f"_{isa}")]
        assert not bad, f"Unexpected external/weak symbols in tvb_isa_{isa}.cpp.o: {bad}"
        print(f"Symbol hygiene OK for tvb_isa_{isa}.cpp.o ({len(syms)} symbols)")


def probe_isa() -> None:
    import numpy as np
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors
    from tvb.simulator.backend.cpp import _cpp as m
    from tvb.simulator.simulator import Simulator

    assert m.cpp_executor_supported() is True
    reg_models = m.ir.list_models()
    assert len(reg_models) == 30, len(reg_models)

    a = np.linspace(-1.0, 1.0, 257, dtype=np.float32)
    b = np.linspace(0.5, -0.75, 257, dtype=np.float32)
    dot_val = float(m.isa_dot_probe(a, b))

    info_mpr = m.ir.find_model_by_name("MontbrioPazoRoxin")
    assert info_mpr is not None and int(info_mpr.id) >= 100, info_mpr
    info_zer = m.ir.find_model_by_name("ZerlautAdaptationFirstOrder")
    assert info_zer is not None and int(info_zer.id) == 10, info_zer

    # 1) W=1 classic Simulator(backend="cpp") on generated MontbrioPazoRoxin
    w = np.array([[0.0, 0.4, 0.2], [0.5, 0.0, 0.3], [0.2, 0.45, 0.0]], dtype=np.float64)
    tracts = np.array([[0.0, 0.02, 0.04], [0.03, 0.0, 0.01], [0.02, 0.03, 0.0]], dtype=np.float64)
    conn = Connectivity(
        weights=w,
        tract_lengths=tracts,
        speed=np.array([1.0]),
        centres=np.zeros((3, 3), dtype=np.float64),
        region_labels=np.array(["r0", "r1", "r2"]),
    )
    conn.configure()
    conn.set_idelays(0.01)
    h = int(conn.horizon)
    ic = np.zeros((h, 2, 3, 1), dtype=np.float64)
    for t in range(h):
        ic[t, 0, :, 0] = np.array([0.2, 0.35, 0.45]) + 0.01 * t
        ic[t, 1, :, 0] = np.array([-0.8, -0.5, -0.3]) + 0.02 * t

    sim = Simulator(
        connectivity=conn,
        model=models.MontbrioPazoRoxin(variables_of_interest=("r", "V")),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=0.01),
        monitors=[monitors.Raw()],
        initial_conditions=ic,
        simulation_length=0.2,
        backend="cpp",
    ).configure()
    (_, y_arr), = sim.run(n_steps=20)
    diag = sim.last_run_diagnostics
    assert diag["executor"] == "cpp", diag
    assert diag["isa"] == m.active_isa(), (diag, m.active_isa())
    assert np.all(np.isfinite(y_arr)) and np.any(y_arr != 0.0)

    # 2) W=8 SweepRunner (n_sweep=16, width=8, n_threads=2) on generated MontbrioPazoRoxin
    sn_mpr = m.ir.SubnetSpec()
    sn_mpr.name = "mpr"
    sn_mpr.model_name = "MontbrioPazoRoxin"
    sn_mpr.n_nodes = 3
    sn_mpr.n_modes = 1
    sn_mpr.dt = 0.01
    sn_mpr.integrator = m.ir.IntegratorKind.Heun
    sn_mpr.params = np.tile(np.array([1.0, 1.0, -5.0, 15.0, 0.0, 0.5, 0.5], dtype=np.float32), 3)
    net_mpr = m.ir.NetworkSpec()
    net_mpr.subnets = [sn_mpr]
    net_mpr.projections = []
    net_mpr.coupling_schedule = m.ir.CouplingStageMode.OncePerStep
    net_mpr.profile = m.ir.ScientificProfile.ClassicCompat
    comp_mpr = m.ir.compile_network(net_mpr)
    ms_mpr = m.ir.MonitorSpec()
    ms_mpr.kind = m.ir.MonitorKind.Raw
    ms_mpr.scope = m.ir.MonitorScope.Local
    ms_mpr.subnet_idx = 0
    ms_mpr.sample_mode = m.ir.SampleMode.Point
    ms_mpr.mode_reduction = m.ir.ModeReduction.Preserve
    plan_mpr = m.ir.plan_monitors(comp_mpr, [ms_mpr])
    x0_mpr = np.array([[[0.2], [0.35], [0.45]], [[-0.8], [-0.5], [-0.3]]], dtype=np.float32)
    ov_mpr = m.ir.SweepOverrideSpec()
    ov_mpr.target = m.ir.OverrideTarget.SubnetParam
    ov_mpr.index = 0
    ov_mpr.param_idx = 2
    ov_mpr.values = np.linspace(-5.5, -3.5, 16, dtype=np.float32)
    cfg_mpr = m.ir.SweepConfig()
    cfg_mpr.n_sweep = 16
    cfg_mpr.width = 8
    cfg_mpr.n_threads = 2
    cfg_mpr.n_steps = 20
    cfg_mpr.retain_traces = True
    cfg_mpr.overrides = [ov_mpr]
    cfg_mpr.initial_states = [x0_mpr.ravel()]
    sres_mpr = m.ir.SweepRunner(comp_mpr, plan_mpr, cfg_mpr).run()
    _, y_sw_mpr = sres_mpr.monitor_outputs[0]
    assert y_sw_mpr.shape == (16, 20, 2, 3, 1), y_sw_mpr.shape
    assert np.all(np.isfinite(y_sw_mpr)) and np.any(y_sw_mpr != 0.0)

    # 3) W=8 SweepRunner (n_sweep=16, width=8, n_threads=2) on custom ZerlautAdaptationFirstOrder
    zm = models.ZerlautAdaptationFirstOrder()
    zm.configure()
    z_vals = []
    for pname in info_zer.parm_names:
        if ":" in pname:
            base, idx = pname.split(":", 1)
            z_vals.append(float(np.asarray(getattr(zm, base)).ravel()[int(idx)]))
        else:
            z_vals.append(float(np.asarray(getattr(zm, pname)).ravel()[0]))
    z_params = np.tile(np.asarray(z_vals, dtype=np.float32), 2)
    sn_zer = m.ir.SubnetSpec()
    sn_zer.name = "zer1"
    sn_zer.model_name = "ZerlautAdaptationFirstOrder"
    sn_zer.n_nodes = 2
    sn_zer.n_modes = 1
    sn_zer.dt = 0.05
    sn_zer.integrator = m.ir.IntegratorKind.Heun
    sn_zer.params = z_params
    net_zer = m.ir.NetworkSpec()
    net_zer.subnets = [sn_zer]
    net_zer.projections = []
    net_zer.coupling_schedule = m.ir.CouplingStageMode.OncePerStep
    net_zer.profile = m.ir.ScientificProfile.ClassicCompat
    comp_zer = m.ir.compile_network(net_zer)
    ms_zer = m.ir.MonitorSpec()
    ms_zer.kind = m.ir.MonitorKind.Raw
    ms_zer.scope = m.ir.MonitorScope.Local
    ms_zer.subnet_idx = 0
    ms_zer.sample_mode = m.ir.SampleMode.Point
    ms_zer.mode_reduction = m.ir.ModeReduction.Preserve
    plan_zer = m.ir.plan_monitors(comp_zer, [ms_zer])
    x0_zer = np.array(
        [[[0.025], [0.03]], [[0.035], [0.04]], [[25.0], [20.0]], [[5.0], [4.0]], [[0.02], [0.01]]],
        dtype=np.float32,
    )
    ov_zer = m.ir.SweepOverrideSpec()
    ov_zer.target = m.ir.OverrideTarget.SubnetParam
    ov_zer.index = 0
    ov_zer.param_idx = info_zer.parm_names.index("external_input_ex_ex")
    ov_zer.values = np.linspace(0.0, 0.05, 16, dtype=np.float32)
    cfg_zer = m.ir.SweepConfig()
    cfg_zer.n_sweep = 16
    cfg_zer.width = 8
    cfg_zer.n_threads = 2
    cfg_zer.n_steps = 20
    cfg_zer.retain_traces = True
    cfg_zer.overrides = [ov_zer]
    cfg_zer.initial_states = [x0_zer.ravel()]
    sres_zer = m.ir.SweepRunner(comp_zer, plan_zer, cfg_zer).run()
    _, y_sw_zer = sres_zer.monitor_outputs[0]
    assert y_sw_zer.shape == (16, 20, 5, 2, 1), y_sw_zer.shape
    assert np.all(np.isfinite(y_sw_zer)) and np.any(y_sw_zer != 0.0)

    print(json.dumps({
        "isa": m.active_isa(),
        "dot": dot_val,
        "traj": y_arr.ravel().astype(float).tolist(),
        "sw_mpr": y_sw_mpr[:, -1].ravel().astype(float).tolist(),
        "sw_zer": y_sw_zer[:, -1].ravel().astype(float).tolist(),
    }))


def probe_sse2_fallback() -> None:
    import numpy as np
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors
    from tvb.simulator.backend.cpp import _cpp as m
    from tvb.simulator.simulator import Simulator

    assert m.cpp_executor_supported() is False, "sse2 override must report unsupported"

    w = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    tracts = np.array([[0.0, 0.02], [0.02, 0.0]], dtype=np.float64)
    conn = Connectivity(
        weights=w,
        tract_lengths=tracts,
        speed=np.array([1.0]),
        centres=np.zeros((2, 3), dtype=np.float64),
        region_labels=np.array(["r0", "r1"]),
    )
    conn.configure()
    conn.set_idelays(0.01)
    h = int(conn.horizon)
    ic = np.full((h, 2, 2, 1), 0.25, dtype=np.float64)
    ic[:, 1, :, :] = -0.5

    def run_sim(backend: str):
        sim = Simulator(
            connectivity=conn,
            model=models.MontbrioPazoRoxin(variables_of_interest=("r", "V")),
            coupling=coupling.Linear(a=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=0.01),
            monitors=[monitors.Raw()],
            initial_conditions=ic.copy(),
            simulation_length=0.1,
            backend=backend,
        ).configure()
        (t_a, y_a), = sim.run(n_steps=10)
        return t_a, y_a, sim.last_run_diagnostics

    t_auto, y_auto, diag_auto = run_sim("auto")
    t_py, y_py, _ = run_sim("python")
    assert diag_auto["executor"] == "python", diag_auto
    assert diag_auto["fallback_reason"], diag_auto
    np.testing.assert_allclose(t_auto, t_py)
    np.testing.assert_allclose(y_auto, y_py)
    print("TVB_CPP_FORCE_ISA=sse2 clean Python fallback OK:", diag_auto["fallback_reason"])


def verify_dispatch() -> None:
    import numpy as np

    py = sys.executable
    script = os.path.abspath(__file__)
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    cpu_has_avx2 = any(
        line.startswith("flags") and " avx2 " in f" {line.split(':', 1)[1]} "
        for line in cpuinfo.splitlines()
    )
    print(f"/proc/cpuinfo advertises avx2: {cpu_has_avx2}")

    def run_isa(force: str | None = None):
        env = os.environ.copy()
        if force is None:
            env.pop("TVB_CPP_FORCE_ISA", None)
        else:
            env["TVB_CPP_FORCE_ISA"] = force
        out = subprocess.check_output([py, script, "--probe-isa"], env=env, text=True).strip()
        res = json.loads(out.splitlines()[-1])
        return (
            res["isa"],
            float(res["dot"]),
            np.asarray(res["traj"], dtype=np.float64),
            np.asarray(res["sw_mpr"], dtype=np.float64),
            np.asarray(res["sw_zer"], dtype=np.float64),
        )

    default_isa, default_val, default_traj, default_mpr, default_zer = run_isa(None)
    sse_isa, sse_val, sse_traj, sse_mpr, sse_zer = run_isa("sse42")
    print(f"default: {default_isa} -> dot={default_val!r}, traj_norm={np.linalg.norm(default_traj):.6f}")
    print(f"forced sse42: {sse_isa} -> dot={sse_val!r}, traj_norm={np.linalg.norm(sse_traj):.6f}")
    assert default_isa in ("avx2", "sse42"), default_isa
    assert sse_isa == "sse42", sse_isa
    if cpu_has_avx2:
        assert default_isa == "avx2", f"/proc/cpuinfo has avx2 but default_isa={default_isa!r}"
    assert default_val == sse_val, f"{default_val!r} != {sse_val!r}"
    np.testing.assert_allclose(default_traj, sse_traj, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(default_mpr, sse_mpr, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(default_zer, sse_zer, rtol=1e-5, atol=1e-5)

    if cpu_has_avx2 or default_isa == "avx2":
        avx_isa, avx_val, avx_traj, avx_mpr, avx_zer = run_isa("avx2")
        print(f"forced avx2: {avx_isa} -> dot={avx_val!r}, traj_norm={np.linalg.norm(avx_traj):.6f}")
        assert avx_isa == "avx2", avx_isa
        assert avx_val == sse_val, f"{avx_val!r} != {sse_val!r}"
        np.testing.assert_allclose(avx_traj, sse_traj, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(avx_mpr, sse_mpr, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(avx_zer, sse_zer, rtol=1e-5, atol=1e-5)

    env_sse2 = os.environ.copy()
    env_sse2["TVB_CPP_FORCE_ISA"] = "sse2"
    subprocess.check_call([py, script, "--probe-sse2"], env=env_sse2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-symbols", metavar="BUILD_DIR")
    group.add_argument("--dispatch", action="store_true")
    group.add_argument("--probe-isa", action="store_true")
    group.add_argument("--probe-sse2", action="store_true")
    args = parser.parse_args()

    if args.check_symbols:
        check_isa_symbols(args.check_symbols)
    elif args.dispatch:
        verify_dispatch()
    elif args.probe_isa:
        probe_isa()
    elif args.probe_sse2:
        probe_sse2_fallback()


if __name__ == "__main__":
    main()
