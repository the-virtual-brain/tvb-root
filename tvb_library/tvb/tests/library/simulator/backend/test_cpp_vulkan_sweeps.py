# -*- coding: utf-8 -*-
"""GPU parameter sweep parity, device discovery, warnings, and feature tests.

Covers:
- Device enumeration (`available_sweep_devices`, `has_vulkan_device`,
  `has_hardware_gpu_device`, `has_metal_device`, `has_webgpu_device`),
  `SweepDeviceKind.WebGPU`, `supports_fp64 == False` / `gpu_ds64 == True` on
  GPUs, and Apple Metal dispatch vs non-Metal unavailability.
- Default-to-CPU policy and ``TvbGpuAvailableWarning`` emission / silence rules
  (``device='cpu'``, ``TVB_SWEEP_DEVICE=cpu``, ``CompiledCppSim`` wide run,
  ``banded_rerun_groups`` second pass, and software rasterizers).
- Multi-backend GPU (``vulkan:0``, ``metal:0``, ``webgpu:0``, and forced
  ``vulkan:0:ds64``) parity vs CPU OpenMP across all 30 registered models +
  ``MOD_MPR`` (shader IDs ``0, 10, 11, 12, 100..126``), all 7 integrators +
  Philox/MT19937 + white/OU + Add/Mul noise + ``OncePerStep`` / ``PerStage``,
  all 12 ``CouplingKind``s + ``cv`` sweeps + fractional delay interpolation +
  multi-rate ``K > 1`` + surface ROI & local coupling + analytic/discrete
  stimuli, all 14 ``MonitorKind``s, all 25 GPU-resident features (with
  ``retain_traces=True/False``, windowed ranges, ``had_non_finite``), callable
  Python features, bidirectional ``SweepCheckpoint`` resume, and high-level
  ``CppBackend.sweep`` / ``CppBackend.run_sweep`` / ``notebook.sweep`` APIs.
- Stress & hardening: ``>4096`` dispatches multi-chunk ring wraparound,
  extreme/singular ``NaN``/``Inf`` lane isolation, sequential ``B=4 -> B=64
  -> B=8`` buffer growth/reuse isolation, and ``B=256`` ``retain_traces=False``
  all-25-features + hybrid readback parity.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tvb.datatypes.equations import Linear as LinearEq
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.models import ModelsEnum
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir") or not hasattr(_cpp.ir, "available_sweep_devices"):
    pytest.skip(
        "Vulkan sweep bindings are not available in this _cpp build",
        allow_module_level=True,
    )

ir = _cpp.ir

import tvb.simulator.backend.cpp as cpp_pkg
from tvb.simulator.backend.cpp import (
    CompiledCppSim,
    CppBackend,
    TvbGpuAvailableWarning,
    available_sweep_devices,
    has_hardware_gpu_device,
    has_metal_device,
    has_vulkan_device,
    ir_adapters,
    notebook,
)
from tvb.simulator.backend.cpp.ir_adapters import (
    _pack_model_params,
    lower_classic_simulator,
    run_ir_sweep,
    run_ir_sweep_result,
)

from ._cpp_helpers import (
    ASYM_WEIGHTS_3,
    DELAY_STEPS_3,
    make_connectivity,
    make_synthetic_cortex,
)

def _has_webgpu_device() -> bool:
    fn = (
        getattr(cpp_pkg, "has_webgpu_device", None)
        or getattr(ir, "has_webgpu_device", None)
        or getattr(ir, "has_webgpu", None)
    )
    return bool(fn()) if fn is not None else False


def _available_gpu_devices() -> list[str]:
    devs: list[str] = []
    if ir.has_vulkan():
        devs.append("vulkan:0")
    if ir.has_metal():
        devs.append("metal:0")
    if _has_webgpu_device():
        devs.append("webgpu:0")
    return devs


def _gpu_backend_label_prefix(gpu_dev: str) -> str:
    if gpu_dev.startswith("metal"):
        return "cpp-metal(device="
    if gpu_dev.startswith("webgpu"):
        return "cpp-webgpu(device="
    return "cpp-vulkan(device="


def _gpu_device_used_prefix(gpu_dev: str) -> str:
    return gpu_dev.split(":", 1)[0] + ":"


_SKIP_NO_VULKAN = pytest.mark.skipif(
    not ir.has_vulkan(),
    reason="No Vulkan 1.1 compute device available in this environment",
)

_GPU_FIXTURE_PARAMS = [
    pytest.param(
        "vulkan:0",
        marks=pytest.mark.skipif(
            not ir.has_vulkan(),
            reason="No Vulkan 1.1 compute device available in this environment",
        ),
    ),
    pytest.param(
        "metal:0",
        marks=pytest.mark.skipif(
            not ir.has_metal(),
            reason="No Apple Metal GPU device available in this environment",
        ),
    ),
]
if _has_webgpu_device():
    _GPU_FIXTURE_PARAMS.append(pytest.param("webgpu:0"))


@pytest.fixture(params=_GPU_FIXTURE_PARAMS)
def gpu_dev(request) -> str:
    """Parametrized available GPU device string (`vulkan:0`, `metal:0`, `webgpu:0`)."""
    return str(request.param)

_ALL_25_FEATURES = (
    "mean",
    "var",
    "std",
    "min",
    "max",
    "rms",
    "abs_energy",
    "average_power",
    "auc",
    "auc_trapz",
    "zero_crossing",
    "burstiness",
    "moments",
    "skewness",
    "kurtosis",
    "centroid",
    "median",
    "mad",
    "median_abs_dev",
    "iqr",
    "entropy",
    "psd_raw",
    "spectrum_stats",
    "spectrum_auc",
    "spectrum_moments",
)

_REPRESENTATIVE_DS64_MODELS = {
    "ZerlautAdaptationSecondOrder",
    "CerebellarMF",
    "Linear",
    "MontbrioPazoRoxin",
    "SupHopf",
    "Kuramoto",
    "ReducedSetFitzHughNagumo",
    "DumontGutkin",
    "KIonEx",
}


def _csr(arr):
    import scipy.sparse as sp

    return sp.csr_matrix(arr)


def _make_mpr_net(
    n_nodes: int = 3, dt: float = 0.05, stochastic: bool = False, J: float = 15.0
):
    model = models.MontbrioPazoRoxin(
        tau=np.array([1.0]),
        I=np.array([0.0]),
        Delta=np.array([1.0]),
        J=np.array([float(J)]),
        eta=np.array([-5.0]),
        Gamma=np.array([0.0]),
        cr=np.array([1.0]),
        cv=np.array([0.0]),
    )
    model.configure()
    if stochastic:
        scheme = integrators.HeunStochastic(
            dt=dt,
            noise=noise.Additive(nsig=np.array([0.005, 0.005]), noise_seed=19),
        )
    else:
        scheme = integrators.HeunDeterministic(dt=dt)
    sn = Subnetwork(name="mpr", model=model, scheme=scheme, nnodes=n_nodes)
    if n_nodes == 4:
        w = np.array(
            [
                [0.0, 0.3, 0.1, 0.0],
                [0.2, 0.0, 0.25, 0.1],
                [0.1, 0.2, 0.0, 0.3],
                [0.15, 0.0, 0.25, 0.0],
            ],
            dtype=np.float32,
        )
        lengths = np.array(
            [
                [0.0, 1.0, 2.0, 0.0],
                [1.5, 0.0, 1.0, 2.5],
                [2.0, 1.0, 0.0, 1.5],
                [1.0, 0.0, 2.0, 0.0],
            ],
            dtype=np.float32,
        )
    else:
        w = ASYM_WEIGHTS_3[:n_nodes, :n_nodes].astype(np.float32)
        lengths = (DELAY_STEPS_3[:n_nodes, :n_nodes] * float(dt)).astype(np.float32)
    sn.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=_csr(w),
            lengths=_csr(lengths),
            cfun=mosaic_coupling.Linear(a=np.array([0.15]), b=np.array([0.0])),
            scale=1.0,
            cv=1.0,
            dt=dt,
        )
    ]
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()
    return ns


def _assert_close(
    actual,
    expected,
    *,
    rtol: float = 2e-3,
    atol: float = 1e-4,
    label: str = "",
):
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape, f"{label}: shape {a.shape} != {e.shape}"
    nan_e = np.isnan(e)
    nan_a = np.isnan(a)
    assert np.array_equal(nan_a, nan_e), f"{label}: NaN mismatch"
    mask = ~nan_e
    if np.any(mask):
        np.testing.assert_allclose(
            a[mask], e[mask], rtol=rtol, atol=atol, err_msg=label
        )


def _interior_state_for_model(model, n_nodes: int = 2) -> np.ndarray:
    from tvb.tests.library.simulator.backend.test_cpp_models import _make_interior_state

    return _make_interior_state(model, n_nodes)


def test_vulkan_device_discovery_aliases_and_metal_stub():
    assert cpp_pkg.TvbGpuAvailableWarning is ir.TvbGpuAvailableWarning
    assert ir_adapters.TvbGpuAvailableWarning is ir.TvbGpuAvailableWarning
    assert TvbGpuAvailableWarning is ir.TvbGpuAvailableWarning
    assert issubclass(TvbGpuAvailableWarning, UserWarning)

    def _dev_sig(d):
        return (
            d.id,
            d.kind,
            d.device_index,
            d.name,
            d.is_hardware_gpu,
            d.is_software_rasterizer,
            d.supports_fp64,
        )

    assert [_dev_sig(d) for d in ir.available_devices()] == [
        _dev_sig(d) for d in available_sweep_devices()
    ]
    assert hasattr(ir.SweepDeviceKind, "CpuOpenMP")
    assert hasattr(ir.SweepDeviceKind, "Vulkan")
    assert hasattr(ir.SweepDeviceKind, "Metal")
    assert hasattr(ir.SweepDeviceKind, "WebGPU")

    assert ir.has_vulkan() == has_vulkan_device()
    assert ir.has_hardware_gpu() == has_hardware_gpu_device()
    assert ir.has_metal() == has_metal_device()
    assert hasattr(ir, "has_webgpu")
    assert hasattr(ir, "has_webgpu_device")
    assert ir.has_webgpu() == ir.has_webgpu_device()
    if hasattr(cpp_pkg, "has_webgpu_device"):
        assert cpp_pkg.has_webgpu_device() == ir.has_webgpu_device()

    devs = available_sweep_devices()
    assert devs, "Expected at least cpu-openmp in available_sweep_devices()"
    assert devs[0].id == "cpu-openmp"
    assert devs[0].kind == ir.SweepDeviceKind.CpuOpenMP
    assert devs[0].device_index == -1
    assert devs[0].supports_fp64 is True

    vk_devs = [d for d in devs if d.kind == ir.SweepDeviceKind.Vulkan]
    assert bool(vk_devs) == has_vulkan_device()
    for vd in vk_devs:
        assert vd.id.startswith("vulkan:")
        assert len(vd.name) > 0
        assert not (vd.is_hardware_gpu and vd.is_software_rasterizer)
        assert vd.supports_fp64 is False
        assert vd.max_storage_buffer_range >= 64 * 1024
        assert vd.max_shared_memory_bytes >= 16 * 1024
        assert len(vd.max_workgroup_count) == 3
        assert vd.max_workgroup_count[0] >= 1

    mtl_devs = [d for d in devs if d.kind == ir.SweepDeviceKind.Metal]
    assert bool(mtl_devs) == has_metal_device()
    for md in mtl_devs:
        assert md.id.startswith("metal:")
        assert len(md.name) > 0
        assert md.supports_fp64 is False
        assert md.max_storage_buffer_range >= 64 * 1024
        assert len(md.max_workgroup_count) == 3
        assert md.max_workgroup_count[0] >= 1

    wgpu_devs = [d for d in devs if d.kind == ir.SweepDeviceKind.WebGPU]
    assert bool(wgpu_devs) == _has_webgpu_device()
    for wd in wgpu_devs:
        assert wd.id.startswith("webgpu:")
        assert wd.supports_fp64 is False

    ns = _make_mpr_net()
    if not has_metal_device():
        for bad_metal in ("metal", "metal:0"):
            with pytest.raises(RuntimeError, match=r"(?i)metal"):
                run_ir_sweep(ns, 4, {"mpr.I": [0.0, 0.1]}, device=bad_metal)
            with pytest.raises(RuntimeError, match=r"(?i)metal"):
                CppBackend().sweep(ns, {"mpr.I": [0.0, 0.1]}, nstep=4, device=bad_metal)
    else:
        r_cpu = run_ir_sweep(ns, 4, {"mpr.I": [0.0, 0.1]}, device="cpu")
        for mtl_dev in ("metal", "metal:0"):
            r_mtl = run_ir_sweep(ns, 4, {"mpr.I": [0.0, 0.1]}, device=mtl_dev)
            assert r_mtl.device_used.startswith("metal:")
            assert r_mtl.gpu_ds64 is True
            _assert_close(
                r_mtl.monitor_outputs[0][1],
                r_cpu.monitor_outputs[0][1],
                label=f"discovery {mtl_dev}",
            )
            r_cb = CppBackend().sweep(ns, {"mpr.I": [0.0, 0.1]}, nstep=4, device=mtl_dev)
            assert r_cb.backend.startswith("cpp-metal(device=")
        with pytest.raises(RuntimeError, match=r"(?i)metal"):
            run_ir_sweep(ns, 4, {"mpr.I": [0.0, 0.1]}, device="metal:999")

    for gd in _available_gpu_devices():
        r_gpu = run_ir_sweep(ns, 4, {"mpr.I": [0.0, 0.1]}, device=gd)
        assert r_gpu.device_used == gd
        assert r_gpu.gpu_ds64 is True


def test_default_cpu_and_gpu_available_warning_policy(monkeypatch):
    monkeypatch.delenv("TVB_SWEEP_DEVICE", raising=False)
    ns = _make_mpr_net()
    grid = {"mpr.I": [0.0, 0.05, 0.1, 0.15]}

    # 1. Default device=None runs on cpu-openmp; warns iff a non-software GPU exists.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_ir_sweep(ns, 6, grid, width=4)
    gpu_warns = [w for w in caught if issubclass(w.category, TvbGpuAvailableWarning)]
    assert res.device_used == "cpu-openmp"
    if has_hardware_gpu_device():
        assert len(gpu_warns) == 1
        assert res.warn_gpu_available is True
        assert res.available_gpu_name in str(gpu_warns[0].message)
    else:
        assert len(gpu_warns) == 0
        assert res.warn_gpu_available is False

    # 2. Explicit device='cpu' and device='cpu-openmp' silence warnings.
    for silent_dev in ("cpu", "cpu-openmp"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r_cpu = run_ir_sweep(ns, 6, grid, width=4, device=silent_dev)
        assert not [w for w in caught if issubclass(w.category, TvbGpuAvailableWarning)]
        assert r_cpu.device_used == "cpu-openmp"

    # 3. TVB_SWEEP_DEVICE=cpu silences warnings.
    monkeypatch.setenv("TVB_SWEEP_DEVICE", "cpu")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_env = run_ir_sweep(ns, 6, grid, width=4)
    assert not [w for w in caught if issubclass(w.category, TvbGpuAvailableWarning)]
    assert r_env.device_used == "cpu-openmp"
    monkeypatch.delenv("TVB_SWEEP_DEVICE", raising=False)

    # 4. CompiledCppSim wide run sets device='cpu' (zero TvbGpuAvailableWarning).
    sim = CppBackend().compile(ns, width=4)
    assert isinstance(sim, CompiledCppSim)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = sim.run(
            4,
            initial_states=[np.zeros((2, 3, 1, 4), dtype=np.float32)],
            monitors=[monitors.Raw()],
        )
    assert not [w for w in caught if issubclass(w.category, TvbGpuAvailableWarning)]

    # 5. banded_rerun_groups second pass suppresses duplicate GPU warning.
    s_fast = Subnetwork(
        name="fast",
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )
    s_slow = Subnetwork(
        name="slow",
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=2,
    )
    ns_mdt = NetworkSet(subnets=[s_fast, s_slow], projections=[])
    ns_mdt.configure()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_mdt = run_ir_sweep_result(
            ns_mdt,
            8,
            {"fast.gamma": [-0.1, -0.2]},
            subnet_monitors={"fast": [monitors.Raw()], "slow": [monitors.Raw()]},
            features=["mean", "spectrum_auc"],
            feature_monitor_indices=[0, 1],
            retain_traces=True,
        )
    gpu_warns_mdt = [w for w in caught if issubclass(w.category, TvbGpuAvailableWarning)]
    assert len(gpu_warns_mdt) <= 1
    if has_hardware_gpu_device():
        assert len(gpu_warns_mdt) == 1
    assert "spectrum_auc" in r_mdt.online_features["fast"]
    assert "spectrum_auc" in r_mdt.online_features["slow"]


def test_device_auto_and_backend_labels(gpu_dev, monkeypatch):
    monkeypatch.delenv("TVB_SWEEP_DEVICE", raising=False)
    ns = _make_mpr_net()
    grid = {"mpr.I": [0.0, 0.05, 0.1, 0.15]}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_auto = run_ir_sweep_result(ns, 6, grid, device="auto")
    assert not [w for w in caught if issubclass(w.category, TvbGpuAvailableWarning)]
    if has_hardware_gpu_device():
        devs = available_sweep_devices()
        if has_metal_device() and any(
            d.kind == ir.SweepDeviceKind.Metal and d.is_hardware_gpu for d in devs
        ):
            assert r_auto.backend.startswith("cpp-metal(device=")
        elif any(
            d.kind == ir.SweepDeviceKind.Vulkan and d.is_hardware_gpu for d in devs
        ):
            assert r_auto.backend.startswith("cpp-vulkan(device=")
        else:
            assert r_auto.backend.startswith(
                ("cpp-metal(device=", "cpp-vulkan(device=", "cpp-webgpu(device=")
            )
    else:
        assert r_auto.backend.startswith("cpp-ir(")

    expected_pfx = _gpu_backend_label_prefix(gpu_dev)
    r_ir = run_ir_sweep_result(ns, 6, grid, device=gpu_dev)
    assert r_ir.backend.startswith(expected_pfx)

    r_cb = CppBackend().sweep(ns, grid, nstep=6, monitor="tavg", device=gpu_dev)
    assert r_cb.backend.startswith(expected_pfx)

    r_nb = notebook.sweep(
        ns, 6, monitor="tavg", device=gpu_dev, **{"mpr.I": [0.0, 0.05]}
    )
    assert r_nb.backend.startswith(expected_pfx)


def test_vulkan_parity_all_models(gpu_dev):
    """Verify GPU vs CPU parity across all 30 registered models + MOD_MPR (id 0)."""
    reg_models = {m.name: m for m in ir.list_models()}
    assert {10, 11, 12, *range(100, 127)}.issubset(
        {int(m.id) for m in reg_models.values()}
    )

    # Note: legacy MOD_MPR (id=0) shader parity is tested in C++ test_tvb_ir_unit.cpp;
    # ModelRegistry exposes {10, 11, 12, 100..126}.

    run_all_ds64 = has_hardware_gpu_device()
    tested_ids = set()
    for entry in ModelsEnum:
        if entry == ModelsEnum.BASE_MODEL:
            continue
        cls = entry.get_class()
        model = cls()
        model.configure()
        mname = cls.__name__
        mi = reg_models.get(mname)
        assert mi is not None, f"Missing ModelInfo in ir.list_models() for {mname}"
        tested_ids.add(int(mi.id))

        n_nodes = 2
        x0 = _interior_state_for_model(model, n_nodes=n_nodes).astype(np.float32)
        dt = (
            0.005
            if mname
            in (
                "KIonEx",
                "GastSollaKennedy",
                "ZerlautAdaptationSecondOrder",
                "CerebellarMF",
            )
            else 0.02
        )
        sn = Subnetwork(
            name="s",
            model=model,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=n_nodes,
        )
        sn.configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()

        first_parm = _pack_model_params(model, 1, mi)[0]
        p0_base = float(first_parm[0])
        pname = str(mi.parm_names[0]) if mi.parm_names else "param_0"
        if ":" in pname:
            param_grid = None
            n_sw = 4
        else:
            delta = max(abs(p0_base) * 0.02, 1e-3)
            param_grid = {
                f"s.{pname}": [
                    p0_base,
                    p0_base + delta,
                    p0_base + 2 * delta,
                    p0_base + 3 * delta,
                ]
            }
            n_sw = None

        r_cpu = run_ir_sweep(
            ns,
            5,
            param_grid,
            n_sweep=n_sw,
            monitors=[monitors.Raw()],
            initial_states=[x0],
            width=4,
            device="cpu",
        )
        devs_to_test = [gpu_dev]
        if gpu_dev == "vulkan:0" and (run_all_ds64 or mname in _REPRESENTATIVE_DS64_MODELS):
            devs_to_test.append("vulkan:0:ds64")

        for dev in devs_to_test:
            r_vk = run_ir_sweep(
                ns,
                5,
                param_grid,
                n_sweep=n_sw,
                monitors=[monitors.Raw()],
                initial_states=[x0],
                width=4,
                device=dev,
            )
            assert r_vk.device_used == gpu_dev
            assert not np.any(r_vk.had_non_finite), (
                f"{mname} ({dev}) had non-finite output"
            )
            _assert_close(
                r_vk.monitor_outputs[0][1],
                r_cpu.monitor_outputs[0][1],
                rtol=2e-3,
                atol=2e-4,
                label=f"{mname} id={mi.id} {dev}",
            )

    assert {10, 11, 12, *range(100, 127)}.issubset(tested_ids)


@pytest.mark.parametrize(
    "integ_cls",
    [
        integrators.EulerDeterministic,
        integrators.EulerStochastic,
        integrators.HeunDeterministic,
        integrators.HeunStochastic,
        integrators.RungeKutta4thOrderDeterministic,
        integrators.Identity,
        integrators.IdentityStochastic,
    ],
)
@pytest.mark.parametrize(
    "stage_mode", [ir.CouplingStageMode.OncePerStep, ir.CouplingStageMode.PerStage]
)
def test_vulkan_all_7_integrators_and_schedules(gpu_dev, integ_cls, stage_mode):
    if (
        integ_cls is integrators.RungeKutta4thOrderDeterministic
        and stage_mode == ir.CouplingStageMode.PerStage
    ):
        pytest.skip("RK4 is OncePerStep only")
    model = models.Linear(gamma=np.array([-0.1]))
    model.configure()
    is_stoch = issubclass(
        integ_cls,
        (
            integrators.EulerStochastic,
            integrators.HeunStochastic,
            integrators.IdentityStochastic,
        ),
    )
    if is_stoch:
        scheme = integ_cls(
            dt=0.05, noise=noise.Additive(nsig=np.array([0.02]), noise_seed=11)
        )
    else:
        scheme = integ_cls(dt=0.05)

    sn = Subnetwork(name="lin", model=model, scheme=scheme, nnodes=2)
    w = ASYM_WEIGHTS_3[:2, :2].astype(np.float32)
    lengths = (DELAY_STEPS_3[:2, :2] * 0.05).astype(np.float32)
    sn.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=_csr(w),
            lengths=_csr(lengths),
            cfun=mosaic_coupling.Linear(a=np.array([0.1])),
            scale=1.0,
            cv=1.0,
            dt=0.05,
        )
    ]
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()

    x0 = np.array([[[0.5], [-0.3]]], dtype=np.float32)
    r_cpu = run_ir_sweep(
        ns,
        8,
        {"lin.gamma": [-0.05, -0.1, -0.15, -0.2]},
        monitors=[monitors.Raw()],
        initial_states=[x0],
        width=4,
        seed=77,
        coupling_schedule=stage_mode,
        device="cpu",
    )
    r_vk = run_ir_sweep(
        ns,
        8,
        {"lin.gamma": [-0.05, -0.1, -0.15, -0.2]},
        monitors=[monitors.Raw()],
        initial_states=[x0],
        width=4,
        seed=77,
        coupling_schedule=stage_mode,
        device=gpu_dev,
    )
    _assert_close(
        r_vk.monitor_outputs[0][1],
        r_cpu.monitor_outputs[0][1],
        rtol=1e-3,
        atol=1e-4,
        label=f"{gpu_dev} {integ_cls.__name__} {stage_mode}",
    )


@pytest.mark.parametrize("rng_mode", ["philox", "numpy"])
@pytest.mark.parametrize("ntau", [0.0, 0.5])
@pytest.mark.parametrize("mul", [False, True])
def test_vulkan_rng_and_noise_modes(gpu_dev, rng_mode, ntau, mul):
    model = models.Linear(gamma=np.array([-0.1]))
    model.configure()
    if mul:
        eq = LinearEq(parameters={"a": 0.5, "b": 1.0})
        nz = noise.Multiplicative(
            ntau=ntau, nsig=np.array([0.01]), b=eq, noise_seed=23
        )
    else:
        nz = noise.Additive(ntau=ntau, nsig=np.array([0.01]), noise_seed=23)
    scheme = integrators.HeunStochastic(dt=0.05, noise=nz)
    sn = Subnetwork(name="lin", model=model, scheme=scheme, nnodes=2)
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()

    x0 = np.array([[[0.4], [-0.2]]], dtype=np.float32)
    for shared in (False, True):
        kw = dict(
            monitors=[monitors.Raw()],
            initial_states=[x0],
            width=4,
            rng_mode=rng_mode,
            shared_noise=shared,
            row_seeds=(None if shared else [101, 202, 303, 404]),
            seed=99,
        )
        r_cpu = run_ir_sweep(
            ns, 8, {"lin.gamma": [-0.05, -0.1, -0.15, -0.2]}, device="cpu", **kw
        )
        r_vk = run_ir_sweep(
            ns, 8, {"lin.gamma": [-0.05, -0.1, -0.15, -0.2]}, device=gpu_dev, **kw
        )
        _assert_close(
            r_vk.monitor_outputs[0][1],
            r_cpu.monitor_outputs[0][1],
            rtol=1e-3,
            atol=1e-4,
            label=f"{gpu_dev} rng={rng_mode} ntau={ntau} mul={mul} shared={shared}",
        )


def test_vulkan_all_couplings_delays_multirate_surface_local_and_stimuli(gpu_dev):
    reg_models = {m.name: m for m in ir.list_models()}
    conn = make_connectivity(ASYM_WEIGHTS_3, DELAY_STEPS_3, dt=0.05)
    conn.set_idelays(0.05)

    # 1. All 12 CouplingKind variants
    # (CouplingKind.None + 11 non-None couplings)
    c_kinds = [
        (getattr(ir.CouplingKind, "None"), [], [0], "Linear", False),
        (ir.CouplingKind.Linear, [0.2, 0.05], [0], "Linear", False),
        (ir.CouplingKind.Scaling, [0.3], [0], "Linear", False),
        (ir.CouplingKind.Sigmoidal, [1.0, 2.0, 0.5, 0.0, 2.0], [0], "Linear", False),
        (ir.CouplingKind.Difference, [0.25], [0], "Linear", True),
        (ir.CouplingKind.Kuramoto, [0.3, 1.0 / 3.0], [0], "Linear", True),
        (ir.CouplingKind.HyperbolicTangent, [0.4, 0.1, 1.0, 1.0], [0], "Linear", False),
        (ir.CouplingKind.SigmoidalJansenRit, [0.2, 0.0, 0.56, 0.0, 0.0, 0.005, 6.0], [0, 1], "JansenRit", False),
        (ir.CouplingKind.PreSigmoidal, [0.5, 1.0, 2.0, 1.0, 0.1], [0], "Linear", False),
        (ir.CouplingKind.SigmoidalJansenRitLegacy, [0.5, 2.5, 0.56, 6.0], [0], "Linear", False),
        (ir.CouplingKind.PreSigmoidalMosaicDynamic, [0.5, 1.0, 2.0, 1.0, 0.0, 1.0], [0, 1], "MontbrioPazoRoxin", False),
        (ir.CouplingKind.PreSigmoidalClassicDynamic, [0.5, 1.0, 2.0, 1.5, 0.0, 1.0], [0, 1], "MontbrioPazoRoxin", False),
    ]
    assert {ck for ck, *_ in c_kinds} == set(ir.CouplingKind.__members__.values())

    for ckind, cparams, scv, mname, needs_pre in c_kinds:
        mi = reg_models[mname]
        m_obj = (
            models.MontbrioPazoRoxin()
            if mname == "MontbrioPazoRoxin"
            else (models.JansenRit() if mname == "JansenRit" else models.Linear())
        )
        m_obj.configure()
        ns_ir = ir.NetworkSpec()
        sn = ir.SubnetSpec()
        sn.name = "s"
        sn.model_name = mname
        sn.n_nodes = 3
        sn.n_modes = 1
        sn.dt = 0.05
        sn.integrator = ir.IntegratorKind.Heun
        sn.params = _pack_model_params(m_obj, 3, mi).ravel().tolist()
        ns_ir.subnets = [sn]

        pr = ir.ProjectionSpec()
        pr.name = "p"
        pr.src_subnet = 0
        pr.tgt_subnet = 0
        row_nnz = conn.weights.astype(np.float32)
        indptr = [0]
        indices, weights, idelays = [], [], []
        for i in range(3):
            for j in range(3):
                if row_nnz[i, j] != 0.0:
                    indices.append(j)
                    weights.append(float(row_nnz[i, j]))
                    idelays.append(int(conn.idelays[i, j]))
            indptr.append(len(indices))
        pr.indptr = indptr
        pr.indices = indices
        pr.weights = weights
        pr.idelays = idelays
        pr.coupling_kind = ckind
        pr.coupling_params = cparams
        ch = ir.ChannelSpec()
        ch.src_cvars = scv
        ch.tgt_cvar = 0
        ch.target_scale = 1.0
        ch.tgt_state_cvar = 0 if needs_pre else -1
        pr.channels = [ch]
        ns_ir.projections = [pr]

        net = ir.compile_network(ns_ir)
        plan = ir.plan_monitors(
            net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]
        )
        x0 = _interior_state_for_model(m_obj, 3).astype(np.float32).ravel().tolist()
        ov = ir.SweepOverrideSpec(
            target=ir.OverrideTarget.CouplingScale, index=0, values=[0.5, 1.0, 1.5, 2.0]
        )
        r_cpu = ir.SweepRunner(
            net, plan,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=6, initial_states=[x0], overrides=[ov], device="cpu"),
        ).run()
        r_vk = ir.SweepRunner(
            net, plan,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=6, initial_states=[x0], overrides=[ov], device=gpu_dev),
        ).run()
        _assert_close(
            r_vk.monitor_outputs[0][1],
            r_cpu.monitor_outputs[0][1],
            rtol=1e-3,
            atol=2e-4,
            label=f"coupling {ckind}",
        )

    # 2. Swept cv with Nearest, Linear, and CubicHermite fractional delay interp
    for dinterp in (ir.DelayInterp.Nearest, ir.DelayInterp.Linear, ir.DelayInterp.CubicHermite):
        ns_cv = ir.NetworkSpec()
        sn_cv = ir.SubnetSpec(
            name="l", model_name="Linear", n_nodes=3, n_modes=1, dt=0.1,
            integrator=ir.IntegratorKind.Heun, params=[-0.05] * 3,
        )
        pr_cv = ir.ProjectionSpec(
            name="p", src_subnet=0, tgt_subnet=0,
            indptr=[0, 2, 4, 6], indices=[1, 2, 0, 2, 0, 1],
            weights=[0.3, 0.2, 0.4, 0.1, 0.25, 0.35],
            idelays=[2, 4, 3, 2, 4, 3],
            lengths=[1.1, 2.3, 1.7, 1.2, 2.6, 1.9],
            cv=1.0, cv_min=0.5, delay_interp=dinterp,
            coupling_kind=ir.CouplingKind.Linear, coupling_params=[0.2, 0.0],
            channels=[ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=1.0)],
        )
        ns_cv.subnets = [sn_cv]
        ns_cv.projections = [pr_cv]
        net_cv = ir.compile_network(ns_cv)
        plan_cv = ir.plan_monitors(
            net_cv, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.1)]
        )
        ov_cv = ir.SweepOverrideSpec(
            target=ir.OverrideTarget.ProjectionCv, index=0, values=[0.7, 1.0, 1.4, 2.1]
        )
        x0_cv = [0.5, -0.3, 0.8]
        r_c = ir.SweepRunner(
            net_cv, plan_cv,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=8, initial_states=[x0_cv], overrides=[ov_cv], device="cpu"),
        ).run()
        r_g = ir.SweepRunner(
            net_cv, plan_cv,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=8, initial_states=[x0_cv], overrides=[ov_cv], device=gpu_dev),
        ).run()
        _assert_close(
            r_g.monitor_outputs[0][1], r_c.monitor_outputs[0][1],
            rtol=5e-4, atol=1e-4, label=f"cv interp={dinterp}",
        )

    # 3. Multi-rate K>1 (inter-subnet interp) + MosaicLegacy MT19937 off-tick discard + CouplingSlot & StateDerivative stimuli
    ns_mr = ir.NetworkSpec(
        coupling_schedule=ir.CouplingStageMode.OncePerStep,
        profile=ir.ScientificProfile.MosaicLegacy,
    )
    st_sd = ir.StimSpec(
        target=ir.StimTarget.StateDerivative,
        target_indices=[0],
        spatial_weights=[1.0, 0.5],
        use_analytic_temporal=True,
        continuous_time=True,
        temporal_eq=ir.EquationSpec(kind=ir.EquationKind.Sinusoid, params=[0.2, 0.5, 0.0, 100.0]),
        stim_dt=0.25,
        stim_t0=0.0,
    )
    st_cs = ir.StimSpec(
        target=ir.StimTarget.CouplingSlot,
        target_indices=[0],
        spatial_weights=[0.5, 1.0],
        discrete_temporal=[0.1, 0.2, 0.15, 0.05, 0.1, 0.2, 0.1, 0.0],
        continuous_time=False,
        use_analytic_temporal=False,
        stim_dt=0.5,
        stim_t0=0.0,
    )
    sn_fast = ir.SubnetSpec(
        name="fast", model_name="Linear", n_nodes=2, n_modes=1, dt=0.25,
        integrator=ir.IntegratorKind.HeunStochastic, params=[-0.05, -0.05],
        stimuli=[st_sd],
        noise=ir.NoiseSpec(kind=ir.NoiseKind.Additive, rng_kind=ir.RngKind.NumPyMT19937, seed=5, nsig=[0.01]),
    )
    sn_slow = ir.SubnetSpec(
        name="slow", model_name="Linear", n_nodes=2, n_modes=1, dt=0.5,
        integrator=ir.IntegratorKind.HeunStochastic, params=[-0.08, -0.08],
        stimuli=[st_cs],
        noise=ir.NoiseSpec(kind=ir.NoiseKind.Additive, rng_kind=ir.RngKind.NumPyMT19937, seed=7, nsig=[0.01]),
    )
    pr_inter = ir.ProjectionSpec(
        name="s2f", src_subnet=1, tgt_subnet=0,
        indptr=[0, 1, 2], indices=[1, 0], weights=[0.25, 0.3], idelays=[1, 2],
        coupling_kind=ir.CouplingKind.Linear, coupling_params=[0.15, 0.0],
        channels=[ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=1.0)],
    )
    ns_mr.subnets = [sn_fast, sn_slow]
    ns_mr.projections = [pr_inter]
    net_mr = ir.compile_network(ns_mr)
    plan_mr = ir.plan_monitors(
        net_mr,
        [
            ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Local, subnet_idx=0, period=0.25),
            ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Local, subnet_idx=1, period=0.5),
        ],
    )
    ov_st = ir.SweepOverrideSpec(target=ir.OverrideTarget.StimScale, index=0, stim_idx=0, values=[0.5, 1.0, 1.5, 2.0])
    cfg_args = dict(
        n_sweep=4, width=4, n_steps=8, initial_states=[[0.3, -0.2], [0.4, 0.1]],
        overrides=[ov_st],
    )
    rm_cpu = ir.SweepRunner(net_mr, plan_mr, ir.SweepConfig(device="cpu", **cfg_args)).run()
    rm_vk = ir.SweepRunner(net_mr, plan_mr, ir.SweepConfig(device=gpu_dev, **cfg_args)).run()
    for mi in range(len(rm_cpu.monitor_outputs)):
        _assert_close(
            rm_vk.monitor_outputs[mi][1], rm_cpu.monitor_outputs[mi][1],
            rtol=1e-3, atol=2e-4, label=f"multirate_stim mon {mi}",
        )

    # 4. Surface ROI pooling + LocalCoupling (LarterBreakspear) lowered from ClassicSimulator
    conn_s = make_connectivity(ASYM_WEIGHTS_3, DELAY_STEPS_3, dt=0.05)
    cortex = make_synthetic_cortex(conn_s, coupling_strength=0.8)
    m_lb = models.LarterBreakspear(C=np.array([0.25]), aee=np.array([0.5]), variables_of_interest=("V", "W", "Z"))
    m_lb.configure()
    sim_lb = ClassicSimulator(
        connectivity=conn_s,
        surface=cortex,
        model=m_lb,
        coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=0.05),
        monitors=[monitors.Raw()],
        simulation_length=0.5,
    ).configure()
    net_s_spec, mon_s_specs, _ = lower_classic_simulator(sim_lb, n_steps=6)
    net_s = ir.compile_network(net_s_spec)
    assert net_s.subnets[0].has_local_coupling
    assert net_s.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    plan_s = ir.plan_monitors(net_s, mon_s_specs)
    x0_s = _interior_state_for_model(m_lb, n_nodes=int(net_s.subnets[0].n_nodes)).astype(np.float32).ravel().tolist()
    ov_s = ir.SweepOverrideSpec(target=ir.OverrideTarget.CouplingScale, index=0, values=[0.5, 1.0, 1.5, 2.0])
    rs_cpu = ir.SweepRunner(
        net_s, plan_s,
        ir.SweepConfig(n_sweep=4, width=4, n_steps=6, initial_states=[x0_s], overrides=[ov_s], device="cpu"),
    ).run()
    rs_vk = ir.SweepRunner(
        net_s, plan_s,
        ir.SweepConfig(n_sweep=4, width=4, n_steps=6, initial_states=[x0_s], overrides=[ov_s], device=gpu_dev),
    ).run()
    _assert_close(rs_vk.monitor_outputs[0][1], rs_cpu.monitor_outputs[0][1], rtol=1e-3, atol=2e-4, label="surface_local_coupling")


def test_vulkan_all_14_monitors_all_25_features_nonfinite_and_checkpoint(gpu_dev):
    ns = _make_mpr_net(n_nodes=4, dt=0.5, stochastic=False, J=5.0)
    net_spec, _ = ir_adapters.lower_mosaic_network(ns, monitors=[])
    net = ir.compile_network(net_spec)
    gain_3x4 = [0.4, 0.2, 0.1, 0.3, 0.1, 0.5, 0.2, 0.2, 0.2, 0.1, 0.6, 0.1]
    all_specs = [
        ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.5),
        ir.MonitorSpec(kind=ir.MonitorKind.SubSample, scope=ir.MonitorScope.Global, period=1.0),
        ir.MonitorSpec(kind=ir.MonitorKind.TemporalAverage, scope=ir.MonitorScope.Global, period=1.0, flush_partial_tail=True),
        ir.MonitorSpec(kind=ir.MonitorKind.GlobalAverage, scope=ir.MonitorScope.Global, period=1.0),
        ir.MonitorSpec(
            kind=ir.MonitorKind.SpatialAverage, scope=ir.MonitorScope.Global, period=1.0,
            spatial_rows=2, spatial_cols=4, spatial_mean=[0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
        ),
        ir.MonitorSpec(kind=ir.MonitorKind.Bold, scope=ir.MonitorScope.Global, period=10.0, interim_istep=4, hrf_kernel=[0.5, 0.3, 0.2]),
        ir.MonitorSpec(kind=ir.MonitorKind.BoldRegionROI, scope=ir.MonitorScope.Global, period=10.0, interim_istep=4, hrf_kernel=[0.5, 0.3, 0.2], roi_mapping=[0, 0, 1, 1], n_rois=2),
        ir.MonitorSpec(kind=ir.MonitorKind.BalloonWindkessel, scope=ir.MonitorScope.Global, period=10.0, voi_indices=[0], bw_drive_baseline=0.0, bw_drive_scale=0.1),
        ir.MonitorSpec(kind=ir.MonitorKind.Projection, scope=ir.MonitorScope.Global, period=1.0, gain=gain_3x4, n_sensors=3),
        ir.MonitorSpec(
            kind=ir.MonitorKind.EEG, scope=ir.MonitorScope.Global, period=1.0,
            gain=gain_3x4, n_sensors=3, ref_vec=[0.3, 0.3, 0.4], usable_sensors=[True, True, True],
            obsnoise=ir.NoiseSpec(kind=ir.NoiseKind.Additive, rng_kind=ir.RngKind.Philox4x32, nsig=[0.002], seed=55),
        ),
        ir.MonitorSpec(kind=ir.MonitorKind.MEG, scope=ir.MonitorScope.Global, period=1.0, gain=gain_3x4, n_sensors=3),
        ir.MonitorSpec(kind=ir.MonitorKind.iEEG, scope=ir.MonitorScope.Global, period=1.0, gain=gain_3x4, n_sensors=3),
        ir.MonitorSpec(kind=ir.MonitorKind.AfferentCoupling, scope=ir.MonitorScope.Global, period=0.5, post_step=False),
        ir.MonitorSpec(kind=ir.MonitorKind.AfferentCouplingTemporalAverage, scope=ir.MonitorScope.Global, period=1.0, post_step=False),
        ir.MonitorSpec(kind=ir.MonitorKind.AfferentCouplingTemporalAverage, scope=ir.MonitorScope.Global, period=1.0, post_step=True),
    ]
    assert {s.kind for s in all_specs} == set(ir.MonitorKind.__members__.values())

    plan = ir.plan_monitors(net, all_specs)
    x0 = [0.5, 0.6, 0.4, 0.7, -0.5, -0.4, -0.6, -0.3]
    ov = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam, index=0, param_idx=4,
        values=[-1.8, -1.6, -1.4, -1.2, -1.0],
    )
    fp = ir.FeatureParams(fs=100.0, bins=8, order=3, has_band=True, lo=0.0, hi=40.0)

    def _mk(dev, retain, t0=0, t1=-1):
        return ir.SweepConfig(
            n_sweep=5, width=4, n_steps=21, retain_traces=retain, seed=77,
            feature_names=list(_ALL_25_FEATURES), feature_params=fp,
            feature_monitor_indices=[0, 2, 9],
            overrides=[ov], initial_states=[x0], device=dev,
            feature_t_start=t0, feature_t_end=t1,
        )

    devs_run = [gpu_dev] + (["vulkan:0:ds64"] if gpu_dev == "vulkan:0" else [])
    rc = ir.SweepRunner(net, plan, _mk("cpu", True)).run()
    for dev in devs_run:
        rg = ir.SweepRunner(net, plan, _mk(dev, True)).run()
        assert np.array_equal(rg.had_non_finite, rc.had_non_finite)
        for mi in range(len(rc.monitor_outputs)):
            _assert_close(rg.monitor_outputs[mi][1], rc.monitor_outputs[mi][1], rtol=5e-4, atol=2e-4, label=f"mon[{mi}] {dev}")
        for slot in range(len(rc.monitor_features)):
            for fn in _ALL_25_FEATURES:
                _assert_close(rg.monitor_features[slot][fn], rc.monitor_features[slot][fn], rtol=2e-3, atol=2e-4, label=f"feat[{slot}][{fn}] {dev}")

        r_notrace = ir.SweepRunner(net, plan, _mk(dev, False)).run()
        assert all(d.size == 0 for _, d in r_notrace.monitor_outputs)
        for fn in _ALL_25_FEATURES:
            _assert_close(r_notrace.features[fn], rc.features[fn], rtol=2e-3, atol=2e-4, label=f"notrace[{fn}] {dev}")

    # Windowed [feature_t_start=2, feature_t_end=10)
    rw_c = ir.SweepRunner(net, plan, _mk("cpu", False, t0=2, t1=10)).run()
    rw_g = ir.SweepRunner(net, plan, _mk(gpu_dev, False, t0=2, t1=10)).run()
    for fn in _ALL_25_FEATURES:
        _assert_close(rw_g.features[fn], rw_c.features[fn], rtol=2e-3, atol=2e-4, label=f"windowed[{fn}]")

    # Clamped +0.0 signed-zero regression guard for zero_crossing (native fp64 & ds64)
    ov_zc = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam, index=0, param_idx=4,
        values=[-5.2, -5.0, -4.8, -4.6, -4.4],
    )
    rz_c = ir.SweepRunner(
        net, plan,
        ir.SweepConfig(
            n_sweep=5, width=4, n_steps=21, retain_traces=False,
            feature_names=["zero_crossing"], feature_monitor_indices=[0],
            overrides=[ov_zc], initial_states=[[0.2, 0.3, 0.1, 0.4, -0.5, -0.4, -0.6, -0.3]],
            device="cpu",
        ),
    ).run()
    for dev_zc in devs_run:
        rz_g = ir.SweepRunner(
            net, plan,
            ir.SweepConfig(
                n_sweep=5, width=4, n_steps=21, retain_traces=False,
                feature_names=["zero_crossing"], feature_monitor_indices=[0],
                overrides=[ov_zc], initial_states=[[0.2, 0.3, 0.1, 0.4, -0.5, -0.4, -0.6, -0.3]],
                device=dev_zc,
            ),
        ).run()
        _assert_close(rz_g.features["zero_crossing"], rz_c.features["zero_crossing"], label=f"clamped_zc {dev_zc}")

    # Bidirectional SweepCheckpoint CPU <-> GPU
    vk_r = ir.SweepRunner(net, plan, _mk(gpu_dev, True))
    assert vk_r.run_groups(1) == 1
    assert vk_r.result().n_completed == 4
    ckpt_vk = vk_r.snapshot()
    cpu_r = ir.SweepRunner(net, plan, _mk("cpu", True))
    cpu_r.restore(ckpt_vk)
    cpu_r.run_groups(0)
    res_vk_to_cpu = cpu_r.result()
    assert res_vk_to_cpu.n_completed == 5
    _assert_close(res_vk_to_cpu.monitor_outputs[0][1], rc.monitor_outputs[0][1], label=f"ckpt {gpu_dev}->cpu")

    cpu_r2 = ir.SweepRunner(net, plan, _mk("cpu", True))
    assert cpu_r2.run_groups(1) == 1
    ckpt_cpu = cpu_r2.snapshot()
    vk_r2 = ir.SweepRunner(net, plan, _mk(gpu_dev, True))
    vk_r2.restore(ckpt_cpu)
    vk_r2.run_groups(0)
    res_cpu_to_vk = vk_r2.result()
    assert res_cpu_to_vk.n_completed == 5
    _assert_close(res_cpu_to_vk.monitor_outputs[0][1], rc.monitor_outputs[0][1], label=f"ckpt cpu->{gpu_dev}")

    # Diverging row had_non_finite tracking
    ns_div = ir.NetworkSpec(
        subnets=[ir.SubnetSpec(name="lin", model_name="Linear", n_nodes=2, n_modes=1, dt=1.0, params=[0.0, 0.0])],
    )
    net_div = ir.compile_network(ns_div)
    plan_div = ir.plan_monitors(net_div, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=1.0)])
    ov_div = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[-0.1, 1.0e8, -0.1, 1.0e8]
    )
    for dev in ("cpu", gpu_dev):
        rd = ir.SweepRunner(
            net_div,
            plan_div,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=12, initial_states=[[1.0, 1.0]], overrides=[ov_div], device=dev),
        ).run()
        assert rd.had_non_finite.dtype == bool
        assert list(rd.had_non_finite) == [False, True, False, True]


def test_vulkan_high_level_backend_callable_and_notebook_apis(gpu_dev):
    ns = _make_mpr_net(n_nodes=3, dt=0.05)

    def peak_to_peak(ts: np.ndarray) -> np.ndarray:
        return np.ptp(ts, axis=0)

    r_cpu = CppBackend().sweep(
        ns,
        {"mpr.I": [0.0, 0.05, 0.1, 0.15]},
        nstep=12,
        monitor="tavg",
        features=["mean", "median", "spectrum_auc", peak_to_peak],
        width=4,
        device="cpu",
    )
    r_vk = CppBackend().sweep(
        ns,
        {"mpr.I": [0.0, 0.05, 0.1, 0.15]},
        nstep=12,
        monitor="tavg",
        features=["mean", "median", "spectrum_auc", peak_to_peak],
        width=4,
        device=gpu_dev,
    )
    expected_pfx = _gpu_backend_label_prefix(gpu_dev)
    assert r_vk.backend.startswith(expected_pfx)
    _assert_close(r_vk.tavg["mpr"], r_cpu.tavg["mpr"])
    for k in ("mean", "median", "spectrum_auc"):
        _assert_close(r_vk.online_features["mpr"][k], r_cpu.online_features["mpr"][k], label=f"sweep feat {k}")
    call_keys = set(r_cpu.online_features["mpr"]) - {"mean", "median", "spectrum_auc"}
    assert len(call_keys) == 1
    ck = next(iter(call_keys))
    _assert_close(r_vk.online_features["mpr"][ck], r_cpu.online_features["mpr"][ck], label="callable feat")

    # run_sweep legacy entry
    sv = np.array([-0.1, -0.2, 0.1, 0.2], dtype=np.float32)
    sd = [{"type": "model", "subnet": "mpr", "param": "I"}]
    rs_cpu = CppBackend().run_sweep(ns, sv, nstep=6, sweep_descriptor=sd, width=4, device="cpu")
    rs_vk = CppBackend().run_sweep(ns, sv, nstep=6, sweep_descriptor=sd, width=4, device=gpu_dev)
    for tid in range(4):
        _assert_close(rs_vk[tid][0][1], rs_cpu[tid][0][1], label=f"run_sweep[{tid}]")

    # notebook.sweep with grid=True
    rn_cpu = notebook.sweep(ns, 6, grid=True, width=4, device="cpu", **{"mpr.I": [0.0, 0.1], "coupling.a": [0.1, 0.2]})
    rn_vk = notebook.sweep(ns, 6, grid=True, width=4, device=gpu_dev, **{"mpr.I": [0.0, 0.1], "coupling.a": [0.1, 0.2]})
    assert rn_vk.backend.startswith(expected_pfx)
    _assert_close(rn_vk.tavg["mpr"], rn_cpu.tavg["mpr"], label="notebook grid=True")


def test_vulkan_odd_batch_arena_alignment_stress(gpu_dev):
    """Verify odd batch counts (B_batch=17, B_stride=32) & odd trace/feature strides."""
    ns = _make_mpr_net(n_nodes=3, dt=0.05)
    vals = np.linspace(-0.2, 0.3, 17, dtype=np.float32)
    fp = ir.FeatureParams(fs=1.0 / 0.15, bins=7, order=3, has_band=False)
    feats = ["mean", "median", "iqr", "spectrum_stats", "spectrum_auc"]

    for retain_traces in (True, False):
        r_cpu = run_ir_sweep(
            ns,
            23,
            {"mpr.I": vals},
            monitors=[ir.MonitorSpec(kind=ir.MonitorKind.TemporalAverage, scope=ir.MonitorScope.Global, period=0.15)],
            width=4,
            retain_traces=retain_traces,
            features=feats,
            feature_params=fp,
            feature_monitor_indices=[0],
            device="cpu",
        )
        r_vk = run_ir_sweep(
            ns,
            23,
            {"mpr.I": vals},
            monitors=[ir.MonitorSpec(kind=ir.MonitorKind.TemporalAverage, scope=ir.MonitorScope.Global, period=0.15)],
            width=4,
            retain_traces=retain_traces,
            features=feats,
            feature_params=fp,
            feature_monitor_indices=[0],
            device=gpu_dev,
        )
        assert r_vk.n_completed == 17
        if retain_traces:
            assert r_vk.monitor_outputs[0][1].shape[1] == 7
            _assert_close(
                r_vk.monitor_outputs[0][1],
                r_cpu.monitor_outputs[0][1],
                label=f"odd batch traces (retain={retain_traces})",
            )
        else:
            assert r_vk.monitor_outputs[0][1].size == 0
        for fn in feats:
            _assert_close(
                r_vk.features[fn],
                r_cpu.features[fn],
                label=f"odd batch feat={fn} retain={retain_traces}",
            )


def test_vulkan_multichannel_projection_and_duplicate_stim_targets(gpu_dev):
    """Verify 2-channel projection summation and duplicate stimulus target_indices."""
    st_cs = ir.StimSpec(
        target=ir.StimTarget.CouplingSlot,
        target_indices=[0, 0],
        spatial_weights=[0.8, 0.4],
        use_analytic_temporal=True,
        continuous_time=True,
        temporal_eq=ir.EquationSpec(kind=ir.EquationKind.Linear, params=[0.05, 0.2]),
        stim_dt=0.1,
        stim_t0=0.0,
    )
    st_sd = ir.StimSpec(
        target=ir.StimTarget.StateDerivative,
        target_indices=[0, 0],
        spatial_weights=[0.3, -0.15],
        use_analytic_temporal=True,
        continuous_time=True,
        temporal_eq=ir.EquationSpec(kind=ir.EquationKind.Linear, params=[0.02, 0.1]),
        stim_dt=0.1,
        stim_t0=0.0,
    )
    sn = ir.SubnetSpec(
        name="lin",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=0.1,
        integrator=ir.IntegratorKind.Heun,
        params=[-0.2, -0.25],
        stimuli=[st_cs, st_sd],
    )
    pr = ir.ProjectionSpec(
        name="two_ch",
        src_subnet=0,
        tgt_subnet=0,
        indptr=[0, 1, 2],
        indices=[1, 0],
        weights=[0.5, 0.7],
        idelays=[1, 1],
        coupling_kind=ir.CouplingKind.Linear,
        coupling_params=[0.2, 0.0],
        channels=[
            ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=0.6),
            ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=0.35),
        ],
    )
    net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[pr]))
    plan = ir.plan_monitors(
        net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.1)]
    )
    ov = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[-0.1, -0.3, -0.5]
    )
    x0 = [[0.4, -0.2]]
    r_cpu = ir.SweepRunner(
        net, plan, ir.SweepConfig(n_sweep=3, width=4, n_steps=16, overrides=[ov], initial_states=x0, device="cpu")
    ).run()
    devs_run = [gpu_dev] + (["vulkan-ds64"] if gpu_dev == "vulkan:0" else [])
    for dev in devs_run:
        r_vk = ir.SweepRunner(
            net, plan, ir.SweepConfig(n_sweep=3, width=4, n_steps=16, overrides=[ov], initial_states=x0, device=dev)
        ).run()
        _assert_close(
            r_vk.monitor_outputs[0][1],
            r_cpu.monitor_outputs[0][1],
            rtol=1e-4,
            atol=1e-4,
            label=f"multichannel+dup_stim {dev}",
        )


def test_vulkan_ds64_extreme_exp_and_large_stim_step(gpu_dev):
    """Verify ds64 exp() underflow/overflow bounds without NaN and analytical stimuli."""
    st_gauss_under = ir.StimSpec(
        target=ir.StimTarget.StateDerivative,
        target_indices=[0],
        spatial_weights=[1.0, 0.5],
        use_analytic_temporal=True,
        continuous_time=True,
        # Center at 500 with narrow sigma => exp(-1.25e7) -> cleanly 0.0, never NaN.
        temporal_eq=ir.EquationSpec(kind=ir.EquationKind.Gaussian, params=[1.0, 0.1, 500.0, 0.25]),
        stim_dt=0.1,
        stim_t0=0.0,
    )
    st_sig = ir.StimSpec(
        target=ir.StimTarget.CouplingSlot,
        target_indices=[0],
        spatial_weights=[0.5, 1.0],
        use_analytic_temporal=True,
        continuous_time=True,
        # Steep sigmoid driving large positive & negative arguments in ds64 exp().
        temporal_eq=ir.EquationSpec(kind=ir.EquationKind.Sigmoid, params=[1.0, 5.0, 0.005, 0.0]),
        stim_dt=0.1,
        stim_t0=0.0,
    )
    sn = ir.SubnetSpec(
        name="lin",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=0.1,
        integrator=ir.IntegratorKind.Euler,
        params=[-0.1, -0.2],
        stimuli=[st_gauss_under, st_sig],
    )
    net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
    plan = ir.plan_monitors(
        net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.1)]
    )
    ov = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[-0.1, -0.3]
    )
    x0 = [[0.3, -0.3]]
    r_cpu = ir.SweepRunner(
        net, plan, ir.SweepConfig(n_sweep=2, width=4, n_steps=100, overrides=[ov], initial_states=x0, device="cpu")
    ).run()
    target_dev = "vulkan-ds64" if gpu_dev == "vulkan:0" else gpu_dev
    r_ds = ir.SweepRunner(
        net, plan, ir.SweepConfig(n_sweep=2, width=4, n_steps=100, overrides=[ov], initial_states=x0, device=target_dev)
    ).run()
    assert r_ds.gpu_ds64 is True
    assert r_cpu.gpu_ds64 is False
    assert np.all(np.isfinite(r_ds.monitor_outputs[0][1]))
    assert not np.any(r_ds.had_non_finite)
    _assert_close(
        r_ds.monitor_outputs[0][1],
        r_cpu.monitor_outputs[0][1],
        rtol=5e-4,
        atol=1e-4,
        label="ds64 extreme exp",
    )


def test_vulkan_checkpoint_preserves_had_non_finite(gpu_dev):
    """Verify SweepCheckpoint v4 serializes and restores per-row had_non_finite flags."""
    ns_div = ir.NetworkSpec(
        subnets=[ir.SubnetSpec(name="lin", model_name="Linear", n_nodes=2, n_modes=1, dt=1.0, params=[0.0, 0.0])]
    )
    net_div = ir.compile_network(ns_div)
    plan_div = ir.plan_monitors(
        net_div, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=1.0)]
    )
    ov_div = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[-0.1, 1.0e8, -0.1, 1.0e8]
    )

    cfg_vk = ir.SweepConfig(
        n_sweep=4, width=1, n_steps=12, initial_states=[[1.0, 1.0]], overrides=[ov_div], device=gpu_dev
    )
    vk_part1 = ir.SweepRunner(net_div, plan_div, cfg_vk)
    assert vk_part1.run_groups(2) == 2
    assert list(vk_part1.result().had_non_finite) == [False, True, False, False]

    raw_bytes = vk_part1.snapshot().to_bytes()
    decoded = ir.SweepCheckpoint.from_bytes(raw_bytes)

    for resume_dev in (gpu_dev, "cpu"):
        cfg_res = ir.SweepConfig(
            n_sweep=4, width=1, n_steps=12, initial_states=[[1.0, 1.0]], overrides=[ov_div], device=resume_dev
        )
        resumed = ir.SweepRunner(net_div, plan_div, cfg_res)
        resumed.restore(decoded)
        assert list(resumed.result().had_non_finite) == [False, True, False, False]
        assert resumed.run_groups(2) == 2
        assert list(resumed.result().had_non_finite) == [False, True, False, True]


def test_vulkan_multidt_banded_welch_rerun_preserves_ds64(gpu_dev, monkeypatch):
    """Verify multi-dt banded Welch second pass preserves vulkan:N:ds64 / GPU device."""
    dt_fast, dt_slow = 0.05, 0.1
    w2 = np.array([[0.0, 0.25], [0.25, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
    sn_f = Subnetwork(
        name="fast",
        model=models.Linear(gamma=np.array([-0.4])),
        scheme=integrators.HeunDeterministic(dt=dt_fast),
        nnodes=2,
        projections=[],
    ).configure()
    sn_s = Subnetwork(
        name="slow",
        model=models.Linear(gamma=np.array([-0.3])),
        scheme=integrators.HeunDeterministic(dt=dt_slow),
        nnodes=2,
        projections=[],
    ).configure()
    p_fs = InterProjection(
        source=sn_f,
        target=sn_s,
        weights=_csr(w2),
        lengths=_csr(l2),
        cv=1.0,
        dt=dt_fast,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
    )
    p_sf = InterProjection(
        source=sn_s,
        target=sn_f,
        weights=_csr(w2),
        lengths=_csr(l2),
        cv=1.0,
        dt=dt_slow,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
    )
    ns = NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()
    x0_f = np.array([[[0.5], [-0.2]]], dtype=np.float64)
    x0_s = np.array([[[-0.3], [0.6]]], dtype=np.float64)
    fp = ir.FeatureParams(fs=20.0, bins=8, order=2, has_band=True, lo=0.5, hi=4.0)

    seen_devices: list[str | None] = []
    orig_run_ir_sweep = ir_adapters.run_ir_sweep

    def _spy_run_ir_sweep(*args, **kwargs):
        seen_devices.append(kwargs.get("device"))
        return orig_run_ir_sweep(*args, **kwargs)

    monkeypatch.setattr(ir_adapters, "run_ir_sweep", _spy_run_ir_sweep)

    res_cpu = run_ir_sweep_result(
        ns,
        nstep=64,
        param_grid={"fast.gamma[0]": [-0.3, -0.5, -0.7]},
        monitor="tavg",
        width=4,
        retain_traces=False,
        features=["spectrum_stats", "spectrum_auc"],
        feature_params=fp,
        initial_states=[x0_f.copy(), x0_s.copy()],
        device="cpu",
    )
    seen_devices.clear()
    target_dev = "vulkan:0:ds64" if gpu_dev == "vulkan:0" else gpu_dev
    res_vk = run_ir_sweep_result(
        ns,
        nstep=64,
        param_grid={"fast.gamma[0]": [-0.3, -0.5, -0.7]},
        monitor="tavg",
        width=4,
        retain_traces=False,
        features=["spectrum_stats", "spectrum_auc"],
        feature_params=fp,
        initial_states=[x0_f.copy(), x0_s.copy()],
        device=target_dev,
    )
    assert res_vk.backend.startswith(_gpu_backend_label_prefix(gpu_dev))
    assert len(seen_devices) >= 2
    if gpu_dev == "vulkan:0":
        assert all(d is not None and d.endswith(":ds64") for d in seen_devices), seen_devices
    else:
        assert all(d == gpu_dev for d in seen_devices), seen_devices
    for sname in ("fast", "slow"):
        for fk in ("spectrum_stats", "spectrum_auc"):
            _assert_close(
                res_vk.online_features[sname][fk],
                res_cpu.online_features[sname][fk],
                label=f"multi-dt banded ds64 {sname}.{fk}",
            )


def test_vulkan_ds64_power_of_two_f64_bits_roundtrip(gpu_dev):
    """Verify ds64 fp64_to_f64_bits/fp64_frexp roundtrip when sums cross +-2^k."""
    n_nodes = 64
    sn = ir.SubnetSpec(
        name="lin",
        model_name="Linear",
        n_nodes=n_nodes,
        n_modes=1,
        dt=0.1,
        integrator=ir.IntegratorKind.Euler,
        params=[-1e-4] * n_nodes,
    )
    net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
    plan = ir.plan_monitors(
        net,
        [
            ir.MonitorSpec(
                kind=ir.MonitorKind.TemporalAverage,
                scope=ir.MonitorScope.Global,
                period=1.0,  # istep=10 -> MonWindowAvg mf_store_fp64/mf_fp64 every step
            )
        ],
    )
    # Initial states & gamma sweeps chosen so 10-step sums and online feature
    # accumulators closely bracket +-2^k (+-0.5, +-1.0, +-2.0) across nodes/rows.
    x0_neg = np.linspace(-0.205, -0.025, 32, dtype=np.float32)
    x0_pos = np.linspace(0.025, 0.205, 32, dtype=np.float32)
    x0 = np.concatenate([x0_neg, x0_pos])
    ov = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam,
        index=0,
        param_idx=0,
        values=np.linspace(-0.02, -1e-4, 16, dtype=np.float32).tolist(),
    )
    feats = ["mean", "std", "skewness", "kurtosis", "min", "max"]
    fp = ir.FeatureParams(fs=1.0, bins=8, order=2, has_band=False)

    r_cpu = ir.SweepRunner(
        net,
        plan,
        ir.SweepConfig(
            n_sweep=16,
            width=4,
            n_steps=200,
            retain_traces=True,
            feature_names=feats,
            feature_monitor_indices=[0],
            feature_params=fp,
            overrides=[ov],
            initial_states=[x0.tolist()],
            device="cpu",
        ),
    ).run()
    target_dev = "vulkan-ds64" if gpu_dev == "vulkan:0" else gpu_dev
    r_ds = ir.SweepRunner(
        net,
        plan,
        ir.SweepConfig(
            n_sweep=16,
            width=4,
            n_steps=200,
            retain_traces=True,
            feature_names=feats,
            feature_monitor_indices=[0],
            feature_params=fp,
            overrides=[ov],
            initial_states=[x0.tolist()],
            device=target_dev,
        ),
    ).run()
    _assert_close(
        r_ds.monitor_outputs[0][1],
        r_cpu.monitor_outputs[0][1],
        rtol=1e-4,
        atol=1e-4,
        label="ds64 pow2 tavg",
    )
    for fn in feats:
        _assert_close(
            r_ds.features[fn],
            r_cpu.features[fn],
            rtol=1e-3,
            atol=1e-3,
            label=f"ds64 pow2 feat={fn}",
        )


def _build_fastpath_test_net(
    model_name: str,
    *,
    delayed: bool,
    stochastic: bool,
    ntau: float = 0.0,
):
    from tvb.simulator.mosaic import coupling as mosaic_coupling
    from tvb.simulator.mosaic.intra_projection import IntraProjection

    n_nodes = 4
    w_dense = np.array(
        [
            [0.0, 0.25, 0.15, 0.0],
            [0.25, 0.0, 0.20, 0.15],
            [0.15, 0.20, 0.0, 0.25],
            [0.0, 0.15, 0.25, 0.0],
        ],
        dtype=np.float32,
    )
    if delayed:
        l_dense = np.array(
            [
                [0.0, 1.8, 2.7, 0.0],
                [1.8, 0.0, 2.1, 3.0],
                [2.7, 2.1, 0.0, 1.5],
                [0.0, 3.0, 1.5, 0.0],
            ],
            dtype=np.float32,
        )
    else:
        l_dense = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    if model_name == "MontbrioPazoRoxin":
        dt = 0.05
        model = models.MontbrioPazoRoxin(
            tau=np.array([1.0]),
            I=np.array([0.0]),
            Delta=np.array([1.0]),
            J=np.array([15.0]),
            eta=np.array([-5.0]),
            Gamma=np.array([0.0]),
            cr=np.array([1.0]),
            cv=np.array([0.0]),
        )
        nsig = np.array([0.01, 0.02], dtype=np.float64)
        a_val = 0.15
        param_grid = {"net.I": [-0.2, 0.0, 0.2, 0.4]}
        x0 = np.zeros((2, n_nodes, 1), dtype=np.float32)
        x0[0, :, 0] = 0.25
        x0[1, :, 0] = -0.8
    elif model_name == "KIonEx":
        dt = 0.01
        model = models.KIonEx()
        nsig = np.array([1e-4] * 5, dtype=np.float64)
        a_val = 0.05
        param_grid = {"net.K_bath": [4.5, 5.5, 6.5, 7.5]}
        x0 = np.empty((5, n_nodes, 1), dtype=np.float32)
        x0[0, :, 0] = 0.34125
        x0[1, :, 0] = -59.45
        x0[2, :, 0] = 0.34125
        x0[3, :, 0] = -3.5875
        x0[4, :, 0] = -11.275
    else:
        raise ValueError(f"Unsupported fastpath test model: {model_name}")

    model.configure()
    if stochastic:
        nz = noise.Additive(ntau=ntau, nsig=nsig, noise_seed=19)
        scheme = integrators.HeunStochastic(dt=dt, noise=nz)
    else:
        scheme = integrators.HeunDeterministic(dt=dt)

    sn = Subnetwork(name="net", model=model, scheme=scheme, nnodes=n_nodes)
    sn.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=_csr(w_dense),
            lengths=_csr(l_dense),
            cfun=mosaic_coupling.Linear(a=np.array([a_val]), b=np.array([0.0])),
            scale=1.0,
            cv=3.0,
            dt=dt,
        )
    ]
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()
    return ns, param_grid, x0, dt


def test_fastpath_2step_and_fused_heun_cpu_parity(monkeypatch):
    """Verify CPU 2-step CSR + fused Heun matches granular CPU across widths and noise."""
    feats = ["mean", "std", "min", "max"]
    row_seeds = [101, 202, 303, 404]

    for model_name in ("MontbrioPazoRoxin", "KIonEx"):
        # 1. Delayed odd n_steps=125 deterministic + TemporalAverage + features
        ns_det, grid, x0, dt = _build_fastpath_test_net(
            model_name, delayed=True, stochastic=False
        )
        fp = ir.FeatureParams(fs=1.0 / (10.0 * dt), bins=8, order=2, has_band=False)
        for w in (1, 4, 8):
            for retain in (True, False):
                kw = dict(
                    monitors=[monitors.TemporalAverage(period=10.0 * dt)],
                    initial_states=[x0],
                    width=w,
                    retain_traces=retain,
                    features=feats,
                    feature_monitor_indices=[0],
                    feature_params=fp,
                    device="cpu",
                )
                monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
                r_fast = run_ir_sweep(ns_det, 125, grid, **kw)
                monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
                r_slow = run_ir_sweep(ns_det, 125, grid, **kw)

                assert not np.any(r_fast.had_non_finite)
                if retain:
                    _assert_close(
                        r_fast.monitor_outputs[0][1],
                        r_slow.monitor_outputs[0][1],
                        rtol=1e-5,
                        atol=1e-5,
                        label=f"cpu fastpath {model_name} det w={w} tavg",
                    )
                for fn in feats:
                    _assert_close(
                        r_fast.features[fn],
                        r_slow.features[fn],
                        rtol=1e-5,
                        atol=1e-5,
                        label=f"cpu fastpath {model_name} det w={w} retain={retain} feat={fn}",
                    )

        # 2. Delayed odd n_steps=45 stochastic (white & OU) + mixed Raw/Tavg monitors
        for ntau in (0.0, 2.0):
            ns_st, grid_st, x0_st, dt_st = _build_fastpath_test_net(
                model_name, delayed=True, stochastic=True, ntau=ntau
            )
            fp_st = ir.FeatureParams(
                fs=1.0 / (5.0 * dt_st), bins=8, order=2, has_band=False
            )
            for w in (1, 4, 8):
                kw_st = dict(
                    monitors=[
                        monitors.Raw(),
                        monitors.TemporalAverage(period=5.0 * dt_st),
                    ],
                    initial_states=[x0_st],
                    width=w,
                    rng_mode="philox",
                    row_seeds=row_seeds,
                    retain_traces=True,
                    features=feats,
                    feature_monitor_indices=[1],
                    feature_params=fp_st,
                    device="cpu",
                )
                monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
                r_fast = run_ir_sweep(ns_st, 45, grid_st, **kw_st)
                monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
                r_slow = run_ir_sweep(ns_st, 45, grid_st, **kw_st)
                assert not np.any(r_fast.had_non_finite)
                for mi in (0, 1):
                    _assert_close(
                        r_fast.monitor_outputs[mi][1],
                        r_slow.monitor_outputs[mi][1],
                        rtol=1e-4,
                        atol=1e-4,
                        label=f"cpu fastpath {model_name} stoch ntau={ntau} w={w} m{mi}",
                    )
                for fn in feats:
                    _assert_close(
                        r_fast.features[fn],
                        r_slow.features[fn],
                        rtol=1e-4,
                        atol=1e-4,
                        label=f"cpu fastpath {model_name} stoch ntau={ntau} w={w} feat={fn}",
                    )

        # 3. Zero-delay (min_idelay == 0, 1-step fused Heun path) stochastic
        ns_z, grid_z, x0_z, dt_z = _build_fastpath_test_net(
            model_name, delayed=False, stochastic=True, ntau=0.0
        )
        kw_z = dict(
            monitors=[monitors.TemporalAverage(period=10.0 * dt_z)],
            initial_states=[x0_z],
            width=8,
            rng_mode="philox",
            row_seeds=row_seeds,
            retain_traces=True,
            device="cpu",
        )
        monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
        r_fast_z = run_ir_sweep(ns_z, 45, grid_z, **kw_z)
        monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
        r_slow_z = run_ir_sweep(ns_z, 45, grid_z, **kw_z)
        _assert_close(
            r_fast_z.monitor_outputs[0][1],
            r_slow_z.monitor_outputs[0][1],
            rtol=1e-4,
            atol=1e-4,
            label=f"cpu fastpath {model_name} zero-delay",
        )


def test_fastpath_2step_and_fused_heun_vulkan_parity(gpu_dev, monkeypatch):
    """Verify GPU 2-step CSR + Mode A/B/C monitors + fused Heun parity across backends."""
    feats = ["mean", "std", "min", "max"]
    row_seeds = [101, 202, 303, 404]

    devs_run = [gpu_dev] + (["vulkan:0:ds64"] if gpu_dev == "vulkan:0" else [])
    for dev in devs_run:
        for model_name in ("MontbrioPazoRoxin", "KIonEx"):
            # Case A: ModeA_SkipMid (SubSample istep=10, delayed odd n_steps=125)
            ns_det, grid, x0, dt = _build_fastpath_test_net(
                model_name, delayed=True, stochastic=False
            )
            kw_a = dict(
                monitors=[monitors.SubSample(period=10.0 * dt)],
                initial_states=[x0],
                width=4,
                retain_traces=True,
            )
            monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
            r_vk_a = run_ir_sweep(ns_det, 125, grid, device=dev, **kw_a)
            r_cpu_a = run_ir_sweep(ns_det, 125, grid, device="cpu", **kw_a)
            monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
            r_slow_vk_a = run_ir_sweep(ns_det, 125, grid, device=dev, **kw_a)
            _assert_close(
                r_vk_a.monitor_outputs[0][1],
                r_slow_vk_a.monitor_outputs[0][1],
                rtol=1e-5,
                atol=1e-5,
                label=f"{dev} ModeA vs granular {model_name}",
            )
            _assert_close(
                r_vk_a.monitor_outputs[0][1],
                r_cpu_a.monitor_outputs[0][1],
                rtol=1e-4,
                atol=1e-4,
                label=f"{dev} ModeA vs cpu {model_name}",
            )

            # Case B: ModeB_WinAvg2Step (TemporalAverage + SubSample + features, retain True & False)
            fp_b = ir.FeatureParams(fs=1.0 / (10.0 * dt), bins=8, order=2, has_band=False)
            for retain in (True, False):
                kw_b = dict(
                    monitors=[
                        monitors.TemporalAverage(period=10.0 * dt),
                        monitors.SubSample(period=10.0 * dt),
                    ],
                    initial_states=[x0],
                    width=4,
                    retain_traces=retain,
                    features=feats,
                    feature_monitor_indices=[0],
                    feature_params=fp_b,
                )
                monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
                r_vk_b = run_ir_sweep(ns_det, 125, grid, device=dev, **kw_b)
                r_cpu_b = run_ir_sweep(ns_det, 125, grid, device="cpu", **kw_b)
                monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
                r_slow_vk_b = run_ir_sweep(ns_det, 125, grid, device=dev, **kw_b)
                if retain:
                    for mi in (0, 1):
                        _assert_close(
                            r_vk_b.monitor_outputs[mi][1],
                            r_slow_vk_b.monitor_outputs[mi][1],
                            rtol=1e-5,
                            atol=1e-5,
                            label=f"{dev} ModeB vs granular {model_name} m{mi}",
                        )
                        _assert_close(
                            r_vk_b.monitor_outputs[mi][1],
                            r_cpu_b.monitor_outputs[mi][1],
                            rtol=1e-4,
                            atol=1e-4,
                            label=f"{dev} ModeB vs cpu {model_name} m{mi}",
                        )
                for fn in feats:
                    _assert_close(
                        r_vk_b.features[fn],
                        r_slow_vk_b.features[fn],
                        rtol=1e-5,
                        atol=1e-5,
                        label=f"{dev} ModeB vs granular {model_name} retain={retain} feat={fn}",
                    )
                    _assert_close(
                        r_vk_b.features[fn],
                        r_cpu_b.features[fn],
                        rtol=1e-4,
                        atol=1e-4,
                        label=f"{dev} ModeB vs cpu {model_name} retain={retain} feat={fn}",
                    )

            # Case C: ModeC_Split (Raw + Tavg istep=5, stochastic white & OU, odd n_steps=45)
            for ntau in (0.0, 2.0):
                ns_st, grid_st, x0_st, dt_st = _build_fastpath_test_net(
                    model_name, delayed=True, stochastic=True, ntau=ntau
                )
                kw_c = dict(
                    monitors=[
                        monitors.Raw(),
                        monitors.TemporalAverage(period=5.0 * dt_st),
                    ],
                    initial_states=[x0_st],
                    width=4,
                    rng_mode="philox",
                    row_seeds=row_seeds,
                    retain_traces=True,
                )
                monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
                r_vk_c = run_ir_sweep(ns_st, 45, grid_st, device=dev, **kw_c)
                r_cpu_c = run_ir_sweep(ns_st, 45, grid_st, device="cpu", **kw_c)
                monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
                r_slow_vk_c = run_ir_sweep(ns_st, 45, grid_st, device=dev, **kw_c)
                for mi in (0, 1):
                    _assert_close(
                        r_vk_c.monitor_outputs[mi][1],
                        r_slow_vk_c.monitor_outputs[mi][1],
                        rtol=1e-4,
                        atol=1e-4,
                        label=f"{dev} ModeC vs granular {model_name} ntau={ntau} m{mi}",
                    )
                    _assert_close(
                        r_vk_c.monitor_outputs[mi][1],
                        r_cpu_c.monitor_outputs[mi][1],
                        rtol=1e-4,
                        atol=1e-4,
                        label=f"{dev} ModeC vs cpu {model_name} ntau={ntau} m{mi}",
                    )

            # Case D: Zero-delay 1-step fused (min_idelay == 0, stage=10u)
            for stoch in (False, True):
                ns_z, grid_z, x0_z, dt_z = _build_fastpath_test_net(
                    model_name, delayed=False, stochastic=stoch, ntau=0.0
                )
                kw_z = dict(
                    monitors=[monitors.TemporalAverage(period=10.0 * dt_z)],
                    initial_states=[x0_z],
                    width=4,
                    rng_mode="philox",
                    row_seeds=(row_seeds if stoch else None),
                    retain_traces=True,
                )
                monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
                r_vk_z = run_ir_sweep(ns_z, 45, grid_z, device=dev, **kw_z)
                r_cpu_z = run_ir_sweep(ns_z, 45, grid_z, device="cpu", **kw_z)
                monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
                r_slow_vk_z = run_ir_sweep(ns_z, 45, grid_z, device=dev, **kw_z)
                tol = 1e-4 if stoch else 1e-5
                _assert_close(
                    r_vk_z.monitor_outputs[0][1],
                    r_slow_vk_z.monitor_outputs[0][1],
                    rtol=tol,
                    atol=tol,
                    label=f"{dev} zero-delay vs granular {model_name} stoch={stoch}",
                )
                _assert_close(
                    r_vk_z.monitor_outputs[0][1],
                    r_cpu_z.monitor_outputs[0][1],
                    rtol=1e-4,
                    atol=1e-4,
                    label=f"{dev} zero-delay vs cpu {model_name} stoch={stoch}",
                )


def test_kionex_f32_exp_log_extreme_state_and_overshoot_stability(monkeypatch):
    """Verify stabilized float32 exp/log in KIonEx stays finite under extremes and preserves NaN."""
    m = models.KIonEx()
    m.configure()

    # 1. Direct eval_model_dfun on extreme V (Boltzmann overflow regime), negative
    # concentrations (Na_i <= 0, K_o <= 0, K_i <= 0), and near-equal Nernst ratio
    x_ext = np.array(
        [
            [0.3, 0.3, 0.3, 0.3, 0.3],           # x
            [-2000.0, 2000.0, -58.0, -58.0, -58.0],  # V
            [0.3, -50.0, 0.3, 0.3, 0.3],         # n
            [-3.5, -3.5, 25.0, -150.0, 0.0],     # DKi
            [-11.0, -11.0, -30.0, 0.0, 125.2],   # Kg
        ],
        dtype=np.float32,
    )[:, :, np.newaxis]
    c_ext = np.full((1, 5, 1), 0.05, dtype=np.float32)
    dx_ext = cpp_pkg.eval_model_dfun(m, x_ext, c_ext, local_coupling=0.0)
    assert dx_ext.shape == x_ext.shape
    assert np.all(np.isfinite(dx_ext)), f"Non-finite KIonEx derivative: {dx_ext}"

    # Genuine NaN in node 0 must still propagate NaN while node 1 remains finite
    x_nan = x_ext[:, :2, :].copy()
    x_nan[1, 0, 0] = np.nan
    dx_nan = cpp_pkg.eval_model_dfun(m, x_nan, c_ext[:, :2, :], local_coupling=0.0)
    assert np.isnan(dx_nan[1, 0, 0])
    assert np.all(np.isfinite(dx_nan[:, 1, 0]))

    # 2. Extreme initial-state sweep across CPU, vulkan:0, vulkan:0:ds64
    ns, grid, _, dt = _build_fastpath_test_net("KIonEx", delayed=True, stochastic=False)
    x0_ext = np.empty((5, 4, 1), dtype=np.float32)
    x0_ext[0, :, 0] = 0.2
    x0_ext[1, :, 0] = -1800.0
    x0_ext[2, :, 0] = 0.1
    x0_ext[3, :, 0] = 24.0
    x0_ext[4, :, 0] = -25.0

    devs = ["cpu"]
    for gd in _available_gpu_devices():
        devs.append(gd)
        if gd == "vulkan:0":
            devs.append("vulkan:0:ds64")

    kw = dict(
        monitors=[monitors.TemporalAverage(period=5.0 * dt)],
        initial_states=[x0_ext],
        width=4,
        retain_traces=True,
    )
    monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
    r_slow_ref = run_ir_sweep(ns, 20, grid, device="cpu", **kw)
    assert not np.any(r_slow_ref.had_non_finite)
    assert np.all(np.isfinite(r_slow_ref.monitor_outputs[0][1]))

    monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
    for dev in devs:
        r_dev = run_ir_sweep(ns, 20, grid, device=dev, **kw)
        assert not np.any(r_dev.had_non_finite), f"Extreme KIonEx NaN on {dev}"
        _assert_close(
            r_dev.monitor_outputs[0][1],
            r_slow_ref.monitor_outputs[0][1],
            rtol=1e-4,
            atol=1e-4,
            label=f"extreme KIonEx {dev}",
        )


def test_runtime_dispatch_fastpath_and_granular_fallbacks(monkeypatch):
    """Verify runtime dispatch across CPU widths, Vulkan/auto, fast paths, and granular fallbacks."""
    devs = ["cpu"]
    for gd in _available_gpu_devices():
        devs.append(gd)
        if gd == "vulkan:0":
            devs.append("vulkan:0:ds64")
    if len(devs) > 1:
        devs.append("auto")

    def _run_and_compare(ns, n_steps, grid, *, mons, x0, seed=None, row_seeds=None,
                         rng_mode=None, coupling_schedule=ir.CouplingStageMode.OncePerStep,
                         cpu_widths=(1, 4, 8, 16), rtol=1e-4, atol=1e-4, label=""):
        kw = dict(
            monitors=mons,
            initial_states=[x0],
            seed=seed,
            row_seeds=row_seeds,
            rng_mode=rng_mode,
            coupling_schedule=coupling_schedule,
            retain_traces=True,
        )
        monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
        ref = run_ir_sweep(ns, n_steps, grid, width=4, device="cpu", **kw)
        assert not np.any(ref.had_non_finite)

        monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
        for w in cpu_widths:
            rc = run_ir_sweep(ns, n_steps, grid, width=w, device="cpu", **kw)
            assert rc.device_used == "cpu-openmp"
            assert not np.any(rc.had_non_finite)
            _assert_close(
                rc.monitor_outputs[0][1], ref.monitor_outputs[0][1],
                rtol=rtol, atol=atol, label=f"{label} cpu w={w}",
            )
        for dev in devs[1:]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rg = run_ir_sweep(ns, n_steps, grid, width=4, device=dev, **kw)
            if dev == "auto":
                if has_hardware_gpu_device():
                    assert rg.device_used.startswith(("metal:", "vulkan:", "webgpu:"))
                else:
                    assert rg.device_used == "cpu-openmp"
            else:
                assert rg.device_used == dev.removesuffix(":ds64")
            assert not np.any(rg.had_non_finite)
            _assert_close(
                rg.monitor_outputs[0][1], ref.monitor_outputs[0][1],
                rtol=rtol, atol=atol, label=f"{label} dev={dev}",
            )

    # 1. Delayed 2-step + fused Heun across MPR and KIonEx (width 1,4,8,16 + Vulkan + auto)
    for model_name in ("MontbrioPazoRoxin", "KIonEx"):
        ns_det, grid_det, x0_det, dt_det = _build_fastpath_test_net(
            model_name, delayed=True, stochastic=False
        )
        _run_and_compare(
            ns_det, 17, grid_det,
            mons=[monitors.TemporalAverage(period=4.0 * dt_det)],
            x0=x0_det, label=f"2step+fused {model_name}",
        )

    # 2. Zero-delay 1-step + fused Heun
    for model_name in ("MontbrioPazoRoxin", "KIonEx"):
        ns_z, grid_z, x0_z, dt_z = _build_fastpath_test_net(
            model_name, delayed=False, stochastic=False
        )
        _run_and_compare(
            ns_z, 17, grid_z,
            mons=[monitors.TemporalAverage(period=4.0 * dt_z)],
            x0=x0_z, cpu_widths=(1, 4, 8), label=f"1step+fused {model_name}",
        )

    # 3. 2-step CSR + non-fused model (Generic2dOscillator, min_idelay >= 1)
    m_g2d = models.Generic2dOscillator()
    m_g2d.configure()
    n_nodes = 4
    w_dense = np.array(
        [[0.0, 0.3, 0.1, 0.0], [0.2, 0.0, 0.25, 0.1],
         [0.1, 0.2, 0.0, 0.3], [0.15, 0.0, 0.25, 0.0]],
        dtype=np.float32,
    )
    l_dense = np.array(
        [[0.0, 0.6, 0.9, 0.0], [0.6, 0.0, 1.2, 0.6],
         [0.9, 1.2, 0.0, 1.5], [0.6, 0.0, 1.5, 0.0]],
        dtype=np.float32,
    )
    dt_g2d = 0.05
    sn_g2d = Subnetwork(
        name="g2d", model=m_g2d, scheme=integrators.HeunDeterministic(dt=dt_g2d),
        nnodes=n_nodes,
    )
    sn_g2d.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=_csr(w_dense), lengths=_csr(l_dense),
            cfun=mosaic_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
            scale=1.0, cv=3.0, dt=dt_g2d,
        )
    ]
    sn_g2d.configure()
    ns_g2d = NetworkSet(subnets=[sn_g2d], projections=[])
    ns_g2d.configure()
    x0_g2d = _interior_state_for_model(m_g2d, n_nodes=n_nodes).astype(np.float32)
    _run_and_compare(
        ns_g2d, 17, {"g2d.a": [-2.1, -2.0, -1.9, -1.8]},
        mons=[monitors.TemporalAverage(period=4.0 * dt_g2d)],
        x0=x0_g2d, cpu_widths=(1, 4, 8), label="2step+nonfused Generic2dOscillator",
    )

    # 4. Granular fallbacks on delayed MPR:
    # PerStage, Euler, RK4, Multiplicative noise, NumPyMT19937, PreSigmoidal
    ns_base, grid_base, x0_base, dt_base = _build_fastpath_test_net(
        "MontbrioPazoRoxin", delayed=True, stochastic=False
    )
    _run_and_compare(
        ns_base, 12, grid_base,
        mons=[monitors.Raw()], x0=x0_base,
        coupling_schedule=ir.CouplingStageMode.PerStage,
        cpu_widths=(4,), label="fallback PerStage",
    )
    for integ_cls in (
        integrators.EulerDeterministic,
        integrators.RungeKutta4thOrderDeterministic,
    ):
        sn_i = Subnetwork(
            name="net", model=models.MontbrioPazoRoxin(),
            scheme=integ_cls(dt=0.02), nnodes=n_nodes,
        )
        sn_i.projections = [
            IntraProjection(
                source_cvar=np.array([0], dtype=np.int_),
                target_cvar=np.array([0], dtype=np.int_),
                weights=_csr(w_dense), lengths=_csr(l_dense),
                cfun=mosaic_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
                scale=1.0, cv=3.0, dt=0.02,
            )
        ]
        sn_i.configure()
        ns_i = NetworkSet(subnets=[sn_i], projections=[])
        ns_i.configure()
        _run_and_compare(
            ns_i, 12, {"net.I": [-0.2, 0.0, 0.2, 0.4]},
            mons=[monitors.Raw()], x0=x0_base, cpu_widths=(4,),
            label=f"fallback {integ_cls.__name__}",
        )

    # Multiplicative noise + NumPyMT19937 fallbacks
    ns_mt, grid_mt, x0_mt, dt_mt = _build_fastpath_test_net(
        "MontbrioPazoRoxin", delayed=True, stochastic=True, ntau=0.0
    )
    _run_and_compare(
        ns_mt, 12, grid_mt,
        mons=[monitors.Raw()], x0=x0_mt,
        rng_mode="numpy", row_seeds=[11, 22, 33, 44],
        cpu_widths=(4,), rtol=5e-4, atol=2e-4, label="fallback NumPyMT19937",
    )
    sn_mul = Subnetwork(
        name="net", model=models.MontbrioPazoRoxin(),
        scheme=integrators.HeunStochastic(
            dt=0.02,
            noise=noise.Multiplicative(
                nsig=np.array([0.005, 0.005]),
                b=LinearEq(parameters={"a": 0.1, "b": 1.0}),
                noise_seed=7,
            ),
        ),
        nnodes=n_nodes,
    )
    sn_mul.configure()
    ns_mul = NetworkSet(subnets=[sn_mul], projections=[])
    ns_mul.configure()
    _run_and_compare(
        ns_mul, 12, {"net.I": [-0.2, 0.0, 0.2, 0.4]},
        mons=[monitors.Raw()], x0=x0_base, rng_mode="philox",
        row_seeds=[11, 22, 33, 44], cpu_widths=(4,), rtol=5e-4, atol=2e-4,
        label="fallback Multiplicative",
    )

    # PreSigmoidal, DelayInterp.Linear, and AfferentCoupling monitor fallbacks via IR specs
    for fb_kind in ("PreSigmoidal", "DelayInterpLinear", "AfferentMonitor"):
        ns_ir = ir.NetworkSpec(coupling_schedule=ir.CouplingStageMode.OncePerStep)
        reg = {mi.name: mi for mi in ir.list_models()}
        m_mpr = models.MontbrioPazoRoxin()
        m_mpr.configure()
        sn_ir = ir.SubnetSpec(
            name="mpr", model_name="MontbrioPazoRoxin", n_nodes=3, n_modes=1,
            dt=0.05, integrator=ir.IntegratorKind.Heun,
            params=_pack_model_params(m_mpr, 3, reg["MontbrioPazoRoxin"]).ravel().tolist(),
        )
        pr_ir = ir.ProjectionSpec(
            name="p", src_subnet=0, tgt_subnet=0,
            indptr=[0, 2, 4, 6], indices=[1, 2, 0, 2, 0, 1],
            weights=[0.2, 0.1, 0.15, 0.2, 0.1, 0.25],
            idelays=[2, 3, 2, 4, 3, 2],
            lengths=[0.2, 0.3, 0.2, 0.4, 0.3, 0.2],
            cv=2.0,
            delay_interp=(
                ir.DelayInterp.Linear if fb_kind == "DelayInterpLinear"
                else ir.DelayInterp.Nearest
            ),
            coupling_kind=(
                ir.CouplingKind.PreSigmoidalMosaicDynamic if fb_kind == "PreSigmoidal"
                else ir.CouplingKind.Linear
            ),
            coupling_params=(
                [0.5, 1.0, 2.0, 1.0, 0.0, 1.0] if fb_kind == "PreSigmoidal"
                else [0.15, 0.0]
            ),
            channels=[
                ir.ChannelSpec(
                    src_cvars=([0, 1] if fb_kind == "PreSigmoidal" else [0]),
                    tgt_cvar=0, target_scale=1.0,
                )
            ],
        )
        ns_ir.subnets = [sn_ir]
        ns_ir.projections = [pr_ir]
        net_fb = ir.compile_network(ns_ir)
        ms_fb = (
            ir.MonitorSpec(kind=ir.MonitorKind.AfferentCoupling,
                           scope=ir.MonitorScope.Local, subnet_idx=0, period=0.05)
            if fb_kind == "AfferentMonitor"
            else ir.MonitorSpec(kind=ir.MonitorKind.Raw,
                                scope=ir.MonitorScope.Local, subnet_idx=0, period=0.05)
        )
        plan_fb = ir.plan_monitors(net_fb, [ms_fb])
        ov_fb = ir.SweepOverrideSpec(
            target=ir.OverrideTarget.SubnetParam, index=0, param_idx=4,
            values=[-0.2, 0.0, 0.2, 0.4],
        )
        x0_fb = [0.25, 0.3, 0.2, -0.8, -0.7, -0.9]
        monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
        r_ref = ir.SweepRunner(
            net_fb, plan_fb,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=10,
                           initial_states=[x0_fb], overrides=[ov_fb], device="cpu"),
        ).run()
        monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)
        for dev in devs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r_dev = ir.SweepRunner(
                    net_fb, plan_fb,
                    ir.SweepConfig(n_sweep=4, width=4, n_steps=10,
                                   initial_states=[x0_fb], overrides=[ov_fb],
                                   device=dev),
                ).run()
            assert not np.any(r_dev.had_non_finite)
            _assert_close(
                r_dev.monitor_outputs[0][1], r_ref.monitor_outputs[0][1],
                rtol=5e-4, atol=2e-4, label=f"{fb_kind} {dev}",
            )


def test_vulkan_sbi_hybrid_features_windows_and_spatial_reduction(gpu_dev):
    """Verify GPU sim + hybrid host compute_batch_features_nd parity for SBI features."""
    ns = _make_mpr_net(n_nodes=4, dt=0.05)
    vals = np.linspace(-0.2, 0.3, 6, dtype=np.float32)
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]

    # 1. SBI-only Tier-2 features (fc_tril, peaks_count, stft_tokens, welch_psd)
    fp_sbi = ir.FeatureParams(
        fs=20.0,
        stft_win_samples=8,
        stft_hop_samples=4,
        stft_f_max_hz=10.0,
        welch_nperseg=16,
        welch_noverlap=8,
        welch_log=True,
    )
    sbi_feats = ["mean", "fc_tril", "n_peaks", "stft_tokens", "welch_psd"]
    r_cpu = run_ir_sweep(
        ns, 32, {"mpr.I": vals}, monitors=mons, width=4, retain_traces=False,
        features=sbi_feats, feature_params=fp_sbi, feature_monitor_indices=[0],
        device="cpu",
    )
    r_vk = run_ir_sweep(
        ns, 32, {"mpr.I": vals}, monitors=mons, width=4, retain_traces=False,
        features=sbi_feats, feature_params=fp_sbi, feature_monitor_indices=[0],
        device=gpu_dev,
    )
    dev_pfx = _gpu_device_used_prefix(gpu_dev)
    assert r_vk.device_used.startswith(dev_pfx)
    for fn in sbi_feats:
        _assert_close(r_vk.features[fn], r_cpu.features[fn], rtol=2e-3, atol=2e-4, label=f"sbi_hybrid[{fn}]")

    # 2. Multi-window + burn_in_ms + ROI spatial reduction (routes all features cleanly to host ND)
    fp_win = ir.FeatureParams(
        fs=20.0,
        burn_in_ms=0.2,
        windows_ms=[(0.2, 0.8), (0.8, 1.6)],
        spatial_reduction=ir.SpatialReduction.RoiSubset,
        roi_indices=[0, 2],
    )
    win_feats = ["mean", "std", "fc_summary"]
    rw_cpu = run_ir_sweep(
        ns, 32, {"mpr.I": vals}, monitors=mons, width=4, retain_traces=False,
        features=win_feats, feature_params=fp_win, feature_monitor_indices=[0],
        device="cpu",
    )
    rw_vk = run_ir_sweep(
        ns, 32, {"mpr.I": vals}, monitors=mons, width=4, retain_traces=False,
        features=win_feats, feature_params=fp_win, feature_monitor_indices=[0],
        device=gpu_dev,
    )
    assert rw_vk.device_used.startswith(dev_pfx)
    for fn in win_feats:
        _assert_close(rw_vk.features[fn], rw_cpu.features[fn], rtol=2e-3, atol=2e-4, label=f"sbi_win_roi[{fn}]")


def test_vulkan_per_lane_noise_overrides_parity_and_cpu_fastpath(gpu_dev, monkeypatch):
    """Verify SubnetNsig, SubnetNoiseScale, and MonitorObsNoiseScale match CPU on GPU."""
    for ntau in (0.0, 0.25):
        sn = ir.SubnetSpec(
            name="mpr",
            model_name="MontbrioPazoRoxin",
            n_nodes=3,
            n_modes=1,
            dt=0.05,
            integrator=ir.IntegratorKind.HeunStochastic,
            params=np.tile(
                np.array([1.0, -5.0, 1.0, 15.0, 0.0, 1.0, 0.0], dtype=np.float32), 3
            ).tolist(),
            noise=ir.NoiseSpec(
                kind=ir.NoiseKind.Additive,
                rng_kind=ir.RngKind.Philox4x32,
                ntau=ntau,
                nsig=[1e-3] * (2 * 3),
            ),
        )
        net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        mon_proj = ir.MonitorSpec(
            kind=ir.MonitorKind.Projection,
            scope=ir.MonitorScope.Local,
            subnet_idx=0,
            period=0.1,
            voi_indices=[0],
            gain=[1.0, 0.5, -0.25, -0.3, 0.8, 0.4],
            n_sensors=2,
            obsnoise=ir.NoiseSpec(
                kind=ir.NoiseKind.Additive,
                rng_kind=ir.RngKind.Philox4x32,
                nsig=[2e-3],
            ),
        )
        plan = ir.plan_monitors(
            net,
            [
                ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Local, subnet_idx=0, period=0.05),
                mon_proj,
            ],
        )
        x0 = [[0.2, 0.25, 0.3, -1.0, -1.1, -0.9]]

        cases = [
            ("SubnetNoiseScale", [ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetNoiseScale, index=0, param_idx=-1, values=[0.0, 0.5, 1.5, 3.0])]),
            ("SubnetNsig_all", [ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetNsig, index=0, param_idx=-1, values=[0.0, 2e-4, 1e-3, 4e-3])]),
            ("SubnetNsig_sv_nd", [ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetNsig, index=0, param_idx=1, node_idx=1, values=[1e-4, 5e-4, 2e-3, 5e-3])]),
            ("MonitorObsNoiseScale", [ir.SweepOverrideSpec(target=ir.OverrideTarget.MonitorObsNoiseScale, index=1, param_idx=-1, values=[0.0, 0.5, 2.0, 4.0])]),
            (
                "Combined_all_three",
                [
                    ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetNsig, index=0, param_idx=0, values=[1e-4, 5e-4, 1e-3, 2e-3]),
                    ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetNoiseScale, index=0, param_idx=-1, values=[0.5, 1.0, 1.5, 2.0]),
                    ir.SweepOverrideSpec(target=ir.OverrideTarget.MonitorObsNoiseScale, index=1, param_idx=-1, values=[0.25, 1.0, 2.0, 3.0]),
                ],
            ),
        ]
        for label, ovs in cases:
            monkeypatch.setenv("TVB_SWEEP_DISABLE_FASTPATH", "1")
            r_ref = ir.SweepRunner(
                net, plan,
                ir.SweepConfig(n_sweep=4, width=4, n_steps=12, initial_states=x0, overrides=ovs, seed=42, has_seed=True, device="cpu"),
            ).run()
            monkeypatch.delenv("TVB_SWEEP_DISABLE_FASTPATH", raising=False)

            r_cpu = ir.SweepRunner(
                net, plan,
                ir.SweepConfig(n_sweep=4, width=4, n_steps=12, initial_states=x0, overrides=ovs, seed=42, has_seed=True, device="cpu"),
            ).run()
            _assert_close(r_cpu.monitor_outputs[0][1], r_ref.monitor_outputs[0][1], rtol=1e-4, atol=1e-4, label=f"cpu_fp {label} ntau={ntau}")
            _assert_close(r_cpu.monitor_outputs[1][1], r_ref.monitor_outputs[1][1], rtol=1e-4, atol=1e-4, label=f"cpu_fp_proj {label} ntau={ntau}")

            devs_run = [gpu_dev] + (["vulkan:0:ds64"] if gpu_dev == "vulkan:0" else [])
            dev_pfx = _gpu_device_used_prefix(gpu_dev)
            for dev in devs_run:
                r_vk = ir.SweepRunner(
                    net, plan,
                    ir.SweepConfig(n_sweep=4, width=4, n_steps=12, initial_states=x0, overrides=ovs, seed=42, has_seed=True, device=dev),
                ).run()
                assert r_vk.device_used.startswith(dev_pfx)
                _assert_close(r_vk.monitor_outputs[0][1], r_ref.monitor_outputs[0][1], rtol=5e-4, atol=2e-4, label=f"{dev} raw {label} ntau={ntau}")
                _assert_close(r_vk.monitor_outputs[1][1], r_ref.monitor_outputs[1][1], rtol=5e-4, atol=2e-4, label=f"{dev} proj {label} ntau={ntau}")


def test_vulkan_sbi_monte_carlo_device_chunking_and_multi_batch_single_pass(gpu_dev):
    """Verify SBI sample_prior_predictive & sbi_train_online on GPU, chunking, and single-pass multi-batch."""
    from tvb.inference import BoxUniform, FeaturePipeline, sample_prior_predictive, sbi_train_online
    from tvb.simulator.backend.cpp import _cpp

    ns = _make_mpr_net(n_nodes=4, dt=0.05)
    # Give heterogeneous per-node eta so pairwise FC is well-conditioned (non-degenerate)
    ns.subnets[0].model.eta = np.array([-5.0, -4.2, -5.8, -3.5], dtype=np.float64)
    prior = BoxUniform(low=[-0.3, 0.05], high=[0.3, 0.25], names=["mpr.I", "coupling.a"])
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]

    fpipe = FeaturePipeline(
        ["mean", "std", "fc_summary", "spectrum_auc"],
        burn_in_ms=0.1,
        feature_params={"fs": 20.0, "has_band": True, "lo": 1.0, "hi": 5.0},
    )

    bank_cpu = sample_prior_predictive(
        ns, prior, feature_pipeline=fpipe, n_sims=12, chunk_size=6,
        seed=7, noise_seed=19, backend="cpp", n_steps=32, monitors=mons,
        device="cpu",
    )
    bank_vk = sample_prior_predictive(
        ns, prior, feature_pipeline=fpipe, n_sims=12, chunk_size=0,
        seed=7, noise_seed=19, backend="cpp", n_steps=32, monitors=mons,
        device=gpu_dev,
    )
    assert bank_cpu.theta.shape == (12, 2)
    assert bank_vk.theta.shape == (12, 2)
    np.testing.assert_allclose(bank_vk.theta, bank_cpu.theta, rtol=0, atol=0)
    _assert_close(bank_vk.features, bank_cpu.features, rtol=2e-3, atol=2e-4, label="sbi_bank_vk")

    # Direct C++ MonteCarloConfig check:
    # (a) Multi-SpecBatch (2 distinct FeatureParams on same monitor => single-pass multi-batch)
    # (b) GPU default chunk_size=0 runs 160 sims in 1 chunk and reports device_used
    from tvb.inference.features_pipeline import compile_simulator_for_mc
    c_net, ov_tgts, _, sim_cfg = compile_simulator_for_mc(
        ns, list(prior.names), fpipe, n_steps=32, monitors=mons,
    )
    fp_a = ir.FeatureParams(fs=20.0, burn_in_ms=0.1, has_band=True, lo=1.0, hi=5.0)
    fp_b = ir.FeatureParams(
        fs=20.0, burn_in_ms=0.4, windows_ms=[(0.4, 1.0), (1.0, 1.6)],
        spatial_reduction=ir.SpatialReduction.RoiSubset, roi_indices=[0, 2],
    )
    spec_a = _cpp.infer.McFeatureSpec(monitor_idx=0, feature_names=["mean", "spectrum_auc"], feature_params=fp_a)
    spec_b = _cpp.infer.McFeatureSpec(monitor_idx=0, feature_names=["std", "fc_summary"], feature_params=fp_b)
    mc_cfg_cpu = _cpp.infer.MonteCarloConfig(
        n_sims=12, chunk_size=6, n_steps=32, master_seed=7, noise_seed=19,
        initial_states=sim_cfg.get("initial_states"), device="cpu",
    )
    mc_cfg_multi_vk = _cpp.infer.MonteCarloConfig(
        n_sims=12, chunk_size=0, n_steps=32, master_seed=7, noise_seed=19,
        initial_states=sim_cfg.get("initial_states"), device=gpu_dev,
    )
    res_multi_cpu = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_a, spec_b], cfg=mc_cfg_cpu,
    )
    res_multi_vk = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_a, spec_b], cfg=mc_cfg_multi_vk,
    )
    # Cross-check single-pass multi-batch against running spec_a and spec_b separately on CPU
    res_a = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_a], cfg=mc_cfg_cpu,
    )
    res_b = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_b], cfg=mc_cfg_cpu,
    )
    ref_concat = np.concatenate([res_a.features, res_b.features], axis=1)
    np.testing.assert_allclose(res_multi_cpu.features, ref_concat, rtol=1e-6, atol=1e-6)
    dev_pfx = _gpu_device_used_prefix(gpu_dev)
    _assert_close(res_multi_vk.features, ref_concat, rtol=2e-3, atol=2e-4, label="sbi_multi_batch_single_pass_vk")
    assert res_multi_vk.device_used.startswith(dev_pfx)

    mc_cfg_vk = _cpp.infer.MonteCarloConfig(
        n_sims=160, chunk_size=0, n_steps=16, master_seed=7, noise_seed=19,
        initial_states=sim_cfg.get("initial_states"), device=gpu_dev,
    )
    mc_res_vk = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_a], cfg=mc_cfg_vk,
    )
    assert mc_res_vk.device_used.startswith(dev_pfx)
    assert mc_res_vk.gpu_batch_size > 0
    assert mc_res_vk.n_chunks == 1  # GPU default chunk_size (<=2048) coalesces 160 sims into 1 chunk!
    assert mc_res_vk.warn_gpu_available is False

    # End-to-end sbi_train_online on GPU
    post, bank_online = sbi_train_online(
        ns, prior, feature_pipeline=fpipe, n_sims=16, chunk_size=0,
        estimator="MDN", estimator_kwargs={"n_components": 2, "hidden_dims": [16]},
        train_kwargs={"max_epochs": 5, "batch_size": 8},
        seed=11, noise_seed=23, backend="cpp", return_bank=True,
        n_steps=20, monitors=mons, device=gpu_dev,
    )
    assert bank_online.n_valid > 0
    assert post is not None


def test_vulkan_sbi_review_regressions(gpu_dev, monkeypatch):
    """Regression suite for /code-review-excellence findings:
    - Multi-SpecBatch single-pass with voi_indices=[0] on 2-VOI monitor for
      welch_psd, spectral_coherence, band_coherence, psd_raw, stft_tokens.
    - Noise overrides with base rng_kind=None promotion and NumPyMT19937.
    - TVB_SWEEP_DEVICE=vulkan:0 GPU default chunk_size coalescing.
    - MonteCarloConfig.device None round-trip & backend='numpy' device validation.
    """
    from tvb.inference import BoxUniform, FeaturePipeline, sample_prior_predictive
    from tvb.inference.features_pipeline import compile_simulator_for_mc
    from tvb.simulator.backend.cpp import _cpp

    # 1. MonteCarloConfig.device None round-trip & numpy backend validation
    mc_default = _cpp.infer.MonteCarloConfig()
    assert mc_default.device is None
    mc_default.device = gpu_dev
    assert mc_default.device == gpu_dev
    mc_default.device = None
    assert mc_default.device is None

    ns = _make_mpr_net(n_nodes=4, dt=0.05)
    ns.subnets[0].model.eta = np.array([-5.0, -4.2, -5.8, -3.5], dtype=np.float64)
    prior = BoxUniform(low=[-0.3, 0.05], high=[0.3, 0.25], names=["mpr.I", "coupling.a"])
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]
    fpipe = FeaturePipeline(["mean", "std"])
    with pytest.raises(ValueError, match="C\\+\\+ backend"):
        sample_prior_predictive(
            ns, prior, feature_pipeline=fpipe, n_sims=4, backend="numpy",
            n_steps=8, monitors=mons, device=gpu_dev,
        )

    # 2. Multi-SpecBatch single-pass with voi_indices=[0] on 2-VOI monitor
    c_net, ov_tgts, _, sim_cfg = compile_simulator_for_mc(
        ns, list(prior.names), fpipe, n_steps=32, monitors=mons,
    )
    fp_welch = ir.FeatureParams(
        fs=20.0, welch_nperseg=16, welch_noverlap=8, has_band=True, lo=1.0, hi=5.0,
    )
    fp_stft = ir.FeatureParams(
        fs=20.0, stft_win_samples=8, stft_hop_samples=4, stft_f_max_hz=10.0,
    )
    spec_1 = _cpp.infer.McFeatureSpec(
        monitor_idx=0, voi_indices=[0],
        feature_names=["psd_raw", "welch_psd", "spectral_coherence", "band_coherence"],
        feature_params=fp_welch,
    )
    spec_2 = _cpp.infer.McFeatureSpec(
        monitor_idx=0, voi_indices=[0],
        feature_names=["stft_tokens", "mean"],
        feature_params=fp_stft,
    )
    cfg_cpu = _cpp.infer.MonteCarloConfig(
        n_sims=10, chunk_size=10, n_steps=32, master_seed=5, noise_seed=13,
        initial_states=sim_cfg.get("initial_states"), device="cpu",
    )
    cfg_vk = _cpp.infer.MonteCarloConfig(
        n_sims=10, chunk_size=10, n_steps=32, master_seed=5, noise_seed=13,
        initial_states=sim_cfg.get("initial_states"), device=gpu_dev,
    )
    r_m_cpu = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_1, spec_2], cfg=cfg_cpu,
    )
    r_m_vk = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_1, spec_2], cfg=cfg_vk,
    )
    r_1 = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_1], cfg=cfg_cpu,
    )
    r_2 = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_2], cfg=cfg_cpu,
    )
    ref = np.concatenate([r_1.features, r_2.features], axis=1)
    assert np.all(np.isfinite(r_m_cpu.features))
    np.testing.assert_allclose(r_m_cpu.features, ref, rtol=1e-6, atol=1e-6)
    _assert_close(r_m_vk.features, ref, rtol=2e-3, atol=2e-4, label="multi_batch_voi_subset_vk")

    # 3. TVB_SWEEP_DEVICE=<gpu_dev> coalesces default chunk_size=0 into 1 GPU chunk
    dev_pfx = _gpu_device_used_prefix(gpu_dev)
    monkeypatch.setenv("TVB_SWEEP_DEVICE", gpu_dev)
    cfg_env = _cpp.infer.MonteCarloConfig(
        n_sims=160, chunk_size=0, n_steps=12, master_seed=5, noise_seed=13,
        initial_states=sim_cfg.get("initial_states"),
    )
    r_env = _cpp.infer.run_monte_carlo(
        c_net, sim_cfg["monitor_plan"], prior.to_cpp(), ov_tgts, [spec_2], cfg=cfg_env,
    )
    monkeypatch.delenv("TVB_SWEEP_DEVICE", raising=False)
    assert r_env.device_used.startswith(dev_pfx)
    assert r_env.n_chunks == 1

    # 4. Noise overrides with base rng_kind=None (Philox promotion) AND NumPyMT19937
    for rng_k in (ir.RngKind.Disabled, ir.RngKind.NumPyMT19937):
        sn = ir.SubnetSpec(
            name="mpr", model_name="MontbrioPazoRoxin", n_nodes=2, n_modes=1, dt=0.05,
            integrator=ir.IntegratorKind.HeunStochastic,
            params=np.tile(np.array([1.0, -5.0, 1.0, 15.0, 0.0, 1.0, 0.0], dtype=np.float32), 2).tolist(),
            noise=ir.NoiseSpec(kind=ir.NoiseKind.Additive, rng_kind=rng_k, nsig=[1e-3] * 4),
        )
        net_n = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        mon_p = ir.MonitorSpec(
            kind=ir.MonitorKind.Projection, scope=ir.MonitorScope.Local, subnet_idx=0,
            period=0.1, voi_indices=[0], gain=[1.0, -0.5, 0.3, 0.8], n_sensors=2,
            obsnoise=ir.NoiseSpec(kind=ir.NoiseKind.Additive, rng_kind=rng_k, nsig=[2e-3]),
        )
        plan_n = ir.plan_monitors(
            net_n,
            [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Local, subnet_idx=0, period=0.05), mon_p],
        )
        ovs_n = [
            ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetNoiseScale, index=0, param_idx=-1, values=[0.5, 1.5, 2.5, 0.0]),
            ir.SweepOverrideSpec(target=ir.OverrideTarget.MonitorObsNoiseScale, index=1, param_idx=-1, values=[0.5, 2.0, 0.0, 1.5]),
        ]
        x0_n = [[0.2, 0.3, -1.0, -0.8]]
        rc_n = ir.SweepRunner(
            net_n, plan_n,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=10, initial_states=x0_n, overrides=ovs_n, seed=17, has_seed=True, device="cpu"),
        ).run()
        rv_n = ir.SweepRunner(
            net_n, plan_n,
            ir.SweepConfig(n_sweep=4, width=4, n_steps=10, initial_states=x0_n, overrides=ovs_n, seed=17, has_seed=True, device=gpu_dev),
        ).run()
        assert rv_n.device_used.startswith(dev_pfx)
        _assert_close(rv_n.monitor_outputs[0][1], rc_n.monitor_outputs[0][1], rtol=5e-4, atol=2e-4, label=f"rng={rng_k} raw")
        _assert_close(rv_n.monitor_outputs[1][1], rc_n.monitor_outputs[1][1], rtol=5e-4, atol=2e-4, label=f"rng={rng_k} proj")


def test_gpu_multi_chunk_4096_dispatches_and_ring_wraparound(gpu_dev):
    """Verify >4096 dispatches across >1 chunk boundaries and multi-wrap delay ring parity."""
    ns = _make_mpr_net(n_nodes=3, dt=0.05, stochastic=False, J=5.0)
    # Increase tract lengths so max idelay = 12 (H_cap = 16 -> wraps >150x over 2500 steps).
    ns.subnets[0].projections[0].lengths = _csr(
        np.array(
            [[0.0, 0.25, 0.60], [0.40, 0.0, 0.30], [0.55, 0.45, 0.0]],
            dtype=np.float32,
        )
    )
    ns.subnets[0].configure()
    ns.configure()

    x0 = np.array([[[0.25], [0.35], [0.20]], [[-0.6], [-0.4], [-0.8]]], dtype=np.float32)
    grid = {"mpr.I": [-0.1, 0.0, 0.15, 0.3]}
    feats = ["mean", "std", "skewness", "kurtosis"]
    fp = ir.FeatureParams(fs=4.0, bins=8, order=2, has_band=False)

    # PerStage emits ~10+ dispatches/step (>25,000 total dispatches across >6 chunks,
    # crossing both kMaxCmdsPerChunk=4096 and kChunkSteps=512 boundaries).
    kw = dict(
        monitors=[
            monitors.TemporalAverage(period=0.25),
            monitors.SubSample(period=0.5),
        ],
        initial_states=[x0],
        width=4,
        retain_traces=True,
        features=feats,
        feature_monitor_indices=[0],
        feature_params=fp,
        coupling_schedule=ir.CouplingStageMode.PerStage,
    )
    r_cpu = run_ir_sweep(ns, 2500, grid, device="cpu", **kw)
    r_gpu = run_ir_sweep(ns, 2500, grid, device=gpu_dev, **kw)

    assert r_gpu.device_used == gpu_dev
    assert not np.any(r_gpu.had_non_finite)
    assert r_gpu.monitor_outputs[0][1].shape[1] == 500
    assert r_gpu.monitor_outputs[1][1].shape[1] == 250
    for mi in (0, 1):
        _assert_close(
            r_gpu.monitor_outputs[mi][1],
            r_cpu.monitor_outputs[mi][1],
            rtol=1e-3,
            atol=2e-4,
            label=f"{gpu_dev} multi_chunk_4096 mon[{mi}]",
        )
    for fn in feats:
        _assert_close(
            r_gpu.features[fn],
            r_cpu.features[fn],
            rtol=2e-3,
            atol=2e-4,
            label=f"{gpu_dev} multi_chunk_4096 feat={fn}",
        )


def test_gpu_extreme_nan_inf_lane_isolation(gpu_dev):
    """Verify singular 0/0 & extreme Inf lanes set had_non_finite ONLY on bad lanes."""
    ns = _make_mpr_net(n_nodes=3, dt=0.05, stochastic=False, J=5.0)
    net_spec, mon_specs = ir_adapters.lower_mosaic_network(
        ns,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=0.2)],
    )
    net = ir.compile_network(net_spec)
    plan = ir.plan_monitors(net, mon_specs)

    # Lane 0, 2, 4: valid tau; Lane 1: tau=0.0 (1/0 & Inf-Inf NaN); Lane 3: tau=1e-38 (overflow Inf/NaN).
    ov = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam,
        index=0,
        param_idx=0,
        values=[1.0, 0.0, 1.2, 1e-38, 0.9],
    )
    x0 = [[0.3, 0.4, 0.25, -0.5, -0.4, -0.6]]
    feats = ["mean", "std", "min", "max", "skewness", "kurtosis", "median", "spectrum_auc"]
    fp = ir.FeatureParams(fs=5.0, bins=8, order=2, has_band=False)

    def _cfg(dev):
        return ir.SweepConfig(
            n_sweep=5,
            width=4,
            n_steps=20,
            retain_traces=True,
            feature_names=feats,
            feature_monitor_indices=[1],
            feature_params=fp,
            overrides=[ov],
            initial_states=x0,
            device=dev,
        )

    r_cpu = ir.SweepRunner(net, plan, _cfg("cpu")).run()
    r_gpu = ir.SweepRunner(net, plan, _cfg(gpu_dev)).run()

    assert list(r_cpu.had_non_finite) == [False, True, False, True, False]
    assert np.array_equal(r_gpu.had_non_finite, r_cpu.had_non_finite)

    good_lanes = (0, 2, 4)
    bad_lanes = (1, 3)
    for mi in range(len(r_cpu.monitor_outputs)):
        tr_c = r_cpu.monitor_outputs[mi][1]
        tr_g = r_gpu.monitor_outputs[mi][1]
        for gl in good_lanes:
            assert np.all(np.isfinite(tr_g[gl]))
            _assert_close(
                tr_g[gl],
                tr_c[gl],
                rtol=5e-4,
                atol=2e-4,
                label=f"{gpu_dev} nan_iso mon[{mi}] lane={gl}",
            )
        for bl in bad_lanes:
            assert not np.all(np.isfinite(tr_g[bl]))

    for fn in feats:
        fc = r_cpu.features[fn]
        fg = r_gpu.features[fn]
        for gl in good_lanes:
            assert np.all(np.isfinite(fg[gl]))
            _assert_close(
                fg[gl],
                fc[gl],
                rtol=2e-3,
                atol=2e-4,
                label=f"{gpu_dev} nan_iso feat={fn} lane={gl}",
            )
        for bl in bad_lanes:
            assert np.all(np.isnan(fg[bl]))


def test_gpu_multi_sweep_buffer_growth_and_reuse_contamination(gpu_dev):
    """Sequentially run B=4 -> B=64 (with blowup lanes) -> B=8 and verify zero arena bleed."""
    ns = _make_mpr_net(n_nodes=3, dt=0.05, stochastic=False, J=5.0)
    x0 = np.array([[[0.25], [0.35], [0.20]], [[-0.6], [-0.4], [-0.8]]], dtype=np.float32)

    # 1. Initial small batch B=4
    fp1 = ir.FeatureParams(fs=10.0, bins=8, order=2, has_band=False)
    kw1 = dict(
        monitors=[monitors.TemporalAverage(period=0.1)],
        initial_states=[x0],
        width=4,
        retain_traces=True,
        features=["mean", "std", "min", "max"],
        feature_monitor_indices=[0],
        feature_params=fp1,
    )
    grid1 = {"mpr.I": [-0.2, 0.0, 0.2, 0.4]}
    r1_cpu = run_ir_sweep(ns, 24, grid1, device="cpu", **kw1)
    r1_gpu = run_ir_sweep(ns, 24, grid1, device=gpu_dev, **kw1)
    assert not np.any(r1_gpu.had_non_finite)
    _assert_close(r1_gpu.monitor_outputs[0][1], r1_cpu.monitor_outputs[0][1], label=f"{gpu_dev} reuse B=4")

    # 2. Buffer growth B=64 (different width=8, n_steps=48, plus singular tau=0.0 lanes poisoning arenas)
    net_spec2, mon_specs2 = ir_adapters.lower_mosaic_network(
        ns, monitors=[monitors.TemporalAverage(period=0.1)]
    )
    net2 = ir.compile_network(net_spec2)
    plan2 = ir.plan_monitors(net2, mon_specs2)
    tau_vals = np.linspace(0.8, 1.6, 64, dtype=np.float32)
    tau_vals[[1, 9, 17, 33, 55]] = 0.0
    ov2 = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=tau_vals.tolist()
    )
    feats2 = ["mean", "std", "skewness", "kurtosis"]
    cfg2_args = dict(
        n_sweep=64,
        width=8,
        n_steps=48,
        retain_traces=True,
        feature_names=feats2,
        feature_monitor_indices=[0],
        feature_params=fp1,
        overrides=[ov2],
        initial_states=[x0.ravel().tolist()],
    )
    r2_cpu = ir.SweepRunner(net2, plan2, ir.SweepConfig(device="cpu", **cfg2_args)).run()
    r2_gpu = ir.SweepRunner(net2, plan2, ir.SweepConfig(device=gpu_dev, **cfg2_args)).run()
    assert np.array_equal(r2_gpu.had_non_finite, r2_cpu.had_non_finite)
    good2 = ~r2_cpu.had_non_finite
    _assert_close(
        r2_gpu.monitor_outputs[0][1][good2],
        r2_cpu.monitor_outputs[0][1][good2],
        label=f"{gpu_dev} reuse B=64 traces",
    )
    for fn in feats2:
        _assert_close(r2_gpu.features[fn][good2], r2_cpu.features[fn][good2], label=f"{gpu_dev} reuse B=64 {fn}")

    # 3. Buffer shrink/reuse B=8 (clean network, different step count & all-clean params)
    ns3 = _make_mpr_net(n_nodes=4, dt=0.05, stochastic=False, J=6.0)
    x0_3 = np.array(
        [[[0.2], [0.3], [0.25], [0.35]], [[-0.7], [-0.5], [-0.6], [-0.4]]],
        dtype=np.float32,
    )
    feats3 = ["mean", "std", "min", "max", "skewness", "kurtosis", "median", "spectrum_auc"]
    fp3 = ir.FeatureParams(fs=10.0, bins=8, order=2, has_band=True, lo=0.0, hi=4.0)
    grid3 = {"mpr.I": np.linspace(-0.15, 0.25, 8, dtype=np.float32)}

    for retain in (True, False):
        kw3 = dict(
            monitors=[monitors.TemporalAverage(period=0.1)],
            initial_states=[x0_3],
            width=4,
            retain_traces=retain,
            features=feats3,
            feature_monitor_indices=[0],
            feature_params=fp3,
        )
        r3_cpu = run_ir_sweep(ns3, 16, grid3, device="cpu", **kw3)
        r3_gpu = run_ir_sweep(ns3, 16, grid3, device=gpu_dev, **kw3)
        assert list(r3_gpu.had_non_finite) == [False] * 8
        if retain:
            assert np.all(np.isfinite(r3_gpu.monitor_outputs[0][1]))
            _assert_close(
                r3_gpu.monitor_outputs[0][1],
                r3_cpu.monitor_outputs[0][1],
                rtol=5e-4,
                atol=2e-4,
                label=f"{gpu_dev} reuse B=8 traces",
            )
        for fn in feats3:
            assert np.all(np.isfinite(r3_gpu.features[fn]))
            _assert_close(
                r3_gpu.features[fn],
                r3_cpu.features[fn],
                rtol=2e-3,
                atol=2e-4,
                label=f"{gpu_dev} reuse B=8 retain={retain} {fn}",
            )

    # Also verify same SweepRunner reset() -> run() produces identical clean results.
    net3_spec, mon3_specs = ir_adapters.lower_mosaic_network(
        ns3, monitors=[monitors.TemporalAverage(period=0.1)]
    )
    net3 = ir.compile_network(net3_spec)
    plan3 = ir.plan_monitors(net3, mon3_specs)
    ov3 = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.SubnetParam,
        index=0,
        param_idx=4,
        values=np.linspace(-0.15, 0.25, 8, dtype=np.float32).tolist(),
    )
    runner_reuse = ir.SweepRunner(
        net3,
        plan3,
        ir.SweepConfig(
            n_sweep=8,
            width=4,
            n_steps=16,
            retain_traces=True,
            feature_names=feats3,
            feature_monitor_indices=[0],
            feature_params=fp3,
            overrides=[ov3],
            initial_states=[x0_3.ravel().tolist()],
            device=gpu_dev,
        ),
    )
    rr_a = runner_reuse.run()
    runner_reuse.reset()
    rr_b = runner_reuse.run()
    assert list(rr_b.had_non_finite) == [False] * 8
    _assert_close(rr_b.monitor_outputs[0][1], rr_a.monitor_outputs[0][1], rtol=0.0, atol=0.0, label=f"{gpu_dev} runner reset traces")
    for fn in feats3:
        _assert_close(rr_b.features[fn], rr_a.features[fn], rtol=0.0, atol=0.0, label=f"{gpu_dev} runner reset {fn}")


def test_gpu_b256_no_traces_all_25_features_parity(gpu_dev):
    """Verify B=256 retain_traces=False all-25-features + hybrid readback parity vs CPU."""
    ns = _make_mpr_net(n_nodes=3, dt=0.05, stochastic=False, J=5.0)
    x0 = np.array([[[0.20], [0.40], [0.15]], [[-0.50], [-0.80], [-0.35]]], dtype=np.float32)
    vals = np.linspace(-0.3, 0.4, 256, dtype=np.float32)
    fp = ir.FeatureParams(fs=10.0, bins=8, order=3, has_band=True, lo=0.0, hi=4.0)
    mons = [monitors.TemporalAverage(period=0.1)]

    # 1. Pure GPU-resident all-25-features with retain_traces=False
    r_cpu = run_ir_sweep(
        ns,
        40,
        {"mpr.I": vals},
        monitors=mons,
        initial_states=[x0],
        width=16,
        retain_traces=False,
        features=list(_ALL_25_FEATURES),
        feature_params=fp,
        feature_monitor_indices=[0],
        device="cpu",
    )
    r_gpu = run_ir_sweep(
        ns,
        40,
        {"mpr.I": vals},
        monitors=mons,
        initial_states=[x0],
        width=16,
        retain_traces=False,
        features=list(_ALL_25_FEATURES),
        feature_params=fp,
        feature_monitor_indices=[0],
        device=gpu_dev,
    )
    assert r_gpu.n_completed == 256
    assert not np.any(r_gpu.had_non_finite)
    assert all(d.size == 0 for _, d in r_gpu.monitor_outputs)
    for fn in _ALL_25_FEATURES:
        _assert_close(
            r_gpu.features[fn],
            r_cpu.features[fn],
            rtol=2e-3,
            atol=2e-4,
            label=f"{gpu_dev} B=256 notrace {fn}",
        )

    # 2. Mixed GPU + hybrid host feature readback (fc_summary) with retain_traces=False at B=256
    mixed_feats = [*_ALL_25_FEATURES, "fc_summary"]
    rm_cpu = run_ir_sweep(
        ns,
        40,
        {"mpr.I": vals},
        monitors=mons,
        initial_states=[x0],
        width=16,
        retain_traces=False,
        features=mixed_feats,
        feature_params=fp,
        feature_monitor_indices=[0],
        device="cpu",
    )
    rm_gpu = run_ir_sweep(
        ns,
        40,
        {"mpr.I": vals},
        monitors=mons,
        initial_states=[x0],
        width=16,
        retain_traces=False,
        features=mixed_feats,
        feature_params=fp,
        feature_monitor_indices=[0],
        device=gpu_dev,
    )
    assert rm_gpu.n_completed == 256
    assert not np.any(rm_gpu.had_non_finite)
    assert all(d.size == 0 for _, d in rm_gpu.monitor_outputs)
    for fn in mixed_feats:
        _assert_close(
            rm_gpu.features[fn],
            rm_cpu.features[fn],
            rtol=2e-3,
            atol=2e-4,
            label=f"{gpu_dev} B=256 hybrid notrace {fn}",
        )


def _make_fc_fcd_test_net(
    n_nodes: int = 8,
    *,
    dt: float = 0.05,
    ntau: float = 0.0,
    nsig: float = 0.04,
    rng_mode: str = "philox",
    noise_seed: int = 19,
):
    import scipy.sparse as sp
    from tvb.simulator import integrators, models, noise
    from tvb.simulator.mosaic import IntraProjection, NetworkSet, Subnetwork
    from tvb.simulator.mosaic import coupling as mc

    rng = np.random.default_rng(7 + int(n_nodes))
    w = rng.uniform(0.05, 0.30, size=(n_nodes, n_nodes))
    np.fill_diagonal(w, 0.0)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1.0)
    lengths = rng.uniform(10.0, 35.0, size=(n_nodes, n_nodes))
    np.fill_diagonal(lengths, 0.0)

    m = models.MontbrioPazoRoxin(
        eta=np.array([-4.6]),
        J=np.array([15.0]),
        Delta=np.array([1.0]),
        tau=np.array([1.0]),
    )
    m.configure()
    proj = IntraProjection(
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(lengths),
        cv=4.0,
        dt=float(dt),
        cfun=mc.Linear(a=np.array([0.15])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    scheme = integrators.HeunStochastic(
        dt=float(dt),
        noise=noise.Additive(
            nsig=np.array([float(nsig), float(nsig)]),
            ntau=float(ntau),
            noise_seed=int(noise_seed),
        ),
    )
    sn = Subnetwork(
        name="mpr",
        model=m,
        scheme=scheme,
        nnodes=int(n_nodes),
        projections=[proj],
    ).configure()
    ns = NetworkSet(subnets=[sn]).configure()
    return ns, w


def test_gpu_on_device_fc_and_fcd_parity_and_isolation(gpu_dev):
    """On-GPU FC/FCD (pids 49..51) match CPU without trace readback and isolate bad lanes/N>128."""
    ns, w = _make_fc_fcd_test_net(n_nodes=8, ntau=0.0, nsig=0.04)
    N = 8
    sc_tril = np.asarray(w[np.tril_indices(N, k=-1)], dtype=np.float64)
    fc_fcd_feats = ["fc_tril", "fc_fisher_z", "fc_summary", "fc_sc_corr", "fcd_summary"]

    fp = ir.FeatureParams(
        fs=1.0 / 0.00005,
        burn_in_ms=0.25,
        fc_shrinkage=0.05,
        sc_tril=sc_tril.tolist(),
        fcd_win_samples=16,
        fcd_step_samples=4,
    )
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]
    # Row 2 triggers immediate quadratic divergence (I = 1e12) to verify NaN isolation.
    scales = np.array([0.05, 0.12, 0.10, 0.25, 0.08, 0.18], dtype=np.float32)
    i_vals = np.array([-4.6, -4.6, 1e12, -4.6, -4.6, -4.6], dtype=np.float32)

    r_cpu = run_ir_sweep(
        ns,
        64,
        {"mpr.intra.scale": scales, "mpr.I": i_vals},
        monitors=mons,
        width=4,
        retain_traces=False,
        features=fc_fcd_feats,
        feature_params=fp,
        feature_monitor_indices=[0],
        rng_mode="philox",
        seed=1234,
        device="cpu",
    )
    r_gpu = run_ir_sweep(
        ns,
        64,
        {"mpr.intra.scale": scales, "mpr.I": i_vals},
        monitors=mons,
        width=4,
        retain_traces=False,
        features=fc_fcd_feats,
        feature_params=fp,
        feature_monitor_indices=[0],
        rng_mode="philox",
        seed=1234,
        device=gpu_dev,
    )

    assert all(d.size == 0 for _, d in r_gpu.monitor_outputs)
    assert bool(r_gpu.had_non_finite[2])
    assert not any(bool(r_gpu.had_non_finite[i]) for i in (0, 1, 3, 4, 5))

    for fn in fc_fcd_feats:
        c_arr = np.asarray(r_cpu.features[fn], dtype=np.float64)
        g_arr = np.asarray(r_gpu.features[fn], dtype=np.float64)
        assert c_arr.shape == g_arr.shape
        # Row 2 diverged -> NaN on both CPU and GPU; clean rows remain finite & close.
        assert np.all(np.isnan(g_arr[2]))
        assert np.all(np.isnan(c_arr[2]))
        for clean_r in (0, 1, 3, 4, 5):
            assert np.all(np.isfinite(g_arr[clean_r])), f"{fn} row {clean_r} not finite"
        _assert_close(
            g_arr,
            c_arr,
            rtol=1e-4,
            atol=1e-5,
            label=f"{gpu_dev} on-GPU {fn}",
        )

    # Short window (fcd_win_samples > available trace samples) returns NaN cleanly.
    fp_short = ir.FeatureParams(
        fs=fp.fs,
        fc_shrinkage=0.05,
        fcd_win_samples=200,
        fcd_step_samples=10,
    )
    rs_cpu = run_ir_sweep(
        ns, 32, {"mpr.intra.scale": np.array([0.1, 0.2], dtype=np.float32)},
        monitors=mons, retain_traces=False, features=["fcd_summary"],
        feature_params=fp_short, feature_monitor_indices=[0], rng_mode="philox", seed=7, device="cpu",
    )
    rs_gpu = run_ir_sweep(
        ns, 32, {"mpr.intra.scale": np.array([0.1, 0.2], dtype=np.float32)},
        monitors=mons, retain_traces=False, features=["fcd_summary"],
        feature_params=fp_short, feature_monitor_indices=[0], rng_mode="philox", seed=7, device=gpu_dev,
    )
    assert np.all(np.isnan(rs_gpu.features["fcd_summary"]))
    assert np.all(np.isnan(rs_cpu.features["fcd_summary"]))

    # N > 128 triggers clean hybrid fallback for fc_summary while keeping fc_tril on-GPU.
    ns_big, _ = _make_fc_fcd_test_net(n_nodes=132, ntau=0.0, nsig=0.02)
    rb_cpu = run_ir_sweep(
        ns_big, 24, {"mpr.intra.scale": np.array([0.05, 0.10], dtype=np.float32)},
        monitors=mons, retain_traces=False, features=["fc_tril", "fc_summary"],
        rng_mode="philox", seed=11, device="cpu",
    )
    rb_gpu = run_ir_sweep(
        ns_big, 24, {"mpr.intra.scale": np.array([0.05, 0.10], dtype=np.float32)},
        monitors=mons, retain_traces=False, features=["fc_tril", "fc_summary"],
        rng_mode="philox", seed=11, device=gpu_dev,
    )
    for fn in ("fc_tril", "fc_summary"):
        _assert_close(
            rb_gpu.features[fn],
            rb_cpu.features[fn],
            rtol=1e-4,
            atol=1e-5,
            label=f"{gpu_dev} N=132 {fn}",
        )


@pytest.mark.parametrize("rng_mode", ["philox", "numpy"])
@pytest.mark.parametrize("ntau", [0.0, 0.5])
def test_gpu_crn_replicate_encode_seed_and_bit63_row_seeds(gpu_dev, rng_mode, ntau):
    """CRN bitfield seed shares noise mod K across candidates without corrupting bit-63 row_seeds."""
    ns, _ = _make_fc_fcd_test_net(n_nodes=6, ntau=ntau, nsig=0.08, rng_mode=rng_mode)
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]
    K = 3
    crn_seed = ir.encode_crn_seed(base_seed=19, n_replicates=K)
    scales = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)

    r_cpu = run_ir_sweep(
        ns,
        40,
        {"mpr.intra.scale": scales},
        monitors=mons,
        width=4,
        retain_traces=True,
        features=["fc_tril"],
        rng_mode=rng_mode,
        seed=crn_seed,
        device="cpu",
    )
    r_gpu = run_ir_sweep(
        ns,
        40,
        {"mpr.intra.scale": scales},
        monitors=mons,
        width=4,
        retain_traces=True,
        features=["fc_tril"],
        rng_mode=rng_mode,
        seed=crn_seed,
        device=gpu_dev,
    )

    tr_cpu = np.asarray(r_cpu.monitor_outputs[0][1], dtype=np.float64)
    tr_gpu = np.asarray(r_gpu.monitor_outputs[0][1], dtype=np.float64)
    assert tr_gpu.shape == tr_cpu.shape
    _assert_close(tr_gpu, tr_cpu, rtol=1e-4, atol=1e-5, label=f"{gpu_dev} CRN traces {rng_mode} ntau={ntau}")
    _assert_close(
        r_gpu.features["fc_tril"],
        r_cpu.features["fc_tril"],
        rtol=1e-4,
        atol=1e-5,
        label=f"{gpu_dev} CRN fc_tril {rng_mode} ntau={ntau}",
    )

    # Replicate stream r equals r + K identically, whereas distinct replicates within a block differ.
    for rep in range(K):
        np.testing.assert_allclose(tr_gpu[rep], tr_gpu[rep + K], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(tr_cpu[rep], tr_cpu[rep + K], rtol=0.0, atol=1e-12)
    assert float(np.max(np.abs(tr_gpu[0] - tr_gpu[1]))) > 1e-3
    assert float(np.max(np.abs(tr_gpu[1] - tr_gpu[2]))) > 1e-3

    # Explicit 64-bit row_seeds with bit 63 set must remain intact and never be masked by CRN decode.
    msb_seeds = [0x8000000000000005, 0xCAFE000000000007, 0x8000000000000005, 0x9123456789ABCDEF]
    rb_cpu = run_ir_sweep(
        ns,
        32,
        {"mpr.intra.scale": np.full(4, 0.1, dtype=np.float32)},
        monitors=mons,
        width=4,
        retain_traces=True,
        rng_mode=rng_mode,
        row_seeds=msb_seeds,
        device="cpu",
    )
    rb_gpu = run_ir_sweep(
        ns,
        32,
        {"mpr.intra.scale": np.full(4, 0.1, dtype=np.float32)},
        monitors=mons,
        width=4,
        retain_traces=True,
        rng_mode=rng_mode,
        row_seeds=msb_seeds,
        device=gpu_dev,
    )
    t_b_gpu = np.asarray(rb_gpu.monitor_outputs[0][1], dtype=np.float64)
    t_b_cpu = np.asarray(rb_cpu.monitor_outputs[0][1], dtype=np.float64)
    _assert_close(t_b_gpu, t_b_cpu, rtol=1e-4, atol=1e-5, label=f"{gpu_dev} bit63 row_seeds {rng_mode}")
    np.testing.assert_allclose(t_b_gpu[0], t_b_gpu[2], rtol=0.0, atol=1e-12)
    assert float(np.max(np.abs(t_b_gpu[0] - t_b_gpu[1]))) > 1e-3


def test_gpu_burn_in_stays_on_device_for_tier1_welch_fc_fcd(gpu_dev):
    """Positive burn_in_ms with negative t0_offset keeps Tier-1, Order, Welch, FC & FCD on GPU."""
    ns, w = _make_fc_fcd_test_net(n_nodes=6, ntau=0.0, nsig=0.04)
    N = 6
    sc_tril = np.asarray(w[np.tril_indices(N, k=-1)], dtype=np.float64)
    mons = [
        ir.MonitorSpec(
            kind=ir.MonitorKind.Raw,
            scope=ir.MonitorScope.Global,
            period=0.05,
            t0_offset=-0.25,
        )
    ]
    feats = [
        "mean", "std", "skewness", "kurtosis", "median",
        "psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments",
        "fc_tril", "fc_summary", "fc_sc_corr", "fcd_summary",
    ]
    fp = ir.FeatureParams(
        fs=20000.0,
        burn_in_ms=0.42,
        sc_tril=sc_tril.tolist(),
        fcd_win_samples=16,
        fcd_step_samples=4,
    )
    scales = np.array([0.05, 0.12, 0.20], dtype=np.float32)

    r_cpu = run_ir_sweep_result(
        ns, 80, {"mpr.intra.scale": scales},
        monitors=mons, width=4, retain_traces=False,
        features=feats, feature_params=fp, feature_monitor_indices=[0],
        rng_mode="philox", seed=99, device="cpu",
    )
    r_gpu = run_ir_sweep_result(
        ns, 80, {"mpr.intra.scale": scales},
        monitors=mons, width=4, retain_traces=False,
        features=feats, feature_params=fp, feature_monitor_indices=[0],
        rng_mode="philox", seed=99, device=gpu_dev,
    )
    assert r_gpu.gpu_hybrid_feature_readback is False
    assert r_gpu.device_used.startswith(_gpu_device_used_prefix(gpu_dev))
    f_cpu = r_cpu.features(feats)
    f_gpu = r_gpu.features(feats)
    for fn in feats:
        _assert_close(f_gpu[fn], f_cpu[fn], rtol=2e-3, atol=1e-4, label=f"{gpu_dev} burn_in {fn}")


@pytest.mark.parametrize("amp,check_fc", [(1e-13, True), (1e11, True), (1e20, False)])
def test_gpu_extreme_scales_tier1_and_fc_fcd_parity(gpu_dev, amp, check_fc):
    """MEG-scale (1e-13) & large-scale (1e11 / 1e20) signals preserve Tier-1 & FC/FCD accuracy on GPU."""
    n_nodes = 4
    ns = ir.NetworkSpec(coupling_schedule=ir.CouplingStageMode.OncePerStep)
    ns.subnets = [
        ir.SubnetSpec(
            name="lin",
            model_name="Linear",
            n_nodes=n_nodes,
            n_modes=1,
            dt=0.05,
            integrator=ir.IntegratorKind.Euler,
            params=[-0.25],
        )
    ]
    ns.projections = [
        ir.ProjectionSpec(
            name="intra",
            src_subnet=0,
            tgt_subnet=0,
            indptr=[0, 2, 4, 6, 8],
            indices=[0, 1, 1, 2, 2, 3, 3, 0],
            weights=[0.2, 0.35, 0.25, 0.3, 0.15, 0.4, 0.3, 0.2],
            idelays=[1, 2, 1, 0, 2, 1, 0, 2],
            coupling_kind=ir.CouplingKind.Linear,
            coupling_params=[0.15, 0.0],
            channels=[ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=1.0)],
        )
    ]
    net = ir.compile_network(ns)
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]
    plan = ir.plan_monitors(net, mons)
    x0 = [(amp * np.array([1.0, -1.5, 0.7, 2.2], dtype=np.float64)).astype(np.float32).tolist()]
    ov = ir.SweepOverrideSpec(target=ir.OverrideTarget.CouplingScale, index=0, values=[0.1, 0.3])
    tier1_feats = ["mean", "std", "min", "max", "rms", "skewness", "kurtosis"]
    feats = tier1_feats + (["fc_tril", "fc_summary", "fcd_summary"] if check_fc else [])
    fp = ir.FeatureParams(fs=20000.0, fcd_win_samples=12, fcd_step_samples=4)

    def _cfg(dev):
        return ir.SweepConfig(
            n_sweep=2, width=4, n_steps=48, retain_traces=False,
            feature_names=feats, feature_params=fp, feature_monitor_indices=[0],
            overrides=[ov], initial_states=x0, device=dev,
        )

    r_cpu = ir.SweepRunner(net, plan, _cfg("cpu")).run()
    r_gpu = ir.SweepRunner(net, plan, _cfg(gpu_dev)).run()
    for fn in feats:
        _assert_close(
            r_gpu.features[fn],
            r_cpu.features[fn],
            rtol=1e-4,
            atol=1e-5 * amp if fn in ("mean", "min", "max", "std", "rms") else 1e-4,
            label=f"{gpu_dev} scale={amp} {fn}",
        )


def test_gpu_zero_variance_constant_fc_n10_matches_cpu(gpu_dev):
    """N=10 (45 pairs) identical non-constant node traces produce exact zero FC std and NaN fc_sc_corr/fcd."""
    N = 10
    n_pairs = N * (N - 1) // 2
    ns = ir.NetworkSpec(coupling_schedule=ir.CouplingStageMode.OncePerStep)
    ns.subnets = [
        ir.SubnetSpec(
            name="lin",
            model_name="Linear",
            n_nodes=N,
            n_modes=1,
            dt=0.05,
            integrator=ir.IntegratorKind.Euler,
            params=[-0.2],
        )
    ]
    net = ir.compile_network(ns)
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]
    plan = ir.plan_monitors(net, mons)
    x0 = [np.full(N, 1.5, dtype=np.float32).tolist()]
    ov = ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[-0.2, -0.35])
    sc_tril = np.linspace(0.1, 1.0, n_pairs, dtype=np.float64).tolist()
    feats = ["fc_tril", "fc_summary", "fc_sc_corr", "fcd_summary"]
    fp = ir.FeatureParams(fs=20000.0, sc_tril=sc_tril, fcd_win_samples=12, fcd_step_samples=4)

    def _cfg(dev):
        return ir.SweepConfig(
            n_sweep=2, width=4, n_steps=36, retain_traces=False,
            feature_names=feats, feature_params=fp, feature_monitor_indices=[0],
            overrides=[ov], initial_states=x0, device=dev,
        )

    r_cpu = ir.SweepRunner(net, plan, _cfg("cpu")).run()
    r_gpu = ir.SweepRunner(net, plan, _cfg(gpu_dev)).run()
    _assert_close(
        r_gpu.features["fc_tril"],
        np.ones_like(r_cpu.features["fc_tril"]),
        rtol=1e-4, atol=1e-5, label="const fc_tril",
    )
    _assert_close(
        r_gpu.features["fc_summary"],
        r_cpu.features["fc_summary"],
        rtol=1e-4, atol=1e-5, label="const fc_summary",
    )
    assert np.all(r_gpu.features["fc_summary"][:, 1:4] == 0.0)
    assert np.all(np.isnan(r_gpu.features["fc_sc_corr"])) and np.all(np.isnan(r_cpu.features["fc_sc_corr"]))
    assert np.all(np.isnan(r_gpu.features["fcd_summary"])) and np.all(np.isnan(r_cpu.features["fcd_summary"]))


def test_gpu_monitor_nonfinite_emission_sets_had_non_finite_without_traces(gpu_dev):
    """Overflowing monitor emission with finite state & retain_traces=False marks had_non_finite."""
    ns = ir.NetworkSpec(coupling_schedule=ir.CouplingStageMode.OncePerStep)
    ns.subnets = [
        ir.SubnetSpec(
            name="lin",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.5,
            integrator=ir.IntegratorKind.Euler,
            params=[0.0],
        )
    ]
    net = ir.compile_network(ns)
    mons = [
        ir.MonitorSpec(
            kind=ir.MonitorKind.Projection,
            scope=ir.MonitorScope.Global,
            period=0.5,
            gain=[3.0e38, 3.0e38],
            n_sensors=1,
        )
    ]
    plan = ir.plan_monitors(net, mons)
    ov = ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[0.0, -1.9])

    def _cfg(dev):
        return ir.SweepConfig(
            n_sweep=2, width=4, n_steps=3, retain_traces=False,
            feature_names=["mean"], feature_monitor_indices=[0],
            overrides=[ov], initial_states=[[1.0, 1.0]], device=dev,
        )

    r_cpu = ir.SweepRunner(net, plan, _cfg("cpu")).run()
    r_gpu = ir.SweepRunner(net, plan, _cfg(gpu_dev)).run()
    assert bool(r_gpu.had_non_finite[0]) is True
    assert bool(r_gpu.had_non_finite[1]) is False
    assert list(r_gpu.had_non_finite) == list(r_cpu.had_non_finite)
    assert np.all(np.isnan(r_gpu.features["mean"][0]))
    _assert_close(r_gpu.features["mean"][1], r_cpu.features["mean"][1], rtol=1e-5, atol=0.0, label="proj_nf clean lane")


def test_gpu_ds64_subnormal_bits_and_large_arg_sincos(gpu_dev):
    """f64_bits_to_fp64 handles e_unb<-75 (1e-30) and fp64_sincos preserves kf.y at |x|>2.63e7."""
    # 1) Subnormal-exponent round-trip via static parameter load + feature readback (1e-30 -> e_unb ~ -100)
    ns_sub = ir.NetworkSpec(coupling_schedule=ir.CouplingStageMode.OncePerStep)
    ns_sub.subnets = [
        ir.SubnetSpec(
            name="lin",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=1.0e-30,
            integrator=ir.IntegratorKind.Euler,
            params=[-1.0],
        )
    ]
    net_sub = ir.compile_network(ns_sub)
    plan_sub = ir.plan_monitors(net_sub, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=1.0e-30)])
    ov_sub = ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[-1.0, -2.0])
    r_sub_cpu = ir.SweepRunner(
        net_sub, plan_sub,
        ir.SweepConfig(n_sweep=2, width=4, n_steps=4, retain_traces=True, overrides=[ov_sub], initial_states=[[1.0e-30, 1.0e-30]], device="cpu"),
    ).run()
    r_sub_gpu = ir.SweepRunner(
        net_sub, plan_sub,
        ir.SweepConfig(n_sweep=2, width=4, n_steps=4, retain_traces=True, overrides=[ov_sub], initial_states=[[1.0e-30, 1.0e-30]], device=gpu_dev),
    ).run()
    _assert_close(
        r_sub_gpu.monitor_outputs[0][1],
        r_sub_cpu.monitor_outputs[0][1],
        rtol=1e-5,
        atol=1e-35,
        label=f"{gpu_dev} subnormal 1e-30",
    )

    # 2) Large-argument Sinusoid stimulus where kf ~ 5e7 > 2^24 (requires kf.y mod 4 in ds64)
    st_big = ir.StimSpec(
        target=ir.StimTarget.StateDerivative,
        target_indices=[0],
        spatial_weights=[1.0, 0.5],
        use_analytic_temporal=True,
        continuous_time=True,
        temporal_eq=ir.EquationSpec(kind=ir.EquationKind.Sinusoid, params=[1.0, 0.25, 0.0, 0.0]),
        stim_dt=0.25,
        stim_t0=-1.0e8,
    )
    ns_sin = ir.NetworkSpec(coupling_schedule=ir.CouplingStageMode.OncePerStep)
    ns_sin.subnets = [
        ir.SubnetSpec(
            name="lin",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.25,
            integrator=ir.IntegratorKind.Euler,
            params=[-0.1],
            stimuli=[st_big],
        )
    ]
    net_sin = ir.compile_network(ns_sin)
    plan_sin = ir.plan_monitors(net_sin, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.25)])
    ov_sin = ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, values=[-0.1, -0.2])
    r_sin_cpu = ir.SweepRunner(
        net_sin, plan_sin,
        ir.SweepConfig(n_sweep=2, width=4, n_steps=8, retain_traces=True, overrides=[ov_sin], initial_states=[[0.0, 0.0]], device="cpu"),
    ).run()
    r_sin_gpu = ir.SweepRunner(
        net_sin, plan_sin,
        ir.SweepConfig(n_sweep=2, width=4, n_steps=8, retain_traces=True, overrides=[ov_sin], initial_states=[[0.0, 0.0]], device=gpu_dev),
    ).run()
    _assert_close(
        r_sin_gpu.monitor_outputs[0][1],
        r_sin_cpu.monitor_outputs[0][1],
        rtol=1e-4,
        atol=1e-5,
        label=f"{gpu_dev} large-arg sincos",
    )


def test_gpu_crn_seed_zero_vs_encoded_replicate_one(gpu_dev):
    """seed=0 draws independent per-row streams while encode_crn_seed(0, 1) shares stream 0."""
    assert int(ir.encode_crn_seed(0, 1)) != 0
    ns, _ = _make_fc_fcd_test_net(n_nodes=4, ntau=0.0, nsig=0.05)
    mons = [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.05)]
    scales = np.full(3, 0.1, dtype=np.float32)

    r_zero_gpu = run_ir_sweep(
        ns, 16, {"mpr.intra.scale": scales},
        monitors=mons, width=4, retain_traces=True, rng_mode="philox", seed=0, device=gpu_dev,
    )
    t_zero = np.asarray(r_zero_gpu.monitor_outputs[0][1], dtype=np.float64)
    assert float(np.max(np.abs(t_zero[0] - t_zero[1]))) > 1e-4

    crn_k1 = ir.encode_crn_seed(0, 1)
    r_crn_cpu = run_ir_sweep(
        ns, 16, {"mpr.intra.scale": scales},
        monitors=mons, width=4, retain_traces=True, rng_mode="philox", seed=crn_k1, device="cpu",
    )
    r_crn_gpu = run_ir_sweep(
        ns, 16, {"mpr.intra.scale": scales},
        monitors=mons, width=4, retain_traces=True, rng_mode="philox", seed=crn_k1, device=gpu_dev,
    )
    t_crn_gpu = np.asarray(r_crn_gpu.monitor_outputs[0][1], dtype=np.float64)
    t_crn_cpu = np.asarray(r_crn_cpu.monitor_outputs[0][1], dtype=np.float64)
    _assert_close(t_crn_gpu, t_crn_cpu, rtol=1e-4, atol=1e-5, label=f"{gpu_dev} crn K=1 seed=0")
    np.testing.assert_allclose(t_crn_gpu[0], t_crn_gpu[1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(t_crn_gpu[0], t_crn_gpu[2], rtol=0.0, atol=1e-12)
