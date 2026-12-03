# -*- coding: utf-8 -*-
"""Standalone tests for ``_cpp_train`` Brain-IR device enumeration, ops, scan, and CT-MHSA IR session."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, monitors
from tvb.simulator.backend.cpp import train_backend
from tvb.simulator.mosaic import IntraProjection, NetworkSet, Simulator as MosaicSimulator, Subnetwork
from tvb.simulator.models import CorticoThalamicMHSA, JansenRit
from tvb.simulator.models.ct_mhsa import make_apical_matrix


pytestmark = pytest.mark.skipif(
    not train_backend.is_available(),
    reason="_cpp_train extension not built (enable -DTVB_CPP_TRAIN=ON)",
)


def _available_test_backends():
    backends = ["cpu-openmp"]
    if not train_backend.is_available():
        return backends
    devs = train_backend.list_devices()
    if not any(d["backend"] == "vulkan" for d in devs):
        lvp_icd = "/usr/share/vulkan/icd.d/lvp_icd.json"
        if os.path.isfile(lvp_icd) and not os.environ.get("VK_ICD_FILENAMES"):
            os.environ["VK_ICD_FILENAMES"] = lvp_icd
            devs = train_backend.list_devices()
    if any(d["backend"] == "vulkan" for d in devs):
        backends.append("vulkan")
    if any(d["backend"] == "metal" for d in devs):
        backends.append("metal")
    return backends


TEST_BACKENDS = _available_test_backends()


def test_list_devices_contains_cpu_openmp():
    devs = train_backend.list_devices()
    assert len(devs) >= 1
    assert any(d["backend"] == "cpu-openmp" for d in devs)


def test_list_devices_metal_on_macos():
    if sys.platform != "darwin":
        pytest.skip("Metal device enumeration only applies to macOS")
    devs = train_backend.list_devices()
    mtl_devs = [d for d in devs if d["backend"] == "metal"]
    if not mtl_devs:
        pytest.skip("No Metal GPU device available on this macOS runner")
    assert mtl_devs[0]["name"] == "Metal0"
    assert int(mtl_devs[0]["mem_total"]) > 0


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_verify_ir_ops(backend: str):
    res = train_backend.verify_ir_ops(backend=backend, n_threads=2 if backend == "cpu-openmp" else 0)
    for k in (
        "max_add_err",
        "max_mul_err",
        "max_tanh_err",
        "max_silu_err",
        "max_ln_err",
        "max_matmul_err",
    ):
        assert res[k] < 1e-4, f"{backend}:{k}={res[k]}"


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_fused_scan_parity(backend: str):
    res = train_backend.benchmark_ct_mhsa_scan(
        backend=backend,
        batch_size=8,
        n_regions=8,
        n_heads=2,
        d_k=16,
        d_v=16,
        n_steps=10,
        warmup=1,
        iters=2,
        n_threads=2 if backend == "cpu-openmp" else 0,
        check_parity=True,
    )
    assert float(res["fwd_max_abs_err"]) < 1e-4
    assert float(res["grad_max_abs_err"]) < 1e-4
    assert float(res["grad_cos_sim"]) > 0.99999


def test_metal_stub_raises_clean_error_on_non_macos():
    if sys.platform == "darwin":
        pytest.skip("Only verifies non-macOS Metal stub error")
    with pytest.raises(RuntimeError, match="Metal"):
        train_backend.verify_ir_ops(backend="metal")


def _build_ct_mhsa_mosaic_sim(
    n_nodes: int = 38,
    *,
    per_region_weights: bool = True,
    act: str = "relu",
    use_ln: bool = False,
    tau: float = 0.0,
    with_monitor: bool = False,
):
    rng = np.random.RandomState(42)
    H, dk, dv, D = 2, 16, 16, 32
    prefix = (n_nodes, H) if per_region_weights else (H,)
    m = CorticoThalamicMHSA(
        n_heads=H,
        d_k=dk,
        d_v=dv,
        d_model=D,
        lam=np.linspace(0.32, 0.45, n_nodes),
        leak=np.linspace(0.02, 0.12, n_nodes),
        tau=np.array([tau]),
        tau_y=np.array([tau]),
        act=act,
        use_ln=np.array([1.0 if use_ln else 0.0]),
        sigma_a=0.5,
        per_region_weights=per_region_weights,
        input_sat=np.array([3.0]),
        W_Q=(rng.randn(*prefix, D, dk) / np.sqrt(D)).astype(np.float32),
        W_K=(rng.randn(*prefix, D, dk) / np.sqrt(D)).astype(np.float32),
        W_V=(rng.randn(*prefix, D, dv) / np.sqrt(D)).astype(np.float32),
        W_Y=(rng.randn(*prefix, dv, D) / np.sqrt(H * dv)).astype(np.float32),
        A=make_apical_matrix(0.5, dk, H),
    )
    m.configure()

    conn = Connectivity.from_file("connectivity_76.zip")
    w = np.asarray(conn.weights, dtype=np.float64)[:n_nodes, :n_nodes]
    rho = float(np.max(np.abs(np.linalg.eigvals(w))))
    w = (0.7 * w / (rho + 1e-8)).astype(np.float64)
    tl = np.asarray(conn.tract_lengths, dtype=np.float64)[:n_nodes, :n_nodes]
    lags = np.maximum(1, np.floor(tl / (10.0 * 5.0)).astype(np.int32))
    idelays = np.maximum(0, lags - 1).astype(np.int_)

    w_csr = sp.csr_matrix(w)
    wr, wc = w_csr.nonzero()
    l_csr = sp.csr_matrix((tl[wr, wc], (wr, wc)), shape=(n_nodes, n_nodes))
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        idelays=idelays,
        cv=10.0,
        dt=5.0,
        causal_lags=True,
        source_cvar=np.arange(D, dtype=np.int_),
        target_cvar=np.arange(D, dtype=np.int_),
    )
    scheme_obj = (
        integrators.HeunDeterministic(dt=5.0)
        if tau > 0.0
        else integrators.Identity(dt=5.0)
    )
    sn = Subnetwork(
        name="cortex",
        model=m,
        nnodes=n_nodes,
        node_indices=np.arange(n_nodes, dtype=np.int_),
        scheme=scheme_obj,
        projections=[proj],
    )
    mons = [monitors.Raw(period=5.0)] if with_monitor else []
    return MosaicSimulator(nets=NetworkSet(subnets=[sn]), monitors=mons, backend="cpp")


@pytest.mark.parametrize("backend", TEST_BACKENDS)
@pytest.mark.parametrize(
    "per_reg,act,use_ln",
    [(True, "relu", False), (False, "elup1", True)],
)
def test_ir_session_matches_cpp(
    backend: str, per_reg: bool, act: str, use_ln: bool
):
    B = 8
    N = 38
    K = 10
    sim = _build_ct_mhsa_mosaic_sim(
        n_nodes=N, per_region_weights=per_reg, act=act, use_ln=use_ln
    )
    trn_sess = train_backend.CtMhsaIrSession.from_simulator(
        sim,
        backend=backend,
        batch_size=B,
        n_threads=2 if backend == "cpu-openmp" else 0,
    )

    rng = np.random.RandomState(123)
    w_base = sim.nets.subnets[0].projections[0].weights.toarray().astype(np.float32)
    mask = w_base != 0.0
    c_batch = np.broadcast_to(w_base[None], (B, N, N)).copy()
    c_batch *= rng.uniform(0.5, 1.5, size=(B, N, N)).astype(np.float32)
    c_batch = np.where(mask[None], c_batch, 0.0).astype(np.float32)

    sim.reset_session(batch_size=B, projection_weights=c_batch)
    trn_sess.reset(projection_weights=c_batch)

    m = sim.nets.subnets[0].model
    D = int(m.d_model)
    for _fix_idx in range(2):
        drv_bnd = (rng.randn(B, N, D) * 0.4).astype(np.float32)
        drv_cpp = np.transpose(drv_bnd, (0, 2, 1))[:, :, :, None]

        res_cpp = sim.step(K, drive=drv_cpp, slice_svars=(0, int(m.nvar)))
        st_cpp = np.asarray(res_cpp.state, dtype=np.float32)
        y_cpp = np.transpose(st_cpp[:, m.y_slice, :, 0], (0, 2, 1))
        s_cpp = np.transpose(st_cpp[:, m.s_slice, :, 0], (0, 2, 1))

        y_trn, s_trn = trn_sess.step(K, drive=drv_bnd)
        np.testing.assert_allclose(y_trn, y_cpp, atol=2e-4, rtol=2e-4)
        np.testing.assert_allclose(s_trn, s_cpp, atol=2e-4, rtol=2e-4)

    sim.close_session()


def test_ir_session_rejects_unsupported_biophysical_modes():
    sim_cont = _build_ct_mhsa_mosaic_sim(n_nodes=6, tau=15.0)
    with pytest.raises(NotImplementedError):
        train_backend.CtMhsaIrSession.from_simulator(sim_cont, backend="cpu-openmp")

    sim_mon = _build_ct_mhsa_mosaic_sim(n_nodes=6, with_monitor=True)
    with pytest.raises(NotImplementedError):
        train_backend.CtMhsaIrSession.from_simulator(sim_mon, backend="cpu-openmp")

    jr = JansenRit()
    sn = Subnetwork(
        name="jr",
        model=jr,
        nnodes=6,
        node_indices=np.arange(6, dtype=np.int_),
        scheme=integrators.HeunDeterministic(dt=0.5),
    )
    sim_jr = MosaicSimulator(nets=NetworkSet(subnets=[sn]), backend="cpp")
    with pytest.raises(NotImplementedError):
        train_backend.CtMhsaIrSession.from_simulator(sim_jr, backend="cpu-openmp")


def test_metal_shader_header_in_sync():
    import subprocess
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[4]
        / "simulator"
        / "backend"
        / "cpp"
        / "src"
        / "shaders"
        / "compile_shaders.py"
    )
    assert script.is_file(), f"Missing shader compiler script: {script}"
    proc = subprocess.run(
        [sys.executable, str(script), "--metal-only", "--check"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_backend_spec_parsing_and_auto():
    devs = train_backend.list_devices()
    assert isinstance(devs, list) and len(devs) >= 1

    # "auto" should resolve cleanly on verify_ir_ops
    res = train_backend.verify_ir_ops(backend="auto")
    assert res["max_matmul_err"] < 1e-4

    # Invalid ordinal / malformed specs should raise cleanly
    for bad in ("metal:abc", "metal:-1", "metal:99", "vulkan:xyz", "unknown_backend"):
        with pytest.raises((ValueError, RuntimeError)):
            train_backend.verify_ir_ops(backend=bad)


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_fused_scan_all_activations_and_flags(backend: str):
    for act_kind in (0, 1, 2, 3):
        for delta_rule in (True, False):
            res = train_backend.benchmark_ct_mhsa_scan(
                backend=backend,
                batch_size=2,
                n_regions=4,
                n_heads=2,
                d_k=8,
                d_v=8,
                n_steps=4,
                act_kind=act_kind,
                delta_rule=delta_rule,
                norm_kq=(act_kind == 0),
                warmup=0,
                iters=1,
                n_threads=2 if backend == "cpu-openmp" else 0,
                check_parity=True,
            )
            assert float(res["fwd_max_abs_err"]) < 2e-4
            assert float(res["grad_max_abs_err"]) < 2e-4
            assert float(res["grad_cos_sim"]) > 0.99999


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_ir_session_edge_cases(backend: str):
    sim = _build_ct_mhsa_mosaic_sim(n_nodes=6, act="tanh", use_ln=True)
    sess = train_backend.CtMhsaIrSession.from_simulator(
        sim, backend=backend, batch_size=2, n_threads=2 if backend == "cpu-openmp" else 0
    )
    rng = np.random.RandomState(123)
    drv = rng.randn(2, 6, 32).astype(np.float32) * 0.25
    y1, s1 = sess.step(3, drive=drv)
    sess.reset()
    y2, s2 = sess.step(3, drive=drv)
    np.testing.assert_allclose(y1, y2, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(s1, s2, atol=1e-6, rtol=1e-6)

    with pytest.raises((ValueError, RuntimeError)):
        sess.step(0, drive=drv)
    with pytest.raises((ValueError, RuntimeError)):
        sess.step(1, drive=np.zeros((2, 6, 31), dtype=np.float32))
