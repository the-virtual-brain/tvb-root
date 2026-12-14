# -*- coding: utf-8 -*-
"""Milestone M5 verification: Optional ``tvb.simulator.jax`` bridge, zero-JAX
isolation in core packages, and JAX-guarded ``grad`` / ``jit`` / ``vmap`` / ``jvp`` checks.
"""

from __future__ import annotations

import importlib
import pathlib
import subprocess
import sys
import tomllib

import numpy as np
import pytest

import tvb.simulator.fit as tvb_fit
import tvb.simulator.jax as tvb_jax
import tvb.simulator.mosaic as tvb_mosaic


def test_pyproject_declares_optional_jax_extra():
    pyproj_path = (
        pathlib.Path(__file__).resolve().parents[4] / "pyproject.toml"
    )
    data = tomllib.loads(pyproj_path.read_text(encoding="utf-8"))
    opt = data["project"]["optional-dependencies"]
    assert "jax" in opt
    assert any(dep.startswith("jax") for dep in opt["jax"])


def test_zero_jax_pollution_on_core_and_bridge_import():
    assert "jax" not in sys.modules
    assert tvb_fit is not None
    assert tvb_mosaic is not None
    assert "jax" not in sys.modules
    # is_jax_available must check availability lazily via importlib without importing jax
    avail = tvb_jax.is_jax_available()
    assert isinstance(avail, bool)
    assert "jax" not in sys.modules


def test_informative_import_error_when_jax_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", None)
    monkeypatch.setitem(sys.modules, "jax.numpy", None)
    for fn_name in ("make_jax_simulator", "make_jax_loss", "make_jax_model_dfun"):
        fn = getattr(tvb_jax, fn_name)
        with pytest.raises(ImportError, match="tvb-library\\[jax\\]"):
            if fn_name == "make_jax_model_dfun":
                fn("ReducedWongWang")
            else:
                fn(None, []) if fn_name == "make_jax_simulator" else fn(None)


def test_jax_custom_vjp_jvp_jit_and_vmap():
    pytest.importorskip("tvb.simulator.backend.cpp._cpp")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import scipy.sparse as sp
    from tvb.simulator import integrators, monitors
    from tvb.simulator.fit import FitParameter, FitProblem, TrajectoryTarget
    from tvb.simulator.models import ModelsEnum
    from tvb.simulator.mosaic import (
        IntraProjection,
        NetworkSet,
        Subnetwork,
        coupling as mosaic_coupling,
    )

    m = ModelsEnum("ReducedWongWang").get_class()()
    m.configure()
    w = np.array([[0.0, 0.3], [0.25, 0.0]], dtype=np.float64)
    w_csr = sp.csr_matrix(w)
    proj = IntraProjection(
        weights=w_csr,
        lengths=sp.csr_matrix((np.array([2.0, 2.0]), w_csr.indices, w_csr.indptr), shape=w_csr.shape),
        cv=2.0,
        dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([0.4])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        projections=[proj],
    ).configure()
    nets = NetworkSet(subnets=[sn]).configure()
    x0 = np.array([[[0.22], [0.31]]], dtype=np.float32)

    # 1) make_jax_simulator + grad + vmap + jit
    sim_fn, z0, _ = tvb_jax.make_jax_simulator(
        nets,
        params=[FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_steps=12,
        initial_states=[x0],
    )
    y0 = np.asarray(sim_fn(jnp.asarray(z0)))

    def scalar_loss(z):
        return jnp.sum((sim_fn(z) - jnp.asarray(y0)) ** 2)

    val, g = jax.jit(jax.value_and_grad(scalar_loss))(jnp.asarray(z0 + 0.05))
    assert float(val) > 0.0
    assert np.isfinite(float(g[0]))

    # vmap batch via run_adjoint_batch
    z_batch = jnp.stack([jnp.asarray(z0), jnp.asarray(z0 + 0.05)])
    yb = jax.vmap(sim_fn)(z_batch)
    assert yb.shape[0] == 2
    _, gb = jax.vmap(jax.value_and_grad(scalar_loss))(z_batch)
    assert gb.shape == (2, 1)

    # 2) make_jax_loss parity vs FitProblem.loss_and_grad
    prob = FitProblem(
        nets,
        targets=[TrajectoryTarget(target_data=y0, loss="mse")],
        params=[FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_steps=12,
        initial_states=[x0],
    )
    loss_fn = tvb_jax.make_jax_loss(prob)
    ref_l, ref_g = prob.loss_and_grad(z0 + 0.03)
    jl, jg = jax.value_and_grad(loss_fn)(jnp.asarray(z0 + 0.03))
    np.testing.assert_allclose(float(jl), ref_l, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(jg), ref_g, rtol=1e-4, atol=1e-5)

    # 3) make_jax_model_dfun custom_jvp
    dfun_fn = tvb_jax.make_jax_model_dfun("ReducedWongWang")
    c0 = jnp.zeros((1, 2, 1), dtype=jnp.float32)
    from tvb.simulator.backend.cpp.ir_adapters import _pack_model_params

    p0 = jnp.asarray(_pack_model_params(m, 2), dtype=jnp.float32)
    xd = jnp.ones_like(x0)
    prim, tang = jax.jvp(dfun_fn, (jnp.asarray(x0), c0, p0), (xd, jnp.zeros_like(c0), jnp.zeros_like(p0)))
    assert prim.shape == x0.shape and tang.shape == x0.shape
    assert np.all(np.isfinite(np.asarray(tang)))

    # 4) Reverse-mode jax.grad + vmap + 2D input on make_jax_model_dfun
    gx, _, gp = jax.grad(lambda x_, c_, p_: jnp.sum(dfun_fn(x_, c_, p_)), argnums=(0, 1, 2))(
        jnp.asarray(x0), c0, p0
    )
    assert gx.shape == x0.shape and gp.shape == p0.shape
    assert np.all(np.isfinite(np.asarray(gx))) and np.all(np.isfinite(np.asarray(gp)))
    prim_2d = dfun_fn(jnp.asarray(x0[:, :, 0]), c0[:, :, 0], p0)
    assert prim_2d.shape == (x0.shape[0], x0.shape[1])
    loss_batch = jax.vmap(loss_fn)(jnp.stack([jnp.asarray(z0), jnp.asarray(z0 + 0.05)]))
    assert loss_batch.shape == (2,)
    prob.freeze(["ctx.I_o"])
    sim_frz, _, _ = tvb_jax.make_jax_simulator(prob)
    g_frz = jax.grad(lambda zv: jnp.sum(sim_frz(zv) ** 2))(jnp.asarray(z0))
    np.testing.assert_array_equal(np.asarray(g_frz), 0.0)
    sim_neg, _, _ = tvb_jax.make_jax_simulator(prob, monitor_idx=-1)
    np.testing.assert_allclose(np.asarray(sim_neg(jnp.asarray(z0))), y0, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="conflicting"):
        tvb_jax.make_jax_simulator(prob, params=[FitParameter("ctx.I_o")])
    with pytest.raises(ValueError, match="out of range"):
        tvb_jax.make_jax_simulator(prob, monitor_idx=5)
    dfun_inst = tvb_jax.make_jax_model_dfun(m)
    np.testing.assert_allclose(
        np.asarray(dfun_inst(jnp.asarray(x0), c0, p0)),
        np.asarray(prim),
        rtol=1e-5,
        atol=1e-6,
    )


def test_pyproject_excludes_internal_docs():
    pyproj_path = pathlib.Path(__file__).resolve().parents[4] / "pyproject.toml"
    data = tomllib.loads(pyproj_path.read_text(encoding="utf-8"))
    sdist_excl = data["tool"]["scikit-build"]["sdist"]["exclude"]
    wheel_excl = data["tool"]["scikit-build"]["wheel"]["exclude"]
    assert "**/backend/cpp/AUTODIFF_FIT_SPEC.md" in sdist_excl
    assert "**/mosaic/classic_cpp_trajectories_notes.md" in sdist_excl
    assert "tvb/simulator/backend/cpp/AUTODIFF_FIT_SPEC.md" in wheel_excl
    assert "tvb/tests/library/simulator/mosaic/classic_cpp_trajectories_notes.md" in wheel_excl


def test_jax_bridge_host_callbacks_multi_seed_and_dfun_flags():
    """Verify non-JAX host callback multi-seed forward/batch averaging & dfun options directly."""
    pytest.importorskip("tvb.simulator.backend.cpp._cpp")
    import scipy.sparse as sp
    from tvb.simulator import integrators, monitors, noise
    from tvb.simulator.fit import FitParameter, FitProblem, TrajectoryTarget
    from tvb.simulator.jax.bridge import _make_sim_host_callbacks
    from tvb.simulator.models import ReducedWongWang
    from tvb.simulator.mosaic import (
        IntraProjection,
        NetworkSet,
        Subnetwork,
        coupling as mosaic_coupling,
    )

    m = ReducedWongWang()
    m.configure()
    w_csr = sp.csr_matrix([[0.0, 0.3], [0.25, 0.0]])
    proj = IntraProjection(
        weights=w_csr,
        lengths=sp.csr_matrix((np.array([2.0, 2.0]), w_csr.indices, w_csr.indptr), shape=w_csr.shape),
        cv=2.0,
        dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([0.4])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([5e-3]))),
        nnodes=2,
        projections=[proj],
    ).configure()
    nets = NetworkSet(subnets=[sn]).configure()
    x0 = np.array([[[0.22], [0.31]]], dtype=np.float32)

    probs_single = [
        FitProblem(
            nets,
            targets=[TrajectoryTarget(np.zeros((8, 1, 2, 1)))],
            params=[FitParameter("ctx.I_o")],
            monitors=[monitors.Raw()],
            n_steps=8,
            initial_states=[x0],
            seeds=[sd],
        )
        for sd in (11, 22)
    ]
    prob_multi = FitProblem(
        nets,
        targets=[TrajectoryTarget(np.zeros((8, 1, 2, 1)))],
        params=[FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_steps=8,
        initial_states=[x0],
        seeds=[11, 22],
    )
    z0 = prob_multi.initial_z() + 0.05
    y_s1 = probs_single[0].predict(z0)[0][1]
    y_s2 = probs_single[1].predict(z0)[0][1]
    y_mean_expected = 0.5 * (y_s1.astype(np.float64) + y_s2.astype(np.float64))

    fwd_host, bwd_host, batch_fwd_host, batch_bwd_host = _make_sim_host_callbacks(
        prob_multi, 0, 512 * 1024 * 1024, y_s1.shape
    )
    y_host = fwd_host(z0)
    np.testing.assert_allclose(y_host, y_mean_expected, rtol=1e-5, atol=1e-6)
    z_batch = np.stack([z0, z0 + 0.02])
    yb = batch_fwd_host(z_batch)
    np.testing.assert_allclose(yb[0], y_host, rtol=1e-5, atol=1e-6)
    cot = np.ones_like(y_s1, dtype=np.float32)
    g1 = bwd_host(z0, cot)
    gb = batch_bwd_host(z_batch, np.stack([cot, cot]))
    np.testing.assert_allclose(gb[0], g1, rtol=1e-4, atol=1e-5)


def test_pure_python_import_without_cpp_extension():
    """fit and jax packages must import cleanly without _cpp (e.g. Python < 3.12)."""
    code = """
import inspect
import sys
import typing
import numpy as np

sys.modules["tvb.simulator.backend.cpp._cpp"] = None

import tvb.simulator.fit as tvb_fit
import tvb.simulator.jax as tvb_jax

# 1. typing.get_type_hints across fit.__all__ without _cpp
for name in tvb_fit.__all__:
    obj = getattr(tvb_fit, name)
    if inspect.isfunction(obj):
        typing.get_type_hints(obj)
    elif inspect.isclass(obj):
        for mname, member in inspect.getmembers(obj):
            if mname.startswith("__") and mname != "__init__":
                continue
            if inspect.isfunction(member) or inspect.ismethod(member):
                typing.get_type_hints(member)

# 2. All Bijectors work in pure Python
for bij, vals in [
    (tvb_fit.Identity(), np.array([1.0, -2.0])),
    (tvb_fit.Log(), np.array([0.5, 2.0])),
    (tvb_fit.Softplus(lo=0.1), np.array([0.5, 2.0])),
    (tvb_fit.SoftplusSigma(lo=0.1, scale=2.0), np.array([0.5, 2.0])),
    (tvb_fit.SigmoidBox(0.0, 2.0), np.array([0.3, 1.7])),
    (tvb_fit.Simplex(), np.array([0.2, 0.3, 0.5])),
]:
    z = bij.inverse(vals)
    th, jac = bij.forward_and_jac(z)
    np.testing.assert_allclose(th, vals, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(bij.forward_only(z), th, rtol=1e-12)
assert float(tvb_fit.Log().forward_only(np.array([0.0]))[0]) == 1.0
try:
    tvb_fit.Simplex().inverse(np.array([1.0]))
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError for Simplex.inverse on length < 2")

# 3. lyapunov_fc and analytical_psd work in pure Python
A = np.array([[-2.0, 0.3], [0.2, -1.5]])
Q = 1e-3 * np.eye(2)
fc = tvb_fit.lyapunov_fc(A, Q, n_nodes=2)
assert fc.shape == (2, 2)
np.testing.assert_allclose(np.diag(fc), 1.0)
psd_scalar = tvb_fit.analytical_psd(A, Q, 10.0)
assert psd_scalar.shape == (1, 2) and np.all(psd_scalar > 0.0)
try:
    tvb_fit.lyapunov_fc(np.array([[0.1, 0.0], [0.0, -1.0]]), Q)
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError for unstable A in lyapunov_fc")

# 4. make_eeg_monitor works in pure Python with Fibonacci 85 mm default locations
eeg = tvb_fit.make_eeg_monitor(np.array([[0.8, -0.2], [0.1, 0.9]]))
assert eeg._gain_is_explicit is True and eeg._preserve_explicit_gain is True
np.testing.assert_allclose(np.linalg.norm(eeg.sensors.locations, axis=1), 85.0)

assert isinstance(tvb_jax.is_jax_available(), bool)

try:
    tvb_fit.GaussianPrior("p").nll_and_grad(np.array([0.0]))
except RuntimeError as exc:
    assert "tvb.simulator.backend.cpp._cpp" in str(exc)
else:
    raise AssertionError("Expected RuntimeError when accessing _cpp-backed prior")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
