# -*- coding: utf-8 -*-
"""Comprehensive tests for NeuralODE neural mass model, C++ SIMD backend, AD, and training."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.datatypes import connectivity
from tvb.simulator.models import MontbrioPazoRoxin, NeuralODE
from tvb.simulator.mosaic import IntraProjection, NetworkSet, Recorder, Subnetwork
from tvb.simulator.mosaic import coupling as mcoupling
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

try:
    from tvb.simulator.backend.cpp import _cpp, eval_model_dfun
    from tvb.simulator.backend.cpp.ir_adapters import check_classic_cpp_support
    from tvb.simulator.fit import (
        AdamWOptimizer,
        FitParameter,
        FitProblem,
        GaussianPrior,
        ScipyOptimizer,
        ShootingProblem,
        TrajectoryTarget,
        available_fit_params,
        estimate_time_derivatives,
        fine_tune_neural_ode_whole_brain,
        fit_neural_ode_derivatives,
        fit_neural_ode_trajectories,
        make_horizon_curriculum,
    )

    HAS_CPP = bool(_cpp.cpp_executor_supported())
except ImportError:
    HAS_CPP = False


pytestmark = pytest.mark.skipif(not HAS_CPP, reason="TVB _cpp extension not built")


def _tiny_connectivity(
    n_regions: int = 4, speed: float = 4.0, dt: float = 0.1
) -> connectivity.Connectivity:
    rng = np.random.default_rng(7)
    w = rng.uniform(0.05, 0.3, size=(n_regions, n_regions))
    np.fill_diagonal(w, 0.0)
    d = rng.uniform(10.0, 40.0, size=(n_regions, n_regions))
    np.fill_diagonal(d, 0.0)
    conn = connectivity.Connectivity(
        weights=w,
        tract_lengths=d,
        region_labels=np.array([f"R{i}" for i in range(n_regions)]),
        centres=rng.normal(0.0, 20.0, size=(n_regions, 3)),
        speed=np.array([speed]),
    )
    conn.configure()
    conn.set_idelays(dt)
    return conn


def test_neural_ode_defaults_serialization_and_layer_roundtrip(tmp_path):
    m = NeuralODE()
    m.configure()
    assert m.nvar == 2
    assert m.n_cvar == 1
    assert m.n_parm == 0
    assert m.weights.shape == (m.total_weights,)

    layers = m.unpack_layers()
    repacked = m.pack_layers(layers)
    np.testing.assert_array_equal(repacked, m.weights)

    # Save / load roundtrip with normalization and conditioning params
    m2 = NeuralODE.from_model(
        MontbrioPazoRoxin(), param_names=("tau",), hidden_dims=(12, 8), activation="tanh"
    )
    m2.set_normalization(
        in_mean=np.linspace(-0.2, 0.5, m2.in_dim),
        in_std=np.linspace(0.5, 1.5, m2.in_dim),
        out_scale=np.array([1.2, 0.8]),
        out_bias=np.array([0.05, -0.05]),
    )
    m2.set_param("tau", np.array([1.75]))
    npz_path = tmp_path / "node_weights.npz"
    m2.save_weights(str(npz_path))

    m3 = NeuralODE.from_model(
        MontbrioPazoRoxin(), param_names=("tau",), hidden_dims=(12, 8), activation="tanh", seed=99
    )
    m3.load_weights(str(npz_path))
    np.testing.assert_allclose(m3.weights, m2.weights, atol=0.0)
    np.testing.assert_allclose(m3.in_mean, m2.in_mean, atol=0.0)
    np.testing.assert_allclose(m3.in_inv_std, m2.in_inv_std, atol=0.0)
    np.testing.assert_allclose(m3.out_scale, m2.out_scale, atol=0.0)
    np.testing.assert_allclose(m3.out_bias, m2.out_bias, atol=0.0)
    np.testing.assert_allclose(m3.get_param("tau"), m2.get_param("tau"), atol=0.0)


@pytest.mark.parametrize("activation", ["tanh", "silu", "leaky_relu", "softplus", "elu"])
@pytest.mark.parametrize("with_norm", [False, True])
def test_dfun_python_vs_cpp_parity_all_activations(activation, with_norm):
    rng = np.random.default_rng(123)
    m = NeuralODE(
        state_variables=("r", "V"),
        cvar=np.array([0], dtype=np.int32),
        param_names=("tau", "eta"),
        param_values={
            "tau": np.linspace(1.0, 2.5, 11),
            "eta": np.linspace(-3.0, -1.0, 11),
        },
        hidden_dims=(16, 12),
        activation=activation,
        seed=17,
    )
    if with_norm:
        m.set_normalization(
            in_mean=rng.normal(0.0, 0.3, size=m.in_dim),
            in_std=rng.uniform(0.5, 2.0, size=m.in_dim),
            out_scale=rng.uniform(0.5, 1.5, size=m.nvar),
            out_bias=rng.normal(0.0, 0.1, size=m.nvar),
        )
    m.configure()

    # n_nodes = 11 exercises 8-wide tile + 3-node tail in C++ W=1 kernel
    x = rng.normal(0.0, 0.8, size=(2, 11, 2))
    c = rng.normal(0.0, 0.4, size=(1, 11, 2))
    dx_py = m.dfun(x, c)
    dx_cpp = eval_model_dfun(m, x, c)
    np.testing.assert_allclose(dx_cpp, dx_py, rtol=1e-5, atol=1e-6)


def test_classic_simulator_python_vs_cpp_parity():
    conn = _tiny_connectivity(n_regions=5, speed=4.0)
    m_py = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        hidden_dims=(16, 16),
        activation="silu",
        seed=21,
    )
    m_py.set_param("tau", np.linspace(1.0, 2.0, 5))

    m_cpp = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        hidden_dims=(16, 16),
        activation="silu",
        seed=21,
    )
    m_cpp.set_param("tau", np.linspace(1.0, 2.0, 5))

    ic = np.zeros((conn.horizon, 2, 5, 1), dtype=np.float64)
    ic[:, 0, :, :] = 0.25
    ic[:, 1, :, :] = -1.2

    sim_py = simulator.Simulator(
        model=m_py,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.3])),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(monitors.TemporalAverage(period=0.5),),
        initial_conditions=ic.copy(),
        backend="python",
    ).configure()

    sim_cpp = simulator.Simulator(
        model=m_cpp,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.3])),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(monitors.TemporalAverage(period=0.5),),
        initial_conditions=ic.copy(),
        backend="cpp",
    ).configure()

    ok, reasons = check_classic_cpp_support(sim_cpp)
    assert ok, f"Classic C++ support failed: {reasons}"

    (t_py, y_py), = sim_py.run(simulation_length=10.0)
    (t_cpp, y_cpp), = sim_cpp.run(simulation_length=10.0)

    np.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_cpp, y_py, rtol=1e-4, atol=1e-5)


def test_mosaic_simulator_and_sweep_runner_parity():
    conn = _tiny_connectivity(n_regions=4, speed=5.0)
    m = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(12, 12),
        activation="tanh",
        seed=31,
    )
    m.set_param("tau", np.array([1.2]))

    def _make_net(tau_val: float) -> NetworkSet:
        mm = NeuralODE.from_model(
            MontbrioPazoRoxin(),
            param_names=("tau",),
            cvar=np.array([0], dtype=np.int32),
            hidden_dims=(12, 12),
            activation="tanh",
            seed=31,
        )
        mm.set_param("tau", np.array([tau_val]))
        sn = Subnetwork(
            name="ctx",
            model=mm,
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=4,
            projections=[
                IntraProjection(
                    weights=sparse.csr_matrix(conn.weights),
                    lengths=sparse.csr_matrix(conn.tract_lengths),
                    cv=5.0,
                    dt=0.1,
                    cfun=mcoupling.Linear(a=np.array([0.2])),
                    source_cvar=np.array([0]),
                    target_cvar=np.array([0]),
                )
            ],
        )
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    ns_py = _make_net(1.2)
    ns_cpp = _make_net(1.2)
    avail = ns_cpp.available_sweep_params()
    assert "ctx.tau" in avail["model"]

    x0 = [np.array([[[0.2], [0.3], [0.4], [0.5]], [[-1.0], [-0.8], [-0.6], [-0.4]]], dtype=np.float64)]
    msim_py = MosaicSimulator(
        nets=ns_py,
        monitors=[monitors.Raw()],
        simulation_length=4.0,
        backend="python",
    )
    msim_py.configure()
    msim_cpp = MosaicSimulator(
        nets=ns_cpp,
        monitors=[monitors.Raw()],
        simulation_length=4.0,
        backend="cpp",
    )
    msim_cpp.configure()
    (t_py, y_py), = msim_py.run(initial_conditions=[x0[0].copy()])
    (t_cpp, y_cpp), = msim_cpp.run(initial_conditions=[x0[0].copy()])
    np.testing.assert_allclose(y_cpp, y_py, rtol=1e-4, atol=1e-5)

    # Sweep tau over 4 values via CppBackend sweep
    from tvb.simulator.backend.cpp import CppBackend

    sres = CppBackend().sweep(
        ns_cpp,
        params={"ctx.tau": np.array([1.2, 1.5, 1.8, 2.1])},
        nstep=40,
        monitor="raw",
        initial_states=[x0[0].astype(np.float32)],
        width=4,
        n_workers=1,
    )
    # Row 0 (tau=1.2) must match single-run C++ trajectory
    ctx_raw = sres.raw["ctx"]
    np.testing.assert_allclose(ctx_raw[0], y_cpp, rtol=1e-5, atol=1e-6)
    # Different tau rows should differ
    assert np.max(np.abs(ctx_raw[0] - ctx_raw[3])) > 1e-4


def test_eval_neural_ode_vjp_and_jacobian_vs_fd():
    m = NeuralODE(
        state_variables=("r", "V"),
        cvar=np.array([0], dtype=np.int32),
        param_names=("tau",),
        param_values={"tau": np.array([1.5])},
        hidden_dims=(10, 8),
        activation="silu",
        seed=5,
    )
    m.set_normalization(
        in_mean=np.array([0.1, -0.2, 0.3, 1.2]),
        in_std=np.array([0.8, 1.1, 0.7, 0.5]),
        out_scale=np.array([1.3, 0.9]),
        out_bias=np.array([0.01, -0.02]),
    )
    spec = m.to_neural_ode_spec()
    x = np.array([[[0.2], [0.6]], [[-0.5], [0.3]]], dtype=np.float64)
    c = np.array([[[0.4], [-0.1]]], dtype=np.float64)
    p = np.array([[1.2], [1.9]], dtype=np.float64)
    adj_dx = np.array([[[0.7], [-0.3]], [[0.5], [0.2]]], dtype=np.float32)

    jac = _cpp.ir.eval_neural_ode_jacobian(spec, x, c=c, params=p, wrt="all", dtype="float64")
    vjp = _cpp.ir.eval_neural_ode_vjp(
        spec, x.astype(np.float32), adj_dx, c=c.astype(np.float32), params=p.astype(np.float32)
    )

    # Check VJP vs Jacobian contraction
    for j in range(2):
        ref_x = jac["J_x"][j, 0].T @ adj_dx[:, j, 0]
        ref_c = jac["J_c"][j, 0].T @ adj_dx[:, j, 0]
        ref_p = jac["J_p"][j, 0].T @ adj_dx[:, j, 0]
        np.testing.assert_allclose(vjp["adj_x"][:, j, 0], ref_x, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(vjp["adj_c"][:, j, 0], ref_c, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(vjp["adj_p"][j], ref_p, rtol=1e-4, atol=1e-5)

    # Check weight VJP vs central FD
    eps = 1e-4
    for wi in (0, 17, len(m.weights) - 1):
        wp = m.weights.copy()
        wm = m.weights.copy()
        wp[wi] += eps
        wm[wi] -= eps
        sp_p = m.to_neural_ode_spec()
        sp_p.weights = wp
        sp_m = m.to_neural_ode_spec()
        sp_m.weights = wm
        dx_p = _cpp.ir.eval_neural_ode_jacobian(sp_p, x, c=c, params=p, wrt="state", dtype="float64")["dx"]
        dx_m = _cpp.ir.eval_neural_ode_jacobian(sp_m, x, c=c, params=p, wrt="state", dtype="float64")["dx"]
        fd = float(np.sum(adj_dx * (dx_p - dx_m)) / (2.0 * eps))
        assert np.isclose(vjp["adj_weights"][wi], fd, rtol=1e-3, atol=1e-4)


def test_fit_problem_and_shooting_gradients_and_freeze_unfreeze():
    conn = _tiny_connectivity(n_regions=3, speed=4.0, dt=0.2)
    m = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(8, 8),
        activation="tanh",
        seed=11,
    )
    m.set_param("tau", np.array([1.4]))

    ic = np.zeros((conn.horizon, 2, 3, 1), dtype=np.float64)
    ic[:, 0, :, :] = 0.3
    ic[:, 1, :, :] = -0.8

    sim = simulator.Simulator(
        model=m,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.25])),
        integrator=integrators.HeunDeterministic(dt=0.2),
        monitors=(monitors.Raw(),),
        initial_conditions=ic,
        backend="cpp",
    ).configure()

    cat = available_fit_params(sim)
    assert "classic.weights" in cat["model"]
    assert "classic.tau" in cat["model"]

    # Generate synthetic target with slightly perturbed weights & tau
    (_, y_true), = sim.run(simulation_length=4.0)

    prob = FitProblem(
        sim,
        targets=[TrajectoryTarget(monitor_idx=0, target_data=y_true)],
        params=[
            FitParameter("model.weights"),
            FitParameter("classic.tau", bounds=(0.5, 4.0)),
            FitParameter("coupling.a", bounds=(0.01, 2.0)),
            FitParameter("cv", bounds=(1.0, 10.0)),
        ],
        priors=[GaussianPrior("model.weights", mean=0.0, std=2.0)],
        n_steps=20,
    )
    z0 = prob.initial_z()
    rng = np.random.default_rng(19)
    z_pert = z0 + rng.normal(0.0, 0.05, size=z0.shape)
    loss0, grad0 = prob.loss_and_grad(z_pert)
    assert np.isfinite(loss0)
    assert np.all(np.isfinite(grad0))

    # Central FD check across weight indices + tau + G + cv
    eps = 1e-3
    check_idx = [0, 25, len(m.weights) - 1, len(m.weights), len(m.weights) + 1, len(m.weights) + 2]
    for idx in check_idx:
        zp = z_pert.copy()
        zm = z_pert.copy()
        zp[idx] += eps
        zm[idx] -= eps
        lp = prob.evaluate(zp, compute_grad=False).loss
        lm = prob.evaluate(zm, compute_grad=False).loss
        fd = (lp - lm) / (2.0 * eps)
        assert np.isclose(grad0[idx], fd, rtol=3e-2, atol=1e-3), (
            f"idx={idx}: analytical={grad0[idx]} vs fd={fd}"
        )

    # Freeze weights and verify only tau/G/cv update in AdamWOptimizer
    prob.freeze(["model.weights"])
    res_frozen = AdamWOptimizer(lr=5e-2, max_grad_norm=5.0).run(prob, z0=z_pert, n_steps=5)
    np.testing.assert_array_equal(
        res_frozen.z[: len(m.weights)], z_pert[: len(m.weights)]
    )
    assert not np.allclose(res_frozen.z[len(m.weights) :], z_pert[len(m.weights) :])

    # ShootingProblem with NeuralODE weights
    sprob = ShootingProblem(
        sim,
        target_data=y_true,
        params=[FitParameter("classic.weights"), FitParameter("classic.tau", bounds=(0.5, 4.0))],
        n_windows=2,
        continuity_weight=1.0,
    )
    sz0 = sprob.initial_z()
    sz_p = sz0 + rng.normal(0.0, 0.02, size=sz0.shape)
    sloss, sgrad = sprob.loss_and_grad(sz_p)
    assert np.isfinite(sloss)
    assert np.all(np.isfinite(sgrad))
    for idx in (3, len(m.weights)):
        zp = sz_p.copy()
        zm = sz_p.copy()
        zp[idx] += eps
        zm[idx] -= eps
        fd = (
            sprob.evaluate(zp, compute_grad=False).loss
            - sprob.evaluate(zm, compute_grad=False).loss
        ) / (2.0 * eps)
        assert np.isclose(sgrad[idx], fd, rtol=3e-2, atol=1e-3)


def test_end_to_end_mpr_recovery_from_time_series_and_whole_brain_run():
    """Simulate MontbrioPazoRoxin -> recover via NeuralODE from time series -> run whole-brain."""
    # 1. Simulate ground-truth MPR trajectories across (c, tau, r0)
    dt = 0.05
    n_steps = 120
    rng = np.random.default_rng(42)
    n_train = 32
    cs = rng.uniform(0.0, 1.5, size=n_train)
    taus = rng.uniform(1.0, 2.5, size=n_train)
    r0s = rng.uniform(0.05, 0.8, size=n_train)

    def _sim_mpr_batch(c_vals, tau_vals, r0_vals):
        n_batch = len(c_vals)
        mpr = MontbrioPazoRoxin(tau=tau_vals.astype(np.float64), cr=np.array([1.0]), cv=np.array([0.0]))
        mpr.configure()
        ir = _cpp.ir
        sn = ir.SubnetSpec()
        sn.name = "mpr"
        sn.model_name = "MontbrioPazoRoxin"
        sn.n_nodes = n_batch
        sn.n_modes = 1
        sn.dt = dt
        sn.integrator = ir.IntegratorKind.Heun
        from tvb.simulator.backend.cpp.ir_adapters import pack_model_params

        sn.params = pack_model_params(mpr, n_batch).ravel()
        sn.sv_lo = np.array([0.0, np.nan], dtype=np.float32)
        sn.sv_hi = np.array([np.nan, np.nan], dtype=np.float32)
        st = ir.StimSpec()
        st.target = ir.StimTarget.CouplingSlot
        st.target_indices = [0]
        st.spatial_weights = c_vals.astype(np.float32)
        st.use_analytic_temporal = True
        st.temporal_eq = ir.EquationSpec(ir.EquationKind.Linear, [0.0, 1.0])
        st.stim_dt = dt
        st.stim_t0 = 0.0
        sn.stimuli = [st]

        ns = ir.NetworkSpec()
        ns.profile = ir.ScientificProfile.UnifiedV2
        ns.subnets = [sn]
        ms = ir.MonitorSpec()
        ms.kind = ir.MonitorKind.Raw
        ms.scope = ir.MonitorScope.Global
        ms.subnet_idx = 0
        ms.period = dt
        net = ir.compile_network(ns)
        plan = ir.plan_monitors(net, [ms])
        x0 = np.zeros((2, n_batch, 1), dtype=np.float32)
        x0[0, :, 0] = r0_vals.astype(np.float32)
        x0[1, :, 0] = -2.0
        runner = ir.IrRunner(net, plan)
        runner.set_initial_state(0, x0)
        (_, y_out), = runner.run(n_steps)
        return np.concatenate([x0[np.newaxis, ...], y_out], axis=0)  # (n_steps+1, 2, B, 1)

    train_traj = _sim_mpr_batch(cs, taus, r0s)  # (T, 2, B, 1)
    train_dx = estimate_time_derivatives(train_traj, dt, order=4)

    # 2. Fit NeuralODE purely from time series (Stage 1 derivs + Stage 2 ODE rollout)
    node_model = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(24, 24),
        activation="silu",
        seed=42,
    )
    res1 = fit_neural_ode_derivatives(
        node_model,
        train_traj,
        train_dx,
        coupling=cs[:, np.newaxis],
        params=taus[:, np.newaxis],
        auto_normalize=True,
        lr=1.5e-2,
        n_steps=400,
        weight_decay=1e-5,
    )
    assert res1.success
    assert res1.loss < 5e-2

    res2 = fit_neural_ode_trajectories(
        node_model,
        train_traj,
        dt,
        coupling=cs[:, np.newaxis],
        params=taus[:, np.newaxis],
        integrator="heun",
        horizons=(30, 60, n_steps),
        lr=2e-3,
        n_steps=(30, 30, 40),
        weight_decay=1e-5,
    )
    assert res2.success
    assert res2.loss < 2e-2

    # 3. Validate on held-out (c, tau, r0)
    c_test = np.array([0.35, 1.15])
    tau_test = np.array([1.25, 2.15])
    r0_test = np.array([0.25, 0.55])
    true_test = _sim_mpr_batch(c_test, tau_test, r0_test)

    # Roll out learned NeuralODE on held-out conditions
    from tvb.simulator.fit.neural_ode import _build_batch_ode_network

    net_n, plan_n = _build_batch_ode_network(
        node_model, 2, dt, _cpp.ir.IntegratorKind.Heun, c_test[:, np.newaxis], tau_test[:, np.newaxis]
    )
    x0_t = true_test[0].astype(np.float32)
    r_n = _cpp.ir.IrRunner(net_n, plan_n)
    r_n.set_initial_state(0, x0_t)
    (_, pred_out), = r_n.run(n_steps)
    pred_test = np.concatenate([x0_t[np.newaxis, ...], pred_out], axis=0)

    ss_res = float(np.sum((pred_test - true_test) ** 2))
    ss_tot = float(np.sum((true_test - np.mean(true_test, axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.95, f"Expected held-out R^2 > 0.95, got {r2:.4f}"

    # 4. Run learned NeuralODE as a coupled whole-brain model on Connectivity
    conn = _tiny_connectivity(n_regions=8, speed=4.0, dt=dt)
    node_model.set_param("tau", np.array([1.5]))
    ic = np.zeros((conn.horizon, 2, 8, 1), dtype=np.float64)
    ic[:, 0, :, :] = 0.2
    ic[:, 1, :, :] = -2.0

    sim_node = simulator.Simulator(
        model=node_model,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.15])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.TemporalAverage(period=0.5),),
        initial_conditions=ic.copy(),
        backend="cpp",
    ).configure()
    (t_wb, y_wb), = sim_node.run(simulation_length=10.0)
    assert y_wb.shape == (20, 2, 8, 1)
    assert np.all(np.isfinite(y_wb))
    assert np.all(y_wb[:, 0, :, :] >= 0.0)  # inherited r >= 0 boundary preserved


def test_from_scratch_curriculum_and_time_varying_coupling():
    """Train a NeuralODE from scratch (no Stage 1) with horizons='auto', auto_normalize, and c(t)."""
    sched = make_horizon_curriculum(60)
    assert sched == (5, 10, 20, 40, 60)

    dt = 0.05
    n_steps = 60
    n_batch = 8
    rng = np.random.default_rng(101)
    t_grid = np.arange(n_steps, dtype=np.float32) * dt
    # Distinct time-varying sinusoidal coupling c(t) for each trajectory: shape (n_steps, 1, B)
    amps = rng.uniform(0.2, 1.0, size=(1, 1, n_batch)).astype(np.float32)
    freqs = rng.uniform(0.3, 1.2, size=(1, 1, n_batch)).astype(np.float32)
    c_t = (0.5 + amps * np.sin(2.0 * np.pi * freqs * t_grid[:, None, None])).astype(np.float32)
    taus = rng.uniform(1.1, 2.2, size=(n_batch, 1)).astype(np.float32)

    # Simulate ground-truth trajectories with a teacher NeuralODE driven by c(t)
    teacher = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(12, 12),
        activation="tanh",
        seed=7,
    )
    from tvb.simulator.fit.neural_ode import _build_batch_ode_network

    net_t, plan_t = _build_batch_ode_network(
        teacher, n_batch, dt, _cpp.ir.IntegratorKind.Heun, c_t, taus, n_steps_hint=n_steps
    )
    x0 = np.zeros((2, n_batch, 1), dtype=np.float32)
    x0[0, :, 0] = rng.uniform(0.1, 0.6, size=n_batch)
    x0[1, :, 0] = rng.uniform(-1.5, -0.3, size=n_batch)
    rt = _cpp.ir.IrRunner(net_t, plan_t)
    rt.set_initial_state(0, x0)
    (_, y_out), = rt.run(n_steps)
    traj = np.concatenate([x0[np.newaxis, ...], y_out], axis=0)

    # Train a fresh student NeuralODE from scratch using growing-horizon curriculum + auto_normalize
    student = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(16, 16),
        activation="silu",
        seed=23,
    )
    assert student.in_mean is None
    res = fit_neural_ode_trajectories(
        student,
        traj,
        dt,
        coupling=c_t,
        params=taus,
        integrator="heun",
        horizons="auto",
        auto_normalize=True,
        lr=(1.5e-2, 1.0e-2, 6e-3, 3e-3, 2e-3),
        n_steps=(20, 20, 25, 25, 35),
        max_grad_norm=5.0,
    )
    assert student.in_mean is not None
    assert student.out_scale is not None
    assert res.success
    assert np.isfinite(res.loss)
    assert res.loss < 5e-3, f"From-scratch curriculum did not converge: loss={res.loss}"


def test_layer_selective_freezing_adamw_lr_groups_and_whole_brain_finetune():
    """Verify layer-selective freezing, per-group AdamW LRs, and fine_tune_neural_ode_whole_brain."""
    conn = _tiny_connectivity(n_regions=5, speed=4.0, dt=0.1)
    ic = np.zeros((conn.horizon, 2, 5, 1), dtype=np.float64)
    ic[:, 0, :, :] = 0.25
    ic[:, 1, :, :] = -1.2

    def _make_sim(model_inst, g_val: float):
        s = simulator.Simulator(
            model=model_inst,
            connectivity=conn,
            coupling=coupling.Linear(a=np.array([g_val])),
            integrator=integrators.HeunDeterministic(dt=0.1),
            monitors=(monitors.Raw(),),
            initial_conditions=ic.copy(),
            backend="cpp",
        )
        s.configure()
        return s

    # Target network: slightly shifted G and perturbed output head weights
    m_true = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(10, 10),
        activation="tanh",
        seed=13,
    )
    m_true.set_param("tau", np.array([1.5]))
    w_init = m_true.weights.copy()

    # Perturb ONLY the output layer (-1) to synthesize a "network/empirical shift"
    head_sl = m_true.layer_weight_slice(-1)
    assert head_sl.stop == m_true.total_weights
    w_shifted = w_init.copy()
    rng = np.random.default_rng(55)
    w_shifted[head_sl] += rng.normal(0.0, 0.2, size=head_sl.stop - head_sl.start).astype(np.float32)
    m_true.set_weights(w_shifted)
    sim_true = _make_sim(m_true, g_val=0.45)
    (_, y_target), = sim_true.run(simulation_length=3.0)

    # Pre-trained student starts at unshifted weights + wrong G=0.25
    m_student = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(10, 10),
        activation="tanh",
        seed=13,
    )
    m_student.set_param("tau", np.array([1.5]))
    sim_student = _make_sim(m_student, g_val=0.25)

    # 1) Direct FitProblem check of set_neural_ode_trainable_layers + AdamWOptimizer lr_multipliers
    prob = FitProblem(
        sim_student,
        targets=[TrajectoryTarget(monitor_idx=0, target_data=y_target)],
        params=[
            FitParameter("model.weights"),
            FitParameter("coupling.a", bounds=(0.05, 1.5)),
        ],
        n_steps=30,
    )
    prob.set_neural_ode_trainable_layers("model.weights", (-1,))
    z0 = prob.initial_z()
    loss_before = prob.evaluate(z0, compute_grad=False).loss
    res_direct = AdamWOptimizer(
        lr=3e-2, lr_multipliers={"model.weights": 0.2}, max_grad_norm=5.0
    ).run(prob, z0=z0, n_steps=15)
    assert res_direct.loss < loss_before
    # Hidden layers must be bit-exact unchanged; output layer & coupling.a must have moved
    w_after_direct = np.asarray(res_direct.params["model.weights"], dtype=np.float32)
    np.testing.assert_array_equal(w_after_direct[: head_sl.start], w_init[: head_sl.start])
    assert not np.allclose(w_after_direct[head_sl], w_init[head_sl])
    assert not np.isclose(float(res_direct.params["coupling.a"][0]), 0.25)

    # 2) High-level fine_tune_neural_ode_whole_brain helper with macro warm-up + head-only joint fit + anchor prior
    res_ft = fine_tune_neural_ode_whole_brain(
        sim_student,
        targets=[TrajectoryTarget(monitor_idx=0, target_data=y_target)],
        extra_params=[FitParameter("coupling.a", bounds=(0.05, 1.5))],
        trainable_layers=(-1,),
        anchor_std=0.2,
        anchor_weight=1e-3,
        warmup_macro_steps=15,
        joint_steps=40,
        lr_macro=4e-2,
        lr_weights=1.5e-2,
        max_grad_norm=5.0,
        polish_lbfgs=True,
        lbfgs_maxiter=15,
        update_model=True,
        n_steps=30,
    )
    assert res_ft.success
    assert res_ft.data_loss < loss_before * 0.05
    # In-place update_model=True applied fitted weights cleanly; hidden layers still bit-exact
    np.testing.assert_allclose(
        m_student.weights, np.asarray(res_ft.params["model.weights"], dtype=np.float32)
    )
    np.testing.assert_array_equal(m_student.weights[: head_sl.start], w_init[: head_sl.start])
    assert float(res_ft.params["coupling.a"][0]) > 0.28

    # Passing canonical "classic.weights" inside extra_params must not trigger a duplicate-target error
    sim_student2 = _make_sim(m_student, g_val=0.35)
    res_alias = fine_tune_neural_ode_whole_brain(
        sim_student2,
        targets=[TrajectoryTarget(monitor_idx=0, target_data=y_target)],
        extra_params=[
            FitParameter("classic.weights"),
            FitParameter("coupling.a", bounds=(0.05, 1.5)),
        ],
        trainable_layers=(-1,),
        warmup_macro_steps=0,
        joint_steps=5,
        update_model=False,
        n_steps=30,
    )
    assert res_alias.success
    assert "classic.weights" in res_alias.params


def test_review_edge_cases_huber_nonmutation_serialization_validation_and_local_coupling(tmp_path):
    """Cover review edge cases: weighted Huber+L-BFGS, update_model=False, load_weights/from_npz,
    input validation, and n_lc_channels > 0 Python vs C++ dfun + AdjointRunner parity."""
    # 1) load_weights validates architecture metadata, clears stale normalization, and from_npz round-trips
    m_norm = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(10, 8),
        activation="silu",
        seed=5,
    )
    m_norm.set_normalization(
        in_mean=np.zeros(m_norm.in_dim),
        in_std=np.ones(m_norm.in_dim) * 2.0,
        out_scale=np.array([1.5, 0.7]),
        out_bias=np.array([0.1, -0.1]),
    )
    m_norm.set_param("tau", np.array([1.8]))
    p_norm = tmp_path / "with_norm.npz"
    m_norm.save_weights(str(p_norm))

    m_rebuilt = NeuralODE.from_npz(str(p_norm))
    assert m_rebuilt.hidden_dims == m_norm.hidden_dims
    assert m_rebuilt.activation == m_norm.activation
    assert m_rebuilt.param_names == m_norm.param_names
    np.testing.assert_allclose(m_rebuilt.weights, m_norm.weights)
    np.testing.assert_allclose(m_rebuilt.in_inv_std, m_norm.in_inv_std)
    np.testing.assert_allclose(m_rebuilt.get_param("tau"), np.array([1.8]))

    # Save an unnormalized model and load into m_norm -> stale normalization must be cleared
    m_plain = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(10, 8),
        activation="silu",
        seed=9,
    )
    p_plain = tmp_path / "plain.npz"
    m_plain.save_weights(str(p_plain))
    m_norm.load_weights(str(p_plain))
    assert m_norm.in_mean is None
    assert m_norm.out_scale is None

    # Mismatched activation / hidden_dims must raise ValueError
    m_wrong_act = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(10, 8),
        activation="tanh",
        seed=9,
    )
    with pytest.raises(ValueError, match="activation"):
        m_wrong_act.load_weights(str(p_plain))

    # 2) NeuralODE.dfun rejects undersized coupling channels and accepts list state_variables
    m_2c = NeuralODE(
        state_variables=("x0", "x1"),
        cvar=np.array([0, 1], dtype=np.int32),
        hidden_dims=(8,),
        seed=3,
    )
    with pytest.raises(ValueError, match="coupling shape"):
        m_2c.dfun(np.zeros((2, 3, 1)), np.zeros((1, 3, 1)))
    dx_list = m_2c.dfun([[0.1, 0.2], [-0.3, 0.4]], np.zeros((2, 2)))
    assert dx_list.shape == (2, 2)
    assert np.all(np.isfinite(dx_list))

    # 3) auto_normalize=True with update_model=False must not mutate weights OR normalization
    rng = np.random.default_rng(77)
    traj = rng.normal(0.0, 0.5, size=(12, 2, 4, 1)).astype(np.float64)
    dx_t = estimate_time_derivatives(traj, 0.1, order=4)
    c_b = np.full((4, 1), 0.2, dtype=np.float32)
    p_b = np.full((4, 1), 1.5, dtype=np.float32)

    m_ro = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(8,),
        seed=17,
    )
    w_orig = m_ro.weights.copy()
    res_s1_ro = fit_neural_ode_derivatives(
        m_ro, traj, dx_t, coupling=c_b, params=p_b,
        auto_normalize=True, n_steps=5, update_model=False,
    )
    assert m_ro.in_mean is None
    assert m_ro.out_scale is None
    np.testing.assert_array_equal(m_ro.weights, w_orig)
    assert "normalization" in res_s1_ro.extra

    res_s2_ro = fit_neural_ode_trajectories(
        m_ro, traj, 0.1, coupling=c_b, params=p_b,
        horizons=(5, 11), auto_normalize=True, loss="huber",
        svar_weights=np.array([2.0, 0.5]),
        n_steps=(3, 3), polish_lbfgs=True, lbfgs_maxiter=5,
        update_model=False,
    )
    assert res_s2_ro.success
    assert np.isfinite(res_s2_ro.loss)
    assert m_ro.in_mean is None
    assert m_ro.out_scale is None
    np.testing.assert_array_equal(m_ro.weights, w_orig)
    assert "normalization" in res_s2_ro.extra

    # 4) C++ neural_ode_deriv_loss_grad rejects negative l2_reg and invalid sample_weights
    spec_ro = m_ro.to_neural_ode_spec()
    x2 = np.zeros((4, 2), dtype=np.float32)
    y2 = np.ones((4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="l2_reg"):
        _cpp.fit.neural_ode_deriv_loss_grad(spec_ro, m_ro.weights, x2, y2, l2_reg=-1.0)
    with pytest.raises(ValueError, match="sample_weights"):
        _cpp.fit.neural_ode_deriv_loss_grad(
            spec_ro, m_ro.weights, x2, y2, sample_weights=np.array([1.0, -0.5, 1.0, 1.0], dtype=np.float32)
        )
    with pytest.raises(ValueError, match="sum"):
        _cpp.fit.neural_ode_deriv_loss_grad(
            spec_ro, m_ro.weights, x2, y2, sample_weights=np.zeros(4, dtype=np.float32)
        )

    # 5) NeuralODE with n_lc_channels > 0: Python vs C++ dfun + AdjointRunner weight gradient FD check
    m_lc = NeuralODE(
        state_variables=("x0", "x1"),
        cvar=np.array([0], dtype=np.int32),
        n_lc_channels=1,
        hidden_dims=(8, 6),
        activation="tanh",
        seed=29,
    )
    x_lc = np.array([[[0.2], [-0.4], [0.5]], [[0.1], [0.3], [-0.2]]], dtype=np.float64)
    c_lc = np.array([[[0.15], [-0.05], [0.25]]], dtype=np.float64)
    lc_mat = np.array([[0.0, 0.3, 0.1], [0.3, 0.0, 0.2], [0.1, 0.2, 0.0]], dtype=np.float64)
    # Python dfun uses elementwise local_coupling * x3[0] for scalar or sparse/dense matrix
    lc_vec = (lc_mat @ x_lc[0, :, 0]).reshape(1, 3, 1).astype(np.float32)
    dx_cpp_lc = _cpp.ir.eval_neural_ode_dfun(
        m_lc.to_neural_ode_spec(),
        x_lc.astype(np.float32),
        c=c_lc.astype(np.float32),
        lc=lc_vec,
    )
    # Build CSR LocalCouplingSpec on C++ IR and verify AdjointRunner weight gradient vs central FD
    ir = _cpp.ir
    lc_csr = sparse.csr_matrix(lc_mat.astype(np.float32))
    sn = ir.SubnetSpec()
    sn.name = "surf"
    sn.model_name = "NeuralODE"
    sn.model_id = 13
    sn.n_nodes = 3
    sn.n_modes = 1
    sn.dt = 0.1
    sn.integrator = ir.IntegratorKind.Heun
    sn.neural_ode = m_lc.to_neural_ode_spec()
    lcs = ir.LocalCouplingSpec()
    lcs.weights = lc_csr.data.astype(np.float32)
    lcs.indices = lc_csr.indices.astype(np.int32)
    lcs.indptr = lc_csr.indptr.astype(np.int32)
    src = ir.LocalSourceTerm()
    src.kind = ir.LocalSourceKind.StateVar
    src.svar_a = 0
    lcs.sources = [src]
    sn.local_coupling = lcs
    ns = ir.NetworkSpec()
    ns.profile = ir.ScientificProfile.UnifiedV2
    ns.subnets = [sn]
    ms = ir.MonitorSpec()
    ms.kind = ir.MonitorKind.Raw
    ms.scope = ir.MonitorScope.Global
    ms.subnet_idx = 0
    ms.period = 0.1
    net_lc = ir.compile_network(ns)
    plan_lc = ir.plan_monitors(net_lc, [ms])

    # Confirm Python dfun matches C++ when local_coupling is a scalar applied to x[0]
    dx_py_scalar_lc = m_lc.dfun(x_lc, c_lc, local_coupling=0.5)
    dx_cpp_scalar_lc = _cpp.ir.eval_neural_ode_dfun(
        m_lc.to_neural_ode_spec(),
        x_lc.astype(np.float32),
        c=c_lc.astype(np.float32),
        lc=(0.5 * x_lc[:1]).astype(np.float32),
    )
    np.testing.assert_allclose(dx_cpp_scalar_lc, dx_py_scalar_lc, rtol=1e-5, atol=1e-6)
    assert dx_cpp_lc.shape == (2, 3, 1)

    # AdjointRunner gradient through local_coupling + NeuralODE weights vs central FD
    x0_lc = x_lc.astype(np.float32)
    cfg = ir.AdjointConfig(
        n_steps=8,
        initial_states=[x0_lc],
        want_grad_initial_states=True,
        want_grad_neural_ode_weights=True,
    )
    ar = ir.AdjointRunner(net_lc, plan_lc, cfg)
    fwd = ar.forward()
    y_out = np.asarray(fwd.outputs[0][1], dtype=np.float64)
    adj_res = ar.backward_from_forward([], [np.ones_like(y_out, dtype=np.float32)])
    gw_lc = np.asarray(adj_res.grad_neural_ode_weights[0], dtype=np.float64)
    gx0_lc = np.asarray(adj_res.grad_initial_states[0], dtype=np.float64)

    eps = 1e-3
    w_base = m_lc.weights.copy()
    for wi in (0, 20, len(w_base) - 1):
        wp, wm = w_base.copy(), w_base.copy()
        wp[wi] += eps
        wm[wi] -= eps
        cp = ir.AdjointConfig(
            n_steps=8, initial_states=[x0_lc],
            neural_ode_weight_overrides=[ir.SubnetFloatOverride(0, wp)],
            want_grad_neural_ode_weights=False, want_grad_initial_states=False,
        )
        cm = ir.AdjointConfig(
            n_steps=8, initial_states=[x0_lc],
            neural_ode_weight_overrides=[ir.SubnetFloatOverride(0, wm)],
            want_grad_neural_ode_weights=False, want_grad_initial_states=False,
        )
        lp = float(np.sum(ir.AdjointRunner(net_lc, plan_lc, cp).forward().outputs[0][1]))
        lm = float(np.sum(ir.AdjointRunner(net_lc, plan_lc, cm).forward().outputs[0][1]))
        fd = (lp - lm) / (2.0 * eps)
        assert np.isclose(gw_lc[wi], fd, rtol=3e-2, atol=1e-3)

    # Also verify x0 gradient (which flows through local_coupling VJP!)
    xp, xm = x0_lc.copy(), x0_lc.copy()
    xp[0, 1, 0] += eps
    xm[0, 1, 0] -= eps
    lp_x = float(np.sum(ir.AdjointRunner(net_lc, plan_lc, ir.AdjointConfig(n_steps=8, initial_states=[xp], want_grad_initial_states=False, want_grad_neural_ode_weights=False)).forward().outputs[0][1]))
    lm_x = float(np.sum(ir.AdjointRunner(net_lc, plan_lc, ir.AdjointConfig(n_steps=8, initial_states=[xm], want_grad_initial_states=False, want_grad_neural_ode_weights=False)).forward().outputs[0][1]))
    assert np.isclose(gx0_lc[0, 1, 0], (lp_x - lm_x) / (2.0 * eps), rtol=3e-2, atol=1e-3)


def test_simulate_neural_mass_batch_analytical_and_neural_ode():
    """Public simulate_neural_mass_batch works uniformly for analytical TVB models and NeuralODE."""
    from tvb.simulator.fit import simulate_neural_mass_batch

    dt = 0.05
    n_steps = 30
    n_batch = 5
    c_vals = np.array([0.0, 0.8, 2.0, 4.5, 6.5], dtype=np.float64)
    tau_vals = np.array([1.1, 1.3, 1.5, 1.8, 2.0], dtype=np.float64)
    x0 = np.stack(
        [
            np.array([0.1, 0.2, 0.35, 0.5, 0.7], dtype=np.float64),
            np.array([-2.0, -1.8, -1.4, -1.0, -0.5], dtype=np.float64),
        ],
        axis=0,
    )  # (2, B)

    # 1) Analytical MontbrioPazoRoxin with dict params + 1D coupling (non-mutating)
    mpr = MontbrioPazoRoxin(tau=np.array([1.0]), cr=np.array([1.0]), cv=np.array([0.0]))
    tau_orig = mpr.tau.copy()
    traj_mpr = simulate_neural_mass_batch(
        mpr,
        x0,
        dt,
        n_steps,
        coupling=c_vals,
        params={"tau": tau_vals},
        integrator="heun",
    )
    assert traj_mpr.shape == (n_steps + 1, 2, n_batch, 1)
    assert traj_mpr.dtype == np.float32
    np.testing.assert_allclose(traj_mpr[0, :, :, 0], x0, rtol=1e-6, atol=1e-6)
    assert np.all(traj_mpr[:, 0, :, :] >= 0.0)  # r >= 0 boundary preserved
    # Caller's model must not be mutated
    np.testing.assert_array_equal(mpr.tau, tau_orig)

    # Verify parity against pure-Python Heun loop
    mpr_ref = MontbrioPazoRoxin(tau=tau_vals[:, None], cr=np.array([1.0]), cv=np.array([0.0]))
    mpr_ref.configure()
    state = x0[:, :, None].copy()
    c_ref = np.zeros((2, n_batch, 1), dtype=np.float64)
    c_ref[0, :, 0] = c_vals
    for t_i in range(n_steps):
        d1 = mpr_ref.dfun(state, c_ref)
        inter = state + dt * d1
        inter[0] = np.maximum(inter[0], 0.0)
        d2 = mpr_ref.dfun(inter, c_ref)
        state = state + 0.5 * dt * (d1 + d2)
        state[0] = np.maximum(state[0], 0.0)
    np.testing.assert_allclose(traj_mpr[-1], state, rtol=1e-4, atol=1e-4)

    # include_initial=False and 1D initial_states (B=1)
    traj_no_init = simulate_neural_mass_batch(
        mpr,
        x0[:, 2],
        dt,
        n_steps,
        coupling=float(c_vals[2]),
        params={"tau": float(tau_vals[2])},
        include_initial=False,
    )
    assert traj_no_init.shape == (n_steps, 2, 1, 1)
    np.testing.assert_allclose(traj_no_init[:, :, 0, 0], traj_mpr[1:, :, 2, 0], rtol=1e-5, atol=1e-5)

    # 2) NeuralODE with both array and dict params + time-varying coupling
    node = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(12, 12),
        activation="silu",
        seed=7,
    )
    traj_arr = simulate_neural_mass_batch(
        node, x0[:, :, None], dt, n_steps, coupling=c_vals, params=tau_vals[:, None]
    )
    traj_dict = simulate_neural_mass_batch(
        node, x0, dt, n_steps, coupling=c_vals[:, None], params={"tau": tau_vals}
    )
    assert traj_arr.shape == (n_steps + 1, 2, n_batch, 1)
    np.testing.assert_allclose(traj_arr, traj_dict, rtol=0.0, atol=0.0)

    # Time-varying coupling (T, 1, B)
    t_grid = np.arange(n_steps, dtype=np.float32) * dt
    c_tv = (1.0 + 0.5 * np.sin(t_grid[:, None] + np.arange(n_batch)[None, :]))[:, None, :]
    traj_tv = simulate_neural_mass_batch(
        node, x0, dt, n_steps, coupling=c_tv, params={"tau": tau_vals}
    )
    assert traj_tv.shape == (n_steps + 1, 2, n_batch, 1)
    assert np.all(np.isfinite(traj_tv))
    assert not np.allclose(traj_tv, traj_arr)


def test_simulate_neural_mass_batch_validation():
    """simulate_neural_mass_batch rejects malformed shapes, dt/n_steps, and unknown params."""
    from tvb.simulator.fit import simulate_neural_mass_batch

    mpr = MontbrioPazoRoxin()
    x0 = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="dt"):
        simulate_neural_mass_batch(mpr, x0, 0.0, 10)
    with pytest.raises(ValueError, match="n_steps"):
        simulate_neural_mass_batch(mpr, x0, 0.05, 0)
    with pytest.raises(ValueError, match="n_svar"):
        simulate_neural_mass_batch(mpr, np.zeros((3, 3)), 0.05, 5)
    with pytest.raises(TypeError, match="mapping"):
        simulate_neural_mass_batch(mpr, x0, 0.05, 5, params=np.ones((3, 1)))
    with pytest.raises(ValueError, match="no parameter"):
        simulate_neural_mass_batch(mpr, x0, 0.05, 5, params={"not_a_param": 1.0})

    node = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(8,),
        seed=0,
    )
    with pytest.raises(ValueError, match="Unknown NeuralODE"):
        simulate_neural_mass_batch(node, x0, 0.05, 5, params={"bogus": 1.0})
    with pytest.raises(ValueError, match="length"):
        simulate_neural_mass_batch(node, x0, 0.05, 5, params={"tau": np.ones(5)})
    with pytest.raises(ValueError, match="finite"):
        simulate_neural_mass_batch(node, np.array([[np.nan, 0.1, 0.2], [-1.0, -1.0, -1.0]]), 0.05, 5)
    with pytest.raises(ValueError, match="finite"):
        simulate_neural_mass_batch(node, x0, 0.05, 5, coupling=np.array([0.0, np.inf, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        simulate_neural_mass_batch(node, x0, 0.05, 5, params={"tau": np.array([1.0, np.nan, 1.5])})

    node_noparm = NeuralODE(
        state_variables=("x0", "x1"), cvar=np.array([0], dtype=np.int32), hidden_dims=(8,), seed=0
    )
    with pytest.raises(ValueError, match="n_parm=0"):
        simulate_neural_mass_batch(node_noparm, x0, 0.05, 5, params={"tau": 1.0})
    with pytest.raises(ValueError, match="n_parm=0"):
        simulate_neural_mass_batch(node_noparm, x0, 0.05, 5, params=np.ones((3, 1)))

    node_multi_mode = NeuralODE(
        state_variables=("x0", "x1"),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(8,),
        number_of_modes=2,
        seed=0,
    )
    with pytest.raises(ValueError, match="single-mode"):
        simulate_neural_mass_batch(node_multi_mode, x0, 0.05, 5)


def test_neural_ode_clone_and_npz_metadata_preservation(tmp_path):
    """clone() and save_weights/from_npz preserve boundaries, ranges, VOIs, modes, and norm."""
    m = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(10, 8),
        activation="silu",
        seed=17,
    )
    m.set_normalization(
        in_mean=np.linspace(-0.5, 0.5, m.in_dim),
        in_std=np.full(m.in_dim, 1.5),
        out_scale=np.array([2.0, 0.8]),
        out_bias=np.array([0.05, -0.05]),
    )
    m.set_param("tau", np.array([1.3]))

    # clone() copies everything independently and supports conditioning overrides
    c = m.clone(tau=2.1)
    np.testing.assert_allclose(c.weights, m.weights)
    np.testing.assert_allclose(c.in_mean, m.in_mean)
    np.testing.assert_allclose(c.in_inv_std, m.in_inv_std)
    np.testing.assert_allclose(c.out_scale, m.out_scale)
    np.testing.assert_allclose(c.out_bias, m.out_bias)
    np.testing.assert_allclose(c.get_param("tau"), np.array([2.1]))
    np.testing.assert_allclose(m.get_param("tau"), np.array([1.3]))
    assert c.state_variable_boundaries is not None
    assert "r" in c.state_variable_boundaries
    np.testing.assert_allclose(c.state_variable_boundaries["r"], m.state_variable_boundaries["r"])
    c.weights[0] += 1.0
    assert c.weights[0] != m.weights[0]

    with pytest.raises(ValueError, match="Unknown conditioning parameter"):
        m.clone(bogus=1.0)

    # save_weights() + from_npz() must preserve state_variable_boundaries, ranges, VOIs, modes
    p = tmp_path / "full_meta.npz"
    m.save_weights(str(p))
    loaded = NeuralODE.from_npz(str(p))
    assert loaded.variables_of_interest == m.variables_of_interest
    assert loaded.number_of_modes == m.number_of_modes
    assert loaded.state_variable_boundaries is not None
    assert "r" in loaded.state_variable_boundaries
    np.testing.assert_allclose(
        loaded.state_variable_boundaries["r"], m.state_variable_boundaries["r"]
    )
    for k in m.state_variables:
        np.testing.assert_allclose(loaded.state_variable_range[k], m.state_variable_range[k])


def test_neural_ode_vulkan_device_guard_and_tier2_fused_adjoint():
    """Verify Vulkan sweep device guard ('auto' fallback + explicit 'vulkan' error),
    Tier-2 C++ fused multi-seed FeatureTarget adjoint gradients, and FitProblem.score_sweep."""
    import scipy.sparse as sp
    from tvb.simulator import integrators, monitors, noise
    from tvb.simulator.backend.cpp import notebook as nb
    from tvb.simulator.fit import FeatureTarget, FitParameter, FitProblem, TrajectoryTarget
    from tvb.simulator.mosaic import (
        IntraProjection,
        NetworkSet,
        Simulator as MosaicSimulator,
        Subnetwork,
        coupling as mc,
    )

    n_roi = 4
    w = sp.csr_matrix(np.full((n_roi, n_roi), 0.1) - np.eye(n_roi) * 0.1)
    l = sp.csr_matrix(np.zeros((n_roi, n_roi)))
    node = NeuralODE.from_model(
        MontbrioPazoRoxin(),
        param_names=("tau",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(8, 8),
        activation="silu",
        seed=11,
    )
    node.set_param("tau", np.array([1.5]))

    def _make_mosaic(stochastic: bool):
        proj = IntraProjection(
            weights=w,
            lengths=l,
            cv=4.0,
            dt=0.05,
            cfun=mc.Linear(a=np.array([2.0])),
            source_cvar=np.r_[0],
            target_cvar=np.r_[0],
        )
        scheme = (
            integrators.HeunStochastic(
                dt=0.05,
                noise=noise.Additive(
                    nsig=np.array([0.002, 0.02]),
                    random_stream=np.random.RandomState(0),
                ),
            )
            if stochastic
            else integrators.HeunDeterministic(dt=0.05)
        )
        ctx = Subnetwork(
            name="ctx",
            model=node,
            scheme=scheme,
            nnodes=n_roi,
            node_indices=np.arange(n_roi),
            projections=[proj],
        ).configure()
        nets = NetworkSet(subnets=[ctx]).configure()
        sim = MosaicSimulator(
            nets=nets,
            monitors=[monitors.Raw()],
            simulation_length=2.0,
            backend="cpp",
            rng_mode=("philox" if stochastic else "numpy"),
        )
        sim.configure()
        return sim

    ic = np.zeros((2, n_roi, 1), dtype=np.float32)
    ic[0] = 0.25
    ic[1] = -1.2

    # 1) device="auto" falls back cleanly to CPU SIMD with online features; device="vulkan" explains NeuralODE
    sim_s = _make_mosaic(stochastic=True)
    sw_auto = nb.sweep(
        sim_s,
        n_steps=40,
        initial_states=[ic],
        device="auto",
        features=["mean", "std"],
        **{"ctx.tau": np.array([1.2, 1.5, 1.8])},
    )
    feats = sw_auto.features(["mean", "std"], subnet="ctx")
    assert feats["mean"].shape == (3, n_roi)
    assert np.all(np.isfinite(feats["mean"]))

    with pytest.raises((ValueError, RuntimeError), match="NeuralODE|Vulkan"):
        nb.sweep(
            sim_s,
            n_steps=40,
            initial_states=[ic],
            device="vulkan",
            **{"ctx.tau": np.array([1.2, 1.5])},
        )

    # 2) Tier-2 C++ fused multi-seed FeatureTarget adjoint gradients vs central FD
    prob_feat = FitProblem(
        _make_mosaic(stochastic=True),
        targets=[
            FeatureTarget(
                "mean",
                target_value=np.zeros((2, n_roi, 1), dtype=np.float32),
                monitor_idx=0,
            )
        ],
        params=[FitParameter("ctx.weights"), FitParameter("ctx.intra.a", bounds=(0.1, 5.0))],
        initial_states=[ic],
        seeds=[1, 2],
        n_steps=20,
    )
    z0 = prob_feat.initial_z()
    ev = prob_feat.evaluate(z0, compute_grad=True)
    eps = 1e-3
    for idx in (0, 5, len(z0) - 1):
        zp, zm = z0.copy(), z0.copy()
        zp[idx] += eps
        zm[idx] -= eps
        fd = (
            prob_feat.evaluate(zp, compute_grad=False).loss
            - prob_feat.evaluate(zm, compute_grad=False).loss
        ) / (2.0 * eps)
        assert np.isclose(ev.grad_z[idx], fd, rtol=3e-2, atol=1e-4)

    # 3) FitProblem.score_sweep on a NeuralODE sweep
    sim_d = _make_mosaic(stochastic=False)
    (_, y_ref), = sim_d.run(initial_conditions=[ic.astype(np.float64)])
    prob_sc = FitProblem(
        _make_mosaic(stochastic=False),
        targets=[TrajectoryTarget(monitor_idx=0, target_data=y_ref)],
        params=[FitParameter("ctx.tau", bounds=(0.5, 3.0))],
        initial_states=[ic],
        n_steps=40,
    )
    sw_d = nb.sweep(
        _make_mosaic(stochastic=False),
        n_steps=40,
        initial_states=[ic],
        **{"ctx.tau": np.array([1.2, 1.5, 1.8])},
    )
    scores = prob_sc.score_sweep(sw_d)
    assert scores["losses"].shape == (3,)
    assert np.all(np.isfinite(scores["losses"]))
    assert int(scores["best_index"]) == 1  # tau=1.5 matches reference exactly
    assert float(scores["best_loss"]) < 1e-6


def test_neural_ode_coupling_terms_and_unknown_options():
    """Verify NeuralODE.coupling_terms compatibility with TVB-3190 and strict **options checks."""
    from tvb.simulator.fit import (
        fit_neural_ode_derivatives,
        fit_neural_ode_trajectories,
    )
    from tvb.simulator.mosaic.cvar_utils import validate_target_cvar_indices

    node = NeuralODE(
        state_variables=("r", "V"),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(8,),
        seed=0,
    )
    assert hasattr(node, "coupling_terms")
    assert len(node.coupling_terms) == node.n_cvar
    assert validate_target_cvar_indices(node, np.arange(node.n_cvar, dtype=np.int32))
    with pytest.raises(ValueError, match="Invalid target cvar indices"):
        validate_target_cvar_indices(node, np.array([node.n_cvar], dtype=np.int32))

    node_multi = NeuralODE(
        state_variables=("r", "V"),
        cvar=np.array([0, 1], dtype=np.int32),
        hidden_dims=(8,),
        seed=0,
    )
    assert len(node_multi.coupling_terms) == 2
    assert validate_target_cvar_indices(node_multi, np.array([0, 1], dtype=np.int32))

    # Unknown optional keyword arguments must fail loudly with TypeError
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        NeuralODE(unknown_opt=1)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        fit_neural_ode_derivatives(
            node, np.zeros((4, 2)), np.zeros((4, 2)), unknown_opt=1
        )
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        fit_neural_ode_trajectories(
            node, np.zeros((3, 2, 1)), 0.05, unknown_opt=1
        )


def test_fit_neural_ode_params_none_uses_model_param_values():
    """fit_neural_ode_derivatives and fit_neural_ode_trajectories must resolve params=None from model.param_values."""
    from tvb.simulator.fit import (
        fit_neural_ode_derivatives,
        fit_neural_ode_trajectories,
        simulate_neural_mass_batch,
    )

    gt = NeuralODE(
        state_variables=("x", "y"),
        cvar=np.array([0], dtype=np.int32),
        param_names=("I",),
        param_values={"I": 5.0},
        hidden_dims=(8,),
        seed=0,
    )
    gt.configure()
    x0 = np.array([[0.1, -0.2], [0.2, 0.1]], dtype=np.float32)
    traj = simulate_neural_mass_batch(gt, x0, dt=0.1, n_steps=10)
    c0 = np.zeros((1, 2, 1), dtype=np.float64)
    dx_exact = np.array([gt.dfun(traj[t].astype(np.float64), c0) for t in range(traj.shape[0])])

    # 1. Zero-step derivative loss on ground-truth model with params=None must match explicit params=[5.0] (~0)
    r_deriv_none = fit_neural_ode_derivatives(
        gt, traj, dx_exact, n_steps=0, auto_normalize=False, update_model=False
    )
    r_deriv_exp = fit_neural_ode_derivatives(
        gt, traj, dx_exact, params=np.array([5.0]), n_steps=0, auto_normalize=False, update_model=False
    )
    np.testing.assert_allclose(r_deriv_none.loss, r_deriv_exp.loss, rtol=1e-6, atol=1e-12)

    # 2. Trajectory auto_normalize=True with params=None must normalize using model.param_values (5.0), not 0.0
    mt_none = NeuralODE(
        state_variables=("x", "y"),
        cvar=np.array([0], dtype=np.int32),
        param_names=("I",),
        param_values={"I": 5.0},
        hidden_dims=(8,),
        seed=1,
    )
    mt_none.configure()
    res_tn = fit_neural_ode_trajectories(
        mt_none, traj, dt=0.1, n_steps=0, auto_normalize=True, update_model=True
    )

    mt_exp = NeuralODE(
        state_variables=("x", "y"),
        cvar=np.array([0], dtype=np.int32),
        param_names=("I",),
        param_values={"I": 5.0},
        hidden_dims=(8,),
        seed=1,
    )
    mt_exp.configure()
    res_te = fit_neural_ode_trajectories(
        mt_exp, traj, dt=0.1, params=np.array([5.0]), n_steps=0, auto_normalize=True, update_model=True
    )

    np.testing.assert_allclose(mt_none.in_mean, mt_exp.in_mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_tn.loss, res_te.loss, rtol=1e-5, atol=1e-8)


def test_fit_neural_ode_derivatives_2d_and_mapping_params():
    from tvb.simulator.fit import fit_neural_ode_derivatives

    m = NeuralODE(
        state_variables=("x", "y"),
        cvar=np.array([0], dtype=np.int32),
        param_names=("I", "g"),
        param_values={"I": 5.0, "g": 0.25},
        hidden_dims=(8,),
        seed=0,
    )
    m.configure()
    rng = np.random.default_rng(7)
    x_2d = rng.normal(size=(10, 2)).astype(np.float32)
    c0 = np.zeros((1, 10, 1), dtype=np.float64)
    dx_2d = m.dfun(x_2d.T[:, :, None].astype(np.float64), c0)[:, :, 0].T.astype(np.float32)

    r_exp = fit_neural_ode_derivatives(
        m, x_2d, dx_2d, params=np.array([5.0, 0.25]), n_steps=0, auto_normalize=False, update_model=False
    )
    r_none_2d = fit_neural_ode_derivatives(
        m, x_2d, dx_2d, params=None, n_steps=0, auto_normalize=False, update_model=False
    )
    r_map_2d = fit_neural_ode_derivatives(
        m, x_2d, dx_2d, params={"I": 5.0}, n_steps=0, auto_normalize=False, update_model=False
    )
    np.testing.assert_allclose(r_none_2d.loss, r_exp.loss, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(r_map_2d.loss, r_exp.loss, rtol=1e-6, atol=1e-12)

    # Multi-batch 3D time-series with multi-parameter dict must align to (n_batch, n_parm), not raveled 1D.
    x_3d = np.broadcast_to(x_2d[:, :, None], (10, 2, 2)).copy()
    dx_3d = np.broadcast_to(dx_2d[:, :, None], (10, 2, 2)).copy()
    r_map_3d = fit_neural_ode_derivatives(
        m, x_3d, dx_3d, params={"I": [4.0, 5.0], "g": 0.25}, n_steps=0, auto_normalize=False, update_model=False
    )
    assert np.isfinite(r_map_3d.loss)


