# -*- coding: utf-8 -*-
"""Milestone M4 verification: C++ feature/loss/prior VJPs, LinearizedMoments,
ShootingProblem, CppAdamW/ScipyOptimizer, RegularizedHorseshoePrior, and
end-to-end fitting across Mosaic and classic Simulator without JAX.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from scipy import stats as sp_stats
import scipy.sparse as sp

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")

from tvb.datatypes import connectivity
from tvb.simulator import coupling as sim_coupling
from tvb.simulator import integrators, monitors, simulator as classic_sim
from tvb.simulator.fit import (
    AdamWOptimizer,
    FeatureTarget,
    FitParameter,
    FitProblem,
    GaussianPrior,
    GraphLaplacianPrior,
    LaplacePrior,
    LinearizedMoments,
    Log,
    RegularizedHorseshoePrior,
    ScipyOptimizer,
    ShootingProblem,
    SigmoidBox,
    Softplus,
    TrajectoryTarget,
    analytical_psd,
    find_fixed_point,
    lyapunov_fc,
    make_eeg_monitor,
    model_jacobian,
    network_jacobian,
    simulate,
    warmstart_fc,
)
from tvb.simulator.models import ModelsEnum
from tvb.simulator.mosaic import (
    InterProjection,
    IntraProjection,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
)

_fit = _cpp.fit


def _fd_grad_array(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    g = np.zeros_like(x, dtype=np.float64)
    xf = x.ravel()
    gf = g.ravel()
    for i in range(xf.size):
        xp = x.copy()
        xm = x.copy()
        xp.ravel()[i] += eps
        xm.ravel()[i] -= eps
        gf[i] = (float(fn(xp)) - float(fn(xm))) / (2.0 * eps)
    return g


# ---------------------------------------------------------------------------
# 1. C++ Trajectory Losses, Features & Priors Exact VJP vs Central FD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "loss_fn,extra",
    [
        (_fit.loss_mse_vjp, (None,)),
        (_fit.loss_l1_vjp, (1e-6,)),
        (_fit.loss_huber_vjp, (0.25,)),
        (_fit.loss_zscore_mse_vjp, (1e-6,)),
        (_fit.loss_pearson_corr_vjp, (1e-6,)),
        (_fit.loss_cosine_distance_vjp, (1e-8,)),
        (_fit.loss_envelope_phase_vjp, (1.0, 0.8, 1e-6)),
    ],
)
def test_cpp_trajectory_loss_vjps_match_fd(loss_fn, extra):
    rng = np.random.default_rng(7)
    y = rng.normal(0.1, 0.7, size=(24, 3))
    tgt = rng.normal(-0.1, 0.6, size=(24, 3))
    _, grad = loss_fn(y, tgt, *extra)
    fd = _fd_grad_array(lambda v: loss_fn(v, tgt, *extra)[0], y)
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-6)


def test_cpp_feature_extractors_and_vjps_match_fd():
    rng = np.random.default_rng(13)
    t_ax = np.linspace(0.0, 4.0, 31)
    y = np.column_stack(
        [
            0.8 * np.sin(2.0 * np.pi * 1.2 * t_ax) + 0.1 * rng.normal(size=t_ax.size),
            0.6 * np.sin(2.0 * np.pi * 1.2 * t_ax + 0.5) + 0.1 * rng.normal(size=t_ax.size),
            0.7 * np.cos(2.0 * np.pi * 1.8 * t_ax) + 0.1 * rng.normal(size=t_ax.size),
        ]
    )

    # 1) temporal_moments_vjp
    fm, _ = _fit.temporal_moments_vjp(y)
    gm = np.linspace(-0.5, 1.2, fm.size).reshape(fm.shape)
    _, grad_m = _fit.temporal_moments_vjp(y, gm.ravel())
    fd_m = _fd_grad_array(
        lambda v: float(np.sum(_fit.temporal_moments_vjp(v)[0] * gm)), y
    )
    np.testing.assert_allclose(grad_m, fd_m, rtol=1e-6, atol=1e-6)

    # 2) smooth_surrogates_vjp
    fs, _ = _fit.smooth_surrogates_vjp(y, None, 0.1, 0.5)
    gs = np.ones_like(fs) * 0.4
    _, grad_s = _fit.smooth_surrogates_vjp(y, gs.ravel(), 0.1, 0.5)
    fd_s = _fd_grad_array(
        lambda v: float(np.sum(_fit.smooth_surrogates_vjp(v, None, 0.1, 0.5)[0] * gs)), y
    )
    np.testing.assert_allclose(grad_s, fd_s, rtol=1e-5, atol=1e-5)

    # 3) welch_psd_vjp (Bluestein non-pow2 nperseg=11) + soft_peak_freq_vjp + coherence
    _, psd, _ = _fit.welch_psd_vjp(y, 11, 5, 10.0)
    gp = rng.normal(0.5, 0.3, size=psd.shape)
    _, _, grad_p = _fit.welch_psd_vjp(y, 11, 5, 10.0, gp.ravel())
    fd_p = _fd_grad_array(
        lambda v: float(np.sum(_fit.welch_psd_vjp(v, 11, 5, 10.0)[1] * gp)), y
    )
    np.testing.assert_allclose(grad_p, fd_p, rtol=1e-6, atol=1e-6)

    _, grad_pk = _fit.soft_peak_freq_vjp(y, 11, 5, 10.0, 0.5, np.array([1.0, -0.4, 0.7]))
    fd_pk = _fd_grad_array(
        lambda v: float(
            np.sum(
                _fit.soft_peak_freq_vjp(v, 11, 5, 10.0, 0.5)[0]
                * np.array([1.0, -0.4, 0.7])
            )
        ),
        y,
    )
    np.testing.assert_allclose(grad_pk, fd_pk, rtol=1e-5, atol=1e-5)

    _, coh, _ = _fit.spectral_coherence_vjp(y, 11, 5, 10.0)
    gc = rng.normal(0.2, 0.4, size=coh.shape)
    _, _, grad_c = _fit.spectral_coherence_vjp(y, 11, 5, 10.0, gc.ravel())
    fd_c = _fd_grad_array(
        lambda v: float(
            np.sum(_fit.spectral_coherence_vjp(v, 11, 5, 10.0)[1] * gc)
        ),
        y,
    )
    np.testing.assert_allclose(grad_c, fd_c, rtol=1e-6, atol=1e-6)

    # 4) fc_corrcoef_tril (Fisher z + shrinkage) & fc_eigenspectrum & fcd_wasserstein & kuramoto
    g3 = np.array([0.9, -0.4, 1.3])
    _, grad_fc = _fit.fc_corrcoef_tril_vjp(y, g3, True, 0.05)
    fd_fc = _fd_grad_array(
        lambda v: float(np.sum(_fit.fc_corrcoef_tril_vjp(v, None, True, 0.05)[0] * g3)), y
    )
    np.testing.assert_allclose(grad_fc, fd_fc, rtol=1e-6, atol=1e-6)

    _, grad_ev = _fit.fc_eigenspectrum_vjp(y, g3)
    fd_ev = _fd_grad_array(
        lambda v: float(np.sum(_fit.fc_eigenspectrum_vjp(v)[0] * g3)), y
    )
    np.testing.assert_allclose(grad_ev, fd_ev, rtol=1e-6, atol=1e-6)

    tgt_fcd = np.array([0.1, 0.45, 0.8])
    _, grad_fcd = _fit.fcd_wasserstein_loss_vjp(y, 10, 4, tgt_fcd, 2)
    fd_fcd = _fd_grad_array(
        lambda v: _fit.fcd_wasserstein_loss_vjp(v, 10, 4, tgt_fcd, 2)[0], y
    )
    np.testing.assert_allclose(grad_fcd, fd_fcd, rtol=1e-6, atol=1e-6)

    _, grad_k = _fit.kuramoto_sync_vjp(y, 1.1, -0.6)
    fd_k = _fd_grad_array(
        lambda v: (
            1.1 * _fit.kuramoto_sync_vjp(v)[0][0]
            - 0.6 * _fit.kuramoto_sync_vjp(v)[0][1]
        ),
        y,
    )
    np.testing.assert_allclose(grad_k, fd_k, rtol=1e-6, atol=1e-6)


def test_cpp_priors_including_horseshoe_match_fd():
    x = np.array([0.2, -0.5, 0.05])
    # Gaussian, Laplace, GraphLaplacian
    gp = GaussianPrior("w", mean=0.1, std=0.4)
    _, gg, _ = gp.nll_and_grad(x)
    np.testing.assert_allclose(gg, _fd_grad_array(lambda v: gp.nll_and_grad(v)[0], x), atol=1e-7)

    lp = LaplacePrior("w", loc=0.0, scale=0.3)
    _, gl, _ = lp.nll_and_grad(x)
    np.testing.assert_allclose(gl, _fd_grad_array(lambda v: lp.nll_and_grad(v)[0], x), atol=1e-7)

    L = np.array([[2.0, -1.0, -1.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    glp = GraphLaplacianPrior("w", laplacian=L, alpha=0.7)
    _, g_gl, _ = glp.nll_and_grad(x)
    np.testing.assert_allclose(
        g_gl, _fd_grad_array(lambda v: glp.nll_and_grad(v)[0], x), atol=1e-7
    )

    # Collapsed Horseshoe
    hs_c = RegularizedHorseshoePrior("w", mode="collapsed", tau=0.15, c_slab=1.5)
    _, g_hsc, _ = hs_c.nll_and_grad(x)
    np.testing.assert_allclose(
        g_hsc, _fd_grad_array(lambda v: hs_c.nll_and_grad(v)[0], x), atol=1e-7
    )

    # Joint Horseshoe
    hs_j = RegularizedHorseshoePrior("w", mode="joint", scale_0=0.1, slab_df=4.0, slab_scale=2.0)
    aux = np.array([-0.5, -1.8, 0.4, -1.2, 0.3])
    _, g_dw, g_aux = hs_j.nll_and_grad(x, aux)
    np.testing.assert_allclose(
        g_dw, _fd_grad_array(lambda v: hs_j.nll_and_grad(v, aux)[0], x), atol=1e-7
    )
    np.testing.assert_allclose(
        g_aux, _fd_grad_array(lambda a: hs_j.nll_and_grad(x, a)[0], aux), atol=1e-7
    )


# ---------------------------------------------------------------------------
# 2. Helper Mosaic Network Builders
# ---------------------------------------------------------------------------


def _build_rww_network(
    *,
    dt: float = 0.5,
    n_nodes: int = 3,
    weights: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
    cv: float = 2.0,
    coupling_a: float = 0.35,
    I_o: float = 0.33,
):
    m = ModelsEnum("ReducedWongWang").get_class()()
    m.I_o = np.array([float(I_o)])
    m.configure()
    if weights is None:
        weights = np.array(
            [[0.0, 0.4, 0.2], [0.3, 0.0, 0.35], [0.15, 0.25, 0.0]], dtype=np.float64
        )[:n_nodes, :n_nodes]
    if lengths is None:
        lengths = np.where(weights > 0.0, 4.0, 0.0)
    w_csr = sp.csr_matrix(weights)
    l_csr = sp.csr_matrix(
        (lengths[w_csr.nonzero()], w_csr.indices, w_csr.indptr), shape=w_csr.shape
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=float(cv),
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([float(coupling_a)])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=n_nodes,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


# ---------------------------------------------------------------------------
# 3. End-to-End Parameter Recovery (Zero JAX)
# ---------------------------------------------------------------------------


def test_fit_model_params_and_freeze_unfreeze_adamw():
    nets_true = _build_rww_network(I_o=0.38, coupling_a=0.4)
    x0 = np.array([[[0.22], [0.28], [0.25]]], dtype=np.float32)
    mon = monitors.Raw()
    prob_ref = FitProblem(
        nets_true,
        targets=[TrajectoryTarget(monitor_idx=0, target_data=np.zeros((20, 1, 3, 1)))],
        params=[FitParameter("ctx.I_o")],
        monitors=[mon],
        n_steps=20,
        initial_states=[x0],
    )
    y_true = prob_ref.predict()[0][1]

    nets_init = _build_rww_network(I_o=0.22, coupling_a=0.4)
    prob = FitProblem(
        nets_init,
        targets=[TrajectoryTarget(monitor_idx=0, target_data=y_true, loss="mse")],
        params=[
            FitParameter("ctx.I_o", bounds=(0.05, 0.7)),
            FitParameter("ctx_intra.a", bounds=(0.05, 1.0)),
        ],
        monitors=[monitors.Raw()],
        n_steps=20,
        initial_states=[x0],
    )
    # Freeze coupling parameter during initial model-param phase
    prob.freeze(["ctx_intra.a"])
    res1 = AdamWOptimizer(lr=0.15, max_grad_norm=5.0).run(prob, n_steps=50)
    assert res1.params["ctx_intra.a"][0] == pytest.approx(0.4, abs=1e-6)
    assert abs(res1.params["ctx.I_o"][0] - 0.38) < 0.03

    # Unfreeze and check full convergence & zero JAX import
    prob.unfreeze(["ctx_intra.a"])
    res2 = AdamWOptimizer(lr=0.1, max_grad_norm=5.0).run(prob, z0=res1.z, n_steps=30)
    assert abs(res2.params["ctx.I_o"][0] - 0.38) < 0.015
    assert "jax" not in sys.modules


def test_fit_reduced_set_derived_recompute_param_recovery():
    m_true = ModelsEnum("ReducedSetFitzHughNagumo").get_class()()
    m_true.mu = np.array([0.45])
    m_true.configure()
    sn_true = Subnetwork(
        name="rs", model=m_true, scheme=integrators.HeunDeterministic(dt=0.05), nnodes=1
    ).configure()
    ns_true = NetworkSet(subnets=[sn_true]).configure()
    x0 = sn_true.zero_states(dtype=np.float32) + 0.1

    p_ref = FitProblem(
        ns_true,
        targets=[TrajectoryTarget(target_data=np.zeros((20, 2, 1, 1)))],
        params=[FitParameter("rs.mu")],
        monitors=[monitors.Raw()],
        n_steps=20,
        initial_states=[x0],
    )
    y_true = p_ref.predict()[0][1]

    m_init = ModelsEnum("ReducedSetFitzHughNagumo").get_class()()
    m_init.mu = np.array([0.15])
    m_init.configure()
    sn_init = Subnetwork(
        name="rs", model=m_init, scheme=integrators.HeunDeterministic(dt=0.05), nnodes=1
    ).configure()
    ns_init = NetworkSet(subnets=[sn_init]).configure()

    prob = FitProblem(
        ns_init,
        targets=[TrajectoryTarget(target_data=y_true, loss="mse", weight=100.0)],
        params=[FitParameter("rs.mu", bounds=(-0.5, 1.5))],
        monitors=[monitors.Raw()],
        n_steps=20,
        initial_states=[x0],
    )
    res = ScipyOptimizer("L-BFGS-B", maxiter=30).run(prob)
    assert res.params["rs.mu"][0] == pytest.approx(0.45, abs=2e-2)


def test_fit_conduction_velocity_cubic_hermite_scipy():
    lengths = np.array(
        [[0.0, 4.0, 6.0], [4.0, 0.0, 5.0], [6.0, 5.0, 0.0]], dtype=np.float64
    )
    nets_true = _build_rww_network(dt=0.5, lengths=lengths, cv=2.5, coupling_a=2.0, I_o=0.38)
    for sn in nets_true.subnets:
        sn.model.tau_s = np.array([15.0])
    x0 = np.array([[[0.10], [0.55], [0.20]]], dtype=np.float32)

    p_ref = FitProblem(
        nets_true,
        targets=[TrajectoryTarget(target_data=np.zeros((40, 1, 3, 1)))],
        params=[FitParameter("ctx_intra.cv", bounds=(0.5, 6.0))],
        monitors=[monitors.Raw()],
        n_steps=40,
        initial_states=[x0],
    )
    y_true = p_ref.predict()[0][1]

    nets_init = _build_rww_network(dt=0.5, lengths=lengths, cv=1.3, coupling_a=2.0, I_o=0.38)
    for sn in nets_init.subnets:
        sn.model.tau_s = np.array([15.0])
    prob = FitProblem(
        nets_init,
        targets=[TrajectoryTarget(target_data=y_true, loss="mse", weight=1e4)],
        params=[FitParameter("ctx_intra.cv", bounds=(0.5, 6.0))],
        monitors=[monitors.Raw()],
        n_steps=40,
        initial_states=[x0],
    )
    res = ScipyOptimizer("L-BFGS-B", maxiter=40).run(prob)
    assert res.params["ctx_intra.cv"][0] == pytest.approx(2.5, rel=0.08)


def test_fit_sparse_weights_regularized_horseshoe_recovery():
    # Empirically known baseline W0 plus 1 planted active deviation + 5 zero distractors
    w0 = np.array(
        [[0.0, 0.25, 0.15], [0.2, 0.0, 0.3], [0.15, 0.25, 0.0]], dtype=np.float64
    )
    delta_true = np.array([0.45, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_true = w0.copy()
    nz = w0 > 0.0
    w_true[nz] = w0[nz] + delta_true

    nets_true = _build_rww_network(weights=w_true, cv=2.0, coupling_a=2.5)
    for sn in nets_true.subnets:
        sn.model.tau_s = np.array([12.0])
    x0 = np.array([[[0.45], [0.10], [0.30]]], dtype=np.float32)
    p_ref = FitProblem(
        nets_true,
        targets=[TrajectoryTarget(target_data=np.zeros((40, 1, 3, 1)))],
        params=[FitParameter("ctx_intra.weights", weight_mode="additive")],
        monitors=[monitors.Raw()],
        n_steps=40,
        initial_states=[x0],
    )
    y_true = p_ref.predict()[0][1]

    nets_init = _build_rww_network(weights=w0, cv=2.0, coupling_a=2.5)
    for sn in nets_init.subnets:
        sn.model.tau_s = np.array([12.0])
    prob = FitProblem(
        nets_init,
        targets=[TrajectoryTarget(target_data=y_true, loss="mse", weight=5e4)],
        params=[FitParameter("ctx_intra.weights", weight_mode="additive")],
        priors=[
            RegularizedHorseshoePrior(
                "ctx_intra.weights", mode="joint", scale_0=0.1, slab_scale=2.0, weight=1e-3
            )
        ],
        monitors=[monitors.Raw()],
        n_steps=40,
        initial_states=[x0],
    )
    res = ScipyOptimizer("L-BFGS-B", maxiter=60).run(prob)
    dw_hat = res.params["ctx_intra.weights"]
    # Planted edge 0 is strongly active; distractor edges remain much smaller
    assert dw_hat[0] > 0.25
    assert np.max(np.abs(dw_hat[1:])) < 0.5 * abs(dw_hat[0])


def test_fit_joint_neural_and_balloon_windkessel_and_classic_simulator():
    # 1) Joint neural I_o + BalloonWindkessel transit_time_s
    nets_true = _build_rww_network(dt=1.0, n_nodes=2, I_o=0.35)
    bw_true = monitors.BalloonWindkessel(
        period=40.0, drive_baseline=0.0, drive_scale=25.0
    )
    x0 = np.array([[[0.22], [0.31]]], dtype=np.float32)
    p_ref = FitProblem(
        nets_true,
        targets=[TrajectoryTarget(target_data=np.zeros((5, 1, 2, 1)))],
        params=[
            FitParameter("ctx.I_o"),
            FitParameter("mon.0.bw.transit_time_s", initial=1.35),
        ],
        monitors=[bw_true],
        n_steps=200,
        initial_states=[x0],
    )
    bold_true = p_ref.predict()[0][1]

    nets_init = _build_rww_network(dt=1.0, n_nodes=2, I_o=0.25)
    bw_init = monitors.BalloonWindkessel(
        period=40.0, drive_baseline=0.0, drive_scale=25.0
    )
    prob = FitProblem(
        nets_init,
        targets=[TrajectoryTarget(target_data=bold_true, loss="mse", weight=1e8)],
        params=[
            FitParameter("ctx.I_o", bounds=(0.1, 0.6)),
            FitParameter("mon.0.bw.transit_time_s", bounds=(0.5, 2.2)),
        ],
        monitors=[bw_init],
        n_steps=200,
        initial_states=[x0],
    )
    res = ScipyOptimizer("L-BFGS-B", maxiter=60).run(prob)
    assert res.loss < prob.evaluate(prob.initial_z(), compute_grad=False).loss * 0.05
    assert abs(res.params["ctx.I_o"][0] - 0.35) < 0.05

    # 2) Classic Simulator with "model.I_o" & "coupling.a" aliases
    conn = connectivity.Connectivity(
        weights=np.array([[0.0, 0.3], [0.25, 0.0]]),
        tract_lengths=np.array([[0.0, 2.0], [2.0, 0.0]]),
        region_labels=np.array(["r0", "r1"]),
        centres=np.zeros((2, 3)),
        speed=np.array([2.0]),
    )
    conn.configure()
    m_c = ModelsEnum("ReducedWongWang").get_class()()
    m_c.I_o = np.array([0.36])
    sim_true = classic_sim.Simulator(
        model=m_c,
        connectivity=conn,
        coupling=sim_coupling.Linear(a=np.array([0.4])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[monitors.Raw()],
        simulation_length=8.0,
    ).configure()
    sim_true.current_state = np.array([[[0.22], [0.31]]], dtype=np.float64)
    p_cref = FitProblem(
        sim_true,
        targets=[TrajectoryTarget(target_data=np.zeros((16, 1, 2, 1)))],
        params=[FitParameter("model.I_o")],
        n_steps=16,
    )
    yc_true = p_cref.predict()[0][1]

    m_c2 = ModelsEnum("ReducedWongWang").get_class()()
    m_c2.I_o = np.array([0.20])
    sim_init = classic_sim.Simulator(
        model=m_c2,
        connectivity=conn,
        coupling=sim_coupling.Linear(a=np.array([0.4])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[monitors.Raw()],
        simulation_length=8.0,
    ).configure()
    sim_init.current_state = np.array([[[0.22], [0.31]]], dtype=np.float64)
    p_c = FitProblem(
        sim_init,
        targets=[TrajectoryTarget(target_data=yc_true, loss="mse")],
        params=[FitParameter("model.I_o", bounds=(0.05, 0.7))],
        n_steps=16,
    )
    res_c = ScipyOptimizer("L-BFGS-B", maxiter=25).run(p_c)
    assert res_c.params["model.I_o"][0] == pytest.approx(0.36, abs=1.5e-2)


def test_shooting_problem_and_linearized_moments():
    # 1) Parallel Multiple Shooting via run_adjoint_batch
    nets_true = _build_rww_network(dt=0.5, n_nodes=2, I_o=0.38)
    for sn in nets_true.subnets:
        sn.model.tau_s = np.array([15.0])
    x0 = np.array([[[0.2], [0.3]]], dtype=np.float32)
    p_ref = FitProblem(
        nets_true,
        targets=[TrajectoryTarget(target_data=np.zeros((48, 1, 2, 1)))],
        params=[FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_steps=48,
        initial_states=[x0],
    )
    y_true = p_ref.predict()[0][1]

    nets_init = _build_rww_network(dt=0.5, n_nodes=2, I_o=0.22)
    for sn in nets_init.subnets:
        sn.model.tau_s = np.array([15.0])
    shoot = ShootingProblem(
        nets_init,
        target_data=y_true,
        params=[FitParameter("ctx.I_o", bounds=(0.05, 0.7))],
        n_windows=3,
        continuity_weight=5.0,
        monitors=[monitors.Raw()],
        initial_states=[x0],
    )
    z_s = shoot.initial_z()
    _, g_s = shoot.loss_and_grad(z_s)
    fd_s = _fd_grad_array(lambda v: shoot.evaluate(v, compute_grad=False).loss, z_s, eps=1e-4)
    np.testing.assert_allclose(g_s, fd_s, rtol=2e-2, atol=1e-4)
    res_s = ScipyOptimizer("L-BFGS-B", maxiter=60).run(shoot)
    assert res_s.params["ctx.I_o"][0] == pytest.approx(0.38, abs=2e-2)

    # 2) LinearizedMoments: fixed point -> network Jacobian -> Lyapunov FC & resolvent PSD
    rww = ModelsEnum("ReducedWongWang").get_class()()
    rww.configure()
    from tvb.simulator.backend.cpp.ir_adapters import _pack_model_params

    w = np.array([[0.0, 0.3, 0.1], [0.25, 0.0, 0.2], [0.1, 0.3, 0.0]])
    p = _pack_model_params(rww, 3).astype(np.float64)
    xs, ok = LinearizedMoments.find_fixed_point(
        "ReducedWongWang",
        np.full((1, 3, 1), 0.2),
        p,
        weights=w,
        coupling_a=0.4,
    )
    assert ok
    A0, Ac = LinearizedMoments.network_jacobian(
        "ReducedWongWang", xs, p, w, coupling_a=0.4
    )
    Q = 1e-4 * np.eye(3)
    fc = LinearizedMoments.lyapunov_fc(A0 + Ac, Q, obs_svar=0, n_nodes=3)
    assert fc.shape == (3, 3)
    assert np.all(np.isfinite(fc))
    np.testing.assert_allclose(np.diag(fc), 1.0)
    psd = LinearizedMoments.analytical_psd(
        A0, Q, freqs_hz=np.linspace(0.5, 20.0, 8), Ac_full=Ac, n_nodes=3
    )
    assert psd.shape == (8, 3)
    assert np.all(psd > 0.0)

    # 3) LinearizedMoments.warmstart_fc on 2D (N, n_parm) base_params
    fc_mat = np.corrcoef(w + np.eye(3))
    ws = LinearizedMoments.warmstart_fc(
        "ReducedWongWang",
        fc_mat,
        w,
        p,
        np.full((1, 3, 1), 0.25),
        optimize_param_indices=[7],
        fit_coupling_a=True,
        init_coupling_a=0.4,
        maxiter=15,
    )
    assert ws["params"].shape == p.shape
    assert ws["param_vector"].shape == (p.shape[1],)

    # 4) FitProblem on 2-projection InterProjection NetworkSet + multi-seed cache path
    rww_a = ModelsEnum("ReducedWongWang").get_class()()
    rww_a.I_o = np.array([0.32])
    rww_a.configure()
    rww_b = ModelsEnum("ReducedWongWang").get_class()()
    rww_b.I_o = np.array([0.28])
    rww_b.configure()
    sn_a = Subnetwork(
        name="cortex",
        model=rww_a,
        scheme=integrators.HeunStochastic(
            dt=0.5,
            noise=__import__("tvb.simulator.noise", fromlist=["Additive"]).Additive(
                nsig=np.array([1e-4]), noise_seed=5
            ),
        ),
        nnodes=2,
        node_indices=np.array([0, 1]),
    ).configure()
    sn_b = Subnetwork(
        name="thalamus",
        model=rww_b,
        scheme=integrators.HeunStochastic(
            dt=0.5,
            noise=__import__("tvb.simulator.noise", fromlist=["Additive"]).Additive(
                nsig=np.array([1e-4]), noise_seed=5
            ),
        ),
        nnodes=2,
        node_indices=np.array([2, 3]),
    ).configure()
    p_ab = InterProjection(
        source=sn_a,
        target=sn_b,
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
        weights=sp.csr_matrix([[0.4, 0.1], [0.1, 0.4]]),
        lengths=sp.csr_matrix([[1.5, 1.5], [1.5, 1.5]]),
        cv=2.0,
        dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([0.7])),
    )
    p_ba = InterProjection(
        source=sn_b,
        target=sn_a,
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
        weights=sp.csr_matrix([[0.3, 0.1], [0.1, 0.3]]),
        lengths=sp.csr_matrix([[1.5, 1.5], [1.5, 1.5]]),
        cv=2.0,
        dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([0.5])),
    )
    net2 = NetworkSet(subnets=[sn_a, sn_b], projections=[p_ab, p_ba]).configure()
    prob2 = FitProblem(
        net2,
        targets=[TrajectoryTarget(np.zeros((10, 1, 4, 1)))],
        params=[FitParameter("cortex.I_o"), FitParameter("cortex_to_thalamus.a")],
        monitors=[monitors.Raw()],
        n_steps=10,
        seeds=[7, 11],
    )
    ev2 = prob2.evaluate(prob2.initial_z(), compute_grad=True)
    assert np.isfinite(ev2.loss) and ev2.grad_z.shape == (2,)
    assert "jax" not in sys.modules


def test_review_fit_regressions():
    """Regressions across ParamLayout, Simplex, sparse GraphLaplacianPrior, FeatureTarget,
    AdamWOptimizer(n_steps=1), ScipyOptimizer callback/BFGS/least_squares, delayed classic
    Simulator parity, ShootingProblem guards, and run_ir_sweep cv_min."""
    import pathlib
    import warnings
    import tomllib
    from tvb.simulator.fit import Simplex
    from tvb.simulator.backend.cpp.ir_adapters import run_ir_sweep
    from tvb.simulator.mosaic import Recorder

    # 0. pyproject.toml excludes internal review/spec docs
    pyproj = tomllib.loads(
        (pathlib.Path(__file__).resolve().parents[4] / "pyproject.toml").read_text()
    )
    assert any("AUTODIFF_FIT_SPEC.md" in x for x in pyproj["tool"]["scikit-build"]["sdist"]["exclude"])
    assert any("AUTODIFF_FIT_SPEC.md" in x for x in pyproj["tool"]["scikit-build"]["wheel"]["exclude"])

    # 1. Sparse CSR GraphLaplacianPrior matches dense
    lap = np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]])
    w_t = np.array([0.4, -0.3, 0.2])
    gp_dense = GraphLaplacianPrior("w", laplacian=lap, weight=1.5)
    gp_sparse = GraphLaplacianPrior("w", laplacian=sp.csr_matrix(lap), weight=1.5)
    n1, g1, _ = gp_dense.nll_and_grad(w_t)
    n2, g2, _ = gp_sparse.nll_and_grad(w_t)
    np.testing.assert_allclose(n1, n2, rtol=1e-12)
    np.testing.assert_allclose(g1, g2, rtol=1e-12)

    # 2. Simplex bijector inside FitProblem vs FD
    nets_sx = _build_rww_network(dt=0.5, n_nodes=3, I_o=0.35)
    x0_sx = np.full((1, 3, 1), 0.2, dtype=np.float32)
    prob_sx = FitProblem(
        nets_sx,
        targets=[TrajectoryTarget(np.ones((6, 1, 3, 1)) * 0.25)],
        params=[FitParameter("ctx.I_o", per_node=True, initial=np.array([0.5, 0.3, 0.2]), bijector=Simplex())],
        monitors=[monitors.Raw()],
        n_steps=6,
        initial_states=[x0_sx],
    )
    zs = prob_sx.initial_z()
    evs = prob_sx.evaluate(zs, compute_grad=True)
    fd_sx = _fd_grad_array(lambda zv: prob_sx.evaluate(zv, compute_grad=False).loss, zs, eps=1e-5)
    np.testing.assert_allclose(evs.grad_z, fd_sx, rtol=1e-2, atol=1e-4)

    # 3. ParamLayout validation & path resolution
    m_rec = ModelsEnum("ReducedWongWang").get_class()()
    m_rec.configure()
    sn_rec = Subnetwork(name="ctx", model=m_rec, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    sn_rec.add_monitor(
        monitors.BalloonWindkessel(period=20.0, drive_baseline=0.2, drive_scale=40.0)
    )
    net_rec = NetworkSet(subnets=[sn_rec]).configure()
    prob_rec = FitProblem(
        net_rec,
        targets=[TrajectoryTarget(np.zeros((2, 1, 2, 1)))],
        params=[FitParameter("ctx_0.bw.transit_time_s", bounds=(0.5, 2.5))],
        n_steps=80,
    )
    assert np.isfinite(prob_rec.evaluate(prob_rec.initial_z(), compute_grad=True).loss)

    with pytest.raises(ValueError, match="does not support 'bw'"):
        FitProblem(
            _build_rww_network(),
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[FitParameter("mon.0.bw.transit_time_s")],
            monitors=[monitors.Raw()],
            n_steps=4,
        )
    with pytest.raises(ValueError, match="Overlapping FitParameter"):
        FitProblem(
            _build_rww_network(),
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[FitParameter("model.I_o"), FitParameter("ctx.I_o")],
            monitors=[monitors.Raw()],
            n_steps=4,
        )

    # Boundary initial_z interior nudge preserves non-zero iter-0 grad; out-of-bounds rejected
    prob_bnd = FitProblem(
        _build_rww_network(n_nodes=2, I_o=0.40),
        targets=[TrajectoryTarget(np.ones((40, 1, 2, 1)) * 0.6, weight=1000.0)],
        params=[FitParameter("ctx.I_o", bounds=(0.40, 0.70))],
        monitors=[monitors.Raw()],
        n_steps=40,
    )
    assert np.abs(prob_bnd.evaluate(prob_bnd.initial_z(), compute_grad=True).grad_z[0]) > 1e-6
    with pytest.raises(ValueError, match="strictly outside SigmoidBox"):
        FitProblem(
            _build_rww_network(n_nodes=2, I_o=0.2),
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[FitParameter("ctx.I_o", initial=-0.5, bounds=(0.0, 1.0))],
            monitors=[monitors.Raw()],
            n_steps=4,
        ).initial_z()

    # "<proj>.lengths" H_cap pre-sizing when lengths grow
    prob_len = FitProblem(
        _build_rww_network(n_nodes=2),
        targets=[TrajectoryTarget(np.zeros((8, 1, 2, 1)))],
        params=[FitParameter("ctx.intra.lengths", bounds=(0.5, 25.0))],
        monitors=[monitors.Raw()],
        n_steps=8,
    )
    z_big = prob_len.layout.slots[0].bijector.inverse(np.full(prob_len.dim, 22.0))
    assert np.isfinite(prob_len.evaluate(z_big, compute_grad=True).loss)

    # EpileptorCodim3 great-arc fitting vs FD
    m_ec3 = ModelsEnum("EpileptorCodim3").get_class()()
    m_ec3.configure()
    sn_ec3 = Subnetwork(name="epi", model=m_ec3, scheme=integrators.HeunDeterministic(dt=0.05), nnodes=1).configure()
    net_ec3 = NetworkSet(subnets=[sn_ec3]).configure()
    prob_ec3 = FitProblem(
        net_ec3,
        targets=[TrajectoryTarget(np.zeros((6, 2, 1, 1)))],
        params=[FitParameter("epi.mu1_start", bounds=(-0.5, 0.5))],
        monitors=[monitors.Raw()],
        n_steps=6,
    )
    ze = prob_ec3.initial_z()
    ge = prob_ec3.evaluate(ze, compute_grad=True).grad_z
    fd_e = _fd_grad_array(lambda zv: prob_ec3.evaluate(zv, compute_grad=False).loss, ze, eps=2e-4)
    np.testing.assert_allclose(ge, fd_e, rtol=5e-2, atol=1e-4)

    # 4. FeatureTarget integer freq_mask, log_psd on zero signal, fcd_wasserstein.extract(), NaN rejection
    sig = np.vstack([np.sin(np.arange(32) * 0.4), np.cos(np.arange(32) * 0.4)]).T
    ft_psd = FeatureTarget(
        "welch_psd",
        np.array([1.0, 2.0, 3.0]),
        options={"nperseg": 16, "noverlap": 8, "fs": 50.0, "freq_mask": np.array([1, 2, 3])},
    )
    assert ft_psd.extract(sig).shape == (3, 2)
    zero_sig = np.zeros((32, 2))
    ft_zpsd = FeatureTarget("welch_psd", np.zeros((9, 2)), options={"nperseg": 16, "noverlap": 8, "fs": 50.0, "log_psd": True})
    lz, g_zpsd = ft_zpsd.loss_and_cotangent(np.arange(32), zero_sig, compute_grad=True)
    assert np.isfinite(lz) and np.all(np.isfinite(g_zpsd))
    sig3 = np.hstack([sig, 0.5 * sig[:, :1] + 0.1 * np.arange(32)[:, None]])
    assert FeatureTarget("fcd_wasserstein", np.zeros(1), options={"window_len": 8, "window_step": 4}).extract(sig3).size > 0
    with pytest.raises(ValueError, match="finite"):
        TrajectoryTarget(np.array([np.nan]))

    # 5. AdamWOptimizer(n_steps=1) applies update & ScipyOptimizer callback + no BFGS ftol warning + least_squares
    prob_opt = FitProblem(
        _build_rww_network(n_nodes=2, I_o=0.22),
        targets=[TrajectoryTarget(np.ones((6, 1, 2, 1)) * 0.4)],
        params=[FitParameter("ctx.I_o", bounds=(0.05, 0.7))],
        monitors=[monitors.Raw()],
        n_steps=6,
    )
    res_1 = AdamWOptimizer(lr=0.1).run(prob_opt, n_steps=1)
    assert not np.array_equal(res_1.z, prob_opt.initial_z())
    assert len(res_1.history_grad_norm) == len(res_1.history_loss)

    seen_cb = []
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always")
        ScipyOptimizer("BFGS", maxiter=3).run(prob_opt, callback=lambda i, l, z: seen_cb.append((i, l)))
    assert len(seen_cb) >= 1
    assert not any("Unknown solver options: ftol" in str(w.message) for w in wlog)
    res_ls = ScipyOptimizer("least_squares", maxiter=4).run(
        prob_opt, residual_fn=lambda zv: np.array([float(zv[0]) - 0.5])
    )
    assert abs(float(res_ls.z[0]) - 0.5) < 1e-4

    # 6. Delayed classic Simulator parity (sim.configure() time-varying history buffer)
    conn = connectivity.Connectivity(
        weights=np.array([[0.0, 0.3], [0.25, 0.0]]),
        tract_lengths=np.array([[0.0, 4.0], [4.0, 0.0]]),
        region_labels=np.array(["r0", "r1"]),
        centres=np.zeros((2, 3)),
        speed=np.array([1.0]),
    )
    conn.configure()
    m_c = ModelsEnum("ReducedWongWang").get_class()()
    sim_c = classic_sim.Simulator(
        model=m_c,
        connectivity=conn,
        coupling=sim_coupling.Linear(a=np.array([0.5])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[monitors.Raw()],
        simulation_length=5.0,
    ).configure()
    (_, y_classic), = sim_c.run()
    sim_pre = classic_sim.Simulator(
        model=ModelsEnum("ReducedWongWang").get_class()(),
        connectivity=conn,
        coupling=sim_coupling.Linear(a=np.array([0.5])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[monitors.Raw()],
        simulation_length=5.0,
    ).configure()
    prob_hist = FitProblem(sim_pre, targets=[TrajectoryTarget(np.zeros((10, 1, 2, 1)))], params=[FitParameter("model.I_o")])
    y_fit_pred = prob_hist.predict()[0][1]
    (_, y_sim_run), = sim_pre.run()
    np.testing.assert_allclose(y_fit_pred, y_sim_run, rtol=1e-5, atol=1e-5)

    # 7. ShootingProblem guards + freeze_x0 + .predict()
    with pytest.raises(ValueError, match="ShootingProblem"):
        ShootingProblem(
            _build_rww_network(n_nodes=2),
            np.zeros((8, 1, 2, 1)),
            [FitParameter("x0")],
            n_windows=2,
        )
    with pytest.raises(ValueError, match="hemodynamic"):
        ShootingProblem(
            _build_rww_network(n_nodes=2),
            np.zeros((8, 1, 2, 1)),
            [FitParameter("ctx.I_o")],
            monitors=[monitors.BalloonWindkessel(period=20.0, drive_baseline=0.2, drive_scale=40.0)],
            n_windows=2,
        )
    sh = ShootingProblem(
        _build_rww_network(n_nodes=2),
        np.ones((8, 1, 2, 1)) * 0.25,
        [FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_windows=2,
        freeze_x0=True,
        anchor_x0_weight=1.0,
    )
    assert len(sh.predict()) == 2
    ev_sh = sh.evaluate(sh.initial_z(), compute_grad=True)
    assert np.all(ev_sh.grad_z[sh.param_dim : sh.param_dim + sh.state_flat_dim] == 0.0)

    # 8. run_ir_sweep cv_min pre-sizing
    net_sw = _build_rww_network(dt=0.5, cv=2.0)
    sres = run_ir_sweep(net_sw, 6, {"conduction_speed": [2.0, 0.4]}, monitors=[monitors.Raw()])
    assert sres.n_completed == 2


def test_api_coherence_sweep_and_fit():
    """Verify full coherence across Sweep (nb/CppBackend/IR) and Fit (FitProblem/Shooting)."""
    import warnings
    from tvb.datatypes import equations, patterns, projections, sensors
    from tvb.simulator import models as sim_models
    from tvb.simulator.backend.cpp import notebook as nb
    from tvb.simulator.backend.cpp.ir_adapters import (
        run_ir_sweep,
        run_ir_sweep_result,
    )
    from tvb.simulator.fit import (
        FitParamsCatalog,
        available_fit_params,
    )
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
    from tvb.simulator.mosaic.stimulus_utils import create_stimulus

    dt = 0.5
    n_nodes = 2
    n_steps = 10
    x0 = np.array([[[0.2], [-0.15]]], dtype=np.float32)

    # ------------------------------------------------------------------
    # 1. Stimulus scale fitting & gradients (Mosaic CouplingSlot + Classic StateDerivative)
    # ------------------------------------------------------------------
    def _build_stim_mosaic(scale_true: float = 1.0):
        w = np.array([[0.0, 0.3], [0.25, 0.0]], dtype=np.float64)
        l = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        conn = connectivity.Connectivity(
            weights=w,
            tract_lengths=l,
            region_labels=np.array(["r0", "r1"]),
            centres=np.zeros((2, 3)),
            speed=np.array([2.0]),
        )
        conn.configure()
        m = sim_models.Linear(gamma=np.array([-0.3]))
        m.configure()
        sn = Subnetwork(
            name="lin",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=n_nodes,
            projections=[
                IntraProjection(
                    weights=sp.csr_matrix(w),
                    lengths=sp.csr_matrix(l),
                    cv=2.0,
                    dt=dt,
                    cfun=mosaic_coupling.Linear(a=np.array([0.4])),
                    source_cvar=np.r_[0],
                    target_cvar=np.r_[0],
                )
            ],
        ).configure()
        stim_pat = patterns.StimuliRegion(
            connectivity=conn,
            temporal=equations.Sinusoid(parameters={"amp": 1.0, "frequency": 0.12}),
            weight=np.array([1.2, -0.5]),
        )
        st = create_stimulus(
            target_subnet=sn,
            stimulus=stim_pat,
            stimulus_cvar=np.r_[0],
            projection_scale=float(scale_true),
        )
        st.configure(simulation_length=n_steps * dt)
        sn.stimuli = [st]
        return NetworkSet(subnets=[sn]).configure()

    net_stim_true = _build_stim_mosaic(scale_true=1.8)
    prob_stim_ref = FitProblem(
        net_stim_true,
        targets=[TrajectoryTarget(np.zeros((n_steps, 1, n_nodes, 1)))],
        params=[FitParameter("lin.gamma")],
        monitors=[monitors.Raw()],
        n_steps=n_steps,
        initial_states=[x0],
    )
    y_stim_true = prob_stim_ref.predict()[0][1]

    for stim_key in ("lin.stim.0.scale", "lin.stim.scale", "stimulus.scale"):
        prob_s = FitProblem(
            _build_stim_mosaic(scale_true=1.0),
            targets=[TrajectoryTarget(y_stim_true, loss="mse", weight=50.0)],
            params=[FitParameter(stim_key, initial=0.8, bounds=(0.0, 4.0))],
            monitors=[monitors.Raw()],
            n_steps=n_steps,
            initial_states=[x0],
        )
        z_s = prob_s.initial_z()
        ev_s = prob_s.evaluate(z_s, compute_grad=True)
        fd_s = _fd_grad_array(
            lambda zv: prob_s.evaluate(zv, compute_grad=False).loss, z_s, eps=1e-3
        )
        np.testing.assert_allclose(ev_s.grad_z, fd_s, rtol=3e-2, atol=2e-3)

    res_stim_fit = ScipyOptimizer("L-BFGS-B", maxiter=25).run(prob_s)
    # Initial projection_scale was 1.0; fitted stim scale is multiplier relative to configured stim
    assert abs(float(res_stim_fit.params["stimulus.scale"][0]) - 1.8) < 0.05

    # Classic Simulator stimulus.scale gradient vs FD + optimization + model.a
    conn_cl = connectivity.Connectivity(
        weights=np.array([[0.0, 0.3], [0.25, 0.0]]),
        tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["r0", "r1"]),
        centres=np.zeros((2, 3)),
        speed=np.array([np.inf]),
    )
    conn_cl.configure()

    def _build_classic_stim_sim(stim_amp: float = 1.0, g_a: float = -0.5):
        m = sim_models.Generic2dOscillator(a=np.array([float(g_a)]))
        m.configure()
        stim = patterns.StimuliRegion(
            connectivity=conn_cl,
            temporal=equations.PulseTrain(parameters={"onset": 1.0, "T": 10.0, "tau": 2.5, "amp": float(stim_amp)}),
            weight=np.array([1.0, 0.4]),
        )
        return classic_sim.Simulator(
            model=m,
            connectivity=conn_cl,
            coupling=sim_coupling.Linear(a=np.array([0.3])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=(monitors.Raw(),),
            stimulus=stim,
            initial_conditions=np.tile(np.array([[[0.1], [-0.1]], [[0.0], [0.0]]]), (1, 1, 1, 1)),
            simulation_length=n_steps * dt,
        ).configure()

    sim_cl_ref = _build_classic_stim_sim(stim_amp=1.5, g_a=-0.4)
    p_cl_ref = FitProblem(sim_cl_ref, targets=[TrajectoryTarget(np.zeros((n_steps, 1, 2, 1)))], params=[FitParameter("model.a")])
    y_cl_true = p_cl_ref.predict()[0][1]

    sim_cl_fit = _build_classic_stim_sim(stim_amp=1.0, g_a=-0.4)
    prob_cl = FitProblem(
        sim_cl_fit,
        targets=[TrajectoryTarget(y_cl_true, loss="mse", weight=50.0)],
        params=[FitParameter("stimulus.scale", initial=0.7, bounds=(0.0, 4.0))],
    )
    z_cl = prob_cl.initial_z()
    ev_cl = prob_cl.evaluate(z_cl, compute_grad=True)
    fd_cl = _fd_grad_array(lambda zv: prob_cl.evaluate(zv, compute_grad=False).loss, z_cl, eps=1e-3)
    np.testing.assert_allclose(ev_cl.grad_z, fd_cl, rtol=3e-2, atol=2e-3)
    res_cl_fit = ScipyOptimizer("L-BFGS-B", maxiter=20).run(prob_cl)
    assert abs(float(res_cl_fit.params["stimulus.scale"][0]) - 1.5) < 0.08

    # ------------------------------------------------------------------
    # 2. Cross-aliases & multi-projection ambiguity between Sweep and Fit
    # ------------------------------------------------------------------
    net_alias = _build_rww_network(dt=0.5, n_nodes=2, cv=2.0)
    for key in ("coupling_scale", "coupling_a", "cv", "conduction_speed", "model.I_o", "coupling.a", "coupling.scale"):
        fp_al = FitProblem(
            net_alias,
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[FitParameter(key)],
            monitors=[monitors.Raw()],
            n_steps=4,
        )
        assert fp_al.dim >= 1
        sr_al = nb.sweep(net_alias, n_steps=4, width=1, workers=1, **{key: [0.5, 1.0]})
        assert sr_al.tavg["ctx"].shape[0] == 2

    # Multi-inter-projection ambiguity must raise ValueError in BOTH Fit and Sweep
    def _build_two_inter():
        a = Subnetwork(name="A", model=sim_models.Linear(gamma=np.array([-0.4])), scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
        b = Subnetwork(name="B", model=sim_models.Linear(gamma=np.array([-0.5])), scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
        c = Subnetwork(name="C", model=sim_models.Linear(gamma=np.array([-0.6])), scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
        w2 = np.array([[0.0, 0.3], [0.2, 0.0]])
        l2 = np.array([[0.0, 1.5], [1.5, 0.0]])
        p1 = InterProjection(source=a, target=b, weights=sp.csr_matrix(w2), lengths=sp.csr_matrix(l2), cv=1.5, dt=0.5, cfun=mosaic_coupling.Linear(a=np.array([0.4])), source_cvar=np.r_[0], target_cvar=np.r_[0])
        p2 = InterProjection(source=b, target=c, weights=sp.csr_matrix(w2), lengths=sp.csr_matrix(l2), cv=2.0, dt=0.5, cfun=mosaic_coupling.Linear(a=np.array([0.6])), source_cvar=np.r_[0], target_cvar=np.r_[0])
        return NetworkSet(subnets=[a, b, c], projections=[p1, p2]).configure()

    net_2inter = _build_two_inter()
    with pytest.raises(ValueError, match="[Aa]mbiguous"):
        FitProblem(
            net_2inter,
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[FitParameter("coupling_scale")],
            subnet_monitors={"B": [monitors.Raw()]},
            n_steps=4,
        )
    with pytest.raises(ValueError, match="[Aa]mbiguous"):
        nb.sweep(net_2inter, 4, width=1, workers=1, coupling_scale=[0.5, 1.0])

    # Bare "cv" broadcasts across all delayed projections with a UserWarning;
    # explicit "<proj>.cv" takes precedence over bare "cv".
    with pytest.warns(UserWarning, match="broadcasts"):
        prob_bcv = FitProblem(
            net_2inter,
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[FitParameter("cv", bounds=(0.5, 5.0))],
            subnet_monitors={"B": [monitors.Raw()]},
            n_steps=4,
        )
    assert prob_bcv.layout.slots[0].proj_indices == (0, 1)
    with pytest.warns(UserWarning, match="broadcasts"):
        sw_bcv = nb.sweep(net_2inter, 4, width=1, workers=1, cv=[0.5, 1.0])
    assert sw_bcv.tavg["B"].shape[0] == 2

    with pytest.warns(UserWarning, match="precedence"):
        prob_ov_cv = FitProblem(
            net_2inter,
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[
                FitParameter("cv", bounds=(0.5, 5.0)),
                FitParameter("A_to_B.cv", bounds=(0.5, 5.0)),
            ],
            subnet_monitors={"B": [monitors.Raw()]},
            n_steps=4,
        )
    assert prob_ov_cv.layout.slots[0].proj_indices == (1,)
    assert prob_ov_cv.layout.slots[1].proj_indices == (0,)
    with pytest.warns(UserWarning, match="precedence"):
        sw_ov_cv = nb.sweep(
            net_2inter,
            4,
            width=1,
            workers=1,
            **{"cv": [1.0, 2.0], "A_to_B.cv": [0.8, 0.8]},
        )
    assert sw_ov_cv.tavg["B"].shape[0] == 2

    # ------------------------------------------------------------------
    # 3. available_fit_params / nb.available_sweep_params & Simulator types
    # ------------------------------------------------------------------
    af_mosaic = available_fit_params(_build_stim_mosaic())
    assert isinstance(af_mosaic, FitParamsCatalog) and isinstance(af_mosaic, dict)
    assert {"coupling", "projection", "model", "stimulus", "initial_state", "monitor"} == set(af_mosaic.keys())
    assert "lin.I_o" not in af_mosaic["model"] and "lin.gamma" in af_mosaic["model"]
    assert "lin.stim.0.scale" in af_mosaic["stimulus"]
    af_pretty = str(af_mosaic)
    assert "ShootingProblem" in af_pretty
    assert "CubicHermite" in af_pretty
    assert "sparse CSR" in af_pretty
    assert "FitProblem only" in af_pretty

    # ShootingProblem scoping omits x0, stimuli, and bw/hrf while keeping EEG gain
    sens_eeg = sensors.SensorsEEG(
        labels=np.array(["Fz", "Cz"]),
        locations=np.array([[0.0, 0.7, 0.7], [0.0, 0.0, 1.0]]),
    )
    gain_mat = np.array([[0.8, -0.2], [0.1, 0.9]], dtype=np.float32)
    eeg_mon = monitors.EEG(
        period=1.0,
        sensors=sens_eeg,
        reference="average",
        projection=projections.ProjectionSurfaceEEG(projection_data=gain_mat),
        obsnoise=None,
    )
    eeg_mon._gain = gain_mat.copy()
    bold_mon = monitors.Bold(period=10.0)
    af_full_mm = available_fit_params(_build_stim_mosaic(), monitors=[eeg_mon, bold_mon])
    assert "mon.0.gain" in af_full_mm["monitor"] and "mon.1.hrf" in af_full_mm["monitor"]
    assert "FitProblem only" in af_full_mm.pretty()

    af_shoot_mm = available_fit_params(_build_stim_mosaic(), monitors=[eeg_mon, bold_mon], for_shooting=True)
    assert af_shoot_mm["stimulus"] == []
    assert af_shoot_mm["initial_state"] == []
    assert af_shoot_mm["monitor"] == ["mon.0.gain"]
    assert "omitted" in af_shoot_mm.pretty()

    sh_cat_prob = ShootingProblem(
        net_alias,
        np.ones((6, 1, 2, 1)) * 0.25,
        [FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_windows=2,
    )
    sh_cat = sh_cat_prob.available_params()
    assert isinstance(sh_cat, FitParamsCatalog)
    assert sh_cat["initial_state"] == [] and "ShootingProblem" in str(sh_cat)

    msim = MosaicSimulator(nets=_build_rww_network(dt=0.5, n_nodes=2), monitors=[monitors.Raw()], simulation_length=3.0)
    msim.configure()
    msim_bold = MosaicSimulator(nets=_build_rww_network(dt=0.5, n_nodes=2), monitors=[monitors.Bold(period=10.0)], simulation_length=20.0)
    msim_bold.configure()
    assert available_fit_params(msim_bold)["monitor"]  # exposes mon.0.hrf
    assert nb.available_sweep_params(msim) == msim.nets.available_sweep_params()
    af_cl_nb = nb.available_sweep_params(sim_cl_ref)
    assert isinstance(af_cl_nb, FitParamsCatalog)
    assert list(af_cl_nb.keys()) == list(available_fit_params(sim_cl_ref).keys())

    # ------------------------------------------------------------------
    # 4. Duration aliases & subnet_monitors parity
    # ------------------------------------------------------------------
    prob_nstep = FitProblem(
        net_alias,
        targets=[TrajectoryTarget(np.zeros((6, 1, 2, 1)))],
        params=[FitParameter("ctx.I_o")],
        subnet_monitors={"ctx": [monitors.Raw()]},
        nstep=6,
    )
    assert prob_nstep.n_steps == 6
    with pytest.raises(ValueError, match="Conflicting"):
        FitProblem(
            net_alias,
            targets=[TrajectoryTarget(np.zeros((6, 1, 2, 1)))],
            params=[FitParameter("ctx.I_o")],
            monitors=[monitors.Raw()],
            nstep=6,
            n_steps=8,
        )
    with pytest.raises(ValueError, match="Specify at most one"):
        nb.sweep(net_alias, 6, n_steps=6, width=1, workers=1, coupling_scale=[0.5, 1.0])
    sh_sub = ShootingProblem(
        net_alias,
        np.ones((6, 1, 2, 1)) * 0.25,
        [FitParameter("ctx.I_o")],
        subnet_monitors={"ctx": [monitors.Raw()]},
        n_windows=2,
    )
    assert len(sh_sub.predict()) == 2

    # ------------------------------------------------------------------
    # 5. mosaic.Simulator & classic.Simulator sweep behavior
    # ------------------------------------------------------------------
    sr_msim = nb.sweep(msim, width=1, workers=1, monitor="raw", coupling_scale=[0.2, 0.5])
    assert sr_msim.raw["ctx"].shape[1] == 6  # 3.0 ms / 0.5 ms
    ir_msim = run_ir_sweep_result(msim, {"coupling_scale": [0.2, 0.5]}, width=1)
    assert ir_msim.raw["ctx"].shape[1] == 6

    sr_cl = nb.sweep(sim_cl_ref, width=1, workers=1, **{"model.a": [-0.5, -0.4]})
    assert sr_cl.sweep_values.shape == (2, 1)
    assert sr_cl.merged_tavg.shape[0] == 2
    with pytest.raises(TypeError, match="run_ir_sweep|FitProblem"):
        run_ir_sweep_result(sim_cl_ref, {"model.a": [-0.5, -0.4]})

    # Classic Simulator in run_ir_sweep matches FitProblem single runs
    ir_cl_sw = run_ir_sweep(
        sim_cl_fit,
        {"stimulus.scale": [0.8, 1.5], "model.a": [-0.5, -0.4]},
        width=1,
    )
    _, sw_cl_trace = ir_cl_sw.monitor_outputs[0]
    for row_i, (ss, ga) in enumerate([(0.8, -0.5), (1.5, -0.4)]):
        s_one = _build_classic_stim_sim(stim_amp=ss, g_a=ga)
        p_one = FitProblem(s_one, targets=[TrajectoryTarget(np.zeros((n_steps, 1, 2, 1)))], params=[FitParameter("model.a")])
        y_one = p_one.predict()[0][1]
        np.testing.assert_allclose(sw_cl_trace[row_i], y_one, rtol=1e-4, atol=1e-4)

    # Delayed classic Simulator with default random history.buffer raises ValueError unless initial_states passed
    conn_del = connectivity.Connectivity(
        weights=np.array([[0.0, 0.3], [0.25, 0.0]]),
        tract_lengths=np.array([[0.0, 4.0], [4.0, 0.0]]),
        region_labels=np.array(["r0", "r1"]),
        centres=np.zeros((2, 3)),
        speed=np.array([1.0]),
    )
    conn_del.configure()
    sim_del_rand = classic_sim.Simulator(
        model=sim_models.Generic2dOscillator(),
        connectivity=conn_del,
        coupling=sim_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.Raw(),),
        simulation_length=4.0,
    ).configure()
    with pytest.raises(ValueError, match="history\\.buffer|initial_states"):
        run_ir_sweep(sim_del_rand, {"model.a": [-0.5, -0.4]}, width=1)
    x0_cl = np.zeros((2, 2, 1), dtype=np.float32)
    ir_del_ok = run_ir_sweep(sim_del_rand, {"model.a": [-0.5, -0.4]}, initial_states=[x0_cl], width=1)
    assert ir_del_ok.n_completed == 2

    # ------------------------------------------------------------------
    # 6. Smooth FeatureTargets (mean, var, std, rms, skewness, kurtosis, log_power) + VBI hints
    # ------------------------------------------------------------------
    rng_f = np.random.default_rng(19)
    y_sig = 0.5 + 0.4 * np.sin(np.linspace(0.0, 4.0, 24))[:, None] + 0.1 * rng_f.normal(size=(24, 3))
    tgt_sig = 0.2 * np.ones(3)
    for feat_name in ("mean", "var", "std", "rms", "skewness", "kurtosis", "log_power"):
        ft_sm = FeatureTarget(feat_name, tgt_sig)
        _val, g_an = ft_sm.loss_and_cotangent(np.arange(24), y_sig, compute_grad=True)
        g_fd = _fd_grad_array(
            lambda v: ft_sm.loss_and_cotangent(np.arange(24), v, compute_grad=False)[0],
            y_sig,
            eps=1e-5,
        )
        np.testing.assert_allclose(g_an, g_fd, rtol=1e-4, atol=1e-5, err_msg=f"feature={feat_name}")

    # End-to-end FitProblem gradient check with smooth moment features
    prob_feat = FitProblem(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.33),
        targets=[
            FeatureTarget("mean", np.array([0.2, 0.25]), weight=1.0),
            FeatureTarget("var", np.array([1e-3, 1e-3]), weight=10.0),
            FeatureTarget("rms", np.array([0.25, 0.3]), weight=1.0),
        ],
        params=[FitParameter("ctx.I_o", bounds=(0.1, 0.6))],
        monitors=[monitors.Raw()],
        n_steps=12,
        initial_states=[np.array([[[0.15], [0.22]]], dtype=np.float32)],
    )
    zf = prob_feat.initial_z()
    gf = prob_feat.evaluate(zf, compute_grad=True).grad_z
    fdf = _fd_grad_array(lambda zv: prob_feat.evaluate(zv, compute_grad=False).loss, zf, eps=5e-4)
    np.testing.assert_allclose(gf, fdf, rtol=4e-2, atol=2e-3)

    for disc_name in ("zero_crossing", "peak_freq", "median", "entropy", "min", "max", "interq_range", "burstiness"):
        with pytest.raises(ValueError, match="non-differentiable|discrete|non-smooth|order statistic|quantile|histogram|piecewise|surrogate|moments|soft_peak_freq|sweep"):
            FeatureTarget(disc_name, np.zeros(2))

    # ------------------------------------------------------------------
    # 7. z_from_sweep, score_sweep, and elapsed/elapsed_seconds aliases
    # ------------------------------------------------------------------
    sw_grid = nb.sweep(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.30),
        n_steps=10,
        grid=True,
        width=1,
        workers=1,
        monitor="raw",
        initial_states=[np.array([[[0.15], [0.22]]], dtype=np.float32)],
        **{"ctx.I_o": [0.20, 0.35, 0.50], "coupling_scale": [0.2, 0.6]},
    )
    assert np.isclose(sw_grid.elapsed, sw_grid.elapsed_seconds) and sw_grid.elapsed >= 0.0

    prob_ref_b = FitProblem(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.35, coupling_a=0.6),
        targets=[TrajectoryTarget(np.zeros((10, 1, 2, 1)))],
        params=[FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_steps=10,
        initial_states=[np.array([[[0.15], [0.22]]], dtype=np.float32)],
    )
    y_b = prob_ref_b.predict()[0][1]

    prob_bridge = FitProblem(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.25, coupling_a=0.3),
        targets=[TrajectoryTarget(y_b, loss="mse", weight=10.0)],
        params=[
            FitParameter("ctx.I_o", bounds=(0.1, 0.6)),
            FitParameter("coupling_scale", bounds=(0.05, 1.5)),
        ],
        monitors=[monitors.Raw()],
        n_steps=10,
        initial_states=[np.array([[[0.15], [0.22]]], dtype=np.float32)],
    )
    top3 = prob_bridge.score_sweep(sw_grid, top_k=3)
    assert len(top3["top_z"]) == 3
    ranking = top3["ranking"]
    assert all(top3["losses"][ranking[i]] <= top3["losses"][ranking[i + 1]] for i in range(len(ranking) - 1))
    best_row = top3["best_index"]
    best_loss = top3["best_loss"]
    best_z = top3["best_z"]
    np.testing.assert_allclose(best_z, prob_bridge.z_from_sweep(sw_grid, best_row))
    np.testing.assert_allclose(best_loss, prob_bridge.evaluate(best_z, compute_grad=False).loss, rtol=1e-6)

    # Also support ir.SweepResult + explicit param_grid
    ir_grid_res = run_ir_sweep(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.30),
        10,
        {"ctx.I_o": [0.20, 0.35], "coupling_scale": [0.2, 0.6]},
        monitors=[monitors.Raw()],
        initial_states=[np.array([[[0.15], [0.22]]], dtype=np.float32)],
        width=1,
    )
    ir_scores = prob_bridge.score_sweep(
        ir_grid_res,
        param_grid={"ctx.I_o": [0.20, 0.35], "coupling_scale": [0.2, 0.6]},
    )
    assert len(ir_scores["losses"]) == 2
    ir_rank = ir_scores["ranking"]
    assert ir_scores["losses"][ir_rank[0]] <= ir_scores["losses"][ir_rank[1]]

    res_br = ScipyOptimizer("L-BFGS-B", maxiter=8).run(prob_bridge, z0=best_z)
    assert np.isclose(res_br.elapsed, res_br.elapsed_seconds) and res_br.elapsed >= 0.0
    assert isinstance(prob_bridge.available_params(), FitParamsCatalog)


def test_fresh_review_regressions():
    """Targeted regression tests covering all fresh review findings across fit, IR, and optimization."""
    import typing
    import warnings
    from tvb.simulator import models as sim_models, noise as sim_noise
    from tvb.simulator.backend.cpp import notebook as nb
    from tvb.simulator.backend.cpp.ir_adapters import _pack_model_params, run_ir_sweep
    from tvb.simulator.fit import (
        CustomTarget,
        FitParamsCatalog,
        Simplex,
        available_fit_params,
        pack_model_params,
    )

    # 1. Typing annotation, public pack_model_params, PreSigmoidal.globalT, and comma sep
    from tvb.simulator.fit.params import ParamLayout
    hints = typing.get_type_hints(FitParamsCatalog.__init__)
    assert "data" in hints
    m_rww = sim_models.ReducedWongWang()
    m_rww.configure()
    np.testing.assert_array_equal(pack_model_params(m_rww, 2), _pack_model_params(m_rww, 2))

    # PreSigmoidal(dynamic=False) filtering + hyphenated recorder name in ParamLayout regex
    w2 = sp.csr_matrix([[0.0, 0.3], [0.2, 0.0]])
    proj_ps = IntraProjection(
        weights=w2,
        lengths=sp.csr_matrix((np.array([2.0, 2.0]), w2.indices, w2.indptr), shape=w2.shape),
        cv=2.0,
        dt=0.5,
        cfun=mosaic_coupling.PreSigmoidal(dynamic=False),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn_l = Subnetwork(
        name="ctx_l",
        model=sim_models.ReducedWongWang(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        projections=[proj_ps],
    ).configure()
    net_h = NetworkSet(subnets=[sn_l]).configure()
    cat_h = available_fit_params(net_h)
    assert "ctx_l.intra.globalT" not in cat_h["projection"]
    assert " , " not in cat_h.pretty() and ",  " not in cat_h.pretty()
    with pytest.raises(ValueError, match="dynamic=True"):
        FitProblem(
            net_h,
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[FitParameter("ctx_l.intra.globalT")],
            monitors=[monitors.Raw()],
            n_steps=4,
        )
    p_hy = FitProblem(
        net_h,
        targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
        params=[FitParameter("ctx_l.I_o")],
        monitors=[monitors.Bold(period=10.0)],
        n_steps=4,
    )
    lay_hy = ParamLayout(
        p_hy.net_spec,
        p_hy.mon_specs,
        [FitParameter("bold-rec.hrf")],
        recorder_names={"bold-rec": 0},
    )
    assert lay_hy.slots[0].spec.path == "bold-rec.hrf"

    # 2. Fisher excess kurtosis, kuramoto zero-loss, new features, multi-VOI, broadcast weights, CustomTarget validation
    rng = np.random.default_rng(77)
    y_sig = 0.6 + 0.3 * np.sin(np.linspace(0.0, 6.0, 32))[:, None] + 0.08 * rng.normal(size=(32, 3))
    k_ex = FeatureTarget("kurtosis", np.zeros(3)).extract(y_sig)
    np.testing.assert_allclose(k_ex, sp_stats.kurtosis(y_sig, axis=0, fisher=True), rtol=1e-4, atol=1e-4)
    k_pearson = FeatureTarget("kurtosis", np.zeros(3), options={"fisher": False}).extract(y_sig)
    np.testing.assert_allclose(k_pearson, k_ex + 3.0, rtol=1e-12, atol=1e-12)

    ft_kura = FeatureTarget("kuramoto", np.zeros(2))
    kura_ex = ft_kura.extract(y_sig)
    l_k0, g_k0 = FeatureTarget("kuramoto", kura_ex).loss_and_cotangent(np.arange(32), y_sig, compute_grad=True)
    assert l_k0 == 0.0 and g_k0 is not None and np.allclose(g_k0, 0.0)

    for fname, tgt_val, opt_d in [
        ("fc", np.zeros((3, 3)), {}),
        ("psd", np.zeros((17, 3)), {"dt": 1.0}),
        ("psd_raw", np.zeros((17, 3)), {"dt": 1.0}),
        ("periodogram_psd", np.zeros((17, 3)), {"dt": 1.0, "normalize": True}),
        ("centroid", np.zeros(3), {}),
        ("spectral_centroid", np.zeros(3), {"dt": 1.0}),
        ("iqr", np.zeros(3), {}),
        ("median_abs_dev", np.zeros(3), {}),
    ]:
        ft_n = FeatureTarget(fname, tgt_val, options=opt_d)
        _, g_an = ft_n.loss_and_cotangent(np.arange(32), y_sig, compute_grad=True)
        g_fd = _fd_grad_array(
            lambda v: ft_n.loss_and_cotangent(np.arange(32), v, compute_grad=False)[0],
            y_sig,
            eps=1e-6,
        )
        np.testing.assert_allclose(g_an, g_fd, rtol=2e-3, atol=1e-4, err_msg=f"feature={fname}")

    # Multi-VOI natural 3D target & broadcastable weights & empty post-burn guard & CustomTarget shape error
    y_4d = rng.normal(size=(10, 2, 3, 1))
    l_mv, g_mv = FeatureTarget("mean", np.zeros((2, 3, 1))).loss_and_cotangent(np.arange(10), y_4d, compute_grad=True)
    assert np.isfinite(l_mv) and g_mv.shape == y_4d.shape
    l_bw, g_bw = TrajectoryTarget(
        np.zeros((10, 2, 3, 1)),
        weights=np.array([[[[1.0]], [[2.0]]]])[:, :2, :1, :],
    ).loss_and_cotangent(np.arange(10), y_4d, compute_grad=True)
    assert np.isfinite(l_bw) and g_bw.shape == y_4d.shape
    with pytest.raises(ValueError, match="0 post-burn"):
        TrajectoryTarget(np.zeros((1, 1, 2, 1))).loss_and_cotangent(np.zeros(0), np.zeros((0, 1, 2, 1)))
    with pytest.raises(ValueError, match="shape"):
        CustomTarget(lambda d: (0.0, np.zeros(2))).loss_and_cotangent(np.arange(4), np.zeros((4, 1, 2, 1)))

    # 3. ScipyOptimizer("least_squares") with voi + priors error + ShootingProblem continuity & frozen subspace minimize
    net_ls = _build_rww_network(dt=0.5, n_nodes=2, I_o=0.35)
    x0_ls = np.full((1, 2, 1), 0.2, dtype=np.float32)
    y_ls = FitProblem(
        net_ls,
        [TrajectoryTarget(np.zeros((6, 1, 2, 1)))],
        [FitParameter("ctx.I_o")],
        monitors=[monitors.Raw()],
        n_steps=6,
        initial_states=[x0_ls],
    ).predict()[0][1]
    prob_ls = FitProblem(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.25),
        targets=[TrajectoryTarget(y_ls[:, 0:1, :, :], voi=0, loss="mse", weights=np.array([1.0, 2.0]).reshape(1, 1, 2, 1))],
        params=[FitParameter("ctx.I_o", bounds=(0.1, 0.6)), FitParameter("ctx.tau_s", bounds=(50.0, 150.0))],
        monitors=[monitors.Raw()],
        n_steps=6,
        initial_states=[x0_ls],
    )
    prob_ls.freeze(["ctx.tau_s"])
    z_ls0 = prob_ls.initial_z().copy()
    init_ls_loss = prob_ls.evaluate(z_ls0, compute_grad=False).loss
    res_frz = ScipyOptimizer("L-BFGS-B", maxiter=8).run(prob_ls, z0=z_ls0)
    assert res_frz.z[1] == z_ls0[1]  # frozen axis untouched
    prob_ls.unfreeze(["ctx.tau_s"])
    prob_ls.freeze(["ctx.I_o", "ctx.tau_s"])
    res_all_frz = ScipyOptimizer("L-BFGS-B", maxiter=8).run(prob_ls)
    assert res_all_frz.n_iter == 0
    prob_ls.unfreeze()
    prob_ls.freeze(["ctx.tau_s"])
    res_lsq = ScipyOptimizer("least_squares", maxiter=20).run(prob_ls)
    assert np.isfinite(res_lsq.loss) and res_lsq.loss < init_ls_loss * 0.05
    assert abs(float(res_lsq.params["ctx.I_o"][0]) - 0.35) < 0.05

    prob_ls_prior = FitProblem(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.25),
        targets=[TrajectoryTarget(y_ls)],
        params=[FitParameter("ctx.I_o")],
        priors=[GaussianPrior("ctx.I_o", mean=0.35, std=1.0)],
        monitors=[monitors.Raw()],
        n_steps=6,
        initial_states=[x0_ls],
    )
    with pytest.raises(ValueError, match="priors"):
        ScipyOptimizer("least_squares").run(prob_ls_prior)

    # 4. ShootingProblem period > dt + unfreeze() + low memory budget + OU rejection + empty guess guard
    y_tavg = FitProblem(
        net_ls,
        [TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
        [FitParameter("ctx.I_o")],
        monitors=[monitors.TemporalAverage(period=2.0)],
        n_steps=16,
        initial_states=[x0_ls],
    ).predict()[0][1]
    sh_p = ShootingProblem(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.25),
        target_data=y_tavg,
        params=[FitParameter("ctx.I_o", bounds=(0.1, 0.6))],
        monitors=[monitors.TemporalAverage(period=2.0)],
        n_windows=2,
        freeze_x0=True,
        anchor_x0_weight=0.5,
        initial_states=[x0_ls],
    )
    assert sh_p.steps_per_window == 8
    sh_p.unfreeze()
    assert sh_p.frozen_indices == []
    res_sh_lsq = ScipyOptimizer("least_squares", maxiter=6).run(sh_p)
    assert np.isfinite(res_sh_lsq.loss)

    sh_hi = ShootingProblem(net_ls, y_ls, [FitParameter("ctx.I_o")], monitors=[monitors.Raw()], n_windows=2, initial_states=[x0_ls], pool_memory_budget_bytes=512 * 1024 * 1024)
    sh_lo = ShootingProblem(net_ls, y_ls, [FitParameter("ctx.I_o")], monitors=[monitors.Raw()], n_windows=2, initial_states=[x0_ls], pool_memory_budget_bytes=4096)
    ev_hi = sh_hi.evaluate(sh_hi.initial_z(), compute_grad=True)
    ev_lo = sh_lo.evaluate(sh_lo.initial_z(), compute_grad=True)
    np.testing.assert_allclose(ev_lo.grad_z, ev_hi.grad_z, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="Expected 2"):
        ShootingProblem(net_ls, y_ls, [FitParameter("ctx.I_o")], monitors=[monitors.Raw()], n_windows=2, initial_states_per_window=[])

    sn_ou = Subnetwork(
        name="ctx",
        model=sim_models.ReducedWongWang(),
        scheme=integrators.HeunStochastic(dt=0.5, noise=sim_noise.Additive(ntau=2.0, nsig=np.array([1e-3]))),
        nnodes=2,
    ).configure()
    with pytest.raises(ValueError, match="colored OU noise"):
        ShootingProblem(NetworkSet(subnets=[sn_ou]).configure(), y_ls, [FitParameter("ctx.I_o")], monitors=[monitors.Raw()], n_windows=2)

    # 5. Midpoint burn-in score_sweep parity & OOB clamping warning
    prob_ta = FitProblem(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.30),
        targets=[TrajectoryTarget(np.zeros((2, 1, 2, 1)))],
        params=[FitParameter("ctx.I_o", bounds=(0.15, 0.55))],
        monitors=[monitors.TemporalAverage(period=4.0)],
        n_steps=24,
        burn_in=5.0,  # 10 steps; period=4ms=8 steps -> close steps [8, 16, 24] -> post_burn keeps [16, 24]
        initial_states=[x0_ls],
    )
    sw_ta2 = nb.sweep(
        _build_rww_network(dt=0.5, n_nodes=2, I_o=0.30),
        n_steps=24,
        width=1,
        workers=1,
        monitor="tavg",
        chunk_size=8,
        initial_states=[x0_ls],
        **{"ctx.I_o": [0.25, 0.35, 0.90]},
    )
    with pytest.warns(UserWarning, match="clamped"):
        sc_ta = prob_ta.score_sweep(sw_ta2)
    np.testing.assert_allclose(
        sc_ta["losses"][1],
        prob_ta.evaluate(prob_ta.z_from_sweep(sw_ta2, 1), compute_grad=False).loss,
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="outside SigmoidBox"):
        prob_ta.z_from_sweep(sw_ta2, 2)

    # 6. Simplex.forward_only, Priors validation, LinearizedMoments index checks, EpileptorCodim3 arc+derived conflict
    sx = Simplex()
    z_sx = np.array([0.3, -0.5, 0.8])
    np.testing.assert_allclose(sx.forward_only(z_sx), sx.forward_and_jac(z_sx)[0], rtol=1e-12)
    with pytest.raises(ValueError, match="K >= 2"):
        sx.forward_only(np.array([0.0]))
    with pytest.raises(ValueError, match="positive"):
        GaussianPrior("ctx.I_o", std=-1.0)
    with pytest.raises(ValueError, match="positive"):
        LaplacePrior("ctx.I_o", scale=0.0)
    with pytest.raises(ValueError, match="cvar_idx"):
        LinearizedMoments.find_fixed_point("ReducedWongWang", x0_ls.astype(np.float64), pack_model_params(m_rww, 2), cvar_idx=5)
    with pytest.raises(ValueError, match="obs_svar"):
        LinearizedMoments.lyapunov_fc(np.eye(2), np.eye(2), n_nodes=2, obs_svar=3)

    ec3 = sim_models.EpileptorCodim3()
    ec3.configure()
    sn_ec3 = Subnetwork(name="ec3", model=ec3, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=1).configure()
    with pytest.raises(ValueError, match="simultaneously"):
        FitProblem(
            NetworkSet(subnets=[sn_ec3]).configure(),
            targets=[TrajectoryTarget(np.zeros((4, 1, 1, 1)))],
            params=[FitParameter("ec3.mu1_start"), FitParameter("ec3.E0")],
            monitors=[monitors.Raw()],
            n_steps=4,
        )

    # 7. Classic run_ir_sweep check_classic_cpp_support guard
    class _HookedG2D(sim_models.Generic2dOscillator):
        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return super().dfun(state_variables, coupling, local_coupling)

    m_hk = _HookedG2D()
    m_hk.configure()
    conn_cl = connectivity.Connectivity(
        weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
        tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["r0", "r1"]),
        centres=np.zeros((2, 3)),
        speed=np.array([np.inf]),
    )
    conn_cl.configure()
    sim_hk = classic_sim.Simulator(
        model=m_hk,
        connectivity=conn_cl,
        coupling=sim_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.Raw(),),
        simulation_length=2.0,
    ).configure()
    with pytest.raises(NotImplementedError, match="not supported"):
        run_ir_sweep(sim_hk, {"model.a": [-0.5, -0.4]}, width=1)

    # 8. sys.float_info.max / inf conduction speed does not overflow float32 proj.cv to inf
    for huge_speed in (sys.float_info.max, np.inf):
        conn_huge = connectivity.Connectivity(
            weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
            tract_lengths=np.array([[0.0, 15.0], [15.0, 0.0]]),
            region_labels=np.array(["r0", "r1"]),
            centres=np.zeros((2, 3)),
            speed=np.array([huge_speed]),
        )
        conn_huge.configure()
        sim_huge = classic_sim.Simulator(
            model=sim_models.Generic2dOscillator(),
            connectivity=conn_huge,
            conduction_speed=float(huge_speed),
            coupling=sim_coupling.Linear(a=np.array([0.2])),
            integrator=integrators.HeunDeterministic(dt=0.5),
            monitors=(monitors.TemporalAverage(period=1.0),),
            backend="cpp",
        ).configure()
        chunks = [c for c in sim_huge(simulation_length=5.0) if c is not None]
        assert len(chunks) == 5


def test_fit_stage1_ux_ergonomics():
    """Verify Stage 1 fit UX: simulate, make_eeg_monitor, z_from_params, model_jacobian, LinearizedMoments."""
    from tvb.simulator import models as sim_models

    g2d = sim_models.Generic2dOscillator(a=np.array([-0.5]), b=np.array([-1.0]))
    g2d.configure()
    conn = connectivity.Connectivity(
        weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
        tract_lengths=np.array([[0.0, 6.0], [6.0, 0.0]]),
        region_labels=np.array(["a", "b"]),
        centres=np.zeros((2, 3)),
        orientations=np.zeros((2, 3)),
        cortical=np.ones(2, dtype=bool),
        speed=np.array([3.0]),
    )
    conn.configure()

    # 1. fit.make_eeg_monitor + fit.simulate on classic Simulator with cubic_delays
    gain = np.array([[0.8, -0.2], [0.1, 0.9]], dtype=np.float64)
    eeg = make_eeg_monitor(gain, period=1.0)
    sim_cl = classic_sim.Simulator(
        model=g2d,
        connectivity=conn,
        coupling=sim_coupling.Linear(a=np.array([0.3])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=1.0), eeg),
        simulation_length=6.0,
    ).configure()
    outs_sim = simulate(sim_cl, params={"coupling.a": 0.4}, cubic_delays=True)
    assert len(outs_sim) == 2
    assert outs_sim[0][1].shape[2] == 2
    assert outs_sim[1][1].shape[2] == 2

    # 2. FitProblem.z_from_params + dict predict/evaluate
    prob = FitProblem(
        sim_cl,
        targets=[
            TrajectoryTarget(outs_sim[0][1], monitor_idx=0),
            TrajectoryTarget(outs_sim[1][1], monitor_idx=1),
        ],
        params=[FitParameter("coupling.a"), FitParameter("model.a")],
    )
    z_map = prob.z_from_params({"coupling.a": 0.4, "classic.a": -0.5})
    pred = prob.predict({"coupling.a": 0.4, "model.a": -0.5})
    np.testing.assert_allclose(pred[0][1], outs_sim[0][1], rtol=1e-4, atol=1e-4)
    ev = prob.evaluate({"coupling.a": 0.4, "model.a": -0.5}, compute_grad=True)
    assert np.isfinite(ev.loss) and ev.grad_z.shape == z_map.shape
    with pytest.raises(ValueError, match="Unknown FitProblem parameter"):
        prob.z_from_params({"nonexistent_param": 1.0})

    # 3. fit.model_jacobian and flat linearized functions (+ LinearizedMoments compat)
    rww = sim_models.ReducedWongWang(w=np.array([0.9]))
    rww.configure()
    x0 = np.full((1, 2, 1), 0.1, dtype=np.float64)
    jac = model_jacobian(rww, x0, param_overrides={"w": 0.85})
    assert "J_x" in jac and jac["J_x"].shape == (2, 1, 1, 1)

    w_mat = np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float64)
    xs, ok = find_fixed_point(rww, x0, weights=w_mat, coupling_a=0.5)
    assert ok
    A0, Ac = network_jacobian(rww, xs, w_mat, coupling_a=0.5)
    fc_tgt = lyapunov_fc(A0 + Ac, 1e-4 * np.eye(2), obs_svar=0, n_nodes=2)
    freqs_hz = np.array([2.0, 10.0, 20.0])
    psd = analytical_psd(A0 + Ac, 1e-4 * np.eye(2), freqs_hz)
    assert psd.shape == (3, 2) and np.all(np.isfinite(psd)) and np.all(psd >= 0)
    assert np.allclose(LinearizedMoments.analytical_psd(A0 + Ac, 1e-4 * np.eye(2), freqs_hz), psd)
    ws = warmstart_fc(
        rww,
        fc_tgt,
        w_mat,
        x0,
        optimize_params=["w"],
        maxiter=10,
    )
    assert "params" in ws and ws["params"].shape == (2, len(ws["param_vector"]))

    # Backwards-compatible LinearizedMoments namespace still works identically.
    xs_compat, ok_compat = LinearizedMoments.find_fixed_point(
        rww, x0, weights=w_mat, coupling_a=0.5
    )
    assert ok_compat and np.allclose(xs_compat, xs)


def test_stage1b_linearized_and_fit_regressions():
    """Verify Stage 1B fixes across linearized analysis, ParamLayout, FitProblem, targets, and optimizers."""
    from tvb.simulator import models as sim_models
    from tvb.simulator.fit import Simplex, available_fit_params, pack_model_params
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

    # 1. lyapunov_fc unstable A & non-positive obs_svar=1; scalar analytical_psd + unstable guard
    with pytest.raises(ValueError, match="Hurwitz"):
        lyapunov_fc(np.array([[0.1, 0.0], [0.0, -1.0]]), np.eye(2), n_nodes=2)
    with pytest.raises(ValueError, match="Hurwitz"):
        lyapunov_fc(np.array([[0.0, 0.0], [0.0, -1.0]]), np.eye(2), n_nodes=2)
    A_dec = np.diag([-2.0, -2.0, -1.5, -1.5])
    Q_part = np.diag([1e-3, 1e-3, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-positive"):
        lyapunov_fc(A_dec, Q_part, obs_svar=1, n_nodes=2)
    fc_s1 = lyapunov_fc(A_dec, np.eye(4) * 1e-3, obs_svar=1, n_nodes=2)
    assert fc_s1.shape == (2, 2) and np.allclose(np.diag(fc_s1), 1.0)

    psd_scalar = analytical_psd(np.diag([-2.0, -1.5]), 1e-3 * np.eye(2), 10.0)
    assert psd_scalar.shape == (1, 2) and np.all(psd_scalar > 0.0)
    with pytest.raises(ValueError, match="Hurwitz"):
        analytical_psd(np.array([[0.2, 0.0], [0.0, -1.0]]), np.eye(2), [5.0])

    # 2. warmstart_fc CSR weights, param_dict/param_names, eager validation, non-false success
    rww = sim_models.ReducedWongWang(w=np.array([0.6]))
    rww.configure()
    w2 = np.array([[0.0, 0.25], [0.2, 0.0]], dtype=np.float64)
    w2_csr = sp.csr_matrix(w2)
    x0_rww = np.full((1, 2, 1), 0.1, dtype=np.float64)
    xs_rww, ok_rww = find_fixed_point(rww, x0_rww, weights=w2_csr, coupling_a=0.4)
    assert ok_rww
    A0_rww, Ac_rww = network_jacobian(rww, xs_rww, w2_csr, coupling_a=0.4)
    fc_rww = lyapunov_fc(A0_rww + Ac_rww, 1e-4 * np.eye(2), obs_svar=0, n_nodes=2)
    ws_csr = warmstart_fc(
        rww,
        fc_rww,
        w2_csr,
        x_guess=x0_rww,
        optimize_params=["w"],
        maxiter=40,
    )
    assert "param_names" in ws_csr and "param_dict" in ws_csr
    assert set(ws_csr["param_dict"].keys()) == set(ws_csr["param_names"])
    assert ws_csr["success"] is True

    with pytest.raises(ValueError, match="target_fc"):
        warmstart_fc(rww, np.ones((1, 1)), np.ones((1, 1)), x_guess=np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match="cvar_idx"):
        warmstart_fc(rww, fc_rww, w2_csr, x_guess=x0_rww, cvar_idx=3)
    with pytest.raises(ValueError, match="obs_svar"):
        warmstart_fc(rww, fc_rww, w2_csr, x_guess=x0_rww, obs_svar=2)
    with pytest.raises(ValueError, match="base_params"):
        warmstart_fc(rww, fc_rww, w2_csr, base_params=np.zeros((2, 3)), x_guess=x0_rww)
    with pytest.raises(ValueError, match="at least one parameter"):
        warmstart_fc(rww, fc_rww, w2_csr, x_guess=x0_rww, fit_coupling_a=False)

    sh_unst = sim_models.SupHopf(a=np.array([2.0]), omega=np.array([1.0]))
    sh_unst.configure()
    ws_fail = warmstart_fc(
        sh_unst,
        fc_rww,
        w2_csr,
        x_guess=np.zeros((2, 2, 1)),
        optimize_params=["a"],
        init_coupling_a=0.0,
        fit_coupling_a=False,
        maxiter=5,
    )
    assert ws_fail["success"] is False

    # 3. Multi-cvar (SupHopf, WilsonCowan, JansenRit) and 3D mode-coupled (ReducedSetFitzHughNagumo)
    sh = sim_models.SupHopf(a=np.array([-0.8]), omega=np.array([1.2]))
    sh.configure()
    xs_sh, ok_sh = find_fixed_point(sh, np.full((2, 2, 1), 0.3), weights=w2, coupling_a=0.5)
    assert ok_sh and np.allclose(xs_sh, 0.0, atol=1e-7)
    A0_sh, Ac_sh = network_jacobian(sh, xs_sh, w2_csr, coupling_a=0.5)
    assert Ac_sh[0, 1] != 0.0 and Ac_sh[2, 3] != 0.0
    # 2D params of shape (2, 2) on 2-node SupHopf (n_nodes == n_parm) must not be mistaken for weights
    with pytest.raises(ValueError, match="weights"):
        network_jacobian(sh, xs_sh, pack_model_params(sh, 2, dtype=np.float64))

    wc = sim_models.WilsonCowan()
    wc.configure()
    xs_wc, ok_wc = find_fixed_point(wc, np.full((2, 2, 1), 0.1), weights=w2, coupling_a=0.2)
    assert ok_wc
    A0_wc, Ac_wc = network_jacobian(wc, xs_wc, w2_csr, coupling_a=0.2)
    assert A0_wc.shape == (4, 4) and Ac_wc.shape == (4, 4)

    jr = sim_models.JansenRit()
    jr.configure()
    xs_jr, ok_jr = find_fixed_point(jr, np.zeros((6, 2, 1)), weights=w2, coupling_a=0.1)
    assert ok_jr
    A0_jr, Ac_jr = network_jacobian(jr, xs_jr, w2_csr, coupling_a=0.1)
    assert A0_jr.shape == (12, 12) and np.any(Ac_jr[:, 2:4] != 0.0)

    rs = sim_models.ReducedSetFitzHughNagumo()
    rs.configure()
    xs_rs, ok_rs = find_fixed_point(rs, np.full((4, 2, 1), 0.05), weights=w2, coupling_a=0.2)
    assert ok_rs
    A0_rs, Ac_rs = network_jacobian(rs, xs_rs, w2_csr, coupling_a=0.2)
    assert A0_rs.shape == (8, 8) and Ac_rs.shape == (8, 8)

    # Eigenvalue near +damping (A = [[+1e-6]]) must not make solve singular
    lin_d = sim_models.Linear(gamma=np.array([1e-6]))
    lin_d.configure()
    xs_lin, ok_lin = find_fixed_point(lin_d, np.array([[[0.5]]]), damping=1e-6)
    assert ok_lin and np.allclose(xs_lin, 0.0, atol=1e-8)

    # 4. float64 Model precision in model_jacobian & non-mutation of unconfigured Model
    rww_lo = sim_models.ReducedWongWang(I_o=np.array([0.3]))
    rww_lo.configure()
    rww_hi = sim_models.ReducedWongWang(I_o=np.array([0.3 + 1e-12]))
    rww_hi.configure()
    j_lo = model_jacobian(rww_lo, np.array([[[0.1]]]))
    j_hi = model_jacobian(rww_hi, np.array([[[0.1]]]))
    np.testing.assert_allclose(
        j_hi["dx"][0, 0, 0] - j_lo["dx"][0, 0, 0],
        j_lo["J_p"][0, 0, 0, 7] * 1e-12,
        rtol=1e-2,
        atol=1e-16,
    )
    j_ov = model_jacobian(rww_lo, x0_rww, param_overrides={"I_o": np.array([0.25, 0.35])})
    assert j_ov["dx"].shape == (1, 2, 1)
    with pytest.raises(ValueError, match="param_overrides"):
        model_jacobian(rww_lo, x0_rww, param_overrides={"I_o": np.array([0.1, 0.2, 0.3])})

    ec3_raw = sim_models.EpileptorCodim3()
    assert getattr(ec3_raw, "E0", None) is None
    p_ec3_64 = pack_model_params(ec3_raw, 2, dtype=np.float64)
    assert p_ec3_64.dtype == np.float64 and getattr(ec3_raw, "E0", None) is None
    j_ec3 = model_jacobian(ec3_raw, np.zeros((3, 2, 1)))
    assert "J_x" in j_ec3 and getattr(ec3_raw, "E0", None) is None

    # 5. z_from_params aliases & clamp_bounds, partial "cv", priors/freeze aliases, optimizers z0={}, simulate per_node & monitors=
    nets_pn = _build_rww_network(dt=0.5, n_nodes=2, I_o=0.30)
    x0_pn = np.full((1, 2, 1), 0.2, dtype=np.float32)
    y_pn = simulate(
        nets_pn,
        monitors=[monitors.Raw()],
        n_steps=6,
        initial_states=[x0_pn],
        params={"model.I_o": np.array([0.25, 0.45])},
        seeds=[3, 5],
    )[0][1]
    assert y_pn.shape == (6, 1, 2, 1)

    prob_pn = FitProblem(
        nets_pn,
        targets=[TrajectoryTarget(y_pn)],
        params=[FitParameter("ctx.I_o", per_node=True, bounds=(0.1, 0.6))],
        priors=[GaussianPrior("model.I_o", mean=0.3, std=0.2)],
        monitors=[monitors.Raw()],
        n_steps=6,
        initial_states=[x0_pn],
    )
    z_vec_al = prob_pn.z_from_params({"model.I_o": np.array([0.25, 0.45])})
    assert np.allclose(prob_pn.params_dict(z_vec_al)["ctx.I_o"], [0.25, 0.45], atol=1e-6)
    z_clamp = prob_pn.z_from_params({"model.I_o": np.array([-0.5, 2.0])}, clamp_bounds=True)
    th_clamp = prob_pn.params_dict(z_clamp)["ctx.I_o"]
    assert np.all((th_clamp > 0.1) & (th_clamp < 0.6))
    with pytest.raises(ValueError, match="Empty array"):
        prob_pn.z_from_params({"model.I_o": np.array([])})

    prob_pn.freeze(["model.I_o"])
    assert prob_pn.frozen_indices == [0, 1]
    prob_pn.unfreeze(["ctx.I_o[0]"])
    assert prob_pn.frozen_indices == [1]
    prob_pn.unfreeze()

    with pytest.raises(ValueError, match="not found"):
        FitProblem(
            nets_pn,
            targets=[TrajectoryTarget(y_pn)],
            params=[FitParameter("ctx.I_o")],
            priors=[GaussianPrior("nonexistent.param")],
            monitors=[monitors.Raw()],
            n_steps=6,
        )
    with pytest.raises(ValueError, match="laplacian shape"):
        FitProblem(
            nets_pn,
            targets=[TrajectoryTarget(y_pn)],
            params=[FitParameter("ctx.I_o", per_node=True)],
            priors=[GraphLaplacianPrior("ctx.I_o", laplacian=np.eye(5))],
            monitors=[monitors.Raw()],
            n_steps=6,
        )
    with pytest.raises(ValueError, match="K >= 2"):
        Simplex().inverse(np.array([1.0]))

    res_adam_dict = AdamWOptimizer(lr=0.05).run(prob_pn, z0={"model.I_o": np.array([0.22, 0.40])}, n_steps=2)
    res_lbfgs_dict = ScipyOptimizer("L-BFGS-B", maxiter=2).run(prob_pn, z0={"model.I_o": np.array([0.22, 0.40])})
    assert np.isfinite(res_adam_dict.loss) and np.isfinite(res_lbfgs_dict.loss)

    # Partial "cv" update preserves explicit "<proj>.cv" slot, and <proj>.cv honors fp.initial for cv_min
    a_net = Subnetwork(name="A", model=sim_models.Linear(gamma=np.array([-0.4])), scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    b_net = Subnetwork(name="B", model=sim_models.Linear(gamma=np.array([-0.5])), scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    c_net = Subnetwork(name="C", model=sim_models.Linear(gamma=np.array([-0.6])), scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    p_ab = InterProjection(source=a_net, target=b_net, weights=sp.csr_matrix([[0.0, 0.3], [0.2, 0.0]]), lengths=sp.csr_matrix([[0.0, 1.5], [1.5, 0.0]]), cv=1.5, dt=0.5, cfun=mosaic_coupling.Linear(a=np.array([0.4])), source_cvar=np.r_[0], target_cvar=np.r_[0])
    p_bc = InterProjection(source=b_net, target=c_net, weights=sp.csr_matrix([[0.0, 0.3], [0.2, 0.0]]), lengths=sp.csr_matrix([[0.0, 1.5], [1.5, 0.0]]), cv=2.0, dt=0.5, cfun=mosaic_coupling.Linear(a=np.array([0.6])), source_cvar=np.r_[0], target_cvar=np.r_[0])
    net_2i = NetworkSet(subnets=[a_net, b_net, c_net], projections=[p_ab, p_bc]).configure()
    with pytest.warns(UserWarning, match="precedence"):
        prob_cv = FitProblem(
            net_2i,
            targets=[TrajectoryTarget(np.zeros((4, 1, 2, 1)))],
            params=[
                FitParameter("cv", bounds=(0.5, 5.0)),
                FitParameter("A_to_B.cv", initial=0.04),
            ],
            subnet_monitors={"B": [monitors.Raw()]},
            n_steps=4,
        )
    assert prob_cv.net_spec.projections[0].cv_min == pytest.approx(0.01)
    z_cv_part = prob_cv.z_from_params({"cv": 3.0})
    p_cv_part = prob_cv.params_dict(z_cv_part)
    assert p_cv_part["cv"][0] == pytest.approx(3.0, abs=1e-6)
    assert p_cv_part["A_to_B.cv"][0] == pytest.approx(0.04, abs=1e-6)

    # simulate() on multi-subnet NetworkSet / MosaicSimulator with InterProjection (scalar + per-node dict params)
    out_2i = simulate(
        net_2i,
        subnet_monitors={"B": [monitors.Raw()]},
        n_steps=4,
        params={"A.gamma": np.array([-0.3, -0.5]), "A_to_B.cv": 1.2},
    )
    assert len(out_2i) == 1 and out_2i[0][1].shape == (4, 1, 2, 1)
    msim_2i = MosaicSimulator(
        nets=net_2i,
        monitors=[monitors.Raw()],
        simulation_length=2.0,
    ).configure()
    out_msim_2i = simulate(msim_2i, params={"B.gamma": -0.7, "A_to_B.scale": 0.5})
    assert len(out_msim_2i) == 1 and out_msim_2i[0][1].shape == (4, 1, 6, 1)

    # Classic Simulator monitors= override in simulate() & available_fit_params() without mutating sim.monitors
    conn_ov = connectivity.Connectivity(
        weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
        tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["a", "b"]),
        centres=np.eye(2),
        orientations=np.eye(2),
        cortical=np.ones(2, dtype=bool),
        speed=np.array([np.inf]),
    )
    conn_ov.configure()
    orig_mon = monitors.Raw()
    sim_ov = classic_sim.Simulator(
        model=sim_models.Generic2dOscillator(),
        connectivity=conn_ov,
        coupling=sim_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[orig_mon],
        simulation_length=4.0,
    ).configure()
    outs_ov = simulate(sim_ov, monitors=[monitors.Bold(period=10.0)], n_steps=20)
    assert len(outs_ov) == 1 and sim_ov.monitors == [orig_mon]
    cat_ov = available_fit_params(sim_ov, monitors=[monitors.Bold(period=10.0)])
    assert "mon.0.hrf" in cat_ov["monitor"] and sim_ov.monitors == [orig_mon]
    with pytest.raises(ValueError, match="subnet_monitors"):
        available_fit_params(sim_ov, subnet_monitors={"classic": [monitors.Raw()]})

    # Integer freq_mask on "psd" & weights != mse error
    sig = np.column_stack([np.sin(np.arange(32) * 0.4), np.cos(np.arange(32) * 0.4)])
    ft_fft_idx = FeatureTarget(
        "psd",
        np.ones((3, 2)),
        options={"dt": 1.0, "freq_mask": np.array([1, 2, 4])},
    )
    _, g_fft = ft_fft_idx.loss_and_cotangent(np.arange(32), sig, compute_grad=True)
    fd_fft = _fd_grad_array(
        lambda v: ft_fft_idx.loss_and_cotangent(np.arange(32), v, compute_grad=False)[0],
        sig,
        eps=1e-6,
    )
    np.testing.assert_allclose(g_fft, fd_fft, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="mse"):
        TrajectoryTarget(np.zeros((4, 1, 2, 1)), loss="l1", weights=np.ones((4, 1, 2, 1)))
    with pytest.raises(ValueError, match="mse"):
        FeatureTarget("mean", np.zeros(2), loss="l1", options={"weights": np.ones(2)})

    # 6. make_eeg_monitor on mosaic.Simulator (cpp) + validation
    gain_e = np.array([[0.8, -0.2], [0.1, 0.9]], dtype=np.float64)
    eeg_cpp = make_eeg_monitor(gain_e, period=1.0)
    assert eeg_cpp._gain_is_explicit is True and eeg_cpp._preserve_explicit_gain is True
    np.testing.assert_allclose(np.linalg.norm(eeg_cpp.sensors.locations, axis=1), 85.0)
    msim_cpp = MosaicSimulator(
        nets=nets_pn, monitors=[eeg_cpp], simulation_length=4.0, backend="cpp"
    ).configure()
    out_cpp = msim_cpp.run(initial_conditions=[x0_pn])
    assert len(out_cpp) == 1 and out_cpp[0][1].shape[2] == 2
    with pytest.raises(ValueError, match="gain"):
        make_eeg_monitor(np.ones(2))
    with pytest.raises(ValueError, match="locations"):
        make_eeg_monitor(gain_e, locations=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="labels"):
        make_eeg_monitor(gain_e, labels=["E1"])


def test_make_eeg_monitor_mosaic_python_and_subcortical_classic():
    """Verify make_eeg_monitor on mosaic.Simulator(backend='python') and subcortical classic Simulator."""
    from tvb.simulator import models as sim_models
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

    gain_e = np.array([[0.8, -0.2], [0.1, 0.9]], dtype=np.float64)
    nets_pn = _build_rww_network(dt=0.5, n_nodes=2, I_o=0.30)
    x0_pn = np.full((1, 2, 1), 0.2, dtype=np.float32)

    eeg_py = make_eeg_monitor(gain_e, period=1.0)
    msim_py = MosaicSimulator(
        nets=nets_pn, monitors=[eeg_py], simulation_length=4.0, backend="python"
    ).configure()
    out_py = msim_py.run(initial_conditions=[x0_pn])
    assert len(out_py) == 1 and out_py[0][1].shape[2] == 2

    conn_sub = connectivity.Connectivity(
        weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
        tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["a", "b"]),
        centres=np.array([[0.0, 0.0, 50.0], [10.0, 0.0, 10.0]]),
        orientations=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        cortical=np.array([True, False]),
        speed=np.array([np.inf]),
    )
    conn_sub.configure()
    eeg_sub = make_eeg_monitor(gain_e, period=1.0)
    sim_sub = classic_sim.Simulator(
        model=sim_models.Generic2dOscillator(),
        connectivity=conn_sub,
        coupling=sim_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[eeg_sub],
        simulation_length=4.0,
    ).configure()
    np.testing.assert_allclose(eeg_sub.gain, gain_e)
    out_sub = sim_sub.run()
    assert len(out_sub) == 1 and out_sub[0][1].shape[2] == 2


def test_fit_problem_mon_gain_parameter_init_and_grad():
    """FitParameter('mon.0.gain') initializes cleanly and matches finite-difference gradients."""
    from tvb.simulator import models as sim_models
    from tvb.simulator.fit import simulate

    rng = np.random.default_rng(0)
    n_nodes = 4
    w = rng.uniform(0.0, 0.2, size=(n_nodes, n_nodes))
    np.fill_diagonal(w, 0.0)
    conn = connectivity.Connectivity(
        weights=w,
        tract_lengths=np.zeros((n_nodes, n_nodes)),
        region_labels=np.array([f"r{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3)),
        cortical=np.ones(n_nodes, dtype=bool),
        orientations=np.ones((n_nodes, 3)),
        areas=np.ones(n_nodes),
    )
    conn.configure()
    gain = rng.standard_normal((3, n_nodes))
    eeg_mon = make_eeg_monitor(gain, period=1.0)
    sim = classic_sim.Simulator(
        model=sim_models.Generic2dOscillator(a=np.array([-1.5]), tau=np.array([2.0])),
        connectivity=conn,
        coupling=sim_coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(eeg_mon,),
        simulation_length=10.0,
        initial_conditions=rng.uniform(-0.5, 0.5, size=(1, 2, n_nodes, 1)),
    ).configure()
    ref = simulate(sim)[0][1] * 0.9 + 0.05

    prob = FitProblem(
        sim,
        targets=[TrajectoryTarget(ref)],
        params=[FitParameter("mon.0.gain")],
    )
    z0 = prob.initial_z()
    assert z0.shape == (gain.size,)
    ev = prob.evaluate(z0, compute_grad=True)
    assert np.isfinite(ev.loss)
    fd = _fd_grad_array(lambda zv: prob.evaluate(zv, compute_grad=False).loss, z0, eps=1e-4)
    np.testing.assert_allclose(ev.grad_z, fd, rtol=1e-3, atol=1e-4)


def test_fit_linearized_local_coupling_sources_match_model_dfun():
    """network_jacobian and find_fixed_point must use each model's true local-coupling source channels."""
    from scipy import sparse
    from tvb.simulator import models as sim_models
    from tvb.simulator.fit import find_fixed_point, network_jacobian

    n_nodes = 3
    w = np.array([[0.0, 0.2, 0.1], [0.3, 0.0, 0.2], [0.1, 0.4, 0.0]])
    lc = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.3], [0.2, 0.3, 0.0]])
    lc_sp = sparse.csc_matrix(lc)
    eps = 1e-6

    def _fd_jac(model, x):
        cvar = [int(i) for i in np.atleast_1d(model.cvar).ravel()]

        def f(xa):
            c = np.zeros((len(cvar), n_nodes, 1))
            for q, sv in enumerate(cvar):
                c[q, :, 0] = w @ xa[sv, :, 0]
            return model.dfun(xa, c, local_coupling=lc_sp)

        dim = x.shape[0] * n_nodes
        jac = np.zeros((dim, dim))
        for k in range(dim):
            sv, j = divmod(k, n_nodes)
            xp, xm = x.copy(), x.copy()
            xp[sv, j, 0] += eps
            xm[sv, j, 0] -= eps
            jac[:, k] = (f(xp)[:, :, 0].ravel() - f(xm)[:, :, 0].ravel()) / (2.0 * eps)
        return f, jac

    # 1. JansenRit: local coupling is LC @ (y1 - y2)
    m_jr = sim_models.JansenRit()
    x_jr = np.array(
        [
            [0.1, 0.2, 0.15],
            [10.0, 12.0, 11.0],
            [5.0, 6.0, 4.0],
            [0.01, -0.02, 0.03],
            [0.1, 0.05, -0.1],
            [-0.05, 0.02, 0.01],
        ]
    )[:, :, None]
    f_jr, j_jr_fd = _fd_jac(m_jr, x_jr)
    a0_jr, ac_jr = network_jacobian(m_jr, x_jr, weights=w, local_coupling=lc)
    np.testing.assert_allclose(a0_jr + ac_jr, j_jr_fd, rtol=1e-5, atol=1e-5)

    xs_jr, ok_jr = find_fixed_point(m_jr, x_jr, weights=w, local_coupling=lc)
    assert ok_jr
    assert np.linalg.norm(f_jr(xs_jr)) < 1e-6

    # 2. EpileptorRestingState: lc channels are x[0] and x[6], not cvar[1]=x[3]
    m_ers = sim_models.EpileptorRestingState()
    x_ers = np.array(
        [
            [-1.5, -1.4, -1.6],
            [-5.0, -4.8, -5.2],
            [3.0, 3.1, 2.9],
            [-0.1, 0.05, -0.05],
            [0.2, 0.1, 0.15],
            [0.0, 0.0, 0.0],
            [0.3, 0.5, 0.2],
            [-0.2, 0.1, 0.05],
        ]
    )[:, :, None]
    _, j_ers_fd = _fd_jac(m_ers, x_ers)
    a0_ers, ac_ers = network_jacobian(m_ers, x_ers, weights=w, local_coupling=lc)
    np.testing.assert_allclose(a0_ers + ac_ers, j_ers_fd, rtol=1e-5, atol=1e-5)

    # 3. LarterBreakspear: nonlinear local coupling LC @ QV(V)
    m_lb = sim_models.LarterBreakspear()
    x_lb = np.array([[0.05, -0.1, 0.12], [0.1, 0.2, 0.15], [0.02, -0.05, 0.08]])[:, :, None]
    _, j_lb_fd = _fd_jac(m_lb, x_lb)
    a0_lb, ac_lb = network_jacobian(m_lb, x_lb, weights=w, local_coupling=lc)
    np.testing.assert_allclose(a0_lb + ac_lb, j_lb_fd, rtol=1e-5, atol=1e-5)

    # 4. ZerlautAdaptationFirstOrder: lc channels are E (x[0]) and I (x[1])
    m_z = sim_models.ZerlautAdaptationFirstOrder(
        K_ext_i=np.array([100]), external_input_ex_ex=np.array([0.005])
    )
    x_z = np.array(
        [
            [0.01, 0.012, 0.009],
            [0.02, 0.025, 0.018],
            [0.01, 0.02, 0.015],
            [0.01, 0.01, 0.01],
            [0.0, 0.0, 0.0],
        ]
    )[:, :, None]
    _, j_z_fd = _fd_jac(m_z, x_z)
    a0_z, ac_z = network_jacobian(m_z, x_z, weights=w, local_coupling=lc)
    np.testing.assert_allclose(a0_z + ac_z, j_z_fd, rtol=1e-4, atol=1e-5)


def test_fit_scipy_least_squares_voi_mode_broadcast_4d_weights():
    from tvb.simulator import models as sim_models

    m = sim_models.Generic2dOscillator(variables_of_interest=["V", "W"])
    m.configure()
    sn = Subnetwork(
        name="pop",
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=3,
    ).configure()
    ns = NetworkSet(subnets=[sn]).configure()
    mon = monitors.Raw(variables_of_interest=np.array([0, 1]))
    tgt = TrajectoryTarget(
        np.zeros((6, 3, 1)),
        voi=0,
        loss="mse",
        weights=np.array([1.0, 2.0, 3.0]).reshape(1, 1, 3, 1),
    )
    prob = FitProblem(
        ns,
        targets=[tgt],
        params=[FitParameter("pop.a", bounds=(-2.0, 2.0))],
        monitors=[mon],
        n_steps=6,
    )
    ev0 = prob.evaluate(prob.initial_z(), compute_grad=False)
    res = ScipyOptimizer("least_squares", maxiter=4).run(prob)
    assert np.isfinite(res.loss)
    assert np.isclose(res.history_loss[0], ev0.loss, rtol=1e-6, atol=1e-12)

    m2 = sim_models.ReducedSetFitzHughNagumo()
    m2.configure()
    assert m2.number_of_modes == 3
    sn2 = Subnetwork(
        name="rs",
        model=m2,
        scheme=integrators.HeunDeterministic(dt=0.2),
        nnodes=2,
    ).configure()
    ns2 = NetworkSet(subnets=[sn2]).configure()
    mon2 = monitors.Raw(variables_of_interest=np.array([0, 1]))
    tgt2 = TrajectoryTarget(
        np.zeros((4, 2)),
        voi=1,
        mode=0,
        loss="mse",
        weights=np.array([[[[1.0]], [[2.0]]], [[[3.0]], [[4.0]]]]).transpose(0, 2, 1, 3).reshape(1, 2, 2, 1),
    )
    prob2 = FitProblem(
        ns2,
        targets=[tgt2],
        params=[FitParameter("rs.a", bounds=(-2.0, 2.0))],
        monitors=[mon2],
        n_steps=4,
    )
    ev2_0 = prob2.evaluate(prob2.initial_z(), compute_grad=False)
    res2 = ScipyOptimizer("least_squares", maxiter=3).run(prob2)
    assert np.isfinite(res2.loss)
    assert np.isclose(res2.history_loss[0], ev2_0.loss, rtol=1e-6, atol=1e-12)


def test_fit_linearized_larter_breakspear_1d_params_with_local_coupling():
    """network_jacobian and find_fixed_point must accept 1D uniform params for LarterBreakspear with local_coupling."""
    from tvb.simulator import models as sim_models
    from tvb.simulator.backend.cpp.ir_adapters import pack_model_params
    from tvb.simulator.fit import find_fixed_point, network_jacobian

    m_lb = sim_models.LarterBreakspear()
    p2d = pack_model_params(m_lb, 3, dtype=np.float64)
    p1d = p2d[0].copy()
    x = np.array([[0.05, -0.1, 0.12], [0.1, 0.2, 0.15], [0.02, -0.05, 0.08]], dtype=np.float64)[:, :, None]
    w = np.array([[0.0, 0.2, 0.1], [0.3, 0.0, 0.2], [0.1, 0.4, 0.0]], dtype=np.float64)
    lc = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.3], [0.2, 0.3, 0.0]], dtype=np.float64)

    a0_2d, ac_2d = network_jacobian("LarterBreakspear", x, p2d, w, local_coupling=lc)
    a0_1d, ac_1d = network_jacobian("LarterBreakspear", x, p1d, w, local_coupling=lc)
    np.testing.assert_allclose(a0_1d, a0_2d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ac_1d, ac_2d, rtol=1e-12, atol=1e-12)

    xs_2d, ok_2d = find_fixed_point("LarterBreakspear", x, p2d, weights=w, local_coupling=lc)
    xs_1d, ok_1d = find_fixed_point("LarterBreakspear", x, p1d, weights=w, local_coupling=lc)
    assert ok_1d == ok_2d
    np.testing.assert_allclose(xs_1d, xs_2d, rtol=1e-12, atol=1e-12)


def test_fit_param_layout_accepts_array_initial_cv():
    """FitParameter array-valued initial (e.g. Connectivity.speed) must match scalar initial for cv."""
    pytest.importorskip("tvb_data")
    from tvb.simulator import coupling, integrators, models as sim_models, monitors, simulator
    from tvb.simulator.backend.cpp.ir_adapters import lower_classic_simulator
    from tvb.simulator.fit.params import FitParameter, ParamLayout
    from tvb.datatypes.connectivity import Connectivity

    sim = simulator.Simulator(
        model=sim_models.Generic2dOscillator(),
        connectivity=Connectivity.from_file(),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.Raw(),),
        simulation_length=10.0,
    ).configure()
    net_spec_probe, _, _ = lower_classic_simulator(sim)
    proj_name = net_spec_probe.projections[0].name

    for path in ("cv", f"{proj_name}.cv"):
        ns_s, ms_s, _ = lower_classic_simulator(sim)
        ns_a, ms_a, _ = lower_classic_simulator(sim)
        lay_scalar = ParamLayout(
            ns_s,
            ms_s,
            [FitParameter(path, initial=float(sim.connectivity.speed[0]), positive=True)],
        )
        lay_array = ParamLayout(
            ns_a,
            ms_a,
            [FitParameter(path, initial=sim.connectivity.speed.copy(), positive=True)],
        )
        assert np.isclose(
            float(lay_array.net_spec.projections[0].cv_min),
            float(lay_scalar.net_spec.projections[0].cv_min),
        )
        np.testing.assert_allclose(lay_array.initial_z(), lay_scalar.initial_z())
        np.testing.assert_allclose(
            lay_array.unpack(lay_array.initial_z())["theta"],
            lay_scalar.unpack(lay_scalar.initial_z())["theta"],
        )


def test_py_layout_posterior_bridge_frozen_custom_slot_no_log_jac_and_scaled_fd():
    """Verify frozen custom scalar slots preserve theta0, include_bijector_log_jac=False, and large-|u| FD."""
    from types import SimpleNamespace
    from tvb.simulator.fit import Bijector
    from tvb.simulator.fit.samplers import (
        _PyLayoutPosteriorBridge,
        _fd_log_abs_jac_grad_1d,
        _fd_logdet_jac_grad_2d,
    )

    class Custom1DBij(Bijector):
        # f(z) = 0.25 * z + 1e-4 * z^3 -> J = 0.25 + 3e-4 * z^2 (nonzero derivative even at huge |z|? Wait:
        # at z = 1e10, f(z) ~ 1e26, log|J| = log(0.25 + 3e-4 * z^2), d/dz log|J| = 6e-4 * z / (0.25 + 3e-4 * z^2) ~ 2/z)
        def forward_and_jac(self, z):
            z_arr = np.asarray(z, dtype=np.float64)
            th = 0.25 * z_arr + 1e-4 * (z_arr ** 3)
            jac = 0.25 + 3e-4 * (z_arr ** 2)
            return th, jac

        def inverse(self, theta):
            th_arr = np.asarray(theta, dtype=np.float64)
            return 4.0 * th_arr

    class Custom2DBij(Bijector):
        # Diagonal-plus-skew 2D bijector with log-polynomial scale
        def forward_and_jac(self, z):
            z0, z1 = float(z[0]), float(z[1])
            s0 = 1.0 + 1e-18 * (z0 ** 2)
            s1 = 1.0 + 1e-18 * (z1 ** 2)
            th = np.array([z0 + 1e-18 / 3.0 * (z0 ** 3), z1 + 1e-18 / 3.0 * (z1 ** 3)], dtype=np.float64)
            jac = np.array([[s0, 0.0], [0.0, s1]], dtype=np.float64)
            return th, jac

        def inverse(self, theta):
            return np.asarray(theta, dtype=np.float64)

    # 1. Scaled FD at large |u| (1e10 where unscaled eps_fd=1e-6 underflows IEEE-754 float64 ULP)
    u_big = np.array([1e10, 1e10], dtype=np.float64)
    g1 = _fd_log_abs_jac_grad_1d(Custom1DBij(), u_big, [0, 1])
    assert g1 is not None
    expected_g1 = 6e-4 * u_big / (0.25 + 3e-4 * (u_big ** 2))
    np.testing.assert_allclose(g1, expected_g1, rtol=1e-4, atol=1e-16)

    g2 = _fd_logdet_jac_grad_2d(Custom2DBij(), u_big, [0, 1])
    assert g2 is not None
    expected_g2 = (2e-18 * u_big) / (1.0 + 1e-18 * (u_big ** 2))
    np.testing.assert_allclose(g2, expected_g2, rtol=1e-4, atol=1e-16)

    # 2. Frozen custom scalar slot preserves theta0 & include_bijector_log_jac=False skips lj/grad_lj_u
    class _MockSlot:
        def __init__(self, path, z_start, z_stop, bij):
            self.spec = SimpleNamespace(path=path)
            self.kind = "subnet_param"
            self.bijector = bij
            self.z_start = z_start
            self.z_stop = z_stop
            self.shape = (z_stop - z_start,)

    class _MockLayout:
        dim = 2
        slots = [_MockSlot("ctx.w", 0, 2, Custom1DBij())]

        def unpack(self, z):
            # Intentionally return a distinct frozen value at index 0 to detect overwrite bugs
            z_arr = np.asarray(z, dtype=np.float64)
            return {"theta": np.array([42.0, float(Custom1DBij().forward_and_jac(z_arr)[0][1])], dtype=np.float64)}

        def pullback_theta_grad(self, g_th, unpacked):
            return np.asarray(g_th, dtype=np.float64)

    class _MockProblem:
        dim = 2
        layout = _MockLayout()
        _frozen_indices = {0}

        def evaluate(self, z, compute_grad=False):
            z_arr = np.asarray(z, dtype=np.float64)
            # data_loss = 0.5 * z[1]^2, prior_loss = 0.0
            return SimpleNamespace(
                data_loss=0.5 * float(z_arr[1] ** 2),
                prior_loss=0.0,
                grad_z=np.array([0.0, float(z_arr[1])], dtype=np.float64) if compute_grad else None,
            )

    prob = _MockProblem()
    z0 = np.array([0.5, 1.0], dtype=np.float64)
    br_jac = _PyLayoutPosteriorBridge(prob, z0, loss_scale=1.0, include_bijector_log_jac=True)
    br_nojac = _PyLayoutPosteriorBridge(prob, z0, loss_scale=1.0, include_bijector_log_jac=False)

    u_probe = np.array([1.25], dtype=np.float64)
    th_out = br_jac.u_to_theta(u_probe)
    assert th_out[0] == pytest.approx(42.0, abs=0.0)
    assert th_out[1] == pytest.approx(float(Custom1DBij().forward_and_jac([0.5, 1.25])[0][1]), rel=1e-12)

    lp_j, g_j = br_jac.log_prob_and_grad(u_probe)
    lp_nj, g_nj = br_nojac.log_prob_and_grad(u_probe)
    expected_nojac_lp = -0.5 * (1.25 ** 2)
    expected_lj = float(np.log(0.25 + 3e-4 * (1.25 ** 2)))
    expected_glj = float((6e-4 * 1.25) / (0.25 + 3e-4 * (1.25 ** 2)))
    assert br_nojac.log_prob(u_probe) == pytest.approx(expected_nojac_lp, rel=1e-12)
    assert lp_nj == pytest.approx(expected_nojac_lp, rel=1e-12)
    assert lp_j == pytest.approx(expected_nojac_lp + expected_lj, rel=1e-12)
    np.testing.assert_allclose(g_nj, np.array([-1.25]), rtol=1e-12)
    np.testing.assert_allclose(g_j, np.array([-1.25 + expected_glj]), rtol=1e-6)


def test_linearized_larter_breakspear_qv_saturation_and_model_info_cvar():
    """Verify _larter_breakspear_qv_and_deriv sech2==0/d_V==0 guards and ModelInfo cvar/lc resolution."""
    import warnings
    from types import SimpleNamespace
    from tvb.simulator.fit.linearized import (
        _build_c_lc_arrays,
        _larter_breakspear_qv_and_deriv,
        _resolve_cvar_indices,
        _resolve_local_coupling_sources,
    )

    info_lb = _cpp.ir.find_model_by_name("LarterBreakspear")
    pnames = list(info_lb.parm_names)
    p_base = np.asarray(info_lb.default_params, dtype=np.float64).copy()
    p_base[pnames.index("VT")] = 0.0
    p_base[pnames.index("QV_max")] = 1.0

    # Extreme saturation (sech2 == 0) + tiny d_V overflow + d_V == 0 must yield finite 0.0 derivative
    v_sat = np.array([100.0, -100.0, 0.0], dtype=np.float64)
    p_zero_dv = np.broadcast_to(p_base[None, :], (3, p_base.size)).copy()
    p_zero_dv[0, pnames.index("d_V")] = 1e-320
    p_zero_dv[1, pnames.index("d_V")] = 0.1
    p_zero_dv[2, pnames.index("d_V")] = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        qv, dqv = _larter_breakspear_qv_and_deriv(v_sat, info_lb, p_zero_dv)
    assert np.all(np.isfinite(qv))
    assert np.all(np.isfinite(dqv))
    np.testing.assert_allclose(dqv, np.zeros(3, dtype=np.float64), atol=0.0)
    assert qv[0] == pytest.approx(1.0)
    assert qv[1] == pytest.approx(0.0)
    assert qv[2] == pytest.approx(0.5)

    # _resolve_cvar_indices prefers ModelInfo.cvar_indices for string model names (e.g. JansenRit [1,2], ZetterbergJansen [10])
    assert _resolve_cvar_indices(None, "JansenRit", 6, 2) == [1, 2]
    assert _resolve_cvar_indices(None, "ZetterbergJansen", 12, 1) == [10]
    assert _resolve_cvar_indices(None, "Epileptor", 6, 2) == [0, 3]

    # Mock ModelInfo is honored over static model_name chain
    mock_info = SimpleNamespace(
        name="CustomModel",
        cvar_indices=[2, 4],
        local_coupling_sources=[
            SimpleNamespace(kind=_cpp.ir.LocalSourceKind.StateDiff, svar_a=2, svar_b=4),
        ],
    )
    assert _resolve_cvar_indices(None, "CustomModel", 6, 2, info=mock_info) == [2, 4]
    assert _resolve_local_coupling_sources("CustomModel", 1, [0], 6, info=mock_info) == [
        ("diff", 2, 4)
    ]

    # _build_c_lc_arrays raises ValueError when LarterBreakspear local coupling lacks p_arr
    x_lb = np.zeros((int(info_lb.n_svar), 2, 1), dtype=np.float64)
    w_lb = np.zeros((2, 2), dtype=np.float64)
    lc_lb = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="LarterBreakspear local coupling requires parameter array p_arr"):
        _build_c_lc_arrays(x_lb, info_lb, w_lb, lc_lb, [0], 1.0, 1.0, 0.0, p_arr=None)


