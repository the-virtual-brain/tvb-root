# -*- coding: utf-8 -*-
"""Verification of Stan-derived Pathfinder, Adaptive Multinomial NUTS,
stick-breaking Simplex lowering, CppFitPosterior vs Python fallback parity,
and high-dimensional curved banana FitProblem benchmarks.
"""

from __future__ import annotations

import typing

import numpy as np
import pytest
import scipy.sparse as sp

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")

from tvb.inference.priors import Gamma
from tvb.simulator import integrators, monitors
from tvb.simulator.fit import (
    CustomTarget,
    FitParameter,
    FitProblem,
    GaussianPrior,
    InferencePrior,
    LaplaceResult,
    Log,
    NutsResult,
    StanLaplaceSampler,
    StanNutsSampler,
    PathfinderResult,
    StanPathfinderSampler,
    ShootingProblem,
    SigmoidBox,
    Simplex,
    Softplus,
    TrajectoryTarget,
    simulate,
)
from tvb.simulator.fit.samplers import _PosteriorHandle, _PyLayoutPosteriorBridge
from tvb.simulator.models import ModelsEnum
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
    coupling as mosaic_coupling,
)


def _central_fd_grad(fn, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    g = np.zeros_like(x, dtype=np.float64)
    xf = x.ravel()
    gf = g.ravel()
    for i in range(xf.size):
        xp = xf.copy()
        xm = xf.copy()
        xp[i] += eps
        xm[i] -= eps
        gf[i] = (float(fn(xp.reshape(x.shape))) - float(fn(xm.reshape(x.shape)))) / (2.0 * eps)
    return g


def _build_rww_network(
    *,
    dt: float = 0.5,
    n_nodes: int = 4,
    weights: np.ndarray | None = None,
    coupling_a: float = 0.35,
    I_o: float = 0.33,
    cv: float = 2.0,
):
    m = ModelsEnum("ReducedWongWang").get_class()()
    m.I_o = np.array([float(I_o)])
    m.configure()
    if weights is None:
        rng = np.random.default_rng(7)
        w = rng.uniform(0.05, 0.35, size=(n_nodes, n_nodes))
        np.fill_diagonal(w, 0.0)
        weights = 0.5 * (w + w.T)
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


def _build_mpr_network(
    *,
    dt: float = 0.05,
    n_nodes: int = 10,
    weights: np.ndarray | None = None,
    coupling_a: float = 0.4,
    eta: float | np.ndarray = -3.0,
):
    m = ModelsEnum("MontbrioPazoRoxin").get_class()()
    m.eta = np.asarray(eta, dtype=np.float64).ravel()
    m.tau = np.array([1.0])
    m.Delta = np.array([1.0])
    m.J = np.array([15.0])
    m.configure()
    if weights is None:
        w = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for i in range(n_nodes):
            w[i, (i + 1) % n_nodes] = 0.25
            w[(i + 1) % n_nodes, i] = 0.25
        weights = w
    lengths = np.where(weights > 0.0, 1.0, 0.0)
    w_csr = sp.csr_matrix(weights)
    l_csr = sp.csr_matrix(
        (lengths[w_csr.nonzero()], w_csr.indices, w_csr.indptr), shape=w_csr.shape
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=20.0,
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([float(coupling_a)])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[1],
    )
    sn = Subnetwork(
        name="mpr",
        model=m,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=n_nodes,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


def _build_linear_identity_network(n_nodes: int = 10, dt: float = 0.5):
    m = ModelsEnum("Linear").get_class()()
    m.gamma = np.array([-0.1])
    m.configure()
    w_csr = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    l_csr = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=1.0,
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([0.0])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="lin",
        model=m,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=n_nodes,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


# ---------------------------------------------------------------------------
# 1. Gradient, Stick-Breaking Simplex, and C++ vs Python Fallback Parity
# ---------------------------------------------------------------------------


def test_cpp_posterior_gradient_and_simplex_stick_breaking_parity():
    nets_true = _build_rww_network(dt=0.5, n_nodes=5, coupling_a=0.45)
    sim_true = MosaicSimulator(
        nets=nets_true, monitors=[monitors.Raw()], simulation_length=6.0
    ).configure()
    (_, obs), = simulate(sim_true)

    nets_fit = _build_rww_network(dt=0.5, n_nodes=5, coupling_a=0.25)
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=6.0
    ).configure()

    gamma_prior = Gamma(shape=2.0, rate=0.5, names=["ctx_intra.cv"])

    prob = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(obs, monitor_idx=0, loss="mse", weight=50.0)],
        params=[
            FitParameter(
                "ctx.I_o",
                per_node=True,
                initial=np.array([0.35, 0.25, 0.15, 0.15, 0.10]),
                bijector=Simplex(),
            ),
            FitParameter(
                "ctx_intra.a",
                bijector=SigmoidBox(0.05, 1.5),
                initial=0.28,
            ),
            FitParameter("ctx_intra.cv", bijector=Log(), initial=2.2),
            FitParameter("ctx.J_N", bijector=Softplus(lo=0.05), initial=0.26),
        ],
        priors=[
            GaussianPrior("ctx_intra.a", mean=0.4, std=0.5),
            GaussianPrior("ctx.I_o", mean=0.2, std=0.3),
            InferencePrior("ctx_intra.cv", gamma_prior),
        ],
    )

    h_cpp = _PosteriorHandle(prob, None, loss_scale=2.5)
    assert h_cpp.cpp_posterior is not None
    # K=5 simplex -> 4 active coords, plus 3 scalars = 7 active dims vs 8 theta dims.
    assert h_cpp.theta_dim == 8
    assert h_cpp.active_dim == 7

    py_bridge = _PyLayoutPosteriorBridge(prob, prob.initial_z(), loss_scale=2.5)
    assert py_bridge.active_dim == 7

    u_test = np.array([0.35, -0.4, 0.2, -0.15, -0.3, 0.5, -0.6], dtype=np.float64)
    th_cpp = h_cpp.cpp_posterior.u_to_theta(u_test)
    th_py = py_bridge.u_to_theta(u_test)
    np.testing.assert_allclose(th_cpp, th_py, rtol=1e-12, atol=1e-12)
    assert np.all(th_cpp[:5] > 0.0)
    assert np.sum(th_cpp[:5]) == pytest.approx(1.0, abs=1e-12)

    ok_lp, lp_cpp = h_cpp.cpp_posterior.eval_log_prob(u_test)
    ok_lpg, lp_cpp_g, g_cpp = h_cpp.cpp_posterior.eval_log_prob_and_grad(u_test)
    assert ok_lp
    assert ok_lpg
    assert lp_cpp == pytest.approx(lp_cpp_g, abs=1e-12)

    lp_py, g_py = py_bridge.log_prob_and_grad(u_test)
    assert lp_cpp == pytest.approx(lp_py, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(g_cpp, g_py, rtol=1e-7, atol=1e-7)

    # Central finite difference verification including log|det J| and stick-breaking.
    def _lp_fd(u_v):
        ok_i, lp_i = h_cpp.cpp_posterior.eval_log_prob(u_v)
        assert ok_i
        return lp_i

    g_fd = _central_fd_grad(_lp_fd, u_test, eps=1e-5)
    np.testing.assert_allclose(g_cpp, g_fd, rtol=1e-4, atol=2e-4)

    # Freeze checks: scalar freeze decreases active_dim by 1; partial simplex freeze raises.
    prob.freeze(["ctx_intra.cv"])
    h_frz = _PosteriorHandle(prob, None, loss_scale=1.0)
    assert h_frz.cpp_posterior is not None
    assert h_frz.active_dim == 6
    u_frz = np.zeros(6, dtype=np.float64)
    th_frz = h_frz.cpp_posterior.u_to_theta(u_frz)
    assert th_frz[6] == pytest.approx(2.2, rel=1e-12)

    prob.unfreeze()
    prob._frozen_indices.add(1)  # Partially freeze index inside Simplex.
    with pytest.raises(ValueError, match="partially frozen"):
        _PosteriorHandle(prob, None, loss_scale=1.0)


# ---------------------------------------------------------------------------
# 2. Stick-Breaking Simplex Posterior Recovery
# ---------------------------------------------------------------------------


def test_fit_simplex_stick_breaking_bayesian_recovery():
    nets_fit = _build_rww_network(dt=0.5, n_nodes=4, coupling_a=0.3)
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()
    w_true = np.array([0.48, 0.27, 0.15, 0.10], dtype=np.float64)

    prob = FitProblem(
        sim_fit,
        targets=[
            TrajectoryTarget(np.zeros((6, 1, 4, 1), dtype=np.float64), monitor_idx=0, loss="mse", weight=0.5)
        ],
        params=[
            FitParameter(
                "ctx.I_o",
                per_node=True,
                initial=np.array([0.25, 0.25, 0.25, 0.25]),
                bijector=Simplex(),
            ),
        ],
        priors=[GaussianPrior("ctx.I_o", mean=w_true, std=0.06)],
    )

    pf = StanPathfinderSampler(
        num_paths=4, num_draws=400, num_psis_draws=400, seed=11
    ).sample(prob)
    assert pf.extra["backend"] == "cpp"
    assert pf.u.shape[1] == 3
    assert pf.theta.shape[1] == 4
    np.testing.assert_allclose(np.sum(pf.theta, axis=1), 1.0, atol=1e-12)

    nuts = StanNutsSampler(
        num_chains=4,
        num_warmup=350,
        num_samples=350,
        metric="dense",
        init="pathfinder",
        seed=12,
    ).sample(prob, pathfinder_result=pf)

    assert nuts.extra["backend"] == "cpp"
    assert nuts.u.shape == (4, 350, 3)
    assert nuts.theta.shape == (4, 350, 4)
    assert np.all(nuts.theta > 0.0)
    np.testing.assert_allclose(np.sum(nuts.theta, axis=-1), 1.0, atol=1e-12)
    assert int(np.sum(nuts.n_divergent)) == 0
    assert float(np.max(nuts.rhat)) < 1.05
    assert float(np.min(nuts.ebfmi)) > 0.3

    w_hat = nuts.params["ctx.I_o"]
    np.testing.assert_allclose(w_hat, w_true, atol=0.06)


# ---------------------------------------------------------------------------
# 3. High-Dim Curved Banana FitProblem #1: 10D TVB Montbrio Network Ridge
# ---------------------------------------------------------------------------


def test_fit_high_dim_tvb_network_banana_ridge():
    # 10D posterior over (ctx_intra.a, mpr.eta[0..8]) in a coupled MontbrioPazoRoxin
    # network where downstream firing rate & voltage depend nonlinearly on coupling
    # strength and regional excitability along a curved ridge (pure C++ fast path).
    n_nodes = 9
    eta_true = np.linspace(-3.2, -2.4, n_nodes)
    a_true = 0.55

    nets_true = _build_mpr_network(
        dt=0.05, n_nodes=n_nodes, coupling_a=a_true, eta=eta_true
    )
    sim_true = MosaicSimulator(
        nets=nets_true, monitors=[monitors.Raw()], simulation_length=1.0
    ).configure()
    (_, obs_true), = simulate(sim_true)

    nets_fit = _build_mpr_network(
        dt=0.05, n_nodes=n_nodes, coupling_a=0.2, eta=-4.0
    )
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=1.0
    ).configure()

    prob = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(obs_true, monitor_idx=0, loss="mse", weight=80.0)],
        params=[
            FitParameter("mpr_intra.a", bijector=SigmoidBox(0.05, 1.5), initial=0.25),
            FitParameter("mpr.eta", per_node=True, initial=np.full(n_nodes, -3.5)),
        ],
        priors=[
            GaussianPrior("mpr_intra.a", mean=0.5, std=0.6),
            GaussianPrior("mpr.eta", mean=-2.8, std=1.5),
        ],
    )
    assert prob.dim == 10

    pf = StanPathfinderSampler(
        num_paths=4, num_draws=400, num_psis_draws=400, seed=101
    ).sample(prob)
    assert pf.extra["backend"] == "cpp"
    assert pf.num_paths_succeeded >= 1
    assert np.isfinite(pf.elbo)
    assert pf.u.shape == (400, 10)

    nuts = StanNutsSampler(
        num_chains=4,
        num_warmup=400,
        num_samples=400,
        metric="dense",
        adapt_delta=0.85,
        init="pathfinder",
        seed=102,
    ).sample(prob, pathfinder_result=pf)

    summary = nuts.summary()
    assert nuts.extra["backend"] == "cpp"
    assert nuts.u.shape == (4, 400, 10)
    assert summary["total_divergent"] == 0
    assert summary["max_rhat"] < 1.05
    assert summary["min_ess_bulk"] > 80.0
    assert summary["min_ebfmi"] > 0.3

    ev_init = prob.evaluate(prob.initial_z(), compute_grad=False)
    ev_hat = prob.evaluate(nuts.z.reshape(-1, 10).mean(axis=0), compute_grad=False)
    assert ev_hat.data_loss < 0.1 * ev_init.data_loss
    assert ev_hat.data_loss / 80.0 < 0.005

    flat_lp = nuts.log_prob.reshape(-1)
    best_idx = int(np.argmax(flat_lp))
    ev_best = prob.evaluate(nuts.z.reshape(-1, 10)[best_idx], compute_grad=False)
    assert ev_best.data_loss < 0.25 * ev_init.data_loss
    assert ev_best.data_loss / 80.0 < 0.01


# ---------------------------------------------------------------------------
# 4. High-Dim Curved Banana FitProblem #2: 10D Exact Twisted Haario Banana
# ---------------------------------------------------------------------------


def test_fit_10d_analytical_banana_fit_problem():
    # 10-node Linear simulator starting at x0 (fitted in 10D unconstrained space),
    # observed via a CustomTarget forming 5 independent shifted anisotropic 2D banana pairs:
    #   z_0k = (u_{2k} - mu_x)/sx ~ N(0, 1),
    #   z_1k = (u_{2k+1} - mu_y)/sy | z_0k ~ N(b * (z_0k^2 - 1), sig_y^2)
    # Exact analytical moments:
    #   E[u_{2k}] = mu_x, Var(u_{2k}) = sx^2 = 2.25
    #   E[u_{2k+1}] = mu_y, Var(u_{2k+1}) = (2 * b^2 + sig_y^2) * sy^2 = 0.0134
    n_nodes = 10
    mu_vec = np.array([2.5, -1.5] * (n_nodes // 2), dtype=np.float64)
    scales = np.array([1.5, 0.2] * (n_nodes // 2), dtype=np.float64)
    sig_y = 0.3
    b_curve = 0.35

    nets = _build_linear_identity_network(n_nodes=n_nodes, dt=0.5)
    sim = MosaicSimulator(
        nets=nets, monitors=[monitors.Raw()], simulation_length=0.5
    ).configure()

    def _banana_target_loss_and_grad(data):
        # For Linear HeunDeterministic with dt=0.5, gamma=-0.1: 1 step scales x0 by (1 + h*g + 0.5*(h*g)^2).
        h_g = 0.5 * (-0.1)
        step_gain = 1.0 + h_g + 0.5 * h_g * h_g
        u = data[-1, 0, :, 0].astype(np.float64) / step_gain
        z = (u - mu_vec) / scales
        cot = np.zeros_like(data, dtype=np.float64)
        loss = 0.0
        inv_sy_sq = 1.0 / (sig_y * sig_y)
        for k in range(0, n_nodes, 2):
            xk = z[k]
            yk = z[k + 1]
            diff = yk - b_curve * (xk * xk - 1.0)
            loss += 0.5 * (xk * xk + diff * diff * inv_sy_sq)
            d_xk = (xk - 2.0 * b_curve * xk * diff * inv_sy_sq) / scales[k]
            d_yk = (diff * inv_sy_sq) / scales[k + 1]
            cot[-1, 0, k, 0] = d_xk / step_gain
            cot[-1, 0, k + 1, 0] = d_yk / step_gain
        return float(loss), cot

    prob = FitProblem(
        sim,
        targets=[CustomTarget(fn=_banana_target_loss_and_grad, monitor_idx=0, weight=1.0)],
        params=[FitParameter("x0.lin", initial=np.zeros((1, n_nodes, 1)))],
        initial_states=[np.zeros((1, n_nodes, 1), dtype=np.float32)],
    )
    assert prob.dim == 10

    pf = StanPathfinderSampler(
        num_paths=4, num_draws=400, num_psis_draws=400, init_radius=2.0, seed=301
    ).sample(prob)
    assert pf.num_paths_succeeded >= 1
    assert pf.u.shape == (400, 10)

    nuts_warm = StanNutsSampler(
        num_chains=4,
        num_warmup=300,
        num_samples=300,
        metric="dense",
        adapt_delta=0.9,
        init="pathfinder",
        seed=302,
    ).sample(prob, pathfinder_result=pf)

    # Compare warm-started Pathfinder->NUTS vs cold random UnitE under equal budget.
    nuts_cold = StanNutsSampler(
        num_chains=4,
        num_warmup=300,
        num_samples=300,
        metric="unit",
        adapt_delta=0.9,
        init="random",
        init_radius=2.0,
        seed=302,
    ).sample(prob)

    sw = nuts_warm.summary()
    assert sw["total_divergent"] == 0
    assert sw["max_rhat"] < 1.05
    assert sw["min_ess_bulk"] > 100.0
    assert sw["min_ebfmi"] > 0.3

    samples = nuts_warm.u.reshape(-1, 10)
    means = np.mean(samples, axis=0)
    stds_hat = np.std(samples, axis=0, ddof=1)
    expected_stds = np.sqrt(
        np.array(
            [
                scales[0] ** 2 if d % 2 == 0 else (2.0 * b_curve * b_curve + sig_y * sig_y) * (scales[1] ** 2)
                for d in range(10)
            ]
        )
    )
    np.testing.assert_allclose(means, mu_vec, atol=0.35)
    np.testing.assert_allclose(stds_hat, expected_stds, rtol=0.35)

    # Check exact conditional banana curve residuals (z1 - b*(z0^2 - 1))/sig_y ~ N(0, 1).
    z_samples = (samples - mu_vec) / scales
    for k in range(0, 10, 2):
        cond_res = (z_samples[:, k + 1] - b_curve * (z_samples[:, k] ** 2 - 1.0)) / sig_y
        assert abs(float(np.mean(cond_res))) < 0.15
        assert np.var(cond_res, ddof=1) == pytest.approx(1.0, rel=0.20)

    # Pathfinder dense metric warm-start yields higher ESS per leapfrog step than cold UnitE.
    warm_ess_per_lf = sw["min_ess_bulk"] / max(1.0, float(np.sum(nuts_warm.n_leapfrog)))
    cold_lf = max(1.0, float(np.sum(nuts_cold.n_leapfrog)))
    cold_ess_per_lf = float(np.min(nuts_cold.ess_bulk)) / cold_lf
    assert warm_ess_per_lf > cold_ess_per_lf


# ---------------------------------------------------------------------------
# 5. Review Regressions: Type Hints, PSIS Unresampled, Simplex Tail, Shooting, Errors
# ---------------------------------------------------------------------------


def test_result_typing_hints_and_zero_draw_summary():
    pf_hints = typing.get_type_hints(PathfinderResult)
    lap_hints = typing.get_type_hints(LaplaceResult)
    nuts_hints = typing.get_type_hints(NutsResult)
    assert "psis_resampled" in pf_hints
    assert "log_evidence_is" in lap_hints
    assert "hessian_eigenvalues" in lap_hints
    assert "pathfinder_result" in nuts_hints
    assert "laplace_result" in nuts_hints
    assert "warmup_u" in nuts_hints
    for cls in (StanPathfinderSampler, StanLaplaceSampler, StanNutsSampler):
        typing.get_type_hints(cls.__init__)
        typing.get_type_hints(cls.sample)

    cb = (2, lambda u: (-0.5 * float(np.dot(u, u)), -np.asarray(u, dtype=np.float64)))
    res = StanNutsSampler(
        num_chains=2, num_warmup=5, num_samples=0, init="z0", metric="unit", seed=41
    ).sample(cb)
    s = res.summary()
    assert s["num_chains"] == 2
    assert s["num_samples"] == 0
    assert np.all(np.isnan(s["param_means"]["u"]))
    assert np.all(np.isnan(s["param_stds"]["u"]))


def test_psis_unresampled_weighted_summary_and_warmstart():
    mu = np.array([1.2, -0.8], dtype=np.float64)
    sd = np.array([0.4, 0.25], dtype=np.float64)
    cb = (
        2,
        lambda u: (
            -0.5 * float(np.sum(((u - mu) / sd) ** 2)),
            -(u - mu) / (sd * sd),
        ),
    )

    pf = StanPathfinderSampler(
        num_paths=3, num_draws=200, psis_resample=False, seed=42
    ).sample(cb)
    assert not pf.psis_resampled
    assert pf.u.shape == (600, 2)
    assert pf.psis_weights.shape == (600,)

    s = pf.summary()
    w = np.asarray(pf.psis_weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w /= np.sum(w)
    m_ref = np.sum(w[:, None] * pf.u, axis=0)
    n_eff = 1.0 / float(np.sum(w * w))
    std_ref = np.sqrt((n_eff / (n_eff - 1.0)) * np.sum(w[:, None] * (pf.u - m_ref) ** 2, axis=0))
    np.testing.assert_allclose(s["param_means"]["u"], m_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s["param_stds"]["u"], std_ref, rtol=1e-12, atol=1e-12)

    nuts = StanNutsSampler(
        num_chains=2, num_warmup=150, num_samples=150, init=pf, seed=43
    ).sample(cb)
    sn = nuts.summary()
    assert sn["total_divergent"] == 0
    assert sn["max_rhat"] < 1.05
    np.testing.assert_allclose(sn["param_means"]["u"], mu, atol=0.15)


def test_simplex_extreme_tail_cpp_vs_python_parity():
    nets_true = _build_rww_network(dt=0.5, n_nodes=3, coupling_a=0.4)
    sim_true = MosaicSimulator(
        nets=nets_true, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()
    (_, obs), = simulate(sim_true)

    nets_fit = _build_rww_network(dt=0.5, n_nodes=3, coupling_a=0.3)
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()

    prob = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(obs, monitor_idx=0, loss="mse", weight=5.0)],
        params=[
            FitParameter("ctx.I_o", per_node=True, bijector=Simplex(), initial=np.full(3, 1.0 / 3.0)),
        ],
        priors=[GaussianPrior("ctx.I_o", mean=0.3, std=1.0)],
    )
    h = _PosteriorHandle(prob, None, loss_scale=1.0)
    assert h.cpp_posterior is not None
    bridge = _PyLayoutPosteriorBridge(prob, prob.initial_z(), loss_scale=1.0)

    # First simplex entry drops below 1e-200 while staying inside softmax -500 clip.
    u_tail = np.array([-465.0, 0.0], dtype=np.float64)
    ok_c, lp_c, g_c = h.cpp_posterior.eval_log_prob_and_grad(u_tail)
    lp_p, g_p = bridge.log_prob_and_grad(u_tail)
    assert ok_c
    assert np.isfinite(lp_c)
    assert np.isfinite(lp_p)
    assert lp_c == pytest.approx(lp_p, rel=1e-6, abs=1e-6)
    np.testing.assert_allclose(g_c, g_p, rtol=1e-4, atol=1e-4)


def test_shooting_problem_pathfinder_and_nuts():
    nets = _build_linear_identity_network(n_nodes=2, dt=0.5)
    sim = MosaicSimulator(
        nets=nets, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()
    (_, obs), = simulate(sim, initial_states=[np.array([[[0.5], [0.2]]], dtype=np.float32)])

    shoot_frozen = ShootingProblem(
        sim,
        obs,
        params=[FitParameter("lin.gamma", initial=-0.25)],
        priors=[GaussianPrior("lin.gamma", mean=-0.1, std=0.5)],
        n_windows=2,
        steps_per_window=3,
        continuity_weight=2.0,
        freeze_x0=True,
    )
    pf_frz = StanPathfinderSampler(
        num_paths=2, num_draws=40, num_psis_draws=40, max_lbfgs_iters=25, seed=7
    ).sample(shoot_frozen)
    z0_frz = shoot_frozen.initial_z()
    assert pf_frz.extra["backend"] == "cpp"
    assert pf_frz.u.shape == (40, 3)
    assert pf_frz.z.shape == (40, shoot_frozen.dim)
    np.testing.assert_allclose(pf_frz.z[:, 1:3], np.broadcast_to(z0_frz[1:3], (40, 2)))

    nuts_frz = StanNutsSampler(
        num_chains=2, num_warmup=20, num_samples=20, init="z0", metric="diag", seed=8
    ).sample(shoot_frozen)
    assert nuts_frz.u.shape == (2, 20, 3)
    assert nuts_frz.z.shape == (2, 20, shoot_frozen.dim)
    assert np.all(np.isfinite(nuts_frz.z))
    np.testing.assert_allclose(nuts_frz.z[:, :, 1:3], np.broadcast_to(z0_frz[1:3], (2, 20, 2)))

    shoot_free = ShootingProblem(
        sim,
        obs,
        params=[FitParameter("lin.gamma", initial=-0.25)],
        priors=[GaussianPrior("lin.gamma", mean=-0.1, std=0.5)],
        n_windows=2,
        steps_per_window=3,
        continuity_weight=2.0,
        freeze_x0=False,
    )
    pf_free = StanPathfinderSampler(
        num_paths=2, num_draws=30, num_psis_draws=30, max_lbfgs_iters=15, seed=9
    ).sample(shoot_free)
    assert pf_free.u.shape == (30, shoot_free.dim)
    nuts_free = StanNutsSampler(
        num_chains=2, num_warmup=10, num_samples=10, init=pf_free, metric="diag", seed=10
    ).sample(shoot_free)
    assert nuts_free.u.shape == (2, 10, shoot_free.dim)
    assert "lin.gamma" in nuts_free.params


def test_init_modes_metrics_callback_errors_and_invalid_seed():
    cb = (2, lambda u: (-0.5 * float(np.dot(u, u)), -np.asarray(u, dtype=np.float64)))
    for init_arg in ("map", "z0", "random", np.array([0.2, -0.1]), np.array([[0.1, 0.2], [-0.1, -0.2]])):
        for metric in ("unit", "diag", "dense"):
            res = StanNutsSampler(
                num_chains=2, num_warmup=15, num_samples=15, init=init_arg, metric=metric, seed=11
            ).sample(cb)
            assert res.u.shape == (2, 15, 2)
            assert np.all(np.isfinite(res.u))

    def _raising_lpg(_u):
        raise ValueError("callback boom")

    cb_err = (2, _raising_lpg)
    pf_err = StanPathfinderSampler(num_paths=2, num_draws=10, seed=1)
    nuts_err = StanNutsSampler(num_chains=2, num_warmup=5, num_samples=5, init="z0", seed=1)
    with pytest.raises(ValueError, match="callback boom"):
        pf_err.sample(cb_err)
    with pytest.raises(ValueError, match="callback boom"):
        nuts_err.sample(cb_err)

    with pytest.raises(ValueError):
        StanPathfinderSampler(seed=-1)
    with pytest.raises(ValueError):
        StanNutsSampler(seed=-5)
    pf_s0 = StanPathfinderSampler(seed=0)
    nuts_s0 = StanNutsSampler(seed=0)
    with pytest.raises(ValueError):
        pf_s0.sample(cb, seed=-2)
    with pytest.raises(ValueError):
        nuts_s0.sample(cb, seed=-3)


def test_stan_laplace_cpp_vs_python_parity_and_simplex():
    # 1. Exact CppFitPosterior vs Python bridge parity on a 4-node MPR FitProblem
    nets_true = _build_mpr_network(dt=0.05, n_nodes=4, coupling_a=0.55, eta=-2.5)
    sim_true = MosaicSimulator(
        nets=nets_true, monitors=[monitors.Raw()], simulation_length=1.0
    ).configure()
    (_, obs), = simulate(sim_true)

    nets_fit = _build_mpr_network(dt=0.05, n_nodes=4, coupling_a=0.25, eta=-3.5)
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=1.0
    ).configure()

    prob = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(obs, monitor_idx=0, loss="mse", weight=80.0)],
        params=[
            FitParameter("mpr_intra.a", bijector=SigmoidBox(0.05, 1.5), initial=0.25),
            FitParameter("mpr.eta", initial=-3.5),
        ],
        priors=[
            GaussianPrior("mpr_intra.a", mean=0.45, std=0.5),
            GaussianPrior("mpr.eta", mean=-2.8, std=1.2),
        ],
    )
    h_cpp = _PosteriorHandle(prob, None, loss_scale=1.0)
    assert h_cpp.cpp_posterior is not None
    py_bridge = _PyLayoutPosteriorBridge(prob, prob.initial_z(), loss_scale=1.0)
    cb_py = (prob.dim, py_bridge.log_prob_and_grad, py_bridge.log_prob)

    sampler = StanLaplaceSampler(
        num_draws=120,
        max_lbfgs_iters=200,
        tol_grad=1e-5,
        hessian_eps=1e-3,
        save_trajectory=True,
        seed=13,
    )
    res_cpp = sampler.sample(prob)
    res_py = sampler.sample(cb_py, u_init=h_cpp.u0)

    assert isinstance(res_cpp, LaplaceResult)
    assert res_cpp.converged is True
    assert res_cpp.extra["backend"] == "cpp"
    assert res_py.extra["backend"] == "python"
    assert res_cpp.u_mode.shape == (prob.dim,)
    assert res_cpp.theta_mode.shape == (prob.dim,)
    assert res_cpp.z_mode.shape == (prob.dim,)
    assert res_cpp.hessian_u.shape == (prob.dim, prob.dim)
    assert res_cpp.cov_u.shape == (prob.dim, prob.dim)
    assert res_cpp.chol_cov_u.shape == (prob.dim, prob.dim)
    assert res_cpp.inv_metric_dense.shape == (prob.dim, prob.dim)
    assert res_cpp.hessian_eigenvalues.shape == (prob.dim,)
    assert np.all(np.diff(res_cpp.hessian_eigenvalues) <= 1e-12)
    assert res_cpp.u.shape == (120, prob.dim)
    assert res_cpp.trajectory_u is not None
    assert res_cpp.trajectory_lp is not None
    assert res_cpp.trajectory_grad is not None
    assert res_cpp.trajectory_u.shape == (res_cpp.trajectory_lp.size, prob.dim)
    assert res_cpp.trajectory_grad.shape == (res_cpp.trajectory_lp.size, prob.dim)
    np.testing.assert_allclose(res_cpp.u_mode, res_py.u_mode, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(res_cpp.hessian_u, res_py.hessian_u, atol=5e-2, rtol=5e-2)
    np.testing.assert_allclose(res_cpp.log_evidence, res_py.log_evidence, atol=5e-2)

    summ = res_cpp.summary()
    assert summ["n_draws"] == 120
    assert np.isfinite(summ["log_evidence"])
    assert np.isfinite(summ["log_evidence_is"])
    assert np.isfinite(summ["elbo"])
    assert set(summ["param_means"]) == set(res_cpp.mode)
    assert res_cpp.elapsed >= 0.0
    ev_init = prob.evaluate(prob.initial_z(), compute_grad=False)
    ev_mode = prob.evaluate(res_cpp.z_mode, compute_grad=False)
    assert ev_mode.data_loss < 0.05 * ev_init.data_loss
    assert float(res_cpp.mode["mpr_intra.a"][0]) == pytest.approx(0.55, abs=0.1)
    assert float(res_cpp.mode["mpr.eta"][0]) == pytest.approx(-2.5, abs=0.25)

    # 2. Simplex stick-breaking parameter handling
    nets_sx = _build_rww_network(dt=0.5, n_nodes=4, coupling_a=0.3)
    sim_sx = MosaicSimulator(
        nets=nets_sx, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()
    w_true = np.array([0.48, 0.27, 0.15, 0.10], dtype=np.float64)
    prob_sx = FitProblem(
        sim_sx,
        targets=[
            TrajectoryTarget(np.zeros((6, 1, 4, 1), dtype=np.float64), monitor_idx=0, loss="mse", weight=0.5)
        ],
        params=[
            FitParameter(
                "ctx.I_o",
                per_node=True,
                initial=np.array([0.25, 0.25, 0.25, 0.25]),
                bijector=Simplex(),
            ),
        ],
        priors=[GaussianPrior("ctx.I_o", mean=w_true, std=0.06)],
    )
    res_sx = StanLaplaceSampler(num_draws=40, max_lbfgs_iters=40, seed=5).sample(prob_sx)
    bridge_sx = _PyLayoutPosteriorBridge(prob_sx, prob_sx.initial_z(), loss_scale=1.0)
    h_sx = _PosteriorHandle(prob_sx, None, loss_scale=1.0)
    res_sx_py = StanLaplaceSampler(num_draws=40, max_lbfgs_iters=40, seed=5).sample(
        (bridge_sx.active_dim, bridge_sx.log_prob_and_grad, bridge_sx.log_prob),
        u_init=h_sx.u0,
    )
    assert res_sx.extra["backend"] == "cpp"
    assert res_sx.u_mode.shape == (3,)
    assert res_sx.theta_mode.shape == (4,)
    np.testing.assert_allclose(res_sx.u_mode, res_sx_py.u_mode, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(res_sx.hessian_u, res_sx_py.hessian_u, atol=5e-2, rtol=5e-2)
    w_mode = res_sx.mode["ctx.I_o"]
    assert np.all(w_mode > 0.0)
    assert float(np.sum(w_mode)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.sum(res_sx.params["ctx.I_o"])) == pytest.approx(1.0, abs=1e-12)
    w_draws = res_sx.draws_params["ctx.I_o"]
    assert w_draws.shape == (40, 4)
    assert np.all(w_draws > 0.0)
    np.testing.assert_allclose(np.sum(w_draws, axis=1), 1.0, atol=1e-12)


def test_stan_laplace_zero_draws_no_lp_trajectory_and_nuts_warmstart():
    # Analytical 2D correlated Gaussian with log Z = -1.2
    cov_true = np.array([[0.8, -0.3], [-0.3, 0.5]], dtype=np.float64)
    prec_true = np.linalg.inv(cov_true)
    mu_true = np.array([1.25, -0.75], dtype=np.float64)
    _, logdet_cov = np.linalg.slogdet(cov_true)
    log_z_true = -1.2
    log_c = log_z_true - 0.5 * (2.0 * np.log(2.0 * np.pi) + logdet_cov)

    def _gauss_lpg(u):
        u = np.asarray(u, dtype=np.float64)
        d = u - mu_true
        g = -(prec_true @ d)
        lp = log_c - 0.5 * float(d @ prec_true @ d)
        return lp, g

    cb = (2, _gauss_lpg)

    # num_draws=0 mode
    lap_0 = StanLaplaceSampler(num_draws=0, save_trajectory=True, seed=3).sample(cb, u_init=np.array([-1.0, 1.5]))
    assert lap_0.u.shape == (0, 2)
    assert lap_0.theta.shape == (0, 2)
    assert lap_0.lp.size == 0
    assert lap_0.n_lp_evals == 0
    assert np.isfinite(lap_0.log_evidence)
    assert lap_0.log_evidence == pytest.approx(log_z_true, abs=1e-5)
    assert np.isnan(lap_0.log_evidence_is)
    assert np.isnan(lap_0.elbo)
    assert np.isnan(lap_0.pareto_k)
    np.testing.assert_allclose(lap_0.u_mode, mu_true, atol=1e-5)
    np.testing.assert_allclose(lap_0.params["u"], lap_0.mode["u"], atol=1e-12)
    s0 = lap_0.summary()
    assert s0["n_draws"] == 0
    assert np.allclose(s0["param_means"]["u"], lap_0.mode["u"])
    assert np.all(np.isnan(s0["param_stds"]["u"]))
    # Verify summary returns copied arrays (mutating summary does not mutate result)
    s0["param_means"]["u"][0] = -999.0
    assert lap_0.mode["u"][0] != -999.0

    # calculate_lp=True, psis_resample=False -> weighted summary moments
    lap_w = StanLaplaceSampler(num_draws=120, calculate_lp=True, psis_resample=False, seed=6).sample(cb)
    sw = lap_w.summary()
    w = np.asarray(lap_w.psis_weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w /= np.sum(w)
    m_w_ref = np.sum(w[:, None] * lap_w.u, axis=0)
    n_eff_w = 1.0 / float(np.sum(w * w))
    sd_w_ref = np.sqrt((n_eff_w / (n_eff_w - 1.0)) * np.sum(w[:, None] * (lap_w.u - m_w_ref) ** 2, axis=0))
    np.testing.assert_allclose(sw["param_means"]["u"], m_w_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sw["param_stds"]["u"], sd_w_ref, rtol=1e-12, atol=1e-12)

    # Near-degenerate PSIS weights (n_eff <= 1 + 1e-12) -> NaN stds cleanly without cancellation
    lap_deg = StanLaplaceSampler(num_draws=4, calculate_lp=True, psis_resample=False, seed=7).sample(cb)
    lap_deg.psis_weights = np.array([1.0 - 1e-15, 1e-15, 0.0, 0.0], dtype=np.float64)
    sdeg = lap_deg.summary()
    assert np.all(np.isnan(sdeg["param_stds"]["u"]))

    # calculate_lp=False mode -> unweighted draw moments
    lap_nolp = StanLaplaceSampler(num_draws=80, calculate_lp=False, seed=4).sample(cb)
    assert lap_nolp.u.shape == (80, 2)
    assert np.all(np.isnan(lap_nolp.lp))
    assert np.all(np.isfinite(lap_nolp.lp_approx))
    np.testing.assert_allclose(lap_nolp.psis_weights, 1.0 / 80.0, atol=1e-12)
    assert lap_nolp.n_lp_evals == 0
    snolp = lap_nolp.summary()
    assert snolp["n_draws"] == 80
    np.testing.assert_allclose(snolp["param_means"]["u"], np.mean(lap_nolp.u, axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(snolp["param_stds"]["u"], np.std(lap_nolp.u, axis=0, ddof=1), rtol=1e-12, atol=1e-12)

    # optimize=False saddle curvature check
    def _saddle_lpg(u):
        return -float(u[0] ** 2 - 0.5 * u[1] ** 2), np.array([-2.0 * u[0], 1.0 * u[1]], dtype=np.float64)

    lap_sad = StanLaplaceSampler(optimize=False, eigen_floor=1e-4, num_draws=32, seed=2).sample(
        (2, _saddle_lpg), u_init=np.array([0.0, 0.0])
    )
    assert lap_sad.hessian_regularized is True
    assert lap_sad.lbfgs_iters == 0
    assert lap_sad.hessian_eigenvalues[0] == pytest.approx(2.0, abs=1e-6)
    assert lap_sad.hessian_eigenvalues[1] == pytest.approx(-1.0, abs=1e-6)
    assert np.all(np.linalg.eigvalsh(lap_sad.cov_u) > 0.0)

    # Warm-starting NUTS from Laplace (init="laplace", init=LaplaceResult, and 0-draw LaplaceResult)
    nuts_auto = StanNutsSampler(
        num_chains=2, num_warmup=60, num_samples=60, init="laplace",
        laplace_kwargs={"num_draws": 100, "seed": 8}, seed=9,
    ).sample(cb)
    assert isinstance(nuts_auto.laplace_result, LaplaceResult)
    assert nuts_auto.u.shape == (2, 60, 2)
    np.testing.assert_allclose(np.mean(nuts_auto.u, axis=(0, 1)), mu_true, atol=0.35)

    lap_res = StanLaplaceSampler(num_draws=100, psis_resample=True, seed=10).sample(cb)
    assert lap_res.psis_resampled is True
    s_rs = lap_res.summary()
    np.testing.assert_allclose(s_rs["param_means"]["u"], np.mean(lap_res.u, axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_rs["param_stds"]["u"], np.std(lap_res.u, axis=0, ddof=1), rtol=1e-12, atol=1e-12)

    nuts_explicit = StanNutsSampler(
        num_chains=2, num_warmup=30, num_samples=30, init=lap_res, metric="dense", seed=11
    ).sample(cb)
    assert nuts_explicit.laplace_result is lap_res

    # Passing laplace_result directly to default StanNutsSampler() uses lap_res cleanly without running Pathfinder
    nuts_kw_default = StanNutsSampler(
        num_chains=2, num_warmup=25, num_samples=25, metric="dense", seed=14
    ).sample(cb, laplace_result=lap_res)
    assert nuts_kw_default.laplace_result is lap_res
    assert nuts_kw_default.pathfinder_result is None

    # init="laplace" with explicit laplace_result AND with 0-draw laplace_kwargs
    nuts_kw_mode = StanNutsSampler(
        num_chains=2, num_warmup=25, num_samples=25, init="laplace", metric="dense", seed=15
    ).sample(cb, laplace_result=lap_res)
    assert nuts_kw_mode.laplace_result is lap_res

    nuts_zero_kw = StanNutsSampler(
        num_chains=2, num_warmup=20, num_samples=20, init="laplace",
        laplace_kwargs={"num_draws": 0, "seed": 5}, metric="dense", seed=16,
    ).sample(cb)
    assert nuts_zero_kw.laplace_result is not None
    assert nuts_zero_kw.laplace_result.u.shape == (0, 2)

    nuts_zero = StanNutsSampler(
        num_chains=2, num_warmup=20, num_samples=20, init=lap_0, metric="dense", seed=12
    ).sample(cb)
    assert nuts_zero.u.shape == (2, 20, 2)
    assert nuts_zero.laplace_result is lap_0

    # Multi-start Laplace on 2D non-convex Rosenbrock target
    def _rosen_lpg(u):
        u = np.asarray(u, dtype=np.float64)
        a = 1.0 - u[0]
        b = u[1] - u[0] * u[0]
        lp = -a * a - 10.0 * b * b - 0.05 * float(np.dot(u, u))
        g = np.array([2.0 * a + 40.0 * b * u[0] - 0.1 * u[0], -20.0 * b - 0.1 * u[1]], dtype=np.float64)
        return lp, g

    lap_ms = StanLaplaceSampler(num_starts=3, num_draws=80, max_lbfgs_iters=300, seed=19).sample(
        (2, _rosen_lpg)
    )
    assert lap_ms.num_starts_succeeded >= 1
    assert lap_ms.u_mode[0] == pytest.approx(0.95, abs=0.1)

    # Conflict checks on StanNutsSampler warm-start arguments
    nuts_short = StanNutsSampler(num_chains=2, num_warmup=5, num_samples=5)
    pf_short = StanPathfinderSampler(num_paths=1, num_draws=10, num_psis_draws=10).sample(cb)
    with pytest.raises(ValueError, match="Cannot supply laplace_result"):
        nuts_short.sample(cb, init="pathfinder", laplace_result=lap_res)
    with pytest.raises(ValueError, match="Cannot supply both"):
        nuts_short.sample(cb, pathfinder_result=pf_short, laplace_result=lap_res)

    # Callback exception & bool/NaN/bounds validation errors
    def _boom_lpg(_u):
        raise ValueError("callback boom")

    cb_boom = (2, _boom_lpg)
    lap_boom = StanLaplaceSampler(num_draws=10, seed=1)
    with pytest.raises(ValueError, match="callback boom"):
        lap_boom.sample(cb_boom)
    for bad_kw in (
        {"num_draws": -1},
        {"num_draws": True},
        {"hessian_eps": 0.0},
        {"hessian_eps": True},
        {"eigen_floor": 0.0},
        {"psis_resample": True, "calculate_lp": False},
        {"calculate_lp": "false"},
        {"tol_grad": -1.0},
        {"tol_obj": -1e-3},
        {"seed": -1},
    ):
        with pytest.raises(ValueError):
            StanLaplaceSampler(**bad_kw)
    with pytest.raises(TypeError):
        StanLaplaceSampler(unexpected_opt=1)
    with pytest.raises(TypeError):
        StanNutsSampler(unexpected_opt=1)
    with pytest.raises(ValueError):
        StanNutsSampler(num_chains=True)
    with pytest.raises(ValueError):
        StanPathfinderSampler(num_paths=False)
    lap_s0 = StanLaplaceSampler(seed=0)
    lap_10 = StanLaplaceSampler(num_draws=10)
    bad_u_2d = np.zeros((2, 2))
    bad_u_nan = np.array([np.nan, 0.0])
    bad_z_bool = np.array([True, False])
    bad_z_inf = np.array([np.inf, 0.0])
    with pytest.raises(ValueError):
        lap_s0.sample(cb, seed=-2)
    with pytest.raises(ValueError):
        lap_10.sample(cb, u_init=bad_u_2d)
    with pytest.raises(ValueError):
        lap_10.sample(cb, u_init=[True, False])
    with pytest.raises(ValueError):
        lap_10.sample(cb, u_init=bad_u_nan)
    with pytest.raises(ValueError):
        lap_10.sample(cb, z0=bad_z_bool)
    with pytest.raises(ValueError):
        lap_10.sample(cb, z0=bad_z_inf)


def test_hopf_fcd_synthetic_likelihood_laplace_vs_sbi():
    """Verify SupHopf Graph-Laplacian parity and SBI vs StanLaplaceSampler recovery with FC+FCD."""
    from tvb.datatypes.connectivity import Connectivity
    from tvb.inference import (
        BoxUniform,
        FeaturePipeline,
        NPE,
        ProductPrior,
        sample_prior_predictive,
    )
    from tvb.simulator import models, noise
    from tvb.simulator.fit import FeatureTarget, fit_params_from_prior

    n_nodes = 10
    rng = np.random.default_rng(42)
    w_raw = rng.uniform(0.05, 1.0, size=(n_nodes, n_nodes))
    w_raw = 0.5 * (w_raw + w_raw.T)
    np.fill_diagonal(w_raw, 0.0)
    w_norm = w_raw / float(w_raw.sum(axis=1).max())
    l_diff = w_norm - np.diag(w_norm.sum(axis=1))

    labels = np.array([f"R{i:02d}" for i in range(n_nodes)])
    centres = np.zeros((n_nodes, 3), dtype=np.float64)
    conn_diff = Connectivity(
        number_of_regions=n_nodes,
        weights=w_norm,
        tract_lengths=np.zeros_like(w_norm),
        region_labels=labels,
        centres=centres,
    )
    conn_diff.configure()
    conn_lap = Connectivity(
        number_of_regions=n_nodes,
        weights=l_diff,
        tract_lengths=np.zeros_like(l_diff),
        region_labels=labels,
        centres=centres,
    )
    conn_lap.configure()

    dt = 0.24
    tr = 0.72
    n_steps = 600
    burn_steps = 60
    burn_ms = burn_steps * dt
    sim_len = n_steps * dt
    nsig = 8e-4
    x0 = np.zeros((2, n_nodes, 1), dtype=np.float32)
    omega = 2.0 * np.pi * rng.uniform(0.04, 0.07, size=n_nodes)

    def _build_hopf(G: float, a: float, *, diffusive: bool = False):
        m = models.SupHopf(a=np.full(n_nodes, float(a)), omega=omega.copy())
        m.configure()
        sn = Subnetwork(
            name="ctx",
            model=m,
            nnodes=n_nodes,
            node_indices=np.arange(n_nodes),
            scheme=integrators.HeunStochastic(
                dt=dt, noise=noise.Additive(nsig=np.array([nsig, nsig]), noise_seed=42)
            ),
        )
        cfun = (
            mosaic_coupling.Difference(a=np.array([float(G)]))
            if diffusive
            else mosaic_coupling.Linear(a=np.array([float(G)]))
        )
        return NetworkSet.from_connectivity(
            conn_diff if diffusive else conn_lap,
            [sn],
            intra_coupling=cfun,
            conduction_speed=1e6,
        )

    G_true, a_true = 1.60, -0.02
    _, y_diff = simulate(
        _build_hopf(G_true, a_true, diffusive=True),
        monitors=[monitors.TemporalAverage(period=tr)],
        n_steps=n_steps,
        burn_in_steps=burn_steps,
        initial_states=[x0],
        seed=42,
    )[0]
    net_true = _build_hopf(G_true, a_true, diffusive=False)
    t_crn, y_lin = simulate(
        net_true,
        monitors=[monitors.TemporalAverage(period=tr)],
        n_steps=n_steps,
        burn_in_steps=burn_steps,
        initial_states=[x0],
        seed=42,
    )[0]
    assert np.max(np.abs(y_diff - y_lin)) < 1e-5

    # Unseen observation seed distinct from both CRN and SBI noise seeds
    t_obs, y_obs = simulate(
        net_true,
        monitors=[monitors.TemporalAverage(period=tr)],
        n_steps=n_steps,
        burn_in_steps=burn_steps,
        initial_states=[x0],
        seed=2024,
    )[0]

    fcd_opts = {"window_len": 16, "window_step": 4, "p_order": 2}
    fc_s_t = FeatureTarget("fc_summary", np.zeros(5), voi=0)
    fcd_w_t = FeatureTarget("fcd_wasserstein", np.zeros(1), voi=0, options=fcd_opts)
    kur_t = FeatureTarget("kuramoto_sync", np.zeros(2), voi=0)
    var_t = FeatureTarget("var", np.zeros(n_nodes), voi=0)

    rep_fc, rep_fcd, rep_kur, rep_var = [], [], [], []
    for k in range(12):
        _, yr = simulate(
            net_true,
            monitors=[monitors.TemporalAverage(period=tr)],
            n_steps=n_steps,
            burn_in_steps=burn_steps,
            initial_states=[x0],
            seed=1000 + k,
        )[0]
        rep_fc.append(fc_s_t.extract(yr))
        rep_fcd.append(fcd_w_t.extract(yr))
        rep_kur.append(kur_t.extract(yr))
        rep_var.append(float(np.mean(var_t.extract(yr))))

    sd_fc = np.maximum(np.std(rep_fc, axis=0, ddof=1), 5e-3)
    var_w2 = float(
        max(
            np.mean([np.mean((rep_fcd[i] - rep_fcd[(i + 1) % 12]) ** 2) / 2.0 for i in range(12)]),
            2e-4,
        )
    )
    sd_kur = np.maximum(np.std(rep_kur, axis=0, ddof=1), 5e-3)
    sd_var = float(max(np.std(rep_var, ddof=1), 3e-4))

    prior = ProductPrior(
        [
            BoxUniform([0.20], [3.20], names=["ctx.intra.a"]),
            BoxUniform([-0.30], [0.15], names=["ctx.a"]),
        ]
    )
    fit_params, fit_priors = fit_params_from_prior(prior, weight=1.0)
    sl_targets = [
        FeatureTarget("fc_summary", fc_s_t.extract(y_obs), voi=0, loss="mse", options={"weights": 5.0 * 0.5 / (sd_fc ** 2)}),
        FeatureTarget("fcd_wasserstein", fcd_w_t.extract(y_obs), voi=0, loss="mse", weight=0.5 / var_w2, options=fcd_opts),
        FeatureTarget("kuramoto_sync", kur_t.extract(y_obs), voi=0, loss="mse", options={"weights": 2.0 * 0.5 / (sd_kur ** 2)}),
        FeatureTarget("var", var_t.extract(y_obs), voi=0, loss="mse", weight=0.5 / (sd_var ** 2)),
    ]
    prob = FitProblem(
        _build_hopf(1.20, -0.05),
        targets=sl_targets,
        params=fit_params,
        priors=fit_priors,
        monitors=[monitors.TemporalAverage(period=tr)],
        n_steps=n_steps,
        burn_in_steps=burn_steps,
        initial_states=[x0],
        seed=42,
    )
    lap = StanLaplaceSampler(
        num_draws=200,
        psis_resample=False,
        n_threads=4,
        seed=11,
        tol_grad=1e-2,
        tol_rel_grad=1e3,
        max_lbfgs_iters=20,
    ).sample(prob)
    assert lap.converged
    assert np.isfinite(lap.log_evidence)
    assert lap.pareto_k < 0.75
    lap_sum = lap.summary()["param_means"]
    assert abs(float(lap_sum["ctx.intra.a"][0]) - G_true) < 0.45
    assert abs(float(lap_sum["ctx.a"][0]) - a_true) < 0.06

    fp = FeaturePipeline(
        ["fc_summary", "fcd_summary", "kuramoto_sync", "var"],
        voi_indices=[0],
        burn_in_ms=burn_ms,
        fcd_win_samples=16,
        fcd_step_samples=4,
    )
    bank = sample_prior_predictive(
        _build_hopf(1.20, -0.05),
        prior,
        feature_pipeline=fp,
        n_sims=300,
        seed=17,
        noise_seed=700,
        simulation_length=sim_len,
        monitors=[monitors.TemporalAverage(period=tr)],
        backend="cpp",
    )

    def _compact13(f2d):
        arr = np.atleast_2d(f2d)
        return np.column_stack([arr[:, :12], np.mean(arr[:, 12:], axis=1, keepdims=True)])

    x_obs_13 = _compact13(fp.transform((t_obs, y_obs)))[0]
    npe = NPE("MAF").fit(prior, bank.theta, _compact13(bank.features), n_epochs=70, batch_size=64, lr=2e-3, seed=5)
    sbi_draws = prior.apply_transform_batch(npe.sample(x_obs_13, n_samples=600, seed=5))
    assert abs(float(np.mean(sbi_draws[:, 0])) - G_true) < 0.45
    assert abs(float(np.mean(sbi_draws[:, 1])) - a_true) < 0.06


def test_custom_negative_det_2d_bijector_laplace_and_grad():
    """Custom 2D Bijector with det(J) < 0 must yield finite log|det J|, FD-accurate grad, and work with StanLaplaceSampler."""
    import scipy.sparse as sp
    from tvb.simulator import integrators, monitors
    from tvb.simulator.models import ModelsEnum
    from tvb.simulator.mosaic import IntraProjection, NetworkSet, Subnetwork, coupling as mc
    from tvb.simulator.fit import (
        Bijector,
        FitParameter,
        FitProblem,
        GaussianPrior,
        StanLaplaceSampler,
        TrajectoryTarget,
    )
    from tvb.simulator.fit.samplers import _PosteriorHandle

    class NegDet2DBijector(Bijector):
        # f(z0, z1) = [exp(z1), 2*z0 + 0.1*z0^3] -> det(J) = -exp(z1)*(2 + 0.3*z0^2) < 0 everywhere
        def forward_and_jac(self, z):
            z = np.asarray(z, dtype=np.float64)
            z0, z1 = float(z[0]), float(z[1])
            ez1 = float(np.exp(z1))
            th = np.array([ez1, 2.0 * z0 + 0.1 * (z0 ** 3)], dtype=np.float64)
            jac = np.array([[0.0, ez1], [2.0 + 0.3 * (z0 ** 2), 0.0]], dtype=np.float64)
            return th, jac

        def inverse(self, theta):
            th = np.asarray(theta, dtype=np.float64)
            c = float(th[1])
            # Solve 0.1 * z0^3 + 2 * z0 = c via Newton iterations
            z0 = c / 2.0
            for _ in range(12):
                z0 -= (0.1 * z0 ** 3 + 2.0 * z0 - c) / (0.3 * z0 ** 2 + 2.0)
            return np.array([z0, np.log(max(float(th[0]), 1e-12))], dtype=np.float64)

    m = ModelsEnum("ReducedWongWang").get_class()()
    m.configure()
    w = np.array([[0.0, 0.2], [0.2, 0.0]])
    proj = IntraProjection(
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(w * 2.0),
        cv=2.0,
        dt=0.5,
        cfun=mc.Linear(a=np.array([0.3])),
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
    net = NetworkSet(subnets=[sn]).configure()
    mon = monitors.Raw(period=0.5)
    y_obs = FitProblem(
        net,
        [TrajectoryTarget(monitor_idx=0, target_data=np.zeros((4, 1, 2, 1)))],
        [FitParameter("ctx.I_o")],
        monitors=[mon],
        n_steps=4,
    ).predict()[0][1]

    fp = FitProblem(
        net,
        [TrajectoryTarget(monitor_idx=0, target_data=y_obs)],
        [FitParameter("ctx.w", per_node=True, bijector=NegDet2DBijector(), initial=np.array([0.5, 0.6]))],
        priors=[GaussianPrior("ctx.w", 0.5, 0.2)],
        monitors=[mon],
        n_steps=4,
    )

    handle = _PosteriorHandle(fp, z0=None, loss_scale=1.0)
    bridge = handle.py_bridge
    u0 = handle.u0.copy()
    lp, grad = bridge.log_prob_and_grad(u0)
    assert np.isfinite(lp)
    assert np.all(np.isfinite(grad))
    eps = 1e-5
    fd_grad = np.zeros_like(u0)
    for idx in range(len(u0)):
        up, um = u0.copy(), u0.copy()
        up[idx] += eps
        um[idx] -= eps
        fd_grad[idx] = (bridge.log_prob(up) - bridge.log_prob(um)) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd_grad, rtol=1e-4, atol=1e-5)

    res = StanLaplaceSampler(num_draws=10, max_lbfgs_iters=5, seed=0).sample(fp)
    assert res.theta.shape == (10, 2)
    assert np.all(np.isfinite(res.theta))
    assert np.all(np.isfinite(res.draws_params["ctx.w"]))


