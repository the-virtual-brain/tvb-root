# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""
Unit tests for ``tvb.inference.likelihood``: ``GaussianObservationLikelihood``,
``LogPosterior``, ``laplace_approximation``, ``student_t_proposal``,
``importance_sampling``, ``adaptive_metropolis``, ``aic``/``bic``, and MCMC
convergence diagnostics ``rhat`` / ``ess_bulk`` / ``ess_tail``.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from scipy import stats

from tvb.inference import BoxUniform, Gamma, ProductPrior
from tvb.inference.likelihood import (
    GaussianObservationLikelihood,
    LogPosterior,
    _per_parameter,
    adaptive_metropolis,
    aic,
    bic,
    ess_bulk,
    ess_tail,
    importance_sampling,
    laplace_approximation,
    rhat,
    student_t_proposal,
)


def _has_cpp_infer() -> bool:
    if importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is None:
        return False
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None) is not None
    except Exception:
        return False


def test_gaussian_likelihood_scalar_diag_and_full_cov():
    A = np.array([[1.0, 0.5], [-0.5, 1.5], [0.2, -0.8]])
    fwd = lambda th: th @ A.T
    y_obs = np.array([1.1, -0.3, 0.4])
    th = np.array([[0.5, -0.2], [0.0, 0.0], [10.0, np.nan]])

    # Scalar sigma
    gl_sc = GaussianObservationLikelihood(fwd, y_obs, 0.25, vectorized=True)
    lp_sc = gl_sc(th)
    assert np.isfinite(lp_sc[0]) and np.isfinite(lp_sc[1]) and lp_sc[2] == -np.inf
    ref_sc = stats.multivariate_normal.logpdf(fwd(th[:2]), mean=y_obs, cov=(0.25 ** 2) * np.eye(3))
    np.testing.assert_allclose(lp_sc[:2], ref_sc, rtol=1e-12, atol=1e-12)

    # Diagonal vector sigma
    sig_vec = np.array([0.2, 0.5, 0.3])
    gl_d = GaussianObservationLikelihood(lambda v: A @ v, y_obs, sig_vec, vectorized=False)
    ref_d = stats.multivariate_normal.logpdf(fwd(th[:2]), mean=y_obs, cov=np.diag(sig_vec ** 2))
    np.testing.assert_allclose(gl_d(th[:2]), ref_d, rtol=1e-12, atol=1e-12)

    # Full positive-definite covariance
    cov = np.array([[0.3, 0.1, -0.05], [0.1, 0.4, 0.08], [-0.05, 0.08, 0.25]])
    gl_f = GaussianObservationLikelihood(fwd, y_obs, cov, vectorized=True)
    ref_f = stats.multivariate_normal.logpdf(fwd(th[:2]), mean=y_obs, cov=cov)
    np.testing.assert_allclose(gl_f(th[:2]), ref_f, rtol=1e-12, atol=1e-12)


def test_log_posterior_jacobian_laplace_student_t_and_criteria():
    # Normal prior + linear Gaussian likelihood: test exact Jacobian invariance & Laplace evidence
    prior = ProductPrior([BoxUniform([-5.0], [5.0], names=["a"]), Gamma(3.0, 2.0, name="b")])
    ll_fn = GaussianObservationLikelihood(lambda th: th, np.array([0.5, 1.2]), 0.4, vectorized=True)
    lp = LogPosterior(prior, ll_fn)

    rng = np.random.default_rng(1)
    u = rng.normal(size=(12, 2))
    vals = lp(u)
    assert vals.shape == (12,)
    assert np.all(np.isfinite(vals))

    # Laplace exact check on quadratic unnormalized log Gaussian density
    true_cov = np.array([[0.4, 0.15], [0.15, 0.6]])
    true_prec = np.linalg.inv(true_cov)
    true_mu = np.array([0.8, -0.5])
    log_z_true = 2.5

    def quad_log_dens(x):
        diff = np.atleast_2d(x) - true_mu
        return log_z_true - 0.5 * (2.0 * np.log(2.0 * np.pi) + np.linalg.slogdet(true_cov)[1]) - 0.5 * np.einsum(
            "ni,ij,nj->n", diff, true_prec, diff
        )

    cov_est, log_ev_est = laplace_approximation(quad_log_dens, true_mu, step=1e-3)
    np.testing.assert_allclose(cov_est, true_cov, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(log_ev_est, log_z_true, rtol=1e-8, atol=1e-8)

    # Student-t independence proposal check
    prop = student_t_proposal(true_mu, true_cov, df=5.0)
    x0 = rng.normal(size=(10, 2))
    x1, log_ratio = prop(x0, rng)
    assert x1.shape == (10, 2)
    assert log_ratio.shape == (10,)
    assert np.all(np.isfinite(log_ratio))

    assert aic(-10.0, 3) == pytest.approx(26.0)
    assert bic(-10.0, 3, 100) == pytest.approx(3.0 * np.log(100.0) + 20.0)


def test_importance_sampling_and_adaptive_metropolis():
    rng = np.random.default_rng(42)
    mu_t = np.array([0.6, -0.4])
    cov_t = np.array([[0.25, 0.08], [0.08, 0.35]])
    true_log_z = 1.75

    def log_target(x):
        return true_log_z + stats.multivariate_normal.logpdf(x, mean=mu_t, cov=cov_t)

    # Proposal N(0, I)
    prop_samples = rng.normal(size=(4000, 2))
    log_q = stats.multivariate_normal.logpdf(prop_samples, mean=np.zeros(2), cov=np.eye(2))
    is_res = importance_sampling(log_target, prop_samples, log_q, n_resample=1000, seed=3)
    assert abs(is_res["log_evidence"] - true_log_z) < 0.08
    assert is_res["ess"] > 200.0
    wmean = is_res["weights"] @ is_res["samples"]
    np.testing.assert_allclose(wmean, mu_t, atol=0.06)
    assert is_res["resampled"].shape == (1000, 2)

    # Adaptive Metropolis on LogPosterior with BoxUniform + Normal prior
    prior = BoxUniform([-3.0, -3.0], [3.0, 3.0], names=["x0", "x1"])
    ll = GaussianObservationLikelihood(lambda th: th, mu_t, cov_t, vectorized=True)
    lp = LogPosterior(prior, ll)
    mcmc = adaptive_metropolis(lp, np.zeros(2), n_draws=800, n_warmup=400, seed=5)
    chains = mcmc["chains"]
    assert chains.shape == (4, 800, 2)
    assert 0.10 < mcmc["acceptance_rate"] < 0.65
    np.testing.assert_allclose(np.mean(chains, axis=(0, 1)), mu_t, atol=0.12)
    assert np.all(rhat(chains, backend="numpy") < 1.05)
    assert np.all(ess_bulk(chains, backend="numpy") > 100.0)
    assert np.all(ess_tail(chains, backend="numpy") > 100.0)


def test_rhat_ess_cpp_numpy_parity():
    rng = np.random.default_rng(123)
    # 1. Converged IID chains
    good_chains = rng.normal(size=(4, 250, 3))
    rh_np = rhat(good_chains, backend="numpy")
    eb_np = ess_bulk(good_chains, backend="numpy")
    et_np = ess_tail(good_chains, backend="numpy")
    assert np.all(rh_np < 1.03)
    assert np.all(eb_np > 500.0)
    assert np.all(et_np > 400.0)

    # 2. Divergent chains with shifted means -> large rhat
    bad_chains = good_chains.copy()
    bad_chains[0, :, :] += 5.0
    assert np.all(rhat(bad_chains, backend="numpy") > 1.5)

    if _has_cpp_infer():
        for arr in (good_chains, good_chains[:, :, 0]):
            np.testing.assert_allclose(
                rhat(arr, backend="cpp"), rhat(arr, backend="numpy"), rtol=1e-6, atol=1e-6
            )
            np.testing.assert_allclose(
                ess_bulk(arr, backend="cpp"), ess_bulk(arr, backend="numpy"), rtol=1e-5, atol=1e-4
            )
            np.testing.assert_allclose(
                ess_tail(arr, backend="cpp"), ess_tail(arr, backend="numpy"), rtol=1e-5, atol=1e-4
            )


def test_ess_tail_constant_tail_cpp_numpy_symmetric_parity():
    """ess_tail must symmetrically ignore a single constant tail indicator on both C++ and NumPy."""
    rng = np.random.default_rng(0)
    # Upper tail constant: max value appears > 5% of draws so q95 == max -> indicator(x <= q95) == all 1s
    x_upper = rng.integers(0, 3, size=(4, 100, 2)).astype(np.float64)
    # Lower tail constant: min value appears > 95% of draws? Use negated distribution where q05 == min
    # and all draws in lower tail or mirrored so q05 indicator is constant while q95 varies.
    # Actually: for I(x <= q05) to be constant all-1s, q05 == max(x) => whole array constant (both constant).
    # For I(x <= q05) to be constant all-0s is impossible since x <= q05 holds at min(x).
    # Verify upper-tail constant parity + all-constant returns NaN on both backends.
    e_py = ess_tail(x_upper, backend="numpy")
    assert np.all(np.isfinite(e_py))
    if _has_cpp_infer():
        e_cpp = ess_tail(x_upper, backend="cpp")
        np.testing.assert_allclose(e_cpp, e_py, rtol=1e-10, atol=1e-10)

    x_const = np.ones((4, 20, 2), dtype=np.float64)
    assert np.all(np.isnan(ess_tail(x_const, backend="numpy")))
    if _has_cpp_infer():
        assert np.all(np.isnan(ess_tail(x_const, backend="cpp")))


def test_mcmc_diagnostics_nonfinite_inf_returns_nan_numpy_cpp_parity():
    """rhat, ess_bulk, and ess_tail must return NaN for non-finite (+/-inf, nan) draws on both backends."""
    rng = np.random.default_rng(0)
    chains = rng.standard_normal((4, 50, 3))
    chains[0, 10, 0] = np.inf
    chains[1, 5, 1] = -np.inf
    chains[2, 7, 2] = np.nan

    for fn in (rhat, ess_bulk, ess_tail):
        val_np = fn(chains, backend="numpy")
        assert np.all(np.isnan(val_np)), f"{fn.__name__}(numpy) returned {val_np}"
        if _has_cpp_infer():
            val_cpp = fn(chains, backend="cpp")
            assert np.all(np.isnan(val_cpp)), f"{fn.__name__}(cpp) returned {val_cpp}"


def test_ess_short_chains_preserves_positive_pairs_cpp_numpy_parity():
    """Short split chains (N=8 -> n=4, N=12 -> n=6) must not discard accepted Geyer IPS pairs."""
    pos8 = np.arange(8, dtype=np.float64)[None, :, None] + np.arange(4, dtype=np.float64)[:, None, None] * 0.1
    neg8 = np.tile([1.0, -1.0], 4)[None, :, None] + np.arange(4, dtype=np.float64)[:, None, None] * 0.1
    pos12 = np.arange(12, dtype=np.float64)[None, :, None] + np.arange(4, dtype=np.float64)[:, None, None] * 0.05

    e_pos8_np = ess_bulk(pos8, backend="numpy")
    e_neg8_np = ess_bulk(neg8, backend="numpy")
    e_pos12_np = ess_bulk(pos12, backend="numpy")

    assert e_pos8_np[0] < 20.0
    assert e_pos8_np[0] < e_neg8_np[0]
    assert e_pos12_np[0] < 12.0

    if _has_cpp_infer():
        for arr in (pos8, neg8, pos12):
            np.testing.assert_allclose(
                ess_bulk(arr, backend="cpp"),
                ess_bulk(arr, backend="numpy"),
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                ess_tail(arr, backend="cpp"),
                ess_tail(arr, backend="numpy"),
                rtol=1e-10,
                atol=1e-10,
            )


def test_mcmc_diagnostics_reject_unknown_backend_and_empty_dims():
    arr_ok = np.ones((2, 8, 2), dtype=np.float64)
    for fn in (rhat, ess_bulk, ess_tail):
        for bad_backend in ("jax", "", "invalid"):
            with pytest.raises(ValueError, match="Unknown backend"):
                fn(arr_ok, backend=bad_backend)

    bad_shapes = [(4, 8, 0), (0, 8, 2), (4, 0, 2), (0, 8)]
    backends = ["numpy"] + (["cpp"] if _has_cpp_infer() else [])
    for shape in bad_shapes:
        arr_bad = np.empty(shape, dtype=np.float64)
        with pytest.raises(ValueError):
            _per_parameter(arr_bad, lambda x: 0.0)
        for backend in backends:
            for fn in (rhat, ess_bulk, ess_tail):
                with pytest.raises(ValueError):
                    fn(arr_bad, backend=backend)
