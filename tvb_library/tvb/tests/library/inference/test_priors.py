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
Unit tests for ``tvb.inference.priors``: analytic derivatives, unconstrained
bijections, support masks, JSON roundtrips, and ``_cpp.infer`` parity.
"""

from __future__ import annotations

import numpy as np
import pytest

from tvb.inference.priors import (
    BoxUniform,
    Gamma,
    LogNormal,
    Normal,
    ProductPrior,
    TruncatedNormal,
    prior_from_dict,
)


def _has_cpp_infer() -> bool:
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None) is not None
    except Exception:
        return False


def _make_all_priors():
    return [
        BoxUniform([-1.5, 0.2], [2.5, 3.0], names=["u0", "u1"], transforms=["identity", "exp"]),
        Gamma(shape=2.5, rate=1.5, name="g0"),
        LogNormal(mu=-0.2, sigma=0.4, name="ln0"),
        Normal(mu=0.5, sigma=1.2, name="n0", transform="softplus"),
        TruncatedNormal(mu=0.0, sigma=1.0, low=-1.5, high=2.0, name="tn0"),
        ProductPrior(
            [
                BoxUniform([-2.0], [2.0], names=["p0"]),
                Gamma(3.0, 2.0, name="p1"),
                LogNormal(0.0, 0.3, name="p2"),
                Normal(-1.0, 0.5, name="p3"),
                TruncatedNormal(0.5, 0.8, 0.0, 2.0, name="p4", transform="softplus"),
            ]
        ),
    ]


@pytest.mark.parametrize("prior", _make_all_priors())
def test_bijection_gradients_and_serialization(prior):
    rng = np.random.default_rng(101)
    samples = prior.sample(16, rng=rng)
    assert samples.shape == (16, prior.dim)
    assert np.all(prior.in_support(samples))

    # Exact bijection roundtrip: theta -> u -> theta and u -> theta -> u
    u = prior.to_unconstrained(samples)
    th_back = prior.from_unconstrained(u)
    np.testing.assert_allclose(th_back, samples, rtol=1e-10, atol=1e-10)
    u2 = rng.normal(0.0, 1.5, size=(10, prior.dim))
    np.testing.assert_allclose(
        prior.to_unconstrained(prior.from_unconstrained(u2)),
        u2,
        rtol=1e-10,
        atol=1e-10,
    )

    # Alias checks (tvbl/infer.py)
    np.testing.assert_allclose(prior.to_unbounded(samples), u)
    np.testing.assert_allclose(prior.from_unbounded(u), th_back)

    # Finite-difference checks on interior points
    eps = 1e-6
    x = prior.from_unconstrained(rng.normal(0.0, 0.6, size=(8, prior.dim)))
    ag_lp = prior.grad_log_prob(x)
    ag_du = prior.du_dtheta(x)
    ag_j = prior.d_log_abs_det_jacobian_dtheta(x)
    ladj = prior.log_abs_det_jacobian(x)
    np.testing.assert_allclose(
        ladj, np.sum(np.log(np.abs(ag_du)), axis=1), rtol=1e-10, atol=1e-10
    )

    for d in range(prior.dim):
        xp = x.copy()
        xp[:, d] += eps
        xm = x.copy()
        xm[:, d] -= eps
        fd_lp = (prior.log_prob(xp) - prior.log_prob(xm)) / (2.0 * eps)
        fd_du = (prior.to_unconstrained(xp)[:, d] - prior.to_unconstrained(xm)[:, d]) / (2.0 * eps)
        fd_j = (prior.log_abs_det_jacobian(xp) - prior.log_abs_det_jacobian(xm)) / (2.0 * eps)
        np.testing.assert_allclose(ag_lp[:, d], fd_lp, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ag_du[:, d], fd_du, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ag_j[:, d], fd_j, rtol=1e-6, atol=1e-6)

    # JSON roundtrip
    spec = prior.to_dict()
    restored = prior_from_dict(spec)
    assert restored.dim == prior.dim
    assert restored.names == prior.names
    assert restored.transforms == prior.transforms
    np.testing.assert_allclose(restored.log_prob(x), prior.log_prob(x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(restored.mean, prior.mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(restored.std, prior.std, rtol=1e-10, atol=1e-10)


def test_out_of_support_handling():
    p = ProductPrior([BoxUniform([0.0], [1.0]), Gamma(2.0, 1.0), LogNormal(0.0, 0.5)])
    bad = np.array([[-0.1, 1.0, 1.0], [0.5, 0.0, 1.0], [0.5, 1.0, -2.0]])
    assert not np.any(p.in_support(bad, strict=True))
    lp = p.log_prob(bad)
    assert np.all(lp == -np.inf)

    tn = TruncatedNormal(0.0, 1.0, -1.0, 1.0)
    assert not np.any(tn.in_support(np.array([[-1.5], [1.5]])))
    assert np.all(tn.log_prob(np.array([[-1.5], [1.5]])) == -np.inf)


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
@pytest.mark.parametrize("prior", _make_all_priors())
def test_cpp_product_prior_parity(prior):
    cp = prior.to_cpp()
    rng = np.random.default_rng(202)
    s_py = prior.sample(12, seed=77)
    s_cpp = np.asarray(cp.sample(12, 77), dtype=np.float64)
    np.testing.assert_allclose(s_py, s_cpp, rtol=1e-12, atol=1e-12)

    x = prior.from_unconstrained(rng.normal(0.0, 0.7, size=(10, prior.dim)))
    np.testing.assert_allclose(prior.log_prob(x), cp.log_prob(x), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        prior.to_unconstrained(x), cp.to_unconstrained(x), rtol=1e-11, atol=1e-11
    )
    u = prior.to_unconstrained(x)
    np.testing.assert_allclose(
        prior.from_unconstrained(u), cp.from_unconstrained(u), rtol=1e-11, atol=1e-11
    )


def test_truncnorm_far_tail_in_support_shapes_and_apply_transform_batch():
    rng = np.random.default_rng(314)

    # Far-tail moderate and extreme narrow intervals
    tn_far = TruncatedNormal(0.0, 1.0, 35.0, 35.2)
    s_far = tn_far._sample_numpy(64, rng)
    assert s_far.shape == (64, 1)
    assert np.all(np.isfinite(s_far))
    assert np.all((s_far > 35.0) & (s_far < 35.2))
    lp_py = tn_far.log_prob(s_far)
    assert np.all(np.isfinite(lp_py))
    if _has_cpp_infer():
        lp_cpp = tn_far.to_cpp().log_prob(s_far)
        np.testing.assert_allclose(lp_py, lp_cpp, rtol=1e-9, atol=1e-9)

    tn_ext = TruncatedNormal(0.0, 1.0, 1e8, 1e8 + 1e-3)
    s_ext = tn_ext._sample_numpy(16, rng)
    assert np.all(np.isfinite(s_ext))
    assert np.all((s_ext >= 1e8) & (s_ext <= 1e8 + 1e-3))
    lp_ext = tn_ext.log_prob(s_ext)
    assert np.all(np.isfinite(lp_ext))

    # in_support scalar vs single-vector vs batch shape guards
    u1 = BoxUniform([0.0], [2.0], names=["a"])
    assert isinstance(u1.in_support(1.0), bool) and u1.in_support(1.0) is True
    assert isinstance(u1.in_support(-0.5), bool) and u1.in_support(-0.5) is False
    assert isinstance(u1.in_support([1.0]), bool) and u1.in_support([1.0]) is True
    b2 = u1.in_support(np.array([[0.5], [3.0]]))
    assert isinstance(b2, np.ndarray) and b2.shape == (2,)
    np.testing.assert_array_equal(b2, np.array([True, False]))

    prod = ProductPrior(
        [
            BoxUniform([-1.0], [1.0], names=["a"], transforms=["identity"]),
            Normal(0.0, 1.0, name="b", transform="exp"),
            Normal(0.0, 1.0, name="c", transform="softplus"),
        ]
    )
    assert isinstance(prod.in_support([0.0, 0.2, -0.3]), bool)
    with pytest.raises(ValueError, match="dim=3"):
        prod.in_support(0.0)

    th_1d = np.array([0.25, -0.5, 1.0])
    out_batch_from_1d = prod.apply_transform_batch(th_1d)
    assert out_batch_from_1d.shape == (1, 3)
    np.testing.assert_allclose(out_batch_from_1d[0], prod.apply_transform(th_1d))

    th_2d = np.array([[0.25, -0.5, 1.0], [-0.5, 0.3, -2.0]])
    out_batch = prod.apply_transform_batch(th_2d)
    assert out_batch.shape == (2, 3)
    np.testing.assert_allclose(out_batch, prod.apply_transform(th_2d))


def test_priors_truncnorm_far_tail_log_prob_no_cancellation():
    import math

    cases = [
        (0.0, 1.0, 38.0, 39.0),
        (0.0, 1.0, 1e5, 1e5 + 1e-3),
        (0.0, 1.0, 1e8, 1e8 + 1e-3),
        (0.0, 1.0, 1e9, 1e9 + 1e-3),
        (0.0, 1.0, 1e10, 1e10 + 1e-4),
        (0.0, 1.0, -1e10 - 1e-4, -1e10),
    ]
    for mu, sigma, lo, hi in cases:
        tn = TruncatedNormal(mu, sigma, lo, hi)
        w = hi - lo
        x_edge = lo if lo > mu else hi
        x_in = lo + 0.1 * w if lo > mu else hi - 0.1 * w
        xs = np.array([[x_edge], [x_in]], dtype=np.float64)

        b_abs = abs(x_edge - mu) / sigma
        inv_b2 = 1.0 / (b_abs * b_abs)
        mb = 1.0 - inv_b2 * (1.0 - inv_b2 * (3.0 - inv_b2 * (15.0 - inv_b2 * (105.0 - inv_b2 * 945.0))))
        a_abs = abs((hi if lo > mu else lo) - mu) / sigma
        inv_a2 = 1.0 / (a_abs * a_abs)
        ma = 1.0 - inv_a2 * (1.0 - inv_a2 * (3.0 - inv_a2 * (15.0 - inv_a2 * (105.0 - inv_a2 * 945.0))))
        diff_ab = -0.5 * (a_abs - b_abs) * (a_abs + b_abs)
        log_sub = 0.0 if diff_ab <= -745.0 else math.log1p(-math.exp(diff_ab + math.log((b_abs / a_abs) * (ma / mb))))
        z = (xs[:, 0] - mu) / sigma
        diff_zb = -0.5 * (abs(z) - b_abs) * (abs(z) + b_abs)
        expected = -math.log(sigma) + diff_zb + math.log(b_abs) - math.log(mb) - log_sub

        lp_np = tn._log_prob_2d_numpy(xs)
        np.testing.assert_allclose(lp_np, expected, rtol=1e-11, atol=1e-11)

        if _has_cpp_infer():
            lp_cpp = tn.log_prob(xs)
            np.testing.assert_allclose(lp_cpp, expected, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(lp_cpp, lp_np, rtol=1e-12, atol=1e-12)

            prod = ProductPrior([tn, Normal(0.0, 1.0, name="n")])
            xs_prod = np.column_stack([xs[:, 0], np.zeros(2, dtype=np.float64)])
            lp_prod_cpp = prod.log_prob(xs_prod)
            lp_prod_np = prod._log_prob_2d_numpy(xs_prod)
            np.testing.assert_allclose(lp_prod_cpp, lp_prod_np, rtol=1e-12, atol=1e-12)


def test_priors_truncnorm_moments_no_tail_cancellation():
    import warnings

    cases = [
        # (mu, sigma, lo, hi, approx_std)
        (0.0, 1.0, 500.0, 501.0, 1.0 / 500.0),
        (0.0, 1.0, 1000.0, 1001.0, 1.0 / 1000.0),
        (0.0, 1.0, 1e5, 1e5 + 1e-3, 1e-5),
        (0.0, 1.0, 1e8, 1e8 + 1e-3, 1e-8),
        (0.0, 1.0, 1e10, 1e10 + 1e-4, 1e-10),
        (0.0, 1.0, -1e10 - 1e-4, -1e10, 1e-10),
        (0.0, 1.0, -1e-12, 1e-12, 2e-12 / np.sqrt(12.0)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for mu, sigma, lo, hi, exp_std in cases:
            tn = TruncatedNormal(mu, sigma, lo, hi)
            m = float(tn.mean[0])
            sd = float(tn.std[0])
            assert np.isfinite(m) and np.isfinite(sd)
            assert lo <= m <= hi
            assert 0.0 < sd <= 0.5 * (hi - lo)
            assert np.isclose(sd, exp_std, rtol=1e-4, atol=0.0)

        tn_sample = TruncatedNormal(0.0, 1.0, 500.0, 501.0)
        draws = tn_sample.sample(20000, seed=42)[:, 0]
        assert abs(float(tn_sample.mean[0]) - float(draws.mean())) < 5e-5
        assert np.isclose(float(tn_sample.std[0]), float(draws.std()), rtol=0.03)

        prod = ProductPrior([TruncatedNormal(0.0, 1.0, 1e5, 1e5 + 1e-3, name="t"), Normal(0.0, 1.0, name="n")])
        assert np.all(np.isfinite(prod.mean))
        assert np.all(np.isfinite(prod.std))
        assert 1e5 <= float(prod.mean[0]) <= 1e5 + 1e-3
        assert np.isclose(float(prod.std[0]), 1e-5, rtol=1e-4)


def test_priors_gamma_numpy_sampler_stays_in_open_support_and_handles_extreme_rate():
    g_small = Gamma(shape=0.001, rate=1.0)
    for rng in (np.random.default_rng(0), np.random.RandomState(0)):
        s = g_small.sample(50, rng=rng)
        assert s.shape == (50, 1)
        assert np.all(np.isfinite(s)) and np.all(s > 0.0)
        assert np.all(g_small.in_support(s, strict=True))
        assert np.all(np.isfinite(g_small.log_prob(s)))
        u = g_small.to_unconstrained(s)
        assert np.all(np.isfinite(u))
        rt = g_small.from_unconstrained(u)
        assert np.all(g_small.in_support(rt, strict=True))
        in_bij = s >= np.exp(-700.0)
        if np.any(in_bij):
            np.testing.assert_allclose(rt[in_bij], s[in_bij], rtol=1e-12, atol=0.0)

    g_mixed = Gamma(shape=[0.001, 2.5], rate=[1.0, 1e-310])
    s_mix = g_mixed.sample(30, rng=np.random.default_rng(1))
    assert np.all(np.isfinite(s_mix)) and np.all(s_mix > 0.0)
    assert np.all(g_mixed.in_support(s_mix, strict=True))

    prod = ProductPrior([Gamma(0.001, 1.0, name="g"), Normal(0.0, 1.0, name="n")])
    s_prod = prod.sample(40, rng=np.random.default_rng(0))
    assert np.all(prod.in_support(s_prod, strict=True))
    assert np.all(np.isfinite(prod.to_unconstrained(s_prod)))

    g_stat = Gamma(shape=0.3, rate=2.0)
    draws = g_stat.sample(20000, rng=np.random.default_rng(7))[:, 0]
    assert abs(float(draws.mean()) - float(g_stat.mean[0])) < 0.01
    assert np.isclose(float(draws.std()), float(g_stat.std[0]), rtol=0.05)


def test_truncnorm_log_prob_2d_numpy_nonfinite_log_pdf_matches_cpp():
    """Overflowing log_pdf with b_tail >= -37 must route elementwise to far-tail fallback cleanly."""
    import warnings

    tn = TruncatedNormal(0.0, 1.0, 20.0, 1e160)
    xs = np.array([[20.0], [1e155], [1e161]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        lp_np = tn._log_prob_2d_numpy(xs)

    assert np.isfinite(lp_np[0])
    assert lp_np[1] == -np.inf
    assert lp_np[2] == -np.inf

    if _has_cpp_infer():
        lp_cpp = tn.log_prob(xs)
        np.testing.assert_allclose(lp_np[0], lp_cpp[0], rtol=1e-12, atol=1e-12)
        assert lp_cpp[1] == -np.inf
        assert lp_cpp[2] == -np.inf

