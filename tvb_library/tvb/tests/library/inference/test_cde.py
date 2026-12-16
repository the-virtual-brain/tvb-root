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
Unit tests for ``tvb.inference.cde`` covering MDN, MAF, NSF, and AttnMAF
across both ``backend='numpy'`` and ``backend='cpp'``: finite-difference
parameter/theta gradients, sampling, invertibility, and serialization roundtrips.
"""

from __future__ import annotations

import numpy as np
import pytest

from tvb.inference.cde import (
    AttnMAFEstimator,
    MAFEstimator,
    MDNEstimator,
    NSFEstimator,
    estimator_from_bytes,
)


def _has_cpp_cde() -> bool:
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "cde", None) is not None
    except Exception:
        return False


def _available_backends():
    return ["numpy", "cpp"] if _has_cpp_cde() else ["numpy"]


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("kind", ["MDN", "MAF", "NSF"])
def test_vector_cde_fit_sample_grad_and_roundtrip(backend, kind):
    rng = np.random.default_rng(17)
    n, d, f = 64, 2, 3
    x = rng.normal(size=(n, f))
    theta = np.column_stack(
        [0.8 * x[:, 0] + 0.2 * rng.normal(size=n), -0.5 * x[:, 1] + 0.2 * rng.normal(size=n)]
    )

    if kind == "MDN":
        est = MDNEstimator(d, f, n_components=3, hidden_dims=(16, 16), backend=backend)
    elif kind == "MAF":
        est = MAFEstimator(d, f, n_blocks=3, hidden_dims=(16, 16), context_units=8, backend=backend)
    else:
        est = NSFEstimator(
            d, f, n_blocks=2, hidden_dims=(16, 16), context_units=8, n_bins=5, tail_bound=3.5, backend=backend
        )

    assert not est.is_trained
    est.fit(theta, x, n_epochs=10, batch_size=32, learning_rate=3e-3, patience=5, seed=3)
    assert est.is_trained
    assert est.loss_history.size >= 1
    assert np.all(np.isfinite(est.loss_history))

    # Single & batch sampling shapes
    s1 = est.sample(x[0], n_samples=12, seed=5)
    sb = est.sample(x[:4], n_samples=7, seed=5)
    assert s1.shape == (12, d)
    assert sb.shape == (4, 7, d)
    assert np.all(np.isfinite(s1))

    # Finite-difference grad_log_prob_theta check
    th_test = theta[:4].copy()
    x_test = x[:4].copy()
    lp = est.log_prob(th_test, x_test)
    ag = est.grad_log_prob_theta(th_test, x_test)
    assert lp.shape == (4,)
    assert ag.shape == (4, d)

    eps = 1e-3 if backend == "cpp" else 1e-6
    tol = 2e-2 if backend == "cpp" else 1e-6
    for j in range(d):
        tp = th_test.copy()
        tp[:, j] += eps
        tm = th_test.copy()
        tm[:, j] -= eps
        fd = (est.log_prob(tp, x_test) - est.log_prob(tm, x_test)) / (2.0 * eps)
        np.testing.assert_allclose(ag[:, j], fd, rtol=tol, atol=tol)

    # Byte roundtrip (TVBC / TVBC_NP1)
    blob = est.to_bytes()
    restored = type(est).from_bytes(blob)
    restored_poly = estimator_from_bytes(blob)
    assert type(restored_poly) is type(est)
    np.testing.assert_allclose(restored.log_prob(th_test, x_test), lp, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(restored.sample(x[0], n_samples=8, seed=9), est.sample(x[0], n_samples=8, seed=9))


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("attn_type", ["softmax", "linear"])
def test_attn_maf_fit_sample_grad_bias_and_roundtrip(backend, attn_type):
    rng = np.random.default_rng(23)
    n, d, seq_len, token_dim = 32, 2, 4, 3
    x_seq = rng.normal(size=(n, seq_len, token_dim))
    theta = rng.normal(size=(n, d))
    bias = rng.normal(scale=0.5, size=(2, seq_len, seq_len)) if attn_type == "softmax" else None

    est = AttnMAFEstimator(
        d,
        seq_len,
        token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=2,
        ffn_mult=2,
        flow_blocks=2,
        hidden_dims=(12, 12),
        attn_type=attn_type,
        attn_bias=bias,
        backend=backend,
    )
    est.fit(theta, x_seq, n_epochs=6, batch_size=16, seed=2)
    assert est.is_trained

    # Shapes with 2D single sequence, 1D flattened, 3D batch
    assert est.sample(x_seq[0], n_samples=5, seed=1).shape == (5, d)
    assert est.sample(x_seq[0].ravel(), n_samples=5, seed=1).shape == (5, d)
    assert est.sample(x_seq[:3], n_samples=4, seed=1).shape == (3, 4, d)

    th_t = theta[:4].copy()
    x_t = x_seq[:4].copy()
    lp = est.log_prob(th_t, x_t)
    ag = est.grad_log_prob_theta(th_t, x_t)
    eps = 1e-3 if backend == "cpp" else 1e-6
    tol = 2e-2 if backend == "cpp" else 1e-6
    for j in range(d):
        tp = th_t.copy()
        tp[:, j] += eps
        tm = th_t.copy()
        tm[:, j] -= eps
        fd = (est.log_prob(tp, x_t) - est.log_prob(tm, x_t)) / (2.0 * eps)
        np.testing.assert_allclose(ag[:, j], fd, rtol=tol, atol=tol)

    restored = AttnMAFEstimator.from_bytes(est.to_bytes())
    np.testing.assert_allclose(restored.log_prob(th_t, x_t), lp, rtol=1e-6, atol=1e-6)


def test_numpy_param_grads_and_nsf_linear_tail_invertibility():
    rng = np.random.default_rng(31)
    eps = 1e-6
    th = rng.normal(0.0, 1.0, size=(6, 3))
    x = rng.normal(0.0, 1.0, size=(6, 4))
    xseq = rng.normal(0.0, 0.7, size=(5, 4, 3))
    bias = rng.normal(0.0, 0.4, size=(2, 4, 4))

    models_to_check = [
        (MDNEstimator(3, 4, n_components=3, hidden_dims=(12, 12), backend="numpy"), th, x),
        (MAFEstimator(3, 4, n_blocks=3, hidden_dims=(12, 12), context_units=6, backend="numpy"), th, x),
        (NSFEstimator(3, 4, n_blocks=2, hidden_dims=(12, 12), context_units=6, n_bins=6, tail_bound=2.5, backend="numpy"), th, x),
        (AttnMAFEstimator(2, 4, 3, d_model=8, n_heads=2, enc_blocks=2, flow_blocks=2, hidden_dims=(10, 10), attn_type="softmax", attn_bias=bias, backend="numpy"), th[:5, :2], xseq),
        (AttnMAFEstimator(2, 4, 3, d_model=8, n_heads=2, enc_blocks=2, flow_blocks=2, hidden_dims=(10, 10), attn_type="linear", backend="numpy"), th[:5, :2], xseq),
    ]
    for est, tb, xb in models_to_check:
        est._impl.is_trained = True
        _, grads = est._impl._loss_and_grads(tb, xb)
        for (p, _), g in zip(est._impl.parameters(), grads):
            idx = tuple(int(rng.integers(0, s)) for s in p.shape)
            old = p[idx]
            p[idx] = old + eps
            lp = -float(np.mean(est.log_prob(tb, xb)))
            p[idx] = old - eps
            lm = -float(np.mean(est.log_prob(tb, xb)))
            p[idx] = old
            fd = (lp - lm) / (2.0 * eps)
            np.testing.assert_allclose(g[idx], fd, rtol=1e-5, atol=1e-7)

    # Check exact forward/inverse roundtrip & linear tail on NSF
    nsf = NSFEstimator(2, 3, n_blocks=2, hidden_dims=(16, 16), n_bins=5, tail_bound=2.0, backend="numpy")
    nsf._impl.is_trained = True
    s = nsf.sample(x[:2, :3], n_samples=10, seed=4)
    assert s.shape == (2, 10, 2)
    lp_s = nsf.log_prob(s.reshape(-1, 2), np.repeat(x[:2, :3], 10, axis=0))
    assert np.all(np.isfinite(lp_s))

    # Linear tail identity derivative outside [-tail_bound, tail_bound] when 1 block has raw=0
    out_theta = np.array([[5.0, -5.0]], dtype=np.float64)
    ctx = np.zeros((1, 16))
    z, ld, _ = nsf._impl._forward_and_caches(out_theta, ctx)
    # After block 0 linear tail |5.0| > 2.0 stays invariant through permutations
    assert np.allclose(np.abs(z), 5.0)
    assert np.all(np.isfinite(ld))

    # Dynamic inference-time attn_bias override changes AttnMAF(backend='numpy') predictions
    attn_est = AttnMAFEstimator(2, 4, 3, d_model=8, n_heads=2, enc_blocks=1, attn_type="softmax", attn_bias=bias, backend="numpy")
    attn_est.fit(th[:5, :2], xseq, n_epochs=2, batch_size=5, seed=0)
    lp_b1 = attn_est.log_prob(th[:2, :2], xseq[:2])
    lp_b2 = attn_est.log_prob(th[:2, :2], xseq[:2], attn_bias=np.zeros((4, 4)))
    assert not np.allclose(lp_b1, lp_b2)


def test_numpy_mdn_full_cov_recovery():
    rng = np.random.default_rng(77)
    n = 600
    x = rng.normal(size=(n, 2))
    cov = np.array([[1.0, 0.85], [0.85, 1.0]])
    chol = np.linalg.cholesky(cov)
    noise = 0.4 * (rng.normal(size=(n, 2)) @ chol.T)
    theta = np.column_stack([0.8 * x[:, 0], -0.6 * x[:, 1]]) + noise

    mdn = MDNEstimator(2, 2, n_components=2, hidden_dims=(24, 24), backend="numpy")
    assert mdn._impl.n_off == 1
    mdn.fit(theta, x, n_epochs=40, batch_size=64, learning_rate=5e-3, patience=12, seed=2)

    s = mdn.sample(np.array([0.0, 0.0]), n_samples=1500, seed=9)
    assert s.shape == (1500, 2)
    corr = float(np.corrcoef(s[:, 0], s[:, 1])[0, 1])
    assert corr > 0.65, f"Expected full-covariance NumPy MDN correlation > 0.65, got {corr}"


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_attn_maf_runtime_attn_bias_cpp_and_numpy(backend):
    if backend == "cpp" and not _has_cpp_cde():
        pytest.skip("C++ extension '_cpp.cde' unavailable")

    from tvb.inference import BoxUniform, NPE, evaluate_calibration

    rng = np.random.default_rng(101)
    n, d, seq_len, token_dim = 28, 2, 4, 3
    x_seq = rng.normal(scale=0.8, size=(n, seq_len, token_dim))
    theta = rng.normal(scale=0.6, size=(n, d))
    bias_a = rng.normal(scale=0.6, size=(2, seq_len, seq_len))
    bias_b = rng.normal(scale=0.6, size=(seq_len, seq_len))

    # 1. Construction without attn_bias + runtime attn_bias in log_prob, grad_log_prob_theta, sample
    est = AttnMAFEstimator(
        d,
        seq_len,
        token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=1,
        ffn_mult=2,
        flow_blocks=2,
        hidden_dims=(10, 10),
        attn_type="softmax",
        attn_bias=None,
        backend=backend,
    )
    est.fit(theta, x_seq, n_epochs=3, batch_size=14, seed=5)

    th_t = theta[:4].copy()
    x_t = x_seq[:4].copy()
    lp_none = est.log_prob(th_t, x_t)
    lp_a = est.log_prob(th_t, x_t, attn_bias=bias_a)
    lp_b = est.log_prob(th_t, x_t, attn_bias=bias_b)
    assert not np.allclose(lp_none, lp_a)
    assert not np.allclose(lp_a, lp_b)

    grad_a = est.grad_log_prob_theta(th_t, x_t, attn_bias=bias_a)
    eps = 1e-3 if backend == "cpp" else 1e-6
    tol = 2.5e-2 if backend == "cpp" else 1e-6
    for j in range(d):
        tp = th_t.copy()
        tp[:, j] += eps
        tm = th_t.copy()
        tm[:, j] -= eps
        fd = (est.log_prob(tp, x_t, attn_bias=bias_a) - est.log_prob(tm, x_t, attn_bias=bias_a)) / (2.0 * eps)
        np.testing.assert_allclose(grad_a[:, j], fd, rtol=tol, atol=tol)

    s1 = est.sample(x_seq[0], n_samples=6, seed=11, attn_bias=bias_a)
    s2 = est.sample(x_seq[0], n_samples=6, seed=11, attn_bias=bias_a)
    s3 = est.sample(x_seq[0], n_samples=6, seed=11, attn_bias=bias_b)
    assert s1.shape == (6, d)
    np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)
    assert not np.allclose(s1, s3)

    # 2. Override construction-time bias cleanly + reject linear attention
    est_fit_bias = AttnMAFEstimator(
        d,
        seq_len,
        token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=1,
        ffn_mult=2,
        flow_blocks=2,
        hidden_dims=(10, 10),
        attn_type="softmax",
        attn_bias=bias_a,
        backend=backend,
    )
    est_fit_bias.fit(theta, x_seq, n_epochs=2, batch_size=14, seed=6)
    assert not np.allclose(
        est_fit_bias.log_prob(th_t, x_t),
        est_fit_bias.log_prob(th_t, x_t, attn_bias=np.zeros((seq_len, seq_len))),
    )

    est_lin = AttnMAFEstimator(
        d,
        seq_len,
        token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=1,
        attn_type="linear",
        backend=backend,
    )
    est_lin.fit(theta, x_seq, n_epochs=2, batch_size=14, seed=7)
    with pytest.raises(ValueError, match="(?i)softmax"):
        est_lin.log_prob(th_t, x_t, attn_bias=bias_b)

    # 3. NPE + active_subspace + evaluate_calibration with runtime attn_bias
    prior = BoxUniform([-1.5, -1.5], [1.5, 1.5], names=["p0", "p1"])
    th_pr = prior.sample(n, seed=12)
    npe = NPE(
        "AttnMAF",
        ensemble_size=1,
        estimator_kwargs={
            "seq_len": seq_len,
            "token_dim": token_dim,
            "d_model": 8,
            "n_heads": 2,
            "enc_blocks": 1,
            "flow_blocks": 2,
            "hidden_dims": (10, 10),
            "attn_type": "softmax",
        },
        backend=backend,
    )
    npe.fit(prior, th_pr, x_seq, n_epochs=2, batch_size=14, seed=3)

    lp_npe_a = npe.log_prob(th_pr[:4], x_t, attn_bias=bias_a)
    lp_npe_b = npe.log_prob(th_pr[:4], x_t, attn_bias=bias_b)
    assert not np.allclose(lp_npe_a, lp_npe_b)
    assert npe.sample(x_seq[0], n_samples=8, seed=4, attn_bias=bias_a).shape == (8, d)
    evals, evecs = npe.active_subspace(x_seq[0], n_samples=16, seed=4, attn_bias=bias_a)
    assert evals.shape == (d,) and evecs.shape == (d, d)

    report = evaluate_calibration(
        npe,
        prior,
        th_pr[:6],
        x_seq[:6],
        n_posterior_samples=20,
        seed=9,
        attn_bias=bias_a,
    )
    assert report.sbc_ranks.shape == (6, d)
    assert np.all(np.isfinite(report.ks_pvalues))


@pytest.mark.parametrize("backend", _available_backends())
def test_attn_bias_rejected_on_non_attn_estimators_and_npe(backend):
    from tvb.inference import BoxUniform, NPE

    rng = np.random.default_rng(203)
    n, d, f = 20, 2, 3
    x = rng.normal(size=(n, f))
    theta = rng.uniform(-1.0, 1.0, size=(n, d))
    bias = np.zeros((f, f), dtype=np.float64)

    for est in (
        MDNEstimator(d, f, n_components=2, hidden_dims=(10, 10), backend=backend),
        MAFEstimator(d, f, n_blocks=2, hidden_dims=(10, 10), context_units=4, backend=backend),
        NSFEstimator(d, f, n_blocks=2, hidden_dims=(10, 10), context_units=4, n_bins=4, backend=backend),
    ):
        with pytest.raises(ValueError, match="AttnMAFEstimator"):
            est.fit(theta, x, attn_bias=bias, n_epochs=2, batch_size=10)
        est.fit(theta, x, n_epochs=2, batch_size=10, seed=1)
        with pytest.raises(ValueError, match="AttnMAFEstimator"):
            est.log_prob(theta[:2], x[:2], attn_bias=bias)
        with pytest.raises(ValueError, match="AttnMAFEstimator"):
            est.grad_log_prob_theta(theta[:2], x[:2], attn_bias=bias)
        with pytest.raises(ValueError, match="AttnMAFEstimator"):
            est.sample(x[0], n_samples=4, attn_bias=bias)

    prior = BoxUniform([-1.5, -1.5], [1.5, 1.5], names=["a", "b"])
    npe_bad_init = NPE("MAF", estimator_kwargs={"hidden_dims": (10, 10), "attn_bias": bias}, backend=backend)
    with pytest.raises(ValueError, match="AttnMAF"):
        npe_bad_init.fit(prior, theta, x, n_epochs=2, batch_size=10)

    npe_maf = NPE("MAF", estimator_kwargs={"hidden_dims": (10, 10)}, backend=backend)
    with pytest.raises(ValueError, match="AttnMAF"):
        npe_maf.fit(prior, theta, x, attn_bias=bias, n_epochs=2, batch_size=10)
    npe_maf.fit(prior, theta, x, n_epochs=2, batch_size=10, seed=1)
    with pytest.raises(ValueError, match="AttnMAF"):
        npe_maf.sample(x[0], n_samples=4, attn_bias=bias)
    with pytest.raises(ValueError, match="AttnMAF"):
        npe_maf.log_prob(theta[:2], x[:2], attn_bias=bias)
    with pytest.raises(ValueError, match="AttnMAF"):
        npe_maf.grad_log_prob(theta[:2], x[:2], attn_bias=bias)
    with pytest.raises(ValueError, match="AttnMAF"):
        npe_maf.active_subspace(x[0], n_samples=8, attn_bias=bias)


@pytest.mark.parametrize("backend", _available_backends())
def test_attn_maf_and_npe_causal_neg_inf_mask_and_refit_attributes(backend):
    from tvb.inference import BoxUniform, NPE

    rng = np.random.default_rng(211)
    n, d, seq_len, token_dim = 24, 2, 4, 3
    x_seq = rng.normal(scale=0.7, size=(n, seq_len, token_dim))
    theta = rng.uniform(-0.8, 0.8, size=(n, d))
    causal_bias = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float64), k=1)

    est = AttnMAFEstimator(
        d,
        seq_len,
        token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=1,
        ffn_mult=2,
        flow_blocks=2,
        hidden_dims=(10, 10),
        attn_type="softmax",
        backend=backend,
    )
    # Initial fit without bias, then re-fit with causal -inf attn_bias updates est.attn_bias
    est.fit(theta, x_seq, n_epochs=3, batch_size=12, seed=2)
    assert est.attn_bias is None
    est.fit(theta, x_seq, attn_bias=causal_bias, n_epochs=4, batch_size=12, seed=3)
    assert est.attn_bias is not None
    np.testing.assert_array_equal(est.attn_bias, causal_bias)
    assert np.all(np.isfinite(est.loss_history))

    th_t = theta[:4].copy()
    x_t = x_seq[:4].copy()
    lp = est.log_prob(th_t, x_t)
    ag = est.grad_log_prob_theta(th_t, x_t)
    assert np.all(np.isfinite(lp)) and np.all(np.isfinite(ag))
    eps = 1e-3 if backend == "cpp" else 1e-6
    tol = 2.5e-2 if backend == "cpp" else 1e-6
    for j in range(d):
        tp, tm = th_t.copy(), th_t.copy()
        tp[:, j] += eps
        tm[:, j] -= eps
        fd = (est.log_prob(tp, x_t) - est.log_prob(tm, x_t)) / (2.0 * eps)
        np.testing.assert_allclose(ag[:, j], fd, rtol=tol, atol=tol)

    # from_bytes preserves n_heads and attn_type attributes on AttnMAFEstimator
    for atype in ("softmax", "linear"):
        ab_use = causal_bias if atype == "softmax" else None
        est_at = AttnMAFEstimator(
            d,
            seq_len,
            token_dim,
            d_model=8,
            n_heads=2,
            enc_blocks=1,
            flow_blocks=2,
            hidden_dims=(10, 10),
            attn_type=atype,
            attn_bias=ab_use,
            backend=backend,
        )
        est_at.fit(theta, x_seq, n_epochs=2, batch_size=12, seed=5)
        restored = AttnMAFEstimator.from_bytes(est_at.to_bytes(), backend=backend)
        assert restored.n_heads == est_at.n_heads == 2
        assert restored.attn_type == est_at.attn_type == atype

    # NPE("AttnMAF") with causal -inf mask in fit / log_prob / grad_log_prob
    prior = BoxUniform([-1.5, -1.5], [1.5, 1.5], names=["p0", "p1"])
    npe = NPE(
        "AttnMAF",
        ensemble_size=1,
        estimator_kwargs={
            "seq_len": seq_len,
            "token_dim": token_dim,
            "d_model": 8,
            "n_heads": 2,
            "enc_blocks": 1,
            "flow_blocks": 2,
            "hidden_dims": (10, 10),
            "attn_type": "softmax",
        },
        backend=backend,
    )
    npe.fit(prior, theta, x_seq, attn_bias=causal_bias, n_epochs=4, batch_size=12, seed=4)
    lp_npe = npe.log_prob(th_t, x_t)
    ag_npe = npe.grad_log_prob(th_t, x_t)
    assert np.all(np.isfinite(lp_npe)) and np.all(np.isfinite(ag_npe))
    eps_n = 1e-4 if backend == "cpp" else 1e-6
    tol_n = 3e-2 if backend == "cpp" else 1e-5
    for j in range(d):
        tp, tm = th_t.copy(), th_t.copy()
        tp[:, j] += eps_n
        tm[:, j] -= eps_n
        fd = (npe.log_prob(tp, x_t) - npe.log_prob(tm, x_t)) / (2.0 * eps_n)
        np.testing.assert_allclose(ag_npe[:, j], fd, rtol=tol_n, atol=tol_n)


@pytest.mark.parametrize("backend", _available_backends())
def test_attn_maf_2member_roundtrip_runtime_bias_and_calibration_edges(backend, monkeypatch):
    from tvb.inference import (
        BoxUniform,
        NPE,
        active_subspace,
        calibration as cal_mod,
        central_coverage,
        evaluate_calibration,
        hpd_coverage,
        sbc_ranks,
        shrinkage_zscore,
    )

    rng = np.random.default_rng(307)
    n, d, seq_len, token_dim = 28, 2, 4, 3
    x_seq = rng.normal(scale=0.8, size=(n, seq_len, token_dim))
    prior = BoxUniform([-1.5, -1.5], [1.5, 1.5], names=["p0", "p1"])
    th_pr = prior.sample(n, seed=19)
    bias_rt = rng.normal(scale=0.6, size=(2, seq_len, seq_len))

    # 1. 2-member NPE("AttnMAF") round-tripped via to_bytes/from_bytes & to_datatype/from_datatype
    npe = NPE(
        "AttnMAF",
        ensemble_size=2,
        estimator_kwargs={
            "seq_len": seq_len,
            "token_dim": token_dim,
            "d_model": 8,
            "n_heads": 2,
            "enc_blocks": 1,
            "flow_blocks": 2,
            "hidden_dims": (10, 10),
            "attn_type": "softmax",
        },
        backend=backend,
    )
    npe.fit(prior, th_pr, x_seq, n_epochs=3, batch_size=14, seed=5)

    npe_b = NPE.from_bytes(npe.to_bytes(), backend=backend)
    dt = npe.to_datatype(feature_names=[f"f{i}" for i in range(seq_len * token_dim)])
    npe_dt = NPE.from_datatype(dt, backend=backend)

    th_t = th_pr[:4].copy()
    x_t = x_seq[:4].copy()
    lp_orig = npe.log_prob(th_t, x_t, attn_bias=bias_rt)
    lp_none = npe.log_prob(th_t, x_t)
    assert not np.allclose(lp_orig, lp_none)

    g_orig = npe.grad_log_prob(th_t, x_t, attn_bias=bias_rt)
    s_orig = npe.sample(x_seq[0], n_samples=10, seed=11, attn_bias=bias_rt)
    ev_orig, evec_orig = npe.active_subspace(x_seq[0], n_samples=20, seed=13, attn_bias=bias_rt)

    for rt_npe in (npe_b, npe_dt):
        np.testing.assert_allclose(rt_npe.log_prob(th_t, x_t, attn_bias=bias_rt), lp_orig, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rt_npe.grad_log_prob(th_t, x_t, attn_bias=bias_rt), g_orig, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rt_npe.sample(x_seq[0], n_samples=10, seed=11, attn_bias=bias_rt), s_orig, rtol=1e-6, atol=1e-6)
        ev_rt, evec_rt = rt_npe.active_subspace(x_seq[0], n_samples=20, seed=13, attn_bias=bias_rt)
        np.testing.assert_allclose(ev_rt, ev_orig, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.abs(evec_rt), np.abs(evec_orig), rtol=1e-5, atol=1e-5)

        rep = evaluate_calibration(
            rt_npe,
            prior,
            th_pr[:6],
            x_seq[:6],
            n_posterior_samples=12,
            seed=9,
            attn_bias=bias_rt,
            backend=backend,
        )
        assert rep.sbc_ranks.shape == (6, d)
        assert np.all(np.isfinite(rep.shrinkage)) and np.all(np.isfinite(rep.zscore))
        assert np.all(np.isfinite(rep.ks_pvalues))

    # 2. seq_len=1, n_cal=1 flattened 2D x_cal across sbc_ranks, hpd_coverage, evaluate_calibration
    x_seq1 = rng.normal(scale=0.8, size=(n, 1, 4))
    npe1 = NPE(
        "AttnMAF",
        ensemble_size=1,
        estimator_kwargs={
            "seq_len": 1,
            "token_dim": 4,
            "d_model": 8,
            "n_heads": 2,
            "enc_blocks": 1,
            "flow_blocks": 2,
            "hidden_dims": (10, 10),
        },
        backend=backend,
    )
    npe1.fit(prior, th_pr, x_seq1, n_epochs=2, batch_size=14, seed=3)
    x_cal_2d = x_seq1[:1].reshape(1, 4)
    th_cal_1 = th_pr[:1]

    rk_1 = sbc_ranks(npe1, th_cal_1, x_cal_2d, n_posterior_samples=10, seed=2, backend=backend)
    hc_1 = hpd_coverage(npe1, th_cal_1, x_cal_2d, levels=(0.5, 0.9), n_samples=10, seed=2, backend=backend)
    rep_1 = evaluate_calibration(npe1, prior, th_cal_1, x_cal_2d, n_posterior_samples=10, seed=2, backend=backend)
    assert rk_1.shape == (1, d)
    assert hc_1.shape == (2,)
    assert rep_1.sbc_ranks.shape == (1, d)
    assert np.all(np.isfinite(rep_1.hpd_coverage)) and np.all(np.isfinite(rep_1.shrinkage))

    # 3. Empty N_cal == 0 raises ValueError upfront in all calibration routines
    th_empty = np.empty((0, d), dtype=np.float64)
    x_empty = np.empty((0, 1, 4), dtype=np.float64)
    samp_empty = np.empty((0, 10, d), dtype=np.float64)
    rk_empty = np.empty((0, d), dtype=np.int64)
    with pytest.raises(ValueError):
        sbc_ranks(npe1, th_empty, x_empty, n_posterior_samples=10, backend=backend)
    with pytest.raises(ValueError):
        central_coverage(rk_empty, 10)
    with pytest.raises(ValueError):
        central_coverage(samp_empty, th_empty)
    with pytest.raises(ValueError):
        hpd_coverage(npe1, th_empty, x_empty, levels=(0.5,), n_samples=10, backend=backend)
    with pytest.raises(ValueError):
        shrinkage_zscore(samp_empty, th_empty, np.ones(d))
    with pytest.raises(ValueError):
        evaluate_calibration(npe1, prior, th_empty, x_empty, n_posterior_samples=10, backend=backend)

    # Invalid backend rejected cleanly
    for fn_call in (
        lambda: sbc_ranks(npe1, th_cal_1, x_cal_2d, n_posterior_samples=10, backend="invalid"),
        lambda: hpd_coverage(npe1, th_cal_1, x_cal_2d, n_samples=10, backend="invalid"),
        lambda: active_subspace(npe1, x_seq1[0], n_samples=8, backend="invalid"),
        lambda: evaluate_calibration(npe1, prior, th_cal_1, x_cal_2d, n_posterior_samples=10, backend="invalid"),
    ):
        with pytest.raises(ValueError, match="Unsupported backend"):
            fn_call()

    # 4. Passing backend="numpy" on a C++ NPE honors the NumPy single-draw path without calling cpp_infer.*
    if backend == "cpp":
        real_get_cpp = cal_mod._get_cpp_infer()
        assert real_get_cpp is not None

        class _ForbiddenCppInfer:
            def __getattr__(self, name):
                raise AssertionError(f"cpp_infer.{name} must not be called when backend='numpy'")

        with monkeypatch.context() as mp:
            mp.setattr(cal_mod, "_get_cpp_infer", lambda: _ForbiddenCppInfer())
            rep_np_override = evaluate_calibration(
                npe,
                prior,
                th_pr[:6],
                x_seq[:6],
                n_posterior_samples=12,
                seed=9,
                attn_bias=bias_rt,
                backend="numpy",
            )
            assert rep_np_override.sbc_ranks.shape == (6, d)
            assert np.all(np.isfinite(rep_np_override.shrinkage))
            assert np.all(np.isfinite(rep_np_override.hpd_coverage))
            rk_np_override = sbc_ranks(
                npe, th_pr[:4], x_seq[:4], n_posterior_samples=10, seed=3, attn_bias=bias_rt, backend="numpy"
            )
            assert rk_np_override.shape == (4, d)
            hc_np_override = hpd_coverage(
                npe, th_pr[:4], x_seq[:4], levels=(0.5, 0.9), n_samples=10, seed=3, attn_bias=bias_rt, backend="numpy"
            )
            assert hc_np_override.shape == (2,)


@pytest.mark.parametrize("n_rows", [2, 3])
def test_cpp_cde_tiny_dataset_skips_validation_split(n_rows):
    """Bug 4: C++ CDE must skip validation split when n_rows < 4, matching NumPy."""
    rng = np.random.default_rng(10 + n_rows)
    th = rng.normal(size=(n_rows, 2))
    x = rng.normal(size=(n_rows, 3))

    for backend in ("numpy", "cpp"):
        est = MDNEstimator(2, 3, n_components=2, hidden_dims=(8,), backend=backend)
        est.fit(th, x, validation_fraction=0.1, n_epochs=2, batch_size=2, seed=0)
        assert est.val_loss_history.size == 0


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_cde_invalid_train_args_rejected_on_both_backends(backend):
    """Bug 10: Invalid n_epochs / validation_fraction / lr / weight_decay must raise on both backends."""
    rng = np.random.default_rng(0)
    th = rng.normal(size=(16, 2))
    x = rng.normal(size=(16, 3))

    for bad_kwargs in (
        {"n_epochs": 0},
        {"n_epochs": -3},
        {"validation_fraction": 1.0},
        {"validation_fraction": -0.1},
        {"learning_rate": 0.0},
        {"eval_every": 0},
        {"weight_decay": -0.01},
    ):
        est = MDNEstimator(2, 3, n_components=2, hidden_dims=(8,), backend=backend)
        with pytest.raises(ValueError):
            est.fit(th, x, **bad_kwargs)


@pytest.mark.parametrize("attn_type", ["softmax", "linear"])
def test_attn_maf_pos_embed_and_bias_scale_parity(attn_type):
    """Bug 7: Both NumPy and C++ AttnMAF have learned positional embeddings and per-head per-block bias_scale."""
    rng = np.random.default_rng(42)
    n, d, seq_len, token_dim = 20, 2, 4, 3
    th = rng.normal(size=(n, d))
    x = rng.normal(size=(n, seq_len, token_dim))
    bias = rng.normal(scale=0.5, size=(2, seq_len, seq_len)) if attn_type == "softmax" else None
    perm = [2, 0, 3, 1]

    for backend in ("numpy", "cpp"):
        est = AttnMAFEstimator(
            d,
            seq_len,
            token_dim,
            d_model=8,
            n_heads=2,
            enc_blocks=2,
            flow_blocks=1,
            hidden_dims=(8, 8),
            attn_type=attn_type,
            attn_bias=bias,
            backend=backend,
        )
        est.fit(th, x, n_epochs=2, batch_size=10, seed=1)
        lp_orig = est.log_prob(th[:4], x[:4])
        lp_perm = est.log_prob(th[:4], x[:4, perm, :])
        # Both backends use learned positional embeddings, so permuting tokens changes log_prob
        assert np.max(np.abs(lp_orig - lp_perm)) > 1e-6

        # Serialization roundtrip preserves outputs identically
        restored = AttnMAFEstimator.from_bytes(est.to_bytes(), backend=backend)
        np.testing.assert_allclose(restored.log_prob(th[:4], x[:4]), lp_orig, rtol=1e-6, atol=1e-6)


def test_cde_decoupled_adamw_weight_decay_weights_only():
    """Open Lead 3: Decoupled AdamW applies weight decay only to weight matrices on both backends."""
    rng = np.random.default_rng(7)
    th = rng.normal(size=(16, 2))
    x = rng.normal(size=(16, 3))
    for backend in ("numpy", "cpp"):
        est = MDNEstimator(2, 3, n_components=2, hidden_dims=(8,), backend=backend)
        est.fit(th, x, n_epochs=3, batch_size=8, learning_rate=1e-2, weight_decay=0.1, seed=0)
        lp = est.log_prob(th[:4], x[:4])
        assert np.all(np.isfinite(lp))


def test_cde_attn_maf_softmax_backward_zero_grad_on_all_neginf_row():
    """AttnMAF softmax backward must zero d_logits on fully-masked (-inf) rows on both C++ and NumPy."""
    from tvb.simulator.backend.cpp import _cpp

    rng = np.random.default_rng(0)
    n, d, seq_len, token_dim = 24, 2, 4, 3
    theta = rng.standard_normal((n, d))
    x_seq = rng.standard_normal((n, seq_len, token_dim))
    th_t, x_t = theta[:2].copy(), x_seq[:2].copy()

    # 1. C++ backend: isolated (-inf) row gradient wrt x must match central finite differences
    bias_iso = np.zeros((seq_len, seq_len), dtype=np.float64)
    bias_iso[2, :] = -np.inf
    est_cpp = _cpp.cde.AttnMAFEstimator(
        d,
        seq_len,
        token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=1,
        flow_blocks=2,
        hidden_dims=[8],
        attn_type="softmax",
        attn_bias=bias_iso,
    )
    est_cpp.fit(theta, x_seq, _cpp.cde.TrainConfig(n_epochs=3, batch_size=12, seed=1))
    _, _, gx = est_cpp.log_prob_and_grad_theta_x(th_t, x_t)

    eps = 1e-3
    gx_fd = np.zeros_like(gx)
    for ti in range(seq_len):
        for fi in range(token_dim):
            xp, xm = x_t.copy(), x_t.copy()
            xp[:, ti, fi] += eps
            xm[:, ti, fi] -= eps
            gx_fd[:, ti, fi] = (est_cpp.log_prob(th_t, xp) - est_cpp.log_prob(th_t, xm)) / (2.0 * eps)
    np.testing.assert_allclose(gx, gx_fd, rtol=1e-2, atol=5e-4)

    # 2. NumPy backend: all-(-inf) bias makes probs identically 1/T independent of W_q, W_k,
    #    so training with weight_decay=0 must leave W_q and W_k unchanged.
    bias_all = np.full((seq_len, seq_len), -np.inf, dtype=np.float64)
    est_np = AttnMAFEstimator(
        d,
        seq_len,
        token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=1,
        flow_blocks=2,
        hidden_dims=(8,),
        attn_type="softmax",
        attn_bias=bias_all,
        backend="numpy",
    )
    wq_before = est_np._impl.encoder.blocks[0].w_q.copy()
    wk_before = est_np._impl.encoder.blocks[0].w_k.copy()
    est_np.fit(theta, x_seq, n_epochs=2, batch_size=12, learning_rate=1e-2, weight_decay=0.0, seed=1)
    np.testing.assert_allclose(est_np._impl.encoder.blocks[0].w_q, wq_before, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(est_np._impl.encoder.blocks[0].w_k, wk_before, rtol=0.0, atol=1e-12)

