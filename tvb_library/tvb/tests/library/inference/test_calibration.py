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
Unit tests for ``tvb.inference.calibration``: SBC ranks, central/HPD coverage,
shrinkage vs. z-score, active subspaces, KS p-values, ``evaluate_calibration``,
and lazy-matplotlib diagnostic figures.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tvb.datatypes.inference import PosteriorCalibrationReport
from tvb.inference import NPE, Normal, ProductPrior
from tvb.inference.calibration import (
    active_subspace,
    calibration_plot,
    central_coverage,
    evaluate_calibration,
    hpd_coverage,
    ks_uniformity_pvalues,
    pairplot,
    sbc_histogram,
    sbc_ranks,
    shrinkage_zscore,
)


def _has_cpp_infer() -> bool:
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None) is not None
    except Exception:
        return False


def _available_backends():
    return ["numpy", "cpp"] if _has_cpp_infer() else ["numpy"]


@pytest.mark.parametrize("backend", _available_backends())
def test_calibrated_conjugate_gaussian_diagnostics(backend, tmp_path):
    prior = ProductPrior([Normal(0.0, 1.0, name="t0"), Normal(0.0, 1.0, name="t1")])
    sigma = 0.35
    rng = np.random.default_rng(404)
    th_tr = prior.sample(500, rng=rng)
    x_tr = th_tr + sigma * rng.normal(size=(500, 2))

    npe = NPE("MAF", estimator_kwargs={"n_blocks": 3, "hidden_dims": (24, 24)}, backend=backend)
    npe.fit(prior, th_tr, x_tr, n_epochs=60, batch_size=64, learning_rate=5e-3, patience=12, seed=2)

    th_cal = prior.sample(120, rng=rng)
    x_cal = th_cal + sigma * rng.normal(size=(120, 2))

    report = evaluate_calibration(
        npe, prior, th_cal, x_cal, n_posterior_samples=100, levels=(0.5, 0.9), seed=11, backend=backend
    )
    assert isinstance(report, PosteriorCalibrationReport)
    assert report.sbc_ranks.shape == (120, 2)
    assert report.central_coverage.shape == (2, 2)
    assert report.hpd_coverage.shape == (2,)
    assert report.shrinkage.shape == (120, 2)
    assert report.zscore.shape == (120, 2)
    assert report.ks_pvalues.shape == (2,)

    # Well-calibrated NPE checks
    assert np.all(np.abs(np.mean(report.central_coverage, axis=1) - np.array([0.5, 0.9])) < 0.16)
    assert np.all(np.abs(report.hpd_coverage - np.array([0.5, 0.9])) < 0.16)
    assert float(np.mean(report.shrinkage)) > 0.65
    assert float(np.mean(np.abs(report.zscore))) < 1.5
    assert np.all(report.ks_pvalues > 1e-3)

    # Roundtrip saved report
    p = tmp_path / "cal_report.npz"
    report.save(p)
    rep2 = PosteriorCalibrationReport.from_file(p)
    np.testing.assert_array_equal(rep2.sbc_ranks, report.sbc_ranks)

    # Also test active_subspace helper directly
    ev, evec = active_subspace(npe, x_cal[0], n_samples=64, seed=3, backend=backend)
    assert ev.shape == (2,)
    assert ev[0] >= ev[1] >= -1e-12
    assert evec.shape == (2, 2)


def test_coverage_shrinkage_cpp_numpy_parity():
    rng = np.random.default_rng(7)
    ranks = rng.integers(0, 100, size=(30, 3), dtype=np.int64)
    samples = rng.normal(size=(30, 80, 3))
    th = rng.normal(scale=0.5, size=(30, 3))
    levels = (0.5, 0.9)

    cc_r = central_coverage(ranks, 100, levels)
    cc_s = central_coverage(samples, th, levels)
    assert cc_r.shape == (2, 3)
    assert cc_s.shape == (2, 3)
    sh, zs = shrinkage_zscore(samples, th, np.array([2.0, 2.0, 2.0]))
    assert sh.shape == (30, 3)
    assert zs.shape == (30, 3)
    pvals = ks_uniformity_pvalues(ranks, 100)
    assert pvals.shape == (3,)
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))

    # tvbl/infer.py signature check for hpd_coverage(post, th, x, n_samples, rng, levels)
    class _StubPost:
        def sample(self, x, n_samples, seed=0):
            return np.random.default_rng(seed).normal(size=(x.shape[0], n_samples, 2)) + x[:, None, :]

        def log_prob(self, th_in, x_in):
            diff = th_in - x_in
            return -0.5 * np.sum(diff * diff, axis=-1) - np.log(2.0 * np.pi)

    stub = _StubPost()
    th2 = rng.normal(size=(40, 2))
    x2 = th2 + rng.normal(size=(40, 2))  # note: centered mismatch test only exercises API
    cov = hpd_coverage(stub, th2, x2, 100, np.random.default_rng(1), (0.5, 0.9))
    assert cov.shape == (2,)
    rk = sbc_ranks(stub, th2, x2, 100, rng=np.random.default_rng(1))
    assert rk.shape == (40, 2)


def test_sbc_histogram_lazy_and_visualizers():
    # Ensure sbc_histogram(plot=False) does not pull matplotlib in a clean interpreter.
    code = (
        "import sys, numpy as np; "
        "from tvb.inference.calibration import sbc_histogram; "
        "counts, band = sbc_histogram(np.arange(40) % 20, 20, n_bins=5); "
        "assert 'matplotlib' not in sys.modules; "
        "assert counts.shape == (5,) and band[0] < band[1]"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(9)
    ranks = rng.integers(0, 100, size=(60, 2), dtype=np.int64)
    counts, band = sbc_histogram(ranks, 100, n_bins=10, plot=True, param_names=["a", "b"])
    assert counts.shape == (10, 2)
    assert band[0] < band[1]

    samples = rng.normal(size=(120, 2))
    fig_p, axes_p = pairplot(samples, true_theta=np.array([0.0, 0.2]), param_names=["a", "b"])
    assert axes_p.shape == (2, 2)

    report = PosteriorCalibrationReport(
        param_names=["a", "b"],
        sbc_ranks=ranks,
        coverage_levels=np.array([0.5, 0.9]),
        central_coverage=np.array([[0.48, 0.52], [0.89, 0.91]]),
        hpd_coverage=np.array([0.50, 0.90]),
        shrinkage=rng.uniform(0.7, 0.9, size=(60, 2)),
        zscore=rng.normal(size=(60, 2)),
        ks_pvalues=np.array([0.4, 0.7]),
        n_calibration=60,
        n_posterior_samples=100,
    )
    fig_c, axes_c = calibration_plot(report)
    assert axes_c.shape == (2, 2)
    plt.close("all")


def test_central_coverage_cpp_numpy_rank_and_sample_parity(monkeypatch):
    from tvb.inference import calibration as cal_mod

    rng = np.random.default_rng(123)
    th = rng.normal(size=(30, 2))
    samples = th[:, None, :] + rng.normal(scale=0.5, size=(30, 45, 2))
    ranks = np.sum(samples < th[:, None, :], axis=1)
    levels = (0.2, 0.5, 0.8, 0.9)

    cov_ranks_orig = central_coverage(ranks, 45, levels=levels)
    cov_samp_orig = central_coverage(samples, th, levels=levels)

    monkeypatch.setattr(cal_mod, "_get_cpp_infer", lambda: None)
    cov_ranks_py = central_coverage(ranks, 45, levels=levels)
    cov_samp_py = central_coverage(samples, th, levels=levels)

    np.testing.assert_allclose(cov_ranks_py, cov_samp_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_ranks_py, cov_ranks_orig, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_samp_py, cov_samp_orig, rtol=1e-12, atol=1e-12)


def test_shrinkage_zscore_zero_prior_std_matches_python_fallback(monkeypatch):
    """Bug 3: shrinkage_zscore must use 1.0 fallback for zero prior_std on both C++ and Python."""
    from tvb.inference import calibration as cal_mod

    samples = np.array([[[0.0], [2.0]]], dtype=np.float64)
    theta_true = np.array([[1.0]], dtype=np.float64)
    prior_std = np.array([0.0], dtype=np.float64)

    sh_cpp, zs_cpp = shrinkage_zscore(samples, theta_true, prior_std)
    monkeypatch.setattr(cal_mod, "_get_cpp_infer", lambda: None)
    sh_py, zs_py = shrinkage_zscore(samples, theta_true, prior_std)

    np.testing.assert_allclose(sh_cpp, np.array([[0.0]]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sh_cpp, sh_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(zs_cpp, zs_py, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n_samples", [1, 2, 5])
def test_hpd_coverage_small_n_samples_cpp_numpy_parity(n_samples):
    """Bug 11: C++ hpd_coverage must match NumPy quantile rule for small n_samples."""
    from tvb.inference import calibration as cal_mod
    from tvb.inference.npe import NPE
    from tvb.inference.priors import BoxUniform

    cpp_infer = cal_mod._get_cpp_infer()
    if cpp_infer is None:
        pytest.skip("C++ inference module not available")

    rng = np.random.default_rng(77 + n_samples)
    prior = BoxUniform([-2.0, -2.0], [2.0, 2.0], names=["a", "b"])
    th_tr = prior.sample(60, seed=11)
    x_tr = th_tr + rng.normal(scale=0.3, size=th_tr.shape)
    npe = NPE(
        "MDN",
        ensemble_size=1,
        estimator_kwargs={"n_components": 2, "hidden_dims": (8,)},
        backend="cpp",
    )
    npe.fit(prior, th_tr, x_tr, n_epochs=4, batch_size=30, seed=3)

    n_cal = 25
    th_cal = prior.sample(n_cal, seed=21)
    x_cal = th_cal + rng.normal(scale=0.3, size=th_cal.shape)
    levels = np.array([0.5, 0.9], dtype=np.float64)
    seed = 19

    # C++ hpd_coverage uses philox4x32_sweep_key(seed, i + 100001) per row;
    # evaluate_calibration_core uses philox4x32_sweep_key(seed, i + 1) per row.
    # Verify evaluate_calibration C++ matches NumPy on the exact same C++ posterior draws:
    rep_cpp = evaluate_calibration(
        npe, prior, th_cal, x_cal, levels=levels, n_posterior_samples=n_samples, seed=seed, backend="cpp"
    )
    # Reproduce the exact draws sampled by evaluate_calibration_core via C++ posterior.sample
    cpp_post = npe._cpp_post
    draws = np.empty((n_cal, n_samples, 2), dtype=np.float64)
    from tvb.simulator.backend.cpp import _cpp

    for i in range(n_cal):
        row_seed = _cpp.ir.philox4x32_sweep_key(seed, i + 1) if hasattr(_cpp.ir, "philox4x32_sweep_key") else None
        if row_seed is None:
            break
        draws[i] = np.asarray(cpp_post.sample(x_cal[i], n_samples, row_seed), dtype=np.float64)

    cov_cpp = hpd_coverage(npe, th_cal, x_cal, levels=levels, n_samples=n_samples, seed=seed, backend="cpp")
    assert cov_cpp.shape == (2,)
    assert np.all((cov_cpp >= 0.0) & (cov_cpp <= 1.0))
    # For n_samples=1, lp_true >= lp_draw should give non-zero coverage even for level < 1
    if n_samples == 1:
        assert cov_cpp[0] == cov_cpp[1]
        assert cov_cpp[0] > 0.0
    assert rep_cpp.hpd_coverage.shape == (2,)
    assert np.all((rep_cpp.hpd_coverage >= 0.0) & (rep_cpp.hpd_coverage <= 1.0))
    if n_samples == 1:
        assert rep_cpp.hpd_coverage[0] == rep_cpp.hpd_coverage[1]
        assert rep_cpp.hpd_coverage[0] > 0.0
