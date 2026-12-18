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
End-to-end integration and mathematical-invariant tests for TVB Mosaic online
SBI: chunked Philox Monte Carlo bit-identity, zero raw-trace retention, 2D
density normalization quadrature, bimodal conditional recovery, active-subspace
ridge recovery, noise-override monotonicity, extended online features, and
``.npz`` / ``.h5`` persistence roundtrips.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse as sp, stats

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.inference import (
    NPE,
    BoxUniform,
    FeaturePipeline,
    Gamma,
    MAFEstimator,
    MDNEstimator,
    NSFEstimator,
    ProductPrior,
    active_subspace,
    evaluate_calibration,
    infer_posterior,
    sample_prior_predictive,
    sbi_train_online,
)
from tvb.simulator import coupling as classic_coupling, integrators, models, monitors, mosaic, noise
from tvb.simulator.simulator import Simulator as ClassicSimulator
from tvb.datatypes import equations, patterns


def _has_cpp_infer() -> bool:
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None) is not None and getattr(_cpp, "cde", None) is not None
    except Exception:
        return False


def _available_backends():
    return ["cpp", "numpy"] if _has_cpp_infer() else ["numpy"]


def _make_coupled_connectivity(n_nodes: int = 5) -> Connectivity:
    rng = np.random.default_rng(1234)
    w = rng.uniform(0.05, 0.95, size=(n_nodes, n_nodes))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    tl = rng.uniform(4.0, 16.0, size=(n_nodes, n_nodes))
    tl = 0.5 * (tl + tl.T)
    np.fill_diagonal(tl, 0.0)
    conn = Connectivity(
        number_of_regions=n_nodes,
        weights=w,
        tract_lengths=tl,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3)),
    )
    conn.configure()
    return conn


def _make_stochastic_jr_net() -> mosaic.NetworkSet:
    sn = mosaic.Subnetwork(
        name="jr",
        model=models.JansenRit(
            variables_of_interest=("y0", "y1", "y2"),
            p_min=np.array([0.22]),
            p_max=np.array([0.22]),
        ),
        nnodes=1,
        node_indices=np.array([0]),
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.05]))
        ),
        monitors=[mosaic.Recorder(monitor=monitors.TemporalAverage(period=2.0))],
    )
    net = mosaic.NetworkSet(subnets=[sn])
    net.configure()
    return net


# ---------------------------------------------------------------------------
# 1. Chunked Online MC Bit-Identity & Zero Raw-Trace Retention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", _available_backends())
def test_chunked_online_mc_bit_identity_and_zero_trace_retention(backend):
    net = _make_stochastic_jr_net()
    prior = BoxUniform([2.8, 18.0, 0.005], [4.0, 26.0, 0.1], names=["jr.A", "jr.B", "jr.nsig"])
    fp = FeaturePipeline(
        ["mean", "std", "rms", "zero_crossing", "spectrum_auc"],
        burn_in_ms=50.0,
    )

    bank_16 = sample_prior_predictive(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=64,
        chunk_size=16,
        seed=77,
        noise_seed=88,
        simulation_length=300.0,
        backend=backend,
    )
    bank_64 = sample_prior_predictive(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=64,
        chunk_size=64,
        seed=77,
        noise_seed=88,
        simulation_length=300.0,
        backend=backend,
    )

    assert isinstance(bank_16, SimulationBank)
    assert bank_16.n_sims == 64
    assert bank_16.n_valid == 64
    assert np.array_equal(bank_16.theta, bank_64.theta)
    assert np.array_equal(bank_16.features, bank_64.features)
    assert np.array_equal(bank_16.valid_mask, bank_64.valid_mask)

    # Verify zero retained raw time-series tensors inside SimulationBank
    for forbidden in ("traces", "tavg", "raw", "time_series", "merged_tavg", "ctavg"):
        assert not hasattr(bank_16, forbidden)
        assert forbidden not in bank_16.__dict__
    assert bank_16.features.ndim == 2
    assert bank_16.features.shape == (64, len(bank_16.feature_names))
    assert bank_16.features.shape[1] == 15  # 3 VOIs * 5 scalar features


# ---------------------------------------------------------------------------
# 2. 2D Numerical Quadrature Density Integral == 1.0 ± 0.02
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("kind", ["MDN", "MAF", "NSF"])
def test_2d_cde_density_quadrature_integrates_to_one(backend, kind):
    rng = np.random.default_rng(101)
    n = 256
    x = rng.normal(size=(n, 2))
    theta = np.column_stack(
        [
            0.6 * x[:, 0] + 0.35 * rng.normal(size=n),
            -0.5 * x[:, 1] + 0.35 * rng.normal(size=n),
        ]
    )
    x0 = np.array([0.4, -0.3])

    if kind == "MDN":
        est = MDNEstimator(2, 2, n_components=4, hidden_dims=(24, 24), backend=backend)
    elif kind == "MAF":
        est = MAFEstimator(2, 2, n_blocks=3, hidden_dims=(24, 24), context_units=12, backend=backend)
    else:
        est = NSFEstimator(
            2, 2, n_blocks=3, hidden_dims=(24, 24), context_units=12, n_bins=6, tail_bound=4.0, backend=backend
        )

    est.fit(theta, x, n_epochs=25, batch_size=64, learning_rate=3e-3, patience=10, seed=1)

    edges = np.linspace(-6.0, 6.0, 141)
    dx = edges[1] - edges[0]
    mids = 0.5 * (edges[:-1] + edges[1:])
    g1, g2 = np.meshgrid(mids, mids, indexing="ij")
    pts = np.column_stack([g1.ravel(), g2.ravel()])
    lp = est.log_prob(pts, np.broadcast_to(x0, (pts.shape[0], 2)))
    integral = float(np.sum(np.exp(lp)) * (dx * dx))
    assert abs(integral - 1.0) <= 0.02


@pytest.mark.parametrize("backend", _available_backends())
def test_2d_constrained_npe_density_quadrature_integrates_to_one(backend):
    rng = np.random.default_rng(202)
    prior = ProductPrior(
        [
            BoxUniform([-2.0], [2.0], names=["u_box"]),
            Gamma(3.0, 2.0, name="g_pos"),
        ]
    )
    theta = prior.sample(300, rng=rng)
    x = theta + 0.4 * rng.normal(size=(300, 2))
    x0 = np.array([0.2, 1.5])

    npe = NPE(
        "NSF",
        estimator_kwargs={"n_blocks": 3, "hidden_dims": (24, 24), "n_bins": 6},
        backend=backend,
    )
    npe.fit(prior, theta, x, n_epochs=25, batch_size=64, learning_rate=3e-3, patience=10, seed=2)

    u0_edges = np.linspace(-2.0, 2.0, 121)
    u1_edges = np.linspace(1e-4, 12.0, 161)
    du0 = u0_edges[1] - u0_edges[0]
    du1 = u1_edges[1] - u1_edges[0]
    g0, g1 = np.meshgrid(
        0.5 * (u0_edges[:-1] + u0_edges[1:]),
        0.5 * (u1_edges[:-1] + u1_edges[1:]),
        indexing="ij",
    )
    pts = np.column_stack([g0.ravel(), g1.ravel()])
    lp = npe.log_prob(pts, x0)
    integral = float(np.sum(np.exp(lp)) * (du0 * du1))
    assert abs(integral - 1.0) <= 0.02


# ---------------------------------------------------------------------------
# 3. Bimodal Conditional Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("kind", ["MDN", "NSF", "MAF"])
def test_bimodal_conditional_recovery(backend, kind):
    rng = np.random.default_rng(303)
    n_train = 1500
    x = rng.normal(0.0, 0.5, size=(n_train, 2))
    signs = rng.choice([-1.0, 1.0], size=n_train)
    # At x0 = [0, 0]: theta_0 | x0 ~ 0.5 N(-2.0, 0.25^2) + 0.5 N(+2.0, 0.25^2)
    # Non-zero x shifts mode center and separation.
    theta = np.column_stack(
        [
            0.4 * x[:, 0] + signs * (2.0 + 0.25 * x[:, 1]) + 0.25 * rng.normal(size=n_train),
            signs * 1.0 + 0.25 * rng.normal(size=n_train),
        ]
    )

    if kind == "MDN":
        est = MDNEstimator(2, 2, n_components=4, hidden_dims=(32, 32), backend=backend)
    elif kind == "NSF":
        est = NSFEstimator(
            2, 2, n_blocks=3, hidden_dims=(32, 32), n_bins=8, tail_bound=5.0, backend=backend
        )
    else:
        est = MAFEstimator(
            2, 2, n_blocks=6, hidden_dims=(32, 32), context_units=16, backend=backend
        )

    est.fit(theta, x, n_epochs=80, batch_size=128, learning_rate=3e-3, patience=15, seed=3)

    x0 = np.array([0.0, 0.0])
    s0 = est.sample(x0, n_samples=2000, seed=5)
    frac_neg = float(np.mean(s0[:, 0] < -1.0))
    frac_pos = float(np.mean(s0[:, 0] > 1.0))
    assert min(frac_neg, frac_pos) > 0.25

    # Verify conditioning on shifted x shifts mode location
    x1 = np.array([2.0, 1.0])
    s1 = est.sample(x1, n_samples=2000, seed=6)
    pos0 = s0[s0[:, 0] > 0.0, 0]
    pos1 = s1[s1[:, 0] > 0.0, 0]
    assert pos1.size > 100 and pos0.size > 100
    assert float(np.mean(pos1)) > float(np.mean(pos0)) + 0.4


# ---------------------------------------------------------------------------
# 4. Active-Subspace Ridge Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", _available_backends())
def test_active_subspace_ridge_recovery(backend):
    rng = np.random.default_rng(404)
    prior = BoxUniform([-3.0, -3.0], [3.0, 3.0], names=["theta1", "theta2"])
    theta = prior.sample(1500, rng=rng)
    y = (theta[:, 0] + theta[:, 1])[:, None] + 0.05 * rng.normal(size=(1500, 1))

    npe = NPE(
        "MAF",
        estimator_kwargs={"n_blocks": 4, "hidden_dims": (32, 32), "context_units": 0},
        backend=backend,
    )
    npe.fit(prior, theta, y, n_epochs=100, batch_size=128, learning_rate=3e-3, patience=15, seed=7)

    evals, evecs = active_subspace(npe, np.array([0.4]), n_samples=512, seed=9, backend=backend)
    v_true = np.array([1.0, 1.0]) / np.sqrt(2.0)
    cos_sim = abs(float(np.dot(evecs[:, 0], v_true)))
    assert cos_sim > 0.98
    assert evals[0] > 5.0 * evals[1]


# ---------------------------------------------------------------------------
# 5. Noise-Override Online SBI Sweep (nsig + obsnoise_scale)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_noise_override_online_sbi_sweep_monotonicity():
    sn = mosaic.Subnetwork(
        name="osc",
        model=models.Linear(gamma=np.array([-0.5])),
        nnodes=2,
        node_indices=np.array([0, 1]),
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.01]))
        ),
    )
    net = mosaic.NetworkSet(subnets=[sn]).configure()
    tavg_mon = monitors.TemporalAverage(period=1.0)
    proj_mon = monitors.Projection(
        period=1.0, obsnoise=noise.Additive(nsig=np.array([0.2]))
    )
    proj_mon.gain = np.eye(2, dtype=np.float32)

    fp = FeaturePipeline(
        {"TemporalAverage": ["var", "average_power"], "Projection": ["var", "average_power"]},
        spatial_reduction="mean",
    )
    prior = BoxUniform(
        [0.002, 0.0],
        [0.08, 2.0],
        names=["osc.nsig", "Projection.obsnoise_scale"],
    )
    bank = sample_prior_predictive(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=96,
        chunk_size=32,
        seed=55,
        noise_seed=66,
        simulation_length=300.0,
        monitors=[tavg_mon, proj_mon],
        backend="cpp",
    )

    assert bank.n_valid == 96
    tavg_var = bank.features[:, 0]
    tavg_pow = bank.features[:, 1]
    proj_var = bank.features[:, 2]
    proj_pow = bank.features[:, 3]

    # Dynamical noise drives neural variance/power monotonically
    assert stats.spearmanr(bank.theta[:, 0], tavg_var).statistic > 0.90
    assert stats.spearmanr(bank.theta[:, 0], tavg_pow).statistic > 0.90
    # Observation noise scale adds variance/power monotonically on Projection monitor
    assert stats.spearmanr(bank.theta[:, 1], proj_var).statistic > 0.85
    assert stats.spearmanr(bank.theta[:, 1], proj_var - tavg_var).statistic > 0.95
    assert np.all(proj_pow >= tavg_pow - 1e-3)


# ---------------------------------------------------------------------------
# 6. Extended Online SBI Features (windows, burn_in, peaks, FC/FC-SC, FCD, Kuramoto)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_extended_online_sbi_features_coupled_mosaic():
    conn = _make_coupled_connectivity(4)
    sc_tril = conn.weights[np.tril_indices(4, -1)]

    sn = mosaic.Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(),
        nnodes=4,
        node_indices=np.arange(4),
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.02]))
        ),
        monitors=[mosaic.Recorder(monitor=monitors.TemporalAverage(period=1.0))],
    )
    net = mosaic.NetworkSet.from_connectivity(
        conn, [sn], intra_coupling=mosaic.Linear(a=np.array([0.15]))
    )

    fp = FeaturePipeline(
        ["n_peaks", "fc_tril", "fc_summary", "fc_sc_corr", "fcd_summary", "kuramoto_sync"],
        burn_in_ms=20.0,
        windows_ms=[(20.0, 120.0), (120.0, 220.0)],
        peak_threshold=0.0,
        peak_min_distance_ms=5.0,
        sc_tril=sc_tril,
        fcd_win_samples=15,
        fcd_step_samples=3,
    )
    prior = BoxUniform([-0.4, 0.05], [0.4, 0.3], names=["ctx.a", "ctx.intra.a"])
    bank = sample_prior_predictive(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=16,
        chunk_size=8,
        seed=19,
        noise_seed=29,
        simulation_length=220.0,
        backend="cpp",
    )

    assert bank.n_valid == 16
    # 2 windows * (4 n_peaks + 6 fc_tril + 5 fc_summary + 1 fc_sc_corr + 5 fcd_summary + 2 kuramoto_sync) = 46
    assert bank.features.shape == (16, 46)
    assert np.all(np.isfinite(bank.features))
    # Verify fc_sc_corr is in [-1, 1] and kuramoto mean_R is in [0, 1]
    fc_sc_idx = [i for i, name in enumerate(bank.feature_names) if "fc_sc_corr" in name]
    kura_idx = [i for i, name in enumerate(bank.feature_names) if "kuramoto_sync" in name]
    assert len(fc_sc_idx) == 2
    assert len(kura_idx) == 4
    assert np.all(np.abs(bank.features[:, fc_sc_idx]) <= 1.0 + 1e-5)
    assert np.all((bank.features[:, kura_idx[::2]] >= -1e-5) & (bank.features[:, kura_idx[::2]] <= 1.0 + 1e-5))


# ---------------------------------------------------------------------------
# 7. End-to-End Mosaic Whole Pipeline (.npz + .h5 roundtrip, infer, calibrate)
# ---------------------------------------------------------------------------


def _assert_end_to_end_pipeline(net, prior, fp, sim_len, tmp_path, tag):
    bk = "cpp" if _has_cpp_infer() else "numpy"
    post_dt, bank = sbi_train_online(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=180,
        chunk_size=60,
        estimator="NSF",
        ensemble_size=1,
        estimator_kwargs={"n_blocks": 3, "hidden_dims": (24, 24), "n_bins": 6},
        train_kwargs={"n_epochs": 30, "batch_size": 45, "learning_rate": 3e-3, "patience": 8},
        seed=42,
        noise_seed=1337,
        simulation_length=sim_len,
        backend=bk,
        return_bank=True,
    )
    assert isinstance(post_dt, AmortizedPosterior)
    assert bank.n_valid >= 160

    cal_bank = sample_prior_predictive(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=40,
        chunk_size=20,
        seed=901,
        noise_seed=902,
        simulation_length=sim_len,
        backend=bk,
    )

    npe_orig = NPE.from_datatype(post_dt, backend=bk)
    x_obs = cal_bank.features[0]
    th_eval = cal_bank.theta[:8]
    lp_orig = npe_orig.log_prob(th_eval, x_obs)

    from tvb.basic import readers
    from tvb.datatypes.inference import _try_neocom_h5

    has_h5 = readers.H5PY_SUPPORT or all(x is not None for x in _try_neocom_h5(AmortizedPosterior))
    exts = (".npz", ".h5") if has_h5 else (".npz",)
    for ext in exts:
        fpath = tmp_path / f"posterior_{tag}{ext}"
        post_dt.save(fpath)
        loaded = AmortizedPosterior.from_file(fpath)
        assert loaded.estimator_kind == post_dt.estimator_kind
        assert list(loaded.param_names) == list(post_dt.param_names)
        assert list(loaded.feature_names) == list(post_dt.feature_names)

        npe_loaded = NPE.from_datatype(loaded, backend=bk)
        lp_loaded = npe_loaded.log_prob(th_eval, x_obs)
        np.testing.assert_allclose(lp_loaded, lp_orig, rtol=1e-6, atol=1e-6)

        res = infer_posterior(loaded, x_obs, n_samples=250, seed=5, backend=bk)
        assert isinstance(res, PosteriorResult)
        assert res.samples.shape == (250, prior.dim)
        assert res.posterior_mean.shape == (prior.dim,)
        assert res.active_eigenvalues.shape == (prior.dim,)
        assert res.active_eigenvectors.shape == (prior.dim, prior.dim)
        assert np.all(np.isfinite(res.samples))
        assert np.all(np.isfinite(res.log_prob))
        assert np.all(prior.in_support(res.samples))

        report = evaluate_calibration(
            loaded,
            prior,
            cal_bank.theta,
            cal_bank.features,
            n_posterior_samples=80,
            levels=(0.5, 0.9),
            seed=11,
            backend=bk,
        )
        assert isinstance(report, PosteriorCalibrationReport)
        assert report.sbc_ranks.shape == (cal_bank.n_valid, prior.dim)
        assert report.central_coverage.shape == (2, prior.dim)
        assert report.hpd_coverage.shape == (2,)
        assert report.ks_pvalues.shape == (prior.dim,)
        assert np.all(np.isfinite(report.central_coverage))
        assert np.all(np.isfinite(report.hpd_coverage))
        assert np.all((report.hpd_coverage >= 0.0) & (report.hpd_coverage <= 1.0))
        assert report.hpd_coverage[1] > 0.55
        assert np.all((report.ks_pvalues >= 0.0) & (report.ks_pvalues <= 1.0))


def test_end_to_end_mosaic_jr_and_coupled_network_set(tmp_path):
    # 1. Single-region Mosaic Jansen-Rit
    net_jr = _make_stochastic_jr_net()
    prior_jr = BoxUniform([2.8, 18.0], [4.2, 28.0], names=["jr.A", "jr.B"])
    fp_jr = FeaturePipeline(
        ["mean", "std", "rms", "zero_crossing", "spectrum_auc"],
        burn_in_ms=100.0,
    )
    _assert_end_to_end_pipeline(net_jr, prior_jr, fp_jr, 500.0, tmp_path, "jr")

    # 2. Multi-node coupled NetworkSet.from_connectivity (5 nodes)
    conn5 = _make_coupled_connectivity(5)
    sc_tril = conn5.weights[np.tril_indices(5, -1)]
    sn5 = mosaic.Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(),
        nnodes=5,
        node_indices=np.arange(5),
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.02]))
        ),
        monitors=[mosaic.Recorder(monitor=monitors.TemporalAverage(period=2.0))],
    )
    net5 = mosaic.NetworkSet.from_connectivity(
        conn5, [sn5], intra_coupling=mosaic.Linear(a=np.array([0.15]))
    )
    prior5 = BoxUniform(
        [-0.5, 0.05, 0.2],
        [0.2, 0.35, 1.5],
        names=["ctx.a", "ctx.intra.a", "ctx.noise_scale"],
    )
    fp5 = FeaturePipeline(
        ["mean", "std", "fc_summary", "fc_sc_corr", "kuramoto_sync"],
        burn_in_ms=40.0,
        sc_tril=sc_tril,
    )
    _assert_end_to_end_pipeline(net5, prior5, fp5, 300.0, tmp_path, "coupled5")


def _make_evoked_montbrio_net(nsig_val: float = 0.0, stim_amp: float = 2.0):
    conn_stim = _make_coupled_connectivity(2)
    stim_eq = equations.PulseTrain()
    stim_eq.parameters["onset"] = 10.0
    stim_eq.parameters["T"] = 100.0
    stim_eq.parameters["tau"] = 8.0
    stim_eq.parameters["amp"] = stim_amp

    stim_pat = patterns.StimuliRegion(
        temporal=stim_eq,
        connectivity=conn_stim,
        weight=np.array([1.0, 0.9]),
    )
    sn = mosaic.Subnetwork(
        name="mpr",
        model=models.MontbrioPazoRoxin(
            eta=np.array([-5.0]),
            J=np.array([15.0]),
            cr=np.array([1.0]),
            cv=np.array([1.0]),
        ),
        nnodes=2,
        node_indices=np.arange(2),
        scheme=integrators.HeunStochastic(
            dt=0.05, noise=noise.Additive(nsig=np.array([nsig_val]))
        ),
    )
    sn.stimuli = [
        mosaic.Stim(
            stimulus=stim_pat,
            target=sn,
            target_cvar=np.array([1]),
            projection_scale=1.0,
        )
    ]
    net = mosaic.NetworkSet(subnets=[sn]).configure()
    return net


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_online_1row_vs_offline_transform_parity_multi_voi_windows_multimon():
    # 1. Multi-VOI ([1, 0]) + windows_ms + first_peak_time parity on Montbrio evoked
    net = _make_evoked_montbrio_net(nsig_val=0.0, stim_amp=3.0)
    mon_ta = monitors.TemporalAverage(period=0.2)  # 5000 Hz
    prior_mpr = BoxUniform([-5.5], [-4.5], names=["mpr.eta"])

    fp_multi = FeaturePipeline(
        ["mean", "std", "n_peaks", "first_peak_time"],
        voi_indices=[1, 0],
        windows_ms=[(10.0, 38.0)],
        peak_threshold=-1.0,
        peak_min_distance_ms=1.0,
    )
    bank_on = sample_prior_predictive(
        net,
        prior_mpr,
        feature_pipeline=fp_multi,
        n_sims=1,
        seed=0,
        noise_seed=1,
        simulation_length=40.0,
        monitors=[mon_ta],
        backend="cpp",
    )
    eta_val = float(bank_on.theta[0, 0])
    net_exact = _make_evoked_montbrio_net(nsig_val=0.0, stim_amp=3.0)
    net_exact.subnets[0].model.eta = np.array([eta_val], dtype=np.float64)
    sim = mosaic.Simulator(
        nets=net_exact, monitors=[mon_ta], simulation_length=40.0, backend="cpp"
    )
    sim.configure()
    ((t_obs, y_obs),) = sim.run(
        initial_conditions=[np.zeros((2, 2, 1), dtype=np.float32)],
        random_state=1,
    )
    x_off = fp_multi.transform((t_obs, y_obs))
    np.testing.assert_allclose(bank_on.features, x_off, rtol=1e-4, atol=1e-4)

    # 2. Single-VOI ([0]) + stft_tokens parity
    fp_tok = FeaturePipeline(
        ["stft_tokens"],
        voi_indices=[0],
        stft_win_samples=32,
        stft_hop_samples=16,
        stft_f_max_hz=150.0,
        spatial_reduction="mean",
    )
    bank_tok = sample_prior_predictive(
        net,
        prior_mpr,
        feature_pipeline=fp_tok,
        n_sims=1,
        seed=0,
        noise_seed=1,
        simulation_length=40.0,
        monitors=[mon_ta],
        backend="cpp",
    )
    assert float(bank_tok.theta[0, 0]) == eta_val
    tok_off = fp_tok.transform((t_obs, y_obs))
    np.testing.assert_allclose(bank_tok.features, tok_off, rtol=1e-4, atol=1e-4)

    # 3. Multi-monitor burn_in_ms > 0 parity (TemporalAverage 100 Hz + Bold 5 Hz, no explicit fs)
    conn = _make_coupled_connectivity(2)
    sn_osc = mosaic.Subnetwork(
        name="r",
        model=models.Generic2dOscillator(),
        nnodes=2,
        scheme=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.0]))),
        projections=[
            mosaic.IntraProjection(
                weights=sp.csr_matrix(conn.weights),
                lengths=sp.csr_matrix(conn.tract_lengths),
                dt=0.5,
                cv=3.0,
                cfun=mosaic.Linear(a=np.array([0.15])),
                source_cvar=np.array([0]),
                target_cvar=np.array([0]),
            )
        ],
    )
    net_osc = mosaic.NetworkSet(subnets=[sn_osc]).configure()
    m1 = monitors.TemporalAverage(period=10.0)
    m2 = monitors.Bold(period=200.0)

    fp_mm = FeaturePipeline(
        {"TemporalAverage": ["mean", "spectrum_auc"], "Bold": ["mean", "std"]},
        burn_in_ms=400.0,
    )
    prior_osc = BoxUniform([-0.3], [0.1], names=["r.a"])
    bank_mm = sample_prior_predictive(
        net_osc,
        prior_osc,
        feature_pipeline=fp_mm,
        n_sims=1,
        seed=0,
        noise_seed=3,
        simulation_length=2000.0,
        monitors=[m1, m2],
        backend="cpp",
    )
    net_osc.subnets[0].model.a = np.array([float(bank_mm.theta[0, 0])], dtype=np.float64)
    sim_mm = mosaic.Simulator(
        nets=net_osc, monitors=[m1, m2], simulation_length=2000.0, backend="cpp"
    )
    sim_mm.configure()
    (t1, y1), (t2, y2) = sim_mm.run(
        initial_conditions=[np.zeros((2, 2, 1), dtype=np.float32)],
        random_state=3,
    )
    x_mm_off = fp_mm.transform({"TemporalAverage": (t1, y1), "Bold": (t2, y2)})
    np.testing.assert_allclose(bank_mm.features, x_mm_off, rtol=1e-4, atol=1e-4)


def test_cpp_vs_python_override_parity_and_multirate():
    from tvb.inference.npe import _apply_classic_overrides, _apply_mosaic_overrides

    # 1. Mosaic stim.0.scale exact C++ vs Python parity
    net_det = _make_evoked_montbrio_net(nsig_val=0.0, stim_amp=2.0)
    mon_ta = monitors.TemporalAverage(period=0.5)
    prior_stim = BoxUniform([2.5 - 1e-6], [2.5 + 1e-6], names=["mpr.stim.0.scale"])
    fp_stim = FeaturePipeline(["mean", "max", "std"], voi_indices=[1])

    # Check _apply_mosaic_overrides modifies projection_scale cleanly
    import copy

    net_probe = copy.deepcopy(net_det)
    _apply_mosaic_overrides(net_probe, ["mpr.stim.0.scale"], np.array([2.5]))
    assert pytest.approx(net_probe.subnets[0].stimuli[0].projection_scale) == 2.5

    bank_py = sample_prior_predictive(
        net_det,
        prior_stim,
        feature_pipeline=fp_stim,
        n_sims=1,
        seed=1,
        noise_seed=2,
        simulation_length=35.0,
        monitors=[mon_ta],
        backend="numpy",
    )
    if _has_cpp_infer():
        bank_cpp = sample_prior_predictive(
            net_det,
            prior_stim,
            feature_pipeline=fp_stim,
            n_sims=1,
            seed=1,
            noise_seed=2,
            simulation_length=35.0,
            monitors=[mon_ta],
            backend="cpp",
        )
        np.testing.assert_allclose(bank_cpp.features, bank_py.features, rtol=1e-4, atol=1e-4)

    # 2. Mosaic noise_scale and obsnoise_scale quadratic diffusion semantics + Python/C++ scaling
    net_noise = _make_evoked_montbrio_net(nsig_val=0.01, stim_amp=0.0)
    mon_obs = monitors.Projection(
        period=0.5,
        variables_of_interest=np.array([1]),
        obsnoise=noise.Additive(nsig=np.array([0.02])),
    )
    mon_obs.gain = np.eye(2, dtype=np.float64)
    net_p2 = copy.deepcopy(net_noise)
    mon_p2 = copy.deepcopy(mon_obs)
    _apply_mosaic_overrides(
        net_p2,
        ["mpr.noise_scale", "Projection.obsnoise_scale"],
        np.array([3.0, 4.0]),
        monitors=[mon_p2],
    )
    np.testing.assert_allclose(net_p2.subnets[0].scheme.noise.nsig, [0.01 * 9.0])
    np.testing.assert_allclose(mon_p2.obsnoise.nsig, [0.02 * 16.0])

    # Check zero obsnoise_scale gives exact deterministic C++ vs Python match
    net_zero_n = _make_evoked_montbrio_net(nsig_val=0.0, stim_amp=1.0)
    prior_obs0 = BoxUniform([-1e-6], [1e-6], names=["Projection.obsnoise_scale"])
    fp_eeg = FeaturePipeline(["mean", "max", "std"])
    b_obs0_py = sample_prior_predictive(
        net_zero_n,
        prior_obs0,
        feature_pipeline=fp_eeg,
        n_sims=1,
        seed=0,
        noise_seed=1,
        simulation_length=30.0,
        monitors=[mon_obs],
        backend="numpy",
    )
    if _has_cpp_infer():
        b_obs0_cpp = sample_prior_predictive(
            net_zero_n,
            prior_obs0,
            feature_pipeline=fp_eeg,
            n_sims=1,
            seed=0,
            noise_seed=1,
            simulation_length=30.0,
            monitors=[mon_obs],
            backend="cpp",
        )
        np.testing.assert_allclose(b_obs0_cpp.features, b_obs0_py.features, rtol=1e-4, atol=1e-4)

    # Empirical noise std scales ~4x when noise_scale=4.0 vs 1.0 in BOTH backends
    sn_lin = mosaic.Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-1.0])),
        nnodes=1,
        scheme=integrators.HeunStochastic(dt=0.25, noise=noise.Additive(nsig=np.array([0.05]))),
    )
    net_lin = mosaic.NetworkSet(subnets=[sn_lin]).configure()
    for bk in _available_backends():
        b_s1 = sample_prior_predictive(
            net_lin,
            BoxUniform([1.0 - 1e-5], [1.0 + 1e-5], names=["lin.noise_scale"]),
            feature_pipeline=FeaturePipeline(["std"]),
            n_sims=4,
            seed=10,
            noise_seed=20,
            simulation_length=250.0,
            monitors=[monitors.TemporalAverage(period=0.5)],
            backend=bk,
        )
        b_s4 = sample_prior_predictive(
            net_lin,
            BoxUniform([4.0 - 1e-5], [4.0 + 1e-5], names=["lin.noise_scale"]),
            feature_pipeline=FeaturePipeline(["std"]),
            n_sims=4,
            seed=10,
            noise_seed=20,
            simulation_length=250.0,
            monitors=[monitors.TemporalAverage(period=0.5)],
            backend=bk,
        )
        ratio_std = float(np.mean(b_s4.features) / np.mean(b_s1.features))
        assert 2.5 < ratio_std < 6.0, f"{bk} noise_scale std ratio expected ~4, got {ratio_std}"

    # 3. Multi-rate BOLD (5 Hz) + TemporalAverage (100 Hz) C++ vs Python parity without explicit fs
    sn_det = mosaic.Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-0.15])),
        nnodes=2,
        scheme=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.0]))),
    )
    net_mr = mosaic.NetworkSet(subnets=[sn_det]).configure()
    m_ta = monitors.TemporalAverage(period=10.0)
    m_bold = monitors.Bold(period=200.0)
    fp_mr = FeaturePipeline({"TemporalAverage": ["spectrum_auc", "mean"], "Bold": ["spectrum_auc", "mean"]})
    b_mr_py = sample_prior_predictive(
        net_mr,
        BoxUniform([-0.2 - 1e-6], [-0.2 + 1e-6], names=["lin.gamma"]),
        feature_pipeline=fp_mr,
        n_sims=1,
        seed=5,
        noise_seed=6,
        simulation_length=2000.0,
        monitors=[m_ta, m_bold],
        backend="numpy",
    )
    if _has_cpp_infer():
        b_mr_cpp = sample_prior_predictive(
            net_mr,
            BoxUniform([-0.2 - 1e-6], [-0.2 + 1e-6], names=["lin.gamma"]),
            feature_pipeline=fp_mr,
            n_sims=1,
            seed=5,
            noise_seed=6,
            simulation_length=2000.0,
            monitors=[m_ta, m_bold],
            backend="cpp",
        )
        np.testing.assert_allclose(b_mr_cpp.features, b_mr_py.features, rtol=1e-4, atol=1e-4)

    # 4. Classic _apply_classic_overrides for stim.scale, noise_scale, obsnoise_scale
    from tvb.datatypes import projections, region_mapping, sensors

    conn_c = _make_coupled_connectivity(2)
    conn_c.cortical = np.array([True, True])
    conn_c.orientations = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    stim_eq_c = equations.PulseTrain()
    stim_eq_c.parameters["onset"] = 1.0
    stim_eq_c.parameters["T"] = 20.0
    stim_eq_c.parameters["tau"] = 5.0
    stim_eq_c.parameters["amp"] = 1.0
    stim_c = patterns.StimuliRegion(
        temporal=stim_eq_c,
        connectivity=conn_c,
        weight=np.array([1.0, 0.5]),
    )
    sens_c = sensors.SensorsEEG(
        labels=np.array(["E0", "E1"]),
        locations=np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]]),
    )
    proj_c = projections.ProjectionSurfaceEEG(sensors=sens_c, projection_data=np.eye(2))
    mon_c_eeg = monitors.EEG(
        period=1.0,
        variables_of_interest=np.array([0]),
        sensors=sens_c,
        projection=proj_c,
        region_mapping=region_mapping.RegionMapping(array_data=np.arange(2, dtype=int), connectivity=conn_c),
        obsnoise=noise.Additive(nsig=np.array([0.02])),
    )
    csim = ClassicSimulator(
        connectivity=conn_c,
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=classic_coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.01]))),
        monitors=(mon_c_eeg,),
        stimulus=stim_c,
        simulation_length=10.0,
    ).configure()
    _apply_classic_overrides(
        csim,
        ["noise_scale", "stim.scale", "EEG.obsnoise_scale"],
        np.array([3.0, 2.5, 4.0]),
    )
    np.testing.assert_allclose(csim.integrator.noise.nsig, 0.01 * 9.0)
    np.testing.assert_allclose(csim.stimulus.weight, np.array([2.5, 1.25]))
    np.testing.assert_allclose(csim.monitors[0].obsnoise.nsig, [0.02 * 16.0])


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_cpp_run_monte_carlo_noncontiguous_and_callback_exceptions():
    from tvb.inference.features_pipeline import compile_simulator_for_mc
    from tvb.simulator.backend.cpp import _cpp

    net = _make_evoked_montbrio_net(nsig_val=0.0, stim_amp=1.0)
    fp = FeaturePipeline(["mean"])
    prior = BoxUniform([-5.5], [-4.5], names=["mpr.eta"])
    cnet, ovs, mcf, scfg = compile_simulator_for_mc(net, ["mpr.eta"], fp, simulation_length=10.0)
    cpp_prior = prior.to_cpp()

    # Non-contiguous Fortran-ordered float32 initial_states (shape (2, 2, 1))
    init_contig = np.linspace(-0.2, 0.2, 2 * 2 * 1, dtype=np.float32).reshape(2, 2, 1)
    init_noncontig = np.asfortranarray(init_contig)
    assert not init_noncontig.flags["C_CONTIGUOUS"]

    cfg_nc = _cpp.infer.MonteCarloConfig(
        n_sims=2,
        chunk_size=1,
        n_steps=scfg["n_steps"],
        master_seed=1,
        noise_seed=2,
        initial_states=[init_noncontig],
    )
    cfg_c = _cpp.infer.MonteCarloConfig(
        n_sims=2,
        chunk_size=1,
        n_steps=scfg["n_steps"],
        master_seed=1,
        noise_seed=2,
        initial_states=[np.ascontiguousarray(init_noncontig, dtype=np.float32)],
    )
    r_nc = _cpp.infer.run_monte_carlo(cnet, scfg["monitor_plan"], cpp_prior, ovs, mcf, cfg_nc)
    r_c = _cpp.infer.run_monte_carlo(cnet, scfg["monitor_plan"], cpp_prior, ovs, mcf, cfg_c)
    np.testing.assert_array_equal(r_nc.features, r_c.features)

    # Propagate KeyboardInterrupt and RuntimeError raised inside chunk_cb
    def _raise_kbd(ci, th, ft, val):
        raise KeyboardInterrupt("stop cleanly")

    def _raise_rt(ci, th, ft, val):
        raise RuntimeError("boom in cb")

    with pytest.raises(KeyboardInterrupt, match="stop cleanly"):
        _cpp.infer.run_monte_carlo(
            cnet, scfg["monitor_plan"], cpp_prior, ovs, mcf, cfg_c, chunk_cb=_raise_kbd
        )
    with pytest.raises(RuntimeError, match="boom in cb"):
        _cpp.infer.run_monte_carlo(
            cnet, scfg["monitor_plan"], cpp_prior, ovs, mcf, cfg_c, chunk_cb=_raise_rt
        )
