# -*- coding: utf-8 -*-
"""Convergence & alignment tests across tvb.simulator.fit, tvb.inference, and C++ IR."""

import json

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.stats as sp_stats

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    Gamma,
    LogNormal,
    Normal,
    ProductPrior,
    TruncatedNormal,
    available_inference_params,
    compile_simulator_for_mc,
    sample_prior_predictive,
)
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator as classic_sim

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
from tvb.simulator.backend.cpp import features as feat_mod
from tvb.simulator.backend.cpp.ir_adapters import lower_mosaic_network
from tvb.simulator.backend.feature_schema import (
    DEFAULT_FC_SHRINKAGE,
    canonicalize_feature_name,
    infer_fs_hz_from_times_ms,
    normalize_feature_options,
    resolve_welch_window,
    validate_feature_options,
)
from tvb.simulator.backend.params_catalog import ParamsCatalog
from tvb.simulator.fit import (
    FeatureTarget,
    FitParameter,
    FitProblem,
    InferencePrior,
    Log,
    ScipyOptimizer,
    SigmoidBox,
    Softplus,
    coerce_fit_priors,
    fit_params_from_prior,
)
from tvb.simulator.fit.inference_bridge import _invert_prior_transform_1d
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
)
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.models import ModelsEnum


def _fd_grad(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x0 = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x0)
    flat = x0.ravel()
    g_flat = g.ravel()
    for i in range(flat.size):
        xp = flat.copy()
        xm = flat.copy()
        xp[i] += eps
        xm[i] -= eps
        g_flat[i] = (fn(xp.reshape(x0.shape)) - fn(xm.reshape(x0.shape))) / (2.0 * eps)
    return g


def _make_oscillatory_4d(
    T: int = 240, N: int = 4, fs: float = 250.0, seed: int = 11, n_voi: int = 1
):
    rng = np.random.default_rng(seed)
    t_ms = np.arange(T, dtype=np.float64) * (1000.0 / fs)
    t_s = t_ms * 1e-3
    sig = np.empty((T, n_voi, N, 1), dtype=np.float64)
    freqs = [7.5, 11.0, 15.5, 9.0, 13.0]
    offsets = [3.2, -1.5, 2.0, 4.1, -0.7]
    for v in range(n_voi):
        for i in range(N):
            sig[:, v, i, 0] = (
                offsets[(i + v) % len(offsets)]
                + (1.3 + 0.25 * v)
                * np.sin(2.0 * np.pi * freqs[(i + v) % len(freqs)] * t_s + 0.3 * i + 0.5 * v)
                + 0.4 * np.cos(2.0 * np.pi * freqs[(i + v + 1) % len(freqs)] * t_s)
                + 0.08 * rng.standard_normal(T)
            )
    return t_ms, sig


def _build_rww_network(
    *,
    dt: float = 0.5,
    n_nodes: int = 3,
    cv: float = 5.0,
    coupling_a: float = 0.35,
    I_o: float = 0.33,
):
    m = ModelsEnum("ReducedWongWang").get_class()()
    m.I_o = np.array([float(I_o)])
    m.configure()
    weights = np.array(
        [[0.0, 0.4, 0.2], [0.3, 0.0, 0.35], [0.15, 0.25, 0.0]], dtype=np.float64
    )[:n_nodes, :n_nodes]
    lengths = np.where(weights > 0.0, 12.0, 0.0)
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
        node_indices=np.arange(n_nodes, dtype=np.int64),
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


def _build_two_subnet_multi_proj_network(*, dt: float = 0.5, cv: float = 4.0):
    """Build a 2-subnetwork Mosaic NetworkSet with intra- and inter-projections."""
    m_a = models.Generic2dOscillator(tau=np.array([1.0]), a=np.array([0.15]), I=np.array([0.5]))
    m_a.configure()
    m_b = models.Generic2dOscillator(tau=np.array([1.2]), a=np.array([-0.1]), I=np.array([0.2]))
    m_b.configure()

    w_intra = sp.csr_matrix(np.array([[0.0, 0.5], [0.4, 0.0]], dtype=np.float64))
    l_intra = sp.csr_matrix(np.array([[0.0, 16.0], [16.0, 0.0]], dtype=np.float64))
    proj_a = IntraProjection(
        weights=w_intra,
        lengths=l_intra,
        cv=float(cv),
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([0.15])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    proj_b = IntraProjection(
        weights=w_intra.copy(),
        lengths=sp.csr_matrix(np.array([[0.0, 20.0], [20.0, 0.0]], dtype=np.float64)),
        cv=float(cv),
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([0.12])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )

    sn_a = Subnetwork(
        name="sub_a",
        model=m_a,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=2,
        node_indices=np.array([0, 1], dtype=np.int64),
        projections=[proj_a],
    )
    sn_b = Subnetwork(
        name="sub_b",
        model=m_b,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=2,
        node_indices=np.array([2, 3], dtype=np.int64),
        projections=[proj_b],
    )

    w_inter = sp.csr_matrix(np.array([[0.35, 0.25], [0.2, 0.4]], dtype=np.float64))
    l_inter_ab = sp.csr_matrix(np.array([[24.0, 28.0], [22.0, 26.0]], dtype=np.float64))
    l_inter_ba = sp.csr_matrix(np.array([[18.0, 24.0], [20.0, 22.0]], dtype=np.float64))

    inter_ab = InterProjection(
        source=sn_a,
        target=sn_b,
        source_cvar=np.array([0], dtype=np.int64),
        target_cvar=np.array([0], dtype=np.int64),
        weights=w_inter,
        lengths=l_inter_ab,
        cv=float(cv),
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([0.18])),
    )
    inter_ba = InterProjection(
        source=sn_b,
        target=sn_a,
        source_cvar=np.array([0], dtype=np.int64),
        target_cvar=np.array([0], dtype=np.int64),
        weights=w_inter.copy(),
        lengths=l_inter_ba,
        cv=float(cv),
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([0.16])),
    )
    return NetworkSet(subnets=[sn_a, sn_b], projections=[inter_ab, inter_ba]).configure()


def _make_classic_simulator(
    n_nodes: int = 3,
    speed: float = 5.0,
    *,
    zero_delays: bool = False,
    stochastic: bool = False,
    with_stimulus: bool = False,
):
    rng = np.random.default_rng(123)
    W = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
    if zero_delays:
        L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    else:
        L = np.full((n_nodes, n_nodes), 20.0) - np.eye(n_nodes) * 20.0
    conn = Connectivity(
        weights=W,
        tract_lengths=L,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=rng.normal(size=(n_nodes, 3)),
        speed=np.array([float(speed)]),
    )
    conn.configure()
    if stochastic:
        integ = integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([1e-3]))
        )
    else:
        integ = integrators.HeunDeterministic(dt=0.5)
    stim = None
    if with_stimulus:
        stim = patterns.StimuliRegion(
            temporal=equations.PulseTrain(
                parameters={"onset": 5.0, "T": 10.0, "tau": 2.0, "amp": 0.1}
            ),
            connectivity=conn,
            weight=np.ones(n_nodes, dtype=np.float64),
        )
        stim.configure()
    sim = classic_sim.Simulator(
        model=models.Generic2dOscillator(tau=np.array([1.0]), a=np.array([0.1])),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integ,
        monitors=(monitors.Raw(),),
        stimulus=stim,
        simulation_length=40.0,
    )
    sim.configure()
    return sim


# ---------------------------------------------------------------------------
# Group 1: Feature Schema, Parity Across C++, Python, Pipeline, SweepRunner & FeatureTarget
# ---------------------------------------------------------------------------


def test_group1_feature_schema_unit():
    # canonicalize_feature_name
    assert canonicalize_feature_name("mad") == "mad"
    assert canonicalize_feature_name("mean_abs_dev") == "mad"
    assert canonicalize_feature_name("median_abs_dev") == "median_abs_dev"
    assert canonicalize_feature_name("kuramoto") == "kuramoto_sync"
    assert canonicalize_feature_name("coherence") == "spectral_coherence"
    assert canonicalize_feature_name("fc_corrcoef_tril") == "fc_tril"
    assert canonicalize_feature_name("custom_unknown") == "custom_unknown"

    # normalize_feature_options: None-handling & alias sync
    n1 = normalize_feature_options(
        {
            "shrinkage": None,
            "fc_shrinkage": 0.15,
            "nperseg": None,
            "welch_nperseg": 32,
            "noverlap": 16,
            "welch_noverlap": None,
            "log_psd": None,
            "welch_log": True,
            "temp": 0.25,
            "soft_peak_temp": None,
            "window_len": None,
            "fcd_win_samples": 12,
            "window_step": 4,
            "fcd_step_samples": None,
            "band": (4.0, 20.0),
            "lo": None,
            "hi": None,
            "spatial_reduction": "  None  ",
        }
    )
    assert n1["shrinkage"] == pytest.approx(0.15)
    assert n1["fc_shrinkage"] == pytest.approx(0.15)
    assert n1["nperseg"] == 32 and n1["welch_nperseg"] == 32
    assert n1["noverlap"] == 16 and n1["welch_noverlap"] == 16
    assert n1["log_psd"] is True and n1["welch_log"] is True
    assert n1["temp"] == pytest.approx(0.25) and n1["soft_peak_temp"] == pytest.approx(0.25)
    assert n1["window_len"] == 12 and n1["fcd_win_samples"] == 12
    assert n1["window_step"] == 4 and n1["fcd_step_samples"] == 4
    assert n1["lo"] == pytest.approx(4.0) and n1["hi"] == pytest.approx(20.0)
    assert n1["spatial_reduction"] is None

    # fc_fisher_z default shrinkage when unset / None
    n_fz = normalize_feature_options({"shrinkage": None}, feature="fc_fisher_z")
    assert n_fz["fc_shrinkage"] == pytest.approx(DEFAULT_FC_SHRINKAGE)
    assert n_fz["shrinkage"] == pytest.approx(DEFAULT_FC_SHRINKAGE)

    # surrogates does not conflate temp with soft_peak_temp
    n_sur = normalize_feature_options({"temp": 0.05}, feature="surrogates")
    assert n_sur["temp"] == pytest.approx(0.05)
    assert "soft_peak_temp" not in n_sur

    # Identical alias pairs pass
    n_eq = normalize_feature_options(
        {"shrinkage": 0.1, "fc_shrinkage": 0.1, "band": (5.0, 15.0), "lo": 5.0, "hi": 15.0}
    )
    assert n_eq["fc_shrinkage"] == pytest.approx(0.1)
    assert n_eq["lo"] == pytest.approx(5.0) and n_eq["hi"] == pytest.approx(15.0)

    # Conflicting alias pairs raise ValueError
    for bad_opts in [
        {"shrinkage": 0.1, "fc_shrinkage": 0.2},
        {"nperseg": 32, "welch_nperseg": 64},
        {"noverlap": 8, "welch_noverlap": 16},
        {"log_psd": True, "welch_log": False},
        {"temp": 0.5, "soft_peak_temp": 1.0},
        {"window_len": 10, "fcd_win_samples": 12},
        {"window_step": 2, "fcd_step_samples": 3},
        {"band": (4.0, 20.0), "lo": 5.0},
        {"band": (4.0, 20.0), "hi": 25.0},
        {"band": "4-20"},
        {"band": (4.0,)},
    ]:
        with pytest.raises(ValueError):
            normalize_feature_options(bad_opts)

    # validate_feature_options
    valid_opt = validate_feature_options(
        {"fc_shrinkage": 0.2, "soft_peak_temp": 0.5, "welch_nperseg": 16, "welch_noverlap": 8, "fs": 250.0},
        features=["welch_psd", "band_coherence"],
    )
    assert valid_opt["nperseg"] == 16 and valid_opt["noverlap"] == 8
    # Non-spectral feature ignores bad fs
    validate_feature_options({"fs": -5.0}, features=["mean"])
    # Bad parameter values rejected
    for bad_val_opts, bad_feats in [
        ({"fc_shrinkage": -0.01}, None),
        ({"fc_shrinkage": 1.0}, None),
        ({"fc_shrinkage": np.nan}, None),
        ({"soft_peak_temp": 0.0}, None),
        ({"soft_peak_temp": -1.0}, None),
        ({"soft_peak_temp": np.inf}, None),
        ({"welch_nperseg": 0}, None),
        ({"welch_nperseg": -4}, None),
        ({"welch_nperseg": 1, "welch_noverlap": 1}, None),
        ({"welch_nperseg": 16, "welch_noverlap": 16}, None),
        ({"welch_nperseg": 16, "welch_noverlap": -2}, None),
        ({"fs": 0.0}, ["welch_psd"]),
        ({"fs": -10.0}, ["coherence"]),
        ({"fs": np.nan}, ["psd_raw"]),
        ({"fs": {"mon0": 250.0, "mon1": 0.0}}, ["spectral_centroid"]),
    ]:
        with pytest.raises(ValueError):
            validate_feature_options(bad_val_opts, features=bad_feats)

    # resolve_welch_window
    assert resolve_welch_window(100, 64, -1) == (64, 32)
    assert resolve_welch_window(30, 64, -1) == (30, 15)
    assert resolve_welch_window(30, 64, 40) == (30, 29)
    assert resolve_welch_window(1, 16, 8) == (1, 0)
    assert resolve_welch_window(0, 16, -1) == (1, 0)
    assert resolve_welch_window(500, 0, -1) == (256, 128)

    # infer_fs_hz_from_times_ms
    assert infer_fs_hz_from_times_ms(np.arange(50) * 4.0) == pytest.approx(250.0)
    assert infer_fs_hz_from_times_ms(None, default_fs=512.0) == pytest.approx(512.0)
    assert infer_fs_hz_from_times_ms([10.0], default_fs=333.0) == pytest.approx(333.0)
    assert infer_fs_hz_from_times_ms([5.0, 5.0, 4.0], default_fs=200.0) == pytest.approx(200.0)
    assert infer_fs_hz_from_times_ms([np.nan, np.nan], default_fs=125.0) == pytest.approx(125.0)
    assert infer_fs_hz_from_times_ms([0.0, 2.0, 4.0, 100.0, 102.0]) == pytest.approx(500.0)


def test_group1_feature_parity_all_layers_and_spatial_reduction():
    fs = 250.0
    times_ms, ts_4d = _make_oscillatory_4d(T=200, N=4, fs=fs)
    sc_tril = np.array([0.7, 0.2, 0.5, 0.1, 0.6, 0.4], dtype=np.float64)

    shared_features = [
        "mean",
        "var",
        "std",
        "rms",
        "abs_energy",
        "average_power",
        "log_power",
        "auc",
        "auc_trapz",
        "skewness",
        "kurtosis",
        "centroid",
        "temporal_centroid",
        "spectral_centroid",
        "temporal_moments",
        "moments",
        "iqr",
        "mad",
        "median_abs_dev",
        "fc_tril",
        "fc_fisher_z",
        "fc_eigenspectrum",
        "fc_summary",
        "fc_sc_corr",
        "fcd_summary",
        "kuramoto_sync",
        "welch_psd",
        "psd_raw",
        "soft_peak_freq",
        "spectral_coherence",
        "band_coherence",
    ]
    fp_opts = {
        "fs": fs,
        "order": 4,
        "lo": 4.0,
        "hi": 30.0,
        "has_band": True,
        "sc_tril": sc_tril,
        "fcd_win_samples": 40,
        "fcd_step_samples": 20,
        "welch_nperseg": 64,
        "welch_noverlap": 32,
        "welch_log": True,
        "soft_peak_temp": 0.5,
        "times_ms": times_ms,
    }

    res_cpp = dict(feat_mod.compute_features(ts_4d, shared_features, use_cpp=True, **fp_opts))
    res_py = dict(feat_mod.compute_features(ts_4d, shared_features, use_cpp=False, **fp_opts))

    assert DEFAULT_FC_SHRINKAGE == pytest.approx(0.05)
    assert canonicalize_feature_name("mad") == "mad"
    assert not np.allclose(res_cpp["mad"], res_cpp["median_abs_dev"])

    # psd_raw stays full-spectrum & linear even with lo/hi and welch_log=True
    n_freq_full = fp_opts["welch_nperseg"] // 2 + 1
    assert res_cpp["psd_raw"].shape == (2, 4, 1, n_freq_full)
    assert res_py["psd_raw"].shape == (2, 4, 1, n_freq_full)
    assert np.all(res_cpp["psd_raw"][1:] >= 0.0)
    assert np.all(res_py["psd_raw"][1:] >= 0.0)
    assert res_cpp["welch_psd"].shape[0] < n_freq_full  # band-restricted

    for k in shared_features:
        assert res_cpp[k].shape == res_py[k].shape, f"shape mismatch for {k}"
        atol = 2e-3 if k == "kuramoto_sync" else 1e-5
        rtol = 5e-3 if k == "kuramoto_sync" else 1e-5
        np.testing.assert_allclose(
            res_cpp[k], res_py[k], rtol=rtol, atol=atol, err_msg=f"cpp vs py {k}"
        )

    # FeaturePipeline parity (C++ vs NumPy): tight on non-kuramoto, relaxed only for kuramoto_sync
    strict_feats = [f for f in shared_features if f != "kuramoto_sync"]
    pipe_strict = FeaturePipeline(strict_feats, feature_params=fp_opts)
    x_cpp_s = pipe_strict.transform((times_ms, ts_4d), use_cpp=True)
    x_py_s = pipe_strict.transform((times_ms, ts_4d), use_cpp=False)
    assert x_cpp_s.shape == x_py_s.shape
    np.testing.assert_allclose(x_cpp_s, x_py_s, rtol=1e-5, atol=1e-5)

    # Verify psd_raw inside FeaturePipeline stays full linear even with lo/hi & welch_log=True
    pipe_psd_raw = FeaturePipeline(["psd_raw"], feature_params=fp_opts)
    x_raw_cpp = pipe_psd_raw.transform((times_ms, ts_4d), use_cpp=True)
    x_raw_py = pipe_psd_raw.transform((times_ms, ts_4d), use_cpp=False)
    assert x_raw_cpp.shape == (1, 4 * n_freq_full)
    np.testing.assert_allclose(x_raw_cpp, x_raw_py, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        x_raw_cpp.reshape(4, n_freq_full), res_cpp["psd_raw"][1, :, 0, :], rtol=1e-5, atol=1e-5
    )

    pipe_all = FeaturePipeline(shared_features, feature_params=fp_opts)
    x_cpp = pipe_all.transform((times_ms, ts_4d), use_cpp=True)
    x_py = pipe_all.transform((times_ms, ts_4d), use_cpp=False)
    assert x_cpp.shape == x_py.shape
    np.testing.assert_allclose(x_cpp, x_py, rtol=2e-3, atol=2e-3)

    # FeatureTarget.extract parity with auto-inferred fs from times (no fs option!)
    # Check exact shapes without blindly ravel()-ing away shape mismatches.
    n_f_band = res_cpp["welch_psd"].shape[0]
    for k in shared_features:
        ft_opt = dict(fp_opts)
        ft_opt.pop("fs", None)
        ft_opt.pop("times_ms", None)
        ft = FeatureTarget(k, np.zeros(1), options=ft_opt)
        val_ft = ft.extract((times_ms, ts_4d))
        val_ref = res_cpp[k]
        if k == "psd_raw":
            assert val_ref.shape == (2, 4, 1, n_freq_full)
            assert val_ft.shape == (n_freq_full, 4)
            val_ref_cmp = val_ref[1, :, 0, :].T
        elif k in ("temporal_moments", "moments"):
            assert val_ref.shape == (5, 1, 4, 1)
            assert val_ft.shape == (5, 4)
            val_ref_cmp = val_ref[:, 0, :, 0]
        elif k == "welch_psd":
            assert val_ref.shape == (n_f_band, 1, 4, 1)
            assert val_ft.shape == (n_f_band, 4)
            val_ref_cmp = val_ref[:, 0, :, 0]
        elif k == "spectral_coherence":
            assert val_ref.shape == (n_f_band, 1, 6, 1)
            assert val_ft.shape == (n_f_band, 6)
            val_ref_cmp = val_ref[:, 0, :, 0]
        elif k in ("fc_tril", "fc_fisher_z", "band_coherence"):
            assert val_ref.shape == (1, 6, 1)
            assert val_ft.shape == (6,)
            val_ref_cmp = val_ref[0, :, 0]
        elif k in ("fc_summary", "fcd_summary"):
            assert val_ref.shape == (5, 1, 1)
            assert val_ft.shape == (5,)
            val_ref_cmp = val_ref[:, 0, 0]
        elif k == "kuramoto_sync":
            assert val_ref.shape == (2, 1, 1)
            assert val_ft.shape == (2,)
            val_ref_cmp = val_ref[:, 0, 0]
        elif k == "fc_sc_corr":
            assert val_ref.shape == (1, 1)
            assert val_ft.shape == (1,)
            val_ref_cmp = val_ref.reshape(1)
        else:
            assert val_ref.shape == (1, 4, 1), f"unexpected cpp shape for {k}: {val_ref.shape}"
            assert val_ft.shape == (4,), f"unexpected FeatureTarget shape for {k}: {val_ft.shape}"
            val_ref_cmp = val_ref[0, :, 0]

        # kuramoto_sync uses regularized smooth Hilbert magnitude in AD VJP;
        # temporal_moments / skewness / kurtosis / fc_summary use eps=1e-6 variance smoothing.
        if k == "kuramoto_sync":
            rtol, atol = 5e-3, 2e-3
        else:
            rtol, atol = 1e-5, 1e-5
        np.testing.assert_allclose(
            val_ft, val_ref_cmp, rtol=rtol, atol=atol, err_msg=f"FeatureTarget vs cpp {k}"
        )

    # Confirm FeatureTarget("mad") != FeatureTarget("median_abs_dev")
    mad_ft = FeatureTarget("mad", np.zeros(4)).extract((times_ms, ts_4d))
    med_ad_ft = FeatureTarget("median_abs_dev", np.zeros(4)).extract((times_ms, ts_4d))
    assert not np.allclose(mad_ft, med_ad_ft)

    # Verify auto-fs in loss_and_cotangent vs explicit fs=250.0
    psd_probe = FeatureTarget(
        "welch_psd",
        np.zeros(1),
        options={"lo": 4.0, "hi": 30.0, "nperseg": 64, "noverlap": 32},
    ).extract((times_ms, ts_4d))
    tgt_psd = FeatureTarget(
        "welch_psd",
        np.zeros_like(psd_probe),
        options={"lo": 4.0, "hi": 30.0, "nperseg": 64, "noverlap": 32},
    )
    tgt_explicit = FeatureTarget(
        "welch_psd",
        tgt_psd.target_value,
        options={"fs": fs, "lo": 4.0, "hi": 30.0, "nperseg": 64, "noverlap": 32},
    )
    l_auto, g_auto = tgt_psd.loss_and_cotangent(times_ms, ts_4d, compute_grad=True)
    l_exp, g_exp = tgt_explicit.loss_and_cotangent(times_ms, ts_4d, compute_grad=True)
    assert l_auto == pytest.approx(l_exp, rel=1e-12)
    np.testing.assert_allclose(g_auto, g_exp, rtol=1e-7, atol=1e-7)

    # Spatial reduction parity across C++, Py, and FeatureTarget (exact shapes)
    for sr, roi, exp_s in [("mean", None, 1), ("mean_std", None, 2), ("roi_subset", [0, 2], 2)]:
        sr_feats = ["mean", "temporal_moments"] + (["fc_tril"] if sr != "mean" else [])
        opts_sr = dict(fp_opts, spatial_reduction=sr, roi_indices=roi)
        c_sr = dict(feat_mod.compute_features(ts_4d, sr_feats, use_cpp=True, **opts_sr))
        p_sr = dict(feat_mod.compute_features(ts_4d, sr_feats, use_cpp=False, **opts_sr))
        for k in sr_feats:
            assert c_sr[k].shape == p_sr[k].shape
            np.testing.assert_allclose(c_sr[k], p_sr[k], rtol=1e-5, atol=1e-5)
            ft_sr = FeatureTarget(k, np.zeros(1), options={"spatial_reduction": sr, "roi_indices": roi})
            ft_v = ft_sr.extract((times_ms, ts_4d))
            if k == "temporal_moments":
                assert c_sr[k].shape == (5, 1, exp_s, 1)
                assert ft_v.shape == (5, exp_s)
                ref_v = c_sr[k][:, 0, :, 0]
            elif k == "fc_tril":
                n_p = exp_s * (exp_s - 1) // 2
                assert c_sr[k].shape == (1, n_p, 1)
                assert ft_v.shape == (n_p,)
                ref_v = c_sr[k][0, :, 0]
            else:
                assert c_sr[k].shape == (1, exp_s, 1)
                assert ft_v.shape == (exp_s,)
                ref_v = c_sr[k][0, :, 0]
            np.testing.assert_allclose(ft_v, ref_v, rtol=1e-5, atol=1e-5)


def test_group1_cpp_python_backend_edge_cases():
    fs = 250.0
    n_series = 5
    n_time = 200
    times_ms, ts_4d = _make_oscillatory_4d(T=n_time, N=n_series, fs=fs, seed=19)
    ts_2d_nt = np.ascontiguousarray(ts_4d[:, 0, :, 0].T, dtype=np.float64)  # (n_series, n_time)
    ts_2d_tn = np.ascontiguousarray(ts_4d[:, 0, :, 0], dtype=np.float64)  # (n_time, n_series)
    n_pairs = n_series * (n_series - 1) // 2

    # 1. Direct _cpp.compute_features(ts_2d, ...) for n_series >= 4 on pair, ensemble & stft_tokens
    direct_feats = [
        "fc_tril",
        "fc_fisher_z",
        "band_coherence",
        "spectral_coherence",
        "fc_summary",
        "fcd_summary",
        "kuramoto_sync",
        "fc_sc_corr",
        "stft_tokens",
    ]
    raw_cpp = _cpp.compute_features(ts_2d_nt, direct_feats, fs=fs, lo=4.0, hi=30.0)
    ref_py = dict(
        feat_mod.compute_features(ts_2d_tn, direct_feats, use_cpp=False, fs=fs, lo=4.0, hi=30.0)
    )
    for k in ("fc_tril", "fc_fisher_z", "band_coherence"):
        arr_c = np.asarray(raw_cpp[k], dtype=np.float64)
        assert arr_c.shape == (n_pairs,) == ref_py[k].shape
        np.testing.assert_allclose(arr_c, ref_py[k], rtol=1e-5, atol=1e-5, err_msg=f"direct {k}")

    coh_c = np.asarray(raw_cpp["spectral_coherence"], dtype=np.float64)
    assert coh_c.shape == ref_py["spectral_coherence"].shape
    assert coh_c.shape[1] == n_pairs
    np.testing.assert_allclose(coh_c, ref_py["spectral_coherence"], rtol=1e-5, atol=1e-5)

    for k, exp_comp in [("fc_summary", 5), ("fcd_summary", 5), ("kuramoto_sync", 2)]:
        arr_c = np.asarray(raw_cpp[k], dtype=np.float64)
        assert arr_c.shape == (exp_comp, 1)
        assert ref_py[k].shape == (exp_comp,)
        tol = 5e-3 if k == "kuramoto_sync" else 1e-5
        np.testing.assert_allclose(arr_c[:, 0], ref_py[k], rtol=tol, atol=tol, err_msg=f"direct {k}")

    sc_c = np.asarray(raw_cpp["fc_sc_corr"], dtype=np.float64)
    assert sc_c.shape == (1,)
    assert np.isnan(sc_c[0]) and np.isnan(ref_py["fc_sc_corr"])

    freqs_tok, tok_c = raw_cpp["stft_tokens"]
    tok_c_arr = np.asarray(tok_c, dtype=np.float64)
    assert np.asarray(freqs_tok).ndim == 1 and len(freqs_tok) > 0
    assert tok_c_arr.shape == ref_py["stft_tokens"].shape
    np.testing.assert_allclose(tok_c_arr, ref_py["stft_tokens"], rtol=1e-5, atol=1e-5)

    # 2. n_space == 0 shape consistency for welch_psd
    empty_sp = np.empty((64, 1, 0, 1), dtype=np.float64)
    c_zero = dict(
        feat_mod.compute_features(
            empty_sp, ["welch_psd"], use_cpp=True, fs=fs, welch_nperseg=16, welch_noverlap=8
        )
    )
    p_zero = dict(
        feat_mod.compute_features(
            empty_sp, ["welch_psd"], use_cpp=False, fs=fs, welch_nperseg=16, welch_noverlap=8
        )
    )
    assert c_zero["welch_psd"].shape == p_zero["welch_psd"].shape
    assert c_zero["welch_psd"].shape[2] == 0

    # 3. Unequal-length & empty windows_ms for welch_psd, spectral_coherence, psd_raw, stft_tokens
    t_short, ts_win = _make_oscillatory_4d(T=100, N=3, fs=fs, seed=23)
    win_specs = [(0.0, 100.0), (100.0, 360.0), (500.0, 600.0)]  # 25 samples, 65 samples, 0 samples
    win_feats = ["welch_psd", "spectral_coherence", "psd_raw", "stft_tokens"]
    win_kw = dict(
        fs=fs,
        times_ms=t_short,
        windows_ms=win_specs,
        lo=4.0,
        hi=40.0,
        welch_nperseg=64,
        welch_noverlap=32,
        stft_win_samples=16,
        stft_hop_samples=8,
    )
    c_win = dict(feat_mod.compute_features(ts_win, win_feats, use_cpp=True, **win_kw))
    p_win = dict(feat_mod.compute_features(ts_win, win_feats, use_cpp=False, **win_kw))
    for k in win_feats:
        assert c_win[k].shape == p_win[k].shape, f"unequal window shape mismatch for {k}"
        np.testing.assert_allclose(
            c_win[k], p_win[k], rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=f"window parity {k}"
        )

    # 4. welch_nperseg=1, welch_noverlap=1 rejected in both C++ and NumPy
    for flag in (True, False):
        with pytest.raises(ValueError):
            feat_mod.compute_features(
                ts_4d, ["welch_psd"], use_cpp=flag, fs=fs, welch_nperseg=1, welch_noverlap=1
            )
    with pytest.raises(ValueError):
        fp_bad = _cpp.ir.FeatureParams(fs=fs, welch_nperseg=1, welch_noverlap=1)
        _cpp.compute_features_v2(
            np.ascontiguousarray(np.moveaxis(ts_4d, 0, -1), dtype=np.float64),
            ["welch_psd"],
            params=fp_bad,
        )

    # 5. Empty frequency band feature_table does not crash
    for flag in (True, False):
        tbl = feat_mod.feature_table(
            ts_2d_tn,
            features=["mean", "welch_psd", "spectral_centroid"],
            use_cpp=flag,
            fs=fs,
            lo=500.0,
            hi=600.0,
            welch_nperseg=32,
            welch_noverlap=16,
        )
        assert tbl.shape == (n_series, 2)
        assert np.all(np.isfinite(tbl[:, 0]))
        assert np.all(np.isnan(tbl[:, 1]))


def test_group1_sweep_and_mc_online_parity():
    net = _build_rww_network(n_nodes=3, coupling_a=0.35, cv=5.0)
    mon = monitors.Raw(period=4.0)
    net_spec, mon_specs = lower_mosaic_network(net, monitors=[mon])
    compiled = _cpp.ir.compile_network(net_spec)
    plan = _cpp.ir.plan_monitors(compiled, mon_specs)

    feat_names = [
        "log_power",
        "temporal_moments",
        "temporal_centroid",
        "fc_fisher_z",
        "fc_eigenspectrum",
        "welch_psd",
        "spectral_centroid",
        "soft_peak_freq",
        "spectral_coherence",
        "band_coherence",
    ]
    fp = _cpp.ir.FeatureParams(
        fs=250.0,
        has_band=True,
        lo=5.0,
        hi=35.0,
        fc_shrinkage=0.05,
        welch_nperseg=16,
        welch_noverlap=8,
        welch_log=True,
        soft_peak_temp=0.5,
    )
    sc_ret = _cpp.ir.SweepConfig(
        n_sweep=2,
        width=4,
        n_threads=1,
        n_steps=200,
        retain_traces=True,
        feature_names=feat_names,
        feature_params=fp,
    )
    sc_noret = _cpp.ir.SweepConfig(
        n_sweep=2,
        width=4,
        n_threads=1,
        n_steps=200,
        retain_traces=False,
        feature_names=feat_names,
        feature_params=fp,
    )
    res_ret = _cpp.ir.SweepRunner(compiled, plan, sc_ret).run()
    res_noret = _cpp.ir.SweepRunner(compiled, plan, sc_noret).run()

    times, traces = res_ret.monitor_outputs[0]
    _, empty_tr = res_noret.monitor_outputs[0]
    assert empty_tr.size == 0

    py_ref = dict(
        feat_mod.compute_features(
            np.asarray(traces[0], dtype=np.float64),
            feat_names,
            use_cpp=False,
            fs=250.0,
            lo=5.0,
            hi=35.0,
            fc_shrinkage=0.05,
            welch_nperseg=16,
            welch_noverlap=8,
            welch_log=True,
            soft_peak_temp=0.5,
            times_ms=np.asarray(times, dtype=np.float64),
        )
    )
    for k in feat_names:
        np.testing.assert_allclose(np.asarray(res_ret.features[k])[0], py_ref[k], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(res_noret.features[k])[0], py_ref[k], rtol=1e-5, atol=1e-5)

    # SweepRunner with non-default fc_shrinkage=0.25, welch_log=False & high-overlap spectral_coherence
    fp_alt = _cpp.ir.FeatureParams(
        fs=250.0,
        has_band=True,
        lo=5.0,
        hi=35.0,
        fc_shrinkage=0.25,
        welch_nperseg=16,
        welch_noverlap=14,
        welch_log=False,
        soft_peak_temp=0.5,
    )
    alt_feats = ["fc_fisher_z", "welch_psd", "spectral_coherence", "band_coherence"]
    sc_alt = _cpp.ir.SweepConfig(
        n_sweep=2,
        width=4,
        n_threads=1,
        n_steps=200,
        retain_traces=True,
        feature_names=alt_feats,
        feature_params=fp_alt,
    )
    res_alt = _cpp.ir.SweepRunner(compiled, plan, sc_alt).run()
    t_alt, tr_alt = res_alt.monitor_outputs[0]
    py_alt = dict(
        feat_mod.compute_features(
            np.asarray(tr_alt[0], dtype=np.float64),
            alt_feats,
            use_cpp=False,
            fs=250.0,
            lo=5.0,
            hi=35.0,
            fc_shrinkage=0.25,
            welch_nperseg=16,
            welch_noverlap=14,
            welch_log=False,
            times_ms=np.asarray(t_alt, dtype=np.float64),
        )
    )
    for k in alt_feats:
        np.testing.assert_allclose(np.asarray(res_alt.features[k])[0], py_alt[k], rtol=1e-5, atol=1e-5)

    # MonteCarloSweepRunner real numerical parity vs offline FeaturePipeline(use_cpp=False) & NumPy MC
    fpipe = FeaturePipeline(
        feat_names,
        feature_params={"lo": 5.0, "hi": 35.0},
        fs=250.0,
        fc_shrinkage=0.05,
        welch_nperseg=16,
        welch_noverlap=8,
        welch_log=True,
        soft_peak_temp=0.5,
    )
    prior_wide = ProductPrior([BoxUniform([0.2], [0.45], names=["ctx.I_o"])])
    bank_cpp = sample_prior_predictive(
        net,
        prior_wide,
        ["ctx.I_o"],
        fpipe,
        n_sims=2,
        seed=5,
        noise_seed=11,
        simulation_length=100.0,
        monitors=[monitors.Raw(period=4.0)],
        backend="cpp",
    )
    assert bank_cpp.valid_mask.shape == (2,)
    assert np.all(bank_cpp.valid_mask)

    # Replay the exact sampled theta draws through SweepRunner(retain_traces=True) + offline NumPy FeaturePipeline
    compiled_mc, ov_targets, _, sim_cfg = compile_simulator_for_mc(
        net,
        ["ctx.I_o"],
        fpipe,
        simulation_length=100.0,
        monitors=[monitors.Raw(period=4.0)],
    )
    ov0 = ov_targets[0]
    param_ov = _cpp.ir.SweepOverrideSpec(
        target=ov0.target,
        index=ov0.target_idx,
        param_idx=ov0.param_idx,
        node_idx=ov0.node_idx,
        stim_idx=ov0.stim_idx,
        values=bank_cpp.theta[:, 0].astype(np.float64).tolist(),
    )
    sc_replay = _cpp.ir.SweepConfig(
        n_sweep=2,
        width=4,
        n_threads=1,
        n_steps=int(sim_cfg["n_steps"]),
        retain_traces=True,
        overrides=[param_ov],
    )
    replay_res = _cpp.ir.SweepRunner(compiled_mc, sim_cfg["monitor_plan"], sc_replay).run()
    t_rep, tr_rep = replay_res.monitor_outputs[0]
    x_offline_np = fpipe.transform(
        [(np.asarray(t_rep, dtype=np.float64), np.asarray(tr_rep[i], dtype=np.float64)) for i in range(2)],
        use_cpp=False,
    )
    assert bank_cpp.feature_names == fpipe.last_feature_names
    assert bank_cpp.features.shape == x_offline_np.shape == (2, len(bank_cpp.feature_names))
    np.testing.assert_allclose(bank_cpp.features, x_offline_np, rtol=1e-4, atol=1e-4)

    # Direct sample_prior_predictive(..., backend="cpp") vs backend="numpy" parity
    prior_narrow = ProductPrior([BoxUniform([0.33], [0.33 + 1e-7], names=["ctx.I_o"])])
    bank_cpp_eq = sample_prior_predictive(
        net,
        prior_narrow,
        ["ctx.I_o"],
        fpipe,
        n_sims=2,
        seed=5,
        noise_seed=11,
        simulation_length=100.0,
        monitors=[monitors.Raw(period=4.0)],
        backend="cpp",
    )
    bank_np_eq = sample_prior_predictive(
        net,
        prior_narrow,
        ["ctx.I_o"],
        fpipe,
        n_sims=2,
        seed=5,
        noise_seed=11,
        simulation_length=100.0,
        monitors=[monitors.Raw(period=4.0)],
        backend="numpy",
    )
    assert np.all(bank_cpp_eq.valid_mask) and np.all(bank_np_eq.valid_mask)
    assert bank_cpp_eq.feature_names == bank_np_eq.feature_names
    assert bank_cpp_eq.features.shape == bank_np_eq.features.shape == (2, x_offline_np.shape[1])
    np.testing.assert_allclose(bank_cpp_eq.features, bank_np_eq.features, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Group 2: Adjoint / VJP Finite-Difference Gradient Verification
# ---------------------------------------------------------------------------


def test_group2_feature_target_vjp_finite_differences():
    times_ms, ts_4d = _make_oscillatory_4d(T=64, N=3, fs=250.0, seed=7)
    sc_tril = np.array([0.8, 0.25, 0.6], dtype=np.float64)

    cases = [
        ("temporal_moments", {}, None),
        ("moments", {"order": 4}, None),
        ("log_power", {}, None),
        ("average_power", {}, None),
        ("abs_energy", {}, None),
        ("auc", {}, None),
        ("auc_trapz", {}, None),
        ("centroid", {}, None),
        ("temporal_centroid", {}, None),
        ("spectral_centroid", {"lo": 5.0, "hi": 40.0, "nperseg": 16, "noverlap": 8}, None),
        ("mad", {}, None),
        ("iqr", {}, None),
        ("median_abs_dev", {}, None),
        ("welch_psd", {"lo": 5.0, "hi": 40.0, "nperseg": 16, "noverlap": 8, "log_psd": True}, None),
        ("welch_psd", {"lo": 5.0, "hi": 40.0, "nperseg": 16, "noverlap": 8, "log_psd": False}, None),
        ("psd_raw", {"nperseg": 16, "noverlap": 8}, None),
        ("periodogram_psd", {"lo": 5.0, "hi": 40.0, "normalize": True}, None),
        ("soft_peak_freq", {"lo": 5.0, "hi": 40.0, "nperseg": 16, "noverlap": 8, "temp": 0.8}, None),
        ("soft_peak_freq", {"nperseg": 16, "noverlap": 8, "temp": 0.8}, None),
        ("spectral_coherence", {"lo": 5.0, "hi": 40.0, "nperseg": 16, "noverlap": 8}, None),
        ("band_coherence", {"lo": 5.0, "hi": 40.0, "nperseg": 16, "noverlap": 8}, None),
        ("fc_eigenspectrum", {}, None),
        ("fc_sc_corr", {"sc_tril": sc_tril}, None),
        ("fc_summary", {}, None),
        ("fcd_summary", {"fcd_win_samples": 16, "fcd_step_samples": 8}, None),
        ("kuramoto_sync", {}, None),
        ("temporal_moments", {"spatial_reduction": "mean"}, None),
        ("welch_psd", {"spatial_reduction": "mean_std", "nperseg": 16, "noverlap": 8}, None),
        ("fc_fisher_z", {"spatial_reduction": "roi_subset", "roi_indices": [0, 2]}, None),
    ]

    for fname, opts, voi in cases:
        probe = FeatureTarget(fname, np.zeros(1), options=opts, voi=voi)
        ref_val = probe.extract((times_ms, ts_4d))
        tgt = FeatureTarget(fname, ref_val * 0.85 + 0.1, weight=1.3, options=opts, voi=voi)
        l0, g_an = tgt.loss_and_cotangent(times_ms, ts_4d, compute_grad=True)
        assert np.isfinite(l0) and g_an is not None

        def _obj(arr_4d):
            return tgt.loss_and_cotangent(times_ms, arr_4d, compute_grad=False)[0]

        g_fd = _fd_grad(_obj, ts_4d, eps=1e-5)
        np.testing.assert_allclose(
            np.asarray(g_an, dtype=np.float64),
            g_fd,
            rtol=1e-3,
            atol=1e-4,
            err_msg=f"FD gradient mismatch for {fname} with opts={opts}",
        )

    # soft_peak_freq temp <= 0 raises ValueError
    for bad_temp in (0.0, -0.5):
        bad_spf = FeatureTarget("soft_peak_freq", np.zeros(3), options={"temp": bad_temp, "nperseg": 16})
        with pytest.raises(ValueError, match="temp"):
            bad_spf.extract((times_ms, ts_4d))
        with pytest.raises(ValueError, match="temp"):
            bad_spf.loss_and_cotangent(times_ms, ts_4d, compute_grad=True)


def test_group2_vjp_windowing_indexing_and_edge_cases():
    fs = 250.0
    times_ms, ts_4d = _make_oscillatory_4d(T=48, N=3, fs=fs, seed=31)

    # 1. t_start / t_stop windowing on a perturbed trace (non-zero loss)
    win_opts = {"t_start": 40.0, "t_stop": 140.0, "fs": fs, "nperseg": 16, "noverlap": 8}
    ref_win = FeatureTarget("welch_psd", np.zeros(1), options=win_opts).extract((times_ms, ts_4d))
    tgt_win = FeatureTarget("welch_psd", ref_win * 0.8 + 0.05, weight=1.2, options=win_opts)
    l_win, g_win = tgt_win.loss_and_cotangent(times_ms, ts_4d, compute_grad=True)
    assert l_win > 1e-6 and g_win is not None
    in_win = (times_ms >= 40.0) & (times_ms < 140.0)
    assert np.all(g_win[~in_win] == 0.0)
    assert np.any(np.abs(g_win[in_win]) > 1e-6)
    g_win_fd = _fd_grad(
        lambda a: tgt_win.loss_and_cotangent(times_ms, a, compute_grad=False)[0],
        ts_4d,
        eps=1e-5,
    )
    np.testing.assert_allclose(np.asarray(g_win, dtype=np.float64), g_win_fd, rtol=1e-3, atol=1e-4)

    # times=None synthesis matches explicit times_ms
    l_syn, g_syn = tgt_win.loss_and_cotangent(None, ts_4d, compute_grad=True)
    assert l_syn == pytest.approx(l_win, rel=1e-12)
    np.testing.assert_allclose(g_syn, g_win, rtol=1e-7, atol=1e-7)

    # Mismatched len(times) raises ValueError
    with pytest.raises(ValueError, match="times length"):
        tgt_win.loss_and_cotangent(times_ms[:-3], ts_4d, compute_grad=False)

    # 2. Multi-VOI sequence voi=[0, 2] on 3-VOI 4D trace
    times_mv, ts_3voi = _make_oscillatory_4d(T=36, N=3, fs=fs, seed=37, n_voi=3)
    ref_mv = FeatureTarget("temporal_moments", np.zeros(1), voi=[0, 2]).extract((times_mv, ts_3voi))
    tgt_mv = FeatureTarget("temporal_moments", ref_mv * 0.9 + 0.1, voi=[0, 2])
    _, g_mv = tgt_mv.loss_and_cotangent(times_mv, ts_3voi, compute_grad=True)
    assert np.all(g_mv[:, 1, :, :] == 0.0)
    assert np.any(np.abs(g_mv[:, 0, :, :]) > 1e-6) and np.any(np.abs(g_mv[:, 2, :, :]) > 1e-6)
    g_mv_fd = _fd_grad(
        lambda a: tgt_mv.loss_and_cotangent(times_mv, a, compute_grad=False)[0],
        ts_3voi,
        eps=1e-5,
    )
    np.testing.assert_allclose(np.asarray(g_mv, dtype=np.float64), g_mv_fd, rtol=1e-3, atol=1e-4)

    # 3. Duplicate roi_indices=[0, 2, 0] accumulates cotangents correctly
    dup_roi_opts = {"spatial_reduction": "roi_subset", "roi_indices": [0, 2, 0]}
    ref_dup = FeatureTarget("mean", np.zeros(1), options=dup_roi_opts).extract((times_ms, ts_4d))
    tgt_dup = FeatureTarget("mean", ref_dup * 0.7 + 0.2, options=dup_roi_opts)
    _, g_dup = tgt_dup.loss_and_cotangent(times_ms, ts_4d, compute_grad=True)
    assert np.all(g_dup[:, :, 1, :] == 0.0)
    g_dup_fd = _fd_grad(
        lambda a: tgt_dup.loss_and_cotangent(times_ms, a, compute_grad=False)[0],
        ts_4d,
        eps=1e-5,
    )
    np.testing.assert_allclose(np.asarray(g_dup, dtype=np.float64), g_dup_fd, rtol=1e-3, atol=1e-4)

    # 4. Duplicate freq_mask accumulates cotangents correctly on welch_psd & spectral_coherence
    for fname in ("welch_psd", "spectral_coherence"):
        fm_opts = {"nperseg": 16, "noverlap": 8, "freq_mask": [1, 2, 1, 3]}
        ref_fm = FeatureTarget(fname, np.zeros(1), options=fm_opts).extract((times_ms, ts_4d))
        tgt_fm = FeatureTarget(fname, ref_fm * 0.8 + 0.05, options=fm_opts)
        _, g_fm = tgt_fm.loss_and_cotangent(times_ms, ts_4d, compute_grad=True)
        g_fm_fd = _fd_grad(
            lambda a: tgt_fm.loss_and_cotangent(times_ms, a, compute_grad=False)[0],
            ts_4d,
            eps=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(g_fm, dtype=np.float64),
            g_fm_fd,
            rtol=1e-3,
            atol=1e-4,
            err_msg=f"duplicate freq_mask FD mismatch for {fname}",
        )

    # 5. fc_summary on C == 2 (single pair => kurt == 0.0)
    times_c2, ts_c2 = _make_oscillatory_4d(T=48, N=2, fs=fs, seed=41)
    feat_c2 = FeatureTarget("fc_summary", np.zeros(5)).extract((times_c2, ts_c2))
    assert feat_c2.shape == (5,)
    assert feat_c2[2] == 0.0 and feat_c2[3] == 0.0  # skew & kurt == 0.0 for C == 2
    tgt_c2 = FeatureTarget("fc_summary", feat_c2 * 0.85 + 0.1)
    _, g_c2 = tgt_c2.loss_and_cotangent(times_c2, ts_c2, compute_grad=True)
    g_c2_fd = _fd_grad(
        lambda a: tgt_c2.loss_and_cotangent(times_c2, a, compute_grad=False)[0],
        ts_c2,
        eps=1e-5,
    )
    np.testing.assert_allclose(np.asarray(g_c2, dtype=np.float64), g_c2_fd, rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# Group 3: FeatureTarget.from_pipeline Convergence & FeaturePipeline Serialization
# ---------------------------------------------------------------------------


def test_group3_from_pipeline_trace_and_xobs_and_non_diff_errors():
    fs = 250.0
    times_ms, ts_obs = _make_oscillatory_4d(T=120, N=3, fs=fs, seed=5)
    feats = ["fc_fisher_z", "welch_psd", "temporal_moments", "kuramoto_sync"]
    pipe = FeaturePipeline(
        feats,
        voi_indices=[0],
        burn_in_ms=40.0,
        feature_params={"lo": 5.0, "hi": 40.0},
        fs=fs,
        welch_nperseg=16,
        welch_noverlap=8,
        welch_log=True,
    )
    x_obs = pipe.transform((times_ms, ts_obs))

    tgts_trace = FeatureTarget.from_pipeline(pipe, (times_ms, ts_obs), loss="mse")
    tgts_flat = FeatureTarget.from_pipeline(
        pipe, x_obs[0], times=times_ms, trace_shape=ts_obs.shape, loss="mse"
    )
    assert len(tgts_trace) == len(tgts_flat) == len(feats)
    for ft_t, ft_f in zip(tgts_trace, tgts_flat):
        assert ft_t.feature == ft_f.feature
        np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=2e-5, atol=2e-5)
        loss_val, g_cot = ft_f.loss_and_cotangent(times_ms, ts_obs, compute_grad=True)
        assert loss_val < 1e-10
        np.testing.assert_allclose(g_cot, 0.0, atol=1e-5)

    # Multi-window x_obs conversion
    pipe_win = FeaturePipeline(
        ["mean", "fc_fisher_z", "welch_psd"],
        voi_indices=[0],
        windows_ms=[(0.0, 200.0), (200.0, 480.0)],
        fs=fs,
        welch_nperseg=16,
        welch_noverlap=8,
    )
    xw = pipe_win.transform((times_ms, ts_obs))
    tgts_win = FeatureTarget.from_pipeline(pipe_win, xw[0], times=times_ms, trace_shape=ts_obs.shape)
    assert len(tgts_win) == 6
    for ft in tgts_win:
        loss_w, _ = ft.loss_and_cotangent(times_ms, ts_obs, compute_grad=False)
        assert loss_w < 1e-10

    # Non-differentiable pipeline features fail clearly
    for bad_feat in ("n_peaks", "stft_tokens"):
        bad_pipe = FeaturePipeline([bad_feat], fs=fs)
        with pytest.raises(ValueError, match="not differentiable"):
            FeatureTarget.from_pipeline(bad_pipe, (times_ms, ts_obs))


def test_group3_from_pipeline_advanced_and_serialization():
    fs = 250.0
    times_ms, ts_obs = _make_oscillatory_4d(T=120, N=3, fs=fs, seed=43)

    # 1. psd_raw with lo/hi and welch_log=True in both trace and flat x_obs modes
    pipe_raw = FeaturePipeline(
        ["psd_raw", "welch_psd"],
        voi_indices=[0],
        feature_params={"lo": 5.0, "hi": 40.0},
        fs=fs,
        welch_nperseg=32,
        welch_noverlap=16,
        welch_log=True,
    )
    x_raw = pipe_raw.transform((times_ms, ts_obs))
    tgts_raw_tr = FeatureTarget.from_pipeline(pipe_raw, (times_ms, ts_obs))
    tgts_raw_fl = FeatureTarget.from_pipeline(
        pipe_raw, x_raw[0], times=times_ms, trace_shape=ts_obs.shape
    )
    assert len(tgts_raw_tr) == len(tgts_raw_fl) == 2
    assert tgts_raw_tr[0].target_value.shape == (17, 3)  # full spectrum 32//2 + 1
    assert np.all(tgts_raw_tr[0].target_value >= 0.0)  # linear, not log
    for ft_t, ft_f in zip(tgts_raw_tr, tgts_raw_fl):
        np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=2e-5, atol=2e-5)
        l_val, g_val = ft_f.loss_and_cotangent(times_ms, ts_obs, compute_grad=True)
        assert l_val < 1e-10 and np.allclose(g_val, 0.0, atol=1e-5)

    # 2. pipeline.fs=None relying on pipeline.monitor_fs pre- and post-JSON roundtrip with np.ndarray sc_tril
    sc_arr = np.array([0.8, 0.3, 0.6], dtype=np.float64)
    pipe_mfs = FeaturePipeline(
        ["welch_psd", "fc_sc_corr"],
        voi_indices=[0],
        feature_params={"lo": 5.0, "hi": 40.0, "sc_tril": sc_arr},
        fs=None,
        welch_nperseg=16,
        welch_noverlap=8,
    )
    pipe_mfs._record_monitor_fs({0: fs})
    assert pipe_mfs.fs is None and pipe_mfs.monitor_fs[0] == pytest.approx(fs)

    ser_json = json.dumps(pipe_mfs.to_dict())
    pipe_rt = FeaturePipeline.from_dict(json.loads(ser_json))
    assert pipe_rt.fs is None
    assert pipe_rt.monitor_fs["0"] == pytest.approx(fs) or pipe_rt.monitor_fs.get(0) == pytest.approx(fs)
    np.testing.assert_allclose(pipe_rt.sc_tril, sc_arr)

    for p_cur in (pipe_mfs, pipe_rt):
        x_m = p_cur.transform(ts_obs)  # no times_ms / no explicit fs -> uses monitor_fs=250.0
        tgts_m_tr = FeatureTarget.from_pipeline(p_cur, ts_obs)
        tgts_m_fl = FeatureTarget.from_pipeline(p_cur, x_m[0], trace_shape=ts_obs.shape)
        assert tgts_m_tr[0].options["fs"] == pytest.approx(fs)
        assert tgts_m_fl[0].options["fs"] == pytest.approx(fs)
        for ft_t, ft_f in zip(tgts_m_tr, tgts_m_fl):
            np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=2e-5, atol=2e-5)
            l_m, _ = ft_f.loss_and_cotangent(times_ms, ts_obs, compute_grad=False)
            assert l_m < 1e-10

    # 3. Multi-VOI (V_eff > 1) spatial features (fc_tril, fc_summary, spectral_coherence)
    t_mv, ts_mv = _make_oscillatory_4d(T=96, N=3, fs=fs, seed=47, n_voi=2)
    pipe_mv = FeaturePipeline(
        ["fc_tril", "fc_summary", "spectral_coherence"],
        voi_indices=[0, 1],
        feature_params={"lo": 5.0, "hi": 40.0},
        fs=fs,
        welch_nperseg=16,
        welch_noverlap=8,
    )
    x_mv = pipe_mv.transform((t_mv, ts_mv))
    tgts_mv_tr = FeatureTarget.from_pipeline(pipe_mv, (t_mv, ts_mv))
    tgts_mv_fl = FeatureTarget.from_pipeline(
        pipe_mv, x_mv[0], times=t_mv, trace_shape=ts_mv.shape
    )
    assert len(tgts_mv_tr) == len(tgts_mv_fl) == 6  # 3 features x 2 VOIs
    for ft_t, ft_f in zip(tgts_mv_tr, tgts_mv_fl):
        assert ft_t.feature == ft_f.feature and ft_t.voi == ft_f.voi
        np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=2e-5, atol=2e-5)
        l_v, g_v = ft_f.loss_and_cotangent(t_mv, ts_mv, compute_grad=True)
        assert l_v < 1e-10 and np.allclose(g_v, 0.0, atol=1e-5)

    # 4. Multi-monitor pipeline (distinct fs & shapes)
    t_b, ts_b = _make_oscillatory_4d(T=60, N=3, fs=100.0, seed=53)
    pipe_mm = FeaturePipeline(
        {"mon_a": ["mean", "welch_psd"], "mon_b": ["fc_tril", "temporal_moments"]},
        fs={"mon_a": fs, "mon_b": 100.0},
        feature_params={"lo": 5.0, "hi": 35.0},
        welch_nperseg=16,
        welch_noverlap=8,
    )
    x_mm = pipe_mm.transform({"mon_a": (times_ms, ts_obs), "mon_b": (t_b, ts_b)})
    tgts_mm_tr = FeatureTarget.from_pipeline(
        pipe_mm,
        {"mon_a": (times_ms, ts_obs), "mon_b": (t_b, ts_b)},
        monitor_map={"mon_a": 0, "mon_b": 1},
    )
    tgts_mm_fl = FeatureTarget.from_pipeline(
        pipe_mm,
        x_mm[0],
        times={"mon_a": times_ms, "mon_b": t_b},
        trace_shape={"mon_a": ts_obs.shape, "mon_b": ts_b.shape},
        monitor_map={"mon_a": 0, "mon_b": 1},
    )
    assert len(tgts_mm_tr) == len(tgts_mm_fl) == 4
    assert [t.monitor_idx for t in tgts_mm_fl] == [0, 0, 1, 1]
    for ft_t, ft_f in zip(tgts_mm_tr, tgts_mm_fl):
        np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=2e-5, atol=2e-5)
        t_cur, d_cur = (times_ms, ts_obs) if ft_f.monitor_idx == 0 else (t_b, ts_b)
        l_mm, _ = ft_f.loss_and_cotangent(t_cur, d_cur, compute_grad=False)
        assert l_mm < 1e-10

    # 5. spatial_reduction ('mean', 'mean_std', 'roi_subset') in flat x_obs mode
    for sr, roi in [("mean", None), ("mean_std", None), ("roi_subset", [0, 2])]:
        sr_feats = ["mean", "welch_psd"] + (["fc_tril"] if sr != "mean" else [])
        pipe_sr = FeaturePipeline(
            sr_feats,
            voi_indices=[0],
            fs=fs,
            spatial_reduction=sr,
            roi_indices=roi,
            welch_nperseg=16,
            welch_noverlap=8,
        )
        x_sr = pipe_sr.transform((times_ms, ts_obs))
        tgts_sr_tr = FeatureTarget.from_pipeline(pipe_sr, (times_ms, ts_obs))
        tgts_sr_fl = FeatureTarget.from_pipeline(
            pipe_sr, x_sr[0], times=times_ms, trace_shape=ts_obs.shape
        )
        for ft_t, ft_f in zip(tgts_sr_tr, tgts_sr_fl):
            np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=2e-5, atol=2e-5)
            l_sr, _ = ft_f.loss_and_cotangent(times_ms, ts_obs, compute_grad=False)
            assert l_sr < 1e-10

    # 6. weights: dict, matching sequence, and wrong-length sequence ValueError
    pipe_w = FeaturePipeline(["mean", "welch_psd"], voi_indices=[0], fs=fs, welch_nperseg=16, welch_noverlap=8)
    x_w = pipe_w.transform((times_ms, ts_obs))
    tgts_wd = FeatureTarget.from_pipeline(
        pipe_w, x_w[0], times=times_ms, trace_shape=ts_obs.shape, weights={"mean": 2.5, "welch_psd": 0.4}
    )
    assert [t.weight for t in tgts_wd] == [pytest.approx(2.5), pytest.approx(0.4)]
    tgts_ws = FeatureTarget.from_pipeline(
        pipe_w, x_w[0], times=times_ms, trace_shape=ts_obs.shape, weights=[3.0, 0.7]
    )
    assert [t.weight for t in tgts_ws] == [pytest.approx(3.0), pytest.approx(0.7)]
    with pytest.raises(ValueError, match="weights sequence length"):
        FeatureTarget.from_pipeline(
            pipe_w, x_w[0], times=times_ms, trace_shape=ts_obs.shape, weights=[1.0, 2.0, 3.0]
        )

    # 7. Unequal windows_ms spectral features (welch_psd, psd_raw, spectral_coherence) in flat x_obs mode
    pipe_uw = FeaturePipeline(
        ["welch_psd", "psd_raw", "spectral_coherence"],
        voi_indices=[0],
        windows_ms=[(0.0, 120.0), (120.0, 480.0)],  # 30 samples (<64) vs 90 samples (>=64)
        feature_params={"lo": 5.0, "hi": 45.0},
        fs=fs,
        welch_nperseg=64,
        welch_noverlap=32,
        welch_log=True,
    )
    x_uw = pipe_uw.transform((times_ms, ts_obs))
    tgts_uw_tr = FeatureTarget.from_pipeline(pipe_uw, (times_ms, ts_obs))
    tgts_uw_fl = FeatureTarget.from_pipeline(
        pipe_uw, x_uw[0], times=times_ms, trace_shape=ts_obs.shape
    )
    assert len(tgts_uw_tr) == len(tgts_uw_fl) == 6
    assert tgts_uw_fl[0].target_value.shape[0] < tgts_uw_fl[1].target_value.shape[0]
    for ft_t, ft_f in zip(tgts_uw_tr, tgts_uw_fl):
        assert np.all(np.isfinite(ft_f.target_value))
        np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=2e-5, atol=2e-5)
        l_uw, _ = ft_f.loss_and_cotangent(times_ms, ts_obs, compute_grad=False)
        assert l_uw < 1e-10


# ---------------------------------------------------------------------------
# Group 4: InferencePrior Bridge, coerce_fit_priors, fit_params_from_prior, z mapping & Catalog
# ---------------------------------------------------------------------------


def test_group4_prior_families_transforms_and_z_roundtrip():
    marginals = [
        BoxUniform([0.05], [0.5], names=["u"]),
        Normal(mu=0.2, sigma=0.1, names=["n_id"]),
        Normal(mu=-2.0, sigma=0.3, names=["n_exp"], transforms=["exp"]),
        Normal(mu=0.1, sigma=0.4, names=["n_sp"], transforms=["softplus"]),
        LogNormal(mu=-1.5, sigma=0.4, names=["ln"]),
        Gamma(shape=2.5, rate=4.0, names=["gam"]),
        TruncatedNormal(mu=0.2, sigma=0.1, low=0.05, high=0.45, names=["tn"]),
    ]

    for m in marginals:
        pr = InferencePrior(param=m.names[0], marginal=m, weight=1.5)
        draw_th = float(np.asarray(m.sample(1, seed=17), dtype=np.float64).ravel()[0])
        phys = float(m.apply_transform(np.array([draw_th], dtype=np.float64))[0])
        nll, grad_num, _ = pr.nll_and_grad(np.array([phys], dtype=np.float64))
        assert np.isfinite(nll)
        fd = _fd_grad(lambda x: pr.nll_and_grad(x)[0], np.array([phys], dtype=np.float64), eps=1e-6)
        np.testing.assert_allclose(grad_num, fd, rtol=1e-4, atol=1e-4, err_msg=f"FD prior grad failed for {m.names[0]}")

        if isinstance(m, (BoxUniform, TruncatedNormal, LogNormal, Gamma)):
            nll_bad, g_bad, _ = pr.nll_and_grad(np.array([-10.0], dtype=np.float64))
            assert np.isinf(nll_bad) and g_bad[0] == 0.0

    # fit_params_from_prior + FitProblem + z_from_prior_samples / prior_samples_from_z
    prod = ProductPrior(
        [
            BoxUniform([0.1], [0.5], names=["ctx.I_o"]),
            Normal(mu=0.35, sigma=0.1, names=["ctx.intra.a"]),
            LogNormal(mu=-0.2, sigma=0.3, names=["ctx.w"]),
        ]
    )
    fparams, fpriors = fit_params_from_prior(prod)
    assert len(fparams) == len(fpriors) == 3
    coerced = coerce_fit_priors([prod])
    assert len(coerced) == 3

    net = _build_rww_network(n_nodes=3, coupling_a=0.35, cv=5.0)
    prob = FitProblem(
        net,
        targets=[FeatureTarget("mean", np.zeros(3))],
        params=fparams,
        priors=[prod],
        n_steps=10,
    )
    samples = prod.sample(6, seed=9)
    z_mat = prob.z_from_prior_samples(prod, samples)
    assert z_mat.shape == (6, prob.dim)
    samples_back = prob.prior_samples_from_z(prod, z_mat)
    np.testing.assert_allclose(samples_back, samples, rtol=1e-6, atol=1e-6)

    multi_res = [
        ScipyOptimizer("L-BFGS-B", maxiter=3).run(prob, z0=zk)
        for zk in z_mat[:2]
    ]
    res_ms = min(multi_res, key=lambda r: r.loss)
    assert np.isfinite(res_ms.loss)


def test_group4_transforms_analytical_nll_aliases_cv_min_and_catalog():
    # 1. Transformed marginals: BoxUniform([0], [1000], transforms=["softplus"]) -> SigmoidBox
    u_big_sp = BoxUniform([0.0], [1000.0], names=["u_sp"], transforms=["softplus"])
    fp_sp, pr_sp = fit_params_from_prior(u_big_sp)
    assert isinstance(fp_sp[0].bijector, SigmoidBox)
    assert fp_sp[0].bijector.lo == pytest.approx(np.log(2.0), rel=1e-6)
    assert fp_sp[0].bijector.hi == pytest.approx(1000.0, rel=1e-6)
    assert isinstance(pr_sp[0], InferencePrior)

    # phys > 30 stability for softplus in InferencePrior & _invert_prior_transform_1d
    n_sp_hi = Normal(mu=50.0, sigma=10.0, names=["x_sp"], transforms=["softplus"])
    ip_sp_hi = InferencePrior(param="x_sp", marginal=n_sp_hi)
    for phys_val in (45.0, 80.0):
        arr_p = np.array([phys_val], dtype=np.float64)
        nll_hi, g_hi, _ = ip_sp_hi.nll_and_grad(arr_p)
        assert np.isfinite(nll_hi) and np.all(np.isfinite(g_hi))
        fd_hi = _fd_grad(lambda x: ip_sp_hi.nll_and_grad(x)[0], arr_p, eps=1e-5)
        np.testing.assert_allclose(g_hi, fd_hi, rtol=1e-4, atol=1e-4)
        inv_v = _invert_prior_transform_1d("softplus", arr_p)
        fwd_p = n_sp_hi.apply_transform(inv_v)
        np.testing.assert_allclose(fwd_p, arr_p, rtol=1e-12, atol=1e-12)

    # Small positive Gamma(1.0, 1e4) mean=1e-4 preserved without clamping to 1e-3
    g_small = Gamma(shape=1.0, rate=1e4, names=["g_small"])
    fp_gs, _ = fit_params_from_prior(g_small)
    assert isinstance(fp_gs[0].bijector, Log)
    assert float(fp_gs[0].initial) == pytest.approx(1e-4, rel=1e-9)

    # Explicit out-of-bounds initial raises ValueError for SigmoidBox, Softplus, and Log
    with pytest.raises(ValueError, match="SigmoidBox"):
        fit_params_from_prior(BoxUniform([0.1], [0.5], names=["p"]), initial={"p": 0.9})
    with pytest.raises(ValueError, match="Softplus"):
        fit_params_from_prior(Normal(mu=1.0, sigma=0.5, names=["p"], transforms=["softplus"]), initial={"p": -0.2})
    with pytest.raises(ValueError, match="Log"):
        fit_params_from_prior(LogNormal(mu=0.0, sigma=0.5, names=["p"]), initial={"p": -0.1})

    # 2. Independent analytical NLL check: Normal(mu, sigma, transforms=["exp"]) vs scipy.stats.lognorm
    mu_ln, sig_ln = -1.2, 0.35
    n_exp = Normal(mu=mu_ln, sigma=sig_ln, names=["k"], transforms=["exp"])
    ip_exp = InferencePrior(param="k", marginal=n_exp, weight=1.0)
    for phys_x in (0.15, 0.4, 1.8):
        nll_got, g_got, _ = ip_exp.nll_and_grad(np.array([phys_x], dtype=np.float64))
        nll_ref = float(-sp_stats.lognorm.logpdf(phys_x, s=sig_ln, scale=np.exp(mu_ln)))
        assert nll_got == pytest.approx(nll_ref, rel=1e-12, abs=1e-12)
        g_ref = float((np.log(phys_x) - mu_ln) / (sig_ln ** 2 * phys_x) + 1.0 / phys_x)
        assert float(g_got[0]) == pytest.approx(g_ref, rel=1e-12, abs=1e-12)

    # 3. ProductPrior with transformed marginals roundtrip & FitProblem.evaluate FD gradient
    prod_tf = ProductPrior(
        [
            Normal(mu=-1.1, sigma=0.25, names=["ctx.I_o"], transforms=["exp"]),
            Normal(mu=-0.8, sigma=0.35, names=["ctx.intra.a"], transforms=["softplus"]),
            BoxUniform([0.6], [1.4], names=["ctx.w"]),
        ]
    )
    fp_tf, pr_tf = fit_params_from_prior(prod_tf)
    assert isinstance(fp_tf[0].bijector, Log)
    assert isinstance(fp_tf[1].bijector, Softplus)
    assert isinstance(fp_tf[2].bijector, SigmoidBox)
    net = _build_rww_network(n_nodes=3, coupling_a=0.35, cv=5.0)
    prob_tf = FitProblem(
        net,
        targets=[FeatureTarget("mean", np.array([0.1, 0.15, 0.12]))],
        params=fp_tf,
        priors=pr_tf,
        n_steps=8,
    )
    samps_tf = prod_tf.sample(4, seed=21)
    z_tf_2d = prob_tf.z_from_prior_samples(prod_tf, samps_tf)
    np.testing.assert_allclose(prob_tf.prior_samples_from_z(prod_tf, z_tf_2d), samps_tf, rtol=1e-6, atol=1e-6)
    z_tf_1d = prob_tf.z_from_prior_samples(prod_tf, samps_tf[0])
    np.testing.assert_allclose(prob_tf.prior_samples_from_z(prod_tf, z_tf_1d), samps_tf[0], rtol=1e-6, atol=1e-6)

    ev_tf = prob_tf.evaluate(z_tf_1d, compute_grad=True)
    assert np.isfinite(ev_tf.loss) and ev_tf.prior_loss != 0.0
    fd_tf = _fd_grad(lambda zv: prob_tf.evaluate(zv, compute_grad=False).loss, z_tf_1d, eps=1e-3)
    np.testing.assert_allclose(ev_tf.grad_z, fd_tf, rtol=2e-3, atol=1e-4)

    # 4. Classic bare parameter name "a" + cross-aliased prior ("a" vs "model.a" and vice versa)
    sim_c = _make_classic_simulator(n_nodes=3, speed=5.0)
    for param_path, prior_path in [("a", "model.a"), ("model.a", "a")]:
        pr_alias = Normal(mu=0.1, sigma=0.2, names=[prior_path])
        prob_al = FitProblem(
            sim_c,
            targets=[FeatureTarget("mean", np.zeros(3))],
            params=[FitParameter(param_path, bounds=(-1.0, 1.0))],
            priors=[pr_alias],
            n_steps=6,
        )
        z0_al = prob_al.initial_z() + 0.15
        ev_al = prob_al.evaluate(z0_al, compute_grad=True)
        assert np.isfinite(ev_al.loss) and ev_al.prior_loss > 0.0
        fd_al = _fd_grad(lambda zv: prob_al.evaluate(zv, compute_grad=False).loss, z0_al, eps=1e-3)
        np.testing.assert_allclose(ev_al.grad_z, fd_al, rtol=2e-3, atol=1e-4)

    # 5. proj_cv cv_min inferred from positive SigmoidBox bijector (without explicit bounds/cv_min)
    prob_cv_bij = FitProblem(
        net,
        targets=[FeatureTarget("mean", np.zeros(3))],
        params=[FitParameter("ctx.intra.cv", initial=4.0, bijector=SigmoidBox(1.5, 10.0))],
        n_steps=6,
    )
    assert float(prob_cv_bij.net_spec.projections[0].cv_min) == pytest.approx(1.5, rel=1e-6)

    # 6. ParamsCatalog.pretty() / __str__() and available_inference_params across simulator configs
    sim_full = _make_classic_simulator(
        n_nodes=3, speed=5.0, stochastic=True, with_stimulus=True
    )
    mon_obs = monitors.EEG(period=1.0, obsnoise=noise.Additive(nsig=np.array([1e-3])))
    cat_full = available_inference_params(sim_full, monitors=[mon_obs])
    assert isinstance(cat_full, ParamsCatalog)
    assert "cv" in cat_full["coupling"] and "conduction_speed" in cat_full["coupling"]
    assert "connectivity.cv" in cat_full["projection"]
    assert "stim.scale" in cat_full["stimulus"] and "stimulus.scale" in cat_full["stimulus"]
    assert "noise_scale" in cat_full["noise"] and "nsig" in cat_full["noise"]
    assert any(p.startswith("nsig.") for p in cat_full["noise"])
    assert any(p.endswith(".obsnoise_scale") for p in cat_full["noise"])

    pretty_s = cat_full.pretty(width=72, annotate=True)
    assert str(cat_full) == cat_full.pretty()
    assert "Available inference parameters:" in pretty_s
    assert "(conduction velocity)" in pretty_s
    pretty_no_ann = cat_full.pretty(annotate=False)
    assert "(conduction velocity)" not in pretty_no_ann

    class _DummyPrinter:
        def __init__(self):
            self.buf = []

        def text(self, s):
            self.buf.append(s)

    dp = _DummyPrinter()
    cat_full._repr_pretty_(dp, cycle=False)
    assert "".join(dp.buf) == cat_full.pretty()
    dp_cyc = _DummyPrinter()
    cat_full._repr_pretty_(dp_cyc, cycle=True)
    assert "".join(dp_cyc.buf) == "{...}"

    # Zero-delay classic simulator omits cv / conduction_speed / connectivity.cv and renders empty sections
    sim_nodelay = _make_classic_simulator(n_nodes=3, speed=5.0, zero_delays=True)
    cat_nd = available_inference_params(sim_nodelay)
    flat_nd = {p for ps in cat_nd.values() for p in ps}
    assert "cv" not in flat_nd and "conduction_speed" not in flat_nd and "connectivity.cv" not in flat_nd
    assert "(none)" in cat_nd.pretty()


# ---------------------------------------------------------------------------
# Group 5: Classic & Mosaic MC Lowering, conduction_speed / cv & Catalog
# ---------------------------------------------------------------------------


def test_group5_mc_cv_lowering_and_invalid_cv_safety():
    sim_classic = _make_classic_simulator(n_nodes=3, speed=5.0)
    cat_c = available_inference_params(sim_classic)
    assert isinstance(cat_c, ParamsCatalog)
    flat_c = {p for ps in cat_c.values() for p in ps}
    assert "cv" in flat_c and "coupling_a" in flat_c and "connectivity.cv" in flat_c

    pipe = FeaturePipeline(["mean", "var"], fs=2000.0)
    prior_bad = ProductPrior(
        [
            BoxUniform([-2.0], [6.0], names=["cv"]),
            BoxUniform([0.02], [0.1], names=["coupling_a"]),
        ]
    )

    # C++ MonteCarloSweepRunner with invalid cv draws (negative / tiny)
    bank_cpp = sample_prior_predictive(
        sim_classic,
        prior_bad,
        ["cv", "coupling_a"],
        pipe,
        n_sims=12,
        seed=2,
        simulation_length=40.0,
        discard_invalid=False,
        backend="cpp",
    )
    assert bank_cpp.valid_mask.shape == (12,)
    assert np.any(~bank_cpp.valid_mask)
    assert np.any(bank_cpp.valid_mask)
    assert np.all(np.isfinite(bank_cpp.features[bank_cpp.valid_mask]))

    # Python MC fallback with mixed invalid cv draws
    bank_py = sample_prior_predictive(
        sim_classic,
        prior_bad,
        ["cv", "coupling_a"],
        pipe,
        n_sims=8,
        seed=2,
        simulation_length=40.0,
        discard_invalid=True,
        backend="numpy",
    )
    assert bank_py.theta.shape[0] == bank_py.features.shape[0] == int(np.sum(bank_py.valid_mask))
    assert np.all(np.isfinite(bank_py.features))

    # Mosaic NetworkSet with <proj>.cv + available_inference_params
    net_m = _build_rww_network(n_nodes=3, coupling_a=0.35, cv=5.0)
    cat_m = available_inference_params(net_m)
    assert isinstance(cat_m, ParamsCatalog)
    flat_m = {p for ps in cat_m.values() for p in ps}
    assert any(k.endswith(".cv") for k in flat_m)
    proj_cv_key = next(k for k in flat_m if k.endswith(".cv"))
    prior_m = ProductPrior(
        [
            BoxUniform([-1.0], [8.0], names=[proj_cv_key]),
            BoxUniform([0.25], [0.45], names=["ctx.I_o"]),
        ]
    )
    bank_m = sample_prior_predictive(
        net_m,
        prior_m,
        [proj_cv_key, "ctx.I_o"],
        FeaturePipeline(["mean"], fs=2000.0),
        n_sims=10,
        seed=4,
        simulation_length=40.0,
        monitors=[monitors.Raw()],
        discard_invalid=False,
        backend="cpp",
    )
    assert np.any(~bank_m.valid_mask)
    assert np.any(bank_m.valid_mask)


def test_group5_proj_cv_broadcast_tiny_cv_and_extra_targets():
    # 1. McOverrideTarget.extra_target_indices setter accepts None and NumPy arrays
    ov_tgt = _cpp.infer.McOverrideTarget(
        target=_cpp.ir.OverrideTarget.ProjectionCv,
        target_idx=0,
        extra_target_indices=np.array([1, 2], dtype=np.int32),
    )
    assert list(ov_tgt.extra_target_indices) == [1, 2]
    ov_tgt.extra_target_indices = None
    assert list(ov_tgt.extra_target_indices) == []
    ov_tgt.extra_target_indices = np.array([3, 1, 2], dtype=np.int64)
    assert list(ov_tgt.extra_target_indices) == [3, 1, 2]
    ov_none = _cpp.infer.McOverrideTarget(
        target=_cpp.ir.OverrideTarget.ProjectionCv,
        target_idx=0,
        extra_target_indices=None,
    )
    assert list(ov_none.extra_target_indices) == []

    # 2. Multi-projection 2-subnet Mosaic NetworkSet sweeping "cv" / "conduction_speed"
    net2 = _build_two_subnet_multi_proj_network(dt=0.5, cv=4.0)
    pipe2 = FeaturePipeline(["mean", "var"], fs=1000.0)
    mons2 = [monitors.Raw(period=1.0)]

    for alias in ("cv", "conduction_speed"):
        _, ovs_alias, _, _ = compile_simulator_for_mc(
            net2, [alias], pipe2, simulation_length=30.0, monitors=mons2
        )
        assert len(ovs_alias) == 1
        assert ovs_alias[0].target == _cpp.ir.OverrideTarget.ProjectionCv
        all_targets = {int(ovs_alias[0].target_idx)} | {int(i) for i in ovs_alias[0].extra_target_indices}
        assert len(all_targets) == 4  # 2 intra + 2 inter projections

        # Parity between backend="cpp" and backend="numpy" at matching cv draws
        p_slow = ProductPrior([BoxUniform([1.2], [1.2 + 1e-5], names=[alias])])
        p_fast = ProductPrior([BoxUniform([12.0], [12.0 + 1e-5], names=[alias])])
        b_slow_cpp = sample_prior_predictive(
            net2, p_slow, [alias], pipe2, n_sims=2, seed=7, simulation_length=30.0, monitors=mons2, backend="cpp"
        )
        b_slow_np = sample_prior_predictive(
            net2, p_slow, [alias], pipe2, n_sims=2, seed=7, simulation_length=30.0, monitors=mons2, backend="numpy"
        )
        b_fast_cpp = sample_prior_predictive(
            net2, p_fast, [alias], pipe2, n_sims=2, seed=7, simulation_length=30.0, monitors=mons2, backend="cpp"
        )
        b_fast_np = sample_prior_predictive(
            net2, p_fast, [alias], pipe2, n_sims=2, seed=7, simulation_length=30.0, monitors=mons2, backend="numpy"
        )
        assert np.all(b_slow_cpp.valid_mask) and np.all(b_slow_np.valid_mask)
        assert np.all(b_fast_cpp.valid_mask) and np.all(b_fast_np.valid_mask)
        np.testing.assert_allclose(b_slow_cpp.features, b_slow_np.features, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(b_fast_cpp.features, b_fast_np.features, rtol=1e-4, atol=1e-4)
        # Varying valid cv draws must actually change simulated outputs
        assert not np.allclose(b_slow_cpp.features, b_fast_cpp.features, rtol=1e-3, atol=1e-4)
        assert not np.allclose(b_slow_np.features, b_fast_np.features, rtol=1e-3, atol=1e-4)

    # 3. Tiny-positive cv draws (all-invalid) safely guarded in both C++ and Python without OOM
    prior_tiny = ProductPrior([BoxUniform([1e-12], [1e-8], names=["cv"])])
    sim_classic = _make_classic_simulator(n_nodes=3, speed=5.0)
    pipe_c = FeaturePipeline(["mean", "var"], fs=2000.0)
    for target_sim, p_use, m_use in [(sim_classic, pipe_c, None), (net2, pipe2, mons2)]:
        for be in ("cpp", "numpy"):
            bank_tiny = sample_prior_predictive(
                target_sim,
                prior_tiny,
                ["cv"],
                p_use,
                n_sims=4,
                chunk_size=2,
                seed=3,
                simulation_length=20.0,
                monitors=m_use,
                discard_invalid=False,
                backend=be,
            )
            assert bank_tiny.valid_mask.shape == (4,)
            assert not np.any(bank_tiny.valid_mask)
            assert bank_tiny.n_valid == 0
            assert bank_tiny.features.shape[0] == 4

    # 4. Deferred recovery when chunk 0 is all-invalid (tiny positive cv) and chunk 1 has valid draws
    # Deterministic log-space prior that yields tiny positive cv (~1e-10) mixed with valid cv (~1..10)
    prior_mixed = ProductPrior([Normal(mu=-12.0, sigma=10.0, names=["cv"], transforms=["exp"])])
    # Pick a seed for Python where chunk 0 (indices 0,1) are tiny (<1e-6) and later draws are valid (>=0.5)
    seed_py = None
    for cand in range(200):
        draws = prior_mixed.apply_transform(prior_mixed.sample(8, rng=np.random.default_rng(cand))).ravel()
        if np.all(draws[:2] < 1e-6) and np.any(draws[2:] >= 0.5):
            seed_py = cand
            break
    assert seed_py is not None

    bank_def_py = sample_prior_predictive(
        sim_classic,
        prior_mixed,
        ["cv"],
        pipe_c,
        n_sims=8,
        chunk_size=2,
        seed=seed_py,
        simulation_length=20.0,
        discard_invalid=False,
        backend="numpy",
    )
    assert not np.any(bank_def_py.valid_mask[:2])  # chunk 0 all-invalid
    assert np.any(bank_def_py.valid_mask[2:])  # later chunk recovers valid draws
    assert bank_def_py.features.shape == (8, 6)  # 2 features x 3 nodes
    assert np.all(np.isfinite(bank_def_py.features[bank_def_py.valid_mask]))

    # Same deferred-recovery check on C++ backend with chunk_size=2
    seed_cpp = None
    for cand in range(200):
        draws = np.asarray(prior_mixed.sample(12, seed=cand)).ravel()
        if np.all(draws[:2] <= 0.0) and np.any(draws[2:] > 1.0):
            seed_cpp = cand
            break
    assert seed_cpp is not None

    bank_def_cpp = sample_prior_predictive(
        sim_classic,
        prior_mixed,
        ["cv"],
        pipe_c,
        n_sims=12,
        chunk_size=2,
        seed=seed_cpp,
        simulation_length=20.0,
        discard_invalid=False,
        backend="cpp",
    )
    assert not np.any(bank_def_cpp.valid_mask[:2])  # chunk 0 all-invalid in C++ MC too
    assert np.any(bank_def_cpp.valid_mask[2:])
    assert bank_def_cpp.features.shape == (12, 6)
    assert np.all(np.isfinite(bank_def_cpp.features[bank_def_cpp.valid_mask]))


def test_cpp_feature_registry_and_from_options_parity():
    """Verify Tier 1a/1b C++ FeatureRegistry, FeatureParams.from_options, list_equations, and InferencePrior parity."""
    from tvb.inference import features_pipeline as fp_mod
    from tvb.simulator.backend import feature_schema as fs_mod
    from tvb.simulator.backend.cpp import CppBackend, ir_adapters

    ir = _cpp.ir

    # 1. 1:1 parity across FeatureSpec schema fields and canonical aliases
    cpp_specs = {sp.canonical_name: sp for sp in ir.list_features()}
    py_specs = fs_mod._PY_FEATURE_SPECS
    assert set(cpp_specs) == set(py_specs)
    assert len(cpp_specs) == 52
    for name, py_sp in py_specs.items():
        c_sp = cpp_specs[name]
        assert bool(c_sp.supports_pipeline) == bool(py_sp.supports_pipeline)
        assert bool(c_sp.supports_fit_target) == bool(py_sp.supports_fit_target)
        assert bool(c_sp.is_differentiable) == bool(py_sp.is_differentiable)
        assert int(c_sp.min_space) == int(py_sp.min_space)
        assert c_sp.differentiable_alternative == py_sp.differentiable_alternative
        assert c_sp.name == c_sp.canonical_name

    assert dict(ir.feature_aliases()) == dict(fs_mod._PY_CANONICAL_ALIASES)
    assert set(fs_mod._PY_CANONICAL_ALIASES) == {
        "mean_abs_dev",
        "kuramoto",
        "coherence",
        "fc_corrcoef_tril",
    }

    # Check derived Python registries stay exact
    expected_online = frozenset(
        sp.canonical_name for sp in cpp_specs.values() if sp.supports_online
    )
    assert CppBackend._ONLINE_FEATURE_NAMES == expected_online
    assert len(expected_online) == 44
    assert ir_adapters._WELCH_FEATURES == frozenset(
        sp.canonical_name
        for sp in cpp_specs.values()
        if sp.supports_online and (sp.is_welch or sp.is_coherence)
    )
    assert ir_adapters._FS_DEPENDENT_FEATURES == frozenset(
        sp.canonical_name
        for sp in cpp_specs.values()
        if sp.supports_online and sp.scales_with_fs
    )
    assert fp_mod._SCALAR_FEATURES == fp_mod._PY_SCALAR_FEATURES

    # Welch window C++ <-> Python parity
    for n_time in (1, 16, 128, 256, 1000):
        for nperseg in (32, 256, 512):
            for noverlap in (-1, 0, 15, 300):
                assert ir.resolve_welch_window(
                    n_time, nperseg, noverlap
                ) == fs_mod._py_resolve_welch_window(n_time, nperseg, noverlap)

    # 2. FeatureParams.from_options parity & validation
    fp_def = ir.FeatureParams.from_options()
    assert fp_def.fc_shrinkage == pytest.approx(DEFAULT_FC_SHRINKAGE)
    assert fp_def.welch_nperseg == fs_mod.DEFAULT_WELCH_NPERSEG
    assert fp_def.welch_noverlap == fs_mod.DEFAULT_WELCH_NOVERLAP
    assert fp_def.welch_log is fs_mod.DEFAULT_WELCH_LOG
    assert fp_def.soft_peak_temp == pytest.approx(fs_mod.DEFAULT_SOFT_PEAK_TEMP)

    fp_alias = ir.FeatureParams.from_options(
        {
            "band": (8.0, 12.0),
            "shrinkage": 0.12,
            "nperseg": 128,
            "noverlap": 64,
            "log_psd": True,
            "temp": 0.25,
            "window_len": 40,
            "window_step": 10,
            "fs": 500.0,
        },
        features=["band_coherence"],
    )
    assert fp_alias.has_band is True
    assert fp_alias.lo == pytest.approx(8.0)
    assert fp_alias.hi == pytest.approx(12.0)
    assert fp_alias.fc_shrinkage == pytest.approx(0.12)
    assert fp_alias.welch_nperseg == 128
    assert fp_alias.welch_noverlap == 64
    assert fp_alias.welch_log is True
    assert fp_alias.soft_peak_temp == pytest.approx(0.25)
    assert fp_alias.fcd_win_samples == 40
    assert fp_alias.fcd_step_samples == 10
    assert fp_alias.fs == pytest.approx(500.0)

    # Surrogates does not map `temp` -> `soft_peak_temp`
    fp_surr = ir.FeatureParams.from_options(
        {"feature": "surrogates", "temp": 2.0, "soft_peak_temp": 0.35},
        features=["surrogates"],
    )
    assert fp_surr.soft_peak_temp == pytest.approx(0.35)

    # Conflicts & validation errors
    with pytest.raises(ValueError, match="Conflicting feature options"):
        ir.FeatureParams.from_options({"fc_shrinkage": 0.05, "shrinkage": 0.2})
    with pytest.raises(ValueError, match="Conflicting feature options"):
        ir.FeatureParams.from_options({"welch_nperseg": 128, "nperseg": 256})
    with pytest.raises(ValueError, match="fs must be finite and > 0"):
        ir.FeatureParams.from_options({"fs": 0.0}, features=["welch_psd"])
    with pytest.raises(TypeError):
        ir.FeatureParams.from_options("invalid")

    # 3. list_equations() & Balloon-Windkessel nominal defaults
    eq_list = ir.list_equations()
    assert len(eq_list) == 17
    assert len(ir_adapters._EQUATION_PARAM_TABLE) == 17
    for eq in eq_list:
        nm, pnames, pdefs = ir_adapters._EQUATION_PARAM_TABLE[eq.name]
        assert nm == eq.name
        assert pnames == tuple(eq.param_names)
        assert pdefs == tuple(eq.param_defaults)
    assert dict(ir_adapters._BW_PARAM_DEFAULTS) == dict(
        _cpp.balloon_windkessel_nominal_params()
    )

    # 4. InferencePrior C++ physical_nll_and_grad parity across transforms vs FD
    priors_to_check = [
        ("identity", TruncatedNormal(0.4, 0.3, -1.0, 2.0, name="g", transform="identity"), 0.55),
        ("exp", Normal(-0.5, 0.6, name="g", transform="exp"), 0.72),
        ("softplus", BoxUniform([-1.5], [1.5], names=["g"], transforms=["softplus"]), 0.85),
    ]
    eps = 1e-6
    for _tk, marg, x0 in priors_to_check:
        ip = InferencePrior(param="g", marginal=marg, weight=1.7)
        assert ip._cpp_spec is not None
        nll, grad, _ = ip.nll_and_grad(np.array([x0], dtype=np.float64))
        nll_p, _, _ = ip.nll_and_grad(np.array([x0 + eps], dtype=np.float64))
        nll_m, _, _ = ip.nll_and_grad(np.array([x0 - eps], dtype=np.float64))
        fd = (nll_p - nll_m) / (2.0 * eps)
        np.testing.assert_allclose(grad[0], fd, rtol=1e-6, atol=1e-7)
        assert np.isfinite(nll)


def test_import_order_sys_modules_monkeypatch_and_has_band_parity(monkeypatch):
    """Regression checks for lazy cpp.__init__, import isolation, MonkeyPatch, sys.modules=None, and has_band."""
    import subprocess
    import sys
    import textwrap

    for lead_import, block_fw in (
        ("import tvb.simulator.backend.feature_schema as lead_mod", False),
        ("import tvb.inference as lead_mod", True),
    ):
        block_snippet = (
            "class _BlockFw:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname in ('tvb.interfaces', 'tvb.core') or fullname.startswith(('tvb.interfaces.', 'tvb.core.')):\n"
            "            raise ImportError(fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockFw())\n"
            if block_fw
            else ""
        )
        script = textwrap.dedent(
            f"""
            import sys
            import pytest

            """
        ) + block_snippet + textwrap.dedent(
            f"""
            {lead_import}

            forbidden = (
                "tvb.simulator.backend.cpp.backend",
                "tvb.simulator.backend.cpp.ir_adapters",
                "tvb.simulator.mosaic",
                "tvb.simulator.fit",
                "tvb.interfaces",
                "tvb.core",
                "matplotlib",
                "torch",
                "sbi",
                "emcee",
                "tqdm",
                "tvb_storage",
            )
            leaked = [
                m for m in sys.modules
                if any(m == b or m.startswith(b + ".") for b in forbidden)
            ]
            assert not leaked, f"Leaked forbidden modules on import: {{leaked}}"

            import tvb.simulator.backend.cpp as cpp_pkg
            assert hasattr(cpp_pkg, "_cpp"), "cpp package must bind _cpp attribute"
            import tvb.simulator.backend.cpp._cpp
            assert tvb.simulator.backend.cpp._cpp is cpp_pkg._cpp
            assert tvb.simulator.backend.cpp._cpp is sys.modules["tvb.simulator.backend.cpp._cpp"]

            # Lazy exports remain 100% compatible without triggering backend/ir_adapters before access
            assert "tvb.simulator.backend.cpp.backend" not in sys.modules
            assert "tvb.simulator.backend.cpp.ir_adapters" not in sys.modules

            mp = pytest.MonkeyPatch()
            called = []
            orig_cf = cpp_pkg._cpp.compute_features

            def _fake_cf(*args, **kwargs):
                called.append(True)
                return orig_cf(*args, **kwargs)

            mp.setattr("tvb.simulator.backend.cpp._cpp.compute_features", _fake_cf)
            assert cpp_pkg._cpp.compute_features is _fake_cf
            mp.undo()
            assert cpp_pkg._cpp.compute_features is orig_cf

            for attr in ("CppBackend", "CompiledCppSim", "SweepResult", "eval_model_dfun"):
                assert attr in cpp_pkg.__all__
                assert hasattr(cpp_pkg, attr)
            try:
                getattr(cpp_pkg, "_nonexistent_cpp_attr")
            except AttributeError:
                pass
            else:
                raise AssertionError("Expected AttributeError for unknown cpp attribute")
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    from tvb.inference import features_pipeline as fp_mod
    from tvb.simulator.backend import feature_schema as fs_mod

    # Blocking tvb.simulator.backend.cpp or ._cpp in sys.modules triggers pure-Python fallbacks cleanly
    _, ts_4d = _make_oscillatory_4d(T=64, N=3, fs=250.0, seed=13)
    for blocked_key in ("tvb.simulator.backend.cpp", "tvb.simulator.backend.cpp._cpp"):
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, blocked_key, None)
            assert fs_mod._get_cpp_ir() is None
            assert fp_mod._get_cpp() is None
            assert feat_mod._get_cpp_ir() is None
            assert feat_mod._get_cpp_compute_features() is None
            assert feat_mod._get_cpp_compute_features_v2() is None
            fb = dict(
                feat_mod.compute_features(
                    ts_4d,
                    ["mean", "welch_psd", "band_coherence"],
                    fs=250.0,
                    lo=5.0,
                    hi=30.0,
                    welch_nperseg=16,
                    welch_noverlap=8,
                )
            )
            assert set(fb) == {"mean", "welch_psd", "band_coherence"}
            assert all(np.all(np.isfinite(v)) for v in fb.values())

    # Pure-Python has_band parity: has_band=False disables lo/hi filtering; has_band=True requires both lo and hi
    base_kw = dict(use_cpp=False, fs=250.0, welch_nperseg=16, welch_noverlap=8)
    full_res = dict(
        feat_mod.compute_features(
            ts_4d, ["welch_psd", "band_coherence", "spectrum_auc"], **base_kw
        )
    )
    noband_res = dict(
        feat_mod.compute_features(
            ts_4d,
            ["welch_psd", "band_coherence", "spectrum_auc"],
            lo=5.0,
            hi=25.0,
            has_band=False,
            **base_kw,
        )
    )
    for fname in ("welch_psd", "band_coherence", "spectrum_auc"):
        np.testing.assert_allclose(noband_res[fname], full_res[fname], rtol=1e-12, atol=1e-12)

    for use_cpp_flag in (True, False):
        for bad_band_kw in ({"has_band": True}, {"has_band": True, "lo": 5.0}):
            with pytest.raises(ValueError, match="has_band"):
                feat_mod.compute_features(
                    ts_4d,
                    ["welch_psd"],
                    use_cpp=use_cpp_flag,
                    fs=250.0,
                    welch_nperseg=16,
                    welch_noverlap=8,
                    **bad_band_kw,
                )

    # _estimate_spec_dim returns -1 for unknown names and aliases / non-pipeline features
    class _DummyCm:
        n_voi = 1
        n_space = 3
        n_out_modes = 1

    pipe_dim = FeaturePipeline(["mean"])
    for bad_name in (
        "unknown_feature_xyz",
        "mean_abs_dev",
        "kuramoto",
        "coherence",
        "fc_corrcoef_tril",
        "surrogates",
    ):
        assert pipe_dim._estimate_spec_dim(_DummyCm(), [bad_name], None) == -1


def test_multidt_sweep_order_stats_chunk3_retain_traces_and_offline_parity():
    """Verify multi-dt CppBackend.sweep order stats with chunk_size=3 and retain_traces=False vs True & NumPy."""
    from tvb.simulator.backend.cpp import CppBackend

    w_sc = sp.csr_matrix(
        np.array([[0.0, 0.3, 0.15], [0.25, 0.0, 0.2], [0.1, 0.35, 0.0]], dtype=np.float64)
    )
    l_sc = sp.csr_matrix(
        (np.full(w_sc.nnz, 4.0), w_sc.indices, w_sc.indptr), shape=w_sc.shape
    )
    sn_fast = Subnetwork(
        name="fast",
        nnodes=3,
        model=models.Generic2dOscillator(a=np.array([-0.4])),
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.05]), noise_seed=17)
        ),
        projections=[
            IntraProjection(
                weights=w_sc,
                lengths=l_sc,
                cv=4.0,
                dt=0.5,
                cfun=mosaic_coupling.Linear(a=np.array([0.1])),
                source_cvar=np.r_[0],
                target_cvar=np.r_[0],
            )
        ],
    ).configure()
    sn_slow = Subnetwork(
        name="slow",
        nnodes=3,
        model=models.Generic2dOscillator(a=np.array([-0.4])),
        scheme=integrators.HeunStochastic(
            dt=1.0, noise=noise.Additive(nsig=np.array([0.05]), noise_seed=29)
        ),
        projections=[
            IntraProjection(
                weights=w_sc.copy(),
                lengths=l_sc.copy(),
                cv=4.0,
                dt=1.0,
                cfun=mosaic_coupling.Linear(a=np.array([0.1])),
                source_cvar=np.r_[0],
                target_cvar=np.r_[0],
            )
        ],
    ).configure()
    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[]).configure()
    ic = [
        np.full((2, 3, 1), 0.15, dtype=np.float32),
        np.full((2, 3, 1), -0.15, dtype=np.float32),
    ]
    pgrid = {"fast.a": [-0.4, -0.2]}
    order_feats = ["median", "mad", "median_abs_dev", "iqr", "entropy"]

    cb_drop = CppBackend().sweep(
        ns,
        pgrid,
        nstep=60,
        chunk_size=3,
        retain_traces=False,
        features=order_feats,
        initial_states=ic,
        seed=77,
        width=4,
    )
    cb_keep = CppBackend().sweep(
        ns,
        pgrid,
        nstep=60,
        chunk_size=3,
        retain_traces=True,
        features=order_feats,
        initial_states=ic,
        seed=77,
        width=4,
    )
    assert not cb_drop.tavg
    t_ms = np.asarray(cb_keep.times, dtype=np.float64)

    for sname in ("fast", "slow"):
        tr = np.asarray(cb_keep.tavg[sname], dtype=np.float64)
        assert tr.shape == (2, 20, 1, 3, 1)
        for k in order_feats:
            onl_drop = np.asarray(cb_drop.online_features[sname][k], dtype=np.float64)
            onl_keep = np.asarray(cb_keep.online_features[sname][k], dtype=np.float64)
            np.testing.assert_allclose(onl_drop, onl_keep, rtol=1e-5, atol=1e-5)

            offline_rows = []
            for si in range(tr.shape[0]):
                val_si = dict(
                    feat_mod.compute_features(
                        tr[si], [k], use_cpp=False, times_ms=t_ms
                    )
                )[k]
                arr_si = np.asarray(val_si, dtype=np.float64)
                if arr_si.shape[-1] == 1:
                    arr_si = arr_si[..., 0]
                offline_rows.append(arr_si)
            offline_ref = np.stack(offline_rows, axis=0)
            assert onl_drop.shape == offline_ref.shape
            assert np.all(np.isfinite(onl_drop))
            np.testing.assert_allclose(onl_drop, offline_ref, rtol=1e-5, atol=1e-5)

        assert not np.allclose(
            cb_drop.online_features[sname]["mad"],
            cb_drop.online_features[sname]["median_abs_dev"],
        )


def test_shared_marginal_product_prior_mutation_isolation_and_bounds():
    """Verify ProductPrior clones marginals, syncs to_dict() after names mutation, and validates spans."""
    from tvb.inference.priors import prior_from_dict

    u = BoxUniform([-1.0], [1.0], names=["orig"], transforms=["identity"])
    pp = ProductPrior([u, u], names=["a", "b"], transforms=["identity", "exp"])

    # Original caller-owned marginal and sibling marginals remain isolated
    assert u.names == ["orig"] and u.transforms == ["identity"]
    assert pp.marginals[0] is not u and pp.marginals[1] is not u
    assert pp.marginals[0] is not pp.marginals[1]
    assert pp.marginals[0].names == ["a"] and pp.marginals[0].transforms == ["identity"]
    assert pp.marginals[1].names == ["b"] and pp.marginals[1].transforms == ["exp"]

    fp, fpriors = fit_params_from_prior(pp)
    assert [p.path for p in fp] == ["a", "b"]
    assert isinstance(fp[0].bijector, SigmoidBox)
    assert fp[0].bijector.lo == pytest.approx(-1.0)
    assert fp[0].bijector.hi == pytest.approx(1.0)
    assert isinstance(fp[1].bijector, SigmoidBox)
    assert fp[1].bijector.lo == pytest.approx(np.exp(-1.0))
    assert fp[1].bijector.hi == pytest.approx(np.exp(1.0))
    assert [pr.param for pr in fpriors] == ["a", "b"]
    assert fpriors[0].marginal.transforms == ["identity"]
    assert fpriors[1].marginal.transforms == ["exp"]

    # Mutate pp.names after construction -> to_dict(), prior_from_dict(), and fit_params_from_prior() stay in sync
    pp.names = ["alpha", "beta"]
    d = pp.to_dict()
    assert d["names"] == ["alpha", "beta"]
    assert [sd["name"] for sd in d["dims"]] == ["alpha", "beta"]
    assert [sd["transform"] for sd in d["dims"]] == ["identity", "exp"]
    pp_rt = prior_from_dict(d)
    assert pp_rt.names == ["alpha", "beta"] and pp_rt.transforms == ["identity", "exp"]
    fp_mut, fpriors_mut = fit_params_from_prior(pp)
    assert [p.path for p in fp_mut] == ["alpha", "beta"]
    assert [pr.param for pr in fpriors_mut] == ["alpha", "beta"]

    # Overflowing spans and adjacent float64 endpoints raise ValueError upfront
    for bad_lo, bad_hi in [
        ([-1e308], [1e308]),
        ([1.0], [float(np.nextafter(1.0, 2.0))]),
    ]:
        with pytest.raises(ValueError):
            BoxUniform(bad_lo, bad_hi)
        with pytest.raises(ValueError):
            TruncatedNormal(0.0, 1.0, bad_lo, bad_hi)


def test_inference_prior_nll_and_grad_edge_cases_cpp_numpy_parity(monkeypatch):
    """Verify InferencePrior.nll_and_grad parity for weight=0, 2D/empty slices, dynamic transform, and pickle/deepcopy."""
    import copy
    import pickle

    marg = BoxUniform([0.1], [2.0], names=["g"], transforms=["identity"])
    ip_w0 = InferencePrior(param="g", marginal=marg, weight=0.0)
    assert ip_w0._cpp_spec is not None

    # 1. weight=0.0 parity (in-support -> 0, out-of-support -> inf)
    for slice_arr, exp_inf in [
        (np.array([0.8], dtype=np.float64), False),
        (np.array([-0.5], dtype=np.float64), True),
        (np.array([[0.5, 1.1], [0.7, 1.4]], dtype=np.float64), False),
        (np.array([[0.5, 1.1], [0.7, 3.0]], dtype=np.float64), True),
    ]:
        nll_c, g_c, _ = ip_w0.nll_and_grad(slice_arr)
        with monkeypatch.context() as mp:
            mp.setattr("tvb.inference.priors._get_cpp_infer", lambda: None)
            nll_p, g_p, _ = ip_w0.nll_and_grad(slice_arr)
        assert bool(np.isinf(nll_c)) is exp_inf
        assert bool(np.isinf(nll_p)) is exp_inf
        assert g_c.shape == slice_arr.shape and g_p.shape == slice_arr.shape
        np.testing.assert_array_equal(g_c, 0.0)
        np.testing.assert_array_equal(g_p, 0.0)
        if not exp_inf:
            assert nll_c == 0.0 and nll_p == 0.0

    # 2. 2D and empty theta_slice parity with weight != 0
    ip_w = InferencePrior(
        param="g",
        marginal=Normal(0.0, 0.5, name="g", transform="exp"),
        weight=1.4,
    )
    th_2d = np.array([[0.5, 0.8], [1.1, 1.4]], dtype=np.float64)
    nll_2d_c, g_2d_c, _ = ip_w.nll_and_grad(th_2d)
    with monkeypatch.context() as mp:
        mp.setattr("tvb.inference.priors._get_cpp_infer", lambda: None)
        nll_2d_p, g_2d_p, _ = ip_w.nll_and_grad(th_2d)
    assert g_2d_c.shape == (2, 2) and g_2d_p.shape == (2, 2)
    assert nll_2d_c == pytest.approx(nll_2d_p, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(g_2d_c, g_2d_p, rtol=1e-12, atol=1e-12)

    for empty_arr in (
        np.empty((0,), dtype=np.float64),
        np.empty((0, 2), dtype=np.float64),
    ):
        nll_ec, g_ec, _ = ip_w.nll_and_grad(empty_arr)
        with monkeypatch.context() as mp:
            mp.setattr("tvb.inference.priors._get_cpp_infer", lambda: None)
            nll_ep, g_ep, _ = ip_w.nll_and_grad(empty_arr)
        assert nll_ec == 0.0 and nll_ep == 0.0
        assert g_ec.shape == empty_arr.shape and g_ep.shape == empty_arr.shape

    # 3. Dynamic transform sync when marginal.transforms is mutated after construction
    dyn_m = Normal(0.0, 0.5, name="g", transform="identity")
    ip_dyn = InferencePrior(param="g", marginal=dyn_m, weight=1.4)
    x_probe = np.array([0.75], dtype=np.float64)
    nll_before, g_before, _ = ip_dyn.nll_and_grad(x_probe)
    dyn_m.transforms = ["exp"]

    nll_dyn_c, g_dyn_c, _ = ip_dyn.nll_and_grad(x_probe)
    with monkeypatch.context() as mp:
        mp.setattr("tvb.inference.priors._get_cpp_infer", lambda: None)
        nll_dyn_p, g_dyn_p, _ = ip_dyn.nll_and_grad(x_probe)
    assert nll_dyn_c != pytest.approx(nll_before)
    assert not np.allclose(g_dyn_c, g_before)
    assert nll_dyn_c == pytest.approx(ip_w.nll_and_grad(x_probe)[0], rel=1e-12)
    assert nll_dyn_c == pytest.approx(nll_dyn_p, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(g_dyn_c, g_dyn_p, rtol=1e-12, atol=1e-12)

    # 4. pickle and deepcopy roundtrips
    ip_pkl = pickle.loads(pickle.dumps(ip_dyn))
    ip_dc = copy.deepcopy(ip_dyn)
    for ip_rt in (ip_pkl, ip_dc):
        nll_rt_c, g_rt_c, _ = ip_rt.nll_and_grad(x_probe)
        assert nll_rt_c == pytest.approx(nll_dyn_c, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(g_rt_c, g_dyn_c, rtol=1e-12, atol=1e-12)
        with monkeypatch.context() as mp:
            mp.setattr("tvb.inference.priors._get_cpp_infer", lambda: None)
            nll_rt_p, g_rt_p, _ = ip_rt.nll_and_grad(x_probe)
        assert nll_rt_p == pytest.approx(nll_dyn_p, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(g_rt_p, g_dyn_p, rtol=1e-12, atol=1e-12)


def test_tier2_fused_fit_problem_all_targets_and_aliases():
    """Verify Tier 2a/2b fused FitProblem.evaluate, score_sweep, and FeatureTarget alias parity."""
    from tvb.simulator.fit import AdamWOptimizer, TrajectoryTarget
    from tvb.simulator.fit.targets import BaseTarget

    # 1. "mean_abs_dev" canonicalizes to "mad" and matches FD gradients
    rng = np.random.default_rng(701)
    y_sig = rng.normal(loc=0.3, scale=0.9, size=(60, 1, 3, 1))
    times_sig = np.arange(60, dtype=np.float64) * 2.0
    ft_mad = FeatureTarget("mad", np.zeros(3), options={"eps": 1e-12})
    ft_alias = FeatureTarget("mean_abs_dev", np.zeros(3), options={"eps": 1e-12})
    assert ft_alias.to_cpp_spec().feature == "mad"
    np.testing.assert_allclose(ft_alias.extract(y_sig, times_sig), ft_mad.extract(y_sig, times_sig), rtol=1e-12, atol=1e-12)
    l_a, cot_a = ft_alias.loss_and_cotangent(times_sig, y_sig)
    l_m, cot_m = ft_mad.loss_and_cotangent(times_sig, y_sig)
    assert l_a == pytest.approx(l_m, rel=1e-12)
    np.testing.assert_allclose(cot_a, cot_m, rtol=1e-12, atol=1e-12)
    fd_mad = _fd_grad(lambda arr: ft_alias.loss_and_cotangent(times_sig, arr, compute_grad=False)[0], y_sig, eps=1e-6)
    np.testing.assert_allclose(cot_a, fd_mad, rtol=1e-5, atol=1e-6)

    # 2. Build stochastic RWW network and reference observation for fused single-seed & multi-seed FitProblem
    net = _build_rww_network(n_nodes=3, coupling_a=0.35, cv=5.0)
    # Attach Wiener noise so multi-seed path exercises parallel seed execution cleanly
    for sn in net.subnets:
        sn.scheme = integrators.HeunStochastic(
            dt=float(sn.scheme.dt), noise=noise.Additive(nsig=np.array([0.002]))
        )

    obs_prob = FitProblem(
        net,
        targets=[FeatureTarget("mean", np.zeros(3))],
        params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
        priors=[],
        monitors=[monitors.TemporalAverage(period=2.0)],
        n_steps=40,
        burn_in_steps=10,
        seeds=[5],
    )
    obs_t, obs_d = obs_prob.predict()[0]
    ft_mean = FeatureTarget("mean", np.zeros(3))
    obs_mean = ft_mean.extract(obs_d, obs_t)
    ft_fc = FeatureTarget("fc_summary", np.zeros(5))
    obs_fc = ft_fc.extract(obs_d, obs_t)
    ft_coh = FeatureTarget("band_coherence", np.zeros(3), options={"band": (20.0, 200.0), "nperseg": 16, "noverlap": 8})
    obs_coh = ft_coh.extract(obs_d, obs_t)

    targets_fused = [
        TrajectoryTarget(obs_d * 0.98, loss="huber", weight=0.4, delta=0.5),
        FeatureTarget("mean", obs_mean, weight=0.6),
        FeatureTarget("fc_summary", obs_fc, weight=0.3),
        FeatureTarget("band_coherence", obs_coh, weight=0.25, options={"band": (20.0, 200.0), "nperseg": 16, "noverlap": 8}),
    ]
    class _NonFusedRefTarget(BaseTarget):
        def __init__(self, inner):
            self._inner = inner
            self.monitor_idx = int(inner.monitor_idx)
            self.weight = float(inner.weight)

        def loss_and_cotangent(self, times, data, *, compute_grad=True):
            return self._inner.loss_and_cotangent(times, data, compute_grad=compute_grad)

    targets_custom = [_NonFusedRefTarget(tg) for tg in targets_fused]

    for seed_list in ([11], [11, 23]):
        prob_fused = FitProblem(
            net,
            targets=targets_fused,
            params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
            priors=[Normal(0.6, 0.2, name="ctx.w")],
            monitors=[monitors.TemporalAverage(period=2.0)],
            n_steps=40,
            burn_in_steps=10,
            seeds=seed_list,
        )
        prob_ref = FitProblem(
            net,
            targets=targets_custom,
            params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
            priors=[Normal(0.6, 0.2, name="ctx.w")],
            monitors=[monitors.TemporalAverage(period=2.0)],
            n_steps=40,
            burn_in_steps=10,
            seeds=seed_list,
        )
        assert prob_fused._all_cpp_targets() is True
        assert prob_ref._all_cpp_targets() is False

        z_test = np.array([0.15], dtype=np.float64)
        ev_f = prob_fused.evaluate(z_test, compute_grad=True)
        ev_r = prob_ref.evaluate(z_test, compute_grad=True)
        assert ev_f.loss == pytest.approx(ev_r.loss, rel=1e-12, abs=1e-12)
        assert ev_f.data_loss == pytest.approx(ev_r.data_loss, rel=1e-12, abs=1e-12)
        assert ev_f.prior_loss == pytest.approx(ev_r.prior_loss, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(ev_f.target_losses, ev_r.target_losses, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ev_f.grad_z, ev_r.grad_z, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ev_f.outputs[0][0], ev_r.outputs[0][0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ev_f.outputs[0][1], ev_r.outputs[0][1], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ev_f.final_states[0], ev_r.final_states[0], rtol=1e-6, atol=1e-6)

        if len(seed_list) == 1:
            opt = AdamWOptimizer(lr=0.05)
            opt_res = opt.run(prob_fused, z0=z_test, n_steps=3)
            assert len(opt_res.history_loss) == 3
            assert all(np.isfinite(val) for val in opt_res.history_loss)

    # 3. score_sweep parity against _cpp.ir.SweepResult
    from tvb.simulator.backend.cpp.ir_adapters import run_ir_sweep

    sw_ir = run_ir_sweep(
        net,
        nstep=40,
        param_grid={"ctx.w": [0.45, 0.60, 0.85]},
        monitors=[monitors.TemporalAverage(period=2.0)],
        retain_traces=True,
    )
    sc_fused = prob_fused.score_sweep(sw_ir, param_grid={"ctx.w": [0.45, 0.60, 0.85]}, top_k=2)
    sc_ref = prob_ref.score_sweep(sw_ir, param_grid={"ctx.w": [0.45, 0.60, 0.85]}, top_k=2)
    np.testing.assert_allclose(sc_fused["data_losses"], sc_ref["data_losses"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sc_fused["losses"], sc_ref["losses"], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(sc_fused["ranking"], sc_ref["ranking"])
    assert sc_fused["best_index"] == sc_ref["best_index"]


def test_tier2_fit_mutation_budget_compute_grad_false_sweep_edge_cases_and_validation():
    """Regression tests for live target mutation, compute_grad=False, tiny memory budget,
    score_sweep had_non_finite / n_completed==0, broadcast weights, and bool/freq_mask validation.
    """
    from tvb.simulator.backend.cpp.ir_adapters import run_ir_sweep
    from tvb.simulator.fit import TrajectoryTarget
    from tvb.simulator.fit.targets import BaseTarget

    class _NonFusedRefTarget(BaseTarget):
        def __init__(self, inner):
            self._inner = inner
            self.monitor_idx = int(inner.monitor_idx)
            self.weight = float(inner.weight)

        def loss_and_cotangent(self, times, data, *, compute_grad=True):
            return self._inner.loss_and_cotangent(times, data, compute_grad=compute_grad)

    # 1. Post-construction mutation of FeatureTarget & TrajectoryTarget propagates live
    #    into fused FitProblem.evaluate() and score_sweep()
    net = _build_rww_network(n_nodes=3, coupling_a=0.35, cv=5.0)
    for sn in net.subnets:
        sn.scheme = integrators.HeunStochastic(
            dt=float(sn.scheme.dt), noise=noise.Additive(nsig=np.array([0.002]))
        )

    probe_prob = FitProblem(
        net,
        targets=[FeatureTarget("mean", np.zeros(3))],
        params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
        monitors=[monitors.TemporalAverage(period=1.0)],
        n_steps=80,
        burn_in_steps=16,
        seeds=[7],
    )
    obs_t, obs_d = probe_prob.predict()[0]
    assert obs_d.shape[0] == 32

    ft_fc = FeatureTarget(
        "fc_fisher_z",
        np.zeros(3),
        weight=0.4,
        options={"shrinkage": 0.05},
    )
    obs_fc_0 = ft_fc.extract(obs_d, obs_t)
    ft_fc.target_value = obs_fc_0 * 0.9

    ft_sc = FeatureTarget(
        "spectral_centroid",
        np.zeros(3),
        weight=0.35,
        options={"nperseg": 16, "noverlap": -1, "band": (5.0, 400.0)},
    )
    obs_sc_0 = ft_sc.extract(obs_d, obs_t)
    ft_sc.target_value = obs_sc_0 * 0.92

    traj_tgt = TrajectoryTarget(obs_d * 0.96, loss="mse", weight=0.5)

    targets_live = [traj_tgt, ft_fc, ft_sc]
    targets_ref = [_NonFusedRefTarget(t) for t in targets_live]

    prob_live = FitProblem(
        net,
        targets=targets_live,
        params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
        priors=[Normal(0.6, 0.2, name="ctx.w")],
        monitors=[monitors.TemporalAverage(period=1.0)],
        n_steps=80,
        burn_in_steps=16,
        seeds=[11],
    )
    prob_live_ref = FitProblem(
        net,
        targets=targets_ref,
        params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
        priors=[Normal(0.6, 0.2, name="ctx.w")],
        monitors=[monitors.TemporalAverage(period=1.0)],
        n_steps=80,
        burn_in_steps=16,
        seeds=[11],
    )
    sw_live = run_ir_sweep(
        net,
        nstep=80,
        param_grid={"ctx.w": [0.45, 0.65, 0.85]},
        monitors=[monitors.TemporalAverage(period=1.0)],
        retain_traces=True,
    )

    z_eval = np.array([0.12], dtype=np.float64)
    ev_before = prob_live.evaluate(z_eval, compute_grad=True)
    sc_before = prob_live.score_sweep(sw_live, param_grid={"ctx.w": [0.45, 0.65, 0.85]})

    # Mutate all target fields & aliased options in-place (shrinkage, nperseg, band)
    ft_fc.options["shrinkage"] = 0.25
    assert not np.allclose(ft_fc.extract(obs_d, obs_t), obs_fc_0)
    ft_fc.weight = 1.3
    ft_fc.target_value = ft_fc.target_value * 0.8 + 0.05

    ft_sc.options["nperseg"] = 8
    assert not np.allclose(ft_sc.extract(obs_d, obs_t), obs_sc_0)
    ft_sc.options["band"] = (20.0, 300.0)
    ft_sc.weight = 0.9
    ft_sc.target_value = ft_sc.target_value * 0.85 + 0.5

    traj_tgt.weight = 1.6
    traj_tgt.target_data = obs_d * 0.85 + 0.02

    ev_after = prob_live.evaluate(z_eval, compute_grad=True)
    ev_after_ref = prob_live_ref.evaluate(z_eval, compute_grad=True)
    assert ev_after.loss != pytest.approx(ev_before.loss)
    assert not np.allclose(ev_after.target_losses, ev_before.target_losses)
    assert ev_after.loss == pytest.approx(ev_after_ref.loss, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(ev_after.target_losses, ev_after_ref.target_losses, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ev_after.grad_z, ev_after_ref.grad_z, rtol=1e-12, atol=1e-12)

    sc_after = prob_live.score_sweep(sw_live, param_grid={"ctx.w": [0.45, 0.65, 0.85]})
    sc_after_ref = prob_live_ref.score_sweep(sw_live, param_grid={"ctx.w": [0.45, 0.65, 0.85]})
    assert not np.allclose(sc_after["data_losses"], sc_before["data_losses"])
    np.testing.assert_allclose(
        sc_after["data_losses"], sc_after_ref["data_losses"], rtol=1e-12, atol=1e-12
    )

    # 2. FitProblem.evaluate(..., compute_grad=False) fused vs non-fused parity
    # 3. Tiny pool_memory_budget_bytes=4096 (1-seed and multi-seed) succeeds on fused and non-fused
    for seed_list in ([11], [11, 23]):
        prob_tiny_f = FitProblem(
            net,
            targets=targets_live,
            params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
            priors=[Normal(0.6, 0.2, name="ctx.w")],
            monitors=[monitors.TemporalAverage(period=1.0)],
            n_steps=80,
            burn_in_steps=16,
            seeds=seed_list,
            pool_memory_budget_bytes=4096,
        )
        prob_tiny_r = FitProblem(
            net,
            targets=targets_ref,
            params=[FitParameter("ctx.w", initial=0.62, bijector=SigmoidBox(0.1, 1.5))],
            priors=[Normal(0.6, 0.2, name="ctx.w")],
            monitors=[monitors.TemporalAverage(period=1.0)],
            n_steps=80,
            burn_in_steps=16,
            seeds=seed_list,
            pool_memory_budget_bytes=4096,
        )
        for cg in (False, True):
            ev_tf = prob_tiny_f.evaluate(z_eval, compute_grad=cg)
            ev_tr = prob_tiny_r.evaluate(z_eval, compute_grad=cg)
            assert ev_tf.loss == pytest.approx(ev_tr.loss, rel=1e-12, abs=1e-12)
            assert ev_tf.data_loss == pytest.approx(ev_tr.data_loss, rel=1e-12, abs=1e-12)
            assert ev_tf.prior_loss == pytest.approx(ev_tr.prior_loss, rel=1e-12, abs=1e-12)
            np.testing.assert_allclose(ev_tf.target_losses, ev_tr.target_losses, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(ev_tf.outputs[0][0], ev_tr.outputs[0][0], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(ev_tf.outputs[0][1], ev_tr.outputs[0][1], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(ev_tf.final_states[0], ev_tr.final_states[0], rtol=1e-6, atol=1e-6)
            if cg:
                np.testing.assert_allclose(ev_tf.grad_z, ev_tr.grad_z, rtol=1e-12, atol=1e-12)
            else:
                assert ev_tf.grad_z.size == 0 and ev_tr.grad_z.size == 0
                assert ev_tf.adjoint_result is None and ev_tr.adjoint_result is None

    # 4. score_sweep with had_non_finite rows (+inf parity on C++ and Python fallback)
    #    and n_completed == 0 raising ValueError on both paths
    net_g2d = _build_two_subnet_multi_proj_network(dt=0.5, cv=4.0)
    tgt_g2d = FeatureTarget("mean", np.zeros(4), weight=1.0)
    prob_g2d_cpp = FitProblem(
        net_g2d,
        targets=[tgt_g2d],
        params=[FitParameter("sub_a.I", initial=0.5)],
        monitors=[monitors.TemporalAverage(period=1.0)],
        n_steps=20,
    )
    prob_g2d_py = FitProblem(
        net_g2d,
        targets=[_NonFusedRefTarget(tgt_g2d)],
        params=[FitParameter("sub_a.I", initial=0.5)],
        monitors=[monitors.TemporalAverage(period=1.0)],
        n_steps=20,
    )
    sw_nf = run_ir_sweep(
        net_g2d,
        nstep=20,
        param_grid={"sub_a.I": [0.5, 1e20, 0.2]},
        monitors=[monitors.TemporalAverage(period=1.0)],
        retain_traces=True,
    )
    assert bool(sw_nf.had_non_finite[1]) is True
    assert bool(sw_nf.had_non_finite[0]) is False
    assert bool(sw_nf.had_non_finite[2]) is False

    sc_nf_cpp = prob_g2d_cpp.score_sweep(sw_nf, param_grid={"sub_a.I": [0.5, 1e20, 0.2]})
    sc_nf_py = prob_g2d_py.score_sweep(sw_nf, param_grid={"sub_a.I": [0.5, 1e20, 0.2]})
    assert np.isinf(sc_nf_cpp["data_losses"][1]) and sc_nf_cpp["data_losses"][1] > 0
    assert np.isinf(sc_nf_py["data_losses"][1]) and sc_nf_py["data_losses"][1] > 0
    assert sc_nf_cpp["data_losses"][0] == pytest.approx(sc_nf_py["data_losses"][0], rel=1e-12, abs=1e-12)
    assert sc_nf_cpp["data_losses"][2] == pytest.approx(sc_nf_py["data_losses"][2], rel=1e-12, abs=1e-12)
    assert int(sc_nf_cpp["ranking"][-1]) == 1
    assert int(sc_nf_py["ranking"][-1]) == 1

    # Unrun SweepRunner produces _cpp.ir.SweepResult with n_sweep=3, n_completed=0
    empty_runner = _cpp.ir.SweepRunner(
        prob_g2d_cpp.compiled_net,
        prob_g2d_cpp.monitor_plan,
        _cpp.ir.SweepConfig(n_sweep=3, width=4, n_threads=1, n_steps=20, retain_traces=True),
    )
    sw_zero_comp = empty_runner.result()
    assert sw_zero_comp.n_sweep == 3 and sw_zero_comp.n_completed == 0
    with pytest.raises(ValueError, match="empty sweep"):
        prob_g2d_cpp.score_sweep(sw_zero_comp)
    with pytest.raises(ValueError, match="empty sweep"):
        prob_g2d_py.score_sweep(sw_zero_comp)

    # 5. FeatureTarget scalar & broadcastable loss_weights + TrajectoryTarget 4D singleton weights under voi/mode
    t_w, ts_w = _make_oscillatory_4d(T=48, N=3, fs=250.0, seed=61)
    ref_tm = FeatureTarget("temporal_moments", np.zeros((5, 3))).extract((t_w, ts_w))
    tgt_tm_val = ref_tm * 0.85 + 0.1

    ft_unw = FeatureTarget("temporal_moments", tgt_tm_val)
    l_unw, g_unw = ft_unw.loss_and_cotangent(t_w, ts_w, compute_grad=True)
    ft_scal = FeatureTarget("temporal_moments", tgt_tm_val, options={"loss_weights": 2.5})
    l_scal, g_scal = ft_scal.loss_and_cotangent(t_w, ts_w, compute_grad=True)
    assert l_scal == pytest.approx(2.5 * l_unw, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(g_scal, 2.5 * g_unw, rtol=1e-6, atol=1e-6)

    for b_weights in (
        np.array([1.0, 2.0, 0.5], dtype=np.float64),
        np.array([[1.0], [2.0], [0.5], [1.5], [0.75]], dtype=np.float64),
    ):
        ft_bw = FeatureTarget("temporal_moments", tgt_tm_val, options={"loss_weights": b_weights})
        l_bw, g_bw = ft_bw.loss_and_cotangent(t_w, ts_w, compute_grad=True)
        assert np.isfinite(l_bw) and g_bw is not None
        g_bw_fd = _fd_grad(
            lambda a: ft_bw.loss_and_cotangent(t_w, a, compute_grad=False)[0],
            ts_w,
            eps=1e-5,
        )
        np.testing.assert_allclose(np.asarray(g_bw, dtype=np.float64), g_bw_fd, rtol=1e-3, atol=1e-4)

    rng_tr = np.random.default_rng(77)
    y_4d = rng_tr.normal(size=(20, 2, 3, 2))
    t_4d = np.arange(20, dtype=np.float64) * 2.0
    y_tgt_slice = y_4d[:, 1:2, :, 0:1] * 0.8 + 0.1
    for w_4d in (
        np.array([1.0, 2.5, 0.5], dtype=np.float64).reshape(1, 1, 3, 1),
        np.linspace(0.5, 1.5, 20, dtype=np.float64).reshape(20, 1, 1, 1),
        np.array([[0.3, 0.6, 0.9], [1.2, 2.0, 0.4]], dtype=np.float64).reshape(1, 2, 3, 1),
    ):
        tt = TrajectoryTarget(
            target_data=y_tgt_slice,
            loss="mse",
            weight=1.2,
            weights=w_4d,
            voi=1,
            mode=0,
        )
        l_tt, g_tt = tt.loss_and_cotangent(t_4d, y_4d, compute_grad=True)
        diff = y_4d[:, 1:2, :, 0:1] - y_tgt_slice
        w_eff = w_4d[:, 1:2, :, :] if w_4d.shape[1] == 2 else w_4d
        exp_l = 1.2 * float(np.mean(w_eff * diff * diff))
        assert l_tt == pytest.approx(exp_l, rel=1e-12, abs=1e-12)
        assert np.all(g_tt[:, 0, :, :] == 0.0)
        assert np.all(g_tt[:, :, :, 1] == 0.0)
        g_tt_fd = _fd_grad(
            lambda a: tt.loss_and_cotangent(t_4d, a, compute_grad=False)[0],
            y_4d,
            eps=1e-5,
        )
        np.testing.assert_allclose(np.asarray(g_tt, dtype=np.float64), g_tt_fd, rtol=1e-4, atol=1e-5)

    # 6. Reject bools in voi=[True] / roi_indices=[False] and conflicting / 2D freq_mask options
    for bad_voi in ([True], [0, np.bool_(False)]):
        with pytest.raises(ValueError, match="bool"):
            FeatureTarget("mean", np.zeros(3), voi=bad_voi).to_cpp_spec()

    for bad_roi in ([False], [0, np.bool_(True)]):
        with pytest.raises(ValueError, match="bool"):
            FeatureTarget(
                "mean",
                np.zeros(2),
                options={"spatial_reduction": "roi_subset", "roi_indices": bad_roi},
            ).to_cpp_spec()

    for bad_fm_opts in (
        {"nperseg": 16, "freq_mask": [1, 2], "freq_mask_bool": [True, False]},
        {"nperseg": 16, "freq_mask": [1, 2], "freq_mask_indices": [1, 2]},
        {"nperseg": 16, "freq_mask_bool": [True, False], "freq_mask_indices": [0]},
        {"nperseg": 16, "freq_mask_bool": np.ones((2, 3), dtype=bool)},
        {"nperseg": 16, "freq_mask_indices": np.array([[0, 1], [2, 3]], dtype=np.int64)},
    ):
        with pytest.raises(ValueError):
            FeatureTarget("welch_psd", np.zeros(1), options=bad_fm_opts).to_cpp_spec()


def test_fit_target_fc_summary_constant_fc_has_zero_std():
    """Bug 6: FeatureTarget('fc_summary') on 2 channels (M=1 pair) reports exact std == 0.0."""
    times = np.arange(32, dtype=np.float64)
    sig = np.sin(np.linspace(0.0, 4.0 * np.pi, 32))
    ts = np.zeros((32, 1, 2, 1), dtype=np.float64)
    ts[:, 0, 0, 0] = sig
    ts[:, 0, 1, 0] = sig

    tgt = FeatureTarget("fc_summary", np.zeros(5))
    feats = np.asarray(tgt.extract((times, ts)), dtype=np.float64)
    assert feats.shape == (5,)
    assert feats[1] == 0.0
    np.testing.assert_allclose(feats, np.array([1.0, 0.0, 0.0, 0.0, 1.0]), atol=1e-5, rtol=1e-5)


def test_distribute_stage_steps_nonnegative_when_steps_lt_stages():
    """_distribute_stage_steps must never produce negative budgets when n_steps < n_stages."""
    from tvb.simulator.fit.neural_ode import _distribute_stage_steps

    assert _distribute_stage_steps(2, 5) == [0, 0, 0, 1, 1]
    assert _distribute_stage_steps(1, 3) == [0, 0, 1]
    assert _distribute_stage_steps(0, 3) == [0, 0, 0]
    assert _distribute_stage_steps(10, 3) == [3, 3, 4]
    assert _distribute_stage_steps(6, 3) == [2, 2, 2]


def test_fit_feature_target_from_pipeline_trace_mode_mapping_times():
    rng = np.random.default_rng(7)
    t_a = np.arange(80, dtype=np.float64) * 4.0   # 250 Hz -> [0..316 ms]
    t_b = np.arange(60, dtype=np.float64) * 10.0  # 100 Hz -> [0..590 ms]
    ts_a = rng.normal(size=(80, 1, 3, 1))
    ts_b = rng.normal(size=(60, 1, 3, 1))

    pipe = FeaturePipeline(
        {"mon_a": ["mean", "welch_psd"], "mon_b": ["fc_tril"]},
        fs={"mon_a": 250.0, "mon_b": 100.0},
        windows_ms=[(40.0, 280.0)],
        welch_nperseg=16,
        welch_noverlap=8,
    )
    times_map = {"mon_a": t_a, "mon_b": t_b}
    traces_map = {"mon_a": ts_a, "mon_b": ts_b}
    x_obs = pipe.transform(traces_map, times_ms=times_map)

    tgts_flat = FeatureTarget.from_pipeline(
        pipe,
        x_obs[0],
        times=times_map,
        trace_shape={"mon_a": ts_a.shape, "mon_b": ts_b.shape},
        monitor_map={"mon_a": 0, "mon_b": 1},
    )
    tgts_tuple = FeatureTarget.from_pipeline(
        pipe,
        {"mon_a": (t_a, ts_a), "mon_b": (t_b, ts_b)},
        monitor_map={"mon_a": 0, "mon_b": 1},
    )
    tgts_trace = FeatureTarget.from_pipeline(
        pipe,
        traces_map,
        times=times_map,
        monitor_map={"mon_a": 0, "mon_b": 1},
    )

    assert len(tgts_trace) == len(tgts_flat) == len(tgts_tuple) == 3
    for ft_t, ft_tup, ft_f in zip(tgts_trace, tgts_tuple, tgts_flat):
        assert ft_t.monitor_idx == ft_f.monitor_idx == ft_tup.monitor_idx
        assert ft_t.feature == ft_f.feature == ft_tup.feature
        assert ft_t.options["fs"] == pytest.approx(ft_f.options["fs"])
        np.testing.assert_allclose(ft_t.target_value, ft_tup.target_value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ft_t.target_value, ft_f.target_value, rtol=1e-6, atol=1e-6)
