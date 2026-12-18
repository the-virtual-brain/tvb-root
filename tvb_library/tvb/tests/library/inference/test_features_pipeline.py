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
Unit tests for ``tvb.inference.features_pipeline``: offline extraction,
serialization, STFT token reshaping, Mosaic & Classic ``compile_simulator_for_mc``,
and C++ online vs. offline feature parity.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from tvb.datatypes.connectivity import Connectivity
from tvb.inference.features_pipeline import FeaturePipeline, compile_simulator_for_mc
from tvb.inference.priors import BoxUniform
from tvb.simulator import coupling, integrators, models, monitors, mosaic, noise
from tvb.simulator.simulator import Simulator as ClassicSimulator


def _has_cpp_infer() -> bool:
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None) is not None
    except Exception:
        return False


def _make_conn(n_nodes: int = 4) -> Connectivity:
    w = np.ones((n_nodes, n_nodes), dtype=np.float64) - np.eye(n_nodes)
    tl = np.ones((n_nodes, n_nodes), dtype=np.float64) * 10.0
    conn = Connectivity(
        number_of_regions=n_nodes,
        weights=w,
        tract_lengths=tl,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3)),
    )
    conn.configure()
    return conn


def _make_mosaic_net(use_classic_sjr: bool = False):
    conn = _make_conn(4)
    if use_classic_sjr:
        cfun = mosaic.SigmoidalJansenRit(a=np.array([0.1]), use_classic=True)
    else:
        cfun = mosaic.Linear(a=np.array([0.1]))
    proj = mosaic.IntraProjection(
        weights=sparse.csr_matrix(conn.weights),
        lengths=sparse.csr_matrix(conn.tract_lengths),
        dt=0.5,
        cv=3.0,
        cfun=cfun,
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
    )
    sn = mosaic.Subnetwork(
        name="r",
        model=models.Generic2dOscillator(),
        nnodes=4,
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.01]))
        ),
        monitors=[mosaic.Recorder(monitor=monitors.TemporalAverage(period=1.0))],
        projections=[proj],
    )
    net = mosaic.NetworkSet(subnets=[sn])
    net.configure()
    return net, conn


def _make_classic_sim():
    conn = _make_conn(4)
    sim = ClassicSimulator(
        connectivity=conn,
        model=models.Generic2dOscillator(),
        coupling=coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.01]))
        ),
        monitors=(monitors.TemporalAverage(period=1.0),),
        simulation_length=20.0,
    )
    sim.configure()
    return sim, conn


def test_offline_transform_and_roundtrip():
    rng = np.random.default_rng(1)
    traces = rng.normal(size=(5, 40, 1, 4, 1))
    sc_tril = np.ones(6, dtype=np.float64)
    fp = FeaturePipeline(
        ["mean", "std", "fc_summary"],
        sc_tril=sc_tril,
        burn_in_ms=5.0,
        spatial_reduction="roi_subset",
        roi_indices=[0, 1, 2],
        feature_params={"fs": 1000.0},
    )
    feats = fp.transform(traces)
    assert feats.shape[0] == 5
    assert feats.dtype == np.float32
    assert len(fp.last_feature_names) == feats.shape[1]

    d = fp.to_dict()
    fp2 = FeaturePipeline.from_dict(d)
    feats2 = fp2.transform(traces)
    np.testing.assert_allclose(feats2, feats, rtol=1e-6, atol=1e-6)


def test_stft_tokens_and_custom_callable():
    rng = np.random.default_rng(2)
    traces = rng.normal(size=(3, 128, 1, 2, 1))
    fp_tok = FeaturePipeline(
        ["stft_tokens"],
        stft_win_samples=32,
        stft_hop_samples=16,
        stft_f_max_hz=100.0,
        spatial_reduction="mean",
        feature_params={"fs": 1000.0},
    )
    assert fp_tok.is_stft_only()
    toks = fp_tok.transform(traces)
    assert toks.ndim == 3
    assert toks.shape[0] == 3
    assert fp_tok.last_token_shape == toks.shape[1:]

    fp_cust = FeaturePipeline([lambda tr: np.array([np.mean(tr), np.max(tr) - np.min(tr)])])
    assert fp_cust.has_only_callables()
    out_cust = fp_cust.transform(traces)
    assert out_cust.shape == (3, 2)


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_compile_mosaic_and_classic_for_mc_and_sjr_guard():
    from tvb.simulator.backend.cpp import _cpp

    net, conn = _make_mosaic_net()
    sc_tril = conn.weights[np.tril_indices(4, -1)]
    fp = FeaturePipeline(["mean", "std", "fc_summary"], sc_tril=sc_tril)
    cnet, ovs, mcf, scfg = compile_simulator_for_mc(
        net, ["r.a", "r.intra.a", "r.noise_scale"], fp, simulation_length=20.0
    )
    assert len(ovs) == 3
    assert ovs[0].target == _cpp.ir.OverrideTarget.SubnetParam
    assert ovs[1].target == _cpp.ir.OverrideTarget.CouplingParam
    assert ovs[2].target == _cpp.ir.OverrideTarget.SubnetNoiseScale
    assert len(mcf) == 1
    assert scfg["kind"] == "mosaic"

    prior = BoxUniform([-0.3, 0.05, 0.2], [0.3, 0.25, 1.5], names=["r.a", "r.intra.a", "r.noise_scale"]).to_cpp()
    cfg = _cpp.infer.MonteCarloConfig(
        n_sims=4, chunk_size=2, n_steps=scfg["n_steps"], master_seed=11, noise_seed=22
    )
    res = _cpp.infer.run_monte_carlo(cnet, scfg["monitor_plan"], prior, ovs, mcf, cfg)
    assert res.theta.shape == (4, 3)
    assert res.features.shape[0] == 4
    assert np.all(np.isfinite(res.features))

    prior_c = BoxUniform([-0.3, 0.05], [0.3, 0.25], names=["a", "coupling.a"]).to_cpp()

    # Verify Classic Simulator compilation + MC run
    sim, conn_c = _make_classic_sim()
    fp_c = FeaturePipeline(["mean", "std"])
    cnet_c, ovs_c, mcf_c, scfg_c = compile_simulator_for_mc(
        sim, ["a", "coupling.a"], fp_c, simulation_length=20.0
    )
    assert scfg_c["kind"] == "classic"
    cfg_c = _cpp.infer.MonteCarloConfig(
        n_sims=4,
        chunk_size=2,
        n_steps=scfg_c["n_steps"],
        master_seed=11,
        noise_seed=22,
        initial_states=scfg_c["initial_states"],
    )
    res_c = _cpp.infer.run_monte_carlo(
        cnet_c, scfg_c["monitor_plan"], prior_c, ovs_c, mcf_c, cfg_c
    )
    assert res_c.n_valid == 4
    assert res_c.features.shape[0] == 4

    # Verify SigmoidalJansenRitLegacy(use_classic=True) param 0 guard
    net_sjr, _ = _make_mosaic_net(use_classic_sjr=True)
    with pytest.raises(NotImplementedError, match="use_classic"):
        compile_simulator_for_mc(net_sjr, ["r.a", "r.intra.a"], fp, simulation_length=10.0)


def test_sc_tril_5x5_fc_sc_corr_unity_offline_and_online():
    from tvb.inference import sample_prior_predictive

    n_nodes = 5
    tril_r, tril_c = np.tril_indices(n_nodes, -1)
    distinct_vals = np.linspace(0.1, 1.0, tril_r.size)
    c_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    c_mat[tril_r, tril_c] = distinct_vals
    c_mat[tril_c, tril_r] = distinct_vals
    sc_tril = c_mat[np.tril_indices(n_nodes, -1)]

    # Build a synthetic trace whose empirical Pearson FC has off-diagonals proportional to sc_tril
    rng = np.random.default_rng(55)
    corr_target = np.eye(n_nodes) + 0.05 * c_mat
    chol = np.linalg.cholesky(corr_target)
    z = rng.normal(size=(256, n_nodes))
    z -= np.mean(z, axis=0, keepdims=True)
    q, _ = np.linalg.qr(z)
    x_exact = (q * np.sqrt(256.0)) @ chol.T
    trace = x_exact[:, None, :, None]

    fp_off = FeaturePipeline(["fc_sc_corr"], sc_tril=sc_tril)
    val_off = fp_off.transform(trace, fs=1000.0)
    assert val_off.shape == (1, 1)
    np.testing.assert_allclose(val_off[0, 0], 1.0, rtol=1e-5, atol=1e-5)

    # Online check: 5-node coupled deterministic network -> extract fc_tril -> pass as sc_tril -> fc_sc_corr == 1.0
    tl = np.ones((n_nodes, n_nodes), dtype=np.float64) * 5.0
    np.fill_diagonal(tl, 0.0)
    conn5 = Connectivity(
        number_of_regions=n_nodes,
        weights=c_mat,
        tract_lengths=tl,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3)),
    )
    conn5.configure()
    sn5 = mosaic.Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(),
        nnodes=n_nodes,
        node_indices=np.arange(n_nodes),
        scheme=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.02]))),
        monitors=[mosaic.Recorder(monitor=monitors.TemporalAverage(period=1.0))],
    )
    net5 = mosaic.NetworkSet.from_connectivity(
        conn5, [sn5], intra_coupling=mosaic.Linear(a=np.array([0.2]))
    )
    prior1 = BoxUniform([0.2], [0.2001], names=["ctx.a"])
    fp_tril = FeaturePipeline(["fc_tril"])
    for bk in (["cpp", "numpy"] if _has_cpp_infer() else ["numpy"]):
        bank_tril = sample_prior_predictive(
            net5, prior1, feature_pipeline=fp_tril, n_sims=1, seed=7, noise_seed=77, simulation_length=80.0, backend=bk
        )
        observed_tril = np.asarray(bank_tril.features[0], dtype=np.float64)
        assert observed_tril.size == 10
        fp_corr = FeaturePipeline(["fc_sc_corr"], sc_tril=observed_tril)
        bank_corr = sample_prior_predictive(
            net5, prior1, feature_pipeline=fp_corr, n_sims=1, seed=7, noise_seed=77, simulation_length=80.0, backend=bk
        )
        np.testing.assert_allclose(bank_corr.features[0, 0], 1.0, rtol=1e-4, atol=1e-4)


def test_multirate_pipeline_fs_persistence_tuple_traces_and_nan_fill():
    from tvb.inference import sample_prior_predictive

    conn = _make_conn(2)
    sn = mosaic.Subnetwork(
        name="r",
        model=models.Generic2dOscillator(),
        nnodes=2,
        scheme=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.0]))),
        projections=[
            mosaic.IntraProjection(
                weights=sparse.csr_matrix(conn.weights),
                lengths=sparse.csr_matrix(conn.tract_lengths),
                dt=0.5,
                cv=3.0,
                cfun=mosaic.Linear(a=np.array([0.1])),
                source_cvar=np.array([0]),
                target_cvar=np.array([0]),
            )
        ],
    )
    net = mosaic.NetworkSet(subnets=[sn]).configure()
    mon_ta = monitors.TemporalAverage(period=10.0)  # 100 Hz
    mon_bold = monitors.Bold(period=200.0)          # 5 Hz

    fp = FeaturePipeline(
        {"TemporalAverage": ["spectrum_auc", "mean"], "Bold": ["spectrum_auc", "mean"]},
        feature_params={"lo": 0.1, "hi": 2.0},
    )
    assert fp.fs is None

    if _has_cpp_infer():
        compile_simulator_for_mc(
            net, ["r.a"], fp, simulation_length=1000.0, monitors=[mon_ta, mon_bold]
        )
    else:
        sample_prior_predictive(
            net,
            BoxUniform([-0.1], [0.1], names=["r.a"]),
            feature_pipeline=fp,
            n_sims=1,
            simulation_length=1000.0,
            monitors=[mon_ta, mon_bold],
            backend="numpy",
        )

    assert pytest.approx(fp.monitor_fs["TemporalAverage"]) == 100.0
    assert pytest.approx(fp.monitor_fs["Bold"]) == 5.0

    # Roundtrip through to_dict/from_dict preserves per-monitor fs
    import json

    fp_reloaded = FeaturePipeline.from_dict(json.loads(json.dumps(fp.to_dict())))

    rng = np.random.default_rng(12)
    t_ta = np.arange(100, dtype=np.float64) * 10.0 + 5.0
    y_ta = rng.normal(size=(100, 1, 2, 1))
    t_b = np.arange(10, dtype=np.float64) * 200.0 + 100.0
    y_b = rng.normal(size=(10, 1, 2, 1))

    # Pass (t_ms, data) tuples directly without explicit fs or times_ms
    f_auto = fp_reloaded.transform({"TemporalAverage": (t_ta, y_ta), "Bold": (t_b, y_b)})
    f_expl = fp_reloaded.transform(
        {"TemporalAverage": y_ta, "Bold": y_b},
        fs={"TemporalAverage": 100.0, "Bold": 5.0},
        times_ms={"TemporalAverage": t_ta, "Bold": t_b},
    )
    np.testing.assert_allclose(f_auto, f_expl, rtol=1e-6, atol=1e-6)

    # nan_fill_value replaces NaN features on finite traces (e.g. mean_ibi with 0 peaks),
    # while leaving diverged traces with non-finite inputs invalid.
    flat_sig = np.zeros((32, 1, 2, 1), dtype=np.float64)
    div_sig = flat_sig.copy()
    div_sig[5, 0, 0, 0] = np.nan

    fp_nan = FeaturePipeline(["mean", "mean_ibi"], peak_threshold=1.0, nan_fill_value=-77.5)
    out_batch = fp_nan.transform(np.concatenate([flat_sig[None, ...], div_sig[None, ...]], axis=0))
    assert out_batch.shape == (2, 4)
    np.testing.assert_allclose(out_batch[0, 2:], [-77.5, -77.5], rtol=1e-5, atol=1e-5)
    assert not np.all(np.isfinite(out_batch[1]))

    prior_det = BoxUniform([-0.2], [0.2], names=["r.a"])
    for bk in (["cpp", "numpy"] if _has_cpp_infer() else ["numpy"]):
        bank_fill = sample_prior_predictive(
            net,
            prior_det,
            feature_pipeline=FeaturePipeline(["mean", "mean_ibi"], peak_threshold=50.0),
            n_sims=2,
            seed=3,
            noise_seed=4,
            simulation_length=30.0,
            monitors=[monitors.TemporalAverage(period=1.0)],
            discard_invalid=False,
            nan_fill_value=-12.5,
            backend=bk,
        )
        assert bank_fill.n_valid == 2
        assert np.all(bank_fill.valid_mask)
        # mean_ibi columns are filled with -12.5
        np.testing.assert_allclose(bank_fill.features[:, 2:], -12.5, rtol=1e-4, atol=1e-4)


def test_tier2_batched_cpp_pipeline_transform_parity():
    """Verify Tier 2c batched C++ FeaturePipeline.transform across shapes, tuples, callables, and threads."""
    if not _has_cpp_infer():
        pytest.skip("C++ extension unavailable")

    rng = np.random.default_rng(808)

    # 1. Shape parity across 1D/2D/3D(bf=True/False)/4D/5D and float32 vs float64
    fp_basic = FeaturePipeline(["mean", "std", "fc_tril", "welch_psd"], fs=250.0, welch_nperseg=16, welch_noverlap=8)
    for arr, bf in [
        (rng.normal(size=(64,)), None),
        (rng.normal(size=(64, 3)), None),
        (rng.normal(size=(3, 64, 4)), True),
        (rng.normal(size=(64, 2, 3)), False),
        (rng.normal(size=(64, 2, 3, 1)), None),
        (rng.normal(size=(4, 64, 2, 3, 1)).astype(np.float32), None),
    ]:
        out_py = fp_basic.transform(arr, backend="numpy", batch_first=bf)
        out_c1 = fp_basic.transform(arr, backend="cpp", n_threads=1, batch_first=bf)
        out_c4 = fp_basic.transform(arr, backend="cpp", n_threads=4, batch_first=bf)
        assert out_c1.dtype == np.float32
        np.testing.assert_allclose(out_c1, out_py, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(out_c1, out_c4)

    # 2. 3D (t_ms, data) tuple (default batch_first=False) and per-row list of tuples
    t_3d = np.arange(64, dtype=np.float64) * 4.0
    d_3d = rng.normal(size=(64, 2, 3))
    out_t_py = fp_basic.transform((t_3d, d_3d), backend="numpy")
    out_t_c = fp_basic.transform((t_3d, d_3d), backend="cpp", n_threads=2)
    np.testing.assert_allclose(out_t_c, out_t_py, rtol=1e-5, atol=1e-5)

    pair_list = [(t_3d + 10.0 * k, rng.normal(size=(64, 1, 3, 1))) for k in range(3)]
    fp_win = FeaturePipeline(
        ["mean", "auc_trapz", "temporal_moments", "band_coherence"],
        fs=250.0,
        burn_in_ms=20.0,
        windows_ms=[(20.0, 140.0), (140.0, 250.0)],
        feature_params={"lo": 5.0, "hi": 80.0, "has_band": True},
        welch_nperseg=16,
        welch_noverlap=8,
        spatial_reduction="roi_subset",
        roi_indices=[0, 2],
    )
    np.testing.assert_allclose(
        fp_win.transform(pair_list, backend="cpp", n_threads=2),
        fp_win.transform(pair_list, backend="numpy"),
        rtol=1e-5,
        atol=1e-5,
    )

    # 3. Multi-monitor Mapping + interleaved custom Python callables + callable-only monitor + nan_fill_value
    def _custom_ptp(ts):
        return np.ptp(ts, axis=-1)

    fp_mixed = FeaturePipeline(
        {
            "Raw": ["mean", _custom_ptp, "mean_ibi"],
            "Aux": [_custom_ptp],
            "Bold": ["psd_raw", "fc_sc_corr"],
        },
        voi_indices={"Raw": [0], "Bold": [0]},
        fs={"Raw": 200.0, "Aux": 200.0, "Bold": 50.0},
        peak_threshold=100.0,
        welch_nperseg=16,
        welch_noverlap=8,
        sc_tril=np.array([0.2, 0.5, 0.8]),
        nan_fill_value=-99.0,
    )
    n_b = 4
    raw_b = np.zeros((n_b, 48, 2, 3, 1), dtype=np.float32)
    raw_b[:] = rng.normal(scale=0.5, size=raw_b.shape).astype(np.float32)
    aux_b = rng.normal(scale=0.5, size=(n_b, 48, 1, 2, 1)).astype(np.float64)
    bold_b = rng.normal(scale=0.5, size=(n_b, 48, 1, 3, 1)).astype(np.float32)
    # Row 1: NaN in unselected VOI 1 of Raw should still be finite overall; Row 2: NaN in callable-only Aux blocks fill
    raw_b[1, 3, 1, 0, 0] = np.nan
    aux_b[2, 5, 0, 1, 0] = np.nan

    res_py = fp_mixed.transform({"Raw": raw_b, "Aux": aux_b, "Bold": bold_b}, backend="numpy")
    names_py = list(fp_mixed.last_feature_names)
    res_c = fp_mixed.transform({"Raw": raw_b, "Aux": aux_b, "Bold": bold_b}, backend="cpp", n_threads=3)
    names_c = list(fp_mixed.last_feature_names)
    assert names_c == names_py
    np.testing.assert_allclose(res_c[0], res_py[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res_c[1], res_py[1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res_c[3], res_py[3], rtol=1e-4, atol=1e-4)
    # Row 2 had NaN in Aux (callable-only entry), so Raw mean_ibi must remain NaN (not filled with -99)
    assert not np.all(np.isfinite(res_c[2]))

    # 4. STFT 3D reshaping parity + empty batch + argument validation errors
    fp_stft = FeaturePipeline(["stft_tokens"], fs=250.0, stft_win_samples=16, stft_hop_samples=8, stft_f_max_hz=60.0)
    x_st = rng.normal(size=(3, 40, 1, 2, 1)).astype(np.float32)
    st_py = fp_stft.transform(x_st, backend="numpy")
    tok_py = fp_stft.last_token_shape
    st_c = fp_stft.transform(x_st, backend="cpp", n_threads=2)
    assert st_c.ndim == 3 and st_c.shape == st_py.shape
    assert fp_stft.last_token_shape == tok_py
    np.testing.assert_allclose(st_c, st_py, rtol=1e-5, atol=1e-5)

    assert fp_basic.transform(np.empty((0, 64, 1, 3, 1)), backend="cpp").shape == (0, 0)
    with pytest.raises(ValueError, match="Conflicting"):
        fp_basic.transform(x_st, backend="cpp", use_cpp=False)
    with pytest.raises(ValueError, match="Unsupported backend"):
        fp_basic.transform(x_st, backend="invalid")
    with pytest.raises(ValueError, match="n_threads"):
        fp_basic.transform(x_st, backend="cpp", n_threads=-1)


def test_tier2_pipeline_edge_cases_noncontiguous_t1_fallback_moments_empty_and_bool_threads(
    monkeypatch,
):
    """Regression tests for non-contiguous arrays, T=1, missing _cpp, moments(order>4), N=0, and bool n_threads."""
    import sys

    rng = np.random.default_rng(909)
    has_cpp = _has_cpp_infer()

    # 1. Non-contiguous float64 & float32 sliced and transposed arrays parity
    fp_nc = FeaturePipeline(
        ["mean", "std", "temporal_moments", "fc_tril", "welch_psd"],
        fs=250.0,
        welch_nperseg=16,
        welch_noverlap=8,
    )
    if has_cpp:
        base_f64 = rng.normal(size=(3, 128, 2, 4, 1)).astype(np.float64)
        base_f32 = base_f64.astype(np.float32)
        t_src_f64 = rng.normal(size=(3, 2, 4, 64, 1)).astype(np.float64)
        t_src_f32 = t_src_f64.astype(np.float32)
        nc_cases = [
            base_f64[:, ::2, :, ::-1, :],
            base_f32[:, ::2, :, ::-1, :],
            np.transpose(t_src_f64, (0, 3, 1, 2, 4)),
            np.transpose(t_src_f32, (0, 3, 1, 2, 4)),
        ]
        for arr_nc in nc_cases:
            assert not arr_nc.flags["C_CONTIGUOUS"]
            out_py = fp_nc.transform(arr_nc, backend="numpy")
            out_c1 = fp_nc.transform(arr_nc, backend="cpp", n_threads=1)
            out_c2 = fp_nc.transform(arr_nc, backend="cpp", n_threads=2)
            assert out_c1.dtype == np.float32
            np.testing.assert_allclose(out_c1, out_py, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(out_c1, out_c2)

    # 2. T=1 single-sample edge case parity across float64 & float32
    if has_cpp:
        fp_t1 = FeaturePipeline(
            [
                "mean",
                "var",
                "std",
                "rms",
                "abs_energy",
                "temporal_moments",
                "welch_psd",
                "spectral_centroid",
                "fc_tril",
            ],
            fs=250.0,
            welch_nperseg=16,
            welch_noverlap=8,
        )
        for dtype in (np.float64, np.float32):
            arr_t1 = rng.normal(size=(3, 1, 1, 4, 1)).astype(dtype)
            out_t1_py = fp_t1.transform(arr_t1, backend="numpy")
            out_t1_c = fp_t1.transform(arr_t1, backend="cpp", n_threads=2)
            assert out_t1_c.shape == out_t1_py.shape
            assert out_t1_c.dtype == np.float32
            np.testing.assert_allclose(
                out_t1_c, out_t1_py, rtol=1e-5, atol=1e-5, equal_nan=True
            )
            np.testing.assert_allclose(
                out_t1_c[:, :4], arr_t1[:, 0, 0, :, 0].astype(np.float32), rtol=1e-6, atol=1e-6
            )

    # 3. Missing _cpp fallback: backend="auto" and "numpy" succeed; backend="cpp" raises RuntimeError
    tr_small = rng.normal(size=(2, 32, 1, 3, 1)).astype(np.float64)
    fp_fb = FeaturePipeline(["mean", "std", "welch_psd"], fs=250.0, welch_nperseg=16, welch_noverlap=8)
    ref_fb = fp_fb.transform(tr_small, backend="numpy")
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "tvb.simulator.backend.cpp._cpp", None)
        out_auto = fp_fb.transform(tr_small, backend="auto")
        out_def = fp_fb.transform(tr_small)
        out_np = fp_fb.transform(tr_small, backend="numpy")
        np.testing.assert_allclose(out_auto, ref_fb, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_def, ref_fb, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_np, ref_fb, rtol=1e-6, atol=1e-6)
        with pytest.raises(RuntimeError, match="unavailable"):
            fp_fb.transform(tr_small, backend="cpp")

    # 4. moments(order > 4) falls back cleanly under backend="auto" / "numpy", raises ValueError under backend="cpp"
    fp_m6 = FeaturePipeline(["moments"], feature_params={"order": 6})
    out_m6_np = fp_m6.transform(tr_small, backend="numpy")
    out_m6_auto = fp_m6.transform(tr_small, backend="auto")
    out_m6_def = fp_m6.transform(tr_small)
    assert out_m6_np.shape == (2, 7 * 3)
    assert np.all(np.isfinite(out_m6_np))
    np.testing.assert_allclose(out_m6_auto, out_m6_np, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out_m6_def, out_m6_np, rtol=1e-6, atol=1e-6)
    if has_cpp:
        with pytest.raises(ValueError):
            fp_m6.transform(tr_small, backend="cpp")

    # 5. N=0 parity across "cpp" and "numpy" (empty dict {} and 0-row arrays with 1D times_ms)
    fp_mm = FeaturePipeline({"Raw": ["mean"], "Bold": ["std"]})
    empty_5d = np.empty((0, 0, 1, 3, 1), dtype=np.float64)
    times_1d = np.arange(16, dtype=np.float64) * 4.0
    for bk in (["numpy", "cpp"] if has_cpp else ["numpy"]):
        out_dict = fp_mm.transform({}, backend=bk)
        assert out_dict.shape == (0, 0) and out_dict.dtype == np.float32
        assert fp_mm.last_feature_names == []
        assert fp_mm.last_token_shape is None

        out_mm_zero = fp_mm.transform(
            {"Raw": empty_5d, "Bold": empty_5d},
            times_ms={"Raw": times_1d, "Bold": times_1d},
            backend=bk,
        )
        assert out_mm_zero.shape == (0, 0) and out_mm_zero.dtype == np.float32

        out_s_zero = fp_fb.transform(empty_5d, times_ms=times_1d, backend=bk)
        assert out_s_zero.shape == (0, 0) and out_s_zero.dtype == np.float32
        assert fp_fb.last_feature_names == []

    # 6. Boolean n_threads rejected
    for bad_nt in (True, False, np.bool_(True)):
        for bk in (["auto", "numpy", "cpp"] if has_cpp else ["auto", "numpy"]):
            with pytest.raises(TypeError, match="n_threads"):
                fp_fb.transform(tr_small, backend=bk, n_threads=bad_nt)


@pytest.mark.parametrize(
    "alias,canon",
    [
        ("mean_abs_dev", "mad"),
        ("kuramoto", "kuramoto_sync"),
        ("coherence", "spectral_coherence"),
        ("fc_corrcoef_tril", "fc_tril"),
    ],
)
def test_feature_pipeline_canonicalizes_aliases_cpp_and_numpy(alias, canon):
    """FeaturePipeline must accept documented feature aliases on both C++ and NumPy paths."""
    rng = np.random.default_rng(7)
    ts = rng.standard_normal((128, 1, 5, 1))
    times_ms = np.arange(128, dtype=np.float64) * 10.0

    # Sequence form
    p_alias = FeaturePipeline([alias], fs=100.0, welch_nperseg=32)
    p_canon = FeaturePipeline([canon], fs=100.0, welch_nperseg=32)
    expected_py = p_canon.transform((times_ms, ts), use_cpp=False)
    np.testing.assert_allclose(
        p_alias.transform((times_ms, ts), use_cpp=False), expected_py, rtol=1e-5, atol=1e-5
    )
    if _has_cpp_infer():
        expected_cpp = p_canon.transform((times_ms, ts), use_cpp=True)
        np.testing.assert_allclose(
            p_alias.transform((times_ms, ts), use_cpp=True), expected_cpp, rtol=1e-5, atol=1e-5
        )

    # Mapping form
    pm_alias = FeaturePipeline({"Raw": [alias]}, fs=100.0, welch_nperseg=32)
    np.testing.assert_allclose(
        pm_alias.transform({"Raw": (times_ms, ts)}, use_cpp=False), expected_py, rtol=1e-5, atol=1e-5
    )
    if _has_cpp_infer():
        np.testing.assert_allclose(
            pm_alias.transform({"Raw": (times_ms, ts)}, use_cpp=True), expected_cpp, rtol=1e-5, atol=1e-5
        )


def test_features_pipeline_compile_mc_preserves_subnet_only_monitors():
    """compile_simulator_for_mc must preserve canonical subnet monitor names when no global monitors exist."""
    from tvb.simulator import integrators, models, monitors, mosaic
    from tvb.inference.features_pipeline import compile_simulator_for_mc

    sn1 = mosaic.Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=4,
    )
    sn1.add_monitor(monitors.Raw())
    sn2 = mosaic.Subnetwork(
        name="thalamus",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )
    sn2.add_monitor(monitors.SubSample(period=2.0))
    net = mosaic.NetworkSet(subnets=[sn1, sn2], projections=[])
    net.configure()
    sim = mosaic.Simulator(nets=net, simulation_length=10.0)
    sim.configure()

    pipe = FeaturePipeline({"cortex.Raw": ["mean"], "thalamus.SubSample": ["std"]})
    _, _, specs, scfg = compile_simulator_for_mc(sim, ["cortex.a"], pipe, n_steps=10)
    assert scfg["monitor_names"] == ["cortex.Raw", "thalamus.SubSample"]
    assert len(specs) == 2


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_feature_pipeline_integer_monitor_keys_roundtrip_compile_mc_and_record_fs():
    import json
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors
    from tvb.simulator.simulator import Simulator

    w = np.ones((4, 4)) - np.eye(4)
    conn = Connectivity(
        number_of_regions=4,
        weights=w,
        tract_lengths=w * 10.0,
        region_labels=np.array(["R0", "R1", "R2", "R3"]),
        centres=np.zeros((4, 3)),
    )
    conn.configure()
    sim = Simulator(
        connectivity=conn,
        model=models.Generic2dOscillator(),
        coupling=coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunStochastic(dt=0.5),
        monitors=(monitors.Raw(), monitors.TemporalAverage(period=2.0)),
        simulation_length=10.0,
    ).configure()

    fp = FeaturePipeline({0: ["mean"], 1: ["std"]})
    _, _, specs_orig, _ = compile_simulator_for_mc(sim, ["model.tau"], fp)

    fp_rt = FeaturePipeline.from_dict(json.loads(json.dumps(fp.to_dict())))
    _, _, specs_rt, scfg_rt = compile_simulator_for_mc(sim, ["model.tau"], fp_rt)
    assert [(s.monitor_idx, s.feature_names) for s in specs_rt] == [
        (s.monitor_idx, s.feature_names) for s in specs_orig
    ]
    assert fp_rt.monitor_fs[0] == pytest.approx(2000.0)
    assert fp_rt.monitor_fs[1] == pytest.approx(500.0)

    # _record_monitor_fs must also resolve stringified integer monitor keys
    from tvb.simulator.backend.mosaic_common import _build_monitor_registry

    mon_reg = _build_monitor_registry(monitors=list(sim.monitors))
    fp_rec = FeaturePipeline.from_dict(json.loads(json.dumps(fp.to_dict())))
    fp_rec._record_monitor_fs({0: 2000.0, 1: 500.0}, monitor_registry=mon_reg)
    assert fp_rec.monitor_fs[0] == pytest.approx(2000.0)
    assert fp_rec.monitor_fs[1] == pytest.approx(500.0)


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_compile_mosaic_simulator_for_mc_empty_monitors_falls_back_to_raw():
    """monitors=[] on mosaic.Simulator without subnet monitors must match NetworkSet Raw fallback."""
    from tvb.inference.npe import sample_prior_predictive

    sn = mosaic.Subnetwork(
        name="r",
        model=models.Generic2dOscillator(),
        nnodes=4,
        scheme=integrators.HeunDeterministic(dt=0.5),
    )
    net = mosaic.NetworkSet(subnets=[sn]).configure()
    sim = mosaic.Simulator(
        nets=net,
        simulation_length=10.0,
        monitors=[monitors.TemporalAverage(period=2.0)],
    ).configure()
    fp = FeaturePipeline(["mean"])

    _, _, specs_net, scfg_net = compile_simulator_for_mc(
        net, ["r.a"], fp, simulation_length=10.0, monitors=[]
    )
    _, _, specs_sim, scfg_sim = compile_simulator_for_mc(
        sim, ["r.a"], fp, simulation_length=10.0, monitors=[]
    )
    assert scfg_sim["monitor_names"] == scfg_net["monitor_names"]
    assert scfg_sim["monitor_periods"] == scfg_net["monitor_periods"]
    assert len(specs_sim) == len(specs_net) == 1

    prior = BoxUniform([-0.1], [0.1], names=["r.a"])
    res_cpp_net = sample_prior_predictive(
        net, prior, feature_pipeline=fp, n_sims=2, seed=7, simulation_length=10.0, monitors=[], backend="cpp"
    )
    res_cpp_sim = sample_prior_predictive(
        sim, prior, feature_pipeline=fp, n_sims=2, seed=7, simulation_length=10.0, monitors=[], backend="cpp"
    )
    res_np = sample_prior_predictive(
        sim, prior, feature_pipeline=fp, n_sims=2, seed=7, simulation_length=10.0, monitors=[], backend="numpy"
    )
    assert res_cpp_sim.features.shape == res_cpp_net.features.shape == res_np.features.shape == (2, 4)
    assert np.all(np.isfinite(res_np.features))
    np.testing.assert_allclose(res_cpp_sim.features, res_cpp_net.features, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_features_pipeline_high_order_moments_mc_not_implemented_and_auto_fallback():
    """moments(order > 4) must raise NotImplementedError in MC lowering and fall back cleanly under backend='auto'."""
    from tvb.inference.npe import sample_prior_predictive

    sn = mosaic.Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(),
        nnodes=2,
        scheme=integrators.HeunDeterministic(dt=0.5),
    )
    net = mosaic.NetworkSet(subnets=[sn]).configure()
    sim = mosaic.Simulator(
        nets=net,
        monitors=[monitors.Raw()],
        simulation_length=20.0,
    ).configure()
    fp_m5 = FeaturePipeline(["moments"], feature_params={"order": 5})

    with pytest.raises(NotImplementedError):
        fp_m5.compile_mc_specs()
    with pytest.raises(NotImplementedError):
        compile_simulator_for_mc(sim, ["ctx.a"], fp_m5, simulation_length=20.0)

    prior = BoxUniform([-0.5], [0.5], names=["ctx.a"])
    res_np = sample_prior_predictive(
        sim, prior, feature_pipeline=fp_m5, n_sims=2, seed=11, simulation_length=20.0, backend="numpy"
    )
    res_auto = sample_prior_predictive(
        sim, prior, feature_pipeline=fp_m5, n_sims=2, seed=11, simulation_length=20.0, backend="auto"
    )
    assert res_auto.features.shape == res_np.features.shape == (2, 12)
    np.testing.assert_allclose(res_auto.features, res_np.features, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not _has_cpp_infer(), reason="_cpp.infer is unavailable")
def test_classic_simulator_monitors_override_in_compile_mc_and_prior_predictive():
    """compile_simulator_for_mc and sample_prior_predictive must honor monitors override on classic Simulator."""
    from tvb.datatypes.connectivity import Connectivity
    from tvb.inference.npe import sample_prior_predictive
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    w = np.ones((4, 4), dtype=np.float64) - np.eye(4, dtype=np.float64)
    conn = Connectivity(
        number_of_regions=4,
        weights=w,
        tract_lengths=np.zeros((4, 4), dtype=np.float64),
        region_labels=np.array(["R0", "R1", "R2", "R3"]),
        centres=np.zeros((4, 3), dtype=np.float64),
    )
    conn.configure()
    ic = np.full((1, 2, 4, 1), 0.25, dtype=np.float64)
    orig_mon = monitors.TemporalAverage(period=1.0)
    sim = ClassicSimulator(
        connectivity=conn,
        model=models.Generic2dOscillator(),
        coupling=coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(orig_mon,),
        initial_conditions=ic,
        simulation_length=10.0,
    ).configure()

    override_mons = [monitors.SubSample(period=2.0), monitors.Raw()]
    fp_named = FeaturePipeline({"SubSample": ["mean"], "Raw": ["std"]})

    _, _, mc_specs, scfg = compile_simulator_for_mc(
        sim, ["a"], fp_named, simulation_length=10.0, monitors=override_mons
    )
    assert scfg["monitor_names"] == ["SubSample", "Raw"]
    np.testing.assert_allclose(scfg["monitor_periods"], [2.0, 0.5], rtol=1e-6, atol=1e-6)
    assert len(mc_specs) == 2
    assert len(sim.monitors) == 1 and type(sim.monitors[0]) is monitors.TemporalAverage

    prior = BoxUniform([-0.5], [0.5], names=["model.a"])
    res_cpp = sample_prior_predictive(
        sim,
        prior,
        feature_pipeline=fp_named,
        n_sims=2,
        seed=5,
        simulation_length=10.0,
        monitors=override_mons,
        backend="cpp",
    )
    res_np = sample_prior_predictive(
        sim,
        prior,
        feature_pipeline=fp_named,
        n_sims=2,
        seed=5,
        simulation_length=10.0,
        monitors=override_mons,
        backend="numpy",
    )
    sim_direct = ClassicSimulator(
        connectivity=conn,
        model=models.Generic2dOscillator(),
        coupling=coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[monitors.SubSample(period=2.0), monitors.Raw()],
        initial_conditions=ic.copy(),
        simulation_length=10.0,
    ).configure()
    res_cpp_direct = sample_prior_predictive(
        sim_direct,
        prior,
        feature_pipeline=fp_named,
        n_sims=2,
        seed=5,
        simulation_length=10.0,
        backend="cpp",
    )
    res_np_direct = sample_prior_predictive(
        sim_direct,
        prior,
        feature_pipeline=fp_named,
        n_sims=2,
        seed=5,
        simulation_length=10.0,
        backend="numpy",
    )
    assert res_np.feature_config["monitor_names_resolved"] == ["SubSample", "Raw"]
    assert res_cpp.features.shape == res_np.features.shape == (2, 8)
    np.testing.assert_allclose(res_cpp.features, res_cpp_direct.features, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(res_np.features, res_np_direct.features, rtol=0.0, atol=1e-7)
    assert not np.allclose(res_cpp.features[0], res_cpp.features[1])

    # Verify C++ row 0 features match classic Python execution at the exact C++ parameter draw.
    sim_ref = ClassicSimulator(
        connectivity=conn,
        model=models.Generic2dOscillator(a=np.array([float(res_cpp.theta[0, 0])])),
        coupling=coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[monitors.SubSample(period=2.0), monitors.Raw()],
        initial_conditions=ic.copy(),
        simulation_length=10.0,
    ).configure()
    (t_sub, d_sub), (t_raw, d_raw) = sim_ref.run()
    ref_feat = fp_named.transform(
        {"SubSample": d_sub[None, ...], "Raw": d_raw[None, ...]},
        fs={"SubSample": 1000.0 / 2.0, "Raw": 1000.0 / 0.5},
        times_ms={"SubSample": t_sub, "Raw": t_raw},
    )[0]
    np.testing.assert_allclose(res_cpp.features[0], ref_feat, rtol=1e-4, atol=1e-5)

