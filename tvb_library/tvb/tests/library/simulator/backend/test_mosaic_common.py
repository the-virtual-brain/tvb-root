"""Regression contracts for backend-neutral mosaic helpers."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tvb.simulator.backend import mosaic_common as common
from tvb.simulator.mosaic import coupling
from tvb.simulator.monitors import (
    AfferentCoupling, GlobalAverage, Raw, SubSample, TemporalAverage,
)


def test_monitor_chunk_size_and_partial_raw_aggregation():
    assert common._compute_chunk_size([Raw(), AfferentCoupling()], 0.1) == 1
    assert common._compute_chunk_size([
        TemporalAverage(period=0.6), TemporalAverage(period=0.4), AfferentCoupling(),
    ], 0.1) == 2
    for monitor in (Raw(), SubSample(period=0.4)):
        assert common._compute_chunk_size([TemporalAverage(period=0.6), monitor], 0.1) == 1
    times = np.arange(1, 6) * 0.1
    data = np.arange(5, dtype=np.float32).reshape(5, 1, 1, 1)
    raw = [(times, data, data + 10)]
    assert common._aggregate_raw_outputs(raw, 1) is raw
    [(t, d, c)] = common._aggregate_raw_outputs(raw, 2)
    np.testing.assert_allclose(t, [0.15, 0.35, 0.5])
    np.testing.assert_allclose(d.ravel(), [0.5, 2.5, 4])
    np.testing.assert_allclose(c.ravel(), [10.5, 12.5, 14])
    t, d = common._aggregate_chunks_to_period(times, data, 0.2, 0.1, 1)
    np.testing.assert_allclose(t, [0.15, 0.35])
    np.testing.assert_allclose(d.ravel(), [0.5, 2.5])
    t, d = common._aggregate_chunks_to_period(times[:1], data[:1], 0.2, 0.1, 1)
    assert t.shape == (0,)
    assert d.shape == (0, 1, 1, 1)


def _info(indices, dt=0.1, nvoi=1):
    return NS(node_indices=np.asarray(indices) if indices is not None else None,
              dt=dt, model=NS(variables_of_interest=list(range(nvoi))))


def test_merge_guards_and_connectome_ordered_averages():
    infos = [_info([2, 0]), _info([1])]
    assert common._can_merge_subnets(infos)
    for invalid in ([], [_info(None)], [_info([0]), _info([1], dt=0.2)],
                    [_info([0], dt=None)], [_info([0]), _info([1], nvoi=2)]):
        assert not common._can_merge_subnets(invalid)
    times = np.array([0.1, 0.2])
    first = np.array([[30, 10], [60, 40]], dtype=np.float32).reshape(2, 1, 2, 1)
    second = np.array([20, 50], dtype=np.float32).reshape(2, 1, 1, 1)
    outputs = [(times, first), (times, second)]
    [(t, data)] = common._merge_subnet_outputs(outputs, infos)
    np.testing.assert_array_equal(t, times)
    np.testing.assert_array_equal(data[:, 0, :, 0], [[10, 20, 30], [40, 50, 60]])
    [(t, data)] = common._merge_and_global_average(outputs, infos)
    np.testing.assert_array_equal(data.ravel(), [20, 50])
    [(t, data)] = common._merge_and_spatial_average(outputs, infos, [[0.5, 0, 0.5]])
    np.testing.assert_array_equal(data.ravel(), [20, 50])
    raw = [(t, d, d + 1) for t, d in outputs]
    monitors = [Raw(), SubSample(period=0.2), GlobalAverage(period=0.1),
                AfferentCoupling()]
    dispatched = common._apply_monitors(raw, monitors, 0.1, subnet_infos=infos)
    np.testing.assert_array_equal(dispatched[0][0][1], first)
    np.testing.assert_array_equal(dispatched[1][0][0], [0.2])
    np.testing.assert_array_equal(dispatched[2][0][1].ravel(), [20, 50])
    # AfferentCoupling inherits Raw: its streams stay per-subnet.
    np.testing.assert_array_equal(dispatched[3][0][1], first + 1)
    np.testing.assert_array_equal(dispatched[3][1][1], second + 1)


def test_monitor_runtime_copy_preserves_fields_and_isolates_arrays():
    monitor = NS(stock=np.arange(4), transient="kept")
    states = {("temporal_average", 0, 0): {"monitor": monitor, "step": 3}}
    copied = common._copy_monitor_states(states)
    runtime = copied[("temporal_average", 0, 0)]
    assert runtime["step"] == 3
    assert runtime["monitor"].transient == "kept"
    runtime["monitor"].stock[0] = 99
    assert monitor.stock[0] == 0
    runtime["step"] = 4
    assert states[("temporal_average", 0, 0)]["step"] == 3
    assert common._copy_monitor_states(None) is None


def _network(dts=(0.1, 0.2)):
    subnets = [NS(name=name, scheme=NS(dt=dt), projections=[])
               for name, dt in zip(("fast", "slow"), dts)]
    return NS(subnets=subnets, projections=[])


def test_master_clock_and_projection_source_dt_validation():
    network = _network()
    assert common._validate_multi_dt(network) == 0.1
    with pytest.raises(ValueError, match="integer multiples"):
        common._validate_multi_dt(_network((0.1, 0.15)))
    projection = NS(source=network.subnets[1], dt=0.1)
    network.projections.append(projection)
    with pytest.raises(ValueError, match="must match source subnetwork 'slow'"):
        common._validate_multi_dt(network)
    projection.dt = 0.2
    assert common._validate_multi_dt(network) == 0.1
    network.projections.clear()
    network.subnets[0].projections.append(NS(dt=0.2))
    with pytest.raises(ValueError, match="must match source subnetwork 'fast'"):
        common._validate_multi_dt(network)


def test_stim_master_grid_copies_pattern_without_mutating_original():
    from tvb.simulator.mosaic.stimulus_utils import constant_stim
    from tvb.simulator.mosaic.subnetwork import Subnetwork
    from tvb.simulator.integrators import HeunDeterministic
    from tvb.simulator.models.linear import Linear

    model = Linear()
    model.configure()
    subnet = Subnetwork(name="slow", model=model, nnodes=2,
                        scheme=HeunDeterministic(dt=0.2))
    stim = constant_stim(subnet, amplitude=2.0, simulation_length=0.6)
    original_time = stim.time.copy()
    copied = common._stim_master_grid(stim, 0.1, 8)
    assert copied is not stim
    assert copied.stimulus is not stim.stimulus
    assert copied.dt == 0.1
    np.testing.assert_allclose(copied.time, np.arange(9) * 0.1)
    np.testing.assert_array_equal(stim.time, original_time)
    assert stim.dt == 0.2
    assert common._stim_master_grid(copied, 0.1, 8) is copied


@pytest.mark.parametrize("cfun, ncvar, expected", [
    (None, 1, "none"), (coupling.Linear(), 1, "linear"),
    (coupling.Scaling(), 1, "scaling"), (coupling.Sigmoidal(), 1, "sigmoidal"),
    (coupling.Difference(), 1, "difference"), (coupling.Kuramoto(), 1, "kuramoto"),
    (coupling.HyperbolicTangent(), 1, "tanh"),
    (coupling.SigmoidalJansenRit(), 2, "sigmoidal_jr"),
    (coupling.SigmoidalJansenRit(), 1, "sigmoidal_jr_legacy"),
    (coupling.PreSigmoidal(), 1, "pre_sigmoidal"),
    (coupling.PreSigmoidal(dynamic=True), 2, "pre_sigmoidal_dynamic"),
])
def test_cfun_type_dispatch(cfun, ncvar, expected):
    assert common._cfun_type(NS(cfun=cfun, source_cvar=np.arange(ncvar))) == expected


def test_cfun_subclasses_still_rejected():
    class Unsupported(coupling.Linear):
        pass

    with pytest.raises(NotImplementedError, match="Unsupported"):
        common._cfun_type(NS(cfun=Unsupported(), source_cvar=np.array([0])))


def test_named_parameter_resolution_preserves_aliases_projection_and_model_order():
    network = _network()
    network.subnets[0].projections = [NS(name="intra", cfun=coupling.Linear())]
    network.projections = [NS(source=network.subnets[0], target=network.subnets[1],
                              cfun=coupling.Scaling())]
    descriptor, values = common._resolve_named_params(network, {
        "coupling_scale": [1, 2], "fast.intra.b": [3, 4], "slow.gamma": [-1, -2],
    })
    assert descriptor == [
        {"type": "cfun", "projection": "fast_to_slow", "param_idx": 0},
        {"type": "cfun", "projection": "intra", "param_idx": 1},
        {"type": "model", "subnet": "slow", "param": "gamma"},
    ]
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values, [[1, 3, -1], [2, 4, -2]])
    with pytest.raises(ValueError, match="same length"):
        common._resolve_named_params(network, {"scale": [1], "slow.gamma": [1, 2]})
    with pytest.raises(ValueError, match="Cannot resolve"):
        common._resolve_named_params(network, {"not_a_parameter": [1]})


def test_named_parameter_resolution_noise_and_obsnoise_scale():
    from tvb.simulator import integrators, models, noise
    from tvb.simulator.monitors import EEG
    from tvb.simulator.mosaic.network import NetworkSet
    from tvb.simulator.mosaic.subnetwork import Subnetwork

    det_net = _network()
    with pytest.raises(ValueError, match="no subnetwork has a stochastic"):
        common._resolve_named_params(det_net, {"noise_scale": [1.0]})

    stoch_net = NS(
        subnets=[
            NS(name="det", scheme=integrators.HeunDeterministic(dt=0.1), projections=[]),
            NS(
                name="stoch",
                scheme=integrators.HeunStochastic(
                    dt=0.1, noise=noise.Additive(nsig=np.array([0.05]))
                ),
                projections=[],
            ),
        ],
        projections=[],
    )
    desc, vals = common._resolve_named_params(
        stoch_net,
        {
            "noise_scale": [0.5, 2.0],
            "stoch.noise_scale": [1.0, 1.5],
            "stoch.nsig": [0.01, 0.02],
            "stoch.nsig.V": [0.03, 0.04],
            "stoch.nsig[1]": [0.05, 0.06],
            "stoch.nsig.V[2]": [0.07, 0.08],
        },
    )
    assert desc == [
        {"type": "noise_scale", "subnet": "stoch"},
        {"type": "noise_scale", "subnet": "stoch"},
        {"type": "nsig", "subnet": "stoch", "svar": None, "node_idx": -1},
        {"type": "nsig", "subnet": "stoch", "svar": "V", "node_idx": -1},
        {"type": "nsig", "subnet": "stoch", "svar": None, "node_idx": 1},
        {"type": "nsig", "subnet": "stoch", "svar": "V", "node_idx": 2},
    ]
    assert vals.shape == (2, 6)

    two_stoch = NS(
        subnets=[
            NS(
                name="s1",
                scheme=integrators.HeunStochastic(
                    dt=0.1, noise=noise.Additive(nsig=np.array([0.1]))
                ),
                projections=[],
            ),
            NS(
                name="s2",
                scheme=integrators.HeunStochastic(
                    dt=0.1, noise=noise.Additive(nsig=np.array([0.1]))
                ),
                projections=[],
            ),
        ],
        projections=[],
    )
    with pytest.raises(ValueError, match="Ambiguous sweep parameter 'noise_scale'"):
        common._resolve_named_params(two_stoch, {"noise_scale": [1.0]})

    # Monitor obsnoise_scale resolution & ambiguity checks
    from tvb.simulator.monitors import Projection

    mon_a = TemporalAverage(period=0.5)
    mon_b = Projection(period=0.5, obsnoise=noise.Additive(nsig=np.array([0.2])))
    mon_desc, _ = common._resolve_named_params(
        stoch_net, {"Projection.obsnoise_scale": [0.0, 2.5]}, monitors=[mon_a, mon_b]
    )
    assert mon_desc == [
        {"type": "obsnoise_scale", "monitor": "Projection", "monitor_idx": 1}
    ]
    with pytest.raises(ValueError, match="Unknown monitor"):
        common._resolve_named_params(
            stoch_net, {"Missing.obsnoise_scale": [1.0]}, monitors=[mon_a, mon_b]
        )

    dup_mons = [TemporalAverage(period=0.5), TemporalAverage(period=1.0)]
    with pytest.raises(ValueError, match="Ambiguous monitor name"):
        common._resolve_named_params(
            stoch_net, {"TemporalAverage.obsnoise_scale": [1.0]}, monitors=dup_mons
        )
    idx_desc, _ = common._resolve_named_params(
        stoch_net, {"TemporalAverage#1.obsnoise_scale": [2.0]}, monitors=dup_mons
    )
    assert idx_desc == [
        {"type": "obsnoise_scale", "monitor": "TemporalAverage#1", "monitor_idx": 1}
    ]

    sn_mon_desc, _ = common._resolve_named_params(
        stoch_net,
        {"stoch.Projection.obsnoise_scale": [3.0]},
        subnet_monitors={"stoch": [Projection(period=0.1, obsnoise=noise.Additive(nsig=np.array([0.1])))]},
    )
    assert sn_mon_desc == [
        {"type": "obsnoise_scale", "monitor": "stoch.Projection", "monitor_idx": 0}
    ]

    # NetworkSet.available_sweep_params exposes noise_scale shorthand & obsnoise_scale
    det_sn = Subnetwork(
        name="det",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=2,
    ).configure()
    stoch_sn = Subnetwork(
        name="mpr",
        model=models.MontbrioPazoRoxin(),
        scheme=integrators.HeunStochastic(
            dt=0.1, noise=noise.Additive(nsig=np.array([0.0]))
        ),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[det_sn, stoch_sn], projections=[]).configure()
    avail = ns.available_sweep_params(
        monitors=[mon_b, Projection(period=1.0, obsnoise=None)],
        subnet_monitors={"det": [Projection(period=0.1, obsnoise=noise.Additive(nsig=np.array([0.1])))]},
    )
    assert "noise_scale" in avail["noise"]
    assert "Projection#0.obsnoise_scale" in avail["noise"]
    assert "det.Projection.obsnoise_scale" in avail["noise"]
    assert "Projection#1.obsnoise_scale" not in avail["noise"]


def test_apply_monitors_global_and_spatial_average_aggregate_subperiod_chunks():
    """GlobalAverage and SpatialAverage must aggregate chunks when chunk_size < istep."""
    from tvb.simulator.monitors import Projection, SpatialAverage

    dt = 0.1
    times = np.arange(1, 11) * dt
    d0 = np.arange(10, dtype=np.float32).reshape(10, 1, 1, 1)
    d1 = (np.arange(10, dtype=np.float32) + 10).reshape(10, 1, 1, 1)

    sm_merged = np.array([[0.5, 0.5]])
    sa_merged = SpatialAverage(period=0.5)
    sa_merged.spatial_mean = sm_merged
    ga = GlobalAverage(period=0.5)
    proj = Projection(period=0.5, obsnoise=None)
    proj._gain = sm_merged

    infos_merged = [_info([0]), _info([1])]
    out_merged = common._apply_monitors(
        [(times, d0, d0), (times, d1, d1)],
        [Raw(), ga, sa_merged, proj],
        dt=dt,
        chunk_size=1,
        subnet_infos=infos_merged,
    )
    t_proj, d_proj = out_merged[3][0]
    np.testing.assert_allclose(t_proj, [0.3, 0.8])
    np.testing.assert_allclose(d_proj.ravel(), [7.0, 12.0])
    for idx in (1, 2):
        t_m, d_m = out_merged[idx][0]
        np.testing.assert_allclose(t_m, t_proj)
        np.testing.assert_allclose(d_m.ravel(), d_proj.ravel())

    # Also check non-merged path (single subnet without node_indices)
    sa_single = SpatialAverage(period=0.5)
    sa_single.spatial_mean = np.array([[1.0]])
    out_single = common._apply_monitors(
        [(times, d0, d0)],
        [Raw(), GlobalAverage(period=0.5), sa_single],
        dt=dt,
        chunk_size=1,
        subnet_infos=None,
    )
    t_ga1, d_ga1 = out_single[1][0]
    t_sa1, d_sa1 = out_single[2][0]
    np.testing.assert_allclose(t_ga1, [0.3, 0.8])
    np.testing.assert_allclose(d_ga1.ravel(), [2.0, 7.0])
    np.testing.assert_allclose(t_sa1, [0.3, 0.8])
    np.testing.assert_allclose(d_sa1.ravel(), [2.0, 7.0])


def test_apply_monitors_eeg_ref_vec_bold_5d_tavg_fallback_and_voi_slicing():
    """Cover host EEG ref subtraction, 5D wide Bold, TAvg/ACTAvg fallback, and VOI slicing."""
    from tvb.datatypes import equations
    from tvb.simulator.monitors import (
        AfferentCouplingTemporalAverage, Bold, EEG, SpatialAverage,
    )

    dt = 0.2
    times = np.arange(1, 5) * dt
    # 2 VOIs, 2 nodes, 1 mode
    data4 = np.arange(4 * 2 * 2 * 1, dtype=np.float32).reshape(4, 2, 2, 1)
    ctavg4 = data4 + 100.0

    # 1. Host EEG reference subtraction (non-wide and wide, with mask)
    eeg = EEG(period=dt, obsnoise=None)
    eeg._gain = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    eeg._ref_vec = np.array([0.25, 0.75], dtype=np.float64)
    eeg._ref_vec_mask = np.array([True, True, False])
    [[(t_eeg, d_eeg)]] = common._apply_monitors([(times, data4, ctavg4)], [eeg], dt=dt, is_wide=False)
    raw_proj = np.einsum("ij,tkj->tki", eeg._gain, data4[..., 0])[..., np.newaxis]
    ref_s = (0.25 * raw_proj[:, :, 0:1, :] + 0.75 * raw_proj[:, :, 1:2, :])
    np.testing.assert_allclose(d_eeg, raw_proj - ref_s, rtol=1e-6, atol=1e-6)
    assert d_eeg.dtype == np.float32

    data4w = np.concatenate([data4, data4 + 1.0], axis=-1)  # W=2
    [[(_, d_eeg_w)]] = common._apply_monitors([(times, data4w, data4w)], [eeg], dt=dt, is_wide=True)
    raw_proj_w = np.einsum("ij,tkjw->tkiw", eeg._gain, data4w)
    ref_w = (0.25 * raw_proj_w[:, :, 0:1, :] + 0.75 * raw_proj_w[:, :, 1:2, :])
    np.testing.assert_allclose(d_eeg_w, raw_proj_w - ref_w, rtol=1e-6, atol=1e-6)

    # 2. Host Bold on 5D wide data (T=4, V=1, S=2, M=2, W=3)
    data5 = np.arange(4 * 1 * 2 * 2 * 3, dtype=np.float32).reshape(4, 1, 2, 2, 3)
    bold_w = Bold(period=0.4, hrf_length=0.8, hrf_kernel=equations.Gamma(parameters={"tau": 0.2, "n": 2, "a": 1.0}))
    [[(_, b5_out)]] = common._apply_monitors([(times, data5, data5)], [bold_w], dt=dt, is_wide=True)
    assert b5_out.shape == (2, 1, 2, 2, 3)
    for lane in range(3):
        bold_ref = Bold(period=0.4, hrf_length=0.8, hrf_kernel=equations.Gamma(parameters={"tau": 0.2, "n": 2, "a": 1.0}))
        [[(_, b_lane)]] = common._apply_monitors(
            [(times, data5[..., lane], data5[..., lane])], [bold_ref], dt=dt, is_wide=False,
        )
        np.testing.assert_allclose(b5_out[..., lane], b_lane, rtol=1e-6, atol=1e-6)

    # 3. TemporalAverage & AfferentCouplingTemporalAverage when temporal_raw_outputs is None
    ta = TemporalAverage(period=0.4, variables_of_interest=np.array([1]))
    acta = AfferentCouplingTemporalAverage(period=0.4, variables_of_interest=np.array([1]))
    out_ta = common._apply_monitors(
        [(times, data4, ctavg4)], [ta, acta], dt=dt, chunk_size=1, temporal_raw_outputs=None,
    )
    t_ta, d_ta = out_ta[0][0]
    t_acta, d_acta = out_ta[1][0]
    np.testing.assert_allclose(t_ta, [0.3, 0.7])
    np.testing.assert_allclose(d_ta[:, 0, :, 0], [data4[:2, 1, :, 0].mean(axis=0), data4[2:4, 1, :, 0].mean(axis=0)])
    np.testing.assert_allclose(t_acta, [0.3, 0.7])
    np.testing.assert_allclose(d_acta[:, 0, :, 0], [ctavg4[:2, 1, :, 0].mean(axis=0), ctavg4[2:4, 1, :, 0].mean(axis=0)])

    # 4. GlobalAverage, SpatialAverage (including spatial_mean=None), Raw, SubSample VOI slicing
    ga_v = GlobalAverage(period=dt, variables_of_interest=np.array([1]))
    sa_none = SpatialAverage(period=dt, variables_of_interest=np.array([1]))
    sa_none.spatial_mean = None
    sa_mat = SpatialAverage(period=dt, variables_of_interest=np.array([1]))
    sa_mat.spatial_mean = np.array([[0.25, 0.75]], dtype=np.float32)
    raw_v = Raw(variables_of_interest=np.array([1]))
    sub_v = SubSample(period=0.4, variables_of_interest=np.array([1]))
    out_voi = common._apply_monitors(
        [(times, data4, ctavg4)], [ga_v, sa_none, sa_mat, raw_v, sub_v], dt=dt, chunk_size=1,
    )
    np.testing.assert_allclose(out_voi[0][0][1], data4[:, [1]].mean(axis=2, keepdims=True))
    np.testing.assert_allclose(out_voi[1][0][1], data4[:, [1]])
    np.testing.assert_allclose(out_voi[2][0][1], np.einsum("ij,tkj...->tki...", sa_mat.spatial_mean, data4[:, [1]]))
    np.testing.assert_allclose(out_voi[3][0][1], data4[:, [1]])
    np.testing.assert_allclose(out_voi[4][0][1], data4[[1, 3]][:, [1]])


def test_sweep_result_features_windows_ms_none_and_stft_svar_fallback():
    """Verify windows_ms=None guard and stft_tokens multi-VOI fallback when traces exist."""
    times = np.arange(1, 33, dtype=np.float64) * 1.0
    # (sweep=2, time=32, svar=2, node=2, lane=1)
    tavg_arr = np.zeros((2, 32, 2, 2, 1), dtype=np.float32)
    tavg_arr[:, :, 0, :, 0] = np.sin(0.2 * times)[None, :, None]
    tavg_arr[:, :, 1, :, 0] = 5.0 * np.cos(0.4 * times)[None, :, None] + 2.0

    sentinel_mean = np.full((2, 2, 2), 42.0, dtype=np.float64)
    res_fast = common.SweepResult(
        online_features={"sub": {"mean": sentinel_mean}},
        online_feature_windows=None,
    )
    out_fast = res_fast.features(["mean"], svar=1, windows_ms=None)
    np.testing.assert_array_equal(out_fast["mean"], sentinel_mean[:, 1, :])

    res_win = common.SweepResult(
        tavg={"sub": tavg_arr},
        merged_tavg=tavg_arr,
        times=times,
        online_features={"sub": {"mean": np.zeros((2, 1, 2, 2), dtype=np.float64)}},
        online_feature_windows=[(0.0, 16.0)],
    )
    out_unwin = res_win.features(["mean"], svar=1, fs=1000.0, windows_ms=None)
    np.testing.assert_allclose(out_unwin["mean"], tavg_arr[:, :, 1, :, 0].mean(axis=1), rtol=1e-6, atol=1e-6)

    fake_tok = np.full((2, 5, 4), -999.0, dtype=np.float64)
    res_with_traces = common.SweepResult(
        tavg={"sub": tavg_arr},
        merged_tavg=tavg_arr,
        times=times,
        online_features={"sub": {"stft_tokens": fake_tok}},
    )
    f_s0 = res_with_traces.features(["stft_tokens"], svar=0, fs=1000.0)
    np.testing.assert_array_equal(f_s0["stft_tokens"], fake_tok)
    f_s1 = res_with_traces.features(
        ["stft_tokens"], svar=1, fs=1000.0, stft_win_samples=8, stft_hop_samples=4, stft_f_max_hz=200.0,
    )
    assert not np.allclose(f_s1["stft_tokens"], -999.0)

    res_no_traces = common.SweepResult(online_features={"sub": {"stft_tokens": fake_tok}})
    f_nt_s1 = res_no_traces.features(["stft_tokens"], svar=1)
    np.testing.assert_array_equal(f_nt_s1["stft_tokens"], fake_tok)


