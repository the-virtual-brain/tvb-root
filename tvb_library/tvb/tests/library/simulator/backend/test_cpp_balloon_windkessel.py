# -*- coding: utf-8 -*-
"""Local, global, public, sweep, and IR Balloon-Windkessel test suite.

Covers:
* Local ``Recorder(monitor=BalloonWindkessel(...))`` post-update 10 ms drive windows,
  independent per-region and per-SIMD-lane hemodynamics, partial-window snapshot/resume,
  atomic close/restore guards, and validation checks.
* Global master-clock gathered ``BalloonWindkessel`` across disjoint/permuted sources,
  co-clock and mixed-rate cadences, and binary32-rounded dt snapshots.
* Public opt-in lowering, global/local route guards, companion projection fingerprinting,
  and classic Simulator refusal before configuration/recording.
* Parameter sweeps (global and local BW, mixed clocks, coupled sweeps, stochastic partial
  group seed padding, and notebook sweep integration).
* IR runner execution and mid-window local + global IR checkpoint continuation.
"""

from __future__ import annotations

from collections import UserList
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes.sensors import SensorsEEG
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.backend.cpp.backend import CppBackend
from tvb.simulator.backend.cpp.ir_adapters import run_mosaic_slice
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.recorder import Recorder

from .balloon_windkessel_reference import solve_averaged_drive

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip("_cpp.ir submodule not available in this build", allow_module_level=True)
ir = _cpp.ir


@pytest.fixture
def cpp():
    return pytest.importorskip("tvb.simulator.backend.cpp.backend")




# ===========================================================================
# Local Recorder Balloon-Windkessel
# ===========================================================================


_BW_DT = 2.5  # master clock in ms


_BW_CADENCE = 2  # a slow subnetwork updates every second master tick


_BW_TICKS_PER_WINDOW = int(round(10.0 / _BW_DT))  # eligible updates per 10 ms drive window


_BW_BASELINE = 1.25


_BW_SCALE = -0.25


_BW_PERIOD = 20.0


_BW_RECORDER_SLOT_BASE = 10000


_BW_INITIAL = np.array([[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]])[..., None]


_BW_SLOPE = np.array([[0.0, 1 / 256, -1 / 128], [1 / 128, -1 / 256, 1 / 64]])[..., None]


def _bw_subnet(name="regions", *, cadence=1, master_dt=_BW_DT, regions=(0, 1, 2),
            voi_order=("W", "V"), node_indices=None, model=None):
    regions = list(regions)
    if model is None:
        params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
        params.update(d=[1.0], tau=[1.0], gamma=[1.0],
                      I=_BW_SLOPE[0, regions, 0], a=_BW_SLOPE[1, regions, 0])
        model = models.Generic2dOscillator(
            variables_of_interest=voi_order,
            **{key: np.array(value) for key, value in params.items()},
        )
    return Subnetwork(
        name=name, model=model, nnodes=len(regions),
        scheme=integrators.EulerDeterministic(dt=cadence * master_dt),
        node_indices=None if node_indices is None else np.asarray(node_indices, dtype=np.int64),
    )


def _bw_network(*subnets):
    return NetworkSet(subnets=list(subnets) or [_bw_subnet()]).configure()


def _bw_clocks_network():
    """A fast companion fixes the 2.5 ms master clock; the slow subnet keeps k=2.

    A lone 5 ms subnetwork would itself become the 5 ms master and run at k=1, so
    the nontrivial cadence only exists alongside a faster source.
    """
    return _bw_network(_bw_subnet("fast"), _bw_subnet("slow", cadence=_BW_CADENCE))


def _bw_two_subnet_ics():
    return [_bw_initial(), _bw_initial()]


def _bw_initial(regions=(0, 1, 2)):
    return _BW_INITIAL[:, list(regions)]


def _bw_monitor(period=_BW_PERIOD, **changes):
    return monitors.BalloonWindkessel(**dict(dict(
        period=period, variables_of_interest=np.array([0]),
        drive_baseline=_BW_BASELINE, drive_scale=_BW_SCALE,
    ), **changes))


def _bw_oracle(*, source_dt=_BW_DT, n_updates, period=_BW_PERIOD, regions=(0, 1, 2)):
    """Complete-window BOLD for the known post-step observed rows of one region set."""
    regions = list(regions)
    post_step = (_BW_INITIAL[1, regions, 0]
                 + source_dt * np.arange(1, n_updates + 1)[:, None] * _BW_SLOPE[1, regions, 0])
    return solve_averaged_drive(
        post_step, neural_dt_ms=source_dt, hemo_dt_ms=5.0,
        baseline=_BW_BASELINE, gain_per_s2_per_observation=_BW_SCALE,
    ).windowed_bold(period)


def _bw_assert_stream(stream, expected, *, regions=(0, 1, 2)):
    times, values = stream
    exp_t, _, exp_x = expected
    assert times.dtype == np.float64 and values.dtype == np.float32
    np.testing.assert_array_equal(times, exp_t)
    assert values.shape == (len(exp_t), 1, len(regions), 1)
    np.testing.assert_allclose(values[:, 0, :, 0], exp_x, rtol=1e-7, atol=1e-10)


def _bw_run_local(be, net, nstep, bw, *, name="regions", initial_states=None, **kwargs):
    """Backend-level single-recorder run; returns that subnetwork's stream list."""
    _, streams = be.run_network(
        net, nstep, subnet_monitors={name: [bw]},
        initial_states=initial_states or [_bw_initial()], **kwargs,
    )
    return streams[name]


def _bw_trace_native_runs(cpp, monkeypatch):
    """Record native calls; local BW streams must use Local scope, never Global."""
    ir = cpp._cpp.ir
    orig_plan = cpp.CompiledCppSim._plan_run
    orig_run = cpp.CompiledCppSim._run_ir_runner
    calls = []

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        for sp in plan_info["ir_specs"]:
            if sp.kind == ir.MonitorKind.BalloonWindkessel and sp.scope == ir.MonitorScope.Global:
                pytest.fail("local BW streams must use MonitorScope.Local, not Global")
        return plan_info

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        calls.append(int(nstep))
        return orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs)

    monkeypatch.setattr(cpp.CompiledCppSim, "_plan_run", spy_plan)
    monkeypatch.setattr(cpp.CompiledCppSim, "_run_ir_runner", spy_run)
    return calls


def test_local_bw_recorder_matches_global_monitor_under_matching_drives(cpp, monkeypatch):
    be, net, bw = cpp.CppBackend(), _bw_network(), _bw_monitor()
    # 35 master ticks = 87.5 ms: eight complete 10 ms windows, four output
    # periods, and the window plus tick still open at the end.
    nstep = 2 * 4 * _BW_TICKS_PER_WINDOW + 3
    # The global reference is taken before tracing: the global route drains
    # through take_global_monitor_outputs, the local route must not. Backend
    # monitor outputs are list[monitor][subnet] of (times, data).
    global_out, = be.run_network(net, nstep, monitors=[bw], initial_states=[_bw_initial()])
    assert isinstance(global_out, list) and len(global_out) == 1
    global_t, global_x = global_out[0]
    calls = _bw_trace_native_runs(cpp, monkeypatch)
    local_out = _bw_run_local(be, net, nstep, bw)
    assert isinstance(local_out, list) and len(local_out) == 1
    local_t, local_x = local_out[0]
    assert local_t.shape == global_t.shape and local_x.shape == global_x.shape
    np.testing.assert_array_equal(local_t, global_t)
    np.testing.assert_array_equal(local_x, global_x)
    _bw_assert_stream((local_t, local_x), _bw_oracle(n_updates=nstep))
    assert calls == [nstep]


def test_local_bw_uses_observed_voi_order_and_calibration(cpp):
    be = cpp.CppBackend()
    nstep = 2 * _BW_TICKS_PER_WINDOW
    # Observed index 0 is V here; its post-step row advances by dt * I.
    [stream] = _bw_run_local(be, _bw_network(_bw_subnet(voi_order=("V", "W"))), nstep, _bw_monitor())
    post_step = _BW_INITIAL[0, :, 0] + _BW_DT * np.arange(1, nstep + 1)[:, None] * _BW_SLOPE[0, :, 0]
    _bw_assert_stream(stream, solve_averaged_drive(
        post_step, neural_dt_ms=_BW_DT, hemo_dt_ms=5.0, baseline=_BW_BASELINE,
        gain_per_s2_per_observation=_BW_SCALE,
    ).windowed_bold(_BW_PERIOD))

    # Zero scale is a valid explicit calibration: rest state, identically zero BOLD.
    [flat] = _bw_run_local(be, _bw_network(), int(_BW_PERIOD / _BW_DT), _bw_monitor(drive_scale=0.0))
    np.testing.assert_array_equal(flat[0], [_BW_PERIOD / 2])
    np.testing.assert_array_equal(flat[1], np.zeros((1, 1, 3, 1)))
    [signed] = _bw_run_local(be, _bw_network(), int(_BW_PERIOD / _BW_DT), _bw_monitor(drive_scale=-_BW_SCALE))
    [plain] = _bw_run_local(be, _bw_network(), int(_BW_PERIOD / _BW_DT), _bw_monitor())
    assert not np.array_equal(signed[1], plain[1])


def test_local_bw_counts_only_eligible_source_updates(cpp):
    be = cpp.CppBackend()
    net = _bw_clocks_network()
    compiled = be.compile(net)
    fast, slow = compiled._analysis.subnets
    assert (fast.k, slow.k) == (1, _BW_CADENCE)
    assert compiled._analysis.dt == _BW_DT and slow.dt == _BW_CADENCE * _BW_DT
    bw = _bw_monitor()
    mons, ics = {"slow": [bw]}, _bw_two_subnet_ics()
    # The first master tick arms the runner; the remaining ticks advance the same
    # IrRunner one tick at a time instead of restarting the run.
    [stream] = compiled.run(1, subnet_monitors=mons, initial_states=ics)[1]["slow"]
    runner = compiled._last_runner
    streams = [stream]
    releases = []
    for tick in range(1, 18):
        if tick > 1:
            [(ts, data)] = runner.run(1)
            stream = (np.asarray(ts), np.asarray(data))
            streams.append(stream)
        assert runner.t_abs == tick
        updates = tick // _BW_CADENCE
        if tick % _BW_CADENCE:
            # An ineligible master tick neither observes nor advances the drive.
            assert stream[0].size == 0 and stream[1].size == 0
        if stream[0].size:
            releases.append(tick)
    assert updates == 8
    assert releases == [8, 16]
    expected = _bw_oracle(source_dt=_BW_CADENCE * _BW_DT, n_updates=updates)
    np.testing.assert_array_equal(expected[0], [10.0, 30.0])
    _bw_assert_stream(tuple(np.concatenate(parts) for parts in zip(*streams)), expected)


def test_local_bw_supports_independent_physical_source_clocks(cpp):
    be = cpp.CppBackend()
    net = _bw_clocks_network()
    nstep = 3 * 4 * _BW_TICKS_PER_WINDOW  # 120 ms of physical time for both clocks
    _, streams = be.run_network(
        net, nstep, initial_states=_bw_two_subnet_ics(),
        subnet_monitors={"fast": [_bw_monitor()], "slow": [_bw_monitor()]},
    )
    _bw_assert_stream(streams["fast"][0], _bw_oracle(source_dt=_BW_DT, n_updates=nstep))
    _bw_assert_stream(streams["slow"][0],
                   _bw_oracle(source_dt=_BW_CADENCE * _BW_DT, n_updates=nstep // _BW_CADENCE))
    # Equal physical runtime and output period give the same release grid and row
    # count; only the sampled drive differs because each drive window holds a
    # different number of eligible updates.
    np.testing.assert_array_equal(streams["fast"][0][0], streams["slow"][0][0])
    assert streams["fast"][0][1].shape == streams["slow"][0][1].shape
    assert not np.array_equal(streams["fast"][0][1], streams["slow"][0][1])
    # This layout has no canonical global node mapping and remains unsupported.
    with pytest.raises(ValueError, match="compatible regional sources"):
        be.run_network(net, nstep, monitors=[_bw_monitor()], initial_states=_bw_two_subnet_ics())


@pytest.mark.parametrize("chunk", [1, 3, 7, 13])
def test_local_bw_chunks_and_partial_tails_are_chunk_independent(cpp, chunk):
    be, net, bw = cpp.CppBackend(), _bw_network(), _bw_monitor()
    nstep = 15 * _BW_TICKS_PER_WINDOW + 1  # 15 drive windows: one open output window
    [whole] = _bw_run_local(be, net, nstep, bw)
    [part] = _bw_run_local(be, net, nstep, bw, chunk_size=chunk)
    np.testing.assert_array_equal(part[0], whole[0])
    np.testing.assert_array_equal(part[1], whole[1])
    # Seven complete 20 ms periods; the open window and the partial tick are dropped.
    assert whole[0].size == 7
    _bw_assert_stream(whole, _bw_oracle(n_updates=nstep // _BW_TICKS_PER_WINDOW * _BW_TICKS_PER_WINDOW))
    [tail] = _bw_run_local(be, net, 3, bw)
    assert tail[0].size == 0 and tail[1].shape == (0, 1, 3, 1)


def test_local_bw_fresh_run_rearms_windows_and_hemodynamics(cpp):
    be = cpp.CppBackend()
    compiled = be.compile(_bw_network())
    bw = _bw_monitor()
    first = compiled.run(13, subnet_monitors={"regions": [bw]},
                         initial_states=[2 * _bw_initial()])[1]["regions"][0]
    # 32.5 ms holds one complete 20 ms period; the rest stays open.
    assert first[0].size == 1
    assert compiled._last_runner.t_abs == 13
    # A second, fresh run must not inherit either window or the ODE state.
    second = compiled.run(9, subnet_monitors={"regions": [bw]},
                          initial_states=[_bw_initial()])[1]["regions"][0]
    _bw_assert_stream(second, _bw_oracle(n_updates=9))
    assert compiled._last_runner.t_abs == 9


def test_local_bw_regions_advance_independently(cpp):
    be, nstep = cpp.CppBackend(), 2 * 4
    [joint] = _bw_run_local(be, _bw_network(), nstep, _bw_monitor())
    for region in range(3):
        [solo] = _bw_run_local(
            be, _bw_network(_bw_subnet(regions=(region,))), nstep, _bw_monitor(),
            initial_states=[_bw_initial((region,))],
        )
        np.testing.assert_array_equal(joint[0], solo[0])
        np.testing.assert_allclose(joint[1][:, 0, region, 0], solo[1][:, 0, 0, 0],
                                   rtol=0, atol=0)
        _bw_assert_stream(solo, _bw_oracle(n_updates=nstep, regions=(region,)), regions=(region,))


def test_local_bw_node_order_does_not_change_local_output(cpp):
    be, nstep = cpp.CppBackend(), 2 * 4
    [plain] = _bw_run_local(be, _bw_network(_bw_subnet(node_indices=None)), nstep, _bw_monitor())
    [permuted] = _bw_run_local(be, _bw_network(_bw_subnet(node_indices=(2, 0, 1))), nstep, _bw_monitor())
    # Local Recorder output stays in subnetwork-local region order.
    np.testing.assert_array_equal(permuted[0], plain[0])
    np.testing.assert_array_equal(permuted[1], plain[1])


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_local_bw_supports_simd_widths_without_a_width_one_limit(cpp, width):
    be, net, nstep = cpp.CppBackend(), _bw_network(), 2 * 4
    [stream] = be.compile(net, width=width).run(
        2 * _BW_TICKS_PER_WINDOW, subnet_monitors={"regions": [_bw_monitor()]},
        initial_states=[_bw_initial()],
    )[1]["regions"]
    times, values = stream
    expected = _bw_oracle(n_updates=2 * _BW_TICKS_PER_WINDOW)
    assert values.shape == (len(times), 1, 3, width)
    np.testing.assert_array_equal(times, expected[0])
    for lane in range(width):
        np.testing.assert_allclose(values[:, 0, :, lane], expected[2], rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_local_bw_lane_permutation_matches_independent_width_one_controls(cpp, width):
    """Lanes hold independent regional hemodynamics; permutation only permutes output."""
    be = cpp.CppBackend()
    net = _bw_network()
    window_ticks = _BW_TICKS_PER_WINDOW
    native_steps = 6 * window_ticks  # six 10 ms drive windows, three output periods
    lanes = np.array([0.5, -0.25, 0.125, 0.375, -0.5, 0.25, 0.75, -0.125,
                      0.0625, -0.375, 0.625, 0.1875, -0.1875, 0.3125,
                      -0.4375, 0.875], dtype=np.float32)[:width]
    per_node = np.array([0.1, 0.2, -0.1], dtype=np.float32)
    ic_wide = np.broadcast_to(_bw_initial().astype(np.float32)[..., None], (2, 3, 1, width)).copy()
    ic_wide[1, :, 0, :] += per_node[:, None] * lanes[None, :]
    ic_wide = np.ascontiguousarray(ic_wide, dtype=np.float32)

    [stream] = be.compile(net, width=width).run(
        native_steps, subnet_monitors={"regions": [_bw_monitor()]}, initial_states=[ic_wide],
    )[1]["regions"]
    times, values = stream
    assert values.shape == (3, 1, 3, width)
    for lane in range(width):
        lane_ic = np.ascontiguousarray(ic_wide[..., lane:lane + 1], dtype=np.float32)
        [ctrl] = be.compile(net, width=1).run(
            native_steps, subnet_monitors={"regions": [_bw_monitor()]}, initial_states=[lane_ic],
        )[1]["regions"]
        np.testing.assert_array_equal(times, ctrl[0])
        np.testing.assert_array_equal(values[:, 0, :, lane], ctrl[1][:, 0, :, 0])
    if width > 1:
        assert len({values[:, 0, 0, lane].tobytes() for lane in range(width)}) == width
    [perm_stream] = be.compile(net, width=width).run(
        native_steps,
        subnet_monitors={"regions": [_bw_monitor()]},
        initial_states=[np.ascontiguousarray(ic_wide[..., ::-1], dtype=np.float32)],
    )[1]["regions"]
    np.testing.assert_array_equal(perm_stream[0], times)
    np.testing.assert_array_equal(perm_stream[1], values[..., ::-1])


def test_local_bw_late_lane_drive_close_failure_commits_nothing(cpp):
    """A rejected window close leaves the runner at the pre-failure tick and recoverable."""
    from tvb.simulator.backend.cpp import ir_adapters as _ir_adapters

    ir = cpp._cpp.ir
    window_ticks = _BW_TICKS_PER_WINDOW
    ns_spec, mon_specs = _ir_adapters.lower_mosaic_network(
        _bw_network(),
        monitors=[],
        subnet_monitors={"regions": [_bw_monitor()]},
        profile=ir.ScientificProfile.MosaicLegacy,
        nstep=window_ticks,
    )
    cnet = ir.compile_network(ns_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)
    runner = ir.IrRunner(cnet, mplan)
    ic_bad = _bw_initial().astype(np.float32).copy()
    # Region 2 gets an extreme observation so RK4 fails on region 2 at window close.
    ic_bad[1, 2, 0] = 1e9
    runner.set_initial_state(0, ic_bad)

    # Three eligible updates accumulate normally; the fourth closes the window.
    runner.advance(window_ticks - 1)
    assert runner.t_abs == window_ticks - 1
    before_ckpt = bytes(runner.snapshot().to_bytes())
    with pytest.raises(RuntimeError, match="invalid calibrated drive or RK4 domain failure"):
        runner.advance(1)
    assert runner.t_abs == window_ticks - 1
    assert runner.has_terminal_error() is True
    # Restoring the pre-failure checkpoint recovers cleanly.
    runner.restore(ir.IrCheckpoint.from_bytes(before_ckpt))
    assert runner.has_terminal_error() is False
    assert runner.t_abs == window_ticks - 1


@pytest.mark.parametrize("cadence", [1, _BW_CADENCE])
@pytest.mark.parametrize("split", [7, 11, 13])
def test_local_bw_restore_continues_both_partial_windows(cpp, cadence, split):
    be, bw = cpp.CppBackend(), _bw_monitor()
    if cadence == 1:
        net, name, ics = _bw_network(), "regions", [_bw_initial()]
    else:
        net, name, ics = _bw_clocks_network(), "slow", _bw_two_subnet_ics()
    # 80 master ticks = 200 ms = ten 20 ms output periods for both source clocks.
    stop = 80
    mons = {name: [bw]}
    compiled = be.compile(net)
    source = compiled._analysis.subnets[-1]
    assert source.k == cadence and source.dt == cadence * compiled._analysis.dt
    _, snap, head = compiled.run(split, subnet_monitors=mons, initial_states=ics,
                                 return_snapshot=True)
    assert snap["step"] == split
    assert isinstance(snap["ir_checkpoint"], bytes) and len(snap["ir_checkpoint"]) > 0
    assert snap["monitor_sig"]["has_strict_local"] is True
    assert snap["plan_hash"] == snap["monitor_sig"]["plan_hash"]
    _, tail = be.compile(net).resume(
        snap, stop - split, chunk_size=3, subnet_monitors=mons,
    )
    _, whole = be.compile(net).run(stop, subnet_monitors=mons, initial_states=ics)
    expected = _bw_oracle(source_dt=cadence * _BW_DT, n_updates=stop // cadence)
    _bw_assert_stream(
        tuple(np.concatenate(parts) for parts in zip(head[name][0], tail[name][0])),
        expected,
    )
    released = head[name][0][0].size
    np.testing.assert_array_equal(tail[name][0][0], whole[name][0][0][released:])
    np.testing.assert_array_equal(tail[name][0][1], whole[name][0][1][released:])


def test_local_bw_restore_state_records_both_open_windows(cpp):
    ir = cpp._cpp.ir
    be, bw = cpp.CppBackend(), _bw_monitor()
    sim = be.compile(_bw_network())
    _, snap, head = sim.run(
        7, subnet_monitors={"regions": [bw]}, initial_states=[_bw_initial()],
        return_snapshot=True,
    )
    assert head["regions"][0][0].size == 0
    assert snap["step"] == 7 and snap["monitor_sig"]["has_strict_local"] is True
    # The exported IrCheckpoint round-trips identically through the armed IrRunner.
    ckpt = ir.IrCheckpoint.from_bytes(snap["ir_checkpoint"])
    sim._last_runner.restore(ckpt)
    assert bytes(sim._last_runner.snapshot().to_bytes()) == snap["ir_checkpoint"]
    # Resuming for 1 step closes the first 20 ms output window identically to an unsplit run.
    _, tail = be.compile(_bw_network()).resume(snap, 1, subnet_monitors={"regions": [bw]})
    _bw_assert_stream(tail["regions"][0], _bw_oracle(n_updates=8))


def _bw_atomic_monitors():
    return {"fast": [_bw_monitor(), monitors.TemporalAverage(period=2 * _BW_DT)],
            "slow": [_bw_monitor(period=3 * 10.0)]}


@pytest.mark.parametrize("change", [
    "period", "baseline", "scale", "voi", "source", "cadence", "clock",
    "node-order", "missing-recorder", "extra-recorder", "corrupt-ckpt",
    "truncated-ckpt", "missing-ckpt", "step-mismatch", "bool-step",
])
def test_local_bw_restore_rejects_incompatible_sets_atomically(cpp, change):
    be = cpp.CppBackend()
    net = _bw_clocks_network()
    mons, ics = _bw_atomic_monitors(), _bw_two_subnet_ics()
    sim = be.compile(net)
    _, snap, _ = sim.run(7, subnet_monitors=mons, initial_states=ics, return_snapshot=True)
    runner = sim._last_runner
    before_bytes = bytes(runner.snapshot().to_bytes())

    req_net = _bw_clocks_network()
    req_mons = _bw_atomic_monitors()
    cand_snap = deepcopy(snap)
    if change == "period":
        req_mons["slow"][0] = _bw_monitor(period=4 * 10.0)
    elif change == "baseline":
        req_mons["slow"][0] = _bw_monitor(period=3 * 10.0, drive_baseline=_BW_BASELINE + 1.0)
    elif change == "scale":
        req_mons["slow"][0] = _bw_monitor(period=3 * 10.0, drive_scale=-_BW_SCALE)
    elif change == "voi":
        req_mons["slow"][0] = _bw_monitor(period=3 * 10.0, variables_of_interest=np.array([1]))
    elif change == "source":
        req_net = _bw_network(_bw_subnet("fast"), _bw_subnet("slow", cadence=_BW_CADENCE, voi_order=("V", "W")))
    elif change == "cadence":
        req_net = _bw_network(_bw_subnet("fast"), _bw_subnet("slow", cadence=_BW_CADENCE + 1))
    elif change == "clock":
        req_net = _bw_network(_bw_subnet("fast", master_dt=5.0), _bw_subnet("slow", cadence=_BW_CADENCE, master_dt=5.0))
    elif change == "node-order":
        req_net = _bw_network(_bw_subnet("fast"), _bw_subnet("slow", cadence=_BW_CADENCE, node_indices=(2, 0, 1)))
    elif change == "missing-recorder":
        req_mons["slow"] = []
    elif change == "extra-recorder":
        req_mons["slow"].append(_bw_monitor(period=2 * 10.0))
    elif change == "corrupt-ckpt":
        raw = bytearray(cand_snap["ir_checkpoint"])
        raw[-1] ^= 0xFF
        cand_snap["ir_checkpoint"] = bytes(raw)
    elif change == "truncated-ckpt":
        cand_snap["ir_checkpoint"] = cand_snap["ir_checkpoint"][:-12]
    elif change == "missing-ckpt":
        del cand_snap["ir_checkpoint"]
    elif change == "step-mismatch":
        cand_snap["step"] = 6
    elif change == "bool-step":
        cand_snap["step"] = False

    with pytest.raises((ValueError, RuntimeError)):
        be.compile(req_net).resume(cand_snap, 4, subnet_monitors=req_mons)
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    assert runner.t_abs == 7


@pytest.mark.parametrize("width", [4, 16])
def test_local_bw_restore_rejects_late_lane_corruption_without_committing(cpp, width):
    be, bw = cpp.CppBackend(), _bw_monitor()
    sim = be.compile(_bw_network(), width=width)
    _, snap, _ = sim.run(7, subnet_monitors={"regions": [bw]}, initial_states=[_bw_initial()],
                         return_snapshot=True)
    corrupted = deepcopy(snap)
    # Corrupt only the final lane's checkpoint bytes.
    corrupted["ir_checkpoints"][-1] = corrupted["ir_checkpoints"][-1][:-8]
    with pytest.raises(ValueError, match="Corrupted snapshot ir_checkpoints"):
        be.compile(_bw_network(), width=width).resume(corrupted, 9, subnet_monitors={"regions": [bw]})


def test_local_bw_restore_commits_a_reordered_valid_set(cpp):
    be = cpp.CppBackend()
    sim = be.compile(_bw_clocks_network())
    mons, ics = _bw_atomic_monitors(), _bw_two_subnet_ics()
    _, snap, head = sim.run(11, subnet_monitors=mons, initial_states=ics, return_snapshot=True)
    # Exact matching monitor set restores and continues identically.
    _, tail = be.compile(_bw_clocks_network()).resume(snap, 13, subnet_monitors=mons)
    _, whole = be.compile(_bw_clocks_network()).run(24, subnet_monitors=mons, initial_states=ics)
    for name in ("fast", "slow"):
        for (ht, hx), (tt, tx), (wt, wx) in zip(head[name], tail[name], whole[name]):
            np.testing.assert_array_equal(np.concatenate((ht, tt)), wt)
            np.testing.assert_array_equal(np.concatenate((hx, tx)), wx)
    # Reordering the local monitors changes plan_hash and is rejected strictly.
    reordered = {"fast": list(reversed(mons["fast"])), "slow": list(mons["slow"])}
    with pytest.raises(ValueError, match="Incompatible snapshot configuration"):
        be.compile(_bw_clocks_network()).resume(snap, 13, subnet_monitors=reordered)


@pytest.mark.parametrize("period", [0.0, 15.0, np.inf, 10.0 * 2**31])
def test_local_bw_rejects_invalid_period(cpp, period):
    with pytest.raises(ValueError, match="period must be a positive multiple of 10 ms"):
        _bw_run_local(cpp.CppBackend(), _bw_network(), 4, _bw_monitor(period=period))


@pytest.mark.parametrize("dt", [3.0, 0.1000001, float(np.float32(10.0 / 2**25))])
def test_local_bw_rejects_nondivisor_or_ambiguous_source_clock(cpp, dt):
    with pytest.raises(ValueError, match="source dt must divide 10 ms"):
        _bw_run_local(cpp.CppBackend(), _bw_network(_bw_subnet(master_dt=dt)), 4, _bw_monitor())


@pytest.mark.parametrize("voi", [None, [], [0, 1], [[0]], [-1], [2], [2**32]])
def test_local_bw_rejects_missing_or_invalid_observed_voi(cpp, voi):
    bw = _bw_monitor() if voi is not None else monitors.BalloonWindkessel(
        period=_BW_PERIOD, drive_baseline=_BW_BASELINE, drive_scale=_BW_SCALE,
    )
    if voi is not None:
        bw.variables_of_interest = np.array(voi, dtype=np.int64)
    with pytest.raises(ValueError, match="exactly one valid observed VOI index"):
        _bw_run_local(cpp.CppBackend(), _bw_network(), 4, bw)


@pytest.mark.parametrize("calibration", [{}, {"drive_baseline": _BW_BASELINE},
                                         {"drive_baseline": np.inf, "drive_scale": _BW_SCALE},
                                         {"drive_baseline": _BW_BASELINE, "drive_scale": -np.inf}])
def test_local_bw_rejects_missing_or_nonfinite_calibration(cpp, calibration):
    bw = monitors.BalloonWindkessel(period=_BW_PERIOD, variables_of_interest=np.array([0]),
                                    **calibration)
    with pytest.raises(ValueError, match="explicit finite drive_baseline and drive_scale"):
        _bw_run_local(cpp.CppBackend(), _bw_network(), 4, bw)


def test_local_bw_rejects_multimode_source_at_the_spec_seam(cpp):
    """Public multimode subnetwork is rejected for local BalloonWindkessel Recorders."""
    be = cpp.CppBackend()
    net = _bw_network(_bw_subnet(model=models.ReducedSetFitzHughNagumo()))
    compiled = be.compile(net)
    assert compiled._n_modes_list[0] > 1
    with pytest.raises(NotImplementedError, match="one source mode"):
        compiled.run(1, subnet_monitors={"regions": [_bw_monitor()]})


def test_local_bw_native_geometry_rejects_multimode_subnet(cpp):
    """IR monitor planner rejects invalid BW VOI count and non-divisor clock."""
    ir = cpp._cpp.ir
    sn = ir.SubnetSpec(
        name="regions",
        model_name="Linear",
        n_nodes=3,
        n_modes=1,
        dt=_BW_DT,
        integrator=ir.IntegratorKind.Euler,
        params=np.zeros(1, dtype=np.float32),
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0), ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
    )
    cnet = ir.compile_network(ir.NetworkSpec(subnets=[sn]))
    bad_voi = ir.MonitorSpec(
        kind=ir.MonitorKind.BalloonWindkessel,
        scope=ir.MonitorScope.Local,
        subnet_idx=0,
        period=_BW_PERIOD,
        voi_indices=[0, 1],
        bw_drive_baseline=_BW_BASELINE,
        bw_drive_scale=_BW_SCALE,
    )
    with pytest.raises(ValueError, match="exactly 1 observed VOI"):
        ir.plan_monitors(cnet, [bad_voi])


def test_local_bw_rejects_disabled_native_collection(cpp):
    be = cpp.CppBackend()
    be.enable_kernel_monitors = False
    with pytest.raises(NotImplementedError, match="requires native monitor collection"):
        _bw_run_local(be, _bw_network(), 4, _bw_monitor())


def test_local_bw_rejects_invalid_configuration_before_native_stepping(cpp, monkeypatch):
    calls = _bw_trace_native_runs(cpp, monkeypatch)
    be = cpp.CppBackend()
    net = _bw_network(_bw_subnet(master_dt=3.0))
    with pytest.raises(ValueError, match="source dt must divide 10 ms"):
        _bw_run_local(be, net, 4, _bw_monitor())
    with pytest.raises(ValueError, match="period must be a positive multiple of 10 ms"):
        _bw_run_local(be, _bw_network(), 4, _bw_monitor(period=15.0))
    assert calls == []


def test_local_bw_rejects_non_cpp_simulator():
    net = _bw_network()
    net.subnets[0].monitors = [Recorder(monitor=_bw_monitor())]
    with pytest.raises(NotImplementedError, match="explicit C\\+\\+ backend"):
        Simulator(nets=net, backend="python", simulation_length=_BW_PERIOD)


def test_local_bw_recorder_construction_is_supported_but_classic_bw_is_not():
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    rec = Recorder(monitor=_bw_monitor())
    assert isinstance(rec.monitor, monitors.BalloonWindkessel)
    assert not isinstance(rec.monitor, monitors.Bold)
    with pytest.raises(NotImplementedError,
                       match="explicit C\\+\\+ backend \\(as a global monitor or local Recorder\\); classic Simulator execution is not supported"):
        rec.monitor.config_for_sim(ClassicSimulator())


def test_local_bw_keeps_global_sweep_and_topology_guards(cpp):
    be, bw = cpp.CppBackend(), _bw_monitor()
    two = _bw_network(_bw_subnet(node_indices=(0, 1, 2)),
                   _bw_subnet("other", node_indices=(2, 4, 5)))
    with pytest.raises(ValueError, match="disjoint"):
        be.run_network(two, 1, monitors=[bw])
    with pytest.raises(NotImplementedError, match="not supported in sweeps"):
        be.sweep(_bw_network(), params={}, monitor=bw)
    with pytest.raises(NotImplementedError, match="not supported in sweeps"):
        be.run_sweep(_bw_network(), [0.0], nstep=1, monitors=[bw])


def test_local_bw_facade_populates_recorder_in_one_native_pass(cpp, monkeypatch):
    calls = _bw_trace_native_runs(cpp, monkeypatch)
    net, bw = _bw_network(), _bw_monitor()
    net.subnets[0].monitors = [Recorder(monitor=bw)]
    sim = Simulator(nets=net, backend="cpp", simulation_length=13 * _BW_DT)
    assert sim.run(initial_conditions=[_bw_initial()]) == []
    assert calls == [13]
    times, samples = net.subnets[0].monitors[0].to_arrays()
    assert times.dtype == np.float32 and samples.dtype == np.float32
    expected = _bw_oracle(n_updates=13)
    np.testing.assert_array_equal(times, expected[0].astype(np.float32))
    assert samples.shape == (len(times), 1, 3, 1)
    np.testing.assert_allclose(samples[:, 0, :, 0], expected[2], rtol=1e-7, atol=1e-10)


def test_local_bw_coexists_with_local_and_global_siblings(cpp):
    be, net, bw = cpp.CppBackend(), _bw_network(_bw_subnet(node_indices=(2, 0, 1))), _bw_monitor()
    tavg = monitors.TemporalAverage(period=2 * _BW_DT)
    raw = monitors.Raw()
    global_tavg = monitors.TemporalAverage(period=4 * _BW_DT)
    hrf_bold = monitors.Bold(period=8 * _BW_DT)
    nstep = 33

    global_only = be.run_network(net, nstep, monitors=[global_tavg, hrf_bold],
                                 initial_states=[_bw_initial()])
    globals_mixed, mixed = be.run_network(
        net, nstep, initial_states=[_bw_initial()], monitors=[global_tavg, hrf_bold],
        subnet_monitors={"regions": [bw, tavg, raw]},
    )
    # Global outputs are list[monitor][subnet] of (times, data).
    assert len(globals_mixed) == len(global_only) == 2
    for mixed_per_monitor, expected_per_monitor in zip(globals_mixed, global_only):
        assert len(mixed_per_monitor) == len(expected_per_monitor) == 1
        mixed_t, mixed_x = mixed_per_monitor[0]
        expected_t, expected_x = expected_per_monitor[0]
        assert mixed_t.shape == expected_t.shape and mixed_x.shape == expected_x.shape
        np.testing.assert_array_equal(mixed_t, expected_t)
        np.testing.assert_array_equal(mixed_x, expected_x)

    assert isinstance(mixed["regions"], list) and len(mixed["regions"]) == 3
    standalone = [_bw_run_local(be, net, nstep, mon)[0] for mon in (bw, tavg, raw)]
    for (stream_t, stream_x), (expected_t, expected_x) in zip(mixed["regions"], standalone):
        assert stream_t.shape == expected_t.shape and stream_x.shape == expected_x.shape
        np.testing.assert_array_equal(stream_t, expected_t)
        np.testing.assert_array_equal(stream_x, expected_x)



# ===========================================================================
# Global gathered Balloon-Windkessel
# ===========================================================================


def _bw_global_sources(cadence=3):
    return _bw_network(_bw_subnet("fast", regions=(2, 0), node_indices=(2, 0)),
                    _bw_subnet("slow", cadence=cadence, regions=(1,), node_indices=(1,)))


def _bw_global_initials():
    return [_bw_initial((2, 0)), _bw_initial((1,))]


def _bw_global_reference(ticks, cadence, *, pre_update=False, always_update=False):
    t = np.arange(1, ticks + 1) - int(pre_update)
    slow = t if always_update else (t // cadence) * cadence
    updates = np.stack((t, slow, t), axis=1)
    rows = _BW_INITIAL[1, :, 0] + _BW_DT * updates * _BW_SLOPE[1, :, 0]
    return solve_averaged_drive(rows, neural_dt_ms=_BW_DT, hemo_dt_ms=5.0,
                                baseline=_BW_BASELINE, gain_per_s2_per_observation=_BW_SCALE).windowed_bold(20.0)


@pytest.mark.parametrize("cadence", [1, 3])
def test_global_gather_master_clock_reference_and_continuation(cpp, cadence):
    compiled = cpp.CppBackend().compile(_bw_global_sources(cadence))
    assert compiled._analysis.dt == _BW_DT
    assert [s.k for s in compiled._analysis.subnets] == [1, cadence]
    assert [s.dt for s in compiled._analysis.subnets] == [_BW_DT, cadence * _BW_DT]
    ticks = 203  # 507.5 ms, including a 7.5 ms incomplete output tail
    whole = compiled.run(ticks, chunk_size=3, monitors=[_bw_monitor()], initial_states=_bw_global_initials())
    t, x = whole[0][0]
    ref_t, _, ref_x = _bw_global_reference(ticks, cadence)
    np.testing.assert_array_equal(t, ref_t)
    assert x.shape == (25, 1, 3, 1) and x.dtype == np.float32 and t.dtype == np.float64
    np.testing.assert_allclose(x[:, 0, :, 0], ref_x, rtol=1e-7, atol=1e-10)
    controls = [np.zeros_like(ref_x), _bw_global_reference(ticks, cadence, pre_update=True)[2]]
    if cadence == 3:
        controls.append(_bw_global_reference(ticks, cadence, always_update=True)[2])
    for wrong in controls:
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(wrong, ref_x, rtol=1e-7, atol=1e-10)
    first, snap = compiled.run(7, monitors=[_bw_monitor()], initial_states=_bw_global_initials(), return_snapshot=True)
    assert snap["step"] == 7
    assert isinstance(snap["ir_checkpoint"], bytes) and len(snap["ir_checkpoint"]) > 0
    assert snap["monitor_sig"]["has_strict_global_bw"] is True
    rest = cpp.CppBackend().compile(_bw_global_sources(cadence)).resume(snap, ticks - 7, monitors=[_bw_monitor()])
    np.testing.assert_array_equal(np.concatenate((first[0][0][0], rest[0][0][0])), t)
    np.testing.assert_array_equal(np.concatenate((first[0][0][1], rest[0][0][1])), x)
    fresh = compiled.run(ticks, monitors=[_bw_monitor()], initial_states=_bw_global_initials())
    np.testing.assert_array_equal(fresh[0][0][1], x)


def test_global_gather_restore_rejects_changed_mapping(cpp):
    be = cpp.CppBackend()
    _, snap = be.compile(_bw_global_sources()).run(7, monitors=[_bw_monitor()], initial_states=_bw_global_initials(), return_snapshot=True)
    changed = _bw_network(_bw_subnet("fast", regions=(2, 0), node_indices=(0, 2)),
                       _bw_subnet("slow", cadence=3, regions=(1,), node_indices=(1,)))
    with pytest.raises((ValueError, RuntimeError), match="compatible|mismatch"):
        be.compile(changed).resume(deepcopy(snap), 1, monitors=[_bw_monitor()])


def test_global_gather_rejects_overlapping_mapping(cpp):
    net = _bw_network(_bw_subnet("fast", regions=(2, 0), node_indices=(2, 0)),
                   _bw_subnet("slow", cadence=3, regions=(1,), node_indices=(0,)))
    with pytest.raises((ValueError, RuntimeError), match="disjoint|indices|gather"):
        cpp.CppBackend().compile(net).run(1, monitors=[_bw_monitor()], initial_states=_bw_global_initials())


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_native_global_bw_independent_lanes_and_restore(cpp, width):
    be = cpp.CppBackend()
    net = _bw_network(_bw_subnet("regions", regions=(0, 1, 2), node_indices=(2, 0, 1)))
    lane_offsets = np.arange(1, width + 1, dtype=np.float32) / 32.0
    ic_wide = np.ascontiguousarray(
        _BW_INITIAL.astype(np.float32)[..., None] + lane_offsets[None, None, None, :],
        dtype=np.float32,
    )
    assert ic_wide.shape == (2, 3, 1, width)

    compiled = be.compile(net, width=width)
    head, snap = compiled.run(
        7, monitors=[_bw_monitor()], initial_states=[ic_wide], return_snapshot=True,
    )
    assert snap["step"] == 7 and snap["width"] == width

    # Corrupted checkpoint on last lane must be rejected atomically without stepping.
    bad_snap = deepcopy(snap)
    if width > 1:
        bad_snap["ir_checkpoints"][-1] = bad_snap["ir_checkpoints"][-1][:-8]
    else:
        bad_snap["ir_checkpoint"] = bad_snap["ir_checkpoint"][:-8]
    with pytest.raises(ValueError, match="Corrupted snapshot"):
        be.compile(net, width=width).resume(bad_snap, 17, monitors=[_bw_monitor()])

    tail = be.compile(net, width=width).resume(deepcopy(snap), 17, monitors=[_bw_monitor()])
    result_t = np.concatenate((head[0][0][0], tail[0][0][0]))
    result_x = np.concatenate((head[0][0][1], tail[0][0][1]), axis=0)
    assert result_x.shape == (3, 1, 3, width)
    for lane in range(width):
        single = be.compile(net, width=1).run(
            24, monitors=[_bw_monitor()], initial_states=[ic_wide[..., lane:lane + 1]],
        )[0][0]
        np.testing.assert_array_equal(result_t, single[0])
        np.testing.assert_array_equal(result_x[..., lane], single[1][..., 0])
    if width > 1:
        assert len({result_x[:, 0, 0, lane].tobytes() for lane in range(width)}) == width


def test_global_source_permutation_and_local_matching_drives(cpp):
    be = cpp.CppBackend()
    net = _bw_global_sources(cadence=1)
    out, local = be.run_network(net, 24, monitors=[_bw_monitor()], initial_states=_bw_global_initials(),
                                subnet_monitors={"fast": [_bw_monitor()], "slow": [_bw_monitor()]})
    t, global_data = out[0][0]
    for name, indices in (("fast", (2, 0)), ("slow", (1,))):
        lt, ld = local[name][0]
        np.testing.assert_array_equal(t, lt)
        np.testing.assert_array_equal(global_data[:, :, indices, :], ld)
    reverse = _bw_network(_bw_subnet("slow", regions=(1,), node_indices=(1,)),
                       _bw_subnet("fast", regions=(2, 0), node_indices=(2, 0)))
    permuted = be.run_network(reverse, 24, monitors=[_bw_monitor()], initial_states=_bw_global_initials()[::-1])
    np.testing.assert_array_equal(permuted[0][0][0], t)
    np.testing.assert_array_equal(permuted[0][0][1], global_data)


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_global_public_broadcast_lanes(cpp, width):
    be = cpp.CppBackend()
    result = be.compile(_bw_global_sources(), width=width).run(16, monitors=[_bw_monitor()], initial_states=_bw_global_initials())
    baseline = be.compile(_bw_global_sources()).run(16, monitors=[_bw_monitor()], initial_states=_bw_global_initials())
    for lane in range(width):
        np.testing.assert_array_equal(result[0][0][1][..., lane], baseline[0][0][1][..., 0])


def _bw_global_mixed_wide_ics(width):
    lane = np.arange(1, width + 1, dtype=np.float32)
    ic_fast = np.broadcast_to(_bw_initial((2, 0)).astype(np.float32)[..., None], (2, 2, 1, width)).copy()
    ic_slow = np.broadcast_to(_bw_initial((1,)).astype(np.float32)[..., None], (2, 1, 1, width)).copy()
    ic_fast[1, 0, 0, :] += lane / 16.0
    ic_fast[1, 1, 0, :] -= lane / 32.0
    ic_slow[1, 0, 0, :] += (lane + 1.0) / 24.0
    return [np.ascontiguousarray(ic_fast), np.ascontiguousarray(ic_slow)]


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_native_mixed_gather_distinct_source_region_lanes(cpp, width):
    be = cpp.CppBackend()
    ics = _bw_global_mixed_wide_ics(width)
    actual = be.compile(_bw_global_sources(cadence=3), width=width).run(
        24, monitors=[_bw_monitor()], initial_states=ics,
    )[0][0]
    assert actual[1].shape == (3, 1, 3, width)
    for lane in range(width):
        lane_ics = [np.ascontiguousarray(a[..., lane:lane + 1]) for a in ics]
        expected = be.compile(_bw_global_sources(cadence=3), width=1).run(
            24, monitors=[_bw_monitor()], initial_states=lane_ics,
        )[0][0]
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1][..., lane], expected[1][..., 0])
    reverse_net = _bw_network(
        _bw_subnet("slow", cadence=3, regions=(1,), node_indices=(1,)),
        _bw_subnet("fast", regions=(2, 0), node_indices=(2, 0)),
    )
    reverse_out = be.compile(reverse_net, width=width).run(
        24, monitors=[_bw_monitor()], initial_states=ics[::-1],
    )[0][0]
    np.testing.assert_array_equal(reverse_out[0], actual[0])
    np.testing.assert_array_equal(reverse_out[1], actual[1])
    perm = np.arange(width)[::-1]
    permuted_out = be.compile(_bw_global_sources(cadence=3), width=width).run(
        24, monitors=[_bw_monitor()], initial_states=[np.ascontiguousarray(a[..., perm]) for a in ics],
    )[0][0]
    np.testing.assert_array_equal(permuted_out[1], actual[1][..., perm])


def test_native_global_wide_last_lane_close_is_atomic(cpp):
    from tvb.simulator.backend.cpp import ir_adapters as _ir_adapters

    ir = cpp._cpp.ir
    ns_spec, mon_specs = _ir_adapters.lower_mosaic_network(
        _bw_global_sources(cadence=3),
        monitors=[_bw_monitor()],
        profile=ir.ScientificProfile.MosaicLegacy,
        nstep=12,
    )
    # Inject an overflowing pulse on fast local node 0 (canonical region 2) on tick 12
    # so ticks 1..8 emit 1 valid BOLD row, ticks 9..11 stay open, and tick 12 fails BW.
    pulse = np.zeros((1, 12), dtype=np.float32)
    pulse[0, 11] = 1e38
    stim = ir.StimSpec(
        target=ir.StimTarget.StateDerivative,
        target_indices=[0, 1],
        spatial_weights=np.array([1.0, 0.0], dtype=np.float32),
        discrete_temporal=pulse.ravel(),
        continuous_time=False,
        use_analytic_temporal=False,
    )
    sn_list = list(ns_spec.subnets)
    sn_list[0].stimuli = [stim]
    ns_spec.subnets = sn_list
    cnet = ir.compile_network(ns_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)

    runner = ir.IrRunner(cnet, mplan)
    prefix = ir.IrRunner(cnet, mplan)
    for r in (runner, prefix):
        for si, x0 in enumerate(_bw_global_initials()):
            r.set_initial_state(si, np.ascontiguousarray(x0, dtype=np.float32))

    prefix.advance(11)
    with pytest.raises(RuntimeError, match="invalid calibrated drive or RK4 domain failure"):
        runner.advance(12)
    assert runner.t_abs == prefix.t_abs == 11
    assert runner.has_terminal_error() is True
    actual, expected = runner.drain(), prefix.drain()
    assert len(actual[0][0]) == 1
    np.testing.assert_array_equal(actual[0][0], expected[0][0])
    np.testing.assert_array_equal(actual[0][1], expected[0][1])


def test_native_global_mixed_identity_and_all_set_rejection(cpp):
    from tvb.simulator.backend.cpp import ir_adapters as _ir_adapters

    ir = cpp._cpp.ir

    def _build_runner(net, mons):
        ns_spec, mon_specs = _ir_adapters.lower_mosaic_network(
            net, monitors=mons, profile=ir.ScientificProfile.MosaicLegacy,
        )
        cnet = ir.compile_network(ns_spec)
        mplan = ir.plan_monitors(cnet, mon_specs)
        r = ir.IrRunner(cnet, mplan)
        for si, x0 in enumerate(_bw_global_initials()):
            r.set_initial_state(si, np.ascontiguousarray(x0, dtype=np.float32))
        return r

    mons = [_bw_monitor(), _bw_monitor(period=30.0)]
    runner = _build_runner(_bw_global_sources(cadence=3), mons)
    runner.advance(7)
    before_bytes = bytes(runner.snapshot().to_bytes())

    alt_cases = [
        ("mapping", _bw_network(_bw_subnet("fast", regions=(2, 0), node_indices=(0, 2)),
                             _bw_subnet("slow", cadence=3, regions=(1,), node_indices=(1,))), mons),
        ("cadence", _bw_global_sources(cadence=2), mons),
        ("observations", _bw_network(_bw_subnet("fast", regions=(2, 0), node_indices=(2, 0), voi_order=("V", "W")),
                                  _bw_subnet("slow", cadence=3, regions=(1,), node_indices=(1,), voi_order=("V", "W"))), mons),
        ("sibling", _bw_global_sources(cadence=3), [_bw_monitor()]),
    ]
    for _label, alt_net, alt_mons in alt_cases:
        alt_r = _build_runner(alt_net, alt_mons)
        alt_r.advance(7)
        bad_ckpt = alt_r.snapshot()
        with pytest.raises((ValueError, RuntimeError)):
            runner.restore(bad_ckpt)
        assert bytes(runner.snapshot().to_bytes()) == before_bytes
        assert runner.t_abs == 7


def test_mixed_global_local_and_average_continue_together(cpp):
    from tvb.simulator import monitors

    be = cpp.CppBackend()
    global_monitors = [_bw_monitor(), monitors.TemporalAverage(period=20.0)]
    local = {"fast": [_bw_monitor()]}
    compiled = be.compile(_bw_global_sources())
    whole, local_whole = compiled.run(35, monitors=global_monitors,
                                      subnet_monitors=local, initial_states=_bw_global_initials())
    head, snapshot, local_head = compiled.run(7, monitors=global_monitors,
                                              subnet_monitors=local, initial_states=_bw_global_initials(),
                                              return_snapshot=True)
    tail, local_tail = be.compile(_bw_global_sources()).resume(snapshot, 28, monitors=global_monitors,
                                                     subnet_monitors=local)
    for i in range(2):
        for a, b, expected in zip(head[i][0], tail[i][0], whole[i][0]):
            np.testing.assert_array_equal(np.concatenate((a, b)), expected)
    for a, b, expected in zip(local_head["fast"][0], local_tail["fast"][0], local_whole["fast"][0]):
        np.testing.assert_array_equal(np.concatenate((a, b)), expected)


def test_rejected_global_restore_keeps_pending_outputs(cpp):
    from tvb.simulator.backend.cpp import ir_adapters as _ir_adapters

    ir = cpp._cpp.ir
    ns_spec, mon_specs = _ir_adapters.lower_mosaic_network(
        _bw_global_sources(cadence=3), monitors=[_bw_monitor()], profile=ir.ScientificProfile.MosaicLegacy,
    )
    cnet = ir.compile_network(ns_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)
    other_plan = ir.plan_monitors(cnet, [])

    runner = ir.IrRunner(cnet, mplan)
    control = ir.IrRunner(cnet, mplan)
    for r in (runner, control):
        for si, x0 in enumerate(_bw_global_initials()):
            r.set_initial_state(si, np.ascontiguousarray(x0, dtype=np.float32))
        r.advance(15)

    before_bytes = bytes(runner.snapshot().to_bytes())
    other = ir.IrRunner(cnet, other_plan)
    other.advance(15)
    with pytest.raises((ValueError, RuntimeError)):
        runner.restore(other.snapshot())
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    output, expected = runner.drain(), control.drain()
    assert len(output[0][0]) > 0
    np.testing.assert_array_equal(output[0][0], expected[0][0])
    np.testing.assert_array_equal(output[0][1], expected[0][1])


@pytest.mark.parametrize("dt,ticks,split", [
    (0.1, 450, 313),
    (float(np.float32(0.1)), 450, 313),
    (10.0 / 3.0, 17, 10),
], ids=["decimal-0.1", "binary32-0.1", "third-10"])
@pytest.mark.parametrize("cadence", [1, 3], ids=["co-clock", "mixed-rate"])
def test_global_gather_binary32_rounded_dt_snapshots_and_resume(cpp, dt, ticks, split, cadence):
    def make_net():
        return _bw_network(_bw_subnet("fast", master_dt=dt, regions=(2, 0), node_indices=(2, 0)),
                        _bw_subnet("slow", cadence=cadence, master_dt=dt, regions=(1,), node_indices=(1,)))

    be = cpp.CppBackend()
    compiled = be.compile(make_net())
    whole = compiled.run(ticks, chunk_size=3, monitors=[_bw_monitor()], initial_states=_bw_global_initials())
    t, x = whole[0][0]
    assert t.size == 2 and x.shape == (2, 1, 3, 1)

    head, snap = compiled.run(split, monitors=[_bw_monitor()], initial_states=_bw_global_initials(), return_snapshot=True)
    tail = be.compile(make_net()).resume(snap, ticks - split, monitors=[_bw_monitor()])
    np.testing.assert_array_equal(np.concatenate((head[0][0][0], tail[0][0][0])), t)
    np.testing.assert_array_equal(np.concatenate((head[0][0][1], tail[0][0][1])), x)

    # Verify against float64 hemodynamic oracle driven by the float32 neural trajectory.
    neural_dt = 10.0 / round(10.0 / dt)
    state = _BW_INITIAL[1, :, 0].astype(np.float32).copy()
    step_fast = np.float32(dt) * _BW_SLOPE[1, :, 0].astype(np.float32)
    step_slow = np.float32(cadence * dt) * _BW_SLOPE[1, :, 0].astype(np.float32)
    rows = np.empty((ticks, 3), dtype=np.float64)
    for k in range(ticks):
        state[[0, 2]] += step_fast[[0, 2]]
        if (k + 1) % cadence == 0:
            state[1] += step_slow[1]
        rows[k] = state
    ref_t, _, ref_x = solve_averaged_drive(
        rows, neural_dt_ms=neural_dt, hemo_dt_ms=5.0,
        baseline=_BW_BASELINE, gain_per_s2_per_observation=_BW_SCALE,
    ).windowed_bold(20.0)
    np.testing.assert_array_equal(t, ref_t)
    np.testing.assert_allclose(x[:, 0, :, 0], ref_x, rtol=1e-7, atol=1e-10)



# ===========================================================================
# Public opt-in Balloon-Windkessel lowering & guards
# ===========================================================================


_PUB_BW_DT = 2.5


_PUB_BW_INITIAL = np.array([[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]])[..., None]


_PUB_BW_SLOPE = np.array([[0.0, 1 / 256, -1 / 128], [1 / 128, -1 / 256, 1 / 64]])[..., None]


_PUB_BW_BASELINE = 1.25


_PUB_BW_SCALE = -0.25


def _pub_bw_network(dt=_PUB_BW_DT, *, stochastic=False, voi_order=("W", "V"), indices=(2, 0, 1)):
    params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
    params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=_PUB_BW_SLOPE[0, :, 0], a=_PUB_BW_SLOPE[1, :, 0])
    model = models.Generic2dOscillator(
        variables_of_interest=voi_order, **{k: np.array(v) for k, v in params.items()},
    )
    scheme = (
        integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.zeros(2), noise_seed=127))
        if stochastic else integrators.EulerDeterministic(dt=dt)
    )
    return NetworkSet(subnets=[Subnetwork(
        name="regions", model=model, scheme=scheme, nnodes=3,
        node_indices=None if indices is None else np.array(indices, dtype=np.int64),
    )]).configure()


def _pub_bw_monitor(period=20.0, **changes):
    return monitors.BalloonWindkessel(**dict(dict(
        period=period, variables_of_interest=np.array([0]),
        drive_baseline=_PUB_BW_BASELINE, drive_scale=_PUB_BW_SCALE,
    ), **changes))


def _pub_bw_oracle(nstep, period=20.0):
    # The observed ordering is W,V, not the raw order V,W. The observed W
    # evolves asymmetrically across regions and within each 10 ms window.
    post_step = _PUB_BW_INITIAL[1, :, 0] + _PUB_BW_DT * np.arange(1, nstep + 1)[:, None] * _PUB_BW_SLOPE[1, :, 0]
    return solve_averaged_drive(
        post_step, neural_dt_ms=_PUB_BW_DT, hemo_dt_ms=5, baseline=_PUB_BW_BASELINE,
        gain_per_s2_per_observation=_PUB_BW_SCALE,
    ).windowed_bold(period)


def test_mosaic_consumes_native_bw_stream_with_observed_order_and_timing(cpp, monkeypatch):
    ir = cpp._cpp.ir
    orig_plan = cpp.CompiledCppSim._plan_run
    orig_run = cpp.CompiledCppSim._run_ir_runner
    specs, drains = [], []

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        specs.extend(plan_info["ir_specs"])
        return plan_info

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        [(times, data)] = orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs)
        drains.append((np.asarray(times).copy(), np.asarray(data).copy()))
        # Demonstrate the public return consumes this binding's actual rows
        # rather than recomputing BOLD or regenerating times on the host.
        return [(np.asarray(times) + 0.25, np.asarray(data) + 4)]

    monkeypatch.setattr(cpp.CompiledCppSim, "_plan_run", spy_plan)
    monkeypatch.setattr(cpp.CompiledCppSim, "_run_ir_runner", spy_run)
    nstep = 243
    sim = Simulator(nets=_pub_bw_network(), backend="cpp", simulation_length=nstep * _PUB_BW_DT,
                    monitors=[_pub_bw_monitor()])
    sim.configure()
    [(times, data)] = sim.run(initial_conditions=[_PUB_BW_INITIAL])
    assert len(specs) == 1
    sp = specs[0]
    assert sp.kind == ir.MonitorKind.BalloonWindkessel
    assert sp.scope == ir.MonitorScope.Global
    assert sp.period == pytest.approx(20.0)
    assert list(sp.voi_indices) == [0]
    assert sp.bw_drive_baseline == pytest.approx(_PUB_BW_BASELINE)
    assert sp.bw_drive_scale == pytest.approx(_PUB_BW_SCALE)
    [(native_t, native_x)] = drains
    expected_t, releases, expected_x = _pub_bw_oracle(nstep)
    assert times.shape == native_t.shape == (30,)
    assert data.shape == native_x.shape == (30, 1, 3, 1)
    assert times.dtype == np.float64 and data.dtype == np.float32
    np.testing.assert_array_equal(expected_t, releases - 10.0)
    np.testing.assert_array_equal(native_t, expected_t)
    np.testing.assert_allclose(native_x[:, 0, :, 0], expected_x, atol=1e-10, rtol=1e-7)
    np.testing.assert_array_equal(times, native_t + 0.25)
    np.testing.assert_array_equal(data, native_x + 4)


def test_bw_causal_close_and_resume_with_both_open_windows(cpp):
    be = cpp.CppBackend()
    net, bw = _pub_bw_network(), _pub_bw_monitor()
    # Tick 7 has one completed drive bin, 3/4 of the next, and no BOLD output.
    [[(before_t, before_x)]], snapshot = be.compile(net).run(
        7, chunk_size=3, monitors=[bw], initial_states=[_PUB_BW_INITIAL], return_snapshot=True,
    )
    assert before_t.shape == (0,)
    assert before_x.shape == (0, 1, 3, 1)
    assert snapshot["step"] == 7
    assert isinstance(snapshot["ir_checkpoint"], bytes) and len(snapshot["ir_checkpoint"]) > 0
    assert snapshot["monitor_sig"]["has_strict_global_bw"] is True
    [[(closed_t, closed_x)]], snapshot = be.compile(net).resume(
        snapshot, 1, monitors=[bw], return_snapshot=True,
    )
    np.testing.assert_array_equal(closed_t, [10.0])
    assert closed_x.shape == (1, 1, 3, 1)
    [[(tail_t, tail_x)]] = be.compile(net).resume(snapshot, 235, chunk_size=5, monitors=[bw])
    [[(whole_t, whole_x)]] = be.compile(net).run(243, monitors=[bw], initial_states=[_PUB_BW_INITIAL])
    np.testing.assert_array_equal(np.concatenate((closed_t, tail_t)), whole_t)
    np.testing.assert_array_equal(np.concatenate((closed_x, tail_x)), whole_x)


def _pub_bw_projection(modality=monitors.EEG):
    projection = modality(period=20.0, variables_of_interest=np.array([0]), obsnoise=None)
    projection.gain = np.array([[1., 2., 0.], [0., 1., -1.]])
    if modality is monitors.EEG:
        projection.sensors = SensorsEEG(labels=np.array(["a", "b"]))
    return projection


def test_bw_projection_resume_rearms_effective_gain_and_keeps_open_windows(cpp):
    be, net = cpp.CppBackend(), _pub_bw_network(indices=(0, 1, 2))
    compiled, bw, projection = be.compile(net), _pub_bw_monitor(), _pub_bw_projection()
    before, snapshot = compiled.run(7, chunk_size=3, monitors=[bw, projection],
                                    initial_states=[_PUB_BW_INITIAL], return_snapshot=True)
    assert snapshot["step"] == 7
    assert compiled._last_runner.export_monitor_projection_state(1).accum_count == 7
    assert snapshot["monitor_sig"]["has_strict_global_bw"] is True
    assert "bw_projection_identities" not in snapshot
    whole = be.compile(net).run(16, monitors=[bw, _pub_bw_projection()], initial_states=[_PUB_BW_INITIAL])
    means = _PUB_BW_INITIAL[1, :, 0] + np.array([4.5, 12.5])[:, None] * _PUB_BW_DT * _PUB_BW_SLOPE[1, :, 0]
    [(proj_t, proj_x)] = whole[1]
    np.testing.assert_array_equal(proj_t, [10.0, 30.0])
    np.testing.assert_allclose(proj_x[:, 0, :, 0], means @ projection.gain.T, atol=1e-7, rtol=0)

    # A separate fresh trajectory on the same compiled object must not retain
    # the old slot's projection; a subsequent restore must reattach the old one.
    projection.gain *= 2
    _, [(changed_t, changed_x)] = compiled.run(16, monitors=[bw, projection],
                                               initial_states=[_PUB_BW_INITIAL])
    np.testing.assert_array_equal(changed_t, whole[1][0][0])
    np.testing.assert_array_equal(changed_x, 2 * whole[1][0][1])
    after = compiled.resume(snapshot, 9, chunk_size=5, monitors=[bw, _pub_bw_projection()])
    for [(part_t, part_x)], [(tail_t, tail_x)], [(full_t, full_x)] in zip(before, after, whole):
        assert len(full_t) == 2
        np.testing.assert_array_equal(np.concatenate((part_t, tail_t)), full_t)
        np.testing.assert_array_equal(np.concatenate((part_x, tail_x)), full_x)


@pytest.mark.parametrize("change", ["gain", "period", "voi", "reference", "wrong_plan"])
def test_bw_projection_resume_rejects_incompatible_attachment(cpp, change):
    be, net = cpp.CppBackend(), _pub_bw_network(indices=None)
    bw, projection = _pub_bw_monitor(), _pub_bw_projection()
    _, snapshot = be.compile(net).run(7, monitors=[bw, projection],
                                      initial_states=[_PUB_BW_INITIAL], return_snapshot=True)
    if change == "gain":
        projection.gain[0, 0] += 1
    elif change == "period":
        projection.period += _PUB_BW_DT
    elif change == "voi":
        projection.variables_of_interest = np.array([1])
    elif change == "reference":
        projection.reference = "average"
    else:
        _, other = be.compile(net).run(7, monitors=[bw], initial_states=[_PUB_BW_INITIAL], return_snapshot=True)
        snapshot["ir_checkpoint"] = other["ir_checkpoint"]
    with pytest.raises(ValueError, match="Incompatible snapshot"):
        be.compile(net).resume(snapshot, 9, monitors=[bw, projection])


def test_bw_projection_sidecar_only_fingerprints_unstaged_companion(cpp):
    be, net = cpp.CppBackend(), _pub_bw_network(indices=None)
    legacy = _pub_bw_projection(monitors.Projection)
    mons = [_pub_bw_monitor(), _pub_bw_projection(), legacy]
    compiled = be.compile(net)
    _, snapshot = compiled.run(7, monitors=mons, initial_states=[_PUB_BW_INITIAL], return_snapshot=True)
    gain = np.array([[1., 2., 0.], [0., 1., -1.]], dtype="<f4")
    assert snapshot["bw_projection_identities"] == {
        2: (8, 1, _PUB_BW_DT, (0,), ((2, 3), sha256(gain).hexdigest()), None),
    }
    assert "coclock_projection_identities" not in snapshot
    assert snapshot["monitor_sig"]["checked_proj_key"] == "bw_projection_identities"
    assert compiled._last_runner.export_monitor_projection_state(2).accum_count == 7

    [(bw_t, bw_x)], _, [(proj_t, proj_x)] = be.compile(net).resume(snapshot, 9, monitors=mons)
    expected_t, _, expected_bw = _pub_bw_oracle(16)
    np.testing.assert_array_equal(bw_t, expected_t)
    np.testing.assert_allclose(bw_x[:, 0, :, 0], expected_bw, atol=1e-10, rtol=1e-7)
    means = _PUB_BW_INITIAL[1, :, 0] + np.array([4.5, 12.5])[:, None] * _PUB_BW_DT * _PUB_BW_SLOPE[1, :, 0]
    np.testing.assert_array_equal(proj_t, [11.25, 31.25])
    np.testing.assert_allclose(proj_x[:, 0, :, 0], means @ gain.T, atol=1e-7, rtol=0)
    legacy.gain[0, 0] += 1
    with pytest.raises(ValueError, match="matching Projection snapshot identities"):
        be.compile(net).resume(snapshot, 9, monitors=mons)


@pytest.mark.parametrize("resuming", [False, True], ids=["fresh", "resume"])
def test_bw_global_projection_companion_rejects_observation_noise(cpp, resuming):
    be, net = cpp.CppBackend(), _pub_bw_network(indices=None)
    projection = _pub_bw_projection(monitors.Projection)
    requested = [_pub_bw_monitor(), projection]
    if resuming:
        _, snapshot = be.compile(net).run(7, monitors=requested, initial_states=[_PUB_BW_INITIAL],
                                          return_snapshot=True)
    projection.obsnoise = noise.Additive(nsig=np.array([0.25]))
    target = be.compile(net)
    with pytest.raises(NotImplementedError, match="Projection companions require obsnoise=None"):
        if resuming:
            target.resume(snapshot, 9, monitors=requested)
        else:
            target.run(16, monitors=requested, initial_states=[_PUB_BW_INITIAL])
    assert target._last_runner is None


@pytest.mark.parametrize("noisy", [False, True], ids=["noise-none", "noise-nonzero"])
def test_legacy_projection_resume_still_accepts_snapshot_without_bw_identity(cpp, noisy):
    # Bare Projection still uses the legacy route; EEG/MEG/iEEG do not.
    be, net, projection = cpp.CppBackend(), _pub_bw_network(), _pub_bw_projection(monitors.Projection)
    if noisy:
        projection.obsnoise = noise.Additive(nsig=np.array([0.25]))
    _, snapshot = be.compile(net).run(7, monitors=[projection],
                                      initial_states=[_PUB_BW_INITIAL], return_snapshot=True)
    assert "bw_projection_identities" not in snapshot
    projection.gain[0, 0] += 1
    [[(times, _)]] = be.compile(net).resume(snapshot, 9, monitors=[projection])
    # Native ProjectionMon emits complete 8-step windows (9 // 8 == 1 on neural-only gain change)
    assert len(times) == 1


def test_bw_drains_each_native_call_and_keeps_existing_point_window_and_hrf(cpp, monkeypatch):
    orig_run = cpp.CompiledCppSim._run_ir_runner
    calls = []

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        calls.append(int(nstep))
        return orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs)

    monkeypatch.setattr(cpp.CompiledCppSim, "_run_ir_runner", spy_run)
    be = cpp.CppBackend()
    companions = [monitors.RawVoi(variables_of_interest=np.array([1])),
                  monitors.SubSample(period=3 * _PUB_BW_DT), monitors.TemporalAverage(period=4 * _PUB_BW_DT),
                  monitors.Bold(period=40.0)]
    steps = 41
    [[(times, data)], *others] = be.run_network(
        _pub_bw_network(stochastic=True), steps, monitors=[_pub_bw_monitor(), *companions],
        initial_states=[_PUB_BW_INITIAL],
    )
    assert calls == [steps]
    expected_t, _, expected_x = _pub_bw_oracle(steps)
    np.testing.assert_array_equal(times, expected_t)
    np.testing.assert_allclose(data[:, 0, :, 0], expected_x, atol=1e-10, rtol=1e-7)
    standalone = be.run_network(_pub_bw_network(stochastic=True), steps, monitors=companions,
                                initial_states=[_PUB_BW_INITIAL])
    np.testing.assert_array_equal(others[0][0][0], _PUB_BW_DT * np.arange(1, steps + 1))
    np.testing.assert_array_equal(others[1][0][0], _PUB_BW_DT * np.arange(3, steps + 1, 3))
    assert others[-1][0][0].size == 2  # two actual HRF rows, not just equal empty outputs
    for [(t, x)], [(ref_t, ref_x)] in zip(others, standalone):
        np.testing.assert_array_equal(t, ref_t)
        np.testing.assert_array_equal(x, ref_x)


def test_bw_fresh_run_does_not_inherit_partial_windows_or_hemodynamics(cpp):
    compiled = cpp.CppBackend().compile(_pub_bw_network())
    bw = _pub_bw_monitor()
    compiled.run(13, monitors=[bw], initial_states=[2 * _PUB_BW_INITIAL])
    [[(t, x)]] = compiled.run(9, monitors=[bw], initial_states=[_PUB_BW_INITIAL])
    expected_t, _, expected_x = _pub_bw_oracle(9)
    np.testing.assert_array_equal(t, expected_t)
    np.testing.assert_allclose(x[:, 0, :, 0], expected_x, atol=1e-10, rtol=1e-7)


@pytest.mark.parametrize("change", ["missing", "omit_monitor", "period", "voi", "source", "calibration", "sibling"])
def test_bw_resume_rejects_incompatible_full_snapshot(cpp, change):
    be = cpp.CppBackend()
    mons = [_pub_bw_monitor(), monitors.TemporalAverage(period=4 * _PUB_BW_DT)]
    net = _pub_bw_network()
    _, snapshot = be.compile(net).run(7, monitors=mons, return_snapshot=True,
                                      initial_states=[_PUB_BW_INITIAL])
    match = "Incompatible snapshot"
    if change == "missing":
        del snapshot["ir_checkpoint"]
        match = "missing 'ir_checkpoint'"
    elif change == "omit_monitor":
        mons = None
        match = "requires the compatible global monitors"
    elif change == "period":
        mons[0] = _pub_bw_monitor(period=30.0)
    elif change == "voi":
        mons[0] = _pub_bw_monitor(variables_of_interest=np.array([1]))
    elif change == "source":
        net = _pub_bw_network(voi_order=("V", "W"))
    elif change == "calibration":
        mons[0] = _pub_bw_monitor(drive_scale=0.0)
    else:
        _, other = be.compile(net).run(7, monitors=[mons[0]], return_snapshot=True, initial_states=[_PUB_BW_INITIAL])
        snapshot["ir_checkpoint"] = other["ir_checkpoint"]
    with pytest.raises(ValueError, match=match):
        be.compile(net).resume(snapshot, 1, monitors=mons)


@pytest.mark.parametrize("period", [0.0, 15.0, 20.0 + 1e-10, np.inf, 10.0 * 2**31])
def test_bw_rejects_invalid_period(cpp, period):
    with pytest.raises(ValueError, match="period must be a positive multiple of 10 ms"):
        cpp.CppBackend().run_network(_pub_bw_network(), 1, monitors=[_pub_bw_monitor(period=period)])


@pytest.mark.parametrize("dt", [3.0, 0.1000001, float(np.float32(10.0 / 2**25))])
def test_bw_rejects_nondivisor_or_ambiguous_clock(cpp, dt):
    with pytest.raises(ValueError, match="source dt must divide 10 ms"):
        cpp.CppBackend().run_network(_pub_bw_network(dt), 1, monitors=[_pub_bw_monitor()])


@pytest.mark.parametrize("dt", [0.1, float(np.float32(0.1)), 10 / 3])
def test_bw_accepts_rounded_clock_and_zero_scale(cpp, dt):
    steps = round(10 / dt)
    [[(t, x)]] = cpp.CppBackend().run_network(
        _pub_bw_network(dt), steps, monitors=[_pub_bw_monitor(period=10.0, drive_scale=0.0)],
        initial_states=[_PUB_BW_INITIAL],
    )
    np.testing.assert_array_equal(t, [5.0])
    np.testing.assert_array_equal(x, np.zeros((1, 1, 3, 1)))


@pytest.mark.parametrize("voi", [None, [], [0, 1], [[0]], [-1], [2], [2**32]])
def test_bw_rejects_missing_or_invalid_observed_voi(cpp, voi):
    bw = _pub_bw_monitor() if voi is not None else monitors.BalloonWindkessel(
        period=20.0, drive_baseline=_PUB_BW_BASELINE, drive_scale=_PUB_BW_SCALE,
    )
    if voi is not None:
        bw.variables_of_interest = np.array(voi, dtype=np.int64)
    with pytest.raises(ValueError, match="exactly one valid observed VOI index"):
        cpp.CppBackend().run_network(_pub_bw_network(), 1, monitors=[bw])


@pytest.mark.parametrize("calibration", [{}, {"drive_baseline": _PUB_BW_BASELINE},
                                         {"drive_baseline": np.inf, "drive_scale": _PUB_BW_SCALE},
                                         {"drive_baseline": _PUB_BW_BASELINE, "drive_scale": -np.inf}])
def test_bw_rejects_missing_or_nonfinite_calibration(cpp, calibration):
    bw = monitors.BalloonWindkessel(period=20.0, variables_of_interest=np.array([0]), **calibration)
    with pytest.raises(ValueError, match="explicit finite drive_baseline and drive_scale"):
        cpp.CppBackend().run_network(_pub_bw_network(), 1, monitors=[bw])


@pytest.mark.parametrize("indices", [(1, 1, 0), (0, 1, 3), (0, 1, 2**32 + 2)])
def test_bw_rejects_invalid_regional_node_indices(cpp, indices):
    with pytest.raises(ValueError, match="full regional node permutation"):
        cpp.CppBackend().run_network(_pub_bw_network(indices=indices), 1, monitors=[_pub_bw_monitor()])


@pytest.mark.parametrize("bad_dtype", [bool, float])
def test_bw_rejects_non_integer_node_indices_and_voi_dtypes(cpp, monkeypatch, bad_dtype):
    params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
    params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=[0.0, 0.0], a=[0.0, 0.0])
    model = models.Generic2dOscillator(
        variables_of_interest=("W", "V"), **{k: np.array(v) for k, v in params.items()},
    )
    net = NetworkSet(subnets=[Subnetwork(
        name="regions", model=model, scheme=integrators.EulerDeterministic(dt=_PUB_BW_DT),
        nnodes=2, node_indices=np.array([0, 1], dtype=np.int64),
    )]).configure()
    monkeypatch.setitem(
        net.subnets[0].__dict__, "node_indices", np.array([0, 1], dtype=bad_dtype),
    )
    with pytest.raises(ValueError, match="full regional node permutation"):
        cpp.CppBackend().run_network(net, 1, monitors=[_pub_bw_monitor()])

    bw = _pub_bw_monitor()
    monkeypatch.setitem(
        bw.__dict__, "variables_of_interest", np.array([0], dtype=bad_dtype),
    )
    with pytest.raises(ValueError, match="exactly one valid observed VOI index"):
        cpp.CppBackend().run_network(_pub_bw_network(), 1, monitors=[bw])


@pytest.mark.parametrize("indices,error", [
    (None, "compatible regional sources"),
    ((2, 0, 1), "complete, disjoint node_indices"),
], ids=["unmapped", "overlapping"])
def test_bw_rejects_invalid_multi_source_mappings(cpp, indices, error):
    net = _pub_bw_network(indices=indices)
    other = _pub_bw_network(indices=indices).subnets[0]
    other.name = "other_regions"
    two = NetworkSet(subnets=[net.subnets[0], other]).configure()
    with pytest.raises(ValueError, match=error):
        cpp.CppBackend().run_network(two, 1, monitors=[_pub_bw_monitor()])


def test_bw_rejects_multimode(cpp):
    net = _pub_bw_network()
    net.subnets[0].model = models.ReducedSetFitzHughNagumo()
    net.configure()
    with pytest.raises(NotImplementedError, match="one source mode"):
        cpp.CppBackend().run_network(net, 1, monitors=[_pub_bw_monitor()])


def test_bw_rejects_native_monitor_disable_for_global_and_local_routes(cpp):
    be, net, bw = cpp.CppBackend(), _pub_bw_network(), _pub_bw_monitor()
    be.enable_kernel_monitors = False
    with pytest.raises(NotImplementedError, match="requires native monitor collection"):
        be.run_network(net, 1, monitors=[bw])
    with pytest.raises(NotImplementedError, match="requires native monitor collection"):
        be.run_network(net, 1, subnet_monitors={"regions": [bw]})


def test_bw_rejects_non_cpp_simulator():
    with pytest.raises(NotImplementedError, match="explicit C\\+\\+ backend"):
        Simulator(nets=_pub_bw_network(), backend="python", simulation_length=20, monitors=[_pub_bw_monitor()])


def test_bw_rejects_classic_attach():
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    bw = _pub_bw_monitor()
    assert not isinstance(bw, monitors.Bold)
    with pytest.raises(NotImplementedError, match="explicit C\\+\\+ backend \\(as a global monitor or local Recorder\\); classic Simulator execution is not supported"):
        bw.config_for_sim(ClassicSimulator())
    # Local attachment is supported on the C++ backend only; the
    # Recorder route and its non-C++ rejection are covered by
    # test_cpp_local_balloon_windkessel.py.
    _pub_bw_network().subnets[0].add_monitor(bw)
    assert isinstance(Recorder(monitor=bw), Recorder)


def test_classic_bw_preflights_before_configuring_ordered_companion(monkeypatch):
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    companion = monitors.TemporalAverage(period=4 * _PUB_BW_DT)
    sim = ClassicSimulator(monitors=[companion, _pub_bw_monitor()])
    expected = "explicit C\\+\\+ backend \\(as a global monitor or local Recorder\\); classic Simulator execution is not supported"
    monkeypatch.setattr(companion, "configure", lambda: pytest.fail("companion configured"))
    with pytest.raises(NotImplementedError, match=expected):
        sim.preconfigure()
    monkeypatch.setattr(companion, "config_for_sim", lambda _: pytest.fail("companion configured for sim"))
    with pytest.raises(NotImplementedError, match=expected):
        sim._configure_monitors()


@pytest.mark.parametrize("monitor_list", [list, UserList])
def test_classic_bw_preflights_before_recording_ordered_companion(monitor_list):
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    conn = Connectivity(weights=np.zeros((2, 2)), tract_lengths=np.zeros((2, 2)),
                        centres=np.zeros((2, 3)), region_labels=np.array(["r0", "r1"]))
    companion = monitors.TemporalAverage(period=4 * _PUB_BW_DT)
    sim = ClassicSimulator(connectivity=conn, integrator=integrators.EulerDeterministic(dt=_PUB_BW_DT),
                           monitors=[companion]).configure()
    stock, calls = companion._stock.copy(), sim.calls
    sim.monitors = monitor_list([companion, _pub_bw_monitor()])
    with pytest.raises(NotImplementedError, match="explicit C\\+\\+ backend \\(as a global monitor or local Recorder\\); classic Simulator execution is not supported"):
        next(sim(n_steps=1))
    assert sim.calls == calls
    np.testing.assert_array_equal(companion._stock, stock)


def test_bw_rejects_cpp_sweeps(cpp):
    be, bw = cpp.CppBackend(), _pub_bw_monitor()
    with pytest.raises(NotImplementedError, match="not supported in sweeps"):
        be.sweep(_pub_bw_network(), params={}, monitor=bw)
    with pytest.raises(NotImplementedError, match="not supported in sweeps"):
        be.run_sweep(_pub_bw_network(), [0.0], nstep=1, monitors=[bw])



# ===========================================================================
# Balloon-Windkessel parameter sweeps
# ===========================================================================


def _bw_sweep_network_with_slope(slope):
    subnet = _bw_subnet()
    subnet.model.a = np.full(3, slope)
    return _bw_network(subnet)


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_global_sweep_matches_independent_public_runs(width):
    slopes = np.array([0.001, 0.003, 0.005, 0.007, 0.009], dtype=np.float32)
    backend = CppBackend()
    result = backend.sweep(
        _bw_sweep_network_with_slope(float(slopes[0])), {"regions.a": slopes}, nstep=80,
        width=width, n_workers=2, monitor="none", initial_states=[_bw_initial()],
        bw={"global": _bw_monitor()},
    )
    times, data = result.bw_global
    assert times.dtype == np.float64
    assert data.dtype == np.float32
    assert data.shape == (len(slopes), len(times), 1, 3, 1)
    np.testing.assert_array_equal(result.sweep_values[:, 0], slopes)
    for row, slope in enumerate(slopes):
        outputs = backend.run_network(
            _bw_sweep_network_with_slope(float(slope)), 80,
            initial_states=[_bw_initial()], monitors=[_bw_monitor()],
        )
        expected_times, expected_data = outputs[0][0]
        np.testing.assert_array_equal(times, expected_times)
        np.testing.assert_allclose(data[row], expected_data, rtol=1e-6, atol=1e-10)
    assert np.max(np.abs(data)) > 0
    assert not np.array_equal(data[0], data[-1])


def _bw_sweep_mixed_network(slope):
    fast = _bw_subnet("fast", node_indices=[2, 0, 1])
    slow = _bw_subnet("slow", cadence=2, node_indices=[5, 3, 4])
    fast.model.a = np.full(3, slope)
    return _bw_network(fast, slow)


def test_mixed_clocks_global_local_and_empty_windows():
    slopes = np.array([0.002, 0.004, 0.006], dtype=np.float32)
    backend = CppBackend()
    bw = {"global": _bw_monitor(period=20),
          "local": {"slow": _bw_monitor(period=40)}}
    result = backend.sweep(_bw_sweep_mixed_network(slopes[0]), {"fast.a": slopes},
                           nstep=80, width=4, bw=bw,
                           initial_states=[_bw_initial(), _bw_initial()])
    assert set(result.bw_local) == {"slow"}
    for i, value in enumerate(slopes):
        output, local = backend.run_network(
            _bw_sweep_mixed_network(value), 80, monitors=[_bw_monitor(period=20)],
            subnet_monitors={"slow": [_bw_monitor(period=40)]},
            initial_states=[_bw_initial(), _bw_initial()],
        )
        for actual, expected in ((result.bw_global, output[0][0]),
                                 (result.bw_local["slow"], local["slow"][0])):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_allclose(actual[1][i], expected[1], rtol=1e-6, atol=1e-10)
    empty = backend.sweep(_bw_sweep_mixed_network(slopes[0]), {"fast.a": slopes},
                          nstep=3, width=4, monitor="none", bw=bw,
                          initial_states=[_bw_initial(), _bw_initial()])
    assert empty.bw_global[1].shape == (3, 0, 1, 6, 1)
    assert empty.bw_local["slow"][1].shape == (3, 0, 1, 3, 1)


def test_sweep_permutation_workers_and_positive_padding():
    values = np.linspace(0.8, 1.6, 17, dtype=np.float32)
    backend = CppBackend()
    options = dict(nstep=80, width=16, monitor="none", bw={"global": _bw_monitor()},
                   initial_states=[_bw_initial()])
    first = backend.sweep(_bw_network(), {"regions.tau": values}, n_workers=1, **options)
    reversed_result = backend.sweep(_bw_network(), {"regions.tau": values[::-1].copy()},
                                    n_workers=2, **options)
    repeated = backend.sweep(_bw_network(), {"regions.tau": values}, n_workers=2, **options)
    np.testing.assert_array_equal(first.bw_global[1], reversed_result.bw_global[1][::-1])
    np.testing.assert_array_equal(first.bw_global[1], repeated.bw_global[1])


@pytest.mark.parametrize("bw", [{}, {"other": 1}, {"local": {}},
                                  {"local": {"missing": _bw_monitor()}},
                                  {"global": "bold"}, {"local": []}])
def test_invalid_bw_configuration(bw):
    with pytest.raises((TypeError, ValueError)):
        CppBackend().sweep(_bw_network(), {"regions.tau": [1.0]}, nstep=8, bw=bw)


@pytest.mark.parametrize("monitor", ["raw", "subsample", "bold", "features"])
def test_unsupported_legacy_combinations_are_not_silent(monitor):
    with pytest.raises(ValueError, match="bw supports"):
        CppBackend().sweep(_bw_network(), {"regions.tau": [1.0]}, nstep=8,
                                 monitor=monitor, bw={"global": _bw_monitor()})


def test_notebook_cartesian_grid_and_paired_rows():
    from tvb.simulator.backend.cpp import notebook

    slopes = np.array([0.001, 0.004], dtype=np.float32)
    taus = np.array([0.8, 1.0, 1.2], dtype=np.float32)
    options = dict(nstep=80, width=4, workers=1, monitor="none",
                   initial_states=[_bw_initial()], bw={"global": _bw_monitor()})
    grid = notebook.sweep(_bw_network(), grid=True, **options,
                          **{"regions.a": slopes, "regions.tau": taus})
    np.testing.assert_array_equal(grid.sweep_values,
                                  [[a, t] for a in slopes for t in taus])
    paired = notebook.sweep(_bw_network(), grid=False, **options,
                            **{"regions.a": grid.sweep_values[:, 0],
                               "regions.tau": grid.sweep_values[:, 1]})
    np.testing.assert_array_equal(grid.bw_global[1], paired.bw_global[1])
    backend = CppBackend()
    for row, (slope, tau) in enumerate(grid.sweep_values):
        network = _bw_sweep_network_with_slope(float(slope))
        network.subnets[0].model.tau = np.array([float(tau)])
        network.subnets[0].model.configure()
        expected = backend.run_network(network, 80, initial_states=[_bw_initial()],
                                       monitors=[_bw_monitor()])[0][0]
        np.testing.assert_array_equal(grid.bw_global[0], expected[0])
        np.testing.assert_allclose(grid.bw_global[1][row], expected[1],
                                   rtol=1e-6, atol=1e-10)


def test_invalid_clock_and_calibration():
    backend = CppBackend()
    fast = _bw_subnet("fast")
    incompatible = _bw_subnet("slow", cadence=3)
    network = _bw_network(fast, incompatible)
    with pytest.raises(ValueError):
        backend.sweep(network, {"fast.tau": [1.0]}, nstep=12,
                      bw={"local": {"slow": _bw_monitor()}})
    with pytest.raises(ValueError, match="finite"):
        backend.sweep(_bw_network(), {"regions.tau": [1.0]}, nstep=12,
                      bw={"global": _bw_monitor(drive_scale=float("inf"))})


def test_single_source_permuted_indices_and_tavg_coexistence():
    subnet = _bw_subnet(node_indices=[2, 0, 1])
    network = _bw_network(subnet)
    values = np.array([0.8, 1.2], dtype=np.float32)
    backend = CppBackend()
    kwargs = dict(nstep=80, width=4, initial_states=[_bw_initial()])
    legacy = backend.sweep(network, {"regions.tau": values}, **kwargs)
    both = backend.sweep(network, {"regions.tau": values},
                         bw={"global": _bw_monitor(), "local": {"regions": _bw_monitor()}},
                         **kwargs)
    np.testing.assert_array_equal(legacy.tavg["regions"], both.tavg["regions"])
    np.testing.assert_array_equal(both.bw_global[1], both.bw_local["regions"][1])
    for i, tau in enumerate(values):
        independent = _bw_network(_bw_subnet(node_indices=[2, 0, 1]))
        independent.subnets[0].model.tau = np.array([float(tau)])
        independent.subnets[0].model.configure()
        expected = backend.run_network(independent, 80, monitors=[_bw_monitor()],
                                       initial_states=[_bw_initial()])[0][0]
        np.testing.assert_array_equal(both.bw_global[0], expected[0])
        np.testing.assert_allclose(both.bw_global[1][i], expected[1],
                                   rtol=1e-6, atol=1e-10)


def test_coupling_sweep_first_local_placement_and_global():
    values = np.array([0.0, 0.2, 0.4, 0.6, 0.8], dtype=np.float32)
    backend = CppBackend()
    monitor = lambda: _bw_monitor(variables_of_interest=np.array([1]))
    opts = dict(nstep=80, width=4, initial_states=[_bw_initial(), _bw_initial()])
    result = backend.sweep(_bw_sweep_coupled_network(0), {"coupling_scale": values},
                           bw={"global": monitor(), "local": {"target": monitor()}}, **opts)
    control = backend.sweep(_bw_sweep_coupled_network(0), {"source_to_target.a": values}, **opts)
    np.testing.assert_array_equal(result.tavg["source"], control.tavg["source"])
    np.testing.assert_array_equal(result.tavg["target"], control.tavg["target"])
    for i, value in enumerate(values):
        global_output, local = backend.run_network(
            _bw_sweep_coupled_network(value), 80, initial_states=[_bw_initial(), _bw_initial()],
            monitors=[monitor()], subnet_monitors={"target": [monitor()]})
        for actual, expected in ((result.bw_global, global_output[0][0]),
                                 (result.bw_local["target"], local["target"][0])):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_allclose(actual[1][i], expected[1], rtol=1e-6, atol=1e-10)
    assert np.max(np.abs(result.bw_local["target"][1][0] -
                         result.bw_local["target"][1][-1])) > 1e-9


def _bw_sweep_coupled_network(gain):
    from scipy.sparse import csr_matrix
    from tvb.simulator.mosaic.coupling import Linear
    from tvb.simulator.mosaic.inter_projection import InterProjection
    from tvb.simulator.mosaic.network import NetworkSet

    target = _bw_subnet("target", node_indices=[2, 0, 1])
    source = _bw_subnet("source", node_indices=[5, 3, 4])
    weights = csr_matrix(np.eye(3, dtype=np.float32) * 0.05)
    projection = InterProjection(source=source, target=target,
                                 source_cvar=np.array([0]), target_cvar=np.array([0]),
                                 weights=weights, lengths=weights * 0,
                                 cfun=Linear(a=np.array([float(gain)])),
                                 scale=1.0, cv=1.0, dt=2.5)
    return NetworkSet(subnets=[target, source], projections=[projection]).configure()


@pytest.mark.parametrize("explicit", [False, True])
def test_stochastic_partial_group_seed_padding_and_real_lane_parity(monkeypatch, explicit):
    from tvb.simulator import integrators, noise
    from tvb.simulator.backend.cpp import ir_adapters

    subnet = _bw_subnet()
    subnet.scheme = integrators.EulerStochastic(
        dt=2.5, noise=noise.Additive(nsig=np.array([1e-5]), noise_seed=123))
    network = _bw_network(subnet)
    values = np.array([0.8, 0.9, 1.0, 1.1, 1.2], dtype=np.float32)
    seeds = np.array([101, 102, 103, 104, 105], dtype=np.uint64) if explicit else None
    captured = []
    native_runner = ir_adapters.ir.SweepRunner

    class TracedSweepRunner:
        def __init__(self, compiled_net, mon_plan, cfg):
            captured.append((mon_plan, cfg))
            self._runner = native_runner(compiled_net, mon_plan, cfg)
        def __getattr__(self, name):
            return getattr(self._runner, name)

    monkeypatch.setattr(ir_adapters.ir, "SweepRunner", TracedSweepRunner)
    backend = CppBackend()
    options = dict(nstep=80, monitor="none", initial_states=[_bw_initial()],
                   noise_seeds=seeds, bw={"local": {"regions": _bw_monitor()}})
    wide = backend.sweep(network, {"regions.tau": values}, width=4, n_workers=1, **options)
    assert len(captured) == 1
    wide_plan, wide_cfg = captured[0]
    assert wide_cfg.width == 4 and wide_cfg.n_sweep == len(values)
    assert any(
        cm.kind == ir_adapters.ir.MonitorKind.BalloonWindkessel
        for cm in wide_plan.monitors
    )
    if explicit:
        assert list(wide_cfg.row_seeds) == [int(s) for s in seeds]
        assert wide_cfg.shared_noise is False
    else:
        assert list(wide_cfg.row_seeds) == []
        assert wide_cfg.seed == 123
        assert wide_cfg.shared_noise is False
    captured.clear()
    scalar = backend.sweep(network, {"regions.tau": values}, width=1, n_workers=2, **options)
    assert len(captured) == 1
    assert captured[0][1].width == 1 and captured[0][1].n_sweep == len(values)
    np.testing.assert_array_equal(wide.bw_local["regions"][0], scalar.bw_local["regions"][0])
    np.testing.assert_allclose(wide.bw_local["regions"][1], scalar.bw_local["regions"][1],
                               rtol=1e-6, atol=1e-10)


def test_notebook_sweep_narrows_parameter_hints():
    from tvb.simulator.backend.cpp import notebook

    with pytest.raises(ValueError) as exc_info:
        notebook.sweep(_bw_network(), nstep=8, width=1, workers=1,
                       bw={"other": 1}, **{"regions.tau": [1.0]})
    assert "Try one of: coupling" not in str(exc_info.value)

    with pytest.raises(ValueError, match="Try one of:"):
        notebook.sweep(_bw_network(), nstep=8, width=1, workers=1,
                       **{"unknown_param": [1.0]})



# ===========================================================================
# IR Balloon-Windkessel execution & checkpoint continuation
# ===========================================================================


def test_balloon_windkessel_ir_monitor():
    """Verify BalloonWindkessel via IrRunner matches CppBackend and the
    independent float64 reference solver."""
    dt_bw = 2.5  # divides 10 ms (4 steps per 10 ms window)
    nstep = 80  # 200 ms => 10 emissions at period=20 ms
    initial = np.array([[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]], dtype=np.float64)[..., None]
    slope = np.array(
        [[0.0, 1.0 / 256.0, -1.0 / 128.0], [1.0 / 128.0, -1.0 / 256.0, 1.0 / 64.0]],
        dtype=np.float64,
    )[..., None]
    baseline = 1.25
    scale = -0.25

    params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
    params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=slope[0, :, 0], a=slope[1, :, 0])
    model = models.Generic2dOscillator(
        variables_of_interest=("W", "V"),
        **{k: np.array(v) for k, v in params.items()},
    )
    ns = NetworkSet(
        subnets=[
            Subnetwork(
                name="regions",
                model=model,
                scheme=integrators.EulerDeterministic(dt=dt_bw),
                nnodes=3,
                node_indices=np.array([0, 1, 2], dtype=np.int64),
            )
        ]
    ).configure()
    bw_mon = monitors.BalloonWindkessel(
        period=20.0,
        variables_of_interest=np.array([0]),
        drive_baseline=baseline,
        drive_scale=scale,
    )

    # Layer 1-3 IR execution.
    ir_out = run_mosaic_slice(
        ns, nstep=nstep, initial_states=[initial.copy()], monitors=[bw_mon]
    )
    t_ir, y_ir = ir_out[0]

    # Existing CppBackend reference.
    cpp_out = CppBackend().compile(ns).run(
        nstep, initial_states=[initial.copy()], monitors=[bw_mon]
    )
    t_cpp, y_cpp = cpp_out[0][0]

    # Independent float64 reference solver.
    post_step = initial[1, :, 0] + dt_bw * np.arange(1, nstep + 1)[:, None] * slope[1, :, 0]
    t_ref, _, y_ref = solve_averaged_drive(
        post_step,
        neural_dt_ms=dt_bw,
        hemo_dt_ms=5,
        baseline=baseline,
        gain_per_s2_per_observation=scale,
    ).windowed_bold(20.0)

    assert y_ir.shape == (10, 1, 3, 1)
    np.testing.assert_array_equal(t_ir, t_cpp)
    np.testing.assert_array_equal(t_ir, t_ref)
    np.testing.assert_allclose(y_ir, y_cpp, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(y_ir[:, 0, :, 0], y_ref, rtol=1e-6, atol=1e-7)


def _m4_make_linear_subnet(
    name: str,
    *,
    dt: float,
    nnodes: int,
    gamma: float = -0.2,
    node_indices=None,
    integrator_cls=integrators.HeunDeterministic,
    stochastic_seed: int | None = None,
    nsig: float = 0.02,
    intra_weights: np.ndarray | None = None,
    intra_delay_steps: np.ndarray | None = None,
    intra_a: float = 0.05,
) -> Subnetwork:
    model = models.Linear(gamma=np.array([float(gamma)]))
    model.configure()
    if stochastic_seed is not None:
        nz = noise.Additive(nsig=np.array([float(nsig)]), noise_seed=int(stochastic_seed))
        scheme = integrators.HeunStochastic(dt=float(dt), noise=nz)
    else:
        scheme = integrator_cls(dt=float(dt))
    sn = Subnetwork(
        name=name,
        model=model,
        scheme=scheme,
        nnodes=int(nnodes),
        node_indices=(
            np.asarray(node_indices, dtype=np.int64)
            if node_indices is not None
            else None
        ),
    )
    if intra_weights is not None:
        w = np.asarray(intra_weights, dtype=np.float32)
        if intra_delay_steps is not None:
            l = np.asarray(intra_delay_steps, dtype=np.float32) * float(dt)
        else:
            l = (w != 0).astype(np.float32) * float(dt)
        sn.projections = [
            IntraProjection(
                source_cvar=np.array([0], dtype=np.int_),
                target_cvar=np.array([0], dtype=np.int_),
                weights=sp.csr_matrix(w),
                lengths=sp.csr_matrix(l),
                cfun=mosaic_coupling.Linear(a=np.array([float(intra_a)]), b=np.array([0.0])),
                scale=1.0,
                cv=1.0,
                dt=float(dt),
            )
        ]
    sn.configure()
    return sn


def _m4_make_inter_proj(
    src: Subnetwork,
    tgt: Subnetwork,
    weights: np.ndarray,
    delay_steps: np.ndarray,
    *,
    a: float = 0.2,
    b: float = 0.0,
    scale: float = 1.0,
) -> InterProjection:
    src_dt = float(src.scheme.dt)
    w = np.asarray(weights, dtype=np.float32)
    l = np.asarray(delay_steps, dtype=np.float32) * src_dt
    return InterProjection(
        source=src,
        target=tgt,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(l),
        cfun=mosaic_coupling.Linear(a=np.array([float(a)]), b=np.array([float(b)])),
        scale=float(scale),
        cv=1.0,
        dt=src_dt,
    )


def test_local_and_global_balloon_windkessel_ir_continuation():
    """Multi-subnet multi-rate network with BOTH local and global
    BalloonWindkessel monitors (with non-contiguous node_indices gather):
    mid-BOLD-window IrCheckpoint split/resume matches unsplit bitwise AND
    matches CppBackend BW output."""
    dt_fast = 2.5  # divides 10 ms (4 ticks per 10 ms)
    dt_slow = 5.0  # divides 10 ms (2 ticks per 10 ms; K_slow = 2)
    n_total = 43   # 107.5 ms => 5 complete 20 ms BOLD windows + 7.5 ms partial tail
    n_split = 15   # 37.5 ms => mid-10ms-drive, mid-20ms-BOLD, AND mid-slow-period

    def _build_bw_net():
        sn_f = _m4_make_linear_subnet(
            "fast",
            dt=dt_fast,
            nnodes=2,
            gamma=-0.02,
            node_indices=[2, 0],
            integrator_cls=integrators.EulerDeterministic,
        )
        sn_s = _m4_make_linear_subnet(
            "slow",
            dt=dt_slow,
            nnodes=1,
            gamma=-0.015,
            node_indices=[1],
            integrator_cls=integrators.EulerDeterministic,
        )
        p_fs = _m4_make_inter_proj(
            sn_f,
            sn_s,
            weights=np.array([[0.3, 0.2]], dtype=np.float32),
            delay_steps=np.array([[1.0, 2.0]], dtype=np.float32),
            a=0.01,
        )
        p_sf = _m4_make_inter_proj(
            sn_s,
            sn_f,
            weights=np.array([[0.25], [0.15]], dtype=np.float32),
            delay_steps=np.array([[1.0], [1.0]], dtype=np.float32),
            a=0.01,
        )
        return NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    def _mk_bw():
        return monitors.BalloonWindkessel(
            period=20.0,
            variables_of_interest=np.array([0]),
            drive_baseline=0.5,
            drive_scale=0.2,
        )

    ns = _build_bw_net()
    x0s = [
        np.array([[[1.2], [-0.8]]], dtype=np.float32),
        np.array([[[0.9]]], dtype=np.float32),
    ]

    net_spec, mon_specs = ir_adapters.lower_mosaic_network(
        ns,
        monitors=[_mk_bw()],
        subnet_monitors={"fast": [_mk_bw()], "slow": [_mk_bw()]},
    )
    cnet = ir.compile_network(net_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)

    # 1. Unsplit IR run.
    r_ref = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r_ref.set_initial_state(si, x0)
    ref_out = r_ref.run(n_total)

    expected_times = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=np.float64)
    expected_shapes = [(5, 1, 3, 1), (5, 1, 2, 1), (5, 1, 1, 1)]
    for (t_ref, y_ref), exp_shape in zip(ref_out, expected_shapes):
        np.testing.assert_array_equal(t_ref, expected_times)
        assert y_ref.shape == exp_shape
        assert np.isfinite(y_ref).all()
        assert np.any(np.abs(y_ref) > 1e-7)

    # 2. Mid-BOLD-window split & byte round-trip resume matches unsplit bitwise.
    r1 = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r1.set_initial_state(si, x0)
    part1 = r1.run(n_split)
    assert len(part1[0][0]) == 1  # only the first 20 ms window completed by 37.5 ms

    blob = r1.snapshot().to_bytes()
    ckpt = ir.IrCheckpoint.from_bytes(blob)

    r2 = ir.IrRunner(cnet, mplan)
    r2.restore(ckpt)
    assert int(r2.t_abs) == n_split
    part2 = r2.run(n_total - n_split)

    for mi, ((t_ref, y_ref), (t1, y1), (t2, y2)) in enumerate(zip(ref_out, part1, part2)):
        np.testing.assert_array_equal(
            np.concatenate([t1, t2]), t_ref, err_msg=f"BW monitor {mi} times"
        )
        np.testing.assert_array_equal(
            np.concatenate([y1, y2], axis=0), y_ref, err_msg=f"BW monitor {mi} data"
        )

    # 3. Parity against CppBackend for global BW + both local BW monitors.
    cpp_glob, cpp_local = CppBackend().compile(_build_bw_net()).run(
        n_total,
        initial_states=[x.copy() for x in x0s],
        monitors=[_mk_bw()],
        subnet_monitors={"fast": [_mk_bw()], "slow": [_mk_bw()]},
    )
    cpp_t_glob, cpp_y_glob = cpp_glob[0][0]
    cpp_t_fast, cpp_y_fast = cpp_local["fast"][0]
    cpp_t_slow, cpp_y_slow = cpp_local["slow"][0]

    np.testing.assert_array_equal(ref_out[0][0], cpp_t_glob)
    np.testing.assert_allclose(ref_out[0][1], cpp_y_glob, rtol=1e-6, atol=1e-7)

    np.testing.assert_array_equal(ref_out[1][0], cpp_t_fast)
    np.testing.assert_allclose(ref_out[1][1], cpp_y_fast, rtol=1e-6, atol=1e-7)

    np.testing.assert_array_equal(ref_out[2][0], cpp_t_slow)
    np.testing.assert_allclose(ref_out[2][1], cpp_y_slow, rtol=1e-6, atol=1e-7)

    # Fast subnet shares the master clock (K=1), so global gather at [2, 0] matches local fast BW.
    np.testing.assert_allclose(ref_out[0][1][:, :, [2, 0], :], ref_out[1][1], rtol=1e-6, atol=1e-7)
