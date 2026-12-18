# -*- coding: utf-8 -*-
"""Mosaic and classic C++ monitor, window, projection, and BOLD test suite.

Covers:
* Legacy and kernel monitor engine value parity, chunking, VOI subsets, and continuation.
* Public regional EEG / MEG / iEEG native complete-window projections and validation guards.
* Public regional and gathered multi-subnet complete-window policy, mixed-rate cadence,
  and transactional native snapshot/resume.
* Local ``Recorder`` post-update source-clock windows and facade collection.
* Classic simulator monitor parity (afferent coupling, projections with obsnoise/unusable
  sensors, Bold / BoldRegionROI, UnifiedV2 vs ClassicCompat complete-window semantics),
  and atomic host/native monitor resume guards.
"""

from __future__ import annotations

from copy import copy, deepcopy
import json
import pickle

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import connectivity, cortex, equations, local_connectivity, region_mapping, surfaces
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.equations import Linear as _RecEqLinear
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.patterns import StimuliRegion
from tvb.datatypes.projections import (
    ProjectionMatrix,
    ProjectionSurfaceEEG,
    ProjectionSurfaceMEG,
    ProjectionSurfaceSEEG,
)
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsInternal, SensorsMEG
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.backend import mosaic_common as _mc
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.backend.cpp.backend import CppBackend
from tvb.simulator.backend.cpp.ir_adapters import (
    check_classic_cpp_support,
    lower_classic_simulator,
    lower_mosaic_network,
    run_classic_slice,
    run_mosaic_slice,
)
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.coupling import Linear as _MonMosaicLinear
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.recorder import Recorder
from tvb.simulator.mosaic.stimulus import Stim
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.simulator import Simulator as ClassicSimulator

from ._cpp_helpers import (
    ASYM_WEIGHTS_3,
    ASYM_WEIGHTS_3_DIAG,
    DELAY_STEPS_3,
    DELAY_STEPS_3_HORIZON6,
    make_connectivity,
    make_synthetic_cortex,
    run_python_network,
)

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip("_cpp.ir submodule not available in this build", allow_module_level=True)
ir = _cpp.ir


@pytest.fixture
def cpp():
    return pytest.importorskip("tvb.simulator.backend.cpp.backend")


@pytest.fixture
def backend():
    return pytest.importorskip("tvb.simulator.backend.cpp.backend")




# ===========================================================================
# Legacy & kernel monitor engine parity
# ===========================================================================


_MON_DT = 0.1


_MON_NSTEP = 60


def _mon_network():
    def mk(name, n, offset):
        model = MontbrioPazoRoxin()
        model.configure()
        sn = Subnetwork(name=name, model=model,
                        scheme=HeunDeterministic(dt=_MON_DT), nnodes=n,
                        node_indices=np.arange(offset, offset + n))
        sn.configure()
        return sn
    A, B = mk("A", 3, 0), mk("B", 4, 3)
    rng = np.random.RandomState(7)
    W = np.zeros((4, 3), np.float32)
    mask = rng.rand(4, 3) < 0.6
    W[mask] = rng.rand(mask.sum())
    proj = InterProjection(
        source=A, target=B,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(W), lengths=sp.csr_matrix(W * 5.0),
        cfun=_MonMosaicLinear(), scale=1.0, cv=1.0, dt=_MON_DT)
    ns = NetworkSet(subnets=[A, B], projections=[proj])
    ns.configure()
    return ns


def _mon_run_python_monitors(monitors, nstep=_MON_NSTEP, chunk_size=None):
    """Run pure-Python NetworkSet.step and dispatch through shared _apply_monitors."""
    ns = _mon_network()
    raw_step1 = run_python_network(ns, nstep)
    cs = chunk_size if chunk_size is not None else _mc._compute_chunk_size(monitors, _MON_DT)
    raw_agg = _mc._aggregate_raw_outputs(raw_step1, cs)
    subnet_infos = CppBackend().compile(ns)._analysis.subnets
    return _mc._apply_monitors(
        raw_agg,
        monitors,
        _MON_DT,
        chunk_size=cs,
        subnet_infos=subnet_infos,
        bold_raw_outputs=raw_step1,
        temporal_raw_outputs=raw_step1,
    )


def _mon_run_pair(monitors, chunk_size=None):
    py_out = _mon_run_python_monitors(monitors, nstep=_MON_NSTEP, chunk_size=chunk_size)
    cpp_out = CppBackend().run_network(_mon_network(), _MON_NSTEP,
                                             chunk_size=chunk_size,
                                             monitors=monitors)
    return py_out, cpp_out


def _mon_assert_streams(ref_out, cpp_out, tag):
    assert len(ref_out) == len(cpp_out), tag
    for mi, (per_ref, per_cpp) in enumerate(zip(ref_out, cpp_out)):
        assert len(per_ref) == len(per_cpp), (tag, mi)
        for si, (t_ref, d_ref) in enumerate(per_ref):
            t_cp, d_cp = per_cpp[si]
            np.testing.assert_allclose(
                d_cp, d_ref, rtol=1e-3, atol=1e-4,
                err_msg=f"{tag} monitor#{mi} subnet#{si}")


def _mon_gather_temporal_reference(ref_streams):
    times, data = zip(*ref_streams)
    # The fixture has contiguous source indices. _apply_monitors serves separate
    # streams; the native global TemporalAverage gathers before reducing.
    return [(times[0], np.concatenate(data, axis=2))]


def test_raw():
    from tvb.simulator.monitors import Raw
    ref, cpp = _mon_run_pair([Raw()])
    _mon_assert_streams(ref, cpp, "Raw")


def test_temporal_average():
    from tvb.simulator.monitors import TemporalAverage
    ref, cpp = _mon_run_pair([TemporalAverage(period=0.5)])
    _mon_assert_streams([_mon_gather_temporal_reference(ref[0])], cpp, "TemporalAverage")


def test_subsample():
    from tvb.simulator.monitors import SubSample
    ref, cpp = _mon_run_pair([SubSample(period=1.0)], chunk_size=1)
    _mon_assert_streams(ref, cpp, "SubSample")


def test_global_average():
    from tvb.simulator.monitors import GlobalAverage
    ref, cpp = _mon_run_pair([GlobalAverage(period=0.3)])
    _mon_assert_streams(ref, cpp, "GlobalAverage")


def test_afferent_coupling():
    from tvb.simulator.monitors import AfferentCoupling
    ref, cpp = _mon_run_pair([AfferentCoupling()])
    _mon_assert_streams(ref, cpp, "AfferentCoupling")


def test_afferent_coupling_temporal_average():
    from tvb.simulator.monitors import AfferentCouplingTemporalAverage
    ref, cpp = _mon_run_pair([AfferentCouplingTemporalAverage(period=0.5)])
    _mon_assert_streams(ref, cpp, "AfferentCouplingTemporalAverage")


def test_spatial_average():
    from tvb.simulator.monitors import SpatialAverage
    m = SpatialAverage(period=0.5)
    m.configure()  # default weights (identity / uniform)
    ref, cpp = _mon_run_pair([m])
    _mon_assert_streams(ref, cpp, "SpatialAverage")


def test_raw_voi():
    from tvb.simulator.monitors import RawVoi
    ref, cpp = _mon_run_pair([RawVoi()])
    _mon_assert_streams(ref, cpp, "RawVoi")


def test_bold():
    from tvb.simulator.monitors import Bold
    ref, cpp = _mon_run_pair([Bold(period=1.0)])
    _mon_assert_streams(ref, cpp, "Bold")


def test_projection():
    from tvb.simulator.monitors import Projection as _P
    m = _P(period=0.5, obsnoise=None)
    ns = _mon_network()
    n_node = sum(sn.nnodes for sn in ns.subnets)
    rng = np.random.RandomState(3)
    m.gain = rng.rand(2, n_node).astype(np.float32)
    ref, cpp = _mon_run_pair([m])
    _mon_assert_streams(ref, cpp, "Projection")


_MON_BOLD_PERIOD = 2000.0      # TR


_MON_BOLD_ISTEP = 20000         # steps per TR at DT=0.1


_MON_BOLD_INTERIM = 40          # 4 ms / 0.1 ms  (Bold._stock_sample_rate 2**-2)


_MON_BOLD_STOCK = 5000          # ceil(2**-2 * hrf_length 20000)


def _mon_cpp_reference():
    """CppBackend with the kernel monitor engines disabled."""
    b = CppBackend()
    b.enable_kernel_monitors = False
    return b


def _mon_run_cpp(backend, pmonitors, nstep, chunk_size=None, repeat=1):
    cn = backend.compile(_mon_network())
    outs = []
    for _ in range(repeat):
        outs.append(cn.run(nstep, chunk_size=chunk_size, monitors=pmonitors))
    return outs


def _mon_assert_close(tag, eng_calls, ref_calls, check_times=True):
    assert len(eng_calls) == len(ref_calls), tag
    for ci, (eng_out, ref_out) in enumerate(zip(eng_calls, ref_calls)):
        assert len(eng_out) == len(ref_out), (tag, ci)
        for mi, (per_eng, per_ref) in enumerate(zip(eng_out, ref_out)):
            assert len(per_eng) == len(per_ref), (tag, ci, mi)
            for si, (t_e, d_e) in enumerate(per_eng):
                t_r, d_r = per_ref[si]
                np.testing.assert_allclose(
                    d_e, d_r, rtol=1e-3, atol=1e-4,
                    err_msg=f"{tag} call#{ci} monitor#{mi} subnet#{si}")
                if check_times:
                    np.testing.assert_allclose(
                        t_e, t_r, rtol=0, atol=0,
                        err_msg=f"{tag} times call#{ci} monitor#{mi} subnet#{si}")


def test_bold_engine_long_full_stock_fill_and_wrap():
    """Engine vs Python reference over a run long enough to fill the HRF
    stock completely and wrap the rolled convolution once (needs
    nstep > BOLD_STOCK * BOLD_INTERIM = 200000)."""
    from tvb.simulator.monitors import Bold
    nstep = 210000
    monitors = [Bold(period=_MON_BOLD_PERIOD)]
    eng = _mon_run_cpp(CppBackend(), monitors, nstep)
    ref = _mon_run_cpp(_mon_cpp_reference(), monitors, nstep)
    # 10 samples: steps 20000 .. 200000
    n_out = len(eng[0][0][0][0])
    assert n_out >= 10, f"full-TR samples: {n_out}"
    _mon_assert_close("Bold long fill+wrap", eng, ref)


def test_bold_engine_cross_backend_long():
    """Engine (cpp) vs Python host Bold reference at 40 s-of-sim scale
    (2 full TRs, stock ~20% filled) plus pure-Python NetworkSet cross-check."""
    from tvb.simulator.monitors import Bold
    nstep = 40000
    ref = _mon_run_cpp(_mon_cpp_reference(), [Bold(period=_MON_BOLD_PERIOD)], nstep)
    cpp = _mon_run_cpp(CppBackend(), [Bold(period=_MON_BOLD_PERIOD)], nstep)
    _mon_assert_close("Bold engine vs host ref long", cpp, ref)

    # Also cross-check against pure-Python NetworkSet.step over 2 full short TRs
    py_ref = [_mon_run_python_monitors([Bold(period=20.0)], nstep=400)]
    cpp_short = _mon_run_cpp(CppBackend(), [Bold(period=20.0)], 400)
    _mon_assert_close("Bold engine vs pure Python", cpp_short, py_ref, check_times=False)


def test_bold_engine_multicall_continuation():
    """Engine state (interim/outer stock, step counter) survives across
    consecutive run() calls exactly like the Python reference runtime."""
    from tvb.simulator.monitors import Bold
    monitors = [Bold(period=_MON_BOLD_PERIOD)]
    eng = _mon_run_cpp(CppBackend(), monitors, _MON_BOLD_ISTEP, repeat=2)
    ref = _mon_run_cpp(_mon_cpp_reference(), monitors, _MON_BOLD_ISTEP, repeat=2)
    # one sample per call (steps 20000 and 40000)
    assert len(eng[0][0][0][0]) == 1
    assert len(eng[1][0][0][0]) == 1
    _mon_assert_close("Bold multicall", eng, ref)


def test_bold_engine_voi_subset():
    """variables_of_interest subset routes the same rows through the engine
    and the reference (covers the engine voi-indexing path)."""
    from tvb.simulator.monitors import Bold
    monitors = [Bold(period=20.0, variables_of_interest=np.array([1],
                                                               dtype=int))]
    eng = _mon_run_cpp(CppBackend(), monitors, 2000)
    ref = _mon_run_cpp(_mon_cpp_reference(), monitors, 2000)
    assert eng[0][0][0][1].shape[1] == 1
    _mon_assert_close("Bold voi subset", eng, ref)


def test_bold_engine_non_volterra_kernel():
    """Non-FirstOrderVolterra HRF (no (dot-1)*k1V0 scaling) matches the
    reference."""
    from tvb.datatypes import equations
    from tvb.simulator.monitors import Bold
    monitors = [Bold(period=_MON_BOLD_PERIOD, hrf_kernel=equations.Gamma())]
    eng = _mon_run_cpp(CppBackend(), monitors, 40000)
    ref = _mon_run_cpp(_mon_cpp_reference(), monitors, 40000)
    _mon_assert_close("Bold Gamma kernel", eng, ref)


def test_raw_engine_long():
    """Raw collection in-kernel matches the Python path at reasonable
    length (the engine emits the per-step observed rows)."""
    from tvb.simulator.monitors import Raw
    nstep = 20000
    monitors = [Raw()]
    eng = _mon_run_cpp(CppBackend(), monitors, nstep, chunk_size=1)
    ref = _mon_run_cpp(_mon_cpp_reference(), monitors, nstep, chunk_size=1)
    assert eng[0][0][0][0].shape[0] == nstep
    _mon_assert_close("Raw engine long", eng, ref)


def test_subsample_engine_long():
    """SubSample masking in-kernel matches the Python path."""
    from tvb.simulator.monitors import SubSample
    nstep = 20000
    monitors = [SubSample(period=100.0)]
    eng = _mon_run_cpp(CppBackend(), monitors, nstep, chunk_size=1)
    ref = _mon_run_cpp(_mon_cpp_reference(), monitors, nstep, chunk_size=1)
    # 20 samples: steps 1000 .. 20000 (period 100 ms / dt 0.1 -> istep 1000)
    assert eng[0][0][0][0].shape[0] == nstep // 1000
    _mon_assert_close("SubSample engine long", eng, ref)


def test_kernel_engine_streams_are_used():
    """Prove the engine path (not the Python fallback) serves Bold output:
    _apply_monitors must be handed the kernel streams."""
    import tvb.simulator.backend.cpp.backend as cbe
    from tvb.simulator.monitors import Bold
    seen = {}
    orig = cbe._apply_monitors

    def spy(*args, **kwargs):
        seen["kernel_streams"] = kwargs.get("kernel_streams")
        return orig(*args, **kwargs)

    cbe._apply_monitors = spy
    try:
        cpp = CppBackend()
        cpp.run_network(_mon_network(), 20000, monitors=[Bold(period=_MON_BOLD_PERIOD)])
    finally:
        cbe._apply_monitors = orig
    ks = seen["kernel_streams"]
    assert ks is not None, "kernel_streams must be provided for Bold"
    per_subnet = ks[0]
    n_samples = sum(len(t) for t, _d in per_subnet)
    assert n_samples >= 1, "engine must emit Bold samples"


def test_chunk_size_gt1_all_kernel_monitors(monkeypatch):
    """chunk_size > 1 stays > 1 (no cs=1 fallback, need_raw=False) for C++ v2 IR monitors."""
    from tvb.simulator.backend.cpp.backend import CompiledCppSim
    from tvb.simulator.monitors import (
        AfferentCouplingTemporalAverage,
        Bold,
        TemporalAverage,
    )

    mons = [
        TemporalAverage(period=0.5),
        AfferentCouplingTemporalAverage(period=0.5),
        Bold(period=2.0),
    ]
    ref_out = _mon_run_python_monitors(mons, nstep=_MON_NSTEP, chunk_size=5)

    be = CppBackend()
    seen = {}
    orig_plan = CompiledCppSim._plan_run

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        seen["cs"] = plan_info["chunk_size"]
        seen["need_raw"] = plan_info["need_raw"]
        seen["need_ctavg"] = plan_info["need_ctavg"]
        seen["py_global_indices"] = set(plan_info["py_global_indices"])
        return plan_info

    monkeypatch.setattr(CompiledCppSim, "_plan_run", spy_plan)
    cpp_out = be.run_network(_mon_network(), _MON_NSTEP, chunk_size=5, monitors=mons)

    assert seen["cs"] == 5
    assert seen["need_raw"] is False
    assert seen["need_ctavg"] is False
    assert seen["py_global_indices"] == set()
    ref_out = [_mon_gather_temporal_reference(ref_out[0]), *ref_out[1:]]
    _mon_assert_streams(ref_out, cpp_out, "chunk_size=5 all kmon")


def test_voi_subset_selection_all_monitors():
    """variables_of_interest=[1] selects only requested VOIs/cvars across kmon engines."""
    from tvb.simulator.monitors import (
        AfferentCoupling,
        AfferentCouplingTemporalAverage,
        RawVoi,
        SubSample,
        TemporalAverage,
    )

    voi = np.array([1], dtype=int)
    mons_cs1 = [
        RawVoi(variables_of_interest=voi),
        SubSample(period=0.5, variables_of_interest=voi),
        TemporalAverage(period=0.5, variables_of_interest=voi),
        AfferentCoupling(variables_of_interest=voi),
    ]
    pairs = [
        ("cs1", _mon_run_pair(mons_cs1, chunk_size=1)),
        ("ctavg", _mon_run_pair([AfferentCouplingTemporalAverage(period=0.5, variables_of_interest=voi)])),
    ]
    for label, (ref_out, cpp_out) in pairs:
        if label == "cs1":
            ref_out = [*ref_out[:2], _mon_gather_temporal_reference(ref_out[2]), ref_out[3]]
        assert len(ref_out) == len(cpp_out), label
        for mi, (per_ref, per_cpp) in enumerate(zip(ref_out, cpp_out)):
            assert len(per_ref) == len(per_cpp), (label, mi)
            for si, ((_tr, d_ref), (_tc, d_cp)) in enumerate(zip(per_ref, per_cpp)):
                assert d_cp.shape[1] == 1, f"{label} monitor#{mi} did not filter VOIs"
                d_exp = d_ref[:, voi] if d_ref.shape[1] > 1 else d_ref
                np.testing.assert_allclose(
                    d_cp, d_exp, rtol=1e-3, atol=1e-4,
                    err_msg=f"VOI subset {label} monitor#{mi} subnet#{si}",
                )


def test_multisubnet_global_and_spatial_average_monitors_cpp(monkeypatch):
    """Eligible native global windows retain values and use interval midpoints."""
    from tvb.simulator.backend.cpp.backend import CompiledCppSim
    from tvb.simulator.monitors import GlobalAverage, SpatialAverage

    sa = SpatialAverage(period=0.5)
    sa.spatial_mean = np.array([
        [1 / 3, 1 / 3, 1 / 3, 0, 0, 0, 0],
        [0, 0, 0, 0.25, 0.25, 0.25, 0.25],
    ], dtype=np.float64)
    mons = [GlobalAverage(period=0.5), sa]
    ref_out = _mon_run_python_monitors(mons, nstep=_MON_NSTEP)

    be = CppBackend()
    seen = {}
    orig_plan = CompiledCppSim._plan_run

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        seen["need_raw"] = plan_info["need_raw"]
        seen["py_global_indices"] = set(plan_info["py_global_indices"])
        return plan_info

    monkeypatch.setattr(CompiledCppSim, "_plan_run", spy_plan)
    cpp_out = be.run_network(_mon_network(), _MON_NSTEP, monitors=mons)

    assert seen["need_raw"] is False
    assert seen["py_global_indices"] == set()
    _mon_assert_streams(ref_out, cpp_out, "multi-subnet Global/Spatial")
    for ((times, _),) in cpp_out:
        np.testing.assert_array_equal(times, (np.arange(5, _MON_NSTEP + 1, 5) - 2.5) * _MON_DT)


def test_bold_and_tavg_mid_period_snapshot_resume_in_cpp():
    """Native resume restores per-source Bold and gathered TemporalAverage independently."""
    from tvb.simulator.monitors import Bold, SpatialAverage, TemporalAverage

    sa = SpatialAverage(period=1.0)
    sa.configure()
    mons = [
        TemporalAverage(period=1.0),  # istep=10, split at 25 -> mid-period!
        Bold(period=2.0),             # istep=20, split at 25 -> mid-period!
        sa,
    ]
    cont = CppBackend().compile(_mon_network()).run(_MON_NSTEP, chunk_size=5, monitors=mons)

    sim = CppBackend().compile(_mon_network())
    p1, snap = sim.run(25, chunk_size=5, monitors=mons, return_snapshot=True)
    assert snap["step"] == 25
    assert isinstance(snap.get("ir_checkpoint"), bytes) and len(snap["ir_checkpoint"]) > 0
    assert snap.get("plan_hash") == snap["monitor_sig"]["plan_hash"]
    assert snap["monitor_sig"]["has_strict_global"] is True
    assert len(snap["states"]) == 2
    assert not snap.get("monitor_states"), "C++ v2 IR monitors should not populate Python _bold_states"

    p2 = sim.resume(snap, _MON_NSTEP - 25, chunk_size=5, monitors=mons)
    assert len(p1) == len(cont) == len(p2)
    for mi in range(len(cont)):
        for si in range(len(cont[mi])):
            t_c, d_c = cont[mi][si]
            t_m = np.concatenate([p1[mi][si][0], p2[mi][si][0]], axis=0)
            d_m = np.concatenate([p1[mi][si][1], p2[mi][si][1]], axis=0)
            np.testing.assert_allclose(t_m, t_c, rtol=0, atol=0, err_msg=f"mon#{mi} sn#{si} t")
            np.testing.assert_allclose(d_m, d_c, rtol=1e-5, atol=1e-6, err_msg=f"mon#{mi} sn#{si} d")


def _mon_unmerged_network():
    def mk(name):
        model = MontbrioPazoRoxin()
        model.configure()
        sn = Subnetwork(name=name, model=model,
                        scheme=HeunDeterministic(dt=_MON_DT), nnodes=3)
        sn.configure()
        return sn
    A, B = mk("A"), mk("B")
    ns = NetworkSet(subnets=[A, B], projections=[])
    ns.configure()
    return ns


def test_reused_compiled_sim_reconfigures_modified_legacy_monitors_and_keeps_bold_stock():
    """Modifying istep, voi, gain, or spatial_mean on a reused CompiledCppSim takes effect,
    while consecutive identical Bold runs continue stock state."""
    from tvb.simulator.monitors import Bold, Projection, RawVoi, SpatialAverage, SubSample

    be = CppBackend()

    # 1. istep (SubSample period change on reused sim)
    sim = be.compile(_mon_network())
    sim.run(_MON_NSTEP, monitors=[SubSample(period=0.5)])
    got_istep = sim.run(_MON_NSTEP, monitors=[SubSample(period=1.0)])
    exp_istep = be.compile(_mon_network()).run(_MON_NSTEP, monitors=[SubSample(period=1.0)])
    _mon_assert_streams(exp_istep, got_istep, "reused istep")

    # 2. voi (RawVoi variables_of_interest change on reused sim)
    sim = be.compile(_mon_network())
    sim.run(_MON_NSTEP, monitors=[RawVoi(variables_of_interest=np.array([0], dtype=int))])
    got_voi = sim.run(_MON_NSTEP, monitors=[RawVoi(variables_of_interest=np.array([1], dtype=int))])
    exp_voi = be.compile(_mon_network()).run(
        _MON_NSTEP, monitors=[RawVoi(variables_of_interest=np.array([1], dtype=int))],
    )
    _mon_assert_streams(exp_voi, got_voi, "reused voi")

    # 3. gain (legacy global Projection gain change on reused sim)
    n_node = sum(sn.nnodes for sn in _mon_network().subnets)
    p1 = Projection(period=0.5)
    p1.gain = np.ones((2, n_node), dtype=np.float32)
    p2 = Projection(period=0.5)
    p2.gain = np.arange(1, 2 * n_node + 1, dtype=np.float32).reshape(2, n_node)
    p2_ref = Projection(period=0.5)
    p2_ref.gain = p2.gain.copy()
    sim = be.compile(_mon_network())
    sim.run(_MON_NSTEP, monitors=[p1])
    got_gain = sim.run(_MON_NSTEP, monitors=[p2])
    exp_gain = be.compile(_mon_network()).run(_MON_NSTEP, monitors=[p2_ref])
    _mon_assert_streams(exp_gain, got_gain, "reused gain")

    # 4. spatial_mean (legacy per-subnet SpatialAverage weight change on reused sim)
    sa1 = SpatialAverage(period=0.5)
    sa1.spatial_mean = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    sa2 = SpatialAverage(period=0.5)
    sa2.spatial_mean = np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0]], dtype=np.float32)
    sim_sm = be.compile(_mon_unmerged_network())
    sim_sm.run(_MON_NSTEP, monitors=[sa1])
    got_sm = sim_sm.run(_MON_NSTEP, monitors=[sa2])
    exp_sm = be.compile(_mon_unmerged_network()).run(_MON_NSTEP, monitors=[sa2])
    _mon_assert_streams(exp_sm, got_sm, "reused spatial_mean")

    # 5. Identical consecutive Bold runs continue stock state
    bold_eng = _mon_run_cpp(be, [Bold(period=_MON_BOLD_PERIOD)], _MON_BOLD_ISTEP, repeat=2)
    bold_ref = _mon_run_cpp(_mon_cpp_reference(), [Bold(period=_MON_BOLD_PERIOD)], _MON_BOLD_ISTEP, repeat=2)
    _mon_assert_close("reused identical Bold stock", bold_eng, bold_ref)



# ===========================================================================
# Public native regional EEG/MEG/iEEG projections
# ===========================================================================


_PROJ_DT = 0.125


_PROJ_INITIAL = np.array([[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]])[..., None]


_PROJ_SLOPE = np.array([[0.0, 1.0, -0.5], [0.5, -0.25, 2.0]])[..., None]


_PROJ_GAIN = np.array([[1., -0.5, 2.], [-2., 0.25, 0.5], [0.5, 0., -1.], [2., 1., 0.25]])


def _proj_subnet(name="regions", *, stochastic=False, indices=(0, 1, 2), voi_order=("W", "V")):
    params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
    params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=_PROJ_SLOPE[0, :, 0], a=_PROJ_SLOPE[1, :, 0])
    model = models.Generic2dOscillator(
        variables_of_interest=voi_order, **{key: np.array(v) for key, v in params.items()},
    )
    scheme = (integrators.EulerStochastic(dt=_PROJ_DT, noise=noise.Additive(nsig=np.zeros(2)))
              if stochastic else integrators.EulerDeterministic(dt=_PROJ_DT))
    return Subnetwork(name=name, nnodes=3, model=model, scheme=scheme,
                      node_indices=None if indices is None else np.array(indices, dtype=np.int64))


def _proj_network(**opts):
    return NetworkSet(subnets=[_proj_subnet(**opts)]).configure()


def _proj_projection(period=4, modality=monitors.EEG, reference=None):
    sensor_class = {monitors.EEG: SensorsEEG, monitors.MEG: SensorsMEG, monitors.iEEG: SensorsInternal}
    sensors = sensor_class[modality](labels=np.array(["z", "b", "a", "c"]),
                                     locations=np.zeros((4, 3)),
                                     usable=np.array([True, True, False, True]))
    mon = modality(period=period * _PROJ_DT, sensors=sensors, obsnoise=None,
                   variables_of_interest=np.array([1, 0]))
    mon.gain = _PROJ_GAIN.copy()
    if modality == monitors.EEG:
        mon.reference = reference
        # This is not the effective reference for any of the requested tests.
        mon._ref_vec = np.array([1., 0., 0., 0.])
        mon._ref_vec_mask = np.ones(4, dtype=bool)
    return mon


def _proj_post_step(steps):
    return _PROJ_INITIAL + np.asarray(steps)[:, None, None, None] * _PROJ_DT * _PROJ_SLOPE


def _proj_oracle(period, nstep, reference=None):
    ends = np.arange(period, nstep + 1, period)
    means = _proj_post_step(np.arange(1, len(ends) * period + 1)).reshape(-1, period, 2, 3, 1).mean(axis=1)
    # The model observes W,V; the monitor selects rows 1,0 (V,W).
    projected = np.einsum("tvrm,sr->tvsm", means, _PROJ_GAIN)
    projected[:, :, 2] = 0.0
    if reference == "average":
        projected -= projected.sum(axis=2, keepdims=True) / 4
    elif reference == "b":
        projected -= projected[:, :, 1:2].copy()
    # A named but unusable channel ("a") contributes zero, not another row.
    return (ends - period / 2) * _PROJ_DT, projected


def _proj_assert_stream(actual, expected):
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1].shape == expected[1].shape
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-6, rtol=0)


def _proj_trace(cpp, monkeypatch, *, data_offset=0):
    orig_plan = cpp.CompiledCppSim._plan_run
    orig_run = cpp.CompiledCppSim._run_ir_runner
    events = []
    last_plan = []

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        last_plan.append(plan_info)
        events.append(("plan", plan_info))
        return plan_info

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        events.append(("run", int(nstep)))
        streams = list(orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs))
        plan_info = last_plan[-1]
        global_streams = []
        for mi, (mode, payload) in sorted(plan_info["global_dispatch"].items()):
            if mode == "single":
                ts, data = streams[payload]
                global_streams.append((np.asarray(ts).copy(), np.asarray(data).copy()))
                if data_offset:
                    streams[payload] = (ts, np.asarray(data) + data_offset)
        events.append(("drain", global_streams))
        return streams

    monkeypatch.setattr(cpp.CompiledCppSim, "_plan_run", spy_plan)
    monkeypatch.setattr(cpp.CompiledCppSim, "_run_ir_runner", spy_run)
    return events


@pytest.mark.parametrize("period", [1, 3, 4])
@pytest.mark.parametrize("modality,reference", [
    (monitors.EEG, None), (monitors.EEG, "b"), (monitors.EEG, "average"), (monitors.EEG, "a"),
    (monitors.MEG, None), (monitors.iEEG, None),
])
def test_mosaic_projection_consumes_native_complete_windows(cpp, monkeypatch, period, modality, reference):
    ir = cpp._cpp.ir
    events = _proj_trace(cpp, monkeypatch, data_offset=8)
    nstep = 2 * period + 1
    mon = _proj_projection(period, modality, reference)
    sim = Simulator(nets=_proj_network(), backend="cpp", monitors=[mon], simulation_length=nstep * _PROJ_DT)
    assert np.array_equal(mon.voi, np.array([1, 0]))
    mon.voi = slice(None)  # lowering must still use the ordered variables_of_interest instead
    [public] = sim.run(initial_conditions=[_PROJ_INITIAL])
    assert [name for name, _ in events] == ["plan", "run", "drain"]
    [spec] = events[0][1]["ir_specs"]
    expected_kind = {
        monitors.EEG: ir.MonitorKind.EEG,
        monitors.MEG: ir.MonitorKind.MEG,
        monitors.iEEG: ir.MonitorKind.iEEG,
    }[modality]
    assert spec.kind == expected_kind and spec.scope == ir.MonitorScope.Global
    assert spec.sample_mode == ir.SampleMode.WindowAverage
    assert list(spec.voi_indices) == [1, 0] and spec.period == pytest.approx(period * _PROJ_DT)
    [native] = events[-1][1]
    expected_t, expected_x = _proj_oracle(period, nstep, reference)
    _proj_assert_stream(native, (expected_t, expected_x))
    _proj_assert_stream(public, (expected_t, expected_x + 8))


@pytest.mark.parametrize("chunk", [1, 3, 8])
def test_projection_chunks_and_numpy_drains_preserve_windows_and_drop_tail(cpp, monkeypatch, chunk):
    events = _proj_trace(cpp, monkeypatch)
    [[stream]] = cpp.CppBackend().run_network(
        _proj_network(stochastic=True), 9, chunk_size=chunk,
        monitors=[_proj_projection()], initial_states=[_PROJ_INITIAL],
    )
    assert [kind for kind, _ in events] == ["plan", "run", "drain"]
    assert events[1][1] == 9
    assert len(events[-1][1][0][0]) == 2
    _proj_assert_stream(stream, _proj_oracle(4, 9))


def test_projection_with_raw_and_implicit_local_node_order(cpp, monkeypatch):
    ir = cpp._cpp.ir
    events = _proj_trace(cpp, monkeypatch)
    [raw], [projected] = cpp.CppBackend().run_network(
        _proj_network(indices=None), 9, monitors=[monitors.Raw(), _proj_projection()], initial_states=[_PROJ_INITIAL],
    )
    steps = np.arange(1, 10)
    _proj_assert_stream(raw, (steps * _PROJ_DT, _proj_post_step(steps)[:, [1, 0]]))
    _proj_assert_stream(projected, _proj_oracle(4, 9))
    plan_info = events[0][1]
    mode, sidx = plan_info["global_dispatch"][1]
    assert mode == "single" and plan_info["ir_specs"][sidx].kind == ir.MonitorKind.EEG


def test_projection_accepts_explicit_regional_gain_after_file_read_without_sensor_metadata(cpp):
    file_gain = ProjectionSurfaceEEG(projection_data=2 * _PROJ_GAIN)
    mon = monitors.EEG(period=_PROJ_DT, obsnoise=None, projection=file_gain)
    assert mon.gain is file_gain.projection_data
    mon.gain = _PROJ_GAIN.copy()
    [[stream]] = cpp.CppBackend().run_network(
        _proj_network(), 1, monitors=[mon], initial_states=[_PROJ_INITIAL],
    )
    expected = np.einsum("tvrm,sr->tvsm", _proj_post_step([1])[:, [1, 0]], _PROJ_GAIN)
    _proj_assert_stream(stream, ([_PROJ_DT / 2], expected))


def test_projection_rejects_default_observation_noise_before_native_step(cpp, monkeypatch):
    events = _proj_trace(cpp, monkeypatch)
    mon = monitors.MEG(period=_PROJ_DT)
    mon.gain = _PROJ_GAIN.copy()
    with pytest.raises(NotImplementedError, match="obsnoise=None"):
        cpp.CppBackend().run_network(_proj_network(), 1, monitors=[mon])
    assert events == []


def test_projection_resume_with_open_window_and_no_legacy_sidecar(cpp):
    be, net = cpp.CppBackend(), _proj_network()
    mon = _proj_projection(reference="average")
    compiled = be.compile(net)
    [[part]], snapshot = compiled.run(
        5, chunk_size=3, monitors=[mon], initial_states=[_PROJ_INITIAL], return_snapshot=True,
    )
    assert snapshot["step"] == 5
    assert isinstance(snapshot["ir_checkpoint"], bytes) and len(snapshot["ir_checkpoint"]) > 0
    assert snapshot["monitor_sig"]["has_strict_global"] is True
    assert compiled._last_runner.export_monitor_projection_state(0).accum_count == 1
    assert "bw_projection_identities" not in snapshot
    [[tail]] = be.compile(net).resume(snapshot, 4, chunk_size=8, monitors=[mon])
    _proj_assert_stream(tuple(np.concatenate(items) for items in zip(part, tail)), _proj_oracle(4, 9, "average"))

    # Omitting monitors deliberately requests neural state only.
    [(times, data, _)] = be.compile(net).resume(snapshot, 4, chunk_size=1)
    steps = np.arange(6, 10)
    _proj_assert_stream((times, data), (steps * _PROJ_DT, _proj_post_step(steps)[:, [1, 0]]))


@pytest.mark.parametrize("change", ["gain", "reference", "period", "voi", "source", "corrupt_ckpt",
                                    "wrong_plan", "missing_companion", "missing_projection"])
def test_projection_resume_rejects_incompatible_requested_set(cpp, monkeypatch, change):
    events = _proj_trace(cpp, monkeypatch)
    be, net, mon = cpp.CppBackend(), _proj_network(), _proj_projection(reference="b")
    mons = [mon, monitors.GlobalAverage(period=6 * _PROJ_DT)]
    _, snapshot = be.compile(net).run(5, monitors=mons, initial_states=[_PROJ_INITIAL], return_snapshot=True)
    events.clear()
    if change == "gain":
        mon.gain[0, 0] += 1
    elif change == "reference":
        mon.reference = "average"
    elif change == "period":
        mon.period += _PROJ_DT
    elif change == "voi":
        mon.variables_of_interest = np.array([0, 1])
    elif change == "source":
        net = _proj_network(voi_order=("V", "W"))
    elif change == "corrupt_ckpt":
        snapshot["ir_checkpoint"] = snapshot["ir_checkpoint"][:-8]
    elif change == "wrong_plan":
        _, other = be.compile(net).run(5, monitors=[monitors.Raw()], initial_states=[_PROJ_INITIAL], return_snapshot=True)
        snapshot["ir_checkpoint"] = other["ir_checkpoint"]
        events.clear()
    elif change == "missing_companion":
        mons.pop()
    else:
        mons.pop(0)
    with pytest.raises(ValueError, match="snapshot"):
        be.compile(net).resume(snapshot, 4, monitors=mons)
    assert all(kind != "run" for kind, _ in events)


@pytest.mark.parametrize("preparation", ["unread", "read", "copied", "classic-unmapped", "classic-mapped"])
def test_projection_rejects_same_shape_file_gain_before_native_step(cpp, monkeypatch, preparation):
    file_gain = ProjectionSurfaceEEG(projection_data=_PROJ_GAIN.copy())
    sensors = SensorsEEG(labels=np.array(["z", "b", "a", "c"]), locations=np.zeros((4, 3)))
    mon = monitors.EEG(period=4 * _PROJ_DT, obsnoise=None, projection=file_gain, sensors=sensors)
    if preparation != "unread":
        assert mon.gain is file_gain.projection_data
        np.testing.assert_array_equal(mon.gain, _PROJ_GAIN)
    if preparation == "copied":
        mon = copy(mon)
        assert mon.gain is file_gain.projection_data
    if preparation.startswith("classic-"):
        # The classic simulator either retains the same-shape file data or
        # reduces it using its own connectivity's region mapping.
        mapping = [2, 0, 1] if preparation == "classic-mapped" else [0, 1, 2, 0]
        mon.region_mapping = RegionMapping(array_data=np.array(mapping))
        conn = Connectivity(weights=np.zeros((3, 3)), tract_lengths=np.zeros((3, 3)),
                            centres=np.eye(3), orientations=np.eye(3),
                            cortical=np.ones(3, dtype=bool), region_labels=np.array(["a", "b", "c"]))
        subnet = _proj_subnet()
        ClassicSimulator(connectivity=conn, model=subnet.model, integrator=subnet.scheme,
                         initial_conditions=_PROJ_INITIAL[None, ...].copy(), monitors=[mon]).configure()
        expected = _PROJ_GAIN[:, [1, 2, 0]] if preparation == "classic-mapped" else _PROJ_GAIN
        np.testing.assert_array_equal(mon.gain, expected)

    events = _proj_trace(cpp, monkeypatch)
    sim = Simulator(nets=_proj_network(), backend="cpp", monitors=[mon], simulation_length=5 * _PROJ_DT)
    with pytest.raises(ValueError, match="preconfigured sensor-by-local-region gain"):
        sim.run(initial_conditions=[_PROJ_INITIAL])
    assert events == []


@pytest.mark.parametrize("changes,message", [
    ({"obsnoise": noise.Additive(nsig=np.zeros(1))}, "obsnoise=None"),
    ({"gain": None}, "preconfigured"), ({"gain": np.zeros(3)}, "preconfigured"),
    ({"gain": np.zeros((0, 3))}, "preconfigured"), ({"gain": np.ones((4, 2))}, "preconfigured"),
    ({"gain": np.full((4, 3), np.nan)}, "preconfigured"), ({"gain": np.full((4, 3), 1e50)}, "preconfigured"),
    ({"gain": np.full((4, 3), 1j)}, "preconfigured"),
    ({"variables_of_interest": np.array([2**32], dtype=np.int64)}, "observed VOI"),
    ({"variables_of_interest": np.array([-1])}, "observed VOI"),
    ({"variables_of_interest": np.array([[1]])}, "observed VOI"),
    ({"reference": "missing"}, "must name one sensor"),
    ({"reference": "b", "sensors": None}, "ordered sensor labels"),
    ({"sensors": SensorsEEG(labels=np.array(["z"]))}, "labels must align"),
    ({"sensors": SensorsEEG(labels=np.array(["z", "b", "a", "c"]), usable=np.ones(2, dtype=bool))},
     "mask must align"),
])
def test_projection_rejects_invalid_effective_operator_before_native_step(cpp, monkeypatch, changes, message):
    events = _proj_trace(cpp, monkeypatch)
    mon = _proj_projection()
    # A file matrix of the same shape does not make it a prepared regional gain.
    mon.projection = ProjectionSurfaceEEG(projection_data=_PROJ_GAIN.copy())
    if "sensors" in changes and changes["sensors"] is None:
        del mon.__dict__["sensors"]
    for name, value in changes.items():
        if name != "sensors" or value is not None:
            setattr(mon, name, value)
    with pytest.raises((ValueError, NotImplementedError), match=message):
        cpp.CppBackend().run_network(_proj_network(), 5, monitors=[mon], initial_states=[_PROJ_INITIAL])
    assert events == []


@pytest.mark.parametrize("layout,message", [
    ("host", "native monitor collection"), ("compiled_width", "width 1"), ("requested_width", "width 1"),
    ("multiple_subnets", "one regional subnetwork"), ("permutation", "identity node_indices"),
    ("fractional_period", "commensurate"), ("recorder", "local or Recorder"),
    ("local_monitor", "local or Recorder"), ("local_recorder", "local or Recorder"),
    ("sweep", "Unsupported sweep monitor"), ("legacy_sweep", "not supported in sweeps"),
    ("legacy_sweep_key", "not supported in sweeps"), ("legacy_sweep_name", "not supported in sweeps"),
])
def test_projection_rejects_out_of_profile_requests_before_native_step(cpp, monkeypatch, layout, message):
    events = _proj_trace(cpp, monkeypatch)
    be, net, mon = cpp.CppBackend(), _proj_network(), _proj_projection()
    with pytest.raises((ValueError, NotImplementedError), match=message):
        if layout == "sweep":
            be.sweep(net, {}, monitor="eeg")
        elif layout == "legacy_sweep":
            be.run_sweep(net, np.zeros(1), monitors=[mon])
        elif layout == "legacy_sweep_key":
            be.run_sweep(net, np.zeros(1), eeg=True)
        elif layout == "legacy_sweep_name":
            be.run_sweep(net, np.zeros(1), monitor="iEEG")
        elif layout == "compiled_width":
            be.compile(net, width=4).run(5, monitors=[mon])
        elif layout == "recorder":
            sn = _proj_subnet()
            sn.monitors = [Recorder(monitor=mon)]
            Simulator(nets=NetworkSet(subnets=[sn]), backend="cpp")
        elif layout in ("local_monitor", "local_recorder"):
            local = mon if layout == "local_monitor" else Recorder(monitor=mon)
            be.run_network(net, 5, subnet_monitors={"regions": [local]})
        else:
            if layout == "host":
                be.enable_kernel_monitors = False
            elif layout == "multiple_subnets":
                net = NetworkSet(subnets=[_proj_subnet(), _proj_subnet("other", indices=(3, 4, 5))]).configure()
            elif layout == "permutation":
                net = _proj_network(indices=(2, 0, 1))
            elif layout == "fractional_period":
                mon.period = 3.5 * _PROJ_DT
            opts = {"width": 4} if layout == "requested_width" else {}
            be.run_network(net, 5, monitors=[mon], **opts)
    assert events == []



# ===========================================================================
# Public native regional complete-window policy
# ===========================================================================


_PUBWIN_DT = 0.125


_PUBWIN_INITIAL = np.array([[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]])[..., None]


_PUBWIN_SLOPE = np.array([1.0, -0.5])[:, None, None]


_PUBWIN_SPATIAL = np.array([[0.75, 0.0, 0.25], [0.0, 1.0, 0.0]])


_PUBWIN_KINDS = ("TemporalAverage", "GlobalAverage", "SpatialAverage")


_PUBWIN_NOISE_SEED = 127


_PUBWIN_NSIG = np.array([0.02, 0.03])


def _pubwin_network(dt=_PUBWIN_DT, stochastic=False):
    params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), 0.0)
    params.update(d=1.0, tau=1.0, gamma=1.0, I=1.0, a=-0.5)
    model = models.Generic2dOscillator(
        variables_of_interest=("V", "W"),
        **{k: np.array([v]) for k, v in params.items()},
    )
    scheme = (
        integrators.HeunStochastic(dt=dt, noise=noise.Additive(nsig=_PUBWIN_NSIG, noise_seed=_PUBWIN_NOISE_SEED))
        if stochastic else integrators.HeunDeterministic(dt=dt)
    )
    return NetworkSet(subnets=[Subnetwork(
        name="regional_input", model=model, scheme=scheme, nnodes=3,
        node_indices=np.array([2, 0, 1]),
    )]).configure()


def _pubwin_monitor(kind, period=4 * _PUBWIN_DT):
    mon = getattr(monitors, kind)(period=period, variables_of_interest=np.array([1, 0]))
    if kind == "SpatialAverage":
        mon.spatial_mean = _PUBWIN_SPATIAL.copy()
    return mon


def _pubwin_trajectory(nstep, dt=_PUBWIN_DT):
    return _PUBWIN_INITIAL + np.arange(1, nstep + 1)[:, None, None, None] * dt * _PUBWIN_SLOPE


def _pubwin_oracle(kind, states, window):
    complete = len(states) // window
    values = states[:complete * window].reshape(complete, window, *_PUBWIN_INITIAL.shape).mean(axis=1)
    values = values[:, [1, 0]]
    if kind == "GlobalAverage":
        return values.mean(axis=2, keepdims=True)
    if kind == "SpatialAverage":
        return np.einsum("an,tvnm->tvam", _PUBWIN_SPATIAL, values)
    return values


def _pubwin_assert_values(data, expected):
    assert data.shape == expected.shape
    np.testing.assert_allclose(data, expected, atol=1e-6, rtol=0)


def _pubwin_trace_native_sim(backend, monkeypatch, *, add_to_values=0):
    orig_plan = backend.CompiledCppSim._plan_run
    orig_run = backend.CompiledCppSim._run_ir_runner
    runs, drains, plans = [], [], []

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        plans.append(plan_info)
        return plan_info

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        runs.append(int(nstep))
        streams = list(orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs))
        plan_info = plans[-1]
        global_streams = []
        for mi, (mode, payload) in sorted(plan_info["global_dispatch"].items()):
            if mode == "single":
                ts, data = streams[payload]
                global_streams.append((np.asarray(ts).copy(), np.asarray(data).copy()))
                if add_to_values:
                    streams[payload] = (ts, np.asarray(data) + add_to_values)
        drains.append(global_streams)
        return streams

    monkeypatch.setattr(backend.CompiledCppSim, "_plan_run", spy_plan)
    monkeypatch.setattr(backend.CompiledCppSim, "_run_ir_runner", spy_run)
    return runs, drains


def test_mosaic_simulator_returns_native_global_stream_and_point_companions(backend, monkeypatch):
    runs, drains = _pubwin_trace_native_sim(backend, monkeypatch, add_to_values=16)
    kinds = ("SpatialAverage", "TemporalAverage", "GlobalAverage")
    sim = Simulator(nets=_pubwin_network(), backend="cpp", simulation_length=9 * _PUBWIN_DT, monitors=[
        _pubwin_monitor(kinds[0]), monitors.RawVoi(variables_of_interest=np.array([1])),
        _pubwin_monitor(kinds[1]), monitors.SubSample(period=3 * _PUBWIN_DT), _pubwin_monitor(kinds[2]),
    ])
    sim.configure()
    outputs = sim.run(initial_conditions=[_PUBWIN_INITIAL.copy()])
    states = _pubwin_trajectory(9)
    assert runs == [9] and len(drains) == 1 and len(drains[0]) == 3
    for kind, public, native in zip(kinds, outputs[::2], drains[0]):
        native_t, native_x = native
        np.testing.assert_array_equal(native_t, _PUBWIN_DT * np.array([2, 6]))
        _pubwin_assert_values(native_x, _pubwin_oracle(kind, states, 4))
        np.testing.assert_array_equal(public[0], native_t)
        np.testing.assert_array_equal(public[1], native_x + 16)
    raw_t, raw_x = outputs[1]
    np.testing.assert_array_equal(raw_t, _PUBWIN_DT * np.arange(1, 10))
    _pubwin_assert_values(raw_x, states[:, [1]])
    sub_t, sub_x = outputs[3]
    np.testing.assert_array_equal(sub_t, _PUBWIN_DT * np.array([3, 6, 9]))
    _pubwin_assert_values(sub_x, states[2::3])


@pytest.mark.parametrize("chunk", [None, 1, 3, 9])
@pytest.mark.parametrize("window", [1, 4])
def test_run_network_windows_independent_of_chunks(backend, chunk, window):
    outputs = backend.CppBackend().run_network(
        _pubwin_network(), 10, chunk_size=chunk, initial_states=[_PUBWIN_INITIAL],
        monitors=[_pubwin_monitor(kind, window * _PUBWIN_DT) for kind in _PUBWIN_KINDS],
    )
    for kind, [(times, data)] in zip(_PUBWIN_KINDS, outputs):
        np.testing.assert_array_equal(times, _PUBWIN_DT * (np.arange(window, 11, window) - window / 2))
        _pubwin_assert_values(data, _pubwin_oracle(kind, _pubwin_trajectory(10), window))


@pytest.mark.parametrize("kind", _PUBWIN_KINDS)
def test_regional_complete_window_checks_voi_before_narrowing(backend, kind):
    be, net = backend.CppBackend(), _pubwin_network()
    mon = _pubwin_monitor(kind)
    mon.variables_of_interest = np.array([2**32], dtype=np.int64)
    with pytest.raises(ValueError, match="regional complete windows require valid observed VOI indices"):
        be.run_network(net, 8, monitors=[mon], initial_states=[_PUBWIN_INITIAL])

    mon.variables_of_interest = np.array([1, 0], dtype=np.int64)
    [[(times, data)]] = be.run_network(net, 8, monitors=[mon], initial_states=[_PUBWIN_INITIAL])
    np.testing.assert_array_equal(times, _PUBWIN_DT * np.array([2, 6]))
    _pubwin_assert_values(data, _pubwin_oracle(kind, _pubwin_trajectory(8), 4))


@pytest.mark.parametrize("kind", _PUBWIN_KINDS)
@pytest.mark.parametrize("period", [0.0, 0.4375, 4 * _PUBWIN_DT + 1e-10, np.inf])
def test_run_network_rejects_invalid_window_period(backend, kind, period):
    with pytest.raises(ValueError, match=r"commensurate with source dt.*positive integer"):
        backend.CppBackend().run_network(_pubwin_network(), 8, monitors=[_pubwin_monitor(kind, period)])


@pytest.mark.parametrize("kind, n_space", zip(_PUBWIN_KINDS, (3, 1, 2)))
def test_run_network_accepts_max_window_with_short_default_chunk_run(backend, kind, n_space):
    period = int(np.iinfo(np.int32).max) * _PUBWIN_DT
    [[(times, data)]] = backend.CppBackend().run_network(
        _pubwin_network(), 2, chunk_size=None, initial_states=[_PUBWIN_INITIAL],
        monitors=[_pubwin_monitor(kind, period)],
    )
    assert times.shape == (0,)
    assert data.shape == (0, 2, n_space, 1)


def test_run_network_accepts_decimal_roundoff(backend):
    [[(times, data)]] = backend.CppBackend().run_network(
        _pubwin_network(dt=0.1), 8, chunk_size=5, initial_states=[_PUBWIN_INITIAL],
        monitors=[_pubwin_monitor("TemporalAverage", 0.3)],
    )
    np.testing.assert_allclose(times, [0.15, 0.45], atol=1e-15, rtol=0)
    _pubwin_assert_values(data, _pubwin_oracle("TemporalAverage", _pubwin_trajectory(8, dt=0.1), 3))


@pytest.mark.parametrize("weights", [None, np.ones(3), np.ones((2, 2)), np.full((2, 3), np.nan)])
def test_run_network_requires_preconfigured_spatial_weights(backend, weights):
    mon = _pubwin_monitor("SpatialAverage")
    mon.spatial_mean = weights
    with pytest.raises(ValueError, match="preconfigured spatial_mean"):
        backend.CppBackend().run_network(_pubwin_network(), 8, monitors=[mon])


def test_compiled_run_rejects_host_disabled_native_and_wide_lanes(backend):
    be = backend.CppBackend()
    mon = _pubwin_monitor("TemporalAverage")
    with pytest.raises(NotImplementedError, match="width 1 and one source clock and mode"):
        be.compile(_pubwin_network(), width=4).run(8, monitors=[mon])
    be.enable_kernel_monitors = False
    with pytest.raises(NotImplementedError, match="require native monitor collection"):
        be.run_network(_pubwin_network(), 8, monitors=[mon])


def test_compiled_fresh_run_drops_prior_partial_window(backend):
    compiled = backend.CppBackend().compile(_pubwin_network())
    mons = [_pubwin_monitor(kind) for kind in _PUBWIN_KINDS]
    compiled.run(9, monitors=mons, initial_states=[2 * _PUBWIN_INITIAL])
    for kind, [(times, data)] in zip(_PUBWIN_KINDS, compiled.run(3, monitors=mons, initial_states=[_PUBWIN_INITIAL])):
        assert not times.size
        _pubwin_assert_values(data, _pubwin_oracle(kind, _pubwin_trajectory(3), 4))
    for kind, [(times, data)] in zip(_PUBWIN_KINDS, compiled.run(5, monitors=mons, initial_states=[_PUBWIN_INITIAL])):
        np.testing.assert_array_equal(times, [2 * _PUBWIN_DT])
        _pubwin_assert_values(data, _pubwin_oracle(kind, _pubwin_trajectory(5), 4))


def test_compiled_resume_restores_open_window_at_snapshot_clock(backend):
    be = backend.CppBackend()
    net = _pubwin_network()
    mons = [_pubwin_monitor(kind) for kind in _PUBWIN_KINDS]
    before, snapshot = be.compile(net).run(
        5, chunk_size=3, monitors=mons, initial_states=[_PUBWIN_INITIAL], return_snapshot=True,
    )
    assert snapshot["step"] == 5
    assert isinstance(snapshot["ir_checkpoint"], bytes) and len(snapshot["ir_checkpoint"]) > 0
    assert snapshot["monitor_sig"]["has_strict_global"] is True
    assert snapshot["plan_hash"] == snapshot["monitor_sig"]["plan_hash"]
    after = be.compile(net).resume(snapshot, 6, chunk_size=2, monitors=mons)
    for kind, [(first_t, first_x)], [(last_t, last_x)] in zip(_PUBWIN_KINDS, before, after):
        np.testing.assert_array_equal(first_t, [2 * _PUBWIN_DT])
        np.testing.assert_array_equal(last_t, [6 * _PUBWIN_DT])
        _pubwin_assert_values(np.concatenate([first_x, last_x]), _pubwin_oracle(kind, _pubwin_trajectory(11), 4))


@pytest.mark.parametrize("monitor_kwargs", [{}, {"monitors": []}], ids=["omitted", "empty"])
def test_compiled_resume_continues_neural_state_without_global_monitors(backend, monitor_kwargs):
    be = backend.CppBackend()
    net = _pubwin_network()
    _, snapshot = be.compile(net).run(
        5, monitors=[_pubwin_monitor("TemporalAverage")], initial_states=[_PUBWIN_INITIAL],
        return_snapshot=True,
    )
    assert snapshot["step"] == 5 and snapshot["monitor_sig"]["has_strict_global"] is True
    _, continued = be.compile(net).resume(snapshot, 3, return_snapshot=True, **monitor_kwargs)
    assert continued["step"] == 8
    _pubwin_assert_values(continued["states"][0], _pubwin_trajectory(8)[-1])
    assert continued["monitor_sig"]["has_strict_global"] is False


@pytest.mark.parametrize("missing", ["key", "corrupt", "wrong_plan"])
def test_compiled_resume_requires_staged_monitor_snapshot(backend, missing):
    compiled = backend.CppBackend().compile(_pubwin_network())
    mons = [_pubwin_monitor("TemporalAverage")]
    _, snapshot = compiled.run(3, monitors=mons, return_snapshot=True)
    if missing == "key":
        del snapshot["ir_checkpoint"]
        match = "missing 'ir_checkpoint'"
    elif missing == "corrupt":
        snapshot["ir_checkpoint"] = snapshot["ir_checkpoint"][:-8]
        match = "Corrupted snapshot ir_checkpoint"
    else:
        _, other_snap = compiled.run(3, monitors=[monitors.Raw()], return_snapshot=True)
        snapshot["ir_checkpoint"] = other_snap["ir_checkpoint"]
        match = "do not match snapshot monitor plan"
    with pytest.raises(ValueError, match=match):
        compiled.resume(snapshot, 1, monitors=mons)


def test_compiled_resume_rejects_changed_weights_and_allows_next_fresh_run(backend):
    compiled = backend.CppBackend().compile(_pubwin_network())
    mon = _pubwin_monitor("SpatialAverage")
    _, snapshot = compiled.run(3, monitors=[mon], return_snapshot=True)
    changed = _pubwin_monitor("SpatialAverage")
    changed.spatial_mean[0, [0, 2]] = [0.25, 0.75]  # Same shape and sparsity.
    with pytest.raises(ValueError, match="Incompatible snapshot configuration"):
        compiled.resume(snapshot, 1, monitors=[changed])
    [[(times, data)]] = compiled.run(5, monitors=[mon], initial_states=[_PUBWIN_INITIAL])
    np.testing.assert_array_equal(times, [2 * _PUBWIN_DT])
    _pubwin_assert_values(data, _pubwin_oracle("SpatialAverage", _pubwin_trajectory(5), 4))


def test_numpy_stochastic_run_collects_global_stream_after_every_native_call(backend, monkeypatch):
    runs, drains = _pubwin_trace_native_sim(backend, monkeypatch)
    nstep = 14
    outputs = backend.CppBackend().run_network(
        _pubwin_network(stochastic=True), nstep, chunk_size=3, initial_states=[_PUBWIN_INITIAL],
        monitors=[_pubwin_monitor(kind) for kind in _PUBWIN_KINDS], rng_mode="numpy",
    )
    assert runs == [nstep] and len(drains) == 1
    draws = np.random.RandomState(_PUBWIN_NOISE_SEED).randn(nstep, *_PUBWIN_INITIAL.shape)
    states = _pubwin_trajectory(nstep) + np.cumsum(draws * np.sqrt(2 * _PUBWIN_DT * _PUBWIN_NSIG)[None, :, None, None], axis=0)
    for kind, [(times, data)], native in zip(_PUBWIN_KINDS, outputs, drains[0]):
        assert len(native[0]) == 3
        np.testing.assert_array_equal(times, [2 * _PUBWIN_DT, 6 * _PUBWIN_DT, 10 * _PUBWIN_DT])
        _pubwin_assert_values(data, _pubwin_oracle(kind, states, 4))
        np.testing.assert_array_equal(times, native[0])
        np.testing.assert_array_equal(data, native[1])



# ===========================================================================
# Global co-clock and mixed-rate gathered complete windows
# ===========================================================================


_COCLOCK_DT = 0.125


_COCLOCK_NODE_INDICES = ((3, 0), (4, 1, 2))


_COCLOCK_CANONICAL = [1, 3, 4, 0, 2]  # global order indexing the concatenated local rows


_COCLOCK_INITIAL = tuple(np.asarray(x, dtype=float)[..., None] for x in (
    [[2, 10], [-3, 5]], [[21, -12, 4], [8, -9, 17]],
))


_COCLOCK_SLOPE = tuple(np.asarray(x, dtype=float)[..., None] for x in (
    [[0.5, -2], [1, 4]], [[-5, 0.25, 3], [2, -1, 0.5]],
))


_COCLOCK_WEIGHTS = np.array([[0.5, 0, 0.125, 0.25, 0.125], [0, 0.5, 0, 0, 0.5]])


def _coclock_network(*, stochastic=False, maps=_COCLOCK_NODE_INDICES, cadence=(1, 1),
             observed=(("W", "V"), ("W", "V")), names=("small", "large"), dt0=_COCLOCK_DT):
    sources = []
    for i, (indices, k, terms, name) in enumerate(zip(maps, cadence, observed, names)):
        # With all nonlinear/linear coefficients zero, V'=I and W'=a.
        params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
        params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=_COCLOCK_SLOPE[i][0, :, 0], a=_COCLOCK_SLOPE[i][1, :, 0])
        model = models.Generic2dOscillator(variables_of_interest=terms,
                                          **{key: np.array(value) for key, value in params.items()})
        dt = k * dt0
        scheme = (integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.zeros(2)))
                  if stochastic else integrators.EulerDeterministic(dt=dt))
        sources.append(Subnetwork(name=name, nnodes=_COCLOCK_INITIAL[i].shape[1], model=model, scheme=scheme,
                                  node_indices=None if indices is None else np.asarray(indices)))
    return NetworkSet(subnets=sources).configure()


def _coclock_windows(period=4 * _COCLOCK_DT):
    result = [kind(period=period, variables_of_interest=np.array([1, 0]))
              for kind in (monitors.TemporalAverage, monitors.GlobalAverage, monitors.SpatialAverage)]
    result[-1].spatial_mean = _COCLOCK_WEIGHTS.copy()
    return result


def _coclock_post_update(i, steps):
    return _COCLOCK_INITIAL[i] + np.asarray(steps)[..., None, None, None] * _COCLOCK_DT * _COCLOCK_SLOPE[i]


def _coclock_regional(steps):
    return np.concatenate([_coclock_post_update(i, steps) for i in range(2)], axis=-2)[..., _COCLOCK_CANONICAL, :]


def _coclock_oracle(stop, *, start=0, m=4, weights=_COCLOCK_WEIGHTS):
    closes = np.arange(start // m + 1, stop // m + 1) * m
    times = (closes - m / 2) * _COCLOCK_DT
    means = _coclock_regional(closes[:, None] - np.arange(m)).mean(axis=1)
    return [(times, means), (times, means.mean(axis=2, keepdims=True)),
            (times, np.einsum("an,tvnm->tvam", weights, means))]


def _coclock_assert_streams(actual, expected, *, atol=2e-6):
    assert len(actual) == len(expected)
    for (times, data), (ref_times, ref_data) in zip(actual, expected):
        np.testing.assert_array_equal(times, ref_times)
        assert data.shape == ref_data.shape
        np.testing.assert_allclose(data, ref_data, rtol=0, atol=atol)


def _coclock_unpack_global(streams):
    return [stream for (stream,) in streams]


@pytest.mark.parametrize("cadence", [(1, 1), (1, 3)], ids=["co-clock", "mixed-rate"])
@pytest.mark.parametrize("stochastic", [False, True], ids=["one-native-call", "numpy-native"])
def test_gathered_global_windows_chunking_and_no_tail(cpp, monkeypatch, stochastic, cadence):
    orig_plan = cpp.CompiledCppSim._plan_run
    orig_run = cpp.CompiledCppSim._run_ir_runner
    calls, plans = [], []

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        plans.append(plan_info)
        return plan_info

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        calls.append(int(nstep))
        plan_info = plans[-1]
        assert not plan_info["need_raw"] and not plan_info["need_ctavg"]
        assert plan_info["py_global_indices"] == set()
        return orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs)

    monkeypatch.setattr(cpp.CompiledCppSim, "_plan_run", spy_plan)
    monkeypatch.setattr(cpp.CompiledCppSim, "_run_ir_runner", spy_run)
    compiled = cpp.CppBackend().compile(_coclock_network(stochastic=stochastic, cadence=cadence))
    actual, checkpoint = compiled.run(11, chunk_size=7, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL,
                                      return_snapshot=True)
    assert calls == [11]
    expected = _coclock_oracle(11) if cadence == (1, 1) else _coclock_mixed_rate_oracle(11)
    _coclock_assert_streams(_coclock_unpack_global(actual), expected)
    assert checkpoint["step"] == 11
    assert checkpoint["monitor_sig"]["has_strict_global"] is True
    assert [compiled._last_runner.export_monitor_window_state(mi).accum_count for mi in range(3)] == [3] * 3


def test_coclock_global_windows_release_at_boundaries_not_midpoints(cpp):
    compiled = cpp.CppBackend().compile(_coclock_network())
    first = compiled.run(1, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL)
    _coclock_assert_streams(_coclock_unpack_global(first), _coclock_oracle(1))  # includes shaped empty data
    runner = compiled._last_runner
    releases = []
    for tick in range(2, 12):
        outputs = runner.run(1)
        _coclock_assert_streams(outputs, _coclock_oracle(tick, start=tick - 1))
        if outputs[0][0].size:
            releases.append(tick)
    assert releases == [4, 8]
    assert [runner.export_monitor_window_state(mi).accum_count for mi in range(3)] == [3] * 3


def test_coclock_global_windows_public_points_and_local_recorder(cpp):
    net = _coclock_network()
    net.subnets[0].add_monitor(monitors.TemporalAverage(period=3 * _COCLOCK_DT))
    public = Simulator(nets=net, backend="cpp", simulation_length=11 * _COCLOCK_DT,
                       monitors=_coclock_windows() + [monitors.Raw(), monitors.SubSample(period=4 * _COCLOCK_DT)])
    public.configure()
    output = public.run(initial_conditions=_COCLOCK_INITIAL)
    steps = np.arange(1, 12)
    _coclock_assert_streams(output, _coclock_oracle(11) + [(steps * _COCLOCK_DT, _coclock_regional(steps)[:, [1, 0]]),
                                          (steps[3::4] * _COCLOCK_DT, _coclock_regional(steps[3::4])[:, [1, 0]])])
    recorder = net.subnets[0].monitors[0]
    close = np.array([3, 6, 9])
    local = _coclock_post_update(0, close[:, None] - np.arange(3)).mean(axis=1)[:, [1, 0]]
    _coclock_assert_streams([recorder.to_arrays()], [((close - 1.5) * _COCLOCK_DT, local)])


def test_coclock_global_windows_checked_resume_and_fresh_reset(cpp):
    be = cpp.CppBackend()
    compiled = be.compile(_coclock_network())
    first, snapshot = compiled.run(7, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    _coclock_assert_streams(_coclock_unpack_global(first), _coclock_oracle(7))
    assert snapshot["step"] == 7
    assert snapshot["monitor_sig"]["has_strict_global"] is True
    assert [compiled._last_runner.export_monitor_window_state(mi).accum_count for mi in range(3)] == [3] * 3

    last = be.compile(_coclock_network()).resume(snapshot, 4, monitors=_coclock_windows())
    _coclock_assert_streams(_coclock_unpack_global(last), _coclock_oracle(11, start=7))
    _, neural = be.compile(_coclock_network()).resume(snapshot, 4, return_snapshot=True)
    assert neural["step"] == 11 and neural["monitor_sig"]["has_strict_global"] is False
    for i, state in enumerate(neural["states"]):
        np.testing.assert_allclose(state, _coclock_post_update(i, 11), rtol=0, atol=1e-6)

    changed = _coclock_windows(period=_COCLOCK_DT)
    changed[-1].spatial_mean = _COCLOCK_WEIGHTS[:, ::-1].copy()
    fresh = compiled.run(5, monitors=changed, initial_states=_COCLOCK_INITIAL)
    _coclock_assert_streams(_coclock_unpack_global(fresh), _coclock_oracle(5, m=1, weights=changed[-1].spatial_mean))


_COCLOCK_PROJECTION_GAIN = np.array([[0.25, 0, -0.5, 0.125, 0.25], [0, -0.5, 0, 0.5, 0.25]])


_COCLOCK_PROJECTION_REF = np.array([0.25, 0.75])


def _coclock_mixed_windows():
    projection = monitors.Projection(period=4 * _COCLOCK_DT, variables_of_interest=np.array([1, 0]),
                                     obsnoise=None)
    projection.gain = _COCLOCK_PROJECTION_GAIN.copy()
    projection._ref_vec = _COCLOCK_PROJECTION_REF.copy()
    return [_coclock_windows()[0], projection]


def _coclock_mixed_oracle(stop, *, start=0, gain=_COCLOCK_PROJECTION_GAIN):
    closes = np.arange(start // 4 + 1, stop // 4 + 1) * 4
    means = _coclock_regional(closes[:, None] - np.arange(4)).mean(axis=1)
    projected = np.einsum("an,tvnm->tvam", gain, means)
    projected -= np.einsum("a,tvam->tvm", _COCLOCK_PROJECTION_REF, projected)[:, :, None, :]
    # Generic Projection retains the legacy mean-of-post-step timestamp.
    return [((closes - 2) * _COCLOCK_DT, means), ((closes - 1.5) * _COCLOCK_DT, projected)]


def test_coclock_global_projection_rearms_changed_gain_and_resumes_open_window(cpp):
    ir = cpp._cpp.ir
    be = cpp.CppBackend()
    compiled, requested = be.compile(_coclock_network()), _coclock_mixed_windows()
    first, snapshot = compiled.run(7, monitors=requested, initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    _coclock_assert_streams(_coclock_unpack_global(first), _coclock_mixed_oracle(7))
    runner = compiled._last_runner
    assert runner.export_monitor_window_state(0).accum_count == 3
    assert runner.export_monitor_projection_state(1).accum_count == 3
    assert set(snapshot["coclock_projection_identities"]) == {1}
    assert "bw_projection_identities" not in snapshot

    # Transactional checkpoint validation on the live IrRunner: rejected restores
    # (corrupt bytes or mismatched plan_hash) leave runner state untouched.
    before_bytes = bytes(runner.snapshot().to_bytes())
    with pytest.raises((ValueError, RuntimeError)):
        ir.IrCheckpoint.from_bytes(before_bytes[:-8])
    _, other_snap = be.compile(_coclock_network()).run(
        7, monitors=[requested[0]], initial_states=_COCLOCK_INITIAL, return_snapshot=True,
    )
    with pytest.raises((ValueError, RuntimeError)):
        runner.restore(ir.IrCheckpoint.from_bytes(other_snap["ir_checkpoint"]))
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    assert runner.t_abs == 7

    requested[1].gain *= -2
    fresh = compiled.run(11, monitors=requested, initial_states=_COCLOCK_INITIAL)
    _coclock_assert_streams(_coclock_unpack_global(fresh), _coclock_mixed_oracle(11, gain=-2 * _COCLOCK_PROJECTION_GAIN))
    for target in (be.compile(_coclock_network()), compiled):
        continued = target.resume(snapshot, 4, monitors=_coclock_mixed_windows())
        _coclock_assert_streams(_coclock_unpack_global(continued), _coclock_mixed_oracle(11, start=7))

    _, neural = compiled.resume(snapshot, 4, return_snapshot=True)
    assert neural["step"] == 11 and neural["monitor_sig"]["has_strict_global"] is False
    assert "coclock_projection_identities" not in neural
    for i, state in enumerate(neural["states"]):
        np.testing.assert_allclose(state, _coclock_post_update(i, 11), rtol=0, atol=1e-6)


@pytest.mark.parametrize("resuming", [False, True], ids=["fresh", "resume"])
def test_coclock_global_projection_companion_rejects_observation_noise(cpp, resuming):
    be, net = cpp.CppBackend(), _coclock_network()
    requested = _coclock_mixed_windows()
    if resuming:
        _, snapshot = be.compile(net).run(7, monitors=requested, initial_states=_COCLOCK_INITIAL,
                                          return_snapshot=True)
    requested[1].obsnoise = noise.Additive(nsig=np.array([0.25]))
    target = be.compile(net)
    with pytest.raises(NotImplementedError, match="Projection companions require obsnoise=None"):
        if resuming:
            target.resume(snapshot, 4, monitors=requested)
        else:
            target.run(11, monitors=requested, initial_states=_COCLOCK_INITIAL)
    assert target._last_runner is None


@pytest.mark.parametrize("change", ["gain", "reference", "period", "voi-order", "missing-sidecar", "mapping"])
def test_coclock_global_projection_rejects_changed_requested_resume(cpp, change):
    be = cpp.CppBackend()
    _, snapshot = be.compile(_coclock_network()).run(7, monitors=_coclock_mixed_windows(),
                                             initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    requested = _coclock_mixed_windows()
    projection = requested[1]
    net = _coclock_network()
    if change == "gain":
        projection.gain[0, 0] += 0.5
    elif change == "reference":
        projection._ref_vec[:] = [0.75, 0.25]
    elif change == "period":
        projection.period = 3 * _COCLOCK_DT
    elif change == "voi-order":
        projection.variables_of_interest = np.array([0, 1])
    elif change == "missing-sidecar":
        snapshot.pop("coclock_projection_identities")
    elif change == "mapping":
        net = _coclock_network(maps=((0, 3), _COCLOCK_NODE_INDICES[1]))

    target = be.compile(net)
    message = (
        "Incompatible snapshot"
        if change == "mapping"
        else "co-clock global complete windows resume requires matching Projection"
    )
    with pytest.raises(ValueError, match=message):
        target.resume(snapshot, 4, monitors=requested)
    assert target._last_runner is None


@pytest.mark.parametrize("change", ["mapping", "source-name", "source-order", "observed-order",
                                    "missing-mapping", "operator", "voi", "period", "missing-request", "point-only"])
def test_coclock_global_windows_reject_changed_requested_resume(cpp, change):
    be = cpp.CppBackend()
    _, snapshot = be.compile(_coclock_network()).run(7, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    target, requested = _coclock_network(), _coclock_windows()
    if change == "mapping":
        target = _coclock_network(maps=((0, 3), _COCLOCK_NODE_INDICES[1]))
    elif change == "source-name":
        target = _coclock_network(names=("other", "large"))
    elif change == "source-order":
        target = NetworkSet(subnets=target.subnets[::-1]).configure()
    elif change == "observed-order":
        target = _coclock_network(observed=(("V", "W"), ("V", "W")))
    elif change == "missing-mapping":
        target = _coclock_network(maps=(None, None))
    elif change == "operator":
        requested[-1].spatial_mean = _COCLOCK_WEIGHTS[:, ::-1].copy()
    elif change == "voi":
        requested[1].variables_of_interest = np.array([0, 1])
    elif change == "period":
        requested[0].period = 3 * _COCLOCK_DT
    elif change == "missing-request":
        requested.pop()
    elif change == "point-only":
        requested = [monitors.Raw()]
    compiled = be.compile(target)
    with pytest.raises(ValueError, match="Incompatible snapshot"):
        compiled.resume(snapshot, 4, monitors=requested)
    assert compiled._last_runner is None


@pytest.mark.parametrize("cadence", [(1, 1), (1, 3)], ids=["co-clock", "mixed-rate"])
@pytest.mark.parametrize("change", ["missing-mon", "corrupt-bytes", "wrong-network", "bad-cadence"])
def test_gathered_global_windows_native_restore_is_transactional(cpp, cadence, change):
    ir = cpp._cpp.ir
    be = cpp.CppBackend()
    compiled = be.compile(_coclock_network(cadence=cadence))
    compiled.run(6, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL)
    runner = compiled._last_runner
    runner.advance(3)  # pending tick-8 release and one open row
    before_accums = [runner.export_monitor_window_state(mi).accum.copy() for mi in range(3)]
    before_bytes = bytes(runner.snapshot().to_bytes())

    if change == "corrupt-bytes":
        with pytest.raises((ValueError, RuntimeError)):
            ir.IrCheckpoint.from_bytes(before_bytes[:-12])
    else:
        if change == "missing-mon":
            alt_net, alt_mons = _coclock_network(cadence=cadence), _coclock_windows()[:-1]
        elif change == "wrong-network":
            alt_net, alt_mons = _coclock_network(cadence=cadence, maps=((0, 3), _COCLOCK_NODE_INDICES[1])), _coclock_windows()
        else:
            alt_cad = (1, 2) if cadence == (1, 3) else (1, 3)
            alt_net, alt_mons = _coclock_network(cadence=alt_cad), _coclock_windows()
        _, alt_snap = be.compile(alt_net).run(
            9, monitors=alt_mons, initial_states=_COCLOCK_INITIAL, return_snapshot=True,
        )
        with pytest.raises((ValueError, RuntimeError)):
            runner.restore(ir.IrCheckpoint.from_bytes(alt_snap["ir_checkpoint"]))

    for mi, orig in enumerate(before_accums):
        np.testing.assert_array_equal(runner.export_monitor_window_state(mi).accum, orig)
    expected = _coclock_oracle(9, start=6) if cadence == (1, 1) else _coclock_mixed_rate_oracle(9, start=6)
    _coclock_assert_streams(runner.drain(), expected)


@pytest.mark.parametrize("maps", [((0, 0), (4, 1, 2)), ((3, 0), (4, 1, 7)),
                                  ((2**32 + 3, 0), (4, 1, 2))])
def test_coclock_global_windows_reject_invalid_node_indices(cpp, maps):
    compiled = cpp.CppBackend().compile(_coclock_network(maps=maps))
    with pytest.raises(ValueError, match="node_indices"):
        compiled.run(4, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL)
    assert compiled._last_runner is None


def test_coclock_global_windows_check_native_source_and_narrowing(cpp):
    ir = cpp._cpp.ir
    compiled = cpp.CppBackend().compile(_coclock_network())
    bad_voi = _coclock_windows()
    bad_voi[0].variables_of_interest = np.array([2**32], dtype=np.int64)
    with pytest.raises(ValueError, match="observed VOI"):
        compiled.run(4, monitors=bad_voi, initial_states=_COCLOCK_INITIAL)
    assert compiled._last_runner is None

    # Direct IR monitor planner also enforces VOI bounds and period finiteness.
    oob_spec = ir.MonitorSpec(
        kind=ir.MonitorKind.TemporalAverage,
        scope=ir.MonitorScope.Global,
        subnet_idx=0,
        period=4 * _COCLOCK_DT,
        voi_indices=[5],
        sample_mode=ir.SampleMode.WindowAverage,
    )
    with pytest.raises((IndexError, ValueError)):
        ir.plan_monitors(compiled._compiled_net, [oob_spec])


@pytest.mark.parametrize("cadence", [(1, 1), (1, 3)], ids=["co-clock", "mixed-rate"])
@pytest.mark.parametrize("profile", ["missing-indices", "heterogeneous-order", "host", "unprepared-spatial"])
def test_gathered_global_windows_leave_other_routes_unstaged(cpp, cadence, profile):
    be = cpp.CppBackend()
    requested = [monitors.TemporalAverage(period=4 * _COCLOCK_DT)]
    if profile == "missing-indices":
        net = _coclock_network(cadence=cadence, maps=(None, None))
    elif profile == "heterogeneous-order":
        net = _coclock_network(cadence=cadence, observed=(("W", "V"), ("V", "W")))
    else:
        net = _coclock_network(cadence=cadence)
        if profile == "host":
            be.enable_kernel_monitors = False
        else:
            requested = [monitors.SpatialAverage(period=4 * _COCLOCK_DT)]
    outputs, snapshot = be.compile(net).run(8, monitors=requested, initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    assert snapshot["monitor_sig"]["has_strict_global"] is False
    assert len(outputs[0]) == (1 if profile == "unprepared-spatial" and cadence == (1, 1) else 2)


def test_coclock_global_windows_reject_noncommensurate_period_and_invalid_operator(cpp):
    compiled = cpp.CppBackend().compile(_coclock_network())
    with pytest.raises(ValueError, match="commensurate"):
        compiled.run(4, monitors=_coclock_windows(period=3.5 * _COCLOCK_DT), initial_states=_COCLOCK_INITIAL)
    windows = _coclock_windows()
    windows[-1].spatial_mean[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite preconfigured spatial_mean"):
        compiled.run(4, monitors=windows, initial_states=_COCLOCK_INITIAL)
    assert compiled._last_runner is None


_COCLOCK_MIXED_CADENCE = (1, 3)


def _coclock_held_source(i, ticks, *, cadence=_COCLOCK_MIXED_CADENCE, dt0=_COCLOCK_DT):
    count = np.asarray(ticks) // cadence[i]
    return _COCLOCK_INITIAL[i] + count[..., None, None, None] * (cadence[i] * dt0) * _COCLOCK_SLOPE[i]


def _coclock_mixed_rate_oracle(stop, *, start=0, m=4, cadence=_COCLOCK_MIXED_CADENCE, dt0=_COCLOCK_DT, weights=_COCLOCK_WEIGHTS):
    closes = np.arange(start // m + 1, stop // m + 1) * m
    # Sample every master tick, irrespective of which subnet stepped on that tick.
    ticks = closes[:, None] + np.arange(1 - m, 1)
    held_rows = [_coclock_held_source(i, ticks, cadence=cadence, dt0=dt0) for i in range(2)]
    rows = np.concatenate(held_rows, axis=3)[:, :, :, _COCLOCK_CANONICAL, :].mean(axis=1)
    times = (closes - m / 2) * dt0
    return [(times, rows), (times, rows.sum(axis=2, keepdims=True) / len(_COCLOCK_CANONICAL)),
            (times, np.einsum("an,tvnm->tvam", weights, rows))]


@pytest.mark.parametrize("split", [1, 7], ids=["before-first-slow-update", "off-cadence"])
def test_mixed_rate_global_windows_checked_resume_and_rearm(cpp, split):
    be = cpp.CppBackend()
    # The slow source comes first; the master clock (0.1) is not float32-exact.
    cadence, dt0 = (3, 1), 0.1
    compiled = be.compile(_coclock_network(cadence=cadence, dt0=dt0))
    windows = _coclock_windows(period=4 * dt0)
    first, snapshot = compiled.run(split, monitors=windows, initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    _coclock_assert_streams(_coclock_unpack_global(first), _coclock_mixed_rate_oracle(split, cadence=cadence, dt0=dt0))
    assert snapshot["step"] == split and snapshot["monitor_sig"]["has_strict_global"] is True
    assert [compiled._last_runner.export_monitor_window_state(mi).accum_count for mi in range(3)] == [split % 4] * 3
    assert [int(csn.K) for csn in compiled._compiled_net.subnets] == [3, 1]

    if split == 1:
        # No window was released, but the initial slow rows were already accumulated.
        rows = np.concatenate([_COCLOCK_INITIAL[0], _coclock_held_source(1, 1, cadence=cadence, dt0=dt0)], axis=1)
        np.testing.assert_allclose(
            compiled._last_runner.export_monitor_window_state(0).accum,
            rows[:, _COCLOCK_CANONICAL, :].ravel(), rtol=0, atol=2e-6,
        )

    changed = _coclock_windows(period=dt0)
    changed[-1].spatial_mean = _COCLOCK_WEIGHTS[:, ::-1].copy()
    fresh = compiled.run(5, monitors=changed, initial_states=_COCLOCK_INITIAL)
    _coclock_assert_streams(_coclock_unpack_global(fresh), _coclock_mixed_rate_oracle(
        5, m=1, cadence=cadence, dt0=dt0, weights=changed[-1].spatial_mean), atol=6e-6)
    slow_columns = _COCLOCK_NODE_INDICES[0]
    slow = fresh[0][0][1][:, :, slow_columns, :]
    np.testing.assert_allclose(slow[:2], np.broadcast_to(_COCLOCK_INITIAL[0], slow[:2].shape))
    np.testing.assert_array_equal(slow[2:], np.broadcast_to(slow[2], slow[2:].shape))
    assert not np.array_equal(slow[1], slow[2])

    for target in (compiled, be.compile(_coclock_network(cadence=cadence, dt0=dt0))):
        last = target.resume(snapshot, 11 - split, monitors=windows)
        _coclock_assert_streams(_coclock_unpack_global(last), _coclock_mixed_rate_oracle(11, start=split, cadence=cadence, dt0=dt0), atol=6e-6)


def test_mixed_rate_global_windows_release_and_local_recorder_points(cpp):
    compiled = cpp.CppBackend().compile(_coclock_network(cadence=_COCLOCK_MIXED_CADENCE))
    first = compiled.run(1, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL)
    _coclock_assert_streams(_coclock_unpack_global(first), _coclock_mixed_rate_oracle(1))  # shaped empties
    runner = compiled._last_runner
    release = []
    for tick in range(2, 12):
        outputs = runner.run(1)
        _coclock_assert_streams(outputs, _coclock_mixed_rate_oracle(tick, start=tick - 1))
        if outputs[0][0].size:
            release.append(tick)
    assert release == [4, 8]

    requested = _coclock_windows() + [monitors.Raw(), monitors.SubSample(period=4 * _COCLOCK_DT)]
    net = _coclock_network(cadence=_COCLOCK_MIXED_CADENCE)
    net.subnets[1].add_monitor(monitors.TemporalAverage(period=6 * _COCLOCK_DT))
    public = Simulator(nets=net, backend="cpp", simulation_length=11 * _COCLOCK_DT, monitors=requested)
    public.configure()
    rows = np.concatenate([_coclock_held_source(i, np.arange(1, 12)) for i in range(2)], axis=2)
    rows = rows[:, [1, 0]][:, :, _COCLOCK_CANONICAL, :]
    ticks = np.arange(1, 12)
    points = [(ticks * _COCLOCK_DT, rows), (ticks[3::4] * _COCLOCK_DT, rows[3::4])]
    _coclock_assert_streams(public.run(initial_conditions=_COCLOCK_INITIAL), _coclock_mixed_rate_oracle(11) + points)
    # The slow Recorder uses only its eligible ticks 3 and 6 (not held master-grid rows).
    expected_local = _coclock_held_source(1, np.array([3, 6])).mean(axis=0, keepdims=True)[:, [1, 0]]
    _coclock_assert_streams([net.subnets[1].monitors[0].to_arrays()], [(np.array([3 * _COCLOCK_DT]), expected_local)])
    point_only = compiled.run(11, monitors=requested[-2:], initial_states=_COCLOCK_INITIAL)
    together = compiled.run(11, monitors=requested, initial_states=_COCLOCK_INITIAL)
    assert [len(streams) for streams in together] == [1, 1, 1, 2, 2]
    for actual, expected in zip(together[-2:], point_only):
        _coclock_assert_streams(actual, expected)


@pytest.mark.parametrize("change", ["cadence", "clock", "mapping", "observations", "period", "voi", "weights"])
def test_mixed_rate_global_windows_reject_changed_resume_before_stepping(cpp, change):
    be = cpp.CppBackend()
    source, windows = _coclock_network(cadence=_COCLOCK_MIXED_CADENCE), _coclock_windows()
    _, snapshot = be.compile(source).run(7, monitors=windows, initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    if change == "cadence":
        source = _coclock_network(cadence=(1, 2))
    elif change == "clock":
        source = _coclock_network(cadence=_COCLOCK_MIXED_CADENCE, dt0=np.nextafter(_COCLOCK_DT, 1.0))
        for window in windows:
            window.period = 4 * np.nextafter(_COCLOCK_DT, 1.0)
    elif change == "mapping":
        source = _coclock_network(cadence=_COCLOCK_MIXED_CADENCE, maps=((0, 3), _COCLOCK_NODE_INDICES[1]))
    elif change == "observations":
        source = _coclock_network(cadence=_COCLOCK_MIXED_CADENCE, observed=(("V", "W"), ("V", "W")))
    elif change == "period":
        windows[0].period = 5 * _COCLOCK_DT
    elif change == "voi":
        windows[1].variables_of_interest = np.array([0, 1])
    elif change == "weights":
        windows[-1].spatial_mean[0, 0] += 0.5
    target = be.compile(source)
    with pytest.raises(ValueError, match="Incompatible snapshot"):
        target.resume(snapshot, 4, monitors=windows)
    assert target._last_runner is None


def test_mixed_rate_global_windows_native_gather_checks_and_scope(cpp):
    be = cpp.CppBackend()
    compiled = be.compile(_coclock_network(cadence=_COCLOCK_MIXED_CADENCE))
    with pytest.raises(ValueError, match="commensurate with master dt"):
        compiled.run(4, monitors=_coclock_windows(period=3.5 * _COCLOCK_DT), initial_states=_COCLOCK_INITIAL)
    assert compiled._last_runner is None

    # Overlapping node_indices are rejected before any runner steps.
    bad_map = be.compile(_coclock_network(cadence=_COCLOCK_MIXED_CADENCE, maps=((3, 0), (0, 1, 2))))
    with pytest.raises(ValueError, match="disjoint node_indices"):
        bad_map.run(4, monitors=_coclock_windows(), initial_states=_COCLOCK_INITIAL)
    assert bad_map._last_runner is None

    # Heterogeneous observed VOIs do not stage a strict global gather.
    het = be.compile(_coclock_network(cadence=_COCLOCK_MIXED_CADENCE, observed=(("W", "V"), ("V", "W"))))
    _, snap = het.run(4, monitors=[monitors.TemporalAverage(period=4 * _COCLOCK_DT)],
                      initial_states=_COCLOCK_INITIAL, return_snapshot=True)
    assert snap["monitor_sig"]["has_strict_global"] is False



# ===========================================================================
# Local Recorder post-update source-clock windows
# ===========================================================================


_REC_DT = 0.125


_REC_NAMES = ("fast", "slow")


_REC_CADENCE = (1, 2)


_REC_PERIODS = (3, 2)


_REC_INITIAL = np.array([[[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]],
                    [[4.0, -2.0, 0.5], [-1.0, 3.0, 4.0]]])[..., None]


_REC_SLOPE = np.array([[[0.0, 1.0, -0.5], [0.5, -0.25, 2.0]],
                  [[2.0, 0.25, -1.0], [1.0, -2.0, 0.5]]])[..., None]


_REC_WEIGHTS = np.array([[0.25, 0.0, 0.75], [0.0, 0.625, 0.375]])


_REC_WINDOWS = (monitors.TemporalAverage, monitors.GlobalAverage, monitors.SpatialAverage)


def _rec_network(*, stochastic=False, master_dt=_REC_DT, slow_voi_order=("W", "V"), slow_nodes=(5, 3, 4)):
    subnets = []
    for i, name in enumerate(_REC_NAMES):
        # With all other terms zero, Generic2dOscillator advances V by dt*I and W by dt*a.
        params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
        params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=_REC_SLOPE[i, 0, :, 0], a=_REC_SLOPE[i, 1, :, 0])
        model = models.Generic2dOscillator(
            variables_of_interest=("W", "V") if i == 0 else slow_voi_order,
            **{key: np.array(value) for key, value in params.items()},
        )
        dt = master_dt * _REC_CADENCE[i]
        scheme = (integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.zeros(2)))
                  if stochastic else integrators.EulerDeterministic(dt=dt))
        subnets.append(Subnetwork(name=name, nnodes=3, model=model, scheme=scheme,
                                  node_indices=np.array((2, 0, 1) if i == 0 else slow_nodes)))
    return NetworkSet(subnets=subnets).configure()


def _rec_specs(*, periods=_REC_PERIODS, points=False, master_dt=_REC_DT):
    specs = {}
    for name, k, m in zip(_REC_NAMES, _REC_CADENCE, periods):
        dt = master_dt * k
        windows = [cls(period=m * dt, variables_of_interest=np.array([1, 0])) for cls in _REC_WINDOWS]
        windows[-1].spatial_mean = _REC_WEIGHTS.copy()
        if points:
            windows += [monitors.Raw(), monitors.RawVoi(variables_of_interest=np.array([1])),
                        monitors.SubSample(period=2 * dt, variables_of_interest=np.array([1, 0]))]
        specs[name] = windows
    return specs


def _rec_oracle(i, stop, *, start=0, m=None, points=False, master_dt=_REC_DT):
    k = _REC_CADENCE[i]
    dt = k * master_dt
    m = _REC_PERIODS[i] if m is None else m

    def post_update(j):
        return _REC_INITIAL[i] + np.asarray(j)[..., None, None, None] * dt * _REC_SLOPE[i]

    j = np.arange(start // k + 1, stop // k + 1)
    closing = j[j % m == 0]
    times = (closing - m / 2) * dt
    means = post_update(closing[:, None] - np.arange(m)).mean(axis=1)
    result = [(times, means), (times, means.mean(axis=2, keepdims=True)),
              (times, np.einsum("tvnm,an->tvam", means, _REC_WEIGHTS))]
    if points:
        point_times = j * dt
        src = post_update(j)
        take = j % 2 == 0
        result += [(point_times, src[:, [1, 0]]), (point_times, src[:, [0]]),
                   (point_times[take], src[take])]
    return result


def _rec_assert_streams(streams, expected):
    assert len(streams) == len(expected)
    for (t, data), (exp_t, exp_data) in zip(streams, expected):
        assert t.shape == exp_t.shape and data.shape == exp_data.shape
        np.testing.assert_array_equal(t, exp_t)
        np.testing.assert_allclose(data, exp_data, atol=2e-6, rtol=0)


def _rec_trace_native_runs(cpp, monkeypatch):
    ir = cpp._cpp.ir
    orig_plan = cpp.CompiledCppSim._plan_run
    orig_run = cpp.CompiledCppSim._run_ir_runner
    calls = []

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        for sp in plan_info["ir_specs"]:
            if sp.scope == ir.MonitorScope.Global:
                pytest.fail("local Recorder streams must use MonitorScope.Local, not Global")
        return plan_info

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        calls.append(int(nstep))
        return orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs)

    monkeypatch.setattr(cpp.CompiledCppSim, "_plan_run", spy_plan)
    monkeypatch.setattr(cpp.CompiledCppSim, "_run_ir_runner", spy_run)
    return calls


@pytest.mark.parametrize("mode", ["deterministic", "numpy", "philox"])
def test_recorder_windows_post_update_values_through_native_dispatch(cpp, monkeypatch, mode):
    calls = _rec_trace_native_runs(cpp, monkeypatch)
    be = cpp.CppBackend()
    _, streams = be.run_network(_rec_network(stochastic=mode != "deterministic"), 11, chunk_size=7,
                                initial_states=_REC_INITIAL, subnet_monitors=_rec_specs(points=True),
                                rng_mode="philox" if mode == "philox" else "numpy")
    assert calls == [11]
    for i, name in enumerate(_REC_NAMES):
        _rec_assert_streams(streams[name], _rec_oracle(i, 11, points=True))
    np.testing.assert_array_equal(streams["fast"][0][0], [0.1875, 0.5625, 0.9375])
    np.testing.assert_array_equal(streams["slow"][0][0], [0.25, 0.75])


def test_recorder_windows_release_only_on_closing_master_ticks(cpp):
    cc = cpp.CppBackend().compile(_rec_network())
    _, first = cc.run(1, initial_states=_REC_INITIAL, subnet_monitors=_rec_specs())
    for i, name in enumerate(_REC_NAMES):
        _rec_assert_streams(first[name], _rec_oracle(i, 1))
    runner = cc._last_runner
    releases = [[], []]
    for tick in range(2, 12):
        streams = runner.run(1)
        for i in range(2):
            local = streams[i * 3:(i + 1) * 3]
            _rec_assert_streams(local, _rec_oracle(i, tick, start=tick - 1))
            if local[0][0].size:
                releases[i].append(tick)
    assert releases == [[3, 6, 9], [4, 8]]
    assert [
        [runner.export_monitor_window_state(i * 3 + m).accum_count for m in range(3)]
        for i in range(2)
    ] == [[2] * 3, [1] * 3]


@pytest.mark.parametrize("split,counts", [(7, (1, 1)), (1, (1, 0))])
def test_recorder_windows_restore_on_fresh_compiled_sim(cpp, split, counts):
    be, net, specs = cpp.CppBackend(), _rec_network(), _rec_specs(points=True)
    compiled = be.compile(net)
    _, snap, head = compiled.run(split, chunk_size=7, initial_states=_REC_INITIAL,
                                 subnet_monitors=specs, return_snapshot=True)
    assert snap["step"] == split
    assert snap["monitor_sig"]["has_strict_local"] is True
    runner = compiled._last_runner
    for i, (k, count) in enumerate(zip(_REC_CADENCE, counts)):
        off = i * 6  # 3 windows + 3 point monitors per subnet
        states = [runner.export_monitor_window_state(off + m) for m in range(3)]
        assert [(int(s.m_step), int(s.accum_count)) for s in states] == [(split // k, count)] * 3
    _, tail = be.compile(net).resume(snap, 11 - split, chunk_size=3, subnet_monitors=specs)
    for i, name in enumerate(_REC_NAMES):
        _rec_assert_streams(head[name], _rec_oracle(i, split, points=True))
        _rec_assert_streams(tail[name], _rec_oracle(i, 11, start=split, points=True))
        whole = [tuple(np.concatenate(x) for x in zip(h, t)) for h, t in zip(head[name], tail[name])]
        _rec_assert_streams(whole, _rec_oracle(i, 11, points=True))


def test_recorder_windows_same_slot_rebuild_origin_and_one_tick_midpoints(cpp):
    # Choose a decimal clock not exactly representable in the native float32 integrator.
    master_dt = 0.1
    sim = cpp.CppBackend().compile(_rec_network(master_dt=master_dt))
    sim.run(7, initial_states=_REC_INITIAL, subnet_monitors=_rec_specs(master_dt=master_dt))
    specs = _rec_specs(periods=(1, 1), master_dt=master_dt)
    specs["slow"][2].spatial_mean = 2 * _REC_WEIGHTS
    _, streams = sim.run(5, initial_states=_REC_INITIAL, subnet_monitors=specs)
    for i, name in enumerate(_REC_NAMES):
        expected = _rec_oracle(i, 5, m=1, master_dt=master_dt)
        if i == 1:
            t, values = expected[2]
            expected[2] = t, 2 * values
        _rec_assert_streams(streams[name], expected)
        assert streams[name][0][0][0] == master_dt * _REC_CADENCE[i] / 2


@pytest.mark.parametrize("change", [
    "period", "voi", "weights", "source", "node-order", "missing-monitor",
    "extra-monitor", "point-instead", "corrupt-ckpt", "truncated-ckpt",
    "wrong-plan-ckpt", "missing-ckpt", "step-mismatch",
])
def test_recorder_window_resume_requires_exact_valid_window_set(cpp, monkeypatch, change):
    calls = _rec_trace_native_runs(cpp, monkeypatch)
    be, net, specs = cpp.CppBackend(), _rec_network(), _rec_specs()
    _, snap, _ = be.compile(net).run(7, initial_states=_REC_INITIAL, subnet_monitors=specs, return_snapshot=True)
    calls.clear()
    if change == "period":
        specs["slow"][0].period += 2 * _REC_DT
    elif change == "voi":
        specs["slow"][0].variables_of_interest = np.array([0, 1])
    elif change == "weights":
        specs["slow"][2].spatial_mean[0, 1] = 0.25
    elif change == "source":
        net = _rec_network(slow_voi_order=("V", "W"))
    elif change == "node-order":
        net = _rec_network(slow_nodes=(3, 4, 5))
    elif change == "missing-monitor":
        specs["slow"].pop()
    elif change == "extra-monitor":
        specs["slow"].append(monitors.Raw())
    elif change == "point-instead":
        specs["slow"][0] = monitors.Raw()
    elif change == "corrupt-ckpt":
        raw = bytearray(snap["ir_checkpoint"])
        raw[-1] ^= 0xFF
        snap["ir_checkpoint"] = bytes(raw)
    elif change == "truncated-ckpt":
        snap["ir_checkpoint"] = snap["ir_checkpoint"][:-12]
    elif change == "wrong-plan-ckpt":
        _, other_snap, _ = be.compile(net).run(
            7, initial_states=_REC_INITIAL, subnet_monitors={"fast": specs["fast"]}, return_snapshot=True,
        )
        snap["ir_checkpoint"] = other_snap["ir_checkpoint"]
        calls.clear()
    elif change == "missing-ckpt":
        del snap["ir_checkpoint"]
    elif change == "step-mismatch":
        snap["step"] = 6
    with pytest.raises(ValueError, match="Incompatible snapshot|Corrupted snapshot|missing 'ir_checkpoint'|does not match checkpoint"):
        be.compile(net).resume(snap, 4, subnet_monitors=specs)
    assert calls == []


@pytest.mark.parametrize("altered_step,error", [(0, "master cadence phase"), (1.5, "integer snapshot master tick")])
def test_slow_recorder_restore_checks_master_phase_before_first_update(cpp, monkeypatch, altered_step, error):
    calls = _rec_trace_native_runs(cpp, monkeypatch)
    be, net, specs = cpp.CppBackend(), _rec_network(), {"slow": _rec_specs()["slow"]}
    _, snap, _ = be.compile(net).run(1, initial_states=_REC_INITIAL, subnet_monitors=specs, return_snapshot=True)
    calls.clear()
    snap["step"] = altered_step
    with pytest.raises((ValueError, RuntimeError), match=error):
        be.compile(net).resume(snap, 10, subnet_monitors=specs)
    assert calls == []


def test_recorder_window_native_restore_validates_all_before_commit(cpp):
    ir = cpp._cpp.ir
    be = cpp.CppBackend()
    sim = be.compile(_rec_network())
    sim.run(8, initial_states=_REC_INITIAL, subnet_monitors=_rec_specs())
    runner = sim._last_runner
    before_bytes = bytes(runner.snapshot().to_bytes())
    # Mismatched plan_hash checkpoint and truncated bytes are rejected without mutating live runner.
    _, other_snap, _ = be.compile(_rec_network()).run(
        8, initial_states=_REC_INITIAL, subnet_monitors={"fast": _rec_specs()["fast"]}, return_snapshot=True,
    )
    with pytest.raises((ValueError, RuntimeError)):
        runner.restore(ir.IrCheckpoint.from_bytes(other_snap["ir_checkpoint"]))
    with pytest.raises((ValueError, RuntimeError)):
        ir.IrCheckpoint.from_bytes(before_bytes[:-10])
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    assert runner.t_abs == 8


@pytest.mark.parametrize("bad_case", ["bad-index", "bad-accum-len", "negative-count", "count-ge-istep"])
def test_recorder_window_native_state_setter_rejects_invalid_inputs_without_committing(cpp, bad_case):
    sim = cpp.CppBackend().compile(_rec_network())
    sim.run(7, initial_states=_REC_INITIAL, subnet_monitors=_rec_specs(points=True))
    runner = sim._last_runner
    before_bytes = bytes(runner.snapshot().to_bytes())
    valid_st = runner.export_monitor_window_state(0)
    with pytest.raises((IndexError, ValueError, RuntimeError)):
        if bad_case == "bad-index":
            runner.set_monitor_window_state(99, valid_st)
        elif bad_case == "bad-accum-len":
            runner.set_monitor_window_state(0, np.zeros(1, dtype=np.float64), 1, int(valid_st.m_step))
        elif bad_case == "negative-count":
            runner.set_monitor_window_state(0, valid_st.accum, -1, int(valid_st.m_step))
        else:
            runner.set_monitor_window_state(0, valid_st.accum, 999, int(valid_st.m_step))
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    assert runner.t_abs == 7


def test_recorder_window_native_restore_roundtrips_window_state(cpp):
    ir = cpp._cpp.ir
    sim = cpp.CppBackend().compile(_rec_network())
    sim.run(7, initial_states=_REC_INITIAL, subnet_monitors=_rec_specs(points=True))
    runner = sim._last_runner
    ckpt_bytes = bytes(runner.snapshot().to_bytes())
    runner.restore(ir.IrCheckpoint.from_bytes(ckpt_bytes))
    assert bytes(runner.snapshot().to_bytes()) == ckpt_bytes


@pytest.mark.parametrize("bad_spec", ["zero-period", "nan-period", "oob-subnet", "oob-voi", "bad-spatial"])
def test_recorder_window_ir_planner_rejects_invalid_specs(cpp, bad_spec):
    ir = cpp._cpp.ir
    cc = cpp.CppBackend().compile(_rec_network())
    sp = ir.MonitorSpec(
        kind=ir.MonitorKind.SpatialAverage if bad_spec == "bad-spatial" else ir.MonitorKind.TemporalAverage,
        scope=ir.MonitorScope.Local,
        subnet_idx=1,
        period=2 * (_REC_CADENCE[1] * _REC_DT),
        voi_indices=[1, 0],
        sample_mode=ir.SampleMode.WindowAverage,
    )
    if bad_spec == "zero-period":
        sp.period = 0.0
    elif bad_spec == "nan-period":
        sp.period = float("nan")
    elif bad_spec == "oob-subnet":
        sp.subnet_idx = 5
    elif bad_spec == "oob-voi":
        sp.voi_indices = [5]
    elif bad_spec == "bad-spatial":
        sp.spatial_rows = 2
        sp.spatial_cols = 2  # subnet 1 has 3 nodes
        sp.spatial_mean = np.ones(4, dtype=np.float32)
    with pytest.raises((IndexError, ValueError)):
        ir.plan_monitors(cc._compiled_net, [sp])


@pytest.mark.parametrize("change,message", [("period", "commensurate with source dt"),
                                           ("spatial", "preconfigured spatial_mean"),
                                           ("disabled", "require native collection")])
def test_recorder_windows_ineligible_requests_do_not_fall_back(cpp, monkeypatch, change, message):
    calls = _rec_trace_native_runs(cpp, monkeypatch)
    be, specs = cpp.CppBackend(), _rec_specs()
    if change == "period":
        specs["slow"][0].period = 3 * _REC_DT  # commensurate with master, not its source
    elif change == "spatial":
        del specs["slow"][2].spatial_mean
    elif change == "disabled":
        be.enable_kernel_monitors = False
    with pytest.raises((ValueError, NotImplementedError), match=message):
        be.compile(_rec_network()).run(7, initial_states=_REC_INITIAL, subnet_monitors=specs)
    assert calls == []


@pytest.mark.parametrize("period, midpoint", [(1, False), (1, True), (2, True)],
                         ids=["direct-point", "period-one-midpoint", "multi-tick-average"])
def test_recorder_strict_restore_continues_legacy_ctavg(cpp, period, midpoint):
    be, net = cpp.CppBackend(), _rec_network()
    slow = net.subnets[1]
    source_dt = slow.scheme.dt
    spatial = np.array([1.0, 2.0, 4.0])
    # Make the open accumulator observable after restore: coupling ramps on
    # the master grid, and this Recorder's CTAVG sees only slow source ticks.
    pattern = StimuliRegion.from_weights(spatial, _RecEqLinear(parameters={"a": 1.0, "b": 0.0}))
    slow.stimuli = [Stim(target=slow, stimulus=pattern, target_cvar=np.array([0]))]
    coupling = (monitors.AfferentCouplingTemporalAverage(period=period * source_dt)
                if midpoint else monitors.AfferentCoupling())
    requested = {slow.name: [monitors.TemporalAverage(period=2 * source_dt), coupling]}
    split, stop = 7, 13
    compiled = be.compile(net)
    _, snap, head = compiled.run(split, initial_states=_REC_INITIAL, subnet_monitors=requested,
                                 return_snapshot=True)
    assert snap["step"] == split and snap["monitor_sig"]["has_strict_local"] is True
    runner = compiled._last_runner
    assert runner.export_monitor_window_state(0).accum_count == 1
    if period > 1:
        ctavg_st = runner.export_monitor_window_state(1)
        assert int(ctavg_st.m_step) == 3 and int(ctavg_st.accum_count) == 3 % period
        np.testing.assert_array_equal(ctavg_st.accum, 3 * source_dt * spatial)

    _, tail = be.compile(net).resume(snap, stop - split, subnet_monitors=requested)
    _, whole = be.compile(net).run(stop, initial_states=_REC_INITIAL, subnet_monitors=requested)
    for (tail_t, tail_x), (head_t, _), (whole_t, whole_x) in zip(
            tail[slow.name], head[slow.name], whole[slow.name]):
        np.testing.assert_array_equal(tail_t, whole_t[head_t.size:])
        np.testing.assert_array_equal(tail_x, whole_x[head_t.size:])

    closes = np.arange(4, 7, period)
    times, values = tail[slow.name][1]
    np.testing.assert_array_equal(times, (closes - (period / 2 if midpoint else 0)) * source_dt)
    mean_coupling = (closes - (period - 1) / 2)[:, None] * source_dt * spatial
    np.testing.assert_array_equal(values, mean_coupling[:, None, :, None])


def test_recorder_legacy_coupling_average_and_neural_only_resume_are_unchanged(cpp):
    be, net = cpp.CppBackend(), _rec_network()
    monitors_by_name = {"slow": [monitors.AfferentCouplingTemporalAverage(period=3 * _REC_DT)]}
    _, snap, streams = be.compile(net).run(7, initial_states=_REC_INITIAL, return_snapshot=True,
                                         subnet_monitors=monitors_by_name)
    assert snap["monitor_sig"]["has_strict_local"] is False
    assert streams["slow"][0][0].size == 1  # legacy period is rounded
    _, tail = be.compile(net).resume(snap, 4, return_snapshot=True)
    assert tail["step"] == 11 and tail["monitor_sig"]["has_strict_local"] is False


def test_facade_recorder_windows_replace_buffers_and_collect_in_one_pass(cpp, monkeypatch):
    calls = _rec_trace_native_runs(cpp, monkeypatch)
    net = _rec_network()
    specs = _rec_specs()
    for sn in net.subnets:
        sn.monitors = [Recorder(monitor=m) for m in specs[sn.name]]
    sim = Simulator(nets=net, backend="cpp", simulation_length=10.5 * _REC_DT)
    assert sim.run(initial_conditions=list(_REC_INITIAL)) == []
    assert calls == [11]
    expected_sample_shapes = {}
    for i, sn in enumerate(net.subnets):
        streams = [rec.to_arrays() for rec in sn.monitors]
        _rec_assert_streams(streams, _rec_oracle(i, 11))
        assert all(times.dtype == np.float32 for times, _ in streams)
        expected_sample_shapes[sn.name] = [data.shape[1:] for _, data in streams]
    sim.simulation_length = _REC_DT
    assert sim.run(initial_conditions=list(_REC_INITIAL)) == []
    assert calls == [11, 1]
    for sn in net.subnets:
        for rec, sample_shape in zip(sn.monitors, expected_sample_shapes[sn.name]):
            assert rec._current_idx == 0 and rec.times is None and rec.samples is None
            assert rec.shape is None
            empty_t, empty_d = rec.to_arrays()
            assert empty_t.shape == (0,) and empty_t.dtype == np.float32
            assert empty_d.shape == (0,) + sample_shape and empty_d.dtype == np.float32
            assert rec.times is None and rec.samples is None and rec.shape is None


@pytest.mark.parametrize("kind", ["average-windows", "local-bw"])
def test_recorder_windows_allow_neural_only_resume_and_clear_kmon_states(cpp, kind):
    be, net = cpp.CppBackend(), _rec_network()
    if kind == "average-windows":
        specs = _rec_specs(points=True)
    else:
        bw = monitors.BalloonWindkessel(
            period=10.0, variables_of_interest=np.array([0]),
            drive_baseline=0.0, drive_scale=0.25,
        )
        specs = {"fast": [bw], "slow": [deepcopy(bw)]}

    _, snap, _ = be.compile(net).run(
        7, initial_states=_REC_INITIAL, subnet_monitors=specs, return_snapshot=True,
    )
    assert snap["monitor_sig"]["has_strict_local"] is True

    res_out, res_snap = be.compile(net).resume(snap, 4, return_snapshot=True)
    full_out, full_snap = be.compile(net).run(11, initial_states=_REC_INITIAL, return_snapshot=True)
    assert res_snap["step"] == 11
    assert res_snap["monitor_sig"]["has_strict_local"] is False
    np.testing.assert_equal(res_snap["states"], full_snap["states"])
    # Neural continuation output matches resuming from a neural-only snapshot.
    _, neural_snap = be.compile(net).run(7, initial_states=_REC_INITIAL, return_snapshot=True)
    neural_res_out = be.compile(net).resume(neural_snap, 4)
    for (t_got, d_got, c_got), (t_exp, d_exp, c_exp) in zip(res_out, neural_res_out):
        np.testing.assert_array_equal(t_got, t_exp)
        np.testing.assert_array_equal(d_got, d_exp)
        np.testing.assert_array_equal(c_got, c_exp)
    assert len(full_out) == 2


@pytest.mark.parametrize("failure,error,match", [
    ("bad-step", ValueError, "integer snapshot master tick"),
    ("bad-rng-mode", ValueError, "Unsupported rng_mode"),
    ("negative-nstep", ValueError, "non-negative integer"),
    ("bool-nstep", ValueError, "non-negative integer"),
    ("missing-bw-monitors", ValueError, "BalloonWindkessel resume requires"),
])
def test_resume_preflight_failures_leave_reused_sim_untouched(cpp, failure, error, match):
    be = cpp.CppBackend()
    net = _rec_network(stochastic=True)
    bw = monitors.BalloonWindkessel(
        period=10.0, variables_of_interest=np.array([0]),
        drive_baseline=0.0, drive_scale=0.25,
    )
    specs = _rec_specs(points=True)

    target = be.compile(net)
    target.run(5, initial_states=_REC_INITIAL, monitors=[bw], subnet_monitors=specs, rng_mode="philox")
    runner = target._last_runner
    states_before = [np.asarray(runner.state(i)).copy() for i in range(2)]
    hist_before = [np.asarray(runner.hist_ring(i)).copy() for i in range(2)]
    t_before = runner.t_abs
    ckpt_before = bytes(runner.snapshot().to_bytes())

    _, snap, _ = be.compile(net).run(
        7, initial_states=_REC_INITIAL, monitors=[bw], subnet_monitors=specs,
        return_snapshot=True, rng_mode="philox",
    )
    kwargs = dict(monitors=[bw], subnet_monitors=specs, rng_mode="philox")
    nstep = 4
    if failure == "bad-step":
        snap["step"] = 1.5
    elif failure == "bad-rng-mode":
        kwargs["rng_mode"] = "invalid"
    elif failure == "negative-nstep":
        nstep = -1
    elif failure == "bool-nstep":
        nstep = False
    elif failure == "missing-bw-monitors":
        kwargs["monitors"] = None

    with pytest.raises(error, match=match):
        target.resume(snap, nstep, **kwargs)

    assert target._last_runner is runner
    assert runner.t_abs == t_before == 5
    assert bytes(runner.snapshot().to_bytes()) == ckpt_before
    for i in range(2):
        np.testing.assert_array_equal(runner.state(i), states_before[i])
        np.testing.assert_array_equal(runner.hist_ring(i), hist_before[i])



# ===========================================================================
# Classic/IR parity, UnifiedV2 vs ClassicCompat, BOLD & resume guards
# ===========================================================================


_M3A_DT = 0.0625


_M3A_SURF_WEIGHTS_5 = np.array(
    [
        [0.0, 0.45, 0.20, 0.35, 0.10],
        [0.30, 0.0, 0.50, 0.15, 0.25],
        [0.25, 0.40, 0.0, 0.30, 0.20],
        [0.40, 0.10, 0.35, 0.0, 0.45],
        [0.15, 0.35, 0.20, 0.50, 0.0],
    ],
    dtype=np.float64,
)


_M3A_SURF_DELAY_STEPS_5 = np.array(
    [
        [0.0, 1.0, 2.0, 1.0, 3.0],
        [2.0, 0.0, 1.0, 2.0, 1.0],
        [1.0, 2.0, 0.0, 1.0, 2.0],
        [1.0, 3.0, 1.0, 0.0, 2.0],
        [2.0, 1.0, 2.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


_M3A_SURF_LOCAL_DENSE_6 = np.array(
    [
        [0.0, 0.30, 0.10, 0.0, 0.08, 0.0],
        [0.20, 0.0, 0.0, 0.35, 0.0, 0.12],
        [0.25, 0.10, 0.0, 0.28, 0.15, 0.0],
        [0.0, 0.15, 0.40, 0.0, 0.0, 0.20],
        [0.14, 0.0, 0.25, 0.0, 0.0, 0.32],
        [0.08, 0.28, 0.0, 0.16, 0.22, 0.0],
    ],
    dtype=np.float64,
)


_M3A_SURF_VERTEX_RM = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)


def _m3a_make_connectivity(
    weights=ASYM_WEIGHTS_3_DIAG,
    delay_steps=DELAY_STEPS_3_HORIZON6,
    dt: float = _M3A_DT,
    speed: float = 1.0,
) -> Connectivity:
    w = np.asarray(weights, dtype=np.float64).copy()
    d = np.asarray(delay_steps, dtype=np.float64).copy()
    n = int(w.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    centres = np.stack(
        [np.cos(angles), np.sin(angles), np.linspace(0.0, 1.0, n)], axis=1
    )
    orientations = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (n, 1))
    conn = Connectivity(
        weights=w,
        tract_lengths=d * float(speed) * float(dt),
        speed=np.array([float(speed)]),
        centres=centres,
        orientations=orientations,
        cortical=np.ones(n, dtype=bool),
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _m3a_make_synthetic_cortex(conn: Connectivity, coupling_strength: float = 0.25) -> Cortex:
    """Build a 6-vertex synthetic Cortex with 2 unmapped subcortical ROIs (no disk I/O)."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.2],
            [0.5, 0.5, 1.0],
            [1.5, 0.5, 0.8],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [0, 1, 4],
            [1, 5, 4],
        ],
        dtype=np.int32,
    )
    surf = CorticalSurface(vertices=vertices, triangles=triangles)
    surf.configure()

    rm = RegionMapping(
        array_data=_M3A_SURF_VERTEX_RM.copy(),
        connectivity=conn,
        surface=surf,
    )
    lc = LocalConnectivity(
        surface=surf,
        matrix=sp.csr_matrix(_M3A_SURF_LOCAL_DENSE_6.copy()),
    )
    return Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([float(coupling_strength)], dtype=np.float64),
    )


def _m3a_make_ramp_ic(horizon: int, n_svar: int, n_nodes: int, n_modes: int = 1) -> np.ndarray:
    ic = np.zeros((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    base_nodes = np.linspace(-0.4, 0.65, n_nodes)
    for t in range(horizon):
        for sv in range(n_svar):
            for m in range(n_modes):
                ic[t, sv, :, m] = base_nodes + 0.08 * t - 0.15 * sv + 0.05 * m
    return ic


def test_afferent_coupling_post_step_vs_pre_step():
    """Verify classic AfferentCoupling & AfferentCouplingTemporalAverage
    (post_step=True + first-window zero-init phase) vs classic Python Simulator,
    plus mosaic post_step=False pre-step coupling semantics."""
    period = 4 * _M3A_DT  # istep = 4
    n_steps = 20

    # Horizon = 7 => current_step starts at 6 (6 % 4 == 2, mid-window!).
    # First AfferentCouplingTemporalAverage window at step 8 includes initial zeros!
    ic_ramp = _m3a_make_ramp_ic(horizon=7, n_svar=1, n_nodes=3, n_modes=1)

    def _build_classic():
        conn = _m3a_make_connectivity(delay_steps=DELAY_STEPS_3_HORIZON6, weights=ASYM_WEIGHTS_3_DIAG, dt=_M3A_DT)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.4]), b=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=_M3A_DT),
            initial_conditions=ic_ramp.copy(),
            monitors=[
                monitors.AfferentCoupling(),
                monitors.AfferentCouplingTemporalAverage(period=period),
            ],
            simulation_length=n_steps * _M3A_DT,
        ).configure()

    sim_py = _build_classic()
    sim_ir = _build_classic()

    _, classic_mspecs, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    assert classic_mspecs[0].kind == ir.MonitorKind.AfferentCoupling
    assert classic_mspecs[0].post_step is True
    assert classic_mspecs[1].kind == ir.MonitorKind.AfferentCouplingTemporalAverage
    assert classic_mspecs[1].post_step is True

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape
        np.testing.assert_allclose(
            y_ir, y_py, rtol=1e-4, atol=1e-5, err_msg=f"Classic AfferentCoupling monitor {mi}"
        )
    np.testing.assert_allclose(
        sim_ir.monitors[1]._stock, sim_py.monitors[1]._stock, rtol=1e-4, atol=1e-5
    )

    # Compare against mosaic post_step=False (pre-step coupling) on a zero-delay graph.
    x0 = np.array([[[0.25], [-0.4], [0.7]]], dtype=np.float64)
    w_zero_delay = ASYM_WEIGHTS_3_DIAG.copy()
    proj = IntraProjection(
        source_cvar=np.array([0], dtype=np.int64),
        target_cvar=np.array([0], dtype=np.int64),
        weights=sp.csr_matrix(w_zero_delay),
        lengths=sp.csr_matrix(np.zeros((3, 3), dtype=np.float64)),
        cv=1.0,
        dt=_M3A_DT,
        cfun=mosaic_coupling.Linear(a=np.array([0.4]), b=np.array([0.05])),
    )
    sn = Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-0.5])),
        nnodes=3,
        scheme=integrators.HeunDeterministic(dt=_M3A_DT),
        projections=[proj],
    )
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    _, mos_mspecs = lower_mosaic_network(
        ns,
        monitors=[
            monitors.AfferentCoupling(),
            monitors.AfferentCouplingTemporalAverage(period=period),
        ],
    )
    assert mos_mspecs[0].post_step is False
    assert mos_mspecs[1].post_step is False

    mos_out = run_mosaic_slice(
        ns,
        nstep=12,
        initial_states=[x0.copy()],
        monitors=[
            monitors.AfferentCoupling(),
            monitors.AfferentCouplingTemporalAverage(period=period),
        ],
    )

    conn_zd = _m3a_make_connectivity(
        weights=w_zero_delay, delay_steps=np.zeros((3, 3)), dt=_M3A_DT
    )
    sim_zd = ClassicSimulator(
        connectivity=conn_zd,
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.4]), b=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=_M3A_DT),
        initial_conditions=x0[None, ...].copy(),
        monitors=[monitors.AfferentCoupling()],
        simulation_length=12 * _M3A_DT,
    ).configure()
    classic_zd_out = run_classic_slice(sim_zd, n_steps=12)

    # Classic post_step=True emits coupling(step+1) at step k, whereas mosaic
    # post_step=False emits coupling(step) at step k => shifted by 1 step!
    c_classic_post = classic_zd_out[0][1]  # [c(2), c(3), ..., c(13)]
    c_mosaic_pre = mos_out[0][1]  # [c(1), c(2), ..., c(12)]
    np.testing.assert_allclose(
        c_mosaic_pre[1:], c_classic_post[:-1], rtol=1e-4, atol=1e-5
    )
    # Confirm they genuinely differ at the same step index (post vs pre).
    assert np.max(np.abs(c_mosaic_pre - c_classic_post)) > 1e-3


def test_projection_eeg_meg_ieeg_obsnoise_and_spatial_average():
    """Verify synthetic EEG (ref_vec, non-finite/unusable sensor row, obsnoise,
    classic_truncate_period), MEG, iEEG, and SpatialAverage vs classic Python Simulator."""
    n_steps = 20
    # Non-integer period/dt = 3.7 => ClassicCompat truncates int(3.7) == 3!
    trunc_period = 3.7 * _M3A_DT
    ic = np.array([[[[0.4], [-0.3], [0.65]], [[-0.2], [0.5], [-0.35]]]], dtype=np.float64)

    gain_eeg_raw = np.array(
        [
            [1.0, -0.5, 0.8],
            [0.3, np.nan, -0.4],  # non-finite entry => zeroed
            [0.9, 0.7, -0.2],  # unusable sensor row => zeroed
            [-0.6, 0.4, 1.1],
        ],
        dtype=np.float64,
    )
    gain_meg_raw = np.array(
        [
            [0.5, 0.25, -0.75],
            [-0.4, 0.85, 0.2],
            [0.3, -0.6, 0.9],
        ],
        dtype=np.float64,
    )
    gain_ieeg_raw = np.array(
        [
            [0.8, -0.1, 0.4],
            [-0.3, 0.9, -0.5],
        ],
        dtype=np.float64,
    )

    def _build_sim():
        np.random.seed(1234)
        conn = _m3a_make_connectivity(delay_steps=DELAY_STEPS_3_HORIZON6, weights=ASYM_WEIGHTS_3_DIAG, dt=_M3A_DT)
        rm = RegionMapping(array_data=np.array([0, 1, 2], dtype=np.int32))

        sens_eeg_1 = SensorsEEG(
            labels=np.array(["s0", "s1", "s2", "s3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, True, False, True]),
        )
        mon_eeg_ref_noise = monitors.EEG(
            period=trunc_period,
            sensors=sens_eeg_1,
            projection=ProjectionSurfaceEEG(projection_data=gain_eeg_raw.copy()),
            region_mapping=rm,
            reference="s0",
            obsnoise=noise.Additive(nsig=np.array([0.05]), noise_seed=101),
            variables_of_interest=np.array([0, 1]),
        )

        sens_eeg_2 = SensorsEEG(
            labels=np.array(["s0", "s1", "s2", "s3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, True, False, True]),
        )
        mon_eeg_avg = monitors.EEG(
            period=4 * _M3A_DT,
            sensors=sens_eeg_2,
            projection=ProjectionSurfaceEEG(projection_data=gain_eeg_raw.copy()),
            region_mapping=rm,
            reference="average",
            obsnoise=None,
            variables_of_interest=np.array([0]),
        )

        sens_meg = SensorsMEG(
            labels=np.array(["m0", "m1", "m2"]),
            locations=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            orientations=np.eye(3, dtype=np.float64),
        )
        mon_meg = monitors.MEG(
            period=4 * _M3A_DT,
            sensors=sens_meg,
            projection=ProjectionSurfaceMEG(projection_data=gain_meg_raw.copy()),
            region_mapping=rm,
            obsnoise=noise.Additive(nsig=np.array([0.02]), noise_seed=202),
        )

        sens_ieeg = SensorsInternal(
            labels=np.array(["i0", "i1"]),
            locations=np.array([[0.2, 0.3, 0.4], [-0.2, 0.5, 0.1]]),
        )
        mon_ieeg = monitors.iEEG(
            period=5 * _M3A_DT,
            sensors=sens_ieeg,
            projection=ProjectionSurfaceSEEG(projection_data=gain_ieeg_raw.copy()),
            region_mapping=rm,
            obsnoise=None,
        )

        mon_spatial = monitors.SpatialAverage(
            period=4 * _M3A_DT,
            spatial_mask=np.array([0, 0, 1], dtype=np.int32),
        )

        return ClassicSimulator(
            connectivity=conn,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=_M3A_DT),
            initial_conditions=ic.copy(),
            monitors=[mon_eeg_ref_noise, mon_eeg_avg, mon_meg, mon_ieeg, mon_spatial],
            simulation_length=n_steps * _M3A_DT,
        ).configure()

    sim_py = _build_sim()
    sim_ir = _build_sim()

    _, mspecs, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    assert mspecs[0].kind == ir.MonitorKind.EEG
    assert mspecs[0].classic_truncate_period is True
    assert mspecs[2].kind == ir.MonitorKind.MEG
    assert mspecs[3].kind == ir.MonitorKind.iEEG
    assert mspecs[4].kind == ir.MonitorKind.SpatialAverage

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    # Confirm truncation: 20 // 3 == 6 emissions (not 20 // 4 == 5).
    assert len(ir_out[0][0]) == 6
    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, ir_out)):
        np.testing.assert_allclose(t_ir, t_py, rtol=0.0, atol=1e-12)
        assert y_ir.shape == y_py.shape
        assert np.all(np.isfinite(y_ir))
        np.testing.assert_allclose(
            y_ir,
            y_py,
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"Monitor {mi} ({type(sim_py.monitors[mi]).__name__}) mismatch",
        )

    # Direct C++ plan_monitors sanitization check when raw NaN + unusable_sensors are passed.
    net_spec, _, _ = lower_classic_simulator(sim_ir, n_steps=6)
    cnet = ir.compile_network(net_spec)
    ms_direct = ir.MonitorSpec()
    ms_direct.kind = ir.MonitorKind.EEG
    ms_direct.scope = ir.MonitorScope.Global
    ms_direct.period = 3 * _M3A_DT
    ms_direct.sample_mode = ir.SampleMode.WindowAverage
    ms_direct.mode_reduction = ir.ModeReduction.Sum
    ms_direct.n_sensors = 4
    ms_direct.gain = gain_eeg_raw.astype(np.float32).ravel()
    ms_direct.usable_sensors = np.array([1, 1, 0, 1], dtype=np.uint8)
    ms_direct.ref_vec = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    mplan = ir.plan_monitors(cnet, [ms_direct])
    runner = ir.IrRunner(cnet, mplan)
    runner.set_initial_state(0, ic[0].astype(np.float32))
    _, direct_data = runner.run(6)[0]
    assert np.all(np.isfinite(direct_data))


def test_bold_and_bold_region_roi_parity():
    """Verify Bold (FirstOrderVolterra & Gamma HRFs, 4 ms interim stock, endpoint
    timestamps) vs classic Python Simulator, plus surface BoldRegionROI verifying
    single VOI selection (no double-indexing bug) and exact ROI averaging."""
    # Part A: Regional Bold with FirstOrderVolterra and Gamma HRF kernels.
    dt_b = 1.0  # 4 ms interim => interim_istep = 4
    period_b = 20.0  # 20 steps per TR
    hrf_len_b = 40.0  # 10 stock entries => wraps within 60 steps
    n_steps_b = 60  # 3 TR emissions at t = 20, 40, 60 ms
    ic_reg = np.array([[[[0.2], [-0.35], [0.55]]]], dtype=np.float64)

    def _build_bold_reg():
        np.random.seed(404)
        conn = _m3a_make_connectivity(delay_steps=np.ones((3, 3)), weights=ASYM_WEIGHTS_3_DIAG, dt=dt_b)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.05])),
            coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.01])),
            integrator=integrators.HeunDeterministic(dt=dt_b),
            initial_conditions=ic_reg.copy(),
            monitors=[
                monitors.Bold(
                    period=period_b,
                    hrf_length=hrf_len_b,
                    hrf_kernel=equations.FirstOrderVolterra(),
                ),
                monitors.Bold(
                    period=period_b,
                    hrf_length=hrf_len_b,
                    hrf_kernel=equations.Gamma(),
                ),
            ],
            simulation_length=n_steps_b * dt_b,
        ).configure()

    sim_py = _build_bold_reg()
    sim_ir = _build_bold_reg()

    py_out = sim_py.run(n_steps=n_steps_b)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps_b)

    for mi, label in enumerate(("FirstOrderVolterra", "Gamma")):
        t_py, y_py = py_out[mi]
        t_ir, y_ir = ir_out[mi]
        np.testing.assert_array_equal(t_ir, np.array([20.0, 40.0, 60.0]))
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape == (3, 1, 3, 1)
        np.testing.assert_allclose(
            y_ir, y_py, rtol=1e-4, atol=1e-5, err_msg=f"Bold ({label}) mismatch"
        )

    # Part B: Surface BoldRegionROI with non-zero VOI index [1] (exposes classic
    # double-indexing bug in monitors.py:1101) AND VOI [0] parity vs classic Python.
    n_steps_surf = 40  # 2 TRs at t = 20, 40 ms
    ic_surf = np.zeros((1, 2, 8, 1), dtype=np.float64)
    ic_surf[0, 0, :, 0] = np.linspace(-0.4, 0.6, 8)
    ic_surf[0, 1, :, 0] = np.linspace(0.5, -0.3, 8)

    def _build_bold_surf(voi_idx: int, include_vertex_bold: bool = False):
        np.random.seed(505)
        conn = _m3a_make_connectivity(
            weights=_M3A_SURF_WEIGHTS_5, delay_steps=_M3A_SURF_DELAY_STEPS_5, dt=dt_b
        )
        ctx = _m3a_make_synthetic_cortex(conn, coupling_strength=0.1)
        mons = []
        if include_vertex_bold:
            mons.append(
                monitors.Bold(
                    period=period_b,
                    hrf_length=hrf_len_b,
                    hrf_kernel=equations.FirstOrderVolterra(),
                    variables_of_interest=np.array([voi_idx]),
                )
            )
        mons.append(
            monitors.BoldRegionROI(
                period=period_b,
                hrf_length=hrf_len_b,
                hrf_kernel=equations.FirstOrderVolterra(),
                variables_of_interest=np.array([voi_idx]),
            )
        )
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.01]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt_b),
            initial_conditions=ic_surf.copy(),
            monitors=mons,
            simulation_length=n_steps_surf * dt_b,
        ).configure()

    # Non-zero VOI [1]: C++ applies VOI selection ONCE without double-indexing!
    sim_roi1 = _build_bold_surf(voi_idx=1, include_vertex_bold=True)
    out_roi1 = run_classic_slice(sim_roi1, n_steps=n_steps_surf)
    t_vert, y_vert = out_roi1[0]
    t_roi1, y_roi1 = out_roi1[1]

    np.testing.assert_array_equal(t_roi1, np.array([20.0, 40.0]))
    np.testing.assert_array_equal(t_roi1, t_vert)
    assert y_vert.shape == (2, 1, 8, 1)
    assert y_roi1.shape == (2, 1, 5, 1)

    rm_full = sim_roi1.surface.region_mapping
    expected_roi1 = np.stack(
        [y_vert[:, :, rm_full == r, :].mean(axis=2) for r in range(5)], axis=2
    )
    np.testing.assert_allclose(y_roi1, expected_roi1, rtol=1e-5, atol=1e-6)

    # VOI [0]: direct parity against classic Python Simulator.
    sim_roi0_py = _build_bold_surf(voi_idx=0, include_vertex_bold=False)
    sim_roi0_ir = _build_bold_surf(voi_idx=0, include_vertex_bold=False)
    py_roi0 = sim_roi0_py.run(n_steps=n_steps_surf)
    ir_roi0 = run_classic_slice(sim_roi0_ir, n_steps=n_steps_surf)
    np.testing.assert_array_equal(ir_roi0[0][0], py_roi0[0][0])
    np.testing.assert_allclose(ir_roi0[0][1], py_roi0[0][1], rtol=1e-4, atol=1e-5)


_M6_REG_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.50, 0.0, 0.30],
        [0.15, 0.55, 0.0],
    ],
    dtype=np.float64,
)


_M6_REG_DELAY_STEPS_3 = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
        [3.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)


def _m6_make_connectivity(
    weights=_M6_REG_WEIGHTS_3,
    delay_steps=_M6_REG_DELAY_STEPS_3,
    dt: float = 0.05,
    speed: float = 1.0,
) -> Connectivity:
    w = np.asarray(weights, dtype=np.float64).copy()
    d = np.asarray(delay_steps, dtype=np.float64).copy()
    n = int(w.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    centres = np.stack(
        [np.cos(angles), np.sin(angles), np.linspace(0.0, 1.0, n)], axis=1
    )
    conn = Connectivity(
        weights=w,
        tract_lengths=d * float(speed) * float(dt),
        speed=np.array([float(speed)]),
        centres=centres,
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _m6_make_g2d_ic(horizon: int, n_nodes: int = 3) -> np.ndarray:
    base_v = np.linspace(-0.85, -0.35, n_nodes, dtype=np.float64)
    base_w = np.linspace(0.35, 0.75, n_nodes, dtype=np.float64)
    ic = np.zeros((horizon, 2, n_nodes, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_v + 0.03 * t
        ic[t, 1, :, 0] = base_w - 0.02 * t
    return ic.astype(np.float32).astype(np.float64)


def test_unified_v2_complete_window_vs_classic_compat():
    dt = 0.0625
    istep = 8
    period = istep * dt  # 0.5 ms
    n_steps = 24         # 3 complete windows of 8 steps

    conn_probe = _m6_make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 4  # init_step = 3 => 3 % 8 != 0 (exposes ClassicZeroInitWindow dilution!)

    ic = _m6_make_g2d_ic(horizon)
    spatial_mask = np.array([0, 0, 1])

    def _build(backend: str, profile: str):
        return ClassicSimulator(
            connectivity=_m6_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.12])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[
                monitors.Raw(),
                monitors.TemporalAverage(period=period),
                monitors.GlobalAverage(period=period),
                monitors.SpatialAverage(period=period, spatial_mask=spatial_mask.copy()),
                monitors.AfferentCoupling(),
                monitors.AfferentCouplingTemporalAverage(period=period),
            ],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
            scientific_profile=profile,
        ).configure()

    sim_py = _build("python", "classic_compat")
    sim_classic = _build("cpp", "classic_compat")
    sim_v2 = _build("cpp", "unified_v2")
    init_step = int(sim_classic.current_step)
    assert init_step == horizon - 1 == 3

    out_py = sim_py.run(n_steps=n_steps)
    out_classic = sim_classic.run(n_steps=n_steps)
    out_v2 = sim_v2.run(n_steps=n_steps)

    # Diagnostics independently report active scientific_profile
    assert sim_classic.last_run_diagnostics["executor"] == "cpp"
    assert sim_classic.last_run_diagnostics["scientific_profile"] == "classic_compat"
    assert sim_v2.last_run_diagnostics["executor"] == "cpp"
    assert sim_v2.last_run_diagnostics["scientific_profile"] == "unified_v2"

    # 1. classic_compat matches Python classic Simulator across all 6 monitors
    for mi, ((t_py, y_py), (t_cc, y_cc)) in enumerate(zip(out_py, out_classic)):
        np.testing.assert_allclose(t_cc, t_py, rtol=1e-12, atol=1e-12)
        assert y_cc.shape == y_py.shape
        np.testing.assert_allclose(
            y_cc, y_py, rtol=5e-4, atol=5e-4,
            err_msg=f"classic_compat monitor {mi} mismatch vs Python",
        )

    # Verify classic_compat GlobalAverage & SpatialAverage use Point semantics
    # Emissions at m_step = 8, 16, 24 (Raw indices 4, 12, 20 since Raw starts at m_step=4)
    _, raw_cc = out_classic[0]
    t_tavg_cc, y_tavg_cc = out_classic[1]
    t_gavg_cc, y_gavg_cc = out_classic[2]
    t_savg_cc, y_savg_cc = out_classic[3]

    expected_point_steps = np.array([8, 16, 24], dtype=np.float64)
    np.testing.assert_allclose(t_gavg_cc, expected_point_steps * dt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_savg_cc, expected_point_steps * dt, rtol=1e-12, atol=1e-12)
    point_raw_indices = [8 - init_step - 1, 16 - init_step - 1, 24 - init_step - 1]
    expected_gavg_point = raw_cc[point_raw_indices].mean(axis=2, keepdims=True)
    np.testing.assert_allclose(y_gavg_cc, expected_gavg_point, rtol=1e-5, atol=1e-5)

    # Verify classic_compat TemporalAverage exhibits ClassicZeroInitWindow dilution on window 0:
    # _stock slots [0,1,2] stay 0.0; slots [3..7] hold raw_cc[0..4] (5 samples / 8).
    expected_first_tavg_cc = raw_cc[:5].sum(axis=0) / float(istep)
    np.testing.assert_allclose(y_tavg_cc[0], expected_first_tavg_cc, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        t_tavg_cc, (expected_point_steps - 0.5 * istep) * dt, rtol=1e-12, atol=1e-12
    )

    # 2. unified_v2 emits true complete-window averages at midpoint timestamps (t_start + t_end) / 2
    _, raw_v2 = out_v2[0]
    t_tavg_v2, y_tavg_v2 = out_v2[1]
    t_gavg_v2, y_gavg_v2 = out_v2[2]
    t_savg_v2, y_savg_v2 = out_v2[3]
    _, aff_v2 = out_v2[4]
    t_actavg_v2, y_actavg_v2 = out_v2[5]

    assert raw_v2.shape[0] == n_steps
    assert aff_v2.shape[0] == n_steps

    n_windows = n_steps // istep
    assert n_windows == 3
    expected_v2_midpoints = np.array(
        [
            0.5 * ((init_step + k * istep) * dt + (init_step + (k + 1) * istep) * dt)
            for k in range(n_windows)
        ],
        dtype=np.float64,
    )

    for name, ts in (
        ("TemporalAverage", t_tavg_v2),
        ("GlobalAverage", t_gavg_v2),
        ("SpatialAverage", t_savg_v2),
        ("AfferentCouplingTemporalAverage", t_actavg_v2),
    ):
        np.testing.assert_allclose(
            ts,
            expected_v2_midpoints,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"unified_v2 {name} midpoint timestamps mismatch",
        )

    # Exact manual window averages over Raw / AfferentCoupling (NO zero-init dilution!)
    manual_tavg = np.stack(
        [raw_v2[k * istep : (k + 1) * istep].mean(axis=0) for k in range(n_windows)],
        axis=0,
    )
    manual_gavg = manual_tavg.mean(axis=2, keepdims=True)
    manual_savg = np.stack(
        [
            manual_tavg[:, :, [0, 1], :].mean(axis=2),
            manual_tavg[:, :, 2, :],
        ],
        axis=2,
    )
    manual_actavg = np.stack(
        [aff_v2[k * istep : (k + 1) * istep].mean(axis=0) for k in range(n_windows)],
        axis=0,
    )

    np.testing.assert_allclose(y_tavg_v2, manual_tavg, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_gavg_v2, manual_gavg, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_savg_v2, manual_savg, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_actavg_v2, manual_actavg, rtol=1e-5, atol=1e-5)

    # Confirm unified_v2 window 0 is genuinely free of classic_compat's zero-init dilution
    assert np.max(np.abs(y_tavg_v2[0] - y_tavg_cc[0])) > 1e-2


def _classic_make_connectivity(
    weights: np.ndarray = ASYM_WEIGHTS_3,
    delay_steps: np.ndarray = DELAY_STEPS_3,
    dt: float = 0.1,
    speed: float = 1.0,
) -> Connectivity:
    n = int(weights.shape[0])
    return make_connectivity(
        weights=weights,
        delay_steps=delay_steps,
        dt=dt,
        speed=speed,
        orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1)),
    )


def test_bold_and_bold_region_roi_continuation_and_h5_round_trip(tmp_path):
    """Verify Bold & BoldRegionROI sync _stock/_interim_stock across continuations & H5."""
    dt = 1.0  # _interim_istep = 4, period = 20.0 -> istep = 20
    n_part1 = 22  # emits at step 20 and leaves 2 samples in _interim_stock
    n_part2 = 18  # completes interim window and emits at step 40
    n_total = n_part1 + n_part2

    conn_probe = _classic_make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    ic = np.zeros((horizon, 1, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.35, -0.25, 0.55]) + 0.04 * t

    def _build_bold_sim(ic_arr, backend: str):
        return ClassicSimulator(
            connectivity=_classic_make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.05])),
            coupling=coupling.Linear(a=np.array([0.08]), b=np.array([0.02])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Bold(period=20.0, hrf_length=200.0)],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    # 1a. Regional Bold 2-part mid-interim continuation vs uninterrupted Python.
    sim_py = _build_bold_sim(ic, "python")
    [(t_py, y_py)] = sim_py.run(n_steps=n_total)

    sim_cpp = _build_bold_sim(ic, "cpp")
    [(t1, y1)] = sim_cpp.run(n_steps=n_part1)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    bold_mon = sim_cpp.monitors[0]
    assert np.any(bold_mon._stock != 0.0), "Bold._stock must be non-zero after part 1"
    assert np.any(
        bold_mon._interim_stock != 0.0
    ), "Bold._interim_stock must be non-zero after part 1"

    [(t2, y2)] = sim_cpp.run(n_steps=n_part2)
    t_cpp = np.concatenate([t1, t2])
    y_cpp = np.concatenate([y1, y2], axis=0)
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=2e-4, atol=1e-5)

    # 1b. Surface BoldRegionROI 2-part continuation on 6-vertex synthetic Cortex.
    ic_surf = np.zeros((horizon, 2, 6, 1), dtype=np.float64)
    for t in range(horizon):
        ic_surf[t, 0, :, 0] = np.linspace(0.2, 0.7, 6) + 0.02 * t
        ic_surf[t, 1, :, 0] = np.linspace(-0.3, 0.2, 6) - 0.01 * t

    def _build_bold_roi_sim(backend: str):
        conn = _classic_make_connectivity(dt=dt)
        ctx = make_synthetic_cortex(conn, coupling_strength=0.4)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V",)),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_surf.copy(),
            monitors=[monitors.BoldRegionROI(period=20.0, hrf_length=200.0)],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    sim_roi_py = _build_bold_roi_sim("python")
    [(t_roi_py, y_roi_py)] = sim_roi_py.run(n_steps=n_total)

    sim_roi_cpp = _build_bold_roi_sim("cpp")
    [(tr1, yr1)] = sim_roi_cpp.run(n_steps=n_part1)
    assert sim_roi_cpp.last_run_diagnostics["executor"] == "cpp"
    assert np.any(sim_roi_cpp.monitors[0]._stock != 0.0)
    assert np.any(sim_roi_cpp.monitors[0]._interim_stock != 0.0)
    [(tr2, yr2)] = sim_roi_cpp.run(n_steps=n_part2)

    t_roi_cpp = np.concatenate([tr1, tr2])
    y_roi_cpp = np.concatenate([yr1, yr2], axis=0)
    assert y_roi_cpp.shape[2] == 3  # 3 ROIs pooled from 6 vertices
    np.testing.assert_array_equal(t_roi_cpp, t_roi_py)
    np.testing.assert_allclose(y_roi_cpp, y_roi_py, rtol=3e-4, atol=2e-5)

    # 1c. HDF5 SimulationHistory write -> fresh reload -> continue with Bold.
    h5py = pytest.importorskip("h5py")
    n_h5_1 = 20
    n_h5_2 = 20
    sim_a = _build_bold_sim(ic, "cpp")
    [(th1, yh1)] = sim_a.run(n_steps=n_h5_1)
    assert np.any(sim_a.monitors[0]._stock != 0.0)

    h5_path = tmp_path / "b1_bold_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        h5f.create_dataset(
            "monitor_stock_1", data=np.asarray(sim_a.monitors[0]._stock)
        )
        h5f.create_dataset(
            "monitor_interim_stock_1",
            data=np.asarray(sim_a.monitors[0]._interim_stock),
        )
        h5f.attrs["monitor_names"] = json.dumps(["Bold"])

    ic_decoy = np.full_like(ic, -7.5)
    sim_b = _build_bold_sim(ic_decoy, "cpp")
    with h5py.File(h5_path, "r") as h5f:
        sim_b.history.initialize(np.asarray(h5f["history"][()]))
        sim_b.current_step = int(h5f.attrs["current_step"])
        sim_b.current_state = np.asarray(h5f["current_state"][()]).copy()
        sim_b.monitors[0]._stock = np.asarray(h5f["monitor_stock_1"][()]).copy()
        sim_b.monitors[0]._interim_stock = np.asarray(
            h5f["monitor_interim_stock_1"][()]
        ).copy()

    [(th2, yh2)] = sim_b.run(n_steps=n_h5_2)
    t_h5 = np.concatenate([th1, th2])
    y_h5 = np.concatenate([yh1, yh2], axis=0)
    np.testing.assert_array_equal(t_h5, t_py)
    np.testing.assert_allclose(y_h5, y_py, rtol=2e-4, atol=1e-5)


def test_projection_eeg_meg_continuation_and_obsnoise_rng_sync():
    """Verify mid-period EEG/MEG continuation, obsnoise RNG/OU sync, and run_mosaic_slice writeback."""
    dt = 0.05
    period = 0.5  # istep = 10
    # With horizon=4, current_step starts at 3, so 5 steps advances to step 8 (< 10)
    # strictly mid-period before step 10 emits the first sample.
    splits = (5, 15, 10)
    n_total = sum(splits)

    gain_eeg = np.array(
        [
            [1.0, -0.4, 0.7],
            [0.3, 0.8, -0.5],
            [-0.6, 0.5, 0.9],
            [0.2, -0.7, 0.4],
        ],
        dtype=np.float64,
    )
    gain_meg = np.array(
        [
            [0.6, -0.2, 0.8],
            [-0.5, 0.9, 0.1],
            [0.3, 0.4, -0.7],
        ],
        dtype=np.float64,
    )

    conn_probe = _classic_make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.4, -0.25, 0.6]) + 0.02 * t
        ic[t, 1, :, 0] = np.array([-0.15, 0.35, -0.2]) - 0.01 * t

    def _build_proj_sim(backend: str):
        conn = _classic_make_connectivity(dt=dt)
        rm = RegionMapping(array_data=np.array([0, 1, 2], dtype=np.int32))
        sens_eeg = SensorsEEG(
            labels=np.array(["e0", "e1", "e2", "e3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, True, True, True]),
        )
        mon_eeg = monitors.EEG(
            period=period,
            sensors=sens_eeg,
            projection=ProjectionSurfaceEEG(projection_data=gain_eeg.copy()),
            region_mapping=rm,
            reference="average",
            obsnoise=noise.Additive(nsig=np.array([0.05]), noise_seed=101),
            variables_of_interest=np.array([0]),
        )

        sens_meg = SensorsMEG(
            labels=np.array(["m0", "m1", "m2"]),
            locations=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            orientations=np.eye(3, dtype=np.float64),
        )
        mon_meg = monitors.MEG(
            period=period,
            sensors=sens_meg,
            projection=ProjectionSurfaceMEG(projection_data=gain_meg.copy()),
            region_mapping=rm,
            obsnoise=noise.Additive(
                nsig=np.array([0.04]), ntau=0.5, noise_seed=202
            ),
            variables_of_interest=np.array([0]),
        )

        return ClassicSimulator(
            connectivity=conn,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[mon_eeg, mon_meg],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    sim_py = _build_proj_sim("python")
    py_outs = sim_py.run(n_steps=n_total)

    sim_cpp = _build_proj_sim("cpp")
    eeg_rng_before = sim_cpp.monitors[0].obsnoise.random_stream.get_state()
    meg_rng_before = sim_cpp.monitors[1].obsnoise.random_stream.get_state()

    part_outs = []
    for k, n_s in enumerate(splits):
        out_k = sim_cpp.run(n_steps=n_s)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        part_outs.append(out_k)
        if k == 0:
            # Mid-period (7 < 10): zero emissions, non-zero partial accumulator _state.
            assert out_k[0][0].size == 0
            assert np.any(sim_cpp.monitors[0]._state != 0.0)
            assert np.any(sim_cpp.monitors[1]._state != 0.0)

    # Confirm RNG streams actually advanced and were written back.
    eeg_rng_after = sim_cpp.monitors[0].obsnoise.random_stream.get_state()
    meg_rng_after = sim_cpp.monitors[1].obsnoise.random_stream.get_state()
    assert not np.array_equal(eeg_rng_before[1], eeg_rng_after[1]) or (
        eeg_rng_before[2] != eeg_rng_after[2]
    )
    assert not np.array_equal(meg_rng_before[1], meg_rng_after[1]) or (
        meg_rng_before[2] != meg_rng_after[2]
    )

    for mi in range(2):
        t_cpp = np.concatenate([po[mi][0] for po in part_outs if po[mi][0].size > 0])
        y_cpp = np.concatenate([po[mi][1] for po in part_outs if po[mi][0].size > 0], axis=0)
        t_py, y_py = py_outs[mi]
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(y_cpp, y_py, rtol=3e-4, atol=2e-5)

    # Verify run_mosaic_slice writes back stochastic sn.scheme.noise.random_stream & _eta.
    stoch_noise = noise.Additive(nsig=np.array([0.05]), ntau=0.5, noise_seed=303)
    sn = Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-0.4])),
        scheme=integrators.HeunStochastic(dt=0.1, noise=stoch_noise),
        nnodes=2,
        projections=[],
    ).configure()
    nets = NetworkSet(subnets=[sn], projections=[]).configure()
    sn.scheme.noise.configure_coloured(dt=0.1, shape=(1, 2, 1))
    rng_before = sn.scheme.noise.random_stream.get_state()
    eta_before = sn.scheme.noise._eta.copy()

    run_mosaic_slice(
        nets,
        10,
        initial_states=[np.array([[[0.5], [-0.3]]], dtype=np.float64)],
        monitors=[monitors.Raw()],
        rng_mode="numpy",
    )
    rng_after = sn.scheme.noise.random_stream.get_state()
    assert not np.array_equal(rng_before[1], rng_after[1]) or (
        rng_before[2] != rng_after[2]
    )
    assert not np.array_equal(sn.scheme.noise._eta, eta_before)


def test_eeg_unusable_sensors_with_active_obsnoise_parity():
    """Verify ClassicCompat EEG includes unusable sensor obsnoise in average reference."""
    dt = 0.05
    n_steps = 20
    gain = np.array(
        [
            [1.0, -0.5, 0.8],
            [0.9, 0.7, -0.2],  # unusable sensor row (zeroed gain, active obsnoise!)
            [-0.4, 0.6, 0.5],
            [0.3, -0.8, 1.1],
        ],
        dtype=np.float64,
    )
    conn_probe = _classic_make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 2, 3, 1), 0.3, dtype=np.float64)

    def _build(backend: str):
        conn = _classic_make_connectivity(dt=dt)
        rm = RegionMapping(array_data=np.array([0, 1, 2], dtype=np.int32))
        sens = SensorsEEG(
            labels=np.array(["s0", "s1", "s2", "s3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, False, True, True]),
        )
        mon = monitors.EEG(
            period=4 * dt,
            sensors=sens,
            projection=ProjectionSurfaceEEG(projection_data=gain.copy()),
            region_mapping=rm,
            reference="average",
            obsnoise=noise.Additive(nsig=np.array([0.05]), noise_seed=123),
            variables_of_interest=np.array([0]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[mon],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")
    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    # Confirm unusable sensor (index 1) has non-zero obsnoise.
    assert np.max(np.abs(y_py[:, 0, 1, 0])) > 1e-3
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=3e-4, atol=2e-5)


_PROJ_COMPAT_GAIN_EEG_4x3 = np.array(
    [
        [1.0, -0.4, 0.7],
        [0.3, 0.8, -0.5],
        [-0.6, 0.5, 0.9],
        [0.2, -0.7, 0.4],
    ],
    dtype=np.float64,
)


_PROJ_COMPAT_GAIN_MEG_3x3 = np.array(
    [
        [0.6, -0.2, 0.8],
        [-0.5, 0.9, 0.1],
        [0.3, 0.4, -0.7],
    ],
    dtype=np.float64,
)


_PROJ_COMPAT_GAIN_2x3 = np.array(
    [
        [0.9, -0.3, 0.5],
        [-0.4, 0.7, 0.2],
    ],
    dtype=np.float64,
)


def _classic_make_eeg_monitor(
    period: float,
    *,
    usable: np.ndarray | None = None,
    reference: str | None = "average",
    obsnoise=None,
    gain: np.ndarray = _PROJ_COMPAT_GAIN_EEG_4x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.EEG:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    locs = np.zeros((n_sens, 3), dtype=np.float64)
    for i in range(n_sens):
        ang = 2.0 * np.pi * i / max(1, n_sens)
        locs[i] = [np.cos(ang), np.sin(ang), 0.1 * i]
    sens = SensorsEEG(
        labels=np.array([f"e{i}" for i in range(n_sens)]),
        locations=locs,
        usable=(
            np.asarray(usable, dtype=bool).copy()
            if usable is not None
            else np.ones(n_sens, dtype=bool)
        ),
    )
    return monitors.EEG(
        period=period,
        sensors=sens,
        projection=ProjectionSurfaceEEG(projection_data=gain.copy()),
        region_mapping=rm,
        reference=reference,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )


def _classic_make_meg_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _PROJ_COMPAT_GAIN_MEG_3x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.MEG:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    sens = SensorsMEG(
        labels=np.array([f"m{i}" for i in range(n_sens)]),
        locations=np.eye(n_sens, 3, dtype=np.float64),
        orientations=np.eye(n_sens, 3, dtype=np.float64),
    )
    return monitors.MEG(
        period=period,
        sensors=sens,
        projection=ProjectionSurfaceMEG(projection_data=gain.copy()),
        region_mapping=rm,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )


def _classic_make_bare_projection_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _PROJ_COMPAT_GAIN_2x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.Projection:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    mon = monitors.Projection(
        period=period,
        region_mapping=rm,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )
    mon.sensors = SensorsInternal(
        labels=np.array([f"P{i}" for i in range(n_sens)]),
        locations=np.zeros((n_sens, 3), dtype=np.float64),
    )
    mon.projection = ProjectionMatrix(projection_data=gain.copy())
    return mon


def test_unified_v2_continuations_eeg_usable_ref_and_dtypes():
    """Verify UnifiedV2 window averages, split continuations, EEG usable ref, and output dtypes."""
    dt = 0.1
    period = 0.4  # istep = 4
    conn_probe = _classic_make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon > 1

    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.45, -0.30, 0.65]) + 0.03 * t
        ic[t, 1, :, 0] = np.array([-0.20, 0.25, -0.10]) - 0.02 * t

    # 3a. Single UnifiedV2 run with horizon > 1: exact window average (no zero-init dilution) & timestamps.
    sim_single = ClassicSimulator(
        connectivity=_classic_make_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic.copy(),
        monitors=[
            monitors.Raw(),
            _classic_make_bare_projection_monitor(period=period, obsnoise=None),
            _classic_make_eeg_monitor(period=period, reference=None, obsnoise=None),
        ],
        simulation_length=8 * dt,
        backend="cpp",
        scientific_profile="unified_v2",
    ).configure()
    (t_raw, y_raw), (t_proj, y_proj), (t_eeg, y_eeg) = sim_single.run(n_steps=8)
    assert sim_single.last_run_diagnostics["executor"] == "cpp"
    expected_times = np.array([0.2, 0.6], dtype=np.float64)
    np.testing.assert_allclose(t_proj, expected_times, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_eeg, expected_times, rtol=1e-12, atol=1e-12)

    # Exact average over ticks 1..4 and 5..8 of Raw VOI 0 projected through gain matrices.
    raw_v0 = y_raw[:, 0, :, 0].astype(np.float64)  # (8, 3)
    for w_idx, sl in enumerate((slice(0, 4), slice(4, 8))):
        mean_src = raw_v0[sl].mean(axis=0)
        np.testing.assert_allclose(
            y_proj[w_idx, 0, :, 0], _PROJ_COMPAT_GAIN_2x3 @ mean_src, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            y_eeg[w_idx, 0, :, 0], _PROJ_COMPAT_GAIN_EEG_4x3 @ mean_src, rtol=1e-5, atol=1e-5
        )

    # 3b. UnifiedV2 split continuations (emitting 4+4 AND non-emitting 3+5 vs uninterrupted 8)
    #     across TemporalAverage, GlobalAverage, SpatialAverage, Projection, EEG, MEG.
    def _build_all_six_sim():
        return ClassicSimulator(
            connectivity=_classic_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[
                monitors.TemporalAverage(period=period),
                monitors.GlobalAverage(period=period),
                monitors.SpatialAverage(
                    period=period, spatial_mask=np.array([0, 0, 1], dtype=int)
                ),
                _classic_make_bare_projection_monitor(period=period, obsnoise=None),
                _classic_make_eeg_monitor(period=period, reference="average", obsnoise=None),
                _classic_make_meg_monitor(period=period, obsnoise=None),
            ],
            simulation_length=8 * dt,
            backend="cpp",
            scientific_profile="unified_v2",
        ).configure()

    ref_outs = _build_all_six_sim().run(n_steps=8)
    for splits in ((4, 4), (3, 5)):
        sim_split = _build_all_six_sim()
        acc_t = [[] for _ in range(6)]
        acc_y = [[] for _ in range(6)]
        for ns_part in splits:
            part = sim_split.run(n_steps=ns_part)
            for mi, (tp, yp) in enumerate(part):
                if len(tp) > 0:
                    acc_t[mi].append(tp)
                    acc_y[mi].append(yp)
        for mi in range(6):
            t_cat = np.concatenate(acc_t[mi])
            y_cat = np.concatenate(acc_y[mi], axis=0)
            np.testing.assert_array_equal(t_cat, ref_outs[mi][0])
            np.testing.assert_allclose(y_cat, ref_outs[mi][1], rtol=1e-6, atol=1e-6)

    # 3c. UnifiedV2 EEG(reference="average") with usable=[True, True, False, True]:
    #     average reference divides by 3 (n_valid_usable), NOT 4; unusable ref electrode rejected.
    usable_mask = np.array([True, True, False, True], dtype=bool)
    sim_usable = ClassicSimulator(
        connectivity=_classic_make_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic.copy(),
        monitors=[
            monitors.Raw(),
            _classic_make_eeg_monitor(
                period=period, usable=usable_mask, reference="average", obsnoise=None
            ),
        ],
        simulation_length=4 * dt,
        backend="cpp",
        scientific_profile="unified_v2",
    ).configure()
    (_, y_raw_u), (_, y_eeg_u) = sim_usable.run(n_steps=4)
    mean_src_u = y_raw_u[:, 0, :, 0].astype(np.float64).mean(axis=0)
    proj_u = _PROJ_COMPAT_GAIN_EEG_4x3 @ mean_src_u
    ref_div3 = (proj_u[0] + proj_u[1] + proj_u[3]) / 3.0
    ref_div4 = (proj_u[0] + proj_u[1] + proj_u[3]) / 4.0
    assert abs(ref_div3 - ref_div4) > 1e-3
    for s_idx in (0, 1, 3):
        np.testing.assert_allclose(
            y_eeg_u[0, 0, s_idx, 0], proj_u[s_idx] - ref_div3, rtol=1e-5, atol=1e-5
        )

    sim_bad_ref = ClassicSimulator(
        connectivity=_classic_make_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic.copy(),
        monitors=[
            _classic_make_eeg_monitor(
                period=period, usable=usable_mask, reference="e2", obsnoise=None
            )
        ],
        simulation_length=4 * dt,
        backend="cpp",
        scientific_profile="unified_v2",
    ).configure()
    ok_bad, reasons_bad = check_classic_cpp_support(
        sim_bad_ref, profile="unified_v2"
    )
    assert ok_bad is False and reasons_bad
    with pytest.raises((ValueError, NotImplementedError)):
        sim_bad_ref.run(n_steps=4)

    # 3d. Output dtypes (R1-G5): classic_compat -> float64, unified_v2 -> float32 (n_emit > 0 and == 0).
    for prof_name, expected_dtype in (
        ("classic_compat", np.float64),
        ("unified_v2", np.float32),
    ):
        for n_run in (10, 2, 0):
            sim_dt = ClassicSimulator(
                connectivity=_classic_make_connectivity(dt=dt),
                model=models.Linear(gamma=np.array([-0.5])),
                coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=ic[:, :1, :, :].copy(),
                monitors=[monitors.TemporalAverage(period=1.0)],
                simulation_length=max(1, n_run) * dt,
                backend="cpp",
                scientific_profile=prof_name,
            ).configure()
            [(t_d, y_d)] = sim_dt.run(n_steps=n_run)
            assert t_d.dtype == np.float64
            assert y_d.dtype == expected_dtype, (
                f"profile={prof_name}, n_steps={n_run}: got {y_d.dtype}, expected {expected_dtype}"
            )
            if n_run == 10:
                assert len(t_d) > 0
            else:
                assert len(t_d) == 0


def _r2_make_conn(n=3, dt=0.05, delay_steps=1, weights=None):
    if weights is None:
        rng = np.random.RandomState(11)
        w = rng.uniform(0.05, 0.3, size=(n, n)).astype(np.float64)
        np.fill_diagonal(w, 0.0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        n = w.shape[0]
    tr = np.full((n, n), float(delay_steps) * float(dt), dtype=np.float64)
    np.fill_diagonal(tr, 0.0)
    conn = connectivity.Connectivity(
        weights=w,
        tract_lengths=tr,
        speed=np.array([1.0]),
        centres=np.arange(n * 3, dtype=np.float64).reshape(n, 3),
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    conn.set_idelays(dt)
    return conn


def _r2_make_classic_sim(
    *,
    model=None,
    coup=None,
    integ=None,
    mons=None,
    conn=None,
    surface=None,
    stimulus=None,
    backend="auto",
    n_steps=10,
    dt=0.05,
    ic=None,
):
    if conn is None:
        conn = _r2_make_conn(n=3, dt=dt, delay_steps=1)
    if model is None:
        model = models.Generic2dOscillator()
    if coup is None:
        coup = coupling.Linear(a=np.array([0.02]))
    if integ is None:
        integ = integrators.HeunDeterministic(dt=dt)
    if mons is None:
        mons = [monitors.Raw()]
    sim = ClassicSimulator(
        connectivity=conn,
        model=model,
        coupling=coup,
        integrator=integ,
        monitors=mons,
        surface=surface,
        stimulus=stimulus,
        initial_conditions=ic,
        simulation_length=float(n_steps) * float(dt),
        backend=backend,
    )
    sim.configure()
    return sim


def test_duplicate_stateful_monitor_identity_rejected():
    shared_ta = monitors.TemporalAverage(period=0.2)
    sim = _r2_make_classic_sim(mons=[shared_ta, shared_ta], backend="auto", dt=0.05)
    ok, reasons = ir_adapters.check_classic_cpp_support(sim)
    assert ok is False
    assert any("duplicate" in r.lower() or "identity" in r.lower() for r in reasons), reasons


def test_bold_region_roi_voi_and_empty_roi_guards():
    conn = _r2_make_conn(n=3, dt=0.5)
    verts = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0],
    ], dtype=np.float64)
    tris = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3]], dtype=np.int32)
    surf = surfaces.CorticalSurface(vertices=verts, triangles=tris)
    surf.configure()
    lc = local_connectivity.LocalConnectivity(
        surface=surf,
        matrix=sp.csc_matrix(np.eye(6, dtype=np.float64) * 0.1),
    )
    lc.configure()
    # Valid non-empty mapping, non-identity VOI [1, 0]
    rm_full = region_mapping.RegionMapping(
        array_data=np.array([0, 0, 1, 1, 2, 2], dtype=np.int32), connectivity=conn, surface=surf
    )
    rm_full.configure()
    ctx_full = cortex.Cortex(
        region_mapping_data=rm_full,
        local_connectivity=lc, coupling_strength=np.array([0.0]),
    )
    ctx_full.configure()
    mon_reord = monitors.BoldRegionROI(
        period=20.0, variables_of_interest=np.array([1, 0], dtype=int)
    )
    sim_reord = _r2_make_classic_sim(
        conn=conn,
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        surface=ctx_full,
        mons=[mon_reord],
        backend="auto",
        dt=0.5,
    )
    ok_r, reasons_r = ir_adapters.check_classic_cpp_support(sim_reord)
    assert ok_r is False and any("BoldRegionROI" in r for r in reasons_r)

    # Empty ROI (region 2 has 0 mapped entries in monitor.region_mapping)
    sim_empty = _r2_make_classic_sim(
        conn=_r2_make_conn(n=3, dt=0.5),
        model=models.Generic2dOscillator(variables_of_interest=("V",)),
        surface=ctx_full,
        mons=[monitors.BoldRegionROI(period=20.0)],
        backend="auto",
        dt=0.5,
    )
    sim_empty.monitors[0].region_mapping = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    ok_e, reasons_e = ir_adapters.check_classic_cpp_support(sim_empty)
    assert ok_e is False and any("BoldRegionROI" in r or "empty" in r.lower() for r in reasons_e)


def test_wide_projection_obsnoise_abort_and_resume_envelope():
    dt = 0.1
    be = CppBackend()

    # 1. Exact parity across fast (SweepRunner), no-op progress, snapshot, and split resume
    #    with seeded Projection(obsnoise) across Philox & NumPy, white & OU (ntau=0.5),
    #    noise_seeds & seed=0, >1 sensor & >1 VOI, and live run interleaved between seeded runs!
    m2v = models.Generic2dOscillator(variables_of_interest=("V", "W"))
    m2v.configure()
    sn_det = Subnetwork(
        name="det", model=m2v, scheme=integrators.HeunDeterministic(dt=dt), nnodes=3
    ).configure()
    ns_det = NetworkSet(subnets=[sn_det], projections=[]).configure()

    for ntau_val in (0.0, 0.5):
        for rmode in ("philox", "numpy"):
            obs = noise.Additive(nsig=np.array([0.3]), ntau=ntau_val, noise_seed=42)
            proj = monitors.Projection(period=0.2, obsnoise=obs)
            proj.gain = np.zeros((2, 3), dtype=np.float32)  # pure obsnoise isolation!

            cc4 = be.compile(ns_det, width=4)
            nseeds = [11, 22, 33, 44]

            # A. noise_seeds: fast vs progress vs snapshot vs split-resume
            [[(tf, yf)]] = cc4.run(10, monitors=[proj], rng_mode=rmode, noise_seeds=nseeds)
            [[(tp, yp)]] = cc4.run(
                10, monitors=[proj], rng_mode=rmode, noise_seeds=nseeds, progress=lambda s, t: True
            )
            [[(ts, ys)]], snap = cc4.run(
                10, monitors=[proj], rng_mode=rmode, noise_seeds=nseeds, return_snapshot=True
            )
            np.testing.assert_allclose(yp, yf, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(ys, yf, rtol=1e-6, atol=1e-6)

            # Split 4 + 6 resume matches continuous 10
            [[(ts1, ys1)]], snap1 = cc4.run(
                4, monitors=[proj], rng_mode=rmode, noise_seeds=nseeds, return_snapshot=True
            )
            [[(ts2, ys2)]] = cc4.resume(snap1, 6, monitors=[proj])
            np.testing.assert_allclose(
                np.concatenate([ys1, ys2], axis=0), yf, rtol=1e-6, atol=1e-6
            )

            # B. seed=0: fast vs progress vs snapshot
            [[(tf0, yf0)]] = cc4.run(10, monitors=[proj], rng_mode=rmode, seed=0)
            [[(tp0, yp0)]] = cc4.run(
                10, monitors=[proj], rng_mode=rmode, seed=0, progress=lambda s, t: True
            )
            [[(ts0, ys0)]], _ = cc4.run(
                10, monitors=[proj], rng_mode=rmode, seed=0, return_snapshot=True
            )
            np.testing.assert_allclose(yp0, yf0, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(ys0, yf0, rtol=1e-6, atol=1e-6)

            # C. Interleaved live run does NOT contaminate subsequent explicitly seeded fast run!
            cc4.run(6, monitors=[proj], rng_mode=rmode)  # live run mutates obs._eta & random_stream
            [[(tf_after, yf_after)]] = cc4.run(10, monitors=[proj], rng_mode=rmode, noise_seeds=nseeds)
            np.testing.assert_allclose(yf_after, yf, rtol=1e-6, atol=1e-6)
            [[(tf0_after, yf0_after)]] = cc4.run(10, monitors=[proj], rng_mode=rmode, seed=0)
            np.testing.assert_allclose(yf0_after, yf0, rtol=1e-6, atol=1e-6)

            # D. Width-1 seed= controls Projection(obsnoise) & matches width-4 lane 0!
            cc1 = be.compile(ns_det, width=1)
            [[(_, y1_11)]] = cc1.run(10, monitors=[proj], rng_mode=rmode, seed=11)
            [[(_, y1_22)]] = cc1.run(10, monitors=[proj], rng_mode=rmode, seed=22)
            assert not np.allclose(y1_11, y1_22)
            np.testing.assert_allclose(y1_11[..., 0], yf[..., 0], rtol=1e-6, atol=1e-6)

    # 2. Early abort unpacks completed steps (not requested nstep) + per-lane wide ZOH init_obs
    sf = Subnetwork(
        name="fast", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1), nnodes=1, node_indices=np.array([0]),
    ).configure()
    ss = Subnetwork(
        name="slow", model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.3), nnodes=1,
    ).configure()  # non-gatherable (only fast has node_indices)
    ns_zoh = NetworkSet(subnets=[sf, ss], projections=[]).configure()

    for W in (1, 4):
        cc_z = be.compile(ns_zoh, width=W)
        if W == 4:
            x0_f = np.ones((1, 1, 1, 4), dtype=np.float32)
            x0_s = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).reshape(1, 1, 1, 4)
            ics = [x0_f, x0_s]
        else:
            ics = [np.ones((1, 1, 1), dtype=np.float32), np.full((1, 1, 1), 2.0, dtype=np.float32)]

        # Abort after first slow tick (step 4 < 12)
        out_ab, snap_ab = cc_z.run(
            12, initial_states=ics, progress=lambda i, n: i < 4, return_snapshot=True
        )
        assert snap_ab["step"] == 4
        t_slow_ab, y_slow_ab, _ = out_ab[1]
        np.testing.assert_allclose(t_slow_ab, [0.1, 0.2, 0.3, 0.4], rtol=1e-5, atol=1e-5)
        if W == 4:
            # Pre-cadence ticks 0, 1 MUST preserve distinct per-lane initial states [1, 2, 3, 4]!
            np.testing.assert_allclose(y_slow_ab[0, 0, 0, :], [1.0, 2.0, 3.0, 4.0], rtol=1e-5)
            np.testing.assert_allclose(y_slow_ab[1, 0, 0, :], [1.0, 2.0, 3.0, 4.0], rtol=1e-5)

        # Abort BEFORE first slow tick (step 2 < K=3), then resume at nonzero phase!
        out_pre, snap_pre = cc_z.run(
            12, initial_states=ics, progress=lambda i, n: i < 2, return_snapshot=True
        )
        assert snap_pre["step"] == 2
        np.testing.assert_allclose(out_pre[1][0], [0.1, 0.2], rtol=1e-5, atol=1e-5)
        out_res = cc_z.resume(snap_pre, 4)
        np.testing.assert_allclose(out_res[1][0], [0.3, 0.4, 0.5, 0.6], rtol=1e-5, atol=1e-5)
        if W == 4:
            # Tick 3 (index 0 of resume) fires first slow step -> 0.85 * [1, 2, 3, 4]
            np.testing.assert_allclose(out_res[1][1][0, 0, 0, :], [0.85, 1.7, 2.55, 3.4], rtol=1e-4)

    # 3. Reject negative/out-of-range seeds upfront, missing wide ir_checkpoints, tampered plan_hash
    cc4_val = be.compile(ns_det, width=4)
    with pytest.raises(ValueError, match="noise_seeds"):
        cc4_val.run(5, noise_seeds=[-11, 22, 33, 44])
    with pytest.raises(ValueError, match="seed"):
        cc4_val.run(5, seed=-1)
    with pytest.raises(ValueError, match="seed"):
        cc4_val.run(5, seed=1 << 64)

    _, snap4 = cc4_val.run(5, return_snapshot=True)
    bad_missing = dict(snap4)
    bad_missing.pop("ir_checkpoints")
    with pytest.raises(ValueError, match="ir_checkpoints"):
        cc4_val.resume(bad_missing, 5)

    bad_ph = dict(snap4)
    bad_ph["plan_hash"] = int(snap4["plan_hash"]) ^ 0x1234
    with pytest.raises(ValueError, match="plan_hash"):
        cc4_val.resume(bad_ph, 5)


def test_host_projection_obsnoise_rejection_and_bold_hrf_reinit_resume():
    import pickle

    be = CppBackend()
    dt = 0.1

    # 1. Real host Projection fallback rejects obsnoise cleanly (never silently drops it!)
    sn = Subnetwork(
        name="s", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=dt), nnodes=3,
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    proj_noisy = monitors.Projection(
        period=0.2, obsnoise=noise.Additive(nsig=np.array([0.3]), ntau=0.5)
    )
    proj_noisy.gain = np.zeros((2, 3), dtype=np.float32)
    cc_host = be.compile(ns)
    cc_host.enable_kernel_monitors = False
    with pytest.raises(NotImplementedError, match="obsnoise"):
        cc_host.run(7, monitors=[proj_noisy])

    # 2. Native same-instance Bold mutated hrf_length re-initializes cleanly (no shape crash)
    m_b = models.Generic2dOscillator()
    m_b.configure()
    sn_b = Subnetwork(
        name="b", model=m_b, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2
    ).configure()
    ns_b = NetworkSet(subnets=[sn_b], projections=[]).configure()
    cc_nat = be.compile(ns_b)
    b_mut = monitors.Bold(period=8.0, hrf_length=40.0)
    cc_nat.run(32, monitors=[b_mut])
    b_mut.hrf_length = 80.0
    out_mut = cc_nat.run(32, monitors=[b_mut])
    assert out_mut[0][0][1].shape[0] == 2

    # Host Bold snapshot is cleanly picklable (no weakref in snapshot) and resumes cleanly!
    cc_hb = be.compile(ns_b)
    cc_hb.enable_kernel_monitors = False
    b_host = monitors.Bold(period=8.0, hrf_length=40.0)
    _, snap_hb = cc_hb.run(32, monitors=[b_host], return_snapshot=True)
    blob = pickle.dumps(snap_hb)
    snap_unpickled = pickle.loads(blob)
    out_hb2 = cc_hb.resume(snap_unpickled, 32, monitors=[monitors.Bold(period=8.0, hrf_length=40.0)])
    assert out_hb2[0][0][1].shape[0] == 2
    # Incompatible Bold on host resume raises ValueError
    with pytest.raises(ValueError, match="Incompatible snapshot"):
        cc_hb.resume(snap_unpickled, 32, monitors=[monitors.Bold(period=8.0, hrf_length=80.0)])



def test_bold_equal_shape_voi_and_kernel_param_compat():
    """Equal-shape BOLD VOI or HRF kernel parameter changes must re-init on live reuse and reject on resume."""
    be = CppBackend()
    m_g2d = models.Generic2dOscillator(variables_of_interest=("V", "W"))
    m_g2d.configure()
    sn = Subnetwork(
        name="g",
        model=m_g2d,
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    ic = [np.array([[[0.5], [-0.4]], [[-0.8], [0.9]]], dtype=np.float32)]

    def _mk_kernel(tau_s=None):
        k = equations.FirstOrderVolterra()
        k.parameters = dict(k.parameters)
        if tau_s is not None:
            k.parameters["tau_s"] = float(tau_s)
        return k

    # --- A. Host BOLD (enable_kernel_monitors=False) ---
    cc_h = be.compile(ns)
    cc_h.enable_kernel_monitors = False
    b_v0 = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
        variables_of_interest=np.array([0]),
    )
    _, snap_h = cc_h.run(90, initial_states=ic, monitors=[b_v0], return_snapshot=True)
    snap_h_unp = pickle.loads(pickle.dumps(snap_h))

    # Incompatible resume: different VOI index of same shape -> ValueError
    b_v1 = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
        variables_of_interest=np.array([1]),
    )
    with pytest.raises(ValueError, match="Incompatible snapshot"):
        cc_h.resume(snap_h_unp, 90, monitors=[b_v1])

    # Incompatible resume: same kernel class, different kernel parameter tau_s -> ValueError
    b_kalt = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(tau_s=1.2),
        variables_of_interest=np.array([0]),
    )
    with pytest.raises(ValueError, match="Incompatible snapshot"):
        cc_h.resume(snap_h_unp, 90, monitors=[b_kalt])

    # Live same-instance mutation of VOI on host -> must re-init fresh matching fresh VOI-1 run!
    cc_h_ref = be.compile(ns)
    cc_h_ref.enable_kernel_monitors = False
    ref_v1 = cc_h_ref.run(
        90, initial_states=ic,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(), variables_of_interest=np.array([1]))],
    )
    b_v0.variables_of_interest = np.array([1])
    live_mut_v1 = cc_h.run(90, initial_states=ic, monitors=[b_v0])
    np.testing.assert_allclose(live_mut_v1[0][0][1], ref_v1[0][0][1], rtol=1e-6, atol=1e-6)

    # Live same-instance mutation of tau_s on host -> must re-init fresh matching fresh tau_s=1.2 run!
    cc_h_kref = be.compile(ns)
    cc_h_kref.enable_kernel_monitors = False
    ref_kalt = cc_h_kref.run(
        90, initial_states=ic,
        monitors=[
            monitors.Bold(
                period=8.0, hrf_length=40.0,
                hrf_kernel=_mk_kernel(tau_s=1.2),
                variables_of_interest=np.array([1]),
            )
        ],
    )
    b_v0.hrf_kernel.parameters["tau_s"] = 1.2
    live_mut_k = cc_h.run(90, initial_states=ic, monitors=[b_v0])
    np.testing.assert_allclose(live_mut_k[0][0][1], ref_kalt[0][0][1], rtol=1e-6, atol=1e-6)

    # --- B. Native BOLD (enable_kernel_monitors=True) ---
    cc_n = be.compile(ns)
    b_nat = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
        variables_of_interest=np.array([0]),
    )
    cc_n.run(90, initial_states=ic, monitors=[b_nat])

    # Mutate VOI [0] -> [1] on same instance -> MUST NOT carry old VOI-0 HRF stock!
    cc_n_ref = be.compile(ns)
    ref_nat_v1 = cc_n_ref.run(
        90, initial_states=ic,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(), variables_of_interest=np.array([1]))],
    )
    b_nat.variables_of_interest = np.array([1])
    live_nat_v1 = cc_n.run(90, initial_states=ic, monitors=[b_nat])
    np.testing.assert_allclose(live_nat_v1[0][0][1], ref_nat_v1[0][0][1], rtol=1e-6, atol=1e-6)

    # Mutate HRF kernel parameter tau_s on same native instance -> MUST NOT carry old HRF stock!
    cc_n_kref = be.compile(ns)
    ref_nat_k = cc_n_kref.run(
        90, initial_states=ic,
        monitors=[
            monitors.Bold(
                period=8.0, hrf_length=40.0,
                hrf_kernel=_mk_kernel(tau_s=1.2),
                variables_of_interest=np.array([1]),
            )
        ],
    )
    b_nat.hrf_kernel.parameters["tau_s"] = 1.2
    live_nat_k = cc_n.run(90, initial_states=ic, monitors=[b_nat])
    np.testing.assert_allclose(live_nat_k[0][0][1], ref_nat_k[0][0][1], rtol=1e-6, atol=1e-6)


def test_host_projection_obsnoise_refusal_is_atomic():
    """Refusing noisy host Projection must happen at preflight before advancing neural state or RNG."""
    be = CppBackend()
    sn = Subnetwork(
        name="s",
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerStochastic(
            dt=0.1,
            noise=noise.Additive(
                nsig=np.array([0.3]),
                ntau=0.5,
                random_stream=np.random.RandomState(42),
            ),
        ),
        nnodes=3,
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    proj = monitors.Projection(
        period=0.2, obsnoise=noise.Additive(nsig=np.array([0.3]), ntau=0.5)
    )
    proj.gain = np.zeros((2, 3), dtype=np.float32)

    cc = be.compile(ns)
    cc.enable_kernel_monitors = False
    pre_rng = sn.scheme.noise.random_stream.get_state()

    with pytest.raises(NotImplementedError, match="obsnoise"):
        cc.run(7, monitors=[proj])

    post_rng = sn.scheme.noise.random_stream.get_state()
    assert post_rng[2] == pre_rng[2], f"Neural RNG advanced from {pre_rng[2]} to {post_rng[2]} before refusal!"
    np.testing.assert_array_equal(post_rng[1], pre_rng[1])
    assert cc._last_runner is None

    # A clean follow-up run must match a fresh network bit-for-bit
    sn_ref = Subnetwork(
        name="s",
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerStochastic(
            dt=0.1,
            noise=noise.Additive(
                nsig=np.array([0.3]),
                ntau=0.5,
                random_stream=np.random.RandomState(42),
            ),
        ),
        nnodes=3,
    ).configure()
    ns_ref = NetworkSet(subnets=[sn_ref], projections=[]).configure()
    cc_ref = be.compile(ns_ref)
    cc_ref.enable_kernel_monitors = False
    out_retry = cc.run(7)
    out_fresh = cc_ref.run(7)
    np.testing.assert_array_equal(out_retry[0][1], out_fresh[0][1])


def test_bold_resume_atomic_host_and_strict_native():
    """Incompatible BOLD resume must reject atomically BEFORE advancing RNG/runner on both host and native paths."""
    be = CppBackend()

    def _mk_kernel(tau_s=None):
        k = equations.FirstOrderVolterra()
        k.parameters = dict(k.parameters)
        if tau_s is not None:
            k.parameters["tau_s"] = float(tau_s)
        return k

    def _mk_stoch_net(seed: int = 443):
        nz = noise.Additive(nsig=np.array([0.02]), noise_seed=seed)
        mod = models.Generic2dOscillator(variables_of_interest=("V", "W"))
        sn = Subnetwork(
            name="s",
            nnodes=3,
            model=mod,
            scheme=integrators.HeunStochastic(dt=0.1, noise=nz),
        ).configure()
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        return ns, nz

    # --- A. Host BOLD (enable_kernel_monitors=False): atomic refusal ---
    ns_h, nz_h = _mk_stoch_net(443)
    cc_h = be.compile(ns_h)
    cc_h.enable_kernel_monitors = False
    b_h = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
        variables_of_interest=np.array([0]),
    )
    out_h1, snap_h = cc_h.run(90, monitors=[b_h], return_snapshot=True)
    snap_h_unp = pickle.loads(pickle.dumps(snap_h))

    before_h = nz_h.random_stream.get_state()
    old_runner_h = cc_h._last_runner
    old_tick_h = int(old_runner_h.t_abs)

    # Reject VOI change, tau_s change, and hrf_length change atomically
    bad_host_mons = [
        monitors.Bold(period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(), variables_of_interest=np.array([1])),
        monitors.Bold(period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(tau_s=1.2), variables_of_interest=np.array([0])),
        monitors.Bold(period=8.0, hrf_length=80.0, hrf_kernel=_mk_kernel(), variables_of_interest=np.array([0])),
    ]
    for bad_m in bad_host_mons:
        with pytest.raises(ValueError, match="Incompatible snapshot host Bold"):
            cc_h.resume(snap_h_unp, 90, monitors=[bad_m])
        after_h = nz_h.random_stream.get_state()
        assert after_h[2:] == before_h[2:]
        np.testing.assert_array_equal(after_h[1], before_h[1])
        assert cc_h._last_runner is old_runner_h and int(old_runner_h.t_abs) == old_tick_h

    # Compatible host resume still succeeds cleanly after refusals
    compat_h = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
        variables_of_interest=np.array([0]),
    )
    out_h2 = cc_h.resume(snap_h_unp, 90, monitors=[compat_h])
    assert out_h2[0][0][1].shape[0] > 0

    # --- B. Native BOLD (enable_kernel_monitors=True): strict & atomic refusal ---
    ns_n, nz_n = _mk_stoch_net(443)
    cc_n = be.compile(ns_n)
    b_n = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
        variables_of_interest=np.array([0]),
    )
    out_n1, snap_n = cc_n.run(90, monitors=[b_n], return_snapshot=True)
    before_n = nz_n.random_stream.get_state()
    old_runner_n = cc_n._last_runner
    old_tick_n = int(old_runner_n.t_abs)

    bad_nat_mons = [
        monitors.Bold(period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(), variables_of_interest=np.array([1])),
        monitors.Bold(period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(tau_s=1.2), variables_of_interest=np.array([0])),
        monitors.Bold(period=8.0, hrf_length=80.0, hrf_kernel=_mk_kernel(), variables_of_interest=np.array([0])),
    ]
    for bad_m in bad_nat_mons:
        with pytest.raises(ValueError, match="Incompatible snapshot"):
            cc_n.resume(snap_n, 90, monitors=[bad_m])
        after_n = nz_n.random_stream.get_state()
        assert after_n[2:] == before_n[2:]
        np.testing.assert_array_equal(after_n[1], before_n[1])
        assert cc_n._last_runner is old_runner_n and int(old_runner_n.t_abs) == old_tick_n

    # Explicit neural-only resume (monitors=None) is still allowed
    out_neural = cc_n.resume(snap_n, 10, monitors=None)
    assert out_neural[0][1].shape[0] == 10

    # Compatible native BOLD resume still succeeds and matches uninterrupted 180-step run
    ns_n_ref, _ = _mk_stoch_net(443)
    cc_n_ref = be.compile(ns_n_ref)
    out_n_full = cc_n_ref.run(
        180,
        monitors=[
            monitors.Bold(
                period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
                variables_of_interest=np.array([0]),
            )
        ],
    )
    compat_n = monitors.Bold(
        period=8.0, hrf_length=40.0, hrf_kernel=_mk_kernel(),
        variables_of_interest=np.array([0]),
    )
    out_n2 = cc_n.resume(snap_n, 90, monitors=[compat_n])
    cat_n = np.concatenate([out_n1[0][0][1], out_n2[0][0][1]], axis=0)
    np.testing.assert_allclose(cat_n, out_n_full[0][0][1], rtol=1e-5, atol=1e-6)


def test_wide_host_bold_tavg_resume_and_neural_isolation():
    """Wide host/het-multidt BOLD & TAvg resume must work, reject shifts atomically, and isolate neural-only resume."""
    be = CppBackend()

    def _mk_single(seed: int = 443):
        nz = noise.Additive(nsig=np.array([0.02]), noise_seed=seed)
        mod = models.Generic2dOscillator(variables_of_interest=("V", "W"))
        sn = Subnetwork(
            name="s",
            nnodes=3,
            model=mod,
            scheme=integrators.HeunStochastic(dt=0.1, noise=nz),
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure(), nz

    # 1. Width=4 compatible host Bold resume (n_sn == 1, enable_kernel_monitors=False)
    ns_w, _ = _mk_single(443)
    cc_w = be.compile(ns_w, width=4)
    cc_w.enable_kernel_monitors = False
    ic_w = [np.zeros((2, 3, 1), dtype=np.float32)]
    b_w = monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))
    o_w1, snap_w = cc_w.run(
        90, initial_states=ic_w, monitors=[b_w],
        return_snapshot=True, rng_mode="philox", seed=1234,
    )
    snap_w_unp = pickle.loads(pickle.dumps(snap_w))
    o_w2 = cc_w.resume(
        snap_w_unp, 90,
        monitors=[
            monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0])),
        ],
    )
    cc_w_ref = be.compile(_mk_single(443)[0], width=4)
    cc_w_ref.enable_kernel_monitors = False
    o_w_full = cc_w_ref.run(
        180, initial_states=ic_w,
        monitors=[
            monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0])),
        ],
        rng_mode="philox", seed=1234,
    )
    np.testing.assert_allclose(
        np.concatenate([o_w1[0][0][0], o_w2[0][0][0]]), o_w_full[0][0][0], atol=1e-6
    )
    np.testing.assert_allclose(
        np.concatenate([o_w1[0][0][1], o_w2[0][0][1]], axis=0), o_w_full[0][0][1], rtol=1e-5, atol=1e-6
    )

    # 2. Default (enable_kernel_monitors=True) width=4 heterogeneous multi-dt Bold + TemporalAverage resume
    def _mk_het():
        sn_f = Subnetwork(
            name="f", nnodes=2, model=models.Linear(gamma=np.array([-0.1])),
            scheme=integrators.EulerDeterministic(dt=0.1),
        ).configure()
        sn_s = Subnetwork(
            name="s", nnodes=2, model=models.JansenRit(variables_of_interest=("y0", "y1")),
            scheme=integrators.EulerDeterministic(dt=0.3),
        ).configure()
        return NetworkSet(subnets=[sn_f, sn_s], projections=[]).configure()

    ic_het = [np.ones((1, 2, 1), dtype=np.float32) * 0.2, np.zeros((6, 2, 1), dtype=np.float32)]
    cc_hm = be.compile(_mk_het(), width=4)
    _, snap_hm = cc_hm.run(
        90, initial_states=ic_het,
        monitors=[
            monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0])),
            monitors.TemporalAverage(period=0.5, variables_of_interest=np.array([0])),
        ],
        return_snapshot=True,
    )
    out_hm2 = cc_hm.resume(
        snap_hm, 90,
        monitors=[
            monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0])),
            monitors.TemporalAverage(period=0.5, variables_of_interest=np.array([0])),
        ],
    )
    assert out_hm2[0][0][1].shape == (1, 1, 2, 4)
    assert out_hm2[1][0][1].shape == (18, 1, 2, 4)

    # 3. Neural-only resume(monitors=None) must NOT poison subsequent fresh cc.run() calls
    ns_i1, _ = _mk_single(443)
    cc_iso = be.compile(ns_i1, width=1)
    cc_iso.enable_kernel_monitors = False
    ic_warm = [np.ones((2, 3, 1), dtype=np.float32) * 2.0]
    ic_zero = [np.zeros((2, 3, 1), dtype=np.float32)]
    _, snap_iso = cc_iso.run(
        90, initial_states=ic_warm,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))],
        return_snapshot=True, rng_mode="philox", seed=999,
    )
    cc_iso.resume(snap_iso, 10, monitors=None)
    # Fresh run with VOI=[1] must NOT fail with "Incompatible snapshot host Bold"
    out_voi1 = cc_iso.run(
        90, initial_states=ic_zero,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([1]))],
        rng_mode="philox", seed=999,
    )
    assert out_voi1[0][0][1].shape[0] == 1
    # Fresh run with VOI=[0] must match a brand-new CompiledCppSim (t == [8.], zero HRF bleed)
    cc_clean = be.compile(_mk_single(443)[0], width=1)
    cc_clean.enable_kernel_monitors = False
    out_fresh = cc_iso.run(
        90, initial_states=ic_zero,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))],
        rng_mode="philox", seed=999,
    )
    out_clean = cc_clean.run(
        90, initial_states=ic_zero,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))],
        rng_mode="philox", seed=999,
    )
    np.testing.assert_allclose(out_fresh[0][0][0], out_clean[0][0][0], atol=1e-6)
    np.testing.assert_allclose(out_fresh[0][0][1], out_clean[0][0][1], rtol=1e-6, atol=1e-6)

    # 4. Atomic host monitor topology mismatch refusals
    ns_t, nz_t = _mk_single(555)
    cc_t = be.compile(ns_t, width=1)
    cc_t.enable_kernel_monitors = False
    _, snap_b1 = cc_t.run(
        90,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))],
        return_snapshot=True,
    )
    _, snap_b2 = cc_t.run(
        90,
        monitors=[
            monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0])),
            monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([1])),
        ],
        return_snapshot=True,
    )
    _, snap_raw = cc_t.run(90, monitors=[monitors.Raw()], return_snapshot=True)

    before_rng = nz_t.random_stream.get_state()
    old_runner = cc_t._last_runner
    old_tick = int(old_runner.t_abs)

    bad_cases = [
        (snap_raw, [monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))]),
        (snap_b1, [monitors.Raw()]),
        (snap_b1, [monitors.Raw(), monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))]),
        (snap_b2, [monitors.Bold(period=8.0, hrf_length=40.0, variables_of_interest=np.array([0]))]),
    ]
    for bad_snap, bad_mons in bad_cases:
        with pytest.raises(ValueError, match="Incompatible snapshot"):
            cc_t.resume(bad_snap, 90, monitors=bad_mons)
        after_rng = nz_t.random_stream.get_state()
        assert after_rng[2:] == before_rng[2:]
        np.testing.assert_array_equal(after_rng[1], before_rng[1])
        assert cc_t._last_runner is old_runner and int(old_runner.t_abs) == old_tick


def test_cached_bold_reset_guard_subsample_resume_and_host_acta():
    """Failed initial_states must not wipe cached Bold; multi-dt SubSample resume & host ACTA must match native."""
    from tvb.simulator.mosaic.stimulus_utils import pulse_stim

    be = CppBackend()

    # 1. Failed cc.run(initial_states=bad) preserves warmed native Bold HRF stock
    sn_b = Subnetwork(
        name="s", nnodes=2, model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.1),
    ).configure()
    ns_b = NetworkSet(subnets=[sn_b], projections=[]).configure()
    ic_warm = [np.ones((2, 2, 1), dtype=np.float32) * 1.5]
    cc_b = be.compile(ns_b)
    cc_ref = be.compile(ns_b)
    b_live = monitors.Bold(period=8.0, hrf_length=40.0)
    b_ref = monitors.Bold(period=8.0, hrf_length=40.0)
    cc_b.run(90, initial_states=ic_warm, monitors=[b_live])
    cc_ref.run(90, initial_states=ic_warm, monitors=[b_ref])
    with pytest.raises(ValueError):
        cc_b.run(90, initial_states=[np.zeros((99, 2, 1), dtype=np.float32)], monitors=[b_live])
    o_after = cc_b.run(90, monitors=[b_live])
    o_clean = cc_ref.run(90, monitors=[b_ref])
    np.testing.assert_allclose(o_after[0][0][0], [16.0], atol=1e-6)
    np.testing.assert_allclose(o_after[0][0][1], o_clean[0][0][1], rtol=1e-6, atol=1e-6)

    # 2. Heterogeneous multi-dt SubSample resume preserves step_offset (both native & host)
    sn_f = Subnetwork(
        name="f", nnodes=2, model=models.Linear(), scheme=integrators.EulerDeterministic(dt=0.1)
    ).configure()
    sn_s = Subnetwork(
        name="s", nnodes=2, model=models.JansenRit(), scheme=integrators.EulerDeterministic(dt=0.3)
    ).configure()
    ns_het = NetworkSet(subnets=[sn_f, sn_s], projections=[]).configure()
    ic_het = [np.ones((1, 2, 1), dtype=np.float32), np.zeros((6, 2, 1), dtype=np.float32)]
    for use_kmon in (True, False):
        cc_sub = be.compile(ns_het)
        cc_sub.enable_kernel_monitors = use_kmon
        m_sub = [monitors.SubSample(period=0.3)]
        o_full = cc_sub.run(12, initial_states=ic_het, monitors=m_sub)
        o_p1, snap_sub = cc_sub.run(5, initial_states=ic_het, monitors=m_sub, return_snapshot=True)
        o_p2 = cc_sub.resume(snap_sub, 7, monitors=m_sub)
        cat_t = np.concatenate([o_p1[0][0][0], o_p2[0][0][0]])
        cat_d = np.concatenate([o_p1[0][0][1], o_p2[0][0][1]], axis=0)
        np.testing.assert_allclose(cat_t, [0.3, 0.6, 0.9, 1.2], atol=1e-6)
        np.testing.assert_allclose(cat_t, o_full[0][0][0], atol=1e-6)
        np.testing.assert_allclose(cat_d, o_full[0][0][1], rtol=1e-6, atol=1e-6)

    # 3. Host AfferentCouplingTemporalAverage respects period & VOI slicing
    sn_ac = Subnetwork(
        name="s", nnodes=2, model=models.JansenRit(), scheme=integrators.EulerDeterministic(dt=0.1)
    ).configure()
    sn_ac.stimuli = [
        pulse_stim(
            sn_ac, amplitude=1.0, onset=0.0, period=1.0, pulse_width=0.25,
            target_node=0, target_cvar=0, simulation_length=2.0,
        )
    ]
    sn_ac.configure()
    ns_ac = NetworkSet(subnets=[sn_ac], projections=[]).configure()
    cc_ac = be.compile(ns_ac)
    o_nat = cc_ac.run(
        12,
        monitors=[
            monitors.Raw(),
            monitors.AfferentCouplingTemporalAverage(period=0.4, variables_of_interest=np.array([0])),
        ],
    )
    cc_ac.enable_kernel_monitors = False
    o_host = cc_ac.run(
        12,
        monitors=[
            monitors.Raw(),
            monitors.AfferentCouplingTemporalAverage(period=0.4, variables_of_interest=np.array([0])),
        ],
    )
    np.testing.assert_allclose(o_host[1][0][0], o_nat[1][0][0], atol=1e-6)
    assert o_host[1][0][1].shape == o_nat[1][0][1].shape == (3, 1, 2, 1)
    np.testing.assert_allclose(o_host[1][0][1], o_nat[1][0][1], rtol=1e-5, atol=1e-6)

    # 4. CppBackend.sweep rejects unsupported backend names cleanly
    for bad_be in ("cuda", "numba"):
        with pytest.raises(ValueError):
            be.sweep(ns_b, {"s.a": np.array([1.0], dtype=np.float32)}, nstep=4, backend=bad_be)


@pytest.mark.parametrize("width", [1, 4])
def test_host_tavg_and_acta_cannot_be_substituted(width):
    """Host snapshots and live runs must refuse TemporalAverage <-> AfferentCouplingTemporalAverage swaps."""
    be = CppBackend()

    def _make_net_and_ic():
        subs = [
            Subnetwork(
                name=name,
                nnodes=2,
                model=models.Linear(gamma=np.array([0.0])),
                scheme=integrators.EulerStochastic(
                    dt=dt,
                    noise=noise.Additive(nsig=np.array([0.01]), noise_seed=443 + idx),
                ),
            ).configure()
            for idx, (name, dt) in enumerate([("fast", 0.1), ("slow", 0.3)])
        ]
        net = NetworkSet(subnets=subs, projections=[]).configure()
        ic = [np.ones((1, 2, 1), dtype=np.float32) for _ in range(2)]
        return net, ic

    # 1. TemporalAverage -> AfferentCouplingTemporalAverage snapshot substitution rejected atomically
    net1, ic1 = _make_net_and_ic()
    cc1 = be.compile(net1, width=width)
    cc1.enable_kernel_monitors = False
    _, snap_ta = cc1.run(
        2, initial_states=ic1, monitors=[monitors.TemporalAverage(period=0.4)], return_snapshot=True
    )
    t_before_1 = cc1._last_runner.t_abs
    mt_before_1 = (
        int(cc1._last_runner.get_mt_state(0).pos),
        bytes(cc1._last_runner.get_mt_state(0).key),
    )
    with pytest.raises(ValueError, match="Incompatible snapshot host TemporalAverage"):
        cc1.resume(snap_ta, 2, monitors=[monitors.AfferentCouplingTemporalAverage(period=0.4)])
    assert cc1._last_runner.t_abs == t_before_1
    mt_after_1 = (
        int(cc1._last_runner.get_mt_state(0).pos),
        bytes(cc1._last_runner.get_mt_state(0).key),
    )
    assert mt_after_1 == mt_before_1

    # 2. Reverse: AfferentCouplingTemporalAverage -> TemporalAverage snapshot substitution rejected atomically
    net2, ic2 = _make_net_and_ic()
    cc2 = be.compile(net2, width=width)
    cc2.enable_kernel_monitors = False
    _, snap_ac = cc2.run(
        2,
        initial_states=ic2,
        monitors=[monitors.AfferentCouplingTemporalAverage(period=0.4)],
        return_snapshot=True,
    )
    t_before_2 = cc2._last_runner.t_abs
    with pytest.raises(ValueError, match="Incompatible snapshot host TemporalAverage"):
        cc2.resume(snap_ac, 2, monitors=[monitors.TemporalAverage(period=0.4)])
    assert cc2._last_runner.t_abs == t_before_2

    # 3. Live reuse reinitializes cleanly instead of reusing wrong stream's _stock
    net_live, ic_live = _make_net_and_ic()
    cc_live = be.compile(net_live, width=width)
    cc_live.enable_kernel_monitors = False
    cc_live.run(4, initial_states=ic_live, monitors=[monitors.TemporalAverage(period=0.4)])
    out_swap = cc_live.run(
        4, initial_states=ic_live, monitors=[monitors.AfferentCouplingTemporalAverage(period=0.4)]
    )
    cc_fresh = be.compile(_make_net_and_ic()[0], width=width)
    cc_fresh.enable_kernel_monitors = False
    out_fresh = cc_fresh.run(
        4, initial_states=ic_live, monitors=[monitors.AfferentCouplingTemporalAverage(period=0.4)]
    )
    np.testing.assert_array_equal(out_swap[0][0][1], out_fresh[0][0][1])


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("native", [False, True])
def test_local_only_resume_cannot_drop_strict_global_bold_or_tavg(native, width):
    """Requesting only local subnet_monitors must not silently drop saved strict global monitors."""
    be = CppBackend()
    sn = Subnetwork(
        name="s",
        nnodes=2,
        model=models.Linear(gamma=np.array([0.0])),
        scheme=integrators.EulerStochastic(
            dt=0.1,
            noise=noise.Additive(nsig=np.array([0.01]), noise_seed=443),
        ),
    ).configure()
    net = NetworkSet(subnets=[sn], projections=[]).configure()
    ic = [np.ones((1, 2, 1), dtype=np.float32)]

    # 1. Global Bold snapshot + local-only resume(subnet_monitors=...) -> must raise ValueError atomically
    cc = be.compile(net, width=width)
    cc.enable_kernel_monitors = native
    _, snap_b = cc.run(
        81,
        initial_states=ic,
        monitors=[monitors.Bold(period=8.0, hrf_length=40.0)],
        return_snapshot=True,
    )
    t_before = cc._last_runner.t_abs
    mt_before = (
        int(cc._last_runner.get_mt_state(0).pos),
        bytes(cc._last_runner.get_mt_state(0).key),
    )
    with pytest.raises(ValueError, match="Incompatible snapshot"):
        cc.resume(snap_b, 2, subnet_monitors={"s": [monitors.Raw()]})
    assert cc._last_runner.t_abs == t_before
    mt_after = (
        int(cc._last_runner.get_mt_state(0).pos),
        bytes(cc._last_runner.get_mt_state(0).key),
    )
    assert mt_after == mt_before

    # Explicit neural-only resume (both scopes empty) remains supported
    out_neural = cc.resume(snap_b, 2)
    assert out_neural[0][1].shape[0] == 2

    # 2. Host TemporalAverage snapshot + local-only resume -> must raise ValueError
    if not native:
        subs_t = [
            Subnetwork(
                name=nm,
                nnodes=2,
                model=models.Linear(gamma=np.array([0.0])),
                scheme=integrators.EulerDeterministic(dt=dt_s),
            ).configure()
            for nm, dt_s in (("fast", 0.1), ("slow", 0.3))
        ]
        net_t = NetworkSet(subnets=subs_t, projections=[]).configure()
        ic_t = [np.ones((1, 2, 1), dtype=np.float32) for _ in range(2)]
        cc_t = be.compile(net_t, width=width)
        cc_t.enable_kernel_monitors = False
        _, snap_t = cc_t.run(
            2,
            initial_states=ic_t,
            monitors=[monitors.TemporalAverage(period=0.4)],
            return_snapshot=True,
        )
        t_before_t = cc_t._last_runner.t_abs
        with pytest.raises(ValueError, match="Incompatible snapshot"):
            cc_t.resume(snap_t, 2, subnet_monitors={"fast": [monitors.Raw()]})
        assert cc_t._last_runner.t_abs == t_before_t


def test_mosaic_subsample_half_tick_period_matches_python_cadence():
    """Bug 2: Monitor istep half-tie rounding must match Python half-even (2.5 -> 2)."""
    from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork

    dt = 0.1
    ic = [np.array([[[0.5], [1.0]]], dtype=np.float64)]  # (1, 2, 1)

    def _run(backend_name):
        sn = Subnetwork(
            name="s0",
            nnodes=2,
            model=models.Linear(gamma=np.array([-0.1])),
            scheme=integrators.EulerDeterministic(dt=dt),
        ).configure()
        net = NetworkSet(subnets=[sn], projections=[]).configure()
        sim = MosaicSimulator(
            nets=net,
            monitors=[monitors.SubSample(period=2.5 * dt)],
            simulation_length=10.0 * dt,
            backend=backend_name,
        )
        [(t, d)] = sim.run(initial_conditions=[ic[0].copy()])
        return np.asarray(t, dtype=np.float64), np.asarray(d, dtype=np.float64)

    t_py, d_py = _run("python")
    t_cpp, d_cpp = _run("cpp")
    np.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
    assert d_cpp.shape == d_py.shape
    np.testing.assert_allclose(d_cpp, d_py, rtol=1e-4, atol=1e-5)


def test_mosaic_cpp_bare_projection_noncommensurate_period_not_silently_rounded():
    """Bug 5: Native C++ bare Projection must reject noncommensurate period instead of silently rounding."""
    from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork

    dt = 0.1
    sn = Subnetwork(
        name="s0",
        nnodes=2,
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=dt),
    ).configure()
    net = NetworkSet(subnets=[sn], projections=[]).configure()
    proj = monitors.Projection(period=3.7 * dt, obsnoise=None)
    proj.gain = np.array([[1.0, 0.5]], dtype=np.float64)
    sim = MosaicSimulator(
        nets=net,
        monitors=[proj],
        simulation_length=10.0 * dt,
        backend="cpp",
    )
    ic = [np.ones((1, 2, 1), dtype=np.float64)]
    with pytest.raises(ValueError, match="commensurate"):
        sim.run(initial_conditions=ic)


def test_obsnoise_nsig_axis_parity_when_n_sensors_equals_n_voi():
    """Open Lead 1: 1-D nsig of length n_voi and 2-D (n_sensors, 1) must not swap axes when n_sensors == n_voi."""
    from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork

    dt = 0.1
    n_nodes = 2
    # Generic2dOscillator has 2 state variables (V, W); observe both VOIs on 2 sensors -> n_sensors == n_voi == 2.
    def _run_with_nsig(nsig_arr):
        sn = Subnetwork(
            name="s0",
            nnodes=n_nodes,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            scheme=integrators.EulerDeterministic(dt=dt),
        ).configure()
        net = NetworkSet(subnets=[sn], projections=[]).configure()
        obs = noise.Additive(nsig=nsig_arr, noise_seed=123)
        proj = monitors.Projection(
            period=dt,
            variables_of_interest=np.array([0, 1]),
            obsnoise=obs,
        )
        proj.gain = np.zeros((2, n_nodes), dtype=np.float64)
        sim = MosaicSimulator(
            nets=net,
            monitors=[proj],
            simulation_length=20.0 * dt,
            backend="cpp",
        )
        [(t, d)] = sim.run(initial_conditions=[np.zeros((2, n_nodes, 1), dtype=np.float64)])
        return np.asarray(d, dtype=np.float64)  # (T, n_voi, n_sensors, 1)

    # 1-D length n_voi broadcasts along VOI axis: VOI 0 zero on both sensors, VOI 1 nonzero on both sensors
    d_voi = _run_with_nsig(np.array([0.0, 0.25]))
    assert np.all(d_voi[:, 0, :, :] == 0.0)
    assert np.std(d_voi[:, 1, 0, 0]) > 0.0
    assert np.std(d_voi[:, 1, 1, 0]) > 0.0

    # 2-D shape (n_sensors, 1) broadcasts along sensor axis: sensor 0 zero on both VOIs, sensor 1 nonzero on both VOIs
    d_sens = _run_with_nsig(np.array([[0.0], [0.25]]))
    assert np.all(d_sens[:, :, 0, :] == 0.0)
    assert np.std(d_sens[:, 0, 1, 0]) > 0.0
    assert np.std(d_sens[:, 1, 1, 0]) > 0.0


def test_mosaic_python_global_monitor_honors_variables_of_interest():
    """Open Lead 2: MosaicSimulator Python global monitors must honor variables_of_interest like C++."""
    from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork

    dt = 0.1
    ic = np.array([[[0.2], [0.4]], [[-0.5], [0.8]]], dtype=np.float64)  # (2, 2, 1)

    def _run(backend_name):
        sn = Subnetwork(
            name="s0",
            nnodes=2,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            scheme=integrators.EulerDeterministic(dt=dt),
        ).configure()
        net = NetworkSet(subnets=[sn], projections=[]).configure()
        sim = MosaicSimulator(
            nets=net,
            monitors=[monitors.TemporalAverage(period=2.0 * dt, variables_of_interest=np.array([1]))],
            simulation_length=10.0 * dt,
            backend=backend_name,
        )
        [(t, d)] = sim.run(initial_conditions=[ic.copy()])
        return np.asarray(t, dtype=np.float64), np.asarray(d, dtype=np.float64)

    t_py, d_py = _run("python")
    t_cpp, d_cpp = _run("cpp")
    assert d_py.shape == d_cpp.shape
    assert d_py.shape[1] == 1
    np.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(d_cpp, d_py, rtol=1e-4, atol=1e-4)


def test_compiled_wide_host_monitors_preserve_sweep_lanes():
    """Host-fallback Projection and merged host monitors on width>1 must preserve lanes without summing them."""
    be = CppBackend()

    # 1. Heterogeneous multi-dt unmerged subnets with Projection (routes through host _apply_monitors)
    sn_fast = Subnetwork(
        name="fast",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    ).configure()
    sn_slow = Subnetwork(
        name="slow",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=2,
    ).configure()
    ns_het = NetworkSet(subnets=[sn_fast, sn_slow], projections=[]).configure()
    sim_het_w1 = be.compile(ns_het, width=1)
    sim_het_w4 = be.compile(ns_het, width=4)

    proj_het = monitors.Projection(period=2.0, obsnoise=None)
    proj_het._gain = np.array([[1.0, 0.5], [0.2, 0.8]], dtype=np.float64)

    x0_het_w4 = [
        np.stack([np.full((2, 2, 1), float(l + 1), dtype=np.float32) for l in range(4)], axis=-1),
        np.stack([np.full((2, 2, 1), float(l + 1), dtype=np.float32) for l in range(4)], axis=-1),
    ]
    out_het_w4 = sim_het_w4.run(10, initial_states=x0_het_w4, monitors=[proj_het])
    for lane in range(4):
        out_lane = sim_het_w1.run(
            10,
            initial_states=[x0_het_w4[0][..., lane : lane + 1], x0_het_w4[1][..., lane : lane + 1]],
            monitors=[proj_het],
        )
        for si in range(2):
            t_w4, d_w4 = out_het_w4[0][si]
            t_w1, d_w1 = out_lane[0][si]
            assert d_w4.shape == (2, 1, 2, 4)
            np.testing.assert_allclose(t_w4, t_w1, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(d_w4[..., lane], d_w1[..., 0], rtol=1e-5, atol=1e-5)

    # 2. Merged same-dt subnets with host fallback (enable_kernel_monitors=False)
    sn_m0 = Subnetwork(
        name="m0",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        node_indices=np.array([0, 1]),
    ).configure()
    sn_m1 = Subnetwork(
        name="m1",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        node_indices=np.array([2, 3]),
    ).configure()
    ns_merged = NetworkSet(subnets=[sn_m0, sn_m1], projections=[]).configure()
    sim_m_w1 = be.compile(ns_merged, width=1)
    sim_m_w4 = be.compile(ns_merged, width=4)
    sim_m_w1.enable_kernel_monitors = False
    sim_m_w4.enable_kernel_monitors = False

    ga = monitors.GlobalAverage(period=1.0)
    sa = monitors.SpatialAverage(period=1.0)
    sa.spatial_mean = np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]], dtype=np.float64)
    proj_m = monitors.Projection(period=1.0, obsnoise=None)
    proj_m._gain = np.array([[1.0, 0.5, 0.2, 0.8]], dtype=np.float64)

    out_m_w4 = sim_m_w4.run(4, initial_states=x0_het_w4, monitors=[ga, sa, proj_m])
    for lane in range(4):
        out_m_l = sim_m_w1.run(
            4,
            initial_states=[x0_het_w4[0][..., lane : lane + 1], x0_het_w4[1][..., lane : lane + 1]],
            monitors=[ga, sa, proj_m],
        )
        for mi in range(3):
            t_w4, d_w4 = out_m_w4[mi][0]
            t_w1, d_w1 = out_m_l[mi][0]
            assert d_w4.shape[-1] == 4
            np.testing.assert_allclose(t_w4, t_w1, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(d_w4[..., lane], d_w1[..., 0], rtol=1e-5, atol=1e-5)
