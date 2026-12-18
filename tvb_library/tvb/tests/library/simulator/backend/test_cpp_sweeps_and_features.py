# -*- coding: utf-8 -*-
"""Parameter sweeps, SIMD lane invariance, notebook grid/sugar, and feature extraction for ``cpp``.

Covers:
- Batched SIMD sweeps (widths 1, 4, 8, 16), boundaries, clamps, stimuli, spatial params, and monitors.
- Python/SciPy and C++ batch/online feature semantics, non-finite isolation, and overflow guards.
- Notebook ``sweep(..., grid=True)`` expansion, parameter discovery, and ``SweepResult`` metadata.
- Override classification, derived-parameter recompute, Philox invariance, checkpoint split/resume, and multi-dt sweeps.
"""

from __future__ import annotations

import ast
import copy
import pathlib
import sys

import numpy as np
import pytest
from scipy import signal, sparse, stats
import scipy.sparse as sp

from tvb.datatypes import connectivity, equations, patterns
from tvb.datatypes.projections import (
    ProjectionMatrix,
    ProjectionSurfaceEEG,
    ProjectionSurfaceMEG,
    ProjectionSurfaceSEEG,
)
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsInternal, SensorsMEG
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.backend import mosaic_common
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.coupling import Kuramoto as KuramotoCfun
from tvb.simulator.mosaic.coupling import Linear, Linear as MosaicLinear
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
from tvb.simulator.mosaic.stimulus import Stim
from tvb.simulator.mosaic.stimulus_utils import pulse_stim
from tvb.simulator.integrators import (
    EulerDeterministic,
    EulerStochastic,
    HeunDeterministic,
    HeunStochastic,
)
from tvb.simulator.models.epileptor_rs import EpileptorRestingState
from tvb.simulator.models.gast_solla_kennedy import GastSollaKennedy
from tvb.simulator.models.hopfield import Hopfield
from tvb.simulator.models.infinite_theta import CoombesByrne, MontbrioPazoRoxin
from tvb.simulator.models.oscillator import Generic2dOscillator
from tvb.simulator.noise import Additive
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip(
        "_cpp.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp.ir

if not hasattr(ir, "SweepRunner") or not hasattr(ir, "classify_sweep_param"):
    pytest.skip(
        "_cpp.ir SweepRunner bindings not available in this build",
        allow_module_level=True,
    )

import tvb.simulator.backend.cpp as cpp_pkg
from tvb.simulator.backend.cpp import (
    CppBackend,
    backend as cpp_backend_mod,
    dfungen,
    features as feat,
    ir_adapters,
    notebook,
    notebook as nb,
)
from tvb.simulator.backend.cpp.ir_adapters import (
    _extract_sv_bounds,
    classify_sweep_override,
    lower_mosaic_network,
    lower_sweep_overrides,
    run_mosaic_slice,
    run_ir_sweep,
    run_ir_sweep_result,
)

from ._cpp_helpers import (
    DT_DEFAULT,
    make_parity_projection,
    mpr_subnetwork,
    run_python_network,
)


def _ns(coupling_scale=1.5):
    A = mpr_subnetwork("A", 3)
    B = mpr_subnetwork("B", 4)
    proj = make_parity_projection(A, B, 3, 4, scale=coupling_scale)
    ns = NetworkSet(subnets=[A, B], projections=[proj])
    ns.configure()
    return ns


def test_sweep_matches_single_runs():
    nstep = 30
    values = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0], np.float32)
    backend = CppBackend()

    result = backend.sweep(_ns(), {"coupling_scale": values}, nstep=nstep)
    assert result.tavg["B"].shape[0] == len(values)
    assert result.backend.startswith("cpp-simd")

    # per-point single runs must match the sweep lanes
    for k, v in enumerate(values):
        ns = _ns(coupling_scale=float(v))
        out = backend.run_network(ns, nstep)
        single_B = out[1][1]  # (n_samp, n_voi, n_nodes, 1)
        swept = result.tavg["B"][k]  # (n_samp, n_voi, n_nodes, 1)
        np.testing.assert_allclose(swept, single_B, rtol=1e-4, atol=1e-5)


def test_run_sweep_legacy_descriptor():
    nstep = 30
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0], np.float32)
    backend = CppBackend()
    out = backend.run_sweep(
        _ns(), values, nstep=nstep,
        sweep_descriptor=[{"type": "cfun", "projection": "A_to_B",
                           "param_idx": 0}],
    )
    assert len(out) == len(values)
    # compare against explicit single runs
    for k, v in enumerate(values):
        ns = _ns(coupling_scale=float(v))
        single = backend.run_network(ns, nstep)[1][1]
        np.testing.assert_allclose(out[k][1][1], single, rtol=1e-4, atol=1e-5)


def test_sweep_model_param():
    nstep = 30
    taus = np.array([0.8, 1.0, 1.2, 1.5], np.float32)
    backend = CppBackend()
    result = backend.sweep(_ns(), {"A.tau": taus}, nstep=nstep)
    for k, tv in enumerate(taus):
        ns = _ns()
        ns.subnets[0].model.tau = np.array([float(tv)])
        ns.subnets[0].model.configure()
        out = backend.run_network(ns, nstep)
        np.testing.assert_allclose(
            result.tavg["A"][k], out[0][1], rtol=1e-4, atol=1e-5)


def test_gast_solla_kennedy_boundaries_run_and_sweep():
    """GastSollaKennedy r >= 0, r_i >= 0 boundaries hold in run_network & sweep."""
    nstep = 30
    x0 = np.array(
        [
            [[0.02], [0.03]],
            [[-65.0], [-65.0]],
            [[0.0], [0.0]],
            [[0.5], [0.5]],
            [[0.02], [0.03]],
            [[-65.0], [-65.0]],
            [[0.0], [0.0]],
            [[22.0], [22.0]],
        ],
        dtype=np.float64,
    )

    def build(I_val=-30.0):
        model = GastSollaKennedy(
            I=np.array([I_val]),
            I_i=np.array([-20.0]),
            Delta=np.array([0.0]),
            Delta_i=np.array([0.0]),
            J_ff=np.array([25.0]),
            J_rf=np.array([100.0]),
            variables_of_interest=("r", "v", "r_i", "v_i"),
        )
        model.configure()
        sn = Subnetwork(
            name="G", model=model, scheme=HeunDeterministic(dt=0.1), nnodes=2,
        )
        sn.configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    cpp = CppBackend()

    # Single run_network parity + non-negativity
    py_out = run_python_network(build(), nstep, initial_states=[x0.copy()])
    cp_out = cpp.run_network(build(), nstep, initial_states=[x0.copy()])
    np.testing.assert_allclose(cp_out[0][1], py_out[0][1], rtol=1e-3, atol=1e-5)
    assert np.all(cp_out[0][1][:, 0] >= 0.0)
    assert np.all(cp_out[0][1][:, 2] >= 0.0)
    assert float(cp_out[0][1][:, 0].min()) == 0.0
    assert float(cp_out[0][1][:, 2].min()) == 0.0

    # Batched sweep parity (width=8 and width=1)
    currents = np.array([-40.0, -30.0, -20.0, -5.0], dtype=np.float32)
    py_refs = [
        run_python_network(build(float(c)), nstep, initial_states=[x0.copy()])[0][1]
        for c in currents
    ]
    for width in (1, 8):
        cp_sw = cpp.sweep(
            build(), {"G.I": currents}, nstep=nstep, width=width,
            initial_states=[x0.copy()],
        )
        for k, py_ref in enumerate(py_refs):
            np.testing.assert_allclose(
                cp_sw.tavg["G"][k], py_ref, rtol=1e-3, atol=1e-5,
            )
        assert np.all(cp_sw.tavg["G"][:, :, 0] >= 0.0)
        assert np.all(cp_sw.tavg["G"][:, :, 2] >= 0.0)


def test_custom_bounded_model_run_and_sweep():
    """Custom finite upper and lower state_variable_boundaries match pure-Python NetworkSet."""
    nstep = 25
    x0 = np.array([[[0.22], [-0.15]], [[-0.12], [-0.14]]], dtype=np.float64)

    def build(I_val=2.0):
        model = Generic2dOscillator(
            I=np.array([I_val]),
            d=np.array([0.5]),
            variables_of_interest=("V", "W"),
        )
        model.state_variable_boundaries = {
            "V": np.array([-0.2, 0.25]),
            "W": np.array([-0.15, 0.15]),
        }
        model.configure()
        sn = Subnetwork(
            name="B", model=model, scheme=HeunDeterministic(dt=0.1), nnodes=2,
        )
        sn.configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    cpp = CppBackend()

    py_out = run_python_network(build(), nstep, initial_states=[x0.copy()])
    cp_out = cpp.run_network(build(), nstep, initial_states=[x0.copy()])
    np.testing.assert_allclose(cp_out[0][1], py_out[0][1], rtol=1e-4, atol=1e-5)
    assert np.all(cp_out[0][1][:, 0] >= -0.2 - 1e-6)
    assert np.all(cp_out[0][1][:, 0] <= 0.25 + 1e-6)
    assert np.all(cp_out[0][1][:, 1] >= -0.15 - 1e-6)
    assert np.all(cp_out[0][1][:, 1] <= 0.15 + 1e-6)
    # Confirm bounds are actively clamped during the run.
    assert float(cp_out[0][1][:, 0].max()) == pytest.approx(0.25, abs=1e-6)
    assert float(cp_out[0][1][:, 1].min()) == pytest.approx(-0.15, abs=1e-6)

    currents = np.array([-2.0, 0.0, 1.0, 2.0], dtype=np.float32)
    cp_sw = cpp.sweep(
        build(), {"B.I": currents}, nstep=nstep,
        initial_states=[x0.copy()],
    )
    for k, curr in enumerate(currents):
        py_ref = run_python_network(
            build(float(curr)), nstep, initial_states=[x0.copy()],
        )[0][1]
        np.testing.assert_allclose(
            cp_sw.tavg["B"][k], py_ref, rtol=1e-4, atol=1e-5,
        )
    assert np.all(cp_sw.tavg["B"][:, :, 0] >= -0.2 - 1e-6)
    assert np.all(cp_sw.tavg["B"][:, :, 0] <= 0.25 + 1e-6)
    assert np.all(cp_sw.tavg["B"][:, :, 1] >= -0.15 - 1e-6)
    assert np.all(cp_sw.tavg["B"][:, :, 1] <= 0.15 + 1e-6)


@pytest.mark.parametrize("integ_cls", [HeunDeterministic, EulerDeterministic])
def test_integrator_clamps_run_and_sweep(integ_cls):
    """Explicit integrator state clamps match pure-Python NetworkSet in run_network & sweep."""
    nstep = 20
    clamp_val = -1.25
    x0 = np.array(
        [[[0.2], [0.4], [0.6]], [[0.0], [0.5], [-0.5]]], dtype=np.float64,
    )

    def build(tau_val=1.0):
        model = MontbrioPazoRoxin(tau=np.array([tau_val]))
        model.configure()
        scheme = integ_cls(dt=0.05)
        scheme.clamped_state_variable_indices = np.array([1], dtype=np.int32)
        scheme.clamped_state_variable_values = np.array([[clamp_val]])
        sn = Subnetwork(name="C", model=model, scheme=scheme, nnodes=3)
        sn.configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    cpp = CppBackend()

    py_out = run_python_network(build(), nstep, initial_states=[x0.copy()])
    cp_out = cpp.run_network(build(), nstep, initial_states=[x0.copy()])
    np.testing.assert_allclose(cp_out[0][1], py_out[0][1], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(cp_out[0][1][:, 1], clamp_val, atol=1e-6)

    taus = np.array([0.8, 1.0, 1.2, 1.5], dtype=np.float32)
    py_refs = [
        run_python_network(build(float(tv)), nstep, initial_states=[x0.copy()])[0][1]
        for tv in taus
    ]
    for width in (1, 8):
        cp_sw = cpp.sweep(
            build(), {"C.tau": taus}, nstep=nstep, width=width,
            initial_states=[x0.copy()],
        )
        for k, py_ref in enumerate(py_refs):
            np.testing.assert_allclose(
                cp_sw.tavg["C"][k], py_ref, rtol=1e-3, atol=1e-4,
            )
        np.testing.assert_allclose(
            cp_sw.tavg["C"][:, :, 1], clamp_val, atol=1e-6,
        )


def test_sweep_merge_guard_and_node_indices():
    """Verify sweep() merge_tavg behavior across heterogeneous VOIs, dt, and node_indices."""
    nstep = 10
    taus = np.array([0.9, 1.1], dtype=np.float32)
    cpp = CppBackend()

    def mk_sn(name, n_nodes, dt=DT_DEFAULT, voi=("r", "V"), node_idx=None, tau=1.0):
        model = MontbrioPazoRoxin(tau=np.array([tau]), variables_of_interest=voi)
        model.configure()
        sn = Subnetwork(
            name=name, model=model, scheme=HeunDeterministic(dt=dt), nnodes=n_nodes,
        )
        if node_idx is not None:
            sn.node_indices = np.asarray(node_idx, dtype=np.int64)
        sn.configure()
        return sn

    # 1. Heterogeneous VOI counts across >1 subnets -> merged_tavg is None.
    ns_het_voi = NetworkSet(
        subnets=[mk_sn("A", 2, voi=("r", "V")), mk_sn("B", 3, voi=("r",))],
        projections=[],
    )
    ns_het_voi.configure()
    cp_het = cpp.sweep(ns_het_voi, {"A.tau": taus}, nstep=nstep)
    assert cp_het.merged_tavg is None
    for k, tv in enumerate(taus):
        ns_single = NetworkSet(
            subnets=[mk_sn("A", 2, voi=("r", "V"), tau=float(tv)),
                     mk_sn("B", 3, voi=("r",))],
            projections=[],
        ).configure()
        single = cpp.run_network(ns_single, nstep)
        np.testing.assert_allclose(cp_het.tavg["A"][k], single[0][1], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(cp_het.tavg["B"][k], single[1][1], rtol=1e-4, atol=1e-5)

    # 2. Heterogeneous dt across >1 subnets -> merged_tavg is None.
    ns_het_dt = NetworkSet(
        subnets=[
            mk_sn("A", 2, dt=0.01, node_idx=[0, 1]),
            mk_sn("B", 2, dt=0.02, node_idx=[2, 3]),
        ],
        projections=[],
    )
    ns_het_dt.configure()
    cp_dt = cpp.sweep(ns_het_dt, {"A.tau": taus}, nstep=nstep)
    assert cp_dt.merged_tavg is None

    # 3. Homogeneous VOIs & equal dt with missing node_indices (none or partial):
    #    falls back to node concatenation.
    for idx_a, idx_b in [(None, None), ([0, 2], None)]:
        ns_no_idx = NetworkSet(
            subnets=[
                mk_sn("A", 2, node_idx=idx_a),
                mk_sn("B", 3, node_idx=idx_b),
            ],
            projections=[],
        )
        ns_no_idx.configure()
        cp_cat = cpp.sweep(ns_no_idx, {"A.tau": taus}, nstep=nstep)
        assert cp_cat.merged_tavg is not None
        assert cp_cat.merged_tavg.shape == (2, nstep, 2, 5, 1)
        expected_cat = np.concatenate([cp_cat.tavg["A"], cp_cat.tavg["B"]], axis=3)
        np.testing.assert_array_equal(cp_cat.merged_tavg, expected_cat)

    # 4. Mergeable subnets with complete node_indices scatter into connectome order.
    ns_merge = NetworkSet(
        subnets=[
            mk_sn("A", 2, node_idx=[0, 2]),
            mk_sn("B", 2, node_idx=[1, 3]),
        ],
        projections=[],
    )
    ns_merge.configure()
    cp_merged = cpp.sweep(ns_merge, {"A.tau": taus}, nstep=nstep)
    assert cp_merged.merged_tavg is not None
    assert cp_merged.merged_tavg.shape == (2, nstep, 2, 4, 1)
    np.testing.assert_array_equal(cp_merged.merged_tavg[:, :, :, [0, 2], :], cp_merged.tavg["A"])
    np.testing.assert_array_equal(cp_merged.merged_tavg[:, :, :, [1, 3], :], cp_merged.tavg["B"])


@pytest.mark.parametrize("stoch_cls", [HeunStochastic, EulerStochastic])
@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_sweep_stochastic_philox_widths_and_shared_noise(stoch_cls, width):
    """Stochastic sweeps succeed via Philox across W in {1,4,8,16} with distinct or shared seeds."""
    m_det = MontbrioPazoRoxin()
    m_det.configure()
    m_st = MontbrioPazoRoxin()
    m_st.configure()
    sn_det = Subnetwork(
        name="det", model=m_det, scheme=HeunDeterministic(dt=DT_DEFAULT), nnodes=2,
    ).configure()
    sn_st = Subnetwork(
        name="st", model=m_st,
        scheme=stoch_cls(dt=DT_DEFAULT, noise=Additive(nsig=np.array([1e-2]), noise_seed=123)),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn_det, sn_st], projections=[]).configure()

    backend = CppBackend()
    # Identical swept values across 4 lanes isolate RNG lane-seed behavior.
    same_vals = np.full(4, 1.0, dtype=np.float32)

    res_distinct = backend.sweep(ns, {"st.tau": same_vals}, nstep=20, width=width)
    assert np.isfinite(res_distinct.tavg["st"]).all()
    assert not np.allclose(res_distinct.tavg["st"][0], res_distinct.tavg["st"][1])

    res_shared = backend.sweep(
        ns, {"st.tau": same_vals}, nstep=20, width=width, shared_noise=True,
    )
    assert np.isfinite(res_shared.tavg["st"]).all()
    for lane in range(1, len(same_vals)):
        np.testing.assert_allclose(
            res_shared.tavg["st"][lane], res_shared.tavg["st"][0],
            rtol=1e-6, atol=1e-6,
        )

    # Explicit noise_seeds matching lanes 0 and 2 produces identical trajectories.
    res_seeded = backend.sweep(
        ns, {"st.tau": same_vals}, nstep=20, width=width,
        noise_seeds=np.array([99, 100, 99, 101], dtype=np.uint64),
    )
    np.testing.assert_allclose(
        res_seeded.tavg["st"][2], res_seeded.tavg["st"][0], rtol=1e-6, atol=1e-6,
    )
    assert not np.allclose(res_seeded.tavg["st"][1], res_seeded.tavg["st"][0])


@pytest.mark.parametrize("stoch_cls", [HeunStochastic, EulerStochastic])
def test_sweep_colored_ou_noise_and_run_sweep(stoch_cls):
    """Colored OU noise (ntau > 0) works in both sweep() and run_sweep()."""
    m = MontbrioPazoRoxin()
    m.configure()
    sn = Subnetwork(
        name="st", model=m,
        scheme=stoch_cls(
            dt=DT_DEFAULT,
            noise=Additive(nsig=np.array([1e-2]), ntau=0.5, noise_seed=77),
        ),
        nnodes=3,
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    backend = CppBackend()
    values = np.array([0.8, 1.0, 1.2, 1.4], dtype=np.float32)
    sw = backend.sweep(ns, {"st.tau": values}, nstep=25, width=4)
    assert np.isfinite(sw.tavg["st"]).all()
    assert sw.tavg["st"].shape == (4, 25, 2, 3, 1)

    rs = backend.run_sweep(
        ns, values, nstep=25, width=4,
        sweep_descriptor=[{"type": "model", "subnet": "st", "param": "tau"}],
    )
    assert len(rs) == 4
    for k in range(4):
        np.testing.assert_allclose(rs[k][0][1], sw.tavg["st"][k], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("width", [4, 16])
def test_sweep_width_4_and_16_deterministic_parity(width):
    """Deterministic sweeps at width=4 and width=16 match single run_network."""
    nstep = 25
    values = np.array([0.0, 0.5, 1.0, 1.5, 2.0], np.float32)
    backend = CppBackend()
    result = backend.sweep(_ns(), {"coupling_scale": values}, nstep=nstep, width=width)
    assert result.backend.startswith(f"cpp-simd(width={width}")
    for k, v in enumerate(values):
        single_B = backend.run_network(_ns(coupling_scale=float(v)), nstep)[1][1]
        np.testing.assert_allclose(result.tavg["B"][k], single_B, rtol=1e-4, atol=1e-5)


def test_sweep_with_stimuli_matches_single_runs():
    """Stimulated networks run inside sweep() and match per-point run_network."""
    from tvb.simulator.mosaic.stimulus_utils import sinusoid_stim

    nstep = 30
    taus = np.array([0.8, 1.0, 1.2, 1.4], dtype=np.float32)

    def build_stim_net(tau=1.0):
        A = mpr_subnetwork("A", 3)
        A.model.tau = np.array([tau])
        A.model.configure()
        B = mpr_subnetwork("B", 4)
        proj = make_parity_projection(A, B, 3, 4, scale=1.0)
        A.stimuli = [
            sinusoid_stim(
                A, amplitude=1.2, frequency=5.0, target_node=1,
                target_cvar=0, simulation_length=DT_DEFAULT * nstep,
            )
        ]
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    backend = CppBackend()
    sw = backend.sweep(build_stim_net(), {"A.tau": taus}, nstep=nstep, width=4)
    for k, tv in enumerate(taus):
        single = backend.run_network(build_stim_net(float(tv)), nstep)
        np.testing.assert_allclose(sw.tavg["A"][k], single[0][1], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(sw.tavg["B"][k], single[1][1], rtol=1e-4, atol=1e-5)


def test_sweep_monitor_modes_and_online_features():
    """sweep() supports raw, subsample, bold, bold_period, chunk_size, and online features."""
    from tvb.simulator.monitors import Bold, SubSample

    nstep = 60
    taus = np.array([0.8, 1.0, 1.2, 1.5], dtype=np.float32)
    backend = CppBackend()

    # 1. monitor="raw" with chunk_size > 1 emits full per-step raw stream + chunked tavg
    sw_raw = backend.sweep(
        _ns(), {"A.tau": taus}, nstep=nstep, monitor="raw", chunk_size=5, width=4,
    )
    assert sw_raw.tavg["A"].shape == (4, 12, 2, 3, 1)
    assert sw_raw.raw["A"].shape == (4, nstep, 2, 3, 1)

    # 2. monitor="subsample" with monitor_period=6
    sw_sub = backend.sweep(
        _ns(), {"A.tau": taus}, nstep=nstep, monitor="subsample",
        monitor_period=6, chunk_size=6, width=4,
    )
    assert sw_sub.raw["A"].shape == (4, nstep // 6, 2, 3, 1)
    single_sub = backend.run_network(
        _ns(), nstep, chunk_size=1, monitors=[SubSample(period=6 * DT_DEFAULT)],
    )
    np.testing.assert_allclose(sw_sub.raw["A"][1], single_sub[0][0][1], rtol=1e-4, atol=1e-5)

    # 3. monitor="bold" with bold_period=20*DT_DEFAULT (istep = 20 -> 3 samples at nstep=60)
    bp = 20.0 * DT_DEFAULT
    sw_bold = backend.sweep(
        _ns(), {"A.tau": taus}, nstep=nstep, monitor="bold", bold_period=bp, width=4,
    )
    assert sw_bold.tavg == {}
    assert sw_bold.bold["A"].shape == (4, 3, 2, 3, 1)
    assert sw_bold.times.shape == (3,)
    single_bold = backend.run_network(
        _ns(), nstep, monitors=[Bold(period=bp)],
    )
    np.testing.assert_allclose(sw_bold.bold["A"][1], single_bold[0][0][1], rtol=1e-4, atol=1e-5)

    # 4. monitor="features" with Tier-1 online features matches tavg SweepResult.features()
    tier1 = [
        "mean", "var", "std", "min", "max", "rms", "abs_energy", "average_power",
        "auc", "zero_crossing", "burstiness", "moments", "skewness", "kurtosis", "centroid",
    ]
    sw_tavg = backend.sweep(_ns(), {"A.tau": taus}, nstep=nstep, width=4)
    sw_feat = backend.sweep(
        _ns(), {"A.tau": taus}, nstep=nstep, monitor="features", features=tier1, width=4,
    )
    assert sw_feat.tavg == {}
    assert sw_feat.online_features is not None
    ref_feats = sw_tavg.features(tier1, svar=0, subnet="A")
    onl_feats = sw_feat.features(tier1, svar=0, subnet="A")
    for fn in tier1:
        np.testing.assert_allclose(
            onl_feats[fn], ref_feats[fn], rtol=1e-6, atol=1e-7, err_msg=fn,
        )


@pytest.mark.parametrize("ntau", [0.0, 0.5])
def test_philox_rng_snapshot_resume_parity(ntau):
    """CompiledCppSim with rng_mode='philox' reproduces continuous run across snapshot/resume."""
    def _build_ns():
        m = MontbrioPazoRoxin()
        m.configure()
        sn = Subnetwork(
            name="S", model=m,
            scheme=HeunStochastic(
                dt=DT_DEFAULT,
                noise=Additive(nsig=np.array([1e-2]), ntau=ntau, noise_seed=314),
            ),
            nnodes=3,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    backend = CppBackend()
    cont = backend.compile(_build_ns()).run(40, rng_mode="philox")

    sim = backend.compile(_build_ns())
    p1, snap = sim.run(17, return_snapshot=True, rng_mode="philox")
    p2 = sim.resume(snap, 23, rng_mode="philox")
    merged_d = np.concatenate([p1[0][1], p2[0][1]], axis=0)
    merged_t = np.concatenate([p1[0][0], p2[0][0]], axis=0)

    np.testing.assert_array_equal(merged_t, cont[0][0])
    np.testing.assert_allclose(merged_d, cont[0][1], rtol=1e-6, atol=1e-6)


def test_sigmoidal_jansen_rit_a_sweep_cfun_id_8():
    """Sweeping SigmoidalJansenRit.a preserves a*a scaling (cfun_id == 8) vs single runs."""
    import scipy.sparse as sp
    from tvb.simulator.mosaic.coupling import SigmoidalJansenRit

    nstep = 20
    a_vals = np.array([0.3, 0.56, 0.9, 1.2], dtype=np.float32)

    def build_sjr(a_val=0.56):
        A = mpr_subnetwork("A", 3)
        B = mpr_subnetwork("B", 3)
        W = np.eye(3, dtype=np.float32) * 0.5
        proj = InterProjection(
            source=A, target=B,
            source_cvar=np.array([0, 1], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(W), lengths=sp.csr_matrix(W * 2.0),
            cfun=SigmoidalJansenRit(a=np.array([a_val]), use_classic=True),
            scale=1.0, cv=1.0, dt=DT_DEFAULT,
        )
        return NetworkSet(subnets=[A, B], projections=[proj]).configure()

    backend = CppBackend()
    sw = backend.sweep(build_sjr(), {"A_to_B.a": a_vals}, nstep=nstep, width=4)
    for k, av in enumerate(a_vals):
        single = backend.run_network(build_sjr(float(av)), nstep)
        np.testing.assert_allclose(sw.tavg["B"][k], single[1][1], rtol=1e-4, atol=1e-5)


def test_spatial_per_node_params_mpr_run_and_sweep():
    """Per-node spatial parameters on MontbrioPazoRoxin match pure-Python NetworkSet
    in both run_network() and sweep(), including non-swept subnets/params."""
    nstep = 25

    def build(tau=1.0, delta=1.0, col_shapes=False):
        eta_a = np.array([-7.0, -4.5, -2.0])
        I_a = np.array([[0.1], [0.5], [0.9]])
        eta_b = np.array([-6.0, -3.5, -1.5, 0.0])
        I_b = np.array([[0.0, 0.2, 0.4, 0.6]])
        if col_shapes:
            eta_a = eta_a[:, None]
            eta_b = eta_b[:, None]
            I_b = I_b.reshape(-1, 1)
        m_a = MontbrioPazoRoxin(
            tau=np.array([tau]),
            Delta=np.array([delta]),
            eta=eta_a,
            I=I_a,
        )
        m_a.configure()
        m_b = MontbrioPazoRoxin(
            eta=eta_b,
            I=I_b,
        )
        m_b.configure()
        sn_a = Subnetwork(
            name="A", model=m_a, scheme=HeunDeterministic(dt=DT_DEFAULT), nnodes=3,
        ).configure()
        sn_b = Subnetwork(
            name="B", model=m_b, scheme=HeunDeterministic(dt=DT_DEFAULT), nnodes=4,
        ).configure()
        proj = make_parity_projection(sn_a, sn_b, 3, 4, scale=1.2)
        ns = NetworkSet(subnets=[sn_a, sn_b], projections=[proj])
        ns.configure()
        return ns

    cpp = CppBackend()

    py_out = run_python_network(build(col_shapes=True), nstep)
    cp_out = cpp.run_network(build(), nstep)
    for si in range(2):
        np.testing.assert_allclose(cp_out[si][1], py_out[si][1], rtol=1e-3, atol=1e-4)
        # Spatial heterogeneity must cause nodes to diverge from node 0.
        assert not np.allclose(cp_out[si][1][:, :, 0], cp_out[si][1][:, :, -1])

    taus = np.array([0.8, 1.0, 1.3], dtype=np.float32)
    deltas = np.array([0.8, 1.0, 1.2], dtype=np.float32)
    cp_sw = cpp.sweep(
        build(), {"A.tau": taus, "A.Delta": deltas}, nstep=nstep,
    )
    for k, (tv, dv) in enumerate(zip(taus, deltas)):
        py_ref = run_python_network(
            build(tau=float(tv), delta=float(dv), col_shapes=True), nstep,
        )
        for si, name in enumerate(("A", "B")):
            np.testing.assert_allclose(
                cp_sw.tavg[name][k], py_ref[si][1], rtol=1e-3, atol=1e-4,
            )
    for name in ("A", "B"):
        assert not np.allclose(
            cp_sw.tavg[name][0, :, :, 0], cp_sw.tavg[name][0, :, :, -1],
        )


def test_spatial_per_node_params_generic_models_and_mismatch():
    """Per-node spatial params work for generic models (CoombesByrne, GastSollaKennedy)
    and reject mismatched parameter lengths with ValueError."""
    nstep = 20
    cpp = CppBackend()

    def build_cb(k_val=1.0, col_shapes=False):
        eta = np.array([-2.5, 0.0, 2.5])
        if col_shapes:
            eta = eta[:, None]
        m = CoombesByrne(k=np.array([k_val]), eta=eta)
        m.configure()
        sn = Subnetwork(
            name="CB", model=m, scheme=HeunDeterministic(dt=DT_DEFAULT), nnodes=3,
        ).configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    py_cb = run_python_network(build_cb(col_shapes=True), nstep)
    cp_cb = cpp.run_network(build_cb(), nstep)
    np.testing.assert_allclose(cp_cb[0][1], py_cb[0][1], rtol=1e-3, atol=1e-4)
    assert not np.allclose(cp_cb[0][1][:, :, 0], cp_cb[0][1][:, :, 2])

    ks = np.array([0.5, 1.0, 1.5], dtype=np.float32)
    cp_cb_sw = cpp.sweep(build_cb(), {"CB.k": ks}, nstep=nstep)
    for k_idx, kv in enumerate(ks):
        py_ref = run_python_network(
            build_cb(k_val=float(kv), col_shapes=True), nstep,
        )[0][1]
        np.testing.assert_allclose(
            cp_cb_sw.tavg["CB"][k_idx], py_ref, rtol=1e-3, atol=1e-4,
        )
    assert not np.allclose(
        cp_cb_sw.tavg["CB"][0, :, :, 0], cp_cb_sw.tavg["CB"][0, :, :, 2],
    )

    def build_gsk(col_shapes=False):
        I_vec = np.array([-25.0, -5.0, 10.0])
        if col_shapes:
            I_vec = I_vec[:, None]
        m = GastSollaKennedy(
            I=I_vec,
            variables_of_interest=("r", "v"),
        )
        m.configure()
        sn = Subnetwork(
            name="GSK", model=m, scheme=HeunDeterministic(dt=0.01), nnodes=3,
        ).configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    py_gsk = run_python_network(build_gsk(col_shapes=True), 10)
    cp_gsk = cpp.run_network(build_gsk(), 10)
    np.testing.assert_allclose(cp_gsk[0][1], py_gsk[0][1], rtol=1e-3, atol=1e-4)
    assert not np.allclose(cp_gsk[0][1][:, :, 0], cp_gsk[0][1][:, :, 2])

    # Mismatched length (2 != 1 and != 3) must fail loudly.
    m_bad = MontbrioPazoRoxin(eta=np.array([-5.0, -2.0]))
    m_bad.configure()
    sn_bad = Subnetwork(
        name="bad", model=m_bad, scheme=HeunDeterministic(dt=DT_DEFAULT), nnodes=3,
    ).configure()
    ns_bad = NetworkSet(subnets=[sn_bad], projections=[])
    ns_bad.configure()
    with pytest.raises(ValueError, match="eta"):
        cpp.compile(ns_bad)


def test_unsupported_model_flag_modes_rejected():
    """v2 IR supports Hopfield(dynamic=0/1) and EpileptorRestingState(modification=False/True) with Python parity."""
    cpp = CppBackend()

    cases = [
        ("Hopfield(dynamic=1)", lambda: Hopfield(dynamic=np.array([1]))),
        ("Hopfield(dynamic=0)", lambda: Hopfield(dynamic=np.array([0]))),
        (
            "EpileptorRestingState(modification=True)",
            lambda: EpileptorRestingState(modification=np.array([True])),
        ),
        (
            "EpileptorRestingState(modification=False)",
            lambda: EpileptorRestingState(modification=np.array([False])),
        ),
    ]
    for label, make_model in cases:
        def _build():
            m = make_model()
            m.configure()
            sn = Subnetwork(
                name="S", model=m, scheme=HeunDeterministic(dt=DT_DEFAULT), nnodes=2,
            ).configure()
            return NetworkSet(subnets=[sn], projections=[]).configure()

        compiled = cpp.compile(_build())
        cp_out = compiled.run(10)
        py_out = run_python_network(_build(), 10)
        np.testing.assert_allclose(
            cp_out[0][1], py_out[0][1], rtol=1e-3, atol=1e-4, err_msg=label
        )


def test_kuramoto_cfun_inv_N_lowering():
    """Kuramoto cfun lowers inv_N = 1.0 / len(source_cvar) in IR ProjectionSpec."""
    import scipy.sparse as sp

    A = mpr_subnetwork("A", 3)
    B = mpr_subnetwork("B", 3)
    W = np.eye(3, dtype=np.float32)
    proj = InterProjection(
        source=A, target=B,
        source_cvar=np.array([0, 1], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(W),
        lengths=sp.csr_matrix(W),
        cfun=KuramotoCfun(a=np.array([2.5])),
        scale=1.0, cv=1.0, dt=DT_DEFAULT,
    )
    ns = NetworkSet(subnets=[A, B], projections=[proj]).configure()
    compiled = CppBackend().compile(ns)
    assert len(compiled._net_spec.projections) == 1
    pspec = compiled._net_spec.projections[0]
    assert len(pspec.channels) == 2
    np.testing.assert_allclose(pspec.coupling_params[:2], [2.5, 0.5], rtol=0, atol=0)


@pytest.mark.parametrize("dt_val,exact_grid", [(0.125, True), (DT_DEFAULT, False)])
def test_sweep_times_match_run_network(dt_val, exact_grid):
    """sweep().times and run_sweep() times match run_network()[0][0] and expected dt grid."""
    nstep = 15
    taus = np.array([0.8, 1.2], dtype=np.float32)

    def build(tau=1.0):
        m = MontbrioPazoRoxin(tau=np.array([tau]))
        m.configure()
        sn = Subnetwork(
            name="A", model=m, scheme=HeunDeterministic(dt=dt_val), nnodes=2,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    cpp = CppBackend()

    cp_single = cpp.run_network(build(0.8), nstep)
    cp_sw = cpp.sweep(build(), {"A.tau": taus}, nstep=nstep)
    cp_rs = cpp.run_sweep(
        build(), taus, nstep=nstep,
        sweep_descriptor=[{"type": "model", "subnet": "A", "param": "tau"}],
    )
    expected_times = np.arange(1, nstep + 1, dtype=np.float64) * float(np.float32(dt_val))

    np.testing.assert_array_equal(cp_sw.times, cp_single[0][0])
    np.testing.assert_array_equal(cp_rs[0][0][0], cp_single[0][0])
    assert cp_sw.times[0] == pytest.approx(dt_val, rel=1e-6)
    if exact_grid:
        np.testing.assert_array_equal(cp_sw.times, expected_times)
    else:
        np.testing.assert_allclose(cp_sw.times, expected_times, rtol=1e-6, atol=1e-7)


_ONLINE_FEATURES = [
    "mean", "var", "std", "min", "max", "rms", "abs_energy", "average_power",
    "auc", "zero_crossing", "burstiness", "moments", "skewness", "kurtosis",
    "centroid",
]


def _ref_entropy(x_1d, bins=20):
    lo = np.min(x_1d)
    hi = np.max(x_1d)
    rng = 1.0 if hi == lo else (hi - lo)
    idx = np.clip(((x_1d - lo) / rng * bins).astype(np.int64), 0, bins - 1)
    _, counts = np.unique(idx, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p + 1e-15)))


class TestPythonFeatureSemantics:
    def test_all_features_rank1_rank2_rank3(self):
        rng = np.random.default_rng(11)
        for shape in [(200,), (200, 4), (200, 3, 2)]:
            ts = rng.standard_normal(shape) * 2.0 + 0.5
            for name in sorted(feat.FEATURES):
                val = feat.compute_feature(ts, name, fs=20.0, use_cpp=False)
                assert np.isfinite(val).all(), f"{name} on shape {shape}"
                expected_leading = (1,) if len(shape) == 1 else shape[1:]
                if name in ("moments", "spectrum_moments"):
                    assert val.shape == (5,) + expected_leading
                elif name == "spectrum_stats":
                    assert val.shape == (3,) + expected_leading
                elif name == "psd_raw":
                    n_freq = min(256, shape[0]) // 2 + 1
                    assert val.shape == (1 + expected_leading[0],) + expected_leading[1:] + (n_freq,)
                else:
                    assert val.shape == expected_leading

    def test_calc_centroid_rank3_broadcast_fix(self):
        rng = np.random.default_rng(21)
        ts = rng.standard_normal((150, 4, 3))
        got = feat.calc_centroid(ts)
        assert got.shape == (4, 3)
        idx = np.arange(150, dtype=np.float64)
        for r in range(4):
            for m in range(3):
                s = ts[:, r, m]
                den = np.sum(np.abs(s))
                expected = np.sum(idx * s) / den
                assert np.isclose(got[r, m], expected, rtol=1e-12, atol=1e-12)

    def test_exact_formulas_rank2(self):
        rng = np.random.default_rng(42)
        ts = rng.standard_normal((300, 5)) * 1.7 - 0.4
        ts[10, 0] = -0.0
        ts[11, 0] = +0.0

        assert np.allclose(feat.compute_feature(ts, "mean", use_cpp=False), ts.mean(axis=0))
        assert np.allclose(feat.compute_feature(ts, "var", use_cpp=False), ts.var(axis=0, ddof=0))
        assert np.allclose(feat.compute_feature(ts, "std", use_cpp=False), ts.std(axis=0, ddof=0))
        assert np.allclose(feat.compute_feature(ts, "min", use_cpp=False), ts.min(axis=0))
        assert np.allclose(feat.compute_feature(ts, "max", use_cpp=False), ts.max(axis=0))
        assert np.allclose(feat.compute_feature(ts, "rms", use_cpp=False), np.sqrt(np.mean(ts ** 2, axis=0)))
        assert np.allclose(feat.compute_feature(ts, "abs_energy", use_cpp=False), np.sum(ts ** 2, axis=0))
        assert np.allclose(feat.compute_feature(ts, "average_power", use_cpp=False), np.mean(ts ** 2, axis=0))
        assert np.allclose(feat.compute_feature(ts, "auc", use_cpp=False), np.sum(ts, axis=0) / ts.shape[0])
        assert np.allclose(feat.compute_feature(ts, "median", use_cpp=False), np.median(ts, axis=0))
        assert np.allclose(
            feat.compute_feature(ts, "mad", use_cpp=False),
            np.mean(np.abs(ts - ts.mean(axis=0, keepdims=True)), axis=0),
        )
        assert np.allclose(
            feat.compute_feature(ts, "median_abs_dev", use_cpp=False),
            np.median(np.abs(ts - np.median(ts, axis=0, keepdims=True)), axis=0),
        )
        assert np.allclose(
            feat.compute_feature(ts, "iqr", use_cpp=False),
            np.percentile(ts, 75, axis=0) - np.percentile(ts, 25, axis=0),
        )
        assert np.allclose(
            feat.compute_feature(ts, "skewness", use_cpp=False),
            stats.skew(ts, axis=0, bias=True),
        )
        assert np.allclose(
            feat.compute_feature(ts, "kurtosis", use_cpp=False),
            stats.kurtosis(ts, axis=0, fisher=True, bias=True),
        )
        zc_ref = np.sum(np.signbit(ts[:-1]) != np.signbit(ts[1:]), axis=0).astype(np.float64)
        assert np.allclose(feat.compute_feature(ts, "zero_crossing", use_cpp=False), zc_ref)

        ent_ref = np.array([_ref_entropy(ts[:, i], bins=20) for i in range(5)])
        assert np.allclose(feat.compute_feature(ts, "entropy", use_cpp=False), ent_ref)

        # Banded spectrum_auc
        fs = 100.0
        freqs, psd = signal.welch(ts.T, fs=fs, nperseg=256, detrend=False)
        mask = (freqs >= 5.0) & (freqs <= 20.0)
        assert np.allclose(
            feat.compute_feature(ts, "spectrum_auc", fs=fs, lo=5.0, hi=20.0, use_cpp=False),
            np.sum(psd[:, mask], axis=-1),
        )

    def test_constant_zero_nan_empty_edge_cases(self):
        zeros = np.zeros((64, 3))
        assert np.allclose(feat.compute_feature(zeros, "centroid", use_cpp=False), 0.0)
        assert np.allclose(feat.compute_feature(zeros, "burstiness", use_cpp=False), 0.0)
        assert np.isnan(feat.compute_feature(zeros, "skewness", use_cpp=False)).all()
        assert np.isnan(feat.compute_feature(zeros, "kurtosis", use_cpp=False)).all()

        bad = np.ones((32, 2))
        bad[5, 1] = np.nan
        got_bad = feat.compute_feature(bad, "mean", use_cpp=False)
        assert got_bad.shape == (2,)
        assert np.isclose(got_bad[0], 1.0)
        assert np.isnan(got_bad[1])

        empty = np.empty((0, 2))
        assert np.isnan(feat.compute_feature(empty, "mean", use_cpp=False))

    def test_single_welch_pass_for_multiple_spectral_features(self, monkeypatch):
        calls = []
        orig_welch = signal.welch

        def counting_welch(*args, **kwargs):
            calls.append(1)
            return orig_welch(*args, **kwargs)

        monkeypatch.setattr(signal, "welch", counting_welch)
        ts = np.random.default_rng(3).standard_normal((300, 4))
        spec_names = ["psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments"]

        res = dict(feat.compute_features(ts, spec_names, fs=50.0, use_cpp=False))
        assert len(calls) == 1
        for k in spec_names:
            assert np.allclose(res[k], feat.compute_feature(ts, k, fs=50.0, use_cpp=False))

        calls.clear()
        tab = feat.feature_table(ts, features=spec_names, fs=50.0, use_cpp=False)
        assert len(calls) == 1
        assert tab.shape[0] == 4

    def test_mocked_cpp_dispatch_reshapes_cleanly(self, monkeypatch):
        ts = np.random.default_rng(9).standard_normal((200, 3, 2))
        names = ["mean", "moments", "spectrum_stats", "psd_raw"]
        py_res = dict(feat.compute_features(ts, names, fs=25.0, use_cpp=False))

        called = {}

        def fake_cpp(flat, req_names, fs=1.0, bins=20, order=4, lo=None, hi=None):
            called["shape"] = flat.shape
            called["names"] = list(req_names)
            freqs, psd = signal.welch(flat, fs=fs, nperseg=min(256, flat.shape[1]), detrend=False)
            return {
                "mean": py_res["mean"].ravel(),
                "moments": py_res["moments"].reshape(5, -1),
                "spectrum_stats": py_res["spectrum_stats"].reshape(3, -1),
                "psd_raw": (freqs, psd),
            }

        monkeypatch.setattr(feat, "_get_cpp_compute_features", lambda: fake_cpp)
        cpp_res = dict(feat.compute_features(ts, names, fs=25.0))
        assert called["shape"] == (6, 200)
        assert called["names"] == names
        for k in names:
            assert cpp_res[k].shape == py_res[k].shape
            assert np.allclose(cpp_res[k], py_res[k])


class TestCppFeaturesParity:
    @pytest.mark.parametrize("n_time", [200, 300])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_cpp_batch_features_parity(self, n_time, dtype):
        if not hasattr(_cpp, "compute_features"):
            pytest.skip("_cpp.compute_features not bound yet (Wave 2)")

        rng = np.random.default_rng(123)
        ts = (rng.standard_normal((n_time, 3, 2)) * 2.5 - 0.3).astype(dtype)
        all_names = sorted(feat.FEATURES.keys())

        cpp_res = dict(feat.compute_features(ts, all_names, fs=40.0, use_cpp=True))
        py_res = dict(feat.compute_features(ts, all_names, fs=40.0, use_cpp=False))

        for k in all_names:
            assert cpp_res[k].shape == py_res[k].shape, k
            assert np.allclose(cpp_res[k], py_res[k], rtol=1e-10, atol=1e-11, equal_nan=True), k

        # Banded spectrum_auc + custom bins/order
        band_cpp = feat.compute_feature(ts, "spectrum_auc", fs=40.0, lo=2.0, hi=12.0, use_cpp=True)
        band_py = feat.compute_feature(ts, "spectrum_auc", fs=40.0, lo=2.0, hi=12.0, use_cpp=False)
        assert np.allclose(band_cpp, band_py, rtol=1e-10, atol=1e-11)

    def test_cpp_online_feature_accum_parity(self):
        if not hasattr(_cpp, "OnlineFeatureAccum"):
            pytest.skip("_cpp.OnlineFeatureAccum not bound yet (Wave 2)")

        rng = np.random.default_rng(77)
        ts = rng.standard_normal((250, 2, 4, 8), dtype=np.float32) * 3.0 + 0.5
        acc = _cpp.OnlineFeatureAccum(8)
        acc.reset(2, 4, 0.1)
        for t in range(ts.shape[0]):
            acc.update(ts[t])
        got_map = acc.finalize(_ONLINE_FEATURES)
        py_res = dict(feat.compute_features(ts, _ONLINE_FEATURES, use_cpp=False))
        for k in _ONLINE_FEATURES:
            assert np.allclose(got_map[k], py_res[k], rtol=1e-10, atol=1e-11, equal_nan=True), k


def _build_grid_coupled_net(n=2):
    subnets = []
    for name in ("A", "B"):
        model = MontbrioPazoRoxin()
        model.configure()
        subnets.append(Subnetwork(name=name, model=model,
                                  scheme=HeunDeterministic(dt=0.1), nnodes=n))
    proj = InterProjection(
        source=subnets[0], target=subnets[1], source_cvar=np.array([0], np.int32),
        target_cvar=np.array([0], np.int32),
        weights=sparse.csr_matrix(np.full((n, n), 0.01) - np.eye(n) * 0.01),
        lengths=sparse.csr_matrix((n, n)), cv=1.0, dt=0.1, scale=2.0, cfun=Linear())
    ns = NetworkSet(subnets=subnets, projections=[proj])
    ns.configure()
    return ns


def test_grid_matches_explicit_zipped_sweep():
    ns = _build_grid_coupled_net(n=2)
    initial = [np.zeros((2, 2, 1), dtype=np.float32) for _ in range(2)]
    kwargs = dict(workers=1, width=4, initial_states=initial, features=["mean"])
    grid = nb.sweep(ns, 12, grid=True, coupling_scale=[0.5, 1.0],
                    **{"A.eta": [0.1, 0.2, 0.3]}, **kwargs)
    zipped = nb.sweep(ns, 12, coupling_scale=[0.5, 0.5, 0.5, 1, 1, 1],
                      **{"A.eta": [0.1, 0.2, 0.3, 0.1, 0.2, 0.3]}, **kwargs)
    assert grid.param_keys == ["coupling_scale", "A.eta"]
    np.testing.assert_array_equal(grid.sweep_values, zipped.sweep_values)
    np.testing.assert_allclose(grid.merged_tavg, zipped.merged_tavg, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(grid.online_features["A"]["mean"], zipped.online_features["A"]["mean"],
                               rtol=1e-6, atol=1e-7)


def test_grid_dataframe_keeps_parameter_order():
    pytest.importorskip("pandas")
    ns = _build_grid_coupled_net()
    grid = nb.sweep(ns, 4, workers=1, width=4, grid=True,
                    coupling_scale=[0.5, 1.0], **{"A.eta": [0.1, 0.2]})
    df = grid.to_dataframe()
    np.testing.assert_array_equal(df[grid.param_keys].to_numpy(), grid.sweep_values)


def test_default_zip_and_grid_single_parameter():
    ns = _build_grid_coupled_net(n=2)
    params = {"A.eta": [0.1, 0.2]}
    zipped = nb.sweep(ns, 4, workers=1, width=1, **params)
    grid = nb.sweep(ns, 4, workers=1, width=1, grid=True, **params)
    np.testing.assert_array_equal(zipped.sweep_values, grid.sweep_values)
    with pytest.raises(ValueError, match="same length"):
        nb.sweep(ns, 4, workers=1, coupling_scale=[0.5], **params)


@pytest.mark.parametrize("values", [[], [[1, 2]], 1])
def test_grid_rejects_non_vector_or_empty(values):
    with pytest.raises(ValueError, match="nonempty 1-D"):
        nb.sweep(None, grid=True, **{"A.eta": values})


def test_grid_expansion_order_and_auto_width(monkeypatch):
    captured = {}
    def sweep(self, network_set, params, **kwargs):
        captured.update(params=params, kwargs=kwargs)
        return params
    monkeypatch.setattr(nb.CppBackend, "sweep", sweep)
    monkeypatch.setattr(nb, "default_width", lambda n, ns: captured.setdefault("n", n) and 4)
    nb.sweep(None, grid=True, first=[1, 2], second=[3, 4, 5], third=[6, 7])
    assert captured["n"] == 12
    assert list(captured["params"]) == ["first", "second", "third"]
    np.testing.assert_array_equal(np.column_stack(list(captured["params"].values())),
        [[a, b, c] for a in [1, 2] for b in [3, 4, 5] for c in [6, 7]])


def _build_sugar_coupled_net(n=6):
    def subnet(name):
        m = MontbrioPazoRoxin(); m.configure()
        return Subnetwork(name=name, model=m,
                          scheme=HeunDeterministic(dt=0.1), nnodes=n)
    A, B = subnet("A"), subnet("B")
    w = sparse.csr_matrix(np.full((n, n), 0.01, np.float64) - np.eye(n) * 0.01)
    proj = InterProjection(
        source=A, target=B, source_cvar=np.array([0], np.int32),
        target_cvar=np.array([0], np.int32), weights=w,
        lengths=sparse.csr_matrix(np.zeros((n, n))), cv=1.0, dt=0.1,
        scale=2.0, cfun=Linear())
    ns = NetworkSet(subnets=[A, B], projections=[proj])
    ns.configure()
    return ns


class TestNotebookSweep:
    def test_width_constraint(self, monkeypatch):
        assert nb._VALID_WIDTHS == (1, 4, 8, 16)
        for n in (1, 5, 20, 500, 20000):
            w = nb.default_width(n, None)
            assert w in nb._VALID_WIDTHS

        monkeypatch.setattr(sys, "platform", "emscripten")
        assert nb.default_width(16, None) == 4
        assert nb._default_workers() == 1

        monkeypatch.setattr(sys, "platform", "linux")
        for arch, expected in (("arm64", 4), ("aarch64", 4), ("x86_64", 8)):
            monkeypatch.setattr(nb.platform, "machine", lambda a=arch: a)
            assert nb.default_width(16, None) == expected

    @pytest.mark.parametrize("bad_width", [3, 7, True])
    def test_bad_width_rejected(self, bad_width):
        # a valid sweep must be supplied: the missing-parameter check fires
        # before the width validation, and an empty sweep would raise the
        # wrong error (masking a width regression)
        with pytest.raises(ValueError, match="width"):
            nb.sweep(_build_sugar_coupled_net(), 10, **{"A.eta": [0.1, 0.2]},
                     width=bad_width)

    def test_helpful_error_lists_params(self):
        with pytest.raises(ValueError) as e:
            nb.sweep(_build_sugar_coupled_net(), 10, nonsense=[1.0, 2.0])
        msg = str(e.value)
        assert "A.eta" in msg or "A.tau" in msg

    def test_multidim_sweep_shapes(self):
        ns = _build_sugar_coupled_net()
        res = nb.sweep(ns, 100, coupling_scale=np.linspace(0.5, 2.0, 6),
                       **{"A.eta": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}, workers=2)
        assert res.param_keys == ["coupling_scale", "A.eta"]
        assert res.sweep_values.shape == (6, 2)
        assert res.tavg["A"].shape[:1] == (6,)

    def test_features_shapes(self):
        ns = _build_sugar_coupled_net()
        res = nb.sweep(ns, 60, coupling_scale=np.linspace(0.5, 2.0, 4), workers=2)
        f = res.features(["mean", "std"], fs=10.0, svar=0, subnet="A")
        for k, a in f.items():
            assert np.asarray(a).shape == (4, 6)
        assert np.isfinite(f["mean"]).all()
        assert np.isfinite(f["std"]).all()


class TestFeatures:
    def test_univariate_correctness(self):
        rng = np.random.default_rng(3)
        t = rng.standard_normal((400, 2))           # (samples, node)
        for k in ("mean", "max", "std", "rms"):
            got = np.asarray(feat.compute_feature(t, k))
            assert np.allclose(got, {
                "mean": t.mean(0), "max": t.max(0), "std": t.std(0),
                "rms": np.sqrt((t ** 2).mean(0)),
            }[k], rtol=1e-6)

    def test_constant_series_diagnostics(self):
        c = np.full((200, 3), 5.0)
        assert np.allclose(feat.compute_feature(c, "mean"), 5.0)
        assert np.allclose(feat.compute_feature(c, "std"), 0.0)
        assert np.allclose(feat.compute_feature(c, "zero_crossing"), 0.0)

    def test_time_first_multi_leading(self):
        t = np.random.default_rng(2).standard_normal((200, 4, 2))  # s x node x mode
        v = np.asarray(feat.compute_feature(t, "std"))
        assert v.shape == (4, 2)

    def test_feature_table(self):
        t = np.random.default_rng(0).standard_normal((500, 3))
        tab = feat.feature_table(t, fs=10.0)
        assert tab.shape == (3, len(feat.FEATURES) - 4)  # scalar features only
        assert np.isfinite(tab).all()

    def test_all_features_finite(self):
        t = np.random.default_rng(1).standard_normal((256, 2))
        for name in sorted(feat.FEATURES):
            v = np.asarray(feat.compute_feature(t, name, fs=10.0))
            assert np.isfinite(v).all(), name

    def test_feature_table_multimode_rows(self):
        # (samples, 3 regions, 2 modes): scalar features return (3, 2), which
        # is the region-mode row space (NOT components-first) — the table
        # must keep 6 rows so mixed lists concatenate instead of raising or
        # transposing mean into 2 bogus rows
        t = np.random.default_rng(5).standard_normal((256, 3, 2))
        tab = feat.feature_table(t, features=["mean", "moments", "psd_raw"],
                                 fs=10.0)
        assert tab.shape[0] == 6
        assert np.allclose(tab[:, 0], t.mean(axis=0).ravel())
        assert np.isfinite(tab).all()


def _make_multirate_network(
    *,
    fast_a: float = 0.5,
    inter_a: float = 0.25,
    inter_scale: float = 1.0,
    stim_scale: float = 1.0,
    with_stim: bool = True,
    stochastic: bool = False,
    nsig: float = 0.03,
    seed: int = 42,
    dt_fast: float = 0.05,
    dt_slow: float = 0.10,
    nstep: int = 80,
) -> tuple[NetworkSet, list]:
    """Build a 2-subnet multi-rate delayed mosaic network (K_fast=1, K_slow=2)."""
    m_fast = models.Generic2dOscillator(
        a=np.array([fast_a]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        I=np.array([0.0]),
    )
    m_fast.configure()

    m_slow = models.Generic2dOscillator(
        a=np.array([0.35]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        I=np.array([0.0]),
    )
    m_slow.configure()

    if stochastic:
        nz_fast = noise.Additive(nsig=np.array([nsig]), noise_seed=seed)
        nz_slow = noise.Additive(nsig=np.array([nsig]), noise_seed=seed + 100)
        sch_fast = integrators.HeunStochastic(dt=dt_fast, noise=nz_fast)
        sch_slow = integrators.HeunStochastic(dt=dt_slow, noise=nz_slow)
    else:
        sch_fast = integrators.HeunDeterministic(dt=dt_fast)
        sch_slow = integrators.HeunDeterministic(dt=dt_slow)

    sn_fast = Subnetwork(name="fast", model=m_fast, scheme=sch_fast, nnodes=3)
    sn_slow = Subnetwork(name="slow", model=m_slow, scheme=sch_slow, nnodes=2)

    w_fast_intra = np.array(
        [
            [0.0, 0.35, 0.15],
            [0.25, 0.0, 0.40],
            [0.30, 0.20, 0.0],
        ],
        dtype=np.float32,
    )
    l_fast_intra = np.array(
        [
            [0.0, 1.0, 2.0],
            [2.0, 0.0, 1.0],
            [1.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    ) * float(dt_fast)
    sn_fast.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_fast_intra),
            lengths=sp.csr_matrix(l_fast_intra),
            cfun=mosaic_coupling.Linear(a=np.array([0.12]), b=np.array([0.0])),
            scale=1.0,
            cv=1.0,
            dt=dt_fast,
        )
    ]

    w_slow_intra = np.array([[0.0, 0.3], [0.45, 0.0]], dtype=np.float32)
    l_slow_intra = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32) * float(dt_slow)
    sn_slow.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_slow_intra),
            lengths=sp.csr_matrix(l_slow_intra),
            cfun=mosaic_coupling.Linear(a=np.array([0.10]), b=np.array([0.0])),
            scale=1.0,
            cv=1.0,
            dt=dt_slow,
        )
    ]

    if with_stim:
        temporal = equations.Sinusoid(parameters={"amp": 0.45, "frequency": 0.08})
        pat = patterns.StimuliRegion.from_weights(
            weight=np.array([0.5, 0.25, 0.75], dtype=np.float64),
            temporal=temporal,
        )
        stim = Stim(
            target=sn_fast,
            stimulus=pat,
            target_cvar=np.array([0], dtype=np.int_),
            projection_scale=float(stim_scale),
        )
        sn_fast.stimuli = [stim]

    sim_len = float(nstep) * float(dt_fast)
    sn_fast.configure(simulation_length=sim_len if with_stim else None)
    sn_slow.configure()

    w_fs = np.array([[0.5, 0.2, 0.3], [0.1, 0.6, 0.25]], dtype=np.float32)
    l_fs = np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 2.0]], dtype=np.float32) * float(dt_fast)
    p_fs = InterProjection(
        source=sn_fast,
        target=sn_slow,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_fs),
        lengths=sp.csr_matrix(l_fs),
        cfun=mosaic_coupling.Linear(a=np.array([inter_a]), b=np.array([0.0])),
        scale=float(inter_scale),
        cv=1.0,
        dt=dt_fast,
    )

    w_sf = np.array([[0.3, 0.2], [0.15, 0.4], [0.25, 0.35]], dtype=np.float32)
    l_sf = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float32) * float(dt_slow)
    p_sf = InterProjection(
        source=sn_slow,
        target=sn_fast,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_sf),
        lengths=sp.csr_matrix(l_sf),
        cfun=mosaic_coupling.Linear(a=np.array([0.15]), b=np.array([0.0])),
        scale=0.8,
        cv=1.0,
        dt=dt_slow,
    )

    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[p_fs, p_sf])
    ns.configure()

    x0_fast = np.array(
        [[[0.2], [-0.3], [0.4]], [[-0.1], [0.25], [-0.15]]],
        dtype=np.float32,
    )
    x0_slow = np.array(
        [[[-0.2], [0.35]], [[0.15], [-0.2]]],
        dtype=np.float32,
    )
    return ns, [x0_fast, x0_slow]


def _make_single_subnet_net(model, *, dt: float = 0.05, nnodes: int = 2, name: str = "net"):
    """Build a single-subnet delayed network for model-specific override tests."""
    model.configure()
    sn = Subnetwork(
        name=name,
        model=model,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=nnodes,
    )
    w = np.full((nnodes, nnodes), 0.15, dtype=np.float32)
    np.fill_diagonal(w, 0.0)
    if nnodes >= 2:
        w[0, 1] = 0.25
        w[1, 0] = 0.10
    lengths = (w != 0).astype(np.float32) * float(dt)
    sn.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w),
            lengths=sp.csr_matrix(lengths),
            cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            scale=1.0,
            cv=1.0,
            dt=dt,
        )
    ]
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()
    return ns


class TestSweepOverrideClassification:
    def test_classify_sweep_param_models(self):
        # ReducedSetFitzHughNagumo
        for p in ("tau", "b", "K11", "K12", "K21"):
            assert ir.classify_sweep_param("ReducedSetFitzHughNagumo", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu", "sigma", "a"):
            assert ir.classify_sweep_param("ReducedSetFitzHughNagumo", p) == ir.SweepParamClass.DerivedRecompute
        for p in ("number_of_modes", "nu", "nv"):
            assert ir.classify_sweep_param("ReducedSetFitzHughNagumo", p) == ir.SweepParamClass.Structural

        # ReducedSetHindmarshRose
        for p in ("K11", "K12", "K21"):
            assert ir.classify_sweep_param("ReducedSetHindmarshRose", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu", "sigma", "a", "b", "c", "d", "r", "s", "xo"):
            assert ir.classify_sweep_param("ReducedSetHindmarshRose", p) == ir.SweepParamClass.DerivedRecompute
        for p in ("number_of_modes", "nu", "nv"):
            assert ir.classify_sweep_param("ReducedSetHindmarshRose", p) == ir.SweepParamClass.Structural

        # EpileptorCodim3
        for p in ("b", "R", "c", "dstar", "Ks"):
            assert ir.classify_sweep_param("EpileptorCodim3", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu1_start", "mu2_start", "nu_start", "mu1_stop", "mu2_stop", "nu_stop"):
            assert ir.classify_sweep_param("EpileptorCodim3", p) == ir.SweepParamClass.DerivedRecompute

        # EpileptorCodim3SlowMod
        for p in ("b", "R", "c", "cA", "cB", "dstar", "Ks"):
            assert ir.classify_sweep_param("EpileptorCodim3SlowMod", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu1_Ain", "mu2_Ain", "nu_Ain", "mu1_Bin", "mu2_Bin", "nu_Bin",
                  "mu1_Aend", "mu2_Aend", "nu_Aend", "mu1_Bend", "mu2_Bend", "nu_Bend"):
            assert ir.classify_sweep_param("EpileptorCodim3SlowMod", p) == ir.SweepParamClass.DerivedRecompute

        # Hopfield
        assert ir.classify_sweep_param("Hopfield", "taux") == ir.SweepParamClass.LanePatchable
        assert ir.classify_sweep_param("Hopfield", "dynamic") == ir.SweepParamClass.Structural

        # Linear
        assert ir.classify_sweep_param("Linear", "gamma") == ir.SweepParamClass.LanePatchable

        # Adapter wrapper accepts instance, class, or string
        m_lin = models.Linear()
        assert classify_sweep_override(m_lin, "gamma") == ir.SweepParamClass.LanePatchable
        assert classify_sweep_override(models.Hopfield, "dynamic") == ir.SweepParamClass.Structural
        assert classify_sweep_override("ReducedSetFitzHughNagumo", "mu") == ir.SweepParamClass.DerivedRecompute

    def test_structural_override_rejected_before_execution(self):
        # 1. Hopfield.dynamic
        ns_hop = _make_single_subnet_net(models.Hopfield(), name="hop")
        net_spec, _ = lower_mosaic_network(ns_hop)
        compiled_net = ir.compile_network(net_spec)
        with pytest.raises(ValueError, match="Hopfield.*dynamic|Structural"):
            lower_sweep_overrides(
                ns_hop, net_spec, compiled_net, {"hop.dynamic": np.array([0.0, 1.0])}
            )
        with pytest.raises(ValueError, match="Hopfield.*dynamic|Structural"):
            run_ir_sweep(ns_hop, 10, {"hop.dynamic": np.array([0.0, 1.0])}, width=4)

        # 2. ReducedSetFitzHughNagumo.number_of_modes
        ns_fhn = _make_single_subnet_net(models.ReducedSetFitzHughNagumo(), name="fhn")
        net_spec_fhn, _ = lower_mosaic_network(ns_fhn)
        compiled_fhn = ir.compile_network(net_spec_fhn)
        with pytest.raises(ValueError, match="ReducedSetFitzHughNagumo.*number_of_modes|Structural"):
            lower_sweep_overrides(
                ns_fhn,
                net_spec_fhn,
                compiled_fhn,
                {"fhn.number_of_modes": np.array([3.0, 5.0])},
            )


class TestSweepVsSerialParity:
    @pytest.mark.parametrize("width", [1, 4, 8, 16])
    def test_multirate_delayed_all_override_targets_padded_group(self, width):
        n_sweep = 11  # Non-multiple of 4, 8, 16 -> exercises padded final group.
        nstep = 60

        fast_a_vals = np.linspace(0.25, 0.85, n_sweep, dtype=np.float32)
        inter_a_vals = np.linspace(0.10, 0.50, n_sweep, dtype=np.float32)
        inter_scale_vals = np.linspace(0.60, 1.40, n_sweep, dtype=np.float32)
        stim_scale_vals = np.linspace(0.20, 1.80, n_sweep, dtype=np.float32)

        ns_base, init_states = _make_multirate_network(nstep=nstep)
        param_grid = {
            "fast.a": fast_a_vals,
            "fast_to_slow.a": inter_a_vals,
            "fast_to_slow.scale": inter_scale_vals,
            "fast.stim.0.scale": stim_scale_vals,
        }

        res = run_ir_sweep(
            ns_base,
            nstep,
            param_grid,
            initial_states=init_states,
            width=width,
            n_threads=2,
            retain_traces=True,
        )

        assert res.n_sweep == n_sweep
        assert res.n_completed == n_sweep
        assert res.width == width
        assert len(res.monitor_outputs) == 2

        for r in range(n_sweep):
            ns_r, init_r = _make_multirate_network(
                fast_a=float(fast_a_vals[r]),
                inter_a=float(inter_a_vals[r]),
                inter_scale=float(inter_scale_vals[r]),
                stim_scale=float(stim_scale_vals[r]),
                nstep=nstep,
            )
            serial_out = run_mosaic_slice(ns_r, nstep, initial_states=init_r)
            for mi in range(2):
                t_sw, d_sw = res.monitor_outputs[mi]
                t_ser, d_ser = serial_out[mi]
                np.testing.assert_allclose(t_sw, t_ser, rtol=1e-12, atol=1e-12)
                assert d_sw.shape[0] == n_sweep
                assert d_sw[r].shape == d_ser.shape
                np.testing.assert_allclose(
                    d_sw[r], d_ser, rtol=1e-5, atol=1e-5,
                    err_msg=f"Mismatch at width={width}, row={r}, monitor={mi}",
                )

        # Ensure swept rows actually diverged (overrides took effect).
        _, d_fast = res.monitor_outputs[0]
        _, d_slow = res.monitor_outputs[1]
        assert not np.allclose(d_fast[0], d_fast[-1], rtol=1e-3, atol=1e-3)
        assert not np.allclose(d_slow[0], d_slow[-1], rtol=1e-3, atol=1e-3)


class TestSweepDerivedRecomputeOverrides:
    def test_reduced_set_fhn_mu_sweep_matches_serial(self):
        mu_vals = np.array([0.8, 1.1, 1.4, 1.7, 2.0], dtype=np.float32)
        nstep = 40
        dt = 0.05

        rng = np.random.default_rng(101)
        x0 = (rng.standard_normal((4, 2, 3)) * 0.3).astype(np.float32)

        ns_base = _make_single_subnet_net(
            models.ReducedSetFitzHughNagumo(mu=np.array([float(mu_vals[0])])),
            dt=dt,
            nnodes=2,
            name="fhn",
        )
        res = run_ir_sweep(
            ns_base,
            nstep,
            {"fhn.mu": mu_vals},
            initial_states=[x0],
            width=4,
            n_threads=2,
            retain_traces=True,
        )
        assert res.n_sweep == len(mu_vals)
        t_sw, d_sw = res.monitor_outputs[0]
        assert d_sw.shape[0] == len(mu_vals)
        assert np.isfinite(d_sw).all()
        assert not np.allclose(d_sw[0], d_sw[-1], rtol=1e-3, atol=1e-3)

        for r, mu_v in enumerate(mu_vals):
            ns_r = _make_single_subnet_net(
                models.ReducedSetFitzHughNagumo(mu=np.array([float(mu_v)])),
                dt=dt,
                nnodes=2,
                name="fhn",
            )
            t_ser, d_ser = run_mosaic_slice(ns_r, nstep, initial_states=[x0])[0]
            np.testing.assert_allclose(t_sw, t_ser, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                d_sw[r], d_ser, rtol=1e-5, atol=1e-5,
                err_msg=f"ReducedSetFitzHughNagumo mu={mu_v} row={r}",
            )

    def test_reduced_set_hr_r_sweep_updates_both_param_and_derived(self):
        r_vals = np.array([0.004, 0.006, 0.008, 0.010], dtype=np.float32)
        nstep = 30
        dt = 0.05

        rng = np.random.default_rng(202)
        x0 = (rng.standard_normal((6, 2, 3)) * 0.25).astype(np.float32)

        ns_base = _make_single_subnet_net(
            models.ReducedSetHindmarshRose(r=np.array([float(r_vals[0])])),
            dt=dt,
            nnodes=2,
            name="hr",
        )
        res = run_ir_sweep(
            ns_base,
            nstep,
            {"hr.r": r_vals},
            initial_states=[x0],
            width=4,
            n_threads=2,
            retain_traces=True,
        )
        _, d_sw = res.monitor_outputs[0]
        assert np.isfinite(d_sw).all()
        assert not np.allclose(d_sw[0], d_sw[-1], rtol=1e-4, atol=1e-4)

        for r_i, rv in enumerate(r_vals):
            ns_r = _make_single_subnet_net(
                models.ReducedSetHindmarshRose(r=np.array([float(rv)])),
                dt=dt,
                nnodes=2,
                name="hr",
            )
            _, d_ser = run_mosaic_slice(ns_r, nstep, initial_states=[x0])[0]
            np.testing.assert_allclose(
                d_sw[r_i], d_ser, rtol=1e-5, atol=1e-5,
                err_msg=f"ReducedSetHindmarshRose r={rv} row={r_i}",
            )

    def test_epileptor_codim3_mu1_start_sweep_matches_serial(self):
        mu1_vals = np.array([-0.02, -0.04, -0.06, -0.08], dtype=np.float32)
        nstep = 40
        dt = 0.05

        x0 = np.array(
            [[[0.45], [0.55]], [[0.02], [-0.03]], [[0.05], [0.08]]],
            dtype=np.float32,
        )

        ns_base = _make_single_subnet_net(
            models.EpileptorCodim3(mu1_start=np.array([float(mu1_vals[0])])),
            dt=dt,
            nnodes=2,
            name="epi3",
        )
        res = run_ir_sweep(
            ns_base,
            nstep,
            {"epi3.mu1_start": mu1_vals},
            initial_states=[x0],
            width=4,
            n_threads=2,
            retain_traces=True,
        )
        t_sw, d_sw = res.monitor_outputs[0]
        assert d_sw.shape[0] == len(mu1_vals)
        assert np.isfinite(d_sw).all()
        assert not np.allclose(d_sw[0], d_sw[-1], rtol=1e-4, atol=1e-4)

        for r, mv in enumerate(mu1_vals):
            ns_r = _make_single_subnet_net(
                models.EpileptorCodim3(mu1_start=np.array([float(mv)])),
                dt=dt,
                nnodes=2,
                name="epi3",
            )
            t_ser, d_ser = run_mosaic_slice(ns_r, nstep, initial_states=[x0])[0]
            np.testing.assert_allclose(t_sw, t_ser, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                d_sw[r], d_ser, rtol=1e-5, atol=1e-5,
                err_msg=f"EpileptorCodim3 mu1_start={mv} row={r}",
            )


class TestSweepStochasticPhiloxInvariance:
    def test_shared_vs_independent_and_width_thread_bitwise_invariance(self):
        n_sweep = 9
        nstep = 40
        ns, init_states = _make_multirate_network(
            with_stim=False,
            stochastic=True,
            nsig=0.05,
            seed=1234,
            nstep=nstep,
        )

        # Identical parameter values across all 9 rows isolate RNG behavior.
        const_grid = {"fast.a": np.full(n_sweep, 0.5, dtype=np.float32)}

        # 1. shared_noise=True -> all rows bitwise identical.
        res_shared_w4 = run_ir_sweep(
            ns, nstep, const_grid,
            initial_states=init_states,
            width=4, n_threads=2,
            shared_noise=True, seed=777, rng_mode="philox",
        )
        for mi in range(2):
            _, d = res_shared_w4.monitor_outputs[mi]
            for r in range(1, n_sweep):
                assert np.array_equal(d[r], d[0]), (
                    f"shared_noise=True row {r} diverged from row 0 on monitor {mi}"
                )

        # 2. shared_noise=False -> distinct independent noise per row.
        res_ind_ref = run_ir_sweep(
            ns, nstep, const_grid,
            initial_states=init_states,
            width=1, n_threads=1,
            shared_noise=False, seed=777, rng_mode="philox",
        )
        for mi in range(2):
            _, d = res_ind_ref.monitor_outputs[mi]
            assert not np.allclose(d[0], d[1], rtol=1e-3, atol=1e-3)
            assert not np.allclose(d[0], d[5], rtol=1e-3, atol=1e-3)

        # 3. Bitwise invariance across W in {1, 4, 8} and n_threads in {1, 2}.
        for shared_flag, ref in ((False, res_ind_ref), (True, res_shared_w4)):
            for w in (1, 4, 8):
                for nt in (1, 2):
                    got = run_ir_sweep(
                        ns, nstep, const_grid,
                        initial_states=init_states,
                        width=w, n_threads=nt,
                        shared_noise=shared_flag, seed=777, rng_mode="philox",
                    )
                    for mi in range(2):
                        assert np.array_equal(
                            got.monitor_outputs[mi][1], ref.monitor_outputs[mi][1]
                        ), f"Bitwise drift for shared={shared_flag}, W={w}, n_threads={nt}, mi={mi}"

    def test_multirate_slow_subnet_philox_uses_local_step_t1_div_K(self):
        """Adding a faster uncoupled subnet must not alter the slow subnet's Philox stream."""
        n_sweep = 5
        nstep_slow_alone = 30
        dt_slow = 0.10
        dt_fast = 0.05  # K_slow = 2, K_fast = 1 -> 60 master steps = 30 slow steps.

        def _make_slow_sn():
            m = models.Generic2dOscillator(a=np.array([0.4]))
            m.configure()
            nz = noise.Additive(nsig=np.array([0.06]), noise_seed=99)
            sn = Subnetwork(
                name="slow",
                model=m,
                scheme=integrators.HeunStochastic(dt=dt_slow, noise=nz),
                nnodes=2,
            )
            sn.configure()
            return sn

        def _make_fast_sn():
            m = models.Generic2dOscillator(a=np.array([0.5]))
            m.configure()
            nz = noise.Additive(nsig=np.array([0.04]), noise_seed=199)
            sn = Subnetwork(
                name="fast",
                model=m,
                scheme=integrators.HeunStochastic(dt=dt_fast, noise=nz),
                nnodes=2,
            )
            sn.configure()
            return sn

        x0_slow = np.array([[[0.1], [-0.2]], [[0.05], [0.15]]], dtype=np.float32)
        x0_fast = np.array([[[-0.1], [0.2]], [[-0.05], [0.1]]], dtype=np.float32)

        ns_alone = NetworkSet(subnets=[_make_slow_sn()], projections=[])
        ns_alone.configure()

        ns_paired = NetworkSet(subnets=[_make_slow_sn(), _make_fast_sn()], projections=[])
        ns_paired.configure()

        grid = {"slow.a": np.linspace(0.2, 0.6, n_sweep, dtype=np.float32)}

        res_alone = run_ir_sweep(
            ns_alone, nstep_slow_alone, grid,
            initial_states=[x0_slow],
            width=4, n_threads=2,
            shared_noise=False, seed=31415, rng_mode="philox",
        )
        res_paired = run_ir_sweep(
            ns_paired, nstep_slow_alone * 2, grid,
            initial_states=[x0_slow, x0_fast],
            width=4, n_threads=2,
            shared_noise=False, seed=31415, rng_mode="philox",
        )

        # In the paired multi-rate run (K_slow=2), local Raw for subnet 0 ticks
        # strictly at slow's own cadence (cadence_K=2 -> 30 emissions, matching alone).
        d_alone = res_alone.monitor_outputs[0][1]
        d_paired_active = res_paired.monitor_outputs[0][1]
        assert d_alone.shape == d_paired_active.shape
        assert np.array_equal(d_alone, d_paired_active)


class TestSweepFeaturesAndNonfiniteIsolation:
    def test_features_only_zero_trace_and_parity_with_reference(self):
        n_sweep = 6
        nstep = 320
        dt = 0.05
        mon_period = 0.20  # istep = 4 -> 80 samples per row
        fs = 1000.0 / mon_period  # Hz (arbitrary consistent fs)
        lo_hz, hi_hz = 200.0, 1500.0

        ns, init_states = _make_multirate_network(
            dt_fast=dt, dt_slow=dt, with_stim=True, nstep=nstep
        )
        grid = {
            "fast.a": np.linspace(0.2, 0.8, n_sweep, dtype=np.float32),
            "fast_to_slow.scale": np.linspace(0.5, 1.5, n_sweep, dtype=np.float32),
        }
        mons = [monitors.TemporalAverage(period=mon_period)]

        tier1_names = [
            "mean", "std", "var", "rms", "skewness", "kurtosis", "zero_crossing",
        ]
        tier2_names = [
            "median", "iqr", "entropy", "spectrum_stats", "spectrum_auc", "psd_raw",
        ]
        all_feat_names = tier1_names + tier2_names
        fparams = ir.FeatureParams(
            fs=fs, bins=20, order=4, has_band=True, lo=lo_hz, hi=hi_hz
        )

        # 1. Retained-trace sweep (ground truth traces).
        res_traces = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=init_states,
            width=4, n_threads=2,
            retain_traces=True,
        )
        _, trace_data = res_traces.monitor_outputs[0]
        assert trace_data.shape[0] == n_sweep
        assert trace_data.shape[1] == nstep // 4

        # 2. Features-only sweep (retain_traces=False -> zero trace allocation!).
        res_feat = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=init_states,
            width=4, n_threads=2,
            retain_traces=False,
            features=all_feat_names,
            feature_params=fparams,
            feature_monitor_idx=0,
        )

        assert res_feat.monitor_outputs[0][1].size == 0
        for name in all_feat_names:
            assert name in res_feat.features, f"Missing feature {name!r}"

        # Compare every feature against reference features.py on retained traces.
        for r in range(n_sweep):
            row_ts = trace_data[r]  # (n_samples, n_voi, n_space, n_modes)
            ref_map = dict(
                feat.compute_features(
                    row_ts, all_feat_names,
                    fs=fs, bins=20, order=4, lo=lo_hz, hi=hi_hz,
                    use_cpp=False,
                )
            )
            for name in all_feat_names:
                got_arr = np.asarray(res_feat.features[name], dtype=np.float64)
                assert got_arr.shape[0] == n_sweep
                got_r = got_arr[r]
                if name == "psd_raw":
                    ref_full = ref_map["psd_raw"]
                    ref_freqs = ref_full[0].reshape(-1, ref_full.shape[-1])[0]
                    ref_psd = ref_full[1:]
                    np.testing.assert_allclose(
                        res_feat.feature_freqs, ref_freqs, rtol=1e-12, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        got_r.reshape(ref_psd.shape), ref_psd,
                        rtol=1e-6, atol=1e-7, equal_nan=True,
                        err_msg=f"psd_raw mismatch at row {r}",
                    )
                else:
                    ref_r = ref_map[name]
                    np.testing.assert_allclose(
                        got_r.reshape(ref_r.shape), ref_r,
                        rtol=1e-6, atol=1e-7, equal_nan=True,
                        err_msg=f"Feature {name!r} mismatch at row {r}",
                    )

    @pytest.mark.parametrize("use_cpp", [False, True])
    def test_features_py_per_series_nonfinite_isolation(self, use_cpp):
        rng = np.random.default_rng(55)
        ts_clean = rng.standard_normal((200, 3, 2)) * 2.0 + 0.3
        ts_tainted = ts_clean.copy()
        ts_tainted[17, 1, 0] = np.nan
        ts_tainted[83, 2, 1] = np.inf

        all_names = sorted(feat.FEATURES.keys())
        ref_clean = dict(
            feat.compute_features(ts_clean, all_names, fs=50.0, lo=2.0, hi=12.0, use_cpp=False)
        )
        got_tainted = dict(
            feat.compute_features(ts_tainted, all_names, fs=50.0, lo=2.0, hi=12.0, use_cpp=use_cpp)
        )

        bad_mask = np.zeros((3, 2), dtype=bool)
        bad_mask[1, 0] = True
        bad_mask[2, 1] = True
        good_mask = ~bad_mask

        for name in all_names:
            val = got_tainted[name]
            ref = ref_clean[name]
            assert val.shape == ref.shape, f"{name}: shape {val.shape} != {ref.shape}"
            if name in ("moments", "spectrum_stats", "spectrum_moments"):
                assert np.isnan(val[:, bad_mask]).all(), f"{name}: bad series not NaN"
                np.testing.assert_allclose(
                    val[:, good_mask], ref[:, good_mask],
                    rtol=1e-10, atol=1e-11, equal_nan=True,
                    err_msg=f"{name}: finite series corrupted (use_cpp={use_cpp})",
                )
            elif name == "psd_raw":
                # Row 0 is the shared frequency grid header -> must stay finite & exact.
                np.testing.assert_allclose(val[0], ref[0], rtol=1e-12, atol=1e-12)
                psd_val = val[1:]
                psd_ref = ref[1:]
                assert np.isnan(psd_val[bad_mask, :]).all(), "psd_raw: bad series not NaN"
                np.testing.assert_allclose(
                    psd_val[good_mask, :], psd_ref[good_mask, :],
                    rtol=1e-10, atol=1e-11,
                    err_msg=f"psd_raw: finite series corrupted (use_cpp={use_cpp})",
                )
            else:
                assert np.isnan(val[bad_mask]).all(), f"{name}: bad series not NaN"
                np.testing.assert_allclose(
                    val[good_mask], ref[good_mask],
                    rtol=1e-10, atol=1e-11, equal_nan=True,
                    err_msg=f"{name}: finite series corrupted (use_cpp={use_cpp})",
                )

        # Backwards compatibility: 1D single-series and empty time axis.
        s1d = rng.standard_normal(100)
        s1d_nan = s1d.copy()
        s1d_nan[10] = np.nan
        v1d_ok = feat.compute_feature(s1d, "mean", use_cpp=use_cpp)
        v1d_bad = feat.compute_feature(s1d_nan, "mean", use_cpp=use_cpp)
        assert v1d_ok.shape == (1,) and np.isclose(v1d_ok[0], s1d.mean())
        assert v1d_bad.shape == (1,) and np.isnan(v1d_bad[0])

        empty = np.empty((0, 3))
        assert np.isnan(feat.compute_feature(empty, "mean", use_cpp=use_cpp))


class TestSweepCheckpointSplitResume:
    def test_split_resume_matches_unsplit_bitwise_and_rejects_bad_payloads(self):
        n_sweep = 10
        width = 4  # 3 lane-groups: [0..3], [4..7], [8..9]
        nstep = 60

        ns, init_states = _make_multirate_network(
            with_stim=True, stochastic=True, nsig=0.02, seed=99, nstep=nstep
        )
        grid = {
            "fast.a": np.linspace(0.2, 0.7, n_sweep, dtype=np.float32),
            "fast_to_slow.a": np.linspace(0.1, 0.4, n_sweep, dtype=np.float32),
        }

        net_spec, mon_specs = lower_mosaic_network(ns, nstep=nstep, rng_mode="philox")
        compiled_net = ir.compile_network(net_spec)
        mon_plan = ir.plan_monitors(compiled_net, mon_specs)
        overrides = lower_sweep_overrides(ns, net_spec, compiled_net, grid)

        def _make_cfg():
            cfg = ir.SweepConfig()
            cfg.n_sweep = n_sweep
            cfg.width = width
            cfg.n_threads = 2
            cfg.n_steps = nstep
            cfg.retain_traces = True
            cfg.shared_noise = False
            cfg.seed = 4242
            cfg.feature_names = ["mean", "std", "median", "spectrum_auc"]
            cfg.feature_params = ir.FeatureParams(fs=20.0, bins=20, order=4)
            cfg.feature_monitor_idx = 0
            cfg.overrides = overrides
            cfg.initial_states = init_states
            return cfg

        # 1. Unsplit reference run.
        ref_runner = ir.SweepRunner(compiled_net, mon_plan, _make_cfg())
        ref_res = ref_runner.run()
        assert ref_runner.is_done()

        # 2. Split after 1 lane-group -> serialize -> fresh runner -> restore -> finish.
        sr1 = ir.SweepRunner(compiled_net, mon_plan, _make_cfg())
        assert not sr1.is_done()
        sr1.run_groups(1)
        assert not sr1.is_done()

        ckpt = sr1.snapshot()
        assert ckpt.n_sweep == n_sweep
        assert ckpt.n_completed == width
        assert ckpt.network_hash == compiled_net.network_hash
        assert ckpt.plan_hash == mon_plan.plan_hash

        raw_bytes = ckpt.to_bytes()
        assert isinstance(raw_bytes, (bytes, bytearray))
        assert len(raw_bytes) > 0

        sr2 = ir.SweepRunner(compiled_net, mon_plan, _make_cfg())
        sr2.restore(ir.SweepCheckpoint.from_bytes(raw_bytes))
        assert not sr2.is_done()
        resumed_res = sr2.run()
        assert sr2.is_done()

        assert resumed_res.n_sweep == ref_res.n_sweep
        assert resumed_res.n_completed == ref_res.n_completed
        for mi in range(len(ref_res.monitor_outputs)):
            assert np.array_equal(
                resumed_res.monitor_outputs[mi][0], ref_res.monitor_outputs[mi][0]
            )
            assert np.array_equal(
                resumed_res.monitor_outputs[mi][1], ref_res.monitor_outputs[mi][1]
            )
        for fname in ("mean", "std", "median", "spectrum_auc"):
            np.testing.assert_array_equal(
                resumed_res.features[fname], ref_res.features[fname]
            )

        # 3. Truncated / corrupted checkpoint payloads must raise.
        with pytest.raises(Exception):
            ir.SweepCheckpoint.from_bytes(b"")
        with pytest.raises(Exception):
            ir.SweepCheckpoint.from_bytes(raw_bytes[: len(raw_bytes) // 2])
        corrupted = bytearray(raw_bytes)
        corrupted[0] ^= 0xFF
        with pytest.raises(Exception):
            ir.SweepCheckpoint.from_bytes(bytes(corrupted))

        # 4. Mismatched network checkpoint must raise and leave destination untouched.
        ns_other = _make_single_subnet_net(models.Linear(), nnodes=3, name="other")
        other_spec, other_mons = lower_mosaic_network(ns_other, nstep=nstep, rng_mode="philox")
        other_net = ir.compile_network(other_spec)
        other_plan = ir.plan_monitors(other_net, other_mons)
        other_cfg = ir.SweepConfig()
        other_cfg.n_sweep = 4
        other_cfg.width = 4
        other_cfg.n_threads = 1
        other_cfg.n_steps = 10
        other_cfg.retain_traces = True

        sr_other = ir.SweepRunner(other_net, other_plan, other_cfg)
        with pytest.raises(Exception):
            sr_other.restore(ckpt)
        assert not sr_other.is_done()
        # Runner remains clean and executable after rejected restore.
        other_res = sr_other.run()
        assert sr_other.is_done()
        assert other_res.n_completed == 4


class TestSweepPerformanceAndMemorySmoke:
    def test_features_only_memory_reduction_and_multithread_w1_vs_w8_smoke(self):
        n_nodes = 16
        n_sweep = 16
        nstep = 200
        dt = 0.05

        m = models.MontbrioPazoRoxin()
        m.configure()
        sn = Subnetwork(
            name="mpr",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=n_nodes,
        )
        rng = np.random.default_rng(7)
        w = (rng.random((n_nodes, n_nodes)) < 0.25).astype(np.float32) * 0.05
        np.fill_diagonal(w, 0.0)
        lengths = (w != 0).astype(np.float32) * float(dt)
        sn.projections = [
            IntraProjection(
                source_cvar=np.array([0], dtype=np.int_),
                target_cvar=np.array([0], dtype=np.int_),
                weights=sp.csr_matrix(w),
                lengths=sp.csr_matrix(lengths),
                cfun=mosaic_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
                scale=1.0,
                cv=1.0,
                dt=dt,
            )
        ]
        sn.configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()

        x0 = np.zeros((2, n_nodes, 1), dtype=np.float32)
        x0[0, :, 0] = 0.5
        x0[1, :, 0] = -1.0
        mons = [monitors.TemporalAverage(period=0.5)]
        grid = {"mpr.eta": np.linspace(-5.5, -4.5, n_sweep, dtype=np.float32)}

        res_retained = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=[x0],
            width=8, n_threads=2,
            retain_traces=True,
        )
        res_feat_only = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=[x0],
            width=8, n_threads=2,
            retain_traces=False,
            features=["mean", "std", "median", "spectrum_auc"],
            feature_params=ir.FeatureParams(fs=2.0),
        )
        res_w1 = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=[x0],
            width=1, n_threads=2,
            retain_traces=True,
        )

        # Memory check: features-only allocates zero trace buffer and strictly less total bytes.
        assert res_feat_only.monitor_outputs[0][1].size == 0
        retained_bytes = sum(
            t.nbytes + d.nbytes for t, d in res_retained.monitor_outputs
        )
        feat_only_bytes = sum(
            t.nbytes + d.nbytes for t, d in res_feat_only.monitor_outputs
        ) + sum(np.asarray(v).nbytes for v in res_feat_only.features.values())
        assert feat_only_bytes < retained_bytes

        # W=1 vs W=8 multi-threaded parity check.
        assert np.isfinite(res_retained.monitor_outputs[0][1]).all()
        np.testing.assert_allclose(
            res_retained.monitor_outputs[0][1],
            res_w1.monitor_outputs[0][1],
            rtol=1e-5,
            atol=1e-5,
        )


def _make_linear_subnet(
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


def _make_inter_proj(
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


def _iter_module_level_imports(tree: ast.Module):
    """Yield (lineno, module_name) for module-level imports (excluding defs/classes)."""
    def _walk_stmts(stmts):
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    yield stmt.lineno, alias.name
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                yield stmt.lineno, mod
                for alias in stmt.names:
                    yield stmt.lineno, f"{mod}.{alias.name}" if mod else alias.name
            elif isinstance(stmt, (ast.If, ast.With, ast.For, ast.While)):
                yield from _walk_stmts(stmt.body)
                yield from _walk_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                yield from _walk_stmts(stmt.body)
                yield from _walk_stmts(stmt.orelse)
                yield from _walk_stmts(stmt.finalbody)
                for handler in stmt.handlers:
                    yield from _walk_stmts(handler.body)
            # Deliberately skip FunctionDef / AsyncFunctionDef / ClassDef bodies.

    yield from _walk_stmts(tree.body)


def test_unified_sweep_result_and_available_sweep_params():
    """Verify single unified SweepResult, concrete available_sweep_params, and
    backend-neutral module-level imports in tvb.simulator.mosaic."""
    # 1. Single unified SweepResult identity across public entry points.
    assert mosaic_common.SweepResult is cpp_backend_mod.SweepResult
    assert mosaic_common.SweepResult is notebook.SweepResult
    assert mosaic_common.SweepResult is cpp_pkg.SweepResult

    # 2. Concrete available_sweep_params() on NetworkSet matching notebook helper.
    sn_a = _make_linear_subnet(
        "A",
        dt=0.1,
        nnodes=2,
        node_indices=[0, 1],
        intra_weights=np.array([[0.0, 0.2], [0.3, 0.0]], dtype=np.float32),
    )
    sn_b = _make_linear_subnet("B", dt=0.1, nnodes=2, node_indices=[2, 3])
    pat = patterns.StimuliRegion.from_weights(
        weight=np.array([1.0, 0.5], dtype=np.float64),
        temporal=equations.Sinusoid(parameters={"amp": 0.5, "frequency": 0.1}),
    )
    stim = Stim(target=sn_a, stimulus=pat, target_cvar=np.array([0], dtype=np.int_))
    sn_a.stimuli = [stim]
    sn_a.configure(simulation_length=1.0)

    proj = _make_inter_proj(
        sn_a,
        sn_b,
        weights=np.array([[0.4, 0.1], [0.2, 0.3]], dtype=np.float32),
        delay_steps=np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
    )
    ns = NetworkSet(subnets=[sn_a, sn_b], projections=[proj]).configure()

    params = ns.available_sweep_params()
    nb_params = notebook.available_sweep_params(ns)
    assert params == nb_params
    assert set(params.keys()) == {"coupling", "projection", "model", "stimulus"}
    assert "coupling_scale" in params["coupling"]
    assert "A.gamma" in params["model"]
    assert "B.gamma" in params["model"]
    assert len(params["projection"]) >= 1
    assert all("<" not in k and ">" not in k for k in params["projection"])
    assert any(k.startswith("A_to_B.") for k in params["projection"])
    assert len(params["stimulus"]) >= 1
    assert any(k.startswith("A.stim") for k in params["stimulus"])

    # 3. tvb.simulator.mosaic must NOT import _cpp, numba, or cuda at module level.
    import tvb.simulator.mosaic as mosaic_pkg

    mosaic_dir = pathlib.Path(mosaic_pkg.__file__).resolve().parent
    py_files = sorted(mosaic_dir.glob("*.py"))
    assert len(py_files) >= 5
    forbidden = ("_cpp", "numba", "cuda")
    violations = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, mod_name in _iter_module_level_imports(tree):
            lower = mod_name.lower()
            if any(tok in lower for tok in forbidden):
                violations.append(f"{path.name}:{lineno}: {mod_name}")
    assert not violations, f"Forbidden module-level imports in tvb.simulator.mosaic: {violations}"


def test_mosaic_simulator_rng_mode_and_notebook_kwargs():
    """Verify mosaic.Simulator rng_mode handling and notebook.sweep kwarg forwarding."""
    def _build_two_subnet(*, dt: float = 0.1, stochastic: bool = False, with_indices: bool = True):
        sn_a = _make_linear_subnet(
            "A",
            dt=dt,
            nnodes=2,
            gamma=-0.25,
            node_indices=[0, 1] if with_indices else None,
            stochastic_seed=123 if stochastic else None,
            nsig=0.03,
        )
        sn_b = _make_linear_subnet(
            "B",
            dt=dt,
            nnodes=1,
            gamma=-0.15,
            node_indices=[2] if with_indices else None,
            stochastic_seed=456 if stochastic else None,
            nsig=0.03,
        )
        proj = _make_inter_proj(
            sn_a,
            sn_b,
            weights=np.array([[0.3, 0.2]], dtype=np.float32),
            delay_steps=np.array([[1.0, 2.0]], dtype=np.float32),
            a=0.4,
        )
        return NetworkSet(subnets=[sn_a, sn_b], projections=[proj]).configure()

    x0s = [
        np.array([[[0.5], [-0.25]]], dtype=np.float32),
        np.array([[[0.2]]], dtype=np.float32),
    ]

    # 1. mosaic.Simulator with backend="cpp" accepts rng_mode="philox" and "numpy".
    sim_ph = MosaicSimulator(
        nets=_build_two_subnet(stochastic=True),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="cpp",
        rng_mode="philox",
    )
    assert sim_ph.rng_mode == "philox"
    sim_ph.configure()
    [(t_ph, y_ph)] = sim_ph.run(initial_conditions=[a.copy() for a in x0s])
    assert y_ph.shape == (10, 1, 3, 1)
    assert np.isfinite(y_ph).all()

    sim_np = MosaicSimulator(
        nets=_build_two_subnet(stochastic=True),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="cpp",
        rng_mode="numpy",
    )
    assert sim_np.rng_mode == "numpy"
    sim_np.configure()
    [(t_np, y_np)] = sim_np.run(initial_conditions=[a.copy() for a in x0s])
    assert y_np.shape == (10, 1, 3, 1)
    assert np.isfinite(y_np).all()
    assert not np.allclose(y_ph, y_np)

    # 2. backend="python" rejects rng_mode="philox".
    with pytest.raises(ValueError):
        MosaicSimulator(
            nets=_build_two_subnet(stochastic=True),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend="python",
            rng_mode="philox",
        )

    # 3. notebook.sweep forwards grid=True, rng_mode, seed, shared_noise, features,
    #    node_indices, and bw cleanly.
    res_grid = notebook.sweep(
        _build_two_subnet(stochastic=False),
        12,
        grid=True,
        width=4,
        workers=1,
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.2, 0.8],
        **{"A.gamma": [-0.2, -0.5]},
    )
    assert isinstance(res_grid, mosaic_common.SweepResult)
    assert res_grid.sweep_values.shape == (4, 2)
    assert res_grid.merged_tavg.shape == (4, 12, 1, 3, 1)

    res_shared = notebook.sweep(
        _build_two_subnet(stochastic=True),
        16,
        width=4,
        workers=1,
        rng_mode="philox",
        seed=77,
        shared_noise=True,
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.4, 0.4, 0.4],
    )
    np.testing.assert_array_equal(res_shared.tavg["A"][0], res_shared.tavg["A"][1])
    np.testing.assert_array_equal(res_shared.tavg["A"][0], res_shared.tavg["A"][2])

    res_distinct = notebook.sweep(
        _build_two_subnet(stochastic=True),
        16,
        width=4,
        workers=1,
        rng_mode="philox",
        seed=77,
        shared_noise=False,
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.4, 0.4, 0.4],
    )
    assert not np.allclose(res_distinct.tavg["A"][0], res_distinct.tavg["A"][1])

    res_feat = notebook.sweep(
        _build_two_subnet(stochastic=False),
        20,
        width=4,
        workers=1,
        features=["mean", "std"],
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.2, 0.6],
    )
    assert res_feat.online_features is not None
    assert "mean" in res_feat.online_features["A"]
    feat_tbl = res_feat.features(["mean", "std"], subnet="A")
    assert feat_tbl["mean"].shape == (2, 2)
    assert np.isfinite(feat_tbl["std"]).all()

    res_ni = notebook.sweep(
        _build_two_subnet(stochastic=False, with_indices=False),
        10,
        width=4,
        workers=1,
        node_indices={"A": [2, 0], "B": [1]},
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.2, 0.6],
    )
    assert res_ni.merged_tavg.shape == (2, 10, 1, 3, 1)
    np.testing.assert_array_equal(res_ni.merged_tavg[:, :, :, [2, 0], :], res_ni.tavg["A"])
    np.testing.assert_array_equal(res_ni.merged_tavg[:, :, :, [1], :], res_ni.tavg["B"])

    bw_mon = monitors.BalloonWindkessel(
        period=20.0,
        variables_of_interest=np.array([0]),
        drive_baseline=0.0,
        drive_scale=0.1,
    )
    res_bw = notebook.sweep(
        _build_two_subnet(dt=2.5, stochastic=False),
        16,  # 40 ms => 2 emissions at period=20 ms
        width=4,
        workers=1,
        monitor="tavg",
        bw={"global": bw_mon},
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.1, 0.3],
    )
    assert res_bw.bw_global is not None
    bw_t, bw_y = res_bw.bw_global
    np.testing.assert_array_equal(bw_t, np.array([10.0, 30.0]))
    assert bw_y.shape == (2, 2, 1, 3, 1)
    assert np.isfinite(bw_y).all()


def _run_mosaic_sim(nets, mons, sim_length, backend, ics):
    sim = MosaicSimulator(
        nets=nets,
        monitors=mons,
        simulation_length=sim_length,
        backend=backend,
    )
    sim.configure()
    return sim.run(initial_conditions=ics)


_GAIN_EEG_4x3 = np.array(
    [
        [1.0, -0.4, 0.7],
        [0.3, 0.8, -0.5],
        [-0.6, 0.5, 0.9],
        [0.2, -0.7, 0.4],
    ],
    dtype=np.float64,
)


_GAIN_MEG_3x3 = np.array(
    [
        [0.6, -0.2, 0.8],
        [-0.5, 0.9, 0.1],
        [0.3, 0.4, -0.7],
    ],
    dtype=np.float64,
)


_GAIN_PROJ_2x3 = np.array(
    [
        [0.9, -0.3, 0.5],
        [-0.4, 0.7, 0.2],
    ],
    dtype=np.float64,
)


_INTERIOR_STATE_OVERRIDES = {
    "KIonEx": {
        "x": 0.35,
        "V": -58.0,
        "n": 0.35,
        "DKi": -3.5,
        "Kg": -11.0,
    },
    "ZerlautAdaptationFirstOrder": {
        "E": 0.025,
        "I": 0.035,
        "W_e": 25.0,
        "W_i": 5.0,
        "ou_drift": 0.02,
    },
    "ZerlautAdaptationSecondOrder": {
        "E": 0.025,
        "I": 0.035,
        "C_ee": 1.5e-4,
        "C_ei": 4.0e-5,
        "C_ii": 1.5e-4,
        "W_e": 25.0,
        "W_i": 5.0,
        "ou_drift": 0.02,
    },
    "CerebellarMF": {
        "GrC": 500.0,
        "GoC": 5000.0,
        "MLI": 15000.0,
        "PC": 38000.0,
        "noise": 0.0,
    },
    "JansenRit": {
        "y0": 0.12,
        "y1": 12.0,
        "y2": 8.0,
        "y3": 0.4,
        "y4": 2.5,
        "y5": 6.0,
    },
    "ReducedWongWangExcInh": {
        "S_e": 0.25,
        "S_i": 0.20,
    },
    "Epileptor": {
        "x1": -1.1,
        "y1": -4.0,
        "z": 3.2,
        "x2": -0.6,
        "y2": 0.5,
        "g": -0.1,
    },
    "EpileptorCodim3": {
        "x": 0.5,
        "y": 0.02,
        "z": 0.08,
    },
    "EpileptorCodim3SlowMod": {
        "x": 0.5,
        "y": 0.02,
        "z": 0.05,
        "uA": 0.03,
        "uB": 0.04,
    },
    "GastSchmidtKnosche_SD": {
        "r": 0.5,
        "V": -0.8,
        "A": 0.15,
        "B": 0.05,
    },
    "GastSchmidtKnosche_SF": {
        "r": 0.5,
        "V": -0.8,
        "A": 0.15,
        "B": 0.05,
    },
}


def _make_interior_ic(
    model,
    n_nodes: int,
    horizon: int = 1,
    seed: int = 123,
) -> np.ndarray:
    """Build deterministic interior initial conditions ``(horizon, nvar, n_nodes, n_modes)``."""
    name = type(model).__name__
    n_svar = int(model.nvar)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_names = tuple(str(s) for s in model.state_variables)
    svr = dict(getattr(model, "state_variable_range", {}) or {})
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    overrides = _INTERIOR_STATE_OVERRIDES.get(name, {})

    rng = np.random.RandomState(seed)
    base_state = np.empty((n_svar, n_nodes, n_modes), dtype=np.float64)
    for si, sv in enumerate(sv_names):
        if sv in overrides:
            base = float(overrides[sv])
            span = max(abs(base) * 0.08, 0.02)
            if name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder") and sv in ("C_ee", "C_ei", "C_ii"):
                span = 2e-5
            elif name == "CerebellarMF":
                span = base * 0.03 if sv != "noise" else 0.0
        else:
            lo_r, hi_r = svr.get(sv, np.array([-0.5, 0.5]))
            lo_r, hi_r = float(lo_r), float(hi_r)
            base = 0.5 * (lo_r + hi_r)
            span = 0.15 * (hi_r - lo_r)

        for ni in range(n_nodes):
            for mi in range(n_modes):
                jitter = rng.uniform(-0.5, 0.5) * span
                val = base + jitter
                if sv_lo is not None and np.isfinite(sv_lo[si]):
                    lo_b = float(sv_lo[si])
                    margin = max(1e-3, 0.05 * abs(base)) if abs(base) > 1e-3 else 1e-3
                    if sv_hi is not None and np.isfinite(sv_hi[si]):
                        hi_b = float(sv_hi[si])
                        margin = min(margin, 0.15 * (hi_b - lo_b))
                        val = float(np.clip(val, lo_b + margin, hi_b - margin))
                    else:
                        val = max(val, lo_b + margin)
                elif sv_hi is not None and np.isfinite(sv_hi[si]):
                    val = min(val, float(sv_hi[si]) - 0.05)
                base_state[si, ni, mi] = val

    ic = np.empty((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    for t in range(horizon):
        ic[t] = base_state
    return ic.astype(np.float32).astype(np.float64)


def _make_eeg_monitor(
    period: float,
    *,
    usable: np.ndarray | None = None,
    reference: str | None = "average",
    obsnoise=None,
    gain: np.ndarray = _GAIN_EEG_4x3,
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


def _make_meg_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _GAIN_MEG_3x3,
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


def _make_bare_projection_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _GAIN_PROJ_2x3,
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


def _make_ieeg_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _GAIN_PROJ_2x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.iEEG:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    sens = SensorsInternal(
        labels=np.array([f"i{i}" for i in range(n_sens)]),
        locations=np.eye(n_sens, 3, dtype=np.float64),
    )
    return monitors.iEEG(
        period=period,
        sensors=sens,
        projection=ProjectionSurfaceSEEG(projection_data=gain.copy()),
        region_mapping=rm,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )


def _make_uniform_conn(n=3, dt=0.05, delay_steps=1, weights=None):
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


def _make_uniform_classic_sim(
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
        conn = _make_uniform_conn(n=3, dt=dt, delay_steps=1)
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


def test_sweep_result_features_only_and_nm5_derived_recompute():
    """Verify v2 sweep(retain_traces=False) feature shapes & ReducedSet mu sweep for nm in {3, 5}."""
    dt = 0.02
    nstep = 64
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.04], [0.04, 0.0]], dtype=np.float64)
    backend = CppBackend()

    sweep_feats = [
        "mean",
        "moments",
        "spectrum_stats",
        "spectrum_moments",
        "median",
        "iqr",
        "entropy",
        "psd_raw",
    ]

    for n_modes in (3, 5):
        def _build_fhn(mu_val: float, _nm: int = n_modes) -> NetworkSet:
            m = models.ReducedSetFitzHughNagumo(mu=np.array([mu_val]))
            m.number_of_modes = _nm
            m.configure()
            intra = IntraProjection(
                weights=sp.csr_matrix(w2.copy()),
                lengths=sp.csr_matrix(l2.copy()),
                cv=1.0,
                dt=dt,
                scale=1.0,
                source_cvar=np.array([0], dtype=int),
                target_cvar=np.array([0], dtype=int),
                cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            )
            sn = Subnetwork(
                name="fhn",
                model=m,
                scheme=integrators.HeunDeterministic(dt=dt),
                nnodes=2,
                projections=[intra],
            ).configure()
            return NetworkSet(subnets=[sn], projections=[]).configure()

        probe = models.ReducedSetFitzHughNagumo(mu=np.array([1.5]))
        probe.number_of_modes = n_modes
        probe.configure()
        x0 = _make_interior_ic(probe, n_nodes=2, horizon=1, seed=500 + n_modes)[0]

        res = backend.sweep(
            _build_fhn(1.5),
            {"fhn.mu": [1.4, 2.2]},
            nstep=nstep,
            width=1,
            n_workers=1,
            monitor="raw",
            retain_traces=False,
            initial_states=[x0.copy()],
            features=sweep_feats,
        )
        assert not res.tavg and not res.raw
        assert res.online_features is not None and "fhn" in res.online_features

        # Also exercise SweepResult.features("order_stats") 5D multi-component layout handling.
        n_voi = len(probe.variables_of_interest)
        res.online_features["fhn"]["order_stats"] = np.ones(
            (2, 5, n_voi, 2, 1), dtype=np.float64
        )

        feats = res.features(
            [
                "mean",
                "moments",
                "spectrum_stats",
                "spectrum_moments",
                "order_stats",
                "psd_raw",
            ],
            svar=0,
        )
        assert feats["mean"].shape == (2, 2)
        assert feats["moments"].shape == (5, 2, 2)
        assert feats["spectrum_stats"].shape == (3, 2, 2)
        assert feats["spectrum_moments"].shape == (5, 2, 2)
        assert feats["order_stats"].shape == (5, 2, 2)
        assert feats["psd_raw"].ndim == 3
        assert feats["psd_raw"].shape[:2] == (2, 2)
        assert feats["psd_raw"].shape[2] > 0

        for fname, arr in feats.items():
            assert np.all(np.isfinite(arr)), f"Non-finite {fname} for nm={n_modes}"

        # Derived recompute must actually differentiate mu=1.4 vs mu=2.2 and match Python mean.
        assert float(np.max(np.abs(feats["mean"][0] - feats["mean"][1]))) > 1e-3, (
            f"Derived recompute did not affect fhn.mu sweep for nm={n_modes}"
        )
        for row_idx, mu_val in enumerate((1.4, 2.2)):
            [(_, y_py)] = _run_mosaic_sim(
                _build_fhn(mu_val),
                [monitors.Raw()],
                nstep * dt,
                "python",
                [x0.copy()],
            )
            py_mean = y_py[:, 0, :, 0].mean(axis=0)
            np.testing.assert_allclose(
                feats["mean"][row_idx],
                py_mean,
                rtol=5e-3,
                atol=2e-3,
                err_msg=f"nm={n_modes} mu={mu_val}",
            )


def test_structural_sweep_rejected_and_available_sweep_params():
    """Verify Hopfield.dynamic is excluded/rejected and all coupling aliases resolve cleanly."""
    dt = 0.1
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)

    intra_lin = IntraProjection(
        weights=sp.csr_matrix(w2.copy()),
        lengths=sp.csr_matrix(l2.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
    )
    sn_h = Subnetwork(
        name="h",
        model=models.Hopfield(),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
        projections=[intra_lin],
    ).configure()
    ns_hop = NetworkSet(subnets=[sn_h], projections=[]).configure()

    avail = ns_hop.available_sweep_params()
    assert "h.dynamic" not in avail["model"]
    assert avail["coupling"]  # Linear exposes coupling_a, coupling_b, coupling_scale, scale
    assert "midpoint" not in avail["coupling"]
    assert "sigma" not in avail["coupling"]

    # Every coupling key reported by available_sweep_params() must resolve cleanly.
    from tvb.simulator.backend.cpp import ir_adapters
    from tvb.simulator.backend.mosaic_common import _resolve_named_params

    net_hop, _ = ir_adapters.lower_mosaic_network(ns_hop, monitors=[])
    cnet_hop = ir.compile_network(net_hop)
    for ckey in avail["coupling"]:
        desc, sweep_vals = _resolve_named_params(ns_hop, {ckey: [0.1, 0.2]})
        assert len(desc) >= 1 and sweep_vals.shape == (2, 1)
        ovs = ir_adapters.lower_sweep_overrides(ns_hop, net_hop, cnet_hop, {ckey: [0.1, 0.2]})
        assert len(ovs) >= 1

    # Attempting to sweep h.dynamic must raise ValueError upfront before executing.
    with pytest.raises(ValueError, match="structural|dynamic"):
        CppBackend().sweep(
            ns_hop,
            {"h.dynamic": [0.0, 1.0]},
            nstep=4,
            width=1,
            n_workers=1,
        )

    # Also verify a Sigmoidal projection exposes midpoint/sigma and every key resolves.
    intra_sig = IntraProjection(
        weights=sp.csr_matrix(w2.copy()),
        lengths=sp.csr_matrix(l2.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Sigmoidal(a=np.array([0.1])),
    )
    sn_s = Subnetwork(
        name="s",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
        projections=[intra_sig],
    ).configure()
    ns_sig = NetworkSet(subnets=[sn_s], projections=[]).configure()
    avail_sig = ns_sig.available_sweep_params()
    assert "midpoint" in avail_sig["coupling"] and "sigma" in avail_sig["coupling"]
    net_sig, _ = ir_adapters.lower_mosaic_network(ns_sig, monitors=[])
    cnet_sig = ir.compile_network(net_sig)
    for ckey in avail_sig["coupling"]:
        desc, _ = _resolve_named_params(ns_sig, {ckey: [0.1, 0.2]})
        assert len(desc) >= 1
        ovs = ir_adapters.lower_sweep_overrides(ns_sig, net_sig, cnet_sig, {ckey: [0.1, 0.2]})
        assert len(ovs) >= 1


def test_sweep_and_run_network_seeds_ctavg_features_and_progress():
    """Verify _sweep_v2 seeds/ctavg/multi-subnet features/ZOH/progress/callables & _run_network_v2."""
    backend = CppBackend()
    dt_fast = 0.1
    dt_slow = 0.2  # K_slow = 2
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float64)

    # 7a. Stochastic v2 sweep (per-node override forcing _sweep_v2) with explicit noise_seeds.
    def _build_stoch_ns():
        sn = Subnetwork(
            name="sn",
            model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.HeunStochastic(
                dt=dt_fast,
                noise=noise.Additive(nsig=np.array([0.25]), noise_seed=7),
            ),
            nnodes=2,
            projections=[],
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    x0_2 = np.array([[[0.3], [-0.4]]], dtype=np.float64)
    res_s1 = backend.sweep(
        _build_stoch_ns(),
        {"sn.gamma[0]": [-0.5, -0.5]},
        nstep=12,
        width=1,
        n_workers=1,
        monitor="tavg",
        initial_states=[x0_2.copy()],
        noise_seeds=np.array([101, 909], dtype=np.uint64),
    )
    res_s2 = backend.sweep(
        _build_stoch_ns(),
        {"sn.gamma[0]": [-0.5, -0.5]},
        nstep=12,
        width=1,
        n_workers=1,
        monitor="tavg",
        initial_states=[x0_2.copy()],
        noise_seeds=np.array([101, 910], dtype=np.uint64),
    )
    np.testing.assert_array_equal(res_s1.tavg["sn"][0], res_s2.tavg["sn"][0])
    assert float(np.max(np.abs(res_s1.tavg["sn"][1] - res_s2.tavg["sn"][1]))) > 1e-4

    # 7b. Multi-subnet multi-dt _sweep_v2: ctavg, per-subnet online_features (with per-subnet dt),
    #     ZOH master-grid length, progress callback, callable features with retain_traces True/False.
    def _build_multi_dt_ns():
        sn_f = Subnetwork(
            name="fast",
            model=models.Linear(gamma=np.array([-0.4])),
            scheme=integrators.HeunDeterministic(dt=dt_fast),
            nnodes=2,
            projections=[],
        ).configure()
        sn_s = Subnetwork(
            name="slow",
            model=models.Linear(gamma=np.array([-0.3])),
            scheme=integrators.HeunDeterministic(dt=dt_slow),
            nnodes=2,
            projections=[],
        ).configure()
        p_fs = InterProjection(
            source=sn_f,
            target=sn_s,
            weights=sp.csr_matrix(w2.copy()),
            lengths=sp.csr_matrix(l2.copy()),
            cv=1.0,
            dt=dt_fast,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
        )
        p_sf = InterProjection(
            source=sn_s,
            target=sn_f,
            weights=sp.csr_matrix(w2.copy()),
            lengths=sp.csr_matrix(l2.copy()),
            cv=1.0,
            dt=dt_slow,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
        )
        return NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    x0_f = np.array([[[0.5], [-0.2]]], dtype=np.float64)
    x0_s = np.array([[[-0.3], [0.6]]], dtype=np.float64)
    custom_peak = lambda ts, fs=1.0: np.max(np.abs(ts), axis=0)

    # Reject callable features when retain_traces=False.
    with pytest.raises(ValueError, match="Callable|retain_traces"):
        backend.sweep(
            _build_multi_dt_ns(),
            {"fast.gamma[0]": [-0.3, -0.6]},
            nstep=16,
            width=1,
            n_workers=1,
            monitor="tavg",
            retain_traces=False,
            initial_states=[x0_f.copy(), x0_s.copy()],
            features=[custom_peak],
        )

    # Retain traces = True: evaluates both string & callable features, preserves ctavg & ZOH length.
    nstep_m = 32
    res_m = backend.sweep(
        _build_multi_dt_ns(),
        {"fast.gamma[0]": [-0.3, -0.6]},
        nstep=nstep_m,
        width=1,
        n_workers=1,
        monitor="tavg",
        retain_traces=True,
        progress=True,
        initial_states=[x0_f.copy(), x0_s.copy()],
        features=["mean", "spectrum_stats", custom_peak],
    )
    assert res_m.ctavg is not None and set(res_m.ctavg.keys()) == {"fast", "slow"}
    assert res_m.tavg["fast"].shape[1] == nstep_m
    assert res_m.tavg["slow"].shape[1] == nstep_m  # ZOH expanded to master-grid length
    assert res_m.online_features is not None
    assert set(res_m.online_features.keys()) == {"fast", "slow"}
    for sname in ("fast", "slow"):
        assert "mean" in res_m.online_features[sname]
        assert "spectrum_stats" in res_m.online_features[sname]
        assert custom_peak in res_m.online_features[sname]
        assert np.all(np.isfinite(res_m.online_features[sname][custom_peak]))

    # Verify progress callback fires with expected completion counts via run_ir_sweep_result.
    prog_calls = []
    res_prog = run_ir_sweep_result(
        _build_multi_dt_ns(),
        nstep=16,
        param_grid={"fast.gamma[0]": [-0.3, -0.6]},
        monitor="tavg",
        width=1,
        n_threads=1,
        retain_traces=False,
        features=["mean", "spectrum_stats"],
        initial_states=[x0_f.copy(), x0_s.copy()],
        progress=lambda done, tot: prog_calls.append((done, tot)),
    )
    assert prog_calls and prog_calls[-1] == (2, 2)
    assert res_prog.online_features is not None and set(res_prog.online_features.keys()) == {"fast", "slow"}

    # 7c. run_network on multi-subnet homogeneous-VOI NetworkSet returns per-subnet split outputs,
    #     and monitors=None with K_j > 1 returns master-grid ZOH with legacy timestamps.
    outs_split = backend.run_network(
        _build_multi_dt_ns(),
        nstep=8,
        initial_states=[x0_f.copy(), x0_s.copy()],
        monitors=[monitors.Raw()],
    )
    assert len(outs_split) == 1
    assert len(outs_split[0]) == 2  # split per subnet

    outs_none = backend.run_network(
        _build_multi_dt_ns(),
        nstep=8,
        initial_states=[x0_f.copy(), x0_s.copy()],
        monitors=None,
    )
    assert len(outs_none) == 2
    t_slow_zoh, y_slow_zoh, c_slow_zoh = outs_none[1]
    assert len(t_slow_zoh) == 8
    assert y_slow_zoh.shape[0] == 8 and c_slow_zoh.shape[0] == 8
    expected_legacy_t = np.arange(1, 9, dtype=np.float64) * float(np.float32(dt_fast))
    np.testing.assert_allclose(t_slow_zoh, expected_legacy_t, rtol=1e-12, atol=1e-12)

    # 7d. MosaicLegacy EEG/MEG/iEEG timestamps are NOT shifted by +0.5*dt, while bare Projection is.
    sn_ts = Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=3,
        projections=[],
    ).configure()
    ns_ts = NetworkSet(subnets=[sn_ts], projections=[]).configure()
    x0_3 = np.array(
        [[[0.2], [-0.3], [0.4]], [[-0.1], [0.2], [-0.2]]], dtype=np.float64
    )
    per = 0.4  # istep = 4 -> midpoint (4 - 2)*0.1 = 0.2, 0.6; legacy shift +0.05 -> 0.25, 0.65
    hl_outs = run_mosaic_slice(
        ns_ts,
        8,
        initial_states=[x0_3],
        monitors=[
            _make_bare_projection_monitor(period=per, obsnoise=None),
            _make_eeg_monitor(period=per, reference=None, obsnoise=None),
            _make_meg_monitor(period=per, obsnoise=None),
            _make_ieeg_monitor(period=per, obsnoise=None),
        ],
        profile=ir.ScientificProfile.MosaicLegacy,
    )
    t_p_hl, t_e_hl, t_m_hl, t_i_hl = [o[0] for o in hl_outs]
    np.testing.assert_allclose(t_e_hl, np.array([0.2, 0.6]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_m_hl, np.array([0.2, 0.6]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_i_hl, np.array([0.2, 0.6]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        t_p_hl,
        np.array([2.5, 6.5]) * float(np.float32(0.1)),
        rtol=1e-12,
        atol=1e-12,
    )


def test_run_sweep_multi_proj_recorder_raw_bold_isolation_and_clear_cache():
    dt = 0.1
    # 1. Subnetwork.add_monitor(Raw()) + MosaicSimulator.configure() does NOT raise ZeroDivisionError
    sn_raw = Subnetwork(name="s", model=models.Linear(gamma=np.array([-0.1])),
                        scheme=integrators.EulerDeterministic(dt=dt), nnodes=2)
    sn_raw.add_monitor(monitors.Raw())
    ns_raw = NetworkSet(subnets=[sn_raw], projections=[])
    msim = MosaicSimulator(nets=ns_raw, simulation_length=1.0, backend="cpp")
    msim.configure()
    assert msim.run() == []
    rec_t, rec_y = sn_raw.monitors[0].to_arrays()
    assert rec_t.shape == (10,) and rec_y.shape == (10, 1, 2, 1)

    # 2. Brand-new Bold() instances do NOT inherit saved_bold_states from prior cc.run()
    m_b = models.Generic2dOscillator()
    m_b.configure()
    sn_b = Subnetwork(name="sb", model=m_b, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    ns_b = NetworkSet(subnets=[sn_b], projections=[]).configure()
    be = CppBackend()
    cc_b = be.compile(ns_b)
    x0_b = np.full((2, 2, 1), 0.2, dtype=np.float32)
    [(t1, y1)] = cc_b.run(40, monitors=[monitors.Bold(period=20.0)], initial_states=[x0_b])[0]
    [(t2, y2)] = cc_b.run(40, monitors=[monitors.Bold(period=20.0)], initial_states=[x0_b])[0]
    np.testing.assert_array_equal(t2, t1)
    np.testing.assert_allclose(y2, y1, rtol=1e-6, atol=1e-6)

    # 3. CompiledCppSim.run() rejects unsupported width= kwarg
    with pytest.raises(TypeError, match="width"):
        cc_b.run(5, width=4)

    # 4. Duplicate unnamed projections get deterministic #0 / #1 names & ambiguous unindexed raises ValueError
    w = sp.csr_matrix(np.array([[0.0, 0.3], [0.3, 0.0]], dtype=np.float32))
    l = sp.csr_matrix(np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float32))
    s_a = Subnetwork(name="A", model=models.Linear(gamma=np.array([-0.1])),
                     scheme=integrators.EulerDeterministic(dt=dt), nnodes=2).configure()
    s_b = Subnetwork(name="B", model=models.Linear(gamma=np.array([-0.1])),
                     scheme=integrators.EulerDeterministic(dt=dt), nnodes=2).configure()
    p0 = InterProjection(source=s_a, target=s_b, source_cvar=np.array([0]), target_cvar=np.array([0]),
                         weights=w, lengths=l, cfun=MosaicLinear(), scale=1.0, cv=1.0, dt=dt)
    p1 = InterProjection(source=s_a, target=s_b, source_cvar=np.array([0]), target_cvar=np.array([0]),
                         weights=w, lengths=l, cfun=MosaicLinear(), scale=1.0, cv=1.0, dt=dt)
    ns_dup = NetworkSet(subnets=[s_a, s_b], projections=[p0, p1]).configure()
    net_dup, _ = ir_adapters.lower_mosaic_network(ns_dup, monitors=[])
    assert [p.name for p in net_dup.projections] == ["A_to_B#0", "A_to_B#1"]
    with pytest.raises(ValueError, match="Ambiguous"):
        be.sweep(ns_dup, {"A_to_B.scale": np.array([0.5, 1.5], dtype=np.float32)}, nstep=5, width=1)
    sw_ok = be.sweep(ns_dup, {"A_to_B#1.scale": np.array([0.5, 1.5], dtype=np.float32)}, nstep=5, width=1)
    assert sw_ok.tavg["B"].shape[0] == 2

    # 5. run_sweep() handles proj_scale, rejects empty descriptor with columns, rejects bold_period
    out_rs = be.run_sweep(
        ns_dup,
        np.array([0.5, 1.5], dtype=np.float32),
        nstep=5,
        sweep_descriptor=[{"type": "proj_scale", "projection": "A_to_B#0"}],
        width=1,
    )
    assert len(out_rs) == 2
    with pytest.raises(ValueError, match="sweep_descriptor"):
        be.run_sweep(ns_dup, np.array([[1.0], [2.0]], dtype=np.float32), nstep=5, sweep_descriptor=[])
    with pytest.raises(NotImplementedError, match="bold_period"):
        be.run_sweep(ns_dup, np.array([0.5], dtype=np.float32), nstep=5,
                     sweep_descriptor=[{"type": "proj_scale", "projection": "A_to_B#0"}],
                     bold_period=2000.0)

    # 6. Unconfigured IntraProjection with string cvar lowers cleanly
    ip_str = IntraProjection(weights=w, lengths=l, cv=1.0, dt=dt,
                             source_cvar=np.array([0], dtype=np.int_),
                             target_cvar=np.array([0], dtype=np.int_))
    ip_str.__dict__["source_cvar"] = "V"
    ip_str.__dict__["target_cvar"] = "V"
    sn_un = Subnetwork(
        name="u",
        model=models.Generic2dOscillator(),
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=2,
        projections=[ip_str],
    )
    sn_un.model.configure()
    ns_un = NetworkSet(subnets=[sn_un], projections=[])
    ns_spec_un, _ = ir_adapters.lower_mosaic_network(ns_un, monitors=[])
    assert len(ns_spec_un.projections) == 1
    assert [
        (list(ch.src_cvars), int(ch.tgt_cvar))
        for ch in ns_spec_un.projections[0].channels
    ] == [([0], 0)]


def test_online_feature_accum_overflow_no_segfault():
    # Direct Python OnlineFeatureAccum overflow check (no segfault) + compute_features order cap (M-06)
    acc = _cpp.OnlineFeatureAccum(width=16)
    with pytest.raises((OverflowError, ValueError)):
        acc.reset(1 << 30, 1 << 30)

    ts = np.zeros((32, 2), dtype=np.float32)
    with pytest.raises((ValueError, OverflowError)):
        _cpp.compute_features(ts, ["spectrum_moments"], order=2147483647)

    dt = 0.1
    sn = Subnetwork(
        name="s", model=models.Linear(gamma=np.array([-0.2])),
        scheme=integrators.EulerDeterministic(dt=dt), nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    be = CppBackend()
    # Feature sweep runs cleanly
    sw = be.sweep(
        ns,
        {"s.gamma": np.array([-0.2, -0.4], dtype=np.float32)},
        nstep=10,
        features=["mean", "var", "std"],
        width=1,
    )
    feats = sw.features(["mean", "var", "std"], subnet="s")
    assert np.all(np.isfinite(feats["mean"]))
    assert np.all(np.isfinite(feats["std"]))


def test_wide_abort_partial_tail_snapshot_projection_obsnoise_and_sweep_params(tmp_path):
    dt = 0.1
    be = CppBackend()

    # 1. M-01: cc_wide.run(10, progress=cb) with early return False at step 3
    sn_w = Subnetwork(
        name="s", model=models.Linear(gamma=np.array([-0.2])),
        scheme=integrators.EulerDeterministic(dt=dt), nnodes=2,
    ).configure()
    ns_w = NetworkSet(subnets=[sn_w], projections=[]).configure()
    cc_w = be.compile(ns_w, width=4)
    seen_steps = []

    def _stop_at_3(step, total):
        seen_steps.append((step, total))
        return step < 3

    out_ab = cc_w.run(10, progress=_stop_at_3, return_snapshot=False)
    assert out_ab[0][1].shape == (3, 1, 2, 4)
    assert any(s >= 3 for s, _ in seen_steps)

    out_ab_s, snap_ab = cc_w.run(10, progress=_stop_at_3, return_snapshot=True)
    assert out_ab_s[0][1].shape == (3, 1, 2, 4)
    assert snap_ab["step"] == 3

    # 2. M-03: IrRunner run(7) -> run(0) (0 phantom samples) and partial-tail snapshot/restore
    net_s, mon_s = ir_adapters.lower_mosaic_network(
        ns_w, monitors=[monitors.TemporalAverage(period=0.5)],
        profile=ir.ScientificProfile.MosaicLegacy,
    )
    mon_s[0].flush_partial_tail = True
    cnet_m3 = ir.compile_network(net_s)
    plan_m3 = ir.plan_monitors(cnet_m3, mon_s)
    r_m3 = ir.IrRunner(cnet_m3, plan_m3)
    r_m3.set_initial_state(0, np.ones((1, 2, 1), dtype=np.float32))
    [(t7, y7)] = r_m3.run(7)
    assert y7.shape[0] == 2  # 1 full (5) + 1 partial tail (2)
    [(t0, y0)] = r_m3.run(0)
    assert t0.shape == (0,) and y0.shape[0] == 0

    r_split = ir.IrRunner(cnet_m3, plan_m3)
    r_split.set_initial_state(0, np.ones((1, 2, 1), dtype=np.float32))
    r_split.advance(7)
    r_split.finalize_partial_tails()
    ck_pre_drain = r_split.snapshot()  # contains full#1 only (NO phantom partial tail!)
    [(ts1, ys1)] = r_split.drain()     # drains full#1 + transient partial tail (2 samples)
    assert ys1.shape[0] == 2
    ck_post_drain = r_split.snapshot()  # drained: 0 pending samples, accumulator at step 7

    r_full = ir.IrRunner(cnet_m3, plan_m3)
    r_full.set_initial_state(0, np.ones((1, 2, 1), dtype=np.float32))
    [(tf, yf)] = r_full.run(10)

    r_res_pre = ir.IrRunner(cnet_m3, plan_m3)
    r_res_pre.restore(ck_pre_drain)
    [(ts2_pre, ys2_pre)] = r_res_pre.run(3)
    assert ys2_pre.shape[0] == 2  # full#1 (from ck_pre_drain) + full#2 (NO phantom partial tail!)
    np.testing.assert_allclose(ys2_pre, yf, rtol=1e-5, atol=1e-5)

    r_res_post = ir.IrRunner(cnet_m3, plan_m3)
    r_res_post.restore(ck_post_drain)
    [(ts2_post, ys2_post)] = r_res_post.run(3)
    assert ys2_post.shape[0] == 1  # remaining 3 ticks complete full#2 cleanly
    np.testing.assert_allclose(ys2_post[0], yf[1], rtol=1e-5, atol=1e-5)

    # 3. M-04: Projection(obsnoise) live sync, wide noise_seeds + resume, host fallback truncation
    m_p = models.Generic2dOscillator(variables_of_interest=("V",))
    m_p.configure()
    sn_p = Subnetwork(
        name="p", model=m_p, scheme=integrators.HeunDeterministic(dt=dt), nnodes=3
    ).configure()
    ns_p = NetworkSet(subnets=[sn_p], projections=[]).configure()
    obs_nz = noise.Additive(nsig=np.array([0.2]), ntau=0.5, noise_seed=55)
    proj_m = monitors.Projection(period=0.5, obsnoise=obs_nz)
    proj_m.gain = np.array([[1.0, -0.5, 0.25], [0.0, 0.5, 1.0]], dtype=np.float32)

    cc_p1 = be.compile(ns_p)
    rs_obs_before = copy.deepcopy(obs_nz.random_stream.get_state())
    cc_p1.run(10, monitors=[proj_m])
    assert not np.array_equal(obs_nz.random_stream.get_state()[1], rs_obs_before[1])
    assert obs_nz._eta is not None and np.any(obs_nz._eta != 0.0)

    # Wide Projection(obsnoise) with noise_seeds -> distinct lanes AND clean resume
    obs_nz_w = noise.Additive(nsig=np.array([0.3]), ntau=0.0, noise_seed=77)
    proj_w = monitors.Projection(period=0.5, obsnoise=obs_nz_w)
    proj_w.gain = proj_m.gain.copy()
    cc_pw = be.compile(ns_p, width=4)
    [[(tp1, yp1)]], snap_pw = cc_pw.run(
        10, monitors=[proj_w], noise_seeds=[11, 22, 33, 44], return_snapshot=True
    )
    assert yp1.shape == (2, 1, 2, 4)
    assert not np.allclose(yp1[..., 0], yp1[..., 1])
    [[(tp2, yp2)]] = cc_pw.resume(snap_pw, 10, monitors=[proj_w])
    assert yp2.shape == (2, 1, 2, 4)

    # Host fallback Projection (cc_host.enable_kernel_monitors = False) truncates incomplete tail
    proj_host = monitors.Projection(period=0.5, obsnoise=None)
    proj_host.gain = proj_m.gain.copy()
    cc_host = be.compile(ns_p)
    cc_host.enable_kernel_monitors = False
    [[(th, yh)]] = cc_host.run(7, monitors=[proj_host])
    assert th.shape == (1,) and yh.shape == (1, 1, 2, 1)

    # 4. M-05 & N-05: Classic eligibility guards & 0-step _prepare_stimulus
    sim_empty_cvar = _make_uniform_classic_sim(backend="auto", dt=dt)
    sim_empty_cvar.model.cvar = np.array([], dtype=int)
    assert ir_adapters.check_classic_cpp_support(sim_empty_cvar)[0] is False

    sim_empty_voi = _make_uniform_classic_sim(backend="auto", dt=dt)
    sim_empty_voi.model.variables_of_interest = ()
    assert ir_adapters.check_classic_cpp_support(sim_empty_voi)[0] is False

    class Gaussian(equations.Gaussian):
        def evaluate(self, var):
            return np.zeros_like(var)

    with pytest.raises(NotImplementedError):
        ir_adapters._lower_equation(
            Gaussian(parameters={"amp": 1.0, "midpoint": 0.5, "sigma": 0.2, "offset": 0.0})
        )

    class Gamma(equations.Gamma):
        def evaluate(self, var):
            return np.zeros_like(var)

    conn_g = _make_uniform_conn(n=3, dt=dt)
    # Shadowed Gamma subclass on Bold.hrf_kernel must NOT be silently accepted as stock HRF
    sim_hrf_sub = _make_uniform_classic_sim(
        conn=conn_g,
        mons=[monitors.Bold(period=20.0, hrf_kernel=Gamma())],
        backend="auto",
        dt=dt,
    )
    assert ir_adapters.check_classic_cpp_support(sim_hrf_sub)[0] is False

    stim_gs = patterns.StimuliRegion(
        temporal=equations.GeneralizedSigmoid(parameters={"low": 0.0, "high": 1.0, "midpoint": 0.5, "sigma": 0.0}),
        connectivity=conn_g,
        weight=np.array([1.0, 0.0, 0.0]),
    )
    assert ir_adapters.check_classic_cpp_support(
        _make_uniform_classic_sim(conn=conn_g, stimulus=stim_gs, backend="auto", dt=dt)
    )[0] is False

    stim_dg = patterns.StimuliRegion(
        temporal=equations.DoubleGaussian(parameters={"amp_1": 1.0, "amp_2": 0.5, "midpoint_1": 0.5, "midpoint_2": 1.0, "sigma_1": 0.0, "sigma_2": 0.2}),
        connectivity=conn_g,
        weight=np.array([1.0, 0.0, 0.0]),
    )
    assert ir_adapters.check_classic_cpp_support(
        _make_uniform_classic_sim(conn=conn_g, stimulus=stim_dg, backend="auto", dt=dt)
    )[0] is False

    sim_2d = _make_uniform_classic_sim(backend="auto", dt=dt)
    sim_2d.current_state = np.zeros((2, 3), dtype=np.float64)
    assert ir_adapters.check_classic_cpp_support(sim_2d)[0] is False

    sim_ep_nan = _make_uniform_classic_sim(model=models.EpileptorCodim3(), backend="auto", dt=dt)
    sim_ep_nan.model.__dict__["N"] = np.array([np.nan])
    assert ir_adapters.check_classic_cpp_support(sim_ep_nan)[0] is False

    stim_zero = patterns.StimuliRegion(
        temporal=equations.PulseTrain(parameters={"onset": 0.2, "T": 1.0, "tau": 0.3, "amp": 0.5}),
        connectivity=conn_g,
        weight=np.array([1.0, 0.0, 0.0]),
    )
    sim_zero = _make_uniform_classic_sim(conn=conn_g, stimulus=stim_zero, backend="auto", dt=dt)
    sim_zero.run(n_steps=0)
    assert getattr(sim_zero.stimulus, "time", None) is not None

    # 5. M-09: Recorder(Raw(period=10.0)), Recorder(SubSample(period=0.0)), available_sweep_params, host Bold isolation, run_sweep validation
    from tvb.simulator.mosaic.recorder import Recorder

    sn_r10 = Subnetwork(
        name="r10", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=dt), nnodes=2,
    )
    sn_r10.add_monitor(monitors.Raw(period=10.0))
    ns_r10 = NetworkSet(subnets=[sn_r10], projections=[])
    msim_r10 = MosaicSimulator(nets=ns_r10, simulation_length=1.0, backend="cpp")
    msim_r10.configure()
    msim_r10.run()
    rt10, ry10 = sn_r10.monitors[0].to_arrays()
    assert rt10.shape == (10,) and ry10.shape == (10, 1, 2, 1)

    rec_bad = Recorder(monitor=monitors.SubSample(period=0.0))
    with pytest.raises(ValueError, match="period"):
        rec_bad.configure(1.0)

    w2 = sp.csr_matrix(np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float32))
    l2 = sp.csr_matrix(np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float32))
    sa = Subnetwork(name="A", model=models.Linear(gamma=np.array([-0.1])),
                    scheme=integrators.EulerDeterministic(dt=dt), nnodes=2).configure()
    sb = Subnetwork(name="B", model=models.Linear(gamma=np.array([-0.1])),
                    scheme=integrators.EulerDeterministic(dt=dt), nnodes=2).configure()
    pa = InterProjection(source=sa, target=sb, source_cvar=np.array([0]), target_cvar=np.array([0]),
                         weights=w2, lengths=l2, cfun=MosaicLinear(), scale=1.0, cv=1.0, dt=dt)
    pb = InterProjection(source=sa, target=sb, source_cvar=np.array([0]), target_cvar=np.array([0]),
                         weights=w2, lengths=l2, cfun=MosaicLinear(), scale=1.0, cv=1.0, dt=dt)
    ns_ab = NetworkSet(subnets=[sa, sb], projections=[pa, pb]).configure()
    avail = ns_ab.available_sweep_params()["projection"]
    assert "A_to_B#0.scale" in avail and "A_to_B#1.scale" in avail
    assert "A_to_B.scale" not in avail

    with pytest.raises((ValueError, TypeError)):
        be.run_sweep(ns_ab, np.array([0.5], dtype=np.float32), nstep=5,
                     sweep_descriptor=[{"type": "proj_scale", "projection": "A_to_B#0"}],
                     width=True)

    # Host Bold (cc_bh.enable_kernel_monitors = False) isolates fresh instances
    m_bh = models.Generic2dOscillator()
    m_bh.configure()
    sn_bh = Subnetwork(name="bh", model=m_bh, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    cc_bh = be.compile(NetworkSet(subnets=[sn_bh], projections=[]).configure())
    cc_bh.enable_kernel_monitors = False
    x0_bh = np.full((2, 2, 1), 0.2, dtype=np.float32)
    [(tb1, yb1)] = cc_bh.run(40, monitors=[monitors.Bold(period=20.0)], initial_states=[x0_bh])[0]
    [(tb2, yb2)] = cc_bh.run(40, monitors=[monitors.Bold(period=20.0)], initial_states=[x0_bh])[0]
    np.testing.assert_allclose(yb2, yb1, rtol=1e-6, atol=1e-6)

    # 6. N-04: bare np.sin rejected; in-process _main(--hermetic) restores sys.modules["scipy"] & models
    with pytest.raises(ValueError, match="unsupported"):
        dfungen.translate("np.sin", {"x"}, {})
    real_scipy = sys.modules.get("scipy")
    real_model_cls = sys.modules["tvb.simulator.models.base"].Model
    rc = dfungen._main(["--hermetic", "--strict", "--only-supported", "--out-dir", str(tmp_path / "h_out")])
    assert rc == 0
    assert sys.modules.get("scipy") is real_scipy
    assert sys.modules["tvb.simulator.models.base"].Model is real_model_cls


def test_sweep_result_raw_times_metadata():
    """SweepResult.raw_times must expose explicit timestamps for secondary raw and subsample streams."""
    be = CppBackend()
    sn_f = Subnetwork(
        name="fast",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.1),
        nnodes=2,
    ).configure()
    sn_s = Subnetwork(
        name="slow",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.3),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn_f, sn_s], projections=[]).configure()
    ics = [np.ones((1, 2, 1), dtype=np.float32), np.ones((1, 2, 1), dtype=np.float32)]
    pgrid = {"slow.gamma": np.array([-0.5], dtype=np.float32)}

    # 1. monitor="raw", chunk_size=6, nstep=13 -> times has 3 chunk midpoints, raw_times has 13 master ticks
    sw_raw = be.sweep(
        ns, pgrid, nstep=13, chunk_size=6, monitor="raw", initial_states=ics, width=1
    )
    np.testing.assert_allclose(sw_raw.times, [0.35, 0.95, 1.3], atol=1e-5)
    assert sw_raw.raw_times is not None
    assert len(sw_raw.raw_times) == 13
    np.testing.assert_allclose(
        sw_raw.raw_times, np.arange(1, 14, dtype=np.float64) * 0.1, atol=1e-5
    )

    # 2. monitor="subsample", monitor_period=2, chunk_size=6, nstep=13 -> times has 3, raw_times has 6
    sw_sub = be.sweep(
        ns, pgrid, nstep=13, chunk_size=6, monitor="subsample", monitor_period=2,
        initial_states=ics, width=1,
    )
    np.testing.assert_allclose(sw_sub.times, [0.35, 0.95, 1.3], atol=1e-5)
    assert sw_sub.raw_times is not None
    assert len(sw_sub.raw_times) == 6
    np.testing.assert_allclose(
        sw_sub.raw_times, np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2]), atol=1e-5
    )

    # 3. monitor="tavg" (no secondary raw/subsample stream) -> raw_times is None
    sw_ta = be.sweep(
        ns, pgrid, nstep=13, chunk_size=6, monitor="tavg", initial_states=ics, width=1
    )
    assert sw_ta.raw_times is None


def test_sweep_unseeded_projection_obsnoise_and_sweepconfig_has_seed():
    """Unseeded SweepRunner must preserve Projection(obsnoise) live mt_state/_eta, and SweepConfig.has_seed must track seed."""
    ir = _cpp.ir
    be = CppBackend()

    sn = Subnetwork(
        name="s", nnodes=2, model=models.Linear(gamma=np.array([0.0])),
        scheme=integrators.EulerDeterministic(dt=0.1),
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    ic = [np.zeros((1, 2, 1), dtype=np.float32)]

    def _mk_proj(seed_rs=999, eta_val=5.0):
        nz = noise.Additive(
            nsig=np.array([0.1]), ntau=0.5, random_stream=np.random.RandomState(seed_rs)
        )
        nz.configure_coloured(0.1, (2, 1))
        nz._eta[:] = eta_val
        p = monitors.Projection(period=0.2, obsnoise=nz)
        p.gain = np.zeros((2, 2), dtype=np.float32)
        return p

    out_ir = be.run_ir(ns, 6, monitors=[_mk_proj(999, 5.0)], initial_states=ic, rng_mode="numpy")
    out_sw = be.sweep_ir(
        ns, 6, None, n_sweep=1, monitors=[_mk_proj(999, 5.0)],
        initial_states=ic, rng_mode="numpy", seed=None, width=1,
    )
    out_swr = ir_adapters.run_ir_sweep_result(
        ns, 6, None, n_sweep=1, monitors=[_mk_proj(999, 5.0)],
        initial_states=ic, rng_mode="numpy", seed=None, width=1,
    )
    np.testing.assert_allclose(out_sw.monitor_outputs[0][1][0], out_ir[0][1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out_swr.merged_tavg[0], out_ir[0][1], rtol=1e-6, atol=1e-6)

    # SweepConfig.has_seed ergonomics
    cfg_default = ir.SweepConfig(n_sweep=1, n_steps=6)
    assert cfg_default.has_seed is False
    cfg_seeded = ir.SweepConfig(n_sweep=1, n_steps=6, seed=999)
    assert cfg_seeded.has_seed is True
    cfg_mut = ir.SweepConfig()
    assert cfg_mut.has_seed is False
    cfg_mut.seed = 123
    assert cfg_mut.has_seed is True

    # Invalid seed / row_seeds in sweep_ir / run_ir_sweep
    u64_max = (1 << 64) - 1
    for bad_s in (True, -1, u64_max + 1):
        with pytest.raises(ValueError):
            be.sweep_ir(ns, 4, None, n_sweep=1, seed=bad_s, width=1)
        with pytest.raises(ValueError):
            ir_adapters.run_ir_sweep(ns, 4, None, n_sweep=1, seed=bad_s, width=1)
    for bad_rs in ([True, 2], [-1, 2], [0, u64_max + 1]):
        with pytest.raises(ValueError):
            be.sweep_ir(ns, 4, None, n_sweep=2, row_seeds=bad_rs, width=1)
        with pytest.raises(ValueError):
            ir_adapters.run_ir_sweep(ns, 4, None, n_sweep=2, row_seeds=bad_rs, width=1)

    # Local Recorder Projection(obsnoise) at width=4 (seed=None & seed=77) matches fast vs snapshot
    cc4 = be.compile(ns, width=4)
    p_a = _mk_proj(321, 2.5)
    p_b = _mk_proj(321, 2.5)
    _, sub_fast = cc4.run(
        6, initial_states=ic, subnet_monitors={"s": [p_a]},
        return_snapshot=False, rng_mode="numpy",
    )
    _, _, sub_snap = cc4.run(
        6, initial_states=ic, subnet_monitors={"s": [p_b]},
        return_snapshot=True, rng_mode="numpy",
    )
    np.testing.assert_allclose(sub_fast["s"][0][1], sub_snap["s"][0][1], rtol=1e-6, atol=1e-6)

    _, sub_fast_s = cc4.run(
        6, initial_states=ic, subnet_monitors={"s": [_mk_proj(321, 2.5)]},
        return_snapshot=False, rng_mode="philox", seed=77,
    )
    _, _, sub_snap_s = cc4.run(
        6, initial_states=ic, subnet_monitors={"s": [_mk_proj(321, 2.5)]},
        return_snapshot=True, rng_mode="philox", seed=77,
    )
    np.testing.assert_allclose(sub_fast_s["s"][0][1], sub_snap_s["s"][0][1], rtol=1e-6, atol=1e-6)


def test_sweep_subsample_and_raw_online_features_parity():
    """Online string features on monitor='subsample'/'raw' must match sw.raw, callable features, and retain_traces=False."""
    be = CppBackend()
    sn = Subnetwork(
        name="s",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.1),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    ic = [np.ones((1, 2, 1), dtype=np.float32)]
    pg = {"s.gamma": np.array([-0.5, -0.25], dtype=np.float32)}
    mean_fn = lambda x: x.mean(axis=0)  # noqa: E731

    # 1. monitor="subsample", monitor_period=2
    r_sub_t = be.sweep(
        ns, pg, nstep=13, monitor="subsample", monitor_period=2,
        features=["mean", mean_fn], initial_states=ic, retain_traces=True, width=1,
    )
    r_sub_f = be.sweep(
        ns, pg, nstep=13, monitor="subsample", monitor_period=2,
        features=["mean"], initial_states=ic, retain_traces=False, width=1,
    )
    expected_sub_mean = r_sub_t.raw["s"].mean(axis=1)[..., 0]
    np.testing.assert_allclose(r_sub_t.online_features["s"]["mean"], expected_sub_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r_sub_f.online_features["s"]["mean"], expected_sub_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r_sub_t.online_features["s"][mean_fn], expected_sub_mean, rtol=1e-5, atol=1e-6)

    # 2. monitor="raw", chunk_size=6 (non-dividing nstep=13)
    r_raw_t = be.sweep(
        ns, pg, nstep=13, chunk_size=6, monitor="raw",
        features=["mean", mean_fn], initial_states=ic, retain_traces=True, width=1,
    )
    r_raw_f = be.sweep(
        ns, pg, nstep=13, chunk_size=6, monitor="raw",
        features=["mean"], initial_states=ic, retain_traces=False, width=1,
    )
    expected_raw_mean = r_raw_t.raw["s"].mean(axis=1)[..., 0]
    np.testing.assert_allclose(r_raw_t.online_features["s"]["mean"], expected_raw_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r_raw_f.online_features["s"]["mean"], expected_raw_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r_raw_t.online_features["s"][mean_fn], expected_raw_mean, rtol=1e-5, atol=1e-6)


def test_multidt_sweep_per_subnet_raw_times_metadata():
    """Verify native non-master multi-dt grids populate raw_times_by_subnet and set raw_times=None."""
    # Native non-master multi-dt grids must populate raw_times_by_subnet and set raw_times=None
    fast = Subnetwork(
        name="fast",
        nnodes=2,
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1),
    ).configure()
    slow = Subnetwork(
        name="slow",
        nnodes=2,
        model=models.JansenRit(),
        scheme=integrators.EulerDeterministic(dt=0.3),
    ).configure()
    slow.stimuli = [
        pulse_stim(
            slow,
            amplitude=1.0,
            onset=0.0,
            period=1.0,
            pulse_width=0.15,
            target_node=0,
            target_cvar=0,
            simulation_length=2.0,
        )
    ]
    slow.configure()
    ns = NetworkSet(subnets=[fast, slow], projections=[]).configure()
    pg = {"fast.gamma": np.array([-0.1], dtype=np.float32)}
    ic = [np.ones((1, 2, 1), dtype=np.float32), np.zeros((6, 2, 1), dtype=np.float32)]

    r_raw = ir_adapters.run_ir_sweep_result(
        ns, 13, pg, monitor="raw", initial_states=ic, master_clock_local=False, master_grid_zoh=False
    )
    assert r_raw.raw_times is None
    assert r_raw.raw_times_by_subnet is not None
    assert r_raw.raw_times_by_subnet["fast"].shape == (13,)
    assert r_raw.raw_times_by_subnet["slow"].shape == (4,)

    r_sub = ir_adapters.run_ir_sweep_result(
        ns,
        13,
        pg,
        monitor="subsample",
        monitor_period=2,
        initial_states=ic,
        master_clock_local=False,
        master_grid_zoh=False,
    )
    assert r_sub.raw_times is None
    assert r_sub.raw_times_by_subnet is not None
    assert r_sub.raw_times_by_subnet["fast"].shape == (6,)
    assert r_sub.raw_times_by_subnet["slow"].shape == (2,)

    r_shared = CppBackend().sweep(
        ns, pg, nstep=13, chunk_size=2, monitor="raw", initial_states=ic, width=1
    )
    assert r_shared.raw_times is not None and r_shared.raw_times.shape == (13,)
    assert r_shared.raw_times_by_subnet is not None
    np.testing.assert_allclose(r_shared.raw_times_by_subnet["fast"], r_shared.raw_times, atol=1e-6)
    np.testing.assert_allclose(r_shared.raw_times_by_subnet["slow"], r_shared.raw_times, atol=1e-6)


# =====================================================================
# Step 2 (§2.2, §2.3): Noise sweep overrides & extended SBI features
# =====================================================================


def test_step2_noise_sweep_overrides_nsig_noise_scale_and_wakeup():
    """SubnetNsig and SubnetNoiseScale overrides wake zero-nsig stochastic integrators and validate inputs."""
    sn = Subnetwork(
        name="mpr",
        nnodes=2,
        model=MontbrioPazoRoxin(),
        scheme=HeunStochastic(dt=0.1, noise=Additive(nsig=np.array([0.0]))),
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    ic = [np.tile(np.array([[0.2], [-1.5]], dtype=np.float32), (1, 2, 1))]

    # Wake up zero-base-nsig integrator via mpr.nsig
    r_nsig = ir_adapters.run_ir_sweep_result(
        ns,
        30,
        {"mpr.nsig": [0.0, 0.25]},
        monitor="raw",
        initial_states=ic,
        seed=123,
        width=1,
    )
    y0, y1 = r_nsig.merged_tavg[0], r_nsig.merged_tavg[1]
    # Check baseline against a deterministic integrator run with identical model
    sn_det = Subnetwork(
        name="mpr",
        nnodes=2,
        model=MontbrioPazoRoxin(),
        scheme=HeunDeterministic(dt=0.1),
    ).configure()
    ns_det = NetworkSet(subnets=[sn_det], projections=[]).configure()
    r_det = ir_adapters.run_ir_sweep_result(
        ns_det, 30, None, n_sweep=1, monitor="raw", initial_states=ic, width=1
    )
    np.testing.assert_allclose(y0, r_det.merged_tavg[0], atol=1e-6, rtol=1e-6)
    assert np.max(np.abs(y1 - y0)) > 1e-2

    # Svar-targeted override mpr.nsig.V + zero r noise leaves initial r deviation small vs V
    r_svar = ir_adapters.run_ir_sweep_result(
        ns,
        10,
        {"mpr.nsig.V": [0.0, 0.5]},
        monitor="raw",
        initial_states=ic,
        seed=123,
        width=1,
    )
    np.testing.assert_allclose(r_svar.merged_tavg[0], r_det.merged_tavg[0][:10], atol=1e-6)
    assert np.max(np.abs(r_svar.merged_tavg[1, :, 1, :, :] - r_svar.merged_tavg[0, :, 1, :, :])) > 1e-2

    # Combined nsig + noise_scale and unambiguous "noise_scale" shorthand
    r_comb = ir_adapters.run_ir_sweep_result(
        ns,
        20,
        {"mpr.nsig": [0.2, 0.2], "mpr.noise_scale": [0.0, 2.0]},
        monitor="raw",
        initial_states=ic,
        seed=77,
        width=4,
    )
    np.testing.assert_allclose(r_comb.merged_tavg[0], r_det.merged_tavg[0][:20], atol=1e-6)
    r_eq = ir_adapters.run_ir_sweep_result(
        ns,
        20,
        {"mpr.nsig": [0.8, 0.8]},
        monitor="raw",
        initial_states=ic,
        seed=77,
        width=4,
    )
    np.testing.assert_allclose(r_comb.merged_tavg[1], r_eq.merged_tavg[1], atol=1e-5, rtol=1e-5)

    # Single-stochastic unambiguous "noise_scale" + CppBackend.sweep
    sn_nonzero = Subnetwork(
        name="mpr",
        nnodes=2,
        model=MontbrioPazoRoxin(),
        scheme=HeunStochastic(dt=0.1, noise=Additive(nsig=np.array([0.2]))),
    ).configure()
    ns_nonzero = NetworkSet(subnets=[sn_nonzero], projections=[]).configure()
    r_short = CppBackend().sweep(
        ns_nonzero, {"noise_scale": [0.0, 2.0]}, nstep=20, monitor="raw",
        initial_states=ic, seed=77, width=4,
    )
    np.testing.assert_allclose(r_short.merged_tavg[0], r_comb.merged_tavg[0], atol=1e-5)
    np.testing.assert_allclose(r_short.merged_tavg[1], r_comb.merged_tavg[1], atol=1e-5)

    # Legacy run_sweep descriptor support for noise_scale (row 0 with scale=0 matches deterministic)
    out_legacy = CppBackend().run_sweep(
        ns_nonzero,
        np.array([[0.0], [2.0]], dtype=np.float32),
        nstep=20,
        initial_states=ic,
        sweep_descriptor=[{"type": "noise_scale", "subnet": "mpr"}],
        width=4,
    )
    (_lt0, ldata0, _lc0) = out_legacy[0][0]
    (_lt1, ldata1, _lc1) = out_legacy[1][0]
    np.testing.assert_allclose(ldata0, r_comb.merged_tavg[0], atol=1e-5)
    assert np.max(np.abs(ldata1 - ldata0)) > 1e-2

    # Node-targeted lin.nsig[1] keeps node 0 silent when uncoupled with zero initial state
    sn_lin = Subnetwork(
        name="lin",
        nnodes=2,
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=HeunStochastic(dt=0.1, noise=Additive(nsig=np.array([0.0]))),
    ).configure()
    ns_lin = NetworkSet(subnets=[sn_lin], projections=[]).configure()
    r_node = ir_adapters.run_ir_sweep_result(
        ns_lin,
        20,
        {"lin.nsig[1]": [0.5]},
        monitor="raw",
        initial_states=[np.zeros((1, 2, 1), dtype=np.float32)],
        seed=99,
        width=1,
    )
    np.testing.assert_allclose(r_node.merged_tavg[0, :, 0, 0, 0], 0.0, atol=1e-7)
    assert np.std(r_node.merged_tavg[0, :, 0, 1, 0]) > 1e-2

    # Validation: negative overrides & deterministic integrator rejection
    for bad_pg in (
        {"mpr.nsig": [-0.1]},
        {"mpr.noise_scale": [-1.0]},
    ):
        with pytest.raises(ValueError):
            ir_adapters.run_ir_sweep_result(ns, 5, bad_pg, monitor="raw", initial_states=ic)

    for bad_det_pg in ({"mpr.nsig": [0.1]}, {"mpr.noise_scale": [1.0]}):
        with pytest.raises(ValueError):
            ir_adapters.run_ir_sweep_result(ns_det, 5, bad_det_pg, monitor="raw", initial_states=ic)


def test_step2_monitor_obsnoise_scale_override():
    """MonitorObsNoiseScale scales Projection obsnoise linearly and rejects negative scales."""
    sn = Subnetwork(
        name="det",
        nnodes=2,
        model=models.Linear(gamma=np.array([0.0])),
        scheme=EulerDeterministic(dt=0.1),
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    ic = [np.zeros((1, 2, 1), dtype=np.float32)]

    def _mk_proj(scale_seed=321):
        nz = Additive(nsig=np.array([0.2]), random_stream=np.random.RandomState(scale_seed))
        p = monitors.Projection(period=0.2, obsnoise=nz)
        p.gain = np.zeros((2, 2), dtype=np.float32)
        return p

    # Shared RNG across sweep rows checks exact linear obsnoise scaling
    r_obs = ir_adapters.run_ir_sweep_result(
        ns,
        12,
        {"Projection.obsnoise_scale": [0.0, 1.0, 2.5]},
        monitors=[_mk_proj()],
        initial_states=ic,
        seed=55,
        shared_noise=True,
        width=4,
    )
    data = r_obs.merged_tavg
    assert data.shape[0] == 3
    np.testing.assert_allclose(data[0], 0.0, atol=1e-7)
    assert np.max(np.abs(data[1])) > 1e-2
    np.testing.assert_allclose(data[2], 2.5 * data[1], rtol=1e-5, atol=1e-5)

    # Independent per-row RNG also respects obsnoise_scale (zero at row 0, distinct nonzero rows 1 & 2)
    r_obs_ind = ir_adapters.run_ir_sweep_result(
        ns,
        12,
        {"Projection.obsnoise_scale": [0.0, 1.0, 2.5]},
        monitors=[_mk_proj()],
        initial_states=ic,
        seed=55,
        shared_noise=False,
        width=4,
    )
    np.testing.assert_allclose(r_obs_ind.merged_tavg[0], 0.0, atol=1e-7)
    assert np.max(np.abs(r_obs_ind.merged_tavg[2] - 2.5 * r_obs_ind.merged_tavg[1])) > 1e-2

    with pytest.raises(ValueError):
        ir_adapters.run_ir_sweep_result(
            ns,
            6,
            {"Projection.obsnoise_scale": [-0.5]},
            monitors=[_mk_proj()],
            initial_states=ic,
            seed=55,
        )


def test_step2_extended_features_cpp_python_parity_and_window_spatial():
    """Parity between C++ compute_features_v2 and pure Python across Tier-1 & Tier-2 SBI features."""
    rng = np.random.default_rng(2026)
    fs = 100.0  # dt = 10 ms -> 200 samples = 2000 ms
    T = 160
    N = 4
    S = 2
    t = np.arange(T, dtype=np.float64) / fs  # seconds
    times_ms = np.arange(T, dtype=np.float64) * (1000.0 / fs)

    # Construct multi-sweep structured oscillatory signals with clear peaks & block-varying FCD
    ts_3d = np.zeros((T, S, N), dtype=np.float64)
    for s in range(S):
        base = np.sin(2.0 * np.pi * (8.0 + 3.0 * s) * t)
        for i in range(N):
            phase = 0.25 * i
            # Halfway change coupling pattern so FCD captures nontrivial distribution
            mod = np.where(t < 0.8, np.sin(2.0 * np.pi * 6.0 * t + phase), np.cos(2.0 * np.pi * 11.0 * t - phase))
            ts_3d[:, s, i] = base + 0.6 * mod + 0.05 * rng.standard_normal(T)

    sc_tril = np.array([0.8, 0.3, 0.1, 0.7, 0.2, 0.6], dtype=np.float64)
    ext_names = [
        "mean",
        "std",
        "n_peaks",
        "first_peak_time",
        "mean_ibi",
        "fc_tril",
        "fc_fisher_z",
        "fc_summary",
        "fc_sc_corr",
        "fcd_summary",
        "kuramoto_sync",
        "stft_tokens",
    ]
    kw = dict(
        fs=fs,
        burn_in_ms=100.0,
        peak_threshold=0.2,
        peak_min_distance_ms=30.0,
        sc_tril=sc_tril,
        fcd_win_samples=20,
        fcd_step_samples=5,
        stft_win_samples=32,
        stft_hop_samples=16,
        stft_f_max_hz=45.0,
        times_ms=times_ms,
    )

    # Both 2D (T, N) and 3D (T, S, N)
    for arr in (ts_3d[:, 0, :], ts_3d):
        res_cpp = dict(feat.compute_features(arr, ext_names, use_cpp=True, **kw))
        res_py = dict(feat.compute_features(arr, ext_names, use_cpp=False, **kw))
        for k in ext_names:
            if k == "stft_tokens":
                tok_c = res_cpp[k]
                tok_p = res_py[k]
                assert tok_c.shape == tok_p.shape
                assert tok_c.shape[-2] > 0 and tok_c.shape[-1] >= N
                np.testing.assert_allclose(tok_c, tok_p, rtol=1e-4, atol=1e-4)
            else:
                assert res_cpp[k].shape == res_py[k].shape, f"shape mismatch for {k}"
                if k == "kuramoto_sync":
                    np.testing.assert_allclose(res_cpp[k], res_py[k], rtol=1e-3, atol=1e-3)
                else:
                    np.testing.assert_allclose(res_cpp[k], res_py[k], rtol=1e-5, atol=1e-5)

    # Empty sc_tril -> NaN fc_sc_corr; high threshold -> 0 peaks & NaN first_peak_time/mean_ibi
    res_nan = dict(
        feat.compute_features(
            ts_3d[:, 0, :],
            ["n_peaks", "first_peak_time", "mean_ibi", "fc_sc_corr"],
            use_cpp=True,
            fs=fs,
            peak_threshold=100.0,
            sc_tril=None,
        )
    )
    np.testing.assert_array_equal(res_nan["n_peaks"], 0.0)
    assert np.all(np.isnan(res_nan["first_peak_time"]))
    assert np.all(np.isnan(res_nan["mean_ibi"]))
    assert np.all(np.isnan(res_nan["fc_sc_corr"]))

    # Multi-window windows_ms parity
    kw_win = dict(
        fs=fs,
        windows_ms=[(100.0, 700.0), (800.0, 1500.0)],
        peak_threshold=0.0,
        sc_tril=sc_tril,
        fcd_win_samples=16,
        fcd_step_samples=4,
        times_ms=times_ms,
    )
    win_names = ["mean", "n_peaks", "fc_tril", "fc_summary", "fc_sc_corr", "fcd_summary", "kuramoto_sync"]
    w_cpp = dict(feat.compute_features(ts_3d, win_names, use_cpp=True, **kw_win))
    w_py = dict(feat.compute_features(ts_3d, win_names, use_cpp=False, **kw_win))
    for k in win_names:
        assert w_cpp[k].shape == w_py[k].shape
        assert w_cpp[k].shape[0] == 2  # 2 windows
        np.testing.assert_allclose(w_cpp[k], w_py[k], rtol=1e-3, atol=1e-3)

    # Spatial reductions: "mean", "mean_std", "roi_subset"
    for sr_mode, sr_extra in (
        ("mean", {}),
        ("mean_std", {}),
        ("roi_subset", {"roi_indices": [0, 2]}),
    ):
        sr_kw = {**kw, "spatial_reduction": sr_mode, **sr_extra}
        sr_names = ["mean", "n_peaks", "fc_tril"] if sr_mode == "roi_subset" else ["mean", "n_peaks"]
        s_c = dict(feat.compute_features(ts_3d, sr_names, use_cpp=True, **sr_kw))
        s_p = dict(feat.compute_features(ts_3d, sr_names, use_cpp=False, **sr_kw))
        for k in sr_names:
            assert s_c[k].shape == s_p[k].shape
            np.testing.assert_allclose(s_c[k], s_p[k], rtol=1e-5, atol=1e-5)


def test_step2_sweep_retain_traces_false_extended_online_features_and_non_finite():
    """retain_traces=False matches retain_traces=True on extended SBI features and flags had_non_finite."""
    sn = Subnetwork(
        name="lin",
        nnodes=3,
        model=models.Linear(gamma=np.array([-0.2])),
        scheme=HeunStochastic(dt=0.5, noise=Additive(nsig=np.array([0.05]))),
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    ic = [np.array([[[1.0], [-0.5], [0.25]]], dtype=np.float32)]

    feat_list = [
        "mean",
        "std",
        "n_peaks",
        "first_peak_time",
        "mean_ibi",
        "fc_tril",
        "fc_fisher_z",
        "fc_summary",
        "fc_sc_corr",
        "fcd_summary",
        "kuramoto_sync",
        "stft_tokens",
    ]
    fparams = {
        "burn_in_ms": 5.0,
        "peak_threshold": -0.2,
        "peak_min_distance_ms": 2.0,
        "sc_tril": [0.5, 0.2, 0.7],
        "fcd_win_samples": 12,
        "fcd_step_samples": 3,
        "stft_win_samples": 16,
        "stft_hop_samples": 8,
        "stft_f_max_hz": 500.0,
    }
    pg = {"lin.gamma": [-0.2, -0.4], "lin.noise_scale": [1.0, 2.0]}

    r_keep = CppBackend().sweep(
        ns, pg, nstep=60, monitor="tavg", monitor_period=1,
        retain_traces=True, features=feat_list, feature_params=fparams,
        initial_states=ic, seed=314, width=4,
    )
    r_drop = notebook.sweep(
        ns, 60, monitor="tavg", monitor_period=1,
        retain_traces=False, features=feat_list, feature_params=fparams,
        initial_states=ic, seed=314, width=4, **pg,
    )
    assert r_drop.raw is None and r_drop.merged_tavg is None
    assert not np.any(r_keep.had_non_finite)
    assert not np.any(r_drop.had_non_finite)
    assert r_keep.stft_token_shape == r_drop.stft_token_shape
    assert r_keep.stft_token_shape[0] > 0 and r_keep.stft_token_shape[1] > 0

    onl_keep = next(iter(r_keep.online_features.values()))
    onl_drop = next(iter(r_drop.online_features.values()))
    for k in feat_list:
        a_keep = np.asarray(onl_keep[k], dtype=np.float64)
        a_drop = np.asarray(onl_drop[k], dtype=np.float64)
        assert a_keep.shape == a_drop.shape
        np.testing.assert_allclose(a_drop, a_keep, rtol=1e-6, atol=1e-6, equal_nan=True)

    # r_drop.features(...) also exposes squeezed features even with retain_traces=False
    f_drop = r_drop.features(feat_list)
    assert set(f_drop.keys()) == set(feat_list)

    # Divergent sweep triggers had_non_finite only on the unstable simulation row
    sn_div = Subnetwork(
        name="lin",
        nnodes=2,
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=EulerDeterministic(dt=1.0),
    ).configure()
    ns_div = NetworkSet(subnets=[sn_div], projections=[]).configure()
    r_div = ir_adapters.run_ir_sweep_result(
        ns_div,
        250,
        {"lin.gamma": [-0.1, 2.0]},
        monitor="raw",
        retain_traces=False,
        features=["mean", "fc_summary"],
        initial_states=[np.ones((1, 2, 1), dtype=np.float32)],
        width=4,
    )
    assert r_div.had_non_finite.tolist() == [False, True]


def test_multi_dt_spectral_coherence_and_online_feature_parity():
    """Verify Phase 0 multi-dt scaling/rerun & CppBackend._ONLINE_FEATURE_NAMES."""
    from tvb.simulator.backend.cpp import CppBackend, features as feat, ir_adapters

    w_sc = sp.csr_matrix(
        np.array([[0.0, 0.4, 0.2], [0.4, 0.0, 0.5], [0.2, 0.5, 0.0]], dtype=np.float64)
    )
    l_sc = sp.csr_matrix(
        (np.full(w_sc.nnz, 4.0), w_sc.indices, w_sc.indptr), shape=w_sc.shape
    )
    sn_fast = Subnetwork(
        name="fast",
        nnodes=3,
        model=models.Generic2dOscillator(a=np.array([-0.5])),
        scheme=HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.02]), noise_seed=11)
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
        model=models.Generic2dOscillator(a=np.array([-0.5])),
        scheme=HeunStochastic(
            dt=1.0, noise=noise.Additive(nsig=np.array([0.02]), noise_seed=22)
        ),
        projections=[
            IntraProjection(
                weights=w_sc,
                lengths=l_sc,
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
        np.full((2, 3, 1), 0.1, dtype=np.float32),
        np.full((2, 3, 1), -0.1, dtype=np.float32),
    ]
    pg = {"fast.a": [-0.5, -0.3]}
    feat_list = [
        "welch_psd",
        "spectral_centroid",
        "soft_peak_freq",
        "spectral_coherence",
        "band_coherence",
    ]
    assert set(feat_list).issubset(CppBackend._ONLINE_FEATURE_NAMES)

    for has_band, welch_log in [(False, False), (False, True), (True, True)]:
        fp_kw = {
            "welch_nperseg": 16,
            "welch_noverlap": 8,
            "welch_log": welch_log,
            "soft_peak_temp": 0.25,
            "burn_in_ms": 10.0,
        }
        if has_band:
            fp_kw.update({"lo": 0.05, "hi": 0.4})

        # 1) Verify CppBackend.sweep (master_clock_local=True) accepts all new _ONLINE_FEATURE_NAMES
        cb_keep = CppBackend().sweep(
            ns,
            pg,
            nstep=128,
            monitor="raw",
            retain_traces=True,
            features=feat_list,
            feature_params=fp_kw,
            initial_states=ic,
            seed=99,
            width=4,
        )
        cb_drop = CppBackend().sweep(
            ns,
            pg,
            nstep=128,
            monitor="raw",
            retain_traces=False,
            features=feat_list,
            feature_params=fp_kw,
            initial_states=ic,
            seed=99,
            width=4,
        )
        for sname in ("fast", "slow"):
            for k in feat_list:
                np.testing.assert_allclose(
                    np.asarray(cb_drop.online_features[sname][k], dtype=np.float64),
                    np.asarray(cb_keep.online_features[sname][k], dtype=np.float64),
                    rtol=1e-5,
                    atol=1e-5,
                    equal_nan=True,
                )

        # 2) Verify UnifiedV2 native per-subnet dt scaling / rerun paths (master_clock_local=False)
        r_keep = ir_adapters.run_ir_sweep_result(
            ns,
            128,
            pg,
            monitor="raw",
            retain_traces=True,
            master_grid_zoh=False,
            features=feat_list,
            feature_params=fp_kw,
            rng_mode="philox",
            initial_states=ic,
            seed=99,
            width=4,
        )
        r_drop = ir_adapters.run_ir_sweep_result(
            ns,
            128,
            pg,
            monitor="raw",
            retain_traces=False,
            features=feat_list,
            feature_params=fp_kw,
            rng_mode="philox",
            initial_states=ic,
            seed=99,
            width=4,
        )
        for sname, fs_true in [("fast", 2.0), ("slow", 1.0)]:
            onl_k = r_keep.online_features[sname]
            onl_d = r_drop.online_features[sname]
            tr = np.asarray(r_keep.raw[sname], dtype=np.float64)
            t_ms = np.asarray(r_keep.raw_times_by_subnet[sname], dtype=np.float64)
            for k in feat_list:
                a_k = np.asarray(onl_k[k], dtype=np.float64)
                a_d = np.asarray(onl_d[k], dtype=np.float64)
                assert a_k.shape == a_d.shape
                np.testing.assert_allclose(a_d, a_k, rtol=1e-5, atol=1e-5, equal_nan=True)
                v_ref = np.stack(
                    [
                        np.asarray(
                            dict(
                                feat.compute_features(
                                    tr[si],
                                    [k],
                                    times_ms=t_ms,
                                    fs=fs_true,
                                    **fp_kw,
                                )
                            )[k],
                            dtype=np.float64,
                        )
                        for si in range(tr.shape[0])
                    ],
                    axis=0,
                )
                if v_ref.shape[-1] == 1:
                    v_ref = v_ref[..., 0]
                assert a_k.shape == v_ref.shape
                assert np.all(np.isfinite(a_k))
                np.testing.assert_allclose(a_k, v_ref, rtol=1e-5, atol=1e-5)




@pytest.mark.parametrize(
    "alias,canon",
    [
        ("kuramoto", "kuramoto_sync"),
        ("coherence", "spectral_coherence"),
        ("mean_abs_dev", "mad"),
        ("fc_corrcoef_tril", "fc_tril"),
    ],
)
@pytest.mark.parametrize("use_cpp", [False, True])
def test_compute_features_aliases_supported_on_both_backends(alias, canon, use_cpp):
    """Bug 8: Documented feature aliases must resolve cleanly in compute_features on both backends."""
    rng = np.random.default_rng(0)
    ts = rng.normal(size=(64, 3))
    out_alias = feat.compute_features(ts, [alias], fs=100.0, use_cpp=use_cpp)
    out_canon = feat.compute_features(ts, [canon], fs=100.0, use_cpp=use_cpp)
    assert len(out_alias) == 1 and len(out_canon) == 1
    assert out_alias[0][0] == canon
    np.testing.assert_allclose(out_alias[0][1], out_canon[0][1], rtol=1e-12, atol=1e-12)


def test_online_feature_accum_rejects_unknown_feature_before_update():
    """Bug 9: OnlineFeatureAccum.finalize must reject unsupported feature names even when n == 0."""
    from tvb.simulator.backend.cpp import _cpp

    acc = _cpp.OnlineFeatureAccum(8)
    acc.reset(2, 1, 1.0)
    with pytest.raises(ValueError, match="unknown feature"):
        acc.finalize(["welch_psd"])
    with pytest.raises(ValueError, match="unknown feature"):
        acc.finalize(["bogus_feature"])


@pytest.mark.parametrize("use_cpp", [False, True])
@pytest.mark.parametrize(
    "feature,bad_kw",
    [
        ("fcd_summary", {"fcd_win_samples": 1, "fcd_step_samples": 1}),
        ("fcd_summary", {"fcd_win_samples": 4, "fcd_step_samples": 0}),
        ("stft_tokens", {"stft_win_samples": 1, "fs": 100.0}),
        ("stft_tokens", {"stft_hop_samples": 0, "fs": 100.0}),
        ("stft_tokens", {"stft_f_max_hz": 0.0, "fs": 100.0}),
    ],
)
def test_edge_feature_options_rejected_on_both_backends(use_cpp, feature, bad_kw):
    """Bug 12: Invalid FCD/STFT edge options must raise ValueError on both Python and C++ backends."""
    rng = np.random.default_rng(0)
    ts = rng.normal(size=(64, 3))
    with pytest.raises(ValueError):
        feat.compute_features(ts, [feature], use_cpp=use_cpp, **bad_kw)


@pytest.mark.parametrize("bad_key", ["s0.gamma[-1]", "s0.nsig[-1]", "s0.nsig.x[-1]"])
def test_sweep_negative_node_index_rejected(bad_key):
    """Negative node indices like [-1] must raise ValueError instead of colliding with whole-subnet sentinel."""
    from tvb.simulator import integrators, models, noise
    from tvb.simulator.backend.cpp import CppBackend
    from tvb.simulator.mosaic import NetworkSet, Subnetwork

    sn = Subnetwork(
        name="s0",
        nnodes=3,
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.HeunStochastic(
            dt=0.1, noise=noise.Additive(nsig=np.array([1e-3]))
        ),
    ).configure()
    net = NetworkSet(subnets=[sn], projections=[]).configure()
    be = CppBackend()
    with pytest.raises(ValueError, match="Negative node index"):
        be.sweep(net, {bad_key: [0.05, 0.1]}, nstep=4)


def test_cpp_sweep_cv_half_integer_delay_matches_single_run():
    """Sweep cv delay rounding must use round-half-to-even matching single-run np.round."""
    from scipy import sparse as sp_mod
    from tvb.simulator import integrators, models, monitors
    from tvb.simulator.backend.cpp import CppBackend
    from tvb.simulator.mosaic import IntraProjection, Linear, NetworkSet, Simulator, Subnetwork

    w = sp_mod.csr_matrix([[0.0, 1.0], [0.0, 0.0]])
    # 1.25 / (1.0 * 0.5) = 2.5 -> round-half-to-even gives 2 (not 3)
    l = sp_mod.csr_matrix([[0.0, 1.25], [0.0, 0.0]])
    ic = np.array([[[0.0], [1.0]]], dtype=np.float64)

    def _make_net(cv):
        proj = IntraProjection(
            weights=w.copy(),
            lengths=l.copy(),
            cv=cv,
            dt=0.5,
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            cfun=Linear(a=np.array([1.0]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="s0",
            model=models.Linear(gamma=np.array([-1.0])),
            scheme=integrators.EulerDeterministic(dt=0.5),
            nnodes=2,
            projections=[proj],
        )
        net = NetworkSet(subnets=[sn], projections=[])
        net.configure()
        sn.configure()
        return net

    (_, y_single), = Simulator(
        nets=_make_net(1.0),
        monitors=[monitors.Raw(period=0.5)],
        simulation_length=3.0,
        backend="cpp",
    ).run(initial_conditions=[ic.copy()])

    res_sw = CppBackend().sweep(
        _make_net(2.0),
        {"s0.intra.cv": [1.0]},
        nstep=6,
        monitor="raw",
        initial_states=[ic.copy()],
    )
    y_sweep = res_sw.raw["s0"][0]
    np.testing.assert_allclose(y_sweep, y_single, rtol=1e-6, atol=1e-6)


def test_compute_features_indices_not_double_applied_in_python_fallback():
    """compute_features(..., indices=...) must strip 'indices' after spatial slicing before calling sub-features."""
    rng = np.random.default_rng(7)
    ts = rng.standard_normal((128, 5))
    idx = [0, 2, 4]

    res_cpp = dict(feat.compute_features(ts, ["mean", "fc_tril"], fs=100.0, indices=idx, use_cpp=True))
    res_py = dict(feat.compute_features(ts, ["mean", "fc_tril"], fs=100.0, indices=idx, use_cpp=False))
    np.testing.assert_allclose(res_py["mean"], res_cpp["mean"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_py["fc_tril"], res_cpp["fc_tril"], rtol=1e-6, atol=1e-6)

    # Custom callable on extended path accepting optional `indices` must not receive already-applied outer indices
    def _custom_sum(x, indices=None):
        assert indices is None
        return np.sum(x, axis=0)

    res_cb = dict(feat.compute_features(ts, ["fc_tril", _custom_sum], indices=idx, use_cpp=False))
    np.testing.assert_allclose(res_cb[_custom_sum].reshape(-1), ts[:, idx].sum(axis=0), rtol=1e-12, atol=1e-12)


def test_sweep_multi_dt_windowed_spectrum_stats_and_moments_parity():
    """Multi-dt rescaling of windowed spectrum_stats and spectrum_moments must scale the component axis, not n_windows."""
    sn_fast = Subnetwork(
        name="fast",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )
    sn_slow = Subnetwork(
        name="slow",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=2,
    )
    net = NetworkSet(subnets=[sn_fast, sn_slow], projections=[])

    # Case 1: n_windows=2 must not raise IndexError on spectrum_stats rescaling
    wins2 = [(0.0, 20.0), (20.0, 40.0)]
    res2 = run_ir_sweep_result(
        net,
        nstep=80,
        param_grid={"slow.a": np.array([-2.0])},
        features=["spectrum_stats"],
        feature_params={"windows_ms": wins2},
    )
    ref2 = dict(
        feat.compute_features(
            res2.raw["slow"][0].astype(np.float64),
            ["spectrum_stats"],
            fs=1.0,
            windows_ms=wins2,
            times_ms=res2.raw_times_by_subnet["slow"],
        )
    )
    np.testing.assert_allclose(
        res2.online_features["slow"]["spectrum_stats"][0],
        ref2["spectrum_stats"][..., 0],
        rtol=1e-4,
        atol=1e-5,
    )

    # Case 2: n_windows=3 must rescale components along axis 2, not windows along axis 1
    wins3 = [(0.0, 15.0), (15.0, 30.0), (30.0, 45.0)]
    res3 = run_ir_sweep_result(
        net,
        nstep=90,
        param_grid={"slow.a": np.array([-2.0])},
        features=["spectrum_stats", "spectrum_moments"],
        feature_params={"windows_ms": wins3},
    )
    ref3 = dict(
        feat.compute_features(
            res3.raw["slow"][0].astype(np.float64),
            ["spectrum_stats", "spectrum_moments"],
            fs=1.0,
            windows_ms=wins3,
            times_ms=res3.raw_times_by_subnet["slow"],
        )
    )
    for fn in ("spectrum_stats", "spectrum_moments"):
        np.testing.assert_allclose(
            res3.online_features["slow"][fn][0],
            ref3[fn][..., 0],
            rtol=1e-4,
            atol=1e-5,
        )


def test_sweep_unseeded_philox_uses_subnet_noise_seed():
    """Unseeded SweepRunner with Philox4x32 must seed from sn.noise.seed and match IrRunner."""
    be = CppBackend()

    def _make_ns(noise_seed):
        m = MontbrioPazoRoxin()
        m.configure()
        sn = Subnetwork(
            name="st",
            model=m,
            scheme=HeunStochastic(
                dt=0.1,
                noise=Additive(nsig=np.array([1e-2]), noise_seed=noise_seed),
            ),
            nnodes=2,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    ir_123 = np.asarray(
        be.run_ir(_make_ns(123), 10, monitors=[monitors.Raw()], rng_mode="philox")[0][1]
    )
    sw_123 = np.asarray(
        be.sweep_ir(
            _make_ns(123),
            10,
            {"st.tau": np.array([1.0], dtype=np.float32)},
            monitors=[monitors.Raw()],
            rng_mode="philox",
            device="cpu",
        ).monitor_outputs[0][1]
    )[0]
    sw_999 = np.asarray(
        be.sweep_ir(
            _make_ns(999),
            10,
            {"st.tau": np.array([1.0], dtype=np.float32)},
            monitors=[monitors.Raw()],
            rng_mode="philox",
            device="cpu",
        ).monitor_outputs[0][1]
    )[0]

    np.testing.assert_allclose(sw_123, ir_123, rtol=1e-6, atol=1e-6)
    assert not np.allclose(sw_123, sw_999)


def test_sweep_result_features_online_multi_component_parity():
    from tvb.simulator.backend.cpp import CppBackend

    w = np.array([[0.0, 0.2], [0.2, 0.0]])
    l = np.array([[0.0, 5.0], [5.0, 0.0]])
    dt = 0.1
    m = models.Generic2dOscillator(variables_of_interest=["V", "W"])
    m.configure()
    intra = IntraProjection(
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(l),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
        projections=[intra],
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    be = CppBackend()
    feats = ["temporal_moments", "welch_psd", "spectral_coherence"]
    fs = 1000.0 / dt
    res_onl = be.sweep(
        ns,
        {"ctx.a": [-2.0, -1.5]},
        nstep=200,
        width=1,
        n_workers=1,
        monitor="tavg",
        retain_traces=True,
        features=feats,
        feature_params={"fs": fs, "welch_nperseg": 64},
        device="cpu",
    )
    res_off = be.sweep(
        ns,
        {"ctx.a": [-2.0, -1.5]},
        nstep=200,
        width=1,
        n_workers=1,
        monitor="tavg",
        retain_traces=True,
        device="cpu",
    )

    for svar in (0, 1):
        onl = res_onl.features(feats, svar=svar, fs=fs, welch_nperseg=64)
        off = res_off.features(feats, svar=svar, fs=fs, welch_nperseg=64)
        for k in feats:
            assert onl[k].shape == off[k].shape
            np.testing.assert_allclose(onl[k], off[k], rtol=1e-6, atol=1e-6)


def test_classic_stream_generator_mid_and_final_state_mutations():
    """Closed-loop sim.current_state mutations mid-stream must push to C++ and
    final-step mutations (remaining == 0) must be preserved on generator exit."""
    conn = connectivity.Connectivity()
    conn.weights = np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float64)
    conn.tract_lengths = np.full((2, 2), 1.0, dtype=np.float64)
    np.fill_diagonal(conn.tract_lengths, 0.0)
    conn.speed = np.array([1.0], dtype=np.float64)
    conn.region_labels = np.array(["R0", "R1"])
    conn.centres = np.zeros((2, 3), dtype=np.float64)
    conn.configure()

    ic0 = np.array([[[0.1], [0.2]], [[-0.1], [-0.2]]], dtype=np.float64)
    conn.set_idelays(0.1)
    ic_hist = np.broadcast_to(ic0[None, ...], (conn.horizon, 2, 2, 1)).copy()

    def _make_sim(backend_name: str):
        sim = ClassicSimulator(
            model=models.Generic2dOscillator(),
            connectivity=conn,
            coupling=coupling.Linear(a=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=0.1),
            monitors=[monitors.Raw()],
            initial_conditions=ic_hist.copy(),
            simulation_length=0.4,
            backend=backend_name,
        )
        sim.configure()
        return sim

    sim_py = _make_sim("python")
    sim_cpp = _make_sim("auto")
    ys_py, ys_cpp = [], []
    for k, (raw_item,) in enumerate(sim_py(simulation_length=0.4)):
        ys_py.append(raw_item[1].copy())
        if k == 1:
            sim_py.current_state[0, 0, 0] += 0.75
    for k, (raw_item,) in enumerate(sim_cpp(simulation_length=0.4)):
        ys_cpp.append(raw_item[1].copy())
        if k == 1:
            sim_cpp.current_state[0, 0, 0] += 0.75
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(np.stack(ys_cpp), np.stack(ys_py), rtol=1e-4, atol=1e-4)

    sim_fin = _make_sim("auto")
    for k, _ in enumerate(sim_fin(simulation_length=0.3)):
        if k == 2:
            sim_fin.current_state[...] = 2.75
    assert sim_fin.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(sim_fin.current_state, 2.75, rtol=1e-6, atol=1e-6)


def test_cpp_backend_static_helpers_are_functions():
    """Ensure CppBackend static helpers do not have duplicate @staticmethod wrapping."""
    import inspect

    for name in (
        "_make_v2_subnet_monitor_list",
        "_resolve_callable_feature_trace_source",
        "_is_positive_int",
        "_resolve_cfun_desc_target",
    ):
        assert inspect.isfunction(getattr(CppBackend, name)), f"{name} is not a plain function"
        assert not isinstance(CppBackend.__dict__[name].__func__, staticmethod)


def test_raw_voi_zoh_sweep():
    """RawVoi in a multirate master_grid_zoh=True sweep must select variables_of_interest (not all svars)."""
    m_fast = models.Generic2dOscillator(variables_of_interest=["V", "W"])
    m_fast.configure()
    m_slow = models.Generic2dOscillator(variables_of_interest=["V", "W"])
    m_slow.configure()
    sn_fast = Subnetwork(
        name="fast",
        model=m_fast,
        scheme=HeunDeterministic(dt=0.1),
        nnodes=2,
    ).configure()
    sn_slow = Subnetwork(
        name="slow",
        model=m_slow,
        scheme=HeunDeterministic(dt=0.2),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[]).configure()

    ic_fast = np.zeros((2, 2, 1), dtype=np.float32)
    ic_slow = np.empty((2, 2, 1), dtype=np.float32)
    ic_slow[0, :, :] = 1.25
    ic_slow[1, :, :] = -0.75

    res = ir_adapters.run_ir_sweep_result(
        ns,
        6,
        {"fast.a": np.array([-2.0], dtype=np.float32)},
        subnet_monitors={
            "fast": [monitors.RawVoi(variables_of_interest=np.array([1], dtype=int))],
            "slow": [monitors.RawVoi(variables_of_interest=np.array([1], dtype=int))],
        },
        initial_states=[ic_fast, ic_slow],
        width=1,
        master_clock_local=True,
        master_grid_zoh=True,
        device="cpu",
    )
    assert res.raw["slow"].shape == (1, 6, 1, 2, 1)
    np.testing.assert_allclose(res.raw["slow"][0, 0, 0, :, 0], -0.75, rtol=1e-5, atol=1e-5)


def test_sweep_result_features_online_windowed_parity():
    from tvb.simulator.backend.cpp import CppBackend

    w = np.array([[0.0, 0.2], [0.2, 0.0]])
    l = np.array([[0.0, 5.0], [5.0, 0.0]])
    dt = 0.1
    m = models.Generic2dOscillator(variables_of_interest=["V", "W"])
    m.configure()
    intra = IntraProjection(
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(l),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
        projections=[intra],
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    be = CppBackend()
    fs = 1000.0 / dt
    wins = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
    feats = ["mean", "moments", "temporal_moments", "welch_psd", "psd_raw", "stft_tokens"]
    fparams = {
        "fs": fs,
        "windows_ms": wins,
        "welch_nperseg": 64,
        "stft_win_samples": 32,
        "stft_hop_samples": 16,
        "stft_f_max_hz": 1000.0,
    }
    res_onl = be.sweep(
        ns,
        {"ctx.a": [-2.0, -1.5]},
        nstep=300,
        width=1,
        n_workers=1,
        monitor="features",
        features=feats,
        feature_params=fparams,
        device="cpu",
    )
    res_off = be.sweep(
        ns,
        {"ctx.a": [-2.0, -1.5]},
        nstep=300,
        width=1,
        n_workers=1,
        monitor="tavg",
        retain_traces=True,
        device="cpu",
    )

    for svar in (0, 1):
        onl = res_onl.features(feats, svar=svar)
        off = res_off.features(
            feats,
            svar=svar,
            fs=fs,
            windows_ms=wins,
            times_ms=res_off.times,
            welch_nperseg=64,
            stft_win_samples=32,
            stft_hop_samples=16,
            stft_f_max_hz=1000.0,
        )
        for k in ("mean", "moments", "temporal_moments", "welch_psd", "psd_raw"):
            assert onl[k].shape == off[k].shape, f"{k} shape mismatch for svar={svar}"
            np.testing.assert_allclose(onl[k], off[k], rtol=1e-6, atol=1e-6)
        assert onl["stft_tokens"].shape[:3] == off["stft_tokens"].shape[:3]

    # Single-window sweep with svar=1 must not crash with IndexError
    res_1win = be.sweep(
        ns,
        {"ctx.a": [-2.0, -1.5]},
        nstep=300,
        width=1,
        n_workers=1,
        monitor="features",
        features=["mean", "temporal_moments", "psd_raw"],
        feature_params={"fs": fs, "windows_ms": [(0.0, 15.0)], "welch_nperseg": 64},
        device="cpu",
    )
    f_1win = res_1win.features(["mean", "temporal_moments", "psd_raw"], svar=1)
    assert f_1win["mean"].shape == (1, 2, 2)
    assert f_1win["temporal_moments"].shape == (1, 5, 2, 2)
    assert f_1win["psd_raw"].shape[:3] == (1, 2, 2)


def test_sweep_result_features_offline_psd_raw_strips_freq_header():
    """Unwindowed SweepResult.features(['psd_raw']) offline fallback must strip the leading freq header row."""
    from tvb.simulator.backend.cpp import CppBackend

    dt = 0.1
    m = models.Generic2dOscillator(variables_of_interest=["V", "W"])
    m.configure()
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    be = CppBackend()
    fs = 1000.0 / dt
    res_onl = be.sweep(
        ns,
        {"ctx.a": [-2.0, -1.5]},
        nstep=100,
        width=1,
        n_workers=1,
        monitor="features",
        features=["psd_raw"],
        feature_params={"fs": fs},
        retain_traces=False,
        device="cpu",
    )
    res_off = be.sweep(
        ns,
        {"ctx.a": [-2.0, -1.5]},
        nstep=100,
        width=1,
        n_workers=1,
        monitor="tavg",
        retain_traces=True,
        device="cpu",
    )

    for svar in (0, 1):
        onl = res_onl.features(["psd_raw"], svar=svar)["psd_raw"]
        off = res_off.features(["psd_raw"], svar=svar, fs=fs)["psd_raw"]
        off_py = res_off.features(["psd_raw"], svar=svar, fs=fs, use_cpp=False)["psd_raw"]
        off_empty_w = res_off.features(["psd_raw"], svar=svar, fs=fs, windows_ms=[])["psd_raw"]
        assert onl.shape == (2, 2, 51)
        assert off.shape == onl.shape
        assert off_py.shape == onl.shape
        assert off_empty_w.shape == onl.shape
        np.testing.assert_allclose(off, onl, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(off_py, onl, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(off_empty_w, onl, rtol=1e-6, atol=1e-6)

    # Windowed offline psd_raw has no leading freq header and must keep all windows
    off_win = res_off.features(
        ["psd_raw"],
        svar=0,
        fs=fs,
        windows_ms=[(0.0, 5.0), (5.0, 10.0)],
        times_ms=res_off.times,
    )["psd_raw"]
    assert off_win.shape == (2, 2, 2, 26)


def test_compiled_cpp_sim_reused_projection_obsnoise_advances_state():
    """Repeated CompiledCppSim.run() with live Projection(obsnoise) must consume updated MT/OU state."""
    from tvb.simulator.backend.cpp import CppBackend

    dt = 0.05
    gain = np.array([[1.0, -0.5, 0.25], [0.0, 0.5, 1.0]], dtype=np.float32)

    def _build_ns():
        m = models.Generic2dOscillator(variables_of_interest=("V",))
        m.configure()
        sn = Subnetwork(
            name="p",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=3,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    be = CppBackend()

    # 1. rng_mode="numpy", coloured OU obsnoise (ntau > 0), seed=None
    obs_ou_1 = noise.Additive(nsig=np.array([0.2]), ntau=0.5, noise_seed=55)
    proj_ou_1 = monitors.Projection(period=0.5, obsnoise=obs_ou_1)
    proj_ou_1.gain = gain.copy()
    cc_ou = be.compile(_build_ns())

    obs_ou_ref = noise.Additive(nsig=np.array([0.2]), ntau=0.5, noise_seed=55)
    proj_ou_ref = monitors.Projection(period=0.5, obsnoise=obs_ou_ref)
    proj_ou_ref.gain = gain.copy()

    [[(_, y1_reused)]] = cc_ou.run(10, monitors=[proj_ou_1], rng_mode="numpy")
    [[(_, y1_fresh)]] = be.compile(_build_ns()).run(
        10, monitors=[proj_ou_ref], rng_mode="numpy"
    )
    np.testing.assert_allclose(y1_reused, y1_fresh, rtol=1e-7, atol=1e-7)

    [[(_, y2_reused)]] = cc_ou.run(10, monitors=[proj_ou_1], rng_mode="numpy")
    [[(_, y2_fresh)]] = be.compile(_build_ns()).run(
        10, monitors=[proj_ou_ref], rng_mode="numpy"
    )
    np.testing.assert_allclose(y2_reused, y2_fresh, rtol=1e-7, atol=1e-7)
    assert not np.allclose(y2_reused, y1_reused)
    np.testing.assert_allclose(obs_ou_1._eta, obs_ou_ref._eta, rtol=1e-12, atol=1e-12)
    assert np.array_equal(
        obs_ou_1.random_stream.get_state()[1], obs_ou_ref.random_stream.get_state()[1]
    )

    # 2. rng_mode="numpy", white obsnoise (ntau == 0), seed=None
    obs_w = noise.Additive(nsig=np.array([0.2]), ntau=0.0, noise_seed=66)
    proj_w = monitors.Projection(period=0.5, obsnoise=obs_w)
    proj_w.gain = gain.copy()
    cc_w = be.compile(_build_ns())

    obs_w_ref = noise.Additive(nsig=np.array([0.2]), ntau=0.0, noise_seed=66)
    proj_w_ref = monitors.Projection(period=0.5, obsnoise=obs_w_ref)
    proj_w_ref.gain = gain.copy()

    [[(_, yw1)]] = cc_w.run(10, monitors=[proj_w], rng_mode="numpy")
    [[(_, yw2)]] = cc_w.run(10, monitors=[proj_w], rng_mode="numpy")
    [[(_, yw1_ref)]] = be.compile(_build_ns()).run(10, monitors=[proj_w_ref], rng_mode="numpy")
    [[(_, yw2_ref)]] = be.compile(_build_ns()).run(10, monitors=[proj_w_ref], rng_mode="numpy")
    np.testing.assert_allclose(yw1, yw1_ref, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(yw2, yw2_ref, rtol=1e-7, atol=1e-7)
    assert not np.allclose(yw2, yw1)

    # 3. rng_mode="philox", coloured OU obsnoise (ntau > 0), seed=None
    obs_ph = noise.Additive(nsig=np.array([0.2]), ntau=0.5, noise_seed=77)
    proj_ph = monitors.Projection(period=0.5, obsnoise=obs_ph)
    proj_ph.gain = gain.copy()
    cc_ph = be.compile(_build_ns())

    obs_ph_ref = noise.Additive(nsig=np.array([0.2]), ntau=0.5, noise_seed=77)
    proj_ph_ref = monitors.Projection(period=0.5, obsnoise=obs_ph_ref)
    proj_ph_ref.gain = gain.copy()

    [[(_, yp1)]] = cc_ph.run(10, monitors=[proj_ph], rng_mode="philox")
    [[(_, yp2)]] = cc_ph.run(10, monitors=[proj_ph], rng_mode="philox")
    [[(_, yp1_ref)]] = be.compile(_build_ns()).run(10, monitors=[proj_ph_ref], rng_mode="philox")
    [[(_, yp2_ref)]] = be.compile(_build_ns()).run(10, monitors=[proj_ph_ref], rng_mode="philox")
    np.testing.assert_allclose(yp1, yp1_ref, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(yp2, yp2_ref, rtol=1e-7, atol=1e-7)
    assert not np.allclose(yp2, yp1)

    # 4. Seeded calls must remain deterministic and not mutate obsnoise live state
    rs_snap = copy.deepcopy(obs_ou_1.random_stream.get_state())
    eta_snap = obs_ou_1._eta.copy()
    [[(_, ys1)]] = cc_ou.run(10, monitors=[proj_ou_1], rng_mode="numpy", seed=123)
    [[(_, ys2)]] = cc_ou.run(10, monitors=[proj_ou_1], rng_mode="numpy", seed=123)
    np.testing.assert_allclose(ys1, ys2, rtol=1e-7, atol=1e-7)
    assert np.array_equal(obs_ou_1.random_stream.get_state()[1], rs_snap[1])
    np.testing.assert_allclose(obs_ou_1._eta, eta_snap)

    # 5. Bold + Projection(obsnoise) combined preserves Bold HRF stock (M-09)
    def _build_ns_bold():
        m_b = models.Generic2dOscillator(variables_of_interest=("V",))
        m_b.configure()
        sn_b = Subnetwork(
            name="p",
            model=m_b,
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=3,
        ).configure()
        return NetworkSet(subnets=[sn_b], projections=[]).configure()

    bold_m = monitors.Bold(
        period=10.0,
        hrf_length=40.0,
        hrf_kernel=equations.Gamma(parameters={"tau": 5.0, "n": 2, "a": 1.0}),
    )
    bold_ref = monitors.Bold(
        period=10.0,
        hrf_length=40.0,
        hrf_kernel=equations.Gamma(parameters={"tau": 5.0, "n": 2, "a": 1.0}),
    )
    proj_cb = monitors.Projection(
        period=5.0,
        obsnoise=noise.Additive(nsig=np.array([0.2]), ntau=0.0, noise_seed=88),
    )
    proj_cb.gain = gain.copy()
    cc_cb = be.compile(_build_ns_bold())
    cc_b_ref = be.compile(_build_ns_bold())
    [[(_, yb1)], [(_, yc1)]] = cc_cb.run(20, monitors=[bold_m, proj_cb], rng_mode="numpy")
    [[(_, yb2)], [(_, yc2)]] = cc_cb.run(20, monitors=[bold_m, proj_cb], rng_mode="numpy")
    [[(_, ybr1)]] = cc_b_ref.run(20, monitors=[bold_ref], rng_mode="numpy")
    [[(_, ybr2)]] = cc_b_ref.run(20, monitors=[bold_ref], rng_mode="numpy")
    assert yb1.shape[0] == 1 and yb2.shape[0] == 1
    assert not np.allclose(yc2, yc1)
    assert not np.allclose(yb2, yb1)
    np.testing.assert_allclose(yb1, ybr1, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(yb2, ybr2, rtol=1e-7, atol=1e-7)


def test_neural_resume_live_projection_obsnoise_and_bold_slot_shift():
    """Verify neural resume constructs fresh runner for live Projection(obsnoise) and Bold slot shifts compare exact source metadata."""
    from tvb.simulator.backend.cpp import CppBackend

    def _build_ns():
        m = models.Generic2dOscillator(variables_of_interest=("V",))
        m.configure()
        sn = Subnetwork(
            name="p",
            model=m,
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=3,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    gain = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5]], dtype=np.float64)
    be = CppBackend()

    # 1. Neural resume with live Projection(obsnoise) must NOT reuse stale _cached_runner RNG
    obs_cached = noise.Additive(nsig=np.array([0.2]), ntau=0.0, noise_seed=11)
    proj_cached = monitors.Projection(period=0.5, obsnoise=obs_cached)
    proj_cached.gain = gain.copy()
    cc = be.compile(_build_ns())
    # Warm up _cached_runner with [proj_cached] so its RNG state advances
    cc.run(10, monitors=[proj_cached], rng_mode="numpy")

    # Take a snapshot with [Raw()] so resuming with [proj_fresh] enters "neural" mode
    cc_snap = be.compile(_build_ns())
    _, snap = cc_snap.run(10, monitors=[monitors.Raw()], return_snapshot=True, rng_mode="numpy")

    obs_fresh = noise.Additive(nsig=np.array([0.2]), ntau=0.0, noise_seed=42)
    proj_fresh = monitors.Projection(period=0.5, obsnoise=obs_fresh)
    proj_fresh.gain = gain.copy()

    obs_ref = noise.Additive(nsig=np.array([0.2]), ntau=0.0, noise_seed=42)
    proj_ref = monitors.Projection(period=0.5, obsnoise=obs_ref)
    proj_ref.gain = gain.copy()

    [[(_, y_res)]] = cc.resume(snap, 10, monitors=[proj_fresh], rng_mode="numpy")
    cc_ref = be.compile(_build_ns())
    [[(_, y_ref)]] = cc_ref.resume(snap, 10, monitors=[proj_ref], rng_mode="numpy")
    np.testing.assert_allclose(y_res, y_ref, rtol=1e-7, atol=1e-7)

    # 2. Bold slot shift must compare against source monitor's cached metadata, not new slot index
    bold_a = monitors.Bold(
        period=10.0,
        hrf_length=40.0,
        hrf_kernel=equations.Gamma(parameters={"tau": 5.0, "n": 2, "a": 1.0}),
    )
    cc_bold = be.compile(_build_ns())
    # Run 1: bold_a at slot 1
    cc_bold.run(20, monitors=[monitors.Raw(), bold_a])
    # Mutate bold_a period and move it to slot 0
    bold_a.period = 20.0
    [[(t_shift, y_shift)]] = cc_bold.run(40, monitors=[bold_a])

    bold_ref = monitors.Bold(
        period=20.0,
        hrf_length=40.0,
        hrf_kernel=equations.Gamma(parameters={"tau": 5.0, "n": 2, "a": 1.0}),
    )
    [[(t_bref, y_bref)]] = be.compile(_build_ns()).run(40, monitors=[bold_ref])
    np.testing.assert_allclose(t_shift, t_bref)
    np.testing.assert_allclose(y_shift, y_bref, rtol=1e-7, atol=1e-7)


def test_calc_entropy_extreme_finite_range_and_spectrum_auc_boundary():
    """Verify calc_entropy handles extreme finite range overflow and _spectrum_auc_from_spec boundary tolerance."""
    from tvb.simulator.backend.cpp import features as feat_mod

    extreme = np.array([[-1e308], [0.0], [1e308], [-1e308], [1e308]], dtype=np.float64)
    ent_py = feat_mod.calc_entropy(extreme)
    assert np.all(np.isfinite(ent_py))
    ent_batch = dict(feat_mod.compute_features(extreme[:, None, :], ["entropy"], fs=1.0))["entropy"]
    np.testing.assert_allclose(ent_py, ent_batch.ravel(), rtol=1e-12, atol=1e-12)

    freqs = np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float64)
    psd = np.array([[1.0, 2.0, 4.0, 8.0]], dtype=np.float64)
    auc_tol = feat_mod._spectrum_auc_from_spec(freqs, psd, lo=10.0 + 5e-13, hi=20.0 - 5e-13)
    np.testing.assert_allclose(auc_tol, [6.0], rtol=1e-12, atol=1e-12)


def test_dfungen_lc_cpp_expression_and_wgsl_complex_edge_cases():
    """Verify dfungen translates lc_* expressions in C++ kernels and guards Expr2Wgsl complex/float edges."""
    from tvb.simulator.backend.cpp import dfungen

    wc = models.WilsonCowan()
    wc.configure()
    code_wc, *_ = dfungen._emit_model_kernel("WilsonCowan", wc)
    assert "(lc_0 + lc_1)" in code_wc

    g2d = models.Generic2dOscillator()
    g2d.configure()
    code_g2d, *_ = dfungen._emit_model_kernel("Generic2dOscillator", g2d)
    assert "((d * tau) * lc_0)" in code_g2d

    # Complex precision branch-sensitive functions must not bypass to fp64_*
    env_d = {"x": ("vx", "d"), "y": ("vy", "d")}
    for expr, expected_prefix in [
        ("sqrt(x)", "c_sqrt("),
        ("log(x)", "c_log("),
        ("log10(x)", "c_log10("),
        ("asin(x)", "c_asin("),
        ("acos(x)", "c_acos("),
        ("x ** 0.5", "c_sqrt("),
        ("x ** 1.5", "c_pow_real("),
        ("pow(x, 1.5)", "c_pow_real("),
    ]:
        res_s, res_t = dfungen._translate_wgsl(expr, env_d, precision="complex")
        assert res_t == "c", (expr, res_s, res_t)
        assert res_s.startswith(expected_prefix), (expr, res_s)

    with pytest.raises(dfungen.DfunGenerationError):
        dfungen._translate_wgsl("acosh(x)", env_d, precision="complex")

    with pytest.raises(dfungen.DfunGenerationError):
        dfungen._translate_wgsl("1.0 + 2.0j", {}, precision="float")

    pi_shadow, pi_tag = dfungen._translate_wgsl("pi", {"pi": ("p_param", "f")}, precision="float")
    assert (pi_shadow, pi_tag) == ("p_param", "f")


