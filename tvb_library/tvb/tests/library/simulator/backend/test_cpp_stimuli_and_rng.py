# -*- coding: utf-8 -*-
"""Stimulus lowering, trajectory parity, and RNG/noise tests for CppBackend.

Covers:
  - Constant, pulse-train, sinusoid, separable analytic stimulus equations,
    custom discrete-1D fallback equations, multi-dt master-grid stimuli, sweep
    stimuli, StimuliRegion slicing via ``Subnetwork.node_indices``, and all 17
    lowered equation classes.
  - RK4 stimulus final-assembly parity and Identity/IdentityStochastic parity.
  - MT19937 parity (white and coloured OU, odd draw counts, handback),
    Euler/Heun/Identity stochastic integrators with Additive and Multiplicative
    noise, Philox4x32 distributional & multirate invariance, wide snapshots,
    obsnoise & OU continuations, and uint64/bool ``noise_seeds`` validation.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.projections import ProjectionSurfaceEEG, ProjectionSurfaceMEG
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsMEG
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.backend.cpp.backend import CppBackend
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.backend.cpp.ir_adapters import (
    _lower_equation,
    run_classic_slice,
    run_mosaic_slice,
)
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.coupling import Linear
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.stimulus import Stim
from tvb.simulator.mosaic.subnetwork import Subnetwork
from tvb.simulator.integrators import HeunDeterministic, HeunStochastic
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.noise import Additive
from tvb.simulator.simulator import Simulator as ClassicSimulator

from ._cpp_helpers import (
    ASYM_WEIGHTS_3_DIAG,
    DELAY_STEPS_3_HORIZON6,
    assert_mt_state_equal,
    make_connectivity,
    run_python_network,
)

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip(
        "_cpp.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp.ir

if not hasattr(ir, "NoiseSpec") or not hasattr(ir, "EquationSpec"):
    pytest.skip(
        "_cpp.ir noise/equation extensions not available in this build",
        allow_module_level=True,
    )

DT = 0.1
NSTEP = 50
RNG_DT = 0.0625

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



def _subnetwork(name, n_nodes, stochastic=False, seed=42):
    model = MontbrioPazoRoxin()
    model.configure()
    if stochastic:
        scheme = HeunStochastic(
            dt=DT, noise=Additive(nsig=np.array([[[1e-4]], [[1e-4]]]),
                                  noise_seed=seed))
    else:
        scheme = HeunDeterministic(dt=DT)
    sn = Subnetwork(name=name, model=model, scheme=scheme, nnodes=n_nodes)
    sn.configure()
    return sn


def _projection(src, tgt):
    rng = np.random.RandomState(7)
    W = np.zeros((tgt.nnodes, src.nnodes), np.float32)
    mask = rng.rand(tgt.nnodes, src.nnodes) < 0.6
    W[mask] = rng.rand(mask.sum())
    return InterProjection(
        source=src, target=tgt,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(W), lengths=sp.csr_matrix(W * 1.0),
        cfun=Linear(), scale=1.0, cv=1.0, dt=DT)


def _network(stochastic=False):
    A = _subnetwork("A", 3, stochastic)
    B = _subnetwork("B", 4, stochastic)
    ns = NetworkSet(subnets=[A, B], projections=[_projection(A, B)])
    return ns


def _run_pair_factory(make_stims, stochastic=False):
    """make_stims(subnets) -> list of Stim for the freshly built network."""
    ns_py = _network(stochastic=stochastic)
    stims_py = make_stims(ns_py.subnets)
    for sn in ns_py.subnets:
        sn.stimuli = [s for s in stims_py if s.target is sn]
    ns_py.configure()
    py_out = run_python_network(ns_py, NSTEP)

    ns_cpp = _network(stochastic=stochastic)
    stims_cpp = make_stims(ns_cpp.subnets)
    for sn in ns_cpp.subnets:
        sn.stimuli = [s for s in stims_cpp if s.target is sn]
    ns_cpp.configure()
    cpp_out = CppBackend().run_network(ns_cpp, NSTEP)
    return py_out, cpp_out


def _assert_close(ref_out, cpp_out, tag):
    assert len(cpp_out) == len(ref_out), tag
    for (t_ref, d_ref, c_ref), (t_cp, d_cp, c_cp) in zip(ref_out, cpp_out):
        np.testing.assert_allclose(
            d_cp, d_ref, rtol=5e-3, atol=5e-4,
            err_msg=f"{tag} trajectory mismatch")


def _mk_constant(subnets):
    from tvb.simulator.mosaic.stimulus_utils import constant_stim
    return [constant_stim(subnets[1], amplitude=1.5, target_node=1,
                          target_cvar=0, projection_scale=2.0,
                          simulation_length=DT * NSTEP)]


def _mk_constant_all(subnets):
    from tvb.simulator.mosaic.stimulus_utils import constant_stim
    return [constant_stim(subnets[0], amplitude=0.8, target_node=None,
                          target_cvar=0, projection_scale=1.0,
                          simulation_length=DT * NSTEP)]


def _mk_pulse(subnets):
    from tvb.simulator.mosaic.stimulus_utils import pulse_stim
    return [pulse_stim(subnets[1], amplitude=2.0, onset=1.0, period=2.0,
                       pulse_width=0.5, target_node=0, target_cvar=0,
                       simulation_length=DT * NSTEP)]


def _mk_sinusoid(subnets):
    from tvb.simulator.mosaic.stimulus_utils import sinusoid_stim
    return [sinusoid_stim(subnets[0], amplitude=1.0, frequency=2.0,
                          target_node=2, target_cvar=0,
                          simulation_length=DT * NSTEP)]


def _make_ramp_ic(horizon: int, n_svar: int, n_nodes: int, n_modes: int = 1) -> np.ndarray:
    ic = np.zeros((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    base_nodes = np.linspace(-0.4, 0.65, n_nodes)
    for t in range(horizon):
        for sv in range(n_svar):
            for m in range(n_modes):
                ic[t, sv, :, m] = base_nodes + 0.08 * t - 0.15 * sv + 0.05 * m
    return ic


def _make_minimal_connectivity(n_regions: int) -> Connectivity:
    conn = Connectivity(
        centres=np.zeros((n_regions, 3), dtype=np.float64),
        weights=np.zeros((n_regions, n_regions), dtype=np.float64),
        tract_lengths=np.zeros((n_regions, n_regions), dtype=np.float64),
        region_labels=np.array([f"r{i}" for i in range(n_regions)]),
        speed=np.array([1.0], dtype=np.float64),
    )
    conn.configure()
    return conn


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


@pytest.mark.parametrize("make_stims,stoch", [
    (_mk_constant, False),
    (_mk_constant_all, False),
    (_mk_pulse, False),
    (_mk_sinusoid, False),
])
def test_stimulus_parity(make_stims, stoch):
    tag = make_stims.__name__
    py_out, cpp_out = _run_pair_factory(make_stims, stoch)
    _assert_close(py_out, cpp_out, tag)


def test_multi_subnet_stimuli_and_noise():
    """Stimuli on both subnetworks + both subnetworks stochastic."""
    def make(subnets):
        from tvb.simulator.mosaic.stimulus_utils import constant_stim
        return [constant_stim(subnets[0], amplitude=0.5, target_node=0,
                              target_cvar=0, simulation_length=DT * NSTEP),
                constant_stim(subnets[1], amplitude=1.0, target_node=2,
                              target_cvar=0, simulation_length=DT * NSTEP)]
    py_out, cpp_out = _run_pair_factory(make, stochastic=True)
    _assert_close(py_out, cpp_out, "multi-stim-noise")


def test_stochastic_noise_parity():
    """Stochastic pathway: same Additive noise seed -> same trajectories."""
    def no_stims(subnets):
        return []
    py_out, cpp_out = _run_pair_factory(no_stims, stochastic=True)
    _assert_close(py_out, cpp_out, "stochastic")


@pytest.mark.parametrize("eq_name,params,dt_val", [
    ("Linear", {"a": 0.2, "b": 0.5}, DT),
    ("Sinusoid", {"amp": 1.2, "frequency": 4.0}, DT),
    ("Cosine", {"amp": 1.2, "frequency": 4.0}, DT),
    ("PulseTrain", {"T": 2.0, "tau": 0.5, "amp": 1.5, "onset": 1.0}, 0.125),
    ("Alpha", {"onset": 0.5, "alpha": 1.5, "beta": 0.5}, DT),
    ("GeneralizedSigmoid", {"low": 0.0, "high": 2.0, "midpoint": 2.0, "sigma": 0.5}, DT),
    ("Gaussian", {"amp": 1.5, "sigma": 1.0, "midpoint": 2.5, "offset": 0.1}, DT),
    ("DoubleGaussian", {
        "amp_1": 1.0, "sigma_1": 0.5, "midpoint_1": 1.5,
        "amp_2": 0.8, "sigma_2": 0.7, "midpoint_2": 3.5,
    }, DT),
    ("Sigmoid", {"amp": 1.5, "radius": 2.5, "sigma": 0.5, "offset": 0.0}, DT),
])
def test_separable_analytic_equations_parity(eq_name, params, dt_val):
    """All 9 separable analytic C++ stimulus equations match pure-Python NetworkSet."""
    from tvb.datatypes import equations as eq
    from tvb.datatypes.patterns import StimuliRegion
    from tvb.simulator.mosaic.stimulus import Stim

    def build_net():
        def mk_sn(name, nn):
            m = MontbrioPazoRoxin()
            m.configure()
            return Subnetwork(
                name=name, model=m, scheme=HeunDeterministic(dt=dt_val), nnodes=nn,
            ).configure()

        A, B = mk_sn("A", 3), mk_sn("B", 4)
        proj = _projection(A, B)
        proj.dt = dt_val
        eq_cls = getattr(eq, eq_name)
        pat = StimuliRegion.from_weights(
            weight=np.array([0.0, 1.0, 0.5, 0.0]),
            temporal=eq_cls(parameters=params),
        )
        pat.configure_space()
        pat.configure_time(np.arange(0, NSTEP + 1, dtype=np.float64) * dt_val)
        B.stimuli = [
            Stim(target=B, stimulus=pat, target_cvar=np.array([0]), projection_scale=1.5)
        ]
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    py_out = run_python_network(build_net(), NSTEP)
    cpp_out = CppBackend().run_network(build_net(), NSTEP)
    _assert_close(py_out, cpp_out, f"analytic_{eq_name}")


def test_custom_temporal_equation_discrete_1d_fallback_parity():
    """Custom non-analytic temporal equation lowers to STIM_DISCRETE_1D and matches Python."""
    from tvb.basic.neotraits.api import Attr, Final
    from tvb.datatypes import equations as eq
    from tvb.datatypes.patterns import StimuliRegion
    from tvb.simulator.mosaic.stimulus import Stim

    class CustomChirp(eq.TemporalApplicableEquation):
        equation = Final(label="Chirp", default="amp * sin(omega * var * var)")
        parameters = Attr(
            field_type=dict,
            label="Parameters",
            default={"amp": 1.4, "omega": 0.5},
        )

    def build_net():
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4)
        pat = StimuliRegion.from_weights(
            weight=np.array([1.0, 0.25, 0.0, 0.5]),
            temporal=CustomChirp(),
        )
        pat.configure_space()
        pat.configure_time(np.arange(0, NSTEP + 1, dtype=np.float64) * DT)
        B.stimuli = [
            Stim(target=B, stimulus=pat, target_cvar=np.array([0]), projection_scale=1.0)
        ]
        return NetworkSet(subnets=[A, B], projections=[_projection(A, B)]).configure()

    py_out = run_python_network(build_net(), NSTEP)
    cpp_out = CppBackend().run_network(build_net(), NSTEP)
    _assert_close(py_out, cpp_out, "discrete_1d_fallback")


def test_multi_dt_stimulus_master_grid_parity():
    """Stimulus on slow subnet (dt_B = 2 * dt_A) evaluates on master dt0 grid."""
    from tvb.simulator.mosaic.stimulus_utils import sinusoid_stim

    def build_net(with_proj=True):
        m_a = MontbrioPazoRoxin(); m_a.configure()
        m_b = MontbrioPazoRoxin(); m_b.configure()
        A = Subnetwork(name="A", model=m_a, scheme=HeunDeterministic(dt=0.1), nnodes=3).configure()
        B = Subnetwork(name="B", model=m_b, scheme=HeunDeterministic(dt=0.2), nnodes=4).configure()
        projs = []
        if with_proj:
            proj = _projection(A, B)
            proj.dt = 0.1
            projs.append(proj)
        B.stimuli = [
            sinusoid_stim(
                B, amplitude=1.3, frequency=3.0, target_node=2,
                target_cvar=0, simulation_length=NSTEP * 0.1,
            )
        ]
        return NetworkSet(subnets=[A, B], projections=projs).configure()

    # Uncoupled: subnet B's ctavg on node 2 equals the exact sinusoid sampled on
    # the master dt0=0.1 grid (not stretched by 2x onto B's own dt=0.2 grid).
    uncoupled = CppBackend().run_network(build_net(with_proj=False), NSTEP)
    t_master = np.arange(1, NSTEP + 1, dtype=np.float64) * 0.1
    expected_stim = 1.3 * np.sin(2.0 * np.pi * 3.0 * t_master)
    np.testing.assert_allclose(
        uncoupled[1][2][:, 0, 2, 0], expected_stim, rtol=1e-4, atol=1e-5,
    )
    np.testing.assert_allclose(uncoupled[1][2][:, 0, 0, 0], 0.0, atol=1e-7)

    # Coupled multi-dt run matches swept lane and remains finite
    coupled = CppBackend().run_network(build_net(with_proj=True), NSTEP)
    sw = CppBackend().sweep(
        build_net(with_proj=True), {"A.tau": np.array([1.0, 1.2], np.float32)},
        nstep=NSTEP, width=4,
    )
    assert np.all(np.isfinite(coupled[1][1]))
    np.testing.assert_allclose(sw.tavg["B"][0], coupled[1][1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(sw.ctavg["B"][0], coupled[1][2], rtol=1e-4, atol=1e-5)


def test_stimuli_active_in_sweep_match_single_runs():
    """Separable stimuli (Alpha + PulseTrain) work inside sweep() and match single & Python runs."""
    from tvb.datatypes import equations as eq
    from tvb.datatypes.patterns import StimuliRegion
    from tvb.simulator.mosaic.stimulus import Stim

    nstep = 30
    taus = np.array([0.8, 1.0, 1.2, 1.5], dtype=np.float32)

    def build_net(tau=1.0):
        A = _subnetwork("A", 3)
        A.model.tau = np.array([tau])
        A.model.configure()
        B = _subnetwork("B", 4)
        pat_a = StimuliRegion.from_weights(
            weight=np.array([1.0, 0.0, 0.5]),
            temporal=eq.Alpha(parameters={"onset": 0.5, "alpha": 1.5, "beta": 0.5}),
        )
        pat_a.configure_space()
        pat_a.configure_time(np.arange(0, nstep + 1, dtype=np.float64) * DT)
        A.stimuli = [Stim(target=A, stimulus=pat_a, target_cvar=np.array([0]))]

        pat_b = StimuliRegion.from_weights(
            weight=np.array([0.0, 1.0, 0.0, 0.5]),
            temporal=eq.PulseTrain(parameters={"T": 2.0, "tau": 0.5, "amp": 1.5, "onset": 0.5}),
        )
        pat_b.configure_space()
        pat_b.configure_time(np.arange(0, nstep + 1, dtype=np.float64) * DT)
        B.stimuli = [Stim(target=B, stimulus=pat_b, target_cvar=np.array([0]))]
        return NetworkSet(subnets=[A, B], projections=[_projection(A, B)]).configure()

    backend = CppBackend()
    cp_sw = backend.sweep(build_net(), {"A.tau": taus}, nstep=nstep, width=4)
    for k, tv in enumerate(taus):
        single = backend.run_network(build_net(float(tv)), nstep)
        py_ref = run_python_network(build_net(float(tv)), nstep)
        np.testing.assert_allclose(cp_sw.tavg["A"][k], single[0][1], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(cp_sw.tavg["B"][k], single[1][1], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(cp_sw.tavg["A"][k], py_ref[0][1], rtol=5e-3, atol=5e-4)
        np.testing.assert_allclose(cp_sw.tavg["B"][k], py_ref[1][1], rtol=5e-3, atol=5e-4)


def test_lower_equation_all_17_classes():
    cases = [
        (equations.Linear(parameters={"a": 2.5, "b": -0.75}), ir.EquationKind.Linear, [2.5, -0.75]),
        (
            equations.RescaleInterval(
                parameters={"newMin": -1.0, "newMax": 3.0, "oldMin": 0.0, "oldMax": 2.0}
            ),
            ir.EquationKind.RescaleInterval,
            [-1.0, 3.0, 0.0, 2.0],
        ),
        (equations.Absolute(), ir.EquationKind.Absolute, []),
        (equations.Identity(), ir.EquationKind.Identity, []),
        (equations.Logarithm(), ir.EquationKind.Logarithm, []),
        (
            equations.Gaussian(
                parameters={"amp": 1.5, "sigma": 2.0, "midpoint": 0.5, "offset": -0.25}
            ),
            ir.EquationKind.Gaussian,
            [1.5, 2.0, 0.5, -0.25],
        ),
        (
            equations.DoubleGaussian(
                parameters={
                    "amp_1": 0.6,
                    "sigma_1": 15.0,
                    "midpoint_1": 1.0,
                    "amp_2": 0.9,
                    "sigma_2": 8.0,
                    "midpoint_2": -1.0,
                }
            ),
            ir.EquationKind.DoubleGaussian,
            [0.6, 15.0, 1.0, 0.9, 8.0, -1.0],
        ),
        (
            equations.Sigmoid(
                parameters={"amp": 2.0, "radius": 3.0, "sigma": 0.8, "offset": 0.1}
            ),
            ir.EquationKind.Sigmoid,
            [2.0, 3.0, 0.8, 0.1],
        ),
        (
            equations.GeneralizedSigmoid(
                parameters={"low": -0.5, "high": 1.5, "midpoint": 0.25, "sigma": 0.4}
            ),
            ir.EquationKind.GeneralizedSigmoid,
            [-0.5, 1.5, 0.25, 0.4],
        ),
        (
            equations.Sinusoid(parameters={"amp": 1.2, "frequency": 0.05}),
            ir.EquationKind.Sinusoid,
            [1.2, 0.05],
        ),
        (
            equations.Cosine(parameters={"amp": 0.8, "frequency": 0.03}),
            ir.EquationKind.Cosine,
            [0.8, 0.03],
        ),
        (
            equations.Alpha(parameters={"onset": 1.0, "alpha": 10.0, "beta": 30.0}),
            ir.EquationKind.Alpha,
            [1.0, 10.0, 30.0],
        ),
        (
            equations.PulseTrain(parameters={"T": 20.0, "tau": 5.0, "amp": 2.0, "onset": 4.0}),
            ir.EquationKind.PulseTrain,
            [20.0, 5.0, 2.0, 4.0],
        ),
        (
            equations.Gamma(parameters={"tau": 1.2, "n": 4.0, "factorial": 6.0, "a": 0.2}),
            ir.EquationKind.Gamma,
            [1.2, 4.0, 6.0, 0.2],
        ),
        (
            equations.DoubleExponential(
                parameters={
                    "tau_1": 7.0,
                    "f_1": 0.04,
                    "amp_1": 0.2,
                    "tau_2": 7.5,
                    "f_2": 0.11,
                    "amp_2": 0.15,
                    "a": 0.3,
                    "pi": float(np.pi),
                }
            ),
            ir.EquationKind.DoubleExponential,
            [7.0, 0.04, 0.2, 7.5, 0.11, 0.15, 0.3, float(np.pi)],
        ),
        (
            equations.FirstOrderVolterra(
                parameters={"tau_s": 0.9, "tau_f": 0.45, "k_1": 5.0, "V_0": 0.03}
            ),
            ir.EquationKind.FirstOrderVolterra,
            [0.9, 0.45, 5.0, 0.03],
        ),
        (
            equations.MixtureOfGammas(
                parameters={
                    "a_1": 6.0,
                    "a_2": 12.0,
                    "l": 1.0,
                    "c": 0.5,
                    "gamma_a_1": 120.0,
                    "gamma_a_2": 39916800.0,
                }
            ),
            ir.EquationKind.MixtureOfGammas,
            [6.0, 12.0, 1.0, 0.5, 120.0, 39916800.0],
        ),
    ]
    assert len(cases) == 17
    for eq_obj, expected_kind, expected_prefix in cases:
        spec = _lower_equation(eq_obj)
        assert spec.kind == expected_kind
        params = np.asarray(spec.params, dtype=np.float64)
        assert params.shape == (8,)
        expected = np.zeros(8, dtype=np.float64)
        expected[: len(expected_prefix)] = expected_prefix
        np.testing.assert_allclose(params, expected, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("ntau", [0.0, 1.5], ids=["white", "coloured_ou"])
def test_mt19937_white_coloured_odd_draws_and_handback(ntau):
    """Verify bit-for-bit MT19937 parity on odd draw counts (1, 3, 1), split calls,
    configure_coloured initial _eta, and subsequent draws after handback."""
    n_part1 = 5  # 5 * 3 = 15 draws (odd => has_gauss == 1 at split boundary for white)
    n_part2 = 7  # 7 * 3 = 21 draws
    n_total = n_part1 + n_part2
    ic = np.array([[[[0.15], [-0.25], [0.4]]]], dtype=np.float64)

    def _build_sim():
        conn = make_connectivity(delay_steps=np.zeros((3, 3)), weights=ASYM_WEIGHTS_3_DIAG, dt=RNG_DT)
        nz = noise.Additive(
            nsig=np.array([0.04]),
            ntau=ntau,
            noise_seed=1337,
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.6])),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(dt=RNG_DT, noise=nz),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_total * RNG_DT,
        ).configure()

    sim_py = _build_sim()
    sim_ir = _build_sim()

    # Confirm initial MT19937 state (and configure_coloured initial _eta) match.
    assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"initial state ntau={ntau}",
    )
    if ntau > 0.0:
        assert sim_py.integrator.noise._eta is not None
        assert sim_py.integrator.noise._eta.shape == (1, 3, 1)
        # configure_coloured drew 3 normals (odd), so has_gauss must already be 1!
        assert int(sim_py.integrator.noise.random_stream.get_state()[3]) == 1
        np.testing.assert_array_equal(
            sim_ir.integrator.noise._eta, sim_py.integrator.noise._eta
        )

    # Part 1: 5 steps.
    py_1 = sim_py.run(n_steps=n_part1)
    ir_1 = run_classic_slice(sim_ir, n_steps=n_part1, rng_mode="numpy")

    assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"post-part1 state ntau={ntau}",
    )
    if ntau == 0.0:
        # 15 draws => cached Gaussian must be active at split boundary.
        assert int(sim_ir.integrator.noise.random_stream.get_state()[3]) == 1
    else:
        assert sim_ir.integrator.noise._eta.shape == (1, 3, 1)
        np.testing.assert_allclose(
            sim_ir.integrator.noise._eta,
            sim_py.integrator.noise._eta,
            rtol=1e-12,
            atol=1e-12,
        )

    # Part 2: 7 steps continuing from handed-back RNG state (+ _eta for coloured OU).
    py_2 = sim_py.run(n_steps=n_part2)
    ir_2 = run_classic_slice(sim_ir, n_steps=n_part2, rng_mode="numpy")

    assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"post-part2 state ntau={ntau}",
    )
    if ntau > 0.0:
        np.testing.assert_allclose(
            sim_ir.integrator.noise._eta,
            sim_py.integrator.noise._eta,
            rtol=1e-12,
            atol=1e-12,
        )

    # Subsequent draws from handed-back RandomState must match bit-for-bit!
    next_py = sim_py.integrator.noise.random_stream.normal(size=5)
    next_ir = sim_ir.integrator.noise.random_stream.normal(size=5)
    np.testing.assert_array_equal(next_ir, next_py)

    # Combined trajectories must match classic Python tightly under identical draws.
    y_py = np.concatenate([py_1[0][1], py_2[0][1]], axis=0)
    y_ir = np.concatenate([ir_1[0][1], ir_2[0][1]], axis=0)
    t_py = np.concatenate([py_1[0][0], py_2[0][0]])
    t_ir = np.concatenate([ir_1[0][0], ir_2[0][0]])
    np.testing.assert_array_equal(t_ir, t_py)
    np.testing.assert_allclose(y_ir, y_py, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "integ_cls,gamma_val",
    [
        (integrators.EulerStochastic, -0.5),
        (integrators.HeunStochastic, -0.5),
        (integrators.IdentityStochastic, 0.55),
    ],
    ids=["euler_stoch", "heun_stoch", "identity_stoch"],
)
@pytest.mark.parametrize(
    "noise_kind",
    ["additive_per_node", "mult_linear", "mult_sigmoid"],
)
@pytest.mark.parametrize("ntau", [0.0, 2.0], ids=["white", "coloured"])
def test_stochastic_integrators_additive_and_multiplicative_parity(
    integ_cls, gamma_val, noise_kind, ntau
):
    """Verify EulerStochastic, HeunStochastic, IdentityStochastic with Additive
    (per-node nsig) and Multiplicative (Linear & Sigmoid b(x)), white & coloured OU."""
    n_steps = 16
    ic = np.array([[[[0.3], [-0.45], [0.7]]]], dtype=np.float64)

    def _make_noise():
        if noise_kind == "additive_per_node":
            return noise.Additive(
                nsig=np.array([0.005, 0.025, 0.012]),
                ntau=ntau,
                noise_seed=2026,
            )
        if noise_kind == "mult_linear":
            return noise.Multiplicative(
                nsig=np.array([0.015]),
                ntau=ntau,
                b=equations.Linear(parameters={"a": 0.4, "b": 0.2}),
                noise_seed=2026,
            )
        return noise.Multiplicative(
            nsig=np.array([0.02]),
            ntau=ntau,
            b=equations.Sigmoid(
                parameters={"amp": 0.6, "radius": 0.2, "sigma": 0.75, "offset": 0.05}
            ),
            noise_seed=2026,
        )

    def _build_sim():
        conn = make_connectivity(delay_steps=DELAY_STEPS_3_HORIZON6, weights=ASYM_WEIGHTS_3_DIAG, dt=RNG_DT)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([gamma_val])),
            coupling=coupling.Linear(a=np.array([0.15]), b=np.array([0.01])),
            integrator=integ_cls(dt=RNG_DT, noise=_make_noise()),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * RNG_DT,
        ).configure()

    sim_py = _build_sim()
    sim_ir = _build_sim()

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps, rng_mode="numpy")

    np.testing.assert_array_equal(ir_out[0][0], py_out[0][0])
    np.testing.assert_allclose(
        ir_out[0][1],
        py_out[0][1],
        rtol=2e-4,
        atol=2e-5,
        err_msg=f"Mismatch for {integ_cls.__name__} / {noise_kind} / ntau={ntau}",
    )
    assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"RNG state mismatch for {integ_cls.__name__} / {noise_kind} / ntau={ntau}",
    )


def test_philox_distributional_and_multirate_invariance():
    """Verify Philox4x32 vs NumPyMT19937 stationary mean & variance on a damped
    linear OU SDE, AND verify Philox4x32 slow-subnet noise trajectory is bitwise
    identical whether running alone or paired with an uncoupled faster subnet."""
    # Part A: Distributional equivalence on dX = -1.0 * X dt + sqrt(2 * 0.5) dW.
    # Stationary theoretical mean = 0.0, Euler variance = D / (gamma * (1 - 0.5*gamma*dt)).
    dt_sde = 0.05
    n_nodes = 4
    n_steps = 4000
    burn_in = 200
    gamma = -1.0
    nsig_val = 0.5
    theo_var = nsig_val / (abs(gamma) * (1.0 - 0.5 * abs(gamma) * dt_sde))

    def _run_sde(rng_mode: str) -> np.ndarray:
        conn = make_connectivity(
            weights=np.zeros((n_nodes, n_nodes)),
            delay_steps=np.zeros((n_nodes, n_nodes)),
            dt=dt_sde,
        )
        sim = ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([gamma])),
            coupling=coupling.Linear(a=np.array([0.0]), b=np.array([0.0])),
            integrator=integrators.EulerStochastic(
                dt=dt_sde,
                noise=noise.Additive(nsig=np.array([nsig_val]), noise_seed=4242),
            ),
            initial_conditions=np.zeros((1, 1, n_nodes, 1), dtype=np.float64),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt_sde,
        ).configure()
        _, data = run_classic_slice(sim, n_steps=n_steps, rng_mode=rng_mode)[0]
        return data[burn_in:, 0, :, 0].astype(np.float64)

    samples_mt = _run_sde("numpy")
    samples_ph = _run_sde("philox")

    mean_mt = float(np.mean(samples_mt))
    mean_ph = float(np.mean(samples_ph))
    var_mt = float(np.var(samples_mt))
    var_ph = float(np.var(samples_ph))

    assert abs(mean_mt) < 0.15, f"MT19937 mean {mean_mt} out of margin"
    assert abs(mean_ph) < 0.15, f"Philox4x32 mean {mean_ph} out of margin"
    assert abs(var_mt - theo_var) / theo_var < 0.25, (
        f"MT19937 var {var_mt} too far from theoretical {theo_var}"
    )
    assert abs(var_ph - theo_var) / theo_var < 0.25, (
        f"Philox4x32 var {var_ph} too far from theoretical {theo_var}"
    )
    assert abs(var_ph - var_mt) / var_mt < 0.25, (
        f"Philox4x32 var {var_ph} differs too much from MT19937 var {var_mt}"
    )

    # Part B: Multi-rate invariance (K_fast=1, K_slow=4 => keyed on t1 / K_j).
    # Place `slow` at subnet index 0 in BOTH alone and paired networks so
    # (seed, subnet_idx=0, subnet_local_step=t1/K_slow) is identical.
    dt_fast = 0.05
    dt_slow = 0.2  # K_slow = 4
    n_slow_steps = 25
    n_master_steps = n_slow_steps * 4  # 100 master ticks
    x0_slow = np.array([[[0.2], [-0.3], [0.5]]], dtype=np.float32)
    x0_fast = np.array([[[0.1], [-0.2]]], dtype=np.float32)

    def _make_slow_subnet():
        sn = Subnetwork(
            name="slow",
            model=models.Linear(gamma=np.array([-0.5])),
            nnodes=3,
            scheme=integrators.EulerStochastic(
                dt=dt_slow,
                noise=noise.Additive(nsig=np.array([0.08]), noise_seed=777),
            ),
        )
        return sn

    def _make_fast_subnet():
        return Subnetwork(
            name="fast",
            model=models.Linear(gamma=np.array([-0.4])),
            nnodes=2,
            scheme=integrators.EulerStochastic(
                dt=dt_fast,
                noise=noise.Additive(nsig=np.array([0.12]), noise_seed=888),
            ),
        )

    ns_alone = NetworkSet(subnets=[_make_slow_subnet()], projections=[]).configure()
    ns_paired = NetworkSet(
        subnets=[_make_slow_subnet(), _make_fast_subnet()], projections=[]
    ).configure()

    out_alone = run_mosaic_slice(
        ns_alone,
        nstep=n_slow_steps,
        initial_states=[x0_slow.copy()],
        monitors=None,
        rng_mode="philox",
    )
    out_paired = run_mosaic_slice(
        ns_paired,
        nstep=n_master_steps,
        initial_states=[x0_slow.copy(), x0_fast.copy()],
        monitors=None,
        rng_mode="philox",
    )

    t_alone, y_alone = out_alone[0]
    t_paired_slow, y_paired_slow = out_paired[0]
    assert y_alone.shape == (n_slow_steps, 1, 3, 1)
    assert y_paired_slow.shape == (n_slow_steps, 1, 3, 1)
    np.testing.assert_allclose(t_paired_slow, t_alone, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(y_paired_slow, y_alone)


def test_rk4_stimulus_final_assembly_parity():
    """Verify RK4 applies StateDerivative stimulus ONLY at final assembly
    (never inside intermediate stages i1..i3), matching classic Python Simulator."""
    dt_rk = 0.1
    n_steps = 25

    # Part A: Analytic 1-step check on uncoupled Linear(gamma=-2.0), X0=0, constant S=10.
    # If stimulus is ONLY at final assembly: k1=k2=k3=k4=0 => X1 = dt * S = 1.0 exactly.
    # If stimulus leaked into i1..i3, k2 = -2 * (0.5*dt*S) != 0 => X1 != 1.0!
    conn_zero = make_connectivity(
        weights=np.zeros((2, 2)), delay_steps=np.zeros((2, 2)), dt=dt_rk
    )
    const_stim = patterns.StimuliRegion(
        temporal=equations.Linear(parameters={"a": 0.0, "b": 10.0}),
        connectivity=conn_zero,
        weight=np.array([1.0, -0.5]),
    )
    sim_one = ClassicSimulator(
        connectivity=conn_zero,
        model=models.Linear(gamma=np.array([-2.0])),
        coupling=coupling.Linear(a=np.array([0.0]), b=np.array([0.0])),
        integrator=integrators.RungeKutta4thOrderDeterministic(dt=dt_rk),
        initial_conditions=np.zeros((1, 1, 2, 1), dtype=np.float64),
        stimulus=const_stim,
        monitors=[monitors.Raw()],
        simulation_length=dt_rk,
    ).configure()
    _, y_one = run_classic_slice(sim_one, n_steps=1)[0]
    np.testing.assert_allclose(
        y_one[0, 0, :, 0],
        np.array([dt_rk * 10.0, dt_rk * -5.0]),
        rtol=1e-6,
        atol=1e-6,
    )

    # Part B: Multi-step delayed parity with PulseTrain stimulus vs classic Python Simulator.
    ic = _make_ramp_ic(horizon=7, n_svar=1, n_nodes=3, n_modes=1)

    def _build_rk4():
        conn = make_connectivity(delay_steps=DELAY_STEPS_3_HORIZON6, weights=ASYM_WEIGHTS_3_DIAG, dt=dt_rk)
        pulse = equations.PulseTrain(
            parameters={"onset": 0.3, "tau": 0.8, "T": 1.6, "amp": 3.5}
        )
        stim = patterns.StimuliRegion(
            temporal=pulse,
            connectivity=conn,
            weight=np.array([1.0, -0.75, 0.5]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-1.2])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.RungeKutta4thOrderDeterministic(dt=dt_rk),
            initial_conditions=ic.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt_rk,
        ).configure()

    sim_py = _build_rk4()
    sim_ir = _build_rk4()
    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    np.testing.assert_array_equal(ir_out[0][0], py_out[0][0])
    np.testing.assert_allclose(ir_out[0][1], py_out[0][1], rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("stochastic", [False, True], ids=["deterministic", "stochastic"])
def test_identity_deterministic_and_stochastic_parity(stochastic):
    """Verify Identity and IdentityStochastic with active stimulus (no dt factor
    on dfun or stim) against classic Python Simulator."""
    dt_id = 0.25  # deliberately != 1.0 to expose any spurious dt scaling
    n_steps = 20
    ic = _make_ramp_ic(horizon=7, n_svar=1, n_nodes=3, n_modes=1)

    def _build_id():
        conn = make_connectivity(delay_steps=DELAY_STEPS_3_HORIZON6, weights=ASYM_WEIGHTS_3_DIAG, dt=dt_id)
        stim = patterns.StimuliRegion(
            temporal=equations.Sinusoid(parameters={"amp": 0.4, "frequency": 0.25}),
            connectivity=conn,
            weight=np.array([0.8, -0.4, 0.6]),
        )
        integ = (
            integrators.IdentityStochastic(
                dt=dt_id,
                noise=noise.Additive(nsig=np.array([0.03]), noise_seed=55),
            )
            if stochastic
            else integrators.Identity(dt=dt_id)
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([0.45])),
            coupling=coupling.Linear(a=np.array([0.12]), b=np.array([0.01])),
            integrator=integ,
            initial_conditions=ic.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt_id,
        ).configure()

    sim_py = _build_id()
    sim_ir = _build_id()

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    np.testing.assert_array_equal(ir_out[0][0], py_out[0][0])
    np.testing.assert_allclose(ir_out[0][1], py_out[0][1], rtol=2e-4, atol=2e-5)
    if stochastic:
        assert_mt_state_equal(
            sim_ir.integrator.noise.random_stream.get_state(),
            sim_py.integrator.noise.random_stream.get_state(),
            msg="IdentityStochastic RNG state mismatch",
        )


def test_stimuli_region_node_indices_slicing():
    """Full-connectome StimuliRegion slices cleanly via Subnetwork.node_indices
    in both CppBackend and ir_adapters, rejecting unmapped/OOB sizes."""
    dt = 0.1
    nstep = 30
    full_weights = np.array([1.0, 0.0, 2.5, 0.0, 4.0], dtype=np.float64)
    sliced_weights = np.array([2.5, 4.0], dtype=np.float64)
    trunc_weights = np.array([1.0, 0.0], dtype=np.float64)
    x0 = np.array([[[0.1], [-0.2]]], dtype=np.float32)

    def _build_stim_net(conn_size: int, weights: np.ndarray, node_indices):
        sn = _make_linear_subnet(
            "sub",
            dt=dt,
            nnodes=2,
            gamma=-0.2,
            node_indices=node_indices,
        )
        conn = _make_minimal_connectivity(conn_size)
        temporal = equations.Sinusoid(parameters={"amp": 1.0, "frequency": 0.2})
        pat = patterns.StimuliRegion(connectivity=conn, weight=weights, temporal=temporal)
        stim = Stim(
            target=sn,
            stimulus=pat,
            target_cvar=np.array([0], dtype=np.int_),
            projection_scale=1.5,
        )
        sn.stimuli = [stim]
        sn.configure(simulation_length=nstep * dt)
        return NetworkSet(subnets=[sn], projections=[]).configure()

    ns_sliced = _build_stim_net(5, full_weights, [2, 4])
    ns_ref = _build_stim_net(2, sliced_weights, [2, 4])
    ns_decoy = _build_stim_net(2, trunc_weights, [2, 4])

    be = CppBackend()
    cpp_sliced = be.compile(ns_sliced).run(nstep, initial_states=[x0.copy()])[0]
    cpp_ref = be.compile(ns_ref).run(nstep, initial_states=[x0.copy()])[0]
    cpp_decoy = be.compile(ns_decoy).run(nstep, initial_states=[x0.copy()])[0]

    np.testing.assert_array_equal(cpp_sliced[0], cpp_ref[0])
    np.testing.assert_allclose(cpp_sliced[1], cpp_ref[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cpp_sliced[2], cpp_ref[2], rtol=1e-6, atol=1e-6)
    assert not np.allclose(cpp_sliced[1], cpp_decoy[1], rtol=1e-2, atol=1e-2)

    ir_sliced = ir_adapters.run_mosaic_slice(ns_sliced, nstep, initial_states=[x0.copy()])[0]
    ir_ref = ir_adapters.run_mosaic_slice(ns_ref, nstep, initial_states=[x0.copy()])[0]
    ir_hook = be.run_ir(ns_sliced, nstep, initial_states=[x0.copy()])[0]

    np.testing.assert_array_equal(ir_sliced[0], ir_ref[0])
    np.testing.assert_array_equal(ir_sliced[1], ir_ref[1])
    np.testing.assert_array_equal(ir_hook[1], ir_sliced[1])
    np.testing.assert_allclose(ir_sliced[1], cpp_ref[1], rtol=1e-5, atol=1e-5)

    # Without node_indices or with out-of-bounds node_indices, both paths raise ValueError.
    ns_no_idx = _build_stim_net(5, full_weights, None)
    ns_oob = _build_stim_net(5, full_weights, [2, 9])
    for bad_ns in (ns_no_idx, ns_oob):
        with pytest.raises(ValueError, match="spatial size"):
            be.compile(bad_ns).run(nstep, initial_states=[x0.copy()])
        with pytest.raises(ValueError, match="spatial size"):
            ir_adapters.run_mosaic_slice(bad_ns, nstep, initial_states=[x0.copy()])


def test_philox_continuations_obsnoise_and_coloured_ou():
    """Verify Philox white obsnoise & coloured OU persist across continuations + diagnostics keys."""
    dt = 0.1
    period = 0.2  # istep = 2 -> 4 emissions in 8 steps (2 per 4-step split)
    conn_probe = make_connectivity(dt=dt, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1)))
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.3, -0.2, 0.5]) + 0.01 * t
        ic[t, 1, :, 0] = np.array([-0.1, 0.4, -0.3])

    # Deterministic integrator + white-Philox EEG/MEG monitors: 4+4 vs uninterrupted 8.
    def _build_obs_philox_sim():
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1))),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[
                _make_eeg_monitor(
                    period=period,
                    reference="average",
                    obsnoise=noise.Additive(nsig=np.array([0.08]), noise_seed=111),
                ),
                _make_meg_monitor(
                    period=period,
                    obsnoise=noise.Additive(nsig=np.array([0.06]), noise_seed=222),
                ),
            ],
            simulation_length=8 * dt,
            backend="cpp",
            rng_mode="philox",
        ).configure()

    sim_ref = _build_obs_philox_sim()
    ref_eeg, ref_meg = sim_ref.run(n_steps=8)
    diag = sim_ref.last_run_diagnostics
    assert diag["executor"] == "cpp"
    assert "obsnoise_rng_modes" in diag
    assert diag["obsnoise_rng_modes"] == ["philox4x32", "philox4x32"]
    assert "cpp_executor_supported" in diag
    assert diag["cpp_executor_supported"] is True

    sim_split = _build_obs_philox_sim()
    p1_eeg, p1_meg = sim_split.run(n_steps=4)
    p2_eeg, p2_meg = sim_split.run(n_steps=4)

    np.testing.assert_array_equal(np.concatenate([p1_eeg[0], p2_eeg[0]]), ref_eeg[0])
    np.testing.assert_array_equal(np.concatenate([p1_eeg[1], p2_eeg[1]], axis=0), ref_eeg[1])
    np.testing.assert_array_equal(np.concatenate([p1_meg[0], p2_meg[0]]), ref_meg[0])
    np.testing.assert_array_equal(np.concatenate([p1_meg[1], p2_meg[1]], axis=0), ref_meg[1])
    # Second half must not replay step-0 noise.
    assert float(np.max(np.abs(p1_meg[1] - p2_meg[1]))) > 1e-3

    # Coloured OU integrator (ntau > 0) with rng_mode="philox": 4+4 vs uninterrupted 8.
    def _build_ou_philox_sim():
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1))),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(
                dt=dt,
                noise=noise.Additive(
                    nsig=np.array([0.15]), ntau=0.5, noise_seed=333
                ),
            ),
            initial_conditions=ic[:, :1, :, :].copy(),
            monitors=[monitors.Raw()],
            simulation_length=8 * dt,
            backend="cpp",
            rng_mode="philox",
        ).configure()

    sim_ou_ref = _build_ou_philox_sim()
    [(t_ou_ref, y_ou_ref)] = sim_ou_ref.run(n_steps=8)
    assert sim_ou_ref.last_run_diagnostics["rng"] == "philox4x32"
    assert sim_ou_ref.last_run_diagnostics["cpp_executor_supported"] is True

    sim_ou_split = _build_ou_philox_sim()
    [(t_ou1, y_ou1)] = sim_ou_split.run(n_steps=4)
    assert sim_ou_split.integrator.noise._eta is not None
    assert np.any(sim_ou_split.integrator.noise._eta != 0.0)
    [(t_ou2, y_ou2)] = sim_ou_split.run(n_steps=4)

    np.testing.assert_array_equal(np.concatenate([t_ou1, t_ou2]), t_ou_ref)
    np.testing.assert_array_equal(np.concatenate([y_ou1, y_ou2], axis=0), y_ou_ref)


def test_compiled_sim_discrete_stimulus_longer_run_and_resume():
    from tvb.basic.neotraits.api import Attr, Final
    from tvb.simulator.mosaic.stimulus import Stim

    class CustomDelayedPulse(equations.TemporalApplicableEquation):
        equation = Final(label="DelayedPulse", default="amp * (var >= onset) * (var < offset)")
        parameters = Attr(
            field_type=dict,
            label="Parameters",
            default={"amp": 2.0, "onset": 10.0, "offset": 15.0},
        )

    dt = 0.1
    m = models.Linear(gamma=np.array([0.0]))
    m.configure()
    sn = Subnetwork(
        name="s", model=m, scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=2,
    ).configure()
    pat = patterns.StimuliRegion.from_weights(
        weight=np.array([1.0, 0.0]),
        temporal=CustomDelayedPulse(),
    )
    pat.configure_space()
    pat.configure_time(np.arange(0, 220, dtype=np.float64) * dt)
    sn.stimuli = [
        Stim(target=sn, stimulus=pat, target_cvar=np.array([0], dtype=np.int_), projection_scale=1.0)
    ]
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    be = CppBackend()
    cc = be.compile(ns)
    # First short run (50 steps -> stimulus still 0)
    out50, snap50 = cc.run(50, return_snapshot=True)
    assert np.allclose(out50[0][1], 0.0)
    # Reusing cc for a longer run (200 steps) MUST deliver the step-100..150 pulse
    out200 = cc.run(200)
    assert float(out200[0][1][-1, 0, 0, 0]) > 5.0
    # Resuming from snap50 for 150 steps MUST also deliver the step-100..150 pulse
    out_res = cc.resume(snap50, 150)
    np.testing.assert_allclose(out_res[0][1][-1], out200[0][1][-1], rtol=1e-5, atol=1e-5)


def test_philox_seed_wide_snapshot_ou_sync_and_multisubnet_sweep_rng():
    dt = 0.1

    def _make_stoch_single(ntau=0.0, seed=42):
        m = models.Linear(gamma=np.array([-0.5]))
        m.configure()
        nz = noise.Additive(nsig=np.array([0.5]), ntau=ntau, noise_seed=seed)
        sn = Subnetwork(name="s", model=m, scheme=integrators.EulerStochastic(dt=dt, noise=nz), nnodes=2).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    be = CppBackend()

    # 1. Philox scalar seed= actually changes trajectory AND persists across resume()
    cc1 = be.compile(_make_stoch_single())
    out_s1, snap_s1 = cc1.run(10, rng_mode="philox", seed=111, return_snapshot=True)
    out_s2 = cc1.run(10, rng_mode="philox", seed=222)
    assert not np.allclose(out_s1[0][1], out_s2[0][1])
    assert snap_s1["seed"] == 111
    out_s1_part2 = cc1.resume(snap_s1, 10, rng_mode="philox")  # omits seed=
    out_s1_cont = be.compile(_make_stoch_single()).run(20, rng_mode="philox", seed=111)
    np.testing.assert_allclose(
        np.concatenate([out_s1[0][1], out_s1_part2[0][1]], axis=0),
        out_s1_cont[0][1],
        rtol=1e-5,
        atol=1e-5,
    )

    # 2. Wide Philox & NumPy return_snapshot=True matches return_snapshot=False with noise_seeds
    nseeds = np.array([101, 202, 303, 404], dtype=np.uint64)
    for rmode in ("philox", "numpy"):
        cc_w = be.compile(_make_stoch_single(), width=4)
        out_fast = cc_w.run(12, rng_mode=rmode, noise_seeds=nseeds, return_snapshot=False)
        out_snap, snap_w = cc_w.run(12, rng_mode=rmode, noise_seeds=nseeds, return_snapshot=True)
        np.testing.assert_allclose(out_snap[0][1], out_fast[0][1], rtol=1e-5, atol=1e-5)
        # Distinct lanes got distinct noise
        assert not np.allclose(out_snap[0][1][..., 0], out_snap[0][1][..., 1])
        # Resuming wide snapshot matches continuous run
        out_res_w = cc_w.resume(snap_w, 8, rng_mode=rmode)
        out_cont_w = be.compile(_make_stoch_single(), width=4).run(
            20, rng_mode=rmode, noise_seeds=nseeds, return_snapshot=False
        )
        np.testing.assert_allclose(
            np.concatenate([out_snap[0][1], out_res_w[0][1]], axis=0),
            out_cont_w[0][1],
            rtol=1e-5,
            atol=1e-5,
        )

    # 3. Philox OU _eta syncs out to Python noise and back in on next run
    ns_ou = _make_stoch_single(ntau=0.5)
    cc_ou = be.compile(ns_ou)
    cc_ou.run(10, rng_mode="philox")
    eta_after = ns_ou.subnets[0].scheme.noise._eta.copy()
    assert np.any(eta_after != 0.0)
    ns_ou.subnets[0].scheme.noise._eta[:] = 50.0
    out_big_eta = cc_ou.run(3, rng_mode="philox")
    assert np.max(np.abs(out_big_eta[0][1])) > 1.0

    # 4. Multi-subnet SweepRunner (rng_mode='numpy') gives independent noise per subnet
    def _make_two_stoch():
        s0 = Subnetwork(
            name="s0", model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.array([0.5]), noise_seed=111)),
            nnodes=2,
        ).configure()
        s1 = Subnetwork(
            name="s1", model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.array([0.5]), noise_seed=999)),
            nnodes=2,
        ).configure()
        return NetworkSet(subnets=[s0, s1], projections=[]).configure()

    sw_np = be.sweep(
        _make_two_stoch(),
        {"s0.gamma": np.array([-0.5, -0.5], dtype=np.float32)},
        nstep=15,
        rng_mode="numpy",
        seed=42,
        width=1,
    )
    assert not np.allclose(sw_np.tavg["s0"][0], sw_np.tavg["s1"][0])

    # 5. Explicit seed= overrides captured live MT state even for n_sweep==1 & shared_noise=True
    sw_a = be.sweep(
        _make_stoch_single(),
        {"s.gamma": np.array([-0.5], dtype=np.float32)},
        nstep=12,
        rng_mode="numpy",
        seed=10,
        shared_noise=True,
        width=1,
    )
    sw_b = be.sweep(
        _make_stoch_single(),
        {"s.gamma": np.array([-0.5], dtype=np.float32)},
        nstep=12,
        rng_mode="numpy",
        seed=20,
        shared_noise=True,
        width=1,
    )
    assert not np.allclose(sw_a.tavg["s"][0], sw_b.tavg["s"][0])


def test_coloured_noise_wide_seed_resume_validation():
    dt = 0.1

    def _make_ou(ntau=0.5, seed=42):
        m = models.Linear(gamma=np.array([-0.5]))
        m.configure()
        nz = noise.Additive(nsig=np.array([0.5]), ntau=ntau, noise_seed=seed)
        sn = Subnetwork(
            name="s", model=m,
            scheme=integrators.EulerStochastic(dt=dt, noise=nz),
            nnodes=2,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    be = CppBackend()

    # 1. Wide width=4, ntau=0.5, noise_seeds=[...]: return_snapshot=True vs False across ALL 4 lanes
    nseeds = np.array([101, 202, 303, 404], dtype=np.uint64)
    for rmode in ("philox", "numpy"):
        cc_w = be.compile(_make_ou(ntau=0.5), width=4)
        out_fast = cc_w.run(12, rng_mode=rmode, noise_seeds=nseeds, return_snapshot=False)
        out_snap, snap_w = cc_w.run(12, rng_mode=rmode, noise_seeds=nseeds, return_snapshot=True)
        np.testing.assert_allclose(out_snap[0][1], out_fast[0][1], rtol=1e-5, atol=1e-5)
        for l_a in range(4):
            for l_b in range(l_a + 1, 4):
                assert not np.allclose(out_snap[0][1][..., l_a], out_snap[0][1][..., l_b])

    # 2. Repeated cc.run(10, seed=123) with ntau=0.5: exact 0.0 diff on both philox and numpy
    for rmode in ("philox", "numpy"):
        ns_rep = _make_ou(ntau=0.5)
        cc_rep = be.compile(ns_rep)
        # Prime live _eta to a huge value to prove seeded run ignores and does not clobber it
        ns_rep.subnets[0].scheme.noise._eta = np.full((1, 2, 1), 99.0, dtype=np.float64)
        rs_before = copy.deepcopy(ns_rep.subnets[0].scheme.noise.random_stream.get_state())
        o1 = cc_rep.run(10, rng_mode=rmode, seed=123)
        o2 = cc_rep.run(10, rng_mode=rmode, seed=123)
        np.testing.assert_array_equal(o1[0][1], o2[0][1])
        np.testing.assert_array_equal(ns_rep.subnets[0].scheme.noise._eta, 99.0)
        assert np.array_equal(
            ns_rep.subnets[0].scheme.noise.random_stream.get_state()[1], rs_before[1]
        )

    # 3. 64-bit seed=(1<<40)+7 on width=1 numpy succeeds without OverflowError & differs from seed=7
    cc_64 = be.compile(_make_ou(ntau=0.0))
    o_hi = cc_64.run(8, rng_mode="numpy", seed=(1 << 40) + 7)
    o_lo = cc_64.run(8, rng_mode="numpy", seed=7)
    assert not np.allclose(o_hi[0][1], o_lo[0][1])

    # 4. cc.resume(snap_philox, 10) omitting rng_mode defaults to snapshot's "philox"
    cc_ph = be.compile(_make_ou(ntau=0.5))
    o_p1, snap_ph = cc_ph.run(10, rng_mode="philox", seed=77, return_snapshot=True)
    o_p2 = cc_ph.resume(snap_ph, 10)  # omits rng_mode!
    o_full = be.compile(_make_ou(ntau=0.5)).run(20, rng_mode="philox", seed=77)
    np.testing.assert_allclose(
        np.concatenate([o_p1[0][1], o_p2[0][1]], axis=0),
        o_full[0][1],
        rtol=1e-5,
        atol=1e-5,
    )

    # 5. Strict validation on conflicting rng_mode, seed, and noise_seeds
    with pytest.raises(ValueError, match="rng_mode"):
        cc_ph.resume(snap_ph, 5, rng_mode="numpy")
    with pytest.raises(ValueError, match="seed"):
        cc_ph.resume(snap_ph, 5, seed=999)
    with pytest.raises(ValueError, match="noise_seeds"):
        cc_ph.run(5, noise_seeds=[1])
    cc_w4 = be.compile(_make_ou(ntau=0.0), width=4)
    with pytest.raises(ValueError, match="noise_seeds"):
        cc_w4.run(5, noise_seeds=[1, 2])


def test_noise_seeds_edge_types_and_uint64_roundtrip():
    """noise_seeds must accept mixed-magnitude uint64 lists, roundtrip in resume, and reject mixed bools."""
    be = CppBackend()
    dt = 0.1
    u64_max = (1 << 64) - 1
    mixed_u64 = [0, u64_max, 22, 44]

    for rng_mode in ("numpy", "philox"):
        sn = Subnetwork(
            name="s",
            model=models.Linear(gamma=np.array([-0.1])),
            scheme=integrators.EulerStochastic(
                dt=dt, noise=noise.Additive(nsig=np.array([0.2]), ntau=0.0)
            ),
            nnodes=2,
        ).configure()
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        cc = be.compile(ns, width=4)

        # 1. Mixed-magnitude Python list [0, 2**64-1, 22, 44] succeeds in run() AND resume()!
        out_full = cc.run(12, rng_mode=rng_mode, noise_seeds=mixed_u64)
        out_a, snap_a = cc.run(
            5, rng_mode=rng_mode, noise_seeds=mixed_u64, return_snapshot=True
        )
        out_b1 = cc.resume(snap_a, 7)
        out_b2 = cc.resume(snap_a, 7, noise_seeds=mixed_u64)
        out_b3 = cc.resume(snap_a, 7, noise_seeds=np.array(mixed_u64, dtype=np.uint64))

        for out_b in (out_b1, out_b2, out_b3):
            cat_d = np.concatenate([out_a[0][1], out_b[0][1]], axis=0)
            np.testing.assert_allclose(cat_d, out_full[0][1], rtol=1e-6, atol=1e-6)

        # 2. Invalid element types / out-of-range values MUST be rejected upfront without advancing RNG
        pre_rng = sn.scheme.noise.random_stream.get_state()
        for bad_seeds in (
            [True, 22, 33, 44],
            [False, 0, 1, 2],
            [np.bool_(True), 2, 3, 4],
            [1.0, 2, 3, 4],
            [-1, 22, 33, 44],
            [0, u64_max + 1, 22, 44],
        ):
            with pytest.raises(ValueError):
                cc.run(4, rng_mode=rng_mode, noise_seeds=bad_seeds)
        post_rng = sn.scheme.noise.random_stream.get_state()
        assert post_rng[2] == pre_rng[2]
        np.testing.assert_array_equal(post_rng[1], pre_rng[1])

    # 3. backend.sweep() also validates noise_seeds identically (rejects mixed bools, accepts mixed uint64)
    sn_sw = Subnetwork(
        name="s",
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerStochastic(
            dt=dt, noise=noise.Additive(nsig=np.array([0.2]), ntau=0.0)
        ),
        nnodes=2,
    ).configure()
    ns_sw = NetworkSet(subnets=[sn_sw], projections=[]).configure()
    gammas = np.array([-0.1, -0.2, -0.3, -0.4], dtype=np.float32)
    sw_ok = be.sweep(ns_sw, {"s.gamma": gammas}, nstep=6, width=4, noise_seeds=mixed_u64)
    assert sw_ok.tavg["s"].shape[0] == 4
    with pytest.raises(ValueError):
        be.sweep(ns_sw, {"s.gamma": gammas}, nstep=6, width=4, noise_seeds=[True, 2, 3, 4])
    for bad_sc in (True, -1, u64_max + 1):
        with pytest.raises(ValueError):
            be.sweep(ns_sw, {"s.gamma": gammas}, nstep=6, width=4, seed=bad_sc)
