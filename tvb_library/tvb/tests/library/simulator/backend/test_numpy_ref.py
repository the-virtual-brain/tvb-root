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

"""Tests for tvb.simulator.backend.numpy_ref (codegen, execution, and C++ parity)."""

import shutil
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.patterns import StimuliRegion
from tvb.datatypes.sensors import SensorsEEG
from tvb.simulator import coupling as classic_coupling
from tvb.simulator import integrators, models, monitors, noise, simulator as classic_sim
from tvb.simulator.backend import (
    GeneratedScript,
    NumpyRefBackend,
    ParityReport,
    ReferenceBackend,
    compare_cpp,
    emit,
    has_cpp,
    run,
    write,
)
from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork
from tvb.simulator.mosaic import coupling as mc
from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection
from tvb.simulator.mosaic.projection_utils import (
    create_inter_projection,
    create_intra_projection,
)

requires_cpp = pytest.mark.skipif(not has_cpp(), reason="requires _cpp")


def _dense_to_csr(w, l=None):
    w = np.asarray(w, dtype=float)
    l = np.zeros_like(w) if l is None else np.where(w != 0, l, 0.0)
    return sp.csr_matrix(w), sp.csr_matrix(l)


def _region_stim(n, weights, temporal):
    conn = Connectivity(
        weights=np.zeros((n, n)),
        tract_lengths=np.zeros((n, n)),
        region_labels=np.array([f"r{i}" for i in range(n)]),
        centres=np.zeros((n, 3)),
    )
    return StimuliRegion(temporal=temporal, connectivity=conn, weight=np.asarray(weights, float))


def _make_two_subnet_nets(dt=0.1, stochastic=None):
    def _scheme(nsig, seed):
        if stochastic is None:
            return integrators.HeunDeterministic(dt=dt)
        return integrators.HeunStochastic(dt=dt, noise=noise.Additive(nsig=np.array(nsig), noise_seed=seed))

    nsig_c, nsig_t = stochastic or (None, None)
    cortex = Subnetwork(
        name="cortex", model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=_scheme(nsig_c, 11), nnodes=4,
    )
    thalamus = Subnetwork(
        name="thalamus", model=models.ReducedWongWang(),
        scheme=_scheme(nsig_t, 23), nnodes=3,
    )
    w_cc, l_cc = _dense_to_csr(
        [[0, 0.3, 0.1, 0], [0.2, 0, 0.4, 0.1], [0, 0.5, 0, 0.2], [0.1, 0, 0.3, 0]],
        [[0, 10, 25, 0], [12, 0, 8, 30], [0, 6, 0, 14], [20, 0, 9, 0]],
    )
    w_ct, l_ct = _dense_to_csr([[0.5, 0, 0.2, 0], [0, 0.4, 0, 0.3], [0.1, 0.1, 0.1, 0.1]], 15.0)
    w_tc, l_tc = _dense_to_csr([[0.6, 0, 0], [0, 0.6, 0], [0, 0, 0.6], [0.2, 0.2, 0.2]], 22.0)
    cortex.projections = [create_intra_projection(cortex, "V", "V", weights=w_cc, lengths=l_cc, cv=4.0, dt=dt, coupling=mc.Linear(a=0.2))]
    ct = create_inter_projection(cortex, thalamus, "V", "S", weights=w_ct, lengths=l_ct, cv=4.0, dt=dt, coupling=mc.Linear(a=0.05, b=0.01))
    tc = create_inter_projection(thalamus, cortex, "S", "V", weights=w_tc, lengths=l_tc, cv=4.0, dt=dt, scale=2.0, coupling=mc.Linear(a=1.0))
    nets = NetworkSet(subnets=[cortex, thalamus], projections=[ct, tc])
    rng = np.random.RandomState(42)
    ics = [rng.uniform(-0.8, 0.8, (2, 4, 1)), rng.uniform(0.05, 0.3, (1, 3, 1))]
    return nets, ics


@requires_cpp
def test_mosaic_core_monitors_three_way():
    nets, ics = _make_two_subnet_nets()
    mons = [
        monitors.Raw(),
        monitors.SubSample(period=0.5),
        monitors.TemporalAverage(period=1.0),
        monitors.GlobalAverage(period=2.0),
    ]
    sim = MosaicSimulator(nets=nets, monitors=mons, simulation_length=30.0, backend="cpp")
    sim.configure()
    rep = compare_cpp(sim, ics, also_python=True, isolated=True)
    assert isinstance(rep, ParityReport)
    assert rep.passed, rep.summary()
    assert rep.generated_lines < 190


@requires_cpp
def test_mosaic_bold_and_stimuli_with_switch_attribution():
    nets, ics = _make_two_subnet_nets()
    pulse = equations.PulseTrain(parameters=dict(onset=20.0, T=30.0, tau=5.0, amp=0.8))
    nets.subnets[0].add_stimulus(_region_stim(4, [1.0, 0.0, 0.5, 0.0], pulse), stimulus_cvar="V", projection_scale=1.5)
    sine = equations.Sinusoid(parameters=dict(amp=0.05, frequency=0.04))
    nets.subnets[1].add_stimulus(_region_stim(3, [0.0, 1.0, 1.0], sine), stimulus_cvar="S")
    sim = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=10.0), monitors.Bold(period=500.0)],
        simulation_length=1000.0,
        backend="cpp",
    )
    sim.configure()
    rep = compare_cpp(sim, ics, also_python=True, check_switches=True, isolated=True)
    assert rep.passed, rep.summary()
    assert "LEGACY_BOLD_HRF_SHIFT" in rep.switch_attribution
    bold_row = [r for r in rep.switch_attribution["LEGACY_BOLD_HRF_SHIFT"] if r["monitor"] == "Bold"][0]
    assert bold_row["cpp_follows"] == "legacy"


@requires_cpp
def test_coloured_multiplicative_and_philox_noise():
    dt = 0.1
    for rng_mode in ("numpy", "philox"):
        c_nz = noise.Additive(nsig=np.array([0.005, 0.001]), ntau=1.5, noise_seed=17)
        t_nz = noise.Multiplicative(
            nsig=np.array([0.002]), ntau=0.0,
            b=equations.Linear(parameters=dict(a=0.5, b=0.8)), noise_seed=29,
        )
        cortex = Subnetwork(name="cortex", model=models.Generic2dOscillator(a=np.array([-1.5])),
                            scheme=integrators.HeunStochastic(dt=dt, noise=c_nz), nnodes=4)
        thalamus = Subnetwork(name="thalamus", model=models.ReducedWongWang(),
                              scheme=integrators.EulerStochastic(dt=dt, noise=t_nz), nnodes=3)
        w_ct, l_ct = _dense_to_csr([[0.3, 0, 0.2, 0], [0, 0.4, 0, 0.1], [0.1, 0.1, 0, 0.2]], 8.0)
        ct = create_inter_projection(cortex, thalamus, "V", "S", weights=w_ct, lengths=l_ct, cv=4.0, dt=dt, coupling=mc.Linear(a=0.1))
        nets = NetworkSet(subnets=[cortex, thalamus], projections=[ct])
        sim = MosaicSimulator(
            nets=nets, monitors=[monitors.Raw(), monitors.TemporalAverage(period=1.0)],
            simulation_length=30.0, backend="cpp", rng_mode=rng_mode,
        )
        sim.configure()
        rng = np.random.RandomState(42)
        ics = [rng.uniform(-0.8, 0.8, (2, 4, 1)), rng.uniform(0.1, 0.3, (1, 3, 1))]
        rep = compare_cpp(sim, ics, isolated=True)
        assert rep.passed, f"rng_mode={rng_mode}:\n{rep.summary()}"


@requires_cpp
def test_nonlinear_couplings_and_multimode():
    dt = 0.1
    jr = Subnetwork(name="jr", model=models.JansenRit(), scheme=integrators.HeunDeterministic(dt=dt), nnodes=3)
    kur = Subnetwork(name="kur", model=models.Kuramoto(), scheme=integrators.HeunDeterministic(dt=dt), nnodes=3)
    g2d = Subnetwork(name="g2d", model=models.Generic2dOscillator(a=np.array([-1.5])),
                     scheme=integrators.HeunDeterministic(dt=dt), nnodes=3)
    w_s, l_s = _dense_to_csr([[0, 0.4, 0.2], [0.3, 0, 0.5], [0.2, 0.4, 0]], 8.0)
    kur.projections = [create_intra_projection(kur, "theta", "theta", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.Kuramoto(a=np.array([0.8])))]
    jr.projections = [create_intra_projection(jr, ["y1", "y2"], "y1", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.SigmoidalJansenRit(a=np.array([0.5])))]
    g2d.projections = [create_intra_projection(g2d, "V", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.Difference(a=np.array([0.15])))]
    p1 = create_inter_projection(jr, g2d, "y1", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
                                 coupling=mc.Sigmoidal(a=0.4, midpoint=0.1, sigma=0.5, cmin=-0.2, cmax=0.2))
    p2 = create_inter_projection(g2d, kur, "V", "theta", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
                                 coupling=mc.HyperbolicTangent(a=0.3, b=0.8, midpoint=0.0, sigma=1.2))
    p3 = create_inter_projection(jr, g2d, ["y1", "y2"], "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
                                 coupling=mc.PreSigmoidal(H=np.array([0.2]), Q=np.array([1.0]), G=np.array([2.0]), P=np.array([1.0]), dynamic=True, globalT=False))
    p4 = create_inter_projection(kur, g2d, "theta", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
                                 coupling=mc.PreSigmoidal(H=np.array([0.1]), Q=np.array([0.5]), G=np.array([1.5]), P=np.array([1.0]), theta=np.array([0.2]), dynamic=False))
    nets = NetworkSet(subnets=[jr, kur, g2d], projections=[p1, p2, p3, p4])
    sim = MosaicSimulator(nets=nets, monitors=[monitors.TemporalAverage(period=1.0)], simulation_length=25.0, backend="cpp")
    sim.configure()
    rng = np.random.RandomState(123)
    ics = [rng.uniform(-0.1, 0.1, (6, 3, 1)), rng.uniform(0.0, 2.0, (1, 3, 1)), rng.uniform(-0.5, 0.5, (2, 3, 1))]
    rep = compare_cpp(sim, ics, also_python=True, isolated=True)
    assert rep.passed, rep.summary()

    # Combined-mode ReducedSetFitzHughNagumo + 2-mode Linear + custom mode_map + target_scales
    dt2 = 0.05
    sj = Subnetwork(name="sj", model=models.ReducedSetFitzHughNagumo(), scheme=integrators.HeunDeterministic(dt=dt2), nnodes=3)
    m_lin = models.Linear(gamma=np.array([-0.5]))
    m_lin.number_of_modes = 2
    lin = Subnetwork(name="lin", model=m_lin, scheme=integrators.HeunDeterministic(dt=dt2), nnodes=2)
    w_sl, l_sl = _dense_to_csr([[0.3, 0.1, 0.2], [0.0, 0.4, 0.1]], 6.0)
    w_ls, l_ls = _dense_to_csr([[0.2, 0.1], [0.1, 0.3], [0.2, 0.2]], 6.0)
    p_sl = create_inter_projection(sj, lin, "xi", "x", weights=w_sl, lengths=l_sl, cv=4.0, dt=dt2,
                                   coupling=mc.Scaling(a=0.3), mode_map=np.array([[1, 0], [0, 1], [1, 1]]),
                                   target_scales=np.array([0.8]))
    p_ls = create_inter_projection(lin, sj, "x", "xi", weights=w_ls, lengths=l_ls, cv=4.0, dt=dt2,
                                   coupling=mc.Linear(a=0.2), mode_map=np.array([[1, 0, 1], [0, 1, 0]]))
    sim2 = MosaicSimulator(nets=NetworkSet(subnets=[sj, lin], projections=[p_sl, p_ls]),
                           monitors=[monitors.TemporalAverage(period=0.5)], simulation_length=10.0, backend="cpp")
    sim2.configure()
    ics2 = [rng.uniform(-0.5, 0.5, (4, 3, 3)), rng.uniform(-0.5, 0.5, (1, 2, 2))]
    rep2 = compare_cpp(sim2, ics2, isolated=True)
    assert rep2.passed, rep2.summary()


@requires_cpp
@pytest.mark.parametrize("rng_mode", ["numpy", "philox"])
def test_multi_dt_and_local_recorders(rng_mode):
    dt_f, dt_s = 0.1, 0.4
    fast = Subnetwork(
        name="fast", model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=integrators.HeunStochastic(dt=dt_f, noise=noise.Additive(nsig=np.array([0.001]), ntau=0.8 if rng_mode == "philox" else 0.0, noise_seed=31)),
        nnodes=3,
    )
    slow = Subnetwork(
        name="slow", model=models.ReducedWongWang(),
        scheme=integrators.HeunStochastic(dt=dt_s, noise=noise.Additive(nsig=np.array([1e-4]), noise_seed=47)),
        nnodes=3,
    )
    fast.add_monitor(monitors.TemporalAverage(period=1.0))
    slow.add_monitor(monitors.TemporalAverage(period=1.2))
    w_fs, l_fs = _dense_to_csr([[0.4, 0.2, 0], [0, 0.3, 0.3], [0.2, 0, 0.4]], 12.0)
    w_sf, l_sf = _dense_to_csr([[0.5, 0, 0.2], [0.2, 0.5, 0], [0, 0.3, 0.4]], 16.0)
    p_fs = create_inter_projection(fast, slow, "V", "S", weights=w_fs, lengths=l_fs, cv=4.0, dt=dt_f, coupling=mc.Linear(a=0.1, b=0.01))
    p_sf = create_inter_projection(slow, fast, "S", "V", weights=w_sf, lengths=l_sf, cv=4.0, dt=dt_s, coupling=mc.Linear(a=1.5))
    nets = NetworkSet(subnets=[fast, slow], projections=[p_fs, p_sf])
    sim = MosaicSimulator(
        nets=nets, monitors=[monitors.Raw(), monitors.TemporalAverage(period=1.2)],
        simulation_length=36.0, backend="cpp", rng_mode=rng_mode,
    )
    sim.configure()
    rng = np.random.RandomState(99)
    ics = [rng.uniform(-0.8, 0.8, (2, 3, 1)), rng.uniform(0.1, 0.3, (1, 3, 1))]
    rep = compare_cpp(sim, ics, isolated=True)
    assert rep.passed, rep.summary()
    assert any(m.kind == "slow:TemporalAverage" for m in rep.monitors)


@requires_cpp
def test_merged_monitors_balloon_windkessel_and_eeg():
    dt = 0.25
    s1 = Subnetwork(name="lh", model=models.Generic2dOscillator(a=np.array([-1.5])),
                    scheme=integrators.HeunDeterministic(dt=dt), nnodes=3, node_indices=np.array([0, 2, 4]))
    s2 = Subnetwork(name="rh", model=models.Generic2dOscillator(a=np.array([-1.2])),
                    scheme=integrators.HeunDeterministic(dt=dt), nnodes=2, node_indices=np.array([1, 3]))
    w12, l12 = _dense_to_csr([[0.3, 0.1, 0.2], [0.2, 0.4, 0.0]], 10.0)
    w21, l21 = _dense_to_csr([[0.4, 0.1], [0.0, 0.3], [0.2, 0.2]], 10.0)
    nets = NetworkSet(
        subnets=[s1, s2],
        projections=[
            create_inter_projection(s1, s2, "V", "V", weights=w12, lengths=l12, cv=4.0, dt=dt, coupling=mc.Linear(a=0.2)),
            create_inter_projection(s2, s1, "V", "V", weights=w21, lengths=l21, cv=4.0, dt=dt, coupling=mc.Linear(a=0.2)),
        ],
    )
    sa = monitors.SpatialAverage(period=2.5)
    sa.spatial_mean = np.array([[0.5, 0.5, 0, 0, 0], [0, 0, 1 / 3, 1 / 3, 1 / 3]], dtype=float)
    bw = monitors.BalloonWindkessel(period=40.0, variables_of_interest=np.array([0]), drive_baseline=0.0, drive_scale=0.5)
    sim = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=2.5), monitors.GlobalAverage(period=2.5), sa,
                  monitors.AfferentCoupling(), monitors.AfferentCouplingTemporalAverage(period=2.5), bw],
        simulation_length=120.0, backend="cpp",
    )
    sim.configure()
    rng = np.random.RandomState(2025)
    ics = [rng.uniform(-0.8, 0.8, (2, 3, 1)), rng.uniform(-0.8, 0.8, (2, 2, 1))]
    rep = compare_cpp(sim, ics, isolated=True)
    assert rep.passed, rep.summary()

    # Single-subnet EEG + MEG + BalloonWindkessel
    sn = Subnetwork(name="cortex", model=models.Generic2dOscillator(a=np.array([-1.5])),
                    scheme=integrators.HeunDeterministic(dt=dt), nnodes=5)
    w5, l5 = _dense_to_csr(
        [[0, 0.2, 0.1, 0, 0.1], [0.2, 0, 0.3, 0.1, 0], [0.1, 0.3, 0, 0.2, 0.1],
         [0, 0.1, 0.2, 0, 0.3], [0.1, 0, 0.1, 0.3, 0]], 12.0
    )
    sn.projections = [create_intra_projection(sn, "V", "V", weights=w5, lengths=l5, cv=4.0, dt=dt, coupling=mc.Linear(a=0.15))]
    gain = np.array([[0.8, 0.2, -0.1, 0.3, 0.1], [-0.2, 0.7, 0.4, -0.3, 0.2],
                     [0.1, -0.1, 0.9, 0.2, -0.4], [0.3, 0.4, -0.2, 0.6, 0.5]], dtype=float)
    eeg = monitors.EEG(period=2.5, obsnoise=None, sensors=SensorsEEG(labels=np.array(["E0", "E1", "E2", "E3"]), locations=np.zeros((4, 3))))
    eeg.gain = gain
    eeg.reference = "average"
    meg = monitors.MEG(period=2.5, obsnoise=None)
    meg.gain = gain[:3] * 1.5
    sim_eeg = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]), monitors=[eeg, meg, bw],
                              simulation_length=120.0, backend="cpp")
    sim_eeg.configure()
    rep_eeg = compare_cpp(sim_eeg, [rng.uniform(-0.8, 0.8, (2, 5, 1))], isolated=True)
    assert rep_eeg.passed, rep_eeg.summary()


@requires_cpp
def test_mosaic_local_connectivity_and_roi_projection():
    dt = 0.1
    n_verts, n_rois = 6, 3
    rm = np.array([0, 0, 1, 1, 2, 2], dtype=int)
    lc_mat = sp.csr_matrix([
        [0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
        [0.2, 0.0, 0.1, 0.0, 0.0, 0.0],
        [0.0, 0.1, 0.0, 0.2, 0.0, 0.0],
        [0.0, 0.0, 0.2, 0.0, 0.1, 0.0],
        [0.0, 0.0, 0.0, 0.1, 0.0, 0.2],
        [0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
    ])
    lcp = LocalConnectivityProjection(
        matrix=lc_mat, coupling_strength=np.array([0.5]),
        region_mapping=rm, n_rois=n_rois, n_vertices=n_verts,
    )
    sn = Subnetwork(
        name="surf", model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=integrators.HeunDeterministic(dt=dt), nnodes=n_verts,
        local_connectivity=lcp, surface_region_mapping=rm, n_rois=n_rois, n_vertices=n_verts,
    )
    w_roi, l_roi = _dense_to_csr([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.2, 0.1, 0.0]], 12.0)
    sn.projections = [create_intra_projection(sn, "V", "V", weights=w_roi, lengths=l_roi, cv=4.0, dt=dt, coupling=mc.Linear(a=0.15))]
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                          monitors=[monitors.TemporalAverage(period=1.0)], simulation_length=25.0, backend="cpp")
    sim.configure()
    rng = np.random.RandomState(77)
    ics = [rng.uniform(-0.8, 0.8, (2, n_verts, 1))]
    rep = compare_cpp(sim, ics, also_python=True, isolated=True)
    assert rep.passed, rep.summary()


@requires_cpp
def test_classic_simulator_three_way_and_per_stage():
    dt = 0.1
    w = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.1, 0.2, 0.0]])
    tl = np.where(w > 0, np.array([[0, 12, 20], [16, 0, 8], [10, 14, 0]], float), 0.0)
    conn = Connectivity(
        weights=w, tract_lengths=tl, speed=np.array([4.0]),
        region_labels=np.array(["r0", "r1", "r2"]), centres=np.zeros((3, 3)),
    )
    conn.configure()
    pulse = equations.PulseTrain(parameters=dict(onset=5.0, T=12.0, tau=3.0, amp=0.4))
    stim = StimuliRegion(temporal=pulse, connectivity=conn, weight=np.array([1.0, 0.0, 0.5]))
    rng = np.random.RandomState(19)
    ic = rng.uniform(-0.8, 0.8, (1, 2, 3, 1))
    sa = monitors.SpatialAverage(period=1.0, spatial_mask=np.array([0, 0, 1]))

    sim = classic_sim.Simulator(
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunStochastic(
            dt=dt, noise=noise.Additive(nsig=np.array([0.002]), ntau=0.5, noise_seed=13)
        ),
        monitors=(
            monitors.Raw(),
            monitors.TemporalAverage(period=1.0),
            monitors.GlobalAverage(period=1.0),
            sa,
            monitors.AfferentCoupling(),
        ),
        stimulus=stim,
        initial_conditions=ic,
        simulation_length=25.0,
        backend="cpp",
    ).configure()

    rep = compare_cpp(sim, also_python=True, isolated=True)
    assert rep.passed, rep.summary()

    # Classic PerStage coupling (C++ vs generated reference)
    sim_ps = classic_sim.Simulator(
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        connectivity=conn,
        coupling=classic_coupling.Difference(a=np.array([0.15])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(), monitors.TemporalAverage(period=1.0)),
        initial_conditions=ic,
        simulation_length=20.0,
        coupling_schedule="per_stage",
        backend="cpp",
    ).configure()
    rep_ps = compare_cpp(sim_ps, isolated=True)
    assert rep_ps.passed, rep_ps.summary()


@requires_cpp
def test_substep_delay_interp_linear_and_cubic():
    """Verify DelayInterp::Linear and CubicHermite against C++ IrRunner directly."""
    from tvb.simulator.backend.cpp import _cpp, ir_adapters

    dt = 0.1
    w = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.1, 0.2, 0.0]])
    # Non-integer delays in steps: L / (4.0 * 0.1) = 1.75, 3.25, 2.6, ...
    tl = np.where(w > 0, np.array([[0, 0.7, 1.3], [1.04, 0, 0.5], [0.9, 1.5, 0]], float), 0.0)
    conn = Connectivity(
        weights=w, tract_lengths=tl, speed=np.array([4.0]),
        region_labels=np.array(["r0", "r1", "r2"]), centres=np.zeros((3, 3)),
    )
    conn.configure()
    ic0 = np.random.RandomState(5).uniform(-0.8, 0.8, (1, 2, 3, 1))
    # Uniform prehistory matching runner.set_initial_state()
    ic = np.repeat(ic0, max(10, int(np.ceil(tl.max() / 4.0 / dt)) + 2), axis=0)
    sim = classic_sim.Simulator(
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
        initial_conditions=ic,
        simulation_length=15.0,
        backend="cpp",
    ).configure()

    for mode_str, ir_mode in (("linear", _cpp.ir.DelayInterp.Linear), ("cubic_hermite", _cpp.ir.DelayInterp.CubicHermite)):
        nspec, mspecs, n_steps = ir_adapters.lower_classic_simulator(sim)
        nspec.projections[0].delay_interp = ir_mode
        cnet = _cpp.ir.compile_network(nspec)
        plan = _cpp.ir.plan_monitors(cnet, mspecs)
        runner = _cpp.ir.IrRunner(cnet, plan)
        runner.set_initial_state(0, np.ascontiguousarray(sim.current_state, dtype=np.float32))
        cpp_t, cpp_y = runner.run(n_steps)[0]
        cpp_y = np.asarray(cpp_y, dtype=float)

        [(gen_t, gen_y)] = run(sim, delay_interp=mode_str, isolated=True)
        rel = np.abs(cpp_y.reshape(gen_y.shape) - gen_y).max() / max(np.abs(gen_y).max(), 1e-30)
        assert rel < 5e-5, f"delay_interp={mode_str}: rel err {rel:.2e}"


def test_cwd_portable_sidecar_and_notebook_api(tmp_path, monkeypatch):
    """User workflow: write() to cwd with sidecar, move to another dir, run standalone, and Jupyter repr."""
    dt = 0.1
    rng = np.random.RandomState(77)
    n = 20  # > inline_limit=16 -> triggers portable .npz sidecar
    w = rng.uniform(0.0, 0.1, (n, n)) * (rng.rand(n, n) < 0.25)
    np.fill_diagonal(w, 0.0)
    l = np.where(w > 0, rng.uniform(5.0, 30.0, (n, n)), 0.0)
    sn = Subnetwork(name="brain", model=models.Generic2dOscillator(a=np.array([-1.5])),
                    scheme=integrators.HeunDeterministic(dt=dt), nnodes=n)
    w_s, l_s = _dense_to_csr(w, l)
    sn.projections = [create_intra_projection(sn, "V", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.Linear(a=0.05))]
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                          monitors=[monitors.TemporalAverage(period=1.0)], simulation_length=10.0, backend="python")
    sim.configure()
    ics = [rng.uniform(-0.8, 0.8, (2, n, 1))]

    # Write into cwd via ReferenceBackend().write()
    dir_a = tmp_path / "dir_a"
    dir_a.mkdir()
    monkeypatch.chdir(dir_a)
    script = ReferenceBackend().write(sim, "my_brain.py", initial_conditions=ics)
    assert isinstance(script, GeneratedScript)
    assert isinstance(script, str)
    assert (dir_a / "my_brain.py").exists()
    assert (dir_a / "my_brain_data.npz").exists()
    assert "Path(__file__).with_name('my_brain_data.npz')" in (dir_a / "my_brain.py").read_text()

    # Notebook Markdown reprs
    assert "```python" in script._repr_markdown_()
    if has_cpp():
        rep = ReferenceBackend().compare_cpp(sim, ics, isolated=False)
        assert rep.passed
        assert "| Monitor |" in rep._repr_markdown_()

    # Copy (script, sidecar) to a completely different directory and execute with python -I
    dir_b = tmp_path / "relocated"
    dir_b.mkdir()
    shutil.copy(dir_a / "my_brain.py", dir_b / "my_brain.py")
    shutil.copy(dir_a / "my_brain_data.npz", dir_b / "my_brain_data.npz")
    proc = subprocess.run(
        [sys.executable, "-I", str(dir_b / "my_brain.py"), str(dir_b / "out.npz")],
        cwd=str(dir_b), capture_output=True, text=True, check=True,
    )
    assert (dir_b / "out.npz").exists(), proc.stdout
    with np.load(dir_b / "out.npz") as z:
        assert z["monitor0_data"].shape == (10, 1, n)


# ---------------------------------------------------------------------------
# Review follow-ups: expression safety, generation-time validation, API edges
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('true')",
        "(1).__class__",
        "[x for x in range(3)]",
        "(lambda: 1)()",
        "'a' + 'b'",
        "np.exp(x, out=y)",
        "os.path.join(a, b)",
    ],
)
def test_hostile_or_unsupported_expressions_are_rejected(expr):
    from tvb.simulator.backend.numpy_ref import _translate_expr

    with pytest.raises(NotImplementedError):
        _translate_expr(expr)


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("math.exp(-x) * math.pi", "exp(-x) * pi"),
        ("where((var > 1) & (var < 2), a, 0)", "np.where"),
        ("np.sign(x) * np.pi", "np.sign(x) * np.pi"),
    ],
)
def test_supported_spellings_are_normalised(expr, expected):
    from tvb.simulator.backend.numpy_ref import _translate_expr

    assert expected in _translate_expr(expr)


def _every_stock_model():
    out = []
    for name in dir(models):
        cls = getattr(models, name)
        if isinstance(cls, type) and issubclass(cls, models.Model) and cls is not models.Model:
            try:
                m = cls()
            except Exception:  # noqa: BLE001 - abstract/needs args
                continue
            if getattr(m, "state_variable_dfuns", None):
                out.append(name)
    return out


@pytest.mark.parametrize("model_name", _every_stock_model())
def test_every_stock_model_emits_valid_code_or_refuses_explicitly(model_name):
    """No stock model may fail at runtime or drift from the Python reference."""
    model = getattr(models, model_name)()
    sn = Subnetwork(name="n", model=model, scheme=integrators.HeunDeterministic(dt=0.05), nnodes=2)
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                          monitors=[monitors.Raw()], simulation_length=0.25, backend="python")
    sim.configure()
    ic = np.full((len(model.state_variables), 2, model.number_of_modes), 0.1)
    try:
        script = emit(sim, [ic])
    except NotImplementedError:
        return  # explicit refusal at generation time is the contract
    compile(str(script), model_name, "exec")  # must at least be valid Python
    (t_g, y_g), = run(sim, [ic])
    (t_p, y_p), = sim.run(initial_conditions=[ic])
    np.testing.assert_allclose(t_g, t_p, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_g, y_p[..., 0], rtol=1e-6, atol=1e-9)


@requires_cpp
@pytest.mark.parametrize(
    "model_name",
    ["Linear", "Kuramoto", "ReducedWongWang", "JansenRit", "WilsonCowan", "SupHopf", "LarterBreakspear"],
)
def test_local_coupling_wiring_matches_cpp(model_name):
    """The surface local-coupling wiring table must agree with the C++ kernels per model."""
    dt, n_verts, n_rois = 0.05, 6, 3
    rm = np.array([0, 0, 1, 1, 2, 2], dtype=int)
    lc_mat = sp.csr_matrix(np.diag(np.full(n_verts - 1, 0.2), 1) + np.diag(np.full(n_verts - 1, 0.2), -1))
    lcp = LocalConnectivityProjection(matrix=lc_mat, coupling_strength=np.array([0.5]),
                                      region_mapping=rm, n_rois=n_rois, n_vertices=n_verts)
    model = getattr(models, model_name)()
    sn = Subnetwork(name="s", model=model, scheme=integrators.HeunDeterministic(dt=dt), nnodes=n_verts,
                    local_connectivity=lcp, surface_region_mapping=rm, n_rois=n_rois, n_vertices=n_verts)
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                          monitors=[monitors.TemporalAverage(period=0.5)], simulation_length=5.0, backend="cpp")
    sim.configure()
    rng = np.random.RandomState(3)
    lo_hi = [model.state_variable_range[v] for v in model.state_variables]
    ic = np.stack([rng.uniform(lo, hi, (n_verts, 1)) for lo, hi in lo_hi])
    rep = compare_cpp(sim, [ic], isolated=True, rtol_cpp=5e-3)
    assert rep.passed, f"{model_name}:\n{rep.summary()}"


def test_sidecar_name_is_honoured_and_script_runs_after_save(tmp_path):
    """emit(sidecar_path=...) bakes a name; save() to a different stem must still work."""
    rng = np.random.RandomState(1)
    n, dt = 20, 0.1
    w = rng.uniform(0, 0.1, (n, n)) * (rng.rand(n, n) < 0.3)
    np.fill_diagonal(w, 0.0)
    sn = Subnetwork(name="b", model=models.Generic2dOscillator(), scheme=integrators.HeunDeterministic(dt=dt), nnodes=n)
    w_s, l_s = _dense_to_csr(w, np.where(w > 0, 10.0, 0.0))
    sn.projections = [create_intra_projection(sn, "V", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.Linear(a=0.05))]
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]), monitors=[monitors.Raw()],
                          simulation_length=2.0, backend="python")
    sim.configure()
    ic = rng.uniform(-0.5, 0.5, (2, n, 1))
    script = emit(sim, [ic], sidecar_path=tmp_path / "chosen_name.npz")
    assert script.sidecar_name == "chosen_name.npz"
    out = script.save(tmp_path / "different_stem.py")
    assert (tmp_path / "chosen_name.npz").exists()
    proc = subprocess.run([sys.executable, "-I", str(out), str(tmp_path / "o.npz")],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_generated_script_run_and_report_serialisation():
    nets, ics = _make_two_subnet_nets()
    sim = MosaicSimulator(nets=nets, monitors=[monitors.TemporalAverage(period=1.0)], simulation_length=3.0, backend="python")
    sim.configure()
    script = emit(sim, ics)
    trajs, outs = script.run({"cortex": ics[0], "thalamus": ics[1]})
    assert set(trajs) == {"cortex", "thalamus"}
    assert len(outs) == 1
    if has_cpp():
        rep = compare_cpp(sim, ics, isolated=False)
        d = rep.to_dict()
        assert "source" not in d
        assert d["passed"] is True
        assert d["monitors"][0]["kind"] == "TemporalAverage"


@requires_cpp
def test_models_with_math_module_spellings_generate_and_match_cpp():
    """Regression: ``math.exp``/``math.tanh`` used to be emitted verbatim (NameError at run time)."""
    dt = 0.05
    for name in ("ReducedWongWangExcInh", "LarterBreakspear"):
        model = getattr(models, name)()
        sn = Subnetwork(name="s", model=model, scheme=integrators.HeunDeterministic(dt=dt), nnodes=2)
        sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                              monitors=[monitors.TemporalAverage(period=0.5)], simulation_length=4.0, backend="cpp")
        sim.configure()
        rng = np.random.RandomState(8)
        ic = np.stack([rng.uniform(*model.state_variable_range[v], (2, 1)) for v in model.state_variables])
        rep = compare_cpp(sim, [ic], isolated=True, rtol_cpp=5e-3)
        assert rep.passed, f"{name}:\n{rep.summary()}"


def test_emit_without_initial_conditions_still_produces_a_runnable_script(tmp_path):
    """Regression: __main__ referenced INITIAL_STATE even when no initial conditions were given."""
    nets, _ = _make_two_subnet_nets()
    sim = MosaicSimulator(nets=nets, monitors=[monitors.TemporalAverage(period=1.0)],
                          simulation_length=2.0, backend="python")
    sim.configure()
    script = emit(sim)
    assert "INITIAL_STATE = {" in script
    out = script.save(tmp_path / "noic.py")
    proc = subprocess.run([sys.executable, "-I", str(out), str(tmp_path / "o.npz")],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Parity-review follow-ups: integrators, RawVoi, wiring drift, ProgressLogger
# ---------------------------------------------------------------------------

def _classic_ring(model, integrator, mons, *, sim_len=10.0, coupling=None):
    w = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.1, 0.2, 0.0]])
    tl = np.where(w > 0, np.array([[0, 12, 20], [16, 0, 8], [10, 14, 0]], float), 0.0)
    conn = Connectivity(weights=w, tract_lengths=tl, speed=np.array([4.0]),
                        region_labels=np.array(["r0", "r1", "r2"]), centres=np.zeros((3, 3)))
    conn.configure()
    nvar = len(model.state_variables)
    ic = np.random.RandomState(4).uniform(-0.5, 0.5, (1, nvar, 3, 1))
    sim = classic_sim.Simulator(
        model=model, connectivity=conn,
        coupling=coupling or classic_coupling.Linear(a=np.array([0.1])),
        integrator=integrator, monitors=mons, initial_conditions=ic,
        simulation_length=sim_len, backend="cpp")
    sim.configure()
    return sim


@requires_cpp
def test_rk4_and_identity_integrators_match_cpp_and_python():
    dt = 0.1
    rk4 = _classic_ring(models.Generic2dOscillator(a=np.array([-1.5])),
                        integrators.RungeKutta4thOrderDeterministic(dt=dt),
                        (monitors.Raw(), monitors.TemporalAverage(period=1.0)))
    rep = compare_cpp(rk4, also_python=True, rtol_py=1e-6)
    assert rep.passed, rep.summary()
    ident = _classic_ring(models.Linear(gamma=np.array([-0.5])), integrators.Identity(dt=dt),
                          (monitors.Raw(),), sim_len=3.0)
    rep = compare_cpp(ident, also_python=True, rtol_py=1e-6)
    assert rep.passed, rep.summary()


def test_unsupported_integrators_and_per_stage_rk4_refuse_clearly():
    from tvb.simulator.backend.numpy_ref import lower_simulator

    veq = _classic_ring(models.Generic2dOscillator(), integrators.VODEStochastic(dt=0.1) if hasattr(integrators, "VODEStochastic")
                        else integrators.HeunDeterministic(dt=0.1), (monitors.Raw(),))
    if isinstance(veq.integrator, integrators.HeunDeterministic):
        pytest.skip("VODE integrators unavailable")
    with pytest.raises(NotImplementedError, match="Unsupported integrator"):
        lower_simulator(veq)
    rk4 = _classic_ring(models.Generic2dOscillator(), integrators.RungeKutta4thOrderDeterministic(dt=0.1), (monitors.Raw(),))
    rk4.backend = "python"
    with pytest.raises(ValueError, match="per_stage"):
        lower_simulator(rk4, coupling_schedule="per_stage")


def test_classic_rawvoi_records_only_its_selected_variables():
    """C++ rejects classic RawVoi, so the oracle here is the pure-Python classic simulator."""
    model = models.Generic2dOscillator(variables_of_interest=("V", "W"))
    sim = classic_sim.Simulator(
        model=model,
        connectivity=Connectivity(
            weights=np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.1, 0.2, 0.0]]),
            tract_lengths=np.zeros((3, 3)),
            speed=np.array([4.0]),
            region_labels=np.array(["r0", "r1", "r2"]),
            centres=np.zeros((3, 3)),
        ),
        coupling=classic_coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(monitors.RawVoi(variables_of_interest=np.array([1])),),
        initial_conditions=np.random.RandomState(4).uniform(-0.5, 0.5, (1, 2, 3, 1)),
        simulation_length=3.0,
        backend="python",
    ).configure()
    (t_g, y_g), = run(sim)
    (t_p, y_p), = sim.run()
    assert y_g.shape[1] == 1  # one variable, not both
    np.testing.assert_allclose(t_g, t_p)
    np.testing.assert_allclose(y_g.reshape(y_p.shape), y_p, rtol=1e-6, atol=1e-9)


def test_progress_logger_is_refused_not_silently_dropped():
    conn = Connectivity(
        weights=np.zeros((2, 2)),
        tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["r0", "r1"]),
        centres=np.zeros((2, 3)),
    )
    conn.configure()
    sim = classic_sim.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(monitors.Raw(), monitors.ProgressLogger()),
        simulation_length=1.0,
        backend="python",
    ).configure()
    with pytest.raises(NotImplementedError, match="ProgressLogger"):
        emit(sim)


def test_local_coupling_table_matches_the_cpp_codegen_table():
    """numpy_ref keeps its own copy of the local-coupling wiring; fail if it drifts from dfungen's."""
    from tvb.simulator.backend.cpp import dfungen
    from tvb.simulator.backend.numpy_ref.lowering import _LOCAL_COUPLING_WIRING

    spec = dfungen._LOCAL_COUPLING_SPEC
    assert set(spec) == set(_LOCAL_COUPLING_WIRING), set(spec) ^ set(_LOCAL_COUPLING_WIRING)
    for name, ref in spec.items():
        sources, wiring = _LOCAL_COUPLING_WIRING[name]
        assert len(sources) == ref["n_channels"], name
        for key in ("add_cvar", "add_param", "svar_subst"):
            assert wiring.get(key, {}) == ref.get(key, {}), (name, key)
        post = dict(wiring.get("post_add_dx", {}))
        if "post_add_sin_lc0_svar" in ref:  # numpy_ref spells this as a plain dx addend
            assert post == {ref["post_add_sin_lc0_svar"]: "sin(lc_0)"}, name
        else:
            assert post == ref.get("post_add_dx", {}), (name, "post_add_dx")


# ---------------------------------------------------------------------------
# Stage 1A regression & edge-case coverage (works with or without _cpp)
# ---------------------------------------------------------------------------

def test_spatial_parameters_1mode_multimode_and_sidecar(tmp_path):
    dt = 0.05
    # 1) 1-mode spatial parameter (4 nodes)
    a_1m = np.array([-2.2, -1.8, -1.4, -1.0])
    sn1 = Subnetwork(name="s1", model=models.Generic2dOscillator(a=a_1m),
                     scheme=integrators.HeunDeterministic(dt=dt), nnodes=4)
    sim1 = MosaicSimulator(nets=NetworkSet(subnets=[sn1], projections=[]),
                           monitors=[monitors.Raw()], simulation_length=0.5, backend="python")
    sim1.configure()
    ic1 = np.random.RandomState(7).uniform(-0.5, 0.5, (2, 4, 1))
    (t_g, y_g), = run(sim1, [ic1])
    (t_p, y_p), = sim1.run(initial_conditions=[ic1])
    np.testing.assert_allclose(y_g, y_p[..., 0], rtol=1e-7, atol=1e-10)
    if has_cpp():
        rep = compare_cpp(sim1, [ic1], also_python=True, isolated=False)
        assert rep.passed, rep.summary()

    # 2) Multi-mode mm=True where 1-mode subnet has n_nodes == partner.n_modes (3 == 3)
    # and another subnet has (n_nodes, n_modes) non-uniform spatial parameters
    m_lin = models.Linear(gamma=np.array([[-0.5, -0.3, -0.2], [-0.4, -0.2, -0.1]]))
    m_lin.number_of_modes = 3
    sn_lin = Subnetwork(name="mm_lin", model=m_lin, scheme=integrators.HeunDeterministic(dt=dt), nnodes=2)
    sn_g2 = Subnetwork(name="g2", model=models.Generic2dOscillator(a=np.array([-2.0, -1.5, -1.0])),
                       scheme=integrators.HeunDeterministic(dt=dt), nnodes=3)
    sim_mm = MosaicSimulator(nets=NetworkSet(subnets=[sn_lin, sn_g2], projections=[]),
                             monitors=[monitors.Raw()], simulation_length=0.5, backend="numpy_ref")
    ics_mm = [np.full((1, 2, 3), 0.2), np.full((2, 3, 1), 0.1)]
    src_mm = sim_mm.to_numpy(initial_conditions=ics_mm)
    assert "[-2.0], [-1.5], [-1.0]" in src_mm or "[[-2.0], [-1.5], [-1.0]]" in src_mm
    out_mm = sim_mm.run(initial_conditions=ics_mm)
    assert out_mm[0][1].shape == (10, 1, 5, 1)

    # 3) > inline_limit spatial parameter offloaded to module-level P_<sn>_<k> = _DATA[...]
    a_big = np.linspace(-2.5, -1.0, 20)
    sn_big = Subnetwork(name="big", model=models.Generic2dOscillator(a=a_big),
                        scheme=integrators.HeunDeterministic(dt=dt), nnodes=20)
    sim_big = MosaicSimulator(nets=NetworkSet(subnets=[sn_big], projections=[]),
                              monitors=[monitors.Raw()], simulation_length=0.25, backend="python")
    sim_big.configure()
    ic_big = np.random.RandomState(9).uniform(-0.3, 0.3, (2, 20, 1))
    sc_file = tmp_path / "sp_sidecar.npz"
    sc_script = emit(sim_big, [ic_big], inline_limit=8, sidecar_path=sc_file)
    assert "P_big_a = _DATA['P_big_a']" in sc_script
    assert "with np.load(" in sc_script
    assert sc_file.exists()
    _, outs_sc = sc_script.run({"big": ic_big}, isolated=True)
    (t_pb, y_pb), = sim_big.run(initial_conditions=[ic_big])
    np.testing.assert_allclose(outs_sc[0][1], y_pb[..., 0], rtol=1e-7, atol=1e-10)


def test_numpy_ref_backend_direct(tmp_path):
    sn = Subnetwork(name="ctx", model=models.Generic2dOscillator(a=np.array([-1.5])),
                    scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                          monitors=[monitors.Raw()], simulation_length=1.0, backend="python")
    sim.configure()
    ic = np.full((2, 2, 1), 0.2)
    be = NumpyRefBackend(inline_limit=8, isolated=True)
    script = be.emit(sim, [ic])
    assert isinstance(script, GeneratedScript)
    written = be.write(sim, tmp_path / "direct_ref.py", [ic])
    assert (tmp_path / "direct_ref.py").exists()
    assert isinstance(written, GeneratedScript)
    (t_g, y_g), = be.run(sim, [ic])
    (t_p, y_p), = sim.run(initial_conditions=[ic])
    np.testing.assert_allclose(y_g, y_p[..., 0], rtol=1e-7, atol=1e-10)
    if has_cpp():
        rep = be.compare_cpp(sim, [ic])
        assert rep.passed


@pytest.mark.parametrize(
    "bad_expr",
    [
        "eval('1+1')",
        "exec('x=1')",
        "open('/etc/passwd')",
        "getattr(x, '__dict__')",
        "chr(65)",
        "np.fromfile('foo')",
        "np.load('foo.npy')",
    ],
)
def test_sanitizer_rejects_unsafe_calls(bad_expr):
    from tvb.simulator.backend.numpy_ref import _translate_expr

    with pytest.raises(NotImplementedError):
        _translate_expr(bad_expr)


def test_sanitizer_rejects_unsafe_helper_signature():
    from tvb.simulator.backend.numpy_ref._exprs import _validate_helper_signature

    for bad_hn, bad_args in [
        ("ok\ndef evil()", "x"),
        ("__dunder__", "x"),
        ("h", "x=open('/tmp')"),
        ("h", "*args"),
        ("h", "x: int"),
    ]:
        with pytest.raises(NotImplementedError):
            _validate_helper_signature(bad_hn, bad_args)


def test_non_identifier_and_reserved_subnet_names():
    dt = 0.1
    # 1) Valid identifiers that collide with reserved simulate()/math locals ("step", "obs", "pi")
    s_step = Subnetwork(name="step", model=models.Generic2dOscillator(),
                        scheme=integrators.HeunDeterministic(dt=dt), nnodes=2)
    s_obs = Subnetwork(name="obs", model=models.Linear(gamma=np.array([-0.5])),
                       scheme=integrators.HeunDeterministic(dt=dt), nnodes=2)
    s_pi = Subnetwork(name="pi", model=models.Linear(gamma=np.array([-0.4])),
                      scheme=integrators.HeunDeterministic(dt=dt), nnodes=2)
    w = sp.csr_matrix([[0.1, 0.2], [0.2, 0.1]])
    p1 = create_inter_projection(s_step, s_obs, "V", "x", weights=w, scale=0.2, coupling=mc.Linear(a=0.1))
    p2 = create_inter_projection(s_obs, s_pi, "x", "x", weights=w, scale=0.1, coupling=mc.Linear(a=0.1))
    sim = MosaicSimulator(nets=NetworkSet(subnets=[s_step, s_obs, s_pi], projections=[p1, p2]),
                          monitors=[monitors.TemporalAverage(period=0.5)], simulation_length=1.0, backend="numpy_ref")
    ics = [np.full((2, 2, 1), 0.1), np.full((1, 2, 1), 0.2), np.full((1, 2, 1), 0.3)]
    script = sim.to_numpy(initial_conditions=ics)
    assert "'step':" in script
    assert "'obs':" in script
    assert "'pi':" in script
    trajs, outs = script.run({"step": ics[0], "obs": ics[1], "pi": ics[2]}, isolated=True)
    assert set(trajs) == {"step", "obs", "pi"}
    out_npref = sim.run(initial_conditions=ics)
    assert out_npref[0][1].shape == (2, 1, 6, 1)

    # 2) Arbitrary non-identifier & Python keyword names after NetworkSet creation ->
    # sanitized identifiers internally while preserving orig_name keys externally
    s_step.name = "cortex-left (v1)"
    s_obs.name = "for"
    script2 = emit(sim, ics)
    assert "'cortex-left (v1)':" in script2
    assert "'for':" in script2
    trajs2, _ = script2.run({"cortex-left (v1)": ics[0], "for": ics[1], "pi": ics[2]}, isolated=True)
    assert set(trajs2) == {"cortex-left (v1)", "for", "pi"}


def test_ensure_configured_preserves_classic_and_configures_mosaic():
    conn = Connectivity(
        weights=np.array([[0.0, 0.3], [0.3, 0.0]]),
        tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["a", "b"]),
        centres=np.zeros((2, 3)),
    )
    conn.configure()
    # Unconfigured classic Simulator -> to_numpy auto-configures it
    sim_unconf = classic_sim.Simulator(
        model=models.Generic2dOscillator(), connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(monitors.Raw(),), simulation_length=0.5, backend="python",
    )
    assert getattr(sim_unconf, "current_state", None) is None
    src = sim_unconf.to_numpy()
    assert sim_unconf.current_state is not None
    assert "def simulate(" in src

    # Already-configured classic Simulator -> state and RNG are NOT clobbered
    nz = noise.Additive(nsig=np.array([0.05]), noise_seed=123)
    sim_conf = classic_sim.Simulator(
        model=models.Generic2dOscillator(), connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunStochastic(dt=0.1, noise=nz),
        monitors=(monitors.Raw(),), simulation_length=0.5, backend="python",
    ).configure()
    sim_conf.current_state[:] = 0.42
    sim_conf.integrator.noise.random_stream.normal(size=10)
    snap_state = sim_conf.current_state.copy()
    snap_rng = sim_conf.integrator.noise.random_stream.get_state()[1].copy()
    _ = sim_conf.to_numpy()
    np.testing.assert_array_equal(sim_conf.current_state, snap_state)
    np.testing.assert_array_equal(sim_conf.integrator.noise.random_stream.get_state()[1], snap_rng)
    if has_cpp():
        _ = sim_conf.compare_cpp()

    # Unconfigured MosaicSimulator -> msim.to_numpy() auto-configures cleanly
    sn = Subnetwork(name="c", model=models.Generic2dOscillator(),
                    scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    msim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                           monitors=[monitors.Raw()], simulation_length=0.5, backend="python")
    assert not msim._configured
    assert "def simulate(" in msim.to_numpy()
    assert msim._configured


def test_mosaic_simulator_numpy_ref_4d_empty_and_philox_no_overflow():
    sn = Subnetwork(
        name="ctx", model=models.Generic2dOscillator(),
        scheme=integrators.HeunStochastic(
            dt=0.1, noise=noise.Additive(nsig=np.array([0.01]), noise_seed=7)
        ),
        nnodes=3,
    )
    sn.add_monitor(monitors.TemporalAverage(period=1.0))  # period > sim_len -> empty local recorder
    sim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=1.0)],
        simulation_length=0.5,
        backend="numpy_ref",
        rng_mode="philox",
    )
    ic = [np.zeros((2, 3, 1))]
    with np.errstate(over="raise"):
        outs = sim.run(initial_conditions=ic)
    assert outs[0][1].shape == (5, 1, 3, 1)  # Raw expanded to 4-D
    assert outs[1][1].shape == (0, 1, 3, 1)  # empty global Monitor is 4-D
    loc_t, loc_d = sn.recorded[0]
    assert loc_t.shape == (0,)
    assert loc_d.shape == (0, 1, 3, 1)


def test_omitted_or_zero_lengths_and_string_cvar_projections():
    w = sp.csr_matrix([[0.0, 0.3], [0.2, 0.0]])
    ip = create_intra_projection(
        Subnetwork(name="tmp", model=models.Generic2dOscillator(),
                   scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2),
        "V", "V", weights=w, lengths=None,
    )
    assert ip.lengths.nnz == 0 or np.all(ip.lengths.data == 0)

    from tvb.simulator.mosaic.intra_projection import IntraProjection

    raw_ip = IntraProjection(weights=w, source_cvar="V", target_cvar="V", scale=0.2)
    s1 = Subnetwork(name="s1", model=models.Generic2dOscillator(),
                    scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2,
                    node_indices=np.array([0, 1]), projections=[raw_ip])
    s2 = Subnetwork(name="s2", model=models.Linear(gamma=np.array([-0.5])),
                    scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2,
                    node_indices=np.array([2, 3]))
    ep = create_inter_projection(
        s1, s2, "V", "x", weights=w, lengths=0.0,
        coupling=mc.Linear(a=0.1), mode_map=np.array([[0.5]], dtype=float),
    )
    assert ep.mode_map.dtype == np.float64
    assert float(ep.mode_map[0, 0]) == 0.5
    sim_np = MosaicSimulator(nets=NetworkSet(subnets=[s1, s2], projections=[ep]),
                             monitors=[monitors.Raw()], simulation_length=0.5, backend="numpy_ref")
    sim_py = MosaicSimulator(nets=NetworkSet(subnets=[s1, s2], projections=[ep]),
                             monitors=[monitors.Raw()], simulation_length=0.5, backend="python")
    ics = [np.full((2, 2, 1), 0.1), np.full((1, 2, 1), 0.2)]
    out_np = sim_np.run(initial_conditions=ics)
    out_py = sim_py.run(initial_conditions=ics)
    np.testing.assert_allclose(out_np[0][1], out_py[0][1], rtol=1e-7, atol=1e-10)


def test_duck_typed_neural_ode_nlc_without_local_connectivity():
    class NeuralODE(models.Model):
        """Minimal duck-typed NeuralODE exercising n_lc > 0 with lc_mat=None."""
        _ui_name = "NeuralODE"
        state_variables = ("a", "b")
        variables_of_interest = ("a", "b")
        state_variable_range = {"a": [-1.0, 1.0], "b": [-1.0, 1.0]}
        cvar = np.array([0], dtype=int)
        stvar = np.array([0], dtype=int)
        coupling_terms = ("c_0",)
        number_of_modes = 1
        nvar = 2
        _nvar = 2
        _nintvar = 2
        state_variable_dfuns = {}
        layer_dims = (4, 2)
        activation = "tanh"
        leaky_slope = 0.01
        n_cvar = 1
        n_lc_channels = 2
        in_mean = None
        in_inv_std = None
        out_scale = None
        out_bias = None
        param_names = ()

        def configure(self):
            return self

        def unpack_layers(self):
            return [(np.full((2, 5), 0.1), np.zeros(2))]

        def pack_conditioning_params(self, n_nodes):
            return np.zeros((n_nodes, 0))

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return np.zeros_like(state_variables)

    m = NeuralODE()
    sn = Subnetwork(name="nod", model=m, scheme=integrators.HeunDeterministic(dt=0.1), nnodes=3)
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                          monitors=[monitors.Raw()], simulation_length=0.3, backend="python")
    sim.configure()
    ic = [np.full((2, 3, 1), 0.2)]
    script = emit(sim, ic)
    assert "LC_nod" not in script
    assert "np.zeros((1, _x[0].size))" in script
    (t_g, y_g), = run(sim, ic)
    assert y_g.shape == (3, 2, 3)
    assert np.all(np.isfinite(y_g))


def test_generated_script_run_isolated_custom_ics_and_no_main():
    sn = Subnetwork(name="ctx", model=models.Generic2dOscillator(a=np.array([-1.5])),
                    scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                          monitors=[monitors.Raw()], simulation_length=0.5, backend="python")
    sim.configure()
    ic1 = np.full((2, 2, 1), 0.1)
    ic2 = np.full((2, 2, 1), 0.4)
    script_main = emit(sim, [ic1], include_main=True)
    script_nomain = emit(sim, include_main=False)
    assert "if __name__" not in script_nomain
    _, outs_main = script_main.run({"ctx": ic2}, isolated=True)
    _, outs_nomain = script_nomain.run({"ctx": ic2}, isolated=True)
    (t_direct, y_direct), = run(sim, [ic2])
    np.testing.assert_allclose(outs_main[0][1], y_direct, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(outs_nomain[0][1], y_direct, rtol=1e-12, atol=1e-12)
    assert not np.allclose(outs_main[0][1][0], ic1[:, :, 0])


def test_voi_subsetting_bold_region_roi_and_multi_bw():
    # 1) BoldRegionROI raises NotImplementedError
    sn_brr = Subnetwork(name="brr", model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
                        scheme=integrators.HeunDeterministic(dt=1.0), nnodes=2)
    sim_brr = MosaicSimulator(nets=NetworkSet(subnets=[sn_brr], projections=[]),
                              monitors=[monitors.BoldRegionROI(period=2.0)], simulation_length=4.0, backend="python")
    sim_brr.configure()
    with pytest.raises(NotImplementedError, match="BoldRegionROI"):
        emit(sim_brr)

    # 2) voi_sel across SubSample, TemporalAverage, GlobalAverage, SpatialAverage, Bold
    conn = Connectivity(
        weights=np.zeros((2, 2)), tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["a", "b"]), centres=np.zeros((2, 3)),
    )
    conn.configure()
    sim_voi = classic_sim.Simulator(
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        connectivity=conn, coupling=classic_coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=1.0),
        monitors=(
            monitors.SubSample(period=2.0, variables_of_interest=np.array([1])),
            monitors.TemporalAverage(period=2.0, variables_of_interest=np.array([1])),
            monitors.GlobalAverage(period=2.0, variables_of_interest=np.array([1])),
            monitors.SpatialAverage(period=2.0, variables_of_interest=np.array([1]),
                                    spatial_mask=np.array([0, 1])),
            monitors.Bold(period=10.0, variables_of_interest=np.array([1])),
        ),
        simulation_length=10.0, backend="python",
    ).configure()
    outs_g = run(sim_voi)
    outs_p = sim_voi.run()
    for (t_g, y_g), (t_p, y_p) in zip(outs_g, outs_p):
        assert y_g.shape[1] == 1
        np.testing.assert_allclose(t_g, t_p, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(y_g.reshape(y_p.shape), y_p, rtol=1e-6, atol=1e-9)

    # 3) Multiple BalloonWindkessel monitors with distinct parameters emit separate step helpers
    sn = Subnetwork(name="bw", model=models.Generic2dOscillator(),
                    scheme=integrators.HeunDeterministic(dt=1.0), nnodes=2)
    bw1 = monitors.BalloonWindkessel(period=20.0, drive_baseline=0.0, drive_scale=0.5)
    bw2 = monitors.BalloonWindkessel(period=20.0, drive_baseline=0.0, drive_scale=0.5)
    bw2.transit_time_s = 1.80
    sim_bw = MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]),
                             monitors=[bw1, bw2], simulation_length=40.0, backend="numpy_ref")
    script_bw = sim_bw.to_numpy(initial_conditions=[np.full((2, 2, 1), 0.3)])
    assert "def bw_step_10ms(" in script_bw
    assert "def bw_step_10ms_2(" in script_bw
    res_bw = sim_bw.run(initial_conditions=[np.full((2, 2, 1), 0.3)])
    assert not np.allclose(res_bw[0][1], res_bw[1][1])
