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
Test monitors for specific properties such as default periods, correct
handling of projection matrices, etc.

.. moduleauthor:: Paula Sanz Leon <paula@tvb.invalid>
.. moduleauthor:: Marmaduke Woodman <marmaduke.woodman@univ-amu.fr>

"""

import numpy
from tvb.datatypes.surfaces import CorticalSurface
from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import sensors
from tvb.simulator import monitors, models, coupling, integrators, noise, simulator
from tvb.datatypes import connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.projections import ProjectionSurfaceEEG
from tvb.datatypes.sensors import SensorsInternal


class TestMonitors(BaseTestCase):
    """
    Define test cases for monitors:
        - initialise each class
        - check default parameters (period)
        -
    """

    default_period = 0.9765625  # 1024Hz

    def test_monitor_raw(self):
        monitors.Raw()

    def test_monitor_rawvoi(self):
        monitors.RawVoi()

    def test_monitor_tavg(self):
        monitor = monitors.TemporalAverage()
        assert monitor.period == self.default_period

    def test_monitor_afferentcoupling(self):
        monitors.AfferentCoupling()

    def test_monitor_afferentcouplingtavg(self):
        monitors.AfferentCouplingTemporalAverage()

    def test_monitor_gavg(self):
        monitor = monitors.GlobalAverage()
        assert monitor.period == self.default_period

    def test_monitor_savg(self):
        monitor = monitors.SpatialAverage()
        assert monitor.period == self.default_period

    def test_monitor_subsample(self):
        monitor = monitors.SubSample()
        assert monitor.period == self.default_period

    def test_monitor_eeg(self):
        monitor = monitors.EEG()
        assert monitor.period == self.default_period

    def test_monitor_meg(self):
        monitor = monitors.MEG()
        assert monitor.period == self.default_period

    def test_monitor_stereoeeg(self):
        """
        This has to be verified.
        """
        monitor = monitors.iEEG()
        monitor.sensors = sensors.SensorsInternal.from_file()
        assert monitor.period == self.default_period

    def test_monitor_bold(self):
        """
        This has to be verified.
        """
        monitor = monitors.Bold()
        assert monitor.period == 2000.0


class TestMonitorsConfiguration(BaseTestCase):
    """
    Configure Monitors

    """

    def test_monitor_bold(self):
        """
        This has to be verified.
        """
        monitor = monitors.Bold()
        assert monitor.period == 2000.0


class TestProjectionMonitorsWithSubcorticalRegions(BaseTestCase):
    """
    Cortical surface with subcortical regions, sEEG, EEG & MEG, using a stochastic
    integration. This test verifies the shapes of the projection matrices, and
    indirectly covers region mapping, etc.

    """

    # hard code parameters to smoke test
    speed = 4.0
    period = 1e3 / 1024.0  # 1024 Hz
    coupling_a = numpy.array([0.014])
    n_regions = 192

    def test_surface_sim_with_projections(self):

        # Setup Simulator obj
        oscillator = models.Generic2dOscillator()
        white_matter = connectivity.Connectivity.from_file('connectivity_%d.zip' % (self.n_regions,))
        white_matter.speed = numpy.array([self.speed])
        white_matter_coupling = coupling.Difference(a=self.coupling_a)
        heunint = integrators.HeunStochastic(
            dt=2 ** -4,
            noise=noise.Additive(nsig=numpy.array([2 ** -10, ]))
        )
        mons = (
            monitors.EEG.from_file(period=self.period),
            monitors.MEG.from_file(period=self.period),
            # monitors.iEEG.from_file(period=self.period),
            # SEEG projection data is not part of tvb-data on Pypi, thus this can not work generic
        )
        local_coupling_strength = numpy.array([2 ** -10])
        region_mapping = RegionMapping.from_file('regionMapping_16k_%d.txt' % (self.n_regions,))
        region_mapping.surface = CorticalSurface.from_file()
        default_cortex = Cortex.from_file()
        default_cortex.region_mapping_data = region_mapping
        default_cortex.coupling_strength = local_coupling_strength
        default_cortex.region_mapping_data.connectivity = white_matter

        sim = simulator.Simulator(model=oscillator, connectivity=white_matter, coupling=white_matter_coupling,
                                  integrator=heunint, monitors=mons, surface=default_cortex)

        with numpy.errstate(all='ignore'):
            sim.configure()

        # check configured simulation connectivity attribute
        conn = sim.connectivity
        assert conn.number_of_regions == self.n_regions
        assert conn.speed == self.speed

        # test monitor properties
        lc_n_node = sim.surface.local_connectivity.matrix.shape[0]
        for mon in sim.monitors:
            assert mon.period == self.period
            n_sens, g_n_node = mon.gain.shape
            assert g_n_node == sim.number_of_nodes
            assert n_sens == mon.sensors.number_of_sensors
            assert lc_n_node == g_n_node

        # check output shape
        ys = {}
        mons = 'eeg meg seeg'.split()
        for key in mons:
            ys[key] = []
        for data in sim(simulation_length=3.0):
            for key, dat in zip(mons, data):
                if dat:
                    _, y = dat
                    ys[key].append(y)
        for mon, key in zip(sim.monitors, mons):
            ys[key] = numpy.array(ys[key])
            assert ys[key].shape[2] == mon.gain.shape[0]


class TestProjectionMonitorsWithNoSubcortical(TestProjectionMonitorsWithSubcorticalRegions):
    """
    Idem. but with the 76 regions connectivity, where no sub-cortical regions are included
    """
    n_regions = 76


class TestAllAnalyticWithSubcortical(BaseTestCase):
    """Test correct gain matrix shape for all analytic with subcortical nodes."""

    def _build_test_sim(self):
        sim = simulator.Simulator(
            connectivity=connectivity.Connectivity.from_file('connectivity_192.zip'),
            monitors=(monitors.iEEG(
                sensors=SensorsInternal.from_file(),
                region_mapping=RegionMapping.from_file('regionMapping_16k_192.txt')
            ),)
        ).configure()
        return sim

    def _build_test_sim_eeg(self):
        eeg_monitor = monitors.EEG()
        eeg_monitor.sensors = sensors.SensorsEEG.from_file()
        eeg_monitor.region_mapping = RegionMapping.from_file('regionMapping_16k_192.txt')
        eeg_monitor.projection = ProjectionSurfaceEEG.from_file()

        sim = simulator.Simulator(
                connectivity=connectivity.Connectivity.from_file('connectivity_192.zip'),
                monitors=[eeg_monitor],
                simulation_length=100
        ).configure()
        return sim

    def test_gain_size(self):
        sim = self._build_test_sim()
        ieeg = sim.monitors[0]  # type: SensorsInternal
        n_sens, n_reg = ieeg.gain.shape
        assert ieeg.sensors.locations.shape[0] == n_sens
        assert sim.connectivity.number_of_regions == n_reg

    def test_gain_config_idempotent(self):
        "Check that rerunning the config doesn't increase matrix size"
        sim = self._build_test_sim_eeg()
        eeg, = sim.monitors
        eeg: monitors.EEG
        initial_gain_shape = eeg.gain.shape
        eeg.config_for_sim(sim)
        reconfig_gain_shape = eeg.gain.shape
        assert initial_gain_shape == reconfig_gain_shape
        eeg.config_for_sim(sim)
        rereconfig_gain_shape = eeg.gain.shape
        assert reconfig_gain_shape == rereconfig_gain_shape

    def test_gain_order(self):
        conn = connectivity.Connectivity()
        conn.generate_surrogate_connectivity(4)
        conn.centres /= 100.0
        conn.cortical = numpy.array([1, 0, 1, 1], numpy.bool_)
        seeg_sensors = SensorsInternal(
            locations=conn.centres,
            labels=conn.region_labels)
        region_mapping = RegionMapping(
            array_data=numpy.r_[:conn.number_of_regions],
            connectivity=conn)
        seeg_monitor = monitors.iEEG(
            sensors=seeg_sensors,
            region_mapping=region_mapping,
            )
        sim = simulator.Simulator(
            connectivity=conn,
            monitors=[seeg_monitor],
        )
        sim.configure()
        # NB: each sensor above is on one node, in same order
        # they must create NaN values in gain matrix
        # we zero NaNs
        # order of zeros by tell us order of node-sensor pairs
        zero_mask = seeg_monitor.gain == 0.0
        row, col = numpy.where(zero_mask)
        assert (row == col).all()


class TestSVEEG(BaseTestCase):
    "Test use of multiple state variables in monitors."

    def _build_test_sim_eeg(self):
        import numpy as np

        conn = connectivity.Connectivity.from_file()
        conn.speed = np.r_[70.0]
        cfun = coupling.Linear(a=np.r_[0.2], b = np.r_[0.0])

        eeg = monitors.EEG.from_file()
        eeg.period = 1.0
        eeg.variables_of_interest = np.r_[0]
        sim = simulator.Simulator(
            model=models.ReducedSetHindmarshRose(),
            integrator=integrators.HeunDeterministic(dt=0.0122),
            connectivity=conn,
            coupling=cfun,
            monitors=(eeg,),
            simulation_length=10.0
        )
        return sim

    def test_config_run(self):
        sim = self._build_test_sim_eeg()
        sim.configure()
        (_, d),  = sim.run()
        assert d.shape[2] == 65

    def test_bold_region_roi_nonzero_single_voi(self):
        state = numpy.ones((2, 4, 1), dtype=numpy.float64)
        state[0] = 10.0
        state[1] = 2.0

        mon = monitors.BoldRegionROI(
            period=4.0, hrf_length=20.0, variables_of_interest=numpy.array([1])
        )
        mon._config_dt(1.0)
        mon.voi = numpy.array([1])
        mon.compute_hrf()
        mon._config_stock(len(mon.voi), 4, 1)
        mon.region_mapping = numpy.array([0, 0, 1, 1])
        mon.no_regions = 2

        out = None
        for step in range(1, 5):
            out = mon.sample(step, state)
        assert out is not None
        _, data = out
        assert data.shape == (1, 2, 1)
        assert numpy.all(numpy.isfinite(data))


def test_monitors_bold_hrf_length_matches_stock_steps():
    """Bold.compute_hrf and _extract_bold_hrf_kernel must emit exactly _stock_steps HRF taps."""
    from tvb.simulator.backend.cpp.ir_adapters import _extract_bold_hrf_kernel

    mon = monitors.Bold(period=4.0, hrf_length=16100.0)
    mon._config_dt(1.0)
    mon.voi = numpy.array([0])
    mon.compute_hrf()
    mon._config_stock(1, 2, 1)

    assert len(mon._stock_time) == mon._stock_steps
    assert mon.hemodynamic_response_function.shape == (1, mon._stock_steps)

    # Ensure unconfigured fallback in ir_adapters also emits exact stock_steps taps
    unconfigured = monitors.Bold(period=4.0, hrf_length=16100.0)
    hrf_cpp, _ = _extract_bold_hrf_kernel(unconfigured, dt_fallback=1.0)
    assert hrf_cpp.shape == (mon._stock_steps,)

    # Sampling must succeed without shape mismatch
    state = numpy.zeros((2, 2, 1), dtype=numpy.float64)
    out = None
    for step in range(1, 5):
        out = mon.sample(step, state)
    assert out is not None
    assert out[1].shape == (1, 2, 1)


def test_projection_surface_sim_without_monitor_region_mapping():
    """Projection.rmap setter must accept surf.region_mapping when monitor.region_mapping is omitted."""
    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(2)
    conn.cortical = numpy.array([True, True])
    conn.speed = numpy.array([4.0])

    # 4 vertices, 2 cortical regions (2 vertices each so bincount > 1 marks all cortical)
    surf = CorticalSurface(
        vertices=numpy.array([
            [0.0, 0.0, 1.0],
            [0.2, 0.0, 0.98],
            [0.0, 0.0, -1.0],
            [0.2, 0.0, -0.98],
        ]),
        triangles=numpy.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]),
    )
    surf.vertex_normals = surf.vertices.copy()
    surf_rm_arr = numpy.array([0, 0, 1, 1])
    rm = RegionMapping(array_data=surf_rm_arr, surface=surf, connectivity=conn)
    ctx = Cortex(region_mapping_data=rm, coupling_strength=numpy.array([0.0]))
    sens = sensors.SensorsEEG(
        locations=numpy.array([[0.0, 0.0, 2.0], [2.0, 0.0, 0.0]]),
        labels=numpy.array(['E0', 'E1']),
    )
    eeg = monitors.EEG(sensors=sens, obsnoise=None, period=1.0)
    sim = simulator.Simulator(
        connectivity=conn,
        surface=ctx,
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(eeg,),
        simulation_length=2.0,
    )
    sim.configure()
    numpy.testing.assert_array_equal(eeg.rmap, surf_rm_arr)
    (_, data), = sim.run()
    assert data.shape[2] == 2


def test_projection_surface_subcortical_gain_columns():
    """Surface + subcortical Projection must place cortical vertex and subcortical gains at node indices."""
    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(4)
    conn.centres = numpy.array([
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.5],   # subcortical node 1
        [-0.5, 0.0, 0.5],  # subcortical node 2
        [0.0, 0.0, -1.0],
    ])
    conn.orientations = numpy.array([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ])
    conn.cortical = numpy.array([True, False, False, True])
    conn.speed = numpy.array([4.0])

    surf = CorticalSurface(
        vertices=numpy.array([
            [0.0, 0.0, 1.0],
            [0.2, 0.0, 0.98],
            [0.0, 0.0, -1.0],
            [0.2, 0.0, -0.98],
        ]),
        triangles=numpy.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]),
    )
    surf.vertex_normals = surf.vertices.copy()
    # 4 cortical vertices mapped to regions 0 and 3, plus 2 subcortical regions (1, 2)
    rm_arr = numpy.array([0, 0, 3, 3, 1, 2])
    rm = RegionMapping(array_data=rm_arr, surface=surf, connectivity=conn)
    ctx = Cortex(region_mapping_data=rm, coupling_strength=numpy.array([0.0]))
    sens = sensors.SensorsEEG(
        locations=numpy.array([[0.0, 0.0, 2.0], [2.0, 0.0, 0.0]]),
        labels=numpy.array(['E0', 'E1']),
    )
    eeg = monitors.EEG(sensors=sens, obsnoise=None, period=1.0)
    sim = simulator.Simulator(
        connectivity=conn,
        surface=ctx,
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(eeg,),
        simulation_length=1.0,
    )
    sim.configure()

    expected_cortical = eeg.analytic(surf.vertices, surf.vertex_normals)
    expected_sub = eeg.analytic(conn.centres[[1, 2]], conn.orientations[[1, 2]])
    assert eeg.gain.shape == (2, 6)
    assert numpy.all(numpy.isfinite(eeg.gain))
    assert numpy.any(eeg.gain != 0.0)
    numpy.testing.assert_allclose(eeg.gain[:, :4], expected_cortical)
    numpy.testing.assert_allclose(eeg.gain[:, 4:6], expected_sub)


def test_monitors_afferent_coupling_tavg_default_period():
    from tvb.simulator import coupling, integrators, models, simulator

    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(4)
    conn.configure()

    default_mon = monitors.AfferentCouplingTemporalAverage()
    assert default_mon.period == monitors.Monitor.period.default

    dt = 2.0 ** -4
    sim_len = default_mon.period * 2.0
    outs = {}
    for backend in ("python", "cpp"):
        mon = monitors.AfferentCouplingTemporalAverage()
        sim = simulator.Simulator(
            model=models.Generic2dOscillator(),
            connectivity=conn,
            coupling=coupling.Linear(a=numpy.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=(mon,),
            simulation_length=sim_len,
            backend=backend,
        ).configure()
        ic = numpy.full(sim.history.buffer.shape, 0.1, dtype=numpy.float64)
        sim.history.buffer[:] = ic
        sim.current_state[:] = 0.1
        (t, d), = sim.run()
        assert len(t) == 2
        assert numpy.all(numpy.isfinite(d))
        outs[backend] = (t, d)

    numpy.testing.assert_allclose(outs["python"][0], outs["cpp"][0], rtol=1e-9, atol=1e-9)
    numpy.testing.assert_allclose(outs["python"][1], outs["cpp"][1], rtol=1e-5, atol=1e-5)


def test_monitors_meg_analytic_sarvas_and_shift_invariance():
    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(4)
    conn.centres = numpy.array([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ])
    conn.orientations = numpy.array([
        [0.0, 1.0, 0.0],   # tangential
        [0.0, 1.0, 0.0],   # tangential
        [1.0, 0.0, 0.0],   # tangential
        [0.0, 0.0, 1.0],   # radial (Q || r_0 - centre) -> zero external B
    ])
    conn.cortical = numpy.array([True, True, True, True])
    conn.configure()

    sens = sensors.SensorsMEG(
        locations=numpy.array([[0.0, 2.0, 0.0], [1.0, 1.0, 1.0]]),
        orientations=numpy.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]) / numpy.array([[1.0], [numpy.sqrt(3.0)]]),
        labels=numpy.array(["M0", "M1"]),
    )
    rm = RegionMapping(array_data=numpy.arange(4), connectivity=conn)
    meg = monitors.MEG(sensors=sens, region_mapping=rm, obsnoise=None)
    simulator.Simulator(connectivity=conn, monitors=(meg,)).configure()

    # Exact Sarvas (1987) Eq. 25 reference in sphere-centered coordinates
    mu_0 = 1.25663706e-6
    r_0, Q = conn.centres, conn.orientations
    radius = 1.01 * numpy.max(numpy.linalg.norm(r_0, axis=1))
    sloc = sens.locations / numpy.linalg.norm(sens.locations, axis=1, keepdims=True) * radius
    B_ref = numpy.zeros((sloc.shape[0], r_0.shape[0], 3))
    for k in range(sloc.shape[0]):
        r = sloc[k][None, :]
        a_vec = r - r_0
        na = numpy.linalg.norm(a_vec, axis=1, keepdims=True)
        nr = numpy.linalg.norm(r, axis=1, keepdims=True)
        F = na * (nr * na + nr ** 2 - numpy.sum(r_0 * r, axis=1, keepdims=True))
        adotr = numpy.sum((a_vec / na) * r, axis=1, keepdims=True)
        delF = (na ** 2 / nr + adotr + 2.0 * na + 2.0 * nr) * r - (na + 2.0 * nr + adotr) * r_0
        q_cross_r0 = numpy.cross(Q, r_0)
        B_ref[k] = (mu_0 / (4.0 * numpy.pi * F ** 2)) * (
            F * q_cross_r0 - numpy.sum(q_cross_r0 * r, axis=1, keepdims=True) * delF
        )
    expected_gain = numpy.linalg.norm(B_ref, axis=2)

    direct = meg.analytic(r_0, Q)
    assert numpy.all(numpy.isfinite(direct))
    numpy.testing.assert_allclose(direct, expected_gain, rtol=1e-12, atol=1e-16)
    numpy.testing.assert_allclose(meg.gain, expected_gain, rtol=1e-12, atol=1e-16)
    assert numpy.all(meg.gain[:, :3] > 0.0)
    numpy.testing.assert_allclose(meg.gain[:, 3], 0.0, atol=1e-16)

    shifted = meg.analytic(r_0 + numpy.array([[10.0, -5.0, 3.0]]), Q)
    numpy.testing.assert_allclose(shifted, expected_gain, rtol=1e-12, atol=1e-15)


def test_monitors_progress_logger_rounds_istep(caplog):
    """ProgressLogger.config_for_sim must round period / dt via ReferenceBackend.iround (matching Monitor._config_dt)."""
    import logging
    from tvb.simulator import integrators, simulator

    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(2)
    conn.configure()

    # 1. Binary64 division 0.3 / 0.1 == 2.9999999999999996 must round to _istep == 3, not truncate to 2
    pl = monitors.ProgressLogger(period=0.3)
    sa = monitors.SubSample(period=0.3)
    sim = simulator.Simulator(
        connectivity=conn,
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(pl, sa),
        simulation_length=0.7,
        backend="python",
    ).configure()
    assert pl._istep == sa.istep == 3
    with caplog.at_level(logging.INFO, logger=pl.log.name):
        caplog.clear()
        sim.run()
    logged_steps = [
        int(rec.getMessage().split()[1])
        for rec in caplog.records
        if rec.getMessage().startswith("step ")
    ]
    assert logged_steps == [1, 4, 7]

    # 2. Default ProgressLogger (period=0.9765625) with dt=1.0 must give _istep == 1 (no ZeroDivisionError)
    pl_def = monitors.ProgressLogger()
    sim_def = simulator.Simulator(
        connectivity=conn,
        integrator=integrators.HeunDeterministic(dt=1.0),
        monitors=(pl_def,),
        simulation_length=2.0,
        backend="python",
    ).configure()
    assert pl_def._istep == 1
    sim_def.run()


def test_monitors_projection_handles_missing_cortical_flag():
    """Projection.config_for_sim must assume all cortical when connectivity.cortical is None."""
    from tvb.datatypes import projections
    from tvb.simulator import integrators, simulator

    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(4)
    conn.configure()
    assert conn.cortical is None

    sens = sensors.SensorsEEG(
        locations=numpy.array([[0.0, 0.0, 2.0], [0.0, 2.0, 0.0]]),
        labels=numpy.array(["E0", "E1"]),
    )
    rm = RegionMapping(array_data=numpy.arange(4), connectivity=conn)

    # 1. Precomputed projection (with orientations also omitted)
    conn_no_ori = connectivity.Connectivity(
        weights=conn.weights.copy(),
        tract_lengths=conn.tract_lengths.copy(),
        centres=conn.centres.copy(),
        region_labels=conn.region_labels.copy(),
    )
    conn_no_ori.configure()
    assert conn_no_ori.cortical is None and conn_no_ori.orientations is None
    proj = projections.ProjectionSurfaceEEG(projection_data=numpy.ones((2, 4)))
    eeg_proj = monitors.EEG(
        sensors=sens,
        region_mapping=RegionMapping(array_data=numpy.arange(4), connectivity=conn_no_ori),
        projection=proj,
        obsnoise=None,
        period=1.0,
    )
    sim_proj = simulator.Simulator(
        connectivity=conn_no_ori,
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(eeg_proj,),
        simulation_length=1.0,
    ).configure()
    assert eeg_proj.gain.shape == (2, 4)
    numpy.testing.assert_array_equal(conn_no_ori.cortical, numpy.ones(4, dtype=bool))
    (_, d_proj), = sim_proj.run()
    assert d_proj.shape == (1, 1, 2, 1)

    # 2. Analytic projection with surrogate connectivity (cortical=None, orientations present)
    eeg_ana = monitors.EEG(sensors=sens, region_mapping=rm, obsnoise=None, period=1.0)
    simulator.Simulator(
        connectivity=conn,
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(eeg_ana,),
        simulation_length=1.0,
    ).configure()
    assert eeg_ana.gain.shape == (2, 4)
    assert numpy.all(numpy.isfinite(eeg_ana.gain))


def test_monitors_projection_clamps_substep_period_to_one():
    """Projection.config_for_sim must clamp _period_in_steps >= 1 when period < dt (e.g. default EEG at dt=1.0)."""
    from tvb.datatypes import projections
    from tvb.simulator import integrators, simulator

    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(4)
    conn.cortical = numpy.ones(4, dtype=bool)
    conn.configure()

    sens = sensors.SensorsEEG(
        locations=numpy.array([[0.0, 0.0, 2.0], [0.0, 2.0, 0.0]]),
        labels=numpy.array(["E0", "E1"]),
    )
    rm = RegionMapping(array_data=numpy.arange(4), connectivity=conn)
    proj = projections.ProjectionSurfaceEEG(projection_data=numpy.ones((2, 4)))

    def _run(backend_name):
        numpy.random.seed(0)
        eeg = monitors.EEG(
            sensors=sens,
            region_mapping=rm,
            projection=proj,
            obsnoise=None,
        )
        sim = simulator.Simulator(
            connectivity=conn,
            integrator=integrators.HeunDeterministic(dt=1.0),
            monitors=(eeg,),
            simulation_length=3.0,
            backend=backend_name,
        ).configure()
        assert eeg._period_in_steps == 1
        (t, d), = sim.run()
        return t, d

    t_py, d_py = _run("python")
    t_cpp, d_cpp = _run("cpp")
    numpy.testing.assert_allclose(t_py, numpy.array([0.5, 1.5, 2.5]), atol=1e-12)
    numpy.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
    numpy.testing.assert_allclose(d_cpp, d_py, rtol=1e-4, atol=1e-4)






