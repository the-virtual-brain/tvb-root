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

import importlib.util

import numpy
import pytest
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
        pytest.importorskip("tvb_data")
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
        pytest.importorskip("tvb_data")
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
        n_vertices = sim.surface.vertices.shape[0]
        for mon in sim.monitors:
            assert mon.period == self.period
            n_sens, g_n_node = mon.gain.shape
            assert g_n_node == sim.number_of_nodes
            assert n_sens == mon.sensors.number_of_sensors
            assert lc_n_node == g_n_node
            expected_cort = mon.projection.projection_data.copy()
            if mon.sensors.usable is not None and not mon.sensors.usable.all():
                expected_cort[~mon.sensors.usable] = 0.0
            expected_cort[~numpy.isfinite(expected_cort)] = 0.0
            numpy.testing.assert_allclose(mon.gain[:, :n_vertices], expected_cort)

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
        pytest.importorskip("tvb_data")
        sim = simulator.Simulator(
            connectivity=connectivity.Connectivity.from_file('connectivity_192.zip'),
            monitors=(monitors.iEEG(
                sensors=SensorsInternal.from_file(),
                region_mapping=RegionMapping.from_file('regionMapping_16k_192.txt')
            ),)
        ).configure()
        return sim

    def _build_test_sim_eeg(self):
        pytest.importorskip("tvb_data")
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
        pytest.importorskip("tvb_data")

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


class TestProjectionConfigGainResolution(BaseTestCase):
    """Regression tests for Projection.config_for_sim and Projection.rmap (issues #553/#556)."""

    @staticmethod
    def _make_interleaved_connectivity():
        # 5 regions: subcortical at [0, 3], cortical at [1, 2, 4]
        # Non-axis-aligned centres/orientations so analytic MEG/EEG/iEEG gains are finite,
        # non-zero, and distinct per column.
        conn = connectivity.Connectivity()
        conn.weights = numpy.zeros((5, 5), dtype=numpy.float64)
        conn.tract_lengths = numpy.ones((5, 5), dtype=numpy.float64)
        conn.centres = numpy.array([
            [0.8, 0.3, -0.2],
            [-0.4, 0.9, 0.25],
            [0.35, -0.5, 0.85],
            [-0.75, -0.35, 0.4],
            [0.5, 0.6, 0.45],
        ], dtype=numpy.float64)
        ori = numpy.array([
            [0.2, 0.7, 0.68],
            [-0.6, 0.5, 0.62],
            [0.7, 0.3, -0.64],
            [0.45, -0.8, 0.39],
            [-0.3, -0.55, 0.78],
        ], dtype=numpy.float64)
        conn.orientations = ori / numpy.linalg.norm(ori, axis=1, keepdims=True)
        conn.region_labels = numpy.array(["S0", "C1", "C2", "S3", "C4"])
        conn.cortical = numpy.array([False, True, True, False, True], dtype=bool)
        conn.configure()
        return conn

    @staticmethod
    def _make_sensors_meg():
        ori = numpy.array([
            [0.3, 0.4, 0.86],
            [0.82, -0.35, 0.45],
            [-0.4, 0.78, 0.48],
        ], dtype=numpy.float64)
        return sensors.SensorsMEG(
            labels=numpy.array(["M0", "M1", "M2"]),
            locations=numpy.array([
                [0.6, 0.7, 3.1],
                [3.2, -0.5, 0.9],
                [-0.8, 3.0, 0.7],
            ], dtype=numpy.float64),
            orientations=ori / numpy.linalg.norm(ori, axis=1, keepdims=True),
        )

    @staticmethod
    def _make_sensors_eeg():
        return sensors.SensorsEEG(
            labels=numpy.array(["E0", "E1", "E2"]),
            locations=numpy.array([
                [0.6, 0.7, 3.1],
                [3.2, -0.5, 0.9],
                [-0.8, 3.0, 0.7],
            ], dtype=numpy.float64),
        )

    @staticmethod
    def _make_synthetic_cortex(conn, vertex_rm):
        import scipy.sparse
        from tvb.datatypes.local_connectivity import LocalConnectivity

        n_vertices = len(vertex_rm)
        surf = CorticalSurface()
        angles = numpy.linspace(0.2, 2.0 * numpy.pi + 0.2, n_vertices, endpoint=False)
        surf.vertices = numpy.column_stack([
            0.9 * numpy.cos(angles) + 0.15,
            0.85 * numpy.sin(angles) - 0.1,
            numpy.linspace(-0.45, 0.55, n_vertices),
        ])
        surf.vertex_normals = surf.vertices / numpy.linalg.norm(surf.vertices, axis=1, keepdims=True)
        surf.triangles = numpy.array([[0, 1, 2], [2, 3, 0]], dtype=numpy.int32)

        rm = RegionMapping(array_data=numpy.array(vertex_rm, dtype=numpy.int32), surface=surf, connectivity=conn)
        ctx = Cortex(region_mapping_data=rm)
        lc = LocalConnectivity(surface=surf)
        lc.matrix = scipy.sparse.eye(n_vertices, format='csc')
        ctx.local_connectivity = lc
        ctx.compute_local_connectivity = lambda: None
        return ctx

    def test_rmap_setter_updates_from_none(self):
        mon = monitors.MEG(sensors=self._make_sensors_meg())
        assert mon._rmap is None
        arr = numpy.array([1, 2, 4, 0, 3], dtype=numpy.int32)
        mon.rmap = arr
        numpy.testing.assert_array_equal(mon.rmap, arr)

    def test_surface_sim_subcortical_gain_layout_and_optional_rmap(self):
        from tvb.datatypes.projections import ProjectionSurfaceMEG

        conn = self._make_interleaved_connectivity()
        # 6 cortical vertices: region 1 (2x), region 2 (3x), region 4 (1x -> single vertex!)
        # Cortex.region_mapping appends unmapped subcortical regions [0, 3] at indices 6, 7.
        ctx = self._make_synthetic_cortex(conn, [1, 1, 2, 2, 2, 4])
        sens = self._make_sensors_meg()
        vert_gain = numpy.arange(1, 19, dtype=numpy.float64).reshape(3, 6)

        # Case 1: region_mapping omitted on monitor (optional for surface sim)
        proj = ProjectionSurfaceMEG(projection_data=vert_gain.copy())
        mon = monitors.MEG(sensors=sens, projection=proj)
        sim = simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon]).configure()

        expected_sub = mon.analytic(conn.centres[[0, 3]], conn.orientations[[0, 3]])
        assert numpy.all(numpy.isfinite(expected_sub))
        assert numpy.all(numpy.any(expected_sub != 0.0, axis=0))
        assert not numpy.allclose(expected_sub[:, 0], expected_sub[:, 1])

        assert mon.gain.shape == (3, 8)
        assert sim.number_of_nodes == 8
        numpy.testing.assert_allclose(mon.gain[:, :6], vert_gain)
        numpy.testing.assert_allclose(mon.gain[:, 6:], expected_sub)
        # Original projection_data must not be mutated
        numpy.testing.assert_array_equal(proj.projection_data, vert_gain)

        # Case 2: monitor has a different region_mapping (e.g. from_file default)
        mon2 = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=vert_gain.copy()),
            region_mapping=RegionMapping(array_data=numpy.array([0, 0, 1, 1, 1, 2])),
        )
        simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon2]).configure()
        numpy.testing.assert_allclose(mon2.gain, mon.gain)

        # Case 3: monitor has full 8-node region_mapping (like regionMapping_16k_192.txt)
        mon3 = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=vert_gain.copy()),
            region_mapping=RegionMapping(array_data=ctx.region_mapping.copy()),
        )
        simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon3]).configure()
        numpy.testing.assert_allclose(mon3.gain, mon.gain)

        # Case 4: analytic surface sim without monitor.region_mapping
        mon_analytic = monitors.MEG(sensors=sens)
        simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon_analytic]).configure()
        assert mon_analytic.gain.shape == (3, 8)
        expected_vert_analytic = mon_analytic.analytic(ctx.vertices, ctx.vertex_normals)
        assert numpy.all(numpy.isfinite(expected_vert_analytic))
        assert numpy.all(numpy.any(expected_vert_analytic != 0.0, axis=0))
        numpy.testing.assert_allclose(mon_analytic.gain[:, :6], expected_vert_analytic)
        numpy.testing.assert_allclose(mon_analytic.gain[:, 6:], expected_sub)

        # Case 5: precomputed full (vertices + subcortical) projection is preserved intact
        full_proj_data = numpy.arange(1, 25, dtype=numpy.float64).reshape(3, 8)
        full_proj = ProjectionSurfaceMEG(projection_data=full_proj_data.copy())
        mon_full = monitors.MEG(sensors=sens, projection=full_proj)
        simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon_full]).configure()
        assert mon_full.gain.shape == (3, 8)
        numpy.testing.assert_allclose(mon_full.gain, full_proj_data)

    def test_region_sim_meg_192_full_vs_zero_based_vs_vertex_only_rmap(self):
        import pytest
        pytest.importorskip("tvb_data")

        conn = connectivity.Connectivity.from_file('connectivity_192.zip')
        conn.configure()
        cort_idx = numpy.where(conn.cortical)[0]

        mon_192 = monitors.MEG.from_file(rm_f_name='regionMapping_16k_192.txt')
        simulator.Simulator(connectivity=conn, monitors=[mon_192], simulation_length=2.0).configure()

        mon_76 = monitors.MEG.from_file()  # default regionMapping_16k_76.txt (0-based cortical-only)
        simulator.Simulator(connectivity=conn, monitors=[mon_76], simulation_length=2.0).configure()

        rm_vert_only = RegionMapping.from_file('regionMapping_16k_192.txt')
        rm_vert_only.array_data = rm_vert_only.array_data[:16384].copy()
        mon_vert = monitors.MEG.from_file()
        mon_vert.region_mapping = rm_vert_only
        simulator.Simulator(connectivity=conn, monitors=[mon_vert], simulation_length=2.0).configure()

        assert mon_192.gain.shape == (276, 192)
        assert mon_76.gain.shape == (276, 192)
        assert mon_vert.gain.shape == (276, 192)
        # All 76 cortical columns must be populated (none silently zeroed)
        assert numpy.all(numpy.any(mon_192.gain[:, cort_idx] != 0.0, axis=0))
        numpy.testing.assert_allclose(mon_76.gain, mon_192.gain)
        numpy.testing.assert_allclose(mon_vert.gain, mon_192.gain)

        # Bogus projection matching only the non-colliding subset of rm_16k_76 must be rejected
        from tvb.datatypes.projections import ProjectionSurfaceMEG
        rm76 = RegionMapping.from_file('regionMapping_16k_76.txt')
        sub_idx = numpy.where(~conn.cortical)[0]
        bogus_n_cols = int(numpy.sum(~numpy.isin(rm76.array_data, sub_idx)))
        mon_bogus = monitors.MEG(
            sensors=mon_76.sensors,
            projection=ProjectionSurfaceMEG(projection_data=numpy.ones((276, bogus_n_cols))),
            region_mapping=rm76,
        )
        with pytest.raises(ValueError, match="Incompatible region projection gain shape"):
            simulator.Simulator(connectivity=conn, monitors=[mon_bogus], simulation_length=2.0).configure()

    def test_region_sim_precomputed_full_and_cortical_projections_preserved(self):
        from tvb.datatypes.projections import ProjectionSurfaceMEG

        conn = self._make_interleaved_connectivity()
        sens = self._make_sensors_meg()
        rm_full = RegionMapping(array_data=numpy.array([1, 1, 2, 2, 2, 4, 0, 3], dtype=numpy.int32))

        # Precomputed full region gain (3, 5): subcortical columns preserved, projection_data not mutated
        full_reg_data = numpy.full((3, 5), 42.0, dtype=numpy.float64)
        proj_full_reg = ProjectionSurfaceMEG(projection_data=full_reg_data.copy())
        mon_full_reg = monitors.MEG(sensors=sens, projection=proj_full_reg, region_mapping=rm_full)
        simulator.Simulator(connectivity=conn, monitors=[mon_full_reg]).configure()
        assert mon_full_reg.gain.shape == (3, 5)
        numpy.testing.assert_allclose(mon_full_reg.gain, full_reg_data)
        numpy.testing.assert_array_equal(proj_full_reg.projection_data, full_reg_data)

        # Precomputed cortical-only region gain (3, 3): placed at [1, 2, 4], analytic subcortical at [0, 3]
        cort_reg_data = numpy.arange(1, 10, dtype=numpy.float64).reshape(3, 3)
        mon_cort_reg = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=cort_reg_data.copy()),
            region_mapping=rm_full,
        )
        simulator.Simulator(connectivity=conn, monitors=[mon_cort_reg]).configure()
        expected_sub = mon_cort_reg.analytic(conn.centres[[0, 3]], conn.orientations[[0, 3]])
        assert numpy.all(numpy.isfinite(expected_sub))
        assert numpy.all(numpy.any(expected_sub != 0.0, axis=0))
        assert not numpy.allclose(expected_sub[:, 0], expected_sub[:, 1])
        assert mon_cort_reg.gain.shape == (3, 5)
        numpy.testing.assert_allclose(mon_cort_reg.gain[:, [1, 2, 4]], cort_reg_data)
        numpy.testing.assert_allclose(mon_cort_reg.gain[:, [0, 3]], expected_sub)

        # Precomputed full surface+subcortical projection (3, 8) reduced in region sim via rm_full
        full_surf_data = numpy.arange(1, 25, dtype=numpy.float64).reshape(3, 8)
        mon_full_surf = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=full_surf_data.copy()),
            region_mapping=rm_full,
        )
        simulator.Simulator(connectivity=conn, monitors=[mon_full_surf]).configure()
        assert mon_full_surf.gain.shape == (3, 5)
        numpy.testing.assert_allclose(mon_full_surf.gain[:, 1], full_surf_data[:, [0, 1]].sum(axis=1))
        numpy.testing.assert_allclose(mon_full_surf.gain[:, 2], full_surf_data[:, [2, 3, 4]].sum(axis=1))
        numpy.testing.assert_allclose(mon_full_surf.gain[:, 4], full_surf_data[:, 5])
        numpy.testing.assert_allclose(mon_full_surf.gain[:, 0], full_surf_data[:, 6])
        numpy.testing.assert_allclose(mon_full_surf.gain[:, 3], full_surf_data[:, 7])

    def test_region_sim_zero_based_rmap_disambiguation(self):
        import pytest
        from tvb.datatypes.projections import ProjectionSurfaceMEG

        sens = self._make_sensors_meg()

        # Global full rmap with unmapped high cortical region (max < n_cortical, subcortical count == 1):
        # must NOT be misclassified as 0-based cortical-only!
        conn7 = connectivity.Connectivity()
        conn7.generate_surrogate_connectivity(7)
        conn7.cortical = numpy.array([False, True, True, True, True, True, False], dtype=bool)
        conn7.configure()
        rm_global = RegionMapping(array_data=numpy.array([1, 1, 2, 2, 3, 3, 4, 0], dtype=numpy.int32))
        proj8 = numpy.arange(1, 25, dtype=numpy.float64).reshape(3, 8)
        mon8 = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=proj8.copy()),
            region_mapping=rm_global,
        )
        simulator.Simulator(connectivity=conn7, monitors=[mon8]).configure()
        assert mon8.gain.shape == (3, 7)
        numpy.testing.assert_allclose(mon8.gain[:, 0], proj8[:, 7])
        numpy.testing.assert_allclose(mon8.gain[:, 1], proj8[:, [0, 1]].sum(axis=1))
        numpy.testing.assert_allclose(mon8.gain[:, 4], proj8[:, 6])
        numpy.testing.assert_allclose(mon8.gain[:, 5], 0.0)
        numpy.testing.assert_allclose(mon8.gain[:, 6], 0.0)

        # Genuine 0-based cortical-only rmap: invalid colliding-subset column count must raise ValueError
        conn5 = self._make_interleaved_connectivity()
        rm_0based = RegionMapping(array_data=numpy.array([0, 0, 1, 1, 2, 2], dtype=numpy.int32))
        mon_bad4 = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=numpy.ones((3, 4), dtype=numpy.float64)),
            region_mapping=rm_0based,
        )
        with pytest.raises(ValueError, match="Incompatible region projection gain shape"):
            simulator.Simulator(connectivity=conn5, monitors=[mon_bad4]).configure()

        # Valid 6-column projection with 0-based rmap maps [0, 1, 2] -> cortical_indices [1, 2, 4]
        proj6 = numpy.arange(1, 19, dtype=numpy.float64).reshape(3, 6)
        mon_good6 = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=proj6.copy()),
            region_mapping=rm_0based,
        )
        simulator.Simulator(connectivity=conn5, monitors=[mon_good6]).configure()
        numpy.testing.assert_allclose(mon_good6.gain[:, 1], proj6[:, [0, 1]].sum(axis=1))
        numpy.testing.assert_allclose(mon_good6.gain[:, 2], proj6[:, [2, 3]].sum(axis=1))
        numpy.testing.assert_allclose(mon_good6.gain[:, 4], proj6[:, [4, 5]].sum(axis=1))

    def test_region_sim_all_cortical_unmapped_last_region(self):
        from tvb.datatypes.projections import ProjectionSurfaceMEG

        conn = self._make_interleaved_connectivity()
        conn.cortical = numpy.ones(5, dtype=bool)
        sens = self._make_sensors_meg()
        # Region 4 has no vertices mapped -> rmap.max() + 1 == 4 != 5
        rm = RegionMapping(array_data=numpy.array([0, 0, 1, 2, 3, 3], dtype=numpy.int32))
        vert_gain = numpy.ones((3, 6), dtype=numpy.float64)
        mon = monitors.MEG(
            sensors=sens,
            projection=ProjectionSurfaceMEG(projection_data=vert_gain.copy()),
            region_mapping=rm,
        )
        simulator.Simulator(connectivity=conn, monitors=[mon]).configure()
        assert mon.gain.shape == (3, 5)
        numpy.testing.assert_allclose(mon.gain[:, 0], 2.0)
        numpy.testing.assert_allclose(mon.gain[:, 4], 0.0)

    def test_region_sim_all_subcortical_analytic(self):
        conn = self._make_interleaved_connectivity()
        conn.cortical = numpy.zeros(5, dtype=bool)
        sens = self._make_sensors_meg()
        rm = RegionMapping(array_data=numpy.arange(5, dtype=numpy.int32))
        mon = monitors.MEG(sensors=sens, region_mapping=rm)
        simulator.Simulator(connectivity=conn, monitors=[mon]).configure()
        expected = mon.analytic(conn.centres, conn.orientations)
        assert numpy.all(numpy.isfinite(expected))
        assert numpy.all(numpy.any(expected != 0.0, axis=0))
        numpy.testing.assert_allclose(mon.gain, expected)

    def test_region_sim_analytic_not_reordered_by_rmap(self):
        conn = self._make_interleaved_connectivity()
        sens = self._make_sensors_meg()
        # Permuted rmap whose cortical subset has length 3 == n_cortical
        rm_perm = RegionMapping(array_data=numpy.array([4, 3, 2, 0, 1], dtype=numpy.int32))
        mon = monitors.MEG(sensors=sens, region_mapping=rm_perm)
        simulator.Simulator(connectivity=conn, monitors=[mon]).configure()
        expected_cort = mon.analytic(conn.centres[[1, 2, 4]], conn.orientations[[1, 2, 4]])
        expected_sub = mon.analytic(conn.centres[[0, 3]], conn.orientations[[0, 3]])
        assert numpy.all(numpy.isfinite(expected_cort))
        assert numpy.all(numpy.isfinite(expected_sub))
        assert numpy.all(numpy.any(expected_cort != 0.0, axis=0))
        assert numpy.all(numpy.any(expected_sub != 0.0, axis=0))
        assert not numpy.allclose(expected_cort[:, 0], expected_cort[:, 1])
        assert not numpy.allclose(expected_sub[:, 0], expected_sub[:, 1])
        numpy.testing.assert_allclose(mon.gain[:, [1, 2, 4]], expected_cort)
        numpy.testing.assert_allclose(mon.gain[:, [0, 3]], expected_sub)

    def test_eeg_ieeg_bare_projection_usable_and_nonfinite(self):
        conn = self._make_interleaved_connectivity()
        rm_full = RegionMapping(array_data=numpy.array([1, 1, 2, 2, 2, 4, 0, 3], dtype=numpy.int32))

        # EEG with average reference, unusable sensor, and NaN/Inf in projection
        sens_eeg = self._make_sensors_eeg()
        sens_eeg.usable = numpy.array([True, False, True], dtype=bool)
        vert_gain = numpy.arange(1, 19, dtype=numpy.float64).reshape(3, 6)
        vert_gain[0, 0] = numpy.nan
        vert_gain[2, 5] = numpy.inf
        proj_eeg = ProjectionSurfaceEEG(projection_data=vert_gain.copy())
        mon_eeg = monitors.EEG(
            sensors=sens_eeg, projection=proj_eeg, region_mapping=rm_full, reference="average", obsnoise=None
        )
        sim_eeg = simulator.Simulator(connectivity=conn, monitors=[mon_eeg], simulation_length=2.0).configure()
        assert mon_eeg.gain.shape == (3, 5)
        assert numpy.all(numpy.isfinite(mon_eeg.gain))
        numpy.testing.assert_array_equal(mon_eeg.gain[1], 0.0)
        # Original projection_data untouched (NaN/Inf/row 1 still intact)
        assert numpy.isnan(proj_eeg.projection_data[0, 0])
        assert numpy.isinf(proj_eeg.projection_data[2, 5])
        (_, y_eeg), = sim_eeg.run()
        assert y_eeg.shape[2] == 3
        assert numpy.abs(y_eeg).max() > 0.0
        numpy.testing.assert_allclose(y_eeg.sum(axis=2), 0.0, atol=1e-4)

        # iEEG surface sim without monitor.region_mapping
        ctx = self._make_synthetic_cortex(conn, [1, 1, 2, 2, 2, 4])
        sens_int = SensorsInternal(
            labels=numpy.array(["I0", "I1", "I2"]),
            locations=numpy.array([
                [0.2, 0.4, 0.5],
                [-0.5, 0.1, -0.3],
                [0.6, -0.4, 0.2],
            ], dtype=numpy.float64),
        )
        mon_ieeg = monitors.iEEG(sensors=sens_int)
        simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon_ieeg]).configure()
        assert mon_ieeg.gain.shape == (3, 8)
        expected_sub_ieeg = mon_ieeg.analytic(conn.centres[[0, 3]], conn.orientations[[0, 3]])
        assert numpy.all(numpy.isfinite(expected_sub_ieeg))
        assert numpy.all(numpy.any(expected_sub_ieeg != 0.0, axis=0))
        numpy.testing.assert_allclose(mon_ieeg.gain[:, 6:], expected_sub_ieeg)

        # Bare Projection monitor (no sensors attribute) with explicit gain
        mon_bare = monitors.Projection(region_mapping=rm_full, obsnoise=None)
        bare_gain = numpy.arange(1, 16, dtype=numpy.float64).reshape(3, 5)
        mon_bare.gain = bare_gain.copy()
        simulator.Simulator(connectivity=conn, monitors=[mon_bare]).configure()
        numpy.testing.assert_allclose(mon_bare.gain, bare_gain)

    def test_validation_errors_atomic_and_stale_cache(self):
        import pytest
        from tvb.datatypes.projections import ProjectionSurfaceMEG

        conn = self._make_interleaved_connectivity()
        sens = self._make_sensors_meg()
        rm = RegionMapping(array_data=numpy.array([1, 1, 2, 2, 2, 4, 0, 3], dtype=numpy.int32))
        bad_proj = ProjectionSurfaceMEG(projection_data=numpy.ones((3, 7), dtype=numpy.float64))
        good_proj = ProjectionSurfaceMEG(projection_data=numpy.arange(1, 19, dtype=numpy.float64).reshape(3, 6))

        # Atomic config_for_sim: failing on bad_proj must not brick monitor when projection is replaced
        mon = monitors.MEG(sensors=sens, projection=bad_proj, region_mapping=rm)
        with pytest.raises(ValueError, match="Incompatible region projection gain shape"):
            simulator.Simulator(connectivity=conn, monitors=[mon]).configure()
        assert not mon._gain_configuration_done
        assert mon._gain is None
        mon.projection = good_proj
        simulator.Simulator(connectivity=conn, monitors=[mon]).configure()
        assert mon.gain.shape == (3, 5)

        # Reading mon.gain before replacing mon.projection must not use stale cached projection_data
        mon_stale = monitors.MEG(sensors=sens, projection=bad_proj, region_mapping=rm)
        assert mon_stale.gain is bad_proj.projection_data
        mon_stale.projection = good_proj
        simulator.Simulator(connectivity=conn, monitors=[mon_stale]).configure()
        assert mon_stale.gain.shape == (3, 5)

        # Surface incompatible shape
        ctx = self._make_synthetic_cortex(conn, [1, 1, 2, 2, 2, 4])
        mon_surf = monitors.MEG(sensors=sens, projection=bad_proj)
        with pytest.raises(ValueError, match="Incompatible surface projection gain shape"):
            simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon_surf]).configure()

        # Sensor row mismatch
        wrong_rows = ProjectionSurfaceMEG(projection_data=numpy.ones((2, 5), dtype=numpy.float64))
        mon_rows = monitors.MEG(sensors=sens, projection=wrong_rows, region_mapping=rm)
        with pytest.raises(ValueError, match="Projection gain has 2 rows, but monitor has 3 sensors"):
            simulator.Simulator(connectivity=conn, monitors=[mon_rows]).configure()

        # Usable mask shape mismatch
        sens_bad_usable = self._make_sensors_meg()
        sens_bad_usable.usable = numpy.array([True, False], dtype=bool)
        mon_usable = monitors.MEG(sensors=sens_bad_usable, projection=good_proj, region_mapping=rm)
        with pytest.raises(ValueError, match="Sensor usable mask shape"):
            simulator.Simulator(connectivity=conn, monitors=[mon_usable]).configure()

        # Negative and non-1D rmap rejected
        rm_neg = RegionMapping(array_data=numpy.array([-1, 1, 2, 2, 4, 0, 3], dtype=numpy.int32))
        mon_neg = monitors.MEG(sensors=sens, projection=good_proj, region_mapping=rm_neg)
        with pytest.raises(ValueError, match="out-of-range region indices"):
            simulator.Simulator(connectivity=conn, monitors=[mon_neg]).configure()

        rm_2d = RegionMapping(array_data=numpy.array([[1], [1], [2], [2], [2], [4]], dtype=numpy.int32))
        mon_2d = monitors.MEG(sensors=sens, projection=good_proj, region_mapping=rm_2d)
        with pytest.raises(ValueError, match="must be 1D"):
            simulator.Simulator(connectivity=conn, monitors=[mon_2d]).configure()

        # Empty 0-column gain rejected even when cortical_rmap is empty
        conn_sub = self._make_interleaved_connectivity()
        conn_sub.cortical = numpy.zeros(5, dtype=bool)
        empty_proj = ProjectionSurfaceMEG(projection_data=numpy.zeros((3, 0), dtype=numpy.float64))
        mon_empty = monitors.MEG(sensors=sens, projection=empty_proj, region_mapping=rm)
        with pytest.raises(ValueError, match="non-empty 2D array"):
            simulator.Simulator(connectivity=conn_sub, monitors=[mon_empty]).configure()

    def test_explicit_gain_and_preserve_explicit_gain(self):
        import pytest

        conn = self._make_interleaved_connectivity()
        sens = self._make_sensors_meg()
        # Colliding cortical vertex count == n_regions == 5: explicit mon.gain must NOT be reduced/overwritten!
        rm_colliding = RegionMapping(array_data=numpy.array([1, 1, 2, 2, 4, 0, 3], dtype=numpy.int32))
        custom_gain = numpy.arange(1, 16, dtype=numpy.float64).reshape(3, 5)
        mon = monitors.MEG(sensors=sens, region_mapping=rm_colliding)
        mon.gain = custom_gain.copy()
        simulator.Simulator(connectivity=conn, monitors=[mon]).configure()
        numpy.testing.assert_allclose(mon.gain, custom_gain)
        assert mon._gain_is_explicit is False

        # _preserve_explicit_gain=True keeps _gain_is_explicit=True and rejects unmapped vertex-only shape
        mon_pres = monitors.MEG(sensors=sens, region_mapping=rm_colliding)
        mon_pres.gain = custom_gain.copy()
        mon_pres._preserve_explicit_gain = True
        simulator.Simulator(connectivity=conn, monitors=[mon_pres]).configure()
        numpy.testing.assert_allclose(mon_pres.gain, custom_gain)
        assert mon_pres._gain_is_explicit is True

        ctx = self._make_synthetic_cortex(conn, [1, 1, 2, 2, 2, 4])
        mon_surf_pres = monitors.MEG(sensors=sens)
        mon_surf_pres.gain = numpy.ones((3, 6), dtype=numpy.float64)
        mon_surf_pres._preserve_explicit_gain = True
        with pytest.raises(ValueError, match="Incompatible surface projection gain shape"):
            simulator.Simulator(connectivity=conn, surface=ctx, monitors=[mon_surf_pres]).configure()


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
    has_cpp = importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None
    backends = ("python", "cpp") if has_cpp else ("python",)
    outs = {}
    for backend in backends:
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

    if has_cpp:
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
    prev_propagate = pl.log.propagate
    pl.log.propagate = False
    pl.log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger=pl.log.name):
            caplog.clear()
            sim.run()
    finally:
        pl.log.removeHandler(caplog.handler)
        pl.log.propagate = prev_propagate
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
    numpy.testing.assert_allclose(t_py, numpy.array([0.5, 1.5, 2.5]), atol=1e-12)
    if importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None:
        t_cpp, d_cpp = _run("cpp")
        numpy.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
        numpy.testing.assert_allclose(d_cpp, d_py, rtol=1e-4, atol=1e-4)


def test_monitors_clamp_substep_period_to_one():
    """Monitor._config_dt must keep istep >= 1 when period < dt, like ProgressLogger and Projection."""
    from tvb.simulator import integrators, simulator

    conn = connectivity.Connectivity()
    conn.generate_surrogate_connectivity(2)
    conn.configure()

    def _run(backend_name):
        numpy.random.seed(0)
        mons = (
            monitors.SubSample(period=0.05),
            monitors.TemporalAverage(period=0.05),
            monitors.GlobalAverage(period=0.05),
        )
        sim = simulator.Simulator(
            connectivity=conn,
            integrator=integrators.HeunDeterministic(dt=0.1),
            monitors=mons,
            simulation_length=0.3,
            backend=backend_name,
        ).configure()
        assert [m.istep for m in mons] == [1, 1, 1]
        return sim.run()

    out_py = _run("python")
    (t_sub, _), (t_tavg, _), (t_gavg, _) = out_py
    numpy.testing.assert_allclose(t_sub, [0.1, 0.2, 0.3], atol=1e-12)
    numpy.testing.assert_allclose(t_tavg, [0.05, 0.15, 0.25], atol=1e-12)
    numpy.testing.assert_allclose(t_gavg, [0.1, 0.2, 0.3], atol=1e-12)
    if importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None:
        for (t_cpp, d_cpp), (t_py, d_py) in zip(_run("cpp"), out_py):
            numpy.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
            numpy.testing.assert_allclose(d_cpp, d_py, rtol=1e-4, atol=1e-4)
