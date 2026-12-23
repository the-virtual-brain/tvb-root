# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Framework Package. This package holds all Data Management, and
# Web-UI helpful to run brain-simulations. To use it, you also need to download
# TheVirtualBrain-Scientific Package (for simulators). See content of the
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
Tests for the MosaicSimulatorAdapter: from the Mosaic Simulator configuration to stored results.

.. moduleauthor:: TVB Team
"""

import json

import numpy
import pytest

from tvb.adapters.datatypes.db.simulation_history import SimulationHistoryIndex
from tvb.adapters.datatypes.db.time_series import TimeSeriesRegionIndex
from tvb.config import MOSAIC_SIMULATOR_CLASS, MOSAIC_SIMULATOR_MODULE
from tvb.core.adapters.abcadapter import ABCAdapter
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel, MosaicSubnetworkViewModel, \
    RawViewModel, SpatialAverageViewModel, TemporalAverageViewModel
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.mosaic_simulator_service import MosaicSimulatorService
from tvb.core.services.project_service import initialize_storage
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.monitors import DefaultMasks
from tvb.simulator.mosaic import Simulator as MosaicSimulator
from tvb.tests.framework.core.base_testcase import TransactionalTestCase
from tvb.tests.framework.core.factory import TestFactory

NR_REGIONS = 4
DT = 0.1
SIMULATION_LENGTH = 10.0


def _connectivity():
    """Four fully connected regions, in two hemispheres, with tract lengths so the Projections have delays."""
    weights = numpy.ones((NR_REGIONS, NR_REGIONS)) - numpy.eye(NR_REGIONS)
    return Connectivity(
        region_labels=numpy.array(['r{}'.format(i) for i in range(NR_REGIONS)]),
        weights=weights,
        undirected=True,
        tract_lengths=weights * 3.0,
        centres=numpy.zeros((NR_REGIONS, 3)),
        cortical=numpy.array([True] * NR_REGIONS),
        hemispheres=numpy.array([True, True, False, False]),
        orientations=numpy.zeros((NR_REGIONS, 3)),
        areas=numpy.zeros((NR_REGIONS,)),
        number_of_regions=NR_REGIONS,
        number_of_connections=int(numpy.count_nonzero(weights)),
        speed=numpy.array([3.0]))


class TestMosaicSimulatorAdapter(TransactionalTestCase):

    def transactional_setup_method(self):
        initialize_storage()
        algorithm = dao.get_algorithm_by_module(MOSAIC_SIMULATOR_MODULE, MOSAIC_SIMULATOR_CLASS)
        self.adapter = ABCAdapter.build_adapter(algorithm)
        self.test_user = TestFactory.create_user("Mosaic_Adapter_User")
        self.test_project = TestFactory.create_project(self.test_user, "Mosaic_Adapter_Project")

    def _configuration(self, connectivity_index_factory, monitors, second_vois=None):
        """
        Two Subnetworks interleaved over the Connectivity - A on regions 0 and 2, B on 1 and 3 - so the
        node order is not trivially preserved, every Projection the Connectivity allows added.
        """
        connectivity_index = connectivity_index_factory(conn=_connectivity())
        connectivity = h5.load_from_index(connectivity_index)

        model = MosaicSimulatorAdapterModel(connectivity=connectivity_index.gid)
        model.subnetworks = [MosaicSubnetworkViewModel(name='Subnetwork A', node_indices=[0, 2]),
                             MosaicSubnetworkViewModel(name='Subnetwork B', node_indices=[1, 3])]
        if second_vois is not None:
            model.subnetworks[0].dynamics.model.variables_of_interest = second_vois
        projections, _ = MosaicSimulatorService.reconcile_projections(connectivity, model.subnetworks, [])
        for projection in projections:
            projection.included = True
        model.projections = projections
        model.dt = DT
        model.monitors = monitors
        model.simulation_length = SIMULATION_LENGTH
        return model, connectivity

    @staticmethod
    def _stored(title_part):
        """:return: the index of the single region TimeSeries the given Monitor recorded"""
        indexes = [index for index in dao.get_generic_entity(TimeSeriesRegionIndex, 'TimeSeriesRegion',
                                                             'time_series_type') if title_part in index.title]
        assert len(indexes) == 1, indexes
        return indexes[0]

    def test_launch_stores_a_region_time_series_matching_the_library_run(self, connectivity_index_factory):
        model, connectivity = self._configuration(connectivity_index_factory, [TemporalAverageViewModel(period=1.0)])

        numpy.random.seed(42)
        TestFactory.launch_synchronously(self.test_user.id, self.test_project, self.adapter, model)

        index = self._stored('TemporalAverage')
        assert (index.data_length_1d, index.data_length_2d, index.data_length_3d, index.data_length_4d) == \
               (10, 1, NR_REGIONS, 1)
        assert index.fk_connectivity_gid == connectivity.gid.hex
        assert index.sample_period == 1.0
        assert json.loads(index.labels_dimensions)['State Variable'] == ['V']

        # the same configuration, run straight in tvb_library with the same initial conditions
        nets = MosaicSimulatorService.build_network_set(connectivity, model.subnetworks, DT, model.projections)
        numpy.random.seed(42)
        (times, data), = MosaicSimulator(nets=nets, monitors=[TemporalAverageViewModel(period=1.0)],
                                         simulation_length=SIMULATION_LENGTH).run()
        with h5.h5_file_for_index(index) as ts_h5:
            numpy.testing.assert_allclose(ts_h5.time.load(), times)
            numpy.testing.assert_allclose(ts_h5.read_data_slice((slice(None),) * 4), data)

    def test_different_numbers_of_variables_are_stored_in_connectivity_order(self, connectivity_index_factory):
        model, _ = self._configuration(connectivity_index_factory, [TemporalAverageViewModel(period=1.0)],
                                       second_vois=('V', 'W'))

        TestFactory.launch_synchronously(self.test_user.id, self.test_project, self.adapter, model)

        index = self._stored('TemporalAverage')
        assert (index.data_length_2d, index.data_length_3d) == (3, NR_REGIONS)
        assert json.loads(index.labels_dimensions)['State Variable'] == \
               ['Subnetwork A.V', 'Subnetwork A.W', 'Subnetwork B.V']
        with h5.h5_file_for_index(index) as ts_h5:
            data = ts_h5.read_data_slice((slice(None),) * 4)
        # A's variables are recorded on A's regions only, B's on B's: what the library leaves at 0 elsewhere
        assert numpy.all(data[:, :2, [1, 3]] == 0) and numpy.all(data[:, :2, [0, 2]] != 0)
        assert numpy.all(data[:, 2, [0, 2]] == 0) and numpy.all(data[:, 2, [1, 3]] != 0)

    def test_every_monitor_gets_its_own_time_series(self, connectivity_index_factory):
        model, _ = self._configuration(connectivity_index_factory,
                                       [RawViewModel(), TemporalAverageViewModel(period=2.0)])

        TestFactory.launch_synchronously(self.test_user.id, self.test_project, self.adapter, model)

        raw = self._stored('Raw')
        temporal_average = self._stored('TemporalAverage')
        # Raw records every integration step
        assert raw.sample_period == DT
        assert raw.data_length_1d == int(round(SIMULATION_LENGTH / DT))
        assert temporal_average.data_length_1d == 5

    def test_launch_closes_the_run_with_a_simulation_history(self, connectivity_index_factory):
        """
        A Mosaic run is closed by a SimulationHistory listed among its results, the way a classic simulation
        is, so that the Results tree of the Mosaic Simulator page offers it too.
        """
        model, _ = self._configuration(connectivity_index_factory,
                                       [RawViewModel(), TemporalAverageViewModel(period=2.0)])

        results = TestFactory.launch_synchronously(self.test_user.id, self.test_project, self.adapter, model)

        histories = [result for result in results if result.type == SimulationHistoryIndex.__name__]
        assert len(histories) == 1, [result.type for result in results]
        # hidden from the Relevant view, exactly as the classic SimulatorAdapter hides its own
        assert histories[0].visible is False
        with h5.h5_file_for_index(histories[0]) as history_h5:
            assert history_h5.current_step.load() == int(SIMULATION_LENGTH / DT)
            assert history_h5.monitor_names.load() == ['Raw', 'TemporalAverage']

    def test_spatial_average_with_a_default_mask(self, connectivity_index_factory):
        monitor = SpatialAverageViewModel(period=1.0)
        monitor.default_mask = DefaultMasks.HEMISPHERES
        model, _ = self._configuration(connectivity_index_factory, [monitor])

        TestFactory.launch_synchronously(self.test_user.id, self.test_project, self.adapter, model)

        index = self._stored('SpatialAverage')
        # averaged per hemisphere: two areas
        assert (index.data_length_1d, index.data_length_3d) == (10, 2)

    def test_spatial_average_is_refused_when_the_output_is_not_region_ordered(self, connectivity_index_factory):
        model, _ = self._configuration(connectivity_index_factory, [SpatialAverageViewModel(period=1.0)],
                                       second_vois=('V', 'W'))

        with pytest.raises(LaunchException, match='same number of variables'):
            self.adapter.configure(model)

    def test_disk_estimate_grows_with_the_simulation_length(self, connectivity_index_factory):
        model, _ = self._configuration(connectivity_index_factory, [TemporalAverageViewModel(period=0.1)])
        self.adapter.configure(model)
        estimate = self.adapter.get_required_disk_size(model)

        model.simulation_length = SIMULATION_LENGTH * 10
        self.adapter.configure(model)

        assert estimate >= 0
        assert self.adapter.get_required_disk_size(model) > estimate
        assert self.adapter.get_execution_time_approximation(model) >= 1
