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

import json
import numpy as np
import pytest

from tvb.adapters.datatypes.db.mosaic_network import MosaicNetworkIndex
from tvb.adapters.datatypes.db.time_series import TimeSeriesRegionIndex
from tvb.adapters.datatypes.h5.mosaic_network_h5 import MosaicNetworkH5
from tvb.adapters.datatypes.h5.time_series_h5 import TimeSeriesRegionH5
from tvb.adapters.simulator.mosaic_simulator_adapter import MosaicSimulatorAdapter
from tvb.config.init.introspector_registry import IntrospectionRegistry
from tvb.core.adapters.abcadapter import ABCAdapter
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.file.simulator.view_model import (
    MosaicSimulatorAdapterModel,
    MosaicSubnetworkViewModel,
)
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.project_service import initialize_storage
from tvb.simulator.mosaic.network import NetworkSet
from tvb.tests.framework.core.base_testcase import TransactionalTestCase
from tvb.tests.framework.core.factory import TestFactory


class TestMosaicSimulatorAdapter(TransactionalTestCase):
    CONNECTIVITY_NODES = 6

    def transactional_setup_method(self):
        initialize_storage()
        algorithm = dao.get_algorithm_by_module(
            IntrospectionRegistry.MOSAIC_SIMULATOR_MODULE,
            IntrospectionRegistry.MOSAIC_SIMULATOR_CLASS,
        )
        assert algorithm is not None
        self.mosaic_adapter = ABCAdapter.build_adapter(algorithm)
        assert isinstance(self.mosaic_adapter, MosaicSimulatorAdapter)
        self.test_user = TestFactory.create_user("Mosaic_Adapter_User")
        self.test_project = TestFactory.create_project(self.test_user, "Mosaic_Adapter_Project")
        self.op = TestFactory.create_operation(self.test_user, self.test_project)

    def test_resource_estimators_return_integers(self, connectivity_index_factory):
        conn_idx = connectivity_index_factory(self.CONNECTIVITY_NODES, op=self.op)
        model = MosaicSimulatorAdapterModel(
            connectivity=conn_idx.gid,
            subnetworks=[
                MosaicSubnetworkViewModel(name='Cortex', node_indices=[0, 1, 2, 3]),
                MosaicSubnetworkViewModel(name='Thalamus', node_indices=[4, 5]),
            ],
            simulation_length=12.0,
        )
        self.mosaic_adapter.configure(model)

        mem = self.mosaic_adapter.get_required_memory_size(model)
        disk = self.mosaic_adapter.get_required_disk_size(model)
        exec_time = self.mosaic_adapter.get_execution_time_approximation(model)

        assert type(mem) is int and mem > 0
        assert type(disk) is int and disk > 0
        assert type(exec_time) is int and exec_time > 0

    def test_launch_homogeneous_cpp_mosaic_simulation(self, connectivity_index_factory):
        conn_idx = connectivity_index_factory(self.CONNECTIVITY_NODES, op=self.op)
        model = MosaicSimulatorAdapterModel(
            connectivity=conn_idx.gid,
            subnetworks=[
                MosaicSubnetworkViewModel(
                    name='Left',
                    node_indices=[0, 1, 2],
                    model_class='Generic2dOscillator',
                    integrator_class='HeunDeterministic',
                    integrator_dt=0.1,
                ),
                MosaicSubnetworkViewModel(
                    name='Right',
                    node_indices=[3, 4, 5],
                    model_class='Generic2dOscillator',
                    integrator_class='HeunDeterministic',
                    integrator_dt=0.1,
                ),
            ],
            conduction_speed=3.0,
            monitor_kind='TemporalAverage',
            monitor_period=1.0,
            backend='cpp',
            rng_mode='philox',
            simulation_length=10.0,
            simulation_name='HomoMosaic',
        )

        TestFactory.launch_synchronously(self.test_user.id, self.test_project, self.mosaic_adapter, model)
        conn_gid_hex = conn_idx.gid if isinstance(conn_idx.gid, str) else conn_idx.gid.hex
        net_indexes = dao.get_generic_entity(MosaicNetworkIndex, conn_gid_hex, 'fk_connectivity_gid')
        ts_indexes = dao.get_generic_entity(TimeSeriesRegionIndex, conn_gid_hex, 'fk_connectivity_gid')

        assert len(net_indexes) == 1
        assert len(ts_indexes) == 1

        net_idx = net_indexes[0]
        assert net_idx.number_of_subnets == 2
        assert net_idx.number_of_nodes == self.CONNECTIVITY_NODES
        assert net_idx.fk_connectivity_gid == conn_gid_hex
        reloaded_net = h5.load_from_index(net_idx)
        assert isinstance(reloaded_net, NetworkSet)

        ts_idx = ts_indexes[0]
        assert ts_idx.data_length_1d == 10
        assert ts_idx.data_length_3d == self.CONNECTIVITY_NODES
        assert ts_idx.sample_period == 1.0
        assert ts_idx.fk_connectivity_gid == conn_gid_hex

        ts_path = h5.path_for_stored_index(ts_idx)
        with TimeSeriesRegionH5(ts_path) as ts_h5:
            data = ts_h5.data[:]
            assert data.shape == (10, 1, self.CONNECTIVITY_NODES, 1)
            assert np.all(np.isfinite(data))

    def test_launch_heterogeneous_python_with_noise_stimulus_and_multi_monitor(self, connectivity_index_factory):
        conn_idx = connectivity_index_factory(self.CONNECTIVITY_NODES, op=self.op)
        model = MosaicSimulatorAdapterModel(
            connectivity=conn_idx.gid,
            subnetworks=[
                MosaicSubnetworkViewModel(
                    name='Oscillators',
                    node_indices=[0, 1, 2],
                    model_class='Generic2dOscillator',
                    model_params={'a': [-2.1]},
                    integrator_class='HeunStochastic',
                    integrator_dt=0.2,
                    noise_nsig=0.002,
                    stimulus_amp=0.1,
                    stimulus_onset=1.0,
                    stimulus_duration=2.0,
                    stimulus_period=10.0,
                ),
                MosaicSubnetworkViewModel(
                    name='WongWang',
                    node_indices=[3, 4, 5],
                    model_class='ReducedWongWangExcInh',
                    integrator_class='HeunDeterministic',
                    integrator_dt=0.2,
                ),
            ],
            conduction_speed=2.5,
            monitors_config=[
                {'kind': 'TemporalAverage', 'period': 1.0},
                {'kind': 'Raw'},
            ],
            backend='python',
            rng_mode='philox',  # must auto-coerce safely to numpy when backend='python'
            simulation_length=6.0,
            simulation_name='HeteroMosaic',
        )

        TestFactory.launch_synchronously(self.test_user.id, self.test_project, self.mosaic_adapter, model)
        conn_gid_hex = conn_idx.gid if isinstance(conn_idx.gid, str) else conn_idx.gid.hex
        net_indexes = dao.get_generic_entity(MosaicNetworkIndex, conn_gid_hex, 'fk_connectivity_gid')
        ts_indexes = dao.get_generic_entity(TimeSeriesRegionIndex, conn_gid_hex, 'fk_connectivity_gid')

        assert len(net_indexes) == 1
        assert net_indexes[0].has_stochastic is True
        assert len(ts_indexes) == 2

        dims = json.loads(ts_indexes[0].labels_dimensions)
        state_labels = dims[ts_indexes[0].labels_ordering[1] if isinstance(ts_indexes[0].labels_ordering, list)
                            else json.loads(ts_indexes[0].labels_ordering)[1]]
        assert any(lbl.startswith('Oscillators:') for lbl in state_labels)
        assert any(lbl.startswith('WongWang:') for lbl in state_labels)
        assert net_indexes[0].user_tag_1 == 'HeteroMosaic'
        assert all(ts.user_tag_1 == 'HeteroMosaic' for ts in ts_indexes)
        with MosaicNetworkH5(h5.path_for_stored_index(net_indexes[0])) as net_h5:
            assert net_h5.user_tag_1.load() == 'HeteroMosaic'
        with TimeSeriesRegionH5(h5.path_for_stored_index(ts_indexes[0])) as ts_h5:
            assert ts_h5.user_tag_1.load() == 'HeteroMosaic'

    def test_raw_disk_estimate_and_validation_and_project_isolation(self, connectivity_index_factory):
        conn_idx = connectivity_index_factory(self.CONNECTIVITY_NODES, op=self.op)
        other_project = TestFactory.create_project(self.test_user, "MosaicAdapter_OtherProject")

        # Non-positive simulation_length rejected cleanly
        bad_len_vm = MosaicSimulatorAdapterModel(connectivity=conn_idx.gid, simulation_length=0.0)
        with pytest.raises(LaunchException):
            self.mosaic_adapter.configure(bad_len_vm)

        # Raw monitor uses integrator dt rather than 1.0 ms for disk estimate
        raw_vm = MosaicSimulatorAdapterModel(
            connectivity=conn_idx.gid,
            subnetworks=[
                MosaicSubnetworkViewModel(
                    name='All',
                    node_indices=list(range(self.CONNECTIVITY_NODES)),
                    integrator_dt=0.2,
                )
            ],
            monitors_config=[{'kind': 'Raw'}],
            simulation_length=10.0,
        )
        self.mosaic_adapter.configure(raw_vm)
        raw_kb = self.mosaic_adapter.get_required_disk_size(raw_vm)

        ta_vm = MosaicSimulatorAdapterModel(
            connectivity=conn_idx.gid,
            subnetworks=[
                MosaicSubnetworkViewModel(
                    name='All',
                    node_indices=list(range(self.CONNECTIVITY_NODES)),
                    integrator_dt=0.2,
                )
            ],
            monitors_config=[{'kind': 'TemporalAverage', 'period': 1.0}],
            simulation_length=10.0,
        )
        self.mosaic_adapter.configure(ta_vm)
        ta_kb = self.mosaic_adapter.get_required_disk_size(ta_vm)
        assert raw_kb > ta_kb

        # Cross-project connectivity blocked when current_project_id is set
        isolated_ad = self._build_adapter() if hasattr(self, '_build_adapter') else MosaicSimulatorAdapter()
        isolated_ad.current_project_id = other_project.id
        with pytest.raises(LaunchException):
            isolated_ad.configure(raw_vm)
