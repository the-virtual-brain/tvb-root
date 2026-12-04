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

import os
import h5py
import numpy as np
import pytest
import scipy.sparse as sp

from tvb.adapters.datatypes.db.mosaic_network import MosaicNetworkIndex
from tvb.adapters.datatypes.db.removers.remover_connectivity import ConnectivityRemover
from tvb.adapters.datatypes.h5.mosaic_network_h5 import MosaicNetworkH5
from tvb.basic.neotraits.api import Attr, HasTraits
from tvb.core.entities.file.simulator.view_model import (
    MosaicSimulatorAdapterModel,
    MosaicSubnetworkViewModel,
)
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.neotraits.h5 import SparseMatrixMetaData, ViewModelH5
from tvb.core.neotraits.view_model import ViewModel
from tvb.core.services.exceptions import RemoveDataTypeException
from tvb.datatypes.equations import Gamma, PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator.integrators import HeunDeterministic, HeunStochastic
from tvb.simulator.monitors import Bold, DefaultMasks, SpatialAverage, TemporalAverage
from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection
from tvb.simulator.models import Generic2dOscillator, ReducedWongWangExcInh
from tvb.simulator.monitors import TemporalAverage
from tvb.simulator.mosaic.coupling import Linear as MosaicLinear
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
from tvb.simulator.mosaic.stimulus import Stim
from tvb.simulator.noise import Additive
from tvb.storage.storage_interface import StorageInterface


class _SparseAndCollectionVM(ViewModel):
    mat = Attr(field_type=sp.csr_matrix, required=False, default=None)
    arr = Attr(field_type=sp.csr_array, required=False, default=None)
    empty_arr = Attr(field_type=sp.csr_array, required=False, default=None)
    meta = Attr(field_type=dict, required=False, default=dict)
    items = Attr(field_type=list, required=False, default=list)


class _CyclicNodeA(ViewModel):
    label = Attr(field_type=str, default='A')
    other = Attr(field_type=HasTraits, required=False, default=None)


class _CyclicNodeB(ViewModel):
    label = Attr(field_type=str, default='B')
    back = Attr(field_type=HasTraits, required=False, default=None)


def test_sparse_matrix_metadata_and_view_model_h5_roundtrip(tmpdir):
    assert SparseMatrixMetaData.parse_shape('(7,)') == (7,)
    assert SparseMatrixMetaData.parse_shape('(3, 4)') == (3, 4)

    empty_csr = sp.csr_matrix((3, 3), dtype=np.float64)
    empty_meta = SparseMatrixMetaData.from_array(empty_csr)
    assert (empty_meta.min, empty_meta.max, empty_meta.mean) == (0.0, 0.0, 0.0)

    vm = _SparseAndCollectionVM(
        mat=sp.csr_matrix([[1.0, 0.0], [0.0, 2.5]], dtype=np.float64),
        arr=sp.csr_array([[0.0, 3.0], [4.0, 0.0]], dtype=np.float64),
        empty_arr=sp.csr_array((2, 2), dtype=np.float64),
        meta={'alpha': 1.5, 'nested': {'k': 'v'}},
        items=['one', 2, {'three': 3}],
    )

    h5_path = os.path.join(str(tmpdir), 'sparse_vm.h5')
    with ViewModelH5(h5_path, vm) as h5_file:
        h5_file.store(vm)

    loaded = _SparseAndCollectionVM()
    with ViewModelH5(h5_path, loaded) as h5_file:
        h5_file.load_into(loaded)

    assert isinstance(loaded.mat, sp.csr_matrix)
    assert isinstance(loaded.arr, sp.csr_array)
    assert isinstance(loaded.empty_arr, sp.csr_array)
    np.testing.assert_allclose(loaded.mat.toarray(), vm.mat.toarray())
    np.testing.assert_allclose(loaded.arr.toarray(), vm.arr.toarray())
    assert loaded.empty_arr.shape == (2, 2)
    assert loaded.empty_arr.nnz == 0
    assert loaded.meta == {'alpha': 1.5, 'nested': {'k': 'v'}}
    assert loaded.items == ['one', 2, {'three': 3}]


def test_view_model_loader_cyclic_and_gather_references(tmpdir):
    node_a = _CyclicNodeA(label='first')
    node_b = _CyclicNodeB(label='second')
    node_a.other = node_b
    node_b.back = node_a

    base_dir = str(tmpdir)
    h5.store_view_model(node_a, base_dir)
    loaded_a = h5.load_view_model(node_a.gid, base_dir)

    assert loaded_a.gid == node_a.gid
    assert loaded_a.other.gid == node_b.gid
    assert loaded_a.other.back is loaded_a

    only_vm, none_dt_refs = h5.gather_references_of_view_model(node_a.gid, base_dir, only_view_models=True)
    assert len(only_vm) == 2
    assert none_dt_refs is None

    vm_refs, dt_refs = h5.gather_references_of_view_model(node_a.gid, base_dir, only_view_models=False)
    assert len(vm_refs) == 2
    assert dt_refs == []


def test_mosaic_view_model_roundtrip(tmpdir, connectivity_index_factory):
    conn_idx = connectivity_index_factory(4)
    vm = MosaicSimulatorAdapterModel(
        connectivity=conn_idx.gid,
        subnetworks=[
            MosaicSubnetworkViewModel(
                name='Cortex',
                node_indices=[0, 1],
                model_class='Generic2dOscillator',
                model_params={'a': [-2.1], 'tau': [1.2]},
                integrator_class='HeunStochastic',
                integrator_dt=0.2,
                noise_nsig=0.005,
                intra_coupling_class='Sigmoidal',
                intra_coupling_a=0.05,
                intra_scale=1.5,
                stimulus_amp=0.25,
                stimulus_onset=10.0,
                stimulus_duration=5.0,
                stimulus_period=50.0,
            ),
            MosaicSubnetworkViewModel(
                name='Thalamus',
                node_indices=[2, 3],
                model_class='ReducedWongWangExcInh',
                model_params={},
                integrator_class='HeunDeterministic',
                integrator_dt=0.2,
                noise_nsig=0.0,
            ),
        ],
        conduction_speed=4.5,
        inter_coupling_class='Linear',
        inter_coupling_a=0.02,
        inter_scale=0.8,
        monitor_kind='Raw',
        monitor_period=0.5,
        monitors_config=[{'kind': 'Raw'}],
        backend='python',
        rng_mode='numpy',
        simulation_length=20.0,
        simulation_name='TestMosaicVM',
    )

    h5.store_view_model(vm, str(tmpdir))
    loaded = h5.load_view_model(vm.gid, str(tmpdir))

    assert isinstance(loaded, MosaicSimulatorAdapterModel)
    assert len(loaded.subnetworks) == 2
    assert loaded.subnetworks[0].model_params == {'a': [-2.1], 'tau': [1.2]}
    assert loaded.subnetworks[0].stimulus_amp == 0.25
    assert loaded.conduction_speed == 4.5
    assert loaded.monitors_config == [{'kind': 'Raw'}]
    assert loaded.simulation_name == 'TestMosaicVM'


def _build_two_subnet_network(connectivity):
    n = connectivity.number_of_regions
    half = max(1, n // 2)
    idx_a = list(range(half))
    idx_b = list(range(half, n)) or [half - 1]
    if idx_b == idx_a:
        idx_a = [0]
        idx_b = list(range(1, n))

    pulse = PulseTrain(parameters={'amp': 0.2, 'onset': 1.0, 'tau': 2.0, 'T': 10.0})
    stim_pat = StimuliRegion.from_weights(np.ones(len(idx_a), dtype=np.float64), pulse)
    stim = Stim(stimulus=stim_pat, target_cvar=np.array([0], dtype=np.int_))

    model_a = Generic2dOscillator(a=np.array([-2.2]))
    model_b = ReducedWongWangExcInh()

    net = NetworkSet.from_connectivity(
        connectivity,
        [
            {
                'name': 'Cortex',
                'node_indices': idx_a,
                'model': model_a,
                'scheme': HeunStochastic(dt=0.1, noise=Additive(nsig=np.array([0.001]))),
                'stimuli': [stim],
            },
            {
                'name': 'Subcortex',
                'node_indices': idx_b,
                'model': model_b,
                'scheme': HeunDeterministic(dt=0.1),
            },
        ],
        conduction_speed=3.0,
        intra_coupling=MosaicLinear(a=0.0154),
        inter_coupling=MosaicLinear(a=0.02),
    )
    net.subnets[0].add_monitor(TemporalAverage(period=1.0))
    net.connectivity = connectivity
    return net


def test_dt_loader_mosaic_network_with_cycles(tmpdir, connectivity_factory):
    conn = connectivity_factory(4)
    conn.weights = np.ones((4, 4), dtype=np.float64)
    conn.tract_lengths = np.full((4, 4), 10.0, dtype=np.float64)
    conn.configure()

    net = _build_two_subnet_network(conn)
    h5.store_ht(net, str(tmpdir))
    loaded_net = h5.load_ht(net.gid, str(tmpdir))

    assert isinstance(loaded_net, NetworkSet)
    assert len(loaded_net.subnets) == 2
    assert loaded_net.subnets[0].stimuli[0].target is loaded_net.subnets[0]
    if loaded_net.projections:
        assert loaded_net.projections[0].source is loaded_net.subnets[0] or loaded_net.projections[0].source is loaded_net.subnets[1]


def test_mosaic_network_h5_and_index_roundtrip(connectivity_factory, operation_factory):
    conn = connectivity_factory(4)
    conn.weights = np.array([
        [0.0, 0.5, 0.2, 0.1],
        [0.5, 0.0, 0.3, 0.1],
        [0.2, 0.3, 0.0, 0.4],
        [0.1, 0.1, 0.4, 0.0],
    ], dtype=np.float64)
    conn.tract_lengths = np.full((4, 4), 6.0, dtype=np.float64)
    conn.configure()

    op = operation_factory()
    # Persist the linked Connectivity first so DB FK resolves cleanly
    conn_idx = h5.store_complete(conn, op.id, op.project.name)
    conn_idx.fk_from_operation = op.id
    dao.store_entity(conn_idx)

    net = _build_two_subnet_network(conn)
    net_idx = h5.store_complete(net, op.id, op.project.name)
    net_idx.fk_from_operation = op.id
    net_idx = dao.store_entity(net_idx)

    assert isinstance(net_idx, MosaicNetworkIndex)
    assert net_idx.number_of_subnets == 2
    assert net_idx.number_of_nodes == 4
    assert net_idx.number_of_inter_projections == len(net.projections)
    assert net_idx.has_stochastic is True
    assert net_idx.fk_connectivity_gid == conn.gid.hex
    extra = net_idx.get_extra_info()
    assert extra['Subnetworks'] == '2'
    assert 'MosaicNetwork [2 subnets, 4 nodes]' == net_idx.display_name

    storage_path = h5.path_for_stored_index(net_idx)
    with h5py.File(storage_path, 'r') as hf:
        assert '/subnets/s_0/node_indices' in hf
        assert '/subnets/s_0/weights/data' in hf
        assert '/subnets/s_0/weights/indices' in hf
        assert '/subnets/s_0/weights/indptr' in hf
        assert '/subnets/s_0/weights/shape' in hf
        assert '/projections/p_0/mode_map' in hf
        assert '/projections/p_0/source_cvar' in hf
        assert '/projections/p_0/target_cvar' in hf
        assert '/projections/p_0/weights/data' in hf

    with MosaicNetworkH5(storage_path) as net_h5:
        spec = net_h5.get_network_spec()
        assert len(spec['subnets']) == 2
        assert len(spec['projections']) == len(net.projections)

    reloaded_from_idx = h5.load_from_index(net_idx)
    reloaded_from_path = h5.load(storage_path)
    for reloaded in (reloaded_from_idx, reloaded_from_path):
        assert isinstance(reloaded, NetworkSet)
        assert [sn.name for sn in reloaded.subnets] == ['Cortex', 'Subcortex']
        assert reloaded.subnets[0].model.a[0] == -2.2
        assert len(reloaded.subnets[0].stimuli) == 1
        assert reloaded.subnets[0].stimuli[0].target is reloaded.subnets[0]
        assert len(reloaded.subnets[0].monitors) == 1

        sim_orig = MosaicSimulator(
            nets=net,
            monitors=[TemporalAverage(period=1.0)],
            simulation_length=5.0,
            backend='python',
            rng_mode='numpy',
        )
        sim_reloaded = MosaicSimulator(
            nets=reloaded,
            monitors=[TemporalAverage(period=1.0)],
            simulation_length=5.0,
            backend='python',
            rng_mode='numpy',
        )
        sim_orig.configure()
        sim_reloaded.configure()
        [(t0, d0)] = sim_orig.run(random_state=7)
        [(t1, d1)] = sim_reloaded.run(random_state=7)
        assert d1.shape == d0.shape
        np.testing.assert_allclose(t1, t0)
        assert np.all(np.isfinite(d1))


def test_mosaic_overflow_overwrite_viewmodel_numpy_monitor_and_remover(
    tmp_path, connectivity_factory, operation_factory
):
    from tvb.simulator.models import Generic2dOscillator
    from tvb.simulator.mosaic.network import NetworkSet
    from tvb.simulator.mosaic.subnetwork import Subnetwork
    from tvb.core.services.project_service import initialize_storage

    initialize_storage()
    op = operation_factory()
    conn = connectivity_factory(4)
    conn.weights = np.ones((4, 4), dtype=np.float64)
    conn.tract_lengths = np.full((4, 4), 10.0, dtype=np.float64)
    conn.configure()
    conn_idx = h5.store_complete(conn, op.id, op.project.name)
    conn_idx.fk_from_operation = op.id
    conn_idx = dao.store_entity(conn_idx)

    # 1) ViewModelH5 with NumPy arrays/scalars in model_params
    vm = MosaicSubnetworkViewModel(
        name='SubWithNumpy',
        node_indices=[0, 1],
        model_params={'a': np.array([-2.1]), 'tau': np.float64(1.2), 'flag': np.bool_(True)},
    )
    vm_dir = str(tmp_path / 'vm_store')
    os.makedirs(vm_dir, exist_ok=True)
    h5.store_view_model(vm, vm_dir)
    loaded_vm = h5.load_view_model(vm.gid, vm_dir)
    assert loaded_vm.model_params['a'] == [-2.1]
    assert loaded_vm.model_params['tau'] == 1.2
    assert loaded_vm.model_params['flag'] is True

    # 2) MosaicNetworkH5 overflow (>48 KB -> <=48 KB -> larger >48 KB) + Bold/SpatialAverage + LocalConnectivity
    spec_path = str(tmp_path / 'overflow_spec.h5')
    with MosaicNetworkH5(spec_path) as mf:
        mf.network_spec.store({'big': 'x' * 60000})
    with h5py.File(spec_path, 'r') as hf:
        assert '_attr_json_network_spec' in hf
    with MosaicNetworkH5(spec_path) as mf:
        assert len(mf.network_spec.load()['big']) == 60000
        mf.network_spec.store({'small': 1})
    with h5py.File(spec_path, 'r') as hf:
        assert '_attr_json_network_spec' not in hf
    with MosaicNetworkH5(spec_path) as mf:
        assert mf.network_spec.load() == {'small': 1}
        mf.network_spec.store({'bigger': 'y' * 75000})
    with MosaicNetworkH5(spec_path) as mf:
        assert len(mf.network_spec.load()['bigger']) == 75000

    # LocalConnectivityProjection + Bold + SpatialAverage roundtrip
    lc = LocalConnectivityProjection(
        matrix=sp.csr_matrix(np.eye(3, dtype=np.float64) * 0.1),
        coupling_strength=np.array([0.25], dtype=np.float64),
        n_vertices=2,
        region_mapping=np.array([0, 0, 1], dtype=np.int64),
        n_rois=2,
    )
    sn = Subnetwork(
        name='SurfaceSub',
        model=Generic2dOscillator(),
        scheme=HeunDeterministic(dt=0.5),
        nnodes=3,
        local_connectivity=lc,
    )
    sn.configure()
    sn.add_monitor(Bold(period=500.0, hrf_length=15000.0, hrf_kernel=Gamma()))
    sn.add_monitor(SpatialAverage(period=2.0, default_mask=DefaultMasks.HEMISPHERES))
    net = NetworkSet(subnets=[sn], projections=[])
    net.connectivity = conn
    net.configure()
    net_idx = h5.store_complete(net, op.id, op.project.name)
    net_idx.fk_from_operation = op.id
    dao.store_entity(net_idx)

    reloaded_net = h5.load_from_index(net_idx)
    re_sn = reloaded_net.subnets[0]
    assert re_sn.local_connectivity is not None
    assert float(re_sn.local_connectivity.coupling_strength[0]) == pytest.approx(0.25)
    assert [type(rec.monitor).__name__ for rec in re_sn.monitors] == ['Bold', 'SpatialAverage']
    assert isinstance(re_sn.monitors[0].monitor.hrf_kernel, Gamma)
    assert re_sn.monitors[0].monitor.hrf_length == pytest.approx(15000.0)
    assert re_sn.monitors[1].monitor.default_mask == DefaultMasks.HEMISPHERES

    # 3) ConnectivityRemover blocks removal when MosaicNetworkIndex references connectivity
    with pytest.raises(RemoveDataTypeException):
        ConnectivityRemover(conn_idx).remove_datatype(skip_validation=False)
