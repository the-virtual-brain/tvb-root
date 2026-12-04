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
End-to-end tests for the four SBI ``ABCAdapter``s through ``OperationService``, DB, and H5 storage.
"""

import json
import numpy as np
import pytest

from tvb.adapters.analyzers.sbi_adapters import (
    CalibratePosteriorAdapter,
    CalibratePosteriorModel,
    InferPosteriorAdapter,
    InferPosteriorModel,
    SimulatePriorBankAdapter,
    SimulatePriorBankModel,
    TrainCdePosteriorAdapter,
    TrainCdePosteriorModel,
)
from tvb.adapters.datatypes.db.inference import (
    AmortizedPosteriorIndex,
    PosteriorCalibrationReportIndex,
    PosteriorResultIndex,
    SimulationBankIndex,
)
from tvb.core.adapters.abcadapter import ABCAdapter
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.project_service import initialize_storage
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.datatypes.time_series import TimeSeriesRegion
from tvb.simulator.integrators import HeunStochastic
from tvb.simulator.models import Generic2dOscillator
from tvb.simulator.mosaic.coupling import Linear as MosaicLinear
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.noise import Additive
from tvb.tests.framework.core.base_testcase import TransactionalTestCase
from tvb.tests.framework.core.factory import TestFactory


def _build_nonzero_connectivity(connectivity_factory, n_regions=4):
    conn = connectivity_factory(n_regions)
    w = np.full((n_regions, n_regions), 0.1, dtype=np.float64)
    np.fill_diagonal(w, 0.0)
    conn.weights = w
    conn.tract_lengths = np.full((n_regions, n_regions), 6.0, dtype=np.float64)
    conn.configure()
    return conn


class TestSbiAdapters(TransactionalTestCase):

    def transactional_setup_method(self):
        initialize_storage()
        self.test_user = TestFactory.create_user("SBI_Adapter_User")
        self.test_project = TestFactory.create_project(self.test_user, "SBI_Adapter_Project")
        self.setup_op = TestFactory.create_operation(self.test_user, self.test_project)

    def _build_adapter(self, adapter_cls):
        algo = dao.get_algorithm_by_module(adapter_cls.__module__, adapter_cls.__name__)
        assert algo is not None, "Adapter {} not introspected".format(adapter_cls.__name__)
        return ABCAdapter.build_adapter(algo)

    def _launch_and_reload(self, adapter, view_model):
        results = TestFactory.launch_synchronously(
            self.test_user.id, self.test_project, adapter, view_model
        )
        reloaded = []
        for idx in results:
            [fresh] = dao.get_generic_entity(type(idx), idx.gid, "gid")
            reloaded.append(fresh)
        return reloaded

    def _store_connectivity_and_network(self, connectivity_factory, connectivity_index_factory, n_regions=4):
        conn = _build_nonzero_connectivity(connectivity_factory, n_regions=n_regions)
        conn_idx = connectivity_index_factory(op=self.setup_op, conn=conn)
        net = NetworkSet.from_connectivity(
            conn,
            [
                {
                    "name": "cortex",
                    "node_indices": list(range(n_regions)),
                    "model": Generic2dOscillator(),
                    "scheme": HeunStochastic(
                        dt=0.5, noise=Additive(nsig=np.array([1e-4], dtype=np.float64))
                    ),
                }
            ],
            intra_coupling=MosaicLinear(a=0.0154),
        )
        net.connectivity = conn
        net_idx = h5.store_complete(net, self.setup_op.id, self.setup_op.project.name)
        net_idx.fk_from_operation = self.setup_op.id
        net_idx = dao.store_entity(net_idx)
        return conn, conn_idx, net_idx

    def test_adapters_introspected_and_resource_estimators(self, connectivity_index_factory):
        conn_idx = connectivity_index_factory(4, op=self.setup_op)
        sim_adapter = self._build_adapter(SimulatePriorBankAdapter)
        sim_vm = SimulatePriorBankModel(connectivity=conn_idx.gid, n_sims=16, simulation_length=10.0)
        assert type(sim_adapter.get_required_memory_size(sim_vm)) is int
        assert type(sim_adapter.get_required_disk_size(sim_vm)) is int
        assert sim_adapter.get_required_memory_size(sim_vm) > 0
        assert sim_adapter.get_required_disk_size(sim_vm) > 0

        for cls in (
            SimulatePriorBankAdapter,
            TrainCdePosteriorAdapter,
            CalibratePosteriorAdapter,
            InferPosteriorAdapter,
        ):
            ad = self._build_adapter(cls)
            form = ad.get_form_class()()
            assert form is not None
            assert type(ad.get_required_memory_size(ad.get_view_model_class()())) is int
            assert type(ad.get_required_disk_size(ad.get_view_model_class()())) is int

    def test_simulate_prior_bank_with_network_and_connectivity_fallback(
        self, connectivity_factory, connectivity_index_factory
    ):
        _, conn_idx, net_idx = self._store_connectivity_and_network(
            connectivity_factory, connectivity_index_factory, n_regions=4
        )
        adapter = self._build_adapter(SimulatePriorBankAdapter)

        # 1) Explicit Mosaic NetworkSet
        priors_net = json.dumps(
            [
                {"name": "cortex.a", "kind": "BoxUniform", "low": -2.6, "high": -1.8},
                {"name": "coupling_a", "kind": "BoxUniform", "low": 0.005, "high": 0.04},
            ]
        )
        vm_net = SimulatePriorBankModel(
            mosaic_network=net_idx.gid,
            priors_json=priors_net,
            features_json='["mean", "std"]',
            simulation_length=20.0,
            monitor_period=1.0,
            n_sims=16,
            seed=10,
            noise_seed=20,
            backend="auto",
        )
        results_net = self._launch_and_reload(adapter, vm_net)
        assert len(results_net) == 1
        assert isinstance(results_net[0], SimulationBankIndex)
        assert results_net[0].n_sims == 16
        assert results_net[0].n_valid == 16
        assert results_net[0].param_dim == 2
        assert results_net[0].feature_dim == 8  # 2 features * 4 nodes
        bank_net = h5.load_from_index(results_net[0])
        assert isinstance(bank_net, SimulationBank)
        assert bank_net.simulator_gid == net_idx.gid

        # 2) Connectivity fallback (mosaic_network omitted)
        vm_conn = SimulatePriorBankModel(
            connectivity=conn_idx.gid,
            features_json='["mean", "std"]',
            simulation_length=20.0,
            monitor_period=1.0,
            n_sims=12,
            seed=11,
            noise_seed=21,
            backend="auto",
        )
        results_conn = self._launch_and_reload(adapter, vm_conn)
        assert len(results_conn) == 1
        assert isinstance(results_conn[0], SimulationBankIndex)
        assert results_conn[0].n_valid == 12
        bank_conn = h5.load_from_index(results_conn[0])
        assert bank_conn.param_names == ["brain.a", "brain.tau"]
        assert bank_conn.simulator_gid == conn_idx.gid

    def test_train_bank_mode_calibrate_and_infer_end_to_end(
        self,
        connectivity_factory,
        connectivity_index_factory,
        region_mapping_factory,
        surface_factory,
        time_series_region_index_factory,
    ):
        conn, conn_idx, net_idx = self._store_connectivity_and_network(
            connectivity_factory, connectivity_index_factory, n_regions=4
        )
        # 1) Simulate prior bank
        sim_ad = self._build_adapter(SimulatePriorBankAdapter)
        sim_vm = SimulatePriorBankModel(
            connectivity=conn_idx.gid,
            features_json='["mean", "std"]',
            simulation_length=20.0,
            monitor_period=1.0,
            n_sims=24,
            seed=42,
        )
        [bank_idx] = self._launch_and_reload(sim_ad, sim_vm)

        # 2) Train CDE in Bank Mode (no extra calibration here)
        train_ad = self._build_adapter(TrainCdePosteriorAdapter)
        train_vm = TrainCdePosteriorModel(
            simulation_bank=bank_idx.gid,
            estimator_kind="MDN",
            ensemble_size=1,
            hidden_dims_json="[16, 16]",
            n_blocks_or_components=2,
            n_epochs=8,
            batch_size=8,
            patience=5,
            run_calibration=False,
        )
        train_results = self._launch_and_reload(train_ad, train_vm)
        assert len(train_results) == 1
        post_idx = train_results[0]
        assert isinstance(post_idx, AmortizedPosteriorIndex)
        assert post_idx.estimator_kind == "MDN"
        post_dt = h5.load_from_index(post_idx)
        assert isinstance(post_dt, AmortizedPosterior)

        # 3) CalibratePosteriorAdapter from calibration bank
        cal_ad = self._build_adapter(CalibratePosteriorAdapter)
        cal_vm = CalibratePosteriorModel(
            posterior=post_idx.gid,
            calibration_bank=bank_idx.gid,
            n_calibration=10,
            n_posterior_samples=20,
            seed=99,
        )
        [cal_idx] = self._launch_and_reload(cal_ad, cal_vm)
        assert isinstance(cal_idx, PosteriorCalibrationReportIndex)
        assert cal_idx.n_calibration == 10
        assert cal_idx.n_posterior_samples == 20
        cal_dt = h5.load_from_index(cal_idx)
        assert isinstance(cal_dt, PosteriorCalibrationReport)
        assert cal_dt.sbc_ranks.shape == (10, 2)

        # 4) InferPosteriorAdapter from TimeSeriesRegionIndex
        surf = surface_factory(nr_vertices=8, cortical=True)
        rm = region_mapping_factory(surface=surf, connectivity=conn)
        ts_time = np.arange(20, dtype=np.float64) * 1.0
        ts_data = np.random.default_rng(3).normal(size=(20, 1, 4, 1))
        ts_obj = TimeSeriesRegion(
            time=ts_time,
            data=ts_data,
            sample_period=1.0,
            connectivity=conn,
            region_mapping=rm,
        )
        ts_idx = time_series_region_index_factory(
            connectivity=conn,
            region_mapping=rm,
            ts=ts_obj,
            test_user=self.test_user,
            test_project=self.test_project,
            op=self.setup_op,
        )

        infer_ad = self._build_adapter(InferPosteriorAdapter)
        infer_vm_ts = InferPosteriorModel(
            posterior=post_idx.gid,
            observed_time_series=ts_idx.gid,
            n_samples=60,
            seed=7,
            compute_active_subspace=True,
        )
        [res_ts_idx] = self._launch_and_reload(infer_ad, infer_vm_ts)
        assert isinstance(res_ts_idx, PosteriorResultIndex)
        assert res_ts_idx.n_samples == 60
        assert res_ts_idx.param_dim == 2
        assert res_ts_idx.has_active_subspace is True
        assert res_ts_idx.simulator_gid == ts_idx.gid
        res_ts = h5.load_from_index(res_ts_idx)
        assert isinstance(res_ts, PosteriorResult)
        assert res_ts.samples.shape == (60, 2)
        assert res_ts.x_obs.shape == (8,)

        # 5) InferPosteriorAdapter from x_obs_json without active subspace
        infer_vm_json = InferPosteriorModel(
            posterior=post_idx.gid,
            x_obs_json=json.dumps(res_ts.x_obs.tolist()),
            n_samples=40,
            seed=8,
            compute_active_subspace=False,
        )
        [res_json_idx] = self._launch_and_reload(infer_ad, infer_vm_json)
        assert isinstance(res_json_idx, PosteriorResultIndex)
        assert res_json_idx.has_active_subspace is False
        res_json = h5.load_from_index(res_json_idx)
        assert res_json.active_eigenvalues.shape == (0,)

    def test_train_inline_online_mode_without_saving_bank(
        self, connectivity_factory, connectivity_index_factory
    ):
        _, conn_idx, net_idx = self._store_connectivity_and_network(
            connectivity_factory, connectivity_index_factory, n_regions=4
        )
        train_ad = self._build_adapter(TrainCdePosteriorAdapter)
        banks_before = dao.count_datatypes(self.test_project.id, SimulationBankIndex)

        vm = TrainCdePosteriorModel(
            mosaic_network=net_idx.gid,
            priors_json=json.dumps(
                [
                    {"name": "cortex.a", "kind": "BoxUniform", "low": -2.5, "high": -1.9},
                    {"name": "cortex.tau", "kind": "BoxUniform", "low": 0.9, "high": 1.6},
                ]
            ),
            features_json='["mean", "std"]',
            simulation_length=15.0,
            monitor_period=1.0,
            n_sims=20,
            save_simulation_bank=False,
            run_calibration=True,
            n_calibration_sims=8,
            calibration_posterior_samples=20,
            estimator_kind="MAF",
            hidden_dims_json="[16, 16]",
            n_blocks_or_components=2,
            n_epochs=6,
            batch_size=8,
            patience=4,
        )
        results = self._launch_and_reload(train_ad, vm)

        banks_after = dao.count_datatypes(self.test_project.id, SimulationBankIndex)
        assert banks_after == banks_before
        assert len(results) == 2
        by_type = {type(r): r for r in results}
        assert set(by_type) == {AmortizedPosteriorIndex, PosteriorCalibrationReportIndex}
        assert by_type[AmortizedPosteriorIndex].estimator_kind == "MAF"
        assert by_type[PosteriorCalibrationReportIndex].n_calibration == 8

    def test_validation_errors_raise_launch_exception(
        self, connectivity_factory, connectivity_index_factory
    ):
        _, conn_idx, _ = self._store_connectivity_and_network(
            connectivity_factory, connectivity_index_factory, n_regions=4
        )

        # Missing simulator + bank in SimulatePriorBankAdapter and TrainCdePosteriorAdapter
        sim_ad = self._build_adapter(SimulatePriorBankAdapter)
        with pytest.raises(LaunchException):
            sim_ad.configure(SimulatePriorBankModel())

        train_ad = self._build_adapter(TrainCdePosteriorAdapter)
        with pytest.raises(LaunchException):
            train_ad.configure(TrainCdePosteriorModel())

        # Invalid estimator kind
        with pytest.raises(LaunchException):
            train_ad.configure(
                TrainCdePosteriorModel(connectivity=conn_idx.gid, estimator_kind="INVALID_FLOW")
            )

        # Missing calibration source in CalibratePosteriorAdapter
        sim_vm = SimulatePriorBankModel(connectivity=conn_idx.gid, simulation_length=10.0, n_sims=12)
        [bank_idx] = TestFactory.launch_synchronously(
            self.test_user.id, self.test_project, sim_ad, sim_vm
        )
        [post_idx] = TestFactory.launch_synchronously(
            self.test_user.id,
            self.test_project,
            train_ad,
            TrainCdePosteriorModel(
                simulation_bank=bank_idx.gid,
                estimator_kind="MDN",
                hidden_dims_json="[8]",
                n_blocks_or_components=1,
                n_epochs=3,
                batch_size=4,
                run_calibration=False,
            ),
        )

        cal_ad = self._build_adapter(CalibratePosteriorAdapter)
        with pytest.raises(LaunchException):
            cal_ad.configure(CalibratePosteriorModel(posterior=post_idx.gid))

        # Missing observation in InferPosteriorAdapter
        infer_ad = self._build_adapter(InferPosteriorAdapter)
        with pytest.raises(LaunchException):
            infer_ad.configure(InferPosteriorModel(posterior=post_idx.gid))

    def test_heldout_bank_calibration_split_and_project_isolation(
        self, connectivity_factory, connectivity_index_factory
    ):
        _, conn_idx, _ = self._store_connectivity_and_network(
            connectivity_factory, connectivity_index_factory, n_regions=4
        )
        other_project = TestFactory.create_project(self.test_user, "SBI_Other_Project")

        # Bank of 12 simulations; Bank Mode + run_calibration=True holds out disjoint split
        sim_ad = self._build_adapter(SimulatePriorBankAdapter)
        [bank_idx] = TestFactory.launch_synchronously(
            self.test_user.id,
            self.test_project,
            sim_ad,
            SimulatePriorBankModel(connectivity=conn_idx.gid, simulation_length=10.0, n_sims=12),
        )
        bank_idx = dao.get_datatype_by_gid(bank_idx.gid)
        assert len(bank_idx.simulator_gid) == 32
        assert "-" not in bank_idx.simulator_gid

        train_ad = self._build_adapter(TrainCdePosteriorAdapter)
        res = TestFactory.launch_synchronously(
            self.test_user.id,
            self.test_project,
            train_ad,
            TrainCdePosteriorModel(
                simulation_bank=bank_idx.gid,
                estimator_kind="MDN",
                hidden_dims_json="[8]",
                n_blocks_or_components=1,
                n_epochs=3,
                batch_size=4,
                run_calibration=True,
                n_calibration_sims=4,
                calibration_posterior_samples=10,
            ),
        )
        post_idx = dao.get_datatype_by_gid(next(r for r in res if isinstance(r, AmortizedPosteriorIndex)).gid)
        cal_idx = dao.get_datatype_by_gid(next(r for r in res if isinstance(r, PosteriorCalibrationReportIndex)).gid)
        post_dt = h5.load_from_index(post_idx)
        assert int(post_dt.training_metadata["n_valid"]) == 9
        assert int(cal_idx.n_calibration) == 3

        # Cross-project GID isolation across all SBI adapters
        foreign_train = self._build_adapter(TrainCdePosteriorAdapter)
        foreign_train.current_project_id = other_project.id
        with pytest.raises(LaunchException):
            foreign_train.configure(TrainCdePosteriorModel(simulation_bank=bank_idx.gid))
        with pytest.raises(LaunchException):
            foreign_train.configure(TrainCdePosteriorModel(connectivity=conn_idx.gid))

        foreign_cal = self._build_adapter(CalibratePosteriorAdapter)
        foreign_cal.current_project_id = other_project.id
        with pytest.raises(LaunchException):
            foreign_cal.configure(
                CalibratePosteriorModel(posterior=post_idx.gid, calibration_bank=bank_idx.gid)
            )

        foreign_inf = self._build_adapter(InferPosteriorAdapter)
        foreign_inf.current_project_id = other_project.id
        with pytest.raises(LaunchException):
            foreign_inf.configure(
                InferPosteriorModel(posterior=post_idx.gid, x_obs_json="[0.1, 0.2, 0.3, 0.4]")
            )
        # Non-TimeSeries GID as observed_time_series must fail with LaunchException
        self_inf = self._build_adapter(InferPosteriorAdapter)
        with pytest.raises(LaunchException):
            self_inf.configure(
                InferPosteriorModel(posterior=post_idx.gid, observed_time_series=conn_idx.gid)
            )
