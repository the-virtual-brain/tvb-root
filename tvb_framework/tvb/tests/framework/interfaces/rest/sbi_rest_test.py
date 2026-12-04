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
REST API (``LaunchOperationResource``) and ``TVBClient`` helper tests for SBI adapters.
"""

import os
import flask
import numpy as np
from werkzeug.datastructures import FileStorage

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
from tvb.core.entities.model.model_operation import STATUS_FINISHED
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.operation_service import OperationService
from tvb.interfaces.rest.client.tvb_client import TVBClient
from tvb.interfaces.rest.commons.status_codes import HTTP_STATUS_CREATED
from tvb.interfaces.rest.commons.strings import RequestFileKey
from tvb.interfaces.rest.server.resources.operation.operation_resource import LaunchOperationResource
from tvb.storage.storage_interface import StorageInterface
from tvb.tests.framework.core.factory import TestFactory
from tvb.tests.framework.interfaces.rest.base_resource_test import RestResourceTest


class TestSbiRestIntegration(RestResourceTest):

    def transactional_setup_method(self):
        self.test_user = TestFactory.create_user("SBI_Rest_User")
        self.test_project = TestFactory.create_project(
            self.test_user, "SBI_Rest_Project", users=[self.test_user.id]
        )
        self.launch_resource = LaunchOperationResource()
        self.storage_interface = StorageInterface()

    def test_launch_operation_resource_all_four_sbi_adapters(
        self, mocker, connectivity_factory, connectivity_index_factory
    ):
        setup_op = TestFactory.create_operation(self.test_user, self.test_project)
        conn = connectivity_factory(4)
        w = np.full((4, 4), 0.1, dtype=np.float64)
        np.fill_diagonal(w, 0.0)
        conn.weights = w
        conn.tract_lengths = np.full((4, 4), 6.0, dtype=np.float64)
        conn.configure()
        conn_idx = connectivity_index_factory(op=setup_op, conn=conn)

        self._mock_user(mocker)
        input_folder = self.storage_interface.get_project_folder(self.test_project.name)

        def post_and_execute(adapter_cls, vm):
            vm_path = h5.store_view_model(vm, input_folder)
            request_mock = mocker.patch.object(flask, "request", spec={})
            real_launch = OperationService.launch_operation

            def sync_launch(self_srv, op_id, send_to_cluster=False, adapter_instance=None):
                return real_launch(self_srv, op_id, send_to_cluster=False, adapter_instance=adapter_instance)

            mocker.patch.object(OperationService, "launch_operation", sync_launch)
            with open(vm_path, "rb") as fp:
                request_mock.files = {
                    RequestFileKey.LAUNCH_ANALYZERS_MODEL_FILE.value: FileStorage(
                        fp, os.path.basename(vm_path)
                    )
                }
                op_gid, status = self.launch_resource.post(
                    project_gid=self.test_project.gid,
                    algorithm_module=adapter_cls.__module__,
                    algorithm_classname=adapter_cls.__name__,
                )
            assert status == HTTP_STATUS_CREATED
            op = dao.get_operation_by_gid(op_gid)
            assert op.status == STATUS_FINISHED
            return op

        # 1) SimulatePriorBankAdapter
        op1 = post_and_execute(
            SimulatePriorBankAdapter,
            SimulatePriorBankModel(
                connectivity=conn_idx.gid,
                simulation_length=15.0,
                monitor_period=1.0,
                n_sims=16,
                seed=3,
            ),
        )
        [bank_idx] = dao.get_generic_entity(SimulationBankIndex, op1.id, "fk_from_operation")
        assert bank_idx.n_valid == 16

        # 2) TrainCdePosteriorAdapter
        op2 = post_and_execute(
            TrainCdePosteriorAdapter,
            TrainCdePosteriorModel(
                simulation_bank=bank_idx.gid,
                estimator_kind="MDN",
                hidden_dims_json="[16]",
                n_blocks_or_components=2,
                n_epochs=5,
                batch_size=8,
                run_calibration=False,
            ),
        )
        [post_idx] = dao.get_generic_entity(AmortizedPosteriorIndex, op2.id, "fk_from_operation")
        assert post_idx.estimator_kind == "MDN"

        # 3) CalibratePosteriorAdapter
        op3 = post_and_execute(
            CalibratePosteriorAdapter,
            CalibratePosteriorModel(
                posterior=post_idx.gid,
                calibration_bank=bank_idx.gid,
                n_calibration=8,
                n_posterior_samples=16,
            ),
        )
        [cal_idx] = dao.get_generic_entity(
            PosteriorCalibrationReportIndex, op3.id, "fk_from_operation"
        )
        assert cal_idx.n_calibration == 8

        # 4) InferPosteriorAdapter
        bank_dt = h5.load_from_index(bank_idx)
        op4 = post_and_execute(
            InferPosteriorAdapter,
            InferPosteriorModel(
                posterior=post_idx.gid,
                x_obs_json="[{}]".format(", ".join(str(float(v)) for v in bank_dt.features[0])),
                n_samples=32,
                compute_active_subspace=True,
            ),
        )
        [res_idx] = dao.get_generic_entity(PosteriorResultIndex, op4.id, "fk_from_operation")
        assert res_idx.n_samples == 32
        assert res_idx.has_active_subspace is True

    def test_tvb_client_helpers_dispatch_to_launch_operation_and_execute(
        self, mocker, connectivity_index_factory
    ):
        setup_op = TestFactory.create_operation(self.test_user, self.test_project)
        conn_idx = connectivity_index_factory(4, op=setup_op)

        mocker.patch.object(TVBClient, "_test_free_port")
        client = TVBClient("http://localhost:9000", login_callback_port=0)

        calls = []

        def fake_launch_operation(project_gid, adapter_class, view_model):
            calls.append((project_gid, adapter_class, view_model))
            # Verify flat ViewModel roundtrip through single-H5 ViewModelLoader
            folder = self.storage_interface.get_project_folder(self.test_project.name)
            vm_path = h5.store_view_model(view_model, folder)
            reloaded = h5.load_view_model_from_file(vm_path)
            assert type(reloaded) is type(view_model)
            return "op-" + adapter_class.__name__

        mocker.patch.object(client, "launch_operation", side_effect=fake_launch_operation)

        op_sim = client.simulate_prior_bank(
            self.test_project.gid,
            connectivity_gid=conn_idx.gid,
            priors=[{"name": "brain.a", "kind": "BoxUniform", "low": -2.5, "high": -1.8}],
            features=["mean", "std"],
            simulation_length=25.0,
            n_sims=16,
            seed=7,
        )
        assert op_sim == "op-SimulatePriorBankAdapter"
        assert calls[-1][1] is SimulatePriorBankAdapter
        assert isinstance(calls[-1][2], SimulatePriorBankModel)
        assert calls[-1][2].n_sims == 16

        op_train = client.train_cde_posterior(
            self.test_project.gid,
            connectivity_gid=conn_idx.gid,
            priors={"brain.a": [-2.5, -1.8]},
            features=["mean"],
            estimator_kind="NSF",
            save_simulation_bank=False,
            run_calibration=True,
            hidden_dims=[16, 16],
            n_epochs=10,
        )
        assert op_train == "op-TrainCdePosteriorAdapter"
        assert calls[-1][1] is TrainCdePosteriorAdapter
        assert isinstance(calls[-1][2], TrainCdePosteriorModel)
        assert calls[-1][2].estimator_kind == "NSF"
        assert calls[-1][2].hidden_dims_json == "[16, 16]"
        assert calls[-1][2].save_simulation_bank is False
        assert calls[-1][2].run_calibration is True

        fake_post_gid = conn_idx.gid
        op_cal = client.calibrate_posterior(
            self.test_project.gid,
            posterior_gid=fake_post_gid,
            connectivity_gid=conn_idx.gid,
            n_calibration=12,
            n_posterior_samples=24,
        )
        assert op_cal == "op-CalibratePosteriorAdapter"
        assert calls[-1][1] is CalibratePosteriorAdapter
        assert isinstance(calls[-1][2], CalibratePosteriorModel)
        assert calls[-1][2].n_calibration == 12

        op_inf = client.infer_posterior(
            self.test_project.gid,
            posterior_gid=fake_post_gid,
            x_obs=np.array([0.1, 0.2, 0.3, 0.4]),
            n_samples=50,
            seed=9,
            compute_active_subspace=False,
        )
        assert op_inf == "op-InferPosteriorAdapter"
        assert calls[-1][1] is InferPosteriorAdapter
        assert isinstance(calls[-1][2], InferPosteriorModel)
        assert calls[-1][2].n_samples == 50
        assert calls[-1][2].compute_active_subspace is False
        assert calls[-1][2].x_obs_json == "[0.1, 0.2, 0.3, 0.4]"

        # Scalar int hidden_dims and infer_posterior **kwargs support
        client.train_cde_posterior(
            self.test_project.gid,
            connectivity_gid=conn_idx.gid,
            hidden_dims=32,
        )
        assert calls[-1][2].hidden_dims_json == "[32]"

        client.infer_posterior(
            self.test_project.gid,
            posterior_gid=fake_post_gid,
            x_obs=[0.5, 0.6],
            x_obs_json="[0.5, 0.6]",
        )
        assert calls[-1][2].x_obs_json == "[0.5, 0.6]"
