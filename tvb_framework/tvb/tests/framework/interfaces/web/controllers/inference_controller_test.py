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
End-to-end tests for ``InferenceController`` (``/burst/inference/``), ``InferenceService``,
and ``InferenceContext``.
"""

import json
from unittest.mock import patch

import cherrypy
import numpy as np
from cherrypy.lib.sessions import RamSession

from tvb.adapters.datatypes.db.inference import (
    AmortizedPosteriorIndex,
    PosteriorCalibrationReportIndex,
    PosteriorResultIndex,
    SimulationBankIndex,
)
from tvb.basic.profile import TvbProfile
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.storage import dao
from tvb.core.services.project_service import initialize_storage
from tvb.datatypes.time_series import TimeSeriesRegion
from tvb.interfaces.web.controllers.common import KEY_PROJECT, KEY_USER
from tvb.interfaces.web.controllers.inference.inference_controller import InferenceController
from tvb.interfaces.web.structure import WebStructure
from tvb.tests.framework.core.factory import TestFactory
from tvb.tests.framework.interfaces.web.controllers.base_controller_test import BaseTransactionalControllerTest


class TestInferenceController(BaseTransactionalControllerTest):

    def transactional_setup_method(self):
        initialize_storage()
        self.controller = InferenceController()
        self.test_user = TestFactory.create_user("InferenceController_User")
        self.test_project = TestFactory.create_project(self.test_user, "InferenceController_Project")
        self.setup_op = TestFactory.create_operation(self.test_user, self.test_project)

        self.sess_mock = RamSession()
        self.sess_mock[KEY_USER] = self.test_user
        self.sess_mock[KEY_PROJECT] = self.test_project

    def _create_connectivity_and_two_recordings(
        self,
        connectivity_factory,
        connectivity_index_factory,
        region_mapping_factory,
        surface_factory,
        time_series_region_index_factory,
    ):
        n_regions = 4
        conn = connectivity_factory(n_regions)
        w = np.full((n_regions, n_regions), 0.1, dtype=np.float64)
        np.fill_diagonal(w, 0.0)
        conn.weights = w
        conn.tract_lengths = np.full((n_regions, n_regions), 6.0, dtype=np.float64)
        conn.configure()
        conn_idx = connectivity_index_factory(op=self.setup_op, conn=conn)

        surf = surface_factory(nr_vertices=8, cortical=True)
        rm = region_mapping_factory(surface=surf, connectivity=conn)

        def _make_ts(seed_val):
            rng = np.random.default_rng(seed_val)
            ts = TimeSeriesRegion(
                time=np.arange(20, dtype=np.float64),
                data=rng.normal(loc=0.1 * seed_val, scale=0.4, size=(20, 1, n_regions, 1)),
                sample_period=1.0,
                connectivity=conn,
                region_mapping=rm,
            )
            return time_series_region_index_factory(
                connectivity=conn,
                region_mapping=rm,
                ts=ts,
                test_user=self.test_user,
                test_project=self.test_project,
                op=self.setup_op,
            )

        return conn_idx, _make_ts(1), _make_ts(5)

    def test_burst_submenu_includes_inference_cockpit(self):
        links = [entry["link"] for entry in self.controller.burst_submenu]
        subsections = [entry["subsection"] for entry in self.controller.burst_submenu]
        assert any(link.endswith("/burst/inference") for link in links)
        assert WebStructure.SUB_SECTION_INFERENCE in subsections

    def test_index_and_step_navigation_and_rendering(
        self,
        connectivity_factory,
        connectivity_index_factory,
        region_mapping_factory,
        surface_factory,
        time_series_region_index_factory,
    ):
        conn_idx, _, _ = self._create_connectivity_and_two_recordings(
            connectivity_factory,
            connectivity_index_factory,
            region_mapping_factory,
            surface_factory,
            time_series_region_index_factory,
        )

        cherrypy.request.method = "GET"
        with patch("cherrypy.session", self.sess_mock, create=True), \
                patch("tvb.interfaces.web.controllers.decorators.TvbProfile.is_first_run", return_value=False):
            idx_dict = self.controller.index()
            assert idx_dict["mainContent"] == "burst/main_inference"
            assert idx_dict["subsection_name"] == WebStructure.SUB_SECTION_INFERENCE
            assert idx_dict["current_step"] == 1
            assert idx_dict["active_viz_tab"] == "loss"

            # Render full HTML with RENDER_HTML=True
            with patch.object(TvbProfile.current.web, "RENDER_HTML", True):
                full_html = self.controller.index()
                hist_html = self.controller.get_history_fragment()
                step2_html = self.controller.select_step(2, save_step="1", connectivity=conn_idx.gid, n_sims="20")

            assert 'id="inference-wizard-container"' in full_html
            assert 'id="inference-viz-tabs"' in full_html
            assert "Amortized Posteriors" in hist_html
            assert 'data-step-index="2"' in step2_html
            assert self.controller.context.get_step_config(1)["connectivity"] == conn_idx.gid

            # Validation error handling in update_step_config
            bad_cfg = json.loads(self.controller.update_step_config(step_index=1, priors_json="not-json"))
            assert bad_cfg["status"] == "error"
            assert bad_cfg["valid"] is False

            # Reset returns to Step 1
            reset_ctx = self.controller.reset_configuration()
            assert reset_ctx["current_step"] == 1

    def test_end_to_end_cockpit_workflow_reuse_and_visualizers(
        self,
        connectivity_factory,
        connectivity_index_factory,
        region_mapping_factory,
        surface_factory,
        time_series_region_index_factory,
    ):
        conn_idx, ts1_idx, ts2_idx = self._create_connectivity_and_two_recordings(
            connectivity_factory,
            connectivity_index_factory,
            region_mapping_factory,
            surface_factory,
            time_series_region_index_factory,
        )

        class _InlineThread:
            def __init__(self, target=None, kwargs=None):
                self._target = target
                self._kwargs = kwargs or {}

            def start(self):
                self._target(**self._kwargs)

        with patch("cherrypy.session", self.sess_mock, create=True), \
                patch("tvb.core.services.inference_service.threading.Thread", _InlineThread):

            # 1) Step 1: Launch Prior Simulation Bank (via mocked background thread)
            bank_resp = json.loads(
                self.controller.launch_prior_bank(
                    connectivity=conn_idx.gid,
                    features_json='["mean", "std"]',
                    simulation_length="15.0",
                    monitor_period="1.0",
                    n_sims="16",
                    seed="42",
                )
            )
            assert bank_resp["status"] == "finished"
            bank_gid = bank_resp["created"]["banks"][0]["gid"]
            assert self.controller.context.selected_bank_gid == bank_gid

            # Verify get_operation_status works cleanly
            op_stat = json.loads(self.controller.get_operation_status(bank_resp["operation_id"]))
            assert op_stat["status"] == "finished"
            assert op_stat["created"]["banks"][0]["gid"] == bank_gid

            # 2) Step 2: Launch Train CDE Posterior (sync=True, Bank Mode)
            train_resp = json.loads(
                self.controller.launch_train_cde(
                    simulation_bank=bank_gid,
                    estimator_kind="MDN",
                    ensemble_size="1",
                    hidden_dims_json="[12, 12]",
                    n_blocks_or_components="2",
                    n_epochs="5",
                    batch_size="8",
                    patience="3",
                    run_calibration="false",
                    sync="true",
                )
            )
            assert train_resp["status"] == "finished"
            post_gid = train_resp["created"]["posteriors"][0]["gid"]
            assert self.controller.context.selected_posterior_gid == post_gid

            # 3) Step 3: Launch Calibrate Posterior
            cal_resp = json.loads(
                self.controller.launch_calibrate(
                    posterior=post_gid,
                    calibration_bank=bank_gid,
                    n_calibration="8",
                    n_posterior_samples="15",
                    sync="true",
                )
            )
            assert cal_resp["status"] == "finished"
            cal_gid = cal_resp["created"]["calibrations"][0]["gid"]
            assert self.controller.context.selected_calibration_gid == cal_gid

            # 4) Step 4: Infer Posterior on Recording 1
            infer1_resp = json.loads(
                self.controller.launch_infer(
                    posterior=post_gid,
                    observed_time_series=ts1_idx.gid,
                    n_samples="50",
                    seed="1",
                    compute_active_subspace="true",
                    sync="true",
                )
            )
            assert infer1_resp["status"] == "finished"
            res1_gid = infer1_resp["created"]["results"][0]["gid"]
            assert self.controller.context.selected_result_gid == res1_gid

            # 5) 1-Click Reuse on Recording 2 (keeps Recording 1 as compare_result_gid!)
            reuse_resp = json.loads(
                self.controller.reuse_posterior(
                    posterior_gid=post_gid,
                    observation_gid=ts2_idx.gid,
                    n_samples="40",
                    seed="2",
                    compute_active_subspace="false",
                    sync="true",
                )
            )
            assert reuse_resp["status"] == "finished"
            res2_gid = reuse_resp["created"]["results"][0]["gid"]
            assert res2_gid != res1_gid
            assert self.controller.context.selected_result_gid == res2_gid
            assert self.controller.context.compare_result_gid == res1_gid

            # Col 1 history contains all created entities
            hist = self.controller.get_history_fragment()
            assert any(b["gid"] == bank_gid for b in hist["banks"])
            assert any(p["gid"] == post_gid for p in hist["posteriors"])
            assert any(c["gid"] == cal_gid for c in hist["calibrations"])
            assert len(hist["results"]) >= 2

            # Selection routes
            assert json.loads(self.controller.select_bank(bank_gid))["status"] == "ok"
            assert json.loads(self.controller.select_posterior(post_gid))["status"] == "ok"
            assert json.loads(self.controller.select_calibration(cal_gid))["status"] == "ok"
            assert json.loads(self.controller.select_result(res2_gid, compare_result_gid=res1_gid))["status"] == "ok"

            # All 4 Col 3 render_* routes (dict + rendered HTML)
            loss_ctx = self.controller.render_loss(posterior_gid=post_gid)
            cal_ctx = self.controller.render_calibration(report_gid=cal_gid)
            pair_ctx = self.controller.render_pairplot(result_gid=res2_gid, compare_result_gid=res1_gid)
            sub_ctx = self.controller.render_subspace(result_gid=res1_gid, posterior_gid=post_gid)

            assert json.loads(loss_ctx["payload_json"])["has_data"] is True
            assert json.loads(cal_ctx["payload_json"])["has_data"] is True
            pair_payload = json.loads(pair_ctx["payload_json"])
            assert pair_payload["has_data"] is True
            assert pair_payload["has_compare"] is True
            sub_payload = json.loads(sub_ctx["payload_json"])
            assert sub_payload["has_active_subspace"] is True

            with patch.object(TvbProfile.current.web, "RENDER_HTML", True):
                assert 'data-sbi-viz-type="loss"' in self.controller.render_loss(post_gid)
                assert 'data-sbi-viz-type="calibration"' in self.controller.render_calibration(cal_gid)
                assert 'data-sbi-viz-type="pairplot"' in self.controller.render_pairplot(res2_gid, res1_gid)
                assert 'data-sbi-viz-type="subspace"' in self.controller.render_subspace(res1_gid, post_gid)

            # Inline online mode directly from Step 2 (no simulation_bank)
            inline_resp = json.loads(
                self.controller.launch_train_cde(
                    simulation_bank="",
                    estimator_kind="MAF",
                    hidden_dims_json="[10, 10]",
                    n_blocks_or_components="2",
                    n_epochs="4",
                    batch_size="8",
                    save_simulation_bank="false",
                    run_calibration="true",
                    n_calibration_sims="6",
                    calibration_posterior_samples="12",
                    sync="true",
                )
            )
            assert inline_resp["status"] == "finished"
            assert len(inline_resp["created"]["posteriors"]) == 1
            assert len(inline_resp["created"]["calibrations"]) == 1
            assert len(inline_resp["created"]["banks"]) == 0

            # DB count sanity
            assert dao.count_datatypes(self.test_project.id, SimulationBankIndex) == 1
            assert dao.count_datatypes(self.test_project.id, AmortizedPosteriorIndex) == 2
            assert dao.count_datatypes(self.test_project.id, PosteriorCalibrationReportIndex) == 2
            assert dao.count_datatypes(self.test_project.id, PosteriorResultIndex) == 2

            # Cache-buster query param & compare-toggle sync regressions
            hist_cached = self.controller.get_history_fragment(_="1700000000")
            assert len(hist_cached["results"]) >= 2

            # Self-compare suppression when selecting the compared result
            assert json.loads(self.controller.select_result(res2_gid, compare_result_gid=res1_gid))["status"] == "ok"
            assert self.controller.context.compare_result_gid == res1_gid
            assert json.loads(self.controller.select_result(res1_gid))["status"] == "ok"
            assert self.controller.context.compare_result_gid is None
            assert self.controller.context.get_step_config(4)["compare_result"] == ""

            # Explicit clearing via render_pairplot(compare_result_gid="") syncs both context & Step 4
            assert json.loads(self.controller.select_result(res2_gid, compare_result_gid=res1_gid))["status"] == "ok"
            cleared_ctx = self.controller.render_pairplot(result_gid=res2_gid, compare_result_gid="")
            assert json.loads(cleared_ctx["payload_json"])["has_compare"] is False
            assert self.controller.context.compare_result_gid is None
            assert self.controller.context.get_step_config(4)["compare_result"] == ""

            # Reset accepts cache-buster _ param
            reset_ctx = self.controller.reset_configuration(_="1700000001")
            assert reset_ctx["current_step"] == 1

    def test_project_switch_cleans_inference_context(self):
        other_project = TestFactory.create_project(self.test_user, "InferenceController_Other_Project")

        with patch("cherrypy.session", self.sess_mock, create=True):
            self.controller.context.update_state(
                current_step=3,
                selected_posterior_gid="deadbeef",
                active_viz_tab="calibration",
            )
            # Reselecting the same project keeps session state
            self.controller._mark_selected(self.test_project)
            assert self.controller.context.current_step == 3
            assert self.controller.context.selected_posterior_gid == "deadbeef"

            # Switching projects clears InferenceContext cleanly
            self.controller._mark_selected(other_project)
            assert self.controller.context.selected_posterior_gid is None
            assert self.controller.context.current_step == 1
            assert self.controller.context.active_viz_tab == "loss"

    def test_anti_idor_and_malformed_params_and_empty_tab_state(self):
        import pytest

        conn_a = TestFactory.import_zip_connectivity(self.test_user, self.test_project)
        other_project = TestFactory.create_project(self.test_user, "Inference_IDOR_Other")

        with patch("cherrypy.session", self.sess_mock, create=True):
            # Generate real posterior + result in project A
            self.controller.context.update_step_config(
                1,
                {
                    "connectivity": conn_a.gid,
                    "priors_json": json.dumps([{"name": "brain.a", "kind": "BoxUniform", "low": -2.5, "high": -1.8}]),
                    "features_json": '["mean"]',
                    "simulation_length": 10.0,
                    "monitor_period": 1.0,
                    "n_sims": 8,
                },
            )
            tr = json.loads(
                self.controller.launch_train_cde(
                    n_epochs="3",
                    batch_size="4",
                    run_calibration="false",
                    estimator_kind="MDN",
                    hidden_dims_json="[8]",
                    n_blocks_or_components="1",
                    sync="true",
                )
            )
            assert tr["status"] == "finished"
            post_a_gid = tr["created"]["posteriors"][0]["gid"]

            # Switch active session project to other_project (empty project)
            self.controller._mark_selected(other_project)
            assert self.controller.select_step(2, save_step="not-an-int")["current_step"] == 2

            # Rendering empty tabs still updates active_viz_tab
            self.controller.render_calibration()
            assert self.controller.context.active_viz_tab == "calibration"
            self.controller.render_subspace()
            assert self.controller.context.active_viz_tab == "subspace"

            # Cross-project GIDs are rejected on selection, reuse, launch, and explicit render
            assert json.loads(self.controller.select_posterior(post_a_gid))["status"] == "error"
            assert json.loads(self.controller.select_bank(conn_a.gid))["status"] == "error"
            assert json.loads(self.controller.launch_infer(posterior=post_a_gid, x_obs_json="[0.1]"))["status"] == "error"
            assert json.loads(
                self.controller.reuse_posterior(posterior_gid=post_a_gid, x_obs_json="[0.1]")
            )["status"] == "error"

            # Malformed numeric params handled cleanly without TypeError/ValueError
            bad_num = json.loads(
                self.controller.reuse_posterior(posterior_gid=post_a_gid, x_obs_json="[0.1]", n_samples="not-int")
            )
            assert bad_num["status"] == "error"

            with pytest.raises(LaunchException):
                self.controller.render_loss(posterior_gid=post_a_gid)
            with pytest.raises(LaunchException):
                self.controller.render_loss(posterior_gid="not-a-valid-uuid")
