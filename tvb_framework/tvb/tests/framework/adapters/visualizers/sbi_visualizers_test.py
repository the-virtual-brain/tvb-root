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
Tests for the four interactive SBI ``ABCDisplayer`` visualizers in ``sbi_visualizers.py``.
"""

import json
import math
from unittest.mock import patch

import numpy as np

from tvb.adapters.datatypes.db.inference import (
    AmortizedPosteriorIndex,
    PosteriorCalibrationReportIndex,
    PosteriorResultIndex,
)
from tvb.adapters.visualizers.sbi_visualizers import (
    ActiveSubspaceVisualizer,
    CdeTrainingLossVisualizer,
    PosteriorCalibrationDashboard,
    PosteriorPairplotVisualizer,
    _find_matching_posterior_for_result,
    _normalize_predictive_summary,
)
from tvb.basic.profile import TvbProfile
from tvb.core.adapters.abcadapter import ABCAdapter
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.project_service import initialize_storage
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
)
from tvb.inference.calibration import evaluate_calibration
from tvb.inference.npe import NPE, infer_posterior
from tvb.inference.priors import BoxUniform
from tvb.interfaces.web.controllers.decorators import env as jinja_env
from tvb.tests.framework.core.base_testcase import TransactionalTestCase
from tvb.tests.framework.core.factory import TestFactory


class TestSbiVisualizers(TransactionalTestCase):

    def transactional_setup_method(self):
        initialize_storage()
        self.test_user = TestFactory.create_user("SBI_Viz_User")
        self.test_project = TestFactory.create_project(self.test_user, "SBI_Viz_Project")
        self.op = TestFactory.create_operation(self.test_user, self.test_project)

        # Train a small ensemble posterior on synthetic 2D Gaussian-like problem
        rng = np.random.default_rng(7)
        self.prior = BoxUniform([-2.0, 0.5], [2.0, 3.0], names=["g", "tau"])
        theta = self.prior.sample(64, rng=rng)
        x = np.column_stack([theta[:, 0] * 1.5, theta[:, 1] - 0.5 * theta[:, 0], theta[:, 0] + theta[:, 1]])
        x += rng.normal(scale=0.1, size=x.shape)

        npe = NPE(
            estimator="MDN",
            ensemble_size=2,
            estimator_kwargs={"hidden_dims": [12, 12], "n_components": 2},
            backend="auto",
        )
        npe.fit(self.prior, theta, x, n_epochs=6, batch_size=16, patience=3, validation_fraction=0.2, seed=11)
        self.post_dt = npe.to_datatype(
            param_names=["g", "tau"],
            feature_names=["f0", "f1", "f2"],
            training_metadata={"runtime_sec": 0.42},
        )
        self.post_idx = self._store_dt(self.post_dt)

        theta_cal = self.prior.sample(16, rng=rng)
        x_cal = np.column_stack(
            [theta_cal[:, 0] * 1.5, theta_cal[:, 1] - 0.5 * theta_cal[:, 0], theta_cal[:, 0] + theta_cal[:, 1]]
        )
        self.cal_dt = evaluate_calibration(
            self.post_dt, self.prior, theta_cal, x_cal, n_posterior_samples=25, seed=19
        )
        self.cal_idx = self._store_dt(self.cal_dt)

        self.res1_dt = infer_posterior(
            self.post_dt, x_cal[0], n_samples=2400, seed=1, compute_active_subspace=True
        )
        self.res1_idx = self._store_dt(self.res1_dt)

        self.res2_dt = infer_posterior(
            self.post_dt, x_cal[1], n_samples=200, seed=2, compute_active_subspace=False
        )
        self.res2_idx = self._store_dt(self.res2_dt)

    def _store_dt(self, dt):
        idx = h5.store_complete(dt, self.op.id, self.test_project.name)
        idx.fk_from_operation = self.op.id
        return dao.store_entity(idx)

    @staticmethod
    def _render_displayer_html(result_dict):
        template = jinja_env.get_template(result_dict["mainContent"] + ".html")
        return template.render(deploy_context="", currentVersionJS="1", **result_dict)

    def test_visualizers_introspected_and_form_contracts(self):
        expected = [
            (CdeTrainingLossVisualizer, AmortizedPosteriorIndex, "posterior"),
            (PosteriorPairplotVisualizer, PosteriorResultIndex, "result"),
            (PosteriorCalibrationDashboard, PosteriorCalibrationReportIndex, "report"),
            (ActiveSubspaceVisualizer, PosteriorResultIndex, "result"),
        ]
        for viz_cls, req_idx, input_name in expected:
            algo = dao.get_algorithm_by_module(viz_cls.__module__, viz_cls.__name__)
            assert algo is not None, "{} was not introspected".format(viz_cls.__name__)
            viz = ABCAdapter.build_adapter(algo)
            form_cls = viz.get_form_class()
            form = form_cls()
            assert form is not None
            assert form_cls.get_required_datatype() is req_idx
            assert form_cls.get_input_name() == input_name
            # Empty ViewModel should safely return positive memory estimate
            empty_vm = viz.get_view_model_class()()
            mem = viz.get_required_memory_size(empty_vm)
            assert isinstance(mem, int) and mem > 0

    def test_cde_training_loss_visualizer_and_empty_state(self):
        viz = CdeTrainingLossVisualizer()
        vm = viz.get_view_model_class()(posterior=self.post_idx.gid)
        assert viz.get_required_memory_size(vm) > 0

        with patch.object(TvbProfile.current.web, "RENDER_HTML", True):
            res = viz.launch(vm)
            html = self._render_displayer_html(res)

        assert res["mainContent"] == "visualizers/sbi/loss_view"
        payload = json.loads(res["payload_json"])
        assert payload["has_data"] is True
        assert payload["estimator_kind"] == "MDN"
        assert payload["ensemble_size"] == 2
        assert payload["latent_dim"] == 2
        assert payload["runtime_sec"] == 0.42
        assert len(payload["train_curves"]) == 2
        assert len(payload["mean_train_curve"]) == len(payload["epochs"])
        assert payload["best_epoch"] is not None
        assert 'data-sbi-viz-type="loss"' in html
        assert "sbi_visualizers.js" in html

        # XSS escaping check & empty loss history fallback
        bad_post = AmortizedPosterior(
            estimator_kind="MAF",
            ensemble_size=1,
            param_names=["<script>alert(1)</script>"],
            feature_names=["f0"],
            loss_history=np.empty(0, dtype=np.float64),
            val_loss_history=np.empty(0, dtype=np.float64),
        )
        bad_idx = self._store_dt(bad_post)
        res_empty = viz.launch(viz.get_view_model_class()(posterior=bad_idx.gid))
        assert "</script>" not in res_empty["payload_json"]
        empty_payload = json.loads(res_empty["payload_json"])
        assert empty_payload["has_data"] is False

    def test_posterior_pairplot_visualizer_with_compare_prior_and_predictive(self):
        viz = PosteriorPairplotVisualizer()
        vm = viz.get_view_model_class()(
            result=self.res1_idx.gid,
            compare_result=self.res2_idx.gid,
            posterior=self.post_idx.gid,
        )
        assert viz.get_required_memory_size(vm) > 0

        with patch.object(TvbProfile.current.web, "RENDER_HTML", True):
            res = viz.launch(vm)
            html = self._render_displayer_html(res)

        assert res["mainContent"] == "visualizers/sbi/pairplot_view"
        payload = json.loads(res["payload_json"])
        assert payload["has_data"] is True
        assert payload["has_compare"] is True
        assert payload["has_prior"] is True
        assert payload["has_predictive_summary"] is False
        assert payload["n_samples_total"] == 2400
        assert payload["n_samples_displayed"] == 1500  # bounded for fast Canvas rendering
        assert len(payload["summary"]) == 2
        assert len(payload["compare_summary"]) == 2
        assert "1_0" in payload["contours"]
        assert payload["contours"]["1_0"]["compare_grid"] is not None
        assert len(payload["marginals"][0]["prior_pdf"]) > 0
        assert 'data-sbi-viz-type="pairplot"' in html

        # Without optional compare_result / posterior
        vm_min = viz.get_view_model_class()(result=self.res2_idx.gid)
        res_min = viz.launch(vm_min)
        p_min = json.loads(res_min["payload_json"])
        assert p_min["has_data"] is True
        assert p_min["has_compare"] is False

        # Non-empty predictive_summary & NaN/Inf guarding
        noisy_res = PosteriorResult(
            param_names=["g", "tau"],
            samples=np.array([[0.1, 1.0], [np.nan, 2.0], [0.2, 1.5], [0.3, 1.7], [0.4, 1.8]]),
            x_obs=np.array([0.1, np.inf, 0.3]),
        )
        ps_samples = np.random.default_rng(3).normal(size=(30, 3))
        ps_payload = PosteriorPairplotVisualizer.build_payload(
            noisy_res,
            predictive_summary={"samples": ps_samples, "feature_names": ["f0", "f1", "f2"]},
        )
        assert ps_payload["has_data"] is True
        assert ps_payload["has_predictive_summary"] is True
        assert len(ps_payload["predictive_summary"]["q50"]) == 3
        # Ensure json serialization rejects zero NaNs/Infs
        serialized = json.dumps(ps_payload, allow_nan=False)
        assert math.isfinite(ps_payload["predictive_summary"]["q50"][0])
        assert "NaN" not in serialized

    def test_posterior_calibration_dashboard(self):
        viz = PosteriorCalibrationDashboard()
        vm = viz.get_view_model_class()(report=self.cal_idx.gid)
        assert viz.get_required_memory_size(vm) > 0

        with patch.object(TvbProfile.current.web, "RENDER_HTML", True):
            res = viz.launch(vm)
            html = self._render_displayer_html(res)

        assert res["mainContent"] == "visualizers/sbi/calibration_view"
        payload = json.loads(res["payload_json"])
        assert payload["has_data"] is True
        assert payload["n_calibration"] == 16
        assert payload["n_posterior_samples"] == 25
        assert len(payload["sbc_ecdf"]["curves"]) == 2
        assert len(payload["sbc_ecdf"]["band_low"]) == len(payload["sbc_ecdf"]["t_grid"])
        assert len(payload["coverage"]["tarp_levels"]) == 2
        assert len(payload["contraction_recovery"]["per_param"]) == 2
        assert payload["summary_cards"]["overall_status"] in ("PASS", "WARN", "FAIL")
        assert 'data-sbi-viz-type="calibration"' in html

        # Empty calibration report fallback
        empty_cal = PosteriorCalibrationReport(param_names=["g", "tau"], n_calibration=0, n_posterior_samples=0)
        empty_idx = self._store_dt(empty_cal)
        res_empty = viz.launch(viz.get_view_model_class()(report=empty_idx.gid))
        assert json.loads(res_empty["payload_json"])["has_data"] is False

    def test_active_subspace_visualizer_and_missing_subspace_fallback(self):
        viz = ActiveSubspaceVisualizer()
        vm_full = viz.get_view_model_class()(result=self.res1_idx.gid, posterior=self.post_idx.gid)
        assert viz.get_required_memory_size(vm_full) > 0

        with patch.object(TvbProfile.current.web, "RENDER_HTML", True):
            res_full = viz.launch(vm_full)
            html_full = self._render_displayer_html(res_full)

        assert res_full["mainContent"] == "visualizers/sbi/subspace_view"
        payload_full = json.loads(res_full["payload_json"])
        assert payload_full["has_data"] is True
        assert payload_full["has_active_subspace"] is True
        assert len(payload_full["eigenvalues"]) == 2
        assert payload_full["eigenvalues"][0] >= payload_full["eigenvalues"][1]
        assert abs(sum(payload_full["explained_variance_ratio"]) - 1.0) < 1e-6
        assert len(payload_full["eigenvectors"]) == 2
        assert payload_full["estimator_info"]["estimator_kind"] == "MDN"
        assert 'data-sbi-viz-type="subspace"' in html_full

        # Missing active subspace fallback (res2 has compute_active_subspace=False)
        vm_empty = viz.get_view_model_class()(result=self.res2_idx.gid)
        with patch.object(TvbProfile.current.web, "RENDER_HTML", True):
            res_empty = viz.launch(vm_empty)
            html_empty = self._render_displayer_html(res_empty)

        p_empty = json.loads(res_empty["payload_json"])
        assert p_empty["has_data"] is True
        assert p_empty["has_active_subspace"] is False
        assert "Active subspace was not computed" in p_empty["empty_message"]
        assert "Active subspace was not computed" in html_empty

    def test_compare_permutation_incompatible_dim_nan_joint_masks_and_project_isolation(self):
        # 1) Permuted compare_result aligns BOTH samples AND summary vectors
        res_perm = PosteriorResult(
            samples=np.column_stack([self.res2_dt.samples[:, 1], self.res2_dt.samples[:, 0]]),
            param_names=["tau", "g"],
            map_estimate=np.array([9.99, -1.11]),
            posterior_mean=np.array([2.22, -0.55]),
            posterior_std=np.array([0.44, 0.22]),
            posterior_q05=np.array([1.50, -0.90]),
            posterior_q50=np.array([2.20, -0.55]),
            posterior_q95=np.array([2.90, -0.20]),
        )
        p_perm = PosteriorPairplotVisualizer.build_payload(
            self.res1_dt, compare_dt=res_perm, posterior_dt=self.post_dt
        )
        assert p_perm["has_compare"] is True
        assert p_perm["compare_warning"] == ""
        assert p_perm["compare_summary"][0]["name"] == "g"
        assert math.isclose(p_perm["compare_summary"][0]["map"], -1.11)
        assert math.isclose(p_perm["compare_summary"][0]["mean"], -0.55)
        assert p_perm["compare_summary"][1]["name"] == "tau"
        assert math.isclose(p_perm["compare_summary"][1]["map"], 9.99)
        assert math.isclose(p_perm["compare_summary"][1]["mean"], 2.22)

        # 2) Incompatible compare_result emits compare_warning cleanly
        res_incompat = PosteriorResult(
            samples=np.ones((20, 3), dtype=np.float64),
            param_names=["x", "y", "z"],
        )
        p_bad_cmp = PosteriorPairplotVisualizer.build_payload(
            self.res1_dt, compare_dt=res_incompat, posterior_dt=self.post_dt
        )
        assert p_bad_cmp["has_compare"] is False
        assert "Cannot overlay comparison posterior" in p_bad_cmp["compare_warning"]

        # 3) dim == 1 support in Pairplot and ActiveSubspace
        res_1d = PosteriorResult(
            samples=np.linspace(-1.0, 1.0, 40)[:, None],
            param_names=["only_p"],
            active_eigenvalues=np.array([3.5]),
            active_eigenvectors=np.array([[1.0]]),
        )
        p_1d = PosteriorPairplotVisualizer.build_payload(res_1d)
        assert p_1d["has_data"] is True
        assert p_1d["param_dim"] == 1
        as_1d = ActiveSubspaceVisualizer.build_payload(res_1d)
        assert as_1d["has_active_subspace"] is True
        assert as_1d["param_dim"] == 1
        assert as_1d["n_modes"] == 1

        # 4) Joint NaN masks in predictive_summary, calibration, and active subspace + all-N/A overall_status
        ps = _normalize_predictive_summary(
            {
                "feature_names": ["f0", "f1", "f2"],
                "q05": [float("nan"), 1.0, 2.0],
                "q50": [0.5, 1.5, 2.5],
                "q95": [0.9, 2.0, 3.0],
            },
            np.array([0.4, 1.4, 2.4]),
        )
        assert ps["feature_names"] == ["f1", "f2"]
        assert ps["observed"] == [1.4, 2.4]

        nan_cal = PosteriorCalibrationReport(
            coverage_levels=np.array([0.5, 0.9]),
            hpd_coverage=np.array([float("nan"), 0.88]),
            param_names=["p0", "p1"],
            shrinkage=np.array([[0.5, 0.6]]),
        )
        cal_p = PosteriorCalibrationDashboard.build_payload(nan_cal)
        assert cal_p["coverage"]["stored_levels"] == [0.9]
        assert cal_p["coverage"]["stored_hpd"] == [0.88]

        empty_checks_cal = PosteriorCalibrationReport(
            coverage_levels=np.array([0.5]),
            hpd_coverage=np.array([]),
            param_names=["p0"],
        )
        assert PosteriorCalibrationDashboard.build_payload(empty_checks_cal)["summary_cards"]["overall_status"] == "N/A"

        as_nan = PosteriorResult(
            samples=np.ones((5, 2)),
            param_names=["p0", "p1"],
            active_eigenvalues=np.array([float("nan"), 2.0]),
            active_eigenvectors=np.array([[0.1, 0.8], [0.2, -0.6]]),
        )
        as_p = ActiveSubspaceVisualizer.build_payload(as_nan)
        assert as_p["eigenvalues"] == [2.0]
        assert as_p["n_modes"] == 1
        assert abs(as_p["eigenvectors"][0][0] - 0.8) < 1e-6

        # 5) Project isolation (IDOR) across all 4 visualizers + _find_matching_posterior_for_result
        other_project = TestFactory.create_project(self.test_user, "SBI_Viz_OtherProject")
        import pytest

        for viz_cls, args in (
            (CdeTrainingLossVisualizer, (self.post_idx.gid,)),
            (PosteriorCalibrationDashboard, (self.cal_idx.gid,)),
            (PosteriorPairplotVisualizer, (self.res1_idx.gid,)),
            (ActiveSubspaceVisualizer, (self.res1_idx.gid,)),
        ):
            v = viz_cls()
            v.current_project_id = other_project.id
            with pytest.raises(LaunchException):
                v.prepare_display_params(*args)

        assert _find_matching_posterior_for_result(self.res1_dt, project_id=other_project.id) is None
        assert _find_matching_posterior_for_result(self.res1_dt, project_id=self.test_project.id) is not None
