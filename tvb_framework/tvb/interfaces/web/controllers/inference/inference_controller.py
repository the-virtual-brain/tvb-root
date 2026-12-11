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
Web controller for the ``/burst/inference/`` 3-column Simulation-Based Inference (SBI)
and Conditional Density Estimation (CDE) cockpit.
"""

import cherrypy

from tvb.adapters.analyzers.sbi_adapters import (
    CalibratePosteriorAdapter,
    InferPosteriorAdapter,
    SimulatePriorBankAdapter,
    TrainCdePosteriorAdapter,
)
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.services.inference_service import (
    SBI_STEP_TITLES,
    InferenceService,
    _parse_bool,
    _parse_int,
)
from tvb.interfaces.web.controllers.autologging import traced
from tvb.interfaces.web.controllers.burst.base_controller import BurstBaseController
from tvb.interfaces.web.controllers.decorators import (
    context_selected,
    expose_fragment,
    expose_json,
    expose_page,
    settings,
)
from tvb.interfaces.web.entities.context_inference import InferenceContext
from tvb.interfaces.web.structure import WebStructure


@traced
class InferenceController(BurstBaseController):
    """3-column cockpit mounted at ``/burst/inference/``."""

    def __init__(self):
        BurstBaseController.__init__(self)
        self.context = InferenceContext()
        self.inference_service = InferenceService()

    def _build_history_context(self):
        history = self.inference_service.get_inference_history(self.context.project.id)
        return {
            **history,
            "state": self.context.state,
            "inputs": self.inference_service.get_project_inputs(self.context.project.id),
        }

    def _build_step_context(self, step_index=None, errors=None):
        step = int(step_index if step_index is not None else self.context.current_step)
        if step not in InferenceContext.VALID_STEPS:
            step = 1
        self.context.current_step = step
        inputs = self.inference_service.get_project_inputs(self.context.project.id)
        step_config = self.context.get_step_config(step)
        return {
            "current_step": step,
            "step_title": SBI_STEP_TITLES[step],
            "step_titles": SBI_STEP_TITLES,
            "step_config": step_config,
            "step1_config": self.context.get_step_config(1),
            "state": self.context.state,
            "inputs": inputs,
            "step_errors": list(errors or []),
        }

    def _render_active_tab_context(self):
        tab = self.context.active_viz_tab
        project_id = self.context.project.id
        if tab == "calibration":
            ctx = self.inference_service.render_calibration(project_id, self.context)
            template_name = "visualizers/sbi/calibration_view.html"
        elif tab == "pairplot":
            ctx = self.inference_service.render_pairplot(project_id, self.context)
            template_name = "visualizers/sbi/pairplot_view.html"
        elif tab == "subspace":
            ctx = self.inference_service.render_subspace(project_id, self.context)
            template_name = "visualizers/sbi/subspace_view.html"
        else:
            ctx = self.inference_service.render_loss(project_id, self.context)
            template_name = "visualizers/sbi/loss_view.html"
        return tab, template_name, ctx

    def _launch_step(self, step_index, adapter_cls, build_vm_fn, data):
        payload = dict(data or {})
        try:
            sync = _parse_bool(payload.pop("sync", False), False)
            coerced = self.inference_service.coerce_step_values(step_index, payload)
            self.context.update_step_config(step_index, coerced)
            cfg = self.context.get_step_config(step_index)
            step1_cfg = self.context.get_step_config(1)
            errs = self.inference_service.validate_step_config(
                step_index,
                cfg,
                step1_cfg=step1_cfg,
                project_id=self.context.project.id,
            )
            if errs:
                return {"status": "error", "error": "; ".join(errs), "errors": errs}
            vm = build_vm_fn(cfg, step1_cfg)
            return self.inference_service.launch_adapter(
                self.context.logged_user,
                self.context.project,
                self.context,
                adapter_cls,
                vm,
                sync=sync,
            )
        except LaunchException as err:
            return {"status": "error", "error": str(err), "errors": [str(err)]}
        except Exception as err:
            self.logger.exception("SBI adapter launch failed: %s", err)
            return {"status": "error", "error": str(err), "errors": [str(err)]}

    # ---------------------------------------------------------------- Page & Wizard

    @expose_page
    @settings
    @context_selected
    def index(self):
        history_ctx = self._build_history_context()
        step_ctx = self._build_step_context()
        active_tab, initial_viz_template, viz_ctx = self._render_active_tab_context()

        template_spec = {
            "mainContent": "burst/main_inference",
            "title": "Bayesian Inference Cockpit",
            "includedResources": "project/included_resources",
            "active_viz_tab": active_tab,
            "initial_viz_template": initial_viz_template,
            **history_ctx,
            **step_ctx,
            **viz_ctx,
        }
        cherrypy.response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        cherrypy.response.headers["Pragma"] = "no-cache"
        cherrypy.response.headers["Expires"] = "0"
        return self.fill_default_attributes(template_spec, subsection=WebStructure.SUB_SECTION_INFERENCE)

    @expose_fragment("burst/inference_history")
    @context_selected
    def get_history_fragment(self, **_data):
        return self._build_history_context()

    @expose_fragment("burst/inference_step_fragment")
    @context_selected
    def select_step(self, step_index=1, **data):
        try:
            step = _parse_int(step_index, 1, "step_index")
        except LaunchException:
            step = 1
        if step not in InferenceContext.VALID_STEPS:
            step = 1
        save_step = data.pop("save_step", None)
        if save_step is not None and data:
            try:
                save_step_int = _parse_int(save_step, None, "save_step")
                if save_step_int in InferenceContext.VALID_STEPS:
                    coerced = self.inference_service.coerce_step_values(save_step_int, data)
                    self.context.update_step_config(save_step_int, coerced)
            except LaunchException:
                pass
        return self._build_step_context(step_index=step)

    @expose_json
    @context_selected
    def update_step_config(self, step_index=None, **data):
        try:
            step = _parse_int(
                step_index if step_index is not None else self.context.current_step,
                self.context.current_step,
                "step_index",
            )
            if step not in InferenceContext.VALID_STEPS:
                raise LaunchException("step_index must be in 1..4 (got {!r}).".format(step))
            coerced = self.inference_service.coerce_step_values(step, data)
            state = self.context.update_step_config(step, coerced)
            cfg = self.context.get_step_config(step)
            errs = self.inference_service.validate_step_config(
                step,
                cfg,
                step1_cfg=self.context.get_step_config(1),
                project_id=self.context.project.id,
            )
            return {
                "status": "ok" if not errs else "error",
                "valid": len(errs) == 0,
                "errors": errs,
                "state": state,
            }
        except LaunchException as err:
            return {"status": "error", "valid": False, "error": str(err), "errors": [str(err)]}

    @expose_fragment("burst/inference_step_fragment")
    @context_selected
    def reset_configuration(self, **_data):
        self.context.reset()
        return self._build_step_context(step_index=1)

    # ---------------------------------------------------------------- Adapter launches

    @expose_json
    @context_selected
    def launch_prior_bank(self, **data):
        return self._launch_step(
            1,
            SimulatePriorBankAdapter,
            lambda cfg, _s1: self.inference_service.build_prior_bank_view_model(cfg),
            data,
        )

    @expose_json
    @context_selected
    def launch_train_cde(self, **data):
        return self._launch_step(
            2,
            TrainCdePosteriorAdapter,
            lambda cfg, s1: self.inference_service.build_train_cde_view_model(cfg, s1),
            data,
        )

    @expose_json
    @context_selected
    def launch_calibrate(self, **data):
        return self._launch_step(
            3,
            CalibratePosteriorAdapter,
            lambda cfg, s1: self.inference_service.build_calibrate_view_model(
                cfg, step1_cfg=s1, context_bank_gid=self.context.selected_bank_gid
            ),
            data,
        )

    @expose_json
    @context_selected
    def launch_infer(self, **data):
        return self._launch_step(
            4,
            InferPosteriorAdapter,
            lambda cfg, _s1: self.inference_service.build_infer_view_model(cfg),
            data,
        )

    # ---------------------------------------------------------------- History selection & 1-click reuse

    @expose_json
    @context_selected
    def select_bank(self, bank_gid=None, **data):
        try:
            state = self.inference_service.select_entity_into_context(
                self.context, "bank", bank_gid or data.get("gid")
            )
            return {"status": "ok", "state": state}
        except LaunchException as err:
            return {"status": "error", "error": str(err)}

    @expose_json
    @context_selected
    def select_posterior(self, posterior_gid=None, **data):
        try:
            state = self.inference_service.select_entity_into_context(
                self.context, "posterior", posterior_gid or data.get("gid")
            )
            return {"status": "ok", "state": state}
        except LaunchException as err:
            return {"status": "error", "error": str(err)}

    @expose_json
    @context_selected
    def select_result(self, result_gid=None, compare_result_gid=None, **data):
        try:
            state = self.inference_service.select_entity_into_context(
                self.context,
                "result",
                result_gid or data.get("gid"),
                compare_gid=compare_result_gid,
            )
            return {"status": "ok", "state": state}
        except LaunchException as err:
            return {"status": "error", "error": str(err)}

    @expose_json
    @context_selected
    def select_calibration(self, report_gid=None, **data):
        try:
            state = self.inference_service.select_entity_into_context(
                self.context, "calibration", report_gid or data.get("gid")
            )
            return {"status": "ok", "state": state}
        except LaunchException as err:
            return {"status": "error", "error": str(err)}

    @expose_json
    @context_selected
    def reuse_posterior(self, posterior_gid=None, observation_gid=None, **data):
        try:
            sync = _parse_bool(data.get("sync", False), False)
            n_samples = _parse_int(data.get("n_samples"), 2000, "n_samples") if "n_samples" in data else 2000
            if n_samples <= 0:
                raise LaunchException("n_samples must be >= 1.")
            seed = _parse_int(data.get("seed"), 0, "seed") if "seed" in data else 0
            compute_as = (
                _parse_bool(data.get("compute_active_subspace"), True)
                if "compute_active_subspace" in data
                else True
            )
            return self.inference_service.reuse_posterior(
                self.context.logged_user,
                self.context.project,
                self.context,
                posterior_gid=posterior_gid,
                observation_gid=observation_gid or data.get("observed_time_series"),
                x_obs_json=data.get("x_obs_json", ""),
                n_samples=n_samples,
                seed=seed,
                compute_active_subspace=compute_as,
                compare_result_gid=data.get("compare_result_gid"),
                sync=sync,
            )
        except LaunchException as err:
            return {"status": "error", "error": str(err)}
        except Exception as err:
            self.logger.exception("reuse_posterior failed: %s", err)
            return {"status": "error", "error": str(err)}

    # ---------------------------------------------------------------- Col 3 visualizers & status

    @expose_fragment("visualizers/sbi/loss_view")
    @context_selected
    def render_loss(self, posterior_gid=None, **_data):
        return self.inference_service.render_loss(
            self.context.project.id, self.context, posterior_gid=posterior_gid
        )

    @expose_fragment("visualizers/sbi/calibration_view")
    @context_selected
    def render_calibration(self, report_gid=None, **_data):
        return self.inference_service.render_calibration(
            self.context.project.id, self.context, report_gid=report_gid
        )

    @expose_fragment("visualizers/sbi/pairplot_view")
    @context_selected
    def render_pairplot(self, result_gid=None, compare_result_gid=None, **_data):
        return self.inference_service.render_pairplot(
            self.context.project.id,
            self.context,
            result_gid=result_gid,
            compare_result_gid=compare_result_gid,
        )

    @expose_fragment("visualizers/sbi/subspace_view")
    @context_selected
    def render_subspace(self, result_gid=None, posterior_gid=None, **_data):
        return self.inference_service.render_subspace(
            self.context.project.id,
            self.context,
            result_gid=result_gid,
            posterior_gid=posterior_gid,
        )

    @expose_json
    @context_selected
    def get_operation_status(self, operation_id=None, **_data):
        if operation_id is None:
            operation_id = self.context.last_operation_id
        if operation_id is None:
            return {"status": "idle", "has_finished": True}
        try:
            op_id = int(operation_id)
        except (TypeError, ValueError):
            return {"status": "error", "error": "Invalid operation_id {!r}".format(operation_id)}
        return self.inference_service.get_operation_status(
            op_id, self.context.project.id, context=self.context
        )
