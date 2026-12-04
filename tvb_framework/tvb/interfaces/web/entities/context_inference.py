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
CherryPy session context for the ``/burst/inference/`` 3-column SBI & CDE cockpit.
"""

import copy

import cherrypy

from tvb.adapters.analyzers.sbi_adapters import DEFAULT_PRIORS_JSON
from tvb.interfaces.web.controllers import common


def default_inference_state():
    """Return a fresh default session dictionary for the 4-step SBI wizard."""
    return {
        "current_step": 1,
        "active_viz_tab": "loss",
        "selected_bank_gid": None,
        "selected_posterior_gid": None,
        "selected_calibration_gid": None,
        "selected_result_gid": None,
        "compare_result_gid": None,
        "last_operation_id": None,
        "step_configs": {
            "1": {
                "mosaic_network": "",
                "connectivity": "",
                "priors_json": DEFAULT_PRIORS_JSON,
                "features_json": '["mean", "std"]',
                "simulation_length": 200.0,
                "monitor_period": 1.0,
                "n_sims": 256,
                "chunk_size": 0,
                "seed": 42,
                "noise_seed": 1337,
                "backend": "auto",
            },
            "2": {
                "simulation_bank": "",
                "estimator_kind": "MAF",
                "ensemble_size": 1,
                "hidden_dims_json": "[32, 32]",
                "n_blocks_or_components": 5,
                "n_epochs": 80,
                "batch_size": 64,
                "learning_rate": 1e-3,
                "patience": 15,
                "validation_fraction": 0.1,
                "attn_type": "softmax",
                "save_simulation_bank": False,
                "run_calibration": True,
                "n_calibration_sims": 32,
                "calibration_posterior_samples": 100,
                "seed": 42,
                "noise_seed": 1337,
                "backend": "auto",
            },
            "3": {
                "posterior": "",
                "calibration_bank": "",
                "mosaic_network": "",
                "connectivity": "",
                "simulation_length": 200.0,
                "monitor_period": 1.0,
                "n_calibration": 64,
                "n_posterior_samples": 100,
                "seed": 123,
                "noise_seed": 2025,
            },
            "4": {
                "posterior": "",
                "observed_time_series": "",
                "x_obs_json": "",
                "n_samples": 2000,
                "seed": 0,
                "compute_active_subspace": True,
                "compare_result": "",
            },
        },
    }


class InferenceContext(object):
    """Session-backed state container for ``InferenceController``."""

    KEY_INFERENCE_STATE = "inference_cockpit_state"
    VALID_VIZ_TABS = ("loss", "calibration", "pairplot", "subspace")
    VALID_STEPS = (1, 2, 3, 4)

    @property
    def project(self):
        return common.get_current_project()

    @property
    def logged_user(self):
        return common.get_logged_user()

    @property
    def state(self):
        lock = hasattr(cherrypy, "session") and hasattr(cherrypy.session, "acquire_lock")
        if lock:
            cherrypy.session.acquire_lock()
        try:
            stored = common.get_from_session(self.KEY_INFERENCE_STATE)
            if not isinstance(stored, dict):
                stored = default_inference_state()
                common.add2session(self.KEY_INFERENCE_STATE, stored)
            return copy.deepcopy(stored)
        finally:
            if lock:
                cherrypy.session.release_lock()

    def _mutate_state(self, mutator_fn):
        lock = hasattr(cherrypy, "session") and hasattr(cherrypy.session, "acquire_lock")
        if lock:
            cherrypy.session.acquire_lock()
        try:
            stored = common.get_from_session(self.KEY_INFERENCE_STATE)
            st = copy.deepcopy(stored) if isinstance(stored, dict) else default_inference_state()
            mutator_fn(st)
            common.add2session(self.KEY_INFERENCE_STATE, copy.deepcopy(st))
            return st
        finally:
            if lock:
                cherrypy.session.release_lock()

    def _save_state(self, state_dict):
        common.add2session(self.KEY_INFERENCE_STATE, copy.deepcopy(state_dict))
        return state_dict

    @property
    def current_step(self):
        step = int(self.state.get("current_step", 1) or 1)
        return step if step in self.VALID_STEPS else 1

    @current_step.setter
    def current_step(self, step_index):
        step = int(step_index)
        if step not in self.VALID_STEPS:
            step = 1
        self._mutate_state(lambda st: st.__setitem__("current_step", step))

    @property
    def active_viz_tab(self):
        tab = self.state.get("active_viz_tab", "loss")
        return tab if tab in self.VALID_VIZ_TABS else "loss"

    @active_viz_tab.setter
    def active_viz_tab(self, tab_name):
        if tab_name in self.VALID_VIZ_TABS:
            self._mutate_state(lambda st: st.__setitem__("active_viz_tab", tab_name))

    @property
    def selected_bank_gid(self):
        return self.state.get("selected_bank_gid")

    @property
    def selected_posterior_gid(self):
        return self.state.get("selected_posterior_gid")

    @property
    def selected_calibration_gid(self):
        return self.state.get("selected_calibration_gid")

    @property
    def selected_result_gid(self):
        return self.state.get("selected_result_gid")

    @property
    def compare_result_gid(self):
        return self.state.get("compare_result_gid")

    @property
    def last_operation_id(self):
        return self.state.get("last_operation_id")

    def get_step_config(self, step_index):
        key = str(int(step_index))
        st = self.state
        defaults = default_inference_state()["step_configs"].get(key, {})
        cfg = dict(defaults)
        cfg.update(st.get("step_configs", {}).get(key, {}))
        return cfg

    def update_state(self, **kwargs):
        def _apply(st):
            for key, value in kwargs.items():
                if key == "current_step":
                    step = int(value)
                    st["current_step"] = step if step in self.VALID_STEPS else 1
                elif key == "active_viz_tab":
                    if value in self.VALID_VIZ_TABS:
                        st["active_viz_tab"] = value
                elif key in st:
                    st[key] = value
        return self._mutate_state(_apply)

    def update_step_config(self, step_index, values):
        key = str(int(step_index))
        if key not in ("1", "2", "3", "4"):
            return self.state

        def _apply(st):
            step_cfgs = st.setdefault("step_configs", default_inference_state()["step_configs"])
            cfg = step_cfgs.setdefault(key, default_inference_state()["step_configs"][key])
            for k, v in (values or {}).items():
                if k in cfg:
                    cfg[k] = v
        return self._mutate_state(_apply)

    def reset(self):
        def _apply(st):
            st.clear()
            st.update(default_inference_state())
        return self._mutate_state(_apply)

    @staticmethod
    def clean_project_data_from_session():
        common.remove_from_session(InferenceContext.KEY_INFERENCE_STATE)
