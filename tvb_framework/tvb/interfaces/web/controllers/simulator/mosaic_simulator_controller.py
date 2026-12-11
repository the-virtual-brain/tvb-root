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

import copy
from datetime import datetime
import json
import threading
import uuid
import cherrypy

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.adapters.forms.mosaic_simulator_fragments import (
    MosaicConnectivityFragment,
    MosaicModelsFragment,
    MosaicMonitorsFragment,
    MosaicProjectionsFragment,
    MosaicSubnetworksFragment,
)
from tvb.adapters.simulator.mosaic_simulator_adapter import MosaicSimulatorAdapter
from tvb.config.init.introspector_registry import IntrospectionRegistry
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel
from tvb.core.entities.generic_attributes import GenericAttributes
from tvb.core.entities.load import load_entity_in_project
from tvb.core.entities.model.model_burst import BurstConfiguration
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.burst_service import BurstService, MAX_BURSTS_DISPLAYED
from tvb.core.services.mosaic_simulator_service import MosaicSimulatorService, MosaicSubnetworkException
from tvb.core.services.simulator_service import SimulatorService
from tvb.interfaces.web.controllers import common
from tvb.interfaces.web.controllers.autologging import traced
from tvb.interfaces.web.controllers.burst.base_controller import BurstBaseController
from tvb.interfaces.web.controllers.decorators import (
    context_selected,
    expose_fragment,
    expose_json,
    expose_page,
    parse_positional_params,
    settings,
)
from tvb.interfaces.web.controllers.simulator.simulator_fragment_rendering_rules import POST_REQUEST
from tvb.interfaces.web.entities.context_mosaic_simulator import MosaicSimulatorContext
from tvb.storage.storage_interface import StorageInterface


class MosaicSimulatorURLs(object):
    SET_CONNECTIVITY_URL = '/burst/mosaic/set_connectivity'
    # the wizard step listing the saved Subnetworks, shown in the cockpit configuration column
    SET_SUBNETWORKS_URL = '/burst/mosaic/set_subnetworks'
    # the board on which the regions are grouped, shown in the contextual configuration column
    CONFIGURE_SUBNETWORKS_URL = '/burst/mosaic/configure_subnetworks'
    SAVE_SUBNETWORKS_URL = '/burst/mosaic/save_subnetworks'
    ADD_SUBNETWORK_URL = '/burst/mosaic/add_subnetwork'
    REMOVE_SUBNETWORK_URL = '/burst/mosaic/remove_subnetwork'
    RENAME_SUBNETWORK_URL = '/burst/mosaic/rename_subnetwork'
    MOVE_REGIONS_URL = '/burst/mosaic/move_regions'
    SET_MODELS_URL = '/burst/mosaic/set_models'
    SET_PROJECTIONS_URL = '/burst/mosaic/set_projections'
    SET_MONITORS_URL = '/burst/mosaic/set_monitors'
    LAUNCH_URL = '/burst/mosaic/launch'
    LOAD_BURST_URL = '/burst/mosaic/load_burst'
    SET_FRAGMENT_URL = '/burst/mosaic/set_fragment_url'
    # the wizard steps, in order: the ones a page reload may bring back on screen
    WIZARD_STEPS = (
        SET_CONNECTIVITY_URL,
        SET_SUBNETWORKS_URL,
        SET_MODELS_URL,
        SET_PROJECTIONS_URL,
        SET_MONITORS_URL,
    )


class MosaicSimulatorFragmentRenderingRules(object):
    FIRST_FORM_URL = MosaicSimulatorURLs.SET_CONNECTIVITY_URL

    def __init__(self, form, form_action_url, previous_form_action_url=None, is_first_fragment=False,
                 is_subnetworks_summary_fragment=False, fragment_title=None, next_button_label='Next',
                 previous_button_label='Previous', next_button_enabled=True, include_next_button=True,
                 include_launch_button=False, launch_url=MosaicSimulatorURLs.LAUNCH_URL,
                 region_labels=None, subnetworks=None, context_form_url=None, context_title=None,
                 is_modified=False, load_error=None):
        self.form = form
        self.form_action_url = form_action_url
        self.previous_form_action_url = previous_form_action_url
        self.is_first_fragment = is_first_fragment
        # the wizard step listing what the grouping board produced
        self.is_subnetworks_summary_fragment = is_subnetworks_summary_fragment
        self.fragment_title = fragment_title
        self.next_button_label = next_button_label
        self.previous_button_label = previous_button_label
        self.next_button_enabled = next_button_enabled
        self.include_next_button = include_next_button
        self.include_launch_button = include_launch_button
        self.launch_url = launch_url
        self.region_labels = region_labels
        self.subnetworks = subnetworks
        # The configuration this step exposes in the third column, when it has one. That column follows
        # the step being configured, and is emptied again for the steps declaring nothing here.
        self.context_form_url = context_form_url
        self.context_title = context_title
        # True while the board holds a grouping that was not saved onto the configuration yet
        self.is_modified = is_modified
        # set instead of a board when the grouping can not be configured, e.g. without a Connectivity
        self.load_error = load_error

    @property
    def include_previous_button(self):
        return not self.is_first_fragment

    @property
    def subnetwork_rows(self):
        """
        One row per Subnetwork for the summary step: its name and the regions assigned to it, keeping
        the original Connectivity indices next to the labels.
        """
        labels = self.region_labels or []
        rows = []
        for subnetwork in self.subnetworks or []:
            node_indices = list(subnetwork.node_indices)
            rows.append({
                'name': subnetwork.name,
                'count': len(node_indices),
                'regions': [{'index': node_index,
                             'label': labels[node_index] if node_index < len(labels) else str(node_index)}
                            for node_index in node_indices]
            })
        return rows

    @property
    def subnetworks_json(self):
        """
        The Subnetwork configuration, as consumed by the mosaic_subnetworks.js client side component.
        """
        payload = json.dumps({
            'region_labels': self.region_labels or [],
            'subnetworks': MosaicSimulatorService.to_json_ready(self.subnetworks or []),
            'is_modified': self.is_modified
        })
        # the result is inlined inside a <script> tag, so no region label may close it
        return payload.replace('<', '\\u003c')

    def to_dict(self):
        return {"renderer": self, "isCallout": False}


@traced
class MosaicSimulatorController(BurstBaseController):

    def __init__(self):
        BurstBaseController.__init__(self)
        self.context = MosaicSimulatorContext()
        self.simulator_service = SimulatorService()
        self.burst_service = BurstService()
        self.mosaic_simulator_service = MosaicSimulatorService()

    @staticmethod
    def get_available_mosaic_bursts(project_id):
        return dao.get_mosaic_bursts_for_project(
            project_id,
            MosaicSimulatorAdapter.__name__,
            algorithm_module=MosaicSimulatorAdapter.__module__,
            page_size=MAX_BURSTS_DISPLAYED,
        )

    def _get_mosaic_algorithm(self):
        return self.algorithm_service.get_algorithm_by_module_and_class(
            IntrospectionRegistry.MOSAIC_SIMULATOR_MODULE,
            IntrospectionRegistry.MOSAIC_SIMULATOR_CLASS,
        )

    def _prepare_connectivity_form(self):
        self.context.set_mosaic_simulator()
        form = self.algorithm_service.prepare_adapter_form(form_instance=MosaicConnectivityFragment(),
                                                           project_id=self.context.project.id)
        self.simulator_service.validate_first_fragment(form, self.context.project.id, ConnectivityIndex)
        form.fill_from_trait(self.context.mosaic_simulator)
        return form

    @staticmethod
    def _connectivity_rendering_rules(form):
        # No context_form_url: the Connectivity step configures nothing in the third column, which is
        # what empties that column again when the user steps back to it.
        return MosaicSimulatorFragmentRenderingRules(
            form, MosaicSimulatorURLs.SET_CONNECTIVITY_URL, is_first_fragment=True, fragment_title="Connectivity")

    @expose_page
    @settings
    @context_selected
    def index(self):
        template_specification = dict(mainContent="burst/main_mosaic_simulator", title="Mosaic Simulator",
                                      includedResources='project/included_resources')

        if self.context.last_loaded_fragment_url not in MosaicSimulatorURLs.WIZARD_STEPS:
            self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_CONNECTIVITY_URL)

        form = self._prepare_connectivity_form()
        rendering_rules = self._connectivity_rendering_rules(form)

        template_specification['burst_list'] = self.get_available_mosaic_bursts(self.context.project.id)
        # the step the user was configuring, which the page brings back on screen after a reload
        template_specification['last_form_url'] = self.context.last_loaded_fragment_url
        template_specification.update(**rendering_rules.to_dict())

        cherrypy.response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        cherrypy.response.headers['Pragma'] = 'no-cache'
        cherrypy.response.headers['Expires'] = '0'

        return self.fill_default_attributes(template_specification, subsection='mosaic')

    @expose_json
    @context_selected
    def set_fragment_url(self, url=None, **data):
        """
        Remember the wizard step the user stepped back to, which is not otherwise requested from the server.
        """
        if url in MosaicSimulatorURLs.WIZARD_STEPS:
            self.context.add_last_loaded_form_url_to_session(url)
        else:
            self.logger.error("Cannot remember '{}' as the last Mosaic Simulator step.".format(url))

    @expose_fragment('burst/mosaic_burst_history')
    @context_selected
    def load_mosaic_history(self, **_data):
        return {'burst_list': self.get_available_mosaic_bursts(self.context.project.id)}

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    def reset_mosaic_simulator_configuration(self, **_data):
        self.context.reset_mosaic_simulator()
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_CONNECTIVITY_URL)
        form = self._prepare_connectivity_form()
        return self._connectivity_rendering_rules(form).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    def set_connectivity(self, **data):
        if cherrypy.request.method == POST_REQUEST:
            form = self.algorithm_service.prepare_adapter_form(form_instance=MosaicConnectivityFragment(),
                                                               project_id=self.context.project.id)
            form.fill_from_post(data)
            if not form.validate():
                self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_CONNECTIVITY_URL)
                return self._connectivity_rendering_rules(form).to_dict()

            # keep the already configured Subnetworks, they are only dropped when the Connectivity changes
            mosaic_simulator = self.context.mosaic_simulator or MosaicSimulatorAdapterModel()
            previous_connectivity = self._configured_connectivity(mosaic_simulator)
            form.fill_trait(mosaic_simulator)
            if mosaic_simulator.connectivity != previous_connectivity:
                mosaic_simulator.subnetworks = []
                # the board was grouping the regions of the Connectivity that is no longer selected
                self.context.clear_subnetworks_draft()
            self.context.set_mosaic_simulator(mosaic_simulator)

            # the undecorated helper, since an exposed method answers with a rendered fragment
            return self._subnetworks_step()

        form = self._prepare_connectivity_form()
        return self._connectivity_rendering_rules(form).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    def set_subnetworks(self, **data):
        """
        The wizard step listing the saved Subnetworks, rendered in the cockpit configuration column.
        When submitted via the Next button (carrying ``subnetworks_submitted``), advances to Step 3 (Models).
        """
        if cherrypy.request.method == POST_REQUEST and data.get('subnetworks_submitted'):
            try:
                self._load_subnetworks_configuration()
            except MosaicSubnetworkException as excep:
                return self._back_to_connectivity(str(excep))
            return self._models_step()
        return self._subnetworks_step()

    def _subnetworks_step(self):
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SUBNETWORKS_URL)
        try:
            _, region_labels, subnetworks, draft = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        return self._subnetworks_step_rules(region_labels, subnetworks, draft).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    def set_models(self, **data):
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        form = MosaicModelsFragment(subnetworks=subnetworks)
        if cherrypy.request.method == POST_REQUEST and data:
            form.fill_from_post(data)
            if not form.validate():
                self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_MODELS_URL)
                return self._models_rendering_rules(form).to_dict()
            form.fill_trait(mosaic_simulator)
            self.context.set_mosaic_simulator(mosaic_simulator)
            return self._projections_step()

        return self._models_step()

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    def set_projections(self, **data):
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        form = MosaicProjectionsFragment(subnetworks=subnetworks)
        if cherrypy.request.method == POST_REQUEST and data:
            form.fill_from_post(data)
            if not form.validate():
                self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_PROJECTIONS_URL)
                return self._projections_rendering_rules(form).to_dict()
            form.fill_trait(mosaic_simulator)
            self.context.set_mosaic_simulator(mosaic_simulator)
            return self._monitors_step()

        return self._projections_step()

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    def set_monitors(self, **data):
        try:
            mosaic_simulator, _, _, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        form = MosaicMonitorsFragment()
        if cherrypy.request.method == POST_REQUEST and data:
            form.fill_from_post(data)
            if not form.validate():
                self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_MONITORS_URL)
                return self._monitors_rendering_rules(form).to_dict()
            form.fill_trait(mosaic_simulator)
            self.context.set_mosaic_simulator(mosaic_simulator)
            return self._monitors_rendering_rules(form).to_dict()

        return self._monitors_step()

    @expose_json
    @context_selected
    def launch(self, **data):
        try:
            mosaic_simulator, _, _, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return {'error': str(excep)}

        if data:
            form = MosaicMonitorsFragment()
            form.fill_from_post(data)
            if not form.validate():
                errors = []
                for field in form.ordered_fields:
                    errors.extend(field.errors)
                return {'error': '; '.join(str(err) for err in errors) or 'Invalid Mosaic simulation monitor settings.'}
            form.fill_trait(mosaic_simulator)
            self.context.set_mosaic_simulator(mosaic_simulator)

        if load_entity_in_project(
            getattr(mosaic_simulator, 'connectivity', None),
            self.context.project.id,
            expected_cls=ConnectivityIndex,
        ) is None:
            return {'error': 'Selected Connectivity is not available in the current project.'}

        launch_simulator = copy.deepcopy(mosaic_simulator)
        launch_simulator.gid = uuid.uuid4()
        launch_simulator.generic_attributes = GenericAttributes()
        if launch_simulator.backend == 'python' and launch_simulator.rng_mode == 'philox':
            launch_simulator.rng_mode = 'numpy'

        if not self.simulator_service.operation_service.fits_max_operation_size(
                MosaicSimulatorAdapter(), launch_simulator, self.context.project.id):
            return {'error': 'Simulation exceeds maximum operation storage quota.'}

        burst_config = BurstConfiguration(self.context.project.id)
        burst_name = (launch_simulator.simulation_name or '').strip()
        burst_config.name = burst_name or 'Mosaic simulation'
        burst_config.start_time = datetime.now()
        burst_config.status = BurstConfiguration.BURST_RUNNING
        session_burst_config = self.burst_service.store_burst(burst_config)

        simulator_algo = self._get_mosaic_algorithm()
        if simulator_algo is None:
            self.burst_service.mark_burst_finished(
                session_burst_config,
                burst_status=BurstConfiguration.BURST_ERROR,
                error_message='MosaicSimulatorAdapter algorithm is not registered.',
            )
            return {'error': 'MosaicSimulatorAdapter algorithm is not registered.'}

        thread = threading.Thread(
            target=self.simulator_service.async_launch_and_prepare_simulation,
            kwargs={
                'burst_config': session_burst_config,
                'user': self.context.logged_user,
                'project': self.context.project,
                'simulator_algo': simulator_algo,
                'simulator': launch_simulator,
            },
        )
        thread.start()
        return {'id': session_burst_config.id}

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    @parse_positional_params
    def load_burst(self, burst_id: int, **_data):
        burst_config = self.burst_service.load_burst_configuration(burst_id)
        if (
            burst_config is None
            or int(burst_config.fk_project) != int(self.context.project.id)
            or burst_config.fk_simulation is None
            or not burst_config.simulator_gid
        ):
            return self._back_to_connectivity("Could not load Mosaic burst {}.".format(burst_id))

        storage_path = StorageInterface().get_project_folder(
            self.context.project.name, str(burst_config.fk_simulation)
        )
        loaded_model = h5.load_view_model(burst_config.simulator_gid, storage_path)
        if not isinstance(loaded_model, MosaicSimulatorAdapterModel):
            return self._back_to_connectivity("Selected burst is not a Mosaic simulation.")
        if load_entity_in_project(
            getattr(loaded_model, 'connectivity', None),
            self.context.project.id,
            expected_cls=ConnectivityIndex,
        ) is None:
            return self._back_to_connectivity(
                "Connectivity referenced by Mosaic burst {} is unavailable in this project.".format(burst_id)
            )

        self.context.set_mosaic_simulator(loaded_model)
        self.context.set_subnetworks_draft(self.mosaic_simulator_service.copy_subnetworks(loaded_model.subnetworks))
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_MONITORS_URL)
        return self._monitors_step()

    @expose_fragment('burst/mosaic_subnetworks')
    @context_selected
    def configure_subnetworks(self, **data):
        """
        The board on which the Connectivity regions are grouped into Subnetworks, shown in the third
        column while the Subnetworks step is being configured. It edits a draft: nothing reaches the
        Mosaic Simulator configuration until the grouping is saved.
        """
        try:
            _, region_labels, subnetworks, draft = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return MosaicSimulatorFragmentRenderingRules(
                None, MosaicSimulatorURLs.CONFIGURE_SUBNETWORKS_URL, load_error=str(excep)).to_dict()

        return MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.CONFIGURE_SUBNETWORKS_URL, fragment_title="Subnetworks",
            region_labels=region_labels, subnetworks=draft,
            is_modified=self._is_modified(subnetworks, draft)).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    @context_selected
    def save_subnetworks(self, **data):
        """
        Store the grouping currently on the board onto the Mosaic Simulator configuration and answer with
        the refreshed Subnetworks wizard step. This is the only place writing that grouping, which is what
        keeps the summary showing the saved configuration rather than the one being edited.
        """
        try:
            mosaic_simulator, region_labels, _, draft = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        # Empty Subnetworks are allowed on the board, as somewhere to drag regions into, but they can not
        # take part in a simulation, so saving is where they are dropped.
        subnetworks = self.mosaic_simulator_service.discard_empty_subnetworks(draft)
        mosaic_simulator.subnetworks = subnetworks
        self.context.set_mosaic_simulator(mosaic_simulator)
        # the board must show what was saved, the discarded Subnetworks included
        draft = self.mosaic_simulator_service.copy_subnetworks(subnetworks)
        self.context.set_subnetworks_draft(draft)

        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SUBNETWORKS_URL)
        return self._subnetworks_step_rules(region_labels, subnetworks, draft).to_dict()

    # ---------------------------------------------------------------- Subnetwork editing

    @expose_json
    @context_selected
    def add_subnetwork(self, **data):
        return self._change_subnetworks(self.mosaic_simulator_service.add_subnetwork,
                                        "New Subnetwork created.")

    @expose_json
    @context_selected
    def remove_subnetwork(self, subnetwork_index=None, **data):
        index = self._parse_index(subnetwork_index)
        return self._change_subnetworks(
            lambda subnetworks: self.mosaic_simulator_service.remove_subnetwork(subnetworks, index),
            "Subnetwork removed.")

    @expose_json
    @context_selected
    def rename_subnetwork(self, subnetwork_index=None, name=None, **data):
        index = self._parse_index(subnetwork_index)
        return self._change_subnetworks(
            lambda subnetworks: self.mosaic_simulator_service.rename_subnetwork(subnetworks, index, name),
            "Subnetwork renamed.")

    @expose_json
    @context_selected
    def move_regions(self, subnetwork_index=None, node_indices=None, **data):
        index = self._parse_index(subnetwork_index)
        try:
            nodes = json.loads(node_indices) if node_indices else []
        except ValueError:
            nodes = None
        if not isinstance(nodes, list):
            nodes = None

        return self._change_subnetworks(
            lambda subnetworks: self.mosaic_simulator_service.move_regions(subnetworks, nodes, index),
            "Connectivity regions moved.")

    # ---------------------------------------------------------------- Helpers

    def _subnetworks_step_rules(self, region_labels, subnetworks, draft):
        return MosaicSimulatorFragmentRenderingRules(
            MosaicSubnetworksFragment(), MosaicSimulatorURLs.SET_SUBNETWORKS_URL,
            MosaicSimulatorURLs.SET_CONNECTIVITY_URL, is_subnetworks_summary_fragment=True,
            fragment_title="Subnetworks", region_labels=region_labels, subnetworks=subnetworks,
            context_form_url=MosaicSimulatorURLs.CONFIGURE_SUBNETWORKS_URL, context_title="Subnetworks",
            is_modified=self._is_modified(subnetworks, draft),
            next_button_enabled=True)

    @staticmethod
    def _models_rendering_rules(form):
        return MosaicSimulatorFragmentRenderingRules(
            form,
            MosaicSimulatorURLs.SET_MODELS_URL,
            MosaicSimulatorURLs.SET_SUBNETWORKS_URL,
            fragment_title="Models & Integrators",
        )

    def _models_step(self):
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_MODELS_URL)
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        form = MosaicModelsFragment(subnetworks=subnetworks)
        form.fill_from_trait(mosaic_simulator)
        return self._models_rendering_rules(form).to_dict()

    @staticmethod
    def _projections_rendering_rules(form):
        return MosaicSimulatorFragmentRenderingRules(
            form,
            MosaicSimulatorURLs.SET_PROJECTIONS_URL,
            MosaicSimulatorURLs.SET_MODELS_URL,
            fragment_title="Couplings & Stimuli",
        )

    def _projections_step(self):
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_PROJECTIONS_URL)
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        form = MosaicProjectionsFragment(subnetworks=subnetworks)
        form.fill_from_trait(mosaic_simulator)
        return self._projections_rendering_rules(form).to_dict()

    @staticmethod
    def _monitors_rendering_rules(form):
        return MosaicSimulatorFragmentRenderingRules(
            form,
            MosaicSimulatorURLs.SET_MONITORS_URL,
            MosaicSimulatorURLs.SET_PROJECTIONS_URL,
            fragment_title="Monitors & Execution",
            next_button_enabled=False,
            include_next_button=False,
            include_launch_button=True,
            launch_url=MosaicSimulatorURLs.LAUNCH_URL,
        )

    def _monitors_step(self):
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_MONITORS_URL)
        try:
            mosaic_simulator, _, _, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        form = MosaicMonitorsFragment()
        form.fill_from_trait(mosaic_simulator)
        return self._monitors_rendering_rules(form).to_dict()

    def _back_to_connectivity(self, message):
        common.set_error_message(message)
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_CONNECTIVITY_URL)
        form = self._prepare_connectivity_form()
        return MosaicSimulatorFragmentRenderingRules(
            form,
            MosaicSimulatorURLs.SET_CONNECTIVITY_URL,
            is_first_fragment=True,
            fragment_title="Connectivity",
            load_error=message,
        ).to_dict()

    def _is_modified(self, subnetworks, draft):
        """
        :return: True when saving the board would change the stored configuration. The comparison is done
                 against what saving would actually store, so an empty Subnetwork prepared as a drop
                 target is not on its own reported as an unsaved change.
        """
        if not draft:
            return False
        return not self.mosaic_simulator_service.same_grouping(
            subnetworks, self.mosaic_simulator_service.discard_empty_subnetworks(draft))

    def _load_subnetworks_configuration(self):
        """
        :return: the session stored Mosaic Simulator configuration, the Connectivity region labels, the
                 saved Subnetworks and the ones currently being edited on the board, after making sure
                 both still describe a valid partition of the Connectivity
        """
        mosaic_simulator = self.context.mosaic_simulator
        connectivity_gid = self._configured_connectivity(mosaic_simulator)
        if connectivity_gid is None:
            raise MosaicSubnetworkException("Select a Connectivity before configuring the Subnetworks.")

        region_labels = self.mosaic_simulator_service.get_region_labels(connectivity_gid)
        subnetworks = self.mosaic_simulator_service.prepare_subnetworks(mosaic_simulator, len(region_labels))
        self.context.set_mosaic_simulator(mosaic_simulator)

        draft = self.context.subnetworks_draft
        if not self.mosaic_simulator_service.is_valid_partition(draft or [], len(region_labels)):
            # nothing was edited yet, or the draft groups a Connectivity that is no longer selected
            draft = self.mosaic_simulator_service.copy_subnetworks(subnetworks)
            self.context.set_subnetworks_draft(draft)

        return mosaic_simulator, region_labels, subnetworks, draft

    def _change_subnetworks(self, change, success_message):
        """
        Apply one Subnetwork change on the draft being edited and describe the resulting state. A change
        that would make the grouping invalid is refused, and the current draft is returned unchanged.
        """
        try:
            _, region_labels, subnetworks, draft = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._subnetworks_state([], [], [], str(excep), is_error=True)

        try:
            changed = change(draft)
        except MosaicSubnetworkException as excep:
            return self._subnetworks_state(region_labels, subnetworks, draft, str(excep), is_error=True)

        self.context.set_subnetworks_draft(changed)
        return self._subnetworks_state(region_labels, subnetworks, changed, success_message)

    def _subnetworks_state(self, region_labels, subnetworks, draft, message, is_error=False):
        return {'status': 'error' if is_error else 'ok',
                'message': message,
                'region_labels': list(region_labels),
                'subnetworks': MosaicSimulatorService.to_json_ready(draft),
                'is_modified': self._is_modified(subnetworks, draft)}

    @staticmethod
    def _configured_connectivity(mosaic_simulator):
        """
        :return: the GID of the selected Connectivity, or None when none was selected yet. The trait raises
                 instead of answering None while the required attribute was never assigned.
        """
        if mosaic_simulator is None:
            return None
        return getattr(mosaic_simulator, 'connectivity', None)

    @staticmethod
    def _parse_index(subnetwork_index):
        try:
            return int(subnetwork_index)
        except (TypeError, ValueError):
            return -1
