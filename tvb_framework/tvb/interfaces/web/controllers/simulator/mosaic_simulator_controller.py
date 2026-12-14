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
import json

import cherrypy
from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.adapters.forms.equation_forms import get_form_for_equation
from tvb.adapters.forms.mosaic_monitor_forms import MosaicSpatialAverageMonitorForm, \
    get_form_for_mosaic_monitor, get_form_for_mosaic_subnetwork_monitor
from tvb.adapters.forms.mosaic_projection_forms import CouplingFunctionSelectField, MosaicCouplingForm, \
    MosaicProjectionForm
from tvb.adapters.forms.mosaic_simulator_fragments import MosaicConnectivityFragment, \
    MosaicLaunchFragment, MosaicMonitorKindFragment, MosaicMonitorsFragment, MosaicSubnetworkDynamicsFragment, \
    MosaicSubnetworksFragment
from tvb.adapters.forms.monitor_forms import get_monitor_to_ui_name_dict
from tvb.adapters.forms.integrator_forms import get_form_for_integrator
from tvb.adapters.forms.model_forms import get_form_for_model
from tvb.adapters.forms.noise_forms import get_form_for_noise
from tvb.adapters.forms.simulator_fragments import SimulatorIntegratorFragment, SimulatorModelFragment
from tvb.core.entities.file.simulator.view_model import BoldViewModel, MosaicSimulatorAdapterModel, \
    IntegratorStochasticViewModel, MultiplicativeNoiseViewModel, RawViewModel, coupling_label
from tvb.core.entities.model.model_burst import BurstConfiguration
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.burst_service import BurstService
from tvb.core.services.mosaic_simulator_service import MosaicSimulatorService, MosaicSubnetworkException
from tvb.core.services.simulator_service import SimulatorService
from tvb.interfaces.web.controllers import common
from tvb.interfaces.web.controllers.autologging import traced
from tvb.interfaces.web.controllers.burst.base_controller import BurstBaseController
from tvb.interfaces.web.controllers.decorators import expose_fragment, expose_page, expose_json, settings, \
    context_selected
from tvb.interfaces.web.controllers.simulator.mosaic_simulator_fragment_rendering_rules import \
    MosaicSimulatorFragmentRenderingRules
from tvb.interfaces.web.controllers.simulator.mosaic_simulator_wizzard_urls import MosaicSimulatorURLs
from tvb.interfaces.web.controllers.simulator.simulator_fragment_rendering_rules import POST_REQUEST
from tvb.interfaces.web.entities.context_mosaic_simulator import MosaicSimulatorContext


# The Phase plane page, where the Dynamics placed on regions by Set up region Model are defined.
PHASE_PLANE_PATH = '/burst/dynamic'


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
        return []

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
        rules = MosaicSimulatorFragmentRenderingRules(
            form, MosaicSimulatorURLs.SET_CONNECTIVITY_URL, is_first_fragment=True, fragment_title="Connectivity")
        rules.next_step_url = MosaicSimulatorURLs.SET_SUBNETWORKS_URL
        return rules

    @expose_page
    @settings
    @context_selected
    def index(self):
        template_specification = dict(mainContent="burst/main_mosaic_simulator", title="Mosaic Simulator",
                                      includedResources='project/included_resources')

        if not self.context.last_loaded_fragment_url:
            self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_CONNECTIVITY_URL)

        form = self._prepare_connectivity_form()
        rendering_rules = self._connectivity_rendering_rules(form)

        template_specification['burst_list'] = self.get_available_mosaic_bursts(self.context.project.id)
        # the step the user was configuring, up to which the page brings the steps back after a reload
        template_specification['last_form_url'] = self._last_step_on_screen()
        template_specification.update(**rendering_rules.to_dict())

        cherrypy.response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        cherrypy.response.headers['Pragma'] = 'no-cache'
        cherrypy.response.headers['Expires'] = '0'

        return self.fill_default_attributes(template_specification, subsection='mosaic')

    @expose_json
    def set_fragment_url(self, url=None, **data):
        """
        Remember the wizard step the user stepped back to, which is not otherwise requested from the server.
        """
        if url is not None and url.startswith(MosaicSimulatorURLs.MOSAIC_URL_PREFIX):
            self.context.add_last_loaded_form_url_to_session(url)
        else:
            self.logger.error("Cannot remember '{}' as the last Mosaic Simulator step.".format(url))

    def _last_step_on_screen(self):
        """
        The step the user was configuring. While a Subnetwork's dynamics are configured that is the
        editor under the Subnetwork dynamics step, though the step is what is remembered: the editor is
        opened by the step on its own, and Previous from the Projections goes back to its row of actions.
        """
        last_url = self.context.last_loaded_fragment_url
        if last_url in (MosaicSimulatorURLs.SET_SUBNETWORK_DYNAMICS_URL,
                        MosaicSimulatorURLs.SAVE_SUBNETWORK_DYNAMICS_URL):
            return MosaicSimulatorURLs.SUBNETWORK_EDITOR_URL
        # The Monitors editor is one step made of several sections, remembered by its own url. Its row of
        # actions is what Previous from the closing step goes back to, and the urls of its sections are
        # what earlier versions remembered, when each was a step of its own.
        if last_url is not None and (
                last_url in (MosaicSimulatorURLs.MONITORS_ACTIONS_URL, MosaicSimulatorURLs.SET_MONITOR_KIND_URL) or
                last_url.startswith(MosaicSimulatorURLs.SET_MONITORS_URL) or
                last_url.startswith(MosaicSimulatorURLs.SET_MONITOR_PARAMS_URL) or
                last_url.startswith(MosaicSimulatorURLs.SET_MONITOR_EQUATION_URL)):
            return MosaicSimulatorURLs.MONITORS_EDITOR_URL
        return last_url

    @expose_fragment('burst/mosaic_burst_history')
    def load_mosaic_history(self):
        return {'burst_list': self.get_available_mosaic_bursts(self.context.project.id)}

    @expose_fragment('mosaic_simulator_fragment')
    def reset_mosaic_simulator_configuration(self):
        self.context.reset_mosaic_simulator()
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_CONNECTIVITY_URL)
        form = self._prepare_connectivity_form()
        return self._connectivity_rendering_rules(form).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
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
    def set_subnetworks(self, **data):
        """
        The wizard step listing the saved Subnetworks, rendered in the cockpit configuration column.
        It declares the grouping board as the configuration belonging to the third column.

        Pressing Next moves on to configuring each Subnetwork's dynamics. A grouping that was edited but
        not saved is refused there: the following step configures the saved Subnetworks, so letting it
        open over an unsaved grouping would configure Subnetworks the configuration does not hold.
        """
        if cherrypy.request.method == POST_REQUEST:
            try:
                _, region_labels, subnetworks, draft = self._load_subnetworks_configuration()
            except MosaicSubnetworkException as excep:
                return self._back_to_connectivity(str(excep))

            if self._is_modified(subnetworks, draft):
                common.set_error_message("Save the Subnetwork configuration before configuring its dynamics.")
                return self._subnetworks_step_rules(region_labels, subnetworks, draft).to_dict()

            return self._subnetwork_dynamics_step()

        return self._subnetworks_step()

    def _subnetworks_step(self):
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SUBNETWORKS_URL)
        try:
            _, region_labels, subnetworks, draft = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        return self._subnetworks_step_rules(region_labels, subnetworks, draft).to_dict()

    @expose_fragment('burst/mosaic_subnetworks')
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
    def save_subnetworks(self, **data):
        """
        Store the grouping currently on the board onto the Mosaic Simulator configuration and answer with
        the refreshed Subnetworks wizard step. This is the only place writing that grouping, which is what
        keeps the summary showing the saved configuration rather than the one being edited.
        """
        try:
            mosaic_simulator, region_labels, saved, draft = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        # Empty Subnetworks are allowed on the board, as somewhere to drag regions into, but they can not
        # take part in a simulation, so saving is where they are dropped.
        subnetworks = self.mosaic_simulator_service.discard_empty_subnetworks(draft)
        # the board only regroups regions: what each Subnetwork records is set on the Monitors step
        self.mosaic_simulator_service.carry_subnetwork_monitors(saved, subnetworks)
        mosaic_simulator.subnetworks = subnetworks
        self.context.set_mosaic_simulator(mosaic_simulator)
        # the board must show what was saved, the discarded Subnetworks included
        draft = self.mosaic_simulator_service.copy_subnetworks(subnetworks)
        self.context.set_subnetworks_draft(draft)

        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SUBNETWORKS_URL)
        return self._subnetworks_step_rules(region_labels, subnetworks, draft).to_dict()

    # ---------------------------------------------------------------- Subnetwork editing

    @expose_json
    def add_subnetwork(self, **data):
        return self._change_subnetworks(self.mosaic_simulator_service.add_subnetwork,
                                        "New Subnetwork created.")

    @expose_json
    def remove_subnetwork(self, subnetwork_index=None, **data):
        index = self._parse_index(subnetwork_index)
        return self._change_subnetworks(
            lambda subnetworks: self.mosaic_simulator_service.remove_subnetwork(subnetworks, index),
            "Subnetwork removed.")

    @expose_json
    def rename_subnetwork(self, subnetwork_index=None, name=None, **data):
        index = self._parse_index(subnetwork_index)
        return self._change_subnetworks(
            lambda subnetworks: self.mosaic_simulator_service.rename_subnetwork(subnetworks, index, name),
            "Subnetwork renamed.")

    @expose_json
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

    # ---------------------------------------------------------------- Subnetwork dynamics

    @expose_fragment('mosaic_simulator_fragment')
    def set_subnetwork_dynamics(self, **data):
        """
        The wizard step under which each Subnetwork's Model and Integrator are configured. It carries the
        Subnetwork tabs, and moving on from it opens the editor of the selected Subnetwork under it.
        """
        if cherrypy.request.method == POST_REQUEST:
            self._subnetwork_dynamics_step()
            return self._selected_subnetwork_editor().to_dict()

        return self._subnetwork_dynamics_step()

    def _subnetwork_dynamics_step(self):
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SUBNETWORK_DYNAMICS_URL)
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        form = MosaicSubnetworkDynamicsFragment()

        # the shared dt reaches every Subnetwork Integrator, the ones configured before it last changed
        # included, which is what keeps tvb.simulator.mosaic.Simulator from refusing the NetworkSet
        draft = self._prepare_dynamics_draft(subnetworks, mosaic_simulator.dt)

        return self._dynamics_step_rules(form, subnetworks, draft).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def select_subnetwork(self, subnetwork_id=None, **data):
        """
        Configure another Subnetwork: answers with its editor, every section editable at once. What was
        edited for the Subnetwork being left is kept, since the draft holds every Subnetwork at once.
        """
        try:
            _, _, subnetworks, _ = self._load_subnetworks_configuration()
            self.mosaic_simulator_service.find_subnetwork(subnetworks, subnetwork_id)
        except MosaicSubnetworkException as excep:
            return self._editor_error_rules(str(excep)).to_dict()

        self.context.set_selected_subnetwork(subnetwork_id)
        return self._selected_subnetwork_editor().to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def subnetwork_editor(self, **data):
        """
        The editor of the selected Subnetwork, rendered from the draft. The client asks for it again
        after a Model, Integrator, Noise or Equation class changed, which is what brings in or takes
        away the sections depending on that class.
        """
        return self._selected_subnetwork_editor().to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_subnetwork_model(self, **data):
        """
        Step 1: the Model class of the selected Subnetwork. Answers with its parameters, the way the
        classic Cockpit's set_model answers with the Model parameters form.
        """
        dynamics, _ = self._selected_dynamics()

        if cherrypy.request.method == POST_REQUEST:
            form = SimulatorModelFragment()
            form.fill_from_post(data)
            if not form.validate():
                # an unknown class would otherwise reach fill_trait as a plain string and raise there
                return self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_MODEL_URL).to_dict()
            # fill_trait only replaces the Model when the selected class actually changed, so switching
            # class resets the parameters while re-submitting the same one keeps the edited values
            form.fill_trait(dynamics)

        return self._model_params_step_rules(dynamics).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_subnetwork_model_params(self, **data):
        """
        Step 2: the Model parameters. Answers with the Integrator class selection.
        """
        dynamics, _ = self._selected_dynamics()

        if cherrypy.request.method == POST_REQUEST:
            form = get_form_for_model(type(dynamics.model))()
            form.fill_from_post(data)
            if not form.validate():
                return self._model_params_step_rules(dynamics, form).to_dict()
            form.fill_trait(dynamics.model)

        return self._integrator_step_rules(dynamics).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_subnetwork_integrator(self, **data):
        """
        Step 3: the Integrator class of the selected Subnetwork. Answers with its parameters.
        """
        dynamics, mosaic_simulator = self._selected_dynamics()

        if cherrypy.request.method == POST_REQUEST:
            form = SimulatorIntegratorFragment()
            form.fill_from_post(data)
            if not form.validate():
                form.integrator.display_subform = False
                return self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_INTEGRATOR_URL).to_dict()
            # SimulatorIntegratorFragment.fill_trait replaces the Integrator unconditionally, which would
            # discard the edited parameters every time this step is submitted again. Only the class change
            # is applied here, so re-submitting the same class keeps them.
            selected_class = form.integrator.value
            if selected_class is not None and type(dynamics.integrator) != selected_class.value:
                dynamics.integrator = selected_class.instance
            dynamics.integrator.dt = mosaic_simulator.dt

        return self._integrator_params_step_rules(dynamics).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_subnetwork_integrator_params(self, **data):
        """
        Step 4: the Integrator parameters. Answers with the Noise parameters for a stochastic Integrator,
        and with the closing step otherwise.

        The integration step size edited here is not this Subnetwork's own: every Subnetwork has to run
        on the same one, so whatever is entered becomes the shared dt, and with it the step size of
        every Subnetwork's Integrator, saved or being edited.
        """
        dynamics, mosaic_simulator = self._selected_dynamics()

        if cherrypy.request.method == POST_REQUEST:
            if 'dt' not in data:
                # a caller posting only the other parameters leaves the shared step size as it is
                data['dt'] = str(mosaic_simulator.dt)
            form = self._integrator_params_form(dynamics)
            form.fill_from_post(data)
            if not self._validate_integrator_params(form):
                return self._integrator_params_step_rules(dynamics, form).to_dict()
            form.fill_trait(dynamics.integrator)
            self._set_shared_dt(mosaic_simulator, dynamics.integrator.dt)

        if not isinstance(dynamics.integrator, IntegratorStochasticViewModel):
            return self._editor_actions_rules().to_dict()

        return self._noise_params_step_rules(dynamics).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_subnetwork_noise_params(self, **data):
        """
        Step 5: the Noise parameters. Answers with the Equation parameters for a Multiplicative Noise,
        and with the closing step otherwise.
        """
        dynamics, _ = self._selected_dynamics()
        if not isinstance(dynamics.integrator, IntegratorStochasticViewModel):
            # the Integrator was made deterministic after this section was rendered, so there is no
            # Noise left to configure; what was posted is dropped, the way the editor drops the section
            return self._editor_actions_rules().to_dict()
        noise = dynamics.integrator.noise

        if cherrypy.request.method == POST_REQUEST:
            form = get_form_for_noise(type(noise))()
            form.fill_from_post(data)
            if not form.validate():
                return self._noise_params_step_rules(dynamics, form).to_dict()
            form.fill_trait(noise)

        if not isinstance(noise, MultiplicativeNoiseViewModel):
            return self._editor_actions_rules().to_dict()

        return self._noise_equation_step_rules(dynamics).to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_subnetwork_noise_equation_params(self, **data):
        """
        Step 6: the parameters of the Equation of a Multiplicative Noise. Answers with the closing step.
        """
        dynamics, _ = self._selected_dynamics()
        noise = getattr(dynamics.integrator, 'noise', None)
        if not isinstance(noise, MultiplicativeNoiseViewModel):
            # the Integrator or its Noise changed after this section was rendered, and no longer has
            # an Equation to configure
            return self._editor_actions_rules().to_dict()
        equation = noise.b

        if cherrypy.request.method == POST_REQUEST:
            form = get_form_for_equation(type(equation))()
            form.fill_from_post(data)
            if not form.validate():
                return self._noise_equation_step_rules(dynamics, form).to_dict()
            form.fill_trait(equation)

        return self._editor_actions_rules().to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def save_subnetwork_dynamics(self, **data):
        """
        Store the dynamics currently being edited onto the Subnetworks and answer with the refreshed
        wizard step. This is the only place writing them, which is what keeps the step summarising the
        saved configuration rather than the one being edited.
        """
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        draft = self._prepare_dynamics_draft(subnetworks, mosaic_simulator.dt)

        # a Model parameter has to broadcast onto the nodes of the Subnetwork it belongs to
        try:
            for subnetwork in subnetworks:
                candidate = self.mosaic_simulator_service.copy_subnetworks([subnetwork])[0]
                self.mosaic_simulator_service.store_dynamics([candidate], draft)
                self.mosaic_simulator_service.validate_model_parameters(candidate)
        except MosaicSubnetworkException as excep:
            common.set_error_message(str(excep))
            form = MosaicSubnetworkDynamicsFragment()
            form.fill_from_trait(mosaic_simulator)
            # carried on the answer as well: the client shows it, and does not go on to the Projections
            return self._dynamics_step_rules(form, subnetworks, draft, error_message=str(excep)).to_dict()

        # A Subnetwork's own Monitors record variables of its Model by position, so they follow it onto
        # the Model being stored. Done before storing, while the Model they were chosen from is at hand.
        dropped = []
        for subnetwork in subnetworks:
            dynamics = draft.get(subnetwork.id)
            if dynamics is not None:
                for entry in self.mosaic_simulator_service.reconcile_monitor_variables(
                        subnetwork.monitors, subnetwork.dynamics.model, dynamics.model):
                    entry['subnetwork'] = subnetwork.name
                    dropped.append(entry)
        self.mosaic_simulator_service.store_dynamics(subnetworks, draft)
        mosaic_simulator.subnetworks = subnetworks
        self.context.set_mosaic_simulator(mosaic_simulator)

        form = MosaicSubnetworkDynamicsFragment()
        form.fill_from_trait(mosaic_simulator)
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SUBNETWORK_DYNAMICS_URL)
        return self._dynamics_step_rules(form, subnetworks, draft,
                                         notice_message=self._remember_dropped_variables(dropped)).to_dict()

    def _remember_dropped_variables(self, dropped):
        """
        Keep what each Subnetwork Monitor lost on this save, until that Monitor's section is submitted
        again, so its section and its tab in the Monitors editor can say so too.

        :param dropped: as ``reconcile_monitor_variables`` reports it, each entry naming its Subnetwork
        :return: the message the save answers with, or None when no Monitor lost anything
        """
        if not dropped:
            return None
        remembered = dict(self.context.monitor_variables_dropped)
        sentences = []
        for entry in dropped:
            key = str(entry['monitor'].gid)
            earlier = remembered.get(key, {}).get('dropped', [])
            remembered[key] = {'dropped': earlier + [name for name in entry['dropped'] if name not in earlier],
                               'recorded': entry['recorded']}
            sentences.append('the {} of {} no longer records {}, and records {} instead'.format(
                self._monitor_legend(entry['monitor'], False), entry['subnetwork'],
                ', '.join(entry['dropped']), ', '.join(entry['recorded'])))
        self.context.set_monitor_variables_dropped(remembered)
        return ('Subnetwork dynamics saved. A Model no longer watches some variables its Subnetwork '
                'Monitors recorded: {}.'.format('; '.join(sentences)))

    def _dropped_variables_note(self, monitor):
        """
        :return: what the given Subnetwork Monitor lost when its Model was last saved, for its own step;
                 None when it lost nothing, or its step was submitted since
        """
        entry = self.context.monitor_variables_dropped.get(str(monitor.gid))
        if entry is None:
            return None
        return ('The Model of this Subnetwork no longer watches {}, which this Monitor recorded: it now '
                'records {}. Check the variables below and press Next to keep them.'
                .format(', '.join(entry['dropped']), ', '.join(entry['recorded'])))

    def _forget_dropped_variables(self, monitor):
        remembered = dict(self.context.monitor_variables_dropped)
        if remembered.pop(str(monitor.gid), None) is not None:
            self.context.set_monitor_variables_dropped(remembered)

    # ---------------------------------------------------------------- Projections

    @expose_fragment('mosaic_simulator_fragment')
    def set_projections(self, **data):
        """
        Generate the Projections the configuration describes and list them, so the resulting NetworkSet
        can be inspected before anything is launched.

        They are derived from the Connectivity and the Subnetwork grouping every time this step is
        rendered rather than stored: nothing here is a user choice yet, and keeping sparse matrices in
        the session would only let them fall out of step with the grouping.
        """
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        draft = self._prepare_dynamics_draft(subnetworks, mosaic_simulator.dt)

        if not self.mosaic_simulator_service.same_dynamics(subnetworks, draft):
            # the Projections are built from the saved dynamics, so they would not describe what is on
            # screen; the same rule the Subnetworks step applies to an unsaved grouping
            return self._back_to_dynamics(
                mosaic_simulator, subnetworks, draft,
                "Save the Subnetwork configuration before generating the Projections.")

        try:
            connectivity = h5.load_from_gid(mosaic_simulator.connectivity)
            projections, reset = self._reconcile_projections(mosaic_simulator, connectivity, subnetworks)
            # built only to make sure the configuration translates into a NetworkSet
            self.mosaic_simulator_service.build_network_set(
                connectivity, subnetworks, mosaic_simulator.dt, projections)
        except Exception as excep:
            self.logger.exception("Could not generate the Mosaic Simulator Projections")
            return self._back_to_dynamics(
                mosaic_simulator, subnetworks, draft,
                "The Projections could not be generated: {}".format(excep))

        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_PROJECTIONS_URL)
        return self._projections_step_rules(connectivity, subnetworks, projections, reset).to_dict()

    def _reconcile_projections(self, mosaic_simulator, connectivity, subnetworks):
        """
        Bring the stored Projection configurations in line with the grouping and the Models.

        :return: every Projection the grouping allows, so the step and the editor can offer them, the
                 ones not added with the defaults; only the added ones are stored in the session
        """
        projections, reset = self.mosaic_simulator_service.reconcile_projections(
            connectivity, subnetworks, mosaic_simulator.projections)
        self._store_added_projections(mosaic_simulator, projections)
        return projections, reset

    def _store_added_projections(self, mosaic_simulator, projections):
        """Keep in the session the Projections the user added, and nothing else."""
        mosaic_simulator.projections = self.mosaic_simulator_service.added_projections(projections)
        self.context.set_mosaic_simulator(mosaic_simulator)

    def _selected_projection_key(self, projections):
        keys = [self.mosaic_simulator_service.projection_key(projection) for projection in projections]
        selected = self.context.selected_projection
        if selected not in keys:
            selected = keys[0] if keys else None
            self.context.set_selected_projection(selected)
        return selected

    def _projections_step_rules(self, connectivity, subnetworks, projections, reset=()):
        """
        The Projections step: the list of the Projections the simulation includes. They are chosen and
        edited in the third column, the way the Subnetworks are grouped on the board there.
        """
        rules = MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.SET_PROJECTIONS_URL,
            MosaicSimulatorURLs.SAVE_SUBNETWORK_DYNAMICS_URL, fragment_title="Projections",
            context_form_url=MosaicSimulatorURLs.CONFIGURE_PROJECTIONS_URL, context_title="Projections")
        rules.is_projections_fragment = True
        rules.projection_rows = self.mosaic_simulator_service.describe_projections(
            connectivity, subnetworks, projections, reset)
        # Next opens the Monitors step rather than submitting it: this step's own form carries nothing
        # for the Monitors, and submitting nothing would refuse them.
        rules.next_form_action_url = MosaicSimulatorURLs.OPEN_MONITORS_URL
        rules.next_step_url = MosaicSimulatorURLs.MONITORS_EDITOR_URL
        return rules

    def _projections_editor_rules(self, connectivity, subnetworks, projections, reset=(), edit=None,
                                  changed=False):
        """
        The Projections editor, in the third column: a tab per IntraProjection, one Inter tab choosing
        among the InterProjections, and under the selected tab its editor, the way the Subnetwork editor
        sits under the Subnetwork tabs.

        :param edit: what the last change to the selected Projection left on screen - its forms, whether
                     it was applied and why not - so a refused change shows the values as entered; the
                     selected Projection's stored configuration is shown otherwise
        :param changed: True when the answer follows a change of the configuration, which is when the
                        list on the step has to be refreshed
        """
        rules = MosaicSimulatorFragmentRenderingRules(None, MosaicSimulatorURLs.CONFIGURE_PROJECTIONS_URL)
        rules.projection_rows = self.mosaic_simulator_service.describe_projections(
            connectivity, subnetworks, projections, reset)
        rules.selected_projection = self._selected_projection_key(projections)
        rules.is_modified = changed
        last_by_kind = self._remember_projection_by_kind(projections, rules.selected_projection)
        self._intra_picker(rules, subnetworks, projections, last_by_kind.get('intra'))
        self._inter_pickers(rules, subnetworks, projections, last_by_kind.get('inter'))

        if rules.selected_projection is not None:
            _, projection = self._find_projection(projections, rules.selected_projection)
            if edit is None:
                form, coupling_form = self._projection_forms(subnetworks, projection)
                form.fill_from_projection(projection)
                if coupling_form is not None:
                    coupling_form.fill_from_trait(projection.coupling)
                edit = {'form': form, 'coupling_form': coupling_form}
            rules.projection_form = edit['form']
            rules.coupling_form = edit['coupling_form']
            rules.coupling_parameters_for = (rules.coupling_form.coupling_class.__name__
                                             if rules.coupling_form is not None else '')
            rules.projection_applied = edit.get('applied', False)
            rules.projection_error = edit.get('error')
            rules.projection_row = [row for row in rules.projection_rows if row['key'] == rules.selected_projection][0]
        return rules

    def _projections_editor_error(self, message):
        common.set_error_message(message)
        return MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.CONFIGURE_PROJECTIONS_URL, load_error=message).to_dict()

    @expose_fragment('burst/mosaic_projections_editor')
    def configure_projections(self, **data):
        """
        The Projections editor, shown in the third column next to the Projections step.
        """
        try:
            _, connectivity, subnetworks, projections, reset = self._projections_configuration()
        except MosaicSubnetworkException as excep:
            return self._projections_editor_error(str(excep))
        return self._projections_editor_rules(connectivity, subnetworks, projections, reset).to_dict()

    def _remember_projection_by_kind(self, projections, selected_key):
        """
        Remember the selected Projection as the last one opened of its kind, so each of the Intra and
        Inter tabs keeps pointing at the last Projection it opened while the other kind is selected.

        :return: the last opened Projection key per kind, 'intra' and 'inter'
        """
        last_by_kind = dict(self.context.last_projection_by_kind)
        for projection in projections:
            if self.mosaic_simulator_service.projection_key(projection) == selected_key:
                last_by_kind['intra' if projection.is_intra else 'inter'] = selected_key
                self.context.set_last_projection_by_kind(last_by_kind)
                break
        return last_by_kind

    def _intra_picker(self, rules, subnetworks, projections, last_key=None):
        """
        Fill the Intra tab's picker: one IntraProjection per Subnetwork, chosen by the Subnetwork's name.
        It points at the selected IntraProjection or, while an InterProjection is selected, at the last
        IntraProjection opened - the first one before any was.
        """
        names = {subnetwork.id: subnetwork.name for subnetwork in subnetworks}
        intra = [projection for projection in projections if projection.is_intra]
        rules.intra_added = len([projection for projection in intra if projection.included])
        if not intra:
            return
        keys = [self.mosaic_simulator_service.projection_key(projection) for projection in intra]
        rules.intra_projection = next((key for key in (rules.selected_projection, last_key) if key in keys), keys[0])
        rules.intra_options = [{'key': key, 'name': names[projection.source_id], 'included': projection.included,
                                'is_selected': key == rules.intra_projection}
                               for key, projection in zip(keys, intra)]

    def _inter_pickers(self, rules, subnetworks, projections, last_key=None):
        """
        Fill the Inter tab's From and To pickers. There can be as many InterProjections as ordered pairs
        of Subnetworks, too many for a tab each, so one tab picks among them. It points at the selected
        InterProjection or, while an IntraProjection is selected, at the last InterProjection opened -
        the first one before any was.
        """
        names = {subnetwork.id: subnetwork.name for subnetwork in subnetworks}
        inter = [projection for projection in projections if not projection.is_intra]
        rules.inter_total = len(inter)
        rules.inter_added = len([projection for projection in inter if projection.included])
        if not inter:
            return

        keys = {self.mosaic_simulator_service.projection_key(projection): projection for projection in inter}
        current = keys.get(rules.selected_projection) or keys.get(last_key) or inter[0]
        rules.inter_projection = self.mosaic_simulator_service.projection_key(current)

        # Every Subnetwork is offered on both sides, so the pickers show every combination. A pair the
        # Connectivity holds no weight for has no InterProjection: it is listed, but can not be chosen.
        sources = {projection.source_id for projection in inter}
        rules.inter_sources = [{'id': subnetwork.id, 'name': subnetwork.name,
                                'is_connected': subnetwork.id in sources,
                                'is_selected': subnetwork.id == current.source_id} for subnetwork in subnetworks]
        from_source = {projection.target_id: projection for projection in inter
                       if projection.source_id == current.source_id}
        rules.inter_targets = [{'id': subnetwork.id, 'name': names[subnetwork.id],
                                'is_connected': subnetwork.id in from_source,
                                'included': subnetwork.id in from_source and from_source[subnetwork.id].included,
                                'is_selected': subnetwork.id == current.target_id}
                               for subnetwork in subnetworks if subnetwork.id != current.source_id]

    @expose_fragment('burst/mosaic_projections_editor')
    def select_inter_projection(self, source_id=None, target_id=None, **data):
        """
        Edit the InterProjection the Inter tab's pickers point at. A source without an InterProjection
        towards the chosen target - which is what changing the source alone leads to - opens that
        source's first one instead. Answers with the Projections editor.
        """
        try:
            _, connectivity, subnetworks, projections, reset = self._projections_configuration()
        except MosaicSubnetworkException as excep:
            return self._projections_editor_error(str(excep))

        from_source = [projection for projection in projections
                       if not projection.is_intra and projection.source_id == source_id]
        chosen = [projection for projection in from_source if projection.target_id == target_id]
        if chosen or from_source:
            self.context.set_selected_projection(
                self.mosaic_simulator_service.projection_key((chosen or from_source)[0]))
        return self._projections_editor_rules(connectivity, subnetworks, projections, reset).to_dict()

    def _projections_configuration(self):
        """
        :return: the Mosaic Simulator configuration, its Connectivity, the saved Subnetworks and the
                 reconciled Projection configurations
        """
        mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        connectivity = h5.load_from_gid(mosaic_simulator.connectivity)
        projections, reset = self._reconcile_projections(mosaic_simulator, connectivity, subnetworks)
        return mosaic_simulator, connectivity, subnetworks, projections, reset

    def _find_projection(self, projections, projection_key):
        for index, projection in enumerate(projections):
            if self.mosaic_simulator_service.projection_key(projection) == projection_key:
                return index, projection
        raise MosaicSubnetworkException("This Projection is no longer part of the configuration.")

    @expose_fragment('burst/mosaic_projections_editor')
    def select_projection(self, projection_key=None, **data):
        """
        Edit another Projection. Answers with the Projections editor, its tab selected.
        """
        try:
            _, connectivity, subnetworks, projections, reset = self._projections_configuration()
            self._find_projection(projections, projection_key)
        except MosaicSubnetworkException as excep:
            return self._projections_editor_error(str(excep))
        self.context.set_selected_projection(projection_key)
        return self._projections_editor_rules(connectivity, subnetworks, projections, reset).to_dict()

    @expose_fragment('burst/mosaic_projections_editor')
    def set_projection_included(self, projection_key=None, included=None, **data):
        """
        Add a Projection to the simulation, or remove it. Only the added Projections are stored in the
        session, so adding one is what puts it there and removing it takes it out again.

        A Projection not added yet is set up on screen only, so adding it posts the editor's fields with
        it: they are checked the way an edit is, and the Projection is added with them, or not at all. A
        removed one stays on screen with its settings until another Projection is opened, so adding it
        straight back keeps them. Answers with the Projections editor.
        """
        try:
            mosaic_simulator, connectivity, subnetworks, projections, reset = self._projections_configuration()
            index, projection = self._find_projection(projections, projection_key)
        except MosaicSubnetworkException as excep:
            return self._projections_editor_error(str(excep))
        self.context.set_selected_projection(projection_key)

        including = str(included).lower() in ('true', 'on', '1')
        edit = None
        if including and 'cv' in data:
            candidate, edit = self._edit_projection(connectivity, subnetworks, mosaic_simulator.dt, projections,
                                                    index, data, included=True)
            if not edit['applied']:
                return self._projections_editor_rules(connectivity, subnetworks, projections, reset,
                                                      edit).to_dict()
            projections[index] = candidate
        else:
            projection.included = including

        self._store_added_projections(mosaic_simulator, projections)
        return self._projections_editor_rules(connectivity, subnetworks, projections, reset, edit,
                                              changed=True).to_dict()

    @expose_fragment('burst/mosaic_projections_editor')
    def set_projection(self, projection_key=None, **data):
        """
        Apply what was edited on one Projection, as soon as it was edited.

        The change is tried on a copy first: it is applied only when the form accepts it, the Projection
        makes sense for the library, and the whole NetworkSet still builds with it. A refused one answers
        with the editor showing the values as entered and the reasons, and leaves the configuration as it
        was.

        Only an added Projection is stored in the session. A change to one not added yet is checked and
        answered with, but stays on screen, until the Projection is added with it.
        """
        try:
            mosaic_simulator, connectivity, subnetworks, projections, reset = self._projections_configuration()
            index, projection = self._find_projection(projections, projection_key)
        except MosaicSubnetworkException as excep:
            return self._projections_editor_error(str(excep))
        # the Projection being edited is the one on screen
        self.context.set_selected_projection(projection_key)

        candidate, edit = self._edit_projection(connectivity, subnetworks, mosaic_simulator.dt, projections,
                                                index, data, included=projection.included)
        stored = edit['applied'] and candidate.included
        if edit['applied']:
            projections[index] = candidate
        if stored:
            self._store_added_projections(mosaic_simulator, projections)
        return self._projections_editor_rules(connectivity, subnetworks, projections, reset, edit,
                                              changed=stored).to_dict()

    def _edit_projection(self, connectivity, subnetworks, dt, projections, index, data, included):
        """
        Try what was posted for one Projection on a copy of it, and change nothing.

        A coupling function other than the one the posted parameters belong to starts from its own
        defaults - Linear from the classic Simulator's - since the parameters on screen belonged to the
        previous one. The editor says which function they belong to, as the function of a Projection not
        added yet is not stored anywhere else; without it, they belong to the Projection's own.

        A field not posted keeps the Projection's own value: an editor rendered before the Delays choice
        existed does not post it, and a missing coupling function must not read as choosing none.

        :param included: whether the copy is part of the simulation, so an added one is built with the rest
        :return: the edited copy, and what the editor shows for it: its forms, whether the change is
                 valid and, when the NetworkSet does not build with it, why
        """
        projection = projections[index]
        form, coupling_form = self._projection_forms(subnetworks, projection)
        data = dict(data)
        data.setdefault('delays', str(projection.delays))
        # the drop down can choose no coupling function, so a missing field must not read as that choice
        data.setdefault('coupling', coupling_label(projection.coupling) if projection.coupling is not None
                        else CouplingFunctionSelectField.missing_value)
        form.fill_from_post(data)
        is_valid = form.validate()
        candidate = copy.deepcopy(projection)
        candidate.included = included

        if is_valid:
            candidate.source_cvar = [form.source_cvar.data]
            candidate.target_cvar = [form.target_cvar.data]
            candidate.scale = form.scale.data
            candidate.cv = form.cv.data
            candidate.delays = form.delays.data
            # no coupling function at all is a choice too: the weighted sum is passed on unchanged
            coupling_class = form.coupling.data.value if form.coupling.data is not None else None
            if coupling_class is None:
                candidate.coupling = None
                coupling_form = None
            else:
                parameters_for = data.get('coupling_parameters_for') or type(candidate.coupling).__name__
                if type(candidate.coupling) is not coupling_class:
                    candidate.coupling = self._new_coupling(coupling_class)
                coupling_form = MosaicCouplingForm(coupling_class)
                if parameters_for == coupling_class.__name__:
                    coupling_form.fill_from_post(data)
                    is_valid = coupling_form.validate() and self._fill_coupling(coupling_form, candidate.coupling)
                else:
                    coupling_form.fill_from_trait(candidate.coupling)

        if is_valid:
            for field_name, message in self.mosaic_simulator_service.validate_projection(candidate).items():
                getattr(form, field_name).errors.append(message)
                is_valid = False

        error = None
        if is_valid and candidate.included:
            trial = list(projections)
            trial[index] = candidate
            try:
                self.mosaic_simulator_service.build_network_set(connectivity, subnetworks, dt, trial)
            except Exception as excep:
                self.logger.warning("Refused a Projection configuration: %s", excep)
                error = "This configuration can not be simulated: {}".format(excep)
                is_valid = False

        if is_valid:
            # shown as applied, so what is on screen is what the Projection holds
            form.fill_from_projection(candidate)
        return candidate, {'form': form, 'coupling_form': coupling_form, 'applied': is_valid, 'error': error}

    def _new_coupling(self, coupling_class):
        default = self.mosaic_simulator_service.default_coupling()
        return default if coupling_class is type(default) else coupling_class()

    @staticmethod
    def _fill_coupling(coupling_form, coupling):
        try:
            coupling_form.fill_trait(coupling)
            return True
        except Exception:
            # fill_trait has put the reason on the field it could not set
            return False

    def _projection_forms(self, subnetworks, projection):
        by_id = {subnetwork.id: subnetwork for subnetwork in subnetworks}
        source_names = self.mosaic_simulator_service.coupling_variable_names(
            by_id[projection.source_id].dynamics.model)
        target_names = self.mosaic_simulator_service.coupling_variable_names(
            by_id[projection.target_id].dynamics.model)
        return (MosaicProjectionForm(source_names, target_names),
                MosaicCouplingForm(type(projection.coupling)) if projection.coupling is not None else None)

    def _back_to_dynamics(self, mosaic_simulator, subnetworks, draft, message):
        """
        Refuse to move on and hand the Subnetwork dynamics step back, so the wizard never shows a step
        built from a configuration the user has not saved.
        """
        common.set_error_message(message)
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SUBNETWORK_DYNAMICS_URL)
        form = MosaicSubnetworkDynamicsFragment()
        form.fill_from_trait(mosaic_simulator)
        # carried on the answer too, since a message set on the session does not reach a fragment
        return self._dynamics_step_rules(form, subnetworks, draft, error_message=message).to_dict()

    # ---------------------------------------------------------------- Monitors

    # What the sections of the Monitors editor configure: the global Monitors, or one Subnetwork's own
    GLOBAL_MONITOR_SCOPE = ''

    @expose_fragment('mosaic_simulator_fragment')
    def monitors_editor(self, **data):
        """
        The Monitors step: first which kind of Monitors the simulation records with, then the Monitors of
        the whole network, or one tab per Subnetwork for its own, and under them every section configuring
        those Monitors at once - which ones are chosen, then each one's parameters - closed by the row
        moving on to the closing step. Each section is applied as soon as it changes, like the Subnetwork
        editor's. The client asks for it again after a change altering which sections there are.
        """
        return self._monitors_editor().to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def open_monitors(self, **data):
        """
        Open the Monitors editor as the configuration holds it. Moving on from the Projections comes here.
        """
        return self._monitors_editor().to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def select_monitor_scope(self, scope=None, **data):
        """
        Show another Subnetwork tab of the Monitors editor, given the Subnetwork's identifier. An unknown
        one shows the first Subnetwork.
        """
        self.context.set_selected_monitor_scope(scope or self.GLOBAL_MONITOR_SCOPE)
        return self._monitors_editor().to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_monitor_kind(self, **data):
        """
        The section choosing whether the simulation records with the Monitors of the whole network or with
        each Subnetwork's own. The kind left keeps how it was configured, so switching back restores it,
        but it is not recorded with. Answers with the editor, which offers the Monitors of the kind chosen.
        """
        try:
            mosaic_simulator, _, _, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        if cherrypy.request.method != POST_REQUEST:
            return self._monitors_editor().to_dict()

        form = MosaicMonitorKindFragment()
        form.fill_from_post(data)
        if not form.validate():
            # not one of the kinds on offer
            return self._monitor_kind_rules(form).to_dict()

        previous_monitors = self.mosaic_simulator_service.recording_monitors(mosaic_simulator)
        mosaic_simulator.monitor_kind = form.monitor_kind.value
        # a BOLD Monitor of the kind now recorded may have been chosen for a shorter simulation
        self._make_room_for_new_bold(mosaic_simulator, previous_monitors)
        self.context.set_mosaic_simulator(mosaic_simulator)
        return self._monitors_editor().to_dict()

    @expose_fragment('mosaic_simulator_fragment')
    def set_monitors(self, subnetwork_id=None, **data):
        """
        The section choosing the Monitors of one tab: the global ones, or with ``subnetwork_id`` - a path
        segment of the section's url, so a section can never apply to another tab than its own - one
        Subnetwork's. Answers with the editor, whose sections follow the selection, or with this section
        and its error when refused.
        """
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        if cherrypy.request.method != POST_REQUEST:
            return self._monitors_editor().to_dict()

        subnetwork = self._monitor_scope_subnetwork(subnetworks, subnetwork_id)
        if subnetwork_id and subnetwork is None:
            # the Subnetwork is no longer part of the configuration
            return self._monitors_editor().to_dict()
        owner = mosaic_simulator if subnetwork is None else subnetwork

        form = MosaicMonitorsFragment(subnetwork)
        form.fill_from_post(data)
        if not form.validate():
            return self._monitor_selection_rules(subnetwork, form).to_dict()

        previous_monitors = self.mosaic_simulator_service.recording_monitors(mosaic_simulator)
        # the selector is built on an ad hoc List carrying no field_name, so fill_trait would skip it: the
        # Monitors are built here, the way the classic Cockpit builds its own
        owner.monitors = form.monitors_from_post(owner.monitors)
        self._make_room_for_new_bold(mosaic_simulator, previous_monitors)
        self.context.set_mosaic_simulator(mosaic_simulator)

        return self._monitors_editor().to_dict()

    def _make_room_for_new_bold(self, mosaic_simulator, previous_monitors):
        """
        A BOLD Monitor's default period is longer than the default simulation, which could never be
        launched, so a BOLD Monitor newly recorded with makes room for itself. The length is only asked on
        the closing step, which says so.

        :param previous_monitors: the Monitors recorded with before the change
        """
        raised_length = self.mosaic_simulator_service.length_for_new_bold(
            previous_monitors, self.mosaic_simulator_service.recording_monitors(mosaic_simulator),
            mosaic_simulator.simulation_length)
        if raised_length is not None:
            mosaic_simulator.simulation_length = raised_length
            self.context.set_length_raised_for_bold(raised_length)

    @expose_fragment('mosaic_simulator_fragment')
    def set_monitor_params(self, current_monitor_name, subnetwork_id=None, **data):
        """
        The section holding one Monitor's parameters. Answers with the editor once applied, or with this
        section and its errors when refused.

        :param subnetwork_id: the Subnetwork the Monitor records alone; None for a global Monitor. Both
               arrive as path segments of the section's url.
        """
        return self._handle_monitor_section(current_monitor_name, subnetwork_id, data, is_equation=False)

    @expose_fragment('mosaic_simulator_fragment')
    def set_monitor_equation(self, current_monitor_name, subnetwork_id=None, **data):
        """
        The section holding the parameters of a BOLD Monitor's haemodynamic response Equation.
        """
        return self._handle_monitor_section(current_monitor_name, subnetwork_id, data, is_equation=True)

    @expose_fragment('mosaic_simulator_fragment')
    def set_simulation_summary(self, **data):
        """
        The closing step of the global configuration: what each Monitor records, over how long, and the
        shape of the array that produces.
        """
        return self._simulation_summary_step()

    def _handle_monitor_section(self, current_monitor_name, subnetwork_id, data, is_equation):
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        subnetwork = self._monitor_scope_subnetwork(subnetworks, subnetwork_id)
        owner = mosaic_simulator if subnetwork is None else subnetwork
        monitor = self._find_monitor(owner.monitors, current_monitor_name)
        if (subnetwork_id and subnetwork is None) or monitor is None or \
                (is_equation and not isinstance(monitor, BoldViewModel)):
            # the selection changed under this section, so show the editor as it now is
            return self._monitors_editor().to_dict()

        if cherrypy.request.method != POST_REQUEST:
            return self._monitors_editor().to_dict()

        form = self._monitor_form(mosaic_simulator, monitor, is_equation, subnetwork)
        form.fill_from_post(data)
        if not form.validate():
            return self._monitor_section_rules(mosaic_simulator, monitor, is_equation, subnetwork, form).to_dict()

        # filled onto a copy, which only replaces the stored Monitor once accepted: a refused value must
        # not stay on the configuration
        candidate = copy.deepcopy(monitor)
        form.fill_trait(candidate.hrf_kernel if is_equation else candidate)
        if subnetwork is not None and not is_equation:
            # the form deals in names, the Monitor in positions in what the Subnetwork's Model watches
            self.mosaic_simulator_service.choose_variables(candidate, form.chosen_variables,
                                                           subnetwork.dynamics.model)

        try:
            # Only against the integration step size: the simulation length is asked last, on the
            # closing step, and checked against at launch.
            self.mosaic_simulator_service.validate_sampling_periods([candidate], mosaic_simulator.dt)
            if subnetwork is not None:
                # a Subnetwork's Recorder is sized from the period, so it has to be what is recorded
                self.mosaic_simulator_service.validate_period_multiples([candidate], mosaic_simulator.dt)
        except MosaicSubnetworkException as excep:
            # on the field it is about, since a message set on the session does not reach a fragment
            period_field = getattr(form, 'period', None)
            if period_field is not None:
                period_field.errors.append(str(excep))
            common.set_error_message(str(excep))
            return self._monitor_section_rules(mosaic_simulator, monitor, is_equation, subnetwork, form).to_dict()

        owner.monitors = [candidate if stored is monitor else stored for stored in owner.monitors]
        if subnetwork is not None and not is_equation:
            # its variables were just confirmed, so what it lost is no longer news
            self._forget_dropped_variables(candidate)
        self.context.set_mosaic_simulator(mosaic_simulator)
        return self._monitors_editor().to_dict()

    # ---------------------------------------------------------------- Monitors editor

    @staticmethod
    def _monitor_scope_subnetwork(subnetworks, subnetwork_id):
        """
        :return: the Subnetwork carrying the given identifier, or None for the global scope and for an
                 identifier no Subnetwork carries any more
        """
        if not subnetwork_id:
            return None
        for subnetwork in subnetworks or []:
            if subnetwork.id == subnetwork_id:
                return subnetwork
        return None

    @staticmethod
    def _find_monitor(monitors, monitor_name):
        for monitor in monitors or []:
            if type(monitor).__name__ == monitor_name:
                return monitor
        return None

    def _selected_monitor_scope(self, mosaic_simulator, subnetworks):
        """
        :return: the Subnetwork whose own Monitors the editor shows - the tab last picked, or the first
                 Subnetwork when that one is no longer part of the configuration - or None while the
                 simulation records with the global Monitors
        """
        if not self.mosaic_simulator_service.records_per_subnetwork(mosaic_simulator) or not subnetworks:
            return None
        selected = self._monitor_scope_subnetwork(subnetworks, self.context.selected_monitor_scope)
        return selected if selected is not None else subnetworks[0]

    @staticmethod
    def _build_monitor_url(url, monitor=None, subnetwork=None):
        """
        The action url of one section of the Monitors editor. The Monitor's class name and, for a
        Subnetwork's own Monitor, that Subnetwork's identifier are path segments, which is how the exposed
        method receives them - the same shape the classic Cockpit gives its own Monitor steps.
        """
        segments = [url]
        if monitor is not None:
            segments.append(type(monitor).__name__)
        if subnetwork is not None:
            segments.append(subnetwork.id)
        return '/'.join(segments)

    def _monitors_editor(self):
        """
        :return: the rules of the Monitors editor, showing the selected tab
        """
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            common.set_error_message(str(excep))
            rules = MosaicSimulatorFragmentRenderingRules(
                None, MosaicSimulatorURLs.MONITORS_EDITOR_URL, load_error=str(excep))
            rules.is_monitors_editor = True
            return rules

        per_subnetwork = self.mosaic_simulator_service.records_per_subnetwork(mosaic_simulator)
        selected = self._selected_monitor_scope(mosaic_simulator, subnetworks)
        owner = mosaic_simulator if selected is None else selected

        sections = []
        if per_subnetwork == (selected is not None):
            # per Subnetwork with no Subnetwork at all, there is nothing to choose a Monitor for
            sections.append(self._monitor_selection_rules(selected))
        for monitor in (owner.monitors or []) if sections else []:
            if selected is None and isinstance(monitor, RawViewModel):
                # a global Raw records every integration step and documents its period as ignored, so
                # it has nothing to configure
                continue
            sections.append(self._monitor_section_rules(mosaic_simulator, monitor, False, selected))
            if isinstance(monitor, BoldViewModel):
                sections.append(self._monitor_section_rules(mosaic_simulator, monitor, True, selected))

        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.MONITORS_EDITOR_URL)
        rules = MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.MONITORS_EDITOR_URL, MosaicSimulatorURLs.SET_PROJECTIONS_URL)
        rules.is_monitors_editor = True
        rules.monitor_kind_section = self._monitor_kind_rules()
        rules.editor_sections = sections
        rules.editor_actions = self._monitors_actions_rules()
        # the Subnetwork tabs, only while each Subnetwork records with its own Monitors
        rules.monitor_scopes = self._monitor_scope_choices(subnetworks, selected) if per_subnetwork else []
        rules.next_step_url = MosaicSimulatorURLs.SET_SIMULATION_SUMMARY_URL
        return rules

    def _monitor_scope_choices(self, subnetworks, selected):
        """
        :return: one tab per Subnetwork, naming the Monitors chosen for it for its tooltip
        """
        scopes = [(subnetwork.id, subnetwork.name, subnetwork.monitors) for subnetwork in subnetworks or []]
        selected_id = self.GLOBAL_MONITOR_SCOPE if selected is None else selected.id
        dropped = self.context.monitor_variables_dropped
        return [{'id': scope_id,
                 'name': name,
                 'monitors': [self._monitor_ui_name(monitor) for monitor in monitors or []],
                 'is_selected': scope_id == selected_id,
                 # a Monitor there lost a variable when its Model was saved, and was not looked at since
                 'is_modified': any(str(monitor.gid) in dropped for monitor in monitors or [])}
                for scope_id, name, monitors in scopes]

    def _monitor_kind_rules(self, form=None):
        """
        The section on top of the Monitors editor choosing which kind of Monitors the simulation records
        with.
        """
        if form is None:
            form = MosaicMonitorKindFragment()
            form.fill_from_trait(self.context.mosaic_simulator)
        return self._section_rules(form, MosaicSimulatorURLs.SET_MONITOR_KIND_URL)

    def _monitor_selection_rules(self, subnetwork, form=None):
        """
        The section choosing which Monitors one tab records with.
        """
        if form is None:
            form = MosaicMonitorsFragment(subnetwork)
            form.fill_from_trait(self.context.mosaic_simulator if subnetwork is None else subnetwork)
        return self._section_rules(form, self._build_monitor_url(MosaicSimulatorURLs.SET_MONITORS_URL,
                                                                 subnetwork=subnetwork))

    def _monitor_form(self, mosaic_simulator, monitor, is_equation, subnetwork=None):
        if is_equation:
            return get_form_for_equation(type(monitor.hrf_kernel))()

        if subnetwork is not None:
            form = get_form_for_mosaic_subnetwork_monitor(type(monitor))()
            # what is on offer is what this Subnetwork's Model watches, as its dynamics were saved
            model = subnetwork.dynamics.model
            form.offer_variables(self.mosaic_simulator_service.watched_variables(model),
                                 self.mosaic_simulator_service.chosen_variables(monitor, model))
        else:
            form_class = get_form_for_mosaic_monitor(type(monitor))
            if issubclass(form_class, MosaicSpatialAverageMonitorForm):
                # which default masks are on offer depends on what this Connectivity carries
                form = form_class(connectivity_gid=mosaic_simulator.connectivity)
            else:
                form = form_class()
        return self.algorithm_service.prepare_adapter_form(form_instance=form,
                                                           project_id=self.context.project.id)

    def _monitor_section_rules(self, mosaic_simulator, monitor, is_equation, subnetwork, form=None):
        """
        The section holding one Monitor's parameters, or its haemodynamic response Equation's.
        """
        url = self._build_monitor_url(MosaicSimulatorURLs.SET_MONITOR_EQUATION_URL if is_equation
                                      else MosaicSimulatorURLs.SET_MONITOR_PARAMS_URL, monitor, subnetwork)
        if form is None:
            form = self._monitor_form(mosaic_simulator, monitor, is_equation, subnetwork)
            form.fill_from_trait(monitor.hrf_kernel if is_equation else monitor)

        rules = self._section_rules(form, url)
        rules.monitor_name = self._monitor_legend(monitor, is_equation)
        if is_equation:
            # configures a part of the BOLD Monitor above it
            rules.section_level = 1
        elif subnetwork is not None:
            rules.monitor_notice = self._dropped_variables_note(monitor)
        return rules

    @staticmethod
    def _monitors_actions_rules():
        """
        The row closing the Monitors editor: Previous back to the Projections, Next on to the closing
        step. Every section is applied as it changes, so there is nothing left to store.
        """
        rules = MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.MONITORS_ACTIONS_URL, MosaicSimulatorURLs.SET_PROJECTIONS_URL)
        rules.is_monitors_actions_fragment = True
        rules.next_form_action_url = MosaicSimulatorURLs.SET_SIMULATION_SUMMARY_URL
        return rules

    @staticmethod
    def _monitor_ui_name(monitor):
        return get_monitor_to_ui_name_dict(MosaicMonitorsFragment.IS_SURFACE_SIMULATION).get(
            type(monitor), type(monitor).__name__.replace('ViewModel', ''))

    @classmethod
    def _monitor_legend(cls, monitor, is_equation, subnetwork=None):
        legend = '{} monitor'.format(cls._monitor_ui_name(monitor))
        if subnetwork is not None:
            legend = '{} of {}'.format(legend, subnetwork.name)
        if is_equation:
            return '{} - haemodynamic response'.format(legend)
        return legend

    # ---------------------------------------------------------------- Global configuration steps

    def _simulation_summary_step(self):
        """
        The closing step: the simulation length and name, asked last, and the Launch button, under a
        warning when the global Monitors will not record in region order. The Monitors are checked against
        the length when it is launched.
        """
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        # back to the row closing the Monitors editor, which is what unlocks it as a whole
        previous_url = MosaicSimulatorURLs.MONITORS_ACTIONS_URL

        form = MosaicLaunchFragment(default_simulation_name=self._default_simulation_name())
        form.simulation_length.data = mosaic_simulator.simulation_length

        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_SIMULATION_SUMMARY_URL)
        rules = MosaicSimulatorFragmentRenderingRules(
            form, MosaicSimulatorURLs.SET_SIMULATION_SUMMARY_URL, previous_url,
            fragment_title="Simulation")
        rules.is_simulation_summary_fragment = True
        rules.is_launch_fragment = True
        if not self.mosaic_simulator_service.records_per_subnetwork(mosaic_simulator):
            # how the Subnetworks are laid out in what a Monitor of the whole network records
            rules.output_layout = self.mosaic_simulator_service.output_layout(subnetworks)
        rules.length_note = self._length_note(mosaic_simulator)
        return rules.to_dict()

    def _length_note(self, mosaic_simulator):
        """
        :return: why the simulation length is what the closing step shows, while it is still the one raised
                 for a newly chosen BOLD Monitor; None otherwise
        """
        raised = self.context.length_raised_for_bold
        if raised is None or mosaic_simulator.simulation_length != raised:
            return None
        if not any(isinstance(monitor, BoldViewModel)
                   for monitor in self.mosaic_simulator_service.recording_monitors(mosaic_simulator)):
            return None
        return ('The simulation length was raised to {:.10g} ms when a BOLD Monitor was chosen, so that it '
                'records {} samples. Shorten it if fewer will do.'
                .format(raised, self.mosaic_simulator_service.BOLD_SAMPLES_BY_DEFAULT))

    def _default_simulation_name(self):
        """
        The name this simulation is offered, numbered the way the classic Cockpit numbers its own.
        """
        name, _ = self.burst_service.prepare_simulation_name(
            BurstConfiguration(self.context.project.id), self.context.project.id)
        return name

    @expose_json
    def launch_simulation(self, **data):
        """
        Check the length and name asked on the last step. Storing and launching the Mosaic simulation is
        not available yet, so a valid configuration is answered with that.
        """
        try:
            mosaic_simulator, _, _, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return {'error': str(excep)}

        form = MosaicLaunchFragment()
        try:
            form.fill_from_post(data)
        except Exception as excep:
            self.logger.exception(excep)
            return {'error': str(excep)}

        # the length is asked here, last, so the Monitors are checked against it here too
        simulation_length = form.simulation_length.value
        if not form.simulation_length.validate() or simulation_length is None or simulation_length <= 0:
            return {'error': 'The simulation length has to be a positive number of milliseconds.'}
        try:
            # the step size again too: it is shared through the session, so another tab can change it after
            # the Monitors were checked
            # only the kind of Monitors recorded with: the other kind is set aside
            self.mosaic_simulator_service.validate_recording_monitors(mosaic_simulator, simulation_length)
        except MosaicSubnetworkException as excep:
            return {'error': str(excep)}
        mosaic_simulator.simulation_length = simulation_length
        self.context.set_mosaic_simulator(mosaic_simulator)

        return {'error': 'Launching Mosaic simulations is not available yet.'}

    # ---------------------------------------------------------------- Region Model

    @expose_fragment('burst/mosaic_region_model')
    def configure_region_model(self, **data):
        """
        Place saved Dynamics on the regions of the Subnetwork being configured, shown in the third
        column. Only that Subnetwork's own regions are listed: its Model applies to the nodes it owns, so
        a parameter value is needed for each of those and for no other.
        """
        try:
            rules = self._region_model_rules()
        except MosaicSubnetworkException as excep:
            rules = MosaicSimulatorFragmentRenderingRules(
                None, MosaicSimulatorURLs.CONFIGURE_REGION_MODEL_URL, load_error=str(excep))
            rules.phase_plane_url = self.build_path(PHASE_PLANE_PATH)
            return rules.to_dict()
        return rules.to_dict()

    @expose_json
    def apply_region_model(self, dynamic_id=None, node_indices=None, **data):
        """
        Put the given Model configuration on the given regions. This only records the placement, the way
        the classic page's Apply to selected nodes does; Submit is what writes it onto the Model.
        """
        try:
            subnetwork, dynamics, assignment, region_labels = self._region_model_state()
        except MosaicSubnetworkException as excep:
            return {'status': 'error', 'message': str(excep), 'rows': [], 'unassigned': 0}

        dynamics_by_id = {dynamic.id: dynamic for dynamic in dynamics}
        try:
            chosen_id = int(dynamic_id)
        except (TypeError, ValueError):
            chosen_id = None

        if chosen_id not in dynamics_by_id:
            return self._region_model_state_answer(
                subnetwork, dynamics_by_id, assignment, region_labels,
                "This Model configuration is not available for this Subnetwork.", is_error=True)

        nodes = self._parse_node_indices(node_indices)
        if nodes is None:
            return self._region_model_state_answer(
                subnetwork, dynamics_by_id, assignment, region_labels,
                "The regions to configure could not be read.", is_error=True)

        owned = [node_index for node_index in nodes if node_index in set(subnetwork.node_indices)]
        if not owned:
            return self._region_model_state_answer(
                subnetwork, dynamics_by_id, assignment, region_labels,
                "Select the regions this Model configuration should be placed on.", is_error=True)

        assignment = self.mosaic_simulator_service.place_dynamic_on_regions(assignment, owned, chosen_id)
        self._store_region_model(subnetwork, assignment)

        message = "Model configuration placed on {} region{}.".format(
            len(owned), 's' if len(owned) != 1 else '')
        unassigned = self.mosaic_simulator_service.unassigned_count(list(subnetwork.node_indices), assignment)
        if unassigned == 0:
            message += " Press Submit to put these values in the Model parameters."
        else:
            message += " {} still without one.".format(unassigned)

        return self._region_model_state_answer(subnetwork, dynamics_by_id, assignment, region_labels, message)

    @expose_fragment('mosaic_simulator_fragment')
    def submit_region_model(self, **data):
        """
        Write what was placed on the regions onto the Subnetwork's Model, as one array per parameter, and
        answer with the refreshed Model parameters step so the values show up there.

        Like every other Phase 3 edit this reaches the draft only; the existing Save Configuration is
        what stores it on the Mosaic Simulator configuration.
        """
        try:
            subnetwork, dynamics, assignment, _ = self._region_model_state()
        except MosaicSubnetworkException as excep:
            return self._back_to_connectivity(str(excep))

        dynamics_by_id = {dynamic.id: dynamic for dynamic in dynamics}
        try:
            self.mosaic_simulator_service.apply_dynamics_to_model(
                subnetwork.dynamics.model, list(subnetwork.node_indices), assignment, dynamics_by_id)
        except MosaicSubnetworkException as excep:
            # answers with the step unchanged, so the values on screen keep matching the configuration
            common.set_error_message(str(excep))
            return self._model_params_step_rules(subnetwork.dynamics).to_dict()

        common.set_info_message(
            "The Model parameters of '{}' now hold one value per region.".format(subnetwork.name))
        return self._model_params_step_rules(subnetwork.dynamics).to_dict()

    # ---------------------------------------------------------------- Region Model helpers

    def _region_model_state(self):
        """
        :return: the draft Subnetwork being configured, the Dynamics that can be placed on it, what is
                 placed on its regions already, and the Connectivity region labels
        """
        mosaic_simulator, region_labels, subnetworks, _ = self._load_subnetworks_configuration()
        draft = self._prepare_dynamics_draft(subnetworks, mosaic_simulator.dt)
        selected = self._selected_subnetwork(subnetworks)

        # the panel edits the draft Model, so the existing Save Configuration is what commits it
        subnetwork = self.mosaic_simulator_service.copy_subnetworks([selected])[0]
        subnetwork.dynamics = draft[selected.id]

        dynamics = self.mosaic_simulator_service.dynamics_for_model(
            dao.get_dynamics_for_user(self.context.logged_user.id), subnetwork.dynamics.model)

        assignment = (self.context.region_model or {}).get(selected.id, {})
        # a regrouping may have taken regions away from this Subnetwork since this was last edited
        assignment = self.mosaic_simulator_service.restrict_assignment(assignment, subnetwork.node_indices)

        return subnetwork, dynamics, assignment, region_labels

    def _store_region_model(self, subnetwork, assignment):
        region_model = dict(self.context.region_model or {})
        region_model[subnetwork.id] = assignment
        self.context.set_region_model(region_model)

    def _region_model_rules(self):
        subnetwork, dynamics, assignment, region_labels = self._region_model_state()
        dynamics_by_id = {dynamic.id: dynamic for dynamic in dynamics}

        rules = MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.CONFIGURE_REGION_MODEL_URL, fragment_title="Region Model")
        rules.phase_plane_url = self.build_path(PHASE_PLANE_PATH)
        rules.region_model_subnetwork = subnetwork
        rules.region_model_dynamics = dynamics
        rules.region_model_rows = self.mosaic_simulator_service.region_model_rows(
            list(subnetwork.node_indices), region_labels, assignment, dynamics_by_id)
        rules.region_model_unassigned = self.mosaic_simulator_service.unassigned_count(
            list(subnetwork.node_indices), assignment)
        return rules

    def _region_model_state_answer(self, subnetwork, dynamics_by_id, assignment, region_labels,
                                   message, is_error=False):
        return {
            'status': 'error' if is_error else 'ok',
            'message': message,
            'rows': self.mosaic_simulator_service.region_model_rows(
                list(subnetwork.node_indices), region_labels, assignment, dynamics_by_id),
            'unassigned': self.mosaic_simulator_service.unassigned_count(
                list(subnetwork.node_indices), assignment)
        }

    @staticmethod
    def _parse_node_indices(node_indices):
        try:
            nodes = json.loads(node_indices) if node_indices else []
        except ValueError:
            return None
        if not isinstance(nodes, list):
            return None
        try:
            return [int(node_index) for node_index in nodes]
        except (TypeError, ValueError):
            return None

    # ---------------------------------------------------------------- Dynamics helpers

    def _prepare_dynamics_draft(self, subnetworks, dt):
        """
        The dynamics being edited, seeded from the saved ones, with the entries of Subnetworks that no
        longer exist dropped and the shared dt applied to every Integrator.
        """
        draft = self.mosaic_simulator_service.prepare_dynamics_draft(subnetworks, self.context.dynamics_draft)
        self.mosaic_simulator_service.apply_shared_dt(draft, dt)
        # The shared dt is a simulation wide setting, not part of the per Subnetwork draft: it is stored
        # the moment it is edited, on any Subnetwork's Integrator, so the saved Integrators get it too.
        # Leaving them behind would report a pending change that the user cannot save away.
        self.mosaic_simulator_service.apply_shared_dt(
            {subnetwork.id: subnetwork.dynamics for subnetwork in subnetworks or []}, dt)
        self.context.set_dynamics_draft(draft)
        return draft

    def _selected_subnetwork(self, subnetworks):
        """
        :return: the Subnetwork being configured, defaulting to the first one and falling back to it when
                 the remembered selection is no longer part of the configuration
        """
        try:
            return self.mosaic_simulator_service.find_subnetwork(subnetworks, self.context.selected_subnetwork)
        except MosaicSubnetworkException:
            self.context.set_selected_subnetwork(subnetworks[0].id)
            return subnetworks[0]

    def _selected_dynamics(self):
        """
        :return: the draft dynamics of the Subnetwork being configured, and the Mosaic Simulator
                 configuration holding the shared dt
        """
        mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        draft = self._prepare_dynamics_draft(subnetworks, mosaic_simulator.dt)
        selected = self._selected_subnetwork(subnetworks)
        return draft[selected.id], mosaic_simulator

    def _dynamics_step_rules(self, form, subnetworks, draft, error_message=None, notice_message=None):
        rules = MosaicSimulatorFragmentRenderingRules(
            form, MosaicSimulatorURLs.SET_SUBNETWORK_DYNAMICS_URL, MosaicSimulatorURLs.SET_SUBNETWORKS_URL,
            is_dynamics_summary_fragment=True, fragment_title="Subnetwork dynamics", subnetworks=subnetworks,
            # No context_form_url: the Model and Integrator of each Subnetwork are configured in this
            # column, under this step, so the third column is handed back to the Results view here.
            dynamics_by_id=draft, selected_subnetwork=self._selected_subnetwork(subnetworks).id,
            is_modified=not self.mosaic_simulator_service.same_dynamics(subnetworks, draft))
        rules.error_message = error_message
        rules.notice_message = notice_message
        rules.next_step_url = MosaicSimulatorURLs.SUBNETWORK_EDITOR_URL
        return rules

    @staticmethod
    def _step_rules(form, form_action_url, previous_form_action_url):
        return MosaicSimulatorFragmentRenderingRules(form, form_action_url, previous_form_action_url)

    @staticmethod
    def _section_rules(form, form_action_url):
        """
        One section of the Subnetwork editor. It has no Next or Previous: the client applies it on its
        own whenever one of its fields changes, and the editor closes with a single row of actions.
        """
        rules = MosaicSimulatorFragmentRenderingRules(form, form_action_url)
        rules.is_editor_section = True
        return rules

    def _selected_subnetwork_editor(self):
        try:
            mosaic_simulator, _, subnetworks, _ = self._load_subnetworks_configuration()
        except MosaicSubnetworkException as excep:
            return self._editor_error_rules(str(excep))
        draft = self._prepare_dynamics_draft(subnetworks, mosaic_simulator.dt)
        selected = self._selected_subnetwork(subnetworks)
        return self._subnetwork_editor_rules(selected.name, draft[selected.id])

    @staticmethod
    def _editor_error_rules(message):
        common.set_error_message(message)
        rules = MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.SUBNETWORK_EDITOR_URL, load_error=message)
        rules.is_subnetwork_editor = True
        return rules

    def _subnetwork_editor_rules(self, subnetwork_name, dynamics):
        """
        The editor of one Subnetwork's dynamics: Model, Model parameters, Integrator, Integrator
        parameters and, where they apply, Noise and its Equation, all editable at once and filled from
        the draft, closed by the row of actions storing them.

        Which sections there are follows the classes in the draft, so after a class change the client
        simply asks for the editor again.
        """
        sections = [self._model_step_rules(dynamics),
                    self._model_params_step_rules(dynamics),
                    self._integrator_step_rules(dynamics),
                    self._integrator_params_step_rules(dynamics)]

        if isinstance(dynamics.integrator, IntegratorStochasticViewModel):
            sections.append(self._noise_params_step_rules(dynamics))
            if isinstance(dynamics.integrator.noise, MultiplicativeNoiseViewModel):
                sections.append(self._noise_equation_step_rules(dynamics))

        sections.append(self._editor_actions_rules())

        rules = MosaicSimulatorFragmentRenderingRules(None, MosaicSimulatorURLs.SUBNETWORK_EDITOR_URL)
        rules.is_subnetwork_editor = True
        rules.editor_subnetwork_name = subnetwork_name
        rules.editor_sections = sections
        rules.next_step_url = MosaicSimulatorURLs.SET_PROJECTIONS_URL
        return rules

    def _model_step_rules(self, dynamics):
        form = self.algorithm_service.prepare_adapter_form(form_instance=SimulatorModelFragment())
        form.fill_from_trait(dynamics)
        return self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_MODEL_URL)

    def _model_params_step_rules(self, dynamics, form=None):
        if form is None:
            form = self.algorithm_service.prepare_adapter_form(
                form_instance=get_form_for_model(type(dynamics.model))())
            form.fill_from_trait(dynamics.model)
        rules = self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_MODEL_PARAMS_URL)
        # the same action the classic Cockpit offers next to the Model parameters, except that it fills
        # the third column instead of opening a page of its own
        rules.include_region_model_button = True
        return rules

    def _integrator_step_rules(self, dynamics):
        form = self.algorithm_service.prepare_adapter_form(form_instance=SimulatorIntegratorFragment())
        # the Integrator parameters are the next section, they are not nested inside this one
        form.integrator.display_subform = False
        form.fill_from_trait(dynamics)
        return self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_INTEGRATOR_URL)

    def _integrator_params_form(self, dynamics):
        form = self.algorithm_service.prepare_adapter_form(
            form_instance=get_form_for_integrator(type(dynamics.integrator))())
        if hasattr(form, 'noise'):
            # the Noise parameters are the next section
            form.noise.display_subform = False
        return form

    @staticmethod
    def _validate_integrator_params(form):
        """
        Validate the Integrator parameters. A step size that is not positive is refused here: the form
        accepts any number, and one that is zero or negative only fails once the Projections are built.
        """
        is_valid = form.validate()
        if is_valid and form.dt.value is not None and form.dt.value <= 0:
            form.dt.errors.append('The integration step size has to be positive.')
            is_valid = False
        return is_valid

    def _set_shared_dt(self, mosaic_simulator, dt):
        """
        Make dt the step size of the whole simulation, and so of every Subnetwork's Integrator, the
        saved ones and the ones being edited alike.
        """
        mosaic_simulator.dt = dt
        self.context.set_mosaic_simulator(mosaic_simulator)
        _, _, subnetworks, _ = self._load_subnetworks_configuration()
        self._prepare_dynamics_draft(subnetworks, dt)

    def _integrator_params_step_rules(self, dynamics, form=None):
        if form is None:
            form = self._integrator_params_form(dynamics)
            form.fill_from_trait(dynamics.integrator)
        return self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_INTEGRATOR_PARAMS_URL)

    def _noise_params_step_rules(self, dynamics, form=None):
        if form is None:
            form = self.algorithm_service.prepare_adapter_form(
                form_instance=get_form_for_noise(type(dynamics.integrator.noise))())
            if hasattr(form, 'equation'):
                # the Equation parameters are the next section
                form.equation.display_subform = False
            form.fill_from_trait(dynamics.integrator.noise)
        rules = self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_NOISE_PARAMS_URL)
        # configures a part of the Integrator
        rules.section_level = 1
        return rules

    def _noise_equation_step_rules(self, dynamics, form=None):
        if form is None:
            form = self.algorithm_service.prepare_adapter_form(
                form_instance=get_form_for_equation(type(dynamics.integrator.noise.b))())
            form.fill_from_trait(dynamics.integrator.noise.b)
        rules = self._section_rules(form, MosaicSimulatorURLs.SET_SUBNETWORK_NOISE_EQUATION_PARAMS_URL)
        # configures a part of the Noise
        rules.section_level = 2
        return rules

    @staticmethod
    def _editor_actions_rules():
        """
        The row closing the Subnetwork editor: Previous back to the Subnetworks step, Save Configuration
        storing the dynamics of every Subnetwork, and Next storing them and opening the Projections.
        Nothing moves on without saving.

        Previous skips the Subnetwork dynamics step, which only holds the Subnetwork tabs and opens this
        editor on its own: stepping back to it would leave nothing to do there but step back again.
        """
        rules = MosaicSimulatorFragmentRenderingRules(
            None, MosaicSimulatorURLs.SAVE_SUBNETWORK_DYNAMICS_URL, MosaicSimulatorURLs.SET_SUBNETWORKS_URL,
            is_dynamics_save_fragment=True, next_button_label='Save Configuration')
        rules.next_form_action_url = MosaicSimulatorURLs.SET_PROJECTIONS_URL
        return rules

    # ---------------------------------------------------------------- Helpers

    def _subnetworks_step_rules(self, region_labels, subnetworks, draft):
        rules = MosaicSimulatorFragmentRenderingRules(
            MosaicSubnetworksFragment(), MosaicSimulatorURLs.SET_SUBNETWORKS_URL,
            MosaicSimulatorURLs.SET_CONNECTIVITY_URL, is_subnetworks_summary_fragment=True,
            fragment_title="Subnetworks", region_labels=region_labels, subnetworks=subnetworks,
            context_form_url=MosaicSimulatorURLs.CONFIGURE_SUBNETWORKS_URL, context_title="Subnetworks",
            is_modified=self._is_modified(subnetworks, draft),
            # The dynamics step configures the saved Subnetworks, so it only opens over a saved grouping.
            next_button_enabled=not self._is_modified(subnetworks, draft))
        rules.next_step_url = MosaicSimulatorURLs.SET_SUBNETWORK_DYNAMICS_URL
        return rules

    def _back_to_connectivity(self, message):
        common.set_error_message(message)
        self.context.add_last_loaded_form_url_to_session(MosaicSimulatorURLs.SET_CONNECTIVITY_URL)
        return self._connectivity_rendering_rules(self._prepare_connectivity_form()).to_dict()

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
