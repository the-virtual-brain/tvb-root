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

from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel
from tvb.interfaces.web.controllers import common


class MosaicSimulatorContext(object):
    KEY_MOSAIC_SIMULATOR_CONFIG = 'mosaic_simulator_configuration'
    KEY_LAST_LOADED_FORM_URL = 'mosaic_simulator_last_loaded_form_url'
    # The grouping being edited in the contextual configuration column. It is kept apart from the
    # Mosaic Simulator configuration so that the wizard keeps showing the last saved grouping until
    # the user explicitly saves the one on the board.
    KEY_SUBNETWORKS_DRAFT = 'mosaic_simulator_subnetworks_draft'
    # The Model/Integrator configuration being edited, keyed by Subnetwork identifier. Held apart from
    # the Mosaic Simulator configuration for the same reason the grouping draft is: the wizard step keeps
    # summarising the saved dynamics until the user explicitly saves the ones being edited.
    KEY_DYNAMICS_DRAFT = 'mosaic_simulator_dynamics_draft'
    # Identifier of the Subnetwork whose dynamics the contextual column is currently configuring
    KEY_SELECTED_SUBNETWORK = 'mosaic_simulator_selected_subnetwork'
    # Which saved Dynamic is placed on which region, per Subnetwork, for the Region Model panel. Kept
    # next to the dynamics draft rather than derived from the Model, since the parameter arrays alone
    # cannot say which Dynamic produced them.
    KEY_REGION_MODEL = 'mosaic_simulator_region_model'
    # The Projection the contextual column is editing, by its ordered pair of Subnetwork identifiers
    KEY_SELECTED_PROJECTION = 'mosaic_simulator_selected_projection'
    # The last Projection of each kind opened, which the Intra and Inter tabs point at while the other
    # kind is selected
    KEY_LAST_PROJECTION_BY_KIND = 'mosaic_simulator_last_projection_by_kind'
    # The Subnetwork Monitors that lost a variable they recorded when their Subnetwork's Model was saved,
    # by Monitor gid: what they lost and what they record now. Kept until that Monitor's section is
    # submitted again, so the change is still reported there and on its tab after the save's own message.
    # A Monitor chosen anew has another gid, so a stale entry never reaches it.
    KEY_MONITOR_VARIABLES_DROPPED = 'mosaic_simulator_monitor_variables_dropped'
    # The simulation length raised for a newly chosen BOLD Monitor, so that the closing step can say so
    # while the length is still that one
    KEY_LENGTH_RAISED_FOR_BOLD = 'mosaic_simulator_length_raised_for_bold'
    # The tab the Monitors editor shows: an empty string for the global Monitors, a Subnetwork identifier
    # for that Subnetwork's own
    KEY_SELECTED_MONITOR_SCOPE = 'mosaic_simulator_selected_monitor_scope'

    @property
    def project(self):
        return common.get_current_project()

    @property
    def logged_user(self):
        return common.get_logged_user()

    @property
    def mosaic_simulator(self):
        return common.get_from_session(self.KEY_MOSAIC_SIMULATOR_CONFIG)

    @property
    def last_loaded_fragment_url(self):
        return common.get_from_session(self.KEY_LAST_LOADED_FORM_URL)

    @property
    def subnetworks_draft(self):
        return common.get_from_session(self.KEY_SUBNETWORKS_DRAFT)

    @property
    def dynamics_draft(self):
        return common.get_from_session(self.KEY_DYNAMICS_DRAFT)

    @property
    def selected_subnetwork(self):
        return common.get_from_session(self.KEY_SELECTED_SUBNETWORK)

    @property
    def region_model(self):
        return common.get_from_session(self.KEY_REGION_MODEL)

    @property
    def selected_projection(self):
        return common.get_from_session(self.KEY_SELECTED_PROJECTION)

    @property
    def last_projection_by_kind(self):
        return common.get_from_session(self.KEY_LAST_PROJECTION_BY_KIND) or {}

    @property
    def monitor_variables_dropped(self):
        return common.get_from_session(self.KEY_MONITOR_VARIABLES_DROPPED) or {}

    @staticmethod
    def set_monitor_variables_dropped(dropped_by_gid):
        common.add2session(MosaicSimulatorContext.KEY_MONITOR_VARIABLES_DROPPED, dropped_by_gid)

    @property
    def selected_monitor_scope(self):
        return common.get_from_session(self.KEY_SELECTED_MONITOR_SCOPE)

    @staticmethod
    def set_selected_monitor_scope(scope):
        common.add2session(MosaicSimulatorContext.KEY_SELECTED_MONITOR_SCOPE, scope)

    @property
    def length_raised_for_bold(self):
        return common.get_from_session(self.KEY_LENGTH_RAISED_FOR_BOLD)

    @staticmethod
    def set_length_raised_for_bold(simulation_length):
        common.add2session(MosaicSimulatorContext.KEY_LENGTH_RAISED_FOR_BOLD, simulation_length)

    @staticmethod
    def set_last_projection_by_kind(last_by_kind):
        common.add2session(MosaicSimulatorContext.KEY_LAST_PROJECTION_BY_KIND, last_by_kind)

    def set_mosaic_simulator(self, mosaic_simulator=None):
        if not mosaic_simulator and not self.mosaic_simulator:
            mosaic_simulator = MosaicSimulatorAdapterModel()
        if mosaic_simulator:
            common.add2session(self.KEY_MOSAIC_SIMULATOR_CONFIG, mosaic_simulator)

    @staticmethod
    def set_subnetworks_draft(subnetworks):
        common.add2session(MosaicSimulatorContext.KEY_SUBNETWORKS_DRAFT, subnetworks)

    @staticmethod
    def clear_subnetworks_draft():
        common.remove_from_session(MosaicSimulatorContext.KEY_SUBNETWORKS_DRAFT)

    @staticmethod
    def set_dynamics_draft(dynamics_by_id):
        common.add2session(MosaicSimulatorContext.KEY_DYNAMICS_DRAFT, dynamics_by_id)

    @staticmethod
    def set_region_model(region_model):
        common.add2session(MosaicSimulatorContext.KEY_REGION_MODEL, region_model)

    @staticmethod
    def clear_dynamics_draft():
        common.remove_from_session(MosaicSimulatorContext.KEY_DYNAMICS_DRAFT)
        common.remove_from_session(MosaicSimulatorContext.KEY_SELECTED_SUBNETWORK)
        common.remove_from_session(MosaicSimulatorContext.KEY_REGION_MODEL)

    @staticmethod
    def set_selected_subnetwork(subnetwork_id):
        common.add2session(MosaicSimulatorContext.KEY_SELECTED_SUBNETWORK, subnetwork_id)

    @staticmethod
    def set_selected_projection(projection_key):
        common.add2session(MosaicSimulatorContext.KEY_SELECTED_PROJECTION, projection_key)

    def reset_mosaic_simulator(self):
        self.set_mosaic_simulator(MosaicSimulatorAdapterModel())
        self.clear_subnetworks_draft()
        self.clear_dynamics_draft()
        common.remove_from_session(MosaicSimulatorContext.KEY_SELECTED_PROJECTION)
        common.remove_from_session(MosaicSimulatorContext.KEY_LAST_PROJECTION_BY_KIND)
        common.remove_from_session(MosaicSimulatorContext.KEY_MONITOR_VARIABLES_DROPPED)
        common.remove_from_session(MosaicSimulatorContext.KEY_LENGTH_RAISED_FOR_BOLD)
        common.remove_from_session(MosaicSimulatorContext.KEY_SELECTED_MONITOR_SCOPE)

    @staticmethod
    def add_last_loaded_form_url_to_session(last_loaded_form_url):
        common.add2session(MosaicSimulatorContext.KEY_LAST_LOADED_FORM_URL, last_loaded_form_url)

    @staticmethod
    def clean_project_data_from_session():
        common.remove_from_session(MosaicSimulatorContext.KEY_MOSAIC_SIMULATOR_CONFIG)
        common.remove_from_session(MosaicSimulatorContext.KEY_LAST_LOADED_FORM_URL)
        common.remove_from_session(MosaicSimulatorContext.KEY_SUBNETWORKS_DRAFT)
        common.remove_from_session(MosaicSimulatorContext.KEY_DYNAMICS_DRAFT)
        common.remove_from_session(MosaicSimulatorContext.KEY_SELECTED_SUBNETWORK)
        common.remove_from_session(MosaicSimulatorContext.KEY_REGION_MODEL)
        common.remove_from_session(MosaicSimulatorContext.KEY_SELECTED_PROJECTION)
        common.remove_from_session(MosaicSimulatorContext.KEY_LAST_PROJECTION_BY_KIND)
        common.remove_from_session(MosaicSimulatorContext.KEY_MONITOR_VARIABLES_DROPPED)
        common.remove_from_session(MosaicSimulatorContext.KEY_LENGTH_RAISED_FOR_BOLD)
        common.remove_from_session(MosaicSimulatorContext.KEY_SELECTED_MONITOR_SCOPE)
