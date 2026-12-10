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

import json
import os
from unittest.mock import patch
from uuid import UUID, uuid4

import cherrypy
from cherrypy.lib.sessions import RamSession

from tvb.adapters.datatypes.db.mosaic_network import MosaicNetworkIndex
from tvb.adapters.datatypes.db.time_series import TimeSeriesRegionIndex
from tvb.adapters.forms.mosaic_simulator_fragments import MosaicModelsFragment
from tvb.basic.profile import TvbProfile
from tvb.core.adapters.abcadapter import ABCAdapter
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel, SimulatorAdapterModel
from tvb.core.entities.model.model_burst import BurstConfiguration
from tvb.core.entities.model.model_operation import STATUS_FINISHED
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.services.burst_service import BurstService
from tvb.core.services.operation_service import OperationService
from tvb.interfaces.web.controllers.common import KEY_PROJECT, KEY_USER
from tvb.interfaces.web.controllers.simulator.mosaic_simulator_controller import MosaicSimulatorController, \
    MosaicSimulatorURLs
from tvb.interfaces.web.controllers.simulator.simulator_controller import SimulatorController
from tvb.tests.framework.core.factory import TestFactory
from tvb.tests.framework.interfaces.web.controllers.base_controller_test import BaseTransactionalControllerTest


class TestMosaicSimulatorController(BaseTransactionalControllerTest):

    def transactional_setup_method(self):
        self.mosaic_controller = MosaicSimulatorController()
        self.simulator_controller = SimulatorController()
        self.test_user = TestFactory.create_user('MosaicSimulatorController_User')
        self.test_project = TestFactory.create_project(self.test_user, "MosaicSimulatorController_Project")
        self.connectivity = TestFactory.import_zip_connectivity(self.test_user, self.test_project)

        self.session_stored_mosaic_simulator = MosaicSimulatorAdapterModel()
        self.session_stored_mosaic_simulator.connectivity = UUID(self.connectivity.gid)

        self.sess_mock = RamSession()
        self.sess_mock[KEY_USER] = self.test_user
        self.sess_mock[KEY_PROJECT] = self.test_project

    def _configured_mosaic_simulator(self):
        """
        Put a Mosaic Simulator configuration with the imported Connectivity in session and open the
        Subnetworks wizard step for it.
        """
        self.mosaic_controller.context.set_mosaic_simulator(self.session_stored_mosaic_simulator)
        return self.mosaic_controller.set_subnetworks()

    def _saved_subnetworks(self):
        """The grouping stored on the Mosaic Simulator configuration, as the wizard step lists it."""
        return self.mosaic_controller.context.mosaic_simulator.subnetworks

    def _draft_subnetworks(self):
        """The grouping currently being edited on the board in the third column."""
        return self.mosaic_controller.context.subnetworks_draft

    @staticmethod
    def _names(subnetworks):
        return [subnetwork.name for subnetwork in subnetworks]

    @staticmethod
    def _assert_valid_partition(subnetworks, number_of_regions):
        """
        Every Connectivity node must show up in exactly one Subnetwork, with its original index.
        Accepts both the view models and their JSON ready form.
        """
        assigned = []
        for subnetwork in subnetworks:
            node_indices = subnetwork['node_indices'] if isinstance(subnetwork, dict) else subnetwork.node_indices
            assigned.extend(node_indices)

        assert sorted(assigned) == list(range(number_of_regions))
        assert len(assigned) == len(set(assigned))

    def test_index(self):
        cherrypy.request.method = "GET"

        with patch('cherrypy.session', self.sess_mock, create=True), \
                patch('tvb.interfaces.web.controllers.decorators.TvbProfile.is_first_run', return_value=False):
            result_dict = self.mosaic_controller.index()

        assert result_dict['mainContent'] == 'burst/main_mosaic_simulator'
        assert result_dict['subsection_name'] == 'mosaic'
        assert result_dict['renderer'].form_action_url == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
        assert result_dict['renderer'].fragment_title == "Connectivity"
        assert result_dict['burst_list'] == []
        assert result_dict['last_form_url'] == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
        assert not result_dict['errors']

    def _index(self):
        cherrypy.request.method = "GET"
        with patch('cherrypy.session', self.sess_mock, create=True), \
                patch('tvb.interfaces.web.controllers.decorators.TvbProfile.is_first_run', return_value=False):
            return self.mosaic_controller.index()

    def test_index_after_reload_points_at_the_step_being_configured(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()

        result_dict = self._index()

        # the page renders the first step, the client then brings back the rest up to this one
        assert result_dict['renderer'].form_action_url == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
        assert result_dict['last_form_url'] == MosaicSimulatorURLs.SET_SUBNETWORKS_URL

    def test_stepping_back_is_remembered_for_the_next_reload(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.set_fragment_url(url=MosaicSimulatorURLs.SET_CONNECTIVITY_URL)

        assert self._index()['last_form_url'] == MosaicSimulatorURLs.SET_CONNECTIVITY_URL

    def test_set_fragment_url_ignores_unknown_steps(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.set_fragment_url(url="/burst/set_model")
            self.mosaic_controller.set_fragment_url()

        assert self._index()['last_form_url'] == MosaicSimulatorURLs.SET_SUBNETWORKS_URL

    def test_index_falls_back_to_first_step_for_an_unknown_last_step(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.add_last_loaded_form_url_to_session("/burst/mosaic/removed_step")

        assert self._index()['last_form_url'] == MosaicSimulatorURLs.SET_CONNECTIVITY_URL

    def test_connectivity_step_configures_nothing_in_the_third_column(self):
        cherrypy.request.method = "GET"

        with patch('cherrypy.session', self.sess_mock, create=True):
            rendering_rules = self.mosaic_controller.set_connectivity()

        # nothing declared here is what empties the third column when stepping back to this step
        assert rendering_rules['renderer'].context_form_url is None

    def test_set_connectivity(self):
        cherrypy.request.method = "POST"
        self.sess_mock['connectivity'] = self.connectivity.gid

        with patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.set_mosaic_simulator(self.session_stored_mosaic_simulator)
            rendering_rules = self.mosaic_controller.set_connectivity(**self.sess_mock._data)
            mosaic_simulator = self.mosaic_controller.context.mosaic_simulator

        assert mosaic_simulator.connectivity.hex == self.connectivity.gid
        assert rendering_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_SUBNETWORKS_URL
        assert rendering_rules['renderer'].previous_form_action_url == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
        assert rendering_rules['renderer'].is_subnetworks_summary_fragment

    def test_set_connectivity_missing_value_stays_on_connectivity_fragment(self):
        cherrypy.request.method = "POST"

        with patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.set_mosaic_simulator(MosaicSimulatorAdapterModel())
            rendering_rules = self.mosaic_controller.set_connectivity()

        renderer = rendering_rules['renderer']
        assert renderer.form_action_url == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
        assert renderer.is_first_fragment
        assert renderer.form.connectivity.errors

    def test_set_subnetworks_creates_one_subnetwork_with_all_regions(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            rendering_rules = self._configured_mosaic_simulator()
            saved = self._saved_subnetworks()

        renderer = rendering_rules['renderer']
        assert renderer.is_subnetworks_summary_fragment
        assert renderer.form_action_url == MosaicSimulatorURLs.SET_SUBNETWORKS_URL
        assert len(renderer.region_labels) == self.connectivity.number_of_regions

        assert len(saved) == 1
        assert saved[0].name == 'Subnetwork A'
        assert list(saved[0].node_indices) == list(range(self.connectivity.number_of_regions))
        self._assert_valid_partition(saved, self.connectivity.number_of_regions)

    def test_subnetworks_step_configures_the_board_in_the_third_column(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            rendering_rules = self._configured_mosaic_simulator()

        renderer = rendering_rules['renderer']
        # this is what makes the third column show the grouping board for this step
        assert renderer.context_form_url == MosaicSimulatorURLs.CONFIGURE_SUBNETWORKS_URL
        assert renderer.context_title == "Subnetworks"
        assert renderer.include_previous_button
        assert renderer.previous_button_label == 'Previous'
        assert renderer.next_button_enabled
        # nothing was edited yet, so the board holds exactly what the step lists
        assert not renderer.is_modified

    def test_configure_subnetworks_renders_the_board_for_the_current_grouping(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            rendering_rules = self.mosaic_controller.configure_subnetworks()

        renderer = rendering_rules['renderer']
        assert renderer.load_error is None
        assert len(renderer.region_labels) == self.connectivity.number_of_regions
        assert self._names(renderer.subnetworks) == ['Subnetwork A']
        assert not renderer.is_modified

        rendered_state = json.loads(renderer.subnetworks_json)
        assert rendered_state['is_modified'] is False
        self._assert_valid_partition(rendered_state['subnetworks'], self.connectivity.number_of_regions)

    def test_configure_subnetworks_without_connectivity_reports_the_reason(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.set_mosaic_simulator(MosaicSimulatorAdapterModel())
            rendering_rules = self.mosaic_controller.configure_subnetworks()

        # the third column says why it can not configure anything, the wizard is left alone
        assert rendering_rules['renderer'].load_error
        assert rendering_rules['renderer'].subnetworks is None

    def test_the_rendered_step_points_the_third_column_at_the_board(self):
        """
        What actually goes on the wire: the wizard step carries the attribute mosaic_simulator.js reads
        to fill the third column, and that url answers with the board. Rendering is normally off during
        tests, so a broken template would otherwise only show up in the browser.
        """
        cherrypy.request.method = "GET"
        with patch.object(TvbProfile.current.web, 'RENDER_HTML', True), \
                patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.set_mosaic_simulator(self.session_stored_mosaic_simulator)
            step_html = self.mosaic_controller.set_subnetworks()
            board_html = self.mosaic_controller.configure_subnetworks()

        assert 'data-mosaic-context-url="{}"'.format(
            MosaicSimulatorURLs.CONFIGURE_SUBNETWORKS_URL) in step_html
        assert 'data-mosaic-context-title="Subnetworks"' in step_html
        # the removed page and the action that used to open it must not come back
        assert 'Configure Subnetworks</button>' not in step_html

        assert 'id="mosaic-subnetworks-board"' in board_html
        assert 'MOSAIC_SUBNETWORKS.init(' in board_html
        assert 'mosaicSaveSubnetworks()' in board_html

    def test_connectivity_step_declares_no_third_column_configuration_when_rendered(self):
        cherrypy.request.method = "GET"
        with patch.object(TvbProfile.current.web, 'RENDER_HTML', True), \
                patch('cherrypy.session', self.sess_mock, create=True):
            step_html = self.mosaic_controller.set_connectivity()

        # an empty url is what makes mosaic_simulator.js clear the third column on this step
        assert 'data-mosaic-context-url=""' in step_html

    def test_set_subnetworks_without_connectivity_returns_to_first_fragment(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.set_mosaic_simulator(MosaicSimulatorAdapterModel())
            rendering_rules = self.mosaic_controller.set_subnetworks()

        assert rendering_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
        assert rendering_rules['renderer'].is_first_fragment

    def _select_unavailable_connectivity(self):
        """Keep in session a Connectivity GID which is no longer found in the database."""
        mosaic_simulator = MosaicSimulatorAdapterModel()
        mosaic_simulator.connectivity = uuid4()
        self.mosaic_controller.context.set_mosaic_simulator(mosaic_simulator)

    def test_unavailable_connectivity_returns_to_first_fragment(self):
        cherrypy.request.method = "GET"

        with patch('cherrypy.session', self.sess_mock, create=True):
            self._select_unavailable_connectivity()
            subnetworks_step = self.mosaic_controller.set_subnetworks()
            saved_step = self.mosaic_controller.save_subnetworks()
            board = self.mosaic_controller.configure_subnetworks()
            state = json.loads(self.mosaic_controller.add_subnetwork())

        for rendering_rules in (subnetworks_step, saved_step):
            assert rendering_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
            assert rendering_rules['renderer'].is_first_fragment
        assert board['renderer'].load_error
        assert board['renderer'].subnetworks is None
        assert state['status'] == 'error'
        assert state['subnetworks'] == []

    def test_connectivity_without_data_file_returns_to_first_fragment(self):
        cherrypy.request.method = "GET"
        os.remove(h5.path_for_stored_index(self.connectivity))

        with patch('cherrypy.session', self.sess_mock, create=True):
            rendering_rules = self._configured_mosaic_simulator()
            state = json.loads(self.mosaic_controller.add_subnetwork())

        assert rendering_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_CONNECTIVITY_URL
        assert rendering_rules['renderer'].is_first_fragment
        assert state['status'] == 'error'

    # ---------------------------------------------------------------- editing the board

    def test_editing_the_board_leaves_the_saved_configuration_alone(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            result = json.loads(self.mosaic_controller.move_regions(subnetwork_index='1',
                                                                     node_indices=json.dumps([1, 3])))
            rendering_rules = self.mosaic_controller.set_subnetworks()
            saved, draft = self._saved_subnetworks(), self._draft_subnetworks()

        # the board holds the new grouping...
        assert result['status'] == 'ok'
        assert result['is_modified'] is True
        assert result['subnetworks'][1]['node_indices'] == [1, 3]
        assert self._names(draft) == ['Subnetwork A', 'Subnetwork B']

        # ...while the wizard step still lists the saved one
        assert self._names(saved) == ['Subnetwork A']
        assert list(saved[0].node_indices) == list(range(self.connectivity.number_of_regions))
        assert [row['name'] for row in rendering_rules['renderer'].subnetwork_rows] == ['Subnetwork A']
        assert rendering_rules['renderer'].is_modified

    def test_save_updates_the_summary_with_the_grouping_from_the_board(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([1, 3]))
            rendering_rules = self.mosaic_controller.save_subnetworks()
            saved = self._saved_subnetworks()

        renderer = rendering_rules['renderer']
        assert renderer.form_action_url == MosaicSimulatorURLs.SET_SUBNETWORKS_URL
        assert renderer.is_subnetworks_summary_fragment
        # saving is what makes the board and the summary agree again
        assert not renderer.is_modified

        rows = renderer.subnetwork_rows
        assert [row['name'] for row in rows] == ['Subnetwork A', 'Subnetwork B']
        assert rows[0]['count'] == self.connectivity.number_of_regions - 2
        assert rows[1]['count'] == 2
        # the rows keep the original Connectivity indices next to the labels
        assert [region['index'] for region in rows[1]['regions']] == [1, 3]
        assert all(region['label'] for region in rows[1]['regions'])
        assert 1 not in [region['index'] for region in rows[0]['regions']]

        assert list(saved[1].node_indices) == [1, 3]
        self._assert_valid_partition(saved, self.connectivity.number_of_regions)

    def test_the_board_keeps_empty_subnetworks_and_saving_discards_them(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            # two extra Subnetworks, only one of which is ever filled
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([1, 3]))

            board = self.mosaic_controller.configure_subnetworks()
            rendering_rules = self.mosaic_controller.save_subnetworks()
            saved, draft = self._saved_subnetworks(), self._draft_subnetworks()

        # on the board an empty Subnetwork must survive, it is the drop target being prepared
        assert self._names(board['renderer'].subnetworks) == ['Subnetwork A', 'Subnetwork B', 'Subnetwork C']
        assert list(board['renderer'].subnetworks[2].node_indices) == []

        # saving is where the ones left empty are dropped, from the configuration and from the board
        assert [row['name'] for row in rendering_rules['renderer'].subnetwork_rows] == ['Subnetwork A',
                                                                                        'Subnetwork B']
        assert self._names(saved) == ['Subnetwork A', 'Subnetwork B']
        assert self._names(draft) == ['Subnetwork A', 'Subnetwork B']
        self._assert_valid_partition(saved, self.connectivity.number_of_regions)

    def test_an_empty_subnetwork_alone_is_not_reported_as_an_unsaved_change(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            result = json.loads(self.mosaic_controller.add_subnetwork())

        # saving would discard it again, so there is nothing pending to save yet
        assert result['status'] == 'ok'
        assert result['is_modified'] is False

    def test_a_single_empty_subnetwork_is_never_discarded(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.set_mosaic_simulator(self.session_stored_mosaic_simulator)
            rendering_rules = self.mosaic_controller.set_subnetworks()

        # the default configuration holds every region, so nothing is dropped and one always remains
        assert len(rendering_rules['renderer'].subnetwork_rows) == 1

    def test_save_without_connectivity_returns_to_first_fragment(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self.mosaic_controller.context.set_mosaic_simulator(MosaicSimulatorAdapterModel())
            rendering_rules = self.mosaic_controller.save_subnetworks()

        assert rendering_rules['renderer'].is_first_fragment

    def test_add_subnetwork(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            result = json.loads(self.mosaic_controller.add_subnetwork())

        assert result['status'] == 'ok'
        assert [subnetwork['name'] for subnetwork in result['subnetworks']] == ['Subnetwork A', 'Subnetwork B']
        assert result['subnetworks'][1]['node_indices'] == []
        self._assert_valid_partition(result['subnetworks'], self.connectivity.number_of_regions)

    def test_rename_subnetwork(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            result = json.loads(self.mosaic_controller.rename_subnetwork(subnetwork_index='0', name=' Cortex '))
            saved_before, draft = self._saved_subnetworks(), self._draft_subnetworks()

            self.mosaic_controller.save_subnetworks()
            saved_after = self._saved_subnetworks()

        assert result['status'] == 'ok'
        assert result['subnetworks'][0]['name'] == 'Cortex'
        assert draft[0].name == 'Cortex'
        # renaming on the board does not reach the configuration before it is saved
        assert saved_before[0].name == 'Subnetwork A'
        assert saved_after[0].name == 'Cortex'

    def test_rename_subnetwork_rejects_empty_and_duplicated_names(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()

            empty_name = json.loads(self.mosaic_controller.rename_subnetwork(subnetwork_index='1', name='  '))
            duplicated = json.loads(
                self.mosaic_controller.rename_subnetwork(subnetwork_index='1', name='Subnetwork A'))
            missing_subnetwork = json.loads(
                self.mosaic_controller.rename_subnetwork(subnetwork_index='7', name='Whatever'))

        assert empty_name['status'] == 'error'
        assert duplicated['status'] == 'error'
        assert missing_subnetwork['status'] == 'error'
        assert [subnetwork['name'] for subnetwork in duplicated['subnetworks']] == ['Subnetwork A', 'Subnetwork B']

    def test_move_regions_keeps_original_connectivity_indices(self):
        moved = [1, 3, 4]

        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            result = json.loads(self.mosaic_controller.move_regions(subnetwork_index='1',
                                                                     node_indices=json.dumps(moved)))
            draft = self._draft_subnetworks()

            self.mosaic_controller.save_subnetworks()
            saved = self._saved_subnetworks()

        assert result['status'] == 'ok'
        assert result['subnetworks'][1]['node_indices'] == moved
        for node_index in moved:
            assert node_index not in result['subnetworks'][0]['node_indices']
        self._assert_valid_partition(result['subnetworks'], self.connectivity.number_of_regions)

        # the same grouping is on the board and, after saving, in the configuration, both still using
        # the original Connectivity indices
        assert list(draft[1].node_indices) == moved
        assert list(saved[1].node_indices) == moved

    def test_move_regions_back_leaves_no_region_unassigned(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([0, 2]))
            result = json.loads(self.mosaic_controller.move_regions(subnetwork_index='0',
                                                                     node_indices=json.dumps([2])))

        assert result['status'] == 'ok'
        assert result['subnetworks'][1]['node_indices'] == [0]
        assert 2 in result['subnetworks'][0]['node_indices']
        self._assert_valid_partition(result['subnetworks'], self.connectivity.number_of_regions)

    def test_move_regions_rejects_invalid_input(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()

            no_selection = json.loads(self.mosaic_controller.move_regions(subnetwork_index='1',
                                                                          node_indices=json.dumps([])))
            unknown_node = json.loads(self.mosaic_controller.move_regions(
                subnetwork_index='1', node_indices=json.dumps([self.connectivity.number_of_regions])))
            unknown_subnetwork = json.loads(self.mosaic_controller.move_regions(subnetwork_index='5',
                                                                                node_indices=json.dumps([0])))

        for result in (no_selection, unknown_node, unknown_subnetwork):
            assert result['status'] == 'error'
            self._assert_valid_partition(result['subnetworks'], self.connectivity.number_of_regions)

    def test_remove_subnetwork_reassigns_its_regions(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([0, 1]))
            result = json.loads(self.mosaic_controller.remove_subnetwork(subnetwork_index='1'))

        assert result['status'] == 'ok'
        assert len(result['subnetworks']) == 1
        self._assert_valid_partition(result['subnetworks'], self.connectivity.number_of_regions)

    def test_remove_last_subnetwork_is_prevented(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            result = json.loads(self.mosaic_controller.remove_subnetwork(subnetwork_index='0'))

        assert result['status'] == 'error'
        assert len(result['subnetworks']) == 1
        self._assert_valid_partition(result['subnetworks'], self.connectivity.number_of_regions)

    # ---------------------------------------------------------------- navigation

    def test_saved_subnetworks_survive_navigation_between_steps(self):
        cherrypy.request.method = "POST"
        self.sess_mock['connectivity'] = self.connectivity.gid

        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([2, 5]))
            self.mosaic_controller.save_subnetworks()

            # go back to the Connectivity step and forward again, without changing the Connectivity
            cherrypy.request.method = "GET"
            previous_rules = self.mosaic_controller.set_connectivity()
            cherrypy.request.method = "POST"
            rendering_rules = self.mosaic_controller.set_connectivity(**self.sess_mock._data)
            board = self.mosaic_controller.configure_subnetworks()
            saved = self._saved_subnetworks()

        assert previous_rules['renderer'].is_first_fragment
        assert rendering_rules['renderer'].is_subnetworks_summary_fragment
        assert len(saved) == 2
        assert list(saved[1].node_indices) == [2, 5]
        # the third column comes back showing the same grouping
        assert list(board['renderer'].subnetworks[1].node_indices) == [2, 5]
        assert not board['renderer'].is_modified

    def test_unsaved_grouping_survives_navigation_between_steps(self):
        cherrypy.request.method = "POST"
        self.sess_mock['connectivity'] = self.connectivity.gid

        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([2, 5]))

            cherrypy.request.method = "GET"
            self.mosaic_controller.set_connectivity()
            cherrypy.request.method = "POST"
            rendering_rules = self.mosaic_controller.set_connectivity(**self.sess_mock._data)
            board = self.mosaic_controller.configure_subnetworks()
            saved = self._saved_subnetworks()

        # what was never saved is still on the board, and still only on the board
        assert list(board['renderer'].subnetworks[1].node_indices) == [2, 5]
        assert board['renderer'].is_modified
        assert rendering_rules['renderer'].is_modified
        assert len(saved) == 1

    def test_subnetworks_are_reset_when_connectivity_changes(self):
        other_connectivity = TestFactory.import_zip_connectivity(self.test_user, self.test_project,
                                                                 subject='MosaicSubject')
        cherrypy.request.method = "POST"

        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([0, 2]))

            self.sess_mock['connectivity'] = other_connectivity.gid
            self.mosaic_controller.set_connectivity(**self.sess_mock._data)
            mosaic_simulator = self.mosaic_controller.context.mosaic_simulator
            draft = self._draft_subnetworks()

        assert mosaic_simulator.connectivity.hex == other_connectivity.gid
        assert len(mosaic_simulator.subnetworks) == 1
        assert list(mosaic_simulator.subnetworks[0].node_indices) == list(
            range(other_connectivity.number_of_regions))
        # the board was grouping the regions of the Connectivity that is no longer selected
        assert self._names(draft) == ['Subnetwork A']
        assert list(draft[0].node_indices) == list(range(other_connectivity.number_of_regions))

    def test_reset_drops_the_board_as_well(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([0, 2]))

            rendering_rules = self.mosaic_controller.reset_mosaic_simulator_configuration()
            draft = self._draft_subnetworks()

        assert rendering_rules['renderer'].is_first_fragment
        assert not draft

    def test_switching_project_drops_the_mosaic_configuration(self):
        other_project = TestFactory.create_project(self.test_user, "MosaicSimulatorController_Other_Project")

        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller._mark_selected(other_project)

            mosaic_simulator = self.mosaic_controller.context.mosaic_simulator
            draft = self._draft_subnetworks()
            last_loaded_fragment_url = self.mosaic_controller.context.last_loaded_fragment_url

        assert mosaic_simulator is None
        assert draft is None
        assert last_loaded_fragment_url is None

    def test_reselecting_the_same_project_keeps_the_mosaic_configuration(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller._mark_selected(self.test_project)

            saved = self._saved_subnetworks()
            draft = self._draft_subnetworks()

        assert len(saved) == 1
        assert len(draft) == 2

    def test_mosaic_history_excludes_classic_bursts_for_now(self):
        classic_burst = BurstConfiguration(self.test_project.id)
        classic_burst.name = 'classic_burst'
        dao.store_entity(classic_burst)

        with patch('cherrypy.session', self.sess_mock, create=True):
            result = self.mosaic_controller.load_mosaic_history()

        assert result['burst_list'] == []

    def test_classic_simulator_index_is_unchanged(self):
        cherrypy.request.method = "GET"

        with patch('cherrypy.session', self.sess_mock, create=True), \
                patch('tvb.interfaces.web.controllers.decorators.TvbProfile.is_first_run', return_value=False):
            result_dict = self.simulator_controller.index()

        assert result_dict['mainContent'] == 'burst/main_burst'

    def test_burst_submenu_includes_mosaic_simulator(self):
        links = [entry['link'] for entry in self.mosaic_controller.burst_submenu]
        assert any(link.endswith('/burst/mosaic') for link in links)

    def test_wizard_steps_3_to_5_and_validation(self):
        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([0, 1]))
            self.mosaic_controller.save_subnetworks()

            cherrypy.request.method = "POST"
            step3_rules = self.mosaic_controller.set_subnetworks(subnetworks_submitted='1')
            assert step3_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_MODELS_URL
            assert step3_rules['renderer'].previous_form_action_url == MosaicSimulatorURLs.SET_SUBNETWORKS_URL

            bad_models = self.mosaic_controller.set_models(
                sn_0_model_class='Generic2dOscillator',
                sn_0_model_params='not-json',
                sn_0_integrator_class='HeunDeterministic',
                sn_0_integrator_dt='0.1',
                sn_0_noise_nsig='0.0',
                sn_1_model_class='ReducedWongWangExcInh',
                sn_1_model_params='{}',
                sn_1_integrator_class='HeunDeterministic',
                sn_1_integrator_dt='0.1',
                sn_1_noise_nsig='0.0',
            )
            assert bad_models['renderer'].form_action_url == MosaicSimulatorURLs.SET_MODELS_URL
            assert bad_models['renderer'].form.sn_0_model_params.errors

            step4_rules = self.mosaic_controller.set_models(
                sn_0_model_class='Generic2dOscillator',
                sn_0_model_params='{"a": [-2.1]}',
                sn_0_integrator_class='HeunStochastic',
                sn_0_integrator_dt='0.2',
                sn_0_noise_nsig='0.005',
                sn_1_model_class='ReducedWongWangExcInh',
                sn_1_model_params='{}',
                sn_1_integrator_class='HeunDeterministic',
                sn_1_integrator_dt='0.2',
                sn_1_noise_nsig='0.0',
            )
            assert step4_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_PROJECTIONS_URL

            step5_rules = self.mosaic_controller.set_projections(
                conduction_speed='4.0',
                inter_coupling_class='Linear',
                inter_coupling_a='0.02',
                inter_scale='1.2',
                sn_0_intra_coupling_class='Sigmoidal',
                sn_0_intra_coupling_a='0.04',
                sn_0_intra_scale='1.5',
                sn_0_stimulus_amp='0.2',
                sn_0_stimulus_onset='2.0',
                sn_0_stimulus_duration='3.0',
                sn_0_stimulus_period='20.0',
                sn_1_intra_coupling_class='Linear',
                sn_1_intra_coupling_a='0.0154',
                sn_1_intra_scale='1.0',
                sn_1_stimulus_amp='0.0',
                sn_1_stimulus_onset='25.0',
                sn_1_stimulus_duration='10.0',
                sn_1_stimulus_period='100.0',
            )
            assert step5_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_MONITORS_URL
            assert step5_rules['renderer'].include_launch_button
            assert not step5_rules['renderer'].include_next_button

            saved_rules = self.mosaic_controller.set_monitors(
                monitor_kind='TemporalAverage',
                monitor_period='1.0',
                backend='python',
                rng_mode='philox',
                simulation_length='6.0',
                simulation_name='WizardMosaicRun',
            )
            assert saved_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_MONITORS_URL
            mosaic_vm = self.mosaic_controller.context.mosaic_simulator
            assert mosaic_vm.subnetworks[0].model_params == {'a': [-2.1]}
            assert mosaic_vm.subnetworks[0].stimulus_amp == 0.2
            assert mosaic_vm.conduction_speed == 4.0
            assert mosaic_vm.rng_mode == 'numpy'
            assert mosaic_vm.simulation_name == 'WizardMosaicRun'

    def test_launch_mosaic_history_and_load_burst(self):
        def _inline_launch(op_self, operation_id, send_to_cluster=False, adapter_instance=None):
            op = dao.get_operation_by_id(operation_id)
            adapter = adapter_instance or ABCAdapter.build_adapter(op.algorithm)
            op_self.initiate_prelaunch(op, adapter)
            BurstService().persist_operation_state(dao.get_operation_by_id(operation_id), STATUS_FINISHED)

        class _InlineThread:
            def __init__(self, target=None, kwargs=None):
                self._target = target
                self._kwargs = kwargs or {}

            def start(self):
                self._target(**self._kwargs)

        with patch('cherrypy.session', self.sess_mock, create=True), \
                patch('tvb.interfaces.web.controllers.simulator.mosaic_simulator_controller.threading.Thread', _InlineThread), \
                patch.object(OperationService, 'launch_operation', _inline_launch):
            self._configured_mosaic_simulator()
            self.mosaic_controller.add_subnetwork()
            self.mosaic_controller.move_regions(subnetwork_index='1', node_indices=json.dumps([0, 1]))
            self.mosaic_controller.save_subnetworks()
            cherrypy.request.method = "POST"
            launch_resp = json.loads(self.mosaic_controller.launch(
                monitor_kind='TemporalAverage',
                monitor_period='1.0',
                backend='cpp',
                rng_mode='philox',
                simulation_length='8.0',
                simulation_name='LaunchedMosaicBurst',
            ))

            assert 'id' in launch_resp
            mosaic_burst_id = launch_resp['id']

            # Create a classic simulator burst in the same project to verify filtering
            classic_algo = self.mosaic_controller.algorithm_service.get_algorithm_by_module_and_class(
                SimulatorController().cached_simulator_algorithm.module,
                SimulatorController().cached_simulator_algorithm.classname,
            )
            classic_vm = SimulatorAdapterModel()
            classic_vm.connectivity = UUID(self.connectivity.gid)
            classic_op = OperationService().prepare_operation(
                self.test_user.id, self.test_project, classic_algo, view_model=classic_vm
            )
            classic_burst = BurstConfiguration(self.test_project.id)
            classic_burst.name = 'ClassicExcludedBurst'
            classic_burst.fk_simulation = classic_op.id
            dao.store_entity(classic_burst)

            history_data = self.mosaic_controller.load_mosaic_history()
            assert [b.id for b in history_data['burst_list']] == [mosaic_burst_id]
            assert history_data['burst_list'][0].name == 'LaunchedMosaicBurst'

            net_indexes = dao.get_generic_entity(MosaicNetworkIndex, self.connectivity.gid, 'fk_connectivity_gid')
            ts_indexes = dao.get_generic_entity(TimeSeriesRegionIndex, self.connectivity.gid, 'fk_connectivity_gid')
            assert len(net_indexes) == 1
            assert len(ts_indexes) == 1

            # Reset session and load the saved Mosaic burst back from DB/H5
            self.mosaic_controller.reset_mosaic_simulator_configuration()
            assert self.mosaic_controller.context.mosaic_simulator.simulation_name == ''

            load_rules = self.mosaic_controller.load_burst(mosaic_burst_id)
            reloaded_vm = self.mosaic_controller.context.mosaic_simulator
            assert load_rules['renderer'].form_action_url == MosaicSimulatorURLs.SET_MONITORS_URL
            assert reloaded_vm.simulation_name == 'LaunchedMosaicBurst'
            assert reloaded_vm.simulation_length == 8.0
            assert len(reloaded_vm.subnetworks) == 2
            assert self.mosaic_controller.context.last_loaded_fragment_url == MosaicSimulatorURLs.SET_MONITORS_URL

    def test_load_burst_project_isolation_launch_copy_and_fragment_xss(self):
        from tvb.core.entities.file.simulator.view_model import MosaicSubnetworkViewModel

        other_project = TestFactory.create_project(self.test_user, "MosaicCtrl_OtherProject")
        other_burst = BurstConfiguration(other_project.id)
        other_burst.name = "ForeignBurst"
        other_burst.fk_simulation = 1
        other_burst.simulator_gid = uuid4().hex
        other_burst = dao.store_entity(other_burst)

        with patch('cherrypy.session', self.sess_mock, create=True):
            self._configured_mosaic_simulator()
            self.mosaic_controller.context.mosaic_simulator.simulation_name = "LocalKeep"
            self.mosaic_controller.context.set_mosaic_simulator(
                self.mosaic_controller.context.mosaic_simulator
            )

            # Cross-project load_burst must be rejected without clobbering local session (and accepts cache-buster _)
            bad_rules = self.mosaic_controller.load_burst(other_burst.id, _="1700000002")
            assert bad_rules['renderer'].load_error
            assert "Could not load Mosaic burst" in bad_rules['renderer'].load_error
            assert self.mosaic_controller.context.mosaic_simulator.simulation_name == "LocalKeep"

            # Consecutive launches deepcopy session ViewModel with distinct GIDs
            launched_vms = []

            class _NoopThread:
                def __init__(self, target=None, kwargs=None):
                    launched_vms.append(kwargs['simulator'])

                def start(self):
                    return None

            with patch(
                'tvb.interfaces.web.controllers.simulator.mosaic_simulator_controller.threading.Thread',
                _NoopThread,
            ):
                cherrypy.request.method = "POST"
                r1 = json.loads(
                    self.mosaic_controller.launch(
                        monitor_kind='TemporalAverage',
                        monitor_period='1.0',
                        simulation_length='4.0',
                        backend='python',
                        rng_mode='numpy',
                    )
                )
                r2 = json.loads(
                    self.mosaic_controller.launch(
                        monitor_kind='TemporalAverage',
                        monitor_period='1.0',
                        simulation_length='6.0',
                        backend='python',
                        rng_mode='numpy',
                    )
                )
                assert 'id' in r1 and 'id' in r2
                assert len(launched_vms) == 2
                assert launched_vms[0].gid != launched_vms[1].gid
                assert launched_vms[0].simulation_length == 4.0
                assert launched_vms[1].simulation_length == 6.0

        # XSS payload in subnetwork name is escaped in doc tooltip
        frag = MosaicModelsFragment(
            subnetworks=[MosaicSubnetworkViewModel(name='X<script>alert(1)</script>', node_indices=[0, 1])]
        )
        assert '<script>' not in frag.sn_0_model_class.doc
        assert '&lt;script&gt;' in frag.sn_0_model_class.doc
