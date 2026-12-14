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

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.adapters.forms.mosaic_monitor_forms import get_mosaic_subnetwork_monitor_to_form_dict
from tvb.adapters.forms.monitor_forms import get_monitor_to_ui_name_dict, get_ui_name_to_monitor_dict
from tvb.adapters.forms.simulator_fragments import SimulatorFinalFragment
from tvb.basic.neotraits.api import Attr, List
from tvb.core.adapters.abcadapter import ABCAdapterForm
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel
from tvb.core.neotraits.forms import FloatField, MultiSelectField, StrField, TraitDataTypeSelectField


class MosaicConnectivityFragment(ABCAdapterForm):

    def __init__(self):
        super(MosaicConnectivityFragment, self).__init__()
        self.connectivity = TraitDataTypeSelectField(MosaicSimulatorAdapterModel.connectivity,
                                                     name=self.get_input_name(),
                                                     conditions=self.get_filters())
        self.ordered_fields = (self.connectivity,)

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel

    @staticmethod
    def get_input_name():
        return 'connectivity'

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_required_datatype():
        return ConnectivityIndex


class MosaicSubnetworksFragment(ABCAdapterForm):
    """
    The Subnetwork grouping step has no traited fields, the Connectivity regions are assigned to Subnetworks
    through a dedicated interactive component. This form only keeps the step inside the Mosaic Simulator wizard.
    """

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel


class MosaicSubnetworkDynamicsFragment(ABCAdapterForm):
    """
    The wizard step under which each Subnetwork's Model and Integrator are configured. It has no field
    of its own: it carries the Subnetwork tabs, and the editor of the selected Subnetwork opens under it.

    The integration step size is edited on each Subnetwork's Integrator, and whatever is entered there
    becomes the step size of every Subnetwork: tvb.simulator.mosaic.Simulator refuses a NetworkSet whose
    Subnetworks disagree on dt, so there is only ever one, MosaicSimulatorAdapterModel.dt.
    """

    def __init__(self):
        super(MosaicSubnetworkDynamicsFragment, self).__init__()
        self.ordered_fields = ()

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel


class MosaicMonitorsFragment(ABCAdapterForm):
    """
    The wizard step saying what the simulation records.

    Two kinds of Monitors are chosen here. The global ones: tvb.simulator.mosaic.Simulator observes every
    Subnetwork at once and hands one array to each of them, so there is one list of them for the whole
    configuration. And, optionally, each Subnetwork's own: tvb.simulator.mosaic.Subnetwork.add_monitor
    wraps them in a Recorder observing that Subnetwork alone, which records them apart from the global
    ones. How long the simulation runs is asked on the closing step, with its name.
    """

    # The Mosaic Simulator has no surface, so the Monitors are the ones the classic Cockpit offers for a
    # region simulation. That leaves out BOLD Region ROI, which is a surface only Monitor.
    IS_SURFACE_SIMULATION = False

    SUBNETWORK_FIELD_PREFIX = 'monitors_'

    def __init__(self, subnetworks=()):
        """
        :param subnetworks: the saved Subnetworks, one selector each for the Monitors recording it alone
        """
        super(MosaicMonitorsFragment, self).__init__()
        self.monitor_choices = get_ui_name_to_monitor_dict(self.IS_SURFACE_SIMULATION)
        self.monitors = MultiSelectField(
            List(of=str, label='Monitors of the whole network', choices=tuple(self.monitor_choices.keys()),
                 doc='Monitors observing every Subnetwork at once, each recording a single array over all '
                     'of them.'),
            name='monitors')

        # the same names the global selector uses, restricted to what a single Subnetwork can record with
        subnetwork_classes = get_mosaic_subnetwork_monitor_to_form_dict()
        self.subnetwork_monitor_choices = {name: monitor_class
                                           for name, monitor_class in self.monitor_choices.items()
                                           if monitor_class in subnetwork_classes}
        self.subnetworks = list(subnetworks or [])
        self.subnetwork_monitors = {}
        for subnetwork in self.subnetworks:
            field = MultiSelectField(
                List(of=str, label='Monitors of {}'.format(subnetwork.name),
                     choices=tuple(self.subnetwork_monitor_choices.keys()),
                     doc='Monitors recording this Subnetwork alone, each from the Model variables chosen '
                         'on its own step. Optional: they are recorded apart from the global Monitors.'),
                name=self.subnetwork_field_name(subnetwork))
            # a List trait is always required, and choosing nothing here is what keeps a Subnetwork out
            field.required = False
            self.subnetwork_monitors[subnetwork.id] = field
            # an attribute, so that Form.fields - which fill_from_post walks - finds it
            setattr(self, field.name, field)

        self.ordered_fields = (self.monitors,) + tuple(self.subnetwork_monitors[subnetwork.id]
                                                        for subnetwork in self.subnetworks)

    @classmethod
    def subnetwork_field_name(cls, subnetwork):
        # the identifier rather than the name: it is generated, so it is safe in a field name, and it
        # stays the same across a renaming
        return cls.SUBNETWORK_FIELD_PREFIX + subnetwork.id

    def fill_from_trait(self, trait):
        # type: (MosaicSimulatorAdapterModel) -> None
        super(MosaicMonitorsFragment, self).fill_from_trait(trait)
        names = get_monitor_to_ui_name_dict(self.IS_SURFACE_SIMULATION)
        self.monitors.data = [names[type(monitor)] for monitor in trait.monitors or []
                              if type(monitor) in names]
        for subnetwork in self.subnetworks:
            self.subnetwork_monitors[subnetwork.id].data = [
                names[type(monitor)] for monitor in subnetwork.monitors or [] if type(monitor) in names]

    def monitors_from_post(self, configured_monitors=()):
        """
        :param configured_monitors: the Monitors configured so far. A Monitor chosen again keeps how it
               was configured, so stepping back past this step and on again does not reset it - unlike
               the classic Cockpit, which builds every Monitor anew.
        :return: one Monitor view model per chosen name, in the order they were chosen. The ad hoc List
                 the selector is built on carries no field_name, so fill_trait skips it and the Monitors
                 are built here instead - the same split the classic Cockpit makes.
        """
        return self._chosen_monitors(self.monitors, self.monitor_choices, configured_monitors)

    def subnetwork_monitors_from_post(self, subnetwork):
        """
        :return: the Monitors chosen for the given Subnetwork alone, keeping the ones it already had the
                 same way ``monitors_from_post`` does; none when nothing was chosen for it
        """
        field = self.subnetwork_monitors.get(subnetwork.id)
        if field is None:
            return list(subnetwork.monitors or [])
        return self._chosen_monitors(field, self.subnetwork_monitor_choices, subnetwork.monitors)

    @staticmethod
    def _chosen_monitors(field, choices, configured_monitors):
        configured = {type(monitor): monitor for monitor in configured_monitors or []}
        monitor_classes = [choices[name] for name in field.value or [] if name in choices]
        return [configured.get(monitor_class) or monitor_class() for monitor_class in monitor_classes]

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel


class MosaicLaunchFragment(ABCAdapterForm):
    """
    The closing step of the Mosaic Simulator: how long the simulation runs and what it is called, next
    to the Launch button - the last things asked, the way the classic Cockpit asks them.

    The name is validated by the classic Cockpit's own rule, so that a Mosaic simulation cannot be named
    something the burst history could not show.
    """

    def __init__(self, default_simulation_name="simulation_1"):
        super(MosaicLaunchFragment, self).__init__()
        self.simulation_length = FloatField(MosaicSimulatorAdapterModel.simulation_length)
        self.simulation_name = StrField(
            Attr(str, doc='Name for the current Mosaic simulation', default=default_simulation_name,
                 label='Simulation name'),
            name='input_simulation_name_id')
        self.ordered_fields = (self.simulation_length, self.simulation_name)

    def fill_from_post(self, form_data):
        super(MosaicLaunchFragment, self).fill_from_post(form_data)
        validation_result = SimulatorFinalFragment.is_burst_name_ok(self.simulation_name.value)
        if validation_result is not True:
            raise ValueError(validation_result)

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel
