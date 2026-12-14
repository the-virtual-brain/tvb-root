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
from tvb.core.neotraits.forms import FloatField, MultiSelectField, SelectField, StrField, TraitDataTypeSelectField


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


class MosaicMonitorKindFragment(ABCAdapterForm):
    """
    The first section of the Monitors editor: whether the simulation records with the Monitors of the whole
    network or with each Subnetwork's own. The editor then offers the Monitors of that kind only.
    """

    UI_NAMES = ('The whole network', 'Each subnetwork apart')

    def __init__(self):
        super(MosaicMonitorKindFragment, self).__init__()
        self.monitor_kind = SelectField(MosaicSimulatorAdapterModel.monitor_kind, name='monitor_kind',
                                        display_none_choice=False, ui_values=self.UI_NAMES)
        self.ordered_fields = (self.monitor_kind,)

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel


class MosaicMonitorsFragment(ABCAdapterForm):
    """
    The section of the Monitors editor choosing which Monitors one of its tabs records with.

    Two kinds of Monitors are chosen, and the simulation records with one of them only. The global ones:
    tvb.simulator.mosaic.Simulator observes every Subnetwork at once and hands one array to each of them, so
    there is one list of them for the whole configuration. Or each Subnetwork's own, on a tab per Subnetwork:
    tvb.simulator.mosaic.Subnetwork.add_monitor wraps them in a Recorder observing that Subnetwork alone.
    How long the simulation runs is asked on the closing step, with its name.
    """

    # The Mosaic Simulator has no surface, so the Monitors are the ones the classic Cockpit offers for a
    # region simulation. That leaves out BOLD Region ROI, which is a surface only Monitor.
    IS_SURFACE_SIMULATION = False

    def __init__(self, subnetwork=None):
        """
        :param subnetwork: the Subnetwork whose own Monitors are chosen; None for the global ones
        """
        super(MosaicMonitorsFragment, self).__init__()
        self.subnetwork = subnetwork
        all_choices = get_ui_name_to_monitor_dict(self.IS_SURFACE_SIMULATION)
        if subnetwork is None:
            self.monitor_choices = all_choices
            trait = List(of=str, label='Monitors of the whole network', choices=tuple(all_choices.keys()),
                         doc='Monitors observing every Subnetwork at once, each recording a single array '
                             'over all of them.')
        else:
            # the same names the global selector uses, restricted to what a single Subnetwork can record with
            subnetwork_classes = get_mosaic_subnetwork_monitor_to_form_dict()
            self.monitor_choices = {name: monitor_class for name, monitor_class in all_choices.items()
                                    if monitor_class in subnetwork_classes}
            trait = List(of=str, label='Monitors of {}'.format(subnetwork.name),
                         choices=tuple(self.monitor_choices.keys()),
                         doc='Monitors recording this Subnetwork alone, each from the Model variables chosen '
                             'for it. Optional: a Subnetwork with none is not recorded.')
        self.monitors = MultiSelectField(trait, name='monitors')
        if subnetwork is not None:
            # a List trait is always required, and choosing nothing is what keeps a Subnetwork out
            self.monitors.required = False
        self.ordered_fields = (self.monitors,)

    def fill_from_trait(self, trait):
        """
        :param trait: what holds the Monitors of this tab: the Mosaic Simulator configuration for the
               global ones, the Subnetwork for its own
        """
        super(MosaicMonitorsFragment, self).fill_from_trait(trait)
        names = get_monitor_to_ui_name_dict(self.IS_SURFACE_SIMULATION)
        self.monitors.data = [names[type(monitor)] for monitor in trait.monitors or []
                              if type(monitor) in names]

    def monitors_from_post(self, configured_monitors=()):
        """
        :param configured_monitors: the Monitors configured so far. A Monitor chosen again keeps how it
               was configured, so unticking another one does not reset it - unlike the classic Cockpit,
               which builds every Monitor anew.
        :return: one Monitor view model per chosen name, in the order they are offered. The ad hoc List
                 the selector is built on carries no field_name, so fill_trait skips it and the Monitors
                 are built here instead - the same split the classic Cockpit makes.
        """
        configured = {type(monitor): monitor for monitor in configured_monitors or []}
        monitor_classes = [self.monitor_choices[name] for name in self.monitors.value or []
                           if name in self.monitor_choices]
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
