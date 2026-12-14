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


"""
The Monitor forms of the Mosaic Simulator.

They are the classic Simulator Cockpit Monitor forms with their ``variables_of_interest`` field taken
away. ``tvb.simulator.mosaic.Simulator`` assigns ``monitor.voi = slice(None)`` to every Monitor it is
given, so a selection made on that field would be discarded before the first step is integrated, and
the field would only describe something the simulation does not do.

Everything else each Monitor offers is kept, and kept by inheriting the classic form rather than by
restating its fields.

The Monitors recording a single Subnetwork are the exception: ``Subnetwork.add_monitor`` does honour
``variables_of_interest``, so their forms offer the field again, over that Subnetwork's own Model.

.. moduleauthor:: TVB Team
"""

from tvb.adapters.forms.monitor_forms import BoldMonitorForm, EEGMonitorForm, MEGMonitorForm, MonitorForm, \
    SpatialAverageMonitorForm, iEEGMonitorForm
from tvb.core.entities.file.simulator.view_model import BoldViewModel, EEGViewModel, GlobalAverageViewModel, \
    MEGViewModel, RawViewModel, SpatialAverageViewModel, SubSampleViewModel, TemporalAverageViewModel, \
    iEEGViewModel
from tvb.basic.neotraits.api import List
from tvb.core.entities.load import load_entity_by_gid
from tvb.core.neotraits.forms import Form, MultiSelectField
from tvb.simulator.monitors import DefaultMasks


class MosaicMonitorForm(MonitorForm):
    """
    A classic Monitor form without its ``variables_of_interest``.

    The three methods ``MonitorForm`` adds on top of ``Form`` all exist to carry that one field, and all
    three assume a classic ``SimulatorAdapterModel`` with a single Model - which the Mosaic Simulator,
    holding one Model per Subnetwork, does not have. Each is therefore taken back down to ``Form``:

    * ``fill_from_post`` resolves the posted variable names against ``simulator.model``;
    * ``fill_trait`` writes the resolved indices onto the Monitor. With nothing resolved it writes an
      empty float array, which the ``int`` typed ``Monitor.variables_of_interest`` refuses outright;
    * ``fill_from_trait`` reads them back into the field.

    The Monitor's own ``variables_of_interest`` is therefore left at ``None``, which is what
    ``Monitor._config_vois`` reads as 'all of them' - and what the Mosaic Simulator would impose anyway.

    Subclasses of the classic forms (BOLD, EEG, MEG, iEEG, Spatial average) list this class **after**
    their classic sibling, so that their own ``fill_trait`` and ``fill_from_trait`` still run and reach
    this one through ``super()`` instead of reaching ``MonitorForm``.
    """

    def __init__(self, *args, **kwargs):
        super(MosaicMonitorForm, self).__init__(*args, **kwargs)
        # Form.fields yields what is on the instance, so dropping the attribute is what keeps the field
        # off the page. Nothing reaches it any more: all three methods that used it are overridden here.
        del self.variables_of_interest

    def fill_from_post(self, form_data):
        Form.fill_from_post(self, form_data)

    def fill_from_trait(self, trait):
        Form.fill_from_trait(self, trait)

    def fill_trait(self, datatype):
        Form.fill_trait(self, datatype)


class MosaicSpatialAverageMonitorForm(SpatialAverageMonitorForm, MosaicMonitorForm):
    """
    Spatial average, whose default mask choices depend on what the Connectivity carries.

    The classic form prunes them in ``fill_from_trait`` out of the session stored classic Simulator, so
    that pruning is done here instead, against the Connectivity the Mosaic Simulator was given.
    """

    def __init__(self, connectivity_gid=None):
        super(MosaicSpatialAverageMonitorForm, self).__init__()
        self.connectivity_gid = connectivity_gid

    def fill_from_trait(self, trait):
        # deliberately not SpatialAverageMonitorForm.fill_from_trait: that one prunes out of
        # self.session_stored_simulator, which a Mosaic Simulator configuration never sets
        MosaicMonitorForm.fill_from_trait(self, trait)

        # the Mosaic Simulator has no surface, so a mask over one is never on offer
        self._discard_choice(DefaultMasks.REGION_MAPPING)

        if self.connectivity_gid is None:
            return
        connectivity_index = load_entity_by_gid(self.connectivity_gid)
        if connectivity_index is None:
            return
        if connectivity_index.has_cortical_mask is False:
            self._discard_choice(DefaultMasks.CORTICAL)
        if connectivity_index.has_hemispheres_mask is False:
            self._discard_choice(DefaultMasks.HEMISPHERES)

    def _discard_choice(self, choice):
        if choice in self.default_mask.choices:
            self.default_mask.choices.remove(choice)


class MosaicEEGMonitorForm(EEGMonitorForm, MosaicMonitorForm):
    pass


class MosaicMEGMonitorForm(MEGMonitorForm, MosaicMonitorForm):
    pass


class MosaiciEEGMonitorForm(iEEGMonitorForm, MosaicMonitorForm):
    pass


class MosaicBoldMonitorForm(BoldMonitorForm, MosaicMonitorForm):
    pass


class MosaicSubnetworkMonitorForm(MosaicMonitorForm):
    """
    A Monitor recording one Subnetwork alone, which - unlike a global one - does record the variables it
    is given: ``tvb.simulator.mosaic.Subnetwork.add_monitor`` reads them against that Subnetwork's Model.

    The variables on offer are the ones that Model watches, so they are only known once the form is
    built for a given Subnetwork: ``offer_variables`` adds the field. The form deals in names only; which
    position each name has in the Model is the caller's business, since the Model is the caller's too.
    The field is kept out of ``fill_trait`` and ``fill_from_trait`` for the same reason: its ad hoc List
    carries no field_name, so ``Form`` skips it.
    """

    def offer_variables(self, variables, chosen=None):
        """
        :param variables: the names of the variables the Subnetwork's Model watches, in order
        :param chosen: the names to show selected; all of them when None
        """
        self.variables_of_interest = MultiSelectField(
            List(of=str, label='Model variables to watch', choices=tuple(variables),
                 doc='The variables of this Subnetwork\'s Model this Monitor records. They are the ones '
                     'the Model watches, as chosen on its Subnetwork dynamics.'),
            name='variables_of_interest')
        self.variables_of_interest.data = list(variables if chosen is None else chosen)

    @property
    def chosen_variables(self):
        """
        :return: the names selected, as posted
        """
        return list(self.variables_of_interest.value or [])


class MosaicSubnetworkRawMonitorForm(MosaicSubnetworkMonitorForm):
    """
    Raw records every integration step and documents its sampling period as ignored, so only the variables
    are asked. It is the one Monitor whose step exists for that alone: a global Raw has no step at all.
    """

    def __init__(self, *args, **kwargs):
        super(MosaicSubnetworkRawMonitorForm, self).__init__(*args, **kwargs)
        del self.period


class MosaicSubnetworkBoldMonitorForm(BoldMonitorForm, MosaicSubnetworkMonitorForm):
    pass


def get_mosaic_subnetwork_monitor_to_form_dict():
    """
    :return: the Monitors a single Subnetwork can record with, and their forms. EEG, MEG and iEEG are not
             among them: their gain spans every region of the Connectivity, and the C++ backend refuses
             them as Recorders. Spatial average is left out too, as it needs a mask over the Subnetwork's
             own regions, which nothing configures yet.
    """
    return {
        RawViewModel: MosaicSubnetworkRawMonitorForm,
        SubSampleViewModel: MosaicSubnetworkMonitorForm,
        GlobalAverageViewModel: MosaicSubnetworkMonitorForm,
        TemporalAverageViewModel: MosaicSubnetworkMonitorForm,
        BoldViewModel: MosaicSubnetworkBoldMonitorForm
    }


def get_form_for_mosaic_subnetwork_monitor(monitor_class):
    return get_mosaic_subnetwork_monitor_to_form_dict().get(monitor_class)


def get_mosaic_monitor_to_form_dict():
    return {
        RawViewModel: MosaicMonitorForm,
        SubSampleViewModel: MosaicMonitorForm,
        SpatialAverageViewModel: MosaicSpatialAverageMonitorForm,
        GlobalAverageViewModel: MosaicMonitorForm,
        TemporalAverageViewModel: MosaicMonitorForm,
        EEGViewModel: MosaicEEGMonitorForm,
        MEGViewModel: MosaicMEGMonitorForm,
        iEEGViewModel: MosaiciEEGMonitorForm,
        BoldViewModel: MosaicBoldMonitorForm
    }


def get_form_for_mosaic_monitor(monitor_class):
    return get_mosaic_monitor_to_form_dict().get(monitor_class)
