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
The forms editing one Projection of the Mosaic Simulator.

The coupling functions are the ones of ``tvb.simulator.mosaic.coupling``, not the classic Simulator's:
their ``pre`` and ``post`` hooks are called differently, and some of them carry parameters the classic
ones do not (``e0``, ``v0`` and ``use_classic`` on SigmoidalJansenRit, ``dynamic`` and ``globalT`` on
PreSigmoidal). Their forms are therefore built from each class's own traits rather than borrowed from
``coupling_forms``.
"""

from tvb.basic.neotraits.api import Attr, EnumAttr, Float, Int, NArray
from tvb.core.entities.file.simulator.view_model import MosaicCouplingFunctionsEnum, MosaicProjectionDelaysEnum, coupling_label
from tvb.core.neotraits.forms import ArrayField, BoolField, Form, FloatField, IntField, Option, SelectField


class MosaicCouplingForm(Form):
    """
    The parameters of one mosaic coupling function, one field per trait the class declares.
    """

    def __init__(self, coupling_class):
        super(MosaicCouplingForm, self).__init__()
        self.coupling_class = coupling_class
        for name in coupling_class.declarative_attrs:
            if name.startswith('_') or name == 'gid':
                continue
            field = self._field_for(getattr(coupling_class, name))
            if field is not None:
                setattr(self, name, field)

    @property
    def coupling_name(self):
        return coupling_label(self.coupling_class())

    @staticmethod
    def _field_for(attribute):
        if isinstance(attribute, NArray):
            return ArrayField(attribute)
        if isinstance(attribute, Int):
            return IntField(attribute)
        if isinstance(attribute, Float):
            return FloatField(attribute)
        if isinstance(attribute, Attr) and attribute.field_type is bool:
            return BoolField(attribute)
        return None


class CouplingVariableSelectField(SelectField):
    """
    A drop down choosing one coupling variable by name. It is always a drop down, while SelectField turns
    into radio buttons for a few choices, and it offers the names as they are: SelectField title-cases its
    labels, which would show the Jansen-Rit variable y1 as Y1.
    """
    template = 'form_fields/select_field.html'

    def __init__(self, trait_attribute, name=None, disabled=False):
        super(CouplingVariableSelectField, self).__init__(trait_attribute, name, disabled,
                                                          display_none_choice=False)

    def _prepare_template(self, choices):
        pass

    def options(self):
        for i, choice in enumerate(self.choices):
            yield Option(
                id='{}_{}'.format(self.name, i),
                value=choice,
                label=str(choice),
                checked=self.value == choice
            )


class CouplingFunctionSelectField(SelectField):
    """
    The coupling function drop down, which also offers no coupling function at all. SelectField labels that
    choice "None"; here it says what it does, since leaving the function out still couples: the weighted sum
    is passed on unchanged.
    """
    NONE_LABEL = 'None (weighted sum only)'

    def __init__(self, trait_attribute, name=None, disabled=False):
        super(CouplingFunctionSelectField, self).__init__(trait_attribute, name, disabled,
                                                          display_none_choice=True)

    def options(self):
        for option in super(CouplingFunctionSelectField, self).options():
            if option.value == self.missing_value:
                option = option._replace(label=self.NONE_LABEL)
            yield option


class MosaicProjectionForm(Form):
    """
    What is edited on one Projection besides its coupling function's parameters: the coupling variables
    it reads and writes, its scale, the conduction speed turning lengths into delays, and the coupling
    function itself.

    The coupling variables offered are the source and target Models' own - the state variables their
    ``cvar`` names, the only ones the library accepts by name - so the form is built for a given pair of
    Models. A single one is chosen on each side; the Projection keeps it as a one element list, which is
    what the library takes. Its ad hoc Attrs carry no field_name, so the controller fills them and reads
    them itself.
    """

    def __init__(self, source_names, target_names):
        super(MosaicProjectionForm, self).__init__()
        self.source_cvar = CouplingVariableSelectField(
            Attr(field_type=str, label='Source coupling variable', default=source_names[0],
                 choices=tuple(source_names),
                 doc='The coupling variable of the source Model this Projection reads'),
            name='source_cvar')
        self.target_cvar = CouplingVariableSelectField(
            Attr(field_type=str, label='Target coupling variable', default=target_names[0],
                 choices=tuple(target_names),
                 doc='The coupling variable of the target Model this Projection writes into'),
            name='target_cvar')
        # two choices, so radio buttons: whether there are delays, then the speed that makes them
        self.delays = SelectField(
            EnumAttr(label='Delays', default=MosaicProjectionDelaysEnum.CONNECTIVITY,
                     doc='From the Connectivity tract lengths, divided by the conduction speed, or none, which '
                         'makes the coupling instantaneous'),
            name='delays', display_none_choice=False)
        self.cv = FloatField(Float(label='Conduction speed (mm/ms)', default=3.0, required=True,
                                   doc='Conduction speed turning the Connectivity tract lengths into delays. '
                                       'Not used without delays.'),
                             name='cv')
        # optional, as BaseProjection.cfun is: None passes the weighted sum on unchanged
        self.coupling = CouplingFunctionSelectField(
            EnumAttr(label='Coupling function', default=MosaicCouplingFunctionsEnum.LINEAR, required=False,
                     doc='The function applied around the weighted sum of the delayed source activity: before '
                         'summing, on each connection, after summing, or both. None leaves the weighted sum '
                         'unchanged, so the Scale alone sets the coupling strength.'),
            name='coupling')
        # last, as it is applied last: it multiplies what the coupling function produces
        self.scale = FloatField(Float(label='Scale', default=1.0, required=True,
                                      doc='Multiplies what the coupling function produces, after it is applied. '
                                          'With Linear the strength is Scale x a, so the two set the same '
                                          'gain; without a coupling function the Scale alone sets it.'),
                                name='scale')

    # The editor shows the fields in the order the signal goes through them, in groups: what is connected
    # and whether it is delayed, the speed making those delays, the coupling function - its own parameters
    # follow it - and the Scale applied to what the function produces.

    @property
    def connection_fields(self):
        return self.source_cvar, self.target_cvar, self.delays

    @property
    def speed_fields(self):
        return self.cv,

    @property
    def function_fields(self):
        return self.coupling,

    @property
    def strength_fields(self):
        return self.scale,

    @property
    def has_delays(self):
        """:return: whether the Delays chosen use the conduction speed, which is hidden otherwise"""
        return self.delays.value != MosaicProjectionDelaysEnum.NONE

    def fill_from_projection(self, projection):
        self.source_cvar.data = projection.source_cvar[0] if projection.source_cvar else None
        self.target_cvar.data = projection.target_cvar[0] if projection.target_cvar else None
        self.scale.data = projection.scale
        self.delays.data = projection.delays
        self.cv.data = projection.cv
        self.coupling.data = type(projection.coupling) if projection.coupling is not None else None
