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

import uuid

from tvb.basic.neotraits.api import Attr, Float, List, EnumAttr, TupleEnum, TVBEnum
from tvb.core.entities.file.simulator.simulation_history_h5 import SimulationHistory
from tvb.core.neotraits.view_model import ViewModel, DataTypeGidAttr
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.patterns import SpatioTemporalPattern
from tvb.datatypes.projections import ProjectionSurfaceEEG, ProjectionSurfaceMEG, ProjectionSurfaceSEEG
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsMEG, SensorsInternal
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator.integrators import HeunDeterministic, Integrator, IntegratorStochastic, HeunStochastic, \
    EulerDeterministic, EulerStochastic, RungeKutta4thOrderDeterministic, Identity, VODE, VODEStochastic, Dopri5, \
    Dopri5Stochastic, Dop853, Dop853Stochastic
from tvb.simulator.monitors import Monitor, EEG, MEG, iEEG, Raw, SubSample, SpatialAverage, GlobalAverage, \
    TemporalAverage, Projection, Bold, BoldRegionROI
from tvb.simulator.models import Model, Generic2dOscillator
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.noise import Noise, Additive, Multiplicative
from tvb.simulator.simulator import Simulator


class NoiseViewModel(ViewModel, Noise):
    @property
    def linked_has_traits(self):
        return Noise


class AdditiveNoiseViewModel(NoiseViewModel, Additive):
    @property
    def linked_has_traits(self):
        return Additive


class MultiplicativeNoiseViewModel(NoiseViewModel, Multiplicative):
    @property
    def linked_has_traits(self):
        return Multiplicative

    def __init__(self):
        super(MultiplicativeNoiseViewModel, self).__init__()


class IntegratorViewModel(ViewModel, Integrator):
    @property
    def linked_has_traits(self):
        return Integrator


class IntegratorStochasticViewModel(IntegratorViewModel, IntegratorStochastic):
    noise = Attr(
        field_type=NoiseViewModel,
        label=IntegratorStochastic.noise.label,
        default=AdditiveNoiseViewModel(),
        required=IntegratorStochastic.noise.required,
        doc=IntegratorStochastic.noise.doc
    )

    @property
    def linked_has_traits(self):
        return IntegratorStochastic

    def __init__(self):
        super(IntegratorStochasticViewModel, self).__init__()
        self.noise = type(self.noise)()


class HeunDeterministicViewModel(IntegratorViewModel, HeunDeterministic):
    @property
    def linked_has_traits(self):
        return HeunDeterministic


class HeunStochasticViewModel(IntegratorStochasticViewModel, HeunStochastic):
    @property
    def linked_has_traits(self):
        return HeunStochastic


class EulerDeterministicViewModel(IntegratorViewModel, EulerDeterministic):
    @property
    def linked_has_traits(self):
        return EulerDeterministic


class EulerStochasticViewModel(IntegratorStochasticViewModel, EulerStochastic):
    @property
    def linked_has_traits(self):
        return EulerStochastic


class RungeKutta4thOrderDeterministicViewModel(IntegratorViewModel, RungeKutta4thOrderDeterministic):
    @property
    def linked_has_traits(self):
        return RungeKutta4thOrderDeterministic


class IdentityViewModel(IntegratorViewModel, Identity):
    @property
    def linked_has_traits(self):
        return Identity


class VODEViewModel(IntegratorViewModel, VODE):
    @property
    def linked_has_traits(self):
        return VODE


class VODEStochasticViewModel(IntegratorStochasticViewModel, VODEStochastic):
    @property
    def linked_has_traits(self):
        return VODEStochastic


class Dopri5ViewModel(IntegratorViewModel, Dopri5):
    @property
    def linked_has_traits(self):
        return Dopri5


class Dopri5StochasticViewModel(IntegratorStochasticViewModel, Dopri5Stochastic):
    @property
    def linked_has_traits(self):
        return Dopri5Stochastic


class Dop853ViewModel(IntegratorViewModel, Dop853):
    @property
    def linked_has_traits(self):
        return Dop853


class Dop853StochasticViewModel(IntegratorStochasticViewModel, Dop853Stochastic):
    @property
    def linked_has_traits(self):
        return Dop853Stochastic


class IntegratorViewModelsEnum(TupleEnum):
    HEUN = (HeunDeterministicViewModel, "Heun")
    STOCHASTIC_HEUN = (HeunStochasticViewModel, "Stochastic Heun")
    EULER = (EulerDeterministicViewModel, "Euler")
    EULER_MARUYAMA = (EulerStochasticViewModel, "Euler-Maruyama")
    RUNGE_KUTTA = (RungeKutta4thOrderDeterministicViewModel, "Runge-Kutta 4Th Order")
    DIFFERENCE_EQUATION = (IdentityViewModel, "Difference equation")
    VARIABLE_ORDER_ADAMS = (VODEViewModel, "Variable-Order Adams (BDF)")
    STOCHASTIC_VARIABLE_ODER_ADAMS = (VODEStochasticViewModel, "Stochastic variable-order Adams (BDF)")
    DOPRI_5 = (Dopri5ViewModel, "Dormand-Prince, order (4, 5)")
    DOPRI_5_STOCHASTIC = (Dopri5StochasticViewModel, "Stochastic Dormand-Prince, order (4, 5)")
    DOP_853 = (Dop853ViewModel, "Dormand-Prince, order 8 (5, 3)")
    DOP_853_STOCHASTIC = (Dop853StochasticViewModel, "Stochastic Dormand-Prince, order 8 (5, 3)")


class MonitorViewModel(ViewModel, Monitor):
    @property
    def linked_has_traits(self):
        return Monitor


class RawViewModel(MonitorViewModel, Raw):
    @property
    def linked_has_traits(self):
        return Raw

    def __str__(self):
        clsname = self.__class__.__name__
        return '%s(period=%f)' % (clsname, self.period)


class SubSampleViewModel(MonitorViewModel, SubSample):
    @property
    def linked_has_traits(self):
        return SubSample


class SpatialAverageViewModel(MonitorViewModel, SpatialAverage):
    @property
    def linked_has_traits(self):
        return SpatialAverage


class GlobalAverageViewModel(MonitorViewModel, GlobalAverage):
    @property
    def linked_has_traits(self):
        return GlobalAverage


class TemporalAverageViewModel(MonitorViewModel, TemporalAverage):
    @property
    def linked_has_traits(self):
        return TemporalAverage


class ProjectionViewModel(MonitorViewModel, Projection):
    region_mapping = DataTypeGidAttr(
        linked_datatype=RegionMapping,
        required=True,
        label=Projection.region_mapping.label,
        doc=Projection.region_mapping.doc
    )

    @property
    def linked_has_traits(self):
        return Projection


class EEGViewModel(ProjectionViewModel, EEG):
    projection = DataTypeGidAttr(
        linked_datatype=ProjectionSurfaceEEG,
        label=EEG.projection.label,
        doc=EEG.projection.doc
    )

    sensors = DataTypeGidAttr(
        linked_datatype=SensorsEEG,
        label=EEG.sensors.label,
        doc=EEG.sensors.doc
    )

    @property
    def linked_has_traits(self):
        return EEG


class MEGViewModel(ProjectionViewModel, MEG):
    projection = DataTypeGidAttr(
        linked_datatype=ProjectionSurfaceMEG,
        label=MEG.projection.label,
        doc=MEG.projection.doc
    )

    sensors = DataTypeGidAttr(
        linked_datatype=SensorsMEG,
        label=MEG.sensors.label,
        doc=MEG.sensors.doc
    )

    @property
    def linked_has_traits(self):
        return MEG


class iEEGViewModel(ProjectionViewModel, iEEG):
    projection = DataTypeGidAttr(
        linked_datatype=ProjectionSurfaceSEEG,
        label=iEEG.projection.label,
        doc=iEEG.projection.doc
    )

    sensors = DataTypeGidAttr(
        linked_datatype=SensorsInternal,
        label=iEEG.sensors.label,
        doc=iEEG.sensors.doc
    )

    @property
    def linked_has_traits(self):
        return iEEG


class BoldViewModel(MonitorViewModel, Bold):
    @property
    def linked_has_traits(self):
        return Bold

    def __init__(self):
        super(BoldViewModel, self).__init__()


class BoldRegionROIViewModel(BoldViewModel, BoldRegionROI):
    @property
    def linked_has_traits(self):
        return BoldRegionROI


class CortexViewModel(ViewModel, Cortex):

    @property
    def linked_has_traits(self):
        return Cortex

    surface_gid = DataTypeGidAttr(
        linked_datatype=CorticalSurface,
        label=Simulator.surface.label,
        default=Simulator.surface.default,
        required=Simulator.surface.required,
        doc=Simulator.surface.doc
    )

    local_connectivity = DataTypeGidAttr(
        linked_datatype=LocalConnectivity,
        required=Cortex.local_connectivity.required,
        label=Cortex.local_connectivity.label,
        doc=Cortex.local_connectivity.doc
    )

    region_mapping_data = DataTypeGidAttr(
        linked_datatype=RegionMapping,
        label=Cortex.region_mapping_data.label,
        doc=Cortex.region_mapping_data.doc
    )


class SimulatorAdapterModel(ViewModel, Simulator):

    @property
    def linked_has_traits(self):
        return Simulator

    connectivity = DataTypeGidAttr(
        linked_datatype=Connectivity,
        required=Simulator.connectivity.required,
        label=Simulator.connectivity.label,
        doc=Simulator.connectivity.doc
    )

    surface = Attr(
        field_type=CortexViewModel,
        label=Simulator.surface.label,
        default=Simulator.surface.default,
        required=Simulator.surface.required,
        doc=Simulator.surface.doc
    )

    stimulus = DataTypeGidAttr(
        linked_datatype=SpatioTemporalPattern,
        label=Simulator.stimulus.label,
        default=Simulator.stimulus.default,
        required=Simulator.stimulus.required,
        doc=Simulator.stimulus.doc
    )

    history_gid = DataTypeGidAttr(
        linked_datatype=SimulationHistory,
        required=False
    )

    integrator = EnumAttr(
        field_type=IntegratorViewModelsEnum,
        label=Simulator.integrator.label,
        default=IntegratorViewModelsEnum.HEUN.instance,
        required=Simulator.integrator.required,
        doc=Simulator.integrator.doc
    )

    monitors = List(
        of=MonitorViewModel,
        label=Simulator.monitors.label,
        default=(TemporalAverageViewModel(),),
        doc=Simulator.monitors.doc
    )

    def __init__(self):
        super(SimulatorAdapterModel, self).__init__()
        self.coupling = type(self.coupling)()
        self.model = type(self.model)()
        self.integrator = type(self.integrator)()
        self.monitors = (type(self.monitors[0])(),)

    @property
    def first_monitor(self):
        if isinstance(self.monitors[0], RawViewModel):
            if len(self.monitors) > 1:
                return self.monitors[1]
            else:
                return None
        return self.monitors[0]

    def determine_indexes_for_chosen_vars_of_interest(self):
        all_variables = self.model.__class__.variables_of_interest.element_choices
        chosen_variables = self.model.variables_of_interest
        indexes = self.get_variables_of_interest_indexes(all_variables, chosen_variables)
        return indexes

    @staticmethod
    def get_variables_of_interest_indexes(all_variables, chosen_variables):
        variables_of_interest_indexes = {}

        if not isinstance(chosen_variables, (list, tuple)):
            chosen_variables = [chosen_variables]

        for variable in chosen_variables:
            variables_of_interest_indexes[variable] = all_variables.index(variable)
        return variables_of_interest_indexes


class MosaicSubnetworkDynamics(ViewModel):
    """
    The Model and the Integrator configured for one Mosaic Simulator Subnetwork.

    Kept as a separate object because it is what the reused Simulator Cockpit forms are filled from and
    into: SimulatorModelFragment and SimulatorIntegratorFragment only require a 'model' and an
    'integrator' attribute, so they operate on this without any change.
    """

    model = Attr(
        field_type=Model,
        required=False,
        label=Simulator.model.label,
        doc=Simulator.model.doc
    )

    integrator = Attr(
        field_type=IntegratorViewModel,
        required=False,
        label=Simulator.integrator.label,
        doc=Simulator.integrator.doc
    )

    def __init__(self, **kwargs):
        super(MosaicSubnetworkDynamics, self).__init__(**kwargs)
        # A trait default would be one shared instance for every Subnetwork, and the parameter editing
        # forms change these in place, so each one has to get its own.
        if self.model is None:
            self.model = Generic2dOscillator()
        if self.integrator is None:
            self.integrator = IntegratorViewModelsEnum.HEUN.instance


class MosaicSubnetworkViewModel(ViewModel):
    """
    Configuration of a single Mosaic Simulator Subnetwork, as gathered from the web UI: the name, the
    Connectivity nodes assigned to it and the dynamics configured for it. The corresponding
    tvb.simulator.mosaic.Subnetwork instances are built from this configuration at a later step.
    """

    id = Attr(
        field_type=str,
        label='Identifier',
        doc='Generated identifier, stable across renaming, reordering and the removal of other '
            'Subnetworks, so that the configured dynamics stay attached to the intended Subnetwork'
    )

    name = Attr(
        field_type=str,
        label='Name',
        doc='Name used to identify this Subnetwork inside the Mosaic Simulator configuration'
    )

    node_indices = List(
        of=int,
        label='Node indices',
        doc='Indices of the assigned nodes, in the original Connectivity ordering'
    )

    dynamics = Attr(
        field_type=MosaicSubnetworkDynamics,
        required=False,
        label='Dynamics',
        doc='The Model and the Integrator configured for this Subnetwork'
    )

    monitors = List(
        of=MonitorViewModel,
        default=(),
        label='Monitors',
        doc='The Monitors recording this Subnetwork alone. Unlike the global ones, each of them watches the '
            'Model variables chosen for it: tvb.simulator.mosaic.Subnetwork.add_monitor wraps it in a '
            'Recorder, which observes this Subnetwork only. Kept here rather than on the dynamics, which '
            'describe a reusable Model configuration rather than what this simulation records.'
    )

    def __init__(self, **kwargs):
        super(MosaicSubnetworkViewModel, self).__init__(**kwargs)
        try:
            has_id = bool(self.id)
        except (AttributeError, TypeError, ValueError):
            has_id = False
        if not has_id:
            self.id = uuid.uuid4().hex
        if self.dynamics is None:
            self.dynamics = MosaicSubnetworkDynamics()
        # the trait default is a tuple shared by every Subnetwork, and the Monitors are replaced in place
        self.monitors = list(self.monitors or [])

    @property
    def model(self):
        return self.dynamics.model

    @property
    def integrator(self):
        return self.dynamics.integrator


class MosaicCouplingFunctionsEnum(TupleEnum):
    """
    The coupling functions a Mosaic Simulator Projection can use: the ones of tvb.simulator.mosaic.coupling,
    whose hooks are called differently from the classic Simulator's.
    """
    LINEAR = (mosaic_coupling.Linear, "Linear")
    SCALING = (mosaic_coupling.Scaling, "Scaling")
    SIGMOIDAL = (mosaic_coupling.Sigmoidal, "Sigmoidal")
    HYPERBOLIC_TANGENT = (mosaic_coupling.HyperbolicTangent, "Hyperbolic tangent")
    SIGMOIDAL_JANSEN_RIT = (mosaic_coupling.SigmoidalJansenRit, "Sigmoidal Jansen-Rit")
    PRESIGMOIDAL = (mosaic_coupling.PreSigmoidal, "Presigmoidal")
    DIFFERENCE = (mosaic_coupling.Difference, "Difference")
    KURAMOTO = (mosaic_coupling.Kuramoto, "Kuramoto")


class MosaicProjectionDelaysEnum(TVBEnum):
    """
    Where a Mosaic Simulator Projection takes its conduction delays from: the Connectivity's tract lengths,
    turned into delays by the Projection's conduction speed, or nowhere, so the coupling is instantaneous.
    """
    CONNECTIVITY = "Connectivity tract lengths"
    NONE = "None"


def coupling_label(coupling):
    """
    :return: the name the coupling function selector gives the class of this coupling function, and None
             when there is no coupling function, which passes the weighted sum on unchanged
    """
    if coupling is None:
        return 'None'
    for member in MosaicCouplingFunctionsEnum:
        if member.value is type(coupling):
            return str(member)
    return type(coupling).__name__


class MosaicProjectionViewModel(ViewModel):
    """
    Configuration of one Projection of the Mosaic Simulator: an IntraProjection when it goes from a
    Subnetwork to itself, an InterProjection otherwise. Its weights and lengths are not configured here,
    they are always sliced out of the Connectivity by the Subnetwork grouping.

    Subnetworks are referred to by identifier, so the configuration survives renaming them, and coupling
    variables by name, so a change of Model can tell which of them are no longer valid.
    """

    source_id = Attr(
        field_type=str,
        label='Source Subnetwork',
        doc='Identifier of the Subnetwork whose activity this Projection reads'
    )

    target_id = Attr(
        field_type=str,
        label='Target Subnetwork',
        doc='Identifier of the Subnetwork this Projection delivers its coupling to'
    )

    included = Attr(
        field_type=bool,
        default=False,
        label='Included',
        doc='Whether this Projection is part of the simulation. None is until the user adds it, and only '
            'the added ones are kept on the configuration; one that is not is not built.'
    )

    source_cvar = List(
        of=str,
        label='Source coupling variables',
        doc='The coupling variables of the source Model this Projection reads'
    )

    target_cvar = List(
        of=str,
        label='Target coupling variables',
        doc='The coupling variables of the target Model this Projection writes into'
    )

    scale = Float(
        default=1.0,
        label='Scale',
        doc='Factor applied to the weighted sum, after the coupling function'
    )

    delays = EnumAttr(
        default=MosaicProjectionDelaysEnum.CONNECTIVITY,
        label='Delays',
        doc='Where the conduction delays come from: the Connectivity tract lengths, divided by the conduction '
            'speed, or none at all, which makes the coupling instantaneous'
    )

    cv = Float(
        default=3.0,
        label='Conduction speed',
        doc='Conduction speed turning the Connectivity tract lengths into delays, in mm/ms. Not used when '
            'the Projection has no delays.'
    )

    coupling = Attr(
        field_type=mosaic_coupling.Coupling,
        required=False,
        label='Coupling function',
        doc='The function applied around the weighted sum of the delayed source activity. None, as for '
            'BaseProjection.cfun, passes the weighted sum on unchanged.'
    )

    @property
    def is_intra(self):
        return self.source_id == self.target_id


class MosaicSimulatorAdapterModel(ViewModel):
    connectivity = DataTypeGidAttr(
        linked_datatype=Connectivity,
        required=True,
        label=Simulator.connectivity.label,
        doc=Simulator.connectivity.doc
    )

    subnetworks = List(
        of=MosaicSubnetworkViewModel,
        label='Subnetworks',
        doc='Partition of the Connectivity nodes into Subnetworks'
    )

    projections = List(
        of=MosaicProjectionViewModel,
        label='Projections',
        doc='How the Projections the user added to the simulation are configured. The other Projections '
            'the Connectivity and the grouping allow are not kept: they are offered with the defaults.'
    )

    dt = Float(
        label='Integration step size (dt)',
        default=Integrator.dt.default,
        doc='The step size used by every Subnetwork Integrator. tvb.simulator.mosaic.Simulator requires '
            'all Subnetworks to share it, so it is edited on any Subnetwork\'s Integrator and applied to '
            'every one of them.'
    )

    # What the simulation records with: the Monitors of the whole network, or each Subnetwork's own
    MONITOR_KIND_GLOBAL = 'global'
    MONITOR_KIND_SUBNETWORK = 'subnetwork'

    monitor_kind = Attr(
        field_type=str,
        default=MONITOR_KIND_GLOBAL,
        choices=(MONITOR_KIND_GLOBAL, MONITOR_KIND_SUBNETWORK),
        label='Record with',
        doc='Which Monitors the simulation records with: the ones of the whole network, or each '
            'Subnetwork\'s own. Only that kind is used; the other kind keeps how it was configured, so '
            'switching back restores it.'
    )

    monitors = List(
        of=MonitorViewModel,
        default=(TemporalAverageViewModel(),),
        label=Simulator.monitors.label,
        doc='The Monitors recording the whole Mosaic Simulator. They are global: '
            'tvb.simulator.mosaic.Simulator observes every Subnetwork at once and hands one array to '
            'each Monitor. Used when monitor_kind is the global one.'
    )

    simulation_length = Float(
        label=Simulator.simulation_length.label,
        default=Simulator.simulation_length.default,
        doc=Simulator.simulation_length.doc
    )

    def __init__(self, **kwargs):
        super(MosaicSimulatorAdapterModel, self).__init__(**kwargs)
        # A trait default is one shared instance for every Mosaic Simulator configuration, and the
        # parameter forms edit the Monitors in place, so this one gets its own. Same reason
        # SimulatorAdapterModel re-instantiates its own default Monitor.
        self.monitors = [type(self.monitors[0])()]
