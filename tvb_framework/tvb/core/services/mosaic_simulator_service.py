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
Service holding the Subnetwork grouping logic used by the Mosaic Simulator UI.

The Subnetworks are kept as :class:`MosaicSubnetworkViewModel` instances, storing a stable identifier, a
name, the assigned Connectivity node indices and the configured dynamics (Model and Integrator). The
mapping towards ``tvb.simulator.mosaic.Subnetwork`` is done in a later step of the Mosaic Simulator
workflow.

.. moduleauthor:: TVB Team
"""

import copy
import json
import keyword
import math
import re
import numpy
from scipy import sparse

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.basic.logger.builder import get_logger
from tvb.core.entities.file.simulator.view_model import MosaicProjectionDelaysEnum, MosaicProjectionViewModel, \
    MosaicSimulatorAdapterModel, MosaicSubnetworkDynamics, MosaicSubnetworkViewModel, coupling_label
from tvb.core.entities.load import load_entity_by_gid
from tvb.core.neocom import h5
from tvb.core.services.burst_config_serialization import SerializationManager
from tvb.core.services.exceptions import ServicesBaseException
from tvb.simulator.mosaic import NetworkSet
from tvb.simulator.mosaic import Subnetwork as LibrarySubnetwork
from tvb.simulator.coupling import Linear as ClassicLinear
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.projection_utils import create_inter_projection, create_intra_projection, \
    extract_connectivity_subset
from tvb.simulator.monitors import Bold, Projection, Raw, RawVoi, SpatialAverage
from tvb.storage.h5.file.exceptions import FileStorageException


class MosaicSubnetworkException(ServicesBaseException):
    """
    Exception thrown when the requested Subnetwork operation would leave the Mosaic Simulator
    configuration in an invalid state.
    """


class MosaicSimulatorService(object):
    """
    Keeps the Connectivity regions grouped into Subnetworks for the Mosaic Simulator configuration.

    Every operation exposed here preserves the following invariants:
        * there is always at least one Subnetwork;
        * every Connectivity node belongs to exactly one Subnetwork;
        * the node indices are the original Connectivity indices, they are never renumbered;
        * Subnetwork names are non-empty and unique.
    """

    NAME_PREFIX = 'Subnetwork '
    ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'

    def __init__(self):
        self.logger = get_logger(self.__class__.__module__)

    # ---------------------------------------------------------------- Connectivity accessors

    def get_region_labels(self, connectivity_gid):
        """
        :return: the list of region labels of the given Connectivity, in the original node order
        :raises MosaicSubnetworkException: when the Connectivity can no longer be read, for example after
                 it was removed while still selected in the Mosaic Simulator configuration
        """
        connectivity_index = load_entity_by_gid(connectivity_gid)
        if not isinstance(connectivity_index, ConnectivityIndex):
            raise MosaicSubnetworkException("The selected Connectivity is no longer available. "
                                            "Please select another one.")
        try:
            with h5.h5_file_for_index(connectivity_index) as conn_h5:
                return conn_h5.get_region_labels().tolist()
        except FileStorageException as excep:
            self.logger.exception(excep)
            raise MosaicSubnetworkException("The data of the selected Connectivity could not be read. "
                                            "Please select another one.")

    # ---------------------------------------------------------------- Subnetwork name helpers

    @classmethod
    def _default_name_for(cls, position):
        """
        Build the default name for the Subnetwork found on the given 0-based position: A, B, ... Z, AA, AB, ...
        """
        letters = ''
        position += 1
        while position > 0:
            position, remainder = divmod(position - 1, len(cls.ALPHABET))
            letters = cls.ALPHABET[remainder] + letters
        return cls.NAME_PREFIX + letters

    @classmethod
    def _build_unique_name(cls, subnetworks):
        existing_names = {subnetwork.name for subnetwork in subnetworks}
        position = len(subnetworks)
        while cls._default_name_for(position) in existing_names:
            position += 1
        return cls._default_name_for(position)

    # ---------------------------------------------------------------- Subnetwork operations

    @classmethod
    def create_default_subnetworks(cls, number_of_regions):
        """
        Build the initial configuration: a single Subnetwork holding all the Connectivity nodes.
        """
        return [MosaicSubnetworkViewModel(name=cls._default_name_for(0),
                                          node_indices=list(range(number_of_regions)))]

    @classmethod
    def prepare_subnetworks(cls, mosaic_simulator, number_of_regions):
        """
        Return the Subnetworks stored on the given Mosaic Simulator configuration, after making sure they
        still describe a valid partition of the given number of Connectivity nodes. When they do not
        (nothing configured yet, or the Connectivity was changed), the default configuration is created.

        :return: the list of Subnetworks, also stored back on the Mosaic Simulator configuration
        """
        subnetworks = list(mosaic_simulator.subnetworks or [])

        if not cls.is_valid_partition(subnetworks, number_of_regions):
            subnetworks = cls.create_default_subnetworks(number_of_regions)

        mosaic_simulator.subnetworks = subnetworks
        return subnetworks

    @staticmethod
    def is_valid_partition(subnetworks, number_of_regions):
        """
        :return: True only when the given Subnetworks assign every Connectivity node exactly once
        """
        if not subnetworks:
            return False

        assigned = []
        for subnetwork in subnetworks:
            assigned.extend(subnetwork.node_indices)

        return sorted(assigned) == list(range(number_of_regions))

    @staticmethod
    def discard_empty_subnetworks(subnetworks):
        """
        Drop the Subnetworks that ended up holding no region. Empty Subnetworks are useful while
        grouping, as somewhere to drag regions into, but they can not take part in a simulation.
        At least one Subnetwork is always kept, so the configuration stays valid.

        :return: the remaining Subnetworks
        """
        populated = [subnetwork for subnetwork in subnetworks if len(subnetwork.node_indices) > 0]
        return populated or list(subnetworks[:1])

    @staticmethod
    def copy_subnetworks(subnetworks):
        """
        Build an independent copy of the given Subnetworks. The grouping operations change the
        MosaicSubnetworkViewModel instances in place, so the draft edited on the board and the saved
        configuration must never share them, or editing the draft would also change what the wizard shows.

        The identifier is carried over: it is what keeps the configured dynamics attached to the intended
        Subnetwork across a copy. The dynamics and the Monitors are deep copied for the same reason the
        grouping is.
        """
        copies = []
        for subnetwork in subnetworks or []:
            copies.append(MosaicSubnetworkViewModel(
                id=subnetwork.id, name=subnetwork.name, node_indices=list(subnetwork.node_indices),
                dynamics=copy.deepcopy(subnetwork.dynamics),
                monitors=copy.deepcopy(list(subnetwork.monitors or []))))
        return copies

    @staticmethod
    def carry_subnetwork_monitors(saved_subnetworks, regrouped_subnetworks):
        """
        Give a regrouped Subnetwork the Monitors its saved namesake - by identifier - records with. The
        grouping board edits a copy taken when it was opened, so its Monitors may be older than the saved
        ones, which the Monitors step changes; the saved ones are therefore the ones kept. A Subnetwork
        that is new on the board records with none.
        """
        saved_by_id = {subnetwork.id: subnetwork for subnetwork in saved_subnetworks or []}
        for subnetwork in regrouped_subnetworks or []:
            saved = saved_by_id.get(subnetwork.id)
            subnetwork.monitors = list(saved.monitors or []) if saved is not None else []
        return regrouped_subnetworks

    @classmethod
    def same_grouping(cls, subnetworks, other_subnetworks):
        """
        :return: True when both describe the same Subnetworks, by name and by assigned Connectivity nodes
        """
        return cls.to_json_ready(subnetworks or []) == cls.to_json_ready(other_subnetworks or [])

    @classmethod
    def add_subnetwork(cls, subnetworks):
        """
        Append a new, empty Subnetwork having a generated unique name.
        """
        subnetworks = list(subnetworks)
        subnetworks.append(MosaicSubnetworkViewModel(name=cls._build_unique_name(subnetworks), node_indices=[]))
        return subnetworks

    @classmethod
    def rename_subnetwork(cls, subnetworks, subnetwork_index, new_name):
        """
        Change the name of one Subnetwork. Names must be non-empty and unique.
        """
        subnetworks = list(subnetworks)
        cls._check_index(subnetworks, subnetwork_index)

        new_name = (new_name or '').strip()
        if not new_name:
            raise MosaicSubnetworkException("The Subnetwork name can not be empty.")

        for index, subnetwork in enumerate(subnetworks):
            if index != subnetwork_index and subnetwork.name == new_name:
                raise MosaicSubnetworkException("There is already a Subnetwork named '{}'.".format(new_name))

        subnetworks[subnetwork_index].name = new_name
        return subnetworks

    @classmethod
    def remove_subnetwork(cls, subnetworks, subnetwork_index):
        """
        Remove one Subnetwork. Since no Connectivity node is allowed to remain unassigned, the nodes of the
        removed Subnetwork are moved into the first remaining one. Removing the last Subnetwork is refused.
        """
        subnetworks = list(subnetworks)
        cls._check_index(subnetworks, subnetwork_index)

        if len(subnetworks) == 1:
            raise MosaicSubnetworkException("At least one Subnetwork is required, this one can not be removed.")

        removed = subnetworks.pop(subnetwork_index)
        if removed.node_indices:
            fallback = subnetworks[0]
            fallback.node_indices = sorted(list(fallback.node_indices) + list(removed.node_indices))

        return subnetworks

    @classmethod
    def move_regions(cls, subnetworks, node_indices, subnetwork_index):
        """
        Move the given Connectivity nodes into the Subnetwork found on the given position. The nodes keep
        their original Connectivity indices, they are only removed from the Subnetwork currently holding them.
        """
        subnetworks = list(subnetworks)
        cls._check_index(subnetworks, subnetwork_index)

        moved = set()
        for node_index in node_indices or []:
            try:
                moved.add(int(node_index))
            except (TypeError, ValueError):
                raise MosaicSubnetworkException("'{}' is not a valid Connectivity node index.".format(node_index))

        if not moved:
            raise MosaicSubnetworkException("No Connectivity region was selected to be moved.")

        known = set()
        for subnetwork in subnetworks:
            known.update(subnetwork.node_indices)

        unknown = moved.difference(known)
        if unknown:
            raise MosaicSubnetworkException(
                "The Connectivity nodes {} are not part of this Connectivity.".format(sorted(unknown)))

        target = subnetworks[subnetwork_index]
        for index, subnetwork in enumerate(subnetworks):
            if index == subnetwork_index:
                continue
            subnetwork.node_indices = [node for node in subnetwork.node_indices if node not in moved]

        target.node_indices = sorted(set(target.node_indices).union(moved))
        return subnetworks

    # ---------------------------------------------------------------- Subnetwork dynamics

    # Bookkeeping carried by every ViewModel, plus the RandomState of a stochastic Integrator. None of
    # these describes a configuration choice, and gid differs between two copies of the same dynamics,
    # so they are all left out when deciding whether something was actually edited.
    NON_CONFIGURATION_ATTRS = ('operation_group_gid', 'ranges', 'range_values', 'is_metric_operation',
                               'gid', 'create_date', 'random_stream')

    @staticmethod
    def find_subnetwork(subnetworks, subnetwork_id):
        """
        :return: the Subnetwork carrying the given identifier
        :raise MosaicSubnetworkException: when no Subnetwork carries it
        """
        for subnetwork in subnetworks or []:
            if subnetwork.id == subnetwork_id:
                return subnetwork
        raise MosaicSubnetworkException("This Subnetwork is no longer part of the configuration.")

    @classmethod
    def prepare_dynamics_draft(cls, subnetworks, draft):
        """
        Build the dynamics draft for the given Subnetworks: the dynamics being edited, keyed by Subnetwork
        identifier.

        Entries are seeded from the saved dynamics of every Subnetwork that has none in the draft yet, and
        entries keyed by an identifier that no longer exists are dropped. That is what makes a Subnetwork
        removal, or a regenerated grouping, discard its dynamics instead of reattaching them to whichever
        Subnetwork happens to sit on the same position.

        :return: the draft, a dict of Subnetwork identifier to MosaicSubnetworkDynamics
        """
        draft = dict(draft or {})
        known_ids = {subnetwork.id for subnetwork in subnetworks or []}

        for orphan_id in set(draft.keys()).difference(known_ids):
            del draft[orphan_id]

        for subnetwork in subnetworks or []:
            if subnetwork.id not in draft:
                draft[subnetwork.id] = copy.deepcopy(subnetwork.dynamics)

        return draft

    @classmethod
    def apply_shared_dt(cls, dynamics_by_id, dt):
        """
        Give every Integrator the shared step size. tvb.simulator.mosaic.Simulator refuses a NetworkSet
        whose Subnetworks disagree on dt, so it is applied uniformly here rather than being editable per
        Subnetwork.
        """
        for dynamics in (dynamics_by_id or {}).values():
            if dynamics.integrator is not None:
                dynamics.integrator.dt = dt
        return dynamics_by_id

    @classmethod
    def store_dynamics(cls, subnetworks, dynamics_by_id):
        """
        Write the dynamics currently being edited onto the given Subnetworks. This is the only place the
        saved dynamics change, which is what keeps the wizard summary showing the saved configuration
        rather than the one being edited.
        """
        for subnetwork in subnetworks or []:
            dynamics = (dynamics_by_id or {}).get(subnetwork.id)
            if dynamics is not None:
                subnetwork.dynamics = copy.deepcopy(dynamics)
        return subnetworks

    @classmethod
    def same_dynamics(cls, subnetworks, dynamics_by_id):
        """
        :return: True when the dynamics being edited are the ones already saved on the given Subnetworks
        """
        for subnetwork in subnetworks or []:
            dynamics = (dynamics_by_id or {}).get(subnetwork.id)
            if dynamics is None:
                continue
            if cls.dynamics_signature(dynamics) != cls.dynamics_signature(subnetwork.dynamics):
                return False
        return True

    @classmethod
    def dynamics_signature(cls, dynamics):
        """
        :return: a comparable description of one Subnetwork's dynamics, covering the selected Model and
                 Integrator classes and every configured parameter, nested Noise and Equation included
        """
        if dynamics is None:
            return None
        return (cls._trait_signature(dynamics.model), cls._trait_signature(dynamics.integrator))

    @classmethod
    def _trait_signature(cls, trait):
        """
        Describe a HasTraits instance by its class and its declared parameter values, recursing into
        nested traits so that a Noise, or the Equation of a Multiplicative Noise, is covered as well.
        """
        if trait is None:
            return None

        values = []
        for attr_name in sorted(type(trait).declarative_attrs):
            if attr_name in cls.NON_CONFIGURATION_ATTRS:
                continue
            try:
                value = getattr(trait, attr_name)
            except Exception:
                # an unassigned attribute is not a configured value
                continue
            values.append((attr_name, cls._value_signature(value)))

        return type(trait).__name__, tuple(values)

    @classmethod
    def _value_signature(cls, value):
        if isinstance(value, numpy.ndarray):
            return numpy.array2string(value, precision=12, threshold=numpy.inf)
        if hasattr(type(value), 'declarative_attrs'):
            return cls._trait_signature(value)
        if isinstance(value, (list, tuple)):
            return tuple(cls._value_signature(item) for item in value)
        return repr(value)

    @classmethod
    def validate_model_parameters(cls, subnetwork):
        """
        Make sure every Model parameter of the given Subnetwork broadcasts onto the nodes it owns.

        A Model parameter is an array. tvb.simulator.mosaic.Subnetwork applies it to that Subnetwork's own
        nodes, so a single shared value or one value per owned node are the only lengths that can work; an
        array sized for the whole Connectivity, in particular, can not.

        :raise MosaicSubnetworkException: naming the Subnetwork, the parameter and the accepted lengths
        """
        model = subnetwork.dynamics.model if subnetwork.dynamics else None
        if model is None:
            return

        nnodes = len(subnetwork.node_indices)
        for attr_name in type(model).declarative_attrs:
            if attr_name in cls.NON_CONFIGURATION_ATTRS:
                continue
            try:
                value = getattr(model, attr_name)
            except Exception:
                continue
            if not isinstance(value, numpy.ndarray) or value.ndim == 0:
                continue
            length = value.shape[0]
            if length not in (1, nnodes):
                raise MosaicSubnetworkException(
                    "Subnetwork '{}' owns {} regions, so its Model parameter '{}' needs either 1 value "
                    "shared by all of them or {} values, but {} were given.".format(
                        subnetwork.name, nnodes, attr_name, nnodes, length))

    # ---------------------------------------------------------------- Region Model setup

    @staticmethod
    def dynamics_for_model(dynamics, model):
        """
        The saved Dynamics that can be placed on this Subnetwork's regions: the ones built on the same
        Model class it is configured with.

        Restricting the offer is what keeps the Model class chosen on the wizard step the only place it
        is decided. The classic Cockpit instead overwrites the Simulator's Model with whatever class the
        chosen Dynamics happen to carry.
        """
        model_class_name = type(model).__name__ if model is not None else None
        return [dynamic for dynamic in dynamics or [] if dynamic.model_class == model_class_name]

    @staticmethod
    def parameters_of_dynamic(dynamic):
        """
        :return: the Model parameter values a Dynamic holds, as a plain dict
        """
        return dict(json.loads(dynamic.model_parameters))

    @classmethod
    def apply_dynamics_to_model(cls, model, node_indices, assignment, dynamics_by_id):
        """
        Write the Dynamics placed on this Subnetwork's regions onto its Model, as one array per
        parameter in the Subnetwork's own node order.

        :param node_indices: this Subnetwork's Connectivity node indices, in order
        :param assignment: what each of them is configured with, as node index to Dynamic id
        :param dynamics_by_id: the available Dynamics
        :raise MosaicSubnetworkException: when a region has no Dynamic placed on it yet, since a Model
                                          parameter has to hold a value for every node of the Subnetwork
        """
        ordered_parameters = []
        for node_index in node_indices:
            dynamic = dynamics_by_id.get(assignment.get(node_index))
            if dynamic is None:
                raise MosaicSubnetworkException(
                    "Every region needs a Model configuration before it can be applied; "
                    "{} of them do not have one yet.".format(cls.unassigned_count(node_indices, assignment)))
            ordered_parameters.append(cls.parameters_of_dynamic(dynamic))

        # the same grouping the classic Set up region Model does, so both produce the same arrays
        grouped = SerializationManager.group_parameter_values_by_name(ordered_parameters)

        for parameter_name, values in grouped.items():
            if not hasattr(type(model), parameter_name):
                # a Dynamic may carry values this Model class does not declare, leave those alone
                continue
            setattr(model, parameter_name, cls._contract_constant(values))

        return model

    @staticmethod
    def _contract_constant(values):
        """
        One value per node, or a single shared one when they are all the same. Both broadcast onto the
        Subnetwork, and the contracted form is what the classic Cockpit stores as well.
        """
        if len(set(values)) == 1:
            values = values[:1]
        return numpy.array(values, dtype=numpy.float64)

    @staticmethod
    def unassigned_count(node_indices, assignment):
        """
        :return: how many of this Subnetwork's regions have no Model configuration placed on them yet
        """
        return len([node_index for node_index in node_indices if assignment.get(node_index) is None])

    @classmethod
    def region_model_rows(cls, node_indices, region_labels, assignment, dynamics_by_id):
        """
        One row per region of this Subnetwork, for the Region Model panel: the original Connectivity
        index, its label, and the Model configuration currently placed on it.
        """
        rows = []
        for node_index in node_indices:
            dynamic = dynamics_by_id.get(assignment.get(node_index))
            rows.append({
                'index': node_index,
                'label': region_labels[node_index] if node_index < len(region_labels) else str(node_index),
                'dynamic_id': dynamic.id if dynamic is not None else None,
                'dynamic_name': dynamic.name if dynamic is not None else ''
            })
        return rows

    @staticmethod
    def place_dynamic_on_regions(assignment, node_indices, dynamic_id):
        """
        Put the given Model configuration on the given regions, leaving the others as they are.

        :return: the updated assignment, as node index to Dynamic id
        """
        assignment = dict(assignment or {})
        for node_index in node_indices or []:
            assignment[node_index] = dynamic_id
        return assignment

    @staticmethod
    def restrict_assignment(assignment, node_indices):
        """
        Drop what was placed on regions this Subnetwork no longer owns, so a regrouping cannot leave a
        stale configuration behind.
        """
        owned = set(node_indices or [])
        return {node_index: dynamic_id for node_index, dynamic_id in (assignment or {}).items()
                if node_index in owned}

    # ---------------------------------------------------------------- tvb_library naming

    @classmethod
    def to_identifiers(cls, subnetworks):
        """
        Map the Subnetwork display names onto valid, unique Python identifiers.

        tvb.simulator.mosaic.NetworkSet builds a namedtuple out of its Subnetworks' names, joining them
        with spaces and splitting the result back into field names, so every name reaching tvb_library has
        to be an identifier. Display names are not (the default 'Subnetwork A' already is not), and
        sanitizing can collide where the display names do not ('Sub A' and 'Sub-A' both yield 'Sub_A'),
        so collisions are disambiguated here.

        :return: a dict of Subnetwork identifier to the tvb_library name to use for it
        """
        identifiers = {}
        used = set()

        for position, subnetwork in enumerate(subnetworks or []):
            candidate = cls._sanitize_identifier(subnetwork.name, position)
            unique = candidate
            suffix = 2
            while unique in used:
                unique = '{}_{}'.format(candidate, suffix)
                suffix += 1
            used.add(unique)
            identifiers[subnetwork.id] = unique

        return identifiers

    @classmethod
    def _sanitize_identifier(cls, name, position):
        candidate = re.sub(r'\W+', '_', (name or '').strip()).strip('_')
        if not candidate or candidate[0].isdigit():
            candidate = 'subnetwork_{}'.format(candidate) if candidate else 'subnetwork_{}'.format(position)
        if keyword.iskeyword(candidate):
            candidate = candidate + '_'
        return candidate

    # ---------------------------------------------------------------- tvb_library translation

    @classmethod
    def build_library_subnetworks(cls, subnetworks, dt):
        """
        Turn the configuration gathered in the web UI into ``tvb.simulator.mosaic.Subnetwork`` objects.

        The Integrator view models subclass the library Integrators, so one can be handed to ``scheme``
        directly. Model and Integrator are deep copied first: the objects on the configuration are the
        ones the forms keep editing, and ``configure`` mutates what it is given.

        :param dt: the shared integration step size, given to every Integrator
        :return: one library Subnetwork per configured Subnetwork, in configuration order
        """
        identifiers = cls.to_identifiers(subnetworks)
        built = []

        for subnetwork in subnetworks or []:
            model = copy.deepcopy(subnetwork.dynamics.model)
            model.configure()

            scheme = copy.deepcopy(subnetwork.dynamics.integrator)
            scheme.dt = dt
            scheme.configure()

            node_indices = numpy.array(sorted(subnetwork.node_indices), dtype=numpy.int_)
            built.append(LibrarySubnetwork(
                # NetworkSet builds a namedtuple out of these, so they have to be identifiers
                name=identifiers[subnetwork.id],
                model=model,
                scheme=scheme,
                nnodes=len(node_indices),
                node_indices=node_indices))

        return built

    @staticmethod
    def default_source_cvar(model):
        """
        :return: the state variable index of the model's first coupling variable, which is what a
                 projection's ``source_cvar`` indexes in the history buffer
        """
        return int(model.cvar[0])

    # A projection's target_cvar is a slot in the target model's cvar list, not a state variable index,
    # so the first coupling variable of any model is always slot 0.
    DEFAULT_TARGET_CVAR = 0

    @classmethod
    def build_network_set(cls, connectivity, subnetworks, dt, projections=None):
        """
        Build the ``NetworkSet`` the configuration describes: the IntraProjection of every Subnetwork and
        the InterProjection of every connected ordered pair, all sliced out of the Connectivity, as the
        given Projection configurations set them up.

        Weights and lengths are sliced by ``tvb.simulator.mosaic.projection_utils``, which indexes them
        as ``(target, source)`` - the Connectivity's own orientation - rather than by this service.

        The configurations are reconciled with the grouping first, on a copy, so a Projection nobody
        configured is built with the defaults and the given list is left alone. An excluded Projection
        is not built.

        :param projections: the ``MosaicProjectionViewModel`` list; None builds every Projection with
                            the defaults
        :return: the NetworkSet, configured
        """
        configurations, _ = cls.reconcile_projections(connectivity, subnetworks, copy.deepcopy(projections or []))
        built = cls.build_library_subnetworks(subnetworks, dt)
        built_by_id = {subnetwork.id: subnet for subnetwork, subnet in zip(subnetworks, built)}

        for subnet in built:
            subnet.projections = []

        inter_projections = []
        for configuration in configurations:
            if not configuration.included:
                continue
            source = built_by_id[configuration.source_id]
            target = built_by_id[configuration.target_id]
            settings = dict(source_cvar=list(configuration.source_cvar),
                            target_cvar=list(configuration.target_cvar),
                            connectivity=connectivity, dt=dt, cv=configuration.cv, scale=configuration.scale,
                            # each build gets its own, the configuration keeps being edited
                            coupling=copy.deepcopy(configuration.coupling))
            if not cls.has_delays(configuration):
                settings.update(cls._weights_without_delays(connectivity, source, target))
            if configuration.is_intra:
                source.projections.append(create_intra_projection(source, **settings))
            else:
                inter_projections.append(create_inter_projection(
                    source_subnet=source, target_subnet=target,
                    source_indices=source.node_indices, target_indices=target.node_indices, **settings))

        for subnet in built:
            subnet.configure()

        network_set = NetworkSet(subnets=built, projections=inter_projections)
        network_set.configure()
        return network_set

    @staticmethod
    def _weights_without_delays(connectivity, source, target):
        """
        :return: the factory arguments building a Projection with the Connectivity's weights and no delays:
                 the weights block, sliced by the library, and lengths of zero. The Connectivity itself is
                 not passed on, since create_intra_projection would take its tract lengths from it, nor the
                 conduction speed, which zero lengths do not use: the factories' own default stands in.
        """
        block = extract_connectivity_subset(connectivity, source.node_indices, target.node_indices,
                                            use_lengths=False)
        weights = block['weights']
        return dict(connectivity=None, weights=weights, lengths=sparse.csr_matrix(weights.shape, dtype=float),
                    cv=None)

    # ---------------------------------------------------------------- Projection configuration

    @staticmethod
    def has_delays(projection):
        """:return: True when the Projection takes its delays from the Connectivity tract lengths"""
        return projection.delays != MosaicProjectionDelaysEnum.NONE

    @staticmethod
    def coupling_variable_names(model):
        """
        :return: the names of the model's coupling variables, which is what a Projection reads from its
                 source Model and writes into its target Model
        """
        return [str(model.state_variables[int(index)]) for index in numpy.atleast_1d(model.cvar)]

    @staticmethod
    def default_coupling():
        """
        :return: the coupling function a new Projection gets: Linear, with the classic Simulator's
                 defaults rather than the mosaic Linear's own, so a Mosaic simulation starts from the same
                 coupling strength a classic one does
        """
        return mosaic_coupling.Linear(a=numpy.array(ClassicLinear.a.default, dtype=float),
                                      b=numpy.array(ClassicLinear.b.default, dtype=float))

    @staticmethod
    def default_speed(connectivity):
        """
        :return: the conduction speed a new Projection gets: the Connectivity's own. A Projection carries
                 a single speed, so a Connectivity holding one per tract gives their mean.
        """
        speed = getattr(connectivity, 'speed', None)
        if speed is None or numpy.size(speed) == 0:
            return 3.0
        return float(numpy.mean(speed))

    @staticmethod
    def projection_key(projection):
        """:return: what identifies a Projection on the page: its ordered pair of Subnetworks"""
        return '{}:{}'.format(projection.source_id, projection.target_id)

    @classmethod
    def new_projection(cls, source, target, connectivity):
        """
        The configuration of a Projection nobody configured yet: the first coupling variable of each side,
        a scale of 1, the Connectivity's conduction speed and the default coupling function. It is not
        part of the simulation until the user adds it.
        """
        return MosaicProjectionViewModel(
            source_id=source.id, target_id=target.id, included=False,
            source_cvar=[cls.coupling_variable_names(source.dynamics.model)[0]],
            target_cvar=[cls.coupling_variable_names(target.dynamics.model)[0]],
            scale=1.0, cv=cls.default_speed(connectivity), coupling=cls.default_coupling())

    @classmethod
    def projection_pairs(cls, connectivity, subnetworks):
        """
        :return: the ordered Subnetwork pairs a Projection exists for: every Subnetwork to itself, then
                 every pair with any non zero weight from the first to the second
        """
        pairs = [(subnetwork, subnetwork) for subnetwork in subnetworks or []]
        for source in subnetworks or []:
            for target in subnetworks or []:
                if source is not target and cls.are_connected(connectivity, source, target):
                    pairs.append((source, target))
        return pairs

    @classmethod
    def reconcile_projections(cls, connectivity, subnetworks, projections):
        """
        Bring the Projection configurations in line with the grouping: a pair that still exists keeps its
        configuration, a pair without one - which is every pair the user has not added - gets the
        defaults, and the configuration of a pair that no longer exists is dropped. A coupling variable the Subnetwork's current Model does not have falls back to that
        Model's first one.

        :return: the configurations, in the order the Projections are listed and built, and the ones whose
                 coupling variables had to be reset
        """
        existing = {(projection.source_id, projection.target_id): projection for projection in projections or []}
        reconciled = []
        reset = []

        for source, target in cls.projection_pairs(connectivity, subnetworks):
            projection = existing.get((source.id, target.id))
            if projection is None:
                reconciled.append(cls.new_projection(source, target, connectivity))
                continue

            source_names = cls.coupling_variable_names(source.dynamics.model)
            target_names = cls.coupling_variable_names(target.dynamics.model)
            was_reset = False
            if not projection.source_cvar or any(name not in source_names for name in projection.source_cvar):
                projection.source_cvar = [source_names[0]]
                was_reset = True
            if not projection.target_cvar or any(name not in target_names for name in projection.target_cvar):
                projection.target_cvar = [target_names[0]]
                was_reset = True
            if was_reset:
                reset.append(projection)
            reconciled.append(projection)

        return reconciled, reset

    @staticmethod
    def added_projections(projections):
        """
        :return: the Projection configurations the user added to the simulation, the only ones the
                 configuration keeps: the others are generated with the defaults whenever they are offered
        """
        return [projection for projection in projections or [] if projection.included]

    @classmethod
    def validate_projection(cls, projection):
        """
        What the library only refuses once the simulation runs, refused while it is configured.

        :return: the reasons, keyed by the field they concern; empty when the configuration is valid
        """
        errors = {}
        sources = len(projection.source_cvar or [])
        targets = len(projection.target_cvar or [])
        # BaseProjection.apply: as many source as target coupling variables, or a single one on a side
        if sources and targets and sources != targets and sources != 1 and targets != 1:
            errors['target_cvar'] = ('{} source and {} target coupling variables: there have to be as many of '
                                     'each, or a single one on either side.'.format(sources, targets))
        # without delays the conduction speed is not used, nor shown, so it is not refused either
        if cls.has_delays(projection) and (projection.cv is None or projection.cv <= 0):
            errors['cv'] = 'The conduction speed has to be positive.'
        if projection.scale is None or not numpy.isfinite(projection.scale):
            errors['scale'] = 'The scale has to be a number.'
        return errors

    @classmethod
    def describe_projections(cls, connectivity, subnetworks, projections, reset=()):
        """
        Describe the configured Projections for the wizard step, the excluded ones included, so the
        configuration can be inspected, and changed, without leaving the page.

        The connection counts and delays come from the Connectivity block a Projection is sliced from,
        so they are there for an excluded Projection as well.
        """
        by_id = {subnetwork.id: subnetwork for subnetwork in subnetworks or []}
        reset_keys = {cls.projection_key(projection) for projection in reset or ()}
        rows = []

        for projection in projections or []:
            source = by_id[projection.source_id]
            target = by_id[projection.target_id]
            block = numpy.ix_(sorted(target.node_indices), sorted(source.node_indices))
            weights = numpy.asarray(connectivity.weights)[block]
            connected = weights != 0
            lengths = numpy.asarray(connectivity.tract_lengths)[block] if connectivity.tract_lengths is not None \
                else numpy.zeros_like(weights)
            longest = float(lengths[connected].max()) if numpy.any(connected) else 0.0
            has_delays = cls.has_delays(projection)

            rows.append({
                'key': cls.projection_key(projection),
                'kind': 'Intra' if projection.is_intra else 'Inter',
                'source': source.name,
                'target': target.name,
                'included': bool(projection.included),
                'shape': '{} x {}'.format(*weights.shape),
                'connections': int(numpy.count_nonzero(connected)),
                'source_cvar': list(projection.source_cvar),
                'target_cvar': list(projection.target_cvar),
                'coupling': coupling_label(projection.coupling),
                'scale': projection.scale,
                'cv': projection.cv,
                'has_delays': has_delays,
                'max_delay': longest / projection.cv if has_delays and projection.cv else None,
                'was_reset': cls.projection_key(projection) in reset_keys
            })
        return rows

    @staticmethod
    def are_connected(connectivity, source, target):
        """
        :return: True when this Connectivity holds any non zero weight from the source Subnetwork's
                 nodes to the target's
        """
        block = connectivity.weights[numpy.ix_(target.node_indices, source.node_indices)]
        return bool(numpy.any(block))

    @staticmethod
    def describe_network_set(network_set):
        """
        Describe the generated NetworkSet for the wizard step, so the configuration can be inspected
        without leaving the page.
        """
        def cvars(value):
            return [int(index) for index in numpy.atleast_1d(value)]

        rows = []

        for subnet in network_set.subnets:
            for projection in subnet.projections:
                rows.append({
                    'kind': 'Intra',
                    'source': subnet.name,
                    'target': subnet.name,
                    'shape': '{} x {}'.format(*projection.weights.shape),
                    'connections': int(projection.weights.nnz),
                    'source_cvar': cvars(projection.source_cvar),
                    'target_cvar': cvars(projection.target_cvar)
                })

        for projection in network_set.projections:
            rows.append({
                'kind': 'Inter',
                'source': projection.source.name,
                'target': projection.target.name,
                'shape': '{} x {}'.format(*projection.weights.shape),
                'connections': int(projection.weights.nnz),
                'source_cvar': cvars(projection.source_cvar),
                'target_cvar': cvars(projection.target_cvar)
            })

        return rows

    @classmethod
    def unconnected_pairs(cls, network_set):
        """
        :return: the ordered Subnetwork pairs left without an InterProjection, so the step can say so
                 rather than quietly leaving them out
        """
        connected = {(projection.source.name, projection.target.name)
                     for projection in network_set.projections}
        pairs = []
        for source in network_set.subnets:
            for target in network_set.subnets:
                if source is target or (source.name, target.name) in connected:
                    continue
                pairs.append({'source': source.name, 'target': target.name})
        return pairs

    # ---------------------------------------------------------------- Global configuration

    @staticmethod
    def output_layout(subnetworks):
        """
        Describe the array the global Monitors are going to record.

        ``NetworkSet.observe`` places every Subnetwork's observation at its original Connectivity
        position when all of them carry ``node_indices`` **and** expose the same number of variables of
        interest, and concatenates them Subnetwork after Subnetwork otherwise. The Subnetworks built
        here always carry ``node_indices``, so the number of variables of interest is the only thing
        left deciding it.

        :return: whether the output is connectome ordered, its variable and node counts, and what each
                 Subnetwork watches, so the step can report the layout rather than impose one
        """
        rows = []
        for subnetwork in subnetworks or []:
            model = subnetwork.dynamics.model
            rows.append({'name': subnetwork.name,
                         'variables': [str(variable) for variable in model.variables_of_interest]})

        counts = {len(row['variables']) for row in rows}
        is_merged = len(counts) == 1

        if is_merged:
            variables = next(iter(counts))
            nodes = max(max(subnetwork.node_indices) for subnetwork in subnetworks) + 1
        else:
            variables = sum(len(row['variables']) for row in rows)
            nodes = sum(len(subnetwork.node_indices) for subnetwork in subnetworks or [])

        return {'is_merged': is_merged, 'variables': variables, 'nodes': nodes, 'rows': rows}

    @staticmethod
    def _sampling_monitors(monitors):
        """
        The Monitors whose sampling period counts: Raw records every integration step, and documents its
        period as ignored.
        """
        return [monitor for monitor in monitors or [] if not isinstance(monitor, Raw)]

    @classmethod
    def validate_sampling_periods(cls, monitors, dt):
        """
        Refuse the Monitors sampling more often than the integration step. The library turns a sampling
        period into ``istep = round(period / dt)`` in ``Monitor._config_dt``, which a period below ``dt``
        rounds down to zero - and a Monitor then divides by it on its first sample.

        :raise MosaicSubnetworkException: naming the Monitor and what to change
        """
        for monitor in cls._sampling_monitors(monitors):
            period = float(monitor.period)
            if period < dt:
                raise MosaicSubnetworkException(
                    "The {} Monitor samples every {} ms, below the {} ms integration step size. Give it "
                    "a sampling period of at least {} ms.".format(cls.monitor_name(monitor), period, dt, dt))

    # how far a period may sit from a whole number of integration steps and still count as one, relative
    # to the step size: periods are typed in decimal, so they rarely divide dt exactly in binary
    PERIOD_MULTIPLE_TOLERANCE = 1e-6

    @classmethod
    def validate_period_multiples(cls, monitors, dt, subnetwork_name=None):
        """
        Refuse the Monitors whose sampling period is not a whole number of integration steps.

        The library emits every ``istep = round(period / dt)`` steps, not every ``period`` ms. For a
        Subnetwork's own Monitor this is more than a rounding: its Recorder sizes its buffer from
        ``period``, so when ``istep`` rounds down the Monitor emits more samples than the buffer holds
        and the simulation fails part-way. Requiring a multiple of ``dt`` avoids that
        and records exactly what was asked for.

        Only meant for the Subnetwork Monitors: a global Monitor only rounds, recording every
        ``istep * dt`` ms, and refusing it would refuse a 1 ms period at the default step size.

        :param subnetwork_name: named in the message when given, for a check made away from the
               Monitor's own step
        :raise MosaicSubnetworkException: naming the Monitor and the nearest periods that are accepted
        """
        for monitor in cls._sampling_monitors(monitors):
            period = float(monitor.period)
            steps = period / dt
            if abs(steps - round(steps)) <= cls.PERIOD_MULTIPLE_TOLERANCE and round(steps) >= 1:
                continue
            lower = max(math.floor(steps), 1) * dt
            upper = math.ceil(steps) * dt
            nearest = '{:.10g} ms'.format(lower) if lower == upper else \
                '{:.10g} ms or {:.10g} ms'.format(lower, upper)
            owner = '' if subnetwork_name is None else ' of {}'.format(subnetwork_name)
            raise MosaicSubnetworkException(
                "The {} Monitor{} samples every {:.10g} ms, which is not a whole number of {:.10g} ms "
                "integration steps. Give it a multiple of the step size, such as {}."
                .format(cls.monitor_name(monitor), owner, period, dt, nearest))

    @classmethod
    def validate_recording_within(cls, monitors, simulation_length):
        """
        Refuse the Monitors sampling less often than once over the whole simulation, which would record
        nothing.

        :raise MosaicSubnetworkException: naming the Monitor and what to change
        """
        for monitor in cls._sampling_monitors(monitors):
            period = float(monitor.period)
            if period > simulation_length:
                raise MosaicSubnetworkException(
                    "The {} Monitor samples every {} ms, longer than the {} ms simulation, so it would "
                    "record nothing. Shorten its sampling period or lengthen the simulation."
                    .format(cls.monitor_name(monitor), period, simulation_length))

    # How many samples a newly chosen BOLD Monitor is given room for when the simulation is too short for
    # it. Its default 2000 ms period is longer than the default 1000 ms simulation, which could never be
    # launched; a single sample would launch, but says little about a haemodynamic response.
    BOLD_SAMPLES_BY_DEFAULT = 10

    @classmethod
    def length_for_new_bold(cls, previous_monitors, monitors, simulation_length):
        """
        The simulation length to use once the given Monitors are chosen: long enough for every BOLD Monitor
        chosen anew to record ``BOLD_SAMPLES_BY_DEFAULT`` samples. A BOLD Monitor that was already chosen
        is left alone, so a length set since it was chosen is never overridden, and the length is never
        lowered.

        :param previous_monitors: the Monitors chosen before, global and per Subnetwork alike
        :param monitors: the Monitors chosen now
        :return: the raised length, or None when it is long enough already
        """
        previous_gids = {monitor.gid for monitor in previous_monitors or []}
        periods = [float(monitor.period) for monitor in monitors or []
                   if isinstance(monitor, Bold) and monitor.gid not in previous_gids]
        if not periods:
            return None
        required = max(periods) * cls.BOLD_SAMPLES_BY_DEFAULT
        if simulation_length is not None and simulation_length >= required:
            return None
        return required

    @staticmethod
    def monitor_name(monitor):
        """
        :return: the Monitor class name without the view model suffix, for a message or a summary
        """
        return type(monitor).__name__.replace('ViewModel', '')

    # ---------------------------------------------------------------- Subnetwork Monitors

    @staticmethod
    def records_per_subnetwork(mosaic_simulator):
        """
        :return: whether the simulation records with each Subnetwork's own Monitors rather than with the
                 Monitors of the whole network. The two are exclusive: the kind not chosen keeps how it was
                 configured, but is not recorded with.
        """
        return getattr(mosaic_simulator, 'monitor_kind', None) == MosaicSimulatorAdapterModel.MONITOR_KIND_SUBNETWORK

    @classmethod
    def recording_monitors(cls, mosaic_simulator):
        """
        :return: the Monitors the simulation records with: each Subnetwork's own, in Subnetwork order, or
                 the Monitors of the whole network, following the kind chosen
        """
        if cls.records_per_subnetwork(mosaic_simulator):
            monitors = []
            for subnetwork in mosaic_simulator.subnetworks or []:
                monitors.extend(subnetwork.monitors or [])
            return monitors
        return list(mosaic_simulator.monitors or [])

    @classmethod
    def validate_recording_monitors(cls, mosaic_simulator, simulation_length):
        """
        Check the Monitors the simulation records with, as they are about to be launched: there is at least
        one, each samples within the integration step size and the simulation length, and a Subnetwork's
        own Monitor samples on whole integration steps, which is what its Recorder is sized from.

        :raises MosaicSubnetworkException: naming the first problem found
        """
        monitors = cls.recording_monitors(mosaic_simulator)
        if not monitors:
            if cls.records_per_subnetwork(mosaic_simulator):
                raise MosaicSubnetworkException(
                    "No Subnetwork has a Monitor of its own, so nothing would be recorded. Choose a Monitor "
                    "for at least one Subnetwork, or record with the Monitors of the whole network.")
            raise MosaicSubnetworkException("Choose at least one Monitor of the whole network.")
        cls.validate_sampling_periods(monitors, mosaic_simulator.dt)
        if cls.records_per_subnetwork(mosaic_simulator):
            for subnetwork in mosaic_simulator.subnetworks or []:
                cls.validate_period_multiples(subnetwork.monitors, mosaic_simulator.dt, subnetwork.name)
        cls.validate_recording_within(monitors, simulation_length)

    @staticmethod
    def all_monitors(mosaic_simulator):
        """
        :return: every Monitor of the configuration, the global ones first and then each Subnetwork's own
                 in Subnetwork order, so that a check made on the Monitors reaches all of them
        """
        monitors = list(mosaic_simulator.monitors or [])
        for subnetwork in mosaic_simulator.subnetworks or []:
            monitors.extend(subnetwork.monitors or [])
        return monitors

    @staticmethod
    def watched_variables(model):
        """
        :return: the names of the variables the given Model watches, in order. A Subnetwork Monitor's
                 ``variables_of_interest`` holds positions in this list rather than state variable indices:
                 ``Subnetwork.add_monitor`` reads them against ``model.observe``, which yields these only.
        """
        return [str(variable) for variable in model.variables_of_interest]

    @classmethod
    def chosen_variables(cls, monitor, model):
        """
        :return: the names of the variables the given Subnetwork Monitor records. None on the Monitor stands
                 for all of them, and so does an index the Model no longer has, which is dropped.
        """
        variables = cls.watched_variables(model)
        if monitor.variables_of_interest is None:
            return variables
        chosen = [variables[index] for index in numpy.atleast_1d(monitor.variables_of_interest)
                  if 0 <= int(index) < len(variables)]
        return chosen or variables

    @classmethod
    def choose_variables(cls, monitor, names, model):
        """
        Make the given Subnetwork Monitor record the named variables of the Model. Choosing all of them is
        stored as None, which keeps meaning all of them when the Model comes to watch others.
        """
        variables = cls.watched_variables(model)
        indices = [variables.index(name) for name in names if name in variables]
        if not indices or sorted(set(indices)) == list(range(len(variables))):
            monitor.variables_of_interest = None
        else:
            monitor.variables_of_interest = numpy.array(indices, dtype=numpy.int_)

    @classmethod
    def reconcile_monitor_variables(cls, monitors, previous_model, model):
        """
        Carry the variables a Subnetwork's Monitors record over to the Model the Subnetwork now holds. They
        are matched by name, so a reordered or extended selection keeps them; a variable the Model no longer
        watches is dropped, and a Monitor left with none records all of them. A Monitor recording all of
        them keeps doing so, whatever they now are, so it loses nothing.

        :return: one entry per Monitor that lost a variable it recorded, so the change can be reported:
                 the Monitor, the names it lost and the names it records now
        """
        dropped = []
        for monitor in monitors or []:
            if monitor.variables_of_interest is None:
                continue
            names = cls.chosen_variables(monitor, previous_model)
            watched = cls.watched_variables(model)
            kept = [name for name in names if name in watched]
            cls.choose_variables(monitor, kept, model)
            if len(kept) != len(names):
                dropped.append({'monitor': monitor,
                                'dropped': [name for name in names if name not in watched],
                                'recorded': cls.chosen_variables(monitor, model)})
        return dropped

    @staticmethod
    def build_subnetwork_monitors(subnetwork):
        """
        Turn the Monitors configured for one Subnetwork into fresh ``tvb.simulator.monitors`` objects, ready
        for ``tvb.simulator.mosaic.Subnetwork.add_monitor``.

        The Monitor view models subclass the library Monitors, so a deep copy can be handed over directly;
        a copy, since ``add_monitor`` configures what it is given. A Raw Monitor recording a selection is
        built as ``RawVoi``: ``add_monitor`` gives a plain Raw every variable, whatever it was asked for.
        """
        built = []
        for monitor in subnetwork.monitors or []:
            if isinstance(monitor, Raw) and monitor.variables_of_interest is not None:
                built.append(RawVoi(variables_of_interest=numpy.array(monitor.variables_of_interest,
                                                                      dtype=numpy.int_)))
            else:
                built.append(copy.deepcopy(monitor))
        return built

    @classmethod
    def attach_subnetwork_monitors(cls, library_subnetworks, subnetworks):
        """
        Attach each Subnetwork's own Monitors to the library Subnetwork built for it. This has to happen
        before ``tvb.simulator.mosaic.Simulator.configure``, which is what sizes their Recorders for the
        simulation length. Only for a configuration recording per Subnetwork (``records_per_subnetwork``):
        otherwise they are set aside, and the global Monitors are the ones handed to the Simulator.

        :param library_subnetworks: as built by ``build_library_subnetworks``, in configuration order
        """
        for library_subnetwork, subnetwork in zip(library_subnetworks, subnetworks or []):
            for monitor in cls.build_subnetwork_monitors(subnetwork):
                library_subnetwork.add_monitor(monitor)
        return library_subnetworks

    # ---------------------------------------------------------------- Helpers

    @staticmethod
    def _check_index(subnetworks, subnetwork_index):
        if not isinstance(subnetwork_index, int) or subnetwork_index < 0 or subnetwork_index >= len(subnetworks):
            raise MosaicSubnetworkException("There is no Subnetwork on position {}.".format(subnetwork_index))

    @staticmethod
    def to_json_ready(subnetworks):
        """
        :return: a JSON serializable representation of the given Subnetworks, as expected by the web UI
        """
        return [{'name': subnetwork.name, 'node_indices': list(subnetwork.node_indices)}
                for subnetwork in subnetworks]
