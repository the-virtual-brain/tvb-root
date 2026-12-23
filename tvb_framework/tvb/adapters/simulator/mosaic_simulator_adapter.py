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
Adapter running a Mosaic simulation: it maps the :class:`MosaicSimulatorAdapterModel` gathered by the
Mosaic Simulator page onto ``tvb.simulator.mosaic.Simulator``, runs it and stores one TimeSeries for every
global Monitor, plus the SimulationHistory closing the run.

.. moduleauthor:: TVB Team
"""

import json
from types import SimpleNamespace

import numpy

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.adapters.datatypes.db.simulation_history import SimulationHistoryIndex
from tvb.adapters.datatypes.db.time_series import TimeSeriesIndex
from tvb.adapters.simulator.simulator_adapter import try_load_region_mappings
from tvb.core.adapters.abcadapter import ABCAdapter, ABCAdapterForm
from tvb.core.adapters.exceptions import InvalidParameterException, LaunchException
from tvb.core.entities.file.simulator.simulation_history_h5 import SimulationHistory
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel
from tvb.core.neocom import h5
from tvb.core.neotraits.forms import TraitDataTypeSelectField
from tvb.core.services.mosaic_simulator_service import MosaicSimulatorService, MosaicSubnetworkException
from tvb.simulator.mosaic import Simulator as MosaicSimulator
from tvb.simulator.monitors import GlobalAverage, Projection, Raw, SpatialAverage


class MosaicSimulatorAdapterForm(ABCAdapterForm):
    """
    The Mosaic simulation is configured by the Mosaic Simulator page, never through this form. It is here
    because every adapter has to declare one, and it names the Connectivity as the adapter's input.
    """

    def __init__(self):
        super(MosaicSimulatorAdapterForm, self).__init__()
        self.connectivity = TraitDataTypeSelectField(MosaicSimulatorAdapterModel.connectivity,
                                                     name=self.get_input_name(), conditions=self.get_filters())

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


class MosaicSimulatorAdapter(ABCAdapter):
    """
    Interface between the Mosaic Simulator of tvb_library and the Framework.
    """
    _ui_name = "Mosaic Simulation Core"

    # rough seconds per node, variable and integration step, as the classic SimulatorAdapter estimates
    TIME_PER_NODE_STEP = 6.57e-06

    def __init__(self):
        super(MosaicSimulatorAdapter, self).__init__()
        self.algorithm = None
        self.connectivity = None
        self.subnetworks = None

    def get_form_class(self):
        return MosaicSimulatorAdapterForm

    def get_output(self):
        return [TimeSeriesIndex, SimulationHistoryIndex]

    def configure(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> None
        """
        Build the library Mosaic Simulator the configuration describes: its NetworkSet, through the same
        MosaicSimulatorService translation the Mosaic Simulator page previews, and its global Monitors.
        """
        self.connectivity = self.load_traited_by_gid(view_model.connectivity)
        self.subnetworks = view_model.subnetworks

        try:
            MosaicSimulatorService.validate_monitors_for_layout(view_model.subnetworks, view_model.monitors)
            nets = MosaicSimulatorService.build_network_set(self.connectivity, view_model.subnetworks,
                                                            view_model.dt, view_model.projections)
            monitors = [self.view_model_to_has_traits(monitor) for monitor in view_model.monitors]
            for monitor in monitors:
                self._configure_monitor(monitor, nets, view_model.dt)
            self.algorithm = MosaicSimulator(nets=nets, monitors=monitors,
                                             simulation_length=view_model.simulation_length)
        except MosaicSubnetworkException as excep:
            raise LaunchException(str(excep))
        except ValueError as excep:
            raise LaunchException("Failed to configure the Mosaic simulation: {}".format(excep))

    def _configure_monitor(self, monitor, nets, dt):
        """
        ``tvb.simulator.mosaic.Simulator`` never calls ``Monitor.config_for_sim``, which is what builds
        the averaging matrix of a Spatial average and the lead field of an EEG, MEG or iEEG Monitor. These
        Monitors are given what that call reads from a classic Simulator: the Connectivity, the shared step
        size and the variables of interest every Subnetwork watches (they are refused unless all of them
        watch as many, so the first one stands for all).
        """
        if isinstance(monitor, Raw):
            # Raw records every integration step; the classic config_for_sim says so on its period, which
            # becomes the TimeSeries sample period
            monitor.period = dt
            return
        if not isinstance(monitor, (SpatialAverage, Projection)):
            return
        host = SimpleNamespace(connectivity=self.connectivity, surface=None,
                               number_of_nodes=self.connectivity.number_of_regions,
                               integrator=SimpleNamespace(dt=dt),
                               model=SimpleNamespace(
                                   variables_of_interest=nets.subnets[0].model.variables_of_interest))
        monitor.config_for_sim(host)

    # ---------------------------------------------------------------- Resource estimates

    def _number_of_variables(self):
        layout = MosaicSimulatorService.output_layout(self.subnetworks)
        return layout['variables']

    def _number_of_samples(self, monitor):
        return int(self.algorithm.simulation_length / max(monitor.period, self.algorithm._dt0)) + 1

    def get_required_memory_size(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> int
        """
        The Mosaic Simulator keeps every recorded sample in memory until the run ends, so the recorded
        output is what dominates.
        """
        return int(self.get_required_disk_size(view_model) * 2 ** 10)

    def get_required_disk_size(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> int
        """
        :return: the size of the recorded TimeSeries, in kB: an upper bound, every Monitor being counted as
                 recording every region
        """
        nodes = self.connectivity.number_of_regions
        variables = self._number_of_variables()
        samples = sum(self._number_of_samples(monitor) for monitor in self.algorithm.monitors)
        return int(samples * variables * nodes * numpy.dtype(numpy.float64).itemsize / 2 ** 10)

    def get_execution_time_approximation(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> int
        steps = self.algorithm.simulation_length / self.algorithm._dt0
        nvar = sum(subnet.model.nvar * subnet.nnodes for subnet in self.algorithm.nets.subnets)
        return max(int(self.TIME_PER_NODE_STEP * nvar * steps), 1)

    # ---------------------------------------------------------------- Launch

    def launch(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> [TimeSeriesIndex, SimulationHistoryIndex]
        """
        Run the Mosaic simulation and store what every global Monitor recorded, as a TimeSeries, followed by
        the SimulationHistory closing the run.
        """
        for monitor in self.algorithm.monitors:
            if monitor.period > view_model.simulation_length:
                raise InvalidParameterException("Sampling period for monitors can not be bigger "
                                                "than the simulation length!")

        self.log.debug("Starting the Mosaic simulation...")
        results = self.algorithm.run()
        self.log.debug("Mosaic simulation completed, storing its TimeSeries...")

        region_map, region_volume_map = try_load_region_mappings(self.connectivity.gid.hex,
                                                                 self.current_project_id)
        labels = self.state_variable_labels(self.subnetworks, self.algorithm.nets._is_merged_mode())

        indexes = []
        for monitor, (times, data) in zip(self.algorithm.monitors, results):
            data = self._to_connectivity_order(monitor, numpy.asarray(data))
            ts = monitor.create_time_series(self.connectivity, None, region_map, region_volume_map)
            ts.start_time = 0.0
            ts.labels_dimensions[ts.labels_ordering[1]] = labels
            indexes.append(self._store_time_series(ts, numpy.asarray(times), data))

        # a history per run of a group would say nothing about the group, which is why the classic
        # SimulatorAdapter stores none either
        if not self._is_group_launch():
            indexes.append(self._store_simulation_history())

        self.log.debug("%s: Mosaic simulation finished!" % str(self))
        return indexes

    def _to_connectivity_order(self, monitor, data):
        """
        When the Subnetworks watch different numbers of variables, ``NetworkSet.observe`` concatenates
        their nodes Subnetwork after Subnetwork; put those back on their Connectivity positions, so the
        result is a region TimeSeries like any other. Monitors averaging over the nodes have no node axis
        left to reorder, and the ones mapping nodes through a matrix are refused in that case.
        """
        if self.algorithm.nets._is_merged_mode() or isinstance(monitor, GlobalAverage):
            return data
        concatenated_order = numpy.concatenate([subnet.node_indices for subnet in self.algorithm.nets.subnets])
        ordered = numpy.empty_like(data)
        ordered[:, :, concatenated_order, :] = data
        return ordered

    @staticmethod
    def state_variable_labels(subnetworks, is_merged):
        """
        :return: the labels of the recorded variables. When every Subnetwork watches as many variables, the
                 Subnetworks share each slot, which is labelled by its variable names: one, or all of them
                 joined by ' / ' when they differ. Otherwise every Subnetwork's variables get their own slots,
                 labelled '<Subnetwork>.<variable>'.
        """
        if is_merged:
            labels = []
            for slot in zip(*[subnetwork.dynamics.model.variables_of_interest for subnetwork in subnetworks]):
                names = list(dict.fromkeys(str(name) for name in slot))
                labels.append(' / '.join(names))
            return labels
        return ['{}.{}'.format(subnetwork.name, variable) for subnetwork in subnetworks
                for variable in subnetwork.dynamics.model.variables_of_interest]

    def _store_simulation_history(self):
        """
        Close the run with a SimulationHistory, the way the classic SimulatorAdapter closes its own: a result
        of the operation like the recordings, listed among them, but kept out of the Relevant view.

        ``tvb.simulator.mosaic.Simulator`` keeps the state of a run to itself - it belongs to the Subnetworks
        and is never returned - so what is recorded here is what the run does leave behind: the step it
        reached and the buffer every global Monitor was recording through.
        """
        simulation_history = SimulationHistory()
        simulation_history.current_step = int(numpy.ceil(self.algorithm.simulation_length / self.algorithm._dt0))

        monitor_names = []
        for i, monitor in enumerate(self.algorithm.monitors):
            setattr(simulation_history, "monitor_stock_" + str(i + 1), monitor._stock)
            monitor_names.append(type(monitor).__name__)
        simulation_history.monitor_names = monitor_names

        # stored invisible, so that it stays out of the Relevant view the way the classic one does, and with
        # its attributes marked fixed so that the visible ones of the operation are not written over them
        self.generic_attributes.visible = False
        history_index = h5.store_complete_to_dir(simulation_history, self.get_storage_path(),
                                                 self.generic_attributes)
        self.generic_attributes.visible = True
        history_index.fixed_generic_attributes = True
        return history_index

    def _store_time_series(self, ts, times, data):
        """
        Store one Monitor's recording in the TimeSeries H5 file of this operation, and fill its index.
        """
        ts_index_class = h5.REGISTRY.get_index_for_datatype(type(ts))
        ts_index = ts_index_class()
        ts_index.fill_from_has_traits(ts)
        ts_index.data_ndim = 4
        ts_index.state = 'INTERMEDIATE'
        ts_index.labels_dimensions = json.dumps(ts.labels_dimensions)

        ts_h5_class = h5.REGISTRY.get_h5file_for_datatype(type(ts))
        ts_h5_path = h5.path_by_dir(self.get_storage_path(), ts_h5_class, ts.gid)
        self.log.info("Generating Timeseries at: {}".format(ts_h5_path))
        with ts_h5_class(ts_h5_path) as ts_h5:
            ts_h5.store(ts, scalars_only=True, store_references=False)
            ts_h5.sample_rate.store(ts.sample_rate)
            ts_h5.nr_dimensions.store(ts_index.data_ndim)
            ts_h5.store_generic_attributes(self.generic_attributes)
            ts_h5.store_references(ts)
            ts_h5.write_time_slice(times)
            ts_h5.write_data_slice(data)
            ts_index.fill_shape(ts_h5.read_data_shape())
        return ts_index
