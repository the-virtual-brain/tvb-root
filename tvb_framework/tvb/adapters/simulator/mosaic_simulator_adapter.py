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
Adapter and builder linking :class:`MosaicSimulatorAdapterModel` to
:class:`tvb.simulator.mosaic.simulator.Simulator`.
"""

import json
import re

import numpy as np

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.adapters.datatypes.db.mosaic_network import MosaicNetworkIndex
from tvb.adapters.datatypes.db.time_series import TimeSeriesIndex
from tvb.basic.neotraits.api import Final, NArray
from tvb.core.adapters.abcadapter import ABCAdapter, ABCAdapterForm
from tvb.core.adapters.exceptions import InvalidParameterException, LaunchException
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel
from tvb.core.neocom import h5
from tvb.core.neotraits.forms import FloatField, TraitDataTypeSelectField
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
import tvb.simulator.coupling as tvb_coupling
import tvb.simulator.integrators as tvb_integrators
from tvb.simulator.integrators import IntegratorStochastic
from tvb.simulator.models import ModelsEnum
import tvb.simulator.monitors as tvb_monitors
from tvb.simulator.mosaic.coupling import from_classic_coupling
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
from tvb.simulator.mosaic.stimulus import Stim
from tvb.simulator.noise import Additive

_STOCHASTIC_PROMOTION = {
    'HeunDeterministic': 'HeunStochastic',
    'EulerDeterministic': 'EulerStochastic',
    'VODE': 'VODEStochastic',
    'Dopri5': 'Dopri5Stochastic',
    'Dop853': 'Dop853Stochastic',
}

_MONITOR_CLASSES = {
    'TemporalAverage': tvb_monitors.TemporalAverage,
    'Raw': tvb_monitors.Raw,
    'SubSample': tvb_monitors.SubSample,
    'BalloonWindkessel': tvb_monitors.BalloonWindkessel,
    'Bold': tvb_monitors.Bold,
}


def _resolve_model_class(model_name):
    if model_name in ModelsEnum.__members__ and ModelsEnum[model_name] != ModelsEnum.BASE_MODEL:
        cls = ModelsEnum[model_name].get_class()
        if cls is not None:
            return cls
    for enum_item in ModelsEnum:
        if enum_item != ModelsEnum.BASE_MODEL and enum_item.value == model_name:
            cls = enum_item.get_class()
            if cls is not None:
                return cls
    raise InvalidParameterException("Unsupported Mosaic model class: {}".format(model_name))


def _apply_model_params(model, params):
    if not params:
        return model
    cls = type(model)
    for key, val in params.items():
        if key not in cls.declarative_attrs:
            continue
        attr_def = getattr(cls, key, None)
        if attr_def is None or isinstance(attr_def, Final):
            continue
        if isinstance(attr_def, NArray):
            setattr(model, key, np.asarray(val, dtype=getattr(attr_def, 'dtype', np.float64)))
        else:
            setattr(model, key, val)
    return model


def _sanitize_subnet_name(name, index, used_names):
    """Ensure subnetwork names are valid unique Python identifiers for ``NetworkSet.States``."""
    base = re.sub(r'[^0-9a-zA-Z_]', '_', (name or '').strip())
    if not base or base[0].isdigit():
        base = 'subnet_{}'.format(index) if not base else 's_' + base
    candidate = base
    suffix = 1
    while candidate in used_names:
        candidate = '{}_{}'.format(base, suffix)
        suffix += 1
    used_names.add(candidate)
    return candidate


def _build_integrator(integrator_class_name, dt, noise_nsig):
    nsig = float(noise_nsig or 0.0)
    resolved_name = integrator_class_name or 'HeunDeterministic'
    if nsig > 0.0 and resolved_name in _STOCHASTIC_PROMOTION:
        resolved_name = _STOCHASTIC_PROMOTION[resolved_name]
    cls = getattr(tvb_integrators, resolved_name, None)
    if cls is None or not issubclass(cls, tvb_integrators.Integrator):
        raise InvalidParameterException("Unsupported Mosaic integrator class: {}".format(resolved_name))
    kwargs = {'dt': float(dt)}
    if issubclass(cls, IntegratorStochastic):
        kwargs['noise'] = Additive(nsig=np.array([nsig], dtype=np.float64))
    return cls(**kwargs)


def _build_coupling(coupling_class_name, a_value):
    name = coupling_class_name or 'Linear'
    cls = getattr(tvb_coupling, name, None)
    if cls is None or not issubclass(cls, tvb_coupling.Coupling):
        raise InvalidParameterException("Unsupported Mosaic coupling class: {}".format(name))
    kwargs = {}
    if 'a' in cls.declarative_attrs:
        kwargs['a'] = np.array([float(a_value)], dtype=np.float64)
    return from_classic_coupling(cls(**kwargs))


def _build_monitors(view_model):
    configs = list(view_model.monitors_config or [])
    if not configs:
        configs = [{
            'kind': view_model.monitor_kind or 'TemporalAverage',
            'period': float(view_model.monitor_period),
        }]

    monitors = []
    for cfg in configs:
        kind = cfg.get('kind') or 'TemporalAverage'
        mon_cls = _MONITOR_CLASSES.get(kind)
        if mon_cls is None:
            raise InvalidParameterException("Unsupported Mosaic monitor class: {}".format(kind))
        if mon_cls is tvb_monitors.Raw:
            monitors.append(mon_cls())
        else:
            period = float(cfg.get('period', view_model.monitor_period))
            if period <= 0.0:
                raise InvalidParameterException("Monitor period must be positive (got {})".format(period))
            if period > float(view_model.simulation_length):
                raise InvalidParameterException(
                    "Sampling period for monitors can not be bigger than the simulation length!"
                )
            monitors.append(mon_cls(period=period))
    return monitors


def build_mosaic_simulation(view_model, connectivity):
    # type: (MosaicSimulatorAdapterModel, object) -> MosaicSimulator
    """
    Translate a :class:`MosaicSimulatorAdapterModel` and loaded :class:`Connectivity`
    into an unconfigured :class:`tvb.simulator.mosaic.simulator.Simulator`.
    """
    if not view_model.subnetworks:
        raise InvalidParameterException("At least one Subnetwork is required for Mosaic simulation.")

    subnetwork_specs = []
    intra_couplings = {}
    used_names = set()
    for idx, sn_vm in enumerate(view_model.subnetworks):
        safe_name = _sanitize_subnet_name(sn_vm.name, idx, used_names)
        model_cls = _resolve_model_class(sn_vm.model_class or 'Generic2dOscillator')
        model = _apply_model_params(model_cls(), sn_vm.model_params or {})
        scheme = _build_integrator(sn_vm.integrator_class, sn_vm.integrator_dt, sn_vm.noise_nsig)
        intra_couplings[safe_name] = _build_coupling(sn_vm.intra_coupling_class, sn_vm.intra_coupling_a)

        entry = {
            'name': safe_name,
            'node_indices': list(sn_vm.node_indices),
            'model': model,
            'scheme': scheme,
        }
        stim_amp = float(sn_vm.stimulus_amp or 0.0)
        if abs(stim_amp) > 0.0:
            pulse = PulseTrain(parameters={
                'amp': stim_amp,
                'onset': float(sn_vm.stimulus_onset),
                'tau': float(sn_vm.stimulus_duration),
                'T': float(sn_vm.stimulus_period),
            })
            pat = StimuliRegion.from_weights(
                np.ones(len(sn_vm.node_indices), dtype=np.float64),
                pulse,
            )
            entry['stimuli'] = [Stim(stimulus=pat, target_cvar=np.array([0], dtype=np.int_))]
        subnetwork_specs.append(entry)

    inter_coupling = _build_coupling(view_model.inter_coupling_class, view_model.inter_coupling_a)
    net = NetworkSet.from_connectivity(
        connectivity,
        subnetwork_specs,
        conduction_speed=float(view_model.conduction_speed),
        intra_coupling=intra_couplings,
        inter_coupling=inter_coupling,
    )
    for sn, sn_vm in zip(net.subnets, view_model.subnetworks):
        for proj in sn.projections:
            proj.scale = float(sn_vm.intra_scale)
    for proj in net.projections:
        proj.scale = float(view_model.inter_scale)

    backend = (view_model.backend or 'cpp').strip()
    rng_mode = (view_model.rng_mode or ('philox' if backend == 'cpp' else 'numpy')).strip()
    if backend == 'python' and rng_mode == 'philox':
        rng_mode = 'numpy'

    monitors = _build_monitors(view_model)
    sim = MosaicSimulator(
        nets=net,
        monitors=monitors,
        simulation_length=float(view_model.simulation_length),
        backend=backend,
        rng_mode=rng_mode,
    )
    return sim


class MosaicSimulatorAdapterForm(ABCAdapterForm):

    def __init__(self):
        super(MosaicSimulatorAdapterForm, self).__init__()
        self.connectivity = TraitDataTypeSelectField(
            MosaicSimulatorAdapterModel.connectivity,
            name=self.get_input_name(),
            conditions=self.get_filters(),
        )
        self.conduction_speed = FloatField(MosaicSimulatorAdapterModel.conduction_speed)
        self.ordered_fields = (self.connectivity, self.conduction_speed)

    def fill_from_trait(self, trait):
        if getattr(trait, 'connectivity', None) is not None:
            self.connectivity.data = trait.connectivity.hex
        self.conduction_speed.data = trait.conduction_speed

    def fill_trait(self, datatype):
        datatype.connectivity = self.connectivity.value
        datatype.conduction_speed = self.conduction_speed.value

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
    Interface between :class:`tvb.simulator.mosaic.simulator.Simulator` and TVB Framework.
    """

    _ui_name = "Mosaic Simulation Core"
    algorithm = None

    def __init__(self):
        super(MosaicSimulatorAdapter, self).__init__()
        self._connectivity = None

    def get_form_class(self):
        return MosaicSimulatorAdapterForm

    def get_output(self):
        return [MosaicNetworkIndex, TimeSeriesIndex]

    def configure(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> None
        if view_model.simulation_length is None or float(view_model.simulation_length) <= 0.0:
            raise LaunchException("simulation_length must be strictly positive.")
        if view_model.connectivity is None:
            raise LaunchException("Connectivity must be set before configuring MosaicSimulatorAdapter.")
        self._connectivity = self._load_traited_checked(
            view_model.connectivity, expected_cls=ConnectivityIndex, field_label="Connectivity"
        )
        if not isinstance(self._connectivity, Connectivity):
            raise LaunchException(
                "Resolved connectivity is not a Connectivity instance (got {}).".format(type(self._connectivity))
            )
        try:
            self.algorithm = build_mosaic_simulation(view_model, self._connectivity)
        except InvalidParameterException:
            raise
        except Exception as err:
            raise LaunchException("Failed to configure Mosaic simulation: {}".format(err), err)

    def get_required_memory_size(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> int
        if self.algorithm is None:
            return 1024 * 1024
        total_bytes = 0
        for sn in self.algorithm.nets.subnets:
            nvar = int(sn.model.nvar)
            nnodes = int(sn.nnodes)
            nmodes = int(sn.model.number_of_modes)
            total_bytes += nvar * nnodes * nmodes * 8 * 4
            for proj in sn.projections:
                buf_len = max(1, int(getattr(proj, 'max_delay', 2)) + 1)
                total_bytes += nvar * nnodes * nmodes * buf_len * 8
        for proj in self.algorithm.nets.projections:
            buf_len = max(1, int(getattr(proj, 'max_delay', 2)) + 1)
            src = proj.source
            total_bytes += int(src.model.nvar) * int(src.nnodes) * int(src.model.number_of_modes) * buf_len * 8
        return int(max(total_bytes, 1024))

    def get_required_disk_size(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> int
        if self.algorithm is None:
            return 1024
        total_nodes = sum(int(sn.nnodes) for sn in self.algorithm.nets.subnets)
        total_vois = (
            len(self.algorithm.nets.subnets[0].model.variables_of_interest)
            if self.algorithm.nets._is_merged_mode()
            else sum(len(sn.model.variables_of_interest) for sn in self.algorithm.nets.subnets)
        )
        min_dt = min((float(sn.scheme.dt) for sn in self.algorithm.nets.subnets), default=1.0) or 1.0
        est_bytes = 0
        for mon in self.algorithm.monitors:
            raw_period = getattr(mon, 'period', None)
            if isinstance(mon, tvb_monitors.Raw) or raw_period is None or float(raw_period) <= 0.0:
                period = min_dt
            else:
                period = float(raw_period)
            n_steps = max(1, int(float(view_model.simulation_length) / max(period, 1e-6)))
            est_bytes += n_steps * total_vois * total_nodes * 8
        return int(max(est_bytes // 1024, 1))

    def get_execution_time_approximation(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> int
        if self.algorithm is None:
            return 1
        min_dt = min(float(sn.scheme.dt) for sn in self.algorithm.nets.subnets) or 0.1
        total_nodes = sum(int(sn.nnodes) for sn in self.algorithm.nets.subnets)
        est = 6.57e-6 * total_nodes * float(view_model.simulation_length) / min_dt
        return int(max(est, 1))

    def _voi_labels(self):
        nets = self.algorithm.nets
        if nets._is_merged_mode():
            return list(nets.subnets[0].model.variables_of_interest)
        return [
            "{}:{}".format(sn.name, voi)
            for sn in nets.subnets
            for voi in sn.model.variables_of_interest
        ]

    def launch(self, view_model):
        # type: (MosaicSimulatorAdapterModel) -> list
        if self.algorithm is None:
            self.configure(view_model)

        if getattr(view_model, 'simulation_name', None) and not self.generic_attributes.user_tag_1:
            self.generic_attributes.user_tag_1 = str(view_model.simulation_name)

        try:
            self.algorithm.configure()
            outputs = self.algorithm.run()
        except LaunchException:
            raise
        except Exception as err:
            raise LaunchException("Mosaic simulation execution failed: {}".format(err), err)

        net = self.algorithm.nets
        net.connectivity = self._connectivity
        network_index = h5.store_complete_to_dir(net, self.get_storage_path(), self.generic_attributes)

        results = [network_index]
        voi_labels = self._voi_labels()
        total_nodes = sum(int(sn.nnodes) for sn in net.subnets)

        for monitor, (t_out, d_out) in zip(self.algorithm.monitors, outputs):
            ts = monitor.create_time_series(self._connectivity)
            t_arr = np.asarray(t_out, dtype=np.float64)
            d_arr = np.asarray(d_out, dtype=np.float64)
            if d_arr.ndim < 2 or d_arr.size == 0:
                n_voi_fallback = max(1, len(voi_labels))
                d_arr = np.empty((0, n_voi_fallback, max(1, total_nodes), 1), dtype=np.float64)
            if not ts.sample_period or ts.sample_period <= 0.0:
                min_dt = min(float(sn.scheme.dt) for sn in net.subnets)
                ts.sample_period = float(t_arr[1] - t_arr[0]) if t_arr.size >= 2 else min_dt
            ts.start_time = float(t_arr[0]) if t_arr.size > 0 else 0.0

            state_var_dim = ts.labels_ordering[1]
            n_vars_out = int(d_arr.shape[1])
            if len(voi_labels) == n_vars_out:
                ts.labels_dimensions[state_var_dim] = list(voi_labels)
            else:
                ts.labels_dimensions[state_var_dim] = ["var_{}".format(i) for i in range(n_vars_out)]

            ts_index_class = h5.REGISTRY.get_index_for_datatype(type(ts))
            ts_index = ts_index_class()
            ts_index.fill_from_has_traits(ts)
            ts_index.data_ndim = 4
            ts_index.state = 'INTERMEDIATE'
            ts_index.labels_dimensions = json.dumps(ts.labels_dimensions)
            if view_model.simulation_name:
                ts_index.user_tag_1 = str(view_model.simulation_name)

            ts_h5_class = h5.REGISTRY.get_h5file_for_datatype(type(ts))
            ts_h5_path = h5.path_by_dir(self.get_storage_path(), ts_h5_class, ts.gid)
            with ts_h5_class(ts_h5_path) as ts_h5:
                ts_h5.store(ts, scalars_only=True, store_references=False)
                ts_h5.sample_rate.store(ts.sample_rate)
                ts_h5.nr_dimensions.store(ts_index.data_ndim)
                ts_h5.store_generic_attributes(self.generic_attributes)
                ts_h5.store_references(ts)
                if t_arr.size > 0 and d_arr.shape[0] > 0:
                    ts_h5.write_time_slice(t_arr)
                    ts_h5.write_data_slice(d_arr)

            ts_index.fill_shape(d_arr.shape)
            results.append(ts_index)

        return results
