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
from markupsafe import escape

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.basic.neotraits.api import Attr, Float
from tvb.core.adapters.abcadapter import ABCAdapterForm
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel, MosaicSubnetworkViewModel
from tvb.core.neotraits.forms import DynamicSelectField, FloatField, StrField, TraitDataTypeSelectField
from tvb.simulator.models import ModelsEnum

MODEL_CHOICES = tuple(model.value for model in ModelsEnum if model != ModelsEnum.BASE_MODEL)
INTEGRATOR_CHOICES = (
    'HeunDeterministic',
    'HeunStochastic',
    'EulerDeterministic',
    'EulerStochastic',
    'RungeKutta4thOrderDeterministic',
    'Identity',
    'VODE',
    'VODEStochastic',
    'Dopri5',
    'Dopri5Stochastic',
    'Dop853',
    'Dop853Stochastic',
)
COUPLING_CHOICES = (
    'Linear',
    'Scaling',
    'Sigmoidal',
    'SigmoidalJansenRit',
    'Kuramoto',
    'Difference',
    'HyperbolicTangent',
    'PreSigmoidal',
)
MONITOR_CHOICES = (
    'TemporalAverage',
    'Raw',
    'SubSample',
    'BalloonWindkessel',
    'Bold',
)
BACKEND_CHOICES = ('cpp', 'python')
RNG_MODE_CHOICES = ('philox', 'numpy')


class MosaicConnectivityFragment(ABCAdapterForm):

    def __init__(self):
        super(MosaicConnectivityFragment, self).__init__()
        self.connectivity = TraitDataTypeSelectField(
            MosaicSimulatorAdapterModel.connectivity,
            name=self.get_input_name(),
            conditions=self.get_filters(),
        )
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


class MosaicModelsFragment(ABCAdapterForm):
    """
    Step 3: Configure per-subnetwork neural mass model, parameters JSON, integrator, dt, and additive noise.
    """

    def __init__(self, subnetworks=None):
        super(MosaicModelsFragment, self).__init__()
        self._subnetwork_count = len(subnetworks or [])
        self.subnetwork_groups = []
        self.global_fields = ()
        all_fields = []

        for idx, sn in enumerate(subnetworks or []):
            prefix = 'sn_{}_'.format(idx)
            sn_label = sn.name
            safe_sn_label = escape(sn_label)

            model_attr = Attr(
                field_type=str,
                default=sn.model_class or 'Generic2dOscillator',
                label='{} Model'.format(sn_label),
                doc='Local neural mass model for {}'.format(safe_sn_label),
            )
            model_field = DynamicSelectField(
                model_attr,
                name=prefix + 'model_class',
                choices=MODEL_CHOICES,
                display_none_choice=False,
            )

            params_attr = Attr(
                field_type=str,
                default=json.dumps(sn.model_params or {}),
                required=False,
                label='{} Model Params (JSON)'.format(sn_label),
                doc='Optional JSON object overriding model parameters for {}'.format(safe_sn_label),
            )
            params_field = StrField(params_attr, name=prefix + 'model_params')

            integrator_attr = Attr(
                field_type=str,
                default=sn.integrator_class or 'HeunDeterministic',
                label='{} Integrator'.format(sn_label),
                doc='Integration scheme for {}'.format(safe_sn_label),
            )
            integrator_field = DynamicSelectField(
                integrator_attr,
                name=prefix + 'integrator_class',
                choices=INTEGRATOR_CHOICES,
                display_none_choice=False,
            )

            dt_attr = Float(
                default=float(sn.integrator_dt),
                label='{} dt (ms)'.format(sn_label),
                doc='Integration time step in ms for {}'.format(safe_sn_label),
            )
            dt_field = FloatField(dt_attr, name=prefix + 'integrator_dt')

            nsig_attr = Float(
                default=float(sn.noise_nsig),
                label='{} Noise nsig'.format(sn_label),
                doc='Additive noise standard deviation (0 for deterministic) for {}'.format(safe_sn_label),
            )
            nsig_field = FloatField(nsig_attr, name=prefix + 'noise_nsig')

            group_fields = (model_field, params_field, integrator_field, dt_field, nsig_field)
            for field in group_fields:
                setattr(self, field.name, field)
            all_fields.extend(group_fields)
            self.subnetwork_groups.append({'name': sn_label, 'index': idx, 'fields': group_fields})

        self.ordered_fields = tuple(all_fields)

    def validate(self):
        valid = super(MosaicModelsFragment, self).validate()
        for idx in range(self._subnetwork_count):
            prefix = 'sn_{}_'.format(idx)
            params_field = getattr(self, prefix + 'model_params')
            raw_params = (params_field.data or '').strip()
            if raw_params:
                try:
                    parsed = json.loads(raw_params)
                    if not isinstance(parsed, dict):
                        params_field.errors.append('Model parameters must be a JSON object.')
                        valid = False
                except ValueError as err:
                    params_field.errors.append('Invalid JSON: {}'.format(err))
                    valid = False

            dt_field = getattr(self, prefix + 'integrator_dt')
            if dt_field.data is None or float(dt_field.data) <= 0.0:
                dt_field.errors.append('Integration step dt must be positive.')
                valid = False

            nsig_field = getattr(self, prefix + 'noise_nsig')
            if nsig_field.data is None or float(nsig_field.data) < 0.0:
                nsig_field.errors.append('Noise standard deviation cannot be negative.')
                valid = False
        return valid

    def fill_from_trait(self, trait):
        for idx, sn in enumerate(getattr(trait, 'subnetworks', None) or []):
            if idx >= self._subnetwork_count:
                break
            prefix = 'sn_{}_'.format(idx)
            getattr(self, prefix + 'model_class').data = sn.model_class or 'Generic2dOscillator'
            getattr(self, prefix + 'model_params').data = json.dumps(sn.model_params or {})
            getattr(self, prefix + 'integrator_class').data = sn.integrator_class or 'HeunDeterministic'
            getattr(self, prefix + 'integrator_dt').data = float(sn.integrator_dt)
            getattr(self, prefix + 'noise_nsig').data = float(sn.noise_nsig)

    def fill_trait(self, datatype):
        for idx, sn in enumerate(getattr(datatype, 'subnetworks', None) or []):
            if idx >= self._subnetwork_count:
                break
            prefix = 'sn_{}_'.format(idx)
            sn.model_class = getattr(self, prefix + 'model_class').value
            raw_params = (getattr(self, prefix + 'model_params').value or '').strip()
            sn.model_params = json.loads(raw_params) if raw_params else {}
            sn.integrator_class = getattr(self, prefix + 'integrator_class').value
            sn.integrator_dt = float(getattr(self, prefix + 'integrator_dt').value)
            sn.noise_nsig = float(getattr(self, prefix + 'noise_nsig').value)

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel


class MosaicProjectionsFragment(ABCAdapterForm):
    """
    Step 4: Configure conduction speed, inter-subnetwork coupling, intra-subnetwork coupling, and stimuli.
    """

    def __init__(self, subnetworks=None):
        super(MosaicProjectionsFragment, self).__init__()
        self._subnetwork_count = len(subnetworks or [])

        self.conduction_speed = FloatField(MosaicSimulatorAdapterModel.conduction_speed, name='conduction_speed')
        self.inter_coupling_class = DynamicSelectField(
            MosaicSimulatorAdapterModel.inter_coupling_class,
            name='inter_coupling_class',
            choices=COUPLING_CHOICES,
            display_none_choice=False,
        )
        self.inter_coupling_a = FloatField(MosaicSimulatorAdapterModel.inter_coupling_a, name='inter_coupling_a')
        self.inter_scale = FloatField(MosaicSimulatorAdapterModel.inter_scale, name='inter_scale')

        self.global_fields = (
            self.conduction_speed,
            self.inter_coupling_class,
            self.inter_coupling_a,
            self.inter_scale,
        )
        self.subnetwork_groups = []
        all_fields = list(self.global_fields)

        for idx, sn in enumerate(subnetworks or []):
            prefix = 'sn_{}_'.format(idx)
            sn_label = sn.name

            intra_cls = DynamicSelectField(
                Attr(field_type=str, default=sn.intra_coupling_class or 'Linear', label='{} Intra Coupling'.format(sn_label)),
                name=prefix + 'intra_coupling_class',
                choices=COUPLING_CHOICES,
                display_none_choice=False,
            )
            intra_a = FloatField(
                Float(default=float(sn.intra_coupling_a), label='{} Intra Coupling a'.format(sn_label)),
                name=prefix + 'intra_coupling_a',
            )
            intra_scale = FloatField(
                Float(default=float(sn.intra_scale), label='{} Intra Scale'.format(sn_label)),
                name=prefix + 'intra_scale',
            )
            stim_amp = FloatField(
                Float(default=float(sn.stimulus_amp), label='{} Stimulus Amp'.format(sn_label)),
                name=prefix + 'stimulus_amp',
            )
            stim_onset = FloatField(
                Float(default=float(sn.stimulus_onset), label='{} Stimulus Onset (ms)'.format(sn_label)),
                name=prefix + 'stimulus_onset',
            )
            stim_dur = FloatField(
                Float(default=float(sn.stimulus_duration), label='{} Stimulus Width (ms)'.format(sn_label)),
                name=prefix + 'stimulus_duration',
            )
            stim_period = FloatField(
                Float(default=float(sn.stimulus_period), label='{} Stimulus Period (ms)'.format(sn_label)),
                name=prefix + 'stimulus_period',
            )

            group_fields = (intra_cls, intra_a, intra_scale, stim_amp, stim_onset, stim_dur, stim_period)
            for field in group_fields:
                setattr(self, field.name, field)
            all_fields.extend(group_fields)
            self.subnetwork_groups.append({'name': sn_label, 'index': idx, 'fields': group_fields})

        self.ordered_fields = tuple(all_fields)

    def validate(self):
        valid = super(MosaicProjectionsFragment, self).validate()
        if self.conduction_speed.data is None or float(self.conduction_speed.data) <= 0.0:
            self.conduction_speed.errors.append('Conduction speed must be positive.')
            valid = False
        for idx in range(self._subnetwork_count):
            prefix = 'sn_{}_'.format(idx)
            amp = float(getattr(self, prefix + 'stimulus_amp').data or 0.0)
            if abs(amp) > 0.0:
                dur_field = getattr(self, prefix + 'stimulus_duration')
                per_field = getattr(self, prefix + 'stimulus_period')
                if dur_field.data is None or float(dur_field.data) <= 0.0:
                    dur_field.errors.append('Stimulus duration must be positive when stimulus is enabled.')
                    valid = False
                if per_field.data is None or float(per_field.data) <= 0.0:
                    per_field.errors.append('Stimulus period must be positive when stimulus is enabled.')
                    valid = False
        return valid

    def fill_from_trait(self, trait):
        self.conduction_speed.data = float(trait.conduction_speed)
        self.inter_coupling_class.data = trait.inter_coupling_class or 'Linear'
        self.inter_coupling_a.data = float(trait.inter_coupling_a)
        self.inter_scale.data = float(trait.inter_scale)
        for idx, sn in enumerate(getattr(trait, 'subnetworks', None) or []):
            if idx >= self._subnetwork_count:
                break
            prefix = 'sn_{}_'.format(idx)
            getattr(self, prefix + 'intra_coupling_class').data = sn.intra_coupling_class or 'Linear'
            getattr(self, prefix + 'intra_coupling_a').data = float(sn.intra_coupling_a)
            getattr(self, prefix + 'intra_scale').data = float(sn.intra_scale)
            getattr(self, prefix + 'stimulus_amp').data = float(sn.stimulus_amp)
            getattr(self, prefix + 'stimulus_onset').data = float(sn.stimulus_onset)
            getattr(self, prefix + 'stimulus_duration').data = float(sn.stimulus_duration)
            getattr(self, prefix + 'stimulus_period').data = float(sn.stimulus_period)

    def fill_trait(self, datatype):
        datatype.conduction_speed = float(self.conduction_speed.value)
        datatype.inter_coupling_class = self.inter_coupling_class.value
        datatype.inter_coupling_a = float(self.inter_coupling_a.value)
        datatype.inter_scale = float(self.inter_scale.value)
        for idx, sn in enumerate(getattr(datatype, 'subnetworks', None) or []):
            if idx >= self._subnetwork_count:
                break
            prefix = 'sn_{}_'.format(idx)
            sn.intra_coupling_class = getattr(self, prefix + 'intra_coupling_class').value
            sn.intra_coupling_a = float(getattr(self, prefix + 'intra_coupling_a').value)
            sn.intra_scale = float(getattr(self, prefix + 'intra_scale').value)
            sn.stimulus_amp = float(getattr(self, prefix + 'stimulus_amp').value)
            sn.stimulus_onset = float(getattr(self, prefix + 'stimulus_onset').value)
            sn.stimulus_duration = float(getattr(self, prefix + 'stimulus_duration').value)
            sn.stimulus_period = float(getattr(self, prefix + 'stimulus_period').value)

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel


class MosaicMonitorsFragment(ABCAdapterForm):
    """
    Step 5: Configure global monitor, execution backend, RNG mode, simulation length, and simulation name.
    """

    def __init__(self):
        super(MosaicMonitorsFragment, self).__init__()
        self.monitor_kind = DynamicSelectField(
            MosaicSimulatorAdapterModel.monitor_kind,
            name='monitor_kind',
            choices=MONITOR_CHOICES,
            display_none_choice=False,
        )
        self.monitor_period = FloatField(MosaicSimulatorAdapterModel.monitor_period, name='monitor_period')
        self.backend = DynamicSelectField(
            MosaicSimulatorAdapterModel.backend,
            name='backend',
            choices=BACKEND_CHOICES,
            display_none_choice=False,
        )
        self.rng_mode = DynamicSelectField(
            MosaicSimulatorAdapterModel.rng_mode,
            name='rng_mode',
            choices=RNG_MODE_CHOICES,
            display_none_choice=False,
        )
        self.simulation_length = FloatField(MosaicSimulatorAdapterModel.simulation_length, name='simulation_length')
        self.simulation_name = StrField(MosaicSimulatorAdapterModel.simulation_name, name='simulation_name')
        self.ordered_fields = (
            self.monitor_kind,
            self.monitor_period,
            self.backend,
            self.rng_mode,
            self.simulation_length,
            self.simulation_name,
        )

    def validate(self):
        valid = super(MosaicMonitorsFragment, self).validate()
        if self.simulation_length.data is None or float(self.simulation_length.data) <= 0.0:
            self.simulation_length.errors.append('Simulation length must be positive.')
            valid = False
        if self.monitor_kind.data != 'Raw':
            if self.monitor_period.data is None or float(self.monitor_period.data) <= 0.0:
                self.monitor_period.errors.append('Monitor sampling period must be positive.')
                valid = False
            elif self.simulation_length.data is not None and float(self.monitor_period.data) > float(self.simulation_length.data):
                self.monitor_period.errors.append('Monitor period cannot exceed simulation length.')
                valid = False
        return valid

    def fill_from_trait(self, trait):
        self.monitor_kind.data = trait.monitor_kind or 'TemporalAverage'
        self.monitor_period.data = float(trait.monitor_period)
        self.backend.data = trait.backend or 'cpp'
        self.rng_mode.data = trait.rng_mode or 'philox'
        self.simulation_length.data = float(trait.simulation_length)
        self.simulation_name.data = trait.simulation_name or ''

    def fill_trait(self, datatype):
        datatype.monitor_kind = self.monitor_kind.value
        datatype.monitor_period = float(self.monitor_period.value)
        datatype.backend = self.backend.value
        rng_mode = self.rng_mode.value
        if datatype.backend == 'python' and rng_mode == 'philox':
            rng_mode = 'numpy'
        datatype.rng_mode = rng_mode
        datatype.simulation_length = float(self.simulation_length.value)
        datatype.simulation_name = (self.simulation_name.value or '').strip()

    @staticmethod
    def get_view_model():
        return MosaicSimulatorAdapterModel
