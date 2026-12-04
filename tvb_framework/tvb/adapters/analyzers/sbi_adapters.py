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
TVB ``ABCAdapter`` classes exposing Simulation-Based Inference (SBI) &
Conditional Density Estimation (CDE) workflows from ``tvb.inference``.
"""

import json
import uuid

import numpy as np

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.adapters.datatypes.db.inference import (
    AmortizedPosteriorIndex,
    PosteriorCalibrationReportIndex,
    PosteriorResultIndex,
    SimulationBankIndex,
)
from tvb.adapters.datatypes.db.mosaic_network import MosaicNetworkIndex
from tvb.adapters.datatypes.db.time_series import TimeSeriesIndex
from tvb.basic.neotraits.api import Attr, Float, Int
from tvb.core.adapters.abcadapter import ABCAdapter, ABCAdapterForm
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.load import normalize_uuid_hex
from tvb.core.neocom import h5
from tvb.core.neotraits.forms import (
    BoolField,
    FloatField,
    IntField,
    StrField,
    TraitDataTypeSelectField,
)
from tvb.core.neotraits.view_model import DataTypeGidAttr, ViewModel
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.inference import AmortizedPosterior, SimulationBank
from tvb.datatypes.time_series import TimeSeries
from tvb.inference.calibration import evaluate_calibration
from tvb.inference.features_pipeline import FeaturePipeline
from tvb.inference.npe import (
    NPE,
    _normalize_estimator_kind,
    infer_posterior,
    sample_prior_predictive,
    sbi_train_online,
)
from tvb.inference.priors import BoxUniform, ProductPrior, _PriorBase, prior_from_dict
from tvb.interfaces.web.structure import WebStructure
from tvb.simulator.integrators import HeunStochastic
from tvb.simulator.models import Generic2dOscillator
from tvb.simulator.monitors import TemporalAverage
from tvb.simulator.mosaic.coupling import Linear as MosaicLinear
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.noise import Additive

DEFAULT_PRIORS_JSON = json.dumps(
    [
        {"name": "brain.a", "kind": "BoxUniform", "low": -3.0, "high": -1.5},
        {"name": "brain.tau", "kind": "BoxUniform", "low": 0.8, "high": 2.0},
    ]
)

_VALID_BACKENDS = ("auto", "cpp", "numpy")
_VALID_ATTN_TYPES = ("softmax", "linear")


def _gid_to_str(gid):
    return normalize_uuid_hex(gid) or ""


def _normalize_dim_spec(spec, fallback_name=None):
    if not isinstance(spec, dict):
        raise LaunchException("Each prior specification entry must be a JSON object.")
    entry = dict(spec)
    if "kind" not in entry and "type" in entry:
        entry["kind"] = entry.pop("type")
    if "kind" not in entry and "low" in entry and "high" in entry:
        entry["kind"] = "BoxUniform"
    if fallback_name is not None and not entry.get("name"):
        entry["name"] = str(fallback_name)
    if "kind" not in entry:
        raise LaunchException("Prior specification entry missing 'kind': {}".format(entry))
    return entry


def parse_prior_spec_json(priors_json):
    """Parse JSON string/object describing prior distributions into a ``tvb.inference.priors`` object."""
    if isinstance(priors_json, _PriorBase):
        return priors_json
    if isinstance(priors_json, (dict, list, tuple)):
        data = priors_json
    else:
        raw = "" if priors_json is None else str(priors_json).strip()
        if not raw:
            raise LaunchException("priors_json must not be empty.")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as err:
            raise LaunchException("Invalid JSON in priors_json: {}".format(err), err)

    try:
        if isinstance(data, dict):
            if "dims" in data:
                dims = [_normalize_dim_spec(d) for d in (data.get("dims") or ())]
                if not dims:
                    raise LaunchException("ProductPrior 'dims' must not be empty.")
                spec = dict(data)
                spec["kind"] = "ProductPrior"
                spec["dims"] = dims
                prior = prior_from_dict(spec)
            elif "kind" in data or "type" in data:
                norm = _normalize_dim_spec(data)
                if norm["kind"] == "BoxUniform" and isinstance(norm.get("low"), (list, tuple)):
                    prior = BoxUniform(
                        norm["low"],
                        norm["high"],
                        names=norm.get("names"),
                        transforms=norm.get("transforms"),
                    )
                else:
                    prior = prior_from_dict(norm)
            else:
                if not data:
                    raise LaunchException("priors_json mapping must not be empty.")
                dims = []
                for pname, pval in data.items():
                    if isinstance(pval, (list, tuple)) and len(pval) == 2:
                        dims.append(
                            {
                                "kind": "BoxUniform",
                                "low": float(pval[0]),
                                "high": float(pval[1]),
                                "name": str(pname),
                            }
                        )
                    else:
                        dims.append(_normalize_dim_spec(pval, fallback_name=pname))
                prior = prior_from_dict({"kind": "ProductPrior", "dims": dims})
        elif isinstance(data, (list, tuple)):
            if not data:
                raise LaunchException("priors_json list must not be empty.")
            dims = [_normalize_dim_spec(d) for d in data]
            prior = prior_from_dict({"kind": "ProductPrior", "dims": dims})
        else:
            raise LaunchException("priors_json must decode to a JSON object or array.")
    except LaunchException:
        raise
    except (ValueError, TypeError, KeyError) as err:
        raise LaunchException("Invalid prior specification: {}".format(err), err)

    names = list(getattr(prior, "names", ()))
    if len(names) != len(set(names)):
        raise LaunchException("Duplicate parameter names in prior specification: {}".format(names))
    return prior


def parse_feature_pipeline_json(features_json):
    """Parse JSON string/object into a :class:`tvb.inference.features_pipeline.FeaturePipeline`."""
    if isinstance(features_json, FeaturePipeline):
        return features_json
    if isinstance(features_json, (dict, list, tuple)):
        data = features_json
    else:
        raw = "" if features_json is None else str(features_json).strip()
        if not raw:
            raise LaunchException("features_json must not be empty.")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as err:
            if not raw.startswith(("{", "[")):
                data = [raw]
            else:
                raise LaunchException("Invalid JSON in features_json: {}".format(err), err)

    try:
        if isinstance(data, dict):
            if not data:
                raise LaunchException("features_json mapping must not be empty.")
            if "features" in data:
                return FeaturePipeline.from_dict(data)
            return FeaturePipeline(features=data)
        if isinstance(data, (list, tuple)):
            if not data:
                raise LaunchException("features_json list must not be empty.")
            return FeaturePipeline(features=list(data))
        if isinstance(data, str) and data.strip():
            return FeaturePipeline(features=[data.strip()])
        raise LaunchException("features_json must decode to a feature list or FeaturePipeline dict.")
    except LaunchException:
        raise
    except (ValueError, TypeError, KeyError) as err:
        raise LaunchException("Invalid feature pipeline specification: {}".format(err), err)


def parse_hidden_dims_json(hidden_dims_json):
    """Parse JSON hidden layer widths into a tuple of positive ints."""
    if isinstance(hidden_dims_json, (list, tuple)):
        data = list(hidden_dims_json)
    else:
        raw = "" if hidden_dims_json is None else str(hidden_dims_json).strip()
        if not raw:
            raise LaunchException("hidden_dims_json must not be empty.")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as err:
            raise LaunchException("Invalid JSON in hidden_dims_json: {}".format(err), err)

    if isinstance(data, int) and not isinstance(data, bool):
        data = [data]
    if not isinstance(data, (list, tuple)) or not data:
        raise LaunchException("hidden_dims_json must be a non-empty list of positive integers.")
    try:
        dims = tuple(int(h) for h in data)
    except (ValueError, TypeError) as err:
        raise LaunchException("hidden_dims_json elements must be integers: {}".format(err), err)
    if any(h <= 0 for h in dims):
        raise LaunchException("All hidden_dims must be positive integers, got {}.".format(dims))
    return dims


def parse_x_obs_json(x_obs_json):
    """Parse observed feature vector/token JSON into a finite ``float64`` NumPy array."""
    raw = "" if x_obs_json is None else str(x_obs_json).strip()
    if not raw:
        raise LaunchException("x_obs_json must not be empty.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as err:
        raise LaunchException("Invalid JSON in x_obs_json: {}".format(err), err)
    try:
        arr = np.asarray(data, dtype=np.float64)
    except (ValueError, TypeError) as err:
        raise LaunchException("Could not convert x_obs_json to numeric array: {}".format(err), err)
    if arr.size == 0 or arr.ndim not in (1, 2):
        raise LaunchException("x_obs must be a non-empty 1D vector or 2D token matrix, got shape {}.".format(arr.shape))
    if not np.all(np.isfinite(arr)):
        raise LaunchException("x_obs contains non-finite values.")
    return arr


def resolve_mosaic_network(mosaic_network_gid, connectivity_gid, simulation_length, load_traited_checked):
    """
    Load an existing Mosaic ``NetworkSet`` by GID, or build a default configured
    single/whole-brain ``NetworkSet`` from a ``Connectivity`` when omitted.
    """
    if simulation_length is not None and float(simulation_length) <= 0.0:
        raise LaunchException("simulation_length must be positive (got {}).".format(simulation_length))

    has_net = mosaic_network_gid is not None and str(mosaic_network_gid).strip() != ""
    has_conn = connectivity_gid is not None and str(connectivity_gid).strip() != ""

    if has_net:
        net = load_traited_checked(
            mosaic_network_gid, expected_cls=MosaicNetworkIndex, field_label="mosaic_network"
        )
        if not isinstance(net, NetworkSet) or not getattr(net, "subnets", None):
            raise LaunchException(
                "Loaded mosaic_network {} is not a valid non-empty NetworkSet.".format(mosaic_network_gid)
            )
        net.configure()
        return net

    if has_conn:
        conn = load_traited_checked(
            connectivity_gid, expected_cls=ConnectivityIndex, field_label="connectivity"
        )
        if not isinstance(conn, Connectivity) or getattr(conn, "weights", None) is None:
            raise LaunchException("Loaded connectivity {} is invalid.".format(connectivity_gid))
        if getattr(conn, "number_of_regions", 0) in (None, 0):
            conn.configure()
        n_regions = int(conn.number_of_regions or conn.weights.shape[0])
        if n_regions <= 0:
            raise LaunchException("Connectivity {} has 0 regions.".format(connectivity_gid))

        net = NetworkSet.from_connectivity(
            conn,
            [
                {
                    "name": "brain",
                    "node_indices": list(range(n_regions)),
                    "model": Generic2dOscillator(),
                    "scheme": HeunStochastic(
                        dt=0.5,
                        noise=Additive(nsig=np.array([1e-4], dtype=np.float64)),
                    ),
                }
            ],
            intra_coupling=MosaicLinear(a=0.0154),
        )
        net.connectivity = conn
        return net

    raise LaunchException("Either mosaic_network or connectivity must be provided.")


def _resolve_monitors_for_network(net, monitor_period, simulation_length):
    period = float(monitor_period)
    sim_len = float(simulation_length)
    if not np.isfinite(period) or period <= 0.0:
        raise LaunchException("monitor_period must be positive (got {}).".format(monitor_period))
    if not np.isfinite(sim_len) or sim_len <= 0.0:
        raise LaunchException("simulation_length must be positive (got {}).".format(simulation_length))
    if period > sim_len:
        raise LaunchException(
            "monitor_period ({}) cannot exceed simulation_length ({}).".format(period, sim_len)
        )
    has_subnet_monitors = any(bool(getattr(sn, "monitors", None)) for sn in net.subnets)
    return None if has_subnet_monitors else [TemporalAverage(period=period)]


def _validate_backend_choice(backend):
    b = str(backend or "auto").strip().lower()
    if b not in _VALID_BACKENDS:
        raise LaunchException(
            "Unsupported SBI backend {!r}; expected one of {}.".format(backend, _VALID_BACKENDS)
        )
    return b


def _resolved_sim_gid(mosaic_network_gid, connectivity_gid, net):
    net_gid = _gid_to_str(mosaic_network_gid)
    if net_gid:
        return net_gid
    conn_gid = _gid_to_str(connectivity_gid)
    if conn_gid:
        return conn_gid
    return _gid_to_str(getattr(net, "gid", None))


def _estimate_network_nodes(net, default_nodes=76):
    if net is None or not getattr(net, "subnets", None):
        return default_nodes
    return max(1, sum(int(getattr(sn, "nnodes", 1)) for sn in net.subnets))


def _attach_token_shape_kwargs(est_kind, feature_config, features_arr, est_kwargs):
    if est_kind != "AttnMAF":
        return
    tok_shape = (feature_config or {}).get("token_shape")
    if tok_shape and len(tok_shape) == 2:
        est_kwargs.setdefault("seq_len", int(tok_shape[0]))
        est_kwargs.setdefault("token_dim", int(tok_shape[1]))
    elif features_arr is not None and features_arr.ndim == 3:
        est_kwargs.setdefault("seq_len", int(features_arr.shape[1]))
        est_kwargs.setdefault("token_dim", int(features_arr.shape[2]))


# ---------------------------------------------------------------------------
# 1. SimulatePriorBankAdapter
# ---------------------------------------------------------------------------


class SimulatePriorBankModel(ViewModel):
    mosaic_network = DataTypeGidAttr(
        linked_datatype=NetworkSet,
        required=False,
        label="Mosaic Network",
        doc="Optional Mosaic NetworkSet to simulate; built from Connectivity if omitted.",
    )
    connectivity = DataTypeGidAttr(
        linked_datatype=Connectivity,
        required=False,
        label="Connectivity",
        doc="Structural Connectivity used to construct a default whole-brain NetworkSet when mosaic_network is omitted.",
    )
    priors_json = Attr(
        field_type=str,
        default=DEFAULT_PRIORS_JSON,
        label="Priors JSON",
        doc="JSON specification of prior distributions and swept parameter names.",
    )
    features_json = Attr(
        field_type=str,
        default='["mean", "std"]',
        label="Features JSON",
        doc="JSON list or FeaturePipeline configuration dictionary.",
    )
    simulation_length = Float(default=200.0, label="Simulation length (ms)")
    n_sims = Int(default=256, label="Number of simulations")
    chunk_size = Int(default=0, label="Chunk size (0 = auto)")
    seed = Int(default=42, label="Prior seed")
    noise_seed = Int(default=1337, label="Noise seed")
    backend = Attr(field_type=str, default="auto", label="Backend ('auto', 'cpp', 'numpy')")
    monitor_period = Float(default=1.0, label="Monitor period (ms)")


class SimulatePriorBankForm(ABCAdapterForm):
    def __init__(self):
        super(SimulatePriorBankForm, self).__init__()
        self.mosaic_network = TraitDataTypeSelectField(
            SimulatePriorBankModel.mosaic_network,
            name="mosaic_network",
        )
        self.connectivity = TraitDataTypeSelectField(
            SimulatePriorBankModel.connectivity,
            name="connectivity",
        )
        self.priors_json = StrField(SimulatePriorBankModel.priors_json)
        self.features_json = StrField(SimulatePriorBankModel.features_json)
        self.simulation_length = FloatField(SimulatePriorBankModel.simulation_length)
        self.n_sims = IntField(SimulatePriorBankModel.n_sims)
        self.chunk_size = IntField(SimulatePriorBankModel.chunk_size)
        self.seed = IntField(SimulatePriorBankModel.seed)
        self.noise_seed = IntField(SimulatePriorBankModel.noise_seed)
        self.backend = StrField(SimulatePriorBankModel.backend)
        self.monitor_period = FloatField(SimulatePriorBankModel.monitor_period)

    @staticmethod
    def get_view_model():
        return SimulatePriorBankModel

    @staticmethod
    def get_required_datatype():
        return ConnectivityIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "connectivity"


class SimulatePriorBankAdapter(ABCAdapter):
    """Generate a prior-predictive :class:`SimulationBank` with chunked online features."""

    _ui_name = "SBI Prior Simulation Bank"
    _ui_description = "Generate a chunked Monte Carlo SimulationBank from a prior and Mosaic NetworkSet."
    _ui_subsection = WebStructure.SUB_SECTION_SBI_SIMULATE

    def __init__(self):
        super(SimulatePriorBankAdapter, self).__init__()
        self._net = None
        self._prior = None
        self._fpipe = None
        self._monitors = None

    def get_form_class(self):
        return SimulatePriorBankForm

    def get_output(self):
        return [SimulationBankIndex]

    def configure(self, view_model):
        # type: (SimulatePriorBankModel) -> None
        if int(view_model.n_sims) <= 0:
            raise LaunchException("n_sims must be positive (got {}).".format(view_model.n_sims))
        if int(view_model.chunk_size) < 0:
            raise LaunchException("chunk_size must be >= 0 (got {}).".format(view_model.chunk_size))
        _validate_backend_choice(view_model.backend)
        self._prior = parse_prior_spec_json(view_model.priors_json)
        self._fpipe = parse_feature_pipeline_json(view_model.features_json)
        self._net = resolve_mosaic_network(
            view_model.mosaic_network,
            view_model.connectivity,
            view_model.simulation_length,
            self._load_traited_checked,
        )
        self._monitors = _resolve_monitors_for_network(
            self._net, view_model.monitor_period, view_model.simulation_length
        )

    def get_required_memory_size(self, view_model):
        # type: (SimulatePriorBankModel) -> int
        n_sims = max(1, int(getattr(view_model, "n_sims", 256) or 256))
        n_nodes = _estimate_network_nodes(self._net)
        est = n_sims * n_nodes * 64 + 8 * 1024 * 1024
        return int(max(1024, est))

    def get_required_disk_size(self, view_model):
        # type: (SimulatePriorBankModel) -> int
        n_sims = max(1, int(getattr(view_model, "n_sims", 256) or 256))
        n_nodes = _estimate_network_nodes(self._net)
        est_kb = (n_sims * n_nodes * 16) // 1024
        return int(max(1, est_kb))

    def launch(self, view_model):
        # type: (SimulatePriorBankModel) -> list
        if self._net is None:
            self.configure(view_model)

        try:
            bank = sample_prior_predictive(
                self._net,
                self._prior,
                param_names=list(self._prior.names),
                feature_pipeline=self._fpipe,
                n_sims=int(view_model.n_sims),
                chunk_size=int(view_model.chunk_size),
                seed=int(view_model.seed),
                noise_seed=int(view_model.noise_seed),
                backend=_validate_backend_choice(view_model.backend),
                simulation_length=float(view_model.simulation_length),
                monitors=self._monitors,
            )
        except Exception as err:
            raise LaunchException("Prior bank simulation failed: {}".format(err), err)

        if bank.theta is None or bank.theta.shape[0] == 0:
            raise LaunchException("All Monte Carlo prior simulations were invalid; bank is empty.")

        bank.simulator_gid = _resolved_sim_gid(
            view_model.mosaic_network, view_model.connectivity, self._net
        )
        bank_index = self.store_complete(bank)
        return [bank_index]


# ---------------------------------------------------------------------------
# 2. TrainCdePosteriorAdapter
# ---------------------------------------------------------------------------


class TrainCdePosteriorModel(ViewModel):
    simulation_bank = DataTypeGidAttr(
        linked_datatype=SimulationBank,
        required=False,
        label="Simulation Bank",
        doc="Existing SimulationBank for offline Bank Mode; omit for Inline Online Mode.",
    )
    mosaic_network = DataTypeGidAttr(
        linked_datatype=NetworkSet,
        required=False,
        label="Mosaic Network",
        doc="Optional Mosaic NetworkSet used in Inline Online Mode (or held-out calibration).",
    )
    connectivity = DataTypeGidAttr(
        linked_datatype=Connectivity,
        required=False,
        label="Connectivity",
        doc="Connectivity used to construct a default NetworkSet in Inline Online Mode when mosaic_network is omitted.",
    )
    priors_json = Attr(
        field_type=str,
        default=DEFAULT_PRIORS_JSON,
        required=False,
        label="Priors JSON",
    )
    features_json = Attr(
        field_type=str,
        default='["mean", "std"]',
        required=False,
        label="Features JSON",
    )
    simulation_length = Float(default=200.0, label="Simulation length (ms)")
    n_sims = Int(default=256, label="Number of simulations (Inline Online Mode)")
    chunk_size = Int(default=0, label="Chunk size (0 = auto)")
    monitor_period = Float(default=1.0, label="Monitor period (ms)")
    save_simulation_bank = Attr(
        field_type=bool,
        default=False,
        required=True,
        label="Save Simulation Bank",
        doc="Persist generated SimulationBank in Inline Online Mode.",
    )
    run_calibration = Attr(
        field_type=bool,
        default=True,
        required=True,
        label="Run Calibration",
        doc="Evaluate posterior calibration and persist PosteriorCalibrationReport.",
    )
    n_calibration_sims = Int(default=32, label="Calibration simulations")
    calibration_posterior_samples = Int(default=100, label="Calibration posterior samples")
    estimator_kind = Attr(
        field_type=str,
        default="MAF",
        label="Estimator kind ('MAF', 'NSF', 'MDN', 'AttnMAF')",
    )
    ensemble_size = Int(default=1, label="Ensemble size")
    hidden_dims_json = Attr(field_type=str, default="[32, 32]", label="Hidden dimensions JSON")
    n_blocks_or_components = Int(default=5, label="Flow blocks / MDN components")
    n_epochs = Int(default=80, label="Training epochs")
    batch_size = Int(default=64, label="Batch size")
    learning_rate = Float(default=1e-3, label="Learning rate")
    patience = Int(default=15, label="Early stopping patience")
    validation_fraction = Float(default=0.1, label="Validation fraction")
    attn_type = Attr(field_type=str, default="softmax", label="Attention type ('softmax', 'linear')")
    seed = Int(default=42, label="Seed")
    noise_seed = Int(default=1337, label="Noise seed")
    backend = Attr(field_type=str, default="auto", label="Backend ('auto', 'cpp', 'numpy')")


class TrainCdePosteriorForm(ABCAdapterForm):
    def __init__(self):
        super(TrainCdePosteriorForm, self).__init__()
        self.simulation_bank = TraitDataTypeSelectField(
            TrainCdePosteriorModel.simulation_bank,
            name="simulation_bank",
        )
        self.mosaic_network = TraitDataTypeSelectField(
            TrainCdePosteriorModel.mosaic_network,
            name="mosaic_network",
        )
        self.connectivity = TraitDataTypeSelectField(
            TrainCdePosteriorModel.connectivity,
            name="connectivity",
        )
        self.priors_json = StrField(TrainCdePosteriorModel.priors_json)
        self.features_json = StrField(TrainCdePosteriorModel.features_json)
        self.simulation_length = FloatField(TrainCdePosteriorModel.simulation_length)
        self.n_sims = IntField(TrainCdePosteriorModel.n_sims)
        self.chunk_size = IntField(TrainCdePosteriorModel.chunk_size)
        self.monitor_period = FloatField(TrainCdePosteriorModel.monitor_period)
        self.save_simulation_bank = BoolField(TrainCdePosteriorModel.save_simulation_bank)
        self.run_calibration = BoolField(TrainCdePosteriorModel.run_calibration)
        self.n_calibration_sims = IntField(TrainCdePosteriorModel.n_calibration_sims)
        self.calibration_posterior_samples = IntField(
            TrainCdePosteriorModel.calibration_posterior_samples
        )
        self.estimator_kind = StrField(TrainCdePosteriorModel.estimator_kind)
        self.ensemble_size = IntField(TrainCdePosteriorModel.ensemble_size)
        self.hidden_dims_json = StrField(TrainCdePosteriorModel.hidden_dims_json)
        self.n_blocks_or_components = IntField(TrainCdePosteriorModel.n_blocks_or_components)
        self.n_epochs = IntField(TrainCdePosteriorModel.n_epochs)
        self.batch_size = IntField(TrainCdePosteriorModel.batch_size)
        self.learning_rate = FloatField(TrainCdePosteriorModel.learning_rate)
        self.patience = IntField(TrainCdePosteriorModel.patience)
        self.validation_fraction = FloatField(TrainCdePosteriorModel.validation_fraction)
        self.attn_type = StrField(TrainCdePosteriorModel.attn_type)
        self.seed = IntField(TrainCdePosteriorModel.seed)
        self.noise_seed = IntField(TrainCdePosteriorModel.noise_seed)
        self.backend = StrField(TrainCdePosteriorModel.backend)

    @staticmethod
    def get_view_model():
        return TrainCdePosteriorModel

    @staticmethod
    def get_required_datatype():
        return SimulationBankIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "simulation_bank"


class TrainCdePosteriorAdapter(ABCAdapter):
    """Train an amortized CDE posterior from a ``SimulationBank`` or inline online simulation."""

    _ui_name = "SBI Train CDE Posterior"
    _ui_description = "Train an amortized MDN/MAF/NSF/AttnMAF posterior via Bank or Inline Online SBI."
    _ui_subsection = WebStructure.SUB_SECTION_SBI_TRAIN

    def __init__(self):
        super(TrainCdePosteriorAdapter, self).__init__()
        self._estimator_kind = None
        self._hidden_dims = None
        self._attn_type = None
        self._backend = None
        self._bank = None
        self._net = None
        self._prior = None
        self._fpipe = None
        self._monitors = None

    def get_form_class(self):
        return TrainCdePosteriorForm

    def get_output(self):
        return [AmortizedPosteriorIndex, SimulationBankIndex, PosteriorCalibrationReportIndex]

    def _validate_cde_params(self, view_model):
        try:
            self._estimator_kind = _normalize_estimator_kind(view_model.estimator_kind)
        except ValueError as err:
            raise LaunchException(str(err), err)

        attn_t = str(view_model.attn_type or "softmax").strip().lower()
        if attn_t not in _VALID_ATTN_TYPES:
            raise LaunchException(
                "Unsupported attn_type {!r}; expected one of {}.".format(
                    view_model.attn_type, _VALID_ATTN_TYPES
                )
            )
        self._attn_type = attn_t
        self._backend = _validate_backend_choice(view_model.backend)
        self._hidden_dims = parse_hidden_dims_json(view_model.hidden_dims_json)

        if int(view_model.ensemble_size) <= 0:
            raise LaunchException("ensemble_size must be >= 1.")
        if int(view_model.n_blocks_or_components) <= 0:
            raise LaunchException("n_blocks_or_components must be >= 1.")
        if int(view_model.n_epochs) <= 0:
            raise LaunchException("n_epochs must be >= 1.")
        if int(view_model.batch_size) <= 0:
            raise LaunchException("batch_size must be >= 1.")
        if float(view_model.learning_rate) <= 0.0:
            raise LaunchException("learning_rate must be > 0.")
        if int(view_model.patience) < 0:
            raise LaunchException("patience must be >= 0.")
        val_frac = float(view_model.validation_fraction)
        if val_frac < 0.0 or val_frac >= 1.0:
            raise LaunchException("validation_fraction must be in [0, 1).")
        if bool(view_model.run_calibration):
            if int(view_model.n_calibration_sims) <= 0:
                raise LaunchException("n_calibration_sims must be >= 1 when run_calibration=True.")
            if int(view_model.calibration_posterior_samples) <= 0:
                raise LaunchException(
                    "calibration_posterior_samples must be >= 1 when run_calibration=True."
                )

    def configure(self, view_model):
        # type: (TrainCdePosteriorModel) -> None
        self._validate_cde_params(view_model)
        self._bank = None
        self._net = None
        self._prior = None
        self._fpipe = None
        self._monitors = None

        if view_model.simulation_bank is not None:
            bank = self._load_traited_checked(
                view_model.simulation_bank, expected_cls=SimulationBankIndex, field_label="simulation_bank"
            )
            if not isinstance(bank, SimulationBank):
                raise LaunchException("Loaded simulation_bank is not a SimulationBank.")
            if bank.theta is None or bank.theta.shape[0] == 0:
                raise LaunchException("SimulationBank contains no valid samples.")
            if bank.features is None or bank.features.shape[0] != bank.theta.shape[0]:
                raise LaunchException("SimulationBank features are missing or misaligned with theta.")
            if not bank.prior_spec:
                raise LaunchException("SimulationBank is missing prior_spec metadata.")
            self._bank = bank
            try:
                self._prior = prior_from_dict(bank.prior_spec)
            except Exception as err:
                raise LaunchException("Invalid SimulationBank.prior_spec: {}".format(err), err)
            if view_model.mosaic_network is not None or view_model.connectivity is not None:
                self._net = resolve_mosaic_network(
                    view_model.mosaic_network,
                    view_model.connectivity,
                    view_model.simulation_length,
                    self._load_traited_checked,
                )
                self._monitors = _resolve_monitors_for_network(
                    self._net, view_model.monitor_period, view_model.simulation_length
                )
                if bank.feature_config and "features" in bank.feature_config:
                    self._fpipe = FeaturePipeline.from_dict(bank.feature_config)
                else:
                    self._fpipe = parse_feature_pipeline_json(view_model.features_json)
            return

        if int(view_model.n_sims) <= 0:
            raise LaunchException("n_sims must be positive in Inline Online Mode.")
        if int(view_model.chunk_size) < 0:
            raise LaunchException("chunk_size must be >= 0.")
        self._prior = parse_prior_spec_json(view_model.priors_json)
        self._fpipe = parse_feature_pipeline_json(view_model.features_json)
        self._net = resolve_mosaic_network(
            view_model.mosaic_network,
            view_model.connectivity,
            view_model.simulation_length,
            self._load_traited_checked,
        )
        self._monitors = _resolve_monitors_for_network(
            self._net, view_model.monitor_period, view_model.simulation_length
        )

    def get_required_memory_size(self, view_model):
        # type: (TrainCdePosteriorModel) -> int
        n_sims = (
            int(self._bank.theta.shape[0])
            if self._bank is not None and self._bank.theta is not None
            else max(1, int(getattr(view_model, "n_sims", 256) or 256))
        )
        ens = max(1, int(getattr(view_model, "ensemble_size", 1) or 1))
        n_nodes = _estimate_network_nodes(self._net)
        est = n_sims * n_nodes * 64 + ens * 16 * 1024 * 1024
        return int(max(1024, est))

    def get_required_disk_size(self, view_model):
        # type: (TrainCdePosteriorModel) -> int
        ens = max(1, int(getattr(view_model, "ensemble_size", 1) or 1))
        est_kb = ens * 2048
        if bool(getattr(view_model, "save_simulation_bank", False)) and self._bank is None:
            n_sims = max(1, int(getattr(view_model, "n_sims", 256) or 256))
            est_kb += max(1, (n_sims * 1024) // 1024)
        return int(max(1, est_kb))

    def _build_estimator_kwargs(self, feature_config=None, features_arr=None):
        est_kw = {"hidden_dims": list(self._hidden_dims)}
        n_bc = int(self._n_blocks_or_components)
        if self._estimator_kind == "MDN":
            est_kw["n_components"] = n_bc
        else:
            est_kw["n_blocks"] = n_bc
        if self._estimator_kind == "AttnMAF":
            est_kw["attn_type"] = self._attn_type
            _attach_token_shape_kwargs(self._estimator_kind, feature_config, features_arr, est_kw)
        return est_kw

    @staticmethod
    def _build_train_kwargs(view_model):
        return {
            "n_epochs": int(view_model.n_epochs),
            "batch_size": int(view_model.batch_size),
            "learning_rate": float(view_model.learning_rate),
            "patience": int(view_model.patience),
            "validation_fraction": float(view_model.validation_fraction),
            "seed": int(view_model.seed),
        }

    def launch(self, view_model):
        # type: (TrainCdePosteriorModel) -> list
        if self._estimator_kind is None:
            self.configure(view_model)

        self._n_blocks_or_components = int(view_model.n_blocks_or_components)
        train_kw = self._build_train_kwargs(view_model)
        results = []

        if self._bank is not None:
            bank = self._bank
            n_total = int(bank.theta.shape[0])
            heldout_cal_mode = bool(view_model.run_calibration) and self._net is None
            if heldout_cal_mode:
                if n_total < 4:
                    raise LaunchException(
                        "SimulationBank requires at least 4 samples to hold out a calibration split; "
                        "provide mosaic_network/connectivity or disable run_calibration."
                    )
                n_cal = min(int(view_model.n_calibration_sims), max(1, n_total // 4))
                n_train = n_total - n_cal
                theta_train, x_train = bank.theta[:n_train], bank.features[:n_train]
                theta_cal_heldout, x_cal_heldout = bank.theta[n_train:], bank.features[n_train:]
            else:
                n_train = n_total
                theta_train, x_train = bank.theta, bank.features
                theta_cal_heldout, x_cal_heldout = None, None

            est_kw = self._build_estimator_kwargs(
                feature_config=bank.feature_config, features_arr=x_train
            )
            try:
                npe = NPE(
                    estimator=self._estimator_kind,
                    ensemble_size=int(view_model.ensemble_size),
                    estimator_kwargs=est_kw,
                    backend=self._backend,
                )
                npe.fit(self._prior, theta_train, x_train, **train_kw)
                post_dt = npe.to_datatype(
                    param_names=list(bank.param_names),
                    feature_names=list(bank.feature_names),
                    feature_config=dict(bank.feature_config or {}),
                    training_metadata={
                        "simulator_gid": _gid_to_str(bank.simulator_gid),
                        "simulation_bank_gid": bank.gid.hex,
                        "n_sims": int(bank.n_sims),
                        "n_valid": int(n_train),
                        "seed": int(view_model.seed),
                    },
                )
            except Exception as err:
                raise LaunchException("CDE training failed in Bank Mode: {}".format(err), err)

            post_idx = self.store_complete(post_dt)
            results.append(post_idx)

            if bool(view_model.run_calibration):
                try:
                    if self._net is not None:
                        cal_bank = sample_prior_predictive(
                            self._net,
                            self._prior,
                            param_names=list(self._prior.names),
                            feature_pipeline=self._fpipe,
                            n_sims=int(view_model.n_calibration_sims),
                            chunk_size=int(view_model.chunk_size),
                            seed=int(view_model.seed) + 100003,
                            noise_seed=int(view_model.noise_seed) + 100003,
                            backend=self._backend,
                            simulation_length=float(view_model.simulation_length),
                            monitors=self._monitors,
                        )
                        theta_cal, x_cal = cal_bank.theta, cal_bank.features
                    else:
                        theta_cal, x_cal = theta_cal_heldout, x_cal_heldout
                    if theta_cal is not None and theta_cal.shape[0] > 0:
                        report = evaluate_calibration(
                            post_dt,
                            self._prior,
                            theta_cal,
                            x_cal,
                            n_posterior_samples=int(view_model.calibration_posterior_samples),
                            seed=int(view_model.seed) + 200003,
                            backend="auto",
                        )
                        results.append(self.store_complete(report))
                except LaunchException:
                    raise
                except Exception as err:
                    raise LaunchException("Calibration failed after Bank Mode training: {}".format(err), err)
            return results

        # Inline Online Mode
        est_kw = self._build_estimator_kwargs()
        want_bank = bool(view_model.save_simulation_bank) or bool(view_model.run_calibration)
        try:
            online_out = sbi_train_online(
                self._net,
                self._prior,
                param_names=list(self._prior.names),
                feature_pipeline=self._fpipe,
                n_sims=int(view_model.n_sims),
                chunk_size=int(view_model.chunk_size),
                estimator=self._estimator_kind,
                ensemble_size=int(view_model.ensemble_size),
                estimator_kwargs=est_kw,
                train_kwargs=train_kw,
                seed=int(view_model.seed),
                noise_seed=int(view_model.noise_seed),
                backend=self._backend,
                return_bank=want_bank,
                simulation_length=float(view_model.simulation_length),
                monitors=self._monitors,
            )
        except Exception as err:
            raise LaunchException("Inline online SBI training failed: {}".format(err), err)

        if want_bank:
            post_dt, online_bank = online_out
        else:
            post_dt, online_bank = online_out, None

        sim_gid = _resolved_sim_gid(view_model.mosaic_network, view_model.connectivity, self._net)
        if post_dt.training_metadata is None:
            post_dt.training_metadata = {}
        post_dt.training_metadata["simulator_gid"] = sim_gid

        post_idx = self.store_complete(post_dt)
        results.append(post_idx)

        if bool(view_model.save_simulation_bank) and online_bank is not None:
            online_bank.simulator_gid = sim_gid
            results.append(self.store_complete(online_bank))

        if bool(view_model.run_calibration):
            try:
                cal_bank = sample_prior_predictive(
                    self._net,
                    self._prior,
                    param_names=list(self._prior.names),
                    feature_pipeline=self._fpipe,
                    n_sims=int(view_model.n_calibration_sims),
                    chunk_size=int(view_model.chunk_size),
                    seed=int(view_model.seed) + 100003,
                    noise_seed=int(view_model.noise_seed) + 100003,
                    backend=self._backend,
                    simulation_length=float(view_model.simulation_length),
                    monitors=self._monitors,
                )
                theta_cal = cal_bank.theta
                x_cal = cal_bank.features
                if (theta_cal is None or theta_cal.shape[0] == 0) and online_bank is not None:
                    n_cal = min(int(view_model.n_calibration_sims), int(online_bank.theta.shape[0]))
                    theta_cal = online_bank.theta[-n_cal:]
                    x_cal = online_bank.features[-n_cal:]
                if theta_cal is None or theta_cal.shape[0] == 0:
                    raise LaunchException("No valid calibration simulations generated.")
                report = evaluate_calibration(
                    post_dt,
                    self._prior,
                    theta_cal,
                    x_cal,
                    n_posterior_samples=int(view_model.calibration_posterior_samples),
                    seed=int(view_model.seed) + 200003,
                    backend="auto",
                )
            except LaunchException:
                raise
            except Exception as err:
                raise LaunchException("Inline posterior calibration failed: {}".format(err), err)
            results.append(self.store_complete(report))

        return results


# ---------------------------------------------------------------------------
# 3. CalibratePosteriorAdapter
# ---------------------------------------------------------------------------


class CalibratePosteriorModel(ViewModel):
    posterior = DataTypeGidAttr(
        linked_datatype=AmortizedPosterior,
        required=True,
        label="Amortized Posterior",
    )
    calibration_bank = DataTypeGidAttr(
        linked_datatype=SimulationBank,
        required=False,
        label="Calibration Bank",
    )
    mosaic_network = DataTypeGidAttr(
        linked_datatype=NetworkSet,
        required=False,
        label="Mosaic Network",
    )
    connectivity = DataTypeGidAttr(
        linked_datatype=Connectivity,
        required=False,
        label="Connectivity",
    )
    simulation_length = Float(default=200.0, label="Simulation length (ms)")
    monitor_period = Float(default=1.0, label="Monitor period (ms)")
    n_calibration = Int(default=64, label="Calibration cases")
    n_posterior_samples = Int(default=100, label="Posterior samples per case")
    seed = Int(default=123, label="Seed")
    noise_seed = Int(default=2025, label="Noise seed")


class CalibratePosteriorForm(ABCAdapterForm):
    def __init__(self):
        super(CalibratePosteriorForm, self).__init__()
        self.posterior = TraitDataTypeSelectField(
            CalibratePosteriorModel.posterior,
            name="posterior",
        )
        self.calibration_bank = TraitDataTypeSelectField(
            CalibratePosteriorModel.calibration_bank,
            name="calibration_bank",
        )
        self.mosaic_network = TraitDataTypeSelectField(
            CalibratePosteriorModel.mosaic_network,
            name="mosaic_network",
        )
        self.connectivity = TraitDataTypeSelectField(
            CalibratePosteriorModel.connectivity,
            name="connectivity",
        )
        self.simulation_length = FloatField(CalibratePosteriorModel.simulation_length)
        self.monitor_period = FloatField(CalibratePosteriorModel.monitor_period)
        self.n_calibration = IntField(CalibratePosteriorModel.n_calibration)
        self.n_posterior_samples = IntField(CalibratePosteriorModel.n_posterior_samples)
        self.seed = IntField(CalibratePosteriorModel.seed)
        self.noise_seed = IntField(CalibratePosteriorModel.noise_seed)

    @staticmethod
    def get_view_model():
        return CalibratePosteriorModel

    @staticmethod
    def get_required_datatype():
        return AmortizedPosteriorIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "posterior"


class CalibratePosteriorAdapter(ABCAdapter):
    """Run SBC, HPD/central coverage, and shrinkage/z-score calibration diagnostics."""

    _ui_name = "SBI Calibrate Posterior"
    _ui_description = "Evaluate SBC ranks, central/HPD coverage, and shrinkage diagnostics."
    _ui_subsection = WebStructure.SUB_SECTION_SBI_CALIBRATE

    def __init__(self):
        super(CalibratePosteriorAdapter, self).__init__()
        self._posterior = None
        self._prior = None
        self._cal_bank = None
        self._net = None
        self._fpipe = None
        self._monitors = None

    def get_form_class(self):
        return CalibratePosteriorForm

    def get_output(self):
        return [PosteriorCalibrationReportIndex]

    def configure(self, view_model):
        # type: (CalibratePosteriorModel) -> None
        if view_model.posterior is None:
            raise LaunchException("posterior must be provided.")
        if int(view_model.n_calibration) <= 0:
            raise LaunchException("n_calibration must be >= 1.")
        if int(view_model.n_posterior_samples) <= 0:
            raise LaunchException("n_posterior_samples must be >= 1.")

        post_dt = self._load_traited_checked(
            view_model.posterior, expected_cls=AmortizedPosteriorIndex, field_label="posterior"
        )
        if not isinstance(post_dt, AmortizedPosterior):
            raise LaunchException("Loaded posterior is not an AmortizedPosterior.")
        self._posterior = post_dt
        try:
            self._prior = prior_from_dict(post_dt.prior_spec) if post_dt.prior_spec else None
        except Exception as err:
            raise LaunchException("Invalid posterior prior_spec: {}".format(err), err)

        self._cal_bank = None
        self._net = None
        self._fpipe = None
        self._monitors = None

        if view_model.calibration_bank is not None:
            cal_bank = self._load_traited_checked(
                view_model.calibration_bank, expected_cls=SimulationBankIndex, field_label="calibration_bank"
            )
            if not isinstance(cal_bank, SimulationBank):
                raise LaunchException("Loaded calibration_bank is not a SimulationBank.")
            if cal_bank.theta is None or cal_bank.theta.shape[0] == 0:
                raise LaunchException("calibration_bank contains no valid simulations.")
            if cal_bank.features is None or cal_bank.features.shape[0] != cal_bank.theta.shape[0]:
                raise LaunchException("calibration_bank features are missing or misaligned with theta.")
            self._cal_bank = cal_bank
            return

        if view_model.mosaic_network is None and view_model.connectivity is None:
            raise LaunchException(
                "Provide calibration_bank, mosaic_network, or connectivity for posterior calibration."
            )

        if self._prior is None:
            raise LaunchException("Posterior prior_spec is required to simulate held-out calibration cases.")
        self._net = resolve_mosaic_network(
            view_model.mosaic_network,
            view_model.connectivity,
            view_model.simulation_length,
            self._load_traited_checked,
        )
        self._monitors = _resolve_monitors_for_network(
            self._net, view_model.monitor_period, view_model.simulation_length
        )
        fcfg = post_dt.feature_config or {}
        self._fpipe = (
            FeaturePipeline.from_dict(fcfg)
            if "features" in fcfg
            else FeaturePipeline(["mean", "std"])
        )

    def get_required_memory_size(self, view_model):
        # type: (CalibratePosteriorModel) -> int
        n_cal = max(1, int(getattr(view_model, "n_calibration", 64) or 64))
        n_samp = max(1, int(getattr(view_model, "n_posterior_samples", 100) or 100))
        return int(max(1024, n_cal * n_samp * 32 + 4 * 1024 * 1024))

    def get_required_disk_size(self, view_model):
        # type: (CalibratePosteriorModel) -> int
        n_cal = max(1, int(getattr(view_model, "n_calibration", 64) or 64))
        return int(max(1, (n_cal * 512) // 1024 + 1))

    def launch(self, view_model):
        # type: (CalibratePosteriorModel) -> list
        if self._posterior is None:
            self.configure(view_model)

        if self._cal_bank is not None:
            n_use = min(int(view_model.n_calibration), int(self._cal_bank.theta.shape[0]))
            theta_cal = self._cal_bank.theta[:n_use]
            x_cal = self._cal_bank.features[:n_use]
        else:
            try:
                cal_bank = sample_prior_predictive(
                    self._net,
                    self._prior,
                    param_names=list(self._posterior.param_names or self._prior.names),
                    feature_pipeline=self._fpipe,
                    n_sims=int(view_model.n_calibration),
                    seed=int(view_model.seed),
                    noise_seed=int(view_model.noise_seed),
                    backend=self._posterior.backend_kind or "auto",
                    simulation_length=float(view_model.simulation_length),
                    monitors=self._monitors,
                )
            except Exception as err:
                raise LaunchException("Held-out calibration simulation failed: {}".format(err), err)
            if cal_bank.theta is None or cal_bank.theta.shape[0] == 0:
                raise LaunchException("No valid calibration simulations were generated.")
            theta_cal = cal_bank.theta
            x_cal = cal_bank.features

        try:
            report = evaluate_calibration(
                self._posterior,
                self._prior,
                theta_cal,
                x_cal,
                n_posterior_samples=int(view_model.n_posterior_samples),
                seed=int(view_model.seed),
                backend="auto",
            )
        except Exception as err:
            raise LaunchException("Posterior calibration failed: {}".format(err), err)

        report_idx = self.store_complete(report)
        return [report_idx]


# ---------------------------------------------------------------------------
# 4. InferPosteriorAdapter
# ---------------------------------------------------------------------------


class InferPosteriorModel(ViewModel):
    posterior = DataTypeGidAttr(
        linked_datatype=AmortizedPosterior,
        required=True,
        label="Amortized Posterior",
    )
    observed_time_series = DataTypeGidAttr(
        linked_datatype=TimeSeries,
        required=False,
        label="Observed Time Series",
    )
    x_obs_json = Attr(
        field_type=str,
        required=False,
        default="",
        label="Observed features JSON",
    )
    n_samples = Int(default=2000, label="Posterior samples")
    seed = Int(default=0, label="Sampling seed")
    compute_active_subspace = Attr(
        field_type=bool,
        default=True,
        required=True,
        label="Compute active subspace",
    )


class InferPosteriorForm(ABCAdapterForm):
    def __init__(self):
        super(InferPosteriorForm, self).__init__()
        self.posterior = TraitDataTypeSelectField(
            InferPosteriorModel.posterior,
            name="posterior",
        )
        self.observed_time_series = TraitDataTypeSelectField(
            InferPosteriorModel.observed_time_series,
            name="observed_time_series",
        )
        self.x_obs_json = StrField(InferPosteriorModel.x_obs_json)
        self.n_samples = IntField(InferPosteriorModel.n_samples)
        self.seed = IntField(InferPosteriorModel.seed)
        self.compute_active_subspace = BoolField(InferPosteriorModel.compute_active_subspace)

    @staticmethod
    def get_view_model():
        return InferPosteriorModel

    @staticmethod
    def get_required_datatype():
        return AmortizedPosteriorIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "posterior"


class InferPosteriorAdapter(ABCAdapter):
    """Sample from an amortized posterior given an observed ``TimeSeries`` or feature vector."""

    _ui_name = "SBI Amortized Posterior Inference"
    _ui_description = "Infer posterior samples, quantiles, MAP, and active subspace for one observation."
    _ui_subsection = WebStructure.SUB_SECTION_SBI_INFER

    def __init__(self):
        super(InferPosteriorAdapter, self).__init__()
        self._posterior = None
        self._ts_index = None
        self._x_obs = None

    def get_form_class(self):
        return InferPosteriorForm

    def get_output(self):
        return [PosteriorResultIndex]

    def configure(self, view_model):
        # type: (InferPosteriorModel) -> None
        if view_model.posterior is None:
            raise LaunchException("posterior must be provided.")
        if int(view_model.n_samples) <= 0:
            raise LaunchException("n_samples must be >= 1.")

        post_dt = self._load_traited_checked(
            view_model.posterior, expected_cls=AmortizedPosteriorIndex, field_label="posterior"
        )
        if not isinstance(post_dt, AmortizedPosterior):
            raise LaunchException("Loaded posterior is not an AmortizedPosterior.")
        self._posterior = post_dt
        self._ts_index = None
        self._x_obs = None

        has_ts = view_model.observed_time_series is not None
        x_obs_raw = "" if view_model.x_obs_json is None else str(view_model.x_obs_json).strip()
        if not has_ts and not x_obs_raw:
            raise LaunchException("Either observed_time_series or x_obs_json must be provided.")

        if has_ts:
            ts_idx = self._resolve_entity_gid(
                view_model.observed_time_series,
                expected_cls=TimeSeriesIndex,
                field_label="observed_time_series",
            )
            self._ts_index = ts_idx
        else:
            self._x_obs = parse_x_obs_json(x_obs_raw)

    def get_required_memory_size(self, view_model):
        # type: (InferPosteriorModel) -> int
        n_samples = max(1, int(getattr(view_model, "n_samples", 2000) or 2000))
        return int(max(1024, n_samples * 256 + 4 * 1024 * 1024))

    def get_required_disk_size(self, view_model):
        # type: (InferPosteriorModel) -> int
        n_samples = max(1, int(getattr(view_model, "n_samples", 2000) or 2000))
        return int(max(1, (n_samples * 128) // 1024 + 1))

    def _extract_x_obs_from_timeseries(self):
        with h5.h5_file_for_index(self._ts_index) as ts_h5:
            ts_data = ts_h5.data.load()
            ts_times = ts_h5.time.load()
            sample_period = float(ts_h5.sample_period.load())
            start_time = float(ts_h5.start_time.load())

        if ts_data is None or np.asarray(ts_data).size == 0:
            raise LaunchException("Observed TimeSeries data is empty.")
        ts_data_arr = np.asarray(ts_data, dtype=np.float64)
        if sample_period <= 0.0:
            raise LaunchException("Observed TimeSeries sample_period must be positive.")
        if ts_times is None or np.asarray(ts_times).size == 0:
            ts_times_arr = start_time + np.arange(ts_data_arr.shape[0], dtype=np.float64) * sample_period
        else:
            ts_times_arr = np.asarray(ts_times, dtype=np.float64).ravel()

        fcfg = self._posterior.feature_config or {}
        fpipe = (
            FeaturePipeline.from_dict(fcfg)
            if "features" in fcfg
            else FeaturePipeline(["mean", "std"])
        )
        feats = fpipe.transform((ts_times_arr, ts_data_arr), fs=1000.0 / sample_period)
        x_obs = np.asarray(feats[0], dtype=np.float64)
        if not np.all(np.isfinite(x_obs)):
            raise LaunchException("Extracted observed features contain non-finite values.")
        return x_obs

    def launch(self, view_model):
        # type: (InferPosteriorModel) -> list
        if self._posterior is None:
            self.configure(view_model)

        if self._ts_index is not None:
            try:
                x_obs = self._extract_x_obs_from_timeseries()
            except LaunchException:
                raise
            except Exception as err:
                raise LaunchException("Failed to extract features from TimeSeries: {}".format(err), err)
            sim_gid = str(self._ts_index.gid)
        else:
            x_obs = self._x_obs
            sim_gid = str((self._posterior.training_metadata or {}).get("simulator_gid", ""))

        try:
            result = infer_posterior(
                self._posterior,
                x_obs,
                n_samples=int(view_model.n_samples),
                seed=int(view_model.seed),
                compute_active_subspace=bool(view_model.compute_active_subspace),
                simulator_gid=sim_gid,
                backend="auto",
            )
        except Exception as err:
            raise LaunchException("Posterior inference failed: {}".format(err), err)

        res_idx = self.store_complete(result)
        return [res_idx]
