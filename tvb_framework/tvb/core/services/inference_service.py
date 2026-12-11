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
Service layer orchestrating the ``/burst/inference/`` 3-column SBI & CDE cockpit:
project history queries, wizard validation, ViewModel construction, synchronous/async
``OperationService`` launches, 1-click posterior reuse/calibration, and Col 3 rendering.
"""

import json
import threading
import uuid

from sqlalchemy import and_, desc, or_
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import joinedload

from tvb.adapters.analyzers.sbi_adapters import (
    CalibratePosteriorAdapter,
    CalibratePosteriorModel,
    InferPosteriorAdapter,
    InferPosteriorModel,
    SimulatePriorBankAdapter,
    SimulatePriorBankModel,
    TrainCdePosteriorAdapter,
    TrainCdePosteriorModel,
    parse_feature_pipeline_json,
    parse_hidden_dims_json,
    parse_prior_spec_json,
    parse_x_obs_json,
)
from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.adapters.datatypes.db.inference import (
    AmortizedPosteriorIndex,
    PosteriorCalibrationReportIndex,
    PosteriorResultIndex,
    SimulationBankIndex,
)
from tvb.adapters.datatypes.db.mosaic_network import MosaicNetworkIndex
from tvb.adapters.datatypes.db.time_series import TimeSeriesIndex
from tvb.adapters.visualizers.sbi_visualizers import (
    ActiveSubspaceVisualizer,
    CdeTrainingLossVisualizer,
    PosteriorCalibrationDashboard,
    PosteriorPairplotVisualizer,
    _clean_gid,
)
from tvb.basic.logger.builder import get_logger
from tvb.core.adapters.abcadapter import ABCAdapter
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.load import load_entity_in_project, normalize_uuid_hex
from tvb.core.entities.model.model_datatype import Links
from tvb.core.neotraits.view_model import DataTypeGidAttr
from tvb.core.entities.model.model_operation import (
    STATUS_ERROR,
    STATUS_FINISHED,
    Algorithm,
    Operation,
    has_finished,
)
from tvb.core.entities.storage import dao
from tvb.core.services.exceptions import ServicesBaseException
from tvb.core.services.operation_service import OperationService
from tvb.core.utils import string2bool

LOGGER = get_logger(__name__)

SBI_STEP_TITLES = {
    1: "Step 1: Prior & Simulation Bank",
    2: "Step 2: Train CDE Posterior",
    3: "Step 3: Calibration & Diagnostics",
    4: "Step 4: Infer & Reuse Posterior",
}

_SBI_ADAPTER_NAMES = (
    SimulatePriorBankAdapter.__name__,
    TrainCdePosteriorAdapter.__name__,
    CalibratePosteriorAdapter.__name__,
    InferPosteriorAdapter.__name__,
)


class InferenceServiceException(ServicesBaseException):
    """Raised when an inference cockpit action cannot be validated or launched."""


def _as_uuid_or_none(gid):
    clean = _clean_gid(gid)
    if not clean:
        return None
    try:
        return uuid.UUID(clean)
    except ValueError:
        return None


def _parse_int(val, default, field_name):
    if val is None or (isinstance(val, str) and not val.strip()):
        return int(default)
    try:
        return int(val)
    except (TypeError, ValueError):
        raise LaunchException("{} must be an integer (got {!r}).".format(field_name, val))


def _parse_float(val, default, field_name):
    if val is None or (isinstance(val, str) and not val.strip()):
        return float(default)
    try:
        return float(val)
    except (TypeError, ValueError):
        raise LaunchException("{} must be a floating-point number (got {!r}).".format(field_name, val))


def _parse_bool(val, default=False):
    if val is None or (isinstance(val, str) and not val.strip()):
        return bool(default)
    if isinstance(val, bool):
        return val
    return bool(string2bool(str(val)))


def _parse_json_list_str(raw, fallback=None):
    try:
        parsed = json.loads(raw or "[]")
        return [str(x) for x in parsed] if isinstance(parsed, list) else (fallback or [])
    except Exception:
        return fallback or []


def _format_dt_timestamp(dt_obj):
    if dt_obj is None:
        return ""
    try:
        return dt_obj.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(dt_obj)


class InferenceService(object):
    """Orchestration service for the ``/burst/inference/`` 3-column cockpit."""

    def __init__(self):
        self.logger = get_logger(self.__class__.__module__)
        self.operation_service = OperationService()

    # ---------------------------------------------------------------- Project queries

    @staticmethod
    def _query_project_entities(project_id, index_cls, limit=50):
        dao.session.open_session()
        try:
            query = (
                dao.session.query(index_cls)
                .join(Operation, index_cls.fk_from_operation == Operation.id)
                .outerjoin(
                    Links,
                    and_(
                        or_(
                            Links.fk_from_datatype == index_cls.id,
                            Links.fk_from_datatype == index_cls.fk_datatype_group,
                        ),
                        Links.fk_to_project == project_id,
                    ),
                )
                .filter(index_cls.invalid == False)
                .filter(or_(Operation.fk_launched_in == project_id, Links.fk_to_project == project_id))
                .order_by(desc(index_cls.id))
                .distinct()
            )
            return query.limit(max(1, int(limit))).all()
        except SQLAlchemyError:
            dao.session.rollback()
            LOGGER.exception("Failed querying %s for project %s", index_cls.__name__, project_id)
            return []
        finally:
            dao.session.close_session()

    @staticmethod
    def _require_project_gid(project_id, raw_gid, expected_cls, field_label, required=True):
        raw_str = "" if raw_gid is None else str(raw_gid).strip()
        if not raw_str:
            if required:
                raise LaunchException("A valid {} GID must be provided.".format(field_label))
            return None
        idx = load_entity_in_project(raw_gid, project_id, expected_cls=expected_cls)
        if idx is None:
            raise LaunchException(
                "{} {!r} was not found or is not accessible in this project.".format(field_label, raw_gid)
            )
        return str(idx.gid)

    @staticmethod
    def _validate_view_model_project_refs(view_model, project_id):
        vm_cls = type(view_model)
        for attr_name in vm_cls.declarative_attrs:
            attr_def = getattr(vm_cls, attr_name, None)
            if not isinstance(attr_def, DataTypeGidAttr) or attr_name in (
                "gid",
                "parent_burst",
                "operation_group_gid",
            ):
                continue
            val = getattr(view_model, attr_name, None)
            if val is None:
                continue
            expected_cls = None
            linked_cls = getattr(attr_def, "field_type", None)
            if hasattr(attr_def, "linked_datatype"):
                linked_cls = attr_def.linked_datatype
            if load_entity_in_project(val, project_id) is None:
                raise LaunchException(
                    "Referenced {} ({!r}) was not found or is not accessible in this project.".format(
                        attr_name, val
                    )
                )

    @staticmethod
    def _query_recent_operations(project_id, limit=15):
        dao.session.open_session()
        try:
            return (
                dao.session.query(Operation)
                .options(joinedload(Operation.algorithm))
                .join(Algorithm, Operation.fk_from_algo == Algorithm.id)
                .filter(
                    Operation.fk_launched_in == project_id,
                    Algorithm.classname.in_(_SBI_ADAPTER_NAMES),
                )
                .order_by(desc(Operation.id))
                .limit(max(1, int(limit)))
                .all()
            )
        except SQLAlchemyError:
            dao.session.rollback()
            LOGGER.exception("Failed querying recent SBI operations for project %s", project_id)
            return []
        finally:
            dao.session.close_session()

    def get_inference_history(self, project_id):
        """Return persisted SBI assets and recent SBI operations for Col 1."""
        banks = []
        for b in self._query_project_entities(project_id, SimulationBankIndex):
            banks.append(
                {
                    "gid": str(b.gid),
                    "display_name": b.display_name,
                    "n_sims": int(b.n_sims or 0),
                    "n_valid": int(b.n_valid or 0),
                    "param_dim": int(b.param_dim or 0),
                    "feature_dim": int(b.feature_dim or 0),
                    "param_names": _parse_json_list_str(b.param_names),
                    "simulator_gid": str(b.simulator_gid or ""),
                    "operation_id": b.fk_from_operation,
                    "date": _format_dt_timestamp(b.create_date),
                }
            )

        posteriors = []
        for p in self._query_project_entities(project_id, AmortizedPosteriorIndex):
            posteriors.append(
                {
                    "gid": str(p.gid),
                    "display_name": p.display_name,
                    "estimator_kind": str(p.estimator_kind or "MAF"),
                    "ensemble_size": int(p.ensemble_size or 1),
                    "backend_kind": str(p.backend_kind or "cpp"),
                    "param_dim": int(p.param_dim or 0),
                    "feature_dim": int(p.feature_dim or 0),
                    "param_names": _parse_json_list_str(p.param_names),
                    "feature_names": _parse_json_list_str(p.feature_names),
                    "operation_id": p.fk_from_operation,
                    "date": _format_dt_timestamp(p.create_date),
                }
            )

        calibrations = []
        for c in self._query_project_entities(project_id, PosteriorCalibrationReportIndex):
            calibrations.append(
                {
                    "gid": str(c.gid),
                    "display_name": c.display_name,
                    "n_calibration": int(c.n_calibration or 0),
                    "n_posterior_samples": int(c.n_posterior_samples or 0),
                    "param_dim": int(c.param_dim or 0),
                    "param_names": _parse_json_list_str(c.param_names),
                    "min_ks_pvalue": float(c.min_ks_pvalue) if c.min_ks_pvalue is not None else None,
                    "operation_id": c.fk_from_operation,
                    "date": _format_dt_timestamp(c.create_date),
                }
            )

        results = []
        for r in self._query_project_entities(project_id, PosteriorResultIndex):
            results.append(
                {
                    "gid": str(r.gid),
                    "display_name": r.display_name,
                    "n_samples": int(r.n_samples or 0),
                    "param_dim": int(r.param_dim or 0),
                    "param_names": _parse_json_list_str(r.param_names),
                    "simulator_gid": str(r.simulator_gid or ""),
                    "has_active_subspace": bool(r.has_active_subspace),
                    "operation_id": r.fk_from_operation,
                    "date": _format_dt_timestamp(r.create_date),
                }
            )

        recent_ops = []
        for op in self._query_recent_operations(project_id):
            algo_name = op.algorithm.displayname if op.algorithm else "SBI Operation"
            recent_ops.append(
                {
                    "id": int(op.id),
                    "name": str(algo_name),
                    "status": str(op.status),
                    "has_finished": bool(has_finished(op.status)),
                    "additional_info": str(op.additional_info or ""),
                    "date": _format_dt_timestamp(op.completion_date or op.create_date),
                }
            )

        return {
            "banks": banks,
            "posteriors": posteriors,
            "calibrations": calibrations,
            "results": results,
            "recent_operations": recent_ops,
        }

    def get_project_inputs(self, project_id):
        """Return project datatypes needed for Col 2 wizard dropdown selectors."""
        connectivities = [
            {"gid": str(c.gid), "label": "{} ({} regions)".format(c.display_name, c.number_of_regions)}
            for c in self._query_project_entities(project_id, ConnectivityIndex)
        ]
        mosaic_networks = [
            {"gid": str(m.gid), "label": m.display_name}
            for m in self._query_project_entities(project_id, MosaicNetworkIndex)
        ]
        time_series = [
            {"gid": str(ts.gid), "label": "{} (ID:{})".format(ts.display_name, ts.id)}
            for ts in self._query_project_entities(project_id, TimeSeriesIndex)
        ]
        history = self.get_inference_history(project_id)
        return {
            "connectivities": connectivities,
            "mosaic_networks": mosaic_networks,
            "time_series": time_series,
            **history,
        }

    # ---------------------------------------------------------------- Step config & ViewModels

    @staticmethod
    def coerce_step_values(step_index, data):
        """Coerce raw HTTP POST/dict parameters for a given wizard step into typed config values."""
        step = int(step_index)
        raw = data or {}
        out = {}

        if step == 1:
            for key in ("mosaic_network", "connectivity", "priors_json", "features_json", "backend"):
                if key in raw:
                    out[key] = str(raw.get(key) or "").strip()
            if "simulation_length" in raw:
                out["simulation_length"] = _parse_float(raw["simulation_length"], 200.0, "simulation_length")
            if "monitor_period" in raw:
                out["monitor_period"] = _parse_float(raw["monitor_period"], 1.0, "monitor_period")
            if "n_sims" in raw:
                out["n_sims"] = _parse_int(raw["n_sims"], 256, "n_sims")
            if "chunk_size" in raw:
                out["chunk_size"] = _parse_int(raw["chunk_size"], 0, "chunk_size")
            if "seed" in raw:
                out["seed"] = _parse_int(raw["seed"], 42, "seed")
            if "noise_seed" in raw:
                out["noise_seed"] = _parse_int(raw["noise_seed"], 1337, "noise_seed")
            return out

        if step == 2:
            for key in ("simulation_bank", "estimator_kind", "hidden_dims_json", "attn_type", "backend"):
                if key in raw:
                    out[key] = str(raw.get(key) or "").strip()
            for key, default in (
                ("ensemble_size", 1),
                ("n_blocks_or_components", 5),
                ("n_epochs", 80),
                ("batch_size", 64),
                ("patience", 15),
                ("n_calibration_sims", 32),
                ("calibration_posterior_samples", 100),
                ("seed", 42),
                ("noise_seed", 1337),
            ):
                if key in raw:
                    out[key] = _parse_int(raw[key], default, key)
            if "learning_rate" in raw:
                out["learning_rate"] = _parse_float(raw["learning_rate"], 1e-3, "learning_rate")
            if "validation_fraction" in raw:
                out["validation_fraction"] = _parse_float(raw["validation_fraction"], 0.1, "validation_fraction")
            for key, default in (("save_simulation_bank", False), ("run_calibration", True)):
                if key in raw:
                    out[key] = _parse_bool(raw[key], default)
            return out

        if step == 3:
            for key in ("posterior", "calibration_bank", "mosaic_network", "connectivity"):
                if key in raw:
                    out[key] = str(raw.get(key) or "").strip()
            if "simulation_length" in raw:
                out["simulation_length"] = _parse_float(raw["simulation_length"], 200.0, "simulation_length")
            if "monitor_period" in raw:
                out["monitor_period"] = _parse_float(raw["monitor_period"], 1.0, "monitor_period")
            for key, default in (
                ("n_calibration", 64),
                ("n_posterior_samples", 100),
                ("seed", 123),
                ("noise_seed", 2025),
            ):
                if key in raw:
                    out[key] = _parse_int(raw[key], default, key)
            return out

        if step == 4:
            for key in ("posterior", "observed_time_series", "x_obs_json", "compare_result"):
                if key in raw:
                    out[key] = str(raw.get(key) or "").strip()
            if "n_samples" in raw:
                out["n_samples"] = _parse_int(raw["n_samples"], 2000, "n_samples")
            if "seed" in raw:
                out["seed"] = _parse_int(raw["seed"], 0, "seed")
            if "compute_active_subspace" in raw:
                out["compute_active_subspace"] = _parse_bool(raw["compute_active_subspace"], True)
            return out

        return out

    @staticmethod
    def validate_step_config(step_index, cfg, step1_cfg=None, project_id=None):
        """Validate step parameters early and return a list of field/global error strings."""
        errors = []
        step = int(step_index)

        def _check_ref(raw_gid, expected_cls, label):
            if raw_gid is None or not str(raw_gid).strip():
                return True
            if normalize_uuid_hex(raw_gid) is None:
                errors.append("{} GID {!r} is not a valid UUID.".format(label, raw_gid))
                return False
            if project_id is not None and load_entity_in_project(raw_gid, project_id, expected_cls=expected_cls) is None:
                errors.append("{} {!r} is not accessible in the current project.".format(label, raw_gid))
                return False
            return True

        try:
            if step == 1:
                parse_prior_spec_json(cfg.get("priors_json"))
                parse_feature_pipeline_json(cfg.get("features_json"))
                _check_ref(cfg.get("mosaic_network"), MosaicNetworkIndex, "mosaic_network")
                _check_ref(cfg.get("connectivity"), ConnectivityIndex, "connectivity")
                if not _clean_gid(cfg.get("mosaic_network")) and not _clean_gid(cfg.get("connectivity")):
                    errors.append("Select either a Mosaic Network or a Connectivity.")
                if int(cfg.get("n_sims", 0)) <= 0:
                    errors.append("n_sims must be positive.")
            elif step == 2:
                parse_hidden_dims_json(cfg.get("hidden_dims_json", "[32, 32]"))
                _check_ref(cfg.get("simulation_bank"), SimulationBankIndex, "simulation_bank")
                _check_ref(cfg.get("mosaic_network"), MosaicNetworkIndex, "mosaic_network")
                _check_ref(cfg.get("connectivity"), ConnectivityIndex, "connectivity")
                has_bank = bool(_clean_gid(cfg.get("simulation_bank")))
                if not has_bank:
                    s1 = step1_cfg or {}
                    _check_ref(s1.get("mosaic_network"), MosaicNetworkIndex, "Step 1 mosaic_network")
                    _check_ref(s1.get("connectivity"), ConnectivityIndex, "Step 1 connectivity")
                    if not _clean_gid(s1.get("mosaic_network")) and not _clean_gid(s1.get("connectivity")):
                        errors.append("Select a Simulation Bank or configure a Network/Connectivity in Step 1.")
                if int(cfg.get("n_epochs", 0)) <= 0:
                    errors.append("n_epochs must be positive.")
            elif step == 3:
                _check_ref(cfg.get("posterior"), AmortizedPosteriorIndex, "posterior")
                _check_ref(cfg.get("calibration_bank"), SimulationBankIndex, "calibration_bank")
                _check_ref(cfg.get("mosaic_network"), MosaicNetworkIndex, "mosaic_network")
                _check_ref(cfg.get("connectivity"), ConnectivityIndex, "connectivity")
                if not _clean_gid(cfg.get("posterior")):
                    errors.append("Select an Amortized Posterior to calibrate.")
            elif step == 4:
                _check_ref(cfg.get("posterior"), AmortizedPosteriorIndex, "posterior")
                _check_ref(cfg.get("observed_time_series"), TimeSeriesIndex, "observed_time_series")
                _check_ref(cfg.get("compare_result"), PosteriorResultIndex, "compare_result")
                if not _clean_gid(cfg.get("posterior")):
                    errors.append("Select an Amortized Posterior for inference.")
                if not _clean_gid(cfg.get("observed_time_series")) and not str(cfg.get("x_obs_json") or "").strip():
                    errors.append("Select an Observed TimeSeries or enter x_obs JSON.")
                elif str(cfg.get("x_obs_json") or "").strip():
                    parse_x_obs_json(cfg.get("x_obs_json"))
        except LaunchException as err:
            errors.append(str(err))
        return errors

    @staticmethod
    def build_prior_bank_view_model(cfg):
        return SimulatePriorBankModel(
            mosaic_network=_as_uuid_or_none(cfg.get("mosaic_network")),
            connectivity=_as_uuid_or_none(cfg.get("connectivity")),
            priors_json=str(cfg.get("priors_json") or ""),
            features_json=str(cfg.get("features_json") or '["mean", "std"]'),
            simulation_length=float(cfg.get("simulation_length", 200.0)),
            monitor_period=float(cfg.get("monitor_period", 1.0)),
            n_sims=int(cfg.get("n_sims", 256)),
            chunk_size=int(cfg.get("chunk_size", 0)),
            seed=int(cfg.get("seed", 42)),
            noise_seed=int(cfg.get("noise_seed", 1337)),
            backend=str(cfg.get("backend") or "auto"),
        )

    @staticmethod
    def build_train_cde_view_model(cfg, step1_cfg):
        s1 = step1_cfg or {}
        bank_uuid = _as_uuid_or_none(cfg.get("simulation_bank"))
        mosaic_src = cfg.get("mosaic_network") if cfg.get("mosaic_network") else s1.get("mosaic_network")
        conn_src = cfg.get("connectivity") if cfg.get("connectivity") else s1.get("connectivity")
        return TrainCdePosteriorModel(
            simulation_bank=bank_uuid,
            mosaic_network=_as_uuid_or_none(mosaic_src),
            connectivity=_as_uuid_or_none(conn_src),
            priors_json=str(cfg.get("priors_json") or s1.get("priors_json") or ""),
            features_json=str(cfg.get("features_json") or s1.get("features_json") or '["mean", "std"]'),
            simulation_length=float(cfg.get("simulation_length", s1.get("simulation_length", 200.0))),
            monitor_period=float(cfg.get("monitor_period", s1.get("monitor_period", 1.0))),
            n_sims=int(cfg.get("n_sims", s1.get("n_sims", 256))),
            chunk_size=int(cfg.get("chunk_size", s1.get("chunk_size", 0))),
            save_simulation_bank=bool(cfg.get("save_simulation_bank", False)),
            run_calibration=bool(cfg.get("run_calibration", True)),
            n_calibration_sims=int(cfg.get("n_calibration_sims", 32)),
            calibration_posterior_samples=int(cfg.get("calibration_posterior_samples", 100)),
            estimator_kind=str(cfg.get("estimator_kind") or "MAF"),
            ensemble_size=int(cfg.get("ensemble_size", 1)),
            hidden_dims_json=str(cfg.get("hidden_dims_json") or "[32, 32]"),
            n_blocks_or_components=int(cfg.get("n_blocks_or_components", 5)),
            n_epochs=int(cfg.get("n_epochs", 80)),
            batch_size=int(cfg.get("batch_size", 64)),
            learning_rate=float(cfg.get("learning_rate", 1e-3)),
            patience=int(cfg.get("patience", 15)),
            validation_fraction=float(cfg.get("validation_fraction", 0.1)),
            attn_type=str(cfg.get("attn_type") or "softmax"),
            seed=int(cfg.get("seed", 42)),
            noise_seed=int(cfg.get("noise_seed", 1337)),
            backend=str(cfg.get("backend") or "auto"),
        )

    @staticmethod
    def build_calibrate_view_model(cfg, step1_cfg=None, context_bank_gid=None):
        s1 = step1_cfg or {}
        cal_bank = _as_uuid_or_none(cfg.get("calibration_bank") or context_bank_gid)
        mosaic_uuid = _as_uuid_or_none(cfg.get("mosaic_network") or s1.get("mosaic_network"))
        conn_uuid = _as_uuid_or_none(cfg.get("connectivity") or s1.get("connectivity"))
        # If explicit simulator was selected, let it run held-out calibration; otherwise use calibration_bank
        if _as_uuid_or_none(cfg.get("calibration_bank")) is not None:
            mosaic_uuid = _as_uuid_or_none(cfg.get("mosaic_network"))
            conn_uuid = _as_uuid_or_none(cfg.get("connectivity"))
        return CalibratePosteriorModel(
            posterior=_as_uuid_or_none(cfg.get("posterior")),
            calibration_bank=cal_bank if (mosaic_uuid is None and conn_uuid is None) else _as_uuid_or_none(cfg.get("calibration_bank")),
            mosaic_network=mosaic_uuid,
            connectivity=conn_uuid,
            simulation_length=float(cfg.get("simulation_length", s1.get("simulation_length", 200.0))),
            monitor_period=float(cfg.get("monitor_period", s1.get("monitor_period", 1.0))),
            n_calibration=int(cfg.get("n_calibration", 64)),
            n_posterior_samples=int(cfg.get("n_posterior_samples", 100)),
            seed=int(cfg.get("seed", 123)),
            noise_seed=int(cfg.get("noise_seed", 2025)),
        )

    @staticmethod
    def build_infer_view_model(cfg):
        return InferPosteriorModel(
            posterior=_as_uuid_or_none(cfg.get("posterior")),
            observed_time_series=_as_uuid_or_none(cfg.get("observed_time_series")),
            x_obs_json=str(cfg.get("x_obs_json") or ""),
            n_samples=int(cfg.get("n_samples", 2000)),
            seed=int(cfg.get("seed", 0)),
            compute_active_subspace=bool(cfg.get("compute_active_subspace", True)),
        )

    # ---------------------------------------------------------------- Operation execution & context sync

    @staticmethod
    def _collect_operation_datatypes(operation_id):
        created = {"banks": [], "posteriors": [], "calibrations": [], "results": []}
        mapping = (
            ("banks", SimulationBankIndex),
            ("posteriors", AmortizedPosteriorIndex),
            ("calibrations", PosteriorCalibrationReportIndex),
            ("results", PosteriorResultIndex),
        )
        for key, idx_cls in mapping:
            try:
                rows = dao.get_generic_entity(idx_cls, operation_id, "fk_from_operation")
            except Exception:
                rows = []
            for row in rows or []:
                created[key].append({"gid": str(row.gid), "display_name": row.display_name})
        return created

    @staticmethod
    def apply_created_datatypes_to_context(context, created):
        """Sync newly created SBI datatypes into ``InferenceContext`` selections and step forms."""
        updates = {}
        if created.get("banks"):
            bank_gid = created["banks"][0]["gid"]
            updates["selected_bank_gid"] = bank_gid
            context.update_step_config(2, {"simulation_bank": bank_gid})
        if created.get("posteriors"):
            post_gid = created["posteriors"][0]["gid"]
            updates["selected_posterior_gid"] = post_gid
            context.update_step_config(3, {"posterior": post_gid})
            context.update_step_config(4, {"posterior": post_gid})
            updates["active_viz_tab"] = "loss"
        if created.get("calibrations"):
            cal_gid = created["calibrations"][0]["gid"]
            updates["selected_calibration_gid"] = cal_gid
            updates["active_viz_tab"] = "calibration"
        if created.get("results"):
            res_gid = created["results"][0]["gid"]
            prev_gid = context.selected_result_gid
            if prev_gid and prev_gid != res_gid and not context.compare_result_gid:
                updates["compare_result_gid"] = prev_gid
            updates["selected_result_gid"] = res_gid
            updates["active_viz_tab"] = "pairplot"
        if updates:
            context.update_state(**updates)
        return context.state

    def _safe_run_async(self, operation_id, adapter):
        try:
            self.operation_service.launch_operation(
                operation_id, send_to_cluster=False, adapter_instance=adapter
            )
        except Exception as err:
            self.logger.exception("Async SBI operation %s failed: %s", operation_id, err)

    def launch_adapter(self, user, project, context, adapter_cls, view_model, sync=False):
        """Validate ``view_model``, create an ``Operation``, and run it sync or async."""
        self._validate_view_model_project_refs(view_model, project.id)
        algo = dao.get_algorithm_by_module(adapter_cls.__module__, adapter_cls.__name__)
        if algo is None:
            raise LaunchException("Adapter {} is not registered in TVB database.".format(adapter_cls.__name__))

        adapter = ABCAdapter.build_adapter(algo)
        adapter.current_project_id = project.id
        adapter.configure(view_model)

        if not self.operation_service.fits_max_operation_size(adapter, view_model, project.id):
            raise LaunchException("Operation exceeds maximum project storage quota.")

        operation = self.operation_service.prepare_operation(
            user.id, project, algo, visible=True, view_model=view_model
        )
        context.update_state(last_operation_id=int(operation.id))

        if sync:
            self.operation_service.launch_operation(
                operation.id, send_to_cluster=False, adapter_instance=adapter
            )
            fresh_op = dao.get_operation_by_id(operation.id)
            created = self._collect_operation_datatypes(operation.id)
            state = self.apply_created_datatypes_to_context(context, created)
            return {
                "status": "error" if fresh_op.status == STATUS_ERROR else "finished",
                "operation_id": int(operation.id),
                "operation_status": str(fresh_op.status),
                "additional_info": str(fresh_op.additional_info or ""),
                "created": created,
                "state": state,
            }

        thread = threading.Thread(
            target=self._safe_run_async,
            kwargs={"operation_id": operation.id, "adapter": adapter},
        )
        thread.start()
        fresh_op = dao.get_operation_by_id(operation.id)
        if fresh_op is not None and fresh_op.status == STATUS_FINISHED:
            created = self._collect_operation_datatypes(operation.id)
            state = self.apply_created_datatypes_to_context(context, created)
            return {
                "status": "finished",
                "operation_id": int(operation.id),
                "operation_status": str(fresh_op.status),
                "created": created,
                "state": state,
            }
        return {
            "status": "started",
            "operation_id": int(operation.id),
            "operation_status": str(fresh_op.status if fresh_op else "started"),
            "created": {"banks": [], "posteriors": [], "calibrations": [], "results": []},
            "state": context.state,
        }

    def get_operation_status(self, operation_id, project_id, context=None):
        op = dao.get_operation_by_id(int(operation_id))
        if op is None or int(op.fk_launched_in) != int(project_id):
            return {"status": "error", "error": "Operation {} not found in current project.".format(operation_id)}

        created = self._collect_operation_datatypes(op.id)
        if op.status == STATUS_FINISHED and context is not None:
            self.apply_created_datatypes_to_context(context, created)

        return {
            "status": (
                "finished"
                if op.status == STATUS_FINISHED
                else ("error" if op.status == STATUS_ERROR else "running")
            ),
            "operation_id": int(op.id),
            "operation_status": str(op.status),
            "has_finished": bool(has_finished(op.status)),
            "additional_info": str(op.additional_info or ""),
            "created": created,
            "state": context.state if context is not None else {},
        }

    # ---------------------------------------------------------------- Selection & 1-click reuse

    def select_entity_into_context(self, context, kind, gid, compare_gid=None):
        project_id = context.project.id
        if kind == "bank":
            clean = self._require_project_gid(project_id, gid, SimulationBankIndex, "SimulationBank")
            context.update_step_config(2, {"simulation_bank": clean})
            return context.update_state(selected_bank_gid=clean, current_step=2)

        if kind == "posterior":
            clean = self._require_project_gid(project_id, gid, AmortizedPosteriorIndex, "AmortizedPosterior")
            context.update_step_config(3, {"posterior": clean})
            context.update_step_config(4, {"posterior": clean})
            return context.update_state(selected_posterior_gid=clean, active_viz_tab="loss")

        if kind == "calibration":
            clean = self._require_project_gid(
                project_id, gid, PosteriorCalibrationReportIndex, "PosteriorCalibrationReport"
            )
            return context.update_state(selected_calibration_gid=clean, active_viz_tab="calibration")

        if kind == "result":
            clean = self._require_project_gid(project_id, gid, PosteriorResultIndex, "PosteriorResult")
            updates = {"selected_result_gid": clean, "active_viz_tab": "pairplot"}
            if compare_gid is not None:
                clean_cmp = self._require_project_gid(
                    project_id, compare_gid, PosteriorResultIndex, "compare_result", required=False
                )
                if clean_cmp == clean:
                    clean_cmp = None
                updates["compare_result_gid"] = clean_cmp
                context.update_step_config(4, {"compare_result": clean_cmp or ""})
            elif context.compare_result_gid == clean:
                updates["compare_result_gid"] = None
                context.update_step_config(4, {"compare_result": ""})
            return context.update_state(**updates)

        raise LaunchException("Unsupported entity kind {!r}.".format(kind))

    def reuse_posterior(
        self,
        user,
        project,
        context,
        posterior_gid,
        observation_gid=None,
        x_obs_json="",
        n_samples=2000,
        seed=0,
        compute_active_subspace=True,
        compare_result_gid=None,
        sync=False,
    ):
        """1-click reuse of an existing ``AmortizedPosterior`` on a new observation recording."""
        raw_post = posterior_gid if (posterior_gid is not None and str(posterior_gid).strip()) else context.selected_posterior_gid
        if raw_post is None or not str(raw_post).strip():
            raise LaunchException("Select an AmortizedPosterior before reusing it on an observation.")
        clean_post = self._require_project_gid(project.id, raw_post, AmortizedPosteriorIndex, "AmortizedPosterior")

        clean_obs = self._require_project_gid(
            project.id, observation_gid, TimeSeriesIndex, "observed_time_series", required=False
        )
        x_obs_str = str(x_obs_json or "").strip()
        if not clean_obs and not x_obs_str:
            raise LaunchException("Select an observed TimeSeries or provide x_obs JSON to infer posterior.")

        # Preserve prior active result for side-by-side comparison unless explicitly cleared
        if compare_result_gid is not None:
            eff_compare = self._require_project_gid(
                project.id, compare_result_gid, PosteriorResultIndex, "compare_result", required=False
            )
        elif context.selected_result_gid:
            eff_compare = (
                str(load_entity_in_project(context.selected_result_gid, project.id, expected_cls=PosteriorResultIndex).gid)
                if load_entity_in_project(context.selected_result_gid, project.id, expected_cls=PosteriorResultIndex)
                else None
            )
        else:
            eff_compare = None

        step4_vals = {
            "posterior": clean_post,
            "observed_time_series": clean_obs or "",
            "x_obs_json": "" if clean_obs else x_obs_str,
            "n_samples": int(n_samples),
            "seed": int(seed),
            "compute_active_subspace": bool(compute_active_subspace),
            "compare_result": eff_compare or "",
        }
        context.update_step_config(4, step4_vals)
        context.update_state(
            selected_posterior_gid=clean_post,
            compare_result_gid=eff_compare,
            current_step=4,
        )
        vm = self.build_infer_view_model(step4_vals)
        return self.launch_adapter(user, project, context, InferPosteriorAdapter, vm, sync=sync)

    # ---------------------------------------------------------------- Col 3 visualizer rendering

    @staticmethod
    def _resolve_latest_gid(project_id, index_cls, preferred_gid, fallback_gid=None):
        if preferred_gid is not None and str(preferred_gid).strip():
            idx = load_entity_in_project(preferred_gid, project_id, expected_cls=index_cls)
            if idx is None:
                raise LaunchException(
                    "Requested {} {!r} was not found or is not accessible in this project.".format(
                        index_cls.__name__, preferred_gid
                    )
                )
            return str(idx.gid)
        if fallback_gid is not None and str(fallback_gid).strip():
            idx = load_entity_in_project(fallback_gid, project_id, expected_cls=index_cls)
            if idx is not None:
                return str(idx.gid)
        rows = InferenceService._query_project_entities(project_id, index_cls, limit=1)
        return str(rows[0].gid) if rows else None

    @staticmethod
    def _build_visualizer(viz_cls, project_id):
        viz = viz_cls()
        viz.current_project_id = project_id
        return viz

    def render_loss(self, project_id, context, posterior_gid=None):
        gid = self._resolve_latest_gid(
            project_id, AmortizedPosteriorIndex, posterior_gid, fallback_gid=context.selected_posterior_gid
        )
        updates = {"active_viz_tab": "loss"}
        if gid:
            updates["selected_posterior_gid"] = gid
        context.update_state(**updates)
        return self._build_visualizer(CdeTrainingLossVisualizer, project_id).prepare_display_params(
            gid, is_embedded=True
        )

    def render_calibration(self, project_id, context, report_gid=None):
        gid = self._resolve_latest_gid(
            project_id, PosteriorCalibrationReportIndex, report_gid, fallback_gid=context.selected_calibration_gid
        )
        updates = {"active_viz_tab": "calibration"}
        if gid:
            updates["selected_calibration_gid"] = gid
        context.update_state(**updates)
        return self._build_visualizer(PosteriorCalibrationDashboard, project_id).prepare_display_params(
            gid, is_embedded=True
        )

    def render_pairplot(self, project_id, context, result_gid=None, compare_result_gid=None):
        gid = self._resolve_latest_gid(
            project_id, PosteriorResultIndex, result_gid, fallback_gid=context.selected_result_gid
        )
        if compare_result_gid is not None:
            cmp_gid = self._require_project_gid(
                project_id, compare_result_gid, PosteriorResultIndex, "compare_result", required=False
            )
            if cmp_gid == gid:
                cmp_gid = None
            context.update_state(compare_result_gid=cmp_gid)
            context.update_step_config(4, {"compare_result": cmp_gid or ""})
        else:
            cmp_gid = None
            if context.compare_result_gid:
                cmp_idx = load_entity_in_project(
                    context.compare_result_gid, project_id, expected_cls=PosteriorResultIndex
                )
                if cmp_idx is not None and str(cmp_idx.gid) != gid:
                    cmp_gid = str(cmp_idx.gid)
                else:
                    context.update_state(compare_result_gid=None)
                    context.update_step_config(4, {"compare_result": ""})
        updates = {"active_viz_tab": "pairplot"}
        if gid:
            updates["selected_result_gid"] = gid
        context.update_state(**updates)
        post_gid = None
        if context.selected_posterior_gid:
            post_idx = load_entity_in_project(
                context.selected_posterior_gid, project_id, expected_cls=AmortizedPosteriorIndex
            )
            if post_idx is not None:
                post_gid = str(post_idx.gid)
        return self._build_visualizer(PosteriorPairplotVisualizer, project_id).prepare_display_params(
            gid,
            compare_result_gid=cmp_gid,
            posterior_gid=post_gid,
            is_embedded=True,
        )

    def render_subspace(self, project_id, context, result_gid=None, posterior_gid=None):
        gid = self._resolve_latest_gid(
            project_id, PosteriorResultIndex, result_gid, fallback_gid=context.selected_result_gid
        )
        if posterior_gid is not None and str(posterior_gid).strip():
            post_gid = self._require_project_gid(
                project_id, posterior_gid, AmortizedPosteriorIndex, "posterior"
            )
        elif context.selected_posterior_gid:
            post_idx = load_entity_in_project(
                context.selected_posterior_gid, project_id, expected_cls=AmortizedPosteriorIndex
            )
            post_gid = str(post_idx.gid) if post_idx is not None else None
        else:
            post_gid = None
        updates = {"active_viz_tab": "subspace"}
        if gid:
            updates["selected_result_gid"] = gid
        context.update_state(**updates)
        return self._build_visualizer(ActiveSubspaceVisualizer, project_id).prepare_display_params(
            gid,
            posterior_gid=post_gid,
            is_embedded=True,
        )
