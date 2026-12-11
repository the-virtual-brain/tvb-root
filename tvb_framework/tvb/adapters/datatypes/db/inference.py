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
SQLAlchemy DB index entities for TVB Simulation-Based Inference (SBI) datatypes.
"""

import json

import numpy as np
from sqlalchemy import Boolean, Column, Float, ForeignKey, Integer, String

from tvb.core.entities.model.model_datatype import DataType
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.storage.h5.file.exceptions import MissingDataSetException


def _safe_load_accessor(accessor, default=None):
    try:
        return accessor.load()
    except MissingDataSetException:
        return default


def _safe_dataset_shape(dataset_accessor):
    try:
        return dataset_accessor.shape
    except MissingDataSetException:
        return None


class SimulationBankIndex(DataType):
    """DB index for :class:`tvb.datatypes.inference.SimulationBank`."""

    id = Column(Integer, ForeignKey(DataType.id), primary_key=True)

    n_sims = Column(Integer, nullable=False, default=0)
    n_valid = Column(Integer, nullable=False, default=0)
    param_dim = Column(Integer, nullable=False, default=0)
    feature_dim = Column(Integer, nullable=False, default=0)
    seed = Column(Integer, nullable=False, default=42)
    param_names = Column(String)
    feature_names = Column(String)
    simulator_gid = Column(String)

    def fill_from_has_traits(self, datatype):
        # type: (SimulationBank) -> None
        super(SimulationBankIndex, self).fill_from_has_traits(datatype)
        pnames = list(datatype.param_names or [])
        fnames = list(datatype.feature_names or [])
        self.n_sims = int(datatype.n_sims)
        self.n_valid = int(datatype.n_valid)
        self.seed = int(datatype.seed)
        self.param_names = json.dumps(pnames)
        self.feature_names = json.dumps(fnames)
        self.simulator_gid = str(datatype.simulator_gid or "")

        theta = getattr(datatype, "theta", None)
        features = getattr(datatype, "features", None)
        self.param_dim = int(theta.shape[1]) if (theta is not None and theta.ndim >= 2) else len(pnames)
        self.feature_dim = (
            int(np.prod(features.shape[1:]))
            if (features is not None and features.ndim >= 2)
            else len(fnames)
        )

    def fill_from_h5(self, h5_file):
        super(SimulationBankIndex, self).fill_from_h5(h5_file)
        pnames = list(_safe_load_accessor(h5_file.param_names, []) or [])
        fnames = list(_safe_load_accessor(h5_file.feature_names, []) or [])
        self.n_sims = int(_safe_load_accessor(h5_file.n_sims, 0))
        self.n_valid = int(_safe_load_accessor(h5_file.n_valid, 0))
        self.seed = int(_safe_load_accessor(h5_file.seed, 42))
        self.param_names = json.dumps(pnames)
        self.feature_names = json.dumps(fnames)
        self.simulator_gid = str(_safe_load_accessor(h5_file.simulator_gid, "") or "")

        theta_shape = _safe_dataset_shape(h5_file.theta)
        feat_shape = _safe_dataset_shape(h5_file.features)
        self.param_dim = int(theta_shape[1]) if (theta_shape is not None and len(theta_shape) >= 2) else len(pnames)
        self.feature_dim = (
            int(np.prod(feat_shape[1:]))
            if (feat_shape is not None and len(feat_shape) >= 2)
            else len(fnames)
        )

    def get_extra_info(self):
        return {
            "Simulations": "{}/{}".format(self.n_valid, self.n_sims),
            "Param dim": str(self.param_dim),
            "Feature dim": str(self.feature_dim),
            "Parameters": self.param_names or "[]",
            "Seed": str(self.seed),
            "Simulator GID": self.simulator_gid or "",
        }

    @property
    def display_name(self):
        return "SimulationBank [{}/{} valid, {}D -> {}F]".format(
            self.n_valid, self.n_sims, self.param_dim, self.feature_dim
        )


class AmortizedPosteriorIndex(DataType):
    """DB index for :class:`tvb.datatypes.inference.AmortizedPosterior`."""

    id = Column(Integer, ForeignKey(DataType.id), primary_key=True)

    estimator_kind = Column(String, nullable=False, default="MAF")
    ensemble_size = Column(Integer, nullable=False, default=1)
    backend_kind = Column(String, nullable=False, default="cpp")
    param_dim = Column(Integer, nullable=False, default=0)
    feature_dim = Column(Integer, nullable=False, default=0)
    param_names = Column(String)
    feature_names = Column(String)

    def fill_from_has_traits(self, datatype):
        # type: (AmortizedPosterior) -> None
        super(AmortizedPosteriorIndex, self).fill_from_has_traits(datatype)
        pnames = list(datatype.param_names or [])
        fnames = list(datatype.feature_names or [])
        tmeta = datatype.training_metadata or {}
        self.estimator_kind = str(datatype.estimator_kind or "MAF")
        self.ensemble_size = int(datatype.ensemble_size)
        self.backend_kind = str(datatype.backend_kind or "cpp")
        self.param_dim = int(tmeta.get("param_dim", len(pnames)))
        self.feature_dim = int(tmeta.get("feature_dim", len(fnames)))
        self.param_names = json.dumps(pnames)
        self.feature_names = json.dumps(fnames)

    def fill_from_h5(self, h5_file):
        super(AmortizedPosteriorIndex, self).fill_from_h5(h5_file)
        pnames = list(_safe_load_accessor(h5_file.param_names, []) or [])
        fnames = list(_safe_load_accessor(h5_file.feature_names, []) or [])
        tmeta = _safe_load_accessor(h5_file.training_metadata, {}) or {}
        self.estimator_kind = str(_safe_load_accessor(h5_file.estimator_kind, "MAF") or "MAF")
        self.ensemble_size = int(_safe_load_accessor(h5_file.ensemble_size, 1))
        self.backend_kind = str(_safe_load_accessor(h5_file.backend_kind, "cpp") or "cpp")
        self.param_dim = int(tmeta.get("param_dim", len(pnames)))
        self.feature_dim = int(tmeta.get("feature_dim", len(fnames)))
        self.param_names = json.dumps(pnames)
        self.feature_names = json.dumps(fnames)

    def get_extra_info(self):
        return {
            "Estimator": self.estimator_kind,
            "Ensemble size": str(self.ensemble_size),
            "Backend": self.backend_kind,
            "Param dim": str(self.param_dim),
            "Feature dim": str(self.feature_dim),
            "Parameters": self.param_names or "[]",
        }

    @property
    def display_name(self):
        return "AmortizedPosterior [{} x{}, {}D]".format(
            self.estimator_kind, self.ensemble_size, self.param_dim
        )


class PosteriorCalibrationReportIndex(DataType):
    """DB index for :class:`tvb.datatypes.inference.PosteriorCalibrationReport`."""

    id = Column(Integer, ForeignKey(DataType.id), primary_key=True)

    n_calibration = Column(Integer, nullable=False, default=0)
    n_posterior_samples = Column(Integer, nullable=False, default=0)
    param_dim = Column(Integer, nullable=False, default=0)
    param_names = Column(String)
    min_ks_pvalue = Column(Float, nullable=True)

    @staticmethod
    def _compute_min_ks_pvalue(ks_pvalues):
        if ks_pvalues is None:
            return None
        arr = np.asarray(ks_pvalues, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return None
        return float(np.min(finite))

    def fill_from_has_traits(self, datatype):
        # type: (PosteriorCalibrationReport) -> None
        super(PosteriorCalibrationReportIndex, self).fill_from_has_traits(datatype)
        pnames = list(datatype.param_names or [])
        self.n_calibration = int(datatype.n_calibration)
        self.n_posterior_samples = int(datatype.n_posterior_samples)
        self.param_names = json.dumps(pnames)

        ranks = getattr(datatype, "sbc_ranks", None)
        self.param_dim = int(ranks.shape[1]) if (ranks is not None and ranks.ndim == 2) else len(pnames)
        self.min_ks_pvalue = self._compute_min_ks_pvalue(getattr(datatype, "ks_pvalues", None))

    def fill_from_h5(self, h5_file):
        super(PosteriorCalibrationReportIndex, self).fill_from_h5(h5_file)
        pnames = list(_safe_load_accessor(h5_file.param_names, []) or [])
        self.n_calibration = int(_safe_load_accessor(h5_file.n_calibration, 0))
        self.n_posterior_samples = int(_safe_load_accessor(h5_file.n_posterior_samples, 0))
        self.param_names = json.dumps(pnames)

        ranks_shape = _safe_dataset_shape(h5_file.sbc_ranks)
        self.param_dim = (
            int(ranks_shape[1])
            if (ranks_shape is not None and len(ranks_shape) == 2)
            else len(pnames)
        )
        self.min_ks_pvalue = self._compute_min_ks_pvalue(_safe_load_accessor(h5_file.ks_pvalues))

    def get_extra_info(self):
        return {
            "Calibration cases": str(self.n_calibration),
            "Posterior samples": str(self.n_posterior_samples),
            "Param dim": str(self.param_dim),
            "Parameters": self.param_names or "[]",
            "Min KS p-value": (
                "{:.4g}".format(self.min_ks_pvalue) if self.min_ks_pvalue is not None else "N/A"
            ),
        }

    @property
    def display_name(self):
        ks_str = "{:.3g}".format(self.min_ks_pvalue) if self.min_ks_pvalue is not None else "N/A"
        return "PosteriorCalibrationReport [{} cal, min KS p={}]".format(self.n_calibration, ks_str)


class PosteriorResultIndex(DataType):
    """DB index for :class:`tvb.datatypes.inference.PosteriorResult`."""

    id = Column(Integer, ForeignKey(DataType.id), primary_key=True)

    n_samples = Column(Integer, nullable=False, default=0)
    param_dim = Column(Integer, nullable=False, default=0)
    param_names = Column(String)
    simulator_gid = Column(String)
    has_active_subspace = Column(Boolean, nullable=False, default=False)

    def fill_from_has_traits(self, datatype):
        # type: (PosteriorResult) -> None
        super(PosteriorResultIndex, self).fill_from_has_traits(datatype)
        pnames = list(datatype.param_names or [])
        samples = getattr(datatype, "samples", None)
        evals = getattr(datatype, "active_eigenvalues", None)
        self.n_samples = int(samples.shape[0]) if (samples is not None and samples.ndim >= 1) else 0
        self.param_dim = (
            int(samples.shape[1])
            if (samples is not None and samples.ndim >= 2)
            else len(pnames)
        )
        self.param_names = json.dumps(pnames)
        self.simulator_gid = str(datatype.simulator_gid or "")
        self.has_active_subspace = bool(evals is not None and evals.size > 0)

    def fill_from_h5(self, h5_file):
        super(PosteriorResultIndex, self).fill_from_h5(h5_file)
        pnames = list(_safe_load_accessor(h5_file.param_names, []) or [])
        samples_shape = _safe_dataset_shape(h5_file.samples)
        evals_shape = _safe_dataset_shape(h5_file.active_eigenvalues)
        self.n_samples = int(samples_shape[0]) if (samples_shape is not None and len(samples_shape) >= 1) else 0
        self.param_dim = (
            int(samples_shape[1])
            if (samples_shape is not None and len(samples_shape) >= 2)
            else len(pnames)
        )
        self.param_names = json.dumps(pnames)
        self.simulator_gid = str(_safe_load_accessor(h5_file.simulator_gid, "") or "")
        self.has_active_subspace = bool(
            evals_shape is not None and len(evals_shape) >= 1 and evals_shape[0] > 0
        )

    def get_extra_info(self):
        return {
            "Samples": str(self.n_samples),
            "Param dim": str(self.param_dim),
            "Parameters": self.param_names or "[]",
            "Active subspace": str(bool(self.has_active_subspace)),
            "Simulator GID": self.simulator_gid or "",
        }

    @property
    def display_name(self):
        return "PosteriorResult [{} samples, {}D]".format(self.n_samples, self.param_dim)
