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
H5 persistence classes for TVB Simulation-Based Inference (SBI) datatypes.
"""

from tvb.core.neotraits.h5 import (
    DataSet,
    H5File,
    Scalar,
    OverflowSafeJson as _OverflowSafeJson,
    JsonSanitizingEncoder as _JsonSanitizingEncoder,
)
from tvb.core.neotraits._h5accessors import _H5_ATTR_MAX_BYTES
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)


class SimulationBankH5(H5File):
    """HDF5 format handler for :class:`tvb.datatypes.inference.SimulationBank`."""

    def __init__(self, path):
        super(SimulationBankH5, self).__init__(path)
        self.theta = DataSet(SimulationBank.theta, self)
        self.features = DataSet(SimulationBank.features, self)
        self.valid_mask = DataSet(SimulationBank.valid_mask, self)
        self.param_names = _OverflowSafeJson(SimulationBank.param_names, self)
        self.feature_names = _OverflowSafeJson(SimulationBank.feature_names, self)
        self.prior_spec = _OverflowSafeJson(SimulationBank.prior_spec, self)
        self.feature_config = _OverflowSafeJson(SimulationBank.feature_config, self)
        self.n_sims = Scalar(SimulationBank.n_sims, self)
        self.n_valid = Scalar(SimulationBank.n_valid, self)
        self.seed = Scalar(SimulationBank.seed, self)
        self.simulator_gid = Scalar(SimulationBank.simulator_gid, self)


class AmortizedPosteriorH5(H5File):
    """HDF5 format handler for :class:`tvb.datatypes.inference.AmortizedPosterior`."""

    def __init__(self, path):
        super(AmortizedPosteriorH5, self).__init__(path)
        self.tvbn_blob = DataSet(AmortizedPosterior.tvbn_blob, self)
        self.loss_history = DataSet(AmortizedPosterior.loss_history, self)
        self.val_loss_history = DataSet(AmortizedPosterior.val_loss_history, self)
        self.param_names = _OverflowSafeJson(AmortizedPosterior.param_names, self)
        self.feature_names = _OverflowSafeJson(AmortizedPosterior.feature_names, self)
        self.prior_spec = _OverflowSafeJson(AmortizedPosterior.prior_spec, self)
        self.feature_config = _OverflowSafeJson(AmortizedPosterior.feature_config, self)
        self.training_metadata = _OverflowSafeJson(AmortizedPosterior.training_metadata, self)
        self.estimator_kind = Scalar(AmortizedPosterior.estimator_kind, self)
        self.ensemble_size = Scalar(AmortizedPosterior.ensemble_size, self)
        self.backend_kind = Scalar(AmortizedPosterior.backend_kind, self)


class PosteriorCalibrationReportH5(H5File):
    """HDF5 format handler for :class:`tvb.datatypes.inference.PosteriorCalibrationReport`."""

    def __init__(self, path):
        super(PosteriorCalibrationReportH5, self).__init__(path)
        self.sbc_ranks = DataSet(PosteriorCalibrationReport.sbc_ranks, self)
        self.coverage_levels = DataSet(PosteriorCalibrationReport.coverage_levels, self)
        self.central_coverage = DataSet(PosteriorCalibrationReport.central_coverage, self)
        self.hpd_coverage = DataSet(PosteriorCalibrationReport.hpd_coverage, self)
        self.shrinkage = DataSet(PosteriorCalibrationReport.shrinkage, self)
        self.zscore = DataSet(PosteriorCalibrationReport.zscore, self)
        self.ks_pvalues = DataSet(PosteriorCalibrationReport.ks_pvalues, self)
        self.param_names = _OverflowSafeJson(PosteriorCalibrationReport.param_names, self)
        self.n_calibration = Scalar(PosteriorCalibrationReport.n_calibration, self)
        self.n_posterior_samples = Scalar(PosteriorCalibrationReport.n_posterior_samples, self)


class PosteriorResultH5(H5File):
    """HDF5 format handler for :class:`tvb.datatypes.inference.PosteriorResult`."""

    def __init__(self, path):
        super(PosteriorResultH5, self).__init__(path)
        self.samples = DataSet(PosteriorResult.samples, self)
        self.log_prob = DataSet(PosteriorResult.log_prob, self)
        self.map_estimate = DataSet(PosteriorResult.map_estimate, self)
        self.posterior_mean = DataSet(PosteriorResult.posterior_mean, self)
        self.posterior_std = DataSet(PosteriorResult.posterior_std, self)
        self.posterior_q05 = DataSet(PosteriorResult.posterior_q05, self)
        self.posterior_q50 = DataSet(PosteriorResult.posterior_q50, self)
        self.posterior_q95 = DataSet(PosteriorResult.posterior_q95, self)
        self.active_eigenvalues = DataSet(PosteriorResult.active_eigenvalues, self)
        self.active_eigenvectors = DataSet(PosteriorResult.active_eigenvectors, self)
        self.x_obs = DataSet(PosteriorResult.x_obs, self)
        self.param_names = _OverflowSafeJson(PosteriorResult.param_names, self)
        self.simulator_gid = Scalar(PosteriorResult.simulator_gid, self)
