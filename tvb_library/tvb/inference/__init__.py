# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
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
Simulation-Based Inference (SBI) and Conditional Density Estimation (CDE)
package for The Virtual Brain.
"""

from __future__ import annotations

from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.inference.calibration import (
    active_subspace,
    calibration_plot,
    central_coverage,
    evaluate_calibration,
    hpd_coverage,
    ks_uniformity_pvalues,
    pairplot,
    sbc_histogram,
    sbc_ranks,
    shrinkage_zscore,
)
from tvb.inference.cde import (
    AttnMAFEstimator,
    ConditionalDensityEstimator,
    MAFEstimator,
    MDNEstimator,
    NSFEstimator,
    estimator_from_bytes,
)
from tvb.inference.features_pipeline import (
    FeaturePipeline,
    available_inference_params,
    compile_simulator_for_mc,
)
from tvb.inference.likelihood import (
    GaussianObservationLikelihood,
    LogPosterior,
    adaptive_metropolis,
    aic,
    bic,
    ess_bulk,
    ess_tail,
    importance_sampling,
    laplace_approximation,
    rhat,
    student_t_proposal,
)
from tvb.inference.npe import (
    NPE,
    Standardizer,
    infer_posterior,
    sample_prior_predictive,
    sbi_train_online,
)
from tvb.inference.priors import (
    BoxUniform,
    Gamma,
    LogNormal,
    Normal,
    ProductPrior,
    TruncatedNormal,
    prior_from_dict,
)

__all__ = [
    # Datatypes
    "SimulationBank",
    "AmortizedPosterior",
    "PosteriorCalibrationReport",
    "PosteriorResult",
    # Priors
    "BoxUniform",
    "Gamma",
    "LogNormal",
    "Normal",
    "TruncatedNormal",
    "ProductPrior",
    "prior_from_dict",
    # Feature pipeline & Monte Carlo compilation
    "FeaturePipeline",
    "available_inference_params",
    "compile_simulator_for_mc",
    # Conditional density estimators
    "ConditionalDensityEstimator",
    "MDNEstimator",
    "MAFEstimator",
    "NSFEstimator",
    "AttnMAFEstimator",
    "estimator_from_bytes",
    # Neural posterior estimation & workflows
    "Standardizer",
    "NPE",
    "sample_prior_predictive",
    "sbi_train_online",
    "infer_posterior",
    # Calibration & visualizers
    "sbc_ranks",
    "central_coverage",
    "hpd_coverage",
    "shrinkage_zscore",
    "active_subspace",
    "ks_uniformity_pvalues",
    "evaluate_calibration",
    "sbc_histogram",
    "pairplot",
    "calibration_plot",
    # Likelihood & MCMC diagnostics
    "GaussianObservationLikelihood",
    "LogPosterior",
    "laplace_approximation",
    "student_t_proposal",
    "importance_sampling",
    "adaptive_metropolis",
    "aic",
    "bic",
    "rhat",
    "ess_bulk",
    "ess_tail",
]
