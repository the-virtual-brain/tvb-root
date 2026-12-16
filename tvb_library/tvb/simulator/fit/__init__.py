# -*- coding: utf-8 -*-
"""First-class non-JAX differentiable parameter fitting package for TVB."""

from __future__ import annotations

from .inference_bridge import InferencePrior, coerce_fit_priors, fit_params_from_prior
from .linearized import (
    LinearizedMoments,
    analytical_psd,
    find_fixed_point,
    lyapunov_fc,
    model_jacobian,
    network_jacobian,
    warmstart_fc,
)
from .neural_ode import (
    estimate_time_derivatives,
    fine_tune_neural_ode_whole_brain,
    fit_neural_ode_derivatives,
    fit_neural_ode_trajectories,
    make_horizon_curriculum,
    simulate_neural_mass_batch,
)
from .optimizers import AdamWOptimizer, ScipyOptimizer
from ..backend.cpp.ir_adapters import pack_model_params
from .params import (
    Bijector,
    FitParameter,
    FitParamsCatalog,
    Identity,
    Log,
    ParamLayout,
    SigmoidBox,
    Simplex,
    Softplus,
    SoftplusSigma,
    available_fit_params,
)
from .priors import (
    BasePrior,
    GaussianPrior,
    GraphLaplacianPrior,
    LaplacePrior,
    RegularizedHorseshoePrior,
)
from .problem import FitProblem, make_eeg_monitor, simulate
from .result import FitEvalResult, FitResult, LaplaceResult, NutsResult, PathfinderResult
from .samplers import StanLaplaceSampler, StanNutsSampler, StanPathfinderSampler
from .shooting import ShootingProblem
from .targets import BaseTarget, CustomTarget, FeatureTarget, TrajectoryTarget

__all__ = [
    "AdamWOptimizer",
    "BasePrior",
    "BaseTarget",
    "Bijector",
    "CustomTarget",
    "FeatureTarget",
    "FitEvalResult",
    "FitParameter",
    "FitParamsCatalog",
    "FitProblem",
    "FitResult",
    "GaussianPrior",
    "GraphLaplacianPrior",
    "Identity",
    "InferencePrior",
    "LaplacePrior",
    "LaplaceResult",
    "LinearizedMoments",
    "Log",
    "NutsResult",
    "ParamLayout",
    "PathfinderResult",
    "RegularizedHorseshoePrior",
    "ScipyOptimizer",
    "ShootingProblem",
    "SigmoidBox",
    "Simplex",
    "Softplus",
    "SoftplusSigma",
    "StanLaplaceSampler",
    "StanNutsSampler",
    "StanPathfinderSampler",
    "TrajectoryTarget",
    "analytical_psd",
    "available_fit_params",
    "coerce_fit_priors",
    "estimate_time_derivatives",
    "find_fixed_point",
    "fine_tune_neural_ode_whole_brain",
    "fit_neural_ode_derivatives",
    "fit_neural_ode_trajectories",
    "fit_params_from_prior",
    "lyapunov_fc",
    "make_eeg_monitor",
    "make_horizon_curriculum",
    "model_jacobian",
    "network_jacobian",
    "pack_model_params",
    "simulate",
    "simulate_neural_mass_batch",
    "warmstart_fc",
]
