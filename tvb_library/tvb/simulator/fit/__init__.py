# -*- coding: utf-8 -*-
"""First-class non-JAX differentiable parameter fitting package for TVB."""

from __future__ import annotations

from .inference_bridge import InferencePrior, coerce_fit_priors, fit_params_from_prior
from .linearized import LinearizedMoments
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
from .problem import FitProblem
from .result import FitEvalResult, FitResult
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
    "LinearizedMoments",
    "Log",
    "ParamLayout",
    "RegularizedHorseshoePrior",
    "ScipyOptimizer",
    "ShootingProblem",
    "SigmoidBox",
    "Simplex",
    "Softplus",
    "SoftplusSigma",
    "TrajectoryTarget",
    "available_fit_params",
    "coerce_fit_priors",
    "fit_params_from_prior",
    "pack_model_params",
]
