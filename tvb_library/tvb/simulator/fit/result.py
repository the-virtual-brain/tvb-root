# -*- coding: utf-8 -*-
"""Structured result containers for ``tvb.simulator.fit``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class FitEvalResult:
    """Single objective and gradient evaluation from :class:`FitProblem`."""

    loss: float
    grad_z: np.ndarray
    theta: np.ndarray
    data_loss: float
    prior_loss: float
    target_losses: List[float] = field(default_factory=list)
    outputs: List[Any] = field(default_factory=list)
    final_states: List[np.ndarray] = field(default_factory=list)
    adjoint_result: Any = None


@dataclass
class FitResult:
    """Optimization result returned by :mod:`tvb.simulator.fit` optimizers."""

    params: Dict[str, np.ndarray]
    theta: np.ndarray
    z: np.ndarray
    loss: float
    data_loss: float
    prior_loss: float
    success: bool
    n_iter: int
    message: str = ""
    history_loss: List[float] = field(default_factory=list)
    history_grad_norm: List[float] = field(default_factory=list)
    outputs: List[Any] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        """Alias for ``elapsed_seconds`` matching ``SweepResult.elapsed``."""
        return float(self.elapsed_seconds)
