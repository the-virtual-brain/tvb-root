# -*- coding: utf-8 -*-
"""Structured result containers for ``tvb.simulator.fit``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from tvb.basic.repr_html import DetailTable, ReprHTMLMixin, VisualBlock, format_value


@dataclass
class FitEvalResult(ReprHTMLMixin):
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

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        grad_arr = np.asarray(self.grad_z, dtype=np.float64) if self.grad_z is not None else np.zeros(0)
        grad_norm = float(np.linalg.norm(grad_arr)) if grad_arr.size > 0 else 0.0
        is_finite = bool(np.isfinite(self.loss)) and bool(np.isfinite(grad_norm))
        status = ("ready", "Finite") if is_finite else ("unready", "Non-finite")

        details: Dict[str, Any] = {
            "loss": format_value(self.loss),
            "data_loss": format_value(self.data_loss),
            "prior_loss": format_value(self.prior_loss),
            "\u2016grad_z\u2016": format_value(grad_norm),
        }
        if self.target_losses:
            details["target_losses"] = format_value(self.target_losses)
        if self.theta is not None:
            details["theta"] = format_value(self.theta)

        subtitle = f"loss={format_value(self.loss)}, \u2016g\u2016={format_value(grad_norm)}"
        return VisualBlock(
            "single",
            (),
            names="FitEvalResult",
            subtitles=subtitle,
            details=details,
            status=status,
        )


@dataclass
class FitResult(ReprHTMLMixin):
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

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        status = ("ready", "Converged") if self.success else ("unready", "Not converged")
        details: Dict[str, Any] = {
            "loss": format_value(self.loss),
            "data_loss": format_value(self.data_loss),
            "prior_loss": format_value(self.prior_loss),
            "n_iter": self.n_iter,
            "elapsed_seconds": f"{format_value(self.elapsed_seconds)} s",
        }
        if self.message:
            details["message"] = self.message
        if self.params:
            rows = []
            for pname, pval in self.params.items():
                arr = np.asarray(pval)
                rows.append((str(pname), str(arr.shape), format_value(arr)))
            details["fitted_params"] = DetailTable(
                headers=("parameter", "shape", "value"),
                rows=tuple(rows),
                caption="Fitted Parameters",
            )

        subtitle = (
            f"loss={format_value(self.loss)}, "
            f"{self.n_iter} iters, {format_value(self.elapsed_seconds)} s"
        )
        return VisualBlock(
            "single",
            (),
            names="FitResult",
            subtitles=subtitle,
            details=details,
            status=status,
        )
