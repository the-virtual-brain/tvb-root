# -*- coding: utf-8 -*-
"""Structured result containers for ``tvb.simulator.fit``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from tvb.basic.repr_html import (
    DetailTable,
    PlotGallery,
    ReprHTMLMixin,
    VisualBlock,
    format_value,
    svg_loss_curve,
)


def _normalize_importance_weights(
    raw_weights: np.ndarray,
    n_draws: int,
    *,
    use_weights: bool,
) -> tuple[Optional[np.ndarray], float]:
    """Return normalized positive importance weights and Kish effective sample size."""
    if (
        not use_weights
        or n_draws <= 0
        or raw_weights.ndim != 1
        or raw_weights.shape[0] != n_draws
    ):
        return None, 0.0
    w_raw = np.asarray(raw_weights, dtype=np.float64)
    w_raw = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
    w_sum = float(np.sum(w_raw))
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        return None, 0.0
    w_norm = w_raw / w_sum
    sum_w2 = float(np.sum(w_norm * w_norm))
    n_eff = (1.0 / sum_w2) if sum_w2 > 0.0 else 0.0
    return w_norm, n_eff


def _summarize_single_param(
    mean_v: np.ndarray,
    draws_v: np.ndarray,
    n_draws: int,
    w_norm: Optional[np.ndarray],
    n_eff: float,
    zero_mean: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and std arrays for a single sampled parameter."""
    mean_arr = np.array(mean_v, dtype=np.float64, copy=True)
    nan_arr = np.full(mean_arr.shape, np.nan, dtype=np.float64)
    draws_k = np.asarray(draws_v, dtype=np.float64)
    if n_draws == 0 or draws_k.shape[0] == 0:
        if zero_mean is None:
            return nan_arr, nan_arr.copy()
        zm = np.array(zero_mean, dtype=np.float64, copy=True)
        return zm, np.full(zm.shape, np.nan, dtype=np.float64)
    if w_norm is not None:
        m_w = np.array(np.tensordot(w_norm, draws_k, axes=(0, 0)), dtype=np.float64, copy=True)
        if n_eff <= 1.0 + 1e-12:
            return m_w, nan_arr
        w_col = w_norm.reshape((n_draws,) + (1,) * (draws_k.ndim - 1))
        diff = draws_k - m_w[np.newaxis, ...]
        var_w = (n_eff / (n_eff - 1.0)) * np.sum(w_col * diff * diff, axis=0)
        return m_w, np.sqrt(np.maximum(var_w, 0.0))
    std_arr = np.std(draws_k, axis=0, ddof=1) if draws_k.shape[0] > 1 else nan_arr
    return mean_arr, std_arr


def _summarize_param_moments(
    param_items: Dict[str, np.ndarray],
    draws_params: Dict[str, np.ndarray],
    n_draws: int,
    raw_weights: np.ndarray,
    *,
    use_weights: bool,
    zero_draws_means: Optional[Dict[str, np.ndarray]] = None,
) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute (possibly importance-weighted) parameter means and standard deviations."""
    w_norm, n_eff = _normalize_importance_weights(
        raw_weights, n_draws, use_weights=use_weights
    )
    param_means: Dict[str, np.ndarray] = {}
    param_stds: Dict[str, np.ndarray] = {}
    for k, mean_v in param_items.items():
        zero_mean = zero_draws_means.get(k) if zero_draws_means is not None else None
        param_means[k], param_stds[k] = _summarize_single_param(
            mean_v, draws_params[k], n_draws, w_norm, n_eff, zero_mean
        )
    return param_means, param_stds


def _finite_stat(arr: np.ndarray, reducer: Any) -> float:
    """Apply *reducer* to finite elements of *arr*, returning NaN when empty."""
    if arr.size == 0:
        return float("nan")
    finite = arr[np.isfinite(arr)]
    return float(reducer(finite)) if finite.size else float("nan")


def _summarize_nuts_single_param(
    mean_v: np.ndarray,
    draws_v: np.ndarray,
    total_draws: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and std arrays for a single multi-chain NUTS parameter."""
    mean_arr = np.array(mean_v, dtype=np.float64, copy=True)
    nan_arr = np.full(mean_arr.shape, np.nan, dtype=np.float64)
    draws_k = np.asarray(draws_v, dtype=np.float64)
    n_flat = draws_k.shape[0] * draws_k.shape[1] if draws_k.ndim >= 2 else 0
    if total_draws == 0 or n_flat == 0:
        return nan_arr, nan_arr.copy()
    if n_flat == 1:
        return mean_arr, nan_arr
    return mean_arr, np.std(draws_k.reshape(-1, *mean_arr.shape), axis=0, ddof=1)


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
        plots = []
        if self.history_loss and len(self.history_loss) >= 2:
            lc = svg_loss_curve(self.history_loss, title="loss", x_label="iter")
            if lc is not None:
                plots.append(lc)
        if self.history_grad_norm and len(self.history_grad_norm) >= 2:
            gc = svg_loss_curve(self.history_grad_norm, title="\u2016grad_z\u2016", x_label="iter")
            if gc is not None:
                plots.append(gc)

        details: Dict[str, Any] = {}
        if plots:
            details["_plots"] = PlotGallery(tuple(plots))
        details["loss"] = format_value(self.loss)
        details["data_loss"] = format_value(self.data_loss)
        details["prior_loss"] = format_value(self.prior_loss)
        details["n_iter"] = self.n_iter
        details["elapsed_seconds"] = f"{format_value(self.elapsed_seconds)} s"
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
            expanded="root" if plots else False,
        )


@dataclass
class PathfinderResult:
    """Variational posterior approximation returned by :class:`StanPathfinderSampler`.

    Attributes
    ----------
    params : Dict[str, np.ndarray]
        Posterior mean parameter estimates keyed by parameter path.
    draws_params : Dict[str, np.ndarray]
        Posterior parameter draws of shape ``(n_draws, *param_shape)`` keyed by path.
    theta : np.ndarray
        Constrained parameter draws of shape ``(n_draws, theta_dim)``.
    u : np.ndarray
        Unconstrained draws of shape ``(n_draws, active_dim)``.
    z : np.ndarray
        Solver unconstrained parameter vectors of shape ``(n_draws, theta_dim)``.
    lp, lp_approx : np.ndarray
        Exact target log-posterior and Taylor variational log-density per draw.
    elbo : float
        Best selected forward-ELBO estimate across paths.
    path_elbos : np.ndarray
        Per-path ELBO estimates of shape ``(num_paths,)``.
    pareto_k : float
        PSIS Pareto tail shape diagnostic :math:`\\hat{k}`.
    psis_weights : np.ndarray
        Normalized PSIS importance weights across candidate path draws.
    inv_metric_diag, inv_metric_dense : np.ndarray
        Shrunk PSIS/Taylor diagonal and dense inverse-mass-matrix estimates.
    psis_resampled : bool
        ``True`` if ``u`` was PSIS-resampled; ``False`` if raw candidate draws.
    """

    params: Dict[str, np.ndarray]
    draws_params: Dict[str, np.ndarray]
    theta: np.ndarray
    u: np.ndarray
    z: np.ndarray
    lp: np.ndarray
    lp_approx: np.ndarray
    elbo: float
    path_elbos: np.ndarray
    pareto_k: float
    psis_weights: np.ndarray
    inv_metric_diag: np.ndarray
    inv_metric_dense: np.ndarray
    num_paths_succeeded: int
    n_grad_evals: int
    n_lp_evals: int
    psis_resampled: bool = True
    elapsed_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        """Alias for ``elapsed_seconds`` matching ``SweepResult.elapsed``."""
        return float(self.elapsed_seconds)

    def summary(self) -> Dict[str, Any]:
        """Return compact diagnostics and parameter moments."""
        n_draws = int(self.u.shape[0]) if self.u.ndim >= 1 else 0
        param_means, param_stds = _summarize_param_moments(
            self.params,
            self.draws_params,
            n_draws,
            self.psis_weights,
            use_weights=(not self.psis_resampled),
        )

        return {
            "elbo": float(self.elbo),
            "pareto_k": float(self.pareto_k),
            "num_paths_succeeded": int(self.num_paths_succeeded),
            "n_draws": n_draws,
            "psis_resampled": bool(self.psis_resampled),
            "n_grad_evals": int(self.n_grad_evals),
            "n_lp_evals": int(self.n_lp_evals),
            "elapsed_seconds": float(self.elapsed_seconds),
            "param_means": param_means,
            "param_stds": param_stds,
        }


@dataclass
class LaplaceResult:
    """Mode-centered Gaussian Laplace posterior approximation from :class:`StanLaplaceSampler`.

    Attributes
    ----------
    params : Dict[str, np.ndarray]
        Posterior mean estimates (PSIS-weighted if ``calculate_lp=True`` and not
        resampled, unweighted draw mean if ``psis_resample=True`` or
        ``calculate_lp=False``, and equal to ``mode`` when ``num_draws=0``).
    mode : Dict[str, np.ndarray]
        Constrained parameter values evaluated at ``u_mode``.
    draws_params : Dict[str, np.ndarray]
        Draws in constrained parameter shapes ``(n_draws, *param_shape)``.
    theta, u, z : np.ndarray
        Constrained, unconstrained, and solver-space draws of shape ``(n_draws, *)``.
    u_mode, theta_mode, z_mode, grad_mode : np.ndarray
        Unconstrained/constrained/solver mode vectors and log-posterior gradient at ``u_mode``.
    lp_mode : float
        Unnormalized log-posterior density evaluated at ``u_mode``.
    hessian_u : np.ndarray
        Central finite-difference Hessian :math:`\\nabla^2_u \\log p(u_{\\text{mode}})` of shape ``(D, D)``.
    hessian_eigenvalues : np.ndarray
        Descending eigenvalues of ``-hessian_u`` before spectral flooring.
    cov_u, chol_cov_u : np.ndarray
        Eigen-regularized inverse-negative-Hessian covariance and its lower Cholesky factor ``L``.
    inv_metric_diag : np.ndarray
        Diagonal marginal variances ``diag(cov_u)`` for NUTS warm-starting.
    log_det_cov, log_evidence, log_evidence_is, elbo, pareto_k : float
        Laplace covariance log-determinant, Gaussian marginal log-evidence, importance-sampled
        log-evidence, ELBO, and PSIS Pareto :math:`\\hat{k}`.
    lp, lp_approx, psis_weights : np.ndarray
        Exact target log-posterior, Gaussian proposal log-density, and normalized PSIS weights.
    trajectory_u, trajectory_lp, trajectory_grad : Optional[np.ndarray]
        Optional L-BFGS optimization history of the winning start when ``save_trajectory=True``.
    hessian_regularized : bool
        ``True`` if any eigenvalue of ``-hessian_u`` was floored or Cholesky jitter was added.
    converged : bool
        ``True`` iff L-BFGS met an objective, gradient, or step tolerance (``False`` when
        ``optimize=False`` or when hitting ``max_lbfgs_iters``).
    lbfgs_iters, lbfgs_term_code, num_starts_succeeded : int
        Iteration count and termination code of the winning start and count of valid starts.
    n_grad_evals, n_lp_evals : int
        Total unconstrained log-posterior+gradient and log-posterior evaluation counts.
    psis_resampled, calculate_lp : bool
        Flags indicating whether draws were PSIS-resampled and whether exact ``lp`` was evaluated.
    elapsed_seconds : float
        Wall-clock sampling time in seconds.
    extra : Dict[str, Any]
        Backend and problem dimension metadata.
    """

    params: Dict[str, np.ndarray]
    mode: Dict[str, np.ndarray]
    draws_params: Dict[str, np.ndarray]
    theta: np.ndarray
    u: np.ndarray
    z: np.ndarray
    u_mode: np.ndarray
    theta_mode: np.ndarray
    z_mode: np.ndarray
    lp_mode: float
    grad_mode: np.ndarray
    hessian_u: np.ndarray
    hessian_eigenvalues: np.ndarray
    cov_u: np.ndarray
    chol_cov_u: np.ndarray
    inv_metric_diag: np.ndarray
    log_det_cov: float
    log_evidence: float
    log_evidence_is: float
    elbo: float
    pareto_k: float
    lp: np.ndarray
    lp_approx: np.ndarray
    psis_weights: np.ndarray
    trajectory_u: Optional[np.ndarray]
    trajectory_lp: Optional[np.ndarray]
    trajectory_grad: Optional[np.ndarray]
    hessian_regularized: bool
    converged: bool
    lbfgs_iters: int
    lbfgs_term_code: int
    num_starts_succeeded: int
    n_grad_evals: int
    n_lp_evals: int
    psis_resampled: bool = False
    calculate_lp: bool = True
    elapsed_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def inv_metric_dense(self) -> np.ndarray:
        """Dense inverse mass matrix ``cov_u`` matching :class:`PathfinderResult`."""
        return self.cov_u

    @property
    def elapsed(self) -> float:
        """Alias for ``elapsed_seconds`` matching ``SweepResult.elapsed``."""
        return float(self.elapsed_seconds)

    def summary(self) -> Dict[str, Any]:
        """Return compact Laplace evidence, curvature, and parameter moment diagnostics."""
        n_draws = int(self.u.shape[0]) if self.u.ndim >= 1 else 0
        param_means, param_stds = _summarize_param_moments(
            self.params,
            self.draws_params,
            n_draws,
            self.psis_weights,
            use_weights=(self.calculate_lp and not self.psis_resampled),
            zero_draws_means=self.mode,
        )

        return {
            "lp_mode": float(self.lp_mode),
            "log_det_cov": float(self.log_det_cov),
            "log_evidence": float(self.log_evidence),
            "log_evidence_is": float(self.log_evidence_is),
            "elbo": float(self.elbo),
            "pareto_k": float(self.pareto_k),
            "n_draws": n_draws,
            "psis_resampled": bool(self.psis_resampled),
            "calculate_lp": bool(self.calculate_lp),
            "hessian_regularized": bool(self.hessian_regularized),
            "converged": bool(self.converged),
            "lbfgs_iters": int(self.lbfgs_iters),
            "num_starts_succeeded": int(self.num_starts_succeeded),
            "n_grad_evals": int(self.n_grad_evals),
            "n_lp_evals": int(self.n_lp_evals),
            "elapsed_seconds": float(self.elapsed_seconds),
            "param_means": param_means,
            "param_stds": param_stds,
        }


@dataclass
class NutsResult:
    """MCMC posterior sample and diagnostics returned by :class:`StanNutsSampler`.

    Attributes
    ----------
    params : Dict[str, np.ndarray]
        Posterior mean estimates across chains and post-warmup draws.
    draws_params : Dict[str, np.ndarray]
        Post-warmup draws of shape ``(num_chains, num_samples, *param_shape)``.
    theta, u, z : np.ndarray
        Post-warmup constrained, unconstrained, and solver-space draws.
    log_prob, accept_stat, stepsize, treedepth, n_leapfrog, divergent, energy : np.ndarray
        Per-draw HMC/NUTS trajectory trace diagnostics.
    adapted_stepsize, inv_metric : np.ndarray
        Per-chain adapted step sizes and final inverse mass matrices.
    rhat, ess_bulk, ess_tail, ebfmi, n_divergent, n_max_treedepth : np.ndarray
        Split-Rhat, bulk/tail rank-normalized ESS, and chain health diagnostics.
    pathfinder_result : Optional[PathfinderResult]
        Optional Pathfinder approximation used to warm-start NUTS.
    laplace_result : Optional[LaplaceResult]
        Optional Laplace approximation used to warm-start NUTS.
    warmup_u : Optional[np.ndarray]
        Unconstrained warmup draws when ``save_warmup=True``.
    """

    params: Dict[str, np.ndarray]
    draws_params: Dict[str, np.ndarray]
    theta: np.ndarray
    u: np.ndarray
    z: np.ndarray
    log_prob: np.ndarray
    accept_stat: np.ndarray
    stepsize: np.ndarray
    adapted_stepsize: np.ndarray
    treedepth: np.ndarray
    n_leapfrog: np.ndarray
    divergent: np.ndarray
    energy: np.ndarray
    inv_metric: np.ndarray
    rhat: np.ndarray
    ess_bulk: np.ndarray
    ess_tail: np.ndarray
    ebfmi: np.ndarray
    n_divergent: np.ndarray
    n_max_treedepth: np.ndarray
    pathfinder_result: Optional[PathfinderResult] = None
    laplace_result: Optional[LaplaceResult] = None
    warmup_u: Optional[np.ndarray] = None
    elapsed_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        """Alias for ``elapsed_seconds`` matching ``SweepResult.elapsed``."""
        return float(self.elapsed_seconds)

    def summary(self) -> Dict[str, Any]:
        """Return compact convergence diagnostics and parameter moments."""
        num_chains = int(self.u.shape[0]) if self.u.ndim >= 2 else 0
        num_samples = int(self.u.shape[1]) if self.u.ndim >= 2 else 0
        total_draws = num_chains * num_samples

        param_means: Dict[str, np.ndarray] = {}
        param_stds: Dict[str, np.ndarray] = {}
        for k, mean_v in self.params.items():
            param_means[k], param_stds[k] = _summarize_nuts_single_param(
                mean_v, self.draws_params[k], total_draws
            )

        return {
            "num_chains": num_chains,
            "num_samples": num_samples,
            "max_rhat": _finite_stat(self.rhat, np.max),
            "min_ess_bulk": _finite_stat(self.ess_bulk, np.min),
            "min_ess_tail": _finite_stat(self.ess_tail, np.min),
            "min_ebfmi": _finite_stat(self.ebfmi, np.min),
            "total_divergent": int(np.sum(self.n_divergent)),
            "total_max_treedepth": int(np.sum(self.n_max_treedepth)),
            "mean_accept_stat": _finite_stat(self.accept_stat, np.mean),
            "adapted_stepsize": np.asarray(self.adapted_stepsize, dtype=np.float64),
            "elapsed_seconds": float(self.elapsed_seconds),
            "param_means": param_means,
            "param_stds": param_stds,
        }
