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
Likelihood-based Bayesian inference utilities, importance sampling, adaptive
Metropolis-Hastings MCMC, Laplace approximations, information criteria, and
rank-normalized split MCMC convergence diagnostics (R-hat, bulk/tail ESS).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
from scipy import stats

from tvb.basic.repr_html import ReprHTMLMixin, VisualBlock, format_value
from tvb.inference.cde import _logsumexp

__all__ = [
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

_LOG_2PI = math.log(2.0 * math.pi)


def _get_cpp_infer():
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None)
    except Exception:
        return None


class GaussianObservationLikelihood(ReprHTMLMixin):
    """
    Parametric Gaussian observation likelihood ``y_obs | theta ~ N(f(theta), Sigma)``.

    Supports scalar standard deviation, diagonal per-feature standard deviation
    vectors, and full positive-definite observation covariance matrices.
    """

    def __init__(
        self,
        forward_model: Callable[[np.ndarray], np.ndarray],
        y_obs: np.ndarray,
        sigma_obs: Union[float, np.ndarray],
        *,
        vectorized: bool = False,
    ) -> None:
        self.forward_model = forward_model
        self.y_obs = np.asarray(y_obs, dtype=np.float64).reshape(-1)
        self.obs_dim = int(self.y_obs.size)
        if self.obs_dim == 0:
            raise ValueError("y_obs must not be empty.")
        self.vectorized = bool(vectorized)

        sig = np.asarray(sigma_obs, dtype=np.float64)
        if sig.ndim == 0:
            s = float(sig)
            if s <= 0.0 or not math.isfinite(s):
                raise ValueError(f"sigma_obs must be positive and finite, got {s}.")
            self._mode = "diag"
            self._inv_std = np.full(self.obs_dim, 1.0 / s, dtype=np.float64)
            self._log_det = 2.0 * self.obs_dim * math.log(s)
            self._chol = None
        elif sig.ndim == 1:
            if sig.shape[0] != self.obs_dim or np.any(sig <= 0.0) or not np.all(np.isfinite(sig)):
                raise ValueError(
                    f"1D sigma_obs must have positive finite length {self.obs_dim}, got {sig.shape}."
                )
            self._mode = "diag"
            self._inv_std = 1.0 / sig
            self._log_det = float(2.0 * np.sum(np.log(sig)))
            self._chol = None
        elif sig.ndim == 2:
            if sig.shape != (self.obs_dim, self.obs_dim):
                raise ValueError(
                    f"2D sigma_obs covariance must have shape ({self.obs_dim}, {self.obs_dim}), got {sig.shape}."
                )
            cov = 0.5 * (sig + sig.T)
            chol = np.linalg.cholesky(cov)
            self._mode = "full"
            self._chol = chol
            self._inv_std = None
            self._log_det = float(2.0 * np.sum(np.log(np.diag(chol))))
        else:
            raise ValueError(f"sigma_obs must be scalar, 1D std, or 2D cov; got {sig.ndim}D.")

    def _eval_forward(self, th2: np.ndarray) -> np.ndarray:
        n = th2.shape[0]
        if self.vectorized:
            preds = np.asarray(self.forward_model(th2), dtype=np.float64)
            return preds.reshape(n, self.obs_dim)
        rows = []
        for i in range(n):
            p = np.asarray(self.forward_model(th2[i]), dtype=np.float64).reshape(self.obs_dim)
            rows.append(p)
        return np.vstack(rows)

    def log_likelihood(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate Gaussian log-likelihood ``log p(y_obs | theta)`` -> ``(N,)``."""
        th = np.asarray(theta, dtype=np.float64)
        if th.ndim == 1:
            th2 = th[None, :]
        elif th.ndim == 2:
            th2 = th
        else:
            raise ValueError(f"theta must be 1D or 2D, got {th.shape}.")

        preds = self._eval_forward(th2)
        valid = np.all(np.isfinite(preds), axis=1)
        out = np.full(th2.shape[0], -np.inf, dtype=np.float64)
        if not np.any(valid):
            return out

        resid = preds[valid] - self.y_obs[None, :]
        if self._mode == "diag":
            z = resid * self._inv_std[None, :]
            quad = np.sum(z * z, axis=1)
        else:
            # Solve L @ z^T = resid^T
            z_t = np.linalg.solve(self._chol, resid.T)
            quad = np.sum(z_t * z_t, axis=0)

        out[valid] = -0.5 * (self.obs_dim * _LOG_2PI + self._log_det + quad)
        return out

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        return self.log_likelihood(theta)

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        fwd_name = getattr(self.forward_model, "__name__", type(self.forward_model).__name__)
        details: Dict[str, Any] = {
            "obs_dim": self.obs_dim,
            "y_obs": format_value(self.y_obs),
            "noise_mode": self._mode,
            "forward_model": fwd_name,
            "vectorized": self.vectorized,
        }
        if self._mode == "diag" and self._inv_std is not None:
            std_arr = 1.0 / self._inv_std
            details["sigma_obs"] = format_value(std_arr)
        elif self._chol is not None:
            details["chol_shape"] = str(self._chol.shape)
        return VisualBlock(
            "single",
            (),
            names="GaussianObservationLikelihood",
            subtitles=f"obs_dim={self.obs_dim}, {self._mode}",
            details=details,
            status="neutral",
        )


class LogPosterior(ReprHTMLMixin):
    """
    Vectorized unnormalized log-posterior in the prior's unconstrained space ``u``.

    Evaluates ``log p(theta(u)) - log |det d(u)/d(theta)| + log p(y | theta(u))``,
    making ``u`` suitable for unbounded optimization, Laplace approximation, and MCMC.
    """

    def __init__(self, prior: Any, log_likelihood: Callable[[np.ndarray], np.ndarray]) -> None:
        self.prior = prior
        self.log_likelihood = log_likelihood

    def to_params(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(self.prior.from_unconstrained(np.asarray(u, dtype=np.float64)), dtype=np.float64)

    def to_unbounded(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(self.prior.to_unconstrained(np.asarray(theta, dtype=np.float64)), dtype=np.float64)

    def to_unconstrained(self, theta: np.ndarray) -> np.ndarray:
        return self.to_unbounded(theta)

    def __call__(self, u: np.ndarray) -> np.ndarray:
        u2 = np.atleast_2d(np.asarray(u, dtype=np.float64))
        theta = self.to_params(u2)
        lp_th = np.asarray(self.prior.log_prob(theta), dtype=np.float64)
        ladj = np.asarray(self.prior.log_abs_det_jacobian(theta), dtype=np.float64)
        lp = lp_th - ladj
        good = np.isfinite(lp)
        out = np.full(u2.shape[0], -np.inf, dtype=np.float64)
        if np.any(good):
            ll = np.asarray(self.log_likelihood(theta[good]), dtype=np.float64).reshape(-1)
            out[good] = np.where(np.isfinite(ll), lp[good] + ll, -np.inf)
        return out

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        ll_name = getattr(self.log_likelihood, "__name__", type(self.log_likelihood).__name__)
        ll_child = (
            self.log_likelihood
            if hasattr(self.log_likelihood, "_tvb_visual_block_")
            else VisualBlock(
                "single",
                (),
                names=ll_name,
                status="neutral",
            )
        )
        dim = getattr(self.prior, "dim", None)
        subtitle = f"dim={dim}" if dim is not None else None
        return VisualBlock(
            "parallel",
            [self.prior, ll_child],
            names=["Prior", "Log-Likelihood"],
            title="LogPosterior",
            subtitles=subtitle,
            status="neutral",
            dash_wrapped=True,
        )


def student_t_proposal(
    mean: np.ndarray, cov: np.ndarray, df: float = 5.0
) -> Callable[[np.ndarray, np.random.Generator], Tuple[np.ndarray, np.ndarray]]:
    """
    Vectorized multivariate Student-t independence proposal ``(x0, rng) -> (x1, log_ratio)``
    with Hastings factor ``log q(x0) - log q(x1)``.
    """
    loc = np.asarray(mean, dtype=np.float64)
    c_mat = np.asarray(cov, dtype=np.float64)
    chol = np.linalg.cholesky(c_mat)
    precision = np.linalg.inv(c_mat)
    dim = loc.size
    nu = float(df)

    def log_q(x: np.ndarray) -> np.ndarray:
        z = x - loc
        return -0.5 * (nu + dim) * np.log1p(np.einsum("ni,ij,nj->n", z, precision, z) / nu)

    def propose(x0: np.ndarray, random: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        x_arr = np.atleast_2d(np.asarray(x0, dtype=np.float64))
        z = random.standard_normal(x_arr.shape) @ chol.T
        w = random.chisquare(nu, size=x_arr.shape[0]) / nu
        x1 = loc + z / np.sqrt(w)[:, None]
        return x1, log_q(x_arr) - log_q(x1)

    return propose


def laplace_approximation(
    log_density: Callable[[np.ndarray], np.ndarray],
    u_map: np.ndarray,
    step: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    """
    Gaussian approximation around a mode ``u_map`` using central finite differences.

    Returns ``(cov, log_evidence)`` where ``log_evidence`` estimates
    ``log integral exp(log_density(u)) du``.
    """
    center = np.asarray(u_map, dtype=np.float64).reshape(-1)
    d = center.size
    h = float(step)
    eye = np.eye(d) * h
    points = [center]
    pairs = [(i, j) for i in range(d) for j in range(i, d)]
    for i, j in pairs:
        for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            points.append(center + si * eye[i] + sj * eye[j])

    values = np.asarray(log_density(np.asarray(points, dtype=np.float64)), dtype=np.float64)
    f0 = float(values[0])
    rest = values[1:].reshape(-1, 4)
    hess = np.empty((d, d), dtype=np.float64)
    denom = 4.0 * h * h
    for k, (i, j) in enumerate(pairs):
        fpp, fpm, fmp, fmm = rest[k]
        hess[i, j] = hess[j, i] = (fpp - fpm - fmp + fmm) / denom

    precision = -0.5 * (hess + hess.T)
    sign, logdet = np.linalg.slogdet(precision)
    if sign <= 0.0:
        raise np.linalg.LinAlgError("Hessian is not negative definite at u_map.")
    cov = np.linalg.inv(precision)
    log_evidence = f0 + 0.5 * d * _LOG_2PI - 0.5 * float(logdet)
    return cov, float(log_evidence)


def _systematic_resample(
    weights: np.ndarray, n_resample: int, rng: np.random.Generator
) -> np.ndarray:
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = float(rng.uniform(0.0, 1.0 / float(n_resample)))
    positions = u0 + np.arange(n_resample, dtype=np.float64) / float(n_resample)
    return np.searchsorted(cdf, positions, side="right").clip(0, weights.size - 1)


def importance_sampling(
    log_target: Callable[[np.ndarray], np.ndarray],
    proposal_samples: np.ndarray,
    log_proposal: Union[Callable[[np.ndarray], np.ndarray], np.ndarray],
    *,
    n_resample: Optional[int] = None,
    seed: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """
    Self-normalized Importance Sampling using candidate draws from a proposal
    (such as an amortized NPE or Student-t / Laplace approximation).

    Returns dictionary with ``weights``, ``log_weights``, ``log_evidence``,
    ``ess``, ``samples``, and ``resampled``.
    """
    samp = np.asarray(proposal_samples, dtype=np.float64)
    if samp.ndim != 2 or samp.shape[0] == 0:
        raise ValueError(f"proposal_samples must be non-empty 2D (M, D), got {samp.shape}.")
    m = samp.shape[0]
    lt = np.asarray(log_target(samp), dtype=np.float64).reshape(-1)
    if callable(log_proposal):
        lq = np.asarray(log_proposal(samp), dtype=np.float64).reshape(-1)
    else:
        lq = np.asarray(log_proposal, dtype=np.float64).reshape(-1)
    if lt.shape != (m,) or lq.shape != (m,):
        raise ValueError("log_target and log_proposal must return 1D arrays matching proposal_samples.")

    log_w = np.where(np.isfinite(lt) & np.isfinite(lq), lt - lq, -np.inf)
    if not np.any(np.isfinite(log_w)):
        raise ValueError("All importance weights are -inf; proposal has zero overlap with target.")

    lse = float(_logsumexp(log_w))
    log_ev = lse - math.log(float(m))
    weights = np.exp(log_w - lse)
    weights /= np.sum(weights)
    ess = 1.0 / float(np.sum(weights * weights))

    r = rng if rng is not None else np.random.default_rng(int(seed))
    n_res = int(n_resample) if n_resample is not None else m
    res_idx = _systematic_resample(weights, n_res, r)
    return {
        "weights": weights,
        "log_weights": log_w,
        "log_evidence": float(log_ev),
        "ess": float(ess),
        "samples": samp,
        "resampled": samp[res_idx],
    }


def adaptive_metropolis(
    log_density: Callable[[np.ndarray], np.ndarray],
    init_positions: np.ndarray,
    n_draws: int = 1000,
    *,
    n_warmup: int = 500,
    initial_scale: float = 0.2,
    adapt_start: int = 50,
    target_acceptance: float = 0.234,
    seed: int = 0,
    rng: Optional[np.random.Generator] = None,
    return_u: bool = False,
) -> Dict[str, Any]:
    """
    Dependency-free vectorized multi-chain Haario Adaptive Metropolis sampler.

    During warmup, adapts both global Robbins-Monro step scale and empirical
    covariance across chains, then freezes the proposal kernel during production
    sampling to preserve exact Metropolis-Hastings stationarity.

    Returns dict with keys ``chains`` (in ``theta`` coordinates if ``log_density``
    is a :class:`LogPosterior` and ``not return_u``), ``u_chains``, ``log_prob``,
    and ``acceptance_rate``.
    """
    r = rng if rng is not None else np.random.default_rng(int(seed))
    init = np.asarray(init_positions, dtype=np.float64)
    if init.ndim == 1:
        dim = init.size
        n_chains = 4
        u_cur = init[None, :] + 1e-2 * r.standard_normal((n_chains, dim))
    elif init.ndim == 2:
        n_chains, dim = init.shape
        u_cur = init.copy()
    else:
        raise ValueError(f"init_positions must be 1D (D,) or 2D (C, D), got {init.shape}.")

    n_draws = int(n_draws)
    n_warmup = int(n_warmup)
    if n_draws <= 0 or n_warmup < 0:
        raise ValueError("n_draws must be > 0 and n_warmup >= 0.")

    lp_cur = np.asarray(log_density(u_cur), dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(lp_cur)):
        raise ValueError("Initial positions have non-finite log_density.")

    log_scale = math.log(max(float(initial_scale), 1e-6))
    cov = np.eye(dim, dtype=np.float64)
    chol = np.eye(dim, dtype=np.float64)
    opt_factor = (2.38 ** 2) / float(dim)

    warmup_history = []
    chains_u = np.empty((n_chains, n_draws, dim), dtype=np.float64)
    lp_hist = np.empty((n_chains, n_draws), dtype=np.float64)
    prod_accepts = 0

    total_steps = n_warmup + n_draws
    for t in range(total_steps):
        scale = math.exp(log_scale)
        z = r.standard_normal((n_chains, dim))
        u_prop = u_cur + scale * (z @ chol.T)
        lp_prop = np.asarray(log_density(u_prop), dtype=np.float64).reshape(-1)

        log_alpha = lp_prop - lp_cur
        log_u = np.log(r.uniform(1e-300, 1.0, size=n_chains))
        accepted = np.isfinite(lp_prop) & (log_u < log_alpha)

        u_cur = np.where(accepted[:, None], u_prop, u_cur)
        lp_cur = np.where(accepted, lp_prop, lp_cur)

        if t < n_warmup:
            acc_rate_step = float(np.mean(accepted))
            gamma = (t + 1.0) ** (-0.6)
            log_scale += gamma * (acc_rate_step - float(target_acceptance))
            log_scale = max(min(log_scale, 4.0), -12.0)
            warmup_history.append(u_cur.copy())
            if t + 1 >= int(adapt_start) and ((t + 1) % 25 == 0 or t + 1 == n_warmup):
                half_idx = len(warmup_history) // 2
                pooled = np.concatenate(warmup_history[half_idx:], axis=0)
                if pooled.shape[0] > dim + 2:
                    emp_cov = np.cov(pooled, rowvar=False)
                    if emp_cov.ndim == 0:
                        emp_cov = np.array([[float(emp_cov)]], dtype=np.float64)
                    cov = opt_factor * emp_cov + 1e-6 * np.eye(dim)
                    try:
                        chol = np.linalg.cholesky(cov)
                    except np.linalg.LinAlgError:
                        chol = math.sqrt(opt_factor) * np.eye(dim)
        else:
            d_idx = t - n_warmup
            chains_u[:, d_idx, :] = u_cur
            lp_hist[:, d_idx] = lp_cur
            prod_accepts += int(np.sum(accepted))

    if isinstance(log_density, LogPosterior) and not return_u:
        chains_out = log_density.to_params(chains_u.reshape(-1, dim)).reshape(
            n_chains, n_draws, dim
        )
    else:
        chains_out = chains_u

    return {
        "chains": chains_out,
        "u_chains": chains_u,
        "log_prob": lp_hist,
        "acceptance_rate": float(prod_accepts) / float(n_chains * n_draws),
    }


def aic(max_log_likelihood: float, n_params: int) -> float:
    """Akaike Information Criterion ``2 * k - 2 * ll``."""
    return float(2.0 * int(n_params) - 2.0 * float(max_log_likelihood))


def bic(max_log_likelihood: float, n_params: int, n_data: int) -> float:
    """Bayesian Information Criterion ``k * log(n) - 2 * ll``."""
    return float(int(n_params) * math.log(int(n_data)) - 2.0 * float(max_log_likelihood))


def _split_chains(x: np.ndarray) -> np.ndarray:
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, x.shape[1] - half :]], axis=0)


def _z_scale(x: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(x, method="average").reshape(x.shape)
    return stats.norm.ppf((ranks - 0.375) / (x.size + 0.25))


def _rhat_basic(x: np.ndarray) -> float:
    n = x.shape[1]
    if n < 2:
        return float("nan")
    within = float(np.mean(np.var(x, axis=1, ddof=1)))
    between = float(n * np.var(np.mean(x, axis=1), ddof=1))
    if not math.isfinite(within) or within <= 0.0:
        return float("nan")
    return math.sqrt((between / within + n - 1.0) / n)


def _accumulate_geyer_ips_rho(
    acov: np.ndarray, mean_var: float, var_plus: float, n: int
) -> Tuple[np.ndarray, int]:
    """Compute monotone Geyer initial positive sequence autocorrelations up to ``max_t``."""
    rho = np.zeros(n, dtype=np.float64)
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - float(np.mean(acov[:, 1]))) / var_plus
    rho[1] = rho_odd
    # Track max_t explicitly so loops that exit via t < n - 3 (including n == 4)
    # do not drop the initial or last accepted Geyer IPS pair.
    max_t = 1 if rho_even + rho_odd > 0.0 else -1
    rho_next_even = 1.0 if max_t < 0 else 0.0
    t = 1
    while t < n - 3 and rho_even + rho_odd > 0.0:
        rho_even = 1.0 - (mean_var - float(np.mean(acov[:, t + 1]))) / var_plus
        rho_odd = 1.0 - (mean_var - float(np.mean(acov[:, t + 2]))) / var_plus
        if rho_even + rho_odd < 0.0:
            rho_next_even = rho_even
            break
        rho[t + 1] = rho_even
        rho[t + 2] = rho_odd
        max_t = t + 2
        t += 2
    if rho_next_even > 0.0 and max_t + 1 < n:
        rho[max_t + 1] = rho_next_even
    for t_idx in range(1, max_t - 1, 2):
        if rho[t_idx + 1] + rho[t_idx + 2] > rho[t_idx - 1] + rho[t_idx]:
            rho[t_idx + 1] = rho[t_idx + 2] = 0.5 * (rho[t_idx - 1] + rho[t_idx])
    return rho, max_t


def _ess_basic(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    m, n = arr.shape
    if n < 4 or not np.all(np.isfinite(arr)):
        return float("nan")
    centred = arr - arr.mean(axis=1, keepdims=True)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(centred, n=size, axis=1)
    acov = np.fft.irfft(spec * np.conj(spec), n=size, axis=1)[:, :n] / float(n)
    mean_var = float(np.mean(acov[:, 0])) * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += float(np.var(arr.mean(axis=1), ddof=1))
    if var_plus <= 0.0:
        return float("nan")

    rho, max_t = _accumulate_geyer_ips_rho(acov, mean_var, var_plus, n)
    tau = -1.0 + 2.0 * float(np.sum(rho[: max_t + 1])) + float(np.sum(rho[max_t + 1 : max_t + 2]))
    tau = max(tau, 1.0 / math.log10(m * n))
    return float(m * n / tau)


def _validate_chains(chains: np.ndarray) -> np.ndarray:
    c = np.asarray(chains, dtype=np.float64)
    if c.ndim == 2:
        c = c[..., None]
    elif c.ndim != 3:
        raise ValueError(f"chains must be 2D (C, N) or 3D (C, N, D), got {c.shape}.")
    n_chains, n_draws, dim = c.shape
    if n_chains < 1 or n_draws < 1 or dim <= 0:
        raise ValueError(
            f"chains must have n_chains >= 1, n_draws >= 1, and dim >= 1; got shape {c.shape}."
        )
    return c


def _per_parameter(chains: np.ndarray, fn: Callable[[np.ndarray], float]) -> np.ndarray:
    c = _validate_chains(chains)
    return np.asarray([fn(c[:, :, k]) for k in range(c.shape[2])], dtype=np.float64)


def _dispatch_diagnostic(
    chains: np.ndarray,
    backend: str,
    cpp_method: str,
    np_one_fn: Callable[[np.ndarray], float],
) -> np.ndarray:
    b = ("auto" if backend is None else str(backend)).strip().lower()
    if b not in ("auto", "cpp", "numpy"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpp', or 'numpy'.")
    c = _validate_chains(chains)
    if b != "numpy":
        cpp_infer = _get_cpp_infer()
        if cpp_infer is not None:
            return np.asarray(
                getattr(cpp_infer, cpp_method)(np.ascontiguousarray(c, dtype=np.float64)),
                dtype=np.float64,
            )
        if b == "cpp":
            raise RuntimeError("Requested backend='cpp', but _cpp.infer is unavailable.")
    return _per_parameter(c, np_one_fn)


def rhat(chains: np.ndarray, backend: str = "auto") -> np.ndarray:
    """Rank-normalized split R-hat [Vehtari et al. 2021] across ``(chains, draws, dim)``."""

    def one(x: np.ndarray) -> float:
        if not np.all(np.isfinite(x)):
            return float("nan")
        bulk = _rhat_basic(_z_scale(_split_chains(x)))
        folded = np.abs(x - np.median(x))
        tail = _rhat_basic(_z_scale(_split_chains(folded)))
        return float(max(bulk, tail))

    return _dispatch_diagnostic(chains, backend, "rhat", one)


def ess_bulk(chains: np.ndarray, backend: str = "auto") -> np.ndarray:
    """Bulk effective sample size from rank-normalized split chains."""

    def one(x: np.ndarray) -> float:
        if not np.all(np.isfinite(x)):
            return float("nan")
        return _ess_basic(_z_scale(_split_chains(x)))

    return _dispatch_diagnostic(chains, backend, "ess_bulk", one)


def ess_tail(chains: np.ndarray, backend: str = "auto") -> np.ndarray:
    """Tail effective sample size (minimum of 5% and 95% quantile indicator ESS)."""

    def one(x: np.ndarray) -> float:
        if not np.all(np.isfinite(x)):
            return float("nan")
        vals = []
        for q in (0.05, 0.95):
            ind = (x <= np.quantile(x, q)).astype(np.float64)
            vals.append(_ess_basic(_split_chains(ind)))
        e05, e95 = float(vals[0]), float(vals[1])
        if math.isnan(e05):
            return e95
        if math.isnan(e95):
            return e05
        return min(e05, e95)

    return _dispatch_diagnostic(chains, backend, "ess_tail", one)
