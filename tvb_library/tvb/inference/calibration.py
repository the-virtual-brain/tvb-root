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
Simulation-Based Calibration (SBC), central/HPD coverage, shrinkage vs. z-score,
active subspaces, KS uniformity checks, and lazy-matplotlib diagnostic plots.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from tvb.datatypes.inference import AmortizedPosterior, PosteriorCalibrationReport
from tvb.inference.npe import NPE

__all__ = [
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
]


def _get_cpp_infer():
    if (
        ("tvb.simulator.backend.cpp" in sys.modules and sys.modules["tvb.simulator.backend.cpp"] is None)
        or (
            "tvb.simulator.backend.cpp._cpp" in sys.modules
            and sys.modules["tvb.simulator.backend.cpp._cpp"] is None
        )
    ):
        return None
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None)
    except Exception:
        return None


def _resolve_backend(backend: str) -> str:
    b = "auto" if backend is None else str(backend).strip().lower()
    if b not in ("auto", "cpp", "numpy"):
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'auto', 'cpp', or 'numpy'."
        )
    if b == "cpp" and _get_cpp_infer() is None:
        raise RuntimeError(
            "Requested backend='cpp', but tvb.simulator.backend.cpp._cpp.infer is unavailable."
        )
    return b


def _ensure_npe(
    posterior: Union[NPE, AmortizedPosterior, Any], backend: str = "auto"
) -> Any:
    b_req = _resolve_backend(backend)
    if isinstance(posterior, AmortizedPosterior):
        return NPE.from_datatype(posterior, backend=b_req)
    return posterior


def _prepare_cal_x(npe: Any, x_obs: Any, n_cal: int) -> Any:
    if x_obs is None:
        return None
    x_arr = np.asarray(x_obs, dtype=np.float64)
    if (
        isinstance(npe, NPE)
        and npe._is_token_mode
        and npe._seq_len > 0
        and npe._token_dim > 0
        and x_arr.ndim == 2
        and x_arr.shape == (n_cal, npe._feature_dim)
    ):
        return np.ascontiguousarray(
            x_arr.reshape(n_cal, npe._seq_len, npe._token_dim), dtype=np.float64
        )
    return np.ascontiguousarray(x_arr, dtype=np.float64)


def _sample_batch_for_cal(
    npe: Any,
    x_prep: Any,
    n_samp: int,
    seed: int,
    n_cal: int,
    dim: int,
    attn_bias: Optional[np.ndarray],
) -> np.ndarray:
    if isinstance(npe, NPE):
        samples = npe.sample(
            x_prep, n_samples=n_samp, seed=int(seed), attn_bias=attn_bias
        )
    else:
        samples = npe.sample(x_prep, n_samples=n_samp, seed=int(seed))
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2 and n_cal == 1 and samples.shape == (n_samp, dim):
        samples = samples[None, :, :]
    if samples.shape != (n_cal, n_samp, dim):
        raise ValueError(
            f"Expected batch samples of shape ({n_cal}, {n_samp}, {dim}), got {samples.shape}."
        )
    return samples


def _central_coverage_from_ranks_numpy(
    ranks_arr: np.ndarray, n_samples_i: int, lvls: np.ndarray
) -> np.ndarray:
    q = (ranks_arr.astype(np.float64) + 0.5) / float(n_samples_i + 1)
    cov = np.empty((lvls.size, ranks_arr.shape[1]), dtype=np.float64)
    for li, alpha in enumerate(lvls):
        cov[li] = np.mean(np.abs(q - 0.5) <= 0.5 * float(alpha), axis=0)
    return cov


def _hpd_coverage_from_samples_numpy(
    npe: Any,
    th: np.ndarray,
    x_arr: Any,
    samples: np.ndarray,
    lvls: np.ndarray,
    attn_bias: Optional[np.ndarray],
) -> np.ndarray:
    n_cal = th.shape[0]
    inside_counts = np.zeros(lvls.size, dtype=np.float64)
    for i in range(n_cal):
        xi = None if x_arr is None else x_arr[i]
        si = samples[i]
        if isinstance(npe, NPE):
            lp_s = np.asarray(npe.log_prob(si, xi, attn_bias=attn_bias), dtype=np.float64)
            lp_t = float(npe.log_prob(th[i : i + 1], xi, attn_bias=attn_bias)[0])
        else:
            lp_s = np.asarray(npe.log_prob(si, xi), dtype=np.float64)
            lp_t = float(npe.log_prob(th[i : i + 1], xi)[0])
        for li, alpha in enumerate(lvls):
            thresh = float(np.quantile(lp_s, 1.0 - float(alpha)))
            if lp_t >= thresh:
                inside_counts[li] += 1.0
    return inside_counts / float(n_cal)


def _shrinkage_zscore_numpy(
    samp: np.ndarray, th: np.ndarray, pstd: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(samp, axis=1)
    std = np.std(samp, axis=1, ddof=0)
    safe_pstd = np.where(pstd > 0.0, pstd, 1.0)
    safe_std = np.where(std > 1e-12, std, 1e-12)
    shrinkage = 1.0 - (std / safe_pstd[None, :]) ** 2
    zscore = (mean - th) / safe_std
    return shrinkage, zscore


def _extract_seed(seed: int, rng: Optional[np.random.Generator]) -> int:
    if rng is not None:
        return int(rng.integers(0, 2**31 - 1))
    return int(seed)


def sbc_ranks(
    posterior: Union[NPE, AmortizedPosterior, Any],
    theta_true: np.ndarray,
    x_obs: np.ndarray,
    n_posterior_samples: int = 200,
    seed: int = 0,
    n_threads: int = 0,
    *,
    n_samples: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    attn_bias: Optional[np.ndarray] = None,
    backend: str = "auto",
) -> np.ndarray:
    """
    Compute Simulation-Based Calibration ranks for held-out pairs
    ``(theta_true, x_obs)``. Returns integer array of shape ``(N_cal, D)``
    with values in ``[0, n_posterior_samples]``.
    """
    b_req = _resolve_backend(backend)
    npe = _ensure_npe(posterior, backend=b_req)
    th = np.asarray(theta_true, dtype=np.float64)
    if th.ndim != 2 or th.shape[0] <= 0 or th.shape[1] <= 0:
        raise ValueError(
            f"theta_true must be non-empty 2D (N_cal, D), got {th.shape}."
        )
    n_samp = int(n_samples) if n_samples is not None else int(n_posterior_samples)
    if n_samp <= 0:
        raise ValueError(f"n_posterior_samples must be positive, got {n_samp}.")
    actual_seed = _extract_seed(seed, rng)
    x_prep = _prepare_cal_x(npe, x_obs, th.shape[0])

    cpp_infer = _get_cpp_infer()
    if (
        b_req != "numpy"
        and cpp_infer is not None
        and isinstance(npe, NPE)
        and npe.backend == "cpp"
        and npe._cpp_post is not None
    ):
        ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
        ranks = cpp_infer.sbc_ranks(
            npe._cpp_post,
            np.ascontiguousarray(th, dtype=np.float64),
            x_prep,
            n_samp,
            actual_seed,
            int(n_threads),
            attn_bias=ab,
        )
        return np.asarray(ranks, dtype=np.int64)

    # Fallback supports both NPE(backend="numpy") and any custom posterior with .sample().
    samples = _sample_batch_for_cal(
        npe, x_prep, n_samp, actual_seed, th.shape[0], th.shape[1], attn_bias
    )
    return np.sum(samples < th[:, None, :], axis=1).astype(np.int64)


def central_coverage(
    ranks_or_samples: np.ndarray,
    n_samples_or_theta_true: Union[int, np.ndarray],
    levels: Sequence[float] = (0.5, 0.9),
) -> np.ndarray:
    """
    Compute empirical equal-tailed central credible-interval coverage.

    Supports both:
    - ``central_coverage(ranks[(N_cal, D)], n_samples: int, levels)``
    - ``central_coverage(samples[(N_cal, S, D)], theta_true[(N_cal, D)], levels)``
    Returns shape ``(len(levels), D)``.
    """
    arr = np.asarray(ranks_or_samples)
    lvls = np.asarray(levels, dtype=np.float64)
    if lvls.ndim != 1 or lvls.size == 0 or np.any((lvls <= 0.0) | (lvls >= 1.0)):
        raise ValueError(f"levels must contain values strictly in (0, 1), got {levels!r}.")

    cpp_infer = _get_cpp_infer()
    if np.ndim(n_samples_or_theta_true) == 0:
        ranks = np.asarray(arr, dtype=np.int64)
        n_samp = int(n_samples_or_theta_true)
        if ranks.ndim != 2 or ranks.shape[0] <= 0 or ranks.shape[1] <= 0:
            raise ValueError(
                f"ranks must be non-empty 2D (N_cal, D), got {ranks.shape}."
            )
        if n_samp <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samp}.")
        if cpp_infer is not None:
            return np.asarray(
                cpp_infer.central_coverage(
                    np.ascontiguousarray(ranks, dtype=np.int64),
                    n_samp,
                    np.ascontiguousarray(lvls, dtype=np.float64),
                ),
                dtype=np.float64,
            )
        return _central_coverage_from_ranks_numpy(ranks, n_samp, lvls)

    samples = np.asarray(arr, dtype=np.float64)
    th = np.asarray(n_samples_or_theta_true, dtype=np.float64)
    if (
        samples.ndim != 3
        or th.ndim != 2
        or th.shape[0] <= 0
        or th.shape[1] <= 0
        or samples.shape[1] <= 0
        or samples.shape[0] != th.shape[0]
        or samples.shape[2] != th.shape[1]
    ):
        raise ValueError(
            f"Incompatible or empty shapes for samples {samples.shape} and theta_true {th.shape}."
        )
    if cpp_infer is not None:
        return np.asarray(
            cpp_infer.central_coverage(
                np.ascontiguousarray(samples, dtype=np.float64),
                np.ascontiguousarray(th, dtype=np.float64),
                np.ascontiguousarray(lvls, dtype=np.float64),
            ),
            dtype=np.float64,
        )
    ranks = np.sum(samples < th[:, None, :], axis=1)
    return _central_coverage_from_ranks_numpy(ranks, samples.shape[1], lvls)


def hpd_coverage(
    posterior: Union[NPE, AmortizedPosterior, Any],
    theta_true: np.ndarray,
    x_obs: np.ndarray,
    levels_or_n_samples: Union[Sequence[float], int] = (0.5, 0.9),
    n_samples_or_rng: Union[int, np.random.Generator] = 200,
    seed_or_levels: Union[int, Sequence[float]] = 0,
    n_threads: int = 0,
    *,
    levels: Optional[Sequence[float]] = None,
    n_samples: Optional[int] = None,
    n_posterior_samples: Optional[int] = None,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    attn_bias: Optional[np.ndarray] = None,
    backend: str = "auto",
) -> np.ndarray:
    """
    Compute empirical joint Highest-Posterior-Density (HPD) credible region coverage
    across credibility levels ``levels``. Returns shape ``(len(levels),)``.
    """
    # Support both Step-4 signature (..., levels, n_samples=200, seed=0, n_threads=0)
    # and tvbl/infer.py signature (..., n_samples, rng, levels=(0.5, 0.9)).
    if isinstance(levels_or_n_samples, (int, np.integer)):
        eff_n_samples = int(levels_or_n_samples)
        if isinstance(n_samples_or_rng, np.random.Generator):
            eff_rng = n_samples_or_rng
            eff_seed = 0
        else:
            eff_rng = rng
            eff_seed = int(n_samples_or_rng)
        eff_levels = (0.5, 0.9) if levels is None else levels
        if not isinstance(seed_or_levels, (int, np.integer)) and levels is None:
            eff_levels = seed_or_levels
    else:
        eff_levels = levels_or_n_samples if levels is None else levels
        eff_n_samples = int(n_samples_or_rng)
        eff_rng = rng
        eff_seed = int(seed_or_levels) if isinstance(seed_or_levels, (int, np.integer)) else 0

    if n_posterior_samples is not None:
        eff_n_samples = int(n_posterior_samples)
    elif n_samples is not None:
        eff_n_samples = int(n_samples)
    if seed is not None:
        eff_seed = int(seed)
    actual_seed = _extract_seed(eff_seed, eff_rng)

    lvls = np.asarray(eff_levels, dtype=np.float64)
    if lvls.ndim != 1 or lvls.size == 0 or np.any((lvls <= 0.0) | (lvls >= 1.0)):
        raise ValueError(f"levels must contain values strictly in (0, 1), got {eff_levels!r}.")

    b_req = _resolve_backend(backend)
    npe = _ensure_npe(posterior, backend=b_req)
    th = np.asarray(theta_true, dtype=np.float64)
    if th.ndim != 2 or th.shape[0] <= 0 or th.shape[1] <= 0:
        raise ValueError(
            f"theta_true must be non-empty 2D (N_cal, D), got {th.shape}."
        )
    if eff_n_samples <= 0:
        raise ValueError(
            f"n_posterior_samples must be positive, got {eff_n_samples}."
        )
    x_prep = _prepare_cal_x(npe, x_obs, th.shape[0])

    cpp_infer = _get_cpp_infer()
    if (
        b_req != "numpy"
        and cpp_infer is not None
        and isinstance(npe, NPE)
        and npe.backend == "cpp"
        and npe._cpp_post is not None
    ):
        ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
        cov = cpp_infer.hpd_coverage(
            npe._cpp_post,
            np.ascontiguousarray(th, dtype=np.float64),
            x_prep,
            np.ascontiguousarray(lvls, dtype=np.float64),
            eff_n_samples,
            actual_seed,
            int(n_threads),
            attn_bias=ab,
        )
        return np.asarray(cov, dtype=np.float64)

    n_cal = th.shape[0]
    if x_prep is not None and x_prep.shape[0] != n_cal:
        raise ValueError(f"x_obs batch length {x_prep.shape[0]} != theta_true rows {n_cal}.")

    samples = _sample_batch_for_cal(
        npe, x_prep, eff_n_samples, actual_seed, n_cal, th.shape[1], attn_bias
    )
    return _hpd_coverage_from_samples_numpy(npe, th, x_prep, samples, lvls, attn_bias)


def shrinkage_zscore(
    samples: np.ndarray,
    theta_true: np.ndarray,
    prior_std: Union[np.ndarray, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-case posterior shrinkage ``1 - (post_std / prior_std)^2``
    and standardized z-score ``(post_mean - theta_true) / post_std``.
    """
    samp = np.asarray(samples, dtype=np.float64)
    th = np.asarray(theta_true, dtype=np.float64)
    if (
        samp.ndim != 3
        or th.ndim != 2
        or th.shape[0] <= 0
        or th.shape[1] <= 0
        or samp.shape[1] <= 0
        or samp.shape[0] != th.shape[0]
        or samp.shape[2] != th.shape[1]
    ):
        raise ValueError(
            f"Incompatible or empty shapes for samples {samp.shape} and theta_true {th.shape}."
        )
    pstd = np.broadcast_to(np.asarray(prior_std, dtype=np.float64), (th.shape[1],))

    cpp_infer = _get_cpp_infer()
    if cpp_infer is not None:
        sh, zs = cpp_infer.shrinkage_zscore(
            np.ascontiguousarray(samp, dtype=np.float64),
            np.ascontiguousarray(th, dtype=np.float64),
            np.ascontiguousarray(pstd, dtype=np.float64),
        )
        return np.asarray(sh, dtype=np.float64), np.asarray(zs, dtype=np.float64)

    return _shrinkage_zscore_numpy(samp, th, pstd)


def active_subspace(
    posterior: Union[NPE, AmortizedPosterior, Any],
    x_obs: np.ndarray,
    theta_samples: Optional[np.ndarray] = None,
    n_samples: int = 512,
    seed: int = 0,
    attn_bias: Optional[np.ndarray] = None,
    backend: str = "auto",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the gradient-covariance active subspace ``(eigenvalues_desc, eigenvectors_cols)``
    of ``log p(theta | x_obs)``.
    """
    npe = _ensure_npe(posterior, backend=backend)
    return npe.active_subspace(
        x_obs,
        theta_samples=theta_samples,
        n_samples=n_samples,
        seed=seed,
        attn_bias=attn_bias,
    )


def ks_uniformity_pvalues(
    ranks: np.ndarray,
    n_posterior_samples: int,
) -> np.ndarray:
    """
    Compute per-parameter Kolmogorov-Smirnov p-values testing uniformity of
    normalized SBC ranks on ``[0, 1]``.
    """
    r = np.asarray(ranks, dtype=np.float64)
    if r.ndim == 1:
        r = r[:, None]
    s = float(n_posterior_samples)
    if s <= 0.0:
        raise ValueError(f"n_posterior_samples must be positive, got {n_posterior_samples}.")
    u = (r + 0.5) / (s + 1.0)
    d = u.shape[1]
    pvals = np.empty(d, dtype=np.float64)
    for j in range(d):
        res = stats.kstest(u[:, j], "uniform")
        pvals[j] = float(res.pvalue)
    return pvals


def evaluate_calibration(
    posterior: Union[NPE, AmortizedPosterior],
    prior: Optional[Any],
    theta_cal: np.ndarray,
    x_cal: np.ndarray,
    n_posterior_samples: int = 200,
    levels: Sequence[float] = (0.5, 0.9),
    seed: int = 0,
    n_threads: int = 0,
    attn_bias: Optional[np.ndarray] = None,
    backend: str = "auto",
) -> PosteriorCalibrationReport:
    """
    Run full simulation-based calibration diagnostics (SBC ranks, central/HPD
    coverage, shrinkage, z-score, KS uniformity p-values) and package them into
    a :class:`PosteriorCalibrationReport` datatype.
    """
    b_req = _resolve_backend(backend)
    npe = _ensure_npe(posterior, backend=b_req)
    eff_prior = prior if prior is not None else getattr(npe, "prior", None)
    th = np.asarray(theta_cal, dtype=np.float64)
    if th.ndim != 2 or th.shape[0] <= 0 or th.shape[1] <= 0:
        raise ValueError(
            f"theta_cal must be non-empty 2D (N_cal, D), got {th.shape}."
        )
    lvls = np.asarray(levels, dtype=np.float64)
    n_cal, dim = th.shape
    n_samp = int(n_posterior_samples)
    if n_samp <= 0:
        raise ValueError(f"n_posterior_samples must be positive, got {n_samp}.")
    if lvls.ndim != 1 or lvls.size == 0 or np.any((lvls <= 0.0) | (lvls >= 1.0)):
        raise ValueError(f"levels must contain values strictly in (0, 1), got {levels!r}.")

    if isinstance(posterior, AmortizedPosterior) and posterior.param_names:
        pnames = list(posterior.param_names)
    elif eff_prior is not None and hasattr(eff_prior, "names"):
        pnames = list(eff_prior.names)
    else:
        pnames = [f"theta_{d}" for d in range(dim)]

    prior_std = np.broadcast_to(
        np.asarray(eff_prior.std, dtype=np.float64)
        if eff_prior is not None and hasattr(eff_prior, "std")
        else np.std(th, axis=0, ddof=0),
        (dim,),
    )
    x_prep = _prepare_cal_x(npe, x_cal, n_cal)

    cpp_infer = _get_cpp_infer()
    if (
        b_req != "numpy"
        and cpp_infer is not None
        and hasattr(cpp_infer, "evaluate_calibration_core")
        and isinstance(npe, NPE)
        and npe.backend == "cpp"
        and npe._cpp_post is not None
    ):
        ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
        core = cpp_infer.evaluate_calibration_core(
            npe._cpp_post,
            np.ascontiguousarray(th, dtype=np.float64),
            x_prep,
            levels=np.ascontiguousarray(lvls, dtype=np.float64),
            n_samples=n_samp,
            prior_std=np.ascontiguousarray(prior_std, dtype=np.float64),
            seed=int(seed),
            n_threads=int(n_threads),
            attn_bias=ab,
        )
        ranks = np.asarray(core["sbc_ranks"], dtype=np.int64)
        cc = np.asarray(core["central_coverage"], dtype=np.float64)
        hc = np.asarray(core["hpd_coverage"], dtype=np.float64)
        sh = np.asarray(core["shrinkage"], dtype=np.float64)
        zs = np.asarray(core["zscore"], dtype=np.float64)
    else:
        if x_prep is not None and x_prep.shape[0] != n_cal:
            raise ValueError(
                f"x_cal batch length {x_prep.shape[0]} != theta_cal rows {n_cal}."
            )
        cal_samples = _sample_batch_for_cal(
            npe, x_prep, n_samp, int(seed), n_cal, dim, attn_bias
        )
        ranks = np.sum(cal_samples < th[:, None, :], axis=1).astype(np.int64)
        cc = _central_coverage_from_ranks_numpy(ranks, n_samp, lvls)
        hc = _hpd_coverage_from_samples_numpy(
            npe, th, x_prep, cal_samples, lvls, attn_bias
        )
        sh, zs = _shrinkage_zscore_numpy(cal_samples, th, prior_std)
    ks_p = ks_uniformity_pvalues(ranks, n_samp)

    return PosteriorCalibrationReport(
        param_names=pnames,
        sbc_ranks=ranks,
        coverage_levels=lvls,
        central_coverage=cc,
        hpd_coverage=hc,
        shrinkage=sh,
        zscore=zs,
        ks_pvalues=ks_p,
        n_calibration=int(n_cal),
        n_posterior_samples=int(n_samp),
    )


# ---------------------------------------------------------------------------
# Lazy-matplotlib visualization helpers
# ---------------------------------------------------------------------------


def sbc_histogram(
    ranks: np.ndarray,
    n_samples: Optional[int] = None,
    n_bins: int = 20,
    *,
    n_posterior_samples: Optional[int] = None,
    ax: Optional[Any] = None,
    plot: bool = False,
    param_names: Optional[Sequence[str]] = None,
    color: str = "C0",
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Compute binned SBC rank histogram counts and 99% binomial uniformity bounds.

    Imports ``matplotlib`` lazily only when ``ax`` is supplied or ``plot=True``.
    Returns ``(counts, (ci_low, ci_high))``.
    """
    r = np.asarray(ranks, dtype=np.int64)
    if r.ndim not in (1, 2):
        raise ValueError(f"ranks must be 1D or 2D, got {r.shape}.")
    s = n_posterior_samples if n_posterior_samples is not None else n_samples
    if s is None:
        s = int(np.max(r))
    s = max(1, int(s))
    nb = int(n_bins)
    if nb <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}.")

    edges = np.linspace(0.0, float(s) + 1e-9, nb + 1)
    if r.ndim == 1:
        counts, _ = np.histogram(r.astype(np.float64), bins=edges)
        n_cal = r.shape[0]
    else:
        n_cal, dim = r.shape
        counts = np.zeros((nb, dim), dtype=np.int64)
        for d in range(dim):
            c_d, _ = np.histogram(r[:, d].astype(np.float64), bins=edges)
            counts[:, d] = c_d

    ci_low, ci_high = stats.binom.ppf([0.005, 0.995], n_cal, 1.0 / float(nb))
    band = (float(ci_low), float(ci_high))

    if ax is not None or plot:
        import matplotlib.pyplot as plt

        centers = 0.5 * (edges[:-1] + edges[1:]) / float(s)
        widths = 0.9 / float(nb)
        if ax is None:
            dim = 1 if counts.ndim == 1 else counts.shape[1]
            _, axes = plt.subplots(1, dim, figsize=(3.6 * dim, 3.0), squeeze=False)
            axes_list = list(axes[0])
        else:
            axes_list = [ax] if not isinstance(ax, (list, tuple, np.ndarray)) else list(np.ravel(ax))

        c2 = counts[:, None] if counts.ndim == 1 else counts
        for d, cur_ax in enumerate(axes_list[: c2.shape[1]]):
            cur_ax.axhspan(band[0], band[1], color="0.85", alpha=0.8, label="99% binomial CI")
            cur_ax.axhline(float(n_cal) / float(nb), color="0.4", linestyle="--", lw=1.0)
            cur_ax.bar(centers, c2[:, d], width=widths, color=color, alpha=0.85, edgecolor="k", lw=0.4)
            cur_ax.set_xlim(0.0, 1.0)
            cur_ax.set_xlabel("Normalized SBC rank")
            cur_ax.set_ylabel("Count")
            if param_names and d < len(param_names):
                cur_ax.set_title(str(param_names[d]))

    return counts, band


def pairplot(
    samples: np.ndarray,
    *,
    true_theta: Optional[np.ndarray] = None,
    param_names: Optional[Sequence[str]] = None,
    fig: Optional[Any] = None,
    axes: Optional[Any] = None,
    figsize: Optional[Tuple[float, float]] = None,
    color: str = "C0",
    true_color: str = "C3",
    bins: int = 30,
    max_points: int = 2000,
    alpha: float = 0.35,
) -> Tuple[Any, np.ndarray]:
    """
    Create a D x D corner / pairplot of posterior samples (lazy ``matplotlib``).
    Returns ``(fig, axes)``.
    """
    import matplotlib.pyplot as plt

    s = np.asarray(samples, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError(f"samples must be 2D (S, D), got {s.shape}.")
    n_samp, dim = s.shape
    names = list(param_names) if param_names is not None else [f"theta_{d}" for d in range(dim)]

    if axes is None:
        if figsize is None:
            figsize = (2.6 * dim, 2.6 * dim)
        fig, axes = plt.subplots(dim, dim, figsize=figsize, squeeze=False)
    elif fig is None:
        fig = axes[0, 0].figure

    s_sub = s[: min(n_samp, int(max_points))]
    t_vec = None if true_theta is None else np.asarray(true_theta, dtype=np.float64).ravel()

    for i in range(dim):
        for j in range(dim):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                ax.hist(s[:, i], bins=int(bins), density=True, color=color, alpha=0.75)
                if t_vec is not None and i < t_vec.size:
                    ax.axvline(t_vec[i], color=true_color, lw=1.6, ls="--")
            else:
                ax.scatter(s_sub[:, j], s_sub[:, i], s=8, alpha=alpha, color=color, edgecolors="none")
                if t_vec is not None and j < t_vec.size and i < t_vec.size:
                    ax.axvline(t_vec[j], color=true_color, lw=1.0, ls="--", alpha=0.8)
                    ax.axhline(t_vec[i], color=true_color, lw=1.0, ls="--", alpha=0.8)
                    ax.plot(t_vec[j], t_vec[i], marker="*", markersize=9, color=true_color)

            if i == dim - 1:
                ax.set_xlabel(names[j])
            else:
                ax.tick_params(labelbottom=False)
            if j == 0 and i > 0:
                ax.set_ylabel(names[i])
            elif j > 0:
                ax.tick_params(labelleft=False)

    fig.tight_layout()
    return fig, axes


def calibration_plot(
    report: PosteriorCalibrationReport,
    *,
    param_names: Optional[Sequence[str]] = None,
    fig: Optional[Any] = None,
    figsize: Tuple[float, float] = (12.0, 9.0),
) -> Tuple[Any, np.ndarray]:
    """
    Plot a 4-panel posterior calibration diagnostic summary for a
    :class:`PosteriorCalibrationReport` (lazy ``matplotlib``).
    """
    import matplotlib.pyplot as plt

    if fig is None:
        fig, axes = plt.subplots(2, 2, figsize=figsize)
    else:
        axes = np.asarray(fig.subplots(2, 2))

    levels = np.asarray(report.coverage_levels, dtype=np.float64)
    cc = np.asarray(report.central_coverage, dtype=np.float64)
    hc = np.asarray(report.hpd_coverage, dtype=np.float64)
    sh = np.asarray(report.shrinkage, dtype=np.float64)
    zs = np.asarray(report.zscore, dtype=np.float64)
    ranks = np.asarray(report.sbc_ranks, dtype=np.int64)
    ks_p = np.asarray(report.ks_pvalues, dtype=np.float64)

    dim = ranks.shape[1] if ranks.ndim == 2 else (sh.shape[1] if sh.ndim == 2 else 1)
    names = list(param_names) if param_names is not None else list(report.param_names or [])
    if len(names) < dim:
        names = [f"theta_{d}" for d in range(dim)]

    # 1. Empirical vs nominal coverage
    ax_cov = axes[0, 0]
    ax_cov.plot([0.0, 1.0], [0.0, 1.0], "k--", lw=1.0, label="Ideal y=x")
    if levels.size > 0 and cc.size > 0:
        cc_mean = np.mean(cc, axis=1) if cc.ndim == 2 else cc
        ax_cov.plot(levels, cc_mean, "o-", label="Mean central coverage")
    if levels.size > 0 and hc.size > 0:
        ax_cov.plot(levels, hc, "s-", label="Joint HPD coverage")
    ax_cov.set_xlim(0.0, 1.0)
    ax_cov.set_ylim(0.0, 1.05)
    ax_cov.set_xlabel("Nominal credibility level")
    ax_cov.set_ylabel("Empirical coverage")
    ax_cov.set_title("Empirical vs. Nominal Coverage")
    ax_cov.legend(loc="best", fontsize=8)

    # 2. Shrinkage vs |z-score|
    ax_sz = axes[0, 1]
    if sh.size > 0 and zs.size > 0:
        for d in range(dim):
            ax_sz.scatter(
                sh[:, d],
                np.abs(zs[:, d]),
                s=16,
                alpha=0.55,
                label=names[d],
            )
    ax_sz.axhline(2.0, color="0.5", ls="--", lw=0.9)
    ax_sz.axvline(0.5, color="0.5", ls=":", lw=0.9)
    ax_sz.set_xlabel("Posterior shrinkage")
    ax_sz.set_ylabel("|Posterior z-score|")
    ax_sz.set_title("Identification Diagnostic (Shrinkage vs. |z|)")
    if dim <= 8:
        ax_sz.legend(loc="best", fontsize=8)

    # 3. SBC Rank Histogram (pooled / mean across dimensions or first dim)
    ax_sbc = axes[1, 0]
    if ranks.size > 0 and report.n_posterior_samples > 0:
        counts, band = sbc_histogram(
            ranks,
            n_posterior_samples=int(report.n_posterior_samples),
            n_bins=min(20, max(5, int(report.n_calibration // 10) or 10)),
            ax=None,
            plot=False,
        )
        mean_counts = np.mean(counts, axis=1) if counts.ndim == 2 else counts
        nb = mean_counts.size
        centers = np.linspace(0.5 / nb, 1.0 - 0.5 / nb, nb)
        ax_sbc.axhspan(band[0], band[1], color="0.85", alpha=0.8, label="99% uniform CI")
        ax_sbc.bar(centers, mean_counts, width=0.85 / nb, alpha=0.8, edgecolor="k", lw=0.4)
    ax_sbc.set_xlim(0.0, 1.0)
    ax_sbc.set_xlabel("Normalized SBC rank")
    ax_sbc.set_ylabel("Mean count across dims")
    ax_sbc.set_title("SBC Rank Uniformity")
    ax_sbc.legend(loc="best", fontsize=8)

    # 4. KS uniformity p-values
    ax_ks = axes[1, 1]
    if ks_p.size > 0:
        xpos = np.arange(ks_p.size)
        ax_ks.bar(xpos, ks_p, color="C2", alpha=0.8, edgecolor="k", lw=0.4)
        ax_ks.axhline(0.05, color="C3", ls="--", lw=1.0, label="p = 0.05")
        ax_ks.set_xticks(xpos)
        ax_ks.set_xticklabels(names[: ks_p.size], rotation=30, ha="right", fontsize=8)
        ax_ks.set_ylim(0.0, 1.05)
        ax_ks.legend(loc="best", fontsize=8)
    ax_ks.set_ylabel("KS p-value")
    ax_ks.set_title("Per-Parameter SBC KS Uniformity")

    fig.tight_layout()
    return fig, axes
