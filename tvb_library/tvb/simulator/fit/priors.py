# -*- coding: utf-8 -*-
"""Native C++-accelerated priors (including Regularized Horseshoe) for fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple, Union

import numpy as np
from scipy import sparse as sp_sparse

from tvb.basic.repr_html import (
    ReprHTMLMixin,
    VisualBlock,
    format_value,
    prior_svg_thumbnail,
)
from ._ext import _cpp

_cpp_fit = _cpp.fit


def _as_f64(arr: Union[float, Iterable[float], np.ndarray], size: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 1 and size > 1:
        a = np.full(size, float(a[0]), dtype=np.float64)
    if a.size != size:
        raise ValueError(f"Prior parameter length {a.size} != target size {size}.")
    if not np.all(np.isfinite(a)):
        raise ValueError("Prior parameter array contains non-finite values.")
    return np.ascontiguousarray(a, dtype=np.float64)


class BasePrior(ReprHTMLMixin):
    """Base class for parameter priors returning ``(nll, grad_theta)``."""

    def nll_and_grad(
        self, theta_slice: np.ndarray, extra_aux: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        raise NotImplementedError

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        param = getattr(self, "param", None)
        title = f"{type(self).__name__}({param})" if param else type(self).__name__
        details = {}
        spark = prior_svg_thumbnail(self, show_bounds=True)
        if spark is not None:
            details["density"] = spark
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            details[k] = format_value(v)
        weight = getattr(self, "weight", None)
        subtitle = f"w={format_value(weight)}" if weight is not None else None
        return VisualBlock(
            "single",
            (),
            names=title,
            subtitles=subtitle,
            details=details or None,
            status="neutral",
        )


@dataclass
class GaussianPrior(BasePrior):
    """Isotropic or diagonal Gaussian prior on named parameter *param*."""

    param: str
    mean: Union[float, np.ndarray] = 0.0
    std: Union[float, np.ndarray] = 1.0
    weight: float = 1.0

    def __post_init__(self):
        mu = np.asarray(self.mean, dtype=np.float64)
        sig = np.asarray(self.std, dtype=np.float64)
        if not np.all(np.isfinite(mu)):
            raise ValueError("GaussianPrior.mean must contain finite values")
        if not np.all(np.isfinite(sig)) or np.any(sig <= 0.0):
            raise ValueError("GaussianPrior.std must be finite and strictly positive")
        if not np.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"GaussianPrior.weight must be finite >= 0, got {self.weight!r}")

    def nll_and_grad(
        self, theta_slice: np.ndarray, extra_aux: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        x = np.ascontiguousarray(theta_slice, dtype=np.float64).ravel()
        mu = _as_f64(self.mean, x.size)
        sig = _as_f64(self.std, x.size)
        nll, grad = _cpp_fit.gaussian_prior_nll_grad(x, mu, sig)
        return self.weight * float(nll), (self.weight * grad).reshape(theta_slice.shape), None


@dataclass
class LaplacePrior(BasePrior):
    """Smooth Charbonnier L1/Laplace sparsity prior on *param*."""

    param: str
    loc: Union[float, np.ndarray] = 0.0
    scale: Union[float, np.ndarray] = 1.0
    eps: float = 1e-6
    weight: float = 1.0

    def __post_init__(self):
        loc = np.asarray(self.loc, dtype=np.float64)
        sc = np.asarray(self.scale, dtype=np.float64)
        if not np.all(np.isfinite(loc)):
            raise ValueError("LaplacePrior.loc must contain finite values")
        if not np.all(np.isfinite(sc)) or np.any(sc <= 0.0):
            raise ValueError("LaplacePrior.scale must be finite and strictly positive")
        if not np.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"LaplacePrior.eps must be finite > 0, got {self.eps!r}")
        if not np.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"LaplacePrior.weight must be finite >= 0, got {self.weight!r}")

    def nll_and_grad(
        self, theta_slice: np.ndarray, extra_aux: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        x = np.ascontiguousarray(theta_slice, dtype=np.float64).ravel()
        mu = _as_f64(self.loc, x.size)
        sc = _as_f64(self.scale, x.size)
        nll, grad = _cpp_fit.laplace_prior_nll_grad(x, mu, sc, float(self.eps))
        return self.weight * float(nll), (self.weight * grad).reshape(theta_slice.shape), None


@dataclass
class GraphLaplacianPrior(BasePrior):
    """Spatial smoothness quadratic prior ``0.5 * alpha * x^T L x``."""

    param: str
    laplacian: Any
    alpha: float = 1.0
    weight: float = 1.0

    def __post_init__(self):
        if not np.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError(f"GraphLaplacianPrior.alpha must be finite >= 0, got {self.alpha!r}")
        if not np.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"GraphLaplacianPrior.weight must be finite >= 0, got {self.weight!r}")
        if sp_sparse.issparse(self.laplacian):
            sh = self.laplacian.shape
            if len(sh) != 2 or sh[0] != sh[1]:
                raise ValueError(f"GraphLaplacianPrior sparse laplacian must be square 2D, got {sh}")
        else:
            L = np.asarray(self.laplacian, dtype=np.float64)
            if L.ndim != 2 or L.shape[0] != L.shape[1]:
                raise ValueError(f"GraphLaplacianPrior laplacian must be square 2D, got {L.shape}")
            if not np.all(np.isfinite(L)):
                raise ValueError("GraphLaplacianPrior laplacian contains non-finite values")

    def nll_and_grad(
        self, theta_slice: np.ndarray, extra_aux: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        x = np.ascontiguousarray(theta_slice, dtype=np.float64).ravel()
        n = x.size
        if sp_sparse.issparse(self.laplacian):
            if self.laplacian.shape != (n, n):
                raise ValueError(
                    f"GraphLaplacianPrior shape {self.laplacian.shape} != ({n}, {n})"
                )
            Lx = np.asarray(self.laplacian.dot(x), dtype=np.float64).ravel()
            Ltx = np.asarray(self.laplacian.T.dot(x), dtype=np.float64).ravel()
            nll = 0.5 * float(self.alpha) * float(np.dot(x, Lx))
            grad = 0.5 * float(self.alpha) * (Lx + Ltx)
            w = float(self.weight)
            return w * nll, (w * grad).reshape(theta_slice.shape), None
        L_mat = np.ascontiguousarray(self.laplacian, dtype=np.float64)
        if L_mat.shape != (n, n):
            raise ValueError(f"GraphLaplacianPrior shape {L_mat.shape} != ({n}, {n})")
        nll, grad = _cpp_fit.graph_laplacian_prior_nll_grad(
            x, L_mat, float(self.alpha)
        )
        w = float(self.weight)
        return w * float(nll), (w * grad).reshape(theta_slice.shape), None


@dataclass
class RegularizedHorseshoePrior(BasePrior):
    """Piironen & Vehtari (2017) Regularized Horseshoe prior for sparse deviations.

    Supports two modes:
    - ``mode="joint"``: optimizes joint MAP/variational state ``(delta_w,
      log_lambda_e, log_tau, log_c)`` where auxiliary shrinkage hyperparameters
      are appended cleanly to unconstrained ``z``.
    - ``mode="collapsed"``: evaluates the closed-form Student-t + slab penalty
      directly on ``delta_w`` without adding auxiliary parameters.
    """

    param: str
    mode: str = "joint"
    tau: float = 0.1
    c_slab: float = 2.0
    alpha: float = 1.0
    scale_0: float = 0.1
    slab_df: float = 4.0
    slab_scale: float = 2.0
    eps_scale: float = 1e-4
    weight: float = 1.0

    def __post_init__(self):
        if self.mode not in ("joint", "collapsed"):
            raise ValueError(
                f"RegularizedHorseshoePrior.mode must be 'joint' or 'collapsed', got {self.mode!r}"
            )
        for name, val in (
            ("tau", self.tau),
            ("c_slab", self.c_slab),
            ("scale_0", self.scale_0),
            ("slab_df", self.slab_df),
            ("slab_scale", self.slab_scale),
            ("eps_scale", self.eps_scale),
        ):
            if not np.isfinite(val) or float(val) <= 0.0:
                raise ValueError(
                    f"RegularizedHorseshoePrior.{name} must be finite > 0, got {val!r}"
                )
        if not np.isfinite(self.alpha) or float(self.alpha) < 0.0:
            raise ValueError(
                f"RegularizedHorseshoePrior.alpha must be finite >= 0, got {self.alpha!r}"
            )
        if not np.isfinite(self.weight) or float(self.weight) < 0.0:
            raise ValueError(
                f"RegularizedHorseshoePrior.weight must be finite >= 0, got {self.weight!r}"
            )

    def aux_dim(self, target_dim: int) -> int:
        return (target_dim + 2) if self.mode == "joint" else 0

    def init_aux(self, target_dim: int) -> np.ndarray:
        if self.mode != "joint":
            return np.zeros(0, dtype=np.float64)
        out = np.zeros(target_dim + 2, dtype=np.float64)
        out[:target_dim] = 0.0  # log(lambda_e) = 0 -> lambda_e = 1
        out[target_dim] = np.log(max(float(self.scale_0), 1e-4))
        out[target_dim + 1] = np.log(max(float(self.slab_scale), 1e-4))
        return out

    def nll_and_grad(
        self, theta_slice: np.ndarray, extra_aux: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        x = np.ascontiguousarray(theta_slice, dtype=np.float64).ravel()
        if self.mode == "collapsed":
            nll, grad = _cpp_fit.regularized_horseshoe_collapsed_nll_grad(
                x, float(self.tau), float(self.c_slab), float(self.alpha)
            )
            return self.weight * float(nll), (self.weight * grad).reshape(theta_slice.shape), None

        if extra_aux is None or extra_aux.size != x.size + 2:
            raise ValueError(
                f"Joint RegularizedHorseshoePrior expects {x.size + 2} aux params, got {None if extra_aux is None else extra_aux.size}"
            )
        aux = np.ascontiguousarray(extra_aux, dtype=np.float64).ravel()
        log_lam = aux[: x.size]
        log_tau = float(aux[x.size])
        log_c = float(aux[x.size + 1])
        nll, g_dw, g_ll, g_lt, g_lc = _cpp_fit.regularized_horseshoe_joint_nll_grad(
            x,
            log_lam,
            log_tau,
            log_c,
            float(self.scale_0),
            float(self.slab_df),
            float(self.slab_scale),
            float(self.eps_scale),
        )
        g_aux = np.empty(x.size + 2, dtype=np.float64)
        g_aux[: x.size] = self.weight * np.asarray(g_ll, dtype=np.float64)
        g_aux[x.size] = self.weight * float(g_lt)
        g_aux[x.size + 1] = self.weight * float(g_lc)
        return (
            self.weight * float(nll),
            (self.weight * np.asarray(g_dw, dtype=np.float64)).reshape(theta_slice.shape),
            g_aux,
        )
