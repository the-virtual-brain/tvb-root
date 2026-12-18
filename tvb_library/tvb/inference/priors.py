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
Prior distributions with smooth unconstrained bijections, analytical
derivatives, deterministic sampling, JSON serialization, and ``_cpp.infer``
conversion for TVB Simulation-Based Inference.

Parameter space convention:
    All prior distributions operate on **prior-support space** ``theta``
    (stored in ``SimulationBank.theta`` and ``PosteriorResult.samples``).
    When a prior specifies a non-identity ``transform`` (e.g. ``"exp"`` or
    ``"softplus"``), simulator evaluations receive ``prior.apply_transform(...)``
    (or ``prior.apply_transform_batch(...)`` for 2D batches) while inference,
    densities, and bijections remain defined directly over ``theta``.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from tvb.basic.repr_html import (
    DetailTable,
    ReprHTMLMixin,
    VisualBlock,
    format_value,
    prior_svg_thumbnail,
)

import numpy as np
from scipy import special

__all__ = [
    "BoxUniform",
    "Gamma",
    "LogNormal",
    "Normal",
    "TruncatedNormal",
    "ProductPrior",
    "prior_from_dict",
]

_VALID_TRANSFORMS = ("identity", "exp", "softplus")
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_TN_GL_X, _TN_GL_W = np.polynomial.legendre.leggauss(64)
_TN_GL_U = 0.5 * (_TN_GL_X + 1.0)
_TN_GL_WU = 0.5 * _TN_GL_W
_TN_GL_U.setflags(write=False)
_TN_GL_WU.setflags(write=False)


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


def _cpp_transform_map(cpp_inf) -> dict:
    return {
        "identity": cpp_inf.ParamTransformKind.Identity,
        "exp": cpp_inf.ParamTransformKind.Exp,
        "softplus": cpp_inf.ParamTransformKind.Softplus,
    }


def _normalize_transform(t: Optional[str]) -> str:
    if t is None:
        return "identity"
    s = str(t).strip().lower()
    if s not in _VALID_TRANSFORMS:
        raise ValueError(
            f"Unsupported parameter transform {t!r}; expected one of {_VALID_TRANSFORMS}."
        )
    return s


def _normalize_names(
    dim: int,
    name: Optional[str] = None,
    names: Optional[Sequence[str]] = None,
    prefix: str = "theta",
) -> List[str]:
    if names is not None:
        out = [str(n) for n in names]
        if len(out) != dim:
            raise ValueError(f"Expected {dim} parameter names, got {len(out)}.")
        return out
    if name is not None:
        if dim == 1:
            return [str(name)]
        return [f"{name}_{i}" for i in range(dim)]
    if dim == 1:
        return [f"{prefix}_0"]
    return [f"{prefix}_{i}" for i in range(dim)]


def _normalize_transforms(
    dim: int,
    transform: Optional[str] = None,
    transforms: Optional[Sequence[str]] = None,
) -> List[str]:
    if transforms is not None:
        if isinstance(transforms, str):
            return [_normalize_transform(transforms)] * dim
        out = [_normalize_transform(t) for t in transforms]
        if len(out) != dim:
            raise ValueError(f"Expected {dim} parameter transforms, got {len(out)}.")
        return out
    return [_normalize_transform(transform)] * dim


def _apply_transform_1d(kind: str, vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if kind == "identity":
        return arr
    if kind == "exp":
        return np.exp(arr)
    if kind == "softplus":
        return np.where(arr > 32.0, arr, np.where(arr < -32.0, np.exp(arr), np.log1p(np.exp(np.minimum(arr, 32.0)))))
    raise ValueError(f"Unsupported transform kind {kind!r}.")


def _log_norm_cdf_diff(alpha: float, beta: float) -> float:
    """Numerically stable ``log(Phi(beta) - Phi(alpha))`` matching ``tvb_priors.hpp``."""
    if not (alpha < beta):
        return -np.inf
    if alpha >= 0.0:
        diff = 0.5 * (math.erfc(alpha * math.sqrt(0.5)) - math.erfc(beta * math.sqrt(0.5)))
    elif beta <= 0.0:
        diff = 0.5 * (math.erfc(-beta * math.sqrt(0.5)) - math.erfc(-alpha * math.sqrt(0.5)))
    else:
        diff = 0.5 * (math.erf(beta * math.sqrt(0.5)) - math.erf(alpha * math.sqrt(0.5)))
    if diff > 1e-300 and math.isfinite(diff):
        return math.log(diff)
    a, b = (alpha, beta) if alpha <= 0.0 else (-beta, -alpha)
    lcb = float(special.log_ndtr(b))
    lca = float(special.log_ndtr(a))
    if not math.isfinite(lcb):
        return -np.inf
    delta = (lca - lcb) if math.isfinite(lca) else -np.inf
    if delta >= 0.0:
        return -np.inf
    if delta > -1e-12:
        return lcb + math.log(max(1e-300, -math.expm1(delta)))
    return lcb + math.log1p(-math.exp(delta))


def _sample_truncnorm_1d_numpy(
    mu: float,
    sigma: float,
    low: float,
    high: float,
    alpha: float,
    beta: float,
    n: int,
    rng,
) -> np.ndarray:
    """Draw ``n`` samples from scalar N(mu, sigma^2) truncated to ``[low, high]``."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    flip = alpha > 0.0
    if flip:
        alpha, beta = -beta, -alpha
    log_mass = _log_norm_cdf_diff(alpha, beta)
    if log_mass >= -14.0:
        pa = float(special.ndtr(alpha))
        mass = math.exp(log_mass)
        u = rng.uniform(0.0, 1.0, size=n)
        p = np.clip(pa + u * mass, 1e-300, 1.0 - 1e-16)
        z = np.clip(special.ndtri(p), alpha, beta)
    else:
        neg_flipped = beta <= 0.0
        a_pos = -beta if neg_flipped else 0.0
        b_pos = -alpha if neg_flipped else beta
        z = np.empty(n, dtype=np.float64)
        filled = 0
        max_rounds = 10000
        if a_pos > 0.0:
            w = b_pos - a_pos
            if w > 2.0:
                a_star = 0.5 * (a_pos + math.hypot(a_pos, 2.0))
                rnd = 0
                while filled < n and rnd < max_rounds:
                    rnd += 1
                    batch = max(64, (n - filled) * 2)
                    u1 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    u2 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    cand = a_pos - np.log(u1) / a_star
                    diff = cand - a_star
                    acc = (cand <= b_pos) & (np.log(u2) <= -0.5 * diff * diff)
                    vals = cand[acc]
                    take = min(vals.size, n - filled)
                    if take > 0:
                        z[filled : filled + take] = -vals[:take] if neg_flipped else vals[:take]
                        filled += take
                if filled < n:
                    raise RuntimeError("TruncatedNormal: exceeded Robert rejection iterations.")
            else:
                e_m_aw = math.expm1(-a_pos * w)
                rnd = 0
                while filled < n and rnd < max_rounds:
                    rnd += 1
                    batch = max(64, (n - filled) * 2)
                    u1 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    u2 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    if math.isclose(e_m_aw, 0.0, rel_tol=0.0, abs_tol=0.0):
                        t = u1 * w
                    else:
                        t = np.minimum(w, -np.log1p(u1 * e_m_aw) / a_pos)
                    acc = np.log(u2) <= -0.5 * t * t
                    cand = a_pos + t[acc]
                    take = min(cand.size, n - filled)
                    if take > 0:
                        z[filled : filled + take] = -cand[:take] if neg_flipped else cand[:take]
                        filled += take
                if filled < n:
                    mid = a_pos + 0.5 * w
                    z[filled:] = -mid if neg_flipped else mid
        else:
            z_mode = (
                0.0
                if (alpha <= 0.0 <= beta)
                else (alpha if abs(alpha) < abs(beta) else beta)
            )
            log_pmax = -0.5 * z_mode * z_mode
            rnd = 0
            while filled < n and rnd < max_rounds:
                rnd += 1
                batch = max(64, (n - filled) * 2)
                u1 = rng.uniform(0.0, 1.0, size=batch)
                u2 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                cand = alpha + (beta - alpha) * u1
                acc = np.log(u2) <= (-0.5 * cand * cand - log_pmax)
                vals = cand[acc]
                take = min(vals.size, n - filled)
                if take > 0:
                    z[filled : filled + take] = vals[:take]
                    filled += take
            if filled < n:
                z[filled:] = 0.5 * (alpha + beta)
    if flip:
        z = -z
    return np.clip(mu + sigma * z, np.nextafter(low, high), np.nextafter(high, low))


def _mills_asymp_factor(z: float) -> float:
    """Six-term asymptotic Mills-ratio factor ``-z * Phi(z) / phi(z)`` for ``z <= -10``."""
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    return max(
        1e-300,
        1.0
        - inv_z2
        * (
            1.0
            - inv_z2
            * (3.0 - inv_z2 * (15.0 - inv_z2 * (105.0 - inv_z2 * 945.0)))
        ),
    )


def _truncnorm_far_tail_logpdf_1d(
    z: np.ndarray,
    sigma: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Asymptotic Mills-ratio log-density fallback matching ``tvb_priors.hpp``."""
    flip = alpha > 0.0
    a = -beta if flip else alpha
    b = -alpha if flip else beta
    z_f = -z if flip else z
    if not (a < b < -10.0):
        return np.full(z.shape, -np.inf, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        diff_zb = np.where(b == z_f, 0.0, (b - z_f) * (0.5 * z_f + 0.5 * b))
    mb = _mills_asymp_factor(b)
    ma = _mills_asymp_factor(a)
    diff_ab = (b - a) * (0.5 * a + 0.5 * b)
    log_sub = 0.0
    if math.isfinite(diff_ab) and diff_ab > -745.0:
        log_term = diff_ab + math.log((b / a) * (ma / mb))
        if log_term >= 0.0:
            return np.full(z.shape, -np.inf, dtype=np.float64)
        if log_term > -1e-12:
            log_sub = math.log(max(1e-300, -math.expm1(log_term)))
        else:
            log_sub = math.log1p(-math.exp(log_term))
    out = -math.log(sigma) + diff_zb + math.log(-b) - math.log(mb) - log_sub
    return np.where(np.isfinite(diff_zb), out, -np.inf)


def _gl_truncnorm_half_moments(s: float, w: float) -> Tuple[float, float, float]:
    """Compute ``(E[t], std[t], Z)`` for ``g(t) = exp(-s*t - 0.5*t^2)`` on ``[0, w]``."""
    if w <= 0.0 or not math.isfinite(s):
        return 0.0, 0.0, 0.0
    t_cut = 100.0 / (s + math.hypot(s, 10.0))
    span_eff = min(w, t_cut) if math.isfinite(w) else t_cut
    t = span_eff * _TN_GL_U
    weights = _TN_GL_WU * np.exp(-s * t - 0.5 * t * t)
    z0 = float(np.sum(weights))
    u_bar = float(np.sum(weights * _TN_GL_U)) / z0
    var_u = float(np.sum(weights * (_TN_GL_U - u_bar) ** 2)) / z0
    return span_eff * u_bar, span_eff * math.sqrt(var_u), z0 * span_eff


def _truncnorm_moments_1d(mu: float, sigma: float, low: float, high: float) -> Tuple[float, float]:
    """Evaluate cancellation-free ``(mean, std)`` for 1D ``TruncatedNormal``."""
    span = high - low
    alpha = (low - mu) / sigma
    beta = (high - mu) / sigma
    if abs(alpha) < 1e-10 and abs(beta) < 1e-10:
        return 0.5 * (low + high), span / math.sqrt(12.0)
    w = span / sigma
    if alpha > 0.0:
        et, std_t, _ = _gl_truncnorm_half_moments(alpha, w)
        return min(high, max(low, low + sigma * et)), min(0.5 * span, sigma * std_t)
    if beta <= 0.0:
        et, std_t, _ = _gl_truncnorm_half_moments(-beta, w)
        return min(high, max(low, high - sigma * et)), min(0.5 * span, sigma * std_t)
    et_l, std_l, z_l = _gl_truncnorm_half_moments(0.0, -alpha)
    et_r, std_r, z_r = _gl_truncnorm_half_moments(0.0, beta)
    z_tot = z_l + z_r
    if z_tot <= 0.0 or not math.isfinite(z_tot):
        return 0.5 * (low + high), span / math.sqrt(12.0)
    w_l = z_l / z_tot
    w_r = z_r / z_tot
    mu_z = w_r * et_r - w_l * et_l
    sw_l, sw_r = math.sqrt(w_l), math.sqrt(w_r)
    std_z = math.hypot(
        math.hypot(sw_l * std_l, sw_l * (-et_l - mu_z)),
        math.hypot(sw_r * std_r, sw_r * (et_r - mu_z)),
    )
    return min(high, max(low, mu + sigma * mu_z)), min(0.5 * span, sigma * std_z)


def _clamp_strict_open(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Clamp values strictly inside ``(low, high)`` in float64."""
    lo_next = np.nextafter(low, high)
    hi_next = np.nextafter(high, low)
    return np.clip(x, lo_next, hi_next)


class _PriorBase(ReprHTMLMixin):
    """
    Base interface shared by 1D (``Prior1D``) and heterogeneous ``ProductPrior``.

    All densities, support checks, bijections, ``SimulationBank.theta``, and
    ``PosteriorResult.samples`` operate in **prior-support space** ``theta``.
    Simulator parameter overrides are mapped via :meth:`apply_transform` /
    :meth:`apply_transform_batch` right before executing forward simulations.
    """

    dim: int
    names: List[str]
    transforms: List[str]

    def _check_shape(self, arr, name: str = "theta") -> Tuple[np.ndarray, bool]:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 0:
            if self.dim != 1:
                raise ValueError(
                    f"Scalar {name} is only valid for dim=1 priors, got dim={self.dim}."
                )
            return a.reshape(1, 1), True
        is_1d = a.ndim == 1
        if is_1d:
            if a.shape[0] != self.dim:
                raise ValueError(
                    f"1D {name} length ({a.shape[0]}) must match prior.dim ({self.dim})."
                )
            return a.reshape(1, self.dim), True
        if a.ndim == 2:
            if a.shape[1] != self.dim:
                raise ValueError(
                    f"{name}.shape[1] ({a.shape[1]}) must match prior.dim ({self.dim})."
                )
            return a, False
        raise ValueError(f"{name} must be 1D (D,) or 2D (N, D), got shape {a.shape}.")

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_cpp_prior_cache", None)
        return state

    def _get_cached_cpp_prior(self, *, require_f32_interior: bool = False):
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            return None
        key = (
            id(cpp_inf),
            bool(require_f32_interior),
            tuple(self.names),
            tuple(self.transforms),
        )
        cache = getattr(self, "_cpp_prior_cache", None)
        if cache is None:
            cache = {}
            self._cpp_prior_cache = cache
        cached = cache.get(key)
        if cached is None:
            specs = self._to_cpp_specs(require_f32_interior=bool(require_f32_interior))
            cached = cpp_inf.ProductPrior(
                specs, require_f32_interior=bool(require_f32_interior)
            )
            cache[key] = cached
        return cached

    def _delegate_cpp_or_numpy(
        self,
        arr,
        cpp_method: str,
        numpy_method: str,
        *,
        preserve_1d: bool,
        name: str = "theta",
    ) -> np.ndarray:
        th2, was_1d = self._check_shape(arr, name)
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            out = np.asarray(
                getattr(cpp_prior, cpp_method)(np.ascontiguousarray(th2, dtype=np.float64)),
                dtype=np.float64,
            )
        else:
            out = getattr(self, numpy_method)(th2)
        return (out[0] if was_1d else out) if preserve_1d else out

    def in_support(self, theta, strict: bool = False) -> Union[bool, np.ndarray]:
        th2, was_single = self._check_shape(theta, "theta")
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            ok = np.asarray(
                cpp_prior.in_support(
                    np.ascontiguousarray(th2, dtype=np.float64), strict=bool(strict)
                ),
                dtype=bool,
            )
        else:
            ok = self._in_support_2d_numpy(th2, strict=bool(strict))
        return bool(ok[0]) if was_single else ok

    def log_prob(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta, "log_prob", "_log_prob_2d_numpy", preserve_1d=False
        )

    def grad_log_prob(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta, "grad_log_prob", "_grad_log_prob_2d_numpy", preserve_1d=True
        )

    def to_unconstrained(self, theta) -> np.ndarray:
        th2, was_1d = self._check_shape(theta, "theta")
        th_prep = self._prepare_to_unconstrained(th2)
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            out = np.asarray(
                cpp_prior.to_unconstrained(
                    np.ascontiguousarray(th_prep, dtype=np.float64)
                ),
                dtype=np.float64,
            )
        else:
            out = self._to_unconstrained_2d_numpy(th_prep)
        return out[0] if was_1d else out

    def from_unconstrained(self, u) -> np.ndarray:
        u2, was_1d = self._check_shape(u, "u")
        self._validate_from_unconstrained(u2)
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None and np.all(np.isfinite(u2)):
            out = np.asarray(
                cpp_prior.from_unconstrained(
                    np.ascontiguousarray(u2, dtype=np.float64)
                ),
                dtype=np.float64,
            )
        else:
            out = self._from_unconstrained_2d_numpy(u2)
        return out[0] if was_1d else out

    def du_dtheta(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta, "du_dtheta", "_du_dtheta_2d_numpy", preserve_1d=True
        )

    def log_abs_det_jacobian(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta,
            "log_abs_det_jacobian",
            "_log_abs_det_jacobian_2d_numpy",
            preserve_1d=False,
        )

    def d_log_abs_det_jacobian_dtheta(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta,
            "d_log_abs_det_jacobian_dtheta",
            "_d_log_abs_det_jacobian_dtheta_2d_numpy",
            preserve_1d=True,
        )

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        return th2

    def _validate_from_unconstrained(self, u2: np.ndarray) -> None:
        return None

    def to_unbounded(self, theta):
        """Alias for :meth:`to_unconstrained`."""
        return self.to_unconstrained(theta)

    def from_unbounded(self, u):
        """Alias for :meth:`from_unconstrained`."""
        return self.from_unconstrained(u)

    def _apply_transform_2d(self, th2: np.ndarray) -> np.ndarray:
        out = np.empty_like(th2, dtype=np.float64)
        for j, tk in enumerate(self.transforms):
            out[:, j] = _apply_transform_1d(tk, th2[:, j])
        return out

    def apply_transform(self, theta):
        """
        Map prior-support parameters ``theta`` to physical simulator overrides.

        ``SimulationBank.theta`` and ``PosteriorResult.samples`` always remain
        in prior-support space; this transform is applied only when populating
        simulator overrides.
        """
        arr = np.asarray(theta, dtype=np.float64)
        th2, was_1d = self._check_shape(arr, "theta")
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            out = np.asarray(
                cpp_prior.apply_transform(np.ascontiguousarray(th2, dtype=np.float64)),
                dtype=np.float64,
            )
        else:
            out = self._apply_transform_2d(th2)
        if arr.ndim == 0:
            return float(out[0, 0])
        return out[0] if was_1d else out

    def apply_transform_batch(self, theta) -> np.ndarray:
        """
        Batch transform mapping ``theta`` of shape ``(N, dim)`` (or ``(dim,)``)
        in prior-support space to physical simulator overrides of shape ``(N, dim)``.
        """
        th2, _ = self._check_shape(theta, "theta")
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            return np.asarray(
                cpp_prior.apply_transform_batch(
                    np.ascontiguousarray(th2, dtype=np.float64)
                ),
                dtype=np.float64,
            )
        return self._apply_transform_2d(th2)

    def _resolve_rng_or_seed(self, seed=None, rng=None):
        if rng is not None:
            return rng, None
        if isinstance(seed, (np.random.RandomState, np.random.Generator)):
            return seed, None
        if seed is None:
            return None, 42
        return None, int(seed)

    def sample(self, n: int, seed: Union[int, np.random.RandomState, np.random.Generator, None] = None, *, rng=None):
        """Draw ``(n, dim)`` samples from the prior."""
        n_int = int(n)
        if n_int < 0:
            raise ValueError(f"n must be >= 0, got {n_int}.")
        rng_obj, seed_int = self._resolve_rng_or_seed(seed=seed, rng=rng)
        if rng_obj is None:
            cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
            if cpp_prior is not None:
                return np.asarray(cpp_prior.sample(n_int, int(seed_int)), dtype=np.float64)
            rng_obj = np.random.default_rng(int(seed_int))
        return self._sample_numpy(n_int, rng_obj)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        raise NotImplementedError

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        raise NotImplementedError

    def to_cpp(self, *, require_f32_interior: bool = False):
        """Convert this prior into a C++ ``_cpp.infer.ProductPrior``."""
        cached = self._get_cached_cpp_prior(require_f32_interior=require_f32_interior)
        if cached is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        return cached

    def _to_spec_dicts(self) -> List[dict]:
        raise NotImplementedError

    def to_dict(self) -> dict:
        """Serialize this prior into a JSON-compatible dictionary."""
        return {
            "kind": "ProductPrior",
            "dim": int(self.dim),
            "names": list(self.names),
            "transforms": list(self.transforms),
            "dims": self._to_spec_dicts(),
        }

    @classmethod
    def from_dict(cls, data: dict):
        """Reconstruct a prior from :meth:`to_dict` output."""
        return prior_from_dict(data)

    def _prior_param_summary(self) -> Tuple[str, Dict[str, Any]]:
        """Build compact (subtitle, details) for 1D or vector prior instances."""
        cls_name = type(self).__name__
        details: Dict[str, Any] = {
            "distribution": cls_name,
            "dim": int(self.dim),
            "names": format_value(self.names),
        }
        spark = prior_svg_thumbnail(self, show_bounds=True)
        if spark is not None:
            details["density"] = spark
        param_parts = []
        for attr in ("low", "high", "mu", "sigma", "shape", "rate"):
            val = getattr(self, attr, None)
            if val is not None:
                fval = format_value(val)
                details[attr] = fval
                param_parts.append(f"{attr}={fval}")
        transforms = list(getattr(self, "transforms", ()))
        if transforms:
            details["transforms"] = format_value(transforms)
        if self.dim == 1 and self.names:
            sub = f"{self.names[0]}: {', '.join(param_parts)}" if param_parts else self.names[0]
        else:
            sub = f"dim={self.dim}" + (f", {', '.join(param_parts[:2])}" if param_parts else "")
        return sub, details

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        subtitle, details = self._prior_param_summary()
        return VisualBlock(
            "single",
            (),
            names=type(self).__name__,
            subtitles=subtitle,
            details=details,
            status="neutral",
        )


class BoxUniform(_PriorBase):
    """Independent uniform prior on ``[low, high]`` with logit unconstrained bijection."""

    def __init__(
        self,
        low,
        high,
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.low = np.array(low, dtype=np.float64, copy=True).reshape(-1)
        self.high = np.array(high, dtype=np.float64, copy=True).reshape(-1)
        if self.low.shape != self.high.shape or self.low.size == 0:
            raise ValueError("low and high must be non-empty arrays with the same shape.")
        with np.errstate(over="ignore", invalid="ignore"):
            span_finite = bool(np.all(np.isfinite(self.high - self.low)))
        if (
            np.any(~np.isfinite(self.low))
            or np.any(~np.isfinite(self.high))
            or not span_finite
            or np.any(self.high <= self.low)
            or not np.all(np.nextafter(self.low, self.high) < self.high)
        ):
            raise ValueError(
                "BoxUniform requires finite low < high with finite span and non-empty interior in every dimension."
            )
        self.low.setflags(write=False)
        self.high.setflags(write=False)
        self.dim = int(self.low.size)
        self.names = _normalize_names(self.dim, names=names)
        self.transforms = _normalize_transforms(self.dim, transforms=transforms)

    @property
    def mean(self) -> np.ndarray:
        return 0.5 * (self.low + self.high)

    @property
    def std(self) -> np.ndarray:
        return (self.high - self.low) / math.sqrt(12.0)

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        if strict:
            return np.all((th2 > self.low) & (th2 < self.high) & np.isfinite(th2), axis=-1)
        return np.all((th2 >= self.low) & (th2 <= self.high) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        return rng.uniform(self.low, self.high, size=(n, self.dim)).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        inside = self._in_support_2d_numpy(th2, strict=False)
        lp_val = -float(np.sum(np.log(self.high - self.low)))
        return np.where(inside, lp_val, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        return np.where(ok, np.zeros_like(th2, dtype=np.float64), np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 < self.low) | (th2 > self.high) | ~np.isfinite(th2)):
            raise ValueError("BoxUniform.to_unconstrained: theta outside support [low, high].")
        return _clamp_strict_open(th2, self.low, self.high)

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        th_c = _clamp_strict_open(th2, self.low, self.high)
        return np.log(th_c - self.low) - np.log(self.high - th_c)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        s = special.expit(u2)
        return _clamp_strict_open(self.low + (self.high - self.low) * s, self.low, self.high)

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (self.high - self.low) / ((th2 - self.low) * (self.high - th2))
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        th_c = _clamp_strict_open(th2, self.low, self.high)
        val = np.sum(
            np.log(self.high - self.low)
            - np.log(th_c - self.low)
            - np.log(self.high - th_c),
            axis=-1,
        )
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / (th2 - self.low) + 1.0 / (self.high - th2)
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.box_uniform(
                float(self.low[j]),
                float(self.high[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
                require_f32_interior=bool(require_f32_interior),
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "BoxUniform",
                "low": float(self.low[j]),
                "high": float(self.high[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class Gamma(_PriorBase):
    """Independent Gamma prior on ``(0, +inf)`` with log unconstrained bijection."""

    def __init__(
        self,
        shape,
        rate,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.shape = np.array(shape, dtype=np.float64, copy=True).reshape(-1)
        self.rate = np.array(rate, dtype=np.float64, copy=True).reshape(-1)
        if self.shape.shape != self.rate.shape or self.shape.size == 0:
            raise ValueError("shape and rate must be non-empty arrays with the same shape.")
        if (
            np.any(~np.isfinite(self.shape))
            or np.any(~np.isfinite(self.rate))
            or np.any(self.shape <= 0.0)
            or np.any(self.rate <= 0.0)
        ):
            raise ValueError("Gamma requires finite shape > 0 and rate > 0.")
        self.shape.setflags(write=False)
        self.rate.setflags(write=False)
        self.dim = int(self.shape.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )

    @property
    def mean(self) -> np.ndarray:
        return self.shape / self.rate

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.shape) / self.rate

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        _ = strict
        return np.all((th2 > 0.0) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        finfo = np.finfo(np.float64)
        small = self.shape < 1.0
        shape_eff = np.where(small, self.shape + 1.0, self.shape)
        g = rng.standard_gamma(shape_eff, size=(n, self.dim))
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            log_x = np.log(np.maximum(g, finfo.tiny)) - np.log(self.rate)
            if np.any(small):
                u = 1.0 - rng.random((n, self.dim))
                log_x = np.where(small, log_x + np.log(u) / self.shape, log_x)
            x = np.exp(np.clip(log_x, -708.3964185322641, 709.7827128933839))
        return np.clip(x, finfo.tiny, finfo.max).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = np.sum(
                self.shape * np.log(self.rate)
                - special.gammaln(self.shape)
                + (self.shape - 1.0) * np.log(th2)
                - self.rate * th2,
                axis=-1,
            )
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (self.shape - 1.0) / th2 - self.rate
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 <= 0.0) | ~np.isfinite(th2)):
            raise ValueError("Gamma.to_unconstrained: theta must be finite and > 0.")
        return th2

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.log(th2)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(u2, -700.0, 700.0))

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = 1.0 / th2
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -np.sum(np.log(th2), axis=-1)
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / th2
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        _ = require_f32_interior
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.gamma(
                float(self.shape[j]),
                float(self.rate[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "Gamma",
                "shape": float(self.shape[j]),
                "rate": float(self.rate[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class LogNormal(_PriorBase):
    """Independent Log-Normal prior on ``(0, +inf)`` with log unconstrained bijection."""

    def __init__(
        self,
        mu,
        sigma,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.mu = np.array(mu, dtype=np.float64, copy=True).reshape(-1)
        self.sigma = np.array(sigma, dtype=np.float64, copy=True).reshape(-1)
        if self.mu.shape != self.sigma.shape or self.mu.size == 0:
            raise ValueError("mu and sigma must be non-empty arrays with the same shape.")
        if (
            np.any(~np.isfinite(self.mu))
            or np.any(~np.isfinite(self.sigma))
            or np.any(self.sigma <= 0.0)
        ):
            raise ValueError("LogNormal requires finite mu and sigma > 0.")
        self.mu.setflags(write=False)
        self.sigma.setflags(write=False)
        self.dim = int(self.mu.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )

    @property
    def mean(self) -> np.ndarray:
        return np.exp(self.mu + 0.5 * self.sigma ** 2)

    @property
    def std(self) -> np.ndarray:
        s2 = self.sigma ** 2
        return np.sqrt((np.exp(s2) - 1.0) * np.exp(2.0 * self.mu + s2))

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        _ = strict
        return np.all((th2 > 0.0) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        z = rng.standard_normal((n, self.dim))
        return np.exp(np.clip(self.mu + self.sigma * z, -700.0, 700.0)).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(th2) - self.mu) / self.sigma
            lp = np.sum(
                -np.log(th2) - np.log(self.sigma) - _HALF_LOG_2PI - 0.5 * z ** 2,
                axis=-1,
            )
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(th2) - self.mu) / self.sigma
            val = -(1.0 + z / self.sigma) / th2
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 <= 0.0) | ~np.isfinite(th2)):
            raise ValueError("LogNormal.to_unconstrained: theta must be finite and > 0.")
        return th2

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.log(th2)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(u2, -700.0, 700.0))

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = 1.0 / th2
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -np.sum(np.log(th2), axis=-1)
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / th2
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        _ = require_f32_interior
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.log_normal(
                float(self.mu[j]),
                float(self.sigma[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "LogNormal",
                "mu": float(self.mu[j]),
                "sigma": float(self.sigma[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class Normal(_PriorBase):
    """Independent Gaussian prior on ``(-inf, +inf)`` with identity bijection."""

    def __init__(
        self,
        mu,
        sigma,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.mu = np.array(mu, dtype=np.float64, copy=True).reshape(-1)
        self.sigma = np.array(sigma, dtype=np.float64, copy=True).reshape(-1)
        if self.mu.shape != self.sigma.shape or self.mu.size == 0:
            raise ValueError("mu and sigma must be non-empty arrays with the same shape.")
        if (
            np.any(~np.isfinite(self.mu))
            or np.any(~np.isfinite(self.sigma))
            or np.any(self.sigma <= 0.0)
        ):
            raise ValueError("Normal requires finite mu and sigma > 0.")
        self.mu.setflags(write=False)
        self.sigma.setflags(write=False)
        self.dim = int(self.mu.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )

    @property
    def mean(self) -> np.ndarray:
        return self.mu.copy()

    @property
    def std(self) -> np.ndarray:
        return self.sigma.copy()

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        _ = strict
        return np.all(np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        return (self.mu + self.sigma * rng.standard_normal((n, self.dim))).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        z = (th2 - self.mu) / self.sigma
        lp = np.sum(-np.log(self.sigma) - _HALF_LOG_2PI - 0.5 * z ** 2, axis=-1)
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = np.isfinite(th2)
        val = -(th2 - self.mu) / (self.sigma ** 2)
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(th2)):
            raise ValueError("Normal.to_unconstrained: theta must be finite.")
        return th2

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return th2.copy()

    def _validate_from_unconstrained(self, u2: np.ndarray) -> None:
        if not np.all(np.isfinite(u2)):
            raise ValueError("Normal.from_unconstrained: u must be finite.")

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return u2.copy()

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 1.0, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        return np.where(ok, 0.0, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 0.0, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        _ = require_f32_interior
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.normal(
                float(self.mu[j]),
                float(self.sigma[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "Normal",
                "mu": float(self.mu[j]),
                "sigma": float(self.sigma[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class TruncatedNormal(_PriorBase):
    """Independent Truncated Normal prior on ``[low, high]`` with logit bijection."""

    def __init__(
        self,
        mu,
        sigma,
        low,
        high,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.mu = np.array(mu, dtype=np.float64, copy=True).reshape(-1)
        self.sigma = np.array(sigma, dtype=np.float64, copy=True).reshape(-1)
        self.low = np.array(low, dtype=np.float64, copy=True).reshape(-1)
        self.high = np.array(high, dtype=np.float64, copy=True).reshape(-1)
        if not (self.mu.shape == self.sigma.shape == self.low.shape == self.high.shape) or self.mu.size == 0:
            raise ValueError("mu, sigma, low, high must be non-empty arrays with the same shape.")
        with np.errstate(over="ignore", invalid="ignore"):
            span_finite = bool(np.all(np.isfinite(self.high - self.low)))
        if (
            np.any(~np.isfinite(self.mu))
            or np.any(~np.isfinite(self.sigma))
            or np.any(self.sigma <= 0.0)
            or np.any(~np.isfinite(self.low))
            or np.any(~np.isfinite(self.high))
            or not span_finite
            or np.any(self.high <= self.low)
            or not np.all(np.nextafter(self.low, self.high) < self.high)
        ):
            raise ValueError(
                "TruncatedNormal requires finite mu, sigma > 0, and finite low < high with finite span and non-empty interior."
            )
        self.mu.setflags(write=False)
        self.sigma.setflags(write=False)
        self.low.setflags(write=False)
        self.high.setflags(write=False)
        self.dim = int(self.mu.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )
        self._alpha = (self.low - self.mu) / self.sigma
        self._beta = (self.high - self.mu) / self.sigma
        self._log_norm_z = np.array(
            [_log_norm_cdf_diff(float(self._alpha[j]), float(self._beta[j])) for j in range(self.dim)],
            dtype=np.float64,
        )
        self._alpha.setflags(write=False)
        self._beta.setflags(write=False)
        self._log_norm_z.setflags(write=False)

    def _moments(self) -> Tuple[np.ndarray, np.ndarray]:
        means = np.empty(self.dim, dtype=np.float64)
        stds = np.empty(self.dim, dtype=np.float64)
        for j in range(self.dim):
            means[j], stds[j] = _truncnorm_moments_1d(
                float(self.mu[j]),
                float(self.sigma[j]),
                float(self.low[j]),
                float(self.high[j]),
            )
        return means, stds

    @property
    def mean(self) -> np.ndarray:
        return self._moments()[0]

    @property
    def std(self) -> np.ndarray:
        return self._moments()[1]

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        if strict:
            return np.all((th2 > self.low) & (th2 < self.high) & np.isfinite(th2), axis=-1)
        return np.all((th2 >= self.low) & (th2 <= self.high) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        out = np.empty((n, self.dim), dtype=np.float64)
        for j in range(self.dim):
            out[:, j] = _sample_truncnorm_1d_numpy(
                float(self.mu[j]),
                float(self.sigma[j]),
                float(self.low[j]),
                float(self.high[j]),
                float(self._alpha[j]),
                float(self._beta[j]),
                n,
                rng,
            )
        return _clamp_strict_open(out, self.low, self.high)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=False)
        lp = np.zeros(th2.shape[0], dtype=np.float64)
        for j in range(self.dim):
            z = (th2[:, j] - self.mu[j]) / self.sigma[j]
            alpha_j = float(self._alpha[j])
            beta_j = float(self._beta[j])
            if alpha_j >= beta_j or math.isnan(alpha_j) or math.isnan(beta_j):
                lp += -math.log(float(self.high[j] - self.low[j]))
                continue
            log_z = float(self._log_norm_z[j])
            b_tail = -alpha_j if alpha_j > 0.0 else beta_j
            if b_tail >= -37.0 and math.isfinite(log_z):
                with np.errstate(over="ignore", invalid="ignore"):
                    log_pdf = -_HALF_LOG_2PI - 0.5 * z ** 2
                std_lp = -math.log(float(self.sigma[j])) + log_pdf - log_z
                bad = ~np.isfinite(log_pdf)
                if np.any(bad):
                    tail_lp = _truncnorm_far_tail_logpdf_1d(
                        z,
                        float(self.sigma[j]),
                        alpha_j,
                        beta_j,
                    )
                    lp += np.where(bad, tail_lp, std_lp)
                else:
                    lp += std_lp
            else:
                lp += _truncnorm_far_tail_logpdf_1d(
                    z,
                    float(self.sigma[j]),
                    alpha_j,
                    beta_j,
                )
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        val = -(th2 - self.mu) / (self.sigma ** 2)
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 < self.low) | (th2 > self.high) | ~np.isfinite(th2)):
            raise ValueError("TruncatedNormal.to_unconstrained: theta outside support [low, high].")
        return _clamp_strict_open(th2, self.low, self.high)

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        th_c = _clamp_strict_open(th2, self.low, self.high)
        return np.log(th_c - self.low) - np.log(self.high - th_c)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        s = special.expit(u2)
        return _clamp_strict_open(self.low + (self.high - self.low) * s, self.low, self.high)

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (self.high - self.low) / ((th2 - self.low) * (self.high - th2))
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        th_c = _clamp_strict_open(th2, self.low, self.high)
        val = np.sum(
            np.log(self.high - self.low)
            - np.log(th_c - self.low)
            - np.log(self.high - th_c),
            axis=-1,
        )
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / (th2 - self.low) + 1.0 / (self.high - th2)
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.truncated_normal(
                float(self.mu[j]),
                float(self.sigma[j]),
                float(self.low[j]),
                float(self.high[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
                require_f32_interior=bool(require_f32_interior),
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "TruncatedNormal",
                "mu": float(self.mu[j]),
                "sigma": float(self.sigma[j]),
                "low": float(self.low[j]),
                "high": float(self.high[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


def _flatten_marginals(marginals: Sequence[_PriorBase]) -> List[_PriorBase]:
    """Expand and clone any 1D, multi-D, or nested ProductPrior marginals into 1D priors."""
    flat: List[_PriorBase] = []
    for m in marginals:
        if isinstance(m, _PriorBase):
            for sd in m._to_spec_dicts():
                flat.append(_prior_1d_from_spec_dict(sd))
        else:
            raise TypeError(
                f"Expected a TVB inference prior instance, got {type(m).__name__}."
            )
    if not flat:
        raise ValueError("ProductPrior requires at least one marginal prior.")
    return flat


class ProductPrior(_PriorBase):
    """
    Independent product of heterogeneous 1D priors with mixed bijections and transforms.

    Samples, densities, ``SimulationBank.theta``, and ``PosteriorResult.samples``
    live in **prior-support space** ``theta``; use :meth:`apply_transform` or
    :meth:`apply_transform_batch` to map ``theta`` into physical simulator
    override values when a marginal configures ``transform`` as ``"exp"`` or
    ``"softplus"``.
    """

    def __init__(
        self,
        marginals: Sequence[_PriorBase],
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.marginals = _flatten_marginals(marginals)
        self.dim = len(self.marginals)
        if names is not None:
            self.names = _normalize_names(self.dim, names=names)
            for m, nm in zip(self.marginals, self.names):
                m.names = [nm]
        else:
            self.names = [m.names[0] for m in self.marginals]
        if transforms is not None:
            self.transforms = _normalize_transforms(self.dim, transforms=transforms)
            for m, tk in zip(self.marginals, self.transforms):
                m.transforms = [tk]
        else:
            self.transforms = [m.transforms[0] for m in self.marginals]

    @property
    def mean(self) -> np.ndarray:
        return np.array([float(m.mean[0]) for m in self.marginals], dtype=np.float64)

    @property
    def std(self) -> np.ndarray:
        return np.array([float(m.std[0]) for m in self.marginals], dtype=np.float64)

    @property
    def low(self) -> np.ndarray:
        vals = []
        for m in self.marginals:
            if hasattr(m, "low"):
                vals.append(float(m.low[0]))
            elif isinstance(m, (Gamma, LogNormal)):
                vals.append(0.0)
            else:
                vals.append(-np.inf)
        return np.array(vals, dtype=np.float64)

    @property
    def high(self) -> np.ndarray:
        vals = []
        for m in self.marginals:
            if hasattr(m, "high"):
                vals.append(float(m.high[0]))
            else:
                vals.append(np.inf)
        return np.array(vals, dtype=np.float64)

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        ok = np.ones(th2.shape[0], dtype=bool)
        for j, m in enumerate(self.marginals):
            ok &= m._in_support_2d_numpy(th2[:, j : j + 1], strict=strict)
        return ok

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        cols = [m._sample_numpy(n, rng) for m in self.marginals]
        return np.hstack(cols).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        lp = np.zeros(th2.shape[0], dtype=np.float64)
        for j, m in enumerate(self.marginals):
            lp += m._log_prob_2d_numpy(th2[:, j : j + 1])
        return lp

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [m._grad_log_prob_2d_numpy(th2[:, j : j + 1]) for j, m in enumerate(self.marginals)]
        )

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [m._prepare_to_unconstrained(th2[:, j : j + 1]) for j, m in enumerate(self.marginals)]
        )

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [m._to_unconstrained_2d_numpy(th2[:, j : j + 1]) for j, m in enumerate(self.marginals)]
        )

    def _validate_from_unconstrained(self, u2: np.ndarray) -> None:
        if np.all(np.isfinite(u2)):
            return
        for j, m in enumerate(self.marginals):
            m._validate_from_unconstrained(u2[:, j : j + 1])

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [m._from_unconstrained_2d_numpy(u2[:, j : j + 1]) for j, m in enumerate(self.marginals)]
        )

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [m._du_dtheta_2d_numpy(th2[:, j : j + 1]) for j, m in enumerate(self.marginals)]
        )

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        acc = np.zeros(th2.shape[0], dtype=np.float64)
        for j, m in enumerate(self.marginals):
            acc += m._log_abs_det_jacobian_2d_numpy(th2[:, j : j + 1])
        return acc

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [
                m._d_log_abs_det_jacobian_dtheta_2d_numpy(th2[:, j : j + 1])
                for j, m in enumerate(self.marginals)
            ]
        )

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        specs = []
        for j, m in enumerate(self.marginals):
            for sp in m._to_cpp_specs(require_f32_interior=bool(require_f32_interior)):
                sp.name = str(self.names[j])
                sp.transform_kind = tk_map[self.transforms[j]]
                specs.append(sp)
        return specs

    def _to_spec_dicts(self) -> List[dict]:
        out: List[dict] = []
        for j, m in enumerate(self.marginals):
            for sd in m._to_spec_dicts():
                d = dict(sd)
                d["name"] = str(self.names[j])
                d["transform"] = str(self.transforms[j])
                out.append(d)
        return out

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        details: Dict[str, Any] = {
            "dim": int(self.dim),
            "names": format_value(self.names),
        }
        non_id = [t for t in self.transforms if t != "identity"]
        if non_id:
            details["transforms"] = format_value(self.transforms)

        if self.dim <= 8:
            return VisualBlock(
                "parallel",
                list(self.marginals),
                title="ProductPrior",
                subtitles=f"dim={self.dim}",
                details=details,
                status="neutral",
                dash_wrapped=True,
            )

        rows = []
        for nm, m, tk in zip(self.names, self.marginals, self.transforms):
            p_parts = []
            for attr in ("low", "high", "mu", "sigma", "shape", "rate"):
                val = getattr(m, attr, None)
                if val is not None:
                    p_parts.append(f"{attr}={format_value(val)}")
            spark = prior_svg_thumbnail(m, show_bounds=False)
            rows.append((str(nm), type(m).__name__, ", ".join(p_parts), spark if spark is not None else "-", str(tk)))
        details["marginals"] = DetailTable(
            headers=("name", "distribution", "params", "density", "transform"),
            rows=tuple(rows),
        )
        return VisualBlock(
            "single",
            (),
            names="ProductPrior",
            subtitles=f"dim={self.dim} marginals",
            details=details,
            status="neutral",
            expanded="root",
        )


def _prior_1d_from_spec_dict(d: dict) -> _PriorBase:
    kind = d["kind"]
    name = d.get("name")
    transform = d.get("transform", "identity")
    if kind == "BoxUniform":
        return BoxUniform(
            [d["low"]],
            [d["high"]],
            names=[name] if name is not None else None,
            transforms=[transform],
        )
    if kind == "Gamma":
        return Gamma(d["shape"], d["rate"], name=name, transform=transform)
    if kind == "LogNormal":
        return LogNormal(d["mu"], d["sigma"], name=name, transform=transform)
    if kind == "Normal":
        return Normal(d["mu"], d["sigma"], name=name, transform=transform)
    if kind == "TruncatedNormal":
        return TruncatedNormal(
            d["mu"], d["sigma"], d["low"], d["high"], name=name, transform=transform
        )
    raise ValueError(f"Unknown 1D prior kind {kind!r} in prior specification.")


def prior_from_dict(data: dict) -> _PriorBase:
    """Reconstruct a prior instance from a dictionary produced by ``to_dict()``."""
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict for prior_from_dict, got {type(data).__name__}.")
    kind = data.get("kind", "ProductPrior")
    if kind == "ProductPrior":
        dims = data.get("dims")
        if not dims:
            raise ValueError("ProductPrior dict must contain non-empty 'dims'.")
        marginals = [_prior_1d_from_spec_dict(spec) for spec in dims]
        return ProductPrior(
            marginals,
            names=data.get("names"),
            transforms=data.get("transforms"),
        )
    return _prior_1d_from_spec_dict(data)
