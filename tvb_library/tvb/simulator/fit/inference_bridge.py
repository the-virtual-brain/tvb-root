# -*- coding: utf-8 -*-
"""Bridge between ``tvb.inference.priors`` and ``tvb.simulator.fit``.

Keeps ``tvb.inference`` completely decoupled from ``tvb.simulator.fit`` while
enabling zero-boilerplate reuse of SBI priors, transformed support spaces, and
posterior samples inside :class:`~tvb.simulator.fit.FitProblem`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .params import Bijector, FitParameter, Identity, Log, SigmoidBox, Softplus
from .priors import BasePrior, GaussianPrior


def _extract_1d_marginals(prior: Any) -> List[Any]:
    """Flatten a ``tvb.inference`` prior (scalar or ``ProductPrior``) into 1D marginals."""
    from tvb.inference.priors import _PriorBase, _prior_1d_from_spec_dict

    if not isinstance(prior, _PriorBase):
        raise TypeError(
            f"Expected a tvb.inference prior instance, got {type(prior).__name__}."
        )
    if prior.dim == 1 and not hasattr(prior, "marginals"):
        return [prior]
    return [_prior_1d_from_spec_dict(sd) for sd in prior._to_spec_dicts()]


def _invert_prior_transform_1d(tkind: str, phys: np.ndarray) -> np.ndarray:
    """Invert ``tvb.inference.priors`` forward transform (``theta_phys -> theta_prior``)."""
    arr = np.asarray(phys, dtype=np.float64)
    if tkind == "identity":
        return arr.copy()
    if tkind == "exp":
        if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("Cannot invert 'exp' prior transform for non-positive physical value.")
        return np.log(arr)
    if tkind == "softplus":
        if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("Cannot invert 'softplus' prior transform for non-positive physical value.")
        return np.where(
            arr > 30.0,
            arr + np.log1p(-np.exp(-arr)),
            np.log(np.expm1(np.minimum(arr, 30.0))),
        )
    raise ValueError(f"Unsupported prior transform {tkind!r}.")


@dataclass
class InferencePrior(BasePrior):
    """Exact physical-space negative log-density adapter for a 1D ``tvb.inference`` prior.

    Evaluates ``-log p(theta_phys)`` and ``d(-log p)/d(theta_phys)`` taking any
    non-identity ``transform`` (``"exp"`` or ``"softplus"``) into account via exact
    change-of-variables.
    """

    param: str
    marginal: Any
    weight: float = 1.0

    def __post_init__(self):
        from tvb.inference.priors import _PriorBase

        if not isinstance(self.marginal, _PriorBase) or int(getattr(self.marginal, "dim", 0)) != 1:
            raise ValueError(
                "InferencePrior.marginal must be a 1D tvb.inference prior instance; "
                "use coerce_fit_priors() or fit_params_from_prior() for ProductPrior / multi-D priors."
            )
        if not np.isfinite(self.weight) or float(self.weight) < 0.0:
            raise ValueError(f"InferencePrior.weight must be finite >= 0, got {self.weight!r}")
        self._cpp_spec = None
        self._cpp_spec_key = None
        self._get_active_cpp_spec()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_cpp_spec", None)
        state.pop("_cpp_spec_key", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cpp_spec = None
        self._cpp_spec_key = None

    def _get_active_cpp_spec(self):
        from tvb.inference.priors import _get_cpp_infer

        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            return None
        key = (
            id(cpp_inf),
            tuple(self.marginal.names),
            tuple(self.marginal.transforms),
        )
        if self._cpp_spec is None or self._cpp_spec_key != key:
            self._cpp_spec = self.marginal._to_cpp_specs(require_f32_interior=False)[0]
            self._cpp_spec_key = key
        return self._cpp_spec

    def nll_and_grad(
        self, theta_slice: np.ndarray, extra_aux: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        th = np.asarray(theta_slice, dtype=np.float64)
        flat = th.ravel()
        w = float(self.weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"InferencePrior.weight must be finite >= 0, got {self.weight!r}")
        if flat.size == 0:
            return 0.0, np.zeros(th.shape, dtype=np.float64), None

        spec = self._get_active_cpp_spec()
        if spec is not None:
            if flat.size == 1:
                nll_val, grad_val = spec.physical_nll_and_grad(float(flat[0]), w)
                if not (math.isfinite(nll_val) and math.isfinite(grad_val)):
                    return float("inf"), np.zeros(th.shape, dtype=np.float64), None
                return float(nll_val), np.full(th.shape, float(grad_val), dtype=np.float64), None
            total_nll = 0.0
            out_flat = np.empty(flat.size, dtype=np.float64)
            for idx, val in enumerate(flat):
                nll_i, grad_i = spec.physical_nll_and_grad(float(val), w)
                if not (math.isfinite(nll_i) and math.isfinite(grad_i)):
                    return float("inf"), np.zeros(th.shape, dtype=np.float64), None
                total_nll += float(nll_i)
                out_flat[idx] = float(grad_i)
            if not math.isfinite(total_nll):
                return float("inf"), np.zeros(th.shape, dtype=np.float64), None
            return float(total_nll), out_flat.reshape(th.shape), None

        if not np.all(np.isfinite(flat)):
            return float("inf"), np.zeros_like(th, dtype=np.float64), None

        tk = str(self.marginal.transforms[0])
        if tk == "identity":
            vartheta = flat
            log_jac_inv = np.zeros_like(flat)
            dv_dth = np.ones_like(flat)
            dlogjac_dth = np.zeros_like(flat)
        elif tk == "exp":
            if np.any(flat <= 0.0):
                return float("inf"), np.zeros_like(th, dtype=np.float64), None
            vartheta = np.log(flat)
            # -log |d(log theta)/d theta| = +log(theta)
            log_jac_inv = np.log(flat)
            dv_dth = 1.0 / flat
            dlogjac_dth = 1.0 / flat
        elif tk == "softplus":
            if np.any(flat <= 0.0):
                return float("inf"), np.zeros_like(th, dtype=np.float64), None
            # theta = log(1 + exp(v)) => v = log(exp(theta) - 1), dv/dtheta = 1 / (1 - exp(-theta))
            vartheta = np.where(
                flat > 30.0,
                flat + np.log1p(-np.exp(-flat)),
                np.log(np.expm1(np.minimum(flat, 30.0))),
            )
            e_neg = np.exp(-flat)
            one_minus = np.where(flat > 30.0, 1.0 - e_neg, -np.expm1(-flat))
            log_jac_inv = np.log(one_minus)
            dv_dth = 1.0 / one_minus
            dlogjac_dth = e_neg / one_minus
        else:
            raise ValueError(f"Unsupported prior transform {tk!r}.")

        v2 = vartheta.reshape(-1, 1)
        inside = np.asarray(self.marginal.in_support(v2, strict=True), dtype=bool).ravel()
        if not np.all(inside):
            return float("inf"), np.zeros_like(th, dtype=np.float64), None

        lp = np.asarray(self.marginal.log_prob(v2), dtype=np.float64).ravel()
        glp = np.asarray(self.marginal.grad_log_prob(v2), dtype=np.float64).ravel()
        if not (np.all(np.isfinite(lp)) and np.all(np.isfinite(glp))):
            return float("inf"), np.zeros_like(th, dtype=np.float64), None

        nll = float(np.sum(-lp + log_jac_inv))
        grad = (-glp * dv_dth + dlogjac_dth).reshape(th.shape)
        if not (np.isfinite(nll) and np.all(np.isfinite(grad))):
            return float("inf"), np.zeros_like(th, dtype=np.float64), None
        out_nll = w * nll
        out_grad = w * grad
        if not (np.isfinite(out_nll) and np.all(np.isfinite(out_grad))):
            return float("inf"), np.zeros_like(th, dtype=np.float64), None
        return out_nll, out_grad, None

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, format_value, prior_svg_thumbnail

        marg_name = type(self.marginal).__name__
        transforms = getattr(self.marginal, "transforms", None)
        details = {}
        spark = prior_svg_thumbnail(self, show_bounds=True)
        if spark is not None:
            details["density"] = spark
        details["param"] = self.param
        details["marginal"] = marg_name
        details["weight"] = format_value(self.weight)
        if transforms:
            details["transform"] = str(transforms[0])
        return VisualBlock(
            "single",
            (),
            names=f"InferencePrior({self.param})",
            subtitles=f"{marg_name}, w={format_value(self.weight)}",
            details=details,
            status="neutral",
        )


def coerce_fit_priors(priors: Sequence[Any]) -> List[BasePrior]:
    """Expand any ``tvb.inference`` priors in *priors* into :class:`BasePrior` entries.

    Note: identity ``Normal`` marginals are lowered to :class:`GaussianPrior`, which
    omits the additive normalizing constant ``log(sigma) + 0.5 * log(2 * pi)`` relative
    to ``-Normal.log_prob(x)`` while preserving identical gradients and MAP optima.
    """
    out: List[BasePrior] = []
    for pr in priors:
        if isinstance(pr, BasePrior):
            out.append(pr)
            continue
        from tvb.inference.priors import Normal, _PriorBase

        if isinstance(pr, _PriorBase):
            for m in _extract_1d_marginals(pr):
                pname = str(m.names[0])
                if isinstance(m, Normal) and str(m.transforms[0]) == "identity":
                    out.append(
                        GaussianPrior(
                            param=pname,
                            mean=float(m.mu[0]),
                            std=float(m.sigma[0]),
                        )
                    )
                else:
                    out.append(InferencePrior(param=pname, marginal=m))
            continue
        raise TypeError(
            f"Unsupported prior type {type(pr).__name__}; expected BasePrior or tvb.inference prior."
        )
    return out


def _marginal_phys_bounds_and_bijector(marginal: Any) -> Tuple[float, float, Bijector]:
    from tvb.inference.priors import Gamma, LogNormal

    tk = str(marginal.transforms[0])
    if isinstance(marginal, (Gamma, LogNormal)):
        lo_th, hi_th = 0.0, float("inf")
    else:
        lo_th = float(marginal.low[0]) if hasattr(marginal, "low") else float("-inf")
        hi_th = float(marginal.high[0]) if hasattr(marginal, "high") else float("inf")

    if tk == "identity":
        lo_p, hi_p = lo_th, hi_th
    elif tk == "exp":
        lo_p = math.exp(lo_th) if (math.isfinite(lo_th) and lo_th > -700.0) else 0.0
        hi_p = math.exp(hi_th) if (math.isfinite(hi_th) and hi_th < 700.0) else float("inf")
    elif tk == "softplus":
        if math.isfinite(lo_th):
            lo_p = float(marginal.apply_transform(np.array([lo_th], dtype=np.float64))[0])
            if not math.isfinite(lo_p):
                lo_p = 0.0
        else:
            lo_p = 0.0
        if math.isfinite(hi_th):
            hi_p = float(marginal.apply_transform(np.array([hi_th], dtype=np.float64))[0])
            if not math.isfinite(hi_p):
                hi_p = float("inf")
        else:
            hi_p = float("inf")
    else:
        raise ValueError(f"Unsupported prior transform {tk!r}.")

    if math.isfinite(lo_p) and math.isfinite(hi_p):
        return lo_p, hi_p, SigmoidBox(lo_p, hi_p)
    if math.isfinite(lo_p) and not math.isfinite(hi_p):
        if math.isclose(lo_p, 0.0, rel_tol=0.0, abs_tol=0.0) and (
            isinstance(marginal, (Gamma, LogNormal)) or tk == "exp"
        ):
            return lo_p, hi_p, Log()
        return lo_p, hi_p, Softplus(lo=lo_p)
    return lo_p, hi_p, Identity()


def fit_params_from_prior(
    prior: Any,
    *,
    initial: Union[str, Mapping[str, float]] = "mean",
    weight: float = 1.0,
) -> Tuple[List[FitParameter], List[BasePrior]]:
    """Build matched ``(fit_params, fit_priors)`` from a ``tvb.inference`` prior.

    Each marginal is mapped to a :class:`FitParameter` whose bijector matches the
    physical support (``SigmoidBox`` for bounded priors, ``Log``/``Softplus`` for
    positive/lower-bounded priors, ``Identity`` for unconstrained priors) and a
    matching :class:`BasePrior` (:class:`GaussianPrior` for identity ``Normal``,
    otherwise :class:`InferencePrior`).

    Note: identity ``Normal`` marginals are lowered to :class:`GaussianPrior`, which
    omits the additive normalizing constant ``log(sigma) + 0.5 * log(2 * pi)`` relative
    to ``-Normal.log_prob(x)`` while preserving identical gradients and MAP optima.
    """
    from tvb.inference.priors import Normal

    marginals = _extract_1d_marginals(prior)
    if not isinstance(initial, Mapping) and initial != "mean":
        raise ValueError(
            f"fit_params_from_prior(initial=...) expected 'mean' or a Mapping, got {initial!r}."
        )

    fit_params: List[FitParameter] = []
    fit_priors: List[BasePrior] = []
    w = float(weight)

    for m in marginals:
        pname = str(m.names[0])
        tk = str(m.transforms[0])
        lo_p, hi_p, bij = _marginal_phys_bounds_and_bijector(m)

        has_explicit = isinstance(initial, Mapping) and pname in initial
        if has_explicit:
            init_phys = float(initial[pname])
        else:
            mean_th = float(np.asarray(m.mean, dtype=np.float64).ravel()[0])
            init_phys = float(m.apply_transform(np.array([mean_th], dtype=np.float64))[0])
            if not math.isfinite(init_phys):
                # Fallback to deterministic prior draw when analytical transformed mean overflows.
                draw = float(np.asarray(m.sample(1, seed=0), dtype=np.float64).ravel()[0])
                init_phys = float(m.apply_transform(np.array([draw], dtype=np.float64))[0])

        if not math.isfinite(init_phys):
            raise ValueError(f"Non-finite initial value for {pname!r}: {init_phys!r}")

        # Validate explicit initial values against bijector support and only nudge
        # points sitting on (or within 1e-12 of) a boundary into the open interior.
        if isinstance(bij, SigmoidBox):
            if has_explicit and (init_phys < bij.lo or init_phys > bij.hi):
                raise ValueError(
                    f"Initial value {init_phys!r} for {pname!r} lies outside SigmoidBox bounds "
                    f"[{bij.lo}, {bij.hi}]."
                )
            span = float(bij.hi - bij.lo)
            edge_tol = 1e-12 * span
            if init_phys <= bij.lo + edge_tol or init_phys >= bij.hi - edge_tol:
                margin = 1e-3 * span
                init_phys = max(bij.lo + margin, min(bij.hi - margin, init_phys))
        elif isinstance(bij, Softplus):
            if has_explicit and init_phys < bij.lo:
                raise ValueError(
                    f"Initial value {init_phys!r} for {pname!r} is below Softplus lower bound {bij.lo}."
                )
            if init_phys <= bij.lo + 1e-12:
                init_phys = bij.lo + 1e-3
        elif isinstance(bij, Log):
            if has_explicit and init_phys < 0.0:
                raise ValueError(
                    f"Initial value {init_phys!r} for {pname!r} is negative under Log bijector."
                )
            if init_phys <= 1e-12:
                init_phys = 1e-3

        fit_params.append(FitParameter(path=pname, initial=init_phys, bijector=bij))

        if isinstance(m, Normal) and tk == "identity":
            fit_priors.append(
                GaussianPrior(
                    param=pname,
                    mean=float(m.mu[0]),
                    std=float(m.sigma[0]),
                    weight=w,
                )
            )
        else:
            fit_priors.append(InferencePrior(param=pname, marginal=m, weight=w))

    return fit_params, fit_priors
