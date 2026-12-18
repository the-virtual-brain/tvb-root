# -*- coding: utf-8 -*-
"""Parameter bijectors, unified path grammar, and ``ParamLayout``."""

from __future__ import annotations

import copy
import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from tvb.basic.repr_html import DetailTable, ReprHTMLMixin, VisualBlock, format_value
from ._ext import HAS_CPP, _cpp
from tvb.simulator.backend.cpp.ir_adapters import _BW_PARAM_DEFAULTS, _IR_CFUN_ATTR_TO_IDX
from tvb.simulator.backend.mosaic_common import _NAMED_PARAM_ALIASES
from tvb.simulator.backend.params_catalog import ParamsCatalog

_ir = _cpp.ir
_fit = _cpp.fit

_DERIVED_RECOMPUTE_MODELS = {
    "ReducedSetFitzHughNagumo": (1500, 1500),
    "ReducedSetHindmarshRose": (1500, 1500),
}

_CODIM3_ARC_NAMES = (
    "mu1_start",
    "mu2_start",
    "nu_start",
    "mu1_stop",
    "mu2_stop",
    "nu_stop",
)
_CODIM3_SLOWMOD_UNSUPPORTED = frozenset({
    "mu1_ainit",
    "mu2_ainit",
    "nu_ainit",
    "mu1_binit",
    "mu2_binit",
    "nu_binit",
    "mu1_aend",
    "mu2_aend",
    "nu_aend",
    "mu1_bend",
    "mu2_bend",
    "nu_bend",
})

_BW_FIELD_INDEX = {name: idx for idx, (name, _) in enumerate(_BW_PARAM_DEFAULTS)}

if HAS_CPP:
    _PROJECTION_MON_KINDS = frozenset({
        _ir.MonitorKind.Projection,
        _ir.MonitorKind.EEG,
        _ir.MonitorKind.MEG,
        _ir.MonitorKind.iEEG,
    })
    _BOLD_MON_KINDS = frozenset({
        _ir.MonitorKind.Bold,
        _ir.MonitorKind.BoldRegionROI,
    })
    _COUPLING_KIND_TO_NAME = {
        _ir.CouplingKind.Linear: "Linear",
        _ir.CouplingKind.Scaling: "Scaling",
        _ir.CouplingKind.Sigmoidal: "Sigmoidal",
        _ir.CouplingKind.Difference: "Difference",
        _ir.CouplingKind.Kuramoto: "Kuramoto",
        _ir.CouplingKind.HyperbolicTangent: "HyperbolicTangent",
        _ir.CouplingKind.SigmoidalJansenRit: "SigmoidalJansenRit",
        _ir.CouplingKind.SigmoidalJansenRitLegacy: "SigmoidalJansenRit",
        _ir.CouplingKind.PreSigmoidal: "PreSigmoidal",
        _ir.CouplingKind.PreSigmoidalMosaicDynamic: "PreSigmoidal",
        _ir.CouplingKind.PreSigmoidalClassicDynamic: "PreSigmoidal",
    }
else:
    _PROJECTION_MON_KINDS = frozenset()
    _BOLD_MON_KINDS = frozenset()
    _COUPLING_KIND_TO_NAME = {}


class Bijector:
    """Invertible smooth transform from unconstrained ``z`` to constrained ``theta``."""

    has_matrix_vjp: bool = False

    def to_cpp_spec(self, n: int) -> Optional[List[Any]]:
        return None

    def forward_only(self, z: np.ndarray) -> np.ndarray:
        return self.forward_and_jac(z)[0]

    def forward_and_jac(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def inverse(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError


    def vjp(self, theta: np.ndarray, grad_theta: np.ndarray) -> np.ndarray:
        """Pull back *grad_theta* to unconstrained *z* for non-diagonal bijectors."""
        raise NotImplementedError


@dataclass
class Identity(Bijector):
    def to_cpp_spec(self, n: int) -> List[Any]:
        return [_fit.BijectorSpec(_fit.BijectorKind.Identity) for _ in range(n)]

    def forward_and_jac(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        zf = np.ascontiguousarray(z, dtype=np.float64)
        return zf.copy(), np.ones_like(zf)

    def inverse(self, theta: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(theta, dtype=np.float64).copy()


@dataclass
class Log(Bijector):
    eps: float = 1e-12

    def to_cpp_spec(self, n: int) -> List[Any]:
        return [_fit.BijectorSpec(_fit.BijectorKind.Log) for _ in range(n)]

    def forward_and_jac(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        zf = np.asarray(z, dtype=np.float64)
        in_range = (zf >= -80.0) & (zf <= 80.0)
        zc = np.clip(zf, -80.0, 80.0)
        ez = np.exp(zc)
        return ez, np.where(in_range, ez, 0.0)

    def inverse(self, theta: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(np.asarray(theta, dtype=np.float64), self.eps))


@dataclass
class Softplus(Bijector):
    lo: float = 0.0
    eps: float = 1e-8

    def to_cpp_spec(self, n: int) -> List[Any]:
        return [_fit.BijectorSpec(_fit.BijectorKind.Softplus, float(self.lo)) for _ in range(n)]

    def forward_and_jac(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        zf = np.asarray(z, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore"):
            theta = self.lo + np.where(zf > 30.0, zf, np.log1p(np.exp(zf)))
            jac = np.where(zf >= 0.0, 1.0 / (1.0 + np.exp(-zf)), np.exp(zf) / (1.0 + np.exp(zf)))
        return theta, jac

    def inverse(self, theta: np.ndarray) -> np.ndarray:
        y = np.maximum(np.asarray(theta, dtype=np.float64) - self.lo, self.eps)
        return np.where(y > 30.0, y, np.log(np.expm1(y)))


@dataclass
class SigmoidBox(Bijector):
    lo: float
    hi: float
    eps: float = 1e-7

    def __post_init__(self):
        if not (np.isfinite(self.lo) and np.isfinite(self.hi) and self.hi > self.lo):
            raise ValueError(f"SigmoidBox requires finite hi > lo, got ({self.lo}, {self.hi})")

    def to_cpp_spec(self, n: int) -> List[Any]:
        return [
            _fit.BijectorSpec(_fit.BijectorKind.SigmoidBox, float(self.lo), float(self.hi))
            for _ in range(n)
        ]

    def forward_and_jac(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        zf = np.asarray(z, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore"):
            s = np.where(zf >= 0.0, 1.0 / (1.0 + np.exp(-zf)), np.exp(zf) / (1.0 + np.exp(zf)))
        span = float(self.hi - self.lo)
        return self.lo + span * s, span * s * (1.0 - s)

    def inverse(self, theta: np.ndarray) -> np.ndarray:
        span = float(self.hi - self.lo)
        u = np.clip((np.asarray(theta, dtype=np.float64) - self.lo) / span, self.eps, 1.0 - self.eps)
        return np.log(u / (1.0 - u))


@dataclass
class SoftplusSigma(Bijector):
    lo: float = 0.0
    scale: float = 1.0

    def __post_init__(self):
        if not (np.isfinite(self.lo) and np.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(f"SoftplusSigma requires finite lo and scale > 0, got ({self.lo}, {self.scale})")

    def to_cpp_spec(self, n: int) -> List[Any]:
        return [
            _fit.BijectorSpec(_fit.BijectorKind.SoftplusSigma, float(self.lo), 1.0, float(self.scale))
            for _ in range(n)
        ]

    def forward_and_jac(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        zf = np.asarray(z, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore"):
            sp = np.where(zf > 30.0, zf, np.log1p(np.exp(zf)))
            sig = np.where(zf >= 0.0, 1.0 / (1.0 + np.exp(-zf)), np.exp(zf) / (1.0 + np.exp(zf)))
        return self.lo + self.scale * sp, self.scale * sig

    def inverse(self, theta: np.ndarray) -> np.ndarray:
        y = np.maximum((np.asarray(theta, dtype=np.float64) - self.lo) / self.scale, 1e-8)
        return np.where(y > 30.0, y, np.log(np.expm1(y)))


@dataclass
class Simplex(Bijector):
    """Softmax simplex bijector mapping ``z in R^K -> theta in Delta^{K-1}``."""

    eps: float = 1e-12
    has_matrix_vjp: bool = True

    def to_cpp_spec(self, n: int) -> Optional[List[Any]]:
        return None

    def forward_only(self, z: np.ndarray) -> np.ndarray:
        zf = np.asarray(z, dtype=np.float64).ravel()
        if zf.size < 2:
            raise ValueError(f"Simplex requires K >= 2 dimensions, got {zf.size}")
        zs = zf - np.max(zf)
        ez = np.exp(np.clip(zs, -500.0, 0.0))
        return ez / np.sum(ez)

    def forward_and_jac(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        theta = self.forward_only(z)
        jac = np.diag(theta) - np.outer(theta, theta)
        return theta, jac

    def vjp(self, theta: np.ndarray, grad_theta: np.ndarray) -> np.ndarray:
        p = np.asarray(theta, dtype=np.float64).ravel()
        g = np.asarray(grad_theta, dtype=np.float64).ravel()
        return p * (g - float(np.dot(p, g)))

    def inverse(self, theta: np.ndarray) -> np.ndarray:
        p = np.asarray(theta, dtype=np.float64).ravel()
        if p.size < 2:
            raise ValueError(f"Simplex requires K >= 2 dimensions, got {p.size}")
        if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.sum(p) <= 0.0:
            raise ValueError("Simplex.inverse requires finite non-negative weights with positive sum")
        p_reg = np.maximum(p, self.eps)
        p_reg = p_reg / np.sum(p_reg)
        lz = np.log(p_reg)
        return lz - np.mean(lz)


_CODIM3_ARC_INDEX = {name: idx for idx, name in enumerate(_CODIM3_ARC_NAMES)}
_CODIM3_ARC_DEFAULTS = np.array(
    [-0.02285, 0.3448, 0.2014, -0.07465, 0.3351, 0.2053], dtype=np.float64
)


def _coerce_theta_with_bijector(
    path: str,
    bij: Bijector,
    theta_vals: np.ndarray,
    *,
    has_explicit: bool,
) -> np.ndarray:
    """Validate bounds and nudge boundary points slightly into bijector interior."""
    init_theta = np.asarray(theta_vals, dtype=np.float64).ravel().copy()
    if not np.all(np.isfinite(init_theta)):
        raise ValueError(f"Non-finite initial value for {path!r}")
    if isinstance(bij, SigmoidBox):
        if has_explicit and (np.any(init_theta < bij.lo) or np.any(init_theta > bij.hi)):
            raise ValueError(
                f"Initial value for {path!r} lies strictly outside SigmoidBox bounds "
                f"[{bij.lo}, {bij.hi}]"
            )
        margin = 1e-3 * float(bij.hi - bij.lo)
        lo_i, hi_i = bij.lo + margin, bij.hi - margin
        at_edge = (init_theta <= bij.lo + 1e-12) | (init_theta >= bij.hi - 1e-12)
        if np.any(at_edge):
            warnings.warn(
                f"Initial value for {path!r} sits on SigmoidBox boundary; "
                "nudging inward into the interior to preserve non-zero gradient.",
                UserWarning,
                stacklevel=3,
            )
            init_theta = np.clip(init_theta, lo_i, hi_i)
    elif isinstance(bij, (Softplus, SoftplusSigma)):
        if has_explicit and np.any(init_theta < bij.lo):
            raise ValueError(
                f"Initial value for {path!r} is below Softplus lower bound {bij.lo}"
            )
        scale = float(bij.scale) if isinstance(bij, SoftplusSigma) else 1.0
        floor = bij.lo + 1e-3 * scale
        if np.any(init_theta <= bij.lo + 1e-12):
            warnings.warn(
                f"Initial value for {path!r} sits at Softplus lower bound {bij.lo}; "
                "nudging above bound to preserve non-zero gradient.",
                UserWarning,
                stacklevel=3,
            )
            init_theta = np.maximum(init_theta, floor)
    elif isinstance(bij, Log):
        if has_explicit and np.any(init_theta < 0.0):
            raise ValueError(
                f"Initial value for {path!r} is negative under Log bijector"
            )
        if np.any(init_theta <= 1e-12):
            warnings.warn(
                f"Initial value for {path!r} is <= 0 under Log bijector; "
                "nudging to 1e-3 to preserve positive support.",
                UserWarning,
                stacklevel=3,
            )
            init_theta = np.maximum(init_theta, 1e-3)
    elif isinstance(bij, Simplex):
        if init_theta.size < 2:
            raise ValueError(
                f"Simplex parameter {path!r} requires at least 2 entries, got {init_theta.size}"
            )
        th_sum = float(np.sum(init_theta))
        if has_explicit and (
            np.any(init_theta < 0.0) or not np.isfinite(th_sum) or th_sum <= 0.0 or abs(th_sum - 1.0) > 1e-3
        ):
            raise ValueError(
                f"Initial value for {path!r} must lie on the unit simplex "
                "(non-negative entries summing to 1)"
            )
        if np.any(init_theta <= 1e-12) or not np.isfinite(th_sum) or abs(th_sum - 1.0) > 1e-9:
            if np.any(init_theta <= 1e-12):
                warnings.warn(
                    f"Initial value for {path!r} sits on Simplex boundary; "
                    "nudging inward into the interior and renormalizing.",
                    UserWarning,
                    stacklevel=3,
                )
            init_theta = np.maximum(init_theta, 1e-6)
            init_theta = init_theta / np.sum(init_theta)
    return init_theta


def _clamp_theta_for_bijector(
    bij: Bijector, th_vals: np.ndarray
) -> Tuple[np.ndarray, bool]:
    """Clamp *th_vals* into the interior of *bij* bounds, returning ``(clamped, was_clamped)``."""
    th_use = np.asarray(th_vals, dtype=np.float64).copy()
    was_clamped = False
    if isinstance(bij, SigmoidBox):
        span = float(bij.hi - bij.lo)
        margin = 1e-3 * span
        lo_i, hi_i = bij.lo + margin, bij.hi - margin
        if np.any(th_use < bij.lo) or np.any(th_use > bij.hi):
            was_clamped = True
        if np.any((th_use <= bij.lo + 1e-12) | (th_use >= bij.hi - 1e-12)):
            th_use = np.clip(th_use, lo_i, hi_i)
    elif isinstance(bij, (Softplus, SoftplusSigma)):
        scale = float(bij.scale) if isinstance(bij, SoftplusSigma) else 1.0
        floor = bij.lo + 1e-3 * scale
        if np.any(th_use < bij.lo):
            was_clamped = True
        if np.any(th_use <= bij.lo + 1e-12):
            th_use = np.maximum(th_use, floor)
    elif isinstance(bij, Log):
        if np.any(th_use < 0.0):
            was_clamped = True
        if np.any(th_use <= 1e-12):
            th_use = np.maximum(th_use, 1e-3)
    elif isinstance(bij, Simplex):
        if th_use.size < 2:
            raise ValueError(f"Simplex requires at least 2 entries, got {th_use.size}")
        th_sum = float(np.sum(th_use))
        if np.any(th_use < 0.0) or not np.isfinite(th_sum) or th_sum <= 0.0 or abs(th_sum - 1.0) > 1e-3:
            was_clamped = True
        if np.any(th_use <= 1e-12) or not np.isfinite(th_sum) or abs(th_sum - 1.0) > 1e-9:
            th_use = np.maximum(th_use, 1e-6)
            th_use = th_use / np.sum(th_use)
    return th_use, was_clamped


def _lower_classic_sim_compat(
    sim: Any,
    *,
    monitors: Optional[Sequence[Any]] = None,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Any,
    coupling_schedule: Any,
    rng_mode: str = "numpy",
) -> Tuple[Any, List[Any], int]:
    """Lower classic Simulator honoring optional ``monitors=`` without permanently mutating ``sim``."""
    from tvb.simulator import monitors as tvb_mon
    from tvb.simulator.backend.cpp.ir_adapters import _lower_monitor, lower_classic_simulator

    if getattr(sim, "current_state", None) is None or getattr(sim, "history", None) is None:
        sim.configure()
    if monitors is None:
        return lower_classic_simulator(
            sim,
            simulation_length=simulation_length,
            n_steps=n_steps,
            profile=profile,
            coupling_schedule=coupling_schedule,
            rng_mode=rng_mode,
        )

    prepared_mons: List[Any] = []
    has_ir_spec = False
    for m in monitors:
        if isinstance(m, _ir.MonitorSpec):
            has_ir_spec = True
            prepared_mons.append(m)
            continue
        if isinstance(m, tvb_mon.BalloonWindkessel):
            prepared_mons.append(m)
            continue
        mc = copy.copy(m)
        if getattr(mc, "dt", None) is None or (
            isinstance(mc, tvb_mon.Projection)
            and not getattr(mc, "_gain_configuration_done", False)
        ):
            if hasattr(mc, "configure"):
                mc.configure()
            if hasattr(mc, "config_for_sim"):
                mc.config_for_sim(sim)
        prepared_mons.append(mc)

    orig_monitors = sim.monitors
    try:
        if not has_ir_spec:
            sim.monitors = prepared_mons
            return lower_classic_simulator(
                sim,
                simulation_length=simulation_length,
                n_steps=n_steps,
                profile=profile,
                coupling_schedule=coupling_schedule,
                rng_mode=rng_mode,
            )
        sim.monitors = []
        net_spec, _, resolved_steps = lower_classic_simulator(
            sim,
            simulation_length=simulation_length,
            n_steps=n_steps,
            profile=profile,
            coupling_schedule=coupling_schedule,
            rng_mode=rng_mode,
        )
        n_nodes = int(net_spec.subnets[0].n_nodes)
        dt = float(sim.integrator.dt)
        mon_specs = [
            _lower_monitor(
                mon,
                profile=profile,
                scope=_ir.MonitorScope.Global,
                subnet_idx=0,
                mode_reduction=_ir.ModeReduction.Preserve,
                sim=sim,
                dt_fallback=dt,
                rng_mode=rng_mode,
                total_global_nodes=n_nodes,
            )
            for mon in prepared_mons
        ]
        return net_spec, mon_specs, resolved_steps
    finally:
        sim.monitors = orig_monitors


def _resolve_cv_min(fp: "FitParameter", cv0: float, default_cv_min: float) -> float:
    """Determine minimum conduction speed bound for delay buffer sizing."""
    if fp.cv_min is not None:
        return float(fp.cv_min)
    if fp.bounds is not None and fp.bounds[0] > 0:
        return float(fp.bounds[0])
    if isinstance(fp.bijector, (SigmoidBox, Softplus, SoftplusSigma)) and fp.bijector.lo > 0:
        return float(fp.bijector.lo)
    cv_ref = cv0
    if fp.initial is not None:
        init_arr = np.asarray(fp.initial, dtype=np.float64).ravel()
        if init_arr.size > 0 and float(init_arr[0]) > 0:
            cv_ref = float(init_arr[0])
    return float(min(default_cv_min, 0.25 * min(cv0, cv_ref)))


def _sanitize_gain_base(ms: Any, compiled_plan: Optional[Any], mi: int) -> np.ndarray:
    n_sens = int(ms.n_sensors)
    if compiled_plan is not None and hasattr(compiled_plan.monitors[mi], "gain"):
        return (
            np.asarray(compiled_plan.monitors[mi].gain, dtype=np.float64)
            .reshape(n_sens, -1)
            .copy()
        )
    g = np.asarray(ms.gain, dtype=np.float64).reshape(n_sens, -1).copy()
    g = np.where(np.isfinite(g), g, 0.0)
    usable = np.asarray(ms.usable_sensors, dtype=np.uint8).ravel()
    if usable.size == n_sens:
        g[usable == 0, :] = 0.0
    return g


@dataclass
class FitParameter(ReprHTMLMixin):
    """Specification of a single differentiable parameter or block in ``FitProblem``.

    Supported paths:
      - ``"<subnet>.<model_param>"`` (uniform over nodes) or ``"<subnet>.<model_param>[node]"`` / ``"[:]"``
      - ``"<proj>.scale"``, ``"<proj>.cv"``, ``"<proj>.lengths"``, ``"<proj>.weights"``, ``"<proj>.<cfun_attr>"``
      - ``"<subnet>.stim.<idx>.scale"``, ``"<subnet>.stim.scale"`` (and ``"stimulus.scale"`` on 1-subnet nets)
      - ``"x0"`` or ``"x0.<subnet>"``
      - ``"mon.<idx>.gain"``, ``"mon.<idx>.hrf"``, ``"mon.<idx>.bw"``, ``"mon.<idx>.bw.<field>"``
        or ``"<recorder>.gain"``, ``"<recorder>.hrf"``, ``"<recorder>.bw"``, ``"<recorder>.bw.<field>"``
      - Classic & sweep aliases: ``"model.<param>"``, ``"coupling.<attr>"``, ``"conduction_speed"``,
        ``"cv"``, ``"coupling_scale"``, ``"coupling_a"``, ``"coupling_b"``, ``"scale"``, ``"sigma"``, ``"midpoint"``
    """

    path: str
    initial: Optional[Union[float, np.ndarray]] = None
    bounds: Optional[Tuple[float, float]] = None
    positive: bool = False
    bijector: Optional[Bijector] = None
    weight_mode: str = "additive"  # 'additive' (W0 + delta), 'multiplicative'/'log_scale' (W0 * exp(delta)), 'direct'
    cv_min: Optional[float] = None
    per_node: bool = False

    def __post_init__(self):
        if self.weight_mode == "log_scale":
            self.weight_mode = "multiplicative"

    def resolve_bijector(self) -> Bijector:
        if self.bijector is not None:
            return self.bijector
        if self.bounds is not None:
            return SigmoidBox(float(self.bounds[0]), float(self.bounds[1]))
        if self.positive:
            return Softplus()
        return Identity()

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        try:
            bij = self.resolve_bijector()
            bij_name = type(bij).__name__
        except Exception:
            bij_name = "InvalidBounds"
        sub_parts = [bij_name]
        if self.bounds is not None and len(self.bounds) == 2:
            sub_parts.append(f"[{format_value(self.bounds[0])}, {format_value(self.bounds[1])}]")
        if self.per_node:
            sub_parts.append("per_node")

        details: Dict[str, Any] = {
            "path": self.path,
            "bijector": bij_name,
        }
        if self.bounds is not None:
            if len(self.bounds) == 2:
                details["bounds"] = f"[{format_value(self.bounds[0])}, {format_value(self.bounds[1])}]"
            else:
                details["bounds"] = format_value(self.bounds)
        if self.positive:
            details["positive"] = True
        if self.per_node:
            details["per_node"] = True
        if self.weight_mode != "additive":
            details["weight_mode"] = self.weight_mode
        if self.cv_min is not None:
            details["cv_min"] = format_value(self.cv_min)
        if self.initial is not None:
            details["initial"] = format_value(self.initial)

        return VisualBlock(
            "single",
            (),
            names=f"FitParameter({self.path})",
            subtitles=", ".join(sub_parts),
            details=details,
            status="neutral",
        )


@dataclass
class _ResolvedSlot:
    spec: FitParameter
    kind: str  # subnet_param | codim3_arc | proj_scale | proj_cv | proj_lengths | proj_weights | coupling_param | x0 | mon_gain | mon_hrf | mon_bw_vec | mon_bw_field | horseshoe_aux
    index: int  # subnet idx / proj idx / mon idx
    sub_idx: int = -1  # param_idx, codim3 arc idx, or bw_field_idx
    node_idx: int = -1  # -1 uniform, >=0 single node, -2 per-node all
    shape: Tuple[int, ...] = ()
    z_start: int = 0
    z_stop: int = 0
    bijector: Bijector = field(default_factory=Identity)
    base_values: Optional[np.ndarray] = None  # W0 for weights or base x0/bw/hrf/gain/codim3
    proj_indices: Tuple[int, ...] = ()


class ParamLayout(ReprHTMLMixin):
    """Resolves unified parameter paths against ``(NetworkSpec, MonitorSpec list)``."""

    def __init__(
        self,
        net_spec: Any,
        mon_specs: Sequence[Any],
        fit_params: Sequence[FitParameter],
        *,
        base_x0: Optional[Sequence[np.ndarray]] = None,
        priors: Sequence[Any] = (),
        recorder_names: Optional[Dict[str, int]] = None,
        proj_aliases: Optional[Dict[str, int]] = None,
        default_cv_min: float = 0.05,
        subnet_model_meta: Optional[Dict[int, Dict[str, Any]]] = None,
        compiled_plan: Optional[Any] = None,
    ):
        self.net_spec = net_spec
        self.mon_specs = list(mon_specs)
        self.base_x0 = (
            [np.ascontiguousarray(x, dtype=np.float32) for x in base_x0]
            if base_x0 is not None
            else None
        )
        self.recorder_names = dict(recorder_names or {})
        self.proj_aliases = dict(proj_aliases or {})
        self.subnet_model_meta = dict(subnet_model_meta or {})
        self.compiled_plan = compiled_plan
        self.slots: List[_ResolvedSlot] = []
        self.slot_by_path: Dict[str, _ResolvedSlot] = {}
        self.derived_recompute: List[_ir.DerivedRecomputeSpec] = []
        self._codim3_base_arcs: Dict[int, np.ndarray] = {}
        self._codim3_slots_by_subnet: Dict[int, List[_ResolvedSlot]] = {}
        self.has_horseshoe_aux = False

        subnet_by_name = {sn.name: si for si, sn in enumerate(self.net_spec.subnets)}
        proj_by_name = {pr.name: pi for pi, pr in enumerate(self.net_spec.projections)}
        if proj_aliases:
            for ak, pi in proj_aliases.items():
                proj_by_name.setdefault(ak, int(pi))

        derived_needed: Dict[int, bool] = {}
        seen_subnet_param: Dict[Tuple[int, int], List[Tuple[int, str]]] = {}
        seen_bw_mon: Dict[int, List[Tuple[int, str]]] = {}
        seen_targets: Dict[Tuple[Any, ...], str] = {}
        raw_fp_paths = [str(fp.path) for fp in fit_params]
        if "cv" in raw_fp_paths and "conduction_speed" in raw_fp_paths:
            raise ValueError(
                "Cannot fit both 'cv' and 'conduction_speed' simultaneously."
            )
        explicit_cv_pis: Set[int] = set()
        for fp_pre, rpath_pre in zip(fit_params, raw_fp_paths):
            if rpath_pre in ("cv", "conduction_speed"):
                continue
            try:
                sl_pre = self._resolve_single(
                    fp_pre,
                    rpath_pre,
                    subnet_by_name,
                    proj_by_name,
                    default_cv_min=default_cv_min,
                    mutate_net_spec=False,
                )
                if sl_pre.kind == "proj_cv":
                    explicit_cv_pis.update(sl_pre.proj_indices or (sl_pre.index,))
            except ValueError:
                pass
        cursor = 0

        for fp in fit_params:
            path = str(fp.path)
            if path in self.slot_by_path:
                raise ValueError(f"Duplicate FitParameter path {path!r}")

            slot = self._resolve_single(
                fp,
                path,
                subnet_by_name,
                proj_by_name,
                default_cv_min=default_cv_min,
                explicit_cv_pis=explicit_cv_pis,
                has_explicit_cv_override=bool(explicit_cv_pis) or any(
                    rp in ("cv", "conduction_speed") for rp in raw_fp_paths
                ),
            )

            # Check canonical overlap across aliases/blocks
            if slot.kind == "subnet_param":
                sp_key = (slot.index, slot.sub_idx)
                existing_nodes = seen_subnet_param.setdefault(sp_key, [])
                if slot.node_idx in (-1, -2):
                    if existing_nodes:
                        raise ValueError(
                            f"Overlapping FitParameter {path!r} collides with {existing_nodes[0][1]!r}"
                        )
                else:
                    for ex_n, ex_p in existing_nodes:
                        if ex_n in (-1, -2, slot.node_idx):
                            raise ValueError(
                                f"Overlapping FitParameter {path!r} collides with {ex_p!r}"
                            )
                existing_nodes.append((slot.node_idx, path))
            elif slot.kind in ("mon_bw_vec", "mon_bw_field"):
                bw_entries = seen_bw_mon.setdefault(slot.index, [])
                cur_sub = -1 if slot.kind == "mon_bw_vec" else slot.sub_idx
                for ex_sub, ex_p in bw_entries:
                    if cur_sub == -1 or ex_sub == -1 or cur_sub == ex_sub:
                        raise ValueError(
                            f"Overlapping FitParameter {path!r} collides with {ex_p!r}"
                        )
                bw_entries.append((cur_sub, path))
            elif slot.kind == "proj_cv":
                for pi_cv in (slot.proj_indices or (slot.index,)):
                    t_key = ("proj_cv", pi_cv, -1)
                    if t_key in seen_targets:
                        raise ValueError(
                            f"Overlapping FitParameter {path!r} collides with {seen_targets[t_key]!r}"
                        )
                    seen_targets[t_key] = path
            else:
                t_key = (slot.kind, slot.index, slot.sub_idx)
                if t_key in seen_targets:
                    raise ValueError(
                        f"Overlapping FitParameter {path!r} collides with {seen_targets[t_key]!r}"
                    )
                seen_targets[t_key] = path

            dim = int(np.prod(slot.shape)) if slot.shape else 1
            slot.z_start = cursor
            slot.z_stop = cursor + dim
            cursor += dim
            slot.bijector = fp.resolve_bijector()
            self.slots.append(slot)
            self.slot_by_path[path] = slot
            if slot.kind == "subnet_param":
                derived_needed[slot.index] = True
            elif slot.kind == "codim3_arc":
                derived_needed[slot.index] = True
                if slot.index not in self._codim3_base_arcs:
                    meta = self.subnet_model_meta.get(slot.index, {})
                    self._codim3_base_arcs[slot.index] = np.asarray(
                        meta.get("codim3_arc", _CODIM3_ARC_DEFAULTS), dtype=np.float64
                    ).copy()
                self._codim3_slots_by_subnet.setdefault(slot.index, []).append(slot)

        # Attach joint RegularizedHorseshoePrior auxiliary state blocks (log_lambda, log_tau, log_c)
        self.horseshoe_aux_specs: List[Tuple[str, Any, _ResolvedSlot]] = []
        seen_hs_aux: Set[str] = set()
        for pr_obj in priors:
            if not hasattr(pr_obj, "param"):
                raise ValueError(f"Prior {pr_obj!r} missing required .param attribute")
            tgt_slot = self.find_slot(pr_obj.param)
            if tgt_slot is None:
                raise ValueError(
                    f"Prior target param {pr_obj.param!r} not found in FitProblem params"
                )
            t_dim = tgt_slot.z_stop - tgt_slot.z_start
            if hasattr(pr_obj, "laplacian"):
                sh = pr_obj.laplacian.shape
                if sh != (t_dim, t_dim):
                    raise ValueError(
                        f"GraphLaplacianPrior({pr_obj.param!r}) laplacian shape {sh} != ({t_dim}, {t_dim})"
                    )
            if hasattr(pr_obj, "mean") and hasattr(pr_obj, "std"):
                for attr_n in ("mean", "std"):
                    sz = int(np.asarray(getattr(pr_obj, attr_n)).size)
                    if sz not in (1, t_dim):
                        raise ValueError(
                            f"GaussianPrior({pr_obj.param!r}).{attr_n} length {sz} != target size {t_dim}"
                        )
            if hasattr(pr_obj, "loc") and hasattr(pr_obj, "scale"):
                for attr_n in ("loc", "scale"):
                    sz = int(np.asarray(getattr(pr_obj, attr_n)).size)
                    if sz not in (1, t_dim):
                        raise ValueError(
                            f"LaplacePrior({pr_obj.param!r}).{attr_n} length {sz} != target size {t_dim}"
                        )
            if getattr(pr_obj, "mode", None) == "joint" and hasattr(pr_obj, "aux_dim"):
                a_dim = int(pr_obj.aux_dim(t_dim))
                aux_path = f"__hs_aux__.{tgt_slot.spec.path}"
                if aux_path in seen_hs_aux or aux_path in self.slot_by_path:
                    raise ValueError(
                        f"Duplicate RegularizedHorseshoePrior on param {pr_obj.param!r}"
                    )
                seen_hs_aux.add(aux_path)
                aux_slot = _ResolvedSlot(
                    spec=FitParameter(path=aux_path),
                    kind="horseshoe_aux",
                    index=tgt_slot.index,
                    shape=(a_dim,),
                    z_start=cursor,
                    z_stop=cursor + a_dim,
                    bijector=Identity(),
                    base_values=pr_obj.init_aux(t_dim),
                )
                cursor += a_dim
                self.slots.append(aux_slot)
                self.slot_by_path[aux_slot.spec.path] = aux_slot
                self.horseshoe_aux_specs.append((pr_obj.param, pr_obj, aux_slot))
                self.has_horseshoe_aux = True

        # Reject simultaneous EpileptorCodim3 great-arc and E0..F2 derived polynomial fitting
        if self._codim3_slots_by_subnet:
            _codim3_poly = frozenset({"E0", "E1", "E2", "F0", "F1", "F2"})
            for si_c3 in self._codim3_slots_by_subnet:
                sn_c3 = self.net_spec.subnets[si_c3]
                minfo_c3 = (
                    _ir.find_model_by_id(sn_c3.model_id)
                    if sn_c3.model_id >= 0
                    else _ir.find_model_by_name(sn_c3.model_name)
                )
                if minfo_c3 is None:
                    continue
                pnames_c3 = list(minfo_c3.parm_names)
                for sl_c3 in self.slots:
                    if sl_c3.kind == "subnet_param" and sl_c3.index == si_c3:
                        pname_c3 = pnames_c3[sl_c3.sub_idx]
                        if pname_c3 in _codim3_poly:
                            raise ValueError(
                                f"Cannot simultaneously fit EpileptorCodim3 great-arc parameters "
                                f"and derived polynomial parameter {pname_c3!r} on subnet {sn_c3.name!r}."
                            )

        # Post-slot pass for proj_lengths min_horizon so any proj_cv cv_min is already applied
        for sl_len in self.slots:
            if sl_len.kind != "proj_lengths":
                continue
            pr_l = self.net_spec.projections[sl_len.index]
            l0 = np.asarray(pr_l.lengths, dtype=np.float64)
            fp_l = sl_len.spec
            max_len = float(np.max(np.abs(l0)))
            if fp_l.initial is not None:
                max_len = max(max_len, float(np.max(np.abs(fp_l.initial))))
            if fp_l.bounds is not None:
                max_len = max(max_len, float(abs(fp_l.bounds[1])), float(abs(fp_l.bounds[0])))
            else:
                max_len = max(max_len * 2.0, max_len + 20.0)
            cv_eff = float(pr_l.cv_min) if float(getattr(pr_l, "cv_min", 0.0)) > 0.0 else float(pr_l.cv)
            if cv_eff <= 0.0:
                raise ValueError(
                    f"Projection {pr_l.name!r} requires positive cv (or fit {pr_l.name}.cv with positive lower bound) to fit lengths"
                )
            src_sn = self.net_spec.subnets[pr_l.src_subnet]
            req_h = int(math.ceil(max_len / (cv_eff * float(src_sn.dt)))) + 5
            subnets_list = list(self.net_spec.subnets)
            sn_mut = subnets_list[pr_l.src_subnet]
            sn_mut.min_horizon = max(int(sn_mut.min_horizon), req_h)
            subnets_list[pr_l.src_subnet] = sn_mut
            self.net_spec.subnets = subnets_list

        self.dim = cursor
        self._cpp_specs: List[Any] = []
        self._custom_bijector_slots: List[_ResolvedSlot] = []
        for sl in self.slots:
            d = sl.z_stop - sl.z_start
            sp = sl.bijector.to_cpp_spec(d)
            if sp is None:
                self._custom_bijector_slots.append(sl)
                self._cpp_specs.extend([_fit.BijectorSpec(_fit.BijectorKind.Identity) for _ in range(d)])
            else:
                self._cpp_specs.extend(sp)

        for si in sorted(derived_needed):
            mname = self.net_spec.subnets[si].model_name
            meta = self.subnet_model_meta.get(si, {})
            if mname in _DERIVED_RECOMPUTE_MODELS:
                def_nu, def_nv = _DERIVED_RECOMPUTE_MODELS[mname]
                nu = int(meta.get("nu", def_nu))
                nv = int(meta.get("nv", def_nv))
                corr = bool(meta.get("corrected_d_p", mname == "ReducedSetHindmarshRose"))
                self.derived_recompute.append(
                    _ir.DerivedRecomputeSpec(
                        subnet_idx=si,
                        nu=nu,
                        nv=nv,
                        corrected_d_p=corr,
                    )
                )
            elif mname == "EpileptorCodim3" and si in self._codim3_base_arcs:
                self.derived_recompute.append(
                    _ir.DerivedRecomputeSpec(
                        subnet_idx=si,
                        nu=0,
                        nv=0,
                        corrected_d_p=False,
                        has_codim3_arc=True,
                        codim3_arc=self._codim3_base_arcs[si].tolist(),
                    )
                )

        # Precompute demand flags
        self.want_grad_initial_states = any(sl.kind == "x0" for sl in self.slots)
        self.want_grad_subnet_params = any(
            sl.kind in ("subnet_param", "codim3_arc") for sl in self.slots
        )
        self.want_grad_neural_ode_weights = any(
            sl.kind == "neural_ode_weights" for sl in self.slots
        )
        self.want_grad_codim3_arcs = any(sl.kind == "codim3_arc" for sl in self.slots)
        self.want_grad_coupling_params = any(sl.kind == "coupling_param" for sl in self.slots)
        self.want_grad_coupling_scale = any(sl.kind == "proj_scale" for sl in self.slots)
        self.want_grad_proj_weights = any(sl.kind == "proj_weights" for sl in self.slots)
        self.want_grad_proj_cv = any(sl.kind == "proj_cv" for sl in self.slots)
        self.want_grad_proj_lengths = any(sl.kind == "proj_lengths" for sl in self.slots)
        self.want_grad_stim_scales = any(sl.kind == "stim_scale" for sl in self.slots)
        self.want_grad_monitor_params = any(
            sl.kind in ("mon_gain", "mon_hrf", "mon_bw_vec", "mon_bw_field")
            for sl in self.slots
        )

    def _resolve_mon_idx(self, head: str) -> int:
        if head in self.recorder_names:
            return int(self.recorder_names[head])
        raise ValueError(f"Unknown monitor/recorder identifier {head!r}")

    def _resolve_single(
        self,
        fp: FitParameter,
        path: str,
        subnet_by_name: Dict[str, int],
        proj_by_name: Dict[str, int],
        *,
        default_cv_min: float,
        mutate_net_spec: bool = True,
        explicit_cv_pis: Sequence[int] = (),
        has_explicit_cv_override: bool = False,
    ) -> _ResolvedSlot:
        # Check monitor paths first: mon.<idx>.<field>[.<sub_field>] or <recorder>.<field>[.<sub_field>]
        m_mon = re.match(r"^mon\.(\d+)\.([^.\[\]]+)(?:\.([^.\[\]]+))?$", path)
        mi: Optional[int] = None
        field_name = ""
        sub_name: Optional[str] = None
        if m_mon:
            mi = int(m_mon.group(1))
            field_name = m_mon.group(2)
            sub_name = m_mon.group(3)
        else:
            m_rec = re.match(
                r"^([^.\[\]]+)\.(gain|hrf|bw)(?:\.([^.\[\]]+))?$", path
            )
            if m_rec and m_rec.group(1) in self.recorder_names:
                mi = self._resolve_mon_idx(m_rec.group(1))
                field_name = m_rec.group(2)
                sub_name = m_rec.group(3)

        if mi is not None:
            if mi < 0 or mi >= len(self.mon_specs):
                raise ValueError(f"Monitor index {mi} out of range for {path!r}")
            ms = self.mon_specs[mi]
            if field_name == "gain" and sub_name is None:
                if ms.kind not in _PROJECTION_MON_KINDS:
                    raise ValueError(
                        f"Monitor {mi} ({ms.kind}) does not support 'gain' (requires Projection/EEG/MEG/iEEG)"
                    )
                if int(ms.n_sensors) <= 0 or len(ms.gain) == 0:
                    raise ValueError(f"Monitor {mi} has empty gain matrix")
                g = _sanitize_gain_base(ms, self.compiled_plan, mi)
                return _ResolvedSlot(
                    spec=fp, kind="mon_gain", index=mi, shape=g.shape, base_values=g
                )
            if field_name == "hrf" and sub_name is None:
                if ms.kind not in _BOLD_MON_KINDS:
                    raise ValueError(
                        f"Monitor {mi} ({ms.kind}) does not support 'hrf' (requires Bold/BoldRegionROI)"
                    )
                h = np.asarray(ms.hrf_kernel, dtype=np.float64)
                if h.size == 0 or not np.all(np.isfinite(h)):
                    raise ValueError(f"Monitor {mi} has empty or non-finite hrf_kernel")
                return _ResolvedSlot(
                    spec=fp, kind="mon_hrf", index=mi, shape=h.shape, base_values=h.copy()
                )
            if field_name == "bw":
                if ms.kind != _ir.MonitorKind.BalloonWindkessel:
                    raise ValueError(
                        f"Monitor {mi} ({ms.kind}) does not support 'bw' (requires BalloonWindkessel)"
                    )
                bp = (
                    np.asarray(ms.bw_params, dtype=np.float64)
                    if len(ms.bw_params) == 10
                    else np.array([d for _, d in _BW_PARAM_DEFAULTS], dtype=np.float64)
                )
                if sub_name is None:
                    return _ResolvedSlot(
                        spec=fp, kind="mon_bw_vec", index=mi, shape=(10,), base_values=bp.copy()
                    )
                if sub_name not in _BW_FIELD_INDEX:
                    raise ValueError(f"Unknown BalloonWindkessel field {sub_name!r}")
                bidx = _BW_FIELD_INDEX[sub_name]
                return _ResolvedSlot(
                    spec=fp,
                    kind="mon_bw_field",
                    index=mi,
                    sub_idx=bidx,
                    shape=(1,),
                    base_values=np.array([bp[bidx]], dtype=np.float64),
                )
            raise ValueError(f"Unsupported monitor fit parameter path {path!r}")

        # Initial conditions: "x0" or "x0.<subnet>"
        if path == "x0" or path.startswith("x0."):
            if path == "x0":
                if len(self.net_spec.subnets) != 1:
                    raise ValueError("Ambiguous 'x0' path on multi-subnet network; use 'x0.<subnet>'.")
                si = 0
            else:
                sname = path[3:]
                if sname not in subnet_by_name:
                    raise ValueError(f"Unknown subnet {sname!r} in {path!r}")
                si = subnet_by_name[sname]
            if self.base_x0 is None or si >= len(self.base_x0):
                raise ValueError(f"Fitting {path!r} requires base initial_states")
            x_ref = np.asarray(self.base_x0[si], dtype=np.float64)
            return _ResolvedSlot(
                spec=fp, kind="x0", index=si, shape=x_ref.shape, base_values=x_ref.copy()
            )

        # Conduction velocity aliases: "conduction_speed" or bare "cv"
        # Broadcasts across all delayed projections unless explicit <proj>.cv overrides exist.
        if path in ("conduction_speed", "cv"):
            explicit_set = set(explicit_cv_pis)
            all_delayed = [
                pi for pi, pr in enumerate(self.net_spec.projections)
                if len(pr.lengths) > 0 and bool(np.any(np.asarray(pr.lengths) != 0))
            ]
            if not all_delayed:
                raise ValueError(
                    f"Cannot resolve {path!r}: no projections have non-zero tract lengths."
                )
            target_pis = [pi for pi in all_delayed if pi not in explicit_set]
            if not target_pis:
                raise ValueError(
                    f"FitParameter {path!r} has no remaining delayed projections because explicit "
                    "'<proj>.cv' parameters already cover all delayed projections."
                )
            if mutate_net_spec and (len(all_delayed) > 1 or bool(explicit_set)):
                target_names = [self.net_spec.projections[pi].name for pi in target_pis]
                if explicit_set:
                    ov_names = [self.net_spec.projections[pi].name for pi in sorted(explicit_set)]
                    warnings.warn(
                        f"FitParameter {path!r} broadcasts conduction speed across delayed "
                        f"projections {target_names} (explicit '<proj>.cv' takes precedence "
                        f"for {ov_names}).",
                        UserWarning,
                        stacklevel=3,
                    )
                else:
                    warnings.warn(
                        f"FitParameter {path!r} broadcasts conduction speed across all delayed "
                        f"projections {target_names}; specify '<proj>.cv' explicitly to target "
                        "one projection.",
                        UserWarning,
                        stacklevel=3,
                    )
            cvs = [
                float(self.net_spec.projections[pi].cv)
                if float(self.net_spec.projections[pi].cv) > 0.0
                else 1.0
                for pi in target_pis
            ]
            cv0 = float(np.asarray(fp.initial, dtype=np.float64).ravel()[0]) if fp.initial is not None else cvs[0]
            if mutate_net_spec:
                projs_list = list(self.net_spec.projections)
                for pi_t in target_pis:
                    pr_t = projs_list[pi_t]
                    pr_t.delay_interp = _ir.DelayInterp.CubicHermite
                    pr_t.cv_min = _resolve_cv_min(fp, cv0, default_cv_min)
                    projs_list[pi_t] = pr_t
                self.net_spec.projections = projs_list
            return _ResolvedSlot(
                spec=fp,
                kind="proj_cv",
                index=target_pis[0],
                proj_indices=tuple(target_pis),
                shape=(1,),
                base_values=np.array([cv0], dtype=np.float64),
            )
        elif path in _NAMED_PARAM_ALIASES:
            alias_attr = _NAMED_PARAM_ALIASES[path]["attr"]
            inter_matches = []
            intra_matches = []
            for pi, pr in enumerate(self.net_spec.projections):
                cname = _COUPLING_KIND_TO_NAME.get(pr.coupling_kind)
                if cname and (cname, alias_attr) in _IR_CFUN_ATTR_TO_IDX:
                    if int(pr.src_subnet) != int(pr.tgt_subnet):
                        inter_matches.append(pi)
                    else:
                        intra_matches.append(pi)
            if len(inter_matches) == 1:
                path_eff = f"{self.net_spec.projections[inter_matches[0]].name}.{alias_attr}"
            elif len(inter_matches) > 1:
                cands = [
                    f"{self.net_spec.projections[pi].name}.{alias_attr}"
                    for pi in inter_matches
                ]
                raise ValueError(
                    f"Ambiguous coupling alias {path!r} across inter-projections {cands}; "
                    f"specify '<proj>.{alias_attr}' explicitly."
                )
            elif len(intra_matches) == 1:
                path_eff = f"{self.net_spec.projections[intra_matches[0]].name}.{alias_attr}"
            elif len(intra_matches) > 1:
                cands = [
                    f"{self.net_spec.projections[pi].name}.{alias_attr}"
                    for pi in intra_matches
                ]
                raise ValueError(
                    f"Ambiguous coupling alias {path!r} across projections {cands}; "
                    f"specify '<proj>.{alias_attr}' explicitly."
                )
            else:
                sn0 = self.net_spec.subnets[0] if len(self.net_spec.subnets) == 1 else None
                minfo0 = (
                    (
                        _ir.find_model_by_id(sn0.model_id)
                        if sn0.model_id >= 0
                        else _ir.find_model_by_name(sn0.model_name)
                    )
                    if (sn0 is not None and sn0.name == "classic")
                    else None
                )
                if minfo0 is not None and path in list(minfo0.parm_names):
                    path_eff = f"classic.{path}"
                else:
                    raise ValueError(
                        f"No projection coupling supports {path!r} (attribute {alias_attr!r})."
                    )
        elif path.startswith("model.") and len(self.net_spec.subnets) == 1:
            path_eff = f"{self.net_spec.subnets[0].name}.{path[6:]}"
        elif path.startswith("coupling.") and len(self.net_spec.projections) == 1:
            path_eff = f"{self.net_spec.projections[0].name}.{path[9:]}"
        elif (
            "." not in path
            and len(self.net_spec.subnets) == 1
            and self.net_spec.subnets[0].name == "classic"
        ):
            path_eff = f"classic.{path}"
        else:
            path_eff = path

        # Stimulus amplitude scaling: "<subnet>.stim.<idx>.scale", "<subnet>.stim.scale",
        # or 1-subnet aliases "stimulus.scale", "stim.scale", "stim.<idx>.scale"
        m_stim = re.match(
            r"^(?:(?P<head>[^.\[\]]+)\.)?(?:stim|stimulus)(?:\.(?P<sidx>\d+))?\.scale$",
            path_eff,
        )
        if m_stim:
            shead = m_stim.group("head")
            sidx_str = m_stim.group("sidx")
            si_stim = -1
            if shead is None:
                if len(self.net_spec.subnets) != 1:
                    raise ValueError(
                        f"Ambiguous stimulus path {path!r} on multi-subnet network; "
                        "use '<subnet>.stim.<idx>.scale'."
                    )
                si_stim = 0
            elif shead in subnet_by_name:
                si_stim = subnet_by_name[shead]
            if si_stim >= 0:
                sn_stim = self.net_spec.subnets[si_stim]
                n_stims = len(sn_stim.stimuli)
                if n_stims == 0:
                    raise ValueError(
                        f"Subnet {sn_stim.name!r} has no configured stimuli for {path!r}"
                    )
                if sidx_str is None:
                    if n_stims != 1:
                        raise ValueError(
                            f"Ambiguous stimulus path {path!r} on subnet {sn_stim.name!r} "
                            f"with {n_stims} stimuli; specify '{sn_stim.name}.stim.<idx>.scale'."
                        )
                    stim_idx = 0
                else:
                    stim_idx = int(sidx_str)
                    if stim_idx < 0 or stim_idx >= n_stims:
                        raise ValueError(
                            f"Stimulus index {stim_idx} out of range for subnet {sn_stim.name!r} "
                            f"(has {n_stims} stimuli)"
                        )
                return _ResolvedSlot(
                    spec=fp,
                    kind="stim_scale",
                    index=si_stim,
                    sub_idx=stim_idx,
                    shape=(1,),
                    base_values=np.array([1.0], dtype=np.float64),
                )

        m_sub_idx = re.match(r"^(.+)\.([A-Za-z_0-9:]+)(?:\[(\d+|:)\])?$", path_eff)
        if not m_sub_idx:
            raise ValueError(f"Cannot parse FitParameter path {path!r}")
        head, attr, idx_str = m_sub_idx.group(1), m_sub_idx.group(2), m_sub_idx.group(3)

        # Subnet parameter?
        _is_node_weights = (
            head in subnet_by_name
            and attr == "weights"
            and getattr(self.net_spec.subnets[subnet_by_name[head]], "neural_ode", None)
            is not None
        )
        if (
            _is_node_weights
            or (head in subnet_by_name and idx_str is not None)
            or (head in subnet_by_name and attr not in ("weights", "scale", "cv", "lengths"))
        ):
            si = subnet_by_name[head]
            sn = self.net_spec.subnets[si]
            node_spec = getattr(sn, "neural_ode", None)
            if node_spec is not None:
                if attr == "weights":
                    if idx_str is not None or fp.per_node:
                        raise ValueError(
                            f"NeuralODE weights parameter {path!r} is shared across nodes; per-node indexing is invalid"
                        )
                    w_base = np.asarray(node_spec.weights, dtype=np.float64)
                    return _ResolvedSlot(
                        spec=fp,
                        kind="neural_ode_weights",
                        index=si,
                        shape=w_base.shape,
                        base_values=w_base.copy(),
                    )
                pnames = list(node_spec.parm_names)
                if not pnames and int(node_spec.n_parm) > 0:
                    pnames = [f"p{k}" for k in range(int(node_spec.n_parm))]
                if attr not in pnames:
                    raise ValueError(
                        f"Parameter {attr!r} not in NeuralODE subnet {head!r} "
                        f"(available: {['weights'] + pnames})"
                    )
                pidx = pnames.index(attr)
                n_parm_sn = int(node_spec.n_parm)
                raw_p = np.asarray(sn.params, dtype=np.float64)
                if raw_p.size == n_parm_sn:
                    col_vals = np.full(sn.n_nodes, float(raw_p[pidx]), dtype=np.float64)
                else:
                    col_vals = raw_p.reshape(sn.n_nodes, n_parm_sn)[:, pidx].copy()
                if idx_str is None:
                    if fp.per_node:
                        return _ResolvedSlot(
                            spec=fp,
                            kind="subnet_param",
                            index=si,
                            sub_idx=pidx,
                            node_idx=-2,
                            shape=(sn.n_nodes,),
                            base_values=col_vals,
                        )
                    return _ResolvedSlot(
                        spec=fp,
                        kind="subnet_param",
                        index=si,
                        sub_idx=pidx,
                        node_idx=-1,
                        shape=(1,),
                        base_values=np.array([float(col_vals[0])], dtype=np.float64),
                    )
                if idx_str == ":":
                    return _ResolvedSlot(
                        spec=fp,
                        kind="subnet_param",
                        index=si,
                        sub_idx=pidx,
                        node_idx=-2,
                        shape=(sn.n_nodes,),
                        base_values=col_vals,
                    )
                nidx = int(idx_str)
                if nidx < 0 or nidx >= sn.n_nodes:
                    raise ValueError(f"Node index {nidx} out of bounds for {head!r}")
                return _ResolvedSlot(
                    spec=fp,
                    kind="subnet_param",
                    index=si,
                    sub_idx=pidx,
                    node_idx=nidx,
                    shape=(1,),
                    base_values=np.array([float(col_vals[nidx])], dtype=np.float64),
                )

            minfo = (
                _ir.find_model_by_id(sn.model_id)
                if sn.model_id >= 0
                else _ir.find_model_by_name(sn.model_name)
            )
            if minfo is None:
                raise ValueError(f"Model info not found for subnet {head!r}")

            if sn.model_name == "EpileptorCodim3" and attr in _CODIM3_ARC_INDEX:
                if idx_str is not None or fp.per_node:
                    raise ValueError(
                        f"EpileptorCodim3 arc parameter {attr!r} is global; per-node indexing is invalid"
                    )
                cidx = _CODIM3_ARC_INDEX[attr]
                base_arc = np.asarray(
                    self.subnet_model_meta.get(si, {}).get("codim3_arc", _CODIM3_ARC_DEFAULTS),
                    dtype=np.float64,
                )
                return _ResolvedSlot(
                    spec=fp,
                    kind="codim3_arc",
                    index=si,
                    sub_idx=cidx,
                    shape=(1,),
                    base_values=np.array([float(base_arc[cidx])], dtype=np.float64),
                )
            if sn.model_name == "EpileptorCodim3SlowMod" and attr in _CODIM3_SLOWMOD_UNSUPPORTED:
                raise ValueError(
                    f"Differentiable great-arc recomputation for EpileptorCodim3SlowMod.{attr!r} is not supported"
                )

            pnames = list(minfo.parm_names)
            if attr not in pnames:
                raise ValueError(f"Parameter {attr!r} not in {sn.model_name}: {pnames}")
            if _ir.is_discrete_param(minfo.id, attr):
                raise ValueError(
                    f"Parameter {attr!r} on {sn.model_name!r} is discrete and non-differentiable"
                )
            if sn.model_name in _DERIVED_RECOMPUTE_MODELS and (fp.per_node or idx_str is not None):
                raise ValueError(
                    f"Per-node fitting for {sn.model_name}.{attr!r} is not supported (derived_data is shared across nodes)"
                )

            pidx = pnames.index(attr)
            raw_p = np.asarray(sn.params, dtype=np.float64)
            if raw_p.size == minfo.n_parm:
                col_vals = np.full(sn.n_nodes, float(raw_p[pidx]), dtype=np.float64)
            else:
                col_vals = raw_p.reshape(sn.n_nodes, minfo.n_parm)[:, pidx].copy()

            if idx_str is None:
                if fp.per_node:
                    return _ResolvedSlot(
                        spec=fp,
                        kind="subnet_param",
                        index=si,
                        sub_idx=pidx,
                        node_idx=-2,
                        shape=(sn.n_nodes,),
                        base_values=col_vals,
                    )
                if (
                    col_vals.size > 1
                    and not np.allclose(col_vals, col_vals[0], rtol=1e-6, atol=1e-12)
                    and fp.initial is None
                ):
                    warnings.warn(
                        f"Uniform FitParameter {path!r} initialized from node 0 value {col_vals[0]!r} "
                        "on a heterogeneous per-node parameter column; all nodes will be overwritten uniformly.",
                        UserWarning,
                        stacklevel=2,
                    )
                return _ResolvedSlot(
                    spec=fp,
                    kind="subnet_param",
                    index=si,
                    sub_idx=pidx,
                    node_idx=-1,
                    shape=(1,),
                    base_values=np.array([float(col_vals[0])], dtype=np.float64),
                )
            if idx_str == ":":
                return _ResolvedSlot(
                    spec=fp,
                    kind="subnet_param",
                    index=si,
                    sub_idx=pidx,
                    node_idx=-2,
                    shape=(sn.n_nodes,),
                    base_values=col_vals,
                )
            nidx = int(idx_str)
            if nidx < 0 or nidx >= sn.n_nodes:
                raise ValueError(f"Node index {nidx} out of bounds for {head!r}")
            return _ResolvedSlot(
                spec=fp,
                kind="subnet_param",
                index=si,
                sub_idx=pidx,
                node_idx=nidx,
                shape=(1,),
                base_values=np.array([float(col_vals[nidx])], dtype=np.float64),
            )

        # Projection parameter?
        if head in proj_by_name:
            if idx_str is not None or fp.per_node:
                raise ValueError(
                    f"Per-node indexing is not supported on projection parameter {path!r}"
                )
            pi = proj_by_name[head]
            pr = self.net_spec.projections[pi]
            if attr == "scale":
                return _ResolvedSlot(
                    spec=fp,
                    kind="proj_scale",
                    index=pi,
                    shape=(1,),
                    base_values=np.array([float(pr.scale)], dtype=np.float64),
                )
            if attr == "cv":
                if len(pr.lengths) == 0 or not bool(np.any(np.asarray(pr.lengths) != 0)):
                    raise ValueError(
                        f"Projection {head!r} has no non-zero tract lengths; cannot fit cv"
                    )
                cv0 = float(pr.cv) if pr.cv > 0 else 1.0
                if mutate_net_spec:
                    pr.delay_interp = _ir.DelayInterp.CubicHermite
                    pr.cv_min = _resolve_cv_min(fp, cv0, default_cv_min)
                    projs_list = list(self.net_spec.projections)
                    projs_list[pi] = pr
                    self.net_spec.projections = projs_list
                return _ResolvedSlot(
                    spec=fp,
                    kind="proj_cv",
                    index=pi,
                    proj_indices=(pi,),
                    shape=(1,),
                    base_values=np.array([cv0], dtype=np.float64),
                )
            if attr == "lengths":
                if len(pr.lengths) == 0 or not bool(np.any(np.asarray(pr.lengths) != 0)):
                    raise ValueError(
                        f"Projection {head!r} has no non-zero tract lengths; cannot fit lengths"
                    )
                if float(pr.cv) <= 0.0 and not has_explicit_cv_override:
                    raise ValueError(f"Projection {head!r} requires positive cv to fit lengths")
                l0 = np.asarray(pr.lengths, dtype=np.float64)
                if mutate_net_spec:
                    pr.delay_interp = _ir.DelayInterp.CubicHermite
                    projs_list = list(self.net_spec.projections)
                    projs_list[pi] = pr
                    self.net_spec.projections = projs_list
                return _ResolvedSlot(
                    spec=fp, kind="proj_lengths", index=pi, shape=l0.shape, base_values=l0.copy()
                )
            if attr == "weights":
                if fp.weight_mode not in ("additive", "multiplicative", "direct"):
                    raise ValueError(f"Invalid weight_mode {fp.weight_mode!r}")
                w0 = np.asarray(pr.weights, dtype=np.float64)
                return _ResolvedSlot(
                    spec=fp,
                    kind="proj_weights",
                    index=pi,
                    shape=w0.shape,
                    base_values=w0.copy(),  # store empirical W0 always!
                )
            cname = _COUPLING_KIND_TO_NAME.get(pr.coupling_kind)
            if cname and (cname, attr) in _IR_CFUN_ATTR_TO_IDX:
                cidx = _IR_CFUN_ATTR_TO_IDX[(cname, attr)]
                if (
                    cname == "PreSigmoidal"
                    and cidx == 5
                    and (
                        pr.coupling_kind == _ir.CouplingKind.PreSigmoidal
                        or cidx >= len(pr.coupling_params)
                    )
                ):
                    raise ValueError(
                        f"Cannot fit {path!r}: PreSigmoidal.globalT requires dynamic=True"
                    )
                cp0 = float(pr.coupling_params[cidx])
                return _ResolvedSlot(
                    spec=fp,
                    kind="coupling_param",
                    index=pi,
                    sub_idx=cidx,
                    shape=(1,),
                    base_values=np.array([cp0], dtype=np.float64),
                )

        raise ValueError(
            f"Could not match parameter path {path!r} to network or monitors. "
            f"Available subnets: {list(subnet_by_name.keys())}; "
            f"projections: {[pr.name for pr in self.net_spec.projections]}; "
            f"monitors: {len(self.mon_specs)}"
            + (f" (recorders: {list(self.recorder_names.keys())})" if self.recorder_names else "")
            + ". Call available_fit_params(...) to list valid paths."
        )

    def initial_z(self) -> np.ndarray:
        z = np.zeros(self.dim, dtype=np.float64)
        for sl in self.slots:
            has_explicit = False
            if sl.kind == "horseshoe_aux":
                init_theta = np.asarray(sl.base_values, dtype=np.float64).ravel()
            elif sl.spec.initial is not None:
                has_explicit = True
                arr = np.asarray(sl.spec.initial, dtype=np.float64).ravel()
                d = sl.z_stop - sl.z_start
                if arr.size == 1 and d > 1:
                    init_theta = np.full(d, float(arr[0]), dtype=np.float64)
                elif arr.size == d:
                    init_theta = arr.copy()
                else:
                    raise ValueError(
                        f"Initial value size {arr.size} != param dim {d} for {sl.spec.path!r}"
                    )
            elif sl.kind == "proj_weights" and sl.spec.weight_mode in ("additive", "multiplicative"):
                init_theta = np.zeros(sl.z_stop - sl.z_start, dtype=np.float64)
            else:
                init_theta = np.asarray(sl.base_values, dtype=np.float64).ravel().copy()

            if not np.all(np.isfinite(init_theta)):
                raise ValueError(f"Non-finite initial value for {sl.spec.path!r}")

            init_theta = _coerce_theta_with_bijector(
                sl.spec.path, sl.bijector, init_theta, has_explicit=has_explicit
            )
            z[sl.z_start : sl.z_stop] = sl.bijector.inverse(init_theta)
        return z

    def resolve_key_canon(self, key: str) -> Optional[Tuple[str, int, int, int]]:
        """Resolve *key* (including sweep aliases) to canonical ``(kind, index, sub_idx, node_idx)``."""
        subnet_by_name = {sn.name: si for si, sn in enumerate(self.net_spec.subnets)}
        proj_by_name = {pr.name: pi for pi, pr in enumerate(self.net_spec.projections)}
        for ak, pi in self.proj_aliases.items():
            proj_by_name.setdefault(ak, int(pi))
        try:
            sl = self._resolve_single(
                FitParameter(path=str(key)),
                str(key),
                subnet_by_name,
                proj_by_name,
                default_cv_min=0.05,
                mutate_net_spec=False,
            )
            return (sl.kind, sl.index, sl.sub_idx, sl.node_idx)
        except ValueError:
            return None

    def find_slot(self, key: str) -> Optional[_ResolvedSlot]:
        """Look up a non-auxiliary slot matching *key* directly or via canonical alias."""
        k_str = str(key)
        if k_str in self.slot_by_path:
            sl = self.slot_by_path[k_str]
            if sl.kind != "horseshoe_aux":
                return sl
        if k_str in ("cv", "conduction_speed"):
            cands = [s for s in self.slots if s.kind == "proj_cv"]
            if not cands:
                return None
            if len(cands) == 1:
                return cands[0]
            bcast = [s for s in cands if s.spec.path in ("cv", "conduction_speed")]
            if len(bcast) == 1:
                return bcast[0]
            raise ValueError(
                f"Ambiguous parameter {k_str!r} across multiple projection cv slots "
                f"{[s.spec.path for s in cands]}; specify '<proj>.cv' explicitly."
            )
        canon = self.resolve_key_canon(k_str)
        if canon is None:
            return None
        ckind, cidx, csub, cnode = canon
        for s in self.slots:
            if s.kind == "horseshoe_aux":
                continue
            if ckind == "proj_cv" and s.kind == "proj_cv":
                if cidx in (s.proj_indices or (s.index,)):
                    return s
                continue
            if (s.kind, s.index, s.sub_idx) == (ckind, cidx, csub) and (
                s.node_idx == cnode
                or (s.kind == "subnet_param" and s.node_idx == -2 and cnode in (-1, -2))
            ):
                return s
        return None

    def resolve_slot(self, key: str) -> _ResolvedSlot:
        """Resolve *key* (exact path or canonical alias) to a unique active parameter slot."""
        sl = self.slot_by_path.get(key)
        if sl is not None and sl.kind != "horseshoe_aux":
            return sl
        if key in ("cv", "conduction_speed"):
            broadcast_cv = [
                s for s in self.slots
                if s.kind == "proj_cv" and s.spec.path in ("cv", "conduction_speed")
            ]
            if len(broadcast_cv) == 1:
                return broadcast_cv[0]
            cv_slots = [s for s in self.slots if s.kind == "proj_cv"]
            if len(cv_slots) == 1:
                return cv_slots[0]
            raise ValueError(
                f"Parameter {key!r} not uniquely resolved in FitProblem params "
                f"{[s.spec.path for s in self.slots if s.kind != 'horseshoe_aux']}"
            )
        canon = self.resolve_key_canon(key)
        if canon is not None:
            ckind, cidx, csub, cnode = canon
            matches: List[_ResolvedSlot] = []
            for s in self.slots:
                if s.kind == "horseshoe_aux":
                    continue
                if ckind == "proj_cv":
                    if s.kind == "proj_cv" and (s.proj_indices or (s.index,)) == (cidx,):
                        matches.append(s)
                elif (s.kind, s.index, s.sub_idx) == (ckind, cidx, csub) and (
                    s.node_idx == cnode
                    or (s.kind == "subnet_param" and s.node_idx == -2 and cnode in (-1, -2))
                ):
                    matches.append(s)
            if len(matches) == 1:
                return matches[0]
        raise ValueError(
            f"Parameter {key!r} not found in FitProblem params "
            f"{[s.spec.path for s in self.slots if s.kind != 'horseshoe_aux']}"
        )

    def resolve_z_indices(self, key: str) -> List[int]:
        """Resolve *key* (exact path, alias, or node-indexed slice) to ``z`` vector indices."""
        sl = self.slot_by_path.get(key)
        if sl is not None and sl.kind != "horseshoe_aux":
            return list(range(sl.z_start, sl.z_stop))
        if key in ("cv", "conduction_speed"):
            broadcast_cv = [
                s for s in self.slots
                if s.kind == "proj_cv" and s.spec.path in ("cv", "conduction_speed")
            ]
            if broadcast_cv:
                return list(range(broadcast_cv[0].z_start, broadcast_cv[0].z_stop))
            cv_idxs = [
                idx
                for s in self.slots
                if s.kind == "proj_cv"
                for idx in range(s.z_start, s.z_stop)
            ]
            if cv_idxs:
                return sorted(set(cv_idxs))
            raise ValueError(f"Unknown parameter path {key!r}")
        canon = self.resolve_key_canon(key)
        if canon is not None:
            ckind, cidx, csub, cnode = canon
            idxs: Set[int] = set()
            for s in self.slots:
                if s.kind == "horseshoe_aux":
                    continue
                if ckind == "proj_cv":
                    if s.kind == "proj_cv" and (s.proj_indices or (s.index,)) == (cidx,):
                        idxs.update(range(s.z_start, s.z_stop))
                    continue
                if (s.kind, s.index, s.sub_idx) != (ckind, cidx, csub):
                    continue
                if s.node_idx == cnode:
                    idxs.update(range(s.z_start, s.z_stop))
                elif s.kind == "subnet_param" and s.node_idx == -2 and cnode in (-1, -2):
                    idxs.update(range(s.z_start, s.z_stop))
                elif s.kind == "subnet_param" and s.node_idx == -2 and cnode >= 0:
                    idxs.add(s.z_start + cnode)
                elif s.kind == "subnet_param" and s.node_idx >= 0 and cnode == -1:
                    idxs.update(range(s.z_start, s.z_stop))
            if idxs:
                return sorted(idxs)
        raise ValueError(f"Unknown parameter path {key!r}")

    def z_from_param_values(
        self,
        param_values: Sequence[Tuple[str, float]],
        *,
        base_z: Optional[np.ndarray] = None,
        clamp_bounds: bool = False,
        clamped_out: Optional[Set[str]] = None,
    ) -> np.ndarray:
        """Map ``[(key, val), ...]`` (including cross-aliases) onto an unconstrained ``z`` vector."""
        z = (
            self.initial_z()
            if base_z is None
            else np.ascontiguousarray(base_z, dtype=np.float64).ravel().copy()
        )
        explicit_sweep_cv_pis: Set[int] = set()
        for raw_k, _ in param_values:
            rk_s = str(raw_k)
            if rk_s in ("cv", "conduction_speed"):
                continue
            c_cv = self.resolve_key_canon(rk_s)
            if c_cv is not None and c_cv[0] == "proj_cv":
                explicit_sweep_cv_pis.add(c_cv[1])

        # Apply uniform updates before indexed per-node overrides if both exist
        broadcast_cv_slots = [
            sl
            for sl in self.slots
            if sl.kind == "proj_cv" and sl.spec.path in ("cv", "conduction_speed")
        ]
        matched_any = False
        pending: List[Tuple[_ResolvedSlot, Optional[int], float]] = []
        for raw_k, raw_v in param_values:
            rk_s = str(raw_k)
            if rk_s in ("cv", "conduction_speed"):
                if broadcast_cv_slots:
                    for sl in broadcast_cv_slots:
                        pending.append((sl, None, float(raw_v)))
                        matched_any = True
                else:
                    for sl in self.slots:
                        if sl.kind != "proj_cv":
                            continue
                        sl_pis = set(sl.proj_indices or (sl.index,))
                        if sl_pis - explicit_sweep_cv_pis:
                            pending.append((sl, None, float(raw_v)))
                            matched_any = True
                continue
            canon = self.resolve_key_canon(rk_s)
            if canon is None:
                continue
            ckind, cidx, csub, cnode = canon
            for sl in self.slots:
                if ckind == "proj_cv" and sl.kind == "proj_cv":
                    sl_pis = sl.proj_indices or (sl.index,)
                    if sl_pis == (cidx,):
                        pending.append((sl, None, float(raw_v)))
                        matched_any = True
                    continue
                if (sl.kind, sl.index, sl.sub_idx) != (ckind, cidx, csub):
                    continue
                if sl.node_idx == cnode:
                    pending.append((sl, None, float(raw_v)))
                    matched_any = True
                elif sl.kind == "subnet_param" and sl.node_idx == -2 and cnode == -1:
                    pending.append((sl, -1, float(raw_v)))
                    matched_any = True
                elif sl.kind == "subnet_param" and sl.node_idx == -2 and cnode >= 0:
                    pending.append((sl, int(cnode), float(raw_v)))
                    matched_any = True
                elif sl.kind == "subnet_param" and sl.node_idx >= 0 and cnode == -1:
                    pending.append((sl, None, float(raw_v)))
                    matched_any = True
        if not matched_any:
            raise ValueError(
                f"No swept parameter keys {[k for k, _ in param_values]} matched FitProblem params "
                f"{[sl.spec.path for sl in self.slots if sl.kind != 'horseshoe_aux']}."
            )
        # Reconstruct slot-wise theta vectors, validate/nudge once per slot, and invert cleanly
        slot_thetas: Dict[int, np.ndarray] = {}
        slot_by_id: Dict[int, _ResolvedSlot] = {}
        base_theta = np.asarray(_fit.bijector_forward(z, self._cpp_specs)[0], dtype=np.float64).copy()
        if self._custom_bijector_slots:
            for csl in self._custom_bijector_slots:
                cth = csl.bijector.forward_only(z[csl.z_start : csl.z_stop])
                base_theta[csl.z_start : csl.z_stop] = np.asarray(cth, dtype=np.float64).ravel()

        pending.sort(key=lambda item: (0 if item[1] is None or item[1] < 0 else 1))
        for sl, node_off, val in pending:
            sid = id(sl)
            if sid not in slot_thetas:
                slot_by_id[sid] = sl
                slot_thetas[sid] = base_theta[sl.z_start : sl.z_stop].copy()
            if node_off is None or node_off == -1:
                slot_thetas[sid][:] = float(val)
            else:
                slot_thetas[sid][node_off] = float(val)

        for sid, raw_th in slot_thetas.items():
            sl = slot_by_id[sid]
            bij = sl.bijector
            th_use = raw_th.copy()
            was_clamped = False
            if clamp_bounds:
                th_use, was_clamped = _clamp_theta_for_bijector(bij, th_use)
            if was_clamped and clamped_out is not None:
                clamped_out.add(sl.spec.path)
            coerced = _coerce_theta_with_bijector(
                sl.spec.path, bij, th_use, has_explicit=True
            )
            z[sl.z_start : sl.z_stop] = bij.inverse(coerced)
        return z

    def unpack(
        self,
        z: np.ndarray,
        *,
        override_initial_states: Optional[Sequence[np.ndarray]] = None,
    ) -> Dict[str, Any]:
        z_arr = np.ascontiguousarray(z, dtype=np.float64).ravel()
        if z_arr.size != self.dim:
            raise ValueError(f"Expected parameter vector of length {self.dim}, got {z_arr.size}")

        if self.dim == 0:
            theta = np.zeros(0, dtype=np.float64)
            dtheta_dz = np.zeros(0, dtype=np.float64)
        else:
            theta, dtheta_dz = _fit.bijector_forward(z_arr, self._cpp_specs)
            theta = np.array(theta, dtype=np.float64, copy=bool(self._custom_bijector_slots))
            dtheta_dz = np.array(dtheta_dz, dtype=np.float64, copy=bool(self._custom_bijector_slots))

        custom_vjp_slots: List[Tuple[_ResolvedSlot, np.ndarray, Optional[np.ndarray]]] = []
        if self._custom_bijector_slots:
            for sl in self._custom_bijector_slots:
                sl_z = z_arr[sl.z_start : sl.z_stop]
                if getattr(sl.bijector, "has_matrix_vjp", False) or (
                    type(sl.bijector).vjp is not Bijector.vjp
                ):
                    sl_th = np.asarray(sl.bijector.forward_only(sl_z), dtype=np.float64).ravel()
                    theta[sl.z_start : sl.z_stop] = sl_th
                    dtheta_dz[sl.z_start : sl.z_stop] = 1.0
                    custom_vjp_slots.append((sl, sl_th, None))
                else:
                    sl_th, sl_jac = sl.bijector.forward_and_jac(sl_z)
                    sl_th = np.asarray(sl_th, dtype=np.float64).ravel()
                    sl_jac = np.asarray(sl_jac, dtype=np.float64)
                    theta[sl.z_start : sl.z_stop] = sl_th
                    if sl_jac.ndim == 2:
                        dtheta_dz[sl.z_start : sl.z_stop] = 1.0
                        custom_vjp_slots.append((sl, sl_th, sl_jac))
                    else:
                        dtheta_dz[sl.z_start : sl.z_stop] = sl_jac.ravel()

        overrides: List[Any] = []
        proj_weight_overrides: List[Any] = []
        proj_length_overrides: List[Any] = []
        neural_ode_weight_overrides: List[Any] = []
        monitor_gain_overrides: List[Any] = []
        monitor_hrf_overrides: List[Any] = []
        monitor_bw_overrides: List[Any] = []
        bw_accum: Dict[int, np.ndarray] = {}

        if override_initial_states is not None:
            init_states = [np.ascontiguousarray(x, dtype=np.float32).copy() for x in override_initial_states]
        elif self.base_x0 is not None:
            init_states = [np.ascontiguousarray(x, dtype=np.float32).copy() for x in self.base_x0]
        else:
            init_states = []

        eff_weights: Dict[int, np.ndarray] = {}
        mult_weight_masks: Dict[int, np.ndarray] = {}

        for sl in self.slots:
            th = theta[sl.z_start : sl.z_stop]
            if sl.kind == "subnet_param":
                vals = np.ascontiguousarray(th, dtype=np.float32)
                overrides.append(
                    _ir.SweepOverrideSpec(
                        _ir.OverrideTarget.SubnetParam,
                        sl.index,
                        sl.sub_idx,
                        sl.node_idx if sl.node_idx >= 0 else -1,
                        0,
                        vals,
                    )
                )
            elif sl.kind == "coupling_param":
                overrides.append(
                    _ir.SweepOverrideSpec(
                        _ir.OverrideTarget.CouplingParam,
                        sl.index,
                        sl.sub_idx,
                        -1,
                        0,
                        [float(th[0])],
                    )
                )
            elif sl.kind == "proj_scale":
                overrides.append(
                    _ir.SweepOverrideSpec(
                        _ir.OverrideTarget.CouplingScale,
                        sl.index,
                        0,
                        -1,
                        0,
                        [float(th[0])],
                    )
                )
            elif sl.kind == "proj_cv":
                for pi_cv in (sl.proj_indices or (sl.index,)):
                    overrides.append(
                        _ir.SweepOverrideSpec(
                            _ir.OverrideTarget.ProjectionCv,
                            pi_cv,
                            0,
                            -1,
                            0,
                            [float(th[0])],
                        )
                    )
            elif sl.kind == "proj_lengths":
                proj_length_overrides.append(
                    _ir.ProjFloatOverride(sl.index, np.ascontiguousarray(th, dtype=np.float32))
                )
            elif sl.kind == "neural_ode_weights":
                neural_ode_weight_overrides.append(
                    _ir.SubnetFloatOverride(sl.index, np.ascontiguousarray(th, dtype=np.float32))
                )
            elif sl.kind == "stim_scale":
                overrides.append(
                    _ir.SweepOverrideSpec(
                        _ir.OverrideTarget.StimScale,
                        sl.index,
                        0,
                        -1,
                        sl.sub_idx,
                        [float(th[0])],
                    )
                )
            elif sl.kind == "proj_weights":
                if sl.spec.weight_mode == "additive":
                    w_eff = sl.base_values + th
                elif sl.spec.weight_mode == "multiplicative":
                    in_range = (th >= -20.0) & (th <= 20.0)
                    w_eff = sl.base_values * np.exp(np.clip(th, -20.0, 20.0))
                    mult_weight_masks[sl.index] = in_range
                else:
                    w_eff = th
                eff_weights[sl.index] = w_eff
                proj_weight_overrides.append(
                    _ir.ProjFloatOverride(sl.index, np.ascontiguousarray(w_eff, dtype=np.float32))
                )
            elif sl.kind == "x0":
                init_states[sl.index] = np.ascontiguousarray(
                    th.reshape(sl.shape), dtype=np.float32
                )
            elif sl.kind == "mon_gain":
                monitor_gain_overrides.append(
                    _ir.MonitorGainOverride(sl.index, np.ascontiguousarray(th, dtype=np.float32))
                )
            elif sl.kind == "mon_hrf":
                monitor_hrf_overrides.append(
                    _ir.MonitorHrfOverride(sl.index, np.ascontiguousarray(th, dtype=np.float64))
                )
            elif sl.kind == "mon_bw_vec":
                bw_accum[sl.index] = np.ascontiguousarray(th, dtype=np.float64).copy()
            elif sl.kind == "mon_bw_field":
                if sl.index not in bw_accum:
                    ms = self.mon_specs[sl.index]
                    bp0 = (
                        np.asarray(ms.bw_params, dtype=np.float64)
                        if len(ms.bw_params) == 10
                        else np.array([d for _, d in _BW_PARAM_DEFAULTS], dtype=np.float64)
                    )
                    bw_accum[sl.index] = bp0.copy()
                bw_accum[sl.index][sl.sub_idx] = float(th[0])

        for mi, bp_vec in bw_accum.items():
            monitor_bw_overrides.append(_ir.MonitorBwOverride(mi, bp_vec))

        if self._codim3_slots_by_subnet:
            derived_recompute: List[Any] = [
                dr for dr in self.derived_recompute if not dr.has_codim3_arc
            ]
            for si, arc_slots in sorted(self._codim3_slots_by_subnet.items()):
                arc_vec = self._codim3_base_arcs[si].copy()
                for asl in arc_slots:
                    arc_vec[asl.sub_idx] = float(theta[asl.z_start])
                derived_recompute.append(
                    _ir.DerivedRecomputeSpec(
                        subnet_idx=si,
                        nu=0,
                        nv=0,
                        corrected_d_p=False,
                        has_codim3_arc=True,
                        codim3_arc=arc_vec.tolist(),
                    )
                )
        else:
            derived_recompute = list(self.derived_recompute)

        return {
            "theta": theta,
            "dtheta_dz": dtheta_dz,
            "overrides": overrides,
            "proj_weight_overrides": proj_weight_overrides,
            "proj_length_overrides": proj_length_overrides,
            "neural_ode_weight_overrides": neural_ode_weight_overrides,
            "monitor_gain_overrides": monitor_gain_overrides,
            "monitor_hrf_overrides": monitor_hrf_overrides,
            "monitor_bw_overrides": monitor_bw_overrides,
            "derived_recompute": derived_recompute,
            "initial_states": init_states,
            "eff_weights": eff_weights,
            "mult_weight_masks": mult_weight_masks,
            "custom_vjp_slots": custom_vjp_slots,
        }

    def pullback_theta_grad(
        self, grad_theta: np.ndarray, unpacked: Dict[str, Any]
    ) -> np.ndarray:
        """Pull back a theta-space gradient vector to unconstrained ``z``."""
        g_th = np.asarray(grad_theta, dtype=np.float64).ravel()
        grad_z = np.ascontiguousarray(g_th * unpacked["dtheta_dz"], dtype=np.float64)
        for sl, sl_th, sl_jac in unpacked.get("custom_vjp_slots", ()):
            g_slice = g_th[sl.z_start : sl.z_stop]
            if type(sl.bijector).vjp is Bijector.vjp and sl_jac is not None:
                grad_z[sl.z_start : sl.z_stop] = sl_jac.T @ g_slice
            else:
                grad_z[sl.z_start : sl.z_stop] = sl.bijector.vjp(sl_th, g_slice)
        return grad_z

    def pack_grad_z(
        self,
        adj_res: Any,
        unpacked: Dict[str, Any],
        *,
        prior_theta_grad: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        grad_theta = (
            np.zeros(self.dim, dtype=np.float64)
            if prior_theta_grad is None
            else np.asarray(prior_theta_grad, dtype=np.float64).copy()
        )
        eff_weights = unpacked["eff_weights"]
        mult_weight_masks = unpacked.get("mult_weight_masks", {})

        for sl in self.slots:
            g_sl = grad_theta[sl.z_start : sl.z_stop]
            if sl.kind == "subnet_param":
                mat = np.asarray(adj_res.grad_subnet_params[sl.index], dtype=np.float64)
                if sl.node_idx == -1:
                    g_sl[0] += float(np.sum(mat[:, sl.sub_idx]))
                elif sl.node_idx == -2:
                    g_sl[:] += mat[:, sl.sub_idx]
                else:
                    g_sl[0] += float(mat[sl.node_idx, sl.sub_idx])
            elif sl.kind == "codim3_arc":
                g_sl[0] += float(adj_res.grad_codim3_arcs[sl.index][sl.sub_idx])
            elif sl.kind == "coupling_param":
                g_sl[0] += float(adj_res.grad_coupling_params[sl.index][sl.sub_idx])
            elif sl.kind == "proj_scale":
                g_sl[0] += float(adj_res.grad_coupling_scale[sl.index])
            elif sl.kind == "proj_cv":
                for pi_cv in (sl.proj_indices or (sl.index,)):
                    g_sl[0] += float(adj_res.grad_proj_cv[pi_cv])
            elif sl.kind == "proj_lengths":
                g_sl[:] += np.asarray(adj_res.grad_proj_lengths[sl.index], dtype=np.float64)
            elif sl.kind == "neural_ode_weights":
                g_sl[:] += np.asarray(
                    adj_res.grad_neural_ode_weights[sl.index], dtype=np.float64
                )
            elif sl.kind == "stim_scale":
                g_sl[0] += float(adj_res.grad_stim_scales[sl.index][sl.sub_idx])
            elif sl.kind == "proj_weights":
                gw = np.asarray(adj_res.grad_proj_weights[sl.index], dtype=np.float64)
                if sl.spec.weight_mode == "multiplicative":
                    gw = gw * eff_weights[sl.index]
                    if sl.index in mult_weight_masks:
                        gw = gw * mult_weight_masks[sl.index]
                g_sl[:] += gw
            elif sl.kind == "x0":
                g_sl[:] += np.asarray(
                    adj_res.grad_initial_states[sl.index], dtype=np.float64
                ).ravel()
            elif sl.kind == "mon_gain":
                g_sl[:] += np.asarray(
                    adj_res.grad_monitor_gain[sl.index], dtype=np.float64
                ).ravel()
            elif sl.kind == "mon_hrf":
                g_sl[:] += np.asarray(adj_res.grad_monitor_hrf[sl.index], dtype=np.float64).ravel()
            elif sl.kind == "mon_bw_vec":
                g_sl[:] += np.asarray(
                    adj_res.grad_monitor_bw_params[sl.index], dtype=np.float64
                ).ravel()
            elif sl.kind == "mon_bw_field":
                g_sl[0] += float(adj_res.grad_monitor_bw_params[sl.index][sl.sub_idx])

        return self.pullback_theta_grad(grad_theta, unpacked)

    def params_dict(self, theta: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for sl in self.slots:
            if sl.kind == "horseshoe_aux":
                continue
            val = np.asarray(theta[sl.z_start : sl.z_stop], dtype=np.float64)
            out[sl.spec.path] = (
                val.reshape(sl.shape).copy() if sl.shape != (1,) else val.copy()
            )
        return out

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        rows = []
        for sl in self.slots:
            rows.append(
                (
                    sl.spec.path,
                    sl.kind,
                    str(sl.shape),
                    type(sl.bijector).__name__,
                    f"[{sl.z_start}:{sl.z_stop}]",
                )
            )
        slot_table = DetailTable(
            headers=("path", "kind", "shape", "bijector", "z-slice"),
            rows=tuple(rows),
        )
        details: Dict[str, Any] = {
            "dim(z)": self.dim,
            "slots": len(self.slots),
            "resolved_slots": slot_table,
        }
        return VisualBlock(
            "single",
            (),
            names="ParamLayout",
            subtitles=f"dim={self.dim}, {len(self.slots)} slots",
            details=details,
            status="neutral",
        )


class FitParamsCatalog(ParamsCatalog):
    """Structured parameter catalog for ``tvb.simulator.fit`` (alias of :class:`ParamsCatalog`)."""

    def __init__(
        self,
        data: Mapping[str, List[str]],
        *,
        annotations: Optional[Mapping[str, str]] = None,
        section_notes: Optional[Mapping[str, str]] = None,
        title: str = "Available fit parameters",
    ):
        super().__init__(
            data,
            annotations=annotations,
            section_notes=section_notes,
            title=title,
        )


def available_fit_params(
    model_or_sim: Any,
    *,
    monitors: Optional[Sequence[Any]] = None,
    subnet_monitors: Optional[Dict[str, Sequence[Any]]] = None,
    for_shooting: bool = False,
) -> FitParamsCatalog:
    """List valid differentiable :class:`FitParameter` paths for *model_or_sim*.

    Accepts a classic ``tvb.simulator.Simulator``, a Mosaic ``NetworkSet``, a
    ``mosaic.Simulator``, a :class:`FitProblem`, or a :class:`ShootingProblem`.
    Returns a :class:`FitParamsCatalog` (a ``dict`` subclass that pretty-prints
    with parenthetical notes via ``print(catalog)`` or ``catalog.pretty()``).
    """
    from tvb.simulator.backend.cpp.ir_adapters import (
        lower_classic_simulator,
        lower_mosaic_network,
    )
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    from .problem import FitProblem
    from .shooting import ShootingProblem

    recorder_names: Dict[str, int] = {}
    eff_shooting = bool(for_shooting)
    if isinstance(model_or_sim, ShootingProblem):
        eff_shooting = True
        prob_src = model_or_sim.base_problem
        net_spec = prob_src.net_spec
        mon_specs = prob_src.mon_specs
        recorder_names = dict(getattr(prob_src.layout, "recorder_names", {}) or {})
    elif isinstance(model_or_sim, FitProblem):
        prob_src = model_or_sim
        net_spec = prob_src.net_spec
        mon_specs = prob_src.mon_specs
        recorder_names = dict(getattr(prob_src.layout, "recorder_names", {}) or {})
    elif isinstance(model_or_sim, ClassicSimulator):
        if subnet_monitors is not None:
            raise ValueError(
                "subnet_monitors is only supported for Mosaic NetworkSet / Simulator, not classic Simulator"
            )
        sim = model_or_sim
        if getattr(sim, "current_state", None) is None or getattr(sim, "history", None) is None:
            sim.configure()
        net_spec, mon_specs, _ = _lower_classic_sim_compat(
            sim,
            monitors=monitors,
            n_steps=1,
            profile=_ir.ScientificProfile.ClassicCompat,
            coupling_schedule=_ir.CouplingStageMode.OncePerStep,
        )
    else:
        if isinstance(model_or_sim, MosaicSimulator):
            msim = model_or_sim
            if not getattr(msim, "_configured", False):
                msim.configure()
            nets = msim.nets
            mons = list(monitors) if monitors is not None else list(msim.monitors)
        else:
            if not hasattr(model_or_sim, "subnets"):
                raise TypeError(
                    f"available_fit_params() expected a NetworkSet, mosaic.Simulator, "
                    f"classic Simulator, FitProblem, or ShootingProblem, got {type(model_or_sim).__name__}."
                )
            nets = model_or_sim
            mons = list(monitors) if monitors is not None else []
        eff_sm = subnet_monitors
        if eff_sm is None and any(getattr(sn, "monitors", None) for sn in nets.subnets):
            eff_sm = {
                sn.name: [rec.monitor for rec in sn.monitors]
                for sn in nets.subnets
                if sn.monitors
            }
        net_spec, mon_specs = lower_mosaic_network(
            nets,
            monitors=mons if mons else None,
            profile=_ir.ScientificProfile.UnifiedV2,
            coupling_schedule=_ir.CouplingStageMode.OncePerStep,
            nstep=1,
            subnet_monitors=eff_sm,
        )
        rec_idx = len(mons) if mons else 0
        if eff_sm:
            for sn_py in nets.subnets:
                for ri, _ in enumerate(eff_sm.get(sn_py.name, ())):
                    recorder_names[f"{sn_py.name}_{ri}"] = rec_idx
                    rec_idx += 1

    annotations: Dict[str, str] = {}
    section_notes: Dict[str, str] = {}

    model_paths: List[str] = []
    stim_paths: List[str] = []
    raw_x0_paths: List[str] = (
        ["x0"] if len(net_spec.subnets) == 1 else [f"x0.{sn.name}" for sn in net_spec.subnets]
    )
    if eff_shooting:
        x0_paths = []
        section_notes["initial_state"] = "(omitted: x0 is managed automatically per window by ShootingProblem)"
    else:
        x0_paths = raw_x0_paths
        for xp in x0_paths:
            annotations[xp] = "FitProblem only; auto-managed per window in ShootingProblem"

    has_any_stimuli = any(len(sn.stimuli) > 0 for sn in net_spec.subnets)
    for sn in net_spec.subnets:
        node_spec = getattr(sn, "neural_ode", None)
        if node_spec is not None:
            wpath = f"{sn.name}.weights"
            model_paths.append(wpath)
            annotations[wpath] = f"NeuralODE MLP weights ({len(node_spec.weights)} params)"
            pnames_n = list(node_spec.parm_names)
            if not pnames_n and int(node_spec.n_parm) > 0:
                pnames_n = [f"p{k}" for k in range(int(node_spec.n_parm))]
            for pname in pnames_n:
                model_paths.append(f"{sn.name}.{pname}")
        else:
            minfo = (
                _ir.find_model_by_id(sn.model_id)
                if sn.model_id >= 0
                else _ir.find_model_by_name(sn.model_name)
            )
            seen_sn_params = set()
            if minfo is not None:
                for pname in minfo.parm_names:
                    if _ir.is_discrete_param(minfo.id, pname):
                        continue
                    if sn.model_name == "EpileptorCodim3SlowMod" and pname in _CODIM3_SLOWMOD_UNSUPPORTED:
                        continue
                    seen_sn_params.add(pname)
                    mpath = f"{sn.name}.{pname}"
                    model_paths.append(mpath)
                    if _ir.find_model_by_name(sn.model_name) is not None:
                        pclass = _ir.classify_sweep_param(sn.model_name, pname)
                        if pclass == _ir.SweepParamClass.DerivedRecompute:
                            annotations[mpath] = "derived recompute"
            if sn.model_name == "EpileptorCodim3":
                for arc_p in _CODIM3_ARC_NAMES:
                    if arc_p not in seen_sn_params:
                        apath = f"{sn.name}.{arc_p}"
                        model_paths.append(apath)
                        annotations[apath] = "great-arc"
        if not eff_shooting:
            for st_i in range(len(sn.stimuli)):
                spath = f"{sn.name}.stim.{st_i}.scale"
                stim_paths.append(spath)
                annotations[spath] = "FitProblem only; stimulus amplitude"
            if len(sn.stimuli) == 1:
                spath = f"{sn.name}.stim.scale"
                stim_paths.append(spath)
                annotations[spath] = "FitProblem only; stimulus amplitude"

    if not eff_shooting and len(net_spec.subnets) == 1 and len(net_spec.subnets[0].stimuli) == 1:
        stim_paths.append("stim.scale")
        annotations["stim.scale"] = "FitProblem only; stimulus amplitude"
        stim_paths.append("stimulus.scale")
        annotations["stimulus.scale"] = "FitProblem only; stimulus amplitude"

    if eff_shooting and has_any_stimuli:
        section_notes["stimulus"] = "(omitted: time-dependent stimuli unsupported in ShootingProblem)"

    model_hints = ["per_node=True or '<param>[i]' supported"]
    if len(net_spec.subnets) == 1:
        model_hints.append("'model.<param>' alias accepted")
    section_notes["model"] = "[note: " + "; ".join(model_hints) + "]"

    proj_paths: List[str] = []
    coupling_aliases: Set[str] = set()
    inter_projs = [i for i, pr in enumerate(net_spec.projections) if int(pr.src_subnet) != int(pr.tgt_subnet)]
    len_projs = [
        i for i, pr in enumerate(net_spec.projections)
        if len(pr.lengths) > 0 and bool(np.any(np.asarray(pr.lengths) != 0))
    ]
    for pr in net_spec.projections:
        cname = _COUPLING_KIND_TO_NAME.get(pr.coupling_kind)
        if cname:
            for (c_cls, attr), _idx in sorted(_IR_CFUN_ATTR_TO_IDX.items(), key=lambda kv: kv[1]):
                if c_cls == cname:
                    if (
                        cname == "PreSigmoidal"
                        and _idx == 5
                        and (
                            pr.coupling_kind == _ir.CouplingKind.PreSigmoidal
                            or _idx >= len(pr.coupling_params)
                        )
                    ):
                        continue
                    proj_paths.append(f"{pr.name}.{attr}")
        proj_paths.append(f"{pr.name}.scale")
        wpath = f"{pr.name}.weights"
        proj_paths.append(wpath)
        annotations[wpath] = "sparse CSR edges"
        if len(pr.lengths) > 0 and bool(np.any(np.asarray(pr.lengths) != 0)):
            cvp = f"{pr.name}.cv"
            proj_paths.append(cvp)
            annotations[cvp] = "CubicHermite delays"
            if float(pr.cv) > 0.0:
                lp = f"{pr.name}.lengths"
                proj_paths.append(lp)
                annotations[lp] = "CubicHermite delays"

    # Add unambiguous bare coupling / conduction_speed aliases matching sweep conventions
    def _cfun_supports(pr_obj, a_name: str) -> bool:
        c_nm = _COUPLING_KIND_TO_NAME.get(pr_obj.coupling_kind)
        if not c_nm or (c_nm, a_name) not in _IR_CFUN_ATTR_TO_IDX:
            return False
        a_idx = _IR_CFUN_ATTR_TO_IDX[(c_nm, a_name)]
        if (
            c_nm == "PreSigmoidal"
            and a_idx == 5
            and (
                pr_obj.coupling_kind == _ir.CouplingKind.PreSigmoidal
                or a_idx >= len(pr_obj.coupling_params)
            )
        ):
            return False
        return True

    for alias, spec in _NAMED_PARAM_ALIASES.items():
        a_attr = spec["attr"]
        cand_inter = [
            i for i in inter_projs
            if _cfun_supports(net_spec.projections[i], a_attr)
        ]
        cand_all = [
            i for i, pr in enumerate(net_spec.projections)
            if _cfun_supports(pr, a_attr)
        ]
        if len(cand_inter) == 1 or (len(cand_inter) == 0 and len(cand_all) == 1):
            coupling_aliases.add(alias)
    if len(len_projs) >= 1:
        coupling_aliases.update(("cv", "conduction_speed"))
        cv_note = (
            "CubicHermite delays"
            if len(len_projs) == 1
            else "CubicHermite delays; broadcasts across delayed projections"
        )
        annotations["cv"] = cv_note
        annotations["conduction_speed"] = cv_note

    if len(net_spec.projections) == 1:
        section_notes["projection"] = "[note: single-projection 'coupling.<attr>' aliases also accepted]"

    rec_by_idx: Dict[int, List[str]] = {}
    for rname, ridx in recorder_names.items():
        rec_by_idx.setdefault(int(ridx), []).append(rname)

    mon_paths: List[str] = []
    bw_fields = [name for name, _ in _BW_PARAM_DEFAULTS]
    omitted_hemo = False
    has_hemo = False
    for mi, ms in enumerate(mon_specs):
        prefixes = [f"mon.{mi}"] + rec_by_idx.get(mi, [])
        if ms.kind in _PROJECTION_MON_KINDS and int(ms.n_sensors) > 0 and len(ms.gain) > 0:
            for pref in prefixes:
                gpath = f"{pref}.gain"
                mon_paths.append(gpath)
                annotations[gpath] = "sensor lead-field"
        elif ms.kind in _BOLD_MON_KINDS and len(ms.hrf_kernel) > 0:
            if eff_shooting:
                omitted_hemo = True
            else:
                has_hemo = True
                for pref in prefixes:
                    hpath = f"{pref}.hrf"
                    mon_paths.append(hpath)
                    annotations[hpath] = "HRF kernel; FitProblem only"
        elif ms.kind == _ir.MonitorKind.BalloonWindkessel:
            if eff_shooting:
                omitted_hemo = True
            else:
                has_hemo = True
                for pref in prefixes:
                    bpath = f"{pref}.bw"
                    mon_paths.append(bpath)
                    annotations[bpath] = "all 10 BW fields; FitProblem only"
                    for bf in bw_fields:
                        mon_paths.append(f"{pref}.bw.{bf}")

    if omitted_hemo:
        section_notes["monitor"] = "(omitted Bold/BalloonWindkessel: stateful hemodynamics are FitProblem-only)"
    elif has_hemo:
        section_notes["monitor"] = "[bw/hrf: FitProblem only; stateful hemodynamics unsupported in ShootingProblem]"

    title = (
        "Available fit parameters (ShootingProblem)"
        if eff_shooting
        else "Available fit parameters"
    )
    return FitParamsCatalog(
        {
            "coupling": sorted(coupling_aliases),
            "projection": proj_paths,
            "model": model_paths,
            "stimulus": stim_paths,
            "initial_state": x0_paths,
            "monitor": mon_paths,
        },
        annotations=annotations,
        section_notes=section_notes,
        title=title,
    )
