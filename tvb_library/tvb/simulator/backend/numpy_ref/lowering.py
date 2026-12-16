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

"""Lowering of configured mosaic/classic simulators into a plain-dict IR consumed by the emitter."""

from __future__ import annotations

import keyword
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._exprs import (
    _MATH_NAMES,
    _broadcast_nsig,
    _iround,
    _plain_equation,
    _translate_expr,
    _validate_helper_signature,
)


# ===========================================================================
# Local coupling wiring table (mirrors dfungen._LOCAL_COUPLING_SPEC)
# ===========================================================================

# Each entry: (sources, wiring_dict)
# sources: list of ("svar", idx) | ("diff", idx_a, idx_b) | ("larter_qv", 0)
_LOCAL_COUPLING_WIRING: Dict[str, Tuple[List[Tuple[Any, ...]], Dict[str, Any]]] = {
    "Linear": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
    "Generic2dOscillator": ([("svar", 0)], {"post_add_dx": {"V": "(d * tau * lc_0)"}}),
    "Kuramoto": ([("svar", 0)], {"post_add_dx": {"theta": "sin(lc_0)"}}),
    "SupHopf": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
    "ReducedWongWang": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
    "ReducedWongWangExcInh": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
    "DecoBalancedExcInh": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
    "WilsonCowan": ([("svar", 0), ("svar", 1)], {"add_param": {"P": "(lc_0 + lc_1)", "Q": "(lc_0 + lc_1)"}}),
    "JansenRit": ([("diff", 1, 2)], {"add_cvar": {0: "lc_0"}}),
    "ZetterbergJansen": ([("svar", 10)], {"add_cvar": {0: "lc_0"}}),
    "Epileptor": ([("svar", 0)], {"add_param": {"Iext": "lc_0"}}),
    "Epileptor2D": ([("svar", 0)], {"add_param": {"Iext": "lc_0"}}),
    "EpileptorRestingState": (
        [("svar", 0), ("svar", 6)],
        {"add_param": {"Iext": "lc_0"}, "post_add_dx": {"x_rs": "(d_rs * tau_rs * lc_1)"}},
    ),
    "KIonEx": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
    "LarterBreakspear": ([("larter_qv", 0)], {"svar_subst": {"V": {"QV": "(QV + lc_0)"}}}),
    "ReducedSetFitzHughNagumo": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
    "ReducedSetHindmarshRose": ([("svar", 0)], {"add_cvar": {0: "lc_0"}}),
}


# ===========================================================================
# Lowering: mosaic OR classic Simulator -> plain Python IR dicts
# ===========================================================================

def _is_classic_simulator(sim: Any) -> bool:
    return hasattr(sim, "connectivity") and hasattr(sim, "model") and not hasattr(sim, "nets")


def _ensure_configured(sim: Any) -> None:
    """Configure an unconfigured mosaic or classic ``Simulator`` without clobbering state."""
    if _is_classic_simulator(sim):
        if getattr(sim, "current_state", None) is None or getattr(sim, "history", None) is None:
            sim.configure()
    elif not getattr(sim, "_configured", False) and hasattr(sim, "configure"):
        sim.configure()


_RESERVED_SUBNET_NAMES = frozenset({
    "step", "pad", "obs", "c_obs", "n_steps", "initial_state",
    "np", "Path", "simulate", *_MATH_NAMES,
})


def _sanitize_subnet_name(raw_name: str, used: Set[str]) -> str:
    """Map an arbitrary ``Subnetwork.name`` to a unique safe Python identifier."""
    cand = re.sub(r"\W", "_", str(raw_name), flags=re.ASCII)
    if not cand or cand[0].isdigit() or cand.startswith("__") or not cand.isidentifier():
        cand = f"sn_{cand}"
    if keyword.iskeyword(cand) or cand in _RESERVED_SUBNET_NAMES:
        cand = f"{cand}_"
    base = cand
    suffix = 1
    while cand in used or keyword.iskeyword(cand) or cand in _RESERVED_SUBNET_NAMES:
        cand = f"{base}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _clean_bound(v: Any) -> Optional[float]:
    """Return finite float bound, or ``None`` for infinities / float64-max sentinels."""
    if v is None:
        return None
    f = float(v)
    if not np.isfinite(f) or abs(f) >= np.finfo(np.float64).max * 0.99:
        return None
    return f


def _extract_mt_state(
    noise_obj: Any,
    seed: int,
    ntau: float,
    init_eta: Optional[np.ndarray],
    rng_mode: str,
) -> Optional[Tuple[Any, ...]]:
    """Return captured MT19937 state if ``random_stream`` advanced past its initial seed."""
    rs = getattr(noise_obj, "random_stream", None)
    if rng_mode != "numpy" or rs is None:
        return None
    probe = np.random.RandomState(seed)  # NOSONAR(S6711) - probes legacy TVB RandomState
    if ntau > 0.0 and init_eta is not None:
        probe.normal(size=init_eta.shape)
    cur_st = rs.get_state()
    prb_st = probe.get_state()
    same_mt = (
        np.array_equal(cur_st[1], prb_st[1])
        and cur_st[2] == prb_st[2]
        and cur_st[3] == prb_st[3]
        and cur_st[4] == prb_st[4]
    )
    return None if same_mt else cur_st


def _lower_noise_obj(
    integ: Any,
    model: Any,
    n_nodes: int,
    rng_mode: str,
    *,
    classic_broadcast: bool = False,
) -> Optional[Dict[str, Any]]:
    from tvb.simulator import integrators as tvb_integ
    from tvb.simulator import noise as tvb_noise

    if not isinstance(integ, tvb_integ.IntegratorStochastic):
        return None
    n = integ.noise
    if not isinstance(n, (tvb_noise.Additive, tvb_noise.Multiplicative)):
        raise NotImplementedError(f"Unsupported noise class {type(n).__name__}")
    n_svar = len(model.state_variables)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_mask = getattr(model, "state_variable_mask", None)
    nsig_full = _broadcast_nsig(
        n.nsig, n_svar, n_nodes, n_modes, sv_mask=sv_mask, classic_broadcast=classic_broadcast
    )
    ntau = float(np.asarray(getattr(n, "ntau", 0.0), dtype=float).ravel()[0])
    seed = int(getattr(n, "noise_seed", 42))

    mul_expr, mul_params = None, {}
    if isinstance(n, tvb_noise.Multiplicative):
        eq = getattr(n, "b", None)
        mul_expr, mul_params = ("x", {}) if eq is None else _plain_equation(eq, var_name="x")

    init_eta = getattr(n, "_eta", None)
    if init_eta is not None:
        init_eta = np.asarray(init_eta, dtype=np.float64).copy()

    # Check if random_stream was stepped beyond fresh seed (+ optional init_eta draw),
    # e.g. by classic Simulator._configure_history padding short initial_conditions.
    mt_state = _extract_mt_state(n, seed, ntau, init_eta, rng_mode)

    return {
        "kind": "multiplicative" if isinstance(n, tvb_noise.Multiplicative) else "additive",
        "nsig_full": nsig_full,
        "nsig_scalar": float(nsig_full.ravel()[0]) if np.all(nsig_full == nsig_full.ravel()[0]) else None,
        "ntau": ntau,
        "seed": seed,
        "rng_mode": rng_mode,
        "mul_expr": mul_expr,
        "mul_params": mul_params,
        "init_eta": init_eta,
        "mt_state": mt_state,
    }


# integrator class -> name of the emitted step function
_INTEGRATORS = {
    "EulerDeterministic": "euler",
    "EulerStochastic": "euler",
    "HeunDeterministic": "heun",
    "HeunStochastic": "heun",
    "RungeKutta4thOrderDeterministic": "rk4",
    "Identity": "identity",
}


def _is_neural_ode(model: Any) -> bool:
    """Duck-typed so this module has no hard dependency on ``tvb.simulator.models.neural_ode``."""
    return type(model).__name__ == "NeuralODE" and hasattr(model, "unpack_layers")


def _lower_neural_ode(model: Any, n_nodes: int) -> Dict[str, Any]:
    """Lower a trained ``NeuralODE`` model: layer weights, activation, normalisation, parameters."""
    act = str(model.activation)
    if act not in ("tanh", "silu", "leaky_relu", "softplus", "elu"):
        raise NotImplementedError(f"NeuralODE activation {act!r} is not supported")
    layers = [(np.asarray(w, np.float64), np.asarray(b, np.float64)) for w, b in model.unpack_layers()]

    def opt(a):
        return None if a is None else np.asarray(a, np.float64).ravel()

    # the model applies each normalisation only when *both* of its halves are set
    in_mean, in_inv = (opt(model.in_mean), opt(model.in_inv_std)) if (
        model.in_mean is not None and model.in_inv_std is not None) else (None, None)
    o_scale, o_bias = (opt(model.out_scale), opt(model.out_bias)) if (
        model.out_scale is not None and model.out_bias is not None) else (None, None)
    names = list(model.param_names)
    params = (np.asarray(model.pack_conditioning_params(n_nodes), np.float64).T
              if names else np.zeros((0, n_nodes)))
    return {
        "layers": layers,
        "layer_dims": tuple(int(d) for d in model.layer_dims),
        "activation": act,
        "leaky_slope": float(model.leaky_slope),
        "n_cvar": int(model.n_cvar),
        "n_lc": int(model.n_lc_channels),
        "in_mean": in_mean,
        "in_inv_std": in_inv,
        "out_scale": o_scale,
        "out_bias": o_bias,
        "param_names": names,
        "params": params,
    }


def _validate_model_and_integ(
    name: str, model: Any, integ: Any, dt0: float
) -> Tuple[str, bool, float, int]:
    scheme = type(integ).__name__
    if scheme not in _INTEGRATORS:
        raise NotImplementedError(
            f"Unsupported integrator {scheme} (supported: {', '.join(_INTEGRATORS)})"
        )
    is_nn = _is_neural_ode(model)
    if not is_nn and not getattr(model, "state_variable_dfuns", None):
        raise NotImplementedError(
            f"Model {type(model).__name__} defines its dynamics in Python code, not as "
            "state_variable_dfuns expressions, so it cannot be emitted"
        )
    try:
        nonint = bool(getattr(model, "has_nonint_vars", False))
    except TypeError:  # unconfigured model: mask not yet derived
        nonint = False
    if nonint:
        raise NotImplementedError(f"Model {type(model).__name__} has non-integrated state variables")

    dt = float(integ.dt)
    cadence_k = int(round(dt / dt0))
    if cadence_k < 1 or not np.isclose(dt, cadence_k * dt0, rtol=1e-9, atol=1e-12):
        raise ValueError(f"Subnetwork '{name}' dt={dt} is not an integer multiple of dt0={dt0}")
    return scheme, is_nn, dt, cadence_k


def _lower_model_params(
    model: Any, model_name: str, is_nn: bool
) -> List[Tuple[str, np.ndarray, bool]]:
    if is_nn:
        return []
    defaults = type(model)()
    param_names = list(model.global_parameter_names) + [
        p for p in getattr(model, "spatial_parameter_names", ())
        if p not in model.global_parameter_names
    ]
    params: List[Tuple[str, np.ndarray, bool]] = []
    for pname in param_names:
        try:
            val = np.asarray(getattr(model, pname), dtype=float)
            dflt = np.asarray(getattr(defaults, pname), dtype=float)
        except (AttributeError, TypeError, ValueError) as exc:
            raise NotImplementedError(
                f"{model_name}: parameter {pname!r} is not a plain numeric attribute ({exc})"
            ) from exc
        changed = val.shape != dflt.shape or not np.array_equal(val, dflt)
        params.append((pname, val, changed))
    return params


def _lower_derived_matrices(
    model: Any, n_modes: int, is_combined: bool
) -> Tuple[List[Tuple[str, np.ndarray]], List[Tuple[str, np.ndarray]], List[Tuple[str, str, str]]]:
    derived_vecs: List[Tuple[str, np.ndarray]] = []
    derived_mats: List[Tuple[str, np.ndarray]] = []
    derived_ops: List[Tuple[str, str, str]] = []
    if not is_combined:
        return derived_vecs, derived_mats, derived_ops
    raw_ops = getattr(model, "derived_matrix_ops", None) or ()
    mat_names = {op[1] for op in raw_ops}
    for dn in getattr(model, "derived_matrix_names", None) or ():
        val = np.asarray(getattr(model, dn), dtype=float)
        if dn in mat_names:
            derived_mats.append((dn, val.reshape(n_modes, n_modes)))
        else:
            derived_vecs.append((dn, val.ravel()))
    derived_ops = [tuple(op) for op in raw_ops]
    return derived_vecs, derived_mats, derived_ops


def _lower_local_coupling(
    model_name: str,
    svars: List[str],
    is_nn: bool,
    nn: Optional[Dict[str, Any]],
    local_matrix: Optional[Any],
) -> Tuple[Optional[np.ndarray], List[Tuple[Any, ...]], Dict[str, Any]]:
    if is_nn and nn is not None and nn["n_lc"] == 0:
        # this network has no local-coupling inputs, so it ignores any surface kernel
        return None, [], {}
    if local_matrix is None or np.isscalar(local_matrix):
        return None, [], {}
    lc_dense = local_matrix.toarray() if hasattr(local_matrix, "toarray") else np.asarray(local_matrix, dtype=float)
    if not np.count_nonzero(lc_dense):
        return None, [], {}
    lc_mat = lc_dense.astype(np.float64)
    if is_nn and nn is not None:  # channel l sees state variable l (or 0 when l >= n_svar)
        return lc_mat, [("svar", l if l < len(svars) else 0) for l in range(nn["n_lc"])], {}
    if model_name in _LOCAL_COUPLING_WIRING:
        lc_sources, lc_wiring = _LOCAL_COUPLING_WIRING[model_name]
        return lc_mat, lc_sources, lc_wiring
    raise NotImplementedError(f"Local coupling not wired for model {model_name}")


def _lower_dfun_expressions(
    model: Any,
    is_nn: bool,
    is_combined: bool,
    lc_mat: Optional[np.ndarray],
    lc_wiring: Dict[str, Any],
) -> Tuple[List[Tuple[str, str, str]], Dict[str, str], List[Tuple[str, str]]]:
    if is_nn:
        return [], {}, []
    raw_helpers = getattr(model, "dfun_helpers", None) or ()
    helpers: List[Tuple[str, str, str]] = []
    seen_helpers: Set[str] = set()
    for hn, hargs, hbody in raw_helpers:
        _validate_helper_signature(hn, hargs)
        seen_helpers.add(hn)
        helpers.append((
            hn,
            hargs,
            _translate_expr(hbody, strip_mode=is_combined, allowed_calls=seen_helpers),
        ))

    dfuns: Dict[str, str] = {}
    svar_subst = lc_wiring.get("svar_subst", {}) if lc_mat is not None else {}
    post_add_dx = lc_wiring.get("post_add_dx", {}) if lc_mat is not None else {}
    for k, expr_s in model.state_variable_dfuns.items():
        tr = _translate_expr(
            expr_s, rename=svar_subst.get(k), strip_mode=is_combined, allowed_calls=seen_helpers
        )
        if k in post_add_dx:
            tr = f"({tr}) + {post_add_dx[k]}"
        dfuns[k] = tr

    intermediates = [
        (k, _translate_expr(v, strip_mode=is_combined, allowed_calls=seen_helpers))
        for k, v in (getattr(model, "dfun_intermediates", None) or ())
    ]
    return helpers, dfuns, intermediates


def _lower_bounds_from_array(
    svb: Any, b_idx: Any, svars: List[str]
) -> Dict[int, Tuple[Optional[float], Optional[float]]]:
    bounds: Dict[int, Tuple[Optional[float], Optional[float]]] = {}
    svb_arr = np.asarray(svb, dtype=object)
    use_b_idx = b_idx is not None and len(b_idx) == svb_arr.shape[0]
    for j in range(svb_arr.shape[0]):
        sv_i = int(b_idx[j]) if use_b_idx else j
        if 0 <= sv_i < len(svars):
            bnd = svb_arr[j]
            lo, hi = _clean_bound(bnd[0]), _clean_bound(bnd[1])
            if lo is not None or hi is not None:
                bounds[sv_i] = (lo, hi)
    return bounds


def _lower_bounds_from_dict(
    svb: Dict[str, Any], svars: List[str]
) -> Dict[int, Tuple[Optional[float], Optional[float]]]:
    bounds: Dict[int, Tuple[Optional[float], Optional[float]]] = {}
    for sv_name, bnd in svb.items():
        if sv_name in svars:
            lo, hi = _clean_bound(bnd[0]), _clean_bound(bnd[1])
            if lo is not None or hi is not None:
                bounds[svars.index(sv_name)] = (lo, hi)
    return bounds


def _lower_bounds_and_clamps(
    model: Any, integ: Any, svars: List[str]
) -> Tuple[Dict[int, Tuple[Optional[float], Optional[float]]], List[Tuple[int, np.ndarray]]]:
    svb = getattr(integ, "state_variable_boundaries", None)
    b_idx = getattr(integ, "bounded_state_variable_indices", None) if svb is not None else None
    if svb is None:
        svb = getattr(model, "state_variable_boundaries", None)
    if isinstance(svb, dict):
        bounds = _lower_bounds_from_dict(svb, svars)
    elif svb is not None:
        bounds = _lower_bounds_from_array(svb, b_idx, svars)
    else:
        bounds = {}

    clamps: List[Tuple[int, np.ndarray]] = []
    c_idx = getattr(integ, "clamped_state_variable_indices", None)
    c_val = getattr(integ, "clamped_state_variable_values", None)
    if c_idx is not None and len(c_idx) > 0 and c_val is not None:
        c_val_arr = np.asarray(c_val, dtype=float)
        for j, sv_i in enumerate(np.atleast_1d(c_idx)):
            clamps.append((int(sv_i), c_val_arr[j]))
    return bounds, clamps


def _lower_model_and_integ(
    *,
    idx: int,
    name: str,
    orig_name: Optional[str] = None,
    model: Any,
    integ: Any,
    n_nodes: int,
    dt0: float,
    rng_mode: str,
    node_indices: Optional[List[int]],
    local_matrix: Optional[Any],
    surface_region_mapping: Optional[np.ndarray],
    n_rois: int,
    classic_broadcast: bool = False,
) -> Dict[str, Any]:
    scheme, is_nn, dt, cadence_k = _validate_model_and_integ(name, model, integ, dt0)
    n_modes = int(getattr(model, "number_of_modes", 1))
    is_combined = getattr(model, "dfun_mode", None) == "combined"
    model_name = type(model).__name__

    nn = _lower_neural_ode(model, n_nodes) if is_nn else None
    params = _lower_model_params(model, model_name, is_nn)
    derived_vecs, derived_mats, derived_ops = _lower_derived_matrices(model, n_modes, is_combined)
    consts = {k: float(v) for k, v in (getattr(model, "dfun_constants", None) or {}).items()}
    svars = list(model.state_variables)

    lc_mat, lc_sources, lc_wiring = _lower_local_coupling(model_name, svars, is_nn, nn, local_matrix)
    helpers, dfuns, intermediates = _lower_dfun_expressions(model, is_nn, is_combined, lc_mat, lc_wiring)
    bounds, clamps = _lower_bounds_and_clamps(model, integ, svars)

    voi = list(model.variables_of_interest)
    unknown_voi = [v for v in voi if v not in svars]
    if unknown_voi:
        raise NotImplementedError(
            f"{model_name}: variables_of_interest {unknown_voi} are derived expressions, "
            "not state variables (custom observe() is not supported)"
        )
    voi_indices = [svars.index(v) for v in voi]
    cvar = [int(i) for i in np.atleast_1d(model.cvar)]
    coupling_terms = list(getattr(model, "coupling_terms", None) or [f"c_{i}" for i in range(len(cvar))])
    rm = None if surface_region_mapping is None else np.asarray(surface_region_mapping, dtype=int).ravel()

    return {
        "idx": idx,
        "name": name,
        "orig_name": orig_name or name,
        "model": model_name,
        "n": int(n_nodes),
        "n_modes": n_modes,
        "is_combined": is_combined,
        "dt": dt,
        "K": cadence_k,
        "integrator": _INTEGRATORS[scheme],
        "nn": nn,
        "stochastic": scheme.endswith("Stochastic"),
        "svars": svars,
        "cvar": cvar,
        "coupling_terms": coupling_terms,
        "dfuns": dfuns,
        "intermediates": intermediates,
        "helpers": helpers,
        "consts": consts,
        "params": params,
        "derived_vecs": derived_vecs,
        "derived_mats": derived_mats,
        "derived_ops": derived_ops,
        "bounds": bounds,
        "clamps": clamps,
        "voi": voi,
        "voi_indices": voi_indices,
        "node_indices": node_indices,
        "noise": _lower_noise_obj(integ, model, n_nodes, rng_mode, classic_broadcast=classic_broadcast),
        "stimuli": [],
        "state_stimuli": [],
        "lc_mat": lc_mat,
        "lc_sources": lc_sources,
        "lc_wiring": lc_wiring,
        "region_mapping": rm,
        "n_rois": int(n_rois),
        "local_monitors": [],
    }


def _lower_mosaic_stimulus(st: Any, sub: Dict[str, Any], idx: int) -> Dict[str, Any]:
    from tvb.datatypes.patterns import StimuliRegion

    if not isinstance(st.stimulus, StimuliRegion):
        raise NotImplementedError(f"Unsupported stimulus type {type(st.stimulus).__name__}")
    if getattr(st.stimulus, "_spatial_pattern", None) is None:
        st.stimulus.configure_space()
    expr, params = _plain_equation(st.stimulus.temporal, var_name="t")
    spatial = np.asarray(st.stimulus._spatial_pattern, dtype=float).ravel()
    if st.weights is not None:
        w = st.weights.toarray() if hasattr(st.weights, "toarray") else np.asarray(st.weights, float)
        spatial = (w @ spatial.reshape(-1, 1)).ravel()
    n_regions = int(spatial.size)
    truncated = n_regions > sub["n"]
    spatial = spatial[: sub["n"]]
    targets = [int(i) for i in np.atleast_1d(st.target_cvar)]
    return {
        "fn": f"stim_{sub['name']}_{idx}",
        "equation": type(st.stimulus.temporal).__name__,
        "expr": expr,
        "params": params,
        "spatial": spatial,
        "truncated": truncated,
        "n_regions": n_regions,
        "scale": float(st.projection_scale),
        "target_slots": targets,
        "target_names": [sub["coupling_terms"][i] for i in targets],
    }


def _coupling_scalar(cfun: Any, name: str, default: float = 0.0) -> float:
    return float(np.asarray(getattr(cfun, name, default), float).ravel()[0])


def _lower_sigmoidal_jr_coupling(cfun: Any, n_src_cvar: int, is_classic: bool) -> Dict[str, Any]:
    use_classic = True if is_classic else bool(getattr(cfun, "use_classic", 1))
    if use_classic and n_src_cvar == 2:
        return {
            "kind": "SigmoidalJansenRit",
            "params": {
                "a": _coupling_scalar(cfun, "a", 1.0),
                "r": _coupling_scalar(cfun, "r", 0.56),
                "cmin": _coupling_scalar(cfun, "cmin", 0.0),
                "cmax": _coupling_scalar(cfun, "cmax", 0.005),
                "midpoint": _coupling_scalar(cfun, "midpoint", 6.0),
            },
            "has_pre": True,
            "needs_xi": False,
            "collapses": True,
        }
    a = _coupling_scalar(cfun, "a", 1.0)
    return {
        "kind": "SigmoidalJansenRitLegacy",
        "params": {
            "a": a * a if use_classic else a,
            "e0": _coupling_scalar(cfun, "e0", 2.5),
            "r": _coupling_scalar(cfun, "r", 0.56),
            "v0": _coupling_scalar(cfun, "v0", 6.0),
        },
        "has_pre": True,
        "needs_xi": False,
        "collapses": False,
    }


def _lower_presigmoidal_coupling(cfun: Any, n_src_cvar: int, is_classic: bool) -> Dict[str, Any]:
    dynamic = bool(getattr(cfun, "dynamic", True))
    base_params = {
        "H": _coupling_scalar(cfun, "H", 0.5),
        "Q": _coupling_scalar(cfun, "Q", 1.0),
        "G": _coupling_scalar(cfun, "G", 60.0),
        "P": _coupling_scalar(cfun, "P", 1.0),
    }
    if dynamic and n_src_cvar >= 2:
        return {
            "kind": "PreSigmoidalClassicDynamic" if is_classic else "PreSigmoidalDynamic",
            "params": {**base_params, "globalT": bool(getattr(cfun, "globalT", False))},
            "has_pre": True,
            "needs_xi": False,
            "collapses": True,
        }
    return {
        "kind": "PreSigmoidalStatic",
        "params": {**base_params, "theta": _coupling_scalar(cfun, "theta", 0.5)},
        "has_pre": True,
        "needs_xi": False,
        "collapses": False,
    }


def _lower_coupling(cfun: Any, n_src_cvar: int, *, is_classic: bool = False) -> Dict[str, Any]:
    if cfun is None:
        return {"kind": "Identity", "params": {}, "has_pre": False, "collapses": False}
    kind = type(cfun).__name__
    simple_builders = {
        "Linear": lambda: {
            "kind": "Linear",
            "params": {"a": _coupling_scalar(cfun, "a", 1.0), "b": _coupling_scalar(cfun, "b", 0.0)},
            "has_pre": False, "collapses": False,
        },
        "Scaling": lambda: {
            "kind": "Scaling",
            "params": {"a": _coupling_scalar(cfun, "a", 1.0)},
            "has_pre": False, "collapses": False,
        },
        "Sigmoidal": lambda: {
            "kind": "Sigmoidal",
            "params": {
                "a": _coupling_scalar(cfun, "a", 1.0),
                "sigma": _coupling_scalar(cfun, "sigma", 1.0),
                "midpoint": _coupling_scalar(cfun, "midpoint", 0.0),
                "cmin": _coupling_scalar(cfun, "cmin", -1.0),
                "cmax": _coupling_scalar(cfun, "cmax", 1.0),
            },
            "has_pre": False, "collapses": False,
        },
        "Difference": lambda: {
            "kind": "Difference",
            "params": {"a": _coupling_scalar(cfun, "a", 0.1)},
            "has_pre": True, "needs_xi": True, "collapses": False,
        },
        "Kuramoto": lambda: {
            "kind": "Kuramoto",
            "params": {"a": _coupling_scalar(cfun, "a", 1.0), "inv_N": 1.0 / max(1, n_src_cvar)},
            "has_pre": True, "needs_xi": True, "collapses": False,
        },
        "HyperbolicTangent": lambda: {
            "kind": "HyperbolicTangent",
            "params": {
                "a": _coupling_scalar(cfun, "a", 1.0),
                "b": _coupling_scalar(cfun, "b", 1.0),
                "midpoint": _coupling_scalar(cfun, "midpoint", 0.0),
                "sigma": _coupling_scalar(cfun, "sigma", 1.0),
            },
            "has_pre": True, "needs_xi": False, "collapses": False,
        },
        "SigmoidalJansenRit": lambda: _lower_sigmoidal_jr_coupling(cfun, n_src_cvar, is_classic),
        "PreSigmoidal": lambda: _lower_presigmoidal_coupling(cfun, n_src_cvar, is_classic),
    }
    builder = simple_builders.get(kind)
    if builder is None:
        raise NotImplementedError(f"Unsupported coupling {kind}")
    return builder()


def _clean_projection_weights_and_delays(
    p: Any, src_dt: float
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    w_raw = p.weights.toarray().astype(np.float64)
    eps2 = 2.0 * np.finfo(p.weights.dtype).eps
    w_user = w_raw.copy()
    col0 = np.not_equal(w_raw[:, 0], 0.0)
    w_user[col0, 0] = w_raw[col0, 0] - eps2
    if not np.array_equal(np.where(col0, w_user[:, 0] + eps2, w_raw[:, 0]), w_raw[:, 0]):
        w_user = w_raw.copy()

    rows = np.repeat(np.arange(w_raw.shape[0]), np.diff(p.weights.indptr))
    d_used = np.zeros(w_raw.shape, dtype=int)
    d_used[rows, p.weights.indices] = p.idelays
    d_used[w_raw == 0] = 0

    l_clean = p.lengths.toarray().astype(np.float64)
    cv_val = None if p.cv is None else float(p.cv)
    if l_clean.ndim == 2 and l_clean.shape[1] > 0:
        eps_l = 2.0 * np.finfo(p.lengths.dtype).eps
        c0 = l_clean[:, 0]
        cand = c0 - eps_l
        snap = np.not_equal(c0, 0.0) & (np.abs(cand - np.round(cand)) <= 8.0 * np.finfo(np.float64).eps)
        l_clean[:, 0] = np.where(snap, np.maximum(0.0, np.round(cand)), c0)
    l_clean = np.where((w_user != 0) & (l_clean >= 1e-12), l_clean, 0.0)
    has_delays = cv_val is not None and 0.0 < cv_val < 1e30 and np.any(l_clean >= 1e-12)
    if has_delays:
        l_user: Optional[np.ndarray] = l_clean
        d_formula = np.where(w_user != 0, np.round(l_user / cv_val / src_dt), 0).astype(int)
        mismatch = np.argwhere(d_formula != d_used)
    else:
        l_user, d_formula, mismatch = None, d_used, np.empty((0, 2), dtype=int)
    return w_user, l_user, d_used, d_formula, mismatch


def _lower_projection_mode_map(
    p: Any, src: Dict[str, Any], tgt: Dict[str, Any], kind: str
) -> Tuple[np.ndarray, bool]:
    if kind == "intra":
        mm = np.eye(src["n_modes"], tgt["n_modes"], dtype=np.float64)
    else:
        raw_mm = getattr(p, "mode_map", None)
        mm = (
            np.ones((src["n_modes"], tgt["n_modes"]), dtype=np.float64)
            if raw_mm is None
            else np.asarray(raw_mm, dtype=np.float64)
        )
    mm_trivial = (
        src["n_modes"] == 1
        and tgt["n_modes"] == 1
        and math.isclose(float(mm[0, 0]), 1.0, rel_tol=0.0, abs_tol=0.0)
    )
    return mm, mm_trivial


def _lower_projection_channels(
    src_cvars: List[int],
    tgt_cvars: List[int],
    tgt_state_cvars: List[int],
    collapses: bool,
    t_scales: Optional[List[float]],
) -> List[Tuple[List[int], int, int, float]]:
    eff_sc = 1 if collapses else len(src_cvars)
    n_tc = len(tgt_cvars)
    if n_tc == 1:
        ts = 1.0 if t_scales is None else t_scales[0]
        if collapses or eff_sc == 1:
            return [(src_cvars, tgt_cvars[0], tgt_state_cvars[0], ts)]
        return [([sc], tgt_cvars[0], tgt_state_cvars[0], ts) for sc in src_cvars]
    if eff_sc == 1:
        return [
            (src_cvars, tc, tsc, 1.0 if t_scales is None else t_scales[i])
            for i, (tc, tsc) in enumerate(zip(tgt_cvars, tgt_state_cvars))
        ]
    if eff_sc == n_tc:
        return [
            ([sc], tc, tsc, 1.0 if t_scales is None else t_scales[i])
            for i, (sc, tc, tsc) in enumerate(zip(src_cvars, tgt_cvars, tgt_state_cvars))
        ]
    raise ValueError(f"Ambiguous cvar mapping: {eff_sc} source -> {n_tc} target")


def _lower_projection(
    p: Any,
    src: Dict[str, Any],
    tgt: Dict[str, Any],
    kind: str,
    idx: int,
    *,
    src_roi: bool = False,
    tgt_roi: bool = False,
    delay_interp: str = "nearest",
) -> Dict[str, Any]:
    src_cvars = [int(i) for i in np.atleast_1d(p.source_cvar)]
    tgt_cvars = [int(i) for i in np.atleast_1d(p.target_cvar)]
    tgt_state_cvars = [tgt["cvar"][tc] for tc in tgt_cvars]
    cfun = _lower_coupling(getattr(p, "cfun", None), len(src_cvars), is_classic=False)

    w_user, l_user, d_used, d_formula, mismatch = _clean_projection_weights_and_delays(p, src["dt"])
    mm, mm_trivial = _lower_projection_mode_map(p, src, tgt, kind)
    raw_ts = getattr(p, "target_scales", None)
    t_scales = None if raw_ts is None else [float(v) for v in np.atleast_1d(raw_ts)]
    channels = _lower_projection_channels(src_cvars, tgt_cvars, tgt_state_cvars, cfun["collapses"], t_scales)

    return {
        "idx": idx,
        "tag": f"p{idx}_{src['name']}_{tgt['name']}",
        "kind": kind,
        "src": src,
        "tgt": tgt,
        "src_cvars": src_cvars,
        "tgt_cvars": tgt_cvars,
        "src_sv_names": [src["svars"][i] for i in src_cvars],
        "tgt_ct_names": [tgt["coupling_terms"][i] for i in tgt_cvars],
        "cfun": cfun,
        "W": w_user,
        "L": l_user,
        "cv": None if p.cv is None else float(p.cv),
        "D_used": d_used,
        "D_formula": d_formula,
        "mismatch": mismatch,
        "scale": float(p.scale),
        "mode_map": mm,
        "mm_trivial": mm_trivial,
        "channels": channels,
        "src_roi": src_roi,
        "tgt_roi": tgt_roi,
        "delay_interp": delay_interp,
    }


_BW_PARAM_DEFAULTS = (
    ("signal_decay_s", 0.65),
    ("flow_feedback_s2", 0.41),
    ("transit_time_s", 0.98),
    ("grubb_exponent", 0.32),
    ("resting_extraction", 0.4),
    ("intravascular_ratio", 0.5),
    ("frequency_offset_hz", 40.3),
    ("relaxation_rate_per_s", 25.0),
    ("echo_time_s", 0.04),
    ("resting_blood_volume", 0.04),
)


def _extract_monitor_voi_sel(
    mon: Any, is_classic: bool, scope: str, n_vois_src: int
) -> Optional[List[int]]:
    if not (is_classic or scope == "local"):
        return None
    raw = getattr(mon, "voi", None)
    if raw is None or isinstance(raw, slice):
        return None
    sel = [int(i) for i in np.atleast_1d(raw)]
    if not sel or sel == list(range(n_vois_src)):
        return None
    return sel


def _lower_bw_monitor(mon: Any, dt_clock: float, base: Dict[str, Any]) -> Dict[str, Any]:
    istep = int(mon._output_ticks(dt_clock))
    effective_dt = float(np.float32(float(dt_clock)))
    bw_drive_steps = int(round(10.0 / effective_dt))
    bw_bold_steps = istep // bw_drive_steps
    voi_raw = getattr(mon, "variables_of_interest", None)
    voi_idx = 0 if voi_raw is None or len(np.atleast_1d(voi_raw)) == 0 else int(np.atleast_1d(voi_raw)[0])
    bw_params = {k: float(getattr(mon, k, dflt)) for k, dflt in _BW_PARAM_DEFAULTS}
    return {
        **base,
        "kind": "BalloonWindkessel",
        "period": float(mon.period),
        "istep": istep,
        "bw_drive_steps": bw_drive_steps,
        "bw_bold_steps": bw_bold_steps,
        "voi_idx": voi_idx,
        "bw_params": bw_params,
        "drive_baseline": float(mon.drive_baseline),
        "drive_scale": float(mon.drive_scale),
    }


def _resolve_spatial_mask(
    mon: Any, subs: List[Dict[str, Any]], scope: str, subnet_idx: int, sim_ref: Any
) -> Any:
    mask = getattr(mon, "spatial_mask", None)
    if mask is None and sim_ref is not None and getattr(sim_ref, "surface", None) is not None:
        mask = sim_ref.surface.region_mapping
    if mask is None and (scope == "local" or len(subs) == 1):
        mask = subs[subnet_idx].get("region_mapping")
    if mask is not None or sim_ref is None or getattr(sim_ref, "connectivity", None) is None:
        return mask
    conn = sim_ref.connectivity
    dm = getattr(mon, "default_mask", None)
    dm_val = getattr(dm, "value", dm)
    if dm_val == "hemispheres":
        return getattr(conn, "hemispheres", None)
    mask = getattr(conn, "cortical", None)
    return getattr(conn, "hemispheres", None) if mask is None else mask


def _build_spatial_mean_matrix(
    mon: Any, subs: List[Dict[str, Any]], scope: str, subnet_idx: int, sim_ref: Any
) -> np.ndarray:
    sm = getattr(mon, "spatial_mean", None)
    if sm is not None:
        return np.asarray(sm, dtype=np.float64)
    mask = _resolve_spatial_mask(mon, subs, scope, subnet_idx, sim_ref)
    if mask is None:
        n_tot = subs[subnet_idx]["n"] if scope == "local" else sum(s["n"] for s in subs)
        return np.eye(n_tot, dtype=np.float64)
    raw_mask = np.asarray(mask)
    is_bool_mask = raw_mask.dtype == bool or (
        raw_mask.size > 0 and isinstance(raw_mask.ravel()[0], (bool, np.bool_))
    )
    m_arr = mon._support_bool_mask(raw_mask) if is_bool_mask else np.asarray(raw_mask, dtype=int).ravel()
    n_areas = int(m_arr.max()) + 1
    sm_mat = np.zeros((n_areas, m_arr.size), dtype=np.float64)
    for a in range(n_areas):
        sel = m_arr == a
        if sel.any():
            sm_mat[a, sel] = 1.0 / int(sel.sum())
    return sm_mat


def _lower_bold_monitor(
    mon: Any, dt_clock: float, base: Dict[str, Any], voi_sel: Optional[List[int]]
) -> Dict[str, Any]:
    from tvb.datatypes import equations as tvb_eq

    expr, params = _plain_equation(mon.hrf_kernel, var_name="t")
    rate = float(getattr(mon, "_stock_sample_rate", 2.0 ** -2))
    hrf_length = float(mon.hrf_length)
    n_hrf = int(math.ceil(rate * hrf_length))
    step_s = (hrf_length / 1000.0) / n_hrf
    interim_istep = max(1, int(round((1.0 / rate) / dt_clock)))
    return {
        **base,
        "kind": "Bold",
        "period": float(mon.period),
        "istep": max(1, _iround(float(mon.period) / dt_clock)),
        "hrf_name": type(mon.hrf_kernel).__name__,
        "hrf_expr": expr,
        "hrf_params": params,
        "N": n_hrf,
        "step_s": step_s,
        "interim_istep": interim_istep,
        "hrf_length": hrf_length,
        "volterra": isinstance(mon.hrf_kernel, tvb_eq.FirstOrderVolterra),
        "voi_sel": voi_sel,
    }


def _resolve_eeg_ref_vec(mon: Any, sensors: Any, n_sensors: int) -> Optional[np.ndarray]:
    from tvb.simulator import monitors as tvb_mon

    if not (isinstance(mon, tvb_mon.EEG) or getattr(mon, "_ref_vec", None) is not None):
        return None
    raw_rv = getattr(mon, "_ref_vec", None)
    if raw_rv is not None:
        return np.asarray(raw_rv, dtype=np.float64).ravel()
    ref = getattr(mon, "reference", None)
    if ref == "average":
        return np.full(n_sensors, 1.0 / n_sensors, dtype=np.float64)
    if isinstance(ref, str) and sensors is not None and getattr(sensors, "labels", None) is not None:
        ref_vec = np.zeros(n_sensors, dtype=np.float64)
        ref_vec[list(sensors.labels).index(ref)] = 1.0
        return ref_vec
    return None


def _lower_projection_monitor(
    mon: Any, kind: str, dt_clock: float, base: Dict[str, Any], is_classic: bool
) -> Dict[str, Any]:
    from tvb.simulator import monitors as tvb_mon

    if getattr(mon, "obsnoise", None) is not None:
        raise NotImplementedError("Projection/EEG/MEG with obsnoise is not yet supported in numpy_ref")
    gain = getattr(mon, "gain", None)
    if gain is None and getattr(mon, "projection", None) is not None:
        gain = mon.projection.projection_data
    if gain is None:
        raise ValueError(f"{kind} monitor has no gain matrix")
    gain = np.array(gain, dtype=np.float64, copy=True)
    sensors = getattr(mon, "sensors", None)
    if sensors is not None and getattr(sensors, "usable", None) is not None:
        gain[~np.asarray(sensors.usable, dtype=bool).ravel()] = 0.0
    gain[~np.isfinite(gain)] = 0.0

    ref_vec = _resolve_eeg_ref_vec(mon, sensors, gain.shape[0])
    voi_raw = getattr(mon, "variables_of_interest", None)
    voi_sel = None
    if voi_raw is not None and not isinstance(voi_raw, slice) and len(np.atleast_1d(voi_raw)) > 0:
        voi_sel = [int(i) for i in np.atleast_1d(voi_raw)]
    istep = max(1, int(float(mon.period) / dt_clock)) if is_classic else max(1, _iround(float(mon.period) / dt_clock))
    return {
        **base,
        "kind": kind,
        "is_eeg": isinstance(mon, tvb_mon.EEG),
        "period": float(mon.period),
        "istep": istep,
        "gain": gain,
        "ref_vec": ref_vec,
        "voi_sel": voi_sel,
    }


def _lower_simple_monitor(
    mon: Any, dt_clock: float, base: Dict[str, Any], is_classic: bool, voi_sel: Optional[List[int]]
) -> Optional[Dict[str, Any]]:
    from tvb.simulator import monitors as tvb_mon

    if isinstance(mon, tvb_mon.AfferentCouplingTemporalAverage):
        return {
            **base, "kind": "AfferentCouplingTemporalAverage", "period": float(mon.period),
            "istep": max(1, _iround(float(mon.period) / dt_clock)), "post_step": is_classic,
        }
    if isinstance(mon, tvb_mon.AfferentCoupling):
        return {**base, "kind": "AfferentCoupling", "period": dt_clock, "istep": 1, "post_step": is_classic}
    if isinstance(mon, tvb_mon.Raw):
        return {**base, "kind": "Raw", "period": dt_clock, "istep": 1, "voi_sel": voi_sel}
    if isinstance(mon, tvb_mon.SubSample):
        return {
            **base, "kind": "SubSample", "period": float(mon.period),
            "istep": max(1, _iround(float(mon.period) / dt_clock)), "voi_sel": voi_sel,
        }
    if isinstance(mon, tvb_mon.TemporalAverage):
        return {
            **base, "kind": "TemporalAverage", "period": float(mon.period),
            "istep": max(1, _iround(float(mon.period) / dt_clock)), "voi_sel": voi_sel,
        }
    if isinstance(mon, tvb_mon.GlobalAverage):
        return {
            **base, "kind": "GlobalAverage", "period": float(mon.period),
            "istep": max(1, _iround(float(mon.period) / dt_clock)),
            "point_sample": is_classic, "voi_sel": voi_sel,
        }
    return None


def _lower_monitor(
    mon: Any,
    idx: int,
    dt_clock: float,
    subs: List[Dict[str, Any]],
    *,
    is_classic: bool = False,
    scope: str = "global",
    subnet_idx: int = 0,
    cadence_k: int = 1,
    sim_ref: Any = None,
) -> Dict[str, Any]:
    from tvb.simulator import monitors as tvb_mon

    kind = type(mon).__name__
    base = {"idx": idx, "scope": scope, "subnet_idx": subnet_idx, "cadence_K": cadence_k, "clock_dt": dt_clock}
    n_vois_src = len(subs[subnet_idx]["voi"]) if (scope == "local" or is_classic) else len(subs[0]["voi"])
    voi_sel = _extract_monitor_voi_sel(mon, is_classic, scope, n_vois_src)

    if isinstance(mon, tvb_mon.BalloonWindkessel):
        return _lower_bw_monitor(mon, dt_clock, base)
    if isinstance(mon, tvb_mon.ProgressLogger):
        raise NotImplementedError(
            "ProgressLogger is a console-only monitor with no output stream; remove it from the "
            "simulator before generating a reference"
        )
    simple = _lower_simple_monitor(mon, dt_clock, base, is_classic, voi_sel)
    if simple is not None:
        return simple
    if isinstance(mon, tvb_mon.SpatialAverage):
        sm = _build_spatial_mean_matrix(mon, subs, scope, subnet_idx, sim_ref)
        return {
            **base, "kind": "SpatialAverage", "period": float(mon.period),
            "istep": max(1, _iround(float(mon.period) / dt_clock)),
            "spatial_mean": sm, "point_sample": is_classic, "voi_sel": voi_sel,
        }
    if isinstance(mon, tvb_mon.BoldRegionROI):
        raise NotImplementedError("BoldRegionROI is not yet supported in numpy_ref")
    if isinstance(mon, tvb_mon.Bold):
        return _lower_bold_monitor(mon, dt_clock, base, voi_sel)
    if isinstance(mon, tvb_mon.Projection):
        return _lower_projection_monitor(mon, kind, dt_clock, base, is_classic)

    raise NotImplementedError(f"Unsupported monitor {kind}")


def _lower_classic_stimulus(sim: Any, n_nodes: int) -> List[Dict[str, Any]]:
    st = getattr(sim, "stimulus", None)
    if st is None:
        return []
    from tvb.datatypes.patterns import StimuliRegion

    if not isinstance(st, StimuliRegion):
        raise NotImplementedError(
            f"Unsupported classic stimulus type {type(st).__name__}; only StimuliRegion is supported"
        )
    expr, params = _plain_equation(st.temporal, var_name="t")
    spatial = np.asarray(st.spatial_pattern, dtype=float).ravel()
    if spatial.size < n_nodes:
        padded = np.zeros(n_nodes, dtype=float)
        padded[: spatial.size] = spatial
        spatial = padded
    stvars = [int(i) for i in np.atleast_1d(sim.model.stvar)]
    return [{
        "fn": "stim_classic_0",
        "equation": type(st.temporal).__name__,
        "expr": expr,
        "params": params,
        "spatial": spatial,
        "stvars": stvars,
    }]


def _lower_classic_projection(
    sim: Any, sub: Dict[str, Any], dt: float, is_surface: bool, delay_interp: str
) -> Dict[str, Any]:
    conn = sim.connectivity
    w_mat = np.asarray(conn.weights, dtype=np.float64)
    l_mat: Optional[np.ndarray] = np.where(w_mat != 0, np.asarray(conn.tract_lengths, dtype=np.float64), 0.0)
    speed = float(np.asarray(conn.speed, dtype=float).ravel()[0])
    has_delays = np.isfinite(speed) and 0.0 < speed < 1e30 and np.any(l_mat > 0.0)
    d_raw = getattr(conn, "idelays", None)
    d_used = np.asarray(d_raw, dtype=int) if d_raw is not None else np.zeros(w_mat.shape, dtype=int)
    d_used = np.where(w_mat != 0, d_used, 0)
    if has_delays:
        d_formula = np.where(w_mat != 0, np.round(l_mat / speed / dt), 0).astype(int)
        mismatch = np.argwhere(d_formula != d_used)
    else:
        l_mat = None
        d_formula = d_used
        mismatch = np.empty((0, 2), dtype=int)

    src_cvars = list(sub["cvar"])
    cfun = _lower_coupling(sim.coupling, len(src_cvars), is_classic=True)
    if cfun["kind"] == "SigmoidalJansenRit":
        # Classic Coupling.__call__ broadcasts collapsed 2->1 output to all cvar slots
        channels = [(src_cvars, tc, tsc, 1.0) for tc, tsc in enumerate(src_cvars)]
    elif cfun["kind"] == "PreSigmoidalClassicDynamic":
        channels = [(src_cvars, 0, src_cvars[0], 1.0)]
    else:
        channels = [([tsc], tc, tsc, 1.0) for tc, tsc in enumerate(src_cvars)]

    n_modes = sub["n_modes"]
    return {
        "idx": 0,
        "tag": "p0_classic",
        "kind": "intra",
        "src": sub,
        "tgt": sub,
        "src_cvars": src_cvars,
        "tgt_cvars": list(range(len(src_cvars))),
        "src_sv_names": [sub["svars"][i] for i in src_cvars],
        "tgt_ct_names": list(sub["coupling_terms"]),
        "cfun": cfun,
        "W": w_mat,
        "L": l_mat,
        "cv": speed if has_delays else None,
        "D_used": d_used,
        "D_formula": d_formula,
        "mismatch": mismatch,
        "scale": 1.0,
        "mode_map": np.eye(n_modes, dtype=np.float64),
        "mm_trivial": (n_modes == 1),
        "channels": channels,
        "src_roi": is_surface,
        "tgt_roi": is_surface,
        "delay_interp": delay_interp,
    }


def _extract_classic_prehistory(sim: Any) -> Optional[np.ndarray]:
    if getattr(sim, "history", None) is None or getattr(sim.history, "buffer", None) is None:
        return None
    buf = np.asarray(sim.history.buffer, dtype=np.float64)
    # Reorder classic circular buffer into chronological order [t_0 - (h_len-1), ..., t_0]
    h_len = buf.shape[0]
    cur = int(getattr(sim, "current_step", 0))
    chron_idx = [(cur - (h_len - 1) + k) % h_len for k in range(h_len)]
    chron = buf[chron_idx]  # (h_len, len(cvar), n_rois_or_nodes, n_modes)
    return None if np.allclose(chron, chron[-1:], rtol=0.0, atol=0.0) else chron


def _lower_classic_simulator(
    sim: Any,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
    delay_interp: str = "nearest",
) -> Dict[str, Any]:
    """Lower a configured classic ``tvb.simulator.simulator.Simulator`` into the unified IR."""
    ic_raw = getattr(sim, "initial_conditions", None)
    ic_arr = None if ic_raw is None else np.asarray(ic_raw)
    ic_steps = max(0, int(ic_arr.shape[0]) - 1) if (ic_arr is not None and ic_arr.ndim == 4) else 0
    cur_step = int(getattr(sim, "current_step", 0))
    if cur_step != 0 and cur_step != ic_steps:
        raise NotImplementedError(
            f"Classic Simulator with non-zero current_step ({cur_step}) is not supported in numpy_ref"
        )
    dt = float(sim.integrator.dt)
    eff_len = float(simulation_length) if simulation_length is not None else float(sim.simulation_length)
    n_steps_res = int(n_steps) if n_steps is not None else int(math.ceil(eff_len / dt))
    rng_mode = getattr(sim, "rng_mode", "numpy")
    sched = coupling_schedule or getattr(sim, "coupling_schedule", "once_per_step")
    if sched not in ("once_per_step", "per_stage"):
        raise ValueError(f"Unsupported coupling_schedule {sched!r}")

    is_surface = getattr(sim, "surface", None) is not None
    n_rois = int(sim.connectivity.number_of_regions)
    if is_surface:
        rm = np.asarray(sim.surface.region_mapping, dtype=int).ravel()
        n_nodes = int(sim.number_of_nodes) if getattr(sim, "number_of_nodes", None) is not None else int(rm.size)
        lc_mat = sim.surface.prepare_local_coupling(n_nodes)
    else:
        rm, n_nodes, lc_mat = None, n_rois, None

    sub = _lower_model_and_integ(
        idx=0,
        name="classic",
        model=sim.model,
        integ=sim.integrator,
        n_nodes=n_nodes,
        dt0=dt,
        rng_mode=rng_mode,
        node_indices=None,
        local_matrix=lc_mat,
        surface_region_mapping=rm,
        n_rois=n_rois if is_surface else 0,
        classic_broadcast=True,
    )
    sub["state_stimuli"].extend(_lower_classic_stimulus(sim, n_nodes))
    proj = _lower_classic_projection(sim, sub, dt, is_surface, delay_interp)

    _check_schedule([sub], sched)
    mons = [
        _lower_monitor(m, i, dt, [sub], is_classic=True, scope="global", subnet_idx=0, cadence_k=1, sim_ref=sim)
        for i, m in enumerate(sim.monitors)
    ]

    return {
        "is_classic": True,
        "subnets": [sub],
        "projections": [proj],
        "monitors": mons,
        "local_monitors": [],
        "dt0": dt,
        "n_steps": n_steps_res,
        "rng_mode": rng_mode,
        "coupling_schedule": sched,
        "merged": False,
        "all_same_voi": True,
        "any_multimode": (sub["n_modes"] > 1),
        "any_multirate": False,
        "classic_prehistory": _extract_classic_prehistory(sim),
        "preserve_modes_in_obs": True,
    }


def _check_schedule(subs: List[Dict[str, Any]], sched: str) -> None:
    """``per_stage`` coupling needs a two-stage (Euler/Heun) update, as in the C++ runner."""
    if sched == "per_stage":
        bad = sorted({s["integrator"] for s in subs} - {"euler", "heun"})
        if bad:
            raise ValueError(f"coupling_schedule='per_stage' is not defined for integrator(s) {bad}")


def _lower_mosaic_subnets(nets: Any, dt0: float, rng_mode: str) -> List[Dict[str, Any]]:
    subs: List[Dict[str, Any]] = []
    used_names: Set[str] = set()
    for i, sn in enumerate(nets.subnets):
        lc_mat = sn.local_connectivity.effective_matrix if getattr(sn, "local_connectivity", None) is not None else None
        rm = getattr(sn, "surface_region_mapping", None)
        n_rois = int(getattr(sn, "n_rois", 0) or 0)
        ni = None if sn.node_indices is None else [int(x) for x in sn.node_indices]
        safe_name = _sanitize_subnet_name(sn.name, used_names)
        s = _lower_model_and_integ(
            idx=i, name=safe_name, orig_name=sn.name, model=sn.model, integ=sn.scheme, n_nodes=int(sn.nnodes),
            dt0=dt0, rng_mode=rng_mode, node_indices=ni,
            local_matrix=lc_mat, surface_region_mapping=rm, n_rois=n_rois,
            classic_broadcast=False,
        )
        for k, st in enumerate(getattr(sn, "stimuli", None) or ()):
            s["stimuli"].append(_lower_mosaic_stimulus(st, s, k))
        subs.append(s)
    return subs


def _lower_mosaic_projections(
    nets: Any, subs: List[Dict[str, Any]], delay_interp: str
) -> List[Dict[str, Any]]:
    by_name = {s["orig_name"]: s for s in subs}
    projs: List[Dict[str, Any]] = []
    p_idx = 0
    for sn in nets.subnets:
        s_dict = by_name[sn.name]
        for p in sn.projections:
            is_roi = bool(sn._is_roi_intra_projection(p))
            projs.append(_lower_projection(
                p, s_dict, s_dict, "intra", p_idx,
                src_roi=is_roi, tgt_roi=is_roi, delay_interp=delay_interp,
            ))
            p_idx += 1
    for p in nets.projections:
        projs.append(_lower_projection(
            p, by_name[p.source.name], by_name[p.target.name], "inter", p_idx,
            src_roi=bool(nets._is_roi_source(p)), tgt_roi=bool(nets._is_roi_target(p)),
            delay_interp=delay_interp,
        ))
        p_idx += 1
    return projs


def _lower_mosaic_local_monitors(nets: Any, subs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    local_mons: List[Dict[str, Any]] = []
    lm_idx = 0
    for si, sn in enumerate(nets.subnets):
        for rec in getattr(sn, "monitors", None) or ():
            lm = _lower_monitor(
                rec.monitor, lm_idx, subs[si]["dt"], subs,
                is_classic=False, scope="local", subnet_idx=si, cadence_k=subs[si]["K"],
            )
            lm["subnet_name"] = sn.name
            local_mons.append(lm)
            subs[si]["local_monitors"].append(lm)
            lm_idx += 1
    return local_mons


def lower_simulator(
    sim: Any,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
    delay_interp: str = "nearest",
) -> Dict[str, Any]:
    """Lower a configured mosaic or classic ``Simulator`` into a plain-dict IR."""
    if delay_interp not in ("nearest", "linear", "cubic_hermite"):
        raise ValueError(
            f"Unsupported delay_interp {delay_interp!r}; expected 'nearest', 'linear', or 'cubic_hermite'"
        )
    _ensure_configured(sim)
    if _is_classic_simulator(sim):
        return _lower_classic_simulator(
            sim,
            simulation_length=simulation_length,
            n_steps=n_steps,
            coupling_schedule=coupling_schedule,
            delay_interp=delay_interp,
        )

    nets = sim.nets
    dt0 = min(float(sn.scheme.dt) for sn in nets.subnets)
    rng_mode = getattr(sim, "rng_mode", "numpy")
    sched = coupling_schedule or "once_per_step"
    if sched not in ("once_per_step", "per_stage"):
        raise ValueError(f"Unsupported coupling_schedule {sched!r}")

    subs = _lower_mosaic_subnets(nets, dt0, rng_mode)
    projs = _lower_mosaic_projections(nets, subs, delay_interp)

    any_multirate = any(s["K"] > 1 for s in subs)
    if sched == "per_stage" and any_multirate:
        raise ValueError("coupling_schedule='per_stage' requires single-rate networks")

    eff_len = float(simulation_length) if simulation_length is not None else float(sim.simulation_length)
    n_steps_res = int(n_steps) if n_steps is not None else int(math.ceil(eff_len / dt0))
    _check_schedule(subs, sched)
    mons = [
        _lower_monitor(m, i, dt0, subs, is_classic=False, scope="global", subnet_idx=0, cadence_k=1)
        for i, m in enumerate(sim.monitors)
    ]
    local_mons = _lower_mosaic_local_monitors(nets, subs)

    return {
        "is_classic": False,
        "subnets": subs,
        "projections": projs,
        "monitors": mons,
        "local_monitors": local_mons,
        "dt0": dt0,
        "n_steps": n_steps_res,
        "rng_mode": rng_mode,
        "coupling_schedule": sched,
        "merged": bool(nets._is_merged_mode()),
        "all_same_voi": len({len(s["voi"]) for s in subs}) == 1,
        "any_multimode": any(s["n_modes"] > 1 for s in subs),
        "any_multirate": any_multirate,
        "classic_prehistory": None,
        "preserve_modes_in_obs": False,
    }


# ===========================================================================
# Execution & C++ / Python comparison harness
# ===========================================================================

def _resolve_ics_for_sim(
    sim: Any, initial_conditions: Optional[Sequence[np.ndarray]], random_state: Any = None
) -> List[np.ndarray]:
    if _is_classic_simulator(sim):
        if initial_conditions is not None:
            arr = np.asarray(initial_conditions[0] if isinstance(initial_conditions, (list, tuple)) else initial_conditions, dtype=np.float64)
            return [arr.copy()]
        return [np.asarray(sim.current_state, dtype=np.float64).copy()]
    if initial_conditions is not None:
        return [np.asarray(ic, dtype=np.float64).copy() for ic in initial_conditions]
    return [np.asarray(x, dtype=np.float64).copy() for x in sim._resolve_ics(None, random_state)]


def _midpoint_ics(model: Any, svars: Sequence[str], n_nodes: int, n_modes: int) -> np.ndarray:
    """Deterministic midpoint of ``state_variable_range`` for reproducible neural-mass exports."""
    sv_range = getattr(model, "state_variable_range", None) or {}
    ic_arr = np.zeros((len(svars), n_nodes, n_modes), dtype=np.float64)
    for si_v, sv in enumerate(svars):
        lo_hi = sv_range.get(sv)
        if lo_hi is not None and len(lo_hi) == 2:
            ic_arr[si_v, :, :] = 0.5 * (float(lo_hi[0]) + float(lo_hi[1]))
    return ic_arr


def _coerce_standalone_model_ics(
    initial_conditions: Optional[Any], model: Any, sub_ir: Dict[str, Any]
) -> List[np.ndarray]:
    svars = sub_ir["svars"]
    n_sv, n_int, n_m = len(svars), int(sub_ir["n"]), int(sub_ir["n_modes"])
    if initial_conditions is None:
        return [_midpoint_ics(model, svars, n_int, n_m)]
    ic_arr = np.asarray(initial_conditions, dtype=np.float64)
    if ic_arr.ndim == 1 and ic_arr.size == n_sv:
        ic_arr = np.broadcast_to(ic_arr[:, None, None], (n_sv, n_int, n_m)).copy()
    elif ic_arr.ndim == 2 and ic_arr.shape == (n_sv, n_int):
        ic_arr = np.broadcast_to(ic_arr[:, :, None], (n_sv, n_int, n_m)).copy()
    elif ic_arr.ndim == 4 and ic_arr.shape[0] == 1:
        ic_arr = ic_arr[0].copy()
    elif ic_arr.shape != (n_sv, n_int, n_m):
        raise ValueError(
            f"initial_conditions shape {ic_arr.shape} incompatible with "
            f"({n_sv}, {n_int}, {n_m})"
        )
    return [ic_arr]


def _lower_standalone_model(
    target: Any,
    n_nodes: int,
    dt: float,
    initial_conditions: Optional[Any],
    simulation_length: Optional[float],
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    from tvb.simulator import integrators as sim_integrators
    from tvb.simulator import monitors as sim_monitors
    from tvb.simulator.mosaic import NetworkSet, Subnetwork
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

    target.configure()
    n_int = int(n_nodes)
    if n_int < 1:
        raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
    dt_f = float(dt)
    if dt_f <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    orig_voi = tuple(target.variables_of_interest)
    svars_t = tuple(target.state_variables)
    has_derived_voi = any(v not in svars_t for v in orig_voi)
    if has_derived_voi:
        target.variables_of_interest = svars_t
    try:
        sn = Subnetwork(
            name=type(target).__name__,
            model=target,
            scheme=sim_integrators.EulerDeterministic(dt=dt_f),
            nnodes=n_int,
        ).configure()
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        sim_len = float(simulation_length) if simulation_length is not None else 100.0 * dt_f
        sim = MosaicSimulator(
            nets=ns,
            monitors=[sim_monitors.Raw(period=dt_f)],
            simulation_length=sim_len,
            backend="python",
        ).configure()
        ir = lower_simulator(sim, simulation_length=sim_len)
    finally:
        if has_derived_voi:
            target.variables_of_interest = orig_voi
    return ir, _coerce_standalone_model_ics(initial_conditions, target, ir["subnets"][0])


def lower_model_for_codegen(
    target: Any,
    *,
    n_nodes: int = 1,
    dt: float = 0.1,
    initial_conditions: Optional[Any] = None,
    simulation_length: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    """Lower a standalone ``Model``, ``Subnetwork``, ``NetworkSet``, or ``Simulator`` into ``(ir, ics)``."""
    from tvb.simulator import monitors as sim_monitors
    from tvb.simulator.models.base import Model
    from tvb.simulator.mosaic import NetworkSet, Subnetwork
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

    # Already a Mosaic or Classic Simulator
    if _is_classic_simulator(target) or isinstance(target, MosaicSimulator):
        _ensure_configured(target)
        ir = lower_simulator(target, simulation_length=simulation_length)
        ics = _resolve_ics_for_sim(target, initial_conditions)
        return ir, ics

    if isinstance(target, Model):
        return _lower_standalone_model(target, n_nodes, dt, initial_conditions, simulation_length)

    if isinstance(target, Subnetwork):
        if not getattr(target, "_configured", False):
            target.configure()
        ns = NetworkSet(subnets=[target], projections=[]).configure()
    elif isinstance(target, NetworkSet):
        ns = target
        if not getattr(ns, "_configured", False):
            ns.configure()
    else:
        raise TypeError(
            f"Unsupported target type {type(target).__name__}; expected Model, "
            "Subnetwork, NetworkSet, MosaicSimulator, or classic Simulator"
        )

    dt0 = min(float(sn.scheme.dt) for sn in ns.subnets)
    sim_len = float(simulation_length) if simulation_length is not None else 100.0 * dt0
    sim = MosaicSimulator(
        nets=ns,
        monitors=[sim_monitors.Raw(period=dt0)],
        simulation_length=sim_len,
        backend="python",
    ).configure()
    ir = lower_simulator(sim, simulation_length=sim_len)
    if initial_conditions is not None:
        ics = _resolve_ics_for_sim(sim, initial_conditions)
    else:
        ics = [
            _midpoint_ics(sn_obj.model, sn_ir["svars"], sn_ir["n"], sn_ir["n_modes"])
            for sn_obj, sn_ir in zip(ns.subnets, ir["subnets"])
        ]
    return ir, ics
