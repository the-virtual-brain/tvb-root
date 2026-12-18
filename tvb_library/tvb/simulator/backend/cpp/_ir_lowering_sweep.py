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

"""Sweep override lowering and execution adapters for ``cpp`` v2 IR."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
import sys
import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.simulator.backend.cpp import dfungen
from tvb.simulator.backend.mosaic_common import (
    _NAMED_PARAM_ALIASES,
    _is_classic_simulator,
    _is_mosaic_simulator,
    _resolve_sweep_steps,
    _validate_multi_dt,
)
from ._ir_lowering_monitors import (
    _HAS_CPP_IR,
    TvbGpuAvailableWarning,
    _lower_monitor,
    _monitor_voi_indices,
    _noise_kind_disabled,
    ir,
)
from ._ir_lowering_network import (
    _IR_CFUN_ATTR_TO_IDX,
    _MODEL_DERIVED_PARAM_SLOTS,
    _compute_init_voi_obs,
    _expected_derived_size,
    _extract_voi_specs,
    _lookup_model_info,
    _resolve_mosaic_profile,
    _resolve_stock_coupling_base,
    _zoh_expand_trace,
    check_classic_cpp_support,
    lower_classic_simulator,
    lower_mosaic_network,
    resolve_classic_profile,
)

def _normalize_sweep_feature_dict(
    fdict: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Normalize v2 ``SweepFeatureOutput`` arrays to ``mosaic_common.SweepResult`` shapes.

    Squeezes the singleton ``n_modes == 1`` axis (except on ``stft_tokens`` whose
    last axis is ``d_tok``) while preserving any ``n_windows`` axis and
    ``n_modes > 1``.
    """
    out: Dict[str, np.ndarray] = {}
    for fname, raw in fdict.items():
        arr = np.asarray(raw, dtype=np.float64)
        if fname == "psd_raw":
            if arr.ndim == 6 and arr.shape[4] == 1:
                arr = arr[:, :, :, :, 0, :]
            elif arr.ndim == 5 and arr.shape[3] == 1:
                arr = arr[:, :, :, 0, :]
        elif fname != "stft_tokens" and arr.ndim in (4, 5, 6) and arr.shape[-1] == 1:
            arr = arr[..., 0]
        out[str(fname)] = arr
    return out


_ONLINE_FEATURE_SPECS = (
    tuple(sp for sp in ir.list_features() if sp.supports_online)
    if _HAS_CPP_IR
    else ()
)
_FS_DEPENDENT_FEATURES = frozenset(
    sp.canonical_name for sp in _ONLINE_FEATURE_SPECS if sp.scales_with_fs
)
_WELCH_FEATURES = frozenset(
    sp.canonical_name for sp in _ONLINE_FEATURE_SPECS if (sp.is_welch or sp.is_coherence)
)



def _resolve_facade_run_ir_sweep():
    """Return ``ir_adapters.run_ir_sweep`` if loaded so monkeypatches apply."""
    facade = sys.modules.get("tvb.simulator.backend.cpp.ir_adapters")
    if facade is not None and hasattr(facade, "run_ir_sweep"):
        return facade.run_ir_sweep
    return run_ir_sweep


# ---------------------------------------------------------------------------
# Layer 4 Sweep Adapter (Milestone M3b)
# ---------------------------------------------------------------------------


def classify_sweep_override(model, param_name: str) -> ir.SweepParamClass:
    """Classify a model parameter sweep override via Layer 0 ``ir.classify_sweep_param``.

    Accepts a TVB :class:`~tvb.simulator.models.base.Model` instance, a model
    subclass, or a model class name string.
    """
    if isinstance(model, str):
        model_name = model
    elif isinstance(model, type):
        model_name = model.__name__
    else:
        model_name = type(model).__name__
    if not isinstance(model, (str, type)) and ir.find_model_by_name(model_name) is None:
        svd = getattr(model, "state_variable_dfuns", None)
        if isinstance(svd, dict) and svd:
            custom_info = _lookup_model_info(model, allow_custom=True)
            return (
                ir.SweepParamClass.LanePatchable
                if str(param_name) in custom_info.parm_names
                else ir.SweepParamClass.Structural
            )
    return ir.classify_sweep_param(model_name, str(param_name))


def _clone_model(model):
    """Create an independent TVB ``Model`` clone safe for ``configure()``."""
    cls = type(model)
    kwargs = {}
    for attr in getattr(cls, "declarative_attrs", ()):
        if attr in ("gid", "title"):
            continue
        desc = getattr(cls, attr, None)
        if getattr(desc, "final", False):
            continue
        val = getattr(model, attr, None)
        if val is None:
            continue
        if isinstance(val, np.ndarray):
            kwargs[attr] = val.copy()
        elif isinstance(val, list):
            kwargs[attr] = list(val)
        elif isinstance(val, dict):
            kwargs[attr] = copy.deepcopy(val)
        else:
            kwargs[attr] = val
    clone = cls(**kwargs)
    for extra in ("number_of_modes", "nu", "nv"):
        if extra in vars(model):
            setattr(clone, extra, getattr(model, extra))
    return clone


def _set_model_param_scalar(model_clone, param_name: str, value: float) -> None:
    """Assign a scalar sweep value to *param_name* on a cloned TVB Model."""
    if ":" in param_name:
        base, idx_s = param_name.split(":", 1)
        idx = int(idx_s)
        cur = np.array(getattr(model_clone, base), dtype=np.float64, copy=True)
        if cur.ndim == 1:
            cur[idx] = float(value)
        else:
            cur[..., idx] = float(value)
        setattr(model_clone, base, cur)
        return

    cur = getattr(model_clone, param_name, None)
    if isinstance(cur, np.ndarray):
        if np.issubdtype(cur.dtype, np.bool_):
            arr = np.array([bool(value)], dtype=cur.dtype)
        elif np.issubdtype(cur.dtype, np.integer):
            arr = np.array([int(round(float(value)))], dtype=cur.dtype)
        else:
            arr = np.array([float(value)], dtype=cur.dtype)
        setattr(model_clone, param_name, arr)
    else:
        setattr(model_clone, param_name, np.array([float(value)], dtype=np.float64))


def _parse_subnet_param_key(raw_param: str) -> Tuple[str, int]:
    """Parse optional ``param[node_idx]`` syntax, returning ``(param_name, node_idx)``.

    Returns ``-1`` only when no bracketed index is present. Explicit negative
    indices (such as ``param[-1]``) raise :class:`ValueError` rather than
    colliding with the whole-subnet sentinel.
    """
    if raw_param.endswith("]") and "[" in raw_param:
        base, idx_part = raw_param[:-1].rsplit("[", 1)
        if base and idx_part:
            try:
                node_idx = int(idx_part)
            except ValueError:
                pass
            else:
                if node_idx < 0:
                    raise ValueError(
                        f"Negative node index {node_idx} is not supported in sweep key {raw_param!r}."
                    )
                return base, node_idx
    return raw_param, -1


def _lower_feature_params(
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]],
) -> ir.FeatureParams:
    """Normalize ``feature_params`` (``ir.FeatureParams``, mapping, or ``None``)."""
    return ir.FeatureParams.from_options(feature_params)


@dataclass
class _SweepOverrideContext:
    net_spec: ir.NetworkSpec
    compiled_net: ir.CompiledNetwork
    subnets_in: list
    subnet_index: Dict[str, int]
    proj_registry: list
    proj_lookup: list
    proj_lookup_inter: list
    proj_lookup_intra: list
    mon_registry: list
    mon_specs: Optional[Sequence[ir.MonitorSpec]]
    stoch_subnet_indices: List[int]
    is_classic: bool
    explicit_cv_pis: set = field(default_factory=set)


def _make_override_spec(
    target: ir.OverrideTarget,
    index: int,
    values: np.ndarray,
    *,
    param_idx: int = 0,
    node_idx: int = -1,
    stim_idx: int = 0,
) -> ir.SweepOverrideSpec:
    return ir.SweepOverrideSpec(
        target=target,
        index=index,
        param_idx=param_idx,
        node_idx=node_idx,
        stim_idx=stim_idx,
        values=values,
    )


def _parse_sweep_param_grid(
    param_grid: Mapping[str, Sequence[float]],
) -> Tuple[List[Tuple[str, np.ndarray]], Optional[int]]:
    parsed_grid: List[Tuple[str, np.ndarray]] = []
    n_sweep: Optional[int] = None
    for key, raw_vals in param_grid.items():
        arr = np.ascontiguousarray(raw_vals, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(
                f"Sweep parameter {key!r} values must be 1D, got shape {arr.shape}."
            )
        if n_sweep is None:
            n_sweep = int(arr.shape[0])
        elif int(arr.shape[0]) != n_sweep:
            raise ValueError(
                f"All sweep parameters must have the same length: {key!r} has "
                f"length {arr.shape[0]}, expected {n_sweep}."
            )
        parsed_grid.append((str(key), arr))
    return parsed_grid, n_sweep


def _build_classic_proj_entries(network_set, net_spec: ir.NetworkSpec):
    import types

    if len(net_spec.projections) != 1:
        return [], []
    pspec0 = net_spec.projections[0]
    cfun_cl = getattr(network_set, "coupling", None)
    has_len = (
        len(pspec0.lengths) == len(pspec0.weights)
        and len(pspec0.lengths) > 0
        and bool(np.any(np.asarray(pspec0.lengths) != 0))
    )
    proj_obj = types.SimpleNamespace(
        cfun=cfun_cl, lengths=(pspec0.lengths if has_len else None)
    )
    aliases0 = {str(pspec0.name), "connectivity", "coupling"}
    entry0 = {
        "index": 0,
        "proj": proj_obj,
        "canonical": str(pspec0.name),
        "aliases": aliases0,
        "is_inter": True,
    }
    return [entry0], [(0, proj_obj, pspec0, aliases0, True)]


def _build_mosaic_proj_entries(network_set, net_spec: ir.NetworkSpec):
    from tvb.simulator.backend.mosaic_common import _build_projection_registry

    proj_registry = _build_projection_registry(network_set)
    if len(proj_registry) != len(net_spec.projections):
        raise ValueError(
            f"Projection count mismatch between NetworkSet ({len(proj_registry)}) "
            f"and NetworkSpec ({len(net_spec.projections)})."
        )
    proj_lookup = []
    for entry in proj_registry:
        pi = int(entry["index"])
        pspec = net_spec.projections[pi]
        aliases = set(entry["aliases"])
        aliases.add(str(pspec.name))
        proj_lookup.append((pi, entry["proj"], pspec, aliases, bool(entry["is_inter"])))
    return proj_registry, proj_lookup


def _find_proj_in_ctx(ctx: _SweepOverrideContext, proj_key: str):
    if ctx.is_classic:
        pk = str(proj_key)
        for idx_e, entry in enumerate(ctx.proj_registry):
            if pk == entry["canonical"] or pk in entry["aliases"]:
                return ctx.proj_lookup[idx_e]
        return None
    from tvb.simulator.backend.mosaic_common import _lookup_projection_entry

    entry = _lookup_projection_entry(ctx.proj_registry, proj_key)
    return ctx.proj_lookup[int(entry["index"])] if entry is not None else None


def _is_static_presigmoidal_globalt(pspec, cfun_cls: str, pidx: int) -> bool:
    return (
        cfun_cls == "PreSigmoidal"
        and pidx == 5
        and (
            pspec.coupling_kind == ir.CouplingKind.PreSigmoidal
            or pidx >= len(pspec.coupling_params)
        )
    )


def _apply_jr_classic_scale(p, pspec, pidx: int, vals_f32: np.ndarray) -> np.ndarray:
    if (
        pspec.coupling_kind == ir.CouplingKind.SigmoidalJansenRitLegacy
        and pidx == 0
        and bool(np.asarray(getattr(p.cfun, "use_classic", 1)).ravel()[0])
    ):
        return np.ascontiguousarray(vals_f32 * vals_f32, dtype=np.float32)
    return vals_f32


def _canonicalize_cv_sweep_key(rk: str, ctx: _SweepOverrideContext) -> str:
    if "." not in rk:
        return rk
    h_rk, t_rk = rk.split(".", 1)
    can_alias_coupling = (
        h_rk == "coupling"
        and "coupling" not in ctx.subnet_index
        and _find_proj_in_ctx(ctx, "coupling") is None
        and len(ctx.proj_lookup) == 1
    )
    return f"{ctx.proj_registry[0]['canonical']}.{t_rk}" if can_alias_coupling else rk


def _collect_explicit_cv_pis(
    raw_keys_only: List[str], ctx: _SweepOverrideContext
) -> set:
    if "cv" in raw_keys_only and "conduction_speed" in raw_keys_only:
        raise ValueError(
            "Cannot specify both 'cv' and 'conduction_speed' in the same sweep."
        )
    explicit_cv_pis = set()
    for rk in raw_keys_only:
        eff_rk = _canonicalize_cv_sweep_key(rk, ctx)
        if "." not in eff_rk:
            continue
        p_rk, a_rk = eff_rk.rsplit(".", 1)
        if a_rk == "cv":
            found_rk = _find_proj_in_ctx(ctx, p_rk)
            if found_rk is not None:
                explicit_cv_pis.add(found_rk[0])
    return explicit_cv_pis


def _build_sweep_override_context(
    network_set,
    net_spec: ir.NetworkSpec,
    compiled_net: ir.CompiledNetwork,
    parsed_grid: List[Tuple[str, np.ndarray]],
    monitors,
    mon_specs,
    subnet_monitors,
) -> _SweepOverrideContext:
    import types
    from tvb.simulator.backend.mosaic_common import _build_monitor_registry

    if _is_mosaic_simulator(network_set):
        network_set = network_set.nets
    is_classic = _is_classic_simulator(network_set)
    if is_classic:
        subnets_in = [
            types.SimpleNamespace(
                name="classic",
                model=getattr(network_set, "model", None),
                scheme=getattr(network_set, "integrator", None),
            )
        ]
        subnet_index = {"classic": 0}
        proj_registry, proj_lookup = _build_classic_proj_entries(network_set, net_spec)
    else:
        subnets_in = list(network_set.subnets)
        subnet_index = {str(sn.name): si for si, sn in enumerate(subnets_in)}
        proj_registry, proj_lookup = _build_mosaic_proj_entries(network_set, net_spec)

    has_py_monitors = monitors is not None or subnet_monitors is not None
    mon_registry = _build_monitor_registry(
        monitors=(monitors if has_py_monitors else mon_specs),
        subnet_monitors=(subnet_monitors if has_py_monitors else None),
        network_set=(None if is_classic else network_set),
    )
    stoch_subnet_indices = [
        si
        for si, sn in enumerate(subnets_in)
        if getattr(sn, "scheme", None) is not None
        and "Stochastic" in type(sn.scheme).__name__
        and getattr(sn.scheme, "noise", None) is not None
    ]
    ctx = _SweepOverrideContext(
        net_spec=net_spec,
        compiled_net=compiled_net,
        subnets_in=subnets_in,
        subnet_index=subnet_index,
        proj_registry=proj_registry,
        proj_lookup=proj_lookup,
        proj_lookup_inter=[e for e in proj_lookup if e[4]],
        proj_lookup_intra=[e for e in proj_lookup if not e[4]],
        mon_registry=mon_registry,
        mon_specs=mon_specs,
        stoch_subnet_indices=stoch_subnet_indices,
        is_classic=is_classic,
    )
    ctx.explicit_cv_pis = _collect_explicit_cv_pis([k for k, _ in parsed_grid], ctx)
    return ctx


def _require_nonneg_finite(key: str, vals_f32: np.ndarray) -> None:
    if np.any(~np.isfinite(vals_f32)) or np.any(vals_f32 < 0.0):
        raise ValueError(f"Sweep key {key!r} values must be finite and >= 0.")


def _require_stochastic_subnet(ctx: _SweepOverrideContext, si: int, key: str, sname: str):
    sn_obj = ctx.subnets_in[si]
    sn_spec = ctx.net_spec.subnets[si]
    scheme = getattr(sn_obj, "scheme", None)
    if (
        scheme is None
        or "Stochastic" not in type(scheme).__name__
        or sn_spec.noise.kind == _noise_kind_disabled()
    ):
        raise ValueError(
            f"Sweep key {key!r} requires stochastic integrator with noise on subnet {sname!r}."
        )
    return sn_obj


def _lower_global_noise_scale(ctx: _SweepOverrideContext, key: str, vals_f32: np.ndarray) -> ir.SweepOverrideSpec:
    if len(ctx.stoch_subnet_indices) != 1:
        if not ctx.stoch_subnet_indices:
            raise ValueError(
                "Cannot resolve 'noise_scale': no subnetwork has a stochastic integrator with noise."
            )
        cand_names = [ctx.subnets_in[i].name for i in ctx.stoch_subnet_indices]
        raise ValueError(
            f"Ambiguous sweep key 'noise_scale': multiple stochastic subnetworks "
            f"{cand_names}; specify '<subnet>.noise_scale'."
        )
    _require_nonneg_finite(key, vals_f32)
    return _make_override_spec(
        ir.OverrideTarget.SubnetNoiseScale, ctx.stoch_subnet_indices[0], vals_f32
    )


def _lower_subnet_nsig(
    ctx: _SweepOverrideContext, key: str, parts: List[str], sname: str, si: int, nidx1: int, vals_f32: np.ndarray
) -> ir.SweepOverrideSpec:
    _require_nonneg_finite(key, vals_f32)
    sn_obj = _require_stochastic_subnet(ctx, si, key, sname)
    n_nodes = int(ctx.compiled_net.subnets[si].n_nodes)
    if len(parts) == 2:
        pidx, node_idx = -1, nidx1
    else:
        sv_name, node_idx = _parse_subnet_param_key(parts[2])
        sv_names = list(getattr(sn_obj.model, "state_variables", None) or ())
        if sv_name not in sv_names:
            raise ValueError(
                f"Unknown state variable {sv_name!r} for subnet {sname!r} "
                f"in sweep key {key!r}; expected one of {sv_names}."
            )
        nonint = set(getattr(sn_obj.model, "non_integrated_variables", None) or ())
        if sv_name in nonint:
            raise ValueError(
                f"State variable {sv_name!r} on subnet {sname!r} is "
                "non-integrated and cannot receive noise."
            )
        pidx = sv_names.index(sv_name)
    if node_idx != -1 and not (0 <= node_idx < n_nodes):
        raise ValueError(
            f"Node index {node_idx} out of range for subnet {sname!r} "
            f"(n_nodes={n_nodes}) in sweep key {key!r}."
        )
    return _make_override_spec(
        ir.OverrideTarget.SubnetNsig, si, vals_f32, param_idx=pidx, node_idx=node_idx
    )


def _try_lower_subnet_noise_override(
    ctx: _SweepOverrideContext, key: str, parts: List[str], vals_f32: np.ndarray
) -> Optional[ir.SweepOverrideSpec]:
    if parts[0] not in ctx.subnet_index or len(parts) not in (2, 3):
        return None
    sname = parts[0]
    si = ctx.subnet_index[sname]
    if len(parts) == 2 and parts[1] == "noise_scale":
        _require_nonneg_finite(key, vals_f32)
        _require_stochastic_subnet(ctx, si, key, sname)
        return _make_override_spec(ir.OverrideTarget.SubnetNoiseScale, si, vals_f32)
    head1, nidx1 = _parse_subnet_param_key(parts[1])
    if (len(parts) == 2 and head1 == "nsig") or (len(parts) == 3 and parts[1] == "nsig"):
        return _lower_subnet_nsig(ctx, key, parts, sname, si, nidx1, vals_f32)
    return None


def _lower_obsnoise_scale(ctx: _SweepOverrideContext, key: str, vals_f32: np.ndarray) -> ir.SweepOverrideSpec:
    from tvb.simulator.backend.mosaic_common import _lookup_monitor_entry

    _require_nonneg_finite(key, vals_f32)
    mon_key = key.rsplit(".", 1)[0]
    mentry = _lookup_monitor_entry(ctx.mon_registry, mon_key)
    if mentry is None:
        raise ValueError(
            f"Unknown monitor {mon_key!r} in sweep key {key!r}; "
            f"available monitors: {[e['canonical'] for e in ctx.mon_registry]}."
        )
    mi = int(mentry["index"])
    if ctx.mon_specs is not None and 0 <= mi < len(ctx.mon_specs):
        disabled = ctx.mon_specs[mi].obsnoise.kind == _noise_kind_disabled()
    else:
        disabled = getattr(mentry["monitor"], "obsnoise", None) is None
    if disabled:
        raise ValueError(f"Monitor {mon_key!r} does not have observation noise configured.")
    return _make_override_spec(ir.OverrideTarget.MonitorObsNoiseScale, mi, vals_f32)


def _resolve_single_or_indexed_stim(
    n_stims: int, raw_idx: Optional[str], sname: str, key: str
) -> int:
    if raw_idx is not None:
        try:
            stim_idx = int(raw_idx)
        except ValueError as exc:
            raise ValueError(f"Invalid stimulus index in sweep key {key!r}.") from exc
        if not (0 <= stim_idx < n_stims):
            raise ValueError(
                f"Stimulus index {stim_idx} out of range for subnet {sname!r} (has {n_stims} stimuli)."
            )
        return stim_idx
    if n_stims == 0:
        raise ValueError(f"Subnet {sname!r} has no stimuli for sweep key {key!r}.")
    if n_stims != 1:
        raise ValueError(
            f"Ambiguous stimulus key {key!r} on subnet {sname!r} "
            f"with {n_stims} stimuli; specify '{sname}.stim.<idx>.scale'."
        )
    return 0


def _try_lower_stim_scale(
    ctx: _SweepOverrideContext, key: str, parts: List[str], vals_f32: np.ndarray
) -> Optional[ir.SweepOverrideSpec]:
    if parts[-1] != "scale":
        return None
    if len(parts) in (2, 3) and parts[0] in ("stim", "stimulus") and parts[0] not in ctx.subnet_index:
        if len(ctx.subnets_in) != 1:
            raise ValueError(
                f"Ambiguous stimulus key {key!r} on multi-subnet network; use '<subnet>.stim.<idx>.scale'."
            )
        si = 0
        raw_idx = parts[1] if len(parts) == 3 else None
    elif len(parts) in (3, 4) and parts[0] in ctx.subnet_index and parts[1] in ("stim", "stimulus"):
        si = ctx.subnet_index[parts[0]]
        raw_idx = parts[2] if len(parts) == 4 else None
    else:
        return None
    sname = str(ctx.subnets_in[si].name)
    stim_idx = _resolve_single_or_indexed_stim(len(ctx.net_spec.subnets[si].stimuli), raw_idx, sname, key)
    return _make_override_spec(
        ir.OverrideTarget.StimScale, si, vals_f32, stim_idx=stim_idx
    )


def _has_nonzero_proj_lengths(pspec, proj_obj) -> bool:
    return (
        len(pspec.lengths) == len(pspec.weights)
        and len(pspec.lengths) > 0
        and bool(np.any(np.asarray(pspec.lengths) != 0))
        and getattr(proj_obj, "lengths", None) is not None
    )


def _lower_bare_cv_overrides(
    ctx: _SweepOverrideContext, key: str, vals_f32: np.ndarray
) -> List[ir.SweepOverrideSpec]:
    all_delayed = [e for e in ctx.proj_lookup if _has_nonzero_proj_lengths(e[2], e[1])]
    if not all_delayed:
        raise ValueError(
            f"Cannot sweep {key!r}: network has no projections with non-zero tract lengths."
        )
    targets = [e for e in all_delayed if e[0] not in ctx.explicit_cv_pis]
    if not targets:
        raise ValueError(
            f"Sweep key {key!r} has no remaining delayed projections because explicit "
            "'<proj>.cv' overrides already cover all delayed projections."
        )
    if len(all_delayed) > 1 or bool(ctx.explicit_cv_pis):
        target_names = [ctx.net_spec.projections[e[0]].name for e in targets]
        if ctx.explicit_cv_pis:
            ov_names = [ctx.net_spec.projections[pi].name for pi in sorted(ctx.explicit_cv_pis)]
            msg = (
                f"Sweep key {key!r} broadcasts conduction speed across delayed projections "
                f"{target_names} (explicit '<proj>.cv' takes precedence for {ov_names})."
            )
        else:
            msg = (
                f"Sweep key {key!r} broadcasts conduction speed across all delayed "
                f"projections {target_names}; specify '<proj>.cv' explicitly to target one projection."
            )
        warnings.warn(msg, UserWarning, stacklevel=3)
    return [_make_override_spec(ir.OverrideTarget.ProjectionCv, e[0], vals_f32) for e in targets]


def _scan_cfun_alias_group(proj_group: list, alias_attr: str):
    matches = []
    saw_static_global_t = False
    for e in proj_group:
        if getattr(e[1], "cfun", None) is None:
            continue
        _, cfun_cls = _resolve_stock_coupling_base(e[1].cfun)
        if (cfun_cls, alias_attr) not in _IR_CFUN_ATTR_TO_IDX:
            continue
        pidx_e = _IR_CFUN_ATTR_TO_IDX[(cfun_cls, alias_attr)]
        if _is_static_presigmoidal_globalt(e[2], cfun_cls, pidx_e):
            saw_static_global_t = True
            continue
        matches.append((e, pidx_e))
    return matches, saw_static_global_t


def _try_lower_named_cfun_alias(
    ctx: _SweepOverrideContext, key: str, vals_f32: np.ndarray
) -> Optional[ir.SweepOverrideSpec]:
    alias_attr = _NAMED_PARAM_ALIASES[key]["attr"]
    inter_cf, saw_inter = _scan_cfun_alias_group(ctx.proj_lookup_inter, alias_attr)
    intra_cf, saw_intra = _scan_cfun_alias_group(ctx.proj_lookup_intra, alias_attr)
    matches = inter_cf if inter_cf else intra_cf
    if not matches and (saw_inter or saw_intra):
        raise ValueError(f"Cannot sweep {key!r}: PreSigmoidal.globalT requires dynamic=True.")
    if len(matches) == 1:
        (pi, p, pspec, _aliases, _is_inter), pidx = matches[0]
        vals_use = _apply_jr_classic_scale(p, pspec, pidx, vals_f32)
        return _make_override_spec(
            ir.OverrideTarget.CouplingParam, pi, vals_use, param_idx=pidx
        )
    if len(matches) > 1:
        cands = [f"{ctx.net_spec.projections[e[0]].name}.{alias_attr}" for e, _ in matches]
        raise ValueError(
            f"Ambiguous coupling alias {key!r} across projections {cands}; "
            f"specify '<proj>.{alias_attr}' explicitly."
        )
    return None


def _expand_sweep_shorthand_key(ctx: _SweepOverrideContext, eff_key: str, key: str) -> str:
    if "." not in eff_key:
        return eff_key
    head_k, tail_k = eff_key.split(".", 1)
    if head_k == "model" and "model" not in ctx.subnet_index and _find_proj_in_ctx(ctx, "model") is None:
        if len(ctx.subnets_in) != 1:
            raise ValueError(
                f"Ambiguous model sweep parameter {key!r} on multi-subnet network; use '<subnet>.<param>'."
            )
        return f"{ctx.subnets_in[0].name}.{tail_k}"
    if head_k == "coupling" and "coupling" not in ctx.subnet_index and _find_proj_in_ctx(ctx, "coupling") is None:
        if len(ctx.proj_lookup) != 1:
            raise ValueError(
                f"Ambiguous coupling sweep parameter {key!r} across projections "
                f"{[e['canonical'] for e in ctx.proj_registry]}; use '<proj>.{tail_k}'."
            )
        return f"{ctx.proj_registry[0]['canonical']}.{tail_k}"
    return eff_key


def _lower_found_projection_attr(
    pi: int, p, pspec, proj_key: str, attr: str, key: str, vals_f32: np.ndarray, subnet_index: dict
) -> Optional[ir.SweepOverrideSpec]:
    if attr == "scale":
        return _make_override_spec(ir.OverrideTarget.CouplingScale, pi, vals_f32)
    if attr == "cv":
        if not _has_nonzero_proj_lengths(pspec, type("P", (), {"lengths": pspec.lengths})()):
            raise ValueError(
                f"Cannot sweep {key!r}: projection {proj_key!r} has no non-zero tract lengths matching weights."
            )
        return _make_override_spec(ir.OverrideTarget.ProjectionCv, pi, vals_f32)
    if p.cfun is not None:
        _, cfun_cls = _resolve_stock_coupling_base(p.cfun)
        if (cfun_cls, attr) in _IR_CFUN_ATTR_TO_IDX:
            pidx = _IR_CFUN_ATTR_TO_IDX[(cfun_cls, attr)]
            if _is_static_presigmoidal_globalt(pspec, cfun_cls, pidx):
                raise ValueError(
                    f"Cannot sweep {key!r}: PreSigmoidal.globalT requires dynamic=True on projection {proj_key!r}."
                )
            vals_use = _apply_jr_classic_scale(p, pspec, pidx, vals_f32)
            return _make_override_spec(ir.OverrideTarget.CouplingParam, pi, vals_use, param_idx=pidx)
    if proj_key not in subnet_index:
        cfun_desc = type(p.cfun).__name__ if p.cfun is not None else "None"
        raise ValueError(
            f"Unknown coupling parameter {attr!r} for projection {proj_key!r} (coupling={cfun_desc})."
        )
    return None


def _try_lower_projection_override(
    ctx: _SweepOverrideContext, key: str, eff_key: str, vals_f32: np.ndarray
) -> Optional[ir.SweepOverrideSpec]:
    if "." not in eff_key:
        return None
    proj_key, attr = eff_key.rsplit(".", 1)
    found_proj = _find_proj_in_ctx(ctx, proj_key)
    if found_proj is None:
        return None
    pi, p, pspec, _aliases, _is_inter = found_proj
    return _lower_found_projection_attr(pi, p, pspec, proj_key, attr, key, vals_f32, ctx.subnet_index)


def _resolve_subnet_param_class(model, model_name: str, param: str):
    if ir.find_model_by_name(model_name) is not None:
        return ir.classify_sweep_param(model_name, param)
    custom_info = _lookup_model_info(model, allow_custom=True)
    return ir.SweepParamClass.LanePatchable if param in custom_info.parm_names else ir.SweepParamClass.Structural


def _try_collect_subnet_param_override(
    ctx: _SweepOverrideContext,
    key: str,
    eff_key: str,
    vals_f32: np.ndarray,
    subnet_lane_overrides: Dict[int, List[Tuple[str, np.ndarray, int]]],
    subnet_derived_overrides: Dict[int, List[Tuple[str, np.ndarray]]],
) -> bool:
    if "." not in eff_key:
        return False
    sname, raw_param = eff_key.split(".", 1)
    if sname not in ctx.subnet_index or "." in raw_param:
        return False
    si = ctx.subnet_index[sname]
    param, node_idx = _parse_subnet_param_key(raw_param)
    n_nodes = int(ctx.compiled_net.subnets[si].n_nodes)
    if node_idx != -1 and not (0 <= node_idx < n_nodes):
        raise ValueError(
            f"Node index {node_idx} out of range for subnet {sname!r} "
            f"(n_nodes={n_nodes}) in sweep key {key!r}."
        )
    model = ctx.subnets_in[si].model
    model_name = type(model).__name__
    base_attr = param.split(":", 1)[0]
    if not hasattr(model, base_attr) and not hasattr(type(model), base_attr):
        raise ValueError(f"Unknown parameter {param!r} on model {model_name} (subnet {sname!r}).")
    pclass = _resolve_subnet_param_class(model, model_name, param)
    if pclass == ir.SweepParamClass.Structural:
        raise ValueError(
            f"Cannot sweep structural parameter {model_name}.{param!r} "
            f"on subnet {sname!r}; structural parameters require recompiling the network."
        )
    if pclass == ir.SweepParamClass.DerivedRecompute:
        if node_idx != -1:
            raise ValueError(
                f"Per-node sweep override is not supported for DerivedRecompute parameter {model_name}.{param!r}."
            )
        subnet_derived_overrides.setdefault(si, []).append((param, vals_f32))
    else:
        subnet_lane_overrides.setdefault(si, []).append((param, vals_f32, node_idx))
    return True


def _collect_derived_collapse_attrs(
    model, model_name: str, parm_names: List[str], swept_derived_names: set
) -> List[str]:
    if ir.find_model_by_name(model_name) is None:
        return []
    collapse_attrs: List[str] = []
    for p in parm_names:
        if ":" in p or p in swept_derived_names:
            continue
        if ir.classify_sweep_param(model_name, p) != ir.SweepParamClass.DerivedRecompute:
            continue
        raw_d = getattr(model, p, None)
        if isinstance(raw_d, np.ndarray) and raw_d.size > 1:
            d_f64 = raw_d.astype(np.float64, copy=False)
            if not np.allclose(d_f64, float(d_f64.ravel()[0]), rtol=1e-6, atol=1e-8):
                raise ValueError(
                    f"DerivedRecompute sweep on {model_name} requires uniform parameter {p!r} across nodes."
                )
            collapse_attrs.append(p)
    return collapse_attrs


def _collect_fallback_scalar_slots(
    model, parm_names: List[str], parm_to_idx: Dict[str, int], emitted_param_keys: set
) -> List[str]:
    slots: List[str] = []
    for p in parm_names:
        if ":" in p or (parm_to_idx[p], -1) in emitted_param_keys:
            continue
        raw_attr = getattr(model, p, None)
        if raw_attr is not None and np.asarray(raw_attr).size == 1:
            slots.append(p)
    return slots


def _select_derived_candidate_slots(
    model,
    model_name: str,
    parm_names: List[str],
    parm_to_idx: Dict[str, int],
    emitted_param_keys: set,
    derived_size: int,
) -> Tuple[List[str], List[str], Dict[str, float]]:
    explicit_slots = [
        p for p in _MODEL_DERIVED_PARAM_SLOTS.get(model_name, ())
        if p in parm_to_idx and (parm_to_idx[p], -1) not in emitted_param_keys
    ]
    candidate_slots = list(explicit_slots)
    if not candidate_slots and derived_size == 0:
        candidate_slots = _collect_fallback_scalar_slots(model, parm_names, parm_to_idx, emitted_param_keys)
    base_slot_vals = (
        {p: float(np.asarray(getattr(model, p)).ravel()[0]) for p in candidate_slots}
        if (not explicit_slots and candidate_slots)
        else {}
    )
    return explicit_slots, candidate_slots, base_slot_vals


def _recompute_derived_rows_and_slots(
    model,
    whole_lanes: List[Tuple[str, np.ndarray, int]],
    derived_list: List[Tuple[str, np.ndarray]],
    collapse_attrs: List[str],
    candidate_slots: List[str],
    derived_size: int,
    n_sweep: int,
):
    model_name = type(model).__name__
    derived_rows = np.empty((n_sweep, derived_size), dtype=np.float32) if derived_size > 0 else None
    slot_values = {p: np.empty(n_sweep, dtype=np.float32) for p in candidate_slots}
    for row_i in range(n_sweep):
        m_clone = _clone_model(model)
        for dc_attr in collapse_attrs:
            cur_d = getattr(m_clone, dc_attr)
            setattr(m_clone, dc_attr, np.array([cur_d.ravel()[0]], dtype=cur_d.dtype))
        for param, vals_f32, _ in whole_lanes:
            _set_model_param_scalar(m_clone, param, float(vals_f32[row_i]))
        for param, vals_f32 in derived_list:
            _set_model_param_scalar(m_clone, param, float(vals_f32[row_i]))
        m_clone.configure()
        if derived_rows is not None:
            packed = np.ascontiguousarray(dfungen.pack_derived_data(m_clone), dtype=np.float32).ravel()
            if packed.size != derived_size:
                raise ValueError(
                    f"Recomputed derived_data size ({packed.size}) != expected derived_size ({derived_size}) for {model_name}."
                )
            derived_rows[row_i, :] = packed
        for p in candidate_slots:
            slot_values[p][row_i] = float(np.asarray(getattr(m_clone, p)).ravel()[0])
    return derived_rows, slot_values


def _emit_derived_recompute_overrides(
    si: int,
    model,
    model_info,
    parm_names: List[str],
    parm_to_idx: Dict[str, int],
    whole_lanes: List[Tuple[str, np.ndarray, int]],
    derived_list: List[Tuple[str, np.ndarray]],
    n_sweep: int,
    emitted_param_keys: set,
    overrides: List[ir.SweepOverrideSpec],
) -> None:
    model_name = type(model).__name__
    for param, vals_f32 in derived_list:
        pidx = parm_to_idx.get(param)
        if pidx is not None and (pidx, -1) not in emitted_param_keys:
            overrides.append(_make_override_spec(ir.OverrideTarget.SubnetParam, si, vals_f32, param_idx=pidx))
            emitted_param_keys.add((pidx, -1))
    derived_size = _expected_derived_size(model_info, int(getattr(model, "number_of_modes", 1)))
    swept_derived_names = {p for p, _ in derived_list} | {p for p, _, _ in whole_lanes}
    collapse_attrs = _collect_derived_collapse_attrs(model, model_name, parm_names, swept_derived_names)
    explicit_slots, candidate_slots, base_slot_vals = _select_derived_candidate_slots(
        model, model_name, parm_names, parm_to_idx, emitted_param_keys, derived_size
    )
    derived_rows, slot_values = _recompute_derived_rows_and_slots(
        model, whole_lanes, derived_list, collapse_attrs, candidate_slots, derived_size, n_sweep
    )
    if derived_rows is not None:
        overrides.append(
            _make_override_spec(ir.OverrideTarget.DerivedData, si, np.ascontiguousarray(derived_rows, dtype=np.float32).ravel())
        )
    for p in candidate_slots:
        vals_arr = slot_values[p]
        if not explicit_slots and np.all(vals_arr == np.float32(base_slot_vals[p])):
            continue
        pidx = parm_to_idx[p]
        if (pidx, -1) not in emitted_param_keys:
            overrides.append(
                _make_override_spec(ir.OverrideTarget.SubnetParam, si, np.ascontiguousarray(vals_arr, dtype=np.float32), param_idx=pidx)
            )
            emitted_param_keys.add((pidx, -1))


def _emit_subnet_param_entries(
    si: int,
    entries: List[Tuple[str, np.ndarray, int]],
    model_name: str,
    parm_names: List[str],
    parm_to_idx: Dict[str, int],
    emitted_param_keys: set,
    overrides: List[ir.SweepOverrideSpec],
) -> None:
    for param, vals_f32, node_idx in entries:
        if param not in parm_to_idx:
            raise ValueError(
                f"Parameter {param!r} is not in compiled parameter table "
                f"for {model_name} (available: {parm_names})."
            )
        pidx = parm_to_idx[param]
        overrides.append(
            _make_override_spec(
                ir.OverrideTarget.SubnetParam, si, vals_f32, param_idx=pidx, node_idx=node_idx
            )
        )
        emitted_param_keys.add((pidx, node_idx))


def _lower_single_sweep_key(
    ctx: _SweepOverrideContext,
    key: str,
    vals_f32: np.ndarray,
    overrides: List[ir.SweepOverrideSpec],
    subnet_lane_overrides: Dict[int, List[Tuple[str, np.ndarray, int]]],
    subnet_derived_overrides: Dict[int, List[Tuple[str, np.ndarray]]],
) -> None:
    parts = key.split(".")
    if key == "noise_scale":
        overrides.append(_lower_global_noise_scale(ctx, key, vals_f32))
        return
    ov = _try_lower_subnet_noise_override(ctx, key, parts, vals_f32)
    if ov is not None:
        overrides.append(ov)
        return
    if len(parts) >= 2 and parts[-1] == "obsnoise_scale":
        overrides.append(_lower_obsnoise_scale(ctx, key, vals_f32))
        return
    ov = _try_lower_stim_scale(ctx, key, parts, vals_f32)
    if ov is not None:
        overrides.append(ov)
        return
    if "." not in key and key in ("cv", "conduction_speed"):
        overrides.extend(_lower_bare_cv_overrides(ctx, key, vals_f32))
        return
    if "." not in key and key in _NAMED_PARAM_ALIASES:
        ov = _try_lower_named_cfun_alias(ctx, key, vals_f32)
        if ov is not None:
            overrides.append(ov)
            return
    eff_key = _expand_sweep_shorthand_key(ctx, key, key)
    ov = _try_lower_projection_override(ctx, key, eff_key, vals_f32)
    if ov is not None:
        overrides.append(ov)
        return
    if _try_collect_subnet_param_override(ctx, key, eff_key, vals_f32, subnet_lane_overrides, subnet_derived_overrides):
        return
    raise ValueError(
        f"Cannot resolve sweep parameter {key!r}. Expected '<subnet>.<param>', "
        f"'<proj>.<cfun_attr>', '<proj>.scale', or '<subnet>.stim.<idx>.scale'. "
        f"Subnets: {list(ctx.subnet_index.keys())}; "
        f"Projections: {[e['canonical'] for e in ctx.proj_registry]}."
    )


def lower_sweep_overrides(
    network_set,
    net_spec: ir.NetworkSpec,
    compiled_net: ir.CompiledNetwork,
    param_grid: Optional[Mapping[str, Sequence[float]]],
    *,
    monitors: Optional[Sequence] = None,
    mon_specs: Optional[Sequence[ir.MonitorSpec]] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
) -> List[ir.SweepOverrideSpec]:
    """Lower a named parameter-sweep grid into typed ``ir.SweepOverrideSpec`` entries.

    Supported key formats (matching :class:`CppBackend` conventions):
      - ``"<subnet>.<param>"`` (or ``"<subnet>.<param>[<node_idx>]"``): subnet model
        parameter classified via ``ir.classify_sweep_param`` into ``LanePatchable``,
        ``DerivedRecompute``, or ``Structural`` (raising ``ValueError`` before execution).
      - ``"<proj>.<cfun_attr>"``: coupling function parameter (``OverrideTarget.CouplingParam``).
      - ``"<proj>.scale"``: projection output scale (``OverrideTarget.CouplingScale``).
      - ``"<subnet>.stim.<stim_idx>.scale"`` (or ``"<subnet>.stim.scale"``):
        per-lane stimulus scale (``OverrideTarget.StimScale``).
      - ``"<subnet>.nsig"``, ``"<subnet>.nsig.<svar>"`` (with optional ``[<node>]``):
        subnet noise diffusion override (``OverrideTarget.SubnetNsig``).
      - ``"<subnet>.noise_scale"`` / ``"noise_scale"`` (when unambiguous):
        linear noise amplitude multiplier (``OverrideTarget.SubnetNoiseScale``).
      - ``"<monitor>.obsnoise_scale"`` / ``"<subnet>.<monitor>.obsnoise_scale"``:
        projection monitor observation noise scale (``OverrideTarget.MonitorObsNoiseScale``).
      - Legacy top-level coupling aliases (``"coupling_scale"``, ``"coupling_a"``,
        ``"coupling_b"``, ``"scale"``, ``"sigma"``, ``"midpoint"``).
    """
    if not param_grid:
        return []
    parsed_grid, n_sweep = _parse_sweep_param_grid(param_grid)
    if n_sweep is None or n_sweep == 0:
        return []
    ctx = _build_sweep_override_context(
        network_set, net_spec, compiled_net, parsed_grid, monitors, mon_specs, subnet_monitors
    )
    overrides: List[ir.SweepOverrideSpec] = []
    subnet_lane_overrides: Dict[int, List[Tuple[str, np.ndarray, int]]] = {}
    subnet_derived_overrides: Dict[int, List[Tuple[str, np.ndarray]]] = {}
    for key, vals_f32 in parsed_grid:
        _lower_single_sweep_key(ctx, key, vals_f32, overrides, subnet_lane_overrides, subnet_derived_overrides)

    for si in sorted(set(subnet_lane_overrides.keys()) | set(subnet_derived_overrides.keys())):
        model = ctx.subnets_in[si].model
        model_info = _lookup_model_info(model, allow_custom=True)
        parm_names = [str(p) for p in model_info.parm_names]
        parm_to_idx = {p: idx for idx, p in enumerate(parm_names)}
        emitted_param_keys: set = set()
        lane_list = subnet_lane_overrides.get(si, [])
        whole_lanes = [e for e in lane_list if e[2] == -1]
        node_lanes = [e for e in lane_list if e[2] != -1]
        _emit_subnet_param_entries(si, whole_lanes, type(model).__name__, parm_names, parm_to_idx, emitted_param_keys, overrides)
        derived_list = subnet_derived_overrides.get(si, [])
        if derived_list:
            _emit_derived_recompute_overrides(
                si, model, model_info, parm_names, parm_to_idx, whole_lanes, derived_list, n_sweep, emitted_param_keys, overrides
            )
        _emit_subnet_param_entries(si, node_lanes, type(model).__name__, parm_names, parm_to_idx, emitted_param_keys, overrides)

    return overrides


def _validate_u64_seed(val, name: str = "seed") -> int:
    """Validate a scalar uint64 seed without lossy bool/float coercion."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [0, 2**64 - 1], got {val!r}")
    iv = int(val)
    if iv < 0 or iv > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{name} must be in [0, 2**64 - 1], got {iv!r}")
    return iv


def _validate_u64_seed_seq(seeds, name: str = "row_seeds") -> List[int]:
    """Validate a 1D sequence/array of uint64 integer seeds element-wise."""
    if isinstance(seeds, np.ndarray):
        if seeds.ndim != 1:
            raise ValueError(f"{name} must be a 1D array, got shape {seeds.shape}.")
        if np.issubdtype(seeds.dtype, np.bool_) or not (
            np.issubdtype(seeds.dtype, np.integer) or seeds.dtype == object
        ):
            raise ValueError(
                f"{name} must contain integers in [0, 2**64 - 1], got dtype {seeds.dtype}."
            )
        raw_items = [seeds[i] for i in range(seeds.shape[0])]
    else:
        if isinstance(seeds, (str, bytes, bytearray)):
            raise ValueError(f"{name} must be a 1D sequence of uint64 integers.")
        try:
            raw_items = list(seeds)
        except TypeError as exc:
            raise ValueError(
                f"{name} must be a 1D sequence of uint64 integers, got {type(seeds).__name__}."
            ) from exc
    return [_validate_u64_seed(v, f"{name} entry") for v in raw_items]


def _resolve_sweep_threads(n_threads: int, n_workers: Optional[int]) -> int:
    eff_threads = int(n_threads)
    if n_workers is None:
        return eff_threads
    nw_int = int(n_workers)
    if eff_threads != 0 and eff_threads != nw_int:
        raise ValueError(
            f"Conflicting n_threads={eff_threads} and n_workers={nw_int}; specify only one."
        )
    return nw_int


def _resolve_eff_n_sweep(
    param_grid: Optional[Mapping[str, Sequence[float]]],
    n_sweep: Optional[int],
) -> int:
    if param_grid:
        first_vals = np.asarray(next(iter(param_grid.values())))
        if first_vals.ndim != 1:
            raise ValueError(f"Sweep parameter arrays must be 1D, got shape {first_vals.shape}.")
        eff_n_sweep = int(first_vals.shape[0])
        if n_sweep is not None and int(n_sweep) != eff_n_sweep:
            raise ValueError(
                f"Explicit n_sweep={n_sweep} does not match param_grid length {eff_n_sweep}."
            )
        return eff_n_sweep
    if n_sweep is not None:
        eff_n_sweep = int(n_sweep)
        if eff_n_sweep <= 0:
            raise ValueError(f"n_sweep must be >= 1, got {eff_n_sweep}")
        return eff_n_sweep
    return 1


def _pool_surface_cvar_to_rois(cur_cvar: np.ndarray, rm: np.ndarray, n_reg: int) -> np.ndarray:
    pooled = np.zeros((cur_cvar.shape[0], n_reg, cur_cvar.shape[2]), dtype=np.float64)
    for cv_i in range(cur_cvar.shape[0]):
        for mode_i in range(cur_cvar.shape[2]):
            np.add.at(pooled[cv_i, :, mode_i], rm, cur_cvar[cv_i, :, mode_i])
    counts = np.bincount(rm, minlength=n_reg).astype(np.float64)
    counts[counts == 0] = 1.0
    return pooled / counts[None, :, None]


def _classic_hist_cvar_mismatch(sim, sim_hist, buf: np.ndarray, idx0: int) -> bool:
    sim_cvars = [int(c) for c in np.atleast_1d(sim_hist.cvars)]
    if not sim_cvars:
        return False
    cur_cvar = np.asarray(sim.current_state, dtype=np.float64)[sim_cvars]
    surf = getattr(sim, "surface", None)
    if surf is not None and cur_cvar.shape[1] != buf.shape[2]:
        cur_cvar = _pool_surface_cvar_to_rois(cur_cvar, np.asarray(surf.region_mapping, dtype=np.intp), int(buf.shape[2]))
    return not np.allclose(cur_cvar, buf[idx0], rtol=1e-4, atol=1e-4)


def _validate_classic_sweep_delay_history(sim, net_spec: ir.NetworkSpec, param_grid) -> None:
    cv_swept = any(
        str(k) in ("cv", "conduction_speed") or str(k).endswith(".cv")
        for k in (param_grid or ())
    ) and any(len(pr.lengths) > 0 and bool(np.any(np.asarray(pr.lengths) != 0)) for pr in net_spec.projections)
    has_delays = cv_swept or any(np.any(np.asarray(pr.idelays) > 0) for pr in net_spec.projections)
    sim_hist = getattr(sim, "history", None)
    hist_buf = getattr(sim_hist, "buffer", None) if sim_hist is not None else None
    if cv_swept and int(getattr(sim, "current_step", 0)) > 0 and (hist_buf is None or np.asarray(hist_buf).shape[0] <= 1):
        raise ValueError(
            "Classic Simulator has already advanced (current_step > 0) with a "
            "scalar/1-step history buffer while sweeping conduction velocity; "
            "pass initial_states=[x0] explicitly or reset/configure the simulator."
        )
    if not (has_delays and hist_buf is not None and int(getattr(sim_hist, "n_time", 0)) > 0):
        return
    buf = np.asarray(hist_buf, dtype=np.float64)
    idx0 = int(getattr(sim, "current_step", 0)) % buf.shape[0]
    non_constant_buf = buf.shape[0] > 1 and not np.allclose(buf, buf[idx0 : idx0 + 1], rtol=1e-5, atol=1e-6)
    if non_constant_buf or _classic_hist_cvar_mismatch(sim, sim_hist, buf, idx0):
        raise ValueError(
            "Classic Simulator has a non-constant delayed sim.history.buffer "
            "(e.g. from default random initial_conditions=None or mid-run state), "
            "whereas SIMD run_ir_sweep broadcasts a constant t<=0 initial state. "
            "Pass initial_states=[x0] explicitly to opt into constant pre-t0 "
            "history, or configure sim.initial_conditions with a constant array "
            "matching sim.current_state."
        )


def _check_classic_sweep_support(sim, prof_enum, coupling_schedule, eff_rng_mode: str, monitors) -> None:
    if monitors is not None:
        orig_mons = sim.monitors
        sim.monitors = ()
        try:
            sup_ok, sup_reasons = check_classic_cpp_support(
                sim, profile=prof_enum, coupling_schedule=coupling_schedule, rng_mode=eff_rng_mode
            )
        finally:
            sim.monitors = orig_mons
    else:
        sup_ok, sup_reasons = check_classic_cpp_support(
            sim, profile=prof_enum, coupling_schedule=coupling_schedule, rng_mode=eff_rng_mode
        )
    if not sup_ok:
        raise NotImplementedError("Classic Simulator is not supported by run_ir_sweep: " + "; ".join(sup_reasons))


def _prepare_classic_sweep_inputs(
    sim, nstep, n_steps, simulation_length, profile, coupling_schedule, rng_mode, monitors, subnet_monitors, param_grid, initial_states
):
    if subnet_monitors is not None:
        raise ValueError(
            "subnet_monitors is only supported for mosaic NetworkSet / mosaic.Simulator; "
            "pass monitors=[...] for a classic tvb.simulator.Simulator."
        )
    if getattr(sim, "history", None) is None or getattr(sim, "current_state", None) is None:
        sim.configure()
    prof_enum = resolve_classic_profile(profile)[0] if profile is not None else ir.ScientificProfile.ClassicCompat
    eff_rng_mode = str(rng_mode) if rng_mode is not None else "numpy"
    _check_classic_sweep_support(sim, prof_enum, coupling_schedule, eff_rng_mode, monitors)
    given_dur = [k for k, v in (("nstep", nstep), ("n_steps", n_steps), ("simulation_length", simulation_length)) if v is not None]
    if len(given_dur) > 1:
        raise ValueError(f"Specify at most one of nstep, n_steps, or simulation_length; got {given_dur}.")
    dt_cl = float(sim.integrator.dt)
    if nstep is not None or n_steps is not None:
        resolved_steps = _resolve_sweep_steps(dt_cl, nstep=nstep, n_steps=n_steps, min_steps=0)
        net_spec, mon_specs, nstep_int = lower_classic_simulator(
            sim, n_steps=resolved_steps, profile=prof_enum, coupling_schedule=coupling_schedule, rng_mode=eff_rng_mode
        )
    else:
        if simulation_length is not None:
            _resolve_sweep_steps(dt_cl, simulation_length=simulation_length, min_steps=0)
        net_spec, mon_specs, nstep_int = lower_classic_simulator(
            sim, simulation_length=simulation_length, profile=prof_enum, coupling_schedule=coupling_schedule, rng_mode=eff_rng_mode
        )
    if monitors is not None:
        n_nodes_cl = int(net_spec.subnets[0].n_nodes)
        mon_specs = [
            _lower_monitor(
                m, profile=prof_enum, scope=ir.MonitorScope.Global, subnet_idx=0,
                mode_reduction=ir.ModeReduction.Preserve, sim=sim, dt_fallback=dt_cl,
                rng_mode=eff_rng_mode, total_global_nodes=n_nodes_cl,
            )
            for m in monitors
        ]
    if initial_states is None:
        _validate_classic_sweep_delay_history(sim, net_spec, param_grid)
        initial_states = [np.ascontiguousarray(sim.current_state, dtype=np.float32)]
    return net_spec, mon_specs, nstep_int, initial_states, sim


def _extract_mosaic_sim_sweep_defaults(msim, monitors, subnet_monitors, monitor, nstep, n_steps, simulation_length):
    if not getattr(msim, "_configured", False):
        msim.configure()
    if monitors is None and subnet_monitors is None and monitor is None:
        if msim.monitors:
            monitors = list(msim.monitors)
        if any(getattr(sn, "monitors", None) for sn in msim.nets.subnets):
            subnet_monitors = {
                sn.name: [rec.monitor for rec in sn.monitors]
                for sn in msim.nets.subnets if sn.monitors
            }
    if nstep is None and n_steps is None and simulation_length is None and float(getattr(msim, "simulation_length", 0.0) or 0.0) > 0.0:
        simulation_length = float(msim.simulation_length)
    return msim.nets, monitors, subnet_monitors, simulation_length, getattr(msim, "rng_mode", None)


def _prepare_mosaic_sweep_inputs(
    orig_target, nstep, n_steps, simulation_length, profile, coupling_schedule, rng_mode, monitors, subnet_monitors
):
    network_set = orig_target
    mosaic_rng_default: Optional[str] = None
    if _is_mosaic_simulator(orig_target):
        network_set, monitors, subnet_monitors, simulation_length, mosaic_rng_default = _extract_mosaic_sim_sweep_defaults(
            orig_target, monitors, subnet_monitors, None, nstep, n_steps, simulation_length
        )
    prof_enum = _resolve_mosaic_profile(profile) if profile is not None else ir.ScientificProfile.UnifiedV2
    eff_rng_mode = str(rng_mode) if rng_mode is not None else str(mosaic_rng_default or "philox")
    nstep_int = _resolve_sweep_steps(
        lambda: _validate_multi_dt(network_set), nstep=nstep, n_steps=n_steps, simulation_length=simulation_length, default_nstep=None, min_steps=0
    )
    net_spec, mon_specs = lower_mosaic_network(
        network_set, monitors=monitors, subnet_monitors=subnet_monitors,
        profile=prof_enum, coupling_schedule=coupling_schedule, nstep=nstep_int, rng_mode=eff_rng_mode,
    )
    return net_spec, mon_specs, nstep_int, network_set, monitors, subnet_monitors


def _clear_rng_state_for_explicit_seed(net_spec: ir.NetworkSpec, mon_specs: Sequence[ir.MonitorSpec]) -> None:
    subnets_s = list(net_spec.subnets)
    for sn_s in subnets_s:
        sn_s.noise.has_mt_state = False
        sn_s.noise.init_eta = np.empty(0, dtype=np.float64)
    net_spec.subnets = subnets_s
    for ms in mon_specs:
        if ms.obsnoise.kind != _noise_kind_disabled():
            ms.obsnoise.has_mt_state = False
            ms.obsnoise.init_eta = np.empty(0, dtype=np.float64)


def _resolve_cv_proj_index(
    raw_k_str: str, name_to_pi: Dict[str, int], cv_subnet_names: set, projs_cv: list, cv_registry: list, is_classic: bool
) -> Optional[int]:
    from tvb.simulator.backend.mosaic_common import _lookup_projection_entry

    if "." not in raw_k_str:
        return None
    head, attr = raw_k_str.rsplit(".", 1)
    if attr != "cv":
        return None
    if head in name_to_pi:
        return name_to_pi[head]
    if head == "coupling" and head not in cv_subnet_names and len(projs_cv) == 1:
        return 0
    if is_classic and head == "connectivity":
        return 0
    if not is_classic:
        entry_cv = _lookup_projection_entry(cv_registry, head)
        if entry_cv is not None:
            return int(entry_cv["index"])
    return None


def _find_target_cv_pis_for_key(
    key: str, projs_cv: list, explicit_cv_pis_pre: set,
    name_to_pi: Dict[str, int], cv_subnet_names: set, cv_registry: list, is_classic: bool,
) -> List[int]:
    if "." not in key and key in ("cv", "conduction_speed"):
        return [
            pi for pi, pr in enumerate(projs_cv)
            if len(pr.lengths) == len(pr.weights) and len(pr.lengths) > 0
            and bool(np.any(np.asarray(pr.lengths) != 0)) and pi not in explicit_cv_pis_pre
        ]
    single_pi = _resolve_cv_proj_index(key, name_to_pi, cv_subnet_names, projs_cv, cv_registry, is_classic)
    return [single_pi] if single_pi is not None else []


def _update_cv_min_for_targets(projs_cv: list, target_pis: List[int], raw_vals) -> bool:
    if not target_pis:
        return False
    arr_cv = np.asarray(raw_vals, dtype=np.float64).ravel()
    pos_cv = arr_cv[np.isfinite(arr_cv) & (arr_cv > 0.0)]
    if pos_cv.size == 0:
        return False
    min_pos = float(np.min(pos_cv))
    changed = False
    for target_pi in target_pis:
        cur_min = float(getattr(projs_cv[target_pi], "cv_min", 0.0) or 0.0)
        if cur_min <= 0.0 or min_pos < cur_min:
            projs_cv[target_pi].cv_min = min_pos
            changed = True
    return changed


def _presize_swept_projection_cv(net_spec: ir.NetworkSpec, param_grid, override_target, is_classic: bool) -> None:
    from tvb.simulator.backend.mosaic_common import _build_projection_registry

    projs_cv = list(net_spec.projections)
    if not (param_grid and projs_cv):
        return
    name_to_pi = {str(pr.name): pi for pi, pr in enumerate(projs_cv)}
    cv_registry = [] if is_classic else _build_projection_registry(override_target)
    cv_subnet_names = {"classic"} if is_classic else {str(sn.name) for sn in override_target.subnets}
    explicit_cv_pis_pre = {
        pi for rk in param_grid
        for pi in (_resolve_cv_proj_index(str(rk), name_to_pi, cv_subnet_names, projs_cv, cv_registry, is_classic),)
        if pi is not None
    }
    cv_changed = False
    for raw_k, raw_vals in param_grid.items():
        target_pis = _find_target_cv_pis_for_key(
            str(raw_k), projs_cv, explicit_cv_pis_pre, name_to_pi, cv_subnet_names, cv_registry, is_classic
        )
        if _update_cv_min_for_targets(projs_cv, target_pis, raw_vals):
            cv_changed = True
    if cv_changed:
        net_spec.projections = projs_cv


def _lower_sweep_initial_states(initial_states, net_spec: ir.NetworkSpec, compiled_net, eff_n_sweep: int) -> List[np.ndarray]:
    init_list: List[np.ndarray] = []
    for si, sn_spec in enumerate(net_spec.subnets):
        shape = (int(compiled_net.subnets[si].n_svar), int(sn_spec.n_nodes), int(sn_spec.n_modes))
        has_state = si < len(initial_states) and initial_states[si] is not None
        if not has_state:
            init_list.append(np.zeros(shape, dtype=np.float32))
            continue
        arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
        init_list.append(arr if (arr.ndim == 4 and arr.shape == (eff_n_sweep,) + shape) else arr.reshape(shape))
    return init_list


def _build_sweep_config(
    eff_n_sweep: int, width: int, eff_threads: int, nstep_int: int, retain_traces: bool,
    shared_noise: bool, validated_seed: Optional[int], validated_row_seeds: Optional[List[int]],
    features, feature_params, feature_monitor_idx: int, feature_monitor_indices, overrides,
    worker_scratch_budget_bytes: int, device: Optional[str], initial_states, net_spec: ir.NetworkSpec, compiled_net,
) -> ir.SweepConfig:
    cfg = ir.SweepConfig()
    cfg.n_sweep = int(eff_n_sweep)
    cfg.width = int(width)
    cfg.n_threads = eff_threads
    cfg.n_steps = nstep_int
    cfg.retain_traces = bool(retain_traces)
    cfg.shared_noise = bool(shared_noise)
    cfg.seed = 42 if validated_seed is None else validated_seed
    if hasattr(cfg, "has_seed"):
        cfg.has_seed = validated_seed is not None
    if validated_row_seeds is not None:
        cfg.row_seeds = validated_row_seeds
    cfg.feature_names = [str(f) for f in features] if features is not None else []
    cfg.feature_params = _lower_feature_params(feature_params)
    if feature_monitor_indices is not None:
        fmi_list = [int(i) for i in feature_monitor_indices]
        cfg.feature_monitor_indices = fmi_list
        cfg.feature_monitor_idx = fmi_list[0] if fmi_list else int(feature_monitor_idx)
    else:
        cfg.feature_monitor_idx = int(feature_monitor_idx)
    cfg.overrides = overrides
    cfg.worker_scratch_budget_bytes = int(worker_scratch_budget_bytes)
    if device is not None:
        cfg.device = str(device)
    if initial_states is not None:
        cfg.initial_states = _lower_sweep_initial_states(initial_states, net_spec, compiled_net, eff_n_sweep)
    return cfg


def run_ir_sweep(
    network_set,
    nstep: Optional[int] = None,
    param_grid: Optional[Mapping[str, Sequence[float]]] = None,
    *,
    monitors: Optional[Sequence] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    width: int = 8,
    n_threads: int = 0,
    n_workers: Optional[int] = None,
    retain_traces: bool = True,
    features: Optional[Sequence[str]] = None,
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]] = None,
    feature_monitor_idx: int = 0,
    feature_monitor_indices: Optional[Sequence[int]] = None,
    shared_noise: bool = False,
    seed: Optional[int] = None,
    row_seeds: Optional[Sequence[int]] = None,
    rng_mode: Optional[str] = None,
    worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
    profile: Optional[Union[str, ir.ScientificProfile]] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    n_sweep: Optional[int] = None,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    device: Optional[str] = None,
) -> ir.SweepResult:
    """Lower a mosaic ``NetworkSet`` / ``mosaic.Simulator`` or classic ``Simulator`` and run a SIMD IR sweep."""
    from collections.abc import Mapping as _MappingABC

    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    if isinstance(nstep, _MappingABC) and param_grid is None:
        param_grid, nstep = nstep, None

    validated_seed = _validate_u64_seed(seed, "seed") if seed is not None else None
    validated_row_seeds = _validate_u64_seed_seq(row_seeds, "row_seeds") if row_seeds is not None else None
    eff_threads = _resolve_sweep_threads(n_threads, n_workers)
    eff_n_sweep = _resolve_eff_n_sweep(param_grid, n_sweep)

    is_classic = _is_classic_simulator(network_set)
    if is_classic:
        net_spec, mon_specs, nstep_int, initial_states, override_target = _prepare_classic_sweep_inputs(
            network_set, nstep, n_steps, simulation_length, profile, coupling_schedule, rng_mode, monitors, subnet_monitors, param_grid, initial_states
        )
    else:
        net_spec, mon_specs, nstep_int, override_target, monitors, subnet_monitors = _prepare_mosaic_sweep_inputs(
            network_set, nstep, n_steps, simulation_length, profile, coupling_schedule, rng_mode, monitors, subnet_monitors
        )

    if seed is not None or row_seeds is not None:
        _clear_rng_state_for_explicit_seed(net_spec, mon_specs)
    _presize_swept_projection_cv(net_spec, param_grid, override_target, is_classic)

    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    overrides = lower_sweep_overrides(
        override_target, net_spec, compiled_net, param_grid,
        monitors=monitors, mon_specs=mon_specs, subnet_monitors=subnet_monitors,
    )
    cfg = _build_sweep_config(
        eff_n_sweep, width, eff_threads, nstep_int, retain_traces, shared_noise,
        validated_seed, validated_row_seeds, features, feature_params,
        feature_monitor_idx, feature_monitor_indices, overrides,
        worker_scratch_budget_bytes, device, initial_states, net_spec, compiled_net,
    )
    return ir.SweepRunner(compiled_net, mon_plan, cfg).run()


def _clone_feature_params_with_fs(
    eff_fp: ir.FeatureParams,
    fs: float,
) -> ir.FeatureParams:
    """Clone an ``ir.FeatureParams`` preserving all fields while overriding ``fs``."""
    cloned = ir.FeatureParams.from_options(eff_fp)
    cloned.fs = float(fs)
    return cloned


def _recompute_banded_welch_from_trace(
    trace_5d: np.ndarray,
    welch_names: Sequence[str],
    fs: float,
    fp: ir.FeatureParams,
    *,
    times_ms: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Recompute spectral/coherence features from a retained 5D trace with per-subnet *fs*."""
    from tvb.simulator.backend.cpp import features as _feat_mod

    arr = np.asarray(trace_5d, dtype=np.float64)
    n_sweep = arr.shape[0]
    kw: Dict[str, object] = {
        "fs": float(fs),
        "order": int(fp.order),
        "bins": int(fp.bins),
        "burn_in_ms": float(fp.burn_in_ms),
        "windows_ms": list(fp.windows_ms),
        "fc_shrinkage": float(fp.fc_shrinkage),
        "welch_nperseg": int(fp.welch_nperseg),
        "welch_noverlap": int(fp.welch_noverlap),
        "welch_log": bool(fp.welch_log),
        "soft_peak_temp": float(fp.soft_peak_temp),
        "spatial_reduction": fp.spatial_reduction,
        "roi_indices": list(fp.roi_indices),
        "stft_win_samples": int(fp.stft_win_samples),
        "stft_hop_samples": int(fp.stft_hop_samples),
        "stft_f_max_hz": float(fp.stft_f_max_hz),
    }
    if times_ms is not None:
        kw["times_ms"] = np.asarray(times_ms, dtype=np.float64)
    if fp.has_band:
        kw["lo"] = float(fp.lo)
        kw["hi"] = float(fp.hi)

    has_windows = bool(fp.windows_ms)
    per_sweep: Dict[str, List[np.ndarray]] = {str(fn): [] for fn in welch_names}
    for si in range(n_sweep):
        # arr[si] is 4D (n_emit, n_voi, n_space, n_modes): matches _unpack_time_first_layout(had_4d=True).
        res_pairs = _feat_mod.compute_features(arr[si], list(welch_names), **kw)
        for fn, val in res_pairs:
            v_arr = np.asarray(val, dtype=np.float64)
            if fn == "psd_raw" and not has_windows:
                # Row 0 along axis 0 is freqs when unwindowed -> strip to (n_voi, n_sp_out, n_modes, n_freq).
                if v_arr.ndim >= 2 and v_arr.shape[0] == arr.shape[2] + 1:
                    v_arr = v_arr[1:]
            per_sweep[str(fn)].append(v_arr)
    return {
        fn: np.stack(chunks, axis=0)
        for fn, chunks in per_sweep.items()
        if chunks
    }


def _rescale_spectrum_stats_and_moments(
    fdict: Dict[str, np.ndarray], ratio: float, has_windows: bool
) -> None:
    """Rescale unbanded spectrum_stats / spectrum_moments along the component axis."""
    if "spectrum_stats" in fdict:
        ss = fdict["spectrum_stats"].copy()
        ax = 2 if (has_windows and ss.ndim >= 6) else 1
        view = np.moveaxis(ss, ax, 0)
        view[0] *= ratio
        view[1] *= ratio
        view[2] /= ratio
        fdict["spectrum_stats"] = ss
    if "spectrum_moments" in fdict:
        sm = fdict["spectrum_moments"].copy()
        ax = 2 if (has_windows and sm.ndim >= 6) else 1
        view = np.moveaxis(sm, ax, 0)
        view[0] /= ratio
        for k_ord in range(1, view.shape[0]):
            view[k_ord] *= ratio ** k_ord
        fdict["spectrum_moments"] = sm


def _unwrap_mosaic_sim_sweep_target(
    network_set, monitors, subnet_monitors, monitor, nstep, n_steps, simulation_length, rng_mode
):
    mosaic_rng_default: Optional[str] = None
    if _is_mosaic_simulator(network_set):
        network_set, monitors, subnet_monitors, simulation_length, mosaic_rng_default = _extract_mosaic_sim_sweep_defaults(
            network_set, monitors, subnet_monitors, monitor, nstep, n_steps, simulation_length
        )
    eff_rng_mode = str(rng_mode) if rng_mode is not None else str(mosaic_rng_default or "philox")
    return network_set, monitors, subnet_monitors, simulation_length, eff_rng_mode


def _resolve_periodic_subnet_monitors(mon_cls, mp: int, subnets_in, dt0: float, master_clock_local: bool):
    return {
        sn.name: [mon_cls(period=float(mp) * (dt0 if master_clock_local else float(sn.scheme.dt)))]
        for sn in subnets_in
    }


def _build_auto_mon_map_for_mode(mon_mode: str, monitor_period, bold_period, subnets_in, dt0: float, master_clock_local: bool):
    from tvb.simulator import monitors as tvb_mon

    if mon_mode == "tavg":
        mp = 1 if monitor_period is None else int(monitor_period)
        return None if mp <= 1 else _resolve_periodic_subnet_monitors(tvb_mon.TemporalAverage, mp, subnets_in, dt0, master_clock_local), True
    if mon_mode == "subsample":
        mp = max(1, 1 if monitor_period is None else int(monitor_period))
        return _resolve_periodic_subnet_monitors(tvb_mon.SubSample, mp, subnets_in, dt0, master_clock_local), True
    if mon_mode == "bold":
        bp = float(bold_period) if bold_period is not None else 2000.0
        return {sn.name: [tvb_mon.Bold(period=bp)] for sn in subnets_in}, True
    return None, False


def _resolve_auto_monitor_setup(
    monitor: Optional[str], monitor_period, bold_period, subnets_in, dt0: float,
    master_clock_local: bool, eff_monitors, eff_subnet_monitors, eff_retain_traces: bool
):
    if monitor is None or eff_monitors is not None or eff_subnet_monitors is not None:
        return eff_subnet_monitors, eff_retain_traces, False
    mon_mode = str(monitor).lower()
    if mon_mode == "raw":
        return eff_subnet_monitors, eff_retain_traces, True
    if mon_mode in ("features", "none"):
        return eff_subnet_monitors, False, True
    sm, matched = _build_auto_mon_map_for_mode(mon_mode, monitor_period, bold_period, subnets_in, dt0, master_clock_local)
    if matched:
        return (sm if sm is not None else eff_subnet_monitors), eff_retain_traces, True
    raise ValueError(
        f"Unsupported monitor={monitor!r}; expected one of 'tavg', 'raw', 'subsample', 'bold', 'features', or 'none'."
    )


def _can_use_global_ctavg(subnets_in, same_dt: bool) -> bool:
    if same_dt or len(subnets_in) <= 1:
        return False
    if len({len(np.atleast_1d(sn.model.cvar)) for sn in subnets_in}) != 1:
        return False
    n_idx_raw = [getattr(sn, "node_indices", None) for sn in subnets_in]
    if all(idx is None for idx in n_idx_raw):
        return True
    if any(idx is None for idx in n_idx_raw):
        return False
    total_n = sum(int(sn.nnodes) for sn in subnets_in)
    flat_idx = np.concatenate([np.asarray(idx, dtype=np.int64).ravel() for idx in n_idx_raw])
    return flat_idx.size == total_n and bool(np.array_equal(np.sort(flat_idx), np.arange(total_n)))


def _find_ta_period_in_monitors(mon_list) -> Optional[float]:
    from tvb.simulator import monitors as tvb_mon

    for existing_m in (mon_list or ()):
        if isinstance(existing_m, tvb_mon.TemporalAverage) and not isinstance(existing_m, tvb_mon.AfferentCouplingTemporalAverage):
            return float(existing_m.period)
    return None


def _find_master_ta_period(subnets_in, eff_subnet_monitors: dict, dt0: float) -> Optional[float]:
    for sn_f in subnets_in:
        if abs(float(sn_f.scheme.dt) - dt0) <= 1e-12 * max(1.0, dt0):
            return _find_ta_period_in_monitors(eff_subnet_monitors.get(sn_f.name, ()))
    return None


def _build_local_ac_monitor(
    sn, sn_list, ta_period: Optional[float], subnet_index: dict, same_dt: bool, dt0: float,
    master_grid_zoh: bool, master_clock_local: bool, prof_enum, eff_rng_mode: str, flush_partial_tail: bool
):
    from tvb.simulator import monitors as tvb_mon

    eff_ta = ta_period if ta_period is not None else _find_ta_period_in_monitors(sn_list)
    use_mc_ac = (not same_dt) and (master_grid_zoh or master_clock_local)
    eff_dt_ac = dt0 if use_mc_ac else float(sn.scheme.dt)
    if eff_ta is not None and eff_ta > eff_dt_ac * (1.0 + 1e-6):
        c_mon = tvb_mon.AfferentCouplingTemporalAverage(period=eff_ta)
    else:
        c_mon = tvb_mon.AfferentCoupling()
    if use_mc_ac and prof_enum != ir.ScientificProfile.MosaicLegacy:
        c_mon = _lower_monitor(
            c_mon, profile=prof_enum, scope=ir.MonitorScope.Local, subnet_idx=subnet_index[sn.name],
            mode_reduction=ir.ModeReduction.Preserve, dt_fallback=dt0, rng_mode=eff_rng_mode, subnet_hint=sn,
        )
        c_mon.use_master_clock = True
        if c_mon.kind == ir.MonitorKind.AfferentCouplingTemporalAverage and flush_partial_tail:
            c_mon.flush_partial_tail = True
    return c_mon


def _normalize_auto_ctavg_subnet_map(eff_monitors, eff_subnet_monitors, subnets_in):
    from tvb.simulator import monitors as tvb_mon

    if eff_monitors is None and eff_subnet_monitors is None:
        return {sn.name: [tvb_mon.Raw()] for sn in subnets_in}
    if eff_subnet_monitors is None:
        return {}
    return {k: list(v) if v is not None else [] for k, v in eff_subnet_monitors.items()}


def _attach_auto_ctavg_monitors(
    subnets_in, subnet_index, same_dt: bool, dt0: float, master_grid_zoh: bool, master_clock_local: bool,
    prof_enum, eff_rng_mode: str, flush_partial_tail: bool, eff_monitors, eff_subnet_monitors
):
    from tvb.simulator import monitors as tvb_mon

    auto_ctavg_mon_ids: set = set()
    eff_subnet_monitors = _normalize_auto_ctavg_subnet_map(eff_monitors, eff_subnet_monitors, subnets_in)
    if _can_use_global_ctavg(subnets_in, same_dt):
        fast_ta_period = _find_master_ta_period(subnets_in, eff_subnet_monitors, dt0)
        if fast_ta_period is not None and fast_ta_period > dt0 * (1.0 + 1e-6):
            c_mon = tvb_mon.AfferentCouplingTemporalAverage(period=fast_ta_period)
        else:
            c_mon = tvb_mon.AfferentCoupling()
        auto_ctavg_mon_ids.add(id(c_mon))
        return list(eff_monitors or ()) + [c_mon], eff_subnet_monitors, auto_ctavg_mon_ids

    master_ta_period = _find_master_ta_period(subnets_in, eff_subnet_monitors, dt0) if (not same_dt and (master_grid_zoh or master_clock_local)) else None
    for sn in subnets_in:
        sn_list = eff_subnet_monitors.setdefault(sn.name, [])
        c_mon = _build_local_ac_monitor(
            sn, sn_list, master_ta_period, subnet_index, same_dt, dt0,
            master_grid_zoh, master_clock_local, prof_enum, eff_rng_mode, flush_partial_tail,
        )
        auto_ctavg_mon_ids.add(id(c_mon))
        sn_list.append(c_mon)
    return eff_monitors, eff_subnet_monitors, auto_ctavg_mon_ids


def _lower_single_mosaic_legacy_sweep_mon(
    mon_obj, *, scope, si_idx: int, dt_fb: float, sn_hint, prof_enum, dt0: float,
    eff_rng_mode: str, same_dt: bool, master_clock_local: bool, master_grid_zoh: bool,
    auto_per_subnet_monitors: bool, flush_partial_tail: bool, auto_ctavg_mon_ids: set,
):
    from tvb.simulator import monitors as tvb_mon

    legacy_types = (
        tvb_mon.Raw, tvb_mon.SubSample, tvb_mon.TemporalAverage,
        tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage,
    )
    if isinstance(mon_obj, ir.MonitorSpec) or not isinstance(mon_obj, legacy_types):
        return mon_obj
    was_ac = id(mon_obj) in auto_ctavg_mon_ids
    use_mc = scope == ir.MonitorScope.Local and (master_clock_local or (was_ac and not same_dt and master_grid_zoh))
    mon_mode_red = (
        ir.ModeReduction.Preserve
        if isinstance(mon_obj, (tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage))
        else ir.ModeReduction.Sum
    )
    spec = _lower_monitor(
        mon_obj, profile=prof_enum, scope=scope, subnet_idx=si_idx, mode_reduction=mon_mode_red,
        dt_fallback=(dt0 if use_mc else dt_fb), rng_mode=eff_rng_mode, subnet_hint=sn_hint,
    )
    spec.mosaic_legacy_timestamps = True
    if use_mc:
        spec.use_master_clock = True
    tail_kinds = (ir.MonitorKind.TemporalAverage, ir.MonitorKind.AfferentCouplingTemporalAverage)
    if spec.kind in tail_kinds and (was_ac or auto_per_subnet_monitors or flush_partial_tail):
        spec.flush_partial_tail = True
    if was_ac:
        auto_ctavg_mon_ids.add(id(spec))
    return spec


def _apply_mosaic_legacy_sweep_lowering(
    eff_monitors, eff_subnet_monitors, subnets_in, subnet_index, prof_enum, dt0: float,
    eff_rng_mode: str, same_dt: bool, master_clock_local: bool, master_grid_zoh: bool,
    auto_per_subnet_monitors: bool, flush_partial_tail: bool, auto_ctavg_mon_ids: set,
):
    kw = {
        "prof_enum": prof_enum,
        "dt0": dt0,
        "eff_rng_mode": eff_rng_mode,
        "same_dt": same_dt,
        "master_clock_local": master_clock_local,
        "master_grid_zoh": master_grid_zoh,
        "auto_per_subnet_monitors": auto_per_subnet_monitors,
        "flush_partial_tail": flush_partial_tail,
        "auto_ctavg_mon_ids": auto_ctavg_mon_ids,
    }
    if eff_monitors is not None:
        default_sn_hint = subnets_in[0] if len(subnets_in) == 1 else None
        eff_monitors = [
            _lower_single_mosaic_legacy_sweep_mon(
                m, scope=ir.MonitorScope.Global, si_idx=0, dt_fb=dt0, sn_hint=default_sn_hint, **kw
            )
            for m in eff_monitors
        ]
    if eff_subnet_monitors is not None:
        eff_subnet_monitors = {
            sname: [
                _lower_single_mosaic_legacy_sweep_mon(
                    m, scope=ir.MonitorScope.Local, si_idx=subnet_index[sname],
                    dt_fb=float(subnets_in[subnet_index[sname]].scheme.dt),
                    sn_hint=subnets_in[subnet_index[sname]], **kw
                )
                for m in (mlist or ())
            ]
            for sname, mlist in eff_subnet_monitors.items()
        }
    return eff_monitors, eff_subnet_monitors


def _make_tagged_monitor_tuple(mon, default_is_local: bool, default_si: int, auto_ctavg_mon_ids: set):
    is_ac = id(mon) in auto_ctavg_mon_ids
    if isinstance(mon, ir.MonitorSpec):
        return (mon, mon.scope == ir.MonitorScope.Local, int(mon.subnet_idx), is_ac)
    return (mon, default_is_local, default_si, is_ac)


def _build_tagged_monitors_inventory(eff_monitors, eff_subnet_monitors, subnets_in, subnet_index, auto_ctavg_mon_ids: set):
    if eff_monitors is None and eff_subnet_monitors is None:
        return [(None, True, si, False) for si in range(len(subnets_in))], True
    tagged_mons = [
        _make_tagged_monitor_tuple(mon, False, 0, auto_ctavg_mon_ids)
        for mon in (eff_monitors or ())
    ]
    for sname, mon_list in (eff_subnet_monitors or {}).items():
        si = subnet_index[sname]
        for mon in (mon_list or ()):
            tagged_mons.append(_make_tagged_monitor_tuple(mon, True, si, auto_ctavg_mon_ids))
    return tagged_mons, False


def _is_bw_mon(mon_obj) -> bool:
    from tvb.simulator import monitors as tvb_mon

    return mon_obj.kind == ir.MonitorKind.BalloonWindkessel if isinstance(mon_obj, ir.MonitorSpec) else isinstance(mon_obj, tvb_mon.BalloonWindkessel)


def _is_bold_mon(mon_obj) -> bool:
    from tvb.simulator import monitors as tvb_mon

    return mon_obj.kind in (ir.MonitorKind.Bold, ir.MonitorKind.BoldRegionROI) if isinstance(mon_obj, ir.MonitorSpec) else isinstance(mon_obj, tvb_mon.Bold)


def _is_raw_mon(mon_obj) -> bool:
    from tvb.simulator import monitors as tvb_mon

    if mon_obj is None:
        return True
    if isinstance(mon_obj, ir.MonitorSpec):
        return mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.SubSample)
    return isinstance(mon_obj, (tvb_mon.Raw, tvb_mon.SubSample)) and not isinstance(mon_obj, tvb_mon.AfferentCoupling)


def _is_zoh_mon(mon_obj) -> bool:
    from tvb.simulator import monitors as tvb_mon

    if mon_obj is None:
        return True
    if isinstance(mon_obj, ir.MonitorSpec):
        return mon_obj.kind in (
            ir.MonitorKind.Raw, ir.MonitorKind.TemporalAverage, ir.MonitorKind.SubSample,
            ir.MonitorKind.AfferentCoupling, ir.MonitorKind.AfferentCouplingTemporalAverage,
        )
    return isinstance(
        mon_obj,
        (tvb_mon.Raw, tvb_mon.TemporalAverage, tvb_mon.SubSample, tvb_mon.AfferentCoupling, tvb_mon.AfferentCouplingTemporalAverage),
    )


def _is_point_raw_mon(mon_obj) -> bool:
    from tvb.simulator import monitors as tvb_mon

    if mon_obj is None:
        return True
    if isinstance(mon_obj, ir.MonitorSpec):
        return mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.AfferentCoupling)
    return isinstance(mon_obj, tvb_mon.Raw) and not isinstance(mon_obj, tvb_mon.AfferentCouplingTemporalAverage)


def _mon_dt_samp(mon_obj, is_local: bool, si: int, subnets_in, dt0: float) -> float:
    from tvb.simulator import monitors as tvb_mon

    use_mc = isinstance(mon_obj, ir.MonitorSpec) and bool(getattr(mon_obj, "use_master_clock", False))
    base_dt = dt0 if (not is_local or use_mc) else float(subnets_in[si].scheme.dt)
    if mon_obj is None:
        return base_dt
    is_point_spec = isinstance(mon_obj, ir.MonitorSpec) and mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.AfferentCoupling)
    is_point_py = isinstance(mon_obj, tvb_mon.Raw) and not isinstance(mon_obj, tvb_mon.AfferentCouplingTemporalAverage)
    if is_point_spec or is_point_py:
        return base_dt
    p_val = float(getattr(mon_obj, "period", 0.0) or 0.0)
    if p_val > 0.0 and base_dt > 0.0:
        return float(max(1, int(round(p_val / base_dt)))) * base_dt
    return base_dt


def _collect_local_feature_candidates(tagged_mons, prefer_raw_feature_monitor: bool):
    raw_by_sn: Dict[int, int] = {}
    primary_by_sn: Dict[int, int] = {}
    fallback_bold_by_sn: Dict[int, int] = {}
    for mi, (mon_obj, is_local, si, is_ac) in enumerate(tagged_mons):
        if not is_local or is_ac or _is_bw_mon(mon_obj):
            continue
        if prefer_raw_feature_monitor and _is_raw_mon(mon_obj):
            raw_by_sn.setdefault(si, mi)
        elif _is_bold_mon(mon_obj):
            fallback_bold_by_sn.setdefault(si, mi)
        else:
            primary_by_sn.setdefault(si, mi)
    return raw_by_sn, primary_by_sn, fallback_bold_by_sn


def _select_feature_monitor_indices(
    feature_monitor_indices, features, feature_monitor_idx: int, is_default_auto_raw: bool,
    subnets_in, tagged_mons, prefer_raw_feature_monitor: bool,
) -> Optional[List[int]]:
    if feature_monitor_indices is not None:
        return [int(i) for i in feature_monitor_indices]
    if not (features and int(feature_monitor_idx) == 0):
        return None
    if is_default_auto_raw:
        return list(range(len(subnets_in)))
    raw_by_sn, primary_by_sn, fallback_bold_by_sn = _collect_local_feature_candidates(
        tagged_mons, prefer_raw_feature_monitor
    )
    per_sn_fmis = [
        pick
        for si in range(len(subnets_in))
        for pick in (
            raw_by_sn.get(si) if (prefer_raw_feature_monitor and si in raw_by_sn)
            else primary_by_sn.get(si, fallback_bold_by_sn.get(si)),
        )
        if pick is not None
    ]
    return per_sn_fmis if per_sn_fmis else None


def _report_sweep_progress(progress, ir_res, width: int) -> None:
    if progress is None or progress is False:
        return
    n_done = int(getattr(ir_res, "n_completed", ir_res.n_sweep))
    n_tot = int(ir_res.n_sweep)
    if callable(progress):
        try:
            progress(n_done, n_tot)
        except TypeError:
            progress(n_done)
        return
    if progress is True:
        try:
            import tqdm.auto

            with tqdm.auto.tqdm(total=n_tot, desc=f"cpp-ir(width={int(width)})", unit="row") as pbar:
                pbar.update(n_done)
        except Exception:
            pass


def _extract_sweep_param_grid_arrays(param_grid, n_sweep_int: int):
    if not param_grid:
        return None, np.zeros((n_sweep_int, 0), dtype=np.float32)
    param_keys = [str(k) for k in param_grid.keys()]
    cols = [np.asarray(v, dtype=np.float32).ravel() for v in param_grid.values()]
    sweep_values = np.column_stack(cols).astype(np.float32) if len(cols) > 1 else cols[0].reshape(-1, 1)
    return param_keys, sweep_values


def _get_sn_init_obs_for_zoh(
    si: int, mon_obj, subnets_in, initial_states, n_sweep_eff: int, mode_red_eff, cache: Dict[int, np.ndarray]
) -> np.ndarray:
    from tvb.simulator import monitors as tvb_mon

    if si not in cache:
        sn_obj = subnets_in[si]
        m_info = _lookup_model_info(sn_obj.model, allow_custom=True)
        shape = (int(m_info.n_svar), int(sn_obj.nnodes), int(getattr(sn_obj.model, "number_of_modes", 1)))
        if initial_states is not None and si < len(initial_states) and initial_states[si] is not None:
            arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
            cache[si] = arr if (arr.ndim == 4 and arr.shape == (n_sweep_eff,) + shape) else arr.reshape(shape)
        else:
            cache[si] = np.zeros(shape, dtype=np.float32)
    voi_specs = _extract_voi_specs(subnets_in[si].model)
    if isinstance(mon_obj, ir.MonitorSpec):
        voi_idx = list(mon_obj.voi_indices)
    elif mon_obj is not None:
        voi_idx = _monitor_voi_indices(
            mon_obj,
            is_raw_base=isinstance(mon_obj, tvb_mon.Raw) and not isinstance(mon_obj, tvb_mon.RawVoi),
        )
    else:
        voi_idx = []
    return _compute_init_voi_obs(cache[si], voi_specs, mode_red_eff, voi_idx)


def _mon_local_istep(mon_obj, sn_dt_val: float) -> int:
    if _is_point_raw_mon(mon_obj):
        return 1
    p_val = float(getattr(mon_obj, "period", 0.0) or 0.0)
    return max(1, int(round(p_val / sn_dt_val))) if (p_val > 0.0 and sn_dt_val > 0.0) else 1


def _zoh_cat(mon_obj, is_ac_flag: bool) -> str:
    if is_ac_flag:
        return "ctavg"
    return "raw" if _is_raw_mon(mon_obj) else "tavg"


def _mon_emit_cadence_and_cat(mon_c, is_local_c: bool, si_c: int, is_ac_c: bool, subnets_in, dt0: float):
    use_mc_c = isinstance(mon_c, ir.MonitorSpec) and bool(getattr(mon_c, "use_master_clock", False))
    on_master = (not is_local_c) or use_mc_c
    k_c = 1 if on_master else max(1, int(round(float(subnets_in[si_c].scheme.dt) / dt0)))
    dt_c = dt0 if on_master else float(subnets_in[si_c].scheme.dt)
    et_c = k_c * _mon_local_istep(mon_c, dt_c)
    cat_c = _zoh_cat(mon_c, is_ac_c)
    has_tail = isinstance(mon_c, ir.MonitorSpec) and bool(getattr(mon_c, "flush_partial_tail", False))
    return k_c, et_c, cat_c, has_tail


def _compute_zoh_target_emit_ticks(tagged_mons, subnets_in, dt0: float):
    min_emit: Dict[str, int] = {}
    master_emit: Dict[str, int] = {}
    has_tail_by_cat: Dict[str, bool] = {}
    for mon_c, is_local_c, si_c, is_ac_c in tagged_mons:
        if _is_bw_mon(mon_c) or _is_bold_mon(mon_c) or not _is_zoh_mon(mon_c):
            continue
        k_c, et_c, cat_c, has_tail = _mon_emit_cadence_and_cat(mon_c, is_local_c, si_c, is_ac_c, subnets_in, dt0)
        if cat_c not in min_emit or et_c < min_emit[cat_c]:
            min_emit[cat_c] = et_c
        if k_c == 1 and (cat_c not in master_emit or et_c < master_emit[cat_c]):
            master_emit[cat_c] = et_c
        if has_tail:
            has_tail_by_cat[cat_c] = True
    return {**min_emit, **master_emit}, has_tail_by_cat


def _reaverage_master_grid_windows(t_m: np.ndarray, d_m: np.ndarray, target_ticks: int, has_tail: bool):
    n_tot = int(d_m.shape[1])
    n_full, rem = n_tot // target_ticks, n_tot % target_ticks
    t_parts, d_parts = [], []
    if n_full > 0:
        full_end = n_full * target_ticks
        t_parts.append(t_m[:full_end].reshape(n_full, target_ticks).mean(axis=1).astype(np.float64))
        d_parts.append(
            d_m[:, :full_end, ...].reshape(d_m.shape[0], n_full, target_ticks, *d_m.shape[2:]).mean(axis=2).astype(np.float32)
        )
    if has_tail and rem > 0:
        tail_start = n_full * target_ticks
        t_parts.append(np.array([float(t_m[tail_start:].mean())], dtype=np.float64))
        d_parts.append(d_m[:, tail_start:, ...].mean(axis=1, keepdims=True).astype(np.float32))
    if t_parts:
        return np.concatenate(t_parts, axis=0), np.ascontiguousarray(np.concatenate(d_parts, axis=1), dtype=np.float32)
    return np.array([], dtype=np.float64), np.empty((d_m.shape[0], 0, *d_m.shape[2:]), dtype=np.float32)


def _is_unit_tavg_or_point(mon, sn_dt_j: float) -> bool:
    from tvb.simulator import monitors as tvb_mon

    if _is_point_raw_mon(mon):
        return True
    if isinstance(mon, ir.MonitorSpec):
        return mon.kind == ir.MonitorKind.TemporalAverage and float(mon.period) <= sn_dt_j * (1.0 + 1e-6)
    return (
        isinstance(mon, tvb_mon.TemporalAverage)
        and not isinstance(mon, tvb_mon.AfferentCouplingTemporalAverage)
        and float(mon.period) <= sn_dt_j * (1.0 + 1e-6)
    )


def _maybe_zoh_expand_sweep_stream(
    t_np: np.ndarray, d_np: np.ndarray, mon, is_local: bool, si: int, is_ac: bool,
    use_mc_mon: bool, subnets_in, dt0: float, nstep: int, prof_enum, target_emit_ticks_by_cat: dict,
    has_tail_by_cat: dict, initial_states, n_sweep_eff: int, mode_red_eff, init_cache: dict,
):
    from tvb.simulator import monitors as tvb_mon

    k_j = max(1, int(round(float(subnets_in[si].scheme.dt) / dt0)))
    sn_dt_j = float(subnets_in[si].scheme.dt)
    if not (is_local and not use_mc_mon and _is_zoh_mon(mon) and int(nstep) > 0 and k_j > 1 and _mon_local_istep(mon, sn_dt_j) == 1):
        return t_np, d_np, (not is_local) or use_mc_mon or (k_j == 1)
    is_pt_eff = _is_unit_tavg_or_point(mon, sn_dt_j)
    is_ac_obj = isinstance(mon, tvb_mon.AfferentCoupling) or (isinstance(mon, ir.MonitorSpec) and mon.kind == ir.MonitorKind.AfferentCoupling)
    init_obs = _get_sn_init_obs_for_zoh(si, mon, subnets_in, initial_states, n_sweep_eff, mode_red_eff, init_cache) if (is_pt_eff and not is_ac and not is_ac_obj) else None
    t_m, d_m = _zoh_expand_trace(
        t_np, d_np, K=k_j, nstep=int(nstep), dt0=dt0, profile=prof_enum,
        time_axis=1, init_obs=init_obs, is_point_raw=is_pt_eff,
    )
    cat_j = _zoh_cat(mon, is_ac)
    target_ticks = target_emit_ticks_by_cat.get(cat_j, 1)
    if target_ticks == 1:
        return t_m, d_m, True
    has_tail = bool(has_tail_by_cat.get(cat_j, False) or (isinstance(mon, ir.MonitorSpec) and getattr(mon, "flush_partial_tail", False)))
    t_w, d_w = _reaverage_master_grid_windows(t_m, d_m, target_ticks, has_tail)
    return t_w, d_w, True


def _store_ac_sweep_trace(ctavg: dict, d_np: np.ndarray, is_local: bool, si: int, subnets_in) -> None:
    if is_local:
        ctavg[subnets_in[si].name] = d_np
        return
    if all(getattr(sn, "node_indices", None) is not None for sn in subnets_in):
        for sn in subnets_in:
            idx_arr = np.asarray(sn.node_indices, dtype=np.intp).ravel()
            ctavg[sn.name] = np.ascontiguousarray(d_np[:, :, :, idx_arr, :])
        return
    off = 0
    for sn in subnets_in:
        nn = int(sn.nnodes)
        ctavg[sn.name] = np.ascontiguousarray(d_np[:, :, :, off : off + nn, :])
        off += nn


def _check_aligned_stream_times(stream_times_by_cat: Dict[str, List[Tuple[str, np.ndarray]]]) -> None:
    for cat_chk, entries_chk in stream_times_by_cat.items():
        if len(entries_chk) <= 1:
            continue
        ref_lbl, ref_t = entries_chk[0]
        for oth_lbl, oth_t in entries_chk[1:]:
            if ref_t.shape != oth_t.shape or (ref_t.size > 0 and not np.allclose(ref_t, oth_t, rtol=1e-5, atol=1e-5)):
                raise ValueError(
                    f"master_grid_zoh=True cannot align mismatched multi-rate "
                    f"{cat_chk!r} monitor grids ({ref_lbl!r}: len={len(ref_t)} vs "
                    f"{oth_lbl!r}: len={len(oth_t)}); use commensurate periods, "
                    f"master-rate monitors, or master_grid_zoh=False."
                )


@dataclass
class _SweepUnpackAccum:
    tavg: Dict[str, np.ndarray] = field(default_factory=dict)
    ctavg: Dict[str, np.ndarray] = field(default_factory=dict)
    raw_out: Optional[Dict[str, np.ndarray]] = None
    raw_times_map: Dict[str, np.ndarray] = field(default_factory=dict)
    bold_out: Optional[Dict[str, np.ndarray]] = None
    bw_global: Optional[Tuple[np.ndarray, np.ndarray]] = None
    bw_local: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    times: Optional[np.ndarray] = None
    times_is_master: bool = False
    global_trace: Optional[np.ndarray] = None


def _unpack_default_auto_raw_outputs(
    mon_outputs, subnets_in, dt0: float, nstep: int, prof_enum, master_grid_zoh: bool,
    eff_retain_traces: bool, initial_states, n_sweep_eff: int, mode_red_eff,
) -> _SweepUnpackAccum:
    acc = _SweepUnpackAccum(raw_out={})
    init_cache: Dict[int, np.ndarray] = {}
    for si, sn in enumerate(subnets_in):
        t_np = np.asarray(mon_outputs[si][0], dtype=np.float64)
        d_np = np.asarray(mon_outputs[si][1], dtype=np.float32)
        k_j = max(1, int(round(float(sn.scheme.dt) / dt0)))
        if master_grid_zoh and eff_retain_traces and int(nstep) > 0 and k_j > 1:
            t_np, d_np = _zoh_expand_trace(
                t_np, d_np, K=k_j, nstep=int(nstep), dt0=dt0, profile=prof_enum,
                time_axis=1, init_obs=_get_sn_init_obs_for_zoh(si, None, subnets_in, initial_states, n_sweep_eff, mode_red_eff, init_cache),
                is_point_raw=True,
            )
        if acc.times is None:
            acc.times = t_np
        if eff_retain_traces:
            acc.tavg[sn.name] = d_np
            acc.raw_out[sn.name] = d_np
            acc.raw_times_map[sn.name] = t_np
    return acc


def _route_local_retained_trace(acc: _SweepUnpackAccum, sname: str, t_np: np.ndarray, d_np: np.ndarray, is_raw: bool) -> None:
    if not is_raw:
        acc.tavg[sname] = d_np
        return
    acc.raw_out = acc.raw_out or {}
    acc.raw_out[sname] = d_np
    acc.raw_times_map[sname] = t_np
    acc.tavg.setdefault(sname, d_np)


def _route_global_retained_trace(acc: _SweepUnpackAccum, subnets_in, t_np: np.ndarray, d_np: np.ndarray, is_raw: bool) -> None:
    acc.global_trace = d_np
    if len(subnets_in) == 1 and (not is_raw or subnets_in[0].name not in acc.tavg):
        acc.tavg[subnets_in[0].name] = d_np
    if is_raw:
        acc.raw_out = acc.raw_out or {}
        raw_key = "global" if len(subnets_in) > 1 else subnets_in[0].name
        acc.raw_out[raw_key] = d_np
        acc.raw_times_map[raw_key] = t_np


def _route_retained_monitor_trace(
    acc: _SweepUnpackAccum, t_np: np.ndarray, d_np: np.ndarray, is_bold: bool, is_raw: bool,
    is_local: bool, si: int, subnets_in
) -> None:
    if is_bold:
        acc.bold_out = acc.bold_out or {}
        acc.bold_out[subnets_in[si].name if (is_local or len(subnets_in) == 1) else "global"] = d_np
    elif is_local:
        _route_local_retained_trace(acc, subnets_in[si].name, t_np, d_np, is_raw)
    else:
        _route_global_retained_trace(acc, subnets_in, t_np, d_np, is_raw)


def _resolve_sweep_stream_with_zoh(
    t_np: np.ndarray, d_np: np.ndarray, mon, is_local: bool, si: int, is_ac: bool,
    use_mc_mon: bool, subnets_in, dt0: float, nstep: int, prof_enum,
    target_emit_ticks_by_cat: dict, has_tail_by_cat: dict, initial_states, n_sweep_eff: int,
    mode_red_eff, init_cache: dict, master_grid_zoh: bool, eff_retain_traces: bool,
):
    if master_grid_zoh and eff_retain_traces:
        return _maybe_zoh_expand_sweep_stream(
            t_np, d_np, mon, is_local, si, is_ac, use_mc_mon, subnets_in, dt0,
            nstep, prof_enum, target_emit_ticks_by_cat, has_tail_by_cat,
            initial_states, n_sweep_eff, mode_red_eff, init_cache,
        )
    k_j = max(1, int(round(float(subnets_in[si].scheme.dt) / dt0)))
    return t_np, d_np, (not is_local) or use_mc_mon or (k_j == 1)


def _record_sweep_stream_time(
    acc: _SweepUnpackAccum, t_np: np.ndarray, mon, is_local: bool, si: int, is_ac: bool,
    is_bold: bool, aligned_to_master: bool, subnets_in, eff_retain_traces: bool, stream_times_by_cat: dict,
) -> None:
    if eff_retain_traces and not is_bold and _is_zoh_mon(mon):
        stream_times_by_cat.setdefault(_zoh_cat(mon, is_ac), []).append((subnets_in[si].name if is_local else "global", t_np))
    if not is_ac and (acc.times is None or (not acc.times_is_master and aligned_to_master and not is_bold)):
        acc.times = t_np
        acc.times_is_master = aligned_to_master and not is_bold


def _process_tagged_monitor_output(
    acc: _SweepUnpackAccum, entry, pair, subnets_in, dt0: float, nstep: int, prof_enum,
    target_emit_ticks_by_cat: dict, has_tail_by_cat: dict, initial_states, n_sweep_eff: int,
    mode_red_eff, init_cache: dict, master_grid_zoh: bool, eff_retain_traces: bool,
    stream_times_by_cat: dict,
) -> None:
    mon, is_local, si, is_ac = entry
    t_np = np.asarray(pair[0], dtype=np.float64)
    d_np = np.asarray(pair[1], dtype=np.float32)
    if _is_bw_mon(mon):
        if is_local:
            acc.bw_local[subnets_in[si].name] = (t_np, d_np)
        else:
            acc.bw_global = (t_np, d_np)
        return
    is_bold, is_raw = _is_bold_mon(mon), _is_raw_mon(mon)
    use_mc_mon = isinstance(mon, ir.MonitorSpec) and bool(getattr(mon, "use_master_clock", False))
    t_np, d_np, aligned_to_master = _resolve_sweep_stream_with_zoh(
        t_np, d_np, mon, is_local, si, is_ac, use_mc_mon, subnets_in, dt0,
        nstep, prof_enum, target_emit_ticks_by_cat, has_tail_by_cat,
        initial_states, n_sweep_eff, mode_red_eff, init_cache, master_grid_zoh, eff_retain_traces,
    )
    _record_sweep_stream_time(
        acc, t_np, mon, is_local, si, is_ac, is_bold, aligned_to_master,
        subnets_in, eff_retain_traces, stream_times_by_cat,
    )
    if is_ac:
        if eff_retain_traces:
            _store_ac_sweep_trace(acc.ctavg, d_np, is_local, si, subnets_in)
        return
    if eff_retain_traces:
        _route_retained_monitor_trace(acc, t_np, d_np, is_bold, is_raw, is_local, si, subnets_in)


def _unpack_sweep_monitor_outputs(
    is_default_auto_raw: bool, tagged_mons, mon_outputs, subnets_in, dt0: float, nstep: int,
    prof_enum, master_grid_zoh: bool, eff_retain_traces: bool, initial_states, n_sweep_eff: int, mode_red_eff
):
    if is_default_auto_raw:
        acc = _unpack_default_auto_raw_outputs(
            mon_outputs, subnets_in, dt0, nstep, prof_enum, master_grid_zoh,
            eff_retain_traces, initial_states, n_sweep_eff, mode_red_eff,
        )
        return acc.tavg, acc.ctavg, acc.raw_out, acc.raw_times_map, acc.bold_out, acc.bw_global, acc.bw_local, acc.times, acc.global_trace

    acc = _SweepUnpackAccum()
    init_cache: Dict[int, np.ndarray] = {}
    target_emit_ticks_by_cat, has_tail_by_cat = _compute_zoh_target_emit_ticks(tagged_mons, subnets_in, dt0)
    stream_times_by_cat: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for entry, pair in zip(tagged_mons, mon_outputs):
        _process_tagged_monitor_output(
            acc, entry, pair, subnets_in, dt0, nstep, prof_enum,
            target_emit_ticks_by_cat, has_tail_by_cat, initial_states, n_sweep_eff,
            mode_red_eff, init_cache, master_grid_zoh, eff_retain_traces, stream_times_by_cat,
        )
    if master_grid_zoh and eff_retain_traces:
        _check_aligned_stream_times(stream_times_by_cat)
    return acc.tavg, acc.ctavg, acc.raw_out, acc.raw_times_map, acc.bold_out, acc.bw_global, acc.bw_local, acc.times, acc.global_trace


def _scatter_merged_tavg(tavg: Dict[str, np.ndarray], subnets_in, idx_map: Dict[str, np.ndarray]) -> np.ndarray:
    n_global = max(int(np.max(ix)) for ix in idx_map.values()) + 1
    ref = next(iter(tavg.values()))
    merged = np.zeros((ref.shape[0], ref.shape[1], ref.shape[2], n_global, ref.shape[4]), dtype=ref.dtype)
    for sn in subnets_in:
        if sn.name in idx_map:
            merged[:, :, :, idx_map[sn.name], :] = tavg[sn.name]
    return merged


def _merge_sweep_tavg_traces(
    tavg: Dict[str, np.ndarray], global_trace: Optional[np.ndarray], subnets_in, same_dt: bool, node_indices, merge
) -> Optional[np.ndarray]:
    if not tavg:
        if global_trace is None:
            return None
        if same_dt:
            return global_trace
        if merge is True:
            raise ValueError("Cannot merge subnetworks with unequal dt into a single SweepResult trace (multi-dt Rule 12).")
        return None
    if len(subnets_in) == 1 and subnets_in[0].name in tavg:
        return tavg[subnets_in[0].name]
    same_shape = len({(v.shape[1], v.shape[2], v.shape[4]) for v in tavg.values()}) == 1
    if not (len(tavg) == len(subnets_in) and same_dt and same_shape):
        if merge is True:
            raise ValueError("Cannot merge subnetworks with unequal VOI/mode shapes or dt into a single SweepResult trace.")
        return None
    if node_indices:
        return _scatter_merged_tavg(tavg, subnets_in, {k: np.asarray(v, dtype=np.intp) for k, v in node_indices.items()})
    if all(getattr(sn, "node_indices", None) is not None for sn in subnets_in):
        return _scatter_merged_tavg(tavg, subnets_in, {sn.name: np.asarray(sn.node_indices, dtype=np.intp) for sn in subnets_in})
    return np.concatenate([tavg[sn.name] for sn in subnets_in], axis=3)


def _rescale_unbanded_welch_features(
    fdict: Dict[str, np.ndarray], welch_present: List[str], ratio: float, eff_fp: ir.FeatureParams
) -> List[str]:
    if eff_fp.has_band:
        return list(welch_present)
    recomp_needed: List[str] = []
    if "psd_raw" in fdict:
        fdict["psd_raw"] = fdict["psd_raw"] / ratio
    if "welch_psd" in fdict:
        if eff_fp.welch_log:
            recomp_needed.append("welch_psd")
        else:
            fdict["welch_psd"] = fdict["welch_psd"] / ratio
    if "spectral_centroid" in fdict:
        fdict["spectral_centroid"] = fdict["spectral_centroid"] * ratio
    if "soft_peak_freq" in fdict:
        recomp_needed.append("soft_peak_freq")
    if "spectrum_auc" in fdict:
        fdict["spectrum_auc"] = fdict["spectrum_auc"] / ratio
    _rescale_spectrum_stats_and_moments(fdict, ratio, bool(eff_fp.windows_ms))
    return recomp_needed


def _adjust_multi_dt_feature_dict(
    fdict: Dict[str, np.ndarray], fmi: int, feat_key: str, ratio: float, fs_i: float,
    eff_fp: ir.FeatureParams, eff_retain_traces: bool, mon_outputs, banded_rerun_groups: dict
) -> None:
    if "auc_trapz" in fdict:
        fdict["auc_trapz"] = fdict["auc_trapz"] / ratio
    welch_present = [k for k in fdict if k in _WELCH_FEATURES]
    stft_present = "stft_tokens" in fdict
    if not (welch_present or stft_present):
        return
    recomp_needed = (
        _rescale_unbanded_welch_features(fdict, welch_present, ratio, eff_fp)
        if welch_present
        else []
    )
    if stft_present:
        recomp_needed.append("stft_tokens")
    if not recomp_needed:
        return
    if eff_retain_traces and 0 <= fmi < len(mon_outputs):
        recomp = _recompute_banded_welch_from_trace(
            np.asarray(mon_outputs[fmi][1], dtype=np.float32),
            recomp_needed, fs_i, eff_fp, times_ms=np.asarray(mon_outputs[fmi][0], dtype=np.float64),
        )
        fdict.update(recomp)
    else:
        banded_rerun_groups.setdefault(fs_i, []).append((fmi, feat_key, recomp_needed))


def _resolve_gpu_rerun_device(ir_res) -> str:
    dev = str(getattr(ir_res, "device_used", None) or "cpu")
    if not (bool(getattr(ir_res, "gpu_ds64", False)) and not dev.endswith("ds64")):
        return dev
    for gpu_pfx in ("vulkan", "metal", "webgpu"):
        if dev.startswith(f"{gpu_pfx}:"):
            return f"{dev}:ds64"
        if dev == gpu_pfx:
            return f"{gpu_pfx}-ds64"
    return dev


def _resolve_feat_key(
    fmi: int, is_default_auto_raw: bool, subnets_in, tagged_mons, feat_map: dict
) -> str:
    if is_default_auto_raw and 0 <= fmi < len(subnets_in):
        return subnets_in[fmi].name
    if 0 <= fmi < len(tagged_mons):
        _, is_local_f, si_f, _ = tagged_mons[fmi]
        if is_local_f or len(subnets_in) == 1:
            return subnets_in[si_f].name
        return "global" if "global" not in feat_map else f"monitor_{fmi}"
    return f"monitor_{fmi}"


def _collect_initial_feat_map(
    mon_feats: list, used_fmis: List[int], is_default_auto_raw: bool, subnets_in,
    tagged_mons, mon_dt_samps: Dict[int, float], min_dt_samp: float,
    eff_fp: ir.FeatureParams, eff_retain_traces: bool, mon_outputs,
):
    feat_map: Dict[str, Dict[str, np.ndarray]] = {}
    banded_rerun_groups: Dict[float, List[Tuple[int, str, List[str]]]] = {}
    for fmi, fdict_raw in zip(used_fmis, mon_feats):
        if not fdict_raw:
            continue
        fdict = {str(k): np.asarray(v, dtype=np.float64) for k, v in fdict_raw.items()}
        feat_key = _resolve_feat_key(fmi, is_default_auto_raw, subnets_in, tagged_mons, feat_map)
        dt_i = mon_dt_samps.get(fmi, min_dt_samp)
        ratio = (min_dt_samp / dt_i) if (dt_i > 0.0 and min_dt_samp > 0.0) else 1.0
        if abs(ratio - 1.0) > 1e-12 and any(k in _FS_DEPENDENT_FEATURES for k in fdict):
            _adjust_multi_dt_feature_dict(
                fdict, fmi, feat_key, ratio, float(eff_fp.fs) * ratio,
                eff_fp, eff_retain_traces, mon_outputs, banded_rerun_groups,
            )
        feat_map[feat_key] = _normalize_sweep_feature_dict(fdict)
    return feat_map, banded_rerun_groups


def _fallback_single_online_features(ir_res, subnets_in, is_default_auto_raw: bool, feature_monitor_idx: int):
    raw_feats = dict(ir_res.features) if ir_res.features else None
    if not raw_feats:
        return None
    if is_default_auto_raw and feature_monitor_idx < len(subnets_in):
        feat_key = subnets_in[feature_monitor_idx].name
    else:
        feat_key = subnets_in[0].name if len(subnets_in) == 1 else "global"
    return {feat_key: _normalize_sweep_feature_dict(raw_feats)}


def _apply_banded_welch_reruns(
    feat_map: Dict[str, Dict[str, np.ndarray]], banded_rerun_groups: dict, ir_res, eff_fp: ir.FeatureParams,
    network_set, nstep, param_grid, eff_monitors, eff_subnet_monitors, initial_states,
    width: int, eff_threads: int, shared_noise: bool, seed, row_seeds, eff_rng_mode: str,
    worker_scratch_budget_bytes: int, prof_enum, coupling_schedule, n_sweep,
) -> None:
    if not banded_rerun_groups:
        return
    rerun_dev = _resolve_gpu_rerun_device(ir_res)
    for fs_i, entries in banded_rerun_groups.items():
        sub_res = _resolve_facade_run_ir_sweep()(
            network_set, nstep, param_grid, monitors=eff_monitors, subnet_monitors=eff_subnet_monitors,
            initial_states=initial_states, width=width, n_threads=eff_threads, retain_traces=False,
            features=sorted({fn for _, _, wlist in entries for fn in wlist}),
            feature_params=_clone_feature_params_with_fs(eff_fp, float(fs_i)),
            feature_monitor_indices=[e[0] for e in entries],
            shared_noise=shared_noise, seed=seed, row_seeds=row_seeds, rng_mode=eff_rng_mode,
            worker_scratch_budget_bytes=worker_scratch_budget_bytes, profile=prof_enum,
            coupling_schedule=coupling_schedule, n_sweep=n_sweep, device=rerun_dev,
        )
        for (_, fkey, wlist), sub_fdict in zip(entries, list(getattr(sub_res, "monitor_features", ()) or ())):
            norm_sub = _normalize_sweep_feature_dict(sub_fdict)
            for wk in wlist:
                if wk in norm_sub:
                    feat_map[fkey][wk] = norm_sub[wk]


def _assemble_sweep_online_features(
    ir_res, eff_feature_monitor_indices, feature_monitor_idx: int, is_default_auto_raw: bool,
    subnets_in, tagged_mons, mon_dt_samps: Dict[int, float], min_dt_samp: float,
    eff_fp: ir.FeatureParams, eff_retain_traces: bool, mon_outputs,
    network_set, nstep, param_grid, eff_monitors, eff_subnet_monitors, initial_states,
    width: int, eff_threads: int, shared_noise: bool, seed, row_seeds, eff_rng_mode: str,
    worker_scratch_budget_bytes: int, prof_enum, coupling_schedule, n_sweep,
):
    mon_feats = list(getattr(ir_res, "monitor_features", ()) or ())
    if not mon_feats:
        return _fallback_single_online_features(ir_res, subnets_in, is_default_auto_raw, feature_monitor_idx)
    used_fmis = eff_feature_monitor_indices if eff_feature_monitor_indices is not None else [int(feature_monitor_idx)]
    feat_map, banded_rerun_groups = _collect_initial_feat_map(
        mon_feats, used_fmis, is_default_auto_raw, subnets_in, tagged_mons,
        mon_dt_samps, min_dt_samp, eff_fp, eff_retain_traces, mon_outputs,
    )
    _apply_banded_welch_reruns(
        feat_map, banded_rerun_groups, ir_res, eff_fp, network_set, nstep, param_grid,
        eff_monitors, eff_subnet_monitors, initial_states, width, eff_threads, shared_noise,
        seed, row_seeds, eff_rng_mode, worker_scratch_budget_bytes, prof_enum, coupling_schedule, n_sweep,
    )
    return feat_map if feat_map else None


def _extract_online_feature_windows(eff_fp: ir.FeatureParams) -> Optional[List[Tuple[float, float]]]:
    if not eff_fp.windows_ms:
        return None
    return [tuple(map(float, w)) for w in eff_fp.windows_ms]


def _resolve_unified_raw_times(raw_times_map: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    if not raw_times_map:
        return None
    rt_iter = iter(raw_times_map.values())
    ref_rt = next(rt_iter)
    all_match = all(
        oth_rt.shape == ref_rt.shape and (ref_rt.size == 0 or np.allclose(oth_rt, ref_rt, rtol=1e-5, atol=1e-5))
        for oth_rt in rt_iter
    )
    return ref_rt if all_match else None


def _prepare_sweep_monitors_and_tags(
    monitors, subnet_monitors, monitor, monitor_period, bold_period, subnets_in, subnet_index,
    dt0: float, master_clock_local: bool, master_grid_zoh: bool, same_dt: bool, prof_enum,
    eff_rng_mode: str, flush_partial_tail: bool, retain_traces: bool, want_ctavg: bool,
):
    eff_monitors = monitors
    eff_subnet_monitors = {str(k): list(v or ()) for k, v in subnet_monitors.items()} if subnet_monitors is not None else None
    eff_subnet_monitors, eff_retain_traces, auto_per_subnet_monitors = _resolve_auto_monitor_setup(
        monitor, monitor_period, bold_period, subnets_in, dt0, master_clock_local,
        eff_monitors, eff_subnet_monitors, bool(retain_traces),
    )
    auto_ctavg_mon_ids: set = set()
    if want_ctavg and eff_retain_traces:
        eff_monitors, eff_subnet_monitors, auto_ctavg_mon_ids = _attach_auto_ctavg_monitors(
            subnets_in, subnet_index, same_dt, dt0, master_grid_zoh, master_clock_local,
            prof_enum, eff_rng_mode, flush_partial_tail, eff_monitors, eff_subnet_monitors,
        )
    if prof_enum == ir.ScientificProfile.MosaicLegacy:
        eff_monitors, eff_subnet_monitors = _apply_mosaic_legacy_sweep_lowering(
            eff_monitors, eff_subnet_monitors, subnets_in, subnet_index, prof_enum, dt0, eff_rng_mode,
            same_dt, master_clock_local, master_grid_zoh, auto_per_subnet_monitors, flush_partial_tail, auto_ctavg_mon_ids,
        )
    tagged_mons, is_default_auto_raw = _build_tagged_monitors_inventory(
        eff_monitors, eff_subnet_monitors, subnets_in, subnet_index, auto_ctavg_mon_ids
    )
    return eff_monitors, eff_subnet_monitors, eff_retain_traces, tagged_mons, is_default_auto_raw


def _prepare_sweep_feature_config(
    feature_monitor_indices, features, feature_monitor_idx: int, is_default_auto_raw: bool,
    subnets_in, tagged_mons, prefer_raw_feature_monitor: bool, feature_params, dt0: float
):
    eff_fmis = _select_feature_monitor_indices(
        feature_monitor_indices, features, feature_monitor_idx, is_default_auto_raw,
        subnets_in, tagged_mons, prefer_raw_feature_monitor,
    )
    if eff_fmis is not None:
        used_fmis_planned = eff_fmis
    elif features:
        used_fmis_planned = [int(feature_monitor_idx)]
    else:
        used_fmis_planned = []
    mon_dt_samps = {
        fmi: _mon_dt_samp(tagged_mons[fmi][0], tagged_mons[fmi][1], tagged_mons[fmi][2], subnets_in, dt0)
        for fmi in used_fmis_planned if 0 <= fmi < len(tagged_mons)
    }
    eff_fp = _lower_feature_params(feature_params)
    min_dt_samp = min(mon_dt_samps.values()) if mon_dt_samps else dt0
    explicit_fs = isinstance(feature_params, ir.FeatureParams) or (isinstance(feature_params, Mapping) and "fs" in feature_params)
    if not explicit_fs and min_dt_samp > 0.0:
        eff_fp.fs = 1.0 / float(min_dt_samp)
    return eff_fmis, mon_dt_samps, min_dt_samp, eff_fp


def _format_sweep_backend_label(ir_res, width: int, eff_threads: int) -> Tuple[str, str]:
    dev_used = str(getattr(ir_res, "device_used", "cpu-openmp"))
    gpu_prefix = next((p for p in ("vulkan", "metal", "webgpu") if dev_used.startswith(p)), None)
    if gpu_prefix is not None:
        return f"cpp-{gpu_prefix}(device={ir_res.device_name},batch={int(ir_res.gpu_batch_size)})", dev_used
    return f"cpp-ir(width={int(width)},threads={eff_threads})", dev_used


def _resolve_sweep_stft_token_shape(
    ir_res, online_features: Optional[Dict[str, Dict[str, np.ndarray]]], eff_fp: ir.FeatureParams
) -> Optional[Tuple[int, int]]:
    stft_sh = getattr(ir_res, "stft_token_shape", None)
    fallback = (int(stft_sh[0]), int(stft_sh[1])) if stft_sh and stft_sh[1] > 0 else None
    if eff_fp.windows_ms or not online_features:
        return fallback
    for fdict in online_features.values():
        arr = fdict.get("stft_tokens")
        if arr is not None and arr.ndim >= 2 and arr.shape[-1] > 0:
            return (int(arr.shape[-2]), int(arr.shape[-1]))
    return fallback


def run_ir_sweep_result(
    network_set,
    nstep: Optional[int] = None,
    param_grid: Optional[Mapping[str, Sequence[float]]] = None,
    *,
    monitors: Optional[Sequence] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    monitor: Optional[str] = None,
    monitor_period: Optional[Union[int, float]] = None,
    bold_period: Optional[float] = None,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    width: int = 8,
    n_threads: int = 0,
    n_workers: Optional[int] = None,
    retain_traces: bool = True,
    features: Optional[Sequence[str]] = None,
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]] = None,
    feature_monitor_idx: int = 0,
    feature_monitor_indices: Optional[Sequence[int]] = None,
    shared_noise: bool = False,
    seed: Optional[int] = None,
    row_seeds: Optional[Sequence[int]] = None,
    rng_mode: Optional[str] = None,
    worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
    profile: Optional[Union[str, ir.ScientificProfile]] = None,
    coupling_schedule: Optional[ir.CouplingStageMode] = None,
    node_indices: Optional[Mapping[str, Sequence[int]]] = None,
    merge: Optional[bool] = None,
    progress=None,
    want_ctavg: bool = False,
    master_grid_zoh: bool = False,
    master_clock_local: bool = False,
    n_sweep: Optional[int] = None,
    flush_partial_tail: bool = False,
    prefer_raw_feature_monitor: bool = False,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    device: Optional[str] = None,
):
    """Run ``run_ir_sweep`` and package outputs into a unified ``mosaic_common.SweepResult``.

    Enforces Multi-dt Rule 12: merging per-subnet traces into ``merged_tavg``
    requires equal ``dt`` and equal VOI/mode shapes across subnetworks. When
    subnetworks have unequal ``dt``, ``merged_tavg`` stays ``None`` if
    ``merge`` is ``None``/``False``, and raises :class:`ValueError` if
    ``merge=True`` is explicitly requested.
    """
    import time as _time_mod
    from collections.abc import Mapping as _MappingABC
    from tvb.simulator.backend.mosaic_common import SweepResult as UnifiedSweepResult

    if coupling_schedule is None:
        coupling_schedule = ir.CouplingStageMode.OncePerStep
    if isinstance(nstep, _MappingABC) and param_grid is None:
        param_grid, nstep = nstep, None
    if _is_classic_simulator(network_set):
        raise TypeError(
            "run_ir_sweep_result() returns a mosaic SweepResult for NetworkSet / mosaic.Simulator. "
            "For a classic tvb.simulator.Simulator, use run_ir_sweep(sim, ...) or FitProblem(sim, ...)."
        )

    network_set, monitors, subnet_monitors, simulation_length, eff_rng_mode = _unwrap_mosaic_sim_sweep_target(
        network_set, monitors, subnet_monitors, monitor, nstep, n_steps, simulation_length, rng_mode
    )
    prof_enum = _resolve_mosaic_profile(profile)
    subnets_in = list(network_set.subnets)
    if not subnets_in:
        raise ValueError("NetworkSet must contain at least one subnetwork.")
    subnet_index = {sn.name: i for i, sn in enumerate(subnets_in)}
    dt0 = _validate_multi_dt(network_set)
    nstep = _resolve_sweep_steps(
        dt0, nstep=nstep, n_steps=n_steps, simulation_length=simulation_length, default_nstep=None, min_steps=0
    )
    eff_threads = _resolve_sweep_threads(n_threads, n_workers)

    same_dt = len({float(sn.scheme.dt) for sn in subnets_in}) <= 1
    if merge is True and len(subnets_in) > 1 and not same_dt:
        raise ValueError("Cannot merge subnetworks with unequal dt into a single SweepResult trace (multi-dt Rule 12).")
    eff_monitors, eff_subnet_monitors, eff_retain_traces, tagged_mons, is_default_auto_raw = _prepare_sweep_monitors_and_tags(
        monitors, subnet_monitors, monitor, monitor_period, bold_period, subnets_in, subnet_index,
        dt0, master_clock_local, master_grid_zoh, same_dt, prof_enum, eff_rng_mode,
        flush_partial_tail, retain_traces, want_ctavg,
    )
    eff_fmis, mon_dt_samps, min_dt_samp, eff_fp = _prepare_sweep_feature_config(
        feature_monitor_indices, features, feature_monitor_idx, is_default_auto_raw,
        subnets_in, tagged_mons, prefer_raw_feature_monitor, feature_params, dt0,
    )

    t0 = _time_mod.perf_counter()
    ir_res = _resolve_facade_run_ir_sweep()(
        network_set, nstep, param_grid, monitors=eff_monitors, subnet_monitors=eff_subnet_monitors,
        initial_states=initial_states, width=width, n_threads=eff_threads, retain_traces=eff_retain_traces,
        features=features, feature_params=eff_fp, feature_monitor_idx=feature_monitor_idx,
        feature_monitor_indices=eff_fmis, shared_noise=shared_noise, seed=seed,
        row_seeds=row_seeds, rng_mode=eff_rng_mode, worker_scratch_budget_bytes=worker_scratch_budget_bytes,
        profile=prof_enum, coupling_schedule=coupling_schedule, n_sweep=n_sweep, device=device,
    )
    elapsed = _time_mod.perf_counter() - t0
    _report_sweep_progress(progress, ir_res, width)

    param_keys, sweep_values = _extract_sweep_param_grid_arrays(param_grid, int(ir_res.n_sweep))
    mode_red_eff = ir.ModeReduction.Preserve if prof_enum == ir.ScientificProfile.ClassicCompat else ir.ModeReduction.Sum
    mon_outputs = list(ir_res.monitor_outputs)

    tavg, ctavg, raw_out, raw_times_map, bold_out, bw_global, bw_local, times, global_trace = _unpack_sweep_monitor_outputs(
        is_default_auto_raw, tagged_mons, mon_outputs, subnets_in, dt0, nstep, prof_enum,
        master_grid_zoh, eff_retain_traces, initial_states, int(ir_res.n_sweep), mode_red_eff,
    )
    merged = _merge_sweep_tavg_traces(tavg, global_trace, subnets_in, same_dt, node_indices, merge) if (eff_retain_traces and merge is not False) else None

    online_features = _assemble_sweep_online_features(
        ir_res, eff_fmis, feature_monitor_idx, is_default_auto_raw,
        subnets_in, tagged_mons, mon_dt_samps, min_dt_samp, eff_fp, eff_retain_traces, mon_outputs,
        network_set, nstep, param_grid, eff_monitors, eff_subnet_monitors, initial_states,
        width, eff_threads, shared_noise, seed, row_seeds, eff_rng_mode,
        worker_scratch_budget_bytes, prof_enum, coupling_schedule, n_sweep,
    )

    hnf = getattr(ir_res, "had_non_finite", None)
    stft_token_shape = _resolve_sweep_stft_token_shape(ir_res, online_features, eff_fp)
    backend_label, dev_used = _format_sweep_backend_label(ir_res, width, eff_threads)

    return UnifiedSweepResult(
        tavg=tavg,
        merged_tavg=merged,
        ctavg=ctavg,
        times=times if times is not None else np.zeros(0, dtype=np.float64),
        sweep_values=sweep_values,
        backend=backend_label,
        elapsed=float(elapsed),
        raw=raw_out,
        raw_times=_resolve_unified_raw_times(raw_times_map),
        raw_times_by_subnet=(raw_times_map if raw_times_map else None),
        bold=bold_out,
        param_keys=param_keys,
        online_features=online_features,
        bw_global=bw_global,
        bw_local=bw_local,
        had_non_finite=(np.asarray(hnf, dtype=bool) if hnf is not None else None),
        stft_token_shape=stft_token_shape,
        device_used=dev_used,
        gpu_hybrid_feature_readback=bool(getattr(ir_res, "gpu_hybrid_feature_readback", False)),
        online_feature_windows=_extract_online_feature_windows(eff_fp),
    )

