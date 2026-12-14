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

"""Code generation: turn the lowered IR into a standalone, readable pure-NumPy script."""

from __future__ import annotations

import ast
import datetime
import math
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._exprs import (
    _fmt_array,
    _fmt_num,
    _fmt_scalar_or_array,
)
from .lowering import (
    _ensure_configured,
    _resolve_ics_for_sim,
    lower_simulator,
)
from .script import (
    GeneratedScript,
)


# ===========================================================================
# Code-golf-friendly pure-NumPy emitter (with crisp whitespace breathing room)
# ===========================================================================

_PHILOX_CODE = '''\
def philox_normal(seed, subnet, step, n):
    """Counter-based Philox4x32-10 + Box-Muller matching tvb_rng.hpp."""
    nq = (n + 3) // 4
    k0, k1 = seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
    c0 = np.full(nq, np.uint32(step & 0xFFFFFFFF), dtype=np.uint32)
    c1 = np.full(nq, np.uint32((step >> 32) & 0xFFFFFFFF), dtype=np.uint32)
    c2 = np.arange(nq, dtype=np.uint32)
    c3 = np.full(nq, np.uint32(subnet), dtype=np.uint32)
    M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
    for r in range(10):
        p0, p1 = M0 * c0.astype(np.uint64), M1 * c2.astype(np.uint64)
        c0, c1, c2, c3 = (
            (p1 >> 32).astype(np.uint32) ^ c1 ^ np.uint32(k0), (p1 & 0xFFFFFFFF).astype(np.uint32),
            (p0 >> 32).astype(np.uint32) ^ c3 ^ np.uint32(k1), (p0 & 0xFFFFFFFF).astype(np.uint32),
        )
        if r < 9:
            k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    u = (np.stack([c0, c1, c2, c3], axis=1).astype(np.float64) + 1.0) / 4294967296.0
    r0, t0 = np.sqrt(-2.0 * np.log(u[:, 0])), 2.0 * pi * u[:, 1]
    r1, t1 = np.sqrt(-2.0 * np.log(u[:, 2])), 2.0 * pi * u[:, 3]
    z = np.stack([r0 * np.cos(t0), r0 * np.sin(t0), r1 * np.cos(t1), r1 * np.sin(t1)], axis=1)
    return z.astype(np.float32).astype(np.float64).ravel()[:n]'''


_POOL_CODE = '''\
def pool_to_rois(x, rm, n_rois):
    """Average vertex/node values per ROI matching ReferenceBackend.surface_state_to_rois."""
    out = np.zeros((x.shape[0], n_rois) + x.shape[2:])
    np.add.at(out, (slice(None), rm), x)
    cnt = np.bincount(rm, minlength=n_rois).astype(float)
    sel = cnt > 0
    out[:, sel] /= cnt[sel][None, :, None] if x.ndim == 3 else cnt[sel][None, :]
    return out'''


_GATHER_CROSS_DT_CODE = '''\
def gather_cross_dt(H, D, step, K, pad):
    """Cross-dt inter-projection gather with linear interpolation over slow source."""
    q, rem = divmod(step - 1, K)
    ii = pad + q - D
    s1 = np.where(D == 0, ii - 1, ii)
    b0, b1 = H[ii - 1, np.arange(D.shape[1])], H[s1, np.arange(D.shape[1])]
    alpha = np.where(D == 0, 0.0, rem / K)
    return b0 + (alpha[..., None] if b0.ndim > 2 else alpha) * (b1 - b0)'''


_GATHER_SUBSTEP_CODE = '''\
def gather_substep(H, L, cv, dt, step, pad, mode, stage2=False, xi=None):
    """Sub-step delay interpolation ('linear' or 'cubic_hermite', Catmull-Rom)."""
    tau = L / (cv * dt)
    k0 = np.floor(tau).astype(int)
    a = tau - k0
    src = np.arange(L.shape[1])
    def tap(d):
        dc = np.maximum(d, 0)
        if stage2 and xi is not None:
            h_v = H[pad + step - 1 - dc, src]
            x_v = np.broadcast_to(xi[None, ...], h_v.shape)
            return np.where((dc == 0)[..., None] if h_v.ndim > 2 else (dc == 0), x_v, h_v)
        return H[pad + step - 2 - dc, src]
    a_ = a[..., None] if H.ndim > 2 else a
    if mode == "linear":
        return (1.0 - a_) * tap(k0) + a_ * tap(k0 + 1)
    y_m1, y0, y1, y2 = tap(k0 - 1), tap(k0), tap(k0 + 1), tap(k0 + 2)
    a2, a3 = a_ * a_, a_ * a_ * a_
    return ((-0.5 * a_ + a2 - 0.5 * a3) * y_m1 + (1.0 - 2.5 * a2 + 1.5 * a3) * y0
            + (0.5 * a_ + 2.0 * a2 - 1.5 * a3) * y1 + (-0.5 * a2 + 0.5 * a3) * y2)'''


def _shape_spatial_param(val: np.ndarray, n_nodes: int, n_modes: int, mm: bool) -> np.ndarray:
    """Shape a non-uniform parameter array cleanly for 1-mode or multi-mode broadcasting."""
    if not mm:
        if val.size == n_nodes:
            return val.reshape(n_nodes)
        return val
    if val.shape == (n_nodes, n_modes) or (n_modes > 1 and val.size == n_nodes * n_modes):
        return val.reshape(n_nodes, n_modes)
    if val.shape == (1, n_modes):
        return val
    if val.size == n_nodes:
        return val.reshape(n_nodes, 1)
    if val.size == n_modes:
        return val.reshape(1, n_modes)
    return val


def _pack_param_lines(
    params: List[Tuple[str, np.ndarray, bool]],
    indent: str = "    ",
    *,
    subnet_name: Optional[str] = None,
    n_nodes: Optional[int] = None,
    n_modes: int = 1,
    mm: bool = False,
    data_expr: Any = None,
    top_out: Optional[List[str]] = None,
) -> List[str]:
    scalars = [(k, _fmt_num(v.ravel()[0])) for k, v, _ in params if v.size == 1 or np.all(v == v.ravel()[0])]
    arrays = [(k, v) for k, v, _ in params if not (v.size == 1 or np.all(v == v.ravel()[0]))]
    lines = []
    for i in range(0, len(scalars), 6):
        chunk = scalars[i : i + 6]
        if len(chunk) == 1:
            lines.append(f"{indent}{chunk[0][0]} = {chunk[0][1]}")
        else:
            lines.append(f"{indent}{', '.join(k for k, _ in chunk)} = {', '.join(v for _, v in chunk)}")
    for k, v in arrays:
        shaped = _shape_spatial_param(v, n_nodes, n_modes, mm) if n_nodes is not None else v.ravel()
        if data_expr is not None and subnet_name is not None:
            key = f"P_{subnet_name}_{k}"
            expr = data_expr(key, shaped)
            if expr.startswith("_DATA[") and top_out is not None:
                top_out.append(f"{key} = {expr}")
                lines.append(f"{indent}{k} = {key}")
            else:
                lines.append(f"{indent}{k} = {expr}")
        else:
            lines.append(f"{indent}{k} = {_fmt_array(shaped)}")
    return lines


_NN_ACTIVATIONS = {
    "tanh": "return np.tanh(z)",
    "silu": "e = np.exp(-np.abs(z))\n    return z * np.where(z >= 0, 1.0, e) / (1.0 + e)   # z * sigmoid(z), overflow-safe",
    "leaky_relu": "return np.where(z > 0, z, {slope!r} * z)",
    "softplus": "return np.where(z > 30, z, np.where(z < -30, np.exp(z), np.log1p(np.exp(np.clip(z, -30, 30)))))",
    "elu": "return np.where(z > 0, z, np.expm1(np.minimum(z, 0.0)))",
}


def _emit_nn_dfun(s: Dict[str, Any], data_expr: Any) -> List[str]:
    """Emit the forward pass of a trained NeuralODE MLP as plain NumPy.

    ``dx = MLP([x; c; lc; p])`` applied independently to every (node, mode) column.  The
    weights are the trained float32 values, widened to float64 (exact), so the script is a
    float64 evaluation of the very same network; expect ~1e-7 relative differences from the
    float32 Python/C++ implementations per call.
    """
    nn, name = s["nn"], s["name"]
    out = [f"# {name} dfun: MLP {' -> '.join(str(d) for d in nn['layer_dims'])}, "
           f"activation={nn['activation']}, inputs = [state({len(s['svars'])}), coupling({nn['n_cvar']}), "
           f"local_coupling({nn['n_lc']}), params({len(nn['param_names'])})]"]
    out.append(f"def {name}_act(z):")
    out.append("    " + _NN_ACTIVATIONS[nn["activation"]].format(slope=nn["leaky_slope"]))
    out.append(f"{name.upper()}_LAYERS = [  # (W[out, in], b[out]) per layer; activation after every layer but the last")
    for i, (W, b) in enumerate(nn["layers"]):
        out.append(f"    ({data_expr(f'NN_W{i}_{name}', W)},")
        out.append(f"     {data_expr(f'NN_b{i}_{name}', b)}),")
    out.append("]")
    for key in ("in_mean", "in_inv_std", "out_scale", "out_bias"):
        if nn[key] is not None:
            out.append(f"{name.upper()}_{key.upper()} = {data_expr(f'NN_{key}_{name}', nn[key])}")
    if nn["param_names"]:
        out.append(f"{name.upper()}_P = {data_expr(f'NN_P_{name}', nn['params'])}   # {', '.join(nn['param_names'])}  (n_parm, n_nodes)")
    out.append("")
    cargs = [f"c{i}" for i in range(nn["n_cvar"])]
    out.append(f"def {name}_dfun(_x, {', '.join(cargs)}):" if cargs else f"def {name}_dfun(_x):")
    out.append("    nv = _x.shape[0]")
    rows = ["_x.reshape(nv, -1)"] + [f"{c}.reshape(1, -1)" for c in cargs]
    for l in range(nn["n_lc"]):
        if s["lc_mat"] is None:
            rows.append("np.zeros((1, _x[0].size))")
        else:
            rows.append(f"(LC_{name} @ _x[{l if l < len(s['svars']) else 0}]).reshape(1, -1)")
    if nn["param_names"]:
        rows.append(f"np.repeat({name.upper()}_P, {s['n_modes']}, axis=1)" if s["n_modes"] > 1 else f"{name.upper()}_P")
    out.append("    h = np.concatenate([" + ", ".join(rows) + "], axis=0)   # (n_in, nodes*modes)")
    if nn["in_mean"] is not None:
        out.append(f"    h = (h - {name.upper()}_IN_MEAN[:, None]) * {name.upper()}_IN_INV_STD[:, None]")
    out.append(f"    for i, (W, b) in enumerate({name.upper()}_LAYERS):")
    out.append("        h = W @ h + b[:, None]")
    out.append(f"        if i < len({name.upper()}_LAYERS) - 1: h = {name}_act(h)")
    if nn["out_scale"] is not None:
        out.append(f"    h = h * {name.upper()}_OUT_SCALE[:, None] + {name.upper()}_OUT_BIAS[:, None]")
    out.append("    return h.reshape(_x.shape)")
    return out


def _emit_subnet_code(s: Dict[str, Any], mm: bool, data_expr: Any) -> List[str]:
    name = s["name"]
    changed = [f"{k}={_fmt_scalar_or_array(v)}" for k, v, c in s["params"] if c]
    note = f"  (changed: {', '.join(changed)})" if changed else ""
    out = [
        f"# {name}: {s['model']}, {s['n']} nodes"
        + (f" x {s['n_modes']} modes" if s["n_modes"] > 1 else "")
        + f", dt={s['dt']} ms{note}"
    ]

    if s["is_combined"]:
        for dn, arr in s["derived_mats"]:
            out.append(f"_{name}_{dn} = {_fmt_array(arr)}")
        for dn, arr in s["derived_vecs"]:
            out.append(f"_{name}_{dn} = {_fmt_array(arr)}")
    if s["lc_mat"] is not None:
        out.append(f"LC_{name} = {data_expr('LC_' + name, s['lc_mat'])}")
    if s["region_mapping"] is not None:
        out.append(f"RM_{name} = {data_expr('RM_' + name, s['region_mapping'])}")

    if s.get("nn"):
        out.extend(_emit_nn_dfun(s, data_expr))
    else:
        top_param_lines: List[str] = []
        dfun_param_lines = _pack_param_lines(
            s["params"],
            subnet_name=name,
            n_nodes=s["n"],
            n_modes=s["n_modes"],
            mm=mm,
            data_expr=data_expr,
            top_out=top_param_lines,
        )
        out.extend(top_param_lines)
        ct_args = list(s["coupling_terms"])
        while len(ct_args) < len(s["cvar"]):
            ct_args.append(f"_c{len(ct_args)}")
        out.append(f"def {name}_dfun(_x, {', '.join(ct_args)}):")  # '_x': a state variable may itself be called 'x'
        sv_unpack = ", ".join(s["svars"]) + ("," if len(s["svars"]) == 1 else "")
        out.append(f"    {sv_unpack} = _x")
        out.extend(dfun_param_lines)
        for ck, cv in s["consts"].items():
            out.append(f"    {ck} = {cv!r}")
        for hn, hargs, hbody in s["helpers"]:
            out.append(f"    def {hn}({hargs}): return {hbody}")
        if s["lc_mat"] is not None:
            for ci, src_spec in enumerate(s["lc_sources"]):
                if src_spec[0] == "svar":
                    src_e = f"(_x[{src_spec[1]}])"
                elif src_spec[0] == "diff":
                    src_e = f"(_x[{src_spec[1]}] - _x[{src_spec[2]}])"
                elif src_spec[0] == "larter_qv":
                    src_e = "(0.5 * QV_max * (1.0 + tanh((_x[0] - VT) / d_V)))"
                else:
                    raise NotImplementedError(src_spec)
                out.append(f"    lc_{ci} = LC_{name} @ {src_e}")
            for ci, expr_add in s["lc_wiring"].get("add_cvar", {}).items():
                out.append(f"    {ct_args[ci]} = {ct_args[ci]} + {expr_add}")
            for pname, expr_add in s["lc_wiring"].get("add_param", {}).items():
                out.append(f"    {pname} = {pname} + {expr_add}")
        if s["is_combined"]:
            for ct in s["coupling_terms"]:
                out.append(f"    {ct} = {ct}.sum(axis=-1, keepdims=True)")
            for dn, _ in s["derived_vecs"]:
                out.append(f"    {dn} = _{name}_{dn}[None, :]")
            for op_name, op_mat, op_sv in s["derived_ops"]:
                out.append(f"    {op_name} = {op_sv} @ _{name}_{op_mat}")
        for ik, iv in s["intermediates"]:
            out.append(f"    {ik} = {iv}")
        if len(s["svars"]) == 1:
            k = s["svars"][0]
            out.append(f"    return np.array([{s['dfuns'][k]}])")
        else:
            array_names = (
                set(s["svars"])
                | set(ct_args)
                | {ik for ik, _ in s["intermediates"]}
                | ({f"lc_{ci}" for ci in range(len(s["lc_sources"]))} if s["lc_mat"] is not None else set())
                | {pk for pk, pv, _ in s["params"] if not (pv.size == 1 or np.all(pv == pv.ravel()[0]))}
                | ({dn for dn, _ in s["derived_vecs"]} | {op_n for op_n, _, _ in s["derived_ops"]} if s["is_combined"] else set())
            )
            out.append("    return np.array([")
            for k in s["svars"]:
                expr_k = s["dfuns"][k]
                used_k = {n.id for n in ast.walk(ast.parse(expr_k, mode="eval")) if isinstance(n, ast.Name)}
                if not (used_k & array_names):
                    expr_k = f"np.broadcast_to({expr_k}, _x[0].shape)"
                out.append(f"        {expr_k},  # d{k}")
            out.append("    ])")

    if s["bounds"] or s["clamps"]:
        out.append("")
        out.append(f"def {name}_clip(x):")
        for sv_i, (lo, hi) in s["bounds"].items():
            out.append(f"    x[{sv_i}] = np.clip(x[{sv_i}], {lo!r}, {hi!r})  # {s['svars'][sv_i]}")
        for sv_i, cval in s["clamps"]:
            out.append(f"    x[{sv_i}] = {_fmt_scalar_or_array(cval)}  # clamped {s['svars'][sv_i]}")
        out.append("    return x")

    if s["noise"] and s["noise"]["kind"] == "multiplicative":
        out.append("")
        p_lines = _pack_param_lines([(k, np.array([v]), False) for k, v in s["noise"]["mul_params"].items()])
        out.append(f"def {name}_gfun(x):")
        out.extend(p_lines)
        out.append(f"    return {s['noise']['mul_expr']}")

    for st in s["stimuli"]:
        out.append("")
        out.append(f"def {st['fn']}(t):  # {st['equation']} -> {','.join(st['target_names'])}")
        out.extend(_pack_param_lines([(k, np.array([v]), False) for k, v in st["params"].items()]))
        trunc = f"  # truncated from {st['n_regions']} regions" if st["truncated"] else ""
        sp_e = data_expr(f"SP_{st['fn']}", st["spatial"])
        out.append(f"    return {st['scale']!r} * {sp_e} * ({st['expr']}){trunc}")

    for st in s["state_stimuli"]:
        out.append("")
        out.append(f"def {st['fn']}(t):  # classic {st['equation']} state-derivative stimulus")
        out.extend(_pack_param_lines([(k, np.array([v]), False) for k, v in st["params"].items()]))
        sp_e = data_expr(f"SP_{st['fn']}", st["spatial"])
        out.append(f"    return {sp_e} * ({st['expr']})")
    return out


def _coupling_expr(
    cfun: Dict[str, Any], var: str, xi_var: Optional[str] = None, global_mask: Optional[str] = None
) -> Tuple[str, str]:
    k, p = cfun["kind"], cfun["params"]
    if k == "Identity":
        return var, "s"
    if k == "Linear":
        post = f"{p['a']!r} * s" + (
            f" + {p['b']!r}" if not math.isclose(p["b"], 0.0, abs_tol=0.0) else ""
        )
        return var, post
    if k == "Scaling":
        return var, f"{p['a']!r} * s"
    if k == "Sigmoidal":
        return var, (
            f"{p['cmin']!r} + ({p['cmax'] - p['cmin']!r}) / "
            f"(1.0 + exp(-{p['a']!r} * (s - {p['midpoint']!r}) / {p['sigma']!r}))"
        )
    if k == "Difference":
        return (f"({var} - {xi_var})" if xi_var else var), f"{p['a']!r} * s"
    if k == "Kuramoto":
        return (f"sin({var} - {xi_var})" if xi_var else f"sin({var})"), f"{p['a'] * p['inv_N']!r} * s"
    if k == "HyperbolicTangent":
        return f"{p['a']!r} * (1.0 + tanh(({p['b']!r} * {var} - {p['midpoint']!r}) / {p['sigma']!r}))", "s"
    if k == "SigmoidalJansenRit":
        return (
            f"{p['cmin']!r} + ({p['cmax'] - p['cmin']!r}) / "
            f"(1.0 + exp({p['r']!r} * ({p['midpoint']!r} - ({var}[0] - {var}[1]))))"
        ), f"{p['a']!r} * s"
    if k == "SigmoidalJansenRitLegacy":
        return f"{p['a'] * 2.0 * p['e0']!r} / (1.0 + exp({p['r']!r} * ({p['v0']!r} - {var})))", "s"
    if k == "PreSigmoidalStatic":
        return f"{p['H']!r} * ({p['Q']!r} + tanh({p['G']!r} * ({p['P']!r} * {var} - {p['theta']!r})))", "s"
    if k == "PreSigmoidalDynamic":
        thr = f"{var}[1][{global_mask}].mean(axis=0)" if p["globalT"] else f"{var}[1]"
        return f"{p['H']!r} * ({p['Q']!r} + tanh({p['G']!r} * ({p['P']!r} * {var}[0] - {thr})))", "s"
    raise NotImplementedError(k)


def _emit_monitor_loop_lines(
    m: Dict[str, Any],
    prefix: str,
    obs_var: str,
    cobs_var: str,
    dt_expr: str,
    subs: List[Dict[str, Any]],
    net: Dict[str, Any],
    indent: str = "        ",
) -> List[str]:
    k, istep = m["kind"], m["istep"]
    o_sel = f"{obs_var}[{m['voi_sel']}]" if m.get("voi_sel") else obs_var
    L: List[str] = []
    if k == "Raw":
        L.append(f"{indent}{prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({o_sel}.copy())")
    elif k == "SubSample":
        L.append(f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({o_sel}.copy())")
    elif k == "TemporalAverage":
        L.append(f"{indent}{prefix}_acc += {o_sel}")
        L.append(f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append(({m['step_var']} - {istep / 2.0!r}) * {dt_expr}); {prefix}_y.append({prefix}_acc / {istep}); {prefix}_acc[:] = 0")
    elif k == "GlobalAverage":
        if m.get("point_sample"):
            L.append(f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({o_sel}.mean(axis=1, keepdims=True))")
        else:
            if m["scope"] == "local" or net["merged"] or len(subs) == 1:
                L.append(f"{indent}{prefix}_acc += {o_sel}.mean(axis=1, keepdims=True)")
            elif net["all_same_voi"]:
                c0, sl = 0, []
                for s in subs:
                    sl.append(f"{obs_var}[:, {c0}:{c0 + s['n']}].mean(axis=1)")
                    c0 += s["n"]
                L.append(f"{indent}{prefix}_acc += np.stack([{', '.join(sl)}], axis=1)")
            else:
                r0 = c0 = 0
                for si, s in enumerate(subs):
                    nv, nn = len(s["voi"]), s["n"]
                    L.append(f"{indent}{prefix}_acc[{r0}:{r0 + nv}, {si}] += {obs_var}[{r0}:{r0 + nv}, {c0}:{c0 + nn}].mean(axis=1)")
                    r0 += nv
                    c0 += nn
            L.append(f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append(({m['step_var']} - {istep / 2.0!r}) * {dt_expr}); {prefix}_y.append({prefix}_acc / {istep}); {prefix}_acc[:] = 0")
    elif k == "SpatialAverage":
        sm_expr = f"np.einsum('an,vnm->vam', SM_{prefix}, {o_sel})" if (net["any_multimode"] and net["preserve_modes_in_obs"]) else f"{o_sel} @ SM_{prefix}.T"
        if m.get("point_sample"):
            L.append(f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({sm_expr})")
        else:
            L.append(f"{indent}{prefix}_acc += {sm_expr}")
            L.append(f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append(({m['step_var']} - {istep / 2.0!r}) * {dt_expr}); {prefix}_y.append({prefix}_acc / {istep}); {prefix}_acc[:] = 0")
    elif k in ("Projection", "EEG", "MEG", "iEEG"):
        o_in = f"{obs_var}.sum(axis=-1)" if (net["any_multimode"] and net["preserve_modes_in_obs"]) else obs_var
        o_p = f"{o_in}[{m['voi_sel']}]" if m["voi_sel"] is not None else o_in
        L.append(f"{indent}{prefix}_acc += {o_p} @ GAIN_{prefix}.T")
        L.append(f"{indent}if {m['step_var']} % {istep} == 0:")
        L.append(f"{indent}    y_p = {prefix}_acc / {istep}; {prefix}_acc[:] = 0")
        if m["ref_vec"] is not None:
            L.append(f"{indent}    y_p = y_p - (y_p @ REF_{prefix})[:, None]")
        L.append(f"{indent}    {prefix}_t.append(({m['step_var']} - {istep / 2.0!r}) * {dt_expr}); {prefix}_y.append(y_p)")
    elif k == "AfferentCoupling":
        L.append(f"{indent}{prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({cobs_var}.copy())")
    elif k == "AfferentCouplingTemporalAverage":
        L.append(f"{indent}{prefix}_acc += {cobs_var}")
        L.append(f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append(({m['step_var']} - {istep / 2.0!r}) * {dt_expr}); {prefix}_y.append({prefix}_acc / {istep}); {prefix}_acc[:] = 0")
    elif k == "Bold":
        ii = m["interim_istep"]
        L.append(f"{indent}{prefix}_win += {o_sel}")
        L.append(f"{indent}if {m['step_var']} % {ii} == 0:")
        L.append(f"{indent}    {prefix}_stk = np.roll({prefix}_stk, -1, axis=0); {prefix}_stk[-1] = {prefix}_win / {ii}; {prefix}_win[:] = 0")
        L.append(f"{indent}if {m['step_var']} % {istep} == 0:")
        L.append(f"{indent}    h_k = np.roll({prefix}_hrf, 1) if LEGACY_BOLD_HRF_SHIFT else {prefix}_hrf")
        conv = f"np.tensordot(h_k[::-1], {prefix}_stk, axes=1)"
        if m["volterra"]:
            kv = m["hrf_params"]["k_1"] * m["hrf_params"]["V_0"]
            L.append(f"{indent}    {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append(({conv} - 1.0) * {kv!r})")
        else:
            L.append(f"{indent}    {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({conv})")
    elif k == "BalloonWindkessel":
        ds, bs = m["bw_drive_steps"], m["bw_bold_steps"]
        bw_fn = m.get("bw_fn", "bw_step_10ms")
        L.append(f"{indent}{prefix}_drv += {obs_var}[{m['voi_idx']}]")
        L.append(f"{indent}if {m['step_var']} % {ds} == 0:")
        L.append(f"{indent}    u_bw = ({prefix}_drv / {ds} - {m['drive_baseline']!r}) * {m['drive_scale']!r}; {prefix}_drv[:] = 0")
        L.append(f"{indent}    {prefix}_bw, db = {bw_fn}({prefix}_bw, u_bw); {prefix}_bacc += db; {prefix}_w10 += 1")
        L.append(f"{indent}    if {prefix}_w10 % {bs} == 0:")
        L.append(f"{indent}        {prefix}_t.append(({prefix}_w10 - {0.5 * bs!r}) * 10.0); {prefix}_y.append(({prefix}_bacc / {2 * bs})[None, :]); {prefix}_bacc[:] = 0")
    return L


def _check_script_names(src: str) -> None:
    """Fail at generation time if the script uses a name nothing in it defines.

    A coarse (scope-insensitive) undefined-name check: a model expression calling a function
    the script does not import would otherwise only fail with ``NameError`` at run time.
    """
    import builtins

    tree = ast.parse(src)
    defined = set(dir(builtins)) | {"__file__"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if isinstance(node, ast.FunctionDef):
                a = node.args
                defined.update(x.arg for x in a.args + a.kwonlyargs + a.posonlyargs)
                defined.update(x.arg for x in (a.vararg, a.kwarg) if x is not None)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((al.asname or al.name).split(".")[0] for al in node.names)
    missing = sorted({n.id for n in ast.walk(tree)
                      if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined})
    if missing:
        raise NotImplementedError(
            f"Generated script references undefined name(s) {missing}: a model or equation uses a "
            "function that numpy_ref does not support yet"
        )


def _emit_header(ctx: SimpleNamespace) -> None:
    """Module docstring summarising the simulated setup, plus imports."""
    dt0, local_mons, mons, n_steps_res, net, per_stage, projs, subs = ctx.dt0, ctx.local_mons, ctx.mons, ctx.n_steps_res, ctx.net, ctx.per_stage, ctx.projs, ctx.subs
    # --- Header ---
    sim_kind = "classic Simulator" if net["is_classic"] else "mosaic Simulator"
    hdr = [
        f'"""Standalone pure-NumPy (float64) TVB reference script ({sim_kind}) — zero tvb imports.',
        f"Generated {datetime.date.today().isoformat()} by tvb.simulator.backend.numpy_ref.",
        "",
        "Setup",
        "-----",
    ]
    for s in subs:
        ch = [k for k, _, c in s["params"] if c]
        nz = s["noise"]
        if nz is not None:
            ns_lbl = nz["nsig_scalar"] if nz["nsig_scalar"] is not None else "array"
            nt_lbl = f", ntau={nz['ntau']}" if nz["ntau"] > 0 else ""
            nz_s = f", {nz['kind']} noise (nsig={ns_lbl}{nt_lbl}, {nz['rng_mode']} seed={nz['seed']})"
        else:
            nz_s = ""
        m_s = f"x{s['n_modes']}m" if s["n_modes"] > 1 else ""
        k_lbl = f" (K={s['K']})" if s["K"] > 1 else ""
        lc_lbl = ", local_coupling" if s["lc_mat"] is not None else ""
        hdr.append(
            f"  {s['name']}: {s['model']} ({s['n']}{m_s}), {s['integrator']} dt={s['dt']}ms{k_lbl}{lc_lbl}{nz_s}"
            + (f", non-default: {','.join(ch)}" if ch else "")
        )
        for st in s["stimuli"]:
            hdr.append(f"    stim {st['equation']} -> {','.join(st['target_names'])} (scale={st['scale']})")
        for st in s["state_stimuli"]:
            hdr.append(f"    state stim {st['equation']} -> stvar={st['stvars']}")
    for p in projs:
        di_lbl = f", interp={p['delay_interp']}" if p["delay_interp"] != "nearest" else ""
        hdr.append(
            f"  {p['src']['name']}.{','.join(p['src_sv_names'])} -> "
            f"{p['tgt']['name']}.{','.join(p['tgt_ct_names'])} "
            f"({p['kind']}, {int((p['W'] != 0).sum())} edges, delays 0..{int(p['D_used'].max())}, "
            f"{p['cfun']['kind']}, scale={p['scale']}{di_lbl})"
        )
    for m in mons:
        hdr.append(f"  monitor: {m['kind']}(period={m['period']}ms, istep={m['istep']})")
    for m in local_mons:
        hdr.append(f"  local monitor [{m['subnet_name']}]: {m['kind']}(period={m['period']}ms, istep={m['istep']})")
    sched_lbl = f", coupling_schedule={net['coupling_schedule']}" if per_stage else ""
    hdr.append(f"  run: {n_steps_res} steps x dt0={dt0}ms = {n_steps_res * dt0:g}ms{sched_lbl}")
    hdr.append('"""')

    lines: List[str] = ["\n".join(hdr), "", "import numpy as np", "from numpy import exp, log, sqrt, tanh, sin, cos, pi"]
    ctx.lines = lines


def _emit_models_and_helpers(ctx: SimpleNamespace) -> None:
    """Legacy-behaviour switches, per-subnet models/stimuli and optional helper functions."""
    _data_expr, all_mons, legacy_python_quirks, lines, mm, net, projs, subs = ctx._data_expr, ctx.all_mons, ctx.legacy_python_quirks, ctx.lines, ctx.mm, ctx.net, ctx.projs, ctx.subs
    # Legacy switches (only those relevant to this config)
    has_bold = any(m["kind"] == "Bold" for m in all_mons)
    has_offtick_mt = (
        net["any_multirate"]
        and net["rng_mode"] == "numpy"
        and any(s["K"] > 1 and s["noise"] is not None for s in subs)
    )
    switches = []
    if has_bold:
        switches.append("LEGACY_BOLD_HRF_SHIFT = True   # TVB/C++ Bold.sample rolls HRF by 1 window (~2.6e-3 effect)")
    if has_offtick_mt:
        switches.append("LEGACY_OFFTICK_MT_DISCARD = True  # MosaicLegacy Rule 11: advance MT19937 on slow-subnet off-ticks")
    if legacy_python_quirks:
        switches.append("LEGACY_FLOAT32_HISTORY = True  # Python mosaic stores delay ring in float32 (~1e-9)")
        switches.append("LEGACY_EPS_COLUMN0 = True      # BaseProjection adds 2*eps to col 0 (~1e-16)")
    if switches:
        lines += ["", "# Explicit legacy switches (set False for textbook semantics)"] + switches

    sidecar_insert_idx = len(lines)

    # --- Models, bounds, stimuli ---
    lines.append("")
    for s in subs:
        lines.extend(_emit_subnet_code(s, mm, _data_expr))
        lines.append("")

    # --- Optional helpers (Philox, ROI pooling, cross-dt/sub-step gather) ---
    if net["rng_mode"] == "philox" and any(s["noise"] is not None for s in subs):
        lines += [_PHILOX_CODE, ""]

    if any(p["src_roi"] or p["tgt_roi"] for p in projs):
        lines += [_POOL_CODE, ""]
    ctx.sidecar_insert_idx = sidecar_insert_idx


def _emit_projections(ctx: SimpleNamespace) -> None:
    """Weights, delays and one coupling function per projection."""
    _data_expr, legacy_python_quirks, lines, mm, net, per_stage, projs = ctx._data_expr, ctx.legacy_python_quirks, ctx.lines, ctx.mm, ctx.net, ctx.per_stage, ctx.projs
    # --- Projections ---
    if projs:
        lines.append("# Projections: precomputed weights, delays, and coupling helpers")
        if any(p["kind"] == "inter" and p["src"]["K"] > 1 for p in projs):
            lines += ["", _GATHER_CROSS_DT_CODE]
        if any(p["delay_interp"] != "nearest" and p["L"] is not None for p in projs):
            lines += ["", _GATHER_SUBSTEP_CODE]

        for p in projs:
            tag = p["tag"]
            cfun = p["cfun"]
            lines += [
                "",
                f"# {p['tag']}: {p['src']['name']}.{','.join(p['src_sv_names'])} -> "
                f"{p['tgt']['name']}.{','.join(p['tgt_ct_names'])} ({p['kind']}, {cfun['kind']})",
            ]
            lines.append(f"W_{tag} = {_data_expr('W_' + tag, p['W'])}")
            if legacy_python_quirks and not net["is_classic"]:
                lines.append(f"if LEGACY_EPS_COLUMN0: W_{tag}[W_{tag}[:, 0] != 0, 0] += 2 * np.finfo(float).eps")
            if p["L"] is not None:
                lines.append(f"L_{tag} = {_data_expr('L_' + tag, p['L'])}")
                if p["delay_interp"] == "nearest":
                    lines.append(
                        f"D_{tag} = np.where(W_{tag} != 0, np.round(L_{tag} / {p['cv']!r} / {p['src']['dt']!r}), 0).astype(int)"
                    )
                    for i, j in p["mismatch"]:
                        lines.append(f"D_{tag}[{i}, {j}] = {int(p['D_used'][i, j])}  # differs from formula")
            else:
                lines.append(f"D_{tag} = np.zeros({p['W'].shape}, dtype=int)")
            if not p["mm_trivial"]:
                lines.append(f"MM_{tag} = {_fmt_array(p['mode_map'])}")

            lines.append("")
            h_var = f"H_roi_{p['src']['name']}" if p["src_roi"] else f"H_{p['src']['name']}"
            args = [h_var, "step"]
            if cfun.get("needs_xi"):
                args.append(f"x_{p['tgt']['name']}")
            if per_stage:
                args += ["stage2=False", f"xi_{p['src']['name']}=None"]
            lines.append(f"def proj_{tag}({', '.join(args)}, pad=0):")

            ns = p["W"].shape[1]
            nt = p["W"].shape[0]
            w_expr = f"W_{tag}[..., None]" if mm else f"W_{tag}"
            use_substep = p["delay_interp"] != "nearest" and p["L"] is not None

            def _g_call(sv: int) -> str:
                if use_substep:
                    st2 = f", stage2=stage2, xi=xi_{p['src']['name']}[{sv}] if xi_{p['src']['name']} is not None else None" if per_stage else ""
                    return f"gather_substep({h_var}[{sv}], L_{tag}, {p['cv']!r}, {p['src']['dt']!r}, step, pad, {p['delay_interp']!r}{st2})"
                if p["kind"] == "inter" and p["src"]["K"] > 1:
                    return f"gather_cross_dt({h_var}[{sv}], D_{tag}, step, {p['src']['K']}, pad)"
                if per_stage:
                    return (
                        f"(np.where((D_{tag} == 0)[..., None] if {h_var}[{sv}].ndim > 2 else (D_{tag} == 0), "
                        f"np.broadcast_to(xi_{p['src']['name']}[{sv}][None, ...], D_{tag}.shape + {h_var}[{sv}].shape[2:]), "
                        f"{h_var}[{sv}][pad + step - 1 - D_{tag}, np.arange({ns})]) "
                        f"if stage2 else {h_var}[{sv}][pad + step - 2 - D_{tag}, np.arange({ns})])"
                    )
                k_src = p["src"]["K"]
                idx_expr = f"pad + (step - 1) // {k_src} - 1 - D_{tag}" if k_src > 1 else f"pad + step - 2 - D_{tag}"
                return f"{h_var}[{sv}][{idx_expr}, np.arange({ns})]"

            out_n = nt if p["tgt_roi"] else p["tgt"]["n"]
            out_shape = f"({len(p['tgt']['cvar'])}, {out_n}, {p['tgt']['n_modes']})" if mm else f"({len(p['tgt']['cvar'])}, {out_n})"
            lines.append(f"    out = np.zeros({out_shape})")

            if cfun["kind"] == "PreSigmoidalClassicDynamic":
                cp = cfun["params"]
                sc0, sc1 = p["src_cvars"][0], p["src_cvars"][1]
                lines.append(f"    x0, x1 = {_g_call(sc0)}, {_g_call(sc1)}")
                if cp["globalT"]:
                    lines.append("    thr = x1[:, 0:1]")
                else:
                    lines.append("    thr = x1")
                lines.append(f"    A = {cp['H']!r} * ({cp['Q']!r} + tanh({cp['G']!r} * ({cp['P']!r} * x0 - thr)))")
                lines.append(f"    out[0] = ({w_expr} * A).sum(axis=0)")
                lines.append("    diag = np.diagonal(A, axis1=0, axis2=1).T")
                if cp["globalT"]:
                    lines.append("    out[1] = diag.mean(axis=0, keepdims=True)")
                else:
                    lines.append("    out[1] = diag")
            else:
                tgt_x_name = f"x_{p['tgt']['name']}"
                if cfun.get("needs_xi") and p["tgt_roi"]:
                    lines.append(f"    x_tgt_roi = pool_to_rois({tgt_x_name}, RM_{p['tgt']['name']}, {p['tgt']['n_rois']})")
                    tgt_x_name = "x_tgt_roi"
                for sc_list, tc, tsc, ts in p["channels"]:
                    if cfun["collapses"]:
                        lines.append(f"    xj = np.stack([{', '.join(_g_call(sc) for sc in sc_list)}])")
                        pre_s, post_s = _coupling_expr(cfun, "xj", None, global_mask=f"W_{tag} != 0")
                    else:
                        sc = sc_list[0]
                        lines.append(f"    xj = {_g_call(sc)}")
                        if cfun.get("needs_xi"):
                            xi_s = f"{tgt_x_name}[{tsc}][:, None]"
                            if mm:
                                nms, nmt = p["src"]["n_modes"], p["tgt"]["n_modes"]
                                if nms == nmt:
                                    xi_s = f"{tgt_x_name}[{tsc}][:, None, :]"
                                else:
                                    idx_m = [m if m < nmt else 0 for m in range(nms)]
                                    xi_s = f"{tgt_x_name}[{tsc}][:, None, {idx_m}]"
                            pre_s, post_s = _coupling_expr(cfun, "xj", xi_s)
                        else:
                            pre_s, post_s = _coupling_expr(cfun, "xj")
                    pre_rhs = pre_s if pre_s == "xj" else f"({pre_s})"
                    lines.append(f"    s = ({w_expr} * {pre_rhs}).sum(axis=1)")
                    val = post_s if post_s != "s" else "s"
                    scale_tot = p["scale"] * ts
                    if mm:
                        mm_s = f"({val}) @ MM_{tag}" if not p["mm_trivial"] else val
                        expr_fin = (
                            f"{scale_tot!r} * ({mm_s})"
                            if not math.isclose(scale_tot, 1.0, rel_tol=0.0, abs_tol=0.0)
                            else mm_s
                        )
                    else:
                        eff_scale = scale_tot * float(p["mode_map"][0, 0])
                        expr_fin = (
                            f"{eff_scale!r} * ({val})"
                            if not math.isclose(eff_scale, 1.0, rel_tol=0.0, abs_tol=0.0)
                            else val
                        )
                    lines.append(f"    out[{tc}] += {expr_fin}")
            if p["tgt_roi"]:
                lines.append(f"    return out[:, RM_{p['tgt']['name']}]")
            else:
                lines.append("    return out")
        lines.append("")


def _emit_integrators_and_observers(ctx: SimpleNamespace) -> None:
    """Integrator steps, observation layout and monitor-specific helpers."""
    _data_expr, all_mons, lines, mm, mons, net, per_stage, subs = ctx._data_expr, ctx.all_mons, ctx.lines, ctx.mm, ctx.mons, ctx.net, ctx.per_stage, ctx.subs
    # --- Integrators (only those used) ---
    used_integs = {s["integrator"] for s in subs}
    has_state_stim = any(s["state_stimuli"] for s in subs)
    if not per_stage:
        if "rk4" in used_integs:
            lines.append("def rk4(f, x, c, dt, nz=0.0, clip=None" + (", sd=0.0" if has_state_stim else "") + "):")
            lines.append("    clip = clip or (lambda v: v)")
            lines.append("    k1 = f(x, *c)")
            lines.append("    k2 = f(clip(x + 0.5 * dt * k1), *c)")
            lines.append("    k3 = f(clip(x + 0.5 * dt * k2), *c)")
            lines.append("    k4 = f(clip(x + dt * k3), *c)")
            lines.append("    return clip(x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)" + (" + dt * sd" if has_state_stim else "") + ")")
            lines.append("")
        if "identity" in used_integs:
            lines.append("def identity(f, x, c, dt, nz=0.0, clip=None" + (", sd=0.0" if has_state_stim else "") + "):")
            lines.append("    y = f(x, *c)" + (" + sd" if has_state_stim else ""))
            lines.append("    return y if clip is None else clip(y)")
            lines.append("")
        if "euler" in used_integs:
            lines.append("def euler(f, x, c, dt, nz=0.0, clip=None" + (", sd=0.0" if has_state_stim else "") + "):")
            sd_t = " + dt * sd" if has_state_stim else ""
            lines.append(f"    y = x + dt * f(x, *c){sd_t} + nz")
            lines.append("    return y if clip is None else clip(y)")
            lines.append("")
        if "heun" in used_integs:
            lines.append("def heun(f, x, c, dt, nz=0.0, clip=None" + (", sd=0.0" if has_state_stim else "") + "):")
            sd_t = " + dt * sd" if has_state_stim else ""
            lines.append("    k1 = f(x, *c)")
            lines.append(f"    x1 = x + dt * k1{sd_t} + nz")
            lines.append("    if clip is not None: x1 = clip(x1)")
            lines.append(f"    y = x + 0.5 * dt * (k1 + f(x1, *c)){sd_t} + nz")
            lines.append("    return y if clip is None else clip(y)")
            lines.append("")

    # --- Observation & specialized monitor helpers (concatenated layout!) ---
    n_voi_out, n_nodes_out = 0, 0
    if mons:
        if net["merged"]:
            n_voi_out = len(subs[0]["voi"])
            n_nodes_out = max(ix for s in subs for ix in s["node_indices"]) + 1
            layout_desc = f"merged by node_indices -> ({n_voi_out}, {n_nodes_out})"
        elif net["all_same_voi"]:
            n_voi_out = len(subs[0]["voi"])
            n_nodes_out = sum(s["n"] for s in subs)
            layout_desc = f"concatenated along nodes -> ({n_voi_out}, {n_nodes_out})"
        else:
            n_voi_out = sum(len(s["voi"]) for s in subs)
            n_nodes_out = sum(s["n"] for s in subs)
            layout_desc = f"heterogeneous VOIs (block-diagonal) -> ({n_voi_out}, {n_nodes_out})"

        state_mons = [m for m in mons if m["kind"] not in ("AfferentCoupling", "AfferentCouplingTemporalAverage")]
        if state_mons:
            s_args = ", ".join(s["name"] for s in subs)
            lines.append(f"def observe({s_args}):  # {layout_desc}")
            obs_s = lambda s: (
                f"{s['name']}[{s['voi_indices']}]"
                if (not mm or net["preserve_modes_in_obs"])
                else f"{s['name']}[{s['voi_indices']}].sum(axis=-1)"
            )
            if net["merged"]:
                lines.append(f"    y = np.zeros(({n_voi_out}, {n_nodes_out}))")
                for s in subs:
                    lines.append(f"    y[:, {s['node_indices']}] = {obs_s(s)}")
                lines.append("    return y")
            elif net["all_same_voi"]:
                if len(subs) == 1:
                    lines.append(f"    return {obs_s(subs[0])}")
                else:
                    lines.append(f"    return np.concatenate([{', '.join(obs_s(s) for s in subs)}], axis=1)")
            else:
                lines.append(f"    y = np.zeros(({n_voi_out}, {n_nodes_out}))")
                r0 = c0 = 0
                for s in subs:
                    nv, nn = len(s["voi"]), s["n"]
                    lines.append(f"    y[{r0}:{r0 + nv}, {c0}:{c0 + nn}] = {obs_s(s)}")
                    r0 += nv
                    c0 += nn
                lines.append("    return y")
            lines.append("")

        aff_mons = [m for m in mons if m["kind"] in ("AfferentCoupling", "AfferentCouplingTemporalAverage")]
        if aff_mons:
            c_args = ", ".join(f"c_{s['name']}" for s in subs)
            cvar_counts = {len(s["cvar"]) for s in subs}
            all_same_modes = len({s["n_modes"] for s in subs}) == 1
            lines.append(f"def observe_coupling({c_args}):")
            if len(subs) == 1:
                lines.append(f"    return c_{subs[0]['name']}")
            elif net["merged"] and len(cvar_counts) == 1:
                nv_c = len(subs[0]["cvar"])
                nn_c = max(ix for s in subs for ix in s["node_indices"]) + 1
                tail = f", {max(s['n_modes'] for s in subs)}" if mm else ""
                lines.append(f"    y = np.zeros(({nv_c}, {nn_c}{tail}))")
                for s in subs:
                    m_sl = f", :{s['n_modes']}" if (mm and not all_same_modes) else ""
                    lines.append(f"    y[:, {s['node_indices']}{m_sl}] = c_{s['name']}")
                lines.append("    return y")
            elif len(cvar_counts) == 1 and (not mm or all_same_modes):
                lines.append(f"    return np.concatenate([{c_args}], axis=1)")
            elif len(cvar_counts) == 1:
                nv_c = len(subs[0]["cvar"])
                nn_c = sum(s["n"] for s in subs)
                tail = f", {max(s['n_modes'] for s in subs)}"
                lines.append(f"    y = np.zeros(({nv_c}, {nn_c}{tail}))")
                c0 = 0
                for s in subs:
                    nn = s["n"]
                    lines.append(f"    y[:, {c0}:{c0 + nn}, :{s['n_modes']}] = c_{s['name']}")
                    c0 += nn
                lines.append("    return y")
            else:
                nv_tot = sum(len(s["cvar"]) for s in subs)
                nn_tot = sum(s["n"] for s in subs)
                tail = f", {max(s['n_modes'] for s in subs)}" if mm else ""
                lines.append(f"    y = np.zeros(({nv_tot}, {nn_tot}{tail}))")
                r0 = c0 = 0
                for s in subs:
                    nv, nn = len(s["cvar"]), s["n"]
                    m_sl = f", :{s['n_modes']}" if (mm and not all_same_modes) else ""
                    lines.append(f"    y[{r0}:{r0 + nv}, {c0}:{c0 + nn}{m_sl}] = c_{s['name']}")
                    r0 += nv
                    c0 += nn
                lines.append("    return y")
            lines.append("")

    # Monitor-specific matrices & pure helpers (global + local)
    bw_fns: Dict[Tuple[Tuple[str, float], ...], str] = {}
    for m in all_mons:
        pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
        if m["kind"] == "SpatialAverage":
            lines.append(f"SM_{pfx} = {_data_expr(f'SM_{pfx}', m['spatial_mean'])}")
        elif m["kind"] in ("Projection", "EEG", "MEG", "iEEG"):
            lines.append(f"GAIN_{pfx} = {_data_expr(f'GAIN_{pfx}', m['gain'])}")
            if m["ref_vec"] is not None:
                lines.append(f"REF_{pfx} = {_fmt_array(m['ref_vec'])}")
        elif m["kind"] == "Bold":
            lines.append("")
            p_lines = _pack_param_lines([(k, np.array([v]), False) for k, v in m["hrf_params"].items()])
            lines.append(f"def hrf_{pfx}(t):  # {m['hrf_name']}, t in seconds")
            lines.extend(p_lines)
            lines.append(f"    return {m['hrf_expr']}")
        elif m["kind"] == "BalloonWindkessel":
            bp = m["bw_params"]
            bw_key = tuple(sorted(bp.items()))
            is_new_bw = bw_key not in bw_fns
            if is_new_bw:
                bw_fns[bw_key] = "bw_step_10ms" if not bw_fns else f"bw_step_10ms_{len(bw_fns) + 1}"
            bw_fn = bw_fns[bw_key]
            m["bw_fn"] = bw_fn
            if is_new_bw:
                lines += [
                    "",
                    textwrap.dedent(f"""\
                        def {bw_fn}(st, u):
                            \"\"\"Two 5 ms RK4 substeps of Balloon-Windkessel + Stephan et al. 2007 Eq. 12.\"\"\"
                            tau_s, tau_f, tau_0, alpha, E0 = {bp['signal_decay_s']!r}, {bp['flow_feedback_s2']!r}, {bp['transit_time_s']!r}, {bp['grubb_exponent']!r}, {bp['resting_extraction']!r}
                            eps, nu0, r0, TE, V0 = {bp['intravascular_ratio']!r}, {bp['frequency_offset_hz']!r}, {bp['relaxation_rate_per_s']!r}, {bp['echo_time_s']!r}, {bp['resting_blood_volume']!r}
                            k1, k2, k3 = 4.3 * nu0 * E0 * TE, eps * r0 * E0 * TE, 1.0 - eps
                            def rhs(y):
                                s, f, v, q = y
                                fout = v ** (1.0 / alpha)
                                Ef = -np.expm1(np.log(1.0 - E0) / f)
                                return np.array([u - s / tau_s - (f - 1.0) / tau_f, s, (f - fout) / tau_0, (f * Ef / E0 - fout * q / v) / tau_0])
                            bold_acc = np.zeros_like(u)
                            h = 0.005
                            for _ in range(2):
                                d1 = rhs(st); d2 = rhs(st + 0.5 * h * d1); d3 = rhs(st + 0.5 * h * d2); d4 = rhs(st + h * d3)
                                st = st + (h / 6.0) * (d1 + 2 * d2 + 2 * d3 + d4)
                                bold_acc += V0 * (k1 * (1.0 - st[3]) + k2 * (1.0 - st[3] / st[2]) + k3 * (1.0 - st[2]))
                            return st, bold_acc"""),
                ]
    ctx.n_nodes_out, ctx.n_voi_out = n_nodes_out, n_voi_out


def _emit_simulate_setup(ctx: SimpleNamespace) -> None:
    """Start of ``simulate()``: state, history rings, RNG and monitor accumulators."""
    _data_expr, all_mons, dt0, legacy_python_quirks, lines, mm, n_nodes_out, n_steps_res, n_voi_out, net, projs, subs = ctx._data_expr, ctx.all_mons, ctx.dt0, ctx.legacy_python_quirks, ctx.lines, ctx.mm, ctx.n_nodes_out, ctx.n_steps_res, ctx.n_voi_out, ctx.net, ctx.projs, ctx.subs
    # --- Main simulation loop ---
    max_delay = max([int(p["D_used"].max()) for p in projs] + [0])
    if net["classic_prehistory"] is not None:
        max_delay = max(max_delay, net["classic_prehistory"].shape[0])
    lines += [
        "",
        f"DT0, N_STEPS, MAX_DELAY = {dt0!r}, {n_steps_res}, {max_delay}",
        "",
        "def simulate(initial_state, n_steps=N_STEPS):",
        '    """Run simulation in float64; returns (trajectories_dict, [(times, data), ...])."""',
        "    pad = MAX_DELAY + 3",
    ]
    if legacy_python_quirks:
        lines.append("    h_dtype = np.float32 if LEGACY_FLOAT32_HISTORY else np.float64")
    cast_s = ".astype(h_dtype)" if legacy_python_quirks else ""

    for s in subs:
        sn = s["name"]
        shape = f"({len(s['svars'])}, {s['n']}, {s['n_modes']})" if mm else f"({len(s['svars'])}, {s['n']})"
        lines.append(f"    {sn} = np.array(initial_state[{s['orig_name']!r}], dtype=float).reshape({shape})")
        lines.append(f"    traj_{sn} = np.empty((n_steps,) + {sn}.shape)")
        n_loc = f"(n_steps // {s['K']}) + 1" if s["K"] > 1 else "n_steps"
        for src_roi_flag in (False, True):
            sub_projs = [p for p in projs if p["src"]["name"] == sn and bool(p["src_roi"]) is src_roi_flag]
            if not sub_projs:
                continue
            h_var = f"H_roi_{sn}" if src_roi_flag else f"H_{sn}"
            used_svs = sorted({sc for p in sub_projs for sc in p["src_cvars"]})
            h_n = s["n_rois"] if src_roi_flag else s["n"]
            h_tail = f"({h_n}, {s['n_modes']})" if mm else f"({h_n},)"
            lines.append(f"    {h_var} = {{sv: np.zeros((pad + {n_loc},) + {h_tail}) for sv in {used_svs}}}")
            if src_roi_flag:
                init_src = f"_roi0_{sn}"
                lines.append(f"    {init_src} = pool_to_rois({sn}, RM_{sn}, {s['n_rois']})")
            else:
                init_src = sn
            if len(used_svs) == 1:
                sv0 = used_svs[0]
                lines.append(f"    {h_var}[{sv0}][:pad] = {init_src}[{sv0}]{cast_s}")
            else:
                lines.append(f"    for sv in {used_svs}: {h_var}[sv][:pad] = {init_src}[sv]{cast_s}")
            if net["classic_prehistory"] is not None and sn == "classic":
                ph = net["classic_prehistory"]
                ph_arr = ph if mm else ph[..., 0]
                lines.append(f"    _ph = {_data_expr('PREHISTORY', ph_arr)}")
                for ci, sv in enumerate(s["cvar"]):
                    if sv in used_svs:
                        lines.append(f"    {h_var}[{sv}][pad - {ph.shape[0]}:pad] = _ph[:, {ci}]")
        nz = s["noise"]
        if nz is not None:
            if nz["nsig_scalar"] is not None:
                lines.append(f"    nsig_{sn} = {nz['nsig_scalar']!r}")
            else:
                arr = nz["nsig_full"] if mm else nz["nsig_full"][..., 0]
                lines.append(f"    nsig_{sn} = {_data_expr('nsig_' + sn, arr)}")
            if nz["rng_mode"] == "numpy":
                lines.append(f"    rng_{sn} = np.random.RandomState({nz['seed']})")
                if nz.get("mt_state") is not None:
                    st = nz["mt_state"]
                    key_e = _data_expr(f"MT_KEY_{sn}", np.asarray(st[1], dtype=np.uint32))
                    lines.append(f"    rng_{sn}.set_state(('MT19937', {key_e}, {int(st[2])}, {int(st[3])}, {float(st[4])!r}))  # post-configure MT19937 state")
            if nz["ntau"] > 0.0:
                lines.append(
                    f"    E_{sn} = exp(-{s['dt']!r} / {nz['ntau']!r}); "
                    f"s1e2_{sn} = sqrt(max(0.0, 1.0 - E_{sn}**2)); "
                    f"dsl_{sn} = {s['dt']!r} * sqrt(1.0 / {nz['ntau']!r})"
                )
                if nz.get("mt_state") is not None and nz["init_eta"] is not None:
                    eta_arr = nz["init_eta"] if mm else nz["init_eta"][..., 0]
                    lines.append(f"    eta_{sn} = {_data_expr('ETA_' + sn, eta_arr)}.copy()")
                elif nz["rng_mode"] == "numpy":
                    lines.append(f"    eta_{sn} = rng_{sn}.normal(size={sn}.shape)")
                elif nz["init_eta"] is not None:
                    lines.append(f"    eta_{sn} = np.random.RandomState({nz['seed']}).normal(size={sn}.shape)")
                else:
                    lines.append(f"    eta_{sn} = philox_normal({nz['seed']}, {s['idx']}, (1 << 64) - 1, {sn}.size).reshape({sn}.shape)")

    # Monitor accumulators (global & local)
    if all_mons:
        lines += ["", "    # Monitor accumulators"]
    for m in all_mons:
        pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
        k = m["kind"]
        if m["scope"] == "local":
            s_loc = subs[m["subnet_idx"]]
            nv_m, nn_m = len(s_loc["voi"]), s_loc["n"]
            nm_tail = ()
        else:
            nv_m, nn_m = n_voi_out, n_nodes_out
            nm_tail = (subs[0]["n_modes"],) if (mm and net["preserve_modes_in_obs"]) else ()
        nv_eff = len(m["voi_sel"]) if m.get("voi_sel") is not None else nv_m
        obs_sh = (nv_eff, nn_m) + nm_tail
        lines.append(f"    {pfx}_t, {pfx}_y = [], []")
        if k == "TemporalAverage":
            lines.append(f"    {pfx}_acc = np.zeros({obs_sh})")
        elif k == "GlobalAverage" and not m.get("point_sample"):
            g_cols = 1 if (m["scope"] == "local" or net["merged"] or len(subs) == 1) else len(subs)
            lines.append(f"    {pfx}_acc = np.zeros({(nv_eff, g_cols) + nm_tail})")
        elif k == "SpatialAverage" and not m.get("point_sample"):
            lines.append(f"    {pfx}_acc = np.zeros({(nv_eff, m['spatial_mean'].shape[0]) + nm_tail})")
        elif k in ("Projection", "EEG", "MEG", "iEEG"):
            lines.append(f"    {pfx}_acc = np.zeros(({nv_eff}, {m['gain'].shape[0]}))")
        elif k == "AfferentCouplingTemporalAverage":
            if m["scope"] == "local":
                s_loc = subs[m["subnet_idx"]]
                c_sh = (len(s_loc["cvar"]), s_loc["n"], s_loc["n_modes"]) if mm else (len(s_loc["cvar"]), s_loc["n"])
            else:
                c_nv = len(subs[0]["cvar"]) if len({len(s["cvar"]) for s in subs}) == 1 else sum(len(s["cvar"]) for s in subs)
                c_nn = (max(ix for s in subs for ix in s["node_indices"]) + 1) if net["merged"] else sum(s["n"] for s in subs)
                c_sh = (c_nv, c_nn, max(s["n_modes"] for s in subs)) if mm else (c_nv, c_nn)
            lines.append(f"    {pfx}_acc = np.zeros({c_sh})")
        elif k == "Bold":
            lines.append(f"    {pfx}_hrf = hrf_{pfx}(np.arange({m['N']}) * {m['step_s']!r})")
            lines.append(f"    {pfx}_win = np.zeros({obs_sh})")
            lines.append(f"    {pfx}_stk = np.zeros({(m['N'],) + obs_sh})")
        elif k == "BalloonWindkessel":
            lines.append(f"    {pfx}_drv = np.zeros({nn_m})")
            lines.append(f"    {pfx}_bw = np.array([np.zeros({nn_m}), np.ones({nn_m}), np.ones({nn_m}), np.ones({nn_m})])")
            lines.append(f"    {pfx}_bacc, {pfx}_w10 = np.zeros({nn_m}), 0")
    ctx.cast_s = cast_s


def _emit_step_loop(ctx: SimpleNamespace) -> None:
    """The time loop: coupling, noise/stimulus, integration, history and monitors."""
    cast_s, lines, local_mons, mm, mons, net, per_stage, projs, subs = ctx.cast_s, ctx.lines, ctx.local_mons, ctx.mm, ctx.mons, ctx.net, ctx.per_stage, ctx.projs, ctx.subs
    # --- Step loop ---
    lines += ["", "    for step in range(1, n_steps + 1):"]

    def _emit_coupling_block(indent: str, stage2: bool = False, step_expr: str = "step", suffix: str = "") -> None:
        for s in subs:
            sn = s["name"]
            c_shape = f"({len(s['cvar'])}, {s['n']}, {s['n_modes']})" if mm else f"({len(s['cvar'])}, {s['n']})"
            in_projs = [p for p in projs if p["tgt"]["name"] == sn]
            terms = []
            for p in in_projs:
                h_var = f"H_roi_{p['src']['name']}" if p["src_roi"] else f"H_{p['src']['name']}"
                a_s = [h_var, step_expr]
                if p["cfun"].get("needs_xi"):
                    a_s.append(f"xi_{sn}" if stage2 else sn)
                if per_stage:
                    if stage2:
                        src_xi = f"pool_to_rois(xi_{p['src']['name']}, RM_{p['src']['name']}, {p['src']['n_rois']})" if p["src_roi"] else f"xi_{p['src']['name']}"
                        a_s += ["True", src_xi]
                    else:
                        a_s += ["False", "None"]
                a_s.append("pad")
                terms.append(f"proj_{p['tag']}({', '.join(a_s)})")
            lines.append(f"{indent}c_{sn}{suffix} = " + (" + ".join(terms) if terms else f"np.zeros({c_shape})"))
            if not suffix:
                for st in s["stimuli"]:
                    st_val = f"{st['fn']}(step * DT0)" + ("[:, None]" if mm else "")
                    for slot in st["target_slots"]:
                        lines.append(f"{indent}c_{sn}[{slot}] += {st_val}")

    def _emit_noise_and_sd(s: Dict[str, Any], ind: str, loc_step: str) -> Tuple[str, str]:
        sn = s["name"]
        nz = s["noise"]
        nz_var = "0.0"
        if nz is not None:
            z_expr = (
                f"rng_{sn}.normal(size={sn}.shape)"
                if nz["rng_mode"] == "numpy"
                else f"philox_normal({nz['seed']}, {s['idx']}, {loc_step}, {sn}.size).reshape({sn}.shape)"
            )
            if nz["ntau"] > 0.0:
                lines.append(f"{ind}eta_{sn} = E_{sn} * eta_{sn} + s1e2_{sn} * {z_expr}")
                lines.append(f"{ind}dw_{sn} = dsl_{sn} * eta_{sn}")
            else:
                lines.append(f"{ind}dw_{sn} = sqrt({s['dt']!r}) * {z_expr}")
            if nz["kind"] == "multiplicative":
                lines.append(f"{ind}nz_{sn} = sqrt(2.0 * nsig_{sn}) * {sn}_gfun({sn}) * dw_{sn}")
            else:
                lines.append(f"{ind}nz_{sn} = sqrt(2.0 * nsig_{sn}) * dw_{sn}")
            nz_var = f"nz_{sn}"
        sd_var = "0.0"
        if s["state_stimuli"]:
            lines.append(f"{ind}sd_{sn} = np.zeros_like({sn})")
            for st in s["state_stimuli"]:
                val_e = f"{st['fn']}((step - 1) * DT0)" + ("[:, None]" if mm else "")
                for sv_i in st["stvars"]:
                    lines.append(f"{ind}sd_{sn}[{sv_i}] += {val_e}")
            sd_var = f"sd_{sn}"
        return nz_var, sd_var

    def _emit_history_push(s: Dict[str, Any], ind: str, loc_step: str) -> None:
        sn = s["name"]
        for src_roi_flag in (False, True):
            sub_projs = [p for p in projs if p["src"]["name"] == sn and bool(p["src_roi"]) is src_roi_flag]
            if not sub_projs:
                continue
            h_var = f"H_roi_{sn}" if src_roi_flag else f"H_{sn}"
            used_svs = sorted({sc for p in sub_projs for sc in p["src_cvars"]})
            if src_roi_flag:
                lines.append(f"{ind}roi_{sn} = pool_to_rois({sn}, RM_{sn}, {s['n_rois']})")
                src_e = f"roi_{sn}"
            else:
                src_e = sn
            if len(used_svs) == 1:
                sv0 = used_svs[0]
                lines.append(f"{ind}{h_var}[{sv0}][pad + {loc_step} - 1] = {src_e}[{sv0}]{cast_s}")
            else:
                lines.append(f"{ind}for sv in {used_svs}: {h_var}[sv][pad + {loc_step} - 1] = {src_e}[sv]{cast_s}")

    if not per_stage:
        _emit_coupling_block("        ", stage2=False)
        lines.append("")
        for s in subs:
            sn = s["name"]
            ind = "        "
            if s["K"] > 1:
                lines.append(f"        if step % {s['K']} == 0:")
                ind = "            "
                loc_step = f"step // {s['K']}"
            else:
                loc_step = "step"
            nz_var, sd_var = _emit_noise_and_sd(s, ind, loc_step)
            kw_args = []
            if nz_var != "0.0":
                kw_args.append(nz_var)
            if s["bounds"] or s["clamps"]:
                kw_args.append(f"clip={sn}_clip" if nz_var == "0.0" else f"{sn}_clip")
            if sd_var != "0.0":
                kw_args.append(f"sd={sd_var}")
            extra = (", " + ", ".join(kw_args)) if kw_args else ""
            lines.append(f"{ind}{sn} = {s['integrator']}({sn}_dfun, {sn}, c_{sn}, {s['dt']!r}{extra})")
            _emit_history_push(s, ind, loc_step)
            if s["K"] > 1 and s["noise"] is not None and s["noise"]["rng_mode"] == "numpy":
                lines.append("        elif LEGACY_OFFTICK_MT_DISCARD:")
                lines.append(f"            rng_{sn}.normal(size={sn}.shape)")
            lines.append(f"        traj_{sn}[step - 1] = {sn}")
    else:
        # PerStage two-barrier Heun: Stage 1 computes all predictors before any Stage 2 read
        _emit_coupling_block("        ", stage2=False)
        for s in subs:
            sn = s["name"]
            nz_var, sd_var = _emit_noise_and_sd(s, "        ", "step")
            sd_t = f" + {s['dt']!r} * {sd_var}" if sd_var != "0.0" else ""
            nz_t = f" + {nz_var}" if nz_var != "0.0" else ""
            lines.append(f"        k1_{sn} = {sn}_dfun({sn}, *c_{sn})")
            lines.append(f"        xi_{sn} = {sn} + {s['dt']!r} * k1_{sn}{sd_t}{nz_t}")
            if s["bounds"] or s["clamps"]:
                lines.append(f"        xi_{sn} = {sn}_clip(xi_{sn})")
        lines.append("")
        _emit_coupling_block("        ", stage2=True)
        for s in subs:
            sn = s["name"]
            if s["integrator"] == "heun":
                sd_t = f" + {s['dt']!r} * sd_{sn}" if s["state_stimuli"] else ""
                nz_t = f" + nz_{sn}" if s["noise"] is not None else ""
                lines.append(f"        {sn} = {sn} + {0.5 * s['dt']!r} * (k1_{sn} + {sn}_dfun(xi_{sn}, *c_{sn})){sd_t}{nz_t}")
                if s["bounds"] or s["clamps"]:
                    lines.append(f"        {sn} = {sn}_clip({sn})")
            else:
                lines.append(f"        {sn} = xi_{sn}")
            _emit_history_push(s, "        ", "step")
            lines.append(f"        traj_{sn}[step - 1] = {sn}")

    # Post-step coupling for classic AfferentCoupling* monitors
    need_post_aff = any(m.get("post_step") for m in mons)
    if need_post_aff:
        lines.append("")
        _emit_coupling_block("        ", stage2=False, step_expr="step + 1", suffix="_post")

    # Global monitors
    if mons:
        lines.append("")
        if any(m["kind"] not in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for m in mons):
            lines.append(f"        obs = observe({', '.join(s['name'] for s in subs)})")
        if any(m["kind"] in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for m in mons):
            sfx = "_post" if need_post_aff else ""
            c_names = ", ".join(f"c_{s['name']}{sfx}" for s in subs)
            lines.append(f"        c_obs = observe_coupling({c_names})")
        for m in mons:
            m["step_var"] = "step"
            lines.extend(_emit_monitor_loop_lines(m, f"m{m['idx']}", "obs", "c_obs", "DT0", subs, net, "        "))

    # Local subnet Recorders (sampled on subnet cadence K)
    if local_mons:
        lines.append("")
        for s in subs:
            if not s["local_monitors"]:
                continue
            sn = s["name"]
            ind = "        "
            if s["K"] > 1:
                lines.append(f"        if step % {s['K']} == 0:")
                ind = "            "
                lstep = f"(step // {s['K']})"
            else:
                lstep = "step"
            if any(lm["kind"] not in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for lm in s["local_monitors"]):
                obs_loc = f"{sn}[{s['voi_indices']}].sum(axis=-1)" if mm else f"{sn}[{s['voi_indices']}]"
                lines.append(f"{ind}lobs_{sn} = {obs_loc}")
            for lm in s["local_monitors"]:
                lm["step_var"] = lstep
                lines.extend(_emit_monitor_loop_lines(lm, f"lm{lm['idx']}", f"lobs_{sn}", f"c_{sn}", repr(s["dt"]), subs, net, ind))

    traj_dict = ", ".join(f"{s['orig_name']!r}: traj_{s['name']}" for s in subs)
    outs_list = ", ".join(f"(np.array(m{m['idx']}_t), np.array(m{m['idx']}_y))" for m in mons)
    if local_mons:
        loc_list = ", ".join(f"(np.array(lm{m['idx']}_t), np.array(lm{m['idx']}_y))" for m in local_mons)
        lines += [f"    return {{{traj_dict}}}, [{outs_list}], [{loc_list}]", ""]
    else:
        lines += [f"    return {{{traj_dict}}}, [{outs_list}]", ""]


def _emit_finish(ctx: SimpleNamespace) -> GeneratedScript:
    """``__main__`` block, sidecar loader, final text assembly and validation."""
    _data_expr, include_main, initial_conditions, lines, local_mons, mm, net, sidecar, sidecar_insert_idx, sidecar_path, sidecar_placeholder, subs = ctx._data_expr, ctx.include_main, ctx.initial_conditions, ctx.lines, ctx.local_mons, ctx.mm, ctx.net, ctx.sidecar, ctx.sidecar_insert_idx, ctx.sidecar_path, ctx.sidecar_placeholder, ctx.subs
    # Embed initial conditions & __main__
    if include_main:
        if initial_conditions is not None:
            lines.append("INITIAL_STATE = {")
            for s, ic in zip(subs, initial_conditions):
                arr = np.asarray(ic, dtype=float)
                if not mm and arr.ndim == 3 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                lines.append(f"    {s['orig_name']!r}: {_data_expr('IC_' + s['name'], arr)},")
            lines.append("}")
        lines += [
            "",
            "if __name__ == '__main__':",
            "    import sys",
            "    out_path = sys.argv[1] if len(sys.argv) > 1 else 'results.npz'",
            ("    trajs, outs, local_outs = simulate(INITIAL_STATE)" if local_mons else "    trajs, outs = simulate(INITIAL_STATE)"),
            "    saved = {f'traj_{k}': v for k, v in trajs.items()}",
            "    for i, (t, y) in enumerate(outs):",
            "        saved[f'monitor{i}_times'], saved[f'monitor{i}_data'] = t, y",
            "        print(f'monitor{i}: {y.shape}, t={t[0]:.3g}..{t[-1]:.3g}' if len(t) else f'monitor{i}: empty')",
        ]
        if local_mons:
            lines += [
                "    for i, (t, y) in enumerate(local_outs):",
                "        saved[f'local{i}_times'], saved[f'local{i}_data'] = t, y",
            ]
        lines.append("    np.savez(out_path, **saved)")

    # Insert portable relative sidecar loader if any large arrays were offloaded
    if sidecar:
        sidecar_name = None
        if sidecar_path is not None:
            sc_p = Path(sidecar_path)
            sc_lit = repr(sc_p.name)
            sidecar_name = sc_p.name
            placeholder_used = None
        else:
            sc_p = None
            sc_lit = sidecar_placeholder
            placeholder_used = sidecar_placeholder
        loader_lines = [
            "",
            "from pathlib import Path",
            f"with np.load(Path(__file__).with_name({sc_lit})) as _z:",
            "    _DATA = {k: _z[k] for k in _z.files}",
        ]
        lines[sidecar_insert_idx:sidecar_insert_idx] = loader_lines
    else:
        sc_p = None
        placeholder_used = None
        sidecar_name = None

    text = "\n".join(lines) + "\n"
    _check_script_names(text.replace(sidecar_placeholder, "'x'"))
    if sidecar and sc_p is not None:
        sc_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sc_p, **sidecar)
    return GeneratedScript(
        text,
        sidecar_data=sidecar,
        sidecar_placeholder=placeholder_used,
        sidecar_name=sidecar_name,
        default_name=("classic_sim_ref.py" if net["is_classic"] else "mosaic_sim_ref.py"),
    )


def emit(
    sim: Any,
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    coupling_schedule: Optional[str] = None,
    delay_interp: str = "nearest",
    inline_limit: int = 16,
    sidecar_path: Optional[Union[str, os.PathLike]] = None,
    include_main: bool = True,
    legacy_python_quirks: bool = False,
) -> GeneratedScript:
    """Emit a compact, standalone pure-NumPy float64 script for a mosaic or classic ``Simulator``.

    Returns a :class:`GeneratedScript` (``str`` subclass) with ``.save(path)``,
    ``.run()``, and Jupyter notebook Markdown rendering.

    If ``initial_conditions`` is omitted the script still needs a starting state: a classic
    simulator contributes its ``current_state``; a mosaic simulator draws one from each model's
    ``state_variable_range`` with ``RandomState(0)`` (deterministic, but not the state a later
    ``sim.run()`` would use -- pass ``initial_conditions`` explicitly to compare runs).
    """
    _ensure_configured(sim)
    if include_main and initial_conditions is None:
        initial_conditions = _resolve_ics_for_sim(sim, None, random_state=0)
    net = lower_simulator(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        coupling_schedule=coupling_schedule,
        delay_interp=delay_interp,
    )
    subs, projs, mons, local_mons = net["subnets"], net["projections"], net["monitors"], net["local_monitors"]
    all_mons = mons + local_mons
    dt0, n_steps_res = net["dt0"], net["n_steps"]
    mm = net["any_multimode"]
    per_stage = net["coupling_schedule"] == "per_stage"

    sidecar: Dict[str, np.ndarray] = {}
    sidecar_placeholder = "__TVB_SIDECAR_NAME__"

    def _data_expr(key: str, arr: np.ndarray) -> str:
        a = np.asarray(arr)
        if max(a.shape) > inline_limit:
            sidecar[key] = a
            return f"_DATA[{key!r}]"
        return _fmt_array(a)

    ctx = SimpleNamespace(
        _data_expr=_data_expr,
        all_mons=all_mons,
        dt0=dt0,
        include_main=include_main,
        initial_conditions=initial_conditions,
        legacy_python_quirks=legacy_python_quirks,
        local_mons=local_mons,
        mm=mm,
        mons=mons,
        n_steps_res=n_steps_res,
        net=net,
        per_stage=per_stage,
        projs=projs,
        sidecar=sidecar,
        sidecar_path=sidecar_path,
        sidecar_placeholder=sidecar_placeholder,
        subs=subs,
    )
    _emit_header(ctx)
    _emit_models_and_helpers(ctx)
    _emit_projections(ctx)
    _emit_integrators_and_observers(ctx)
    _emit_simulate_setup(ctx)
    _emit_step_loop(ctx)
    return _emit_finish(ctx)


def write(
    sim: Any,
    path: Union[str, os.PathLike] = "",
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    overwrite: bool = True,
    **emit_kwargs: Any,
) -> GeneratedScript:
    """Emit a standalone NumPy script and save it (defaulting to the current working directory).

    Large matrices (> ``inline_limit``) are automatically written to a sibling
    ``<stem>_data.npz`` loaded via a portable relative ``Path(__file__).with_name(...)``.
    """
    _ensure_configured(sim)
    ics = _resolve_ics_for_sim(sim, initial_conditions, None)
    script = emit(sim, initial_conditions=ics, **emit_kwargs)
    script.save(path, overwrite=overwrite)
    return script
