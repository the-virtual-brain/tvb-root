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

_SD_PARAM = ", sd=0.0"
_DT_SD_TERM = " + dt * sd"
_RETURN_CLIPPED_Y = "    return y if clip is None else clip(y)"
_RETURN_Y = "    return y"
_AFF_MON_KINDS = ("AfferentCoupling", "AfferentCouplingTemporalAverage")
_PROJ_MON_KINDS = ("Projection", "EEG", "MEG", "iEEG")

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


def _is_scalar_param(val: np.ndarray) -> bool:
    return val.size == 1 or bool(np.all(val == val.ravel()[0]))


def _pack_scalar_param_lines(scalars: List[Tuple[str, str]], indent: str) -> List[str]:
    lines: List[str] = []
    for i in range(0, len(scalars), 6):
        chunk = scalars[i : i + 6]
        if len(chunk) == 1:
            lines.append(f"{indent}{chunk[0][0]} = {chunk[0][1]}")
        else:
            lines.append(f"{indent}{', '.join(k for k, _ in chunk)} = {', '.join(v for _, v in chunk)}")
    return lines


def _format_array_param_line(
    k: str,
    shaped: np.ndarray,
    indent: str,
    subnet_name: Optional[str],
    data_expr: Any,
    top_out: Optional[List[str]],
) -> str:
    if data_expr is None or subnet_name is None:
        return f"{indent}{k} = {_fmt_array(shaped)}"
    key = f"P_{subnet_name}_{k}"
    expr = data_expr(key, shaped)
    if expr.startswith("_DATA[") and top_out is not None:
        top_out.append(f"{key} = {expr}")
        return f"{indent}{k} = {key}"
    return f"{indent}{k} = {expr}"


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
    scalars = [(k, _fmt_num(v.ravel()[0])) for k, v, _ in params if _is_scalar_param(v)]
    arrays = [(k, v) for k, v, _ in params if not _is_scalar_param(v)]
    lines = _pack_scalar_param_lines(scalars, indent)
    for k, v in arrays:
        shaped = _shape_spatial_param(v, n_nodes, n_modes, mm) if n_nodes is not None else v.ravel()
        lines.append(_format_array_param_line(k, shaped, indent, subnet_name, data_expr, top_out))
    return lines


_NN_ACTIVATIONS = {
    "tanh": "return np.tanh(z)",
    "silu": "e = np.exp(-np.abs(z))\n    return z * np.where(z >= 0, 1.0, e) / (1.0 + e)   # z * sigmoid(z), overflow-safe",
    "leaky_relu": "return np.where(z > 0, z, {slope!r} * z)",
    "softplus": "return np.where(z > 30, z, np.where(z < -30, np.exp(z), np.log1p(np.exp(np.clip(z, -30, 30)))))",
    "elu": "return np.where(z > 0, z, np.expm1(np.minimum(z, 0.0)))",
}


def _emit_nn_weights(s: Dict[str, Any], data_expr: Any) -> List[str]:
    nn, name = s["nn"], s["name"]
    upper = name.upper()
    out = [
        f"# {name} dfun: MLP {' -> '.join(str(d) for d in nn['layer_dims'])}, "
        f"activation={nn['activation']}, inputs = [state({len(s['svars'])}), coupling({nn['n_cvar']}), "
        f"local_coupling({nn['n_lc']}), params({len(nn['param_names'])})]",
        f"def {name}_act(z):",
        "    " + _NN_ACTIVATIONS[nn["activation"]].format(slope=nn["leaky_slope"]),
        f"{upper}_LAYERS = [  # (W[out, in], b[out]) per layer; activation after every layer but the last",
    ]
    for i, (w_mat, b_vec) in enumerate(nn["layers"]):
        out.extend([
            f"    ({data_expr(f'NN_W{i}_{name}', w_mat)},",
            f"     {data_expr(f'NN_b{i}_{name}', b_vec)}),",
        ])
    out.append("]")
    for key in ("in_mean", "in_inv_std", "out_scale", "out_bias"):
        if nn[key] is not None:
            out.append(f"{upper}_{key.upper()} = {data_expr(f'NN_{key}_{name}', nn[key])}")
    if nn["param_names"]:
        out.append(f"{upper}_P = {data_expr(f'NN_P_{name}', nn['params'])}   # {', '.join(nn['param_names'])}  (n_parm, n_nodes)")
    return out


def _build_nn_input_rows(s: Dict[str, Any], cargs: List[str]) -> List[str]:
    nn, name = s["nn"], s["name"]
    rows = ["_x.reshape(nv, -1)"] + [f"{c}.reshape(1, -1)" for c in cargs]
    for lc_i in range(nn["n_lc"]):
        if s["lc_mat"] is None:
            rows.append("np.zeros((1, _x[0].size))")
        else:
            sv_i = lc_i if lc_i < len(s["svars"]) else 0
            rows.append(f"(LC_{name} @ _x[{sv_i}]).reshape(1, -1)")
    if nn["param_names"]:
        p_expr = f"np.repeat({name.upper()}_P, {s['n_modes']}, axis=1)" if s["n_modes"] > 1 else f"{name.upper()}_P"
        rows.append(p_expr)
    return rows


def _emit_nn_dfun(s: Dict[str, Any], data_expr: Any) -> List[str]:
    """Emit the forward pass of a trained NeuralODE MLP as plain NumPy.

    ``dx = MLP([x; c; lc; p])`` applied independently to every (node, mode) column.  The
    weights are the trained float32 values, widened to float64 (exact), so the script is a
    float64 evaluation of the very same network; expect ~1e-7 relative differences from the
    float32 Python/C++ implementations per call.
    """
    nn, name = s["nn"], s["name"]
    upper = name.upper()
    out = _emit_nn_weights(s, data_expr)
    cargs = [f"c{i}" for i in range(nn["n_cvar"])]
    rows = _build_nn_input_rows(s, cargs)
    out.extend([
        "",
        f"def {name}_dfun(_x, {', '.join(cargs)}):" if cargs else f"def {name}_dfun(_x):",
        "    nv = _x.shape[0]",
        "    h = np.concatenate([" + ", ".join(rows) + "], axis=0)   # (n_in, nodes*modes)",
    ])
    if nn["in_mean"] is not None:
        out.append(f"    h = (h - {upper}_IN_MEAN[:, None]) * {upper}_IN_INV_STD[:, None]")
    out.extend([
        f"    for i, (W, b) in enumerate({upper}_LAYERS):",
        "        h = W @ h + b[:, None]",
        f"        if i < len({upper}_LAYERS) - 1: h = {name}_act(h)",
    ])
    if nn["out_scale"] is not None:
        out.append(f"    h = h * {upper}_OUT_SCALE[:, None] + {upper}_OUT_BIAS[:, None]")
    out.append("    return h.reshape(_x.shape)")
    return out


def _emit_subnet_preamble(s: Dict[str, Any], data_expr: Any) -> List[str]:
    name = s["name"]
    changed = [f"{k}={_fmt_scalar_or_array(v)}" for k, v, c in s["params"] if c]
    note = f"  (changed: {', '.join(changed)})" if changed else ""
    out = [
        f"# {name}: {s['model']}, {s['n']} nodes"
        + (f" x {s['n_modes']} modes" if s["n_modes"] > 1 else "")
        + f", dt={s['dt']} ms{note}"
    ]
    if s["is_combined"]:
        out.extend(f"_{name}_{dn} = {_fmt_array(arr)}" for dn, arr in s["derived_mats"])
        out.extend(f"_{name}_{dn} = {_fmt_array(arr)}" for dn, arr in s["derived_vecs"])
    if s["lc_mat"] is not None:
        out.append(f"LC_{name} = {data_expr('LC_' + name, s['lc_mat'])}")
    if s["region_mapping"] is not None:
        out.append(f"RM_{name} = {data_expr('RM_' + name, s['region_mapping'])}")
    return out


def _emit_dfun_lc_lines(s: Dict[str, Any], ct_args: List[str]) -> List[str]:
    if s["lc_mat"] is None:
        return []
    name = s["name"]
    out: List[str] = []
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
    out.extend(f"    {ct_args[ci]} = {ct_args[ci]} + {expr_add}" for ci, expr_add in s["lc_wiring"].get("add_cvar", {}).items())
    out.extend(f"    {pname} = {pname} + {expr_add}" for pname, expr_add in s["lc_wiring"].get("add_param", {}).items())
    return out


def _emit_dfun_combined_lines(s: Dict[str, Any]) -> List[str]:
    if not s["is_combined"]:
        return []
    name = s["name"]
    out = [f"    {ct} = {ct}.sum(axis=-1, keepdims=True)" for ct in s["coupling_terms"]]
    out.extend(f"    {dn} = _{name}_{dn}[None, :]" for dn, _ in s["derived_vecs"])
    out.extend(f"    {op_name} = {op_sv} @ _{name}_{op_mat}" for op_name, op_mat, op_sv in s["derived_ops"])
    return out


def _emit_dfun_return_lines(s: Dict[str, Any], ct_args: List[str]) -> List[str]:
    if len(s["svars"]) == 1:
        k = s["svars"][0]
        return [f"    return np.array([{s['dfuns'][k]}])"]
    array_names = (
        set(s["svars"])
        | set(ct_args)
        | {ik for ik, _ in s["intermediates"]}
        | {pk for pk, pv, _ in s["params"] if not _is_scalar_param(pv)}
    )
    if s["lc_mat"] is not None:
        array_names |= {f"lc_{ci}" for ci in range(len(s["lc_sources"]))}
    if s["is_combined"]:
        array_names |= {dn for dn, _ in s["derived_vecs"]} | {op_n for op_n, _, _ in s["derived_ops"]}
    out = ["    return np.array(["]
    for k in s["svars"]:
        expr_k = s["dfuns"][k]
        used_k = {n.id for n in ast.walk(ast.parse(expr_k, mode="eval")) if isinstance(n, ast.Name)}
        if not (used_k & array_names):
            expr_k = f"np.broadcast_to({expr_k}, _x[0].shape)"
        out.append(f"        {expr_k},  # d{k}")
    out.append("    ])")
    return out


def _emit_expr_dfun(s: Dict[str, Any], mm: bool, data_expr: Any) -> List[str]:
    name = s["name"]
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
    ct_args = list(s["coupling_terms"])
    while len(ct_args) < len(s["cvar"]):
        ct_args.append(f"_c{len(ct_args)}")
    sv_unpack = ", ".join(s["svars"]) + ("," if len(s["svars"]) == 1 else "")
    out = list(top_param_lines)
    out.extend([
        f"def {name}_dfun(_x, {', '.join(ct_args)}):",  # '_x': a state variable may itself be called 'x'
        f"    {sv_unpack} = _x",
    ])
    out.extend(dfun_param_lines)
    out.extend(f"    {ck} = {cv!r}" for ck, cv in s["consts"].items())
    out.extend(f"    def {hn}({hargs}): return {hbody}" for hn, hargs, hbody in s["helpers"])
    out.extend(_emit_dfun_lc_lines(s, ct_args))
    out.extend(_emit_dfun_combined_lines(s))
    out.extend(f"    {ik} = {iv}" for ik, iv in s["intermediates"])
    out.extend(_emit_dfun_return_lines(s, ct_args))
    return out


def _emit_subnet_extras(s: Dict[str, Any], data_expr: Any) -> List[str]:
    name = s["name"]
    out: List[str] = []
    if s["bounds"] or s["clamps"]:
        out.extend(["", f"def {name}_clip(x):"])
        out.extend(
            f"    x[{sv_i}] = np.clip(x[{sv_i}], {lo!r}, {hi!r})  # {s['svars'][sv_i]}"
            for sv_i, (lo, hi) in s["bounds"].items()
        )
        out.extend(
            f"    x[{sv_i}] = {_fmt_scalar_or_array(cval)}  # clamped {s['svars'][sv_i]}"
            for sv_i, cval in s["clamps"]
        )
        out.append("    return x")

    if s["noise"] and s["noise"]["kind"] == "multiplicative":
        p_lines = _pack_param_lines([(k, np.array([v]), False) for k, v in s["noise"]["mul_params"].items()])
        out.extend(["", f"def {name}_gfun(x):", *p_lines, f"    return {s['noise']['mul_expr']}"])

    for st in s["stimuli"]:
        p_lines = _pack_param_lines([(k, np.array([v]), False) for k, v in st["params"].items()])
        trunc = f"  # truncated from {st['n_regions']} regions" if st["truncated"] else ""
        sp_e = data_expr(f"SP_{st['fn']}", st["spatial"])
        out.extend([
            "",
            f"def {st['fn']}(t):  # {st['equation']} -> {','.join(st['target_names'])}",
            *p_lines,
            f"    return {st['scale']!r} * {sp_e} * ({st['expr']}){trunc}",
        ])

    for st in s["state_stimuli"]:
        p_lines = _pack_param_lines([(k, np.array([v]), False) for k, v in st["params"].items()])
        sp_e = data_expr(f"SP_{st['fn']}", st["spatial"])
        out.extend([
            "",
            f"def {st['fn']}(t):  # classic {st['equation']} state-derivative stimulus",
            *p_lines,
            f"    return {sp_e} * ({st['expr']})",
        ])
    return out


def _emit_subnet_code(s: Dict[str, Any], mm: bool, data_expr: Any) -> List[str]:
    out = _emit_subnet_preamble(s, data_expr)
    if s.get("nn"):
        out.extend(_emit_nn_dfun(s, data_expr))
    else:
        out.extend(_emit_expr_dfun(s, mm, data_expr))
    out.extend(_emit_subnet_extras(s, data_expr))
    return out


def _coupling_linear(p: Dict[str, Any], var: str) -> Tuple[str, str]:
    post = f"{p['a']!r} * s" + (
        f" + {p['b']!r}" if not math.isclose(p["b"], 0.0, abs_tol=0.0) else ""
    )
    return var, post


def _coupling_presigmoidal_dynamic(p: Dict[str, Any], var: str, global_mask: Optional[str]) -> Tuple[str, str]:
    thr = f"{var}[1][{global_mask}].mean(axis=0)" if p["globalT"] else f"{var}[1]"
    return f"{p['H']!r} * ({p['Q']!r} + tanh({p['G']!r} * ({p['P']!r} * {var}[0] - {thr})))", "s"


def _coupling_expr(
    cfun: Dict[str, Any], var: str, xi_var: Optional[str] = None, global_mask: Optional[str] = None
) -> Tuple[str, str]:
    k, p = cfun["kind"], cfun["params"]
    builders = {
        "Identity": lambda: (var, "s"),
        "Linear": lambda: _coupling_linear(p, var),
        "Scaling": lambda: (var, f"{p['a']!r} * s"),
        "Sigmoidal": lambda: (
            var,
            f"{p['cmin']!r} + ({p['cmax'] - p['cmin']!r}) / "
            f"(1.0 + exp(-{p['a']!r} * (s - {p['midpoint']!r}) / {p['sigma']!r}))",
        ),
        "Difference": lambda: (f"({var} - {xi_var})" if xi_var else var, f"{p['a']!r} * s"),
        "Kuramoto": lambda: (f"sin({var} - {xi_var})" if xi_var else f"sin({var})", f"{p['a'] * p['inv_N']!r} * s"),
        "HyperbolicTangent": lambda: (
            f"{p['a']!r} * (1.0 + tanh(({p['b']!r} * {var} - {p['midpoint']!r}) / {p['sigma']!r}))", "s"
        ),
        "SigmoidalJansenRit": lambda: (
            f"{p['cmin']!r} + ({p['cmax'] - p['cmin']!r}) / "
            f"(1.0 + exp({p['r']!r} * ({p['midpoint']!r} - ({var}[0] - {var}[1]))))",
            f"{p['a']!r} * s",
        ),
        "SigmoidalJansenRitLegacy": lambda: (
            f"{p['a'] * 2.0 * p['e0']!r} / (1.0 + exp({p['r']!r} * ({p['v0']!r} - {var})))", "s"
        ),
        "PreSigmoidalStatic": lambda: (
            f"{p['H']!r} * ({p['Q']!r} + tanh({p['G']!r} * ({p['P']!r} * {var} - {p['theta']!r})))", "s"
        ),
        "PreSigmoidalDynamic": lambda: _coupling_presigmoidal_dynamic(p, var, global_mask),
    }
    builder = builders.get(k)
    if builder is None:
        raise NotImplementedError(k)
    return builder()


def _fmt_avg_flush(indent: str, m: Dict[str, Any], prefix: str, dt_expr: str) -> str:
    istep = m["istep"]
    return (
        f"{indent}if {m['step_var']} % {istep} == 0: "
        f"{prefix}_t.append(({m['step_var']} - {istep / 2.0!r}) * {dt_expr}); "
        f"{prefix}_y.append({prefix}_acc / {istep}); {prefix}_acc[:] = 0"
    )


def _emit_global_avg_loop(
    m: Dict[str, Any],
    prefix: str,
    obs_var: str,
    o_sel: str,
    dt_expr: str,
    subs: List[Dict[str, Any]],
    net: Dict[str, Any],
    indent: str,
) -> List[str]:
    if m.get("point_sample"):
        return [
            f"{indent}if {m['step_var']} % {m['istep']} == 0: {prefix}_t.append({m['step_var']} * {dt_expr}); "
            f"{prefix}_y.append({o_sel}.mean(axis=1, keepdims=True))"
        ]
    lines: List[str] = []
    if m["scope"] == "local" or net["merged"] or len(subs) == 1:
        lines.append(f"{indent}{prefix}_acc += {o_sel}.mean(axis=1, keepdims=True)")
    elif net["all_same_voi"]:
        c0, sl = 0, []
        for s in subs:
            sl.append(f"{obs_var}[:, {c0}:{c0 + s['n']}].mean(axis=1)")
            c0 += s["n"]
        lines.append(f"{indent}{prefix}_acc += np.stack([{', '.join(sl)}], axis=1)")
    else:
        r0 = c0 = 0
        for si, s in enumerate(subs):
            nv, nn = len(s["voi"]), s["n"]
            lines.append(f"{indent}{prefix}_acc[{r0}:{r0 + nv}, {si}] += {obs_var}[{r0}:{r0 + nv}, {c0}:{c0 + nn}].mean(axis=1)")
            r0 += nv
            c0 += nn
    lines.append(_fmt_avg_flush(indent, m, prefix, dt_expr))
    return lines


def _emit_spatial_avg_loop(
    m: Dict[str, Any], prefix: str, o_sel: str, dt_expr: str, net: Dict[str, Any], indent: str
) -> List[str]:
    sm_expr = (
        f"np.einsum('an,vnm->vam', SM_{prefix}, {o_sel})"
        if (net["any_multimode"] and net["preserve_modes_in_obs"])
        else f"{o_sel} @ SM_{prefix}.T"
    )
    if m.get("point_sample"):
        return [f"{indent}if {m['step_var']} % {m['istep']} == 0: {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({sm_expr})"]
    return [f"{indent}{prefix}_acc += {sm_expr}", _fmt_avg_flush(indent, m, prefix, dt_expr)]


def _emit_projection_mon_loop(
    m: Dict[str, Any], prefix: str, obs_var: str, dt_expr: str, net: Dict[str, Any], indent: str
) -> List[str]:
    istep = m["istep"]
    o_in = f"{obs_var}.sum(axis=-1)" if (net["any_multimode"] and net["preserve_modes_in_obs"]) else obs_var
    o_p = f"{o_in}[{m['voi_sel']}]" if m["voi_sel"] is not None else o_in
    lines = [
        f"{indent}{prefix}_acc += {o_p} @ GAIN_{prefix}.T",
        f"{indent}if {m['step_var']} % {istep} == 0:",
        f"{indent}    y_p = {prefix}_acc / {istep}; {prefix}_acc[:] = 0",
    ]
    if m["ref_vec"] is not None:
        lines.append(f"{indent}    y_p = y_p - (y_p @ REF_{prefix})[:, None]")
    lines.append(f"{indent}    {prefix}_t.append(({m['step_var']} - {istep / 2.0!r}) * {dt_expr}); {prefix}_y.append(y_p)")
    return lines


def _emit_bold_mon_loop(
    m: Dict[str, Any], prefix: str, o_sel: str, dt_expr: str, indent: str
) -> List[str]:
    ii, istep = m["interim_istep"], m["istep"]
    conv = f"np.tensordot(h_k[::-1], {prefix}_stk, axes=1)"
    if m["volterra"]:
        kv = m["hrf_params"]["k_1"] * m["hrf_params"]["V_0"]
        out_expr = f"({conv} - 1.0) * {kv!r}"
    else:
        out_expr = conv
    return [
        f"{indent}{prefix}_win += {o_sel}",
        f"{indent}if {m['step_var']} % {ii} == 0:",
        f"{indent}    {prefix}_stk = np.roll({prefix}_stk, -1, axis=0); {prefix}_stk[-1] = {prefix}_win / {ii}; {prefix}_win[:] = 0",
        f"{indent}if {m['step_var']} % {istep} == 0:",
        f"{indent}    h_k = np.roll({prefix}_hrf, 1) if LEGACY_BOLD_HRF_SHIFT else {prefix}_hrf",
        f"{indent}    {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({out_expr})",
    ]


def _emit_bw_mon_loop(m: Dict[str, Any], prefix: str, obs_var: str, indent: str) -> List[str]:
    ds, bs = m["bw_drive_steps"], m["bw_bold_steps"]
    bw_fn = m.get("bw_fn", "bw_step_10ms")
    return [
        f"{indent}{prefix}_drv += {obs_var}[{m['voi_idx']}]",
        f"{indent}if {m['step_var']} % {ds} == 0:",
        f"{indent}    u_bw = ({prefix}_drv / {ds} - {m['drive_baseline']!r}) * {m['drive_scale']!r}; {prefix}_drv[:] = 0",
        f"{indent}    {prefix}_bw, db = {bw_fn}({prefix}_bw, u_bw); {prefix}_bacc += db; {prefix}_w10 += 1",
        f"{indent}    if {prefix}_w10 % {bs} == 0:",
        f"{indent}        {prefix}_t.append(({prefix}_w10 - {0.5 * bs!r}) * 10.0); {prefix}_y.append(({prefix}_bacc / {2 * bs})[None, :]); {prefix}_bacc[:] = 0",
    ]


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
    if k in _PROJ_MON_KINDS:
        return _emit_projection_mon_loop(m, prefix, obs_var, dt_expr, net, indent)
    dispatch = {
        "Raw": lambda: [f"{indent}{prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({o_sel}.copy())"],
        "SubSample": lambda: [f"{indent}if {m['step_var']} % {istep} == 0: {prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({o_sel}.copy())"],
        "TemporalAverage": lambda: [f"{indent}{prefix}_acc += {o_sel}", _fmt_avg_flush(indent, m, prefix, dt_expr)],
        "GlobalAverage": lambda: _emit_global_avg_loop(m, prefix, obs_var, o_sel, dt_expr, subs, net, indent),
        "SpatialAverage": lambda: _emit_spatial_avg_loop(m, prefix, o_sel, dt_expr, net, indent),
        "AfferentCoupling": lambda: [f"{indent}{prefix}_t.append({m['step_var']} * {dt_expr}); {prefix}_y.append({cobs_var}.copy())"],
        "AfferentCouplingTemporalAverage": lambda: [f"{indent}{prefix}_acc += {cobs_var}", _fmt_avg_flush(indent, m, prefix, dt_expr)],
        "Bold": lambda: _emit_bold_mon_loop(m, prefix, o_sel, dt_expr, indent),
        "BalloonWindkessel": lambda: _emit_bw_mon_loop(m, prefix, obs_var, indent),
    }
    fn = dispatch.get(k)
    return fn() if fn is not None else []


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


def _format_subnet_header_lines(s: Dict[str, Any]) -> List[str]:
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
    lines = [
        f"  {s['name']}: {s['model']} ({s['n']}{m_s}), {s['integrator']} dt={s['dt']}ms{k_lbl}{lc_lbl}{nz_s}"
        + (f", non-default: {','.join(ch)}" if ch else "")
    ]
    lines.extend(
        f"    stim {st['equation']} -> {','.join(st['target_names'])} (scale={st['scale']})"
        for st in s["stimuli"]
    )
    lines.extend(
        f"    state stim {st['equation']} -> stvar={st['stvars']}"
        for st in s["state_stimuli"]
    )
    return lines


def _emit_header(ctx: SimpleNamespace) -> None:
    """Module docstring summarising the simulated setup, plus imports."""
    sim_kind = "classic Simulator" if ctx.net["is_classic"] else "mosaic Simulator"
    hdr = [
        f'"""Standalone pure-NumPy (float64) TVB reference script ({sim_kind}) — zero tvb imports.',
        f"Generated {datetime.date.today().isoformat()} by tvb.simulator.backend.numpy_ref.",
        "",
        "Setup",
        "-----",
    ]
    for s in ctx.subs:
        hdr.extend(_format_subnet_header_lines(s))
    for p in ctx.projs:
        di_lbl = f", interp={p['delay_interp']}" if p["delay_interp"] != "nearest" else ""
        hdr.append(
            f"  {p['src']['name']}.{','.join(p['src_sv_names'])} -> "
            f"{p['tgt']['name']}.{','.join(p['tgt_ct_names'])} "
            f"({p['kind']}, {int((p['W'] != 0).sum())} edges, delays 0..{int(p['D_used'].max())}, "
            f"{p['cfun']['kind']}, scale={p['scale']}{di_lbl})"
        )
    hdr.extend(f"  monitor: {m['kind']}(period={m['period']}ms, istep={m['istep']})" for m in ctx.mons)
    hdr.extend(
        f"  local monitor [{m['subnet_name']}]: {m['kind']}(period={m['period']}ms, istep={m['istep']})"
        for m in ctx.local_mons
    )
    sched_lbl = f", coupling_schedule={ctx.net['coupling_schedule']}" if ctx.per_stage else ""
    hdr.extend([
        f"  run: {ctx.n_steps_res} steps x dt0={ctx.dt0}ms = {ctx.n_steps_res * ctx.dt0:g}ms{sched_lbl}",
        '"""',
    ])
    ctx.lines = ["\n".join(hdr), "", "import numpy as np", "from numpy import exp, log, sqrt, tanh, sin, cos, pi"]


def _emit_models_and_helpers(ctx: SimpleNamespace) -> None:
    """Legacy-behaviour switches, per-subnet models/stimuli and optional helper functions."""
    _data_expr, all_mons, legacy_python_quirks, lines, mm, net, projs, subs = (
        ctx._data_expr, ctx.all_mons, ctx.legacy_python_quirks, ctx.lines, ctx.mm, ctx.net, ctx.projs, ctx.subs
    )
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
        switches.extend([
            "LEGACY_FLOAT32_HISTORY = True  # Python mosaic stores delay ring in float32 (~1e-9)",
            "LEGACY_EPS_COLUMN0 = True      # BaseProjection adds 2*eps to col 0 (~1e-16)",
        ])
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


def _emit_projection_arrays(p: Dict[str, Any], ctx: SimpleNamespace) -> List[str]:
    tag, cfun = p["tag"], p["cfun"]
    out = [
        "",
        f"# {tag}: {p['src']['name']}.{','.join(p['src_sv_names'])} -> "
        f"{p['tgt']['name']}.{','.join(p['tgt_ct_names'])} ({p['kind']}, {cfun['kind']})",
        f"W_{tag} = {ctx._data_expr('W_' + tag, p['W'])}",
    ]
    if ctx.legacy_python_quirks and not ctx.net["is_classic"]:
        out.append(f"if LEGACY_EPS_COLUMN0: W_{tag}[W_{tag}[:, 0] != 0, 0] += 2 * np.finfo(float).eps")
    if p["L"] is not None:
        out.append(f"L_{tag} = {ctx._data_expr('L_' + tag, p['L'])}")
        if p["delay_interp"] == "nearest":
            out.append(
                f"D_{tag} = np.where(W_{tag} != 0, np.round(L_{tag} / {p['cv']!r} / {p['src']['dt']!r}), 0).astype(int)"
            )
            out.extend(
                f"D_{tag}[{i}, {j}] = {int(p['D_used'][i, j])}  # differs from formula"
                for i, j in p["mismatch"]
            )
    else:
        out.append(f"D_{tag} = np.zeros({p['W'].shape}, dtype=int)")
    if not p["mm_trivial"]:
        out.append(f"MM_{tag} = {_fmt_array(p['mode_map'])}")
    return out


def _build_proj_gather_expr(p: Dict[str, Any], sv: int, h_var: str, per_stage: bool) -> str:
    tag = p["tag"]
    ns = p["W"].shape[1]
    if p["delay_interp"] != "nearest" and p["L"] is not None:
        st2 = (
            f", stage2=stage2, xi=xi_{p['src']['name']}[{sv}] if xi_{p['src']['name']} is not None else None"
            if per_stage else ""
        )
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


def _emit_presigmoidal_classic_body(
    p: Dict[str, Any], h_var: str, w_expr: str, per_stage: bool
) -> List[str]:
    cp = p["cfun"]["params"]
    sc0, sc1 = p["src_cvars"][0], p["src_cvars"][1]
    g0 = _build_proj_gather_expr(p, sc0, h_var, per_stage)
    g1 = _build_proj_gather_expr(p, sc1, h_var, per_stage)
    return [
        f"    x0, x1 = {g0}, {g1}",
        "    thr = x1[:, 0:1]" if cp["globalT"] else "    thr = x1",
        f"    A = {cp['H']!r} * ({cp['Q']!r} + tanh({cp['G']!r} * ({cp['P']!r} * x0 - thr)))",
        f"    out[0] = ({w_expr} * A).sum(axis=0)",
        "    diag = np.diagonal(A, axis1=0, axis2=1).T",
        "    out[1] = diag.mean(axis=0, keepdims=True)" if cp["globalT"] else "    out[1] = diag",
    ]


def _format_channel_xi(p: Dict[str, Any], tgt_x_name: str, tsc: int, mm: bool) -> str:
    if not mm:
        return f"{tgt_x_name}[{tsc}][:, None]"
    nms, nmt = p["src"]["n_modes"], p["tgt"]["n_modes"]
    if nms == nmt:
        return f"{tgt_x_name}[{tsc}][:, None, :]"
    idx_m = [m if m < nmt else 0 for m in range(nms)]
    return f"{tgt_x_name}[{tsc}][:, None, {idx_m}]"


def _format_channel_final_expr(p: Dict[str, Any], post_s: str, ts: float, mm: bool) -> str:
    val = post_s if post_s != "s" else "s"
    scale_tot = p["scale"] * ts
    if mm:
        mm_s = f"({val}) @ MM_{p['tag']}" if not p["mm_trivial"] else val
        return (
            f"{scale_tot!r} * ({mm_s})"
            if not math.isclose(scale_tot, 1.0, rel_tol=0.0, abs_tol=0.0)
            else mm_s
        )
    eff_scale = scale_tot * float(p["mode_map"][0, 0])
    return (
        f"{eff_scale!r} * ({val})"
        if not math.isclose(eff_scale, 1.0, rel_tol=0.0, abs_tol=0.0)
        else val
    )


def _emit_projection_channel(
    p: Dict[str, Any],
    channel: Tuple[List[int], int, int, float],
    tgt_x_name: str,
    h_var: str,
    w_expr: str,
    ctx: SimpleNamespace,
) -> List[str]:
    sc_list, tc, tsc, ts = channel
    cfun, tag = p["cfun"], p["tag"]
    if cfun["collapses"]:
        g_list = ", ".join(_build_proj_gather_expr(p, sc, h_var, ctx.per_stage) for sc in sc_list)
        xj_line = f"    xj = np.stack([{g_list}])"
        pre_s, post_s = _coupling_expr(cfun, "xj", None, global_mask=f"W_{tag} != 0")
    else:
        xj_line = f"    xj = {_build_proj_gather_expr(p, sc_list[0], h_var, ctx.per_stage)}"
        xi_s = _format_channel_xi(p, tgt_x_name, tsc, ctx.mm) if cfun.get("needs_xi") else None
        pre_s, post_s = _coupling_expr(cfun, "xj", xi_s)
    pre_rhs = pre_s if pre_s == "xj" else f"({pre_s})"
    expr_fin = _format_channel_final_expr(p, post_s, ts, ctx.mm)
    return [
        xj_line,
        f"    s = ({w_expr} * {pre_rhs}).sum(axis=1)",
        f"    out[{tc}] += {expr_fin}",
    ]


def _emit_single_projection(p: Dict[str, Any], ctx: SimpleNamespace) -> List[str]:
    tag, cfun = p["tag"], p["cfun"]
    out = _emit_projection_arrays(p, ctx)
    h_var = f"H_roi_{p['src']['name']}" if p["src_roi"] else f"H_{p['src']['name']}"
    args = [h_var, "step"]
    if cfun.get("needs_xi"):
        args.append(f"x_{p['tgt']['name']}")
    if ctx.per_stage:
        args += ["stage2=False", f"xi_{p['src']['name']}=None"]
    w_expr = f"W_{tag}[..., None]" if ctx.mm else f"W_{tag}"
    out_n = p["W"].shape[0] if p["tgt_roi"] else p["tgt"]["n"]
    out_shape = (
        f"({len(p['tgt']['cvar'])}, {out_n}, {p['tgt']['n_modes']})"
        if ctx.mm else f"({len(p['tgt']['cvar'])}, {out_n})"
    )
    out.extend(["", f"def proj_{tag}({', '.join(args)}, pad=0):", f"    out = np.zeros({out_shape})"])

    if cfun["kind"] == "PreSigmoidalClassicDynamic":
        out.extend(_emit_presigmoidal_classic_body(p, h_var, w_expr, ctx.per_stage))
    else:
        tgt_x_name = f"x_{p['tgt']['name']}"
        if cfun.get("needs_xi") and p["tgt_roi"]:
            out.append(f"    x_tgt_roi = pool_to_rois({tgt_x_name}, RM_{p['tgt']['name']}, {p['tgt']['n_rois']})")
            tgt_x_name = "x_tgt_roi"
        for ch in p["channels"]:
            out.extend(_emit_projection_channel(p, ch, tgt_x_name, h_var, w_expr, ctx))
    out.append(f"    return out[:, RM_{p['tgt']['name']}]" if p["tgt_roi"] else "    return out")
    return out


def _emit_projections(ctx: SimpleNamespace) -> None:
    """Weights, delays and one coupling function per projection."""
    if not ctx.projs:
        return
    lines = ctx.lines
    lines.append("# Projections: precomputed weights, delays, and coupling helpers")
    if any(p["kind"] == "inter" and p["src"]["K"] > 1 for p in ctx.projs):
        lines += ["", _GATHER_CROSS_DT_CODE]
    if any(p["delay_interp"] != "nearest" and p["L"] is not None for p in ctx.projs):
        lines += ["", _GATHER_SUBSTEP_CODE]
    for p in ctx.projs:
        lines.extend(_emit_single_projection(p, ctx))
    lines.append("")


def _emit_integrator_fns(ctx: SimpleNamespace) -> None:
    if ctx.per_stage:
        return
    lines = ctx.lines
    used_integs = {s["integrator"] for s in ctx.subs}
    has_state_stim = any(s["state_stimuli"] for s in ctx.subs)
    sd_arg = _SD_PARAM if has_state_stim else ""
    sd_dt = _DT_SD_TERM if has_state_stim else ""
    if "rk4" in used_integs:
        lines.extend([
            f"def rk4(f, x, c, dt, nz=0.0, clip=None{sd_arg}):",
            "    clip = clip or (lambda v: v)",
            "    k1 = f(x, *c)",
            "    k2 = f(clip(x + 0.5 * dt * k1), *c)",
            "    k3 = f(clip(x + 0.5 * dt * k2), *c)",
            "    k4 = f(clip(x + dt * k3), *c)",
            f"    return clip(x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4){sd_dt})",
            "",
        ])
    if "identity" in used_integs:
        sd_id = " + sd" if has_state_stim else ""
        lines.extend([
            f"def identity(f, x, c, dt, nz=0.0, clip=None{sd_arg}):",
            f"    y = f(x, *c){sd_id}",
            _RETURN_CLIPPED_Y,
            "",
        ])
    if "euler" in used_integs:
        lines.extend([
            f"def euler(f, x, c, dt, nz=0.0, clip=None{sd_arg}):",
            f"    y = x + dt * f(x, *c){sd_dt} + nz",
            _RETURN_CLIPPED_Y,
            "",
        ])
    if "heun" in used_integs:
        lines.extend([
            f"def heun(f, x, c, dt, nz=0.0, clip=None{sd_arg}):",
            "    k1 = f(x, *c)",
            f"    x1 = x + dt * k1{sd_dt} + nz",
            "    if clip is not None: x1 = clip(x1)",
            f"    y = x + 0.5 * dt * (k1 + f(x1, *c)){sd_dt} + nz",
            _RETURN_CLIPPED_Y,
            "",
        ])


def _compute_obs_layout(subs: List[Dict[str, Any]], net: Dict[str, Any]) -> Tuple[int, int, str]:
    if net["merged"]:
        n_voi_out = len(subs[0]["voi"])
        n_nodes_out = max(ix for s in subs for ix in s["node_indices"]) + 1
        return n_voi_out, n_nodes_out, f"merged by node_indices -> ({n_voi_out}, {n_nodes_out})"
    if net["all_same_voi"]:
        n_voi_out = len(subs[0]["voi"])
        n_nodes_out = sum(s["n"] for s in subs)
        return n_voi_out, n_nodes_out, f"concatenated along nodes -> ({n_voi_out}, {n_nodes_out})"
    n_voi_out = sum(len(s["voi"]) for s in subs)
    n_nodes_out = sum(s["n"] for s in subs)
    return n_voi_out, n_nodes_out, f"heterogeneous VOIs (block-diagonal) -> ({n_voi_out}, {n_nodes_out})"


def _emit_observe_fn(ctx: SimpleNamespace, n_voi_out: int, n_nodes_out: int, layout_desc: str) -> None:
    subs, net, mm, lines = ctx.subs, ctx.net, ctx.mm, ctx.lines
    if not any(m["kind"] not in _AFF_MON_KINDS for m in ctx.mons):
        return
    s_args = ", ".join(s["name"] for s in subs)
    lines.append(f"def observe({s_args}):  # {layout_desc}")

    def _obs_s(s: Dict[str, Any]) -> str:
        if not mm or net["preserve_modes_in_obs"]:
            return f"{s['name']}[{s['voi_indices']}]"
        return f"{s['name']}[{s['voi_indices']}].sum(axis=-1)"

    if net["merged"]:
        lines.append(f"    y = np.zeros(({n_voi_out}, {n_nodes_out}))")
        lines.extend(f"    y[:, {s['node_indices']}] = {_obs_s(s)}" for s in subs)
        lines.append(_RETURN_Y)
    elif net["all_same_voi"]:
        if len(subs) == 1:
            lines.append(f"    return {_obs_s(subs[0])}")
        else:
            lines.append(f"    return np.concatenate([{', '.join(_obs_s(s) for s in subs)}], axis=1)")
    else:
        lines.append(f"    y = np.zeros(({n_voi_out}, {n_nodes_out}))")
        r0 = c0 = 0
        for s in subs:
            nv, nn = len(s["voi"]), s["n"]
            lines.append(f"    y[{r0}:{r0 + nv}, {c0}:{c0 + nn}] = {_obs_s(s)}")
            r0 += nv
            c0 += nn
        lines.append(_RETURN_Y)
    lines.append("")


def _emit_observe_coupling_fn(ctx: SimpleNamespace) -> None:
    subs, net, mm, lines = ctx.subs, ctx.net, ctx.mm, ctx.lines
    if not any(m["kind"] in _AFF_MON_KINDS for m in ctx.mons):
        return
    c_args = ", ".join(f"c_{s['name']}" for s in subs)
    cvar_counts = {len(s["cvar"]) for s in subs}
    all_same_modes = len({s["n_modes"] for s in subs}) == 1
    lines.append(f"def observe_coupling({c_args}):")
    if len(subs) == 1:
        lines.extend([f"    return c_{subs[0]['name']}", ""])
        return
    if net["merged"] and len(cvar_counts) == 1:
        nv_c = len(subs[0]["cvar"])
        nn_c = max(ix for s in subs for ix in s["node_indices"]) + 1
        tail = f", {max(s['n_modes'] for s in subs)}" if mm else ""
        lines.append(f"    y = np.zeros(({nv_c}, {nn_c}{tail}))")
        for s in subs:
            m_sl = f", :{s['n_modes']}" if (mm and not all_same_modes) else ""
            lines.append(f"    y[:, {s['node_indices']}{m_sl}] = c_{s['name']}")
        lines.extend([_RETURN_Y, ""])
        return
    if len(cvar_counts) == 1 and (not mm or all_same_modes):
        lines.extend([f"    return np.concatenate([{c_args}], axis=1)", ""])
        return
    _emit_observe_coupling_padded(ctx, cvar_counts, all_same_modes)


def _emit_observe_coupling_padded(
    ctx: SimpleNamespace, cvar_counts: set, all_same_modes: bool
) -> None:
    subs, mm, lines = ctx.subs, ctx.mm, ctx.lines
    if len(cvar_counts) == 1:
        nv_c = len(subs[0]["cvar"])
        nn_c = sum(s["n"] for s in subs)
        tail = f", {max(s['n_modes'] for s in subs)}"
        lines.append(f"    y = np.zeros(({nv_c}, {nn_c}{tail}))")
        c0 = 0
        for s in subs:
            nn = s["n"]
            lines.append(f"    y[:, {c0}:{c0 + nn}, :{s['n_modes']}] = c_{s['name']}")
            c0 += nn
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
    lines.extend([_RETURN_Y, ""])


def _format_bw_step_fn(bw_fn: str, bp: Dict[str, float]) -> str:
    return textwrap.dedent(f"""\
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
            return st, bold_acc""")


def _emit_single_monitor_helper(
    m: Dict[str, Any], bw_fns: Dict[Tuple[Tuple[str, float], ...], str], ctx: SimpleNamespace
) -> None:
    lines, _data_expr = ctx.lines, ctx._data_expr
    pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
    kind = m["kind"]
    if kind == "SpatialAverage":
        lines.append(f"SM_{pfx} = {_data_expr(f'SM_{pfx}', m['spatial_mean'])}")
    elif kind in _PROJ_MON_KINDS:
        lines.append(f"GAIN_{pfx} = {_data_expr(f'GAIN_{pfx}', m['gain'])}")
        if m["ref_vec"] is not None:
            lines.append(f"REF_{pfx} = {_fmt_array(m['ref_vec'])}")
    elif kind == "Bold":
        p_lines = _pack_param_lines([(k, np.array([v]), False) for k, v in m["hrf_params"].items()])
        lines.extend(["", f"def hrf_{pfx}(t):  # {m['hrf_name']}, t in seconds", *p_lines, f"    return {m['hrf_expr']}"])
    elif kind == "BalloonWindkessel":
        bp = m["bw_params"]
        bw_key = tuple(sorted(bp.items()))
        is_new_bw = bw_key not in bw_fns
        if is_new_bw:
            bw_fns[bw_key] = "bw_step_10ms" if not bw_fns else f"bw_step_10ms_{len(bw_fns) + 1}"
        m["bw_fn"] = bw_fns[bw_key]
        if is_new_bw:
            lines.extend(["", _format_bw_step_fn(bw_fns[bw_key], bp)])


def _emit_monitor_helpers(ctx: SimpleNamespace) -> None:
    bw_fns: Dict[Tuple[Tuple[str, float], ...], str] = {}
    for m in ctx.all_mons:
        _emit_single_monitor_helper(m, bw_fns, ctx)


def _emit_integrators_and_observers(ctx: SimpleNamespace) -> None:
    """Integrator steps, observation layout and monitor-specific helpers."""
    _emit_integrator_fns(ctx)
    n_voi_out, n_nodes_out = 0, 0
    if ctx.mons:
        n_voi_out, n_nodes_out, layout_desc = _compute_obs_layout(ctx.subs, ctx.net)
        _emit_observe_fn(ctx, n_voi_out, n_nodes_out, layout_desc)
        _emit_observe_coupling_fn(ctx)
    _emit_monitor_helpers(ctx)
    ctx.n_nodes_out, ctx.n_voi_out = n_nodes_out, n_voi_out


def _emit_history_ring_init(
    s: Dict[str, Any],
    sub_projs: List[Dict[str, Any]],
    src_roi_flag: bool,
    ctx: SimpleNamespace,
    n_loc: str,
    cast_s: str,
) -> None:
    sn, lines, mm, net = s["name"], ctx.lines, ctx.mm, ctx.net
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
        lines.append(f"    _ph = {ctx._data_expr('PREHISTORY', ph_arr)}")
        lines.extend(
            f"    {h_var}[{sv}][pad - {ph.shape[0]}:pad] = _ph[:, {ci}]"
            for ci, sv in enumerate(s["cvar"])
            if sv in used_svs
        )


def _emit_subnet_history_setup(s: Dict[str, Any], ctx: SimpleNamespace, n_loc: str, cast_s: str) -> None:
    sn = s["name"]
    for src_roi_flag in (False, True):
        sub_projs = [p for p in ctx.projs if p["src"]["name"] == sn and bool(p["src_roi"]) is src_roi_flag]
        if sub_projs:
            _emit_history_ring_init(s, sub_projs, src_roi_flag, ctx, n_loc, cast_s)


def _emit_colored_noise_eta(s: Dict[str, Any], nz: Dict[str, Any], ctx: SimpleNamespace) -> None:
    sn, lines, mm = s["name"], ctx.lines, ctx.mm
    lines.append(
        f"    E_{sn} = exp(-{s['dt']!r} / {nz['ntau']!r}); "
        f"s1e2_{sn} = sqrt(max(0.0, 1.0 - E_{sn}**2)); "
        f"dsl_{sn} = {s['dt']!r} * sqrt(1.0 / {nz['ntau']!r})"
    )
    if nz.get("mt_state") is not None and nz["init_eta"] is not None:
        eta_arr = nz["init_eta"] if mm else nz["init_eta"][..., 0]
        lines.append(f"    eta_{sn} = {ctx._data_expr('ETA_' + sn, eta_arr)}.copy()")
    elif nz["rng_mode"] == "numpy":
        lines.append(f"    eta_{sn} = rng_{sn}.normal(size={sn}.shape)")
    elif nz["init_eta"] is not None:
        lines.append(f"    eta_{sn} = np.random.RandomState({nz['seed']}).normal(size={sn}.shape)")
    else:
        lines.append(f"    eta_{sn} = philox_normal({nz['seed']}, {s['idx']}, (1 << 64) - 1, {sn}.size).reshape({sn}.shape)")


def _emit_subnet_noise_setup(s: Dict[str, Any], ctx: SimpleNamespace) -> None:
    nz = s["noise"]
    if nz is None:
        return
    sn, lines, mm = s["name"], ctx.lines, ctx.mm
    if nz["nsig_scalar"] is not None:
        lines.append(f"    nsig_{sn} = {nz['nsig_scalar']!r}")
    else:
        arr = nz["nsig_full"] if mm else nz["nsig_full"][..., 0]
        lines.append(f"    nsig_{sn} = {ctx._data_expr('nsig_' + sn, arr)}")
    if nz["rng_mode"] == "numpy":
        lines.append(f"    rng_{sn} = np.random.RandomState({nz['seed']})")
        if nz.get("mt_state") is not None:
            st = nz["mt_state"]
            key_e = ctx._data_expr(f"MT_KEY_{sn}", np.asarray(st[1], dtype=np.uint32))
            lines.append(f"    rng_{sn}.set_state(('MT19937', {key_e}, {int(st[2])}, {int(st[3])}, {float(st[4])!r}))  # post-configure MT19937 state")
    if nz["ntau"] > 0.0:
        _emit_colored_noise_eta(s, nz, ctx)


def _compute_aff_accum_shape(m: Dict[str, Any], ctx: SimpleNamespace) -> Tuple[int, ...]:
    subs, mm, net = ctx.subs, ctx.mm, ctx.net
    if m["scope"] == "local":
        s_loc = subs[m["subnet_idx"]]
        return (len(s_loc["cvar"]), s_loc["n"], s_loc["n_modes"]) if mm else (len(s_loc["cvar"]), s_loc["n"])
    c_nv = len(subs[0]["cvar"]) if len({len(s["cvar"]) for s in subs}) == 1 else sum(len(s["cvar"]) for s in subs)
    c_nn = (max(ix for s in subs for ix in s["node_indices"]) + 1) if net["merged"] else sum(s["n"] for s in subs)
    return (c_nv, c_nn, max(s["n_modes"] for s in subs)) if mm else (c_nv, c_nn)


def _resolve_monitor_obs_dims(m: Dict[str, Any], ctx: SimpleNamespace) -> Tuple[int, int, Tuple[int, ...]]:
    subs, mm, net = ctx.subs, ctx.mm, ctx.net
    if m["scope"] == "local":
        s_loc = subs[m["subnet_idx"]]
        nv_m, nn_m, nm_tail = len(s_loc["voi"]), s_loc["n"], ()
    else:
        nv_m, nn_m = ctx.n_voi_out, ctx.n_nodes_out
        nm_tail = (subs[0]["n_modes"],) if (mm and net["preserve_modes_in_obs"]) else ()
    nv_eff = len(m["voi_sel"]) if m.get("voi_sel") is not None else nv_m
    return nv_eff, nn_m, nm_tail


def _emit_monitor_accum_setup(m: Dict[str, Any], ctx: SimpleNamespace) -> None:
    subs, net, lines = ctx.subs, ctx.net, ctx.lines
    pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
    k = m["kind"]
    nv_eff, nn_m, nm_tail = _resolve_monitor_obs_dims(m, ctx)
    obs_sh = (nv_eff, nn_m) + nm_tail
    lines.append(f"    {pfx}_t, {pfx}_y = [], []")
    if k == "TemporalAverage":
        lines.append(f"    {pfx}_acc = np.zeros({obs_sh})")
    elif k == "GlobalAverage" and not m.get("point_sample"):
        g_cols = 1 if (m["scope"] == "local" or net["merged"] or len(subs) == 1) else len(subs)
        lines.append(f"    {pfx}_acc = np.zeros({(nv_eff, g_cols) + nm_tail})")
    elif k == "SpatialAverage" and not m.get("point_sample"):
        lines.append(f"    {pfx}_acc = np.zeros({(nv_eff, m['spatial_mean'].shape[0]) + nm_tail})")
    elif k in _PROJ_MON_KINDS:
        lines.append(f"    {pfx}_acc = np.zeros(({nv_eff}, {m['gain'].shape[0]}))")
    elif k == "AfferentCouplingTemporalAverage":
        lines.append(f"    {pfx}_acc = np.zeros({_compute_aff_accum_shape(m, ctx)})")
    elif k == "Bold":
        lines.extend([
            f"    {pfx}_hrf = hrf_{pfx}(np.arange({m['N']}) * {m['step_s']!r})",
            f"    {pfx}_win = np.zeros({obs_sh})",
            f"    {pfx}_stk = np.zeros({(m['N'],) + obs_sh})",
        ])
    elif k == "BalloonWindkessel":
        lines.extend([
            f"    {pfx}_drv = np.zeros({nn_m})",
            f"    {pfx}_bw = np.array([np.zeros({nn_m}), np.ones({nn_m}), np.ones({nn_m}), np.ones({nn_m})])",
            f"    {pfx}_bacc, {pfx}_w10 = np.zeros({nn_m}), 0",
        ])


def _emit_simulate_setup(ctx: SimpleNamespace) -> None:
    """Start of ``simulate()``: state, history rings, RNG and monitor accumulators."""
    lines, net = ctx.lines, ctx.net
    max_delay = max([int(p["D_used"].max()) for p in ctx.projs] + [0])
    if net["classic_prehistory"] is not None:
        max_delay = max(max_delay, net["classic_prehistory"].shape[0])
    lines += [
        "",
        f"DT0, N_STEPS, MAX_DELAY = {ctx.dt0!r}, {ctx.n_steps_res}, {max_delay}",
        "",
        "def simulate(initial_state, n_steps=N_STEPS):",
        '    """Run simulation in float64; returns (trajectories_dict, [(times, data), ...])."""',
        "    pad = MAX_DELAY + 3",
    ]
    if ctx.legacy_python_quirks:
        lines.append("    h_dtype = np.float32 if LEGACY_FLOAT32_HISTORY else np.float64")
    cast_s = ".astype(h_dtype)" if ctx.legacy_python_quirks else ""

    for s in ctx.subs:
        sn = s["name"]
        shape = f"({len(s['svars'])}, {s['n']}, {s['n_modes']})" if ctx.mm else f"({len(s['svars'])}, {s['n']})"
        lines.extend([
            f"    {sn} = np.array(initial_state[{s['orig_name']!r}], dtype=float).reshape({shape})",
            f"    traj_{sn} = np.empty((n_steps,) + {sn}.shape)",
        ])
        n_loc = f"(n_steps // {s['K']}) + 1" if s["K"] > 1 else "n_steps"
        _emit_subnet_history_setup(s, ctx, n_loc, cast_s)
        _emit_subnet_noise_setup(s, ctx)

    if ctx.all_mons:
        lines += ["", "    # Monitor accumulators"]
    for m in ctx.all_mons:
        _emit_monitor_accum_setup(m, ctx)
    ctx.cast_s = cast_s


def _format_proj_call(p: Dict[str, Any], sn: str, stage2: bool, step_expr: str, per_stage: bool) -> str:
    h_var = f"H_roi_{p['src']['name']}" if p["src_roi"] else f"H_{p['src']['name']}"
    a_s = [h_var, step_expr]
    if p["cfun"].get("needs_xi"):
        a_s.append(f"xi_{sn}" if stage2 else sn)
    if per_stage:
        if stage2:
            src_xi = (
                f"pool_to_rois(xi_{p['src']['name']}, RM_{p['src']['name']}, {p['src']['n_rois']})"
                if p["src_roi"] else f"xi_{p['src']['name']}"
            )
            a_s += ["True", src_xi]
        else:
            a_s += ["False", "None"]
    a_s.append("pad")
    return f"proj_{p['tag']}({', '.join(a_s)})"


def _emit_coupling_block(
    ctx: SimpleNamespace, indent: str, *, stage2: bool = False, step_expr: str = "step", suffix: str = ""
) -> None:
    lines, mm = ctx.lines, ctx.mm
    for s in ctx.subs:
        sn = s["name"]
        c_shape = f"({len(s['cvar'])}, {s['n']}, {s['n_modes']})" if mm else f"({len(s['cvar'])}, {s['n']})"
        in_projs = [p for p in ctx.projs if p["tgt"]["name"] == sn]
        terms = [_format_proj_call(p, sn, stage2, step_expr, ctx.per_stage) for p in in_projs]
        lines.append(f"{indent}c_{sn}{suffix} = " + (" + ".join(terms) if terms else f"np.zeros({c_shape})"))
        if not suffix:
            for st in s["stimuli"]:
                st_val = f"{st['fn']}(step * DT0)" + ("[:, None]" if mm else "")
                lines.extend(f"{indent}c_{sn}[{slot}] += {st_val}" for slot in st["target_slots"])


def _emit_noise_and_sd(ctx: SimpleNamespace, s: Dict[str, Any], ind: str, loc_step: str) -> Tuple[str, str]:
    lines, mm = ctx.lines, ctx.mm
    sn, nz = s["name"], s["noise"]
    nz_var = "0.0"
    if nz is not None:
        z_expr = (
            f"rng_{sn}.normal(size={sn}.shape)"
            if nz["rng_mode"] == "numpy"
            else f"philox_normal({nz['seed']}, {s['idx']}, {loc_step}, {sn}.size).reshape({sn}.shape)"
        )
        if nz["ntau"] > 0.0:
            lines.extend([
                f"{ind}eta_{sn} = E_{sn} * eta_{sn} + s1e2_{sn} * {z_expr}",
                f"{ind}dw_{sn} = dsl_{sn} * eta_{sn}",
            ])
        else:
            lines.append(f"{ind}dw_{sn} = sqrt({s['dt']!r}) * {z_expr}")
        gfun_t = f" * {sn}_gfun({sn})" if nz["kind"] == "multiplicative" else ""
        lines.append(f"{ind}nz_{sn} = sqrt(2.0 * nsig_{sn}){gfun_t} * dw_{sn}")
        nz_var = f"nz_{sn}"
    sd_var = "0.0"
    if s["state_stimuli"]:
        lines.append(f"{ind}sd_{sn} = np.zeros_like({sn})")
        for st in s["state_stimuli"]:
            val_e = f"{st['fn']}((step - 1) * DT0)" + ("[:, None]" if mm else "")
            lines.extend(f"{ind}sd_{sn}[{sv_i}] += {val_e}" for sv_i in st["stvars"])
        sd_var = f"sd_{sn}"
    return nz_var, sd_var


def _emit_history_push(ctx: SimpleNamespace, s: Dict[str, Any], ind: str, loc_step: str) -> None:
    sn, lines, cast_s = s["name"], ctx.lines, ctx.cast_s
    for src_roi_flag in (False, True):
        sub_projs = [p for p in ctx.projs if p["src"]["name"] == sn and bool(p["src_roi"]) is src_roi_flag]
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


def _format_integrator_call(s: Dict[str, Any], nz_var: str, sd_var: str) -> str:
    sn = s["name"]
    kw_args = []
    if nz_var != "0.0":
        kw_args.append(nz_var)
    if s["bounds"] or s["clamps"]:
        kw_args.append(f"clip={sn}_clip" if nz_var == "0.0" else f"{sn}_clip")
    if sd_var != "0.0":
        kw_args.append(f"sd={sd_var}")
    extra = (", " + ", ".join(kw_args)) if kw_args else ""
    return f"{sn} = {s['integrator']}({sn}_dfun, {sn}, c_{sn}, {s['dt']!r}{extra})"


def _emit_single_stage_step(ctx: SimpleNamespace) -> None:
    lines = ctx.lines
    _emit_coupling_block(ctx, "        ", stage2=False)
    lines.append("")
    for s in ctx.subs:
        sn = s["name"]
        if s["K"] > 1:
            lines.append(f"        if step % {s['K']} == 0:")
            ind, loc_step = "            ", f"step // {s['K']}"
        else:
            ind, loc_step = "        ", "step"
        nz_var, sd_var = _emit_noise_and_sd(ctx, s, ind, loc_step)
        lines.append(f"{ind}{_format_integrator_call(s, nz_var, sd_var)}")
        _emit_history_push(ctx, s, ind, loc_step)
        if s["K"] > 1 and s["noise"] is not None and s["noise"]["rng_mode"] == "numpy":
            lines.extend(["        elif LEGACY_OFFTICK_MT_DISCARD:", f"            rng_{sn}.normal(size={sn}.shape)"])
        lines.append(f"        traj_{sn}[step - 1] = {sn}")


def _emit_per_stage_predictor(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    sn, lines = s["name"], ctx.lines
    nz_var, sd_var = _emit_noise_and_sd(ctx, s, "        ", "step")
    sd_t = f" + {s['dt']!r} * {sd_var}" if sd_var != "0.0" else ""
    nz_t = f" + {nz_var}" if nz_var != "0.0" else ""
    lines.extend([
        f"        k1_{sn} = {sn}_dfun({sn}, *c_{sn})",
        f"        xi_{sn} = {sn} + {s['dt']!r} * k1_{sn}{sd_t}{nz_t}",
    ])
    if s["bounds"] or s["clamps"]:
        lines.append(f"        xi_{sn} = {sn}_clip(xi_{sn})")


def _emit_per_stage_corrector(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    sn, lines = s["name"], ctx.lines
    if s["integrator"] == "heun":
        sd_t = f" + {s['dt']!r} * sd_{sn}" if s["state_stimuli"] else ""
        nz_t = f" + nz_{sn}" if s["noise"] is not None else ""
        lines.append(f"        {sn} = {sn} + {0.5 * s['dt']!r} * (k1_{sn} + {sn}_dfun(xi_{sn}, *c_{sn})){sd_t}{nz_t}")
        if s["bounds"] or s["clamps"]:
            lines.append(f"        {sn} = {sn}_clip({sn})")
    else:
        lines.append(f"        {sn} = xi_{sn}")
    _emit_history_push(ctx, s, "        ", "step")
    lines.append(f"        traj_{sn}[step - 1] = {sn}")


def _emit_per_stage_step(ctx: SimpleNamespace) -> None:
    # PerStage two-barrier Heun: Stage 1 computes all predictors before any Stage 2 read
    _emit_coupling_block(ctx, "        ", stage2=False)
    for s in ctx.subs:
        _emit_per_stage_predictor(ctx, s)
    ctx.lines.append("")
    _emit_coupling_block(ctx, "        ", stage2=True)
    for s in ctx.subs:
        _emit_per_stage_corrector(ctx, s)


def _emit_global_monitors_step(ctx: SimpleNamespace, need_post_aff: bool) -> None:
    if not ctx.mons:
        return
    lines = ctx.lines
    lines.append("")
    if any(m["kind"] not in _AFF_MON_KINDS for m in ctx.mons):
        lines.append(f"        obs = observe({', '.join(s['name'] for s in ctx.subs)})")
    if any(m["kind"] in _AFF_MON_KINDS for m in ctx.mons):
        sfx = "_post" if need_post_aff else ""
        c_names = ", ".join(f"c_{s['name']}{sfx}" for s in ctx.subs)
        lines.append(f"        c_obs = observe_coupling({c_names})")
    for m in ctx.mons:
        m["step_var"] = "step"
        lines.extend(_emit_monitor_loop_lines(m, f"m{m['idx']}", "obs", "c_obs", "DT0", ctx.subs, ctx.net, "        "))


def _emit_local_monitors_step(ctx: SimpleNamespace) -> None:
    if not ctx.local_mons:
        return
    lines = ctx.lines
    lines.append("")
    for s in ctx.subs:
        if not s["local_monitors"]:
            continue
        sn = s["name"]
        if s["K"] > 1:
            lines.append(f"        if step % {s['K']} == 0:")
            ind, lstep = "            ", f"(step // {s['K']})"
        else:
            ind, lstep = "        ", "step"
        if any(lm["kind"] not in _AFF_MON_KINDS for lm in s["local_monitors"]):
            obs_loc = f"{sn}[{s['voi_indices']}].sum(axis=-1)" if ctx.mm else f"{sn}[{s['voi_indices']}]"
            lines.append(f"{ind}lobs_{sn} = {obs_loc}")
        for lm in s["local_monitors"]:
            lm["step_var"] = lstep
            lines.extend(
                _emit_monitor_loop_lines(lm, f"lm{lm['idx']}", f"lobs_{sn}", f"c_{sn}", repr(s["dt"]), ctx.subs, ctx.net, ind)
            )


def _emit_step_loop(ctx: SimpleNamespace) -> None:
    """The time loop: coupling, noise/stimulus, integration, history and monitors."""
    lines = ctx.lines
    lines += ["", "    for step in range(1, n_steps + 1):"]
    if ctx.per_stage:
        _emit_per_stage_step(ctx)
    else:
        _emit_single_stage_step(ctx)

    # Post-step coupling for classic AfferentCoupling* monitors
    need_post_aff = any(m.get("post_step") for m in ctx.mons)
    if need_post_aff:
        lines.append("")
        _emit_coupling_block(ctx, "        ", stage2=False, step_expr="step + 1", suffix="_post")

    _emit_global_monitors_step(ctx, need_post_aff)
    _emit_local_monitors_step(ctx)

    traj_dict = ", ".join(f"{s['orig_name']!r}: traj_{s['name']}" for s in ctx.subs)
    outs_list = ", ".join(f"(np.array(m{m['idx']}_t), np.array(m{m['idx']}_y))" for m in ctx.mons)
    if ctx.local_mons:
        loc_list = ", ".join(f"(np.array(lm{m['idx']}_t), np.array(lm{m['idx']}_y))" for m in ctx.local_mons)
        lines += [f"    return {{{traj_dict}}}, [{outs_list}], [{loc_list}]", ""]
    else:
        lines += [f"    return {{{traj_dict}}}, [{outs_list}]", ""]


def _emit_main_block(ctx: SimpleNamespace) -> None:
    if not ctx.include_main:
        return
    lines = ctx.lines
    if ctx.initial_conditions is not None:
        lines.append("INITIAL_STATE = {")
        for s, ic in zip(ctx.subs, ctx.initial_conditions):
            arr = np.asarray(ic, dtype=float)
            if not ctx.mm and arr.ndim == 3 and arr.shape[-1] == 1:
                arr = arr[..., 0]
            lines.append(f"    {s['orig_name']!r}: {ctx._data_expr('IC_' + s['name'], arr)},")
        lines.append("}")
    lines += [
        "",
        "if __name__ == '__main__':",
        "    import sys",
        "    out_path = sys.argv[1] if len(sys.argv) > 1 else 'results.npz'",
        ("    trajs, outs, local_outs = simulate(INITIAL_STATE)" if ctx.local_mons else "    trajs, outs = simulate(INITIAL_STATE)"),
        "    saved = {f'traj_{k}': v for k, v in trajs.items()}",
        "    for i, (t, y) in enumerate(outs):",
        "        saved[f'monitor{i}_times'], saved[f'monitor{i}_data'] = t, y",
        "        print(f'monitor{i}: {y.shape}, t={t[0]:.3g}..{t[-1]:.3g}' if len(t) else f'monitor{i}: empty')",
    ]
    if ctx.local_mons:
        lines += [
            "    for i, (t, y) in enumerate(local_outs):",
            "        saved[f'local{i}_times'], saved[f'local{i}_data'] = t, y",
        ]
    lines.append("    np.savez(out_path, **saved)")


def _attach_sidecar_loader(
    ctx: SimpleNamespace,
) -> Tuple[Optional[Path], Optional[str], Optional[str]]:
    if not ctx.sidecar:
        return None, None, None
    if ctx.sidecar_path is not None:
        sc_p: Optional[Path] = Path(ctx.sidecar_path)
        sc_lit = repr(sc_p.name)
        sidecar_name: Optional[str] = sc_p.name
        placeholder_used: Optional[str] = None
    else:
        sc_p = None
        sc_lit = ctx.sidecar_placeholder
        sidecar_name = None
        placeholder_used = ctx.sidecar_placeholder
    loader_lines = [
        "",
        "from pathlib import Path",
        f"with np.load(Path(__file__).with_name({sc_lit})) as _z:",
        "    _DATA = {k: _z[k] for k in _z.files}",
    ]
    idx = ctx.sidecar_insert_idx
    ctx.lines[idx:idx] = loader_lines
    return sc_p, placeholder_used, sidecar_name


def _emit_finish(ctx: SimpleNamespace) -> GeneratedScript:
    """``__main__`` block, sidecar loader, final text assembly and validation."""
    _emit_main_block(ctx)
    sc_p, placeholder_used, sidecar_name = _attach_sidecar_loader(ctx)
    text = "\n".join(ctx.lines) + "\n"
    _check_script_names(text.replace(ctx.sidecar_placeholder, "'x'"))
    if ctx.sidecar and sc_p is not None:
        sc_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sc_p, **ctx.sidecar)
    return GeneratedScript(
        text,
        sidecar_data=ctx.sidecar,
        sidecar_placeholder=placeholder_used,
        sidecar_name=sidecar_name,
        default_name=("classic_sim_ref.py" if ctx.net["is_classic"] else "mosaic_sim_ref.py"),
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
