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

"""Standalone MATLAB/Octave float64 code generator (``emit``, ``write``)."""

from __future__ import annotations

import dataclasses
import datetime
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ..numpy_ref._codegen_shared import derive_model_stem
from ..numpy_ref.lowering import (
    _ensure_configured,
    _resolve_ics_for_sim,
    lower_simulator,
)
from ._exprs import (
    fmt_matlab_indices_1based,
    fmt_matlab_mat,
    fmt_matlab_num,
    fmt_matlab_scalar_or_col,
    py_expr_to_matlab,
    sanitize_matlab_ident,
    validate_matlab_filename_ident,
)
from ._helpers import (
    _GATHER_CROSS_DT_CODE,
    _GATHER_DELAY_CODE,
    _GATHER_PER_STAGE_CODE,
    _GATHER_SUBSTEP_CODE,
    _MT_PRNG_CODE,
    _NN_ACTIVATIONS_MATLAB,
    _PHILOX_CODE,
    _POOL_CODE,
    _TVB_WHERE_CODE,
    bw_step_template,
)
from .script import GeneratedMatlabScript


def _default_func_name(net: Dict[str, Any]) -> str:
    """Derive a concise MATLAB-valid function stem reflecting network model structure."""
    cand = derive_model_stem(net, prefix="", suffix="sim", max_len=48)
    stem = sanitize_matlab_ident(cand[:48], set())
    if len(stem) > 48:
        stem = stem[:48].rstrip("_") or "tvb_sim"
    validate_matlab_filename_ident(stem)
    return stem


def _shape_spatial_matlab(val: np.ndarray, n_nodes: int, n_modes: int, mm: bool) -> np.ndarray:
    """Shape a non-uniform parameter array into MATLAB ``(n_nodes[, n_modes])`` layout."""
    a = np.asarray(val, dtype=np.float64)
    if not mm:
        return a.reshape(n_nodes, 1) if a.size == n_nodes else a.reshape(-1, 1)
    if a.shape == (n_nodes, n_modes) or (n_modes > 1 and a.size == n_nodes * n_modes):
        return a.reshape(n_nodes, n_modes)
    if a.shape == (1, n_modes):
        return a
    if a.size == n_nodes:
        return a.reshape(n_nodes, 1)
    if a.size == n_modes:
        return a.reshape(1, n_modes)
    return a.reshape(-1, 1)


def _pack_matlab_param_lines(
    params: List[Tuple[str, np.ndarray, bool]],
    data_expr: Any,
    sub_name: str,
    indent: str = "    ",
    *,
    n_nodes: Optional[int] = None,
    n_modes: int = 1,
    mm: bool = False,
) -> Tuple[List[str], Set[str]]:
    """Emit scalar parameter assignments and record non-scalar spatial parameter arrays."""
    scalars: List[Tuple[str, str]] = []
    spatial: List[Tuple[str, np.ndarray]] = []
    scalar_names: Set[str] = set()
    for k, v, _ in params:
        arr = np.asarray(v, dtype=np.float64)
        if arr.size == 1 or np.all(arr == arr.ravel()[0]):
            scalars.append((k, fmt_matlab_num(arr.ravel()[0])))
            scalar_names.add(k)
        else:
            shaped = (
                _shape_spatial_matlab(arr, n_nodes, n_modes, mm)
                if n_nodes is not None
                else arr.reshape(-1, 1)
            )
            spatial.append((k, shaped))
    lines: List[str] = []
    for i in range(0, len(scalars), 6):
        chunk = scalars[i : i + 6]
        lines.append(indent + " ".join(f"{k} = {val};" for k, val in chunk))
    for k, arr in spatial:
        lines.append(f"{indent}{k} = {data_expr(f'P_{sub_name}_{k}', arr)};")
    return lines, scalar_names


_END_INDENT = "    end"
_K1_STMT = "    k1 = f(x, c);"
_CLIP_Y_STMT = "    if ~isempty(clip), y = clip(y); end"
_IND8 = "        "
_IND12 = "            "
_AFF_MON_KINDS = ("AfferentCoupling", "AfferentCouplingTemporalAverage")
_PROJ_MON_KINDS = ("Projection", "EEG", "MEG", "iEEG")


def _format_subnet_header_line(s: Dict[str, Any], numpy_rng: bool) -> str:
    nz = s["noise"]
    if nz is not None:
        rng_label = nz["rng_mode"] if numpy_rng else "builtin"
        nt_lbl = f" ntau={nz['ntau']}" if nz["ntau"] > 0 else ""
        nz_d = f", {rng_label} {nz['kind']} nsig={nz['nsig_scalar']!r}{nt_lbl} seed={nz['seed']}"
    else:
        nz_d = ", deterministic"
    m_s = f" x {s['n_modes']}m" if s["n_modes"] > 1 else ""
    k_s = f" (K={s['K']})" if s["K"] > 1 else ""
    lc_s = ", local_coupling" if s["lc_mat"] is not None else ""
    changed = [f"{k}={fmt_matlab_scalar_or_col(v)}" for k, v, c in s["params"] if c]
    ch_s = f" changed=({', '.join(changed)})" if changed else ""
    return (
        f"%   {s['orig_name']}: {s['model']}, {s['n']} nodes{m_s}, "
        f"{s['integrator']} dt={s['dt']} ms{k_s}{lc_s}{nz_d}{ch_s}"
    )


def _emit_header_switches(ctx: SimpleNamespace) -> None:
    net, subs, all_mons = ctx.net, ctx.subs, ctx.all_mons
    has_bold = any(m["kind"] == "Bold" for m in all_mons)
    has_offtick_mt = (
        ctx.numpy_rng
        and net["any_multirate"]
        and net["rng_mode"] == "numpy"
        and any(s["K"] > 1 and s["noise"] is not None for s in subs)
    )
    ctx.has_offtick_mt = has_offtick_mt
    switches = []
    if has_bold:
        switches.append("    LEGACY_BOLD_HRF_SHIFT = true;   % TVB/C++ Bold.sample rolls HRF by 1 window")
    if has_offtick_mt:
        switches.append("    LEGACY_OFFTICK_MT_DISCARD = true;  % Advance MT19937 on slow-subnet off-ticks")
    if switches:
        ctx.lines += ["", "    % Explicit legacy switches (set false for textbook semantics)"] + switches


def _emit_header(ctx: SimpleNamespace) -> None:
    """Emit MATLAB ``function`` signature, compact % header summary, and legacy switches."""
    net, subs, projs, local_mons = ctx.net, ctx.subs, ctx.projs, ctx.local_mons
    all_mons = ctx.all_mons
    sim_kind = "classic Simulator" if net["is_classic"] else "mosaic Simulator"
    ret = "[trajs, outs, local_outs]" if local_mons else "[trajs, outs]"
    ctx.lines.append(f"function {ret} = {ctx.func_placeholder}(initial_state, out_mat)")
    ctx.lines += [
        f"% Standalone pure-MATLAB/Octave (float64) TVB reference ({sim_kind}).",
        f"% Generated {datetime.date.today().isoformat()} by tvb.simulator.backend.matlab_ref.",
        "%",
        "% Setup",
        "% -----",
    ]
    ctx.lines.extend(_format_subnet_header_line(s, ctx.numpy_rng) for s in subs)
    if projs:
        p_desc = [
            f"{p['src']['orig_name']}->{p['tgt']['orig_name']} "
            f"({p['kind']}, {p['cfun']['kind']}, max_delay={int(p['D_used'].max())})"
            for p in projs
        ]
        ctx.lines.append(f"%   projections: {'; '.join(p_desc)}")
    if any(s["stimuli"] or s["state_stimuli"] for s in subs):
        st_d = [
            f"{s['orig_name']}:{st['equation']}"
            for s in subs
            for st in s["stimuli"] + s["state_stimuli"]
        ]
        ctx.lines.append(f"%   stimuli: {', '.join(st_d)}")
    if all_mons:
        m_d = [f"{m['kind']}({m['scope']}, period={m['period']}ms)" for m in all_mons]
        ctx.lines.append(f"%   monitors: {', '.join(m_d)}")
    ctx.lines.append("%")

    _emit_header_switches(ctx)
    ctx.sidecar_insert_idx = len(ctx.lines)


def _format_ic_for_matlab(ic: np.ndarray, s: Dict[str, Any], mm: bool) -> np.ndarray:
    arr = np.asarray(ic, dtype=np.float64)
    n_sv, n_nd, n_m = len(s["svars"]), s["n"], s["n_modes"]
    if not mm:
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        return arr.reshape(n_sv, n_nd).T
    return np.transpose(arr.reshape(n_sv, n_nd, n_m), (1, 2, 0))


def _emit_nn_constants(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    lines, data_expr, sn, nn = ctx.lines, ctx._data_expr, s["name"], s["nn"]
    for i, (w_mat, b_vec) in enumerate(nn["layers"]):
        w_e = data_expr(f"NN_W{i}_{sn}", np.asarray(w_mat, dtype=np.float64))
        b_e = data_expr(f"NN_b{i}_{sn}", np.asarray(b_vec, dtype=np.float64).reshape(-1, 1))
        lines.append(f"    NN_W{i}_{sn} = {w_e}; NN_b{i}_{sn} = {b_e};")
    for key in ("in_mean", "in_inv_std", "out_scale", "out_bias"):
        if nn[key] is not None:
            e = data_expr(f"NN_{key}_{sn}", np.asarray(nn[key], dtype=np.float64).reshape(-1, 1))
            lines.append(f"    NN_{key.upper()}_{sn} = {e};")
    if nn["param_names"]:
        p_e = data_expr(f"NN_P_{sn}", np.asarray(nn["params"], dtype=np.float64))
        lines.append(f"    NN_P_{sn} = {p_e};")


def _emit_subnet_constants(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    lines, data_expr, sn = ctx.lines, ctx._data_expr, s["name"]
    if s["lc_mat"] is not None:
        lines.append(f"    LC_{sn} = {data_expr('LC_' + sn, s['lc_mat'])};")
    if s["region_mapping"] is not None:
        rm_1 = np.asarray(s["region_mapping"], dtype=np.float64).reshape(-1, 1) + 1.0
        lines.append(f"    RM_{sn} = {data_expr('RM_' + sn, rm_1)};")
    if s["is_combined"]:
        for dn, arr in s["derived_mats"]:
            lines.append(f"    M_{sn}_{dn} = {fmt_matlab_mat(arr, indent=8)};")
        for dn, arr in s["derived_vecs"]:
            lines.append(f"    M_{sn}_{dn} = {fmt_matlab_mat(arr.reshape(1, -1), indent=8)};")
    if s["nn"] is not None:
        _emit_nn_constants(ctx, s)


def _emit_projection_constants(ctx: SimpleNamespace, p: Dict[str, Any]) -> None:
    lines, data_expr, tag = ctx.lines, ctx._data_expr, p["tag"]
    lines.append(f"    W_{tag} = {data_expr('W_' + tag, p['W'])};")
    if p["L"] is not None:
        lines.append(f"    L_{tag} = {data_expr('L_' + tag, p['L'])};")
        if p["delay_interp"] == "nearest":
            ratios = p["L"] / float(p["cv"]) / float(p["src"]["dt"])
            d_matlab = np.where(
                p["W"] != 0,
                np.floor(np.abs(ratios) + 0.5) * np.sign(ratios),
                0,
            ).astype(int)
            mm_idx = np.argwhere(d_matlab != p["D_used"])
            lines.append(
                f"    D_{tag} = zeros(size(W_{tag})); nz_{tag} = W_{tag} ~= 0; "
                f"D_{tag}(nz_{tag}) = round(L_{tag}(nz_{tag}) / {fmt_matlab_num(p['cv'])} / {fmt_matlab_num(p['src']['dt'])});"
            )
            for i, j in mm_idx:
                lines.append(
                    f"    D_{tag}({int(i) + 1}, {int(j) + 1}) = {int(p['D_used'][i, j])};  % matches TVB round-half-to-even"
                )
    else:
        lines.append(f"    D_{tag} = zeros({p['W'].shape[0]}, {p['W'].shape[1]});")
    if not p["mm_trivial"]:
        lines.append(f"    MM_{tag} = {fmt_matlab_mat(p['mode_map'], indent=8)};")


def _emit_monitor_constants(ctx: SimpleNamespace, m: Dict[str, Any]) -> None:
    lines, data_expr = ctx.lines, ctx._data_expr
    pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
    if m["kind"] == "SpatialAverage":
        lines.append(f"    SM_{pfx} = {data_expr(f'SM_{pfx}', m['spatial_mean'])};")
    elif m["kind"] in _PROJ_MON_KINDS:
        lines.append(f"    GAIN_{pfx} = {data_expr(f'GAIN_{pfx}', m['gain'])};")
        if m["ref_vec"] is not None:
            lines.append(f"    REF_{pfx} = {fmt_matlab_mat(m['ref_vec'].reshape(-1, 1), indent=8)};")


def _emit_data_and_constants(ctx: SimpleNamespace) -> None:
    """Emit simulation scalars, connectivity, ROI maps, monitor matrices, and defaults."""
    lines, data_expr, net, subs, projs, all_mons, mm = (
        ctx.lines, ctx._data_expr, ctx.net, ctx.subs, ctx.projs, ctx.all_mons, ctx.mm
    )
    max_delay = max([int(p["D_used"].max()) for p in projs] + [0])
    if net["classic_prehistory"] is not None:
        max_delay = max(max_delay, net["classic_prehistory"].shape[0])

    lines += [
        "",
        "    % Constants & connectivity",
        f"    DT0 = {fmt_matlab_num(ctx.dt0)}; N_STEPS = {ctx.n_steps_res}; MAX_DELAY = {max_delay};",
    ]
    for s in subs:
        _emit_subnet_constants(ctx, s)
    for p in projs:
        _emit_projection_constants(ctx, p)
    for m in all_mons:
        _emit_monitor_constants(ctx, m)

    if ctx.include_main and ctx.initial_conditions is not None:
        ic_entries = [
            f"'{s['name']}', {data_expr('IC_' + s['name'], _format_ic_for_matlab(ic, s, mm))}"
            for s, ic in zip(subs, ctx.initial_conditions)
        ]
        lines += [
            "",
            "    if nargin < 1 || isempty(initial_state)",
            f"        initial_state = struct({', '.join(ic_entries)});",
            _END_INDENT,
        ]


def _emit_classic_prehistory(
    ctx: SimpleNamespace,
    s: Dict[str, Any],
    h_var: str,
    h_n: int,
    sv: int,
) -> None:
    ph = ctx.net["classic_prehistory"]
    if ph is None or s["name"] != "classic":
        return
    sn, n_m, mm, data_expr = s["name"], s["n_modes"], ctx.mm, ctx._data_expr
    ci = s["cvar"].index(sv)
    if mm:
        ph_arr = np.asarray(ph[:, ci, :, :], dtype=np.float64)
        ctx.lines.append(
            f"    {h_var}(pad - {ph_arr.shape[0] - 1}:pad, :, :) = "
            f"reshape({data_expr('PREHIST_' + sn + '_' + str(sv), ph_arr)}, {ph_arr.shape[0]}, {h_n}, {n_m});"
        )
    else:
        ph_mat = ph[..., 0] if ph.ndim == 4 else ph
        ctx.lines.append(
            f"    {h_var}(pad - {ph_mat.shape[0] - 1}:pad, :) = "
            f"{data_expr('PREHIST_' + sn + '_' + str(sv), ph_mat[:, ci])};"
        )


def _emit_history_ring_vars(
    ctx: SimpleNamespace,
    s: Dict[str, Any],
    h_pfx: str,
    h_n: int,
    init_src: str,
    n_loc: str,
    used_svs: List[int],
) -> None:
    lines, mm, n_m = ctx.lines, ctx.mm, s["n_modes"]
    for sv in used_svs:
        h_var = f"{h_pfx}_{sv + 1}"
        if mm:
            lines.append(
                f"    {h_var} = zeros(pad + {n_loc}, {h_n}, {n_m}); "
                f"{h_var}(1:pad, :, :) = repmat(reshape({init_src}(:, :, {sv + 1}), 1, {h_n}, {n_m}), [pad, 1, 1]);"
            )
        else:
            lines.append(
                f"    {h_var} = zeros(pad + {n_loc}, {h_n}); "
                f"{h_var}(1:pad, :) = repmat({init_src}(:, {sv + 1}).', pad, 1);"
            )
        _emit_classic_prehistory(ctx, s, h_var, h_n, sv)


def _emit_subnet_history_setup(ctx: SimpleNamespace, s: Dict[str, Any], n_loc: str) -> None:
    lines, projs = ctx.lines, ctx.projs
    sn, n_nd = s["name"], s["n"]
    for src_roi_flag in (False, True):
        sub_projs = [p for p in projs if p["src"]["name"] == sn and bool(p["src_roi"]) is src_roi_flag]
        if not sub_projs:
            continue
        h_pfx = f"H_roi_{sn}" if src_roi_flag else f"H_{sn}"
        h_n = s["n_rois"] if src_roi_flag else n_nd
        used_svs = sorted({sc for p in sub_projs for sc in p["src_cvars"]})
        if src_roi_flag:
            ctx.uses_pool = True
            init_src = f"roi0_{sn}"
            lines.append(f"    {init_src} = pool_to_rois({sn}, RM_{sn}, {s['n_rois']});")
        else:
            init_src = sn
        _emit_history_ring_vars(ctx, s, h_pfx, h_n, init_src, n_loc, used_svs)


def _emit_subnet_rng_setup(ctx: SimpleNamespace, s: Dict[str, Any], nz: Dict[str, Any]) -> None:
    lines, data_expr, sn = ctx.lines, ctx._data_expr, s["name"]
    if not ctx.numpy_rng:
        if not ctx.emitted_native_rng:
            ctx.emitted_native_rng = True
            lines.append(f"    rng({nz['seed']});  % builtin MATLAB/Octave PRNG")
        return
    if nz["rng_mode"] == "numpy":
        ctx.uses_mt = True
        lines.append(f"    rng_{sn} = mt_init({nz['seed']});")
        if nz.get("mt_state") is not None:
            st = nz["mt_state"]
            key_e = data_expr(f"MT_KEY_{sn}", np.asarray(st[1], dtype=np.uint32).reshape(-1, 1))
            lines.append(
                f"    rng_{sn}.mt = uint32({key_e}); rng_{sn}.pos = {int(st[2]) + 1}; "
                f"rng_{sn}.has_gauss = {'true' if int(st[3]) else 'false'}; "
                f"rng_{sn}.gauss = {fmt_matlab_num(st[4])};"
            )
    elif nz["rng_mode"] == "philox":
        ctx.uses_philox = True


def _emit_subnet_ou_setup(ctx: SimpleNamespace, s: Dict[str, Any], nz: Dict[str, Any], sh_args: str) -> None:
    lines, data_expr, mm, sn = ctx.lines, ctx._data_expr, ctx.mm, s["name"]
    lines.append(
        f"    E_{sn} = exp(-{fmt_matlab_num(s['dt'])} / {fmt_matlab_num(nz['ntau'])}); "
        f"s1e2_{sn} = sqrt(max(0.0, 1.0 - E_{sn}^2)); "
        f"dsl_{sn} = {fmt_matlab_num(s['dt'])} * sqrt(1.0 / {fmt_matlab_num(nz['ntau'])});"
    )
    if not ctx.numpy_rng:
        lines.append(f"    eta_{sn} = randn({sh_args});")
    elif nz.get("mt_state") is not None and nz["init_eta"] is not None:
        eta_arr = np.transpose(nz["init_eta"], (1, 2, 0)) if mm else nz["init_eta"][..., 0].T
        lines.append(f"    eta_{sn} = reshape({data_expr('ETA_' + sn, eta_arr)}, {sh_args});")
    elif nz["rng_mode"] == "numpy":
        lines.append(f"    [rng_{sn}, eta_{sn}] = mt_randn(rng_{sn}, {sh_args});")
    elif nz["init_eta"] is not None:
        ctx.uses_mt = True
        lines.append(f"    [~, eta_{sn}] = mt_randn(mt_init({nz['seed']}), {sh_args});")
    else:
        lines.append(
            f"    eta_{sn} = philox_normal({nz['seed']}, {s['idx']}, intmax('uint64'), {sh_args});"
        )


def _emit_subnet_noise_setup(ctx: SimpleNamespace, s: Dict[str, Any], sh_args: str) -> None:
    nz = s["noise"]
    if nz is None:
        return
    lines, data_expr, mm, sn = ctx.lines, ctx._data_expr, ctx.mm, s["name"]
    if nz["nsig_scalar"] is not None:
        lines.append(f"    nsig_{sn} = {fmt_matlab_num(nz['nsig_scalar'])};")
    else:
        nsig_mat = np.transpose(nz["nsig_full"], (1, 2, 0)) if mm else nz["nsig_full"][..., 0].T
        lines.append(f"    nsig_{sn} = reshape({data_expr('nsig_' + sn, nsig_mat)}, {sh_args});")
    _emit_subnet_rng_setup(ctx, s, nz)
    if nz["ntau"] > 0.0:
        _emit_subnet_ou_setup(ctx, s, nz, sh_args)


def _compute_obs_dims(ctx: SimpleNamespace) -> Tuple[int, int]:
    net, subs, mons = ctx.net, ctx.subs, ctx.mons
    if not mons:
        return 0, 0
    if net["merged"]:
        return len(subs[0]["voi"]), max(ix for s in subs for ix in s["node_indices"]) + 1
    if net["all_same_voi"]:
        return len(subs[0]["voi"]), sum(s["n"] for s in subs)
    return sum(len(s["voi"]) for s in subs), sum(s["n"] for s in subs)


def _emit_mon_buf_bw(lines: List[str], pfx: str, m: Dict[str, Any], nn_m: int, cad_k: int) -> None:
    bw_div = cad_k * m["bw_drive_steps"] * m["bw_bold_steps"]
    n_samp = "N_STEPS" if bw_div == 1 else f"floor(N_STEPS / {bw_div})"
    lines.extend([
        f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, 1, {nn_m}); {pfx}_k = 0;",
        f"    {pfx}_drv = zeros({nn_m}, 1); {pfx}_bw = [zeros({nn_m}, 1), ones({nn_m}, 3)]; "
        f"{pfx}_bacc = zeros({nn_m}, 1); {pfx}_w10 = 0;",
    ])
    m["y_dims"] = [1, nn_m]


def _emit_mon_buf_afferent(
    ctx: SimpleNamespace,
    pfx: str,
    m: Dict[str, Any],
    n_samp: str,
    c_dims: Tuple[int, int, int],
) -> None:
    lines, subs, mm = ctx.lines, ctx.subs, ctx.mm
    c_nv_global, c_nn_global, max_nm = c_dims
    if m["scope"] == "local":
        s_loc = subs[m["subnet_idx"]]
        out_nv, out_nn, c_nm = len(s_loc["cvar"]), s_loc["n"], (s_loc["n_modes"] if mm else 0)
    else:
        out_nv, out_nn, c_nm = c_nv_global, c_nn_global, (max_nm if mm else 0)
    y_dims = [out_nv, out_nn, c_nm] if c_nm else [out_nv, out_nn]
    dims_s = ", ".join(str(d) for d in y_dims)
    lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
    if m["kind"] == "AfferentCouplingTemporalAverage":
        acc_dims = f"{out_nn}, {c_nm}, {out_nv}" if c_nm else f"{out_nn}, {out_nv}"
        lines.append(f"    {pfx}_acc = zeros({acc_dims});")
    m["y_dims"] = y_dims


def _emit_mon_buf_global_avg(
    ctx: SimpleNamespace,
    pfx: str,
    m: Dict[str, Any],
    n_samp: str,
    nv_eff: int,
    nm_eff: int,
) -> None:
    lines, net, subs = ctx.lines, ctx.net, ctx.subs
    single_area = m["scope"] == "local" or net["merged"] or len(subs) == 1
    out_nn = 1 if single_area else len(subs)
    y_dims = [nv_eff, out_nn, nm_eff] if nm_eff else [nv_eff, out_nn]
    dims_s = ", ".join(str(d) for d in y_dims)
    lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
    if not m.get("point_sample"):
        if single_area:
            acc_dims = f"1, {nm_eff}, {nv_eff}" if nm_eff else f"1, {nv_eff}"
        elif net["all_same_voi"]:
            acc_dims = f"{len(subs)}, {nv_eff}"
        else:
            acc_dims = f"{nv_eff}, {len(subs)}"
        lines.append(f"    {pfx}_acc = zeros({acc_dims});")
    m["y_dims"] = y_dims


def _emit_mon_buf_spatial_avg(
    lines: List[str],
    pfx: str,
    m: Dict[str, Any],
    n_samp: str,
    nv_eff: int,
    nm_eff: int,
) -> None:
    n_areas = int(m["spatial_mean"].shape[0])
    y_dims = [nv_eff, n_areas, nm_eff] if nm_eff else [nv_eff, n_areas]
    dims_s = ", ".join(str(d) for d in y_dims)
    lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
    if not m.get("point_sample"):
        acc_dims = f"{n_areas}, {nm_eff}, {nv_eff}" if nm_eff else f"{n_areas}, {nv_eff}"
        lines.append(f"    {pfx}_acc = zeros({acc_dims});")
    m["y_dims"] = y_dims


def _emit_mon_buf_bold(
    lines: List[str],
    pfx: str,
    m: Dict[str, Any],
    n_samp: str,
    nv_eff: int,
    nn_m: int,
    nm_eff: int,
) -> None:
    n_b = m["N"]
    y_dims = [nv_eff, nn_m, nm_eff] if nm_eff else [nv_eff, nn_m]
    dims_s = ", ".join(str(d) for d in y_dims)
    win_dims = f"{nn_m}, {nm_eff}, {nv_eff}" if nm_eff else f"{nn_m}, {nv_eff}"
    n_el = nn_m * (nm_eff if nm_eff else 1) * nv_eff
    lines.extend([
        f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;",
        f"    {pfx}_hrf = hrf_{pfx}((0:{n_b - 1}).' * {fmt_matlab_num(m['step_s'])});",
        f"    {pfx}_win = zeros({win_dims}); {pfx}_stk = zeros({n_b}, {n_el});",
    ])
    m["y_dims"] = y_dims


def _emit_mon_buf_default(
    lines: List[str],
    pfx: str,
    m: Dict[str, Any],
    n_samp: str,
    nv_eff: int,
    nn_m: int,
    nm_eff: int,
) -> None:
    y_dims = [nv_eff, nn_m, nm_eff] if nm_eff else [nv_eff, nn_m]
    dims_s = ", ".join(str(d) for d in y_dims)
    lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
    if m["kind"] == "TemporalAverage":
        acc_dims = f"{nn_m}, {nm_eff}, {nv_eff}" if nm_eff else f"{nn_m}, {nv_eff}"
        lines.append(f"    {pfx}_acc = zeros({acc_dims});")
    m["y_dims"] = y_dims


def _emit_monitor_buffer(
    ctx: SimpleNamespace,
    m: Dict[str, Any],
    c_dims: Tuple[int, int, int],
) -> None:
    lines, net, subs, mm = ctx.lines, ctx.net, ctx.subs, ctx.mm
    pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
    k = m["kind"]
    if m["scope"] == "local":
        s_loc = subs[m["subnet_idx"]]
        nv_m, nn_m, nm_eff = len(s_loc["voi"]), s_loc["n"], 0
    else:
        nv_m, nn_m = ctx.n_voi_out, ctx.n_nodes_out
        nm_eff = subs[0]["n_modes"] if (mm and net["preserve_modes_in_obs"]) else 0
    nv_eff = len(m["voi_sel"]) if m.get("voi_sel") is not None else nv_m
    cad_k = m.get("cadence_K", 1)

    if k == "BalloonWindkessel":
        _emit_mon_buf_bw(lines, pfx, m, nn_m, cad_k)
        return
    eff_step = cad_k * m["istep"]
    n_samp = "N_STEPS" if eff_step == 1 else f"floor(N_STEPS / {eff_step})"
    if k in _AFF_MON_KINDS:
        _emit_mon_buf_afferent(ctx, pfx, m, n_samp, c_dims)
    elif k == "GlobalAverage":
        _emit_mon_buf_global_avg(ctx, pfx, m, n_samp, nv_eff, nm_eff)
    elif k == "SpatialAverage":
        _emit_mon_buf_spatial_avg(lines, pfx, m, n_samp, nv_eff, nm_eff)
    elif k in _PROJ_MON_KINDS:
        n_sens = int(m["gain"].shape[0])
        lines.extend([
            f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {nv_eff}, {n_sens}); {pfx}_k = 0;",
            f"    {pfx}_acc = zeros({n_sens}, {nv_eff});",
        ])
        m["y_dims"] = [nv_eff, n_sens]
    elif k == "Bold":
        _emit_mon_buf_bold(lines, pfx, m, n_samp, nv_eff, nn_m, nm_eff)
    else:
        _emit_mon_buf_default(lines, pfx, m, n_samp, nv_eff, nn_m, nm_eff)


def _emit_runtime_setup(ctx: SimpleNamespace) -> None:
    """Initialize states, history rings, PRNGs/OU state, and monitor buffers."""
    lines, net, subs, mm, all_mons, mons = (
        ctx.lines, ctx.net, ctx.subs, ctx.mm, ctx.all_mons, ctx.mons
    )
    lines += ["", "    % State, history rings, and PRNG setup", "    pad = MAX_DELAY + 3;"]
    for s in subs:
        sn = s["name"]
        n_sv, n_nd, n_m = len(s["svars"]), s["n"], s["n_modes"]
        sh_args = f"{n_nd}, {n_m}, {n_sv}" if mm else f"{n_nd}, {n_sv}"
        traj_dims = f"{n_sv}, {n_nd}, {n_m}" if mm else f"{n_sv}, {n_nd}"
        lines.extend([
            f"    {sn} = reshape(double(initial_state.{sn}), {sh_args});",
            f"    traj_{sn} = zeros(N_STEPS, {traj_dims});",
        ])
        n_loc = f"floor(N_STEPS / {s['K']}) + 1" if s["K"] > 1 else "N_STEPS"
        _emit_subnet_history_setup(ctx, s, n_loc)
        _emit_subnet_noise_setup(ctx, s, sh_args)

    ctx.n_voi_out, ctx.n_nodes_out = _compute_obs_dims(ctx)
    if all_mons:
        lines += ["", "    % Monitor buffers"]
    max_nm = max(s["n_modes"] for s in subs)
    c_nv_global = (
        len(subs[0]["cvar"])
        if len({len(s["cvar"]) for s in subs}) == 1
        else sum(len(s["cvar"]) for s in subs)
    )
    c_nn_global = (
        max(ix for s in subs for ix in s["node_indices"]) + 1
        if (mons and net["merged"])
        else sum(s["n"] for s in subs)
    )
    c_dims = (c_nv_global, c_nn_global, max_nm)
    for m in all_mons:
        _emit_monitor_buffer(ctx, m, c_dims)


def _build_proj_call(
    ctx: SimpleNamespace,
    p: Dict[str, Any],
    sn: str,
    stage2: bool,
    step_expr: str,
    per_stage: bool,
) -> str:
    a_s = [step_expr]
    if p["cfun"].get("needs_xi"):
        a_s.append(f"xi_{sn}" if stage2 else sn)
    if per_stage:
        if stage2:
            src_s = p["src"]
            if p["src_roi"]:
                ctx.uses_pool = True
                src_xi = f"pool_to_rois(xi_{src_s['name']}, RM_{src_s['name']}, {src_s['n_rois']})"
            else:
                src_xi = f"xi_{src_s['name']}"
            a_s += ["true", src_xi]
        else:
            a_s += ["false", "[]"]
    return f"proj_{p['tag']}({', '.join(a_s)})"


def _emit_subnet_stimuli_add(
    lines: List[str],
    s: Dict[str, Any],
    indent: str,
    mm: bool,
) -> None:
    sn = s["name"]
    for st in s["stimuli"]:
        if len(s["cvar"]) == 1 and st["target_slots"] == [0] and not mm:
            lines.append(f"{indent}c_{sn} = c_{sn} + {st['fn']}(step * DT0);")
        elif mm:
            for slot in st["target_slots"]:
                lines.append(f"{indent}c_{sn}(:, :, {slot + 1}) = c_{sn}(:, :, {slot + 1}) + {st['fn']}(step * DT0);")
        else:
            for slot in st["target_slots"]:
                lines.append(f"{indent}c_{sn}(:, {slot + 1}) = c_{sn}(:, {slot + 1}) + {st['fn']}(step * DT0);")


def _emit_coupling_block(
    ctx: SimpleNamespace,
    indent: str,
    *,
    stage2: bool = False,
    step_expr: str = "step",
    suffix: str = "",
) -> None:
    lines, subs, projs, mm = ctx.lines, ctx.subs, ctx.projs, ctx.mm
    per_stage = ctx.net["coupling_schedule"] == "per_stage"
    for s in subs:
        sn = s["name"]
        in_projs = [p for p in projs if p["tgt"]["name"] == sn]
        c_sh = f"{s['n']}, {s['n_modes']}, {len(s['cvar'])}" if mm else f"{s['n']}, {len(s['cvar'])}"
        terms = [_build_proj_call(ctx, p, sn, stage2, step_expr, per_stage) for p in in_projs]
        c_rhs = " + ".join(terms) if terms else f"zeros({c_sh})"
        lines.append(f"{indent}c_{sn}{suffix} = {c_rhs};")
        if not suffix:
            _emit_subnet_stimuli_add(lines, s, indent, mm)


def _emit_subnet_noise_step(
    ctx: SimpleNamespace,
    s: Dict[str, Any],
    ind: str,
    loc_step: str,
) -> str:
    nz = s["noise"]
    if nz is None:
        return "0"
    lines, mm, sn = ctx.lines, ctx.mm, s["name"]
    sh_args = f"{s['n']}, {s['n_modes']}, {len(s['svars'])}" if mm else f"{s['n']}, {len(s['svars'])}"
    if not ctx.numpy_rng:
        z_expr = f"randn({sh_args})"
    elif nz["rng_mode"] == "numpy":
        z_expr = f"z_{sn}"
        lines.append(f"{ind}[rng_{sn}, z_{sn}] = mt_randn(rng_{sn}, {sh_args});")
    else:
        z_expr = f"philox_normal({nz['seed']}, {s['idx']}, {loc_step}, {sh_args})"

    if nz["ntau"] > 0.0:
        lines.extend([
            f"{ind}eta_{sn} = E_{sn} * eta_{sn} + s1e2_{sn} * {z_expr};",
            f"{ind}dw_{sn} = dsl_{sn} * eta_{sn};",
        ])
    else:
        lines.append(f"{ind}dw_{sn} = sqrt({fmt_matlab_num(s['dt'])}) * {z_expr};")

    mul_s = "*" if nz["nsig_scalar"] is not None else ".*"
    if nz["kind"] == "multiplicative":
        lines.append(f"{ind}nz_{sn} = sqrt(2.0 * nsig_{sn}) {mul_s} {sn}_gfun({sn}) .* dw_{sn};")
    else:
        lines.append(f"{ind}nz_{sn} = sqrt(2.0 * nsig_{sn}) {mul_s} dw_{sn};")
    return f"nz_{sn}"


def _emit_subnet_sd_step(
    lines: List[str],
    s: Dict[str, Any],
    ind: str,
    mm: bool,
) -> str:
    if not s["state_stimuli"]:
        return "0"
    sn = s["name"]
    sh_args = f"{s['n']}, {s['n_modes']}, {len(s['svars'])}" if mm else f"{s['n']}, {len(s['svars'])}"
    lines.append(f"{ind}sd_{sn} = zeros({sh_args});")
    for st in s["state_stimuli"]:
        for sv_i in st["stvars"]:
            if mm:
                lines.append(f"{ind}sd_{sn}(:, :, {sv_i + 1}) = sd_{sn}(:, :, {sv_i + 1}) + {st['fn']}((step - 1) * DT0);")
            else:
                lines.append(f"{ind}sd_{sn}(:, {sv_i + 1}) = sd_{sn}(:, {sv_i + 1}) + {st['fn']}((step - 1) * DT0);")
    return f"sd_{sn}"


def _emit_history_push(
    ctx: SimpleNamespace,
    s: Dict[str, Any],
    ind: str,
    loc_step: str,
) -> None:
    lines, projs, mm, sn = ctx.lines, ctx.projs, ctx.mm, s["name"]
    for src_roi_flag in (False, True):
        sub_projs = [p for p in projs if p["src"]["name"] == sn and bool(p["src_roi"]) is src_roi_flag]
        if not sub_projs:
            continue
        h_pfx = f"H_roi_{sn}" if src_roi_flag else f"H_{sn}"
        used_svs = sorted({sc for p in sub_projs for sc in p["src_cvars"]})
        if src_roi_flag:
            ctx.uses_pool = True
            lines.append(f"{ind}roi_{sn} = pool_to_rois({sn}, RM_{sn}, {s['n_rois']});")
            src_e, h_n = f"roi_{sn}", s["n_rois"]
        else:
            src_e, h_n = sn, s["n"]
        for sv in used_svs:
            if mm:
                lines.append(
                    f"{ind}{h_pfx}_{sv + 1}(pad + {loc_step}, :, :) = "
                    f"reshape({src_e}(:, :, {sv + 1}), 1, {h_n}, {s['n_modes']});"
                )
            else:
                lines.append(f"{ind}{h_pfx}_{sv + 1}(pad + {loc_step}, :) = {src_e}(:, {sv + 1}).';")


def _emit_traj_store(lines: List[str], sn: str, mm: bool) -> None:
    if mm:
        lines.append(f"        traj_{sn}(step, :, :, :) = permute({sn}, [3, 1, 2]);")
    else:
        lines.append(f"        traj_{sn}(step, :, :) = {sn}.';")


def _emit_standard_subnet_step(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    lines, mm, sn = ctx.lines, ctx.mm, s["name"]
    ind = _IND8
    if s["K"] > 1:
        lines.append(f"        if mod(step, {s['K']}) == 0")
        ind = _IND12
        loc_step = f"(step / {s['K']})"
    else:
        loc_step = "step"
    nz_var = _emit_subnet_noise_step(ctx, s, ind, loc_step)
    sd_var = _emit_subnet_sd_step(lines, s, ind, mm)
    clip_arg = f"@{sn}_clip" if (s["bounds"] or s["clamps"]) else "[]"
    args = [f"@{sn}_dfun", sn, f"c_{sn}", fmt_matlab_num(s["dt"])]
    if ctx.has_nz:
        args.append(nz_var)
    if ctx.has_clip:
        args.append(clip_arg)
    if ctx.has_sd:
        args.append(sd_var)
    lines.append(f"{ind}{sn} = {s['integrator']}_step({', '.join(args)});")
    _emit_history_push(ctx, s, ind, loc_step)
    if s["K"] > 1:
        if ctx.has_offtick_mt and s["noise"] is not None and s["noise"]["rng_mode"] == "numpy":
            sh_args = f"{s['n']}, {s['n_modes']}, {len(s['svars'])}" if mm else f"{s['n']}, {len(s['svars'])}"
            lines.extend([
                "        elseif LEGACY_OFFTICK_MT_DISCARD",
                f"            [rng_{sn}, ~] = mt_randn(rng_{sn}, {sh_args});",
            ])
        lines.append("        end")
    _emit_traj_store(lines, sn, mm)


def _emit_per_stage_stage1(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    lines, mm, sn = ctx.lines, ctx.mm, s["name"]
    nz_var = _emit_subnet_noise_step(ctx, s, _IND8, "step")
    sd_var = _emit_subnet_sd_step(lines, s, _IND8, mm)
    dt_s = fmt_matlab_num(s["dt"])
    sd_t = f" + {dt_s} * {sd_var}" if s["state_stimuli"] else ""
    nz_t = f" + {nz_var}" if s["noise"] is not None else ""
    lines.extend([
        f"        k1_{sn} = {sn}_dfun({sn}, c_{sn});",
        f"        xi_{sn} = {sn} + {dt_s} * k1_{sn}{sd_t}{nz_t};",
    ])
    if s["bounds"] or s["clamps"]:
        lines.append(f"        xi_{sn} = {sn}_clip(xi_{sn});")


def _emit_per_stage_stage2(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    lines, mm, sn = ctx.lines, ctx.mm, s["name"]
    if s["integrator"] == "heun":
        dt_half = fmt_matlab_num(0.5 * s["dt"])
        dt_s = fmt_matlab_num(s["dt"])
        sd_t = f" + {dt_s} * sd_{sn}" if s["state_stimuli"] else ""
        nz_t = f" + nz_{sn}" if s["noise"] is not None else ""
        lines.append(f"        {sn} = {sn} + {dt_half} * (k1_{sn} + {sn}_dfun(xi_{sn}, c_{sn})){sd_t}{nz_t};")
        if s["bounds"] or s["clamps"]:
            lines.append(f"        {sn} = {sn}_clip({sn});")
    else:
        lines.append(f"        {sn} = xi_{sn};")
    _emit_history_push(ctx, s, _IND8, "step")
    _emit_traj_store(lines, sn, mm)


def _emit_per_stage_step(ctx: SimpleNamespace) -> None:
    _emit_coupling_block(ctx, _IND8, stage2=False)
    ctx.lines.append("")
    for s in ctx.subs:
        _emit_per_stage_stage1(ctx, s)
    ctx.lines.append("")
    _emit_coupling_block(ctx, _IND8, stage2=True)
    for s in ctx.subs:
        _emit_per_stage_stage2(ctx, s)


def _emit_global_state_obs(ctx: SimpleNamespace) -> None:
    lines, net, subs, mm = ctx.lines, ctx.net, ctx.subs, ctx.mm
    if len(subs) == 1 and not net["merged"]:
        s0 = subs[0]
        voi_idx = fmt_matlab_indices_1based(s0["voi_indices"])
        if mm and net["preserve_modes_in_obs"]:
            lines.append(f"        obs = {s0['name']}(:, :, {voi_idx});")
        elif mm:
            lines.append(
                f"        obs = reshape(sum({s0['name']}(:, :, {voi_idx}), 2), "
                f"{s0['n']}, {len(s0['voi_indices'])});"
            )
        else:
            lines.append(f"        obs = {s0['name']}(:, {voi_idx});")
    else:
        lines.append(f"        obs = observe({', '.join(s['name'] for s in subs)});")


def _emit_global_monitors_step(ctx: SimpleNamespace, need_post_aff: bool) -> None:
    lines, subs, mons, mm = ctx.lines, ctx.subs, ctx.mons, ctx.mm
    if not mons:
        return
    lines.append("")
    if any(m["kind"] not in _AFF_MON_KINDS for m in mons):
        _emit_global_state_obs(ctx)
    if any(m["kind"] in _AFF_MON_KINDS for m in mons):
        sfx = "_post" if need_post_aff else ""
        c_names = ", ".join(f"c_{s['name']}{sfx}" for s in subs)
        lines.append(f"        c_obs = observe_coupling({c_names});")
    for m in mons:
        _emit_monitor_step(ctx, m, f"m{m['idx']}", "obs", "c_obs", "DT0", mm, _IND8)


def _emit_subnet_local_monitors(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    lines, mm, sn = ctx.lines, ctx.mm, s["name"]
    ind = _IND8
    if s["K"] > 1:
        lines.append(f"        if mod(step, {s['K']}) == 0")
        ind = _IND12
        lstep = f"(step / {s['K']})"
    else:
        lstep = "step"
    if any(lm["kind"] not in _AFF_MON_KINDS for lm in s["local_monitors"]):
        voi_idx = fmt_matlab_indices_1based(s["voi_indices"])
        if mm:
            lines.append(
                f"{ind}lobs_{sn} = reshape(sum({sn}(:, :, {voi_idx}), 2), "
                f"{s['n']}, {len(s['voi_indices'])});"
            )
        else:
            lines.append(f"{ind}lobs_{sn} = {sn}(:, {voi_idx});")
    for lm in s["local_monitors"]:
        _emit_monitor_step(
            ctx, lm, f"lm{lm['idx']}", f"lobs_{sn}", f"c_{sn}",
            fmt_matlab_num(s["dt"]), False, ind, step_var=lstep,
        )
    if s["K"] > 1:
        lines.append("        end")


def _emit_local_monitors_step(ctx: SimpleNamespace) -> None:
    if not ctx.local_mons:
        return
    ctx.lines.append("")
    for s in ctx.subs:
        if s["local_monitors"]:
            _emit_subnet_local_monitors(ctx, s)


def _emit_step_loop(ctx: SimpleNamespace) -> None:
    """Emit the main integration loop, per-stage/multi-rate paths, and monitors."""
    lines, net, subs, mons = ctx.lines, ctx.net, ctx.subs, ctx.mons
    per_stage = net["coupling_schedule"] == "per_stage"

    ctx.has_clip = any(s["bounds"] or s["clamps"] for s in subs)
    ctx.has_sd = any(s["state_stimuli"] for s in subs)
    ctx.has_nz = any(s["noise"] is not None for s in subs)
    ctx.used_integs = {s["integrator"] for s in subs} if not per_stage else set()

    lines += ["", "    % Time loop", "    for step = 1:N_STEPS"]
    if not per_stage:
        _emit_coupling_block(ctx, _IND8, stage2=False)
        lines.append("")
        for s in subs:
            _emit_standard_subnet_step(ctx, s)
    else:
        _emit_per_stage_step(ctx)

    need_post_aff = any(m.get("post_step") for m in mons)
    if need_post_aff:
        lines.append("")
        _emit_coupling_block(ctx, _IND8, stage2=False, step_expr="(step + 1)", suffix="_post")

    _emit_global_monitors_step(ctx, need_post_aff)
    _emit_local_monitors_step(ctx)
    lines.append(_END_INDENT)


@dataclasses.dataclass
class _MonStepCtx:
    lines: List[str]
    m: Dict[str, Any]
    pfx: str
    obs_var: str
    cobs_var: str
    dt_expr: str
    subs: List[Dict[str, Any]]
    net: Dict[str, Any]
    ind: str
    step_var: str
    is_3d_obs: bool
    o_sel: str

    def store_y(self, expr: str) -> str:
        rhs = f"permute({expr}, [3, 1, 2])" if self.is_3d_obs else f"({expr}).'"
        if self.is_3d_obs:
            return f"{self.pfx}_y({self.pfx}_k, :, :, :) = {rhs};"
        return f"{self.pfx}_y({self.pfx}_k, :, :) = {rhs};"


def _mon_step_raw(mc: _MonStepCtx) -> None:
    mc.lines.append(
        f"{mc.ind}{mc.pfx}_k = {mc.pfx}_k + 1; {mc.pfx}_t({mc.pfx}_k) = {mc.step_var} * {mc.dt_expr}; "
        f"{mc.store_y(mc.o_sel)}"
    )


def _mon_step_subsample(mc: _MonStepCtx) -> None:
    istep = mc.m["istep"]
    mc.lines.append(
        f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
        f"{mc.pfx}_t({mc.pfx}_k) = {mc.step_var} * {mc.dt_expr}; {mc.store_y(mc.o_sel)} end"
    )


def _mon_step_temp_avg(mc: _MonStepCtx) -> None:
    istep = mc.m["istep"]
    mc.lines.extend([
        f"{mc.ind}{mc.pfx}_acc = {mc.pfx}_acc + {mc.o_sel};",
        f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
        f"{mc.pfx}_t({mc.pfx}_k) = ({mc.step_var} - {fmt_matlab_num(istep / 2.0)}) * {mc.dt_expr}; "
        f"{mc.store_y(f'{mc.pfx}_acc / {istep}')} {mc.pfx}_acc(:) = 0.0; end",
    ])


def _mon_step_global_avg_multi(mc: _MonStepCtx) -> None:
    istep = mc.m["istep"]
    half_s = fmt_matlab_num(istep / 2.0)
    if mc.net["all_same_voi"]:
        c0, sl = 0, []
        for s in mc.subs:
            sl.append(f"mean({mc.obs_var}({c0 + 1}:{c0 + s['n']}, :), 1)")
            c0 += s["n"]
        mc.lines.extend([
            f"{mc.ind}{mc.pfx}_acc = {mc.pfx}_acc + [{'; '.join(sl)}];",
            f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
            f"{mc.pfx}_t({mc.pfx}_k) = ({mc.step_var} - {half_s}) * {mc.dt_expr}; "
            f"{mc.pfx}_y({mc.pfx}_k, :, :) = ({mc.pfx}_acc / {istep}).'; {mc.pfx}_acc(:) = 0.0; end",
        ])
        return
    r0 = c0 = 0
    for si, s in enumerate(mc.subs):
        nv, nn = len(s["voi"]), s["n"]
        mc.lines.append(
            f"{mc.ind}{mc.pfx}_acc({r0 + 1}:{r0 + nv}, {si + 1}) = {mc.pfx}_acc({r0 + 1}:{r0 + nv}, {si + 1}) + "
            f"mean({mc.obs_var}({c0 + 1}:{c0 + nn}, {r0 + 1}:{r0 + nv}), 1).';"
        )
        r0 += nv
        c0 += nn
    mc.lines.append(
        f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
        f"{mc.pfx}_t({mc.pfx}_k) = ({mc.step_var} - {half_s}) * {mc.dt_expr}; "
        f"{mc.pfx}_y({mc.pfx}_k, :, :) = {mc.pfx}_acc / {istep}; {mc.pfx}_acc(:) = 0.0; end"
    )


def _mon_step_global_avg(mc: _MonStepCtx) -> None:
    istep = mc.m["istep"]
    if mc.m.get("point_sample"):
        mc.lines.append(
            f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
            f"{mc.pfx}_t({mc.pfx}_k) = {mc.step_var} * {mc.dt_expr}; "
            f"{mc.store_y(f'mean({mc.o_sel}, 1)')} end"
        )
    elif mc.m["scope"] == "local" or mc.net["merged"] or len(mc.subs) == 1:
        mc.lines.extend([
            f"{mc.ind}{mc.pfx}_acc = {mc.pfx}_acc + mean({mc.o_sel}, 1);",
            f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
            f"{mc.pfx}_t({mc.pfx}_k) = ({mc.step_var} - {fmt_matlab_num(istep / 2.0)}) * {mc.dt_expr}; "
            f"{mc.store_y(f'{mc.pfx}_acc / {istep}')} {mc.pfx}_acc(:) = 0.0; end",
        ])
    else:
        _mon_step_global_avg_multi(mc)


def _mon_step_spatial_avg(mc: _MonStepCtx) -> None:
    istep = mc.m["istep"]
    n_areas = int(mc.m["spatial_mean"].shape[0])
    if mc.is_3d_obs:
        nn_src, nm_src, nv_src = mc.subs[0]["n"], mc.subs[0]["n_modes"], mc.m["y_dims"][0]
        sm_expr = f"reshape(SM_{mc.pfx} * reshape({mc.o_sel}, {nn_src}, []), {n_areas}, {nm_src}, {nv_src})"
    else:
        sm_expr = f"SM_{mc.pfx} * {mc.o_sel}"
    if mc.m.get("point_sample"):
        mc.lines.append(
            f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
            f"{mc.pfx}_t({mc.pfx}_k) = {mc.step_var} * {mc.dt_expr}; "
            f"{mc.store_y(sm_expr)} end"
        )
    else:
        mc.lines.extend([
            f"{mc.ind}{mc.pfx}_acc = {mc.pfx}_acc + {sm_expr};",
            f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
            f"{mc.pfx}_t({mc.pfx}_k) = ({mc.step_var} - {fmt_matlab_num(istep / 2.0)}) * {mc.dt_expr}; "
            f"{mc.store_y(f'{mc.pfx}_acc / {istep}')} {mc.pfx}_acc(:) = 0.0; end",
        ])


def _mon_step_projection(mc: _MonStepCtx) -> None:
    istep = mc.m["istep"]
    if mc.is_3d_obs:
        nn_src, nv_full = mc.subs[0]["n"], len(mc.subs[0]["voi"])
        mc.lines.append(f"{mc.ind}op_{mc.pfx} = reshape(sum({mc.obs_var}, 2), {nn_src}, {nv_full});")
        o_p = f"op_{mc.pfx}(:, {fmt_matlab_indices_1based(mc.m['voi_sel'])})" if mc.m.get("voi_sel") is not None else f"op_{mc.pfx}"
    else:
        o_p = mc.o_sel
    block = [
        f"{mc.ind}{mc.pfx}_acc = {mc.pfx}_acc + GAIN_{mc.pfx} * {o_p};",
        f"{mc.ind}if mod({mc.step_var}, {istep}) == 0",
        f"{mc.ind}    yp_{mc.pfx} = ({mc.pfx}_acc / {istep}).'; {mc.pfx}_acc(:) = 0.0;",
    ]
    if mc.m["ref_vec"] is not None:
        block.append(f"{mc.ind}    yp_{mc.pfx} = yp_{mc.pfx} - yp_{mc.pfx} * REF_{mc.pfx};")
    block.extend([
        f"{mc.ind}    {mc.pfx}_k = {mc.pfx}_k + 1; {mc.pfx}_t({mc.pfx}_k) = ({mc.step_var} - {fmt_matlab_num(istep / 2.0)}) * {mc.dt_expr}; {mc.pfx}_y({mc.pfx}_k, :, :) = yp_{mc.pfx};",
        f"{mc.ind}end",
    ])
    mc.lines.extend(block)


def _mon_step_afferent(mc: _MonStepCtx) -> None:
    if len(mc.m["y_dims"]) == 3:
        mc.lines.append(
            f"{mc.ind}{mc.pfx}_k = {mc.pfx}_k + 1; {mc.pfx}_t({mc.pfx}_k) = {mc.step_var} * {mc.dt_expr}; "
            f"{mc.pfx}_y({mc.pfx}_k, :, :, :) = permute({mc.cobs_var}, [3, 1, 2]);"
        )
    else:
        mc.lines.append(
            f"{mc.ind}{mc.pfx}_k = {mc.pfx}_k + 1; {mc.pfx}_t({mc.pfx}_k) = {mc.step_var} * {mc.dt_expr}; "
            f"{mc.pfx}_y({mc.pfx}_k, :, :) = ({mc.cobs_var}).';"
        )


def _mon_step_afferent_avg(mc: _MonStepCtx) -> None:
    istep = mc.m["istep"]
    half_s = fmt_matlab_num(istep / 2.0)
    if len(mc.m["y_dims"]) == 3:
        store_s = f"{mc.pfx}_y({mc.pfx}_k, :, :, :) = permute({mc.pfx}_acc / {istep}, [3, 1, 2]);"
    else:
        store_s = f"{mc.pfx}_y({mc.pfx}_k, :, :) = ({mc.pfx}_acc / {istep}).';"
    mc.lines.extend([
        f"{mc.ind}{mc.pfx}_acc = {mc.pfx}_acc + {mc.cobs_var};",
        f"{mc.ind}if mod({mc.step_var}, {istep}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
        f"{mc.pfx}_t({mc.pfx}_k) = ({mc.step_var} - {half_s}) * {mc.dt_expr}; "
        f"{store_s} {mc.pfx}_acc(:) = 0.0; end",
    ])


def _mon_step_bold(mc: _MonStepCtx) -> None:
    istep, ii = mc.m["istep"], mc.m["interim_istep"]
    block = [
        f"{mc.ind}{mc.pfx}_win = {mc.pfx}_win + {mc.o_sel};",
        f"{mc.ind}if mod({mc.step_var}, {ii}) == 0, {mc.pfx}_stk = circshift({mc.pfx}_stk, [-1, 0]); "
        f"{mc.pfx}_stk(end, :) = reshape({mc.pfx}_win / {ii}, 1, []); {mc.pfx}_win(:) = 0.0; end",
        f"{mc.ind}if mod({mc.step_var}, {istep}) == 0",
        f"{mc.ind}    if LEGACY_BOLD_HRF_SHIFT, hk_{mc.pfx} = circshift({mc.pfx}_hrf, 1); else, hk_{mc.pfx} = {mc.pfx}_hrf; end",
        f"{mc.ind}    conv_{mc.pfx} = reshape(flipud(hk_{mc.pfx}).' * {mc.pfx}_stk, size({mc.pfx}_win));",
    ]
    if mc.m["volterra"]:
        kv = mc.m["hrf_params"]["k_1"] * mc.m["hrf_params"]["V_0"]
        block.append(f"{mc.ind}    conv_{mc.pfx} = (conv_{mc.pfx} - 1.0) * {fmt_matlab_num(kv)};")
    block.extend([
        f"{mc.ind}    {mc.pfx}_k = {mc.pfx}_k + 1; {mc.pfx}_t({mc.pfx}_k) = {mc.step_var} * {mc.dt_expr}; {mc.store_y(f'conv_{mc.pfx}')}",
        f"{mc.ind}end",
    ])
    mc.lines.extend(block)


def _mon_step_bw(mc: _MonStepCtx) -> None:
    ds, bs = mc.m["bw_drive_steps"], mc.m["bw_bold_steps"]
    bw_fn = mc.m.get("bw_fn", "bw_step_10ms")
    obs_col = (
        f"sum({mc.obs_var}(:, :, {mc.m['voi_idx'] + 1}), 2)"
        if mc.is_3d_obs
        else f"{mc.obs_var}(:, {mc.m['voi_idx'] + 1})"
    )
    mc.lines.extend([
        f"{mc.ind}{mc.pfx}_drv = {mc.pfx}_drv + {obs_col};",
        f"{mc.ind}if mod({mc.step_var}, {ds}) == 0",
        f"{mc.ind}    u_bw = ({mc.pfx}_drv / {ds} - {fmt_matlab_num(mc.m['drive_baseline'])}) * {fmt_matlab_num(mc.m['drive_scale'])}; "
        f"{mc.pfx}_drv(:) = 0.0;",
        f"{mc.ind}    [{mc.pfx}_bw, db_bw] = {bw_fn}({mc.pfx}_bw, u_bw); {mc.pfx}_bacc = {mc.pfx}_bacc + db_bw; {mc.pfx}_w10 = {mc.pfx}_w10 + 1;",
        f"{mc.ind}    if mod({mc.pfx}_w10, {bs}) == 0, {mc.pfx}_k = {mc.pfx}_k + 1; "
        f"{mc.pfx}_t({mc.pfx}_k) = ({mc.pfx}_w10 - {fmt_matlab_num(0.5 * bs)}) * 10.0; "
        f"{mc.pfx}_y({mc.pfx}_k, :, :) = ({mc.pfx}_bacc / {2 * bs}).'; {mc.pfx}_bacc(:) = 0.0; end",
        f"{mc.ind}end",
    ])


_MON_STEP_HANDLERS: Dict[str, Callable[[_MonStepCtx], None]] = {
    "Raw": _mon_step_raw,
    "SubSample": _mon_step_subsample,
    "TemporalAverage": _mon_step_temp_avg,
    "GlobalAverage": _mon_step_global_avg,
    "SpatialAverage": _mon_step_spatial_avg,
    "Projection": _mon_step_projection,
    "EEG": _mon_step_projection,
    "MEG": _mon_step_projection,
    "iEEG": _mon_step_projection,
    "AfferentCoupling": _mon_step_afferent,
    "AfferentCouplingTemporalAverage": _mon_step_afferent_avg,
    "Bold": _mon_step_bold,
    "BalloonWindkessel": _mon_step_bw,
}


def _emit_monitor_step(
    ctx: SimpleNamespace,
    m: Dict[str, Any],
    pfx: str,
    obs_var: str,
    cobs_var: str,
    dt_expr: str,
    mm_global: bool,
    ind: str,
    *,
    step_var: str = "step",
) -> None:
    is_3d_obs = mm_global and ctx.net["preserve_modes_in_obs"] and m["scope"] == "global"
    if m.get("voi_sel") is not None:
        idx_s = fmt_matlab_indices_1based(m["voi_sel"])
        o_sel = f"{obs_var}(:, :, {idx_s})" if is_3d_obs else f"{obs_var}(:, {idx_s})"
    else:
        o_sel = obs_var
    mc = _MonStepCtx(
        lines=ctx.lines, m=m, pfx=pfx, obs_var=obs_var, cobs_var=cobs_var,
        dt_expr=dt_expr, subs=ctx.subs, net=ctx.net, ind=ind,
        step_var=step_var, is_3d_obs=is_3d_obs, o_sel=o_sel,
    )
    handler = _MON_STEP_HANDLERS.get(m["kind"])
    if handler is not None:
        handler(mc)


def _emit_outputs_and_save(ctx: SimpleNamespace) -> None:
    """Package return structs/cells and handle optional ``save('-v7', out_mat, ...)``."""
    lines, subs, mons, local_mons, mm = ctx.lines, ctx.subs, ctx.mons, ctx.local_mons, ctx.mm
    traj_args = ", ".join(f"'{s['name']}', traj_{s['name']}" for s in subs)
    out_cells = ", ".join(f"{{m{m['idx']}_t, m{m['idx']}_y}}" for m in mons)
    lines += [
        "",
        f"    trajs = struct({traj_args});",
        f"    outs = {{{out_cells}}};",
    ]
    if local_mons:
        loc_cells = ", ".join(f"{{lm{m['idx']}_t, lm{m['idx']}_y}}" for m in local_mons)
        lines.append(f"    local_outs = {{{loc_cells}}};")

    lines += [
        "",
        "    if nargin >= 2 && ~isempty(out_mat)",
        "        saved = struct();",
    ]
    for s in subs:
        sn = s["name"]
        sh_t = f"[N_STEPS, {len(s['svars'])}, {s['n']}, {s['n_modes']}]" if mm else f"[N_STEPS, {len(s['svars'])}, {s['n']}]"
        lines.append(f"        saved.traj_{sn} = traj_{sn}; saved.traj_{sn}_shape = {sh_t};")
    for m in mons:
        i = m["idx"]
        tail = ", ".join(str(d) for d in m["y_dims"])
        lines.append(
            f"        saved.monitor{i}_times = m{i}_t; saved.monitor{i}_data = m{i}_y; "
            f"saved.monitor{i}_shape = [size(m{i}_t, 1), {tail}];"
        )
    for m in local_mons:
        i = m["idx"]
        tail = ", ".join(str(d) for d in m["y_dims"])
        lines.append(
            f"        saved.local{i}_times = lm{i}_t; saved.local{i}_data = lm{i}_y; "
            f"saved.local{i}_shape = [size(lm{i}_t, 1), {tail}];"
        )
    lines += [
        "        save('-v7', out_mat, '-struct', 'saved');",
        _END_INDENT,
    ]


def _emit_nn_input_rows_mm(s: Dict[str, Any], nn: Dict[str, Any], out: List[str]) -> List[str]:
    sn, n_sv, n_nd, n_m = s["name"], len(s["svars"]), s["n"], s["n_modes"]
    out.append(f"        x_flat = reshape(permute(x_in, [3, 2, 1]), {n_sv}, []);")
    rows = ["x_flat"]
    if nn["n_cvar"] > 0:
        out.append(f"        c_flat = reshape(permute(c_in, [3, 2, 1]), {nn['n_cvar']}, []);")
        rows.append("c_flat")
    for l_idx in range(nn["n_lc"]):
        if s["lc_mat"] is None:
            rows.append(f"zeros(1, {n_nd * n_m})")
        else:
            sv_l = (l_idx if l_idx < n_sv else 0) + 1
            rows.append(f"reshape((LC_{sn} * x_in(:, :, {sv_l})).', 1, [])")
    if nn["param_names"]:
        rows.append(f"repelem(NN_P_{sn}, 1, {n_m})" if n_m > 1 else f"NN_P_{sn}")
    return rows


def _emit_nn_input_rows_2d(s: Dict[str, Any], nn: Dict[str, Any]) -> List[str]:
    sn, n_sv, n_nd = s["name"], len(s["svars"]), s["n"]
    rows = ["x_in.'"]
    if nn["n_cvar"] > 0:
        rows.append("c_in.'")
    for l_idx in range(nn["n_lc"]):
        if s["lc_mat"] is None:
            rows.append(f"zeros(1, {n_nd})")
        else:
            sv_l = (l_idx if l_idx < n_sv else 0) + 1
            rows.append(f"(LC_{sn} * x_in(:, {sv_l})).'")
    if nn["param_names"]:
        rows.append(f"NN_P_{sn}")
    return rows


def _emit_nn_dfun_matlab(ctx: SimpleNamespace, s: Dict[str, Any], mm: bool) -> List[str]:
    """Emit nested activation + MLP forward pass for a trained ``NeuralODE`` subnet."""
    nn, sn = s["nn"], s["name"]
    n_sv, n_nd, n_m = len(s["svars"]), s["n"], s["n_modes"]
    slope_s = fmt_matlab_num(nn["leaky_slope"])
    act_body = _NN_ACTIVATIONS_MATLAB[nn["activation"]].format(slope=slope_s)
    if "tvb_where" in act_body:
        ctx.uses_where = True

    out = [
        "",
        f"    % {sn}: NeuralODE MLP {' -> '.join(str(d) for d in nn['layer_dims'])} (activation={nn['activation']})",
        f"    function y_act = {sn}_act(z)",
        f"        {act_body}",
        _END_INDENT,
        "",
        f"    function dx_ = {sn}_dfun(x_in, c_in)",
    ]
    layer_vars = [(f"NN_W{i}_{sn}", f"NN_b{i}_{sn}") for i in range(len(nn["layers"]))]
    rows = _emit_nn_input_rows_mm(s, nn, out) if mm else _emit_nn_input_rows_2d(s, nn)
    out.append(f"        h = [{'; '.join(rows)}];")
    if nn["in_mean"] is not None:
        out.append(f"        h = (h - NN_IN_MEAN_{sn}) .* NN_IN_INV_STD_{sn};")
    for idx_l, (wn, bn) in enumerate(layer_vars):
        out.append(f"        h = {wn} * h + {bn};")
        if idx_l < len(layer_vars) - 1:
            out.append(f"        h = {sn}_act(h);")
    if nn["out_scale"] is not None:
        out.append(f"        h = h .* NN_OUT_SCALE_{sn} + NN_OUT_BIAS_{sn};")
    if mm:
        out.append(f"        dx_ = permute(reshape(h, {n_sv}, {n_m}, {n_nd}), [3, 2, 1]);")
    else:
        out.append("        dx_ = h.';")
    out.append(_END_INDENT)
    return out


@dataclasses.dataclass
class _CouplingArg:
    params: Dict[str, Any]
    var: str
    xi_var: Optional[str]
    global_mask: Optional[str]
    mm: bool


def _cfun_identity(a: _CouplingArg) -> Tuple[str, str]:
    return a.var, "s"


def _cfun_linear(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    a_is_one = math.isclose(p["a"], 1.0, rel_tol=0.0, abs_tol=0.0)
    b_is_zero = math.isclose(p["b"], 0.0, abs_tol=0.0)
    if a_is_one and b_is_zero:
        return a.var, "s"
    post = f"{fmt_matlab_num(p['a'])} * s" + ("" if b_is_zero else f" + {fmt_matlab_num(p['b'])}")
    return a.var, post


def _cfun_scaling(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    post = (
        "s"
        if math.isclose(p["a"], 1.0, rel_tol=0.0, abs_tol=0.0)
        else f"{fmt_matlab_num(p['a'])} * s"
    )
    return a.var, post


def _cfun_sigmoidal(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    return a.var, (
        f"{fmt_matlab_num(p['cmin'])} + {fmt_matlab_num(p['cmax'] - p['cmin'])} ./ "
        f"(1.0 + exp(-{fmt_matlab_num(p['a'])} * (s - {fmt_matlab_num(p['midpoint'])}) / {fmt_matlab_num(p['sigma'])}))"
    )


def _cfun_difference(a: _CouplingArg) -> Tuple[str, str]:
    pre = f"({a.var} - {a.xi_var})" if a.xi_var else a.var
    return pre, f"{fmt_matlab_num(a.params['a'])} * s"


def _cfun_kuramoto(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    pre = f"sin({a.var} - {a.xi_var})" if a.xi_var else f"sin({a.var})"
    return pre, f"{fmt_matlab_num(p['a'] * p['inv_N'])} * s"


def _cfun_tanh(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    return (
        f"{fmt_matlab_num(p['a'])} * (1.0 + tanh(({fmt_matlab_num(p['b'])} * {a.var} - "
        f"{fmt_matlab_num(p['midpoint'])}) / {fmt_matlab_num(p['sigma'])}))"
    ), "s"


def _cfun_sigmoidal_jr(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    x0, x1 = f"{a.var}0", f"{a.var}1"
    return (
        f"{fmt_matlab_num(p['cmin'])} + {fmt_matlab_num(p['cmax'] - p['cmin'])} ./ "
        f"(1.0 + exp({fmt_matlab_num(p['r'])} * ({fmt_matlab_num(p['midpoint'])} - ({x0} - {x1}))))"
    ), f"{fmt_matlab_num(p['a'])} * s"


def _cfun_sigmoidal_jr_legacy(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    return (
        f"{fmt_matlab_num(p['a'] * 2.0 * p['e0'])} ./ "
        f"(1.0 + exp({fmt_matlab_num(p['r'])} * ({fmt_matlab_num(p['v0'])} - {a.var})))"
    ), "s"


def _cfun_presigmoidal_static(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    return (
        f"{fmt_matlab_num(p['H'])} * ({fmt_matlab_num(p['Q'])} + tanh({fmt_matlab_num(p['G'])} * "
        f"({fmt_matlab_num(p['P'])} * {a.var} - {fmt_matlab_num(p['theta'])})))"
    ), "s"


def _cfun_presigmoidal_dynamic(a: _CouplingArg) -> Tuple[str, str]:
    p = a.params
    x0, x1 = f"{a.var}0", f"{a.var}1"
    if not p["globalT"]:
        thr = x1
    elif a.mm:
        thr = f"sum(sum({x1} .* {a.global_mask}, 1), 2) / sum({a.global_mask}(:))"
    else:
        thr = f"mean({x1}({a.global_mask}))"
    return (
        f"{fmt_matlab_num(p['H'])} * ({fmt_matlab_num(p['Q'])} + tanh({fmt_matlab_num(p['G'])} * "
        f"({fmt_matlab_num(p['P'])} * {x0} - {thr})))"
    ), "s"


_CFUN_HANDLERS: Dict[str, Callable[[_CouplingArg], Tuple[str, str]]] = {
    "Identity": _cfun_identity,
    "Linear": _cfun_linear,
    "Scaling": _cfun_scaling,
    "Sigmoidal": _cfun_sigmoidal,
    "Difference": _cfun_difference,
    "Kuramoto": _cfun_kuramoto,
    "HyperbolicTangent": _cfun_tanh,
    "SigmoidalJansenRit": _cfun_sigmoidal_jr,
    "SigmoidalJansenRitLegacy": _cfun_sigmoidal_jr_legacy,
    "PreSigmoidalStatic": _cfun_presigmoidal_static,
    "PreSigmoidalDynamic": _cfun_presigmoidal_dynamic,
}


def _matlab_coupling_expr(
    cfun: Dict[str, Any],
    var: str,
    xi_var: Optional[str] = None,
    global_mask: Optional[str] = None,
    mm: bool = False,
) -> Tuple[str, str]:
    k = cfun["kind"]
    handler = _CFUN_HANDLERS.get(k)
    if handler is None:
        raise NotImplementedError(f"matlab_ref: coupling {k!r} is not implemented")
    return handler(_CouplingArg(cfun["params"], var, xi_var, global_mask, mm))


def _emit_dfun_unpack(lines: List[str], s: Dict[str, Any], mm: bool) -> None:
    for sv_i, sv_name in enumerate(s["svars"]):
        lines.append(
            f"        {sv_name} = x_in(:, :, {sv_i + 1});" if mm else f"        {sv_name} = x_in(:, {sv_i + 1});"
        )
    for c_i, ct_name in enumerate(s["coupling_terms"]):
        if len(s["cvar"]) == 1:
            lines.append(f"        {ct_name} = c_in;")
        elif mm:
            lines.append(f"        {ct_name} = c_in(:, :, {c_i + 1});")
        else:
            lines.append(f"        {ct_name} = c_in(:, {c_i + 1});")


def _emit_dfun_local_coupling(ctx: SimpleNamespace, s: Dict[str, Any], scalar_names: Set[str]) -> None:
    if s["lc_mat"] is None:
        return
    lines, mm, sn = ctx.lines, ctx.mm, s["name"]

    def _sv_col(idx: int) -> str:
        return f"x_in(:, :, {idx + 1})" if mm else f"x_in(:, {idx + 1})"

    for ci, src_spec in enumerate(s["lc_sources"]):
        if src_spec[0] == "svar":
            src_e = _sv_col(src_spec[1])
        elif src_spec[0] == "diff":
            src_e = f"({_sv_col(src_spec[1])} - {_sv_col(src_spec[2])})"
        elif src_spec[0] == "larter_qv":
            src_e = f"(0.5 * QV_max * (1.0 + tanh(({_sv_col(0)} - VT) ./ d_V)))"
        else:
            raise NotImplementedError(src_spec)
        lines.append(f"        lc_{ci} = LC_{sn} * {src_e};")
    for ci, expr_add in s["lc_wiring"].get("add_cvar", {}).items():
        ct_name = s["coupling_terms"][ci] if ci < len(s["coupling_terms"]) else f"c_{ci}"
        m_add, nw, _ = py_expr_to_matlab(expr_add, scalar_names=scalar_names)
        ctx.uses_where = ctx.uses_where or nw
        lines.append(f"        {ct_name} = {ct_name} + {m_add};")
    for pname, expr_add in s["lc_wiring"].get("add_param", {}).items():
        m_add, nw, _ = py_expr_to_matlab(expr_add, scalar_names=scalar_names)
        ctx.uses_where = ctx.uses_where or nw
        scalar_names.discard(pname)
        lines.append(f"        {pname} = {pname} + {m_add};")


def _emit_dfun_combined(lines: List[str], s: Dict[str, Any]) -> None:
    if not s["is_combined"]:
        return
    sn, n_m = s["name"], s["n_modes"]
    for ct in s["coupling_terms"]:
        lines.append(f"        {ct} = repmat(sum({ct}, 2), 1, {n_m});")
    for dn, _ in s["derived_vecs"]:
        lines.append(f"        {dn} = M_{sn}_{dn};")
    for op_name, op_mat, op_sv in s["derived_ops"]:
        lines.append(f"        {op_name} = {op_sv} * M_{sn}_{op_mat};")


def _emit_dfun_return(
    ctx: SimpleNamespace,
    s: Dict[str, Any],
    scalar_names: Set[str],
    helper_names: Set[str],
) -> None:
    lines, mm = ctx.lines, ctx.mm
    n_nd, n_m = s["n"], s["n_modes"]
    dfun_exprs = []
    bcast_sz = f"{n_nd}, {n_m}" if mm else "size(x_in, 1), 1"
    for sv_k in s["svars"]:
        me, nw, u_arr = py_expr_to_matlab(s["dfuns"][sv_k], scalar_names=scalar_names, helper_names=helper_names)
        ctx.uses_where = ctx.uses_where or nw
        if not u_arr:
            me = f"repmat({me}, {bcast_sz})"
        dfun_exprs.append((sv_k, me))

    if len(dfun_exprs) == 1:
        lines.append(f"        dx_ = {dfun_exprs[0][1]};")
        return
    open_tok = "        dx_ = cat(3, ..." if mm else "        dx_ = [ ..."
    close_tok = "        );" if mm else "        ];"
    lines.append(open_tok)
    for idx_d, (sv_k, me) in enumerate(dfun_exprs):
        comma = "," if idx_d < len(dfun_exprs) - 1 else " "
        lines.append(f"            {me}{comma} ...  % d{sv_k}")
    lines.append(close_tok)


def _emit_subnet_dfun(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    lines, data_expr, mm = ctx.lines, ctx._data_expr, ctx.mm
    sn, n_nd, n_m = s["name"], s["n"], s["n_modes"]
    if s["nn"] is not None:
        lines.extend(_emit_nn_dfun_matlab(ctx, s, mm))
        return
    lines += ["", f"    function dx_ = {sn}_dfun(x_in, c_in)"]
    _emit_dfun_unpack(lines, s, mm)
    p_lines, scalar_names = _pack_matlab_param_lines(
        s["params"], data_expr, sn, indent=_IND8, n_nodes=n_nd, n_modes=n_m, mm=mm
    )
    lines.extend(p_lines)
    for ck, cv in s["consts"].items():
        lines.append(f"        {ck} = {fmt_matlab_num(cv)};")
        scalar_names.add(ck)
    _emit_dfun_local_coupling(ctx, s, scalar_names)
    _emit_dfun_combined(lines, s)

    helper_names = {hn for hn, _, _ in s["helpers"]}
    for hn, hargs, hbody in s["helpers"]:
        arg_list = [a.strip() for a in hargs.split(",") if a.strip()]
        mh_body, nw, _ = py_expr_to_matlab(hbody, scalar_names=scalar_names, helper_names=helper_names)
        ctx.uses_where = ctx.uses_where or nw
        lines.append(f"        function out_h = {hn}({', '.join(arg_list)}), out_h = {mh_body}; end")
    for ik, iv in s["intermediates"]:
        mi_expr, nw, u_arr = py_expr_to_matlab(iv, scalar_names=scalar_names, helper_names=helper_names)
        ctx.uses_where = ctx.uses_where or nw
        if not u_arr and ik not in s["svars"]:
            scalar_names.add(ik)
        lines.append(f"        {ik} = {mi_expr};")
    _emit_dfun_return(ctx, s, scalar_names, helper_names)
    lines.append(_END_INDENT)


def _emit_subnet_clip(lines: List[str], s: Dict[str, Any], mm: bool) -> None:
    if not (s["bounds"] or s["clamps"]):
        return
    sn = s["name"]
    lines += ["", f"    function x_out = {sn}_clip(x_in)", "        x_out = x_in;"]
    for sv_i, (lo, hi) in s["bounds"].items():
        col = f"x_out(:, :, {sv_i + 1})" if mm else f"x_out(:, {sv_i + 1})"
        if lo is not None and hi is not None:
            lines.append(f"        {col} = min(max({col}, {fmt_matlab_num(lo)}), {fmt_matlab_num(hi)});")
        elif lo is not None:
            lines.append(f"        {col} = max({col}, {fmt_matlab_num(lo)});")
        elif hi is not None:
            lines.append(f"        {col} = min({col}, {fmt_matlab_num(hi)});")
    for sv_i, cval in s["clamps"]:
        col = f"x_out(:, :, {sv_i + 1})" if mm else f"x_out(:, {sv_i + 1})"
        lines.append(f"        {col} = {fmt_matlab_scalar_or_col(cval)};")
    lines.append(_END_INDENT)


def _emit_subnet_gfun(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    if s["noise"] is None or s["noise"]["kind"] != "multiplicative":
        return
    lines, data_expr, sn = ctx.lines, ctx._data_expr, s["name"]
    lines += ["", f"    function g_ = {sn}_gfun(x_in)"]
    mp_lines, m_scalars = _pack_matlab_param_lines(
        [(k, np.array([v]), False) for k, v in s["noise"]["mul_params"].items()],
        data_expr,
        f"{sn}_gfun",
        indent=_IND8,
    )
    lines.extend(mp_lines)
    mg_expr, nw, _ = py_expr_to_matlab(
        s["noise"]["mul_expr"], scalar_names=m_scalars, rename={"x": "x_in"}
    )
    ctx.uses_where = ctx.uses_where or nw
    lines.extend([f"        g_ = {mg_expr};", _END_INDENT])


def _emit_one_stim_fn(
    ctx: SimpleNamespace,
    st: Dict[str, Any],
    comment: str,
    with_scale: bool,
) -> None:
    lines, data_expr = ctx.lines, ctx._data_expr
    lines += ["", f"    function val = {st['fn']}(t)  % {comment}"]
    st_lines, st_scalars = _pack_matlab_param_lines(
        [(k, np.array([v]), False) for k, v in st["params"].items()],
        data_expr,
        st["fn"],
        indent=_IND8,
    )
    lines.extend(st_lines)
    st_expr, nw, _ = py_expr_to_matlab(st["expr"], scalar_names=st_scalars | {"t"})
    ctx.uses_where = ctx.uses_where or nw
    sp_e = data_expr(f"SP_{st['fn']}", np.asarray(st["spatial"], dtype=np.float64).reshape(-1, 1))
    scale_prefix = ""
    if with_scale and not math.isclose(st["scale"], 1.0, rel_tol=0.0, abs_tol=0.0):
        scale_prefix = f"{fmt_matlab_num(st['scale'])} * "
    lines.extend([f"        val = {scale_prefix}{sp_e} * ({st_expr});", _END_INDENT])


def _emit_subnet_stimuli_fns(ctx: SimpleNamespace, s: Dict[str, Any]) -> None:
    for st in s["stimuli"]:
        _emit_one_stim_fn(ctx, st, f"{st['equation']} -> {','.join(st['target_names'])}", True)
    for st in s["state_stimuli"]:
        _emit_one_stim_fn(ctx, st, f"classic {st['equation']} state-derivative stimulus", False)


def _gather_call_expr(
    ctx: SimpleNamespace,
    p: Dict[str, Any],
    sv: int,
    per_stage: bool,
) -> str:
    mm = ctx.mm
    tag, src_s, cfun = p["tag"], p["src"], p["cfun"]
    src_sn, nt_w = src_s["name"], p["W"].shape[0]
    h_pfx = f"H_roi_{src_sn}" if p["src_roi"] else f"H_{src_sn}"
    h_var = f"{h_pfx}_{sv + 1}"
    mm_lit = "true" if mm else "false"
    if p["delay_interp"] != "nearest" and p["L"] is not None:
        ctx.uses_substep = True
        st_args = f"stage2, xi_{src_sn}" if per_stage else "false, []"
        return (
            f"gather_substep({h_var}, L_{tag}, {fmt_matlab_num(p['cv'])}, "
            f"{fmt_matlab_num(src_s['dt'])}, step_, pad, '{p['delay_interp']}', {st_args}, {sv + 1}, {mm_lit})"
        )
    if p["kind"] == "inter" and src_s["K"] > 1:
        ctx.uses_cross_dt = True
        return f"gather_cross_dt({h_var}, D_{tag}, step_, {src_s['K']}, pad)"
    if per_stage:
        ctx.uses_per_stage = True
        return f"gather_per_stage({h_var}, D_{tag}, step_, xi_{src_sn}, {sv + 1}, {mm_lit}, stage2, pad)"
    step_loc = f"floor((step_ - 1) / {src_s['K']}) + 1" if src_s["K"] > 1 else "step_"
    if p["L"] is not None:
        ctx.uses_gather = True
        return f"gather_delay({h_var}, D_{tag}, {step_loc}, pad)"
    if cfun["has_pre"] or mm:
        if mm:
            return f"repmat({h_var}(pad + {step_loc} - 1, :, :), [{nt_w}, 1, 1])"
        return f"repmat({h_var}(pad + {step_loc} - 1, :), {nt_w}, 1)"
    return f"{h_var}(pad + {step_loc} - 1, :).'"


def _emit_proj_presig_classic(ctx: SimpleNamespace, p: Dict[str, Any], per_stage: bool) -> None:
    lines, mm = ctx.lines, ctx.mm
    tag, tgt_s, cfun = p["tag"], p["tgt"], p["cfun"]
    nt_w, nmt, n_tc = p["W"].shape[0], tgt_s["n_modes"], len(tgt_s["cvar"])
    cp = cfun["params"]
    sc0, sc1 = p["src_cvars"][0], p["src_cvars"][1]
    g0 = _gather_call_expr(ctx, p, sc0, per_stage)
    g1 = _gather_call_expr(ctx, p, sc1, per_stage)
    thr_line = "        thr = x1(:, 1);" if cp["globalT"] else "        thr = x1;"
    lines.extend([
        f"        x0 = {g0}; x1 = {g1};",
        thr_line,
        f"        A = {fmt_matlab_num(cp['H'])} * ({fmt_matlab_num(cp['Q'])} + "
        f"tanh({fmt_matlab_num(cp['G'])} * ({fmt_matlab_num(cp['P'])} * x0 - thr)));",
    ])
    if mm:
        col2 = (
            "        out(:, :, 2) = reshape(mean(diag(A)), 1, 1);"
            if cp["globalT"]
            else "        for d_i = 1:size(A, 3), out(:, d_i, 2) = diag(A(:, :, d_i)); end"
        )
        lines.extend([
            f"        out = zeros({nt_w}, {nmt}, {n_tc});",
            f"        out(:, :, 1) = reshape(sum(W_{tag} .* A, 2), {nt_w}, {nmt});",
            col2,
        ])
    else:
        col2 = "        out(:, 2) = mean(diag_A);" if cp["globalT"] else "        out(:, 2) = diag_A;"
        lines.extend([
            f"        out = zeros({nt_w}, {n_tc});",
            f"        out(:, 1) = sum(W_{tag} .* A, 2);",
            "        diag_A = diag(A);",
            col2,
        ])


def _build_proj_xi_expr(p: Dict[str, Any], tgt_x_name: str, tsc: int, mm: bool) -> str:
    if not mm:
        return f"{tgt_x_name}(:, {tsc + 1})"
    nt_w = p["W"].shape[0]
    nms, nmt = p["src"]["n_modes"], p["tgt"]["n_modes"]
    if nms == nmt:
        return f"reshape({tgt_x_name}(:, :, {tsc + 1}), {nt_w}, 1, {nmt})"
    idx_m = fmt_matlab_indices_1based([m if m < nmt else 0 for m in range(nms)])
    return f"reshape({tgt_x_name}(:, {idx_m}, {tsc + 1}), {nt_w}, 1, {nms})"


def _emit_proj_channel_assign(
    lines: List[str],
    expr_fin: str,
    single_out: bool,
    mm: bool,
    tc: int,
) -> None:
    if single_out:
        lines.append(f"        out = {expr_fin};")
    elif mm:
        lines.append(f"        out(:, :, {tc + 1}) = out(:, :, {tc + 1}) + {expr_fin};")
    else:
        lines.append(f"        out(:, {tc + 1}) = out(:, {tc + 1}) + {expr_fin};")


def _emit_proj_channel_gather(
    ctx: SimpleNamespace,
    p: Dict[str, Any],
    sc_list: List[int],
    tsc: int,
    tgt_x_name: str,
    per_stage: bool,
) -> Tuple[str, str]:
    lines, mm, tag, cfun = ctx.lines, ctx.mm, p["tag"], p["cfun"]
    if cfun["collapses"]:
        for idx_c, sc in enumerate(sc_list):
            lines.append(f"        xj{idx_c} = {_gather_call_expr(ctx, p, sc, per_stage)};")
        return _matlab_coupling_expr(cfun, "xj", None, global_mask=f"(W_{tag} ~= 0)", mm=mm)
    lines.append(f"        xj = {_gather_call_expr(ctx, p, sc_list[0], per_stage)};")
    xi_s = _build_proj_xi_expr(p, tgt_x_name, tsc, mm) if cfun.get("needs_xi") else None
    return _matlab_coupling_expr(cfun, "xj", xi_s, mm=mm)


def _emit_proj_channel(
    ctx: SimpleNamespace,
    p: Dict[str, Any],
    channel: Tuple[Any, int, int, float],
    single_out: bool,
    tgt_x_name: str,
    per_stage: bool,
) -> None:
    lines, mm = ctx.lines, ctx.mm
    tag, cfun = p["tag"], p["cfun"]
    nt_w, nms = p["W"].shape[0], p["src"]["n_modes"]
    out_n = nt_w if p["tgt_roi"] else p["tgt"]["n"]
    sc_list, tc, tsc, ts = channel

    if not cfun["collapses"] and p["L"] is None and not cfun["has_pre"] and not mm:
        lines.append(f"        s = W_{tag} * {_gather_call_expr(ctx, p, sc_list[0], per_stage)};")
        _, post_s = _matlab_coupling_expr(cfun, "s", mm=mm)
        scale_tot = p["scale"] * ts * float(p["mode_map"][0, 0])
        expr_fin = _apply_scale_and_mm(post_s, scale_tot, False, tag)
        _emit_proj_channel_assign(lines, expr_fin, single_out, False, tc)
        return

    pre_s, post_s = _emit_proj_channel_gather(ctx, p, sc_list, tsc, tgt_x_name, per_stage)
    pre_rhs = pre_s if pre_s == "xj" else f"({pre_s})"
    if mm:
        lines.append(f"        s = reshape(sum(W_{tag} .* {pre_rhs}, 2), {out_n}, {nms});")
    else:
        lines.append(f"        s = sum(W_{tag} .* {pre_rhs}, 2);")
    scale_tot = p["scale"] * ts * (1.0 if mm else float(p["mode_map"][0, 0]))
    expr_fin = _apply_scale_and_mm(post_s, scale_tot, not p["mm_trivial"], tag)
    _emit_proj_channel_assign(lines, expr_fin, single_out, mm, tc)


def _emit_proj_channels_body(ctx: SimpleNamespace, p: Dict[str, Any], per_stage: bool) -> None:
    lines, mm = ctx.lines, ctx.mm
    tag, tgt_s, cfun = p["tag"], p["tgt"], p["cfun"]
    nt_w, nmt, n_tc = p["W"].shape[0], tgt_s["n_modes"], len(tgt_s["cvar"])
    out_n = nt_w if p["tgt_roi"] else tgt_s["n"]
    if len(p["channels"]) == 1 and n_tc == 1 and not cfun["has_pre"] and not mm and p["L"] is None:
        sc = p["channels"][0][0][0]
        ts = p["channels"][0][3]
        lines.append(f"        s = W_{tag} * {_gather_call_expr(ctx, p, sc, per_stage)};")
        _, post_s = _matlab_coupling_expr(cfun, "s", mm=mm)
        val_e = _apply_scale_and_mm(post_s, p["scale"] * ts * float(p["mode_map"][0, 0]), False, tag)
        lines.append(f"        out = {val_e};")
        return

    single_out = len(p["channels"]) == 1 and n_tc == 1
    if not single_out:
        lines.append(f"        out = zeros({out_n}, {nmt}, {n_tc});" if mm else f"        out = zeros({out_n}, {n_tc});")
    tgt_x_name = f"x_{tgt_s['name']}"
    if cfun.get("needs_xi") and p["tgt_roi"]:
        ctx.uses_pool = True
        lines.append(f"        x_tgt_roi = pool_to_rois({tgt_x_name}, RM_{tgt_s['name']}, {tgt_s['n_rois']});")
        tgt_x_name = "x_tgt_roi"
    for ch in p["channels"]:
        _emit_proj_channel(ctx, p, ch, single_out, tgt_x_name, per_stage)


def _emit_projection_fn(ctx: SimpleNamespace, p: Dict[str, Any], per_stage: bool) -> None:
    lines, mm = ctx.lines, ctx.mm
    tag, src_sn, tgt_sn, cfun = p["tag"], p["src"]["name"], p["tgt"]["name"], p["cfun"]
    args = ["step_"]
    if cfun.get("needs_xi"):
        args.append(f"x_{tgt_sn}")
    if per_stage:
        args += ["stage2", f"xi_{src_sn}"]

    lines += ["", f"    function out = proj_{tag}({', '.join(args)})"]
    if cfun["kind"] == "PreSigmoidalClassicDynamic":
        _emit_proj_presig_classic(ctx, p, per_stage)
    else:
        _emit_proj_channels_body(ctx, p, per_stage)
    if p["tgt_roi"]:
        lines.append(f"        out = out(RM_{tgt_sn}, :, :);" if mm else f"        out = out(RM_{tgt_sn}, :);")
    lines.append(_END_INDENT)


def _obs_expr_for_subnet(s: Dict[str, Any], mm: bool, preserve_modes: bool) -> str:
    idx_s = fmt_matlab_indices_1based(s["voi_indices"])
    if not mm:
        return f"{s['name']}_(:, {idx_s})"
    if preserve_modes:
        return f"{s['name']}_(:, :, {idx_s})"
    return f"reshape(sum({s['name']}_(:, :, {idx_s}), 2), {s['n']}, {len(s['voi_indices'])})"


def _emit_observe_fn(ctx: SimpleNamespace) -> None:
    lines, net, subs, mons, mm = ctx.lines, ctx.net, ctx.subs, ctx.mons, ctx.mm
    has_state_mon = any(m["kind"] not in _AFF_MON_KINDS for m in mons)
    if not (mons and has_state_mon) or (len(subs) == 1 and not net["merged"]):
        return
    s_args = ", ".join(f"{s['name']}_" for s in subs)
    lines += ["", f"    function y = observe({s_args})"]
    pm = net["preserve_modes_in_obs"]
    if net["merged"]:
        lines.append(f"        y = zeros({ctx.n_nodes_out}, {ctx.n_voi_out});")
        for s in subs:
            lines.append(f"        y({fmt_matlab_indices_1based(s['node_indices'])}, :) = {_obs_expr_for_subnet(s, mm, pm)};")
    elif net["all_same_voi"]:
        lines.append(f"        y = [{'; '.join(_obs_expr_for_subnet(s, mm, pm) for s in subs)}];")
    else:
        lines.append(f"        y = zeros({ctx.n_nodes_out}, {ctx.n_voi_out});")
        r0 = c0 = 0
        for s in subs:
            nv, nn = len(s["voi"]), s["n"]
            lines.append(f"        y({c0 + 1}:{c0 + nn}, {r0 + 1}:{r0 + nv}) = {_obs_expr_for_subnet(s, mm, pm)};")
            r0 += nv
            c0 += nn
    lines.append(_END_INDENT)


def _emit_observe_coupling_merged(
    lines: List[str],
    subs: List[Dict[str, Any]],
    mm: bool,
    all_same_modes: bool,
    dims: Tuple[int, int, int],
) -> None:
    c_nn_tot, max_nm, c_nv_tot = dims
    lines.append(f"        y = zeros({c_nn_tot}, {max_nm}, {c_nv_tot});" if mm else f"        y = zeros({c_nn_tot}, {c_nv_tot});")
    for s in subs:
        idx_s = fmt_matlab_indices_1based(s["node_indices"])
        if mm:
            m_sl = f", 1:{s['n_modes']}" if not all_same_modes else ", :"
            lines.append(f"        y({idx_s}{m_sl}, :) = c_{s['name']}_;")
        else:
            lines.append(f"        y({idx_s}, :) = c_{s['name']}_;")


def _emit_observe_coupling_block(
    lines: List[str],
    subs: List[Dict[str, Any]],
    mm: bool,
    all_same_modes: bool,
    same_cv: bool,
    dims: Tuple[int, int, int],
) -> None:
    c_nn_tot, max_nm, c_nv_tot = dims
    lines.append(f"        y = zeros({c_nn_tot}, {max_nm}, {c_nv_tot});" if mm else f"        y = zeros({c_nn_tot}, {c_nv_tot});")
    r0 = c0 = 0
    for s in subs:
        nv, nn = len(s["cvar"]), s["n"]
        if mm:
            m_sl = f", 1:{s['n_modes']}" if not all_same_modes else ", :"
            cv_sl = ", :" if same_cv else f", {r0 + 1}:{r0 + nv}"
            lines.append(f"        y({c0 + 1}:{c0 + nn}{m_sl}{cv_sl}) = c_{s['name']}_;")
        else:
            lines.append(f"        y({c0 + 1}:{c0 + nn}, {r0 + 1}:{r0 + nv}) = c_{s['name']}_;")
        if not same_cv:
            r0 += nv
        c0 += nn


def _emit_observe_coupling_fn(ctx: SimpleNamespace) -> None:
    lines, net, subs, mons, mm = ctx.lines, ctx.net, ctx.subs, ctx.mons, ctx.mm
    if not any(m["kind"] in _AFF_MON_KINDS for m in mons):
        return
    c_args = ", ".join(f"c_{s['name']}_" for s in subs)
    lines += ["", f"    function y = observe_coupling({c_args})"]
    cvar_counts = {len(s["cvar"]) for s in subs}
    all_same_modes = len({s["n_modes"] for s in subs}) == 1
    max_nm = max(s["n_modes"] for s in subs)
    same_cv = len(cvar_counts) == 1
    c_nv_tot = len(subs[0]["cvar"]) if same_cv else sum(len(s["cvar"]) for s in subs)
    c_nn_tot = (
        max(ix for s in subs for ix in s["node_indices"]) + 1
        if net["merged"]
        else sum(s["n"] for s in subs)
    )
    dims = (c_nn_tot, max_nm, c_nv_tot)
    if len(subs) == 1:
        lines.append(f"        y = c_{subs[0]['name']}_;")
    elif net["merged"] and same_cv:
        _emit_observe_coupling_merged(lines, subs, mm, all_same_modes, dims)
    elif same_cv and (not mm or all_same_modes):
        c_stack = "; ".join(f"c_{s['name']}_" for s in subs)
        lines.append(f"        y = [{c_stack}];")
    else:
        _emit_observe_coupling_block(lines, subs, mm, all_same_modes, same_cv, dims)
    lines.append(_END_INDENT)


def _emit_hrf_fns(ctx: SimpleNamespace) -> None:
    lines, data_expr = ctx.lines, ctx._data_expr
    for m in ctx.all_mons:
        if m["kind"] != "Bold":
            continue
        pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
        lines += ["", f"    function val = hrf_{pfx}(t)  % {m['hrf_name']}, t in seconds"]
        h_lines, h_scalars = _pack_matlab_param_lines(
            [(k, np.array([v]), False) for k, v in m["hrf_params"].items()],
            data_expr,
            f"hrf_{pfx}",
            indent=_IND8,
        )
        lines.extend(h_lines)
        h_expr, nw, _ = py_expr_to_matlab(m["hrf_expr"], scalar_names=h_scalars)
        ctx.uses_where = ctx.uses_where or nw
        lines.extend([f"        val = {h_expr};", _END_INDENT])


def _emit_nested_domain_functions(ctx: SimpleNamespace) -> None:
    """Emit nested model dfuns, clip/gfun helpers, stimuli, projections, observe, hrf."""
    per_stage = ctx.net["coupling_schedule"] == "per_stage"
    ctx.lines += ["", "    % --- Models, stimuli, and projections ---"]
    for s in ctx.subs:
        _emit_subnet_dfun(ctx, s)
        _emit_subnet_clip(ctx.lines, s, ctx.mm)
        _emit_subnet_gfun(ctx, s)
        _emit_subnet_stimuli_fns(ctx, s)
    for p in ctx.projs:
        _emit_projection_fn(ctx, p, per_stage)
    _emit_observe_fn(ctx)
    _emit_observe_coupling_fn(ctx)
    _emit_hrf_fns(ctx)
    ctx.lines.append("end")


def _apply_scale_and_mm(val: str, scale_tot: float, use_mm: bool, tag: str) -> str:
    core = f"({val}) * MM_{tag}" if use_mm else val
    if math.isclose(scale_tot, 1.0, rel_tol=0.0, abs_tol=0.0):
        return core
    if any(op in core for op in (" + ", " - ")) or core.startswith("("):
        return f"{fmt_matlab_num(scale_tot)} * ({core})"
    return f"{fmt_matlab_num(scale_tot)} * {core}"


def _integrator_opt_signature(ctx: SimpleNamespace) -> Tuple[str, List[str]]:
    opt_params = [p for p, flag in (("nz", ctx.has_nz), ("clip", ctx.has_clip), ("sd", ctx.has_sd)) if flag]
    sig_tail = "".join(f", {p}" for p in opt_params)
    default_tpls = {
        "nz": "    if nargin < {pos} || isempty(nz), nz = 0.0; end",
        "clip": "    if nargin < {pos}, clip = []; end",
        "sd": "    if nargin < {pos} || isempty(sd), sd = 0.0; end",
    }
    defaults = [default_tpls[p].format(pos=pos) for pos, p in enumerate(opt_params, start=5)]
    return sig_tail, defaults


def _emit_rk4_step(ctx: SimpleNamespace, sig_tail: str, defaults: List[str], sd_t: str) -> None:
    if "rk4" not in ctx.used_integs:
        return
    block = ["", f"function y = rk4_step(f, x, c, dt{sig_tail})", *defaults, _K1_STMT]
    if ctx.has_clip:
        block.extend([
            "    x2 = x + 0.5 * dt * k1; if ~isempty(clip), x2 = clip(x2); end; k2 = f(x2, c);",
            "    x3 = x + 0.5 * dt * k2; if ~isempty(clip), x3 = clip(x3); end; k3 = f(x3, c);",
            "    x4 = x + dt * k3;       if ~isempty(clip), x4 = clip(x4); end; k4 = f(x4, c);",
        ])
    else:
        block.extend([
            "    k2 = f(x + 0.5 * dt * k1, c);",
            "    k3 = f(x + 0.5 * dt * k2, c);",
            "    k4 = f(x + dt * k3, c);",
        ])
    block.append(f"    y = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4){sd_t};")
    if ctx.has_clip:
        block.append(_CLIP_Y_STMT)
    block.append("end")
    ctx.lines.extend(block)


def _emit_identity_step(ctx: SimpleNamespace, sig_tail: str, defaults: List[str]) -> None:
    if "identity" not in ctx.used_integs:
        return
    block = [
        "",
        f"function y = identity_step(f, x, c, dt{sig_tail})",
        *defaults,
        "    y = f(x, c)" + (" + sd" if ctx.has_sd else "") + ";",
    ]
    if ctx.has_clip:
        block.append(_CLIP_Y_STMT)
    block.append("end")
    ctx.lines.extend(block)


def _emit_euler_step(ctx: SimpleNamespace, sig_tail: str, defaults: List[str], sd_t: str, nz_t: str) -> None:
    if "euler" not in ctx.used_integs:
        return
    block = [
        "",
        f"function y = euler_step(f, x, c, dt{sig_tail})",
        *defaults,
        f"    y = x + dt * f(x, c){sd_t}{nz_t};",
    ]
    if ctx.has_clip:
        block.append(_CLIP_Y_STMT)
    block.append("end")
    ctx.lines.extend(block)


def _emit_heun_step(ctx: SimpleNamespace, sig_tail: str, defaults: List[str], sd_t: str, nz_t: str) -> None:
    if "heun" not in ctx.used_integs:
        return
    block = [
        "",
        f"function y = heun_step(f, x, c, dt{sig_tail})",
        *defaults,
        _K1_STMT,
        f"    x1 = x + dt * k1{sd_t}{nz_t};",
    ]
    if ctx.has_clip:
        block.append("    if ~isempty(clip), x1 = clip(x1); end")
    block.append(f"    y = x + 0.5 * dt * (k1 + f(x1, c)){sd_t}{nz_t};")
    if ctx.has_clip:
        block.append(_CLIP_Y_STMT)
    block.append("end")
    ctx.lines.extend(block)


def _assign_bw_fn_names(all_mons: List[Dict[str, Any]]) -> Dict[Tuple[Tuple[str, float], ...], str]:
    bw_fns: Dict[Tuple[Tuple[str, float], ...], str] = {}
    for m in all_mons:
        if m["kind"] == "BalloonWindkessel":
            bw_key = tuple(sorted(m["bw_params"].items()))
            if bw_key not in bw_fns:
                bw_fns[bw_key] = "bw_step_10ms" if not bw_fns else f"bw_step_10ms_{len(bw_fns) + 1}"
            m["bw_fn"] = bw_fns[bw_key]
    return bw_fns


def _emit_local_library_functions(ctx: SimpleNamespace) -> None:
    """Append stateless MATLAB/Octave helper functions actually needed by this run."""
    sig_tail, defaults = _integrator_opt_signature(ctx)
    nz_t = " + nz" if ctx.has_nz else ""
    sd_t = " + dt * sd" if ctx.has_sd else ""
    _emit_rk4_step(ctx, sig_tail, defaults, sd_t)
    _emit_identity_step(ctx, sig_tail, defaults)
    _emit_euler_step(ctx, sig_tail, defaults, sd_t, nz_t)
    _emit_heun_step(ctx, sig_tail, defaults, sd_t, nz_t)

    for bw_key, fn_name in _assign_bw_fn_names(ctx.all_mons).items():
        ctx.lines += ["", bw_step_template(fn_name, dict(bw_key))]

    snippets = (
        (ctx.uses_gather or ctx.uses_per_stage, _GATHER_DELAY_CODE),
        (ctx.uses_per_stage, _GATHER_PER_STAGE_CODE),
        (ctx.uses_cross_dt, _GATHER_CROSS_DT_CODE),
        (ctx.uses_substep, _GATHER_SUBSTEP_CODE),
        (ctx.uses_pool, _POOL_CODE),
        (ctx.uses_where, _TVB_WHERE_CODE),
        (ctx.uses_mt, _MT_PRNG_CODE),
        (ctx.uses_philox, _PHILOX_CODE),
    )
    for flag, code in snippets:
        if flag:
            ctx.lines += ["", code]


def _sanitize_network_names(
    net: Dict[str, Any],
    default_stem: str,
) -> Tuple[Dict[str, str], Dict[str, Tuple[int, int, int]]]:
    used_names: Set[str] = {default_stem}
    field_map: Dict[str, str] = {}
    subnet_shapes: Dict[str, Tuple[int, int, int]] = {}
    for s in net["subnets"]:
        mat_sn = sanitize_matlab_ident(s["name"], used_names)
        s["name"] = mat_sn
        field_map[s["orig_name"]] = mat_sn
        subnet_shapes[mat_sn] = (len(s["svars"]), s["n"], s["n_modes"])
        for st in s["stimuli"] + s["state_stimuli"]:
            st["fn"] = sanitize_matlab_ident(st["fn"], used_names)
    for p in net["projections"]:
        p["tag"] = f"p{p['idx']}_{p['src']['name']}_{p['tgt']['name']}"
    return field_map, subnet_shapes


def _insert_sidecar_loader(
    ctx: SimpleNamespace,
    sidecar_path: Optional[Union[str, os.PathLike]],
) -> Tuple[Optional[Path], Optional[str], Optional[str]]:
    if not ctx.sidecar:
        return None, None, None
    sc_p: Optional[Path] = None
    sidecar_name: Optional[str] = None
    placeholder_used: Optional[str] = None
    if sidecar_path is not None:
        sc_p = Path(sidecar_path)
        sc_lit = repr(sc_p.name)
        sidecar_name = sc_p.name
    else:
        sc_lit = ctx.sidecar_placeholder
        placeholder_used = ctx.sidecar_placeholder
    loader = [
        "",
        "    script_dir = fileparts(mfilename('fullpath'));",
        f"    DATA = load(fullfile(script_dir, {sc_lit}));",
    ]
    ctx.lines[ctx.sidecar_insert_idx : ctx.sidecar_insert_idx] = loader
    return sc_p, sidecar_name, placeholder_used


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
    numpy_rng: bool = False,
) -> GeneratedMatlabScript:
    """Emit a compact, standalone MATLAB/Octave float64 function file for a simulator."""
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

    all_mons = net["monitors"] + net["local_monitors"]
    _assign_bw_fn_names(all_mons)

    default_stem = _default_func_name(net)
    subs, projs = net["subnets"], net["projections"]
    mm = bool(net["any_multimode"])
    field_map, subnet_shapes = _sanitize_network_names(net, default_stem)

    sidecar: Dict[str, np.ndarray] = {}
    sidecar_placeholder = "__TVB_MAT_SIDECAR__"
    func_placeholder = "__TVB_FUNC_NAME__"

    def _data_expr(key: str, arr: np.ndarray) -> str:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        if max(a.shape) > inline_limit:
            safe_k = sanitize_matlab_ident(key, set())
            sidecar[safe_k] = np.ascontiguousarray(a, dtype=np.float64)
            return f"DATA.{safe_k}"
        return fmt_matlab_mat(a, indent=8)

    ctx = SimpleNamespace(
        _data_expr=_data_expr,
        all_mons=all_mons,
        dt0=net["dt0"],
        emitted_native_rng=False,
        func_placeholder=func_placeholder,
        has_offtick_mt=False,
        include_main=include_main,
        initial_conditions=initial_conditions,
        lines=[],
        local_mons=net["local_monitors"],
        mm=mm,
        mons=net["monitors"],
        n_steps_res=net["n_steps"],
        net=net,
        numpy_rng=numpy_rng,
        projs=projs,
        sidecar=sidecar,
        sidecar_placeholder=sidecar_placeholder,
        subs=subs,
        uses_cross_dt=False,
        uses_gather=False,
        uses_mt=False,
        uses_per_stage=False,
        uses_philox=False,
        uses_pool=False,
        uses_substep=False,
        uses_where=False,
    )

    _emit_header(ctx)
    _emit_data_and_constants(ctx)
    _emit_runtime_setup(ctx)
    _emit_step_loop(ctx)
    _emit_outputs_and_save(ctx)
    _emit_nested_domain_functions(ctx)
    _emit_local_library_functions(ctx)

    sc_p, sidecar_name, placeholder_used = _insert_sidecar_loader(ctx, sidecar_path)
    text = "\n".join(ctx.lines) + "\n"
    if sidecar and sc_p is not None:
        from scipy.io import savemat

        sc_p.parent.mkdir(parents=True, exist_ok=True)
        savemat(sc_p, sidecar, format="5")

    return GeneratedMatlabScript(
        text,
        sidecar_data=sidecar,
        sidecar_placeholder=placeholder_used,
        sidecar_name=sidecar_name,
        func_placeholder=func_placeholder,
        default_name=f"{default_stem}.m",
        subnet_field_map=field_map,
        subnet_shapes=subnet_shapes,
        any_multimode=mm,
    )


def write(
    sim: Any,
    path: Union[str, os.PathLike] = "",
    initial_conditions: Optional[Sequence[np.ndarray]] = None,
    *,
    overwrite: bool = True,
    **emit_kwargs: Any,
) -> GeneratedMatlabScript:
    """Emit a standalone MATLAB/Octave function file and save it (defaulting to cwd)."""
    _ensure_configured(sim)
    ics = _resolve_ics_for_sim(sim, initial_conditions, None)
    script = emit(sim, initial_conditions=ics, **emit_kwargs)
    script.save(path, overwrite=overwrite)
    return script
