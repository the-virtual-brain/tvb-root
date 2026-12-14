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

import datetime
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ..numpy_ref._codegen_shared import (
    MODEL_SHORT_TAGS as _MODEL_SHORT_TAGS,
    camel_to_snake as _camel_to_snake,
    derive_model_stem,
)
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


def _emit_header(ctx: SimpleNamespace) -> None:
    """Emit MATLAB ``function`` signature, compact % header summary, and legacy switches."""
    net, subs, projs, mons, local_mons = ctx.net, ctx.subs, ctx.projs, ctx.mons, ctx.local_mons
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
    for s in subs:
        nz = s["noise"]
        if nz is not None:
            rng_label = nz["rng_mode"] if ctx.numpy_rng else "builtin"
            nt_lbl = f" ntau={nz['ntau']}" if nz["ntau"] > 0 else ""
            nz_d = f", {rng_label} {nz['kind']} nsig={nz['nsig_scalar']!r}{nt_lbl} seed={nz['seed']}"
        else:
            nz_d = ", deterministic"
        m_s = f" x {s['n_modes']}m" if s["n_modes"] > 1 else ""
        k_s = f" (K={s['K']})" if s["K"] > 1 else ""
        lc_s = ", local_coupling" if s["lc_mat"] is not None else ""
        changed = [f"{k}={fmt_matlab_scalar_or_col(v)}" for k, v, c in s["params"] if c]
        ch_s = f" changed=({', '.join(changed)})" if changed else ""
        ctx.lines.append(
            f"%   {s['orig_name']}: {s['model']}, {s['n']} nodes{m_s}, {s['integrator']} dt={s['dt']} ms{k_s}{lc_s}{nz_d}{ch_s}"
        )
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

    ctx.sidecar_insert_idx = len(ctx.lines)


def _format_ic_for_matlab(ic: np.ndarray, s: Dict[str, Any], mm: bool) -> np.ndarray:
    arr = np.asarray(ic, dtype=np.float64)
    n_sv, n_nd, n_m = len(s["svars"]), s["n"], s["n_modes"]
    if not mm:
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        return arr.reshape(n_sv, n_nd).T
    return np.transpose(arr.reshape(n_sv, n_nd, n_m), (1, 2, 0))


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
        sn = s["name"]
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
            nn = s["nn"]
            for i, (W, b) in enumerate(nn["layers"]):
                w_e = data_expr(f"NN_W{i}_{sn}", np.asarray(W, dtype=np.float64))
                b_e = data_expr(f"NN_b{i}_{sn}", np.asarray(b, dtype=np.float64).reshape(-1, 1))
                lines.append(f"    NN_W{i}_{sn} = {w_e}; NN_b{i}_{sn} = {b_e};")
            for key in ("in_mean", "in_inv_std", "out_scale", "out_bias"):
                if nn[key] is not None:
                    e = data_expr(f"NN_{key}_{sn}", np.asarray(nn[key], dtype=np.float64).reshape(-1, 1))
                    lines.append(f"    NN_{key.upper()}_{sn} = {e};")
            if nn["param_names"]:
                p_e = data_expr(f"NN_P_{sn}", np.asarray(nn["params"], dtype=np.float64))
                lines.append(f"    NN_P_{sn} = {p_e};")

    for p in projs:
        tag = p["tag"]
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

    # Monitor-specific static matrices (SpatialAverage / EEG / MEG / iEEG)
    for m in all_mons:
        pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
        if m["kind"] == "SpatialAverage":
            lines.append(f"    SM_{pfx} = {data_expr(f'SM_{pfx}', m['spatial_mean'])};")
        elif m["kind"] in ("Projection", "EEG", "MEG", "iEEG"):
            lines.append(f"    GAIN_{pfx} = {data_expr(f'GAIN_{pfx}', m['gain'])};")
            if m["ref_vec"] is not None:
                lines.append(f"    REF_{pfx} = {fmt_matlab_mat(m['ref_vec'].reshape(-1, 1), indent=8)};")

    if ctx.include_main and ctx.initial_conditions is not None:
        ic_entries = [
            f"'{s['name']}', {data_expr('IC_' + s['name'], _format_ic_for_matlab(ic, s, mm))}"
            for s, ic in zip(subs, ctx.initial_conditions)
        ]
        lines += [
            "",
            "    if nargin < 1 || isempty(initial_state)",
            f"        initial_state = struct({', '.join(ic_entries)});",
            "    end",
        ]


def _emit_runtime_setup(ctx: SimpleNamespace) -> None:
    """Initialize states, history rings, PRNGs/OU state, and monitor buffers."""
    lines, data_expr, net, subs, projs, mm = ctx.lines, ctx._data_expr, ctx.net, ctx.subs, ctx.projs, ctx.mm
    all_mons, mons = ctx.all_mons, ctx.mons

    lines += ["", "    % State, history rings, and PRNG setup", "    pad = MAX_DELAY + 3;"]
    for s in subs:
        sn = s["name"]
        n_sv, n_nd, n_m = len(s["svars"]), s["n"], s["n_modes"]
        sh_args = f"{n_nd}, {n_m}, {n_sv}" if mm else f"{n_nd}, {n_sv}"
        lines.append(f"    {sn} = reshape(double(initial_state.{sn}), {sh_args});")
        if mm:
            lines.append(f"    traj_{sn} = zeros(N_STEPS, {n_sv}, {n_nd}, {n_m});")
        else:
            lines.append(f"    traj_{sn} = zeros(N_STEPS, {n_sv}, {n_nd});")

        n_loc = f"floor(N_STEPS / {s['K']}) + 1" if s["K"] > 1 else "N_STEPS"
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
                if net["classic_prehistory"] is not None and sn == "classic":
                    ph = net["classic_prehistory"]
                    ci = s["cvar"].index(sv)
                    if mm:
                        ph_arr = np.asarray(ph[:, ci, :, :], dtype=np.float64)
                        lines.append(
                            f"    {h_var}(pad - {ph_arr.shape[0] - 1}:pad, :, :) = "
                            f"reshape({data_expr('PREHIST_' + sn + '_' + str(sv), ph_arr)}, {ph_arr.shape[0]}, {h_n}, {n_m});"
                        )
                    else:
                        ph_mat = ph[..., 0] if ph.ndim == 4 else ph
                        lines.append(
                            f"    {h_var}(pad - {ph_mat.shape[0] - 1}:pad, :) = "
                            f"{data_expr('PREHIST_' + sn + '_' + str(sv), ph_mat[:, ci])};"
                        )

        nz = s["noise"]
        if nz is not None:
            if nz["nsig_scalar"] is not None:
                lines.append(f"    nsig_{sn} = {fmt_matlab_num(nz['nsig_scalar'])};")
            else:
                nsig_mat = (
                    np.transpose(nz["nsig_full"], (1, 2, 0)) if mm else nz["nsig_full"][..., 0].T
                )
                lines.append(f"    nsig_{sn} = reshape({data_expr('nsig_' + sn, nsig_mat)}, {sh_args});")
            if ctx.numpy_rng:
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
            elif not ctx.emitted_native_rng:
                ctx.emitted_native_rng = True
                lines.append(f"    rng({nz['seed']});  % builtin MATLAB/Octave PRNG")

            if nz["ntau"] > 0.0:
                lines.append(
                    f"    E_{sn} = exp(-{fmt_matlab_num(s['dt'])} / {fmt_matlab_num(nz['ntau'])}); "
                    f"s1e2_{sn} = sqrt(max(0.0, 1.0 - E_{sn}^2)); "
                    f"dsl_{sn} = {fmt_matlab_num(s['dt'])} * sqrt(1.0 / {fmt_matlab_num(nz['ntau'])});"
                )
                if not ctx.numpy_rng:
                    lines.append(f"    eta_{sn} = randn({sh_args});")
                elif nz.get("mt_state") is not None and nz["init_eta"] is not None:
                    eta_arr = (
                        np.transpose(nz["init_eta"], (1, 2, 0)) if mm else nz["init_eta"][..., 0].T
                    )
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

    n_voi_out = n_nodes_out = 0
    if mons:
        if net["merged"]:
            n_voi_out = len(subs[0]["voi"])
            n_nodes_out = max(ix for s in subs for ix in s["node_indices"]) + 1
        elif net["all_same_voi"]:
            n_voi_out = len(subs[0]["voi"])
            n_nodes_out = sum(s["n"] for s in subs)
        else:
            n_voi_out = sum(len(s["voi"]) for s in subs)
            n_nodes_out = sum(s["n"] for s in subs)
    ctx.n_voi_out, ctx.n_nodes_out = n_voi_out, n_nodes_out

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

    for m in all_mons:
        pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
        k = m["kind"]
        istep = m["istep"]
        if m["scope"] == "local":
            s_loc = subs[m["subnet_idx"]]
            nv_m, nn_m, nm_loc = len(s_loc["voi"]), s_loc["n"], s_loc["n_modes"]
            nm_eff = 0
        else:
            nv_m, nn_m, nm_loc = n_voi_out, n_nodes_out, subs[0]["n_modes"]
            nm_eff = subs[0]["n_modes"] if (mm and net["preserve_modes_in_obs"]) else 0
        nv_eff = len(m["voi_sel"]) if m.get("voi_sel") is not None else nv_m

        cad_k = m.get("cadence_K", 1)
        if k == "BalloonWindkessel":
            bw_div = cad_k * m["bw_drive_steps"] * m["bw_bold_steps"]
            n_samp = "N_STEPS" if bw_div == 1 else f"floor(N_STEPS / {bw_div})"
            y_dims = [1, nn_m]
            lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, 1, {nn_m}); {pfx}_k = 0;")
            lines.append(
                f"    {pfx}_drv = zeros({nn_m}, 1); {pfx}_bw = [zeros({nn_m}, 1), ones({nn_m}, 3)]; "
                f"{pfx}_bacc = zeros({nn_m}, 1); {pfx}_w10 = 0;"
            )
            m["y_dims"] = y_dims
            continue

        eff_step = cad_k * istep
        n_samp = "N_STEPS" if eff_step == 1 else f"floor(N_STEPS / {eff_step})"
        if k in ("AfferentCoupling", "AfferentCouplingTemporalAverage"):
            if m["scope"] == "local":
                s_loc = subs[m["subnet_idx"]]
                out_nv, out_nn, c_nm = len(s_loc["cvar"]), s_loc["n"], (s_loc["n_modes"] if mm else 0)
            else:
                out_nv, out_nn, c_nm = c_nv_global, c_nn_global, (max_nm if mm else 0)
            y_dims = [out_nv, out_nn, c_nm] if c_nm else [out_nv, out_nn]
            dims_s = ", ".join(str(d) for d in y_dims)
            lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
            if k == "AfferentCouplingTemporalAverage":
                acc_dims = f"{out_nn}, {c_nm}, {out_nv}" if c_nm else f"{out_nn}, {out_nv}"
                lines.append(f"    {pfx}_acc = zeros({acc_dims});")
            m["y_dims"] = y_dims
            continue

        if k == "GlobalAverage":
            out_nn = 1 if (m["scope"] == "local" or net["merged"] or len(subs) == 1) else len(subs)
            y_dims = [nv_eff, out_nn, nm_eff] if nm_eff else [nv_eff, out_nn]
            dims_s = ", ".join(str(d) for d in y_dims)
            lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
            if not m.get("point_sample"):
                if m["scope"] == "local" or net["merged"] or len(subs) == 1:
                    acc_dims = f"1, {nm_eff}, {nv_eff}" if nm_eff else f"1, {nv_eff}"
                elif net["all_same_voi"]:
                    acc_dims = f"{len(subs)}, {nv_eff}"
                else:
                    acc_dims = f"{nv_eff}, {len(subs)}"
                lines.append(f"    {pfx}_acc = zeros({acc_dims});")
            m["y_dims"] = y_dims
            continue

        if k == "SpatialAverage":
            n_areas = int(m["spatial_mean"].shape[0])
            y_dims = [nv_eff, n_areas, nm_eff] if nm_eff else [nv_eff, n_areas]
            dims_s = ", ".join(str(d) for d in y_dims)
            lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
            if not m.get("point_sample"):
                acc_dims = f"{n_areas}, {nm_eff}, {nv_eff}" if nm_eff else f"{n_areas}, {nv_eff}"
                lines.append(f"    {pfx}_acc = zeros({acc_dims});")
            m["y_dims"] = y_dims
            continue

        if k in ("Projection", "EEG", "MEG", "iEEG"):
            n_sens = int(m["gain"].shape[0])
            y_dims = [nv_eff, n_sens]
            lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {nv_eff}, {n_sens}); {pfx}_k = 0;")
            lines.append(f"    {pfx}_acc = zeros({n_sens}, {nv_eff});")
            m["y_dims"] = y_dims
            continue

        if k == "Bold":
            n_b = m["N"]
            y_dims = [nv_eff, nn_m, nm_eff] if nm_eff else [nv_eff, nn_m]
            dims_s = ", ".join(str(d) for d in y_dims)
            lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
            lines.append(f"    {pfx}_hrf = hrf_{pfx}((0:{n_b - 1}).' * {fmt_matlab_num(m['step_s'])});")
            win_dims = f"{nn_m}, {nm_eff}, {nv_eff}" if nm_eff else f"{nn_m}, {nv_eff}"
            n_el = nn_m * (nm_eff if nm_eff else 1) * nv_eff
            lines.append(f"    {pfx}_win = zeros({win_dims}); {pfx}_stk = zeros({n_b}, {n_el});")
            m["y_dims"] = y_dims
            continue

        # Raw / SubSample / TemporalAverage
        y_dims = [nv_eff, nn_m, nm_eff] if nm_eff else [nv_eff, nn_m]
        dims_s = ", ".join(str(d) for d in y_dims)
        lines.append(f"    {pfx}_t = zeros({n_samp}, 1); {pfx}_y = zeros({n_samp}, {dims_s}); {pfx}_k = 0;")
        if k == "TemporalAverage":
            acc_dims = f"{nn_m}, {nm_eff}, {nv_eff}" if nm_eff else f"{nn_m}, {nv_eff}"
            lines.append(f"    {pfx}_acc = zeros({acc_dims});")
        m["y_dims"] = y_dims


def _emit_step_loop(ctx: SimpleNamespace) -> None:
    """Emit the main integration loop, per-stage/multi-rate paths, and monitors."""
    lines, net, subs, projs, mons, local_mons, mm = (
        ctx.lines, ctx.net, ctx.subs, ctx.projs, ctx.mons, ctx.local_mons, ctx.mm
    )
    per_stage = net["coupling_schedule"] == "per_stage"

    has_clip = any(s["bounds"] or s["clamps"] for s in subs)
    has_sd = any(s["state_stimuli"] for s in subs)
    has_nz = any(s["noise"] is not None for s in subs)
    ctx.has_clip, ctx.has_sd, ctx.has_nz = has_clip, has_sd, has_nz
    ctx.used_integs = {s["integrator"] for s in subs} if not per_stage else set()

    def _emit_coupling_block(indent: str, stage2: bool = False, step_expr: str = "step", suffix: str = "") -> None:
        for s in subs:
            sn = s["name"]
            in_projs = [p for p in projs if p["tgt"]["name"] == sn]
            c_sh = f"{s['n']}, {s['n_modes']}, {len(s['cvar'])}" if mm else f"{s['n']}, {len(s['cvar'])}"
            terms = []
            for p in in_projs:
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
                terms.append(f"proj_{p['tag']}({', '.join(a_s)})")
            c_rhs = " + ".join(terms) if terms else f"zeros({c_sh})"
            lines.append(f"{indent}c_{sn}{suffix} = {c_rhs};")
            if not suffix:
                for st in s["stimuli"]:
                    if len(s["cvar"]) == 1 and st["target_slots"] == [0] and not mm:
                        lines.append(f"{indent}c_{sn} = c_{sn} + {st['fn']}(step * DT0);")
                    elif mm:
                        for slot in st["target_slots"]:
                            lines.append(f"{indent}c_{sn}(:, :, {slot + 1}) = c_{sn}(:, :, {slot + 1}) + {st['fn']}(step * DT0);")
                    else:
                        for slot in st["target_slots"]:
                            lines.append(f"{indent}c_{sn}(:, {slot + 1}) = c_{sn}(:, {slot + 1}) + {st['fn']}(step * DT0);")

    def _emit_noise_and_sd(s: Dict[str, Any], ind: str, loc_step: str) -> Tuple[str, str]:
        sn = s["name"]
        nz = s["noise"]
        nz_var = "0"
        if nz is not None:
            sh_args = f"{s['n']}, {s['n_modes']}, {len(s['svars'])}" if mm else f"{s['n']}, {len(s['svars'])}"
            if not ctx.numpy_rng:
                z_expr = f"randn({sh_args})"
            elif nz["rng_mode"] == "numpy":
                z_expr = f"z_{sn}"
                lines.append(f"{ind}[rng_{sn}, z_{sn}] = mt_randn(rng_{sn}, {sh_args});")
            else:
                z_expr = f"philox_normal({nz['seed']}, {s['idx']}, {loc_step}, {sh_args})"

            if nz["ntau"] > 0.0:
                lines.append(f"{ind}eta_{sn} = E_{sn} * eta_{sn} + s1e2_{sn} * {z_expr};")
                lines.append(f"{ind}dw_{sn} = dsl_{sn} * eta_{sn};")
            else:
                lines.append(f"{ind}dw_{sn} = sqrt({fmt_matlab_num(s['dt'])}) * {z_expr};")

            mul_s = "*" if nz["nsig_scalar"] is not None else ".*"
            if nz["kind"] == "multiplicative":
                lines.append(f"{ind}nz_{sn} = sqrt(2.0 * nsig_{sn}) {mul_s} {sn}_gfun({sn}) .* dw_{sn};")
            else:
                lines.append(f"{ind}nz_{sn} = sqrt(2.0 * nsig_{sn}) {mul_s} dw_{sn};")
            nz_var = f"nz_{sn}"

        sd_var = "0"
        if s["state_stimuli"]:
            sh_args = f"{s['n']}, {s['n_modes']}, {len(s['svars'])}" if mm else f"{s['n']}, {len(s['svars'])}"
            lines.append(f"{ind}sd_{sn} = zeros({sh_args});")
            for st in s["state_stimuli"]:
                for sv_i in st["stvars"]:
                    if mm:
                        lines.append(f"{ind}sd_{sn}(:, :, {sv_i + 1}) = sd_{sn}(:, :, {sv_i + 1}) + {st['fn']}((step - 1) * DT0);")
                    else:
                        lines.append(f"{ind}sd_{sn}(:, {sv_i + 1}) = sd_{sn}(:, {sv_i + 1}) + {st['fn']}((step - 1) * DT0);")
            sd_var = f"sd_{sn}"
        return nz_var, sd_var

    def _emit_history_push(s: Dict[str, Any], ind: str, loc_step: str) -> None:
        sn = s["name"]
        for src_roi_flag in (False, True):
            sub_projs = [p for p in projs if p["src"]["name"] == sn and bool(p["src_roi"]) is src_roi_flag]
            if not sub_projs:
                continue
            h_pfx = f"H_roi_{sn}" if src_roi_flag else f"H_{sn}"
            used_svs = sorted({sc for p in sub_projs for sc in p["src_cvars"]})
            if src_roi_flag:
                ctx.uses_pool = True
                lines.append(f"{ind}roi_{sn} = pool_to_rois({sn}, RM_{sn}, {s['n_rois']});")
                src_e = f"roi_{sn}"
                h_n = s["n_rois"]
            else:
                src_e = sn
                h_n = s["n"]
            for sv in used_svs:
                if mm:
                    lines.append(
                        f"{ind}{h_pfx}_{sv + 1}(pad + {loc_step}, :, :) = "
                        f"reshape({src_e}(:, :, {sv + 1}), 1, {h_n}, {s['n_modes']});"
                    )
                else:
                    lines.append(f"{ind}{h_pfx}_{sv + 1}(pad + {loc_step}, :) = {src_e}(:, {sv + 1}).';")

    lines += ["", "    % Time loop", "    for step = 1:N_STEPS"]
    if not per_stage:
        _emit_coupling_block("        ", stage2=False)
        lines.append("")
        for s in subs:
            sn = s["name"]
            ind = "        "
            if s["K"] > 1:
                lines.append(f"        if mod(step, {s['K']}) == 0")
                ind = "            "
                loc_step = f"(step / {s['K']})"
            else:
                loc_step = "step"
            nz_var, sd_var = _emit_noise_and_sd(s, ind, loc_step)
            clip_arg = f"@{sn}_clip" if (s["bounds"] or s["clamps"]) else "[]"
            step_fn = f"{s['integrator']}_step"
            args = [f"@{sn}_dfun", sn, f"c_{sn}", fmt_matlab_num(s["dt"])]
            if has_nz:
                args.append(nz_var)
            if has_clip:
                args.append(clip_arg)
            if has_sd:
                args.append(sd_var)
            lines.append(f"{ind}{sn} = {step_fn}({', '.join(args)});")
            _emit_history_push(s, ind, loc_step)
            if s["K"] > 1:
                if ctx.has_offtick_mt and s["noise"] is not None and s["noise"]["rng_mode"] == "numpy":
                    sh_args = f"{s['n']}, {s['n_modes']}, {len(s['svars'])}" if mm else f"{s['n']}, {len(s['svars'])}"
                    lines.append("        elseif LEGACY_OFFTICK_MT_DISCARD")
                    lines.append(f"            [rng_{sn}, ~] = mt_randn(rng_{sn}, {sh_args});")
                lines.append("        end")
            if mm:
                lines.append(f"        traj_{sn}(step, :, :, :) = permute({sn}, [3, 1, 2]);")
            else:
                lines.append(f"        traj_{sn}(step, :, :) = {sn}.';")
    else:
        _emit_coupling_block("        ", stage2=False)
        lines.append("")
        for s in subs:
            sn = s["name"]
            nz_var, sd_var = _emit_noise_and_sd(s, "        ", "step")
            dt_s = fmt_matlab_num(s["dt"])
            sd_t = f" + {dt_s} * {sd_var}" if s["state_stimuli"] else ""
            nz_t = f" + {nz_var}" if s["noise"] is not None else ""
            lines.append(f"        k1_{sn} = {sn}_dfun({sn}, c_{sn});")
            lines.append(f"        xi_{sn} = {sn} + {dt_s} * k1_{sn}{sd_t}{nz_t};")
            if s["bounds"] or s["clamps"]:
                lines.append(f"        xi_{sn} = {sn}_clip(xi_{sn});")
        lines.append("")
        _emit_coupling_block("        ", stage2=True)
        for s in subs:
            sn = s["name"]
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
            _emit_history_push(s, "        ", "step")
            if mm:
                lines.append(f"        traj_{sn}(step, :, :, :) = permute({sn}, [3, 1, 2]);")
            else:
                lines.append(f"        traj_{sn}(step, :, :) = {sn}.';")

    need_post_aff = any(m.get("post_step") for m in mons)
    if need_post_aff:
        lines.append("")
        _emit_coupling_block("        ", stage2=False, step_expr="(step + 1)", suffix="_post")

    if mons:
        lines.append("")
        has_state_mon = any(m["kind"] not in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for m in mons)
        if has_state_mon:
            if len(subs) == 1 and not net["merged"]:
                s0 = subs[0]
                if mm:
                    if net["preserve_modes_in_obs"]:
                        lines.append(f"        obs = {s0['name']}(:, :, {fmt_matlab_indices_1based(s0['voi_indices'])});")
                    else:
                        lines.append(
                            f"        obs = reshape(sum({s0['name']}(:, :, {fmt_matlab_indices_1based(s0['voi_indices'])}), 2), "
                            f"{s0['n']}, {len(s0['voi_indices'])});"
                        )
                else:
                    lines.append(f"        obs = {s0['name']}(:, {fmt_matlab_indices_1based(s0['voi_indices'])});")
            else:
                lines.append(f"        obs = observe({', '.join(s['name'] for s in subs)});")
        if any(m["kind"] in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for m in mons):
            sfx = "_post" if need_post_aff else ""
            c_names = ", ".join(f"c_{s['name']}{sfx}" for s in subs)
            lines.append(f"        c_obs = observe_coupling({c_names});")
        for m in mons:
            _emit_monitor_step(lines, m, f"m{m['idx']}", "obs", "c_obs", "DT0", subs, net, mm, "        ")

    if local_mons:
        lines.append("")
        for s in subs:
            if not s["local_monitors"]:
                continue
            sn = s["name"]
            ind = "        "
            if s["K"] > 1:
                lines.append(f"        if mod(step, {s['K']}) == 0")
                ind = "            "
                lstep = f"(step / {s['K']})"
            else:
                lstep = "step"
            if any(lm["kind"] not in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for lm in s["local_monitors"]):
                if mm:
                    lines.append(
                        f"{ind}lobs_{sn} = reshape(sum({sn}(:, :, {fmt_matlab_indices_1based(s['voi_indices'])}), 2), "
                        f"{s['n']}, {len(s['voi_indices'])});"
                    )
                else:
                    lines.append(f"{ind}lobs_{sn} = {sn}(:, {fmt_matlab_indices_1based(s['voi_indices'])});")
            for lm in s["local_monitors"]:
                _emit_monitor_step(
                    lines, lm, f"lm{lm['idx']}", f"lobs_{sn}", f"c_{sn}", fmt_matlab_num(s["dt"]), subs, net, False, ind, step_var=lstep
                )
            if s["K"] > 1:
                lines.append("        end")

    lines.append("    end")


def _emit_monitor_step(
    lines: List[str],
    m: Dict[str, Any],
    pfx: str,
    obs_var: str,
    cobs_var: str,
    dt_expr: str,
    subs: List[Dict[str, Any]],
    net: Dict[str, Any],
    mm_global: bool,
    ind: str,
    *,
    step_var: str = "step",
) -> None:
    k, istep = m["kind"], m["istep"]
    is_3d_obs = mm_global and net["preserve_modes_in_obs"] and m["scope"] == "global"
    if m.get("voi_sel") is not None:
        idx_s = fmt_matlab_indices_1based(m["voi_sel"])
        o_sel = f"{obs_var}(:, :, {idx_s})" if is_3d_obs else f"{obs_var}(:, {idx_s})"
    else:
        o_sel = obs_var

    def _to_py_obs(expr: str) -> str:
        return f"permute({expr}, [3, 1, 2])" if is_3d_obs else f"({expr}).'"

    def _store_y(expr: str) -> str:
        rhs = _to_py_obs(expr)
        return f"{pfx}_y({pfx}_k, :, :, :) = {rhs};" if is_3d_obs else f"{pfx}_y({pfx}_k, :, :) = {rhs};"

    if k == "Raw":
        lines.append(f"{ind}{pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = {step_var} * {dt_expr}; {_store_y(o_sel)}")
    elif k == "SubSample":
        lines.append(f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = {step_var} * {dt_expr}; {_store_y(o_sel)} end")
    elif k == "TemporalAverage":
        lines.append(f"{ind}{pfx}_acc = {pfx}_acc + {o_sel};")
        lines.append(
            f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; "
            f"{_store_y(f'{pfx}_acc / {istep}')} {pfx}_acc(:) = 0.0; end"
        )
    elif k == "GlobalAverage":
        if m.get("point_sample"):
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = {step_var} * {dt_expr}; "
                f"{_store_y(f'mean({o_sel}, 1)')} end"
            )
        elif m["scope"] == "local" or net["merged"] or len(subs) == 1:
            lines.append(f"{ind}{pfx}_acc = {pfx}_acc + mean({o_sel}, 1);")
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; "
                f"{_store_y(f'{pfx}_acc / {istep}')} {pfx}_acc(:) = 0.0; end"
            )
        elif net["all_same_voi"]:
            c0, sl = 0, []
            for s in subs:
                sl.append(f"mean({obs_var}({c0 + 1}:{c0 + s['n']}, :), 1)")
                c0 += s["n"]
            lines.append(f"{ind}{pfx}_acc = {pfx}_acc + [{'; '.join(sl)}];")
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; "
                f"{pfx}_y({pfx}_k, :, :) = ({pfx}_acc / {istep}).'; {pfx}_acc(:) = 0.0; end"
            )
        else:
            r0 = c0 = 0
            for si, s in enumerate(subs):
                nv, nn = len(s["voi"]), s["n"]
                lines.append(
                    f"{ind}{pfx}_acc({r0 + 1}:{r0 + nv}, {si + 1}) = {pfx}_acc({r0 + 1}:{r0 + nv}, {si + 1}) + "
                    f"mean({obs_var}({c0 + 1}:{c0 + nn}, {r0 + 1}:{r0 + nv}), 1).';"
                )
                r0 += nv
                c0 += nn
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; "
                f"{pfx}_y({pfx}_k, :, :) = {pfx}_acc / {istep}; {pfx}_acc(:) = 0.0; end"
            )
    elif k == "SpatialAverage":
        n_areas = int(m["spatial_mean"].shape[0])
        if is_3d_obs:
            nn_src = subs[0]["n"]
            nm_src = subs[0]["n_modes"]
            nv_src = m["y_dims"][0]
            sm_expr = f"reshape(SM_{pfx} * reshape({o_sel}, {nn_src}, []), {n_areas}, {nm_src}, {nv_src})"
        else:
            sm_expr = f"SM_{pfx} * {o_sel}"
        if m.get("point_sample"):
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = {step_var} * {dt_expr}; "
                f"{_store_y(sm_expr)} end"
            )
        else:
            lines.append(f"{ind}{pfx}_acc = {pfx}_acc + {sm_expr};")
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; "
                f"{_store_y(f'{pfx}_acc / {istep}')} {pfx}_acc(:) = 0.0; end"
            )
    elif k in ("Projection", "EEG", "MEG", "iEEG"):
        if is_3d_obs:
            nn_src = subs[0]["n"]
            nv_full = len(subs[0]["voi"])
            lines.append(f"{ind}op_{pfx} = reshape(sum({obs_var}, 2), {nn_src}, {nv_full});")
            o_p = f"op_{pfx}(:, {fmt_matlab_indices_1based(m['voi_sel'])})" if m.get("voi_sel") is not None else f"op_{pfx}"
        else:
            o_p = o_sel
        lines.append(f"{ind}{pfx}_acc = {pfx}_acc + GAIN_{pfx} * {o_p};")
        lines.append(f"{ind}if mod({step_var}, {istep}) == 0")
        lines.append(f"{ind}    yp_{pfx} = ({pfx}_acc / {istep}).'; {pfx}_acc(:) = 0.0;")
        if m["ref_vec"] is not None:
            lines.append(f"{ind}    yp_{pfx} = yp_{pfx} - yp_{pfx} * REF_{pfx};")
        lines.append(f"{ind}    {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; {pfx}_y({pfx}_k, :, :) = yp_{pfx};")
        lines.append(f"{ind}end")
    elif k == "AfferentCoupling":
        if len(m["y_dims"]) == 3:
            lines.append(f"{ind}{pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = {step_var} * {dt_expr}; {pfx}_y({pfx}_k, :, :, :) = permute({cobs_var}, [3, 1, 2]);")
        else:
            lines.append(f"{ind}{pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = {step_var} * {dt_expr}; {pfx}_y({pfx}_k, :, :) = ({cobs_var}).';")
    elif k == "AfferentCouplingTemporalAverage":
        lines.append(f"{ind}{pfx}_acc = {pfx}_acc + {cobs_var};")
        if len(m["y_dims"]) == 3:
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; "
                f"{pfx}_y({pfx}_k, :, :, :) = permute({pfx}_acc / {istep}, [3, 1, 2]); {pfx}_acc(:) = 0.0; end"
            )
        else:
            lines.append(
                f"{ind}if mod({step_var}, {istep}) == 0, {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = ({step_var} - {fmt_matlab_num(istep / 2.0)}) * {dt_expr}; "
                f"{pfx}_y({pfx}_k, :, :) = ({pfx}_acc / {istep}).'; {pfx}_acc(:) = 0.0; end"
            )
    elif k == "Bold":
        ii = m["interim_istep"]
        lines.append(f"{ind}{pfx}_win = {pfx}_win + {o_sel};")
        lines.append(
            f"{ind}if mod({step_var}, {ii}) == 0, {pfx}_stk = circshift({pfx}_stk, [-1, 0]); "
            f"{pfx}_stk(end, :) = reshape({pfx}_win / {ii}, 1, []); {pfx}_win(:) = 0.0; end"
        )
        lines.append(f"{ind}if mod({step_var}, {istep}) == 0")
        lines.append(f"{ind}    if LEGACY_BOLD_HRF_SHIFT, hk_{pfx} = circshift({pfx}_hrf, 1); else, hk_{pfx} = {pfx}_hrf; end")
        lines.append(f"{ind}    conv_{pfx} = reshape(flipud(hk_{pfx}).' * {pfx}_stk, size({pfx}_win));")
        if m["volterra"]:
            kv = m["hrf_params"]["k_1"] * m["hrf_params"]["V_0"]
            lines.append(f"{ind}    conv_{pfx} = (conv_{pfx} - 1.0) * {fmt_matlab_num(kv)};")
        lines.append(f"{ind}    {pfx}_k = {pfx}_k + 1; {pfx}_t({pfx}_k) = {step_var} * {dt_expr}; {_store_y(f'conv_{pfx}')}")
        lines.append(f"{ind}end")
    elif k == "BalloonWindkessel":
        ds, bs = m["bw_drive_steps"], m["bw_bold_steps"]
        bw_fn = m.get("bw_fn", "bw_step_10ms")
        obs_col = f"sum({obs_var}(:, :, {m['voi_idx'] + 1}), 2)" if is_3d_obs else f"{obs_var}(:, {m['voi_idx'] + 1})"
        lines.append(f"{ind}{pfx}_drv = {pfx}_drv + {obs_col};")
        lines.append(f"{ind}if mod({step_var}, {ds}) == 0")
        lines.append(
            f"{ind}    u_bw = ({pfx}_drv / {ds} - {fmt_matlab_num(m['drive_baseline'])}) * {fmt_matlab_num(m['drive_scale'])}; "
            f"{pfx}_drv(:) = 0.0;"
        )
        lines.append(f"{ind}    [{pfx}_bw, db_bw] = {bw_fn}({pfx}_bw, u_bw); {pfx}_bacc = {pfx}_bacc + db_bw; {pfx}_w10 = {pfx}_w10 + 1;")
        lines.append(
            f"{ind}    if mod({pfx}_w10, {bs}) == 0, {pfx}_k = {pfx}_k + 1; "
            f"{pfx}_t({pfx}_k) = ({pfx}_w10 - {fmt_matlab_num(0.5 * bs)}) * 10.0; "
            f"{pfx}_y({pfx}_k, :, :) = ({pfx}_bacc / {2 * bs}).'; {pfx}_bacc(:) = 0.0; end"
        )
        lines.append(f"{ind}end")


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
        "    end",
    ]


def _emit_nn_dfun_matlab(ctx: SimpleNamespace, s: Dict[str, Any], mm: bool) -> List[str]:
    """Emit nested activation + MLP forward pass for a trained ``NeuralODE`` subnet."""
    nn, sn, data_expr = s["nn"], s["name"], ctx._data_expr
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
        "    end",
    ]
    layer_vars = [(f"NN_W{i}_{sn}", f"NN_b{i}_{sn}") for i in range(len(nn["layers"]))]

    out += ["", f"    function dx_ = {sn}_dfun(x_in, c_in)"]
    if mm:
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
    else:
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
    out.append("    end")
    return out


def _matlab_coupling_expr(
    cfun: Dict[str, Any],
    var: str,
    xi_var: Optional[str] = None,
    global_mask: Optional[str] = None,
    mm: bool = False,
) -> Tuple[str, str]:
    k, p = cfun["kind"], cfun["params"]
    if k == "Identity":
        return var, "s"
    if k == "Linear":
        a_is_one = math.isclose(p["a"], 1.0, rel_tol=0.0, abs_tol=0.0)
        b_is_zero = math.isclose(p["b"], 0.0, abs_tol=0.0)
        if a_is_one and b_is_zero:
            return var, "s"
        post = f"{fmt_matlab_num(p['a'])} * s" + ("" if b_is_zero else f" + {fmt_matlab_num(p['b'])}")
        return var, post
    if k == "Scaling":
        return var, (
            "s"
            if math.isclose(p["a"], 1.0, rel_tol=0.0, abs_tol=0.0)
            else f"{fmt_matlab_num(p['a'])} * s"
        )
    if k == "Sigmoidal":
        return var, (
            f"{fmt_matlab_num(p['cmin'])} + {fmt_matlab_num(p['cmax'] - p['cmin'])} ./ "
            f"(1.0 + exp(-{fmt_matlab_num(p['a'])} * (s - {fmt_matlab_num(p['midpoint'])}) / {fmt_matlab_num(p['sigma'])}))"
        )
    if k == "Difference":
        return (f"({var} - {xi_var})" if xi_var else var), f"{fmt_matlab_num(p['a'])} * s"
    if k == "Kuramoto":
        return (f"sin({var} - {xi_var})" if xi_var else f"sin({var})"), f"{fmt_matlab_num(p['a'] * p['inv_N'])} * s"
    if k == "HyperbolicTangent":
        return (
            f"{fmt_matlab_num(p['a'])} * (1.0 + tanh(({fmt_matlab_num(p['b'])} * {var} - "
            f"{fmt_matlab_num(p['midpoint'])}) / {fmt_matlab_num(p['sigma'])}))"
        ), "s"
    if k == "SigmoidalJansenRit":
        # Collapses 2 source cvar channels (xj0, xj1)
        x0, x1 = f"{var}0", f"{var}1"
        return (
            f"{fmt_matlab_num(p['cmin'])} + {fmt_matlab_num(p['cmax'] - p['cmin'])} ./ "
            f"(1.0 + exp({fmt_matlab_num(p['r'])} * ({fmt_matlab_num(p['midpoint'])} - ({x0} - {x1}))))"
        ), f"{fmt_matlab_num(p['a'])} * s"
    if k == "SigmoidalJansenRitLegacy":
        return (
            f"{fmt_matlab_num(p['a'] * 2.0 * p['e0'])} ./ "
            f"(1.0 + exp({fmt_matlab_num(p['r'])} * ({fmt_matlab_num(p['v0'])} - {var})))"
        ), "s"
    if k == "PreSigmoidalStatic":
        return (
            f"{fmt_matlab_num(p['H'])} * ({fmt_matlab_num(p['Q'])} + tanh({fmt_matlab_num(p['G'])} * "
            f"({fmt_matlab_num(p['P'])} * {var} - {fmt_matlab_num(p['theta'])})))"
        ), "s"
    if k == "PreSigmoidalDynamic":
        x0, x1 = f"{var}0", f"{var}1"
        if p["globalT"]:
            if mm:
                thr = f"sum(sum({x1} .* {global_mask}, 1), 2) / sum({global_mask}(:))"
            else:
                thr = f"mean({x1}({global_mask}))"
        else:
            thr = x1
        return (
            f"{fmt_matlab_num(p['H'])} * ({fmt_matlab_num(p['Q'])} + tanh({fmt_matlab_num(p['G'])} * "
            f"({fmt_matlab_num(p['P'])} * {x0} - {thr})))"
        ), "s"
    raise NotImplementedError(f"matlab_ref: coupling {k!r} is not implemented")


def _emit_nested_domain_functions(ctx: SimpleNamespace) -> None:
    """Emit nested model dfuns, clip/gfun helpers, stimuli, projections, observe, hrf."""
    lines, data_expr, net, subs, projs, mons, all_mons, mm = (
        ctx.lines, ctx._data_expr, ctx.net, ctx.subs, ctx.projs, ctx.mons, ctx.all_mons, ctx.mm
    )
    per_stage = net["coupling_schedule"] == "per_stage"

    lines += ["", "    % --- Models, stimuli, and projections ---"]
    for s in subs:
        sn = s["name"]
        n_nd, n_m, n_sv = s["n"], s["n_modes"], len(s["svars"])

        if s["nn"] is not None:
            lines.extend(_emit_nn_dfun_matlab(ctx, s, mm))
        else:
            lines += ["", f"    function dx_ = {sn}_dfun(x_in, c_in)"]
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

            p_lines, scalar_names = _pack_matlab_param_lines(
                s["params"], data_expr, sn, indent="        ", n_nodes=n_nd, n_modes=n_m, mm=mm
            )
            lines.extend(p_lines)
            for ck, cv in s["consts"].items():
                lines.append(f"        {ck} = {fmt_matlab_num(cv)};")
                scalar_names.add(ck)

            if s["lc_mat"] is not None:
                for ci, src_spec in enumerate(s["lc_sources"]):
                    sv_col = (lambda idx: f"x_in(:, :, {idx + 1})" if mm else f"x_in(:, {idx + 1})")
                    if src_spec[0] == "svar":
                        src_e = sv_col(src_spec[1])
                    elif src_spec[0] == "diff":
                        src_e = f"({sv_col(src_spec[1])} - {sv_col(src_spec[2])})"
                    elif src_spec[0] == "larter_qv":
                        src_e = f"(0.5 * QV_max * (1.0 + tanh(({sv_col(0)} - VT) ./ d_V)))"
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

            if s["is_combined"]:
                for ct in s["coupling_terms"]:
                    lines.append(f"        {ct} = repmat(sum({ct}, 2), 1, {n_m});")
                for dn, _ in s["derived_vecs"]:
                    lines.append(f"        {dn} = M_{sn}_{dn};")
                for op_name, op_mat, op_sv in s["derived_ops"]:
                    lines.append(f"        {op_name} = {op_sv} * M_{sn}_{op_mat};")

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
            elif mm:
                lines.append("        dx_ = cat(3, ...")
                for idx_d, (sv_k, me) in enumerate(dfun_exprs):
                    comma = "," if idx_d < len(dfun_exprs) - 1 else " "
                    lines.append(f"            {me}{comma} ...  % d{sv_k}")
                lines.append("        );")
            else:
                lines.append("        dx_ = [ ...")
                for idx_d, (sv_k, me) in enumerate(dfun_exprs):
                    comma = "," if idx_d < len(dfun_exprs) - 1 else " "
                    lines.append(f"            {me}{comma} ...  % d{sv_k}")
                lines.append("        ];")
            lines.append("    end")

        if s["bounds"] or s["clamps"]:
            lines += ["", f"    function x_out = {sn}_clip(x_in)"]
            lines.append("        x_out = x_in;")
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
            lines.append("    end")

        if s["noise"] is not None and s["noise"]["kind"] == "multiplicative":
            lines += ["", f"    function g_ = {sn}_gfun(x_in)"]
            mp_lines, m_scalars = _pack_matlab_param_lines(
                [(k, np.array([v]), False) for k, v in s["noise"]["mul_params"].items()],
                data_expr,
                f"{sn}_gfun",
                indent="        ",
            )
            lines.extend(mp_lines)
            mg_expr, nw, _ = py_expr_to_matlab(
                s["noise"]["mul_expr"], scalar_names=m_scalars, rename={"x": "x_in"}
            )
            ctx.uses_where = ctx.uses_where or nw
            lines.append(f"        g_ = {mg_expr};")
            lines.append("    end")

        for st in s["stimuli"]:
            lines += ["", f"    function val = {st['fn']}(t)  % {st['equation']} -> {','.join(st['target_names'])}"]
            st_lines, st_scalars = _pack_matlab_param_lines(
                [(k, np.array([v]), False) for k, v in st["params"].items()],
                data_expr,
                st["fn"],
                indent="        ",
            )
            lines.extend(st_lines)
            st_expr, nw, _ = py_expr_to_matlab(st["expr"], scalar_names=st_scalars | {"t"})
            ctx.uses_where = ctx.uses_where or nw
            sp_e = data_expr(f"SP_{st['fn']}", np.asarray(st["spatial"], dtype=np.float64).reshape(-1, 1))
            scale_prefix = (
                f"{fmt_matlab_num(st['scale'])} * "
                if not math.isclose(st["scale"], 1.0, rel_tol=0.0, abs_tol=0.0)
                else ""
            )
            lines.append(f"        val = {scale_prefix}{sp_e} * ({st_expr});")
            lines.append("    end")

        for st in s["state_stimuli"]:
            lines += ["", f"    function val = {st['fn']}(t)  % classic {st['equation']} state-derivative stimulus"]
            st_lines, st_scalars = _pack_matlab_param_lines(
                [(k, np.array([v]), False) for k, v in st["params"].items()],
                data_expr,
                st["fn"],
                indent="        ",
            )
            lines.extend(st_lines)
            st_expr, nw, _ = py_expr_to_matlab(st["expr"], scalar_names=st_scalars | {"t"})
            ctx.uses_where = ctx.uses_where or nw
            sp_e = data_expr(f"SP_{st['fn']}", np.asarray(st["spatial"], dtype=np.float64).reshape(-1, 1))
            lines.append(f"        val = {sp_e} * ({st_expr});")
            lines.append("    end")

    for p in projs:
        tag = p["tag"]
        src_s, tgt_s = p["src"], p["tgt"]
        src_sn, tgt_sn = src_s["name"], tgt_s["name"]
        ns_w, nt_w = p["W"].shape[1], p["W"].shape[0]
        nms, nmt = src_s["n_modes"], tgt_s["n_modes"]
        n_tc = len(tgt_s["cvar"])
        cfun = p["cfun"]
        use_substep = p["delay_interp"] != "nearest" and p["L"] is not None
        h_pfx = f"H_roi_{src_sn}" if p["src_roi"] else f"H_{src_sn}"

        args = ["step_"]
        if cfun.get("needs_xi"):
            args.append(f"x_{tgt_sn}")
        if per_stage:
            args += ["stage2", f"xi_{src_sn}"]

        def _g_call(sv: int) -> str:
            h_var = f"{h_pfx}_{sv + 1}"
            mm_lit = "true" if mm else "false"
            if use_substep:
                ctx.uses_substep = True
                if per_stage:
                    return f"gather_substep({h_var}, L_{tag}, {fmt_matlab_num(p['cv'])}, {fmt_matlab_num(src_s['dt'])}, step_, pad, '{p['delay_interp']}', stage2, xi_{src_sn}, {sv + 1}, {mm_lit})"
                return f"gather_substep({h_var}, L_{tag}, {fmt_matlab_num(p['cv'])}, {fmt_matlab_num(src_s['dt'])}, step_, pad, '{p['delay_interp']}', false, [], {sv + 1}, {mm_lit})"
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
            # Zero-delay fast path or expanded when pre-coupling / multi-mode needs full matrix
            if cfun["has_pre"] or mm:
                if mm:
                    return f"repmat({h_var}(pad + {step_loc} - 1, :, :), [{nt_w}, 1, 1])"
                return f"repmat({h_var}(pad + {step_loc} - 1, :), {nt_w}, 1)"
            return f"{h_var}(pad + {step_loc} - 1, :).'"

        lines += ["", f"    function out = proj_{tag}({', '.join(args)})"]
        if cfun["kind"] == "PreSigmoidalClassicDynamic":
            cp = cfun["params"]
            sc0, sc1 = p["src_cvars"][0], p["src_cvars"][1]
            lines.append(f"        x0 = {_g_call(sc0)}; x1 = {_g_call(sc1)};")
            if cp["globalT"]:
                lines.append("        thr = x1(:, 1);")
            else:
                lines.append("        thr = x1;")
            lines.append(
                f"        A = {fmt_matlab_num(cp['H'])} * ({fmt_matlab_num(cp['Q'])} + "
                f"tanh({fmt_matlab_num(cp['G'])} * ({fmt_matlab_num(cp['P'])} * x0 - thr)));"
            )
            if mm:
                lines.append(f"        out = zeros({nt_w}, {nmt}, {n_tc});")
                lines.append(f"        out(:, :, 1) = reshape(sum(W_{tag} .* A, 2), {nt_w}, {nmt});")
                if cp["globalT"]:
                    lines.append("        out(:, :, 2) = reshape(mean(diag(A)), 1, 1);")
                else:
                    lines.append("        for d_i = 1:size(A, 3), out(:, d_i, 2) = diag(A(:, :, d_i)); end")
            else:
                lines.append(f"        out = zeros({nt_w}, {n_tc});")
                lines.append(f"        out(:, 1) = sum(W_{tag} .* A, 2);")
                lines.append("        diag_A = diag(A);")
                if cp["globalT"]:
                    lines.append("        out(:, 2) = mean(diag_A);")
                else:
                    lines.append("        out(:, 2) = diag_A;")
        else:
            out_n = nt_w if p["tgt_roi"] else tgt_s["n"]
            if len(p["channels"]) == 1 and n_tc == 1 and not cfun["has_pre"] and not mm and p["L"] is None:
                sc = p["channels"][0][0][0]
                ts = p["channels"][0][3]
                lines.append(f"        s = W_{tag} * {_g_call(sc)};")
                _, post_s = _matlab_coupling_expr(cfun, "s", mm=mm)
                val_e = _apply_scale_and_mm(post_s, p["scale"] * ts * float(p["mode_map"][0, 0]), False, False, tag)
                lines.append(f"        out = {val_e};")
            else:
                if len(p["channels"]) == 1 and n_tc == 1:
                    single_out = True
                else:
                    single_out = False
                    lines.append(f"        out = zeros({out_n}, {nmt}, {n_tc});" if mm else f"        out = zeros({out_n}, {n_tc});")
                tgt_x_name = f"x_{tgt_sn}"
                if cfun.get("needs_xi") and p["tgt_roi"]:
                    ctx.uses_pool = True
                    lines.append(f"        x_tgt_roi = pool_to_rois({tgt_x_name}, RM_{tgt_sn}, {tgt_s['n_rois']});")
                    tgt_x_name = "x_tgt_roi"
                for sc_list, tc, tsc, ts in p["channels"]:
                    if cfun["collapses"]:
                        for idx_c, sc in enumerate(sc_list):
                            lines.append(f"        xj{idx_c} = {_g_call(sc)};")
                        pre_s, post_s = _matlab_coupling_expr(cfun, "xj", None, global_mask=f"(W_{tag} ~= 0)", mm=mm)
                    else:
                        sc = sc_list[0]
                        if p["L"] is None and not cfun["has_pre"] and not mm:
                            lines.append(f"        s = W_{tag} * {_g_call(sc)};")
                            _, post_s = _matlab_coupling_expr(cfun, "s", mm=mm)
                            val_e = post_s
                            scale_tot = p["scale"] * ts * float(p["mode_map"][0, 0])
                            expr_fin = _apply_scale_and_mm(val_e, scale_tot, False, False, tag)
                            if single_out:
                                lines.append(f"        out = {expr_fin};")
                            else:
                                lines.append(f"        out(:, {tc + 1}) = out(:, {tc + 1}) + {expr_fin};")
                            continue
                        lines.append(f"        xj = {_g_call(sc)};")
                        if cfun.get("needs_xi"):
                            if mm:
                                if nms == nmt:
                                    xi_s = f"reshape({tgt_x_name}(:, :, {tsc + 1}), {nt_w}, 1, {nmt})"
                                else:
                                    idx_m = fmt_matlab_indices_1based([m if m < nmt else 0 for m in range(nms)])
                                    xi_s = f"reshape({tgt_x_name}(:, {idx_m}, {tsc + 1}), {nt_w}, 1, {nms})"
                            else:
                                xi_s = f"{tgt_x_name}(:, {tsc + 1})"
                            pre_s, post_s = _matlab_coupling_expr(cfun, "xj", xi_s, mm=mm)
                        else:
                            pre_s, post_s = _matlab_coupling_expr(cfun, "xj", mm=mm)
                    pre_rhs = pre_s if pre_s == "xj" else f"({pre_s})"
                    if mm:
                        lines.append(f"        s = reshape(sum(W_{tag} .* {pre_rhs}, 2), {out_n}, {nms});")
                    else:
                        lines.append(f"        s = sum(W_{tag} .* {pre_rhs}, 2);")
                    scale_tot = p["scale"] * ts * (1.0 if mm else float(p["mode_map"][0, 0]))
                    expr_fin = _apply_scale_and_mm(post_s, scale_tot, mm, not p["mm_trivial"], tag)
                    if single_out:
                        lines.append(f"        out = {expr_fin};")
                    elif mm:
                        lines.append(f"        out(:, :, {tc + 1}) = out(:, :, {tc + 1}) + {expr_fin};")
                    else:
                        lines.append(f"        out(:, {tc + 1}) = out(:, {tc + 1}) + {expr_fin};")
        if p["tgt_roi"]:
            if mm:
                lines.append(f"        out = out(RM_{tgt_sn}, :, :);")
            else:
                lines.append(f"        out = out(RM_{tgt_sn}, :);")
        lines.append("    end")

    # observe() and observe_coupling()
    has_state_mon = any(m["kind"] not in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for m in mons)
    if mons and has_state_mon and not (len(subs) == 1 and not net["merged"]):
        s_args = ", ".join(f"{s['name']}_" for s in subs)
        lines += ["", f"    function y = observe({s_args})"]

        def _obs_expr(s: Dict[str, Any]) -> str:
            idx_s = fmt_matlab_indices_1based(s["voi_indices"])
            if not mm:
                return f"{s['name']}_(:, {idx_s})"
            if net["preserve_modes_in_obs"]:
                return f"{s['name']}_(:, :, {idx_s})"
            return f"reshape(sum({s['name']}_(:, :, {idx_s}), 2), {s['n']}, {len(s['voi_indices'])})"

        if net["merged"]:
            lines.append(f"        y = zeros({ctx.n_nodes_out}, {ctx.n_voi_out});")
            for s in subs:
                lines.append(f"        y({fmt_matlab_indices_1based(s['node_indices'])}, :) = {_obs_expr(s)};")
        elif net["all_same_voi"]:
            lines.append(f"        y = [{'; '.join(_obs_expr(s) for s in subs)}];")
        else:
            lines.append(f"        y = zeros({ctx.n_nodes_out}, {ctx.n_voi_out});")
            r0 = c0 = 0
            for s in subs:
                nv, nn = len(s["voi"]), s["n"]
                lines.append(f"        y({c0 + 1}:{c0 + nn}, {r0 + 1}:{r0 + nv}) = {_obs_expr(s)};")
                r0 += nv
                c0 += nn
        lines.append("    end")

    if any(m["kind"] in ("AfferentCoupling", "AfferentCouplingTemporalAverage") for m in mons):
        c_args = ", ".join(f"c_{s['name']}_" for s in subs)
        lines += ["", f"    function y = observe_coupling({c_args})"]
        cvar_counts = {len(s["cvar"]) for s in subs}
        all_same_modes = len({s["n_modes"] for s in subs}) == 1
        max_nm = max(s["n_modes"] for s in subs)
        c_nv_tot = len(subs[0]["cvar"]) if len(cvar_counts) == 1 else sum(len(s["cvar"]) for s in subs)
        c_nn_tot = (
            max(ix for s in subs for ix in s["node_indices"]) + 1
            if net["merged"]
            else sum(s["n"] for s in subs)
        )
        if len(subs) == 1:
            lines.append(f"        y = c_{subs[0]['name']}_;")
        elif net["merged"] and len(cvar_counts) == 1:
            lines.append(f"        y = zeros({c_nn_tot}, {max_nm}, {c_nv_tot});" if mm else f"        y = zeros({c_nn_tot}, {c_nv_tot});")
            for s in subs:
                idx_s = fmt_matlab_indices_1based(s["node_indices"])
                if mm:
                    m_sl = f", 1:{s['n_modes']}" if not all_same_modes else ", :"
                    lines.append(f"        y({idx_s}{m_sl}, :) = c_{s['name']}_;")
                else:
                    lines.append(f"        y({idx_s}, :) = c_{s['name']}_;")
        elif len(cvar_counts) == 1 and (not mm or all_same_modes):
            c_stack = "; ".join(f"c_{s['name']}_" for s in subs)
            lines.append(f"        y = [{c_stack}];")
        else:
            lines.append(f"        y = zeros({c_nn_tot}, {max_nm}, {c_nv_tot});" if mm else f"        y = zeros({c_nn_tot}, {c_nv_tot});")
            r0 = c0 = 0
            same_cv = len(cvar_counts) == 1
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
        lines.append("    end")

    for m in all_mons:
        if m["kind"] == "Bold":
            pfx = f"m{m['idx']}" if m["scope"] == "global" else f"lm{m['idx']}"
            lines += ["", f"    function val = hrf_{pfx}(t)  % {m['hrf_name']}, t in seconds"]
            h_lines, h_scalars = _pack_matlab_param_lines(
                [(k, np.array([v]), False) for k, v in m["hrf_params"].items()],
                data_expr,
                f"hrf_{pfx}",
                indent="        ",
            )
            lines.extend(h_lines)
            h_expr, nw, _ = py_expr_to_matlab(m["hrf_expr"], scalar_names=h_scalars)
            ctx.uses_where = ctx.uses_where or nw
            lines.append(f"        val = {h_expr};")
            lines.append("    end")

    lines.append("end")


def _apply_scale_and_mm(val: str, scale_tot: float, mm: bool, use_mm: bool, tag: str) -> str:
    if use_mm:
        core = f"({val}) * MM_{tag}"
    else:
        core = val
    if math.isclose(scale_tot, 1.0, rel_tol=0.0, abs_tol=0.0):
        return core
    if any(op in core for op in (" + ", " - ")) or core.startswith("("):
        return f"{fmt_matlab_num(scale_tot)} * ({core})"
    return f"{fmt_matlab_num(scale_tot)} * {core}"


def _emit_local_library_functions(ctx: SimpleNamespace) -> None:
    """Append stateless MATLAB/Octave helper functions actually needed by this run."""
    lines, all_mons = ctx.lines, ctx.all_mons
    opt_params = [p for p, flag in (("nz", ctx.has_nz), ("clip", ctx.has_clip), ("sd", ctx.has_sd)) if flag]
    sig_tail = "".join(f", {p}" for p in opt_params)
    defaults = []
    for pos, p in enumerate(opt_params, start=5):
        if p == "nz":
            defaults.append(f"if nargin < {pos} || isempty(nz), nz = 0.0; end")
        elif p == "clip":
            defaults.append(f"if nargin < {pos}, clip = []; end")
        elif p == "sd":
            defaults.append(f"if nargin < {pos} || isempty(sd), sd = 0.0; end")

    nz_t = " + nz" if ctx.has_nz else ""
    sd_t = " + dt * sd" if ctx.has_sd else ""
    if "rk4" in ctx.used_integs:
        lines += ["", f"function y = rk4_step(f, x, c, dt{sig_tail})"]
        for d in defaults:
            lines.append(f"    {d}")
        if ctx.has_clip:
            lines.append("    k1 = f(x, c);")
            lines.append("    x2 = x + 0.5 * dt * k1; if ~isempty(clip), x2 = clip(x2); end; k2 = f(x2, c);")
            lines.append("    x3 = x + 0.5 * dt * k2; if ~isempty(clip), x3 = clip(x3); end; k3 = f(x3, c);")
            lines.append("    x4 = x + dt * k3;       if ~isempty(clip), x4 = clip(x4); end; k4 = f(x4, c);")
        else:
            lines.append("    k1 = f(x, c);")
            lines.append("    k2 = f(x + 0.5 * dt * k1, c);")
            lines.append("    k3 = f(x + 0.5 * dt * k2, c);")
            lines.append("    k4 = f(x + dt * k3, c);")
        lines.append(f"    y = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4){sd_t};")
        if ctx.has_clip:
            lines.append("    if ~isempty(clip), y = clip(y); end")
        lines.append("end")

    if "identity" in ctx.used_integs:
        lines += ["", f"function y = identity_step(f, x, c, dt{sig_tail})"]
        for d in defaults:
            lines.append(f"    {d}")
        lines.append("    y = f(x, c)" + (" + sd" if ctx.has_sd else "") + ";")
        if ctx.has_clip:
            lines.append("    if ~isempty(clip), y = clip(y); end")
        lines.append("end")

    if "euler" in ctx.used_integs:
        lines += ["", f"function y = euler_step(f, x, c, dt{sig_tail})"]
        for d in defaults:
            lines.append(f"    {d}")
        lines.append(f"    y = x + dt * f(x, c){sd_t}{nz_t};")
        if ctx.has_clip:
            lines.append("    if ~isempty(clip), y = clip(y); end")
        lines.append("end")

    if "heun" in ctx.used_integs:
        lines += ["", f"function y = heun_step(f, x, c, dt{sig_tail})"]
        for d in defaults:
            lines.append(f"    {d}")
        lines.append("    k1 = f(x, c);")
        lines.append(f"    x1 = x + dt * k1{sd_t}{nz_t};")
        if ctx.has_clip:
            lines.append("    if ~isempty(clip), x1 = clip(x1); end")
        lines.append(f"    y = x + 0.5 * dt * (k1 + f(x1, c)){sd_t}{nz_t};")
        if ctx.has_clip:
            lines.append("    if ~isempty(clip), y = clip(y); end")
        lines.append("end")

    bw_fns: Dict[Tuple[Tuple[str, float], ...], str] = {}
    for m in all_mons:
        if m["kind"] == "BalloonWindkessel":
            bp = m["bw_params"]
            bw_key = tuple(sorted(bp.items()))
            if bw_key not in bw_fns:
                bw_fns[bw_key] = "bw_step_10ms" if not bw_fns else f"bw_step_10ms_{len(bw_fns) + 1}"
            m["bw_fn"] = bw_fns[bw_key]
    for bw_key, fn_name in bw_fns.items():
        lines += ["", bw_step_template(fn_name, dict(bw_key))]

    if ctx.uses_gather or ctx.uses_per_stage:
        lines += ["", _GATHER_DELAY_CODE]
    if ctx.uses_per_stage:
        lines += ["", _GATHER_PER_STAGE_CODE]
    if ctx.uses_cross_dt:
        lines += ["", _GATHER_CROSS_DT_CODE]
    if ctx.uses_substep:
        lines += ["", _GATHER_SUBSTEP_CODE]
    if ctx.uses_pool:
        lines += ["", _POOL_CODE]
    if ctx.uses_where:
        lines += ["", _TVB_WHERE_CODE]
    if ctx.uses_mt:
        lines += ["", _MT_PRNG_CODE]
    if ctx.uses_philox:
        lines += ["", _PHILOX_CODE]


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

    # Pre-assign deduplicated bw function names BEFORE _emit_step_loop references m['bw_fn']
    bw_fns: Dict[Tuple[Tuple[str, float], ...], str] = {}
    all_mons = net["monitors"] + net["local_monitors"]
    for m in all_mons:
        if m["kind"] == "BalloonWindkessel":
            bw_key = tuple(sorted(m["bw_params"].items()))
            if bw_key not in bw_fns:
                bw_fns[bw_key] = "bw_step_10ms" if not bw_fns else f"bw_step_10ms_{len(bw_fns) + 1}"
            m["bw_fn"] = bw_fns[bw_key]

    default_stem = _default_func_name(net)
    subs, projs = net["subnets"], net["projections"]
    mm = bool(net["any_multimode"])
    used_names: Set[str] = {default_stem}
    field_map: Dict[str, str] = {}
    subnet_shapes: Dict[str, Tuple[int, int, int]] = {}
    for s in subs:
        mat_sn = sanitize_matlab_ident(s["name"], used_names)
        s["name"] = mat_sn
        field_map[s["orig_name"]] = mat_sn
        subnet_shapes[mat_sn] = (len(s["svars"]), s["n"], s["n_modes"])
        for st in s["stimuli"] + s["state_stimuli"]:
            st["fn"] = sanitize_matlab_ident(st["fn"], used_names)
    for p in projs:
        p["tag"] = f"p{p['idx']}_{p['src']['name']}_{p['tgt']['name']}"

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

    sc_p = None
    sidecar_name = None
    placeholder_used = None
    if sidecar:
        if sidecar_path is not None:
            sc_p = Path(sidecar_path)
            sc_lit = repr(sc_p.name)
            sidecar_name = sc_p.name
        else:
            sc_lit = sidecar_placeholder
            placeholder_used = sidecar_placeholder
        loader = [
            "",
            "    script_dir = fileparts(mfilename('fullpath'));",
            f"    DATA = load(fullfile(script_dir, {sc_lit}));",
        ]
        ctx.lines[ctx.sidecar_insert_idx : ctx.sidecar_insert_idx] = loader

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
