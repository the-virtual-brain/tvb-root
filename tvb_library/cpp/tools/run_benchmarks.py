# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.

"""Reproducible TVB C++17 SDK benchmark suite (CPU, ExprVm W=1 SIMD, Metal/Vulkan GPU, ML, Fit, Bifurcation, Gdist)."""

from __future__ import annotations

import argparse
import math
import os
import platform
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.sparse as sp


def _setup_sys_path() -> Path:
    repo = Path(__file__).resolve().parents[3]
    tvb_lib = repo / "tvb_library"
    if str(tvb_lib) not in sys.path:
        sys.path.insert(0, str(tvb_lib))
    return repo


def _time_fn(fn: Callable[[], object], warmup: int = 1, repeats: int = 5) -> tuple[float, object]:
    out = None
    for _ in range(warmup):
        out = fn()
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times_ms), out


def _make_connectome(n_nodes: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    deg = min(max(2, int(round(0.35 * n_nodes))), max(1, n_nodes - 1), 28)
    rows: list[int] = []
    cols: list[int] = []
    weights_l: list[float] = []
    lengths_l: list[float] = []
    if n_nodes > 1:
        for r in range(n_nodes):
            nbrs = rng.choice(n_nodes - 1, size=deg, replace=False)
            nbrs = np.where(nbrs >= r, nbrs + 1, nbrs)
            nbrs.sort()
            raw_w = rng.uniform(0.01, 0.25, size=deg)
            raw_w = raw_w / max(float(raw_w.sum()), 1e-6) * 0.2
            raw_l = rng.uniform(5.0, 90.0, size=deg)
            rows.extend([r] * deg)
            cols.extend(nbrs.tolist())
            weights_l.extend(raw_w.tolist())
            lengths_l.extend(raw_l.tolist())
    csr = sp.csr_matrix(
        (np.asarray(weights_l, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_nodes, n_nodes),
    )
    indptr = csr.indptr.astype(np.int32)
    indices = csr.indices.astype(np.int32)
    w_nz = csr.data.astype(np.float32)
    l_nz = np.asarray(lengths_l, dtype=np.float32) if len(w_nz) else np.zeros(0, dtype=np.float32)
    return indptr, indices, w_nz, l_nz


def _make_ic(model, n_nodes: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    svs = list(model.state_variables)
    n_modes = int(getattr(model, "number_of_modes", 1) or 1)
    x0 = np.zeros((len(svs), n_nodes, n_modes), dtype=np.float32)
    for i, sv in enumerate(svs):
        lo, hi = model.state_variable_range[sv]
        mid = 0.5 * (float(lo) + float(hi))
        span = 0.1 * (float(hi) - float(lo))
        if math.isfinite(lo) and math.isfinite(hi) and span > 0:
            x0[i, :, :] = rng.uniform(mid - 0.5 * span, mid + 0.5 * span, size=(n_nodes, n_modes))
        else:
            x0[i, :, :] = mid if math.isfinite(mid) else 0.1
    if type(model).__name__.startswith("MontbrioPazoRoxin"):
        x0[0, :, :] = np.clip(x0[0, :, :], 0.05, 1.5)
    return np.ascontiguousarray(x0.ravel())


def _build_ir_network(model, info, n_nodes: int, dt: float, indptr, indices, w_nz, l_nz, mon_period: float):
    from tvb.simulator.backend.cpp import _cpp, dfungen
    from tvb.simulator.backend.cpp._ir_lowering_network import _pack_model_params

    ir = _cpp.ir
    params = _pack_model_params(model, n_nodes, model_info=info).astype(np.float32)
    drv = dfungen.pack_derived_data(model).astype(np.float32)
    sv_lo = [-1e30] * info.n_svar
    sv_hi = [1e30] * info.n_svar
    for i, sv in enumerate(info.svar_names):
        b = (getattr(model, "state_variable_boundaries", None) or {}).get(sv)
        if b is not None:
            if np.isfinite(b[0]):
                sv_lo[i] = float(b[0])
            if np.isfinite(b[1]):
                sv_hi[i] = float(b[1])

    sn = ir.SubnetSpec(
        name="ctx",
        model_name=info.name,
        model_id=int(info.id),
        n_nodes=n_nodes,
        n_modes=max(1, int(info.n_modes)),
        dt=dt,
        integrator=ir.IntegratorKind.Heun,
        params=params,
        derived_data=drv,
        sv_lo=sv_lo,
        sv_hi=sv_hi,
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, idx, 0) for idx in range(info.n_svar)],
    )
    cvar0 = int(info.cvar_indices[0]) if len(info.cvar_indices) else 0
    idelays = np.maximum(0, np.rint(l_nz / (2.0 * dt))).astype(np.int32)
    proj = ir.ProjectionSpec(
        name="intra",
        src_subnet=0,
        tgt_subnet=0,
        weights=w_nz,
        indices=indices,
        indptr=indptr,
        idelays=idelays,
        lengths=l_nz,
        cv=2.0,
        scale=0.1,
        coupling_kind=ir.CouplingKind.Linear,
        coupling_params=[1.0, 0.0],
        channels=[ir.ChannelSpec(src_cvars=[cvar0], tgt_cvar=0, target_scale=1.0, tgt_state_cvar=cvar0)],
    )
    spec = ir.NetworkSpec(subnets=[sn], projections=[proj])
    mon = ir.MonitorSpec(
        kind=ir.MonitorKind.TemporalAverage,
        period=mon_period,
        voi_indices=list(range(info.n_svar)),
        scope=ir.MonitorScope.Global,
        subnet_idx=0,
    )
    return spec, [mon]


def _w1_bench_steps(fixed_steps: int | None, n_nodes: int) -> int:
    if fixed_steps is not None:
        return fixed_steps
    if n_nodes <= 68:
        return 10000
    return 2000 if n_nodes == 400 else 500


def _bench_w1_single_case(
    ir, model_name: str, base_m, base_info, expr_m, expr_info, n_nodes: int, n_steps: int, dt: float
) -> dict:
    indptr, indices, w_nz, l_nz = _make_connectome(n_nodes)
    x0 = _make_ic(base_m, n_nodes)
    net_b, mon_b = _build_ir_network(base_m, base_info, n_nodes, dt, indptr, indices, w_nz, l_nz, 10.0 * dt)
    net_e, mon_e = _build_ir_network(expr_m, expr_info, n_nodes, dt, indptr, indices, w_nz, l_nz, 10.0 * dt)
    sess_b = ir.NetworkSession(net_b, mon_b)
    sess_e = ir.NetworkSession(net_e, mon_e)
    repeats = 5 if n_nodes <= 68 else 3
    warmup = 1

    def run_s(s, _x0=x0, _steps=n_steps):
        s.reset()
        s.set_initial_state(0, _x0)
        return s.run(_steps)

    ms_b, out_b = _time_fn(lambda _s=sess_b, _fn=run_s: _fn(_s), warmup=warmup, repeats=repeats)
    ms_e, out_e = _time_fn(lambda _s=sess_e, _fn=run_s: _fn(_s), warmup=warmup, repeats=repeats)
    arr_b = np.asarray(out_b[0][1])
    arr_e = np.asarray(out_e[0][1])
    assert np.all(np.isfinite(arr_b)) and np.all(np.isfinite(arr_e))
    max_diff = float(np.max(np.abs(arr_b - arr_e)))
    ns_tot = n_nodes * n_steps
    return {
        "model": model_name,
        "n_nodes": n_nodes,
        "n_steps": n_steps,
        "hard_ms": ms_b,
        "expr_ms": ms_e,
        "ratio": ms_e / ms_b,
        "hard_mns": ns_tot / (ms_b * 1e-3) / 1e6,
        "expr_mns": ns_tot / (ms_e * 1e-3) / 1e6,
        "max_diff": max_diff,
    }


def bench_w1_node_simd() -> list[dict]:
    from tvb.simulator import models as tvb_models
    from tvb.simulator.backend.cpp import _cpp, expr_compiler

    ir = _cpp.ir
    rows: list[dict] = []
    dt = 0.05
    configs = [
        (tvb_models.ReducedWongWang, [68], 10000),
        (tvb_models.MontbrioPazoRoxin, [1, 16, 68, 400, 4096], None),
        (tvb_models.JansenRit, [68], 10000),
        (tvb_models.KIonEx, [1, 16, 68, 400, 4096], None),
    ]
    expr_compiler.clear_custom_expr_cache()
    try:
        for base_cls, node_list, fixed_steps in configs:
            base_m = base_cls(); base_m.configure()
            sub_cls = type(f"{base_cls.__name__}W1Bench", (base_cls,), {})
            expr_m = sub_cls(); expr_m.configure()
            base_info = ir.find_model_by_name(base_cls.__name__)
            expr_info = expr_compiler.ensure_custom_expr_model(expr_m)
            for n_nodes in node_list:
                n_steps = _w1_bench_steps(fixed_steps, n_nodes)
                rows.append(
                    _bench_w1_single_case(
                        ir, base_cls.__name__, base_m, base_info, expr_m, expr_info, n_nodes, n_steps, dt
                    )
                )
    finally:
        expr_compiler.clear_custom_expr_cache()
    return rows


def bench_adjoint() -> list[dict]:
    from tvb.simulator import models as tvb_models
    from tvb.simulator.backend.cpp import _cpp, expr_compiler

    ir = _cpp.ir
    rows: list[dict] = []
    n_nodes, n_steps, dt = 68, 500, 0.05
    indptr, indices, w_nz, l_nz = _make_connectome(n_nodes)
    expr_compiler.clear_custom_expr_cache()
    try:
        for base_cls in (tvb_models.MontbrioPazoRoxin, tvb_models.JansenRit, tvb_models.KIonEx):
            base_m = base_cls(); base_m.configure()
            sub_cls = type(f"{base_cls.__name__}AdjBench", (base_cls,), {})
            expr_m = sub_cls(); expr_m.configure()
            base_info = ir.find_model_by_name(base_cls.__name__)
            expr_info = expr_compiler.ensure_custom_expr_model(expr_m)
            x0 = _make_ic(base_m, n_nodes)
            net_b, mon_b = _build_ir_network(base_m, base_info, n_nodes, dt, indptr, indices, w_nz, l_nz, 10.0 * dt)
            net_e, mon_e = _build_ir_network(expr_m, expr_info, n_nodes, dt, indptr, indices, w_nz, l_nz, 10.0 * dt)
            sess_b, sess_e = ir.NetworkSession(net_b, mon_b), ir.NetworkSession(net_e, mon_e)
            acfg = ir.AdjointConfig()
            acfg.n_steps = n_steps
            acfg.want_grad_subnet_params = True
            acfg.want_grad_initial_states = True
            acfg.initial_states = [x0.tolist()]
            fcot = [np.ones_like(x0).tolist()]

            ms_b, res_b = _time_fn(lambda _s=sess_b, _c=acfg, _f=fcot: _s.adjoint_grad(_c, _f, []), warmup=1, repeats=5)
            ms_e, res_e = _time_fn(lambda _s=sess_e, _c=acfg, _f=fcot: _s.adjoint_grad(_c, _f, []), warmup=1, repeats=5)
            gb = np.asarray(res_b.grad_subnet_params[0])
            ge = np.asarray(res_e.grad_subnet_params[0])
            assert np.all(np.isfinite(gb)) and np.all(np.isfinite(ge))
            rows.append({
                "model": base_cls.__name__,
                "hard_ms": ms_b,
                "expr_ms": ms_e,
                "ratio": ms_e / ms_b,
                "max_grad_diff": float(np.max(np.abs(gb - ge))),
            })
    finally:
        expr_compiler.clear_custom_expr_cache()
    return rows


def _sweep_bench_steps(is_kionex: bool, n_sweep: int) -> int:
    if is_kionex:
        if n_sweep == 256:
            return 400
        return 200 if n_sweep == 1024 else 100
    return 1000 if n_sweep <= 1024 else 500


def _bench_single_sweep_size(
    ir, model_name: str, cnet_b, mplan_b, cnet_e, mplan_e, x0, lo: float, hi: float,
    n_nodes: int, n_sweep: int, n_steps: int, gpu_dev: str | None, gpu_label: str,
) -> dict:
    print(f"  sweep {model_name} K={n_sweep} steps={n_steps}...", flush=True)
    vals = np.linspace(lo, hi, n_sweep, dtype=np.float32).tolist()
    ov = ir.SweepOverrideSpec(target=ir.OverrideTarget.SubnetParam, index=0, param_idx=0, node_idx=-1, values=vals)
    total_ns = n_sweep * n_nodes * n_steps
    entry = {"model": model_name, "n_sweep": n_sweep, "n_steps": n_steps}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sr_cb = ir.SweepRunner(
            cnet_b, mplan_b,
            ir.SweepConfig(n_sweep=n_sweep, width=8, n_steps=n_steps, retain_traces=False,
                           feature_names=["mean", "std"], feature_params=ir.FeatureParams(),
                           overrides=[ov], initial_states=[x0.tolist()], device="cpu", device_explicit=True),
        )
        sr_ce = ir.SweepRunner(
            cnet_e, mplan_e,
            ir.SweepConfig(n_sweep=n_sweep, width=8, n_steps=n_steps, retain_traces=False,
                           feature_names=["mean", "std"], feature_params=ir.FeatureParams(),
                           overrides=[ov], initial_states=[x0.tolist()], device="cpu", device_explicit=True),
        )
        ms_cb, _ = _time_fn(lambda _sr=sr_cb: (_sr.reset(), _sr.run())[1], warmup=1, repeats=3)
        ms_ce, _ = _time_fn(lambda _sr=sr_ce: (_sr.reset(), _sr.run())[1], warmup=1, repeats=3)
    entry["cpu_hard_ms"] = ms_cb
    entry["cpu_expr_ms"] = ms_ce
    entry["cpu_hard_mns"] = total_ns / (ms_cb * 1e-3) / 1e6
    entry["cpu_expr_mns"] = total_ns / (ms_ce * 1e-3) / 1e6

    if gpu_dev is not None:
        sr_gb = ir.SweepRunner(
            cnet_b, mplan_b,
            ir.SweepConfig(n_sweep=n_sweep, width=8, n_steps=n_steps, retain_traces=False,
                           feature_names=["mean", "std"], feature_params=ir.FeatureParams(),
                           overrides=[ov], initial_states=[x0.tolist()], device=gpu_dev, device_explicit=True),
        )
        sr_ge = ir.SweepRunner(
            cnet_e, mplan_e,
            ir.SweepConfig(n_sweep=n_sweep, width=8, n_steps=n_steps, retain_traces=False,
                           feature_names=["mean", "std"], feature_params=ir.FeatureParams(),
                           overrides=[ov], initial_states=[x0.tolist()], device=gpu_dev, device_explicit=True),
        )
        t0 = time.perf_counter(); sr_gb.run(); cold_gb = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter(); sr_ge.run(); cold_ge = (time.perf_counter() - t0) * 1e3
        ms_gb, res_gb = _time_fn(lambda _sr=sr_gb: (_sr.reset(), _sr.run())[1], warmup=1, repeats=3)
        ms_ge, res_ge = _time_fn(lambda _sr=sr_ge: (_sr.reset(), _sr.run())[1], warmup=1, repeats=3)
        gpu_diff = float(np.max(np.abs(np.asarray(res_gb.features["mean"]) - np.asarray(res_ge.features["mean"]))))
        assert math.isfinite(gpu_diff), f"Non-finite GPU sweep diff on {gpu_dev}: {gpu_diff}"
        entry.update({
            "gpu_dev": gpu_dev,
            "gpu_label": gpu_label,
            "gpu_hard_ms": ms_gb,
            "gpu_expr_ms": ms_ge,
            "gpu_hard_cold_ms": cold_gb,
            "gpu_expr_cold_ms": cold_ge,
            "gpu_hard_mns": total_ns / (ms_gb * 1e-3) / 1e6,
            "gpu_expr_mns": total_ns / (ms_ge * 1e-3) / 1e6,
            "gpu_diff": gpu_diff,
        })
    return entry


def bench_sweeps() -> list[dict]:
    from tvb.simulator import models as tvb_models
    from tvb.simulator.backend.cpp import _cpp, expr_compiler

    ir = _cpp.ir
    if ir.has_metal_device():
        gpu_dev, gpu_label = "metal:0", "Metal"
    elif ir.has_vulkan_device():
        gpu_dev, gpu_label = "vulkan:0", "Vulkan"
    else:
        gpu_dev, gpu_label = None, "GPU"
    rows: list[dict] = []
    n_nodes, dt = 68, 0.05
    indptr, indices, w_nz, l_nz = _make_connectome(n_nodes)
    expr_compiler.clear_custom_expr_cache()
    try:
        for base_cls in (tvb_models.MontbrioPazoRoxin, tvb_models.JansenRit, tvb_models.KIonEx):
            base_m = base_cls(); base_m.configure()
            sub_cls = type(f"{base_cls.__name__}SwpBench", (base_cls,), {})
            expr_m = sub_cls(); expr_m.configure()
            base_info = ir.find_model_by_name(base_cls.__name__)
            expr_info = expr_compiler.ensure_custom_expr_model(expr_m)
            x0 = _make_ic(base_m, n_nodes)
            net_b, mon_b = _build_ir_network(base_m, base_info, n_nodes, dt, indptr, indices, w_nz, l_nz, 10.0 * dt)
            net_e, mon_e = _build_ir_network(expr_m, expr_info, n_nodes, dt, indptr, indices, w_nz, l_nz, 10.0 * dt)
            sess_b, sess_e = ir.NetworkSession(net_b, mon_b), ir.NetworkSession(net_e, mon_e)
            cnet_b, mplan_b = sess_b.compiled_network, sess_b.monitor_plan
            cnet_e, mplan_e = sess_e.compiled_network, sess_e.monitor_plan

            p0 = float(np.asarray(getattr(base_m, base_info.parm_names[0])).ravel()[0])
            lo, hi = (0.9 * p0, 1.1 * p0) if abs(p0) > 0.0 else (-0.2, 0.2)

            for n_sweep in (256, 1024, 4096):
                n_steps = _sweep_bench_steps(base_cls is tvb_models.KIonEx, n_sweep)
                rows.append(
                    _bench_single_sweep_size(
                        ir, base_cls.__name__, cnet_b, mplan_b, cnet_e, mplan_e,
                        x0, lo, hi, n_nodes, n_sweep, n_steps, gpu_dev, gpu_label,
                    )
                )
    finally:
        expr_compiler.clear_custom_expr_cache()
    return rows


def bench_ml_tape() -> list[dict]:
    from tvb.simulator.backend.cpp import _cpp, dl

    has_cblas = bool(_cpp.ml.has_cblas_dispatch())
    gpu_devs = [d for d in dl.available_dl_backends() if d != "cpu"]
    rows: list[dict] = []

    # 1. Dense 2-layer MLP training tape (Accelerate/CBLAS vs Metal GPU)
    B, D_in, D_hid, D_out, n_iter = 256, 128, 256, 32, 20
    rng = np.random.default_rng(11)
    g = dl.Graph()
    w1 = g.param("w1", (D_in, D_hid), rng.normal(0.0, 0.05, (D_in, D_hid)).astype(np.float32))
    w2 = g.param("w2", (D_hid, D_out), rng.normal(0.0, 0.05, (D_hid, D_out)).astype(np.float32))
    g.seal()
    x = g.data("x", (B, D_in))
    tgt = g.data("tgt", (B, D_out))
    h = g.unary(g.matmul(x, w1, B, D_hid, D_in), dl.ops.U_GELU)
    pred = g.matmul(h, w2, B, D_out, D_hid)
    diff = g.sub(pred, tgt)
    loss = g.reduce_sum(g.unary(diff, dl.ops.U_SQUARE), axis=None, scale=1.0 / (B * D_out))
    g.backward(loss)
    g.log_loss(loss)
    g.adam(lambda _k: 1e-3, wd=1e-4)
    batches = [
        {"x": rng.normal(size=(B, D_in)).astype(np.float32), "tgt": rng.normal(size=(B, D_out)).astype(np.float32)}
        for _ in range(n_iter)
    ]
    mlp_tape = g.build(batches, n_iter=n_iter, store_params=False)

    ms_mlp_cpu, out_mlp_cpu = _time_fn(lambda: dl.run_tape(mlp_tape, device="cpu"), warmup=1, repeats=5)
    row_mlp = {
        "workload": f"Dense MLP GEMM (B={B}, {D_in}->{D_hid}->{D_out}, {n_iter} iters, cblas={has_cblas})",
        "cpu_ms": ms_mlp_cpu,
    }
    if gpu_devs:
        dev = gpu_devs[0]
        ms_mlp_gpu, out_mlp_gpu = _time_fn(lambda: dl.run_tape(mlp_tape, device=dev), warmup=1, repeats=5)
        assert np.allclose(out_mlp_cpu["out"], out_mlp_gpu["out"], atol=1e-3, rtol=1e-3)
        row_mlp["gpu_dev"] = dev
        row_mlp["gpu_ms"] = ms_mlp_gpu
        row_mlp["speedup"] = ms_mlp_cpu / ms_mlp_gpu
    rows.append(row_mlp)

    # 2. Full 20-op CT-MHSA training tape
    mhsa_tape = dl.build_ct_mhsa_toy_train_tape(n_iter=20, seed=0, batch=32, store_params=False)
    ms_mhsa_cpu, out_mhsa_cpu = _time_fn(lambda: dl.run_tape(mhsa_tape, device="cpu"), warmup=1, repeats=5)
    row_mhsa = {
        "workload": f"20-op CT-MHSA Training Tape (B=32, {mhsa_tape.n_cmds()} cmds, 20 iters)",
        "cpu_ms": ms_mhsa_cpu,
    }
    if gpu_devs:
        dev = gpu_devs[0]
        ms_mhsa_gpu, out_mhsa_gpu = _time_fn(lambda: dl.run_tape(mhsa_tape, device=dev), warmup=1, repeats=5)
        assert np.allclose(out_mhsa_cpu["out"], out_mhsa_gpu["out"], atol=1e-3, rtol=1e-3)
        row_mhsa["gpu_dev"] = dev
        row_mhsa["gpu_ms"] = ms_mhsa_gpu
        row_mhsa["speedup"] = ms_mhsa_cpu / ms_mhsa_gpu
    rows.append(row_mhsa)
    return rows


def bench_freestanding_engines() -> list[dict]:
    from tvb.simulator.backend.cpp import _cpp

    ir, fit, bif, gd = _cpp.ir, _cpp.fit, _cpp.bifurcation, _cpp.gdist
    rows: list[dict] = []

    # 1. tvb::bifurcation: 201x201 2D VectorField + 8x8 FixedPoints on MontbrioPazoRoxin
    vcfg = bif.VectorField2DConfig()
    vcfg.x_var, vcfg.y_var = 0, 1
    vcfg.x_min, vcfg.x_max = 0.0, 2.0
    vcfg.y_min, vcfg.y_max = -2.0, 1.5
    vcfg.nx, vcfg.ny = 201, 201
    vcfg.fixed_state = [0.5, -0.5]
    ms_vf, vf_res = _time_fn(lambda: bif.evaluate_vector_field_2d("MontbrioPazoRoxin", vcfg), warmup=2, repeats=15)
    ms_fp, fp_res = _time_fn(lambda: bif.find_fixed_points_2d("MontbrioPazoRoxin", vcfg, 8, 8, 1e-8), warmup=2, repeats=15)
    rows.append({
        "engine": "tvb::bifurcation — VectorField2D (201x201, MPR)",
        "median_ms": ms_vf,
        "detail": f"{vf_res.nx * vf_res.ny:,} grid pts ({(vf_res.nx * vf_res.ny)/(ms_vf*1e-3)/1e6:.2f}M pts/s)",
    })
    rows.append({
        "engine": "tvb::bifurcation — FindFixedPoints2D (8x8 seeds, MPR)",
        "median_ms": ms_fp,
        "detail": f"{len(fp_res)} equilibria found",
    })

    # 2. tvb::gdist: 25x25 = 625-vertex, 1152-tri mesh local geodesic CSC (1T vs 4T)
    nx_g, ny_g = 25, 25
    xs, ys = np.meshgrid(np.linspace(0.0, 24.0, nx_g), np.linspace(0.0, 24.0, ny_g))
    zs = 0.5 * np.sin(0.25 * xs) * np.cos(0.25 * ys)
    verts = np.ascontiguousarray(np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()]), dtype=np.float64)
    tris = []
    for r in range(ny_g - 1):
        for c in range(nx_g - 1):
            i0 = r * nx_g + c
            i1 = i0 + 1
            i2 = i0 + nx_g
            i3 = i2 + 1
            tris.append([i0, i1, i2])
            tris.append([i1, i3, i2])
    tri_arr = np.ascontiguousarray(np.asarray(tris, dtype=np.int32))
    ms_gd1, csc1 = _time_fn(lambda: gd.local_gdist_matrix_csc(verts, tri_arr, 6.0, False, 1), warmup=1, repeats=5)
    ms_gd4, _ = _time_fn(lambda: gd.local_gdist_matrix_csc(verts, tri_arr, 6.0, False, 4), warmup=1, repeats=5)
    rows.append({
        "engine": "tvb::gdist — Geodesic CSC (625v/1152f, cutoff=6.0, 1 thread)",
        "median_ms": ms_gd1,
        "detail": f"{len(csc1[0]):,} nnz",
    })
    rows.append({
        "engine": "tvb::gdist — Geodesic CSC (625v/1152f, cutoff=6.0, 4 threads)",
        "median_ms": ms_gd4,
        "detail": f"{ms_gd1 / ms_gd4:.2f}x scaling",
    })

    # 3. tvb::fit: CppFitPosterior + AdamW + Pathfinder + NUTS on 4-node SupHopf connectome
    mb = ir.MosaicBuilder()
    s0 = mb.add_region_subnet("ctx", "SupHopf", 4, 0.2, ir.IntegratorKind.Heun, 1, [])
    w4 = np.array([[0.0, 0.3, 0.1, 0.05], [0.3, 0.0, 0.25, 0.1], [0.1, 0.25, 0.0, 0.3], [0.05, 0.1, 0.3, 0.0]], dtype=np.float32)
    l4 = np.array([[0.0, 4.0, 8.0, 12.0], [4.0, 0.0, 4.0, 8.0], [8.0, 4.0, 0.0, 4.0], [12.0, 8.0, 4.0, 0.0]], dtype=np.float32)
    mb.connect_dense("c", int(s0), int(s0), w4.ravel().tolist(), l4.ravel().tolist(), 2.0, ir.CouplingKind.Linear, [1.0, 0.0], 0.25)
    mb.add_monitor_raw(0.2, [0])
    built = mb.build()

    acfg = ir.AdjointConfig()
    acfg.n_steps = 40
    acfg.collect_outputs = True
    acfg.initial_states = [[0.4, 0.2, -0.3, 0.1, 0.0, 0.1, 0.2, -0.1]]
    fwd = ir.AdjointRunner(built.compiled, built.plan, acfg).forward()

    ts = fit.TrajectoryTargetSpec()
    ts.monitor_idx = 0
    ts.loss = fit.LossKind.Mse
    ts.weight = 25.0
    _, out_arr = fwd.outputs[0]
    arr64 = np.asarray(out_arr, dtype=np.float64)
    ts.target_data = arr64.ravel().tolist()
    ts.target_shape = list(arr64.shape)

    pcfg = fit.CppFitPosteriorConfig()
    pcfg.base_config = acfg
    pcfg.seed_nets = [built.compiled]
    pcfg.seed_plans = [built.plan]
    pcfg.targets = [ts]
    pcfg.theta_dim = 2
    s_a = fit.CppFitSlotSpec(); s_a.kind = fit.CppFitSlotKind.SubnetParam; s_a.sub_idx = 0; s_a.node_idx = -1; s_a.z_start = 0; s_a.z_stop = 1; s_a.bijectors = [fit.BijectorSpec(fit.BijectorKind.Identity, 0.0, 0.0, 1.0)]
    s_g = fit.CppFitSlotSpec(); s_g.kind = fit.CppFitSlotKind.ProjScale; s_g.index = 0; s_g.z_start = 1; s_g.z_stop = 2; s_g.bijectors = [fit.BijectorSpec(fit.BijectorKind.Identity, 0.0, 0.0, 1.0)]
    pcfg.slots = [s_a, s_g]
    gp = fit.CppFitPriorSpec(); gp.kind = fit.CppFitPriorKind.Gaussian; gp.theta_start = 0; gp.theta_len = 2; gp.vec_a = [0.0, 0.0]; gp.vec_b = [10.0, 10.0]
    pcfg.priors = [gp]
    post = fit.CppFitPosterior(pcfg)
    u0 = np.array([0.1, 0.5], dtype=np.float64)

    aw_cfg = fit.CppAdamWRunConfig(); aw_cfg.n_steps = 50; aw_cfg.lr = 0.05
    ms_aw, aw_res = _time_fn(lambda: fit.run_adamw_cpp(post, aw_cfg, u0), warmup=1, repeats=3)
    rows.append({
        "engine": "tvb::fit — CppAdamW (50 iters, 4-node delayed SupHopf)",
        "median_ms": ms_aw,
        "detail": f"loss={aw_res.loss:.4f} ({ms_aw / max(1, aw_res.n_iter):.2f} ms/iter)",
    })

    pf_cfg = fit.PathfinderConfig(); pf_cfg.num_paths = 2; pf_cfg.num_draws = 40; pf_cfg.num_psis_draws = 40; pf_cfg.seed = 2026
    ms_pf, pf_res = _time_fn(lambda: fit.run_pathfinder_cpp(post, pf_cfg), warmup=0, repeats=3)
    rows.append({
        "engine": "tvb::fit — Stan Pathfinder (2 paths x 40 draws)",
        "median_ms": ms_pf,
        "detail": f"{pf_res.n_out_draws} draws",
    })

    nuts_cfg = fit.NutsConfig(); nuts_cfg.num_chains = 2; nuts_cfg.num_warmup = 40; nuts_cfg.num_samples = 40; nuts_cfg.seed = 2027
    u_inits = np.tile(np.asarray(aw_res.z_opt, dtype=np.float64), (2, 1))
    ms_nuts, nuts_res = _time_fn(lambda: fit.run_nuts_cpp(post, nuts_cfg, u_inits), warmup=0, repeats=3)
    rows.append({
        "engine": "tvb::fit — Stan NUTS (2 chains x [40 warmup + 40 samples])",
        "median_ms": ms_nuts,
        "detail": f"{int(nuts_res.num_chains) * int(nuts_res.num_samples)} post-warmup draws ({int(np.sum(nuts_res.n_divergent))} div)",
    })
    return rows


def render_markdown(w1_rows, adj_rows, sw_rows, ml_rows, eng_rows, isa: str, devs: list[str]) -> str:
    lines = [
        "# Performance & Benchmarks {#benchmarks}",
        "",
        "Reproducible native benchmarks across the TVB C++17 SDK generated by `tvb_library/cpp/tools/run_benchmarks.py`.",
        "",
        f"- **Host**: `{platform.machine()}` / `{platform.system()} {platform.release()}` ({os.cpu_count()} logical cores)",
        f"- **Active CPU ISA**: `{isa}`",
        f"- **Sweep Devices**: {', '.join(f'`{d}`' for d in devs)}",
        "- **Connectome Setup**: `68`-node sparse delayed network (~35% density for `N<=68`, bounded degree for `N>=400`), `Heun`, `dt = 0.05`.",
        "",
        "## 1. ExprVm W=1 Node-Axis SIMD vs. Hardcoded C++ (`NetworkSession::run`)",
        "",
        "`ExprProgram::eval_simd<1>` tiles `(n_node * n_modes)` in `16 -> 4 -> 1` SIMD lanes with unit-stride loads on `x`, `c`, `lc`, `dx`.",
        "",
        "| Model | Nodes | Steps | Hardcoded | ExprVm W=1 Node-SIMD | Ratio | Throughput (Hard / Expr M ns/s) | Max Abs Diff |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for r in w1_rows:
        lines.append(
            f"| `{r['model']}` | {r['n_nodes']} | {r['n_steps']} | {r['hard_ms']:.2f} ms | {r['expr_ms']:.2f} ms | **{r['ratio']:.2f}x** | {r['hard_mns']:.1f} / {r['expr_mns']:.1f} | {r['max_diff']:.2e} |"
        )

    lines.extend([
        "",
        "## 2. Reverse-Mode Adjoint VJP (`tvb::fit::adjoint_grad`, 68 nodes × 500 steps)",
        "",
        "| Model | Hardcoded | ExprVm AD | Ratio | Max Grad Diff |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for r in adj_rows:
        lines.append(
            f"| `{r['model']}` | {r['hard_ms']:.2f} ms | {r['expr_ms']:.2f} ms | **{r['ratio']:.2f}x** | {r['max_grad_diff']:.2e} |"
        )

    gpu_label = next((r["gpu_label"] for r in sw_rows if "gpu_label" in r), "GPU")
    lines.extend([
        "",
        f"## 3. Parameter Sweeps: CPU OpenMP (`W=8`) vs. {gpu_label} GPU (68 nodes)",
        "",
        f"| Model | Grid | Steps | CPU OpenMP Hardcoded | CPU OpenMP ExprVm | {gpu_label} Warm (Cold) Hardcoded | {gpu_label} Warm (Cold) ExprVm |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ])
    for r in sw_rows:
        if "gpu_hard_ms" in r:
            g_h = f"{r['gpu_hard_ms']:.1f} ms ({r['gpu_hard_cold_ms']:.0f}, {r['gpu_hard_mns']:.1f}M/s)"
            g_e = f"{r['gpu_expr_ms']:.1f} ms ({r['gpu_expr_cold_ms']:.0f}, {r['gpu_expr_mns']:.1f}M/s)"
        else:
            g_h = g_e = "N/A"
        lines.append(
            f"| `{r['model']}` | {r['n_sweep']} | {r['n_steps']} | {r['cpu_hard_ms']:.1f} ms ({r['cpu_hard_mns']:.1f}M/s) | {r['cpu_expr_ms']:.1f} ms ({r['cpu_expr_mns']:.1f}M/s) | {g_h} | {g_e} |"
        )

    lines.extend([
        "",
        "## 4. `tvb::ml` 20-Op DL Training Tape (CPU CBLAS/Accelerate vs. GPU)",
        "",
        "| Workload | C++ CPU | GPU | GPU Speedup |",
        "| --- | ---: | ---: | ---: |",
    ])
    for r in ml_rows:
        g_col = f"{r['gpu_ms']:.2f} ms (`{r['gpu_dev']}`)" if "gpu_ms" in r else "N/A"
        sp_col = f"**{r['speedup']:.2f}x**" if "speedup" in r else "—"
        lines.append(f"| {r['workload']} | {r['cpu_ms']:.2f} ms | {g_col} | {sp_col} |")

    lines.extend([
        "",
        "## 5. Freestanding Engines (`tvb::bifurcation`, `tvb::gdist`, `tvb::fit`)",
        "",
        "| Benchmark | Median Time | Throughput / Output |",
        "| --- | ---: | --- |",
    ])
    for r in eng_rows:
        lines.append(f"| {r['engine']} | {r['median_ms']:.2f} ms | {r['detail']} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TVB C++17 SDK benchmarks.")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional Markdown file path (e.g. cpp/docs/benchmarks.md).")
    args = parser.parse_args()

    _setup_sys_path()
    from tvb.simulator.backend.cpp import _cpp

    isa = str(_cpp.active_isa())
    devs = [f"{d.id} ({d.name})" for d in _cpp.ir.available_sweep_devices()]
    print(f"Host ISA: {isa} | Devices: {devs}", flush=True)

    print("Running 1/5: ExprVm W=1 Node-SIMD scaling...", flush=True)
    w1_rows = bench_w1_node_simd()
    print("Running 2/5: Adjoint VJP...", flush=True)
    adj_rows = bench_adjoint()
    print("Running 3/5: CPU OpenMP vs GPU sweeps...", flush=True)
    sw_rows = bench_sweeps()
    print("Running 4/5: tvb::ml DL training tapes...", flush=True)
    ml_rows = bench_ml_tape()
    print("Running 5/5: Freestanding engines (bifurcation, gdist, fit/Stan)...", flush=True)
    eng_rows = bench_freestanding_engines()

    md = render_markdown(w1_rows, adj_rows, sw_rows, ml_rows, eng_rows, isa, devs)
    print("\n" + md)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
        print(f"Wrote benchmark report to {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
