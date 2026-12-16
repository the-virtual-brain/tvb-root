# -*- coding: utf-8 -*-
"""Lazy JAX custom_vjp / custom_jvp / vmap wrappers backed by TVB ``_cpp``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import math
import threading
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.simulator.fit._ext import _cpp
from tvb.simulator.fit.params import FitParameter, ParamLayout
from tvb.simulator.fit.problem import FitProblem
from tvb.simulator.fit.targets import TrajectoryTarget

_ir = _cpp.ir


def _pure_callback(jax_mod, fn, result_shape, *args):
    try:
        return jax_mod.pure_callback(fn, result_shape, *args, vmap_method="sequential")
    except TypeError:
        return jax_mod.pure_callback(fn, result_shape, *args)


def is_jax_available() -> bool:
    """Return ``True`` if ``jax`` and ``jaxlib`` are importable without loading JAX."""
    return (
        importlib.util.find_spec("jax") is not None
        and importlib.util.find_spec("jaxlib") is not None
    )


def _require_jax():
    try:
        import jax
        import jax.numpy as jnp

        return jax, jnp
    except ImportError as exc:
        raise ImportError(
            "tvb.simulator.jax requires the optional JAX dependencies. "
            "Install them with: pip install tvb-library[jax]"
        ) from exc


def _make_sim_host_callbacks(
    prob: FitProblem,
    monitor_idx: int,
    pool_memory_budget_bytes: int,
    out_shape: Tuple[int, ...],
):
    """Build pure-NumPy host callbacks for forward/reverse single & batched simulation."""
    seed_list = (
        list(prob.seeds)
        if (prob.seeds is not None and len(prob.seeds) > 0)
        else [None]
    )
    net_plans = [prob._seed_compiled_net(sd) for sd in seed_list]
    inv_seeds = 1.0 / float(len(net_plans))

    # Thread-safe bounded 1-slot LRU cache: (z_bytes) -> (runners, unpacked, y_out)
    _cache_lock = threading.Lock()
    _cache: dict[str, Any] = {"key": None, "runners": None, "unpacked": None, "y": None}

    def _run_fwd_host(z_np: np.ndarray) -> np.ndarray:
        z_arr = np.ascontiguousarray(z_np, dtype=np.float64).ravel()
        key = z_arr.tobytes()
        with _cache_lock:
            if _cache["key"] == key and _cache["y"] is not None:
                return _cache["y"]
        unpacked = prob.layout.unpack(z_arr)
        cfg = prob._build_config(unpacked, compute_grad=True)
        runners = []
        y_acc = np.zeros(out_shape, dtype=np.float64)
        for net_s, plan_s in net_plans:
            runner = _ir.AdjointRunner(net_s, plan_s, cfg)
            fwd = runner.forward()
            runners.append(runner)
            y_acc += np.asarray(fwd.outputs[monitor_idx][1], dtype=np.float64)
        y = np.ascontiguousarray(y_acc * inv_seeds, dtype=np.float32)
        with _cache_lock:
            _cache["key"] = key
            _cache["runners"] = runners
            _cache["unpacked"] = unpacked
            _cache["y"] = y
        return y

    def _run_bwd_host(z_np: np.ndarray, cotan_np: np.ndarray) -> np.ndarray:
        z_arr = np.ascontiguousarray(z_np, dtype=np.float64).ravel()
        z_dtype = np.asarray(z_np).dtype
        key = z_arr.tobytes()
        c_arr = np.ascontiguousarray(cotan_np, dtype=np.float32).reshape(out_shape)
        runners = None
        unpacked = None
        with _cache_lock:
            if _cache["key"] == key and _cache["runners"] is not None:
                runners = _cache["runners"]
                unpacked = _cache["unpacked"]
                _cache["key"] = None
                _cache["runners"] = None
                _cache["unpacked"] = None
        if runners is None:
            unpacked = prob.layout.unpack(z_arr)
            cfg = prob._build_config(unpacked, compute_grad=True)
            runners = []
            for net_s, plan_s in net_plans:
                r = _ir.AdjointRunner(net_s, plan_s, cfg)
                r.forward()
                runners.append(r)

        mon_cotans = [
            c_arr if i == monitor_idx else np.zeros((0,), dtype=np.float32)
            for i in range(len(prob.mon_specs))
        ]
        grad_z = np.zeros(prob.dim, dtype=np.float64)
        for r in runners:
            adj_res = r.backward_from_forward([], mon_cotans)
            grad_z += prob.layout.pack_grad_z(adj_res, unpacked)
        if len(runners) > 1:
            grad_z *= inv_seeds
        for idx in prob.frozen_indices:
            grad_z[idx] = 0.0
        return np.ascontiguousarray(grad_z, dtype=z_dtype)

    def _sim_batch_fwd_host(z_batch_np: np.ndarray) -> np.ndarray:
        zb = np.ascontiguousarray(z_batch_np, dtype=np.float64)
        B = int(zb.shape[0])
        if B == 0:
            return np.empty((0,) + out_shape, dtype=np.float32)
        unpacked_list = [prob.layout.unpack(zb[bi]) for bi in range(B)]
        net0, plan0 = net_plans[-1]
        cfg0 = prob._build_config(unpacked_list[0], compute_grad=False)
        cfg0.collect_final_states = False
        est = _ir.AdjointRunner.estimate_memory_bytes(net0, plan0, cfg0)
        per_run_bytes = max(1, int(est.total_bytes)) * max(1, len(net_plans))
        n_w = max(1, min(B, int(pool_memory_budget_bytes // per_run_bytes)))

        def _fwd_one(unp):
            cfg = prob._build_config(unp, compute_grad=False)
            cfg.collect_final_states = False
            y_acc = np.zeros(out_shape, dtype=np.float64)
            for net_s, plan_s in net_plans:
                fr = _ir.AdjointRunner(net_s, plan_s, cfg).forward()
                y_acc += np.asarray(fr.outputs[monitor_idx][1], dtype=np.float64)
            return np.ascontiguousarray(y_acc * inv_seeds, dtype=np.float32)

        if n_w > 1:
            with ThreadPoolExecutor(max_workers=n_w) as pool:
                ys = list(pool.map(_fwd_one, unpacked_list))
        else:
            ys = [_fwd_one(unp) for unp in unpacked_list]
        return np.stack(ys, axis=0)

    def _sim_batch_bwd_host(
        z_batch_np: np.ndarray, cotan_batch_np: np.ndarray
    ) -> np.ndarray:
        zb = np.ascontiguousarray(z_batch_np, dtype=np.float64)
        cb = np.ascontiguousarray(cotan_batch_np, dtype=np.float32)
        out_dtype = np.asarray(z_batch_np).dtype
        B = int(zb.shape[0])
        tasks = []
        unpacked_list = []
        for bi in range(B):
            unpacked = prob.layout.unpack(zb[bi])
            unpacked_list.append(unpacked)
            cfg = prob._build_config(unpacked, compute_grad=True)
            cfg.collect_outputs = False
            cfg.collect_final_states = False
            mc = [
                np.ascontiguousarray(cb[bi], dtype=np.float32)
                if i == monitor_idx
                else np.zeros((0,), dtype=np.float32)
                for i in range(len(prob.mon_specs))
            ]
            tasks.append(_ir.AdjointBatchTask(cfg, [], mc))
        b_cfg = _ir.AdjointBatchConfig(pool_memory_budget_bytes=pool_memory_budget_bytes)
        grad_accum = np.zeros((B, prob.dim), dtype=np.float64)
        for net_s, plan_s in net_plans:
            b_res = _ir.run_adjoint_batch(net_s, plan_s, tasks, b_cfg)
            for bi, (ar, unp) in enumerate(zip(b_res, unpacked_list)):
                grad_accum[bi] += prob.layout.pack_grad_z(ar, unp)
        if len(net_plans) > 1:
            grad_accum *= inv_seeds
        if prob.frozen_indices:
            grad_accum[:, prob.frozen_indices] = 0.0
        return np.ascontiguousarray(grad_accum, dtype=out_dtype)

    return _run_fwd_host, _run_bwd_host, _sim_batch_fwd_host, _sim_batch_bwd_host


def make_jax_simulator(
    source: Any,
    params: Optional[Sequence[FitParameter]] = None,
    *,
    monitors: Optional[Sequence[Any]] = None,
    subnet_monitors: Optional[Any] = None,
    priors: Sequence[Any] = (),
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    monitor_idx: int = 0,
    burn_in: float = 0.0,
    segment_length: int = 0,
    max_checkpoints: int = 0,
    worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
    pool_memory_budget_bytes: int = 1024 * 1024 * 1024,
    initial_states: Optional[Sequence[np.ndarray]] = None,
    seed: Optional[int] = None,
    seeds: Optional[Sequence[int]] = None,
    profile: Optional[Any] = None,
    rng_mode: Optional[str] = None,
) -> Tuple[Callable[[Any], Any], np.ndarray, ParamLayout]:
    """Build a JAX-differentiable ``sim_fn(z) -> monitor_output`` via ``@jax.custom_vjp``.

    Also supports ``jax.vmap(sim_fn)(z_batch)``, delegating batched evaluations
    directly to ``_cpp.ir.run_adjoint_batch`` with bounded thread memory, and
    stores only compact ``(z,)`` arrays in JAX residuals paired with a 1-slot
    C++ runner cache.
    """
    jax, jnp = _require_jax()

    if isinstance(source, FitProblem):
        conflicts = []
        if params is not None:
            conflicts.append("params")
        if monitors is not None:
            conflicts.append("monitors")
        if subnet_monitors is not None:
            conflicts.append("subnet_monitors")
        if priors:
            conflicts.append("priors")
        if simulation_length is not None:
            conflicts.append("simulation_length")
        if n_steps is not None:
            conflicts.append("n_steps")
        if not math.isclose(burn_in, 0.0, abs_tol=0.0):
            conflicts.append("burn_in")
        if segment_length != 0:
            conflicts.append("segment_length")
        if max_checkpoints != 0:
            conflicts.append("max_checkpoints")
        if worker_scratch_budget_bytes != 256 * 1024 * 1024:
            conflicts.append("worker_scratch_budget_bytes")
        if initial_states is not None:
            conflicts.append("initial_states")
        if seed is not None:
            conflicts.append("seed")
        if seeds is not None:
            conflicts.append("seeds")
        if profile is not None:
            conflicts.append("profile")
        if rng_mode is not None:
            conflicts.append("rng_mode")
        if conflicts:
            raise ValueError(
                f"Unexpected conflicting FitProblem arguments {conflicts} when passing an existing FitProblem."
            )
        prob = source
    else:
        if params is None:
            raise ValueError(
                "make_jax_simulator requires params=... when source is not a FitProblem"
            )
        dummy = TrajectoryTarget(monitor_idx=0, target_data=np.zeros((1, 1)))
        prob = FitProblem(
            source,
            targets=[dummy],
            params=params,
            priors=priors,
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            simulation_length=simulation_length,
            n_steps=n_steps,
            burn_in=burn_in,
            segment_length=segment_length,
            max_checkpoints=max_checkpoints,
            worker_scratch_budget_bytes=worker_scratch_budget_bytes,
            pool_memory_budget_bytes=pool_memory_budget_bytes,
            initial_states=initial_states,
            seed=seed,
            seeds=seeds,
            profile=profile,
            rng_mode=rng_mode,
        )

    n_mons = len(prob.mon_specs)
    eff_mon_idx = int(monitor_idx)
    if eff_mon_idx < 0:
        eff_mon_idx += n_mons
    if eff_mon_idx < 0 or eff_mon_idx >= n_mons:
        raise ValueError(
            f"monitor_idx={monitor_idx} out of range for {n_mons} monitor(s)"
        )

    z0 = prob.initial_z()
    sample_out = np.asarray(prob.predict(z0)[eff_mon_idx][1], dtype=np.float32)
    out_shape = sample_out.shape
    _run_fwd_host, _run_bwd_host, _sim_batch_fwd_host, _sim_batch_bwd_host = (
        _make_sim_host_callbacks(prob, eff_mon_idx, pool_memory_budget_bytes, out_shape)
    )

    @jax.custom_vjp
    def _single_sim(z):
        shape_out = jax.ShapeDtypeStruct(out_shape, jnp.float32)
        return _pure_callback(jax, _run_fwd_host, shape_out, z)

    def _single_fwd(z):
        y = _single_sim(z)
        return y, (z,)  # Compact residual only; zero large intermediate tensors in XLA

    def _single_bwd(res, g_y):
        (z,) = res
        grad_shape = jax.ShapeDtypeStruct((prob.dim,), z.dtype)
        grad_z = _pure_callback(jax, _run_bwd_host, grad_shape, z, g_y)
        return (grad_z,)

    _single_sim.defvjp(_single_fwd, _single_bwd)

    @jax.custom_batching.custom_vmap
    def sim_fn(z):
        z_arr = jnp.asarray(z)
        if z_arr.ndim != 1 or z_arr.shape[0] != prob.dim:
            raise ValueError(f"Expected 1D parameter vector of length {prob.dim}, got shape {z_arr.shape}")
        return _single_sim(z_arr)

    @sim_fn.def_vmap
    def _sim_vmap(axis_size, in_batched, z_batch):
        if not in_batched[0]:
            return _single_sim(z_batch), False

        @jax.custom_vjp
        def _batch_impl(zb):
            b_shape = jax.ShapeDtypeStruct((axis_size,) + out_shape, jnp.float32)
            return _pure_callback(jax, _sim_batch_fwd_host, b_shape, zb)

        def _batch_fwd(zb):
            return _batch_impl(zb), (zb,)

        def _batch_bwd(res, g_yb):
            (zb,) = res
            g_shape = jax.ShapeDtypeStruct((axis_size, prob.dim), zb.dtype)
            gzb = _pure_callback(jax, _sim_batch_bwd_host, g_shape, zb, g_yb)
            return (gzb,)

        _batch_impl.defvjp(_batch_fwd, _batch_bwd)
        return _batch_impl(z_batch), True

    return sim_fn, z0, prob.layout


def make_jax_loss(fit_problem: Any, **fit_kwargs) -> Callable[[Any], Any]:
    """Wrap a :class:`~tvb.simulator.fit.FitProblem` (or construct one) for JAX/Optax/BlackJAX."""
    jax, jnp = _require_jax()
    if isinstance(fit_problem, FitProblem):
        if fit_kwargs:
            raise ValueError(
                f"Unexpected extra FitProblem keyword arguments {sorted(fit_kwargs)} when passing an existing FitProblem."
            )
        prob = fit_problem
    else:
        prob = FitProblem(fit_problem, **fit_kwargs)

    _cache_lock = threading.Lock()
    _cache: dict[str, Any] = {"key": None, "loss": 0.0, "grad": None}

    def _eval_loss_host(z_np: np.ndarray) -> np.ndarray:
        z_arr = np.ascontiguousarray(z_np, dtype=np.float64).ravel()
        key = z_arr.tobytes()
        ev = prob.evaluate(z_arr, compute_grad=True)
        grad_copy = np.ascontiguousarray(ev.grad_z, dtype=np.float64)
        with _cache_lock:
            _cache["key"] = key
            _cache["loss"] = float(ev.loss)
            _cache["grad"] = grad_copy
        return np.asarray(ev.loss, dtype=np.asarray(z_np).dtype)

    def _eval_grad_host(z_np: np.ndarray, g_scalar_np: np.ndarray) -> np.ndarray:
        z_arr = np.ascontiguousarray(z_np, dtype=np.float64).ravel()
        key = z_arr.tobytes()
        grad_z = None
        with _cache_lock:
            if _cache["key"] == key and _cache["grad"] is not None:
                grad_z = _cache["grad"]
        if grad_z is None:
            _, grad_z = prob.loss_and_grad(z_arr)
        g_s = float(np.asarray(g_scalar_np).item())
        return np.ascontiguousarray(g_s * grad_z, dtype=np.asarray(z_np).dtype)

    @jax.custom_vjp
    def _loss_impl(z):
        shape_out = jax.ShapeDtypeStruct((), z.dtype)
        return _pure_callback(jax, _eval_loss_host, shape_out, z)

    def _loss_fwd(z):
        val = _loss_impl(z)
        return val, (z,)

    def _loss_bwd(res, g_scalar):
        (z,) = res
        g_shape = jax.ShapeDtypeStruct((prob.dim,), z.dtype)
        grad_z = _pure_callback(jax, _eval_grad_host, g_shape, z, g_scalar)
        return (grad_z,)

    _loss_impl.defvjp(_loss_fwd, _loss_bwd)

    def loss_fn(z):
        z_arr = jnp.asarray(z)
        if z_arr.ndim != 1 or z_arr.shape[0] != prob.dim:
            raise ValueError(f"Expected 1D parameter vector of length {prob.dim}, got shape {z_arr.shape}")
        return _loss_impl(z_arr)

    return loss_fn


def make_jax_model_dfun(
    model_name: Union[str, Any],
    *,
    derived: Optional[np.ndarray] = None,
    include_derived_jac: bool = True,
    rs_nu: Optional[int] = None,
    rs_nv: Optional[int] = None,
    rs_corrected_d_p: Optional[bool] = None,
) -> Callable[..., Any]:
    """Wrap C++ neural mass ``dfun(x, c, p[, lc])`` with ``@jax.custom_jvp`` supporting ``jvp``, ``grad``, ``vjp``, and ``vmap``."""
    jax, jnp = _require_jax()
    if isinstance(model_name, str):
        eff_name = model_name
        info = _ir.find_model_by_name(eff_name)
        if info is None:
            raise ValueError(f"Unknown C++ IR model {eff_name!r}")
        eff_rs_nu = 1500 if rs_nu is None else int(rs_nu)
        eff_rs_nv = 1500 if rs_nv is None else int(rs_nv)
        eff_rs_corr = True if rs_corrected_d_p is None else bool(rs_corrected_d_p)
    else:
        from tvb.simulator.backend.cpp.ir_adapters import _lookup_model_info

        info = _lookup_model_info(model_name, allow_custom=False)
        eff_name = str(info.name)
        eff_rs_nu = (
            int(getattr(model_name, "nu", 1500)) if rs_nu is None else int(rs_nu)
        )
        eff_rs_nv = (
            int(getattr(model_name, "nv", 1500)) if rs_nv is None else int(rs_nv)
        )
        eff_rs_corr = (
            bool(getattr(model_name, "corrected_d_p", True))
            if rs_corrected_d_p is None
            else bool(rs_corrected_d_p)
        )

    drv_const = (
        None
        if derived is None
        else np.ascontiguousarray(derived, dtype=np.float64)
    )
    mode_coupled = (
        bool(getattr(info, "mode_coupled", False))
        or int(getattr(info, "id", -1)) in (120, 121)
        or eff_name in ("ReducedSetFitzHughNagumo", "ReducedSetHindmarshRose")
    )

    def _resolve_drv_arg(p_np, n_modes: int, np_dt):
        if drv_const is not None:
            return np.ascontiguousarray(drv_const, dtype=np_dt)
        if eff_name in ("ReducedSetFitzHughNagumo", "ReducedSetHindmarshRose") and (
            eff_rs_nu != 1500
            or eff_rs_nv != 1500
            or (eff_name == "ReducedSetHindmarshRose" and not eff_rs_corr)
        ):
            p_arr = np.asarray(p_np, dtype=np.float64)
            p0 = p_arr if p_arr.ndim == 1 else p_arr[0]
            drv_raw = _ir.recompute_reduced_set_derived(
                eff_name,
                np.ascontiguousarray(p0, dtype=np.float64),
                n_modes=int(n_modes),
                nu=eff_rs_nu,
                nv=eff_rs_nv,
                corrected_d_p=eff_rs_corr,
                with_jac=False,
            )
            return np.ascontiguousarray(drv_raw, dtype=np_dt)
        return None

    def _make_jac_host(with_lc: bool):
        def _jac_host(*arrays):
            if with_lc:
                x_np, c_np, p_np, lc_np = arrays
            else:
                x_np, c_np, p_np = arrays
                lc_np = None
            dt_str = "float64" if np.asarray(x_np).dtype == np.float64 else "float32"
            np_dt = np.float64 if dt_str == "float64" else np.float32
            drv_arg = _resolve_drv_arg(p_np, int(x_np.shape[2]), np_dt)
            lc_arg = None if lc_np is None else np.ascontiguousarray(lc_np, dtype=np_dt)
            res = _ir.eval_model_jacobian(
                eff_name,
                np.ascontiguousarray(x_np, dtype=np_dt),
                np.ascontiguousarray(c_np, dtype=np_dt),
                np.ascontiguousarray(p_np, dtype=np_dt),
                derived=drv_arg,
                lc=lc_arg,
                wrt="all",
                dtype=dt_str,
                include_derived_jac=bool(include_derived_jac),
                rs_nu=eff_rs_nu,
                rs_nv=eff_rs_nv,
                rs_corrected_d_p=eff_rs_corr,
            )
            outs = (
                np.ascontiguousarray(res["dx"], dtype=np_dt),
                np.ascontiguousarray(res["J_x"], dtype=np_dt),
                np.ascontiguousarray(res["J_c"], dtype=np_dt),
                np.ascontiguousarray(res["J_p"], dtype=np_dt),
            )
            if with_lc and lc_np is not None:
                j_lc = res.get("J_lc")
                if j_lc is None:
                    j_lc = np.zeros(
                        (x_np.shape[1], x_np.shape[2], x_np.shape[0], lc_np.shape[0]),
                        dtype=np_dt,
                    )
                return outs + (np.ascontiguousarray(j_lc, dtype=np_dt),)
            return outs

        return _jac_host

    _jac_host_no_lc = _make_jac_host(False)
    _jac_host_with_lc = _make_jac_host(True)

    def _dfun_host_no_lc(x_np, c_np, p_np):
        dt_str = "float64" if np.asarray(x_np).dtype == np.float64 else "float32"
        np_dt = np.float64 if dt_str == "float64" else np.float32
        drv_arg = _resolve_drv_arg(p_np, int(x_np.shape[2]), np_dt)
        res = _ir.eval_model_jacobian(
            eff_name,
            np.ascontiguousarray(x_np, dtype=np_dt),
            np.ascontiguousarray(c_np, dtype=np_dt),
            np.ascontiguousarray(p_np, dtype=np_dt),
            derived=drv_arg,
            wrt="state",
            dtype=dt_str,
            include_derived_jac=bool(include_derived_jac),
            rs_nu=eff_rs_nu,
            rs_nv=eff_rs_nv,
            rs_corrected_d_p=eff_rs_corr,
        )
        return np.ascontiguousarray(res["dx"], dtype=np_dt)

    def _dfun_host_with_lc(x_np, c_np, p_np, lc_np):
        dt_str = "float64" if np.asarray(x_np).dtype == np.float64 else "float32"
        np_dt = np.float64 if dt_str == "float64" else np.float32
        drv_arg = _resolve_drv_arg(p_np, int(x_np.shape[2]), np_dt)
        res = _ir.eval_model_jacobian(
            eff_name,
            np.ascontiguousarray(x_np, dtype=np_dt),
            np.ascontiguousarray(c_np, dtype=np.float64 if np_dt == np.float64 else np.float32),
            np.ascontiguousarray(p_np, dtype=np_dt),
            derived=drv_arg,
            lc=np.ascontiguousarray(lc_np, dtype=np_dt),
            wrt="state",
            dtype=dt_str,
            include_derived_jac=bool(include_derived_jac),
            rs_nu=eff_rs_nu,
            rs_nv=eff_rs_nv,
            rs_corrected_d_p=eff_rs_corr,
        )
        return np.ascontiguousarray(res["dx"], dtype=np_dt)

    def _shapes_for_jac(x_arr, c_arr, p_arr, lc_arr=None):
        S, N, M = x_arr.shape
        C = c_arr.shape[0]
        P = int(p_arr.shape[-1])
        dt = x_arr.dtype
        jx_sh = (N, S * M, S * M) if mode_coupled else (N, M, S, S)
        jc_sh = (N, S * M, C * M) if mode_coupled else (N, M, S, C)
        shapes = [
            jax.ShapeDtypeStruct((S, N, M), dt),
            jax.ShapeDtypeStruct(jx_sh, dt),
            jax.ShapeDtypeStruct(jc_sh, dt),
            jax.ShapeDtypeStruct((N, M, S, P), dt),
        ]
        if lc_arr is not None:
            L = lc_arr.shape[0]
            shapes.append(jax.ShapeDtypeStruct((N, M, S, L), dt))
        return tuple(shapes)

    def _contract_tangent(J_x, J_c, J_p, xd, cd, pd, x_shape, J_lc=None, lcd=None):
        S, N, M = x_shape
        tdx = jnp.zeros(x_shape, dtype=J_x.dtype)
        if not isinstance(xd, jax.custom_derivatives.SymbolicZero):
            if mode_coupled:
                xd_f = jnp.transpose(xd, (1, 0, 2)).reshape(N, S * M)
                tdx = tdx + jnp.transpose(
                    jnp.einsum("nij,nj->ni", J_x, xd_f).reshape(N, S, M), (1, 0, 2)
                )
            else:
                tdx = tdx + jnp.einsum("nmsr,rnm->snm", J_x, xd)
        if not isinstance(cd, jax.custom_derivatives.SymbolicZero):
            C = cd.shape[0]
            if mode_coupled:
                cd_f = jnp.transpose(cd, (1, 0, 2)).reshape(N, C * M)
                tdx = tdx + jnp.transpose(
                    jnp.einsum("nij,nj->ni", J_c, cd_f).reshape(N, S, M), (1, 0, 2)
                )
            else:
                tdx = tdx + jnp.einsum("nmsc,cnm->snm", J_c, cd)
        if not isinstance(pd, jax.custom_derivatives.SymbolicZero):
            if pd.ndim == 1:
                tdx = tdx + jnp.einsum("nmsp,p->snm", J_p, pd)
            elif pd.shape[0] == 1 and N > 1:
                tdx = tdx + jnp.einsum("nmsp,p->snm", J_p, pd[0])
            else:
                tdx = tdx + jnp.einsum("nmsp,np->snm", J_p, pd)
        if J_lc is not None and lcd is not None and not isinstance(lcd, jax.custom_derivatives.SymbolicZero):
            tdx = tdx + jnp.einsum("nmsl,lnm->snm", J_lc, lcd)
        return tdx

    @jax.custom_jvp
    def _core_no_lc(x_3d, c_3d, p_in):
        out_shape = jax.ShapeDtypeStruct(x_3d.shape, x_3d.dtype)
        return _pure_callback(jax, _dfun_host_no_lc, out_shape, x_3d, c_3d, p_in)

    @_core_no_lc.defjvp
    def _core_no_lc_jvp(primals, tangents):
        x_3d, c_3d, p_in = primals
        xd, cd, pd = tangents
        dx, J_x, J_c, J_p = _pure_callback(
            jax, _jac_host_no_lc, _shapes_for_jac(x_3d, c_3d, p_in), x_3d, c_3d, p_in
        )
        return dx, _contract_tangent(J_x, J_c, J_p, xd, cd, pd, x_3d.shape)

    @jax.custom_jvp
    def _core_with_lc(x_3d, c_3d, p_in, lc_3d):
        out_shape = jax.ShapeDtypeStruct(x_3d.shape, x_3d.dtype)
        return _pure_callback(jax, _dfun_host_with_lc, out_shape, x_3d, c_3d, p_in, lc_3d)

    @_core_with_lc.defjvp
    def _core_with_lc_jvp(primals, tangents):
        x_3d, c_3d, p_in, lc_3d = primals
        xd, cd, pd, lcd = tangents
        dx, J_x, J_c, J_p, J_lc = _pure_callback(
            jax,
            _jac_host_with_lc,
            _shapes_for_jac(x_3d, c_3d, p_in, lc_3d),
            x_3d,
            c_3d,
            p_in,
            lc_3d,
        )
        return dx, _contract_tangent(J_x, J_c, J_p, xd, cd, pd, x_3d.shape, J_lc=J_lc, lcd=lcd)

    def dfun_fn(x, c, p, lc=None):
        was_2d = (x.ndim == 2)
        x_3d = x[:, :, None] if x.ndim == 2 else x
        c_3d = c[:, :, None] if c.ndim == 2 else c
        if lc is None:
            out = _core_no_lc(x_3d, c_3d, p)
        else:
            lc_3d = lc[:, :, None] if lc.ndim == 2 else lc
            out = _core_with_lc(x_3d, c_3d, p, lc_3d)
        return out[:, :, 0] if was_2d else out

    return dfun_fn
