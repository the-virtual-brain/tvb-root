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

"""Notebook-friendly sugar over the SIMD C++ parameter sweep.

Wraps :class:`CppBackend.sweep` with ergonomics for interactive use:

* build the swept-parameter dict from bare names (``subnet.param``,
  ``proj.attr`` or the ``coupling_scale`` alias), with helpful errors that
  list valid choices;
* tqdm progress; auto SIMD lane width;
* results come back as a :class:`SweepResult` with pandas
  :meth:`to_dataframe` and a floating :meth:`features` table computed over
  the per-sweep monitor time series (see ``tvb.simulator.backend.cpp.features``).

Example
-------
.. code-block:: python

    from tvb.simulator.backend.cpp import notebook as nb

    res = nb.sweep(network, 2000,
                   coupling_scale=np.linspace(0.2, 2.0, 40),
                   progress=True)
    df  = res.to_dataframe(svar=0)                 # param + per-node columns
    f   = res.features(["mean", "std", "rms"], fs=1/dt)
    ax  = plt.plot(res.sweep_values[:, 0], f["rms"].mean(axis=1))
"""

from __future__ import annotations

import os
import platform
import sys
import time

from typing import Any, Mapping, Optional

import numpy as np

from tvb.simulator.backend.mosaic_common import (
    SweepResult,
    _is_classic_simulator,
    _is_mosaic_simulator,
    _resolve_sweep_steps,
    _validate_multi_dt,
)
from .backend import CppBackend

__all__ = ["sweep", "available_sweep_params", "default_width", "SweepResult"]

_VALID_WIDTHS = (1, 4, 8, 16)


def _default_workers():
    if sys.platform == "emscripten":
        return 1
    return max(1, (os.cpu_count() or 2) // 2)


def default_width(n_sweeps: int, ns: "NetworkSet" = None) -> int:
    """SIMD lane width.  The C++ core instantiates widths ``(1, 4, 8, 16)``;
    we default to ``4`` on Emscripten/WASM (128-bit ``-msimd128``) and
    ARM64/AArch64 (128-bit NEON) and ``8`` on x86_64, falling back to ``1``
    only for very large networks where a SIMD block would be memory-heavy.
    Leftover lanes in a final block are safely padded, so a SIMD width is
    fine even when ``n_sweeps`` is small."""
    arch = platform.machine().lower()
    if sys.platform == "emscripten" or arch in ("arm64", "aarch64"):
        w = 4
    else:
        w = 8
    if ns is not None:
        if _is_classic_simulator(ns):
            nodes = int(
                getattr(ns, "number_of_nodes", 0)
                or getattr(getattr(ns, "connectivity", None), "number_of_regions", 0)
            )
        else:
            target = ns.nets if _is_mosaic_simulator(ns) else ns
            nodes = sum(int(getattr(sn, "nnodes", 0)) for sn in target.subnets)
        if nodes * w > 100_000:
            return 1
    return w


def available_sweep_params(ns: "NetworkSet", monitors=None, subnet_monitors=None):
    """List valid swept-parameter keys for *ns*.

    Accepts a :class:`~tvb.simulator.mosaic.NetworkSet`,
    :class:`~tvb.simulator.mosaic.Simulator` (unwrapping ``sim.nets``),
    or classic :class:`~tvb.simulator.simulator.Simulator`.
    """
    if _is_classic_simulator(ns):
        from tvb.simulator.fit import available_fit_params

        return available_fit_params(ns, monitors=monitors)
    if _is_mosaic_simulator(ns):
        return ns.nets.available_sweep_params(
            monitors=monitors, subnet_monitors=subnet_monitors
        )
    return ns.available_sweep_params(
        monitors=monitors, subnet_monitors=subnet_monitors
    )


def _raise_sweep_param_hint(exc: ValueError, target: Any, monitors=None) -> None:
    """Re-raise unknown-parameter sweep ValueErrors with valid parameter suggestions."""
    err_l = str(exc).lower()
    tokens = (
        "cannot resolve sweep parameter",
        "unknown coupling parameter",
        "unknown parameter",
        "not in compiled parameter table",
        "not found",
        "could not match parameter",
    )
    if target is None or not any(tok in err_l for tok in tokens):
        raise exc
    opts = available_sweep_params(target, monitors=monitors)
    if hasattr(opts, "pretty"):
        msg = f"{exc}\nAvailable parameters:\n{opts.pretty()}"
    else:
        msg = (
            f"{exc}\nTry one of: coupling {opts['coupling']}; "
            f"model {opts['model'][:12]}...; "
            f"projection attrs e.g. {opts['projection'][:6]}"
        )
        if opts.get("stimulus"):
            msg += f"; stimulus {opts['stimulus'][:6]}"
    raise ValueError(msg) from exc


def _resolve_sweep_param_grid(sweeps: Mapping[str, Any], *, grid: bool) -> dict[str, np.ndarray]:
    """Validate sweep parameter arrays and optionally expand a Cartesian grid."""
    param_map = {name: np.asarray(vals, dtype=np.float32) for name, vals in sweeps.items()}
    if not param_map:
        raise ValueError("sweep() needs at least one swept parameter, e.g. "
                         "sweep(ns, nstep, coupling_scale=[...])")
    for name, values in param_map.items():
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"sweep parameter {name!r} must be a nonempty 1-D array")
    if grid:
        param_map = dict(zip(param_map, (a.ravel() for a in np.meshgrid(
            *param_map.values(), indexing="ij"))))
    else:
        lengths = {name: values.size for name, values in param_map.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(
                f"sweep parameters must have the same length when grid=False, got {lengths}"
            )
    return param_map


def _sweep_classic_simulator(
    sim,
    param_map: dict[str, np.ndarray],
    *,
    nstep: Optional[int],
    n_steps: Optional[int],
    simulation_length: Optional[float],
    width,
    workers: Optional[int],
    monitor: Optional[str],
    monitors: Optional[Any],
    monitor_period: int,
    initial_states: Optional[list],
    features,
    feature_params: dict = None,
    rng_mode: Optional[str],
    seed: Optional[int],
    noise_seeds,
    shared_noise: bool,
    retain_traces: bool,
    progress,
    device: Optional[str] = None,
) -> SweepResult:
    """Run a SIMD IR sweep over a classic Simulator and package as SweepResult."""
    from . import ir_adapters as _ir_adapters

    if getattr(sim, "current_state", None) is None or getattr(sim, "history", None) is None:
        sim.configure()
    n = len(next(iter(param_map.values())))
    if width is None or width == "auto":
        width = default_width(n, sim)
    if isinstance(width, bool) or width not in _VALID_WIDTHS:
        raise ValueError(
            f"width={width}: supported SIMD widths are {_VALID_WIDTHS}. "
            f"Pass width in {_VALID_WIDTHS} or leave it auto."
        )
    width = int(width)
    eff_workers = _default_workers() if workers is None else int(workers)
    if rng_mode is not None and rng_mode not in ("numpy", "philox"):
        raise ValueError(f"rng_mode must be 'numpy' or 'philox', got {rng_mode!r}")

    eff_monitors = monitors
    if eff_monitors is None and monitor is not None:
        from tvb.simulator import monitors as tvb_mon

        dt_cl = float(sim.integrator.dt)
        mon_k = str(monitor).lower()
        if mon_k == "raw":
            eff_monitors = [tvb_mon.Raw()]
        elif mon_k == "tavg":
            eff_monitors = [tvb_mon.TemporalAverage(period=max(dt_cl, monitor_period * dt_cl))]
        elif mon_k == "bold":
            eff_monitors = [tvb_mon.Bold()]
        else:
            raise ValueError(f"Unsupported monitor shorthand {monitor!r} for classic sweep; pass monitors=[...].")

    if nstep is None and n_steps is None and simulation_length is None:
        simulation_length = float(sim.simulation_length)

    t0 = time.perf_counter()
    try:
        ir_kw = dict(
            nstep=nstep,
            param_grid=param_map,
            monitors=eff_monitors,
            initial_states=initial_states,
            width=width,
            n_workers=eff_workers,
            retain_traces=bool(retain_traces),
            features=features,
            shared_noise=bool(shared_noise),
            seed=seed,
            row_seeds=noise_seeds,
            rng_mode=rng_mode,
            n_steps=n_steps,
            simulation_length=simulation_length,
        )
        if feature_params is not None:
            ir_kw["feature_params"] = feature_params
        if device is not None:
            ir_kw["device"] = device
        ir_res = _ir_adapters.run_ir_sweep(sim, **ir_kw)
    except ValueError as e:
        _raise_sweep_param_hint(e, sim, monitors=eff_monitors)
    elapsed = time.perf_counter() - t0

    param_keys = [str(k) for k in param_map.keys()]
    cols = [np.asarray(v, dtype=np.float32).ravel() for v in param_map.values()]
    sweep_values = (
        np.column_stack(cols).astype(np.float32)
        if len(cols) > 1
        else cols[0].reshape(-1, 1)
    )
    mon_outputs = list(getattr(ir_res, "monitor_outputs", ()) or ())
    if mon_outputs and bool(retain_traces):
        t0_arr, d0_arr = mon_outputs[0]
        times = np.asarray(t0_arr, dtype=np.float64)
        d0 = np.asarray(d0_arr, dtype=np.float32)
        tavg = {"classic": d0}
        merged_tavg = d0
    else:
        times = np.zeros(0, dtype=np.float64)
        tavg = {}
        merged_tavg = None
    raw_feats = dict(ir_res.features) if getattr(ir_res, "features", None) else None
    online_features = (
        {"classic": _ir_adapters._normalize_sweep_feature_dict(raw_feats)}
        if raw_feats
        else None
    )
    fp_wins = None
    if feature_params is not None:
        eff_fp_nb = _ir_adapters._lower_feature_params(feature_params)
        if eff_fp_nb.windows_ms:
            fp_wins = [tuple(map(float, w)) for w in eff_fp_nb.windows_ms]
    res = SweepResult(
        tavg=tavg,
        merged_tavg=merged_tavg,
        ctavg={},
        times=times,
        sweep_values=sweep_values,
        backend=f"cpp-ir(width={width},threads={eff_workers})",
        elapsed=float(elapsed),
        param_keys=param_keys,
        online_features=online_features,
        online_feature_windows=fp_wins,
    )
    res.monitor_outputs = mon_outputs
    res.n_sweep = int(getattr(ir_res, "n_sweep", sweep_values.shape[0]))
    if progress is True:
        try:
            import tqdm.auto

            with tqdm.auto.tqdm(total=res.n_sweep, desc=res.backend, unit="row") as pbar:
                pbar.update(res.n_sweep)
        except Exception:
            pass
    return res


def sweep(
    network_set,
    nstep: Optional[int] = None,
    *,
    progress: bool = False,
    width=None,
    workers: int = None,
    n_workers: Optional[int] = None,
    monitor: Optional[str] = None,
    monitors: Optional[Any] = None,
    monitor_period: int = 1,
    bold_period: float = None,
    chunk_size: int = None,
    initial_states: list = None,
    node_indices: dict = None,
    features=None,
    grid: bool = False,
    bw: dict = None,
    rng_mode: str = None,
    seed: int = None,
    noise_seeds=None,
    shared_noise: bool = False,
    retain_traces: bool = True,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    feature_params: dict = None,
    device: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
    **sweeps,
) -> SweepResult:
    """Run a multithreaded SIMD parameter sweep on *network_set*.

    Parameters
    ----------
    network_set : tvb.simulator.mosaic.NetworkSet
        The (arbitrarily complex, multi-subnet / multi-mode) network to sweep.
    nstep : int
        Integration steps per sweep member.
    progress : bool
        Show a tqdm progress bar over the SIMD lane-groups.
    width : int or "auto"/None
        SIMD lane count per batch in ``(1, 4, 8, 16)``; defaults to
        :func:`default_width`.
    workers : int
        Parallel lane-group threads; defaults to half the CPU count (1 on
        Emscripten).
    monitor : str
        Monitor mode forwarded to :meth:`CppBackend.sweep` (defaults to
        ``'tavg'`` for ``NetworkSet``, or inherits configured monitors when
        passed a ``mosaic.Simulator`` with attached monitors).
    monitor_period : int
        Sampling period in steps for temporal-average monitors.
    bold_period : float, optional
        BOLD repetition time in ms when requested.
    chunk_size : int, optional
        Step chunk size forwarded to :meth:`CppBackend.sweep`.
    initial_states : list, optional
        Per-subnet initial state arrays forwarded to
        :meth:`CppBackend.sweep`.
    node_indices : dict, optional
        Mapping from subnetwork name to global node indices forwarded to
        :meth:`CppBackend.sweep`.
    features : sequence of str, optional
        Optional online streaming feature names to compute during the sweep.
    grid : bool
        If True, sweep the Cartesian product rather than pairing values.
        Parameters follow keyword insertion order, with the last varying
        fastest (equivalent to ``meshgrid(..., indexing="ij")`` flattened in
        C order). Each row of ``result.sweep_values`` aligns with the same
        sweep axis in monitor outputs and feature tables.
    bw : dict, optional
        Explicit BW placements forwarded to the backend: ``global`` is a
        BalloonWindkessel monitor and ``local`` maps subnetwork names to such
        monitors. Each result has its own midpoint grid in ``bw_global`` or
        ``bw_local``. BW is fractional BOLD change, not HRF ``monitor='bold'``.
    rng_mode : {"numpy", "philox"}, optional
        Stochastic RNG mode forwarded when supported by
        :meth:`CppBackend.sweep`. Defaults to the backend's sweep default
        (or ``msim.rng_mode`` for a ``mosaic.Simulator``).
    seed : int, optional
        Base random seed for stochastic sweeps.
    shared_noise : bool, default=False
        If True, share the same noise realization across sweep members.
    retain_traces : bool, default=True
        Whether to retain full monitor time-series traces in the result.
    **sweeps : dict[str, array-like]
        Each key names a parameter to sweep and its value the 1-D values.
        Valid key forms (see :func:`available_sweep_params`):
        ``'coupling_scale'`` alias, ``'{proj_name}.{attr}'`` projection cfun
        attribute, ``'{proj_name}.scale'``, ``'{subnet}.{param}'`` model
        parameter, or ``'{subnet}.stim.{idx}.scale'``.  All arrays must
        have the same length and are paired elementwise (lockstep zip) by
        default. With ``grid=True`` lengths may differ; each must be nonempty
        and one-dimensional.
    """
    if isinstance(nstep, Mapping) and params is None:
        params = nstep
        nstep = None
    merged_sweeps: dict[str, Any] = {}
    if params is not None:
        merged_sweeps.update(params)
    overlap = set(merged_sweeps).intersection(sweeps)
    if overlap:
        raise ValueError(
            f"Duplicate sweep parameter(s) specified in both params= and kwargs: {sorted(overlap)}"
        )
    merged_sweeps.update(sweeps)

    if workers is None and n_workers is not None:
        workers = n_workers

    param_map = _resolve_sweep_param_grid(merged_sweeps, grid=grid)

    if _is_classic_simulator(network_set):
        return _sweep_classic_simulator(
            network_set,
            param_map,
            nstep=nstep,
            n_steps=n_steps,
            simulation_length=simulation_length,
            width=width,
            workers=workers,
            monitor=monitor,
            monitors=monitors,
            monitor_period=monitor_period,
            initial_states=initial_states,
            features=features,
            feature_params=feature_params,
            rng_mode=rng_mode,
            seed=seed,
            noise_seeds=noise_seeds,
            shared_noise=shared_noise,
            retain_traces=retain_traces,
            progress=progress,
            device=device,
        )

    msim_src = None
    eff_rng_mode = rng_mode
    if _is_mosaic_simulator(network_set):
        msim_src = network_set
        if not getattr(msim_src, "_configured", False):
            msim_src.configure()
        network_set = msim_src.nets
        if (
            nstep is None
            and n_steps is None
            and simulation_length is None
            and getattr(msim_src, "simulation_length", None) is not None
            and float(msim_src.simulation_length) > 0.0
        ):
            simulation_length = float(msim_src.simulation_length)
        if eff_rng_mode is None:
            eff_rng_mode = str(getattr(msim_src, "rng_mode", "philox"))
    eff_nstep = _resolve_sweep_steps(
        lambda: _validate_multi_dt(network_set),
        nstep=nstep,
        n_steps=n_steps,
        simulation_length=simulation_length,
        default_nstep=100,
        min_steps=1,
    )
    n = len(next(iter(param_map.values())))
    if width is None or width == "auto":
        width = default_width(n, network_set)
    if isinstance(width, bool) or width not in _VALID_WIDTHS:
        raise ValueError(
            f"width={width}: supported SIMD widths are {_VALID_WIDTHS}. "
            f"Pass width in {_VALID_WIDTHS} or leave it auto."
        )
    width = int(width)
    if workers is None:
        workers = _default_workers()
    if eff_rng_mode is not None and eff_rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"rng_mode must be 'numpy' or 'philox', got {eff_rng_mode!r}"
        )

    use_msim_monitors = (
        monitors is not None
        or (
            msim_src is not None
            and monitor is None
            and bold_period is None
            and bw is None
            and chunk_size is None
            and (bool(msim_src.monitors) or any(getattr(sn, "monitors", None) for sn in msim_src.nets.subnets))
        )
    )
    if use_msim_monitors:
        from . import ir_adapters as _ir_adapters

        eff_monitors = None
        sn_mons = None
        if monitors is not None:
            if monitor is not None or bold_period is not None or bw is not None or chunk_size is not None:
                raise ValueError(
                    "monitors= cannot be combined with monitor=, bold_period=, bw=, or chunk_size=."
                )
            eff_monitors = (
                list(monitors)
                if hasattr(monitors, "__iter__") and not isinstance(monitors, (str, bytes))
                else [monitors]
            )
            if msim_src is not None and any(getattr(sn, "monitors", None) for sn in msim_src.nets.subnets):
                sn_mons = {
                    sn.name: [rec.monitor for rec in sn.monitors]
                    for sn in msim_src.nets.subnets
                    if sn.monitors
                }
        ir_target = msim_src if msim_src is not None else network_set
        try:
            return _ir_adapters.run_ir_sweep_result(
                ir_target,
                eff_nstep,
                param_map,
                monitors=eff_monitors,
                subnet_monitors=sn_mons,
                initial_states=initial_states,
                width=width,
                n_workers=workers,
                retain_traces=bool(retain_traces),
                features=features,
                feature_params=feature_params,
                shared_noise=bool(shared_noise),
                seed=seed,
                row_seeds=noise_seeds,
                rng_mode=eff_rng_mode,
                node_indices=node_indices,
                progress=progress,
                device=device,
            )
        except ValueError as e:
            _raise_sweep_param_hint(e, network_set)

    eff_monitor = "tavg" if monitor is None else monitor
    sweep_kwargs = dict(
        nstep=eff_nstep,
        progress=progress,
        width=width,
        n_workers=workers,
        monitor=eff_monitor,
        monitor_period=monitor_period,
        bold_period=bold_period,
        chunk_size=chunk_size,
        initial_states=initial_states,
        shared_noise=bool(shared_noise),
        retain_traces=bool(retain_traces),
    )
    if node_indices is not None:
        sweep_kwargs["node_indices"] = node_indices
    if bw is not None:
        sweep_kwargs["bw"] = bw
    if features is not None:
        sweep_kwargs["features"] = features
    if feature_params is not None:
        sweep_kwargs["feature_params"] = feature_params
    if eff_rng_mode is not None:
        sweep_kwargs["rng_mode"] = eff_rng_mode
    if seed is not None:
        sweep_kwargs["seed"] = int(seed)
    if noise_seeds is not None:
        sweep_kwargs["noise_seeds"] = noise_seeds
    if device is not None:
        sweep_kwargs["device"] = device

    try:
        return CppBackend().sweep(
            network_set, param_map, **sweep_kwargs,
        )
    except ValueError as e:
        _raise_sweep_param_hint(e, network_set)
