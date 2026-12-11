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

from typing import Optional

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

    Accepts a :class:`~tvb.simulator.mosaic.NetworkSet` or a
    :class:`~tvb.simulator.mosaic.Simulator` (unwrapping ``sim.nets``).
    For classic :class:`tvb.simulator.simulator.Simulator`, use
    :func:`tvb.simulator.fit.available_fit_params` or :func:`run_ir_sweep`.
    """
    if _is_classic_simulator(ns):
        raise TypeError(
            "available_sweep_params() supports mosaic NetworkSet and mosaic.Simulator. "
            "For a classic tvb.simulator.Simulator, use "
            "tvb.simulator.fit.available_fit_params(sim) or "
            "tvb.simulator.backend.cpp.ir_adapters.run_ir_sweep(sim, ...)."
        )
    if _is_mosaic_simulator(ns):
        return ns.nets.available_sweep_params(
            monitors=monitors, subnet_monitors=subnet_monitors
        )
    return ns.available_sweep_params(
        monitors=monitors, subnet_monitors=subnet_monitors
    )


def sweep(
    network_set,
    nstep: Optional[int] = None,
    *,
    progress: bool = False,
    width=None,
    workers: int = None,
    monitor: Optional[str] = None,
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
    if _is_classic_simulator(network_set):
        raise TypeError(
            "nb.sweep() targets mosaic NetworkSet and mosaic.Simulator (step/master-clock "
            "sweep sugar). For a classic tvb.simulator.Simulator, use "
            "tvb.simulator.backend.cpp.ir_adapters.run_ir_sweep(sim, ...) or "
            "tvb.simulator.fit.FitProblem(sim, ...)."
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
    params = {name: np.asarray(vals, dtype=np.float32) for name, vals in sweeps.items()}
    if not params:
        raise ValueError("sweep() needs at least one swept parameter, e.g. "
                         "sweep(ns, nstep, coupling_scale=[...])")
    if grid:
        for name, values in params.items():
            if values.ndim != 1 or values.size == 0:
                raise ValueError(f"grid parameter {name!r} must be a nonempty 1-D array")
        params = dict(zip(params, (a.ravel() for a in np.meshgrid(
            *params.values(), indexing="ij"))))
    n = len(next(iter(params.values())))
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
        msim_src is not None
        and monitor is None
        and bold_period is None
        and bw is None
        and chunk_size is None
        and (bool(msim_src.monitors) or any(getattr(sn, "monitors", None) for sn in msim_src.nets.subnets))
    )
    if use_msim_monitors:
        from . import ir_adapters as _ir_adapters

        try:
            return _ir_adapters.run_ir_sweep_result(
                msim_src,
                eff_nstep,
                params,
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
            err_l = str(e).lower()
            if network_set is not None and any(
                tok in err_l
                for tok in (
                    "cannot resolve sweep parameter",
                    "unknown coupling parameter",
                    "unknown parameter",
                    "not in compiled parameter table",
                    "not found",
                )
            ):
                opts = available_sweep_params(network_set)
                msg = (
                    f"{e}\nTry one of: coupling {opts['coupling']}; "
                    f"model {opts['model'][:12]}...; "
                    f"projection attrs e.g. {opts['projection'][:6]}"
                )
                if opts.get("stimulus"):
                    msg += f"; stimulus {opts['stimulus'][:6]}"
                raise ValueError(msg) from e
            raise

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
            network_set, params, **sweep_kwargs,
        )
    except ValueError as e:
        err_l = str(e).lower()
        if network_set is not None and any(
            tok in err_l
            for tok in (
                "cannot resolve sweep parameter",
                "unknown coupling parameter",
                "unknown parameter",
                "not in compiled parameter table",
                "not found",
            )
        ):
            opts = available_sweep_params(network_set)
            msg = (
                f"{e}\nTry one of: coupling {opts['coupling']}; "
                f"model {opts['model'][:12]}...; "
                f"projection attrs e.g. {opts['projection'][:6]}"
            )
            if opts.get("stimulus"):
                msg += f"; stimulus {opts['stimulus'][:6]}"
            if opts.get("noise"):
                msg += f"; noise {opts['noise'][:6]}"
            raise ValueError(msg) from e
        raise
