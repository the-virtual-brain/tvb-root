# -*- coding: utf-8 -*-
"""Shared helper routines and plotting utilities for phase-plane and bifurcation demos."""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
import warnings
from typing import Any, Callable

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.bifurcation.api import _extract_model_spec
from tvb.simulator.fit import (
    estimate_time_derivatives,
    fit_neural_ode_derivatives,
    fit_neural_ode_trajectories,
    simulate_neural_mass_batch,
)

try:
    import numba

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


EQ_STYLES: dict[str, dict[str, Any]] = {
    "stable_node": dict(marker="o", mfc="#0072B2", mec="white", ms=8.0, mew=1.2, zorder=8),
    "stable_focus": dict(marker="D", mfc="#009E73", mec="white", ms=7.2, mew=1.2, zorder=8),
    "saddle": dict(marker="X", mfc="#E69F00", mec="#222222", ms=8.5, mew=0.9, zorder=8),
    "unstable_focus": dict(marker="o", mfc="white", mec="#D55E00", ms=8.0, mew=2.0, zorder=8),
    "unstable_node": dict(marker="s", mfc="white", mec="#D55E00", ms=7.5, mew=2.0, zorder=8),
}


# ---------------------------------------------------------------------------
# General-Purpose Phase-Plane & Bifurcation Utilities
# ---------------------------------------------------------------------------


def figures_dir() -> pathlib.Path:
    """Return ``tvb_documentation/demos/figures``, creating it if needed."""
    fig_dir = pathlib.Path(__file__).resolve().parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def configure_demo_style(*, font_size: float = 9.8) -> None:
    """Apply consistent typography settings for notebook figures."""
    plt.rcParams.update(
        {
            "font.size": font_size,
            "axes.titlesize": font_size + 1.0,
            "axes.labelsize": font_size + 0.3,
            "xtick.labelsize": font_size - 1.0,
            "ytick.labelsize": font_size - 1.0,
            "legend.fontsize": max(7.5, font_size - 1.8),
        }
    )


@contextlib.contextmanager
def silence_c_stdout():
    """Suppress legacy C-level stdout prints safely (falls back gracefully if redirected)."""
    sys.stdout.flush()
    devnull_fd = None
    saved_fd = None
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_fd = os.dup(1)
        os.dup2(devnull_fd, 1)
    except OSError:
        if saved_fd is not None:
            os.close(saved_fd)
        if devnull_fd is not None:
            os.close(devnull_fd)
        yield
        return
    try:
        yield
    finally:
        try:
            os.dup2(saved_fd, 1)
        finally:
            os.close(saved_fd)
            os.close(devnull_fd)


def pack_cpp_params(model: Any) -> tuple[str, np.ndarray]:
    """Return ``(model_name, params_vec)`` in compiled C++ bifurcation parameter order."""
    spec = _extract_model_spec(model)
    if not spec.use_cpp or spec.params_vec is None:
        raise ValueError(f"{type(model).__name__} does not have a compiled C++ kernel.")
    return spec.model_name, spec.params_vec.copy()


def eval_node_f(
    model: Any,
    state: np.ndarray,
    param_overrides: dict[str, float] | None = None,
) -> np.ndarray:
    """Evaluate single-node vector field ``f(u)`` using exact C++ kernels when available."""
    spec = _extract_model_spec(model)
    u = np.asarray(state, dtype=np.float64).ravel()
    if spec.use_cpp and spec.params_vec is not None:
        pvec = spec.params_vec.copy()
        if param_overrides:
            for k, v in param_overrides.items():
                pvec[spec.parm_names.index(k)] = float(v)
        return np.asarray(
            _cpp.bifurcation.eval_node_f(
                spec.model_name,
                u,
                pvec,
                spec.coupling_cpp,
                spec.local_coupling_cpp,
                spec.nu,
                spec.nv,
                spec.neural_ode_spec,
            ),
            dtype=np.float64,
        )
    m_eval = model
    if param_overrides and hasattr(model, "clone"):
        m_eval = model.clone(**{k: float(v) for k, v in param_overrides.items()})
    return m_eval._numpy_dfun(
        u.reshape(spec.n_svar, 1, spec.n_modes),
        spec.coupling_py,
        spec.local_coupling_py,
    ).ravel()


def eval_jacobian(
    model: Any,
    state: np.ndarray,
    param_overrides: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``(f(u), J_x(u))`` using exact forward-mode ``Dual<double>`` derivatives."""
    spec = _extract_model_spec(model)
    if not spec.use_cpp or spec.params_vec is None:
        raise ValueError(f"{type(model).__name__} does not expose C++ Dual Jacobians.")
    u = np.asarray(state, dtype=np.float64).ravel()
    pvec = spec.params_vec.copy()
    if param_overrides:
        for k, v in param_overrides.items():
            pvec[spec.parm_names.index(k)] = float(v)
    f_val, j_raw, _ = _cpp.bifurcation.eval_node_jac(
        spec.model_name,
        u,
        pvec,
        (),
        spec.coupling_cpp,
        spec.local_coupling_cpp,
        spec.nu,
        spec.nv,
        spec.neural_ode_spec,
    )
    return (
        np.asarray(f_val, dtype=np.float64).ravel(),
        np.asarray(j_raw, dtype=np.float64).reshape(spec.ndim, spec.ndim),
    )


def print_equilibria(
    equilibria: list[bif.Equilibrium],
    state_names: tuple[str, ...] | list[str] | None = None,
    *,
    title: str | None = None,
) -> None:
    """Pretty-print equilibria, eigenvalues, and Newton residuals."""
    if title:
        print(title)
    if not equilibria:
        print("  (no equilibria found)")
        return
    names = tuple(state_names) if state_names is not None else tuple(equilibria[0].state_names)
    coord_hdr = " ".join(f"{n + '*':>9s}" for n in names[:4])
    print(f"{'Class':<15s} {coord_hdr} {'||f||':>10s}   Eigenvalues")
    print("-" * (34 + 10 * min(4, len(names)) + 26))
    for eq in equilibria:
        coords = " ".join(f"{val:9.5f}" for val in eq.state[:4])
        if len(eq.state) > 4:
            coords += " ..."
        eigs = ", ".join(
            f"{ev.real:+.4f}{ev.imag:+.4f}i" if abs(ev.imag) > 1e-8 else f"{ev.real:+.4f}"
            for ev in eq.eigenvalues[:4]
        )
        if len(eq.eigenvalues) > 4:
            eigs += ", ..."
        print(f"{eq.stability:<15s} {coords} {eq.residual_norm:10.2e}   [{eigs}]")


def print_special_points(
    branch: bif.BifurcationBranch,
    kinds: tuple[str, ...] | list[str] | None = None,
    *,
    param_scale: float = 1.0,
    param_unit: str = "",
    title: str | None = None,
) -> None:
    """Pretty-print detected bifurcation special points along a continuation branch."""
    if title:
        print(title)
    sps = [
        sp for sp in branch.special_points()
        if (kinds is None and sp.kind not in ("EP", "MX")) or (kinds is not None and sp.kind in kinds)
    ]
    if not sps:
        print("  (no matching special points detected)")
        return
    p_name = branch.param_names[0] if branch.param_names else "param1"
    unit_suffix = f" {param_unit}" if param_unit else ""
    for sp in sps:
        p1_str = f"{p_name}={param_scale * sp.param1:+.5f}{unit_suffix}"
        p2_str = (
            f", {branch.param_names[1]}={sp.param2:+.5f}"
            if sp.param2 is not None and len(branch.param_names) >= 2
            else ""
        )
        per_str = f", T={sp.period:.3f}" if sp.period is not None else ""
        print(f"  {sp.kind:<4s}: {p1_str}{p2_str}{per_str}, state={np.round(sp.state[:4], 4)}")


def integrate_single_node(
    model: Any,
    y0: np.ndarray | list[float],
    t_span: tuple[float, float],
    *,
    t_eval: np.ndarray | None = None,
    max_step: float = 0.2,
    backward: bool = False,
    events: Any = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
):
    """Integrate any single-node TVB Model forward or backward using float64 solve_ivp."""
    spec = _extract_model_spec(model)
    sign = -1.0 if backward else 1.0
    if spec.use_cpp and spec.params_vec is not None:
        m_name = spec.model_name
        p_vec = spec.params_vec
        c_cpp = spec.coupling_cpp
        lc_cpp = spec.local_coupling_cpp
        nu, nv = spec.nu, spec.nv
        node_spec = spec.neural_ode_spec

        def rhs(_t, y):
            return sign * np.asarray(
                _cpp.bifurcation.eval_node_f(m_name, y, p_vec, c_cpp, lc_cpp, nu, nv, node_spec),
                dtype=np.float64,
            )
    else:
        def rhs(_t, y):
            return sign * model._numpy_dfun(
                np.asarray(y, dtype=np.float64).reshape(spec.n_svar, 1, spec.n_modes),
                spec.coupling_py,
                spec.local_coupling_py,
            ).ravel()

    return solve_ivp(
        rhs,
        t_span,
        np.asarray(y0, dtype=np.float64),
        t_eval=t_eval,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        events=events,
    )


def compute_saddle_separatrix(
    model: Any,
    saddle_eq: bif.Equilibrium,
    *,
    eps: float = 1e-4,
    t_max: float = 200.0,
    bounds: tuple[float, float, float, float] | None = None,
    max_step: float = 0.4,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Trace both branches of a 2D saddle's stable manifold ``W^s`` backward in time."""
    _, j_sad = eval_jacobian(model, saddle_eq.state)
    evals, evecs = np.linalg.eig(j_sad)
    idx_s = int(np.argmin(evals.real))
    lam_s = float(evals[idx_s].real)
    v_s = evecs[:, idx_s].real
    v_s = v_s / np.linalg.norm(v_s)

    ev_fn = None
    if bounds is not None:
        xmin, xmax, ymin, ymax = bounds

        def _box_event(_t, y):
            return min(y[0] - xmin, xmax - y[0], y[1] - ymin, ymax - y[1])

        _box_event.terminal = True
        ev_fn = _box_event

    s_neg = integrate_single_node(
        model,
        saddle_eq.state - eps * v_s,
        (0.0, t_max),
        max_step=max_step,
        backward=True,
        events=ev_fn,
    )
    s_pos = integrate_single_node(
        model,
        saddle_eq.state + eps * v_s,
        (0.0, t_max),
        max_step=max_step,
        backward=True,
        events=ev_fn,
    )
    sep = np.hstack([s_neg.y[:, ::-1], saddle_eq.state[:, None], s_pos.y])
    return sep, lam_s, v_s


def plot_phase_portrait_2d(
    ax: plt.Axes,
    model: Any,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    trajectories: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    separatrix: np.ndarray | None = None,
    separatrix_label: str | None = r"Separatrix $W^s$",
    grid_n: int = 100,
    quiver_n: int = 15,
    eq_bounds: list[tuple[float, float]] | None = None,
    arrow_frac: float = 0.35,
    show_nullclines: bool = True,
) -> list[bif.Equilibrium]:
    """Render nullclines, normalized vector field, equilibria, and trajectories on *ax*."""
    m_name, p_vec = pack_cpp_params(model)

    if show_nullclines:
        xs = np.linspace(xlim[0], xlim[1], grid_n)
        ys = np.linspace(ylim[0], ylim[1], grid_n)
        xx, yy = np.meshgrid(xs, ys)
        uu = np.empty_like(xx)
        vv = np.empty_like(yy)
        for i in range(grid_n):
            for j in range(grid_n):
                f = _cpp.bifurcation.eval_node_f(m_name, np.array([xx[i, j], yy[i, j]]), p_vec)
                uu[i, j], vv[i, j] = f[0], f[1]
        ax.contour(xx, yy, uu, levels=[0.0], colors=["#0072B2"], linewidths=1.8, zorder=3)
        ax.contour(xx, yy, vv, levels=[0.0], colors=["#D55E00"], linewidths=1.8, zorder=3)

    xq = np.linspace(xlim[0], xlim[1], quiver_n + 2)[1:-1]
    yq = np.linspace(ylim[0], ylim[1], quiver_n + 2)[1:-1]
    qx, qy = np.meshgrid(xq, yq)
    qu, qv = np.empty_like(qx), np.empty_like(qy)
    for i in range(quiver_n):
        for j in range(quiver_n):
            f = _cpp.bifurcation.eval_node_f(m_name, np.array([qx[i, j], qy[i, j]]), p_vec)
            qu[i, j], qv[i, j] = f[0], f[1]
    speed = np.hypot(qu, qv) + 1e-12
    ax.quiver(
        qx,
        qy,
        qu / speed,
        qv / speed,
        color="#B0B8C1",
        alpha=0.75,
        angles="xy",
        pivot="mid",
        width=0.0038,
        headwidth=3.6,
        zorder=1,
    )

    if separatrix is not None:
        ax.plot(
            separatrix[0],
            separatrix[1],
            color="#CC79A7",
            ls="--",
            lw=2.2,
            label=separatrix_label,
            zorder=7,
        )

    for traj in trajectories:
        pts = traj["y"]
        color = traj.get("color", "#1B2A4A")
        lw = traj.get("lw", 1.6)
        ls = traj.get("ls", "-")
        label = traj.get("label")
        ax.plot(pts[0], pts[1], color=color, lw=lw, ls=ls, label=label, zorder=5)
        if traj.get("arrow", True) and pts.shape[1] > 4:
            k = max(1, min(pts.shape[1] - 2, int(traj.get("arrow_frac", arrow_frac) * pts.shape[1])))
            ax.annotate(
                "",
                xy=(pts[0, k + 1], pts[1, k + 1]),
                xytext=(pts[0, k], pts[1, k]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11),
                zorder=6,
            )

    eqs = bif.find_equilibria(model, bounds=eq_bounds)
    for eq in eqs:
        style = EQ_STYLES.get(eq.stability, EQ_STYLES["saddle"])
        ax.plot(eq.state[0], eq.state[1], linestyle="none", **style)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(alpha=0.22, lw=0.6)
    return eqs


def plot_equilibrium_segments(
    ax: plt.Axes,
    branch: bif.BifurcationBranch,
    *,
    y_values: np.ndarray | None = None,
    param_scale: float = 1.0,
    color_stable: str = "#0b3c5d",
    color_unstable: str = "#64748b",
    lw_stable: float = 2.2,
    lw_unstable: float = 1.6,
    ls_unstable: str = "--",
    label_stable: str | None = "Equilibrium (stable)",
    label_unstable: str | None = "Equilibrium (unstable)",
    alpha: float = 1.0,
    zorder: float = 4,
) -> None:
    """Plot stable (solid) and unstable (dashed) segments of an equilibrium branch."""
    px = param_scale * branch.param1
    py = branch.u[:, 0] if y_values is None else np.asarray(y_values, dtype=np.float64)
    stab = branch.stable
    changes = np.where(np.diff(stab.astype(int)) != 0)[0] + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes + 1, [len(stab)]])
    seen_s, seen_u = False, False
    for s_i, e_i in zip(starts, ends):
        e_c = min(e_i, len(stab))
        if bool(stab[s_i]):
            lbl = label_stable if (label_stable and not seen_s) else None
            seen_s = True
            ax.plot(
                px[s_i:e_c],
                py[s_i:e_c],
                color=color_stable,
                lw=lw_stable,
                ls="-",
                label=lbl,
                alpha=alpha,
                zorder=zorder,
            )
        else:
            lbl = label_unstable if (label_unstable and not seen_u) else None
            seen_u = True
            ax.plot(
                px[s_i:e_c],
                py[s_i:e_c],
                color=color_unstable,
                lw=lw_unstable,
                ls=ls_unstable,
                label=lbl,
                alpha=alpha,
                zorder=zorder - 0.5,
            )


def trim_lc_at_turnaround(
    lc_branch: bif.BifurcationBranch,
    *,
    keep_interior_lpc: bool = False,
    min_index: int = 10,
    amp_tol: float = 0.05,
) -> tuple[bif.BifurcationBranch, int]:
    """Truncate a Hopf-to-Hopf limit-cycle loop at its return to zero amplitude."""
    amp = lc_branch.u[:, 0] - lc_branch.u_min[:, 0]
    if len(amp) <= min_index + 5:
        return lc_branch, len(amp) - 1

    sps = lc_branch.special_points()
    k_turn = None
    if len(sps) == len(lc_branch):
        for i, sp in enumerate(sps):
            if i >= min_index and sp.kind in ("LPC", "BPC") and amp[i] <= amp_tol:
                k_turn = i
                break
    if k_turn is None:
        k_cand = min_index + int(np.argmin(amp[min_index:]))
        if amp[k_cand] > amp_tol:
            return lc_branch, len(amp) - 1
        k_turn = k_cand

    sl = slice(0, k_turn + 1)
    if keep_interior_lpc:
        x_lo, x_hi = float(lc_branch.param1[0]), float(lc_branch.param1[k_turn])
        kept_sps = [
            sp for sp in lc_branch.special_points_list
            if sp.kind.upper() == "LPC" and min(abs(sp.param1 - x_lo), abs(sp.param1 - x_hi)) > 1e-4
        ]
    else:
        kept_sps = [
            sp for sp in lc_branch.special_points_list
            if sp._restart and bool(sp._restart.get("has_mesh", False))
        ][: k_turn + 1]
        if len(sps) != len(lc_branch):
            kept_sps = []

    trimmed = bif.BifurcationBranch(
        kind=lc_branch.kind,
        param_names=lc_branch.param_names,
        state_names=lc_branch.state_names,
        param1=lc_branch.param1[sl],
        param2=None if lc_branch.param2 is None else lc_branch.param2[sl],
        period=None if lc_branch.period is None else lc_branch.period[sl],
        u=lc_branch.u[sl],
        u_min=None if lc_branch.u_min is None else lc_branch.u_min[sl],
        stable=lc_branch.stable[sl],
        n_unstable=lc_branch.n_unstable[sl],
        eigenvalues=lc_branch.eigenvalues[sl],
        special_points_list=kept_sps,
        model_name=lc_branch.model_name,
    )
    return trimmed, k_turn


def exact_lc_observable_envelope(
    branch: bif.BifurcationBranch,
    expr_fn: Callable[[np.ndarray], np.ndarray],
    *,
    max_idx: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact orbit min/max of ``expr_fn(ups)`` from stored ``npr=1`` collocation meshes."""
    sps = branch.special_points()
    limit = len(sps) if max_idx is None else min(len(sps), max_idx + 1)
    expected = len(branch) if max_idx is None else max_idx + 1
    if limit != expected:
        raise ValueError(
            f"Expected 1-to-1 special_points alignment from npr=1 continuation ({limit} vs {expected})."
        )
    param1 = np.empty(limit, dtype=np.float64)
    period = np.empty(limit, dtype=np.float64)
    stable = np.empty(limit, dtype=bool)
    vmin = np.empty(limit, dtype=np.float64)
    vmax = np.empty(limit, dtype=np.float64)
    for k in range(limit):
        sp = sps[k]
        ups = None if sp._restart is None else sp._restart.get("ups")
        if ups is None:
            raise ValueError(f"Missing collocation mesh 'ups' at index {k} (run with npr=1).")
        vals = expr_fn(ups)
        param1[k] = sp.param1
        period[k] = sp.period if sp.period is not None else branch.period[k]
        stable[k] = bool(branch.stable[k])
        vmin[k] = float(np.min(vals))
        vmax[k] = float(np.max(vals))
    return {"param1": param1, "period": period, "stable": stable, "vmin": vmin, "vmax": vmax}


def plot_floquet_unit_circle(
    fig: plt.Figure,
    ax: plt.Axes,
    lc_branch: bif.BifurcationBranch,
    *,
    param_max: float | None = None,
    param_label: str = r"$\delta_V$",
    tr_point: bif.SpecialPoint | None = None,
    pd_point: bif.SpecialPoint | None = None,
    xlim: tuple[float, float] = (-2.8, 1.35),
    ylim: tuple[float, float] = (-1.45, 1.45),
) -> None:
    """Plot nontrivial Floquet multipliers relative to the complex unit circle ``|mu| = 1``."""
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color="#333333", lw=1.4, ls="--", label=r"Unit circle $|\mu|=1$")
    ax.axhline(0.0, color="#cccccc", lw=0.8)
    ax.axvline(0.0, color="#cccccc", lw=0.8)

    mu_re, mu_im, mu_p = [], [], []
    for pv, evs in zip(lc_branch.param1, lc_branch.eigenvalues):
        if len(evs) == 0 or (param_max is not None and pv > param_max):
            continue
        triv_idx = int(np.argmin(np.abs(evs - 1.0)))
        for j, ev in enumerate(evs):
            if j != triv_idx and ev.real > xlim[0] - 0.5:
                mu_re.append(ev.real)
                mu_im.append(ev.imag)
                mu_p.append(pv)

    sc = ax.scatter(mu_re, mu_im, c=mu_p, cmap="viridis", s=26, zorder=4, label=rf"$\mu$({param_label})")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(param_label)
    ax.scatter([1.0], [0.0], marker="o", s=55, color="#555555", zorder=5, label=r"Trivial $\mu=+1$")

    if tr_point is not None:
        idx_tr = int(np.argmin(np.abs(lc_branch.param1 - tr_point.param1)))
        tr_evs = lc_branch.eigenvalues[idx_tr][np.abs(lc_branch.eigenvalues[idx_tr].imag) > 0.1]
        ax.scatter(
            tr_evs.real,
            tr_evs.imag,
            marker="*",
            s=140,
            color="#009E73",
            edgecolor="#111111",
            lw=0.8,
            zorder=7,
            label=r"TR ($|\mu|=1$ complex)",
        )
    if pd_point is not None:
        ax.scatter(
            [-1.0],
            [0.0],
            marker="P",
            s=110,
            color="#D55E00",
            edgecolor="#111111",
            lw=0.8,
            zorder=7,
            label=r"PD ($\mu=-1$ flip)",
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\mathrm{Re}(\mu)$")
    ax.set_ylabel(r"$\mathrm{Im}(\mu)$")
    ax.set_title("Floquet Multipliers in the Complex Plane", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, edgecolor="#dddddd")
    ax.grid(alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def measure_cycle_period_upward(t: np.ndarray, x: np.ndarray, t_burn: float = 0.0) -> tuple[float, float, np.ndarray]:
    """Estimate oscillation period and frequency from upward mid-level crossings after *t_burn*."""
    mask = t >= t_burn
    ts, xs = t[mask], x[mask]
    mid = 0.5 * (float(xs.max()) + float(xs.min()))
    cross = np.where((xs[:-1] < mid) & (xs[1:] >= mid))[0]
    t_cross = np.array(
        [ts[i] + (mid - xs[i]) / (xs[i + 1] - xs[i]) * (ts[i + 1] - ts[i]) for i in cross],
        dtype=np.float64,
    )
    period = float(np.mean(np.diff(t_cross)))
    freq_hz = 1000.0 / period
    return period, freq_hz, t_cross


# ---------------------------------------------------------------------------
# Classic 2D Models (`SupHopf` & `WilsonCowan`)
# ---------------------------------------------------------------------------


def make_oscillatory_wilson_cowan(p_drive: float = 0.5) -> models.WilsonCowan:
    """Return configured Sanz-Leon et al. (2014) Table 1 oscillatory WilsonCowan model."""
    wc = models.WilsonCowan(
        c_ee=np.r_[10.0],
        c_ei=np.r_[6.0],
        c_ie=np.r_[10.0],
        c_ii=np.r_[1.0],
        k_e=np.r_[1.0],
        k_i=np.r_[1.0],
        r_e=np.r_[0.0],
        r_i=np.r_[0.0],
        tau_e=np.r_[10.0],
        tau_i=np.r_[10.0],
        a_e=np.r_[1.0],
        a_i=np.r_[1.0],
        b_e=np.r_[0.0],
        b_i=np.r_[0.0],
        theta_e=np.r_[2.0],
        theta_i=np.r_[3.5],
        alpha_e=np.r_[1.2],
        alpha_i=np.r_[2.0],
        shift_sigmoid=np.r_[False],
        P=np.r_[float(p_drive)],
        Q=np.r_[0.0],
    )
    wc.configure()
    return wc


def plot_classic_models_overview(
    sh_damp: models.SupHopf,
    sh_osc: models.SupHopf,
    sol_sh_d1,
    sol_sh_d2,
    sol_sh_in,
    sol_sh_out,
    wc_bi: models.WilsonCowan,
    sols_bi_low: list[Any],
    sols_bi_high: list[Any],
    separatrix: np.ndarray,
    wc_mono: models.WilsonCowan,
    sols_mono: list[Any],
    wc_osc: models.WilsonCowan,
    sol_wc_out,
    sol_wc_in,
    fig_path: pathlib.Path,
) -> plt.Figure:
    """Render and save the 2x3 comparative figure for SupHopf and WilsonCowan."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    plt.subplots_adjust(left=0.055, right=0.985, bottom=0.10, top=0.90, wspace=0.28, hspace=0.34)
    r_exact = float(np.sqrt(float(sh_osc.a[0])))

    ax = axes[0, 0]
    plot_phase_portrait_2d(
        ax, sh_damp, (-1.55, 1.55), (-1.55, 1.55),
        trajectories=[
            dict(y=sol_sh_d1.y, color="#1B2A4A", lw=1.6, arrow_frac=0.08),
            dict(y=sol_sh_d2.y, color="#4C72B0", lw=1.4, arrow_frac=0.08),
        ],
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="$x$", ylabel="$y$", title="(a) SupHopf: Damped Focus ($a = -0.3$)")
    ax.text(0.04, 0.05, r"$\lambda = -0.3 \pm 1.0\,i$", transform=ax.transAxes,
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))

    ax = axes[0, 1]
    plot_phase_portrait_2d(
        ax, sh_osc, (-1.55, 1.55), (-1.55, 1.55),
        trajectories=[
            dict(y=sol_sh_in.y, color="#1B2A4A", lw=1.6, label=r"Inward ($r_0=1.4$)", arrow_frac=0.06),
            dict(y=sol_sh_out.y, color="#009E73", lw=1.5, label=r"Outward ($r_0=0.08$)", arrow_frac=0.25),
        ],
    )
    theta = np.linspace(0.0, 2.0 * np.pi, 300)
    ax.plot(r_exact * np.cos(theta), r_exact * np.sin(theta),
            color="#CC79A7", ls="--", lw=1.9, label=r"Analytic $r=\sqrt{a}$", zorder=7)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="$x$", ylabel="$y$", title="(b) SupHopf: Limit Cycle ($a = +0.5$)")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    ax = axes[0, 2]
    ax.plot(sol_sh_d1.t, sol_sh_d1.y[0], color="#4C72B0", lw=1.7, label=r"Damped ($a=-0.3$, $r_0=1.35$)")
    ax.plot(sol_sh_in.t, sol_sh_in.y[0], color="#1B2A4A", lw=1.8, label=r"LC inward ($a=+0.5$, $r_0=1.4$)")
    ax.plot(sol_sh_out.t, sol_sh_out.y[0], color="#009E73", lw=1.6, ls="-.", label=r"LC outward ($a=+0.5$, $r_0=0.08$)")
    ax.axhline(r_exact, color="#CC79A7", ls="--", lw=1.1, alpha=0.85, label=r"$\pm\sqrt{a} \approx \pm 0.707$")
    ax.axhline(-r_exact, color="#CC79A7", ls="--", lw=1.1, alpha=0.85)
    ax.set(xlim=(0.0, 18.0), ylim=(-1.45, 1.55), xlabel="Time $t$", ylabel="$x(t)$", title="(c) SupHopf: Relaxation vs. Oscillation")
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
    ax.grid(alpha=0.25, lw=0.6)

    ax = axes[1, 0]
    trajs_bi = (
        [dict(y=s.y, color="#3B6EA5", lw=1.45, arrow_frac=0.14) for s in sols_bi_low]
        + [dict(y=s.y, color="#1B2A4A", lw=1.45, arrow_frac=0.14) for s in sols_bi_high]
    )
    plot_phase_portrait_2d(
        ax, wc_bi, (-0.03, 0.65), (-0.02, 0.42),
        trajectories=trajs_bi, separatrix=separatrix, eq_bounds=[(0.0, 1.0), (0.0, 1.0)],
    )
    ax.text(0.015, 0.352, "Low-activity\nbasin", fontsize=7.8, color="#3B6EA5", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
    ax.text(0.505, 0.018, "High-activity\nbasin", fontsize=7.8, color="#1B2A4A", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
    ax.set(xlabel="Excitatory activity $E$", ylabel="Inhibitory activity $I$", title="(d) Wilson–Cowan: Bistable ($P = 0.0$)")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    ax = axes[1, 1]
    plot_phase_portrait_2d(
        ax, wc_mono, (-0.03, 0.65), (-0.02, 0.42),
        trajectories=[dict(y=s.y, color="#1B2A4A", lw=1.5, arrow_frac=0.12) for s in sols_mono],
        eq_bounds=[(0.0, 1.0), (0.0, 1.0)],
    )
    ax.text(0.04, 0.85, r"Past fold $P_{\mathrm{LP}} \approx 0.283$" + "\n(single active attractor)",
            transform=ax.transAxes, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92))
    ax.set(xlabel="Excitatory activity $E$", ylabel="Inhibitory activity $I$", title="(e) Wilson–Cowan: Monostable Active ($P = 0.5$)")

    ax = axes[1, 2]
    plot_phase_portrait_2d(
        ax, wc_osc, (-0.02, 1.02), (-0.02, 1.05),
        trajectories=[
            dict(y=sol_wc_out.y, color="#1B2A4A", lw=1.6, arrow_frac=0.05),
            dict(y=sol_wc_in.y, color="#009E73", lw=1.35, arrow_frac=0.22),
        ],
        eq_bounds=[(0.0, 1.0), (0.0, 1.0)],
    )
    period_wc_ms, freq_wc_hz, _ = measure_cycle_period_upward(sol_wc_out.t, sol_wc_out.y[0], t_burn=200.0)
    mask_wc = sol_wc_out.t > 200.0
    t_wc, e_wc, i_wc = sol_wc_out.t[mask_wc], sol_wc_out.y[0, mask_wc], sol_wc_out.y[1, mask_wc]
    ax.set(xlabel="Excitatory activity $E$", ylabel="Inhibitory activity $I$", title="(f) Wilson–Cowan: Oscillatory (Sanz-Leon 2014)")
    ax.text(0.03, 0.87, f"$f = {freq_wc_hz:.1f}$ Hz\n($T = {period_wc_ms:.1f}$ ms)",
            transform=ax.transAxes, fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92))

    ax_ins = ax.inset_axes([0.57, 0.12, 0.40, 0.27])
    t_rel = t_wc - t_wc[0]
    win = t_rel <= 120.0
    ax_ins.plot(t_rel[win], e_wc[win], color="#0072B2", lw=1.3, label="$E$")
    ax_ins.plot(t_rel[win], i_wc[win], color="#D55E00", lw=1.3, label="$I$")
    ax_ins.set(xlim=(0.0, 120.0), ylim=(0.08, 1.16), yticks=[0.25, 0.5, 0.75])
    ax_ins.set_xlabel("$t$ (ms)", fontsize=6.8, labelpad=1)
    ax_ins.tick_params(labelsize=6.6, length=2, pad=1.5)
    ax_ins.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2, handlelength=1.1, columnspacing=0.6)
    ax_ins.patch.set_alpha(0.94)

    legend_handles = [
        Line2D([0], [0], color="#0072B2", lw=2.0, label=r"1st nullcline ($\dot{x}=0$ / $\dot{E}=0$)"),
        Line2D([0], [0], color="#D55E00", lw=2.0, label=r"2nd nullcline ($\dot{y}=0$ / $\dot{I}=0$)"),
        Line2D([0], [0], linestyle="none", label="Stable node", **EQ_STYLES["stable_node"]),
        Line2D([0], [0], linestyle="none", label="Stable focus", **EQ_STYLES["stable_focus"]),
        Line2D([0], [0], linestyle="none", label="Saddle", **EQ_STYLES["saddle"]),
        Line2D([0], [0], linestyle="none", label="Unstable focus", **EQ_STYLES["unstable_focus"]),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=6, fontsize=8.4,
               frameon=True, facecolor="white", edgecolor="#dddddd", bbox_to_anchor=(0.52, 0.008))
    fig.suptitle("Phase-Plane Portraits of Classic 2D Neural Mass Models in TVB", fontsize=13.0, fontweight="bold", y=0.965)
    fig.savefig(fig_path, dpi=150)
    return fig


# ---------------------------------------------------------------------------
# Montbrio-Pazo-Roxin (PRX 2015) Helpers & Figures
# ---------------------------------------------------------------------------


def mpr_analytical_sn_locus(r: np.ndarray | float, delta: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact parametric saddle-node curve ``(eta_SN(r), J_SN(r))`` from PRX Fig. 1."""
    r_arr = np.asarray(r, dtype=np.float64)
    eta_sn = -(np.pi ** 2) * (r_arr ** 2) - 3.0 * (delta ** 2) / ((2.0 * np.pi * r_arr) ** 2)
    j_sn = 2.0 * (np.pi ** 2) * r_arr + (delta ** 2) / (2.0 * (np.pi ** 2) * (r_arr ** 3))
    return eta_sn, j_sn


def mpr_analytical_focus_node_eta(j_val: np.ndarray | float, delta: float = 1.0) -> np.ndarray:
    """Exact focus-node boundary ``eta_f(J)`` where discriminant vanishes."""
    j_arr = np.asarray(j_val, dtype=np.float64)
    return -((j_arr / (2.0 * np.pi)) ** 2) - ((np.pi * delta / j_arr) ** 2)


def _mpr_rk4_step(r, v, dt: float, eta: float = -5.0, j_coup: float = 15.0, delta: float = 1.0, i_ext: float = 0.0):
    def _rhs(ra, va):
        return delta / np.pi + 2.0 * ra * va, va * va + eta + j_coup * ra + i_ext - (np.pi ** 2) * (ra ** 2)

    k1r, k1v = _rhs(r, v)
    k2r, k2v = _rhs(r + 0.5 * dt * k1r, v + 0.5 * dt * k1v)
    k3r, k3v = _rhs(r + 0.5 * dt * k2r, v + 0.5 * dt * k2v)
    k4r, k4v = _rhs(r + dt * k3r, v + dt * k3v)
    return r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)


def integrate_mpr_trajectory(
    r0: float,
    v0: float,
    *,
    dt: float = 0.002,
    n_steps: int = 4000,
    eta: float = -5.0,
    j_coup: float = 15.0,
    clip_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Integrate normalized MPR ODE with fixed-step RK4 (forward or backward if ``dt < 0``)."""
    r, v = float(r0), float(v0)
    pts = [(r, v)]
    for _ in range(n_steps):
        r, v = _mpr_rk4_step(r, v, dt, eta=eta, j_coup=j_coup)
        pts.append((r, v))
        if clip_box is not None:
            rmin, rmax, vmin, vmax = clip_box
            if r < rmin or r > rmax or v < vmin or v > vmax:
                break
    return np.asarray(pts, dtype=np.float64)


def compute_mpr_basin_and_separatrix(
    mpr: models.MontbrioPazoRoxin,
    eq_by_class: dict[str, bif.Equilibrium],
    *,
    grid_n: int = 180,
) -> dict[str, Any]:
    """Compute exact saddle stable manifold and 2D focus basin mask for ``(-5, 15)``."""
    node_eq = eq_by_class["stable_node"]
    saddle_eq = eq_by_class["saddle"]
    focus_eq = eq_by_class["stable_focus"]

    f_sad, j_sad = eval_jacobian(mpr, saddle_eq.state)
    if np.linalg.norm(f_sad) >= 1e-12:
        raise RuntimeError("Saddle equilibrium residual is too large.")
    evals_sad, eigvecs_sad = np.linalg.eig(j_sad)
    v_stable = eigvecs_sad[:, int(np.argmin(evals_sad.real))].real
    v_stable /= np.linalg.norm(v_stable)

    sep_branches = []
    for sign in (+1.0, -1.0):
        pts = integrate_mpr_trajectory(
            saddle_eq.state[0] + sign * 1e-4 * v_stable[0],
            saddle_eq.state[1] + sign * 1e-4 * v_stable[1],
            dt=-0.001,
            n_steps=12000,
            clip_box=(0.0, 2.5, -2.5, 2.5),
        )
        sep_branches.append(np.vstack([saddle_eq.state[None, :], pts]))

    r_lin = np.linspace(0.002, 2.0, grid_n)
    v_lin = np.linspace(-2.0, 1.5, grid_n)
    rr, vv = np.meshgrid(r_lin, v_lin)
    r_cur, v_cur = rr.copy(), vv.copy()
    for _ in range(1500):
        r_cur, v_cur = _mpr_rk4_step(r_cur, v_cur, dt=0.004)
        r_cur = np.maximum(r_cur, 1e-9)

    d_focus = np.hypot(r_cur - focus_eq.state[0], v_cur - focus_eq.state[1])
    d_node = np.hypot(r_cur - node_eq.state[0], v_cur - node_eq.state[1])
    return {
        "lam_stable": float(evals_sad.real.min()),
        "v_stable": v_stable,
        "sep_branches": sep_branches,
        "rr": rr,
        "vv": vv,
        "focus_basin_mask": (d_focus < d_node).astype(np.float64),
    }


def _mpr_draw_traj_arrows(ax: plt.Axes, pts: np.ndarray, color: str, arrow_fracs=(0.04, 0.14), lw: float = 1.15) -> None:
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=0.9, zorder=3)
    vis = (pts[:, 0] >= 0.03) & (pts[:, 0] <= 1.97) & (pts[:, 1] >= -1.97) & (pts[:, 1] <= 1.47)
    vis_idx = np.flatnonzero(vis)
    if vis_idx.size < 20:
        return
    for frac in arrow_fracs:
        k = int(vis_idx[min(int(frac * vis_idx.size), vis_idx.size - 6)])
        ax.annotate(
            "",
            xy=(pts[k + 4, 0], pts[k + 4, 1]),
            xytext=(pts[k, 0], pts[k, 1]),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=10),
            zorder=5,
        )


def plot_mpr_prx_fig1_overview(
    eqs: list[bif.Equilibrium],
    eq_by_class: dict[str, bif.Equilibrium],
    ep: bif.BifurcationBranch,
    lps: list[bif.SpecialPoint],
    lp2: bif.BifurcationBranch,
    cp: bif.SpecialPoint,
    basin_data: dict[str, Any],
    fig_path: pathlib.Path,
) -> plt.Figure:
    """Reproduce PRX Fig. 1 (a-d) and save to *fig_path*."""
    configure_demo_style(font_size=10.0)
    fig = plt.figure(figsize=(14.2, 5.6), constrained_layout=False)
    gs = gridspec.GridSpec(
        2, 3, figure=fig, width_ratios=[1.18, 1.02, 1.18], height_ratios=[1.0, 1.0],
        left=0.055, right=0.985, bottom=0.11, top=0.885, wspace=0.31, hspace=0.22,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_b)
    ax_d = fig.add_subplot(gs[:, 2])

    j_bg = np.linspace(1e-3, 22.0, 600)
    eta_f_bg = mpr_analytical_focus_node_eta(j_bg, delta=1.0)
    cp_idx = int(np.argmin(lp2.param2))
    b1_e, b1_j = lp2.param1[: cp_idx + 1], lp2.param2[: cp_idx + 1]
    b2_e, b2_j = lp2.param1[cp_idx:], lp2.param2[cp_idx:]
    if np.median(b1_e) < np.median(b2_e):
        eta_sn_l, j_sn_l, eta_sn_r, j_sn_r = b1_e, b1_j, b2_e, b2_j
    else:
        eta_sn_l, j_sn_l, eta_sn_r, j_sn_r = b2_e, b2_j, b1_e, b1_j
    ord_l, ord_r = np.argsort(j_sn_l), np.argsort(j_sn_r)
    j_sn_l, eta_sn_l = j_sn_l[ord_l], eta_sn_l[ord_l]
    j_sn_r, eta_sn_r = j_sn_r[ord_r], eta_sn_r[ord_r]

    eta_focus_left = eta_f_bg.copy()
    above_cusp = j_bg >= cp.param2
    eta_sn_r_interp = np.interp(j_bg[above_cusp], j_sn_r, eta_sn_r)
    eta_focus_left[above_cusp] = np.maximum(eta_focus_left[above_cusp], eta_sn_r_interp)

    ax_a.fill_betweenx(j_bg, np.clip(eta_focus_left, -12.0, 0.0), 0.0, color="#d4d7dc", alpha=0.85, zorder=1)
    j_wedge = np.linspace(cp.param2, 22.0, 400)
    ax_a.fill_betweenx(
        j_wedge, np.maximum(np.interp(j_wedge, j_sn_l, eta_sn_l), -12.0), np.interp(j_wedge, j_sn_r, eta_sn_r),
        color="#7ad7f0", alpha=0.88, zorder=2,
    )
    ax_a.plot(lp2.param1, lp2.param2, color="#0b3c5d", lw=2.0, zorder=4)
    below_enter = np.ones_like(j_bg, dtype=bool)
    below_enter[above_cusp] = eta_f_bg[above_cusp] >= eta_sn_r_interp - 0.02
    ax_a.plot(eta_f_bg[below_enter], j_bg[below_enter], color="#333333", ls="--", lw=1.45, zorder=5)
    ax_a.plot(eta_f_bg[~below_enter], j_bg[~below_enter], color="#555555", ls=":", lw=1.1, alpha=0.7, zorder=3)
    ax_a.hlines(15.0, -10.0, 0.0, colors="#555555", linestyles=":", lw=1.15, zorder=4)
    ax_a.text(-9.8, 15.45, r"$J/\Delta^{1/2}=15$ (b, c)", fontsize=8.2, color="#333333", zorder=6)
    ax_a.plot(cp.param1, cp.param2, "o", ms=5.5, mfc="white", mec="#0b3c5d", mew=1.6, zorder=6)
    ax_a.annotate("CP", xy=(cp.param1, cp.param2), xytext=(-3.45, 7.25), fontsize=8.8, fontweight="bold", color="#0b3c5d",
                  arrowprops=dict(arrowstyle="->", color="#0b3c5d", lw=0.9, shrinkA=1, shrinkB=3), zorder=7)
    ax_a.plot(-5.0, 15.0, "^", ms=8.0, color="black", zorder=7)
    ax_a.text(-10.8, 6.2, "Stable\nnode", fontsize=9.5, color="#222222", ha="left", va="center")
    ax_a.text(-1.85, 18.2, "Stable\nfocus", fontsize=9.5, color="#222222", ha="center", va="center")
    ax_a.text(-6.35, 19.4, "Bistability", fontsize=9.4, fontweight="bold", color="#073b4c", ha="center", va="center")
    ax_a.set(xlim=(-12.0, 0.0), ylim=(0.0, 22.0), xlabel=r"$\bar{\eta}/\Delta$", ylabel=r"$J/\Delta^{1/2}$")
    ax_a.set_title("(a) 2D Phase Diagram", loc="left", fontweight="bold")

    eta_lp_lo, eta_lp_hi = lps[0].param1, lps[1].param1
    for ax_bc in (ax_b, ax_c):
        ax_bc.axvspan(eta_lp_lo, eta_lp_hi, color="#7ad7f0", alpha=0.22, zorder=0)
        ax_bc.axvline(-5.0, color="#666666", ls=":", lw=1.0, zorder=1)
    plot_equilibrium_segments(ax_b, ep, y_values=ep.u[:, 0], color_unstable="#c0392b",
                              label_stable="Stable equilibrium", label_unstable="Unstable saddle")
    plot_equilibrium_segments(ax_c, ep, y_values=ep.u[:, 1], color_unstable="#c0392b",
                              label_stable=None, label_unstable=None)
    for idx_lp, sp in enumerate(lps):
        lbl_lp = "Saddle-node (LP)" if idx_lp == 0 else None
        ax_b.plot(sp.param1, sp.state[0], "o", ms=5.5, mfc="white", mec="#0b3c5d", mew=1.5, zorder=5, label=lbl_lp)
        ax_c.plot(sp.param1, sp.state[1], "o", ms=5.5, mfc="white", mec="#0b3c5d", mew=1.5, zorder=5)
    for eq in eqs:
        mk, mfc, mec = ("o", "black", "black") if eq.stable else ("D", "white", "#c0392b")
        ax_b.plot(-5.0, eq.state[0], mk, ms=4.5, mfc=mfc, mec=mec, zorder=6)
        ax_c.plot(-5.0, eq.state[1], mk, ms=4.5, mfc=mfc, mec=mec, zorder=6)
    ax_b.plot(-5.0, 0.0, "^", ms=7.2, color="black", clip_on=False, zorder=8)
    ax_b.set(xlim=(-10.0, 0.0), ylim=(0.0, 1.8), ylabel=r"$r/\Delta^{1/2}$")
    ax_b.set_title(r"(b) Firing Rate ($J/\Delta^{1/2}=15$)", loc="left", fontweight="bold")
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd")
    plt.setp(ax_b.get_xticklabels(), visible=False)
    ax_c.set(xlim=(-10.0, 0.0), ylim=(-3.2, 0.25), xlabel=r"$\bar{\eta}/\Delta$", ylabel=r"$v/\Delta^{1/2}$")
    ax_c.set_title("(c) Mean Membrane Potential", loc="left", fontweight="bold")

    node_eq = eq_by_class["stable_node"]
    saddle_eq = eq_by_class["saddle"]
    focus_eq = eq_by_class["stable_focus"]
    ax_d.contourf(basin_data["rr"], basin_data["vv"], basin_data["focus_basin_mask"],
                  levels=[-0.5, 0.5, 1.5], colors=["#ffffff", "#d9dde2"], zorder=0)
    for idx_s, sb in enumerate(basin_data["sep_branches"]):
        ax_d.plot(sb[:, 0], sb[:, 1], color="#1b263b", lw=2.0, zorder=4, label="Separatrix ($W^s$)" if idx_s == 0 else None)

    for r0, v0 in [(0.45, 0.50), (1.38, 0.85), (1.62, -0.55), (0.62, -0.15)]:
        tr = integrate_mpr_trajectory(r0, v0, dt=0.002, n_steps=6500)
        assert np.hypot(tr[-1, 0] - focus_eq.state[0], tr[-1, 1] - focus_eq.state[1]) < 0.08
        _mpr_draw_traj_arrows(ax_d, tr, color="#1f6f8b", arrow_fracs=(0.03, 0.12))
    for r0, v0 in [(0.06, 0.75), (0.55, 1.25), (0.22, 0.35), (0.55, -1.65), (1.85, -1.55), (1.88, 0.65)]:
        tr = integrate_mpr_trajectory(r0, v0, dt=0.002, n_steps=4500)
        assert np.hypot(tr[-1, 0] - node_eq.state[0], tr[-1, 1] - node_eq.state[1]) < 0.05
        _mpr_draw_traj_arrows(ax_d, tr, color="#7f5539", arrow_fracs=(0.04, 0.15), lw=1.1)

    ax_d.plot(node_eq.state[0], node_eq.state[1], "o", ms=7.2, color="black", zorder=7)
    ax_d.plot(focus_eq.state[0], focus_eq.state[1], "o", ms=7.2, color="black", zorder=7)
    ax_d.plot(saddle_eq.state[0], saddle_eq.state[1], "D", ms=6.8, mfc="white", mec="#c0392b", mew=1.8, zorder=7)
    ax_d.annotate("Node", xy=(node_eq.state[0], node_eq.state[1]), xytext=(0.24, -1.92), fontsize=8.6, fontweight="bold")
    ax_d.annotate("Focus", xy=(focus_eq.state[0], focus_eq.state[1]), xytext=(1.08, 0.42), fontsize=8.6, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8, shrinkA=1, shrinkB=5), zorder=8)
    ax_d.annotate("Saddle", xy=(saddle_eq.state[0], saddle_eq.state[1]), xytext=(0.14, -0.68), fontsize=8.6, color="#c0392b", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.85, shrinkA=1, shrinkB=4))
    legend_handles_d = [
        Patch(facecolor="#d9dde2", edgecolor="#888888", label="Focus basin"),
        Line2D([0], [0], color="#1b263b", lw=2.0, label=r"Separatrix ($W^s$)"),
        Line2D([0], [0], marker="o", color="none", mfc="black", mec="black", ms=6.0, label="Stable node / focus"),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec="#c0392b", mew=1.6, ms=5.8, label="Saddle"),
    ]
    ax_d.legend(handles=legend_handles_d, loc="upper right", frameon=True, framealpha=0.93, edgecolor="#dddddd")
    ax_d.set(xlim=(0.0, 2.0), ylim=(-2.0, 1.5), xlabel=r"$r/\Delta^{1/2}$", ylabel=r"$v/\Delta^{1/2}$")
    ax_d.set_title(r"(d) Phase Portrait ($\bar{\eta}=-5, J=15$)", loc="left", fontweight="bold")

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Montbrió–Pazó–Roxin (2015) PRX Fig. 1 via TVB AUTO2000 & Dual Jacobians",
                 fontsize=12.2, fontweight="bold", y=0.985)
    fig.savefig(fig_path, dpi=180)
    return fig


def simulate_mpr_step_latching(node_eq: bif.Equilibrium, focus_eq: bif.Equilibrium) -> dict[str, np.ndarray]:
    """Simulate PRX Fig. 2 transient step current (I = 3 on [0, 30]) causing state latching."""
    dt_sim = 0.002
    t_sim = np.arange(-10.0, 50.0, dt_sim)
    i_sim = np.where((t_sim >= 0.0) & (t_sim <= 30.0), 3.0, 0.0)
    r_sim = np.empty_like(t_sim)
    v_sim = np.empty_like(t_sim)
    r_st, v_st = float(node_eq.state[0]), float(node_eq.state[1])
    for idx in range(t_sim.size):
        r_sim[idx], v_sim[idx] = r_st, v_st
        r_st, v_st = _mpr_rk4_step(r_st, v_st, dt_sim, eta=-5.0, j_coup=15.0, delta=1.0, i_ext=float(i_sim[idx]))
    assert abs(r_sim[-1] - focus_eq.state[0]) < 1e-2 and abs(v_sim[-1] - focus_eq.state[1]) < 1e-2
    return {"t": t_sim, "I": i_sim, "r": r_sim, "v": v_sim}


def plot_mpr_step_latching(
    step_data: dict[str, np.ndarray],
    basin_data: dict[str, Any],
    eq_by_class: dict[str, bif.Equilibrium],
) -> plt.Figure:
    """Plot PRX Fig. 2 step-current switching time series alongside I=0 phase basin."""
    node_eq = eq_by_class["stable_node"]
    saddle_eq = eq_by_class["saddle"]
    focus_eq = eq_by_class["stable_focus"]
    t_sim, r_sim, v_sim, i_sim = step_data["t"], step_data["r"], step_data["v"], step_data["I"]

    fig2 = plt.figure(figsize=(11.5, 4.5))
    gs2 = gridspec.GridSpec(
        3, 2, figure=fig2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0, 0.55],
        left=0.07, right=0.98, bottom=0.13, top=0.91, hspace=0.16, wspace=0.28,
    )
    ax_r = fig2.add_subplot(gs2[0, 0])
    ax_v = fig2.add_subplot(gs2[1, 0], sharex=ax_r)
    ax_i = fig2.add_subplot(gs2[2, 0], sharex=ax_r)
    ax_pp = fig2.add_subplot(gs2[:, 1])

    for ax_ts in (ax_r, ax_v, ax_i):
        ax_ts.axvspan(0.0, 30.0, color="#fde68a", alpha=0.45, zorder=0)
        ax_ts.spines["top"].set_visible(False)
        ax_ts.spines["right"].set_visible(False)
    ax_r.plot(t_sim, r_sim, color="#0b3c5d", lw=1.8)
    ax_r.axhline(focus_eq.state[0], color="#888888", ls=":", lw=1.0)
    ax_r.set_ylabel(r"$r(t)$")
    ax_r.set_title("PRX Fig. 2 Step-Current Switching & Latching", loc="left", fontweight="bold")
    plt.setp(ax_r.get_xticklabels(), visible=False)
    ax_v.plot(t_sim, v_sim, color="#1f6f8b", lw=1.8)
    ax_v.axhline(focus_eq.state[1], color="#888888", ls=":", lw=1.0)
    ax_v.set_ylabel(r"$v(t)$")
    plt.setp(ax_v.get_xticklabels(), visible=False)
    ax_i.plot(t_sim, i_sim, color="#c0392b", lw=1.8)
    ax_i.set(ylabel=r"$I(t)$", xlabel=r"Time $t/\tau$", ylim=(-0.4, 3.6), xlim=(-10.0, 50.0))

    ax_pp.contourf(basin_data["rr"], basin_data["vv"], basin_data["focus_basin_mask"],
                   levels=[-0.5, 0.5, 1.5], colors=["#ffffff", "#d9dde2"], zorder=0)
    for sb in basin_data["sep_branches"]:
        ax_pp.plot(sb[:, 0], sb[:, 1], color="#1b263b", lw=1.6, ls="--", zorder=2)
    mask_on = (t_sim >= 0.0) & (t_sim <= 30.0)
    mask_off = t_sim >= 30.0
    ax_pp.plot(r_sim[mask_on], v_sim[mask_on], color="#d97706", lw=1.7, label=r"During pulse ($I=3$)", zorder=4)
    ax_pp.plot(r_sim[mask_off], v_sim[mask_off], color="#0b3c5d", lw=1.7, label=r"Post-pulse latching ($I=0$)", zorder=5)
    ax_pp.plot(node_eq.state[0], node_eq.state[1], "o", ms=6.5, color="black", zorder=6)
    ax_pp.plot(focus_eq.state[0], focus_eq.state[1], "o", ms=6.5, color="black", zorder=6)
    ax_pp.plot(saddle_eq.state[0], saddle_eq.state[1], "D", ms=6.0, mfc="white", mec="#c0392b", mew=1.6, zorder=6)
    ax_pp.set(xlim=(0.0, 3.0), ylim=(-2.1, 1.6), xlabel=r"$r/\Delta^{1/2}$", ylabel=r"$v/\Delta^{1/2}$")
    ax_pp.set_title("Phase-Plane Trajectory vs $I=0$ Basin", loc="left", fontweight="bold")
    ax_pp.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#dddddd")
    ax_pp.spines["top"].set_visible(False)
    ax_pp.spines["right"].set_visible(False)
    return fig2


def plot_mpr_heterogeneous_cusps(
    het_branches: dict[float, bif.BifurcationBranch],
    het_cusps: dict[float, bif.SpecialPoint],
) -> plt.Figure:
    """Plot PRX Fig. 9 bistability cusp shifts across Lorentzian weight spread ``Gamma``."""
    fig9, ax9 = plt.subplots(figsize=(6.4, 4.3))
    colors_g = {0.0: "#0b3c5d", 1.0: "#2a9d8f", 5.0: "#e76f51"}
    for gamma_val, br in het_branches.items():
        c_pt = het_cusps[gamma_val]
        ax9.plot(br.param1, br.param2, color=colors_g.get(gamma_val, "#333333"), lw=2.1,
                 label=rf"$\Gamma/\Delta^{{1/2}} = {gamma_val:g}$")
        ax9.plot(c_pt.param1, c_pt.param2, "o", ms=6.2, mfc="white",
                 mec=colors_g.get(gamma_val, "#333333"), mew=1.8, zorder=5)
    ax9.set(xlim=(-14.0, 0.0), ylim=(5.0, 25.0), xlabel=r"$\bar{\eta}/\Delta$", ylabel=r"$J/\Delta^{1/2}$")
    ax9.set_title("PRX Fig. 9: Bistability Cusp Shift Under Synaptic Heterogeneity", fontweight="bold")
    ax9.legend(loc="lower left", frameon=True, edgecolor="#dddddd")
    ax9.grid(alpha=0.25)
    ax9.spines["top"].set_visible(False)
    ax9.spines["right"].set_visible(False)
    fig9.tight_layout()
    return fig9


# ---------------------------------------------------------------------------
# Jansen-Rit (Grimbert & Faugeras 2006) Helpers & Figures
# ---------------------------------------------------------------------------


def make_jansen_rit_gf2006(mu: float = -0.045, a_gain: float = 3.25) -> models.JansenRit:
    """Instantiate configured JansenRit model with Grimbert & Faugeras (2006) parameters."""
    jr = models.JansenRit(
        v0=np.array([6.0]),
        A=np.array([float(a_gain)]),
        B=np.array([22.0]),
        a=np.array([0.1]),
        b=np.array([0.05]),
        nu_max=np.array([0.0025]),
        r=np.array([0.56]),
        J=np.array([135.0]),
        mu=np.array([float(mu)]),
    )
    jr.configure()
    return jr


def _jr_sigm_d123(x: float, nu_max: float = 0.0025, r: float = 0.56, v0: float = 6.0):
    s = 1.0 / (1.0 + np.exp(r * (v0 - x)))
    return (
        2.0 * nu_max * r * s * (1.0 - s),
        2.0 * nu_max * (r ** 2) * s * (1.0 - s) * (1.0 - 2.0 * s),
        2.0 * nu_max * (r ** 3) * s * (1.0 - s) * (1.0 - 6.0 * s * (1.0 - s)),
    )


def _jr_multilinear_bc(x: np.ndarray, a_gain: float, u: np.ndarray, v: np.ndarray, w: np.ndarray | None = None):
    _, s2_12, s3_12 = _jr_sigm_d123(float(x[1] - x[2]))
    _, s2_01, s3_01 = _jr_sigm_d123(float(1.0 * 135.0 * x[0]))
    _, s2_03, s3_03 = _jr_sigm_d123(float(0.25 * 135.0 * x[0]))
    out = np.zeros(6, dtype=complex)
    if w is None:
        out[3] = a_gain * 0.1 * s2_12 * (u[1] - u[2]) * (v[1] - v[2])
        out[4] = a_gain * 0.1 * 0.8 * 135.0 * s2_01 * (135.0 * u[0]) * (135.0 * v[0])
        out[5] = 22.0 * 0.05 * 0.25 * 135.0 * s2_03 * (0.25 * 135.0 * u[0]) * (0.25 * 135.0 * v[0])
    else:
        out[3] = a_gain * 0.1 * s3_12 * (u[1] - u[2]) * (v[1] - v[2]) * (w[1] - w[2])
        out[4] = a_gain * 0.1 * 0.8 * 135.0 * s3_01 * (135.0 * u[0]) * (135.0 * v[0]) * (135.0 * w[0])
        out[5] = 22.0 * 0.05 * 0.25 * 135.0 * s3_03 * (0.25 * 135.0 * u[0]) * (0.25 * 135.0 * v[0]) * (0.25 * 135.0 * w[0])
    return out


def compute_exact_jr_l1(jr: models.JansenRit, x: np.ndarray, mu_val: float, a_val: float) -> float:
    """Analytical Kuznetsov first Lyapunov coefficient l1 along JansenRit Hopf curves."""
    _, j_mat = eval_jacobian(jr, x, {"mu": float(mu_val), "A": float(a_val)})
    evs, vecs = np.linalg.eig(j_mat)
    ks = np.argsort(np.abs(evs.real))[:2]
    k = ks[0] if evs[ks[0]].imag > 0 else ks[1]
    om = float(evs[k].imag)
    q = vecs[:, k]
    ev_l, vec_l = np.linalg.eig(j_mat.T)
    kl = int(np.argmin(np.abs(ev_l - np.conj(1j * om))))
    p_vec = vec_l[:, kl]
    p_vec = p_vec / np.conj(np.vdot(p_vec, q))
    h20 = np.linalg.solve(2j * om * np.eye(6) - j_mat, _jr_multilinear_bc(x, a_val, q, q))
    h11 = np.linalg.solve(-j_mat, _jr_multilinear_bc(x, a_val, q, np.conj(q)))
    g21 = np.vdot(
        p_vec,
        _jr_multilinear_bc(x, a_val, q, q, np.conj(q))
        + 2.0 * _jr_multilinear_bc(x, a_val, q, h11)
        + _jr_multilinear_bc(x, a_val, np.conj(q), h20),
    )
    return float(np.real(g21) / (2.0 * om))


def continue_jansen_rit_codim2(
    jr: models.JansenRit,
    lp1_pt: bif.SpecialPoint,
    lp2_pt: bif.SpecialPoint,
    hb2: bif.SpecialPoint,
    lpc_sw: bif.SpecialPoint,
) -> dict[str, Any]:
    """Run 2-parameter (mu, A) codim-2 continuation and locate CP, BT, CPC, and analytical GH."""
    lim_2d = ((-0.15, 0.55), (2.2, 6.0))
    lp1_2d = bif.continue_codim2(jr, lp1_pt, ("mu", "A"), lim=lim_2d, ds=0.05, dsmax=0.5, nmx=600)
    lp2_2d = bif.continue_codim2(jr, lp2_pt, ("mu", "A"), lim=lim_2d, ds=0.05, dsmax=0.5, nmx=600)
    hb_2d = bif.continue_codim2(jr, hb2, ("mu", "A"), lim=lim_2d, ds=0.05, dsmax=0.8, nmx=1200)

    lp_cusp_check = bif.continue_codim2(
        jr, lp2_pt, ("mu", "A"), lim=((-0.15, 0.55), (0.5, 6.0)), ds=0.05, dsmax=0.5, nmx=600
    )
    cp_pt = lp_cusp_check.special_points("CP")[0]

    with silence_c_stdout():
        lpc2_up = bif.continue_codim2(
            jr, lpc_sw, ("mu", "A"), lim=lim_2d,
            ds=0.25, dsmax=4.0, nmx=70, ntst=20, ncol=4, bidirectional=False,
        )
        lpc2_dn = bif.continue_codim2(
            jr, lpc_sw, ("mu", "A"), lim=lim_2d,
            ds=-0.5, dsmax=30.0, nmx=45, ntst=20, ncol=4, iuz=[-10], vuz=[1200.0], bidirectional=False,
        )

    lpc2_mu = np.concatenate([lpc2_dn.param1[::-1], lpc2_up.param1[1:]])
    lpc2_a = np.concatenate([lpc2_dn.param2[::-1], lpc2_up.param2[1:]])
    cpc_idx = int(np.argmax(lpc2_up.param2))
    hb_l1 = np.array(
        [compute_exact_jr_l1(jr, hb_2d.u[k], hb_2d.param1[k], hb_2d.param2[k]) for k in range(len(hb_2d))]
    )
    valid_hb = np.arange(len(hb_2d)) > 100
    k_gh = int(np.where((hb_l1[:-1] * hb_l1[1:] < 0) & valid_hb[:-1])[0][0])
    alpha_gh = -hb_l1[k_gh] / (hb_l1[k_gh + 1] - hb_l1[k_gh])
    gh_mu = float((1.0 - alpha_gh) * hb_2d.param1[k_gh] + alpha_gh * hb_2d.param1[k_gh + 1])
    gh_a = float((1.0 - alpha_gh) * hb_2d.param2[k_gh] + alpha_gh * hb_2d.param2[k_gh + 1])
    return {
        "lp1_2d": lp1_2d,
        "lp2_2d": lp2_2d,
        "hb_2d": hb_2d,
        "lpc2_up": lpc2_up,
        "lpc2_mu": lpc2_mu,
        "lpc2_A": lpc2_a,
        "cp_pt": cp_pt,
        "bt_lp2": lp2_2d.special_points("BT")[0],
        "bt_hb2": hb_2d.special_points("BT")[0],
        "cpc_mu": float(lpc2_up.param1[cpc_idx]),
        "cpc_A": float(lpc2_up.param2[cpc_idx]),
        "k_gh": k_gh,
        "gh_mu": gh_mu,
        "gh_A": gh_a,
    }


def simulate_jansen_rit_bistable(mu: float = 0.125) -> dict[str, Any]:
    """Simulate coexisting alpha and spike-wave attractors in JansenRit at *mu*."""
    jr_b = make_jansen_rit_gf2006(mu=mu)
    eq_b = bif.find_equilibria(jr_b)[0]
    t_sim = np.linspace(0.0, 5000.0, 25001)
    sol_alpha = integrate_single_node(
        jr_b, eq_b.state + np.array([0.005, 0.8, -0.4, 0.0, 0.0, 0.0]), (0.0, 5000.0),
        t_eval=t_sim, max_step=0.5, rtol=1e-8, atol=1e-10,
    )
    sol_sw = integrate_single_node(
        jr_b, np.zeros(6), (0.0, 5000.0),
        t_eval=t_sim, max_step=0.5, rtol=1e-8, atol=1e-10,
    )
    tail_mask = t_sim >= 3500.0
    t_tail = t_sim[tail_mask]
    psp_a = sol_alpha.y[1, tail_mask] - sol_alpha.y[2, tail_mask]
    dpsp_a = sol_alpha.y[4, tail_mask] - sol_alpha.y[5, tail_mask]
    psp_sw = sol_sw.y[1, tail_mask] - sol_sw.y[2, tail_mask]
    dpsp_sw = sol_sw.y[4, tail_mask] - sol_sw.y[5, tail_mask]
    pks_a = np.where((psp_a[1:-1] > psp_a[:-2]) & (psp_a[1:-1] >= psp_a[2:]))[0] + 1
    pks_sw = np.where((psp_sw[1:-1] > psp_sw[:-2]) & (psp_sw[1:-1] >= psp_sw[2:]) & (psp_sw[1:-1] > 8.0))[0] + 1
    return {
        "eq_125": eq_b,
        "t_tail": t_tail,
        "psp_alpha": psp_a,
        "dpsp_alpha": dpsp_a,
        "psp_sw": psp_sw,
        "dpsp_sw": dpsp_sw,
        "pks_sw": pks_sw,
        "T_alpha": float(np.mean(np.diff(t_tail[pks_a]))),
        "T_sw": float(np.mean(np.diff(t_tail[pks_sw]))),
    }


def _draw_jr_1d_panel(
    ax: plt.Axes,
    br_eq: bif.BifurcationBranch,
    sw_env: dict[str, np.ndarray],
    al_env: dict[str, np.ndarray],
    sp1d: dict[str, Any],
    *,
    title_prefix: str = "(a) ",
) -> None:
    lp1_pt, lp2_pt = sp1d["LP1"], sp1d["LP2"]
    hb1, hb2, hb3 = sp1d["HB1"], sp1d["HB2"], sp1d["HB3"]
    lpc_sw, lpc_idx = sp1d["LPC"], sp1d["lpc_idx"]
    ax.axvspan(1000 * lp1_pt.param1, 1000 * lpc_sw.param1, color="#d8f3dc", alpha=0.45, zorder=0)
    ax.axvline(125.0, color="#444444", ls=":", lw=1.15, zorder=1)
    ax.text(127.5, -2.9, "p = 125 Hz\n(bistable)", fontsize=8.0, color="#333333", va="bottom")
    plot_equilibrium_segments(ax, br_eq, y_values=br_eq.u[:, 1] - br_eq.u[:, 2], param_scale=1000.0)
    sw_p = 1000.0 * sw_env["param1"]
    ax.plot(sw_p[: lpc_idx + 1], sw_env["vmax"][: lpc_idx + 1], color="#d97706", lw=1.65, ls="--",
            label="Spike-wave LC (unstable)", zorder=3)
    ax.plot(sw_p[: lpc_idx + 1], sw_env["vmin"][: lpc_idx + 1], color="#d97706", lw=1.65, ls="--", zorder=3)
    ax.plot(sw_p[lpc_idx:], sw_env["vmax"][lpc_idx:], color="#1e8449", lw=2.35, ls="-",
            label="Spike-wave LC (stable)", zorder=5)
    ax.plot(sw_p[lpc_idx:], sw_env["vmin"][lpc_idx:], color="#1e8449", lw=2.35, ls="-", zorder=5)
    al_p = 1000.0 * al_env["param1"]
    ax.plot(al_p, al_env["vmax"], color="#0e9594", lw=2.35, ls="-", label="Alpha LC (stable)", zorder=5)
    ax.plot(al_p, al_env["vmin"], color="#0e9594", lw=2.35, ls="-", zorder=5)

    for lbl, sp, mkr, col, xytext in [
        ("LP2 (-41.3)", lp2_pt, "o", "#1f5aa6", (-48, 3.0)),
        ("LP1 (113.6)", lp1_pt, "o", "#1f5aa6", (145, 1.3)),
        ("HB1 (-12.1)", hb1, "s", "#c0392b", (-52, 8.7)),
        ("HB2 (89.8)", hb2, "s", "#c0392b", (18, 9.7)),
        ("HB3 (315.7)", hb3, "s", "#c0392b", (268, 10.6)),
    ]:
        px, py = 1000.0 * sp.param1, float(sp.state[1] - sp.state[2])
        ax.scatter([px], [py], marker=mkr, s=52, color=col, edgecolors="white", linewidths=0.8, zorder=7)
        ax.annotate(lbl, xy=(px, py), xytext=xytext, fontsize=8.0, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.85, shrinkA=1, shrinkB=4), zorder=8)

    lpc_px, lpc_py = 1000.0 * lpc_sw.param1, float(sw_env["vmax"][lpc_idx])
    ax.scatter([lpc_px], [lpc_py], marker="^", s=64, color="#1e8449", edgecolors="white", lw=0.8, zorder=7)
    ax.scatter([lpc_px], [sw_env["vmin"][lpc_idx]], marker="^", s=54, color="#1e8449", edgecolors="white", lw=0.8, zorder=7)
    ax.annotate("LPC (137.4)", xy=(lpc_px, lpc_py), xytext=(164, 11.75), fontsize=8.2, fontweight="bold",
                color="#1e8449", arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.9, shrinkA=1, shrinkB=4), zorder=8)
    snic_px, snic_py = float(sw_p[-1]), float(sw_env["vmin"][-1])
    ax.scatter([snic_px], [snic_py], marker="D", s=54, color="#7d3c98", edgecolors="white", lw=0.8, zorder=7)
    ax.annotate("SNIC (HSN)", xy=(snic_px, snic_py), xytext=(55, -0.5), fontsize=8.2, fontweight="bold",
                color="#7d3c98", arrowprops=dict(arrowstyle="->", color="#7d3c98", lw=0.9, shrinkA=1, shrinkB=4), zorder=8)
    ax.set(xlim=(-60.0, 355.0), ylim=(-3.6, 13.0), xlabel=r"Input firing rate $p = 1000\,\mu$ [Hz]", ylabel=r"Pyramidal PSP $y_1 - y_2$ [mV]")
    ax.set_title(f"{title_prefix}1D Bifurcation Diagram (A = 3.25 mV)", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#dddddd")
    ax.grid(alpha=0.22, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_jr_period_panel(
    ax: plt.Axes,
    sw_env: dict[str, np.ndarray],
    al_env: dict[str, np.ndarray],
    sp1d: dict[str, Any],
    *,
    title_prefix: str = "(b) ",
) -> None:
    lp1_pt, lpc_sw, lpc_idx = sp1d["LP1"], sp1d["LPC"], sp1d["lpc_idx"]
    sw_p, al_p = 1000.0 * sw_env["param1"], 1000.0 * al_env["param1"]
    lpc_px = 1000.0 * lpc_sw.param1
    ax.axvspan(1000 * lp1_pt.param1, 1000 * lpc_sw.param1, color="#d8f3dc", alpha=0.45, zorder=0)
    ax.axvline(1000 * lp1_pt.param1, color="#7d3c98", ls="-.", lw=1.25, zorder=2)
    ax.axvline(125.0, color="#444444", ls=":", lw=1.1, zorder=1)
    ax.plot(sw_p[: lpc_idx + 1], sw_env["period"][: lpc_idx + 1], color="#d97706", lw=1.65, ls="--", label="Spike-wave (unstable)", zorder=3)
    ax.plot(sw_p[lpc_idx:], sw_env["period"][lpc_idx:], color="#1e8449", lw=2.35, ls="-", label="Spike-wave (stable -> SNIC)", zorder=5)
    ax.plot(al_p, al_env["period"], color="#0e9594", lw=2.35, ls="-", label="Alpha (~10.4–11.2 Hz)", zorder=5)
    ax.scatter([lpc_px], [lpc_sw.period], marker="^", s=64, color="#1e8449", edgecolors="white", lw=0.8, zorder=7)
    ax.annotate(f"LPC\n(T={lpc_sw.period:.0f} ms, {1000/lpc_sw.period:.1f} Hz)", xy=(lpc_px, lpc_sw.period), xytext=(158, 265),
                fontsize=8.0, fontweight="bold", color="#1e8449",
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.85, shrinkA=1, shrinkB=4), zorder=8)
    ax.annotate("SNIC asymptote\n" + r"$T \propto (p - p_{\mathrm{LP1}})^{-1/2}$", xy=(1000 * lp1_pt.param1, 780), xytext=(155, 760),
                fontsize=8.2, fontweight="bold", color="#7d3c98",
                arrowprops=dict(arrowstyle="->", color="#7d3c98", lw=0.9, shrinkA=2, shrinkB=4), zorder=8)
    ax.text(210, 108, "Alpha plateau (~90–96 ms)", fontsize=8.2, color="#0e9594", fontweight="bold")
    ax.set_yscale("log")
    ax.set(xlim=(-30.0, 340.0), ylim=(75.0, 1450.0), xlabel=r"Input firing rate $p = 1000\,\mu$ [Hz]", ylabel="Period $T$ [ms]")
    ax.set_yticks([80, 100, 150, 200, 300, 500, 800, 1200])
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title(f"{title_prefix}Oscillation Period & Frequency vs Input Rate", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#dddddd")
    ax.grid(alpha=0.22, ls=":", which="both")
    ax.spines["top"].set_visible(False)
    ax_f = ax.twinx()
    ax_f.set_yscale("log")
    ax_f.set_ylim(1000.0 / 75.0, 1000.0 / 1450.0)
    freq_ticks = [12.0, 10.0, 7.0, 5.0, 3.0, 2.0, 1.0]
    ax_f.set_yticks(freq_ticks)
    ax_f.set_yticklabels([f"{fv:g}" for fv in freq_ticks])
    ax_f.set_ylabel("Frequency $f = 1000/T$ [Hz]")
    ax_f.spines["top"].set_visible(False)


def _draw_jr_bistable_panel(ax: plt.Axes, bis: dict[str, Any], *, title_prefix: str = "(c) ") -> None:
    t_tail = bis["t_tail"]
    t_start = t_tail[bis["pks_sw"][0]] - 45.0
    m = (t_tail >= t_start) & (t_tail <= t_start + 720.0)
    t_win = t_tail[m] - t_start
    ax.plot(t_win, bis["psp_alpha"][m], color="#0e9594", lw=1.9,
            label=f"Alpha ({1000/bis['T_alpha']:.2f} Hz, T={bis['T_alpha']:.1f} ms)", zorder=4)
    ax.plot(t_win, bis["psp_sw"][m], color="#1e8449", lw=1.9,
            label=f"Spike-wave ({1000/bis['T_sw']:.2f} Hz, T={bis['T_sw']:.1f} ms)", zorder=3)
    eq = bis["eq_125"]
    ax.axhline(eq.state[1] - eq.state[2], color="#64748b", ls=":", lw=1.1, label="Upper saddle focus")
    ax.set(xlim=(0.0, 720.0), ylim=(0.5, 16.6), xlabel="Time $t$ (post-transient) [ms]", ylabel=r"Pyramidal PSP $y_1 - y_2$ [mV]")
    ax.set_title(f"{title_prefix}Coexisting Attractors at p = 125 Hz", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd")
    ax.grid(alpha=0.22, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax_ins = ax.inset_axes([0.58, 0.56, 0.39, 0.39])
    ax_ins.patch.set_alpha(1.0)
    ax_ins.plot(bis["psp_sw"], bis["dpsp_sw"], color="#1e8449", lw=1.35)
    ax_ins.plot(bis["psp_alpha"], bis["dpsp_alpha"], color="#0e9594", lw=1.35)
    ax_ins.scatter([eq.state[1] - eq.state[2]], [0.0], marker="D", s=26, color="#c0392b", edgecolors="white", lw=0.6, zorder=6)
    ax_ins.set(xticks=[2, 6, 10], yticks=[-0.2, 0.0, 0.2], title="Phase projection")
    ax_ins.set_xlabel(r"$y_1 - y_2$ [mV]", fontsize=7.6, labelpad=1.5)
    ax_ins.set_ylabel(r"$y_4 - y_5$ [mV/ms]", fontsize=7.4, labelpad=2.0)
    ax_ins.tick_params(labelsize=7.2)
    ax_ins.grid(alpha=0.2, ls=":")
    ax_ins.spines["top"].set_visible(False)
    ax_ins.spines["right"].set_visible(False)


def _draw_jr_codim2_panel(ax: plt.Axes, c2: dict[str, Any], sp1d: dict[str, Any], *, title_prefix: str = "(d) ") -> None:
    hb_2d = c2["hb_2d"]
    k_gh = c2["k_gh"]
    hb_p = 1000.0 * hb_2d.param1
    hb_a = hb_2d.param2
    ax.plot(hb_p[: k_gh + 1], hb_a[: k_gh + 1], color="#c0392b", lw=1.8, ls="--", label="HB (subcritical)", zorder=4)
    ax.plot(hb_p[k_gh:], hb_a[k_gh:], color="#c0392b", lw=2.2, ls="-", label="HB (supercritical)", zorder=4)
    ax.plot(1000.0 * c2["lp1_2d"].param1, c2["lp1_2d"].param2, color="#1f5aa6", lw=2.1, label="LP (saddle-node / SNIC)", zorder=3)
    ax.plot(1000.0 * c2["lp2_2d"].param1, c2["lp2_2d"].param2, color="#1f5aa6", lw=2.1, zorder=3)
    ax.plot(1000.0 * c2["lpc2_mu"], c2["lpc2_A"], color="#1e8449", lw=2.0, ls="-.", label="LPC (fold of cycles)", zorder=5)
    ax.axhline(3.25, color="#444444", ls=":", lw=1.2, zorder=2)
    ax.text(355.0, 3.04, "A = 3.25 mV (a, b)", fontsize=8.0, color="#333333")
    for sp_m, mkr_m, col_m in [
        (sp1d["HB1"], "s", "#c0392b"), (sp1d["HB2"], "s", "#c0392b"), (sp1d["HB3"], "s", "#c0392b"),
        (sp1d["LP1"], "o", "#1f5aa6"), (sp1d["LPC"], "^", "#1e8449"),
    ]:
        ax.scatter([1000.0 * sp_m.param1], [sp_m.param2], marker=mkr_m, s=30, color=col_m, edgecolors="white", lw=0.6, zorder=6)

    bt_px, bt_py = 1000.0 * c2["bt_lp2"].param1, c2["bt_lp2"].param2
    gh_px, gh_py = 1000.0 * c2["gh_mu"], c2["gh_A"]
    cpc_px, cpc_py = 1000.0 * c2["cpc_mu"], c2["cpc_A"]
    ax.scatter([bt_px], [bt_py], marker="s", s=64, color="#c0392b", edgecolors="black", lw=0.8, zorder=7)
    ax.annotate(f"BT ({bt_px:.1f}, {bt_py:.2f})", xy=(bt_px, bt_py), xytext=(235.0, 2.48), fontsize=8.1, fontweight="bold",
                color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9, shrinkA=1, shrinkB=4), zorder=8)
    ax.scatter([gh_px], [gh_py], marker="D", s=60, color="#d35400", edgecolors="black", lw=0.8, zorder=7)
    ax.annotate(f"GH ({gh_px:.1f}, {gh_py:.2f})", xy=(gh_px, gh_py), xytext=(-108.0, 4.18), fontsize=8.1, fontweight="bold",
                color="#d35400", arrowprops=dict(arrowstyle="->", color="#d35400", lw=0.9, shrinkA=1, shrinkB=4), zorder=8)
    ax.scatter([cpc_px], [cpc_py], marker="^", s=68, color="#1e8449", edgecolors="black", lw=0.8, zorder=7)
    ax.annotate(f"CPC ({cpc_px:.1f}, {cpc_py:.2f})", xy=(cpc_px, cpc_py), xytext=(228.0, 4.15), fontsize=8.1, fontweight="bold",
                color="#1e8449", arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.9, shrinkA=1, shrinkB=4), zorder=8)
    ax.text(-118.0, 2.55, "Monostable\nresting", fontsize=8.4, color="#333333")
    ax.text(425.0, 4.45, "Depolarization\nblock / resting", fontsize=8.4, color="#333333", ha="center")
    ax.text(345.0, 2.75, "Note: CP lies at\n(400.2 Hz, 1.73 mV)", fontsize=7.6, color="#1f5aa6", style="italic")
    ax.set(xlim=(-140.0, 520.0), ylim=(2.2, 6.0), xlabel=r"Input firing rate $p = 1000\,\mu$ [Hz]", ylabel="Excitatory synaptic gain $A$ [mV]")
    ax.set_title(f"{title_prefix}2-Parameter (p, A) Codimension-2 Map", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#dddddd", ncol=2)
    ax.grid(alpha=0.22, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_jansen_rit_1d_and_period(br_eq, sw_env, al_env, sp1d) -> plt.Figure:
    """Plot intermediate 1D bifurcation diagram and period curve for JansenRit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    _draw_jr_1d_panel(ax1, br_eq, sw_env, al_env, sp1d, title_prefix="(a) ")
    _draw_jr_period_panel(ax2, sw_env, al_env, sp1d, title_prefix="(b) ")
    fig.tight_layout()
    return fig


def plot_jansen_rit_bistable(bistable_data: dict[str, Any]) -> plt.Figure:
    """Plot intermediate bistable waveform comparison at p = 125 Hz."""
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    _draw_jr_bistable_panel(ax, bistable_data, title_prefix="")
    fig.tight_layout()
    return fig


def plot_jansen_rit_codim2_map(c2_data: dict[str, Any], sp1d: dict[str, Any]) -> plt.Figure:
    """Plot intermediate 2-parameter (p, A) codimension-2 phase diagram for JansenRit."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    _draw_jr_codim2_panel(ax, c2_data, sp1d, title_prefix="")
    fig.tight_layout()
    return fig


def plot_jansen_rit_overview(
    br_eq: bif.BifurcationBranch,
    sw_env: dict[str, np.ndarray],
    al_env: dict[str, np.ndarray],
    sp1d: dict[str, Any],
    bistable_data: dict[str, Any],
    c2_data: dict[str, Any],
    fig_path: pathlib.Path,
) -> plt.Figure:
    """Render and save the complete 2x2 JansenRit bifurcation & rhythm figure."""
    configure_demo_style(font_size=9.8)
    fig = plt.figure(figsize=(14.6, 9.8), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.06, right=0.955, bottom=0.065, top=0.915, wspace=0.28, hspace=0.28)
    _draw_jr_1d_panel(fig.add_subplot(gs[0, 0]), br_eq, sw_env, al_env, sp1d)
    _draw_jr_period_panel(fig.add_subplot(gs[0, 1]), sw_env, al_env, sp1d)
    _draw_jr_bistable_panel(fig.add_subplot(gs[1, 0]), bistable_data)
    _draw_jr_codim2_panel(fig.add_subplot(gs[1, 1]), c2_data, sp1d)
    fig.suptitle(
        "Jansen–Rit Bifurcation & Bistable Rhythm Analysis (Grimbert & Faugeras, 2006) via TVB AUTO2000",
        fontsize=12.6, fontweight="bold", y=0.968,
    )
    fig.savefig(fig_path, dpi=180)
    return fig


# ---------------------------------------------------------------------------
# Wilson-Cowan PRC & Delay Synchrony Helpers & Figures
# ---------------------------------------------------------------------------


def _wc_rhs_fast(y: np.ndarray, coup_e: float = 0.0) -> np.ndarray:
    """Fast Sanz-Leon Table 1 WilsonCowan RHS matching compiled C++ kernel."""
    e_val, i_val = y[0], y[1]
    x_e = 1.2 * (10.0 * e_val - 6.0 * i_val + 0.5 - 2.0)
    x_i = 2.0 * (10.0 * e_val - 1.0 * i_val - 3.5)
    return np.array(
        [(-e_val + 1.0 / (1.0 + np.exp(-x_e))) / 10.0 + coup_e, (-i_val + 1.0 / (1.0 + np.exp(-x_i))) / 10.0],
        dtype=np.float64,
    )


def measure_finite_pulse_prc(
    prc: bif.PhaseResponseCurve,
    *,
    delta: float = 0.015,
    n_phases: int = 16,
    n_cycles: int = 8,
) -> dict[str, Any]:
    """Kick the limit cycle at *n_phases* and measure asymptotic phase shift per component."""
    dt_k = 0.05
    n_steps = int(round((n_cycles + 1.0) * prc.period / dt_k))
    t_grid = np.arange(n_steps + 1) * dt_k
    e_mid = 0.5 * (float(prc.u[:, 0].min()) + float(prc.u[:, 0].max()))

    def _rk4(y0):
        tr = np.empty((n_steps + 1, 2), dtype=np.float64)
        y = np.asarray(y0, dtype=np.float64).copy()
        tr[0] = y
        for s in range(n_steps):
            k1 = _wc_rhs_fast(y)
            k2 = _wc_rhs_fast(y + 0.5 * dt_k * k1)
            k3 = _wc_rhs_fast(y + 0.5 * dt_k * k2)
            k4 = _wc_rhs_fast(y + dt_k * k3)
            y = y + (dt_k / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            tr[s + 1] = y
        return tr

    def _cross(tr):
        e = tr[:, 0]
        idx = np.where((e[:-1] < e_mid) & (e[1:] >= e_mid))[0]
        return np.array([t_grid[i] + (e_mid - e[i]) / (e[i + 1] - e[i]) * dt_k for i in idx], dtype=np.float64)

    phases = np.linspace(0.0, 2.0 * np.pi, n_phases, endpoint=False)
    emp_ze = np.empty(n_phases, dtype=np.float64)
    emp_zi = np.empty(n_phases, dtype=np.float64)
    for k, th in enumerate(phases):
        u0 = prc.evaluate(th, field="u")
        c_ref = _cross(_rk4(u0))
        c_ke = _cross(_rk4(u0 + np.array([delta, 0.0])))
        c_ki = _cross(_rk4(u0 + np.array([0.0, delta])))
        t_ref = c_ref[n_cycles - 1]
        t_ke = c_ke[np.argmin(np.abs(c_ke - t_ref))]
        t_ki = c_ki[np.argmin(np.abs(c_ki - t_ref))]
        emp_ze[k] = (((prc.omega * (t_ref - t_ke) + np.pi) % (2.0 * np.pi)) - np.pi) / delta
        emp_zi[k] = (((prc.omega * (t_ref - t_ki) + np.pi) % (2.0 * np.pi)) - np.pi) / delta

    pred = prc.evaluate(phases, field="z_phase")
    r2_e = 1.0 - float(np.sum((emp_ze - pred[:, 0]) ** 2) / np.sum((emp_ze - emp_ze.mean()) ** 2))
    r2_i = 1.0 - float(np.sum((emp_zi - pred[:, 1]) ** 2) / np.sum((emp_zi - emp_zi.mean()) ** 2))
    return {"phases": phases, "emp_ze": emp_ze, "emp_zi": emp_zi, "r2_e": r2_e, "r2_i": r2_i, "e_mid": e_mid}


def gamma_slope_at_zero(res: dict[str, np.ndarray]) -> float:
    """Compute central finite-difference slope ``dGamma/dpsi`` at in-phase ``psi = 0``."""
    gam, psi = res["gamma"], res["phase"]
    return float((gam[1] - gam[-1]) / (2.0 * (psi[1] - psi[0])))


def scan_wc_delay_stability(
    prc: bif.PhaseResponseCurve,
    *,
    g_syn: float = 0.004,
    g_tvb: float = 0.10,
    delay_short: float = 2.0,
    delay_half: float = 24.0,
) -> dict[str, Any]:
    """Scan weak-coupling phase stability ``Gamma'(0; tau_d)`` over delays ``0..35 ms``."""
    coupling_add = lambda u2, _u1: np.array([g_syn * u2[0], 0.0], dtype=np.float64)

    def _df_dc0(u1):
        s_e = 1.0 / (1.0 + np.exp(-1.2 * (10.0 * u1[0] - 6.0 * u1[1] + 0.5 - 2.0)))
        return (1.2 / 10.0) * s_e * (1.0 - s_e)

    coupling_tvb = lambda u2, u1: np.array([_df_dc0(u1) * g_tvb * u2[0], 0.0], dtype=np.float64)
    delays_ms = np.linspace(0.0, 35.0, 71)
    slopes_add = np.array([gamma_slope_at_zero(prc.interaction_function(coupling_add, delay=float(d))) for d in delays_ms])
    slopes_tvb = np.array([gamma_slope_at_zero(prc.interaction_function(coupling_tvb, delay=float(d))) for d in delays_ms])
    return {
        "delays_ms": delays_ms,
        "slopes_add": slopes_add,
        "slopes_tvb": slopes_tvb,
        "delay_short": delay_short,
        "delay_half": delay_half,
        "if_short": prc.interaction_function(coupling_add, delay=delay_short),
        "if_half": prc.interaction_function(coupling_add, delay=delay_half),
        "if_tvb_short": prc.interaction_function(coupling_tvb, delay=delay_short),
        "if_tvb_half": prc.interaction_function(coupling_tvb, delay=delay_half),
    }


def simulate_two_node_wc_dde(
    prc: bif.PhaseResponseCurve,
    delay_ms: float,
    *,
    g_coup: float = 0.004,
    t_total: float = 2500.0,
    dt: float = 0.1,
    psi0: float = 0.8,
) -> dict[str, Any]:
    """Integrate two delayed excitatory-coupled WilsonCowan populations via RK4 ring buffer."""
    e_mid = 0.5 * (float(prc.u[:, 0].min()) + float(prc.u[:, 0].max()))
    n_steps = int(round(t_total / dt))
    d_steps = int(round(delay_ms / dt))
    hist_len = max(1, d_steps + 1)
    buf = np.zeros((hist_len + n_steps, 2, 2), dtype=np.float64)
    for k in range(hist_len):
        t_h = (k - hist_len + 1) * dt
        buf[k, 0] = prc.evaluate(prc.omega * t_h, field="u")
        buf[k, 1] = prc.evaluate(prc.omega * t_h + psi0, field="u")

    for n in range(hist_len - 1, hist_len + n_steps - 1):
        y1, y2 = buf[n, 0], buf[n, 1]
        y1_d0, y2_d0 = buf[n - d_steps, 0], buf[n - d_steps, 1]
        idx_m = n - d_steps + (1 if d_steps > 0 else 0)
        y1_dm, y2_dm = buf[idx_m, 0], buf[idx_m, 1]
        y1_dh, y2_dh = 0.5 * (y1_d0 + y1_dm), 0.5 * (y2_d0 + y2_dm)
        k1_1, k1_2 = _wc_rhs_fast(y1, g_coup * y2_d0[0]), _wc_rhs_fast(y2, g_coup * y1_d0[0])
        k2_1, k2_2 = _wc_rhs_fast(y1 + 0.5 * dt * k1_1, g_coup * y2_dh[0]), _wc_rhs_fast(y2 + 0.5 * dt * k1_2, g_coup * y1_dh[0])
        k3_1, k3_2 = _wc_rhs_fast(y1 + 0.5 * dt * k2_1, g_coup * y2_dh[0]), _wc_rhs_fast(y2 + 0.5 * dt * k2_2, g_coup * y1_dh[0])
        k4_1, k4_2 = _wc_rhs_fast(y1 + dt * k3_1, g_coup * y2_dm[0]), _wc_rhs_fast(y2 + dt * k3_2, g_coup * y1_dm[0])
        buf[n + 1, 0] = y1 + (dt / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
        buf[n + 1, 1] = y2 + (dt / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)

    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
    traj = buf[hist_len - 1 :]
    tail = int(300.0 / dt)
    e1, e2 = traj[-tail:, 0, 0], traj[-tail:, 1, 0]
    corr = float(np.corrcoef(e1, e2)[0, 1])
    c1 = np.where((e1[:-1] < e_mid) & (e1[1:] >= e_mid))[0]
    c2 = np.where((e2[:-1] < e_mid) & (e2[1:] >= e_mid))[0]
    t1_c = c1 * dt + (e_mid - e1[c1]) / (e1[c1 + 1] - e1[c1]) * dt
    t2_c = c2 * dt + (e_mid - e2[c2]) / (e2[c2 + 1] - e2[c2]) * dt
    t_coup = float(np.mean(np.diff(t1_c)))
    t1_ref = t1_c[-2]
    t2_near = t2_c[np.argmin(np.abs(t2_c - t1_ref))]
    dphi = ((2.0 * np.pi * (t1_ref - t2_near) / t_coup + np.pi) % (2.0 * np.pi)) - np.pi
    return {"t": t_arr, "traj": traj, "dphi": dphi, "corr": corr, "t_coup": t_coup, "delay": delay_ms}


def plot_wc_prc_and_derivative(prc: bif.PhaseResponseCurve, pulse_data: dict[str, Any]) -> plt.Figure:
    """Plot Type II adjoint iPRC overlaid with finite-pulse tests alongside derivative PRC."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.1))
    ticks = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi]
    lbls = [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
    ph_c = np.append(prc.phase, 2.0 * np.pi)
    z_c = np.vstack([prc.z_phase, prc.z_phase[0:1]])
    dz_c = np.vstack([prc.dz_dt, prc.dz_dt[0:1]])

    ax_l.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax_l.plot(ph_c, z_c[:, 0], color="#0072B2", lw=2.2, label=r"$Z_E(\theta)$ (adjoint)")
    ax_l.plot(ph_c, z_c[:, 1], color="#D55E00", lw=2.2, label=r"$Z_I(\theta)$ (adjoint)")
    ax_l.plot(pulse_data["phases"], pulse_data["emp_ze"], "o", ms=5.4, mfc="white", mec="#0072B2", mew=1.5,
              label=rf"Pulse $\Delta E$ ($R^2={pulse_data['r2_e']:.3f}$)")
    ax_l.plot(pulse_data["phases"], pulse_data["emp_zi"], "s", ms=4.8, mfc="white", mec="#D55E00", mew=1.5,
              label=rf"Pulse $\Delta I$ ($R^2={pulse_data['r2_i']:.3f}$)")
    ax_l.set(xlim=(0.0, 2.0 * np.pi), xticks=ticks, xticklabels=lbls,
             xlabel=r"Oscillation phase $\theta$ (rad)", ylabel=r"$Z_\phi(\theta)$ (rad / unit)",
             title="Adjoint iPRC vs. Finite-Pulse Kicks")
    ax_l.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="#dddddd", ncol=2)

    ax_r.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax_r.plot(ph_c, dz_c[:, 0], color="#0072B2", lw=2.0, label=r"$\dot{z}_E(t)$")
    ax_r.plot(ph_c, dz_c[:, 1], color="#D55E00", lw=2.0, label=r"$\dot{z}_I(t)$")
    ax_r.set(xlim=(0.0, 2.0 * np.pi), xticks=ticks, xticklabels=lbls,
             xlabel=r"Oscillation phase $\theta$ (rad)", ylabel=r"$\dot{z}_{\mathrm{time}} = -J_x^\top z_{\mathrm{time}}$",
             title=r"Derivative PRC ($\dot{z}_{\mathrm{time}}$)")
    ax_r.legend(loc="lower left", fontsize=8.5, frameon=True, edgecolor="#dddddd")

    for ax in (ax_l, ax_r):
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_wc_delay_interaction(delay_data: dict[str, Any], period_ms: float) -> plt.Figure:
    """Plot odd coupling function Gamma(psi) and in-phase stability slope Gamma'(0; tau_d)."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.1))
    if_s, if_h = delay_data["if_short"], delay_data["if_half"]
    d_s, d_h = delay_data["delay_short"], delay_data["delay_half"]
    psi_raw = if_s["phase"]
    psi_sh = ((psi_raw + np.pi) % (2.0 * np.pi)) - np.pi
    idx = np.argsort(psi_sh)
    psi_plot = np.concatenate(([-np.pi], psi_sh[idx], [np.pi]))
    wrap = lambda res: np.concatenate(([res["gamma"][idx][-1]], res["gamma"][idx], [res["gamma"][idx][0]]))

    ax_l.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax_l.axvline(0.0, color="#cccccc", lw=0.8)
    ax_l.plot(psi_plot, wrap(if_s), color="#D55E00", lw=2.1, label=rf"Short $\tau_d={d_s:.0f}\,$ms (anti-phase $\psi=\pm\pi$)")
    ax_l.plot(psi_plot, wrap(if_h), color="#0072B2", lw=2.1, label=rf"Half-period $\tau_d={d_h:.0f}\,$ms (in-phase $\psi=0$)")
    ax_l.set(xlim=(-np.pi, np.pi),
             xticks=[-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi],
             xticklabels=[r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"],
             xlabel=r"Phase difference $\psi = \phi_2 - \phi_1$", ylabel=r"$\Gamma(\psi; \tau_d)$ (rad/ms)",
             title=r"Odd Coupling Interaction $\Gamma(\psi; \tau_d)$")
    ax_l.legend(loc="upper left", fontsize=8.0, frameon=True, edgecolor="#dddddd")

    delays = delay_data["delays_ms"]
    ax_r.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax_r.axvline(0.5 * period_ms, color="#999999", ls="--", lw=1.0, label=r"$T/2$")
    ax_r.plot(delays, delay_data["slopes_add"], color="#1B2A4A", lw=2.0, label="Additive synaptic coupling")
    ax_r.plot(delays, 0.35 * delay_data["slopes_tvb"], color="#009E73", lw=1.6, ls="-.", label=r"TVB sigmoid coupling (scaled)")
    ax_r.set(xlim=(0.0, 35.0), xlabel=r"Conduction delay $\tau_d$ (ms)", ylabel=r"$\Gamma'(0; \tau_d)$",
             title=r"In-Phase Stability Transition ($\Gamma'(0) < 0$ is stable)")
    ax_r.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="#dddddd")

    for ax in (ax_l, ax_r):
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_wilson_cowan_prc_overview(
    br_eq: bif.BifurcationBranch,
    br_lc: bif.BifurcationBranch,
    hb_pt: bif.SpecialPoint,
    uz_pt: bif.SpecialPoint,
    prc: bif.PhaseResponseCurve,
    pulse_data: dict[str, Any],
    delay_data: dict[str, Any],
    dde_short: dict[str, Any],
    dde_half: dict[str, Any],
    fig_path: pathlib.Path,
) -> plt.Figure:
    """Render and save the complete 2x2 WilsonCowan PRC & delay-synchrony figure."""
    fig = plt.figure(figsize=(12.6, 8.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.065, right=0.975, bottom=0.075, top=0.905, wspace=0.25, hspace=0.33)
    phase_ticks = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi]
    phase_labels = [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
    ph_c = np.append(prc.phase, 2.0 * np.pi)
    u_c = np.vstack([prc.u, prc.u[0:1]])
    z_c = np.vstack([prc.z_phase, prc.z_phase[0:1]])
    dz_c = np.vstack([prc.dz_dt, prc.dz_dt[0:1]])

    # (a) Limit cycle waveforms + 1D continuation inset
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(ph_c, u_c[:, 0], color="#0072B2", lw=2.2, label=r"$E(\theta)$ (peak at $\theta=0$)")
    ax_a.plot(ph_c, u_c[:, 1], color="#D55E00", lw=2.2, label=r"$I(\theta)$")
    ax_a.set(xlim=(0.0, 2.0 * np.pi), ylim=(0.08, 1.34), xticks=phase_ticks, xticklabels=phase_labels,
             xlabel=r"Oscillation phase $\theta$ (rad)", ylabel="Population activity")
    ax_a.set_title(rf"(a) Wilson–Cowan Limit Cycle ($P=0.5$, $T={prc.period:.2f}\,$ms)", loc="left", fontweight="bold", fontsize=10.5)
    ax_a.legend(loc="lower left", fontsize=8.3, framealpha=0.94, edgecolor="#dddddd")
    ax_a.grid(alpha=0.24, lw=0.6)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    ax_ins_a = ax_a.inset_axes([0.52, 0.59, 0.45, 0.38])
    plot_equilibrium_segments(ax_ins_a, br_eq, y_values=br_eq.u[:, 0], color_stable="#1B2A4A", color_unstable="#7A869A",
                              lw_stable=1.2, lw_unstable=1.2, label_stable=None, label_unstable=None)
    ax_ins_a.plot(br_lc.param1, br_lc.u[:, 0], color="#0072B2", lw=1.5)
    ax_ins_a.plot(br_lc.param1, br_lc.u_min[:, 0], color="#0072B2", lw=1.5)
    ax_ins_a.plot(hb_pt.param1, hb_pt.state[0], "s", ms=4.8, color="#C0392B", zorder=6)
    ax_ins_a.plot(uz_pt.param1, uz_pt.state[0], "*", ms=7.2, color="#009E73", mec="#1B2A4A", mew=0.5, zorder=7)
    ax_ins_a.annotate("HB", xy=(hb_pt.param1, hb_pt.state[0]), xytext=(hb_pt.param1 - 0.58, hb_pt.state[0] + 0.12),
                      fontsize=7.2, color="#C0392B", fontweight="bold")
    ax_ins_a.annotate("UZ", xy=(uz_pt.param1, uz_pt.state[0]), xytext=(uz_pt.param1 - 0.05, uz_pt.state[0] + 0.14),
                      fontsize=7.2, color="#009E73", fontweight="bold")
    ax_ins_a.set(xlim=(-1.6, 1.1), ylim=(-0.02, 1.02))
    ax_ins_a.set_xlabel("$P$", fontsize=7.5, labelpad=1)
    ax_ins_a.set_ylabel("$E$", fontsize=7.5, labelpad=1)
    ax_ins_a.tick_params(labelsize=6.8, length=2.2, pad=1.5)
    ax_ins_a.set_title("1D Continuation", fontsize=7.6, pad=2)
    ax_ins_a.grid(alpha=0.2, lw=0.5)
    ax_ins_a.patch.set_alpha(0.95)

    # (b) Adjoint iPRC + 16 pulse kicks + Derivative PRC inset
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axhline(0.0, color="#666666", ls=":", lw=1.0, zorder=1)
    ax_b.plot(ph_c, z_c[:, 0], color="#0072B2", lw=2.2, label=r"$Z_E(\theta)$ (adjoint)")
    ax_b.plot(ph_c, z_c[:, 1], color="#D55E00", lw=2.2, label=r"$Z_I(\theta)$ (adjoint)")
    ax_b.plot(pulse_data["phases"], pulse_data["emp_ze"], "o", ms=5.4, mfc="white", mec="#0072B2", mew=1.6,
              label=rf"Pulse $\Delta E$ ($R^2={pulse_data['r2_e']:.3f}$)", zorder=6)
    ax_b.plot(pulse_data["phases"], pulse_data["emp_zi"], "s", ms=4.8, mfc="white", mec="#D55E00", mew=1.5,
              label=rf"Pulse $\Delta I$ ($R^2={pulse_data['r2_i']:.3f}$)", zorder=6)
    ax_b.set(xlim=(0.0, 2.0 * np.pi), ylim=(-68.0, 58.0), xticks=phase_ticks, xticklabels=phase_labels,
             xlabel=r"Oscillation phase $\theta$ (rad)", ylabel=r"Phase response $Z_\phi(\theta)$ (rad / unit)")
    ax_b.set_title("(b) Type II Adjoint iPRC & Finite-Pulse Validation", loc="left", fontweight="bold", fontsize=10.5)
    ax_b.legend(loc="upper right", fontsize=7.6, framealpha=0.95, edgecolor="#dddddd", ncol=2, columnspacing=0.8)
    ax_b.grid(alpha=0.24, lw=0.6)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    ax_ins_b = ax_b.inset_axes([0.09, 0.08, 0.41, 0.29])
    ax_ins_b.axhline(0.0, color="#888888", ls=":", lw=0.8)
    ax_ins_b.plot(ph_c, dz_c[:, 0], color="#0072B2", lw=1.3, label=r"$\dot{z}_E$")
    ax_ins_b.plot(ph_c, dz_c[:, 1], color="#D55E00", lw=1.3, label=r"$\dot{z}_I$")
    ax_ins_b.set(xlim=(0.0, 2.0 * np.pi), xticks=[0.0, np.pi, 2.0 * np.pi], xticklabels=[r"$0$", r"$\pi$", r"$2\pi$"])
    ax_ins_b.tick_params(labelsize=6.6, length=2.0, pad=1.2)
    ax_ins_b.set_title(r"Derivative PRC ($\dot{z}_{\mathrm{time}}$)", fontsize=7.4, pad=2)
    ax_ins_b.legend(loc="lower left", fontsize=6.8, frameon=False, ncol=2, handlelength=1.0, columnspacing=0.5)
    ax_ins_b.grid(alpha=0.2, lw=0.5)
    ax_ins_b.patch.set_alpha(0.96)

    # (c) Weak-coupling Gamma(psi) + stability eigenvalue inset
    ax_c = fig.add_subplot(gs[1, 0])
    if_s, if_h = delay_data["if_short"], delay_data["if_half"]
    d_s, d_h = delay_data["delay_short"], delay_data["delay_half"]
    psi_raw = if_s["phase"]
    psi_sh = ((psi_raw + np.pi) % (2.0 * np.pi)) - np.pi
    idx_s = np.argsort(psi_sh)
    psi_plot = np.concatenate(([-np.pi], psi_sh[idx_s], [np.pi]))
    wrap = lambda res: np.concatenate(([res["gamma"][idx_s][-1]], res["gamma"][idx_s], [res["gamma"][idx_s][0]]))

    ax_c.axhline(0.0, color="#666666", ls=":", lw=1.0, zorder=1)
    ax_c.axvline(0.0, color="#cccccc", ls="-", lw=0.8, zorder=0)
    ax_c.plot(psi_plot, wrap(if_s), color="#D55E00", lw=2.2, label=rf"Short delay $\tau_d={d_s:.0f}\,$ms (anti-phase $\psi=\pm\pi$)")
    ax_c.plot(psi_plot, wrap(if_h), color="#0072B2", lw=2.2, label=rf"Half-period $\tau_d={d_h:.0f}\,$ms (in-phase $\psi=0$)")
    ax_c.plot([0.0], [0.0], "o", ms=7.2, mfc="white", mec="#D55E00", mew=1.8, zorder=6)
    ax_c.plot([-np.pi, np.pi], [0.0, 0.0], "o", ms=7.2, mfc="#D55E00", mec="#D55E00", zorder=6)
    ax_c.plot([0.0], [0.0], "o", ms=5.8, mfc="#0072B2", mec="#0072B2", zorder=7)
    ax_c.plot([-np.pi, np.pi], [0.0, 0.0], "o", ms=5.8, mfc="white", mec="#0072B2", mew=1.6, zorder=7)
    ax_c.set(xlim=(-np.pi, np.pi), ylim=(-0.072, 0.048),
             xticks=[-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi],
             xticklabels=[r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"],
             xlabel=r"Phase difference $\psi = \phi_2 - \phi_1$ (rad)", ylabel=r"Interaction $\Gamma(\psi; \tau_d)$ (rad/ms)")
    ax_c.set_title(r"(c) Delay-Dependent Phase Coupling $\Gamma(\psi; \tau_d)$", loc="left", fontweight="bold", fontsize=10.5)
    ax_c.legend(loc="upper left", fontsize=7.6, framealpha=0.95, edgecolor="#dddddd")
    ax_c.grid(alpha=0.24, lw=0.6)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    ax_ins_c = ax_c.inset_axes([0.56, 0.09, 0.41, 0.29])
    delays = delay_data["delays_ms"]
    slopes_add = delay_data["slopes_add"]
    ax_ins_c.axhline(0.0, color="#666666", ls=":", lw=0.8)
    ax_ins_c.axvline(0.5 * prc.period, color="#999999", ls="--", lw=0.9)
    ax_ins_c.plot(delays, slopes_add, color="#1B2A4A", lw=1.6)
    ax_ins_c.plot([d_s], [slopes_add[np.argmin(np.abs(delays - d_s))]], "o", ms=5.2, color="#D55E00", zorder=6)
    ax_ins_c.plot([d_h], [slopes_add[np.argmin(np.abs(delays - d_h))]], "o", ms=5.2, color="#0072B2", zorder=6)
    ax_ins_c.text(0.5 * prc.period + 0.8, 0.028, r"$T/2$", fontsize=6.9, color="#666666")
    ax_ins_c.set(xlim=(0.0, 35.0), ylim=(-0.055, 0.055))
    ax_ins_c.set_xlabel(r"$\tau_d$ (ms)", fontsize=7.2, labelpad=1)
    ax_ins_c.set_ylabel(r"$\Gamma'(0)$", fontsize=7.2, labelpad=1)
    ax_ins_c.tick_params(labelsize=6.6, length=2.0, pad=1.2)
    ax_ins_c.set_title("In-phase stability", fontsize=7.4, pad=2)
    ax_ins_c.grid(alpha=0.2, lw=0.5)
    ax_ins_c.patch.set_alpha(0.95)

    # (d) Direct 2-node delayed WilsonCowan verification
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.28)
    t_win_start = 2320.0
    m1 = dde_short["t"] >= t_win_start
    m2 = dde_half["t"] >= t_win_start

    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d1.plot(dde_short["t"][m1], dde_short["traj"][m1, 0, 0], color="#1B2A4A", lw=1.9, label=r"$E_1(t)$")
    ax_d1.plot(dde_short["t"][m1], dde_short["traj"][m1, 1, 0], color="#D55E00", lw=1.8, ls="--", label=r"$E_2(t)$")
    ax_d1.set(xlim=(t_win_start, 2500.0), ylim=(0.15, 0.78), ylabel="$E(t)$")
    ax_d1.set_title(rf"(d) 2-Node DDE: Short $\tau_d={d_s:.0f}\,$ms $\to$ Anti-Phase ($r={dde_short['corr']:+.3f}$)",
                    loc="left", fontweight="bold", fontsize=9.8)
    ax_d1.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.92, edgecolor="#dddddd")
    ax_d1.tick_params(labelbottom=False)
    ax_d1.grid(alpha=0.22, lw=0.6)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    ax_d2 = fig.add_subplot(gs_d[1], sharex=ax_d1)
    ax_d2.plot(dde_half["t"][m2], dde_half["traj"][m2, 0, 0], color="#1B2A4A", lw=1.9, label=r"$E_1(t)$")
    ax_d2.plot(dde_half["t"][m2], dde_half["traj"][m2, 1, 0], color="#009E73", lw=1.8, ls="--", label=r"$E_2(t)$")
    ax_d2.set(xlim=(t_win_start, 2500.0), ylim=(0.15, 0.78), xlabel="Simulation time $t$ (ms)", ylabel="$E(t)$")
    ax_d2.set_title(rf"Half-Period $\tau_d={d_h:.0f}\,$ms $\to$ Zero-Lag In-Phase ($r={dde_half['corr']:+.4f}$)",
                    loc="left", fontweight="bold", fontsize=9.8)
    ax_d2.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.92, edgecolor="#dddddd")
    ax_d2.grid(alpha=0.22, lw=0.6)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    fig.suptitle("Wilson–Cowan Adjoint Phase Response Curve (iPRC) & Delay-Induced Synchrony Switch",
                 fontsize=12.8, fontweight="bold", y=0.968)
    fig.savefig(fig_path, dpi=160)
    return fig


# ---------------------------------------------------------------------------
# Epileptor2D Codim-2 & Parameter Sweep Helpers & Figures
# ---------------------------------------------------------------------------


def make_epileptor2d(x0: float = 2.5, b: float = 3.0) -> models.Epileptor2D:
    """Instantiate configured Epileptor2D(modification=True, r=0.15, Iext=3.1)."""
    m = models.Epileptor2D(
        modification=np.array([True]),
        r=np.array([0.15]),
        Iext=np.array([3.1]),
        x0=np.array([float(x0)]),
        b=np.array([float(b)]),
    )
    m.configure()
    return m


def first_lyapunov_ep2d(u: np.ndarray, b_val: float, a: float = 1.0, d: float = 5.0, r: float = 0.15) -> float:
    """Exact 2D first Lyapunov coefficient l1 in the smooth ``x1 < 0`` regime."""
    x1 = float(u[0])
    if x1 >= 0.0:
        return np.nan
    s = 1.0 / (1.0 + np.exp(-10.0 * (x1 + 0.5)))
    s1 = 10.0 * s * (1.0 - s)
    s2 = 10.0 * (1.0 - 2.0 * s) * s1
    s3 = 10.0 * (-2.0 * s1 * s1 + (1.0 - 2.0 * s) * s2)
    a_mat = np.array([[-3.0 * a * x1 ** 2 - 2.0 * (d - b_val) * x1, -1.0], [r * 3.0 * s1, -r]], dtype=float)
    evals, evecs = np.linalg.eig(a_mat)
    if abs(evals[0].imag) < 1e-6:
        return np.nan
    om = abs(evals[0].imag)
    q = evecs[:, np.argmax(evals.imag)]
    q = q / np.linalg.norm(q)
    evalst, evecst = np.linalg.eig(a_mat.T)
    p = evecst[:, np.argmin(evalst.imag)]
    p = p / np.conj(np.vdot(p, q))
    d2f0, d3f0 = -6.0 * a * x1 - 2.0 * (d - b_val), -6.0 * a
    d2f1, d3f1 = r * 3.0 * s2, r * 3.0 * s3
    b_form = lambda v, w: np.array([d2f0 * v[0] * w[0], d2f1 * v[0] * w[0]], dtype=complex)
    c_form = lambda v, w, y: np.array([d3f0 * v[0] * w[0] * y[0], d3f1 * v[0] * w[0] * y[0]], dtype=complex)
    v1 = np.linalg.solve(a_mat, b_form(q, np.conj(q)))
    v2 = np.linalg.solve(2j * om * np.eye(2, dtype=complex) - a_mat, b_form(q, q))
    g21 = np.vdot(p, c_form(q, q, np.conj(q)) - 2.0 * b_form(q, v1) + b_form(np.conj(q), v2))
    return float(np.real(g21) / (2.0 * om))


def ep2d_hopf_determinants(hb2_branch: bif.BifurcationBranch) -> np.ndarray:
    """Compute ``det(J)`` along an Epileptor2D trace-zero branch (``> 0`` true Hopf vs ``< 0`` neutral saddle)."""
    dets = np.empty(len(hb2_branch), dtype=np.float64)
    for k in range(len(hb2_branch)):
        x1_k = float(hb2_branch.u[k, 0])
        b_k = float(hb2_branch.param2[k])
        s_k = 1.0 / (1.0 + np.exp(-10.0 * (x1_k + 0.5)))
        j00 = -3.0 * x1_k ** 2 - 2.0 * (5.0 - b_k) * x1_k
        j10 = 0.15 * 30.0 * s_k * (1.0 - s_k)
        dets[k] = -0.15 * j00 + j10
    return dets


def ep2d_neutral_saddle_curve(bt_point: bif.SpecialPoint) -> tuple[np.ndarray, np.ndarray]:
    """Return analytical neutral-saddle locus ``(x0_ns, b_ns)`` where ``Tr(J) = 0, det(J) < 0``."""
    x1_ns = np.linspace(-1.45, float(bt_point.state[0]), 250)
    b_ns = 5.0 + (3.0 * x1_ns ** 2 + 0.15) / (2.0 * x1_ns)
    z_ns = 4.1 - x1_ns ** 3 - (5.0 - b_ns) * x1_ns ** 2
    x0_ns = z_ns - 3.0 / (1.0 + np.exp(-10.0 * (x1_ns + 0.5)))
    mask = (b_ns >= 2.2) & (x0_ns >= 0.5) & (x0_ns <= 4.3)
    return x0_ns[mask], b_ns[mask]


def check_ep2d_subcritical_pocket(hb_mid_r: bif.SpecialPoint, x0_val: float = 3.5003, b_val: float = 3.42) -> tuple[float, float]:
    """Compare near-focus vs kicked trajectories inside the subcritical HB_R-LPC pocket."""
    def _rhs(_t, y):
        x1, z = y
        f1 = (x1 ** 2 + (5.0 - b_val) * x1) if x1 < 0.0 else (-0.6 * (z - 4.0) ** 2 + 5.0 * x1)
        return [4.1 - z - f1 * x1, 0.15 * (x0_val + 3.0 / (1.0 + np.exp(-(x1 + 0.5) / 0.1)) - z)]

    sol_near = solve_ivp(_rhs, [0.0, 600.0], hb_mid_r.state + np.array([0.005, 0.0]), rtol=1e-9, atol=1e-11)
    sol_far = solve_ivp(_rhs, [0.0, 600.0], hb_mid_r.state + np.array([0.6, -0.5]), rtol=1e-9, atol=1e-11)
    return float(np.ptp(sol_near.y[0, sol_near.t > 300.0])), float(np.ptp(sol_far.y[0, sol_far.t > 300.0]))


def plot_epileptor2d_1d_slices(
    br1, lc1, hb_30, lp1, lp2_30,
    br_mid, lc_mid, hb_mid_l, hb_mid_r, lpc_mid,
    br2, lc2, hb_355_l, hb_355_r,
) -> plt.Figure:
    """Plot 1D Epileptor2D bifurcation slices across b = 3.00, 3.42, and 3.55."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), sharey=True)
    for ax, br_s, lc_s, title_s in [
        (axes[0], br1, lc1, "b = 3.00 (Pre-BT: Subcritical HB + Folds + SNIC)"),
        (axes[1], br_mid, lc_mid, "b = 3.42 (BT < b < GH_R: Subcritical HB_R + LPC)"),
        (axes[2], br2, lc2, "b = 3.55 (Post-GH_R: Supercritical Bridge)"),
    ]:
        bif.plot_diagram([br_s, lc_s], observable="x1", ax=ax, legend=(ax is axes[0]), label_special_points=False, title=title_s)
        ax.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
        ax.set(xlim=(0.7, 4.1), ylim=(-2.2, 0.85), xlabel=r"$x_0$")
    axes[0].set_ylabel(r"$x_1$ (equilibrium / orbit extrema)")
    axes[0].annotate("HB", xy=(hb_30.param1, hb_30.state[0]), xytext=(0.82, -0.35),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
    axes[0].annotate("LP1", xy=(lp1.param1, lp1.state[0]), xytext=(3.35, -0.68),
                     arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=0.9), fontsize=8, fontweight="bold", color="#1f5aa6")
    axes[0].annotate("LP2 (SNIC)", xy=(lp2_30.param1, lp2_30.state[0]), xytext=(2.20, -1.72),
                     arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=0.9), fontsize=8, fontweight="bold", color="#1f5aa6")
    axes[1].annotate("HB_L", xy=(hb_mid_l.param1, hb_mid_l.state[0]), xytext=(0.80, -0.35),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
    axes[1].annotate("HB_R", xy=(hb_mid_r.param1, hb_mid_r.state[0]), xytext=(3.68, -0.78),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
    axes[2].annotate("HB_L", xy=(hb_355_l.param1, hb_355_l.state[0]), xytext=(0.80, -0.35),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
    axes[2].annotate("HB_R", xy=(hb_355_r.param1, hb_355_r.state[0]), xytext=(3.72, -0.72),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")

    ax_ins = axes[1].inset_axes([0.52, 0.54, 0.44, 0.40])
    ax_ins.plot(br_mid.param1, br_mid.u[:, 0], color="#7f8c8d", ls="--", lw=1.3)
    st_u = ~lc_mid.stable
    ax_ins.plot(lc_mid.param1[st_u], lc_mid.u[st_u, 0], color="#d35400", ls="--", lw=1.6)
    ax_ins.plot(lc_mid.param1[st_u], lc_mid.u_min[st_u, 0], color="#d35400", ls="--", lw=1.6)
    ax_ins.plot(lc_mid.param1[lc_mid.stable], lc_mid.u[lc_mid.stable, 0], color="#1e8449", lw=1.6)
    ax_ins.plot(lc_mid.param1[lc_mid.stable], lc_mid.u_min[lc_mid.stable, 0], color="#1e8449", lw=1.6)
    ax_ins.scatter([hb_mid_r.param1], [hb_mid_r.state[0]], marker="s", color="#c0392b", s=28, zorder=6)
    ax_ins.scatter([lpc_mid.param1], [lpc_mid.state[0]], marker="^", color="#1e8449", s=32, zorder=6)
    ax_ins.set(xlim=(3.4998, 3.5007), ylim=(-1.26, -0.72), xticks=[3.5000, 3.5005])
    ax_ins.set_xticklabels(["3.5000", "3.5005"])
    ax_ins.tick_params(labelsize=7)
    ax_ins.set_title("Subcritical HB_R / LPC", fontsize=7.5)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.14, wspace=0.08)
    return fig


def plot_epileptor2d_codim2_map(c2: dict[str, Any], x0_switch: float) -> plt.Figure:
    """Plot standalone 2D codimension-2 Epileptor2D map with BT/CP/GH zoom inset."""
    lp2, hb2_l, hb2_r = c2["lp2"], c2["hb2_l"], c2["hb2_r"]
    cp, bt_lp, gh_l, gh_r, hb_fold = c2["cp"], c2["bt_lp"], c2["gh_l"], c2["gh_r"], c2["hb_fold"]
    x0_ns, b_ns = c2["x0_ns"], c2["b_ns"]
    sub_l = hb2_l.param2 < gh_l.param2
    sub_r = hb2_r.param2 < gh_r.param2

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=2.2, label="LP2 (saddle-node)")
    ax.plot(x0_ns, b_ns, color="#7f8c8d", ls=":", lw=1.6, label="Neutral saddle (Tr J = 0, det J < 0)")
    ax.plot(hb2_l.param1[sub_l], hb2_l.param2[sub_l], color="#c0392b", ls="--", lw=2.1, label="HB2 (subcritical, l1 > 0)")
    ax.plot(hb2_l.param1[~sub_l], hb2_l.param2[~sub_l], color="#c0392b", ls="-", lw=2.1, label="HB2 (supercritical, l1 < 0)")
    ax.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=2.1)
    ax.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=2.1)
    ax.axvline(x0_switch, color="#95a5a6", ls="-.", lw=1.1, alpha=0.8, label=rf"Switch $x_1^* = 0$ ($x_0 \approx {x0_switch:.3f}$)")
    ax.scatter([cp.param1], [cp.param2], marker="^", s=70, fc="white", ec="#1f5aa6", lw=1.8, zorder=7, label="CP")
    ax.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=64, fc="white", ec="#8e44ad", lw=1.8, zorder=7, label="BT")
    ax.scatter([gh_l.param1, gh_r.param1], [gh_l.param2, gh_r.param2], marker="D", s=58, fc="white", ec="#d35400", lw=1.8, zorder=7, label="GH (Bautin)")
    ax.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=52, fc="white", ec="#c0392b", lw=1.6, zorder=7, label=r"HB2 fold ($x_{0,\max}$)")
    ax.annotate("GH_L", xy=(gh_l.param1, gh_l.param2), xytext=(gh_l.param1 + 0.14, gh_l.param2 - 0.14),
                arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.0), fontsize=8.5, fontweight="bold", color="#d35400")
    ax.axhline(3.0, color="#2a9d8f", ls="--", lw=1.0, alpha=0.7)
    ax.axhline(3.55, color="#e76f51", ls="--", lw=1.0, alpha=0.7)
    ax.text(1.75, 2.91, "Slice 1: b = 3.00", fontsize=8, color="#2a9d8f", fontweight="bold")
    ax.text(3.05, 3.58, "Slice 2: b = 3.55", fontsize=8, color="#e76f51", fontweight="bold")
    ax.set(xlim=(0.55, 4.15), ylim=(2.2, 4.2), xlabel=r"$x_0$", ylabel=r"$b$")
    ax.set_title("Epileptor2D Codimension-2 Diagram in $(x_0, b)$", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, edgecolor="#dddddd")
    ax.grid(alpha=0.25)

    ax_z = ax.inset_axes([0.21, 0.53, 0.37, 0.42])
    ax_z.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=2.0)
    ax_z.plot(x0_ns, b_ns, color="#7f8c8d", ls=":", lw=1.5)
    ax_z.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=2.0)
    ax_z.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=2.0)
    ax_z.scatter([cp.param1], [cp.param2], marker="^", s=55, fc="white", ec="#1f5aa6", lw=1.6, zorder=7)
    ax_z.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=50, fc="white", ec="#8e44ad", lw=1.6, zorder=7)
    ax_z.scatter([gh_r.param1], [gh_r.param2], marker="D", s=48, fc="white", ec="#d35400", lw=1.6, zorder=7)
    ax_z.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=44, fc="white", ec="#c0392b", lw=1.5, zorder=7)
    for lbl_z, pt_z, xy_t, col_z in [
        ("BT", bt_lp, (3.400, 3.395), "#8e44ad"),
        ("CP", cp, (3.525, 3.382), "#1f5aa6"),
        ("GH_R", gh_r, (3.442, 3.495), "#d35400"),
        ("HB2 fold", hb_fold, (3.505, 3.662), "#c0392b"),
    ]:
        ax_z.annotate(lbl_z, xy=(pt_z.param1, pt_z.param2), xytext=xy_t,
                      arrowprops=dict(arrowstyle="->", color=col_z, lw=0.9), fontsize=7.5, fontweight="bold", color=col_z)
    ax_z.set(xlim=(3.38, 3.68), ylim=(3.33, 3.71))
    ax_z.tick_params(labelsize=7)
    ax_z.grid(alpha=0.2)
    mark_inset(ax, ax_z, loc1=1, loc2=4, fc="none", ec="#888888", lw=0.8, ls="--")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.91, bottom=0.12)
    return fig


def plot_epileptor2d_sweep_features(
    x0_g: np.ndarray,
    b_g: np.ndarray,
    std_grid: np.ndarray,
    mean_grid: np.ndarray,
    c2: dict[str, Any],
) -> plt.Figure:
    """Plot 2D sweep feature heatmaps ``std(x1)`` and ``mean(x1)`` overlaid with codim-2 curves."""
    fig, (ax_std, ax_mean) = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True)
    for ax, data_g, cmap_name, cbar_lbl, title_txt in [
        (ax_std, std_grid, "magma", r"$\mathrm{std}(x_1)$", "Sweep Feature: std(x1)"),
        (ax_mean, mean_grid, "coolwarm", r"$\mathrm{mean}(x_1)$", "Sweep Feature: mean(x1)"),
    ]:
        pcm = ax.pcolormesh(x0_g, b_g, data_g, shading="auto", cmap=cmap_name)
        fig.colorbar(pcm, ax=ax, label=cbar_lbl)
        for br_c, col_c in [(c2["lp2"], "#00e5ff"), (c2["hb2_l"], "#ffeb3b"), (c2["hb2_r"], "#ffeb3b")]:
            ax.plot(br_c.param1, br_c.param2, color="white", lw=2.3)
            ax.plot(br_c.param1, br_c.param2, color=col_c, lw=1.4)
        ax.set(xlim=(0.7, 4.0), ylim=(2.4, 4.0), xlabel=r"$x_0$")
        ax.set_title(title_txt, fontweight="bold")
    ax_std.set_ylabel(r"$b$")
    fig.tight_layout()
    return fig


def plot_epileptor2d_overview(
    s1: dict[str, Any],
    s2: dict[str, Any],
    c2: dict[str, Any],
    sw: dict[str, Any],
    fig_path: pathlib.Path,
) -> plt.Figure:
    """Render and save the 2x2 Epileptor2D codim-2 & parameter sweep summary figure."""
    fig = plt.figure(figsize=(14.6, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.22)

    ax_a = fig.add_subplot(gs[0, 0])
    bif.plot_diagram([s1["br"], s1["lc"]], observable="x1", ax=ax_a, legend=True, label_special_points=False,
                     title="(a) 1D Slice at b = 3.00 (Pre-BT: Fold + SNIC)")
    ax_a.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
    ax_a.annotate("HB / LPC", xy=(s1["hb"].param1, s1["hb"].state[0]), xytext=(0.76, -0.45),
                  arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=8, fontweight="bold", color="#c0392b")
    ax_a.annotate("LP1", xy=(s1["lp1"].param1, s1["lp1"].state[0]), xytext=(3.38, -0.68),
                  arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.0), fontsize=8, fontweight="bold", color="#1f5aa6")
    ax_a.annotate("LP2 / SNIC\n(T -> inf)", xy=(s1["lp2"].param1, s1["lp2"].state[0]), xytext=(2.05, -1.78),
                  arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2), fontsize=8.3, fontweight="bold", color="#1e8449")
    ax_a.set(xlim=(0.7, 4.1), ylim=(-2.2, 0.85), xlabel=r"$x_0$", ylabel=r"$x_1$")

    ax_b = fig.add_subplot(gs[0, 1])
    bif.plot_diagram([s2["br"], s2["lc"]], observable="x1", ax=ax_b, legend=False, label_special_points=False,
                     title="(b) 1D Slice at b = 3.55 (Post-GH_R: Supercritical Bridge)")
    ax_b.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
    ax_b.annotate("HB_L", xy=(s2["hb_l"].param1, s2["hb_l"].state[0]), xytext=(0.78, -0.42),
                  arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=8, fontweight="bold", color="#c0392b")
    ax_b.annotate("HB_R", xy=(s2["hb_r"].param1, s2["hb_r"].state[0]), xytext=(3.72, -0.68),
                  arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=8, fontweight="bold", color="#c0392b")
    ax_b.text(2.38, -1.92, "Monotone EP (no LP folds)\nUnbroken stable LC: T in [12.0, 37.0]",
              ha="center", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#f7f9f9", ec="#cccccc"))
    ax_b.set(xlim=(0.7, 4.1), ylim=(-2.2, 0.85), xlabel=r"$x_0$", ylabel=r"$x_1$")

    ax_c = fig.add_subplot(gs[1, 0])
    lp2, hb2_l, hb2_r = c2["lp2"], c2["hb2_l"], c2["hb2_r"]
    cp, bt_lp, gh_l, gh_r, hb_fold = c2["cp"], c2["bt_lp"], c2["gh_l"], c2["gh_r"], c2["hb_fold"]
    sub_l, sub_r = hb2_l.param2 < gh_l.param2, hb2_r.param2 < gh_r.param2
    ax_c.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=2.2, label="LP2 (fold)")
    ax_c.plot(c2["x0_ns"], c2["b_ns"], color="#7f8c8d", ls=":", lw=1.5, label="Neutral saddle")
    ax_c.plot(hb2_l.param1[sub_l], hb2_l.param2[sub_l], color="#c0392b", ls="--", lw=2.1, label="HB2 (subcrit.)")
    ax_c.plot(hb2_l.param1[~sub_l], hb2_l.param2[~sub_l], color="#c0392b", ls="-", lw=2.1, label="HB2 (supercrit.)")
    ax_c.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=2.1)
    ax_c.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=2.1)
    ax_c.scatter([cp.param1], [cp.param2], marker="^", s=66, fc="white", ec="#1f5aa6", lw=1.8, zorder=7, label="CP")
    ax_c.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=60, fc="white", ec="#8e44ad", lw=1.8, zorder=7, label="BT")
    ax_c.scatter([gh_l.param1, gh_r.param1], [gh_l.param2, gh_r.param2], marker="D", s=54, fc="white", ec="#d35400", lw=1.8, zorder=7, label="GH")
    ax_c.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=48, fc="white", ec="#c0392b", lw=1.6, zorder=7, label="HB2 fold")
    ax_c.axhline(3.0, color="#2a9d8f", ls="--", lw=1.0, alpha=0.75)
    ax_c.axhline(3.55, color="#e76f51", ls="--", lw=1.0, alpha=0.75)
    ax_c.text(2.05, 3.03, "b = 3.00", fontsize=8, color="#2a9d8f", fontweight="bold")
    ax_c.text(3.02, 3.58, "b = 3.55", fontsize=8, color="#e76f51", fontweight="bold")
    ax_c.text(2.00, 2.74, "Limit-cycle\noscillation", fontsize=9, color="#333333", ha="center", fontweight="bold")
    ax_c.annotate("GH_L", xy=(gh_l.param1, gh_l.param2), xytext=(gh_l.param1 + 0.15, gh_l.param2 - 0.14),
                  arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.0), fontsize=8, fontweight="bold", color="#d35400")
    ax_c.set(xlim=(0.7, 4.0), ylim=(2.4, 4.0), xlabel=r"$x_0$", ylabel=r"$b$")
    ax_c.set_title("(c) Codimension-2 Map in $(x_0, b)$", fontweight="bold")
    ax_c.legend(loc="lower right", fontsize=7.0, ncol=1, frameon=True, edgecolor="#dddddd")
    ax_c.grid(alpha=0.25)

    ax_ci = ax_c.inset_axes([0.19, 0.54, 0.38, 0.42])
    ax_ci.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=1.9)
    ax_ci.plot(c2["x0_ns"], c2["b_ns"], color="#7f8c8d", ls=":", lw=1.4)
    ax_ci.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=1.9)
    ax_ci.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=1.9)
    ax_ci.scatter([cp.param1], [cp.param2], marker="^", s=52, fc="white", ec="#1f5aa6", lw=1.5, zorder=7)
    ax_ci.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=48, fc="white", ec="#8e44ad", lw=1.5, zorder=7)
    ax_ci.scatter([gh_r.param1], [gh_r.param2], marker="D", s=44, fc="white", ec="#d35400", lw=1.5, zorder=7)
    ax_ci.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=40, fc="white", ec="#c0392b", lw=1.4, zorder=7)
    for lbl_z, pt_z, xy_t, col_z in [
        ("BT", bt_lp, (3.398, 3.395), "#8e44ad"),
        ("CP", cp, (3.525, 3.382), "#1f5aa6"),
        ("GH_R", gh_r, (3.440, 3.495), "#d35400"),
        ("HB2 fold", hb_fold, (3.498, 3.660), "#c0392b"),
    ]:
        ax_ci.annotate(lbl_z, xy=(pt_z.param1, pt_z.param2), xytext=xy_t,
                       arrowprops=dict(arrowstyle="->", color=col_z, lw=0.9), fontsize=7.4, fontweight="bold", color=col_z)
    ax_ci.set(xlim=(3.38, 3.68), ylim=(3.33, 3.71))
    ax_ci.tick_params(labelsize=6.8)
    ax_ci.grid(alpha=0.2)
    mark_inset(ax_c, ax_ci, loc1=1, loc2=4, fc="none", ec="#888888", lw=0.8, ls="--")

    ax_d = fig.add_subplot(gs[1, 1])
    pcm_d = ax_d.pcolormesh(sw["x0_g"], sw["b_g"], sw["ptp_dep"], shading="auto", cmap="viridis")
    fig.colorbar(pcm_d, ax=ax_d, label=r"Steady-state $\operatorname{ptp}(x_1)$")
    for br_c, c_line, lbl_c in [(lp2, "#00e5ff", "LP2 (fold)"), (hb2_l, "#ff4d6d", "HB2 (Hopf)"), (hb2_r, "#ff4d6d", None)]:
        ax_d.plot(br_c.param1, br_c.param2, color="white", lw=2.6, alpha=0.95)
        ax_d.plot(br_c.param1, br_c.param2, color=c_line, lw=1.6, label=lbl_c)
    ax_d.scatter([cp.param1], [cp.param2], marker="^", s=62, fc="white", ec="#1f5aa6", lw=1.6, zorder=8, label="CP")
    ax_d.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=56, fc="white", ec="#8e44ad", lw=1.6, zorder=8, label="BT")
    ax_d.scatter([gh_l.param1, gh_r.param1], [gh_l.param2, gh_r.param2], marker="D", s=52, fc="white", ec="#d35400", lw=1.6, zorder=8, label="GH")
    ax_d.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=46, fc="white", ec="#c0392b", lw=1.5, zorder=8, label="HB2 fold")
    ax_d.legend(loc="lower right", fontsize=7.0, ncol=1, frameon=True, edgecolor="#dddddd")
    ax_d.set(xlim=(0.7, 4.0), ylim=(2.4, 4.0), xlabel=r"$x_0$", ylabel=r"$b$")
    ax_d.set_title("(d) 32x32 Parameter Sweep + Codim-2 Overlay", fontweight="bold")
    fig.suptitle("Epileptor2D Codimension-2 Bifurcations (CP, BT, GH) & Parameter Sweep in (x0, b)",
                 fontsize=13.5, fontweight="bold", y=0.97)
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Larter-Breakspear 3D Bursting & Poincare Map Helpers & Figures
# ---------------------------------------------------------------------------


def make_larter_breakspear(d_v: float = 0.45, i_ext: float = 0.3, **extra) -> models.LarterBreakspear:
    """Instantiate an uncoupled (``C=0.0``) single-column LarterBreakspear model."""
    kw = dict(d_V=np.array([float(d_v)]), Iext=np.array([float(i_ext)]), C=np.array([0.0]))
    for k, v in extra.items():
        kw[k] = np.array([float(v)])
    m = models.LarterBreakspear(**kw)
    m.configure()
    return m


def integrate_larter_breakspear_poincare(
    d_v: float,
    *,
    t_end: float = 2500.0,
    t_burn: float = 1500.0,
    y0: tuple[float, float, float] = (-0.18, 0.23, 0.115),
    w0: float = 0.235,
) -> dict[str, np.ndarray]:
    """Integrate uncoupled LarterBreakspear and record crossings of ``{W = w0, dW/dt < 0}``."""
    m = make_larter_breakspear(d_v=d_v)

    def _event(_t, y):
        return y[1] - w0

    _event.terminal = False
    _event.direction = -1.0
    sol = integrate_single_node(m, y0, (0.0, t_end), max_step=0.5, rtol=1e-7, atol=1e-9, events=_event)
    te, ye = sol.t_events[0], sol.y_events[0]
    mask_t, mask_e = sol.t >= t_burn, te >= t_burn
    return {"t": sol.t[mask_t], "y": sol.y[:, mask_t], "t_cross": te[mask_e], "y_cross": ye[mask_e]}


if _HAS_NUMBA:

    @numba.njit
    def _sweep_lb_numba(d_vs, params, dt=0.05, n_burn=20000, n_rec=22000, w0=0.235):
        (g_ca, g_k, g_l, phi, g_na, t_k, t_ca, t_na, v_ca, v_k, v_l, v_na,
         d_k, tau_k, d_na, d_ca, aei, aie, b, ane, ani, aee, i_ext,
         r_nmda, v_t, z_t, d_z, qv_max, qz_max, t_scale) = params
        n_dv = len(d_vs)
        max_hits = 350
        cross_v = np.full((n_dv, max_hits), np.nan)
        n_hits = np.zeros(n_dv, dtype=np.int64)
        for idx in range(n_dv):
            dv_p = d_vs[idx]
            v, w, z = -0.18, 0.23, 0.115
            for step in range(n_burn + n_rec):
                vp, wp = v, w
                mca = 0.5 * (1.0 + np.tanh((v - t_ca) / d_ca))
                mna = 0.5 * (1.0 + np.tanh((v - t_na) / d_na))
                mk = 0.5 * (1.0 + np.tanh((v - t_k) / d_k))
                qv = 0.5 * qv_max * (1.0 + np.tanh((v - v_t) / dv_p))
                qz = 0.5 * qz_max * (1.0 + np.tanh((z - z_t) / d_z))
                k1v = t_scale * (-(g_ca + r_nmda * aee * qv) * mca * (v - v_ca) - g_k * w * (v - v_k) - g_l * (v - v_l) - (g_na * mna + aee * qv) * (v - v_na) - aie * z * qz + ane * i_ext)
                k1w = t_scale * phi * (mk - w) / tau_k
                k1z = t_scale * b * (ani * i_ext + aei * v * qv)
                v2, w2, z2 = v + 0.5 * dt * k1v, w + 0.5 * dt * k1w, z + 0.5 * dt * k1z
                mca = 0.5 * (1.0 + np.tanh((v2 - t_ca) / d_ca))
                mna = 0.5 * (1.0 + np.tanh((v2 - t_na) / d_na))
                mk = 0.5 * (1.0 + np.tanh((v2 - t_k) / d_k))
                qv = 0.5 * qv_max * (1.0 + np.tanh((v2 - v_t) / dv_p))
                qz = 0.5 * qz_max * (1.0 + np.tanh((z2 - z_t) / d_z))
                k2v = t_scale * (-(g_ca + r_nmda * aee * qv) * mca * (v2 - v_ca) - g_k * w2 * (v2 - v_k) - g_l * (v2 - v_l) - (g_na * mna + aee * qv) * (v2 - v_na) - aie * z2 * qz + ane * i_ext)
                k2w = t_scale * phi * (mk - w2) / tau_k
                k2z = t_scale * b * (ani * i_ext + aei * v2 * qv)
                v3, w3, z3 = v + 0.5 * dt * k2v, w + 0.5 * dt * k2w, z + 0.5 * dt * k2z
                mca = 0.5 * (1.0 + np.tanh((v3 - t_ca) / d_ca))
                mna = 0.5 * (1.0 + np.tanh((v3 - t_na) / d_na))
                mk = 0.5 * (1.0 + np.tanh((v3 - t_k) / d_k))
                qv = 0.5 * qv_max * (1.0 + np.tanh((v3 - v_t) / dv_p))
                qz = 0.5 * qz_max * (1.0 + np.tanh((z3 - z_t) / d_z))
                k3v = t_scale * (-(g_ca + r_nmda * aee * qv) * mca * (v3 - v_ca) - g_k * w3 * (v3 - v_k) - g_l * (v3 - v_l) - (g_na * mna + aee * qv) * (v3 - v_na) - aie * z3 * qz + ane * i_ext)
                k3w = t_scale * phi * (mk - w3) / tau_k
                k3z = t_scale * b * (ani * i_ext + aei * v3 * qv)
                v4, w4, z4 = v + dt * k3v, w + dt * k3w, z + dt * k3z
                mca = 0.5 * (1.0 + np.tanh((v4 - t_ca) / d_ca))
                mna = 0.5 * (1.0 + np.tanh((v4 - t_na) / d_na))
                mk = 0.5 * (1.0 + np.tanh((v4 - t_k) / d_k))
                qv = 0.5 * qv_max * (1.0 + np.tanh((v4 - v_t) / dv_p))
                qz = 0.5 * qz_max * (1.0 + np.tanh((z4 - z_t) / d_z))
                k4v = t_scale * (-(g_ca + r_nmda * aee * qv) * mca * (v4 - v_ca) - g_k * w4 * (v4 - v_k) - g_l * (v4 - v_l) - (g_na * mna + aee * qv) * (v4 - v_na) - aie * z4 * qz + ane * i_ext)
                k4w = t_scale * phi * (mk - w4) / tau_k
                k4z = t_scale * b * (ani * i_ext + aei * v4 * qv)
                v += (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
                w += (dt / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)
                z += (dt / 6.0) * (k1z + 2 * k2z + 2 * k3z + k4z)
                if step >= n_burn and wp >= w0 and w < w0:
                    frac = (w0 - wp) / (w - wp)
                    h = n_hits[idx]
                    if h < max_hits:
                        cross_v[idx, h] = vp + frac * (v - vp)
                        n_hits[idx] = h + 1
        return n_hits, cross_v


def sweep_larter_breakspear_poincare(d_vs: np.ndarray, *, w0: float = 0.235) -> tuple[np.ndarray, np.ndarray]:
    """Run vectorized RK4 sweep across *d_vs* and collect oriented Poincare crossings."""
    m = make_larter_breakspear(d_v=0.55)
    keys = (
        "gCa", "gK", "gL", "phi", "gNa", "TK", "TCa", "TNa", "VCa", "VK", "VL", "VNa",
        "d_K", "tau_K", "d_Na", "d_Ca", "aei", "aie", "b", "ane", "ani", "aee", "Iext",
        "rNMDA", "VT", "ZT", "d_Z", "QV_max", "QZ_max", "t_scale",
    )
    params = tuple(float(np.asarray(getattr(m, k)).ravel()[0]) for k in keys)
    if _HAS_NUMBA:
        n_hits, cross_v = _sweep_lb_numba(d_vs, params, w0=w0)
        dv_pts, v_pts = [], []
        for idx, dv in enumerate(d_vs):
            nh = int(n_hits[idx])
            if nh > 0:
                dv_pts.append(np.full(nh, dv))
                v_pts.append(cross_v[idx, :nh])
        return np.concatenate(dv_pts), np.concatenate(v_pts)

    (g_ca, g_k, g_l, phi, g_na, t_k, t_ca, t_na, v_ca, v_k, v_l, v_na,
     d_k, tau_k, d_na, d_ca, aei, aie, b, ane, ani, aee, i_ext,
     r_nmda, v_t, z_t, d_z, qv_max, qz_max, t_scale) = params

    def f_vec(v, w, z):
        m_ca = 0.5 * (1.0 + np.tanh((v - t_ca) / d_ca))
        m_na = 0.5 * (1.0 + np.tanh((v - t_na) / d_na))
        m_k = 0.5 * (1.0 + np.tanh((v - t_k) / d_k))
        qv = 0.5 * qv_max * (1.0 + np.tanh((v - v_t) / d_vs))
        qz = 0.5 * qz_max * (1.0 + np.tanh((z - z_t) / d_z))
        dv = t_scale * (-(g_ca + r_nmda * aee * qv) * m_ca * (v - v_ca) - g_k * w * (v - v_k) - g_l * (v - v_l) - (g_na * m_na + aee * qv) * (v - v_na) - aie * z * qz + ane * i_ext)
        dw = t_scale * phi * (m_k - w) / tau_k
        dz = t_scale * b * (ani * i_ext + aei * v * qv)
        return dv, dw, dz

    dt, n_burn, n_rec = 0.06, 20000, 30000
    v = np.full(len(d_vs), -0.18)
    w = np.full(len(d_vs), 0.23)
    z = np.full(len(d_vs), 0.115)
    dv_pts, v_pts = [], []
    for step in range(n_burn + n_rec):
        vp, wp = v, w
        k1v, k1w, k1z = f_vec(v, w, z)
        k2v, k2w, k2z = f_vec(v + 0.5 * dt * k1v, w + 0.5 * dt * k1w, z + 0.5 * dt * k1z)
        k3v, k3w, k3z = f_vec(v + 0.5 * dt * k2v, w + 0.5 * dt * k2w, z + 0.5 * dt * k2z)
        k4v, k4w, k4z = f_vec(v + dt * k3v, w + dt * k3w, z + dt * k3z)
        v = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        w = w + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        z = z + (dt / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        if step >= n_burn:
            hit = np.where((wp >= w0) & (w < w0))[0]
            if hit.size:
                frac = (w0 - wp[hit]) / (w[hit] - wp[hit])
                dv_pts.append(d_vs[hit])
                v_pts.append(vp[hit] + frac * (v[hit] - vp[hit]))
    return np.concatenate(dv_pts), np.concatenate(v_pts)


def _draw_lb_cascade_panel(ax: plt.Axes, br_eq, lc1, lc2, lc4, sps: dict[str, bif.SpecialPoint]) -> None:
    mask_dom = (br_eq.param1 >= 0.38) & (br_eq.param1 <= 0.72) & (br_eq.u[:, 0] > -0.65)
    for st, ls, lbl in [(True, "-", "Stable eq"), (False, "--", "Unstable eq")]:
        idx = np.where(mask_dom & (br_eq.stable == st))[0]
        if idx.size:
            chunks = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            for ci, ch in enumerate(chunks):
                ax.plot(br_eq.param1[ch], br_eq.u[ch, 0], color="#222222", ls=ls, lw=1.8, label=(lbl if ci == 0 else None))
    st1 = lc1.stable
    tr_cut = int(np.where(~st1)[0][0]) if np.any(~st1) else len(lc1)
    ax.plot(lc1.param1[:tr_cut], lc1.u[:tr_cut, 0], color="#0072B2", lw=2.1, label="Stable 1T (lc1)")
    ax.plot(lc1.param1[:tr_cut], lc1.u_min[:tr_cut, 0], color="#0072B2", lw=2.1)
    ax.plot(lc1.param1[tr_cut - 1 :], lc1.u[tr_cut - 1 :, 0], color="#0072B2", lw=1.5, ls="--", alpha=0.85, label="Unstable 1T (lc1)")
    ax.plot(lc1.param1[tr_cut - 1 :], lc1.u_min[tr_cut - 1 :, 0], color="#0072B2", lw=1.5, ls="--", alpha=0.85)
    ax.plot(lc2.param1, lc2.u[:, 0], color="#D55E00", lw=1.5, ls=":", label="2T (lc2)")
    ax.plot(lc2.param1, lc2.u_min[:, 0], color="#D55E00", lw=1.5, ls=":")
    ax.plot(lc4.param1, lc4.u[:, 0], color="#CC79A7", lw=1.4, ls="-.", label="4T (lc4)")
    ax.plot(lc4.param1, lc4.u_min[:, 0], color="#CC79A7", lw=1.4, ls="-.")
    for lbl, sp, col, mk, offset in [
        ("LP", sps["LP"], "#1f5aa6", "o", (12, -4)),
        ("HB", sps["HB"], "#c0392b", "s", (-46, 14)),
        ("TR", sps["TR"], "#009E73", "*", (-42, 13)),
        ("PD1", sps["PD1"], "#D55E00", "P", (-36, 14)),
    ]:
        ax.scatter([sp.param1], [sp.state[0]], color=col, marker=mk, s=78 if mk == "*" else 52, edgecolor="white", lw=0.7, zorder=7)
        ax.annotate(f"{lbl} ({sp.param1:.4f})", xy=(sp.param1, sp.state[0]), xytext=offset, textcoords="offset points",
                    fontsize=7.7, fontweight="bold", color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7))
    ax.set(xlim=(0.385, 0.71), ylim=(-0.56, 0.06), xlabel=r"Excitatory threshold spread $\delta_V$", ylabel=r"Membrane potential $V$")
    ax.set_title("(a) AUTO2000 Equilibria & Period-Doubling Cascade", fontweight="bold", loc="left")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, edgecolor="#dddddd")
    ax.grid(alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax_ins = ax.inset_axes([0.53, 0.05, 0.44, 0.28])
    ax_ins.plot(lc1.param1, lc1.u[:, 0], color="#0072B2", lw=1.5, ls="--")
    ax_ins.plot(lc2.param1, lc2.u[:, 0], color="#D55E00", lw=1.8, ls=":")
    ax_ins.plot(lc4.param1, lc4.u[:, 0], color="#CC79A7", lw=1.6, ls="-.")
    for lbl, sp, col, txt_xy in [
        ("PD1", sps["PD1"], "#D55E00", (0.5710, -0.084)),
        ("PD2", sps["PD2"], "#CC79A7", (0.5742, -0.073)),
        ("PD3", sps["PD3"], "#882255", (0.5794, -0.098)),
    ]:
        ax_ins.scatter([sp.param1], [sp.state[0]], color=col, marker="P", s=42, zorder=7)
        ax_ins.annotate(f"{lbl} ({sp.param1:.4f})", xy=(sp.param1, sp.state[0]), xytext=txt_xy, fontsize=6.6, fontweight="bold",
                        color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.65))
    ax_ins.set(xlim=(0.5705, 0.5845), ylim=(-0.106, -0.065), xticks=[0.572, 0.578, 0.583], yticks=[-0.10, -0.08])
    ax_ins.set_title("PD cascade zoom", fontsize=7.4, pad=2)
    ax_ins.tick_params(labelsize=6.5)
    ax_ins.grid(alpha=0.22)


def plot_larter_breakspear_floquet_and_period(
    lc1: bif.BifurcationBranch,
    lc2: bif.BifurcationBranch,
    lc4: bif.BifurcationBranch,
    sps: dict[str, bif.SpecialPoint],
) -> plt.Figure:
    """Plot complex-plane Floquet multipliers and 1T -> 2T -> 4T orbit periods."""
    fig, (ax_uc, ax_per) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    plot_floquet_unit_circle(fig, ax_uc, lc1, param_max=0.585, param_label=r"$\delta_V$",
                             tr_point=sps["TR"], pd_point=sps["PD1"])
    ax_per.plot(lc1.param1, lc1.period, color="#0072B2", lw=2.0, label="1T branch (lc1)")
    ax_per.plot(lc2.param1, lc2.period, color="#D55E00", lw=2.0, label="2T branch (lc2)")
    ax_per.plot(lc4.param1, lc4.period, color="#CC79A7", lw=2.0, label="4T branch (lc4)")
    for lbl, col, mk, dx, dy in [
        ("TR", "#009E73", "*", 0.003, 2.0),
        ("PD1", "#D55E00", "P", -0.008, 2.0),
        ("PD2", "#CC79A7", "P", 0.003, -4.0),
        ("PD3", "#882255", "P", 0.003, 2.0),
    ]:
        sp = sps[lbl]
        ax_per.scatter([sp.param1], [sp.period], color=col, marker=mk, s=75, edgecolor="#111111", lw=0.7, zorder=6)
        ax_per.annotate(f"{lbl}\n({sp.param1:.4f})", xy=(sp.param1, sp.period), xytext=(sp.param1 + dx, sp.period + dy),
                        fontsize=8, fontweight="bold", color=col)
    ax_per.set(xlim=(0.505, 0.64), ylim=(5.0, 52.0), xlabel=r"$\delta_V$", ylabel=r"Orbit Period $T$")
    ax_per.set_title("Period Doubling 1T -> 2T -> 4T (10.65 -> 21.43 -> 42.92)", fontweight="bold")
    ax_per.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="#dddddd")
    ax_per.grid(alpha=0.22)
    ax_per.spines["top"].set_visible(False)
    ax_per.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_larter_breakspear_iext_scan(
    br_iext: bif.BifurcationBranch,
    lc_iext: bif.BifurcationBranch,
    hb_iext: bif.SpecialPoint,
) -> plt.Figure:
    """Plot secondary LarterBreakspear bifurcation continuation over ``Iext`` at ``d_V = 0.65``."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for st, ls in [(True, "-"), (False, "--")]:
        mask = (br_iext.stable == st) & (br_iext.param1 >= -0.05) & (br_iext.param1 <= 0.50) & (br_iext.u[:, 0] > -1.2)
        idx_seg = np.where(mask)[0]
        if idx_seg.size:
            for ci, chunk in enumerate(np.split(idx_seg, np.where(np.diff(idx_seg) > 1)[0] + 1)):
                lbl = "Stable eq" if (st and ci == 0) else ("Unstable eq" if (not st and ci == 0) else None)
                ax.plot(br_iext.param1[chunk], br_iext.u[chunk, 0], color="#222222", ls=ls, lw=1.8, label=lbl)
    ax.plot(lc_iext.param1, lc_iext.u[:, 0], color="#0072B2", lw=1.7, ls="--", label=r"LC $V_{\max}, V_{\min}$")
    ax.plot(lc_iext.param1, lc_iext.u_min[:, 0], color="#0072B2", lw=1.7, ls="--")
    for sp in br_iext.special_points("LP") + [hb_iext]:
        col = "#1f5aa6" if sp.kind == "LP" else "#c0392b"
        ax.scatter([sp.param1], [sp.state[0]], color=col, marker="o" if sp.kind == "LP" else "s", s=55, zorder=6)
        ax.annotate(f"{sp.kind} ({sp.param1:.3f})", xy=(sp.param1, sp.state[0]), xytext=(6, 5),
                    textcoords="offset points", fontsize=8, fontweight="bold", color=col)
    for sp in lc_iext.special_points("TR") + lc_iext.special_points("PD"):
        if sp.param1 > 0.25:
            ax.scatter([sp.param1], [sp.state[0]], color="#009E73" if sp.kind == "TR" else "#D55E00", marker="*", s=80, zorder=7)
    ax.set(xlim=(-0.05, 0.48), ylim=(-0.65, 0.20), xlabel=r"Subcortical input $I_{\mathrm{ext}}$", ylabel=r"Membrane potential $V$")
    ax.set_title(r"Secondary Bifurcation Scan over $I_{\mathrm{ext}}$ at $\delta_V = 0.65,\; C = 0$", fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2, frameon=True, edgecolor="#dddddd")
    ax.grid(alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_larter_breakspear_timeseries_and_return_map(rep_trajs: dict[float, dict[str, np.ndarray]]) -> plt.Figure:
    """Plot stacked membrane voltage traces and Poincare first-return map ``(V_n, V_{n+1})``."""
    fig, (ax_ts, ax_ret) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.45, 1.0]})
    for offset_idx, (dv, col, lbl) in enumerate([
        (0.525, "#0072B2", r"$\delta_V=0.525$ (1T)"),
        (0.555, "#E69F00", r"$\delta_V=0.555$ (periodic burst)"),
        (0.660, "#CC3311", r"$\delta_V=0.660$ (chaotic)"),
    ]):
        t_seg, v_seg = rep_trajs[dv]["t"], rep_trajs[dv]["y"][0]
        m = (t_seg >= 1500.0) & (t_seg <= 2050.0)
        ax_ts.plot(t_seg[m] - 1500.0, v_seg[m] + 1.05 * (2 - offset_idx), color=col, lw=1.25, label=lbl)
    ax_ts.set(xlim=(0.0, 550.0), yticks=[0.0, 1.05, 2.10],
              yticklabels=[r"$\delta_V=0.660$", r"$\delta_V=0.555$", r"$\delta_V=0.525$"],
              xlabel=r"Time $t - 1500$", ylabel=r"$V(t)$ (offset traces)", title="Time Series Across Dynamical Regimes")
    ax_ts.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="#dddddd")

    diag_lim = np.array([-0.56, -0.15])
    ax_ret.plot(diag_lim, diag_lim, color="#555555", ls="--", lw=1.1, label=r"$V_{n+1} = V_n$")
    for dv, col, mk, sz, lbl in [
        (0.660, "#CC3311", "o", 18, r"Chaotic ($\delta_V=0.660$)"),
        (0.575, "#009E73", "^", 62, r"Periodic burst ($\delta_V=0.575$)"),
        (0.525, "#0072B2", "o", 75, r"$1T$ fixed point ($\delta_V=0.525$)"),
    ]:
        vc = rep_trajs[dv]["y_cross"][:, 0]
        if len(vc) >= 2:
            ax_ret.scatter(vc[:-1], vc[1:], color=col, marker=mk, s=sz, alpha=0.78, label=lbl, zorder=5)
    ax_ret.set(xlim=(-0.56, -0.15), ylim=(-0.56, -0.15), xlabel=r"$V_n$", ylabel=r"$V_{n+1}$",
               title=r"Poincaré First-Return Map $(V_n, V_{n+1})$")
    ax_ret.set_aspect("equal")
    ax_ret.legend(loc="lower left", fontsize=7.6, frameon=True, edgecolor="#dddddd")
    for ax in (ax_ts, ax_ret):
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_larter_breakspear_overview(
    br_eq, lc1, lc2, lc4,
    sps: dict[str, bif.SpecialPoint],
    rep_trajs: dict[float, dict[str, np.ndarray]],
    orbit_dv: np.ndarray,
    orbit_v: np.ndarray,
    w0: float,
    fig_path: pathlib.Path,
) -> plt.Figure:
    """Render and save the 2x2 LarterBreakspear bifurcation, 3D phase space, and Poincare figure."""
    configure_demo_style(font_size=9.8)
    fig = plt.figure(figsize=(13.8, 9.6), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.065, right=0.975, bottom=0.068, top=0.935, wspace=0.22, hspace=0.27)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], projection="3d")
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    _draw_lb_cascade_panel(ax_a, br_eq, lc1, lc2, lc4, sps)

    vv_s, zz_s = np.meshgrid(np.linspace(-0.58, 0.38, 10), np.linspace(0.095, 0.26, 10))
    ax_b.plot_surface(vv_s, np.full_like(vv_s, w0), zz_s, color="#88ccee", alpha=0.18, edgecolor="none", zorder=1)
    y660, y575, y525 = rep_trajs[0.660]["y"], rep_trajs[0.575]["y"], rep_trajs[0.525]["y"]
    ax_b.plot(y660[0, -9000:], y660[1, -9000:], y660[2, -9000:], color="#CC3311", lw=0.75, alpha=0.75, label=r"Chaotic ($\delta_V=0.660$)")
    ax_b.plot(y575[0, -4500:], y575[1, -4500:], y575[2, -4500:], color="#009E73", lw=1.2, alpha=0.9, label=r"Periodic burst ($\delta_V=0.575$)")
    ax_b.plot(y525[0, -1000:], y525[1, -1000:], y525[2, -1000:], color="#0072B2", lw=2.0, label=r"Stable $1T$ ($\delta_V=0.525$)")
    ups_pd2 = np.asarray(sps["PD2"]._restart["ups"], dtype=np.float64)
    ax_b.plot(ups_pd2[:, 0], ups_pd2[:, 1], ups_pd2[:, 2], color="#E69F00", lw=1.7, ls="--", label="Unstable 2T (PD2 mesh)")
    yc660 = rep_trajs[0.660]["y_cross"]
    ax_b.scatter(yc660[:, 0], yc660[:, 1], yc660[:, 2], color="#111111", s=16, depthshade=False, zorder=9, label=rf"$\Sigma$ crossings ($W={w0}$)")
    ax_b.set(xlim=(-0.58, 0.38), ylim=(0.02, 0.76), zlim=(0.095, 0.255))
    ax_b.view_init(elev=22, azim=-56)
    ax_b.set_xlabel("$V$", labelpad=4)
    ax_b.set_ylabel("$W$", labelpad=4)
    ax_b.set_zlabel("$Z$", labelpad=4)
    ax_b.set_title(r"(b) 3D Phase Space & Poincaré Section $\Sigma$", fontweight="bold", loc="left", pad=6)
    ax_b.legend(loc="upper left", fontsize=7.3, frameon=True, edgecolor="#dddddd")

    ax_c.scatter(orbit_dv, orbit_v, s=3.2, color="#1f4e79", alpha=0.58, edgecolors="none", rasterized=True)
    for lbl, col, ls, xoff, y_txt, ha_al in [
        ("HB", "#c0392b", "-", 0.002, -0.34, "left"),
        ("TR", "#009E73", "--", 0.002, -0.34, "left"),
        ("PD1", "#D55E00", "--", -0.002, -0.35, "right"),
        ("PD2", "#CC79A7", ":", 0.0025, -0.29, "left"),
        ("PD3", "#882255", "-.", 0.0025, -0.40, "left"),
    ]:
        xval = sps[lbl].param1
        ax_c.axvline(xval, color=col, ls=ls, lw=1.35, alpha=0.9)
        ax_c.text(xval + xoff, y_txt, lbl, color=col, fontsize=7.7, fontweight="bold", ha=ha_al,
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax_c.set(xlim=(0.505, 0.670), ylim=(-0.57, -0.14), xlabel=r"Excitatory threshold spread $\delta_V$", ylabel=r"Poincaré intersection $V_n$")
    ax_c.set_title(rf"(c) Empirical Poincaré Orbit Diagram on $\Sigma = \{{W={w0},\; \dot{{W}}<0\}}$", fontweight="bold", loc="left")
    ax_c.grid(alpha=0.22)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    yc525, yc575, yc630 = rep_trajs[0.525]["y_cross"], rep_trajs[0.575]["y_cross"], rep_trajs[0.630]["y_cross"]
    ax_d.scatter(yc660[:, 0], yc660[:, 2], s=18, color="#CC3311", alpha=0.72, label=r"Chaotic ($\delta_V=0.660$)")
    ax_d.scatter(yc630[:, 0], yc630[:, 2], s=68, marker="s", facecolors="none", edgecolors="#6A3D9A", lw=1.6, zorder=6, label=r"Periodic burst ($\delta_V=0.630$)")
    ax_d.scatter(yc575[:, 0], yc575[:, 2], s=68, marker="^", facecolors="none", edgecolors="#009E73", lw=1.6, zorder=6, label=r"Periodic burst ($\delta_V=0.575$)")
    ax_d.scatter(yc525[:1, 0], yc525[:1, 2], s=82, marker="o", color="#0072B2", edgecolor="white", lw=0.9, zorder=7, label=r"$1T$ fixed point ($\delta_V=0.525$)")
    ax_d.annotate("Post-spike hyperpolarized\nrefractory strip", xy=(-0.515, 0.233), xytext=(-0.445, 0.208),
                  arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0), fontsize=7.7, color="#333333")
    ax_d_ins = ax_d.inset_axes([0.08, 0.14, 0.44, 0.38])
    ax_d_ins.scatter(yc660[:, 0], yc660[:, 2], s=14, color="#CC3311", alpha=0.78)
    ax_d_ins.scatter(yc630[:, 0], yc630[:, 2], s=48, marker="s", facecolors="none", edgecolors="#6A3D9A", lw=1.3, zorder=6)
    ax_d_ins.scatter(yc575[:, 0], yc575[:, 2], s=48, marker="^", facecolors="none", edgecolors="#009E73", lw=1.3, zorder=6)
    ax_d_ins.scatter(yc525[:1, 0], yc525[:1, 2], s=55, marker="o", color="#0072B2", edgecolor="white", lw=0.7, zorder=7)
    ax_d_ins.set(xlim=(-0.270, -0.180), ylim=(0.106, 0.126), xticks=[-0.26, -0.22, -0.19], yticks=[0.110, 0.120])
    ax_d_ins.set_title("Subthreshold chaotic fold", fontsize=7.4, pad=2)
    ax_d_ins.tick_params(labelsize=6.6)
    ax_d_ins.grid(alpha=0.22)
    ax_d.set(xlim=(-0.56, -0.15), ylim=(0.100, 0.252), xlabel=r"Poincaré crossing $V_n$", ylabel=r"Slow inhibition $Z_n$")
    ax_d.set_title(r"(d) Oriented Poincaré Slice $(V_n, Z_n)$ on $\Sigma$", fontweight="bold", loc="left")
    ax_d.legend(loc="upper right", frameon=True, edgecolor="#dddddd")
    ax_d.grid(alpha=0.22)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    fig.suptitle("Larter–Breakspear Uncoupled Column (C = 0): Bifurcation Cascade, 3D Phase Space & Poincaré Map",
                 fontsize=12.4, fontweight="bold", y=0.978)
    fig.savefig(fig_path, dpi=200)
    return fig


# ---------------------------------------------------------------------------
# Gast-Solla-Kennedy 8D NeuralODE Helpers & Figures
# ---------------------------------------------------------------------------


def build_gsk_datasets(ref_model: models.GastSollaKennedy, *, seed: int = 42) -> dict[str, Any]:
    """Build stratified 8D transverse dataset (I in [20, 72] pA) and narrow [56, 72] baseline."""
    rng = np.random.default_rng(seed)
    i_grid = np.concatenate([
        np.linspace(20.0, 42.0, 12, endpoint=False),
        np.linspace(42.0, 58.0, 32, endpoint=False),
        np.linspace(58.0, 72.0, 12),
    ])
    n_grid = len(i_grid)
    x_low = np.tile(np.array([0.00025, -56.9, -5.5, 0.0015, 0.00004, -54.98, 0.0005, 0.00035], dtype=np.float32)[:, None], (1, n_grid))
    x_hi = np.tile(np.array([0.018, -48.7, 25.0, 0.11, 0.004, -53.4, 0.04, 0.03], dtype=np.float32)[:, None], (1, n_grid))
    tr_low = simulate_neural_mass_batch(ref_model, x_low, 0.1, 8000, params={"I": i_grid}, integrator="heun")
    tr_hi = simulate_neural_mass_batch(ref_model, x_hi, 0.1, 8000, params={"I": i_grid}, integrator="heun")

    anchors, i_anc = [], []
    for ti in (600, 1500, 3000, 5000, 6000, 7000, 7500, 8000):
        anchors.extend([tr_low[ti, :, :, 0], tr_hi[ti, :, :, 0]])
        i_anc.extend([i_grid, i_grid])
    idx_mid = np.where((i_grid >= 42.0) & (i_grid <= 58.0))[0]
    for alpha in (0.25, 0.50, 0.75):
        anchors.append(alpha * tr_low[-1, :, idx_mid, 0].T + (1.0 - alpha) * tr_hi[-1, :, idx_mid, 0].T)
        i_anc.append(i_grid[idx_mid])
        anchors.append(alpha * tr_hi[-1, :, idx_mid, 0].T + (1.0 - alpha) * tr_hi[-1500, :, idx_mid, 0].T)
        i_anc.append(i_grid[idx_mid])
    anc_x = np.concatenate(anchors, axis=1)
    anc_i = np.concatenate(i_anc, axis=0)

    b_strat = 280
    sel = rng.choice(anc_x.shape[1], size=b_strat, replace=True)
    x0_strat = anc_x[:, sel].copy()
    i_strat = np.clip(anc_i[sel].copy() + rng.uniform(-0.6, 0.6, size=b_strat), 20.0, 72.0)
    scale_8d = np.array([0.0025, 1.0, 2.5, 0.015, 0.0006, 0.35, 0.006, 0.004], dtype=np.float32)
    r_u = rng.random(b_strat)
    amp = np.where(r_u < 0.20, 0.0, np.where(r_u < 0.70, 0.12, 0.50)).astype(np.float32)
    x0_strat += rng.normal(0.0, 1.0, size=(8, b_strat)).astype(np.float32) * scale_8d[:, None] * amp[None, :]
    for row_idx, floor_val in [(0, 1e-5), (3, 1e-4), (4, 1e-5), (7, 1e-4), (1, -59.5), (5, -54.98)]:
        x0_strat[row_idx] = np.maximum(x0_strat[row_idx], floor_val)

    dt_obs = 0.05
    traj_strat = simulate_neural_mass_batch(ref_model, x0_strat, dt_obs, 10, params={"I": i_strat}, integrator="heun")
    dx_strat = estimate_time_derivatives(traj_strat, dt_obs, order=4)

    b_base = 64
    i_base = rng.uniform(56.0, 72.0, size=b_base)
    i_prev = rng.uniform(56.0, 72.0, size=b_base)
    x_init_b = np.tile(np.array([0.017, -48.9, 20.0, 0.10, 0.0037, -53.5, 0.036, 0.029], dtype=np.float32)[:, None], (1, b_base))
    tr_prev = simulate_neural_mass_batch(ref_model, x_init_b, 0.1, 4000, params={"I": i_prev}, integrator="heun")
    tr_base_long = simulate_neural_mass_batch(ref_model, tr_prev[-1, :, :, 0], dt_obs, 800, params={"I": i_base}, integrator="heun")
    dx_base_long = estimate_time_derivatives(tr_base_long, dt_obs, order=4)
    f_idx = np.array([4, 15, 30, 60, 120, 200, 350, 600])
    return {
        "dt_obs": dt_obs,
        "x0_strat": x0_strat,
        "I_strat": i_strat,
        "traj_s1": traj_strat[2:-2:2],
        "dx_s1": dx_strat[2:-2:2],
        "I_base": i_base,
        "traj_b1": tr_base_long[f_idx],
        "dx_b1": dx_base_long[f_idx],
        "x_prev_end": tr_prev[-1, :, 0, 0],
    }


def plot_gsk_dataset_coverage(
    datasets: dict[str, Any],
    ep_ref: bif.BifurcationBranch,
    lc_ref: bif.BifurcationBranch,
) -> plt.Figure:
    """Compare global stratified samples vs. narrow [56, 72] pA samples over the reference diagram."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.1))
    i_s = np.repeat(datasets["I_strat"][None, :], datasets["traj_s1"].shape[0], axis=0).ravel()
    r_s = datasets["traj_s1"][:, 0, :, 0].ravel()
    v_s = datasets["traj_s1"][:, 1, :, 0].ravel()
    u_s = datasets["traj_s1"][:, 2, :, 0].ravel()
    i_b = np.repeat(datasets["I_base"][None, :], datasets["traj_b1"].shape[0], axis=0).ravel()
    r_b = datasets["traj_b1"][:, 0, :, 0].ravel()
    v_b = datasets["traj_b1"][:, 1, :, 0].ravel()
    u_b = datasets["traj_b1"][:, 2, :, 0].ravel()

    plot_equilibrium_segments(ax_l, ep_ref, color_stable="#0b3c5d", color_unstable="#64748b", lw_stable=1.8, lw_unstable=1.2)
    ax_l.plot(lc_ref.param1, lc_ref.u[:, 0], color="#1b7837", lw=1.6, label="Reference LC")
    ax_l.plot(lc_ref.param1, lc_ref.u_min[:, 0], color="#1b7837", lw=1.6)
    ax_l.scatter(i_s, r_s, s=10, color="#e66101", alpha=0.45, label="Stratified samples (with 8D probes)")
    ax_l.scatter(i_b, r_b, s=12, color="#6b7280", alpha=0.65, label="Narrow [56, 72] pA samples")
    ax_l.set(xlim=(20.0, 74.0), ylim=(-0.001, 0.030), xlabel="Drive $I$ (pA)", ylabel="RS firing rate $r$ (kHz)",
             title="Training Coverage Across Bifurcation Regimes")
    ax_l.legend(loc="upper left", fontsize=7.6, frameon=True, edgecolor="#dddddd")

    ax_r.scatter(v_s, u_s, s=10, color="#e66101", alpha=0.45, label="Stratified (v, u) + probes")
    ax_r.scatter(v_b, u_b, s=12, color="#6b7280", alpha=0.65, label="Narrow baseline (v, u)")
    ax_r.set(xlabel="RS membrane potential $v$ (mV)", ylabel="RS adaptation current $u$ (pA)",
             title="State-Space Projection in (v, u)")
    ax_r.legend(loc="upper left", fontsize=8.0, frameon=True, edgecolor="#dddddd")
    for ax in (ax_l, ax_r):
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def fit_balanced_neural_ode_derivs(
    node_model: models.NeuralODE,
    states: np.ndarray,
    derivs: np.ndarray,
    i_vals: np.ndarray,
    *,
    n_steps: int = 100,
    lr: float = 2e-2,
    lbfgs_maxiter: int = 850,
    l2_reg: float = 1e-8,
):
    """Fit a NeuralODE using unit-variance standardized targets across all 8 channels."""
    x_f = np.transpose(states[:, :, :, 0], (0, 2, 1)).reshape(-1, 8).astype(np.float64)
    p_f = np.repeat(i_vals[None, :], states.shape[0], axis=0).reshape(-1, 1).astype(np.float64)
    u_f = np.concatenate([x_f, p_f], axis=1)
    y_f = np.transpose(derivs[:, :, :, 0], (0, 2, 1)).reshape(-1, 8).astype(np.float64)
    in_m, in_s = u_f.mean(axis=0), np.maximum(u_f.std(axis=0), 1e-6)
    dx_m, dx_s = y_f.mean(axis=0), np.maximum(y_f.std(axis=0), 1e-6)
    dy_norm = (derivs - dx_m[None, :, None, None]) / dx_s[None, :, None, None]

    tmp = node_model.clone()
    tmp.set_normalization(in_mean=in_m, in_std=in_s)
    res = fit_neural_ode_derivatives(
        tmp, states, dy_norm, params=i_vals[:, None], auto_normalize=False,
        lr=lr, n_steps=n_steps, polish_lbfgs=True, lbfgs_maxiter=lbfgs_maxiter, l2_reg=l2_reg,
    )
    node_model.set_weights(tmp.weights)
    node_model.set_normalization(in_mean=in_m, in_std=in_s, out_scale=dx_s, out_bias=dx_m)
    return res, x_f


def fit_gsk_models(ref_model: models.GastSollaKennedy, datasets: dict[str, Any]) -> dict[str, Any]:
    """Train both stratified 8D NeuralODE (Stage 1+2) and narrow-regime baseline NeuralODE."""
    node_strat = models.NeuralODE.from_model(
        ref_model, param_names=("I",), cvar=np.array([], dtype=np.int32),
        hidden_dims=(48, 48), activation="tanh", seed=42,
    )
    res_s1, x_flat_s = fit_balanced_neural_ode_derivs(
        node_strat, datasets["traj_s1"], datasets["dx_s1"], datasets["I_strat"],
        n_steps=80, lr=2e-2, lbfgs_maxiter=800, l2_reg=1e-8,
    )
    idx_r = np.arange(0, 192, 4)
    traj_s2 = simulate_neural_mass_batch(
        ref_model, datasets["x0_strat"][:, idx_r], 0.2, 60, params={"I": datasets["I_strat"][idx_r]}, integrator="heun"
    )
    svar_w = 1.0 / (np.maximum(x_flat_s.std(axis=0), 1e-6) ** 2)
    svar_w /= svar_w.mean()
    res_s2 = fit_neural_ode_trajectories(
        node_strat, traj_s2, 0.2, params=datasets["I_strat"][idx_r, None], integrator="heun",
        horizons=(30, 60), lr=(5e-4, 2e-4), n_steps=(15, 15), svar_weights=svar_w,
        max_grad_norm=2.0, weight_decay=1e-7,
    )

    r2_deriv = {}
    pred_dx = np.empty_like(datasets["traj_s1"][:, :, :, 0])
    for b in range(len(datasets["I_strat"])):
        pred_dx[:, :, b] = node_strat.clone(I=float(datasets["I_strat"][b])).dfun(datasets["traj_s1"][:, :, b, 0].T, None).T
    for i, sv in enumerate(ref_model.state_variables):
        yt, yp = datasets["dx_s1"][:, i, :, 0].ravel(), pred_dx[:, i, :].ravel()
        r2_deriv[sv] = 1.0 - float(np.sum((yt - yp) ** 2)) / float(np.sum((yt - yt.mean()) ** 2))

    node_base = models.NeuralODE.from_model(
        ref_model, param_names=("I",), cvar=np.array([], dtype=np.int32),
        hidden_dims=(32, 32), activation="tanh", seed=7,
    )
    res_base, _ = fit_balanced_neural_ode_derivs(
        node_base, datasets["traj_b1"], datasets["dx_b1"], datasets["I_base"],
        n_steps=100, lr=2e-2, lbfgs_maxiter=300, l2_reg=1e-6,
    )
    i_btest = np.array([58.0, 61.5, 65.5, 70.0])
    x0_bt = np.tile(datasets["x_prev_end"][:, None], (1, 4))
    yt_b = simulate_neural_mass_batch(ref_model, x0_bt, datasets["dt_obs"], 400, params={"I": i_btest})[:, :, :, 0]
    yp_b = simulate_neural_mass_batch(node_base, x0_bt, datasets["dt_obs"], 400, params={"I": i_btest})[:, :, :, 0]
    w_b = np.maximum(yt_b.reshape(-1, 8).std(axis=0), 1e-6)
    r2_base_win = 1.0 - float(np.sum(((yt_b - yp_b) / w_b[None, :, None]) ** 2)) / float(
        np.sum(((yt_b - yt_b.mean(axis=(0, 2), keepdims=True)) / w_b[None, :, None]) ** 2)
    )
    return {
        "node_stratified": node_strat,
        "node_baseline": node_base,
        "res_s1": res_s1,
        "res_s2": res_s2,
        "res_base": res_base,
        "r2_deriv": r2_deriv,
        "r2_base_in_window": r2_base_win,
    }


def extract_gsk_upper_leading_eigs(
    model: Any,
    ep_branch: bif.BifurcationBranch,
    *,
    i_min: float = 47.0,
    i_max: float = 64.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract leading oscillatory Dual<double> eigenvalue along upper equilibrium branch."""
    mask = (ep_branch.u[:, 0] > 0.0065) & (ep_branch.param1 >= i_min) & (ep_branch.param1 <= i_max)
    i_vals = ep_branch.param1[mask]
    u_vals = ep_branch.u[mask]
    order = np.argsort(i_vals)
    i_vals, u_vals = i_vals[order], u_vals[order]
    lead = []
    for i_v, u_v in zip(i_vals, u_vals):
        _, j_mat = eval_jacobian(model, u_v, {"I": float(i_v)})
        ev = np.linalg.eigvals(j_mat)
        slow_osc = [z for z in ev if 1e-6 < z.imag < 0.07]
        if slow_osc:
            best = max(slow_osc, key=lambda z: z.real)
        else:
            pos_im = [z for z in ev if z.imag > 1e-6]
            best = max(pos_im, key=lambda z: z.real) if pos_im else max(ev, key=lambda z: z.real)
        lead.append(best)
    return i_vals, np.asarray(lead, dtype=np.complex128)


def evaluate_gsk_out_of_sample(
    ref_model: models.GastSollaKennedy,
    node_strat: models.NeuralODE,
    ep_ref: bif.BifurcationBranch,
) -> dict[str, Any]:
    """Compare I=51 pA limit-cycle waveforms and held-out 8D trajectories across 4 regimes."""
    x_seed51 = np.array([0.015, -48.5, 10.0, 0.09, 0.0032, -53.6, 0.03, 0.024], dtype=np.float32)[:, None]
    dt_wf = 0.1
    tail_t = simulate_neural_mass_batch(ref_model, x_seed51, dt_wf, 18000, params={"I": np.array([51.0])})[-12000:, :, 0, 0]
    tail_s = simulate_neural_mass_batch(node_strat, x_seed51, dt_wf, 18000, params={"I": np.array([51.0])})[-12000:, :, 0, 0]
    pks_t, _ = find_peaks(tail_t[:, 0], distance=800, prominence=0.005)
    pks_s, _ = find_peaks(tail_s[:, 0], distance=800, prominence=0.005)
    assert len(pks_t) >= 2 and len(pks_s) >= 2
    t51_ref = float(np.mean(np.diff(pks_t)) * dt_wf)
    t51_node = float(np.mean(np.diff(pks_s)) * dt_wf)
    win_steps = int(round(560.0 / dt_wf))
    t_wf = np.arange(win_steps) * dt_wf
    wf_ref = tail_t[pks_t[0] : pks_t[0] + win_steps]
    wf_node = tail_s[pks_s[0] : pks_s[0] + win_steps]

    i_ho = np.array([34.0, 47.0, 51.0, 64.0])
    mask_u47 = ep_ref.u[:, 0] > 0.0065
    idx47 = int(np.argmin(np.abs(ep_ref.param1[mask_u47] - 47.0)))
    x_u47 = ep_ref.u[mask_u47][idx47]
    x0_ho = np.array(
        [
            [0.0012, -55.0, -4.0, 0.006, 0.0002, -54.7, 0.002, 0.0015],
            x_u47 + np.array([0.002, 0.8, -2.0, 0.01, 0.0005, 0.2, 0.005, 0.003]),
            [0.015, -48.5, 10.0, 0.090, 0.0032, -53.6, 0.030, 0.0240],
            [0.014, -49.5, 18.0, 0.085, 0.0030, -53.8, 0.028, 0.0220],
        ],
        dtype=np.float32,
    ).T
    tr_ho_ref = simulate_neural_mass_batch(ref_model, x0_ho, 0.05, 5000, params={"I": i_ho}, integrator="heun")
    tr_ho_strat = simulate_neural_mass_batch(node_strat, x0_ho, 0.05, 5000, params={"I": i_ho}, integrator="heun")

    n_eval = 3000
    r2_ho = []
    for b in range(len(i_ho)):
        yt, yp = tr_ho_ref[:n_eval, :, b, 0], tr_ho_strat[:n_eval, :, b, 0]
        w_std = np.maximum(yt.std(axis=0), 1e-6)
        r2_ho.append(1.0 - float(np.sum(((yt - yp) / w_std) ** 2)) / float(np.sum(((yt - yt.mean(axis=0)) / w_std) ** 2)))
    return {
        "T51_ref": t51_ref, "T51_node": t51_node, "t_wf": t_wf, "wf_ref": wf_ref, "wf_node": wf_node,
        "I_ho": i_ho, "tr_ho_ref": tr_ho_ref, "tr_ho_strat": tr_ho_strat, "r2_ho": r2_ho,
    }


def _draw_gsk_bif_panel(ax: plt.Axes, ref_bif: dict[str, Any], strat_bif: dict[str, Any], ep_base) -> None:
    ep_ref, lc_ref = ref_bif["ep"], ref_bif["lc"]
    ep_strat, lc_strat = strat_bif["ep"], strat_bif["lc"]
    lp1_r, lp2_r, hb_r = ref_bif["LP1"], ref_bif["LP2"], ref_bif["HB"]
    lp1_s, lp2_s, hb_s = strat_bif["LP1"], strat_bif["LP2"], strat_bif["HB"]
    ax.axvspan(56.0, 72.0, color="#e2e8f0", alpha=0.55, zorder=0, label="Baseline window [56, 72] pA")
    plot_equilibrium_segments(ax, ep_ref, color_stable="#0b3c5d", color_unstable="#0b3c5d", lw_stable=2.4, lw_unstable=1.5,
                              label_stable="Reference GSK (stable eq.)", label_unstable="Reference GSK (unstable eq.)")
    plot_equilibrium_segments(ax, ep_strat, color_stable="#e66101", color_unstable="#e66101", lw_stable=1.9, lw_unstable=1.4,
                              ls_unstable=":", label_stable="Stratified NeuralODE (stable eq.)", label_unstable="Stratified NeuralODE (unstable eq.)", zorder=5)
    ax.plot(lc_ref.param1, lc_ref.u[:, 0], color="#1b7837", lw=2.3, label="Reference LC (min/max r)", zorder=4)
    ax.plot(lc_ref.param1, lc_ref.u_min[:, 0], color="#1b7837", lw=2.3, zorder=4)
    ax.plot(lc_strat.param1, lc_strat.u[:, 0], color="#e66101", lw=2.0, ls="--", label="NeuralODE LC (min/max r)", zorder=6)
    ax.plot(lc_strat.param1, lc_strat.u_min[:, 0], color="#e66101", lw=2.0, ls="--", zorder=6)
    if ep_base is not None:
        ax.plot(ep_base.param1, ep_base.u[:, 0], color="#6b7280", lw=1.6, ls="-.", label="Baseline NeuralODE (narrow)", zorder=3)
    ax.plot([lp1_r.param1, lp2_r.param1], [lp1_r.state[0], lp2_r.state[0]], "o", ms=6.0, mfc="white", mec="#0b3c5d", mew=1.8, zorder=7)
    ax.plot([lp1_s.param1, lp2_s.param1], [lp1_s.state[0], lp2_s.state[0]], "^", ms=5.8, mfc="#e66101", mec="white", mew=0.8, zorder=8)
    ax.plot(hb_r.param1, hb_r.state[0], "s", ms=6.2, mfc="white", mec="#1b7837", mew=1.8, zorder=7)
    ax.plot(hb_s.param1, hb_s.state[0], "D", ms=5.5, mfc="#e66101", mec="white", mew=0.8, zorder=8)
    ax.annotate(f"LP2\n({lp2_r.param1:.2f})", xy=(lp2_r.param1, lp2_r.state[0]), xytext=(36.0, 0.0085),
                fontsize=7.8, color="#0b3c5d", arrowprops=dict(arrowstyle="->", color="#0b3c5d", lw=0.9))
    ax.annotate(f"LP1\n({lp1_r.param1:.2f})", xy=(lp1_r.param1, lp1_r.state[0]), xytext=(37.0, 0.0018),
                fontsize=7.8, color="#0b3c5d", arrowprops=dict(arrowstyle="->", color="#0b3c5d", lw=0.9))
    ax.annotate(f"HB ({hb_r.param1:.2f} vs {hb_s.param1:.2f})", xy=(hb_r.param1, hb_r.state[0]), xytext=(55.8, 0.0075),
                fontsize=7.8, color="#1b7837", arrowprops=dict(arrowstyle="->", color="#1b7837", lw=0.9))
    ax.set(xlim=(25.0, 75.0), ylim=(-0.001, 0.0315), xlabel="External excitatory drive $I$ (pA)", ylabel="RS firing rate $r$ (kHz)")
    ax.set_title("(a) 8D Bifurcation Diagram: Reference vs. Surrogates", fontweight="bold", loc="left")
    ax.legend(loc="upper left", ncol=1, frameon=True, edgecolor="#dddddd", fontsize=7.3)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_gsk_eig_panel(ax: plt.Axes, eig_data: dict[str, Any]) -> None:
    it_eig, lead_t = eig_data["I_ref"], eig_data["lead_ref"]
    is_eig, lead_s = eig_data["I_strat"], eig_data["lead_strat"]
    ax.axvline(0.0, color="#64748b", ls="--", lw=1.1, zorder=1)
    ax.plot(lead_t.real, lead_t.imag, color="#0b3c5d", lw=2.3, label="Reference GSK (Dual<double>)", zorder=4)
    ax.plot(lead_s.real, lead_s.imag, color="#e66101", lw=2.0, ls="--", label="Stratified NeuralODE (Dual<double>)", zorder=5)
    for i_mk, dx_off, dy_off, ha_m in [(48.0, -0.0005, -0.0018, "right"), (51.0, 0.0006, 0.0009, "left"), (60.0, 0.0004, 0.0012, "left")]:
        jt, js = int(np.argmin(np.abs(it_eig - i_mk))), int(np.argmin(np.abs(is_eig - i_mk)))
        ax.plot(lead_t[jt].real, lead_t[jt].imag, "o", ms=5.0, color="#0b3c5d", zorder=6)
        ax.plot(lead_s[js].real, lead_s[js].imag, "D", ms=4.6, color="#e66101", zorder=7)
        ax.text(lead_t[jt].real + dx_off, lead_t[jt].imag + dy_off, f"$I={i_mk:g}$", fontsize=7.8, color="#1e293b", ha=ha_m)
    jt_hb, js_hb = int(np.argmin(np.abs(lead_t.real))), int(np.argmin(np.abs(lead_s.real)))
    ax.plot(0.0, lead_t[jt_hb].imag, "s", ms=6.5, mfc="white", mec="#1b7837", mew=1.8, zorder=8,
            label=f"HB: Im={lead_t[jt_hb].imag:.4f} / {lead_s[js_hb].imag:.4f}")
    ax.set(xlim=(-0.0135, 0.0075), ylim=(0.017, 0.060), xlabel=r"$\mathrm{Re}\,\lambda$ ($\mathrm{ms}^{-1}$)", ylabel=r"$\mathrm{Im}\,\lambda$ ($\mathrm{ms}^{-1}$)")
    ax.set_title(r"(b) Leading Eigenvalue Locus Crossing Imaginary Axis at HB", fontweight="bold", loc="left")
    ax.legend(loc="lower left", frameon=True, edgecolor="#dddddd", fontsize=7.6)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax_in = inset_axes(ax, width="37%", height="34%", loc="upper right", borderpad=0.7)
    ax_in.axhline(0.0, color="#64748b", ls="--", lw=0.9)
    ax_in.plot(it_eig, lead_t.real, color="#0b3c5d", lw=1.7)
    ax_in.plot(is_eig, lead_s.real, color="#e66101", lw=1.6, ls="--")
    ax_in.set(xlim=(47.5, 62.5))
    ax_in.set_xlabel("$I$ (pA)", fontsize=7.3, labelpad=1)
    ax_in.set_ylabel(r"$\mathrm{Re}\,\lambda$", fontsize=7.3, labelpad=1)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(alpha=0.25)


def plot_gsk_continuation_and_eigs(
    ref_bif: dict[str, Any],
    strat_bif: dict[str, Any],
    ep_base,
    eig_data: dict[str, Any],
) -> plt.Figure:
    """Plot intermediate 8D bifurcation comparison and imaginary-axis eigenvalue locus."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 4.5))
    _draw_gsk_bif_panel(ax_l, ref_bif, strat_bif, ep_base)
    _draw_gsk_eig_panel(ax_r, eig_data)
    fig.tight_layout()
    return fig


def plot_gsk_neural_ode_overview(
    ref_bif: dict[str, Any],
    strat_bif: dict[str, Any],
    ep_base,
    eig_data: dict[str, Any],
    oos: dict[str, Any],
    fig_path: pathlib.Path,
) -> plt.Figure:
    """Render and save the 2x2 8D Gast-Solla-Kennedy NeuralODE bifurcation figure."""
    configure_demo_style(font_size=9.6)
    fig = plt.figure(figsize=(14.4, 9.6), constrained_layout=False)
    gs_out = gridspec.GridSpec(2, 2, figure=fig, left=0.065, right=0.965, bottom=0.065, top=0.915, wspace=0.25, hspace=0.29)
    _draw_gsk_bif_panel(fig.add_subplot(gs_out[0, 0]), ref_bif, strat_bif, ep_base)
    _draw_gsk_eig_panel(fig.add_subplot(gs_out[0, 1]), eig_data)

    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_out[1, 0], height_ratios=[0.95, 1.15], hspace=0.36)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])
    ax_c1.plot(ref_bif["lc"].param1, ref_bif["lc"].period, color="#0b3c5d", lw=2.3, label="Reference T(I)")
    ax_c1.plot(strat_bif["lc"].param1, strat_bif["lc"].period, color="#e66101", lw=2.0, ls="--", label="NeuralODE T(I)")
    ax_c1.axvline(51.0, color="#475569", ls=":", lw=1.1)
    ax_c1.text(51.15, 760.0, f"I=51 pA\nT={oos['T51_ref']:.1f} vs {oos['T51_node']:.1f} ms", fontsize=7.5, va="top", color="#334155")
    ax_c1.set(xlim=(47.8, 54.6), ylim=(120.0, 860.0), xlabel="External drive $I$ (pA)", ylabel="Period $T$ (ms)")
    ax_c1.set_title("(c) Limit-Cycle Period $T(I)$ & $I = 51.0\\;\\mathrm{pA}$ Waveform", fontweight="bold", loc="left")
    ax_c1.legend(loc="upper right", frameon=True, edgecolor="#dddddd", fontsize=7.6)
    ax_c1.grid(alpha=0.25)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)

    for idx_sv, col_sv, offset in [(0, "#0b3c5d", 2.2), (1, "#1b7837", 1.1), (2, "#7c3aed", 0.0)]:
        lo_sv, hi_sv = oos["wf_ref"][:, idx_sv].min(), oos["wf_ref"][:, idx_sv].max()
        span_sv = max(hi_sv - lo_sv, 1e-9)
        ax_c2.plot(oos["t_wf"], (oos["wf_ref"][:, idx_sv] - lo_sv) / span_sv + offset, color=col_sv, lw=1.9,
                   label="Reference (solid)" if idx_sv == 0 else None)
        ax_c2.plot(oos["t_wf"], (oos["wf_node"][:, idx_sv] - lo_sv) / span_sv + offset, color="#e66101", lw=1.6, ls="--",
                   label="NeuralODE (dashed)" if idx_sv == 0 else None)
    ax_c2.set(xlim=(0.0, 560.0), ylim=(-0.15, 3.35), yticks=[0.45, 1.55, 2.65])
    ax_c2.set_yticklabels(["$u$\n(pA)", "$v$\n(mV)", "$r$\n(kHz)"], fontsize=8.2)
    ax_c2.tick_params(axis="y", length=0)
    ax_c2.set_xlabel("Time relative to $r$ peak at $I = 51.0\\;\\mathrm{pA}$ (ms)")
    ax_c2.legend(loc="upper right", ncol=2, frameon=True, edgecolor="#dddddd", fontsize=7.4)
    ax_c2.grid(alpha=0.2, axis="x")
    for side in ("top", "right", "left"):
        ax_c2.spines[side].set_visible(False)

    ax_d = fig.add_subplot(gs_out[1, 1])
    reg_colors = ["#3b82f6", "#10b981", "#8b5cf6", "#ef4444"]
    r2_ho = oos["r2_ho"]
    reg_labels = [
        f"I=34 pA (rest, $R^2$={r2_ho[0]:.3f})",
        f"I=47 pA (bistable, $R^2$={r2_ho[1]:.3f})",
        f"I=51 pA (LC, $R^2$={r2_ho[2]:.3f})",
        f"I=64 pA (focus, $R^2$={r2_ho[3]:.3f})",
    ]
    for b in range(len(oos["I_ho"])):
        vt, ut = oos["tr_ho_ref"][:, 1, b, 0], oos["tr_ho_ref"][:, 2, b, 0]
        vs, us = oos["tr_ho_strat"][:, 1, b, 0], oos["tr_ho_strat"][:, 2, b, 0]
        ax_d.plot(vt, ut, color=reg_colors[b], lw=2.1, label=reg_labels[b], zorder=4)
        ax_d.plot(vs, us, color="#e66101", lw=1.6, ls="--", zorder=5)
        ax_d.plot(vt[0], ut[0], "o", ms=4.5, color=reg_colors[b], zorder=6)
    ax_d.plot([], [], color="#e66101", lw=1.6, ls="--", label="Stratified NeuralODE")
    ax_d.set(xlabel="RS mean membrane potential $v$ (mV)", ylabel="RS adaptation current $u$ (pA)")
    ax_d.set_title("(d) Held-Out 8D Trajectories Across Unseen $(I, x_0)$", fontweight="bold", loc="left")
    ax_d.legend(loc="upper left", frameon=True, edgecolor="#dddddd", fontsize=7.5)
    ax_d.grid(alpha=0.25)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    fig.suptitle("8D Gast–Solla–Kennedy RS–FS Mean-Field Bifurcation Recovery via NeuralODE",
                 fontsize=13.0, fontweight="bold", y=0.975)
    fig.savefig(fig_path, dpi=180)
    return fig
