# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Phase-Plane Analysis of Classic Neural Mass Models (`SupHopf` & `WilsonCowan`)
#
# Before coupling dozens or hundreds of brain regions into a whole-brain network,
# it pays to understand the local **single-node phase portrait** of the neural mass
# model you are simulating. Two-dimensional models such as the supercritical Hopf
# oscillator (`SupHopf`) and the Wilson–Cowan excitatory–inhibitory population
# (`WilsonCowan`) allow you to read off every qualitative regime directly from the
# $(x, y)$ or $(E, I)$ plane: damped relaxation, bistable switching across a
# separatrix, saddle-node ignition, and self-sustained limit-cycle oscillations.
#
# In TVB, exact forward-mode `Dual<double>` Jacobians (`_cpp.bifurcation`),
# headless equilibrium and periodic-orbit continuation (`tvb.simulator.bifurcation`),
# and the 60 FPS client-side WebAssembly widget (`tvb.simulator.plot.phase_plane`)
# all evaluate the **exact same compiled C++ model equations**. This notebook walks
# through both static publication-quality phase portraits and live WASM
# exploration for `SupHopf` and `WilsonCowan`.
#
# **What you'll learn**
#
# - How to interpret vector fields, nullclines, Jacobian eigenvalues, separatrices,
#   and limit cycles in 2D neural mass phase portraits
# - How `SupHopf` transitions across a supercritical Hopf bifurcation at $a = 0$
#   from a damped focus ($a = -0.3$) to an attracting limit cycle of radius
#   $r = \sqrt{a}$ and period $T = 2\pi/\omega$ ($a = +0.5$)
# - How `WilsonCowan` exhibits **bistability** with a saddle separatrix ($P = 0.0$),
#   **monostable active** dynamics past a saddle-node fold ($P = 0.5$), and
#   **sustained ~20 Hz E–I oscillations** under the Sanz-Leon et al. (2014) Table 1
#   parameters
# - How to launch the interactive WASM explorer (`phase_plane`), round-trip
#   slider parameters back into a TVB model (`apply_to_model`), and export a
#   standalone offline HTML file (`to_standalone_html`)
#
# **Setup**: 1-node `SupHopf` ($a \in \{-0.3, +0.5\}$, $\omega = 1.0$) and
# `WilsonCowan` (bistable, monostable, and ~20 Hz oscillatory regimes), exact
# equilibria/continuation via `tvb.simulator.bifurcation`, and interactive WASM
# widget inspection.

# %% [markdown]
# ## 1. Phase-Plane Anatomy & TVB Imports
#
# For a two-dimensional autonomous dynamical system
#
# $$\dot{u}_1 = f_1(u_1, u_2), \qquad \dot{u}_2 = f_2(u_1, u_2),$$
#
# five geometric objects completely organize the flow:
#
# 1. **Vector field** $(f_1, f_2)$: arrows tangent to solution curves at every
#    state $(u_1, u_2)$.
# 2. **Nullclines**: the curves $f_1(u_1, u_2) = 0$ (vertical flow) and
#    $f_2(u_1, u_2) = 0$ (horizontal flow). Every sign change of $\dot{u}_1$ or
#    $\dot{u}_2$ occurs across a nullcline.
# 3. **Equilibria (fixed points)** $u^*$: intersections of both nullclines where
#    $f_1(u^*) = f_2(u^*) = 0$.
# 4. **Linear stability via Jacobian eigenvalues** $\lambda_{1,2}$ of
#    $J(u^*) = \partial f / \partial u\big|_{u^*}$:
#    - **Stable node**: $\lambda_1, \lambda_2 \in \mathbb{R}$, both $< 0$
#      (monotone exponential attraction).
#    - **Stable focus**: $\lambda_{1,2} = \alpha \pm i\beta$ with $\alpha < 0,
#      \beta \neq 0$ (damped inward spiral).
#    - **Unstable focus**: $\alpha > 0, \beta \neq 0$ (outward spiral, often
#      enclosed by a limit cycle).
#    - **Saddle**: real eigenvalues of opposite sign ($\lambda_1 > 0 > \lambda_2$).
# 5. **Global invariant sets**: **limit cycles** (isolated closed periodic orbits)
#    and **separatrices** (the 1D stable manifold $W^s$ of a saddle, which divides
#    state space into distinct basins of attraction).
#
# Let's import TVB's models, headless bifurcation API, interactive phase-plane
# package, and compiled `_cpp.bifurcation` evaluator.

# %%
import pathlib
import tempfile
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="tvb")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.plot.phase_plane import from_tvb_model, phase_plane

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# Next, we define three compact, reusable helpers:
# - `pack_bif_params(model)` extracts a model's scalar parameters in the exact
#   order expected by `_cpp.bifurcation.eval_node_f` and `eval_node_jac`.
# - `integrate_orbit(model, y0, t_span)` integrates a single-node trajectory in
#   `float64` via `scipy.integrate.solve_ivp`.
# - `plot_phase_portrait(ax, model, xlim, ylim, ...)` renders the normalized
#   vector field, both nullclines (`ax.contour(..., levels=[0.0])`), exact
#   equilibria from `bif.find_equilibria(model)` with stability-specific markers,
#   and integrated trajectories with flow arrows.

# %%
_EQ_STYLES = {
    "stable_node": dict(marker="o", mfc="#0072B2", mec="white", ms=8.0, mew=1.2, zorder=8),
    "stable_focus": dict(marker="D", mfc="#009E73", mec="white", ms=7.2, mew=1.2, zorder=8),
    "saddle": dict(marker="X", mfc="#E69F00", mec="#222222", ms=8.5, mew=0.9, zorder=8),
    "unstable_focus": dict(marker="o", mfc="white", mec="#D55E00", ms=8.0, mew=2.0, zorder=8),
    "unstable_node": dict(marker="s", mfc="white", mec="#D55E00", ms=7.5, mew=2.0, zorder=8),
}


def pack_bif_params(model):
    """Pack scalar model parameters in C++ bifurcation registry order."""
    info = _cpp.bifurcation.model_info(type(model).__name__)
    return np.array(
        [float(np.asarray(getattr(model, k)).ravel()[0]) for k in info["parm_names"]],
        dtype=np.float64,
    )


def integrate_orbit(model, y0, t_span, *, max_step=0.1, backward=False, events=None):
    """Integrate a 2D single-node trajectory using exact C++ double-precision RHS."""
    name = type(model).__name__
    p_vec = pack_bif_params(model)
    sign = -1.0 if backward else 1.0
    rhs = lambda _t, y: sign * _cpp.bifurcation.eval_node_f(name, y, p_vec)
    return solve_ivp(rhs, t_span, np.asarray(y0, dtype=np.float64),
                     max_step=max_step, rtol=1e-9, atol=1e-11, events=events)


def plot_phase_portrait(ax, model, xlim, ylim, *, trajectories=(), grid_n=120,
                        quiver_n=16, eq_bounds=None, arrow_frac=0.35):
    """Render nullclines, normalized vector field, equilibria, and trajectories."""
    name = type(model).__name__
    p_vec = pack_bif_params(model)

    # Fine grid for nullclines
    xs = np.linspace(xlim[0], xlim[1], grid_n)
    ys = np.linspace(ylim[0], ylim[1], grid_n)
    XX, YY = np.meshgrid(xs, ys)
    U = np.empty_like(XX)
    V = np.empty_like(YY)
    for i in range(grid_n):
        for j in range(grid_n):
            f = _cpp.bifurcation.eval_node_f(name, np.array([XX[i, j], YY[i, j]]), p_vec)
            U[i, j], V[i, j] = f[0], f[1]

    # Coarse grid for unit-length vector field arrows
    xq = np.linspace(xlim[0], xlim[1], quiver_n + 2)[1:-1]
    yq = np.linspace(ylim[0], ylim[1], quiver_n + 2)[1:-1]
    QX, QY = np.meshgrid(xq, yq)
    QU, QV = np.empty_like(QX), np.empty_like(QY)
    for i in range(quiver_n):
        for j in range(quiver_n):
            f = _cpp.bifurcation.eval_node_f(name, np.array([QX[i, j], QY[i, j]]), p_vec)
            QU[i, j], QV[i, j] = f[0], f[1]
    speed = np.hypot(QU, QV) + 1e-12
    ax.quiver(QX, QY, QU / speed, QV / speed, color="#B0B8C1", alpha=0.75,
              angles="xy", pivot="mid", width=0.0038, headwidth=3.6, zorder=1)

    # Nullclines: blue = first state var, vermilion = second state var
    ax.contour(XX, YY, U, levels=[0.0], colors=["#0072B2"], linewidths=1.8, zorder=3)
    ax.contour(XX, YY, V, levels=[0.0], colors=["#D55E00"], linewidths=1.8, zorder=3)

    # Trajectories with a directional arrowhead
    for traj in trajectories:
        pts = traj["y"]
        color = traj.get("color", "#1B2A4A")
        lw = traj.get("lw", 1.6)
        ls = traj.get("ls", "-")
        label = traj.get("label")
        ax.plot(pts[0], pts[1], color=color, lw=lw, ls=ls, label=label, zorder=5)
        if traj.get("arrow", True) and pts.shape[1] > 4:
            k = max(1, min(pts.shape[1] - 2, int(traj.get("arrow_frac", arrow_frac) * pts.shape[1])))
            ax.annotate("", xy=(pts[0, k + 1], pts[1, k + 1]), xytext=(pts[0, k], pts[1, k]),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11), zorder=6)

    # Exact equilibria from TVB's bifurcation engine
    eqs = bif.find_equilibria(model, bounds=eq_bounds)
    for eq in eqs:
        style = _EQ_STYLES.get(eq.stability, _EQ_STYLES["saddle"])
        ax.plot(eq.state[0], eq.state[1], linestyle="none", **style)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(alpha=0.22, lw=0.6)
    return eqs

# %% [markdown]
# ## 2. Classic Model 1: Supercritical Hopf (`SupHopf` / Stuart–Landau)
#
# TVB's `SupHopf` model implements the normal form of a supercritical
# Andronov–Hopf bifurcation (also known as the Stuart–Landau oscillator):
#
# $$\dot{x} = (a - x^2 - y^2)\,x - \omega y, \qquad \dot{y} = (a - x^2 - y^2)\,y + \omega x.$$
#
# Switching to polar coordinates $x = r\cos\theta$, $y = r\sin\theta$ immediately
# reveals the full nonlinear geometry:
#
# $$\dot{r} = (a - r^2)\,r, \qquad \dot{\theta} = \omega.$$
#
# - The origin $(0, 0)$ is always an equilibrium with Jacobian
#   $J(0, 0) = \begin{pmatrix} a & -\omega \\ \omega & a \end{pmatrix}$ and exact
#   eigenvalues $\lambda_{1,2} = a \pm i\omega$.
# - For **$a < 0$** (damped regime), $\operatorname{Re}(\lambda) = a < 0$, so
#   $(0, 0)$ is a globally attracting **stable focus** and all trajectories spiral
#   inward at angular frequency $\omega$.
# - Crossing **$a = 0$** triggers a **supercritical Hopf bifurcation**: $(0, 0)$
#   becomes an **unstable focus** ($\operatorname{Re}(\lambda) = a > 0$) and gives
#   birth to a unique attracting **stable limit cycle** of exact radius
#   $r^* = \sqrt{a}$ and period $T = 2\pi / \omega$.
#
# Let's instantiate both regimes (`a = -0.3` and `a = +0.5` at `omega = 1.0`),
# check exact equilibria and eigenvalues, verify the limit cycle numerically from
# both outside ($r_0 = 1.4$) and inside ($r_0 = 0.08$), and cross-check the Hopf
# point and periodic branch with `bif.continue_equilibria` +
# `bif.continue_limit_cycles`.

# %%
sh_damp = models.SupHopf(a=np.r_[-0.3], omega=np.r_[1.0])
sh_damp.configure()

sh_osc = models.SupHopf(a=np.r_[0.5], omega=np.r_[1.0])
sh_osc.configure()

eq_sh_damp = bif.find_equilibria(sh_damp)[0]
eq_sh_osc = bif.find_equilibria(sh_osc)[0]

print(f"SupHopf (a = -0.3): state = {eq_sh_damp.state}, eigs = {eq_sh_damp.eigenvalues}, type = {eq_sh_damp.stability}")
print(f"SupHopf (a = +0.5): state = {eq_sh_osc.state}, eigs = {eq_sh_osc.eigenvalues}, type = {eq_sh_osc.stability}")

# Integrate damped spiral and inward/outward trajectories onto the limit cycle
sol_sh_damp_1 = integrate_orbit(sh_damp, [1.35, 0.0], (0.0, 20.0), max_step=0.05)
sol_sh_damp_2 = integrate_orbit(sh_damp, [-1.05, 0.95], (0.0, 20.0), max_step=0.05)
sol_sh_in = integrate_orbit(sh_osc, [1.40, 0.0], (0.0, 25.0), max_step=0.05)
sol_sh_out = integrate_orbit(sh_osc, [0.08, 0.0], (0.0, 25.0), max_step=0.05)

# Verify asymptotic radius and period numerically on the last 10 time units
r_exact = np.sqrt(0.5)
T_exact = 2.0 * np.pi / 1.0
r_in = np.hypot(sol_sh_in.y[0, -80:], sol_sh_in.y[1, -80:]).mean()
r_out = np.hypot(sol_sh_out.y[0, -80:], sol_sh_out.y[1, -80:]).mean()

# Measure period from upward zero-crossings of x(t) after transient
mask_ss = sol_sh_in.t > 10.0
t_ss, x_ss = sol_sh_in.t[mask_ss], sol_sh_in.y[0, mask_ss]
cross = np.where((x_ss[:-1] < 0.0) & (x_ss[1:] >= 0.0))[0]
t_cross = [t_ss[i] - x_ss[i] * (t_ss[i + 1] - t_ss[i]) / (x_ss[i + 1] - x_ss[i]) for i in cross]
T_num = float(np.mean(np.diff(t_cross)))

print(f"Limit cycle radius: inward={r_in:.6f}, outward={r_out:.6f}, analytic sqrt(0.5)={r_exact:.6f}")
print(f"Limit cycle period: numerical={T_num:.6f}, analytic 2*pi/omega={T_exact:.6f}")
assert abs(r_in - r_exact) < 1e-4 and abs(r_out - r_exact) < 1e-4
assert abs(T_num - T_exact) < 1e-4

# One-line continuation check of the exact Hopf point and limit-cycle branch
br_sh_eq = bif.continue_equilibria(sh_damp, "a", lim=(-1.0, 1.0))
hb_sh = br_sh_eq.special_points("HB")[0]
br_sh_lc = bif.continue_limit_cycles(sh_damp, hb_sh, lim=(-0.2, 1.0))
order = np.argsort(br_sh_lc.param1)
r_cont = float(np.interp(0.5, br_sh_lc.param1[order], br_sh_lc.u[order, 0]))
T_cont = float(np.interp(0.5, br_sh_lc.param1[order], br_sh_lc.period[order]))
print(f"Continuation check: HB at a = {hb_sh.param1:+.2e} | at a=0.5: max(x)={r_cont:.6f}, T={T_cont:.6f}")

# %% [markdown]
# ## 3. Classic Model 2: Wilson–Cowan Excitatory–Inhibitory Population (`WilsonCowan`)
#
# The Wilson–Cowan model tracks the coarse-grained firing activity of coupled
# excitatory ($E$) and inhibitory ($I$) neural populations:
#
# $$\tau_e \dot{E} = -E + (k_e - r_e E)\,\mathcal{S}_e\!\Big(\alpha_e\big(c_{ee} E - c_{ei} I + P - \theta_e\big)\Big),$$
# $$\tau_i \dot{I} = -I + (k_i - r_i I)\,\mathcal{S}_i\!\Big(\alpha_i\big(c_{ie} E - c_{ii} I + Q - \theta_i\big)\Big),$$
#
# where $\mathcal{S}_\mu(x) = \frac{c_\mu}{1 + e^{-a_\mu (x - b_\mu)}}$ is a
# sigmoidal population transfer function (shifted by $-\mathcal{S}_\mu(0)$ when
# `shift_sigmoid=True`, which pins the quiescent state $(E, I) = (0, 0)$ as an
# exact equilibrium in the original 1972 formulation).
#
# Because recurrent excitation ($c_{ee}$) bends the $E$-nullcline into an **S-shape**
# while feedback inhibition ($c_{ei}, c_{ie}$) bends the $I$-nullcline monotonically
# upward, the same two equations support three iconic cortical regimes:
#
# 1. **Bistability (TVB defaults, $P = 0.0$)** — three nullcline intersections
#    (low-activity stable node, unstable saddle, high-activity stable node)
#    partitioned by the saddle's **separatrix**.
# 2. **Monostable active state (TVB defaults, $P = 0.5$)** — pushing tonic
#    excitatory drive $P$ past the saddle-node fold ($P_{\text{LP}} \approx 0.283$)
#    annihilates the quiescent state and saddle, leaving only the high-activity
#    attractor.
# 3. **Sustained ~20 Hz E–I oscillations (Sanz-Leon et al. 2014 Table 1)** —
#    moderate recurrent excitation paired with crisp delayed inhibition turns the
#    sole intersection into an **unstable focus** enclosed by a ~20 Hz beta limit
#    cycle.
#
# ### 3a. Bistability & Exact Saddle Separatrix ($P = 0.0$)
#
# Let's locate all three equilibria of default `WilsonCowan(P=0.0)`, find the
# saddle-node fold along $P$, and compute the exact **separatrix** (the stable
# manifold $W^s$ of the saddle) by evaluating the C++ `Dual` Jacobian at the
# saddle, taking the eigenvector $v_s$ associated with its negative eigenvalue
# $\lambda_s < 0$, and integrating **backward in time** from
# $u_{\text{saddle}} \pm 10^{-4}\,v_s$.

# %%
wc_bi = models.WilsonCowan(P=np.r_[0.0])
wc_bi.configure()

eqs_wc_bi = sorted(bif.find_equilibria(wc_bi, bounds=[(0.0, 1.0), (0.0, 1.0)]), key=lambda e: e.state[0])
print("WilsonCowan bistable (P = 0.0) equilibria:")
for eq in eqs_wc_bi:
    print(f"  (E*, I*) = ({eq.state[0]:.5f}, {eq.state[1]:.5f}) | "
          f"eigs = {np.round(eq.eigenvalues.real, 5)} ms^-1 | {eq.stability}")

# Exact saddle-node fold location via 1D continuation in P
br_wc_bi = bif.continue_equilibria(wc_bi, "P", lim=(-0.5, 0.8))
lp_wc = br_wc_bi.special_points("LP")[0]
print(f"Saddle-node fold (LP) at P_LP = {lp_wc.param1:.5f}, state = ({lp_wc.state[0]:.4f}, {lp_wc.state[1]:.4f})")

# Exact Jacobian and stable eigenvector at the saddle
saddle = [e for e in eqs_wc_bi if e.stability == "saddle"][0]
p_wc_bi = pack_bif_params(wc_bi)
_, J_sad, _ = _cpp.bifurcation.eval_node_jac("WilsonCowan", saddle.state, p_wc_bi)
evals_s, evecs_s = np.linalg.eig(J_sad)
idx_stable = int(np.argmin(evals_s.real))
v_stable = evecs_s[:, idx_stable].real
v_stable /= np.linalg.norm(v_stable)
print(f"Saddle stable eigenvalue = {evals_s[idx_stable].real:.5f} ms^-1, unit eigenvector v_s = {np.round(v_stable, 4)}")

# Trace both branches of the separatrix by backward integration until box boundary
def _box_event(_t, y):
    return min(y[0] + 0.03, 0.65 - y[0], y[1] + 0.02, 0.42 - y[1])
_box_event.terminal = True

sep_neg = integrate_orbit(wc_bi, saddle.state - 1e-4 * v_stable, (0.0, 200.0),
                          max_step=0.4, backward=True, events=_box_event)
sep_pos = integrate_orbit(wc_bi, saddle.state + 1e-4 * v_stable, (0.0, 200.0),
                          max_step=0.4, backward=True, events=_box_event)
separatrix = np.hstack([sep_neg.y[:, ::-1], saddle.state[:, None], sep_pos.y])

# Verify trajectories on opposite sides of the separatrix land on opposite attractors
ic_low_basin = [[0.14, 0.14], [0.15, 0.02], [0.23, 0.34]]
ic_high_basin = [[0.23, 0.11], [0.20, 0.02], [0.58, 0.05], [0.33, 0.34]]
sols_bi_low = [integrate_orbit(wc_bi, y0, (0.0, 200.0), max_step=0.5) for y0 in ic_low_basin]
sols_bi_high = [integrate_orbit(wc_bi, y0, (0.0, 200.0), max_step=0.5) for y0 in ic_high_basin]

for y0, s in zip(ic_low_basin, sols_bi_low):
    assert np.linalg.norm(s.y[:, -1] - eqs_wc_bi[0].state) < 1e-3
for y0, s in zip(ic_high_basin, sols_bi_high):
    assert np.linalg.norm(s.y[:, -1] - eqs_wc_bi[2].state) < 1e-3
print("Basin verification passed: all left-of-separatrix orbits -> low node, all right-of-separatrix -> high node.")

# %% [markdown]
# ### 3b. Monostable Active State Past the Saddle-Node Fold ($P = 0.5$)
#
# Increasing tonic excitatory input to $P = 0.5 > P_{\text{LP}} \approx 0.283$
# lifts the $E$-nullcline above the lower bend of the $I$-nullcline. The low
# quiescent node and the saddle coalesce and disappear, so the entire phase plane
# now drains into the single high-activity equilibrium.

# %%
wc_mono = models.WilsonCowan(P=np.r_[0.5])
wc_mono.configure()

eqs_wc_mono = bif.find_equilibria(wc_mono, bounds=[(0.0, 1.0), (0.0, 1.0)])
print("WilsonCowan monostable (P = 0.5) equilibria:")
for eq in eqs_wc_mono:
    print(f"  (E*, I*) = ({eq.state[0]:.5f}, {eq.state[1]:.5f}) | "
          f"eigs = {np.round(eq.eigenvalues.real, 5)} ms^-1 | {eq.stability}")
assert len(eqs_wc_mono) == 1 and eqs_wc_mono[0].stability == "stable_node"

ic_mono = [[0.01, 0.01], [0.30, 0.39], [0.60, 0.04], [0.58, 0.38]]
sols_mono = [integrate_orbit(wc_mono, y0, (0.0, 200.0), max_step=0.5) for y0 in ic_mono]

# %% [markdown]
# ### 3c. Sustained E–I Oscillations (Sanz-Leon et al. 2014 Table 1)
#
# Finally, we configure `WilsonCowan` with the classic oscillatory parameter set
# from **Sanz-Leon et al. (2014), Table 1** (documented in the `WilsonCowan`
# docstring, reproducing Daffertshofer & van Wijk 2011 Fig. A1 at a physiological
# ~20 Hz beta rhythm). Here `shift_sigmoid=False` and stronger $E \to I$ feedback
# turn the unique equilibrium into an **unstable focus** surrounded by a large,
# attracting limit cycle.

# %%
wc_osc = models.WilsonCowan(
    c_ee=np.r_[10.0], c_ei=np.r_[6.0], c_ie=np.r_[10.0], c_ii=np.r_[1.0],
    k_e=np.r_[1.0], k_i=np.r_[1.0], r_e=np.r_[0.0], r_i=np.r_[0.0],
    tau_e=np.r_[10.0], tau_i=np.r_[10.0],
    a_e=np.r_[1.0], a_i=np.r_[1.0], b_e=np.r_[0.0], b_i=np.r_[0.0],
    theta_e=np.r_[2.0], theta_i=np.r_[3.5],
    alpha_e=np.r_[1.2], alpha_i=np.r_[2.0],
    shift_sigmoid=np.r_[False],
    P=np.r_[0.5], Q=np.r_[0.0],
)
wc_osc.configure()

eq_wc_osc = bif.find_equilibria(wc_osc, bounds=[(0.0, 1.0), (0.0, 1.0)])[0]
f_lin_hz = abs(eq_wc_osc.eigenvalues[0].imag) / (2.0 * np.pi) * 1000.0
print(f"WilsonCowan oscillatory equilibrium: (E*, I*) = ({eq_wc_osc.state[0]:.5f}, {eq_wc_osc.state[1]:.5f})")
print(f"  eigs = {eq_wc_osc.eigenvalues[0]:.5f}, {eq_wc_osc.eigenvalues[1]:.5f} ms^-1 | {eq_wc_osc.stability}")
print(f"  linear frequency at unstable focus = {f_lin_hz:.2f} Hz")
assert eq_wc_osc.stability == "unstable_focus"

# Integrate from inside (near unstable focus) and outside the limit cycle
sol_wc_out = integrate_orbit(wc_osc, [0.90, 0.10], (0.0, 450.0), max_step=0.2)
sol_wc_in = integrate_orbit(wc_osc, eq_wc_osc.state + np.array([0.02, 0.0]), (0.0, 450.0), max_step=0.2)

# Measure exact nonlinear limit-cycle period and frequency on steady-state segment
mask_wc = sol_wc_out.t > 200.0
t_wc, E_wc, I_wc = sol_wc_out.t[mask_wc], sol_wc_out.y[0, mask_wc], sol_wc_out.y[1, mask_wc]
mid_E = 0.5 * (E_wc.max() + E_wc.min())
c_idx = np.where((E_wc[:-1] < mid_E) & (E_wc[1:] >= mid_E))[0]
t_up = [t_wc[i] + (mid_E - E_wc[i]) / (E_wc[i + 1] - E_wc[i]) * (t_wc[i + 1] - t_wc[i]) for i in c_idx]
period_wc_ms = float(np.mean(np.diff(t_up)))
freq_wc_hz = 1000.0 / period_wc_ms
print(f"Nonlinear E-I limit cycle: period T = {period_wc_ms:.3f} ms, frequency f = {freq_wc_hz:.2f} Hz")
print(f"  oscillation range: E in [{E_wc.min():.4f}, {E_wc.max():.4f}], I in [{I_wc.min():.4f}, {I_wc.max():.4f}]")

# %% [markdown]
# ## 4. Unified Comparative Figure
#
# Let's assemble a single 2 × 3 figure comparing both models side-by-side and
# save it to `figures/phase_plane_classic_models.png`:
#
# - **Top row (`SupHopf`, $\omega = 1.0$)**: **(a)** damped focus ($a = -0.3$),
#   **(b)** supercritical limit cycle ($a = +0.5$) with analytic circle
#   $r = \sqrt{a}$, and **(c)** time-series comparison $x(t)$.
# - **Bottom row (`WilsonCowan`)**: **(d)** bistable regime ($P = 0.0$) with the
#   exact saddle separatrix $W^s$ and two color-coded basins, **(e)** monostable
#   active state ($P = 0.5$, past $P_{\text{LP}} \approx 0.283$), and **(f)**
#   sustained ~20 Hz E–I limit cycle (Sanz-Leon et al. 2014) with a time-series
#   inset.

# %%
fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
plt.subplots_adjust(left=0.055, right=0.985, bottom=0.10, top=0.90, wspace=0.28, hspace=0.34)

# --- (a) SupHopf damped focus (a = -0.3) ---
ax = axes[0, 0]
plot_phase_portrait(
    ax, sh_damp, (-1.55, 1.55), (-1.55, 1.55),
    trajectories=[
        dict(y=sol_sh_damp_1.y, color="#1B2A4A", lw=1.6, arrow_frac=0.08),
        dict(y=sol_sh_damp_2.y, color="#4C72B0", lw=1.4, arrow_frac=0.08),
    ],
)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("(a) SupHopf: Damped Focus ($a = -0.3$)", fontsize=10.5)
ax.text(0.04, 0.05, r"$\lambda = -0.3 \pm 1.0\,i$", transform=ax.transAxes,
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))

# --- (b) SupHopf limit cycle (a = +0.5) ---
ax = axes[0, 1]
plot_phase_portrait(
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
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("(b) SupHopf: Limit Cycle ($a = +0.5$)", fontsize=10.5)
ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

# --- (c) SupHopf time series x(t) ---
ax = axes[0, 2]
ax.plot(sol_sh_damp_1.t, sol_sh_damp_1.y[0], color="#4C72B0", lw=1.7, ls="-",
        label=r"Damped ($a=-0.3$, $r_0=1.35$)")
ax.plot(sol_sh_in.t, sol_sh_in.y[0], color="#1B2A4A", lw=1.8,
        label=r"LC inward ($a=+0.5$, $r_0=1.4$)")
ax.plot(sol_sh_out.t, sol_sh_out.y[0], color="#009E73", lw=1.6, ls="-.",
        label=r"LC outward ($a=+0.5$, $r_0=0.08$)")
ax.axhline(r_exact, color="#CC79A7", ls="--", lw=1.1, alpha=0.85, label=r"$\pm\sqrt{a} \approx \pm 0.707$")
ax.axhline(-r_exact, color="#CC79A7", ls="--", lw=1.1, alpha=0.85)
ax.set_xlim(0.0, 18.0)
ax.set_ylim(-1.45, 1.55)
ax.set_xlabel("Time $t$")
ax.set_ylabel("$x(t)$")
ax.set_title("(c) SupHopf: Relaxation vs. Oscillation", fontsize=10.5)
ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
ax.grid(alpha=0.25, lw=0.6)

# --- (d) Wilson-Cowan bistable (P = 0.0) with exact separatrix ---
ax = axes[1, 0]
trajs_bi = (
    [dict(y=s.y, color="#3B6EA5", lw=1.45, arrow_frac=0.14) for s in sols_bi_low]
    + [dict(y=s.y, color="#1B2A4A", lw=1.45, arrow_frac=0.14) for s in sols_bi_high]
)
plot_phase_portrait(ax, wc_bi, (-0.03, 0.65), (-0.02, 0.42),
                    trajectories=trajs_bi, eq_bounds=[(0.0, 1.0), (0.0, 1.0)])
ax.plot(separatrix[0], separatrix[1], color="#CC79A7", ls="--", lw=2.2,
        label=r"Separatrix $W^s$", zorder=7)
ax.text(0.015, 0.352, "Low-activity\nbasin", fontsize=7.8, color="#3B6EA5", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
ax.text(0.505, 0.018, "High-activity\nbasin", fontsize=7.8, color="#1B2A4A", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
ax.set_xlabel("Excitatory activity $E$")
ax.set_ylabel("Inhibitory activity $I$")
ax.set_title("(d) Wilson–Cowan: Bistable ($P = 0.0$)", fontsize=10.5)
ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

# --- (e) Wilson-Cowan monostable active (P = 0.5) ---
ax = axes[1, 1]
plot_phase_portrait(
    ax, wc_mono, (-0.03, 0.65), (-0.02, 0.42),
    trajectories=[dict(y=s.y, color="#1B2A4A", lw=1.5, arrow_frac=0.12) for s in sols_mono],
    eq_bounds=[(0.0, 1.0), (0.0, 1.0)],
)
ax.text(0.04, 0.85, r"Past fold $P_{\mathrm{LP}} \approx 0.283$" + "\n(single active attractor)",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92))
ax.set_xlabel("Excitatory activity $E$")
ax.set_ylabel("Inhibitory activity $I$")
ax.set_title("(e) Wilson–Cowan: Monostable Active ($P = 0.5$)", fontsize=10.5)

# --- (f) Wilson-Cowan oscillatory (Sanz-Leon 2014 Table 1, ~20 Hz) ---
ax = axes[1, 2]
plot_phase_portrait(
    ax, wc_osc, (-0.02, 1.02), (-0.02, 1.05),
    trajectories=[
        dict(y=sol_wc_out.y, color="#1B2A4A", lw=1.6, arrow_frac=0.05),
        dict(y=sol_wc_in.y, color="#009E73", lw=1.35, arrow_frac=0.22),
    ],
    eq_bounds=[(0.0, 1.0), (0.0, 1.0)],
)
ax.set_xlabel("Excitatory activity $E$")
ax.set_ylabel("Inhibitory activity $I$")
ax.set_title("(f) Wilson–Cowan: Oscillatory (Sanz-Leon 2014)", fontsize=10.5)
ax.text(0.03, 0.87, f"$f = {freq_wc_hz:.1f}$ Hz\n($T = {period_wc_ms:.1f}$ ms)",
        transform=ax.transAxes, fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92))

# Compact time-series inset in bottom-right corner of (f)
ax_ins = ax.inset_axes([0.57, 0.12, 0.40, 0.27])
t_rel = t_wc - t_wc[0]
win = t_rel <= 120.0
ax_ins.plot(t_rel[win], E_wc[win], color="#0072B2", lw=1.3, label="$E$")
ax_ins.plot(t_rel[win], I_wc[win], color="#D55E00", lw=1.3, label="$I$")
ax_ins.set_xlim(0.0, 120.0)
ax_ins.set_ylim(0.08, 1.16)
ax_ins.set_yticks([0.25, 0.5, 0.75])
ax_ins.set_xlabel("$t$ (ms)", fontsize=6.8, labelpad=1)
ax_ins.tick_params(labelsize=6.6, length=2, pad=1.5)
ax_ins.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2, handlelength=1.1, columnspacing=0.6)
ax_ins.patch.set_alpha(0.94)

# Shared figure-level legend for nullclines and equilibrium classifications
legend_handles = [
    Line2D([0], [0], color="#0072B2", lw=2.0, label=r"1st nullcline ($\dot{x}=0$ / $\dot{E}=0$)"),
    Line2D([0], [0], color="#D55E00", lw=2.0, label=r"2nd nullcline ($\dot{y}=0$ / $\dot{I}=0$)"),
    Line2D([0], [0], linestyle="none", label="Stable node", **_EQ_STYLES["stable_node"]),
    Line2D([0], [0], linestyle="none", label="Stable focus", **_EQ_STYLES["stable_focus"]),
    Line2D([0], [0], linestyle="none", label="Saddle", **_EQ_STYLES["saddle"]),
    Line2D([0], [0], linestyle="none", label="Unstable focus", **_EQ_STYLES["unstable_focus"]),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=6, fontsize=8.4,
           frameon=True, facecolor="white", edgecolor="#dddddd", bbox_to_anchor=(0.52, 0.008))
fig.suptitle("Phase-Plane Portraits of Classic 2D Neural Mass Models in TVB",
             fontsize=13.0, fontweight="bold", y=0.965)

fig.savefig(_FIG_DIR / "phase_plane_classic_models.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Interactive Client-Side WASM Explorer (`tvb.simulator.plot.phase_plane`)
#
# Static portraits are ideal for publications and automated verification, while
# exploratory parameter tuning is much faster interactively. TVB's
# `tvb.simulator.plot.phase_plane` embeds the **same compiled C++ neural mass
# kernels inside a client-side WebAssembly module**, rendering 60 FPS nullclines,
# equilibria, vector fields, clickable trajectories, and live parameter sliders
# directly in JupyterLab, VS Code, or JupyterLite—with zero Python round-trips
# during slider drags.
#
# Let's inspect `from_tvb_model(wc_osc)`, build figure-mode widgets for both
# `SupHopf` and `WilsonCowan`, demonstrate parameter round-tripping back into the
# Python model with `apply_to_model()`, and export a self-contained offline HTML
# bundle with `to_standalone_html(..., include_wasm=True)`.

# %%
spec_wc = from_tvb_model(wc_osc)
print("ModelSpec inspection for WilsonCowan:")
print("  tvb_model_id :", spec_wc.tvb_model_id, f"(is_tvb_wasm={spec_wc.is_tvb_wasm})")
print("  state_vars   :", spec_wc.state_vars)
print("  param_order  :", spec_wc.param_order[:10], f"... ({len(spec_wc.param_order)} total)")
print("  bounds       :", spec_wc.bounds)

w_sh = phase_plane(sh_osc, presentation="figure")
w_wc = phase_plane(wc_osc, presentation="figure")
print(f"\nCreated interactive WASM widgets: SupHopf ({len(w_sh.params)} params), WilsonCowan ({len(w_wc.params)} params)")

# Demonstrate slider -> Python TVB model parameter round-trip
orig_P = float(wc_osc.P[0])
w_wc.params = {**w_wc.params, "P": 0.75}
w_wc.apply_to_model()
print(f"Round-trip apply_to_model(): wc_osc.P updated {orig_P:.2f} -> {float(wc_osc.P[0]):.2f}")
assert np.isclose(wc_osc.P[0], 0.75)

# Restore original oscillatory parameter P = 0.5
w_wc.params = {**w_wc.params, "P": orig_P}
w_wc.apply_to_model()
assert np.isclose(wc_osc.P[0], orig_P)

# Offline single-file HTML export (using TemporaryDirectory so demos/ stays clean)
with tempfile.TemporaryDirectory() as tmpdir:
    html_path = pathlib.Path(tmpdir) / "wilson_cowan_explorer.html"
    w_wc.to_standalone_html(html_path, include_wasm=True)
    size_mb = html_path.stat().st_size / (1024 * 1024)
    print(f"Standalone offline HTML (with embedded WASM): {html_path.name} ({size_mb:.2f} MB)")

print("\nTip: In an interactive JupyterLab or JupyterLite session, evaluate `w_sh` or `w_wc` "
      "as the last line of a cell to render the live 60 FPS WASM phase-plane explorer.")

# %% [markdown]
# ## 6. Summary & Practical Takeaways
#
# - **Read stability directly from nullclines & eigenvalues**: `bif.find_equilibria`
#   combines multi-start Newton search with exact forward-mode `Dual<double>`
#   Jacobians (`_cpp.bifurcation`), cleanly separating stable nodes, stable foci,
#   saddles, and unstable foci without finite-difference tuning.
# - **Supercritical Hopf (`SupHopf`)**: serves as the canonical benchmark for
#   oscillatory onset—the origin switches stability at $a = 0$ ($\lambda = a \pm
#   i\omega$) and spawns a stable limit cycle of exact radius $r = \sqrt{a}$ and
#   period $T = 2\pi / \omega$, confirmed by both trajectory integration and
#   `bif.continue_limit_cycles`.
# - **Wilson–Cowan (`WilsonCowan`)**: small changes in tonic drive $P$ or E–I
#   coupling geometry switch the same 2D equations between **bistability**
#   (partitioned by the saddle's backward-integrated stable manifold $W^s$),
#   **monostable activation** (above the fold $P_{\text{LP}} \approx 0.283$), and
#   **~21 Hz E–I beta oscillations** (Sanz-Leon et al. 2014 Table 1).
# - **Seamless static-to-interactive workflow**: explore parameter regimes live at
#   60 FPS with `phase_plane(model, presentation="figure")`, write tuned values
#   straight back into your TVB `Model` with `apply_to_model()`, or share an
#   offline browser demo with `to_standalone_html(..., include_wasm=True)`.
