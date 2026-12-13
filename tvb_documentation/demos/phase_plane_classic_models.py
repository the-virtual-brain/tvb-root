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
# Before coupling dozens of brain regions into a whole-brain network, it pays
# to understand the local **single-node phase portrait** of the neural mass
# model you are simulating. Two-dimensional models such as the supercritical Hopf
# oscillator (`SupHopf`) and the Wilson–Cowan excitatory–inhibitory population
# (`WilsonCowan`) let you read off every qualitative regime directly from the
# $(x, y)$ or $(E, I)$ plane: damped relaxation, bistable switching across a
# separatrix, saddle-node ignition, and self-sustained limit-cycle oscillations.
#
# In TVB, exact forward-mode `Dual<double>` Jacobians (`_cpp.bifurcation`),
# equilibrium and periodic-orbit continuation (`tvb.simulator.bifurcation`),
# and the client-side WebAssembly explorer (`tvb.simulator.plot.phase_plane`)
# all evaluate the **same compiled C++ model equations**.
#
# **Workflow for your own 2D model**
#
# 1. Configure your `tvb.simulator.models.Model` instance (`model.configure()`).
# 2. Solve for all equilibria and their eigenvalues with `bif.find_equilibria(model)`.
# 3. Inspect nullclines, trajectories, and equilibrium markers on static 2D
#    portraits (`bh.plot_phase_portrait_2d`), then sweep parameters continuously
#    across thresholds (`bif.continue_equilibria` / `bif.continue_limit_cycles`).
# 4. Explore parameter changes interactively at 60 FPS with `phase_plane(model)`.

# %% [markdown]
# ## 1. Anatomy of a 2D Phase Portrait & Imports
#
# For a two-dimensional autonomous ODE $\dot{u}_1 = f_1(u_1, u_2)$,
# $\dot{u}_2 = f_2(u_1, u_2)$, five geometric objects organize the flow:
#
# 1. **Vector field** $(f_1, f_2)$: tangent directions of trajectories across state space.
# 2. **Nullclines**: $f_1(u_1, u_2) = 0$ (vertical flow) and $f_2(u_1, u_2) = 0$
#    (horizontal flow); component signs change wherever a trajectory crosses a nullcline.
# 3. **Equilibria** $u^*$: intersections of both nullclines where $f_1 = f_2 = 0$.
# 4. **Linear stability from Jacobian eigenvalues** $\lambda_{1,2}$:
#    - **Stable node**: real $\lambda_1, \lambda_2 < 0$ (exponential attraction).
#    - **Stable focus**: complex $\alpha \pm i\beta$ with $\alpha < 0$ (damped inward spiral).
#    - **Unstable focus**: $\alpha > 0, \beta \neq 0$ (outward spiral, often inside a limit cycle).
#    - **Saddle**: real $\lambda_1 > 0 > \lambda_2$.
# 5. **Invariant sets**: **limit cycles** (isolated periodic orbits) and
#    **separatrices** (stable manifolds $W^s$ of saddles separating distinct basins).
#
# Below we import TVB's models, headless continuation module (`bif`),
# interactive WASM explorer (`phase_plane`), and shared demo helpers (`bh`,
# located in `tvb_documentation/demos/bifurcation_helpers.py`).

# %%
import pathlib
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="tvb")

import matplotlib.pyplot as plt
import numpy as np

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.plot.phase_plane import from_tvb_model, phase_plane

for _p in (pathlib.Path("."), pathlib.Path("tvb_documentation/demos"), pathlib.Path("demos")):
    if (_p / "bifurcation_helpers.py").is_file() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import bifurcation_helpers as bh

FIG_DIR = bh.figures_dir()

# %% [markdown]
# ## 2. Supercritical Hopf Model (`SupHopf`)
#
# TVB's `SupHopf` implements the normal form of a supercritical Andronov–Hopf
# bifurcation (Stuart–Landau oscillator):
#
# $$\dot{x} = (a - x^2 - y^2)\,x - \omega y, \qquad \dot{y} = (a - x^2 - y^2)\,y + \omega x.$$
#
# In polar coordinates ($x = r\cos\theta$, $y = r\sin\theta$), $\dot{r} = (a - r^2)r$
# and $\dot{\theta} = \omega$:
# - For **$a < 0$**, the origin $(0, 0)$ is a **stable focus** ($\lambda = a \pm i\omega$).
# - Crossing **$a = 0$** turns $(0, 0)$ into an **unstable focus** and spawns
#   a stable limit cycle of exact radius $r^* = \sqrt{a}$ and period $T = 2\pi/\omega$.
#
# Let's instantiate `SupHopf` on both sides of $a = 0$ (`a = -0.3` and `a = +0.5`,
# $\omega = 1.0$) and check their equilibria with `bif.find_equilibria`.

# %%
sh_damp = models.SupHopf(a=np.r_[-0.3], omega=np.r_[1.0])
sh_damp.configure()

sh_osc = models.SupHopf(a=np.r_[0.5], omega=np.r_[1.0])
sh_osc.configure()

eq_sh_damp = bif.find_equilibria(sh_damp)
eq_sh_osc = bif.find_equilibria(sh_osc)

bh.print_equilibria(eq_sh_damp, title="SupHopf (a = -0.3):")
bh.print_equilibria(eq_sh_osc, title="SupHopf (a = +0.5):")

# %% [markdown]
# Next, let's integrate trajectories from different initial conditions using
# `bh.integrate_single_node`, verify convergence onto the analytical radius
# $r^* = \sqrt{0.5}$ and period $T = 2\pi/\omega$, and plot the side-by-side phase
# portraits with `bh.plot_phase_portrait_2d`.
#
# **Tip for your own model:** Always initialize trajectories both *inside* and
# *outside* a suspected limit cycle (as `r_0 = 0.08` and `r_0 = 1.4` below) to confirm
# true orbital attraction.

# %%
sol_sh_d1 = bh.integrate_single_node(sh_damp, [1.35, 0.0], (0.0, 20.0), max_step=0.05)
sol_sh_d2 = bh.integrate_single_node(sh_damp, [-1.05, 0.95], (0.0, 20.0), max_step=0.05)
sol_sh_in = bh.integrate_single_node(sh_osc, [1.40, 0.0], (0.0, 25.0), max_step=0.05)
sol_sh_out = bh.integrate_single_node(sh_osc, [0.08, 0.0], (0.0, 25.0), max_step=0.05)

r_exact = np.sqrt(0.5)
T_exact = 2.0 * np.pi
r_in = float(np.hypot(sol_sh_in.y[0, -80:], sol_sh_in.y[1, -80:]).mean())
r_out = float(np.hypot(sol_sh_out.y[0, -80:], sol_sh_out.y[1, -80:]).mean())
T_num, _, _ = bh.measure_cycle_period_upward(sol_sh_in.t, sol_sh_in.y[0], t_burn=10.0)

assert abs(r_in - r_exact) < 1e-4 and abs(r_out - r_exact) < 1e-4
assert abs(T_num - T_exact) < 1e-4
print(f"Radius inward={r_in:.5f}, outward={r_out:.5f} (exact {r_exact:.5f}); T={T_num:.5f} (exact {T_exact:.5f})")

fig_sh, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
bh.plot_phase_portrait_2d(ax1, sh_damp, (-1.55, 1.55), (-1.55, 1.55),
                          trajectories=[dict(y=sol_sh_d1.y, color="#1B2A4A"), dict(y=sol_sh_d2.y, color="#4C72B0")])
ax1.set(aspect="equal", xlabel="$x$", ylabel="$y$", title="SupHopf Damped Focus ($a = -0.3$)")

bh.plot_phase_portrait_2d(ax2, sh_osc, (-1.55, 1.55), (-1.55, 1.55),
                          trajectories=[dict(y=sol_sh_in.y, color="#1B2A4A"), dict(y=sol_sh_out.y, color="#009E73")])
ax2.set(aspect="equal", xlabel="$x$", ylabel="$y$", title="SupHopf Limit Cycle ($a = +0.5$)")
fig_sh.tight_layout()
plt.show()
plt.close(fig_sh)

# %% [markdown]
# We can also track the bifurcation in two calls with `bif.continue_equilibria`
# and `bif.continue_limit_cycles` to pinpoint $a_{\mathrm{HB}} = 0$ and verify
# amplitude/period growth continuously:

# %%
br_sh_eq = bif.continue_equilibria(sh_damp, "a", lim=(-1.0, 1.0))
hb_sh = br_sh_eq.special_points("HB")[0]
br_sh_lc = bif.continue_limit_cycles(sh_damp, hb_sh, lim=(-0.2, 1.0))

order = np.argsort(br_sh_lc.param1)
r_cont = float(np.interp(0.5, br_sh_lc.param1[order], br_sh_lc.u[order, 0]))
T_cont = float(np.interp(0.5, br_sh_lc.param1[order], br_sh_lc.period[order]))
print(f"HB detected at a = {hb_sh.param1:+.2e} | at a=0.5: max(x)={r_cont:.6f}, T={T_cont:.6f}")

# %% [markdown]
# ## 3. Wilson–Cowan Excitatory–Inhibitory Population (`WilsonCowan`)
#
# The `WilsonCowan` equations evolve coarse-grained excitatory ($E$) and
# inhibitory ($I$) population activities:
#
# $$\tau_e \dot{E} = -E + (k_e - r_e E)\,\mathcal{S}_e\!\Big(\alpha_e\big(c_{ee} E - c_{ei} I + P - \theta_e\big)\Big),$$
# $$\tau_i \dot{I} = -I + (k_i - r_i I)\,\mathcal{S}_i\!\Big(\alpha_i\big(c_{ie} E - c_{ii} I + Q - \theta_i\big)\Big).$$
#
# Because recurrent excitation ($c_{ee}$) bends the $E$-nullcline into an
# **S-shape**, changing tonic drive $P$ or inhibitory coupling moves the model
# through three classic regimes:
# 1. **Bistable (`P = 0.0`, TVB defaults)** — low- and high-activity stable nodes
#    separated by a saddle's **separatrix** $W^s$.
# 2. **Monostable active (`P = 0.5`, TVB defaults)** — raising $P$ past the
#    saddle-node fold ($P_{\mathrm{LP}} \approx 0.283$) annihilates the lower
#    quiescent node and saddle.
# 3. **Sustained ~21 Hz oscillations (Sanz-Leon et al. 2014 Table 1)** — strong
#    E–I feedback turns the unique equilibrium into an **unstable focus** inside
#    a physiological beta limit cycle.
#
# ### 3a. Bistability, 1D Fold Continuation, and Exact Saddle Separatrix (`P = 0.0`)
#
# To compute the exact separatrix $W^s$ dividing the low- and high-activity basins,
# `bh.compute_saddle_separatrix` queries the exact saddle Jacobian via `_cpp.bifurcation`,
# takes the eigenvector of its negative eigenvalue $\lambda_s < 0$, and integrates
# backward in time from both sides of the saddle. Passing `bounds=[(0, 1), (0, 1)]`
# to `find_equilibria` keeps multi-start Newton search focused in the physiological domain.

# %%
wc_bi = models.WilsonCowan(P=np.r_[0.0])
wc_bi.configure()

eqs_wc_bi = sorted(bif.find_equilibria(wc_bi, bounds=[(0.0, 1.0), (0.0, 1.0)]), key=lambda e: e.state[0])
bh.print_equilibria(eqs_wc_bi, title="WilsonCowan bistable (P = 0.0) equilibria:")

# Trace 1D equilibria in P to find the exact saddle-node fold P_LP
br_wc_bi = bif.continue_equilibria(wc_bi, "P", lim=(-0.5, 0.8))
lp_wc = br_wc_bi.special_points("LP")[0]
print(f"\nSaddle-node fold (LP) at P_LP = {lp_wc.param1:.5f}")

# Trace both branches of the saddle stable manifold W^s
saddle = [e for e in eqs_wc_bi if e.stability == "saddle"][0]
separatrix, lam_s, _ = bh.compute_saddle_separatrix(
    wc_bi, saddle, bounds=(-0.03, 0.65, -0.02, 0.42), max_step=0.4
)
print(f"Saddle stable eigenvalue lambda_s = {lam_s:.5f} ms^-1")

# %% [markdown]
# Let's verify trajectories started on opposite sides of the separatrix land on
# opposite attractors, and plot the 1D `P` bifurcation diagram (`bif.plot_diagram`)
# next to the 2D separatrix portrait. Visualizing both together shows immediately
# why pushing $P > P_{\mathrm{LP}} \approx 0.283$ destroys bistability.

# %%
ic_low = [[0.14, 0.14], [0.15, 0.02], [0.23, 0.34]]
ic_high = [[0.23, 0.11], [0.20, 0.02], [0.58, 0.05], [0.33, 0.34]]
sols_bi_low = [bh.integrate_single_node(wc_bi, y0, (0.0, 200.0), max_step=0.5) for y0 in ic_low]
sols_bi_high = [bh.integrate_single_node(wc_bi, y0, (0.0, 200.0), max_step=0.5) for y0 in ic_high]

for s in sols_bi_low:
    assert np.linalg.norm(s.y[:, -1] - eqs_wc_bi[0].state) < 1e-3
for s in sols_bi_high:
    assert np.linalg.norm(s.y[:, -1] - eqs_wc_bi[2].state) < 1e-3

fig_wc1, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.2, 4.1))
bif.plot_diagram([br_wc_bi], observable="E", ax=ax_l, title="1D Continuation Across P (Saddle-Node Folds)")
ax_l.axvline(0.0, color="#666666", ls=":", label="P = 0.0 (bistable)")
ax_l.axvline(0.5, color="#009E73", ls=":", label="P = 0.5 (monostable)")
ax_l.set_xlim(-0.2, 0.7)
ax_l.legend(loc="lower right", fontsize=8.0)

trajs_bi = (
    [dict(y=s.y, color="#3B6EA5", lw=1.4, arrow_frac=0.14) for s in sols_bi_low]
    + [dict(y=s.y, color="#1B2A4A", lw=1.4, arrow_frac=0.14) for s in sols_bi_high]
)
bh.plot_phase_portrait_2d(ax_r, wc_bi, (-0.03, 0.65), (-0.02, 0.42),
                          trajectories=trajs_bi, separatrix=separatrix, eq_bounds=[(0.0, 1.0), (0.0, 1.0)])
ax_r.set(xlabel="$E$", ylabel="$I$", title="Bistable Basins & Separatrix ($P = 0.0$)")
ax_r.legend(loc="upper right", fontsize=8.0)
fig_wc1.tight_layout()
plt.show()
plt.close(fig_wc1)

# %% [markdown]
# ### 3b. Monostable Active (`P = 0.5`) and ~21 Hz Oscillatory Regimes
#
# Next we configure `wc_mono` (`P = 0.5`, past the fold) and the oscillatory
# `wc_osc` preset from Sanz-Leon et al. (2014) Table 1 (`bh.make_oscillatory_wilson_cowan`),
# verify their equilibria and limit-cycle frequency, and inspect the ~21 Hz
# oscillatory portrait plus time trace.

# %%
wc_mono = models.WilsonCowan(P=np.r_[0.5])
wc_mono.configure()
eqs_wc_mono = bif.find_equilibria(wc_mono, bounds=[(0.0, 1.0), (0.0, 1.0)])
assert len(eqs_wc_mono) == 1 and eqs_wc_mono[0].stability == "stable_node"
sols_mono = [bh.integrate_single_node(wc_mono, y0, (0.0, 200.0), max_step=0.5)
             for y0 in [[0.01, 0.01], [0.30, 0.39], [0.60, 0.04], [0.58, 0.38]]]

wc_osc = bh.make_oscillatory_wilson_cowan(p_drive=0.5)
eq_wc_osc = bif.find_equilibria(wc_osc, bounds=[(0.0, 1.0), (0.0, 1.0)])[0]
assert eq_wc_osc.stability == "unstable_focus"

sol_wc_out = bh.integrate_single_node(wc_osc, [0.90, 0.10], (0.0, 450.0), max_step=0.2)
sol_wc_in = bh.integrate_single_node(wc_osc, eq_wc_osc.state + np.array([0.02, 0.0]), (0.0, 450.0), max_step=0.2)
period_wc_ms, freq_wc_hz, _ = bh.measure_cycle_period_upward(sol_wc_out.t, sol_wc_out.y[0], t_burn=200.0)
print(f"Oscillatory E-I cycle: T = {period_wc_ms:.3f} ms, f = {freq_wc_hz:.2f} Hz")

fig_osc, (ax_pp, ax_ts) = plt.subplots(1, 2, figsize=(10.5, 3.9))
bh.plot_phase_portrait_2d(
    ax_pp, wc_osc, (-0.02, 1.02), (-0.02, 1.05),
    trajectories=[dict(y=sol_wc_out.y, color="#1B2A4A", arrow_frac=0.05),
                  dict(y=sol_wc_in.y, color="#009E73", arrow_frac=0.22)],
    eq_bounds=[(0.0, 1.0), (0.0, 1.0)],
)
ax_pp.set(xlabel="$E$", ylabel="$I$", title=f"Wilson–Cowan Limit Cycle ($f={freq_wc_hz:.1f}$ Hz)")

m_ss = (sol_wc_out.t >= 200.0) & (sol_wc_out.t <= 360.0)
ax_ts.plot(sol_wc_out.t[m_ss] - 200.0, sol_wc_out.y[0, m_ss], color="#0072B2", lw=1.8, label="$E(t)$")
ax_ts.plot(sol_wc_out.t[m_ss] - 200.0, sol_wc_out.y[1, m_ss], color="#D55E00", lw=1.8, label="$I(t)$")
ax_ts.set(xlabel="Time (post-transient, ms)", ylabel="Activity", title="Asymptotic E–I Beta Rhythm")
ax_ts.legend(loc="upper right")
ax_ts.grid(alpha=0.22)
fig_osc.tight_layout()
plt.show()
plt.close(fig_osc)

# %% [markdown]
# ## 4. Comparative 2×3 Overview Figure
#
# Calling `bh.plot_classic_models_overview` brings all six views (`SupHopf`
# damped vs oscillatory + time series, and `WilsonCowan` bistable vs monostable
# vs oscillatory) together into `figures/phase_plane_classic_models.png`.

# %%
fig_overview = bh.plot_classic_models_overview(
    sh_damp, sh_osc, sol_sh_d1, sol_sh_d2, sol_sh_in, sol_sh_out,
    wc_bi, sols_bi_low, sols_bi_high, separatrix,
    wc_mono, sols_mono, wc_osc, sol_wc_out, sol_wc_in,
    FIG_DIR / "phase_plane_classic_models.png",
)
plt.show()
plt.close(fig_overview)

# %% [markdown]
# ## 5. Interactive Client-Side WASM Explorer (`tvb.simulator.plot.phase_plane`)
#
# For interactive exploration in JupyterLab, VS Code, or JupyterLite, `phase_plane(model)`
# embeds the compiled C++ model kernels in WebAssembly (`tvb_dyn_core.wasm`) so
# nullclines, equilibria, clicked trajectories, and slider updates run locally at
# 60 FPS without Python round-trips. You can also edit parameters interactively
# and sync them back into your Python `Model` with `widget.apply_to_model()`, or
# export a self-contained HTML explorer (`to_standalone_html(..., include_wasm=True)`).

# %%
spec_wc = from_tvb_model(wc_osc)
print("ModelSpec:", spec_wc.tvb_model_id, f"(is_tvb_wasm={spec_wc.is_tvb_wasm}, vars={spec_wc.state_vars})")

w_sh = phase_plane(sh_osc, presentation="figure")
w_wc = phase_plane(wc_osc, presentation="figure")

# Demonstrate slider -> Python TVB model parameter round-trip
orig_P = float(wc_osc.P[0])
w_wc.params = {**w_wc.params, "P": 0.75}
w_wc.apply_to_model()
assert np.isclose(wc_osc.P[0], 0.75)

# Restore P = 0.5 and verify standalone HTML export
w_wc.params = {**w_wc.params, "P": orig_P}
w_wc.apply_to_model()
assert np.isclose(wc_osc.P[0], orig_P)

with tempfile.TemporaryDirectory() as tmpdir:
    html_path = pathlib.Path(tmpdir) / "wilson_cowan_explorer.html"
    w_wc.to_standalone_html(html_path, include_wasm=True)
    size_mb = html_path.stat().st_size / (1024 * 1024)
    assert size_mb > 0.1
    print(f"Verified standalone WASM HTML export: {html_path.name} ({size_mb:.2f} MB)")

# %% [markdown]
# ## Summary
#
# - `bif.find_equilibria` and `bh.plot_phase_portrait_2d` let you classify fixed
#   points, nullclines, and basins of attraction directly on any 2D TVB model.
# - `bh.compute_saddle_separatrix` uses exact C++ Jacobians (`_cpp.bifurcation.eval_node_jac`)
#   plus backward integration to trace separatrices separating bistable regimes.
# - `bif.continue_equilibria` and `bif.continue_limit_cycles` bridge single-point
#   phase portraits to global parameter transitions (`LP`, `HB`), while `phase_plane`
#   lets you explore parameters interactively and sync changes via `apply_to_model()`.
