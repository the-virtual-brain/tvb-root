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
# # Codimension-2 Bifurcations & Parameter Sweeps in `Epileptor2D`
#
# The 2D Epileptor (`tvb.simulator.models.Epileptor2D`, Proix et al. 2014, 2017)
# reduces the 5D Epileptor fast–slow seizure model to a planar system coupling a
# fast excitability variable $x_1(t)$ with a slow permittivity variable $z(t)$.
# With nonlinear permittivity enabled (`modification=True`):
#
# $$\dot{x}_1 = c - z + I_{\text{ext}} - f_1(x_1, z)\,x_1, \qquad
#   \dot{z} = r\!\left(x_0 + \frac{3}{1 + \exp\!\bigl(-(x_1 + 0.5)/0.1\bigr)} - z\right),$$
#
# where $f_1(x_1, z) = a x_1^2 + (d - b) x_1$ for $x_1 < 0$ and
# $f_1(x_1, z) = -\text{slope} - 0.6(z - 4)^2 + d x_1$ for $x_1 \ge 0$
# ($a=1, c=1, d=5, \text{slope}=0, I_{\text{ext}}=3.1, r=0.15$).
#
# ### Why Choose $(x_0, b)$ Rather Than $(x_0, I_{\text{ext}})$ for 2D Continuation
#
# Along equilibria in the $x_1 < 0$ branch, $I_{\text{ext}}$ and $x_0$ appear only
# linearly in the difference $(I_{\text{ext}} - x_0)$ and cancel completely out
# of the Jacobian $J(x_1^*, b)$. Sweeping $(x_0, I_{\text{ext}})$ can only shift
# bifurcations rigidly along parallel diagonals $x_0 - I_{\text{ext}} = \text{const}$.
# Sweeping **$b$** against **$x_0$** reshapes $(d - b)$ directly inside the cubic
# fast nullcline, producing **Cusp (`CP`)**, **Bogdanov–Takens (`BT`)**, and two
# **Generalized Hopf / Bautin (`GH`)** organizing centers inside one 2D map.
#
# **Workflow for your own piecewise-smooth model**
#
# 1. Verify equilibria, smoothness boundaries ($x_1 = 0$), and C++ `Dual<double>` Jacobians (`bh.eval_jacobian`).
# 2. Contrast 1D equilibrium + limit-cycle slices (`bif.continue_equilibria`, `bif.continue_limit_cycles`) across organizing regimes.
# 3. Continue 2D `LP2` and `HB2` boundaries (`bif.continue_codim2`) and confirm no spurious neutral-saddle leakage ($\det J > 0$).
# 4. Validate predicted regime boundaries across initial conditions using `tvb.simulator.backend.cpp.notebook.sweep`.

# %% [markdown]
# ## 1. Smooth Domain Verification, Jacobian Check & Single-Node Phase Portrait
#
# Because `Epileptor2D` switches piecewise across $x_1 = 0$, note first that along
# $x_1^* = 0$ the equilibrium location is $z^*(0) = c + I_{\text{ext}} = 4.1$, fixing
# the switching boundary at $x_0 = 4.1 - 3/(1 + e^{-5}) \approx 1.12008$
# independently of $b$. Below we configure $(x_0 = 2.5, b = 3.0)$, check exact
# `Dual<double>` Jacobians (`bh.eval_jacobian`), and plot the 2D phase portrait
# showing how ictal oscillations loop across $x_1 = 0$ around the unstable focus.

# %%
import pathlib
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.subnetwork import Subnetwork

for _p in (pathlib.Path("."), pathlib.Path("tvb_documentation/demos"), pathlib.Path("demos")):
    if (_p / "bifurcation_helpers.py").is_file() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import bifurcation_helpers as bh

FIG_DIR = bh.figures_dir()
t_notebook_start = time.perf_counter()

ep = bh.make_epileptor2d(x0=2.5, b=3.0)
eqs = bif.find_equilibria(ep)
bh.print_equilibria(eqs, title="Equilibria at (x0=2.5, b=3.0):")
assert len(eqs) == 1 and eqs[0].stability == "unstable_focus" and eqs[0].state[0] < 0.0

x0_switch = 1.0 + 3.1 - 3.0 / (1.0 + np.exp(-5.0))
f_cpp, J_cpp = bh.eval_jacobian(ep, eqs[0].state)
x1_r = float(eqs[0].state[0])
sig_r = 1.0 / (1.0 + np.exp(-10.0 * (x1_r + 0.5)))
J_exact = np.array([[-3.0 * x1_r ** 2 - 4.0 * x1_r, -1.0], [4.5 * sig_r * (1.0 - sig_r), -0.15]])
assert np.linalg.norm(f_cpp) < 1e-12 and float(np.max(np.abs(J_cpp - J_exact))) < 1e-12
print(f"Switching line x1*=0 at x0={x0_switch:.5f}; Jacobian max error={np.max(np.abs(J_cpp - J_exact)):.2e}")

# Minor figure 1: 2D phase portrait showing nullclines, unstable focus, and ictal cycle across x1 = 0
sol_lc = bh.integrate_single_node(ep, [-1.5, 3.8], (0.0, 120.0), max_step=0.1)
fig_pp, ax_pp = plt.subplots(figsize=(6.4, 3.9))
bh.plot_phase_portrait_2d(ax_pp, ep, (-2.2, 1.0), (2.2, 4.6), trajectories=[dict(y=sol_lc.y, color="#1B2A4A", arrow_frac=0.65)])
ax_pp.axvline(0.0, color="#666666", ls=":", lw=1.2, label="Switching boundary $x_1 = 0$")
ax_pp.set(xlabel="$x_1$ (fast)", ylabel="$z$ (slow)", title="Epileptor2D Phase Portrait ($x_0=2.5, b=3.0$)")
ax_pp.legend(loc="lower right", fontsize=8.5)
fig_pp.tight_layout()
plt.show()
plt.close(fig_pp)

# %% [markdown]
# ## 2. 1D Slices & Limit Cycles Across `BT`, `CP`, and `GH`
#
# Let's contrast three slices along $x_0 \in [0.5, 4.3]$ that show step-by-step how
# codimension-2 bifurcations reorganize the dynamics:
#
# - **`b = 3.00` (below `BT`):** S-shaped equilibrium curve (`LP1`, `LP2`) with a
#   subcritical `HB` ($\ell_1 > 0$) whose cycle folds at `LPC` and ends via a
#   **SNIC** ($T \to \infty$) right at `LP2`.
# - **`b = 3.42` (between `BT` and `GH_right`):** Past `CP`, folds vanish into a
#   monotone branch, while the newly born `HB_R` is **subcritical** ($\ell_1 > 0$)
#   with a narrow `LPC` turnaround before bridging smoothly to `HB_L`.
# - **`b = 3.55` (above `GH_right`):** Both Hopf points are **supercritical**
#   ($\ell_1 < 0$), connected by a globally stable oscillation bubble.
#
# When a periodic orbit shrinks back to zero amplitude at a second Hopf point (as
# in `b = 3.42` and `b = 3.55`), use `bh.trim_lc_at_turnaround(..., keep_interior_lpc=...)`
# so continuation stops cleanly at the second Hopf without bouncing back.

# %%
# Slice 1: b = 3.00
br1 = bif.continue_equilibria(ep, "x0", lim=(0.5, 4.3), ds=0.02, dsmax=0.05, nmx=600)
hb_30 = br1.special_points("HB")[0]
lp1, lp2_30 = sorted(br1.special_points("LP"), key=lambda sp: sp.param1, reverse=True)
assert np.isclose(hb_30.param1, 1.1265, atol=5e-4) and np.isclose(lp1.param1, 3.1900, atol=5e-4)
lc1 = bif.continue_limit_cycles(ep, hb_30, lim=(0.5, 4.3), ds=0.02, dsmax=0.1, nmx=300, stop_period=200.0)
assert bh.first_lyapunov_ep2d(hb_30.state, 3.0) > 0.0

# Slice 2: b = 3.42 (between BT and GH_R)
ep342 = bh.make_epileptor2d(x0=2.5, b=3.42)
br_mid = bif.continue_equilibria(ep342, "x0", lim=(0.5, 4.3), ds=0.02, dsmax=0.05, nmx=600)
hb_mid_l, hb_mid_r = sorted(br_mid.special_points("HB"), key=lambda sp: sp.param1)
assert len(br_mid.special_points("LP")) == 0
assert bh.first_lyapunov_ep2d(hb_mid_l.state, 3.42) < 0.0 < bh.first_lyapunov_ep2d(hb_mid_r.state, 3.42)
lc_mid_raw = bif.continue_limit_cycles(ep342, hb_mid_r, lim=(0.5, 4.3), ds=0.02, dsmax=0.08, nmx=260, stop_period=200.0)
lc_mid, _ = bh.trim_lc_at_turnaround(lc_mid_raw, keep_interior_lpc=True)
lpc_mid = [sp for sp in lc_mid.special_points("LPC") if sp.param1 > hb_mid_r.param1 + 1e-4][0]

# Slice 3: b = 3.55 (post-GH_R supercritical bridge)
ep355 = bh.make_epileptor2d(x0=2.5, b=3.55)
br2 = bif.continue_equilibria(ep355, "x0", lim=(0.5, 4.3), ds=0.02, dsmax=0.05, nmx=600)
hb_355_l, hb_355_r = sorted(br2.special_points("HB"), key=lambda sp: sp.param1)
assert len(br2.special_points("LP")) == 0 and np.all(bh.first_lyapunov_ep2d(hb_355_r.state, 3.55) < 0.0)
lc2_raw = bif.continue_limit_cycles(ep355, hb_355_l, lim=(0.5, 4.3), ds=0.03, dsmax=0.1, nmx=250, stop_period=200.0)
lc2, _ = bh.trim_lc_at_turnaround(lc2_raw)
assert np.all(lc2.stable)

# Minor figure 2: compare all three 1D slices side by side
fig_1d = bh.plot_epileptor2d_1d_slices(
    br1, lc1, hb_30, lp1, lp2_30,
    br_mid, lc_mid, hb_mid_l, hb_mid_r, lpc_mid,
    br2, lc2, hb_355_l, hb_355_r,
)
plt.show()
plt.close(fig_1d)

# %% [markdown]
# ## 3. 2D Codimension-2 Map in $(x_0, b)$ & Neutral-Saddle Verification
#
# Passing our 1D `LP` and `HB` points directly into `bif.continue_codim2(model, sp, ("x0", "b"), ...)`
# traces the entire `LP2` fold cusp (`CP`) and both `HB2` sheets (`hb2_l`, `hb2_r`),
# automatically locating `BT` and both `GH` Bautin points.
#
# **Neutral-saddle check:** In planar ODEs, $\operatorname{Tr}(J) = 0$ defines
# both true Hopf curves ($\det J > 0$) and **neutral saddles** ($\det J < 0$).
# Using `bh.ep2d_hopf_determinants`, we confirm that AUTO2000 halts `HB2` cleanly
# at `BT` ($\det J > 0$ everywhere), while plotting the analytical neutral-saddle
# continuation below `BT` shows where the $\operatorname{Tr}(J) = 0$ manifold continues.

# %%
lp2 = bif.continue_codim2(ep, lp1, ("x0", "b"), lim=((0.5, 4.3), (2.2, 4.2)), ds=0.02, dsmax=0.08, nmx=600)
hb2_l = bif.continue_codim2(ep, hb_30, ("x0", "b"), lim=((0.5, 4.3), (2.2, 4.2)), ds=0.03, dsmax=0.1, nmx=400)
hb2_r = bif.continue_codim2(ep355, hb_355_r, ("x0", "b"), lim=((0.5, 4.3), (2.2, 4.2)), ds=0.02, dsmax=0.08, nmx=800)

cp = lp2.special_points("CP")[0]
bt_lp = lp2.special_points("BT")[0]
bt_hb = hb2_r.special_points("BT")[0]
gh_l = hb2_l.special_points("GH")[0]
gh_r = hb2_r.special_points("GH")[0]
hb_fold = hb2_r.special_points("LP")[0]

assert np.isclose(cp.param1, 3.4867, atol=1e-3) and np.isclose(cp.param2, 3.4069, atol=1e-3)
assert np.hypot(bt_lp.param1 - bt_hb.param1, bt_lp.param2 - bt_hb.param2) < 5e-3
assert np.isclose(gh_r.param1, 3.5391, atol=1e-3) and np.isclose(hb_fold.param1, 3.6454, atol=1e-3)

dets_l, dets_r = bh.ep2d_hopf_determinants(hb2_l), bh.ep2d_hopf_determinants(hb2_r)
assert np.all(dets_l > 0.0) and np.all(dets_r > 0.0)
x0_ns, b_ns = bh.ep2d_neutral_saddle_curve(bt_lp)

print(f"CP = ({cp.param1:.4f}, {cp.param2:.4f}), BT = ({bt_lp.param1:.4f}, {bt_lp.param2:.4f}), "
      f"GH_L = ({gh_l.param1:.4f}, {gh_l.param2:.4f}), GH_R = ({gh_r.param1:.4f}, {gh_r.param2:.4f})")

c2_data = {"lp2": lp2, "hb2_l": hb2_l, "hb2_r": hb2_r, "cp": cp, "bt_lp": bt_lp,
           "gh_l": gh_l, "gh_r": gh_r, "hb_fold": hb_fold, "x0_ns": x0_ns, "b_ns": b_ns}

# Minor figure 3: standalone 2D codimension-2 phase map with zoomed BT-CP-GH inset
fig_2d = bh.plot_epileptor2d_codim2_map(c2_data, x0_switch)
plt.show()
plt.close(fig_2d)

# %% [markdown]
# ## 4. 2D Parameter Sweep (`nb.sweep`) & Hysteresis Verification
#
# Next we validate every predicted regime boundary with time-domain simulations
# using TVB's `nb.sweep` API across a $32 \times 32 = 1{,}024$-point grid in
# $(x_0, b) \in [0.7, 4.0] \times [2.4, 4.0]$ (`nstep = 2500`, analyzing the
# post-transient second half). We also run the grid from both **resting** and
# **depolarized** initial states—showing why the main `LP1`–`LP2` wedge yields
# zero macro-scale hysteresis (`HB_left` destabilizes the upper focus first),
# whereas targeted kicks inside the thin `HB_R`–`LPC` pocket at $(3.5003, 3.42)$
# exhibit genuine subcritical bistability.

# %%
sub = Subnetwork(name="ep", model=ep, scheme=HeunDeterministic(dt=0.1), nnodes=1)
ns = NetworkSet(subnets=[sub], projections=[])
ns.configure()
avail = nb.available_sweep_params(ns)
assert "ep.x0" in avail["model"] and "ep.b" in avail["model"]

x0_vals = np.linspace(0.7, 4.0, 32)
b_vals = np.linspace(2.4, 4.0, 32)
x0_g, b_g = np.meshgrid(x0_vals, b_vals)
nstep = 2500

res_rest = nb.sweep(ns, nstep, progress=False, workers=4,
                    initial_states=[np.array([[-1.7], [2.5]])], **{"ep.x0": x0_g.ravel(), "ep.b": b_g.ravel()})
res_dep = nb.sweep(ns, nstep, progress=False, workers=4,
                   initial_states=[np.array([[0.2], [4.0]])], **{"ep.x0": x0_g.ravel(), "ep.b": b_g.ravel()})
assert res_rest.sweep_values.shape == (1024, 2) and not np.any(res_rest.had_non_finite)

ptp_rest = np.ptp(res_rest.squeezed("ep")[:, nstep // 2 :, 0, 0], axis=1).reshape(x0_g.shape)
ptp_dep = np.ptp(res_dep.squeezed("ep")[:, nstep // 2 :, 0, 0], axis=1).reshape(x0_g.shape)
feats = res_dep.features(["std", "mean"], fs=10.0, svar=0, subnet="ep")
std_grid = np.asarray(feats["std"])[:, 0].reshape(x0_g.shape)
mean_grid = np.asarray(feats["mean"])[:, 0].reshape(x0_g.shape)

ptp_near, ptp_far = bh.check_ep2d_subcritical_pocket(hb_mid_r, x0_val=3.5003, b_val=3.42)
assert ptp_near < 0.01 and ptp_far > 0.1
print(f"Grid max hysteresis = {float(np.max(np.abs(ptp_dep - ptp_rest))):.4f}; "
      f"subcritical pocket near={ptp_near:.5f} vs kicked={ptp_far:.4f}")

# Minor figure 4: sweep feature heatmaps overlaid with exact codim-2 boundaries
fig_feat = bh.plot_epileptor2d_sweep_features(x0_g, b_g, std_grid, mean_grid, c2_data)
plt.show()
plt.close(fig_feat)

# %% [markdown]
# ## 5. Complete 2×2 Summary Figure
#
# Calling `bh.plot_epileptor2d_overview` combines the pre-`BT` (`b = 3.00`) and
# post-`GH_R` (`b = 3.55`) slices alongside the full codimension-2 map and the
# 32×32 parameter sweep overlay in `figures/bifurcation_epileptor2d_codim2_sweep.png`.

# %%
s1_bundle = {"br": br1, "lc": lc1, "hb": hb_30, "lp1": lp1, "lp2": lp2_30}
s2_bundle = {"br": br2, "lc": lc2, "hb_l": hb_355_l, "hb_r": hb_355_r}
sw_bundle = {"x0_g": x0_g, "b_g": b_g, "ptp_dep": ptp_dep}

fig_all = bh.plot_epileptor2d_overview(
    s1_bundle, s2_bundle, c2_data, sw_bundle,
    FIG_DIR / "bifurcation_epileptor2d_codim2_sweep.png",
)
plt.show()
plt.close(fig_all)
print(f"Total notebook wall time: {time.perf_counter() - t_notebook_start:.2f}s")

# %% [markdown]
# ## Summary
#
# - Inspect parameter structure before launching 2-parameter continuation: here
#   $(x_0, b)$ unlocks `CP`, `BT`, and `GH`, whereas $(x_0, I_{\text{ext}})$ only
#   translates diagonal ridges.
# - Use `bh.trim_lc_at_turnaround` to extract clean 1D limit-cycle bubbles between
#   Hopf pairs and check $\det J > 0$ on 2D `HB2` branches to rule out neutral saddles.
# - Pair `bif.continue_codim2` with `nb.sweep` to validate bifurcation boundaries
#   across thousands of time-domain initial conditions in under a second.
