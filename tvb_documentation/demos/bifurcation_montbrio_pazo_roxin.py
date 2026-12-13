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
# # Phase-Plane & Bifurcation Analysis of the Montbrió–Pazó–Roxin (2015) Mean-Field Model
#
# Montbrió, Pazó, & Roxin (*Physical Review X* **5**, 021028, 2015) derived an
# **exact macroscopic firing-rate reduction** for an infinite all-to-all network
# of quadratic integrate-and-fire (QIF) neurons with Lorentzian-distributed
# excitabilities (center $\bar{\eta}$, half-width $\Delta$) and mean synaptic
# coupling $J$. Unlike heuristic firing-rate equations, the 2D ODE system
# (PRX Eq. 12a–12b) retains both population firing rate $r(t)$ and mean membrane
# potential $v(t)$:
#
# $$\dot{r} = \frac{\Delta}{\pi} + 2 r v, \qquad
#   \dot{v} = v^2 + \bar{\eta} + J r + I(t) - \pi^2 r^2.$$
#
# Setting $\tau = 1$ and $\Delta = 1$ in `tvb.simulator.models.MontbrioPazoRoxin`
# places $(r, v, \bar{\eta}, J)$ directly in the dimensionless coordinates of
# PRX Figure 1 ($\bar{\eta}/\Delta$, $J/\Delta^{1/2}$, $r/\Delta^{1/2}$, $v/\Delta^{1/2}$).
#
# **Workflow demonstrated here**
#
# 1. Locate and classify coexisting equilibria at $(\bar{\eta} = -5, J = 15)$ (`bif.find_equilibria`).
# 2. Trace a 1D S-shaped equilibrium curve across $\bar{\eta}$ (`bif.continue_equilibria`)
#    to find saddle-node folds (`LP`) and verify against PRX's analytical formulas.
# 3. Continue the `LP` curve in two parameters $(\bar{\eta}, J)$ (`bif.continue_codim2`)
#    to map the full bistability wedge and locate the codimension-2 **Cusp (`CP`)**.
# 4. Extract the exact saddle eigenvector to trace the basin separatrix $W^s$ and
#    explain transient step-current latching (PRX Fig. 2).
# 5. Extend the continuation pipeline to custom Python ODEs (`bif.continue_custom`,
#    PRX Fig. 9), PGFPlots/TikZ export (`diag.to_tikz`), and interactive WASM HTML.

# %% [markdown]
# ## 1. Finding & Classifying Equilibria at $(\bar{\eta}=-5, J=15)$
#
# We import TVB's `MontbrioPazoRoxin`, the continuation engine (`bif`), the
# interactive `phase_plane` constructor, and our shared demo helper module `bh`.
# Configuring `mpr` at $(\bar{\eta} = -5, J = 15)$ places us right inside the
# bistable triangle of PRX Figure 1(a).

# %%
import pathlib
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.plot.phase_plane import phase_plane

for _p in (pathlib.Path("."), pathlib.Path("tvb_documentation/demos"), pathlib.Path("demos")):
    if (_p / "bifurcation_helpers.py").is_file() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import bifurcation_helpers as bh

FIG_DIR = bh.figures_dir()

mpr = models.MontbrioPazoRoxin(
    tau=np.array([1.0]), Delta=np.array([1.0]),
    J=np.array([15.0]), eta=np.array([-5.0]), I=np.array([0.0]),
)
mpr.configure()

eqs = bif.find_equilibria(mpr)
bh.print_equilibria(eqs, title="Equilibria at (eta/Delta = -5, J/Delta^(1/2) = 15):")

assert len(eqs) == 3
eq_by_class = {eq.stability: eq for eq in eqs}
assert set(eq_by_class.keys()) == {"stable_node", "saddle", "stable_focus"}

# %% [markdown]
# Notice the three equilibria:
# - **Stable node** ($r^* \approx 0.0811$): two negative real eigenvalues (overdamped resting state).
# - **Saddle** ($r^* \approx 0.4730$): eigenvalues of opposite sign separating the two basins.
# - **Stable focus** ($r^* \approx 1.0306$): complex-conjugate eigenvalues
#   ($\lambda \approx -0.309 \pm 3.319 i$), producing damped macroscopic
#   oscillations (transient spike synchrony).
#
# ## 2. 1D Equilibrium Continuation (`J = 15`) & Analytical Check
#
# Sweeping $\bar{\eta} \in [-10, 0]$ with `bif.continue_equilibria` traces the
# S-shaped curve and detects both saddle-node (`LP`) folds automatically. Using
# strict tolerances (`epsl=1e-8`, `epsu=1e-8`) gives a clean comparison against
# PRX's exact parametric saddle-node equations (`bh.mpr_analytical_sn_locus`).

# %%
ep = bif.continue_equilibria(
    mpr, "eta", lim=(-10.0, 0.0),
    ds=0.02, dsmax=0.08, nmx=600,
    epsl=1e-8, epsu=1e-8, epss=1e-7,
)
lps = sorted(ep.special_points("LP"), key=lambda sp: sp.param1)
assert len(lps) == 2

max_lp_err = 0.0
for idx, sp in enumerate(lps, 1):
    eta_an, j_an = bh.mpr_analytical_sn_locus(sp.state[0], delta=1.0)
    max_lp_err = max(max_lp_err, abs(sp.param1 - eta_an), abs(15.0 - j_an))
    print(f"LP{idx}: eta = {sp.param1:+.8f} (analytic err = {abs(sp.param1 - eta_an):.2e}), r* = {sp.state[0]:.5f}")
assert max_lp_err < 1e-5

# Minor figure 1: quick inspection of the 1D equilibrium curve via bif.plot_diagram
fig_1d, (ax_r, ax_v) = plt.subplots(1, 2, figsize=(10.2, 3.7))
bif.plot_diagram([ep], observable="r", ax=ax_r, title="1D Continuation: Firing Rate $r$")
bif.plot_diagram([ep], observable="V", ax=ax_v, legend=False, title="1D Continuation: Membrane Potential $v$")
for ax in (ax_r, ax_v):
    ax.axvline(-5.0, color="#666666", ls=":", lw=1.0)
fig_1d.tight_layout()
plt.show()
plt.close(fig_1d)

# %% [markdown]
# ## 3. 2-Parameter Continuation (`LP2`) & Cusp Detection (`CP`)
#
# Passing any detected `LP` point `lps[0]` into `bif.continue_codim2(mpr, lps[0], ("eta", "J"), ...)`
# traces the entire saddle-node bistability boundary across $(\bar{\eta}/\Delta, J/\Delta^{1/2})$
# and detects the codimension-2 **cusp bifurcation (`CP`)** automatically.
# Analytically, $\bar{\eta}_c/\Delta = -\sqrt{3}$ and $J_c/\Delta^{1/2} = \frac{4}{3}(12)^{1/4}\pi$.
#
# **General tip:** Once you find a 1D fold (`LP`) or Hopf point (`HB`), pass that
# `SpecialPoint` directly to `bif.continue_codim2` with a 2-tuple of parameter
# names to map region boundaries in parameter space.

# %%
lp2 = bif.continue_codim2(
    mpr, lps[0], ("eta", "J"), lim=((-12.0, 0.0), (0.0, 22.0)),
    ds=0.02, dsmax=0.1, nmx=600,
    epsl=1e-8, epsu=1e-8, epss=1e-7,
)
cps = lp2.special_points("CP")
assert len(cps) == 1
cp = cps[0]

eta_c_an, j_c_an = -np.sqrt(3.0), (4.0 / 3.0) * (12.0 ** 0.25) * np.pi
eta_lp2_an, j_lp2_an = bh.mpr_analytical_sn_locus(lp2.u[:, 0], delta=1.0)
assert abs(cp.param1 - eta_c_an) < 1e-5 and abs(cp.param2 - j_c_an) < 1e-5
assert float(np.max(np.abs(lp2.param1 - eta_lp2_an))) < 1e-5

print(f"Cusp CP: eta_c = {cp.param1:.9f} (exact {eta_c_an:.9f}), J_c = {cp.param2:.9f} (exact {j_c_an:.9f})")

# Minor figure 2: 2D codimension-2 bistability wedge + focus-node boundary
j_line = np.linspace(0.5, 22.0, 300)
fig_2d, ax_2d = plt.subplots(figsize=(6.0, 4.2))
bif.plot_diagram([lp2], ax=ax_2d, title="2D Codimension-2 Map: Bistability Wedge & Focus–Node Curve")
ax_2d.plot(bh.mpr_analytical_focus_node_eta(j_line), j_line, "--", color="#333333", label=r"Focus–node $\bar{\eta}_f(J)$")
ax_2d.plot(-5.0, 15.0, "^", ms=8, color="black", label=r"$(\bar{\eta}=-5, J=15)$")
ax_2d.set(xlim=(-12.0, 0.0), ylim=(0.0, 22.0))
ax_2d.legend(loc="lower left", fontsize=8.0)
fig_2d.tight_layout()
plt.show()
plt.close(fig_2d)

# %% [markdown]
# ## 4. Saddle Separatrix, Focus Basin & Full PRX Figure 1
#
# Next we compute the exact stable manifold (`sep_branches`) of the saddle and
# classify a $180 \times 180$ initial-condition grid via `bh.compute_mpr_basin_and_separatrix`,
# then assemble all four panels of **Montbrió, Pazó, & Roxin (2015) Figure 1 (a–d)**
# into `figures/bifurcation_montbrio_pazo_roxin.png`.

# %%
basin_data = bh.compute_mpr_basin_and_separatrix(mpr, eq_by_class, grid_n=180)
print(
    f"Saddle stable eigenvalue: {basin_data['lam_stable']:.6f} | "
    f"focus basin area fraction: {basin_data['focus_basin_mask'].mean():.3f}"
)

fig_prx1 = bh.plot_mpr_prx_fig1_overview(
    eqs, eq_by_class, ep, lps, lp2, cp, basin_data,
    FIG_DIR / "bifurcation_montbrio_pazo_roxin.png",
)
plt.show()
plt.close(fig_prx1)

# %% [markdown]
# ## 5. Step-Current Latching (PRX Fig. 2) & Custom ODE Extension (PRX Fig. 9)
#
# ### 5A. Explaining Transient Switching from the Bifurcation Map
#
# Because external current $I(t)$ adds directly to $\bar{\eta}$, pulsing
# $I(t) = 3$ shifts the effective excitability horizontally from $\bar{\eta} = -5$
# to $\bar{\eta} + I = -2$ (beyond the right fold $\bar{\eta}_{\mathrm{SN},2} \approx -3.136$).
# Starting from the low resting node, the trajectory spirals toward the high-activity
# focus and stays inside its basin after $I(t)$ returns to $0$ (working-memory latching).

# %%
step_data = bh.simulate_mpr_step_latching(eq_by_class["stable_node"], eq_by_class["stable_focus"])
fig_step = bh.plot_mpr_step_latching(step_data, basin_data, eq_by_class)
plt.show()
plt.close(fig_step)

# %% [markdown]
# ### 5B. Continuing Custom Python Equations (`bif.continue_custom`, PRX Appendix E)
#
# When modifying an existing model—for example, adding Lorentzian synaptic weight
# heterogeneity $\Gamma$ ($\dot{r} = (\Delta + \Gamma r)/\pi + 2 r v$) as in PRX
# Figure 9—you can pass any plain Python right-hand side `rhs(u, par)` directly
# into `bif.continue_custom` to trace 1D folds (`LP`) and 2D cusp curves (`CP`).

# %%
het_branches, het_cusps = {}, {}
for gamma_val in (0.0, 1.0, 5.0):
    def rhs_het(u, par, g=gamma_val):
        r_v, v_v = u[0], u[1]
        return np.array([(1.0 + g * r_v) / np.pi + 2.0 * r_v * v_v,
                         v_v * v_v + par[0] + par[1] * r_v - (np.pi ** 2) * (r_v ** 2)], dtype=np.float64)

    u0 = np.array([0.05, -3.5], dtype=np.float64)
    p0 = np.array([-15.0, 25.0], dtype=np.float64)
    for _ in range(30):
        jac_m = np.array([[gamma_val / np.pi + 2.0 * u0[1], 2.0 * u0[0]],
                          [p0[1] - 2.0 * (np.pi ** 2) * u0[0], 2.0 * u0[1]]])
        u0 = u0 - np.linalg.solve(jac_m, rhs_het(u0, p0))

    ep_g = bif.continue_custom(2, rhs_het, u0, {"eta": -15.0, "J": 25.0},
                               lim=(-20.0, 5.0), state_names=("r", "v"), ds=0.02, dsmax=0.1, nmx=800)
    lp_g = ep_g.special_points("LP")[0]
    lp2_g = bif.continue_custom(
        2, rhs_het, None, {"eta": lp_g.param1, "J": 25.0}, lim=(-16.0, 4.0),
        state_names=("r", "v"), param_names=("eta", "J"), restart_sp=lp_g,
        ips=1, isw=2, ilp=1, isp=2, iuz=[-1, -1], vuz=[0.0, 26.0], ds=0.02, dsmax=0.1, nmx=800,
    )
    het_branches[gamma_val] = lp2_g
    het_cusps[gamma_val] = lp2_g.special_points("CP")[0]
    print(f"Gamma={gamma_val:3.1f} -> Cusp CP at eta_c={het_cusps[gamma_val].param1:+.4f}, J_c={het_cusps[gamma_val].param2:.4f}")

assert het_cusps[0.0].param2 < het_cusps[1.0].param2 < het_cusps[5.0].param2
fig_het = bh.plot_mpr_heterogeneous_cusps(het_branches, het_cusps)
plt.show()
plt.close(fig_het)

# %% [markdown]
# ## 6. Exporting to PGFPlots / TikZ & Interactive WASM Dashboard
#
# Wrapping one or more branches inside `bif.BifurcationDiagram` enables two
# downstream workflows in a single line each:
# - **LaTeX / PGFPlots export** (`diag.to_tikz(...)`) for editable `.tex` diagrams.
# - **Interactive bifurcation + phase-plane explorer** (`phase_plane(mpr, diagram=diag, presentation="bifurcation")`)
#   and self-contained HTML bundles (`to_standalone_html(..., include_wasm=True)`).

# %%
diag = bif.BifurcationDiagram(
    model_name="MontbrioPazoRoxin",
    branches=[ep],
    params={"tau": 1.0, "Delta": 1.0, "eta": -5.0, "J": 15.0, "I": 0.0},
)
tikz_src = diag.to_tikz(observable="r", title="Montbrio-Pazo-Roxin (J=15)")
assert r"\begin{tikzpicture}" in tikz_src and r"\addplot" in tikz_src
print(f"PGFPlots TikZ export: {len(tikz_src):,} chars")

widget = phase_plane(mpr, diagram=diag, presentation="bifurcation")
with tempfile.TemporaryDirectory() as tmpdir:
    html_out = pathlib.Path(tmpdir) / "mpr_bifurcation_interactive.html"
    widget.to_standalone_html(html_out, title="Montbrio-Pazo-Roxin Interactive Bifurcation", include_wasm=True)
    html_size = html_out.stat().st_size
    assert html_size > 100_000
    print(f"Verified standalone WASM HTML export: {html_size:,} bytes")

# %% [markdown]
# ## Summary
#
# - `bif.continue_equilibria` and `bif.continue_codim2` recover the MPR saddle-node
#   folds, full 2D bistability wedge, and cusp point `CP` to high precision against
#   closed-form expressions.
# - `bh.compute_mpr_basin_and_separatrix` uses exact C++ Jacobians to trace the
#   separatrix $W^s$ and explain transient switching under external pulses.
# - `bif.continue_custom` extends the exact same continuation workflow to custom
#   Python ODE equations without recompiling the C++ backend.
