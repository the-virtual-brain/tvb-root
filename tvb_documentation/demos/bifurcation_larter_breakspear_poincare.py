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
# # 3D Phase Space, Period-Doubling Cascade & Poincaré Return Maps of the Larter–Breakspear Model
#
# The **Larter–Breakspear** neural mass model (Larter et al., *Chaos* **9**, 795,
# 1999; Breakspear, Terry, & Friston, *Network: Comput. Neural Syst.* **14**,
# 703–732, 2003) couples an excitatory Morris–Lecar population—mean membrane
# potential $V(t)$ and potassium gating variable $W(t)$—to a slow inhibitory
# interneuron variable $Z(t)$:
#
# $$\begin{aligned}
# \dot{V} &= -\bigl(g_{\mathrm{Ca}} + (1 - C)\,r_{\mathrm{NMDA}}\,a_{ee}\,Q_V\bigr)\,m_{\mathrm{Ca}}(V)(V - V_{\mathrm{Ca}})
#            - g_{\mathrm{K}} W (V - V_{\mathrm{K}}) - g_L (V - V_L) \\
#         &\quad - \bigl(g_{\mathrm{Na}}\,m_{\mathrm{Na}}(V) + (1 - C)\,a_{ee}\,Q_V\bigr)(V - V_{\mathrm{Na}})
#            - a_{ie}\,Z\,Q_Z(Z) + a_{ne}\,I_{\mathrm{ext}}, \\
# \dot{W} &= \phi\,\frac{m_{\mathrm{K}}(V) - W}{\tau_{\mathrm{K}}}, \qquad
# \dot{Z} = b\,\bigl(a_{ni}\,I_{\mathrm{ext}} + a_{ei}\,V\,Q_V(V)\bigr).
# \end{aligned}$$
#
# Because this single column lives in **3D state space**, it moves beyond planar
# fixed points and simple limit cycles to display **Neimark–Sacker / Torus (`TR`)
# bifurcations**, **`1T -> 2T -> 4T` period-doubling (`PD`) cascades**,
# **mixed-mode bursting**, and **chaotic attractors**.
#
# **Workflow demonstrated here**
#
# 1. Avoid the single-column `C = 0.0` pitfall when configuring `models.LarterBreakspear`.
# 2. Trace equilibria, Hopf onsets (`HB`), Torus bifurcations (`TR`), and
#    period-doubling cascades (`isw=-1` with doubled mesh resolution `ntst`).
# 3. Inspect Floquet multipliers inside the complex unit circle (`bh.plot_floquet_unit_circle`)
#    to tell subcritical `TR` transitions apart from `PD` flips.
# 4. Run a secondary scan over subcortical input `Iext` at $\delta_V = 0.65$.
# 5. Construct an oriented Poincaré section $\Sigma = \{W = 0.235,\; \dot{W} < 0\}$
#    via event detection and a 166-point parameter sweep to distinguish periodic
#    bursting windows from chaotic regimes.

# %% [markdown]
# ## 1. Uncoupled `LarterBreakspear` Setup (`C = 0.0`) & Equilibria
#
# Before analyzing a single `LarterBreakspear` column, keep three configuration
# details in mind:
# - **Always set `C = np.array([0.0])` for isolated columns:** TVB defaults `C` to
#   `0.1` so 10% of excitatory gain comes from long-range network input. Setting
#   `C = 0.0` restores full local self-excitation `(1 - C) * aee * QV`.
# - **Trait spelling:** use `Iext`, `aee`, `aei`, `aie`, `ane`, `ani`, `rNMDA`,
#   `d_V`, `d_Z`.
# - **Default operating regime:** TVB defaults (`gCa=1.1`, `aee=0.4`, `d_Z=0.7`,
#   `Iext=0.3`) place the supercritical Hopf onset at $\delta_V \approx 0.5105$,
#   revealing a subcritical `TR`, an organizing `1T -> 2T -> 4T` cascade, and
#   mixed-mode / chaotic bursting across $\delta_V \in [0.535, 0.670]$.

# %%
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="tvb")

import matplotlib.pyplot as plt
import numpy as np

import tvb.simulator.bifurcation as bif

for _p in (pathlib.Path("."), pathlib.Path("tvb_documentation/demos"), pathlib.Path("demos")):
    if (_p / "bifurcation_helpers.py").is_file() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import bifurcation_helpers as bh

FIG_DIR = bh.figures_dir()

lb = bh.make_larter_breakspear(d_v=0.45, i_ext=0.3)
eqs = bif.find_equilibria(lb)
bh.print_equilibria(eqs, title="Equilibria at d_V = 0.45, C = 0.0, Iext = 0.3:")
assert len(eqs) == 2
eq0 = eqs[0]

# %% [markdown]
# ## 2. `1T -> 2T -> 4T` Period-Doubling Cascade & Floquet Multipliers
#
# Starting from `eq0`, we trace equilibria across $\delta_V \in [0.38, 0.72]$ to
# locate `LP` and `HB`, then switch branches at `HB` to obtain the primary `1T`
# cycle `lc1` (`TR` and `PD1`). To branch-switch at a period-doubling point `PD`,
# pass **`isw=-1`** to `bif.continue_limit_cycles` and **double the mesh
# resolution `ntst`** (`25 -> 50 -> 100`) so higher-period loops stay well
# resolved.

# %%
br_eq = bif.continue_equilibria(lb, "d_V", start=eq0, lim=(0.38, 0.72), ds=0.01, dsmax=0.04, nmx=500)
lp = br_eq.special_points("LP")[0]
hb = br_eq.special_points("HB")[0]

lc1 = bif.continue_limit_cycles(lb, hb, lim=(0.38, 0.72), ds=0.005, dsmax=0.025, nmx=350, ntst=25)
tr1 = lc1.special_points("TR")[0]
pd1 = lc1.special_points("PD")[0]

lc2 = bif.continue_limit_cycles(lb, pd1, lim=(0.38, 0.72), ds=0.003, dsmax=0.02, nmx=250, ntst=50, isw=-1)
pd2 = lc2.special_points("PD")[0]

lc4 = bif.continue_limit_cycles(lb, pd2, lim=(0.38, 0.72), ds=0.002, dsmax=0.015, nmx=200, ntst=100, isw=-1)
pd3 = lc4.special_points("PD")[0]

assert abs(lp.param1 - 0.430935) < 1e-3 and abs(hb.param1 - 0.510522) < 1e-3
assert abs(tr1.param1 - 0.534190) < 1e-3 and abs(pd1.param1 - 0.572339) < 1e-3
assert abs(pd2.param1 - 0.577909) < 1e-3 and abs(pd3.param1 - 0.578917) < 1e-3

sps_dv = {"LP": lp, "HB": hb, "TR": tr1, "PD1": pd1, "PD2": pd2, "PD3": pd3}
ratio = (pd2.param1 - pd1.param1) / (pd3.param1 - pd2.param1)
print(f"TR={tr1.param1:.5f} | PD1={pd1.param1:.5f} (T={pd1.period:.2f}) | "
      f"PD2={pd2.param1:.5f} (T={lc2.period[0]:.2f}) | PD3={pd3.param1:.5f} (ratio={ratio:.2f})")

# %% [markdown]
# Inspecting `lc1.eigenvalues` explains why bursting erupts immediately past `TR`
# ($\delta_V \approx 0.5342$): a complex-conjugate Floquet pair crosses $|\mu| = 1$
# subcritically (`n_unstable: 0 -> 2`), pushing trajectories onto a global
# mixed-mode attractor, while the subsequent `1T -> 2T -> 4T` period-doubling
# cascade forms the unstable saddle core inside that attractor. Plotting the
# Floquet multipliers alongside the `1T -> 2T -> 4T` period curve makes both
# instabilities crystal clear (`bh.plot_larter_breakspear_floquet_and_period`).

# %%
idx_tr = int(np.argmin(np.abs(lc1.param1 - tr1.param1)))
idx_pd1 = int(np.argmin(np.abs(lc1.param1 - pd1.param1)))
assert np.any(np.isclose(np.abs(lc1.eigenvalues[idx_tr]), 1.0, atol=1e-3) & (np.abs(lc1.eigenvalues[idx_tr].imag) > 0.5))
assert np.any(np.isclose(lc1.eigenvalues[idx_pd1].real, -1.0, atol=2e-3))

# Minor figure 1: complex unit-circle Floquet crossings + period doubling T(d_V)
fig_fl = bh.plot_larter_breakspear_floquet_and_period(lc1, lc2, lc4, sps_dv)
plt.show()
plt.close(fig_fl)

# %% [markdown]
# ## 3. Secondary Continuation Over Subcortical Drive $I_{\text{ext}}$ ($\delta_V = 0.65$)
#
# Holding $\delta_V = 0.65$ fixed and scanning `Iext` reveals how external drive
# switches the quiescent steady state into sustained and bursting oscillations:

# %%
lb65 = bh.make_larter_breakspear(d_v=0.65)
eq65 = bif.find_equilibria(lb65)
br_iext = bif.continue_equilibria(lb65, "Iext", start=eq65[1], lim=(-0.05, 0.50), ds=0.005, dsmax=0.02, nmx=500)
hb_iext = [sp for sp in br_iext.special_points("HB") if 0.0 < sp.param1 < 0.50][0]
lc_iext = bif.continue_limit_cycles(lb65, hb_iext, lim=(-0.05, 0.50), ds=0.005, dsmax=0.02, nmx=300, ntst=30)

bh.print_special_points(br_iext, kinds=("LP", "HB"), title="Secondary Iext equilibrium points:")
bh.print_special_points(lc_iext, kinds=("TR", "PD", "LPC"), title="Secondary Iext limit-cycle points:")

# Minor figure 2: secondary bifurcation diagram over Iext
fig_iext = bh.plot_larter_breakspear_iext_scan(br_iext, lc_iext, hb_iext)
plt.show()
plt.close(fig_iext)

# %% [markdown]
# ## 4. Oriented Poincaré Section $\Sigma$ & Parameter Sweep
#
# In 3D systems with bursting and chaos, a 2D **Poincaré cross-section** turns
# continuous orbits into discrete points. Since the Hopf equilibrium sits at
# $W^* \approx 0.2282$, setting $\Sigma = \{(V, W, Z) : W = 0.235,\; \dot{W} < 0\}$
# ensures every oscillation, subthreshold turn, and post-spike recovery crosses
# $\Sigma$ cleanly in the downward $W$ direction.
#
# Below we integrate 6 representative regimes (`integrate_larter_breakspear_poincare`)
# and run a 166-point sweep across $\delta_V \in [0.505, 0.670]$
# (`sweep_larter_breakspear_poincare`), inspecting the voltage traces and
# first-return map $(V_n, V_{n+1})$ immediately afterward.

# %%
W0_SECTION = 0.235
rep_dvs = [0.525, 0.555, 0.575, 0.5785, 0.630, 0.660]
rep_trajs = {
    dv: bh.integrate_larter_breakspear_poincare(dv, t_end=(5200.0 if dv == 0.660 else 2500.0), t_burn=1500.0, w0=W0_SECTION)
    for dv in rep_dvs
}

assert len(np.unique(np.round(rep_trajs[0.525]["y_cross"][:, 0], 3))) == 1
assert len(np.unique(np.round(rep_trajs[0.660]["y_cross"][:, 0], 3))) >= 15

for dv, res in rep_trajs.items():
    yc = res["y_cross"]
    print(f"d_V = {dv:.4f}: {len(yc):3d} crossings, unique V_n = {len(np.unique(np.round(yc[:, 0], 3))):2d}")

t_sw = time.perf_counter()
dV_grid = np.linspace(0.505, 0.670, 166)
orbit_dv, orbit_v = bh.sweep_larter_breakspear_poincare(dV_grid, w0=W0_SECTION)
assert len(orbit_v) > 2000
print(f"Poincare sweep ({len(dV_grid)} values, {len(orbit_v)} crossings) finished in {time.perf_counter() - t_sw:.2f}s")

# Minor figure 3: voltage time series + Poincare first-return map (V_n, V_{n+1})
fig_ts = bh.plot_larter_breakspear_timeseries_and_return_map(rep_trajs)
plt.show()
plt.close(fig_ts)

# %% [markdown]
# ## 5. Complete 2×2 Summary Figure
#
# Calling `bh.plot_larter_breakspear_overview` saves all four panels (1D `PD`
# cascade, 3D trajectories intersecting $\Sigma$, empirical orbit diagram
# $V_n(\delta_V)$, and Poincaré slice $(V_n, Z_n)$) into
# `figures/bifurcation_larter_breakspear_poincare.png`.

# %%
fig_all = bh.plot_larter_breakspear_overview(
    br_eq, lc1, lc2, lc4, sps_dv, rep_trajs, orbit_dv, orbit_v, W0_SECTION,
    FIG_DIR / "bifurcation_larter_breakspear_poincare.png",
)
plt.show()
plt.close(fig_all)

# %% [markdown]
# ## Summary
#
# - For single-column studies on `models.LarterBreakspear`, always set `C = np.array([0.0])`
#   and double `ntst` alongside `isw=-1` when stepping through `PD` cascades.
# - Use `bh.plot_floquet_unit_circle` to inspect nontrivial Floquet multipliers
#   against $|\mu| = 1$ (distinguishing complex `TR` transitions from real `-1` `PD` flips).
# - Combining continuation (`HB`, `TR`, `PD1..3`) with an oriented Poincaré
#   section $\Sigma$ lets you separate periodic windows from chaos in higher-dimensional models.
