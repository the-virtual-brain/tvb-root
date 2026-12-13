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
# # Mechanistic Bifurcation Recovery of an 8D RS–FS Neural Mass (`GastSollaKennedy`) via `NeuralODE`
#
# When learning a `tvb.simulator.models.NeuralODE` purely from short time-series
# observations, high short-horizon trajectory $R^2$ alone does **not** guarantee
# that the learned ODE reproduces the system's underlying **8-dimensional
# bifurcation structure**—saddle-node folds (`LP`), supercritical Hopf (`HB`),
# exact Jacobian eigenvalue crossings, and limit-cycle period $T(I)$.
#
# Here we test what is required to recover the global bifurcation diagram of TVB's
# 8D **`GastSollaKennedy`** cortical microcircuit ($\kappa = 80\;\text{pA}$,
# $\Delta_i = 2\;\text{mV}$, state $(r, v, u, s, r_i, v_i, u_i, s_i) \in \mathbb{R}^8$):
#
# 1. **Ground-truth 8D continuation (`bif.continue_equilibria`, `bif.continue_limit_cycles`)**:
#    locate `LP1`, `LP2`, `HB`, and trace the 8D `LC` branch across drive current $I \in [25, 75]\;\text{pA}$.
# 2. **Global stratified sampling vs. narrow trajectory sampling**: compare a
#    `tanh` `NeuralODE` trained across all bifurcation regimes *with* full-rank
#    8D transverse perturbations (`node_stratified`) against a baseline trained
#    only on upper-branch trajectories inside $I \in [56, 72]\;\text{pA}$ (`node_baseline`).
# 3. **Quantitative validation in AUTO2000 & out-of-sample integration**: verify
#    recovered thresholds (`LP1`, `LP2`, `HB`), `Dual<double>` eigenvalues
#    crossing the imaginary axis, period $T(I)$, and held-out 8D orbits.

# %% [markdown]
# ## 1. Reference 8D Bifurcation Diagram of `GastSollaKennedy`
#
# Note two important setup rules for uncoupled single-node `NeuralODE` analysis:
# - Pass `cvar=np.array([], dtype=np.int32)` to `NeuralODE.from_model(...)` when
#   there is no network coupling, so the MLP input is simply $\mathbf{u} = [\mathbf{x}, I] \in \mathbb{R}^9$.
# - `NeuralODE.from_model(gsk_ref, ...)` inherits `gsk_ref`'s state-variable
#   non-negativity boundaries (`r >= 0`, `r_i >= 0`) automatically.
#
# Below we compute the reference 8D equilibrium curve and periodic-orbit branch
# for `GastSollaKennedy` across $I \in [25, 75]\;\text{pA}$ and inspect them directly.

# %%
import pathlib
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from tvb.simulator import models
import tvb.simulator.bifurcation as bif

for _p in (pathlib.Path("."), pathlib.Path("tvb_documentation/demos"), pathlib.Path("demos")):
    if (_p / "bifurcation_helpers.py").is_file() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import bifurcation_helpers as bh

FIG_DIR = bh.figures_dir()
t_demo_start = time.perf_counter()

gsk_ref = models.GastSollaKennedy(kappa=np.array([80.0]), Delta_i=np.array([2.0]), I=np.array([30.0]))
gsk_ref.configure()

eqs_ref = bif.find_equilibria(gsk_ref, n_starts=16)
assert len(eqs_ref) == 1
ep_ref = bif.continue_equilibria(gsk_ref, "I", start=eqs_ref[0], lim=(25.0, 75.0), ds=0.05, nmx=1200)
lp1_r, lp2_r = sorted(ep_ref.special_points("LP"), key=lambda sp: sp.state[0])
hb_r = ep_ref.special_points("HB")[0]
lc_ref = bif.continue_limit_cycles(gsk_ref, hb_r, param="I", lim=(25.0, 75.0), stop_period=1000.0, nmx=300, ntst=36, ds=0.05)

print(f"Reference 8D GSK: LP1={lp1_r.param1:.3f} pA, LP2={lp2_r.param1:.3f} pA, HB={hb_r.param1:.3f} pA")

# Minor figure 1: reference 8D bifurcation diagram + LC period T(I)
fig_ref, (ax_eq, ax_t) = plt.subplots(1, 2, figsize=(11.2, 3.8))
bif.plot_diagram([ep_ref, lc_ref], observable="r", ax=ax_eq, title="Reference 8D Equilibrium & LC Diagram")
ax_eq.set(xlim=(25.0, 75.0), ylim=(-0.001, 0.032))
ax_t.plot(lc_ref.param1, lc_ref.period, color="#1b7837", lw=2.2)
ax_t.set(xlim=(47.5, 55.0), xlabel="Drive $I$ (pA)", ylabel="Period $T$ (ms)", title="Limit-Cycle Period Near Homoclinic Blowup")
ax_t.grid(alpha=0.22)
fig_ref.tight_layout()
plt.show()
plt.close(fig_ref)

# %% [markdown]
# ## 2. Why Phase-Space & Transverse Stratification Matters
#
# Short trajectories sampled along a settled attractor mostly stay on a 1D/2D slow
# manifold and never constrain off-manifold relaxation modes in the remaining 6–7
# dimensions. `bh.build_gsk_datasets` contrasts two training sets:
# - **Stratified (`I in [20, 72] pA`)**: combines resting and upper-branch anchors,
#   convex mixtures spanning the bistable interior, and **full-rank 8D transverse
#   perturbations** across all state variables integrated over `0.5 ms` (`dt=0.05`).
# - **Narrow baseline (`I in [56, 72] pA`)**: upper-branch relaxations only.

# %%
datasets = bh.build_gsk_datasets(gsk_ref, seed=42)
print(
    f"Stratified samples: {datasets['traj_s1'].shape[0] * len(datasets['I_strat'])} across I in [20, 72] pA | "
    f"Baseline: {datasets['traj_b1'].shape[0] * len(datasets['I_base'])} across I in [56, 72] pA"
)

# Minor figure 2: compare parameter and state-space coverage of both datasets
fig_cov = bh.plot_gsk_dataset_coverage(datasets, ep_ref, lc_ref)
plt.show()
plt.close(fig_cov)

# %% [markdown]
# ## 3. Balanced Multi-Scale Training (`fit_neural_ode_derivatives` + Rollout Polish)
#
# In `GastSollaKennedy`, state derivatives span nearly four orders of magnitude
# ($\dot{r} \sim 10^{-4}\;\text{kHz/ms}$ vs. $\dot{u} \sim 0.25\;\text{pA/ms}$).
# `bh.fit_gsk_models` fits unit-variance balanced targets $(\dot{x} - \mu_{\dot{x}})/\sigma_{\dot{x}}$
# via `fit_neural_ode_derivatives(..., auto_normalize=False, polish_lbfgs=True)`
# and follows with a 12 ms rollout polish (`fit_neural_ode_trajectories`),
# while storing normalization cleanly inside the `NeuralODE` object.
#
# **Practical rule for stiff multi-scale models:** Standardizing derivative targets
# to unit variance before calling `fit_neural_ode_derivatives` ensures fast firing-rate
# channels and slow adaptation currents receive equal gradient weight.

# %%
trained = bh.fit_gsk_models(gsk_ref, datasets)
node_stratified = trained["node_stratified"]
node_baseline = trained["node_baseline"]

assert all(v > 0.98 for v in trained["r2_deriv"].values()), f"Low derivative R^2: {trained['r2_deriv']}"
assert trained["r2_base_in_window"] > 0.90

print("Stratified per-variable derivative R^2:",
      ", ".join(f"{k}={v:.4f}" for k, v in trained["r2_deriv"].items()))
print(f"Baseline in-window [56, 72] pA trajectory R^2 = {trained['r2_base_in_window']:.5f} (looks great locally!)")

# %% [markdown]
# ## 4. AUTO2000 Bifurcation & `Dual<double>` Eigenvalue Comparison
#
# Now we test both trained `NeuralODE` models directly inside `bif.find_equilibria`,
# `bif.continue_equilibria`, and `bif.continue_limit_cycles`. Notice what happens:
# - **`node_stratified`** recovers both `LP1`, `LP2` folds, the `HB` threshold,
#   exact leading `Dual<double>` eigenvalues crossing $\operatorname{Re}\lambda = 0$,
#   and the full 8D limit-cycle branch!
# - **`node_baseline`**, despite $R^2 > 0.99$ locally inside `[56, 72] pA`,
#   misidentifies transverse stability even at `I = 60 pA` and fails global
#   continuation.

# %%
idx60 = int(np.argmin(np.abs(ep_ref.param1 - 60.0)))
u_seed60 = ep_ref.u[idx60]

node_s60 = node_stratified.clone(I=60.0)
eqs_s60 = bif.find_equilibria(node_s60, initial_guesses=[u_seed60], n_starts=8)
assert len(eqs_s60) >= 1 and eqs_s60[0].stable

ep_strat = bif.continue_equilibria(node_s60, "I", start=eqs_s60[0], lim=(25.0, 75.0), ds=0.05, nmx=1200)
lp1_s, lp2_s = sorted(ep_strat.special_points("LP"), key=lambda sp: sp.state[0])
hb_s = ep_strat.special_points("HB")[0]
lc_strat = bif.continue_limit_cycles(node_s60, hb_s, param="I", lim=(25.0, 75.0), stop_period=800.0, nmx=220, ntst=32, ds=0.05)

assert abs(lp1_s.param1 - lp1_r.param1) < 1.5 and abs(lp2_s.param1 - lp2_r.param1) < 1.5
assert abs(hb_s.param1 - hb_r.param1) < 1.0 and np.all(lc_strat.stable)

eqs_b60 = bif.find_equilibria(node_baseline.clone(I=60.0), initial_guesses=[u_seed60], n_starts=16)
ep_base = bif.continue_equilibria(node_baseline.clone(I=60.0), "I", start=eqs_b60[0], lim=(25.0, 75.0), ds=0.05, nmx=1200) if eqs_b60 else None

print(f"Stratified vs Ref: LP1={lp1_s.param1:.2f} vs {lp1_r.param1:.2f} | LP2={lp2_s.param1:.2f} vs {lp2_r.param1:.2f} | HB={hb_s.param1:.2f} vs {hb_r.param1:.2f}")
if eqs_b60:
    print(f"Baseline at I=60 pA: {eqs_b60[0].stability!r} (expected 'stable_focus')")

i_ref_e, lead_ref = bh.extract_gsk_upper_leading_eigs(gsk_ref, ep_ref)
i_str_e, lead_str = bh.extract_gsk_upper_leading_eigs(node_stratified, ep_strat)
ref_bif = {"ep": ep_ref, "lc": lc_ref, "LP1": lp1_r, "LP2": lp2_r, "HB": hb_r}
strat_bif = {"ep": ep_strat, "lc": lc_strat, "LP1": lp1_s, "LP2": lp2_s, "HB": hb_s}
eig_data = {"I_ref": i_ref_e, "lead_ref": lead_ref, "I_strat": i_str_e, "lead_strat": lead_str}

# Minor figure 3: recovered 8D bifurcation curves and imaginary-axis eigenvalue locus
fig_cmp = bh.plot_gsk_continuation_and_eigs(ref_bif, strat_bif, ep_base, eig_data)
plt.show()
plt.close(fig_cmp)

# %% [markdown]
# ## 5. Out-of-Sample Limit-Cycle & 4-Regime 8D Trajectory Checks
#
# Calling `bh.evaluate_gsk_out_of_sample` verifies phase-aligned `I = 51.0 pA`
# waveforms and held-out 8D trajectories across all four dynamical regimes
# (`I = 34 pA` rest, `I = 47 pA` bistable spiral, `I = 51 pA` limit cycle, and
# `I = 64 pA` damped focus), then saves the complete 2×2 overview figure into
# `figures/bifurcation_neural_ode_gast_solla_kennedy.png`.

# %%
oos = bh.evaluate_gsk_out_of_sample(gsk_ref, node_stratified, ep_ref)
assert min(oos["r2_ho"]) > 0.82
print(f"Oscillation at I=51 pA: T_ref={oos['T51_ref']:.2f} ms vs T_NeuralODE={oos['T51_node']:.2f} ms")
print("Held-out 8D R^2:", ", ".join(f"I={iv:g}: {rv:.4f}" for iv, rv in zip(oos["I_ho"], oos["r2_ho"])))

fig_all = bh.plot_gsk_neural_ode_overview(
    ref_bif, strat_bif, ep_base, eig_data, oos,
    FIG_DIR / "bifurcation_neural_ode_gast_solla_kennedy.png",
)
plt.show()
plt.close(fig_all)
print(f"Total script elapsed: {time.perf_counter() - t_demo_start:.2f}s")

# %% [markdown]
# ## Summary
#
# - Accurate local forecasting inside a narrow parameter window (`[56, 72] pA`)
#   does not identify off-manifold Jacobian structure or global bifurcations.
# - Combining **stratified global initialization** with **full-rank transverse
#   perturbations** and **multi-scale derivative standardization** lets a compact
#   `NeuralODE` recover the full 8D fold, Hopf, eigenvalue, and limit-cycle
#   diagram inside TVB's continuation engine.
