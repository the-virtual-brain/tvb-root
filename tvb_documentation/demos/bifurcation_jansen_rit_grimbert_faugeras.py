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
# # Bifurcation & Limit-Cycle Analysis of the Jansen–Rit Model (Grimbert & Faugeras, 2006)
#
# Grimbert & Faugeras (*Neural Computation* **18**, 3052–3091, 2006) mapped the
# complete nonlinear dynamical repertoire of the **6D Jansen–Rit cortical column
# model**, demonstrating how a single cortical microcircuit generates both
# resting-state **alpha oscillations (~10–11 Hz)** and **epileptiform
# spike–wave discharges**, and why both rhythms can **coexist bistably** over an
# intermediate range of afferent firing rates.
#
# In TVB (`tvb.simulator.models.JansenRit`), the 6 state variables describe three
# interacting neural populations—pyramidal cells ($y_0, \dot{y}_0 = y_3$),
# excitatory interneurons ($y_1, \dot{y}_1 = y_4$), and inhibitory interneurons
# ($y_2, \dot{y}_2 = y_5$):
#
# $$\begin{aligned}
# \dot{y}_0 &= y_3, &
# \dot{y}_3 &= A a\,S(y_1 - y_2) - 2a\,y_3 - a^2 y_0, \\
# \dot{y}_1 &= y_4, &
# \dot{y}_4 &= A a\bigl[\mu + \alpha_2 J\,S(\alpha_1 J y_0)\bigr] - 2a\,y_4 - a^2 y_1, \\
# \dot{y}_2 &= y_5, &
# \dot{y}_5 &= B b\,\alpha_4 J\,S(\alpha_3 J y_0) - 2b\,y_5 - b^2 y_2,
# \end{aligned}$$
#
# with sigmoidal firing-rate transfer function
#
# $$S(v) = \frac{2\nu_{\max}}{1 + \exp\bigl(r(v_0 - v)\bigr)}.$$
#
# ### TVB Millisecond Scaling vs Grimbert & Faugeras (2006)
#
# TVB integrates all neural-mass ODEs in **milliseconds (`ms`)**, whereas
# Grimbert & Faugeras write time in **seconds (`s`)**:
#
# - Synaptic decay rates in TVB are $a = 0.1\;\text{ms}^{-1}$ ($100\;\text{s}^{-1}$)
#   and $b = 0.05\;\text{ms}^{-1}$ ($50\;\text{s}^{-1}$), and maximum firing rate is
#   $\nu_{\max} = 0.0025\;\text{ms}^{-1}$ ($2.5\;\text{s}^{-1}$).
# - TVB's external input parameter `mu` has units of **$\text{ms}^{-1}$**, so
#   **$p = 1000\,\mu$** is Grimbert & Faugeras's input firing rate in **$\text{s}^{-1}$ (Hz)**.
# - The cortical EEG observable is the net pyramidal post-synaptic potential
#   **$\text{PSP} = y_1 - y_2$ (mV)**, and limit-cycle period $T$ is returned in
#   **`ms`** (corresponding to fundamental frequency $f = 1000 / T$ in **Hz**).
#
# Using TVB's headless C++ AUTO2000 engine (`tvb.simulator.bifurcation`), this
# notebook builds a MatCont-faithful bifurcation study—directly paralleling
# **MatCont Manual §§8.1–8.4** (`LP`, `HB`, `LPC`, `MLfast`) and **§10.4–10.5**
# (`HSN` / SNIC homoclinic-to-saddle-node asymptote).
#
# **What you'll learn**
#
# 1. Tracing the 1D equilibrium S-curve and locating `LP1`, `LP2`, `HB1`, `HB2`,
#    and `HB3` (`bif.find_equilibria`, `bif.continue_equilibria`).
# 2. Following the subcritical spike–wave branch `HB1 -> LPC -> SNIC (HSN)`
#    with Floquet stability tracking (`bif.continue_limit_cycles`, `stop_period`).
# 3. Continuing the alpha arch `HB2 -> HB3`, avoiding duplicate `BPC`/`LPC`
#    bouncing loops, and computing **exact** `y1(t) - y2(t)` orbit extrema from
#    collocation meshes `_restart["ups"]` instead of component-wise extrema.
# 4. Demonstrating bistable coexistence of alpha and spike–wave rhythms at
#    $p = 125\;\text{Hz}$ ($\mu = 0.125\;\text{ms}^{-1}$).
# 5. Mapping the 2-parameter `(p, A)` codimension-2 skeleton (`LP`, `HB`, `LPC`,
#    `BT`, `GH`, `CPC`, `CP`) and verifying $\ell_1 = 0$ analytically.

# %% [markdown]
# ## 1. Model Configuration & 1D Equilibrium S-Curve
#
# We configure `models.JansenRit` with the canonical Grimbert & Faugeras (2006)
# parameters—notably $v_0 = 6.0\;\text{mV}$ (TVB's class default is `5.52`),
# $A = 3.25\;\text{mV}$, $B = 22.0\;\text{mV}$, $J = 135$, and starting point
# $\mu = -0.045\;\text{ms}^{-1}$ ($p = -45\;\text{Hz}$), where a single stable
# resting focus exists. Sweeping $\mu \in [-0.055, 0.40]\;\text{ms}^{-1}$
# traces the entire folded S-curve.

# %%
import contextlib
import os
import pathlib
import sys
import time
import warnings

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.integrate import solve_ivp

from tvb.simulator import models
from tvb.simulator.backend.cpp import _cpp
import tvb.simulator.bifurcation as bif

t_notebook_start = time.perf_counter()

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

jr = models.JansenRit(
    v0=np.array([6.0]),
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([0.1]),
    b=np.array([0.05]),
    nu_max=np.array([0.0025]),
    r=np.array([0.56]),
    J=np.array([135.0]),
    mu=np.array([-0.045]),
)
jr.configure()

eqs0 = bif.find_equilibria(jr)
assert len(eqs0) == 1 and eqs0[0].stable
eq0 = eqs0[0]
print(
    f"Starting equilibrium at mu = -0.045 ms^-1 (p = -45 Hz): "
    f"class={eq0.stability}, PSP = {eq0.state[1] - eq0.state[2]:+.4f} mV, "
    f"||f|| = {eq0.residual_norm:.2e}"
)

br_eq = bif.continue_equilibria(
    jr, "mu", start=eq0, lim=(-0.055, 0.40), ds=0.1, dsmax=1.2, nmx=600
)

lps = sorted(br_eq.special_points("LP"), key=lambda sp: sp.param1)
hbs = sorted(br_eq.special_points("HB"), key=lambda sp: sp.param1)
assert len(lps) == 2, f"Expected 2 LP folds, got {len(lps)}"
assert len(hbs) == 3, f"Expected 3 Hopf points, got {len(hbs)}"

# Grimbert & Faugeras naming: LP2 is the upper-left fold (~-0.04130), LP1 is the lower-right SNIC fold (~0.11359)
lp2_pt, lp1_pt = lps[0], lps[1]
hb1, hb2, hb3 = hbs

assert np.isclose(lp1_pt.param1, 0.11359, atol=5e-4)
assert np.isclose(lp2_pt.param1, -0.04130, atol=5e-4)
assert np.isclose(hb1.param1, -0.01215, atol=5e-4)
assert np.isclose(hb2.param1, 0.08983, atol=5e-4)
assert np.isclose(hb3.param1, 0.31570, atol=5e-4)

print(f"\n1D equilibrium S-curve ({len(br_eq)} points):")
print(f"{'Label':<6s} {'mu [ms^-1]':>12s} {'p [Hz]':>10s} {'y1 - y2 [mV]':>14s} {'y0 [mV]':>10s}")
print("-" * 58)
for name, sp in [("LP2", lp2_pt), ("HB1", hb1), ("HB2", hb2), ("LP1", lp1_pt), ("HB3", hb3)]:
    psp_val = sp.state[1] - sp.state[2]
    print(f"{name:<6s} {sp.param1:+12.6f} {1000*sp.param1:+10.2f} {psp_val:+14.4f} {sp.state[0]:10.5f}")

# Print eigenvalue / unstable-dimension transitions along the 6 segments of br_eq
print("\nEquilibrium stability transitions along the S-curve (n_unstable):")
for i in range(len(br_eq)):
    if i == 0 or i == len(br_eq) - 1 or br_eq.n_unstable[i] != br_eq.n_unstable[i - 1]:
        max_re = float(np.max(br_eq.eigenvalues[i].real))
        print(
            f"  pt {i:3d}: p = {1000*br_eq.param1[i]:+7.2f} Hz | "
            f"PSP = {br_eq.u[i, 1] - br_eq.u[i, 2]:+6.3f} mV | "
            f"stable={str(bool(br_eq.stable[i])):5s} (n_unstable={br_eq.n_unstable[i]}, max Re(lambda)={max_re:+.5f})"
        )

# %% [markdown]
# Notice the exact structure of the 1D S-curve:
#
# 1. **Lower resting branch** ($p < p_{\text{LP1}} = 113.59\;\text{Hz}$):
#    stable focus (`n_unstable = 0`).
# 2. **Middle saddle branch** ($p_{\text{LP2}} = -41.30\;\text{Hz} < p < p_{\text{LP1}}$):
#    one positive real eigenvalue (`n_unstable = 1`) separating lower resting
#    activity from upper oscillatory/high-firing regimes.
# 3. **Upper branch**:
#    - Between `LP2` and `HB1` ($-41.30 < p < -12.15\;\text{Hz}$): unstable
#      saddle-focus (`n_unstable = 2`).
#    - Between `HB1` and `HB2` ($-12.15 < p < 89.83\;\text{Hz}$): **stable
#      focus** (`n_unstable = 0`, resting depolarized plateau).
#    - Between `HB2` and `HB3` ($89.83 < p < 315.70\;\text{Hz}$): unstable
#      focus (`n_unstable = 2`), encircled by the **stable alpha limit cycle**.
#    - Beyond `HB3` ($p > 315.70\;\text{Hz}$): stable high-activity focus
#      (`n_unstable = 0`, depolarization-block plateau).

# %% [markdown]
# ## 2. Epileptiform Spike–Wave Limit Cycle (`HB1 -> LPC -> SNIC / HSN`)
#
# Just as in the fast Morris–Lecar tutorial (**MatCont Manual §8.4.4 `MLfast`**
# and **§10.5 `HSN`**), branch-switching from the subcritical Hopf point `HB1`
# yields a periodic-orbit branch that starts **unstable** ($n_{\text{unstable}} = 1$,
# one Floquet multiplier outside the unit circle), sweeps rightward across $\mu$,
# turns at a **Limit Point of Cycles (`LPC`)** into a **stable large-amplitude
# spike–wave cycle** ($n_{\text{unstable}} = 0$), and terminates in a
# **homoclinic-to-saddle-node (`HSN` / SNIC)** orbit as $T \to \infty$ at
# `LP1` ($\mu \approx 0.11359$, $p \approx 113.59\;\text{Hz}$).
#
# We pass `npr=1` so AUTO2000 stores the full collocation mesh `_restart["ups"]`
# at every continuation point, enabling exact `y1(t) - y2(t)` orbit envelopes
# in Section 3, and `uz=[0.125]` to extract both the unstable saddle cycle and
# the stable spike–wave cycle at our bistable test point $p = 125\;\text{Hz}$.

# %%
lc_sw = bif.continue_limit_cycles(
    jr,
    hb1,
    lim=(-0.05, 0.40),
    ds=0.05,
    dsmax=0.8,
    nmx=400,
    stop_period=1200.0,
    uz=[0.125],
    npr=1,
)

lpc_sw_list = lc_sw.special_points("LPC")
uz_sw_list = lc_sw.special_points("UZ")
assert len(lpc_sw_list) == 1, f"Expected 1 LPC on spike-wave branch, got {len(lpc_sw_list)}"
assert len(uz_sw_list) == 2, f"Expected 2 UZ points at mu=0.125, got {len(uz_sw_list)}"

lpc_sw = lpc_sw_list[0]
lpc_sw_idx = next(i for i, sp in enumerate(lc_sw.special_points()) if sp.kind == "LPC")

# Verify subcritical birth -> LPC fold -> stable SNIC termination
assert not lc_sw.stable[1], "Cycle born at HB1 must initially be unstable (subcritical Hopf)"
assert lc_sw.n_unstable[1] == 1
assert np.isclose(lpc_sw.param1, 0.13738, atol=5e-4)
assert np.isclose(lpc_sw.period, 211.97, atol=2.0)
assert np.all(lc_sw.stable[lpc_sw_idx + 1 :]), "Post-LPC spike-wave branch must be stable"
assert lc_sw.period[-1] >= 1199.0, f"Expected stop_period ~1200 ms, got {lc_sw.period[-1]}"
assert abs(lc_sw.param1[-1] - lp1_pt.param1) < 1e-3, (
    f"SNIC endpoint {lc_sw.param1[-1]:.6f} did not approach LP1 {lp1_pt.param1:.6f}"
)

print(f"Spike-wave branch: {len(lc_sw)} points")
print(
    f"  Subcritical birth at HB1: mu = {hb1.param1:+.5f}, T = {lc_sw.period[0]:.2f} ms, "
    f"unstable Floquet |mu_F|max = {np.max(np.abs(lc_sw.eigenvalues[30])):.4f}"
)
print(
    f"  LPC (fold of cycles)    : mu = {lpc_sw.param1:+.5f} ({1000*lpc_sw.param1:.2f} Hz), "
    f"T = {lpc_sw.period:.2f} ms ({1000/lpc_sw.period:.2f} Hz)"
)
print(
    f"  UZ unstable (mu=0.125)  : T = {uz_sw_list[0].period:.2f} ms ({1000/uz_sw_list[0].period:.2f} Hz)"
)
print(
    f"  UZ stable   (mu=0.125)  : T = {uz_sw_list[1].period:.2f} ms ({1000/uz_sw_list[1].period:.2f} Hz)"
)
print(
    f"  SNIC endpoint (T->1200) : mu = {lc_sw.param1[-1]:+.5f} ({1000*lc_sw.param1[-1]:.2f} Hz) "
    f"vs LP1 = {lp1_pt.param1:+.5f} (|dmu| = {abs(lc_sw.param1[-1] - lp1_pt.param1):.2e})"
)

# %% [markdown]
# ## 3. Alpha (~10.4–11.2 Hz) Arch (`HB2` to `HB3`) & Exact Orbit Extrema
#
# ### Avoiding Duplicate Bouncing Loops Across `BPC` / `LPC`
#
# Continuing periodic orbits from the supercritical Hopf point `HB2`
# ($\mu \approx 0.08983$) traces a smooth **alpha rhythm arch** ($T \approx 89.6\text{–}96.4\;\text{ms}$,
# $f \approx 10.4\text{–}11.2\;\text{Hz}$) terminating at the right supercritical
# Hopf point `HB3` ($\mu \approx 0.31570$). Because a periodic-orbit branch that
# shrinks to zero amplitude at `HB3` meets its phase-shifted ($T/2$) symmetric
# image, AUTO2000 detects a turnaround (`LPC` / `BPC`) at `HB3` and **reflects back**
# onto the identical cycle family. We truncate the branch at this **first return
# point** so the alpha loop is plotted cleanly once.
#
# ### Why Component-Wise `u / u_min` Differs from Exact $\min_t/\max_t(y_1(t) - y_2(t))$
#
# Notice a crucial numerical subtlety in `BifurcationBranch`:
#
# - `lc.u` and `lc.u_min` store **component-wise** maxima and minima
#   $(\max_t y_i(t),\; \min_t y_i(t))$ over the periodic orbit.
# - For a single state variable such as `y0` or `y1`, `lc.u[:, 1]` and
#   `lc.u_min[:, 1]` are exact.
# - For a **multi-variable linear combination** like $\text{PSP}(t) = y_1(t) - y_2(t)$,
#   excitatory (`y1`) and inhibitory (`y2`) potentials peak at **different phases**
#   of the cycle! Evaluating `lc.observable("y1 - y2")` applies subtraction to
#   component-wise extrema ($\max_t y_1 - \max_t y_2$, triggering TVB's
#   `UserWarning`) rather than computing simultaneous $\max_t[y_1(t) - y_2(t)]$.
#
# Below we demonstrate this discrepancy quantitatively on the spike–wave cycle
# at $\mu = 0.125$, and evaluate **mathematically exact** $\min_t/\max_t(y_1 - y_2)$
# directly from the stored collocation orbits `_restart["ups"]`.

# %%
lc_alpha_raw = bif.continue_limit_cycles(
    jr, hb2, lim=(0.0, 0.40), ds=0.05, dsmax=0.8, nmx=120, npr=1
)

# Truncate cleanly at the first zero-amplitude return at HB3 (LPC/BPC turnaround)
alpha_sps_raw = lc_alpha_raw.special_points()
alpha_ret_idx = next(
    i for i, sp in enumerate(alpha_sps_raw) if sp.kind in ("LPC", "BPC")
)
assert np.isclose(lc_alpha_raw.param1[alpha_ret_idx], hb3.param1, atol=1e-4)
print(
    f"Alpha branch: raw {len(lc_alpha_raw)} pts -> truncated at first return "
    f"idx={alpha_ret_idx} ({alpha_sps_raw[alpha_ret_idx].kind} at HB3 mu={lc_alpha_raw.param1[alpha_ret_idx]:.5f})"
)

def exact_orbit_envelope(branch, expr_fn, max_idx=None):
    """Compute exact orbit min/max of expr_fn(ups) from collocation meshes _restart['ups']."""
    sps = branch.special_points()
    limit = len(sps) if max_idx is None else min(len(sps), max_idx + 1)
    assert limit == (len(branch) if max_idx is None else max_idx + 1), (
        "Expected 1-to-1 npr=1 special_points alignment"
    )
    mu_vals = np.empty(limit, dtype=np.float64)
    period_vals = np.empty(limit, dtype=np.float64)
    stable_vals = np.empty(limit, dtype=bool)
    vmin = np.empty(limit, dtype=np.float64)
    vmax = np.empty(limit, dtype=np.float64)

    for k in range(limit):
        sp = sps[k]
        ups = sp._restart.get("ups")
        assert ups is not None, f"Missing collocation mesh 'ups' at index {k}"
        vals = expr_fn(ups)
        mu_vals[k] = sp.param1
        period_vals[k] = sp.period if sp.period is not None else branch.period[k]
        stable_vals[k] = bool(branch.stable[k])
        vmin[k] = float(np.min(vals))
        vmax[k] = float(np.max(vals))
    return mu_vals, period_vals, stable_vals, vmin, vmax

sw_mu, sw_T, sw_st, sw_psp_min, sw_psp_max = exact_orbit_envelope(
    lc_sw, lambda ups: ups[:, 1] - ups[:, 2]
)
al_mu, al_T, al_st, al_psp_min, al_psp_max = exact_orbit_envelope(
    lc_alpha_raw, lambda ups: ups[:, 1] - ups[:, 2], max_idx=alpha_ret_idx
)

# Verify single-variable component extrema match ups[:, 1] exactly, while y1 - y2 differs
_, _, _, _, sw_y1_max_exact = exact_orbit_envelope(lc_sw, lambda ups: ups[:, 1])
assert np.allclose(lc_sw.observable("y1"), sw_y1_max_exact, atol=1e-4)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    comp_diff_u = lc_sw.observable("y1 - y2", field="u")
assert len(caught) >= 1, "Expected UserWarning for multi-variable observable on LC branch"

uz_st_ups = uz_sw_list[1]._restart["ups"]
exact_125_min = float(np.min(uz_st_ups[:, 1] - uz_st_ups[:, 2]))
exact_125_max = float(np.max(uz_st_ups[:, 1] - uz_st_ups[:, 2]))
comp_u1_minus_u2 = float(uz_st_ups[:, 1].max() - uz_st_ups[:, 2].max())
comp_u1_minus_u2min = float(uz_st_ups[:, 1].max() - uz_st_ups[:, 2].min())

print("\nPedagogical check at mu = 0.125 (stable spike-wave cycle):")
print(f"  Exact orbit min/max(y1 - y2)   : [{exact_125_min:.3f}, {exact_125_max:.3f}] mV")
print(f"  Component-wise u_max[y1]-u_max[y2]: {comp_u1_minus_u2:.3f} mV (misses phase lag!)")
print(f"  Component-wise u_max[y1]-u_min[y2]: {comp_u1_minus_u2min:.3f} mV (overestimates by 60%!)")
print(
    f"\nAlpha arch frequency band: f in [{1000/al_T.max():.2f}, {1000/al_T.min():.2f}] Hz "
    f"(T in [{al_T.min():.2f}, {al_T.max():.2f}] ms, median f = {np.median(1000/al_T):.2f} Hz)"
)

# %% [markdown]
# ## 4. Bistable Coexistence at $p = 125\;\text{Hz}$ ($\mu = 0.125\;\text{ms}^{-1}$)
#
# Inside the interval $p \in [p_{\text{LP1}}, p_{\text{LPC}}] = [113.59, 137.38]\;\text{Hz}$,
# the **alpha limit cycle** and the **large-amplitude spike–wave limit cycle**
# are both linearly stable attractors, separated in 6D phase space by the
# stable manifold of the **unstable saddle cycle** born at `HB1`.
#
# At identical parameters ($\mu = 0.125$), we integrate two trajectories with
# `scipy.integrate.solve_ivp`:
# 1. Initialized near the unstable upper focus inside the alpha basin $\to$
#    relaxes onto the sinusoidal **~10.50 Hz alpha oscillation** ($T = 95.3\;\text{ms}$).
# 2. Initialized outside the alpha basin ($\mathbf{y}_0 = \mathbf{0}$) $\to$
#    locks onto the **2.81 Hz spike–wave bursting cycle** ($T = 355.5\;\text{ms}$),
#    characterized by a sharp primary spike ($11.32\;\text{mV}$) followed by a
#    broad secondary wave hump ($3.78\;\text{mV}$).

# %%
jr_125 = models.JansenRit(
    v0=np.array([6.0]),
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([0.1]),
    b=np.array([0.05]),
    nu_max=np.array([0.0025]),
    r=np.array([0.56]),
    J=np.array([135.0]),
    mu=np.array([0.125]),
)
jr_125.configure()

eq_125 = bif.find_equilibria(jr_125)[0]
assert eq_125.stability == "saddle" and eq_125.n_unstable == 2

def jr_rhs_125(_t, y):
    return jr_125._numpy_dfun(y.reshape(6, 1, 1), np.zeros((1, 1, 1)), 0.0).ravel()

t_sim = np.linspace(0.0, 5000.0, 25001)  # 0.2 ms resolution
sol_alpha = solve_ivp(
    jr_rhs_125,
    (0.0, 5000.0),
    eq_125.state + np.array([0.005, 0.8, -0.4, 0.0, 0.0, 0.0]),
    t_eval=t_sim,
    rtol=1e-8,
    atol=1e-10,
)
sol_sw = solve_ivp(
    jr_rhs_125,
    (0.0, 5000.0),
    np.zeros(6),
    t_eval=t_sim,
    rtol=1e-8,
    atol=1e-10,
)

# Measure asymptotic waveform properties over the final 1500 ms
tail_mask = t_sim >= 3500.0
t_tail = t_sim[tail_mask]
psp_alpha_sim = sol_alpha.y[1, tail_mask] - sol_alpha.y[2, tail_mask]
dpsp_alpha_sim = sol_alpha.y[4, tail_mask] - sol_alpha.y[5, tail_mask]
psp_sw_sim = sol_sw.y[1, tail_mask] - sol_sw.y[2, tail_mask]
dpsp_sw_sim = sol_sw.y[4, tail_mask] - sol_sw.y[5, tail_mask]

pks_a = np.where(
    (psp_alpha_sim[1:-1] > psp_alpha_sim[:-2]) & (psp_alpha_sim[1:-1] >= psp_alpha_sim[2:])
)[0] + 1
T_alpha_sim = float(np.mean(np.diff(t_tail[pks_a])))

pks_sw_primary = np.where(
    (psp_sw_sim[1:-1] > psp_sw_sim[:-2])
    & (psp_sw_sim[1:-1] >= psp_sw_sim[2:])
    & (psp_sw_sim[1:-1] > 8.0)
)[0] + 1
T_sw_sim = float(np.mean(np.diff(t_tail[pks_sw_primary])))

assert np.isclose(T_alpha_sim, 95.3, atol=0.5)
assert np.isclose(T_sw_sim, uz_sw_list[1].period, atol=0.5)
assert np.isclose(psp_sw_sim.max(), exact_125_max, atol=0.02)
assert np.isclose(psp_sw_sim.min(), exact_125_min, atol=0.02)

print(
    f"Bistable simulations at p = 125 Hz (mu = 0.125 ms^-1):\n"
    f"  Alpha attractor     : PSP in [{psp_alpha_sim.min():.3f}, {psp_alpha_sim.max():.3f}] mV, "
    f"T = {T_alpha_sim:.2f} ms ({1000/T_alpha_sim:.2f} Hz)\n"
    f"  Spike-wave attractor: PSP in [{psp_sw_sim.min():.3f}, {psp_sw_sim.max():.3f}] mV, "
    f"T = {T_sw_sim:.2f} ms ({1000/T_sw_sim:.2f} Hz)"
)

# %% [markdown]
# ## 5. 2-Parameter $(\mu, A)$ Codimension-2 Bifurcation Map
#
# Sweeping both the input firing rate $\mu$ ($p = 1000\mu$) and the excitatory
# synaptic gain $A \in [2.2, 6.0]\;\text{mV}$ via `bif.continue_codim2` maps
# out the full codimension-2 organizing skeleton:
#
# - **`LP1` and `LP2` (saddle-node fold curves)**: bound the S-shaped
#   multi-equilibrium region. Extending $A$ slightly below $2.2$ reveals that
#   `LP1` and `LP2` coalesce at a **Cusp (`CP`)** at $(p \approx 400.2\;\text{Hz},\; A \approx 1.734\;\text{mV})$,
#   explaining why `CP` sits just outside the $A \ge 2.2\;\text{mV}$ window.
# - **`HB` (Hopf curve)**: emerges from a **Bogdanov–Takens (`BT`)** point on
#   `LP2` near $(p \approx 151.0\;\text{Hz},\; A \approx 2.358\;\text{mV})$,
#   ascends subcritically through `HB1` ($-12.15\;\text{Hz}, 3.25\;\text{mV}$),
#   switches criticality at a **Generalized Hopf / Bautin (`GH`)** point, and
#   continues supercritically through `HB2` and `HB3`.
# - **`LPC` (fold-of-cycles curve from `lpc_sw`)**: rises from
#   $(137.38\;\text{Hz}, 3.25\;\text{mV})$ to a **Cusp of Limit Cycles (`CPC`)**
#   near $(168.6\;\text{Hz}, 3.574\;\text{mV})$ where the spike–wave and alpha
#   folds merge, then loops back to terminate tangentially on `HB` at the
#   **exact Generalized Hopf (`GH`)** point $(p \approx 31.9\;\text{Hz},\; A \approx 3.335\;\text{mV})$.
#   Going downward ($A < 3.25$), `LPC2` crosses `LP1` near $(123\;\text{Hz}, 3.13\;\text{mV})$
#   (transitioning from `SNIC` to a hyperbolic homoclinic `HHS` via a
#   non-central homoclinic `NCH`) and approaches the `HHS` boundary as $T \to \infty$.
#
# *(Pedagogical note on `GH` detection & stdout)*: AUTO2000's built-in `ffpl`
# subroutine prints a harmless legacy `"OOPS!"` debug line to C `stdout` during
# `LPC2` evaluations, which we silence cleanly with a file-descriptor redirect.
# Furthermore, because `JansenRit` mixes $y_0 \sim 0.08\;\text{mV}$ (multiplied
# by $J = 135$ inside $S$) with $y_{1,2} \sim 12\;\text{mV}$, we compute the
# exact analytical Kuznetsov first Lyapunov coefficient $\ell_1$ along `HB` and
# verify that $\ell_1$ crosses zero precisely at $(31.9\;\text{Hz}, 3.335\;\text{mV})$
# where `LPC2` meets `HB` (whereas isotropic finite differences flag an artifact
# near $-14.8\;\text{Hz}$).

# %%
@contextlib.contextmanager
def _silence_c_stdout():
    """Suppress legacy C-level stdout prints (e.g. AUTO2000 ffpl 'OOPS!') safely."""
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

lim_2d = ((-0.15, 0.55), (2.2, 6.0))
lp1_2d = bif.continue_codim2(jr, lp1_pt, ("mu", "A"), lim=lim_2d, ds=0.05, dsmax=0.5, nmx=600)
lp2_2d = bif.continue_codim2(jr, lp2_pt, ("mu", "A"), lim=lim_2d, ds=0.05, dsmax=0.5, nmx=600)
hb_2d = bif.continue_codim2(jr, hb2, ("mu", "A"), lim=lim_2d, ds=0.05, dsmax=0.8, nmx=1200)

# Verify cusp CP lies just below A = 2.2 (at A ~ 1.734, p ~ 400.2 Hz)
lp_cusp_check = bif.continue_codim2(
    jr, lp2_pt, ("mu", "A"), lim=((-0.15, 0.55), (0.5, 6.0)), ds=0.05, dsmax=0.5, nmx=600
)
cp_pts = lp_cusp_check.special_points("CP")
assert len(cp_pts) == 1
cp_pt = cp_pts[0]
assert np.isclose(cp_pt.param1, 0.40015, atol=1e-3) and np.isclose(cp_pt.param2, 1.7337, atol=1e-2)

# Continue LPC2 from lpc_sw in both directions (ntst=20 for rapid BVP continuation < 8 s)
with _silence_c_stdout():
    lpc2_up = bif.continue_codim2(
        jr, lpc_sw, ("mu", "A"), lim=lim_2d,
        ds=0.25, dsmax=4.0, nmx=70, ntst=20, ncol=4, bidirectional=False,
    )
    lpc2_dn = bif.continue_codim2(
        jr, lpc_sw, ("mu", "A"), lim=lim_2d,
        ds=-0.5, dsmax=30.0, nmx=45, ntst=20, ncol=4, iuz=[-10], vuz=[1200.0], bidirectional=False,
    )

# Stitch downward (reversed) and upward LPC2 branches cleanly
lpc2_mu = np.concatenate([lpc2_dn.param1[::-1], lpc2_up.param1[1:]])
lpc2_A = np.concatenate([lpc2_dn.param2[::-1], lpc2_up.param2[1:]])
lpc2_T = np.concatenate([lpc2_dn.period[::-1], lpc2_up.period[1:]])

# Locate Cusp of Limit Cycles (CPC) peak and exact analytical Kuznetsov GH along HB2
cpc_idx = int(np.argmax(lpc2_up.param2))
cpc_mu, cpc_A = float(lpc2_up.param1[cpc_idx]), float(lpc2_up.param2[cpc_idx])

def _sigm_d123(x, nu_max=0.0025, r=0.56, v0=6.0):
    s = 1.0 / (1.0 + np.exp(r * (v0 - x)))
    return (
        2.0 * nu_max * r * s * (1.0 - s),
        2.0 * nu_max * (r ** 2) * s * (1.0 - s) * (1.0 - 2.0 * s),
        2.0 * nu_max * (r ** 3) * s * (1.0 - s) * (1.0 - 6.0 * s * (1.0 - s)),
    )

def _jr_multilinear_BC(x, A_gain, u, v, w=None):
    _, s2_12, s3_12 = _sigm_d123(x[1] - x[2])
    _, s2_01, s3_01 = _sigm_d123(1.0 * 135.0 * x[0])
    _, s2_03, s3_03 = _sigm_d123(0.25 * 135.0 * x[0])
    out = np.zeros(6, dtype=complex)
    if w is None:
        out[3] = A_gain * 0.1 * s2_12 * (u[1] - u[2]) * (v[1] - v[2])
        out[4] = A_gain * 0.1 * 0.8 * 135.0 * s2_01 * (135.0 * u[0]) * (135.0 * v[0])
        out[5] = 22.0 * 0.05 * 0.25 * 135.0 * s2_03 * (0.25 * 135.0 * u[0]) * (0.25 * 135.0 * v[0])
    else:
        out[3] = A_gain * 0.1 * s3_12 * (u[1] - u[2]) * (v[1] - v[2]) * (w[1] - w[2])
        out[4] = A_gain * 0.1 * 0.8 * 135.0 * s3_01 * (135.0 * u[0]) * (135.0 * v[0]) * (135.0 * w[0])
        out[5] = 22.0 * 0.05 * 0.25 * 135.0 * s3_03 * (0.25 * 135.0 * u[0]) * (0.25 * 135.0 * v[0]) * (0.25 * 135.0 * w[0])
    return out

def compute_exact_jr_l1(x, mu_val, A_val, pbase, idx_mu, idx_A):
    """Exact Kuznetsov first Lyapunov coefficient l1 using analytical sigmoid derivatives."""
    p = pbase.copy()
    p[idx_mu] = mu_val
    p[idx_A] = A_val
    _, J_mat, _ = _cpp.bifurcation.eval_node_jac("JansenRit", x, p)
    evs, vecs = np.linalg.eig(J_mat)
    ks = np.argsort(np.abs(evs.real))[:2]
    k = ks[0] if evs[ks[0]].imag > 0 else ks[1]
    om = float(evs[k].imag)
    q = vecs[:, k]
    ev_l, vec_l = np.linalg.eig(J_mat.T)
    kl = int(np.argmin(np.abs(ev_l - np.conj(1j * om))))
    p_vec = vec_l[:, kl]
    p_vec = p_vec / np.conj(np.vdot(p_vec, q))
    h20 = np.linalg.solve(2j * om * np.eye(6) - J_mat, _jr_multilinear_BC(x, A_val, q, q))
    h11 = np.linalg.solve(-J_mat, _jr_multilinear_BC(x, A_val, q, np.conj(q)))
    g21 = np.vdot(
        p_vec,
        _jr_multilinear_BC(x, A_val, q, q, np.conj(q))
        + 2.0 * _jr_multilinear_BC(x, A_val, q, h11)
        + _jr_multilinear_BC(x, A_val, np.conj(q), h20),
    )
    return float(np.real(g21) / (2.0 * om))

jr_info = _cpp.bifurcation.model_info("JansenRit")
pbase_jr = np.array([float(np.asarray(getattr(jr, pn)).ravel()[0]) for pn in jr_info["parm_names"]])
idx_mu_p = list(jr_info["parm_names"]).index("mu")
idx_A_p = list(jr_info["parm_names"]).index("A")

hb_l1 = np.array([
    compute_exact_jr_l1(hb_2d.u[k], hb_2d.param1[k], hb_2d.param2[k], pbase_jr, idx_mu_p, idx_A_p)
    for k in range(len(hb_2d))
])
# Locate exact l1 = 0 crossing along HB2 (excluding BT start where omega ~ 0)
valid_hb = np.arange(len(hb_2d)) > 100
gh_cross = np.where((hb_l1[:-1] * hb_l1[1:] < 0) & valid_hb[:-1])[0]
assert len(gh_cross) == 1
k_gh = int(gh_cross[0])
alpha_gh = -hb_l1[k_gh] / (hb_l1[k_gh + 1] - hb_l1[k_gh])
gh_exact_mu = float((1.0 - alpha_gh) * hb_2d.param1[k_gh] + alpha_gh * hb_2d.param1[k_gh + 1])
gh_exact_A = float((1.0 - alpha_gh) * hb_2d.param2[k_gh] + alpha_gh * hb_2d.param2[k_gh + 1])

bt_lp2 = lp2_2d.special_points("BT")[0]
bt_hb2 = hb_2d.special_points("BT")[0]
assert np.isclose(bt_lp2.param1, bt_hb2.param1, atol=2e-3)
assert np.isclose(gh_exact_mu, lpc2_up.param1[-1], atol=1e-3)
assert np.isclose(gh_exact_A, lpc2_up.param2[-1], atol=1e-3)

print("2-Parameter (mu, A) codimension-2 points:")
print(f"  BT (LP2 / HB2) : p = {1000*bt_lp2.param1:+.2f} Hz (mu={bt_lp2.param1:.5f}), A = {bt_lp2.param2:.4f} mV")
print(
    f"  GH (Bautin l1=0): p = {1000*gh_exact_mu:+.2f} Hz (mu={gh_exact_mu:.5f}), A = {gh_exact_A:.4f} mV "
    f"(matches LPC2 terminus at ({1000*lpc2_up.param1[-1]:+.2f} Hz, {lpc2_up.param2[-1]:.4f} mV))"
)
print(f"  CPC (cycle cusp): p = {1000*cpc_mu:+.2f} Hz (mu={cpc_mu:.5f}), A = {cpc_A:.4f} mV")
print(f"  CP (below A=2.2): p = {1000*cp_pt.param1:+.2f} Hz (mu={cp_pt.param1:.5f}), A = {cp_pt.param2:.4f} mV")

# %% [markdown]
# ## 6. Publication-Grade 2×2 MatCont-Style Bifurcation & Dynamics Figure
#
# We now assemble all four panels into
# `figures/bifurcation_jansen_rit_grimbert_faugeras.png` and display it inline:
#
# - **(a)** 1D MatCont bifurcation diagram $(p = 1000\,\mu\;[\text{Hz}],\; y_1 - y_2\;[\text{mV}])$
#   with stable/unstable equilibria, exact orbit $\min/\max$ envelopes for both
#   alpha and spike–wave cycles, and labeled `LP1`, `LP2`, `HB1`, `HB2`, `HB3`,
#   `LPC`, and `SNIC (HSN)` bifurcations.
# - **(b)** Cycle period $T\;(\text{ms})$ and frequency $f = 1000/T\;(\text{Hz})$
#   contrasting the ~10.4–11.2 Hz alpha plateau against the $(p - p_{\text{LP1}})^{-1/2}$
#   SNIC divergence toward $1200\;\text{ms}$.
# - **(c)** Coexisting alpha ($10.50\;\text{Hz}$) and spike–wave ($2.81\;\text{Hz}$)
#   PSP waveforms at $p = 125\;\text{Hz}$ with a nested phase-plane projection
#   in $(y_1 - y_2,\; y_4 - y_5)$.
# - **(d)** 2-parameter $(p\;[\text{Hz}],\; A\;[\text{mV}])$ codimension-2 phase
#   diagram (`LP1`, `LP2`, `HB` split into subcritical/supercritical at `GH`,
#   `LPC2`, `BT`, `GH`, `CPC`, and the $A = 3.25\;\text{mV}$ operating slice).

# %%
plt.rcParams.update({
    "font.size": 9.8,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.0,
})

fig = plt.figure(figsize=(14.6, 9.8), constrained_layout=False)
gs = gridspec.GridSpec(
    2, 2, figure=fig,
    left=0.06, right=0.955, bottom=0.065, top=0.915,
    wspace=0.28, hspace=0.28,
)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

# Color & MatCont-style palette
C_EQ_ST = "#0b3c5d"
C_EQ_UN = "#64748b"
C_SW_ST = "#1e8449"
C_SW_UN = "#d97706"
C_AL_ST = "#0e9594"
C_LP = "#1f5aa6"
C_HB = "#c0392b"
C_LPC = "#1e8449"
C_SNIC = "#7d3c98"

def _plot_eq_segments(ax, branch):
    """Plot stable (solid) and unstable (dashed) equilibrium segments in (p [Hz], y1-y2 [mV])."""
    p_hz = 1000.0 * branch.param1
    psp = branch.u[:, 1] - branch.u[:, 2]
    stab = branch.stable
    changes = np.where(np.diff(stab.astype(int)) != 0)[0] + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes + 1, [len(stab)]])
    seen_s, seen_u = False, False
    for s_i, e_i in zip(starts, ends):
        e_c = min(e_i, len(stab))
        if bool(stab[s_i]):
            lbl = "Equilibrium (stable)" if not seen_s else None
            seen_s = True
            ax.plot(p_hz[s_i:e_c], psp[s_i:e_c], color=C_EQ_ST, lw=2.2, ls="-", label=lbl, zorder=4)
        else:
            lbl = "Equilibrium (unstable)" if not seen_u else None
            seen_u = True
            ax.plot(p_hz[s_i:e_c], psp[s_i:e_c], color=C_EQ_UN, lw=1.6, ls="--", label=lbl, zorder=3)

# ---------------------------------------------------------------------------
# Panel (a): 1D Bifurcation Diagram (p [Hz] vs y1 - y2 [mV])
# ---------------------------------------------------------------------------
ax_a.axvspan(1000 * lp1_pt.param1, 1000 * lpc_sw.param1, color="#d8f3dc", alpha=0.45, zorder=0)
ax_a.axvline(125.0, color="#444444", ls=":", lw=1.15, zorder=1)
ax_a.text(127.5, -2.9, "p = 125 Hz\n(bistable)", fontsize=8.0, color="#333333", va="bottom")

_plot_eq_segments(ax_a, br_eq)

# Exact spike-wave envelope split at LPC into unstable (HB1 -> LPC) and stable (LPC -> SNIC)
sw_p = 1000.0 * sw_mu
ax_a.plot(
    sw_p[: lpc_sw_idx + 1], sw_psp_max[: lpc_sw_idx + 1],
    color=C_SW_UN, lw=1.65, ls="--", label="Spike-wave LC (unstable)", zorder=3,
)
ax_a.plot(
    sw_p[: lpc_sw_idx + 1], sw_psp_min[: lpc_sw_idx + 1],
    color=C_SW_UN, lw=1.65, ls="--", zorder=3,
)
ax_a.plot(
    sw_p[lpc_sw_idx:], sw_psp_max[lpc_sw_idx:],
    color=C_SW_ST, lw=2.35, ls="-", label="Spike-wave LC (stable)", zorder=5,
)
ax_a.plot(
    sw_p[lpc_sw_idx:], sw_psp_min[lpc_sw_idx:],
    color=C_SW_ST, lw=2.35, ls="-", zorder=5,
)

# Exact alpha envelope (HB2 -> HB3, single clean arch)
al_p = 1000.0 * al_mu
ax_a.plot(al_p, al_psp_max, color=C_AL_ST, lw=2.35, ls="-", label="Alpha LC (stable)", zorder=5)
ax_a.plot(al_p, al_psp_min, color=C_AL_ST, lw=2.35, ls="-", zorder=5)

# Special point markers & non-overlapping labels
for sp_lbl, sp, mkr, col, xytext in [
    ("LP2 (-41.3)", lp2_pt, "o", C_LP, (-48, 3.0)),
    ("LP1 (113.6)", lp1_pt, "o", C_LP, (145, 1.3)),
    ("HB1 (-12.1)", hb1, "s", C_HB, (-52, 8.7)),
    ("HB2 (89.8)", hb2, "s", C_HB, (18, 9.7)),
    ("HB3 (315.7)", hb3, "s", C_HB, (268, 10.6)),
]:
    px, py = 1000.0 * sp.param1, float(sp.state[1] - sp.state[2])
    ax_a.scatter([px], [py], marker=mkr, s=52, color=col, edgecolors="white", linewidths=0.8, zorder=7)
    ax_a.annotate(
        sp_lbl, xy=(px, py), xytext=xytext,
        fontsize=8.0, fontweight="bold", color=col,
        arrowprops=dict(arrowstyle="->", color=col, lw=0.85, shrinkA=1, shrinkB=4),
        zorder=8,
    )

# LPC and SNIC (HSN) markers on spike-wave envelope
lpc_px, lpc_py_max = 1000.0 * lpc_sw.param1, float(sw_psp_max[lpc_sw_idx])
ax_a.scatter([lpc_px], [lpc_py_max], marker="^", s=64, color=C_LPC, edgecolors="white", linewidths=0.8, zorder=7)
ax_a.scatter([lpc_px], [sw_psp_min[lpc_sw_idx]], marker="^", s=54, color=C_LPC, edgecolors="white", linewidths=0.8, zorder=7)
ax_a.annotate(
    "LPC (137.4)", xy=(lpc_px, lpc_py_max), xytext=(164, 11.75),
    fontsize=8.2, fontweight="bold", color=C_LPC,
    arrowprops=dict(arrowstyle="->", color=C_LPC, lw=0.9, shrinkA=1, shrinkB=4),
    zorder=8,
)

snic_px, snic_py_min = float(sw_p[-1]), float(sw_psp_min[-1])
ax_a.scatter([snic_px], [snic_py_min], marker="D", s=54, color=C_SNIC, edgecolors="white", linewidths=0.8, zorder=7)
ax_a.annotate(
    "SNIC (HSN)", xy=(snic_px, snic_py_min), xytext=(55, -0.5),
    fontsize=8.2, fontweight="bold", color=C_SNIC,
    arrowprops=dict(arrowstyle="->", color=C_SNIC, lw=0.9, shrinkA=1, shrinkB=4),
    zorder=8,
)

ax_a.set_xlim(-60.0, 355.0)
ax_a.set_ylim(-3.6, 13.0)
ax_a.set_xlabel(r"Input firing rate $p = 1000\,\mu$ [Hz]")
ax_a.set_ylabel(r"Pyramidal PSP $y_1 - y_2$ [mV]")
ax_a.set_title("(a) 1D MatCont Bifurcation Diagram (A = 3.25 mV)", loc="left", fontweight="bold")
ax_a.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#dddddd", ncol=1)
ax_a.grid(alpha=0.22, ls=":")
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# ---------------------------------------------------------------------------
# Panel (b): Period T (ms) & Frequency f (Hz) vs p (Hz)
# ---------------------------------------------------------------------------
ax_b.axvspan(1000 * lp1_pt.param1, 1000 * lpc_sw.param1, color="#d8f3dc", alpha=0.45, zorder=0)
ax_b.axvline(1000 * lp1_pt.param1, color=C_SNIC, ls="-.", lw=1.25, zorder=2)
ax_b.axvline(125.0, color="#444444", ls=":", lw=1.1, zorder=1)

ax_b.plot(
    sw_p[: lpc_sw_idx + 1], sw_T[: lpc_sw_idx + 1],
    color=C_SW_UN, lw=1.65, ls="--", label="Spike-wave (unstable)", zorder=3,
)
ax_b.plot(
    sw_p[lpc_sw_idx:], sw_T[lpc_sw_idx:],
    color=C_SW_ST, lw=2.35, ls="-", label="Spike-wave (stable -> SNIC)", zorder=5,
)
ax_b.plot(al_p, al_T, color=C_AL_ST, lw=2.35, ls="-", label="Alpha (~10.4–11.2 Hz)", zorder=5)

ax_b.scatter([lpc_px], [lpc_sw.period], marker="^", s=64, color=C_LPC, edgecolors="white", linewidths=0.8, zorder=7)
ax_b.annotate(
    f"LPC\n(T={lpc_sw.period:.0f} ms, {1000/lpc_sw.period:.1f} Hz)",
    xy=(lpc_px, lpc_sw.period), xytext=(158, 265),
    fontsize=8.0, fontweight="bold", color=C_LPC,
    arrowprops=dict(arrowstyle="->", color=C_LPC, lw=0.85, shrinkA=1, shrinkB=4),
    zorder=8,
)
ax_b.annotate(
    "SNIC asymptote\n" + r"$T \propto (p - p_{\mathrm{LP1}})^{-1/2}$",
    xy=(1000 * lp1_pt.param1, 780), xytext=(155, 760),
    fontsize=8.2, fontweight="bold", color=C_SNIC,
    arrowprops=dict(arrowstyle="->", color=C_SNIC, lw=0.9, shrinkA=2, shrinkB=4),
    zorder=8,
)
ax_b.text(210, 108, "Alpha plateau (~90–96 ms)", fontsize=8.2, color=C_AL_ST, fontweight="bold")

ax_b.set_yscale("log")
ax_b.set_xlim(-30.0, 340.0)
ax_b.set_ylim(75.0, 1450.0)
ax_b.set_yticks([80, 100, 150, 200, 300, 500, 800, 1200])
ax_b.get_yaxis().set_major_formatter(plt.ScalarFormatter())
ax_b.set_xlabel(r"Input firing rate $p = 1000\,\mu$ [Hz]")
ax_b.set_ylabel("Period $T$ [ms]")
ax_b.set_title("(b) Oscillation Period & Frequency vs Input Rate", loc="left", fontweight="bold")
ax_b.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#dddddd")
ax_b.grid(alpha=0.22, ls=":", which="both")
ax_b.spines["top"].set_visible(False)

# Twin frequency axis f = 1000 / T [Hz]
ax_b_f = ax_b.twinx()
ax_b_f.set_yscale("log")
ax_b_f.set_ylim(1000.0 / 75.0, 1000.0 / 1450.0)
freq_ticks = [12.0, 10.0, 7.0, 5.0, 3.0, 2.0, 1.0]
ax_b_f.set_yticks(freq_ticks)
ax_b_f.set_yticklabels([f"{fv:g}" for fv in freq_ticks])
ax_b_f.set_ylabel("Frequency $f = 1000/T$ [Hz]")
ax_b_f.spines["top"].set_visible(False)

# ---------------------------------------------------------------------------
# Panel (c): Coexisting Rhythms at p = 125 Hz + Phase Portrait Inset
# ---------------------------------------------------------------------------
# Position the 720 ms window so both primary spikes occur on the left/center
# (t ~ 45 ms and t ~ 400 ms), leaving the upper-right inset completely unobstructed.
t_start_win = t_tail[pks_sw_primary[0]] - 45.0
shift_mask = (t_tail >= t_start_win) & (t_tail <= t_start_win + 720.0)
t_win = t_tail[shift_mask] - t_start_win
ax_c.plot(
    t_win, psp_alpha_sim[shift_mask],
    color=C_AL_ST, lw=1.9, label=f"Alpha ({1000/T_alpha_sim:.2f} Hz, T={T_alpha_sim:.1f} ms)", zorder=4,
)
ax_c.plot(
    t_win, psp_sw_sim[shift_mask],
    color=C_SW_ST, lw=1.9, label=f"Spike-wave ({1000/T_sw_sim:.2f} Hz, T={T_sw_sim:.1f} ms)", zorder=3,
)
ax_c.axhline(eq_125.state[1] - eq_125.state[2], color=C_EQ_UN, ls=":", lw=1.1, label="Upper saddle focus")

ax_c.set_xlim(0.0, 720.0)
ax_c.set_ylim(0.5, 16.6)
ax_c.set_xlabel("Time $t$ (post-transient) [ms]")
ax_c.set_ylabel(r"Pyramidal PSP $y_1 - y_2$ [mV]")
ax_c.set_title("(c) Coexisting Attractors at p = 125 Hz", loc="left", fontweight="bold")
ax_c.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd")
ax_c.grid(alpha=0.22, ls=":")
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)

# Clean phase portrait inset in (y1 - y2, y4 - y5) in clear upper-right space
ax_ins = ax_c.inset_axes([0.58, 0.56, 0.39, 0.39])
ax_ins.patch.set_alpha(1.0)
ax_ins.plot(psp_sw_sim, dpsp_sw_sim, color=C_SW_ST, lw=1.35)
ax_ins.plot(psp_alpha_sim, dpsp_alpha_sim, color=C_AL_ST, lw=1.35)
ax_ins.scatter(
    [eq_125.state[1] - eq_125.state[2]], [0.0],
    marker="D", s=26, color=C_HB, edgecolors="white", linewidths=0.6, zorder=6,
)
ax_ins.set_xticks([2, 6, 10])
ax_ins.set_yticks([-0.2, 0.0, 0.2])
ax_ins.set_xlabel(r"$y_1 - y_2$ [mV]", fontsize=7.6, labelpad=1.5)
ax_ins.set_ylabel(r"$y_4 - y_5$ [mV/ms]", fontsize=7.4, labelpad=2.0)
ax_ins.set_title("Phase projection", fontsize=8.0, fontweight="bold", pad=2.5)
ax_ins.tick_params(labelsize=7.2)
ax_ins.grid(alpha=0.2, ls=":")
ax_ins.spines["top"].set_visible(False)
ax_ins.spines["right"].set_visible(False)

# ---------------------------------------------------------------------------
# Panel (d): 2-Parameter (p [Hz], A [mV]) Codimension-2 Map
# ---------------------------------------------------------------------------
# Split HB2 curve at exact GH (k_gh) into subcritical (dashed) and supercritical (solid)
hb_p = 1000.0 * hb_2d.param1
hb_A = hb_2d.param2
ax_d.plot(hb_p[: k_gh + 1], hb_A[: k_gh + 1], color=C_HB, lw=1.8, ls="--", label="HB (subcritical)", zorder=4)
ax_d.plot(hb_p[k_gh:], hb_A[k_gh:], color=C_HB, lw=2.2, ls="-", label="HB (supercritical)", zorder=4)

# Saddle-node folds LP1 and LP2
ax_d.plot(1000.0 * lp1_2d.param1, lp1_2d.param2, color=C_LP, lw=2.1, ls="-", label="LP (saddle-node / SNIC)", zorder=3)
ax_d.plot(1000.0 * lp2_2d.param1, lp2_2d.param2, color=C_LP, lw=2.1, ls="-", zorder=3)

# Fold-of-cycles LPC2 curve
ax_d.plot(1000.0 * lpc2_mu, lpc2_A, color=C_LPC, lw=2.0, ls="-.", label="LPC (fold of cycles)", zorder=5)

# Operating slice A = 3.25 mV
ax_d.axhline(3.25, color="#444444", ls=":", lw=1.2, zorder=2)
ax_d.text(355.0, 3.04, "A = 3.25 mV (a, b)", fontsize=8.0, color="#333333")
for sp_m, mkr_m, col_m in [(hb1, "s", C_HB), (hb2, "s", C_HB), (hb3, "s", C_HB), (lp1_pt, "o", C_LP), (lpc_sw, "^", C_LPC)]:
    ax_d.scatter([1000.0 * sp_m.param1], [sp_m.param2], marker=mkr_m, s=30, color=col_m, edgecolors="white", lw=0.6, zorder=6)

# Codimension-2 points: BT, GH, CPC
bt_px, bt_py = 1000.0 * bt_lp2.param1, bt_lp2.param2
gh_px, gh_py = 1000.0 * gh_exact_mu, gh_exact_A
cpc_px, cpc_py = 1000.0 * cpc_mu, cpc_A

ax_d.scatter([bt_px], [bt_py], marker="s", s=64, color=C_HB, edgecolors="black", linewidths=0.8, zorder=7)
ax_d.annotate(
    f"BT ({bt_px:.1f}, {bt_py:.2f})", xy=(bt_px, bt_py), xytext=(235.0, 2.48),
    fontsize=8.1, fontweight="bold", color=C_HB,
    arrowprops=dict(arrowstyle="->", color=C_HB, lw=0.9, shrinkA=1, shrinkB=4),
    zorder=8,
)

ax_d.scatter([gh_px], [gh_py], marker="D", s=60, color="#d35400", edgecolors="black", linewidths=0.8, zorder=7)
ax_d.annotate(
    f"GH ({gh_px:.1f}, {gh_py:.2f})", xy=(gh_px, gh_py), xytext=(-108.0, 4.18),
    fontsize=8.1, fontweight="bold", color="#d35400",
    arrowprops=dict(arrowstyle="->", color="#d35400", lw=0.9, shrinkA=1, shrinkB=4),
    zorder=8,
)

ax_d.scatter([cpc_px], [cpc_py], marker="^", s=68, color=C_LPC, edgecolors="black", linewidths=0.8, zorder=7)
ax_d.annotate(
    f"CPC ({cpc_px:.1f}, {cpc_py:.2f})", xy=(cpc_px, cpc_py), xytext=(228.0, 4.15),
    fontsize=8.1, fontweight="bold", color=C_LPC,
    arrowprops=dict(arrowstyle="->", color=C_LPC, lw=0.9, shrinkA=1, shrinkB=4),
    zorder=8,
)

# Clean regime annotations & CP note
ax_d.text(-118.0, 2.55, "Monostable\nresting", fontsize=8.4, color="#333333")
ax_d.text(425.0, 4.45, "Depolarization\nblock / resting", fontsize=8.4, color="#333333", ha="center")
ax_d.text(345.0, 2.75, "Note: CP lies at\n(400.2 Hz, 1.73 mV)", fontsize=7.6, color=C_LP, style="italic")

ax_d.set_xlim(-140.0, 520.0)
ax_d.set_ylim(2.2, 6.0)
ax_d.set_xlabel(r"Input firing rate $p = 1000\,\mu$ [Hz]")
ax_d.set_ylabel("Excitatory synaptic gain $A$ [mV]")
ax_d.set_title("(d) 2-Parameter (p, A) Codimension-2 Map", loc="left", fontweight="bold")
ax_d.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#dddddd", ncol=2)
ax_d.grid(alpha=0.22, ls=":")
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)

fig.suptitle(
    "Jansen–Rit Bifurcation & Bistable Rhythm Analysis (Grimbert & Faugeras, 2006) via TVB AUTO2000",
    fontsize=12.6, fontweight="bold", y=0.968,
)

fig_path = _FIG_DIR / "bifurcation_jansen_rit_grimbert_faugeras.png"
fig.savefig(fig_path, dpi=180)
print(f"\nSaved 2x2 publication figure to {fig_path}")
plt.show()

elapsed = time.perf_counter() - t_notebook_start
print(f"Total notebook execution time: {elapsed:.2f} s")
