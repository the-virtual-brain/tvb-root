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
# complete nonlinear dynamics of the **6D Jansen–Rit cortical column model**,
# showing how a single microcircuit generates both resting-state **alpha rhythms
# (~10–11 Hz)** and **epileptiform spike–wave discharges**, and why both
# rhythms can **coexist bistably** over an intermediate range of afferent firing rates.
#
# In TVB (`tvb.simulator.models.JansenRit`), the 6 state variables track
# pyramidal cells ($y_0, \dot{y}_0 = y_3$), excitatory interneurons
# ($y_1, \dot{y}_1 = y_4$), and inhibitory interneurons ($y_2, \dot{y}_2 = y_5$):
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
# where $S(v) = 2\nu_{\max} / \bigl(1 + \exp(r(v_0 - v))\bigr)$.
#
# ### TVB Millisecond Scaling vs. Grimbert & Faugeras (2006)
#
# TVB integrates neural-mass models in **milliseconds (`ms`)**, whereas Grimbert &
# Faugeras use **seconds (`s`)**:
# - Synaptic rates $a = 0.1\;\text{ms}^{-1}$ ($100\;\text{s}^{-1}$) and
#   $b = 0.05\;\text{ms}^{-1}$ ($50\;\text{s}^{-1}$), with $\nu_{\max} = 0.0025\;\text{ms}^{-1}$.
# - TVB's external drive `mu` is in $\text{ms}^{-1}$, so **$p = 1000\,\mu$**
#   gives the input firing rate in **Hz ($\text{s}^{-1}$)**.
# - The EEG observable is pyramidal membrane potential **$\text{PSP} = y_1 - y_2$ (mV)**,
#   and returned limit-cycle periods $T$ are in **ms** ($f = 1000/T\;\text{Hz}$).
#
# **Practical skills covered**
#
# 1. Tracing a folded 6D equilibrium S-curve and locating `LP1`, `LP2`, `HB1`, `HB2`, `HB3`.
# 2. Branch-switching from `HB` to trace limit cycles up to a **SNIC (`stop_period`)**
#    and trapping a subcritical **Limit Point of Cycles (`LPC`)**.
# 3. Trimming zero-amplitude Hopf-to-Hopf bouncing loops (`bh.trim_lc_at_turnaround`)
#    and extracting **exact** multi-variable orbit envelopes (`y1 - y2`) via `npr=1`.
# 4. Verifying bistable coexistence at $p = 125\;\text{Hz}$ and mapping the full
#    2-parameter $(\mu, A)$ codimension-2 diagram (`LP`, `HB`, `LPC`, `BT`, `GH`, `CPC`).

# %% [markdown]
# ## 1. Model Setup & 1D Equilibrium S-Curve
#
# Notice a subtle trait difference: Grimbert & Faugeras use $v_0 = 6.0\;\text{mV}$
# (whereas TVB's class default is `5.52`), alongside $A = 3.25\;\text{mV}$,
# $B = 22.0\;\text{mV}$, and $J = 135$. Starting at $\mu = -0.045\;\text{ms}^{-1}$
# ($p = -45\;\text{Hz}$) puts the column on a unique stable resting focus, from
# which `bif.continue_equilibria` sweeps the entire folded S-curve across
# $\mu \in [-0.055, 0.40]$.

# %%
import pathlib
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

from tvb.simulator import models
import tvb.simulator.bifurcation as bif

for _p in (pathlib.Path("."), pathlib.Path("tvb_documentation/demos"), pathlib.Path("demos")):
    if (_p / "bifurcation_helpers.py").is_file() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import bifurcation_helpers as bh

t_notebook_start = time.perf_counter()
FIG_DIR = bh.figures_dir()

jr = bh.make_jansen_rit_gf2006(mu=-0.045, a_gain=3.25)
eqs0 = bif.find_equilibria(jr)
assert len(eqs0) == 1 and eqs0[0].stable

br_eq = bif.continue_equilibria(jr, "mu", start=eqs0[0], lim=(-0.055, 0.40), ds=0.1, dsmax=1.2, nmx=600)
lps = sorted(br_eq.special_points("LP"), key=lambda sp: sp.param1)
hbs = sorted(br_eq.special_points("HB"), key=lambda sp: sp.param1)
assert len(lps) == 2 and len(hbs) == 3

lp2_pt, lp1_pt = lps[0], lps[1]
hb1, hb2, hb3 = hbs
assert np.isclose(lp1_pt.param1, 0.11359, atol=5e-4) and np.isclose(lp2_pt.param1, -0.04130, atol=5e-4)
assert np.isclose(hb1.param1, -0.01215, atol=5e-4) and np.isclose(hb2.param1, 0.08983, atol=5e-4)

bh.print_special_points(br_eq, kinds=("LP", "HB"), param_scale=1000.0, param_unit="Hz", title="1D Equilibrium S-curve points:")

# Minor figure 1: plot the 1D equilibrium S-curve in (p [Hz], PSP = y1 - y2 [mV])
fig_s, ax_s = plt.subplots(figsize=(6.8, 3.8))
bh.plot_equilibrium_segments(ax_s, br_eq, y_values=br_eq.u[:, 1] - br_eq.u[:, 2], param_scale=1000.0)
for lbl, sp, mk, col in [("LP2", lp2_pt, "o", "#1f5aa6"), ("LP1", lp1_pt, "o", "#1f5aa6"),
                         ("HB1", hb1, "s", "#c0392b"), ("HB2", hb2, "s", "#c0392b"), ("HB3", hb3, "s", "#c0392b")]:
    ax_s.plot(1000 * sp.param1, sp.state[1] - sp.state[2], mk, color=col, ms=6)
    ax_s.annotate(lbl, (1000 * sp.param1, sp.state[1] - sp.state[2]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=col)
ax_s.set(xlim=(-60, 360), xlabel="Input rate $p = 1000\\,\\mu$ [Hz]", ylabel="PSP $y_1 - y_2$ [mV]", title="Jansen–Rit 1D Equilibrium S-Curve")
ax_s.legend(loc="lower right", fontsize=8)
ax_s.grid(alpha=0.22)
fig_s.tight_layout()
plt.show()
plt.close(fig_s)

# %% [markdown]
# ## 2. Epileptiform Spike–Wave Limit Cycle (`HB1 -> LPC -> SNIC`)
#
# Branch-switching from the subcritical Hopf point `HB1` starts an **unstable**
# periodic orbit ($n_{\text{unstable}} = 1$) that turns around at a **Limit Point
# of Cycles (`LPC`)** into a **stable large-amplitude spike–wave cycle** before
# terminating via a **saddle-node on invariant circle (SNIC)** homoclinic limit
# ($T \to \infty$) as it collides with `LP1` ($\mu \approx 0.11359$).
#
# **Two useful options in `bif.continue_limit_cycles`:**
# - `stop_period=1200.0`: halts continuation cleanly once the period approaches
#   homoclinic blowup instead of stalling on tiny steps near `LP1`.
# - `npr=1`: saves the full collocation orbit mesh `_restart["ups"]` at every
#   step (see Section 3 below), and `uz=[0.125]` pinpoints exact orbits at $p = 125\;\text{Hz}$.

# %%
lc_sw = bif.continue_limit_cycles(
    jr, hb1, lim=(-0.05, 0.40),
    ds=0.05, dsmax=0.8, nmx=400,
    stop_period=1200.0, uz=[0.125], npr=1,
)

lpc_sw_list = lc_sw.special_points("LPC")
uz_sw_list = lc_sw.special_points("UZ")
assert len(lpc_sw_list) == 1 and len(uz_sw_list) == 2

lpc_sw = lpc_sw_list[0]
lpc_sw_idx = next(i for i, sp in enumerate(lc_sw.special_points()) if sp.kind == "LPC")
assert not lc_sw.stable[1] and np.all(lc_sw.stable[lpc_sw_idx + 1 :])
assert np.isclose(lpc_sw.param1, 0.13738, atol=5e-4) and abs(lc_sw.param1[-1] - lp1_pt.param1) < 1e-3

print(f"Spike-wave branch ({len(lc_sw)} pts): LPC at p={1000*lpc_sw.param1:.2f} Hz (T={lpc_sw.period:.1f} ms)")
print(f"SNIC endpoint (T={lc_sw.period[-1]:.1f} ms) approaches LP1={1000*lp1_pt.param1:.2f} Hz")

# %% [markdown]
# ## 3. Alpha Arch (`HB2 -> HB3`) & Exact Multi-Variable Orbit Extrema
#
# Continuing periodic orbits from `HB2` traces a smooth **~10.4–11.2 Hz alpha arch**
# that collapses back onto the equilibrium curve at `HB3`. Two practical rules make
# limit-cycle diagrams accurate:
#
# 1. **Trim bouncing loops:** When an `LC` branch reaches zero amplitude at a
#    second Hopf (`HB3`), continuation detects a turnaround (`LPC`/`BPC`) and
#    reflects back onto the phase-shifted duplicate branch. Using
#    `bh.trim_lc_at_turnaround(lc_alpha_raw)` stops cleanly at the first return.
# 2. **Exact envelopes for `y1 - y2`:** `lc.u` and `lc.u_min` record component-wise
#    extrema ($\max_t y_i, \min_t y_i$). Because `y1` and `y2` peak at different
#    phases, evaluating `lc.observable("y1 - y2")` directly triggers a warning and
#    can misestimate amplitudes by 60%. With `npr=1`, `bh.exact_lc_observable_envelope`
#    evaluates exact $\min_t / \max_t (y_1(t) - y_2(t))$ over each stored orbit mesh.

# %%
lc_alpha_raw = bif.continue_limit_cycles(jr, hb2, lim=(0.0, 0.40), ds=0.05, dsmax=0.8, nmx=120, npr=1)
lc_alpha, alpha_ret_idx = bh.trim_lc_at_turnaround(lc_alpha_raw)
assert np.isclose(lc_alpha.param1[-1], hb3.param1, atol=1e-4)

sw_env = bh.exact_lc_observable_envelope(lc_sw, lambda ups: ups[:, 1] - ups[:, 2])
al_env = bh.exact_lc_observable_envelope(lc_alpha, lambda ups: ups[:, 1] - ups[:, 2])

# Verify single-variable observable parity vs multi-variable UserWarning
assert np.allclose(lc_sw.observable("y1"), bh.exact_lc_observable_envelope(lc_sw, lambda ups: ups[:, 1])["vmax"], atol=1e-4)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _ = lc_sw.observable("y1 - y2", field="u")
assert len(caught) >= 1

uz_ups = uz_sw_list[1]._restart["ups"]
exact_125_min, exact_125_max = float(np.min(uz_ups[:, 1] - uz_ups[:, 2])), float(np.max(uz_ups[:, 1] - uz_ups[:, 2]))
print(f"Exact PSP range at mu=0.125: [{exact_125_min:.3f}, {exact_125_max:.3f}] mV "
      f"(vs naive max(y1)-min(y2)={uz_ups[:, 1].max() - uz_ups[:, 2].min():.3f} mV)")

# Minor figure 2: full 1D bifurcation diagram + period T(p) curve
sp1d = {"LP1": lp1_pt, "LP2": lp2_pt, "HB1": hb1, "HB2": hb2, "HB3": hb3, "LPC": lpc_sw, "lpc_idx": lpc_sw_idx}
fig_1d_full = bh.plot_jansen_rit_1d_and_period(br_eq, sw_env, al_env, sp1d)
plt.show()
plt.close(fig_1d_full)

# %% [markdown]
# ## 4. Bistable Coexistence at $p = 125\;\text{Hz}$ ($\mu = 0.125\;\text{ms}^{-1}$)
#
# Inside $[p_{\mathrm{LP1}}, p_{\mathrm{LPC}}] = [113.59, 137.38]\;\text{Hz}$,
# both the **~10.5 Hz alpha cycle** and the **~2.8 Hz spike–wave cycle** are
# linearly stable. Calling `bh.simulate_jansen_rit_bistable` integrates two
# initial conditions at identical parameters ($\mu = 0.125$) and checks that
# the simulated spike–wave waveform reproduces the exact AUTO2000 period and
# amplitude envelope.

# %%
bistable_data = bh.simulate_jansen_rit_bistable(mu=0.125)
assert np.isclose(bistable_data["T_alpha"], 95.3, atol=0.5)
assert np.isclose(bistable_data["T_sw"], uz_sw_list[1].period, atol=0.5)
assert np.isclose(bistable_data["psp_sw"].max(), exact_125_max, atol=0.02)

print(
    f"Alpha    : T={bistable_data['T_alpha']:.2f} ms ({1000/bistable_data['T_alpha']:.2f} Hz)\n"
    f"Spike-wave: T={bistable_data['T_sw']:.2f} ms ({1000/bistable_data['T_sw']:.2f} Hz)"
)

# Minor figure 3: coexisting time series + phase projection at p = 125 Hz
fig_bis = bh.plot_jansen_rit_bistable(bistable_data)
plt.show()
plt.close(fig_bis)

# %% [markdown]
# ## 5. 2-Parameter $(\mu, A)$ Codimension-2 Map
#
# Next, `bh.continue_jansen_rit_codim2` continues `LP1`, `LP2`, `HB`, and `LPC`
# in $(\mu, A)$ (with `bh.silence_c_stdout()` muting harmless legacy C `ffpl`
# stdout noise), locating:
# - **Bogdanov–Takens (`BT`)** where `HB` terminates on `LP2`,
# - **Cusp of Limit Cycles (`CPC`)** at the peak of the `LPC2` arch,
# - **Generalized Hopf / Bautin (`GH`)** where the exact analytical Kuznetsov first
#   Lyapunov coefficient $\ell_1 = 0$ and `LPC2` meets `HB` tangentially, and
# - **Cusp (`CP`)** on `LP2` just below $A = 2.2\;\text{mV}$.

# %%
codim2_data = bh.continue_jansen_rit_codim2(jr, lp1_pt, lp2_pt, hb2, lpc_sw)
cp_pt = codim2_data["cp_pt"]
assert np.isclose(cp_pt.param1, 0.40015, atol=1e-3) and np.isclose(cp_pt.param2, 1.7337, atol=1e-2)
assert np.isclose(codim2_data["bt_lp2"].param1, codim2_data["bt_hb2"].param1, atol=2e-3)
assert np.isclose(codim2_data["gh_mu"], codim2_data["lpc2_up"].param1[-1], atol=1e-3)
assert np.isclose(codim2_data["gh_A"], codim2_data["lpc2_up"].param2[-1], atol=1e-3)

print(
    f"BT  : p={1000*codim2_data['bt_lp2'].param1:+.2f} Hz, A={codim2_data['bt_lp2'].param2:.4f} mV\n"
    f"GH  : p={1000*codim2_data['gh_mu']:+.2f} Hz, A={codim2_data['gh_A']:.4f} mV\n"
    f"CPC : p={1000*codim2_data['cpc_mu']:+.2f} Hz, A={codim2_data['cpc_A']:.4f} mV\n"
    f"CP  : p={1000*cp_pt.param1:+.2f} Hz, A={cp_pt.param2:.4f} mV"
)

# Minor figure 4: standalone 2-parameter phase diagram in (p, A)
fig_c2 = bh.plot_jansen_rit_codim2_map(codim2_data, sp1d)
plt.show()
plt.close(fig_c2)

# %% [markdown]
# ## 6. Complete 2×2 Jansen–Rit Bifurcation & Dynamics Overview
#
# Finally we combine all four views into `figures/bifurcation_jansen_rit_grimbert_faugeras.png`.

# %%
fig_all = bh.plot_jansen_rit_overview(
    br_eq, sw_env, al_env, sp1d, bistable_data, codim2_data,
    FIG_DIR / "bifurcation_jansen_rit_grimbert_faugeras.png",
)
plt.show()
plt.close(fig_all)
print(f"Total notebook elapsed: {time.perf_counter() - t_notebook_start:.2f} s")

# %% [markdown]
# ## Summary
#
# - `bif.continue_equilibria` and `bif.continue_limit_cycles` trace both the
#   epileptiform spike–wave branch (`HB1 -> LPC -> SNIC`) and the ~10.5 Hz alpha
#   arch (`HB2 -> HB3`) on TVB's 6D `JansenRit` model.
# - Pass `npr=1` whenever you need exact orbit extrema of derived multi-variable
#   observables such as pyramidal PSP $y_1 - y_2$, and use `bh.trim_lc_at_turnaround`
#   to remove zero-amplitude bouncing loops.
# - `bif.continue_codim2` maps out the two-parameter $(\mu, A)$ boundaries (`LP`,
#   `HB`, `LPC`) and organizing centers (`BT`, `GH`, `CPC`, `CP`).
