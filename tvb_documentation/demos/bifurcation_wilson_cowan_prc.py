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
# # Infinitesimal Phase Response Curve & Delay-Induced Synchrony in `WilsonCowan`
#
# When oscillatory brain regions interact weakly over long-range axonal
# connections, each population's 2D $(E, I)$ dynamics compress into a scalar
# **phase equation** governed by the limit cycle's **infinitesimal Phase
# Response Curve (iPRC)** $Z_\phi(\theta)$. Using TVB's headless continuation
# and adjoint PRC API (`tvb.simulator.bifurcation`), you can:
#
# 1. Continue a periodic orbit branch from a Hopf point (`HB`) to any operating
#    parameter (`continue_equilibria` $\to$ `continue_limit_cycles`),
# 2. Compute the Malkin adjoint iPRC ($Z_\phi = \omega\,z_{\text{time}}$) and its
#    temporal derivative ($\dot{z}_{\text{time}}$) with `bif.compute_prc`,
# 3. Predict whether axonal conduction delays lock coupled oscillators in
#    **anti-phase** or **in-phase** synchrony (`prc.interaction_function`), and
# 4. Cross-check predictions against finite-pulse perturbations and direct 2-node
#    delayed simulations.

# %% [markdown]
# ## 1. Continuing a `WilsonCowan` Limit Cycle (`P -> HB -> LC`)
#
# We configure `models.WilsonCowan` with the oscillatory Sanz-Leon et al. (2014)
# Table 1 parameters ($P = 0.5$), trace the equilibrium curve over
# $P \in [-2.0, 2.5]$ to detect the Hopf bifurcation (`HB`), and continue the
# periodic-orbit branch with `uz=[0.5]` to capture the exact limit-cycle
# restart `SpecialPoint` at $P = 0.5$.
#
# **General tip:** Passing `uz=[target_param]` to `bif.continue_limit_cycles`
# guarantees an exact periodic-orbit collocation mesh right at your desired
# operating point for `bif.compute_prc`.

# %%
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

import tvb.simulator.bifurcation as bif

for _p in (pathlib.Path("."), pathlib.Path("tvb_documentation/demos"), pathlib.Path("demos")):
    if (_p / "bifurcation_helpers.py").is_file() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import bifurcation_helpers as bh

FIG_DIR = bh.figures_dir()

wc = bh.make_oscillatory_wilson_cowan(p_drive=0.5)
br_eq = bif.continue_equilibria(wc, param="P", lim=(-2.0, 2.5))
hb_pt = br_eq.special_points("HB")[0]
br_lc = bif.continue_limit_cycles(wc, hb_pt, stop_period=500.0, uz=[0.5])
uz_pt = br_lc.special_points("UZ")[0]

idx_uz = int(np.argmin(np.abs(br_lc.param1 - uz_pt.param1)))
print(f"HB at P = {hb_pt.param1:.4f} -> LC at UZ P = {uz_pt.param1:.6f}")
print(f"Period T = {uz_pt.period:.4f} ms ({1000.0 / uz_pt.period:.2f} Hz), "
      f"Floquet = {np.round(br_lc.eigenvalues[idx_uz].real, 5)}")

# %% [markdown]
# ## 2. Adjoint iPRC & Derivative PRC via `bif.compute_prc`
#
# Along a limit cycle $u(t)$ of period $T$ ($\omega = 2\pi/T$) solving $\dot{u} = f(u)$,
# the **time-unit iPRC** $z_{\text{time}}(t)$ solves the linear periodic adjoint BVP
#
# $$\dot{z}_{\text{time}} = -J_x(u)^\top z_{\text{time}}, \qquad
#   z_{\text{time}}(t)^\top f(u(t)) = 1,$$
#
# where $J_x = \partial f/\partial u$ is evaluated with exact forward-mode
# `Dual<double>` derivatives. Under the hood, `bif.compute_prc` resamples the
# periodic orbit onto a uniform odd-$N$ grid ($N = 129$), solves the bordered
# **Fourier spectral adjoint system** globally, rescales $Z_\phi = \omega\,z_{\text{time}}$
# (radians of phase shift per unit state kick), and evaluates the **derivative PRC**
# $\dot{z}_{\text{time}} = -J_x(u)^\top z_{\text{time}}$ algebraically from the
# adjoint equation (`prc.dz_dt`)—avoiding finite-difference noise.
#
# Passing `align_max="E"` anchors phase $\theta = 0$ at the peak of excitatory
# activity $E(\theta)$. Notice the resulting **Type II (biphasic)** shape: an
# excitatory pulse $\Delta E > 0$ advances the cycle during the recovery trough
# ($Z_E > 0$) but delays it on the late rising flank ($Z_E < 0$).

# %%
prc = bif.compute_prc(wc, uz_pt, n_grid=129, align_max="E")
assert prc.invariant_error < 1e-5 and int(np.argmax(prc.u[:, 0])) == 0

print(f"invariant error max|z_time . f - 1| = {prc.invariant_error:.2e}")
print(f"Z_E range: [{prc.z_phase[:, 0].min():+.2f}, {prc.z_phase[:, 0].max():+.2f}] rad/unit")
print(f"Z_I range: [{prc.z_phase[:, 1].min():+.2f}, {prc.z_phase[:, 1].max():+.2f}] rad/unit")

# Minor figure 1: continuation context + normalized limit-cycle waveforms
fig_lc, (ax_diag, ax_wf) = plt.subplots(1, 2, figsize=(11.0, 3.8))
bif.plot_diagram([br_eq, br_lc], observable="E", ax=ax_diag, title="Hopf-to-LC Continuation in $P$")
ax_diag.set_xlim(-1.5, 1.0)
ph_c = np.append(prc.phase, 2.0 * np.pi)
u_c = np.vstack([prc.u, prc.u[0:1]])
ax_wf.plot(ph_c, u_c[:, 0], color="#0072B2", lw=2.0, label="$E(\\theta)$")
ax_wf.plot(ph_c, u_c[:, 1], color="#D55E00", lw=2.0, label="$I(\\theta)$")
ax_wf.set(xlim=(0.0, 2.0 * np.pi), xlabel=r"Phase $\theta$ (rad)", ylabel="Activity",
          title=rf"Limit Cycle at $P=0.5$ ($T={prc.period:.2f}\,$ms, peak $E$ at $\theta=0$)")
ax_wf.legend(loc="lower left")
ax_wf.grid(alpha=0.22)
fig_lc.tight_layout()
plt.show()
plt.close(fig_lc)

# %% [markdown]
# ## 3. Direct Finite-Pulse Verification
#
# To verify `bif.compute_prc` directly from the nonlinear ODE, `bh.measure_finite_pulse_prc`
# takes 16 phases $\theta_k$ around the limit cycle (`prc.evaluate(theta_k, field="u")`),
# applies small pulses $\Delta E = +0.015$ or $\Delta I = +0.015$, integrates 8
# cycles for transverse transients to decay, and measures the asymptotic phase
# shift $\omega\,\Delta t / \Delta x$. Both components agree with the spectral
# adjoint iPRC to $R^2 > 0.998$.

# %%
pulse_data = bh.measure_finite_pulse_prc(prc, delta=0.015, n_phases=16, n_cycles=8)
assert pulse_data["r2_e"] > 0.995 and pulse_data["r2_i"] > 0.995
print(f"Finite-pulse verification (16 phases): R^2(Z_E) = {pulse_data['r2_e']:.6f}, R^2(Z_I) = {pulse_data['r2_i']:.6f}")

# Minor figure 2: Type II iPRC vs pulse kicks (left) and derivative PRC dz_dt (right)
fig_prc = bh.plot_wc_prc_and_derivative(prc, pulse_data)
plt.show()
plt.close(fig_prc)

# %% [markdown]
# ## 4. Weak-Coupling Synchrony Prediction & 2-Node Delay Verification
#
# For two identical oscillatory nodes coupled symmetrically with conduction delay
# $\tau_d$, their phase difference $\psi = \phi_2 - \phi_1$ evolves slowly under
#
# $$\dot{\psi} = \Gamma(\psi; \tau_d) = H(-\psi - \omega\tau_d) - H(\psi - \omega\tau_d), \qquad
#   H(\alpha) = \frac{1}{2\pi}\int_0^{2\pi} Z_\phi(\theta)^\top G\bigl(u(\theta+\alpha), u(\theta)\bigr)\,d\theta.$$
#
# In-phase synchrony ($\psi = 0$) is stable when $\Gamma'(0; \tau_d) < 0$, and
# anti-phase ($\psi = \pi$) is stable when $\Gamma'(0; \tau_d) > 0$. Calling
# `prc.interaction_function(coupling_fn, delay=tau_d)` evaluates $H$ and $\Gamma$
# for **any custom coupling function**, predicting a transition from anti-phase
# ($\tau_d = 2\;\text{ms}$) to zero-lag in-phase synchrony near half a cycle
# ($\tau_d = 24\;\text{ms} \approx T/2$) for both additive and TVB sigmoidal coupling.

# %%
delay_data = bh.scan_wc_delay_stability(prc, g_syn=0.004, g_tvb=0.10, delay_short=2.0, delay_half=24.0)
assert bh.gamma_slope_at_zero(delay_data["if_short"]) > 0.0
assert bh.gamma_slope_at_zero(delay_data["if_half"]) < 0.0

print(f"Predicted Gamma'(0) at 2 ms  : {bh.gamma_slope_at_zero(delay_data['if_short']):+.5f} (>0 => anti-phase)")
print(f"Predicted Gamma'(0) at 24 ms : {bh.gamma_slope_at_zero(delay_data['if_half']):+.5f} (<0 => in-phase)")

# Minor figure 3: Gamma(psi) profiles and in-phase stability flip vs delay tau_d
fig_int = bh.plot_wc_delay_interaction(delay_data, prc.period)
plt.show()
plt.close(fig_int)

# %% [markdown]
# Now let's verify both delay predictions using full 2-node delayed `WilsonCowan`
# simulations starting from an asymmetric phase offset ($\psi_0 = 0.8\;\text{rad}$):

# %%
dde_short = bh.simulate_two_node_wc_dde(prc, delay_ms=2.0, g_coup=0.004)
dde_half = bh.simulate_two_node_wc_dde(prc, delay_ms=24.0, g_coup=0.004)

assert abs(abs(dde_short["dphi"]) - np.pi) < 0.05 and dde_short["corr"] < -0.99
assert abs(dde_half["dphi"]) < 0.05 and dde_half["corr"] > 0.999
print(f"2-node DDE at 2 ms : dphi = {dde_short['dphi']:+.4f} rad, r = {dde_short['corr']:+.5f} (anti-phase)")
print(f"2-node DDE at 24 ms: dphi = {dde_half['dphi']:+.4f} rad, r = {dde_half['corr']:+.5f} (in-phase)")

# %% [markdown]
# ## 5. Complete 2×2 Summary Figure
#
# Calling `bh.plot_wilson_cowan_prc_overview` saves all four stages (`LC` + 1D
# continuation, iPRC + `dz_dt` + finite pulses, $\Gamma(\psi; \tau_d)$, and
# 2-node delayed waveforms) into `figures/bifurcation_wilson_cowan_prc.png`.

# %%
fig_all = bh.plot_wilson_cowan_prc_overview(
    br_eq, br_lc, hb_pt, uz_pt, prc, pulse_data, delay_data, dde_short, dde_half,
    FIG_DIR / "bifurcation_wilson_cowan_prc.png",
)
plt.show()
plt.close(fig_all)

# %% [markdown]
# ## Summary
#
# - Use `bif.continue_limit_cycles(..., uz=[val])` followed by `bif.compute_prc(model, uz_pt, align_max=...)`
#   (or pass a simulated `(t_orbit, u_orbit, period)` tuple) to obtain both
#   $Z_\phi(\theta)$ and derivative PRC $\dot{z}_{\text{time}}$.
# - Call `prc.interaction_function(coupling_fn, delay=...)` to predict phase
#   locking and conduction-delay stability flips without running exhaustive
#   coupled network sweeps first.
