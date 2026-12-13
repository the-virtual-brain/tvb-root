# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Infinitesimal Phase Response Curve & Delay-Induced Synchrony in `WilsonCowan`
#
# When oscillatory brain regions interact via weak long-range axonal projections,
# the full 2D excitatory–inhibitory (E–I) dynamics of each region reduce to a
# single scalar **phase equation** governed by the limit cycle's **infinitesimal
# Phase Response Curve (iPRC)** $Z_\phi(\theta)$. Using TVB's headless
# continuation and adjoint PRC API (`tvb.simulator.bifurcation`), we can:
#
# 1. Continue a periodic orbit branch directly from a Hopf point (`HB`) to any
#    target drive $P$ (`continue_equilibria` $\to$ `continue_limit_cycles`),
# 2. Solve Malkin's adjoint equation $\dot{z} = -J_x(u)^\top z$ ($z^\top f = 1$)
#    with exact forward-mode `Dual<double>` Jacobians (`compute_prc`), yielding
#    both $Z_\phi = \omega z_{\text{time}}$ and MatCont's derivative `dPRC`
#    $\dot{z}_{\text{time}}$,
# 3. Predict **conduction-delay synchrony switches** via weakly coupled phase
#    reduction $\Gamma(\psi; \tau_d) = H(-\psi - \omega\tau_d) - H(\psi - \omega\tau_d)$
#    (`prc.interaction_function`), and
# 4. Verify every prediction against **direct kicked single-node orbits** and
#    **2-node delayed `WilsonCowan` simulations**.
#
# **What you'll learn**
#
# - How to compute and interpret $z_{\text{time}}$, $Z_\phi(\theta)$, and
#   MatCont `dPRC` ($\dot{z}_{\text{time}}$) for a ~21 Hz `WilsonCowan` E–I cycle
# - Why a Hopf-born E–I oscillation exhibits a **Type II (biphasic)** PRC rather
#   than a strictly positive Type I curve
# - How direct finite-pulse perturbations ($\Delta E, \Delta I = +0.015$)
#   quantitatively match the adjoint iPRC ($R^2 > 0.998$)
# - Why short excitatory delays ($\tau_d = 2\text{ ms}$) lock coupled `WilsonCowan`
#   oscillators in **anti-phase**, while half-period axonal delays
#   ($\tau_d = 24\text{ ms} \approx T/2$) flip stability to **zero-lag in-phase
#   synchrony**
#
# **Setup**: Oscillatory `WilsonCowan` (Sanz-Leon et al. 2014 Table 1, $P = 0.5$),
# AUTO2000 `HB` $\to$ `LC` continuation, spectral adjoint `compute_prc`, 16-phase
# pulse-kick validation, and 2-node delayed DDE verification.

# %% [markdown]
# ## 1. Oscillatory `WilsonCowan` Setup & Continuation (`P` $\to$ `HB` $\to$ `LC`)
#
# We configure `models.WilsonCowan` using the oscillatory parameter set from
# Sanz-Leon et al. (2014) Table 1 (also featured in `phase_plane_classic_models`),
# where $P = 0.5$ places the isolated E–I population on a ~21 Hz beta limit cycle.
# First we trace the equilibrium branch over $P \in [-2.0, 2.5]$ to locate the
# Hopf bifurcation (`HB`), then continue the periodic-orbit branch up to
# `stop_period=500.0` while recording a user-zero point (`uz=[0.5]`) at $P = 0.5$.

# %%
import pathlib

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import _cpp

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

wc = models.WilsonCowan(
    c_ee=np.r_[10.0], c_ei=np.r_[6.0], c_ie=np.r_[10.0], c_ii=np.r_[1.0],
    k_e=np.r_[1.0], k_i=np.r_[1.0], r_e=np.r_[0.0], r_i=np.r_[0.0],
    tau_e=np.r_[10.0], tau_i=np.r_[10.0],
    a_e=np.r_[1.0], a_i=np.r_[1.0], b_e=np.r_[0.0], b_i=np.r_[0.0],
    theta_e=np.r_[2.0], theta_i=np.r_[3.5],
    alpha_e=np.r_[1.2], alpha_i=np.r_[2.0],
    shift_sigmoid=np.r_[False],
    P=np.r_[0.5], Q=np.r_[0.0],
)
wc.configure()

br_eq = bif.continue_equilibria(wc, param="P", lim=(-2.0, 2.5))
hb_pt = br_eq.special_points("HB")[0]
br_lc = bif.continue_limit_cycles(wc, hb_pt, stop_period=500.0, uz=[0.5])
uz_pt = br_lc.special_points("UZ")[0]

idx_uz = int(np.argmin(np.abs(br_lc.param1 - uz_pt.param1)))
floquet_mults = br_lc.eigenvalues[idx_uz]
print(f"Hopf bifurcation (HB) detected at P = {hb_pt.param1:.4f}, state = {np.round(hb_pt.state, 4)}")
print(f"Limit cycle at UZ P = {uz_pt.param1:.6f}:")
print(f"  Period T = {uz_pt.period:.4f} ms  (frequency f = {1000.0 / uz_pt.period:.2f} Hz)")
print(f"  Floquet multipliers = {np.round(floquet_mults.real, 5)} (stable limit cycle)")

# %% [markdown]
# ## 2. Malkin Adjoint iPRC & MatCont `dPRC`
#
# Along a hyperbolic limit cycle $u(t)$ of period $T$ ($\omega = 2\pi/T$)
# solving $\dot{u} = f(u)$, the **Malkin adjoint** (time-unit iPRC) $z_{\text{time}}(t)$
# satisfies the linear periodic boundary-value problem
#
# $$\dot{z}_{\text{time}} = -J_x(u)^\top z_{\text{time}}, \qquad
#   z_{\text{time}}(t)^\top f(u(t)) = 1,$$
#
# where $J_x = \partial f / \partial u$ is the exact state Jacobian. Multiplying
# by $\omega$ converts time shift into **phase shift in radians per unit state
# kick**:
#
# $$Z_\phi(\theta) = \omega\, z_{\text{time}}(\theta / \omega), \qquad
#   \Delta\phi \approx Z_\phi(\theta) \cdot \Delta u.$$
#
# Following **MatCont §7.8** (`PRC` and `dPRC`), `PhaseResponseCurve` also stores
# the temporal derivative $\text{dPRC} \equiv \dot{z}_{\text{time}} = -J_x(u)^\top z_{\text{time}}$,
# which pinpoints where sensitivity switches sign or peaks.
#
# Calling `bif.compute_prc(wc, uz_pt, align_max="E")` shifts phase $\theta = 0$
# to the peak of excitatory activity $E(\theta)$ and solves the bordered odd-$N$
# Fourier spectral adjoint system using `_cpp.bifurcation.eval_node_jac`.
#
# **Type I vs. Type II PRC shape**:
# - A **Type I** PRC (typical of saddle-node on invariant circle / SNIC onsets
#   near the upper period-blowup fold $P \approx 0.865$) is strictly non-negative,
#   meaning excitatory kicks only advance the phase.
# - Here at $P = 0.5$—downstream of the Hopf onset $P_{\text{HB}} \approx -0.866$—the
#   `WilsonCowan` cycle displays a canonical **Type II biphasic PRC**: an
#   excitatory perturbation $\Delta E > 0$ **advances** the next burst during the
#   quiescent recovery trough ($Z_E > 0$ around $\theta \in [0.2\cdot 2\pi,\, 0.62\cdot 2\pi]$)
#   but **delays** it during the late rising excitatory flank ($Z_E < 0$ around
#   $\theta \in [0.66\cdot 2\pi,\, 2\pi]$), because boosting $E$ mid-upswing recruits
#   disproportionately strong inhibitory feedback $I$ that stretches the cycle.

# %%
prc = bif.compute_prc(wc, uz_pt, n_grid=129, align_max="E")
assert prc.invariant_error < 1e-5
assert int(np.argmax(prc.u[:, 0])) == 0

print(f"Computed PhaseResponseCurve for {prc.model_name} (n_grid = {prc.phase.size}):")
print(f"  period = {prc.period:.4f} ms, omega = {prc.omega:.5f} rad/ms")
print(f"  invariant error max|z_time . f - 1| = {prc.invariant_error:.2e}")
print(f"  Z_E (z_phase) range: [{prc.z_phase[:, 0].min():+.2f}, {prc.z_phase[:, 0].max():+.2f}] rad/unit")
print(f"  Z_I (z_phase) range: [{prc.z_phase[:, 1].min():+.2f}, {prc.z_phase[:, 1].max():+.2f}] rad/unit")
print(f"  MatCont dPRC (dz_E/dt) range: [{prc.dz_dt[:, 0].min():+.3f}, {prc.dz_dt[:, 0].max():+.3f}]")

# %% [markdown]
# ## 3. Finite-Pulse Perturbation Verification ($\Delta E = +0.015$, $\Delta I = +0.015$)
#
# To verify the spectral adjoint calculation directly from the nonlinear ODE, we
# place the oscillator at 16 evenly spaced phases $\theta_k \in [0, 2\pi)$ along
# $u(\theta_k) = \text{prc.evaluate}(\theta_k, \text{field="u"})$, apply finite
# kicks $\Delta E = +0.015$ and $\Delta I = +0.015$, and integrate both reference
# and perturbed trajectories for ~9 cycles (since the Floquet multiplier
# $\mu_2 \approx 0.29$ decays to $\mu_2^8 \approx 5\times 10^{-5}$ within 8
# cycles). Measuring the asymptotic timing shift $\Delta t = t_{\text{ref}} - t_{\text{kick}}$
# at the 8th upward threshold crossing gives the empirical response
# $\omega\,\Delta t / \Delta x$, which matches `prc.z_phase` with $R^2 > 0.998$.

# %%
info_wc = _cpp.bifurcation.model_info("WilsonCowan")
p_vec_wc = np.array(
    [float(np.asarray(getattr(wc, k)).ravel()[0]) for k in info_wc["parm_names"]],
    dtype=np.float64,
)

def wc_rhs_fast(y, coup_e=0.0):
    """Vector-valued Sanz-Leon WilsonCowan RHS matching C++ eval_node_f."""
    e_val, i_val = y[0], y[1]
    x_e = 1.2 * (10.0 * e_val - 6.0 * i_val + 0.5 - 2.0)
    x_i = 2.0 * (10.0 * e_val - 1.0 * i_val - 3.5)
    s_e = 1.0 / (1.0 + np.exp(-x_e))
    s_i = 1.0 / (1.0 + np.exp(-x_i))
    return np.array([(-e_val + s_e) / 10.0 + coup_e, (-i_val + s_i) / 10.0], dtype=np.float64)

# Verify exact parity between wc_rhs_fast and C++ _cpp.bifurcation.eval_node_f
assert np.max(np.abs(wc_rhs_fast(prc.u[0]) - _cpp.bifurcation.eval_node_f("WilsonCowan", prc.u[0], p_vec_wc))) < 1e-14

dt_kick = 0.05
n_steps_kick = int(round(9.0 * prc.period / dt_kick))
t_kick_grid = np.arange(n_steps_kick + 1) * dt_kick
e_mid = 0.5 * (prc.u[:, 0].min() + prc.u[:, 0].max())

def integrate_rk4(y0):
    traj = np.empty((n_steps_kick + 1, 2), dtype=np.float64)
    y = np.asarray(y0, dtype=np.float64).copy()
    traj[0] = y
    for step in range(n_steps_kick):
        k1 = wc_rhs_fast(y)
        k2 = wc_rhs_fast(y + 0.5 * dt_kick * k1)
        k3 = wc_rhs_fast(y + 0.5 * dt_kick * k2)
        k4 = wc_rhs_fast(y + dt_kick * k3)
        y = y + (dt_kick / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[step + 1] = y
    return traj

def upward_crossings(traj):
    e_tr = traj[:, 0]
    idx = np.where((e_tr[:-1] < e_mid) & (e_tr[1:] >= e_mid))[0]
    return np.array(
        [t_kick_grid[i] + (e_mid - e_tr[i]) / (e_tr[i + 1] - e_tr[i]) * dt_kick for i in idx],
        dtype=np.float64,
    )

kick_phases = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
delta_kick = 0.015
emp_ze = np.empty(kick_phases.size, dtype=np.float64)
emp_zi = np.empty(kick_phases.size, dtype=np.float64)

for k_idx, theta_k in enumerate(kick_phases):
    u0 = prc.evaluate(theta_k, field="u")
    c_ref = upward_crossings(integrate_rk4(u0))
    c_ke = upward_crossings(integrate_rk4(u0 + np.array([delta_kick, 0.0])))
    c_ki = upward_crossings(integrate_rk4(u0 + np.array([0.0, delta_kick])))
    t_ref = c_ref[7]
    t_ke = c_ke[np.argmin(np.abs(c_ke - t_ref))]
    t_ki = c_ki[np.argmin(np.abs(c_ki - t_ref))]
    dphi_e = ((prc.omega * (t_ref - t_ke) + np.pi) % (2.0 * np.pi)) - np.pi
    dphi_i = ((prc.omega * (t_ref - t_ki) + np.pi) % (2.0 * np.pi)) - np.pi
    emp_ze[k_idx] = dphi_e / delta_kick
    emp_zi[k_idx] = dphi_i / delta_kick

pred_z = prc.evaluate(kick_phases, field="z_phase")
r2_e = 1.0 - np.sum((emp_ze - pred_z[:, 0]) ** 2) / np.sum((emp_ze - emp_ze.mean()) ** 2)
r2_i = 1.0 - np.sum((emp_zi - pred_z[:, 1]) ** 2) / np.sum((emp_zi - emp_zi.mean()) ** 2)
print(f"Finite-pulse verification (delta = +{delta_kick}, 16 phases x 8 cycles):")
print(f"  R^2(Z_E) = {r2_e:.6f},  R^2(Z_I) = {r2_i:.6f}")
assert r2_e > 0.995 and r2_i > 0.995

# %% [markdown]
# ## 4. Conduction-Delay Synchrony Prediction & 2-Node Verification
#
# Consider two identical oscillatory `WilsonCowan` populations coupled
# symmetrically with axonal conduction delay $\tau_d$:
#
# $$\dot{u}_1(t) = f(u_1(t)) + G\big(u_2(t - \tau_d),\, u_1(t)\big), \qquad
#   \dot{u}_2(t) = f(u_2(t)) + G\big(u_1(t - \tau_d),\, u_2(t)\big).$$
#
# In weak-coupling phase reduction, the phase difference $\psi = \phi_2 - \phi_1$
# evolves slowly according to
#
# $$\dot{\psi} = \Gamma(\psi; \tau_d) = H(-\psi - \omega\tau_d) - H(\psi - \omega\tau_d),$$
#
# where $H(\alpha) = \frac{1}{2\pi}\int_0^{2\pi} Z_\phi(\theta)^\top G(u(\theta+\alpha), u(\theta))\,d\theta$.
# Fixed phase-locked states occur at $\psi = 0$ (in-phase) and $\psi = \pi$
# (anti-phase), with linear stability determined by the slope $\Gamma'(\psi^*; \tau_d) < 0$.
#
# **Additive vs. TVB sigmoidal coupling (`c_0`)**:
# - For additive excitatory drive $G_{\text{add}}(u_2, u_1) = (g_{\text{syn}}\,E_2,\, 0)$
#   with $g_{\text{syn}} = 0.004\text{ ms}^{-1}$, $G$ enters directly into $\dot{E}_1$
#   and matches a 2-node DDE cleanly.
# - In TVB's `WilsonCowan.dfun`, long-range coupling $c_0 = g_{\text{TVB}} E_2(t-\tau_d)$
#   enters *inside* the excitatory sigmoid $\mathcal{S}_e(\alpha_e(c_{ee} E - c_{ei} I + P - \theta_e + c_0))$,
#   so its first-order weak-coupling kernel is $G_{\text{TVB}}(u_2, u_1) = \bigl(\frac{\partial f_E}{\partial c_0}(u_1)\,g_{\text{TVB}}\,E_2,\, 0\bigr)$.
#
# Because $Z_E(\theta)$ has a prominent **negative delay lobe** prior to the
# excitatory peak, short delays ($\tau_d = 2\text{ ms}$) yield $\Gamma'(0; 2\,\text{ms}) > 0$
# and $\Gamma'(\pi; 2\,\text{ms}) < 0$—making **anti-phase** ($\psi = \pi$) the
# attractor! Increasing $\tau_d$ past $\sim 19.5\text{ ms}$ toward half a cycle
# ($\tau_d = 24\text{ ms} \approx T/2$) shifts incoming excitation into the
# trough advance lobe, flipping $\Gamma'(0; 24\,\text{ms}) < 0$ and stabilizing
# **delay-induced zero-lag in-phase synchrony** ($\psi = 0$). Both $G_{\text{add}}$
# and $G_{\text{TVB}}$ exhibit this exact same transition!

# %%
g_syn = 0.004
coupling_add = lambda u2, u1: np.array([g_syn * u2[0], 0.0], dtype=np.float64)

def df_dc0_wc(u1):
    x_e = 1.2 * (10.0 * u1[0] - 6.0 * u1[1] + 0.5 - 2.0)
    s_e = 1.0 / (1.0 + np.exp(-x_e))
    return (1.2 / 10.0) * s_e * (1.0 - s_e)

g_tvb = 0.10
coupling_tvb = lambda u2, u1: np.array([df_dc0_wc(u1) * g_tvb * u2[0], 0.0], dtype=np.float64)

delays_ms = np.linspace(0.0, 35.0, 71)
slopes_add = np.empty_like(delays_ms)
slopes_tvb = np.empty_like(delays_ms)

def gamma_slope_at_zero(res):
    gam, psi = res["gamma"], res["phase"]
    return float((gam[1] - gam[-1]) / (2.0 * (psi[1] - psi[0])))

for idx_d, delay_val in enumerate(delays_ms):
    slopes_add[idx_d] = gamma_slope_at_zero(prc.interaction_function(coupling_add, delay=float(delay_val)))
    slopes_tvb[idx_d] = gamma_slope_at_zero(prc.interaction_function(coupling_tvb, delay=float(delay_val)))

delay_short = 2.0
delay_half = 24.0
if_short = prc.interaction_function(coupling_add, delay=delay_short)
if_half = prc.interaction_function(coupling_add, delay=delay_half)

print(f"Predicted Gamma'(0) at short delay ({delay_short:.0f} ms): "
      f"add = {gamma_slope_at_zero(if_short):+.5f} (>0 => anti-phase), "
      f"TVB-sigmoid = {gamma_slope_at_zero(prc.interaction_function(coupling_tvb, delay=delay_short)):+.5f}")
print(f"Predicted Gamma'(0) at half-period ({delay_half:.0f} ms): "
      f"add = {gamma_slope_at_zero(if_half):+.5f} (<0 => in-phase), "
      f"TVB-sigmoid = {gamma_slope_at_zero(prc.interaction_function(coupling_tvb, delay=delay_half)):+.5f}")

assert gamma_slope_at_zero(if_short) > 0.0 and gamma_slope_at_zero(if_half) < 0.0

# Direct 2-node delayed WilsonCowan RK4 ring-buffer integration
def simulate_two_node_dde(delay_ms, *, g_coup=g_syn, t_total=2500.0, dt=0.1, psi0=0.8):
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

        k1_1 = wc_rhs_fast(y1, g_coup * y2_d0[0])
        k1_2 = wc_rhs_fast(y2, g_coup * y1_d0[0])
        k2_1 = wc_rhs_fast(y1 + 0.5 * dt * k1_1, g_coup * y2_dh[0])
        k2_2 = wc_rhs_fast(y2 + 0.5 * dt * k1_2, g_coup * y1_dh[0])
        k3_1 = wc_rhs_fast(y1 + 0.5 * dt * k2_1, g_coup * y2_dh[0])
        k3_2 = wc_rhs_fast(y2 + 0.5 * dt * k2_2, g_coup * y1_dh[0])
        k4_1 = wc_rhs_fast(y1 + dt * k3_1, g_coup * y2_dm[0])
        k4_2 = wc_rhs_fast(y2 + dt * k3_2, g_coup * y1_dm[0])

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
    return t_arr, traj, dphi, corr, t_coup

t_dde_short, tr_short, dphi_short, corr_short, tc_short = simulate_two_node_dde(delay_short)
t_dde_half, tr_half, dphi_half, corr_half, tc_half = simulate_two_node_dde(delay_half)

print(f"2-node DDE (init psi_0 = 0.8 rad):")
print(f"  delay = {delay_short:4.1f} ms -> T_coup = {tc_short:.2f} ms, dphi = {dphi_short:+.4f} rad, corr = {corr_short:+.5f} (anti-phase)")
print(f"  delay = {delay_half:4.1f} ms -> T_coup = {tc_half:.2f} ms, dphi = {dphi_half:+.4f} rad, corr = {corr_half:+.5f} (in-phase)")
assert abs(abs(dphi_short) - np.pi) < 0.05 and corr_short < -0.99
assert abs(dphi_half) < 0.05 and corr_half > 0.999

# %% [markdown]
# ## 5. Unified 2×2 Summary Figure (`figures/bifurcation_wilson_cowan_prc.png`)
#
# Let's assemble a clean 2×2 figure summarizing the full pipeline:
# - **(a)** Normalized limit-cycle waveforms $E(\theta), I(\theta)$ (`align_max="E"`)
#   with a 1D bifurcation continuation inset (`P` vs. `E`, `HB` at $P = -0.866$, `UZ` at $P = 0.5$).
# - **(b)** Adjoint iPRC $Z_E(\theta), Z_I(\theta)$ overlaid with the 16 direct
#   pulse-kick measurements ($\Delta E, \Delta I = +0.015$) and a MatCont `dPRC`
#   ($\dot{z}_{\text{time}}$) inset.
# - **(c)** Phase-interaction function $\Gamma(\psi; \tau_d)$ at short
#   ($\tau_d = 2\text{ ms}$, anti-phase stable) vs. half-period
#   ($\tau_d = 24\text{ ms}$, in-phase stable) delay, with a delay-stability
#   eigenvalue $\Gamma'(0; \tau_d)$ inset across $\tau_d \in [0, 35]\text{ ms}$.
# - **(d)** Direct 2-node delayed `WilsonCowan` waveforms confirming the predicted
#   anti-phase lock at $\tau_d = 2\text{ ms}$ and zero-lag in-phase synchrony at
#   $\tau_d = 24\text{ ms}$.

# %%
fig = plt.figure(figsize=(12.6, 8.6))
gs = gridspec.GridSpec(
    2, 2, figure=fig,
    left=0.065, right=0.975, bottom=0.075, top=0.905,
    wspace=0.25, hspace=0.33,
)

phase_ticks = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi]
phase_labels = [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]

# Close periodic arrays at 2*pi for seamless curve rendering
ph_closed = np.append(prc.phase, 2.0 * np.pi)
u_closed = np.vstack([prc.u, prc.u[0:1]])
z_closed = np.vstack([prc.z_phase, prc.z_phase[0:1]])
dz_closed = np.vstack([prc.dz_dt, prc.dz_dt[0:1]])

# --- (a) Limit cycle waveforms + 1D bifurcation inset ---
ax_a = fig.add_subplot(gs[0, 0])
ax_a.plot(ph_closed, u_closed[:, 0], color="#0072B2", lw=2.2, label=r"$E(\theta)$ (peak at $\theta=0$)")
ax_a.plot(ph_closed, u_closed[:, 1], color="#D55E00", lw=2.2, label=r"$I(\theta)$")
ax_a.set_xlim(0.0, 2.0 * np.pi)
ax_a.set_ylim(0.08, 1.34)
ax_a.set_xticks(phase_ticks)
ax_a.set_xticklabels(phase_labels)
ax_a.set_xlabel(r"Oscillation phase $\theta$ (rad)")
ax_a.set_ylabel("Population activity")
ax_a.set_title(r"(a) Wilson–Cowan Limit Cycle ($P=0.5$, $T=47.22\,$ms)", loc="left", fontweight="bold", fontsize=10.5)
ax_a.legend(loc="lower left", fontsize=8.3, framealpha=0.94, edgecolor="#dddddd")
ax_a.grid(alpha=0.24, lw=0.6)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# 1D continuation inset in top-right of (a)
ax_ins_a = ax_a.inset_axes([0.52, 0.59, 0.45, 0.38])
# Plot equilibrium branch stability segments
st_eq = br_eq.stable
for seg_start in range(len(st_eq) - 1):
    ls_seg = "-" if (st_eq[seg_start] and st_eq[seg_start + 1]) else "--"
    col_seg = "#1B2A4A" if ls_seg == "-" else "#7A869A"
    ax_ins_a.plot(br_eq.param1[seg_start:seg_start + 2], br_eq.u[seg_start:seg_start + 2, 0],
                  color=col_seg, ls=ls_seg, lw=1.2)
ax_ins_a.plot(br_lc.param1, br_lc.u[:, 0], color="#0072B2", lw=1.5, label="LC max/min")
ax_ins_a.plot(br_lc.param1, br_lc.u_min[:, 0], color="#0072B2", lw=1.5)
ax_ins_a.plot(hb_pt.param1, hb_pt.state[0], "s", ms=4.8, color="#C0392B", zorder=6)
ax_ins_a.plot(uz_pt.param1, uz_pt.state[0], "*", ms=7.2, color="#009E73", mec="#1B2A4A", mew=0.5, zorder=7)
ax_ins_a.annotate("HB", xy=(hb_pt.param1, hb_pt.state[0]), xytext=(hb_pt.param1 - 0.58, hb_pt.state[0] + 0.12),
                  fontsize=7.2, color="#C0392B", fontweight="bold")
ax_ins_a.annotate("UZ", xy=(uz_pt.param1, uz_pt.state[0]), xytext=(uz_pt.param1 - 0.05, uz_pt.state[0] + 0.14),
                  fontsize=7.2, color="#009E73", fontweight="bold")
ax_ins_a.set_xlim(-1.6, 1.1)
ax_ins_a.set_ylim(-0.02, 1.02)
ax_ins_a.set_xlabel("$P$", fontsize=7.5, labelpad=1)
ax_ins_a.set_ylabel("$E$", fontsize=7.5, labelpad=1)
ax_ins_a.tick_params(labelsize=6.8, length=2.2, pad=1.5)
ax_ins_a.set_title("1D Continuation", fontsize=7.6, pad=2)
ax_ins_a.grid(alpha=0.2, lw=0.5)
ax_ins_a.patch.set_alpha(0.95)

# --- (b) Adjoint iPRC + 16 pulse kicks + MatCont dPRC inset ---
ax_b = fig.add_subplot(gs[0, 1])
ax_b.axhline(0.0, color="#666666", ls=":", lw=1.0, zorder=1)
ax_b.plot(ph_closed, z_closed[:, 0], color="#0072B2", lw=2.2, label=r"$Z_E(\theta)$ (adjoint)")
ax_b.plot(ph_closed, z_closed[:, 1], color="#D55E00", lw=2.2, label=r"$Z_I(\theta)$ (adjoint)")
ax_b.plot(kick_phases, emp_ze, "o", ms=5.4, mfc="white", mec="#0072B2", mew=1.6,
          label=rf"Pulse $\Delta E$ ($R^2={r2_e:.3f}$)", zorder=6)
ax_b.plot(kick_phases, emp_zi, "s", ms=4.8, mfc="white", mec="#D55E00", mew=1.5,
          label=rf"Pulse $\Delta I$ ($R^2={r2_i:.3f}$)", zorder=6)
ax_b.set_xlim(0.0, 2.0 * np.pi)
ax_b.set_ylim(-68.0, 58.0)
ax_b.set_xticks(phase_ticks)
ax_b.set_xticklabels(phase_labels)
ax_b.set_xlabel(r"Oscillation phase $\theta$ (rad)")
ax_b.set_ylabel(r"Phase response $Z_\phi(\theta)$ (rad / unit)")
ax_b.set_title("(b) Type II Adjoint iPRC & Finite-Pulse Validation", loc="left", fontweight="bold", fontsize=10.5)
ax_b.legend(loc="upper right", fontsize=7.6, framealpha=0.95, edgecolor="#dddddd", ncol=2, columnspacing=0.8)
ax_b.grid(alpha=0.24, lw=0.6)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

# MatCont dPRC inset in clear bottom-left pocket of (b)
ax_ins_b = ax_b.inset_axes([0.09, 0.08, 0.41, 0.29])
ax_ins_b.axhline(0.0, color="#888888", ls=":", lw=0.8)
ax_ins_b.plot(ph_closed, dz_closed[:, 0], color="#0072B2", lw=1.3, label=r"$\dot{z}_E$")
ax_ins_b.plot(ph_closed, dz_closed[:, 1], color="#D55E00", lw=1.3, label=r"$\dot{z}_I$")
ax_ins_b.set_xlim(0.0, 2.0 * np.pi)
ax_ins_b.set_xticks([0.0, np.pi, 2.0 * np.pi])
ax_ins_b.set_xticklabels([r"$0$", r"$\pi$", r"$2\pi$"])
ax_ins_b.tick_params(labelsize=6.6, length=2.0, pad=1.2)
ax_ins_b.set_title(r"MatCont $\mathrm{dPRC}\ (\dot{z}_{\mathrm{time}})$", fontsize=7.4, pad=2)
ax_ins_b.legend(loc="lower left", fontsize=6.8, frameon=False, ncol=2, handlelength=1.0, columnspacing=0.5)
ax_ins_b.grid(alpha=0.2, lw=0.5)
ax_ins_b.patch.set_alpha(0.96)

# --- (c) Weak-coupling Gamma(psi) + stability eigenvalue inset ---
ax_c = fig.add_subplot(gs[1, 0])
# Shift psi from [0, 2*pi) to [-pi, pi] for centered view around psi = 0
psi_raw = if_short["phase"]
psi_shifted = ((psi_raw + np.pi) % (2.0 * np.pi)) - np.pi
sort_idx = np.argsort(psi_shifted)
psi_plot = np.concatenate(([-np.pi], psi_shifted[sort_idx], [np.pi]))

def wrap_gamma(res):
    g_s = res["gamma"][sort_idx]
    return np.concatenate(([g_s[-1]], g_s, [g_s[0]]))

gam_short_p = wrap_gamma(if_short)
gam_half_p = wrap_gamma(if_half)

ax_c.axhline(0.0, color="#666666", ls=":", lw=1.0, zorder=1)
ax_c.axvline(0.0, color="#cccccc", ls="-", lw=0.8, zorder=0)
ax_c.plot(psi_plot, gam_short_p, color="#D55E00", lw=2.2,
          label=rf"Short delay $\tau_d={delay_short:.0f}\,$ms (anti-phase $\psi=\pm\pi$)")
ax_c.plot(psi_plot, gam_half_p, color="#0072B2", lw=2.2,
          label=rf"Half-period $\tau_d={delay_half:.0f}\,$ms (in-phase $\psi=0$)")

# Mark stable (filled) and unstable (hollow) fixed phase-locked states
ax_c.plot([0.0], [0.0], "o", ms=7.2, mfc="white", mec="#D55E00", mew=1.8, zorder=6)
ax_c.plot([-np.pi, np.pi], [0.0, 0.0], "o", ms=7.2, mfc="#D55E00", mec="#D55E00", zorder=6)
ax_c.plot([0.0], [0.0], "o", ms=5.8, mfc="#0072B2", mec="#0072B2", zorder=7)
ax_c.plot([-np.pi, np.pi], [0.0, 0.0], "o", ms=5.8, mfc="white", mec="#0072B2", mew=1.6, zorder=7)

ax_c.set_xlim(-np.pi, np.pi)
ax_c.set_ylim(-0.072, 0.048)
ax_c.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
ax_c.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
ax_c.set_xlabel(r"Phase difference $\psi = \phi_2 - \phi_1$ (rad)")
ax_c.set_ylabel(r"Interaction $\Gamma(\psi; \tau_d)$ (rad/ms)")
ax_c.set_title(r"(c) Delay-Dependent Phase Coupling $\Gamma(\psi; \tau_d)$", loc="left", fontweight="bold", fontsize=10.5)
ax_c.legend(loc="upper left", fontsize=7.6, framealpha=0.95, edgecolor="#dddddd")
ax_c.grid(alpha=0.24, lw=0.6)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)

# Delay-stability eigenvalue Gamma'(0; tau_d) inset in lower-right of (c)
ax_ins_c = ax_c.inset_axes([0.56, 0.09, 0.41, 0.29])
ax_ins_c.axhline(0.0, color="#666666", ls=":", lw=0.8)
ax_ins_c.axvline(0.5 * prc.period, color="#999999", ls="--", lw=0.9)
ax_ins_c.plot(delays_ms, slopes_add, color="#1B2A4A", lw=1.6)
ax_ins_c.plot([delay_short], [slopes_add[np.argmin(np.abs(delays_ms - delay_short))]],
              "o", ms=5.2, color="#D55E00", zorder=6)
ax_ins_c.plot([delay_half], [slopes_add[np.argmin(np.abs(delays_ms - delay_half))]],
              "o", ms=5.2, color="#0072B2", zorder=6)
ax_ins_c.text(0.5 * prc.period + 0.8, 0.028, r"$T/2$", fontsize=6.9, color="#666666")
ax_ins_c.set_xlim(0.0, 35.0)
ax_ins_c.set_ylim(-0.055, 0.055)
ax_ins_c.set_xlabel(r"$\tau_d$ (ms)", fontsize=7.2, labelpad=1)
ax_ins_c.set_ylabel(r"$\Gamma'(0)$", fontsize=7.2, labelpad=1)
ax_ins_c.tick_params(labelsize=6.6, length=2.0, pad=1.2)
ax_ins_c.set_title("In-phase stability", fontsize=7.4, pad=2)
ax_ins_c.grid(alpha=0.2, lw=0.5)
ax_ins_c.patch.set_alpha(0.95)

# --- (d) Direct 2-node delayed WilsonCowan verification (stacked sub-strips) ---
gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.28)
t_win_start = 2320.0
mask_d1 = t_dde_short >= t_win_start
mask_d2 = t_dde_half >= t_win_start

ax_d1 = fig.add_subplot(gs_d[0])
ax_d1.plot(t_dde_short[mask_d1], tr_short[mask_d1, 0, 0], color="#1B2A4A", lw=1.9, label=r"$E_1(t)$")
ax_d1.plot(t_dde_short[mask_d1], tr_short[mask_d1, 1, 0], color="#D55E00", lw=1.8, ls="--", label=r"$E_2(t)$")
ax_d1.set_xlim(t_win_start, 2500.0)
ax_d1.set_ylim(0.15, 0.78)
ax_d1.set_ylabel("$E(t)$")
ax_d1.set_title(
    rf"(d) 2-Node DDE: Short $\tau_d={delay_short:.0f}\,$ms $\to$ Anti-Phase ($r={corr_short:+.3f}$)",
    loc="left", fontweight="bold", fontsize=9.8,
)
ax_d1.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.92, edgecolor="#dddddd")
ax_d1.tick_params(labelbottom=False)
ax_d1.grid(alpha=0.22, lw=0.6)
ax_d1.spines["top"].set_visible(False)
ax_d1.spines["right"].set_visible(False)

ax_d2 = fig.add_subplot(gs_d[1], sharex=ax_d1)
ax_d2.plot(t_dde_half[mask_d2], tr_half[mask_d2, 0, 0], color="#1B2A4A", lw=1.9, label=r"$E_1(t)$")
ax_d2.plot(t_dde_half[mask_d2], tr_half[mask_d2, 1, 0], color="#009E73", lw=1.8, ls="--", label=r"$E_2(t)$")
ax_d2.set_xlim(t_win_start, 2500.0)
ax_d2.set_ylim(0.15, 0.78)
ax_d2.set_xlabel("Simulation time $t$ (ms)")
ax_d2.set_ylabel("$E(t)$")
ax_d2.set_title(
    rf"Half-Period $\tau_d={delay_half:.0f}\,$ms $\to$ Zero-Lag In-Phase ($r={corr_half:+.4f}$)",
    loc="left", fontweight="bold", fontsize=9.8,
)
ax_d2.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.92, edgecolor="#dddddd")
ax_d2.grid(alpha=0.22, lw=0.6)
ax_d2.spines["top"].set_visible(False)
ax_d2.spines["right"].set_visible(False)

fig.suptitle(
    "Wilson–Cowan Adjoint Phase Response Curve (iPRC) & Delay-Induced Synchrony Switch",
    fontsize=12.8, fontweight="bold", y=0.968,
)

fig_path = _FIG_DIR / "bifurcation_wilson_cowan_prc.png"
fig.savefig(fig_path, dpi=160)
print(f"Saved 2x2 summary figure to {fig_path}")
plt.show()

# %% [markdown]
# ## 6. Summary & Key Takeaways
#
# - **Exact adjoint iPRC in TVB**: `bif.compute_prc` solves the bordered odd-$N$
#   Fourier adjoint system along any continued periodic orbit `SpecialPoint` (or
#   `(t_orbit, u_orbit, period)` tuple) using exact `Dual<double>` Jacobians,
#   achieving `invariant_error` $\approx 3.9 \times 10^{-7}$ on the ~21 Hz
#   `WilsonCowan` limit cycle.
# - **Type II biphasic sensitivity**: $Z_E(\theta)$ switches cleanly from a
#   positive trough-advance lobe ($+40.10\text{ rad/unit}$) to a negative
#   pre-peak delay lobe ($-45.73\text{ rad/unit}$), verified point-by-point against
#   16 finite-pulse perturbations ($\Delta E, \Delta I = +0.015$, $R^2 > 0.998$).
# - **Delay-induced synchrony switch**: `prc.interaction_function` predicts—and
#   direct 2-node delayed `WilsonCowan` simulations confirm—that short excitatory
#   delays ($\tau_d = 2\text{ ms}$) enforce **anti-phase** oscillations
#   ($\Delta\phi = -\pi$, $r \approx -0.999$), whereas half-period conduction
#   delays ($\tau_d = 24\text{ ms} \approx T/2$) stabilize **zero-lag in-phase
#   synchrony** ($\Delta\phi = 0$, $r = +1.000$).
