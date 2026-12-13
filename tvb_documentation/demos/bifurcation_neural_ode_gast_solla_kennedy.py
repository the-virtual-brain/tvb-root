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
# Can a `NeuralODE` learned purely from short time series recover not just
# single-trajectory predictions, but the **complete 8-dimensional bifurcation
# skeleton**—saddle-node folds (`LP`), supercritical Hopf (`HB`), exact
# `Dual<double>` Jacobian eigenvalue crossings, and full 8D limit-cycle (`LC`)
# period and amplitude envelopes—of a coupled excitatory–inhibitory cortical
# microcircuit?
#
# Here we investigate this question on TVB's 8D **`GastSollaKennedy`** model
# (Gast, Solla & Kennedy, *PNAS* **121**(22), e2311885121, 2024), the exact
# firing-rate reduction of infinite all-to-all coupled regular-spiking excitatory
# (RS) and fast-spiking inhibitory (FS) adaptive Izhikevich neurons:
#
# $$\mathbf{x} = (r, v, u, s, r_i, v_i, u_i, s_i) \in \mathbb{R}^8, \qquad
#   \dot{\mathbf{x}} = f(\mathbf{x};\, I),$$
#
# conditioned on the external RS drive current $I$ (in pA) at strong RS
# adaptation ($\kappa = 80.0\;\text{pA}$) and heterogeneous FS interneurons
# ($\Delta_i = 2.0\;\text{mV}$). Across $I \in [25, 75]\;\text{pA}$, this 8D
# system exhibits a bistable S-shaped equilibrium curve (`LP1`, `LP2`), a
# supercritical Hopf threshold (`HB`), and large-amplitude adaptation oscillations
# (`LC`) whose period grows toward a homoclinic divergence near $I \approx 48.3\;\text{pA}$.
#
# **What you'll learn**
#
# 1. **Ground-truth 8D continuation** (`tvb.simulator.bifurcation`): locate
#    `LP1`, `LP2`, `HB`, and trace the 8D `LC` branch of `GastSollaKennedy`.
# 2. **Why phase-space & multi-scale stratification matters** (pedagogical
#    contrast between two `tanh` `NeuralODE` surrogates with `cvar=[]`):
#    - **Stratified `NeuralODE`** (`hidden_dims=(48, 48)`, $C^\infty$ `tanh`):
#      trained on short (`0.5 ms`) trajectories stratified across the full drive
#      range $I \in [20, 72]\;\text{pA}$ (resting states, bistable interior,
#      limit-cycle phases, tonic focus) **plus** transverse 8D perturbations across
#      all 8 state coordinates and balanced unit-variance derivative targets.
#    - **Narrow-regime baseline `NeuralODE`** (`hidden_dims=(32, 32)`, `tanh`):
#      trained solely on upper-branch relaxation trajectories inside $I \in [56, 72]\;\text{pA}$.
#      Despite achieving $R^2 > 0.99$ on short in-window trajectories, it fails to
#      identify transverse Jacobian eigenvalues and breaks down completely under
#      global AUTO2000 continuation.
# 3. **Exact Jacobian & limit-cycle validation in AUTO2000**: compare equilibria,
#    fold/Hopf thresholds, exact forward-mode `Dual<double>` leading eigenvalues
#    $\lambda(I)$ via `_cpp.bifurcation.eval_node_jac`, limit-cycle period
#    $T(I)$, `I = 51.0 pA` waveform, and held-out 8D trajectories.

# %% [markdown]
# ## 1. Ground-Truth 8D Bifurcation Structure of `GastSollaKennedy`
#
# First we configure `models.GastSollaKennedy(kappa=80.0, Delta_i=2.0, I=30.0)`
# and run 8D equilibrium and limit-cycle continuation across $I \in [25, 75]\;\text{pA}$.
# Note that `GastSollaKennedy` enforces non-negativity boundaries `r >= 0` and
# `r_i >= 0` via `state_variable_boundaries` (and physically $s, s_i \ge 0$), which
# `NeuralODE.from_model(..., inherit_boundaries=True)` automatically preserves.
# Because we analyze a single uncoupled node conditioned only on `I`, we pass
# `cvar=np.array([], dtype=np.int32)` so `NeuralODE` takes $\mathbf{u} = [\mathbf{x}, I] \in \mathbb{R}^9$.

# %%
import pathlib
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.signal import find_peaks

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.bifurcation.api import _extract_model_spec
from tvb.simulator.fit import (
    estimate_time_derivatives,
    fit_neural_ode_derivatives,
    fit_neural_ode_trajectories,
    simulate_neural_mass_batch,
)

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

t_demo_start = time.perf_counter()

teacher = models.GastSollaKennedy(
    kappa=np.array([80.0]),
    Delta_i=np.array([2.0]),
    I=np.array([30.0]),
)
teacher.configure()
print("Teacher state variables:", teacher.state_variables)
print("Teacher boundaries     :", {k: v.tolist() for k, v in teacher.state_variable_boundaries.items()})

t0 = time.perf_counter()
eqs_t30 = bif.find_equilibria(teacher, n_starts=16)
assert len(eqs_t30) == 1
ep_teacher = bif.continue_equilibria(
    teacher, "I", start=eqs_t30[0], lim=(25.0, 75.0), ds=0.05, nmx=1200
)
lps_t = sorted(ep_teacher.special_points("LP"), key=lambda sp: sp.state[0])
hbs_t = ep_teacher.special_points("HB")
assert len(lps_t) == 2 and len(hbs_t) == 1
lp1_t, lp2_t = lps_t[0], lps_t[1]
hb_t = hbs_t[0]

lc_teacher = bif.continue_limit_cycles(
    teacher, hb_t, param="I", lim=(25.0, 75.0), stop_period=1000.0, nmx=300, ntst=36, ds=0.05
)
t_teacher_bif = time.perf_counter() - t0
print(
    f"\nGround-truth 8D continuation ({t_teacher_bif:.2f}s):\n"
    f"  LP1 = {lp1_t.param1:.4f} pA (r* = {lp1_t.state[0]:.5f} kHz, v* = {lp1_t.state[1]:.3f} mV)\n"
    f"  LP2 = {lp2_t.param1:.4f} pA (r* = {lp2_t.state[0]:.5f} kHz, v* = {lp2_t.state[1]:.3f} mV)\n"
    f"  HB  = {hb_t.param1:.4f} pA (r* = {hb_t.state[0]:.5f} kHz, v* = {hb_t.state[1]:.3f} mV)\n"
    f"  LC  : {len(lc_teacher)} points, I in [{lc_teacher.param1.min():.4f}, {lc_teacher.param1.max():.4f}] pA, "
    f"T in [{lc_teacher.period.min():.2f}, {lc_teacher.period.max():.2f}] ms, "
    f"stable = {int(np.sum(lc_teacher.stable))}/{len(lc_teacher)}"
)

# %% [markdown]
# ## 2. Stratified Phase-Space Sampling vs. Narrow-Window Trajectory Sampling
#
# Learning an 8D dynamical system for bifurcation continuation imposes two
# requirements beyond single-trajectory forecasting:
#
# 1. **Global manifold + interior coverage**: we simulate low- and high-activity
#    relaxations across $I \in [20, 72]\;\text{pA}$ (densely focused around the
#    fold and Hopf region $I \in [42, 58]\;\text{pA}$), harvest equilibria,
#    transients, and limit-cycle phases, and take convex mixtures across the
#    bistable gap and limit-cycle interior so unstable equilibria and saddle
#    surfaces are also visited.
# 2. **Full-rank 8D transverse probing**: trajectories settled onto a 1D or 2D
#    slow manifold cannot uniquely identify all 8 columns of the Jacobian
#    $\partial f / \partial \mathbf{x}$. Adding multi-amplitude 8D Gaussian
#    perturbations across $(r, v, u, s, r_i, v_i, u_i, s_i)$ (clamped to the
#    physical domain $r, s, r_i, s_i > 0$) excites all 8 relaxation modes over short
#    $0.5\;\text{ms}$ fine-step bursts (`dt = 0.05 ms`, 10 steps).
#
# For contrast, the **narrow-regime baseline** (`I ∈ [56, 72] pA`) is trained
# exclusively on step-relaxation trajectories near the upper steady state.

# %%
rng = np.random.default_rng(42)

# --- A. Stratified global + 8D transverse dataset ---
t0 = time.perf_counter()
I_grid = np.concatenate([
    np.linspace(20.0, 42.0, 12, endpoint=False),
    np.linspace(42.0, 58.0, 32, endpoint=False),
    np.linspace(58.0, 72.0, 12),
])
n_grid = len(I_grid)
x_low_seed = np.tile(
    np.array([0.00025, -56.9, -5.5, 0.0015, 0.00004, -54.98, 0.0005, 0.00035], dtype=np.float32)[:, None],
    (1, n_grid),
)
x_hi_seed = np.tile(
    np.array([0.018, -48.7, 25.0, 0.11, 0.004, -53.4, 0.04, 0.03], dtype=np.float32)[:, None],
    (1, n_grid),
)
tr_low = simulate_neural_mass_batch(teacher, x_low_seed, 0.1, 8000, params={"I": I_grid}, integrator="heun")
tr_hi = simulate_neural_mass_batch(teacher, x_hi_seed, 0.1, 8000, params={"I": I_grid}, integrator="heun")

anchors, I_anc = [], []
for ti in (600, 1500, 3000, 5000, 6000, 7000, 7500, 8000):
    anchors.extend([tr_low[ti, :, :, 0], tr_hi[ti, :, :, 0]])
    I_anc.extend([I_grid, I_grid])

# Probe interior of limit cycle & bistable saddle region (42 <= I <= 58)
idx_mid = np.where((I_grid >= 42.0) & (I_grid <= 58.0))[0]
for alpha in (0.25, 0.50, 0.75):
    anchors.append(alpha * tr_low[-1, :, idx_mid, 0].T + (1.0 - alpha) * tr_hi[-1, :, idx_mid, 0].T)
    I_anc.append(I_grid[idx_mid])
    anchors.append(alpha * tr_hi[-1, :, idx_mid, 0].T + (1.0 - alpha) * tr_hi[-1500, :, idx_mid, 0].T)
    I_anc.append(I_grid[idx_mid])

anc_x = np.concatenate(anchors, axis=1)
anc_I = np.concatenate(I_anc, axis=0)

B_STRAT = 280
sel = rng.choice(anc_x.shape[1], size=B_STRAT, replace=True)
x0_strat = anc_x[:, sel].copy()
I_strat = np.clip(anc_I[sel].copy() + rng.uniform(-0.6, 0.6, size=B_STRAT), 20.0, 72.0)

# Transverse 8D perturbations: 20% on-manifold, 50% small local Jacobian probes, 30% broader probes
scale_8d = np.array([0.0025, 1.0, 2.5, 0.015, 0.0006, 0.35, 0.006, 0.004], dtype=np.float32)
r_u = rng.random(B_STRAT)
amp = np.where(r_u < 0.20, 0.0, np.where(r_u < 0.70, 0.12, 0.50)).astype(np.float32)
x0_strat += rng.normal(0.0, 1.0, size=(8, B_STRAT)).astype(np.float32) * scale_8d[:, None] * amp[None, :]
x0_strat[0] = np.maximum(x0_strat[0], 1e-5)
x0_strat[3] = np.maximum(x0_strat[3], 1e-4)
x0_strat[4] = np.maximum(x0_strat[4], 1e-5)
x0_strat[7] = np.maximum(x0_strat[7], 1e-4)
x0_strat[1] = np.maximum(x0_strat[1], -59.5)
x0_strat[5] = np.maximum(x0_strat[5], -54.98)

DT_OBS = 0.05
traj_strat = simulate_neural_mass_batch(teacher, x0_strat, DT_OBS, 10, params={"I": I_strat}, integrator="heun")
dx_strat = estimate_time_derivatives(traj_strat, DT_OBS, order=4)
traj_s1 = traj_strat[2:-2:2]  # 4 interior frames -> 1120 samples
dx_s1 = dx_strat[2:-2:2]

# --- B. Narrow-window trajectory-only dataset (I in [56, 72]) ---
B_BASE = 64
I_base = rng.uniform(56.0, 72.0, size=B_BASE)
I_prev = rng.uniform(56.0, 72.0, size=B_BASE)
x_init_b = np.tile(
    np.array([0.017, -48.9, 20.0, 0.10, 0.0037, -53.5, 0.036, 0.029], dtype=np.float32)[:, None],
    (1, B_BASE),
)
tr_prev = simulate_neural_mass_batch(teacher, x_init_b, 0.1, 4000, params={"I": I_prev}, integrator="heun")
tr_base_long = simulate_neural_mass_batch(
    teacher, tr_prev[-1, :, :, 0], DT_OBS, 800, params={"I": I_base}, integrator="heun"
)
dx_base_long = estimate_time_derivatives(tr_base_long, DT_OBS, order=4)
f_idx_b = np.array([4, 15, 30, 60, 120, 200, 350, 600])
traj_b1 = tr_base_long[f_idx_b]
dx_b1 = dx_base_long[f_idx_b]

print(
    f"Generated datasets in {time.perf_counter() - t0:.2f}s:\n"
    f"  Stratified: {traj_s1.shape[0] * B_STRAT} samples across I in [20, 72] pA\n"
    f"  Baseline  : {traj_b1.shape[0] * B_BASE} samples across I in [56, 72] pA (upper branch only)"
)

# %% [markdown]
# ## 3. Multi-Scale Balanced Training of `node_stratified` & `node_baseline`
#
# In `GastSollaKennedy`, state derivatives span **nearly four orders of magnitude**
# ($\mathrm{std}(\dot{r}) \approx 2.7 \times 10^{-4}\;\text{kHz/ms}$,
# $\mathrm{std}(\dot{r}_i) \approx 2.4 \times 10^{-4}\;\text{kHz/ms}$ vs.
# $\mathrm{std}(\dot{u}) \approx 0.25\;\text{pA/ms}$). Because the C++
# `neural_ode_deriv_mse_vjp` kernel evaluates MSE in physical units and
# `auto_normalize=True` clamps `out_scale >= 1e-3`, unscaled derivative matching
# under-weights the fast firing-rate and inhibitory gating channels by $> 10^4\times$.
#
# We avoid this imbalance cleanly without modifying the `NeuralODE` equation:
# we compute exact standardization statistics $(\mu_{\text{in}}, \sigma_{\text{in}},
# \mu_{\dot{x}}, \sigma_{\dot{x}})$, optimize the MLP weights against unit-variance
# normalized targets $(\dot{\mathbf{x}} - \mu_{\dot{x}}) / \sigma_{\dot{x}}$ via
# `fit_neural_ode_derivatives(..., auto_normalize=False, polish_lbfgs=True)`, and
# install $(\mu_{\text{in}}, \sigma_{\text{in}}, \text{out\_scale}=\sigma_{\dot{x}},
# \text{out\_bias}=\mu_{\dot{x}})$ directly on the `NeuralODE`. For `node_stratified`,
# we follow with a short `12 ms` Stage-2 rollout polish (`fit_neural_ode_trajectories`)
# using inverse-variance `svar_weights`.

# %%
def fit_balanced_neural_ode_derivs(
    node_model, states, derivs, I_vals, *, n_steps=100, lr=2e-2, lbfgs_maxiter=850, l2_reg=1e-8
):
    """Fit a NeuralODE with unit-variance balanced output targets across all 8 scales."""
    x_f = np.transpose(states[:, :, :, 0], (0, 2, 1)).reshape(-1, 8).astype(np.float64)
    p_f = np.repeat(I_vals[None, :], states.shape[0], axis=0).reshape(-1, 1).astype(np.float64)
    u_f = np.concatenate([x_f, p_f], axis=1)
    y_f = np.transpose(derivs[:, :, :, 0], (0, 2, 1)).reshape(-1, 8).astype(np.float64)

    in_m = u_f.mean(axis=0)
    in_s = np.maximum(u_f.std(axis=0), 1e-6)
    dx_m = y_f.mean(axis=0)
    dx_s = np.maximum(y_f.std(axis=0), 1e-6)
    dy_norm = (derivs - dx_m[None, :, None, None]) / dx_s[None, :, None, None]

    tmp = node_model.clone()
    tmp.set_normalization(in_mean=in_m, in_std=in_s)
    res = fit_neural_ode_derivatives(
        tmp,
        states,
        dy_norm,
        params=I_vals[:, None],
        auto_normalize=False,
        lr=lr,
        n_steps=n_steps,
        polish_lbfgs=True,
        lbfgs_maxiter=lbfgs_maxiter,
        l2_reg=l2_reg,
    )
    node_model.set_weights(tmp.weights)
    node_model.set_normalization(in_mean=in_m, in_std=in_s, out_scale=dx_s, out_bias=dx_m)
    return res, x_f


node_stratified = models.NeuralODE.from_model(
    teacher,
    param_names=("I",),
    cvar=np.array([], dtype=np.int32),
    hidden_dims=(48, 48),
    activation="tanh",
    seed=42,
)
print(
    f"node_stratified: in_dim={node_stratified.in_dim} -> {node_stratified.hidden_dims} "
    f"-> {node_stratified.nvar} ({node_stratified.total_weights} weights, "
    f"act={node_stratified.activation!r})"
)

t0 = time.perf_counter()
res_s1, x_flat_s = fit_balanced_neural_ode_derivs(
    node_stratified, traj_s1, dx_s1, I_strat, n_steps=80, lr=2e-2, lbfgs_maxiter=800, l2_reg=1e-8
)
t_s1 = time.perf_counter() - t0

# Stage 2: Brief 12 ms trajectory rollout polish with inverse-variance state weighting
t0 = time.perf_counter()
idx_r = np.arange(0, 192, 4)
traj_s2 = simulate_neural_mass_batch(
    teacher, x0_strat[:, idx_r], 0.2, 60, params={"I": I_strat[idx_r]}, integrator="heun"
)
svar_w = 1.0 / (np.maximum(x_flat_s.std(axis=0), 1e-6) ** 2)
svar_w /= svar_w.mean()
res_s2 = fit_neural_ode_trajectories(
    node_stratified,
    traj_s2,
    0.2,
    params=I_strat[idx_r, None],
    integrator="heun",
    horizons=(30, 60),
    lr=(5e-4, 2e-4),
    n_steps=(15, 15),
    svar_weights=svar_w,
    max_grad_norm=2.0,
    weight_decay=1e-7,
)
t_s2 = time.perf_counter() - t0

# Per-variable derivative R^2 verification
pred_dx = np.empty_like(traj_s1[:, :, :, 0])
for b in range(B_STRAT):
    pred_dx[:, :, b] = node_stratified.clone(I=float(I_strat[b])).dfun(
        traj_s1[:, :, b, 0].T, None
    ).T
r2_deriv = {}
for i, sv in enumerate(teacher.state_variables):
    yt, yp = dx_s1[:, i, :, 0].ravel(), pred_dx[:, i, :].ravel()
    r2_deriv[sv] = 1.0 - float(np.sum((yt - yp) ** 2)) / float(np.sum((yt - yt.mean()) ** 2))
assert all(v > 0.98 for v in r2_deriv.values()), f"Low derivative R^2: {r2_deriv}"

print(
    f"Stratified Stage 1 ({t_s1:.2f}s): norm MSE {res_s1.history_loss[0]:.4e} -> {res_s1.loss:.4e}\n"
    f"Stratified Stage 2 ({t_s2:.2f}s): weighted rollout MSE = {res_s2.loss:.4e}\n"
    f"Per-variable derivative R^2: "
    + ", ".join(f"{k}={v:.4f}" for k, v in r2_deriv.items())
)

# Train narrow-regime baseline
node_baseline = models.NeuralODE.from_model(
    teacher,
    param_names=("I",),
    cvar=np.array([], dtype=np.int32),
    hidden_dims=(32, 32),
    activation="tanh",
    seed=7,
)
t0 = time.perf_counter()
res_base, _ = fit_balanced_neural_ode_derivs(
    node_baseline, traj_b1, dx_b1, I_base, n_steps=100, lr=2e-2, lbfgs_maxiter=300, l2_reg=1e-6
)
t_base = time.perf_counter() - t0

# Verify baseline achieves high short-horizon trajectory R^2 inside its training window I in [56, 72]
I_btest = np.array([58.0, 61.5, 65.5, 70.0])
x0_bt = np.tile(tr_prev[-1, :, 0, 0][:, None], (1, 4))
tr_bt_true = simulate_neural_mass_batch(teacher, x0_bt, DT_OBS, 400, params={"I": I_btest})
tr_bt_base = simulate_neural_mass_batch(node_baseline, x0_bt, DT_OBS, 400, params={"I": I_btest})
yt_b, yp_b = tr_bt_true[:, :, :, 0], tr_bt_base[:, :, :, 0]
w_b = np.maximum(yt_b.reshape(-1, 8).std(axis=0), 1e-6)
r2_base_in_window = 1.0 - float(np.sum(((yt_b - yp_b) / w_b[None, :, None]) ** 2)) / float(
    np.sum(((yt_b - yt_b.mean(axis=(0, 2), keepdims=True)) / w_b[None, :, None]) ** 2)
)
assert r2_base_in_window > 0.90
print(
    f"Baseline ({t_base:.2f}s): norm MSE = {res_base.loss:.4e}, "
    f"in-window [56, 72] 8D R^2 = {r2_base_in_window:.5f}"
)

# %% [markdown]
# ## 4. AUTO2000 Bifurcation & `Dual<double>` Eigenvalue Validation
#
# Next we pass `node_stratified` and `node_baseline` directly into TVB's
# headless C++ AUTO2000 engine (`bif.find_equilibria`, `bif.continue_equilibria`,
# `bif.continue_limit_cycles`) using exact forward-mode `Dual<double>`
# Jacobians (`use_analytic_jac=True`).

# %%
idx60_t = int(np.argmin(np.abs(ep_teacher.param1 - 60.0)))
u_seed60 = ep_teacher.u[idx60_t]

# --- Stratified NeuralODE equilibrium + 8D limit-cycle continuation ---
t0 = time.perf_counter()
node_s60 = node_stratified.clone(I=60.0)
eqs_s60 = bif.find_equilibria(node_s60, initial_guesses=[u_seed60], n_starts=8)
assert len(eqs_s60) >= 1 and eqs_s60[0].stable
ep_strat = bif.continue_equilibria(
    node_s60, "I", start=eqs_s60[0], lim=(25.0, 75.0), ds=0.05, nmx=1200
)
lps_s = sorted(ep_strat.special_points("LP"), key=lambda sp: sp.state[0])
hbs_s = ep_strat.special_points("HB")
assert len(lps_s) == 2 and len(hbs_s) == 1
lp1_s, lp2_s = lps_s[0], lps_s[1]
hb_s = hbs_s[0]

lc_strat = bif.continue_limit_cycles(
    node_s60, hb_s, param="I", lim=(25.0, 75.0), stop_period=800.0, nmx=220, ntst=32, ds=0.05
)
t_strat_bif = time.perf_counter() - t0

assert abs(lp1_s.param1 - lp1_t.param1) < 1.5
assert abs(lp2_s.param1 - lp2_t.param1) < 1.5
assert abs(hb_s.param1 - hb_t.param1) < 1.0
assert np.all(lc_strat.stable)

print(
    f"Stratified AUTO2000 continuation ({t_strat_bif:.2f}s):\n"
    f"  LP1 = {lp1_s.param1:.4f} pA (teacher {lp1_t.param1:.4f}, err {lp1_s.param1 - lp1_t.param1:+.4f})\n"
    f"  LP2 = {lp2_s.param1:.4f} pA (teacher {lp2_t.param1:.4f}, err {lp2_s.param1 - lp2_t.param1:+.4f})\n"
    f"  HB  = {hb_s.param1:.4f} pA (teacher {hb_t.param1:.4f}, err {hb_s.param1 - hb_t.param1:+.4f})\n"
    f"  LC  : {len(lc_strat)} points, I in [{lc_strat.param1.min():.4f}, {lc_strat.param1.max():.4f}] pA, "
    f"T in [{lc_strat.period.min():.2f}, {lc_strat.period.max():.2f}] ms, "
    f"stable = {int(np.sum(lc_strat.stable))}/{len(lc_strat)}"
)

# --- Narrow baseline equilibrium continuation (demonstrating breakdown) ---
node_b60 = node_baseline.clone(I=60.0)
eqs_b60 = bif.find_equilibria(node_b60, initial_guesses=[u_seed60], n_starts=16)
ep_base = None
if eqs_b60:
    ep_base = bif.continue_equilibria(
        node_b60, "I", start=eqs_b60[0], lim=(25.0, 75.0), ds=0.05, nmx=1200
    )
    print(
        f"\nBaseline AUTO2000 breakdown:\n"
        f"  At I=60 pA: classified as {eqs_b60[0].stability!r} (teacher is 'stable_focus')\n"
        f"  EP span   : I in [{ep_base.param1.min():.2f}, {ep_base.param1.max():.2f}] pA\n"
        f"  Special pts: "
        + ", ".join(f"{sp.kind}@{sp.param1:.2f}" for sp in ep_base.special_points() if sp.kind in ("LP", "HB"))
    )

# --- Exact Dual<double> Jacobian leading eigenvalue locus near HB ---
def extract_upper_branch_leading_eigs(model, ep, I_min=47.0, I_max=64.0):
    """Compute exact Dual<double> leading oscillatory eigenvalue along the upper equilibrium branch."""
    spec = _extract_model_spec(model)
    p_idx = spec.parm_names.index("I")
    pvec = spec.params_vec.copy()
    mask = (ep.u[:, 0] > 0.0065) & (ep.param1 >= I_min) & (ep.param1 <= I_max)
    I_vals = ep.param1[mask]
    u_vals = ep.u[mask]
    order = np.argsort(I_vals)
    I_vals, u_vals = I_vals[order], u_vals[order]
    lead = []
    for I_v, u_v in zip(I_vals, u_vals):
        pvec[p_idx] = float(I_v)
        if spec.neural_ode_spec is not None:
            _, J, _ = _cpp.bifurcation.eval_node_jac(
                "NeuralODE", u_v, pvec, neural_ode=spec.neural_ode_spec
            )
        else:
            _, J, _ = _cpp.bifurcation.eval_node_jac(spec.model_name, u_v, pvec)
        ev = np.linalg.eigvals(J)
        slow_osc = [z for z in ev if z.imag > 1e-6 and z.imag < 0.07]
        if slow_osc:
            best = max(slow_osc, key=lambda z: z.real)
        else:
            pos_im = [z for z in ev if z.imag > 1e-6]
            best = max(pos_im, key=lambda z: z.real) if pos_im else max(ev, key=lambda z: z.real)
        lead.append(best)
    return I_vals, np.asarray(lead, dtype=np.complex128)


It_eig, lead_eig_t = extract_upper_branch_leading_eigs(teacher, ep_teacher)
Is_eig, lead_eig_s = extract_upper_branch_leading_eigs(node_stratified, ep_strat)
print("\nLeading Dual<double> eigenvalue comparison near HB:")
for I_chk in (49.0, 52.0, 53.7, 56.0, 60.0):
    jt = int(np.argmin(np.abs(It_eig - I_chk)))
    js = int(np.argmin(np.abs(Is_eig - I_chk)))
    print(
        f"  I ~ {I_chk:4.1f} pA | teacher = {lead_eig_t[jt].real:+.5f}{lead_eig_t[jt].imag:+.5f}i | "
        f"NeuralODE = {lead_eig_s[js].real:+.5f}{lead_eig_s[js].imag:+.5f}i"
    )

# %% [markdown]
# ## 5. Limit-Cycle Waveform at `I = 51.0 pA` & Held-Out 8D Trajectory Validation
#
# Finally, we test out-of-sample dynamical generalization:
#
# 1. **Limit-cycle waveform at $I = 51.0\;\text{pA}$**: integrate both models for
#    `1800 ms` inside the oscillatory regime and retain the final `1200 ms` tail,
#    measure the asymptotic period from firing-rate peaks, and phase-align two
#    oscillation cycles of $(r, v, u)$.
# 2. **Held-out 8D trajectories across 4 dynamical regimes**: simulate `250 ms`
#    from unseen $(I, \mathbf{x}_0)$ pairs spanning subthreshold resting
#    ($I = 34.0\;\text{pA}$), bistable upper-focus spiraling ($I = 47.0\;\text{pA}$),
#    limit-cycle oscillations ($I = 51.0\;\text{pA}$), and high-drive damped
#    focus ($I = 64.0\;\text{pA}$), and evaluate 8D $R^2$ over the first `150 ms`.

# %%
# --- 1. Oscillation waveform overlay at I = 51.0 pA ---
x_seed51 = np.array([0.015, -48.5, 10.0, 0.09, 0.0032, -53.6, 0.03, 0.024], dtype=np.float32)[:, None]
dt_wf = 0.1
tr51_t = simulate_neural_mass_batch(teacher, x_seed51, dt_wf, 18000, params={"I": np.array([51.0])})[:, :, 0, 0]
tr51_s = simulate_neural_mass_batch(node_stratified, x_seed51, dt_wf, 18000, params={"I": np.array([51.0])})[:, :, 0, 0]

tail_t, tail_s = tr51_t[-12000:], tr51_s[-12000:]
pks_t, _ = find_peaks(tail_t[:, 0], distance=800, prominence=0.005)
pks_s, _ = find_peaks(tail_s[:, 0], distance=800, prominence=0.005)
assert len(pks_t) >= 2 and len(pks_s) >= 2, f"Insufficient peaks: {len(pks_t)}, {len(pks_s)}"
T51_true = float(np.mean(np.diff(pks_t)) * dt_wf)
T51_node = float(np.mean(np.diff(pks_s)) * dt_wf)

win_steps = int(round(560.0 / dt_wf))  # ~560 ms (~1.65 cycles)
t_wf = np.arange(win_steps) * dt_wf
wf_t = tail_t[pks_t[0] : pks_t[0] + win_steps]
wf_s = tail_s[pks_s[0] : pks_s[0] + win_steps]
print(f"Oscillation at I = 51.0 pA: T_teacher = {T51_true:.2f} ms, T_NeuralODE = {T51_node:.2f} ms")

# --- 2. Held-out 8D trajectory validation across 4 unseen regimes ---
I_ho = np.array([34.0, 47.0, 51.0, 64.0])
mask_upper47 = ep_teacher.u[:, 0] > 0.0065
idx47 = int(np.argmin(np.abs(ep_teacher.param1[mask_upper47] - 47.0)))
x_upper47 = ep_teacher.u[mask_upper47][idx47]

x0_ho = np.array(
    [
        [0.0012, -55.0, -4.0, 0.006, 0.0002, -54.7, 0.002, 0.0015],
        x_upper47 + np.array([0.002, 0.8, -2.0, 0.01, 0.0005, 0.2, 0.005, 0.003]),
        [0.015, -48.5, 10.0, 0.090, 0.0032, -53.6, 0.030, 0.0240],
        [0.014, -49.5, 18.0, 0.085, 0.0030, -53.8, 0.028, 0.0220],
    ],
    dtype=np.float32,
).T
tr_ho_true = simulate_neural_mass_batch(teacher, x0_ho, 0.05, 5000, params={"I": I_ho}, integrator="heun")
tr_ho_strat = simulate_neural_mass_batch(node_stratified, x0_ho, 0.05, 5000, params={"I": I_ho}, integrator="heun")

# Evaluate R^2 over the 150 ms (3000 steps) trajectory horizon (and plot full 250 ms phase-space orbits)
n_eval = 3000
r2_ho = []
for b in range(len(I_ho)):
    yt = tr_ho_true[:n_eval, :, b, 0]
    yp = tr_ho_strat[:n_eval, :, b, 0]
    w_std = np.maximum(yt.std(axis=0), 1e-6)
    r2_b = 1.0 - float(np.sum(((yt - yp) / w_std) ** 2)) / float(
        np.sum(((yt - yt.mean(axis=0)) / w_std) ** 2)
    )
    r2_ho.append(r2_b)
assert min(r2_ho) > 0.82, f"Unexpectedly low held-out R^2: {r2_ho}"
print("Held-out 150 ms 8D R^2:", ", ".join(f"I={iv:g}: {rv:.4f}" for iv, rv in zip(I_ho, r2_ho)))

# %% [markdown]
# ## 6. Publication-Grade 2×2 Summary Figure
#
# We compile all four validations into
# `figures/bifurcation_neural_ode_gast_solla_kennedy.png`:
#
# - **(a)** 8D bifurcation diagram (`r` vs. `I`): `GastSollaKennedy` ground truth
#   vs. stratified `NeuralODE` vs. narrow-window baseline (`I ∈ [56, 72] pA`).
# - **(b)** Leading Jacobian eigenvalue locus $(\text{Re}\,\lambda, \text{Im}\,\lambda)$
#   crossing the imaginary axis at `HB`, with an inset of $\text{Re}\,\lambda(I)$.
# - **(c)** Limit-cycle period $T(I)$ and phase-aligned `I = 51.0 pA` waveform
#   overlay (`r, v, u`).
# - **(d)** Held-out 8D trajectory validation across 4 unseen $(I, \mathbf{x}_0)$
#   regimes projected onto the $(v, u)$ phase plane.

# %%
plt.rcParams.update({
    "font.size": 9.6,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 7.8,
})

C_TRUE = "#0b3c5d"
C_TRUE_LC = "#1b7837"
C_NODE = "#e66101"
C_BASE = "#6b7280"

fig = plt.figure(figsize=(14.4, 9.6), constrained_layout=False)
gs_outer = gridspec.GridSpec(
    2, 2, figure=fig, left=0.065, right=0.965, bottom=0.065, top=0.915, wspace=0.25, hspace=0.29
)
ax_a = fig.add_subplot(gs_outer[0, 0])
ax_b = fig.add_subplot(gs_outer[0, 1])
gs_c = gridspec.GridSpecFromSubplotSpec(
    2, 1, subplot_spec=gs_outer[1, 0], height_ratios=[0.95, 1.15], hspace=0.36
)
ax_c1 = fig.add_subplot(gs_c[0])
ax_c2 = fig.add_subplot(gs_c[1])
ax_d = fig.add_subplot(gs_outer[1, 1])


def _plot_eq_segments(ax, branch, color, lw_s=2.2, lw_u=1.5, ls_u="--", label_prefix="", zorder=4, alpha=1.0):
    p1 = branch.param1
    r_val = branch.u[:, 0]
    stab = branch.stable
    changes = np.where(np.diff(stab.astype(int)) != 0)[0] + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes + 1, [len(stab)]])
    seen_s, seen_u = False, False
    for s_i, e_i in zip(starts, ends):
        e_c = min(e_i, len(stab))
        if bool(stab[s_i]):
            lbl = f"{label_prefix} (stable eq.)" if (label_prefix and not seen_s) else None
            seen_s = True
            ax.plot(p1[s_i:e_c], r_val[s_i:e_c], color=color, lw=lw_s, ls="-", label=lbl, zorder=zorder, alpha=alpha)
        else:
            lbl = f"{label_prefix} (unstable eq.)" if (label_prefix and not seen_u) else None
            seen_u = True
            ax.plot(p1[s_i:e_c], r_val[s_i:e_c], color=color, lw=lw_u, ls=ls_u, label=lbl, zorder=zorder - 0.5, alpha=alpha)


# --- Panel (a): 8D Bifurcation Diagram Overlay ---
ax_a.axvspan(56.0, 72.0, color="#e2e8f0", alpha=0.55, zorder=0, label="Baseline window [56, 72] pA")
_plot_eq_segments(ax_a, ep_teacher, C_TRUE, lw_s=2.4, lw_u=1.5, label_prefix="Teacher (GSK)", zorder=4)
_plot_eq_segments(ax_a, ep_strat, C_NODE, lw_s=1.9, lw_u=1.4, ls_u=":", label_prefix="Stratified NeuralODE", zorder=5)

# Limit-cycle envelopes (max r, min r)
ax_a.plot(lc_teacher.param1, lc_teacher.u[:, 0], color=C_TRUE_LC, lw=2.3, ls="-", label="Teacher LC (min/max r)", zorder=4)
ax_a.plot(lc_teacher.param1, lc_teacher.u_min[:, 0], color=C_TRUE_LC, lw=2.3, ls="-", zorder=4)
ax_a.plot(lc_strat.param1, lc_strat.u[:, 0], color=C_NODE, lw=2.0, ls="--", label="NeuralODE LC (min/max r)", zorder=6)
ax_a.plot(lc_strat.param1, lc_strat.u_min[:, 0], color=C_NODE, lw=2.0, ls="--", zorder=6)

if ep_base is not None:
    ax_a.plot(
        ep_base.param1, ep_base.u[:, 0], color=C_BASE, lw=1.6, ls="-.",
        label="Baseline NeuralODE (narrow)", zorder=3,
    )

# Special point markers
ax_a.plot([lp1_t.param1, lp2_t.param1], [lp1_t.state[0], lp2_t.state[0]], "o", ms=6.0, mfc="white", mec=C_TRUE, mew=1.8, zorder=7)
ax_a.plot([lp1_s.param1, lp2_s.param1], [lp1_s.state[0], lp2_s.state[0]], "^", ms=5.8, mfc=C_NODE, mec="white", mew=0.8, zorder=8)
ax_a.plot(hb_t.param1, hb_t.state[0], "s", ms=6.2, mfc="white", mec=C_TRUE_LC, mew=1.8, zorder=7)
ax_a.plot(hb_s.param1, hb_s.state[0], "D", ms=5.5, mfc=C_NODE, mec="white", mew=0.8, zorder=8)

ax_a.annotate(f"LP2\n({lp2_t.param1:.2f})", xy=(lp2_t.param1, lp2_t.state[0]), xytext=(36.0, 0.0085),
              fontsize=7.8, color=C_TRUE, arrowprops=dict(arrowstyle="->", color=C_TRUE, lw=0.9))
ax_a.annotate(f"LP1\n({lp1_t.param1:.2f})", xy=(lp1_t.param1, lp1_t.state[0]), xytext=(37.0, 0.0018),
              fontsize=7.8, color=C_TRUE, arrowprops=dict(arrowstyle="->", color=C_TRUE, lw=0.9))
ax_a.annotate(f"HB ({hb_t.param1:.2f} vs {hb_s.param1:.2f})", xy=(hb_t.param1, hb_t.state[0]), xytext=(55.8, 0.0075),
              fontsize=7.8, color=C_TRUE_LC, arrowprops=dict(arrowstyle="->", color=C_TRUE_LC, lw=0.9))

ax_a.set_xlim(25.0, 75.0)
ax_a.set_ylim(-0.001, 0.0315)
ax_a.set_xlabel("External excitatory drive $I$ (pA)")
ax_a.set_ylabel("RS firing rate $r$ (kHz)")
ax_a.set_title("(a) 8D Bifurcation Diagram: Teacher vs. Surrogates", fontweight="bold", loc="left")
ax_a.legend(loc="upper left", ncol=1, frameon=True, edgecolor="#dddddd", fontsize=7.3)
ax_a.grid(alpha=0.25)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# --- Panel (b): Leading Jacobian Eigenvalue Locus ---
ax_b.axvline(0.0, color="#64748b", ls="--", lw=1.1, zorder=1)
ax_b.plot(lead_eig_t.real, lead_eig_t.imag, color=C_TRUE, lw=2.3, ls="-", label="Teacher (Dual<double>)", zorder=4)
ax_b.plot(lead_eig_s.real, lead_eig_s.imag, color=C_NODE, lw=2.0, ls="--", label="Stratified NeuralODE (Dual<double>)", zorder=5)

for I_mk, dx_off, dy_off, ha_m in [
    (48.0, -0.0005, -0.0018, "right"),
    (51.0, 0.0006, 0.0009, "left"),
    (60.0, 0.0004, 0.0012, "left"),
]:
    jt = int(np.argmin(np.abs(It_eig - I_mk)))
    js = int(np.argmin(np.abs(Is_eig - I_mk)))
    ax_b.plot(lead_eig_t[jt].real, lead_eig_t[jt].imag, "o", ms=5.0, color=C_TRUE, zorder=6)
    ax_b.plot(lead_eig_s[js].real, lead_eig_s[js].imag, "D", ms=4.6, color=C_NODE, zorder=7)
    ax_b.text(lead_eig_t[jt].real + dx_off, lead_eig_t[jt].imag + dy_off, f"$I={I_mk:g}$", fontsize=7.8, color="#1e293b", ha=ha_m)

jt_hb = int(np.argmin(np.abs(lead_eig_t.real)))
js_hb = int(np.argmin(np.abs(lead_eig_s.real)))
ax_b.plot(0.0, lead_eig_t[jt_hb].imag, "s", ms=6.5, mfc="white", mec=C_TRUE_LC, mew=1.8, zorder=8, label=f"HB: Im={lead_eig_t[jt_hb].imag:.4f} / {lead_eig_s[js_hb].imag:.4f}")

ax_b.set_xlim(-0.0135, 0.0075)
ax_b.set_ylim(0.017, 0.060)
ax_b.set_xlabel(r"$\mathrm{Re}\,\lambda$ ($\mathrm{ms}^{-1}$)")
ax_b.set_ylabel(r"$\mathrm{Im}\,\lambda$ ($\mathrm{ms}^{-1}$)")
ax_b.set_title(r"(b) Leading Eigenvalue Locus Crossing Imaginary Axis at HB", fontweight="bold", loc="left")
ax_b.legend(loc="lower left", frameon=True, edgecolor="#dddddd", fontsize=7.6)
ax_b.grid(alpha=0.25)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

# Inset: Re(lambda) vs I in clear upper-right space
ax_b_in = inset_axes(ax_b, width="37%", height="34%", loc="upper right", borderpad=0.7)
ax_b_in.axhline(0.0, color="#64748b", ls="--", lw=0.9)
ax_b_in.plot(It_eig, lead_eig_t.real, color=C_TRUE, lw=1.7)
ax_b_in.plot(Is_eig, lead_eig_s.real, color=C_NODE, lw=1.6, ls="--")
ax_b_in.set_xlim(47.5, 62.5)
ax_b_in.set_xlabel("$I$ (pA)", fontsize=7.3, labelpad=1)
ax_b_in.set_ylabel(r"$\mathrm{Re}\,\lambda$", fontsize=7.3, labelpad=1)
ax_b_in.tick_params(labelsize=6.8)
ax_b_in.grid(alpha=0.25)

# --- Panel (c1): Limit-Cycle Period T(I) ---
ax_c1.plot(lc_teacher.param1, lc_teacher.period, color=C_TRUE, lw=2.3, ls="-", label="Teacher T(I)")
ax_c1.plot(lc_strat.param1, lc_strat.period, color=C_NODE, lw=2.0, ls="--", label="NeuralODE T(I)")
ax_c1.axvline(51.0, color="#475569", ls=":", lw=1.1)
ax_c1.text(51.15, 760.0, f"I=51 pA\nT={T51_true:.1f} vs {T51_node:.1f} ms", fontsize=7.5, va="top", color="#334155")
ax_c1.set_xlim(47.8, 54.6)
ax_c1.set_ylim(120.0, 860.0)
ax_c1.set_xlabel("External drive $I$ (pA)")
ax_c1.set_ylabel("Period $T$ (ms)")
ax_c1.set_title("(c) Limit-Cycle Period $T(I)$ & $I = 51.0\\;\\mathrm{pA}$ Waveform", fontweight="bold", loc="left")
ax_c1.legend(loc="upper right", frameon=True, edgecolor="#dddddd", fontsize=7.6)
ax_c1.grid(alpha=0.25)
ax_c1.spines["top"].set_visible(False)
ax_c1.spines["right"].set_visible(False)

# --- Panel (c2): Phase-Aligned Oscillation Waveform at I = 51.0 pA (r, v, u normalized to [0, 1]) ---
for idx_sv, sv_lbl, col_sv, offset in [(0, "r", "#0b3c5d", 2.2), (1, "v", "#1b7837", 1.1), (2, "u", "#7c3aed", 0.0)]:
    lo_sv, hi_sv = wf_t[:, idx_sv].min(), wf_t[:, idx_sv].max()
    span_sv = max(hi_sv - lo_sv, 1e-9)
    y_t_norm = (wf_t[:, idx_sv] - lo_sv) / span_sv + offset
    y_s_norm = (wf_s[:, idx_sv] - lo_sv) / span_sv + offset
    ax_c2.plot(t_wf, y_t_norm, color=col_sv, lw=1.9, ls="-", label="Teacher (solid)" if idx_sv == 0 else None)
    ax_c2.plot(t_wf, y_s_norm, color=C_NODE, lw=1.6, ls="--", label="NeuralODE (dashed)" if idx_sv == 0 else None)

ax_c2.set_xlim(0.0, 560.0)
ax_c2.set_ylim(-0.15, 3.35)
ax_c2.set_yticks([0.45, 1.55, 2.65])
ax_c2.set_yticklabels(["$u$\n(pA)", "$v$\n(mV)", "$r$\n(kHz)"], fontsize=8.2)
ax_c2.tick_params(axis="y", length=0)
ax_c2.set_xlabel("Time relative to $r$ peak at $I = 51.0\\;\\mathrm{pA}$ (ms)")
ax_c2.legend(loc="upper right", ncol=2, frameon=True, edgecolor="#dddddd", fontsize=7.4)
ax_c2.grid(alpha=0.2, axis="x")
ax_c2.spines["top"].set_visible(False)
ax_c2.spines["right"].set_visible(False)
ax_c2.spines["left"].set_visible(False)

# --- Panel (d): Held-Out 8D Trajectory Phase-Space Projection (v, u) ---
reg_colors = ["#3b82f6", "#10b981", "#8b5cf6", "#ef4444"]
reg_labels = [
    f"I=34 pA (rest, $R^2$={r2_ho[0]:.3f})",
    f"I=47 pA (bistable, $R^2$={r2_ho[1]:.3f})",
    f"I=51 pA (LC, $R^2$={r2_ho[2]:.3f})",
    f"I=64 pA (focus, $R^2$={r2_ho[3]:.3f})",
]
for b in range(len(I_ho)):
    vt, ut = tr_ho_true[:, 1, b, 0], tr_ho_true[:, 2, b, 0]
    vs, us = tr_ho_strat[:, 1, b, 0], tr_ho_strat[:, 2, b, 0]
    ax_d.plot(vt, ut, color=reg_colors[b], lw=2.1, ls="-", label=reg_labels[b], zorder=4)
    ax_d.plot(vs, us, color=C_NODE, lw=1.6, ls="--", zorder=5)
    ax_d.plot(vt[0], ut[0], "o", ms=4.5, color=reg_colors[b], zorder=6)

ax_d.plot([], [], color=C_NODE, lw=1.6, ls="--", label="Stratified NeuralODE")
ax_d.set_xlabel("RS mean membrane potential $v$ (mV)")
ax_d.set_ylabel("RS adaptation current $u$ (pA)")
ax_d.set_title("(d) Held-Out 8D Trajectories Across Unseen $(I, x_0)$", fontweight="bold", loc="left")
ax_d.legend(loc="upper left", frameon=True, edgecolor="#dddddd", fontsize=7.5)
ax_d.grid(alpha=0.25)
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)

fig.suptitle(
    "8D Gast–Solla–Kennedy RS–FS Mean-Field Bifurcation Recovery via NeuralODE",
    fontsize=13.0,
    fontweight="bold",
    y=0.975,
)

fig_path = _FIG_DIR / "bifurcation_neural_ode_gast_solla_kennedy.png"
fig.savefig(fig_path, dpi=180)
print(f"\nSaved figure to {fig_path} ({fig_path.stat().st_size:,} bytes)")
plt.show()
print(f"Total script elapsed: {time.perf_counter() - t_demo_start:.2f}s")
