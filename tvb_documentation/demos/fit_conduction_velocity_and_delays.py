# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # Fitting Conduction Velocity (`cv`) and Axonal Delays via Cubic Hermite Interpolation
#
# Axonal conduction delays $\tau_{ij} = L_{ij} / v$ govern phase coordination
# across structural connectomes, yet differentiating through delays requires
# smooth temporal interpolation:
#
# - **Fast Sweep Mode (Nearest-Step Lookup)**: Vectorized parameter sweeps sample
#   history buffers at integer step offsets $\lfloor L_{ij} / (v \, \Delta t) \rceil$.
#   Because rounding is piecewise constant, the objective forms a staircase whose
#   derivative with respect to $v$ vanishes almost everywhere.
# - **Differentiable Delay Mode (Cubic Hermite Interpolation)**: Whenever a delay
#   parameter (`"cv"`, `"conduction_speed"`, `"<proj>.cv"`, or `"<proj>.lengths"`)
#   appears in `FitParameter`, `FitProblem` uses a $C^1$-smooth 4-tap Catmull-Rom
#   cubic Hermite history interpolator and pre-sizes the delay horizon for the
#   slowest allowed speed (`cv_min`).
#
# **What you'll learn**
#
# - Why discrete `sweep(..., cv=...)` creates a piecewise-flat loss staircase vs.
#   Cubic Hermite interpolation
# - How to inspect delay parameter aliases with `available_fit_params`
# - How `FitProblem.score_sweep(...)` directly scores a discrete parameter sweep
# - How `ScipyOptimizer("L-BFGS-B")` recovers exact `cv` using Cubic Hermite
#   delay adjoints
#
# **Setup**: 3-node delayed `ReducedWongWang` network (`DT = 0.5 ms`, `44` steps =
# `22 ms`, heterogeneous tract lengths `4.0–7.0 mm`), recovering `TRUE_CV = 2.6 mm/ms`
# from an initial guess of `1.2 mm/ms`.

# %% [markdown]
# ## 1. Imports and delayed connectome geometry
#
# We import Mosaic network primitives, `sweep` from `tvb.simulator.backend`, and
# `tvb.simulator.fit`. Because `DT = 0.5 ms` and `LENGTHS` spans `4.0` to `7.0 mm`,
# changing conduction velocity `cv` (`1 mm/ms = 1 m/s`) from `4.5` down to `0.9`
# increases discrete delay steps from $\approx 2$–$3$ steps up to $\approx 9$–$16$ steps.

# %%
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend import sweep
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    ScipyOptimizer,
    TrajectoryTarget,
    available_fit_params,
    simulate,
)
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra

# %% [markdown]
# Let's define the network constants and initial state `X0` (diverse initial
# synaptic activations across the 3 regions so inter-node delayed waveforms carry
# rich timing information).

# %%
DT = 0.5
N_NODES = 3
N_STEPS = 44
LENGTHS = np.array(
    [[0.0, 4.0, 7.0], [4.0, 0.0, 5.5], [7.0, 5.5, 0.0]], dtype=np.float64
)
WEIGHTS = np.array(
    [[0.0, 0.45, 0.25], [0.35, 0.0, 0.40], [0.20, 0.30, 0.0]], dtype=np.float64
)
X0 = np.array([[[0.10], [0.55], [0.22]]], dtype=np.float32)

print("Tract lengths (mm) nonzeros:", LENGTHS[LENGTHS > 0])
print("Implied delay steps at cv=2.6:", np.round(LENGTHS[LENGTHS > 0] / (2.6 * DT), 2))

# %% [markdown]
# ## 2. Network builder and parameter discovery
#
# `build_delay_net(cv)` constructs a single-subnetwork Mosaic model with sparse
# weights, matching sparse tract lengths, and a `HeunDeterministic` integrator.
# Notice how `available_fit_params` discovers both `"ctx.intra.cv"` and the
# single-projection aliases `"cv"` and `"conduction_speed"`.

# %%
def build_delay_net(cv: float):
    """Build a 3-node delayed ReducedWongWang NetworkSet with given speed *cv*."""
    m = models.ReducedWongWang(
        I_o=np.array([0.38]),
        tau_s=np.array([15.0]),
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=DT),
        nnodes=N_NODES,
    )
    sn.projections = [
        intra(
            sn,
            "S",
            "S",
            weights=WEIGHTS,
            lengths=LENGTHS,
            cv=float(cv),
            coupling=Linear(a=np.array([2.2])),
        )
    ]
    return NetworkSet(subnets=[sn]).configure()


print(available_fit_params(build_delay_net(2.6), monitors=[monitors.Raw()]))

# %% [markdown]
# ## 3. Ground-truth waveform vs. slow-delay initial guess
#
# Let's simulate the target recording at `TRUE_CV = 2.6` using
# `simulate(..., cubic_delays=True)` and compare it against our starting guess
# `cv = 1.2` (`monitors.Raw()`, tensor shape `(44, 1, 3, 1)`). Plotting node 0
# directly illustrates how slower conduction shifts the arrival of recurrent
# cortical excitation.

# %%
TRUE_CV = 2.6
t_ax, y_target = simulate(
    build_delay_net(TRUE_CV),
    monitors=[monitors.Raw()],
    n_steps=N_STEPS,
    initial_states=[X0],
    cubic_delays=True,
)[0]

prob_smooth = FitProblem(
    build_delay_net(1.2),
    targets=[TrajectoryTarget(y_target, loss="mse", weight=1e4)],
    params=[FitParameter("cv", bounds=(0.6, 6.0))],
    monitors=[monitors.Raw()],
    n_steps=N_STEPS,
    initial_states=[X0],
)
_, y_init = prob_smooth.predict()[0]

fig_wave, ax_wave = plt.subplots(figsize=(8.5, 2.8))
ax_wave.plot(t_ax, y_target[:, 0, 0, 0], "k-", lw=2.0, label=f"Target (cv={TRUE_CV})")
ax_wave.plot(t_ax, y_init[:, 0, 0, 0], "--", color="#d62728", lw=1.8, label="Initial guess (cv=1.2)")
ax_wave.set_xlabel("Time (ms)")
ax_wave.set_ylabel("Region 0 gating S(t)")
ax_wave.set_title("Conduction Velocity Shifts Recurrent Delayed Excitation")
ax_wave.legend()
ax_wave.grid(alpha=0.3)
fig_wave.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Verifying smooth reverse-mode gradients
#
# Let's check the initial loss and reverse-mode gradient at `cv = 1.20`. Because
# `FitProblem` inferred `cv_min = 0.6` from `bounds=(0.6, 6.0)` and enabled
# Cubic Hermite delay interpolation, the gradient $\partial \mathcal{L} / \partial z$
# is strictly non-zero and guides the optimizer cleanly toward `2.6`.

# %%
z0_cv = prob_smooth.initial_z()
ev0 = prob_smooth.evaluate(z0_cv, compute_grad=True)
print(f"Initial cv=1.20 | loss={ev0.loss:.4f} | dL/dz={ev0.grad_z[0]:.4f}")
assert np.abs(ev0.grad_z[0]) > 1e-3

# %% [markdown]
# ## 5. Comparing the nearest-step sweep staircase against Cubic Hermite interpolation
#
# Next we evaluate a 45-point grid across `cv in [0.9, 4.5]` using
# `tvb.simulator.backend.sweep` (fast integer-step delay lookup), and score every
# row via `prob_smooth.score_sweep(sw_near)` for a direct MSE comparison.

# %%
cv_grid = np.linspace(0.9, 4.5, 45).astype(np.float32)

sw_near = sweep(
    build_delay_net(TRUE_CV),
    n_steps=N_STEPS,
    monitor="raw",
    initial_states=[X0],
    cv=cv_grid,
)
near_scores = prob_smooth.score_sweep(sw_near)
near_mse = near_scores["losses"] / 1e4
print(
    f"Nearest-step sweep ({cv_grid.size} pts in {sw_near.elapsed:.3f}s) -> "
    f"best grid cv={float(cv_grid[near_scores['best_index']]):.2f} m/s"
)

# %% [markdown]
# For comparison, we evaluate the Cubic Hermite MSE across the same 45 grid
# points via `prob_smooth.evaluate({"cv": ...}, compute_grad=False)`.

# %%
smooth_mse = [
    prob_smooth.evaluate({"cv": float(cv_val)}, compute_grad=False).loss / 1e4
    for cv_val in cv_grid
]
print(
    f"Sample Cubic Hermite MSE at cv={float(cv_grid[0]):.2f}, {float(cv_grid[21]):.2f}, {float(cv_grid[-1]):.2f}:",
    np.round([smooth_mse[0], smooth_mse[21], smooth_mse[-1]], 7),
)

# %% [markdown]
# ## 6. Exact conduction velocity recovery with `ScipyOptimizer("L-BFGS-B")`
#
# Now we optimize from `cv = 1.20` using `L-BFGS-B` and record the velocity
# at each optimizer iterate using `callback=`. Even with `maxiter=35`, L-BFGS-B
# reaches machine precision (`loss ~ 1e-13`) in just a few iterations.

# %%
hist_cv = [float(prob_smooth.params_dict(z0_cv)["cv"][0])]


def _record_cv(step_i: int, loss_val: float, z_vec: np.ndarray) -> None:
    """Append current physical conduction velocity on every L-BFGS-B step."""
    hist_cv.append(float(prob_smooth.params_dict(z_vec)["cv"][0]))


res_cv = ScipyOptimizer("L-BFGS-B", maxiter=35).run(
    prob_smooth, z0=z0_cv, callback=_record_cv
)
cv_fit = float(res_cv.params["cv"][0])
print(
    f"Initial cv=1.20 -> Recovered cv={cv_fit:.4f} (true {TRUE_CV:.4f}), "
    f"final loss={res_cv.loss:.3e} in {res_cv.elapsed:.3f}s"
)
assert abs(cv_fit - TRUE_CV) < 0.08

# %% [markdown]
# ## 7. Staircase vs. smooth landscape and convergence trace
#
# Left: nearest-step sweeps exhibit discontinuous jumps whenever
# $\lfloor L / (v \, \Delta t) \rceil$ crosses a half-step boundary, whereas
# Cubic Hermite delay interpolation produces a smooth convex bowl around
# `cv = 2.6`. Right: monotone L-BFGS-B convergence from `1.20 -> 2.600`.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax1.plot(cv_grid, near_mse, "k-", lw=1.5, label="Nearest-step sweep (staircase)")
ax1.plot(cv_grid, smooth_mse, color="#1f77b4", lw=2, label="Cubic Hermite ($C^1$ smooth)")
ax1.axvline(TRUE_CV, color="#2ca02c", ls="--", lw=1.5, label=f"True cv = {TRUE_CV}")
ax1.set_xlabel("Conduction velocity cv (m/s)")
ax1.set_ylabel("Trajectory MSE")
ax1.set_title("Nearest-Step vs. Cubic Hermite Loss Landscape")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(hist_cv, "-o", ms=4, color="#d62728", label="L-BFGS-B iterates")
ax2.axhline(TRUE_CV, color="#2ca02c", ls="--", lw=1.5, label=f"True cv = {TRUE_CV}")
ax2.set_xlabel("L-BFGS-B iteration")
ax2.set_ylabel("Conduction velocity cv (m/s)")
ax2.set_title(f"Gradient Recovery: 1.20 -> {cv_fit:.3f} m/s")
ax2.legend()
ax2.grid(alpha=0.3)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Bounds matter for delays**: Setting `bounds=(cv_min, cv_max)` tells
#   `FitProblem` how deep the delay ring buffer must be; lowering `cv`
#   below `cv_min` without `bounds` / `cv_min` can truncate delayed taps.
# - **Complementary workflows**: Use `sweep` + `score_sweep` to identify a broad
#   basin over arbitrary non-smooth landscapes, then hand off `best_z` to `FitProblem`
#   with smooth Cubic Hermite delay gradients (demonstrated in
#   `fit_sweep_warmstart_multistart.ipynb`).
