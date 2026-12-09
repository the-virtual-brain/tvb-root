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
# # Multi-Start Global Basin Search: Coarse SIMD Sweep into Adjoint Refinement
#
# When fitting oscillatory or multistable brain-network models to time-series
# targets, local gradient methods initialized far from the truth can traverse slow
# plateaus or settle into off-frequency phase-slipped local minima.
#
# Combining TVB's coherent **SIMD Parameter Sweep** and **Reverse-Mode Fit** APIs
# solves both global exploration and fast precision convergence:
#
# 1. **Stage 1 — Global Exploration (`nb.sweep`)**: Scan a 2-D Cartesian grid
#    `("model.tau", "coupling_scale")` in parallel across SIMD vector lanes.
# 2. **Stage 2 — Unified Objective Bridge (`FitProblem.score_sweep`)**: Score
#    every sweep row directly under the exact differentiable `FitProblem`
#    objective and convert the `top_k` candidates into unconstrained `z` vectors.
# 3. **Stage 3 — Multi-Start Gradient Polish (`ScipyOptimizer("L-BFGS-B")`)**:
#    Refine those top basins using exact reverse-mode adjoints.
#
# **What you'll learn**
#
# - How coherent aliases (`"model.tau"`, `"coupling_scale"`) bridge `nb.sweep`
#   and `FitProblem`
# - How to build a Cartesian sweep grid (`grid=True`) over multiple parameters
# - How `FitProblem.score_sweep(..., top_k=3)` and `z_from_sweep` initialize
#   gradient optimization automatically
#
# **Setup**: 3-node coupled `Generic2dOscillator` (`DT = 0.5 ms`, `120` steps =
# `60 ms`), recovering `(TRUE_TAU = 1.40 ms, TRUE_SCALE = 0.90)` via an `8 x 6 = 48`
# point coarse SIMD grid before multi-start L-BFGS-B refinement.

# %% [markdown]
# ## 1. Imports and coupled oscillator network definition
#
# We import `nb` (high-level SIMD sweeps), `FitParameter`, `FitProblem`,
# `ScipyOptimizer`, and `available_fit_params`. Note how `Generic2dOscillator`
# emits state variable `0` ($V$), modulated globally by time constant `tau`
# (`model.tau`) and inter-regional linear coupling strength (`coupling_scale`).

# %%
import pathlib
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    ScipyOptimizer,
    TrajectoryTarget,
    available_fit_params,
)
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
)

# %% [markdown]
# Next we set the simulation constants (`DT = 0.5 ms`, `N_STEPS = 120`), asymmetric
# `3 x 3` connectivity weights, homogeneous `2.0 mm` tracts (`cv = 4.0 mm/ms`),
# and heterogeneous initial states `X0` with shape `(n_svar=2, n_nodes=3, n_modes=1)`.

# %%
_FIG_DIR = (pathlib.Path(__file__).resolve().parent / "figures") if "__file__" in globals() else pathlib.Path("figures")
_FIG_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.5
N_NODES = 3
N_STEPS = 120  # 60 ms multi-cycle oscillatory trajectory
X0 = np.array(
    [[[0.6, -0.4, 0.2]], [[0.0, 0.3, -0.2]]], dtype=np.float32
)

WEIGHTS = np.array(
    [[0.0, 0.45, 0.20], [0.40, 0.0, 0.35], [0.25, 0.30, 0.0]], dtype=np.float64
)


# %% [markdown]
# Now define `build_osc_net(tau, coupling_scale)` constructing a 3-node
# `Generic2dOscillator` subnetwork in a sustained oscillatory regime (`a=0.40, b=-3.0, d=0.08`)
# coupled via `Linear(a=coupling_scale)` along sparse tracts with `2.0 mm` lengths (`cv = 4.0 mm/ms`).


# %%
def build_osc_net(tau: float, coupling_scale: float):
    """Build a 3-node oscillatory Generic2dOscillator Mosaic NetworkSet."""
    m = models.Generic2dOscillator(
        tau=np.array([float(tau)]),
        a=np.array([0.40]),
        b=np.array([-3.0]),
        c=np.array([0.0]),
        d=np.array([0.08]),
        I=np.array([0.0]),
    )
    m.configure()
    w_csr = sp.csr_matrix(WEIGHTS)
    l_csr = sp.csr_matrix(
        (np.full(w_csr.nnz, 2.0, dtype=np.float64), w_csr.indices, w_csr.indptr),
        shape=w_csr.shape,
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=4.0,
        dt=DT,
        cfun=mosaic_coupling.Linear(a=np.array([float(coupling_scale)])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="osc",
        model=m,
        scheme=integrators.HeunDeterministic(dt=DT),
        nnodes=N_NODES,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()

# %% [markdown]
# ## 2. Target synthesis and shared parameter inspection
#
# We generate ground-truth traces at `(TRUE_TAU = 1.40, TRUE_SCALE = 0.90)` and
# verify that `"coupling_scale"` and `"model.tau"` are mutually understood by
# both `available_fit_params` and `nb.available_sweep_params`.

# %%
TRUE_TAU = 1.40
TRUE_SCALE = 0.90

net_true = build_osc_net(TRUE_TAU, TRUE_SCALE)
prob_ref = FitProblem(
    net_true,
    targets=[TrajectoryTarget(np.zeros((N_STEPS, 1, N_NODES, 1)))],
    params=[FitParameter("model.tau")],
    monitors=[monitors.Raw()],
    n_steps=N_STEPS,
    initial_states=[X0],
)
t_ax, y_target = prob_ref.predict()[0]

print("Target trace shape (T, VOI, N, M):", y_target.shape)
print("Shared sweep coupling aliases:", nb.available_sweep_params(net_true)["coupling"])
print(available_fit_params(net_true, monitors=[monitors.Raw()]))

# %% [markdown]
# ## 3. Stage 1 — Coarse 2-D Cartesian SIMD sweep (`grid=True`)
#
# Passing `grid=True` to `nb.sweep` expands our `8`-point `tau_grid` and
# `6`-point `scale_grid` into all `48` parameter combinations (`8 x 6`) and
# simulates them concurrently in compiled C++ SIMD lanes. Notice `n_steps=N_STEPS`
# matches `FitProblem`'s exact duration argument.

# %%
tau_grid = np.linspace(0.85, 2.95, 8, dtype=np.float32)
scale_grid = np.linspace(0.15, 1.65, 6, dtype=np.float32)

sw_2d = nb.sweep(
    build_osc_net(2.4, 0.3),
    n_steps=N_STEPS,
    grid=True,
    monitor="raw",
    initial_states=[X0],
    **{"model.tau": tau_grid, "coupling_scale": scale_grid},
)
print(f"Evaluated {sw_2d.sweep_values.shape[0]} grid pairs in {sw_2d.elapsed:.3f}s")
print("sweep_values shape:", sw_2d.sweep_values.shape, "| param_keys:", sw_2d.param_keys)

# %% [markdown]
# ## 4. Stage 2 — Scoring sweep candidates on `FitProblem`
#
# Next we construct `prob` initialized far from the truth `(tau=2.85, scale=0.20)`
# with constrained bounds. Calling `prob.score_sweep(sw_2d, top_k=3)` evaluates the
# exact `TrajectoryTarget` loss for all `48` swept trajectories, ranks them, and
# transforms the top-3 rows into unconstrained optimization vectors `scored["top_z"]`.

# %%
prob = FitProblem(
    build_osc_net(2.85, 0.20),
    targets=[TrajectoryTarget(y_target, loss="mse", weight=100.0)],
    params=[
        FitParameter("model.tau", bounds=(0.70, 3.2)),
        FitParameter("coupling_scale", bounds=(0.05, 2.0)),
    ],
    monitors=[monitors.Raw()],
    n_steps=N_STEPS,
    initial_states=[X0],
)

scored = prob.score_sweep(sw_2d, top_k=3)
print("Top-3 ranked grid candidates:")
for rank_i, row_idx in enumerate(scored["ranking"][:3]):
    tau_r, sc_r = sw_2d.sweep_values[row_idx]
    print(f"  #{rank_i + 1}: row={int(row_idx):2d} | tau={tau_r:.2f}, coupling_scale={sc_r:.2f} | loss={scored['losses'][row_idx]:.4f}")

# %% [markdown]
# ## 5. Stage 3 — Multi-start adjoint refinement (`L-BFGS-B`)
#
# Let's run `ScipyOptimizer("L-BFGS-B")` both from the far unguided guess
# `(tau=2.85, scale=0.20)` and from each of the `top_z` sweep basins (recording the
# trajectory of seed `#0` via `callback=`). Starting from `scored["best_z"]`
# avoids the false local minimum reached by the unguided run and finds the exact global optimum.

# %%
y_init = prob.predict(prob.initial_z())[0][1]
loss_init = prob.evaluate(prob.initial_z(), compute_grad=False).loss
res_bad = ScipyOptimizer("L-BFGS-B", maxiter=30).run(prob, z0=prob.initial_z())

y_sweep_best = prob.predict(scored["best_z"])[0][1]
best_path = []


def _track(step_i: int, loss_v: float, z_v: np.ndarray) -> None:
    d = prob.params_dict(z_v)
    best_path.append((float(d["model.tau"][0]), float(d["coupling_scale"][0])))

# %% [markdown]
# Running `ScipyOptimizer("L-BFGS-B")` across each of the `top_k = 3` sweep seeds
# and choosing the lowest converged objective guarantees we land in the exact global
# minimum while recording the refinement path for plotting.

# %%
multi_results = []
for k, zk in enumerate(scored["top_z"]):
    cb = _track if k == 0 else None
    if k == 0:
        d0 = prob.params_dict(zk)
        best_path.append((float(d0["model.tau"][0]), float(d0["coupling_scale"][0])))
    multi_results.append(ScipyOptimizer("L-BFGS-B", maxiter=30).run(prob, z0=zk, callback=cb))

res_best = min(multi_results, key=lambda r: r.loss)
fit_tau = float(res_best.params["model.tau"][0])
fit_scale = float(res_best.params["coupling_scale"][0])
print(
    f"Far initial guess -> loss={loss_init:.2f}, final naive loss={res_bad.loss:.2e}\n"
    f"Sweep seed #0     -> loss={scored['best_loss']:.3f}, Top-3 final loss={res_best.loss:.3e} "
    f"(tau={fit_tau:.4f}, scale={fit_scale:.4f}) in {res_best.elapsed:.3f}s"
)
assert abs(fit_tau - TRUE_TAU) < 0.04 and abs(fit_scale - TRUE_SCALE) < 0.04
assert res_best.loss < res_bad.loss * 0.01

# %% [markdown]
# ## 6. Loss surface heatmap & three-stage trajectory progression
#
# Left: `log10` loss contour across the 2-D SIMD sweep showing the far initial
# guess (square), the top-3 warm-start triangles, the short L-BFGS-B refinement path,
# and the planted star. Right: comparison of the far guess, best coarse grid point,
# and final refined trajectory on ROI `0`, saved to `figures/fit_sweep_warmstart_multistart.png`.

# %%
loss_grid = scored["losses"].reshape(len(tau_grid), len(scale_grid))
top_rows = scored["ranking"][:3]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
im = ax1.contourf(
    scale_grid,
    tau_grid,
    np.log10(np.maximum(loss_grid, 1e-6)),
    levels=18,
    cmap="viridis",
)
fig.colorbar(im, ax=ax1, label="log10(Sweep Loss)")
ax1.scatter(
    sw_2d.sweep_values[top_rows, 1],
    sw_2d.sweep_values[top_rows, 0],
    c="#ff7f0e",
    s=90,
    marker="^",
    edgecolor="black",
    zorder=4,
    label="Top-3 sweep seeds",
)

path_arr = np.asarray(best_path)
ax1.plot(path_arr[:, 1], path_arr[:, 0], "-o", ms=4, color="#d62728", lw=1.8, zorder=5, label="Refinement path")
ax1.scatter([TRUE_SCALE], [TRUE_TAU], c="#2ca02c", s=140, marker="*", edgecolor="black", zorder=6, label="True optimum")
ax1.scatter([0.20], [2.85], c="white", s=70, marker="s", edgecolor="black", zorder=6, label="Far initial guess")
ax1.set_xlabel("coupling_scale")
ax1.set_ylabel("model.tau (ms)")
ax1.set_title("2-D Sweep Heatmap + Multi-Start Basin Refinement")
ax1.legend(loc="upper right", fontsize=8)

y_best = res_best.outputs[0][1]
ax2.plot(t_ax, y_target[:, 0, 0, 0], "k-", lw=2.2, label="Target (ROI 0)")
ax2.plot(t_ax, y_init[:, 0, 0, 0], ":", color="#7f7f7f", lw=1.8, label=f"Far initial (loss={loss_init:.1f})")
ax2.plot(t_ax, y_sweep_best[:, 0, 0, 0], "-.", color="#ff7f0e", lw=1.8, label=f"Sweep best (loss={scored['best_loss']:.2f})")
ax2.plot(t_ax, y_best[:, 0, 0, 0], "--", color="#d62728", lw=2.0, label=f"Refined adjoint (loss={res_best.loss:.1e})")
ax2.set_xlabel("Time (ms)")
ax2.set_ylabel("V(t)")
ax2.set_title("From Coarse Grid Seed to Exact Trajectory")
ax2.legend(fontsize=8.5)
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(_FIG_DIR / "fit_sweep_warmstart_multistart.png", dpi=150)
plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Unified workflow**: You do not need custom glue code between `nb.sweep` and
#   `FitProblem` — shared parameter names (`"model.tau"`, `"coupling_scale"`,
#   `"cv"`) let `score_sweep` and `z_from_sweep` bridge both directly.
# - **Why top-`k` > 1**: On strongly multistable or delayed oscillatory networks,
#   `top_k=3`–`5` hedges against near-degenerate basins at negligible extra cost.
# - **Feature-based grid scoring**: `score_sweep` also evaluates any smooth
#   `FeatureTarget` (`"fc_fisher_z"`, `"welch_psd"`, `"var"`) on sweep traces.
