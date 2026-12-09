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
# # Sparse Effective Connectivity Deviations with Regularized Horseshoe Prior
#
# Anatomical structural connectivity $W_0$ derived from diffusion MRI misses
# directed asymmetries and condition-specific synaptic plasticity $\Delta W$. When
# estimating effective connectivity deviations $W = W_0 + \Delta W$ from finite,
# noisy neural recordings, unconstrained least squares or isotropic Gaussian ($L_2$)
# regularization spreads spurious non-zero weights across every edge.
#
# In Bayesian statistics, the **Regularized Horseshoe prior**
# (Piironen & Vehtari, 2017) resolves this cleanly by combining:
#
# - a small global scale $\tau \sim C^+(0, s_0)$ that shrinks noise fluctuations to zero,
# - heavy-tailed per-edge local scales $\lambda_e \sim C^+(0, 1)$ that let genuine
#   large deviations escape shrinkage, and
# - a finite slab scale $c$ that keeps extreme active weights bounded.
#
# **What you'll learn**
#
# - How `FitParameter("<proj>.weights", weight_mode="additive")` parameterizes
#   sparse CSR connectivity perturbations $\Delta W$
# - How to inspect CSR edge ordering before fitting so indices map clearly to brain
#   pathways
# - How `RegularizedHorseshoePrior(..., mode="joint")` compares quantitatively against
#   `GaussianPrior` ($L_2$) on null-edge leakage and true-edge amplitude recovery
#
# **Setup**: 4-region `ReducedWongWang` network (`DT = 0.5 ms`, `90` steps =
# `45 ms`) with `10` directed CSR weights where only two focal edges carry true
# plasticity (`+0.55` and `-0.35`).

# %% [markdown]
# ## 1. Imports and structural connectome setup
#
# We import Mosaic network building blocks alongside `GaussianPrior` and
# `RegularizedHorseshoePrior` from `tvb.simulator.fit`. Both priors execute
# natively in compiled C++ (`_cpp.fit`).

# %%
import pathlib
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.simulator import integrators, models, monitors
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    GaussianPrior,
    RegularizedHorseshoePrior,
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
# Next we define the baseline symmetric connectome `W0`, convert its non-zeros to
# CSR edge order (`N_EDGES = 10`), and plant sparse effective deviations `DELTA_TRUE`
# only at CSR edge `1` (`+0.55`) and edge `7` (`-0.35`). Printing the CSR table
# makes it easy to trace which `(target, source)` pathway each bar represents.

# %%
np.random.seed(11)
_FIG_DIR = (pathlib.Path(__file__).resolve().parent / "figures") if "__file__" in globals() else pathlib.Path("figures")
_FIG_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.5
N_STEPS = 90
W0 = np.array([
    [0.00, 0.30, 0.20, 0.00],
    [0.25, 0.00, 0.35, 0.15],
    [0.20, 0.30, 0.00, 0.25],
    [0.00, 0.15, 0.25, 0.00],
], dtype=np.float64)

nz_idx = np.where(W0 > 0)
N_EDGES = int(len(nz_idx[0]))
DELTA_TRUE = np.zeros(N_EDGES, dtype=np.float64)
DELTA_TRUE[1] = 0.55
DELTA_TRUE[7] = -0.35

W_TRUE = W0.copy()
W_TRUE[nz_idx] = W0[nz_idx] + DELTA_TRUE
X0 = np.array([[[0.55], [0.12], [0.18], [0.62]]], dtype=np.float32)

for e_i, (tgt, src) in enumerate(zip(*nz_idx)):
    print(f"Edge {e_i:2d}: region {src} -> {tgt} | W0={W0[tgt, src]:.2f} | dW_true={DELTA_TRUE[e_i]:+.2f}")

# %% [markdown]
# ## 2. Mosaic network builder
#
# Our helper builds a `ReducedWongWang` cortical subnetwork with `I_o = 0.33`,
# `tau_s = 12.0 ms`, `Linear(a=2.4)` coupling, and fixed `2.0 mm` axonal tracts
# (`cv = 2.0 mm/ms`, 2-step conduction delays).

# %%
def make_net(w_mat: np.ndarray):
    """Build a 4-node delayed ReducedWongWang Mosaic NetworkSet from dense matrix *w_mat*."""
    m = models.ReducedWongWang(
        I_o=np.array([0.33]),
        tau_s=np.array([12.0]),
    )
    m.configure()

    w_csr = sp.csr_matrix(w_mat)
    l_csr = sp.csr_matrix(
        (np.full(w_csr.nnz, 2.0), w_csr.indices, w_csr.indptr), shape=w_csr.shape
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=2.0,
        dt=DT,
        cfun=mosaic_coupling.Linear(a=np.array([2.4])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=DT),
        nnodes=4,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


print(available_fit_params(make_net(W0), monitors=[monitors.Raw()]))

# %% [markdown]
# ## 3. Synthesizing noisy observation data
#
# We simulate the planted connectome `W_TRUE` over `90` steps (`45 ms`, `monitors.Raw()`)
# and corrupt the output with Gaussian observation noise (`sigma = 4e-4`). That
# noise mimics measurement variance that typically causes unregularized edge fits
# to hallucinate false-positive connections.

# %%
p_ref = FitProblem(
    make_net(W_TRUE),
    targets=[TrajectoryTarget(np.zeros((N_STEPS, 1, 4, 1)))],
    params=[FitParameter("ctx.intra.weights", weight_mode="additive")],
    monitors=[monitors.Raw()],
    n_steps=N_STEPS,
    initial_states=[X0],
)
t_ax, y_clean = p_ref.predict(p_ref.initial_z())[0]
rng = np.random.default_rng(19)
y_obs = (y_clean + rng.normal(0.0, 4e-4, size=y_clean.shape)).astype(np.float32)

print("Observation tensor shape (T, VOI, N, M):", y_obs.shape)
print("Observation noise std:", float(np.std(y_obs - y_clean)))

# %% [markdown]
# Inspecting the planted deviation matrix `W_TRUE - W0` alongside the noisy synthetic
# time series before optimization confirms the exact ground-truth signal that the
# dense $L_2$ and sparse Regularized Horseshoe MAP estimators must disentangle.

# %%
fig_in, (ax_w, ax_ts) = plt.subplots(1, 2, figsize=(10.0, 3.3))
im = ax_w.imshow(W_TRUE - W0, vmin=-0.6, vmax=0.6, cmap="RdBu_r")
ax_w.set_title("Planted Sparse Deviation $\\Delta W_{true}$")
ax_w.set_xlabel("Source region")
ax_w.set_ylabel("Target region")
fig_in.colorbar(im, ax=ax_w, fraction=0.046)

for r_idx in range(4):
    ax_ts.plot(t_ax, y_obs[:, 0, r_idx, 0], lw=1.4, label=f"Region {r_idx}")
ax_ts.set_xlabel("Time (ms)")
ax_ts.set_ylabel("Noisy S(t)")
ax_ts.set_title("Synthetic Noisy Trajectories")
ax_ts.legend(fontsize=8)
ax_ts.grid(alpha=0.3)
fig_in.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Dense baseline: `GaussianPrior` ($L_2$ weight shrinkage)
#
# We initialize the fit at the unperturbed anatomy `W0` using
# `FitParameter("ctx.intra.weights", weight_mode="additive")` so the `10`
# optimization coordinates represent $\Delta W = W - W_0$ directly, and attach a
# weak `GaussianPrior` centered at `0`.

# %%
prob_l2 = FitProblem(
    make_net(W0),
    targets=[TrajectoryTarget(y_obs, loss="mse", weight=5e4)],
    params=[FitParameter("ctx.intra.weights", weight_mode="additive")],
    priors=[GaussianPrior("ctx.intra.weights", mean=0.0, std=1.0, weight=2e-3)],
    monitors=[monitors.Raw()],
    n_steps=N_STEPS,
    initial_states=[X0],
)
res_l2 = ScipyOptimizer("L-BFGS-B", maxiter=120).run(prob_l2)
dw_l2 = res_l2.params["ctx.intra.weights"]

off_mask = np.ones(N_EDGES, dtype=bool)
off_mask[[1, 7]] = False
print(f"L2 fit loss={res_l2.loss:.4f} | active [1, 7]={np.round(dw_l2[[1, 7]], 4)}")
print(f"L2 max |null delta| leakage: {float(np.max(np.abs(dw_l2[off_mask]))):.4f}")

# %% [markdown]
# ## 5. Sparse recovery: `RegularizedHorseshoePrior` (`mode="joint"`)
#
# Now we replace `GaussianPrior` with `RegularizedHorseshoePrior`. In `"joint"`
# mode, `FitProblem` automatically augments the unconstrained vector `z` with
# hierarchical log-scale auxiliary variables (`tau`, `lambda_e`, `c`) and fits the
# joint MAP solution cleanly:
#
# | Hyperparameter | Value | Role |
# |---|---|---|
# | `scale_0` | `0.02` | Global shrinkage scale favoring sparse $\Delta W$ |
# | `slab_df` | `4.0` | Inverse-Gamma degrees of freedom for slab regularization |
# | `slab_scale` | `1.5` | Upper bound scale preventing runaway active weights |
# | `weight` | `8e-3` | Prior weight relative to scaled `mse` data term |

# %%
prob_hs = FitProblem(
    make_net(W0),
    targets=[TrajectoryTarget(y_obs, loss="mse", weight=5e4)],
    params=[FitParameter("ctx.intra.weights", weight_mode="additive")],
    priors=[
        RegularizedHorseshoePrior(
            "ctx.intra.weights",
            mode="joint",
            scale_0=0.02,
            slab_df=4.0,
            slab_scale=1.5,
            weight=8e-3,
        )
    ],
    monitors=[monitors.Raw()],
    n_steps=N_STEPS,
    initial_states=[X0],
)
print(f"Parameter dim: L2={prob_l2.dim} (edges) vs Horseshoe joint={prob_hs.dim} (edges + aux scales)")

# %% [markdown]
# Solving the joint Regularized Horseshoe MAP objective with `L-BFGS-B` checks both
# recovery of the focal active weights (`[1, 7]`) and clean zeroing of the remaining
# `8` untouched edges (`off_mask`) compared to the `GaussianPrior` baseline.

# %%
res_hs = ScipyOptimizer("L-BFGS-B", maxiter=180).run(prob_hs)
dw_hs = res_hs.params["ctx.intra.weights"]

print("True active deltas [1, 7] :", DELTA_TRUE[[1, 7]])
print("Horseshoe active  [1, 7]  :", np.round(dw_hs[[1, 7]], 4))
print(f"Horseshoe max |null delta|: {float(np.max(np.abs(dw_hs[off_mask]))):.3e}")
print(f"L2 max |null delta|       : {float(np.max(np.abs(dw_l2[off_mask]))):.4f}")
assert dw_hs[1] > 0.30 and dw_hs[7] < -0.15
assert np.max(np.abs(dw_hs[off_mask])) < 0.08

# %% [markdown]
# ## 6. Comparing $L_2$ vs. Horseshoe shrinkage across all CSR edges
#
# Notice how `GaussianPrior` spreads false non-zero deviations across inactive
# edges, whereas `RegularizedHorseshoePrior` drives every null edge to near zero
# while recovering focal active edges `1` and `7` accurately.

# %%
edges = np.arange(N_EDGES)
width = 0.27
fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.bar(edges - width, DELTA_TRUE, width, label="Planted truth $\\Delta W$", color="#2ca02c", alpha=0.85)
ax.bar(edges, dw_l2, width, label="Gaussian $L_2$ prior", color="#7f7f7f", alpha=0.8)
ax.bar(edges + width, dw_hs, width, label="Regularized Horseshoe MAP", color="#1f77b4", alpha=0.9)
ax.axhline(0.0, color="k", lw=0.8)
ax.set_xticks(edges)
ax.set_xlabel("Sparse CSR edge index")
ax.set_ylabel("Recovered deviation $\\Delta W_e$")
ax.set_title("Effective Connectivity Recovery Under Sparse Regularized Horseshoe Shrinkage")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(_FIG_DIR / "fit_effective_connectivity_horseshoe.png", dpi=150)
plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Sparsity parameterization**: `weight_mode="additive"` keeps zero-entries in
#   the CSR pattern locked at zero while inferring directed asymmetry on existing
#   tracts; `weight_mode="multiplicative"` instead fits positive rescalings
#   $W_0 \exp(\delta)$ where signs must remain fixed.
# - **`mode="joint"` vs. `mode="collapsed"`**: `RegularizedHorseshoePrior`
#   supports both hierarchical auxiliary MAP optimization (`mode="joint"`) and
#   closed-form marginalized local shrinkage (`mode="collapsed"`).
# - **Combining priors**: Add `GraphLaplacianPrior` on regional parameters when
#   cortical gradients are expected to vary smoothly over structural neighborhoods
#   (see `fit_classic_evoked_and_heterogeneity.ipynb` for heterogeneous parameters).
