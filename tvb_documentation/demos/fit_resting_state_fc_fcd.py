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
# # Fitting Resting-State Functional Connectivity, FCD, and Power Spectra via Gradients
#
# Resting-state brain recordings are stochastic: comparing raw simulated traces
# sample-by-sample against empirical recordings fails because independent noise
# realizations drift out of phase. Instead, we fit **summary statistics** that
# characterize stationary spatial correlation, spectral content, and slow temporal
# switches between brain states.
#
# Here we build a complete **two-phase fitting workflow** in pure
# `tvb.simulator.fit` (with zero JAX dependency):
#
# - **Phase 0 (`LinearizedMoments`)**: Solve for the network fixed point via
#   C++ forward-mode Jacobians (`eval_model_jacobian` in `float64`) and fit the
#   continuous Lyapunov functional connectivity (FC) analytically in milliseconds.
# - **Phase 1 (Reverse-Mode Nonlinear Simulation)**: Refine global coupling `a`
#   and external input current `I_o` through exact `TemporalAverage` adjoints
#   (`AdjointRunner`) jointly matching Fisher-$z$ FC, Welch log-PSD (`0–25 Hz`),
#   sliding-window FCD Wasserstein distance ($W_2$), and regional variance (`"var"`).
#
# **What you'll learn**
#
# - How to build a stochastic 6-node `ReducedWongWang` Mosaic network
# - How to inspect discoverable parameters with `available_sweep_params` and
#   `available_fit_params`
# - Why smooth differentiable `FeatureTarget` statistics replace discontinuous
#   VBI summary metrics during gradient optimization
# - How to combine Phase-0 Lyapunov warm-starting with `AdamWOptimizer` using
#   Common Random Numbers (`seed`)
#
# **Setup**: 6-node asymmetric cortical motif running `ReducedWongWang` at
# `dt = 1.0 ms` for `800 ms` (`80 ms` burn-in discarded), observed through a
# `TemporalAverage(period=20.0)` LFP monitor (`50 Hz`).

# %% [markdown]
# ## 1. Imports and simulation constants
#
# We import `tvb.simulator.fit` alongside Mosaic network primitives and the
# notebook sweep sugar (`nb`). After discarding `BURN_IN_STEPS = 80` (`80 ms`),
# the remaining `720 ms` averaged in `20.0 ms` windows yields `36` LFP time
# points at sampling frequency $f_s = 1000 / 20 = 50\text{ Hz}$.

# %%
import pathlib
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.fit import (
    AdamWOptimizer,
    FeatureTarget,
    FitParameter,
    FitProblem,
    LinearizedMoments,
    available_fit_params,
    pack_model_params,
)
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
)

# %% [markdown]
# Next we define the time constants, synthetic ground-truth parameters
# (`TRUE_IO = 0.36`, `TRUE_CA = 0.85`), and a small asymmetric 6-region structural
# connectome `W_SC`. In `W_SC`, entry `W_SC[i, j]` scales input from source
# region `j` into target region `i`.

# %%
np.random.seed(7)
_FIG_DIR = (pathlib.Path(__file__).resolve().parent / "figures") if "__file__" in globals() else pathlib.Path("figures")
_FIG_DIR.mkdir(parents=True, exist_ok=True)

N_NODES = 6
DT = 1.0  # ms
N_STEPS = 800
BURN_IN_STEPS = 80  # 80 ms discarded; 720 ms / 20 ms period -> 36 samples (fs=50 Hz)
X0 = np.full((1, N_NODES, 1), 0.25, dtype=np.float32)

TRUE_IO = 0.36
TRUE_CA = 0.85

W_SC = np.array([
    [0.00, 0.55, 0.25, 0.05, 0.10, 0.00],
    [0.50, 0.00, 0.45, 0.15, 0.00, 0.05],
    [0.20, 0.40, 0.00, 0.50, 0.20, 0.10],
    [0.05, 0.15, 0.45, 0.00, 0.55, 0.25],
    [0.10, 0.00, 0.20, 0.50, 0.00, 0.60],
    [0.00, 0.05, 0.10, 0.25, 0.55, 0.00],
], dtype=np.float64)

# %% [markdown]
# ## 2. Building the stochastic Mosaic network
#
# Our network helper wraps three standard TVB building blocks inside a single
# Mosaic `NetworkSet`:
#
# 1. `ReducedWongWang` with `tau_s = 25.0 ms` and external drive `I_o`.
# 2. An `IntraProjection` carrying sparse connectivity weights, `3.0 mm` tract
#    lengths (`cv = 3.0 mm/ms`), and `Linear(a=coupling_a)` coupling on state variable `0` ($S$).
# 3. `HeunStochastic` integration (`Additive` noise amplitude `8e-4`) wired to a
#    fixed `noise_seed` so trajectories are reproducible.

# %%
def make_rww_lfp_net(I_o: float, coupling_a: float, seed: int = 42):
    """Build a 6-node stochastic ReducedWongWang Mosaic NetworkSet."""
    m = models.ReducedWongWang(
        I_o=np.array([float(I_o)]),
        tau_s=np.array([25.0]),
    )
    m.configure()

    w_csr = sp.csr_matrix(W_SC)
    l_csr = sp.csr_matrix(
        (np.full(w_csr.nnz, 3.0), w_csr.indices, w_csr.indptr), shape=w_csr.shape
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=3.0,
        dt=DT,
        cfun=mosaic_coupling.Linear(a=np.array([float(coupling_a)])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunStochastic(
            dt=DT,
            noise=noise.Additive(nsig=np.array([8e-4]), noise_seed=seed),
        ),
        nnodes=N_NODES,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()

# %% [markdown]
# ## 3. Parameter discovery and ground-truth LFP synthesis
#
# Before writing a `FitParameter` list, inspect valid parameter keys with
# `nb.available_sweep_params` (for forward sweeps) and `available_fit_params`
# (for gradient fitting). Both APIs share consistent shorthand aliases such as
# `"coupling_scale"`, `"coupling_a"`, `"model.<param>"`, and explicit paths like
# `"ctx.I_o"` and `"ctx.intra.a"`.

# %%
nets_true = make_rww_lfp_net(TRUE_IO, TRUE_CA, seed=101)
lfp_mon_true = monitors.TemporalAverage(period=20.0)

sweep_opts = nb.available_sweep_params(nets_true)
fit_opts = available_fit_params(nets_true, monitors=[lfp_mon_true])

print("Sweepable coupling aliases :", sweep_opts["coupling"])
print(fit_opts)

# %% [markdown]
# Now we simulate `800 ms` of ground-truth synaptic activity at `(I_o=0.36, a=0.85)`.
# Note that monitor outputs in `tvb.simulator.fit` always have shape
# `(n_time, n_voi, n_nodes, n_modes)` — here `(36, 1, 6, 1)`. We pass
# `seed=101` so every evaluation reuses the exact same Philox noise stream
# (Common Random Numbers), eliminating stochastic finite-noise variance from
# gradient estimates.

# %%
p_ref = FitProblem(
    nets_true,
    targets=[FeatureTarget("fc_fisher_z", np.zeros(N_NODES * (N_NODES - 1) // 2))],
    params=[FitParameter("ctx.I_o"), FitParameter("ctx.intra.a")],
    monitors=[lfp_mon_true],
    n_steps=N_STEPS,
    burn_in_steps=BURN_IN_STEPS,
    initial_states=[X0],
    seed=101,
)
times_true, lfp_true = p_ref.predict(p_ref.initial_z())[0]
print("Simulated LFP tensor shape (T, VOI, N, M):", lfp_true.shape)
print("Output time span (ms):", float(times_true[0]), "to", float(times_true[-1]))

# %% [markdown]
# Plotting the synthetic LFP traces lets us inspect the post-burn-in signal before
# compressing it into summary features. Notice the slow synchronized fluctuations
# across coupled regions around the synaptic gating mean near `0.25`.

# %%
fig_raw, ax_raw = plt.subplots(figsize=(9.5, 2.8))
for r_idx in range(N_NODES):
    ax_raw.plot(times_true, lfp_true[:, 0, r_idx, 0], lw=1.4, label=f"ROI {r_idx}")
ax_raw.set_xlabel("Time (ms)")
ax_raw.set_ylabel("Synaptic gating S(t)")
ax_raw.set_title("Synthetic Resting-State TemporalAverage Output (50 Hz, post-burn-in)")
ax_raw.legend(ncol=3, fontsize=8)
ax_raw.grid(alpha=0.3)
fig_raw.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Extracting differentiable summary statistics (`FeatureTarget`)
#
# In TVB's `FeatureTarget`, every statistic has an exact C++ backward vector-Jacobian
# product (VJP):
#
# | Target name | What it constrains | Discontinuous counterpart (rejected with hint) |
# |---|---|---|
# | `"fc_fisher_z"` | Static inter-regional Pearson correlations (Fisher-$z$) | — |
# | `"welch_psd"` (`log_psd=True`) | Region-wise oscillation spectrum (`0–25 Hz`) | `"peak_freq"` (argmax; use `"soft_peak_freq"`) |
# | `"fcd_wasserstein"` | Non-stationary FC dynamics ($W_2$ quantiles) | — |
# | `"var"` | Regional signal variance (amplitude calibration) | `"zero_crossing"` (use `"surrogates"`) |

# %%
fc_tgt_ft = FeatureTarget("fc_fisher_z", np.zeros(N_NODES * (N_NODES - 1) // 2))
fc_true_tril = fc_tgt_ft.extract(lfp_true)

psd_opts = {"nperseg": 16, "noverlap": 8, "fs": 50.0, "log_psd": True}
psd_true = FeatureTarget("welch_psd", np.zeros(1), options=psd_opts).extract(lfp_true)

fcd_opts = {"window_len": 12, "window_step": 6, "p_order": 2}
fcd_tgt_ft = FeatureTarget("fcd_wasserstein", np.zeros(1), options=fcd_opts)
fcd_true_vals = fcd_tgt_ft.extract(lfp_true)

var_tgt_ft = FeatureTarget("var", np.zeros(N_NODES))
var_true_vals = var_tgt_ft.extract(lfp_true)

print(f"FC edges: {fc_true_tril.size} | PSD shape: {psd_true.shape} | FCD quantiles: {fcd_true_vals.size}")
print("True regional variance range:", np.round([var_true_vals.min(), var_true_vals.max()], 6))

# %% [markdown]
# ## 5. Phase-0 analytical warm-start (`LinearizedMoments`)
#
# Running nonlinear optimization from a poor guess wastes iterations. `LinearizedMoments.warmstart_fc`
# performs an ultra-fast **linearized approximation**: at each iterate, it uses
# Newton continuation with exact C++ `Dual` Jacobians to locate the steady state $S^*$,
# forms the full network Jacobian, solves the continuous Lyapunov equation for steady-state
# covariance, and minimizes FC MSE within seconds. Here `base_p[7]` corresponds to `I_o`.

# %%
m0 = models.ReducedWongWang(
    I_o=np.array([0.22]),
    tau_s=np.array([25.0]),
)
m0.configure()
base_p = pack_model_params(m0, N_NODES).astype(np.float64)

ws = LinearizedMoments.warmstart_fc(
    "ReducedWongWang",
    np.corrcoef(lfp_true[:, 0, :, 0], rowvar=False),
    W_SC,
    base_p,
    np.full((1, N_NODES, 1), 0.25),
    optimize_param_indices=[7],  # slot 7 is I_o
    fit_coupling_a=True,
    init_coupling_a=0.45,
    noise_var=6e-4,
    maxiter=45,
)
print(
    f"Phase-0 warm-start -> I_o={ws['param_vector'][7]:.3f} (from 0.220), "
    f"coupling_a={ws['coupling_a']:.3f} (from 0.450), FC MSE={ws['fc_mse']:.4f}"
)

# %% [markdown]
# ## 6. Configuring the nonlinear `FitProblem` and checking gradients
#
# We seed a fresh network `nets_fit` with the Phase-0 warm-start values and combine all
# four `FeatureTarget` objectives into a single weighted loss. Specifying finite `bounds`
# on `FitParameter` automatically wraps each parameter in a smooth `SigmoidBox` bijector
# so `AdamWOptimizer` operates in unconstrained coordinates $z \in \mathbb{R}^2$.

# %%
nets_fit = make_rww_lfp_net(float(ws["param_vector"][7]), float(ws["coupling_a"]), seed=101)
lfp_mon_fit = monitors.TemporalAverage(period=20.0)

targets = [
    FeatureTarget("fc_fisher_z", fc_true_tril, weight=2.0),
    FeatureTarget("welch_psd", psd_true, weight=0.2, options=psd_opts),
    FeatureTarget("fcd_wasserstein", fcd_true_vals, weight=1.5, options=fcd_opts),
    FeatureTarget("var", var_true_vals, weight=5.0),
]
fit_params = [
    FitParameter("ctx.I_o", bounds=(0.15, 0.55)),
    FitParameter("ctx.intra.a", bounds=(0.1, 1.8)),
]
prob = FitProblem(
    nets_fit,
    targets=targets,
    params=fit_params,
    monitors=[lfp_mon_fit],
    n_steps=N_STEPS,
    burn_in_steps=BURN_IN_STEPS,
    initial_states=[X0],
    seed=101,
)

# %% [markdown]
# Before launching the optimizer loop, evaluate the problem once with
# `compute_grad=True` to verify that both loss and reverse-mode gradients are finite
# and non-zero.

# %%
z0 = prob.initial_z()
ev0 = prob.evaluate(z0, compute_grad=True)
init_loss = ev0.loss
print(f"Initial total loss: {init_loss:.4f} | grad_z: {np.round(ev0.grad_z, 5)}")
assert np.isfinite(init_loss) and np.all(np.isfinite(ev0.grad_z))

# %% [markdown]
# ## 7. Joint optimization with C++ `AdamWOptimizer`
#
# `AdamWOptimizer` executes its parameter updates natively in C++ (`CppAdamW`)
# using cosine learning-rate decay with linear warmup (`warmup_steps=3`) and global
# gradient clipping (`max_grad_norm=5.0`). Both `.elapsed` and `.elapsed_seconds` are
# exposed on `FitResult` to mirror `SweepResult`.

# %%
opt = AdamWOptimizer(lr=0.12, max_grad_norm=5.0, warmup_steps=3, total_steps=35)
res = opt.run(prob, n_steps=35)

pred_lfp = res.outputs[0][1]
fc_pred_tril = fc_tgt_ft.extract(pred_lfp)
psd_pred = FeatureTarget("welch_psd", np.zeros(1), options=psd_opts).extract(pred_lfp)

print(f"Loss reduction   : {init_loss:.4f} -> {res.loss:.4f} in {res.elapsed:.2f}s")
print(f"Recovered ctx.I_o: {res.params['ctx.I_o'][0]:.3f} (true {TRUE_IO})")
print(f"Recovered a      : {res.params['ctx.intra.a'][0]:.3f} (true {TRUE_CA})")
assert res.loss < init_loss * 0.5

# %% [markdown]
# ## 8. Diagnostic summary plots
#
# Below we verify all aspects of the fit side-by-side: the empirical vs. fitted
# correlation matrices (`tanh`-back-transformed from Fisher-$z$), optimization loss
# history across the `35` `CppAdamW` iterations, and the channel-0 Welch log-PSD
# curve, then save the final figure to `figures/fit_resting_state_fc_fcd.png`.

# %%
def _tril_to_mat(tril_vec, n):
    """Reconstruct a symmetric correlation matrix from Fisher-z lower-triangle entries."""
    M = np.eye(n)
    idx = np.tril_indices(n, -1)
    M[idx] = tril_vec
    M = M + M.T - np.diag(np.diag(M))
    return np.tanh(M)


fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
im0 = axes[0, 0].imshow(_tril_to_mat(fc_true_tril, N_NODES), vmin=-1, vmax=1, cmap="RdBu_r")
axes[0, 0].set_title("Empirical Neural FC (corr)")
fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

im1 = axes[0, 1].imshow(_tril_to_mat(fc_pred_tril, N_NODES), vmin=-1, vmax=1, cmap="RdBu_r")
axes[0, 1].set_title(
    f"Fitted Neural FC (I_o={res.params['ctx.I_o'][0]:.3f}, a={res.params['ctx.intra.a'][0]:.3f})"
)
fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

axes[1, 0].plot(res.history_loss, "-o", ms=3, color="#1f77b4")
axes[1, 0].set_xlabel("CppAdamW iteration")
axes[1, 0].set_ylabel("Joint FC + PSD + FCD + Var loss")
axes[1, 0].set_title("Bounded-Memory Adjoint Convergence")
axes[1, 0].grid(alpha=0.3)

freqs = np.linspace(0.0, 25.0, psd_true.shape[0])
axes[1, 1].plot(freqs, psd_true[:, 0], "k-", lw=2, label="Target log-PSD (ch 0)")
axes[1, 1].plot(freqs, psd_pred[:, 0], "--", color="#d62728", lw=2, label="Fitted log-PSD (ch 0)")
axes[1, 1].set_xlabel("Frequency (Hz)")
axes[1, 1].set_ylabel("log PSD")
axes[1, 1].set_title("Welch Log-PSD Match")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(_FIG_DIR / "fit_resting_state_fc_fcd.png", dpi=150)
plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Two-stage speed**: `LinearizedMoments.warmstart_fc` finds a strong linear regime
#   in milliseconds, leaving `AdamWOptimizer` only local nonlinear refinement.
# - **Reproducibility vs. noise averaging**: Here we used a fixed `seed=101` for exact
#   Common Random Numbers; for empirical resting-state fits against noisy BOLD/EEG,
#   pass multiple seeds (`FitProblem(..., seeds=[11, 22, 33, 44])`) to average out
#   single-realization bias across parallel worker threads.
# - **Next steps**: See `fit_conduction_velocity_and_delays.ipynb` for fitting
#   axonal delays or `fit_multimodal_mosaic_bold_eeg.ipynb` for joint EEG + BOLD.
