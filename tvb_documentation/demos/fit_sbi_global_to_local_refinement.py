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
# # Hybrid SBI Global Exploration and Gradient MAP Refinement
#
# Simulation-based inference (`tvb.inference`) and reverse-mode adjoint
# optimization (`tvb.simulator.fit`) solve complementary parts of whole-brain
# parameter estimation:
#
# - **Global amortized exploration (`tvb.inference`)**: Fast C++ chunked
#   Monte Carlo simulations (`sample_prior_predictive`) paired with a conditional
#   density estimator (`NPE`) map out the full multi-modal posterior landscape across
#   parameter space without getting trapped in poor local basins.
# - **Exact local refinement (`tvb.simulator.fit`)**: Shared canonical
#   specifications allow zero-boilerplate handoff of the **exact same**
#   `ProductPrior` (`fit_params_from_prior`) and `FeaturePipeline`
#   (`FeatureTarget.from_pipeline`) into `FitProblem`. Posterior draws convert
#   directly into unconstrained optimizer coordinates (`z_from_prior_samples`) to
#   seed multi-start `L-BFGS-B` optimization over exact reverse-mode VJPs.
#
# **Setup**: A 4-region stochastic `ReducedWongWang` Mosaic network integrated at
# `dt = 0.5 ms` for `800 ms` (`160 ms` burn-in, `250 Hz` `TemporalAverage` monitor)
# from identical zero initial states across both stages, fitted jointly against
# Fisher-$z$ FC (`shrinkage=0.05`), bandpass Welch log-PSD (`5–45 Hz`), and
# 5-component temporal moments (`temporal_moments`).

# %% [markdown]
# ## 1. Imports and network helper

# %%
import pathlib
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    LogNormal,
    NPE,
    ProductPrior,
    available_inference_params,
    sample_prior_predictive,
)
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.fit import (
    FeatureTarget,
    FitProblem,
    ScipyOptimizer,
    fit_params_from_prior,
)
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
)

np.random.seed(13)
_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

N_NODES = 4
DT = 0.5  # ms
SIM_LEN_MS = 800.0
BURN_IN_MS = 160.0
N_STEPS = int(round(SIM_LEN_MS / DT))
FS_HZ = 250.0  # monitor period = 4.0 ms
# Zero initial state matches sample_prior_predictive's C++ MC default exactly
X0 = np.zeros((1, N_NODES, 1), dtype=np.float32)

TRUE_IO = 0.355
TRUE_CA = 0.85

W_SC = np.array(
    [
        [0.00, 0.55, 0.25, 0.10],
        [0.50, 0.00, 0.45, 0.15],
        [0.20, 0.45, 0.00, 0.55],
        [0.10, 0.15, 0.50, 0.00],
    ],
    dtype=np.float64,
)


def make_rww_net(I_o: float, coupling_a: float, seed: int = 101):
    m = models.ReducedWongWang(I_o=np.array([float(I_o)]), tau_s=np.array([25.0]))
    m.configure()
    w_csr = sp.csr_matrix(W_SC)
    l_csr = sp.csr_matrix(
        (np.full(w_csr.nnz, 4.0), w_csr.indices, w_csr.indptr), shape=w_csr.shape
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=4.0,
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
# ## 2. Shared Prior, FeaturePipeline, and Ground-Truth Observation
#
# Both `tvb.inference` and `tvb.simulator.fit` consume the exact same `ProductPrior`
# and `FeaturePipeline`. Let's inspect discoverable parameters first via
# `available_inference_params`.

# %%
net_true = make_rww_net(TRUE_IO, TRUE_CA, seed=101)
mon = monitors.TemporalAverage(period=4.0)

catalog = available_inference_params(net_true, monitors=[mon])
print("Discoverable inference model parameters:", catalog["model"][:8])

prior = ProductPrior(
    [
        BoxUniform([0.22], [0.48], names=["ctx.I_o"]),
        LogNormal(mu=-0.20, sigma=0.45, names=["ctx.intra.a"]),
    ]
)

pipeline = FeaturePipeline(
    ["fc_fisher_z", "welch_psd", "temporal_moments"],
    voi_indices=[0],
    burn_in_ms=BURN_IN_MS,
    feature_params={"lo": 5.0, "hi": 45.0},
    fs=FS_HZ,
    welch_nperseg=32,
    welch_noverlap=16,
    welch_log=True,
)

p_obs = FitProblem(
    net_true,
    targets=[FeatureTarget("fc_fisher_z", np.zeros(N_NODES * (N_NODES - 1) // 2))],
    params=fit_params_from_prior(
        prior, initial={"ctx.I_o": TRUE_IO, "ctx.intra.a": TRUE_CA}
    )[0],
    monitors=[monitors.TemporalAverage(period=4.0)],
    n_steps=N_STEPS,
    burn_in=0.0,
    initial_states=[X0],
    seed=101,
)
z_true = p_obs.z_from_prior_samples(prior, np.array([TRUE_IO, TRUE_CA]))
assert np.allclose(
    [
        p_obs.params_dict(z_true)["ctx.I_o"][0],
        p_obs.params_dict(z_true)["ctx.intra.a"][0],
    ],
    [TRUE_IO, TRUE_CA],
)
(t_obs, y_obs) = p_obs.predict(z_true)[0]
x_obs = pipeline.transform((t_obs, y_obs))
print(f"Observed trace shape: {y_obs.shape}, flat summary dim: {x_obs.shape[1]}")

# %% [markdown]
# ## 3. Stage 1: Fast C++ Monte Carlo + Amortized NPE Exploration

# %%
net_init = make_rww_net(0.30, 0.60, seed=101)
bank = sample_prior_predictive(
    net_init,
    prior,
    feature_pipeline=pipeline,
    n_sims=2500,
    seed=7,
    noise_seed=101,
    simulation_length=SIM_LEN_MS,
    monitors=[mon],
    backend="cpp",
)
print(f"Simulated {int(np.sum(bank.valid_mask))}/{bank.valid_mask.size} valid MC trajectories")

post = NPE("MAF").fit(
    prior,
    bank.theta,
    bank.features,
    n_epochs=100,
    batch_size=64,
    lr=2e-3,
    seed=7,
)
post_samples_th = post.sample(x_obs[0], n_samples=512, seed=11)
post_samples_phys = prior.apply_transform_batch(post_samples_th)
sbi_mean_phys = np.mean(post_samples_phys, axis=0)
print(
    f"SBI posterior mean: I_o={sbi_mean_phys[0]:.4f} (true {TRUE_IO:.4f}), "
    f"a={sbi_mean_phys[1]:.4f} (true {TRUE_CA:.4f})"
)

# %% [markdown]
# ## 4. Stage 2: Exact Prior & Pipeline Handoff into Adjoint MAP Refinement
#
# `fit_params_from_prior(prior, weight=...)` automatically selects unconstrained
# bijectors (`SigmoidBox` for bounded uniform `I_o`, `Log` for positive
# `LogNormal` `a`) and exact `InferencePrior` change-of-variables gradients,
# with `weight=1e-3` calibrating the log-prior penalty to the MSE feature loss
# scale. `FeatureTarget.from_pipeline` converts `x_obs` (or raw `(t_obs, y_obs)`)
# directly into differentiable VJP targets, and `prob.z_from_prior_samples`
# converts SBI samples into multi-start seeds.

# %%
fit_params, fit_priors = fit_params_from_prior(prior, weight=1e-3)
fit_targets = FeatureTarget.from_pipeline(
    pipeline,
    x_obs[0],
    times=t_obs,
    trace_shape=y_obs.shape,
    weights={"fc_fisher_z": 4.0, "welch_psd": 1.0, "temporal_moments": 0.25},
    loss="mse",
)
print("Converted FitTargets:", [(t.feature, t.target_value.shape) for t in fit_targets])

prob = FitProblem(
    net_init,
    targets=fit_targets,
    params=fit_params,
    priors=fit_priors,
    monitors=[monitors.TemporalAverage(period=4.0)],
    n_steps=N_STEPS,
    burn_in=0.0,
    initial_states=[X0],
    seed=101,
)

z_cands = prob.z_from_prior_samples(prior, post_samples_th[:16])
ranked_z = sorted(z_cands, key=lambda zk: prob.evaluate(zk, compute_grad=False).loss)[:3]
multi_res = [
    ScipyOptimizer("L-BFGS-B", maxiter=30).run(prob, z0=zk)
    for zk in ranked_z
]
res_map = min(multi_res, key=lambda r: r.loss)
map_io = float(res_map.params["ctx.I_o"][0])
map_ca = float(res_map.params["ctx.intra.a"][0])
print(
    f"Adjoint MAP fit   : I_o={map_io:.4f} (true {TRUE_IO:.4f}), "
    f"a={map_ca:.4f} (true {TRUE_CA:.4f}) | MAP loss={res_map.loss:.5f}"
)

# %% [markdown]
# ## 5. Diagnostic Comparison: Posterior Exploration vs MAP Fit

# %%
# Simulate forward under SBI posterior mean vs Adjoint MAP using shared CRN stream
z_sbi = prob.layout.z_from_param_values(list(zip(prior.names, sbi_mean_phys)))
(t_sbi, y_sbi) = prob.predict(z_sbi)[0]
(t_map, y_map) = prob.predict(res_map.z)[0]

fc_tgt, psd_tgt = fit_targets[0], fit_targets[1]
fc_obs = fc_tgt.extract((t_obs, y_obs))
fc_sbi = fc_tgt.extract((t_sbi, y_sbi))
fc_map = fc_tgt.extract((t_map, y_map))

psd_obs = np.asarray(psd_tgt.extract((t_obs, y_obs))).reshape(-1, N_NODES)
psd_sbi = np.asarray(psd_tgt.extract((t_sbi, y_sbi))).reshape(-1, N_NODES)
psd_map = np.asarray(psd_tgt.extract((t_map, y_map))).reshape(-1, N_NODES)

fc_rmse_sbi = float(np.sqrt(np.mean((fc_obs - fc_sbi) ** 2)))
fc_rmse_map = float(np.sqrt(np.mean((fc_obs - fc_map) ** 2)))
psd_rmse_sbi = float(np.sqrt(np.mean((psd_obs - psd_sbi) ** 2)))
psd_rmse_map = float(np.sqrt(np.mean((psd_obs - psd_map) ** 2)))
print(
    f"FC Fisher-z RMSE  : SBI Mean={fc_rmse_sbi:.4f} -> Adjoint MAP={fc_rmse_map:.4f}"
)
print(
    f"Welch log-PSD RMSE: SBI Mean={psd_rmse_sbi:.4f} -> Adjoint MAP={psd_rmse_map:.4f}"
)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

# (0, 0): Parameter posterior + actual top-3 warm-start seeds + MAP optimum
axes[0, 0].scatter(
    post_samples_phys[:, 0], post_samples_phys[:, 1],
    alpha=0.35, s=16, color="#1f77b4", label="SBI Posterior Samples (NPE)"
)
top_seeds_phys = prior.apply_transform_batch(
    prob.prior_samples_from_z(prior, np.stack(ranked_z))
)
axes[0, 0].scatter(
    top_seeds_phys[:, 0], top_seeds_phys[:, 1],
    s=60, color="#ff7f0e", marker="o", edgecolor="k", lw=0.8, zorder=4,
    label="Top-3 MAP Warm-Start Seeds"
)
axes[0, 0].scatter(
    [map_io], [map_ca], s=140, color="#d62728", marker="^", edgecolor="k",
    lw=0.6, zorder=5, label="Adjoint L-BFGS-B MAP"
)
axes[0, 0].scatter(
    [TRUE_IO], [TRUE_CA], s=200, color="gold", edgecolor="k", marker="*",
    lw=0.7, zorder=6, label="Ground Truth"
)
axes[0, 0].set_xlabel("ctx.I_o (external input)")
axes[0, 0].set_ylabel("ctx.intra.a (global coupling)")
axes[0, 0].set_title("Global SBI Posterior to Local Adjoint MAP")
axes[0, 0].legend(fontsize=8, loc="upper right")
axes[0, 0].grid(alpha=0.3)

# (0, 1): Marginal posterior comparison for ctx.I_o
axes[0, 1].hist(
    post_samples_phys[:, 0], bins=22, density=True, alpha=0.45, color="#1f77b4",
    label="SBI marginal ctx.I_o"
)
axes[0, 1].axvline(TRUE_IO, color="k", lw=2.2, label=f"True I_o={TRUE_IO:.4f}")
axes[0, 1].axvline(sbi_mean_phys[0], color="#1f77b4", ls="--", lw=1.8, label=f"SBI Mean={sbi_mean_phys[0]:.4f}")
axes[0, 1].axvline(map_io, color="#d62728", ls="-.", lw=2.0, label=f"Adjoint MAP={map_io:.4f}")
axes[0, 1].set_xlabel("ctx.I_o")
axes[0, 1].set_ylabel("Density")
axes[0, 1].set_title("Marginal Posterior vs Refined MAP Estimate")
axes[0, 1].legend(fontsize=8, loc="upper left")
axes[0, 1].grid(alpha=0.3)

# (1, 0): Fisher-z FC edge alignment
lim_min = float(min(fc_obs.min(), fc_sbi.min(), fc_map.min())) - 0.08
lim_max = float(max(fc_obs.max(), fc_sbi.max(), fc_map.max())) + 0.08
axes[1, 0].plot([lim_min, lim_max], [lim_min, lim_max], "k:", lw=1.2)
axes[1, 0].scatter(
    fc_obs, fc_sbi, s=55, alpha=0.8, color="#1f77b4",
    label=f"SBI Mean (RMSE={fc_rmse_sbi:.4f})"
)
axes[1, 0].scatter(
    fc_obs, fc_map, s=60, marker="^", color="#d62728", edgecolor="k", lw=0.4,
    label=f"Adjoint MAP (RMSE={fc_rmse_map:.4f})"
)
axes[1, 0].set_xlabel("Observed FC Fisher-z")
axes[1, 0].set_ylabel("Predicted FC Fisher-z")
axes[1, 0].set_title("Inter-Regional FC Fisher-z Alignment (shrinkage=0.05)")
axes[1, 0].legend(fontsize=8, loc="upper left")
axes[1, 0].grid(alpha=0.3)

# (1, 1): Welch log-PSD comparison (ch 0)
freqs_all = np.linspace(0.0, FS_HZ / 2.0, 32 // 2 + 1)
freqs_band = freqs_all[(freqs_all >= 5.0 - 1e-12) & (freqs_all <= 45.0 + 1e-12)]
axes[1, 1].plot(freqs_band, psd_obs[:, 0], "k-", lw=2.4, label="Observed log-PSD (ch 0)")
axes[1, 1].plot(
    freqs_band, psd_sbi[:, 0], "--", lw=1.8, color="#1f77b4",
    label=f"SBI Mean (RMSE={psd_rmse_sbi:.4f})"
)
axes[1, 1].plot(
    freqs_band, psd_map[:, 0], "-.", lw=2.0, color="#d62728",
    label=f"Adjoint MAP (RMSE={psd_rmse_map:.4f})"
)
axes[1, 1].set_xlabel("Frequency (Hz)")
axes[1, 1].set_ylabel("log PSD")
axes[1, 1].set_title("Welch Bandpass Log-PSD Match (5–45 Hz)")
axes[1, 1].legend(fontsize=8, loc="upper right")
axes[1, 1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(_FIG_DIR / "fit_sbi_global_to_local_refinement.png", dpi=150)
plt.show()
