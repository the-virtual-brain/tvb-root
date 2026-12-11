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
# # Whole-Brain Mosaic BOLD Online SBI & Amortized Multi-Subject Inference
#
# This notebook demonstrates full whole-brain **Simulation-Based Inference**
# on a multi-node Mosaic brain network built with `NetworkSet.from_connectivity`:
#
# 1. Slice an 8-region structural sub-connectome from TVB's default
#    `Connectivity` and assemble a stochastic `Generic2dOscillator` `NetworkSet`
#    carrying both a **Balloon–Windkessel BOLD** monitor and a **TemporalAverage**
#    neural monitor.
# 2. Sweep global `coupling_scale`, local excitability `ctx.a`, and stochastic
#    amplitude `ctx.noise_scale` online via `sbi_train_online` with
#    `fc_summary`, `fc_sc_corr`, `fcd_summary`, and `kuramoto_sync` (**zero raw
#    time-series retention**).
# 3. Persist the trained `AmortizedPosterior` to both `.npz` and `.h5` (using a
#    temporary directory) and verify lossless reload.
# 4. Run millisecond-scale **amortized inference** (`infer_posterior`) across
#    multiple synthetic test subjects, visualize `pairplot` + subject recovery,
#    and verify calibration with `evaluate_calibration` and `calibration_plot`.

# %%
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.inference import AmortizedPosterior
from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    NPE,
    calibration_plot,
    evaluate_calibration,
    infer_posterior,
    pairplot,
    sample_prior_predictive,
    sbi_train_online,
)
from tvb.simulator import integrators, models, monitors, mosaic, noise

t_demo_start = time.perf_counter()

# %% [markdown]
# ## 1. Build an 8-Region Mosaic Connectome Network
#
# We load TVB's default 76-region structural `Connectivity`, slice an 8-region
# subnetwork (preserving heterogeneous structural weights and tract lengths),
# and build a configured `NetworkSet` via `NetworkSet.from_connectivity(...)`.

# %%
conn_full = Connectivity.from_file()
conn_full.configure()

n_nodes = 8
idx = np.arange(n_nodes)
w8 = conn_full.weights[np.ix_(idx, idx)].copy()
np.fill_diagonal(w8, 0.0)
w8 = w8 / (w8.max() + 1e-12)
tl8 = conn_full.tract_lengths[np.ix_(idx, idx)].copy()

conn8 = Connectivity(
    number_of_regions=n_nodes,
    weights=w8,
    tract_lengths=tl8,
    region_labels=conn_full.region_labels[idx],
    centres=conn_full.centres[idx],
)
conn8.configure()
sc_tril = w8[np.tril_indices(n_nodes, -1)]

sn_ctx = mosaic.Subnetwork(
    name="ctx",
    model=models.Generic2dOscillator(tau=np.array([1.0]), d=np.array([0.1])),
    nnodes=n_nodes,
    node_indices=np.arange(n_nodes),
    scheme=integrators.HeunStochastic(
        dt=0.5, noise=noise.Additive(nsig=np.array([0.02]))
    ),
)
net = mosaic.NetworkSet.from_connectivity(
    conn8,
    [sn_ctx],
    intra_coupling=mosaic.Linear(a=np.array([0.15])),
    conduction_speed=4.0,
)
print("Regions:", list(conn8.region_labels))
print("Available sweep params:", net.available_sweep_params())

# %% [markdown]
# ## 2. Online Whole-Brain BOLD + Neural SBI (`sbi_train_online`)
#
# We attach:
# - `BalloonWindkessel(period=200.0, variables_of_interest=[0], ...)` to extract
#   whole-brain hemodynamic FC (`fc_summary`), structure–function coupling
#   (`fc_sc_corr`), dynamic FC (`fcd_summary`), and phase synchrony
#   (`kuramoto_sync`).
# - `TemporalAverage(period=10.0)` to extract regional neural mean, std, and RMS.
#
# `sbi_train_online` streams chunked C++ simulations with `retain_traces=False`,
# returning `AmortizedPosterior` and `SimulationBank` without keeping raw
# time series in memory.

# %%
bw_mon = monitors.BalloonWindkessel(
    period=200.0,
    variables_of_interest=np.array([0]),
    drive_baseline=0.0,
    drive_scale=0.5,
)
tavg_mon = monitors.TemporalAverage(period=10.0)

fp = FeaturePipeline(
    {
        "BalloonWindkessel": ["fc_summary", "fc_sc_corr", "fcd_summary", "kuramoto_sync"],
        "TemporalAverage": ["mean", "std", "rms"],
    },
    burn_in_ms=1000.0,
    sc_tril=sc_tril,
    fcd_win_samples=10,
    fcd_step_samples=2,
)

prior = BoxUniform(
    [0.02, -0.6, 0.1],
    [0.45, 0.2, 1.8],
    names=["coupling_scale", "ctx.a", "ctx.noise_scale"],
)
param_labels = [r"$G_{\mathrm{coupling}}$", r"$a_{\mathrm{local}}$", r"$\sigma_{\mathrm{noise}}$"]

t_train = time.perf_counter()
posterior_dt, bank = sbi_train_online(
    net,
    prior,
    feature_pipeline=fp,
    n_sims=1200,
    chunk_size=128,
    estimator="NSF",
    ensemble_size=1,
    estimator_kwargs={"n_blocks": 4, "hidden_dims": (32, 32), "n_bins": 6},
    train_kwargs={
        "n_epochs": 80,
        "batch_size": 64,
        "learning_rate": 2e-3,
        "patience": 12,
    },
    seed=42,
    noise_seed=1337,
    simulation_length=12000.0,
    monitors=[bw_mon, tavg_mon],
    state_abs_bound=1e3,
    backend="auto",
    return_bank=True,
)
print(
    f"Online whole-brain SBI complete in {time.perf_counter() - t_train:.2f}s | "
    f"valid={bank.n_valid}/{bank.n_sims}, features={bank.features.shape}"
)
assert not hasattr(bank, "traces")

# %% [markdown]
# ## 3. Save & Reload `AmortizedPosterior` (`.npz` & `.h5`)
#
# Both `.npz` and `.h5` preserve exact weights, prior bijections, standardizers,
# and metadata inside a temporary directory (leaving zero untracked outputs).

# %%
test_bank = sample_prior_predictive(
    net,
    prior,
    feature_pipeline=fp,
    n_sims=120,
    chunk_size=60,
    seed=999,
    noise_seed=888,
    simulation_length=12000.0,
    monitors=[bw_mon, tavg_mon],
    state_abs_bound=1e3,
    backend="auto",
)

npe_orig = NPE.from_datatype(posterior_dt)
lp_orig = npe_orig.log_prob(test_bank.theta[:8], test_bank.features[0])

with tempfile.TemporaryDirectory() as tmpdir:
    for ext in (".npz", ".h5"):
        fpath = f"{tmpdir}/whole_brain_bold_post{ext}"
        posterior_dt.save(fpath)
        loaded_dt = AmortizedPosterior.from_file(fpath)
        lp_reload = NPE.from_datatype(loaded_dt).log_prob(
            test_bank.theta[:8], test_bank.features[0]
        )
        np.testing.assert_allclose(lp_reload, lp_orig, rtol=1e-6, atol=1e-6)
        print(f"Verified lossless {ext} roundtrip (max |Δlp|={np.max(np.abs(lp_reload - lp_orig)):.2e})")

    # Reload final posterior from HDF5 for subject-wise amortized inference
    loaded_post = AmortizedPosterior.from_file(f"{tmpdir}/whole_brain_bold_post.h5")

# %% [markdown]
# ## 4. Amortized Inference Across Synthetic Subjects & Calibration
#
# Conditioning the reloaded `AmortizedPosterior` on each new synthetic subject
# takes tens of milliseconds without running any further simulations.

# %%
n_subjects = 8
subj_results = []
print(f"{'Subject':>7s} | {'Time(ms)':>8s} | {'True [G, a, noise]':>24s} | {'Post Mean ± Std'}")
print("-" * 86)

for i in range(n_subjects):
    t_inf = time.perf_counter()
    res = infer_posterior(loaded_post, test_bank.features[i], n_samples=1000, seed=i)
    inf_ms = (time.perf_counter() - t_inf) * 1000.0
    subj_results.append(res)
    t_str = ", ".join(f"{v:6.3f}" for v in test_bank.theta[i])
    m_str = ", ".join(
        f"{m:6.3f}±{s:5.3f}" for m, s in zip(res.posterior_mean, res.posterior_std)
    )
    print(f"{i:7d} | {inf_ms:8.1f} | [{t_str}] | [{m_str}]")

# %%
# Pairplot for Subject 0
fig_pp, _ = pairplot(
    subj_results[0].samples,
    true_theta=test_bank.theta[0],
    param_names=param_labels,
    color="C0",
)
fig_pp.suptitle("Subject 0 Whole-Brain BOLD Posterior (Pairplot)", fontsize=11, y=1.01)
plt.show()
plt.close(fig_pp)

# Subject-wise posterior mean ± 90% credible interval vs ground truth
fig_subj, axes_subj = plt.subplots(1, 3, figsize=(10.5, 3.3))
subj_idx = np.arange(n_subjects)
for d, ax in enumerate(axes_subj):
    truth_d = test_bank.theta[:n_subjects, d]
    means_d = np.array([r.posterior_mean[d] for r in subj_results])
    q05_d = np.array([r.posterior_q05[d] for r in subj_results])
    q95_d = np.array([r.posterior_q95[d] for r in subj_results])
    ax.errorbar(
        truth_d,
        means_d,
        yerr=[means_d - q05_d, q95_d - means_d],
        fmt="o",
        ms=5,
        capsize=3,
        color=f"C{d}",
        label="90% CI",
    )
    lo, hi = prior.low[d], prior.high[d]
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.0)
    ax.set_xlabel(f"True {param_labels[d]}")
    ax.set_ylabel(f"Inferred {param_labels[d]}")
    ax.set_title(param_labels[d])
fig_subj.suptitle("Amortized Subject-Wise Parameter Recovery (8 Test Subjects)", fontsize=11)
fig_subj.tight_layout()
plt.show()
plt.close(fig_subj)

# Full population calibration diagnostics
cal_report = evaluate_calibration(
    loaded_post,
    prior,
    test_bank.theta,
    test_bank.features,
    n_posterior_samples=150,
    levels=(0.5, 0.9),
    seed=1,
)
print("Mean shrinkage:", np.round(cal_report.shrinkage.mean(axis=0), 3))
print("HPD coverage (50%, 90%):", np.round(cal_report.hpd_coverage, 3))
print("SBC KS p-values:", np.round(cal_report.ks_pvalues, 3))

fig_cal, _ = calibration_plot(cal_report, param_names=param_labels)
plt.show()
plt.close(fig_cal)

print(f"\nTotal demo elapsed: {time.perf_counter() - t_demo_start:.2f}s")
