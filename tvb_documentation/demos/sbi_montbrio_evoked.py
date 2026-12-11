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
# # Evoked Montbrió–Pazó–Roxin Ridge Breaking with Online Mosaic SBI
#
# This notebook demonstrates end-to-end **Simulation-Based Inference (SBI)** on
# a Mosaic `MontbrioPazoRoxin` neural mass driven by an evoked pulse stimulus
# (`Stim` attached via `Subnetwork.stimuli`):
#
# 1. Build a stochastic Mosaic Montbrió subnetwork with an evoked `PulseTrain`
#    stimulus that drives a bistable transition from low-rate baseline into a
#    sustained high-activity state.
# 2. Show how **baseline-only** voltage summary features induce a strong
#    degeneracy ridge between excitability $\eta$ and synaptic coupling $J$,
#    revealed by `NPE(estimator="NSF", ensemble_size=2)` and `active_subspace`.
# 3. **Break the degeneracy** using evoked pre/during/post `windows_ms` plus
#    `n_peaks` inside `FeaturePipeline`, tightening posterior uncertainty on $J$
#    by more than $4\times$.
# 4. Validate the amortized posterior via `evaluate_calibration`,
#    `calibration_plot`, `pairplot`, and `.npz`/`.h5` roundtrip persistence.

# %%
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np

from tvb.datatypes import connectivity, equations, patterns
from tvb.datatypes.inference import AmortizedPosterior
from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    active_subspace,
    calibration_plot,
    evaluate_calibration,
    infer_posterior,
    pairplot,
    sample_prior_predictive,
    sbi_train_online,
    shrinkage_zscore,
)
from tvb.simulator import integrators, models, monitors, mosaic, noise

t_demo_start = time.perf_counter()

# %% [markdown]
# ## 1. Build the Evoked Mosaic Montbrió Network
#
# We construct a single-region stochastic `MontbrioPazoRoxin` subnetwork (`cr=1.0`,
# `cv=1.0` so voltage-targeted stimulation couples directly into $\dot{V}$) and
# attach a `PulseTrain` `Stim` via `Subnetwork.stimuli` active during
# $t \in [30, 60]\ \text{ms}$.

# %%
conn1 = connectivity.Connectivity(
    number_of_regions=1,
    weights=np.zeros((1, 1)),
    tract_lengths=np.zeros((1, 1)),
    region_labels=np.array(["R0"]),
    centres=np.zeros((1, 3)),
)
conn1.configure()

pulse_eq = equations.PulseTrain(
    parameters={"onset": 30.0, "T": 1000.0, "tau": 30.0, "amp": 3.5}
)
stim_pat = patterns.StimuliRegion(
    temporal=pulse_eq, connectivity=conn1, weight=np.array([1.0])
)


def make_evoked_montbrio_net(eta_val: float = -4.6, j_val: float = 14.5):
    model = models.MontbrioPazoRoxin(
        Delta=np.array([0.7]),
        eta=np.array([eta_val]),
        J=np.array([j_val]),
        cr=np.array([1.0]),
        cv=np.array([1.0]),
    )
    sn = mosaic.Subnetwork(
        name="mpr",
        model=model,
        nnodes=1,
        node_indices=np.array([0]),
        scheme=integrators.HeunStochastic(
            dt=0.02, noise=noise.Additive(nsig=np.array([1e-4]))
        ),
    )
    sn.stimuli = [
        mosaic.Stim(
            stimulus=stim_pat,
            target=sn,
            target_cvar=np.array([1]),
            projection_scale=1.0,
        )
    ]
    net = mosaic.NetworkSet(subnets=[sn]).configure()
    return net


net_template = make_evoked_montbrio_net()
mon_tavg = monitors.TemporalAverage(period=0.2)  # fs = 5000 Hz
print("Available sweep parameters:", net_template.available_sweep_params())

# %% [markdown]
# Simulate one ground-truth observation at $(\eta^*, J^*) = (-4.6, 14.5)$ using
# the same zero-baseline initial state used by online Monte Carlo sampling.

# %%
theta_true = np.array([-4.6, 14.5])
sim_obs = mosaic.Simulator(
    nets=make_evoked_montbrio_net(theta_true[0], theta_true[1]),
    monitors=[monitors.TemporalAverage(period=0.2)],
    simulation_length=100.0,
    backend="cpp",
)
sim_obs.configure()
((t_obs, y_obs),) = sim_obs.run(
    initial_conditions=[np.zeros((2, 1, 1))], random_state=999
)

fig, axes = plt.subplots(2, 1, figsize=(8.0, 4.2), sharex=True)
axes[0].plot(t_obs, y_obs[:, 1, 0, 0], color="C0", lw=1.2)
axes[0].set_ylabel("Membrane potential $V$")
axes[1].plot(t_obs, y_obs[:, 0, 0, 0], color="C1", lw=1.2)
axes[1].set_ylabel("Firing rate $r$")
axes[1].set_xlabel("Time (ms)")
for ax in axes:
    ax.axvspan(30.0, 60.0, color="0.9", zorder=0)
axes[0].set_title("Evoked Montbrió response to pulse stimulus (30–60 ms)")
fig.tight_layout()
plt.show()
plt.close(fig)

# %% [markdown]
# ## 2. Baseline-Only Features & Parameter Ridge $(\eta, J)$
#
# First we observe only the pre-stimulus membrane potential $V$ over
# `[5.0, 29.0] ms` (`voi_indices=[1]`), and train an ensemble of 2 Neural Spline
# Flows (`NPE(estimator="NSF", ensemble_size=2)`) directly from online chunked
# C++ Monte Carlo draws (zero raw-trace retention).

# %%
prior = BoxUniform([-7.5, 8.0], [-2.5, 20.0], names=["mpr.eta", "mpr.J"])
param_labels = [r"$\eta$", r"$J$"]

fp_base = FeaturePipeline(
    ["mean", "std", "median", "skewness", "kurtosis"],
    voi_indices=[1],
    windows_ms=[(5.0, 29.0)],
)
x_obs_base = fp_base.transform(y_obs, fs=5000.0, times_ms=t_obs)[0]

t0 = time.perf_counter()
post_base, bank_base = sbi_train_online(
    net_template,
    prior,
    feature_pipeline=fp_base,
    n_sims=1200,
    chunk_size=128,
    estimator="NSF",
    ensemble_size=2,
    estimator_kwargs={"n_blocks": 4, "hidden_dims": (32, 32), "n_bins": 6},
    train_kwargs={
        "n_epochs": 80,
        "batch_size": 128,
        "learning_rate": 2e-3,
        "patience": 12,
    },
    seed=42,
    noise_seed=1337,
    simulation_length=100.0,
    monitors=[mon_tavg],
    state_abs_bound=1e4,
    backend="auto",
    return_bank=True,
)
res_base = infer_posterior(post_base, x_obs_base, n_samples=2000, seed=0)
evals_b, evecs_b = active_subspace(post_base, x_obs_base, n_samples=512, seed=0)
shrink_b, _ = shrinkage_zscore(
    res_base.samples[None, :, :], theta_true[None, :], prior.std
)

print(
    f"Baseline-only online SBI ({time.perf_counter() - t0:.2f}s) | "
    f"valid={bank_base.n_valid}/{bank_base.n_sims}"
)
print(
    f"  mean={np.round(res_base.posterior_mean, 3)}, "
    f"std={np.round(res_base.posterior_std, 3)}, "
    f"corr(eta, J)={np.corrcoef(res_base.samples.T)[0, 1]:.3f}"
)
print(f"  shrinkage={np.round(shrink_b[0], 3)}")
print(
    f"  active eigenvalues={np.round(evals_b, 2)}, "
    f"top eigenvector={np.round(evecs_b[:, 0], 3)}"
)

# %% [markdown]
# Notice the huge eigenvalue ratio ($\lambda_0 / \lambda_1 \gg 10$) and very low
# shrinkage on $J$: baseline $V$ tightly constrains $\eta$, leaving $J$ spread
# along a wide non-identifiable ridge.

# %% [markdown]
# ## 3. Break the Degeneracy with Evoked Windows & `n_peaks`
#
# Next we include pre-stimulus (`[5, 29] ms`), during-stimulus (`[30, 60] ms`),
# and post-stimulus (`[62, 100] ms`) windows together with `n_peaks` (catching
# the damped synchronization oscillations during and after switching).

# %%
fp_evoked = FeaturePipeline(
    ["mean", "std", "median", "skewness", "kurtosis", "n_peaks"],
    voi_indices=[1],
    windows_ms=[(5.0, 29.0), (30.0, 60.0), (62.0, 100.0)],
    peak_threshold=-0.5,
    peak_min_distance_ms=2.0,
)
x_obs_evoked = fp_evoked.transform(y_obs, fs=5000.0, times_ms=t_obs)[0]

t1 = time.perf_counter()
post_evoked, bank_evoked = sbi_train_online(
    net_template,
    prior,
    feature_pipeline=fp_evoked,
    n_sims=1200,
    chunk_size=128,
    estimator="NSF",
    ensemble_size=2,
    estimator_kwargs={"n_blocks": 4, "hidden_dims": (32, 32), "n_bins": 6},
    train_kwargs={
        "n_epochs": 80,
        "batch_size": 128,
        "learning_rate": 2e-3,
        "patience": 12,
    },
    seed=42,
    noise_seed=1337,
    simulation_length=100.0,
    monitors=[mon_tavg],
    state_abs_bound=1e4,
    backend="auto",
    return_bank=True,
)
res_evoked = infer_posterior(post_evoked, x_obs_evoked, n_samples=2000, seed=0)
shrink_e, _ = shrinkage_zscore(
    res_evoked.samples[None, :, :], theta_true[None, :], prior.std
)

print(
    f"Evoked online SBI ({time.perf_counter() - t1:.2f}s) | "
    f"features={bank_evoked.features.shape[1]}, valid={bank_evoked.n_valid}/{bank_evoked.n_sims}"
)
print(
    f"  mean={np.round(res_evoked.posterior_mean, 3)}, "
    f"std={np.round(res_evoked.posterior_std, 3)}, "
    f"truth={theta_true}"
)
print(f"  shrinkage={np.round(shrink_e[0], 3)}")

fig_pair, axes_pair = pairplot(
    res_base.samples,
    true_theta=theta_true,
    param_names=param_labels,
    color="C0",
    alpha=0.25,
)
pairplot(
    res_evoked.samples,
    true_theta=theta_true,
    param_names=param_labels,
    fig=fig_pair,
    axes=axes_pair,
    color="C1",
    alpha=0.40,
)
fig_pair.legend(
    [
        plt.Line2D([], [], color="C0", lw=2),
        plt.Line2D([], [], color="C1", lw=2),
        plt.Line2D([], [], color="C3", lw=1.6, ls="--"),
    ],
    ["Baseline only", "Evoked pre/during/post + peaks", "Ground truth"],
    loc="upper right",
    fontsize=8,
)
plt.show()
plt.close(fig_pair)

# %% [markdown]
# ## 4. Simulation-Based Calibration & Persistence Roundtrip
#
# We evaluate the evoked `AmortizedPosterior` on 120 held-out online draws,
# plot `calibration_plot`, and verify `.npz` / `.h5` persistence roundtrip inside
# a temporary directory.

# %%
bank_cal = sample_prior_predictive(
    net_template,
    prior,
    feature_pipeline=fp_evoked,
    n_sims=120,
    chunk_size=60,
    seed=999,
    noise_seed=888,
    simulation_length=100.0,
    monitors=[mon_tavg],
    state_abs_bound=1e4,
    backend="auto",
)
cal_report = evaluate_calibration(
    post_evoked,
    prior,
    bank_cal.theta,
    bank_cal.features,
    n_posterior_samples=150,
    levels=(0.5, 0.9),
    seed=1,
)
print("HPD coverage (50%, 90%):", np.round(cal_report.hpd_coverage, 3))
print("SBC KS p-values:", np.round(cal_report.ks_pvalues, 3))

fig_cal, _ = calibration_plot(cal_report, param_names=param_labels)
plt.show()
plt.close(fig_cal)

with tempfile.TemporaryDirectory() as tmpdir:
    for ext in (".npz", ".h5"):
        path = f"{tmpdir}/montbrio_evoked{ext}"
        post_evoked.save(path)
        reloaded = AmortizedPosterior.from_file(path)
        res_reloaded = infer_posterior(reloaded, x_obs_evoked, n_samples=2000, seed=0)
        np.testing.assert_allclose(res_reloaded.log_prob, res_evoked.log_prob, rtol=1e-6, atol=1e-6)
        print(f"Verified lossless roundtrip for {ext}: mean={np.round(res_reloaded.posterior_mean, 3)}")

print(f"\nTotal demo elapsed: {time.perf_counter() - t_demo_start:.2f}s")
