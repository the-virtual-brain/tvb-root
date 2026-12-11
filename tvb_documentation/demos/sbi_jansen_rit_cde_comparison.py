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
# # Stochastic Jansen–Rit CDE Comparison (MDN, MAF, NSF, AttnMAF)
#
# This notebook compares all four native C++17 Conditional Density Estimator
# (CDE) architectures in `tvb.inference` on a stochastic Mosaic `JansenRit`
# cortical column sweeping `(jr.A, jr.B, jr.nsig)` online via
# `sample_prior_predictive`:
#
# 1. **MDN** — Mixture Density Network with Cholesky-factored full precision.
# 2. **MAF** — Masked Autoregressive Flow with permuted MADE blocks.
# 3. **NSF** — Rational-Quadratic Neural Spline Flow.
# 4. **AttnMAF** — Self-attention Transformer encoder over `stft_tokens`
#    (time–frequency tokens), comparing **softmax** vs. **linear** (`ELU + 1`)
#    attention.
#
# We compare training runtime, best validation negative log-likelihood,
# held-out test `log_prob`, joint HPD coverage, and `sbc_histogram` uniformity.

# %%
import time
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np

from tvb.inference import (
    NPE,
    BoxUniform,
    FeaturePipeline,
    hpd_coverage,
    pairplot,
    sample_prior_predictive,
    sbc_histogram,
    sbc_ranks,
    shrinkage_zscore,
)
from tvb.simulator import integrators, models, monitors, mosaic, noise

t_demo_start = time.perf_counter()

# %% [markdown]
# ## 1. Stochastic Mosaic Jansen–Rit Setup & Online Simulation Banks
#
# We build a single-node `JansenRit` subnetwork recording `("y0", "y1", "y2")`
# with `HeunStochastic` integration (`dt = 0.5 ms`) and sweep synaptic gains
# `jr.A`, `jr.B`, and additive stochastic noise diffusion `jr.nsig`.
#
# Because `sample_prior_predictive` keys its Philox4x32 RNG deterministically on
# `(seed, noise_seed)`, generating the summary-feature bank (`fp_vec`) and the
# STFT time–frequency token bank (`fp_tok`) yields **bit-identical** parameter
# draws `theta` without storing raw traces.

# %%
sn = mosaic.Subnetwork(
    name="jr",
    model=models.JansenRit(
        variables_of_interest=("y0", "y1", "y2"),
        p_min=np.array([0.22]),
        p_max=np.array([0.22]),
    ),
    nnodes=1,
    node_indices=np.array([0]),
    scheme=integrators.HeunStochastic(
        dt=0.5, noise=noise.Additive(nsig=np.array([0.05]))
    ),
)
net = mosaic.NetworkSet(subnets=[sn]).configure()
mon = monitors.TemporalAverage(period=2.0)  # fs = 500 Hz

prior = BoxUniform(
    [2.7, 18.0, 0.02],
    [4.5, 28.0, 0.6],
    names=["jr.A", "jr.B", "jr.nsig"],
)
param_labels = [r"$A$", r"$B$", r"$D_{\mathrm{noise}}$"]

fp_vec = FeaturePipeline(
    ["mean", "std", "rms", "zero_crossing", "spectrum_auc", "spectrum_stats", "n_peaks"],
    burn_in_ms=200.0,
    peak_threshold=0.0,
    peak_min_distance_ms=20.0,
)
fp_tok = FeaturePipeline(
    ["stft_tokens"],
    burn_in_ms=200.0,
    stft_win_samples=64,
    stft_hop_samples=32,
    stft_f_max_hz=60.0,
)

t_sim = time.perf_counter()
bank_vec = sample_prior_predictive(
    net,
    prior,
    feature_pipeline=fp_vec,
    n_sims=1200,
    chunk_size=128,
    seed=42,
    noise_seed=1337,
    simulation_length=1200.0,
    monitors=[mon],
    backend="auto",
)
bank_tok = sample_prior_predictive(
    net,
    prior,
    feature_pipeline=fp_tok,
    n_sims=1200,
    chunk_size=128,
    seed=42,
    noise_seed=1337,
    simulation_length=1200.0,
    monitors=[mon],
    backend="auto",
)
test_vec = sample_prior_predictive(
    net,
    prior,
    feature_pipeline=fp_vec,
    n_sims=150,
    chunk_size=75,
    seed=999,
    noise_seed=777,
    simulation_length=1200.0,
    monitors=[mon],
    backend="auto",
)
test_tok = sample_prior_predictive(
    net,
    prior,
    feature_pipeline=fp_tok,
    n_sims=150,
    chunk_size=75,
    seed=999,
    noise_seed=777,
    simulation_length=1200.0,
    monitors=[mon],
    backend="auto",
)
assert np.array_equal(bank_vec.theta, bank_tok.theta)
print(
    f"Online MC complete in {time.perf_counter() - t_sim:.2f}s | "
    f"vec={bank_vec.features.shape}, tok={bank_tok.features.shape}"
)

# %% [markdown]
# ## 2. Train & Benchmark All 4 C++17 CDE Architectures
#
# We train `MDN`, `MAF`, `NSF` on the 27-D summary feature vector and `AttnMAF`
# (comparing `attn_type="softmax"` vs. `attn_type="linear"`) directly on the
# `(14, 24)` `stft_tokens` sequence.

# %%
configs = [
    (
        "MDN",
        "MDN",
        {"n_components": 6, "hidden_dims": (32, 32)},
        bank_vec,
        test_vec,
    ),
    (
        "MAF",
        "MAF",
        {"n_blocks": 5, "hidden_dims": (32, 32), "context_units": 16},
        bank_vec,
        test_vec,
    ),
    (
        "NSF",
        "NSF",
        {"n_blocks": 4, "hidden_dims": (32, 32), "context_units": 16, "n_bins": 8},
        bank_vec,
        test_vec,
    ),
    (
        "AttnMAF-softmax",
        "AttnMAF",
        {
            "d_model": 16,
            "n_heads": 2,
            "enc_blocks": 2,
            "flow_blocks": 3,
            "hidden_dims": (24, 24),
            "attn_type": "softmax",
        },
        bank_tok,
        test_tok,
    ),
    (
        "AttnMAF-linear",
        "AttnMAF",
        {
            "d_model": 16,
            "n_heads": 2,
            "enc_blocks": 2,
            "flow_blocks": 3,
            "hidden_dims": (24, 24),
            "attn_type": "linear",
        },
        bank_tok,
        test_tok,
    ),
]

results = {}
print(
    f"{'Estimator':16s} | {'Train(s)':>8s} | {'BestVal':>8s} | "
    f"{'TestLP':>8s} | {'HPD 50%':>7s} | {'HPD 90%':>7s}"
)
print("-" * 68)

for label, kind, kw, b_tr, b_te in configs:
    ts = time.perf_counter()
    npe = NPE(kind, estimator_kwargs=kw, backend="auto")
    npe.fit(
        prior,
        b_tr.theta,
        b_tr.features,
        n_epochs=80,
        batch_size=64,
        learning_rate=2e-3,
        patience=12,
        seed=7,
    )
    train_dt = time.perf_counter() - ts
    val_hist = npe.val_loss_histories[0]
    best_val = float(np.min(val_hist))
    test_lp = float(np.mean(npe.log_prob(b_te.theta, b_te.features)))
    cov = hpd_coverage(
        npe, b_te.theta, b_te.features, levels=(0.5, 0.9), n_samples=150, seed=1
    )
    ranks = sbc_ranks(
        npe, b_te.theta, b_te.features, n_posterior_samples=149, seed=1
    )
    samples_te = npe.sample(b_te.features, n_samples=150, seed=1)
    sh, _ = shrinkage_zscore(samples_te, b_te.theta, prior.std)
    results[label] = {
        "npe": npe,
        "train_s": train_dt,
        "val_hist": val_hist,
        "best_val": best_val,
        "test_lp": test_lp,
        "hpd": cov,
        "ranks": ranks,
        "shrink": sh.mean(axis=0),
        "test_bank": b_te,
    }
    print(
        f"{label:16s} | {train_dt:8.2f} | {best_val:8.3f} | "
        f"{test_lp:8.3f} | {cov[0]:7.3f} | {cov[1]:7.3f}"
    )

# %% [markdown]
# ## 3. Validation Convergence, SBC Rank Uniformity & Posterior Pairplot
#
# We compare validation loss trajectories across all five models, display SBC
# rank uniformity (`sbc_histogram`) for `NSF`, `AttnMAF-softmax`, and
# `AttnMAF-linear`, and inspect a single held-out posterior with `pairplot`.

# %%
fig_loss, ax_loss = plt.subplots(figsize=(7.5, 3.6))
for label, res in results.items():
    vh = res["val_hist"]
    ax_loss.plot(np.arange(1, vh.size + 1), vh, lw=1.6, label=label)
ax_loss.set_xlabel("Validation check (epoch)")
ax_loss.set_ylabel("Validation NLL (standardized)")
ax_loss.set_title("Validation NLL convergence across all 4 CDE architectures")
ax_loss.legend(loc="best", fontsize=8)
fig_loss.tight_layout()
plt.show()
plt.close(fig_loss)

# %%
compare_labels = ["NSF", "AttnMAF-softmax", "AttnMAF-linear"]
fig_sbc, axes_sbc = plt.subplots(
    len(compare_labels), 3, figsize=(10.5, 7.0), sharex=True, sharey=True
)
for row_idx, label in enumerate(compare_labels):
    sbc_histogram(
        results[label]["ranks"],
        n_posterior_samples=149,
        n_bins=10,
        ax=axes_sbc[row_idx],
        param_names=[f"{label}: {p}" for p in param_labels],
        color=f"C{row_idx}",
    )
fig_sbc.suptitle("SBC Rank Histograms (99% binomial uniformity band shaded)", fontsize=11)
fig_sbc.tight_layout()
plt.show()
plt.close(fig_sbc)

# %%
obs_idx = 0
samp_nsf = results["NSF"]["npe"].sample(test_vec.features[obs_idx], n_samples=1500, seed=3)
fig_pp, _ = pairplot(
    samp_nsf,
    true_theta=test_vec.theta[obs_idx],
    param_names=param_labels,
    color="C2",
)
fig_pp.suptitle("Jansen–Rit Posterior Sample Pairplot (NSF)", fontsize=11, y=1.01)
plt.show()
plt.close(fig_pp)

print(f"\nTotal demo elapsed: {time.perf_counter() - t_demo_start:.2f}s")
