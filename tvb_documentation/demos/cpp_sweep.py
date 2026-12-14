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
# # Multithreaded Parameter Sweeps
#
# Exploring how synaptic coupling strength and intrinsic excitability govern
# collective neural-mass dynamics requires evaluating many parameter
# combinations across coupled brain subnetworks. Using TVB's `sweep()` API,
# parameter configurations are batched and integrated in
# parallel across C++ threads, returning both time series and summary data
# features.
#
# Here we couple two 8-node Montbrió–Pazó–Roxin populations (`A` $\to$ `B`),
# inspect discoverable sweep paths with `available_sweep_params()`, jointly
# vary inter-population coupling gain and excitability $\eta_A$, and quantify
# firing-rate amplitude and spectral power across the sweep.

# %%
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator.backend import available_sweep_params, has_cpp, sweep
from tvb.simulator.backend.cpp import features as feat
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, inter

if not has_cpp():
    raise RuntimeError("This demo requires the compiled C++ backend (has_cpp() == False).")

# %% [markdown]
# ## 1. Coupled Montbrió–Pazó–Roxin subnetworks
#
# Each subnetwork models a population of quadratic integrate-and-fire neurons
# via macroscopic firing rate $r$ ($\text{kHz}$) and mean membrane potential
# $V$. We connect subnetwork `A` to `B` with `inter()`, passing a dense
# weight matrix directly (automatically coerced to CSR). Calling
# `available_sweep_params(ns)` lists every valid coupling, model, and
# projection parameter key.

# %%
def make_subnet(name, n, dt=0.1):
    model = MontbrioPazoRoxin()
    model.configure()
    return Subnetwork(name=name, model=model, scheme=HeunDeterministic(dt=dt), nnodes=n)


n = 8
A = make_subnet("A", n)
B = make_subnet("B", n)
w = np.full((n, n), 0.01) - np.eye(n) * 0.01

proj = inter(
    A,
    B,
    source_cvar=0,
    target_cvar=0,
    weights=w,
    cv=1.0,
    dt=0.1,
    scale=2.0,
    coupling=Linear(),
)
ns = NetworkSet(subnets=[A, B], projections=[proj]).configure()

print("Available sweep parameters:", available_sweep_params(ns))

# %% [markdown]
# ## 2. Joint parameter sweep
#
# By default (`grid=False`), parameter arrays passed to `sweep()` are paired
# elementwise: passing 40 values for `coupling_scale` and 40 values for
# `A.eta` evaluates 40 coupled trajectories of 2,000 steps ($200\text{ ms}$ at
# $\Delta t = 0.1\text{ ms}$). Passing `grid=True` instead expands a full
# Cartesian product.

# %%
res = sweep(
    ns,
    2000,
    coupling_scale=np.linspace(0.2, 2.0, 40),
    **{"A.eta": np.linspace(-4.0, -2.0, 40)},
    workers=4,
)
print("backend:", res.backend)
print("sweep_values shape:", res.sweep_values.shape)
print("first 5 rows (coupling_scale, A.eta):")
print(res.sweep_values[:5])

# %% [markdown]
# ## 3. Inspecting upstream and downstream firing-rate trajectories
#
# `res.squeezed(subnet=...)` returns `(sweep, time, svar, node)` where
# `svar=0` is the population firing rate $r$ ($\text{kHz}$). Because `A.eta` and
# `coupling_scale` are co-swept, upstream `A` reflects the excitability-driven
# bifurcation around `A.eta ≈ -3.0` while downstream `B` shows the combined
# response of `A` driving `B` through `inter(A, B, ...)` scaled by `coupling_scale`.

# %%
tavg_A = res.squeezed(subnet="A")  # (40, 2000, 2, 8)
tavg_B = res.squeezed(subnet="B")  # (40, 2000, 2, 8)
mean_r_A = tavg_A[:, :, 0, :].mean(axis=(1, 2))
mean_r_B = tavg_B[:, :, 0, :].mean(axis=(1, 2))
scales = res.sweep_values[:, 0]
etas_A = res.sweep_values[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(etas_A, mean_r_A, "o-", ms=4, color="#1f77b4", label="upstream A mean r")
axes[0].set(
    xlabel="upstream excitability A.eta (co-swept with coupling_scale)",
    ylabel="mean firing rate r (kHz)",
    title="Upstream A: bifurcation across A.eta",
)
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(scales, mean_r_B, "s-", ms=4, color="#d62728", label="downstream B mean r")
axes[1].set(
    xlabel="inter-subnetwork coupling_scale (co-swept with A.eta)",
    ylabel="mean firing rate r (kHz)",
    title="Downstream B: driven by A via coupling_scale",
)
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Summary time-series features across the sweep
#
# `res.features(...)` computes statistical and spectral features across the
# time axis of each sweep member, returning `{feature: (sweep, node)}` arrays
# for both upstream `A` and downstream `B`.

# %%
feature_names = ["mean", "std", "rms", "zero_crossing", "entropy", "spectrum_auc"]
features_A = res.features(feature_names, fs=10.0, svar=0, subnet="A")
features_B = res.features(feature_names, fs=10.0, svar=0, subnet="B")
print("A features:", {k: np.asarray(v).shape for k, v in features_A.items()})
print("B features:", {k: np.asarray(v).shape for k, v in features_B.items()})

fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
for ax, xvals, feats, xlab, title in [
    (
        axes[0],
        etas_A,
        features_A,
        "upstream excitability A.eta (co-swept with coupling_scale)",
        "Upstream A: RMS & spectral AUC",
    ),
    (
        axes[1],
        scales,
        features_B,
        "inter-subnetwork coupling_scale (co-swept with A.eta)",
        "Downstream B: RMS & spectral AUC",
    ),
]:
    l1 = ax.plot(xvals, feats["rms"].mean(axis=1), "o-", ms=4, color="#1f77b4", label="RMS firing rate (kHz)")
    ax.set(xlabel=xlab, ylabel="RMS firing rate (kHz)", title=title)
    ax.grid(alpha=0.3)
    ax_auc = ax.twinx()
    l2 = ax_auc.plot(xvals, feats["spectrum_auc"].mean(axis=1), "s--", ms=4, color="#d62728", label="spectral AUC (a.u.)")
    ax_auc.set_ylabel("spectral AUC (a.u.)", color="#d62728")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Direct feature extraction on arbitrary time series
#
# `features.feature_table(ts, fs=...)` also summarizes any `(n_samples, n_nodes)`
# array directly using the built-in feature taxonomy.

# %%
ts = np.random.default_rng(0).standard_normal((500, 8))
print("feature table shape (nodes x features):", feat.feature_table(ts, fs=10.0).shape)
print("supported features:", sorted(feat.FEATURES))
