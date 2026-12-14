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
# # Stochastic Integration and BOLD Monitoring in Mosaic Networks
#
# Biological neural populations experience continuous synaptic noise and are often observed indirectly via fMRI hemodynamic fluctuations. Under stochastic integration, each subnetwork integrates a Langevin SDE with diffusion $D = \sigma$ alongside an HRF-convolved `Bold` monitor:
#
# $$\mathrm{d}x = f(x, c)\,\mathrm{d}t + \sqrt{2 D}\,\mathrm{d}W_t, \qquad y_{\text{BOLD}}(t) = (h * z)(t)$$
#
# Here we couple a 38-node `JansenRit` cortical subnetwork bidirectionally with a 38-node `Generic2dOscillator` thalamic subnetwork under `HeunStochastic` integration, and simultaneously record `TemporalAverage` neural traces and 2 s `Bold` volumes over a 20 s simulation (for the nonlinear regional Balloon–Windkessel ODE monitor, see `cpp_balloon_windkessel.ipynb`).

# %%
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator.models import JansenRit, Generic2dOscillator
from tvb.simulator.integrators import HeunStochastic, noise
from tvb.simulator.monitors import TemporalAverage, Bold
from tvb.simulator.mosaic import Subnetwork, NetworkSet, Simulator, inter

# %% [markdown]
# ## 1. Stochastic integration parameters
#
# Both subnetworks share `dt = 0.1` ms over `simulation_length = 20000.0` ms (20 s), yielding 10 `Bold` samples at `period = 2000.0` ms. Each subnetwork receives its own `HeunStochastic` integrator instance with small additive noise variance $\sigma = \text{noise\_amplitude}^2 / 2$.

# %%
dt = 0.1
nnodes = 38
simulation_length = 20000.0
noise_amplitude = 0.0001
sigma = np.array([(noise_amplitude ** 2) / 2])

scheme_ctx = HeunStochastic(dt=dt, noise=noise.Additive(nsig=sigma))
scheme_thal = HeunStochastic(dt=dt, noise=noise.Additive(nsig=sigma))

print(f"dt = {dt} ms | noise sigma = {sigma[0]:.2e} | length = {simulation_length} ms")

# %% [markdown]
# ## 2. Subnetworks and bidirectional `inter()` projections
#
# We select `("y0", "y1")` on cortex (`JansenRit`) and `("V",)` on thalamus (`Generic2dOscillator`), giving 3 concatenated VOIs overall (`y0`, `y1`, `V`), and connect them bidirectionally (`"y1"` $\leftrightarrow$ `"V"`) via `inter()` using dense weights and scalar `lengths=0.0`.

# %%
cortex = Subnetwork(
    name="cortex",
    model=JansenRit(variables_of_interest=("y0", "y1")),
    scheme=scheme_ctx,
    nnodes=nnodes,
    node_indices=np.arange(nnodes),
)

thalamus = Subnetwork(
    name="thalamus",
    model=Generic2dOscillator(variables_of_interest=("V",)),
    scheme=scheme_thal,
    nnodes=nnodes,
    node_indices=np.arange(nnodes, 2 * nnodes),
)

rng = np.random.RandomState(42)
weights = np.abs(rng.randn(nnodes, nnodes)) * 0.01

proj_ctx_thal = inter(
    cortex, thalamus, source_cvar="y1", target_cvar="V",
    weights=weights, lengths=0.0, cv=1.0, scale=1e-3,
)
proj_thal_ctx = inter(
    thalamus, cortex, source_cvar="V", target_cvar="y1",
    weights=weights, lengths=0.0, cv=1.0, scale=1e-3,
)

print("Cortex   VOIs:", list(cortex.model.variables_of_interest))
print("Thalamus VOIs:", list(thalamus.model.variables_of_interest))

# %% [markdown]
# ## 3. Running with `TemporalAverage` and `Bold` monitors
#
# `Simulator` automatically configures each subnetwork's noise stream, initializes the `Bold` HRF kernel, and executes with default `backend="auto"`.

# %%
nets = NetworkSet(
    subnets=[cortex, thalamus],
    projections=[proj_ctx_thal, proj_thal_ctx],
)

sim = Simulator(
    nets=nets,
    simulation_length=simulation_length,
    monitors=[TemporalAverage(period=10.0), Bold(period=2000.0)],
)
print("Selected backend:", sim.backend)

(t_tavg, y_tavg), (t_bold, y_bold) = sim.run(random_state=42)

print(f"TemporalAverage -> t: {t_tavg.shape}, y: {y_tavg.shape}")
print(f"BOLD            -> t: {t_bold.shape}, y: {y_bold.shape}")

for label, arr in [("TemporalAverage", y_tavg), ("BOLD", y_bold)]:
    n_nan, n_inf = int(np.isnan(arr).sum()), int(np.isinf(arr).sum())
    print(f"{label:16s} NaN={n_nan} Inf={n_inf} range=[{arr.min():.4f}, {arr.max():.4f}]")
    assert n_nan == 0 and n_inf == 0

# %% [markdown]
# ## 4. Neural time series

# %%
n_ctx_vois = len(cortex.model.variables_of_interest)
y_ctx = y_tavg[:, :n_ctx_vois, :cortex.nnodes, 0]
y_thal = y_tavg[:, n_ctx_vois:, cortex.nnodes:, 0]

fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)

ctx_mean = y_ctx[:, 1, :].mean(axis=1)
axes[0].plot(t_tavg / 1000.0, ctx_mean, linewidth=0.8, color="steelblue", label="Cortex y₁ (mean over 38 nodes)")
axes[0].set_ylabel("y₁ (mV)")
axes[0].set_title("Cortex — JansenRit y₁ (excitatory PSP)")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)

thal_mean = y_thal[:, 0, :].mean(axis=1)
axes[1].plot(t_tavg / 1000.0, thal_mean, linewidth=0.8, color="firebrick", label="Thalamus V (mean over 38 nodes)")
axes[1].set_ylabel("V (a.u.)")
axes[1].set_xlabel("Time (s)")
axes[1].set_title("Thalamus — Generic2dOscillator V")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

fig.suptitle("Stochastic mosaic simulation — neural time series (20 s)", fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Simulated BOLD signal

# %%
bold_ctx = y_bold[:, :n_ctx_vois, :cortex.nnodes, 0]
bold_thal = y_bold[:, n_ctx_vois:, cortex.nnodes:, 0]

fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)

axes[0].plot(
    t_bold / 1000.0, bold_ctx[:, 1, :].mean(axis=1),
    "o-", linewidth=1.5, markersize=4, color="steelblue", label="Cortex BOLD (y₁)",
)
axes[0].set_ylabel("BOLD (a.u.)")
axes[0].set_title("Cortex BOLD — JansenRit y₁ (mean over 38 nodes)")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)

axes[1].plot(
    t_bold / 1000.0, bold_thal[:, 0, :].mean(axis=1),
    "o-", linewidth=1.5, markersize=4, color="firebrick", label="Thalamus BOLD (V)",
)
axes[1].set_ylabel("BOLD (a.u.)")
axes[1].set_xlabel("Time (s)")
axes[1].set_title("Thalamus BOLD — Generic2dOscillator V (mean over 38 nodes)")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

fig.suptitle("Simulated HRF-convolved BOLD signal (TR = 2 s)", fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Node-level variability under stochastic drive
#
# Additive Wiener noise drives independent fluctuations across cortical nodes around the mean alpha rhythm.

# %%
fig, ax = plt.subplots(figsize=(11, 4))

colors = plt.cm.tab10(np.linspace(0, 1, 10))
for i in range(10):
    ax.plot(
        t_tavg / 1000.0,
        y_ctx[:, 1, i],
        linewidth=0.6,
        alpha=0.75,
        color=colors[i],
        label=f"Node {i}" if i < 5 else None,
    )

ax.set_xlabel("Time (s)")
ax.set_ylabel("y₁ (mV)")
ax.set_title("Cortex — individual node traces under stochastic noise")
ax.legend(fontsize=8, loc="upper right", ncol=2)
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Summary
#
# - Configured independent `HeunStochastic` integrators with additive noise across a bidirectional `JansenRit` $\leftrightarrow$ `Generic2dOscillator` mosaic network using `inter()`.
# - Recorded simultaneous 10 ms `TemporalAverage` neural activity and 2 s HRF-convolved `Bold` responses via `Simulator` (`backend="auto"`), confirming bounded finite outputs and inter-node stochastic variability.
#
# **Companion notebooks**
#
# - `simulate_mosaic_getting_started.ipynb` — Subnetworks, `inter()`, and backend cross-checks.
# - `simulate_mosaic_stimuli_and_advanced.ipynb` — External stimuli, local recorders, and connectome-ordered output.
# - `simulate_mosaic_parameter_sweeps.ipynb` — Multithreaded parameter sweeps.
# - `simulate_mosaic_multi_dt.ipynb` — Per-subnetwork integration time steps (`multi-dt`).
# - `cpp_balloon_windkessel.ipynb` — Nonlinear regional Balloon–Windkessel ODE monitor.
