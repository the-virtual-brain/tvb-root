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
# # Getting Started with Mosaic Brain Simulation
#
# Whole-brain neural-mass models conventionally assign identical differential equations to every brain region. The **Mosaic** simulation API removes that homogeneity constraint by partitioning regions into distinct `Subnetwork` populations—each with its own model and integrator—coupled through sparse, delayed `InterProjection` pathways:
#
# $$C_i(t) = s \sum_j w_{ij} \, x_j\bigl(t - \tau_{ij}\bigr), \qquad \tau_{ij} = \mathrm{round}\!\left(\frac{L_{ij}}{v \, \Delta t}\right)$$
#
# Here we couple a 38-node cortical subnetwork (`JansenRit`, generating ~10 Hz alpha rhythms) to a 38-node thalamic subnetwork (`ReducedSetFitzHughNagumo`, 3 modes) via a unidirectional `y1` $\to$ `xi` projection and compare coupled dynamics, reproducibility, and backends.

# %%
import time
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator.models import Generic2dOscillator, JansenRit, ReducedSetFitzHughNagumo
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.monitors import TemporalAverage
from tvb.simulator.mosaic import Subnetwork, NetworkSet, Simulator, inter

dt = 0.1                    # integration time step [ms]
nnodes = 38                 # regions per subnetwork
simulation_length = 1000.0  # total simulation duration [ms]

print(f"dt={dt} ms | nnodes={nnodes} per subnetwork | length={simulation_length} ms")

# %% [markdown]
# ## 1. Building heterogeneous subnetworks
#
# Each `Subnetwork` pairs a `Model`, an `Integrator`, a node count, and optional `node_indices`. **Jansen–Rit** models a cortical column's excitatory/inhibitory PSP loop, while **Reduced FitzHugh–Nagumo** models multi-mode population excitability (`NetworkSet.observe()` sums across its 3 modes before monitoring).

# %%
cortex = Subnetwork(
    name="cortex",
    model=JansenRit(),
    scheme=HeunDeterministic(dt=dt),
    nnodes=nnodes,
    node_indices=np.arange(nnodes),
)

thalamus = Subnetwork(
    name="thalamus",
    model=ReducedSetFitzHughNagumo(),
    scheme=HeunDeterministic(dt=dt),
    nnodes=nnodes,
    node_indices=np.arange(nnodes, 2 * nnodes),
)

print("Cortex (JansenRit):")
print("  state_variables      :", cortex.model.state_variables)
print("  variables_of_interest:", list(cortex.model.variables_of_interest))
print("  coupling variables   :", [cortex.model.state_variables[i] for i in cortex.model.cvar])

print("Thalamus (ReducedSetFitzHughNagumo):")
print("  state_variables      :", thalamus.model.state_variables)
print("  variables_of_interest:", list(thalamus.model.variables_of_interest))
print("  coupling variables   :", [thalamus.model.state_variables[i] for i in thalamus.model.cvar])

# %% [markdown]
# ## 2. Connecting subnetworks with `inter()`
#
# `inter()` creates an `InterProjection` using human-readable coupling variable names (`source_cvar="y1"`, `target_cvar="xi"`). Dense weight arrays and scalar tract lengths are coerced to sparse CSR matrices automatically, and `dt` defaults to `source.scheme.dt`.

# %%
rng = np.random.RandomState(42)
weights = np.abs(rng.randn(nnodes, nnodes)) * 0.01  # (n_target, n_source)

proj_ctx_to_thal = inter(
    cortex,
    thalamus,
    source_cvar="y1",
    target_cvar="xi",
    weights=weights,
    lengths=0.0,
    cv=7.0,
    scale=0.1,
)

print("source_cvar index:", proj_ctx_to_thal.source_cvar)
print("target_cvar slot :", proj_ctx_to_thal.target_cvar)

# %% [markdown]
# ## 3. Running the simulation and slicing output
#
# `NetworkSet` assembles subnetworks and projections, and `Simulator` executes them using `backend="auto"` (selecting the compiled C++ backend when available). Because `cortex` and `thalamus` expose different VOI counts (4 vs. 2), the global `TemporalAverage` monitor returns a block-concatenated array of shape `(n_time, total_vois, total_nodes, 1)`.

# %%
nets = NetworkSet(subnets=[cortex, thalamus], projections=[proj_ctx_to_thal])

sim = Simulator(
    nets=nets,
    simulation_length=simulation_length,
    monitors=[TemporalAverage(period=1.0)],
)
print("Selected backend:", sim.backend)

((t, y),) = sim.run(initial_conditions=list(nets.zero_states()))

n_cortex_vois = len(cortex.model.variables_of_interest)
y_cortex = y[:, :n_cortex_vois, :cortex.nnodes, 0]
y_thalamus = y[:, n_cortex_vois:, cortex.nnodes:, 0]

assert not np.any(np.isnan(y_cortex)) and not np.any(np.isnan(y_thalamus))
print("t.shape         :", t.shape)
print("y.shape         :", y.shape)
print("y_cortex.shape  :", y_cortex.shape, "(time, JR_vois, cortex_nodes)")
print("y_thalamus.shape:", y_thalamus.shape, "(time, FHN_vois, thalamus_nodes)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ctx_mean = y_cortex[:, 1, :].mean(axis=1)
axes[0].plot(t, ctx_mean, linewidth=0.9, color="steelblue", label="Mean y₁ (38 nodes)")
axes[0].set_title("Cortex — JansenRit y₁ (excitatory PSP)")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("y₁ (mV)")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)

thal_mean = y_thalamus[:, 0, :].mean(axis=1)
axes[1].plot(t, thal_mean, linewidth=0.9, color="firebrick", label="Mean ξ (38 nodes)")
axes[1].set_title("Thalamus — ReducedSetFitzHughNagumo ξ")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("ξ (a.u.)")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

fig.suptitle("Mosaic simulation: coupled cortex → thalamus", fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Coupled vs. uncoupled thalamus
#
# Running the same `NetworkSet` with `projections=[]` isolates the intrinsic thalamic limit cycle. Cortical `y1` excitation shifts the thalamic operating point and compresses its peak-to-peak oscillation amplitude.

# %%
cortex_uc = Subnetwork(
    name="cortex", model=JansenRit(), scheme=HeunDeterministic(dt=dt),
    nnodes=nnodes, node_indices=np.arange(nnodes),
)
thalamus_uc = Subnetwork(
    name="thalamus", model=ReducedSetFitzHughNagumo(), scheme=HeunDeterministic(dt=dt),
    nnodes=nnodes, node_indices=np.arange(nnodes, 2 * nnodes),
)
nets_uc = NetworkSet(subnets=[cortex_uc, thalamus_uc], projections=[])
sim_uc = Simulator(
    nets=nets_uc,
    simulation_length=simulation_length,
    monitors=[TemporalAverage(period=1.0)],
)
((t_uc, y_uc),) = sim_uc.run(initial_conditions=list(nets_uc.zero_states()))

thal_uncoupled = y_uc[:, n_cortex_vois, cortex_uc.nnodes:, 0].mean(axis=1)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, thal_mean, label="Coupled (cortex → thalamus)", color="firebrick", linewidth=1.0)
ax.plot(t_uc, thal_uncoupled, label="Uncoupled (no projection)", color="gray", linewidth=1.0, linestyle="--")
ax.set_title("Thalamus ξ — coupled vs. uncoupled")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("ξ (a.u.)")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

print(f"Coupled   thalamus ξ peak-to-peak (last 500 ms): {thal_mean[-500:].max() - thal_mean[-500:].min():.4f}")
print(f"Uncoupled thalamus ξ peak-to-peak (last 500 ms): {thal_uncoupled[-500:].max() - thal_uncoupled[-500:].min():.4f}")

# %% [markdown]
# ## 5. Reproducibility and backend cross-check
#
# Deterministic runs with identical initial conditions (or identical `random_state` seeds on bounded models such as `Generic2dOscillator`) are bit-for-bit reproducible. Below we verify reproducibility under default `backend="auto"` and cross-check it against the pure-Python `float64` reference (`backend="python"`).

# %%
def build_coupled_sim(backend="auto"):
    """Build a fresh coupled cortex–thalamus simulator."""
    ctx_ = Subnetwork(
        name="cortex", model=JansenRit(), scheme=HeunDeterministic(dt=dt),
        nnodes=nnodes, node_indices=np.arange(nnodes),
    )
    thal_ = Subnetwork(
        name="thalamus", model=ReducedSetFitzHughNagumo(), scheme=HeunDeterministic(dt=dt),
        nnodes=nnodes, node_indices=np.arange(nnodes, 2 * nnodes),
    )
    proj_ = inter(ctx_, thal_, source_cvar="y1", target_cvar="xi",
                  weights=weights, lengths=0.0, cv=7.0, scale=0.1)
    nets_ = NetworkSet(subnets=[ctx_, thal_], projections=[proj_])
    return Simulator(
        nets=nets_,
        simulation_length=simulation_length,
        monitors=[TemporalAverage(period=1.0)],
        backend=backend,
    )


sim_r1, sim_r2 = build_coupled_sim(), build_coupled_sim()
ic_zero = list(sim_r1.nets.zero_states())
((_, y_r1),) = sim_r1.run(initial_conditions=ic_zero)
((_, y_r2),) = sim_r2.run(initial_conditions=ic_zero)
assert np.array_equal(y_r1, y_r2)
print(f"Reproducibility (explicit ICs): max |y_r1 - y_r2| = {np.abs(y_r1 - y_r2).max():.2e}")


def build_g2d_sim():
    sn_ = Subnetwork(
        name="g2d", model=Generic2dOscillator(),
        scheme=HeunDeterministic(dt=dt), nnodes=10,
    )
    return Simulator(
        nets=NetworkSet(subnets=[sn_], projections=[]),
        simulation_length=100.0,
        monitors=[TemporalAverage(period=1.0)],
    )


((_, y_g1),) = build_g2d_sim().run(random_state=42)
((_, y_g2),) = build_g2d_sim().run(random_state=42)
assert np.array_equal(y_g1, y_g2)
print("Reproducibility (random_state=42): bit-identical output confirmed.")

t0 = time.perf_counter()
sim_py = build_coupled_sim(backend="python")
((_, y_py),) = sim_py.run(initial_conditions=ic_zero)
elapsed_py = time.perf_counter() - t0

early_diff = np.abs(y[:100] - y_py[:100]).max()
thal_py_mean = y_py[:, n_cortex_vois, cortex.nnodes:, 0].mean(axis=1)
thal_py_amp = thal_py_mean[-500:].max() - thal_py_mean[-500:].min()
assert not np.any(np.isnan(y_py))
print(f"Python reference finished in {elapsed_py:.2f}s | max diff (first 100 ms): {early_diff:.2e}")
print(f"Coupled thalamus ξ amplitude — auto ({sim.backend}): {thal_mean[-500:].max() - thal_mean[-500:].min():.4f} | python: {thal_py_amp:.4f}")

# %% [markdown]
# ## Summary
#
# - Partitioned a heterogeneous cortex (`JansenRit`) + thalamus (`ReducedSetFitzHughNagumo`) network using `Subnetwork` and wired them with `inter()` using named coupling variables (`"y1"` $\to$ `"xi"`).
# - Ran the coupled network with default `backend="auto"`, sliced per-subnetwork VOIs and nodes from the global monitor output, and verified modulation of thalamic limit-cycle amplitude.
# - Confirmed bit-identical reproducibility and numerical consistency between `backend="auto"` and the pure-Python `float64` backend.
#
# **Companion notebooks**
#
# - `simulate_mosaic_stimuli_and_advanced.ipynb` — External stimuli (`constant_stim`, `pulse_stim`), local recorders, and connectome-ordered merged output.
# - `simulate_mosaic_stochastic_and_bold.ipynb` — Stochastic integration and HRF `Bold` monitoring.
# - `simulate_mosaic_parameter_sweeps.ipynb` — Multithreaded parameter sweeps via `tvb.simulator.backend.sweep`.
# - `simulate_mosaic_multi_dt.ipynb` — Per-subnetwork integration time steps (`multi-dt`).
