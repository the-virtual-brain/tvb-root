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
# # Mosaic Parameter Sweeps — Tuning a Multi-Subnetwork Model
#
# Parameter sweeps evaluate how network dynamics depend on coupling, model, or stimulus parameters across many independent trajectories in parallel. Using `tvb.simulator.backend.sweep`, a single `NetworkSet` can be batched and executed across worker threads to evaluate linear coupling $c(x) = a \, x + b$ over a grid of gain values $a$.
#
# Here we partition the 76-region TVB connectome into a 68-node cortical `JansenRit` subnetwork and an 8-node thalamic `JansenRit` subnetwork, inspect discoverable parameter paths via `available_sweep_params`, sweep the inter-subnetwork `coupling_scale`, and verify bit-exact multi-threaded parallelism.

# %%
import time
import numpy as np
import matplotlib.pyplot as plt

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models import JansenRit
from tvb.simulator.mosaic import Subnetwork, NetworkSet, intra, inter, coupling
from tvb.simulator.backend import available_sweep_params, has_cpp, sweep

if not has_cpp():
    raise RuntimeError("This demo requires the compiled C++ backend (has_cpp() == False).")

DT = 0.1       # integration time step [ms]
NSTEP = 5000   # 500 ms per sweep point (~5 alpha cycles)

conn = Connectivity.from_file("connectivity_76.zip")
# Row-sum normalize so recurrent linear corticothalamic feedback stays bounded
conn.weights = conn.weights / np.max(conn.weights.sum(axis=1))
conn.configure()

N_CORTEX = 68
N_TOTAL = conn.number_of_regions
N_THALAMUS = N_TOTAL - N_CORTEX

# %% [markdown]
# ## 1. Building the cortex–thalamus `NetworkSet`
#
# - **Cortex** (68 nodes): intra-subnetwork connectivity extracted from `conn` via `intra(..., connectivity=conn)` with `Linear(a=0.03)` coupling.
# - **Thalamus** (8 nodes): driven by cortical `y1` excitatory output via `c2t` (`Linear(a=0.01)`), returning thalamocortical feedback via `t2c` (`scale=0.1`).
# - **Inter-projections**: `inter(ctx, thal, ...)` and `inter(thal, ctx, ...)` use each subnetwork's `node_indices` automatically and inherit `dt` from the source subnetwork. Because only `c2t` carries a `Linear` coupling function, `coupling_scale` unambiguously sweeps `c2t`'s gain `a` while thalamocortical feedback modulates cortex in turn.

# %%
ctx = Subnetwork(
    name="cortex",
    model=JansenRit(),
    scheme=HeunDeterministic(dt=DT),
    nnodes=N_CORTEX,
    node_indices=np.arange(N_CORTEX),
)
ctx.projections = [
    intra(ctx, 0, 0, connectivity=conn, cv=1.0, coupling=coupling.Linear(a=0.03))
]

thal = Subnetwork(
    name="thalamus",
    model=JansenRit(),
    scheme=HeunDeterministic(dt=DT),
    nnodes=N_THALAMUS,
    node_indices=np.arange(N_CORTEX, N_TOTAL),
)

c2t = inter(
    ctx,
    thal,
    source_cvar="y1",
    target_cvar="y1",
    connectivity=conn,
    cv=1.0,
    coupling=coupling.Linear(a=0.01),
)
t2c = inter(
    thal,
    ctx,
    source_cvar="y1",
    target_cvar="y1",
    connectivity=conn,
    cv=1.0,
    scale=0.1,
)

ns = NetworkSet(subnets=[ctx, thal], projections=[c2t, t2c]).configure()

avail = available_sweep_params(ns)
print(f"Cortex:   {ctx.nnodes} nodes | VOIs: {list(ctx.model.variables_of_interest)}")
print(f"Thalamus: {thal.nnodes} nodes | VOIs: {list(thal.model.variables_of_interest)}")
print(f"Inter-projections: {c2t.source.name} -> {c2t.target.name} {c2t.weights.shape}, {t2c.source.name} -> {t2c.target.name} {t2c.weights.shape}")
print("Coupling sweep aliases:", avail["coupling"])
print("Projection parameters :", avail["projection"])

# %% [markdown]
# ## 2. Sweeping inter-subnetwork coupling strength
#
# Passing `coupling_scale=sweep_vals` to `sweep()` targets parameter `a` on the inter-subnetwork `Linear` coupling function across 20 values in `[0.002, 0.1]`.

# %%
sweep_vals = np.linspace(0.002, 0.1, 20, dtype=np.float32)

t0 = time.perf_counter()
result = sweep(ns, NSTEP, coupling_scale=sweep_vals, n_workers=1)
elapsed = time.perf_counter() - t0

print(f"Sequential sweep: {elapsed:.2f}s ({len(sweep_vals)} sweeps x {NSTEP} steps)")
print(f"Backend: {result.backend}")
for name, arr in result.tavg.items():
    print(f"  tavg['{name}'] shape={arr.shape}, mean={np.mean(arr):.4f}, NaN={np.any(np.isnan(arr))}")

# %% [markdown]
# ## 3. Visualizing mean activity and response amplitude

# %%
ctx_mean = result.tavg["cortex"].mean(axis=(1, 3)).squeeze(-1)     # (n_sweeps, n_voi)
thal_mean = result.tavg["thalamus"].mean(axis=(1, 3)).squeeze(-1)  # (n_sweeps, n_voi)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(sweep_vals, ctx_mean[:, 1], "o-", color="#1f77b4", linewidth=2, label="Cortex y₁ (mean)")
axes[0].set_xlabel("Coupling strength a (a.u.)")
axes[0].set_ylabel("Mean y₁ (mV)")
axes[0].set_title("Cortex (JansenRit, thalamocortical feedback)")
axes[0].legend(loc="best")
axes[0].grid(True, alpha=0.3)

axes[1].plot(sweep_vals, thal_mean[:, 0], "o-", color="#d62728", linewidth=2, label="Thalamus y₀ (mean)")
axes[1].set_xlabel("Coupling strength a (a.u.)")
axes[1].set_ylabel("Mean y₀ (mV)")
axes[1].set_title("Thalamus (JansenRit, cortical-driven)")
axes[1].legend(loc="best")
axes[1].grid(True, alpha=0.3)

fig.suptitle("Coupling Strength vs. Mean Activity (500 ms simulation)", fontsize=13)
fig.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, data, voi_idx, label, color in [
    (axes[0], ctx_mean, 1, "Cortex y₁", "#1f77b4"),
    (axes[1], thal_mean, 0, "Thalamus y₀", "#d62728"),
]:
    signal = data[:, voi_idx]
    amplitude = np.abs(signal - signal[0])
    ax.plot(sweep_vals, amplitude, "o-", linewidth=2, color=color, label=f"|{label} − baseline|")
    ax.set_xlabel("Coupling strength a (a.u.)")
    ax.set_ylabel(f"|{label} − baseline| (mV)")
    ax.set_title(f"{label} response amplitude")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

fig.suptitle("Coupling Response Amplitude Relative to Baseline", fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Multi-core scaling and bit-exactness
#
# Increasing `n_workers` partitions batches across worker threads without shared mutable state, keeping parallel sweep outputs bit-identical (`np.array_equal`) to single-threaded execution.

# %%
N_SWEEP = 100
BENCH_NSTEP = 500
bench_vals = np.linspace(0.01, 0.05, N_SWEEP, dtype=np.float32)

# Warmup
warmup_vals = np.linspace(0.001, 0.01, 3, dtype=np.float32)
sweep(ns, 10, coupling_scale=warmup_vals, n_workers=1)
sweep(ns, 10, coupling_scale=warmup_vals, n_workers=4)

t0 = time.perf_counter()
sweep(ns, BENCH_NSTEP, coupling_scale=bench_vals, n_workers=1)
t_seq = time.perf_counter() - t0
kis_seq = N_SWEEP * BENCH_NSTEP / t_seq / 1000.0

t0 = time.perf_counter()
sweep(ns, BENCH_NSTEP, coupling_scale=bench_vals, n_workers=4)
t_par = time.perf_counter() - t0
kis_par = N_SWEEP * BENCH_NSTEP / t_par / 1000.0

print(f"Benchmark ({N_SWEEP} sweeps x {BENCH_NSTEP} steps):")
print(f"  n_workers=1: {t_seq:.2f}s -> {kis_seq:.1f} kiter/s")
print(f"  n_workers=4: {t_par:.2f}s -> {kis_par:.1f} kiter/s (speedup {kis_par / kis_seq:.2f}x)")

res_seq = sweep(ns, NSTEP, coupling_scale=sweep_vals, n_workers=1)
res_par = sweep(ns, NSTEP, coupling_scale=sweep_vals, n_workers=4)

all_exact = True
for name in res_seq.tavg:
    diff = np.abs(res_seq.tavg[name] - res_par.tavg[name]).max()
    match = np.array_equal(res_seq.tavg[name], res_par.tavg[name])
    all_exact = all_exact and match
    print(f"  {name}: max diff = {diff:.2e}, bit-exact = {match}")

assert all_exact, "Expected bit-exact match between n_workers=1 and n_workers=4!"

# %% [markdown]
# ## Summary
#
# - Constructed a 76-region cortex–thalamus mosaic network using `intra()` and `inter()` with `connectivity=conn`.
# - Discovered valid sweep paths via `tvb.simulator.backend.available_sweep_params` and swept `coupling_scale` via `tvb.simulator.backend.sweep`.
# - Verified bit-identical outputs (`np.array_equal`) between `n_workers=1` and `n_workers=4` worker threads.
