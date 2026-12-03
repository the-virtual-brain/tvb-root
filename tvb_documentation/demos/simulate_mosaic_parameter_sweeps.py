# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.15.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Mosaic Parameter Sweeps — Tuning a Multi-Subnetwork Model
#
# This notebook demonstrates how to use the **unified `sweep()` API** to tune
# coupling parameters in a multi-subnetwork brain model.  We build a
# cortex + thalamus network using **two JansenRit** nodes and sweep the
# inter-subnetwork coupling strength to characterize the response.
#
# ## What you'll learn
# - Build a two-subnetwork mosaic model (JansenRit cortex + JansenRit thalamus)
# - Sweep coupling parameters with named keys (`"coupling_scale"`)
# - Benchmark sequential vs multi-threaded C++ SIMD sweeps
# - Verify that multi-threaded results are **bit-exact** with sequential
# - Visualize the coupling effect on both subnets
#
# **Prerequisites:** TVB Mosaic + compiled C++ (`tvb.simulator.backend.cpp`) backend installed.

# %% [markdown]
# ## 1. Imports and data loading

# %%
import numpy as np
import scipy.sparse as sp
import time
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.mosaic.subnetwork import Subnetwork
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.coupling import Linear
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.jansen_rit import JansenRit
from tvb.simulator.backend.cpp.backend import CppBackend

DT = 0.1           # integration time step [ms]
NSTEP = 5000        # simulation length per sweep point [steps]
                    # = 500 ms — long enough for ~5 alpha cycles

# Load the standard 76-node connectome
conn = Connectivity.from_file("connectivity_76.zip")
conn.configure()
N_CORTEX = 68       # first 68 nodes → cortex
N_THALAMUS = 8      # remaining 8 nodes → thalamus
N_TOTAL = 76

# Helper: slice of the connectome weights matrix
def _slice_conn(row_slice, col_slice):
    return conn.weights[row_slice[0]:row_slice[1],
                        col_slice[0]:col_slice[1]].astype(np.float32)

def _slice_lengths(row_slice, col_slice):
    return conn.tract_lengths[row_slice[0]:row_slice[1],
                               col_slice[0]:col_slice[1]].astype(np.float32)

# %% [markdown]
# ## 2. Building the cortex + thalamus network
#
# Both subnetworks use the **JansenRit** model — a well-studied cortical
# neural mass that generates alpha-band (~10 Hz) oscillations.
#
# - **Cortex** (68 nodes): intra-connectivity via `Linear` coupling with
#   `a=0.03` — this sustains intrinsic oscillations.
# - **Thalamus** (8 nodes): NO intra-connectivity — the dynamics are
#   driven solely by the cortical input.  This lets us clearly see the
#   coupling effect.
# - **Inter-projection**: cortical excitatory output `y1` feeds into
#   the thalamic `y0` variable via a swept `Linear` coupling function.
#
# Both subnets share the same model type (JR), same VOI count (4), and
# are numerically stable at `dt=0.1`.

# %%
# -- Cortex (JansenRit, 68 nodes) --
jr_ctx = JansenRit()
jr_ctx.configure()

ctx = Subnetwork(name="cortex", model=jr_ctx,
                 scheme=HeunDeterministic(dt=DT), nnodes=N_CORTEX)
w_ctx = _slice_conn((0, N_CORTEX), (0, N_CORTEX))
tl_ctx = _slice_lengths((0, N_CORTEX), (0, N_CORTEX))
ctx_intra = IntraProjection(
    source_cvar=np.array([0], dtype=np.int_),
    target_cvar=np.array([0], dtype=np.int_),
    weights=sp.csr_matrix(w_ctx),
    lengths=sp.csr_matrix(tl_ctx),
    cv=1.0, dt=DT, scale=1.0,
    cfun=Linear(a=np.array([0.03]))
)
ctx.projections = [ctx_intra]
ctx.configure()

# -- Thalamus (JansenRit, 8 nodes) --
jr_thal = JansenRit()
jr_thal.configure()

thal = Subnetwork(name="thalamus", model=jr_thal,
                  scheme=HeunDeterministic(dt=DT), nnodes=N_THALAMUS)
# No intra-projections on thalamus — dynamics purely from cortical drive
thal.configure()

# -- Inter-projection: cortex → thalamus --
# Weights matrix shape is (n_target_nodes, n_source_nodes) = (8, 68).
w_inter = _slice_conn((N_CORTEX, N_TOTAL), (0, N_CORTEX))
tl_inter = _slice_lengths((N_CORTEX, N_TOTAL), (0, N_CORTEX))
c2t = InterProjection(
    source=ctx, target=thal,
    source_cvar=1,        # JR y1
    target_cvar=0,        # JR y0
    weights=sp.csr_matrix(w_inter),
    lengths=sp.csr_matrix(tl_inter),
    cv=1.0, dt=DT, scale=1.0,
    cfun=Linear(a=np.array([0.01]))
)

# Assemble and configure
ns = NetworkSet(subnets=[ctx, thal], projections=[c2t])
ns.configure()

print(f"Cortex:   {ctx.nnodes} nodes, {len(jr_ctx.state_variables)} vars, "
      f"VOIs: {jr_ctx.variables_of_interest}")
print(f"Thalamus: {thal.nnodes} nodes, {len(jr_thal.state_variables)} vars, "
      f"VOIs: {jr_thal.variables_of_interest}")
print(f"Inter-projection: {c2t.source.name} → {c2t.target.name}, "
      f"{c2t.weights.shape[0]}×{c2t.weights.shape[1]}")

# %% [markdown]
# ## 3. Coupling strength parameter sweep (C++)
#
# We sweep the inter-projection coupling parameter `a` over 20 values
# from 0.002 to 0.1.  Each value runs an independent simulation of 500 ms
# (5000 steps at dt=0.1 ms).
#
# The unified API uses named keys:
# ```python
# params={"coupling_scale": sweep_vals}
# ```
# `"coupling_scale"` automatically resolves to parameter `a` of the
# `Linear` coupling on the `cortex_to_thalamus` inter-projection.

# %%
backend = CppBackend()
sweep_vals = np.linspace(0.002, 0.1, 20).astype(np.float32)

t0 = time.perf_counter()
result = backend.sweep(
    ns,
    params={"coupling_scale": sweep_vals},
    nstep=NSTEP,
    backend="cpp",
    n_workers=1,
)
elapsed = time.perf_counter() - t0

print(f"C++ sequential: {elapsed:.2f}s "
      f"({len(sweep_vals)} sweeps × {NSTEP} steps)")
print(f"Backend: {result.backend}")
print(f"Subnets: {list(result.tavg.keys())}")
for name, arr in result.tavg.items():
    print(f"  tavg['{name}'] shape: {arr.shape}")
    print(f"  mean: {np.mean(arr):.4f}, NaN: {np.any(np.isnan(arr))}")

# %% [markdown]
# ## 4. Visualizing coupling effect on each subnet
#
# We plot the **mean signal over all nodes** for one representative VOI
# per subnetwork as a function of coupling strength.

# %%
ctx_tavg = result.tavg["cortex"]    # (n_sweeps, nstep, n_voi, N_cortex, modes)
thal_tavg = result.tavg["thalamus"] # (n_sweeps, nstep, n_voi, N_thalamus, modes)

# Average over time (axis 1) and nodes (axis 3), squeeze modes
ctx_mean = ctx_tavg.mean(axis=(1, 3)).squeeze(-1)   # (n_sweeps, n_voi)
thal_mean = thal_tavg.mean(axis=(1, 3)).squeeze(-1) # (n_sweeps, n_voi)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Cortex VOI y1 (excitatory PSP) — index 1
axes[0].plot(sweep_vals, ctx_mean[:, 1], 'o-', color='#1f77b4', linewidth=2)
axes[0].set_xlabel("Coupling strength a")
axes[0].set_ylabel("Mean y1 (excitatory PSP)")
axes[0].set_title("Cortex (JansenRit)")
axes[0].grid(True, alpha=0.3)

# Thalamus VOI y0 — index 0
axes[1].plot(sweep_vals, thal_mean[:, 0], 'o-', color='#d62728', linewidth=2)
axes[1].set_xlabel("Coupling strength a")
axes[1].set_ylabel("Mean y0")
axes[1].set_title("Thalamus (JansenRit, cortical-driven)")
axes[1].grid(True, alpha=0.3)

fig.suptitle("Coupling Strength vs Mean Activity (500 ms simulation)", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Coupling response amplitude
#
# We compute the **deviation from baseline** (lowest coupling) as a
# measure of how sensitive each subnet is to coupling changes.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, data, voi_idx, label, color in [
    (axes[0], ctx_mean, 1, "Cortex y1", '#1f77b4'),
    (axes[1], thal_mean, 0, "Thalamus y0", '#d62728'),
]:
    signal = data[:, voi_idx]
    amplitude = np.abs(signal - signal[0])  # deviation from baseline
    ax.plot(sweep_vals, amplitude, 'o-', linewidth=2, color=color)
    ax.set_xlabel("Coupling strength a")
    ax.set_ylabel(f"|{label} − baseline|")
    ax.set_title(f"{label} response amplitude")
    ax.grid(True, alpha=0.3)

fig.suptitle("Coupling Response Amplitude", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Multi-core C++ SIMD sweep: sequential vs multi-threaded
#
# The `sweep()` API supports multi-core parallelism via the `n_workers`
# argument.  Each SIMD lane batch executes inside prebuilt C++ kernels with
# the Python GIL released, so each worker thread operates on its own slice of
# the per-sweep arrays with no shared mutable state and no race conditions.
#
# By contrast, `n_workers=1` executes the SIMD lane batches sequentially on a
# single thread.  Comparing `n_workers=1` against `n_workers=4` isolates the
# multi-threaded C++ scaling across sweeps.
#
# **Key property:** multi-threaded execution (`n_workers=4`) is **bit-exact**
# with sequential execution (`n_workers=1`) — every sweep point produces
# identical floating-point output because there are no inter-thread
# dependencies.
#
# We benchmark with 100 sweep points × 500 steps.  Throughput is in
# **kiter/s** (thousand integration steps per second, summed across sweeps).

# %%
N_SWEEP = 100
BENCH_NSTEP = 500

bench_vals = np.linspace(0.01, 0.05, N_SWEEP).astype(np.float32)

# --- Warmup ---
backend.sweep(ns, params={"coupling_scale": np.linspace(0.001, 0.01, 3).astype(np.float32)},
              nstep=10, backend="cpp", n_workers=1)
backend.sweep(ns, params={"coupling_scale": np.linspace(0.001, 0.01, 3).astype(np.float32)},
              nstep=10, backend="cpp", n_workers=4)
print("Warmup done")

# --- JR+JR two-subnet benchmark ---
print(f"\nJR+JR two-subnet (68+8=76 nodes), "
      f"{N_SWEEP} sweeps × {BENCH_NSTEP} steps:")

# C++ sequential (n_workers=1)
print("\n  [A] C++ sequential (n_workers=1)")
t0 = time.perf_counter()
backend.sweep(ns, params={"coupling_scale": bench_vals},
              nstep=BENCH_NSTEP, backend="cpp", n_workers=1)
t_loop = time.perf_counter() - t0
kis_loop = N_SWEEP * BENCH_NSTEP / t_loop / 1000
print(f"      {t_loop:.2f}s → {kis_loop:.1f} kiter/s")

# C++ multi-threaded (n_workers=4)
print("\n  [B] C++ multi-threaded (n_workers=4)")
t0 = time.perf_counter()
result_par = backend.sweep(ns, params={"coupling_scale": bench_vals},
              nstep=BENCH_NSTEP, backend="cpp", n_workers=4)
t_p4 = time.perf_counter() - t0
kis_p4 = N_SWEEP * BENCH_NSTEP / t_p4 / 1000
print(f"      {t_p4:.2f}s → {kis_p4:.1f} kiter/s")

print(f"\n  Speedup (4 threads / 1 thread): {kis_p4/kis_loop:.1f}×")

# %% [markdown]
# ## 7. Correctness: multi-threaded is bit-exact with sequential
#
# Because each worker thread operates on its own slice of the per-sweep arrays
# (state, tavg, coupling scratch, etc.), there is no shared mutable state and
# no floating-point reordering.  The parallel sweep is purely an
# embarrassingly-parallel map — identical to running each batch sequentially.
#
# We verify this by comparing the output arrays element-by-element:

# %%
# Re-run with the same sweep values, 1 vs 4 workers
result_seq = backend.sweep(ns, params={"coupling_scale": sweep_vals},
                            nstep=NSTEP, backend="cpp", n_workers=1)
result_par = backend.sweep(ns, params={"coupling_scale": sweep_vals},
                            nstep=NSTEP, backend="cpp", n_workers=4)

all_exact = True
for name in result_seq.tavg:
    diff = np.abs(result_seq.tavg[name] - result_par.tavg[name]).max()
    match = np.array_equal(result_seq.tavg[name], result_par.tavg[name])
    all_exact = all_exact and match
    print(f"  {name}: max diff = {diff:.2e}, bit-exact = {match}")

assert all_exact, "Expected bit-exact match between n_workers=1 and n_workers=4!"
print(f"\n✓ Both runs produce bit-exact identical results: {all_exact}")

# %% [markdown]
# ## 8. Summary
#
# ### Key takeaways
#
# 1. **Multi-threaded C++ sweeps are bit-exact** — every sweep point produces
#    identical floating-point output (`np.array_equal`) regardless of `n_workers`.
# 2. **SIMD + multi-threading** — `CppBackend.sweep()` packs multiple
#    sweep points into SIMD lanes and dispatches lane batches across C++ worker
#    threads with the GIL released.
# 3. **No JIT warmup or fork-safety issues** — stock model kernels are compiled
#    into the `_cpp` extension at build time and run on in-process worker
#    threads without `multiprocessing` fork overhead.
# 4. **Unified API** — `sweep(params=..., backend="cpp", n_workers=4)` uses the
#    same `SweepResult` container and named parameter keys across models and
#    monitors.