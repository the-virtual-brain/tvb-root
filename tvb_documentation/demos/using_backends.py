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
# # Execution Backends in TVB: C++, Pure-NumPy Reference, and Python
#
# TVB separates model and network specification from numerical execution. The
# same configured network can run on multiple backends without rewriting model
# equations:
#
# - **`"auto"` (default)**: uses the compiled C++17 SIMD backend whenever
#   `has_cpp()` is `True` and the simulation components are supported, falling
#   back transparently to `"python"`.
# - **`"cpp"`**: compiled C++17 SIMD execution (`float32` neural state with
#   `float64` precision islands for projections, monitors, and RNG state).
# - **`"numpy_ref"` / `NumpyRefBackend` / `ReferenceBackend`**: translates a
#   configured simulator into a standalone, readable `float64` pure-NumPy script
#   and executes or compares it against C++ (`to_numpy()`, `compare_cpp()`).
# - **`"python"`**: pure-Python/NumPy reference integration loop (`float64`).
#
# Below we demonstrate both **classic `Simulator`** backends and **Mosaic
# `Simulator`** backends on a Montbrió–Pazó–Roxin whole-brain network and a
# coupled cortex–thalamus subnetwork model.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend import NumpyRefBackend, ReferenceBackend, has_cpp
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
    inter,
)

print("C++ backend available:", has_cpp())

# %% [markdown]
# ## 1. Classic `Simulator`: `"auto"`, `"cpp"`, and `"python"`
#
# We configure a 76-region Montbrió–Pazó–Roxin connectome with additive noise
# (`dt = 0.05 ms`) and compare `"auto"` (which selects `"cpp"` when available)
# against `"python"` from identical initial conditions. Inspecting
# `sim.last_run_diagnostics` shows which execution path ran.

# %%
conn = Connectivity.from_file()
conn.speed = np.array([2.0])
np.fill_diagonal(conn.weights, 0.0)
conn.weights = conn.weights / np.max(conn.weights)
conn.configure()


def make_classic_sim(backend="auto", simulation_length=300.0):
    nsig_full = np.tile(
        np.array([0.005, 0.01]).reshape(2, 1, 1),
        (1, conn.number_of_regions, 1),
    )
    sim = simulator.Simulator(
        model=models.MontbrioPazoRoxin(
            eta=np.r_[-4.6],
            J=np.r_[14.5],
            Delta=np.r_[0.7],
            tau=np.r_[1.0],
        ),
        connectivity=conn,
        coupling=coupling.Linear(a=np.r_[0.095]),
        integrator=integrators.HeunStochastic(
            dt=0.05,
            noise=noise.Additive(nsig=nsig_full, noise_seed=42),
        ),
        monitors=[monitors.TemporalAverage(period=1.0)],
        initial_conditions=np.zeros((1, 2, conn.number_of_regions, 1)),
        simulation_length=simulation_length,
        backend=backend,
    )
    return sim.configure()


sim_auto = make_classic_sim(backend="auto")
t0 = time.perf_counter()
(t_auto, y_auto), = sim_auto.run()
dt_auto = time.perf_counter() - t0
print("auto diagnostics:", sim_auto.last_run_diagnostics)

sim_py = make_classic_sim(backend="python")
t0 = time.perf_counter()
(t_py, y_py), = sim_py.run()
dt_py = time.perf_counter() - t0
print(f"Wall time — auto ({sim_auto.last_run_diagnostics['executor']}): {dt_auto:.3f} s | python: {dt_py:.3f} s")

# %%
fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
colors = [f"C{i}" for i in range(5)]
for i in range(5):
    axes[0].plot(
        t_auto,
        y_auto[:, 0, i, 0],
        color=colors[i],
        lw=1.8,
        alpha=0.85,
        label="auto (solid)" if i == 0 else None,
    )
    axes[0].plot(
        t_py,
        y_py[:, 0, i, 0],
        "--",
        color=colors[i],
        lw=1.3,
        alpha=0.95,
        label="python (dashed)" if i == 0 else None,
    )
    axes[1].plot(
        t_auto,
        y_auto[:, 1, i, 0],
        color=colors[i],
        lw=1.8,
        alpha=0.85,
        label=f"region {i}",
    )
    axes[1].plot(t_py, y_py[:, 1, i, 0], "--", color=colors[i], lw=1.3, alpha=0.95)
axes[0].set(
    ylabel="firing rate r (kHz)",
    title="76-region Montbrió–Pazó–Roxin: auto vs. python parity (first 5 regions)",
)
axes[0].legend(loc="upper right", fontsize=8)
axes[1].set(xlabel="time (ms)", ylabel="membrane potential V (mV)")
axes[1].legend(loc="upper right", fontsize=7, ncol=5)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Classic `Simulator` with `NumpyRefBackend` and `ReferenceBackend`
#
# Both `NumpyRefBackend` and `ReferenceBackend` emit a readable, standalone
# `float64` pure-NumPy script from a configured classic `Simulator`, execute it,
# and verify C++ parity with `compare_cpp()`.

# %%
classic_short = make_classic_sim(
    backend="cpp" if has_cpp() else "auto",
    simulation_length=50.0,
)

npref = NumpyRefBackend()
ref = ReferenceBackend()

gen_script = npref.emit(classic_short)
print("Generated pure-NumPy script header & dfun preview:")
print("\n".join(str(gen_script).splitlines()[:28]))

(t_ref, y_ref), = ref.run(classic_short)
print(f"ReferenceBackend output shape: {y_ref.shape}")

if has_cpp():
    parity_classic = npref.compare_cpp(classic_short)
    print(parity_classic.summary())

# %% [markdown]
# ## 3. Mosaic `Simulator`: `"auto"`, `"cpp"`, `"numpy_ref"`, and `"python"`
#
# Mosaic networks assign heterogeneous models to subnetworks wired via
# `inter()` projections and local subnetwork monitors
# (`Subnetwork(..., monitors=[...])`). `MosaicSimulator` supports four backend
# modes directly: `"auto"`, `"cpp"`, `"numpy_ref"`, and `"python"`.

# %%
dt_m = 0.1  # ms


def build_mosaic_nets():
    ctx = Subnetwork(
        name="cortex",
        model=models.MontbrioPazoRoxin(
            eta=np.r_[-2.5], J=np.r_[14.5], Delta=np.r_[0.7], tau=np.r_[4.0]
        ),
        scheme=integrators.HeunDeterministic(dt=dt_m),
        nnodes=4,
        node_indices=np.arange(0, 4),
        monitors=[monitors.TemporalAverage(period=1.0)],
    )
    thal = Subnetwork(
        name="thalamus",
        model=models.Generic2dOscillator(
            a=np.array([0.4]),
            b=np.array([-3.0]),
            c=np.array([0.0]),
            d=np.array([0.08]),
            tau=np.array([1.2]),
            I=np.array([0.0]),
        ),
        scheme=integrators.HeunDeterministic(dt=dt_m),
        nnodes=3,
        node_indices=np.arange(4, 7),
        monitors=[monitors.TemporalAverage(period=1.0)],
    )
    w_ct = np.array([
        [0.05, 0.0, 0.02, 0.0],
        [0.0, 0.05, 0.0, 0.02],
        [0.02, 0.02, 0.02, 0.02],
    ])
    w_tc = np.array([
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.2, 0.2, 0.2],
    ])
    proj_ct = inter(
        ctx,
        thal,
        source_cvar="r",
        target_cvar="V",
        weights=w_ct,
        lengths=8.0,
        cv=4.0,
        coupling=MosaicLinear(a=0.5),
    )
    proj_tc = inter(
        thal,
        ctx,
        source_cvar="V",
        target_cvar="r",
        weights=w_tc,
        lengths=8.0,
        cv=4.0,
        coupling=MosaicLinear(a=1.5),
    )
    return NetworkSet(subnets=[ctx, thal], projections=[proj_ct, proj_tc]).configure()


rng = np.random.RandomState(7)
ics_mosaic = [rng.uniform(0.05, 0.3, (2, 4, 1)), rng.uniform(-0.5, 0.5, (2, 3, 1))]
ics_mosaic[0][1] = -2.0  # membrane potential initial condition for MPR

modes = ["auto", "numpy_ref", "python"]
if has_cpp():
    modes.insert(1, "cpp")

mosaic_traces = {}
for mode in modes:
    nets = build_mosaic_nets()
    msim = MosaicSimulator(
        nets=nets,
        simulation_length=80.0,
        backend=mode,
    ).configure()
    msim.run(initial_conditions=[ic.copy() for ic in ics_mosaic])
    t_c, d_c = msim.local_results["cortex"][0]
    trace_r = d_c[:, 0, 0, 0]
    mosaic_traces[mode] = (t_c, trace_r)
    print(f"Mosaic backend={mode!r:<10} resolved={msim.backend!r:<10} cortex shape={d_c.shape}")

# Verify parity across backends and showcase sim.to_numpy() / sim.compare_cpp()
t_ref_m, y_ref_m = mosaic_traces["numpy_ref"]
for mode, (t_m, y_m) in mosaic_traces.items():
    np.testing.assert_allclose(t_m, t_ref_m)
    np.testing.assert_allclose(y_m, y_ref_m, rtol=1e-3, atol=1e-4)

msim_check = MosaicSimulator(nets=build_mosaic_nets(), simulation_length=80.0).configure()
_ = msim_check.to_numpy(ics_mosaic)
if has_cpp():
    print(msim_check.compare_cpp(ics_mosaic, also_python=True).summary())

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.5))
styles = {"auto": "-", "cpp": "--", "numpy_ref": ":", "python": "-."}
for mode, (t_m, y_m) in mosaic_traces.items():
    ax.plot(t_m, y_m, styles.get(mode, "-"), lw=1.8, label=f"backend={mode!r}")
ax.set(
    xlabel="time (ms)",
    ylabel="cortex node 0 firing rate r (kHz)",
    title="Cross-backend agreement on a coupled cortex–thalamus mosaic network",
)
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
