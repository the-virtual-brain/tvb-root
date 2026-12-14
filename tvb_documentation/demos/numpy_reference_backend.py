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
# # A Readable Pure-NumPy Reference for TVB Simulations
#
# `tvb.simulator.backend.numpy_ref` translates a configured TVB simulator into
# a **standalone, pure-NumPy (`float64`) script** that can be inspected,
# audited, executed directly via `backend="numpy_ref"`, or run in an isolated
# Python process without TVB installed. It also serves as an exact double-precision
# reference for verifying the compiled C++ backend (`float32` internal neural
# state with `float64` precision islands).
#
# **What this notebook demonstrates**
#
# 1. Building a two-population *mosaic* network (cortex $\leftrightarrow$ thalamus)
#    with conduction delays, additive noise, and a pulse stimulus
# 2. Generating the standalone NumPy script with `sim.to_numpy()`
# 3. Executing the generated script in a temporary directory (`python -I`) and
#    running `Simulator(..., backend="numpy_ref")` directly
# 4. Checking numerical parity between C++, NumPy reference, and Python via
#    `sim.compare_cpp()`
# 5. Repeating the workflow for a classic `Simulator` and a trained `NeuralODE`
#
# > Expect agreement between `cpp` (`float32` neural state) and `numpy_ref`
# > (`float64`) around $\sim 10^{-6}$ relative error rather than bit-for-bit
# > equality.

# %%
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend import has_cpp
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator,
    Subnetwork,
    inter,
    intra,
    pulse_stim,
)

HAVE_CPP = has_cpp()
print("C++ backend available:", HAVE_CPP)

# %% [markdown]
# ## 1. A two-population mosaic network
#
# Cortex (4 nodes, `Generic2dOscillator`, additive noise) and thalamus (3 nodes,
# `ReducedWongWang`) occupy nodes `0..3` and `4..6` of a combined network
# (`node_indices`), coupled with finite conduction delays
# ($\text{delay} = \text{length} / v_c$) and driven by a periodic cortical pulse
# train. Dense weight and length arrays are coerced automatically to CSR by
# `intra()` and `inter()`, and `Simulator` defaults to `backend="auto"`.

# %%
dt = 0.1  # ms

cortex = Subnetwork(
    name="cortex",
    model=models.Generic2dOscillator(a=np.array([-1.5])),
    nnodes=4,
    node_indices=np.arange(0, 4),
    scheme=integrators.HeunStochastic(
        dt=dt,
        noise=noise.Additive(nsig=np.array([0.002]), noise_seed=11),
    ),
)
thalamus = Subnetwork(
    name="thalamus",
    model=models.ReducedWongWang(),
    nnodes=3,
    node_indices=np.arange(4, 7),
    scheme=integrators.HeunDeterministic(dt=dt),
)

w_cc = np.array([
    [0.0, 0.3, 0.1, 0.0],
    [0.2, 0.0, 0.4, 0.1],
    [0.0, 0.5, 0.0, 0.2],
    [0.1, 0.0, 0.3, 0.0],
])
l_cc = np.array([
    [0.0, 10.0, 25.0, 0.0],
    [12.0, 0.0, 8.0, 30.0],
    [0.0, 6.0, 0.0, 14.0],
    [20.0, 0.0, 9.0, 0.0],
])
w_ct = np.array([
    [0.5, 0.0, 0.2, 0.0],
    [0.0, 0.4, 0.0, 0.3],
    [0.1, 0.1, 0.1, 0.1],
])
w_tc = np.array([
    [0.6, 0.0, 0.0],
    [0.0, 0.6, 0.0],
    [0.0, 0.0, 0.6],
    [0.2, 0.2, 0.2],
])

cortex.projections = [
    intra(
        cortex, "V", "V",
        weights=w_cc, lengths=l_cc, cv=4.0,
        coupling=MosaicLinear(a=0.2),
    )
]
nets = NetworkSet(
    subnets=[cortex, thalamus],
    projections=[
        inter(
            cortex, thalamus, "V", "S",
            weights=w_ct, lengths=15.0, cv=4.0,
            coupling=MosaicLinear(a=0.05, b=0.01),
        ),
        inter(
            thalamus, cortex, "S", "V",
            weights=w_tc, lengths=22.0, cv=4.0,
            scale=2.0, coupling=MosaicLinear(a=1.0),
        ),
    ],
)

cortex.add_stimulus(
    pulse_stim(
        cortex,
        amplitude=0.8,
        onset=20.0,
        period=30.0,
        pulse_width=5.0,
        target_cvar="V",
        weight=np.array([1.0, 0.0, 0.5, 0.0]),
        projection_scale=1.5,
    )
)

sim = Simulator(
    nets=nets,
    simulation_length=100.0,
    monitors=[monitors.TemporalAverage(period=1.0)],
).configure()

rng = np.random.RandomState(42)
ics = [rng.uniform(-0.8, 0.8, (2, 4, 1)), rng.uniform(0.05, 0.3, (1, 3, 1))]

# %% [markdown]
# ## 2. Generate the standalone reference with `sim.to_numpy()`
#
# `sim.to_numpy(ics)` (equivalent to `emit(sim, ics)`) returns a
# `GeneratedScript` — a `str` subclass that renders with syntax highlighting in
# notebooks and reads top to bottom: models $\to$ stimuli $\to$ projections $\to$
# integrator $\to$ monitors $\to$ time loop.

# %%
script = sim.to_numpy(ics)
script

# %% [markdown]
# Key properties of the generated reference:
#
# - the header records the exact models, non-default parameters, delays, noise, and monitors;
# - model equations come verbatim from `state_variable_dfuns` (validated to plain arithmetic and `numpy` calls);
# - delays are computed transparently from `W`, `L`, `cv`, and `dt`;
# - the time loop follows *coupling $\to$ noise/stimulus $\to$ integrate $\to$ record*.

# %% [markdown]
# ## 3. Run in an isolated interpreter and via `backend="numpy_ref"`
#
# Using `tempfile.TemporaryDirectory()`, we save the generated script (and any
# sibling `.npz` sidecar), run it under `python -I` with zero `tvb` imports,
# and verify exact agreement with `Simulator(..., backend="numpy_ref")`. Note that
# standalone emitted scripts output compact 3-D `(T, V, N)` arrays, whereas
# `Simulator.run()` preserves TVB's standard 4-D `(T, V, N, 1)` contract.

# %%
with tempfile.TemporaryDirectory() as tmpdir:
    tmp = Path(tmpdir)
    script_path = script.save(tmp / "demo_cortex_thalamus.py")
    out_npz = tmp / "demo_results.npz"
    print("wrote", script_path.name, f"({len(script_path.read_text(encoding='utf-8').splitlines())} lines)")

    proc = subprocess.run(
        [sys.executable, "-I", str(script_path), str(out_npz)],
        capture_output=True,
        text=True,
        check=True,
    )
    if proc.stdout.strip():
        print(proc.stdout.strip())
    with np.load(out_npz) as res:
        t, y = res["monitor0_times"].copy(), res["monitor0_data"].copy()

sim_np = Simulator(
    nets=nets,
    simulation_length=100.0,
    backend="numpy_ref",
    monitors=[monitors.TemporalAverage(period=1.0)],
).configure()
(t_np, y_np), = sim_np.run(initial_conditions=[ic.copy() for ic in ics])
np.testing.assert_allclose(t_np, t)
np.testing.assert_allclose(y_np[..., 0], y)
print("standalone script shape:", y.shape, "(T, V, N) | Simulator.run() shape:", y_np.shape, "(T, V, N, 1)")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
for node in range(4):
    ax[0].plot(t, y[:, 0, node], label=f"node {node}")
for node in range(3):
    ax[1].plot(t, y[:, 0, 4 + node], label=f"node {4 + node}")
ax[0].set(title="Cortex V (4 nodes)", xlabel="time (ms)", ylabel="membrane potential V (a.u.)")
ax[1].set(title="Thalamus S (3 nodes)", xlabel="time (ms)", ylabel="synaptic gating S (-)")
ax[0].legend(fontsize=7)
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Parity check with `sim.compare_cpp()`
#
# `sim.compare_cpp(ics, also_python=True)` runs the C++ backend, the isolated
# pure-NumPy reference, and the pure-Python mosaic backend from the same initial
# state and reports per-monitor relative errors and timestamp agreement.

# %%
if HAVE_CPP:
    report = sim.compare_cpp(ics, also_python=True)
else:
    report = None
    print("C++ backend not available: skipping comparison")
report

# %% [markdown]
# The `cpp-gen` column measures C++ (`float32` neural state) relative to the
# `float64` NumPy reference ($\sim 10^{-7}$–$10^{-6}$ is expected); `gen-py`
# compares the NumPy reference against TVB's pure-Python mosaic loop, and
# `max|dt|` confirms identical monitor timestamps.

# %% [markdown]
# ## 5. Classic `Simulator` parity
#
# Classic `tvb.simulator.simulator.Simulator` instances expose the same
# `.to_numpy()` and `.compare_cpp()` methods directly.

# %%
w = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.1, 0.2, 0.0]], float)
tl = np.where(w > 0, np.array([[0.0, 12.0, 20.0], [16.0, 0.0, 8.0], [10.0, 14.0, 0.0]], float), 0.0)
conn3 = Connectivity(
    weights=w,
    tract_lengths=tl,
    speed=np.array([4.0]),
    region_labels=np.array(["r0", "r1", "r2"]),
    centres=np.zeros((3, 3)),
)
conn3.configure()

classic = simulator.Simulator(
    model=models.Generic2dOscillator(a=np.array([-1.5])),
    connectivity=conn3,
    coupling=coupling.Linear(a=np.array([0.2])),
    integrator=integrators.HeunDeterministic(dt=0.1),
    monitors=(monitors.TemporalAverage(period=1.0),),
    initial_conditions=np.random.RandomState(19).uniform(-0.8, 0.8, (1, 2, 3, 1)),
    simulation_length=25.0,
).configure()

classic.to_numpy()

# %%
if HAVE_CPP:
    classic_report = classic.compare_cpp()
else:
    classic_report = None
    print("C++ backend not available: skipping comparison")
classic_report

# %% [markdown]
# ## 6. Auditing a trained `NeuralODE`
#
# A `NeuralODE` neural-mass model (an MLP learning
# $\dot{x} = f(x, \text{coupling}, \text{parameters})$) also translates into a
# standalone pure-NumPy forward pass over its trained weights, allowing direct
# inspection and cross-backend parity checking.

# %%
NeuralODE = getattr(models, "NeuralODE", None)
if NeuralODE is None:
    print("NeuralODE model is not present in this base build (activates automatically when stacked on neural_ode_mass): skipping section 6")
else:
    rng_nn = np.random.RandomState(0)
    nn_model = NeuralODE(
        state_variables=("a", "b"),
        cvar=[0],
        hidden_dims=(8, 8),
        activation="silu",
        param_names=("g",),
        param_values={"g": 0.3},
    )
    nn_model.set_weights(rng_nn.normal(0, 0.35, nn_model.total_weights).astype(np.float32))
    nn_model.set_normalization(
        in_mean=rng_nn.normal(0, 0.1, nn_model.in_dim),
        in_inv_std=rng_nn.uniform(0.6, 1.4, nn_model.in_dim),
        out_scale=rng_nn.uniform(0.05, 0.2, 2),
        out_bias=rng_nn.normal(0, 0.02, 2),
    )

    sn = Subnetwork(
        name="nn",
        model=nn_model,
        nnodes=4,
        node_indices=np.arange(4),
        scheme=integrators.HeunDeterministic(dt=0.05),
    )
    w_nn = np.roll(np.eye(4), 1, axis=1) * 0.4 + np.roll(np.eye(4), -1, axis=1) * 0.2
    l_nn = np.where(w_nn > 0, 5.0, 0.0)
    sn.projections = [
        intra(sn, "a", "a", weights=w_nn, lengths=l_nn, cv=4.0, coupling=MosaicLinear(a=0.3))
    ]
    nn_sim = Simulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        simulation_length=5.0,
        monitors=[monitors.TemporalAverage(period=0.5)],
    ).configure()
    nn_ics = [rng_nn.uniform(-0.6, 0.6, (2, 4, 1))]
    nn_script = nn_sim.to_numpy(nn_ics)
    print("\n".join(str(nn_script).splitlines()[18:40]))

# %%
nn_report = None
if NeuralODE is not None and HAVE_CPP:
    nn_report = nn_sim.compare_cpp(nn_ics, also_python=True, rtol_py=1e-4)
nn_report

# %% [markdown]
# ## Further options
#
# - `ReferenceBackend().write(sim, path)` saves a standalone script and optional
#   `.npz` sidecar from the unified backend API.
# - `emit(sim, ics, sidecar_path="data.npz", inline_limit=16)` controls when
#   large matrices are written to a sidecar instead of inlined.
# - Unsupported features (such as custom `observe` functions) raise
#   `NotImplementedError` explicitly at code-generation time.
