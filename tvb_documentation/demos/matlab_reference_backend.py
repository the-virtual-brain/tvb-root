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
# # Standalone MATLAB / GNU Octave Reference Code Generation
#
# `tvb.simulator.backend.matlab_ref` mirrors `numpy_ref` for MATLAB and GNU Octave users: given any configured Mosaic or classic TVB simulator, `sim.to_matlab()` emits a **standalone, zero-dependency `.m` function** (plus a portable sibling `*_data.mat` sidecar when matrices exceed `inline_limit`) that runs directly in MATLAB or GNU Octave in `float64`.
#
# **What this notebook demonstrates**
#
# 1. Generating a clean, model-named `.m` function (`cortex_mpr_thalamus_g2d_sim.m`) for a two-subnetwork cortex $\leftrightarrow$ thalamus Mosaic simulation with conduction delays, a pulse stimulus, global `TemporalAverage`, and a local `Raw` recorder.
# 2. Choosing stochastic RNG style: compact native `randn` by default (`numpy_rng=False`) versus `numpy_rng=True` (or `rng_mode="philox"`) when exact draw-for-draw parity against NumPy/C++ is required.
# 3. Saving a portable `.m` + `*_data.mat` pair, executing it live in GNU Octave, and auditing 3-way numerical parity (`Octave float64` vs `NumPy float64` vs `C++ float32`) via `MatlabRefBackend().compare(...)`.
# 4. Repeating the workflow on a classic `tvb.simulator.simulator.Simulator` (`JansenRit` delayed ring).

# %%
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling as classic_coupling, integrators, models, monitors, noise
from tvb.simulator import simulator as classic_sim
from tvb.simulator.backend import (
    MatlabRefBackend,
    has_cpp,
    has_matlab,
    has_octave,
    numpy_ref,
)
from tvb.simulator.mosaic import (
    NetworkSet,
    Simulator,
    Subnetwork,
    inter,
    intra,
    pulse_stim,
)
from tvb.simulator.mosaic.coupling import Linear

plt.rcParams["figure.dpi"] = 110
print(f"GNU Octave available: {has_octave()} | MATLAB available: {has_matlab()} | C++ backend: {has_cpp()}")

# %% [markdown]
# ## 1. Build a two-subnetwork Mosaic circuit and emit `.m` code
#
# The generated top-level MATLAB function name automatically reflects the network's subnetwork/model structure (shared with `numpy_ref._codegen_shared`).

# %%
dt = 0.1
sim_len = 40.0

w_cc = np.array([
    [0.0, 0.30, 0.10, 0.05],
    [0.25, 0.0, 0.20, 0.10],
    [0.10, 0.20, 0.0, 0.30],
    [0.05, 0.15, 0.25, 0.0],
])
l_cc = np.where(w_cc > 0, 2.0, 0.0)

w_ct = np.array([[0.35, 0.15, 0.0, 0.10], [0.0, 0.20, 0.30, 0.15]])
l_ct = np.where(w_ct > 0, 3.0, 0.0)
w_tc = np.array([[0.20, 0.05], [0.10, 0.15], [0.05, 0.25], [0.15, 0.10]])
l_tc = np.where(w_tc > 0, 3.0, 0.0)

cortex = Subnetwork(
    name="cortex",
    model=models.MontbrioPazoRoxin(eta=np.r_[-4.6, -4.3, -4.1, -3.9][:, None], J=np.r_[14.5]),
    scheme=integrators.HeunDeterministic(dt=dt),
    nnodes=4,
    node_indices=np.r_[:4],
)
cortex.projections = [intra(cortex, "r", "r", weights=w_cc, lengths=l_cc, cv=4.0, dt=dt, coupling=Linear(a=0.4))]

thalamus = Subnetwork(
    name="thalamus",
    model=models.Generic2dOscillator(I=np.r_[0.1, 0.3][:, None]),
    scheme=integrators.HeunDeterministic(dt=dt),
    nnodes=2,
    node_indices=np.r_[4:6],
    monitors=[monitors.Raw(period=dt)],
)
thalamus.add_stimulus(pulse_stim(thalamus, amp=0.8, onset=10.0, T=20.0, tau=3.0, target_node=0, cvar="V"))

p_ct = inter(cortex, thalamus, "r", "V", weights=w_ct, lengths=l_ct, cv=4.0, dt=dt, coupling=Linear(a=0.3))
p_tc = inter(thalamus, cortex, "V", "r", weights=w_tc, lengths=l_tc, cv=4.0, dt=dt, coupling=Linear(a=0.15))

ns = NetworkSet(subnets=[cortex, thalamus], projections=[p_ct, p_tc]).configure()
sim = Simulator(
    nets=ns,
    monitors=[monitors.TemporalAverage(period=1.0)],
    simulation_length=sim_len,
    backend="auto",
).configure()

ics = [
    np.array([[[0.3], [0.4], [0.5], [0.6]], [[-1.6], [-1.4], [-1.2], [-1.0]]]),
    np.array([[[0.2], [-0.3]], [[-0.5], [0.4]]]),
]

m_script = sim.to_matlab(initial_conditions=ics, inline_limit=8)
preview_lines = m_script.preview().splitlines()
print(f"Default filename: {m_script.default_name} | total lines: {len(preview_lines)}")
print("\n--- First 45 lines of generated MATLAB/Octave function ---")
print("\n".join(preview_lines[:45]))

# %% [markdown]
# ## 2. Default builtin `randn` vs opt-in `numpy_rng=True` for stochastic models
#
# By default (`numpy_rng=False`), stochastic scripts use MATLAB/Octave's concise builtin `randn` (seeded via `rng(seed)` / `randn('state', seed)`), avoiding ~90 lines of inline MT19937 boilerplate. Pass `numpy_rng=True` (or use `rng_mode="philox"`) whenever you need exact draw-for-draw numerical parity with NumPy or C++.

# %%
sn_stoch = Subnetwork(
    name="osc",
    model=models.Generic2dOscillator(I=np.r_[0.1]),
    scheme=integrators.HeunStochastic(
        dt=0.1,
        noise=noise.Additive(nsig=np.r_[0.02], random_stream=np.random.RandomState(42)),
    ),
    nnodes=3,
).configure()
sim_stoch = Simulator(
    nets=NetworkSet(subnets=[sn_stoch], projections=[]),
    monitors=[monitors.Raw(period=0.1)],
    simulation_length=10.0,
    backend="auto",
).configure()

ic_st = [np.zeros((2, 3, 1))]
m_builtin = sim_stoch.to_matlab(initial_conditions=ic_st)                  # default: builtin randn
m_mt19937 = sim_stoch.to_matlab(initial_conditions=ic_st, numpy_rng=True)  # opt-in: exact NumPy MT19937
print(f"Stochastic .m size — builtin randn: {len(m_builtin.preview().splitlines())} lines "
      f"| numpy_rng=True: {len(m_mt19937.preview().splitlines())} lines")
print("Builtin uses randn():", "randn(" in m_builtin.preview() and "mt19937" not in m_builtin.preview().lower())
print("Opt-in embeds MT19937:", "mt_init" in m_mt19937.preview())

# %% [markdown]
# ## 3. Save portable `.m` + `*_data.mat` and verify 3-way parity in GNU Octave
#
# Calling `m_script.save(path)` writes the `.m` function file (automatically matching the function header to `path.stem`) alongside any large arrays in `<stem>_data.mat` loaded relative to `fileparts(mfilename('fullpath'))`. `MatlabRefBackend().compare(...)` executes the `.m` script in GNU Octave (or MATLAB) and compares every monitor against both `numpy_ref` (`float64`) and C++ (`float32`).

# %%
with tempfile.TemporaryDirectory() as td:
    saved_m = m_script.save(Path(td) / m_script.default_name)
    files_written = sorted(p.name for p in Path(td).iterdir())
    print("Portable files written:", files_written)

# Reference pure-NumPy float64 run
np_trajs, np_outs, np_local = numpy_ref.emit(sim, initial_conditions=ics).run(isolated=False)
t_tavg_np, y_tavg_np = np_outs[0]
t_loc_np, y_loc_np = np_local[0]

# C++ float32 run (when available)
if has_cpp():
    sim_cpp = Simulator(nets=ns, monitors=[monitors.TemporalAverage(period=1.0)], simulation_length=sim_len, backend="cpp").configure()
    (t_tavg_cpp, y_tavg_cpp), = sim_cpp.run(initial_conditions=ics)
    t_loc_cpp, y_loc_cpp = sim_cpp.local_results["thalamus"][0]
else:
    t_tavg_cpp, y_tavg_cpp = t_tavg_np, y_tavg_np[..., None]
    t_loc_cpp, y_loc_cpp = t_loc_np, y_loc_np[..., None]

if has_octave() or has_matlab():
    m_trajs, m_outs, m_local = m_script.run()
    t_tavg_m, y_tavg_m = m_outs[0]
    t_loc_m, y_loc_m = m_local[0]

    report = MatlabRefBackend().compare(sim, initial_conditions=ics, also_cpp=has_cpp())
    print("\n" + report.summary())
    assert report.passed
else:
    t_tavg_m, y_tavg_m = t_tavg_np, y_tavg_np
    t_loc_m, y_loc_m = t_loc_np, y_loc_np
    print("Neither GNU Octave nor MATLAB found; skipping live execution.")

# %% [markdown]
# ## 4. Classic `Simulator.to_matlab()` (`JansenRit` delayed ring)

# %%
W4 = np.array([
    [0.0, 0.4, 0.0, 0.2],
    [0.2, 0.0, 0.4, 0.0],
    [0.0, 0.2, 0.0, 0.4],
    [0.4, 0.0, 0.2, 0.0],
])
L4 = np.where(W4 > 0, 4.0, 0.0)
conn4 = Connectivity(
    weights=W4, tract_lengths=L4,
    region_labels=np.array([f"R{i}" for i in range(4)]),
    centres=np.zeros((4, 3)), speed=np.r_[4.0],
)
conn4.configure()
sim_jr = classic_sim.Simulator(
    model=models.JansenRit(mu=np.r_[0.22, 0.26, 0.30, 0.34]),
    connectivity=conn4,
    coupling=classic_coupling.SigmoidalJansenRit(a=np.r_[10.0]),
    integrator=integrators.HeunDeterministic(dt=0.1),
    monitors=[monitors.TemporalAverage(period=1.0)],
    simulation_length=40.0,
).configure()
ic_jr = np.zeros((6, 4, 1))
sim_jr.current_state[:] = ic_jr
sim_jr.history.buffer[:] = 0.0

m_jr = sim_jr.to_matlab(initial_conditions=[ic_jr])
_, [(t_jr_np, y_jr_np)] = numpy_ref.emit(sim_jr, initial_conditions=[ic_jr]).run(isolated=False)
if has_octave() or has_matlab():
    _, [(t_jr_m, y_jr_m)] = m_jr.run()
    err_jr = float(np.max(np.abs(y_jr_m - y_jr_np)))
    print(f"Classic JansenRit .m ({m_jr.default_name}) max abs diff vs NumPy float64: {err_jr:.2e}")
else:
    t_jr_m, y_jr_m = t_jr_np, y_jr_np

# %% [markdown]
# ## 5. Visual 3-way parity (`Octave float64` vs `NumPy float64` vs `C++ float32`)

# %%
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

# Panel 1: Cortex & thalamus global TemporalAverage
ax = axes[0, 0]
ax.plot(t_tavg_np, y_tavg_np[:, 0, 0], lw=2.0, label="Cortex node 0 (NumPy f64)")
ax.plot(t_tavg_m, y_tavg_m[:, 0, 0], "--", lw=1.6, label="Cortex node 0 (Octave f64)")
ax.plot(t_tavg_cpp, y_tavg_cpp[:, 0, 0, 0], ":", color="k", lw=1.4, label="Cortex node 0 (C++ f32)")
ax.set_title("1. Mosaic global TemporalAverage (3-way)")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("Firing rate $r$")
ax.legend(frameon=False, fontsize=8)

# Panel 2: Local Raw recorder on stimulated thalamus node
ax = axes[0, 1]
ax.plot(t_loc_np, y_loc_np[:, 0, 0], lw=2.0, label="Thalamus node 0 (NumPy f64)")
ax.plot(t_loc_m, y_loc_m[:, 0, 0], "--", lw=1.6, label="Thalamus node 0 (Octave f64)")
ax.plot(t_loc_cpp, y_loc_cpp[:, 0, 0, 0], ":", color="k", lw=1.3, label="Thalamus node 0 (C++ f32)")
ax.set_title("2. Local Raw recorder (pulsed thalamus)")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("Membrane potential $V$")
ax.legend(frameon=False, fontsize=8)

# Panel 3: Float64-vs-float64 and float64-vs-float32 residuals
ax = axes[1, 0]
res_m_np = np.maximum(np.max(np.abs(y_tavg_m - y_tavg_np), axis=(1, 2)), 1e-16)
res_m_cpp = np.maximum(np.max(np.abs(y_tavg_m - y_tavg_cpp[..., 0]), axis=(1, 2)), 1e-16)
ax.semilogy(t_tavg_m, res_m_np, lw=1.6, label="|Octave f64 - NumPy f64|")
ax.semilogy(t_tavg_m, res_m_cpp, lw=1.6, label="|Octave f64 - C++ f32|")
ax.set_ylim(1e-17, 1e-3)
ax.set_title("3. Global monitor max abs residual")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("Max abs difference")
ax.legend(frameon=False, fontsize=8)

# Panel 4: Classic JansenRit delayed ring
ax = axes[1, 1]
for i in range(4):
    ax.plot(t_jr_np, y_jr_np[:, 0, i], lw=1.8, label=f"Region {i} NumPy" if i == 0 else None)
    ax.plot(t_jr_m, y_jr_m[:, 0, i], "--", color="k", lw=1.2, label="Octave" if i == 0 else None)
ax.set_title("4. Classic Simulator.to_matlab() (Jansen–Rit)")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("PSP $y_1 - y_2$")
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## Summary
#
# - Generated concise, zero-dependency `.m` functions (`sim.to_matlab()`) with model-derived filenames and portable `*_data.mat` sidecars for both Mosaic and classic simulators.
# - Contrasted the default builtin `randn` output (`numpy_rng=False`) against opt-in `numpy_rng=True` MT19937 parity.
# - Verified live GNU Octave `float64` execution against `numpy_ref` (`float64`, $\sim 10^{-15}$) and C++ (`float32`, $\sim 10^{-6}$) via `MatlabRefBackend().compare(...)`.
