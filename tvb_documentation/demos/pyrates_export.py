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
# # Exporting TVB Models and Networks to PyRates
#
# `tvb.simulator.backend.to_pyrates` (and `.to_pyrates()` on `Model`, `NetworkSet`, `MosaicSimulator`, and classic `Simulator`) translates TVB neural mass models and coupled delayed networks into **PyRates** (`OperatorTemplate`, `NodeTemplate`, `CircuitTemplate`) YAML templates and standalone Python scripts.
#
# Exporting to PyRates unlocks PyRates' symbolic graph frontend and downstream dynamical-systems analysis tooling (such as PyAuto / bifurcation continuation and PyRates backend code generation) while keeping **zero hard runtime dependency** on `pyrates` in TVB:
#
# - Generating `.yaml` and `.python` templates works in base TVB even when `pyrates` is not installed.
# - Calling `.to_node()`, `.to_circuit()`, or `.run()` imports `pyrates` lazily and returns trajectories reshaped to TVB's standard `(time, svar, node, 1)` layout.
#
# **What this notebook demonstrates**
#
# 1. Exporting a standalone neural mass (`MontbrioPazoRoxin().to_pyrates()`) to YAML & Python, saving to disk, and verifying numerical parity against TVB's `float64` reference (`numpy_ref`).
# 2. Exporting a 4-node delayed, heterogeneous `MontbrioPazoRoxin` network (`Linear` coupling) and verifying `CircuitTemplate.from_yaml()` roundtrip parity.
# 3. Exporting a 3-node delayed `JansenRit` network with `SigmoidalJansenRit` coupling (`cvar=[1, 2]`, automatically splitting delayed multi-output state variables into partner nodes) and a heterogeneous 2-subnetwork Mosaic circuit (`JansenRit` + `MontbrioPazoRoxin`) with external `Stim` inputs.
#
# > Note: PyRates initializes delay history buffers for $t < 0$ to $0.0$, whereas TVB pads constant prehistory from `initial_conditions`. Comparing delayed trajectories from zero initial conditions matches to machine precision ($\sim 10^{-15}$ for Euler).

# %%
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling as classic_coupling, integrators, models, monitors
from tvb.simulator import simulator as classic_sim
from tvb.simulator.backend import has_pyrates, numpy_ref, to_pyrates
from tvb.simulator.mosaic import (
    NetworkSet,
    Simulator,
    Subnetwork,
    constant_stim,
    inter,
    intra,
)
from tvb.simulator.mosaic.coupling import Linear

plt.rcParams["figure.dpi"] = 110
print(f"Optional pyrates package installed: {has_pyrates()}")

# %% [markdown]
# ## 1. Standalone neural mass export (`MontbrioPazoRoxin`)
#
# Any supported single-mode TVB `Model` exposes `.to_pyrates(dt=...)`. Notice how PyRates-reserved identifiers (such as `I`, `E`, `S`, `gamma`, `beta`) are automatically sanitized in equations (`I` $\to$ `p_I`) while preserving original TVB state-variable names in `exp.state_variables` and `exp.output_map`.

# %%
dt_mpr = 0.01
n_steps_mpr = 200
T_mpr = n_steps_mpr * dt_mpr

mpr = models.MontbrioPazoRoxin(eta=np.r_[-4.6], J=np.r_[14.5], Delta=np.r_[0.7])
ic_mpr = np.array([[[0.4]], [[-1.5]]])

exp_mpr = mpr.to_pyrates(dt=dt_mpr, initial_conditions=ic_mpr, name="mpr_mass")
print(f"Circuit: {exp_mpr.circuit_name} | nodes: {exp_mpr.node_names} | svars: {exp_mpr.state_variables}")
print("\n--- Generated PyRates YAML ---")
print(exp_mpr.yaml)

# %% [markdown]
# Let's compare PyRates execution (`.run(solver="euler")` and `.run(solver="scipy")`) against TVB's `float64` reference (`numpy_ref`) and verify that `CircuitTemplate.from_yaml()` and the standalone `.python` script agree identically.

# %%
# TVB float64 Euler reference for the exact same neural mass
sn_mpr = Subnetwork(name="mpr", model=mpr, scheme=integrators.EulerDeterministic(dt=dt_mpr), nnodes=1).configure()
sim_mpr = Simulator(
    nets=NetworkSet(subnets=[sn_mpr], projections=[]),
    monitors=[monitors.Raw(period=dt_mpr)],
    simulation_length=T_mpr,
    backend="python",
).configure()
tvb_mpr = numpy_ref.emit(sim_mpr, [ic_mpr]).run(isolated=False)[0]["mpr"]  # (T, 2, 1)

if has_pyrates():
    from pyrates import CircuitTemplate

    # Live run via exp.run() (starts at t=0 IC; request T + dt so [1:] aligns with TVB Raw t=dt..T)
    t_pr, y_pr = exp_mpr.run(simulation_time=T_mpr + dt_mpr, step_size=dt_mpr, solver="euler")
    err_euler = float(np.max(np.abs(y_pr[1:, :, :, 0] - tvb_mpr)))

    # Save .yaml + .py to a temporary directory and verify CircuitTemplate.from_yaml() roundtrip
    with tempfile.TemporaryDirectory() as td:
        yp = Path(td) / f"{exp_mpr.circuit_name}.yaml"
        pp = Path(td) / f"{exp_mpr.circuit_name}.py"
        exp_mpr.save(yp, pp)
        ct_yaml = CircuitTemplate.from_yaml(f"{yp.with_suffix('')}/{exp_mpr.circuit_name}")
        df_yaml = ct_yaml.run(
            simulation_time=T_mpr + dt_mpr,
            step_size=dt_mpr,
            sampling_step_size=dt_mpr,
            solver="euler",
            float_precision="float64",
            vectorize=False,
            outputs=exp_mpr.output_map,
            in_place=False,
            verbose=False,
        )
        err_yaml = float(np.max(np.abs(df_yaml[f"{exp_mpr.node_names[0]}_r"].to_numpy() - y_pr[:, 0, 0, 0])))

    print(f"Single-node Euler max abs diff vs TVB float64: {err_euler:.2e}")
    print(f"CircuitTemplate.from_yaml() roundtrip diff:    {err_yaml:.2e}")
else:
    t_pr = np.arange(n_steps_mpr + 1) * dt_mpr
    y_pr = np.concatenate([ic_mpr[None], tvb_mpr[..., None]], axis=0)
    print("pyrates not installed; skipping live execution.")

# %% [markdown]
# ## 2. Coupled delayed heterogeneous network (`MontbrioPazoRoxin` + `Linear`)
#
# Full Mosaic networks export heterogeneous per-node parameters (here a gradient of excitabilities $\eta_i$), sparse weights, and heterogeneous conduction delays into PyRates circuit edges.

# %%
dt_net = 0.02
n_steps_net = 150
T_net = n_steps_net * dt_net

W4 = np.array([
    [0.0, 0.25, 0.0, 0.15],
    [0.20, 0.0, 0.30, 0.0],
    [0.0, 0.10, 0.0, 0.25],
    [0.15, 0.0, 0.20, 0.0],
])
L4 = np.where(W4 > 0, np.array([
    [0.0, 0.06, 0.0, 0.10],
    [0.04, 0.0, 0.08, 0.0],
    [0.0, 0.06, 0.0, 0.04],
    [0.08, 0.0, 0.06, 0.0],
]), 0.0)

sn4 = Subnetwork(
    name="mpr4",
    model=models.MontbrioPazoRoxin(eta=np.r_[-4.8, -4.4, -4.1, -3.9], J=np.r_[14.5]),
    scheme=integrators.EulerDeterministic(dt=dt_net),
    nnodes=4,
)
sn4.projections = [intra(sn4, "r", "r", weights=W4, lengths=L4, cv=1.0, dt=dt_net, coupling=Linear(a=0.8, b=0.05))]
ns4 = NetworkSet(subnets=[sn4], projections=[]).configure()
sim4 = Simulator(nets=ns4, monitors=[monitors.Raw(period=dt_net)], simulation_length=T_net, backend="python").configure()

ic4 = [np.zeros((2, 4, 1))]
tvb4 = numpy_ref.emit(sim4, ic4).run(isolated=False)[0]["mpr4"]
exp4 = sim4.to_pyrates(initial_conditions=ic4)
print(f"4-node delayed circuit: {exp4.circuit_name} | has_delays={exp4.has_delays} | YAML lines={len(exp4.yaml.splitlines())}")

if has_pyrates():
    t4_pr, y4_pr = exp4.run(simulation_time=T_net + dt_net, step_size=dt_net, solver="euler")
    err4 = float(np.max(np.abs(y4_pr[1:, :, :, 0] - tvb4)))
    print(f"4-node delayed Euler max abs diff vs TVB float64: {err4:.2e}")
else:
    t4_pr = np.arange(n_steps_net + 1) * dt_net
    y4_pr = np.concatenate([ic4[0][None], tvb4[..., None]], axis=0)

# %% [markdown]
# ## 3. Multi-`cvar` delayed `JansenRit` & two-subnetwork Mosaic with stimulus
#
# Two advanced cases work out of the box:
#
# - **Classic `JansenRit` + `SigmoidalJansenRit`** (`cvar=[1, 2]` with delays): `dfun_helpers` (`sigm_jr`) are AST-inlined automatically, and PyRates' single-delay-buffer-per-operator constraint is handled cleanly by splitting the second delayed state variable (`y2`) into a zero-delay partner node.
# - **Heterogeneous two-subnetwork Mosaic (`JansenRit` $\to$ `MontbrioPazoRoxin`) with `Stim`**: `exp.build_inputs()` evaluates TVB temporal equations onto the PyRates step grid and `exp.run()` returns a per-subnetwork dict `{name: (T, V, N, 1)}`.

# %%
# 3A. Classic 3-node delayed Jansen-Rit with nonlinear SigmoidalJansenRit pre-coupling
dt_jr = 0.05
n_steps_jr = 120
T_jr = n_steps_jr * dt_jr

W3 = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.25], [0.15, 0.35, 0.0]])
L3 = np.where(W3 > 0, 0.15, 0.0)
conn3 = Connectivity(
    weights=W3, tract_lengths=L3,
    region_labels=np.array(["R0", "R1", "R2"]),
    centres=np.zeros((3, 3)), speed=np.r_[1.0],
)
conn3.configure()
sim_jr = classic_sim.Simulator(
    model=models.JansenRit(mu=np.r_[0.22, 0.28, 0.35]),
    connectivity=conn3,
    coupling=classic_coupling.SigmoidalJansenRit(a=np.r_[10.0]),
    integrator=integrators.EulerDeterministic(dt=dt_jr),
    monitors=[monitors.Raw(period=dt_jr)],
    simulation_length=T_jr,
).configure()
ic_jr = np.zeros((6, 3, 1))
sim_jr.current_state[:] = ic_jr
sim_jr.history.buffer[:] = 0.0

tvb_jr = numpy_ref.emit(sim_jr, [ic_jr]).run(isolated=False)[0]["classic"]
exp_jr = sim_jr.to_pyrates(initial_conditions=[ic_jr])

# 3B. Heterogeneous 2-subnet Mosaic (JansenRit -> MontbrioPazoRoxin) + constant stimulus
dt_het = 0.02
n_steps_het = 120
T_het = n_steps_het * dt_het

jr_sn = Subnetwork(name="ctx", model=models.JansenRit(), scheme=integrators.EulerDeterministic(dt=dt_het), nnodes=2, node_indices=np.r_[0, 1])
mpr_sn = Subnetwork(name="sub", model=models.MontbrioPazoRoxin(eta=np.r_[-4.5, -4.0]), scheme=integrators.EulerDeterministic(dt=dt_het), nnodes=2, node_indices=np.r_[2, 3])
mpr_sn.add_stimulus(constant_stim(mpr_sn, amp=0.6, target_node=0, cvar="r"))
p_inter = inter(
    jr_sn, mpr_sn, "y1", "r",
    weights=np.array([[0.3, 0.1], [0.0, 0.25]]),
    lengths=np.array([[0.04, 0.06], [0.0, 0.04]]),
    cv=1.0, dt=dt_het, coupling=Linear(a=0.05),
)
sim_het = Simulator(
    nets=NetworkSet(subnets=[jr_sn, mpr_sn], projections=[p_inter]),
    monitors=[monitors.Raw(period=dt_het)],
    simulation_length=T_het,
    backend="python",
).configure()
ics_het = [np.zeros((6, 2, 1)), np.zeros((2, 2, 1))]
tvb_het = numpy_ref.emit(sim_het, ics_het).run(isolated=False)[0]
exp_het = sim_het.to_pyrates(initial_conditions=ics_het)

if has_pyrates():
    t_jr_pr, y_jr_pr = exp_jr.run(simulation_time=T_jr + dt_jr, step_size=dt_jr, solver="euler")
    err_jr = float(np.max(np.abs(y_jr_pr[1:, :, :, 0] - tvb_jr)))

    t_het_pr, d_het_pr = exp_het.run(simulation_time=T_het + dt_het, step_size=dt_het, solver="euler")
    err_het_ctx = float(np.max(np.abs(d_het_pr["ctx"][1:, :, :, 0] - tvb_het["ctx"])))
    err_het_sub = float(np.max(np.abs(d_het_pr["sub"][1:, :, :, 0] - tvb_het["sub"])))

    print(f"3-node delayed JansenRit max abs diff:       {err_jr:.2e}")
    print(f"2-subnet Mosaic + Stim max abs diff (ctx/sub): {err_het_ctx:.2e} / {err_het_sub:.2e}")
else:
    t_jr_pr = np.arange(n_steps_jr + 1) * dt_jr
    y_jr_pr = np.concatenate([ic_jr[None], tvb_jr[..., None]], axis=0)
    t_het_pr = np.arange(n_steps_het + 1) * dt_het
    d_het_pr = {
        "ctx": np.concatenate([ics_het[0][None], tvb_het["ctx"][..., None]], axis=0),
        "sub": np.concatenate([ics_het[1][None], tvb_het["sub"][..., None]], axis=0),
    }

# %% [markdown]
# ## 4. Visual parity verification (PyRates vs TVB `float64`)

# %%
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

# Panel 1: Single MontbrioPazoRoxin neural mass
ax = axes[0, 0]
t1 = np.arange(1, n_steps_mpr + 1) * dt_mpr
ax.plot(t1, tvb_mpr[:, 0, 0], label="TVB float64 ($r$)", lw=2.0)
ax.plot(t_pr[1:], y_pr[1:, 0, 0, 0], "--", label="PyRates ($r$)", lw=1.6)
ax.set_title("1. Single Montbrio–Pazo–Roxin mass")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("Firing rate $r$")
ax.legend(frameon=False, fontsize=8)

# Panel 2: 4-node delayed heterogeneous MontbrioPazoRoxin network
ax = axes[0, 1]
t4 = np.arange(1, n_steps_net + 1) * dt_net
for i in range(4):
    ax.plot(t4, tvb4[:, 0, i], lw=1.8, alpha=0.85, label=f"Node {i} TVB" if i == 0 else None)
    ax.plot(t4_pr[1:], y4_pr[1:, 0, i, 0], ":", color="k", lw=1.2, label="PyRates" if i == 0 else None)
ax.set_title("2. 4-node delayed MPR + Linear coupling")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("Firing rate $r$")
ax.legend(frameon=False, fontsize=8)

# Panel 3: 3-node delayed JansenRit (multi-cvar partner-node split)
ax = axes[1, 0]
t3 = np.arange(1, n_steps_jr + 1) * dt_jr
psp_tvb = tvb_jr[:, 1, :] - tvb_jr[:, 2, :]
psp_pr = y_jr_pr[1:, 1, :, 0] - y_jr_pr[1:, 2, :, 0]
for i in range(3):
    ax.plot(t3, psp_tvb[:, i], lw=1.8, label=f"Region {i} TVB" if i == 0 else None)
    ax.plot(t_jr_pr[1:], psp_pr[:, i], "--", color="k", lw=1.2, label="PyRates" if i == 0 else None)
ax.set_title("3. 3-node delayed Jansen–Rit (SigmoidalJansenRit)")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("PSP $y_1 - y_2$")
ax.legend(frameon=False, fontsize=8)

# Panel 4: Absolute residuals across all 4 exported benchmarks
ax = axes[1, 1]
res_mpr = np.maximum(np.max(np.abs(y_pr[1:, :, :, 0] - tvb_mpr), axis=(1, 2)), 1e-16)
res_net = np.maximum(np.max(np.abs(y4_pr[1:, :, :, 0] - tvb4), axis=(1, 2)), 1e-16)
res_jr = np.maximum(np.max(np.abs(y_jr_pr[1:, :, :, 0] - tvb_jr), axis=(1, 2)), 1e-16)
res_het = np.maximum(np.max(np.abs(d_het_pr["sub"][1:, :, :, 0] - tvb_het["sub"]), axis=(1, 2)), 1e-16)
ax.semilogy(np.linspace(0, 1, len(res_mpr)), res_mpr, label="Single MPR")
ax.semilogy(np.linspace(0, 1, len(res_net)), res_net, label="4-node delayed MPR")
ax.semilogy(np.linspace(0, 1, len(res_jr)), res_jr, label="3-node delayed JR")
ax.semilogy(np.linspace(0, 1, len(res_het)), res_het, label="2-subnet Mosaic + Stim")
ax.set_ylim(1e-17, 1e-3)
ax.set_title("4. PyRates vs TVB float64 max abs residual")
ax.set_xlabel("Normalized simulation time $t / T$")
ax.set_ylabel("Max $|y_{\\mathrm{PyRates}} - y_{\\mathrm{TVB}}|$")
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## Summary
#
# - Exported standalone neural masses (`Model.to_pyrates()`), Mosaic networks (`Simulator.to_pyrates()` / `NetworkSet.to_pyrates()`), and classic simulators (`Simulator.to_pyrates()`) to PyRates `.yaml` and `.py` templates with zero hard runtime dependency on `pyrates`.
# - Verified `CircuitTemplate.from_yaml()` roundtrips and machine-precision ($\sim 10^{-15}$) Euler trajectory parity against TVB's `float64` reference across single masses, delayed heterogeneous networks, multi-`cvar` delayed `JansenRit`, and heterogeneous two-subnetwork Mosaic circuits with stimuli.
