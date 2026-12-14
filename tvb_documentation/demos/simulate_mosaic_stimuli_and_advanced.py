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
# # Mosaic External Stimuli, Local Recorders, and Connectome Merging
#
# Beyond autonomous coupled dynamics, mosaic networks support spatially targeted external drives, per-subnetwork recording, and full-connectome output alignment. An external stimulus adds a scaled spatiotemporal drive directly to the target subnetwork's coupling variable:
#
# $$C_i^{\text{total}}(t) = C_i^{\text{intra}}(t) + C_i^{\text{inter}}(t) + s_{\text{stim}} \, w_i^{\text{stim}} \, I(t)$$
#
# This notebook walks through: (1) constant and pulse-train stimulation with `constant_stim` and `pulse_stim`, (2) per-subnetwork recording via `Subnetwork(..., monitors=[...])` and `sim.local_results`, (3) connectome-ordered merged output via `node_indices`, (4) anatomical wiring via `inter(..., connectivity=...)`, and (5) seeded reproducibility via `random_state`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import models, integrators, monitors
from tvb.simulator.mosaic import (
    Subnetwork,
    NetworkSet,
    Simulator,
    inter,
    constant_stim,
    pulse_stim,
)

n_nodes = 5
dt = 0.1  # integration step [ms]

# %% [markdown]
# ---
# ## 1. Constant-bias external stimulus (`constant_stim`)
#
# `constant_stim(subnet, amp=..., target_node=..., cvar=...)` constructs a constant-amplitude regional stimulus without manually building a connectivity or `StimuliRegion` pattern. We stimulate node 0 of a 5-node uncoupled `Generic2dOscillator` subnetwork and compare against node 4 and an unstimulated control run.

# %%
def make_g2d_subnet(name="net", nnodes=n_nodes, mon_list=None):
    """Build a Generic2dOscillator subnetwork with EulerDeterministic(dt=0.1)."""
    return Subnetwork(
        name=name,
        model=models.Generic2dOscillator(),
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=nnodes,
        monitors=mon_list or [],
    )


subnet_stim = make_g2d_subnet()
subnet_stim.add_stimulus(constant_stim(subnet_stim, amp=1.0, target_node=0, cvar="V"))
sim_stim = Simulator(
    nets=NetworkSet(subnets=[subnet_stim], projections=[]),
    simulation_length=200.0,
    monitors=[monitors.Raw()],
)
((t_stim, y_stim),) = sim_stim.run(initial_conditions=[subnet_stim.zero_states()])

subnet_ctrl = make_g2d_subnet()
sim_ctrl = Simulator(
    nets=NetworkSet(subnets=[subnet_ctrl], projections=[]),
    simulation_length=200.0,
    monitors=[monitors.Raw()],
)
((t_ctrl, y_ctrl),) = sim_ctrl.run(initial_conditions=[subnet_ctrl.zero_states()])

print(f"Output shape: {y_stim.shape} -> (n_time, n_vois, n_nodes, 1)")

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

axes[0].plot(t_stim, y_stim[:, 0, 0, 0], label="Stimulated run — node 0", color="tab:red")
axes[0].plot(t_ctrl, y_ctrl[:, 0, 0, 0], label="Control run — node 0", color="tab:grey", linestyle="--")
axes[0].set_ylabel("V (a.u.)")
axes[0].set_title("Node 0 (constant DC bias applied)")
axes[0].legend(loc="upper right", fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(t_stim, y_stim[:, 0, 4, 0], label="Stimulated run — node 4", color="tab:blue")
axes[1].plot(t_ctrl, y_ctrl[:, 0, 4, 0], label="Control run — node 4", color="tab:grey", linestyle="--")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("V (a.u.)")
axes[1].set_title("Node 4 (unstimulated — identical to control)")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(alpha=0.3)

fig.suptitle("Section 1 — Constant-bias stimulus: stimulated vs. unstimulated node", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 2. Pulse-train stimulus (`pulse_stim`)
#
# `pulse_stim` builds a periodic rectangular pulse train parameterized by `amp`, `onset`, `period`, and `pulse_width` (all times in ms). Its underlying temporal equation remains accessible via `stim.stimulus.temporal.evaluate(...)`.

# %%
subnet_pt = make_g2d_subnet()
stim_pt = pulse_stim(
    subnet_pt,
    amp=1.0,
    onset=10.0,
    period=30.0,
    pulse_width=8.0,
    target_node=0,
    cvar="V",
    scale=2.0,
)
subnet_pt.add_stimulus(stim_pt)

t_eval = np.linspace(0.0, 200.0, 2000)
waveform = stim_pt.stimulus.temporal.evaluate(t_eval)

sim_pt = Simulator(
    nets=NetworkSet(subnets=[subnet_pt], projections=[]),
    simulation_length=200.0,
    monitors=[monitors.Raw()],
)
((t_pt, y_pt),) = sim_pt.run(initial_conditions=[subnet_pt.zero_states()])

fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

axes[0].fill_between(t_eval, waveform * 0.5, alpha=0.25, color="tab:orange", label="Pulse envelope (scaled)")
axes[0].plot(t_pt, y_pt[:, 0, 0, 0], color="tab:red", label="Node 0 V (stimulated)")
axes[0].set_ylabel("V (a.u.)")
axes[0].set_title("Node 0 — PulseTrain response (onset=10 ms, T=30 ms, τ=8 ms)")
axes[0].legend(loc="upper right", fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(t_pt, y_pt[:, 0, 4, 0], color="tab:blue", label="Node 4 V (unstimulated)")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("V (a.u.)")
axes[1].set_title("Node 4 — no stimulus applied")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(alpha=0.3)

fig.suptitle("Section 2 — PulseTrain stimulus response", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 3. Spatial selectivity via `weight=`
#
# Passing a per-node vector `weight=[1, 1, 0, 0, 0]` to `constant_stim` directs input exclusively to nodes 0 and 1 while leaving nodes 2–4 completely unforced.

# %%
subnet_sel = make_g2d_subnet()
subnet_sel.add_stimulus(
    constant_stim(subnet_sel, amp=1.5, weight=[1, 1, 0, 0, 0], cvar="V")
)
sim_sel = Simulator(
    nets=NetworkSet(subnets=[subnet_sel], projections=[]),
    simulation_length=150.0,
    monitors=[monitors.Raw()],
)
((_, y_sel),) = sim_sel.run(initial_conditions=[subnet_sel.zero_states()])

mean_abs_v = np.abs(y_sel[:, 0, :, 0]).mean(axis=0)
print("Mean |V| per node:", np.round(mean_abs_v, 4))
assert mean_abs_v[0] != mean_abs_v[2]

fig, ax = plt.subplots(figsize=(7, 3.5))
colors = ["tab:red" if i < 2 else "tab:blue" for i in range(n_nodes)]
ax.bar(range(n_nodes), mean_abs_v, color=colors)
ax.set_xticks(range(n_nodes))
ax.set_xticklabels([f"Node {i}" for i in range(n_nodes)])
ax.set_ylabel("Mean |V| (a.u.)")
ax.set_title("Section 3 — Spatial selectivity: stimulated vs. unstimulated nodes")
ax.legend(handles=[
    Patch(color="tab:red", label="Stimulated (nodes 0, 1)"),
    Patch(color="tab:blue", label="Unstimulated (nodes 2–4)"),
], loc="upper right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 4. Effect of stimulus `scale`
#
# The `scale` parameter multiplies the spatiotemporal drive before it enters the target coupling variable.

# %%
scales = [0.1, 0.5, 1.0, 2.0, 5.0]
mean_v_node0 = []

for scale in scales:
    sn = make_g2d_subnet()
    sn.add_stimulus(constant_stim(sn, amp=1.0, target_node=0, cvar="V", scale=scale))
    sim_sw = Simulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        simulation_length=100.0,
        monitors=[monitors.Raw()],
    )
    ((_, y_sw),) = sim_sw.run(initial_conditions=[sn.zero_states()])
    mean_v_node0.append(float(y_sw[:, 0, 0, 0].mean()))

print("Scales:", scales)
print("Mean V at node 0:", np.round(mean_v_node0, 4).tolist())

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(scales, mean_v_node0, "o-", color="tab:purple", markersize=7, label="Node 0 mean V")
ax.set_xlabel("Stimulus scale (a.u.)")
ax.set_ylabel("Mean V at stimulated node 0 (a.u.)")
ax.set_title("Section 4 — Stimulus scale vs. mean membrane potential")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 5. Per-subnetwork monitors (`Subnetwork(..., monitors=[...])`)
#
# Passing TVB monitors directly to `Subnetwork(..., monitors=[...])` records each subnetwork independently without requiring global monitor concatenation—convenient when subnetworks expose different numbers of variables of interest. After `sim.run()`, outputs are retrieved via `sim.local_results` or `subnet.recorded`.

# %%
n_jr, n_g2d = 10, 10

subnet_jr = Subnetwork(
    name="jansen",
    model=models.JansenRit(),
    scheme=integrators.HeunDeterministic(dt=0.1),
    nnodes=n_jr,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
subnet_g2d = Subnetwork(
    name="g2d",
    model=models.Generic2dOscillator(),
    scheme=integrators.EulerDeterministic(dt=0.1),
    nnodes=n_g2d,
    monitors=[monitors.TemporalAverage(period=1.0)],
)

sim_rec = Simulator(
    nets=NetworkSet(subnets=[subnet_jr, subnet_g2d], projections=[]),
    simulation_length=100.0,
)
ic_rec = [subnet_jr.zero_states(), subnet_g2d.zero_states()]
results_rec = sim_rec.run(initial_conditions=ic_rec)
assert results_rec == []

(t_jr_rec, y_jr_rec) = sim_rec.local_results["jansen"][0]
(t_g2d_rec, y_g2d_rec) = subnet_g2d.recorded[0]

print(f"Global results (no global monitors): {results_rec}")
print(f"JansenRit local recorder           : t={t_jr_rec.shape}, y={y_jr_rec.shape}")
print(f"Generic2dOscillator local recorder : t={t_g2d_rec.shape}, y={y_g2d_rec.shape}")

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

for node in range(n_jr):
    axes[0].plot(t_jr_rec, y_jr_rec[:, 0, node, 0], alpha=0.6, linewidth=0.9,
                 label="Nodes 0–9" if node == 0 else None)
axes[0].set_ylabel("y₀ (mV)")
axes[0].set_title("JansenRit subnetwork — per-node y₀ (TemporalAverage, period=1 ms)")
axes[0].legend(loc="upper right", fontsize=8)
axes[0].grid(alpha=0.3)

for node in range(n_g2d):
    axes[1].plot(t_g2d_rec, y_g2d_rec[:, 0, node, 0], alpha=0.6, linewidth=0.9,
                 label="Nodes 0–9" if node == 0 else None)
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("V (a.u.)")
axes[1].set_title("Generic2dOscillator subnetwork — per-node V (TemporalAverage, period=1 ms)")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(alpha=0.3)

fig.suptitle("Section 5 — Per-subnetwork recorder monitors", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 6. Connectome-ordered output (merged mode)
#
# When every subnetwork specifies `node_indices` and exposes the same number of `variables_of_interest`, global monitors automatically scatter each subnetwork's output into its original connectome column order, producing a `(n_time, n_vois, n_total_regions, 1)` array.

# %%
conn76 = Connectivity.from_file()
conn76.configure()
n_total = conn76.number_of_regions

# Synthetic partition for demonstration (use anatomical labels for real analyses)
rng_part = np.random.RandomState(42)
ix = rng_part.randint(0, 2, size=n_total)
ctx_idx = np.where(ix == 0)[0]
thal_idx = np.where(ix == 1)[0]

jr_vois = ["y0", "y1"]
fhn_vois = ["xi", "alpha"]

cortex = Subnetwork(
    name="cortex",
    model=models.JansenRit(variables_of_interest=jr_vois),
    scheme=integrators.HeunDeterministic(dt=0.1),
    nnodes=len(ctx_idx),
    node_indices=ctx_idx,
)
thalamus = Subnetwork(
    name="thalamus",
    model=models.ReducedSetFitzHughNagumo(variables_of_interest=fhn_vois),
    scheme=integrators.HeunDeterministic(dt=0.1),
    nnodes=len(thal_idx),
    node_indices=thal_idx,
)

sim_merged = Simulator(
    nets=NetworkSet(subnets=[cortex, thalamus], projections=[]),
    simulation_length=10.0,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
((t_merged, y_merged),) = sim_merged.run(
    initial_conditions=[cortex.zero_states(), thalamus.zero_states()]
)
assert y_merged.shape == (10, 2, n_total, 1)
print(f"Merged output shape: {y_merged.shape} (n_time, n_vois, n_regions, 1)")

activity_map = y_merged[-1, 0, :, 0]
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.bar(ctx_idx, activity_map[ctx_idx], color="tab:red", width=1.0,
       label=f"Cortex (JansenRit, {len(ctx_idx)} nodes)")
ax.bar(thal_idx, activity_map[thal_idx], color="tab:cyan", width=1.0,
       label=f"Thalamus (FHN, {len(thal_idx)} nodes)")
ax.set_xlabel("Connectome node index")
ax.set_ylabel("VOI 0 at t = 10 ms (a.u.)")
ax.set_title(f"Section 6 — Merged connectome output ({n_total} regions)")
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 7. Structural wiring with `inter(..., connectivity=conn)`
#
# When `node_indices` are already set on both subnetworks, `inter(..., connectivity=conn76)` extracts the matching sub-matrix of weights and tract lengths automatically—omitting explicit `source_indices`, `target_indices`, and `dt`.

# %%
def build_partition_subnets():
    """Create fresh cortex and thalamus subnetworks on the 76-region partition."""
    ctx_ = Subnetwork(
        name="cortex",
        model=models.JansenRit(variables_of_interest=jr_vois),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=len(ctx_idx),
        node_indices=ctx_idx,
    )
    thal_ = Subnetwork(
        name="thalamus",
        model=models.ReducedSetFitzHughNagumo(variables_of_interest=fhn_vois),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=len(thal_idx),
        node_indices=thal_idx,
    )
    return ctx_, thal_


ctx_iso, thal_iso = build_partition_subnets()
sim_iso = Simulator(
    nets=NetworkSet(subnets=[ctx_iso, thal_iso], projections=[]),
    simulation_length=100.0,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
((t_iso, y_iso),) = sim_iso.run(
    initial_conditions=[ctx_iso.zero_states(), thal_iso.zero_states()]
)

ctx_wired, thal_wired = build_partition_subnets()
proj_c2t = inter(
    ctx_wired,
    thal_wired,
    source_cvar="y1",
    target_cvar="xi",
    connectivity=conn76,
    scale=1e-4,
    cv=3.0,
)
sim_wired = Simulator(
    nets=NetworkSet(subnets=[ctx_wired, thal_wired], projections=[proj_c2t]),
    simulation_length=100.0,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
((t_wired, y_wired),) = sim_wired.run(
    initial_conditions=[ctx_wired.zero_states(), thal_wired.zero_states()]
)

mean_thal_iso = y_iso[:, 0, thal_idx, 0].mean(axis=1)
mean_thal_wired = y_wired[:, 0, thal_idx, 0].mean(axis=1)
diff_rms = float(np.sqrt(np.mean((mean_thal_iso - mean_thal_wired) ** 2)))
print(f"RMS difference between isolated and wired thalamus ξ: {diff_rms:.6f}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t_iso, mean_thal_iso, label="Thalamus — isolated", color="tab:grey", linewidth=1.2)
ax.plot(t_wired, mean_thal_wired, label="Thalamus — with cortical input", color="tab:cyan", linewidth=1.2)
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Mean ξ across thalamus nodes (a.u.)")
ax.set_title("Section 7 — Cortex → thalamus projection via structural connectivity")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 8. Reproducibility with `random_state`
#
# Passing an integer seed to `sim.run(random_state=seed)` produces bit-identical initial conditions across independent runs, whereas `random_state=None` draws fresh samples each time.

# %%
def make_g2d_sim(simulation_length=100.0):
    sn = make_g2d_subnet(nnodes=10)
    return Simulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        simulation_length=simulation_length,
        monitors=[monitors.Raw()],
    )


((t_r1, y_r1),) = make_g2d_sim().run(random_state=42)
((t_r2, y_r2),) = make_g2d_sim().run(random_state=42)
assert np.array_equal(y_r1, y_r2)
print("Same seed (42): bit-identical ->", np.array_equal(y_r1, y_r2))

((_, y_r3),) = make_g2d_sim().run(random_state=None)
((_, y_r4),) = make_g2d_sim().run(random_state=None)
print("Unseeded (None): identical    ->", np.allclose(y_r3, y_r4))

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
node = 0

axes[0].plot(t_r1, y_r1[:, 0, node, 0], color="tab:blue", linewidth=2.0, label="Run 1 (seed=42)")
axes[0].plot(t_r2, y_r2[:, 0, node, 0], color="tab:orange", linewidth=1.0, linestyle="--", label="Run 2 (seed=42)")
axes[0].set_title("Same seed: trajectories overlap")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("V (node 0, a.u.)")
axes[0].legend(loc="upper right", fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(t_r1, y_r3[:, 0, node, 0], color="tab:green", linewidth=1.5, label="Run 3 (seed=None)")
axes[1].plot(t_r1, y_r4[:, 0, node, 0], color="tab:purple", linewidth=1.5, label="Run 4 (seed=None)")
axes[1].set_title("Unseeded: trajectories diverge")
axes[1].set_xlabel("Time (ms)")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(alpha=0.3)

fig.suptitle("Section 8 — Reproducibility: random_state=42 vs. random_state=None", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Summary
#
# | Feature | Mosaic API |
# |---|---|
# | Constant bias stimulus | `constant_stim(subnet, amp=..., target_node=..., cvar=...)` + `subnet.add_stimulus(...)` |
# | Pulse-train stimulus | `pulse_stim(subnet, amp=..., onset=..., period=..., pulse_width=..., cvar=...)` |
# | Spatial mask | `weight=[1, 1, 0, ...]` passed to `constant_stim` / `pulse_stim` |
# | Per-subnetwork recording | `Subnetwork(..., monitors=[...])` + `sim.local_results` / `subnet.recorded` |
# | Connectome-ordered output | `node_indices` on every subnetwork with matching `len(variables_of_interest)` |
# | Structural connectivity wiring | `inter(src, tgt, ..., connectivity=conn)` (infers `node_indices` and `dt`) |
# | Reproducibility | `sim.run(random_state=42)` |
#
# **Companion notebooks**
#
# - `simulate_mosaic_getting_started.ipynb` — Subnetworks, `inter()`, and backend cross-checks.
# - `simulate_mosaic_stochastic_and_bold.ipynb` — Stochastic integration and HRF `Bold` monitoring.
# - `simulate_mosaic_parameter_sweeps.ipynb` — Multithreaded SIMD parameter sweeps.
# - `simulate_mosaic_multi_dt.ipynb` — Per-subnetwork integration time steps (`multi-dt`).
