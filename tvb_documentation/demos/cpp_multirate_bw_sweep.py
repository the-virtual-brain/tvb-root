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
# # Multirate Neural Dynamics, Balloon–Windkessel Hemodynamics, and BOLD Response Sweeps
#
# Cortical and subcortical circuits often evolve on distinct intrinsic
# timescales, while fMRI BOLD reflects slow neurovascular coupling across
# complete integration windows. Here we couple two independent regional
# subnetworks updated at different rates ($\Delta t_{\text{fast}} = 2.5\text{ ms}$
# and $\Delta t_{\text{slow}} = 5.0\text{ ms}$), attach both global and
# subnetwork-local `BalloonWindkessel` monitors ($\Delta S/S$ fractional BOLD
# change), and sweep the fast neural decay rate $\gamma_{\text{fast}}$ across
# five values in parallel with `sweep()`.
#
# **What you'll learn**
#
# - How to run a multirate mosaic `NetworkSet` with `Simulator` (default `backend="auto"`)
# - How subnetwork-local monitors (`Subnetwork(..., monitors=[...])`) and `sim.local_results` record native update grids
# - How global vs. local `BalloonWindkessel` monitors differ under multirate sampling
# - How to extract and visualize BOLD response features (peak $\Delta S/S$, post-peak tail at 10 s, and integrated BOLD area) across a parameter sweep

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

from tvb.simulator import integrators
from tvb.simulator.backend import has_cpp, sweep
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork
from tvb.simulator.models.linear import Linear
from tvb.simulator.monitors import BalloonWindkessel, Raw

if not has_cpp():
    raise RuntimeError("This demo requires the compiled C++ backend (has_cpp() == False).")

MASTER_DT = 2.5   # ms
SLOW_DT = 5.0     # ms (two master ticks)
DURATION = 40_000.0  # ms = 40 s
GAMMAS = np.array([-0.0001, -0.0002, -0.0003, -0.0004, -0.0005], dtype=np.float32)
INITIAL = [np.ones((1, 2, 1)), np.ones((1, 2, 1))]


def build_network(fast_gamma, fast_monitors=None, slow_monitors=None):
    """Two uncoupled regional subnetworks with distinct integration time steps."""
    fast = Subnetwork(
        name="fast",
        nnodes=2,
        node_indices=np.array([0, 1]),
        model=Linear(gamma=np.array([float(fast_gamma)])),
        scheme=integrators.EulerDeterministic(dt=MASTER_DT),
        monitors=fast_monitors or [],
    )
    slow = Subnetwork(
        name="slow",
        nnodes=2,
        node_indices=np.array([2, 3]),
        model=Linear(gamma=np.array([-0.0002])),
        scheme=integrators.EulerDeterministic(dt=SLOW_DT),
        monitors=slow_monitors or [],
    )
    return NetworkSet(subnets=[fast, slow]).configure()


def bw_monitor(period):
    """Fractional Balloon–Windkessel BOLD monitor with explicit linear drive scaling."""
    return BalloonWindkessel(
        period=period,
        variables_of_interest=np.array([0]),
        drive_baseline=0.0,
        drive_scale=0.5,
    )


def initials():
    return [x.copy() for x in INITIAL]


# %% [markdown]
# ## 1. Multirate neural clocks and zero-order hold observation
#
# Each region follows $\dot{x} = \gamma x$ ($\gamma < 0$ in $\text{ms}^{-1}$),
# initialized at a unit perturbation $x(0) = 1$ above the resting baseline
# $x = 0$. The fast subnetwork updates every $2.5\text{ ms}$ while the slow
# subnetwork updates every $5.0\text{ ms}$.
#
# On each master tick ($2.5\text{ ms}$), a global `BalloonWindkessel` monitor
# gathers observations from both subnetworks—holding the slow subnetwork's most
# recent post-update value between its $5.0\text{ ms}$ steps—whereas a local
# `Subnetwork(..., monitors=[...])` samples only its own subnetwork's updates.
# Each 10 ms drive window average $\bar{x}$ maps to neurovascular inflow drive
# $(\bar{x} - \text{drive\_baseline}) \times \text{drive\_scale}\;[\text{s}^{-2}]$,
# integrated with RK4 over two $5\text{ ms}$ hemodynamic steps per 10 ms window.
#
# Below we inspect the native update cadences using local `Raw()` monitors on
# each subnetwork and `sim.local_results`.

# %%
ns_raw = build_network(GAMMAS[0], fast_monitors=[Raw()], slow_monitors=[Raw()])
sim_raw = Simulator(nets=ns_raw, simulation_length=12 * MASTER_DT).configure()
sim_raw.run(initial_conditions=initials())

fast_t, fast_raw = sim_raw.local_results["fast"][0]
slow_t, slow_raw = sim_raw.local_results["slow"][0]
np.testing.assert_array_equal(fast_t, MASTER_DT * np.arange(1, 13))
np.testing.assert_array_equal(slow_t, SLOW_DT * np.arange(1, 7))

fast_trace = fast_raw[:, 0, 0, 0]
slow_trace = slow_raw[:, 0, 0, 0]
assert np.all(np.diff(fast_trace) < 0) and np.all(np.diff(slow_trace) < 0)

held = np.r_[1.0, slow_trace][np.searchsorted(slow_t, fast_t, side="right")]
assert np.all(held[::2] == np.r_[1.0, slow_trace[:-1]])
assert np.all(held[1::2] == slow_trace)

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(fast_t, fast_trace, "o-", label="fast (dt = 2.5 ms)")
ax.step(fast_t, held, where="post", label="slow (zero-order hold on master clock)")
ax.plot(slow_t, slow_trace, "o", label="slow (dt = 5.0 ms updates)")
ax.set(
    xlabel="time (ms)",
    ylabel="observed neural state x (a.u.)",
    title="Multirate neural update cadences",
)
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Sweeping neural decay across Balloon–Windkessel monitors
#
# We sweep `fast.gamma` over five decay rates (time constants from $10\text{ s}$
# down to $2\text{ s}$) while keeping `slow.gamma` fixed at $-2\times 10^{-4}\text{ ms}^{-1}$
# ($5\text{ s}$). Both a global `BalloonWindkessel(period=1000.0)` monitor and a
# fast-local `BalloonWindkessel(period=2000.0)` monitor are recorded across the
# 40 s run. Output timestamps lie at the midpoints of complete output periods.

# %%
def run_bw_sweep(nstep):
    return sweep(
        build_network(GAMMAS[0]),
        nstep=nstep,
        width=4,
        workers=2,
        monitor="none",
        initial_states=initials(),
        bw={"global": bw_monitor(1000.0), "local": {"fast": bw_monitor(2000.0)}},
        **{"fast.gamma": GAMMAS},
    )


result = run_bw_sweep(int(DURATION / MASTER_DT))
global_t, global_y = result.bw_global
local_t, local_y = result.bw_local["fast"]

np.testing.assert_array_equal(result.sweep_values[:, 0], GAMMAS)
np.testing.assert_array_equal(global_t, np.arange(40) * 1000.0 + 500.0)
np.testing.assert_array_equal(local_t, np.arange(20) * 2000.0 + 1000.0)
assert global_y.shape == (5, 40, 1, 4, 1)
assert local_y.shape == (5, 20, 1, 2, 1)
assert np.isfinite(global_y).all() and np.isfinite(local_y).all()
for row in range(1, len(GAMMAS)):
    np.testing.assert_array_equal(global_y[row, :, :, 2:, :], global_y[0, :, :, 2:, :])

print("swept fast.gamma [1/ms]:", result.sweep_values[:, 0])
print("global BW (ms, shape):", global_t[[0, -1]], global_y.shape)
print("local fast BW (ms, shape):", local_t[[0, -1]], local_y.shape)

# %% [markdown]
# ## 3. Single-simulation parity and complete-window truncation
#
# Re-running the slowest and fastest $\gamma$ rows individually with
# `Simulator` (default `backend="auto"`) matches the sweep traces on both
# global and local BW monitors. A shorter $2.5\text{ s}$ sweep emits only the
# two complete global $1\text{ s}$ windows and one complete local $2\text{ s}$
# window, discarding the incomplete trailing period.

# %%
for row in (0, len(GAMMAS) - 1):
    ns_row = build_network(GAMMAS[row], fast_monitors=[bw_monitor(2000.0)])
    sim_row = Simulator(
        nets=ns_row,
        monitors=[bw_monitor(1000.0)],
        simulation_length=DURATION,
    ).configure()
    outputs = sim_row.run(initial_conditions=initials())
    local = sim_row.local_results

    for (times, data), expected in (
        (result.bw_global, outputs[0]),
        (result.bw_local["fast"], local["fast"][0]),
    ):
        np.testing.assert_array_equal(times, expected[0])
        np.testing.assert_allclose(data[row], expected[1], rtol=1e-6, atol=1e-10)

tail = run_bw_sweep(1000)  # 2500 ms
np.testing.assert_array_equal(tail.bw_global[0], [500.0, 1500.0])
np.testing.assert_array_equal(tail.bw_local["fast"][0], [1000.0])
np.testing.assert_allclose(tail.bw_global[1], global_y[:, :2], rtol=1e-6, atol=1e-10)
np.testing.assert_allclose(tail.bw_local["fast"][1], local_y[:, :1], rtol=1e-6, atol=1e-10)
print("Single-simulation parity and complete-period truncation verified.")

# %% [markdown]
# ## 4. BOLD response features across decay timescales
#
# Faster neural decay (more negative $\gamma$) reduces the total neurovascular
# drive delivered to the balloon model, lowering peak fractional BOLD change
# ($\max \Delta S/S$), accelerating return toward baseline at $10\text{ s}$,
# and reducing the time-integrated BOLD area ($\int (\Delta S/S)\,dt$). Meanwhile,
# the unperturbed slow region provides a fixed hemodynamic reference across all
# sweep rows.

# %%
fast_bold = global_y[:, :, 0, 0, 0]       # (sweep, time)
t_sec = global_t / 1000.0
peak_bold = fast_bold.max(axis=1)
idx_10s = int(np.argmin(np.abs(t_sec - 10.5)))
bold_10s = fast_bold[:, idx_10s]
auc_bold = trapezoid(fast_bold, t_sec, axis=1)

print("fast.gamma [1/ms] | peak dS/S (%) | BOLD @ 10.5 s (%) | AUC (%·s)")
for gamma, pk, b10, auc in zip(GAMMAS, peak_bold, bold_10s, auc_bold):
    print(f"  {gamma:10.4g}      |   {100*pk:7.3f}   |     {100*b10:7.3f}       |  {100*auc:6.2f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for row, gamma in enumerate(GAMMAS):
    axes[0].plot(t_sec, 100.0 * global_y[row, :, 0, 0, 0], label=f"fast γ={gamma:.1e}/ms")
    axes[1].plot(local_t / 1000.0, 100.0 * local_y[row, :, 0, 0, 0], label=f"γ={gamma:.1e}/ms")
axes[0].plot(t_sec, 100.0 * global_y[0, :, 0, 2, 0], "k--", label="slow (reference)")
axes[0].set(title="Global BW (1 s midpoint)", xlabel="time (s)", ylabel="BOLD ΔS/S (%)")
axes[1].set(title="Local fast BW (2 s midpoint)", xlabel="time (s)", ylabel="BOLD ΔS/S (%)")
axes[0].legend(fontsize=7)
axes[1].legend(fontsize=7)

tau_sec = -1.0 / (GAMMAS * 1000.0)
ax_pk = axes[2]
ax_pk.plot(tau_sec, 100.0 * peak_bold, "o-", color="C0", label="peak ΔS/S (%)")
ax_pk.plot(tau_sec, 100.0 * bold_10s, "^:", color="C2", label="BOLD @ 10.5 s (%)")
ax_pk.set(xlabel="neural decay τ = -1/γ (s)", ylabel="BOLD ΔS/S (%)",
          title="BOLD features vs. neural τ")
ax_auc = ax_pk.twinx()
ax_auc.plot(tau_sec, 100.0 * auc_bold, "s--", color="C3", label="AUC (%·s)")
ax_auc.set_ylabel("BOLD AUC (%·s)", color="C3")
h1, l1 = ax_pk.get_legend_handles_labels()
h2, l2 = ax_auc.get_legend_handles_labels()
ax_pk.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7)

fig.tight_layout()
plt.show()
