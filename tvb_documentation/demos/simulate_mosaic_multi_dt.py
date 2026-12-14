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
# # Multi-Rate Integration in Mosaic Networks (multi-dt)
#
# When subnetworks evolve on different timescales, integrating every region at the fastest required step wastes computation. **Multi-dt** execution assigns each subnetwork its own integration step $\Delta t_j = k_j \, \Delta t_0$ ($k_j \in \mathbb{Z}_{\ge 1}$) synchronized to a master clock $\Delta t_0 = \min_j \Delta t_j$, while inter-subnetwork projections evaluate delayed source reads at the pinned source-step position:
#
# $$\tau(t) = \frac{t - 1}{k_{\text{src}}} - d_{ij}$$
#
# Here we couple a fast Montbrió–Pazó–Roxin cortex ($\Delta t = 0.01\text{ ms}$, $k = 1$) to a slower thalamus ($\Delta t = 0.02\text{ ms}$, $k = 2$), verify agreement against a uniform-$\Delta t_0$ reference, and inspect the exact linear interpolation and zero-order hold semantics on a linear ramp.

# %%
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator.models import Linear, MontbrioPazoRoxin
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.monitors import AfferentCoupling, Raw
from tvb.simulator.mosaic import (
    Subnetwork,
    NetworkSet,
    Simulator,
    inter,
    constant_stim,
    coupling,
)

# %% [markdown]
# ## 1. A 2:1 network — fast cortex, slow thalamus
#
# Both subnetworks use the `MontbrioPazoRoxin` mean-field model (`r`, `V`), with `cortex` advancing on every master tick ($\Delta t_A = 0.01$ ms, $k = 1$) and `thalamus` advancing on every second tick ($\Delta t_B = 0.02$ ms, $k = 2$). Scalar tract lengths passed to `inter()` specify uniform per-edge delays in physical units (`delay_steps * source.scheme.dt`), and `dt` is inferred from each source subnetwork.

# %%
DT0 = 0.01   # master clock [ms]
DT_A = 0.01  # cortex:   k = 1
DT_B = 0.02  # thalamus: k = 2


def mpr_subnet(name, dt, nnodes, node_indices):
    """Build a MontbrioPazoRoxin subnetwork."""
    return Subnetwork(
        name=name,
        model=MontbrioPazoRoxin(),
        scheme=HeunDeterministic(dt=dt),
        nnodes=nnodes,
        node_indices=node_indices,
    )


def make_projection(src, tgt, delay_steps, scale, seed):
    """Create a sparse random inter-subnetwork projection with uniform delay."""
    rng = np.random.RandomState(seed)
    n_src, n_tgt = src.nnodes, tgt.nnodes
    mask = (rng.rand(n_tgt, n_src) < 0.6) & ~np.eye(n_tgt, n_src, dtype=bool)
    W = np.where(mask, rng.rand(n_tgt, n_src), 0.0)
    return inter(
        src,
        tgt,
        source_cvar="r",
        target_cvar="r",
        weights=W,
        lengths=float(delay_steps * src.scheme.dt),
        cv=1.0,
        scale=scale,
        coupling=coupling.Linear(),
    )


cortex = mpr_subnet("cortex", DT_A, 5, np.arange(0, 5))
thalamus = mpr_subnet("thalamus", DT_B, 5, np.arange(5, 10))
ns = NetworkSet(
    subnets=[cortex, thalamus],
    projections=[
        make_projection(cortex, thalamus, delay_steps=1, scale=0.02, seed=7),
        make_projection(thalamus, cortex, delay_steps=1, scale=0.02, seed=11),
    ],
)

print(f"Master clock dt0 = {DT0:.3f} ms")
for sn in ns.subnets:
    k = round(sn.scheme.dt / DT0)
    print(f"  {sn.name:9s}: dt = {sn.scheme.dt:.3f} ms -> k = {k}")

# %% [markdown]
# ### 1.1 The integer-multiple rule
#
# Every subnetwork step must be an integer multiple $k_j \ge 1$ of $\Delta t_0$. Non-integer ratios (such as `1.5 * DT0`) cannot be scheduled on the master tick grid and raise a `ValueError` in `Simulator(..., backend="cpp")`.

# %%
bad = mpr_subnet("bad", 1.5 * DT0, 3, np.arange(5, 8))
ns_bad = NetworkSet(subnets=[cortex, bad], projections=[])
try:
    Simulator(nets=ns_bad, simulation_length=1.0, backend="cpp")
except ValueError as exc:
    print("Rejected non-integer dt ratio:")
    print(" ", exc)

# %% [markdown]
# ## 2. Multi-dt vs. uniform-dt reference
#
# We simulate 15 ms (`NSTEP = 1500` master ticks) via `Simulator(..., backend="auto")` alongside a uniform-$\Delta t_0$ reference where the thalamic delay is doubled in step units (`delay_steps = 2` at `DT0 = 0.01` ms) to preserve the same 0.02 ms physical delay.

# %%
NSTEP = 1500
SIM_LENGTH = NSTEP * DT0

cortex_ref = mpr_subnet("cortex", DT0, 5, np.arange(0, 5))
thalamus_ref = mpr_subnet("thalamus", DT0, 5, np.arange(5, 10))
ns_ref = NetworkSet(
    subnets=[cortex_ref, thalamus_ref],
    projections=[
        make_projection(cortex_ref, thalamus_ref, delay_steps=1, scale=0.02, seed=7),
        make_projection(thalamus_ref, cortex_ref, delay_steps=2, scale=0.02, seed=11),
    ],
)

sim_ref = Simulator(nets=ns_ref, monitors=[Raw()], simulation_length=SIM_LENGTH)
sim_mul = Simulator(nets=ns, monitors=[Raw()], simulation_length=SIM_LENGTH)
print("Multi-dt selected backend:", sim_mul.backend)

((t_ref, y_ref),) = sim_ref.run(initial_conditions=list(ns_ref.zero_states()))
((t_mul, y_mul),) = sim_mul.run(initial_conditions=list(ns.zero_states()))

ctx_diff = np.abs(y_ref[:, 0, :5, 0] - y_mul[:, 0, :5, 0]).max()
thal_tick_diff = np.abs(y_ref[1::2, 0, 5:, 0] - y_mul[1::2, 0, 5:, 0]).max()
print("Master time grids equal        :", np.array_equal(t_ref, t_mul))
print(f"Max |cortex r diff|            : {ctx_diff:.3e}")
print(f"Max |thalamus r diff| (k-ticks): {thal_tick_diff:.3e}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)

axes[0].plot(t_ref, y_ref[:, 0, 0, 0], label="uniform-dt (k = 1, 1)")
axes[0].plot(t_mul, y_mul[:, 0, 0, 0], "--", label="multi-dt (k = 1, 2)")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Firing rate r (a.u.)")
axes[0].set_title("Fast cortex (k = 1)")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.3)

axes[1].plot(t_ref, y_ref[:, 0, 5, 0], label="uniform-dt (k = 1, 1)")
axes[1].plot(t_mul, y_mul[:, 0, 5, 0], "--", label="multi-dt (k = 1, 2)")
axes[1].set_xlabel("Time (ms)")
axes[1].set_title("Slow thalamus (k = 2)")
axes[1].legend(loc="upper left")
axes[1].grid(alpha=0.3)

fig.suptitle("Multi-dt vs. uniform-dt reference trajectory", fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Read semantics: interpolation vs. zero-order hold
#
# Coupling reads index the source history ring at source-step coordinate $\tau(t) = (t - 1) / k_{\text{src}} - d_{ij}$:
#
# - For **delayed connections ($d_{ij} \ge 1$)**, bracketing pushed source samples $\lfloor \tau \rfloor$ and $\lfloor \tau \rfloor + 1$ are linearly interpolated with weight $\mathrm{frac}(\tau)$.
# - For **zero-delay connections ($d_{ij} = 0$)**, the read holds the newest pushed sample $\lfloor \tau \rfloor$ (zero-order hold) so future unpushed samples are never extrapolated.
# - Before the first delayed sample arrives ($\tau < 0$), reads return the prefilled initial condition.
#
# Using a slow `Linear` source ($\gamma = 0$) driven by `constant_stim(amp=1.0)` gives an exact linear ramp $x(t) = t$, whose afferent coupling into a fast `Linear` target is captured cleanly with a local `AfferentCoupling` monitor.

# %%
def run_ramp(dt_src, dt_tgt, delay_steps, nstep=120, scale=0.5):
    """Run a slow-source -> fast-target ramp and return target afferent coupling."""
    src = Subnetwork(
        name="ramp_src",
        model=Linear(gamma=np.array([0.0])),
        scheme=HeunDeterministic(dt=dt_src),
        nnodes=2,
    )
    src.add_stimulus(constant_stim(src, amp=1.0, target_node=0, cvar=0))
    tgt = Subnetwork(
        name="ramp_tgt",
        model=Linear(gamma=np.array([0.0])),
        scheme=HeunDeterministic(dt=dt_tgt),
        nnodes=1,
        monitors=[AfferentCoupling()],
    )
    proj = inter(
        src,
        tgt,
        source_cvar=0,
        target_cvar=0,
        weights=np.array([[1.0, 0.0]]),
        lengths=float(delay_steps * dt_src),
        cv=1.0,
        scale=scale,
        coupling=coupling.Linear(),
    )
    net = NetworkSet(subnets=[src, tgt], projections=[proj])
    sim = Simulator(nets=net, simulation_length=nstep * dt_tgt)
    sim.run(initial_conditions=list(net.zero_states()))
    _, aff = tgt.recorded[0]
    return aff[:, 0, 0, 0]


def analytic_ramp(dt_src, delay_steps, scale, nstep, dt0):
    """Closed-form pinned read rule for the unit-slope ramp."""
    k = max(1, round(dt_src / dt0))
    t_idx = np.arange(1, nstep + 1)
    tau = (t_idx - 1) / k - delay_steps
    val = np.where(
        tau < 0.0,
        0.0,
        np.floor(tau) * dt_src if delay_steps == 0 else tau * dt_src,
    )
    return scale * val


nstep_ramp = 120
t_ramp = np.arange(1, nstep_ramp + 1) * 0.01

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, delay_steps, title in (
    (axes[0], 0, "idelay = 0: zero-order hold between source pushes"),
    (axes[1], 1, "idelay = 1: exact linear interpolation"),
):
    got = run_ramp(0.02, 0.01, delay_steps, nstep=nstep_ramp, scale=0.5)
    expected = analytic_ramp(0.02, delay_steps, 0.5, nstep_ramp, 0.01)
    err = np.abs(got - expected).max()
    print(f"idelay = {delay_steps}: max |coupling - analytic| = {err:.3e}")

    ax.plot(t_ramp, got, label="Measured target coupling")
    ax.plot(t_ramp, expected, "o", ms=3, label="Analytic pinned read rule")
    ax.set_title(title)
    ax.set_xlabel("Time (ms)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Afferent coupling (a.u.)")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Global monitors sample on the master clock
#
# Global monitors sample every master $\Delta t_0$ tick; between its own integration ticks, a slow subnetwork holds its most recently computed state. Plotting the first 40 master ticks of `thalamus` ($k = 2$) from our global `Raw` monitor reveals the resulting two-tick staircase.

# %%
t_head = t_mul[:40]
d_thal = y_mul[:40, 0, 5, 0]
held = int(np.sum(np.abs(np.diff(d_thal)) < 1e-12))
print(f"{held} of {len(d_thal) - 1} consecutive master-grid pairs are held (k = 2)")

fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.step(t_head, d_thal, where="post", label="Thalamus r (k = 2, master grid)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Firing rate r (a.u.)")
ax.set_title("Global Raw monitor: staircase hold of the k = 2 subnetwork")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Summary
#
# - **Master clock & validation**: $\Delta t_0 = \min_j \Delta t_j$, and every subnetwork requires $\Delta t_j = k_j \Delta t_0$ ($k_j \in \mathbb{Z}_{\ge 1}$); non-integer ratios raise a `ValueError`.
# - **Coupling read semantics**: inter-subnetwork reads evaluate $\tau = (t - 1)/k_{\text{src}} - d_{ij}$, interpolating bracketing samples when $d_{ij} \ge 1$ and holding the latest pushed sample when $d_{ij} = 0$.
# - **Master-grid observation**: global monitors and stimuli operate on $\Delta t_0$, while local subnetwork recorders and per-subnet noise scaling honor each subnetwork's own step $\Delta t_j$.
