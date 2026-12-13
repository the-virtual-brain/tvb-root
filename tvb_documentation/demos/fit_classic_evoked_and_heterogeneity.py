# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Classic TVB Simulator: Evoked Stimulus Scaling & Regional Excitability Heterogeneity
#
# Many existing TVB pipelines are already written around the classic monolithic
# `tvb.simulator.simulator.Simulator` rather than Mosaic `NetworkSet`. Both
# `tvb.simulator.fit.FitProblem` and the sweep function `run_ir_sweep`
# accept configured classic `Simulator` objects **directly** (preserving
# `ClassicCompat` / `OncePerStep` / NumPy-parity defaults).
#
# In this notebook we construct an evoked-response connectome simulation using
# `patterns.StimuliRegion` (`PulseTrain`) plus spatially heterogeneous regional
# excitability `model.a[0..5]`, warm-start stimulus scaling via `run_ir_sweep`, and
# jointly recover all `7` parameters (`stimulus.scale` + 6 regional `a[i]` values)
# via exact reverse-mode adjoints.
#
# **What you'll learn**
#
# - Why delayed `run_ir_sweep(sim, ...)` requires constant configured
#   `initial_conditions` (or explicit `initial_states=[x0]`) instead of classic
#   TVB's random default history buffer
# - How to inspect valid classic parameter paths with `available_fit_params(sim)`
#   (and why `nb.sweep(sim)` directs classic users to `run_ir_sweep`)
# - How to sweep `"stimulus.scale"` via `run_ir_sweep` and warm-start `FitProblem`
# - How to fit per-region heterogeneous parameters (`per_node=True`) alongside
#   scalar `"stimulus.scale"` (`StateDerivative` stimulus adjoint)
#
# **Setup**: 6-region `Generic2dOscillator` connectome (`DT = 0.5 ms`, `70` steps =
# `35 ms`) with `StimuliRegion` pulsing regions `R0` and `R1` (`TRUE_STIM_SCALE = 1.65`)
# and a linear regional excitability gradient across `R0..R5`.

# %% [markdown]
# ## 1. Imports, structural connectivity, and history buffer configuration
#
# Note we import `run_ir_sweep` directly from `ir_adapters` alongside standard
# classic TVB datatypes (`connectivity`, `equations`, `patterns`) and `tvb.simulator.fit`.

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt

from tvb.datatypes import connectivity, equations, patterns
from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.simulator.backend.cpp.ir_adapters import run_ir_sweep
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    GaussianPrior,
    ScipyOptimizer,
    TrajectoryTarget,
    available_fit_params,
)

# %% [markdown]
# Next we configure a small 6-region delayed `Connectivity` (`speed = 2.0 mm/ms`).
# Note an important detail for classic delayed runs: calling `sim.configure()`
# with `initial_conditions=None` fills `sim.history.buffer` with *random time-varying*
# samples at negative lags, whereas `run_ir_sweep` broadcasts a single
# constant pre-$t_0$ state across sweep members. Tiling `IC_CONST` explicitly across
# `HORIZON = max(idelays) + 1` ensures exact parity between single-run simulation and parameter sweeps.

# %%
_FIG_DIR = (pathlib.Path(__file__).resolve().parent / "figures") if "__file__" in globals() else pathlib.Path("figures")
_FIG_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.5
N_NODES = 6
N_STEPS = 70  # 35 ms evoked response

rng = np.random.default_rng(11)
W_BASE = rng.uniform(0.05, 0.35, size=(N_NODES, N_NODES))
np.fill_diagonal(W_BASE, 0.0)
L_BASE = np.where(W_BASE > 0.0, 2.0, 0.0)

CONN = connectivity.Connectivity(
    weights=W_BASE,
    tract_lengths=L_BASE,
    region_labels=np.array([f"R{i}" for i in range(N_NODES)]),
    centres=np.zeros((N_NODES, 3)),
    speed=np.array([2.0]),
)
CONN.configure()
CONN.set_idelays(DT)

HORIZON = int(CONN.idelays.max()) + 1
X0_SLICE = np.array(
    [np.full((N_NODES, 1), -0.45), np.full((N_NODES, 1), -0.20)],
    dtype=np.float64,
)
IC_CONST = np.tile(X0_SLICE[None, ...], (HORIZON, 1, 1, 1))
print(f"Connectivity horizon={HORIZON} steps | IC_CONST shape={IC_CONST.shape}")

# %% [markdown]
# ## 2. Classic `Simulator` builder with `StimuliRegion` pulse
#
# Notice nothing Mosaic-specific appears in `build_classic_sim`: it constructs a
# standard `models.Generic2dOscillator(a=a_vec)` and a regional `PulseTrain`
# targeting regions `R0` (`1.2`) and `R1` (`0.6`) starting at `onset = 4.0 ms`
# (`tau = 5.0 ms` pulse width).

# %%
def build_classic_sim(a_vec: np.ndarray, stim_amp: float = 1.0):
    """Build a configured classic TVB Simulator with regional evoked pulse."""
    m = models.Generic2dOscillator(
        a=np.asarray(a_vec, dtype=np.float64),
        b=np.array([-1.0]),
        c=np.array([0.0]),
        d=np.array([0.05]),
        tau=np.array([1.2]),
        I=np.array([0.0]),
    )
    m.configure()
    stim = patterns.StimuliRegion(
        connectivity=CONN,
        temporal=equations.PulseTrain(
            parameters={"onset": 4.0, "T": 100.0, "tau": 5.0, "amp": float(stim_amp)}
        ),
        weight=np.array([1.2, 0.6, 0.0, 0.0, 0.0, 0.0]),
    )
    return simulator.Simulator(
        model=m,
        connectivity=CONN,
        coupling=coupling.Linear(a=np.array([0.4])),
        integrator=integrators.HeunDeterministic(dt=DT),
        monitors=(monitors.Raw(),),
        stimulus=stim,
        initial_conditions=IC_CONST.copy(),
        simulation_length=N_STEPS * DT,
    ).configure()

# %% [markdown]
# ## 3. Ground-truth evoked waveforms & parameter introspection
#
# Let's simulate the reference Python classic trajectory at heterogeneous regional
# excitability `TRUE_A = [-0.60, ..., +0.10]` and stimulus amplitude `TRUE_STIM_SCALE = 1.65`.
# Plotting all 6 regions shows the rapid pulse inflection at `t = 4–9 ms` in `R0`/`R1`
# followed by delayed network propagation into `R2..R5`.

# %%
TRUE_A = np.array([-0.60, -0.45, -0.32, -0.18, -0.05, 0.10], dtype=np.float64)
TRUE_STIM_SCALE = 1.65

sim_true = build_classic_sim(TRUE_A, stim_amp=TRUE_STIM_SCALE)
t_true, y_true = sim_true.run()[0]
print("Classic sim.run() output shape (T, VOI, N, M):", y_true.shape)

fig_ev, ax_ev = plt.subplots(figsize=(9.0, 3.0))
for r_idx in range(N_NODES):
    lw = 2.0 if r_idx < 2 else 1.3
    ax_ev.plot(t_true, y_true[:, 0, r_idx, 0], lw=lw, label=f"R{r_idx} (a={TRUE_A[r_idx]:+.2f})")
ax_ev.axvspan(4.0, 9.0, color="#ffeda0", alpha=0.5, label="Stimulus pulse window")
ax_ev.set_xlabel("Time (ms)")
ax_ev.set_ylabel("V(t)")
ax_ev.set_title("Evoked Classic Simulator Response & Network Propagation")
ax_ev.legend(ncol=4, fontsize=8)
ax_ev.grid(alpha=0.3)
fig_ev.tight_layout()
plt.show()

# %% [markdown]
# Calling `available_fit_params(sim_true)` works identically on classic `Simulator`
# instances (returning single-subnet shorthands like `"model.<param>"` and
# `"stimulus.scale"`, alongside `"classic.<param>"` and `"connectivity.<attr>"`).

# %%
avail = available_fit_params(sim_true)
print(avail)

# %% [markdown]
# ## 4. Stage 1 — 1-D classic stimulus sweep via `run_ir_sweep`
#
# While `nb.sweep` intentionally targets Mosaic networks, **`run_ir_sweep`** executes
# parameter sweeps directly on classic `Simulator` instances. We scan `5` values
# of `"stimulus.scale"` (`0.5` to `2.5`) while excitability starts uniform (`-0.25`)
# and score them on `prob_stim_sw` to pick the best starting amplitude (`1.50`).

# %%
INIT_A = np.full((N_NODES,), -0.25, dtype=np.float64)
sim_fit = build_classic_sim(INIT_A, stim_amp=1.0)

prob_stim_sw = FitProblem(
    sim_fit,
    targets=[TrajectoryTarget(y_true, loss="mse", weight=50.0)],
    params=[FitParameter("stimulus.scale", bounds=(0.1, 4.0))],
)
stim_grid = np.linspace(0.5, 2.5, 5, dtype=np.float32)
sw_ir = run_ir_sweep(
    sim_fit,
    {"stimulus.scale": stim_grid},
    n_steps=N_STEPS,
    width=1,
)
stim_scores = prob_stim_sw.score_sweep(sw_ir, param_grid={"stimulus.scale": stim_grid})
init_stim_scale = float(stim_grid[stim_scores["best_index"]])
print("Sweep losses across scale=", stim_grid, "->", np.round(stim_scores["losses"], 2))
print(f"Coarse classic run_ir_sweep picked stimulus.scale={init_stim_scale:.2f} (true {TRUE_STIM_SCALE})")

# %% [markdown]
# ## 5. Stage 2 — Joint recovery of regional `model.a` (`per_node=True`) and `stimulus.scale`
#
# Notice two key `FitParameter` features here:
#
# - Setting `per_node=True` on `FitParameter("model.a", ...)` expands scalar `a` into
#   `6` independent regional parameters (`a[0..5]`), bounded by `(-1.2, 0.5)`.
# - Pairing it with `GaussianPrior("model.a", ...)` adds mild regularization centered at
#   `-0.25`. Meanwhile `"stimulus.scale"` differentiates through the `StimTarget.StateDerivative`
#   branch inside C++ `AdjointRunner`.

# %%
prob_joint = FitProblem(
    sim_fit,
    targets=[TrajectoryTarget(y_true, loss="mse", weight=250.0)],
    params=[
        FitParameter("model.a", initial=INIT_A, bounds=(-1.2, 0.5), per_node=True),
        FitParameter("stimulus.scale", initial=init_stim_scale, bounds=(0.1, 4.0)),
    ],
    priors=[GaussianPrior("model.a", mean=-0.25, std=0.45, weight=1e-3)],
)
prob_init_pred = prob_joint.predict(prob_joint.initial_z())[0][1]

res = ScipyOptimizer("L-BFGS-B", maxiter=80).run(prob_joint)
a_fit = np.asarray(res.params["model.a"], dtype=np.float64).ravel()
s_fit = float(res.params["stimulus.scale"][0])
corr_a = float(np.corrcoef(TRUE_A, a_fit)[0, 1])

print(f"Fit dim={prob_joint.dim} (6 regional a[i] + 1 stimulus.scale) in {res.elapsed:.2f}s")
print(f"Recovered stimulus.scale = {s_fit:.4f} (true {TRUE_STIM_SCALE:.4f})")
print(f"Regional excitability r  = {corr_a:.4f}")
for r_i in range(N_NODES):
    print(f"  R{r_i}: true a={TRUE_A[r_i]:+.3f} | fitted a={a_fit[r_i]:+.3f}")
assert abs(s_fit - TRUE_STIM_SCALE) < 0.08
assert corr_a > 0.98

# %% [markdown]
# ## 6. Visualizing heterogeneity recovery and evoked propagation
#
# Left: bar comparison of the uniform initial excitability (`-0.25`), true regional
# gradient (`-0.60 .. +0.10`), and fitted regional values. Right: exact waveform
# overlap in both directly stimulated region `R0` and downstream region `R3`
# compared against the unguided initial prediction (`"Initial guess R0"`), saved to
# `figures/fit_classic_evoked_and_heterogeneity.png`.

# %%
y_fit = res.outputs[0][1]
regions = np.arange(N_NODES)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
w_bar = 0.28
ax1.bar(regions - w_bar, INIT_A, width=w_bar, color="#bbbbbb", label="Initial uniform (-0.25)")
ax1.bar(regions, TRUE_A, width=w_bar, color="#2ca02c", label="True regional a[i]")
ax1.bar(regions + w_bar, a_fit, width=w_bar, color="#1f77b4", label=f"Recovered (r={corr_a:.3f})")
ax1.set_xticks(regions)
ax1.set_xticklabels([f"R{i}" for i in regions])
ax1.set_ylabel("Excitability parameter model.a")
ax1.set_title("Per-Region Heterogeneous Excitability Recovery")
ax1.legend(fontsize=8.5)
ax1.grid(axis="y", alpha=0.3)

ax2.plot(t_true, y_true[:, 0, 0, 0], "k-", lw=2.2, label="True evoked (R0, stim)")
ax2.plot(t_true, y_fit[:, 0, 0, 0], "--", color="#d62728", lw=2.0, label=f"Fitted R0 (scale={s_fit:.2f})")
ax2.plot(t_true, y_true[:, 0, 3, 0], "-", color="#2ca02c", lw=1.8, label="True downstream (R3)")
ax2.plot(t_true, y_fit[:, 0, 3, 0], "--", color="#1f77b4", lw=1.8, label="Fitted R3")
ax2.plot(t_true, prob_init_pred[:, 0, 0, 0], ":", color="#888888", lw=1.4, label="Initial guess R0")
ax2.set_xlabel("Time (ms)")
ax2.set_ylabel("Activity V(t)")
ax2.set_title("Classic Simulator Evoked Response + Propagation")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(_FIG_DIR / "fit_classic_evoked_and_heterogeneity.png", dpi=150)
plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Zero rewrite needed**: Classic `tvb.simulator.Simulator` workflows can inspect
#   parameters (`available_fit_params`), run parameter sweeps (`run_ir_sweep`), and run
#   reverse-mode optimization (`FitProblem`) natively via `ClassicCompat` lowering.
# - **Delayed history rule**: Remember that classic `run_ir_sweep` requires
#   constant pre-$t_0$ history or explicit `initial_states=[x0]`; `FitProblem` can
#   also ingest full `sim.history.buffer` when `use_simulator_history=True`.
# - **Smooth regional gradients**: On full connectomes, swap `GaussianPrior` for
#   `GraphLaplacianPrior` to encourage smooth anatomical gradients across edges.
