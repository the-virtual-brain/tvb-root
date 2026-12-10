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
# # Learning a Neural ODE Mass Model from Time Series and Deploying It Whole-Brain
#
# Standard TVB neural mass models specify regional dynamics $\dot{\mathbf{x}} = f(\mathbf{x}, \mathbf{c}, \boldsymbol{\theta})$
# via fixed analytical equations. `tvb.simulator.models.NeuralODE` generalizes this by
# representing $f$ as a compact feed-forward MLP (e.g. 2 hidden layers of width 8–32)
# taking **all state variables, coupling variables, and conditioning parameters** as input
# and outputting state derivatives directly.
#
# Because `NeuralODE` is compiled into TVB-KH's multi-ISA C++17 SIMD kernels (`W=1,4,8,16`)
# and paired with a single-pass analytical reverse-mode VJP, a learned `NeuralODE` behaves
# identically to any built-in neural mass model across:
#
# - vectorized batch simulation and training (`simulate_neural_mass_batch`,
#   `fit_neural_ode_derivatives`, `fit_neural_ode_trajectories`),
# - standard Mosaic whole-brain networks (`Subnetwork`, `IntraProjection`, `NetworkSet`,
#   `mosaic.Simulator`) and classic `tvb.simulator.Simulator`,
# - multithreaded SIMD parameter sweeps (`tvb.simulator.backend.cpp.notebook.sweep`), and
# - whole-brain reverse-mode gradient fine-tuning (`fine_tune_neural_ode_whole_brain`,
#   `FitProblem`, `ShootingProblem`).
#
# **What you'll learn**
#
# 1. Generate synthetic time-series trajectories from an existing analytical neural mass
#    model (`MontbrioPazoRoxin`) spanning its bistable `(c, tau)` phase space via
#    `simulate_neural_mass_batch`.
# 2. Recover the neural mass dynamics purely from time series in two fast stages:
#    - **Stage 1** (`fit_neural_ode_derivatives`): batched derivative matching with automatic
#      input/output normalization (`auto_normalize=True`) and L-BFGS-B polish via C++
#      analytical VJP.
#    - **Stage 2** (`fit_neural_ode_trajectories`): curriculum ODE rollout fine-tuning
#      through TVB-KH's C++ `AdjointRunner` over growing horizons.
# 3. Validate held-out trajectory recovery on unseen `(c, tau, r0, V0)` conditions.
# 4. Drop the learned `NeuralODE` into a **76-region whole-brain Mosaic network**
#    (`Connectivity.from_file()`, delayed `IntraProjection`, `HeunStochastic` with matched
#    Philox noise) and compare regional time series and 76×76 empirical functional
#    connectivity (FC) against ground-truth `MontbrioPazoRoxin`.
# 5. Run a fast C++ SIMD `(tau, G)` parameter sweep on the learned whole-brain Mosaic
#    network via `nb.sweep(..., grid=True)`.
# 6. **Stage 3** (`fine_tune_neural_ode_whole_brain`): relax the single-node pre-trained
#    `NeuralODE` (head-only `trainable_layers=(-1,)` + elastic anchor prior + per-group
#    AdamW learning rates) jointly with global coupling `cortex.intra.a` to adapt to a
#    shifted 76-region empirical whole-brain target.

# %% [markdown]
# ## 1. Imports and simulation setup

# %%
import pathlib
import time
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.datatypes import connectivity
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.fit import (
    FitParameter,
    TrajectoryTarget,
    estimate_time_derivatives,
    fine_tune_neural_ode_whole_brain,
    fit_neural_ode_derivatives,
    fit_neural_ode_trajectories,
    simulate_neural_mass_batch,
)
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
    coupling as mosaic_coupling,
)

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

DT_OBS = 0.02   # ms fine sampling for accurate 4th-order finite-difference derivatives
DT_WB = 0.05    # ms integration step for whole-brain Montbrio-Pazo-Roxin simulation
N_OBS_STEPS = 80
N_ROLLOUT_STEPS = 80

# %% [markdown]
# ## 2. Generate ground-truth `MontbrioPazoRoxin` time series
#
# We treat `MontbrioPazoRoxin` (`r` = mean firing rate, `V` = mean membrane potential,
# conditioning parameter `tau`, afferent coupling `c` on `r` with `cr = 1.0, cv = 0.0`) as an
# unknown ground-truth dynamical system observed only via sampled state time series.
#
# `simulate_neural_mass_batch(...)` integrates all `B = 128` uncoupled `(c, tau, r0, V0)`
# conditions in one vectorized C++ call. Stratifying `c` across both the low-coupling
# ignition band `[0.0, 2.5]` and the active up-state band `[2.5, 9.0]` ensures the learned
# vector field covers equilibrium basins and network recruitment transitions without
# extrapolation.

# %%
rng = np.random.default_rng(42)
B_TRAIN = 128
n_low = B_TRAIN // 3
c_train = np.concatenate(
    [rng.uniform(0.0, 2.5, size=n_low), rng.uniform(2.5, 9.0, size=B_TRAIN - n_low)]
)
tau_train = rng.uniform(1.0, 2.2, size=B_TRAIN)
r0_train = rng.uniform(0.01, 1.30, size=B_TRAIN)
v0_train = rng.uniform(-2.5, 1.0, size=B_TRAIN)
x0_train = np.stack([r0_train, v0_train], axis=0)  # (2, B_TRAIN)

mpr_teacher = models.MontbrioPazoRoxin(cr=np.array([1.0]), cv=np.array([0.0]))

t0 = time.perf_counter()
traj_fine = simulate_neural_mass_batch(
    mpr_teacher,
    x0_train,
    DT_OBS,
    N_OBS_STEPS,
    coupling=c_train,
    params={"tau": tau_train},
    integrator="heun",
)
dx_fine = estimate_time_derivatives(traj_fine, DT_OBS, order=4)

# Skip 2 finite-difference boundary frames on each end and subsample by 2x
traj_s1 = traj_fine[2:-2:2]
dx_s1 = dx_fine[2:-2:2]
# Downweight brief extreme step-response overshoot spikes so the physiological manifold gets full precision
in_phys = (traj_s1[:, 0, :, 0] < 1.4) & (np.abs(traj_s1[:, 1, :, 0]) < 2.6)
sample_weights = np.where(in_phys, 1.0, 0.005).astype(np.float32)

# Coarser dt=0.05 trajectories (strided across both coupling strata) for Stage 2 rollouts
idx_s2 = np.arange(0, B_TRAIN, 2)
traj_s2 = simulate_neural_mass_batch(
    mpr_teacher,
    x0_train[:, idx_s2],
    DT_WB,
    N_ROLLOUT_STEPS,
    coupling=c_train[idx_s2],
    params={"tau": tau_train[idx_s2]},
    integrator="heun",
)
print(
    f"Simulated {B_TRAIN} MPR training trajectories in {time.perf_counter() - t0:.3f}s "
    f"(Stage-1 samples: {traj_s1.shape[0] * B_TRAIN}, {100.0 * in_phys.mean():.1f}% in physiological manifold)"
)

# %% [markdown]
# ## 3. Fit a `NeuralODE` purely from time series (Stage 1 + Stage 2)
#
# `NeuralODE.from_model(MontbrioPazoRoxin(), ...)` inherits the target model's state variable
# names (`("r", "V")`), `state_variable_range`, and non-negativity clamp (`r >= 0`), while
# replacing the vector field with a 2-hidden-layer `silu` MLP (`hidden_dims=(32, 32)`):
#
# $$\text{input} = [r, V, c, \tau] \in \mathbb{R}^4 \xrightarrow{\text{MLP}(4 \to 32 \to 32 \to 2)} [\dot{r}, \dot{V}] \in \mathbb{R}^2$$
#
# Notice that `tau` is kept as an explicit conditioning input rather than baked into the
# weights, so the trained model can still be swept or fitted over `tau` at whole-brain scale.

# %%
node_model = models.NeuralODE.from_model(
    models.MontbrioPazoRoxin(),
    param_names=("tau",),
    cvar=np.array([0], dtype=np.int32),
    hidden_dims=(32, 32),
    activation="silu",
    seed=42,
)
print(
    f"NeuralODE architecture: in_dim={node_model.in_dim} -> {node_model.hidden_dims} "
    f"-> out_dim={node_model.nvar} ({node_model.total_weights} weights, act={node_model.activation!r})"
)

# Stage 1: Derivative matching (AdamW warm-up + L-BFGS-B polish via C++ analytical VJP)
t1 = time.perf_counter()
res_s1 = fit_neural_ode_derivatives(
    node_model,
    traj_s1,
    dx_s1,
    coupling=c_train[:, np.newaxis],
    params=tau_train[:, np.newaxis],
    sample_weights=sample_weights,
    auto_normalize=True,
    lr=2e-2,
    n_steps=250,
    polish_lbfgs=True,
    lbfgs_maxiter=600,
    l2_reg=1e-7,
)
t_s1 = time.perf_counter() - t1
print(
    f"Stage 1 (derivative matching): loss {res_s1.history_loss[0]:.4e} -> {res_s1.loss:.4e} "
    f"in {t_s1:.2f}s ({res_s1.n_iter} evals)"
)

# Stage 2: Curriculum ODE trajectory rollout fine-tuning via C++ AdjointRunner
# (Tip: for training purely from scratch without Stage 1, pass horizons="auto", auto_normalize=True.)
t2 = time.perf_counter()
res_s2 = fit_neural_ode_trajectories(
    node_model,
    traj_s2,
    DT_WB,
    coupling=c_train[idx_s2, np.newaxis],
    params=tau_train[idx_s2, np.newaxis],
    integrator="heun",
    horizons=(25, 50, N_ROLLOUT_STEPS),
    lr=(1.5e-4, 1.0e-4, 7.0e-5),
    n_steps=(20, 20, 30),
    max_grad_norm=2.0,
    weight_decay=1e-6,
)
t_s2 = time.perf_counter() - t2
print(
    f"Stage 2 (curriculum ODE rollout, H=25->50->{N_ROLLOUT_STEPS}): "
    f"final horizon MSE = {res_s2.loss:.4e} in {t_s2:.2f}s"
)

# %% [markdown]
# ## 4. Validate held-out single-node trajectory recovery
#
# We evaluate the trained `NeuralODE` against ground-truth `MontbrioPazoRoxin` on 6 unseen
# `(c, tau, r0, V0)` conditions over `100` Heun steps (`5.0 ms` at `dt = 0.05 ms`), using the
# same `simulate_neural_mass_batch` helper for both models.

# %%
N_EVAL_STEPS = 100
c_test = np.array([0.2, 1.5, 3.0, 5.2, 6.2, 8.0])
tau_test = np.array([1.15, 1.45, 1.75, 2.05, 1.35, 2.10])
r0_test = np.array([0.35, 0.15, 0.55, 0.45, 0.25, 0.70])
v0_test = np.array([-2.1, -1.8, -1.2, -1.0, -1.2, -0.5])
x0_test = np.stack([r0_test, v0_test], axis=0)

traj_test_true = simulate_neural_mass_batch(
    mpr_teacher,
    x0_test,
    DT_WB,
    N_EVAL_STEPS,
    coupling=c_test,
    params={"tau": tau_test},
    integrator="heun",
)
traj_test_pred = simulate_neural_mass_batch(
    node_model,
    x0_test,
    DT_WB,
    N_EVAL_STEPS,
    coupling=c_test,
    params={"tau": tau_test},
    integrator="heun",
)

r2_all = 1.0 - float(np.sum((traj_test_pred - traj_test_true) ** 2)) / float(
    np.sum((traj_test_true - np.mean(traj_test_true)) ** 2)
)
r2_r = 1.0 - float(np.sum((traj_test_pred[:, 0] - traj_test_true[:, 0]) ** 2)) / float(
    np.sum((traj_test_true[:, 0] - np.mean(traj_test_true[:, 0])) ** 2)
)
r2_v = 1.0 - float(np.sum((traj_test_pred[:, 1] - traj_test_true[:, 1]) ** 2)) / float(
    np.sum((traj_test_true[:, 1] - np.mean(traj_test_true[:, 1])) ** 2)
)
print(
    f"Held-out trajectory recovery (6 unseen conditions, {N_EVAL_STEPS} steps): "
    f"overall R^2 = {r2_all:.5f} (r R^2 = {r2_r:.5f}, V R^2 = {r2_v:.5f})"
)
assert r2_all > 0.95

# %% [markdown]
# ## 5. Deploy the learned `NeuralODE` in a 76-region whole-brain Mosaic network
#
# Now we drop the learned `NeuralODE` into a standard Mosaic whole-brain network on the
# default 76-region human connectome (`Connectivity.from_file()`), wired via an
# `IntraProjection` with finite axonal conduction delays (`cv = 4.0 mm/ms`), degree-normalized
# structural weights, and `HeunStochastic` integration (`G = 8.5`, `tau = 1.5`). Seeding the
# 4 highest-degree structural hubs in the up-state while the remaining 72 regions start in
# the down-state launches a reproducible, connectome-guided recruitment wave across the
# cortex.
#
# Both ground-truth `MontbrioPazoRoxin` and the trained `NeuralODE` receive identical
# initial conditions and an identical C++ Philox noise stream (`rng_mode="philox"`), allowing
# direct comparison of whole-brain regional time series and 76×76 empirical FC matrices.

# %%
conn = connectivity.Connectivity.from_file()
conn.weights = conn.weights / np.max(conn.weights.sum(axis=1))
conn.speed = np.array([4.0])
conn.configure()

N_REGIONS = conn.number_of_regions
G_WB = 8.5
TAU_WB = 1.5
CV_WB = 4.0
WB_LENGTH = 600.0  # ms (12,000 integration steps)

W_CSR = sp.csr_matrix(conn.weights)
L_CSR = sp.csr_matrix(
    (conn.tract_lengths[W_CSR.nonzero()], W_CSR.indices, W_CSR.indptr),
    shape=W_CSR.shape,
)

hub_indices = np.argsort(conn.weights.sum(axis=1))[-4:]
ic_wb = np.zeros((2, N_REGIONS, 1), dtype=np.float64)
ic_wb[0, :, 0] = 0.12
ic_wb[1, :, 0] = -2.0
ic_wb[0, hub_indices, 0] = 0.90
ic_wb[1, hub_indices, 0] = -0.1


def clone_neural_ode(src: models.NeuralODE, tau_val: float = TAU_WB) -> models.NeuralODE:
    """Create an independent copy of a trained NeuralODE with its normalization intact."""
    cloned = models.NeuralODE.from_model(
        models.MontbrioPazoRoxin(),
        param_names=src.param_names,
        cvar=src.cvar.copy(),
        hidden_dims=src.hidden_dims,
        activation=src.activation,
    )
    cloned.set_weights(src.weights.copy())
    if src.in_mean is not None:
        cloned.set_normalization(
            in_mean=src.in_mean,
            in_std=1.0 / src.in_inv_std,
            out_scale=src.out_scale,
            out_bias=src.out_bias,
        )
    cloned.set_param("tau", np.array([tau_val]))
    return cloned


def build_mosaic_whole_brain_sim(
    mass_model,
    *,
    g_val: float = G_WB,
    sim_length: float = WB_LENGTH,
    stochastic: bool = True,
    sim_seed: int = 123,
):
    """Assemble a 76-region delayed whole-brain Mosaic Simulator on the C++ backend."""
    proj = IntraProjection(
        weights=W_CSR,
        lengths=L_CSR,
        cv=CV_WB,
        dt=DT_WB,
        cfun=mosaic_coupling.Linear(a=np.array([g_val])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    if stochastic:
        scheme = integrators.HeunStochastic(
            dt=DT_WB,
            noise=noise.Additive(
                nsig=np.array([0.004, 0.06]),
                random_stream=np.random.RandomState(sim_seed),
            ),
        )
        rng_mode = "philox"
    else:
        scheme = integrators.HeunDeterministic(dt=DT_WB)
        rng_mode = "numpy"

    cortex = Subnetwork(
        name="cortex",
        model=mass_model,
        scheme=scheme,
        nnodes=N_REGIONS,
        node_indices=np.arange(N_REGIONS),
        projections=[proj],
    ).configure()
    nets = NetworkSet(subnets=[cortex]).configure()
    sim = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=sim_length,
        backend="cpp",
        rng_mode=rng_mode,
    )
    sim.configure()
    return sim


mpr_wb = models.MontbrioPazoRoxin(
    tau=np.array([TAU_WB]), cr=np.array([1.0]), cv=np.array([0.0])
)
node_wb = clone_neural_ode(node_model, tau_val=TAU_WB)

sim_mpr = build_mosaic_whole_brain_sim(mpr_wb)
sim_node = build_mosaic_whole_brain_sim(node_wb)

t_wb0 = time.perf_counter()
(t_wb, y_mpr_wb), = sim_mpr.run(initial_conditions=[ic_wb])
dt_mpr = time.perf_counter() - t_wb0

t_wb1 = time.perf_counter()
(_, y_node_wb), = sim_node.run(initial_conditions=[ic_wb])
dt_node = time.perf_counter() - t_wb1

# Compute 76x76 empirical Functional Connectivity after a brief 10 ms initial transient
burn = 10
r_mpr = y_mpr_wb[burn:, 0, :, 0]
r_node = y_node_wb[burn:, 0, :, 0]
fc_mpr = np.corrcoef(r_mpr.T)
fc_node = np.corrcoef(r_node.T)
iu = np.triu_indices(N_REGIONS, 1)
fc_corr = float(np.corrcoef(fc_mpr[iu], fc_node[iu])[0, 1])
ts_corr = float(np.corrcoef(r_mpr.ravel(), r_node.ravel())[0, 1])

print(
    f"76-region Mosaic whole-brain run ({int(WB_LENGTH / DT_WB)} steps): "
    f"MPR {dt_mpr:.3f}s | NeuralODE {dt_node:.3f}s"
)
print(
    f"Whole-brain agreement: time-series r = {ts_corr:.4f} | "
    f"76x76 empirical FC r = {fc_corr:.4f}"
)
print(
    f"Firing-rate range: MPR [{r_mpr.min():.3f}, {r_mpr.max():.3f}] | "
    f"NeuralODE [{r_node.min():.3f}, {r_node.max():.3f}]"
)
assert np.all(np.isfinite(y_node_wb))
assert np.all(y_node_wb[:, 0, :, :] >= 0.0)
assert ts_corr > 0.80
assert fc_corr > 0.85

# %% [markdown]
# ## 6. Fast C++ SIMD `(tau, G)` parameter sweep on the learned Mosaic network
#
# Because `tau` is preserved as an explicit conditioning parameter on `NeuralODE`, we can
# sweep both regional timescale `cortex.tau` and global coupling `cortex.intra.a` directly
# with `nb.sweep(..., grid=True)` across 16 whole-brain simulations simultaneously (`width=8`).

# %%
tau_grid = np.array([1.1, 1.4, 1.7, 2.0])
g_grid = np.array([5.5, 6.5, 7.5, 8.5])

t_sw0 = time.perf_counter()
sweep_res = nb.sweep(
    sim_node,
    n_steps=6000,  # 300 ms per sweep point
    grid=True,
    initial_states=[ic_wb.astype(np.float32)],
    width=8,
    workers=2,
    shared_noise=True,
    seed=123,
    **{
        "cortex.tau": tau_grid,
        "cortex.intra.a": g_grid,
    },
)
dt_sweep = time.perf_counter() - t_sw0
# squeezed("cortex") has shape (n_sweep, n_t, n_var, n_nodes)
r_sweep = sweep_res.squeezed("cortex")[:, 50:, 0, :]
mean_r_grid = r_sweep.mean(axis=(1, 2)).reshape(len(tau_grid), len(g_grid))

print(
    f"Completed {len(tau_grid) * len(g_grid)} x 76-region NeuralODE whole-brain sweep points "
    f"in {dt_sweep:.2f}s"
)
for i, tv in enumerate(tau_grid):
    row_str = "  ".join(f"G={gv:.1f}: <r>={mean_r_grid[i, j]:.3f}" for j, gv in enumerate(g_grid))
    print(f"  tau={tv:.1f} | {row_str}")

# %% [markdown]
# ## 7. Stage 3 — Whole-brain fine-tuning to a shifted empirical network target
#
# Once a `NeuralODE` is pre-trained on single-node trajectories, empirical whole-brain
# recordings often exhibit a subtle shift in local excitability or network operating point
# not captured during isolated training. Here we synthesize a 76-region target subject whose
# local excitability shifted from $\eta = -5.0 \to -4.2$ (unparameterized in `node_wb`) and
# global coupling shifted from $G = 8.5 \to 9.2$.
#
# `fine_tune_neural_ode_whole_brain(...)` handles this in one call on our Mosaic `Simulator`:
# 1. **Phase 1 macro warm-up** (`warmup_macro_steps=8`): aligns global coupling
#    `cortex.intra.a` while holding MLP weights frozen.
# 2. **Phase 2 head-only joint relaxation** (`trainable_layers=(-1,)`, `anchor_std=0.25`):
#    unfreezes only the output layer with an elastic Gaussian anchor around the pre-trained
#    weights and separate AdamW learning rates (`lr_macro=0.15` vs `lr_weights=3e-3`), then
#    writes the adapted weights directly back onto `node_ft`.
#
# Note that because the excitability shift $\Delta\eta = +0.8$ is unparameterized in
# `node_ft`, global coupling `G` and the output-head bias partially trade off over a short
# 20 ms evoked window—so `G` absorbs part of the excitability offset while driving the
# whole-brain trajectory MSE down by >20×.

# %%
N_FT_STEPS = 400  # 20 ms whole-brain evoked window (76 regions)
FT_LENGTH = N_FT_STEPS * DT_WB
ic_ft = np.zeros((2, N_REGIONS, 1), dtype=np.float64)
ic_ft[0, :, 0] = 0.25
ic_ft[1, :, 0] = -1.6

mpr_emp = models.MontbrioPazoRoxin(
    tau=np.array([TAU_WB]),
    eta=np.array([-4.2]),  # shifted local excitability relative to training (-5.0)
    cr=np.array([1.0]),
    cv=np.array([0.0]),
)
sim_emp = build_mosaic_whole_brain_sim(
    mpr_emp, g_val=9.2, sim_length=FT_LENGTH, stochastic=False
)
(_, y_emp_ft), = sim_emp.run(initial_conditions=[ic_ft])

# Clone pre-trained whole-brain NeuralODE so node_wb remains untouched for comparison
node_ft = clone_neural_ode(node_wb, tau_val=TAU_WB)

# Measure pre-adaptation whole-brain mismatch at G=8.5
sim_pre_ft = build_mosaic_whole_brain_sim(
    node_ft, g_val=G_WB, sim_length=FT_LENGTH, stochastic=False
)
(_, y_before_ft), = sim_pre_ft.run(initial_conditions=[ic_ft])
mse_before_ft = float(np.mean((y_before_ft - y_emp_ft) ** 2))

# Fresh Mosaic Simulator for Stage-3 whole-brain fine-tuning
sim_ft = build_mosaic_whole_brain_sim(
    node_ft, g_val=G_WB, sim_length=FT_LENGTH, stochastic=False
)
w_before_ft = node_ft.weights.copy()

t_ft0 = time.perf_counter()
res_ft = fine_tune_neural_ode_whole_brain(
    sim_ft,
    targets=[TrajectoryTarget(monitor_idx=0, target_data=y_emp_ft)],
    extra_params=[FitParameter("cortex.intra.a", bounds=(2.0, 14.0))],
    initial_states=[ic_ft.astype(np.float32)],
    trainable_layers=(-1,),
    anchor_std=0.25,
    anchor_weight=1e-3,
    warmup_macro_steps=8,
    joint_steps=25,
    lr_macro=0.15,
    lr_weights=3e-3,
    max_grad_norm=5.0,
    update_model=True,
    n_steps=N_FT_STEPS,
)
dt_ft = time.perf_counter() - t_ft0
head_sl = node_ft.layer_weight_slice(-1)
assert np.array_equal(node_ft.weights[: head_sl.start], w_before_ft[: head_sl.start])
assert res_ft.data_loss < mse_before_ft * 0.25
print(
    f"Stage 3 whole-brain fine-tuning (head-only + G) in {dt_ft:.2f}s: "
    f"MSE {mse_before_ft:.4e} -> {res_ft.data_loss:.4e} "
    f"({mse_before_ft / max(res_ft.data_loss, 1e-12):.1f}x reduction) | "
    f"G: {G_WB:.2f} -> {float(res_ft.params['cortex.intra.a'][0]):.2f} (target 9.20)"
)

# %% [markdown]
# ## 8. Summary figure
#
# Four-panel overview saved to `figures/fit_neural_ode_whole_brain.png`:
# - **A**: Stage 1 (derivative matching, AdamW + L-BFGS-B polish) & Stage 2 (curriculum ODE
#   rollout) training loss curves.
# - **B**: Held-out `(c, tau, r0, V0)` trajectory recovery (ground-truth MPR vs NeuralODE).
# - **C**: 76-region whole-brain regional firing-rate traces (matched stochastic Philox run).
# - **D**: Split 76×76 empirical FC matrix (lower triangle = MPR truth, upper triangle =
#   learned NeuralODE).

# %%
fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0))

# Panel A: Training loss curves
ax = axes[0, 0]
s1_x = np.arange(1, len(res_s1.history_loss) + 1)
s2_x = np.arange(1, len(res_s2.history_loss) + 1)
ax.semilogy(
    s1_x,
    res_s1.history_loss,
    color="#1f77b4",
    lw=1.8,
    label="Stage 1: derivative MSE (AdamW + L-BFGS-B)",
)
ax_twin = ax.twiny()
ax_twin.semilogy(
    s2_x,
    res_s2.history_loss,
    color="#d62728",
    lw=1.8,
    alpha=0.9,
    label="Stage 2: curriculum ODE MSE (H=25→50→80)",
)
ax.set_xlabel("Stage 1 evaluation", color="#1f77b4")
ax_twin.set_xlabel("Stage 2 AdamW step", color="#d62728")
ax.set_ylabel("Loss (MSE, log scale)")
ax.set_title("A. Two-Stage NeuralODE Training")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
ax.grid(alpha=0.3)

# Panel B: Held-out single-node trajectories
ax = axes[0, 1]
t_single = np.arange(N_EVAL_STEPS + 1) * DT_WB
colors_b = ["#1f77b4", "#2ca02c", "#d62728"]
for idx_c, col in zip((0, 2, 4), colors_b):
    lbl = f"c={c_test[idx_c]:.1f}, τ={tau_test[idx_c]:.2f}"
    ax.plot(t_single, traj_test_true[:, 0, idx_c, 0], "-", color=col, lw=2.2, label=f"MPR ({lbl})")
    ax.plot(t_single, traj_test_pred[:, 0, idx_c, 0], "--", color="k", lw=1.3)
ax.plot([], [], "--", color="k", lw=1.3, label="Learned NeuralODE")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Firing rate r(t)")
ax.set_title(f"B. Held-Out Single-Node Recovery (R² = {r2_all:.4f})")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)

# Panel C: Whole-brain 76-region traces (3 active regions)
ax = axes[1, 0]
top_regs = np.argsort(r_mpr.std(axis=0))[-3:][::-1]
t_plot = t_wb[burn:]
offsets = [0.0, 1.35, 2.7]
for r_idx, off, col in zip(top_regs, offsets, ["#1f77b4", "#2ca02c", "#ff7f0e"]):
    ax.plot(
        t_plot,
        r_mpr[:, r_idx] + off,
        "-",
        color=col,
        lw=1.7,
        alpha=0.85,
        label=f"MPR {conn.region_labels[r_idx]}",
    )
    ax.plot(
        t_plot,
        r_node[:, r_idx] + off,
        "--",
        color="k",
        lw=1.0,
        alpha=0.9,
    )
ax.plot([], [], "--", color="k", lw=1.1, label="NeuralODE (matched Philox noise)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Firing rate r(t) (offset per region)")
ax.set_ylim(-0.15, 4.55)
ax.set_title(f"C. 76-Region Whole-Brain Time Series (r = {ts_corr:.4f})")
ax.legend(fontsize=8, loc="upper left", ncol=2)
ax.grid(alpha=0.3)

# Panel D: Split 76x76 FC matrix (lower = MPR truth, upper = NeuralODE)
ax = axes[1, 1]
fc_split = np.tril(fc_mpr, -1) + np.triu(fc_node, 1) + np.eye(N_REGIONS)
im = ax.imshow(fc_split, cmap="RdBu_r", vmin=-0.8, vmax=0.8, origin="upper")
ax.plot([0, N_REGIONS - 1], [0, N_REGIONS - 1], "k-", lw=1.0, alpha=0.6)
ax.text(
    3,
    N_REGIONS - 6,
    "Ground-Truth MPR",
    color="k",
    fontsize=8.5,
    fontweight="bold",
    bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.5),
)
ax.text(
    N_REGIONS - 36,
    8,
    "Learned NeuralODE",
    color="k",
    fontsize=8.5,
    fontweight="bold",
    bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.5),
)
ax.set_xlabel("Brain Region")
ax.set_ylabel("Brain Region")
ax.set_title(f"D. 76×76 Empirical FC (upper-tri r = {fc_corr:.4f})")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")

fig.tight_layout()
fig.savefig(_FIG_DIR / "fit_neural_ode_whole_brain.png", dpi=150)
plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Clean high-level workflow**: `simulate_neural_mass_batch` generates training batches and
#   evaluates held-out rollouts for both analytical TVB models and `NeuralODE` without touching
#   any internal backend IR.
# - **Time-series-only recovery**: A compact `NeuralODE` (`hidden_dims=(32, 32)`, `silu`)
#   recovers `MontbrioPazoRoxin` dynamics across its bistable regime purely from time series
#   in seconds using C++ analytical VJPs (Stage 1 derivative matching + Stage 2 curriculum
#   ODE rollouts).
# - **First-class Mosaic whole-brain deployment**: The trained model plugs directly into a
#   76-region Mosaic `Subnetwork` / `IntraProjection` / `NetworkSet` / `Simulator` (preserving
#   `r >= 0` state bounds), matching both whole-brain regional time series and 76×76 empirical
#   functional connectivity.
# - **Stage-3 whole-brain fine-tuning & SIMD sweeps**: `nb.sweep(..., grid=True)` sweeps
#   `(cortex.tau, cortex.intra.a)` across 16 whole-brain points in seconds, and
#   `fine_tune_neural_ode_whole_brain(...)` relaxes the pre-trained `NeuralODE` inside the
#   76-region Mosaic network to empirical/shifted data with macro warm-up, head-only
#   adaptation (`trainable_layers=(-1,)`), an elastic anchor prior, and per-group AdamW
#   learning rates.
