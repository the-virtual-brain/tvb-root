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
# # Multimodal Multi-Rate Mosaic Fitting (EEG + Balloon-Windkessel) & Parallel Multiple Shooting
#
# Cortical and subcortical circuits often evolve on different timescales while
# empirical neuroimaging observes them through distinct physical forward models:
# fast electrophysiological sensors (`EEG`) alongside slow metabolic/hemodynamic
# `BalloonWindkessel` fMRI. Separately, fitting long trajectories in a single
# forward rollout can suffer from exploding or poorly conditioned gradients.
#
# This notebook walks through both capabilities in pure `tvb.simulator.fit`:
#
# - **Part I — Multimodal Multi-Rate Inversion**: Wire a fast cortical
#   subnetwork (`dt = 0.5 ms`) to a slower thalamic subnetwork (`dt = 1.0 ms`),
#   observe global `EEG` (`4.0 ms`) and `BalloonWindkessel` (`20.0 ms`), and
#   jointly fit neural drive (`cortex.I_o`), inter-subnetwork coupling
#   (`cortex_to_thalamus.a`), and hemodynamic transit time
#   (`mon.1.bw.transit_time_s`).
# - **Part II — Parallel Multiple Shooting (`ShootingProblem`)**: Partition a
#   trajectory across `4` concurrent shooting windows via `run_adjoint_batch`
#   with continuity defect penalties.
#
# **What you'll learn**
#
# - How to assemble a multi-rate Mosaic `NetworkSet` with `node_indices` for
#   global monitor concatenation
# - How `available_fit_params` discovers sensor/hemodynamic parameters (`mon.<idx>.*`)
# - How to balance multi-modal targets at different scales (`weight`)
# - How `ShootingProblem` optimizes per-window initial states alongside global parameters
#
# **Setup**: Multi-rate 2+2 node `ReducedWongWang` corticothalamic loop (`dt0 = 0.5 ms`,
# `240` steps = `120 ms`, `30` EEG samples, `6` BOLD samples) plus a `60`-step
# 4-window multiple-shooting test.

# %% [markdown]
# ## 1. Imports and multi-rate subnetwork helpers
#
# We import TVB `projections` and `sensors` (for `EEG`) together with `mosaic`
# multi-rate subnetworks and `tvb.simulator.fit` optimizers. Notice how defining
# a concise helper `_make_inter` keeps bidirectional coupling construction clean.

# %%
import pathlib
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.datatypes import projections, sensors
from tvb.simulator import integrators, models, monitors
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    ScipyOptimizer,
    ShootingProblem,
    TrajectoryTarget,
    available_fit_params,
)
from tvb.simulator.mosaic import (
    InterProjection,
    IntraProjection,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
)

# %% [markdown]
# Let's define the output directory and two compact helpers:
#
# | Component | Clock `dt` | Regions (`node_indices`) | Baseline `I_o` |
# |---|---|---|---|
# | `cortex` | `0.5 ms` | `[0, 1]` | `I_o_ctx` (fitted) |
# | `thalamus` | `1.0 ms` | `[2, 3]` | `0.30` (fixed) |
#
# Notice `node_indices` maps each subnetwork into the 4-region global space so
# global monitors (`EEG`, `BalloonWindkessel`) receive concatenated observations
# ordered `[cortex_0, cortex_1, thalamus_0, thalamus_1]`.

# %%
np.random.seed(23)
_FIG_DIR = (pathlib.Path(__file__).resolve().parent / "figures") if "__file__" in globals() else pathlib.Path("figures")
_FIG_DIR.mkdir(parents=True, exist_ok=True)


def _rww_subnet(name: str, I_o: float, dt: float, node_idx: list[int]):
    m = models.ReducedWongWang(
        I_o=np.array([float(I_o)]),
        tau_s=np.array([20.0]),
    )
    m.configure()
    return Subnetwork(
        name=name,
        model=m,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=len(node_idx),
        node_indices=np.array(node_idx),
    ).configure()


def _make_inter(src, tgt, w_dense, l_dense, ca: float, dt: float):
    return InterProjection(
        source=src,
        target=tgt,
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
        weights=sp.csr_matrix(w_dense),
        lengths=sp.csr_matrix(l_dense),
        cv=2.0,
        dt=dt,
        cfun=mosaic_coupling.Linear(a=np.array([float(ca)])),
    )

# %% [markdown]
# Now assemble the multi-rate corticothalamic `NetworkSet`: cortex-to-thalamus
# runs on the fast `0.5 ms` projection clock while thalamus-to-cortex runs on
# the `1.0 ms` projection clock (`dt0 = 0.5 ms` base master step).

# %%
def make_multirate_mosaic(I_o_ctx: float = 0.36, ca_c2t: float = 1.4):
    """Assemble fast cortex (dt=0.5 ms) + slow thalamus (dt=1.0 ms) NetworkSet."""
    ctx = _rww_subnet("cortex", I_o_ctx, dt=0.5, node_idx=[0, 1])
    tha = _rww_subnet("thalamus", 0.30, dt=1.0, node_idx=[2, 3])
    p_c2t = _make_inter(ctx, tha, [[0.5, 0.2], [0.15, 0.45]], [[1.0, 1.5], [1.2, 1.0]], ca_c2t, dt=0.5)
    p_t2c = _make_inter(tha, ctx, [[0.25, 0.1], [0.1, 0.25]], [[1.0, 1.5], [1.5, 1.0]], 0.6, dt=1.0)
    return NetworkSet(subnets=[ctx, tha], projections=[p_c2t, p_t2c]).configure()

# %% [markdown]
# ## 2. Multimodal monitors (`EEG` + `BalloonWindkessel`) and parameter discovery
#
# `make_monitors()` attaches two global monitors spanning all `4` regions:
#
# - **Monitor `0` (`monitors.EEG`)**: `3` sensors (`Fz`, `Cz`, `Pz`) with a
#   `3 x 4` lead-field gain matrix, average re-referencing (`reference="average"`),
#   and `period = 4.0 ms` (`8` master steps per sample).
# - **Monitor `1` (`monitors.BalloonWindkessel`)**: nonlinear hemodynamic BOLD model
#   (`period = 20.0 ms`, `drive_scale = 25.0`), producing `6` BOLD volumes over `120 ms`.

# %%
GAIN = np.array([
    [0.8, -0.3, 0.2, 0.0],
    [-0.2, 0.9, 0.1, 0.3],
    [0.3, 0.2, -0.7, 0.6],
], dtype=np.float32)


def make_monitors():
    """Return [EEG (period=4 ms), BalloonWindkessel (period=20 ms)] monitors."""
    sens = sensors.SensorsEEG(
        labels=np.array(["Fz", "Cz", "Pz"]),
        locations=np.array([[0.0, 0.7, 0.7], [0.0, 0.0, 1.0], [0.0, -0.7, 0.7]]),
    )
    eeg = monitors.EEG(
        period=4.0,
        sensors=sens,
        reference="average",
        projection=projections.ProjectionSurfaceEEG(projection_data=GAIN),
        obsnoise=None,
    )
    eeg._gain = GAIN.copy()
    bw = monitors.BalloonWindkessel(period=20.0, drive_baseline=0.0, drive_scale=25.0)
    return [eeg, bw]

# %% [markdown]
# Inspecting `available_fit_params` confirms all discoverable monitor paths:
# `"mon.0.gain"` for the EEG lead-field matrix and `"mon.1.bw.*"` (including
# `"mon.1.bw.transit_time_s"`) for all `10` Balloon-Windkessel hemodynamic fields.

# %%
mm_avail = available_fit_params(make_multirate_mosaic(), monitors=make_monitors())
print(mm_avail)

# %% [markdown]
# ## 3. Generating synthetic multimodal observations
#
# We simulate ground-truth data at `TRUE_IO = 0.39`, `TRUE_CA = 1.65`, and
# hemodynamic mean transit time `TRUE_TT = 1.40 s`. Notice `outs_true` contains two
# monitor pairs: `eeg_true` (`30 x 1 x 3 x 1`, amplitude $\sim 10^{-1}$) and
# `bold_true` (`6 x 1 x 4 x 1`, early $120\text{ ms}$ initial hemodynamic transient,
# amplitude $\sim 10^{-4}$).

# %%
X0_CTX = np.array([[[0.15], [0.40]]], dtype=np.float32)
X0_THA = np.array([[[0.25], [0.18]]], dtype=np.float32)
N_STEPS = 240  # 120 ms at dt0 = 0.5 ms -> 30 EEG & 6 BOLD samples

TRUE_IO, TRUE_CA, TRUE_TT = 0.39, 1.65, 1.40

p_ref = FitProblem(
    make_multirate_mosaic(TRUE_IO, TRUE_CA),
    targets=[TrajectoryTarget(np.zeros((30, 1, 3, 1)), monitor_idx=0)],
    params=[
        FitParameter("cortex.I_o"),
        FitParameter("cortex_to_thalamus.a"),
        FitParameter("mon.1.bw.transit_time_s", initial=TRUE_TT),
    ],
    monitors=make_monitors(),
    n_steps=N_STEPS,
    initial_states=[X0_CTX, X0_THA],
)
outs_true = p_ref.predict(p_ref.initial_z())
eeg_true = outs_true[0][1]
bold_true = outs_true[1][1]
print(f"EEG shape : {eeg_true.shape} (rms={float(np.std(eeg_true)):.3e})")
print(f"BOLD shape: {bold_true.shape} (rms={float(np.std(bold_true)):.3e})")

# %% [markdown]
# ## 4. Joint neural-hemodynamic inversion with `L-BFGS-B`
#
# Because fractional BOLD fluctuations are orders of magnitude smaller in raw
# units than EEG potentials during this short initial transient, weighting the
# BOLD MSE by `5e7` vs. EEG MSE by `500.0` keeps both modalities balanced in the
# joint objective (alternatively, one can use `loss="zscore_mse"`). We initialize
# all three parameters far from truth (`I_o = 0.24`, `a = 0.90`, `transit_time_s = 0.98`).

# %%
prob_mm = FitProblem(
    make_multirate_mosaic(0.24, 0.90),
    targets=[
        TrajectoryTarget(eeg_true, monitor_idx=0, loss="mse", weight=500.0),
        TrajectoryTarget(bold_true, monitor_idx=1, loss="mse", weight=5e7),
    ],
    params=[
        FitParameter("cortex.I_o", bounds=(0.1, 0.65)),
        FitParameter("cortex_to_thalamus.a", bounds=(0.2, 3.0)),
        FitParameter("mon.1.bw.transit_time_s", bounds=(0.6, 2.2), initial=0.98),
    ],
    monitors=make_monitors(),
    n_steps=N_STEPS,
    initial_states=[X0_CTX, X0_THA],
)
mm_init = prob_mm.evaluate(prob_mm.initial_z(), compute_grad=False).loss
res_mm = ScipyOptimizer("L-BFGS-B", maxiter=60).run(prob_mm)
print(
    f"Multimodal loss: {mm_init:.4f} -> {res_mm.loss:.3e} in {res_mm.elapsed:.2f}s\n"
    f"I_o={res_mm.params['cortex.I_o'][0]:.3f} (true {TRUE_IO}), "
    f"c2t.a={res_mm.params['cortex_to_thalamus.a'][0]:.3f} (true {TRUE_CA}), "
    f"transit_time={res_mm.params['mon.1.bw.transit_time_s'][0]:.3f} (true {TRUE_TT})"
)
assert res_mm.loss < mm_init * 0.02

# %% [markdown]
# ## 5. Part II — Parallel Multiple Shooting (`ShootingProblem`)
#
# In a single long simulation, errors early in the rollout amplify downstream and
# produce stiff gradient landscapes. **`ShootingProblem`** breaks a `60`-step
# recording into `n_windows = 4` `15`-step sub-trajectories evaluated concurrently on
# C++ threads via `run_adjoint_batch`. It optimizes shared dynamics (`ctx.I_o`)
# together with per-window boundary states $x_{0,w}$, adding a continuity defect
# penalty $\|x_{\text{end},w} - x_{0,w+1}\|^2$ weighted by `continuity_weight = 10.0`.

# %%
def make_shoot_net(I_o: float):
    """Build a 2-node delayed cortical subnetwork for multiple-shooting tests."""
    m = models.ReducedWongWang(
        I_o=np.array([float(I_o)]),
        tau_s=np.array([15.0]),
    )
    m.configure()
    w_s = sp.csr_matrix([[0.0, 0.4], [0.3, 0.0]])
    l_s = sp.csr_matrix([[0.0, 3.0], [3.0, 0.0]])
    proj = IntraProjection(
        weights=w_s,
        lengths=l_s,
        cv=2.0,
        dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([1.2])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2, projections=[proj]
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


x0_sh = np.array([[[0.18], [0.34]]], dtype=np.float32)
y_sh_true = FitProblem(
    make_shoot_net(0.38), [TrajectoryTarget(np.zeros((60, 1, 2, 1)))], [FitParameter("ctx.I_o")],
    monitors=[monitors.Raw()], n_steps=60, initial_states=[x0_sh]
).predict()[0][1]

# %% [markdown]
# Now we initialize `ShootingProblem` from the mismatched input current `I_o = 0.22`
# across `n_windows = 4` parallel shooting intervals (evaluated via the parallel C++
# thread pool `run_adjoint_batch`) and jointly optimize `ctx.I_o` plus window
# boundary states.

# %%
shoot = ShootingProblem(
    make_shoot_net(0.22),
    target_data=y_sh_true,
    params=[FitParameter("ctx.I_o", bounds=(0.05, 0.7))],
    n_windows=4,
    continuity_weight=10.0,
    monitors=[monitors.Raw()],
    initial_states=[x0_sh],
)
print(shoot.available_params())
res_sh = ScipyOptimizer("L-BFGS-B", maxiter=60).run(shoot)
ev_sh = shoot.evaluate(res_sh.z, compute_grad=False)
print(
    f"Multiple-shooting dim={shoot.dim} | I_o={res_sh.params['ctx.I_o'][0]:.4f} (true 0.3800) | "
    f"continuity defect={ev_sh.target_losses[1]:.3e}"
)
assert abs(res_sh.params["ctx.I_o"][0] - 0.38) < 0.02

# %% [markdown]
# ## 6. Multimodal and multiple-shooting diagnostic figure
#
# Left: average-referenced EEG channels across sensors `Fz`, `Cz`, `Pz`. Center:
# regional `BalloonWindkessel` BOLD trajectories (`10^-3` scale). Right: all `4`
# stitched shooting windows aligning seamlessly onto the continuous target curve,
# saved to `figures/fit_multimodal_mosaic_bold_eeg.png`.

# %%
t_eeg, eeg_fit = res_mm.outputs[0]
t_bw, bw_fit = res_mm.outputs[1]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
for ch in range(3):
    axes[0].plot(t_eeg, eeg_true[:, 0, ch, 0], lw=2, alpha=0.65, label=f"True EEG ch {ch}")
    axes[0].plot(t_eeg, eeg_fit[:, 0, ch, 0], "k--", lw=1.2, label="Fitted EEG" if ch == 0 else None)
axes[0].set_title("EEG Average-Ref Fit (dt=0.5 ms cortex)")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Potential (a.u.)")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

for reg in range(2):
    axes[1].plot(t_bw, 1e3 * bold_true[:, 0, reg, 0], "o-", ms=4, label=f"True BW node {reg}")
    axes[1].plot(t_bw, 1e3 * bw_fit[:, 0, reg, 0], "s--", ms=4, label=f"Fit BW node {reg}")
axes[1].set_title("Balloon-Windkessel BOLD Match")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("BOLD (1e-3)")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

for w in range(4):
    t_w, y_w = res_sh.outputs[w][0]
    t_off = w * 15 * 0.5
    axes[2].plot(t_w + t_off, y_w[:, 0, 0, 0], lw=2, label=f"Window {w}")
axes[2].plot(0.5 * np.arange(1, 61), y_sh_true[:, 0, 0, 0], "k:", lw=1.5, label="Target")
axes[2].set_title("4-Window Parallel Multiple Shooting")
axes[2].set_xlabel("Time (ms)")
axes[2].set_ylabel("State S (node 0)")
axes[2].legend(fontsize=8)
axes[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(_FIG_DIR / "fit_multimodal_mosaic_bold_eeg.png", dpi=150)
plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Exact monitor VJPs**: Both forward projections (`EEG`/`MEG`/`iEEG` gains +
#   re-referencing) and stateful `BalloonWindkessel` hemodynamic parameters are
#   exact-differentiable alongside neural mass and connectivity parameters.
# - **Subnet monitors vs. `Subnetwork.monitors`**: You can pass per-subnet local
#   monitors via `FitProblem(..., subnet_monitors={...})` (matching `run_ir_sweep`)
#   whenever monitors are not attached as `Subnetwork.monitors` recorders.
# - **Shooting scope**: Keep `"x0"` out of `ShootingProblem(..., params=...)`
#   because shooting automatically manages per-window initial states, and keep
#   `BalloonWindkessel` monitors for single-shooting `FitProblem`.
