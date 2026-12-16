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
# # Concise Idioms for Mosaic Simulation, Sweeps, and Fitting
#
# Users familiar with earlier prototype TVB Mosaic and fitting workflows often write verbose setup code: manually slicing connectivity matrices into `scipy.sparse.csr_matrix` blocks, wrapping every local monitor in a `Recorder`, passing `np.array([val])` to every coupling parameter, wiring `StimuliRegion` boilerplate by hand, or indexing flat unconstrained parameter vectors $z$.
#
# This notebook collects the **concise shortcuts** available across Mosaic, `tvb.simulator.backend`, and `tvb.simulator.fit` (while keeping the classic `tvb.simulator.simulator.Simulator` API fully backwards-compatible):
#
# 1. **One-call connectome partitioning** via `NetworkSet.from_connectivity`, raw `monitors=[...]` on `Subnetwork`, default `backend="auto"`, chainable `configure().run()`, and `sim.local_results` / `sn.recorded`.
# 2. **Manual assembly shorthand** with `intra()`, `inter()`, dense matrix coercion, string `cvar` names, scalar coupling parameters, and `pulse_stim` / `sinusoid_stim` / `constant_stim`.
# 3. **Unified parameter discovery & sweeps** via `backend.available_sweep_params` and `backend.sweep` (working identically on Mosaic and classic simulators).
# 4. **Dict-driven forward passes, sensor monitors, and gradient fitting** via `fit.simulate`, `fit.make_eeg_monitor`, `fit.available_fit_params`, dict `z0={...}`, and alias-aware `freeze` / `unfreeze`.
# 5. **Direct module-level linearized analysis** via `fit.find_fixed_point`, `fit.network_jacobian`, `fit.lyapunov_fc`, `fit.analytical_psd`, and `fit.warmstart_fc`.

# %%
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling as classic_coupling, integrators, models, monitors
from tvb.simulator import simulator as classic_sim
from tvb.simulator import backend, fit
from tvb.simulator.mosaic import (
    NetworkSet,
    Simulator,
    Subnetwork,
    constant_stim,
    inter,
    intra,
    pulse_stim,
    sinusoid_stim,
)
from tvb.simulator.mosaic.coupling import Linear, SigmoidalJansenRit

plt.rcParams["figure.dpi"] = 110

# %% [markdown]
# ## 1. Partition a connectome in one call (`NetworkSet.from_connectivity`)
#
# Instead of slicing `weights` and `tract_lengths` block-by-block and wrapping each local monitor in `Recorder(monitor=...)`:
#
# - Pass subnetwork spec dicts (with `np.r_[...]` region slices and raw `Monitor` instances in `monitors=[...]`) directly to `NetworkSet.from_connectivity`.
# - Classic TVB couplings passed to `intra_coupling` / `inter_coupling` are auto-converted, and `Subnetwork.monitors` auto-wraps raw `Monitor` objects in `Recorder`s.
# - `Simulator` defaults to `backend="auto"` (selecting compiled C++ when available and falling back to Python transparently), `configure()` returns `self` for chaining, and local recordings are immediately accessible via `sim.local_results` or `sn.recorded`.

# %%
conn = Connectivity.from_file()
conn.configure()

ns = NetworkSet.from_connectivity(
    conn,
    subnetworks=[
        dict(
            name="cortex",
            node_indices=np.r_[:68],
            model=models.MontbrioPazoRoxin(eta=np.r_[-4.6], J=np.r_[14.5], Delta=np.r_[0.7]),
            scheme=integrators.HeunDeterministic(dt=0.1),
            monitors=[monitors.TemporalAverage(period=1.0)],
        ),
        dict(
            name="subcortex",
            node_indices=np.r_[68:76],
            model=models.Generic2dOscillator(I=np.r_[0.2]),
            scheme=integrators.HeunDeterministic(dt=0.1),
            monitors=[monitors.TemporalAverage(period=1.0)],
        ),
    ],
    conduction_speed=4.0,
    intra_coupling=Linear(a=0.04),
    inter_coupling=classic_coupling.Linear(a=np.r_[0.02]),  # classic coupling auto-converted
)

sim = Simulator(nets=ns, simulation_length=200.0).configure()
sim.run(random_state=42)

t_ctx, y_ctx = sim.local_results["cortex"][0]
t_sub, y_sub = ns.subnets[1].recorded[0]  # equivalent Subnetwork.recorded shortcut
print(f"Resolved backend: {sim.backend!r} | cortex: {y_ctx.shape} | subcortex: {y_sub.shape}")

# %% [markdown]
# ## 2. Shorthand manual assembly (`intra`, `inter`, string `cvar`s, and `*_stim`)
#
# When wiring toy or custom multi-population circuits by hand:
#
# - `intra(...)` and `inter(...)` accept plain dense NumPy arrays (auto-converted to CSR), omit `lengths` (defaults to zero delay) and `dt` (inherits `source.scheme.dt`), accept `coupling=` as an alias for `cfun=`, accept scalar floats inside `Linear(a=0.15)`, and resolve string state-variable names (`"r"`, `"V"`, `"y1"`).
# - `pulse_stim`, `sinusoid_stim`, and `constant_stim` accept concise keyword aliases (`amp=`, `T=`, `tau=`, `freq=`, `cvar=`, `scale=`), and `Subnetwork.add_stimulus()` accepts the returned `Stim` object directly.

# %%
rng = np.random.default_rng(7)
w_ee = np.array([[0.0, 0.3, 0.1], [0.2, 0.0, 0.25], [0.15, 0.2, 0.0]])
w_ei = np.array([[0.4, 0.0, 0.1], [0.0, 0.35, 0.2]])

ctx = Subnetwork(
    name="ctx",
    model=models.JansenRit(),
    scheme=integrators.HeunDeterministic(dt=0.1),
    nnodes=3,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
thal = Subnetwork(
    name="thal",
    model=models.MontbrioPazoRoxin(eta=np.r_[-4.6]),
    scheme=integrators.HeunDeterministic(dt=0.1),
    nnodes=2,
    monitors=[monitors.TemporalAverage(period=1.0)],
)

# Dense weights, omitted lengths/dt, named cvars (including multi-cvar list), scalar coupling gain
ctx.projections = [intra(ctx, ["y1", "y2"], "y1", weights=w_ee, coupling=SigmoidalJansenRit(a=1.0))]
p_ct = inter(ctx, thal, "y1", "r", weights=w_ei, coupling=Linear(a=0.01))

# Concise stimuli: attach Stim directly via add_stimulus()
ctx.add_stimulus(pulse_stim(ctx, amp=0.5, onset=40.0, T=80.0, tau=10.0, target_node=0, cvar="y1"))
thal.add_stimulus(sinusoid_stim(thal, amp=0.4, freq=0.02, target_node=1, cvar="V"))

ns_toy = NetworkSet(subnets=[ctx, thal], projections=[p_ct]).configure()
sim_toy = Simulator(nets=ns_toy, simulation_length=200.0).configure()
sim_toy.run(initial_conditions=[np.zeros((6, 3, 1)), np.zeros((2, 2, 1))])
t_toy, y_toy_ctx = sim_toy.local_results["ctx"][0]
print(f"Toy circuit ran with backend={sim_toy.backend!r} | ctx local shape={y_toy_ctx.shape}")

# %% [markdown]
# ## 3. Unified parameter discovery and multithreaded sweeps (`backend.sweep`)
#
# Both Mosaic (`NetworkSet` / `Simulator`) and classic `tvb.simulator.simulator.Simulator` share the same two-function sweep interface in `tvb.simulator.backend`:
#
# - `backend.available_sweep_params(obj)` inspects valid parameter paths and aliases (`"coupling_scale"`, `"ctx.I_o"`, `"model.w"`, ...).
# - `backend.sweep(obj, params={...}, grid=True, n_workers=4)` runs a Cartesian grid in parallel and supports `monitors=[...]` overrides even on classic simulators.

# %%
# Compact 4-node ReducedWongWang Mosaic network for fast 2-D sweep
w4 = np.array([
    [0.0, 0.4, 0.1, 0.2],
    [0.4, 0.0, 0.3, 0.1],
    [0.1, 0.3, 0.0, 0.4],
    [0.2, 0.1, 0.4, 0.0],
])
rww_sn = Subnetwork(
    name="rww",
    model=models.ReducedWongWang(w=np.r_[0.6], I_o=np.r_[0.30]),
    scheme=integrators.HeunDeterministic(dt=0.5),
    nnodes=4,
)
rww_sn.projections = [intra(rww_sn, "S", "S", weights=w4, coupling=Linear(a=0.4))]
ns_rww = NetworkSet(subnets=[rww_sn], projections=[]).configure()

print("Mosaic sweep params:", backend.available_sweep_params(ns_rww))

if backend.has_cpp():
    g_vals = np.linspace(0.0, 1.2, 6)
    io_vals = np.linspace(0.24, 0.38, 5)
    sw = backend.sweep(
        ns_rww,
        params={"coupling_scale": g_vals, "model.I_o": io_vals},
        grid=True,
        n_steps=400,
        n_workers=4,
    )
    # Reshape mean firing-rate/synaptic gating onto (len(g_vals), len(io_vals))
    mean_S = sw.tavg["rww"][:, -20:, 0, :, 0].mean(axis=(1, 2)).reshape(len(g_vals), len(io_vals))
    print(f"2-D Mosaic sweep: {sw.tavg['rww'].shape[0]} trajectories | grid shape {mean_S.shape}")

    # Same unified API on a classic Simulator (with a monitor override)
    conn4 = Connectivity(
        weights=w4, tract_lengths=np.zeros((4, 4)),
        region_labels=np.array([f"R{i}" for i in range(4)]),
        centres=np.zeros((4, 3)), speed=np.r_[4.0],
    )
    conn4.configure()
    sim_classic = classic_sim.Simulator(
        model=models.ReducedWongWang(w=np.r_[0.6], I_o=np.r_[0.30]),
        connectivity=conn4,
        coupling=classic_coupling.Linear(a=np.r_[0.4]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=[monitors.Raw()],
        simulation_length=100.0,
    ).configure()
    sw_classic = backend.sweep(
        sim_classic,
        params={"coupling.a": np.linspace(0.1, 0.8, 4)},
        monitors=[monitors.TemporalAverage(period=2.0)],
        n_steps=200,
    )
    first_key = next(iter(sw_classic.tavg))
    print(f"Classic sweep via unified backend.sweep: {sw_classic.tavg[first_key].shape[0]} trajectories ({sw_classic.tavg[first_key].shape})")
else:
    g_vals = np.linspace(0.0, 1.2, 6)
    io_vals = np.linspace(0.24, 0.38, 5)
    mean_S = np.zeros((len(g_vals), len(io_vals)))
    print("Compiled C++ backend unavailable; skipping compiled sweep.")

# %% [markdown]
# ## 4. Dict-driven `tvb.simulator.fit`: `simulate`, `make_eeg_monitor`, and `z0={...}`
#
# Working with `tvb.simulator.fit` no longer requires manually building `FitProblem` just to run a quick parameter-overridden simulation, hand-crafting a dummy `SensorsEEG` object for synthetic leadfields, or remembering flat indices into $z$:
#
# - `fit.simulate(ns, monitors=[...], n_steps=..., params={"model.I_o": np.r_[...]})` runs a clean forward pass with scalar or per-node parameter overrides without mutating `ns`.
# - `fit.make_eeg_monitor(gain)` builds a ready-to-use `EEG` monitor from any `(n_sensors, n_regions)` leadfield matrix (placing default sensors on an 85 mm Fibonacci sphere).
# - `prob.evaluate({...})`, `prob.z_from_params({...}, clamp_bounds=True)`, `AdamWOptimizer.run(prob, z0={...})`, `ScipyOptimizer.run(prob, z0={...})`, and `prob.freeze(["model.I_o"])` / `prob.unfreeze(["rww.I_o[0]"])` all accept named dicts and canonical aliases directly.

# %%
# One-liner synthetic EEG monitor from a leadfield matrix (works in pure Python too)
gain = rng.normal(0.0, 1.0, size=(8, 4))
eeg_mon = fit.make_eeg_monitor(gain, period=1.0)
print(f"EEG monitor sensors: {eeg_mon.sensors.number_of_sensors} | gain: {eeg_mon.gain.shape}")

if backend.has_cpp():
    x0 = [np.full((1, 4, 1), 0.15, dtype=np.float32)]
    true_io = np.r_[0.26, 0.30, 0.34, 0.38]

    # One-liner forward simulation with per-node parameter override
    (t_obs, y_obs), = fit.simulate(
        ns_rww,
        monitors=[monitors.Raw()],
        n_steps=100,
        initial_states=x0,
        params={"model.I_o": true_io},
    )

    print("Fit catalog:", fit.available_fit_params(ns_rww))

    prob = fit.FitProblem(
        ns_rww,
        targets=[fit.TrajectoryTarget(y_obs)],
        params=[fit.FitParameter("rww.I_o", per_node=True, bounds=(0.1, 0.6))],
        priors=[fit.GaussianPrior("model.I_o", mean=0.32, std=2.0, weight=1e-4)],  # alias resolves to rww.I_o
        monitors=[monitors.Raw()],
        n_steps=100,
        initial_states=x0,
    )

    # Dict-based evaluation, alias-aware freeze/unfreeze, and dict z0 optimization
    init_guess = {"model.I_o": np.full(4, 0.30)}
    loss0 = prob.evaluate(init_guess).loss
    prob.freeze(["model.I_o"])
    prob.unfreeze(["rww.I_o[0]", "rww.I_o[3]"])
    print(f"Frozen indices after selective unfreeze: {prob.frozen_indices}")
    prob.unfreeze()

    res = fit.ScipyOptimizer("L-BFGS-B", maxiter=40).run(prob, z0=init_guess)
    est_io = res.params["rww.I_o"]
    print(f"Loss: {loss0:.3e} -> {res.loss:.3e}")
    print("True I_o:     ", np.round(true_io, 4))
    print("Recovered I_o:", np.round(est_io, 4))

# %% [markdown]
# ## 5. Direct linearized analysis (`find_fixed_point`, `network_jacobian`, `lyapunov_fc`, `analytical_psd`, `warmstart_fc`)
#
# Fixed-point continuation, network Jacobians, analytical Lyapunov functional connectivity, power spectral density, and FC warm-starting are top-level functions in `tvb.simulator.fit` and accept sparse CSR weight matrices directly:
#
# $$A\,\Sigma + \Sigma\,A^\top + Q = 0, \qquad S(\omega) = (i\omega I - A)^{-1} Q (-i\omega I - A^\top)^{-1}$$

# %%
w4_csr = sp.csr_matrix(w4)
rww_m = models.ReducedWongWang(w=np.r_[0.6], I_o=np.r_[0.30])
rww_m.configure()

x_star = np.full((1, 4, 1), 0.15)
if backend.has_cpp():
    x_star, converged = fit.find_fixed_point(rww_m, x_star, weights=w4_csr, coupling_a=0.4)
    A0, Ac = fit.network_jacobian(rww_m, x_star, w4_csr, coupling_a=0.4)
    A_net = A0 + Ac
else:
    # Analytical fallback matrix if C++ extension is absent
    A_net = -1.5 * np.eye(4) + 0.4 * w4
    converged = True

Q = 1e-4 * np.eye(A_net.shape[0])
fc_lin = fit.lyapunov_fc(A_net, Q, obs_svar=0, n_nodes=4)
freqs = np.linspace(0.5, 40.0, 80)
psd_lin = fit.analytical_psd(A_net, Q, freqs)
print(f"Fixed point converged={converged} | Lyapunov FC shape={fc_lin.shape} | PSD shape={psd_lin.shape}")

if backend.has_cpp():
    ws = fit.warmstart_fc(
        rww_m, fc_lin, w4_csr, x_guess=x_star, optimize_params=["w"], maxiter=80
    )
    print(
        f"warmstart_fc success={ws['success']} | "
        f"w={ws['param_dict']['w']:.4f} | coupling_a={ws['coupling_a']:.4f}"
    )

# %% [markdown]
# ## 6. Summary visual & quick reference

# %%
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

# Panel 1: Connectome-partitioned cortex & subcortex
ax = axes[0, 0]
ax.plot(t_ctx, y_ctx[:, 0, :, 0].mean(axis=1), label="Cortex mean $r$ (68 reg)", lw=1.6)
ax.plot(t_sub, y_sub[:, 0, :, 0].mean(axis=1), label="Subcortex mean $V$ (8 reg)", lw=1.6)
ax.set_title("1. NetworkSet.from_connectivity + local_results")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("Mean activity")
ax.legend(frameon=False, fontsize=8)

# Panel 2: Shorthand pulsed stimulus circuit
ax = axes[0, 1]
psp_ctx = y_toy_ctx[:, 1, :, 0] - y_toy_ctx[:, 2, :, 0]
ax.plot(t_toy, psp_ctx[:, 0], label="Node 0 (pulsed)", lw=1.6)
ax.plot(t_toy, psp_ctx[:, 1], label="Node 1 (coupled)", lw=1.4, ls="--")
ax.set_title("2. intra/inter + pulse_stim response")
ax.set_xlabel("Time [ms]")
ax.set_ylabel("Jansen-Rit $y_1 - y_2$")
ax.legend(frameon=False, fontsize=8)

# Panel 3: 2-D Cartesian parameter sweep
ax = axes[1, 0]
im = ax.imshow(
    mean_S,
    origin="lower",
    aspect="auto",
    extent=[io_vals[0], io_vals[-1], g_vals[0], g_vals[-1]],
    cmap="viridis",
)
fig.colorbar(im, ax=ax, label="Mean $S$")
ax.set_title("3. backend.sweep(..., grid=True)")
ax.set_xlabel(r"External drive $I_o$")
ax.set_ylabel("Coupling scale")

# Panel 4: Analytical PSD from fit.analytical_psd
ax = axes[1, 1]
for i in range(4):
    ax.semilogy(freqs, psd_lin[:, i], lw=1.4, label=f"Node {i}")
ax.set_title("4. fit.network_jacobian + fit.analytical_psd")
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("Power spectral density")
ax.legend(frameon=False, fontsize=8, ncol=2)

fig.tight_layout()
plt.show()

# %% [markdown]
# ### Quick-Reference Cheat Sheet
#
# | Task | Verbose prototype pattern | Concise modern idiom |
# |---|---|---|
# | Partition connectome | Slice `weights`/`lengths` into CSR, construct projections by hand | `NetworkSet.from_connectivity(conn, subnetworks=[dict(...)], ...)` |
# | Local monitors | `sn.monitors = [Recorder(monitor=TemporalAverage(...))]` | `Subnetwork(..., monitors=[TemporalAverage(...)])` → `sim.local_results` / `sn.recorded` |
# | Intra / inter wiring | `IntraProjection(weights=sp.csr_matrix(W), lengths=..., source_cvar=np.r_[0], cfun=Linear(a=np.r_[0.1]))` | `intra(sn, "y1", "y1", weights=W, coupling=Linear(a=0.1))` |
# | External stimuli | Build `Connectivity` + `PulseTrain` + `StimuliRegion` + `Stim` | `sn.add_stimulus(pulse_stim(sn, amp=3.0, onset=40.0, T=80.0, tau=10.0, cvar="y1"))` |
# | Run simulation | `sim = Simulator(..., backend="cpp"); sim.configure(); sim.run()` | `Simulator(nets=ns, simulation_length=200.0).configure().run(random_state=42)` (`backend="auto"`) |
# | Parameter sweeps | Build backend runner separately for Mosaic vs classic | `backend.available_sweep_params(obj)` + `backend.sweep(obj, params={...}, grid=True)` |
# | Forward pass w/ overrides | Mutate model traits or construct throwaway `FitProblem` | `fit.simulate(ns, monitors=[...], n_steps=40, params={"model.I_o": np.r_[...]})` |
# | Synthetic EEG monitor | Instantiate `SensorsEEG`, set locations/labels, attach gain | `fit.make_eeg_monitor(gain, period=1.0)` |
# | Named optimization | Manually pack/unpack flat `z` vectors | `prob.evaluate({"model.I_o": ...})`, `ScipyOptimizer().run(prob, z0={"model.I_o": ...})` |
# | Linearized FC / PSD | Wrapper class + dense conversion | `fit.find_fixed_point`, `fit.network_jacobian`, `fit.lyapunov_fc`, `fit.analytical_psd`, `fit.warmstart_fc` |
