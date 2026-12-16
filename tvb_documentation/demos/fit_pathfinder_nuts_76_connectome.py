# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # Bayesian Inference on a 76-Region Connectome: Multi-Path Pathfinder & Adaptive NUTS HMC
#
# Full Bayesian inference over whole-brain mechanistic neural mass parameters often exposes strong parameter trade-offs (for example, global inter-regional coupling vs. local recurrent excitation) that challenge isotropic proposal distributions and Laplace approximations.
#
# TVB's C++17 `tvb.simulator.fit` backend combines exact reverse-mode trajectory adjoints with Stan-derived **Multi-Path Pathfinder** variational inference and **Adaptive Multinomial NUTS** (diagonal or dense Euclidean metric with windowed covariance adaptation):
#
# 1. **Stage 1 (`StanPathfinderSampler`)**: Launches multiple quasi-Newton L-BFGS optimization paths, constructs regularized low-rank-plus-diagonal inverse-Hessian Gaussian approximations along each trajectory, selects peak-ELBO iterates, and merges paths with Pareto-smoothed importance sampling (PSIS).
# 2. **Stage 2 (`StanNutsSampler(..., init=pf, metric="dense")`)**: Warm-starts multi-chain dynamic HMC directly from PSIS-resampled Pathfinder draws and Pathfinder's dense inverse mass matrix, avoiding slow initial burn-in while yielding asymptotically exact posterior draws, $\hat{R}$, ESS, and E-BFMI diagnostics.
#
# **What you'll learn**
#
# - How to formulate a Bayesian evoked-response connectome inverse problem on TVB's default 76-region structural connectome (`Connectivity.from_file()`)
# - How Gaussian likelihood scaling (`loss_scale = 0.5 * M_obs / sigma_obs**2`) connects `TrajectoryTarget(..., loss="mse")` to exact unnormalized log-posterior densities
# - How `StanPathfinderSampler` maps curved global-coupling vs. local-recurrence trade-offs in ~3 seconds
# - How `StanNutsSampler(..., init=pf, metric="dense")` refines those draws across 4 parallel C++ chains with zero divergences and $\hat{R} < 1.05$
#
# **Setup**: 76-region `ReducedWongWang` Mosaic connectome (`dt = 0.5 ms`, `20 ms` evoked response following a 4-hub prefrontal pulse), jointly inferring global coupling `brain.intra.a`, local recurrence `brain.w`, background input `brain.I_o`, and stimulus gain `stimulus.scale`.

# %%
import logging
import pathlib
import numpy as np
import matplotlib.pyplot as plt

from tvb.datatypes import connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    GaussianPrior,
    StanNutsSampler,
    StanPathfinderSampler,
    TrajectoryTarget,
    available_fit_params,
    simulate,
)
from tvb.simulator.mosaic import (
    Linear,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
    intra,
    pulse_stim,
)

# Keep notebook output focused on inference diagnostics.
logging.getLogger("tvb.basic.readers").setLevel(logging.ERROR)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else (
        pathlib.Path("tvb_documentation/demos/figures")
        if pathlib.Path("tvb_documentation/demos/figures").exists()
        else pathlib.Path("figures")
    )
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. 76-Region Structural Connectome & Evoked Hub Protocol
#
# We load TVB's default 76-region macaque/human-style structural connectome (`Connectivity.from_file()`), row/max-normalize tract weights so coupling gain $a$ stays order unity, preserve anatomical tract lengths `L` at axonal conduction speed `cv = 3.0 mm/ms`, and deliver a brief 6 ms rectangular pulse to the top-4 weighted-degree prefrontal hubs.

# %%
conn = connectivity.Connectivity.from_file()
conn.speed = np.array([3.0])
conn.configure()

W = np.asarray(conn.weights, dtype=np.float64)
W = W / np.maximum(W.max(), 1e-12)
L = np.asarray(conn.tract_lengths, dtype=np.float64)
LABELS = [str(lbl) for lbl in conn.region_labels]
N_NODES = W.shape[0]
CV_FIXED = 3.0

strength = W.sum(axis=0) + W.sum(axis=1)
HUB_IDX = np.argsort(strength)[-4:]
STIM_WEIGHTS = np.zeros(N_NODES, dtype=np.float64)
STIM_WEIGHTS[HUB_IDX] = np.array([0.8, 1.0, 1.0, 1.2])

nz_lengths = L[W > 0.0]
nz_delays = nz_lengths / CV_FIXED
print(f"Connectome: {N_NODES} regions | {np.count_nonzero(W)} directed edges")
print(f"Delay range at cv={CV_FIXED} mm/ms: [{nz_delays.min():.2f}, {nz_delays.max():.2f}] ms")
print("Stimulated hubs:", [(int(i), LABELS[int(i)]) for i in HUB_IDX])


def build_connectome_sim(
    g_a: float = 0.35,
    w_rec: float = 0.55,
    I_o: float = 0.30,
    stim_scale: float = 1.0,
) -> MosaicSimulator:
    """Build a configured 76-region ReducedWongWang MosaicSimulator."""
    model = models.ReducedWongWang(
        w=np.array([float(w_rec)]),
        I_o=np.array([float(I_o)]),
        tau_s=np.array([25.0]),
    )
    model.configure()
    sn = Subnetwork(
        name="brain",
        model=model,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=N_NODES,
    )
    sn.projections = [
        intra(
            sn,
            "S",
            "S",
            weights=W,
            lengths=L,
            cv=CV_FIXED,
            coupling=Linear(a=np.array([float(g_a)])),
        )
    ]
    stim = pulse_stim(
        sn,
        amp=1.0,
        onset=3.0,
        period=100.0,
        width=6.0,
        cvar="S",
        scale=float(stim_scale),
        weight=STIM_WEIGHTS,
    )
    sn.add_stimulus(stim)
    sn.configure()
    nets = NetworkSet(subnets=[sn]).configure()
    return MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=20.0,
    ).configure()

# %% [markdown]
# Next we simulate synthetic evoked `TemporalAverage` recordings at ground-truth biophysical parameters (`TRUE_PARAMS`), discover all valid parameter paths with `available_fit_params`, and corrupt the 76-region recordings with additive Gaussian measurement noise ($\sigma_{\text{obs}} = 0.030$).

# %%
X0_BRAIN = np.full((1, N_NODES, 1), 0.12, dtype=np.float32)
TRUE_PARAMS = {
    "brain.intra.a": 0.65,
    "brain.w": 0.72,
    "brain.I_o": 0.34,
    "stimulus.scale": 0.45,
}

sim_true = build_connectome_sim(
    g_a=TRUE_PARAMS["brain.intra.a"],
    w_rec=TRUE_PARAMS["brain.w"],
    I_o=TRUE_PARAMS["brain.I_o"],
    stim_scale=TRUE_PARAMS["stimulus.scale"],
)
print(available_fit_params(sim_true))

(t_obs, y_true), = simulate(sim_true, initial_states=[X0_BRAIN])
rng = np.random.default_rng(2025)
SIGMA_OBS = 0.030
y_noisy = y_true + rng.normal(0.0, SIGMA_OBS, size=y_true.shape)
print(
    f"Observed tensor shape={y_noisy.shape} | clean S in "
    f"[{y_true.min():.3f}, {y_true.max():.3f}] | noise std={SIGMA_OBS}"
)

# Inspect non-hub downstream responders strongly coupled to the hubs
downstream_scores = (W[:, HUB_IDX].sum(axis=1) + W[HUB_IDX, :].sum(axis=0)).copy()
downstream_scores[HUB_IDX] = -1.0
DOWNSTREAM_IDX = np.argsort(downstream_scores)[-2:]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), layout="constrained")
im = axes[0].imshow(np.log10(W + 1e-4), cmap="viridis", aspect="auto")
axes[0].set_title(r"76x76 Structural Connectome ($\log_{10} W$)")
axes[0].set_xlabel("Source region")
axes[0].set_ylabel("Target region")
fig.colorbar(im, ax=axes[0], shrink=0.82, label=r"$\log_{10}(W + 10^{-4})$")

axes[1].hist(nz_delays, bins=22, color="#4c72b0", edgecolor="white", alpha=0.9)
axes[1].set_title("Inter-Regional Conduction Delays")
axes[1].set_xlabel("Delay $L_{ij} / v$ (ms)")
axes[1].set_ylabel("Edge count")
axes[1].grid(alpha=0.25)

for idx, col in zip([int(HUB_IDX[-1]), int(HUB_IDX[0]), int(DOWNSTREAM_IDX[-1])], ["#d62728", "#ff7f0e", "#1f77b4"]):
    axes[2].plot(t_obs, y_true[:, 0, idx, 0], color=col, lw=2.0, label=f"{LABELS[idx]} (clean)")
    axes[2].plot(t_obs, y_noisy[:, 0, idx, 0], "o", ms=3.5, color=col, alpha=0.55)
axes[2].axvspan(3.0, 9.0, color="#aaaaaa", alpha=0.20, label="Pulse window")
axes[2].set_title("Evoked Hub & Downstream Dynamics")
axes[2].set_xlabel("Time (ms)")
axes[2].set_ylabel("Synaptic gating $S(t)$")
axes[2].legend(fontsize=8, loc="upper right")
axes[2].grid(alpha=0.25)

plt.show()

# %% [markdown]
# ## 2. Bayesian `FitProblem` Specification & Likelihood Scaling
#
# One subtle detail makes parameter recovery clean and physical: `FitParameter("stimulus.scale")` applies a multiplicative gain relative to the base stimulus configured inside `sim_fit`. Building `sim_fit` with unit stimulus `stim_scale=1.0` ensures `stimulus.scale` directly represents the physical pulse amplitude ($0.45$ in our ground truth).
#
# For i.i.d. Gaussian noise $y_{t,r} \sim \mathcal{N}(\hat{y}_{t,r}, \sigma_{\text{obs}}^2)$ across $M = T \times 76 = 1520$ observations, `TrajectoryTarget(..., loss="mse")` evaluates $\frac{1}{M}\sum (y - \hat{y})^2$, so the exact Gaussian log-posterior scaling is $\text{loss\_scale} = \frac{M}{2\sigma_{\text{obs}}^2}$.

# %%
# Build fitting simulator from deliberately displaced starting guess and unit stim_scale=1.0
sim_fit = build_connectome_sim(g_a=0.35, w_rec=0.55, I_o=0.30, stim_scale=1.0)

M_OBS = int(y_noisy.size)
LOSS_SCALE = 0.5 * M_OBS / (SIGMA_OBS ** 2)

PARAM_NAMES = ["brain.intra.a", "brain.w", "brain.I_o", "stimulus.scale"]
PRIOR_MEANS = {"brain.intra.a": 0.55, "brain.w": 0.65, "brain.I_o": 0.33, "stimulus.scale": 0.40}
PRIOR_STDS = {"brain.intra.a": 0.40, "brain.w": 0.25, "brain.I_o": 0.10, "stimulus.scale": 0.25}

prob = FitProblem(
    sim_fit,
    targets=[TrajectoryTarget(y_noisy, monitor_idx=0, loss="mse", weight=1.0)],
    params=[
        FitParameter("brain.intra.a", bounds=(0.05, 1.80), initial=0.35),
        FitParameter("brain.w", bounds=(0.15, 1.25), initial=0.55),
        FitParameter("brain.I_o", bounds=(0.15, 0.55), initial=0.30),
        FitParameter("stimulus.scale", bounds=(0.05, 1.20), initial=0.25),
    ],
    priors=[GaussianPrior(k, mean=PRIOR_MEANS[k], std=PRIOR_STDS[k]) for k in PARAM_NAMES],
    initial_states=[X0_BRAIN],
)

ev0 = prob.evaluate(prob.initial_z(), compute_grad=True)
print(f"M_obs={M_OBS} | Gaussian loss_scale={LOSS_SCALE:,.1f}")
print(f"Initial loss={ev0.loss:.5f} | ||grad_z||={np.linalg.norm(ev0.grad_z):.4f}")

# %% [markdown]
# ## 3. Stage 1 — Multi-Path Pathfinder Variational Posterior
#
# `StanPathfinderSampler` runs 4 independent L-BFGS optimization trajectories in C++, fits low-rank inverse-Hessian Gaussians at each iterate along the path, selects each path's peak-ELBO iterate, and draws 800 PSIS-resampled importance draws alongside regularized diagonal and dense inverse-mass estimates.

# %%
pf = StanPathfinderSampler(
    num_paths=4,
    num_draws=400,
    num_psis_draws=800,
    seed=42,
).sample(prob, loss_scale=LOSS_SCALE)

assert pf.extra["backend"] == "cpp"
assert np.isfinite(pf.elbo)
assert pf.pareto_k < 0.85

pf_sum = pf.summary()
print(
    f"Pathfinder [{pf.extra['backend'].upper()}]: elapsed={pf.elapsed:.2f}s | "
    f"ELBO={pf.elbo:.2f} | Pareto k={pf.pareto_k:.3f} | "
    f"grad_evals={pf.n_grad_evals} | paths_ok={pf.num_paths_succeeded}/4"
)
print(f"{'Parameter':<18s} {'True':>8s} {'PF Mean':>10s} {'PF Std':>10s}")
for k in PARAM_NAMES:
    m_v = float(np.asarray(pf_sum["param_means"][k]).ravel()[0])
    s_v = float(np.asarray(pf_sum["param_stds"][k]).ravel()[0])
    print(f"{k:<18s} {TRUE_PARAMS[k]:8.4f} {m_v:10.4f} {s_v:10.4f}")

# %% [markdown]
# ## 4. Stage 2 — Pathfinder-Initialized Dense-Metric NUTS HMC
#
# Passing `init=pf` directly to `StanNutsSampler(..., metric="dense")` uses PSIS-resampled Pathfinder draws as overdispersed starting positions for all 4 chains and initializes the dense Euclidean mass matrix $M^{-1}$ from Pathfinder's quasi-Newton Hessian estimate—dramatically shortening warmup and improving efficiency along correlated posterior ridges.

# %%
nuts = StanNutsSampler(
    num_chains=4,
    num_warmup=240,
    num_samples=150,
    init=pf,
    metric="dense",
    adapt_delta=0.95,
    n_threads=4,
    seed=101,
).sample(prob, loss_scale=LOSS_SCALE)

assert nuts.extra["backend"] == "cpp"
ns = nuts.summary()
assert ns["max_rhat"] < 1.05
assert ns["total_divergent"] <= 2
assert ns["min_ebfmi"] > 0.3

print(
    f"NUTS [{nuts.extra['backend'].upper()}]: elapsed={nuts.elapsed:.2f}s | "
    f"max Rhat={ns['max_rhat']:.4f} | min ESS_bulk={ns['min_ess_bulk']:.1f} | "
    f"min ESS_tail={ns['min_ess_tail']:.1f} | min E-BFMI={ns['min_ebfmi']:.3f} | "
    f"divergent={ns['total_divergent']}"
)
print(
    f"\n{'Parameter':<16s} {'True':>7s} {'NUTS Mean':>10s} {'SD':>8s} "
    f"{'5%':>8s} {'95%':>8s} {'Rhat':>7s} {'ESS_b':>8s}"
)
for i, k in enumerate(PARAM_NAMES):
    draws_k = nuts.draws_params[k].reshape(-1)
    q05, q95 = np.percentile(draws_k, [5.0, 95.0])
    print(
        f"{k:<16s} {TRUE_PARAMS[k]:7.4f} {draws_k.mean():10.4f} {draws_k.std(ddof=1):8.4f} "
        f"{q05:8.4f} {q95:8.4f} {nuts.rhat[i]:7.4f} {nuts.ess_bulk[i]:8.1f}"
    )

nuts_cols = [nuts.draws_params[k].reshape(-1) for k in PARAM_NAMES]
print("\nPosterior correlation matrix:")
print(np.round(np.corrcoef(nuts_cols), 3))

# %% [markdown]
# ## 5. Pathfinder Variational vs. 4-Chain NUTS Geometry
#
# We inspect how closely Pathfinder matches exact 4-chain NUTS both marginally (top row) and jointly along the tilted global-coupling vs. local-recurrence trade-off ridge (`corr(brain.intra.a, brain.w) ≈ -0.89`, bottom row).

# %%
fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.2), layout="constrained")
COLORS = {"prior": "#7f7f7f", "pf": "#ff7f0e", "nuts": "#1f77b4", "true": "#2ca02c"}

# Top row: 1D prior vs Pathfinder vs NUTS marginals
for i, k in enumerate(PARAM_NAMES):
    ax = axes[0, i]
    n_dr = nuts.draws_params[k].reshape(-1)
    p_dr = pf.draws_params[k].reshape(-1)
    lo = min(n_dr.min(), p_dr.min(), TRUE_PARAMS[k]) - 2.0 * n_dr.std()
    hi = max(n_dr.max(), p_dr.max(), TRUE_PARAMS[k]) + 2.0 * n_dr.std()
    grid = np.linspace(lo, hi, 200)
    prior_pdf = np.exp(-0.5 * ((grid - PRIOR_MEANS[k]) / PRIOR_STDS[k]) ** 2) / (
        PRIOR_STDS[k] * np.sqrt(2.0 * np.pi)
    )
    ax.hist(p_dr, bins=26, density=True, color=COLORS["pf"], alpha=0.35, label="Pathfinder (800)")
    ax.hist(n_dr, bins=26, density=True, histtype="step", lw=2.0, color=COLORS["nuts"], label="NUTS (600)")
    ax.plot(grid, prior_pdf, ":", color=COLORS["prior"], lw=1.4, label="Prior")
    ax.axvline(TRUE_PARAMS[k], color=COLORS["true"], ls="--", lw=1.8, label="True")
    ax.set_title(k)
    ax.set_ylabel("Density" if i == 0 else "")
    ax.grid(alpha=0.2)
    if i == 0:
        ax.legend(fontsize=7.5, loc="upper left")

# Bottom row: 2D joint posterior projections + Pathfinder vs NUTS summary comparison
pairs = [
    ("brain.intra.a", "brain.w"),
    ("brain.w", "brain.I_o"),
    ("brain.intra.a", "stimulus.scale"),
]
for j, (kx, ky) in enumerate(pairs):
    ax = axes[1, j]
    nx_d, ny_d = nuts.draws_params[kx].reshape(-1), nuts.draws_params[ky].reshape(-1)
    px_d, py_d = pf.draws_params[kx].reshape(-1), pf.draws_params[ky].reshape(-1)
    r_corr = float(np.corrcoef(nx_d, ny_d)[0, 1])
    ax.scatter(px_d, py_d, s=10, alpha=0.25, color=COLORS["pf"], label="Pathfinder")
    ax.scatter(nx_d, ny_d, s=12, alpha=0.38, color=COLORS["nuts"], label="NUTS")
    ax.plot(TRUE_PARAMS[kx], TRUE_PARAMS[ky], "*", ms=13, color=COLORS["true"], mec="k", label="True")
    ax.set_xlabel(kx)
    ax.set_ylabel(ky)
    ax.set_title(f"{kx} vs {ky} (r={r_corr:+.2f})")
    ax.grid(alpha=0.2)
    if j == 0:
        ax.legend(fontsize=7.5, loc="upper right")

# Bottom-right: NUTS Rhat & ESS summary bar panel
ax_diag = axes[1, 3]
y_pos = np.arange(len(PARAM_NAMES))
bars = ax_diag.barh(y_pos, nuts.ess_bulk, color="#4c72b0", alpha=0.88)
ax_diag.axvline(100, color="#d62728", ls="--", lw=1.2, label="Min target (100)")
ax_diag.set_yticks(y_pos)
ax_diag.set_yticklabels([f"{k}\n(Rhat={nuts.rhat[idx]:.3f})" for idx, k in enumerate(PARAM_NAMES)], fontsize=8.5)
ax_diag.set_xlabel("Rank-normalized Bulk ESS")
ax_diag.set_title(f"4-Chain Mixing (div={ns['total_divergent']}, E-BFMI={ns['min_ebfmi']:.2f})")
ax_diag.legend(fontsize=8, loc="lower right")
ax_diag.grid(alpha=0.2)

fig.suptitle("76-Region Connectome: Multi-Path Pathfinder vs. Dense-Metric NUTS Posterior", fontsize=12)
fig.savefig(_FIG_DIR / "fit_pathfinder_nuts_76_connectome.png", dpi=130, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Chain Traces & 76-Region Posterior Predictive Check
#
# Finally, we check multi-chain stationarity alongside energy diagnostics and roll forward 32 posterior draws through `prob.predict(...)` to confirm that the 5–95% posterior predictive bands track both stimulated prefrontal hubs and unstimulated downstream regions with residuals matching $\mathcal{N}(0, 0.030^2)$.

# %%
# Roll out 32 posterior draws for posterior predictive uncertainty
rng_pp = np.random.default_rng(7)
z_flat = nuts.z.reshape(-1, nuts.z.shape[-1])
pick = rng_pp.choice(z_flat.shape[0], size=32, replace=False)
pp_trajs = np.stack([prob.predict(z_flat[idx])[0][1] for idx in pick], axis=0)  # (32, T, 1, 76, 1)
pp_mean = pp_trajs.mean(axis=0)
pp_lo = np.percentile(pp_trajs, 5.0, axis=0)
pp_hi = np.percentile(pp_trajs, 95.0, axis=0)

resid = (y_noisy - pp_mean).ravel()
print(f"Posterior predictive residual std={resid.std():.4f} (data noise sigma={SIGMA_OBS:.4f})")

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0), layout="constrained")

# Panel A: 4-chain trace for strongly correlated recurrence parameter
chain_cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for c in range(nuts.u.shape[0]):
    axes[0].plot(nuts.draws_params["brain.w"][c, :], color=chain_cols[c], lw=1.0, alpha=0.85, label=f"Chain {c}")
axes[0].axhline(TRUE_PARAMS["brain.w"], color="k", ls="--", lw=1.3, label="True w")
axes[0].set_title("Post-Warmup Trace: brain.w")
axes[0].set_xlabel("Draw (per chain)")
axes[0].set_ylabel("brain.w")
axes[0].legend(fontsize=7.5, ncol=2)
axes[0].grid(alpha=0.25)

# Panel B: 76-region posterior predictive bands on hub + downstream regions
for idx, col, tag in [
    (int(HUB_IDX[-1]), "#d62728", "Hub"),
    (int(DOWNSTREAM_IDX[-1]), "#1f77b4", "Downstream"),
]:
    axes[1].fill_between(t_obs, pp_lo[:, 0, idx, 0], pp_hi[:, 0, idx, 0], color=col, alpha=0.22)
    axes[1].plot(t_obs, pp_mean[:, 0, idx, 0], color=col, lw=2.0, label=f"{LABELS[idx]} ({tag} mean)")
    axes[1].plot(t_obs, y_noisy[:, 0, idx, 0], "o", ms=3.5, color=col, alpha=0.55)
axes[1].set_title("Posterior Predictive (5-95% CI vs Noisy Data)")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("Synaptic gating $S(t)$")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.25)

# Panel C: Residual calibration vs Gaussian noise assumption
xg = np.linspace(-0.12, 0.12, 200)
axes[2].hist(resid, bins=30, density=True, color="#4c72b0", edgecolor="white", alpha=0.85, label="Residuals")
axes[2].plot(xg, np.exp(-0.5 * (xg / SIGMA_OBS) ** 2) / (SIGMA_OBS * np.sqrt(2 * np.pi)), "k--", lw=1.8, label=rf"$\mathcal{{N}}(0, {SIGMA_OBS}^2)$")
axes[2].set_title(rf"Residual Calibration across 76 Regions ($\hat{{\sigma}}={resid.std():.3f}$)")
axes[2].set_xlabel(r"Observation residual $y - \mathbb{E}[\hat{y}]$")
axes[2].set_ylabel("Density")
axes[2].legend(fontsize=8.5)
axes[2].grid(alpha=0.25)

plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Two-stage default workflow (`StanPathfinderSampler` -> `StanNutsSampler(..., init=pf, metric="dense")`)**: Running Pathfinder first takes only a few seconds and hands both overdispersed starting points and a pre-conditioned dense inverse mass matrix directly to multi-chain C++ NUTS, achieving $\hat{R} \approx 1.01$, high E-BFMI ($\approx 1.0$), and zero divergences across 76 coupled regions.
# - **Exact likelihood scaling with `TrajectoryTarget(..., loss="mse")`**: Multiplying MSE by `0.5 * M_obs / sigma_obs**2` aligns the C++ adjoint objective directly with exact Gaussian log-likelihood curvature.
# - **Simplex & constrained transforms**: Beyond scalar bounds (`SigmoidBox`), `FitParameter(..., bijector=Simplex())` supports full stick-breaking simplex parameterization natively in C++ for compositional parameters such as region/input weights.
