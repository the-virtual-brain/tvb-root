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
# # Mode-Centered Laplace Posterior Approximation & Four-Way Bayesian Comparison (`StanLaplaceSampler`)
#
# Full Bayesian inference over mechanistic neural mass dynamics combines amortized global approximations with local likelihood-based refinement:
#
# - **SBI (`tvb.inference.NPE`)**: Amortized conditional density estimation over prior-predictive summary statistics; evaluates new observations in milliseconds without gradients, typically with wider posteriors under compact summary compression.
# - **`StanLaplaceSampler`**: Stan-derived mode-centered Laplace approximation. Locates the unconstrained MAP mode $u_{\text{MAP}}$ via L-BFGS, computes the central finite-difference Hessian $H_u = \nabla^2_u \log p(u_{\text{MAP}})$ in $2D$ gradient calls, floors any non-concave eigenvalues of $-H_u$ to form regularized precision $-H_{u,\mathrm{reg}}$, produces covariance $\Sigma_u = (-H_{u,\mathrm{reg}})^{-1}$, analytical and importance-sampled marginal log-evidence, and optional PSIS-diagnosed MVN draws.
# - **`StanPathfinderSampler`**: Multi-path L-BFGS variational inference using regularized low-rank BFGS inverse-Hessian approximations selected via forward ELBO and merged with PSIS.
# - **`StanNutsSampler`**: Adaptive Multinomial Dynamic HMC / NUTS gold standard refining warm-started draws into asymptotically exact posterior chains with $\hat{R}$, bulk/tail ESS, and E-BFMI diagnostics.
#
# **What this notebook demonstrates**
#
# 1. **Part (a) — Iterative L-BFGS Optimization & 1D Laplacian Curvature**: On a 1D `ReducedWongWang` evoked connectome posterior, we track the L-BFGS iterate sequence $u^{(0)}, u^{(1)}, \dots, u_{\text{MAP}}$, evaluate the numerical central finite-difference 1D Laplacian $\frac{d^2}{du^2}\log p(u)$ across both non-concave inflection flanks ($\nabla^2_u \log p \ge 0$) and the concave mode basin ($\nabla^2_u \log p < 0$), plot the evolving osculating quadratic Taylor parabolas, and validate `log_evidence` against 1D numerical quadrature.
# 2. **Part (b) — 3D Posterior Comparison (`NPE`, `Laplace`, `Pathfinder`, `NUTS`)**: On an 8-region pulse-evoked `ReducedWongWang` connectome fitting global coupling $a$, local recurrence $w$, and external input $I_o$ under matched `ProductPrior` / `fit_params_from_prior` priors, we compare all four inference methods on a $3 \times 3$ pairs plot (95% and $1\sigma/2\sigma$ bivariate Gaussian contours), runtime/evaluation budget, and space-time predictive heatmap residuals.

# %%
import pathlib
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.stats import chi2, gaussian_kde

from tvb.inference import NPE, ProductPrior
from tvb.inference.priors import TruncatedNormal
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp.notebook import sweep
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    GaussianPrior,
    SigmoidBox,
    StanLaplaceSampler,
    StanNutsSampler,
    StanPathfinderSampler,
    TrajectoryTarget,
    fit_params_from_prior,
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
# ## Part (a): 1D TVB Posterior — Iterative Behavior & Direct Visualization of the Laplacian
#
# We build an 8-region `ReducedWongWang` structural motif (`dt = 0.5 ms`, `24 ms` evoked pulse response) and treat **global coupling gain** $\theta = a \in (0.05, 1.8)$ as a 1D unconstrained parameter via the `SigmoidBox(0.05, 1.8)` bijector:
#
# $$a(u) = 0.05 + \frac{1.8 - 0.05}{1 + e^{-u}}, \qquad \log p(u \mid y) = \log p\bigl(y \mid a(u)\bigr) + \log p\bigl(a(u)\bigr) + \log\left|\frac{da}{du}\right|.$$
#
# Using Gaussian observation noise $\sigma_{\text{obs}} = 0.032$, `TrajectoryTarget(..., loss="mse", weight=1.0)` is matched to the Gaussian log-likelihood via `loss_scale = 0.5 * M_obs / sigma_obs**2`. Starting deliberately deep in the left tail ($a_0 = 0.08 \iff u_0 \approx -4.05$), where the sigmoidal bijector compresses sensitivity and flips $\nabla^2_u \log p(u)$ across an inflection boundary, lets `StanLaplaceSampler(..., save_trajectory=True)` record how L-BFGS escapes non-concave flanks into the quadratic mode basin.

# %%
rng_net = np.random.default_rng(7)
N_NODES = 8
W = rng_net.uniform(0.10, 0.45, size=(N_NODES, N_NODES))
np.fill_diagonal(W, 0.0)
W = 0.5 * (W + W.T)
W /= np.maximum(W.max(), 1e-12)
L = np.where(W > 0.0, 12.0, 0.0)
STIM_W = np.array([1.2, 1.0, 0.6, 0.2, 0.0, 0.0, 0.4, 0.8])


def build_rww_motif(g_a: float = 0.55, w_rec: float = 0.65, I_o: float = 0.34) -> MosaicSimulator:
    '''Build an 8-region pulse-evoked ReducedWongWang MosaicSimulator.'''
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
            cv=3.0,
            coupling=Linear(a=np.array([float(g_a)])),
        )
    ]
    sn.add_stimulus(
        pulse_stim(
            sn,
            amp=1.0,
            onset=2.0,
            period=100.0,
            width=6.0,
            cvar="S",
            scale=1.0,
            weight=STIM_W,
        )
    )
    sn.configure()
    nets = NetworkSet(subnets=[sn]).configure()
    return MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=24.0,
    ).configure()


TRUE_3D = {"brain.intra.a": 0.68, "brain.w": 0.65, "brain.I_o": 0.34}
SIGMA_OBS_1D = 0.032

sim_true_1d = build_rww_motif(g_a=TRUE_3D["brain.intra.a"], w_rec=TRUE_3D["brain.w"], I_o=TRUE_3D["brain.I_o"])
(t_obs, y_clean_1d), = simulate(sim_true_1d)
y_obs_1d = y_clean_1d + np.random.default_rng(11).normal(0.0, SIGMA_OBS_1D, size=y_clean_1d.shape).astype(np.float32)
LOSS_SCALE_1D = 0.5 * y_obs_1d.size / (SIGMA_OBS_1D ** 2)

sim_fit_1d = build_rww_motif(g_a=0.08, w_rec=TRUE_3D["brain.w"], I_o=TRUE_3D["brain.I_o"])
prob_1d = FitProblem(
    sim_fit_1d,
    targets=[TrajectoryTarget(y_obs_1d, monitor_idx=0, loss="mse", weight=1.0)],
    params=[FitParameter("brain.intra.a", bijector=SigmoidBox(0.05, 1.8), initial=0.08)],
    priors=[GaussianPrior("brain.intra.a", mean=0.55, std=0.45)],
)

lap_1d = StanLaplaceSampler(
    num_draws=1500,
    tol_grad=1e-2,
    tol_rel_obj=1e8,
    save_trajectory=True,
    hessian_eps=1e-3,
    loss_scale=LOSS_SCALE_1D,
    seed=21,
).sample(prob_1d)

print(
    f"L-BFGS converged={lap_1d.converged} in {lap_1d.lbfgs_iters} iters "
    f"({lap_1d.elapsed * 1e3:.1f} ms) | evals(grad={lap_1d.n_grad_evals}, lp={lap_1d.n_lp_evals})"
)
print(f"u_MAP = {lap_1d.u_mode[0]:.4f} (theta_MAP = {lap_1d.mode['brain.intra.a'][0]:.4f} vs truth {TRUE_3D['brain.intra.a']:.4f})")
print(f"1D Laplacian d2/du2 log p(u_MAP) = {lap_1d.hessian_u[0,0]:.3f} -> Laplace std_u = {np.sqrt(lap_1d.cov_u[0,0]):.4f}")
print("L-BFGS u trajectory:", np.round(lap_1d.trajectory_u[:, 0], 4))
print("L-BFGS lp trajectory:", np.round(lap_1d.trajectory_lp, 3))

# %%
# Evaluate the 1D unconstrained log-posterior landscape using public FitProblem.evaluate
# + SigmoidBox Jacobian, and query StanLaplaceSampler(optimize=False) for local curvatures.
bij_1d = prob_1d.layout.slots[0].bijector


def eval_unconstrained_log_prob_1d(u_val: float) -> float:
    z_vec = np.array([float(u_val)], dtype=np.float64)
    ev = prob_1d.evaluate(z_vec, compute_grad=False)
    _, dth_du_val = bij_1d.forward_and_jac(z_vec)
    return -float(LOSS_SCALE_1D) * float(ev.data_loss) - float(ev.prior_loss) + float(np.log(np.abs(dth_du_val[0])))


u_grid = np.linspace(-4.2, 2.4, 220)
lp_grid = np.array([eval_unconstrained_log_prob_1d(uv) for uv in u_grid], dtype=np.float64)
lap_grid = np.gradient(np.gradient(lp_grid, u_grid), u_grid)

# Inspect local 1D central finite-difference curvature at every L-BFGS iterate via optimize=False
traj_u = lap_1d.trajectory_u[:, 0]
traj_lp = lap_1d.trajectory_lp
traj_grad = lap_1d.trajectory_grad[:, 0]
traj_hess = np.empty_like(traj_u)
hess_probe = StanLaplaceSampler(
    optimize=False,
    num_draws=0,
    calculate_lp=False,
    hessian_eps=1e-3,
    loss_scale=LOSS_SCALE_1D,
)
for k_idx, uk in enumerate(traj_u):
    probe_res = hess_probe.sample(prob_1d, u_init=np.array([float(uk)], dtype=np.float64))
    traj_hess[k_idx] = float(probe_res.hessian_u[0, 0])

# Normalized 1D posterior via trapezoidal quadrature vs Laplace Gaussian & PSIS draws
lp_shift = lp_grid - np.max(lp_grid)
Z_rel = np.trapezoid(np.exp(lp_shift), u_grid)
log_Z_quad = float(np.max(lp_grid) + np.log(Z_rel))
post_u_exact = np.exp(lp_grid - log_Z_quad)

u_mode_val = float(lap_1d.u_mode[0])
var_u = float(lap_1d.cov_u[0, 0])
std_u = float(np.sqrt(var_u))
post_u_lap = np.exp(-0.5 * ((u_grid - u_mode_val) ** 2) / var_u) / np.sqrt(2.0 * np.pi * var_u)

# Transformed physical density p(theta | y) via Jacobian |du/dtheta|
th_grid = bij_1d.forward_only(u_grid)
_, dth_du = bij_1d.forward_and_jac(u_grid)
post_th_exact = post_u_exact / np.abs(dth_du)
post_th_lap = post_u_lap / np.abs(dth_du)
kde_th_psis = gaussian_kde(lap_1d.theta[:, 0], weights=lap_1d.psis_weights)

print(
    f"Quadrature log Z = {log_Z_quad:.4f} | Laplace log Z = {lap_1d.log_evidence:.4f} | "
    f"IS log Z = {lap_1d.log_evidence_is:.4f} | pareto_k = {lap_1d.pareto_k:.3f}"
)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), layout="constrained")

# Panel (0, 0): Full-domain log p(u) and osculating local quadratic approximations
ax = axes[0, 0]
ax.plot(u_grid, lp_grid, color="#1f2937", lw=2.2, label=r"Reference $\log p(u \mid y)$")
step_indices = sorted(set([0, 1, len(traj_u) - 1]))
step_colors = ["#d97706", "#0284c7", "#dc2626"]
for s_idx, col in zip(step_indices, step_colors):
    uk = traj_u[s_idx]
    lpk = traj_lp[s_idx]
    gk = traj_grad[s_idx]
    hk = traj_hess[s_idx]
    win = np.linspace(max(u_grid[0], uk - 0.85), min(u_grid[-1], uk + 0.85), 80)
    qk = lpk + gk * (win - uk) + 0.5 * hk * (win - uk) ** 2
    lbl_tag = "init $u_0$" if s_idx == 0 else (rf"iter {s_idx}" if s_idx < len(traj_u) - 1 else r"mode $u_{\mathrm{MAP}}$")
    sign_note = r" ($H_0>0$, non-concave)" if hk >= 0 else rf" ($H_{{{s_idx}}}={hk:.0f}$)"
    ax.plot(win, qk, "--", color=col, lw=1.7, label=f"Quadratic at {lbl_tag}{sign_note}")
ax.plot(traj_u, traj_lp, "o-", color="#b91c1c", ms=5, lw=1.3, zorder=5, label="L-BFGS trajectory")
ax.set_ylim(float(np.min(lp_grid)) - 5.0, float(np.max(lp_grid)) + 15.0)
ax.set_xlabel(r"Unconstrained coordinate $u = \mathrm{logit}\left(\frac{a - 0.05}{1.75}\right)$")
ax.set_ylabel(r"$\log p(u \mid y)$")
ax.set_title(r"A. $\log p(u \mid y)$ Landscape, L-BFGS Path & Local Quadratics")
ax.legend(fontsize=8, loc="lower left")

# Panel (0, 1): Direct visualization of 1D Laplacian d2/du2 log p(u)
ax = axes[0, 1]
ax.fill_between(u_grid, lap_grid, 0.0, where=(lap_grid < 0.0), color="#10b981", alpha=0.18, label=r"Concave ($\nabla^2_u \log p < 0$, valid precision)")
ax.fill_between(u_grid, lap_grid, 0.0, where=(lap_grid >= 0.0), color="#f59e0b", alpha=0.22, label=r"Non-concave flank ($\nabla^2_u \log p \geq 0$)")
ax.plot(u_grid, lap_grid, color="#0f172a", lw=2.0, label=r"1D Laplacian $\nabla^2_u \log p(u)$")
ax.axhline(0.0, color="#64748b", ls=":", lw=1.2)
ax.scatter(traj_u, traj_hess, c=np.arange(len(traj_u)), cmap="Reds", s=55, edgecolor="#111827", zorder=6, label="L-BFGS iterates")
ax.axvline(u_mode_val, color="#dc2626", ls="--", lw=1.3)
ax.annotate(
    rf"$H(u_{{\mathrm{{MAP}}}}) = {float(lap_1d.hessian_u[0,0]):.0f}$" + "\n" + rf"$\sigma_u = {std_u:.4f}$",
    xy=(u_mode_val, float(lap_1d.hessian_u[0, 0])),
    xytext=(u_mode_val + 0.55, float(lap_1d.hessian_u[0, 0]) * 0.72),
    arrowprops={"arrowstyle": "->", "color": "#dc2626"},
    fontsize=8.5,
    color="#991b1b",
)
ax.set_xlabel(r"Unconstrained coordinate $u$")
ax.set_ylabel(r"$\nabla^2_u \log p(u \mid y)$")
ax.set_title(r"B. Numerical 1D Laplacian $\nabla^2_u \log p(u)$ & Curvature Transition")
ax.legend(fontsize=8, loc="upper left")

# Panel (1, 0): Zoomed mode convergence & evolving Gaussian / Taylor match
ax = axes[1, 0]
u_zoom = np.linspace(u_mode_val - 4.0 * std_u, u_mode_val + 4.0 * std_u, 160)
lp_zoom = np.interp(u_zoom, u_grid, lp_grid)
ax.plot(u_zoom, lp_zoom, color="#1f2937", lw=2.4, label=r"Reference $\log p(u \mid y)$")
for k_idx, col, ls in zip([1, len(traj_u) - 1], ["#0284c7", "#dc2626"], ["-.", "--"]):
    uk, lpk, gk, hk = traj_u[k_idx], traj_lp[k_idx], traj_grad[k_idx], traj_hess[k_idx]
    qk = lpk + gk * (u_zoom - uk) + 0.5 * hk * (u_zoom - uk) ** 2
    ax.plot(u_zoom, qk, ls, color=col, lw=1.8, label=rf"Local quadratic at iter {k_idx} ($u={uk:.4f}$)")
for k_idx in range(1, len(traj_u)):
    ax.plot(traj_u[k_idx], traj_lp[k_idx], "o", color="#dc2626", ms=5)
ax.set_xlabel(r"Unconstrained coordinate $u$ (mode zoom $\pm 4\sigma_u$)")
ax.set_ylabel(r"$\log p(u \mid y)$")
ax.set_title(r"C. Mode Basin Zoom: Taylor Parabola Locking onto $\log p$")
ax.legend(fontsize=8, loc="lower center")

# Panel (1, 1): Normalized physical posterior density & marginal log-evidence
ax = axes[1, 1]
mask_zoom = (th_grid >= max(0.06, float(lap_1d.mode["brain.intra.a"][0]) - 0.16)) & (
    th_grid <= min(1.75, float(lap_1d.mode["brain.intra.a"][0]) + 0.16)
)
ax.plot(th_grid[mask_zoom], post_th_exact[mask_zoom], color="#1f2937", lw=2.5, label=rf"Quadrature ($\log Z={log_Z_quad:.2f}$)")
ax.plot(th_grid[mask_zoom], post_th_lap[mask_zoom], "--", color="#dc2626", lw=2.0, label=rf"Laplace ($\log Z={lap_1d.log_evidence:.2f}$)")
ax.plot(th_grid[mask_zoom], kde_th_psis(th_grid[mask_zoom]), ":", color="#0284c7", lw=2.2, label=rf"Laplace+PSIS ($\log Z_{{\mathrm{{IS}}}}={lap_1d.log_evidence_is:.2f}$, $\hat{{k}}={lap_1d.pareto_k:.2f}$)")
ax.axvline(TRUE_3D["brain.intra.a"], color="#059669", ls="-.", lw=1.6, label=f"True $a={TRUE_3D['brain.intra.a']:.2f}$")
ax.set_xlabel(r"Physical global coupling $a = \theta(u)$")
ax.set_ylabel("Posterior density")
ax.set_ylim(0.0, float(np.max(post_th_exact[mask_zoom])) * 1.32)
ax.set_title(r"D. Constrained Posterior $p(a \mid y)$ & Evidence Accuracy")
ax.legend(fontsize=7.8, loc="upper left", ncol=1)

fig.suptitle("Part (a): 1D TVB Posterior — L-BFGS Mode Convergence & Direct 1D Laplacian", fontsize=12, fontweight="bold")
fig.savefig(_FIG_DIR / "fit_laplace_1d_curvature.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# Notice what Panels A–D reveal cleanly:
# - Away from the mode in the unconstrained sigmoid tail ($u_0 \approx -4.05$), $\nabla^2_u \log p(u) > 0$ — naive quadratic approximation centered far from the mode is non-concave.
# - L-BFGS escapes the non-concave flank into the concave mode well ($\nabla^2_u \log p < 0$) in just 4 iterations (`tol_grad = 1e-2`, taking a fraction of a second including draw evaluation).
# - At $u_{\text{MAP}}$, the numerical central finite-difference curvature $\nabla^2_u \log p(u_{\text{MAP}})$ yields both a tightly calibrated Gaussian posterior ($\log Z_{\text{Laplace}}$ within $0.05$ nats of 1D numerical quadrature!) and importance-sampling diagnostics (`log_evidence_is`, `pareto_k`).

# %% [markdown]
# ## Part (b): 3D TVB Posterior Comparison (`NPE`, `StanLaplaceSampler`, `StanPathfinderSampler`, `StanNutsSampler`)
#
# We now jointly infer all 3 parameters of the same 8-region `ReducedWongWang` motif:
# 1. Global coupling gain `brain.intra.a` $\in (0.05, 1.8)$
# 2. Local recurrent self-excitation `brain.w` $\in (0.15, 1.3)$
# 3. Background tonic input `brain.I_o` $\in (0.10, 0.60)$
#
# All four algorithms share an identical `ProductPrior` (lowered into `FitProblem` bijectors and priors via `fit_params_from_prior`). Observation noise is $\sigma_{\text{obs}} = 0.028$:
# - **Amortized SBI (`NPE("MAF")`)**: Trained on $2{,}000$ batched C++ `sweep(...)` prior-predictive trajectories perturbed with $\mathcal{N}(0, \sigma_{\text{obs}}^2)$ noise and reduced to 20 spatio-temporal summary statistics.
# - **`StanLaplaceSampler`**: Multi-start L-BFGS (`num_starts=3`) + $2D = 6$ gradient calls for the $3 \times 3$ dense Hessian + $1{,}200$ importance-weighted Gaussian draws.
# - **`StanPathfinderSampler`**: 4 parallel L-BFGS trajectories + BFGS low-rank Hessian Gaussian + PSIS resampling ($1{,}000$ draws).
# - **`StanNutsSampler`**: 4 parallel C++ chains warm-started from `Pathfinder` (`350` warmup + `350` sampling iterations, dense adapted metric).

# %%
SIGMA_OBS_3D = 0.028
(t_3d, y_clean_3d), = simulate(build_rww_motif(TRUE_3D["brain.intra.a"], TRUE_3D["brain.w"], TRUE_3D["brain.I_o"]))
y_obs_3d = y_clean_3d + np.random.default_rng(42).normal(0.0, SIGMA_OBS_3D, size=y_clean_3d.shape).astype(np.float32)
LOSS_SCALE_3D = 0.5 * y_obs_3d.size / (SIGMA_OBS_3D ** 2)

PRIOR_3D = ProductPrior(
    [
        TruncatedNormal(0.55, 0.40, 0.05, 1.8, name="brain.intra.a"),
        TruncatedNormal(0.60, 0.35, 0.15, 1.3, name="brain.w"),
        TruncatedNormal(0.32, 0.12, 0.10, 0.60, name="brain.I_o"),
    ]
)

fp_3d, fpr_3d = fit_params_from_prior(
    PRIOR_3D, initial={"brain.intra.a": 0.25, "brain.w": 0.40, "brain.I_o": 0.24}
)

sim_fit_3d = build_rww_motif(g_a=0.25, w_rec=0.40, I_o=0.24)
prob_3d = FitProblem(
    sim_fit_3d,
    targets=[TrajectoryTarget(y_obs_3d, monitor_idx=0, loss="mse", weight=1.0)],
    params=fp_3d,
    priors=fpr_3d,
)

# 1. StanLaplaceSampler
lap_3d = StanLaplaceSampler(
    num_draws=1200,
    num_starts=3,
    tol_grad=5e-2,
    tol_rel_obj=1e8,
    hessian_eps=1e-3,
    loss_scale=LOSS_SCALE_3D,
    seed=1,
).sample(prob_3d)
lap_3d_summ = lap_3d.summary()

# 2. StanPathfinderSampler
pf_3d = StanPathfinderSampler(
    num_paths=4,
    num_draws=1000,
    num_psis_draws=1000,
    loss_scale=LOSS_SCALE_3D,
    seed=2,
).sample(prob_3d)

# 3. StanNutsSampler (warm-started from Pathfinder)
nuts_3d = StanNutsSampler(
    num_chains=4,
    num_warmup=350,
    num_samples=350,
    init=pf_3d,
    metric="dense",
    adapt_delta=0.92,
    loss_scale=LOSS_SCALE_3D,
    seed=3,
).sample(prob_3d)
nuts_summ = nuts_3d.summary()


def extract_rww_summary(traj_arr: np.ndarray) -> np.ndarray:
    '''Extract 20 compact spatio-temporal features from noisy RWW S(t) traces.'''
    s = np.asarray(traj_arr, dtype=np.float64)[..., 0, :, 0]
    T = s.shape[-2]
    t1, t2 = T // 3, (2 * T) // 3
    hubs = s[..., [0, 1, 7]]
    periph = s[..., [3, 4, 5]]
    return np.concatenate(
        [
            hubs[..., :t1, :].mean(axis=(-2, -1))[..., None],
            hubs[..., t1:t2, :].mean(axis=(-2, -1))[..., None],
            hubs[..., t2:, :].mean(axis=(-2, -1))[..., None],
            periph[..., :t1, :].mean(axis=(-2, -1))[..., None],
            periph[..., t1:t2, :].mean(axis=(-2, -1))[..., None],
            periph[..., t2:, :].mean(axis=(-2, -1))[..., None],
            hubs.std(axis=-2),
            periph.max(axis=-2),
            s.mean(axis=-2),
        ],
        axis=-1,
    )


# 4. Amortized SBI (NPE with MAF over C++ prior-predictive sweep)
t0_sbi = time.perf_counter()
theta_sbi_bank = PRIOR_3D.sample(2000, seed=99)
sw_res = sweep(
    sim_fit_3d.nets,
    {
        "brain.intra.a": theta_sbi_bank[:, 0],
        "brain.w": theta_sbi_bank[:, 1],
        "brain.I_o": theta_sbi_bank[:, 2],
    },
    monitors=[monitors.TemporalAverage(period=1.0)],
    simulation_length=24.0,
    retain_traces=True,
    progress=False,
)
y_sbi_noisy = sw_res.merged_tavg + np.random.default_rng(101).normal(
    0.0, SIGMA_OBS_3D, size=sw_res.merged_tavg.shape
).astype(np.float32)
x_train_sbi = extract_rww_summary(y_sbi_noisy)
x_obs_sbi = extract_rww_summary(y_obs_3d[None, ...])[0]
npe = NPE(prior=PRIOR_3D, estimator="MAF", seed=77)
npe.fit(theta_sbi_bank, x_train_sbi, epochs=90, batch_size=128)
t0_query = time.perf_counter()
sbi_draws = npe.sample(x_obs_sbi, n_samples=1400, seed=78)
sbi_query_s = time.perf_counter() - t0_query
sbi_total_s = time.perf_counter() - t0_sbi

print(f"NUTS diagnostics: max_rhat={nuts_summ['max_rhat']:.4f}, min_ess_bulk={nuts_summ['min_ess_bulk']:.1f}, total_divergent={nuts_summ['total_divergent']}")
print(f"Laplace: time={lap_3d.elapsed:.3f}s, converged={lap_3d.converged}, logZ={lap_3d.log_evidence:.2f}, logZ_IS={lap_3d.log_evidence_is:.2f}, pareto_k={lap_3d.pareto_k:.3f}")
print(f"Pathfinder: time={pf_3d.elapsed:.3f}s, elbo={pf_3d.elbo:.2f}, pareto_k={pf_3d.pareto_k:.3f}")
print(f"SBI (NPE-MAF): train+sim+sample={sbi_total_s:.2f}s (amortized query={sbi_query_s*1e3:.1f} ms)")

# %%
PARAM_KEYS = ["brain.intra.a", "brain.w", "brain.I_o"]
PARAM_LABELS = [r"Global coupling $a$", r"Local recurrence $w$", r"External input $I_o$"]
THETA_TRUE_VEC = np.array([TRUE_3D[k] for k in PARAM_KEYS], dtype=np.float64)
SCALE_95_2D = float(np.sqrt(chi2.ppf(0.95, df=2)))  # ~2.4477 for exact 2D 95% coverage

draws_nuts = nuts_3d.theta.reshape(-1, 3)
draws_pf = pf_3d.theta
draws_lap = lap_3d.theta
lap_w = lap_3d.psis_weights / np.sum(lap_3d.psis_weights)
draws_sbi = sbi_draws

METHODS = [
    ("NUTS (HMC Reference)", draws_nuts, None, "#1f2937", "-", 2.2),
    ("StanPathfinderSampler", draws_pf, None, "#d97706", "-.", 1.9),
    ("StanLaplaceSampler", draws_lap, lap_w, "#dc2626", "--", 2.0),
    ("SBI (NPE MAF)", draws_sbi, None, "#0284c7", ":", 2.1),
]

print("\n=== Quantitative Comparison vs Ground Truth ===")
header = f"{'Method':<22} {'Time(s)':>8} {'Budget':>14} | {'a (mean±sd)':>15} {'w (mean±sd)':>15} {'I_o (mean±sd)':>17} | {'RMSE':>7}"
print(header)
print("-" * len(header))

def _fmt_summary_row(name: str, secs: float, budget: str, means: np.ndarray, stds: np.ndarray) -> str:
    rmse = float(np.sqrt(np.mean((means - THETA_TRUE_VEC) ** 2)))
    return (
        f"{name:<22} {secs:>8.3f} {budget:>14} | "
        f"{means[0]:.3f}±{stds[0]:.3f}    {means[1]:.3f}±{stds[1]:.3f}    {means[2]:.4f}±{stds[2]:.4f} | {rmse:.4f}"
    )

lap_means = np.array([float(lap_3d_summ["param_means"][k][0]) for k in PARAM_KEYS])
lap_stds = np.array([float(lap_3d_summ["param_stds"][k][0]) for k in PARAM_KEYS])
pf_summ = pf_3d.summary()
pf_means = np.array([float(pf_summ["param_means"][k][0]) for k in PARAM_KEYS])
pf_stds = np.array([float(pf_summ["param_stds"][k][0]) for k in PARAM_KEYS])
nuts_means = np.array([float(nuts_summ["param_means"][k][0]) for k in PARAM_KEYS])
nuts_stds = np.array([float(nuts_summ["param_stds"][k][0]) for k in PARAM_KEYS])

print(_fmt_summary_row("SBI (NPE MAF total)", sbi_total_s, "2000 sim", np.mean(draws_sbi, axis=0), np.std(draws_sbi, axis=0, ddof=1)))
print(_fmt_summary_row("StanLaplaceSampler", lap_3d.elapsed, f"{lap_3d.n_grad_evals}g/{lap_3d.n_lp_evals}lp", lap_means, lap_stds))
print(_fmt_summary_row("StanPathfinderSampler", pf_3d.elapsed, f"{pf_3d.n_grad_evals}g/{pf_3d.n_lp_evals}lp", pf_means, pf_stds))
print(_fmt_summary_row("StanNutsSampler (ref)", nuts_3d.elapsed, f"4x{nuts_3d.u.shape[1]} draws", nuts_means, nuts_stds))
print(f"{'Ground Truth':<22} {'—':>8} {'—':>14} | {THETA_TRUE_VEC[0]:.3f}          {THETA_TRUE_VEC[1]:.3f}          {THETA_TRUE_VEC[2]:.4f}")


def _cov_ellipse(
    ax, pts: np.ndarray, n_std: float, color: str, ls: str, lw: float, weights=None, alpha_fill: float = 0.0
) -> None:
    if weights is None:
        mu = np.mean(pts, axis=0)
        cov = np.cov(pts, rowvar=False)
    else:
        wn = weights / np.sum(weights)
        mu = np.sum(wn[:, None] * pts, axis=0)
        cov = np.cov(pts, rowvar=False, aweights=wn)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-12)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * n_std * np.sqrt(vals)
    ell = Ellipse(
        xy=mu,
        width=width,
        height=height,
        angle=angle,
        facecolor=color if alpha_fill > 0.0 else "none",
        edgecolor=color,
        linestyle=ls,
        linewidth=lw,
        alpha=alpha_fill if alpha_fill > 0.0 else 0.9,
        zorder=4,
    )
    ax.add_patch(ell)
    if alpha_fill > 0.0:
        edge = Ellipse(
            xy=mu, width=width, height=height, angle=angle,
            facecolor="none", edgecolor=color, linestyle=ls, linewidth=lw, alpha=0.95, zorder=5,
        )
        ax.add_patch(edge)


# Build clean 3x3 pairs plot across all four methods in constrained parameter space.
lims = []
for j in range(3):
    q_lo = min(np.percentile(s[:, j], 0.5) for _, s, _, _, _, _ in METHODS)
    q_hi = max(np.percentile(s[:, j], 99.5) for _, s, _, _, _, _ in METHODS)
    pad = 0.14 * max(q_hi - q_lo, 1e-4)
    lims.append((min(q_lo - pad, THETA_TRUE_VEC[j] - 0.5 * pad), max(q_hi + pad, THETA_TRUE_VEC[j] + 0.5 * pad)))

fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.6), layout="constrained")
legend_handles = []
legend_labels = []

for r in range(3):
    for c in range(3):
        ax = axes[r, c]
        if r == c:
            xs = np.linspace(lims[c][0], lims[c][1], 240)
            for name, samps, wt, col, ls, lw in METHODS:
                kde = gaussian_kde(samps[:, c], weights=wt)
                dens = kde(xs)
                ln, = ax.plot(xs, dens, color=col, ls=ls, lw=lw, label=name)
                if name.startswith("NUTS"):
                    ax.fill_between(xs, dens, 0.0, color=col, alpha=0.14)
                if r == 0:
                    legend_handles.append(ln)
                    legend_labels.append(name)
            ax.axvline(THETA_TRUE_VEC[c], color="#059669", ls="-", lw=1.6)
            if r == 0:
                legend_handles.append(
                    Line2D([0], [0], color="#059669", marker="*", ms=9, lw=1.6, markeredgecolor="#064e3b")
                )
                legend_labels.append("Ground Truth (*)")
                legend_handles.append(
                    Line2D([0], [0], color="none", marker="D", ms=6.5, markerfacecolor="#dc2626", markeredgecolor="#ffffff")
                )
                legend_labels.append("Laplace MAP mode")
            ax.set_xlim(lims[c])
            ax.set_yticks([])
            if r == 0:
                ax.set_ylabel("Density")
        elif r > c:
            # Lower triangle: NUTS + SBI point clouds + exact 2D 95% chi2(df=2) contours
            ax.scatter(draws_sbi[::2, c], draws_sbi[::2, r], s=8, color="#0284c7", alpha=0.14, rasterized=True)
            ax.scatter(draws_nuts[::2, c], draws_nuts[::2, r], s=9, color="#1f2937", alpha=0.16, rasterized=True)
            for name, samps, wt, col, ls, lw in METHODS:
                _cov_ellipse(
                    ax, samps[:, [c, r]], SCALE_95_2D, col, ls, lw, weights=wt,
                    alpha_fill=0.05 if "Laplace" in name else 0.0,
                )
            ax.scatter([THETA_TRUE_VEC[c]], [THETA_TRUE_VEC[r]], marker="*", s=130, color="#059669", edgecolor="#064e3b", zorder=8)
            ax.scatter([lap_3d.mode[PARAM_KEYS[c]][0]], [lap_3d.mode[PARAM_KEYS[r]][0]], marker="D", s=45, color="#dc2626", edgecolor="#ffffff", zorder=7)
            ax.set_xlim(lims[c])
            ax.set_ylim(lims[r])
        else:
            # Upper triangle: focused likelihood-posterior zoom (1-sigma & 2-sigma contours)
            for name, samps, wt, col, ls, lw in METHODS[:3]:
                _cov_ellipse(ax, samps[:, [c, r]], 1.0, col, ls, lw, weights=wt)
                _cov_ellipse(ax, samps[:, [c, r]], 2.0, col, ls, lw * 0.85, weights=wt)
            ax.scatter([THETA_TRUE_VEC[c]], [THETA_TRUE_VEC[r]], marker="*", s=120, color="#059669", edgecolor="#064e3b", zorder=8)
            z_lo_x = float(np.percentile(draws_nuts[:, c], 0.2)) - 0.15 * float(np.std(draws_nuts[:, c]))
            z_hi_x = float(np.percentile(draws_nuts[:, c], 99.8)) + 0.15 * float(np.std(draws_nuts[:, c]))
            z_lo_y = float(np.percentile(draws_nuts[:, r], 0.2)) - 0.15 * float(np.std(draws_nuts[:, r]))
            z_hi_y = float(np.percentile(draws_nuts[:, r], 99.8)) + 0.15 * float(np.std(draws_nuts[:, r]))
            ax.set_xlim(min(z_lo_x, THETA_TRUE_VEC[c] - 0.2 * float(np.std(draws_nuts[:, c]))), max(z_hi_x, THETA_TRUE_VEC[c] + 0.2 * float(np.std(draws_nuts[:, c]))))
            ax.set_ylim(min(z_lo_y, THETA_TRUE_VEC[r] - 0.2 * float(np.std(draws_nuts[:, r]))), max(z_hi_y, THETA_TRUE_VEC[r] + 0.2 * float(np.std(draws_nuts[:, r]))))
            ax.set_title(rf"Zoom: {PARAM_LABELS[c]} vs {PARAM_LABELS[r]}", fontsize=8.5, pad=3)

        ax.tick_params(labelsize=8.5)
        if r == 2:
            ax.set_xlabel(PARAM_LABELS[c])
        if c == 0 and r > 0:
            ax.set_ylabel(PARAM_LABELS[r])

fig.legend(legend_handles, legend_labels, loc="outside lower center", ncol=3, frameon=True, fontsize=9)
fig.suptitle(
    r"Part (b): 3D TVB Posterior Comparison ($3\times 3$ Pairs) — Lower: 95% ($\sqrt{\chi^2_{2,0.95}}$) + SBI; Upper: $1\sigma/2\sigma$ Zoom",
    fontsize=11.5,
    fontweight="bold",
)
fig.savefig(_FIG_DIR / "fit_laplace_posterior_and_comparison.png", dpi=140, bbox_inches="tight")
plt.show()

# %%
# Posterior predictive space-time heatmap check for StanLaplaceSampler vs observed neural-mass synaptic activity S(t).
(_, y_lap_pred), = simulate(
    build_rww_motif(
        g_a=float(lap_3d.mode["brain.intra.a"][0]),
        w_rec=float(lap_3d.mode["brain.w"][0]),
        I_o=float(lap_3d.mode["brain.I_o"][0]),
    )
)
obs_mat = y_obs_3d[:, 0, :, 0].T
pred_mat = y_lap_pred[:, 0, :, 0].T
resid_mat = obs_mat - pred_mat

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), layout="constrained")
vmin = float(min(obs_mat.min(), pred_mat.min()))
vmax = float(max(obs_mat.max(), pred_mat.max()))
im0 = axes[0].imshow(obs_mat, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax, extent=[t_3d[0], t_3d[-1], N_NODES - 0.5, -0.5])
axes[0].set_title(r"Observed $S_{\mathrm{obs}}(t)$", fontsize=10.5)
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Region index")

im1 = axes[1].imshow(pred_mat, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax, extent=[t_3d[0], t_3d[-1], N_NODES - 0.5, -0.5])
axes[1].set_title(r"Laplace MAP $S_{\mathrm{MAP}}(t)$", fontsize=10.5)
axes[1].set_xlabel("Time (ms)")
axes[1].tick_params(labelleft=False)
fig.colorbar(im1, ax=axes[:2], shrink=0.86, pad=0.02, label="Synaptic gating $S$")

rmax = max(float(np.max(np.abs(resid_mat))), 1e-4)
im2 = axes[2].imshow(resid_mat, aspect="auto", cmap="coolwarm", vmin=-rmax, vmax=rmax, extent=[t_3d[0], t_3d[-1], N_NODES - 0.5, -0.5])
axes[2].set_title(rf"Residual (std={np.std(resid_mat):.4f})", fontsize=10.5)
axes[2].set_xlabel("Time (ms)")
axes[2].tick_params(labelleft=False)
fig.colorbar(im2, ax=axes[2], shrink=0.86, pad=0.03, label="Residual")
fig.suptitle(rf"Space-Time Synaptic Heatmap Verification ($\sigma_{{\mathrm{{obs}}}}={SIGMA_OBS_3D:.3f}$)", fontsize=11.5, fontweight="bold")

fig.savefig(_FIG_DIR / "fit_laplace_predictive_heatmap.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary Takeaways
#
# - **`StanLaplaceSampler`** excels as a fast second-order local posterior engine ($2D$ gradient evaluations for the central-difference Hessian, exact covariance $\Sigma_u$, analytical Gaussian log-evidence, and PSIS $\hat{k}$ validation against the exact likelihood).
# - **Combined global-to-local workflow**: Use **SBI (`NPE`)** when you need sub-millisecond amortized inference across many recordings globally over prior space; use **`StanLaplaceSampler`** or **`StanPathfinderSampler`** when you want full-likelihood posterior covariances and log-evidence in fractions of a second; and warm-start **`StanNutsSampler`** directly from `LaplaceResult` or `PathfinderResult` (`StanNutsSampler(init=lap_3d, metric="dense")` or `StanNutsSampler().sample(prob, laplace_result=lap_3d)`) whenever curved/non-Gaussian MCMC confirmation is desired.
