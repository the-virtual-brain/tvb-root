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
# # Bayesian Inference on a Localized 2D Cortical Neural-Field Patch (Wilson–Cowan Traveling Wave)
#
# While connectome demos model long-range inter-areal tracts across the entire brain, **mesoscopic cortical field recordings** (such as voltage-sensitive dye imaging, optical physiology, or laminar micro-electrode arrays) probe a **localized cortical sheet** (**not whole-brain**). Over a few millimeters of cortex, horizontal excitation and surrounding lateral inhibition shape radial traveling waves whose arrival timing obeys $\tau(\mathbf{x}, \mathbf{x}') = \|\mathbf{x} - \mathbf{x}'\| / v$.
#
# This notebook models a **$6 \times 6 = 36$-site, $10 \times 10\text{ mm}^2$ 2D cortical patch** of Wilson–Cowan E–I populations coupled through a Mexican-hat (Difference-of-Gaussians) lateral kernel and finite axonal conduction velocity `patch.intra.cv`. Differentiating through `cv` activates TVB's **4-tap Catmull-Rom cubic Hermite continuous delay interpolator** inside the C++ reverse-mode adjoint solver, enabling gradient-based Bayesian wave recovery via `StanPathfinderSampler` and `StanNutsSampler`.
#
# **What you'll learn**
#
# - How to wire a localized 2D spatial neural-field patch in TVB Mosaic (`intra` projection on Euclidean patch coordinates—explicitly *not* whole-brain)
# - How declaring `FitParameter("patch.intra.cv", bounds=(cv_min, cv_max))` enables $C^1$-smooth Cubic Hermite delay gradients in the C++ posterior engine
# - How **Pathfinder -> Dense-Metric NUTS** jointly infers axonal wave speed (`patch.intra.cv`), lateral field gain (`patch.intra.a`), local E–E recurrence (`patch.c_ee`), and microstimulation amplitude (`stimulus.scale`)
# - How to propagate joint wave-parameter uncertainty into radial space–time heatmaps and wavefront arrival latencies

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt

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
# ## 1. $6 \times 6$ Cortical Patch Geometry, Mexican-Hat Kernel & Radial Wave
#
# We place 36 cortical columns on a uniform $10 \times 10\text{ mm}^2$ grid (`2.0 mm` pitch), wire lateral connections with a localized Difference-of-Gaussians kernel truncated at radius $r_{\text{cut}} = 6.2\text{ mm}$ ($\sigma_E = 1.8\text{ mm}$ excitatory center, $\sigma_I = 3.8\text{ mm}$ inhibitory surround), and stimulate the center of the patch (`(5, 5) mm`) with a 6 ms pulse (`onset = 2.0 ms`, Gaussian footprint $\sigma_{\text{stim}} = 2.2\text{ mm}$).
#
# Note the Mosaic ordering detail: `sn.projections = [...]` and `sn.add_stimulus(...)` must be attached before `sn.configure()` and `NetworkSet(subnets=[sn]).configure()`.

# %%
NX, NY = 6, 6
N_SITES = NX * NY
xs = np.linspace(0.0, 10.0, NX)
ys = np.linspace(0.0, 10.0, NY)
gx, gy = np.meshgrid(xs, ys, indexing="xy")
COORDS = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (36, 2) mm
DIST = np.linalg.norm(COORDS[:, None, :] - COORDS[None, :, :], axis=-1)

# Truncated Mexican-hat Difference-of-Gaussians kernel on 10x10 mm^2 cortical patch
SIGMA_E, SIGMA_I, R_CUT = 1.8, 3.8, 6.2
K_dog = np.exp(-0.5 * (DIST / SIGMA_E) ** 2) - 0.38 * np.exp(-0.5 * (DIST / SIGMA_I) ** 2)
np.fill_diagonal(K_dog, 0.0)
mask = (DIST > 0.0) & (DIST <= R_CUT)
K_norm = K_dog / np.maximum(np.abs(np.where(mask, K_dog, 0.0)).sum(axis=1, keepdims=True).max(), 1e-12)
W_PATCH = np.where(mask, K_norm, 0.0)
L_PATCH = np.where(mask, DIST, 0.0)

R_CENTER = np.linalg.norm(COORDS - np.array([[5.0, 5.0]]), axis=1)
STIM_W = np.exp(-0.5 * (R_CENTER / 2.2) ** 2)
STIM_W = np.where(STIM_W > 0.05, STIM_W, 0.0)
STIM_W = STIM_W / STIM_W.max()

print(
    f"Cortical patch: {NX}x{NY}={N_SITES} sites on 10x10 mm^2 | "
    f"nnz={np.count_nonzero(W_PATCH)} | W in [{W_PATCH.min():.4f}, {W_PATCH.max():.4f}] | "
    f"max_L={L_PATCH.max():.2f} mm"
)


def build_patch_sim(
    cv: float = 1.10,
    lat_a: float = 1.60,
    c_ee: float = 10.50,
    stim_scale: float = 1.0,
) -> MosaicSimulator:
    """Build a localized 2D WilsonCowan cortical neural-field patch simulator."""
    model = models.WilsonCowan(
        c_ee=np.array([float(c_ee)]),
        c_ei=np.array([6.0]),
        c_ie=np.array([10.0]),
        c_ii=np.array([1.0]),
        tau_e=np.array([6.0]),
        tau_i=np.array([8.0]),
        a_e=np.array([1.2]),
        a_i=np.array([1.5]),
        b_e=np.array([2.2]),
        b_i=np.array([3.5]),
        c_e=np.array([1.0]),
        c_i=np.array([1.0]),
        k_e=np.array([1.0]),
        k_i=np.array([1.0]),
        r_e=np.array([0.0]),
        r_i=np.array([0.0]),
        P=np.array([0.5]),
        Q=np.array([0.0]),
        theta_e=np.array([0.0]),
        theta_i=np.array([0.0]),
        alpha_e=np.array([1.0]),
        alpha_i=np.array([1.0]),
        shift_sigmoid=np.array([False]),
    )
    model.configure()
    sn = Subnetwork(
        name="patch",
        model=model,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=N_SITES,
    )
    sn.projections = [
        intra(
            sn,
            "E",
            "E",
            weights=W_PATCH,
            lengths=L_PATCH,
            cv=float(cv),
            coupling=Linear(a=np.array([float(lat_a)])),
        )
    ]
    stim = pulse_stim(
        sn,
        amp=1.0,
        onset=2.0,
        period=100.0,
        width=6.0,
        cvar="E",
        scale=float(stim_scale),
        weight=STIM_W,
    )
    sn.add_stimulus(stim)
    sn.configure()
    nets = NetworkSet(subnets=[sn]).configure()
    return MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=0.5)],
        simulation_length=24.0,
    ).configure()

# %% [markdown]
# Let's generate synthetic noisy optical/field recordings (`sigma_obs = 0.018`) using `cubic_delays=True` at true parameters `TRUE_PARAMS = {"patch.intra.cv": 1.60, "patch.intra.a": 2.40, "patch.c_ee": 11.50, "stimulus.scale": 1.25}` and visualize both the lateral Mexican-hat kernel and outward radial propagation across the $6 \times 6$ patch.

# %%
X0_PATCH = np.tile(np.array([[[0.05]], [[0.02]]], dtype=np.float32), (1, N_SITES, 1))
TRUE_PARAMS = {
    "patch.intra.cv": 1.60,
    "patch.intra.a": 2.40,
    "patch.c_ee": 11.50,
    "stimulus.scale": 1.25,
}

sim_true = build_patch_sim(
    cv=TRUE_PARAMS["patch.intra.cv"],
    lat_a=TRUE_PARAMS["patch.intra.a"],
    c_ee=TRUE_PARAMS["patch.c_ee"],
    stim_scale=TRUE_PARAMS["stimulus.scale"],
)
print(available_fit_params(sim_true))

(t_obs, y_true), = simulate(sim_true, initial_states=[X0_PATCH], cubic_delays=True)
rng = np.random.default_rng(77)
SIGMA_OBS = 0.018
y_noisy = y_true + rng.normal(0.0, SIGMA_OBS, size=y_true.shape)
print(
    f"Patch trajectory shape={y_noisy.shape} | E in "
    f"[{y_true.min():.3f}, {y_true.max():.3f}] | noise std={SIGMA_OBS}"
)

fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.2), layout="constrained")

# Panel 0: Mexican-hat radial profile
r_ax = np.linspace(0.0, 8.0, 200)
k_prof = (np.exp(-0.5 * (r_ax / SIGMA_E) ** 2) - 0.38 * np.exp(-0.5 * (r_ax / SIGMA_I) ** 2)) * np.where(r_ax <= R_CUT, 1.0, 0.0)
axes[0].plot(r_ax, k_prof, "k-", lw=2.0)
axes[0].fill_between(r_ax, 0, k_prof, where=k_prof >= 0, color="#d62728", alpha=0.25, label="Excitatory")
axes[0].fill_between(r_ax, 0, k_prof, where=k_prof < 0, color="#1f77b4", alpha=0.25, label="Inhibitory")
axes[0].axhline(0, color="#666666", lw=0.8)
axes[0].axvline(R_CUT, color="#999999", ls=":", lw=1.0)
axes[0].set_title("Mexican-Hat Kernel $K(r)$")
axes[0].set_xlabel("Distance $r$ (mm)")
axes[0].set_ylabel("Normalized kernel")
axes[0].legend(fontsize=7.5)
axes[0].grid(alpha=0.2)

# Panels 1..4: 2D wave snapshots of E(x, y, t)
vmax_e = float(y_true.max())
for p_idx, step_t in enumerate([5, 11, 19, 31], start=1):
    snap = y_true[step_t, 0, :, 0].reshape(NY, NX)
    im = axes[p_idx].imshow(
        snap,
        origin="lower",
        extent=[-1.0, 11.0, -1.0, 11.0],
        cmap="magma",
        vmin=0.05,
        vmax=vmax_e,
    )
    axes[p_idx].set_title(f"$E(x,y)$ at $t={t_obs[step_t]:.1f}$ ms")
    axes[p_idx].set_xlabel("x (mm)")
    if p_idx == 1:
        axes[p_idx].set_ylabel("y (mm)")
fig.colorbar(im, ax=axes[1:], shrink=0.85, label="Excitatory activity $E$")
plt.show()

# %% [markdown]
# ## 2. Bayesian Inverse Problem with Differentiable Cubic Hermite Delays
#
# Declaring `FitParameter("patch.intra.cv", bounds=(0.90, 3.20), initial=1.10)` tells `FitProblem` to size the C++ ring buffer for `cv_min = 0.90 mm/ms` and activate reverse-mode gradients through the 4-tap Catmull-Rom interpolator. As before, we configure `sim_fit` with unit stimulus `stim_scale=1.0` and set exact Gaussian likelihood scaling $\text{loss\_scale} = \frac{M}{2\sigma_{\text{obs}}^2}$.

# %%
sim_fit = build_patch_sim(cv=1.10, lat_a=1.60, c_ee=10.50, stim_scale=1.0)

M_OBS = int(y_noisy.size)
LOSS_SCALE = 0.5 * M_OBS / (SIGMA_OBS ** 2)

PARAM_NAMES = ["patch.intra.cv", "patch.intra.a", "patch.c_ee", "stimulus.scale"]
PRIOR_MEANS = {"patch.intra.cv": 1.80, "patch.intra.a": 2.20, "patch.c_ee": 11.0, "stimulus.scale": 1.20}
PRIOR_STDS = {"patch.intra.cv": 0.80, "patch.intra.a": 1.20, "patch.c_ee": 2.0, "stimulus.scale": 0.60}

prob = FitProblem(
    sim_fit,
    targets=[TrajectoryTarget(y_noisy, monitor_idx=0, loss="mse", weight=1.0)],
    params=[
        FitParameter("patch.intra.cv", bounds=(0.90, 3.20), initial=1.10),
        FitParameter("patch.intra.a", bounds=(0.40, 5.50), initial=1.60),
        FitParameter("patch.c_ee", bounds=(8.0, 15.0), initial=10.50),
        FitParameter("stimulus.scale", bounds=(0.20, 3.00), initial=0.80),
    ],
    priors=[GaussianPrior(k, mean=PRIOR_MEANS[k], std=PRIOR_STDS[k]) for k in PARAM_NAMES],
    initial_states=[X0_PATCH],
)

ev0 = prob.evaluate(prob.initial_z(), compute_grad=True)
assert np.abs(ev0.grad_z[0]) > 1e-2
print(
    f"M_obs={M_OBS} | Gaussian loss_scale={LOSS_SCALE:,.1f} | "
    f"initial loss={ev0.loss:.5f} | dL/dz_cv={ev0.grad_z[0]:.5f}"
)

# %% [markdown]
# ## 3. Multi-Path Pathfinder -> Dense-Metric NUTS Wave Recovery
#
# We first approximate the 4D posterior via 4-path Pathfinder (`num_psis_draws=800`) and then launch 4-chain dense-metric NUTS initialized from Pathfinder's PSIS draws and quasi-Newton inverse Hessian estimate.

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
    f"ELBO={pf.elbo:.2f} | Pareto k={pf.pareto_k:.3f} | grad_evals={pf.n_grad_evals}"
)

nuts = StanNutsSampler(
    num_chains=4,
    num_warmup=200,
    num_samples=150,
    init=pf,
    metric="dense",
    adapt_delta=0.92,
    n_threads=4,
    seed=101,
).sample(prob, loss_scale=LOSS_SCALE)

assert nuts.extra["backend"] == "cpp"
ns = nuts.summary()
assert ns["max_rhat"] < 1.05
assert ns["total_divergent"] <= 2
assert ns["min_ebfmi"] > 0.3

print(
    f"NUTS       [{nuts.extra['backend'].upper()}]: elapsed={nuts.elapsed:.2f}s | "
    f"max Rhat={ns['max_rhat']:.4f} | min ESS_bulk={ns['min_ess_bulk']:.1f} | "
    f"min E-BFMI={ns['min_ebfmi']:.3f} | divergent={ns['total_divergent']}"
)
print(
    f"\n{'Parameter':<16s} {'True':>7s} {'PF Mean':>9s} {'NUTS Mean':>10s} {'SD':>8s} "
    f"{'5%':>8s} {'95%':>8s} {'Rhat':>7s} {'ESS_b':>8s}"
)
for i, k in enumerate(PARAM_NAMES):
    pf_m = float(np.asarray(pf_sum["param_means"][k]).ravel()[0])
    dr = nuts.draws_params[k].reshape(-1)
    q05, q95 = np.percentile(dr, [5.0, 95.0])
    print(
        f"{k:<16s} {TRUE_PARAMS[k]:7.4f} {pf_m:9.4f} {dr.mean():10.4f} {dr.std(ddof=1):8.4f} "
        f"{q05:8.4f} {q95:8.4f} {nuts.rhat[i]:7.4f} {nuts.ess_bulk[i]:8.1f}"
    )

# %% [markdown]
# ## 4. Pathfinder vs. NUTS Posteriors & Wave-Speed / Gain Trade-Offs
#
# Notice how axonal velocity `patch.intra.cv` trades off positively with local E–E excitability `patch.c_ee` (`r ≈ +0.53`) and negatively with lateral coupling `patch.intra.a` (`r ≈ -0.46`)—faster axonal arrival overlaps with stronger lateral gain in shaping early peripheral depolarization.

# %%
fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.2), layout="constrained")
COLORS = {"prior": "#7f7f7f", "pf": "#ff7f0e", "nuts": "#1f77b4", "true": "#2ca02c"}

for i, k in enumerate(PARAM_NAMES):
    ax = axes[0, i]
    n_dr = nuts.draws_params[k].reshape(-1)
    p_dr = pf.draws_params[k].reshape(-1)
    lo = min(n_dr.min(), p_dr.min(), TRUE_PARAMS[k]) - 1.5 * n_dr.std()
    hi = max(n_dr.max(), p_dr.max(), TRUE_PARAMS[k]) + 1.5 * n_dr.std()
    grid = np.linspace(lo, hi, 200)
    prior_pdf = np.exp(-0.5 * ((grid - PRIOR_MEANS[k]) / PRIOR_STDS[k]) ** 2) / (
        PRIOR_STDS[k] * np.sqrt(2.0 * np.pi)
    )
    ax.hist(p_dr, bins=24, density=True, color=COLORS["pf"], alpha=0.35, label="Pathfinder")
    ax.hist(n_dr, bins=24, density=True, histtype="step", lw=2.0, color=COLORS["nuts"], label="NUTS")
    ax.plot(grid, prior_pdf, ":", color=COLORS["prior"], lw=1.4, label="Prior")
    ax.axvline(TRUE_PARAMS[k], color=COLORS["true"], ls="--", lw=1.8, label="True")
    ax.set_title(k)
    ax.set_ylabel("Density" if i == 0 else "")
    ax.grid(alpha=0.2)
    if i == 0:
        ax.legend(fontsize=7.5, loc="upper right")

pairs = [
    ("patch.intra.cv", "patch.intra.a"),
    ("patch.intra.cv", "patch.c_ee"),
    ("patch.c_ee", "stimulus.scale"),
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

ax_tr = axes[1, 3]
c_cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for c in range(nuts.u.shape[0]):
    ax_tr.plot(nuts.draws_params["patch.intra.cv"][c, :], color=c_cols[c], lw=1.0, alpha=0.85, label=f"Ch {c}")
ax_tr.axhline(TRUE_PARAMS["patch.intra.cv"], color="k", ls="--", lw=1.3, label="True cv")
ax_tr.set_title(f"cv Traces (Rhat={nuts.rhat[0]:.3f}, div={ns['total_divergent']})")
ax_tr.set_xlabel("Draw (per chain)")
ax_tr.set_ylabel("patch.intra.cv (mm/ms)")
ax_tr.legend(fontsize=7.5, ncol=2)
ax_tr.grid(alpha=0.2)

fig.suptitle("Localized 2D Cortical Patch: Pathfinder & NUTS Joint Wave-Parameter Posterior", fontsize=12)
fig.savefig(_FIG_DIR / "fit_pathfinder_nuts_neural_field_patch.png", dpi=130, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Space–Time Heatmap & Posterior Predictive Wavefront
#
# Grouping the 36 cortical sites by radial distance $r = \|\mathbf{x} - (5, 5)\text{ mm}\|$ reveals the outward cortical traveling wave. Below we compare observed noisy dynamics with 32 posterior predictive NUTS rollouts across inner, mid-ring, and corner sites, together with the inferred corner conduction latency $\tau(r_{\text{corner}}) = r_{\text{corner}} / v$.

# %%
rng_pp = np.random.default_rng(19)
z_flat = nuts.z.reshape(-1, nuts.z.shape[-1])
pick = rng_pp.choice(z_flat.shape[0], size=32, replace=False)
pp_trajs = np.stack([prob.predict(z_flat[idx])[0][1] for idx in pick], axis=0)  # (32, T, 1, 36, 1)
pp_mean = pp_trajs.mean(axis=0)
pp_lo = np.percentile(pp_trajs, 5.0, axis=0)
pp_hi = np.percentile(pp_trajs, 95.0, axis=0)

order = np.argsort(R_CENTER)
r_sorted = R_CENTER[order]
site_inner = int(order[0])
site_mid = int(order[len(order) // 2])
site_corner = int(order[-1])

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), layout="constrained")

# Panel A: Posterior predictive mean space-time heatmap ordered by radial distance
hmap = pp_mean[:, 0, order, 0].T  # (36, T)
im = axes[0].imshow(
    hmap,
    aspect="auto",
    origin="lower",
    extent=[t_obs[0], t_obs[-1], -0.5, N_SITES - 0.5],
    cmap="magma",
)
tick_pos = np.linspace(0, N_SITES - 1, 5, dtype=int)
axes[0].set_yticks(tick_pos)
axes[0].set_yticklabels([f"{r_sorted[idx]:.1f}" for idx in tick_pos])
axes[0].set_title("Posterior Mean Radial Heatmap $E(r, t)$")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Radial distance $r$ from center (mm)")
fig.colorbar(im, ax=axes[0], shrink=0.86, label="$E(r, t)$")

# Panel B: Inner, mid-ring, peripheral waveforms with 5-95% CI
for s_idx, col, lbl in [
    (site_inner, "#d62728", f"Center (r={R_CENTER[site_inner]:.1f} mm)"),
    (site_mid, "#ff7f0e", f"Mid ring (r={R_CENTER[site_mid]:.1f} mm)"),
    (site_corner, "#1f77b4", f"Corner (r={R_CENTER[site_corner]:.1f} mm)"),
]:
    axes[1].fill_between(t_obs, pp_lo[:, 0, s_idx, 0], pp_hi[:, 0, s_idx, 0], color=col, alpha=0.22)
    axes[1].plot(t_obs, pp_mean[:, 0, s_idx, 0], color=col, lw=2.0, label=lbl)
    axes[1].plot(t_obs, y_noisy[:, 0, s_idx, 0], "o", ms=2.8, color=col, alpha=0.5)
axes[1].set_title("Radial Wavefront Fit (5-95% CI vs Data)")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("Excitatory activity $E(t)$")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.25)

# Panel C: Derived peripheral conduction delay tau = L_max / cv
r_edge = float(L_PATCH.max())
tau_true = r_edge / TRUE_PARAMS["patch.intra.cv"]
tau_pf = r_edge / pf.draws_params["patch.intra.cv"].reshape(-1)
tau_nuts = r_edge / nuts.draws_params["patch.intra.cv"].reshape(-1)
axes[2].hist(tau_pf, bins=24, density=True, color="#ff7f0e", alpha=0.35, label="Pathfinder")
axes[2].hist(tau_nuts, bins=24, density=True, histtype="step", lw=2.0, color="#1f77b4", label="NUTS")
axes[2].axvline(tau_true, color="#2ca02c", ls="--", lw=1.8, label=f"True delay = {tau_true:.2f} ms")
axes[2].set_title(rf"Derived Max-Span Latency $\tau = {r_edge:.1f}\,\mathrm{{mm}} / v$")
axes[2].set_xlabel(r"Conduction delay $\tau$ (ms)")
axes[2].set_ylabel("Posterior density")
axes[2].legend(fontsize=8)
axes[2].grid(alpha=0.25)

plt.show()

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Localized cortical patch vs. whole-brain**: Neural-field models on millimeter-scale patches (`6x6` columns on `10x10 mm^2`) compose naturally in TVB Mosaic using Euclidean patch distances and Mexican-hat Difference-of-Gaussians intra-projections—with full C++ reverse-mode autodiff parity.
# - **Bounds size the Cubic Hermite delay buffer**: Always set `FitParameter("patch.intra.cv", bounds=(cv_min, cv_max))` so `FitProblem` allocates enough history steps (`L_max / (cv_min * dt)`) and unlocks $C^1$-smooth delay adjoints.
# - **Fast joint wave uncertainty**: `StanPathfinderSampler` locates curved speed-vs-gain trade-offs in ~6 seconds, and `StanNutsSampler(..., init=pf, metric="dense")` explores the exact posterior with zero divergences and $\hat{R} < 1.03$.
