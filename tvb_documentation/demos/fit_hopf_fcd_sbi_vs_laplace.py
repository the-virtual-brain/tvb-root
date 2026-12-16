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
# # Whole-Brain Resting-State Hopf & FCD Inference on HCP-84: Amortized SBI vs. `StanLaplaceSampler`
#
# Resting-state fMRI exhibits two signatures that no single static statistic captures alone: **functional connectivity (FC)** (time-averaged spatial correlations scaffolded by structural wiring) and **functional connectivity dynamics (FCD)** (slow switching between recurrent network states across sliding time windows, peaking near the edge of a Hopf bifurcation; Deco et al., *Sci. Rep.* 2017).
#
# Because resting-state time series are noise-driven stochastic processes, fitting raw BOLD traces point-by-point fails under independent Brownian noise realizations. Two distinct statistical paradigms handle stochastic summary-statistic inference in TVB:
#
# 1. **Likelihood-Free Amortized SBI (`tvb.inference.NPE`)**: Streams C++ stochastic prior-predictive rollouts (`sample_prior_predictive` + `FeaturePipeline`), trains a conditional neural density estimator once (`MAF` / `NSF`) marginalizing over latent noise realizations $\xi(t)$, and evaluates posteriors for new subjects in milliseconds without adjoint gradients.
# 2. **Synthetic-Likelihood Gradient & Curvature (`StanLaplaceSampler`, `StanPathfinderSampler`)**: Calibrates a Gaussian Synthetic Likelihood over smooth differentiable summaries (`fc_summary`, `fc_sc_corr`, Wasserstein-2 `fcd_wasserstein`, `kuramoto_sync`, `var`) under **Common Random Numbers (CRN)**, uses exact reverse-mode trajectory adjoints + L-BFGS to find the conditional mode $u_{\mathrm{MAP}}$, and extracts local curvature $-\nabla^2_u \log \tilde{p}(u_{\mathrm{MAP}})$ and PSIS marginal evidence diagnostics.
#
# **What this notebook teaches**
#
# 1. **HCP-84 Connectome & Graph-Laplacian Diffusive Equivalence**: Load an 84-region Human Connectome Project Desikan-Killiany structural dataset (`data/hcp_84_connectome.npz`, derived from Hashemi et al.) and prove numerically why zero-delay `Difference` coupling equals `Linear` coupling on the negative structural graph Laplacian $L = W - \mathrm{diag}(\sum_j W_{ij})$ while running ~4× faster in C++ reverse-mode adjoints.
# 2. **Hopf Bifurcation Regimes & FCD Signatures**: Contrast subcritical damped, critical metastable, and supercritical synchronized dynamics via FC/FCD heatmaps and off-diagonal FCD histograms.
# 3. **Why Summary Smoothness Differs for SBI vs. Laplace**: Compare discrete FCD quantiles (`fcd_summary`) used by SBI with smooth empirical Wasserstein-2 FCD (`fcd_wasserstein`) required by L-BFGS and finite-difference Hessians.
# 4. **1D & 2D Quantitative Comparison**: Ablate FC-only vs. FC + FCD + Variance in 1D ($G$) and joint 2D $(G, a)$ inference on an **unseen empirical noise seed**, inspect posterior predictive FC/FCD $W_1$ and KS metrics, and benchmark amortized millisecond inference across 5 individual HCP connectomes.

# %%
import pathlib
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.stats import chi2, gaussian_kde, ks_2samp, wasserstein_distance

from tvb.datatypes.connectivity import Connectivity
from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    NPE,
    ProductPrior,
    infer_posterior,
    sample_prior_predictive,
)
from tvb.simulator import integrators, models, monitors, mosaic, noise
from tvb.simulator.fit import (
    FeatureTarget,
    FitProblem,
    StanLaplaceSampler,
    StanPathfinderSampler,
    fit_params_from_prior,
    simulate,
)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)

_BASE_DIR = (
    pathlib.Path(__file__).resolve().parent
    if "__file__" in globals()
    else (
        pathlib.Path("tvb_documentation/demos")
        if pathlib.Path("tvb_documentation/demos/data/hcp_84_connectome.npz").exists()
        else pathlib.Path(".")
    )
)
_DATA_PATH = _BASE_DIR / "data" / "hcp_84_connectome.npz"
_FIG_DIR = _BASE_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. HCP-84 Connectome & Exact Graph-Laplacian Coupling Identity
#
# Each region $i \in \{1,\dots,84\}$ evolves under the normal form of a supercritical Hopf bifurcation in Cartesian coordinates:
# $$\frac{dx_i}{dt} = \bigl(a - x_i^2 - y_i^2\bigr)x_i - \omega_i y_i + G \sum_{j=1}^{N} W_{ij}(x_j - x_i) + \sqrt{2D}\,\xi_{x,i}(t),$$
# $$\frac{dy_i}{dt} = \bigl(a - x_i^2 - y_i^2\bigr)y_i + \omega_i x_i + G \sum_{j=1}^{N} W_{ij}(y_j - y_i) + \sqrt{2D}\,\xi_{y,i}(t),$$
# with regional intrinsic frequencies $f_i = \omega_i / (2\pi) \sim \mathcal{U}(0.04, 0.07)\text{ Hz}$, resting-state HCP TR $= 0.72\text{ s}$ (`TemporalAverage(period=0.72)` over a $240\text{ s}$ scan with `dt = 0.24 s`, discarding the initial `24.0 s` transient to retain `300` clean BOLD TRs), and diffusion constant $D = \text{nsig} = 8\times 10^{-4}$ (noise amplitude $\sigma = \sqrt{2D} = 0.04$).
#
# We normalize the cohort-average structural matrix $W$ by its maximum node degree ($\max_i \sum_j W_{ij} = 1$) so the structural Laplacian eigenvalues stay $\mathcal{O}(1)$. Without axonal conduction delays, **diffusive pairwise coupling** scales cleanly into a linear matrix-vector product against the negative graph Laplacian $L = W - \mathrm{diag}\bigl(\sum_j W_{ij}\bigr)$:
# $$\sum_{j=1}^{N} W_{ij}(x_j - x_i) = \sum_{j=1}^{N} L_{ij} x_j.$$
# Verifying this identity explicitly checks exact numerical parity (`float32`) while switching TVB's C++ adjoint engine onto its fast linear sparse-matrix path.

# %%
hcp_data = np.load(_DATA_PATH)
W_RAW = np.asarray(hcp_data["weights_avg"], dtype=np.float64)
SUBJECT_WEIGHTS_RAW = np.asarray(hcp_data["subject_weights"], dtype=np.float64)
N_COHORT = int(hcp_data["n_cohort_subjects"])


def normalize_sc_degree(weights: np.ndarray) -> np.ndarray:
    '''Symmetrize and normalize SC weights so max nodal in-degree equals 1.0.'''
    w = 0.5 * (weights + weights.T)
    np.fill_diagonal(w, 0.0)
    max_deg = max(float(w.sum(axis=1).max()), 1e-12)
    return w / max_deg


def sc_to_laplacian(weights: np.ndarray) -> np.ndarray:
    '''Return negative graph Laplacian L = W - diag(sum_j W_ij) for diffusive coupling.'''
    return weights - np.diag(weights.sum(axis=1))


W_NORM = normalize_sc_degree(W_RAW)
L_DIFF = sc_to_laplacian(W_NORM)
N_NODES = W_NORM.shape[0]
SC_TRIL = W_NORM[np.tril_indices(N_NODES, -1)]

DT = 0.24
TR = 0.72
SIM_LEN = 240.0
BURN_IN_S = 24.0
N_STEPS = int(round(SIM_LEN / DT))
BURN_STEPS = int(round(BURN_IN_S / DT))
NSIG = 8e-4
X0 = np.zeros((2, N_NODES, 1), dtype=np.float32)

rng_freq = np.random.default_rng(42)
OMEGA_VEC = 2.0 * np.pi * rng_freq.uniform(0.04, 0.07, size=N_NODES)
LABELS = np.array([f"ROI_{i:02d}" for i in range(N_NODES)])
CENTRES = np.zeros((N_NODES, 3), dtype=np.float64)

CONN_DIFF = Connectivity(
    number_of_regions=N_NODES,
    weights=W_NORM,
    tract_lengths=np.zeros_like(W_NORM),
    region_labels=LABELS,
    centres=CENTRES,
)
CONN_DIFF.configure()

CONN_LAP = Connectivity(
    number_of_regions=N_NODES,
    weights=L_DIFF,
    tract_lengths=np.zeros_like(L_DIFF),
    region_labels=LABELS,
    centres=CENTRES,
)
CONN_LAP.configure()


def build_hopf_network(
    G: float = 1.6,
    a: float = -0.02,
    *,
    conn: Connectivity = CONN_LAP,
    diffusive: bool = False,
    noise_seed: int = 42,
):
    '''Build an 84-region SupHopf Mosaic NetworkSet.'''
    model = models.SupHopf(a=np.full(N_NODES, float(a)), omega=OMEGA_VEC.copy())
    model.configure()
    sn = mosaic.Subnetwork(
        name="ctx",
        model=model,
        nnodes=N_NODES,
        node_indices=np.arange(N_NODES),
        scheme=integrators.HeunStochastic(
            dt=DT,
            noise=noise.Additive(
                nsig=np.array([NSIG, NSIG]), noise_seed=noise_seed
            ),
        ),
    )
    cfun = (
        mosaic.coupling.Difference(a=np.array([float(G)]))
        if diffusive
        else mosaic.coupling.Linear(a=np.array([float(G)]))
    )
    return mosaic.NetworkSet.from_connectivity(
        conn, [sn], intra_coupling=cfun, conduction_speed=1e6
    )


# Verify algebraic & float32 runtime equivalence: Difference(W) == Linear(W - diag(deg))
t_eq0 = time.perf_counter()
_, y_diff_chk = simulate(
    build_hopf_network(1.6, -0.02, conn=CONN_DIFF, diffusive=True),
    monitors=[monitors.TemporalAverage(period=TR)],
    n_steps=N_STEPS,
    burn_in_steps=BURN_STEPS,
    initial_states=[X0],
    seed=42,
)[0]
dt_diff = time.perf_counter() - t_eq0

t_eq1 = time.perf_counter()
_, y_lap_chk = simulate(
    build_hopf_network(1.6, -0.02, conn=CONN_LAP, diffusive=False),
    monitors=[monitors.TemporalAverage(period=TR)],
    n_steps=N_STEPS,
    burn_in_steps=BURN_STEPS,
    initial_states=[X0],
    seed=42,
)[0]
dt_lap = time.perf_counter() - t_eq1

max_id_err = float(np.max(np.abs(y_diff_chk - y_lap_chk)))
print(
    f"HCP-{N_NODES} connectome loaded ({N_COHORT} cohort subjects, "
    f"{np.count_nonzero(W_NORM)} edges, TR={TR} s, {y_lap_chk.shape[0]} post-burn TRs)"
)
print(
    f"Graph-Laplacian identity check: max |y_Diff - y_Lap| = {max_id_err:.2e} "
    f"(forward: Diff {dt_diff*1000:.1f} ms vs Lap {dt_lap*1000:.1f} ms)"
)

# %% [markdown]
# ## 2. Hopf Bifurcation Regimes & Why Dynamic FC (FCD) Complements Static FC
#
# Fixing global coupling at $G = 1.60$ and sweeping local bifurcation drive $a \in \{-0.25, -0.02, +0.15\}$ illustrates three qualitative regimes:
# - **Subcritical damped ($a = -0.25$)**: Noise drives weak asynchronous fluctuations around a stable focus; static FC stays low and sliding-window FC vectors show no structured temporal recurrence.
# - **Critical resting-state regime ($a = -0.02$)**: Proximity to the supercritical Hopf boundary yields realistic, heterogeneous structural-functional correlations and rich sliding-window FCD structure (`win_len = 24` TRs $\approx 17.3\text{ s}$, `win_step = 4` TRs).
# - **Supercritical hypersynchronized ($a = +0.15$)**: Sustained regional limit cycles lock across the network, inflating BOLD variance (`~20×`), saturating static FC near `1.0`, and turning FCD into a globally correlated block.
#
# Notice that computing FCD strictly across **non-overlapping window pairs** (`|t_i - t_j| >= win_len`) avoids mechanical correlation inflation along the main diagonal.

# %%
FCD_WIN_TR = 24
FCD_STEP_TR = 4


def compute_fc_and_fcd(
    y_4d: np.ndarray, *, win_len: int = FCD_WIN_TR, win_step: int = FCD_STEP_TR
):
    '''Return (FC_matrix, FC_upper_tril, FCD_matrix, strictly_non_overlapping_FCD_vals).'''
    ts = np.asarray(y_4d[:, 0, :, 0], dtype=np.float64)
    fc_mat = np.corrcoef(ts.T)
    iu_node = np.triu_indices(ts.shape[1], 1)
    win_vecs = np.array(
        [
            np.corrcoef(ts[k : k + win_len].T)[iu_node]
            for k in range(0, ts.shape[0] - win_len + 1, win_step)
        ]
    )
    fcd_mat = np.corrcoef(win_vecs)
    iu_win = np.triu_indices(fcd_mat.shape[0], 1)
    non_ov = (iu_win[1] - iu_win[0]) * win_step >= win_len
    return fc_mat, fc_mat[iu_node], fcd_mat, fcd_mat[iu_win[0][non_ov], iu_win[1][non_ov]], ts


REGIME_SPECS = [
    (-0.25, "Subcritical ($a = -0.25$)", "#64748b"),
    (-0.02, "Critical ($a = -0.02$)", "#0f766e"),
    (0.15, "Supercritical ($a = +0.15$)", "#b91c1c"),
]
regime_outputs = {}
for a_reg, r_label, r_col in REGIME_SPECS:
    _, y_r = simulate(
        build_hopf_network(1.6, a_reg),
        monitors=[monitors.TemporalAverage(period=TR)],
        n_steps=N_STEPS,
        burn_in_steps=BURN_STEPS,
        initial_states=[X0],
        seed=9999,
    )[0]
    fc_r, fc_tri_r, fcd_r, fcd_off_r, ts_r = compute_fc_and_fcd(y_r)
    regime_outputs[a_reg] = (fc_r, fc_tri_r, fcd_r, fcd_off_r, ts_r)
    print(
        f"{r_label.replace('$', ''):26s} | var={ts_r.var():.5f} | FC={fc_tri_r.mean():.3f}±{fc_tri_r.std():.3f} "
        f"| FCD_off={fcd_off_r.mean():.3f}±{fcd_off_r.std():.3f}"
    )

fig_reg, axes_reg = plt.subplots(2, 3, figsize=(13.8, 8.2), constrained_layout=True)

# (0, 0): HCP-84 normalized SC matrix (log10)
im_sc = axes_reg[0, 0].imshow(
    np.log10(W_NORM + 1e-4), cmap="viridis", aspect="equal", origin="upper"
)
axes_reg[0, 0].set_title(r"HCP-84 SC $\log_{10}(W_{\mathrm{norm}} + 10^{-4})$", fontsize=10.5)
axes_reg[0, 0].set_xlabel("Region j")
axes_reg[0, 0].set_ylabel("Region i")
fig_reg.colorbar(im_sc, ax=axes_reg[0, 0], fraction=0.046, pad=0.04)

# (0, 1): Critical BOLD space-time heatmap
_, _, _, _, ts_crit = regime_outputs[-0.02]
vmax_ts = float(np.percentile(np.abs(ts_crit), 99))
im_ts = axes_reg[0, 1].imshow(
    ts_crit.T,
    aspect="auto",
    origin="lower",
    cmap="RdBu_r",
    vmin=-vmax_ts,
    vmax=vmax_ts,
    extent=[BURN_IN_S, SIM_LEN, 0, N_NODES - 1],
)
axes_reg[0, 1].set_title(r"Critical BOLD Space–Time Heatmap ($a = -0.02$)", fontsize=10.5)
axes_reg[0, 1].set_xlabel("Time (s)")
axes_reg[0, 1].set_ylabel("Region index")
fig_reg.colorbar(im_ts, ax=axes_reg[0, 1], fraction=0.046, pad=0.04, label=r"$x_i(t)$")

# (0, 2): Off-diagonal FCD histograms across bifurcation regimes
bins_fcd = np.linspace(-0.15, 0.95, 36)
for a_reg, r_label, r_col in REGIME_SPECS:
    _, _, _, fcd_off_r, _ = regime_outputs[a_reg]
    axes_reg[0, 2].hist(
        fcd_off_r,
        bins=bins_fcd,
        density=True,
        histtype="stepfilled",
        alpha=0.28,
        color=r_col,
    )
    axes_reg[0, 2].hist(
        fcd_off_r,
        bins=bins_fcd,
        density=True,
        histtype="step",
        lw=2.0,
        color=r_col,
        label=r_label,
    )
axes_reg[0, 2].set_title("Off-Diagonal FCD Distribution by Regime")
axes_reg[0, 2].set_xlabel("Non-overlapping window FC correlation")
axes_reg[0, 2].set_ylabel("Density")
axes_reg[0, 2].legend(fontsize=8, frameon=False, loc="upper right")
axes_reg[0, 2].grid(alpha=0.25)

# (1, 0..2): Full sliding-window FCD heatmaps on a shared [0, 0.95] color scale
im_last = None
t_win_max = (ts_crit.shape[0] - FCD_WIN_TR) * TR
for col_idx, (a_reg, r_label, _) in enumerate(REGIME_SPECS):
    _, _, fcd_m, _, _ = regime_outputs[a_reg]
    im_last = axes_reg[1, col_idx].imshow(
        fcd_m,
        cmap="turbo",
        vmin=0.0,
        vmax=0.95,
        origin="lower",
        extent=[0.0, t_win_max, 0.0, t_win_max],
    )
    axes_reg[1, col_idx].set_title(f"FCD Matrix: {r_label}")
    axes_reg[1, col_idx].set_xlabel("Window time (s)")
    if col_idx == 0:
        axes_reg[1, col_idx].set_ylabel("Window time (s)")
fig_reg.colorbar(
    im_last,
    ax=axes_reg[1, :],
    fraction=0.022,
    pad=0.02,
    label="Windowed FC correlation",
)
fig_reg.suptitle(
    r"Hopf Bifurcation Regimes on HCP-84 ($G = 1.60$, $W_{\mathrm{norm}}$ Graph Laplacian)",
    fontsize=12.5,
    fontweight="bold",
)
fig_reg.savefig(_FIG_DIR / "fit_hopf_fcd_regimes.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Bridging SBI and Laplace: Summary Statistics & Bayesian Synthetic Likelihood
#
# We synthesize an **unseen empirical resting-state scan** at ground truth $(G^*, a^*) = (1.60, -0.02)$ using noise seed `2024`, which is never shared with either inference algorithm:
# - **Amortized SBI (`FeaturePipeline`)** extracts **14 global summary features** from prior-predictive C++ simulations (`fc_summary` [5], `fc_sc_corr` [1], `fcd_summary` [5], `kuramoto_sync` [2], and spatial-mean BOLD variance `mean(var)` [1]) across independent Monte Carlo noise realizations. Using compact global summaries keeps the neural spline flow lightweight and informative.
# - **`StanLaplaceSampler` (`FitProblem`)** cannot differentiate through discrete quantile order statistics in `fcd_summary` cleanly when simulated features differ from $s_{\mathrm{obs}}$. Instead, it substitutes the **smooth sorted empirical Wasserstein-2 FCD target (`fcd_wasserstein`)** alongside `fc_summary`, `fc_sc_corr`, `kuramoto_sync`, and `var`, calibrated to a **Bayesian Synthetic Likelihood** via empirical Monte Carlo feature variances $\hat{\sigma}_k^2$ across `20` stochastic realizations (`crn_seed = 42`):
#   $$\log \tilde{p}(\theta \mid s_{\mathrm{obs}}) = -\frac{1}{2}\sum_{k} \frac{\bigl(s_k(\theta; \xi_{\mathrm{CRN}}) - s_{\mathrm{obs}, k}\bigr)^2}{\hat{\sigma}_k^2} + \log p(\theta).$$
#   Because `FeatureTarget(..., loss="mse")` averages over element count $K$, passing `weight = 0.5 / var` (or per-element `options={"weights": K * 0.5 / sd**2}`) puts all features on a commensurate natural-log-likelihood scale (`loss_scale = 1.0`). Notice the key conceptual trade-off: SBI marginalizes uncertainty over the unknown Brownian realization $\xi(t)$, whereas single-seed CRN Laplace conditions on $\xi_{42}(t)$.

# %%
G_TRUE = 1.60
A_TRUE = -0.02
OBS_SEED = 2024
CRN_SEED = 42

net_true = build_hopf_network(G_TRUE, A_TRUE)
t_obs, y_obs = simulate(
    net_true,
    monitors=[monitors.TemporalAverage(period=TR)],
    n_steps=N_STEPS,
    burn_in_steps=BURN_STEPS,
    initial_states=[X0],
    seed=OBS_SEED,
)[0]

FCD_OPTS = {"window_len": FCD_WIN_TR, "window_step": FCD_STEP_TR, "p_order": 2}
fp_pipe = FeaturePipeline(
    ["fc_summary", "fc_sc_corr", "fcd_summary", "kuramoto_sync", "var"],
    voi_indices=[0],
    burn_in_ms=BURN_IN_S,
    sc_tril=SC_TRIL,
    fcd_win_samples=FCD_WIN_TR,
    fcd_step_samples=FCD_STEP_TR,
)


def to_compact14(raw_features: np.ndarray) -> np.ndarray:
    '''Compress 97 pipeline outputs (13 global + 84 nodal var) into a compact 14D vector.'''
    f2 = np.atleast_2d(raw_features)
    return np.column_stack([f2[:, :13], np.mean(f2[:, 13:], axis=1, keepdims=True)])


x_obs_14 = to_compact14(fp_pipe.transform((t_obs, y_obs)))[0]

# Calibrate diagonal Synthetic Likelihood scales from 20 independent stochastic runs
fc_s_tgt = FeatureTarget("fc_summary", np.zeros(5), voi=0)
fc_sc_tgt = FeatureTarget("fc_sc_corr", np.zeros(1), voi=0, options={"sc_tril": SC_TRIL})
fcd_w_tgt = FeatureTarget("fcd_wasserstein", np.zeros(1), voi=0, options=FCD_OPTS)
kur_tgt = FeatureTarget("kuramoto_sync", np.zeros(2), voi=0)
var_tgt = FeatureTarget("var", np.zeros(N_NODES), voi=0)

rep_fc_s, rep_fc_sc, rep_fcd_w, rep_kur, rep_var = [], [], [], [], []
for idx_rep in range(20):
    _, yr = simulate(
        net_true,
        monitors=[monitors.TemporalAverage(period=TR)],
        n_steps=N_STEPS,
        burn_in_steps=BURN_STEPS,
        initial_states=[X0],
        seed=1000 + idx_rep,
    )[0]
    rep_fc_s.append(fc_s_tgt.extract(yr))
    rep_fc_sc.append(fc_sc_tgt.extract(yr))
    rep_fcd_w.append(fcd_w_tgt.extract(yr))
    rep_kur.append(kur_tgt.extract(yr))
    rep_var.append(var_tgt.extract(yr))

sd_fc_s = np.maximum(np.std(rep_fc_s, axis=0, ddof=1), 5e-3)
sd_fc_sc = float(max(np.std(rep_fc_sc, ddof=1), 1e-2))
var_fcd_w2 = float(
    max(
        np.mean(
            [np.mean((rep_fcd_w[i] - rep_fcd_w[(i + 1) % 20]) ** 2) / 2.0 for i in range(20)]
        ),
        2e-4,
    )
)
sd_kur = np.maximum(np.std(rep_kur, axis=0, ddof=1), 5e-3)
sd_var_mean = float(max(np.std(np.mean(rep_var, axis=1), ddof=1), 3e-4))

# Target weights map MSE directly to -log Synthetic Likelihood (1/2 * sum z_k^2)
sl_targets = [
    FeatureTarget(
        "fc_summary",
        fc_s_tgt.extract(y_obs),
        voi=0,
        loss="mse",
        options={"weights": 5.0 * 0.5 / (sd_fc_s ** 2)},
    ),
    FeatureTarget(
        "fc_sc_corr",
        fc_sc_tgt.extract(y_obs),
        voi=0,
        loss="mse",
        weight=0.5 / (sd_fc_sc ** 2),
        options={"sc_tril": SC_TRIL},
    ),
    FeatureTarget(
        "fcd_wasserstein",
        fcd_w_tgt.extract(y_obs),
        voi=0,
        loss="mse",
        weight=0.5 / var_fcd_w2,
        options=FCD_OPTS,
    ),
    FeatureTarget(
        "kuramoto_sync",
        kur_tgt.extract(y_obs),
        voi=0,
        loss="mse",
        options={"weights": 2.0 * 0.5 / (sd_kur ** 2)},
    ),
    FeatureTarget(
        "var",
        var_tgt.extract(y_obs),
        voi=0,
        loss="mse",
        weight=0.5 / (sd_var_mean ** 2),
    ),
]

fc_obs_mat, fc_obs_tril, fcd_obs_mat, fcd_obs_off, _ = compute_fc_and_fcd(y_obs)
print(
    f"Unseen scan (seed={OBS_SEED}): FC mean={fc_obs_tril.mean():.3f}±{fc_obs_tril.std():.3f}, "
    f"FC-SC r={x_obs_14[5]:.3f}, FCD_off={fcd_obs_off.mean():.3f}±{fcd_obs_off.std():.3f}, "
    f"mean(var)={x_obs_14[13]:.5f}"
)

# %% [markdown]
# ## 4. Part (a): 1D Global Coupling ($G$) Inference & FCD Feature Ablation
#
# We first fix $a = -0.02$ and infer global coupling $G \in [0.20, 3.20]$ (mirroring Hashemi et al.'s `InferG_FCFCD` task):
# - **`SBI (FC-only)` vs. `SBI (FC + FCD + Var)`**: Both train on the exact same `600`-simulation prior-predictive bank with `NPE("MAF")`, comparing static FC summaries (`6D`) against the full `14D` spatiotemporal set.
# - **`StanLaplaceSampler`**: Uses `SigmoidBox(0.20, 3.20)` to convert `G` into unconstrained coordinates $u \in \mathbb{R}$, optimizes $\log \tilde{p}(u \mid s_{\mathrm{obs}})$ from a deliberate tail start ($u_0 = -2.0$, $G_0 \approx 0.56$) with `save_trajectory=True`, and computes the 1D Laplacian curvature $\frac{d^2}{du^2}\log \tilde{p}(u_{\mathrm{MAP}})$ via central finite differences.

# %%
prior_1d = BoxUniform([0.20], [3.20], names=["ctx.intra.a"])

t_s1 = time.perf_counter()
bank_1d = sample_prior_predictive(
    build_hopf_network(1.0, A_TRUE),
    prior_1d,
    feature_pipeline=fp_pipe,
    n_sims=600,
    seed=10,
    noise_seed=500,
    simulation_length=SIM_LEN,
    monitors=[monitors.TemporalAverage(period=TR)],
    backend="cpp",
)
X1_14 = to_compact14(bank_1d.features)
npe_1d_fc = NPE("MAF").fit(
    prior_1d, bank_1d.theta, X1_14[:, :6], n_epochs=80, batch_size=64, lr=2e-3, seed=1
)
npe_1d_full = NPE("MAF").fit(
    prior_1d, bank_1d.theta, X1_14, n_epochs=80, batch_size=64, lr=2e-3, seed=1
)
s1_fc = prior_1d.apply_transform_batch(
    npe_1d_fc.sample(x_obs_14[:6], n_samples=1500, seed=1)
)[:, 0]
s1_full = prior_1d.apply_transform_batch(
    npe_1d_full.sample(x_obs_14, n_samples=1500, seed=1)
)[:, 0]
time_1d_sbi = time.perf_counter() - t_s1

fp_1d, pr_1d = fit_params_from_prior(prior_1d, weight=1.0)
prob_1d = FitProblem(
    build_hopf_network(0.56, A_TRUE),
    targets=sl_targets,
    params=fp_1d,
    priors=pr_1d,
    monitors=[monitors.TemporalAverage(period=TR)],
    n_steps=N_STEPS,
    burn_in_steps=BURN_STEPS,
    initial_states=[X0],
    seed=CRN_SEED,
)

t_l1 = time.perf_counter()
lap_1d = StanLaplaceSampler(
    num_draws=400,
    psis_resample=False,
    save_trajectory=True,
    n_threads=8,
    seed=11,
    tol_grad=1e-2,
    tol_rel_grad=1e3,
    max_lbfgs_iters=25,
).sample(prob_1d, z0=np.array([-2.0]))
time_1d_lap = time.perf_counter() - t_l1
sum_1d = lap_1d.summary()

# Evaluate exact 1D synthetic log-posterior profile along unconstrained u (including SigmoidBox Jacobian)
bij_1d = prob_1d.layout.slots[0].bijector


def eval_unconstrained_lp_1d(u_val: float) -> float:
    u_vec = np.array([float(u_val)], dtype=np.float64)
    ev = prob_1d.evaluate(u_vec, compute_grad=False)
    _, dth_du = bij_1d.forward_and_jac(u_vec)
    return (
        -float(ev.data_loss)
        - float(ev.prior_loss)
        + float(np.log(np.abs(dth_du[0])))
    )


u_grid_1d = np.linspace(-2.4, 2.2, 41)
lp_grid_1d = np.array(
    [eval_unconstrained_lp_1d(uk) for uk in u_grid_1d], dtype=np.float64
)
u_map_1d = float(lap_1d.u_mode[0])
H_u_1d = float(lap_1d.hessian_u[0, 0])
quad_1d = float(lap_1d.lp_mode) + 0.5 * H_u_1d * (u_grid_1d - u_map_1d) ** 2

print(
    f"1D SBI ({time_1d_sbi:.2f}s, 600 sims): "
    f"FC-only={s1_fc.mean():.3f}±{s1_fc.std():.3f} | "
    f"FC+FCD+Var={s1_full.mean():.3f}±{s1_full.std():.3f} (true {G_TRUE:.2f})"
)
print(
    f"1D Laplace ({time_1d_lap:.2f}s): mode={lap_1d.mode['ctx.intra.a'][0]:.3f} | "
    f"mean={sum_1d['param_means']['ctx.intra.a'][0]:.3f}±{sum_1d['param_stds']['ctx.intra.a'][0]:.3f} | "
    f"H_u={H_u_1d:.2f} | pareto_k={lap_1d.pareto_k:.3f} | iters={lap_1d.lbfgs_iters}"
)

fig_1d, (ax1_l, ax1_r) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

# Left: Unconstrained log p(u | y), L-BFGS trajectory, and Laplace osculating quadratic
ax1_l.plot(u_grid_1d, lp_grid_1d, color="#0f172a", lw=2.3, label=r"Synthetic $\log \tilde{p}(u \mid s_{\mathrm{obs}})$")
ax1_l.plot(u_grid_1d, quad_1d, "--", color="#dc2626", lw=2.0, label=rf"Laplace quadratic ($H_u={H_u_1d:.1f}$)")
ax1_l.plot(
    lap_1d.trajectory_u[:, 0],
    lap_1d.trajectory_lp,
    "o-",
    color="#b91c1c",
    ms=5.5,
    lw=1.5,
    label="L-BFGS trajectory",
)
ax1_l.axvline(u_map_1d, color="#dc2626", ls=":", lw=1.2)
ax1_l.set_ylim(min(float(lp_grid_1d.min()), -120.0), float(lp_grid_1d.max()) + 12.0)
ax1_l.set_title("1D Synthetic Log-Posterior & Mode-Centered Quadratic")
ax1_l.set_xlabel(r"Unconstrained $u = \mathrm{logit}\left((G - 0.2) / 3.0\right)$")
ax1_l.set_ylabel(r"Unnormalized $\log \tilde{p}(u \mid s_{\mathrm{obs}})$")
ax1_l.legend(fontsize=8.5, frameon=False, loc="lower center")
ax1_l.grid(alpha=0.25)

# Right: Physical posterior p(G | s_obs) comparison
lap_1d_g = lap_1d.draws_params["ctx.intra.a"][:, 0]
g1_lo = max(0.20, min(0.4, float(np.quantile(s1_fc, 0.005)), float(np.quantile(s1_full, 0.005))) - 0.1)
g1_hi = min(3.20, max(2.8, float(np.quantile(s1_fc, 0.995)), float(np.quantile(s1_full, 0.995))) + 0.1)
g_grid = np.linspace(g1_lo, g1_hi, 300)
kde_1_fc = gaussian_kde(s1_fc)(g_grid)
kde_1_full = gaussian_kde(s1_full)(g_grid)
kde_1_lap = gaussian_kde(lap_1d_g, weights=lap_1d.psis_weights)(g_grid)

ax1_r.plot(g_grid, kde_1_fc, ":", color="#6366f1", lw=2.2, label=f"SBI FC-only ({s1_fc.mean():.2f}±{s1_fc.std():.2f})")
ax1_r.plot(g_grid, kde_1_full, "-", color="#0284c7", lw=2.3, label=f"SBI FC+FCD+Var ({s1_full.mean():.2f}±{s1_full.std():.2f})")
ax1_r.fill_between(g_grid, 0.0, kde_1_full, color="#0284c7", alpha=0.14)
ax1_r.plot(
    g_grid,
    kde_1_lap,
    "--",
    color="#dc2626",
    lw=2.3,
    label=f"StanLaplaceSampler ({sum_1d['param_means']['ctx.intra.a'][0]:.2f}±{sum_1d['param_stds']['ctx.intra.a'][0]:.2f})",
)
ax1_r.axvline(G_TRUE, color="#15803d", lw=2.1, ls="-.", label=f"Ground Truth (G = {G_TRUE:.2f})")
ax1_r.set_title(r"1D Global Coupling Posterior $p(G \mid s_{\mathrm{obs}})$")
ax1_r.set_xlabel(r"Global diffusive coupling $G$")
ax1_r.set_ylabel("Posterior density")
ax1_r.set_ylim(0.0, float(max(kde_1_fc.max(), kde_1_full.max(), kde_1_lap.max())) * 1.18)
ax1_r.legend(fontsize=8.2, frameon=False, loc="upper left")
ax1_r.grid(alpha=0.25)

fig_1d.suptitle(
    r"Part (a): 1D Hopf Coupling ($G$) Recovery on Unseen Noise Scan (Seed 2024)",
    fontsize=12.5,
    fontweight="bold",
)
fig_1d.savefig(_FIG_DIR / "fit_hopf_fcd_1d_coupling.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Part (b): Joint 2D $(G, a)$ Inference — Ridge Breaking, Predictive FCD & Amortization
#
# Next we jointly infer **both** global coupling $G \in [0.20, 3.20]$ (`ctx.intra.a`) and local Hopf bifurcation excitability $a \in [-0.30, 0.15]$ (`ctx.a`) under matching `ProductPrior` and `fit_params_from_prior` specifications:
# 1. **`SBI (FC-only)` vs. `SBI (FC + FCD + Var)`**: `1,200` prior-predictive C++ trajectories (`sample_prior_predictive`) train `NPE("NSF")`. Static FC alone shows an inverse correlation ridge ($\rho(G, a) < 0$), whereas adding FCD + synchrony + variance contracts $G$'s uncertainty sharply.
# 2. **`StanLaplaceSampler` vs. `StanPathfinderSampler`**: Both run on the calibrated Synthetic-Likelihood `FitProblem` (`crn_seed = 42`), reporting posterior weighted means/SDs, PSIS Pareto $\hat{k}$, and Laplace marginal log-evidence (`log_evidence`).
# 3. **Out-of-Seed Posterior Predictive Verification**: Simulate forward on a **fresh held-out seed (`7777`)** at the SBI posterior mean and Laplace MAP, and score Static FC Pearson-$r$/RMSE alongside `scipy.stats.wasserstein_distance` and `ks_2samp` on non-overlapping FCD values.
# 4. **Millisecond Multi-Subject HCP Generalization**: Condition the trained group-SC `NPE` estimator on **5 distinct individual HCP connectomes** from `data/hcp_84_connectome.npz` to illustrate amortized zero-simulation evaluation.

# %%
prior_2d = ProductPrior(
    [
        BoxUniform([0.20], [3.20], names=["ctx.intra.a"]),
        BoxUniform([-0.30], [0.15], names=["ctx.a"]),
    ]
)

t_s2 = time.perf_counter()
bank_2d = sample_prior_predictive(
    build_hopf_network(1.0, -0.05),
    prior_2d,
    feature_pipeline=fp_pipe,
    n_sims=1200,
    seed=20,
    noise_seed=600,
    simulation_length=SIM_LEN,
    monitors=[monitors.TemporalAverage(period=TR)],
    backend="cpp",
)
X2_14 = to_compact14(bank_2d.features)
npe_2d_fc = NPE("NSF").fit(
    prior_2d, bank_2d.theta, X2_14[:, :6], n_epochs=90, batch_size=64, lr=2e-3, seed=2
)
npe_2d_full = NPE("NSF").fit(
    prior_2d, bank_2d.theta, X2_14, n_epochs=90, batch_size=64, lr=2e-3, seed=2
)
time_2d_sbi_train = time.perf_counter() - t_s2

t_q2 = time.perf_counter()
s2_fc = prior_2d.apply_transform_batch(
    npe_2d_fc.sample(x_obs_14[:6], n_samples=1500, seed=2)
)
s2_full = prior_2d.apply_transform_batch(
    npe_2d_full.sample(x_obs_14, n_samples=1500, seed=2)
)
time_2d_sbi_query = time.perf_counter() - t_q2

fp_2d, pr_2d = fit_params_from_prior(prior_2d, weight=1.0)
prob_2d = FitProblem(
    build_hopf_network(1.2, -0.05),
    targets=sl_targets,
    params=fp_2d,
    priors=pr_2d,
    monitors=[monitors.TemporalAverage(period=TR)],
    n_steps=N_STEPS,
    burn_in_steps=BURN_STEPS,
    initial_states=[X0],
    seed=CRN_SEED,
)

t_l2 = time.perf_counter()
lap_2d = StanLaplaceSampler(
    num_draws=300,
    psis_resample=False,
    n_threads=8,
    seed=11,
    tol_grad=1e-2,
    tol_rel_grad=1e3,
    max_lbfgs_iters=25,
).sample(prob_2d)
time_2d_lap = time.perf_counter() - t_l2
sum_2d_lap = lap_2d.summary()

t_p2 = time.perf_counter()
pf_2d = StanPathfinderSampler(
    num_paths=2,
    num_draws=80,
    num_psis_draws=80,
    num_elbo_draws=6,
    max_lbfgs_iters=8,
    init_radius=0.35,
    n_threads=4,
    seed=11,
).sample(prob_2d, z0=lap_2d.z_mode * 0.85)
time_2d_pf = time.perf_counter() - t_p2
sum_2d_pf = pf_2d.summary()

# Extract aligned 2D draws
lap_2d_th = np.column_stack(
    [lap_2d.draws_params["ctx.intra.a"][:, 0], lap_2d.draws_params["ctx.a"][:, 0]]
)
pf_2d_th = np.column_stack(
    [pf_2d.draws_params["ctx.intra.a"][:, 0], pf_2d.draws_params["ctx.a"][:, 0]]
)

# Out-of-seed (7777) posterior predictive FC / FCD check
VAL_SEED = 7777
sbi_mean_2d = s2_full.mean(axis=0)
lap_map_2d = np.array(
    [float(lap_2d.mode["ctx.intra.a"][0]), float(lap_2d.mode["ctx.a"][0])]
)

_, y_pred_sbi = simulate(
    build_hopf_network(sbi_mean_2d[0], sbi_mean_2d[1]),
    monitors=[monitors.TemporalAverage(period=TR)],
    n_steps=N_STEPS,
    burn_in_steps=BURN_STEPS,
    initial_states=[X0],
    seed=VAL_SEED,
)[0]
_, y_pred_lap = simulate(
    build_hopf_network(lap_map_2d[0], lap_map_2d[1]),
    monitors=[monitors.TemporalAverage(period=TR)],
    n_steps=N_STEPS,
    burn_in_steps=BURN_STEPS,
    initial_states=[X0],
    seed=VAL_SEED,
)[0]

fc_sbi_mat, fc_sbi_tril, _, fcd_sbi_off, _ = compute_fc_and_fcd(y_pred_sbi)
fc_lap_mat, fc_lap_tril, _, fcd_lap_off, _ = compute_fc_and_fcd(y_pred_lap)

fc_r_sbi = float(np.corrcoef(fc_obs_tril, fc_sbi_tril)[0, 1])
fc_r_lap = float(np.corrcoef(fc_obs_tril, fc_lap_tril)[0, 1])
fc_rmse_sbi = float(np.sqrt(np.mean((fc_obs_tril - fc_sbi_tril) ** 2)))
fc_rmse_lap = float(np.sqrt(np.mean((fc_obs_tril - fc_lap_tril) ** 2)))

w1_sbi = float(wasserstein_distance(fcd_obs_off, fcd_sbi_off))
w1_lap = float(wasserstein_distance(fcd_obs_off, fcd_lap_off))
ks_sbi = ks_2samp(fcd_obs_off, fcd_sbi_off)
ks_lap = ks_2samp(fcd_obs_off, fcd_lap_off)

print("=== 2D Quantitative Comparison (True: G=1.60, a=-0.02; Unseen Seed 2024) ===")
print(
    f"SBI (FC-only)  : G={s2_fc[:,0].mean():.3f}±{s2_fc[:,0].std():.3f} | "
    f"a={s2_fc[:,1].mean():.3f}±{s2_fc[:,1].std():.3f} | corr={np.corrcoef(s2_fc[:,0], s2_fc[:,1])[0,1]:.2f}"
)
print(
    f"SBI (14D Full) : G={s2_full[:,0].mean():.3f}±{s2_full[:,0].std():.3f} | "
    f"a={s2_full[:,1].mean():.3f}±{s2_full[:,1].std():.3f} | train={time_2d_sbi_train:.2f}s (1200 sims), query={time_2d_sbi_query*1000:.1f} ms"
)
print(
    f"Laplace (SL)   : G={sum_2d_lap['param_means']['ctx.intra.a'][0]:.3f}±{sum_2d_lap['param_stds']['ctx.intra.a'][0]:.3f} | "
    f"a={sum_2d_lap['param_means']['ctx.a'][0]:.3f}±{sum_2d_lap['param_stds']['ctx.a'][0]:.3f} | "
    f"t={time_2d_lap:.2f}s ({lap_2d.n_grad_evals}g/{lap_2d.n_lp_evals}lp), pareto_k={lap_2d.pareto_k:.3f}, logZ={lap_2d.log_evidence:.2f}"
)
print(
    f"Pathfinder(SL) : G={sum_2d_pf['param_means']['ctx.intra.a'][0]:.3f}±{sum_2d_pf['param_stds']['ctx.intra.a'][0]:.3f} | "
    f"a={sum_2d_pf['param_means']['ctx.a'][0]:.3f}±{sum_2d_pf['param_stds']['ctx.a'][0]:.3f} | "
    f"t={time_2d_pf:.2f}s ({pf_2d.n_grad_evals}g/{pf_2d.n_lp_evals}lp), pareto_k={pf_2d.pareto_k:.3f}"
)
print(
    f"Predictive FC  : SBI r={fc_r_sbi:.3f} (RMSE={fc_rmse_sbi:.3f}) | "
    f"Laplace r={fc_r_lap:.3f} (RMSE={fc_rmse_lap:.3f})"
)
print(
    f"Predictive FCD : SBI W1={w1_sbi:.4f}, KS={ks_sbi.statistic:.3f} | "
    f"Laplace W1={w1_lap:.4f}, KS={ks_lap.statistic:.3f}"
)

# %%
# Plot 2x2 Comparison: Joint 2D contours, split marginals, split 84x84 FC heatmap, FCD ECDF
def add_gaussian_ellipse(ax, mean_2d, cov_2d, *, scale_q: float = 0.95, **kwargs):
    '''Plot bivariate normal confidence ellipse scaled by exact sqrt(chi2(df=2).ppf(q)).'''
    vals, vecs = np.linalg.eigh(cov_2d)
    vals = np.maximum(vals, 1e-12)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    radius = float(np.sqrt(chi2.ppf(scale_q, df=2)))
    width, height = 2.0 * radius * np.sqrt(vals)
    angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    ax.add_patch(Ellipse(xy=mean_2d, width=width, height=height, angle=angle, **kwargs))


fig_cmp = plt.figure(figsize=(12.6, 10.2), constrained_layout=True)
outer_gs = fig_cmp.add_gridspec(2, 2)

ax_joint = fig_cmp.add_subplot(outer_gs[0, 0])
marg_gs = outer_gs[0, 1].subgridspec(2, 1)
ax_mg = fig_cmp.add_subplot(marg_gs[0, 0])
ax_ma = fig_cmp.add_subplot(marg_gs[1, 0])
ax_fc = fig_cmp.add_subplot(outer_gs[1, 0])
ax_fcd = fig_cmp.add_subplot(outer_gs[1, 1])

# (0, 0): Joint 2D posterior comparison (exact 95% confidence ellipses)
ax_joint.scatter(
    s2_fc[::3, 0], s2_fc[::3, 1], s=10, alpha=0.18, color="#818cf8", zorder=1
)
ax_joint.scatter(
    s2_full[::3, 0], s2_full[::3, 1], s=12, alpha=0.28, color="#0284c7", zorder=2
)
add_gaussian_ellipse(
    ax_joint,
    s2_fc.mean(0),
    np.cov(s2_fc.T),
    fill=False,
    edgecolor="#6366f1",
    lw=1.8,
    ls=":",
    zorder=3,
)
add_gaussian_ellipse(
    ax_joint,
    s2_full.mean(0),
    np.cov(s2_full.T),
    fill=False,
    edgecolor="#0284c7",
    lw=2.1,
    ls="-",
    zorder=4,
)
add_gaussian_ellipse(
    ax_joint,
    np.average(lap_2d_th, axis=0, weights=lap_2d.psis_weights),
    np.cov(lap_2d_th.T, aweights=lap_2d.psis_weights),
    fill=False,
    edgecolor="#dc2626",
    lw=2.2,
    ls="--",
    zorder=5,
)
add_gaussian_ellipse(
    ax_joint,
    pf_2d_th.mean(0),
    np.cov(pf_2d_th.T),
    fill=False,
    edgecolor="#d97706",
    lw=2.0,
    ls="-.",
    zorder=4,
)
ax_joint.scatter(
    [lap_map_2d[0]],
    [lap_map_2d[1]],
    s=85,
    marker="D",
    color="#dc2626",
    edgecolor="white",
    lw=0.8,
    zorder=6,
)
ax_joint.scatter(
    [G_TRUE],
    [A_TRUE],
    s=190,
    marker="*",
    color="#15803d",
    edgecolor="white",
    lw=0.8,
    zorder=7,
)
ax_joint.set_title(r"Joint 2D Posterior (95% $\chi^2_2$ Contours)")
ax_joint.set_xlabel(r"Global diffusive coupling $G$")
ax_joint.set_ylabel(r"Hopf bifurcation parameter $a$")
ax_joint.grid(alpha=0.25)

legend_handles = [
    Line2D([0], [0], color="#6366f1", ls=":", lw=1.9, label="SBI FC-only (6D)"),
    Line2D([0], [0], color="#0284c7", ls="-", lw=2.1, label="SBI FC+FCD+Var (14D)"),
    Line2D([0], [0], color="#dc2626", ls="--", lw=2.2, label="StanLaplaceSampler"),
    Line2D([0], [0], color="#d97706", ls="-.", lw=2.0, label="StanPathfinderSampler"),
    Line2D([0], [0], color="#dc2626", marker="D", ls="", ms=6.5, label="Laplace MAP mode"),
    Line2D([0], [0], color="#15803d", marker="*", ls="", ms=11, label="Ground Truth"),
]
ax_joint.legend(
    handles=legend_handles,
    loc="lower left",
    fontsize=7.8,
    frameon=True,
    facecolor="white",
    framealpha=0.88,
)

# (0, 1): Marginals for G and a (adaptively spanning support quantiles)
g_lo = min(0.6, float(np.quantile(s2_fc[:, 0], 0.005)), float(np.quantile(s2_full[:, 0], 0.005)), float(np.min(lap_2d_th[:, 0]))) - 0.1
g_hi = max(2.6, float(np.quantile(s2_fc[:, 0], 0.995)), float(np.quantile(s2_full[:, 0], 0.995)), float(np.max(lap_2d_th[:, 0]))) + 0.1
a_lo = min(-0.08, float(np.quantile(s2_fc[:, 1], 0.005)), float(np.quantile(s2_full[:, 1], 0.005)), float(np.min(lap_2d_th[:, 1]))) - 0.01
a_hi = max(0.04, float(np.quantile(s2_fc[:, 1], 0.995)), float(np.quantile(s2_full[:, 1], 0.995)), float(np.max(lap_2d_th[:, 1]))) + 0.01
g_mgrid = np.linspace(max(0.20, g_lo), min(3.20, g_hi), 260)
a_mgrid = np.linspace(max(-0.30, a_lo), min(0.15, a_hi), 260)

for ax_m, grid_m, idx_col, w_lap, arr_lap, arr_pf, truth_val, xlab, mtitle in [
    (
        ax_mg,
        g_mgrid,
        0,
        lap_2d.psis_weights,
        lap_2d_th[:, 0],
        pf_2d_th[:, 0],
        G_TRUE,
        r"Global coupling $G$",
        r"Marginal $p(G \mid s_{\mathrm{obs}})$",
    ),
    (
        ax_ma,
        a_mgrid,
        1,
        lap_2d.psis_weights,
        lap_2d_th[:, 1],
        pf_2d_th[:, 1],
        A_TRUE,
        r"Bifurcation $a$",
        r"Marginal $p(a \mid s_{\mathrm{obs}})$",
    ),
]:
    ax_m.plot(grid_m, gaussian_kde(s2_fc[:, idx_col])(grid_m), ":", color="#6366f1", lw=1.9)
    kde_f = gaussian_kde(s2_full[:, idx_col])(grid_m)
    ax_m.plot(grid_m, kde_f, "-", color="#0284c7", lw=2.1)
    ax_m.fill_between(grid_m, 0.0, kde_f, color="#0284c7", alpha=0.14)
    ax_m.plot(
        grid_m,
        gaussian_kde(arr_lap, weights=w_lap)(grid_m),
        "--",
        color="#dc2626",
        lw=2.1,
    )
    ax_m.plot(grid_m, gaussian_kde(arr_pf)(grid_m), "-.", color="#d97706", lw=1.9)
    ax_m.axvline(truth_val, color="#15803d", lw=1.8, ls="-.")
    ax_m.set_title(mtitle, fontsize=10)
    ax_m.set_xlabel(xlab)
    ax_m.set_ylabel("Density")
    ax_m.set_ylim(0.0, None)
    ax_m.grid(alpha=0.25)

# (1, 0): Split 84x84 FC heatmap (lower triangle: observed, upper triangle: Laplace MAP predicted)
split_fc = np.tril(fc_obs_mat, k=-1) + np.triu(fc_lap_mat, k=1)
np.fill_diagonal(split_fc, 1.0)
im_split_fc = ax_fc.imshow(split_fc, cmap="RdBu_r", vmin=-0.5, vmax=0.75, origin="upper")
ax_fc.plot([0, N_NODES - 1], [0, N_NODES - 1], "k--", lw=1.0, alpha=0.65)
ax_fc.text(5, N_NODES - 8, "Observed FC", color="black", fontsize=8.5, fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.82))
ax_fc.text(N_NODES - 38, 10, "Laplace Pred FC", color="black", fontsize=8.5, fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.82))
ax_fc.set_title(f"84×84 Static FC Match ($r = {fc_r_lap:.3f}$, RMSE $= {fc_rmse_lap:.3f}$)")
ax_fc.set_xlabel("Region j")
ax_fc.set_ylabel("Region i")
fig_cmp.colorbar(im_split_fc, ax=ax_fc, fraction=0.046, pad=0.04)

# (1, 1): Non-overlapping FCD Empirical CDF comparison + Wasserstein-1 / KS
for arr_v, lbl_v, col_v, ls_v in [
    (fcd_obs_off, "Observed (seed 2024)", "#0f172a", "-"),
    (fcd_sbi_off, f"SBI Mean Pred ($W_1={w1_sbi:.3f}$, KS={ks_sbi.statistic:.2f})", "#0284c7", "-"),
    (fcd_lap_off, f"Laplace MAP Pred ($W_1={w1_lap:.3f}$, KS={ks_lap.statistic:.2f})", "#dc2626", "--"),
]:
    sv = np.sort(arr_v)
    ecdf = np.linspace(0.0, 1.0, sv.size, endpoint=False)
    ax_fcd.plot(sv, ecdf, ls=ls_v, color=col_v, lw=2.1, label=lbl_v)
ax_fcd.set_title("FCD Empirical CDF Alignment (Held-Out Validation Seed 7777)")
ax_fcd.set_xlabel("Off-diagonal FCD correlation")
ax_fcd.set_ylabel("Cumulative probability")
ax_fcd.legend(fontsize=8.3, frameon=False, loc="lower right")
ax_fcd.grid(alpha=0.25)

fig_cmp.suptitle(
    r"Part (b): Joint 2D Hopf Comparison on HCP-84 — SBI (NPE) vs. StanLaplaceSampler",
    fontsize=12.5,
    fontweight="bold",
)
fig_cmp.savefig(_FIG_DIR / "fit_hopf_fcd_sbi_vs_laplace.png", dpi=140, bbox_inches="tight")
plt.show()

# %%
# Amortized multi-subject query across 5 individual HCP structural connectomes (from data/hcp_84_connectome.npz)
print("\n=== Amortized SBI Evaluation Across 5 Individual HCP Subjects ===")
print(f"{'Subj':>4s} | {'True (G, a)':>16s} | {'SBI Amortized Mean±SD':>28s} | {'Query(ms)':>9s}")
print("-" * 68)
rng_subj = np.random.default_rng(1234)
for subj_idx in range(min(5, SUBJECT_WEIGHTS_RAW.shape[0])):
    w_s = normalize_sc_degree(SUBJECT_WEIGHTS_RAW[subj_idx])
    l_s = sc_to_laplacian(w_s)
    conn_s = Connectivity(
        number_of_regions=N_NODES,
        weights=l_s,
        tract_lengths=np.zeros_like(l_s),
        region_labels=LABELS,
        centres=CENTRES,
    )
    conn_s.configure()
    g_s = float(rng_subj.uniform(0.9, 2.4))
    a_s = float(rng_subj.uniform(-0.08, 0.03))
    t_s, y_s = simulate(
        build_hopf_network(g_s, a_s, conn=conn_s),
        monitors=[monitors.TemporalAverage(period=TR)],
        n_steps=N_STEPS,
        burn_in_steps=BURN_STEPS,
        initial_states=[X0],
        seed=8000 + subj_idx,
    )[0]
    fp_s = FeaturePipeline(
        ["fc_summary", "fc_sc_corr", "fcd_summary", "kuramoto_sync", "var"],
        voi_indices=[0],
        burn_in_ms=BURN_IN_S,
        sc_tril=w_s[np.tril_indices(N_NODES, -1)],
        fcd_win_samples=FCD_WIN_TR,
        fcd_step_samples=FCD_STEP_TR,
    )
    x_s14 = to_compact14(fp_s.transform((t_s, y_s)))[0]
    t_q = time.perf_counter()
    res_s = infer_posterior(
        npe_2d_full, x_s14, n_samples=1000, seed=subj_idx, compute_active_subspace=False
    )
    q_ms = (time.perf_counter() - t_q) * 1000.0
    m_s = res_s.posterior_mean
    sd_s = res_s.posterior_std
    print(
        f"{subj_idx:4d} | ({g_s:5.2f}, {a_s:+6.3f}) | "
        f"G={m_s[0]:5.2f}±{sd_s[0]:4.2f}, a={m_s[1]:+6.3f}±{sd_s[1]:5.3f} | {q_ms:9.2f}"
    )

# %% [markdown]
# ## 6. Key Methodological Takeaways
#
# | Axis | Amortized SBI (`tvb.inference.NPE`) | `StanLaplaceSampler` (`tvb.simulator.fit`) |
# |---|---|---|
# | **Likelihood assumption** | Implicit; learned directly over prior-predictive summaries | Explicit Gaussian Synthetic Likelihood ($s(\theta)$ vs. $s_{\mathrm{obs}}$ weighted by $\hat{\sigma}_k^{-2}$) |
# | **Stochastic handling** | Marginalizes naturally over independent Brownian paths $\xi(t)$ | Uses Common Random Numbers (CRN) for smooth objective/gradients |
# | **FCD summary choice** | Discrete order-statistic quantiles (`fcd_summary`) work directly | Smooth sorted empirical $W_2^2$ (`fcd_wasserstein`) prevents gradient kinks |
# | **Uncertainty meaning** | **Marginal posterior** including finite-scan noise variability | **Conditional curvature** at fixed CRN stream (tighter intervals) |
# | **Diagnostics** | Simulation-based calibration (`evaluate_calibration`), predictive checks | `log_evidence`, `log_evidence_is`, PSIS $\hat{k}$, Hessian eigenspectrum |
# | **Amortization** | Queries new HCP subjects in ~30–50 ms with zero re-simulation | Must re-optimize per new empirical observation |
