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
# # Writing a Custom `Model` from Scratch: The Robinson Corticothalamic DDE Model & EEG Spectra
#
# Most TVB tutorials use one of the built-in neural mass models shipped with the
# library. This notebook shows how to write a **brand-new `Model` subclass in
# pure Python** from equations in a research paper and immediately use every part
# of TVB's C++17 engine: single simulations, parallel multi-parameter sweeps
# (`sweep`), automatic reverse-mode gradients (`FitProblem`), and Bayesian
# uncertainty quantification (`StanLaplaceSampler`).
#
# As a concrete case study, we transcribe the corticothalamic continuum **delay
# differential equation (DDE)** model of **Robinson, Rennie, Wright, Bahramali,
# Gordon & Rowe (2001)** (*Phys. Rev. E* **63**, 021903, *"Prediction of
# electroencephalographic spectra from neurophysiology"*), reproduce its main
# spectral predictions (Figs. 3, 4, and 6), and fit parameters back from a
# noisy EEG power spectrum.
#
# **How a custom Python `Model` runs in C++ without touching C++ source**
#
# Declaring `state_variable_dfuns` (exact algebraic strings matching each state
# variable) lets TVB compile your model in-process into C++ `ExprVm` bytecode.
# The same Python model definition automatically unlocks:
#
# 1. **Exact time-domain DDE integration** via TVB's ring-buffered delayed
#    projections (`intra` / `inter`), matching `dfun` step-for-step.
# 2. **Parallel SIMD / multi-thread parameter sweeps** via `sweep(...)` across
#    both model parameters and projection delay/gain parameters.
# 3. **Reverse-mode adjoint autodiff & Bayesian sampling** via `FitProblem`,
#    `FeatureTarget("welch_psd")`, `ScipyOptimizer`, and `StanLaplaceSampler`.
#
# ---
#
# ## 1. Transcribing Robinson et al. (2001) Equations (1)–(21) into First-Order DDEs
#
# In the linearized continuum theory of Robinson et al. (2001), small cortical
# perturbations driven by subcortical white noise $\phi_N(\mathbf{r}, t)$ satisfy
# three coupled stages in temporal frequency $\omega = 2\pi f$ and cortical
# wavenumber $k$:
#
# 1. **Dendritic filtering $L(\omega)$** (Eqs. 2–5, with gains $G_{ab} = \rho_a N_{ab} s_b$):
#    $$V_e(\mathbf{k}, \omega) = L(\omega)\left[G_{ee}\,\phi_e(\mathbf{k}, \omega) + G_{ii}\,V_e(\mathbf{k}, \omega) + \phi_T(\mathbf{k}, \omega) + \phi_N(\mathbf{k}, \omega)\right], \qquad L(\omega) = \left(1 - \frac{i\omega}{\alpha}\right)^{-1}\left(1 - \frac{i\omega}{\beta}\right)^{-1}.$$
#    By factoring $L(\omega)$ in **rate form** with two auxiliary states $(u_1, v)$,
#    $$\frac{du_1}{dt} = -\beta u_1 + G_{ii} v + G_{ee}\left(\phi_e + \psi z + \psi' t_0 \frac{dz}{dt}\right) + \xi(t), \qquad \frac{dv}{dt} = \alpha(\beta u_1 - v),$$
#    constant noise intensity on $u_1$ preserves $L(0) = 1$ and the exact
#    high-frequency dendritic roll-off $|L(\omega)|^2 \sim \alpha^2\beta^2/\omega^4$
#    even when $\alpha$ and $\beta$ vary during a sweep.
#
# 2. **Corticothalamic delayed feedback** (Eqs. 11–14, $n = 1$ loop):
#    $$\phi_T(\omega) = \frac{G_{ee}}{G_{es}} \Psi(\omega)\tau(\omega)\phi_e(\omega), \qquad \Psi(\omega) = \psi - i\omega t_0 \psi', \qquad \tau(\omega) = \frac{e^{i\omega t_0}}{(1 - i\omega/\eta_1)(1 - i\omega/\eta_2)}.$$
#    In the time domain, $\phi_e(t - t_0)$ is supplied by TVB's delayed self-coupling
#    term `phi_e_delayed` with delay $t_0$. Two first-order ODEs $(z, w_z)$ with
#    $w_z = dz/dt$ apply both thalamic synaptic filtering $\tau(\omega)$ and
#    differential feedback $\Psi(\omega)\tau(\omega)\phi_e = (\psi z + \psi' t_0 w_z)$
#    without finite-difference approximations:
#    $$\frac{dz}{dt} = w_z, \qquad \frac{dw_z}{dt} = \eta_1\eta_2\bigl(\phi_e(t - t_0) - z\bigr) - (\eta_1 + \eta_2) w_z.$$
#
# 3. **Damped cortical wave operator per wavenumber shell $u_j = k_j r_e$** (Eqs. 6–7, 10):
#    $$\left[\left(1 + \frac{1}{\gamma_e}\frac{d}{dt}\right)^2 + k_j^2 r_e^2\right]\phi_{e,j}(t) = v_j(t).$$
#    Writing $\chi_e = d\phi_e/dt$ yields a decoupled 6-variable linear DDE per
#    wavenumber mode $j = 0,\dots,N_k - 1$, where the squared dimensionless
#    wavenumber `kr2[j] = (k_j * r_e)**2` enters as a per-node model parameter.
#
# 4. **Volume conduction to scalp EEG** (Eqs. 18–21):
#    Because the wave modes decouple in Fourier space, summing each mode's Welch
#    power spectral density weighted by $F(k_j)\,d(k_j^2 r_e^2) = e^{-(k_j r_e)^2 / (k_0 r_e)^2} \Delta(u_j^2)$
#    reproduces the 2-D scalp EEG integral Eq. (20)/(21) with zero spatial-mesh overhead.
#    And because TVB measures time in **milliseconds** while Robinson et al. give rates in
#    $\text{s}^{-1}$, each right-hand side is multiplied by `1e-3`, and an additive noise
#    parameter `nsig_u1` in `HeunStochastic` gives exact one-sided white-noise level
#    $P_N = 4 \times 10^3 \, \text{nsig}_{u_1}$ in $\text{s}^{-1}$ units.

# %%
import pathlib
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from tvb.basic.neotraits.api import Final, List, NArray, Range
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import available_sweep_params, has_cpp, sweep
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra
from tvb.inference import FeaturePipeline
from tvb.simulator.fit import (
    FeatureTarget,
    FitParameter,
    FitProblem,
    GaussianPrior,
    ScipyOptimizer,
    StanLaplaceSampler,
    available_fit_params,
    simulate,
)

if not has_cpp():
    raise RuntimeError("This demo requires TVB's compiled C++ backend (has_cpp() == True).")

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
# ### Step 1: Implement `RobinsonCorticothalamic(models.Model)`
#
# Notice the five declarative fields needed for a custom model to work seamlessly
# with TVB's `ExprVm` compiler, sweep planner, and adjoint autodiff:
# - `NArray` parameter traits + `parameter_names`: parameter vector exposed cleanly
#   in Python, `sweep`, and `FitProblem` (per-node arrays like `kr2` work automatically).
# - `state_variables`, `_nvar`, `state_variable_range`, `variables_of_interest`: state
#   layout and default observable variable (`"phi_e"`).
# - `cvar` + `coupling_terms`: binds incoming delayed network activity to the
#   symbolic variable name `phi_e_delayed` inside `state_variable_dfuns`.
# - `state_variable_dfuns`: right-hand side expressions compiled by C++ `ExprVm`.
# - `dfun`: standard NumPy method for reference/Python fallback parity.

# %%
class RobinsonCorticothalamic(models.Model):
    """Linearized Robinson et al. (2001) corticothalamic DDE model in TVB ms units.

    State variables:
      phi_e : cortical excitatory wave field perturbation
      chi_e : d(phi_e)/dt_s
      v     : dendritic potential after low-pass filtering L(w)
      u1    : intermediate dendritic stage (white-noise driving acts here)
      z     : thalamic low-pass filtered delayed cortical feedback tau(w) phi_e
      wz    : dz/dt_s for differential corticothalamic feedback (psi - i w t0 psi')
    """

    gamma_e = NArray(default=np.array([110.0]), domain=Range(lo=30.0, hi=250.0, step=1.0))
    alpha = NArray(default=np.array([70.0]), domain=Range(lo=20.0, hi=200.0, step=1.0))
    beta = NArray(default=np.array([280.0]), domain=Range(lo=50.0, hi=800.0, step=5.0))
    eta1 = NArray(default=np.array([150.0]), domain=Range(lo=30.0, hi=400.0, step=5.0))
    eta2 = NArray(default=np.array([150.0]), domain=Range(lo=30.0, hi=400.0, step=5.0))
    G_ee = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=20.0, step=0.05))
    G_ii = NArray(default=np.array([-1.0]), domain=Range(lo=-20.0, hi=-0.05, step=0.05))
    psi = NArray(default=np.array([1.0]), domain=Range(lo=-3.0, hi=4.0, step=0.05))
    psi_p = NArray(default=np.array([0.0]), domain=Range(lo=-2.0, hi=2.0, step=0.05))
    t0_s = NArray(default=np.array([0.07]), domain=Range(lo=0.01, hi=0.20, step=0.005))
    kr2 = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=500.0, step=0.1))

    coupling_terms = Final(default=["phi_e_delayed"])
    parameter_names = List(
        of=str,
        default=[
            "gamma_e", "alpha", "beta", "eta1", "eta2",
            "G_ee", "G_ii", "psi", "psi_p", "t0_s", "kr2",
        ],
    )
    state_variables = ("phi_e", "chi_e", "v", "u1", "z", "wz")
    _nvar = 6
    cvar = np.array([0], dtype=np.int32)
    state_variable_range = Final(
        default={k: np.array([-1.0, 1.0]) for k in ("phi_e", "chi_e", "v", "u1", "z", "wz")}
    )
    variables_of_interest = List(of=str, choices=state_variables, default=("phi_e",))

    # 1e-3 converts physiological rate constants (s^-1) to TVB's millisecond time axis.
    state_variable_dfuns = Final(
        default={
            "phi_e": "1e-3 * chi_e",
            "chi_e": "1e-3 * (gamma_e * gamma_e * (v - (1.0 + kr2) * phi_e) - 2.0 * gamma_e * chi_e)",
            "v": "1e-3 * alpha * (beta * u1 - v)",
            "u1": "1e-3 * (-beta * u1 + G_ii * v + G_ee * (phi_e + psi * z + psi_p * t0_s * wz))",
            "z": "1e-3 * wz",
            "wz": "1e-3 * (eta1 * eta2 * (phi_e_delayed - z) - (eta1 + eta2) * wz)",
        }
    )

    def dfun(self, sv, coupling, local_coupling=0.0):
        phi_e, chi_e, v, u1, z, wz = sv
        phi_delayed = coupling[0]
        return 1e-3 * np.array(
            [
                chi_e,
                self.gamma_e**2 * (v - (1.0 + self.kr2) * phi_e) - 2.0 * self.gamma_e * chi_e,
                self.alpha * (self.beta * u1 - v),
                -self.beta * u1
                + self.G_ii * v
                + self.G_ee * (phi_e + self.psi * z + self.psi_p * self.t0_s * wz),
                wz,
                self.eta1 * self.eta2 * (phi_delayed - z) - (self.eta1 + self.eta2) * wz,
            ]
        )


# %% [markdown]
# ### Step 2: Analytical Benchmark Helper — Eqs. (17) and (20)–(21)
#
# To verify our stochastic DDE simulations quantitatively, we also implement
# the paper's exact Fourier-domain spectrum $P(\omega)/P_N$ and complex
# dispersion locus $q^2(\omega) r_e^2$:
# $$q^2(\omega) r_e^2 = \left(1 - \frac{i\omega}{\gamma_e}\right)^2 - \frac{G_{ee}[1 + \Psi(\omega)\tau(\omega)] L(\omega)}{1 - G_{ii} L(\omega)}, \qquad \frac{P(\omega)}{P_N} = \left|\frac{L(\omega)}{1 - G_{ii} L(\omega)}\right|^2 \int_0^\infty \frac{e^{-u^2/(k_0 r_e)^2}}{|u^2 + q^2 r_e^2|^2}\, d(u^2).$$

# %%
def robinson_analytic_psd(
    freqs_hz,
    *,
    gamma_e=110.0,
    alpha=70.0,
    beta=280.0,
    t0_s=0.07,
    G_ii=-1.0,
    G_ee=1.0,
    eta1=150.0,
    eta2=150.0,
    n=1,
    psi=1.0,
    psi_p=0.0,
    k0=30.0,
    r_e=0.086,
):
    """Exact theoretical scalp EEG power ratio P(f)/P_N and q^2 r_e^2 locus (Eqs. 17, 20-21)."""
    w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)
    L = 1.0 / ((1.0 - 1j * w / alpha) * (1.0 - 1j * w / beta))
    tau = np.exp(1j * w * t0_s) / (
        ((1.0 - 1j * w / eta1) ** n) * ((1.0 - 1j * w / eta2) ** n)
    )
    Psi = psi - 1j * w * t0_s * psi_p
    q2_re2 = (1.0 - 1j * w / gamma_e) ** 2 - (
        G_ee * (1.0 + Psi * tau) * L
    ) / (1.0 - G_ii * L)

    # Numerically evaluate Eq. (20) using log-spaced u = k * r_e to avoid exp(z)*E1(z) overflow
    k0_re2 = (k0 * r_e) ** 2
    u = np.geomspace(1e-3, 25.0, 500)
    u2 = u**2
    integrand = np.exp(-u2[:, None] / k0_re2) / (np.abs(u2[:, None] + q2_re2[None, :]) ** 2)
    I_num = np.trapezoid(integrand * (2.0 * u[:, None]), u, axis=0)
    pref = np.abs(L / (1.0 - G_ii * L)) ** 2
    return pref * I_num, q2_re2


# %% [markdown]
# ## 2. Reproducing Figure 3: Nominal Waking EEG Spectrum & $q^2 r_e^2$ Dispersion Locus
#
# Next, we discretize the continuous wavenumber integral onto $N_k = 24$ log-spaced
# radial shells $u_j \in [0.02, 10.0]$ inside a single `Subnetwork` (`nnodes=24`),
# attach an identity self-projection (`lengths = 70.0 * I`, `cv = 1.0 mm/ms`
# giving exact corticothalamic delay $t_0 = 70\text{ ms}$), and integrate for
# $40\text{ s}$ (`160,000` steps at `dt = 0.25 ms`) with white noise on `u1` only.
#
# Notice that dividing the mode-contracted Welch PSD by `theo_PN = 4e3 * NSIG_U1`
# compares simulation vs. Eq. (21) **in absolute units with zero free scaling**.

# %%
N_K = 24
u_edges = np.geomspace(0.02, 10.0, N_K + 1)
u_mid = np.sqrt(u_edges[:-1] * u_edges[1:])
du2 = np.diff(u_edges**2)
K0_VAL, RE_VAL = 30.0, 0.086
W_K = np.exp(-(u_mid**2) / (K0_VAL * RE_VAL) ** 2) * du2

DT = 0.25
NSIG_U1 = 1e-3


def build_robinson_net(t0_ms=70.0, **model_kw):
    """Build a 24-mode Robinson corticothalamic Subnetwork + delayed self-loop."""
    model = RobinsonCorticothalamic(
        t0_s=np.array([t0_ms * 1e-3]),
        kr2=u_mid**2,
        **model_kw,
    )
    sn = Subnetwork(
        name="rob",
        model=model,
        nnodes=N_K,
        scheme=integrators.HeunStochastic(
            dt=DT,
            noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, NSIG_U1, 0.0, 0.0])),
        ),
    )
    sn.projections = [
        intra(
            sn,
            "phi_e",
            "phi_e",
            weights=np.eye(N_K),
            lengths=70.0 * np.eye(N_K),
            cv=70.0 / float(t0_ms),
            coupling=Linear(a=np.array([1.0])),
        )
    ]
    return NetworkSet(subnets=[sn]).configure()


def mode_welch_psd(trace, times_ms, *, burn_in_s=2.0, seg_s=2.0):
    """Compute scalp-filtered Welch PSD P(f)/P_N from a (T, 1, N_K, 1) mode trace."""
    dt_eff_ms = float(times_ms[1] - times_ms[0])
    fs_eff = 1000.0 / dt_eff_ms
    sig = trace[int(round(burn_in_s * fs_eff)) :, 0, :, 0]
    nperseg = int(round(seg_s * fs_eff))
    f_w, P_modes = welch(sig, fs=fs_eff, nperseg=nperseg, axis=0)
    theo_PN = 4e3 * NSIG_U1
    return f_w, (P_modes @ W_K) / theo_PN


net_fig3 = build_robinson_net()
t0_wall = time.perf_counter()
sw_fig3 = sweep(
    net_fig3,
    n_steps=160000,  # 40 s @ dt=0.25 ms
    monitor="tavg",
    params={"rob.psi": np.array([1.0], dtype=np.float32)},
    device="cpu",
    seed=42,
)
elapsed_fig3 = time.perf_counter() - t0_wall

f_sim3, P_sim3 = mode_welch_psd(sw_fig3.tavg["rob"][0], sw_fig3.times)
mask3 = (f_sim3 >= 0.5) & (f_sim3 <= 70.0)
f_an3 = np.geomspace(0.1, 100.0, 600)
P_an3, q2_an3 = robinson_analytic_psd(f_an3)
P_an3_eval, _ = robinson_analytic_psd(f_sim3[mask3])
rmse_fig3 = float(np.sqrt(np.mean((np.log10(P_sim3[mask3]) - np.log10(P_an3_eval)) ** 2)))

print(
    f"Fig. 3 nominal run ({elapsed_fig3:.2f}s, ExprVm C++ OpenMP): "
    f"shape={sw_fig3.tavg['rob'].shape} | log10 PSD RMSE (0.5-70 Hz) = {rmse_fig3:.4f} dex"
)
assert rmse_fig3 < 0.06, f"Unexpected Fig. 3 PSD discrepancy: {rmse_fig3:.4f}"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax1.loglog(f_sim3[mask3], P_sim3[mask3], "-", lw=1.8, color="#1f77b4", label="TVB DDE (ExprVm, no free scale)")
ax1.loglog(f_an3, P_an3, "--", lw=1.6, color="black", label="Robinson et al. (2001) Eq. (21)")
ax1.annotate(r"$\alpha \approx 8.5$ Hz", xy=(8.5, 0.30), xytext=(3.8, 1.3), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=9)
ax1.annotate(r"$\beta \approx 22$ Hz", xy=(22.0, 0.055), xytext=(22.0, 0.45), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=9)
ax1.text(0.6, 0.14, r"$f^{-1}$", fontsize=10, color="#444444")
ax1.text(32.0, 2e-3, r"$f^{-5} \to f^{-8}$", fontsize=9.5, color="#444444")
ax1.set_xlim(0.2, 80.0)
ax1.set_ylim(1e-4, 1e1)
ax1.set_xlabel("Frequency f (Hz)")
ax1.set_ylabel(r"$P(f) / P_N$")
ax1.set_title("(a) Nominal Waking EEG Spectrum (S = 0)")
ax1.legend(loc="lower left", fontsize=8.5)
ax1.grid(True, which="both", alpha=0.25)

ax2.plot(q2_an3.real, q2_an3.imag, "k-", lw=1.6)
ax2.axhline(0.0, color="gray", lw=0.8, ls=":")
ax2.axvline(0.0, color="gray", lw=0.8, ls=":")
ax2.set_xlim(-3.2, 2.2)
ax2.set_ylim(-4.2, 1.0)
ax2.set_xlabel(r"$\mathrm{Re}(q^2 r_e^2)$")
ax2.set_ylabel(r"$\mathrm{Im}(q^2 r_e^2)$")
ax2.set_title(r"(b) Complex $q^2 r_e^2$ Locus ($\omega > 0$)")
ax2.grid(True, alpha=0.25)

fig.tight_layout()
plt.show()


# %% [markdown]
# ## 3. Parameter Sensitivities (Fig. 4) & Sleep/Wake Spectral Ratio (Fig. 6) via Parallel `sweep`
#
# Because `RobinsonCorticothalamic` compiles cleanly to `ExprVm`, `available_sweep_params`
# exposes every model parameter *and* the delayed self-projection speed `rob.intra.cv`
# ($c_v = 70\,\text{mm} / t_0\,\text{ms}$) directly to TVB's multi-threaded sweep runner.
#
# **Important delay-buffer note**: when sweeping `rob.intra.cv`, initialize the base
# network at the slowest conduction speed / longest delay in the sweep (`t0_ms = 110.0`)
# so the preallocated delay ring buffer is wide enough for every sweep row.
# Notice also why Figure 4(d) sweeps $G_{ii} \in \{-0.9, -1.0, -1.5\}$: at $G_{ii} = -0.5$,
# stability parameter $S = 1 - G_{ee}(1 + \psi)/(1 - G_{ii}) < 0$ crosses the
# zero-frequency instability boundary of Sec. V.C, causing unbounded exponential growth
# in linear time-domain simulation!

# %%
avail_sw = available_sweep_params(net_fig3)
print("Custom model sweep params:", avail_sw["model"])
print("Projection sweep aliases :", avail_sw["projection"])

SWEEP_STEPS = 96000  # 24 s @ dt=0.25 ms
t0_sw = time.perf_counter()

sw_4b = sweep(
    build_robinson_net(),
    n_steps=SWEEP_STEPS,
    monitor="tavg",
    params={
        "rob.alpha": np.array([40.0, 70.0, 100.0], dtype=np.float32),
        "rob.beta": np.array([160.0, 280.0, 400.0], dtype=np.float32),
    },
    device="cpu",
    seed=42,
)
sw_4d = sweep(
    build_robinson_net(),
    n_steps=SWEEP_STEPS,
    monitor="tavg",
    params={"rob.G_ii": np.array([-0.9, -1.0, -1.5], dtype=np.float32)},
    device="cpu",
    seed=42,
)
sw_4f = sweep(
    build_robinson_net(),
    n_steps=SWEEP_STEPS,
    monitor="tavg",
    params={"rob.psi": np.array([-0.6, 0.2, 1.0], dtype=np.float32)},
    device="cpu",
    seed=42,
)
sw_4g = sweep(
    build_robinson_net(),
    n_steps=SWEEP_STEPS,
    monitor="tavg",
    params={"rob.psi_p": np.array([-0.5, 0.0, 0.5], dtype=np.float32)},
    device="cpu",
    seed=42,
)
sw_4h = sweep(
    build_robinson_net(t0_ms=110.0),
    n_steps=SWEEP_STEPS,
    monitor="tavg",
    params={"rob.intra.cv": (70.0 / np.array([40.0, 70.0, 105.0])).astype(np.float32)},
    device="cpu",
    seed=42,
)
print(f"5 parallel DDE sweeps (15 x 24 s trajectories) finished in {time.perf_counter() - t0_sw:.2f}s")
for label_s, sw_obj in [("4b", sw_4b), ("4d", sw_4d), ("4f", sw_4f), ("4g", sw_4g), ("4h", sw_4h)]:
    assert not np.any(sw_obj.had_non_finite), f"Non-finite state in sweep {label_s}"

f_an4 = np.geomspace(0.4, 70.0, 300)
colors = ["#1f77b4", "#222222", "#d62728"]

fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
panel_specs = [
    (axes[0, 0], sw_4b, [r"$\alpha=40$", r"$\alpha=70$ (nom.)", r"$\alpha=100$"], lambda k: dict(alpha=[40, 70, 100][k], beta=[160, 280, 400][k]), r"Fig. 4(b): Dendritic rate $\alpha$ ($\beta/\alpha=4$)"),
    (axes[0, 1], sw_4d, [r"$G_{ii}=-0.9$", r"$G_{ii}=-1.0$ (nom.)", r"$G_{ii}=-1.5$"], lambda k: dict(G_ii=[-0.9, -1.0, -1.5][k]), r"Fig. 4(d): Cortical inhibition $G_{ii}$"),
    (axes[0, 2], sw_4f, [r"$\psi=-0.6$ (sleep)", r"$\psi=0.2$", r"$\psi=1.0$ (wake)"], lambda k: dict(psi=[-0.6, 0.2, 1.0][k]), r"Fig. 4(f): Direct CT feedback $\psi$"),
    (axes[1, 0], sw_4g, [r"$\psi'=-0.5$", r"$\psi'=0.0$ (nom.)", r"$\psi'=0.5$"], lambda k: dict(psi_p=[-0.5, 0.0, 0.5][k]), r"Fig. 4(g): Differential CT feedback $\psi'$"),
    (axes[1, 1], sw_4h, [r"$t_0=40$ ms", r"$t_0=70$ ms (nom.)", r"$t_0=105$ ms"], lambda k: dict(t0_s=[0.04, 0.07, 0.105][k]), r"Fig. 4(h): Loop delay $t_0$"),
]

for ax, sw_obj, labels, kw_fn, title in panel_specs:
    tr = sw_obj.tavg["rob"]
    for idx, lab in enumerate(labels):
        fw, pw = mode_welch_psd(tr[idx], sw_obj.times)
        m = (fw >= 0.5) & (fw <= 65.0)
        pan, _ = robinson_analytic_psd(f_an4, **kw_fn(idx))
        ax.loglog(fw[m], pw[m], "-", lw=1.6, color=colors[idx], label=lab)
        ax.loglog(f_an4, pan, "--", lw=1.0, color=colors[idx], alpha=0.7)
    ax.set_xlim(0.5, 65.0)
    ax.set_ylim(3e-4, 8.0)
    ax.set_xlabel("Frequency f (Hz)")
    ax.set_ylabel(r"$P(f)/P_N$")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, which="both", alpha=0.22)

# Panel (1, 2): Fig. 6 sleep-to-wake spectral ratio + harmonic peaks Table II (1/(2 t0) ~ 7.1 Hz)
ax_r = axes[1, 2]
fw_r, pw_sleep = mode_welch_psd(sw_4f.tavg["rob"][0], sw_4f.times)   # psi = -0.6
_, pw_wake = mode_welch_psd(sw_4f.tavg["rob"][2], sw_4f.times)      # psi = +1.0
mask_r = (fw_r >= 1.0) & (fw_r <= 40.0)
p_sleep_an, _ = robinson_analytic_psd(fw_r[mask_r], psi=-0.6)
p_wake_an, _ = robinson_analytic_psd(fw_r[mask_r], psi=1.0)

ax_r.semilogy(fw_r[mask_r], pw_sleep[mask_r] / pw_wake[mask_r], "-", lw=1.8, color="#1f77b4", label="TVB DDE sleep / wake")
ax_r.semilogy(fw_r[mask_r], p_sleep_an / p_wake_an, "--", lw=1.3, color="black", label="Eq. (21) analytic ratio")
ax_r.axhline(1.0, color="gray", lw=0.9, ls=":")
f_half_alpha = 1.0 / (2.0 * 0.07) * 0.59  # ~4.2 Hz empirical shift vs asymptotic pi/t0 (Fig. 5)
for m_harm in [1, 2, 3, 4, 5]:
    ax_r.axvline(m_harm * 4.25, color="#888888" if m_harm % 2 == 0 else "#d62728", lw=0.8, ls="--", alpha=0.55)
ax_r.set_xlim(1.0, 38.0)
ax_r.set_ylim(0.15, 6.0)
ax_r.set_xlabel("Frequency f (Hz)")
ax_r.set_ylabel(r"$P_{\mathrm{sleep}}(f) / P_{\mathrm{wake}}(f)$")
ax_r.set_title("Fig. 6: Sleep / Wake Ratio (Harmonics m=1..5)")
ax_r.legend(loc="upper right", fontsize=8)
ax_r.grid(True, which="both", alpha=0.22)

fig.suptitle("Robinson et al. (2001): Custom DDE Parameter Sensitivities vs. Exact Theory", fontsize=13)
fig.tight_layout()
plt.show()


# %% [markdown]
# ## 4. Differentiable Spectral Fitting & Bayesian Uncertainty on the Custom Model
#
# Finally, we verify that parameter estimation and adjoint differentiation work
# out-of-the-box on a freshly defined custom `Model`:
#
# 1. Synthesize a 2-second observed trace ($250\,\text{Hz}$ `TemporalAverage`) at
#    **ground truth** $(\psi^* = 0.85,\ t_0^* = 75\text{ ms})$, extract its
#    Welch log-PSD in $2\text{–}35\text{ Hz}$ via `FeaturePipeline`, and add
#    measurement noise $\sigma_{\text{PSD}} = 0.12$ to build `FeatureTarget`.
# 2. Initialize a compact 8-mode network (`t0_ms = 105.0` base delay so all delay
#    steps up to `105 ms` fit inside the ring buffer) and run a coarse $8\times 8$
#    2-D Cartesian `sweep(..., grid=True)` followed by `prob.score_sweep(...)`.
# 3. Refine the winning grid basin with exact reverse-mode adjoint gradients via
#    `ScipyOptimizer("L-BFGS-B")`, then draw $400$ mode-centered posterior samples
#    via `StanLaplaceSampler` calibrated to the Gaussian spectral likelihood
#    `loss_scale = 0.5 * M_bins / sigma_psd**2`.

# %%
N_K_FIT = 8
u_edges_f = np.geomspace(0.05, 5.0, N_K_FIT + 1)
u_mid_f = np.sqrt(u_edges_f[:-1] * u_edges_f[1:])


def build_fit_robinson_net(*, psi=0.85, t0_ms=75.0, G_ii=-1.2):
    """Build an 8-mode stochastic Robinson network configured for adjoint fitting."""
    m = RobinsonCorticothalamic(
        psi=np.array([psi]),
        G_ii=np.array([G_ii]),
        kr2=u_mid_f**2,
    )
    sn = Subnetwork(
        name="rob",
        model=m,
        nnodes=N_K_FIT,
        scheme=integrators.HeunStochastic(
            dt=0.5,
            noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, NSIG_U1, 0.0, 0.0])),
        ),
    )
    sn.projections = [
        intra(
            sn,
            "phi_e",
            "phi_e",
            weights=np.eye(N_K_FIT),
            lengths=70.0 * np.eye(N_K_FIT),
            cv=70.0 / float(t0_ms),
            coupling=Linear(a=np.array([1.0])),
        )
    ]
    return NetworkSet(subnets=[sn]).configure()


MON_FIT = monitors.TemporalAverage(period=4.0)  # 250 Hz sampling
N_FIT_STEPS = 4000                              # 2.0 s @ dt=0.5 ms
X0_FIT = np.zeros((6, N_K_FIT, 1), dtype=np.float32)

TRUE_PSI = 0.85
TRUE_T0_MS = 75.0
TRUE_CV = 70.0 / TRUE_T0_MS

net_true = build_fit_robinson_net(psi=TRUE_PSI, t0_ms=TRUE_T0_MS)
print(available_fit_params(net_true, monitors=[MON_FIT]))

(t_obs, y_obs), = simulate(
    net_true,
    monitors=[MON_FIT],
    n_steps=N_FIT_STEPS,
    initial_states=[X0_FIT],
    seed=123,
    cubic_delays=True,
)

pipe = FeaturePipeline(
    ["welch_psd"],
    burn_in_ms=300.0,
    feature_params={"lo": 2.0, "hi": 35.0},
    fs=250.0,
    welch_nperseg=128,
    welch_noverlap=64,
    welch_log=True,
)
ft_targets = FeatureTarget.from_pipeline(pipe, (t_obs, y_obs), loss="mse", weights=1.0)
SIGMA_PSD = 0.12
rng_obs = np.random.default_rng(99)
ft_targets[0].target_value = ft_targets[0].target_value + rng_obs.normal(
    0.0, SIGMA_PSD, size=ft_targets[0].target_value.shape
)
M_BINS = int(ft_targets[0].target_value.size)
LOSS_SCALE = 0.5 * M_BINS / (SIGMA_PSD**2)

net_base = build_fit_robinson_net(psi=0.20, t0_ms=105.0)
prob = FitProblem(
    net_base,
    targets=ft_targets,
    params=[
        FitParameter("rob.psi", bounds=(-0.5, 1.10), initial=0.20),
        FitParameter("rob.intra.cv", bounds=(70.0 / 105.0, 70.0 / 45.0), initial=70.0 / 55.0),
    ],
    priors=[
        GaussianPrior("rob.psi", mean=0.70, std=0.50, weight=1e-4),
        GaussianPrior("rob.intra.cv", mean=1.00, std=0.40, weight=1e-4),
    ],
    monitors=[MON_FIT],
    n_steps=N_FIT_STEPS,
    initial_states=[X0_FIT],
    seed=123,
)

# 1. Global 8x8 sweep + score_sweep warm-start
psi_grid = np.linspace(-0.30, 1.00, 8, dtype=np.float32)
t0_grid = np.linspace(50.0, 100.0, 8, dtype=np.float32)
cv_grid = (70.0 / t0_grid).astype(np.float32)

sw_fit = sweep(
    net_base,
    n_steps=N_FIT_STEPS,
    grid=True,
    monitors=[MON_FIT],
    initial_states=[X0_FIT],
    seed=123,
    params={"rob.psi": psi_grid, "rob.intra.cv": cv_grid},
    device="cpu",
)
scored = prob.score_sweep(sw_fit, top_k=3)

# 2. Reverse-mode adjoint L-BFGS-B refinement
opt_path = []


def _record_step(_i, _loss, z_vec):
    d = prob.params_dict(z_vec)
    opt_path.append((float(d["rob.psi"][0]), 70.0 / float(d["rob.intra.cv"][0])))


d0 = prob.params_dict(scored["best_z"])
opt_path.append((float(d0["rob.psi"][0]), 70.0 / float(d0["rob.intra.cv"][0])))
res_map = ScipyOptimizer("L-BFGS-B", maxiter=25).run(prob, z0=scored["best_z"], callback=_record_step)

psi_hat = float(res_map.params["rob.psi"][0])
t0_hat = 70.0 / float(res_map.params["rob.intra.cv"][0])
assert abs(psi_hat - TRUE_PSI) < 0.08, f"psi fit error too large: {psi_hat}"
assert abs(t0_hat - TRUE_T0_MS) < 2.5, f"t0 fit error too large: {t0_hat}"

# 3. Mode-centered Stan Laplace uncertainty
lap = StanLaplaceSampler(num_draws=400, optimize=False, seed=7).sample(
    prob, z0=res_map.z, loss_scale=LOSS_SCALE
)
psi_draws = lap.draws_params["rob.psi"].ravel()
t0_draws = 70.0 / lap.draws_params["rob.intra.cv"].ravel()
print(
    f"Sweep warm-start loss={scored['best_loss']:.4f} -> MAP loss={res_map.loss:.4f} | "
    f"psi={psi_hat:.4f} ({psi_draws.mean():.3f}+/-{psi_draws.std():.3f}, true {TRUE_PSI}), "
    f"t0={t0_hat:.2f} ms ({t0_draws.mean():.2f}+/-{t0_draws.std():.2f} ms, true {TRUE_T0_MS})"
)

# Visualize landscape + posterior + recovered log-PSD fit with posterior predictive band
fig, (ax_l, ax_p) = plt.subplots(1, 2, figsize=(12.2, 4.6))

loss_2d = scored["losses"].reshape(len(psi_grid), len(t0_grid))
im = ax_l.contourf(t0_grid, psi_grid, np.log10(np.maximum(loss_2d, 1e-4)), levels=18, cmap="viridis")
fig.colorbar(im, ax=ax_l, label=r"$\log_{10}(\mathrm{Welch\ PSD\ MSE})$")
ax_l.scatter(t0_draws, psi_draws, s=14, color="#6baed6", alpha=0.40, label="Stan Laplace posterior")
path_arr = np.asarray(opt_path)
ax_l.plot(path_arr[:, 1], path_arr[:, 0], "o-", color="#d62728", lw=1.8, ms=4, label="Adjoint L-BFGS-B")
ax_l.scatter([TRUE_T0_MS], [TRUE_PSI], s=140, marker="*", color="#2ca02c", edgecolor="black", zorder=6, label="Ground truth")
ax_l.set_xlabel(r"Corticothalamic loop delay $t_0$ (ms)")
ax_l.set_ylabel(r"Direct feedback $\psi$")
ax_l.set_title("2-D Sweep Surface + Adjoint Refinement + Laplace")
ax_l.legend(loc="lower right", fontsize=8.5)

# Compare mode-averaged log-PSD curves in [2, 35] Hz
freqs_full = np.fft.rfftfreq(128, d=1.0 / 250.0)
band_mask = (freqs_full >= 2.0) & (freqs_full <= 35.0)
freqs_band = freqs_full[band_mask]
psd_obs_noisy = ft_targets[0].target_value.mean(axis=1)
psd_init = ft_targets[0].extract(prob.predict(prob.initial_z())[0]).mean(axis=1)
psd_map = ft_targets[0].extract(res_map.outputs[0]).mean(axis=1)

# Sample 24 posterior predictive spectra to display 5%-95% uncertainty band
ppc_curves = np.array([
    ft_targets[0].extract(prob.predict(lap.z[idx])[0]).mean(axis=1)
    for idx in np.linspace(0, len(lap.z) - 1, 24, dtype=int)
])
ax_p.fill_between(
    freqs_band,
    np.percentile(ppc_curves, 5, axis=0),
    np.percentile(ppc_curves, 95, axis=0),
    color="#d62728",
    alpha=0.22,
    label="5-95% Laplace predictive",
)
ax_p.plot(freqs_band, psd_obs_noisy, "o", ms=5, color="black", alpha=0.75, label="Noisy observed log-PSD")
ax_p.plot(freqs_band, psd_init, ":", lw=1.8, color="#7f7f7f", label=r"Initial ($\psi=0.20, t_0=55$ ms)")
ax_p.plot(freqs_band, psd_map, "-", lw=2.2, color="#d62728", label=rf"Adjoint MAP ($\psi={psi_hat:.2f}, t_0={t0_hat:.1f}$ ms)")
ax_p.set_xlabel("Frequency f (Hz)")
ax_p.set_ylabel("Mean log Welch PSD")
ax_p.set_title("Spectral Target Fit (Custom DDE Model)")
ax_p.legend(loc="lower left", fontsize=8.5)
ax_p.grid(True, alpha=0.25)

fig.tight_layout()
fig.savefig(_FIG_DIR / "custom_model_robinson_eeg_spectra.png", dpi=130, bbox_inches="tight")
plt.show()
