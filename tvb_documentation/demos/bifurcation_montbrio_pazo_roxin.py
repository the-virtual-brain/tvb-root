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
# # Phase-Plane & Bifurcation Analysis of the Montbrió–Pazó–Roxin (2015) Mean-Field Model
#
# Montbrió, Pazó, & Roxin (*Physical Review X* **5**, 021028, 2015) derived an
# **exact macroscopic firing-rate reduction** for an infinite all-to-all network
# of quadratic integrate-and-fire (QIF) neurons with Lorentzian-distributed
# excitabilities (center $\bar{\eta}$, half-width $\Delta$) and mean synaptic
# coupling $J$. Unlike heuristic firing-rate models, the reduced 2D ODE system
# (PRX Eq. 12a–12b) retains the exact population firing rate $r(t)$ and mean
# membrane potential $v(t)$:
#
# $$\dot{r} = \frac{\Delta}{\pi} + 2 r v, \qquad
#   \dot{v} = v^2 + \bar{\eta} + J r + I(t) - \pi^2 r^2.$$
#
# Under the dimensionless scaling of PRX Ref. [42],
# $\tilde{\eta} = \bar{\eta}/\Delta$, $\tilde{J} = J/\Delta^{1/2}$, and
# $(\tilde{r}, \tilde{v}) = (r, v)/\Delta^{1/2}$, setting $\tau = 1$ and
# $\Delta = 1$ in `tvb.simulator.models.MontbrioPazoRoxin` places $(r, v, \bar{\eta}, J)$
# directly in normalized units.
#
# In this notebook we use TVB's headless C++ AUTO2000 continuation engine
# (`tvb.simulator.bifurcation`) and exact forward-mode `Dual<double>` Jacobians
# (`_cpp.bifurcation.eval_node_jac`) to faithfully reproduce **Figure 1 (a–d)**,
# connect the bifurcation map to transient switching in **Figure 2**, generalize
# to heterogeneous synaptic weights in **Appendix E / Figure 9**, and hand the
# diagram off to TVB's interactive WASM widget and PGFPlots/TikZ exporter.
#
# **What you'll learn**
#
# - How to find and classify single-node equilibria with `bif.find_equilibria`
#   and interpret complex eigenvalues as macroscopic spike synchrony
# - How to trace 1D equilibrium branches (`bif.continue_equilibria`) and 2D
#   saddle-node loci with automatic cusp (`CP`) detection (`bif.continue_codim2`),
#   verifying machine-precision agreement with PRX's analytical formulas
# - How to extract exact saddle eigenvectors via `_cpp.bifurcation.eval_node_jac`
#   to compute the separatrix and basin of attraction of the high-activity focus
# - How to explain step-current latching (PRX Fig. 2) from the phase portrait and
#   continue custom ODE extensions (`bif.continue_custom`, PRX Appendix E / Fig. 9)
# - How to export publication-ready TikZ (`diag.to_tikz`) and standalone
#   interactive WASM HTML (`phase_plane(..., diagram=diag).to_standalone_html`)
#
# **Setup**: 1-node `MontbrioPazoRoxin` ($\tau=1, \Delta=1$), 1D & 2D AUTO2000
# continuation, $180 \times 180$ RK4 basin classification, PRX Fig. 2 step
# protocol, and custom Appendix E continuation for $\Gamma \in \{0, 1, 5\}$.

# %% [markdown]
# ## 1. Configuring `MontbrioPazoRoxin` & Finding Equilibria at $(\bar{\eta}=-5, J=15)$
#
# Let's import TVB's `MontbrioPazoRoxin` model, the headless bifurcation package
# `tvb.simulator.bifurcation`, the C++ Jacobian evaluator `_cpp.bifurcation`, and
# the interactive `phase_plane` constructor. We configure the model at the
# canonical bistable point $(\bar{\eta}/\Delta = -5,\; J/\Delta^{1/2} = 15,\; I = 0)$
# marked by the black triangle in PRX Figure 1(a).

# %%
import pathlib
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.plot.phase_plane import phase_plane

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

mpr = models.MontbrioPazoRoxin(
    tau=np.array([1.0]),
    Delta=np.array([1.0]),
    J=np.array([15.0]),
    eta=np.array([-5.0]),
    I=np.array([0.0]),
)
mpr.configure()

eqs = bif.find_equilibria(mpr)
print(f"Found {len(eqs)} equilibria at (eta/Delta = -5, J/Delta^(1/2) = 15, I = 0):")
print(f"{'Class':<15s} {'r*':>9s} {'v*':>10s} {'||f||':>10s}   Eigenvalues")
print("-" * 74)
for eq in eqs:
    eig_str = ", ".join(
        f"{ev.real:+.4f}{ev.imag:+.4f}i" if abs(ev.imag) > 1e-8 else f"{ev.real:+.4f}"
        for ev in eq.eigenvalues
    )
    print(
        f"{eq.stability:<15s} {eq.state[0]:9.5f} {eq.state[1]:10.5f} "
        f"{eq.residual_norm:10.2e}   [{eig_str}]"
    )

assert len(eqs) == 3
eq_by_class = {eq.stability: eq for eq in eqs}
assert set(eq_by_class.keys()) == {"stable_node", "saddle", "stable_focus"}

# %% [markdown]
# At $(\bar{\eta} = -5, J = 15)$, `bif.find_equilibria` recovers all three
# coexisting fixed points to machine precision:
#
# - **Low-activity stable node** ($r^* \approx 0.0811,\; v^* \approx -1.9616$):
#   two negative real eigenvalues ($\lambda \approx -2.45, -5.40$) giving
#   overdamped relaxation to the asynchronous resting state.
# - **Saddle point** ($r^* \approx 0.4730,\; v^* \approx -0.3365$): one positive
#   and one negative real eigenvalue ($\lambda \approx +1.64, -2.99$), whose
#   stable manifold forms the threshold (separatrix) dividing the two attractors.
# - **High-activity stable focus** ($r^* \approx 1.0306,\; v^* \approx -0.1544$):
#   a complex-conjugate pair ($\lambda \approx -0.309 \pm 3.319 i$). Because
#   $r$ and $v$ are coupled through the exact Lorentzian order parameter, these
#   damped macroscopic oscillations reflect **transient spike synchrony** in the
#   underlying QIF network—a phenomenon absent in standard Wilson–Cowan rate
#   equations without auxiliary delays or inhibitory populations.

# %% [markdown]
# ## 2. 1D Equilibrium Continuation at $J/\Delta^{1/2} = 15$ (PRX Fig. 1b, c) & Analytical Check
#
# Next we sweep $\bar{\eta}/\Delta \in [-10, 0]$ at fixed $J/\Delta^{1/2} = 15$
# using `bif.continue_equilibria`. Along the resulting S-shaped equilibrium
# curve, AUTO2000 automatically detects both saddle-node (limit-point, `LP`)
# bifurcations.
#
# From the caption of PRX Figure 1, the exact saddle-node locus is parameterized
# by the equilibrium firing rate $r > 0$ as
#
# $$\bar{\eta}_{\text{SN}}(r) = -\pi^2 r^2 - \frac{3\Delta^2}{(2\pi r)^2}, \qquad
#   J_{\text{SN}}(r) = 2\pi^2 r + \frac{\Delta^2}{2\pi^2 r^3}.$$
#
# Furthermore, the Jacobian of Eq. (12) is
# $A = \begin{pmatrix} 2v & 2r \\ J - 2\pi^2 r & 2v \end{pmatrix}$,
# whose discriminant is $\mathrm{tr}(A)^2 - 4\det(A) = 8 r (J - 2\pi^2 r)$.
# Eigenvalues therefore switch between real (node) and complex conjugate (focus)
# precisely at $r_f = J/(2\pi^2)$, yielding the exact focus–node boundary
#
# $$\bar{\eta}_f(J) = -\left(\frac{J}{2\pi}\right)^2 - \left(\frac{\pi\Delta}{J}\right)^2.$$

# %%
ep = bif.continue_equilibria(
    mpr,
    "eta",
    lim=(-10.0, 0.0),
    ds=0.02,
    dsmax=0.08,
    nmx=600,
    epsl=1e-8,
    epsu=1e-8,
    epss=1e-7,
)
lps = sorted(ep.special_points("LP"), key=lambda sp: sp.param1)
assert len(lps) == 2

def analytical_sn_locus(r, Delta=1.0):
    """Exact parametric saddle-node curve (eta_SN, J_SN) from PRX Fig. 1."""
    eta_sn = -(np.pi ** 2) * (r ** 2) - 3.0 * (Delta ** 2) / ((2.0 * np.pi * r) ** 2)
    J_sn = 2.0 * (np.pi ** 2) * r + (Delta ** 2) / (2.0 * (np.pi ** 2) * (r ** 3))
    return eta_sn, J_sn

def analytical_focus_node_eta(J, Delta=1.0):
    """Exact focus-node boundary eta_f(J) where tr(A)^2 - 4 det(A) = 0."""
    return -((J / (2.0 * np.pi)) ** 2) - ((np.pi * Delta / J) ** 2)

print(f"1D equilibrium branch: {len(ep)} continuation points, {len(lps)} LP folds")
max_lp_err = 0.0
for idx, sp in enumerate(lps, 1):
    r_lp, v_lp = sp.state[0], sp.state[1]
    eta_an, J_an = analytical_sn_locus(r_lp, Delta=1.0)
    err_eta = abs(sp.param1 - eta_an)
    err_J = abs(15.0 - J_an)
    max_lp_err = max(max_lp_err, err_eta, err_J)
    print(
        f"  LP{idx}: eta = {sp.param1:+.8f} (analytical {eta_an:+.8f}, err = {err_eta:.2e}) | "
        f"J_an(r) = {J_an:.8f} (err = {err_J:.2e}) | r* = {r_lp:.5f}, v* = {v_lp:.5f}"
    )

assert max_lp_err < 1e-5, f"LP mismatch too large: {max_lp_err}"

# Verify real-vs-complex eigenvalue transition along the 1D branch at J = 15
eta_f_15 = analytical_focus_node_eta(15.0, Delta=1.0)
r_f_15 = 15.0 / (2.0 * np.pi ** 2)
has_imag = np.array([np.any(np.abs(ev.imag) > 1e-8) for ev in ep.eigenvalues])
trans_idx = np.where(np.diff(has_imag.astype(int)) != 0)[0]
print(f"\nAnalytical focus-node transition at J = 15: eta_f = {eta_f_15:.6f} (r_f = {r_f_15:.5f})")
for idx in trans_idx:
    print(
        f"  Branch imag-eigenvalue switch bracketed by "
        f"eta in [{min(ep.param1[idx], ep.param1[idx+1]):.5f}, "
        f"{max(ep.param1[idx], ep.param1[idx+1]):.5f}], "
        f"r in [{min(ep.u[idx, 0], ep.u[idx+1, 0]):.5f}, "
        f"{max(ep.u[idx, 0], ep.u[idx+1, 0]):.5f}]"
    )

# %% [markdown]
# Both saddle-node folds (`LP1` at $\bar{\eta} \approx -5.74353$ and `LP2` at
# $\bar{\eta} \approx -3.13613$) match PRX's analytical expressions to
# $\sim 10^{-9}$. Notice also a subtle geometric fact at $J = 15$: the
# focus–node transition $\bar{\eta}_f \approx -5.74318$ ($r_f \approx 0.7599$)
# sits **just** inside the upper branch right next to the left fold
# $\bar{\eta}_{\text{SN},1} \approx -5.74353$ ($r_{\text{SN},1} \approx 0.7539$).
# Thus practically the entire upper stable branch is a **stable focus**, while
# the entire lower stable branch ($r < 0.1626 \ll r_f$) is a **stable node**.

# %% [markdown]
# ## 3. 2-Parameter Codimension-2 Continuation in $(\bar{\eta}/\Delta,\; J/\Delta^{1/2})$ (PRX Fig. 1a)
#
# Starting directly from `lps[0]`, `bif.continue_codim2` traces the full
# saddle-node (`LP2`) bistability wedge across
# $(\bar{\eta}/\Delta,\; J/\Delta^{1/2}) \in [-12, 0] \times [0, 22]$ and locates
# the codimension-2 **cusp bifurcation (`CP`)** automatically.
#
# Analytically, setting $dJ_{\text{SN}}/dr = 0$ gives the cusp firing rate
# $r_c = (3 / (4\pi^4))^{1/4}\Delta^{1/2}$ and exact cusp coordinates:
#
# $$\frac{\bar{\eta}_c}{\Delta} = -\sqrt{3} \approx -1.73205, \qquad
#   \frac{J_c}{\Delta^{1/2}} = \frac{4}{3}(12)^{1/4}\pi \approx 7.79622.$$

# %%
lp2 = bif.continue_codim2(
    mpr,
    lps[0],
    ("eta", "J"),
    lim=((-12.0, 0.0), (0.0, 22.0)),
    ds=0.02,
    dsmax=0.1,
    nmx=600,
    epsl=1e-8,
    epsu=1e-8,
    epss=1e-7,
)
cps = lp2.special_points("CP")
assert len(cps) == 1
cp = cps[0]

eta_c_an = -np.sqrt(3.0)
J_c_an = (4.0 / 3.0) * (12.0 ** 0.25) * np.pi
err_cp_eta = abs(cp.param1 - eta_c_an)
err_cp_J = abs(cp.param2 - J_c_an)

# Verify the entire 2D AUTO2000 LP2 curve against PRX's parametric saddle-node formula
eta_lp2_an, J_lp2_an = analytical_sn_locus(lp2.u[:, 0], Delta=1.0)
max_lp2_eta_err = float(np.max(np.abs(lp2.param1 - eta_lp2_an)))
max_lp2_J_err = float(np.max(np.abs(lp2.param2 - J_lp2_an)))

print(f"2D LP2 continuation: {len(lp2)} points, detected codim-2 point: {cp.kind}")
print(f"  Cusp eta_c: AUTO2000 = {cp.param1:.10f}, exact = {eta_c_an:.10f}, err = {err_cp_eta:.2e}")
print(f"  Cusp J_c  : AUTO2000 = {cp.param2:.10f}, exact = {J_c_an:.10f}, err = {err_cp_J:.2e}")
print(
    f"  Full LP2 wedge max error ({len(lp2)} pts): "
    f"|d eta| = {max_lp2_eta_err:.2e}, |d J| = {max_lp2_J_err:.2e}"
)

assert err_cp_eta < 1e-5 and err_cp_J < 1e-5
assert max_lp2_eta_err < 1e-5 and max_lp2_J_err < 1e-5

# %% [markdown]
# AUTO2000 recovers the codimension-2 cusp to $\sim 10^{-12}$ and matches the
# analytical saddle-node boundary across all 360+ points of the bistability
# wedge to better than $10^{-8}$.

# %% [markdown]
# ## 4. Phase Portrait, Separatrix & Focus Basin (PRX Fig. 1d) + Full 4-Panel Figure Reproduction
#
# To reproduce PRX Figure 1(d) at the bistable triangle $(\bar{\eta} = -5, J = 15)$:
#
# 1. We evaluate the exact C++ `Dual<double>` Jacobian at the saddle equilibrium
#    via `_cpp.bifurcation.eval_node_jac` and extract its stable eigenvector
#    ($\lambda_s \approx -2.988 < 0$).
# 2. We integrate **backward in time** from $\pm\varepsilon\,\mathbf{e}_s$ around
#    the saddle to trace both branches of the exact **stable manifold
#    (separatrix)**—which wrap around the high-activity focus to form a teardrop
#    basin boundary meeting $r = 0$.
# 3. We classify a $180 \times 180$ grid of initial conditions over
#    $(r, v) \in [0, 2] \times [-2, 1.5]$ via vectorized RK4 to shade the
#    **basin of attraction of the stable focus** in light gray, and overlay
#    representative trajectories with directional arrowheads.
#
# Putting Panels **(a)**, **(b)**, **(c)**, and **(d)** together reproduces
# Montbrió, Pazó, & Roxin (2015) **Figure 1** in full, saved to
# `figures/bifurcation_montbrio_pazo_roxin.png`.

# %%
node_eq = eq_by_class["stable_node"]
saddle_eq = eq_by_class["saddle"]
focus_eq = eq_by_class["stable_focus"]

# Exact forward-mode Dual<double> Jacobian at the saddle
mpr_info = _cpp.bifurcation.model_info("MontbrioPazoRoxin")
pvec_mpr = np.array(
    [float(np.asarray(getattr(mpr, pname)).ravel()[0]) for pname in mpr_info["parm_names"]],
    dtype=np.float64,
)
f_sad, J_sad, _ = _cpp.bifurcation.eval_node_jac("MontbrioPazoRoxin", saddle_eq.state, pvec_mpr)
assert np.linalg.norm(f_sad) < 1e-12

eigvals_sad, eigvecs_sad = np.linalg.eig(J_sad)
v_stable = eigvecs_sad[:, int(np.argmin(eigvals_sad.real))].real
v_stable /= np.linalg.norm(v_stable)
print(f"Saddle stable eigenvalue: {eigvals_sad.real.min():.6f}, unit eigenvector: {np.round(v_stable, 5)}")

def mpr_rhs(r, v, eta=-5.0, J=15.0, Delta=1.0, I=0.0):
    dr = Delta / np.pi + 2.0 * r * v
    dv = v * v + eta + J * r + I - (np.pi ** 2) * (r ** 2)
    return dr, dv

def rk4_step(r, v, dt, eta=-5.0, J=15.0, Delta=1.0, I=0.0):
    k1r, k1v = mpr_rhs(r, v, eta, J, Delta, I)
    k2r, k2v = mpr_rhs(r + 0.5 * dt * k1r, v + 0.5 * dt * k1v, eta, J, Delta, I)
    k3r, k3v = mpr_rhs(r + 0.5 * dt * k2r, v + 0.5 * dt * k2v, eta, J, Delta, I)
    k4r, k4v = mpr_rhs(r + dt * k3r, v + dt * k3v, eta, J, Delta, I)
    return (
        r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r),
        v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
    )

def integrate_trajectory(r0, v0, dt=0.002, n_steps=4000, eta=-5.0, J=15.0, Delta=1.0, I=0.0, clip_box=None):
    r, v = float(r0), float(v0)
    pts = [(r, v)]
    for _ in range(n_steps):
        r, v = rk4_step(r, v, dt, eta=eta, J=J, Delta=Delta, I=I)
        pts.append((r, v))
        if clip_box is not None:
            rmin, rmax, vmin, vmax = clip_box
            if r < rmin or r > rmax or v < vmin or v > vmax:
                break
    return np.asarray(pts, dtype=np.float64)

# Trace both branches of the saddle stable manifold (separatrix) backward in time
sep_branches = []
for sign in (+1.0, -1.0):
    r_init = saddle_eq.state[0] + sign * 1e-4 * v_stable[0]
    v_init = saddle_eq.state[1] + sign * 1e-4 * v_stable[1]
    branch_pts = integrate_trajectory(
        r_init, v_init, dt=-0.001, n_steps=12000, clip_box=(0.0, 2.5, -2.5, 2.5)
    )
    sep_branches.append(np.vstack([saddle_eq.state[None, :], branch_pts]))

# Vectorized RK4 basin-of-attraction classification on a 180 x 180 grid
nr_grid, nv_grid = 180, 180
r_lin = np.linspace(0.002, 2.0, nr_grid)
v_lin = np.linspace(-2.0, 1.5, nv_grid)
rr, vv = np.meshgrid(r_lin, v_lin)
r_cur, v_cur = rr.copy(), vv.copy()
for _ in range(1500):
    r_cur, v_cur = rk4_step(r_cur, v_cur, dt=0.004)
    r_cur = np.maximum(r_cur, 1e-9)

d_focus = np.hypot(r_cur - focus_eq.state[0], v_cur - focus_eq.state[1])
d_node = np.hypot(r_cur - node_eq.state[0], v_cur - node_eq.state[1])
focus_basin_mask = (d_focus < d_node).astype(np.float64)
print(f"Focus basin area fraction in [0, 2] x [-2, 1.5]: {focus_basin_mask.mean():.3f}")

# %% [markdown]
# Now let's assemble the complete 4-panel reproduction of **Montbrió, Pazó, &
# Roxin (2015) Figure 1 (a–d)** and save it to
# `figures/bifurcation_montbrio_pazo_roxin.png`.

# %%
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
})

fig = plt.figure(figsize=(14.2, 5.6), constrained_layout=False)
gs = gridspec.GridSpec(
    2, 3, figure=fig,
    width_ratios=[1.18, 1.02, 1.18],
    height_ratios=[1.0, 1.0],
    left=0.055, right=0.985, bottom=0.11, top=0.885,
    wspace=0.31, hspace=0.22,
)

ax_a = fig.add_subplot(gs[:, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 1], sharex=ax_b)
ax_d = fig.add_subplot(gs[:, 2])

# ---------------------------------------------------------------------------
# Panel (a): 2D Phase Diagram in (eta/Delta, J/Delta^(1/2))
# ---------------------------------------------------------------------------
# Build exact background shading (white = stable node, gray = stable focus, cyan = bistability)
J_bg = np.linspace(1e-3, 22.0, 600)
eta_f_bg = analytical_focus_node_eta(J_bg, Delta=1.0)

# Extract left/right SN branches from AUTO2000 LP2 (split at the cusp CP)
cp_idx = int(np.argmin(lp2.param2))
branch_1_eta, branch_1_J = lp2.param1[: cp_idx + 1], lp2.param2[: cp_idx + 1]
branch_2_eta, branch_2_J = lp2.param1[cp_idx:], lp2.param2[cp_idx:]
# Determine which branch is left (more negative eta) vs right (less negative eta)
if np.median(branch_1_eta) < np.median(branch_2_eta):
    eta_sn_L, J_sn_L = branch_1_eta, branch_1_J
    eta_sn_R, J_sn_R = branch_2_eta, branch_2_J
else:
    eta_sn_L, J_sn_L = branch_2_eta, branch_2_J
    eta_sn_R, J_sn_R = branch_1_eta, branch_1_J

order_L = np.argsort(J_sn_L)
order_R = np.argsort(J_sn_R)
J_sn_L, eta_sn_L = J_sn_L[order_L], eta_sn_L[order_L]
J_sn_R, eta_sn_R = J_sn_R[order_R], eta_sn_R[order_R]

# Focus region lies to the right of max(eta_f(J), eta_sn_R(J)) for J >= J_c, and right of eta_f(J) for J < J_c
eta_focus_left = eta_f_bg.copy()
above_cusp = J_bg >= cp.param2
eta_sn_R_interp = np.interp(J_bg[above_cusp], J_sn_R, eta_sn_R)
eta_focus_left[above_cusp] = np.maximum(eta_focus_left[above_cusp], eta_sn_R_interp)

ax_a.fill_betweenx(
    J_bg, np.clip(eta_focus_left, -12.0, 0.0), 0.0,
    color="#d4d7dc", alpha=0.85, zorder=1, label="Stable focus",
)

# Cyan bistability wedge bounded by AUTO2000 LP2
J_wedge = np.linspace(cp.param2, 22.0, 400)
eta_w_L = np.interp(J_wedge, J_sn_L, eta_sn_L)
eta_w_R = np.interp(J_wedge, J_sn_R, eta_sn_R)
ax_a.fill_betweenx(
    J_wedge, np.maximum(eta_w_L, -12.0), eta_w_R,
    color="#7ad7f0", alpha=0.88, zorder=2, label="Bistability",
)

# AUTO2000 LP2 curve & dashed focus-node boundary
ax_a.plot(lp2.param1, lp2.param2, color="#0b3c5d", lw=2.0, zorder=4, label="Saddle-node (AUTO2000 LP2)")
# Draw dashed focus-node curve cleanly up to where it enters the wedge (and lightly inside)
below_enter = np.ones_like(J_bg, dtype=bool)
below_enter[above_cusp] = eta_f_bg[above_cusp] >= eta_sn_R_interp - 0.02
ax_a.plot(eta_f_bg[below_enter], J_bg[below_enter], color="#333333", ls="--", lw=1.45, zorder=5, label=r"Focus–node $\bar{\eta}_f$")
ax_a.plot(eta_f_bg[~below_enter], J_bg[~below_enter], color="#555555", ls=":", lw=1.1, alpha=0.7, zorder=3)

# Horizontal slice for panels (b, c) at J = 15
ax_a.hlines(15.0, -10.0, 0.0, colors="#555555", linestyles=":", lw=1.15, zorder=4)
ax_a.text(-9.8, 15.45, r"$J/\Delta^{1/2}=15$ (b, c)", fontsize=8.2, color="#333333", zorder=6)

# Cusp CP marker and PRX Fig. 1(d) triangle at (-5, 15)
ax_a.plot(cp.param1, cp.param2, "o", ms=5.5, mfc="white", mec="#0b3c5d", mew=1.6, zorder=6)
ax_a.annotate(
    "CP",
    xy=(cp.param1, cp.param2),
    xytext=(-3.45, 7.25),
    fontsize=8.8,
    fontweight="bold",
    color="#0b3c5d",
    arrowprops=dict(arrowstyle="->", color="#0b3c5d", lw=0.9, shrinkA=1, shrinkB=3),
    zorder=7,
)
ax_a.plot(-5.0, 15.0, "^", ms=8.0, color="black", zorder=7)

# Clean region annotations
ax_a.text(-10.8, 6.2, "Stable\nnode", fontsize=9.5, color="#222222", ha="left", va="center")
ax_a.text(-1.85, 18.2, "Stable\nfocus", fontsize=9.5, color="#222222", ha="center", va="center")
ax_a.text(-6.35, 19.4, "Bistability", fontsize=9.4, fontweight="bold", color="#073b4c", ha="center", va="center")

ax_a.set_xlim(-12.0, 0.0)
ax_a.set_ylim(0.0, 22.0)
ax_a.set_xlabel(r"$\bar{\eta}/\Delta$")
ax_a.set_ylabel(r"$J/\Delta^{1/2}$")
ax_a.set_title("(a) 2D Phase Diagram", loc="left", fontweight="bold")
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# ---------------------------------------------------------------------------
# Panels (b) and (c): 1D Bifurcation Diagrams at J/Delta^(1/2) = 15
# ---------------------------------------------------------------------------
def plot_1d_branch_segments(ax, branch, col_idx):
    """Plot stable (solid) and unstable (dashed) segments of a 1D AUTO2000 branch."""
    stab = branch.stable
    eta_vals = branch.param1
    y_vals = branch.u[:, col_idx]
    changes = np.where(np.diff(stab.astype(int)) != 0)[0] + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes + 1, [len(stab)]])
    added_s, added_u = False, False
    for s_idx, e_idx in zip(starts, ends):
        e_clamped = min(e_idx, len(stab))
        is_s = bool(stab[s_idx])
        if is_s:
            lbl = "Stable equilibrium" if not added_s else None
            added_s = True
            ax.plot(eta_vals[s_idx:e_clamped], y_vals[s_idx:e_clamped], color="#0b3c5d", lw=2.1, ls="-", label=lbl, zorder=3)
        else:
            lbl = "Unstable saddle" if not added_u else None
            added_u = True
            ax.plot(eta_vals[s_idx:e_clamped], y_vals[s_idx:e_clamped], color="#c0392b", lw=1.7, ls="--", label=lbl, zorder=2)

# Shade bistable interval in (b) and (c)
eta_lp_lo, eta_lp_hi = lps[0].param1, lps[1].param1
for ax_bc in (ax_b, ax_c):
    ax_bc.axvspan(eta_lp_lo, eta_lp_hi, color="#7ad7f0", alpha=0.22, zorder=0)
    ax_bc.axvline(-5.0, color="#666666", ls=":", lw=1.0, zorder=1)
    ax_bc.spines["top"].set_visible(False)
    ax_bc.spines["right"].set_visible(False)

plot_1d_branch_segments(ax_b, ep, 0)
plot_1d_branch_segments(ax_c, ep, 1)

# LP markers on (b) and (c)
for idx_lp, sp in enumerate(lps):
    lbl_lp = "Saddle-node (LP)" if idx_lp == 0 else None
    ax_b.plot(sp.param1, sp.state[0], "o", ms=5.5, mfc="white", mec="#0b3c5d", mew=1.5, zorder=5, label=lbl_lp)
    ax_c.plot(sp.param1, sp.state[1], "o", ms=5.5, mfc="white", mec="#0b3c5d", mew=1.5, zorder=5)

# Equilibrium markers at eta = -5
for eq in eqs:
    if eq.stable:
        ax_b.plot(-5.0, eq.state[0], "o", ms=4.5, color="black", zorder=6)
        ax_c.plot(-5.0, eq.state[1], "o", ms=4.5, color="black", zorder=6)
    else:
        ax_b.plot(-5.0, eq.state[0], "D", ms=4.5, mfc="white", mec="#c0392b", mew=1.3, zorder=6)
        ax_c.plot(-5.0, eq.state[1], "D", ms=4.5, mfc="white", mec="#c0392b", mew=1.3, zorder=6)

ax_b.plot(-5.0, 0.0, "^", ms=7.2, color="black", clip_on=False, zorder=8)
ax_b.set_xlim(-10.0, 0.0)
ax_b.set_ylim(0.0, 1.8)
ax_b.set_ylabel(r"$r/\Delta^{1/2}$")
ax_b.set_title(r"(b) Firing Rate ($J/\Delta^{1/2}=15$)", loc="left", fontweight="bold")
ax_b.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd")
plt.setp(ax_b.get_xticklabels(), visible=False)

ax_c.set_xlim(-10.0, 0.0)
ax_c.set_ylim(-3.2, 0.25)
ax_c.set_xlabel(r"$\bar{\eta}/\Delta$")
ax_c.set_ylabel(r"$v/\Delta^{1/2}$")
ax_c.set_title("(c) Mean Membrane Potential", loc="left", fontweight="bold")

# ---------------------------------------------------------------------------
# Panel (d): Phase Portrait at (-5, 15) with Focus Basin & Exact Separatrix
# ---------------------------------------------------------------------------
ax_d.contourf(
    rr, vv, focus_basin_mask,
    levels=[-0.5, 0.5, 1.5],
    colors=["#ffffff", "#d9dde2"],
    zorder=0,
)

# Exact stable manifold (separatrix) of the saddle
for idx_s, sb in enumerate(sep_branches):
    ax_d.plot(
        sb[:, 0], sb[:, 1],
        color="#1b263b", lw=2.0, zorder=4,
        label="Separatrix ($W^s$)" if idx_s == 0 else None,
    )

# Representative trajectories with directional arrowheads
def draw_traj_with_arrows(ax, pts, color, arrow_fracs=(0.18, 0.52), lw=1.15):
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=0.9, zorder=3)
    # Place arrows along arc-length indices inside visible box
    vis = (pts[:, 0] >= 0.03) & (pts[:, 0] <= 1.97) & (pts[:, 1] >= -1.97) & (pts[:, 1] <= 1.47)
    vis_idx = np.flatnonzero(vis)
    if vis_idx.size < 20:
        return
    for frac in arrow_fracs:
        k = int(vis_idx[min(int(frac * vis_idx.size), vis_idx.size - 6)])
        ax.annotate(
            "",
            xy=(pts[k + 4, 0], pts[k + 4, 1]),
            xytext=(pts[k, 0], pts[k, 1]),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=10),
            zorder=5,
        )

focus_inits = [
    (0.45, 0.50),
    (1.38, 0.85),
    (1.62, -0.55),
    (0.62, -0.15),
]
for r0, v0 in focus_inits:
    tr = integrate_trajectory(r0, v0, dt=0.002, n_steps=6500)
    assert np.hypot(tr[-1, 0] - focus_eq.state[0], tr[-1, 1] - focus_eq.state[1]) < 0.08
    draw_traj_with_arrows(ax_d, tr, color="#1f6f8b", arrow_fracs=(0.03, 0.12), lw=1.15)

node_inits = [
    (0.06, 0.75),
    (0.55, 1.25),
    (0.22, 0.35),
    (0.55, -1.65),
    (1.85, -1.55),
    (1.88, 0.65),
]
for r0, v0 in node_inits:
    tr = integrate_trajectory(r0, v0, dt=0.002, n_steps=4500)
    assert np.hypot(tr[-1, 0] - node_eq.state[0], tr[-1, 1] - node_eq.state[1]) < 0.05
    draw_traj_with_arrows(ax_d, tr, color="#7f5539", arrow_fracs=(0.04, 0.15), lw=1.1)

# Equilibria markers matching PRX Fig. 1(d)
ax_d.plot(node_eq.state[0], node_eq.state[1], "o", ms=7.2, color="black", zorder=7)
ax_d.plot(focus_eq.state[0], focus_eq.state[1], "o", ms=7.2, color="black", zorder=7)
ax_d.plot(saddle_eq.state[0], saddle_eq.state[1], "D", ms=6.8, mfc="white", mec="#c0392b", mew=1.8, zorder=7)

ax_d.annotate("Node", xy=(node_eq.state[0], node_eq.state[1]), xytext=(0.24, -1.92), fontsize=8.6, fontweight="bold")
ax_d.annotate(
    "Focus",
    xy=(focus_eq.state[0], focus_eq.state[1]),
    xytext=(1.08, 0.42),
    fontsize=8.6,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8, shrinkA=1, shrinkB=5),
    zorder=8,
)
ax_d.annotate("Saddle", xy=(saddle_eq.state[0], saddle_eq.state[1]), xytext=(0.14, -0.68), fontsize=8.6, color="#c0392b", fontweight="bold",
              arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.85, shrinkA=1, shrinkB=4))

legend_handles_d = [
    Patch(facecolor="#d9dde2", edgecolor="#888888", label="Focus basin"),
    Line2D([0], [0], color="#1b263b", lw=2.0, label=r"Separatrix ($W^s$)"),
    Line2D([0], [0], marker="o", color="none", mfc="black", mec="black", ms=6.0, label="Stable node / focus"),
    Line2D([0], [0], marker="D", color="none", mfc="white", mec="#c0392b", mew=1.6, ms=5.8, label="Saddle"),
]
ax_d.legend(handles=legend_handles_d, loc="upper right", frameon=True, framealpha=0.93, edgecolor="#dddddd")

ax_d.set_xlim(0.0, 2.0)
ax_d.set_ylim(-2.0, 1.5)
ax_d.set_xlabel(r"$r/\Delta^{1/2}$")
ax_d.set_ylabel(r"$v/\Delta^{1/2}$")
ax_d.set_title(r"(d) Phase Portrait ($\bar{\eta}=-5, J=15$)", loc="left", fontweight="bold")
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)

fig.suptitle(
    "Montbrió–Pazó–Roxin (2015) PRX Fig. 1 Reproduction via TVB AUTO2000 & Dual Jacobians",
    fontsize=12.2, fontweight="bold", y=0.985,
)

fig_path = _FIG_DIR / "bifurcation_montbrio_pazo_roxin.png"
fig.savefig(fig_path, dpi=180)
print(f"Saved 4-panel PRX Fig. 1 reproduction to {fig_path}")
plt.show()

# %% [markdown]
# ## 5. Transient Switching (PRX Fig. 2) & Heterogeneous Synaptic Weights (PRX Fig. 9)
#
# ### 5A. Step-Current Latching Predicted by the Bifurcation Map (PRX Fig. 2a, c, g)
#
# Because the external current $I(t)$ enters Eq. (12b) additively with
# $\bar{\eta}$, a transient step current $I(t) = 3$ for $0 \le t \le 30$ shifts
# the effective excitability horizontally from $\bar{\eta} = -5$ (inside the
# bistable wedge) to $\bar{\eta} + I = -2$ (to the right of the upper fold
# $\bar{\eta}_{\text{SN},2} \approx -3.136$, where only the high-activity
# stable focus exists).
#
# Starting from the low-activity resting node at $t = -10$, the trajectory is
# propelled across the $I = 0$ separatrix and spirals into the driven focus with
# pronounced damped oscillations (transient spike synchrony). When $I(t)$ returns
# to $0$ at $t = 30$, the state sits **deep inside the gray focus basin**, so the
# network **latches** permanently onto the high-activity focus (persistent
# working-memory state) after another damped oscillatory transient!

# %%
dt_sim = 0.002
t_sim = np.arange(-10.0, 50.0, dt_sim)
I_sim = np.where((t_sim >= 0.0) & (t_sim <= 30.0), 3.0, 0.0)
r_sim = np.empty_like(t_sim)
v_sim = np.empty_like(t_sim)

r_st, v_st = float(node_eq.state[0]), float(node_eq.state[1])
for i in range(t_sim.size):
    r_sim[i], v_sim[i] = r_st, v_st
    r_st, v_st = rk4_step(r_st, v_st, dt_sim, eta=-5.0, J=15.0, Delta=1.0, I=float(I_sim[i]))

# Verify persistent latching to the high-activity focus after I returns to 0
assert abs(r_sim[-1] - focus_eq.state[0]) < 1e-2
assert abs(v_sim[-1] - focus_eq.state[1]) < 1e-2
print(
    f"PRX Fig. 2 step switching: start r = {r_sim[0]:.4f} (node), "
    f"transient peak r = {r_sim.max():.4f}, "
    f"end r = {r_sim[-1]:.4f} (focus r* = {focus_eq.state[0]:.4f})"
)

fig2 = plt.figure(figsize=(11.5, 4.5))
gs2 = gridspec.GridSpec(
    3, 2, figure=fig2,
    width_ratios=[1.25, 1.0],
    height_ratios=[1.0, 1.0, 0.55],
    left=0.07, right=0.98, bottom=0.13, top=0.91,
    hspace=0.16, wspace=0.28,
)
ax2_r = fig2.add_subplot(gs2[0, 0])
ax2_v = fig2.add_subplot(gs2[1, 0], sharex=ax2_r)
ax2_i = fig2.add_subplot(gs2[2, 0], sharex=ax2_r)
ax2_pp = fig2.add_subplot(gs2[:, 1])

for ax_ts in (ax2_r, ax2_v, ax2_i):
    ax_ts.axvspan(0.0, 30.0, color="#fde68a", alpha=0.45, zorder=0)
    ax_ts.spines["top"].set_visible(False)
    ax_ts.spines["right"].set_visible(False)

ax2_r.plot(t_sim, r_sim, color="#0b3c5d", lw=1.8)
ax2_r.axhline(focus_eq.state[0], color="#888888", ls=":", lw=1.0)
ax2_r.set_ylabel(r"$r(t)$")
ax2_r.set_title("PRX Fig. 2 Step-Current Switching & Latching", loc="left", fontweight="bold")
plt.setp(ax2_r.get_xticklabels(), visible=False)

ax2_v.plot(t_sim, v_sim, color="#1f6f8b", lw=1.8)
ax2_v.axhline(focus_eq.state[1], color="#888888", ls=":", lw=1.0)
ax2_v.set_ylabel(r"$v(t)$")
plt.setp(ax2_v.get_xticklabels(), visible=False)

ax2_i.plot(t_sim, I_sim, color="#c0392b", lw=1.8)
ax2_i.set_ylabel(r"$I(t)$")
ax2_i.set_xlabel(r"Time $t/\tau$")
ax2_i.set_ylim(-0.4, 3.6)
ax2_i.set_xlim(-10.0, 50.0)

# Overlay trajectory on the I = 0 phase plane (focus basin + separatrix)
ax2_pp.contourf(rr, vv, focus_basin_mask, levels=[-0.5, 0.5, 1.5], colors=["#ffffff", "#d9dde2"], zorder=0)
for sb in sep_branches:
    ax2_pp.plot(sb[:, 0], sb[:, 1], color="#1b263b", lw=1.6, ls="--", zorder=2)

mask_on = (t_sim >= 0.0) & (t_sim <= 30.0)
mask_off = t_sim >= 30.0
ax2_pp.plot(r_sim[mask_on], v_sim[mask_on], color="#d97706", lw=1.7, label=r"During pulse ($I=3$)", zorder=4)
ax2_pp.plot(r_sim[mask_off], v_sim[mask_off], color="#0b3c5d", lw=1.7, label=r"Post-pulse latching ($I=0$)", zorder=5)
ax2_pp.plot(node_eq.state[0], node_eq.state[1], "o", ms=6.5, color="black", zorder=6)
ax2_pp.plot(focus_eq.state[0], focus_eq.state[1], "o", ms=6.5, color="black", zorder=6)
ax2_pp.plot(saddle_eq.state[0], saddle_eq.state[1], "D", ms=6.0, mfc="white", mec="#c0392b", mew=1.6, zorder=6)

ax2_pp.set_xlim(0.0, 3.0)
ax2_pp.set_ylim(-2.1, 1.6)
ax2_pp.set_xlabel(r"$r/\Delta^{1/2}$")
ax2_pp.set_ylabel(r"$v/\Delta^{1/2}$")
ax2_pp.set_title("Phase-Plane Trajectory vs $I=0$ Basin", loc="left", fontweight="bold")
ax2_pp.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#dddddd")
ax2_pp.spines["top"].set_visible(False)
ax2_pp.spines["right"].set_visible(False)

plt.show()

# %% [markdown]
# ### 5B. Heterogeneous Synaptic Weights via `bif.continue_custom` (PRX Appendix E / Fig. 9)
#
# What if synaptic weights are also Lorentzian-distributed around mean $J$ with
# half-width $\Gamma$? Because independent Cauchy distributions add their scale
# parameters ($\Delta_{\text{eff}} = \Delta + \Gamma r$), PRX Appendix E Eq. (E1)
# adds a linear term $\frac{\Gamma}{\pi} r$ to the firing-rate equation:
#
# $$\dot{r} = \frac{\Delta}{\pi} + \frac{\Gamma}{\pi} r + 2 r v, \qquad
#   \dot{v} = v^2 + \bar{\eta} + J r - \pi^2 r^2.$$
#
# TVB's `bif.continue_custom` lets us feed any Python ODE directly into the same
# C++ AUTO2000 engine. Below we trace the 2D `LP2` bistability wedges and cusps
# `CP` for $\Gamma/\Delta^{1/2} \in \{0, 1, 5\}$, reproducing **PRX Figure 9**:
# synaptic heterogeneity pushes the bistability cusp to stronger mean coupling
# $J_c$ and more negative excitability $\bar{\eta}_c$.

# %%
gamma_values = [0.0, 1.0, 5.0]
het_branches = {}
het_cusps = {}

for Gamma in gamma_values:
    def rhs_het(u, par, G=Gamma):
        r, v = u[0], u[1]
        eta_p, J_p = par[0], par[1]
        return np.array(
            [(1.0 + G * r) / np.pi + 2.0 * r * v, v * v + eta_p + J_p * r - (np.pi ** 2) * (r ** 2)],
            dtype=np.float64,
        )

    # Polish a low-activity starting equilibrium at (eta = -15, J = 25) via Newton
    u0 = np.array([0.05, -3.5], dtype=np.float64)
    p0 = np.array([-15.0, 25.0], dtype=np.float64)
    for _ in range(30):
        f_val = rhs_het(u0, p0)
        J_mat = np.array(
            [[Gamma / np.pi + 2.0 * u0[1], 2.0 * u0[0]], [p0[1] - 2.0 * (np.pi ** 2) * u0[0], 2.0 * u0[1]]]
        )
        u0 = u0 - np.linalg.solve(J_mat, f_val)

    # 1D slice at J = 25 to locate a starting LP fold
    ep_g = bif.continue_custom(
        2, rhs_het, u0, {"eta": -15.0, "J": 25.0},
        lim=(-20.0, 5.0), state_names=("r", "v"),
        ds=0.02, dsmax=0.1, nmx=800, bidirectional=True,
        epsl=1e-8, epsu=1e-8, epss=1e-7,
    )
    lps_g = ep_g.special_points("LP")
    assert len(lps_g) == 2

    # 2D codim-2 LP continuation in (eta, J)
    lp2_g = bif.continue_custom(
        2, rhs_het, None, {"eta": lps_g[0].param1, "J": 25.0},
        lim=(-16.0, 4.0), state_names=("r", "v"), param_names=("eta", "J"),
        restart_sp=lps_g[0], ips=1, isw=2, ilp=1, isp=2,
        iuz=[-1, -1], vuz=[0.0, 26.0],
        ds=0.02, dsmax=0.1, nmx=800, bidirectional=True,
        epsl=1e-8, epsu=1e-8, epss=1e-7,
    )
    cps_g = lp2_g.special_points("CP")
    assert len(cps_g) == 1
    het_branches[Gamma] = lp2_g
    het_cusps[Gamma] = cps_g[0]
    print(
        f"Gamma/Delta^(1/2) = {Gamma:3.1f} -> Cusp CP at "
        f"eta_c = {cps_g[0].param1:+.5f}, J_c = {cps_g[0].param2:.5f} ({len(lp2_g)} LP2 pts)"
    )

# Verify monotone shift of cusp with synaptic heterogeneity Gamma
assert het_cusps[0.0].param2 < het_cusps[1.0].param2 < het_cusps[5.0].param2
assert het_cusps[0.0].param1 > het_cusps[1.0].param1 > het_cusps[5.0].param1

fig9, ax9 = plt.subplots(figsize=(6.4, 4.3))
colors_g = {0.0: "#0b3c5d", 1.0: "#2a9d8f", 5.0: "#e76f51"}
for Gamma in gamma_values:
    br = het_branches[Gamma]
    c_pt = het_cusps[Gamma]
    ax9.plot(br.param1, br.param2, color=colors_g[Gamma], lw=2.1, label=rf"$\Gamma/\Delta^{{1/2}} = {Gamma:g}$")
    ax9.plot(c_pt.param1, c_pt.param2, "o", ms=6.2, mfc="white", mec=colors_g[Gamma], mew=1.8, zorder=5)

ax9.set_xlim(-14.0, 0.0)
ax9.set_ylim(5.0, 25.0)
ax9.set_xlabel(r"$\bar{\eta}/\Delta$")
ax9.set_ylabel(r"$J/\Delta^{1/2}$")
ax9.set_title("PRX Fig. 9: Bistability Cusp Shift Under Synaptic Heterogeneity", fontweight="bold")
ax9.legend(loc="lower left", frameon=True, edgecolor="#dddddd")
ax9.grid(alpha=0.25)
ax9.spines["top"].set_visible(False)
ax9.spines["right"].set_visible(False)
fig9.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Hand-Off to Interactive WASM Widget & Publication TikZ Export
#
# Every headless continuation result in `tvb.simulator.bifurcation` wraps cleanly
# into a `BifurcationDiagram`, which supports two immediate downstream outputs:
#
# 1. **Publication LaTeX / PGFPlots export** via `diag.to_tikz(...)`, producing a
#    self-contained `.tex` figure with stable/unstable styles and labeled special
#    points (`LP`).
# 2. **Interactive client-side WASM exploration** via
#    `phase_plane(mpr, diagram=diag, presentation="bifurcation")` and
#    `to_standalone_html(..., include_wasm=True)`—embedding the pre-computed
#    bifurcation branches together with the compiled `tvb_dyn_core.wasm` solver
#    so readers can drag parameters, click along the bifurcation curve, and watch
#    the phase portrait update in real time with zero Python kernel required.

# %%
diag = bif.BifurcationDiagram(
    model_name="MontbrioPazoRoxin",
    branches=[ep],
    params={"tau": 1.0, "Delta": 1.0, "eta": -5.0, "J": 15.0, "I": 0.0},
)

tikz_src = diag.to_tikz(observable="r", title="Montbrio-Pazo-Roxin (J=15)")
assert r"\begin{tikzpicture}" in tikz_src and r"\addplot" in tikz_src
print(f"--- PGFPlots / TikZ export ({len(tikz_src):,} chars; first 15 lines) ---")
for line in tikz_src.splitlines()[:15]:
    print(line if len(line) <= 100 else line[:97] + "...")

widget = phase_plane(mpr, diagram=diag, presentation="bifurcation")
with tempfile.TemporaryDirectory() as tmpdir:
    html_out = pathlib.Path(tmpdir) / "mpr_bifurcation_interactive.html"
    widget.to_standalone_html(
        html_out,
        title="Montbrio-Pazo-Roxin (2015) Interactive Bifurcation & Phase Plane",
        include_wasm=True,
    )
    html_size = html_out.stat().st_size
    assert html_size > 100_000, f"Unexpectedly small standalone HTML: {html_size}"
    print(f"\nVerified standalone WASM HTML export: {html_size:,} bytes (presentation={widget.presentation!r})")

# %% [markdown]
# ## 7. Summary & Practical Takeaways
#
# - **Exact verification**: TVB's C++ AUTO2000 engine (`continue_equilibria` and
#   `continue_codim2`) reproduces the Montbrió–Pazó–Roxin (2015) saddle-node
#   folds, full 2D bistability wedge, and codimension-2 cusp (`CP`) to
#   $< 10^{-8}$ (and the cusp itself to $\sim 10^{-12}$) against PRX's closed-form
#   equations.
# - **Invariant manifolds from exact Jacobians**: `_cpp.bifurcation.eval_node_jac`
#   provides exact forward-mode `Dual<double>` derivatives for tracing saddle
#   separatrices and mapping basins of attraction—directly explaining why a
#   transient pulse $I(t) = 3$ latches the QIF network into persistent,
#   transiently synchronized firing (PRX Fig. 2).
# - **Seamless extensibility**: `bif.continue_custom` brings arbitrary Python ODE
#   generalizations (such as PRX Appendix E's heterogeneous synaptic weights
#   $\Gamma$) into the exact same continuation workflow.
# - **One diagram, every output**: Wrapping branches in `BifurcationDiagram`
#   bridges Matplotlib figures, camera-ready PGFPlots/TikZ (`to_tikz`), and
#   zero-backend standalone WASM HTML widgets (`to_standalone_html`).
