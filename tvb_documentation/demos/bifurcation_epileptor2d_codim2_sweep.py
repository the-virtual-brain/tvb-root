# ---
# jupyter:
#   jupytext:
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
# # Codimension-2 Bifurcations & Parameter Sweeps in `Epileptor2D`
#
# The 2D Epileptor (`tvb.simulator.models.Epileptor2D`, Proix et al. 2014, 2017)
# reduces the 5D Epileptor fast–slow seizure model to a planar system coupling a
# fast excitability variable $x_1(t)$ with a slow permittivity variable $z(t)$.
# With the nonlinear permittivity coupling enabled (`modification=True`), the
# vector field reads:
#
# $$\dot{x}_1 = c - z + I_{\text{ext}} - f_1(x_1, z)\,x_1, \qquad
#   \dot{z} = r\!\left(x_0 + \frac{3}{1 + \exp\!\bigl(-(x_1 + 0.5)/0.1\bigr)} - z\right),$$
#
# where $f_1(x_1, z) = a x_1^2 + (d - b) x_1$ in the smooth $x_1 < 0$ regime and
# $f_1(x_1, z) = -\text{slope} - 0.6(z - 4)^2 + d x_1$ for $x_1 \ge 0$
# ($a=1, c=1, d=5, \text{slope}=0, I_{\text{ext}}=3.1, r=0.15$).
#
# **Why $(x_0, b)$ is far richer than $(x_0, I_{\text{ext}})$**
#
# Along any equilibrium in the $x_1 < 0$ branch, $z^* = c + I_{\text{ext}} -
# a(x_1^*)^3 - (d - b)(x_1^*)^2$ and $x_0 = z^* - 3\sigma\bigl((x_1^* + 0.5)/0.1\bigr)$,
# so $I_{\text{ext}}$ and $x_0$ enter only through the linear difference
# $(I_{\text{ext}} - x_0)$ and drop out of the Jacobian $J(x_1^*, b)$.
# Consequently, sweeping $(x_0, I_{\text{ext}})$ can only translate
# codimension-1 bifurcations rigidly along parallel diagonal lines
# $x_0 - I_{\text{ext}} = \text{const}$. By contrast, sweeping the quadratic
# coefficient $b$ against the epileptogenicity/permittivity threshold $x_0$
# tunes $(d - b)$ directly inside the smooth cubic-quadratic fast nullcline,
# breaking fold symmetry and assembling **Cusp (`CP`)**, **Bogdanov–Takens
# (`BT`)**, and **Generalized Hopf / Bautin (`GH`)** organizing centers inside a
# single 2D parameter plane.
#
# **What you'll learn**
#
# - How to verify the smooth $x_1 < 0$ domain and cross-check exact C++
#   `Dual<double>` Jacobians (`_cpp.bifurcation.eval_node_jac`) against the
#   analytical normal-form structure
# - How 1D equilibrium and limit-cycle branches reorganize across `BT`, `CP`,
#   and `GH`—contrasting $b = 3.0$ (subcritical `HB` + `LP1`/`LP2` folds + SNIC
#   cycle termination), $b = 3.42$ (post-`BT` subcritical right `HB` + `LPC`),
#   and $b = 3.55$ (monotone equilibrium curve + unbroken supercritical limit-cycle
#   bridge)
# - How to trace full 2D `LP2` and `HB2` codimension-2 curves with automatic
#   `CP`, `BT`, and `GH` detection and explicit neutral-saddle verification
# - How to validate every bifurcation boundary in under a second with a
#   2D parameter sweep (`tvb.simulator.backend.cpp.notebook.sweep`)

# %% [markdown]
# ## 1. Model Configuration, Smooth $x_1 < 0$ Domain & Jacobian Verification

# %%
import pathlib
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from scipy.integrate import solve_ivp

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.mosaic.subnetwork import Subnetwork
from tvb.simulator.mosaic.network import NetworkSet

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

t_notebook_start = time.perf_counter()


def make_epileptor2d(x0=2.5, b=3.0):
    """Instantiate configured Epileptor2D(modification=True, r=0.15, Iext=3.1)."""
    model = models.Epileptor2D(
        modification=np.array([True]),
        r=np.array([0.15]),
        Iext=np.array([3.1]),
        x0=np.array([float(x0)]),
        b=np.array([float(b)]),
    )
    model.configure()
    return model


ep = make_epileptor2d(x0=2.5, b=3.0)
eqs = bif.find_equilibria(ep)
print("Equilibria at (x0=2.5, b=3.0):")
for eq in eqs:
    ev_str = ", ".join(f"{ev.real:+.4f}{ev.imag:+.4f}i" for ev in eq.eigenvalues)
    print(
        f"  {eq.stability:<15s} x1*={eq.state[0]:+.5f}, z*={eq.state[1]:.5f}, "
        f"||f||={eq.residual_norm:.2e}, eigs=[{ev_str}]"
    )

assert len(eqs) == 1 and eqs[0].stability == "unstable_focus"
assert eqs[0].state[0] < 0.0

# Exact equilibrium boundary where x1* = 0 (independent of b):
#   z*(0) = c + Iext = 4.1,  x0(0) = z*(0) - 3 / (1 + exp(-5))
x0_switch = 1.0 + 3.1 - 3.0 / (1.0 + np.exp(-5.0))
print(f"\nPiecewise switch x1* = 0 occurs at x0 = {x0_switch:.5f} (for any b).")

# Cross-check C++ Dual<double> Jacobian against analytical Jacobian in x1 < 0
u_ref = eqs[0].state
ep_info = _cpp.bifurcation.model_info("Epileptor2D")
p_vec = np.array(
    [float(np.asarray(getattr(ep, pname)).ravel()[0]) for pname in ep_info["parm_names"]],
    dtype=np.float64,
)
f_cpp, J_cpp_raw, _ = _cpp.bifurcation.eval_node_jac("Epileptor2D", u_ref, p_vec)
assert np.linalg.norm(f_cpp) < 1e-12
J_cpp = np.asarray(J_cpp_raw, dtype=np.float64).reshape(2, 2)

x1_r, z_r = float(u_ref[0]), float(u_ref[1])
sig_r = 1.0 / (1.0 + np.exp(-10.0 * (x1_r + 0.5)))
J_exact = np.array([
    [-3.0 * x1_r**2 - 2.0 * (5.0 - 3.0) * x1_r, -1.0],
    [0.15 * 30.0 * sig_r * (1.0 - sig_r), -0.15],
])
jac_err = float(np.max(np.abs(J_cpp - J_exact)))
print(f"Max |J_cpp - J_exact| at reference equilibrium: {jac_err:.2e}")
assert jac_err < 1e-12

# %% [markdown]
# At $(x_0 = 2.5, b = 3.0)$, `Epileptor2D` has a unique unstable focus at
# $(x_1^*, z^*) \approx (-0.54504, 3.66777)$ inside the smooth $x_1 < 0$
# domain, and the C++ `Dual<double>` Jacobian matches the analytical Jacobian to
# machine precision ($< 10^{-12}$). Because $x_1^* = 0$ corresponds to
# $x_0 = 4.1 - 3/(1 + e^{-5}) \approx 1.12008$ regardless of $b$, every
# equilibrium fold (`LP`) and Hopf locus (`HB`) for $x_0 > 1.12008$ stays
# strictly inside the smooth $x_1 < 0$ half-plane, while large-amplitude ictal
# oscillations ($x_1^{\max} > 0$) traverse both branches across the $C^0$
# switching plane $x_1 = 0$.

# %% [markdown]
# ## 2. Contrasting 1D Bifurcation Slices & Limit Cycles Across `BT`, `CP`, and `GH`
#
# Let's compute three revealing 1D slices along $x_0 \in [0.5, 4.3]$:
#
# 1. **Slice 1 ($b = 3.0$, below `BT`)**: S-shaped equilibrium curve with two
#    folds (`LP1`, `LP2`) and a single **subcritical** left Hopf (`HB_left`,
#    first Lyapunov coefficient $l_1 > 0$). An unstable cycle folds almost
#    immediately at `LPC` ($x_0 \approx 1.12638$) and turns into a large stable
#    limit cycle that terminates via a **SNIC** ($T \to \infty$) right at `LP2`.
# 2. **Intermediate Slice ($b = 3.42$, between `BT` and `GH_right`)**: Beyond
#    `CP` ($b \approx 3.4069$), the folds have annihilated, leaving a monotone
#    equilibrium curve, while the newly born right Hopf (`HB_right` at
#    $x_0 \approx 3.5001$) is **subcritical** ($l_1 > 0$), emitting an unstable
#    cycle that turns around at `LPC` ($x_0 \approx 3.50054$) to bridge smoothly
#    to `HB_left` ($x_0 \approx 1.1291$, supercritical $l_1 < 0$).
# 3. **Slice 2 ($b = 3.55$, above `GH_right`)**: Both `HB_left`
#    ($x_0 \approx 1.1304$) and `HB_right` ($x_0 \approx 3.6045$) are
#    **supercritical** ($l_1 < 0$), connected by an unbroken, globally stable
#    limit-cycle bubble with no `LP` or `LPC` folds.

# %%
def first_lyapunov_ep2d(u, b, a=1.0, d=5.0, r=0.15):
    """Exact 2D first Lyapunov coefficient l1 in the smooth x1 < 0 regime."""
    x1 = float(u[0])
    if x1 >= 0.0:
        return np.nan
    s = 1.0 / (1.0 + np.exp(-10.0 * (x1 + 0.5)))
    s1 = 10.0 * s * (1.0 - s)
    s2 = 10.0 * (1.0 - 2.0 * s) * s1
    s3 = 10.0 * (-2.0 * s1 * s1 + (1.0 - 2.0 * s) * s2)
    A = np.array([
        [-3.0 * a * x1**2 - 2.0 * (d - b) * x1, -1.0],
        [r * 3.0 * s1, -r],
    ], dtype=float)
    evals, evecs = np.linalg.eig(A)
    if abs(evals[0].imag) < 1e-6:
        return np.nan
    om = abs(evals[0].imag)
    q = evecs[:, np.argmax(evals.imag)]
    q = q / np.linalg.norm(q)
    evalst, evecst = np.linalg.eig(A.T)
    p = evecst[:, np.argmin(evalst.imag)]
    p = p / np.conj(np.vdot(p, q))

    d2f0 = -6.0 * a * x1 - 2.0 * (d - b)
    d3f0 = -6.0 * a
    d2f1 = r * 3.0 * s2
    d3f1 = r * 3.0 * s3

    def B(v, w):
        return np.array([d2f0 * v[0] * w[0], d2f1 * v[0] * w[0]], dtype=complex)

    def C(v, w, y):
        return np.array([d3f0 * v[0] * w[0] * y[0], d3f1 * v[0] * w[0] * y[0]], dtype=complex)

    I2 = np.eye(2, dtype=complex)
    v1 = np.linalg.solve(A, B(q, np.conj(q)))
    v2 = np.linalg.solve(2j * om * I2 - A, B(q, q))
    g21 = np.vdot(p, C(q, q, np.conj(q)) - 2.0 * B(q, v1) + B(np.conj(q), v2))
    return float(np.real(g21) / (2.0 * om))


def trim_lc_to_opposite_hb(lc, *, keep_lpc=False):
    """Trim closed-loop LC continuation at its return to zero amplitude at the second HB."""
    amp = lc.u[:, 0] - lc.u_min[:, 0]
    if len(amp) <= 15:
        return lc
    k_turn = 10 + int(np.argmin(amp[10:]))
    if amp[k_turn] > 0.05:
        return lc
    sl = slice(0, k_turn + 1)
    if keep_lpc:
        # Keep genuine interior LPC folds (far from zero-amplitude HB endpoints)
        x0_lo, x0_hi = float(lc.param1[0]), float(lc.param1[k_turn])
        kept_sps = [
            sp for sp in lc.special_points_list
            if sp.kind.upper() == "LPC"
            and min(abs(sp.param1 - x0_lo), abs(sp.param1 - x0_hi)) > 1e-4
        ]
    else:
        kept_sps = []
    return bif.BifurcationBranch(
        kind=lc.kind,
        param_names=lc.param_names,
        state_names=lc.state_names,
        param1=lc.param1[sl],
        param2=None,
        period=lc.period[sl],
        u=lc.u[sl],
        u_min=lc.u_min[sl],
        stable=lc.stable[sl],
        n_unstable=lc.n_unstable[sl],
        eigenvalues=lc.eigenvalues[sl],
        special_points_list=kept_sps,
        model_name=lc.model_name,
    )


# --- Slice 1: b = 3.0 ---
br1 = bif.continue_equilibria(ep, "x0", lim=(0.5, 4.3), ds=0.02, dsmax=0.05, nmx=600)
hbs1 = br1.special_points("HB")
lps1 = sorted(br1.special_points("LP"), key=lambda sp: sp.param1, reverse=True)
assert len(hbs1) == 1 and len(lps1) == 2
hb_30 = hbs1[0]
lp1, lp2_30 = lps1[0], lps1[1]  # LP1 (~3.1900), LP2 (~2.9141)
assert np.isclose(hb_30.param1, 1.1265, atol=5e-4)
assert np.isclose(lp1.param1, 3.1900, atol=5e-4)
assert np.isclose(lp2_30.param1, 2.9141, atol=5e-4)
assert all(sp.state[0] < 0.0 for sp in (hb_30, lp1, lp2_30))

lc1 = bif.continue_limit_cycles(
    ep, hb_30, lim=(0.5, 4.3), ds=0.02, dsmax=0.1, nmx=300, stop_period=200.0
)
l1_30 = first_lyapunov_ep2d(hb_30.state, 3.0)
assert l1_30 > 0.0
lpc_30 = lc1.special_points("LPC")[0]

# --- Intermediate Slice: b = 3.42 (between BT and GH_right) ---
ep342 = make_epileptor2d(x0=2.5, b=3.42)
br_mid = bif.continue_equilibria(ep342, "x0", lim=(0.5, 4.3), ds=0.02, dsmax=0.05, nmx=600)
assert len(br_mid.special_points("LP")) == 0
hbs_mid = sorted(br_mid.special_points("HB"), key=lambda sp: sp.param1)
assert len(hbs_mid) == 2
hb_mid_l, hb_mid_r = hbs_mid
l1_mid_l = first_lyapunov_ep2d(hb_mid_l.state, 3.42)
l1_mid_r = first_lyapunov_ep2d(hb_mid_r.state, 3.42)
assert l1_mid_l < 0.0 and l1_mid_r > 0.0
lc_mid_raw = bif.continue_limit_cycles(
    ep342, hb_mid_r, lim=(0.5, 4.3), ds=0.02, dsmax=0.08, nmx=260, stop_period=200.0
)
lc_mid = trim_lc_to_opposite_hb(lc_mid_raw, keep_lpc=True)
lpc_mid = [
    sp for sp in lc_mid.special_points("LPC")
    if sp.param1 > hb_mid_r.param1 + 1e-4
][0]

# --- Slice 2: b = 3.55 (above GH_right) ---
ep355 = make_epileptor2d(x0=2.5, b=3.55)
br2 = bif.continue_equilibria(ep355, "x0", lim=(0.5, 4.3), ds=0.02, dsmax=0.05, nmx=600)
assert len(br2.special_points("LP")) == 0
hbs2 = sorted(br2.special_points("HB"), key=lambda sp: sp.param1)
assert len(hbs2) == 2
hb_355_l, hb_355_r = hbs2
l1_355_l = first_lyapunov_ep2d(hb_355_l.state, 3.55)
l1_355_r = first_lyapunov_ep2d(hb_355_r.state, 3.55)
assert l1_355_l < 0.0 and l1_355_r < 0.0
lc2_raw = bif.continue_limit_cycles(
    ep355, hb_355_l, lim=(0.5, 4.3), ds=0.03, dsmax=0.1, nmx=250, stop_period=200.0
)
lc2 = trim_lc_to_opposite_hb(lc2_raw)
assert np.all(lc2.stable)

print("=== 1D Slice Summary ===")
print(
    f"b = 3.00: HB_L={hb_30.param1:.5f} (l1={l1_30:+.1f}, LPC={lpc_30.param1:.5f}), "
    f"LP2={lp2_30.param1:.5f}, LP1={lp1.param1:.5f}, LC T_max={lc1.period.max():.1f} (SNIC)"
)
print(
    f"b = 3.42: No LPs | HB_L={hb_mid_l.param1:.5f} (l1={l1_mid_l:+.1f}), "
    f"HB_R={hb_mid_r.param1:.5f} (l1={l1_mid_r:+.1f}, LPC={lpc_mid.param1:.5f}), "
    f"LC T in [{lc_mid.period.min():.1f}, {lc_mid.period.max():.1f}]"
)
print(
    f"b = 3.55: No LPs | HB_L={hb_355_l.param1:.5f} (l1={l1_355_l:+.1f}), "
    f"HB_R={hb_355_r.param1:.5f} (l1={l1_355_r:+.1f}), "
    f"LC T in [{lc2.period.min():.1f}, {lc2.period.max():.1f}] (globally stable bridge)"
)

# %%
# Visualize the 1D reorganization across b = 3.0, 3.42, 3.55
fig_1d, axes_1d = plt.subplots(1, 3, figsize=(15.0, 4.3), sharey=True)
slice_specs = [
    (br1, lc1, f"b = 3.00 (Pre-BT: Subcritical HB + Folds + SNIC)"),
    (br_mid, lc_mid, f"b = 3.42 (BT < b < GH_R: Subcritical HB_R + LPC)"),
    (br2, lc2, f"b = 3.55 (Post-GH_R: Supercritical Bridge)"),
]
for ax, (br_s, lc_s, title_s) in zip(axes_1d, slice_specs):
    bif.plot_diagram(
        [br_s, lc_s],
        observable="x1",
        ax=ax,
        legend=(ax is axes_1d[0]),
        label_special_points=False,
        title=title_s,
    )
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlim(0.7, 4.1)
    ax.set_ylim(-2.2, 0.85)
    ax.set_xlabel(r"$x_0$")
axes_1d[0].set_ylabel(r"$x_1$ (equilibrium / orbit extrema)")
axes_1d[0].annotate("HB", xy=(hb_30.param1, hb_30.state[0]), xytext=(0.82, -0.35),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
axes_1d[0].annotate("LP1", xy=(lp1.param1, lp1.state[0]), xytext=(3.35, -0.68),
                    arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=0.9), fontsize=8, fontweight="bold", color="#1f5aa6")
axes_1d[0].annotate("LP2 (SNIC)", xy=(lp2_30.param1, lp2_30.state[0]), xytext=(2.20, -1.72),
                    arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=0.9), fontsize=8, fontweight="bold", color="#1f5aa6")
axes_1d[1].annotate("HB_L", xy=(hb_mid_l.param1, hb_mid_l.state[0]), xytext=(0.80, -0.35),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
axes_1d[1].annotate("HB_R", xy=(hb_mid_r.param1, hb_mid_r.state[0]), xytext=(3.68, -0.78),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
axes_1d[2].annotate("HB_L", xy=(hb_355_l.param1, hb_355_l.state[0]), xytext=(0.80, -0.35),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")
axes_1d[2].annotate("HB_R", xy=(hb_355_r.param1, hb_355_r.state[0]), xytext=(3.72, -0.72),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8, fontweight="bold", color="#c0392b")

# Zoom inset on b=3.42 showing subcritical HB_R -> LPC turnaround
ax_ins_1d = axes_1d[1].inset_axes([0.52, 0.54, 0.44, 0.40])
ax_ins_1d.plot(br_mid.param1, br_mid.u[:, 0], color="#7f8c8d", ls="--", lw=1.3)
st_u = ~lc_mid.stable
ax_ins_1d.plot(lc_mid.param1[st_u], lc_mid.u[st_u, 0], color="#d35400", ls="--", lw=1.6)
ax_ins_1d.plot(lc_mid.param1[st_u], lc_mid.u_min[st_u, 0], color="#d35400", ls="--", lw=1.6)
ax_ins_1d.plot(lc_mid.param1[lc_mid.stable], lc_mid.u[lc_mid.stable, 0], color="#1e8449", lw=1.6)
ax_ins_1d.plot(lc_mid.param1[lc_mid.stable], lc_mid.u_min[lc_mid.stable, 0], color="#1e8449", lw=1.6)
ax_ins_1d.scatter([hb_mid_r.param1], [hb_mid_r.state[0]], marker="s", color="#c0392b", s=28, zorder=6)
ax_ins_1d.scatter([lpc_mid.param1], [lpc_mid.state[0]], marker="^", color="#1e8449", s=32, zorder=6)
ax_ins_1d.set_xlim(3.4998, 3.5007)
ax_ins_1d.set_ylim(-1.26, -0.72)
ax_ins_1d.set_xticks([3.5000, 3.5005])
ax_ins_1d.set_xticklabels(["3.5000", "3.5005"])
ax_ins_1d.tick_params(labelsize=7)
ax_ins_1d.set_title("Subcritical HB_R / LPC", fontsize=7.5)

fig_1d.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.14, wspace=0.08)
plt.show()

# %% [markdown]
# ## 3. Full 2D Codimension-2 Map in $(x_0, b)$ (`LP2`, `HB2`, `CP`, `BT`, `GH`)
#
# In the $(x_0, b)$ plane, the Hopf locus splits into two distinct sheets over
# $b \in [2.2, 4.2]$:
#
# - **`hb2_left`** (continued from `HB` at $b = 3.0$, $x_0 \approx 1.1265$),
#   rising steeply near $x_0 \approx 1.124 \dots 1.157$ and carrying a left
#   Generalized Hopf / Bautin point `GH_left` at $(1.1277, 3.2233)$.
# - **`hb2_right`** (continued from `HB_right` at $b = 3.55$,
#   $x_0 \approx 3.6045$), emanating tangentially from the Bogdanov–Takens point
#   `BT` on `lp2`, passing through the right Bautin point `GH_right` at
#   $(3.5391, 3.4622)$, reaching its rightmost $x_0$-turning fold (`LP` on `HB2`)
#   at $(3.6454, 3.6736)$, and bending back leftward across $b = 4.2$.
#
# Let's also check **neutral saddles** explicitly: in 2D, AUTO's `HB` test
# function ($\operatorname{Tr} J = 0$) vanishes along both true Hopf points
# ($\det J = \omega^2 > 0$) and neutral saddles ($\det J < 0$, real eigenvalues
# $\pm\lambda$). TVB's `HB2` continuation stops cleanly at `BT` ($\omega \to 0$)
# rather than entering the neutral-saddle sheet; we verify $\det J > 0$ along all
# points of `hb2_left` and `hb2_right` and also trace the analytical
# neutral-saddle locus ($\operatorname{Tr} J = 0, \det J < 0$) below `BT` to
# visualize the complete $\operatorname{Tr} J = 0$ curve.

# %%
lp2 = bif.continue_codim2(
    ep, lp1, ("x0", "b"), lim=((0.5, 4.3), (2.2, 4.2)), ds=0.02, dsmax=0.08, nmx=600
)
hb2_l = bif.continue_codim2(
    ep, hb_30, ("x0", "b"), lim=((0.5, 4.3), (2.2, 4.2)), ds=0.03, dsmax=0.1, nmx=400
)
hb2_r = bif.continue_codim2(
    ep355, hb_355_r, ("x0", "b"), lim=((0.5, 4.3), (2.2, 4.2)), ds=0.02, dsmax=0.08, nmx=800
)

cp_pts = lp2.special_points("CP")
bt_lp_pts = lp2.special_points("BT")
bt_hb_pts = hb2_r.special_points("BT")
gh_l_pts = hb2_l.special_points("GH")
gh_r_pts = hb2_r.special_points("GH")
hb_fold_pts = hb2_r.special_points("LP")

assert len(cp_pts) == 1
assert len(bt_lp_pts) == 1 and len(bt_hb_pts) == 1
assert len(gh_l_pts) == 1 and len(gh_r_pts) == 1
assert len(hb_fold_pts) == 1

cp = cp_pts[0]
bt_lp = bt_lp_pts[0]
bt_hb = bt_hb_pts[0]
gh_l = gh_l_pts[0]
gh_r = gh_r_pts[0]
hb_fold = hb_fold_pts[0]

assert np.isclose(cp.param1, 3.4867, atol=1e-3) and np.isclose(cp.param2, 3.4069, atol=1e-3)
assert np.isclose(bt_lp.param1, 3.4632, atol=5e-3) and np.isclose(bt_lp.param2, 3.3838, atol=5e-3)
assert np.hypot(bt_lp.param1 - bt_hb.param1, bt_lp.param2 - bt_hb.param2) < 5e-3
assert np.isclose(gh_l.param1, 1.1277, atol=1e-3) and np.isclose(gh_l.param2, 3.2233, atol=1e-3)
assert np.isclose(gh_r.param1, 3.5391, atol=1e-3) and np.isclose(gh_r.param2, 3.4622, atol=1e-3)
assert np.isclose(hb_fold.param1, 3.6454, atol=1e-3) and np.isclose(hb_fold.param2, 3.6736, atol=1e-3)

# Verify every point on hb2_l and hb2_r is a true Hopf point (det(J) > 0) and not a neutral saddle
def classify_trace_zero_branch(br):
    dets = np.empty(len(br), dtype=np.float64)
    for k in range(len(br)):
        x1_k = float(br.u[k, 0])
        b_k = float(br.param2[k])
        s_k = 1.0 / (1.0 + np.exp(-10.0 * (x1_k + 0.5)))
        j00 = -3.0 * x1_k**2 - 2.0 * (5.0 - b_k) * x1_k
        j10 = 0.15 * 30.0 * s_k * (1.0 - s_k)
        dets[k] = -0.15 * j00 + j10
    return dets

dets_l = classify_trace_zero_branch(hb2_l)
dets_r = classify_trace_zero_branch(hb2_r)
assert np.all(dets_l > 0.0) and np.all(dets_r > 0.0)
assert np.all(lp2.u[:, 0] < 0.0) and np.all(hb2_l.u[:, 0] < 0.0) and np.all(hb2_r.u[:, 0] < 0.0)

# Analytical continuation of Tr(J) = 0 beyond BT into the neutral-saddle sheet (det(J) < 0)
x1_ns = np.linspace(-1.45, float(bt_lp.state[0]), 250)
b_ns = 5.0 + (3.0 * x1_ns**2 + 0.15) / (2.0 * x1_ns)
z_ns = 4.1 - x1_ns**3 - (5.0 - b_ns) * x1_ns**2
x0_ns = z_ns - 3.0 / (1.0 + np.exp(-10.0 * (x1_ns + 0.5)))
ns_mask = (b_ns >= 2.2) & (x0_ns >= 0.5) & (x0_ns <= 4.3)

print("=== Codimension-2 Organizing Centers (x0, b) ===")
print(f"  Cusp (CP) on LP2       : x0 = {cp.param1:.6f}, b = {cp.param2:.6f}, x1* = {cp.state[0]:.5f}")
print(f"  Bogdanov-Takens (BT)   : x0 = {bt_lp.param1:.6f} (LP2) / {bt_hb.param1:.6f} (HB2), "
      f"b = {bt_lp.param2:.6f} (LP2) / {bt_hb.param2:.6f} (HB2)")
print(f"  Bautin (GH_left)       : x0 = {gh_l.param1:.6f}, b = {gh_l.param2:.6f}, x1* = {gh_l.state[0]:.5f}")
print(f"  Bautin (GH_right)      : x0 = {gh_r.param1:.6f}, b = {gh_r.param2:.6f}, x1* = {gh_r.state[0]:.5f}")
print(f"  HB2_right fold (x0_max): x0 = {hb_fold.param1:.6f}, b = {hb_fold.param2:.6f}, x1* = {hb_fold.state[0]:.5f}")
print(f"  Neutral saddles in AUTO HB2 output: left={(dets_l <= 0).sum()}, right={(dets_r <= 0).sum()}")

# %%
# Standalone 2D Codimension-2 diagram with zoomed BT-CP-GH inset
fig_2d, ax_2d = plt.subplots(figsize=(7.6, 5.2))
ax_2d.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=2.2, label="LP2 (saddle-node)")
ax_2d.plot(x0_ns[ns_mask], b_ns[ns_mask], color="#7f8c8d", ls=":", lw=1.6, label="Neutral saddle (Tr J = 0, det J < 0)")

# Split HB2 into subcritical (l1 > 0, dashed) and supercritical (l1 < 0, solid)
sub_l = hb2_l.param2 < gh_l.param2
ax_2d.plot(hb2_l.param1[sub_l], hb2_l.param2[sub_l], color="#c0392b", ls="--", lw=2.1, label="HB2 (subcritical, l1 > 0)")
ax_2d.plot(hb2_l.param1[~sub_l], hb2_l.param2[~sub_l], color="#c0392b", ls="-", lw=2.1, label="HB2 (supercritical, l1 < 0)")
sub_r = hb2_r.param2 < gh_r.param2
ax_2d.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=2.1)
ax_2d.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=2.1)

ax_2d.axvline(x0_switch, color="#95a5a6", ls="-.", lw=1.1, alpha=0.8, label=r"Switch $x_1^* = 0$ ($x_0 \approx 1.120$)")
ax_2d.scatter([cp.param1], [cp.param2], marker="^", s=70, fc="white", ec="#1f5aa6", lw=1.8, zorder=7, label="CP")
ax_2d.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=64, fc="white", ec="#8e44ad", lw=1.8, zorder=7, label="BT")
ax_2d.scatter([gh_l.param1, gh_r.param1], [gh_l.param2, gh_r.param2], marker="D", s=58, fc="white", ec="#d35400", lw=1.8, zorder=7, label="GH (Bautin)")
ax_2d.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=52, fc="white", ec="#c0392b", lw=1.6, zorder=7, label=r"HB2 fold ($x_{0,\max}$)")

ax_2d.annotate("GH_L", xy=(gh_l.param1, gh_l.param2), xytext=(gh_l.param1 + 0.14, gh_l.param2 - 0.14),
               arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.0), fontsize=8.5, fontweight="bold", color="#d35400")
ax_2d.axhline(3.0, color="#2a9d8f", ls="--", lw=1.0, alpha=0.7)
ax_2d.axhline(3.55, color="#e76f51", ls="--", lw=1.0, alpha=0.7)
ax_2d.text(1.75, 2.91, "Slice 1: b = 3.00", fontsize=8, color="#2a9d8f", fontweight="bold")
ax_2d.text(3.05, 3.58, "Slice 2: b = 3.55", fontsize=8, color="#e76f51", fontweight="bold")

ax_2d.set_xlim(0.55, 4.15)
ax_2d.set_ylim(2.2, 4.2)
ax_2d.set_xlabel(r"$x_0$")
ax_2d.set_ylabel(r"$b$")
ax_2d.set_title("Epileptor2D Codimension-2 Diagram in $(x_0, b)$", fontweight="bold")
ax_2d.legend(loc="lower right", fontsize=7.4, frameon=True, edgecolor="#dddddd")
ax_2d.grid(alpha=0.25)

# Zoom inset in empty upper-middle space around BT, CP, GH_right, and HB2_right fold
ax_z = ax_2d.inset_axes([0.21, 0.53, 0.37, 0.42])
ax_z.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=2.0)
ax_z.plot(x0_ns[ns_mask], b_ns[ns_mask], color="#7f8c8d", ls=":", lw=1.5)
ax_z.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=2.0)
ax_z.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=2.0)
ax_z.scatter([cp.param1], [cp.param2], marker="^", s=55, fc="white", ec="#1f5aa6", lw=1.6, zorder=7)
ax_z.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=50, fc="white", ec="#8e44ad", lw=1.6, zorder=7)
ax_z.scatter([gh_r.param1], [gh_r.param2], marker="D", s=48, fc="white", ec="#d35400", lw=1.6, zorder=7)
ax_z.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=44, fc="white", ec="#c0392b", lw=1.5, zorder=7)
ax_z.annotate("BT", xy=(bt_lp.param1, bt_lp.param2), xytext=(3.400, 3.395),
              arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=0.9), fontsize=7.5, fontweight="bold", color="#8e44ad")
ax_z.annotate("CP", xy=(cp.param1, cp.param2), xytext=(3.525, 3.382),
              arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=0.9), fontsize=7.5, fontweight="bold", color="#1f5aa6")
ax_z.annotate("GH_R", xy=(gh_r.param1, gh_r.param2), xytext=(3.442, 3.495),
              arrowprops=dict(arrowstyle="->", color="#d35400", lw=0.9), fontsize=7.5, fontweight="bold", color="#d35400")
ax_z.annotate("HB2 fold", xy=(hb_fold.param1, hb_fold.param2), xytext=(3.505, 3.662),
              arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=7.5, fontweight="bold", color="#c0392b")
ax_z.set_xlim(3.38, 3.68)
ax_z.set_ylim(3.33, 3.71)
ax_z.tick_params(labelsize=7)
ax_z.grid(alpha=0.2)
mark_inset(ax_2d, ax_z, loc1=1, loc2=4, fc="none", ec="#888888", lw=0.8, ls="--")

fig_2d.subplots_adjust(left=0.10, right=0.97, top=0.91, bottom=0.12)
plt.show()

# %% [markdown]
# **Note on `LPC` and the $x_1 = 0$ switching plane:** On the 1D slices, genuine
# folds of limit cycles (`LPC`) appear along the tiny subcritical ribbons
# bounded by `GH_left` ($b < 3.2233$, e.g. $x_0 \approx 1.12638$ at $b = 3.0$)
# and `GH_right` ($3.3839 < b < 3.4622$, e.g. $x_0 \approx 3.50054$ at
# $b = 3.42$). Because their width in $x_0$ is $< 5 \times 10^{-4}$ and the
# full-amplitude cycles traverse the $C^0$ switch at $x_1 = 0$, on the macro
# $(x_0, b)$ map the `LPC` boundary hugs `HB2` within pixel precision.

# %% [markdown]
# ## 4. 2D Parameter Sweep (`nb.sweep`) & Hysteresis Check
#
# Next we build a 1-node Mosaic `NetworkSet` with `HeunDeterministic(dt=0.1)`,
# verify the exact parameter keys with `nb.available_sweep_params`, and run a
# $32 \times 32 = 1{,}024$-member parameter sweep across
# $x_0 \in [0.7, 4.0],\; b \in [2.4, 4.0]$ for `nstep = 2500` ($t = 250$,
# analyzing the post-transient second half $t \in [125, 250]$). We also test
# resting vs depolarized initial conditions across the full grid and inside a
# subcritical pocket.

# %%
ep_sweep = models.Epileptor2D(
    modification=np.array([True]),
    r=np.array([0.15]),
    Iext=np.array([3.1]),
)
ep_sweep.configure()
sub = Subnetwork(name="ep", model=ep_sweep, scheme=HeunDeterministic(dt=0.1), nnodes=1)
ns = NetworkSet(subnets=[sub], projections=[])
ns.configure()

avail = nb.available_sweep_params(ns)
print("Available sweep params:", avail["model"])
assert "ep.x0" in avail["model"] and "ep.b" in avail["model"]

x0_vals = np.linspace(0.7, 4.0, 32)
b_vals = np.linspace(2.4, 4.0, 32)
x0_g, b_g = np.meshgrid(x0_vals, b_vals)  # shape (32, 32): axis 0 = b, axis 1 = x0

nstep = 2500
t0_sw = time.perf_counter()
res_rest = nb.sweep(
    ns, nstep, progress=False, workers=4,
    initial_states=[np.array([[-1.7], [2.5]])],
    **{"ep.x0": x0_g.ravel(), "ep.b": b_g.ravel()},
)
t1_sw = time.perf_counter()
res_dep = nb.sweep(
    ns, nstep, progress=False, workers=4,
    initial_states=[np.array([[0.2], [4.0]])],
    **{"ep.x0": x0_g.ravel(), "ep.b": b_g.ravel()},
)
t2_sw = time.perf_counter()

assert res_rest.sweep_values.shape == (1024, 2)
assert not np.any(res_rest.had_non_finite) and not np.any(res_dep.had_non_finite)
assert np.allclose(res_rest.sweep_values[:, 0], x0_g.ravel(), atol=1e-5)
assert np.allclose(res_rest.sweep_values[:, 1], b_g.ravel(), atol=1e-5)

ts_rest = res_rest.squeezed("ep")[:, nstep // 2:, 0, 0]
ts_dep = res_dep.squeezed("ep")[:, nstep // 2:, 0, 0]
ptp_rest = np.ptp(ts_rest, axis=1).reshape(x0_g.shape)
ptp_dep = np.ptp(ts_dep, axis=1).reshape(x0_g.shape)
max_grid_hyst = float(np.max(np.abs(ptp_dep - ptp_rest)))

feats = res_dep.features(["rms", "std", "mean"], fs=10.0, svar=0, subnet="ep")
rms_grid = np.asarray(feats["rms"])[:, 0].reshape(x0_g.shape)
std_grid = np.asarray(feats["std"])[:, 0].reshape(x0_g.shape)
mean_grid = np.asarray(feats["mean"])[:, 0].reshape(x0_g.shape)

print(
    f"Parameter sweep (32x32=1024, nstep={nstep}): rest={t1_sw - t0_sw:.3f}s, "
    f"dep={t2_sw - t1_sw:.3f}s, backend={res_rest.backend}"
)
print(f"Post-transient ptp(x1) range: [{ptp_dep.min():.4f}, {ptp_dep.max():.4f}]")
print(f"Features std range: [{std_grid.min():.4f}, {std_grid.max():.4f}], "
      f"mean range: [{mean_grid.min():.4f}, {mean_grid.max():.4f}]")
print(f"Max |ptp_dep - ptp_rest| across 32x32 grid: {max_grid_hyst:.4f}")

# Check targeted subcritical bistability pocket (b=3.42, x0=3.5003 between HB_R and LPC)
def rhs_ep2d(t, y, x0_val, b_val):
    x1, z = y
    f1 = (x1**2 + (5.0 - b_val) * x1) if x1 < 0.0 else (-0.6 * (z - 4.0)**2 + 5.0 * x1)
    return [4.1 - z - f1 * x1, 0.15 * (x0_val + 3.0 / (1.0 + np.exp(-(x1 + 0.5) / 0.1)) - z)]

sol_near = solve_ivp(rhs_ep2d, [0.0, 600.0], hb_mid_r.state + np.array([0.005, 0.0]),
                     args=(3.5003, 3.42), rtol=1e-9, atol=1e-11)
sol_far = solve_ivp(rhs_ep2d, [0.0, 600.0], hb_mid_r.state + np.array([0.6, -0.5]),
                    args=(3.5003, 3.42), rtol=1e-9, atol=1e-11)
ptp_near = float(np.ptp(sol_near.y[0, sol_near.t > 300.0]))
ptp_far = float(np.ptp(sol_far.y[0, sol_far.t > 300.0]))
print(f"Targeted subcritical pocket (x0=3.5003, b=3.42): near-focus ptp={ptp_near:.5f}, outside-LPC ptp={ptp_far:.4f}")
assert ptp_near < 0.01 and ptp_far > 0.1

# %%
# Feature panels (std and mean) from the parameter sweep overlaid with codim-2 loci
fig_feat, (ax_std, ax_mean) = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True)
for ax, data_g, cmap_name, cbar_lbl, title_txt in [
    (ax_std, std_grid, "magma", r"$\mathrm{std}(x_1)$", "Sweep Feature: std(x1)"),
    (ax_mean, mean_grid, "coolwarm", r"$\mathrm{mean}(x_1)$", "Sweep Feature: mean(x1)"),
]:
    pcm = ax.pcolormesh(x0_g, b_g, data_g, shading="auto", cmap=cmap_name)
    fig_feat.colorbar(pcm, ax=ax, label=cbar_lbl)
    for br_c, style_c in [
        (lp2, dict(color="white", lw=2.3)),
        (lp2, dict(color="#00e5ff", lw=1.4)),
        (hb2_l, dict(color="white", lw=2.3)),
        (hb2_l, dict(color="#ffeb3b", lw=1.4)),
        (hb2_r, dict(color="white", lw=2.3)),
        (hb2_r, dict(color="#ffeb3b", lw=1.4)),
    ]:
        ax.plot(br_c.param1, br_c.param2, **style_c)
    ax.set_xlim(0.7, 4.0)
    ax.set_ylim(2.4, 4.0)
    ax.set_xlabel(r"$x_0$")
    ax.set_title(title_txt, fontweight="bold")
ax_std.set_ylabel(r"$b$")
fig_feat.tight_layout()
plt.show()

# %% [markdown]
# Two structural results emerge immediately from the parameter sweep:
#
# 1. **Exact boundary alignment**: Every transition in $\operatorname{ptp}(x_1)$
#    and $\operatorname{std}(x_1)$ lands directly on the AUTO2000 `HB2_left`,
#    `LP2_left`, and `HB2_right` boundaries across the entire $(x_0, b)$ plane.
# 2. **Why the `LP1`–`LP2` wedge shows no macro-scale hysteresis**: Because
#    `HB_left` at $x_0 \approx 1.126$ has *already* destabilized the upper
#    equilibrium branch before $x_0$ enters the fold wedge `[LP2, LP1]`, both
#    resting and depolarized initial states converge to the unique resting stable
#    node (`max |ptp_dep - ptp_rest| < 0.01`). True bistability is instead
#    confined to the tiny subcritical `HB`–`LPC` ribbons (e.g., at $x_0 = 3.5003,
#    b = 3.42$, where a local perturbation decays to the stable focus while a
#    finite kick latches onto the coexisting oscillation).

# %% [markdown]
# ## 5. Publication Multi-Panel Summary Figure

# %%
fig = plt.figure(figsize=(14.6, 9.6))
gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.22)

# --- Panel (a): Slice 1 at b = 3.0 ---
ax_a = fig.add_subplot(gs[0, 0])
bif.plot_diagram(
    [br1, lc1], observable="x1", ax=ax_a, legend=True,
    label_special_points=False, title="(a) 1D Slice at b = 3.00 (Pre-BT: Fold + SNIC)",
)
ax_a.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
ax_a.annotate("HB / LPC", xy=(hb_30.param1, hb_30.state[0]), xytext=(0.76, -0.45),
              arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=8, fontweight="bold", color="#c0392b")
ax_a.annotate("LP1", xy=(lp1.param1, lp1.state[0]), xytext=(3.38, -0.68),
              arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.0), fontsize=8, fontweight="bold", color="#1f5aa6")
ax_a.annotate("LP2 / SNIC\n(T -> inf)", xy=(lp2_30.param1, lp2_30.state[0]), xytext=(2.05, -1.78),
              arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2), fontsize=8.3, fontweight="bold", color="#1e8449")
ax_a.set_xlim(0.7, 4.1)
ax_a.set_ylim(-2.2, 0.85)
ax_a.set_xlabel(r"$x_0$")
ax_a.set_ylabel(r"$x_1$")

# --- Panel (b): Slice 2 at b = 3.55 ---
ax_b = fig.add_subplot(gs[0, 1])
bif.plot_diagram(
    [br2, lc2], observable="x1", ax=ax_b, legend=False,
    label_special_points=False, title="(b) 1D Slice at b = 3.55 (Post-GH_R: Supercritical Bridge)",
)
ax_b.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
ax_b.annotate("HB_L", xy=(hb_355_l.param1, hb_355_l.state[0]), xytext=(0.78, -0.42),
              arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=8, fontweight="bold", color="#c0392b")
ax_b.annotate("HB_R", xy=(hb_355_r.param1, hb_355_r.state[0]), xytext=(3.72, -0.68),
              arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=8, fontweight="bold", color="#c0392b")
ax_b.text(2.38, -1.92, "Monotone EP (no LP folds)\nUnbroken stable LC: T in [12.0, 37.0]",
          ha="center", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#f7f9f9", ec="#cccccc"))
ax_b.set_xlim(0.7, 4.1)
ax_b.set_ylim(-2.2, 0.85)
ax_b.set_xlabel(r"$x_0$")
ax_b.set_ylabel(r"$x_1$")

# --- Panel (c): 2D Codim-2 Map with BT/CP/GH Zoom Inset ---
ax_c = fig.add_subplot(gs[1, 0])
ax_c.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=2.2, label="LP2 (fold)")
ax_c.plot(x0_ns[ns_mask], b_ns[ns_mask], color="#7f8c8d", ls=":", lw=1.5, label="Neutral saddle")
ax_c.plot(hb2_l.param1[sub_l], hb2_l.param2[sub_l], color="#c0392b", ls="--", lw=2.1, label="HB2 (subcrit.)")
ax_c.plot(hb2_l.param1[~sub_l], hb2_l.param2[~sub_l], color="#c0392b", ls="-", lw=2.1, label="HB2 (supercrit.)")
ax_c.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=2.1)
ax_c.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=2.1)
ax_c.scatter([cp.param1], [cp.param2], marker="^", s=66, fc="white", ec="#1f5aa6", lw=1.8, zorder=7, label="CP")
ax_c.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=60, fc="white", ec="#8e44ad", lw=1.8, zorder=7, label="BT")
ax_c.scatter([gh_l.param1, gh_r.param1], [gh_l.param2, gh_r.param2], marker="D", s=54, fc="white", ec="#d35400", lw=1.8, zorder=7, label="GH")
ax_c.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=48, fc="white", ec="#c0392b", lw=1.6, zorder=7, label="HB2 fold")
ax_c.axhline(3.0, color="#2a9d8f", ls="--", lw=1.0, alpha=0.75)
ax_c.axhline(3.55, color="#e76f51", ls="--", lw=1.0, alpha=0.75)
ax_c.text(2.05, 3.03, "b = 3.00", fontsize=8, color="#2a9d8f", fontweight="bold")
ax_c.text(3.02, 3.58, "b = 3.55", fontsize=8, color="#e76f51", fontweight="bold")
ax_c.text(2.00, 2.74, "Limit-cycle\noscillation", fontsize=9, color="#333333", ha="center", fontweight="bold")
ax_c.annotate("GH_L", xy=(gh_l.param1, gh_l.param2), xytext=(gh_l.param1 + 0.15, gh_l.param2 - 0.14),
              arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.0), fontsize=8, fontweight="bold", color="#d35400")
ax_c.set_xlim(0.7, 4.0)
ax_c.set_ylim(2.4, 4.0)
ax_c.set_xlabel(r"$x_0$")
ax_c.set_ylabel(r"$b$")
ax_c.set_title("(c) Codimension-2 Map in $(x_0, b)$", fontweight="bold")
ax_c.legend(loc="lower right", fontsize=7.0, ncol=1, frameon=True, edgecolor="#dddddd")
ax_c.grid(alpha=0.25)

ax_ci = ax_c.inset_axes([0.19, 0.54, 0.38, 0.42])
ax_ci.plot(lp2.param1, lp2.param2, color="#1f5aa6", lw=1.9)
ax_ci.plot(x0_ns[ns_mask], b_ns[ns_mask], color="#7f8c8d", ls=":", lw=1.4)
ax_ci.plot(hb2_r.param1[sub_r], hb2_r.param2[sub_r], color="#c0392b", ls="--", lw=1.9)
ax_ci.plot(hb2_r.param1[~sub_r], hb2_r.param2[~sub_r], color="#c0392b", ls="-", lw=1.9)
ax_ci.scatter([cp.param1], [cp.param2], marker="^", s=52, fc="white", ec="#1f5aa6", lw=1.5, zorder=7)
ax_ci.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=48, fc="white", ec="#8e44ad", lw=1.5, zorder=7)
ax_ci.scatter([gh_r.param1], [gh_r.param2], marker="D", s=44, fc="white", ec="#d35400", lw=1.5, zorder=7)
ax_ci.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=40, fc="white", ec="#c0392b", lw=1.4, zorder=7)
ax_ci.annotate("BT", xy=(bt_lp.param1, bt_lp.param2), xytext=(3.398, 3.395),
               arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=0.9), fontsize=7.5, fontweight="bold", color="#8e44ad")
ax_ci.annotate("CP", xy=(cp.param1, cp.param2), xytext=(3.525, 3.382),
               arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=0.9), fontsize=7.5, fontweight="bold", color="#1f5aa6")
ax_ci.annotate("GH_R", xy=(gh_r.param1, gh_r.param2), xytext=(3.440, 3.495),
               arrowprops=dict(arrowstyle="->", color="#d35400", lw=0.9), fontsize=7.5, fontweight="bold", color="#d35400")
ax_ci.annotate("HB2 fold", xy=(hb_fold.param1, hb_fold.param2), xytext=(3.498, 3.660),
               arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=7.2, fontweight="bold", color="#c0392b")
ax_ci.set_xlim(3.38, 3.68)
ax_ci.set_ylim(3.33, 3.71)
ax_ci.tick_params(labelsize=6.8)
ax_ci.grid(alpha=0.2)
mark_inset(ax_c, ax_ci, loc1=1, loc2=4, fc="none", ec="#888888", lw=0.8, ls="--")

# --- Panel (d): Parameter Sweep Amplitude ptp(x1) + AUTO Codim-2 Overlay ---
ax_d = fig.add_subplot(gs[1, 1])
pcm_d = ax_d.pcolormesh(x0_g, b_g, ptp_dep, shading="auto", cmap="viridis")
fig.colorbar(pcm_d, ax=ax_d, label=r"Steady-state $\operatorname{ptp}(x_1)$")
for idx_c, (br_c, c_line, lbl_c) in enumerate([
    (lp2, "#00e5ff", "LP2 (fold)"),
    (hb2_l, "#ff4d6d", "HB2 (Hopf)"),
    (hb2_r, "#ff4d6d", None),
]):
    ax_d.plot(br_c.param1, br_c.param2, color="white", lw=2.6, alpha=0.95)
    ax_d.plot(br_c.param1, br_c.param2, color=c_line, lw=1.6, label=lbl_c)
ax_d.scatter([cp.param1], [cp.param2], marker="^", s=62, fc="white", ec="#1f5aa6", lw=1.6, zorder=8, label="CP")
ax_d.scatter([bt_lp.param1], [bt_lp.param2], marker="s", s=56, fc="white", ec="#8e44ad", lw=1.6, zorder=8, label="BT")
ax_d.scatter([gh_l.param1, gh_r.param1], [gh_l.param2, gh_r.param2], marker="D", s=52, fc="white", ec="#d35400", lw=1.6, zorder=8, label="GH")
ax_d.scatter([hb_fold.param1], [hb_fold.param2], marker="o", s=46, fc="white", ec="#c0392b", lw=1.5, zorder=8, label="HB2 fold")
ax_d.legend(loc="lower right", fontsize=7.0, ncol=1, frameon=True, edgecolor="#dddddd")
ax_d.set_xlim(0.7, 4.0)
ax_d.set_ylim(2.4, 4.0)
ax_d.set_xlabel(r"$x_0$")
ax_d.set_ylabel(r"$b$")
ax_d.set_title("(d) 32x32 Parameter Sweep + Codim-2 Overlay", fontweight="bold")

fig.suptitle(
    "Epileptor2D Codimension-2 Bifurcations (CP, BT, GH) & Parameter Sweep in (x0, b)",
    fontsize=13.5, fontweight="bold", y=0.97,
)
fig_path = _FIG_DIR / "bifurcation_epileptor2d_codim2_sweep.png"
fig.savefig(fig_path, dpi=160, bbox_inches="tight")
plt.show()

assert fig_path.exists() and fig_path.stat().st_size > 20_000
print(f"Saved {fig_path} ({fig_path.stat().st_size:,} bytes)")
print(f"Total notebook wall time: {time.perf_counter() - t_notebook_start:.2f}s")

# %% [markdown]
# ## 6. Summary & Key Takeaways
#
# - **Why $(x_0, b)$ beats $(x_0, I_{\text{ext}})$**: Because $I_{\text{ext}}$
#   enters only additively with $-x_0$, varying $b$ against $x_0$ reshapes the
#   smooth $x_1 < 0$ fast nullcline and reveals **Cusp (`CP`)**,
#   **Bogdanov–Takens (`BT`)**, and two **Bautin (`GH`)** organizing centers.
# - **1D reorganization**: Across `BT` and `CP`, the S-shaped fold + SNIC regime
#   at $b = 3.0$ collapses into a monotone equilibrium branch whose newly born
#   right Hopf bifurcation transitions from subcritical ($b = 3.42$, with an
#   `LPC` fold) across `GH_right` to a smooth supercritical oscillation bridge
#   ($b = 3.55$).
# - **Exact sweep validation**: The $32 \times 32$ parameter sweep
#   (`nb.sweep`, $n_{\text{step}} = 2{,}500$) finishes in $< 0.6\,\text{s}$ and
#   aligns cleanly with every `LP2` and `HB2` boundary computed by AUTO2000.
