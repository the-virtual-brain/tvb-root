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
# # 3D Phase Space, Period-Doubling Cascade & Poincaré Return Maps of the Larter–Breakspear Model
#
# The **Larter–Breakspear** neural mass model (Larter et al., *Chaos* **9**, 795,
# 1999; Breakspear, Terry, & Friston, *Network: Comput. Neural Syst.* **14**,
# 703–732, 2003) couples an excitatory Morris–Lecar population—mean membrane
# potential $V(t)$ and potassium gating variable $W(t)$—to a slow inhibitory
# interneuron population $Z(t)$:
#
# $$\begin{aligned}
# \dot{V} &= -\bigl(g_{\mathrm{Ca}} + (1 - C)\,r_{\mathrm{NMDA}}\,a_{ee}\,Q_V\bigr)\,m_{\mathrm{Ca}}(V)(V - V_{\mathrm{Ca}})
#            - g_{\mathrm{K}} W (V - V_{\mathrm{K}}) - g_L (V - V_L) \\
#         &\quad - \bigl(g_{\mathrm{Na}}\,m_{\mathrm{Na}}(V) + (1 - C)\,a_{ee}\,Q_V\bigr)(V - V_{\mathrm{Na}})
#            - a_{ie}\,Z\,Q_Z(Z) + a_{ne}\,I_{\mathrm{ext}}, \\
# \dot{W} &= \phi\,\frac{m_{\mathrm{K}}(V) - W}{\tau_{\mathrm{K}}}, \qquad
# \dot{Z} = b\,\bigl(a_{ni}\,I_{\mathrm{ext}} + a_{ei}\,V\,Q_V(V)\bigr),
# \end{aligned}$$
#
# with sigmoidal threshold curves
# $Q_V(V) = \tfrac{1}{2} Q_{V,\max}(1 + \tanh((V - V_T)/\delta_V))$ and
# $Q_Z(Z) = \tfrac{1}{2} Q_{Z,\max}(1 + \tanh((Z - Z_T)/\delta_Z))$ (in TVB's
# convention with $t_{\mathrm{scale}} = 1$). Because the state space is **3D**,
# an uncoupled single column ($C = 0$) can exhibit far richer dynamics than 2D
# rate models: **Neimark–Sacker / Torus (`TR`) bifurcations**, **period-doubling
# cascades (`PD`)**, **mixed-mode bursting**, and **chaotic attractors**.
#
# This notebook connects TVB's compiled AUTO2000 continuation engine
# (`tvb.simulator.bifurcation`) and exact C++ RHS evaluator
# (`_cpp.bifurcation.eval_node_f`) to three classic **Cl MatCont** workflows:
#
# - **MatCont §5.1.3 (Steinmetz–Larter)**: Detecting Neimark–Sacker (`TR`)
#   bifurcations where complex-conjugate Floquet multipliers cross the unit
#   circle $|\mu| = 1$, triggering modulated and bursting dynamics.
# - **MatCont §7.7 (`init_PD_LC`)**: Branch-switching at period-doubling (`PD`)
#   points ($\mu = -1$) to trace the $1T \to 2T \to 4T$ periodic-orbit cascade.
# - **MatCont §5.2 (`testPoincare`)**: Defining an oriented Poincaré section
#   $\Sigma = \{(V, W, Z) : W = W_0,\; \dot{W} < 0\}$ via event root-finding
#   to construct the discrete Poincaré return map and empirical orbit diagram
#   $V_n(\delta_V)$.
#
# **What you'll learn**
#
# - Why setting `C = np.array([0.0])` is essential for single-column analysis in
#   `tvb.simulator.models.LarterBreakspear`, and how TVB's default traits relate
#   to Breakspear et al. (2003) Table 2
# - How to locate folds (`LP`), Hopf bifurcations (`HB`), Torus (`TR`), and
#   the `1T -> 2T -> 4T` period-doubling cascade (`PD1 -> PD2 -> PD3`) with
#   `bif.continue_limit_cycles(..., isw=-1)`
# - How to inspect Floquet multipliers (`lc.eigenvalues`) inside the complex
#   unit circle to distinguish `TR` ($|\mu| = 1$, complex pair) from `PD`
#   ($\mu = -1$, real flip) and detect a **subcritical `TR`** transition
# - How to build an oriented Poincaré section $\Sigma$ with
#   `scipy.integrate.solve_ivp(..., events=...)` and a fast vectorized RK4
#   parameter sweep across $\delta_V \in [0.505, 0.670]$
#
# **Setup**: 1-node uncoupled `LarterBreakspear` (`C=0.0`), 1D equilibrium &
# limit-cycle continuation over `d_V` and `Iext`, Floquet spectrum inspection,
# 3D phase-space trajectories, and 166-point Poincaré orbit sweep.

# %% [markdown]
# ## 1. Uncoupled `LarterBreakspear` Setup (`C = 0.0`), Parameter Pitfalls & Equilibria
#
# Three modeling details matter before running continuation on TVB's
# `LarterBreakspear`:
#
# 1. **Single-node coupling pitfall (`C = 0.0`)**: In TVB, the default value
#    `C = 0.1` blends local self-excitation `(1 - C) * aee * QV` with long-range
#    network coupling `C * aee * Coupling_Term`. For an isolated single column,
#    always pass **`C = np.array([0.0])`** so full self-excitation `aee * QV`
#    acts on the column.
# 2. **Exact TVB trait names**: Use `Iext`, `aee`, `aei`, `aie`, `ane`, `ani`,
#    `rNMDA`, `d_V`, `d_Z` (not `I`, `a_ee`, or `delta_V`).
# 3. **TVB defaults vs. Breakspear et al. (2003) Table 2**: TVB defaults to
#    `gCa = 1.1`, `aee = 0.4`, `d_Z = 0.7`, `Iext = 0.3` (rather than Table 2's
#    `gCa = 1.0`, `aee = 0.36`, `d_Z = d_V`). As a result, the supercritical Hopf
#    point shifts from $\delta_V \approx 0.55$–$0.56$ down to
#    $\delta_V \approx 0.5105$, exposing a **subcritical Torus (`TR`)** at
#    $\delta_V \approx 0.5342$, an unstable organizing `1T -> 2T -> 4T` cascade
#    (`PD1 -> PD2 -> PD3`), and mixed-mode bursting / chaotic windows across
#    $\delta_V \in [0.535, 0.670]$.
#
# Let's import the libraries, configure `lb` at $(\delta_V = 0.45,\; C = 0.0)$,
# and solve for all equilibria via `bif.find_equilibria`.

# %%
import pathlib
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="tvb")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

try:
    import numba
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

from tvb.simulator import models
import tvb.simulator.bifurcation as bif
from tvb.simulator.backend.cpp import _cpp

_FIG_DIR = (
    (pathlib.Path(__file__).resolve().parent / "figures")
    if "__file__" in globals()
    else pathlib.Path("figures")
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

_LB_INFO = _cpp.bifurcation.model_info("LarterBreakspear")
_LB_MODEL_ID = int(_LB_INFO["id"])
_LB_PARM_NAMES = tuple(_LB_INFO["parm_names"])


def pack_lb_params(model):
    """Extract scalar model parameters in C++ bifurcation registry order."""
    return np.array(
        [float(np.asarray(getattr(model, k)).ravel()[0]) for k in _LB_PARM_NAMES],
        dtype=np.float64,
    )


def make_lb(d_V=0.45, Iext=0.3, **extra):
    """Instantiate an uncoupled (C=0.0) LarterBreakspear single column."""
    kw = dict(d_V=np.array([float(d_V)]), Iext=np.array([float(Iext)]), C=np.array([0.0]))
    for k, v in extra.items():
        kw[k] = np.array([float(v)])
    m = models.LarterBreakspear(**kw)
    m.configure()
    return m


lb = make_lb(d_V=0.45)
eqs = bif.find_equilibria(lb)
print(f"Found {len(eqs)} equilibria at d_V = 0.45, C = 0.0, Iext = 0.3:")
print(f"{'Class':<15s} {'V*':>9s} {'W*':>9s} {'Z*':>9s} {'||f||':>10s}   Eigenvalues")
print("-" * 86)
for eq in eqs:
    eig_str = ", ".join(
        f"{ev.real:+.4f}{ev.imag:+.4f}i" if abs(ev.imag) > 1e-8 else f"{ev.real:+.4f}"
        for ev in eq.eigenvalues
    )
    print(
        f"{eq.stability:<15s} {eq.state[0]:9.5f} {eq.state[1]:9.5f} {eq.state[2]:9.5f} "
        f"{eq.residual_norm:10.2e}   [{eig_str}]"
    )

assert len(eqs) == 2
eq0 = eqs[0]

# %% [markdown]
# ## 2. Equilibrium Continuation & `1T -> 2T -> 4T` Period-Doubling Cascade
#
# Starting from `eq0`, we trace the equilibrium curve across
# $\delta_V \in [0.38, 0.72]$ with `bif.continue_equilibria`, which traverses the
# saddle-node fold (`LP`) and detects the Hopf bifurcation (`HB`). We then:
#
# 1. Branch-switch from `HB` (`ntst=25`) to obtain the primary `1T` cycle `lc1`,
#    identifying both the **Torus / Neimark–Sacker (`TR`)** point and the first
#    **Period-Doubling (`PD1`)** point.
# 2. Branch-switch from `PD1` with `isw=-1` and doubled mesh resolution
#    (`ntst=50`) to trace the `2T` orbit `lc2` and detect `PD2`.
# 3. Branch-switch from `PD2` (`isw=-1`, `ntst=100`) to trace the `4T` orbit
#    `lc4` and detect `PD3`.

# %%
br_eq = bif.continue_equilibria(
    lb, "d_V", start=eq0, lim=(0.38, 0.72), ds=0.01, dsmax=0.04, nmx=500
)
lps = br_eq.special_points("LP")
hbs = br_eq.special_points("HB")
assert len(lps) == 1 and len(hbs) == 1
lp, hb = lps[0], hbs[0]

lc1 = bif.continue_limit_cycles(
    lb, hb, lim=(0.38, 0.72), ds=0.005, dsmax=0.025, nmx=350, ntst=25
)
trs = lc1.special_points("TR")
pd1s = lc1.special_points("PD")
assert len(trs) == 1 and len(pd1s) == 1
tr1, pd1 = trs[0], pd1s[0]

lc2 = bif.continue_limit_cycles(
    lb, pd1, lim=(0.38, 0.72), ds=0.003, dsmax=0.02, nmx=250, ntst=50, isw=-1
)
pd2s = lc2.special_points("PD")
assert len(pd2s) == 1
pd2 = pd2s[0]

lc4 = bif.continue_limit_cycles(
    lb, pd2, lim=(0.38, 0.72), ds=0.002, dsmax=0.015, nmx=200, ntst=100, isw=-1
)
pd3s = lc4.special_points("PD")
assert len(pd3s) == 1
pd3 = pd3s[0]

feigenbaum_ratio = (pd2.param1 - pd1.param1) / (pd3.param1 - pd2.param1)
print("\nExact AUTO2000 bifurcation points over d_V (C = 0.0):")
for label, sp in [("LP", lp), ("HB", hb), ("TR", tr1), ("PD1", pd1), ("PD2", pd2), ("PD3", pd3)]:
    per_str = f"T = {sp.period:8.4f}" if sp.period is not None else "equilibrium"
    print(f"  {label:<4s}: d_V = {sp.param1:.6f}  ({per_str})  state = {np.round(sp.state, 5)}")
print(f"  Cascade spacing ratio (PD2 - PD1)/(PD3 - PD2) = {feigenbaum_ratio:.3f}")
print(f"  2T period range: {lc2.period[0]:.4f} -> {lc2.period[-1]:.4f}")
print(f"  4T period range: {lc4.period[0]:.4f} -> {lc4.period[-1]:.4f}")

assert abs(lp.param1 - 0.430935) < 1e-3
assert abs(hb.param1 - 0.510522) < 1e-3
assert abs(tr1.param1 - 0.534190) < 1e-3
assert abs(pd1.param1 - 0.572339) < 1e-3 and abs(pd1.period - 10.6514) < 0.05
assert abs(pd2.param1 - 0.577909) < 1e-3
assert abs(pd3.param1 - 0.578917) < 1e-3
assert hb.param1 < tr1.param1 < pd1.param1 < pd2.param1 < pd3.param1

# %% [markdown]
# ### Floquet Multiplier Mechanism: Subcritical `TR` ($|\mu|=1$) vs. Unstable `PD` Cascade ($\mu=-1$)
#
# Inspecting `lc1.eigenvalues` explains **both** the onset of bursting past `TR`
# and why the `PD` cascade acts as an organizing saddle skeleton rather than a
# forward-time attractor:
#
# - Between `HB` ($\delta_V \approx 0.5105$) and `TR` ($\delta_V \approx 0.5342$),
#   the `1T` limit cycle is **stable**: one trivial multiplier sits at $\mu = +1$
#   and the two nontrivial complex-conjugate multipliers lie strictly inside
#   the unit disk ($|\mu| < 1$).
# - At `TR` ($\delta_V \approx 0.5342$), the complex-conjugate pair crosses
#   $|\mu| = 1$ at $\mu \approx 0.5390 \pm 0.8423 i$, flipping the unstable
#   Floquet count `n_unstable` from `0` to `2`. Because `TR` is **subcritical**,
#   nearby orbits spiral outward onto a global mixed-mode bursting attractor.
# - Further along the now-unstable `1T` branch ($\delta_V \approx 0.570$), that
#   unstable complex pair collides on the negative real axis ($\mu < -1$) and
#   splits; one multiplier moves back toward the unit circle and crosses
#   $\mu = -1$ at `PD1` ($\delta_V \approx 0.5723$, `n_unstable: 2 -> 1`).
#   Consequently, `lc2` and `lc4` inherit the remaining real unstable Floquet
#   multiplier ($|\mu| > 1$) as they double `T`: $10.65 \to 21.43 \to 42.92$.

# %%
idx_tr = int(np.argmin(np.abs(lc1.param1 - tr1.param1)))
idx_pd1 = int(np.argmin(np.abs(lc1.param1 - pd1.param1)))
idx_pd2 = int(np.argmin(np.abs(lc2.param1 - pd2.param1)))
idx_pd3 = int(np.argmin(np.abs(lc4.param1 - pd3.param1)))

print("Floquet multipliers at key bifurcation points:")
for name, br, idx in [("TR (lc1)", lc1, idx_tr), ("PD1 (lc1)", lc1, idx_pd1), ("PD2 (lc2)", lc2, idx_pd2), ("PD3 (lc4)", lc4, idx_pd3)]:
    evs = br.eigenvalues[idx]
    ev_txt = ", ".join(f"{e.real:+.4f}{e.imag:+.4f}i (|mu|={abs(e):.4f})" for e in evs)
    print(f"  {name:<10s} d_V={br.param1[idx]:.5f} n_unstable={br.n_unstable[idx]}: {ev_txt}")

assert np.any(np.isclose(np.abs(lc1.eigenvalues[idx_tr]), 1.0, atol=1e-3) & (np.abs(lc1.eigenvalues[idx_tr].imag) > 0.5))
assert np.any(np.isclose(lc1.eigenvalues[idx_pd1].real, -1.0, atol=2e-3))

fig_fl, (ax_uc, ax_per) = plt.subplots(1, 2, figsize=(11.5, 4.3))

theta = np.linspace(0.0, 2.0 * np.pi, 400)
ax_uc.plot(np.cos(theta), np.sin(theta), color="#333333", lw=1.4, ls="--", label=r"Unit circle $|\mu|=1$")
ax_uc.axhline(0.0, color="#cccccc", lw=0.8)
ax_uc.axvline(0.0, color="#cccccc", lw=0.8)

# Collect nontrivial multipliers along lc1 up to d_V = 0.585
mu_re, mu_im, mu_dv = [], [], []
for dv, evs in zip(lc1.param1, lc1.eigenvalues):
    if len(evs) == 0 or dv > 0.585:
        continue
    # Drop the single trivial Floquet multiplier closest to 1+0j
    triv_idx = int(np.argmin(np.abs(evs - 1.0)))
    for j, ev in enumerate(evs):
        if j != triv_idx and ev.real > -3.2:
            mu_re.append(ev.real)
            mu_im.append(ev.imag)
            mu_dv.append(dv)

sc = ax_uc.scatter(mu_re, mu_im, c=mu_dv, cmap="viridis", s=26, zorder=4, label=r"$\mu(\delta_V)$ along $1T$")
cbar = fig_fl.colorbar(sc, ax=ax_uc, fraction=0.046, pad=0.03)
cbar.set_label(r"$\delta_V$")

# Highlight special crossings
ax_uc.scatter([1.0], [0.0], marker="o", s=55, color="#555555", zorder=5, label=r"Trivial $\mu=+1$")
tr_evs = lc1.eigenvalues[idx_tr][np.abs(lc1.eigenvalues[idx_tr].imag) > 0.1]
ax_uc.scatter(tr_evs.real, tr_evs.imag, marker="*", s=140, color="#009E73", edgecolor="#111111", lw=0.8, zorder=7, label=r"TR ($|\mu|=1$ complex)")
ax_uc.scatter([-1.0], [0.0], marker="P", s=110, color="#D55E00", edgecolor="#111111", lw=0.8, zorder=7, label=r"PD ($\mu=-1$ flip)")

ax_uc.set_xlim(-2.8, 1.35)
ax_uc.set_ylim(-1.45, 1.45)
ax_uc.set_aspect("equal")
ax_uc.set_xlabel(r"$\mathrm{Re}(\mu)$")
ax_uc.set_ylabel(r"$\mathrm{Im}(\mu)$")
ax_uc.set_title("Floquet Multipliers in the Complex Plane", fontweight="bold")
ax_uc.legend(loc="lower left", fontsize=7.8, frameon=True, edgecolor="#dddddd")
ax_uc.grid(alpha=0.22)
ax_uc.spines["top"].set_visible(False)
ax_uc.spines["right"].set_visible(False)

# Period-doubling curve T(d_V)
ax_per.plot(lc1.param1, lc1.period, color="#0072B2", lw=2.0, label="1T branch (lc1)")
ax_per.plot(lc2.param1, lc2.period, color="#D55E00", lw=2.0, label="2T branch (lc2)")
ax_per.plot(lc4.param1, lc4.period, color="#CC79A7", lw=2.0, label="4T branch (lc4)")
for lbl, sp, col, mk in [
    ("TR", tr1, "#009E73", "*"),
    ("PD1", pd1, "#D55E00", "P"),
    ("PD2", pd2, "#CC79A7", "P"),
    ("PD3", pd3, "#882255", "P"),
]:
    ax_per.scatter([sp.param1], [sp.period], color=col, marker=mk, s=75, edgecolor="#111111", lw=0.7, zorder=6)
    dx = -0.008 if lbl == "PD1" else 0.003
    dy = 2.0 if lbl != "PD2" else -4.0
    ax_per.annotate(f"{lbl}\n({sp.param1:.4f})", xy=(sp.param1, sp.period), xytext=(sp.param1 + dx, sp.period + dy), fontsize=8, fontweight="bold", color=col)

ax_per.set_xlim(0.505, 0.64)
ax_per.set_ylim(5.0, 52.0)
ax_per.set_xlabel(r"$\delta_V$")
ax_per.set_ylabel(r"Orbit Period $T$")
ax_per.set_title("Period Doubling 1T -> 2T -> 4T (T: 10.65 -> 21.43 -> 42.92)", fontweight="bold")
ax_per.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="#dddddd")
ax_per.grid(alpha=0.22)
ax_per.spines["top"].set_visible(False)
ax_per.spines["right"].set_visible(False)

fig_fl.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Secondary Continuation Over Subcortical Input $I_{\mathrm{ext}}$ ($\delta_V = 0.65$)
#
# In Breakspear et al. (2003) and the `LarterBreakspear` docstring, subcortical
# excitation $I_{\mathrm{ext}}$ acts as the orthogonal bifurcation parameter
# controlling whether the column rests near a hyperpolarized equilibrium,
# enters limit-cycle oscillations, or bursts chaotically. Continuing
# equilibria and periodic orbits over $I_{\mathrm{ext}} \in [-0.05, 0.50]$ at
# fixed $\delta_V = 0.65$, $C = 0.0$ reveals two `LP` folds, two `HB` points,
# and a limit-cycle branch bounded by `TR`, `PD`, and limit-point-of-cycles (`LPC`).

# %%
lb65 = make_lb(d_V=0.65)
eq65 = bif.find_equilibria(lb65)
br_iext = bif.continue_equilibria(
    lb65, "Iext", start=eq65[1], lim=(-0.05, 0.50), ds=0.005, dsmax=0.02, nmx=500
)
hb_iext = [sp for sp in br_iext.special_points("HB") if 0.0 < sp.param1 < 0.50][0]
lc_iext = bif.continue_limit_cycles(
    lb65, hb_iext, lim=(-0.05, 0.50), ds=0.005, dsmax=0.02, nmx=300, ntst=30
)

print("Secondary Iext continuation (d_V = 0.65, C = 0.0):")
for sp in br_iext.special_points():
    if sp.kind != "EP":
        print(f"  Eq {sp.kind:<3s}: Iext = {sp.param1:+.5f}, V* = {sp.state[0]:+.5f}")
for sp in lc_iext.special_points():
    if sp.kind != "EP":
        print(f"  LC {sp.kind:<3s}: Iext = {sp.param1:+.5f}, T = {sp.period:.3f}")

fig_iext, ax_iext = plt.subplots(figsize=(6.8, 4.0))
for st, ls in [(True, "-"), (False, "--")]:
    mask_eq = (br_iext.stable == st) & (br_iext.param1 >= -0.05) & (br_iext.param1 <= 0.50) & (br_iext.u[:, 0] > -1.2)
    # Plot segmented by index continuity to avoid chords across folds
    idx_seg = np.where(mask_eq)[0]
    if idx_seg.size:
        splits = np.where(np.diff(idx_seg) > 1)[0] + 1
        for chunk in np.split(idx_seg, splits):
            ax_iext.plot(br_iext.param1[chunk], br_iext.u[chunk, 0], color="#222222", ls=ls, lw=1.8, label=("Stable eq" if st and chunk[0] == idx_seg[0] else ("Unstable eq" if not st and chunk[0] == idx_seg[0] else None)))

ax_iext.plot(lc_iext.param1, lc_iext.u[:, 0], color="#0072B2", lw=1.7, ls="--", label=r"LC $V_{\max}, V_{\min}$")
ax_iext.plot(lc_iext.param1, lc_iext.u_min[:, 0], color="#0072B2", lw=1.7, ls="--")
for sp in br_iext.special_points("LP") + [hb_iext]:
    col = "#1f5aa6" if sp.kind == "LP" else "#c0392b"
    mk = "o" if sp.kind == "LP" else "s"
    ax_iext.scatter([sp.param1], [sp.state[0]], color=col, marker=mk, s=55, zorder=6)
    ax_iext.annotate(f"{sp.kind} ({sp.param1:.3f})", xy=(sp.param1, sp.state[0]), xytext=(6, 5), textcoords="offset points", fontsize=8, fontweight="bold", color=col)
for sp in lc_iext.special_points("TR") + lc_iext.special_points("PD"):
    if sp.param1 > 0.25:
        col = "#009E73" if sp.kind == "TR" else "#D55E00"
        ax_iext.scatter([sp.param1], [sp.state[0]], color=col, marker="*", s=80, zorder=7)

ax_iext.set_xlim(-0.05, 0.48)
ax_iext.set_ylim(-0.65, 0.20)
ax_iext.set_xlabel(r"Subcortical input $I_{\mathrm{ext}}$")
ax_iext.set_ylabel(r"Membrane potential $V$")
ax_iext.set_title(r"Secondary Bifurcation Scan over $I_{\mathrm{ext}}$ at $\delta_V = 0.65,\; C = 0$", fontweight="bold")
ax_iext.legend(loc="lower left", fontsize=8.2, frameon=True, edgecolor="#dddddd")
ax_iext.grid(alpha=0.22)
ax_iext.spines["top"].set_visible(False)
ax_iext.spines["right"].set_visible(False)
fig_iext.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Oriented Poincaré Section $\Sigma$ & Fast Parameter Sweep (MatCont §5.2)
#
# Following **Cl MatCont §5.2 (`testPoincare`)**, we replace continuous-time 3D
# flow monitoring with an oriented Poincaré cross-section
#
# $$\Sigma = \bigl\{(V, W, Z) \in \mathbb{R}^3 : W = W_0,\; \dot{W} < 0\bigr\}, \qquad W_0 = 0.235.$$
#
# Why $W_0 = 0.235$? At the Hopf point ($\delta_V \approx 0.5105$), the
# equilibrium sits at $W^* \approx 0.2282$. Choosing $W_0 = 0.235$ ensures that
# **every** stable $1T$ cycle for $\delta_V \ge 0.512$, every subthreshold turn
# around the unstable `lc1`/`lc2` ghost, and every post-spike hyperpolarized
# return on the bursting/chaotic attractor crosses $\Sigma$ transversely with
# $\dot{W} < 0$.
#
# We use two complementary integrators:
# - **Event-based exact root-finding** (`scipy.integrate.solve_ivp` +
#   `_cpp.bifurcation.eval_node_f` + `events=...`) for representative regimes:
#   - $\delta_V = 0.525$ (stable `1T` cycle between `HB` and `TR`),
#   - $\delta_V = 0.555$ (past subcritical `TR`: periodic mixed-mode bursting),
#   - $\delta_V = 0.575$ (between `PD1` and `PD2`: periodic bursting guided by
#     the unstable `2T` saddle `lc2`),
#   - $\delta_V = 0.5785$ (between `PD2` and `PD3`: periodic bursting guided by
#     the unstable `4T` saddle `lc4`),
#   - $\delta_V = 0.630$ (periodic relaxation bursting window),
#   - $\delta_V = 0.660$ (chaotic mixed-mode bursting attractor!).
# - **Fast vectorized/JIT RK4 sweep** over 166 values of $\delta_V \in [0.505, 0.670]$
#   (discarding $t < 1200$ transient, recording $t \in [1200, 3000]$) to trace the
#   empirical **Poincaré orbit diagram $V_n(\delta_V)$**.

# %%
W0_SECTION = 0.235


def integrate_poincare_cpp(d_V, t_end=3500.0, t_burn=1500.0, y0=(-0.18, 0.23, 0.115), W0=W0_SECTION):
    """Integrate uncoupled LarterBreakspear via _cpp.bifurcation.eval_node_f with Poincaré events."""
    m = make_lb(d_V=d_V)
    p = pack_lb_params(m)

    def rhs(_t, y):
        return _cpp.bifurcation.eval_node_f(_LB_MODEL_ID, np.asarray(y, dtype=np.float64), p)

    def poincare_event(_t, y):
        return y[1] - W0

    poincare_event.terminal = False
    poincare_event.direction = -1.0

    sol = solve_ivp(
        rhs, (0.0, t_end), np.asarray(y0, dtype=np.float64),
        method="RK45", rtol=1e-7, atol=1e-9, max_step=0.5, events=poincare_event,
    )
    te = sol.t_events[0]
    ye = sol.y_events[0]
    mask_t = sol.t >= t_burn
    mask_e = te >= t_burn
    return {
        "t": sol.t[mask_t],
        "y": sol.y[:, mask_t],
        "t_cross": te[mask_e],
        "y_cross": ye[mask_e],
    }


rep_dvs = [0.525, 0.555, 0.575, 0.5785, 0.630, 0.660]
rep_trajs = {
    dv: integrate_poincare_cpp(dv, t_end=(5200.0 if dv == 0.660 else 2500.0), t_burn=1500.0)
    for dv in rep_dvs
}

print(f"Representative trajectories on Sigma = {{W = {W0_SECTION}, dW/dt < 0}} (t_burn = 1500):")
for dv, res in rep_trajs.items():
    yc = res["y_cross"]
    V_t = res["y"][0]
    t_arr = res["t"]
    spk_idx = np.where((V_t[:-1] < 0.0) & (V_t[1:] >= 0.0))[0]
    isis = np.diff(t_arr[spk_idx]) if len(spk_idx) > 1 else np.array([])
    isi_str = f"{isis.mean():6.2f} +/- {isis.std():.2f}" if len(isis) else "subthreshold"
    uniq = len(np.unique(np.round(yc[:, 0], 3))) if len(yc) else 0
    print(
        f"  d_V = {dv:.4f}: crossings = {len(yc):3d}, unique V_n = {uniq:2d}, "
        f"V_n in [{yc[:, 0].min():+.4f}, {yc[:, 0].max():+.4f}], ISI = {isi_str}"
    )

assert len(np.unique(np.round(rep_trajs[0.525]["y_cross"][:, 0], 3))) == 1
assert len(np.unique(np.round(rep_trajs[0.660]["y_cross"][:, 0], 3))) >= 15

# Fast 90-point Poincaré orbit diagram sweep over d_V in [0.505, 0.670]
def _extract_scalar_params():
    m = make_lb(d_V=0.55)
    keys = [
        "gCa", "gK", "gL", "phi", "gNa", "TK", "TCa", "TNa", "VCa", "VK", "VL", "VNa",
        "d_K", "tau_K", "d_Na", "d_Ca", "aei", "aie", "b", "ane", "ani", "aee", "Iext",
        "rNMDA", "VT", "ZT", "d_Z", "QV_max", "QZ_max", "t_scale",
    ]
    return tuple(float(np.asarray(getattr(m, k)).ravel()[0]) for k in keys)


if _HAS_NUMBA:
    @numba.njit
    def _sweep_poincare_numba(d_Vs, params, dt=0.05, n_burn=20000, n_rec=22000, W0=W0_SECTION):
        (gCa, gK, gL, phi, gNa, TK, TCa, TNa, VCa, VK, VL, VNa,
         d_K, tau_K, d_Na, d_Ca, aei, aie, b, ane, ani, aee, Iext,
         rNMDA, VT, ZT, d_Z, QV_max, QZ_max, t_scale) = params
        n_dv = len(d_Vs)
        max_hits = 350
        cross_V = np.full((n_dv, max_hits), np.nan)
        n_hits = np.zeros(n_dv, dtype=np.int64)
        for idx in range(n_dv):
            dV_p = d_Vs[idx]
            V, W, Z = -0.18, 0.23, 0.115
            for step in range(n_burn + n_rec):
                Vp, Wp = V, W
                mCa = 0.5*(1.0+np.tanh((V-TCa)/d_Ca)); mNa = 0.5*(1.0+np.tanh((V-TNa)/d_Na)); mK = 0.5*(1.0+np.tanh((V-TK)/d_K))
                QV = 0.5*QV_max*(1.0+np.tanh((V-VT)/dV_p)); QZ = 0.5*QZ_max*(1.0+np.tanh((Z-ZT)/d_Z))
                k1V = t_scale*(-(gCa+rNMDA*aee*QV)*mCa*(V-VCa)-gK*W*(V-VK)-gL*(V-VL)-(gNa*mNa+aee*QV)*(V-VNa)-aie*Z*QZ+ane*Iext)
                k1W = t_scale*phi*(mK-W)/tau_K; k1Z = t_scale*b*(ani*Iext+aei*V*QV)
                V2=V+0.5*dt*k1V; W2=W+0.5*dt*k1W; Z2=Z+0.5*dt*k1Z
                mCa = 0.5*(1.0+np.tanh((V2-TCa)/d_Ca)); mNa = 0.5*(1.0+np.tanh((V2-TNa)/d_Na)); mK = 0.5*(1.0+np.tanh((V2-TK)/d_K))
                QV = 0.5*QV_max*(1.0+np.tanh((V2-VT)/dV_p)); QZ = 0.5*QZ_max*(1.0+np.tanh((Z2-ZT)/d_Z))
                k2V = t_scale*(-(gCa+rNMDA*aee*QV)*mCa*(V2-VCa)-gK*W2*(V2-VK)-gL*(V2-VL)-(gNa*mNa+aee*QV)*(V2-VNa)-aie*Z2*QZ+ane*Iext)
                k2W = t_scale*phi*(mK-W2)/tau_K; k2Z = t_scale*b*(ani*Iext+aei*V2*QV)
                V3=V+0.5*dt*k2V; W3=W+0.5*dt*k2W; Z3=Z+0.5*dt*k2Z
                mCa = 0.5*(1.0+np.tanh((V3-TCa)/d_Ca)); mNa = 0.5*(1.0+np.tanh((V3-TNa)/d_Na)); mK = 0.5*(1.0+np.tanh((V3-TK)/d_K))
                QV = 0.5*QV_max*(1.0+np.tanh((V3-VT)/dV_p)); QZ = 0.5*QZ_max*(1.0+np.tanh((Z3-ZT)/d_Z))
                k3V = t_scale*(-(gCa+rNMDA*aee*QV)*mCa*(V3-VCa)-gK*W3*(V3-VK)-gL*(V3-VL)-(gNa*mNa+aee*QV)*(V3-VNa)-aie*Z3*QZ+ane*Iext)
                k3W = t_scale*phi*(mK-W3)/tau_K; k3Z = t_scale*b*(ani*Iext+aei*V3*QV)
                V4=V+dt*k3V; W4=W+dt*k3W; Z4=Z+dt*k3Z
                mCa = 0.5*(1.0+np.tanh((V4-TCa)/d_Ca)); mNa = 0.5*(1.0+np.tanh((V4-TNa)/d_Na)); mK = 0.5*(1.0+np.tanh((V4-TK)/d_K))
                QV = 0.5*QV_max*(1.0+np.tanh((V4-VT)/dV_p)); QZ = 0.5*QZ_max*(1.0+np.tanh((Z4-ZT)/d_Z))
                k4V = t_scale*(-(gCa+rNMDA*aee*QV)*mCa*(V4-VCa)-gK*W4*(V4-VK)-gL*(V4-VL)-(gNa*mNa+aee*QV)*(V4-VNa)-aie*Z4*QZ+ane*Iext)
                k4W = t_scale*phi*(mK-W4)/tau_K; k4Z = t_scale*b*(ani*Iext+aei*V4*QV)
                V += (dt/6.0)*(k1V+2*k2V+2*k3V+k4V)
                W += (dt/6.0)*(k1W+2*k2W+2*k3W+k4W)
                Z += (dt/6.0)*(k1Z+2*k2Z+2*k3Z+k4Z)
                if step >= n_burn and Wp >= W0 and W < W0:
                    frac = (W0 - Wp) / (W - Wp)
                    h = n_hits[idx]
                    if h < max_hits:
                        cross_V[idx, h] = Vp + frac * (V - Vp)
                        n_hits[idx] = h + 1
        return n_hits, cross_V


def sweep_poincare_orbit(d_Vs):
    """Run vectorized RK4 sweep across d_Vs and collect Sigma crossings after burn-in."""
    params = _extract_scalar_params()
    if _HAS_NUMBA:
        n_hits, cross_V = _sweep_poincare_numba(d_Vs, params)
        dv_pts, v_pts = [], []
        for idx, dv in enumerate(d_Vs):
            nh = int(n_hits[idx])
            if nh > 0:
                dv_pts.append(np.full(nh, dv))
                v_pts.append(cross_V[idx, :nh])
        return np.concatenate(dv_pts), np.concatenate(v_pts)

    (gCa, gK, gL, phi, gNa, TK, TCa, TNa, VCa, VK, VL, VNa,
     d_K, tau_K, d_Na, d_Ca, aei, aie, b, ane, ani, aee, Iext,
     rNMDA, VT, ZT, d_Z, QV_max, QZ_max, t_scale) = params

    def f_vec(V, W, Z):
        m_Ca = 0.5 * (1.0 + np.tanh((V - TCa) / d_Ca))
        m_Na = 0.5 * (1.0 + np.tanh((V - TNa) / d_Na))
        m_K = 0.5 * (1.0 + np.tanh((V - TK) / d_K))
        QV = 0.5 * QV_max * (1.0 + np.tanh((V - VT) / d_Vs))
        QZ = 0.5 * QZ_max * (1.0 + np.tanh((Z - ZT) / d_Z))
        dV = t_scale * (-(gCa + rNMDA * aee * QV) * m_Ca * (V - VCa) - gK * W * (V - VK) - gL * (V - VL) - (gNa * m_Na + aee * QV) * (V - VNa) - aie * Z * QZ + ane * Iext)
        dW = t_scale * phi * (m_K - W) / tau_K
        dZ = t_scale * b * (ani * Iext + aei * V * QV)
        return dV, dW, dZ

    dt, n_burn, n_rec = 0.06, 20000, 30000
    V = np.full(len(d_Vs), -0.18)
    W = np.full(len(d_Vs), 0.23)
    Z = np.full(len(d_Vs), 0.115)
    dv_pts, v_pts = [], []
    for step in range(n_burn + n_rec):
        Vp, Wp = V, W
        k1V, k1W, k1Z = f_vec(V, W, Z)
        k2V, k2W, k2Z = f_vec(V + 0.5 * dt * k1V, W + 0.5 * dt * k1W, Z + 0.5 * dt * k1Z)
        k3V, k3W, k3Z = f_vec(V + 0.5 * dt * k2V, W + 0.5 * dt * k2W, Z + 0.5 * dt * k2Z)
        k4V, k4W, k4Z = f_vec(V + dt * k3V, W + dt * k3W, Z + dt * k3Z)
        V = V + (dt / 6.0) * (k1V + 2.0 * k2V + 2.0 * k3V + k4V)
        W = W + (dt / 6.0) * (k1W + 2.0 * k2W + 2.0 * k3W + k4W)
        Z = Z + (dt / 6.0) * (k1Z + 2.0 * k2Z + 2.0 * k3Z + k4Z)
        if step >= n_burn:
            hit = np.where((Wp >= W0_SECTION) & (W < W0_SECTION))[0]
            if hit.size:
                frac = (W0_SECTION - Wp[hit]) / (W[hit] - Wp[hit])
                dv_pts.append(d_Vs[hit])
                v_pts.append(Vp[hit] + frac * (V[hit] - Vp[hit]))
    return np.concatenate(dv_pts), np.concatenate(v_pts)


t_sw = time.perf_counter()
dV_grid = np.linspace(0.505, 0.670, 166)
orbit_dv, orbit_v = sweep_poincare_orbit(dV_grid)
print(f"Poincare sweep ({len(dV_grid)} d_V values, {len(orbit_v)} crossings) finished in {time.perf_counter() - t_sw:.2f}s")
assert len(orbit_v) > 2000

# %% [markdown]
# ## 5. Publication 2×2 Summary Figure & Time-Series Diagnostics
#
# We now assemble the 4-panel figure saved to
# `figures/bifurcation_larter_breakspear_poincare.png`:
#
# - **(a)** AUTO2000 1D bifurcation diagram ($V$ vs. $\delta_V$) showing `br_eq`
#   (`LP`, `HB`), the `1T` cycle `lc1` (`TR`, `PD1`), and a zoomed inset
#   resolving the `1T -> 2T -> 4T` period-doubling cascade (`PD1 -> PD2 -> PD3`).
# - **(b)** 3D phase space $(V, W, Z)$ with the translucent oriented Poincaré
#   plane $\Sigma = \{W = 0.235,\; \dot{W} < 0\}$, overlaying the stable `1T` cycle
#   ($\delta_V = 0.525$), the unstable organizing `2T` saddle orbit (`PD2` AUTO
#   collocation mesh), periodic bursting ($\delta_V = 0.575$), and the chaotic
#   bursting attractor ($\delta_V = 0.660$).
# - **(c)** Empirical Poincaré orbit diagram $V_n(\delta_V)$ on $\Sigma$ across
#   $\delta_V \in [0.505, 0.670]$, overlaid with exact AUTO vertical dashed
#   markers for `HB`, `TR`, `PD1`, `PD2`, and `PD3`.
# - **(d)** Oriented Poincaré slice $(V_n, Z_n)$ on $\Sigma$, contrasting the
#   `1T` fixed point ($\delta_V = 0.525$), periodic mixed-mode orbits
#   ($\delta_V = 0.575, 0.630$), and the folded chaotic attractor ($\delta_V = 0.660$).

# %%
plt.rcParams.update({
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.8,
})

fig = plt.figure(figsize=(13.8, 9.6), constrained_layout=False)
gs = gridspec.GridSpec(
    2, 2, figure=fig,
    left=0.065, right=0.975, bottom=0.068, top=0.935,
    wspace=0.22, hspace=0.27,
)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1], projection="3d")
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

# ---------------------------------------------------------------------------
# Panel (a): 1D AUTO2000 Bifurcation Diagram + PD Cascade Inset
# ---------------------------------------------------------------------------
def _plot_eq_segments(ax, br):
    mask_dom = (br.param1 >= 0.38) & (br.param1 <= 0.72) & (br.u[:, 0] > -0.65)
    for st, ls, lbl in [(True, "-", "Stable eq"), (False, "--", "Unstable eq")]:
        idx = np.where(mask_dom & (br.stable == st))[0]
        if idx.size == 0:
            continue
        chunks = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        for ci, ch in enumerate(chunks):
            ax.plot(br.param1[ch], br.u[ch, 0], color="#222222", ls=ls, lw=1.8, label=(lbl if ci == 0 else None))


_plot_eq_segments(ax_a, br_eq)

# LC1 split at TR (0.5342) into stable and unstable segments
st1 = lc1.stable
tr_cut = int(np.where(~st1)[0][0]) if np.any(~st1) else len(lc1)
ax_a.plot(lc1.param1[:tr_cut], lc1.u[:tr_cut, 0], color="#0072B2", lw=2.1, label="Stable 1T (lc1)")
ax_a.plot(lc1.param1[:tr_cut], lc1.u_min[:tr_cut, 0], color="#0072B2", lw=2.1)
ax_a.plot(lc1.param1[tr_cut - 1:], lc1.u[tr_cut - 1:, 0], color="#0072B2", lw=1.5, ls="--", alpha=0.85, label="Unstable 1T (lc1)")
ax_a.plot(lc1.param1[tr_cut - 1:], lc1.u_min[tr_cut - 1:, 0], color="#0072B2", lw=1.5, ls="--", alpha=0.85)
ax_a.plot(lc2.param1, lc2.u[:, 0], color="#D55E00", lw=1.5, ls=":", label="2T (lc2)")
ax_a.plot(lc2.param1, lc2.u_min[:, 0], color="#D55E00", lw=1.5, ls=":")
ax_a.plot(lc4.param1, lc4.u[:, 0], color="#CC79A7", lw=1.4, ls="-.", label="4T (lc4)")
ax_a.plot(lc4.param1, lc4.u_min[:, 0], color="#CC79A7", lw=1.4, ls="-.")

sp_styles = [
    ("LP", lp, "#1f5aa6", "o", (12, -4)),
    ("HB", hb, "#c0392b", "s", (-46, 14)),
    ("TR", tr1, "#009E73", "*", (-42, 13)),
    ("PD1", pd1, "#D55E00", "P", (-36, 14)),
]
for lbl, sp, col, mk, offset in sp_styles:
    ax_a.scatter([sp.param1], [sp.state[0]], color=col, marker=mk, s=78 if mk == "*" else 52, edgecolor="white", lw=0.7, zorder=7)
    ax_a.annotate(
        f"{lbl} ({sp.param1:.4f})",
        xy=(sp.param1, sp.state[0]),
        xytext=offset,
        textcoords="offset points",
        fontsize=7.7,
        fontweight="bold",
        color=col,
        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
    )

ax_a.set_xlim(0.385, 0.71)
ax_a.set_ylim(-0.56, 0.06)
ax_a.set_xlabel(r"Excitatory threshold spread $\delta_V$")
ax_a.set_ylabel(r"Membrane potential $V$")
ax_a.set_title("(a) AUTO2000 Equilibria & Period-Doubling Cascade", fontweight="bold", loc="left")
ax_a.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, edgecolor="#dddddd")
ax_a.grid(alpha=0.22)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# Zoom inset placed cleanly in the open lower-right quadrant well below lc4
ax_ins = ax_a.inset_axes([0.53, 0.05, 0.44, 0.28])
ax_ins.plot(lc1.param1, lc1.u[:, 0], color="#0072B2", lw=1.5, ls="--")
ax_ins.plot(lc2.param1, lc2.u[:, 0], color="#D55E00", lw=1.8, ls=":")
ax_ins.plot(lc4.param1, lc4.u[:, 0], color="#CC79A7", lw=1.6, ls="-.")
ins_labels = [
    ("PD1", pd1, "#D55E00", (0.5710, -0.084)),
    ("PD2", pd2, "#CC79A7", (0.5742, -0.073)),
    ("PD3", pd3, "#882255", (0.5794, -0.098)),
]
for lbl, sp, col, txt_xy in ins_labels:
    ax_ins.scatter([sp.param1], [sp.state[0]], color=col, marker="P", s=42, zorder=7)
    ax_ins.annotate(
        f"{lbl} ({sp.param1:.4f})",
        xy=(sp.param1, sp.state[0]),
        xytext=txt_xy,
        fontsize=6.6,
        fontweight="bold",
        color=col,
        arrowprops=dict(arrowstyle="-", color=col, lw=0.65),
    )
ax_ins.set_xlim(0.5705, 0.5845)
ax_ins.set_ylim(-0.106, -0.065)
ax_ins.set_xticks([0.572, 0.578, 0.583])
ax_ins.set_yticks([-0.10, -0.08])
ax_ins.set_title("PD cascade zoom", fontsize=7.4, pad=2)
ax_ins.tick_params(labelsize=6.5)
ax_ins.grid(alpha=0.22)

# ---------------------------------------------------------------------------
# Panel (b): 3D Phase Space (V, W, Z) + Oriented Poincare Plane Sigma
# ---------------------------------------------------------------------------
vv_s, zz_s = np.meshgrid(np.linspace(-0.58, 0.38, 10), np.linspace(0.095, 0.26, 10))
ww_s = np.full_like(vv_s, W0_SECTION)
ax_b.plot_surface(vv_s, ww_s, zz_s, color="#88ccee", alpha=0.18, edgecolor="none", zorder=1)

# Chaotic bursting (d_V = 0.660), periodic bursting (d_V = 0.575), stable 1T (d_V = 0.525)
y660 = rep_trajs[0.660]["y"]
y575 = rep_trajs[0.575]["y"]
y525 = rep_trajs[0.525]["y"]
ax_b.plot(y660[0, -9000:], y660[1, -9000:], y660[2, -9000:], color="#CC3311", lw=0.75, alpha=0.75, label=r"Chaotic ($\delta_V=0.660$)")
ax_b.plot(y575[0, -4500:], y575[1, -4500:], y575[2, -4500:], color="#009E73", lw=1.2, alpha=0.9, label=r"Periodic burst ($\delta_V=0.575$)")
ax_b.plot(y525[0, -1000:], y525[1, -1000:], y525[2, -1000:], color="#0072B2", lw=2.0, label=r"Stable $1T$ ($\delta_V=0.525$)")

# Unstable organizing 2T saddle orbit from AUTO collocation mesh at PD2
ups_pd2 = np.asarray(pd2._restart["ups"], dtype=np.float64)
ax_b.plot(ups_pd2[:, 0], ups_pd2[:, 1], ups_pd2[:, 2], color="#E69F00", lw=1.7, ls="--", label="Unstable 2T (PD2 mesh)")

# Poincare section crossing dots on Sigma for chaotic d_V = 0.660
yc660 = rep_trajs[0.660]["y_cross"]
ax_b.scatter(yc660[:, 0], yc660[:, 1], yc660[:, 2], color="#111111", s=16, depthshade=False, zorder=9, label=r"$\Sigma$ crossings ($W=0.235$)")

ax_b.set_xlim(-0.58, 0.38)
ax_b.set_ylim(0.02, 0.76)
ax_b.set_zlim(0.095, 0.255)
ax_b.view_init(elev=22, azim=-56)
ax_b.set_xlabel("$V$", labelpad=4)
ax_b.set_ylabel("$W$", labelpad=4)
ax_b.set_zlabel("$Z$", labelpad=4)
ax_b.set_title(r"(b) 3D Phase Space & Poincaré Section $\Sigma$", fontweight="bold", loc="left", pad=6)
ax_b.legend(loc="upper left", fontsize=7.3, frameon=True, edgecolor="#dddddd")

# ---------------------------------------------------------------------------
# Panel (c): Empirical Poincare Orbit Diagram V_n(d_V)
# ---------------------------------------------------------------------------
ax_c.scatter(orbit_dv, orbit_v, s=3.2, color="#1f4e79", alpha=0.58, edgecolors="none", rasterized=True, label=r"$\Sigma$ crossings $V_n$")

v_markers = [
    ("HB", hb.param1, "#c0392b", "-", 0.002, -0.34, "left"),
    ("TR", tr1.param1, "#009E73", "--", 0.002, -0.34, "left"),
    ("PD1", pd1.param1, "#D55E00", "--", -0.002, -0.35, "right"),
    ("PD2", pd2.param1, "#CC79A7", ":", 0.0025, -0.29, "left"),
    ("PD3", pd3.param1, "#882255", "-.", 0.0025, -0.40, "left"),
]
for lbl, xval, col, ls, xoff, y_txt, ha_align in v_markers:
    ax_c.axvline(xval, color=col, ls=ls, lw=1.35, alpha=0.9)
    ax_c.text(xval + xoff, y_txt, lbl, color=col, fontsize=7.7, fontweight="bold", ha=ha_align, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))

ax_c.set_xlim(0.505, 0.670)
ax_c.set_ylim(-0.57, -0.14)
ax_c.set_xlabel(r"Excitatory threshold spread $\delta_V$")
ax_c.set_ylabel(r"Poincaré intersection $V_n$")
ax_c.set_title(r"(c) Empirical Poincaré Orbit Diagram on $\Sigma = \{W=0.235,\; \dot{W}<0\}$", fontweight="bold", loc="left")
ax_c.grid(alpha=0.22)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)

# ---------------------------------------------------------------------------
# Panel (d): Oriented Poincare Slice (V_n, Z_n) on Sigma + Subthreshold Fold Inset
# ---------------------------------------------------------------------------
yc525 = rep_trajs[0.525]["y_cross"]
yc575 = rep_trajs[0.575]["y_cross"]
yc630 = rep_trajs[0.630]["y_cross"]

ax_d.scatter(yc660[:, 0], yc660[:, 2], s=18, color="#CC3311", alpha=0.72, label=r"Chaotic ($\delta_V=0.660$)")
ax_d.scatter(yc630[:, 0], yc630[:, 2], s=68, marker="s", facecolors="none", edgecolors="#6A3D9A", lw=1.6, zorder=6, label=r"Periodic burst ($\delta_V=0.630$)")
ax_d.scatter(yc575[:, 0], yc575[:, 2], s=68, marker="^", facecolors="none", edgecolors="#009E73", lw=1.6, zorder=6, label=r"Periodic burst ($\delta_V=0.575$)")
ax_d.scatter(yc525[:1, 0], yc525[:1, 2], s=82, marker="o", color="#0072B2", edgecolor="white", lw=0.9, zorder=7, label=r"$1T$ fixed point ($\delta_V=0.525$)")

ax_d.annotate(
    "Post-spike hyperpolarized\nrefractory strip",
    xy=(-0.515, 0.233), xytext=(-0.445, 0.208),
    arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
    fontsize=7.7, color="#333333",
)

# Clean inset zooming into the subthreshold chaotic fold
ax_d_ins = ax_d.inset_axes([0.08, 0.14, 0.44, 0.38])
ax_d_ins.scatter(yc660[:, 0], yc660[:, 2], s=14, color="#CC3311", alpha=0.78)
ax_d_ins.scatter(yc630[:, 0], yc630[:, 2], s=48, marker="s", facecolors="none", edgecolors="#6A3D9A", lw=1.3, zorder=6)
ax_d_ins.scatter(yc575[:, 0], yc575[:, 2], s=48, marker="^", facecolors="none", edgecolors="#009E73", lw=1.3, zorder=6)
ax_d_ins.scatter(yc525[:1, 0], yc525[:1, 2], s=55, marker="o", color="#0072B2", edgecolor="white", lw=0.7, zorder=7)
ax_d_ins.set_xlim(-0.270, -0.180)
ax_d_ins.set_ylim(0.106, 0.126)
ax_d_ins.set_xticks([-0.26, -0.22, -0.19])
ax_d_ins.set_yticks([0.110, 0.120])
ax_d_ins.set_title("Subthreshold chaotic fold", fontsize=7.4, pad=2)
ax_d_ins.tick_params(labelsize=6.6)
ax_d_ins.grid(alpha=0.22)

ax_d.set_xlim(-0.56, -0.15)
ax_d.set_ylim(0.100, 0.252)
ax_d.set_xlabel(r"Poincaré crossing $V_n$")
ax_d.set_ylabel(r"Slow inhibition $Z_n$")
ax_d.set_title(r"(d) Oriented Poincaré Slice $(V_n, Z_n)$ on $\Sigma$", fontweight="bold", loc="left")
ax_d.legend(loc="upper right", frameon=True, edgecolor="#dddddd")
ax_d.grid(alpha=0.22)
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)

fig.suptitle(
    "Larter–Breakspear Uncoupled Column (C = 0): Bifurcation Cascade, 3D Phase Space & Poincaré Map",
    fontsize=12.4, fontweight="bold", y=0.978,
)
fig_out = _FIG_DIR / "bifurcation_larter_breakspear_poincare.png"
fig.savefig(fig_out, dpi=200)
print(f"\nSaved 2x2 summary figure to: {fig_out}")
plt.show()

# %% [markdown]
# ## 6. Voltage Time Series & First-Return Map $(V_n, V_{n+1})$
#
# Finally, we plot the continuous-time trajectories $V(t)$ and $Z(t)$ alongside
# the discrete-time first-return map $(V_n, V_{n+1})$ on $\Sigma$ for
# $\delta_V \in \{0.525, 0.555, 0.575, 0.660\}$. Every `1T` cycle sits on the
# identity diagonal $V_{n+1} = V_n$, whereas mixed-mode bursting and chaotic
# trajectories alternate between the subthreshold spiral neighborhood and the
# post-spike refractory branch.

# %%
fig_ts, (ax_ts, ax_ret) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.45, 1.0]})

ts_specs = [
    (0.525, "#0072B2", r"$\delta_V=0.525$ (1T)"),
    (0.555, "#E69F00", r"$\delta_V=0.555$ (periodic burst)"),
    (0.660, "#CC3311", r"$\delta_V=0.660$ (chaotic)"),
]
for offset_idx, (dv, col, lbl) in enumerate(ts_specs):
    t_seg = rep_trajs[dv]["t"]
    V_seg = rep_trajs[dv]["y"][0]
    m_win = (t_seg >= 1500.0) & (t_seg <= 2050.0)
    ax_ts.plot(t_seg[m_win] - 1500.0, V_seg[m_win] + 1.05 * (2 - offset_idx), color=col, lw=1.25, label=lbl)

ax_ts.set_xlim(0.0, 550.0)
ax_ts.set_yticks([0.0, 1.05, 2.10])
ax_ts.set_yticklabels([r"$\delta_V=0.660$", r"$\delta_V=0.555$", r"$\delta_V=0.525$"])
ax_ts.set_xlabel(r"Time $t - 1500$")
ax_ts.set_ylabel(r"$V(t)$ (offset traces)")
ax_ts.set_title("Time Series Across Dynamical Regimes", fontweight="bold")
ax_ts.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="#dddddd")
ax_ts.grid(alpha=0.22)
ax_ts.spines["top"].set_visible(False)
ax_ts.spines["right"].set_visible(False)

# First-return map V_{n+1} vs V_n
diag_lim = np.array([-0.56, -0.15])
ax_ret.plot(diag_lim, diag_lim, color="#555555", ls="--", lw=1.1, label=r"$V_{n+1} = V_n$")
for dv, col, mk, sz, lbl in [
    (0.660, "#CC3311", "o", 18, r"Chaotic ($\delta_V=0.660$)"),
    (0.575, "#009E73", "^", 62, r"Periodic burst ($\delta_V=0.575$)"),
    (0.525, "#0072B2", "o", 75, r"$1T$ fixed point ($\delta_V=0.525$)"),
]:
    vc = rep_trajs[dv]["y_cross"][:, 0]
    if len(vc) >= 2:
        ax_ret.scatter(vc[:-1], vc[1:], color=col, marker=mk, s=sz, alpha=0.78, label=lbl, zorder=5)

ax_ret.set_xlim(-0.56, -0.15)
ax_ret.set_ylim(-0.56, -0.15)
ax_ret.set_aspect("equal")
ax_ret.set_xlabel(r"$V_n$")
ax_ret.set_ylabel(r"$V_{n+1}$")
ax_ret.set_title(r"Poincaré First-Return Map $(V_n, V_{n+1})$", fontweight="bold")
ax_ret.legend(loc="lower left", fontsize=7.6, frameon=True, edgecolor="#dddddd")
ax_ret.grid(alpha=0.22)
ax_ret.spines["top"].set_visible(False)
ax_ret.spines["right"].set_visible(False)

fig_ts.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Summary & Takeaways
#
# - **Uncoupled column setup (`C = 0.0`)**: Setting `C = np.array([0.0])` isolates
#   the single Larter–Breakspear column (`Iext`, `aee`, `aei`, `aie`, `ane`, `ani`,
#   `rNMDA`) without diluting local self-excitation `aee * QV`.
# - **AUTO2000 Torus & `1T -> 2T -> 4T` cascade**: Continuation over `d_V`
#   locates `LP` ($\approx 0.4309$), `HB` ($\approx 0.5105$), `TR` ($\approx 0.5342$),
#   and three period-doublings `PD1` ($\approx 0.5723$, $T \approx 10.65$),
#   `PD2` ($\approx 0.5779$, $T \approx 21.43$), and `PD3` ($\approx 0.5789$,
#   $T \approx 42.92$) with spacing ratio $\approx 5.53$.
# - **Floquet geometry explains bursting**: Because `TR` is subcritical
#   ($\mu \approx 0.539 \pm 0.842 i$, $|\mu| = 1$, `n_unstable: 0 -> 2`), the
#   `1T -> 2T -> 4T` branches carry an unstable Floquet direction and act as a
#   3D organizing saddle core inside a global mixed-mode bursting and chaotic
#   attractor.
# - **Oriented Poincaré map $\Sigma = \{W = 0.235,\; \dot{W} < 0\}$**: Both
#   exact `solve_ivp` root-finding events and the 166-point RK4 orbit diagram
#   capture the transition from the stable `1T` fixed point ($\delta_V = 0.525$)
#   across `TR` into periodic bursting windows ($\delta_V = 0.555, 0.575, 0.630$)
#   and chaotic bursting ($\delta_V = 0.660$).
