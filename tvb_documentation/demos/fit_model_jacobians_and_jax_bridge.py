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
# # Forward-Mode Neural Mass Jacobians, Bifurcation Analysis & Optional JAX Integration
#
# Built-in neural mass models in TVB expose exact forward-mode dual-number
# derivatives in `float64` directly through `tvb.simulator.fit.model_jacobian`.
# Unlike finite differences, exact forward-mode differentiation is immune to
# step-size cancellation errors even for stiff models or coupled derived
# parameters (`ReducedSet*`, `EpileptorCodim3`).
#
# `tvb.simulator.fit` pairs these exact `float64` Jacobians with
# `find_fixed_point` and `analytical_psd` for equilibrium continuation, linear stability spectra,
# and delay-resolvent power spectral densities (PSDs) — completely independent
# of JAX. When optional `tvb-library[jax]` is installed, `tvb.simulator.jax`
# also wraps these compiled kernels for JAX via `@jax.custom_jvp` and
# `@jax.custom_vjp`.
#
# **What you'll learn**
#
# - How to call `model_jacobian(model, x, ...)` directly on configured TVB
#   `Model` instances and interpret Jacobian tensor shapes
# - How `find_fixed_point` + `model_jacobian` trace a
#   single-node bifurcation curve across `I_o` via `param_overrides`
# - How `model_jacobian(..., wrt="all")` differentiates derived-parameter models
#   such as `EpileptorCodim3`
# - How `analytical_psd` maps exact Jacobians to power spectra,
#   and how optional `tvb.simulator.jax` integrates with `jax.jvp` / `jax.grad`
#
# **Setup**: 1-node `ReducedWongWang` continuation (`50` points), 1-node
# `EpileptorCodim3` `3 x 3` state Jacobian check, and `0.5–40 Hz` resolvent PSD.

# %% [markdown]
# ## 1. Imports and Jacobian shape inspection
#
# Let's import `analytical_psd`, `find_fixed_point`, and `model_jacobian` from `tvb.simulator.fit`,
# along with `importlib.util` to detect optional JAX availability cleanly.

# %%
import importlib.util
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator import models
from tvb.simulator.fit import analytical_psd, find_fixed_point, model_jacobian
from tvb.simulator.jax import is_jax_available, make_jax_model_dfun

# %% [markdown]
# Next, let's configure a default `ReducedWongWang` instance and evaluate
# `model_jacobian(rww, x_probe, wrt="all")` directly on the `Model` object.
# State arrays have shape `(n_svar, n_nodes, n_modes)`, and `model_jacobian`
# returns `"dx"`, `"J_x"`, `"J_c"`, and `"J_p"`.

# %%
rww = models.ReducedWongWang()
rww.configure()
x_probe = np.array([[[0.10]]], dtype=np.float64)
jac_probe = model_jacobian(rww, x_probe, wrt="all")

print("ReducedWongWang state vars:", list(rww.state_variables))
print("Returned Jacobian keys   :", sorted(jac_probe.keys()))
print("State Jacobian J_x shape :", jac_probe["J_x"].shape)
print("Param Jacobian J_p shape :", jac_probe["J_p"].shape)

# %% [markdown]
# ## 2. Fixed-point continuation and eigenvalue spectrum (`ReducedWongWang`)
#
# Sweeping external current `I_o` from `0.20` to `0.45`, we use damped Newton
# continuation (`find_fixed_point` with `param_overrides={"I_o": io_val}`,
# warm-started from the previous equilibrium) and compute the exact state
# Jacobian $J_x = \partial \dot{S} / \partial S$ via `model_jacobian`. Negative
# $\lambda$ indicates local exponential stability ($\tau_{\text{eff}} = -1/\lambda$).

# %%
io_sweep = np.linspace(0.20, 0.45, 50)
s_star = np.zeros_like(io_sweep)
lam_real = np.zeros_like(io_sweep)

x_cur = np.array([[[0.05]]], dtype=np.float64)
for idx, io_val in enumerate(io_sweep):
    x_star, ok = find_fixed_point(
        rww,
        x_cur,
        weights=np.zeros((1, 1)),
        coupling_a=0.0,
        param_overrides={"I_o": float(io_val)},
    )
    assert ok
    x_cur = x_star.copy()
    res = model_jacobian(rww, x_star, param_overrides={"I_o": float(io_val)}, wrt="state")
    s_star[idx] = x_star[0, 0, 0]
    lam_real[idx] = float(res["J_x"][0, 0, 0, 0])

print(f"ReducedWongWang S* range: [{s_star.min():.4f}, {s_star.max():.4f}], max eig: {lam_real.max():.5f}/ms")
assert np.all(lam_real < 0.0)

# %% [markdown]
# ## 3. Exact Jacobians through derived parameters (`EpileptorCodim3`)
#
# Models such as `EpileptorCodim3` evaluate nonlinear derived coefficients
# (`E0..F2`) during `.configure()`. Calling `model_jacobian(ec3, x_ec3, c_ec3, wrt="all")`
# handles those derived quantities automatically and returns `"dx"`, state
# Jacobian `"J_x"` `(n_nodes, n_modes, n_svar, n_svar)`, coupling Jacobian `"J_c"`,
# and parameter Jacobian `"J_p"`.

# %%
ec3 = models.EpileptorCodim3()
ec3.configure()

x_ec3 = np.array([[[0.1]], [[-0.2]], [[0.3]]], dtype=np.float64)
c_ec3 = np.zeros((len(ec3.cvar), 1, 1), dtype=np.float64)
jac_ec3 = model_jacobian(ec3, x_ec3, c_ec3, wrt="all")
J_ec3 = jac_ec3["J_x"][0, 0]  # (3, 3) state Jacobian
eig_ec3 = np.linalg.eigvals(J_ec3)

print("Returned Jacobian keys:", sorted(jac_ec3.keys()))
print("EpileptorCodim3 3x3 exact state Jacobian:\n", np.round(J_ec3, 4))
print("Eigenvalues:", np.round(eig_ec3, 4))

# %% [markdown]
# ## 4. Analytical resolvent PSD and bifurcation visualization
#
# From the linearized Jacobian $J$ (in $\text{ms}^{-1}$) and noise covariance
# $Q$, `analytical_psd` evaluates the steady-state fluctuation
# power spectrum analytically across frequencies (`0.5–40 Hz`):
#
# $$S(\omega) = (i\omega I - J)^{-1} Q (-i\omega I - J^\top)^{-1}.$$

# %%
Q = np.array([[1e-2]], dtype=np.float64)
freqs_hz = np.linspace(0.5, 40.0, 60)
psd_low = analytical_psd(np.array([[lam_real[5]]]), Q, freqs_hz)
psd_hi = analytical_psd(np.array([[lam_real[-5]]]), Q, freqs_hz)
print(
    f"Peak resolvent PSD (0.5 Hz): low drive={float(psd_low[0, 0]):.3e}, "
    f"high drive={float(psd_hi[0, 0]):.3e}"
)

# %% [markdown]
# Finally, we visualize both the nonlinear steady-state / eigenvalue continuation
# curve (left) and the analytical log-log resolvent power spectra across `0.5–40 Hz` (right).

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax1_t = ax1.twinx()
l1 = ax1.plot(io_sweep, s_star, color="#1f77b4", lw=2, label="Fixed point $S^*$")
l2 = ax1_t.plot(io_sweep, lam_real * 1e3, color="#d62728", ls="--", lw=2, label="Eigenvalue $\\lambda$ ($s^{-1}$)")
ax1.set_xlabel("External current $I_o$")
ax1.set_ylabel("Synaptic gating $S^*$", color="#1f77b4")
ax1_t.set_ylabel("Linearized eigenvalue ($s^{-1}$)", color="#d62728")
ax1.set_title("Exact Forward-Mode Fixed-Point & Stability Curve")
lines = l1 + l2
ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8)
ax1.grid(alpha=0.3)

ax2.loglog(freqs_hz, psd_low[:, 0], lw=2, label=f"$I_o={io_sweep[5]:.2f}$")
ax2.loglog(freqs_hz, psd_hi[:, 0], lw=2, label=f"$I_o={io_sweep[-5]:.2f}$")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Analytical Resolvent PSD")
ax2.set_title("Delay-Resolvent PSD from Exact Jacobian")
ax2.legend()
ax2.grid(alpha=0.3)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Optional JAX bridge showcase (`tvb.simulator.jax`)
#
# JAX is **strictly optional** (via the optional `tvb-library[jax]` extra). We guard this
# section with `importlib.util.find_spec("jax")` and `is_jax_available()`: when
# present, `make_jax_model_dfun` wraps exact C++ forward-mode JVPs inside
# `@jax.custom_jvp` for seamless composition with `jax.jvp`, `jax.grad`,
# `jax.vmap`, and Optax/Equinox, while `make_jax_simulator` exposes bounded-memory
# reverse-mode trajectories via `@jax.custom_vjp`.

# %%
jax_ok = importlib.util.find_spec("jax") is not None and is_jax_available()
print("JAX available ->", jax_ok)
if jax_ok:
    import jax
    import jax.numpy as jnp
    from tvb.simulator.fit import pack_model_params

    dfun_jax = make_jax_model_dfun("ReducedWongWang")
    x_j = jnp.asarray(x_cur.astype(np.float32))
    c_j = jnp.zeros((1, 1, 1), dtype=jnp.float32)
    # pack_model_params builds the flat (n_nodes, n_parm) vector layout expected by dfun_jax
    p_j = jnp.asarray(pack_model_params(rww, 1).astype(np.float32))
    dx_p, tdx_p = jax.jvp(
        dfun_jax,
        (x_j, c_j, p_j),
        (
            jnp.ones((1, 1, 1), dtype=jnp.float32),
            jnp.zeros((1, 1, 1), dtype=jnp.float32),
            jnp.zeros_like(p_j),
        ),
    )
    g_x = jax.grad(lambda xv: jnp.sum(dfun_jax(xv, c_j, p_j)))(x_j)
    print("Live JAX custom_jvp tangent d(dx)/dx:", float(tdx_p[0, 0, 0]), "| jax.grad:", float(g_x[0, 0, 0]))
else:
    print("JAX is not installed in this core environment; all model_jacobian and linearized moment paths run natively without it.")

# %% [markdown]
# ## Summary & Practical Takeaways
#
# - **Zero finite-difference tuning**: `model_jacobian` returns exact
#   machine-precision derivatives, usable even near bifurcations where numerical
#   differencing degrades.
# - **Warm-starting large fits**: Combine `find_fixed_point` continuation and
#   analytical PSD/Lyapunov FC fitting (`warmstart_fc` in
#   `fit_resting_state_fc_fcd.ipynb`) with full nonlinear adjoints.
# - **JAX interoperability**: If you integrate TVB models into JAX/Optax
#   pipelines, `tvb.simulator.jax` delegates compute-heavy stepping to compiled C++
#   without rewriting differential equations in Python.
