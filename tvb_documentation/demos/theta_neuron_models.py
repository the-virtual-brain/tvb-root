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
# # Next-Generation Theta-Neuron Neural Mass Models
#
# *Original authors: Giovanni Rabuffo, Jan Fousek*
#
# Next-generation neural mass models apply the Lorentzian (Ott–Antonsen) ansatz
# to infinite, all-to-all coupled populations of quadratic integrate-and-fire
# ($\theta$) neurons, yielding exact low-dimensional macroscopic differential
# equations for the population firing rate $r(t)$ and mean membrane potential
# $V(t)$:
#
# $$\tau \dot{r} = \frac{\Delta}{\pi\tau} + 2 r V, \qquad \tau \dot{V} = V^2 - (\pi\tau r)^2 + \eta + J\tau r + I(t)$$
#
# Here we reproduce canonical phase-plane and stimulus-response regimes from
# four foundational studies implemented in `tvb.simulator.models.infinite_theta`:
# Montbrió, Pazó & Roxin (2015), Coombes & Byrne (2019), Gast, Schmidt & Knösche
# (2020), and Dumont & Gutkin (2019).

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from tvb.datatypes import connectivity, equations, patterns
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator

# %%
def phase_plane(
    model,
    variables=None,
    npoints=100,
    state=None,
    mode=0,
    title=None,
    square_aspect=False,
    faded=False,
    ax=None,
):
    """Plot 2-D phase portrait and nullclines for a TVB neural mass model."""
    assert len(model.state_variables) > 1
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    color = "lightgray" if faded else None
    alpha = 0.5 if faded else 1.0

    if variables is None:
        svarx, svary = 0, 1
        variables = model.state_variables[:2]
    else:
        assert len(variables) == 2
        svarx = model.state_variables.index(variables[0])
        svary = model.state_variables.index(variables[1])

    if state is None:
        state = np.array([model.state_variable_range[key].mean() for key in model.state_variables])
        state = state[:, np.newaxis, np.newaxis]
    else:
        state = state.copy()

    if title is None:
        title = model.__class__.__name__

    xlim = model.state_variable_range[variables[0]]
    ylim = model.state_variable_range[variables[1]]

    x = np.linspace(*xlim, npoints)
    y = np.linspace(*ylim, npoints)
    xx, yy = np.meshgrid(x, y)
    dx = np.zeros((len(y), len(x)))
    dy = np.zeros((len(y), len(x)))

    nocoupling = np.zeros((model.nvar, 1, model.number_of_modes))
    for i in range(len(y)):
        for j in range(len(x)):
            state[svarx, 0, :] = x[j]
            state[svary, 0, :] = y[i]
            dstate = model.dfun(state, nocoupling)
            dx[i, j], dy[i, j] = dstate[[svarx, svary], 0, mode]

    ax.streamplot(x, y, dx, dy, density=2.0, color=color)
    ax.set_xlabel(variables[0], fontsize=12)
    ax.set_ylabel(variables[1], fontsize=12)
    ax.contour(xx, yy, dx, [0], colors="r", alpha=alpha)
    ax.contour(xx, yy, dy, [0], colors="g", alpha=alpha)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    legend_elements = [
        Line2D([0], [0], color="r", alpha=alpha, label=fr"$\dot{{{variables[0]}}}=0$"),
        Line2D([0], [0], color="g", alpha=alpha, label=fr"$\dot{{{variables[1]}}}=0$"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")
    ax.set_title(title)
    if square_aspect:
        ax.set_aspect(abs(xlim[0] - xlim[1]) / abs(ylim[0] - ylim[1]))
    return ax


# %%
def configure_single_node_sim(
    model,
    initial_conditions=None,
    sim_len=100.0,
    deterministic=True,
    noise_sigma=0.01,
    dt=0.01,
):
    """Configure an uncoupled single-node simulation using default backend='auto'."""
    conn = connectivity.Connectivity(
        weights=np.zeros((2, 2)),
        tract_lengths=np.zeros((2, 2)),
        centres=np.zeros((2, 3)),
        region_labels=np.array(["A", "ignore"]),
        speed=np.array([1.0]),
    )
    conn.configure()

    con_coupling = coupling.Scaling()
    if deterministic:
        integrator = integrators.RungeKutta4thOrderDeterministic(dt=dt)
    else:
        hiss = noise.Additive(nsig=np.array([noise_sigma, noise_sigma * 2.0]))
        integrator = integrators.HeunStochastic(dt=dt, noise=hiss)

    if initial_conditions is not None:
        initial_conditions = np.stack(
            [initial_conditions, initial_conditions],
            axis=1,
        )[np.newaxis, :, :, np.newaxis]

    sim = simulator.Simulator(
        model=model,
        connectivity=conn,
        coupling=con_coupling,
        integrator=integrator,
        monitors=[monitors.Raw()],
        simulation_length=sim_len,
    )
    if initial_conditions is not None:
        sim.initial_conditions = initial_conditions

    return sim.configure()


# %% [markdown]
# ## 1. Montbrió, Pazó & Roxin (2015)
#
# Montbrió E, Pazó D, Roxin A. *Macroscopic description for networks of spiking
# neurons.* Physical Review X. 2015;5(2):021028.
#
# Under sinusoidal external drive, the uncoupled node switches between low- and
# high-activity regimes, producing dampened gamma-band ringing at the burst
# onset.

# %%
T2d = models.MontbrioPazoRoxin()
phase_plane(T2d, title="Montbrió–Pazó–Roxin phase plane (r vs. V)")
plt.tight_layout()
plt.show()

# %%
sim = configure_single_node_sim(
    T2d,
    sim_len=75.0,
    initial_conditions=np.r_[0.0, -2.0],
    deterministic=True,
)

eqn_t = equations.Sinusoid()
eqn_t.parameters["amp"] = 3.0
eqn_t.parameters["frequency"] = 1.0 / 40.0
stimulus = patterns.StimuliRegion(
    temporal=eqn_t,
    connectivity=sim.connectivity,
    weight=np.ones(sim.connectivity.number_of_regions),
)
sim.stimulus = stimulus
sim.configure()

(raw_time, raw_data), = sim.run()
r = raw_data[:, 0, 0, 0]
V = raw_data[:, 1, 0, 0]

# %%
fig, axs = plt.subplots(nrows=3, sharex=True, figsize=(11, 6.5))
pattern = sim.stimulus.temporal_pattern[0]
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

for i, (var, label, ylabel) in enumerate([
    (r, "Firing rate $r$", "rate r (kHz)"),
    (V, "Membrane potential $V$", "potential V (mV)"),
    (pattern, "Sinusoidal stimulus", "current I (a.u.)"),
]):
    ax = axs[i]
    ax.plot(raw_time, var, label=label, c=colors[i])
    ax.set_xlim((0, sim.simulation_length))
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
axs[-1].set_xlabel("time (ms)")
fig.suptitle("Fig. 2 (b, d, h): Stimulated Montbrió–Pazó–Roxin node dynamics")
fig.tight_layout(rect=[0, 0.02, 1, 0.95])
plt.show()

# %% [markdown]
# ## 2. Coombes & Byrne (2019)
#
# Coombes S, Byrne Á. *Next generation neural mass models.* In: Nonlinear
# Dynamics in Computational Neuroscience, Springer (2019), pp. 1–16.
#
# The TVB model evolves in terms of firing rate $r$ and membrane potential $V$,
# which relate to the complex Kuramoto order parameter $Z$ via the conformal
# map $Z = (1 - \bar{W}) / (1 + \bar{W})$ with $W = \pi r + i V$.

# %%
def kuramoto_parameter(r, V):
    """Map macroscopic (r, V) back to the complex Kuramoto order parameter Z."""
    W = np.pi * r + 1j * V
    return (1.0 - np.conj(W)) / (1.0 + np.conj(W))


COB = models.CoombesByrne(variables_of_interest=("r", "V", "g", "q"))
sim = configure_single_node_sim(
    COB,
    sim_len=200.0,
    deterministic=True,
    initial_conditions=np.r_[1.0 / np.pi, 0.0, 0.0, 0.0],
)
(raw_time, raw_data), = sim.run()
r, V, g, q = [raw_data[:, i, :, 0] for i in range(4)]
Z = kuramoto_parameter(r, V)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
theta = np.linspace(0.0, 2.0 * np.pi, 100)
ax1.plot(Z.real[:5000, 0], Z.imag[:5000, 0], label="trajectory Z(t)")
ax1.plot(np.cos(theta), np.sin(theta), "r--", label="|Z| = 1")
ax1.set(xlabel="Re(Z)", ylabel="Im(Z)", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05),
        title="Kuramoto order parameter")
ax1.legend(loc="upper right", fontsize=8)
ax1.set_aspect("equal")

ax2.plot(g[600:5000, 0], q[600:5000, 0], label="synaptic limit cycle")
ax2.set(xlabel="conductance g", ylabel="g' = q", title="Synaptic phase portrait")
ax2.legend(loc="upper right", fontsize=8)

fig.suptitle("Coombes & Byrne (2019) Fig. 1: 4-D mean-field dynamics")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Reduced 2-D version (`CoombesByrne2D`)
#
# In the fast-synapse limit ($g \propto r$), the 4-D system reduces to a 2-D
# `(r, V)` model (`models.CoombesByrne2D`). For negative effective coupling
# $k$, the system exhibits a stable limit cycle.

# %%
COB2 = models.CoombesByrne2D(k=np.array([-0.4]))
phase_plane(COB2, title="CoombesByrne2D phase plane (k = -0.4)")
plt.tight_layout()
plt.show()

sim = configure_single_node_sim(
    COB2,
    sim_len=200.0,
    initial_conditions=np.r_[0.318, 0.0],
    deterministic=True,
)
(raw_time, raw_data), = sim.run()
Z2 = kuramoto_parameter(raw_data[:, 0, :, 0], raw_data[:, 1, :, 0])

fig, ax = plt.subplots(figsize=(5.5, 5.0))
ax.plot(Z2.real[:5000, 0], Z2.imag[:5000, 0], label="trajectory Z(t)")
ax.plot(np.cos(theta), np.sin(theta), "r--", label="|Z| = 1")
ax.set(xlabel="Re(Z)", ylabel="Im(Z)", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05),
       title="Dynamics of 2-D reduced Coombes & Byrne (2019) model")
ax.set_aspect("equal")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Gast, Schmidt & Knösche (2020) — Synaptic Depression and Adaptation
#
# Gast R, Schmidt H, Knösche T R. *A mean-field description of bursting dynamics
# in spiking neural networks with short-term adaptation.* Neural Computation.
# 2020;32(9):1615–1634.
#
# Short-term synaptic depression (`GastSchmidtKnosche_SD`) produces distinct
# step-evoked bursting and bistable transitions as background excitability
# $\eta$ varies, while spike-frequency adaptation (`GastSchmidtKnosche_SF`)
# generates transient rebound and burst relaxation.

# %%
def run_gsk_pulse(model, amp, T, tau, onset, sim_len=500.0, dt=0.025):
    """Run a single-node Gast–Schmidt–Knösche pulse-response protocol."""
    model.stvar = np.r_[1]  # stimulate membrane potential V
    sim = configure_single_node_sim(
        model,
        sim_len=sim_len,
        deterministic=True,
        initial_conditions=np.r_[0.75, 0.0, 0.0, 0.0],
        dt=dt,
    )
    eqn_t = equations.PulseTrain(parameters=dict(amp=amp, T=T, tau=tau, onset=onset))
    sim.stimulus = patterns.StimuliRegion(
        temporal=eqn_t,
        connectivity=sim.connectivity,
        weight=np.ones(sim.connectivity.number_of_regions),
    )
    sim.configure()
    (t, data), = sim.run()
    return t, data[:, 0, 0, 0], sim.stimulus.temporal_pattern[0]


sd_cases = [
    (-6.0, 0.5, 400.0, 200.0, 100.0, 0.0, r"Fig. 1C: Synaptic Depression ($\eta = -6.0$)"),
    (-4.0, -1.5, 400.0, 200.0, 100.0, 0.0, r"Fig. 2D: Synaptic Depression ($\eta = -4.0$)"),
    (-4.6, 0.2, 400.0, 80.0, 170.0, 100.0, r"Fig. 2E: Synaptic Depression ($\eta = -4.6$)"),
]

fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=False)
for idx, (nta, amp, T, tau, onset, t_off, title) in enumerate(sd_cases):
    t, r_sd, pat = run_gsk_pulse(models.GastSchmidtKnosche_SD(eta=np.array([nta])), amp, T, tau, onset)
    mask = t >= t_off
    axes[idx].plot(t[mask] - t_off, r_sd[mask], label="excitatory firing rate r (kHz)")
    axes[idx].plot(t[mask] - t_off, pat[mask], "k", label="stimulus (a.u.)")
    axes[idx].set(title=title, xlabel="time (ms)", ylabel="rate / stimulus")
    axes[idx].legend(loc="upper right", fontsize=8)

t_sf, r_sf, pat_sf = run_gsk_pulse(models.GastSchmidtKnosche_SF(), 1.5, 400.0, 90.0, 142.0)
axes[3].plot(t_sf, r_sf, label="excitatory firing rate r (kHz)")
axes[3].plot(t_sf, pat_sf, "k", label="stimulus (a.u.)")
axes[3].set(title="Fig. 4B: Spike-Frequency Adaptation", xlabel="time (ms)", ylabel="rate / stimulus")
axes[3].legend(loc="upper right", fontsize=8)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Dumont & Gutkin (2019) — PING and ING Rhythms
#
# Dumont G, Gutkin B. *Macroscopic phase resetting-curves determine oscillatory
# coherence and signal transfer in inter-coupled neural circuits.* PLoS
# Computational Biology. 2019;15(5):e1007019.
#
# Depending on the balance of E–I (`J_ei`, `J_ie`) and I–I (`J_ii`) synaptic
# strengths, the two-population model generates either a pyramidal-interneuron
# network gamma (**PING**) rhythm or an interneuron network gamma (**ING**)
# rhythm during pulse stimulation.

# %%
def run_dumont_pulse(J_ei, J_ie, J_ii, amp, stvar):
    dgm = models.DumontGutkin(
        J_ee=np.array([0.0]),
        J_ei=np.array([J_ei]),
        J_ie=np.array([J_ie]),
        J_ii=np.array([J_ii]),
        variables_of_interest=("r_e", "V_e", "r_i", "V_i"),
    )
    dgm.stvar = np.asarray(stvar)
    sim = configure_single_node_sim(dgm, sim_len=200.0, deterministic=True, dt=0.005)
    eqn_t = equations.PulseTrain(parameters=dict(amp=amp, T=100.0, tau=100.0, onset=20.0))
    sim.stimulus = patterns.StimuliRegion(
        temporal=eqn_t,
        connectivity=sim.connectivity,
        weight=np.ones(sim.connectivity.number_of_regions),
    )
    sim.configure()
    (t, data), = sim.run()
    return t, data[:, 0, 0, 0], data[:, 2, 0, 0], sim.stimulus.temporal_pattern[0]


t_ping, re_ping, ri_ping, pat_ping = run_dumont_pulse(15.0, 15.0, 0.0, 10.0, [1])
t_ing, re_ing, ri_ing, pat_ing = run_dumont_pulse(10.0, 0.0, 15.0, 25.0, [1, 5])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
ax1.plot(t_ping, re_ping, "r", label="excitatory firing rate $r_e$ (kHz)")
ax1.plot(t_ping, ri_ping, "b", label="inhibitory firing rate $r_i$ (kHz)")
ax1.plot(t_ping, pat_ping, "k", label="stimulus (a.u.)")
ax1.set(title="Fig. 2D: PING Rhythm", ylabel="rate / stimulus")
ax1.legend(loc="upper right", fontsize=8)

ax2.plot(t_ing, re_ing, "r", label="excitatory firing rate $r_e$ (kHz)")
ax2.plot(t_ing, ri_ing, "b", label="inhibitory firing rate $r_i$ (kHz)")
ax2.plot(t_ing, pat_ing, "k", label="stimulus (a.u.)")
ax2.set(title="Fig. 3D: ING Rhythm", xlabel="time (ms)", ylabel="rate / stimulus")
ax2.legend(loc="upper right", fontsize=8)

fig.tight_layout()
plt.show()
