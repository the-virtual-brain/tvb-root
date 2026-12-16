# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest")
# and others. GNU General Public License v3 or later; see the project LICENSE.
#
"""A trained NeuralODE neural-mass model must run through the NumPy code generator.

Skipped on trees that do not have ``tvb.simulator.models.NeuralODE``.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend import compare_cpp, emit, has_cpp
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork
from tvb.simulator.mosaic import coupling as mc
from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection
from tvb.simulator.mosaic.projection_utils import create_intra_projection

NeuralODE = getattr(models, "NeuralODE", None)
pytestmark = pytest.mark.skipif(NeuralODE is None, reason="NeuralODE model not available in this tree")
requires_cpp = pytest.mark.skipif(not has_cpp(), reason="requires _cpp")

DT = 0.05
ACTIVATIONS = ["tanh", "silu", "leaky_relu", "softplus", "elu"]


def _trained_like_model(activation="silu", *, normalised=True, n_params=1, n_lc=0, n_modes=1, seed=0):
    """A NeuralODE with non-trivial random weights standing in for a trained one."""
    rng = np.random.RandomState(seed)
    kw = dict(state_variables=("a", "b"), cvar=[0], hidden_dims=(8, 8), activation=activation,
              n_lc_channels=n_lc, number_of_modes=n_modes, seed=seed)
    if n_params:
        kw.update(param_names=("g",), param_values={"g": 0.3})
    m = NeuralODE(**kw)
    m.set_weights((rng.normal(0.0, 0.35, m.total_weights)).astype(np.float32))
    if normalised:
        m.set_normalization(in_mean=rng.normal(0, 0.1, m.in_dim), in_inv_std=rng.uniform(0.6, 1.4, m.in_dim),
                            out_scale=rng.uniform(0.05, 0.2, 2), out_bias=rng.normal(0, 0.02, 2))
    return m


def _ring_network(model, n=4, projection=True):
    sn = Subnetwork(name="nn", model=model, scheme=integrators.HeunDeterministic(dt=DT), nnodes=n)
    if projection:
        w = sp.csr_matrix(np.roll(np.eye(n), 1, axis=1) * 0.4 + np.roll(np.eye(n), -1, axis=1) * 0.2)
        l = sp.csr_matrix(np.where(w.toarray() > 0, 5.0, 0.0))
        sn.projections = [create_intra_projection(sn, "a", "a", weights=w, lengths=l, cv=4.0, dt=DT,
                                                  coupling=mc.Linear(a=0.3))]
    return sn


def _run_parity(sn, ic, *, also_python=True, sim_len=5.0):
    sim = Simulator(nets=NetworkSet(subnets=[sn], projections=[]),
                    monitors=[monitors.Raw(), monitors.TemporalAverage(period=0.5)],
                    simulation_length=sim_len, backend="cpp")
    sim.configure()
    # the reference NN forward pass is float32 in Python/C++ and float64 here: allow ~1e-5
    return compare_cpp(sim, [ic], also_python=also_python, rtol_py=1e-4)


@requires_cpp
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_neural_ode_activations_match_cpp_and_python(activation):
    ic = np.random.RandomState(1).uniform(-0.6, 0.6, (2, 4, 1))
    rep = _run_parity(_ring_network(_trained_like_model(activation)), ic)
    assert rep.passed, f"{activation}:\n{rep.summary()}"


@requires_cpp
@pytest.mark.parametrize("normalised,n_params", [(False, 0), (True, 0), (False, 1), (True, 1)])
def test_neural_ode_normalisation_and_conditioning_params(normalised, n_params):
    ic = np.random.RandomState(2).uniform(-0.6, 0.6, (2, 4, 1))
    sn = _ring_network(_trained_like_model("silu", normalised=normalised, n_params=n_params))
    rep = _run_parity(sn, ic)
    assert rep.passed, rep.summary()


@requires_cpp
def test_neural_ode_per_node_conditioning_parameter():
    m = _trained_like_model("tanh")
    m.set_param("g", np.array([0.1, 0.2, 0.3, 0.4]))
    ic = np.random.RandomState(3).uniform(-0.6, 0.6, (2, 4, 1))
    rep = _run_parity(_ring_network(m), ic)
    assert rep.passed, rep.summary()


@requires_cpp
def test_neural_ode_multiple_modes():
    m = _trained_like_model("silu", n_modes=2)
    ic = np.random.RandomState(4).uniform(-0.6, 0.6, (2, 4, 2))
    rep = _run_parity(_ring_network(m), ic, also_python=False)  # mosaic Python can't observe multi-mode globals
    assert rep.passed, rep.summary()


@requires_cpp
def test_neural_ode_local_coupling_channel():
    n_verts, n_rois = 6, 3
    rm = np.array([0, 0, 1, 1, 2, 2], dtype=int)
    lc = sp.csr_matrix(np.diag(np.full(n_verts - 1, 0.2), 1) + np.diag(np.full(n_verts - 1, 0.2), -1))
    lcp = LocalConnectivityProjection(matrix=lc, coupling_strength=np.array([0.5]), region_mapping=rm,
                                      n_rois=n_rois, n_vertices=n_verts)
    m = _trained_like_model("silu", n_lc=2)  # 2 channels: state a, state b
    sn = Subnetwork(name="nn", model=m, scheme=integrators.HeunDeterministic(dt=DT), nnodes=n_verts,
                    local_connectivity=lcp, surface_region_mapping=rm, n_rois=n_rois, n_vertices=n_verts)
    ic = np.random.RandomState(5).uniform(-0.6, 0.6, (2, n_verts, 1))
    rep = _run_parity(sn, ic)
    assert rep.passed, rep.summary()


def test_neural_ode_script_is_standalone_and_self_describing():
    m = _trained_like_model("silu")
    sim = Simulator(nets=NetworkSet(subnets=[_ring_network(m)], projections=[]),
                    monitors=[monitors.Raw()], simulation_length=1.0, backend="python")
    sim.configure()
    text = str(emit(sim, [np.zeros((2, 4, 1))]))
    assert "import tvb" not in text
    assert "from tvb" not in text
    assert "MLP" in text
    assert "activation=silu" in text
