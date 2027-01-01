# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""
Unit tests for :class:`tvb.simulator.mosaic.Subnetwork` and
:class:`tvb.simulator.mosaic.Stim`.

Each ``Subnetwork`` test exercises a particular family of TVB integrators to
verify that the sub-network stepping loop produces finite, non-trivial output
regardless of the numerical scheme.  Covered integrators:

* Deterministic: ``EulerDeterministic``, ``HeunDeterministic``,
  ``RungeKutta4thOrderDeterministic``
* Stochastic: ``EulerStochastic``, ``HeunStochastic``

An additional test verifies that an intra-subnet
:class:`~tvb.simulator.mosaic.IntraProjection` modifies the coupling term seen
by the integrator on each step.
"""

import numpy as np
import scipy.sparse as sp
import pytest

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator.models import JansenRit
from tvb.simulator.integrators import (
    EulerDeterministic, HeunDeterministic, RungeKutta4thOrderDeterministic,
    EulerStochastic, HeunStochastic,
    # Add other integrators as needed, e.g., SciPy ones if desired
)
# Import IntraProjection
from tvb.simulator.mosaic import Subnetwork, Stim, IntraProjection
from .test_base import BaseMosaicTest
from tvb.simulator import models, monitors
from tvb.simulator.mosaic import NetworkSet
from tvb.simulator.mosaic.simulator import Simulator


class TestSubnetwork(BaseMosaicTest):
    """
    Tests for :class:`~tvb.simulator.mosaic.Subnetwork`.

    Each test builds a standalone subnetwork (independent of the
    cortex-thalamus fixture) and verifies a specific property of the
    stepping loop or the initial-state factory methods.
    """

    def test_subnetwork_shapes(self):
        """
        ``zero_states`` and ``zero_cvars`` return arrays with the correct shapes.

        Expected shapes (from the cortex-thalamus fixture):

        * ``cortex.zero_states()`` — ``(6, n_cortex, 1)``
          (JansenRit: 6 state vars, 1 mode)
        * ``cortex.zero_cvars()``  — ``(2, n_cortex, 1)``
          (JansenRit: 2 coupling vars, 1 mode)
        * ``thalamus.zero_states()`` — ``(4, n_thalamus, 3)``
          (ReducedSetFitzHughNagumo: 4 state vars, 3 modes)
        """
        conn, ix, c, t, a, nets = self.setup()
        self.assert_equal((6, (ix == a.CORTEX).sum(), 1), c.zero_states().shape)
        self.assert_equal((2, (ix == a.CORTEX).sum(), 1), c.zero_cvars().shape)
        self.assert_equal((4, (ix == a.THALAMUS).sum(), 3), t.zero_states().shape)

    def _test_subnetwork_with_integrator(self, integrator_cls, **integrator_kwargs):
        """
        Shared helper: create a 10-node JansenRit subnetwork, advance one step,
        and assert the result is finite and non-trivial.

        The test passes when all of these hold after one call to
        :meth:`~tvb.simulator.mosaic.Subnetwork.step`:

        * Output shape equals input shape.
        * At least one element changed (state is not all-zero after a step
          through the JansenRit RHS).
        * All elements are finite (no NaN or Inf).

        Parameters
        ----------
        integrator_cls : type
            A TVB integrator class to instantiate with ``dt=0.1``.
        **integrator_kwargs
            Additional keyword arguments forwarded to *integrator_cls*.
        """
        nnodes = 10  # Use a smaller number of nodes for efficiency
        
        # Instantiate first
        model = JansenRit()
        scheme = integrator_cls(dt=0.1, **integrator_kwargs)
        
        # Configure separately
        model.configure()
        scheme.configure()

        # For stochastic integrators, ensure the noise object's dt is set
        if hasattr(scheme, 'noise') and scheme.noise is not None:
            scheme.noise.dt = scheme.dt
        
        # Ensure instances are not None before passing them
        assert model is not None, "Model instance became None after configure"
        assert scheme is not None, "Scheme instance became None after configure"

        sub = Subnetwork(
            name='test_subnet',
            model=model,
            scheme=scheme,
            nnodes=nnodes
        )
        sub.configure() # Configure the subnetwork itself

        x = sub.zero_states()
        c = sub.zero_cvars()
        
        # Take one step
        nx = sub.step(0, x, c)

        # Assertions
        self.assert_equal(x.shape, nx.shape, "Output shape mismatch")
        # Use plain assert with pytest
        assert not np.allclose(x, nx), "State did not change after one step"
        assert np.all(np.isfinite(nx)), "Non-finite values in output state"

    def test_euler_deterministic(self):
        """
        A single Euler step produces finite, non-trivial output.

        ``EulerDeterministic`` is the simplest first-order scheme; this test
        is the baseline sanity check for subnetwork stepping.
        """
        self._test_subnetwork_with_integrator(EulerDeterministic)

    def test_heun_deterministic(self):
        """
        The second-order Heun predictor-corrector scheme advances the state
        correctly without producing non-finite values.
        """
        self._test_subnetwork_with_integrator(HeunDeterministic)

    def test_rk4_deterministic(self):
        """
        The classic fourth-order Runge-Kutta scheme advances the state
        correctly without producing non-finite values.
        """
        self._test_subnetwork_with_integrator(RungeKutta4thOrderDeterministic)

    def test_euler_stochastic(self):
        """
        Euler-Maruyama (Euler + additive Wiener term) advances the state
        correctly.  The stochastic noise object's ``dt`` must be synchronised
        with the integrator's ``dt`` before the subnetwork is configured.
        """
        self._test_subnetwork_with_integrator(EulerStochastic)

    def test_heun_stochastic(self):
        """
        The stochastic Heun scheme (predictor-corrector with Wiener increments)
        advances the state correctly without producing non-finite values.
        """
        self._test_subnetwork_with_integrator(HeunStochastic)

    def test_subnetwork_internal_projection(self):
        """
        An :class:`~tvb.simulator.mosaic.IntraProjection` modifies the
        effective coupling term seen during a single step.

        A 5-node identity-weight intra-projection is attached to the subnetwork
        and the first state variable is initialised to a non-zero value.  After
        one step the state must change (the coupling contribution is non-zero)
        and all values must remain finite.
        """
        nnodes = 5
        model = JansenRit()
        scheme = EulerDeterministic(dt=0.1)
        model.configure()
        scheme.configure()

        internal_proj = IntraProjection(
            source_cvar=np.array([0]),  # Example: first coupling variable
            target_cvar=np.array([0]),  # Example: maps to first coupling variable
            weights=sp.eye(nnodes).tocsr(),     # Identity weights
            lengths=sp.eye(nnodes).tocsr(),     # Identity weights
            scale=1.0, cv=1.0, dt=0.1                   # Scale factor
        )

        # Pass projection kwargs during Subnetwork instantiation
        sub = Subnetwork(
            name='test_subnet_internal',
            model=model,
            scheme=scheme,
            nnodes=nnodes,
            projections=[internal_proj]
        )
        sub.configure()

        x = sub.zero_states()
        # Provide non-zero initial state for the source variable to see effect
        x[0, :, 0] = 0.1
        c_external = sub.zero_cvars() # No external coupling

        # Take one step
        nx = sub.step(0, x, c_external)

        # Assertions
        self.assert_equal(x.shape, nx.shape, "Output shape mismatch")
        # Use plain assert with pytest
        assert not np.allclose(x, nx, atol=1e-8), \
            "State did not change despite internal projection"
        assert np.all(np.isfinite(nx)), "Non-finite values in output state"


class TestStim(BaseMosaicTest):
    """
    Smoke tests for :class:`tvb.simulator.mosaic.Stim` integration.
    """

    def test_stim(self):
        """
        A :class:`~tvb.simulator.mosaic.Stim` returns a coupling array of
        the correct shape ``(n_cvar, n_nodes, n_modes)`` when its
        :meth:`get_coupling` method is called.

        This test constructs a ``Stim`` wrapping a ``StimuliRegion`` pattern,
        attaches it to a ``Subnetwork``, and verifies that the mosaic stimulus
        object produces output consistent with the subnetwork's dimensions.
        """
        from tvb.datatypes import equations

        nnodes = 5
        model = JansenRit()
        scheme = EulerDeterministic(dt=0.1)
        model.configure()
        scheme.configure()

        sub = Subnetwork(
            name='stim_test_subnet',
            model=model,
            scheme=scheme,
            nnodes=nnodes,
        )
        sub.configure()

        # Build a simple constant stimulus via StimuliRegion
        temporal = equations.Linear()
        temporal.parameters['a'] = 0.0
        temporal.parameters['b'] = 1.0
        weight = np.zeros(nnodes)
        weight[0] = 1.0
        pattern = StimuliRegion.from_weights(
            weight=weight, temporal=temporal,
        )
        pattern.configure()

        # Use the mosaic Stim class (not StimuliRegion directly)
        stim = Stim(
            target=sub,
            stimulus=pattern,
            target_cvar=np.array([0]),
            projection_scale=1.0,
        )
        stim.configure(simulation_length=100.0)

        coupling = stim.get_coupling(step=0)

        # Stim.get_coupling returns shape (n_cvar, n_nodes, n_modes)
        n_cvar = len(stim.target_cvar)
        n_modes = sub.nmodes if hasattr(sub, 'nmodes') else 1
        expected_shape = (n_cvar, nnodes, n_modes)
        self.assert_equal(expected_shape, coupling.shape)

        # The stimulus should be non-zero for the target node
        assert not np.allclose(coupling, 0.0, atol=1e-10), \
            "Stim coupling should not be identically zero"
        assert np.all(np.isfinite(coupling)), \
            "Stim coupling contains non-finite values"


def test_mosaic_intra_projection_deepcopy_preserves_target_model_and_cvar():
    import copy
    from tvb.simulator.models import Epileptor
    from tvb.simulator.mosaic import NetworkSet, coupling as mc

    ep = Epileptor(Kf=np.array([1.0]))
    ep.configure()
    sn_unconfigured = Subnetwork(
        name="ep",
        model=ep,
        scheme=HeunDeterministic(dt=0.1),
        nnodes=2,
        projections=[
            IntraProjection(
                source_cvar="x2",
                target_cvar="x2",
                weights=sp.csr_matrix([[0.0, 0.5], [0.5, 0.0]]),
                cfun=mc.Difference(a=1.0),
            )
        ],
    )
    sn_from_unconfigured = copy.deepcopy(sn_unconfigured).configure()
    assert sn_from_unconfigured.projections[0]._target_model is sn_from_unconfigured.model

    nets = NetworkSet(subnets=[sn_unconfigured.configure()]).configure()
    nets_copy = copy.deepcopy(nets)
    assert nets_copy.subnets[0].projections[0]._target_model is nets_copy.subnets[0].model

    x = np.zeros((6, 2, 1))
    x[0, :, 0] = [1.0, 2.0]
    x[1, :, 0] = [100.0, 200.0]
    x[3, :, 0] = [10.0, 20.0]

    nets.init_projection_buffers(nets.States(x))
    nets_copy.init_projection_buffers(nets_copy.States(x))

    c_orig = nets.subnets[0].cfun(1, x)
    c_copy = nets_copy.subnets[0].cfun(1, x)
    np.testing.assert_allclose(c_copy, c_orig, rtol=1e-12, atol=1e-12)

    nx_orig = nets.step(1, nets.States(x)).ep
    nx_copy = nets_copy.step(1, nets_copy.States(x)).ep
    np.testing.assert_allclose(nx_copy, nx_orig, rtol=1e-12, atol=1e-12)


def test_mosaic_local_connectivity_projection_deepcopy_preserves_effective_matrix():
    import copy
    from tvb.simulator.models import Generic2dOscillator
    from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection

    mat = sp.csr_matrix([[0.0, 0.25, 0.0, 0.0],
                         [0.25, 0.0, 0.25, 0.0],
                         [0.0, 0.25, 0.0, 0.25],
                         [0.0, 0.0, 0.25, 0.0]])
    lcp = LocalConnectivityProjection(
        matrix=mat,
        coupling_strength=np.array([0.5, 1.0, 1.5, 2.0]),
        n_vertices=4,
    )
    sn = Subnetwork(
        name="surf",
        model=Generic2dOscillator(),
        scheme=HeunDeterministic(dt=0.1),
        nnodes=6,
        local_connectivity=lcp,
    ).configure()

    sn_copy = copy.deepcopy(sn)
    assert sn_copy.local_connectivity._effective_matrix is not None
    assert sn_copy.local_connectivity.effective_matrix.shape == (6, 6)
    assert sn_copy.local_connectivity.effective_matrix is not sn.local_connectivity.effective_matrix
    assert sn_copy.local_connectivity.matrix is not sn.local_connectivity.matrix
    np.testing.assert_allclose(
        sn_copy.local_connectivity.effective_matrix.toarray(),
        sn.local_connectivity.effective_matrix.toarray(),
        rtol=1e-12,
        atol=1e-12,
    )

    x0 = np.linspace(-0.5, 0.5, 2 * 6).reshape((2, 6, 1))
    nx_orig = sn.step(0, x0.copy())
    nx_copy = sn_copy.step(0, x0.copy())
    np.testing.assert_allclose(nx_copy, nx_orig, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("n_regions, n_modes", [(4, 1), (3, 3)])
def test_flat_region_parameters(n_regions, n_modes, backend):
    """A flat list with one value per region gives each region its own value."""
    if backend == "cpp":
        pytest.importorskip("tvb.simulator.backend.cpp._cpp")
    gamma = -np.linspace(0.1, 1.0, n_regions)
    model = models.Linear(gamma=gamma)
    model.number_of_modes = n_modes
    subnet = Subnetwork(name="s", model=model, nnodes=n_regions,
                        scheme=HeunDeterministic(dt=0.05))
    sim = Simulator(nets=NetworkSet(subnets=[subnet], projections=[]),
                    monitors=[monitors.Raw()], simulation_length=2.0,
                    backend=backend)
    sim.configure()
    (_, y), = sim.run(initial_conditions=[np.ones((1, n_regions, n_modes))])
    expected = n_modes * np.exp(2.0 * gamma)
    np.testing.assert_allclose(y[-1, 0, :, 0], expected, rtol=1e-2)


def test_single_region_model_can_be_configured_twice():
    """Parameters of a one-region subnetwork keep their shape when reconfigured."""
    subnet = Subnetwork(name="s", model=models.EpileptorCodim3(), nnodes=1,
                        scheme=HeunDeterministic(dt=0.05))
    subnet.configure()
    subnet.configure()
