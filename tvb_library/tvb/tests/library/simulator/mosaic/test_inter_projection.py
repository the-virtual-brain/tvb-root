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
Tests for :class:`~tvb.simulator.mosaic.InterProjection`.

Exercises :meth:`~tvb.simulator.mosaic.InterProjection.apply` under four
distinct source-cvar / target-cvar mapping topologies:

1. **Many-to-one** – multiple source cvars summed onto a single target cvar.
2. **One-to-many** – a single source cvar broadcast to multiple target cvars.
3. **M-to-M (repeated source)** – the same source cvar repeated drives
   multiple target cvars, producing identical values on each.
4. **Named cvars** – string names are resolved to integer indices during
   :meth:`~tvb.simulator.mosaic.InterProjection.configure`, and the
   projection then executes without error.
"""

import importlib.util

import numpy as np
import pytest

# Import the specific projection class being tested from its new file
from tvb.simulator.mosaic.inter_projection import InterProjection
from .test_base import BaseMosaicTest


import scipy.sparse


class TestInterProjection(
    BaseMosaicTest
):  # Keep class name as it tests InterProjection
    """Tests for :class:`~tvb.simulator.mosaic.InterProjection`.

    Each test case pre-populates the projection's history buffer with known
    states, calls :meth:`~tvb.simulator.mosaic.InterProjection.apply`, and
    asserts that only the intended target cvars are non-zero while all others
    remain at zero.  The ``cortex`` coupling array must never be touched when
    the target subnetwork is ``thalamus``.
    """

    def test_interprojection_apply(self):
        """Verify apply() for all four supported cvar-mapping topologies.

        Four sub-cases share the ``setup()`` scaffolding:

        - **Case 1** ``source_cvar=[0,1]`` → ``target_cvar=[1]``: many-to-one
          reduction — only target cvar index 1 may be non-zero.
        - **Case 2** ``source_cvar=[0]`` → ``target_cvar=[0,1]``: one-to-many
          broadcast — both target cvars must be non-zero.
        - **Case 3** ``source_cvar=[0,0]`` → ``target_cvar=[0,1]``: repeated
          source — both target cvars must carry the same numerical values.
        - **Case 4** string names ``["y1","y1"]`` → ``[0,1]``: verifies that
          :meth:`~tvb.simulator.mosaic.InterProjection.configure` resolves
          cvar names before running.

        In all cases the ``cortex`` coupling array must remain all-zero.
        """
        _, _, cortex_subn, thalamus_subn, _, nets = self.setup()

        # --- Setup ---
        # Get subnetworks and connectivity details from setup
        # Assuming nets.projections[0] is an InterProjection instance after setup
        proj_c_t: InterProjection = nets.projections[0]

        # Ensure weights are sparse CSR (handled by BaseProjection init)
        assert isinstance(proj_c_t.weights, scipy.sparse.csr_matrix)
        # Ensure lengths are sparse CSR if they exist (handled by BaseProjection init)
        if proj_c_t.lengths is not None:
            assert isinstance(proj_c_t.lengths, scipy.sparse.csr_matrix)

        # Define source state and history buffer parameters
        # Use a time step >= max_delay to ensure history buffer indexing is valid
        t = proj_c_t.max_delay + 5
        horizon = proj_c_t.max_delay + 10  # Buffer size must accommodate max_delay

        # Create a realistic history buffer
        # Shape: (n_vars_src, n_nodes_src, n_modes_src, horizon)
        n_vars_src = proj_c_t.source.model.nvar
        n_nodes_src = proj_c_t.source.nnodes
        n_modes_src = proj_c_t.source.model.number_of_modes

        # Create a current source state array instead of a full history buffer
        current_src_state_shape = (n_vars_src, n_nodes_src, n_modes_src)
        current_src_state = np.random.randn(*current_src_state_shape) * 0.1

        # --- Test Case 1: Multiple source cvars to single target cvar ---
        proj_multi_source = InterProjection(
            source=cortex_subn,
            target=thalamus_subn,
            source_cvar=np.r_[0, 1],  # Two source cvars
            target_cvar=np.r_[1],  # Single target cvar
            weights=proj_c_t.weights,  # Reuse weights from setup proj
            lengths=proj_c_t.lengths,  # Reuse lengths
            cv=proj_c_t.cv,  # Reuse cv
            dt=proj_c_t.dt,  # Reuse dt
            scale=1.0,
        )
        # Configure the projection
        proj_multi_source.configure()
        # Update the buffer with the current state before applying
        # (Simulate multiple updates for a more realistic buffer state)
        for i in range(t + 1):
            # Use slightly different states for each step for testing
            proj_multi_source.update_buffer(current_src_state + i * 0.01, i)

        # Target array to modify (using thalamus part of zero_cvars)
        # Shape: (n_vars_tgt, n_nodes_tgt, n_modes_tgt)
        c_target_1 = nets.zero_cvars()
        target_thalamus_1 = c_target_1.thalamus  # Get the relevant part

        # Apply the projection (uses internal buffer now)
        proj_multi_source.apply(target_thalamus_1, t)

        # Assertions based on target_cvar=[1]
        assert np.any(target_thalamus_1[1, :, :] != 0), (
            "Target cvar [1] should have received input"
        )
        assert np.all(target_thalamus_1[0, :, :] == 0), (
            "Target cvar [0] should NOT have received input"
        )
        # Check remaining cvars if they exist
        if target_thalamus_1.shape[0] > 2:
            assert np.all(target_thalamus_1[2:, :, :] == 0), (
                "Target cvars [2:] should NOT have received input"
            )
        # Ensure other subnetworks weren't touched
        assert np.all(c_target_1.cortex == 0)

        # --- Test Case 2: Single source cvar to multiple target cvars ---
        proj_one_to_many = InterProjection(
            source=cortex_subn,
            target=thalamus_subn,
            source_cvar=np.r_[0],  # Single source cvar index
            target_cvar=np.r_[0, 1],  # Multiple target cvar indices
            weights=proj_c_t.weights,  # Reuse weights from setup proj
            lengths=proj_c_t.lengths,  # Reuse lengths
            cv=proj_c_t.cv,  # Reuse cv
            dt=proj_c_t.dt,  # Reuse dt
            scale=0.5,
        )
        # Configure and update buffer for the second test projection
        proj_one_to_many.configure()
        for i in range(t + 1):
            proj_one_to_many.update_buffer(current_src_state + i * 0.01, i)

        # Target array to modify
        c_target_2 = nets.zero_cvars()
        target_thalamus_2 = c_target_2.thalamus

        # Apply the projection (uses internal buffer now)
        proj_one_to_many.apply(target_thalamus_2, t)

        # Assertions based on target_cvar=[0, 1]
        assert np.any(target_thalamus_2[0, :, :] != 0), (
            "Target cvar [0] should have received input"
        )
        assert np.any(target_thalamus_2[1, :, :] != 0), (
            "Target cvar [1] should have received input"
        )
        # Check remaining cvars if they exist
        if target_thalamus_2.shape[0] > 2:
            assert np.all(target_thalamus_2[2:, :, :] == 0), (
                "Target cvars [2:] should NOT have received input"
            )
        # Ensure other subnetworks weren't touched
        assert np.all(c_target_2.cortex == 0)

        # --- Test Case 3: Repeated source cvars (M=N mapping) ---
        # source_cvar=[0,0] means same source projects to multiple targets
        # Note: ReducedSetFitzHughNagumo has 2 cvars (indices 0,1)
        proj_repeated_source = InterProjection(
            source=cortex_subn,
            target=thalamus_subn,
            source_cvar=np.r_[0, 0],  # Same source repeated
            target_cvar=np.r_[0, 1],  # Distinct target cvars
            weights=proj_c_t.weights,
            lengths=proj_c_t.lengths,
            cv=proj_c_t.cv,
            dt=proj_c_t.dt,
            scale=0.5,
        )
        proj_repeated_source.configure()
        for i in range(t + 1):
            proj_repeated_source.update_buffer(current_src_state + i * 0.01, i)

        # Target array to modify
        c_target_3 = nets.zero_cvars()
        target_thalamus_3 = c_target_3.thalamus

        # Apply the projection
        proj_repeated_source.apply(target_thalamus_3, t)

        # Assertions: same source should project to both targets
        assert np.any(target_thalamus_3[0, :, :] != 0), (
            "Target cvar [0] should have received input"
        )
        assert np.any(target_thalamus_3[1, :, :] != 0), (
            "Target cvar [1] should have received input"
        )
        # Check that they get the same value (since same source, weights, etc.)
        np.testing.assert_allclose(
            target_thalamus_3[0, :, :],
            target_thalamus_3[1, :, :],
            rtol=1e-10,
            err_msg="Repeated source should produce same values on different targets",
        )
        # Ensure other subnetworks weren't touched
        assert np.all(c_target_3.cortex == 0)

        # --- Test Case 4: Repeated source cvars with named strings ---
        # Test using string names for repeated cvars
        proj_repeated_names = InterProjection(
            source=cortex_subn,
            target=thalamus_subn,
            source_cvar=["y1", "y1"],  # Repeated named cvars (y1 is a coupling var of JansenRit)
            target_cvar=[0, 1],  # Integer target indices
            weights=proj_c_t.weights,
            lengths=proj_c_t.lengths,
            cv=proj_c_t.cv,
            dt=proj_c_t.dt,
            scale=0.5,
        )
        proj_repeated_names.configure()
        # Verify cvar names were resolved to indices
        np.testing.assert_array_equal(proj_repeated_names.source_cvar, np.array([1, 1]))
        np.testing.assert_array_equal(proj_repeated_names.target_cvar, np.array([0, 1]))

        # Test that it runs without error
        for i in range(t + 1):
            proj_repeated_names.update_buffer(current_src_state + i * 0.01, i)
        c_target_4 = nets.zero_cvars()
        proj_repeated_names.apply(c_target_4.thalamus, t)
        assert np.any(c_target_4.thalamus != 0), "Should have received input"

    # TODO: Add tests for InternalProjection if needed, likely requiring
    #       instantiation within a Subnetwork context to test its apply method.
    #       Also need tests for edge cases like zero weights, zero lengths, etc.


def test_mosaic_cvar_collapsing_coupling_with_x_i_matches_cpp():
    """BaseProjection.apply with x_i must support cvar-collapsing couplings (2->3) matching C++."""
    from tvb.simulator import integrators, models, monitors
    from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork
    from tvb.simulator.mosaic.coupling import Coupling, Difference, PreSigmoidal, SigmoidalJansenRit

    def _build_pair(cfun):
        jr = models.JansenRit()
        jr.configure()
        ep = models.EpileptorRestingState()
        ep.configure()
        s_jr = Subnetwork(name="jr", model=jr, nnodes=2, scheme=integrators.EulerDeterministic(dt=0.1))
        s_ep = Subnetwork(name="ep", model=ep, nnodes=2, scheme=integrators.EulerDeterministic(dt=0.1))
        ip = InterProjection(
            source=s_jr,
            target=s_ep,
            source_cvar=["y1", "y2"],
            target_cvar=[0, 1, 2],
            weights=np.ones((2, 2)),
            cfun=cfun,
        )
        net = NetworkSet(subnets=[s_jr, s_ep], projections=[ip])
        net.configure()
        return net

    ic_jr = np.array([0.1, 0.4, 0.2, 0.0, 0.0, 0.0], dtype=np.float64)[:, None, None] * np.ones((1, 2, 1))
    ic_ep = np.zeros((8, 2, 1), dtype=np.float64)

    has_cpp = importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None
    for cfun in (SigmoidalJansenRit(), PreSigmoidal(dynamic=True)):
        sim_py = MosaicSimulator(
            nets=_build_pair(cfun),
            monitors=[monitors.Raw()],
            simulation_length=0.5,
            backend="python",
        )
        [(t_py, d_py)] = sim_py.run(initial_conditions=[ic_jr.copy(), ic_ep.copy()])
        if has_cpp:
            sim_cpp = MosaicSimulator(
                nets=_build_pair(cfun),
                monitors=[monitors.Raw()],
                simulation_length=0.5,
                backend="cpp",
            )
            [(t_cpp, d_cpp)] = sim_cpp.run(initial_conditions=[ic_jr.copy(), ic_ep.copy()])
            np.testing.assert_allclose(t_py, t_cpp, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(d_py, d_cpp, rtol=1e-5, atol=1e-5)

    # Couplings that actually depend on target state x_i (Difference) must still reject 2->3.
    net_diff = _build_pair(Difference())
    xs_diff = net_diff.zero_states()
    net_diff.init_projection_buffers(xs_diff)
    with pytest.raises(ValueError, match="Cannot pass x_i"):
        net_diff.step(1, xs_diff)

    # Custom Coupling subclass overriding pre(x_j, x_i=None) must still receive x_i.
    seen = []

    class CustomDiff(Coupling):
        def pre(self, x_j, x_i=None):
            seen.append(x_i is not None)
            return x_j if x_i is None else x_j - x_i

    s0 = Subnetwork(name="s0", model=models.Linear(), nnodes=2, scheme=integrators.EulerDeterministic(dt=0.1))
    s1 = Subnetwork(name="s1", model=models.Linear(), nnodes=2, scheme=integrators.EulerDeterministic(dt=0.1))
    ip_c = InterProjection(source=s0, target=s1, source_cvar=[0], target_cvar=[0], weights=np.ones((2, 2)), cfun=CustomDiff())
    net_c = NetworkSet(subnets=[s0, s1], projections=[ip_c]).configure()
    xs_c = net_c.zero_states()
    net_c.init_projection_buffers(xs_c)
    net_c.step(1, xs_c)
    assert seen == [True]
