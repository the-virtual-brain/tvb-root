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
Integration tests for stimulus functionality in the mosaic simulator.

Validates that external stimuli attached to
:class:`~tvb.simulator.mosaic.subnetwork.Subnetwork` objects (via
:meth:`~tvb.simulator.mosaic.subnetwork.Subnetwork.add_stimulus` or the
``stimuli`` attribute) have a measurable impact on simulation output, compared
with unstimulated baseline runs.  Scenarios covered:

- **Direct impact** – the stimulated node diverges from baseline.
- **Spatial selectivity** – only the directly stimulated node has elevated state.
- **Time-varying stimulus** – cosine-modulated stimulus produces dynamics.
- **Pulse train** – discrete activations from a pulse train.
- **Spatially-varying** – node-specific effects from weighted stimulus.
- **Multiple stimuli** – two stimuli on the same subnetwork.
- **Projection scale** – ``projection_scale`` controls intensity.
"""

import numpy as np
import pytest

from tvb.datatypes import patterns, equations
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import models, integrators, monitors
from tvb.simulator.mosaic import (
    Subnetwork,
    NetworkSet,
    Simulator,
    Stim,
    stimulus_utils,
)


def setup_linear_network(n_nodes=3, dt=0.1):
    """Create a simple linear network for testing.

    Parameters
    ----------
    n_nodes : int
        Number of nodes in network
    dt : float
        Integration time step

    Returns
    -------
    conn : Connectivity
        Configured connectivity object
    subnet : Subnetwork
        Configured subnetwork with linear model
    """
    # Create simple connectivity
    conn = Connectivity(
        centres=np.ones((n_nodes, 3)),
        weights=np.ones((n_nodes, n_nodes)) * 0.1,  # Weak coupling
        tract_lengths=np.zeros((n_nodes, n_nodes)),  # No delays
        region_labels=np.array([f"region_{i}" for i in range(n_nodes)]),
        speed=np.array([1.0]),
    )
    conn.configure()

    # Use Generic2dOscillator (linear-like behavior)
    model = models.Generic2dOscillator()

    # Use Euler integration (simple, deterministic)
    scheme = integrators.EulerDeterministic(dt=dt)

    # Create subnetwork
    subnet = Subnetwork(
        name="linear_network",
        model=model,
        scheme=scheme,
        nnodes=n_nodes,
    )

    return conn, subnet


class TestStimulusIntegration:
    """Integration tests for stimuli attached to subnetworks.

    Each test builds a minimal isolated network (no inter-node projections)
    via :func:`setup_linear_network`, applies a stimulus through a
    :class:`~tvb.simulator.mosaic.Stim` object on the subnetwork, and
    compares the resulting trajectory against a no-stimulus baseline.  The
    absence of coupling ensures that any observed differences are caused
    solely by the stimulus.
    """

    def test_stimulus_impact_on_simulation(self):
        """Stimulated node must diverge from its no-stimulus baseline trajectory.

        A constant-amplitude (``b=0.5``) stimulus is applied to node 0 only.
        After 20 ms the stimulated node's first state variable must (a) differ
        from its no-stimulus trajectory and (b) have a higher time-averaged
        value (margin 1e-4).
        """
        simulation_length = 20.0  # Short simulation
        n_nodes = 3
        dt = 0.1

        # Setup network without stimulus
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)
        nets_no_stim = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim_no_stim = Simulator(
            nets=nets_no_stim,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim_no_stim.configure()

        # Zero initial conditions ensure both runs start from the same state so
        # that any difference is due solely to the stimulus.
        _zero_ic = [np.zeros((2, n_nodes, 1))]

        # Run simulation without stimulus
        result_no_stim = sim_no_stim.run(initial_conditions=_zero_ic)
        time_no_stim, states_no_stim = result_no_stim[0]  # Extract time and states

        # Setup network with stimulus
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)

        # Create constant stimulus on node 0
        stim_weights = np.zeros(n_nodes)
        stim_weights[0] = 1.0  # Stimulate only first node

        # Constant temporal profile (always on)
        temporal = equations.Linear()
        temporal.parameters["a"] = 0.0  # No time dependence
        temporal.parameters["b"] = 0.5  # Constant amplitude 0.5

        stim_pattern = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights
        )

        # Attach stimulus to the subnetwork
        stim = stimulus_utils.create_stimulus(
            target_subnet=subnet,
            stimulus=stim_pattern,
            stimulus_cvar=np.r_[0],  # First state variable
            projection_scale=1.0,
        )
        subnet.stimuli = [stim]

        nets_with_stim = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim_with_stim = Simulator(
            nets=nets_with_stim,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim_with_stim.configure()

        # Run simulation with stimulus
        result_with_stim = sim_with_stim.run(initial_conditions=_zero_ic)
        time_with_stim, states_with_stim = result_with_stim[
            0
        ]  # Extract time and states

        # Verify states are different
        # The stimulated node (0) should have different dynamics
        # Compare time courses of first state variable at node 0
        assert not np.allclose(
            states_no_stim[:, 0, 0, 0], states_with_stim[:, 0, 0, 0], rtol=1e-5
        ), "Stimulated node should have different states with vs without stimulus"

        # The stimulus increases values at stimulated node
        # Check that stimulated node's first state variable is generally higher
        assert (
            np.mean(states_with_stim[:, 0, 0, 0])
            > np.mean(states_no_stim[:, 0, 0, 0]) + 1e-4
        ), "Stimulus should increase activity at stimulated node"

    def test_stimulus_impact_decreases_with_distance(self):
        """Directly stimulated node must have higher final activity than non-stimulated nodes.

        Node 0 receives direct drive; nodes 1 and 2 do not.  With no inter-node
        coupling the final state of node 0's first state variable must exceed
        those of nodes 1 and 2.
        """
        simulation_length = 20.0
        n_nodes = 3
        dt = 0.1

        # Setup network
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)

        # Create stimulus on node 0
        stim_weights = np.zeros(n_nodes)
        stim_weights[0] = 1.0  # Only stimulate node 0

        temporal = equations.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 0.5

        stim_pattern = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights
        )

        # Attach stimulus to the subnetwork
        stim = stimulus_utils.create_stimulus(
            target_subnet=subnet,
            stimulus=stim_pattern,
            stimulus_cvar=np.r_[0],
            projection_scale=1.0,
        )
        subnet.stimuli = [stim]

        nets = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim = Simulator(
            nets=nets,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim.configure()

        # Run simulation
        result = sim.run(initial_conditions=[np.zeros((2, n_nodes, 1))])
        time, states = result[0]

        # Extract final states (last time point)
        final_states = states[-1]  # (cvar, node, mode)

        # Node 0 (stimulated) should have highest values
        assert final_states[0, 0, 0] > final_states[0, 1, 0], (
            "Stimulated node should have higher state than unstimulated nodes"
        )

        assert final_states[0, 0, 0] > final_states[0, 2, 0], (
            "Stimulated node should have higher state than other unstimulated nodes"
        )

    def test_time_varying_stimulus(self):
        """A cosine-modulated stimulus produces a time-varying trajectory.

        A low-frequency (0.1 Hz) cosine stimulus with amplitude 0.5 is applied
        to all nodes.  The test verifies that the simulation completes without
        error.
        """
        simulation_length = 30.0
        n_nodes = 2
        dt = 0.1

        # Setup network
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)

        # Create time-varying stimulus (ramping up then down)
        stim_weights = np.ones(n_nodes)  # Stimulate all nodes

        temporal = equations.Cosine()
        temporal.parameters["frequency"] = 0.1  # Low frequency oscillation
        temporal.parameters["amp"] = 0.5

        stim_pattern = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights
        )

        stim = stimulus_utils.create_stimulus(
            target_subnet=subnet,
            stimulus=stim_pattern,
            stimulus_cvar=np.r_[0],
            projection_scale=1.0,
        )
        subnet.stimuli = [stim]

        nets = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim = Simulator(
            nets=nets,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim.configure()

        # Run simulation
        result = sim.run(initial_conditions=[np.zeros((2, n_nodes, 1))])
        time, states = result[0]

        # Extract time evolution of first state variable at node 0
        # states shape: (time, cvar, node, mode)
        state_time_course = states[:, 0, 0, 0]

        # Check that state varies over time (due to oscillating stimulus)
        std_deviation = np.std(state_time_course)
        assert std_deviation > 0.01, (
            "Time-varying stimulus should cause state to vary over time"
        )

        # Verify we have significant variation (not just noise)
        state_range = np.max(state_time_course) - np.min(state_time_course)
        assert state_range > 0.1, (
            "Time-varying stimulus should create measurable state variation"
        )

    def test_pulse_stimulus(self):
        """Test that pulse train stimulus creates discrete activations."""
        simulation_length = 30.0
        n_nodes = 2
        dt = 0.1

        # Setup network
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)

        # Create pulse train stimulus
        stim_weights = np.ones(n_nodes)

        temporal = equations.PulseTrain()
        temporal.parameters["onset"] = 5.0  # Start at 5ms
        temporal.parameters["T"] = 10.0  # Period of 10ms
        temporal.parameters["tau"] = 2.0  # Pulse width 2ms
        temporal.parameters["amp"] = 0.5

        stim_pattern = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights
        )

        stim = stimulus_utils.create_stimulus(
            target_subnet=subnet,
            stimulus=stim_pattern,
            stimulus_cvar=np.r_[0],
            projection_scale=1.0,
        )
        subnet.stimuli = [stim]

        nets = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim = Simulator(
            nets=nets,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim.configure()

        # Run simulation
        result = sim.run()
        time, states = result[0]

        # Extract time course
        # states shape: (time, cvar, node, mode)
        state_time_course = states[:, 0, 0, 0]
        time_points = np.arange(len(state_time_course)) * dt

        # Check that before onset, states are lower (pulse hasn't started)
        pre_onset_mask = time_points < 5.0
        post_onset_mask = time_points >= 5.0

        # Pulse train creates variation, check standard deviation increases
        pre_onset_std = np.std(state_time_course[pre_onset_mask])
        post_onset_std = np.std(state_time_course[post_onset_mask])

        assert post_onset_std > pre_onset_std + 0.01, (
            "Pulse train should increase state variation after onset"
        )

    def test_spatially_varying_stimulus(self):
        """Test that spatially-varying stimulus creates node-specific effects."""
        simulation_length = 20.0
        n_nodes = 3
        dt = 0.1

        # Setup network
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)

        # Create spatially-varying stimulus
        stim_weights = np.array([1.0, 0.5, 0.2])  # Different strengths per node

        temporal = equations.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0

        stim_pattern = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights
        )

        stim = stimulus_utils.create_stimulus(
            target_subnet=subnet,
            stimulus=stim_pattern,
            stimulus_cvar=np.r_[0],
            projection_scale=1.0,
        )
        subnet.stimuli = [stim]

        nets = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim = Simulator(
            nets=nets,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim.configure()

        # Run simulation
        result = sim.run(initial_conditions=[np.zeros((2, n_nodes, 1))])
        time, states = result[0]

        # Extract final states
        # states shape: (time, cvar, node, mode)
        final_states = states[-1]  # (cvar, node, mode) at last time step

        # Check spatial variation follows stimulus weights
        # Node with highest weight should have highest state
        # stim_weights = [1.0, 0.5, 0.2] for nodes 0, 1, 2
        assert final_states[0, 0, 0] > final_states[0, 1, 0], (
            "Node 0 (weight=1.0) should have higher state than node 1 (weight=0.5)"
        )

        assert final_states[0, 1, 0] > final_states[0, 2, 0], (
            "Node 1 (weight=0.5) should have higher state than node 2 (weight=0.2)"
        )

    def test_multiple_stimuli(self):
        """Test that multiple stimuli can be applied simultaneously to a subnetwork."""
        simulation_length = 20.0
        n_nodes = 3
        dt = 0.1

        # Setup network
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)

        # Create two stimuli: one on node 0, one on node 2
        stim_weights_1 = np.zeros(n_nodes)
        stim_weights_1[0] = 0.5

        stim_weights_2 = np.zeros(n_nodes)
        stim_weights_2[2] = 0.5

        temporal = equations.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0

        stim_pattern_1 = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights_1
        )

        stim_pattern_2 = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights_2
        )

        stim1 = stimulus_utils.create_stimulus(
            target_subnet=subnet,
            stimulus=stim_pattern_1,
            stimulus_cvar=np.r_[0],
            projection_scale=1.0,
        )

        stim2 = stimulus_utils.create_stimulus(
            target_subnet=subnet,
            stimulus=stim_pattern_2,
            stimulus_cvar=np.r_[0],  # Same coupling variable, different spatial pattern
            projection_scale=1.0,
        )

        # Attach both stimuli to the subnetwork
        subnet.stimuli = [stim1, stim2]

        nets = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim = Simulator(
            nets=nets,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim.configure()

        # Run simulation
        result = sim.run(initial_conditions=[np.zeros((2, n_nodes, 1))])
        time, states = result[0]

        # Extract final states
        final_states = states[-1]  # (cvar, node, mode)

        # Both stimulated nodes should have elevated states
        assert final_states[0, 0, 0] > final_states[0, 1, 0], (
            "Node 0 (stimulated) should have higher state than node 1 (unstimulated)"
        )

        assert final_states[0, 2, 0] > final_states[0, 1, 0], (
            "Node 2 (stimulated) should have higher state than node 1 (unstimulated)"
        )

    def test_stimulus_with_projection_scale(self):
        """Test that projection_scale controls stimulus intensity."""
        simulation_length = 20.0
        n_nodes = 2
        dt = 0.1

        # Create stimulus with small scale
        stim_weights = np.ones(n_nodes)
        temporal = equations.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0

        stim_pattern = patterns.StimuliRegion(
            temporal=temporal, connectivity=Connectivity(
                centres=np.ones((n_nodes, 3)),
                weights=np.ones((n_nodes, n_nodes)) * 0.1,
                tract_lengths=np.zeros((n_nodes, n_nodes)),
                region_labels=np.array([f"region_{i}" for i in range(n_nodes)]),
                speed=np.array([1.0]),
            ), weight=stim_weights
        )
        stim_pattern.configure_time(np.arange(0.0, simulation_length + dt, dt).reshape((1, -1)))
        stim_pattern.configure_space()

        stim_pattern_2 = patterns.StimuliRegion(
            temporal=temporal, connectivity=Connectivity(
                centres=np.ones((n_nodes, 3)),
                weights=np.ones((n_nodes, n_nodes)) * 0.1,
                tract_lengths=np.zeros((n_nodes, n_nodes)),
                region_labels=np.array([f"region_{i}" for i in range(n_nodes)]),
                speed=np.array([1.0]),
            ), weight=stim_weights
        )
        stim_pattern_2.configure_time(np.arange(0.0, simulation_length + dt, dt).reshape((1, -1)))
        stim_pattern_2.configure_space()

        stim_small = stimulus_utils.create_stimulus(
            target_subnet=Subnetwork(
                name="small",
                model=models.Generic2dOscillator(),
                scheme=integrators.EulerDeterministic(dt=dt),
                nnodes=n_nodes,
            ),
            stimulus=stim_pattern,
            stimulus_cvar=np.r_[0],
            projection_scale=0.5,  # Small scale
        )

        stim_large = stimulus_utils.create_stimulus(
            target_subnet=Subnetwork(
                name="large",
                model=models.Generic2dOscillator(),
                scheme=integrators.EulerDeterministic(dt=dt),
                nnodes=n_nodes,
            ),
            stimulus=stim_pattern_2,
            stimulus_cvar=np.r_[0],
            projection_scale=2.0,  # Large scale
        )

        # Run with small scale
        subnet_small = Subnetwork(
            name="small_net",
            model=models.Generic2dOscillator(),
            scheme=integrators.EulerDeterministic(dt=dt),
            nnodes=n_nodes,
            stimuli=[stim_small],
        )
        # Fix the target reference to point to the actual subnetwork
        stim_small.target = subnet_small

        nets_small = NetworkSet(
            subnets=[subnet_small],
            projections=[],
        )

        sim_small = Simulator(
            nets=nets_small,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim_small.configure()

        _zero_ic = [np.zeros((2, n_nodes, 1))]
        result_small = sim_small.run(initial_conditions=_zero_ic)
        time_small, states_small = result_small[0]
        final_small = states_small[-1]  # (cvar, node, mode)

        # Run with large scale
        subnet_large = Subnetwork(
            name="large_net",
            model=models.Generic2dOscillator(),
            scheme=integrators.EulerDeterministic(dt=dt),
            nnodes=n_nodes,
            stimuli=[stim_large],
        )
        # Fix the target reference to point to the actual subnetwork
        stim_large.target = subnet_large

        nets_large = NetworkSet(
            subnets=[subnet_large],
            projections=[],
        )

        sim_large = Simulator(
            nets=nets_large,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim_large.configure()

        result_large = sim_large.run(initial_conditions=_zero_ic)
        time_large, states_large = result_large[0]
        final_large = states_large[-1]  # (cvar, node, mode)

        # Larger scale should produce larger states
        assert final_large[0, 0, 0] > final_small[0, 0, 0] + 0.1, (
            "Larger projection_scale should produce larger state values"
        )

    def test_add_stimulus_convenience_method(self):
        """Test Subnetwork.add_stimulus() convenience method."""
        simulation_length = 20.0
        n_nodes = 3
        dt = 0.1

        # Setup network
        conn, subnet = setup_linear_network(n_nodes=n_nodes, dt=dt)

        # Create stimulus pattern
        stim_weights = np.zeros(n_nodes)
        stim_weights[0] = 1.0

        temporal = equations.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 0.5

        stim_pattern = patterns.StimuliRegion(
            temporal=temporal, connectivity=conn, weight=stim_weights
        )

        # Use the convenience method
        stim = subnet.add_stimulus(
            stimulus=stim_pattern,
            stimulus_cvar=np.r_[0],
            projection_scale=1.0,
        )

        # Verify stim was added
        assert len(subnet.stimuli) == 1
        assert subnet.stimuli[0] is stim

        nets = NetworkSet(
            subnets=[subnet],
            projections=[],
        )

        sim = Simulator(
            nets=nets,
            simulation_length=simulation_length,
            monitors=[monitors.Raw()],
        )
        sim.configure()

        # Run simulation — should complete without error
        result = sim.run(initial_conditions=[np.zeros((2, n_nodes, 1))])
        time, states = result[0]

        # Verify stimulus had an effect
        assert states[-1, 0, 0, 0] != 0.0, (
            "Stimulated node should have non-zero state"
        )


def test_mosaic_stimulus_slices_by_node_indices_before_weights():
    """Python Stim.get_coupling must slice full-connectome stimuli by target.node_indices before applying weights."""
    from scipy import sparse as sp
    from tvb.datatypes import connectivity

    conn = connectivity.Connectivity(
        weights=np.zeros((4, 4)),
        tract_lengths=np.zeros((4, 4)),
        region_labels=np.array(["r0", "r1", "r2", "r3"]),
        centres=np.zeros((4, 3)),
    )
    conn.configure()

    def run_backend(backend, spatial_csr=None):
        net = NetworkSet.from_connectivity(
            conn,
            subnetworks=[
                {
                    "name": "A",
                    "node_indices": [0, 1],
                    "model": models.Linear(gamma=np.array([-1.0])),
                    "scheme": integrators.EulerDeterministic(dt=0.5),
                },
                {
                    "name": "B",
                    "node_indices": [2, 3],
                    "model": models.Linear(gamma=np.array([-1.0])),
                    "scheme": integrators.EulerDeterministic(dt=0.5),
                },
            ],
        )
        pat = patterns.StimuliRegion(
            temporal=equations.Linear(parameters={"a": 0.0, "b": 1.0}),
            connectivity=conn,
            weight=np.array([1.0, 0.0, 0.0, 5.0], dtype=float),
        )
        net.subnets[1].add_stimulus(pat, stimulus_cvar="x", weights=spatial_csr)
        sim = Simulator(
            nets=net,
            simulation_length=2.0,
            monitors=[monitors.Raw()],
            backend=backend,
        ).configure()
        return sim.run(initial_conditions=net.zero_states())[0][1][-1, 0, :, 0]

    expected = np.array([0.0, 0.0, 0.0, 5.0 * (1.0 - 0.5**4)])
    py_final = run_backend("python")
    cpp_final = run_backend("cpp")
    np.testing.assert_allclose(cpp_final, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(py_final, cpp_final, rtol=1e-5, atol=1e-6)

    I2 = sp.eye(2, format="csr")
    py_weighted = run_backend("python", spatial_csr=I2)
    cpp_weighted = run_backend("cpp", spatial_csr=I2)
    np.testing.assert_allclose(py_weighted, cpp_weighted, rtol=1e-5, atol=1e-6)


def test_mosaic_stimulus_time_grid_matches_ceil_step_count():
    """Stim.configure must allocate n_steps + 1 time points matching ceil(simulation_length / dt)."""
    def run_backend(backend):
        m = models.Generic2dOscillator()
        m.configure()
        sn = Subnetwork(
            name="A",
            model=m,
            scheme=integrators.HeunDeterministic(dt=0.01),
            nnodes=2,
        ).configure()
        sn.stimuli = [stimulus_utils.constant_stim(sn, amplitude=1.0)]
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        sim = Simulator(
            nets=ns,
            simulation_length=0.07,
            monitors=[monitors.Raw()],
            backend=backend,
        ).configure()
        return sim.run(initial_conditions=ns.zero_states())[0]

    t_cpp, x_cpp = run_backend("cpp")
    t_py, x_py = run_backend("python")
    np.testing.assert_allclose(t_py, t_cpp, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(x_py, x_cpp, rtol=1e-5, atol=1e-6)


def test_mosaic_stimuli_surface_with_subcortical_rois_python_cpp_parity():
    """Stim.get_coupling must zero-pad StimuliSurface for trailing subcortical ROIs (Python/C++ parity)."""
    import scipy.sparse as sp
    from tvb.datatypes import surfaces
    from tvb.simulator.mosaic import LocalConnectivityProjection

    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    surf = surfaces.CorticalSurface(vertices=verts, triangles=tris)
    surf.configure()
    surf.geodesic_distance = lambda foci, max_dist=None, matrix=False: np.linalg.norm(
        verts - verts[foci[0]], axis=1
    )

    lcp = LocalConnectivityProjection(
        matrix=sp.csr_matrix(np.zeros((4, 4))),
        coupling_strength=np.array([0.0]),
        n_vertices=4,
        region_mapping=np.array([0, 0, 1, 1, 2, 3], dtype=int),
        n_rois=4,
    ).configure(n_nodes=6)

    def run_case(backend, weights=None):
        sn = Subnetwork(
            name="cortex",
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            scheme=integrators.HeunDeterministic(dt=0.05),
            nnodes=6,
            local_connectivity=lcp,
        ).configure()
        pat = patterns.StimuliSurface(
            surface=surf,
            focal_points_triangles=np.array([0], dtype=np.int32),
            spatial=equations.Gaussian(
                parameters={"amp": 1.0, "sigma": 1.0, "midpoint": 0.0, "offset": 0.0}
            ),
            temporal=equations.Linear(parameters={"a": 0.0, "b": 1.0}),
        )
        sn.stimuli = [
            Stim(
                stimulus=pat,
                target=sn,
                target_cvar=np.array([0]),
                projection_scale=1.0,
                weights=weights,
            )
        ]
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        sim = Simulator(
            nets=ns,
            monitors=[monitors.Raw()],
            simulation_length=0.2,
            backend=backend,
        ).configure()
        return sim.run(initial_conditions=[np.zeros((2, 6, 1))])[0]

    t_cpp, x_cpp = run_case("cpp")
    t_py, x_py = run_case("python")
    np.testing.assert_allclose(t_py, t_cpp, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(x_py, x_cpp, rtol=1e-5, atol=1e-6)

    w_csr = 0.5 * sp.eye(6, format="csr")
    t_cpp_w, x_cpp_w = run_case("cpp", weights=w_csr)
    t_py_w, x_py_w = run_case("python", weights=w_csr)
    np.testing.assert_allclose(t_py_w, t_cpp_w, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(x_py_w, x_cpp_w, rtol=1e-5, atol=1e-6)


