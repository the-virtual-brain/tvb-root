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
Tests for :class:`~tvb.simulator.mosaic.NetworkSet`.

The primary test (``test_networkset``) validates the coupling computation
produced by :meth:`~tvb.simulator.mosaic.NetworkSet.cfun` against a manually
replicated implementation of :meth:`~tvb.simulator.mosaic.BaseProjection.apply`.
The approach is:

1. Pre-populate each projection's history buffer with known random states.
2. Call :meth:`~tvb.simulator.mosaic.NetworkSet.cfun`.
3. Independently reconstruct the expected coupling by following the same
   CSR-based gather → weight → reduce → scale → mode-map pipeline.
4. Assert element-wise equality for every supported cvar-mapping topology
   (many-to-one reduction, one-to-many broadcast, element-wise M→M).
"""

import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling as classic_coupling
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.simulator import Simulator as ClassicSimulator
from tvb.simulator.mosaic import (
    BaseProjection,
    Coupling,
    InterProjection,
    IntraProjection,
    MosaicSimulator,
    NetworkSet,
    Simulator,
    Stim,
    Subnetwork,
    coupling as mosaic_coupling,
    from_classic_coupling,
)
from .test_base import BaseMosaicTest


class TestNetwork(BaseMosaicTest):
    """Unit and integration tests for :class:`~tvb.simulator.mosaic.NetworkSet`.

    ``test_networkset`` is the primary white-box test: it manually replicates
    the logic of :meth:`~tvb.simulator.mosaic.BaseProjection.apply` and
    asserts that :meth:`~tvb.simulator.mosaic.NetworkSet.cfun` returns the
    same values.  This makes the test sensitive to changes in the
    buffer-indexing formula and the CSR reduction scheme.
    """

    def test_networkset(self):
        """Validate cfun() output by manually replicating BaseProjection.apply().

        Procedure
        ---------
        1. Pre-populate every slot of each projection's history buffer with
           distinct random states via ``update_buffer()``.
        2. Call :meth:`~tvb.simulator.mosaic.NetworkSet.cfun` at ``t=0``.
        3. For each projection, independently reconstruct the expected coupling:
           gather delayed states using the ``(t-1-idelays+horizon) % horizon``
           index formula, apply CSR weights, reduce per target node, scale,
           and mode-map.
        4. Compare actual vs expected with ``np.testing.assert_allclose``
           for all supported cvar-mapping topologies (many-to-one, one-to-many,
           element-wise M→M).
        """
        # Setup with zero lengths for projections to ensure minimal delay (idelays=2)
        # This makes assertions simpler as 'delayed' state is the current state.
        conn, ix, cortex, thalamus, a, nets = self.setup()
        
        # Create random test states and coupling variables
        x = self._randn_like_states(nets.zero_states())
        c = self._randn_like_cvars(nets.zero_cvars())  # For testing initial values

        # --- Pre-populate history buffers with known "past" states ---
        # Store mock past states: mock_past_source_states[projection_index][past_step_index_in_buffer]
        mock_past_source_states_for_projections = [{} for _ in nets.projections]

        for proj_idx, proj in enumerate(nets.projections):
            # For each projection, fill its history buffer with distinct "past" states.
            # These steps are relative to the buffer's circular indexing.
            for s_buffer_idx in range(proj._horizon): # Fill ALL buffer slots
                # Create a distinct random state for this projection's source type at this "past" slot
                past_state_shape = (
                    proj.source.model.nvar,
                    proj.source.nnodes,
                    proj.source.model.number_of_modes
                )
                mock_state_for_slot = np.random.randn(*past_state_shape)
                mock_past_source_states_for_projections[proj_idx][s_buffer_idx] = mock_state_for_slot
                proj.update_buffer(mock_state_for_slot, s_buffer_idx)

        # Test coupling computation, using current_step_idx=0
        # cfun only calls apply (buffer updates happen post-integration in step())
        current_step_idx = 0
        c_new = nets.cfun(current_step_idx, x)
        
        # Verify coupling for each projection
        for proj_idx, proj in enumerate(nets.projections):
            src_state_current = getattr(x, proj.source.name) # Current state of source subnetwork
            tgt_coupling_actual = getattr(c_new, proj.target.name) # Actual coupling calculated by cfun

            # --- Replicate BaseProjection.apply logic to calculate expected coupling ---
            # Calculate time_indices using t-1 formula matching updated apply() method
            time_indices_for_proj_connections = (current_step_idx - 1 - proj.idelays + proj._horizon) % proj._horizon

            # Construct the 'delayed_states' array that BaseProjection.apply would gather.
            # Shape: (n_source_cvar_proj, nnz_proj_weights, n_source_modes)
            delayed_input_values = np.empty((
                proj.source_cvar.size, 
                proj.weights.data.size, 
                proj.source.model.number_of_modes 
            ))

            mock_history_for_this_proj = mock_past_source_states_for_projections[proj_idx]

            for i_scv_proj, scv_model_idx in enumerate(proj.source_cvar):
                for k_conn in range(proj.weights.data.size): 
                    src_node_for_conn = proj.weights.indices[k_conn] 
                    buffer_idx_for_conn = time_indices_for_proj_connections[k_conn]

                    # Read from the mock state pre-filled into the buffer at this slot
                    past_source_state_array = mock_history_for_this_proj[buffer_idx_for_conn]
                    delayed_input_values[i_scv_proj, k_conn, :] = \
                        past_source_state_array[scv_model_idx, src_node_for_conn, :]
            
            # Apply weights (element-wise to the gathered delayed_input_values)
            # proj.weights.data has shape (nnz,)
            weighted_delayed_expected = proj.weights.data[np.newaxis, :, np.newaxis] * delayed_input_values
            
            # Sum inputs per target node using reduceat (CSR format specific)
            # summed_input_expected shape: (n_source_cvar_proj, n_target_nodes, n_source_modes)
            summed_input_expected = np.add.reduceat(
                weighted_delayed_expected,
                proj.weights.indptr[:-1], # Defines segments for summation over axis 1
                axis=1 # Sum along the nnz/connections dimension
            )
            
            # Apply scaling factor
            scaled_input_expected = proj.scale * summed_input_expected
            
            # Apply mode mapping
            # aff_expected shape: (n_source_cvar_proj, n_target_nodes, n_target_modes)
            aff_expected = scaled_input_expected @ proj.mode_map
            # --- End of replicating BaseProjection.apply logic ---

            # Now, compare tgt_coupling_actual with aff_expected based on cvar mapping rules
            # tgt_coupling_actual has shape (n_target_model_cvars, n_target_nodes, n_target_modes)
            
            if proj.target_cvar.size == 1:  # M source cvars to 1 target cvar (Reduction)
                # Expected value is sum over source_cvar dimension of aff_expected
                expected_val_for_single_target_cvar = aff_expected.sum(axis=0)
                np.testing.assert_allclose(
                    tgt_coupling_actual[proj.target_cvar[0], :, :],
                    expected_val_for_single_target_cvar,
                    rtol=1e-5, atol=1e-8 
                )
            elif proj.source_cvar.size == 1: # 1 source cvar to N target cvars (Broadcasting)
                # aff_expected has shape (1, n_target_nodes, n_target_modes)
                # Squeeze it for comparison with each of the N target cvars
                squeezed_aff_expected = aff_expected.squeeze(axis=0)
                for tcv_model_idx in proj.target_cvar:
                    np.testing.assert_allclose(
                        tgt_coupling_actual[tcv_model_idx, :, :],
                        squeezed_aff_expected,
                        rtol=1e-5, atol=1e-8
                    )
            elif proj.source_cvar.size == proj.target_cvar.size: # M source cvars to M target cvars (Element-wise)
                # Compare each corresponding source_cvar contribution in aff_expected
                # to the relevant target_cvar slice in tgt_coupling_actual.
                for i_map_idx in range(proj.source_cvar.size):
                    tcv_model_idx = proj.target_cvar[i_map_idx]
                    np.testing.assert_allclose(
                        tgt_coupling_actual[tcv_model_idx, :, :],
                        aff_expected[i_map_idx, :, :], # aff_expected is indexed by projection's source_cvar order
                        rtol=1e-5, atol=1e-8
                    )
            else:
                # This case should be caught by BaseProjection.apply's ValueError
                raise NotImplementedError(
                    f"Test logic for projection cvar mapping "
                    f"({proj.source_cvar.size} to {proj.target_cvar.size}) not implemented."
                )

    def test_netset_step(self):
        """Smoke test for a single :meth:`~tvb.simulator.mosaic.NetworkSet.step` call.

        Asserts that the returned state object has per-subnetwork shapes
        matching the expected ``(nvar, nnodes, modes)`` tuples
        ``[(6, 37, 1), (4, 39, 3)]``.
        """
        conn, ix, cortex, thalamus, a, nets = self.setup()
        x = nets.zero_states()
        nx = nets.step(0, x)
        self.assert_equal(
            [(6, 37, 1), (4, 39, 3)], nx.shape
        )


def _make_asymmetric_connectivity(n_regions=4, speed=4.0, zero_lengths=False):
    """Build a small deterministic asymmetric Connectivity for slicing/parity checks."""
    rng = np.random.default_rng(123)
    weights = rng.uniform(0.05, 0.35, size=(n_regions, n_regions))
    # Keep distinct off-diagonal structure and explicit zeros to verify sparsity/transpose.
    weights[0, 1] = 0.0
    if zero_lengths:
        tract_lengths = np.zeros((n_regions, n_regions), dtype=np.float64)
    else:
        tract_lengths = rng.uniform(1.0, 8.0, size=(n_regions, n_regions))
        tract_lengths[weights == 0.0] = 0.0
    conn = Connectivity(
        weights=weights,
        tract_lengths=tract_lengths,
        speed=np.array([float(speed)]),
        centres=rng.uniform(0.0, 50.0, size=(n_regions, 3)),
        region_labels=np.array([f"R{i}" for i in range(n_regions)], dtype="U128"),
    )
    conn.configure()
    return conn


class TestClassicCouplingBridge:
    """Tests for ``from_classic_coupling`` and BaseProjection cfun tightening."""

    def test_from_classic_coupling_passthrough_and_errors(self):
        assert from_classic_coupling is mosaic_coupling.from_classic_coupling
        assert from_classic_coupling(None) is None

        m_lin = mosaic_coupling.Linear(a=0.4, b=0.2)
        assert from_classic_coupling(m_lin) is m_lin
        m_base = Coupling()
        assert from_classic_coupling(m_base) is m_base

        class CustomClassic(classic_coupling.Coupling):
            pass

        for bad in (
            classic_coupling.Coupling(),
            classic_coupling.SparseCoupling(),
            CustomClassic(),
            "linear",
            42,
        ):
            with pytest.raises(TypeError):
                from_classic_coupling(bad)

    def test_from_classic_coupling_all_eight_classes(self):
        cases = [
            (
                classic_coupling.Linear(a=np.array([0.25]), b=np.array([-0.1])),
                mosaic_coupling.Linear,
                ("a", "b"),
            ),
            (
                classic_coupling.Scaling(a=np.array([0.35])),
                mosaic_coupling.Scaling,
                ("a",),
            ),
            (
                classic_coupling.Sigmoidal(
                    cmin=np.array([-0.5]),
                    cmax=np.array([2.5]),
                    midpoint=np.array([1.2]),
                    a=np.array([1.8]),
                    sigma=np.array([45.0]),
                ),
                mosaic_coupling.Sigmoidal,
                ("cmin", "cmax", "midpoint", "a", "sigma"),
            ),
            (
                classic_coupling.SigmoidalJansenRit(
                    cmin=np.array([0.0]),
                    cmax=np.array([0.01]),
                    midpoint=np.array([5.5]),
                    r=np.array([0.62]),
                    a=np.array([2.0]),
                ),
                mosaic_coupling.SigmoidalJansenRit,
                ("cmin", "cmax", "midpoint", "r", "a"),
            ),
            (
                classic_coupling.Difference(a=np.array([0.42])),
                mosaic_coupling.Difference,
                ("a",),
            ),
            (
                classic_coupling.Kuramoto(a=np.array([0.75])),
                mosaic_coupling.Kuramoto,
                ("a",),
            ),
            (
                classic_coupling.HyperbolicTangent(
                    a=np.array([1.5]),
                    b=np.array([0.8]),
                    midpoint=np.array([0.3]),
                    sigma=np.array([2.2]),
                ),
                mosaic_coupling.HyperbolicTangent,
                ("a", "b", "midpoint", "sigma"),
            ),
            (
                classic_coupling.PreSigmoidal(
                    H=np.array([0.7]),
                    Q=np.array([1.2]),
                    G=np.array([40.0]),
                    P=np.array([1.5]),
                    theta=np.array([0.25]),
                    dynamic=False,
                    globalT=True,
                ),
                mosaic_coupling.PreSigmoidal,
                ("H", "Q", "G", "P", "theta"),
            ),
        ]

        for classic_cf, expected_cls, param_names in cases:
            converted = from_classic_coupling(classic_cf)
            assert isinstance(converted, expected_cls)
            for pname in param_names:
                val = getattr(converted, pname)
                assert isinstance(val, np.ndarray)
                assert val.ndim >= 1
                assert val.flags.writeable
                np.testing.assert_allclose(val, getattr(classic_cf, pname))

        jr_conv = from_classic_coupling(classic_coupling.SigmoidalJansenRit())
        assert jr_conv.use_classic == 1

        ps_dyn = from_classic_coupling(
            classic_coupling.PreSigmoidal(dynamic=True, globalT=False)
        )
        assert ps_dyn.dynamic is True
        assert ps_dyn.globalT is False

        ps_stat = from_classic_coupling(
            classic_coupling.PreSigmoidal(dynamic=False, globalT=True)
        )
        assert ps_stat.dynamic is False
        assert ps_stat.globalT is True

        # Numerical check on post/pre hooks
        x = np.array([[0.3, -0.4, 1.1]])
        lin_classic = classic_coupling.Linear(a=np.array([0.25]), b=np.array([-0.1]))
        lin_mosaic = from_classic_coupling(lin_classic)
        np.testing.assert_allclose(lin_mosaic.post(x), lin_classic.post(x))

        sig_classic = classic_coupling.Sigmoidal(sigma=np.array([10.0]))
        sig_mosaic = from_classic_coupling(sig_classic)
        np.testing.assert_allclose(sig_mosaic.post(x), sig_classic.post(x))

    def test_projection_auto_converts_and_enforces_cfun_trait(self):
        assert BaseProjection.cfun.field_type is Coupling

        w = sp.csr_matrix(np.array([[0.0, 0.5], [0.3, 0.0]], dtype=np.float64))
        l = sp.csr_matrix(np.zeros((2, 2), dtype=np.float64))
        classic_lin = classic_coupling.Linear(a=np.array([0.4]), b=np.array([0.05]))

        bp = BaseProjection(
            weights=w,
            lengths=l,
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            cv=1.0,
            dt=0.1,
            cfun=classic_lin,
        )
        assert isinstance(bp.cfun, mosaic_coupling.Linear)
        np.testing.assert_allclose(bp.cfun.a, [0.4])
        np.testing.assert_allclose(bp.cfun.b, [0.05])

        intra = IntraProjection(
            weights=w,
            lengths=l,
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            cv=1.0,
            dt=0.1,
            cfun=classic_coupling.Scaling(a=np.array([0.8])),
        )
        assert isinstance(intra.cfun, mosaic_coupling.Scaling)
        np.testing.assert_allclose(intra.cfun.a, [0.8])

        src = Subnetwork(
            name="s",
            model=models.Linear(),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
        ).configure()
        tgt = Subnetwork(
            name="t",
            model=models.Linear(),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
        ).configure()
        inter = InterProjection(
            source=src,
            target=tgt,
            weights=w,
            lengths=l,
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            cv=1.0,
            dt=0.1,
            cfun=classic_coupling.Difference(a=np.array([0.2])),
        )
        assert isinstance(inter.cfun, mosaic_coupling.Difference)
        np.testing.assert_allclose(inter.cfun.a, [0.2])

        with pytest.raises(TypeError):
            BaseProjection(
                weights=w,
                lengths=l,
                source_cvar=np.array([0]),
                target_cvar=np.array([0]),
                cfun="not_a_coupling",
            )
        with pytest.raises(TypeError):
            bp.cfun = "not_a_coupling"


class TestZeroArgConstructionAndTraits:
    """Tests for zero-arg construction, deserialization lifecycle, and trait tightening."""

    def test_base_projection_zero_arg_lifecycle_and_idempotence(self):
        bp = BaseProjection()
        assert bp.weights is None
        assert bp.lengths is None
        assert bp.cfun is None
        with pytest.raises(ValueError, match="weights must be set"):
            bp.configure()

        w_raw = np.array([[0.0, 0.5], [0.25, 0.0]], dtype=np.float64)
        l_raw = np.array([[0.0, 0.6], [0.3, 0.0]], dtype=np.float64)
        bp.weights = sp.csr_matrix(w_raw)
        bp.lengths = sp.csr_matrix(l_raw)
        bp.source_cvar = np.array([0])
        bp.target_cvar = np.array([0])
        bp.cv = 2.0
        bp.dt = 0.1
        bp.cfun = mosaic_coupling.Linear(a=0.5, b=0.0)
        assert bp.configure() is bp

        ref = BaseProjection(
            weights=sp.csr_matrix(w_raw),
            lengths=sp.csr_matrix(l_raw),
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            cv=2.0,
            dt=0.1,
            cfun=mosaic_coupling.Linear(a=0.5, b=0.0),
        ).configure()

        np.testing.assert_array_equal(bp.idelays, ref.idelays)
        assert bp.max_delay == ref.max_delay
        assert bp._horizon == ref._horizon == ref.max_delay + 1
        np.testing.assert_allclose(bp.weights.toarray(), ref.weights.toarray())

        # Re-configuring must be idempotent and not double-add epsilon.
        lengths_data_before = bp.lengths.data.copy()
        bp.configure()
        np.testing.assert_array_equal(bp.lengths.data, lengths_data_before)
        np.testing.assert_array_equal(bp.idelays, ref.idelays)

        # Simulated H5 deserialization: already-harmonized weights/lengths/idelays loaded.
        deser = BaseProjection()
        deser.weights = ref.weights.copy()
        deser.lengths = ref.lengths.copy()
        deser.idelays = ref.idelays.copy()
        deser.source_cvar = np.array([0])
        deser.target_cvar = np.array([0])
        deser.cv = 2.0
        deser.dt = 0.1
        deser.configure()
        np.testing.assert_array_equal(deser.idelays, ref.idelays)
        np.testing.assert_array_equal(deser.lengths.data, ref.lengths.data)

        # Apply output matches direct construction.
        bp.configure_buffer(1, 2, 1)
        ref.configure_buffer(1, 2, 1)
        state = np.array([[[1.2], [-0.4]]], dtype=np.float32)
        for step in range(bp._horizon):
            bp.update_buffer(state, step)
            ref.update_buffer(state, step)
        tgt_bp = np.zeros((1, 2, 1))
        tgt_ref = np.zeros((1, 2, 1))
        bp.apply(tgt_bp, bp._horizon, np.eye(1, dtype=int))
        ref.apply(tgt_ref, ref._horizon, np.eye(1, dtype=int))
        np.testing.assert_allclose(tgt_bp, tgt_ref)

    def test_intra_projection_zero_arg_and_subnet_configure(self):
        intra = IntraProjection()
        assert intra.weights is None
        intra.weights = sp.csr_matrix(np.array([[0.0, 0.2], [0.3, 0.0]]))
        intra.lengths = sp.csr_matrix(np.array([[0.0, 0.2], [0.2, 0.0]]))
        intra.source_cvar = np.array([0])
        intra.target_cvar = np.array([0])
        intra.cv = 1.0
        intra.dt = 0.1

        sn = Subnetwork(
            name="a",
            model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
            projections=[intra],
        )
        sn.configure()
        assert intra._horizon == 3
        assert intra._history_buffer is not None
        nx = sn.step(0, sn.zero_states())
        assert nx.shape == (1, 2, 1)

    def test_inter_projection_zero_arg_and_mode_map_validation(self):
        inter = InterProjection()
        assert inter.source is None
        assert inter.target is None
        assert inter.mode_map is None

        with pytest.raises(ValueError, match="Source subnetwork"):
            inter.configure()

        src = Subnetwork(
            name="src",
            model=models.ReducedSetFitzHughNagumo(),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
        ).configure()
        tgt = Subnetwork(
            name="tgt",
            model=models.Linear(),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
        ).configure()

        inter.source = src
        inter.target = tgt
        inter.weights = sp.csr_matrix(np.array([[0.1, 0.2], [0.3, 0.4]]))
        inter.source_cvar = np.array([0])
        inter.target_cvar = np.array([0])
        inter.configure()
        assert inter.mode_map.shape == (3, 1)
        np.testing.assert_array_equal(inter.mode_map, np.ones((3, 1), dtype=np.int_))
        assert inter._history_buffer is not None

        bad = InterProjection()
        bad.source = src
        bad.target = tgt
        bad.weights = sp.csr_matrix(np.eye(2))
        bad.source_cvar = np.array([0])
        bad.target_cvar = np.array([0])
        bad.mode_map = np.ones((2, 2), dtype=np.int_)
        with pytest.raises(ValueError, match="mode_map shape"):
            bad.configure()

    def test_networkset_and_simulator_zero_arg_and_traits(self):
        # Declarative traits on Simulator
        assert "backend" in Simulator.declarative_attrs
        assert "rng_mode" in Simulator.declarative_attrs
        assert Simulator.backend.field_type is str
        assert Simulator.backend.default == "auto"
        assert Simulator.rng_mode.field_type is str
        assert Simulator.rng_mode.default == "numpy"

        ns = NetworkSet()
        assert ns.States is not None
        assert ns.zero_states() == ()

        from tvb.simulator.backend import has_cpp
        sim = MosaicSimulator()
        assert sim.nets is None
        assert sim.backend == ("cpp" if has_cpp() else "python")
        assert sim.rng_mode == "numpy"
        with pytest.raises(ValueError, match="nets must be set"):
            sim.configure()
        with pytest.raises(ValueError, match="nets must be set"):
            sim.run()

        sn_a = Subnetwork(
            name="a",
            model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
            node_indices=np.array([0, 1]),
        ).configure()
        sn_b = Subnetwork(
            name="b",
            model=models.Linear(gamma=np.array([-0.3])),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
            node_indices=np.array([2, 3]),
        ).configure()
        inter = InterProjection()
        inter.source = sn_a
        inter.target = sn_b
        inter.weights = sp.csr_matrix(np.array([[0.2, 0.0], [0.0, 0.2]]))
        inter.source_cvar = np.array([0])
        inter.target_cvar = np.array([0])

        ns.subnets = [sn_a, sn_b]
        ns.projections = [inter]
        ns.configure()
        assert ns.States._fields == ("a", "b")
        assert ns.zero_states().a.shape == (1, 2, 1)

        sim.nets = ns
        sim.monitors = [monitors.TemporalAverage(period=1.0)]
        sim.simulation_length = 3.0
        sim.configure()
        ((t, y),) = sim.run(random_state=7)
        assert t.shape == (3,)
        assert y.shape == (3, 1, 4, 1)

        # Preserved backend / rng_mode validation
        with pytest.raises(ValueError, match="retired"):
            Simulator(nets=ns, simulation_length=1.0, backend="numba")
        with pytest.raises(ValueError, match="philox"):
            Simulator(nets=ns, simulation_length=1.0, backend="python", rng_mode="philox")
        with pytest.raises(TypeError):
            Simulator(nets=ns, simulation_length=1.0, backend=123)
        sim.backend = "python"
        sim.rng_mode = "philox"
        with pytest.raises(ValueError, match="philox"):
            sim.configure()

    def test_subnetwork_stimuli_trait_and_no_circular_import(self):
        assert Subnetwork.stimuli.element_type is Stim
        sn = Subnetwork(
            name="s",
            model=models.Linear(),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
        )
        with pytest.raises(TypeError):
            sn.stimuli = ["not_a_stim"]
        with pytest.raises(TypeError):
            Subnetwork(
                name="s2",
                model=models.Linear(),
                scheme=integrators.HeunDeterministic(dt=0.1),
                nnodes=2,
                stimuli=[123],
            )

        stim_zero = Stim()
        assert stim_zero.target is None
        assert stim_zero.stimulus is None
        pat = patterns.StimuliRegion.from_weights(
            weight=np.array([1.0, 0.0]),
            temporal=equations.Linear(parameters={"a": 0.0, "b": 1.0}),
        )
        stim = Stim(target=sn, stimulus=pat, target_cvar=np.array([0]))
        sn.stimuli = [stim]
        assert sn.stimuli[0] is stim

        # Verify importing stimulus before subnetwork (and vice versa) in clean processes
        for stmt in (
            "from tvb.simulator.mosaic.stimulus import Stim; from tvb.simulator.mosaic.subnetwork import Subnetwork; assert Subnetwork.stimuli.element_type is Stim",
            "from tvb.simulator.mosaic.subnetwork import Subnetwork; from tvb.simulator.mosaic.stimulus import Stim; assert Subnetwork.stimuli.element_type is Stim",
        ):
            proc = subprocess.run(
                [sys.executable, "-c", stmt],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr


class TestNetworkSetFromConnectivity:
    """Tests for ``NetworkSet.from_connectivity`` slicing, couplings, and parity."""

    def test_from_connectivity_validation_errors(self):
        conn = _make_asymmetric_connectivity(n_regions=4)
        base_model = lambda: models.Linear(gamma=np.array([-0.5]))
        base_scheme = lambda: integrators.HeunDeterministic(dt=0.1)

        with pytest.raises(ValueError, match="non-empty"):
            NetworkSet.from_connectivity(conn, [])

        # Out-of-bounds index
        with pytest.raises(ValueError, match=r"\[0, 4\)"):
            NetworkSet.from_connectivity(
                conn,
                [{"name": "a", "node_indices": [0, 4], "model": base_model(), "scheme": base_scheme()}],
            )

        # Overlapping indices across subnetworks
        with pytest.raises(ValueError, match="overlap"):
            NetworkSet.from_connectivity(
                conn,
                [
                    {"name": "a", "node_indices": [0, 1], "model": base_model(), "scheme": base_scheme()},
                    {"name": "b", "node_indices": [1, 2], "model": base_model(), "scheme": base_scheme()},
                ],
            )

        # Duplicate index within one subnetwork
        with pytest.raises(ValueError, match="duplicate"):
            NetworkSet.from_connectivity(
                conn,
                [{"name": "a", "node_indices": [0, 0], "model": base_model(), "scheme": base_scheme()}],
            )

        # Duplicate subnetwork names
        with pytest.raises(ValueError, match="Duplicate subnetwork name"):
            NetworkSet.from_connectivity(
                conn,
                [
                    {"name": "dup", "node_indices": [0, 1], "model": base_model(), "scheme": base_scheme()},
                    {"name": "dup", "node_indices": [2, 3], "model": base_model(), "scheme": base_scheme()},
                ],
            )

        # Invalid conduction speed
        with pytest.raises(ValueError, match="conduction_speed"):
            NetworkSet.from_connectivity(
                conn,
                [{"name": "a", "node_indices": [0, 1], "model": base_model(), "scheme": base_scheme()}],
                conduction_speed=0.0,
            )

    def test_from_connectivity_asymmetric_slicing_and_classic_parity_single_and_split(self):
        conn = _make_asymmetric_connectivity(n_regions=4, speed=5.0, zero_lengths=True)
        dt = 0.1
        duration = 5.0
        a_val = 0.25
        classic_cfun = classic_coupling.Linear(a=np.array([a_val]), b=np.array([0.0]))

        rng = np.random.default_rng(99)
        init_state = rng.uniform(-0.5, 0.5, size=(2, 4, 1))

        # Classic TVB reference
        sim_classic = ClassicSimulator(
            connectivity=conn,
            model=models.Generic2dOscillator(),
            coupling=classic_cfun,
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=init_state[np.newaxis].copy(),
            monitors=(monitors.TemporalAverage(period=1.0),),
            backend="python",
        ).configure()
        ((t_cl, y_cl),) = sim_classic.run(simulation_length=duration)

        # 1) Single-subnet dict builder with classic coupling auto-conversion
        net_single = NetworkSet.from_connectivity(
            conn,
            [
                {
                    "name": "all",
                    "node_indices": np.arange(4),
                    "model": models.Generic2dOscillator(),
                    "scheme": integrators.HeunDeterministic(dt=dt),
                }
            ],
            intra_coupling=classic_cfun,
        )
        assert len(net_single.subnets) == 1
        assert len(net_single.subnets[0].projections) == 1
        assert len(net_single.projections) == 0
        assert net_single.subnets[0].projections[0].cv == pytest.approx(5.0)
        assert isinstance(net_single.subnets[0].projections[0].cfun, mosaic_coupling.Linear)

        sim_single = Simulator(
            nets=net_single,
            simulation_length=duration,
            monitors=[monitors.TemporalAverage(period=1.0)],
        )
        sim_single.configure()
        ((t_s, y_s),) = sim_single.run(initial_conditions=[init_state.copy()])
        np.testing.assert_allclose(t_s, t_cl, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(y_s, y_cl, rtol=1e-4, atol=1e-5)

        # 2) Two-subnet non-contiguous partition using Subnetwork instances + classic coupling
        idx_a = np.array([2, 0])
        idx_b = np.array([1, 3])
        sn_a = Subnetwork(
            name="A",
            model=models.Generic2dOscillator(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            node_indices=idx_a,
        )
        sn_b = Subnetwork(
            name="B",
            model=models.Generic2dOscillator(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            node_indices=idx_b,
        )
        net_split = NetworkSet.from_connectivity(
            conn,
            [sn_a, sn_b],
            intra_coupling=classic_cfun,
            inter_coupling=classic_cfun,
        )
        assert len(sn_a.projections) == 1
        assert len(sn_b.projections) == 1
        assert len(net_split.projections) == 2

        # Verify exact W[tgt, src] slicing convention on asymmetric inter-projection A -> B
        proj_ab = [p for p in net_split.projections if p.source.name == "A" and p.target.name == "B"][0]
        expected_w_ab = conn.weights[np.ix_(idx_b, idx_a)]
        np.testing.assert_allclose(proj_ab.weights.toarray(), expected_w_ab)

        sim_split = Simulator(
            nets=net_split,
            simulation_length=duration,
            monitors=[monitors.TemporalAverage(period=1.0)],
        )
        sim_split.configure()
        ((t_sp, y_sp),) = sim_split.run(
            initial_conditions=[init_state[:, idx_a, :].copy(), init_state[:, idx_b, :].copy()]
        )
        np.testing.assert_allclose(t_sp, t_cl, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(y_sp, y_cl, rtol=1e-4, atol=1e-5)

    def test_from_connectivity_explicit_projections_and_delays(self):
        conn = _make_asymmetric_connectivity(n_regions=4, speed=2.0, zero_lengths=False)
        dt = 0.1
        net = NetworkSet.from_connectivity(
            conn,
            [
                {
                    "name": "jr",
                    "node_indices": [0, 1],
                    "model": models.JansenRit(),
                    "scheme": integrators.HeunDeterministic(dt=dt),
                    "monitors": [monitors.TemporalAverage(period=1.0)],
                },
                {
                    "name": "lin",
                    "node_indices": [2, 3],
                    "model": models.Linear(),
                    "scheme": integrators.HeunDeterministic(dt=dt),
                },
            ],
            projections=[
                {
                    "source": "jr",
                    "target": "jr",
                    "cfun": classic_coupling.SigmoidalJansenRit(a=np.array([1.5])),
                },
                {
                    "source": "jr",
                    "target": "lin",
                    "source_cvar": "y1",
                    "target_cvar": [0],
                    "scale": 0.25,
                    "cfun": classic_coupling.Scaling(a=np.array([0.5])),
                },
            ],
            conduction_speed=4.0,
        )
        jr_sn = net.subnets[0]
        assert len(jr_sn.monitors) == 1
        assert len(jr_sn.projections) == 1
        assert isinstance(jr_sn.projections[0].cfun, mosaic_coupling.SigmoidalJansenRit)
        np.testing.assert_array_equal(jr_sn.projections[0].source_cvar, np.array([1, 2]))
        np.testing.assert_array_equal(jr_sn.projections[0].target_cvar, np.array([0]))
        assert jr_sn.projections[0].cv == pytest.approx(4.0)
        assert jr_sn.projections[0].max_delay > 0

        assert len(net.projections) == 1
        inter = net.projections[0]
        assert inter.scale == pytest.approx(0.25)
        assert isinstance(inter.cfun, mosaic_coupling.Scaling)
        np.testing.assert_array_equal(inter.source_cvar, np.array([1]))
        np.testing.assert_array_equal(inter.target_cvar, np.array([0]))

        # Dict-keyed projections and per-subnet/per-pair coupling specs
        pat = patterns.StimuliRegion.from_weights(
            weight=np.array([1.0, 0.0]),
            temporal=equations.Linear(parameters={"a": 0.0, "b": 0.5}),
        )
        unattached_stim = Stim(stimulus=pat, target_cvar=np.array([0]))
        net_dict = NetworkSet.from_connectivity(
            conn,
            [
                {
                    "name": "a",
                    "node_indices": [0, 1],
                    "model": models.Linear(),
                    "scheme": integrators.HeunDeterministic(dt=dt),
                    "stimuli": [unattached_stim],
                },
                {
                    "name": "b",
                    "node_indices": [2, 3],
                    "model": models.Linear(),
                    "scheme": integrators.HeunDeterministic(dt=dt),
                },
            ],
            projections={
                ("a", "b"): {"scale": 0.4},
            },
            inter_coupling={
                ("a", "b"): classic_coupling.Linear(a=np.array([0.3]), b=np.array([0.0])),
            },
        )
        assert unattached_stim.target is net_dict.subnets[0]
        assert len(net_dict.projections) == 1
        assert isinstance(net_dict.projections[0].cfun, mosaic_coupling.Linear)
        np.testing.assert_allclose(net_dict.projections[0].cfun.a, [0.3])

        # Verify C++ backend runs NetworkSet.from_connectivity seamlessly if compiled
        try:
            from tvb.simulator.backend.cpp import CppBackend  # noqa: F401
        except ImportError:
            pass
        else:
            sim_cpp = Simulator(
                nets=net_dict,
                simulation_length=1.0,
                monitors=[monitors.TemporalAverage(period=0.5)],
                backend="cpp",
            )
            sim_cpp.configure()
            ((t_c, y_c),) = sim_cpp.run(random_state=11)
            assert t_c.shape == (2,)
            assert y_c.shape == (2, 1, 4, 1)
            assert np.all(np.isfinite(y_c))


class TestAvailableSweepNoiseParams:
    """Tests for noise parameter discovery in ``NetworkSet.available_sweep_params``."""

    def test_deterministic_and_stochastic_noise_sweep_params(self):
        det = Subnetwork(
            name="det",
            model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.HeunDeterministic(dt=0.1),
            nnodes=2,
        ).configure()
        ns_det = NetworkSet(subnets=[det], projections=[]).configure()
        det_params = ns_det.available_sweep_params()
        assert set(det_params.keys()) == {"coupling", "projection", "model", "stimulus"}
        assert "det.gamma" in det_params["model"]

        # Stochastic subnetwork (even with base nsig=0.0) exposes noise keys
        stoch = Subnetwork(
            name="mpr",
            model=models.MontbrioPazoRoxin(),
            scheme=integrators.HeunStochastic(
                dt=0.1,
                noise=noise.Additive(nsig=np.array([0.0])),
            ),
            nnodes=2,
        ).configure()
        ns_mixed = NetworkSet(subnets=[det, stoch], projections=[]).configure()
        mixed_params = ns_mixed.available_sweep_params()

        assert set(mixed_params.keys()) == {
            "coupling",
            "projection",
            "model",
            "stimulus",
            "noise",
        }
        assert "mpr.noise_scale" in mixed_params["noise"]
        assert "mpr.nsig" in mixed_params["noise"]
        assert "mpr.nsig.r" in mixed_params["noise"]
        assert "mpr.nsig.V" in mixed_params["noise"]
        assert not any(k.startswith("det.") for k in mixed_params["noise"])
        assert "det.gamma" in mixed_params["model"]
        assert "mpr.eta" in mixed_params["model"]


class TestProjectionMutationSparsityAndDeferredCvars:
    """Regression tests for post-init mutation, equal-nnz sparsity, classic cfun, and deferred cvars."""

    def test_inter_projection_post_init_mutations_equal_nnz_and_classic_cfun(self):
        s_src = Subnetwork(
            name="src",
            model=models.MontbrioPazoRoxin(),
            nnodes=2,
            scheme=integrators.HeunDeterministic(dt=0.1),
        ).configure()
        s_tgt = Subnetwork(
            name="tgt",
            model=models.MontbrioPazoRoxin(),
            nnodes=2,
            scheme=integrators.HeunDeterministic(dt=0.1),
        ).configure()

        # Case 1: equal-nnz but DIFFERENT CSR coordinates between weights and lengths
        w_eq = sp.csr_matrix(np.array([[0.5, 0.0], [0.0, 0.4]], dtype=np.float64))
        l_eq = sp.csr_matrix(np.array([[0.0, 4.0], [3.0, 2.0]], dtype=np.float64))
        p_eq = InterProjection(
            source=s_src,
            target=s_tgt,
            source_cvar="r",
            target_cvar="r",
            weights=w_eq,
            lengths=l_eq,
            cv=2.0,
            dt=0.1,
        ).configure()
        # Extract harmonized length at (1, 1) (2.0 mm -> round(2.0 / 2.0 / 0.1) = 10) vs (0, 0) (0.0)
        assert np.array_equal(p_eq.weights.indptr, p_eq.lengths.indptr)
        assert np.array_equal(p_eq.weights.indices, p_eq.lengths.indices)
        # Edge (1, 1) must have delay 10 (not 15 from (1, 0) = 3.0)
        row1_start, row1_end = p_eq.weights.indptr[1], p_eq.weights.indptr[2]
        col1_mask = p_eq.weights.indices[row1_start:row1_end] == 1
        assert int(p_eq.idelays[row1_start:row1_end][col1_mask][0]) == 10

        # Case 2: post-init mutations p.lengths, p.cv, p.dt + no double-epsilon
        w_base = sp.csr_matrix(np.array([[0.0, 0.5], [0.25, 0.0]], dtype=np.float64))
        l_init = sp.csr_matrix(np.array([[0.0, 0.4], [0.2, 0.0]], dtype=np.float64))
        p = InterProjection(
            source=s_src,
            target=s_tgt,
            source_cvar=[0],
            target_cvar=[0],
            weights=w_base,
            lengths=l_init,
            cv=1.0,
            dt=0.1,
        ).configure()
        assert int(p.max_delay) == 4
        assert p._horizon == 5

        l_new = sp.csr_matrix(np.array([[0.0, 1.0], [0.6, 0.0]], dtype=np.float64))
        p.lengths = l_new
        p.cv = 2.0
        p.dt = 0.05
        p.configure()
        # 1.0 / (2.0 * 0.05) = 10, 0.6 / (2.0 * 0.05) = 6
        np.testing.assert_array_equal(p.idelays, np.array([0, 10, 6]))
        assert p.max_delay == 10
        assert p._horizon == 11

        # Repeated configure and cv-only mutation must never double-add eps_matrix to lengths[:, 0]
        l_data_before = p.lengths.data.copy()
        p.configure()
        np.testing.assert_array_equal(p.lengths.data, l_data_before)
        p.cv = 4.0
        p.configure()
        np.testing.assert_array_equal(p.lengths.data, l_data_before)
        np.testing.assert_array_equal(p.idelays, np.array([0, 5, 3]))

        # Case 3: post-init classic coupling coercion on cfun + deferred string cvars
        p_def = InterProjection()
        p_def.source_cvar = "V"
        p_def.target_cvar = ["r"]
        p_def.weights = w_base
        p_def.lengths = l_init
        p_def.cv = 2.0
        p_def.dt = 0.1
        p_def.cfun = classic_coupling.Linear(a=np.array([0.42]), b=np.array([0.0]))
        assert isinstance(p_def.cfun, mosaic_coupling.Linear)
        np.testing.assert_allclose(p_def.cfun.a, [0.42])

        p_def.source = s_src
        p_def.target = s_tgt
        p_def.configure()
        np.testing.assert_array_equal(p_def.source_cvar, np.array([1]))
        np.testing.assert_array_equal(p_def.target_cvar, np.array([0]))

        # Also support constructor string cvars before source/target assignment
        p_kw = InterProjection(source_cvar="r", target_cvar="V", weights=w_base)
        p_kw.source = s_src
        p_kw.target = s_tgt
        p_kw.configure()
        np.testing.assert_array_equal(p_kw.source_cvar, np.array([0]))
        np.testing.assert_array_equal(p_kw.target_cvar, np.array([1]))


def test_from_connectivity_default_cvars_respects_model_coupling_slots():
    conn = Connectivity(
        weights=np.array([[0.0, 0.25], [0.15, 0.0]]),
        tract_lengths=np.array([[0.0, 4.0], [4.0, 0.0]]),
        speed=np.array([4.0]),
        region_labels=np.array(["R0", "R1"], dtype="U128"),
        centres=np.zeros((2, 3)),
    )
    conn.configure()
    conn.set_idelays(0.5)

    for model_cls, exp_sc, exp_tc in (
        (models.WilsonCowan, [0], [0]),
        (models.GastSchmidtKnosche_SD, [0, 1], [0, 1]),
    ):
        cfun = classic_coupling.Linear(a=np.array([0.5]), b=np.array([0.0]))
        net = NetworkSet.from_connectivity(
            conn,
            [
                {
                    "name": "sn",
                    "node_indices": [0, 1],
                    "model": model_cls(
                        variables_of_interest=tuple(model_cls.state_variables)
                    ),
                    "scheme": integrators.HeunDeterministic(dt=0.5),
                }
            ],
            intra_coupling=cfun,
        )
        proj = net.subnets[0].projections[0]
        np.testing.assert_array_equal(proj.source_cvar, np.array(exp_sc))
        np.testing.assert_array_equal(proj.target_cvar, np.array(exp_tc))

        init_3d = np.ones((net.subnets[0].model.nvar, 2, 1), dtype=np.float64) * 0.1
        init_3d[1] = 0.3
        init_4d = np.broadcast_to(init_3d, (conn.horizon, net.subnets[0].model.nvar, 2, 1)).copy()
        sim_classic = ClassicSimulator(
            connectivity=conn,
            model=model_cls(variables_of_interest=tuple(model_cls.state_variables)),
            coupling=cfun,
            integrator=integrators.HeunDeterministic(dt=0.5),
            initial_conditions=init_4d,
            monitors=(monitors.Raw(),),
            simulation_length=2.0,
            backend="python",
        ).configure()
        ((_, y_classic),) = sim_classic.run()

        for backend in ("python", "cpp"):
            sim_mosaic = Simulator(
                nets=net,
                simulation_length=2.0,
                monitors=[monitors.Raw()],
                backend=backend,
            ).configure()
            ((_, y_mosaic),) = sim_mosaic.run(initial_conditions=[init_3d.copy()])
            np.testing.assert_allclose(y_mosaic, y_classic, rtol=1e-5, atol=1e-6)

    # Collapsing 2-input coupling on JansenRit must still pass both source cvars into slot 0
    net_jr = NetworkSet.from_connectivity(
        conn,
        [
            {
                "name": "jr",
                "node_indices": [0, 1],
                "model": models.JansenRit(),
                "scheme": integrators.HeunDeterministic(dt=0.5),
            }
        ],
        intra_coupling=classic_coupling.SigmoidalJansenRit(),
    )
    np.testing.assert_array_equal(net_jr.subnets[0].projections[0].source_cvar, np.array([1, 2]))
    np.testing.assert_array_equal(net_jr.subnets[0].projections[0].target_cvar, np.array([0]))

