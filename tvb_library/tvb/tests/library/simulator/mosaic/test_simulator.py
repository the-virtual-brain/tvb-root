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
Tests for the mosaic :class:`~tvb.simulator.mosaic.Simulator` class.

Covers full end-to-end simulation runs, including:

- :class:`~tvb.simulator.monitors.TemporalAverage` monitors operating over the
  whole network;
- per-subnetwork monitors via :class:`~tvb.simulator.mosaic.Recorder`;
- mixed-model networks with :class:`~tvb.simulator.models.JansenRit` and
  :class:`~tvb.simulator.models.ReducedSetFitzHughNagumo` subnetworks;
- the canonical usage example reproduced from the module docstring of
  :mod:`tvb.simulator.mosaic`.

Output shape convention: ``(time_steps, n_vois, n_nodes, n_modes)``.
"""

import sys
import warnings
from unittest import mock

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from tvb.simulator.models import (
    DecoBalancedExcInh,
    JansenRit,
    Linear,
    ReducedSetFitzHughNagumo,
)
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.monitors import (
    AfferentCouplingTemporalAverage,
    Bold,
    GlobalAverage,
    Raw,
    SpatialAverage,
    TemporalAverage,
)
from tvb.simulator.mosaic import (
    Recorder,
    Simulator,
    Subnetwork,
    InterProjection,
    NetworkSet,
)
from .test_base import BaseMosaicTest


def _has_cpp_backend():
    try:
        from tvb.simulator.backend.cpp import CppBackend  # noqa: F401
        return True
    except ImportError:
        return False


def _bounded_setup_ics(cortex, thalamus, seed=42):
    """Finite small initial conditions so FHN/JR trajectories stay non-NaN."""
    rng = np.random.RandomState(seed)
    return [
        rng.uniform(-0.1, 0.1, (cortex.model.nvar, cortex.nnodes, cortex.model.number_of_modes)),
        rng.uniform(-0.1, 0.1, (thalamus.model.nvar, thalamus.nnodes, thalamus.model.number_of_modes)),
    ]


class TestSimulator(BaseMosaicTest):
    """End-to-end tests for :class:`~tvb.simulator.mosaic.Simulator`.

    Exercises the full simulation pipeline: network configuration, time
    stepping, monitor output collection, and output shape validation.
    """

    def test_sim(self):
        """Full simulation run with a global TemporalAverage monitor.

        Runs a 2-subnetwork (cortex + thalamus) simulation for 10 ms.
        Asserts 10 time points are returned and the output array has shape
        ``(10, n_vois=4, n_nodes=76, modes=1)``.
        """
        conn, ix, cortex, thalamus, a, nets = self.setup(nvois=2)
        tavg = TemporalAverage(period=1.0)
        sim = Simulator(
            nets=nets,
            simulation_length=10.0,
            monitors=[tavg],
        )
        sim.configure()
        ((t, y),) = sim.run()
        self.assert_equal(10, len(t))
        expected_vois = 2 if sim.backend in ("cpp", "numpy_ref") else 4
        self.assert_equal((10, expected_vois, 76, 1), y.shape)

    def test_sim_jrmon(self):
        """Simulation with a per-subnetwork Recorder monitor.

        When the monitor is attached directly to a subnetwork (not passed to
        :class:`~tvb.simulator.mosaic.Simulator`), ``sim.run()`` returns an
        empty list and results must be fetched from ``cortex.monitors[0]``.
        Output shape should be ``(10, n_vois, n_cortex_nodes, modes=1)``.
        """
        jrmon = TemporalAverage(period=1.0)
        conn, ix, cortex, thalamus, a, nets = self.setup(jrmon=jrmon)
        sim = Simulator(nets=nets, simulation_length=10.0)
        sim.configure()
        xs = sim.run()
        self.assert_equal(0, len(xs))
        rec: Recorder = cortex.monitors[0]
        nn = cortex.nnodes
        self.assert_equal((10, 4, nn, 1), rec.shape)
        t, y = rec.to_arrays()
        self.assert_equal((10,), t.shape)
        self.assert_equal((10, 4, nn, 1), y.shape)

    def test_module_example(self):
        """Reproduce the canonical usage example from the mosaic simulator documentation.

        Builds a two-subnetwork coupled system (JansenRit + ReducedSetFitzHughNagumo),
        connects them via an :class:`~tvb.simulator.mosaic.InterProjection`, and runs
        for 100 ms.  Confirms 100 time steps are returned and the simulation
        completes without error.
        """
        # Create subnetworks with different models
        # Specify the same number of variables of interest for both models
        jrkwargs = {
            "variables_of_interest": JansenRit.variables_of_interest.default[:2]
        }
        fhnkwargs = {
            "variables_of_interest": ReducedSetFitzHughNagumo.variables_of_interest.default[
                :2
            ]
        }

        cortex = Subnetwork(
            name="cortex",
            model=JansenRit(**jrkwargs),
            scheme=HeunDeterministic(dt=0.1),
            nnodes=76,
        ).configure()  # Configure the model

        thalamus = Subnetwork(
            name="thalamus",
            model=ReducedSetFitzHughNagumo(**fhnkwargs),
            scheme=HeunDeterministic(dt=0.1),
            nnodes=76,
        ).configure()  # Configure the model

        # Prepare projection parameters
        weights_data = np.random.randn(76, 76)
        weights_matrix = csr_matrix(weights_data)

        # Create lengths matrix with the same sparsity pattern as weights
        lengths_data = np.abs(np.random.randn(76, 76))  # Ensure positive lengths
        lengths_data[weights_data == 0] = 0  # Match sparsity
        lengths_matrix = csr_matrix(lengths_data)

        projection_dt = 0.1  # Match scheme dt
        projection_cv = 1.0

        # Define projections between subnetworks
        nets = NetworkSet(
            subnets=[cortex, thalamus],
            projections=[
                InterProjection(
                    source=cortex,
                    target=thalamus,
                    source_cvar=np.r_[0],
                    target_cvar=np.r_[1],
                    weights=weights_matrix,
                    lengths=lengths_matrix,
                    cv=projection_cv,
                    dt=projection_dt,
                )
            ],
        )

        # Simulate the coupled system
        tavg = TemporalAverage(period=1.0)  # Add a monitor
        sim = Simulator(
            nets=nets,
            simulation_length=100,
            monitors=[tavg],  # Include the monitor
        )
        sim.configure()
        ((t, y),) = sim.run()  # Unpack the first (and only) monitor result

        # Verify the simulation ran successfully
        self.assert_equal(100, len(t))
        # The output shape is (time_steps, variables_of_interest, total_nodes, modes)
        # Equal VOI counts concatenate along nodes on compiled backends (2 VOIs),
        # while pure Python stacks block-diagonally (4 VOIs).
        expected_vois = 2 if sim.backend in ("cpp", "numpy_ref") else 4
        self.assert_equal((100, expected_vois, 152, 1), y.shape)

    def test_backend_invalid_raises(self):
        """Simulator rejects unknown backend names with ValueError."""
        _, _, _, _, _, nets = self.setup(nvois=2)
        with pytest.raises(ValueError, match="backend must be one of"):
            Simulator(nets=nets, simulation_length=1.0, backend="invalid")

    def test_cpp_backend_missing_extension_raises_informative_import_error(self):
        """Simulator(backend='cpp') gives an informative ImportError if missing."""
        _, _, _, _, _, nets = self.setup(nvois=2)
        with mock.patch.dict(
            sys.modules, {"tvb.simulator.backend.cpp": None}
        ):
            with pytest.raises(ImportError, match="_cpp"):
                Simulator(nets=nets, simulation_length=1.0, backend="cpp")

    def test_heterogeneous_vois_compiled_matches_python(self):
        """Heterogeneous VOIs (JansenRit 4 + FHN 2) reassemble block-diagonally."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        _, _, cortex_py, thalamus_py, _, nets_py = self.setup()
        ics = _bounded_setup_ics(cortex_py, thalamus_py, seed=42)
        sim_py = Simulator(
            nets=nets_py,
            simulation_length=10.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="python",
        )
        sim_py.configure()
        ((t_py, y_py),) = sim_py.run(initial_conditions=[x.copy() for x in ics])

        _, _, _, _, _, nets_be = self.setup()
        sim_be = Simulator(
            nets=nets_be,
            simulation_length=10.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="cpp",
        )
        sim_be.configure()
        ((t_be, y_be),) = sim_be.run(initial_conditions=[x.copy() for x in ics])

        self.assert_equal((10, 6, 76, 1), y_py.shape)
        self.assert_equal((10, 6, 76, 1), y_be.shape)
        assert np.all(np.isfinite(y_py))
        assert np.all(np.isfinite(y_be))
        np.testing.assert_array_equal(t_be, t_py)
        np.testing.assert_allclose(y_be, y_py, rtol=1e-3, atol=1e-4)

    def test_merged_mode_with_three_mode_fhn_first_subnet(self):
        """Merged mode with 3-mode FHN as subnet 0 emits 1 mode on cpp."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        def _build_merged_nets():
            fhn = Subnetwork(
                name="fhn",
                model=ReducedSetFitzHughNagumo(),
                scheme=HeunDeterministic(dt=0.1),
                nnodes=3,
                node_indices=np.array([0, 2, 4]),
            ).configure()
            jr = Subnetwork(
                name="jr",
                model=JansenRit(
                    variables_of_interest=JansenRit.variables_of_interest.default[:2]
                ),
                scheme=HeunDeterministic(dt=0.1),
                nnodes=2,
                node_indices=np.array([1, 3]),
            ).configure()
            proj = InterProjection(
                source=fhn,
                target=jr,
                source_cvar=np.r_[0],
                target_cvar=np.r_[0],
                weights=csr_matrix(np.array([[0.1, 0.0, 0.2], [0.0, 0.15, 0.0]])),
                lengths=csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 1.5, 0.0]])),
                cv=3.0,
                dt=0.1,
                scale=1e-3,
            )
            return NetworkSet(subnets=[fhn, jr], projections=[proj])

        ic_fhn = np.array(
            [
                [[0.1, 0.2, 0.3], [0.15, 0.25, 0.35], [0.2, 0.3, 0.4]],
                [[-0.1, 0.0, 0.1], [-0.05, 0.05, 0.15], [0.0, 0.1, 0.2]],
                [[0.05, 0.1, 0.15], [0.1, 0.15, 0.2], [0.15, 0.2, 0.25]],
                [[0.0, 0.02, 0.04], [0.01, 0.03, 0.05], [0.02, 0.04, 0.06]],
            ],
            dtype=np.float64,
        )
        ic_jr = np.zeros((6, 2, 1), dtype=np.float64)
        ic_jr[1, :, 0] = [0.05, 0.08]

        # Pure-Python reference via NetworkSet.step + observe(flat=False)
        nets_ref = _build_merged_nets()
        nets_ref.configure()
        x = nets_ref.zero_states(initial_states=[ic_fhn.copy(), ic_jr.copy()])
        nets_ref.init_projection_buffers(x)
        mon = TemporalAverage(period=1.0)
        mon._config_dt(0.1)
        mon.voi = slice(None)
        mon._config_stock(2, 5, 1)
        ref_t, ref_y = [], []
        for step in range(1, 51):
            x = nets_ref.step(step, x)
            obs = nets_ref.observe(x, flat=False)
            merged_ox = np.zeros((2, 5, 1), dtype=np.float64)
            merged_ox[:, nets_ref.subnets[0].node_indices, :] = obs[0]
            merged_ox[:, nets_ref.subnets[1].node_indices, :] = obs[1]
            rec = mon.record(step, merged_ox)
            if rec is not None:
                ref_t.append(rec[0])
                ref_y.append(rec[1])
        t_ref = np.array(ref_t)
        y_ref = np.array(ref_y)

        sim_be = Simulator(
            nets=_build_merged_nets(),
            simulation_length=5.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="cpp",
        )
        sim_be.configure()
        ((t_be, y_be),) = sim_be.run(
            initial_conditions=[ic_fhn.copy(), ic_jr.copy()]
        )
        self.assert_equal((5, 2, 5, 1), y_be.shape)
        np.testing.assert_allclose(t_be, t_ref, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(y_be, y_ref, rtol=1e-3, atol=1e-4)

    def test_sim_jrmon_compiled_backends(self):
        """Per-subnetwork Recorder works on cpp backend and matches python."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        _, _, cortex_py, thalamus_py, _, nets_py = self.setup(
            jrmon=TemporalAverage(period=1.0)
        )
        ics = _bounded_setup_ics(cortex_py, thalamus_py, seed=42)
        sim_py = Simulator(nets=nets_py, simulation_length=10.0, backend="python")
        sim_py.configure()
        xs_py = sim_py.run(initial_conditions=[x.copy() for x in ics])
        self.assert_equal(0, len(xs_py))
        t_py, y_py = cortex_py.monitors[0].to_arrays()

        _, _, cortex_be, _, _, nets_be = self.setup(jrmon=TemporalAverage(period=1.0))
        sim_be = Simulator(nets=nets_be, simulation_length=10.0, backend="cpp")
        sim_be.configure()
        xs_be = sim_be.run(initial_conditions=[x.copy() for x in ics])
        self.assert_equal(0, len(xs_be))

        rec: Recorder = cortex_be.monitors[0]
        nn = cortex_be.nnodes
        self.assert_equal((10, 4, nn, 1), rec.shape)
        t_be, y_be = rec.to_arrays()
        self.assert_equal((10,), t_be.shape)
        self.assert_equal((10, 4, nn, 1), y_be.shape)
        assert np.all(np.isfinite(y_py))
        assert np.all(np.isfinite(y_be))
        np.testing.assert_allclose(t_be, t_py, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(y_be, y_py, rtol=1e-3, atol=1e-4)

    def test_recorder_afferent_coupling_and_global_monitor(self):
        """AfferentCouplingTemporalAverage Recorder works alongside global monitors."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        def _build():
            _, _, cortex, thalamus, _, nets = self.setup()  # heterogeneous 4 + 2 VOIs
            cortex.add_monitor(AfferentCouplingTemporalAverage(period=1.0))
            return cortex, thalamus, nets

        cortex_py, thalamus_py, nets_py = _build()
        ics = _bounded_setup_ics(cortex_py, thalamus_py, seed=7)
        sim_py = Simulator(
            nets=nets_py,
            simulation_length=5.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="python",
        )
        sim_py.configure()
        ((tg_py, yg_py),) = sim_py.run(initial_conditions=[x.copy() for x in ics])
        tc_py, yc_py = cortex_py.monitors[0].to_arrays()

        cortex_be, _, nets_be = _build()
        sim_be = Simulator(
            nets=nets_be,
            simulation_length=5.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="cpp",
        )
        sim_be.configure()
        ((tg_be, yg_be),) = sim_be.run(initial_conditions=[x.copy() for x in ics])
        tc_be, yc_be = cortex_be.monitors[0].to_arrays()

        assert np.all(np.isfinite(yg_py))
        assert np.all(np.isfinite(yg_be))
        assert np.all(np.isfinite(yc_py))
        assert np.all(np.isfinite(yc_be))
        np.testing.assert_array_equal(tg_be, tg_py)
        np.testing.assert_allclose(yg_be, yg_py, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(tc_be, tc_py, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(yc_be, yc_py, rtol=1e-3, atol=1e-4)

    def test_multirate_dt_validation_and_run(self):
        """Multirate dt validates and runs on cpp while python rejects it."""

        def _build_multirate(dt_fast=0.01, dt_slow=0.02):
            fast = Subnetwork(
                name="fast",
                model=MontbrioPazoRoxin(),
                scheme=HeunDeterministic(dt=dt_fast),
                nnodes=2,
            ).configure()
            slow = Subnetwork(
                name="slow",
                model=MontbrioPazoRoxin(),
                scheme=HeunDeterministic(dt=dt_slow),
                nnodes=3,
            ).configure()
            proj = InterProjection(
                source=fast,
                target=slow,
                source_cvar=np.r_[0],
                target_cvar=np.r_[0],
                weights=csr_matrix(np.ones((3, 2)) * 0.1),
                lengths=csr_matrix(np.zeros((3, 2))),
                cv=1.0,
                dt=dt_fast,
                scale=1.0,
            )
            return NetworkSet(subnets=[fast, slow], projections=[proj])

        with pytest.raises(ValueError, match="dt mismatch"):
            Simulator(
                nets=_build_multirate(0.01, 0.02),
                simulation_length=0.2,
                monitors=[Raw()],
                backend="python",
            )

        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        with pytest.raises(ValueError, match="integer multiples"):
            Simulator(
                nets=_build_multirate(0.01, 0.025),
                simulation_length=0.2,
                monitors=[Raw()],
                backend="cpp",
            )

        sim_cpp = Simulator(
            nets=_build_multirate(0.01, 0.02),
            simulation_length=0.2,
            monitors=[Raw()],
            backend="cpp",
        )
        assert sim_cpp._dt0 == pytest.approx(0.01)
        sim_cpp.configure()
        ((t_cpp, y_cpp),) = sim_cpp.run(random_state=11)
        self.assert_equal(20, len(t_cpp))
        self.assert_equal((20, 2, 5, 1), y_cpp.shape)
        assert np.all(np.isfinite(y_cpp))
        np.testing.assert_allclose(t_cpp, np.arange(1, 21) * 0.01, rtol=1e-6, atol=1e-7)
        # Slow subnet (nodes 2..4) integrates every 2 master ticks and holds on odd ticks
        for tt in range(2, 20, 2):
            np.testing.assert_array_equal(y_cpp[tt, :, 2:, :], y_cpp[tt - 1, :, 2:, :])

    @pytest.mark.parametrize("backend", ["python", "cpp"])
    def test_sim_all_backends(self, backend):
        """Merged-mode 2-VOI setup runs on python and cpp with parity."""
        if backend == "cpp" and not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        def _build_merged():
            _, ix, cortex, thalamus, AtlasPart, nets = self.setup(nvois=2)
            cortex.node_indices = np.where(ix == AtlasPart.CORTEX)[0]
            thalamus.node_indices = np.where(ix == AtlasPart.THALAMUS)[0]
            return cortex, thalamus, nets

        cortex_py, thalamus_py, nets_py = _build_merged()
        ics = _bounded_setup_ics(cortex_py, thalamus_py, seed=17)
        sim_py = Simulator(
            nets=nets_py,
            simulation_length=10.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="python",
        )
        sim_py.configure()
        ((t_py, y_py),) = sim_py.run(initial_conditions=[x.copy() for x in ics])
        self.assert_equal(10, len(t_py))
        self.assert_equal((10, 2, 76, 1), y_py.shape)
        assert np.all(np.isfinite(y_py))

        if backend == "python":
            return

        _, _, nets_be = _build_merged()
        sim_be = Simulator(
            nets=nets_be,
            simulation_length=10.0,
            monitors=[TemporalAverage(period=1.0)],
            backend=backend,
        )
        sim_be.configure()
        ((t_be, y_be),) = sim_be.run(initial_conditions=[x.copy() for x in ics])
        self.assert_equal((10, 2, 76, 1), y_be.shape)
        assert np.all(np.isfinite(y_be))
        np.testing.assert_array_equal(t_be, t_py)
        np.testing.assert_allclose(y_be, y_py, rtol=1e-3, atol=1e-4)

    def test_sim_unmerged_nvois2_compiled_parity(self):
        """Unmerged 2-VOI setup concatenates nodes on cpp and matches python."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        _, _, cortex_py, thalamus_py, _, nets_py = self.setup(nvois=2)
        ics = _bounded_setup_ics(cortex_py, thalamus_py, seed=17)
        sim_py = Simulator(
            nets=nets_py,
            simulation_length=10.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="python",
        )
        sim_py.configure()
        ((t_py, y_py),) = sim_py.run(initial_conditions=[x.copy() for x in ics])
        n_ctx = cortex_py.nnodes
        y_py_concat = np.concatenate(
            [y_py[:, :2, :n_ctx, :], y_py[:, 2:4, n_ctx:, :]], axis=2
        )

        _, _, _, _, _, nets_cpp = self.setup(nvois=2)
        sim_cpp = Simulator(
            nets=nets_cpp,
            simulation_length=10.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="cpp",
        )
        sim_cpp.configure()
        ((t_cpp, y_cpp),) = sim_cpp.run(initial_conditions=[x.copy() for x in ics])

        self.assert_equal((10, 2, 76, 1), y_cpp.shape)
        assert np.all(np.isfinite(y_py_concat))
        assert np.all(np.isfinite(y_cpp))
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(y_cpp, y_py_concat, rtol=1e-3, atol=1e-4)

    def test_linear_model_no_syntax_warning_and_cpp_simulator(self):
        """Linear module compiles without SyntaxWarning and runs across backends."""
        from pathlib import Path
        import tvb.simulator.models.linear as linear_mod

        source = Path(linear_mod.__file__).read_text(encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(source, linear_mod.__file__, "exec")

        def _build_linear():
            a = Subnetwork(
                name="a",
                model=Linear(gamma=np.array([-2.0])),
                scheme=HeunDeterministic(dt=0.1),
                nnodes=3,
                node_indices=np.array([0, 1, 2]),
            ).configure()
            b = Subnetwork(
                name="b",
                model=Linear(gamma=np.array([-3.0])),
                scheme=HeunDeterministic(dt=0.1),
                nnodes=2,
                node_indices=np.array([3, 4]),
            ).configure()
            proj = InterProjection(
                source=a,
                target=b,
                source_cvar=np.r_[0],
                target_cvar=np.r_[0],
                weights=csr_matrix(np.array([[0.2, 0.0, 0.1], [0.0, 0.3, 0.0]])),
                lengths=csr_matrix(np.zeros((2, 3))),
                cv=1.0,
                dt=0.1,
                scale=1.0,
            )
            return NetworkSet(subnets=[a, b], projections=[proj])

        ics = [
            np.array([[[0.5], [-0.2], [0.3]]], dtype=np.float64),
            np.array([[[0.1], [-0.4]]], dtype=np.float64),
        ]
        results = {}
        backends = ["python"]
        if _has_cpp_backend():
            backends.append("cpp")
        for backend in backends:
            sim = Simulator(
                nets=_build_linear(),
                simulation_length=2.0,
                monitors=[TemporalAverage(period=0.5)],
                backend=backend,
            )
            sim.configure()
            ((t, y),) = sim.run(initial_conditions=[x.copy() for x in ics])
            assert np.all(np.isfinite(y))
            results[backend] = (t, y)

        t_py, y_py = results["python"]
        for backend in backends[1:]:
            t_be, y_be = results[backend]
            np.testing.assert_array_equal(t_be, t_py)
            np.testing.assert_allclose(y_be, y_py, rtol=1e-4, atol=1e-5)

    def test_cpp_single_pass_with_global_and_subnet_recorders(self, monkeypatch):
        """Simulator(backend='cpp') collects global + Recorder monitors in one call."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        from tvb.simulator.backend.cpp.backend import CppBackend

        def _build():
            _, _, cortex, thalamus, _, nets = self.setup()  # heterogeneous 4 + 2 VOIs
            cortex.add_monitor(AfferentCouplingTemporalAverage(period=1.0))
            cortex.add_monitor(TemporalAverage(period=1.0))
            return cortex, thalamus, nets

        cortex_py, thalamus_py, nets_py = _build()
        ics = _bounded_setup_ics(cortex_py, thalamus_py, seed=13)
        sim_py = Simulator(
            nets=nets_py,
            simulation_length=5.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="python",
        )
        sim_py.configure()
        ((tg_py, yg_py),) = sim_py.run(initial_conditions=[x.copy() for x in ics])
        tc_py, yc_py = cortex_py.monitors[0].to_arrays()
        tt_py, yt_py = cortex_py.monitors[1].to_arrays()

        call_count = 0
        orig_run_network = CppBackend.run_network

        def _spy_run_network(be_self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_run_network(be_self, *args, **kwargs)

        monkeypatch.setattr(CppBackend, "run_network", _spy_run_network)

        cortex_cpp, thalamus_cpp, nets_cpp = _build()
        sim_cpp = Simulator(
            nets=nets_cpp,
            simulation_length=5.0,
            monitors=[TemporalAverage(period=1.0)],
            backend="cpp",
        )
        sim_cpp.configure()
        ((tg_cpp, yg_cpp),) = sim_cpp.run(initial_conditions=[x.copy() for x in ics])
        tc_cpp, yc_cpp = cortex_cpp.monitors[0].to_arrays()
        tt_cpp, yt_cpp = cortex_cpp.monitors[1].to_arrays()

        assert call_count == 1, f"expected 1 run_network call, got {call_count}"
        np.testing.assert_array_equal(tg_cpp, tg_py)
        np.testing.assert_allclose(yg_cpp, yg_py, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(tc_cpp, tc_py, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(yc_cpp, yc_py, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(tt_cpp, tt_py, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(yt_cpp, yt_py, rtol=1e-3, atol=1e-4)

    def test_cpp_single_pass_multirate_subnet_recorders(self, monkeypatch):
        """Multi-dt Simulator(backend='cpp') with global + Recorder monitors runs once."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        from tvb.simulator.backend.cpp.backend import CppBackend

        def _build():
            fast = Subnetwork(
                name="fast",
                model=MontbrioPazoRoxin(),
                scheme=HeunDeterministic(dt=0.05),
                nnodes=2,
            ).configure()
            slow = Subnetwork(
                name="slow",
                model=MontbrioPazoRoxin(),
                scheme=HeunDeterministic(dt=0.1),
                nnodes=3,
            ).configure()
            proj = InterProjection(
                source=fast,
                target=slow,
                source_cvar=np.r_[0],
                target_cvar=np.r_[0],
                weights=csr_matrix(np.full((3, 2), 0.1)),
                lengths=csr_matrix(np.zeros((3, 2))),
                cv=1.0,
                dt=0.05,
                scale=1.0,
            )
            fast.add_monitor(TemporalAverage(period=0.5))
            slow.add_monitor(TemporalAverage(period=0.5))
            slow.add_monitor(AfferentCouplingTemporalAverage(period=0.5))
            nets = NetworkSet(subnets=[fast, slow], projections=[proj])
            return fast, slow, nets

        ics = [
            np.array([[[0.2], [0.4]], [[-1.0], [-0.5]]], dtype=np.float64),
            np.array([[[0.1], [0.3], [0.5]], [[-0.8], [-0.4], [-0.2]]], dtype=np.float64),
        ]

        # Reference: standalone C++ run without recorders for global monitor,
        # and standalone C++ run with recorders only (no global monitor).
        _, _, nets_global_only = _build()
        for sn in nets_global_only.subnets:
            sn.monitors = []
        sim_global_only = Simulator(
            nets=nets_global_only,
            simulation_length=2.0,
            monitors=[TemporalAverage(period=0.5)],
            backend="cpp",
        )
        sim_global_only.configure()
        ((tg_ref, yg_ref),) = sim_global_only.run(
            initial_conditions=[x.copy() for x in ics]
        )

        fast_rec_only, slow_rec_only, nets_rec_only = _build()
        sim_rec_only = Simulator(
            nets=nets_rec_only,
            simulation_length=2.0,
            monitors=[],
            backend="cpp",
        )
        sim_rec_only.configure()
        sim_rec_only.run(initial_conditions=[x.copy() for x in ics])
        ref_recs = [
            fast_rec_only.monitors[0].to_arrays(),
            slow_rec_only.monitors[0].to_arrays(),
            slow_rec_only.monitors[1].to_arrays(),
        ]

        call_count = 0
        orig_run_network = CppBackend.run_network

        def _spy_run_network(be_self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_run_network(be_self, *args, **kwargs)

        monkeypatch.setattr(CppBackend, "run_network", _spy_run_network)

        fast_cpp, slow_cpp, nets_cpp = _build()
        sim_cpp = Simulator(
            nets=nets_cpp,
            simulation_length=2.0,
            monitors=[TemporalAverage(period=0.5)],
            backend="cpp",
        )
        sim_cpp.configure()
        ((tg_cpp, yg_cpp),) = sim_cpp.run(initial_conditions=[x.copy() for x in ics])
        cpp_recs = [
            fast_cpp.monitors[0].to_arrays(),
            slow_cpp.monitors[0].to_arrays(),
            slow_cpp.monitors[1].to_arrays(),
        ]

        assert call_count == 1, f"expected 1 run_network call, got {call_count}"
        np.testing.assert_allclose(tg_cpp, tg_ref, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(yg_cpp, yg_ref, rtol=1e-5, atol=1e-6)
        # Fast subnet (k=1) recorder matches fast nodes of global TemporalAverage
        np.testing.assert_allclose(cpp_recs[0][1], yg_cpp[:, :, :2, :], rtol=1e-5, atol=1e-6)
        for (t_cpp, d_cpp), (t_ref, d_ref) in zip(cpp_recs, ref_recs):
            assert np.all(np.isfinite(d_cpp))
            np.testing.assert_allclose(t_cpp, t_ref, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(d_cpp, d_ref, rtol=1e-5, atol=1e-6)

    def test_cpp_simulator_monitors_and_deco_balanced_parity(self):
        """DecoBalancedExcInh monitor value parity, with native midpoint timing."""
        if not _has_cpp_backend():
            pytest.skip("_cpp extension is not available")

        def _build():
            a = Subnetwork(
                name="a",
                model=DecoBalancedExcInh(),
                scheme=HeunDeterministic(dt=0.1),
                nnodes=2,
                node_indices=np.array([0, 1]),
            ).configure()
            b = Subnetwork(
                name="b",
                model=DecoBalancedExcInh(),
                scheme=HeunDeterministic(dt=0.1),
                nnodes=2,
                node_indices=np.array([2, 3]),
            ).configure()
            proj = InterProjection(
                source=a,
                target=b,
                source_cvar=np.r_[0],
                target_cvar=np.r_[0],
                weights=csr_matrix(np.array([[0.2, 0.1], [0.1, 0.2]])),
                lengths=csr_matrix(np.zeros((2, 2))),
                cv=1.0,
                dt=0.1,
                scale=1.0,
            )
            return NetworkSet(subnets=[a, b], projections=[proj])

        ics = [
            np.array([[[0.15], [0.20]], [[0.05], [0.08]]], dtype=np.float64),
            np.array([[[0.12], [0.18]], [[0.04], [0.07]]], dtype=np.float64),
        ]

        sa_weights = np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])

        def _make_py_monitors():
            return [TemporalAverage(period=1.0), Bold(period=1.0)]

        py_sim = Simulator(
            nets=_build(),
            simulation_length=6.0,
            monitors=_make_py_monitors(),
            backend="python",
        )
        py_sim.configure()
        py_out = py_sim.run(initial_conditions=[x.copy() for x in ics])

        def _make_all_monitors():
            sa = SpatialAverage(period=1.0, spatial_mask=np.array([0, 0, 1, 1]))
            sa.spatial_mean = sa_weights.copy()
            return [
                TemporalAverage(period=1.0),
                GlobalAverage(period=1.0),
                sa,
                Bold(period=1.0),
            ]

        sim = Simulator(
            nets=_build(),
            simulation_length=6.0,
            monitors=_make_all_monitors(),
            backend="cpp",
        )
        sim.configure()
        cpp_out = sim.run(initial_conditions=[x.copy() for x in ics])
        assert len(cpp_out) == 4

        # TemporalAverage (idx 0) and Bold (idx 3) match Python directly
        for idx, (t_py, y_py) in zip((0, 3), py_out):
            t_be, y_be = cpp_out[idx]
            assert np.all(np.isfinite(y_be))
            np.testing.assert_allclose(t_be, t_py, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(y_be, y_py, rtol=1e-3, atol=1e-4)

        # GlobalAverage (idx 1) and SpatialAverage (idx 2) are exact linear
        # reductions of the Python TemporalAverage trajectory, stamped at midpoints.
        _, y_py_tavg = py_out[0]
        expected_times = 0.5 + np.arange(6)
        t_ga, y_ga = cpp_out[1]
        assert np.all(np.isfinite(y_ga))
        np.testing.assert_allclose(t_ga, expected_times, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            y_ga, y_py_tavg.mean(axis=2, keepdims=True), rtol=1e-3, atol=1e-4
        )
        t_sa, y_sa = cpp_out[2]
        assert np.all(np.isfinite(y_sa))
        np.testing.assert_allclose(t_sa, expected_times, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            y_sa, np.einsum("an,tvnm->tvam", sa_weights, y_py_tavg), rtol=1e-3, atol=1e-4
        )

    def test_mosaic_simulator_alias(self):
        """MosaicSimulator is exported as an alias for Simulator."""
        from tvb.simulator.mosaic import MosaicSimulator, Simulator

        assert MosaicSimulator is Simulator

    def test_auto_backend_custom_model_fallback_and_projection_reset_horizon(self):
        from tvb.basic.neotraits.api import NArray
        from tvb.simulator import integrators, monitors
        from tvb.simulator.models import Model
        from tvb.simulator.mosaic import BaseProjection, MosaicSimulator, coupling as mosaic_coupling
        import scipy.sparse as sp

        class CustomDummyModel(Model):
            state_variable_range = {"V": np.array([-1.0, 1.0])}
            variables_of_interest = ("V",)
            state_variables = ("V",)
            _nvar = 1
            cvar = np.array([0], dtype=np.int32)
            a = NArray(default=np.array([0.1]))

            def dfun(self, state_variables, coupling, local_coupling=0.0):
                return -self.a * state_variables + coupling

        m = CustomDummyModel()
        m.configure()
        sn = Subnetwork(name="custom", model=m, scheme=integrators.EulerDeterministic(dt=0.5), nnodes=2).configure()
        ns = NetworkSet(subnets=[sn]).configure()
        sim_auto = MosaicSimulator(nets=ns, monitors=[monitors.Raw()], simulation_length=2.0, backend="auto")
        assert sim_auto.backend == "python"
        expected_exc = ValueError if _has_cpp_backend() else ImportError
        with pytest.raises(expected_exc, match="philox"):
            MosaicSimulator(
                nets=ns, monitors=[monitors.Raw()], simulation_length=2.0, backend="auto", rng_mode="philox"
            )

        # BaseProjection.reset validation + buffer resize
        w = sp.csr_matrix([[0.0, 0.5], [0.5, 0.0]])
        l = sp.csr_matrix([[0.0, 4.0], [4.0, 0.0]])
        bp = BaseProjection(
            weights=w,
            lengths=l,
            cv=2.0,
            dt=0.5,
            cfun=mosaic_coupling.Linear(),
            source_cvar=np.r_[0],
            target_cvar=np.r_[0],
        )
        bp.configure_buffer(1, 2, 1)
        old_h = bp._horizon
        bp.reset(cv=0.5)
        assert bp._horizon > old_h
        assert bp._history_buffer.shape[-1] == bp._horizon
        with pytest.raises(ValueError, match="finite and > 0"):
            bp.reset(cv=0.0)
        z_bp = BaseProjection(
            weights=w,
            lengths=l,
            cv=2.0,
            dt=0.5,
            cfun=mosaic_coupling.Linear(),
            source_cvar=np.r_[0],
            target_cvar=np.r_[0],
        )
        z_bp.lengths = sp.csr_matrix((np.zeros(w.nnz), w.indices, w.indptr), shape=w.shape)
        z_bp.cv = None
        z_bp.reset()
        assert z_bp.max_delay == 0

    def test_mosaic_and_sweep_adapter_review_regressions(self):
        from tvb.datatypes import connectivity, equations
        from tvb.simulator import coupling as sim_coupling, integrators, models as sim_models, monitors, simulator as classic_sim
        from tvb.simulator.mosaic import BaseProjection, MosaicSimulator, coupling as mosaic_coupling
        import scipy.sparse as sp

        # 1. Unconfigured MosaicSimulator.run() auto-configures cleanly & local recorder honors VOIs
        m_g2d = sim_models.Generic2dOscillator(variables_of_interest=("V", "W"))
        m_g2d.configure()
        sn = Subnetwork(
            name="g2d",
            model=m_g2d,
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=2,
        ).configure()
        sn.add_monitor(monitors.TemporalAverage(period=1.0, variables_of_interest=np.array([1])))
        nets = NetworkSet(subnets=[sn]).configure()
        assert sn.monitors[0].monitor.voi.tolist() == [1]

        sn.monitors[0].configure(simulation_length=2.0)
        msim_py = MosaicSimulator(nets=nets, monitors=[], simulation_length=2.0, backend="python")
        out_py = msim_py.run()
        assert out_py == []
        _, rec_samples = sn.monitors[0].to_arrays()
        assert rec_samples.shape[1] == 1  # single local VOI [1] preserved

        if _has_cpp_backend():
            from tvb.simulator.backend.cpp import _cpp, notebook as nb
            from tvb.simulator.backend.cpp.ir_adapters import (
                lower_mosaic_network,
                lower_sweep_overrides,
            )

            # 2. nb.sweep(msim, ...) preserves msim.monitors & default_width works on classic Simulator
            msim_gl = MosaicSimulator(
                nets=NetworkSet(subnets=[
                    Subnetwork(name="g2d", model=m_g2d, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
                ]).configure(),
                monitors=[monitors.TemporalAverage(period=1.0)],
                simulation_length=2.0,
                backend="python",
            )
            sw_pres = nb.sweep(msim_gl, width=1, workers=1, **{"g2d.a": [-2.0, -1.5]})
            assert sw_pres.tavg["g2d"].shape[1] == 2
            conn_cl = connectivity.Connectivity(
                weights=np.zeros((2, 2)),
                tract_lengths=np.zeros((2, 2)),
                region_labels=np.array(["r0", "r1"]),
                centres=np.zeros((2, 3)),
                speed=np.array([np.inf]),
            )
            conn_cl.configure()
            sim_cl = classic_sim.Simulator(
                model=sim_models.Generic2dOscillator(),
                connectivity=conn_cl,
                coupling=sim_coupling.Linear(),
                integrator=integrators.HeunDeterministic(dt=0.5),
                monitors=(monitors.Raw(),),
                simulation_length=2.0,
            ).configure()
            assert nb.default_width(sim_cl) >= 1

            # 3. Whole-subnet + per-node override ordering & typo Unknown parameter vs Structural
            nets_ov = NetworkSet(subnets=[
                Subnetwork(name="g2d", model=m_g2d, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=3).configure()
            ]).configure()
            ns_ov, _ = lower_mosaic_network(nets_ov, nstep=4)
            cn_ov = _cpp.ir.compile_network(ns_ov)
            ovs = lower_sweep_overrides(
                nets_ov, ns_ov, cn_ov, {"g2d.a[1]": [0.5, 0.7], "g2d.a": [-2.0, -1.5]}
            )
            assert [ov.node_idx for ov in ovs] == [-1, 1]
            with pytest.raises(ValueError, match="Unknown parameter"):
                lower_sweep_overrides(nets_ov, ns_ov, cn_ov, {"g2d.nonexistent_param": [0.1, 0.2]})

        # 4. BaseProjection.reset() zeroes buffer when horizon stays equal
        w = sp.csr_matrix([[0.0, 0.5], [0.5, 0.0]])
        l = sp.csr_matrix([[0.0, 2.0], [2.0, 0.0]])
        bp = BaseProjection(
            weights=w,
            lengths=l,
            cv=2.0,
            dt=0.5,
            cfun=mosaic_coupling.Linear(),
            source_cvar=np.r_[0],
            target_cvar=np.r_[0],
        )
        bp.configure_buffer(1, 2, 1)
        bp._history_buffer.fill(3.25)
        bp.reset(cv=2.0)
        assert np.all(bp._history_buffer == 0.0)

        # 5. Subnetwork mixed monitor/recorder ordering, cross-subnetwork Stim guard,
        # scalar coupling coercion, and Python Projection/EEG monitor support.
        from tvb.datatypes.sensors import SensorsEEG
        from tvb.datatypes import equations, patterns
        from tvb.simulator.mosaic.recorder import Recorder

        r0 = Recorder(monitor=monitors.Raw())
        m1 = monitors.TemporalAverage(period=1.0)
        r2 = Recorder(monitor=monitors.Raw())
        sn_ord = Subnetwork(
            name="ord",
            model=sim_models.Generic2dOscillator(),
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=2,
            monitors=[r0, m1, r2],
        )
        assert sn_ord.monitors[0] is r0 and sn_ord.monitors[2] is r2
        assert isinstance(sn_ord.monitors[1].monitor, monitors.TemporalAverage)

        sn_other = Subnetwork(
            name="other",
            model=sim_models.Generic2dOscillator(),
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=2,
        )
        c_st = connectivity.Connectivity(
            weights=np.zeros((2, 2)), tract_lengths=np.zeros((2, 2)),
            region_labels=np.array(["a", "b"]), centres=np.zeros((2, 3)),
        )
        c_st.configure()
        st = sn_ord.add_stimulus(
            stimulus=patterns.StimuliRegion(
                temporal=equations.PulseTrain(parameters=dict(onset=1.0, T=2.0, tau=1.0, amp=0.1)),
                connectivity=c_st, weight=np.array([1.0, 0.0]),
            ),
            stimulus_cvar="V",
        )
        with pytest.raises(ValueError, match="already targets"):
            sn_other.add_stimulus(st)

        assert float(mosaic_coupling.Kuramoto(a=0.5).a[0]) == 0.5
        assert float(mosaic_coupling.Difference(a=0.2).a[0]) == 0.2
        assert float(mosaic_coupling.SigmoidalJansenRit(midpoint=6.5).midpoint[0]) == 6.5
        assert float(mosaic_coupling.PreSigmoidal(H=0.3, dynamic=False).H[0]) == 0.3

        eeg = monitors.EEG(
            period=1.0, obsnoise=None,
            sensors=SensorsEEG(labels=np.array(["E0", "E1"]), locations=np.zeros((2, 3))),
        )
        eeg.gain = np.array([[1.0, -0.5], [0.2, 0.8]])
        eeg.reference = "average"
        msim_eeg = MosaicSimulator(
            nets=NetworkSet(subnets=[sn_other], projections=[]),
            monitors=[eeg], simulation_length=2.0, backend="python",
        )
        out_eeg = msim_eeg.run(initial_conditions=[np.full((2, 2, 1), 0.1)])
        assert out_eeg[0][1].shape == (2, 1, 2, 1)

    def test_multimode_global_monitors_match_cpp(self):
        """NetworkSet.observe(flat=True) collapses modes to size 1 and matches C++."""
        from tvb.simulator import integrators, models as sim_models, monitors

        def _run(mon_cls, backend):
            m = sim_models.ReducedSetFitzHughNagumo()
            sn = Subnetwork(
                name="s0",
                model=m,
                scheme=integrators.EulerDeterministic(dt=0.1),
                nnodes=2,
            )
            net = NetworkSet(subnets=[sn], projections=[])
            sim = Simulator(
                nets=net,
                monitors=[mon_cls(period=0.2)],
                simulation_length=0.4,
                backend=backend,
            )
            sim.configure()
            ic = np.full((m.nvar, 2, m.number_of_modes), 0.1, dtype=np.float64)
            return sim.run(initial_conditions=[ic])[0]

        for mon_cls in (monitors.Raw, monitors.TemporalAverage):
            t_py, y_py = _run(mon_cls, "python")
            assert y_py.shape[-1] == 1
            if _has_cpp_backend():
                t_cpp, y_cpp = _run(mon_cls, "cpp")
                np.testing.assert_allclose(t_py, t_cpp, atol=1e-6)
                assert y_py.shape == y_cpp.shape
                np.testing.assert_allclose(y_py, y_cpp, rtol=1e-5, atol=1e-5)


def test_mosaic_simulator_spatial_average_from_mask_and_local_monitor():
    """mosaic.Simulator and Subnetwork.add_monitor must populate SpatialAverage.spatial_mean from mask/mapping."""
    from tvb.simulator import integrators, models as sim_models, monitors

    ic = np.array([[[1.0], [3.0], [10.0], [20.0]]], dtype=np.float64)
    mask = np.array([0, 0, 1, 1])
    expected_weights = np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])

    # 1. Global SpatialAverage with spatial_mask across auto / python / cpp / numpy_ref
    for backend in ("auto", "python", "cpp", "numpy_ref"):
        sn = Subnetwork(
            name="ctx",
            model=sim_models.Linear(gamma=np.array([0.0])),
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=4,
        )
        nets = NetworkSet(subnets=[sn], projections=[])
        sa = monitors.SpatialAverage(period=1.0, spatial_mask=mask.copy())
        sim = Simulator(nets=nets, monitors=[sa], simulation_length=2.0, backend=backend)
        [(t_out, y_out)] = sim.run(initial_conditions=[ic.copy()])
        assert y_out.shape == (2, 1, 2, 1), f"{backend} bad shape {y_out.shape}"
        np.testing.assert_allclose(sa.spatial_mean, expected_weights, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y_out[:, 0, :, 0], [[2.0, 15.0], [2.0, 15.0]], rtol=1e-5, atol=1e-5)

    # 2. Single-subnet surface_region_mapping fallback when spatial_mask is omitted
    sn_rm = Subnetwork(
        name="ctx",
        model=sim_models.Linear(gamma=np.array([0.0])),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=4,
        surface_region_mapping=mask.copy(),
        n_rois=2,
    )
    sa_rm = monitors.SpatialAverage(period=1.0)
    sim_rm = Simulator(nets=NetworkSet(subnets=[sn_rm], projections=[]), monitors=[sa_rm], simulation_length=2.0, backend="python")
    [(_, y_rm)] = sim_rm.run(initial_conditions=[ic.copy()])
    assert y_rm.shape == (2, 1, 2, 1)
    np.testing.assert_allclose(y_rm[:, 0, :, 0], [[2.0, 15.0], [2.0, 15.0]], rtol=1e-12, atol=1e-12)

    # 3. Local Subnetwork.add_monitor(SpatialAverage(spatial_mask=...)) on python & cpp
    for backend in ("python", "cpp"):
        sn_loc = Subnetwork(
            name="ctx",
            model=sim_models.Linear(gamma=np.array([0.0])),
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=4,
        )
        sa_loc = monitors.SpatialAverage(period=1.0, spatial_mask=mask.copy())
        sn_loc.add_monitor(sa_loc)
        sim_loc = Simulator(
            nets=NetworkSet(subnets=[sn_loc], projections=[]),
            monitors=[],
            simulation_length=2.0,
            backend=backend,
        )
        sim_loc.run(initial_conditions=[ic.copy()])
        _, y_loc = sn_loc.recorded[0]
        assert y_loc.shape == (2, 1, 2, 1)
        np.testing.assert_allclose(sa_loc.spatial_mean, expected_weights, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y_loc[:, 0, :, 0], [[2.0, 15.0], [2.0, 15.0]], rtol=1e-5, atol=1e-5)

    # 4. Local Subnetwork.add_monitor(SpatialAverage()) falls back to surface_region_mapping
    sn_loc_rm = Subnetwork(
        name="ctx",
        model=sim_models.Linear(gamma=np.array([0.0])),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=4,
        surface_region_mapping=mask.copy(),
        n_rois=2,
    )
    sa_loc_rm = monitors.SpatialAverage(period=1.0)
    sn_loc_rm.add_monitor(sa_loc_rm)
    np.testing.assert_allclose(sa_loc_rm.spatial_mean, expected_weights, rtol=1e-12, atol=1e-12)


def test_mosaic_simulator_python_rerun_resets_recorders_and_monitors():
    """Repeated Simulator.run() on backend='python' must reset local Recorders and monitor accumulators."""
    from tvb.simulator import integrators, models as sim_models, monitors

    # 1. Local Recorder re-run parity across python and cpp
    for backend in ("python", "cpp"):
        if backend == "cpp" and not _has_cpp_backend():
            continue
        sn = Subnetwork(
            name="s0",
            model=sim_models.Linear(gamma=np.array([-1.0])),
            scheme=integrators.HeunDeterministic(dt=0.5),
            nnodes=2,
        )
        sn.add_monitor(monitors.TemporalAverage(period=1.0))
        sim = Simulator(
            nets=NetworkSet(subnets=[sn], projections=[]),
            simulation_length=2.0,
            backend=backend,
        )
        ic1 = [np.array([[[1.0], [2.0]]], dtype=np.float64)]
        ic2 = [np.array([[[3.0], [4.0]]], dtype=np.float64)]
        sim.run(initial_conditions=ic1)
        t1, y1 = sn.recorded[0]
        t1, y1 = t1.copy(), y1.copy()
        sim.run(initial_conditions=ic2)
        t2, y2 = sn.recorded[0]
        assert y1.shape == (2, 1, 2, 1) and y2.shape == (2, 1, 2, 1)
        np.testing.assert_allclose(t2, t1, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(y2[:, 0, 0, 0], 3.0 * y1[:, 0, 0, 0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y2[:, 0, 1, 0], 2.0 * y1[:, 0, 1, 0], rtol=1e-5, atol=1e-5)

    # 2. Global Bold re-run must not leak run-1 _stock/_interim_stock into run-2
    sn_bold = Subnetwork(
        name="s0",
        model=sim_models.Linear(gamma=np.array([0.0])),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )
    sim_bold = Simulator(
        nets=NetworkSet(subnets=[sn_bold], projections=[]),
        monitors=[monitors.Bold(period=1000.0, hrf_length=5000.0)],
        simulation_length=3000.0,
        backend="python",
    )
    sim_bold.run(initial_conditions=[np.array([[[100.0], [100.0]]], dtype=np.float64)])
    [(t_b2, y_b2)] = sim_bold.run(
        initial_conditions=[np.array([[[0.0], [0.0]]], dtype=np.float64)]
    )
    assert t_b2.shape == (3,)
    np.testing.assert_allclose(y_b2, -0.112, rtol=1e-12, atol=1e-12)

    # 3. Mid-period TemporalAverage and Projection accumulators must reset across re-runs
    sn_ta = Subnetwork(
        name="s0",
        model=sim_models.Linear(gamma=np.array([0.0])),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )
    proj_mon = monitors.Projection(period=1.0, obsnoise=None)
    proj_mon.gain = np.array([[1.0, 1.0]], dtype=np.float64)
    sim_mid = Simulator(
        nets=NetworkSet(subnets=[sn_ta], projections=[]),
        monitors=[monitors.TemporalAverage(period=1.0), proj_mon],
        simulation_length=1.5,  # 3 steps: ends mid-period after step 2 emits
        backend="python",
    )
    sim_mid.run(initial_conditions=[np.array([[[50.0], [50.0]]], dtype=np.float64)])
    [(_, y_ta2), (_, y_pr2)] = sim_mid.run(
        initial_conditions=[np.array([[[0.0], [0.0]]], dtype=np.float64)]
    )
    np.testing.assert_allclose(y_ta2, 0.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(y_pr2, 0.0, rtol=0.0, atol=1e-12)

