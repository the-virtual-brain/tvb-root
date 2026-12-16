# -*- coding: utf-8 -*-
"""
Tests for UX improvement features (TDD — written before implementation).

Three feature areas tested here:
1.  constant_stim / pulse_stim / sinusoid_stim convenience factories
2.  StimuliRegion.from_weights() class method
3.  Simulator(backend="cpp") parameter

Each test class starts with a comment identifying the proposal it covers
and will FAIL until the corresponding production code is implemented.
"""

import unittest

import numpy as np

from tvb.datatypes import equations as eqs
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator.mosaic import NetworkSet, Subnetwork, Stim
from tvb.simulator.mosaic.simulator import Simulator
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.monitors import TemporalAverage


def _has_cpp_backend():
    try:
        from tvb.simulator.backend.cpp import CppBackend  # noqa: F401
        return True
    except ImportError:
        return False

DT = 0.1


def _make_subnet(name="ctx", n=4):
    model = MontbrioPazoRoxin()
    model.configure()
    scheme = HeunDeterministic(dt=DT)
    sn = Subnetwork(name=name, model=model, scheme=scheme, nnodes=n)
    sn.configure()
    return sn


# ======================================================================
# Proposal 1: constant_stim / pulse_stim / sinusoid_stim factories
# ======================================================================


class TestConstantStimFactory(unittest.TestCase):
    """Tests for stimulus_utils.constant_stim()."""

    def _import(self):
        from tvb.simulator.mosaic.stimulus_utils import constant_stim
        return constant_stim

    def test_returns_stim_object(self):
        constant_stim = self._import()
        sn = _make_subnet(n=5)
        stim = constant_stim(sn, amplitude=0.05, simulation_length=10.0)
        self.assertIsInstance(stim, Stim)

    def test_targets_correct_subnet(self):
        constant_stim = self._import()
        sn = _make_subnet(n=5)
        stim = constant_stim(sn, amplitude=0.05, simulation_length=10.0)
        self.assertIs(stim.target, sn)

    def test_default_targets_cvar_zero(self):
        constant_stim = self._import()
        sn = _make_subnet(n=5)
        stim = constant_stim(sn, amplitude=0.05, simulation_length=10.0)
        np.testing.assert_array_equal(stim.target_cvar, [0])

    def test_custom_target_cvar(self):
        constant_stim = self._import()
        sn = _make_subnet(n=5)
        stim = constant_stim(sn, amplitude=0.05, target_cvar=1,
                             simulation_length=10.0)
        np.testing.assert_array_equal(stim.target_cvar, [1])

    def test_default_targets_single_node(self):
        """By default, only node 0 is stimulated."""
        constant_stim = self._import()
        sn = _make_subnet(n=5)
        stim = constant_stim(sn, amplitude=0.05, simulation_length=10.0)
        # The stimulus weight vector should be [1, 0, 0, 0, 0]
        w = stim.stimulus.weight
        self.assertEqual(w[0], 1.0)
        np.testing.assert_array_equal(w[1:], 0.0)

    def test_target_node_none_stimulates_all(self):
        """target_node=None → all nodes get uniform weight."""
        constant_stim = self._import()
        sn = _make_subnet(n=5)
        stim = constant_stim(sn, amplitude=0.05, target_node=None,
                             simulation_length=10.0)
        w = stim.stimulus.weight
        np.testing.assert_array_equal(w, np.ones(5))

    def test_is_configured_when_simulation_length_given(self):
        """If simulation_length is provided, stim should be pre-configured."""
        constant_stim = self._import()
        sn = _make_subnet(n=4)
        stim = constant_stim(sn, amplitude=0.1, simulation_length=10.0)
        # A configured stim has a time array
        self.assertTrue(hasattr(stim, 'time'))
        self.assertIsNotNone(stim.time)

    def test_constant_amplitude_value(self):
        """The stimulus should produce the specified constant amplitude."""
        constant_stim = self._import()
        sn = _make_subnet(n=4)
        amp = 0.123
        stim = constant_stim(sn, amplitude=amp, simulation_length=10.0)
        # Evaluate the temporal equation at a mid-point
        t = np.linspace(0, 10.0, 100)
        temporal = stim.stimulus.temporal
        values = temporal.evaluate(t)
        # Linear(a=0, b=amp) → constant = amp
        np.testing.assert_allclose(values, amp, rtol=1e-10)


class TestPulseStimFactory(unittest.TestCase):
    """Tests for stimulus_utils.pulse_stim()."""

    def _import(self):
        from tvb.simulator.mosaic.stimulus_utils import pulse_stim
        return pulse_stim

    def test_returns_stim_object(self):
        pulse_stim = self._import()
        sn = _make_subnet(n=4)
        stim = pulse_stim(sn, amplitude=0.1, onset=1.0, period=5.0,
                          pulse_width=0.5, simulation_length=20.0)
        self.assertIsInstance(stim, Stim)

    def test_uses_pulsetrain_equation(self):
        pulse_stim = self._import()
        sn = _make_subnet(n=4)
        stim = pulse_stim(sn, amplitude=0.1, onset=1.0, period=5.0,
                          pulse_width=0.5, simulation_length=20.0)
        self.assertIsInstance(stim.stimulus.temporal, eqs.PulseTrain)

    def test_pulsetrain_parameters_set(self):
        pulse_stim = self._import()
        sn = _make_subnet(n=4)
        stim = pulse_stim(sn, amplitude=0.1, onset=1.0, period=5.0,
                          pulse_width=0.5, simulation_length=20.0)
        params = stim.stimulus.temporal.parameters
        self.assertAlmostEqual(params["T"], 5.0)
        self.assertAlmostEqual(params["tau"], 0.5)
        self.assertAlmostEqual(params["onset"], 1.0)

    def test_custom_target_cvar(self):
        pulse_stim = self._import()
        sn = _make_subnet(n=4)
        stim = pulse_stim(sn, amplitude=0.1, onset=1.0, period=5.0,
                          pulse_width=0.5, target_cvar=1,
                          simulation_length=20.0)
        np.testing.assert_array_equal(stim.target_cvar, [1])


class TestSinusoidStimFactory(unittest.TestCase):
    """Tests for stimulus_utils.sinusoid_stim()."""

    def _import(self):
        from tvb.simulator.mosaic.stimulus_utils import sinusoid_stim
        return sinusoid_stim

    def test_returns_stim_object(self):
        sinusoid_stim = self._import()
        sn = _make_subnet(n=4)
        stim = sinusoid_stim(sn, amplitude=0.05, frequency=0.1,
                             simulation_length=10.0)
        self.assertIsInstance(stim, Stim)

    def test_uses_sinusoid_equation(self):
        sinusoid_stim = self._import()
        sn = _make_subnet(n=4)
        stim = sinusoid_stim(sn, amplitude=0.05, frequency=0.1,
                             simulation_length=10.0)
        self.assertIsInstance(stim.stimulus.temporal, eqs.Sinusoid)

    def test_sinusoid_parameters_set(self):
        sinusoid_stim = self._import()
        sn = _make_subnet(n=4)
        stim = sinusoid_stim(sn, amplitude=0.05, frequency=0.1,
                             simulation_length=10.0)
        params = stim.stimulus.temporal.parameters
        self.assertAlmostEqual(params["amp"], 0.05)
        self.assertAlmostEqual(params["frequency"], 0.1)

    def test_custom_target_node(self):
        sinusoid_stim = self._import()
        sn = _make_subnet(n=4)
        stim = sinusoid_stim(sn, amplitude=0.05, frequency=0.1,
                             target_node=2, simulation_length=10.0)
        w = stim.stimulus.weight
        self.assertEqual(w[2], 1.0)
        np.testing.assert_array_equal(np.delete(w, 2), 0.0)


# ======================================================================
# Proposal 2: Simulator(backend="cpp")
# ======================================================================


class TestSimulatorBackend(unittest.TestCase):
    """Tests for Simulator backend parameter."""

    def test_default_backend_is_auto(self):
        sn = _make_subnet(n=4)
        ns = NetworkSet(subnets=[sn], projections=[])
        sim = Simulator(nets=ns, simulation_length=1.0)
        from tvb.simulator.backend import has_cpp

        self.assertEqual(sim.backend, "cpp" if has_cpp() else "python")

    @unittest.skipUnless(_has_cpp_backend(), "C++ backend not available")
    def test_backend_cpp_accepted(self):
        sn = _make_subnet(n=4)
        ns = NetworkSet(subnets=[sn], projections=[])
        sim = Simulator(nets=ns, simulation_length=1.0, backend="cpp")
        self.assertEqual(sim.backend, "cpp")

    def test_backend_invalid_raises(self):
        sn = _make_subnet(n=4)
        ns = NetworkSet(subnets=[sn], projections=[])
        for bad in ("julia", "numba"):
            with self.assertRaises((ValueError, AssertionError)):
                Simulator(nets=ns, simulation_length=1.0, backend=bad)

    def test_python_backend_runs_python_loop(self):
        """backend='python' should use NetworkSet.step internally."""
        sn = _make_subnet(n=4)
        ns = NetworkSet(subnets=[sn], projections=[])
        sim = Simulator(nets=ns, simulation_length=1.0, backend="python")
        sim.configure()
        result = sim.run(random_state=42)
        # With no monitors, returns empty list
        self.assertEqual(result, [])

    @unittest.skipUnless(_has_cpp_backend(), "C++ backend not available")
    def test_cpp_backend_produces_output(self):
        """backend='cpp' should delegate to CppBackend."""
        sn = _make_subnet(n=4)
        ns = NetworkSet(subnets=[sn], projections=[])
        tavg = TemporalAverage(period=1.0)
        sim = Simulator(nets=ns, simulation_length=10.0, monitors=[tavg],
                        backend="cpp")
        sim.configure()
        result = sim.run(random_state=42)
        # Should return list of (times, data) tuples
        self.assertEqual(len(result), 1)
        t, y = result[0]
        self.assertEqual(len(t), 10)  # 10 steps / period=1.0
        self.assertEqual(y.shape[0], 10)

    @unittest.skipUnless(_has_cpp_backend(), "C++ backend not available")
    def test_cpp_and_python_agree(self):
        """Python and C++ backends produce numerically similar results."""
        ns_py = NetworkSet(subnets=[_make_subnet(n=4)], projections=[])
        ns_cpp = NetworkSet(subnets=[_make_subnet(n=4)], projections=[])

        tavg_py = TemporalAverage(period=1.0)
        tavg_cpp = TemporalAverage(period=1.0)

        sim_py = Simulator(nets=ns_py, simulation_length=5.0,
                           monitors=[tavg_py], backend="python")
        sim_cpp = Simulator(nets=ns_cpp, simulation_length=5.0,
                            monitors=[tavg_cpp], backend="cpp")
        sim_py.configure()
        sim_cpp.configure()

        (_, y_py), = sim_py.run(random_state=42)
        (_, y_cpp), = sim_cpp.run(random_state=42)

        np.testing.assert_allclose(y_cpp, y_py, rtol=1e-3, atol=1e-4)

    @unittest.skipUnless(_has_cpp_backend(), "C++ backend not available")
    def test_cpp_with_stimulus(self):
        """backend='cpp' should work with stimuli attached."""
        from tvb.datatypes.connectivity import Connectivity
        sn = _make_subnet(n=4)
        # Build a minimal stimulus
        conn = Connectivity(
            centres=np.zeros((4, 3)), weights=np.zeros((4, 4)),
            tract_lengths=np.zeros((4, 4)),
            region_labels=np.array([str(i) for i in range(4)]),
            speed=np.array([1.0]),
        )
        conn.configure()
        temporal = eqs.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 0.05
        weight = np.zeros(4); weight[0] = 1.0
        stim_pattern = StimuliRegion(
            temporal=temporal, connectivity=conn, weight=weight,
        )
        stim = Stim(target=sn, stimulus=stim_pattern,
                    target_cvar=np.array([0], dtype=np.int_))
        stim.configure(simulation_length=10.0)
        sn.stimuli = [stim]
        ns = NetworkSet(subnets=[sn], projections=[])
        tavg = TemporalAverage(period=1.0)
        sim = Simulator(nets=ns, simulation_length=10.0,
                        monitors=[tavg], backend="cpp")
        sim.configure()
        result = sim.run(random_state=42)
        self.assertEqual(len(result), 1)


# ======================================================================
# Proposal 3: StimuliRegion.from_weights()
# ======================================================================


class TestStimuliRegionFromWeights(unittest.TestCase):
    """Tests for StimuliRegion.from_weights() class method."""

    def test_returns_stimuli_region(self):
        temporal = eqs.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0
        sr = StimuliRegion.from_weights(
            weight=np.array([1.0, 0.0, 0.0]), temporal=temporal,
        )
        self.assertIsInstance(sr, StimuliRegion)

    def test_weight_preserved(self):
        temporal = eqs.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0
        w = np.array([1.0, 0.5, 0.0, 0.3])
        sr = StimuliRegion.from_weights(weight=w, temporal=temporal)
        np.testing.assert_array_equal(sr.weight, w)

    def test_temporal_preserved(self):
        temporal = eqs.Sinusoid()
        temporal.parameters["amp"] = 0.1
        temporal.parameters["frequency"] = 0.5
        sr = StimuliRegion.from_weights(
            weight=np.array([1.0, 0.0]), temporal=temporal,
        )
        self.assertIs(sr.temporal, temporal)

    def test_connectivity_created_automatically(self):
        temporal = eqs.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0
        w = np.array([1.0, 0.0, 0.0, 0.0])
        sr = StimuliRegion.from_weights(weight=w, temporal=temporal)
        self.assertIsNotNone(sr.connectivity)
        self.assertEqual(sr.connectivity.weights.shape, (4, 4))

    def test_connectivity_is_zero_weight(self):
        temporal = eqs.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0
        w = np.array([1.0, 0.0])
        sr = StimuliRegion.from_weights(weight=w, temporal=temporal)
        np.testing.assert_array_equal(sr.connectivity.weights, np.zeros((2, 2)))

    def test_single_node(self):
        temporal = eqs.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 1.0
        sr = StimuliRegion.from_weights(
            weight=np.array([1.0]), temporal=temporal,
        )
        self.assertEqual(sr.connectivity.weights.shape, (1, 1))

    def test_works_in_full_stimulus_pipeline(self):
        """from_weights output should be usable as a Stim stimulus."""
        sn = _make_subnet(n=4)
        temporal = eqs.Linear()
        temporal.parameters["a"] = 0.0
        temporal.parameters["b"] = 0.05
        w = np.zeros(4); w[0] = 1.0
        sr = StimuliRegion.from_weights(weight=w, temporal=temporal)
        stim = Stim(target=sn, stimulus=sr,
                    target_cvar=np.array([0], dtype=np.int_),
                    projection_scale=1.0)
        stim.configure(simulation_length=10.0)
        # Should not raise
        coupling = stim.get_coupling(step=5)
        self.assertEqual(coupling.shape[1], 4)


class TestStage1Ergonomics(unittest.TestCase):
    """Tests for Stage 1 scientific UX ergonomics across mosaic, numpy_ref, and backend."""

    def test_mosaic_import_has_no_experimental_warning(self):
        import importlib
        import warnings
        import tvb.simulator.mosaic as mosaic_mod

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            importlib.reload(mosaic_mod)
        exp_warns = [w for w in caught if "experimental" in str(w.message).lower()]
        self.assertEqual(exp_warns, [])

    def test_classic_deterministic_run_no_random_state_warning(self):
        import logging
        from tvb.datatypes.connectivity import Connectivity
        from tvb.simulator import coupling, monitors
        from tvb.simulator.simulator import Simulator as ClassicSimulator

        conn = Connectivity(
            weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
            tract_lengths=np.zeros((2, 2)),
            region_labels=np.array(["a", "b"]),
            centres=np.zeros((2, 3)),
        )
        conn.configure()
        sim = ClassicSimulator(
            connectivity=conn,
            model=MontbrioPazoRoxin(),
            coupling=coupling.Linear(a=np.array([0.2])),
            integrator=HeunDeterministic(dt=0.1),
            monitors=(monitors.TemporalAverage(period=1.0),),
            simulation_length=5.0,
        ).configure()
        logger = logging.getLogger("tvb.simulator.integrators")
        records = []

        class _Cap(logging.Handler):
            def emit(self, rec):
                records.append(rec.getMessage())

        h = _Cap()
        logger.addHandler(h)
        try:
            out = sim.run()
        finally:
            logger.removeHandler(h)
        self.assertEqual(len(out), 1)
        self.assertFalse(any("random_state" in msg for msg in records))

    def test_projection_dense_coercion_aliases_and_inter_defaults(self):
        from tvb.simulator.mosaic import IntraProjection, InterProjection, inter, intra
        from tvb.simulator.mosaic.coupling import Linear as MosaicLinear
        from tvb.datatypes.connectivity import Connectivity

        sn1 = Subnetwork(
            name="a",
            model=MontbrioPazoRoxin(),
            scheme=HeunDeterministic(dt=0.2),
            nnodes=2,
            node_indices=np.array([0, 1]),
        )
        sn2 = Subnetwork(
            name="b",
            model=MontbrioPazoRoxin(),
            scheme=HeunDeterministic(dt=0.2),
            nnodes=2,
            node_indices=np.array([2, 3]),
        )
        w = np.array([[0.0, 0.5], [0.5, 0.0]])
        ip_intra = IntraProjection(
            source_cvar=0, target_cvar=0, weights=w, lengths=6.0, cv=3.0, dt=0.2,
            coupling=MosaicLinear(a=np.array([0.4])),
        )
        self.assertEqual(ip_intra.weights.shape, (2, 2))
        self.assertIsNotNone(ip_intra.cfun)

        ip_inter = InterProjection(
            source=sn1, target=sn2, source_cvar=0, target_cvar=0,
            weights=w, lengths=0.0, cv=3.0, coupling=MosaicLinear(a=np.array([0.2])),
        )
        self.assertAlmostEqual(ip_inter.dt, 0.2)

        conn = Connectivity(
            weights=np.ones((4, 4)) - np.eye(4),
            tract_lengths=np.ones((4, 4)) * 3.0,
            region_labels=np.array(["r0", "r1", "r2", "r3"]),
            centres=np.zeros((4, 3)),
        )
        conn.configure()
        p_in = intra(sn1, "r", "r", weights=w, cfun=MosaicLinear(a=np.array([0.1])))
        p_ix = inter(sn1, sn2, "r", "r", connectivity=conn)
        self.assertIsInstance(p_in, IntraProjection)
        self.assertIsInstance(p_ix, InterProjection)

    def test_stim_ergonomics_subnetwork_recorded_and_numpy_ref_backend(self):
        from tvb.simulator.mosaic import constant_stim, pulse_stim, sinusoid_stim

        sn = Subnetwork(
            name="ctx",
            model=MontbrioPazoRoxin(),
            scheme=HeunDeterministic(dt=0.1),
            nnodes=3,
            monitors=[TemporalAverage(period=1.0)],
        )
        s1 = constant_stim(sn, amp=0.1, weight=[1.0, 0.0, 0.5], cvar="r", scale=1.0)
        s2 = pulse_stim(sn, amp=0.1, onset=1.0, T=2.0, width=0.5, cvar="r")
        s3 = sinusoid_stim(sn, amp=0.05, freq=0.1, target_node=[0, 2], cvar="r")
        sn.add_stimulus(s1)
        sn.add_stimulus(s2)
        sn.add_stimulus(s3)
        self.assertEqual(len(sn.stimuli), 3)

        from tvb.simulator import backend as tvb_backend

        ns = NetworkSet(subnets=[sn], projections=[])
        self.assertEqual(tvb_backend.available_sweep_params(ns), ns.available_sweep_params())
        sim = Simulator(nets=ns, simulation_length=5.0, backend="numpy_ref")
        self.assertEqual(tvb_backend.available_sweep_params(sim), ns.available_sweep_params())
        self.assertIs(sim.configure(), sim)
        ic = [np.array([[[0.1], [0.1], [0.1]], [[-2.0], [-2.0], [-2.0]]])]
        outs = sim.run(initial_conditions=ic)
        self.assertEqual(outs, [])
        self.assertEqual(len(sn.recorded), 1)
        self.assertIn("ctx", sim.local_results)
        self.assertEqual(sim.local_results["ctx"][0][1].shape[2], 3)
        script = sim.to_numpy(initial_conditions=ic)
        self.assertIn("def simulate(", str(script))

        if _has_cpp_backend():
            rep = sim.compare_cpp(initial_conditions=ic)
            self.assertTrue(rep.passed)

    @unittest.skipUnless(_has_cpp_backend(), "C++ backend not available")
    def test_classic_sweep_through_unified_backend(self):
        from tvb.datatypes.connectivity import Connectivity
        from tvb.simulator import backend, coupling, monitors
        from tvb.simulator.simulator import Simulator as ClassicSimulator

        conn = Connectivity(
            weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
            tract_lengths=np.zeros((2, 2)),
            region_labels=np.array(["a", "b"]),
            centres=np.zeros((2, 3)),
        )
        conn.configure()
        sim = ClassicSimulator(
            connectivity=conn,
            model=MontbrioPazoRoxin(),
            coupling=coupling.Linear(a=np.array([0.2])),
            integrator=HeunDeterministic(dt=0.5),
            monitors=(monitors.TemporalAverage(period=1.0),),
            simulation_length=6.0,
        ).configure()
        cat = backend.available_sweep_params(sim)
        self.assertTrue(bool(cat))
        res = backend.sweep(sim, n_workers=1, **{"coupling.a": [0.1, 0.3]})
        self.assertEqual(res.sweep_values.shape, (2, 1))
        self.assertEqual(res.merged_tavg.shape[0], 2)

    @unittest.skipIf(_has_cpp_backend(), "Only checks fallback when C++ backend is absent")
    def test_backend_sweep_without_cpp_raises(self):
        from tvb.simulator import backend

        self.assertFalse(backend.has_cpp())
        sn = _make_subnet(n=2)
        with self.assertRaises(RuntimeError):
            backend.sweep(NetworkSet(subnets=[sn]), 5, coupling_scale=[0.1, 0.2])

    @unittest.skipUnless(_has_cpp_backend(), "C++ backend not available")
    def test_mosaic_sweep_validation_and_explicit_monitors(self):
        from tvb.simulator import backend, monitors
        from tvb.simulator.backend.cpp import notebook as nb

        with self.assertRaises(ValueError):
            nb._resolve_sweep_param_grid({"a": [1.0, 2.0], "b": [1.0]}, grid=False)
        with self.assertRaises(ValueError):
            nb._resolve_sweep_param_grid({"a": []}, grid=False)
        sn = _make_subnet(n=2)
        ns = NetworkSet(subnets=[sn])
        res = backend.sweep(ns, 4, monitors=[monitors.Raw()], **{"ctx.J": [-15.0, -14.0]})
        self.assertEqual(res.tavg["ctx"].shape[1], 4)


if __name__ == "__main__":
    unittest.main()
