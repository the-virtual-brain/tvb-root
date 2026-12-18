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
Unit tests for :class:`tvb.simulator.mosaic.Recorder`.

The :class:`~tvb.simulator.mosaic.Recorder` wraps a standard TVB
:class:`~tvb.simulator.monitors.Monitor` and accumulates its output into
pre-allocated NumPy arrays during a simulation run.  These tests verify:

* **Lazy allocation** — the output arrays are created on the first recorded
  sample, not at configure time.
* **Shape correctness** — allocated array dimensions match ``(num_samples,
  nvars, nnodes, nmodes)``.
* **Sequential recording** — samples are stored in order and can be retrieved
  via :meth:`~tvb.simulator.mosaic.Recorder.to_arrays`.
* **Monitor compatibility** — the recorder works with
  :class:`~tvb.simulator.monitors.TemporalAverage` and other standard TVB
  monitors when manually configured for a subnetwork context.

:class:`MockMonitor` is a minimal concrete ``Monitor`` subclass used to drive
the recorder tests without requiring a full TVB connectivity setup.
"""

import numpy as np
from tvb.simulator.monitors import (TemporalAverage, Monitor, Raw, SubSample, Bold,
                                    RawVoi, SpatialAverage, GlobalAverage, AfferentCoupling,
                                    AfferentCouplingTemporalAverage, EEG, MEG, iEEG, BoldRegionROI,
                                    Projection)  # Added Projection
from tvb.simulator.mosaic import Recorder, Subnetwork, Simulator, NetworkSet
from tvb.simulator.models import JansenRit, Generic2dOscillator
from tvb.simulator.integrators import HeunDeterministic
from tvb.datatypes.sensors import SensorsEEG, SensorsMEG, SensorsInternal, Sensors
from tvb.datatypes.projections import ProjectionSurfaceEEG, ProjectionSurfaceMEG, ProjectionSurfaceSEEG
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.surfaces import CorticalSurface
from tvb.datatypes.region_mapping import RegionMapping
from .test_base import BaseMosaicTest


class MockMonitor(Monitor):
    """
    Minimal concrete ``Monitor`` subclass used to drive ``Recorder`` unit tests.

    Behaviour
    ---------
    * Samples only on even-numbered steps (``step % 2 == 0``), returning a
      constant array of shape ``sample_shape`` whose value equals the internal
      call counter.  Odd steps return ``None``.
    * The internal counter increments by 1 for every emitted sample, so the
      sequence of returned arrays has values 0, 1, 2, …
    * Time is computed as ``step * 0.1`` for the emitted entries.

    Parameters
    ----------
    period : float, default=1.0
        Nominal sampling period forwarded to the base ``Monitor``.
    sample_shape : tuple of int, default=(4, 10, 1)
        Shape of each mock data array, representing
        ``(nvars, nnodes, nmodes)``.
    """

    def __init__(self, period=1.0, sample_shape=(4, 10, 1)):
        super().__init__(period=period)
        self._sample_shape = sample_shape
        self._step_count = 0

    def sample(self, step, state):
        """Implement the ``Monitor`` abstract ``sample`` method via ``record``."""
        return self.record(step, state)

    def record(self, step, state):
        """
        Return a ``(time, data)`` tuple on even steps; ``None`` on odd steps.

        Parameters
        ----------
        step : int or None
            Current simulation step counter.
        state : ndarray or None
            Current state (ignored; mock data is synthetic).

        Returns
        -------
        (float, ndarray) or None
            ``(t, y)`` where *t* is ``step * 0.1`` and *y* is a constant
            array equal to the current sample counter, or ``None`` if the
            step is odd.
        """
        if step is not None and step % 2 == 0:
            t = step * 0.1  # arbitrary time step
            y = np.ones(self._sample_shape) * self._step_count
            self._step_count += 1
            return t, y
        return None


class TestRecorder(BaseMosaicTest):
    """
    Tests for :class:`~tvb.simulator.mosaic.Recorder`.
    """

    def test_lazy_allocation(self):
        """
        Output arrays are not allocated until the first sample arrives.

        After :meth:`~tvb.simulator.mosaic.Recorder.configure` the
        ``samples`` and ``times`` attributes must be ``None``; they should
        be initialised by the first call to
        :meth:`~tvb.simulator.mosaic.Recorder.record`, at which point
        ``shape`` reflects ``(num_samples, *sample_shape)``.
        """
        monitor = MockMonitor()
        recorder = Recorder(monitor=monitor)

        # Configure but don't allocate yet
        recorder.configure(simulation_length=10.0)
        assert recorder.num_samples == 10
        assert recorder.samples is None
        assert recorder.times is None

        # First sample should trigger allocation
        recorder.record(0, None)
        assert recorder.samples is not None
        assert recorder.times is not None
        assert recorder.shape == (10, 4, 10, 1)

    def test_recording(self):
        """
        Successive calls to ``record`` fill the pre-allocated arrays in order.

        ``MockMonitor`` emits one sample for every two steps; after 8 steps the
        recorder should hold 4 samples.  The values stored must match the
        mock counter sequence (0, 1, 2, 3).
        """
        monitor = MockMonitor(sample_shape=(2, 5, 1))
        recorder = Recorder(monitor=monitor)
        recorder.configure(simulation_length=4.0)

        # Record 8 steps (should get 4 samples due to mock monitor)
        for step in range(8):
            recorder.record(step, None)

        # Check recorded data
        times, samples = recorder.to_arrays()
        assert len(times) == 4
        assert samples.shape == (4, 2, 5, 1)

        # Verify sample values (mock monitor increments counter each sample)
        for i in range(4):
            assert np.all(samples[i, 0, 0, 0] == i)

    def test_temporal_average_monitor(self):
        """
        A manually configured ``TemporalAverage`` monitor integrates correctly
        with the ``Recorder``.

        Because mosaic simulations do not call ``config_for_sim``, the monitor
        must be configured by hand (dt, stock, voi) before being passed to
        the recorder.  This test verifies that 10 samples of shape
        ``(10, 4, 10, 1)`` are collected over a 10-unit simulation.
        """
        tavg = TemporalAverage(period=1.0)
        recorder = Recorder(monitor=tavg)
        recorder.configure(simulation_length=10.0)

        # Create some test data
        state = np.random.random((4, 10, 1))  # (vars, nodes, modes)

        # Configure the monitor properly with the state shape
        tavg.configure()  # This sets up basic config
        tavg._config_dt(0.1)
        tavg._config_stock(4, 10, 1)  # nvars, nnodes, nmodes
        tavg.voi = slice(None)  # all vars

        # Record a few samples
        step = 0
        while recorder._current_idx < 10:
            recorder.record(step, state)
            step += 1

        # Verify results
        times, samples = recorder.to_arrays()
        assert len(times) == 10  # Should get 10 samples
        assert samples.shape == (10, 4, 10, 1)

    def test_shape_property(self):
        """
        ``Recorder.shape`` returns ``None`` until the first sample is stored.

        Verifies the three-phase lifecycle: (1) before ``configure`` — ``None``;
        (2) after ``configure`` but before the first ``record`` call — still
        ``None`` (lazy); (3) after the first sample — the full output shape.
        """
        monitor = MockMonitor()
        recorder = Recorder(monitor=monitor)

        # Before allocation
        assert recorder.shape is None

        # After configuration but before first sample
        recorder.configure(simulation_length=5.0)
        assert recorder.shape is None

        # After first sample
        recorder.record(0, None)
        assert recorder.shape == (5, 4, 10, 1)

    def test_to_arrays_empty_when_no_samples_emitted(self):
        """``to_arrays()`` returns empty float32 arrays when zero samples were emitted."""
        monitor = MockMonitor()
        recorder = Recorder(monitor=monitor)
        recorder.configure(simulation_length=5.0)
        recorder.record(1, None)  # odd step emits None
        assert recorder.times is None
        assert recorder.samples is None
        assert recorder.shape is None

        times, samples = recorder.to_arrays()
        assert times.shape == (0,) and times.dtype == np.float32
        assert samples.shape == (0,) and samples.dtype == np.float32
        assert recorder.times is None
        assert recorder.samples is None
        assert recorder.shape is None

    def _create_mosaic_simulator(self):
        """
        Build a minimal single-subnetwork mosaic simulator for recorder tests.

        Returns a configured :class:`~tvb.simulator.mosaic.Simulator` with one
        :class:`~tvb.simulator.mosaic.Subnetwork` running
        :class:`~tvb.simulator.models.Generic2dOscillator` on 4 nodes and no
        inter-subnet projections.
        """
        # Create a simple model with 4 nodes
        model = Generic2dOscillator()
        scheme = HeunDeterministic(dt=0.1)  # Add integrator scheme

        # Create subnetwork
        subnet = Subnetwork(
            name='subnet1',
            model=model,
            scheme=scheme,
            nnodes=4
        ).configure()

        # Create network set
        nets = NetworkSet(
            subnets=[subnet],
            projections=[]  # No projections needed for this test
        )

        # Create simulator
        sim = Simulator(nets=nets)
        sim.configure()
        return sim

    def _test_with_monitor(self, monitor_class=None, monitor_instance=None,
                           period=1.0, simulation_length=5., expected_samples=None):
        """
        Run a short simulation with the given monitor attached to the first subnetwork.

        Because the mosaic :class:`~tvb.simulator.mosaic.Simulator` does not
        call ``config_for_sim`` on monitors automatically, this helper manually
        configures each monitor's ``dt``, ``voi``, stock buffer, and any
        class-specific internals (BOLD HRF, spatial mean, Projection gain)
        before wrapping it in a :class:`~tvb.simulator.mosaic.Recorder` and
        attaching it to the subnetwork.

        Parameters
        ----------
        monitor_class : type, optional
            A ``Monitor`` subclass to instantiate with *period*.
        monitor_instance : Monitor, optional
            A pre-built monitor instance.  Takes precedence over
            *monitor_class* when both are supplied.
        period : float, default=1.0
            Sampling period (seconds) used when instantiating from
            *monitor_class*.
        simulation_length : float, default=5.0
            Duration of the test simulation (seconds).
        expected_samples : int, optional
            If given, asserted against the number of recorded samples (not
            currently checked in the body; reserved for subclass use).
        """
        sim = self._create_mosaic_simulator()

        # Use provided monitor instance or create one from class
        if monitor_instance is not None:
            monitor = monitor_instance
            # Ensure dt is configured if instance is provided externally
            if monitor.dt is None:
                monitor._config_dt(sim.nets.subnets[0].scheme.dt)
        else:
            monitor = monitor_class(period=period)
            # Configure dt *before* other configurations
            monitor._config_dt(sim.nets.subnets[0].scheme.dt)

        # Manually configure VOIs and Stock based on the first subnetwork
        subnet = sim.nets.subnets[0]
        model = subnet.model
        num_nodes = subnet.nnodes
        num_modes = model.number_of_modes  # Assumes model has number_of_modes

        # Configure VOIs
        if monitor.variables_of_interest is None or monitor.variables_of_interest.size == 0:
            if isinstance(monitor, (AfferentCoupling, AfferentCouplingTemporalAverage)):
                # Use coupling variables for AfferentCoupling monitors
                monitor.voi = np.r_[:len(model.cvar)]
            else:
                # Use state variables for others
                monitor.voi = np.r_[:len(model.variables_of_interest)]
        else:
            monitor.voi = monitor.variables_of_interest

        # Special config for Bold HRF (needs dt, happens before stock)
        # Call compute_hrf *before* _config_stock for Bold monitors
        if isinstance(monitor, (Bold, BoldRegionROI)):
            monitor.compute_hrf()  # compute_hrf uses dt (set earlier) and sets _interim_istep

        # Configure Stock (if the monitor requires it, e.g., TemporalAverage, Bold)
        # Now _interim_istep should be set for Bold monitors
        if hasattr(monitor, '_config_stock'):
            num_vars = len(monitor.voi)
            monitor._config_stock(num_vars, num_nodes, num_modes)

        # Minimal setup for SpatialAverage spatial_mean if not configured by config_for_sim
        if isinstance(monitor, SpatialAverage) and not hasattr(monitor, 'spatial_mean'):
            # Create a dummy spatial_mean compatible with the number of nodes
            # This avoids the ValueError, although the averaging isn't meaningful here.
            # Assumes averaging down to a single "region" for simplicity.
            monitor.spatial_mean = np.ones((1, num_nodes)) / num_nodes

        # Minimal setup for Projection monitors (_state, _period_in_steps)
        if isinstance(monitor, Projection):
            # Ensure gain is loaded if needed (already done via projection attr)
            gain = monitor.gain
            # Initialize state array
            monitor._state = np.zeros((gain.shape[0], len(monitor.voi)))
            # Calculate period in steps
            monitor._period_in_steps = int(monitor.period / monitor.dt)
            # Mark gain config as done to prevent issues if config_for_sim were called
            monitor._gain_configuration_done = True
            # Configure EEG specific reference vector if needed
            if isinstance(monitor, EEG):
                monitor._ref_vec = np.zeros(
                    (monitor.sensors.number_of_sensors,))
                if monitor.reference:
                    if monitor.reference.lower() != 'average':
                        sensor_names = monitor.sensors.labels.tolist()
                        monitor._ref_vec[sensor_names.index(
                            monitor.reference)] = 1.0
                    else:
                        monitor._ref_vec[:] = 1.0 / \
                            monitor.sensors.number_of_sensors
                # Assume all sensors are usable and gain is finite for test
                monitor._ref_vec_mask = np.ones(
                    monitor.sensors.number_of_sensors, dtype=bool)
                monitor._ref_vec = monitor._ref_vec[monitor._ref_vec_mask]

            # Configure observation noise (needs dt)
            if monitor.obsnoise is not None:
                if monitor.obsnoise.ntau > 0.0:
                    # Simplified shape for testing
                    noiseshape = (gain.shape[0], 1)
                    monitor.obsnoise.configure_coloured(
                        dt=monitor.dt, shape=noiseshape)
                else:
                    monitor.obsnoise.configure_white(dt=monitor.dt)

        # Add monitor to the first subnetwork's recorder list
        # Note: The mosaic Simulator currently doesn't use its own monitors list directly.
        # Monitors are handled within Subnetworks via Recorders.
        # We need a Recorder instance to test.
        recorder = Recorder(monitor=monitor)
        net = sim.nets.subnets[0]
        # Replace any existing monitors for this test
        net.monitors = [recorder]

        # Configure and run the full simulation
        sim.simulation_length = simulation_length
        sim.configure()
        sim.run()

        # Get recorded data from the recorder instance
        times, samples = recorder.to_arrays()

        # Verify number of samples if expected_samples is provided
        if expected_samples is not None:
            assert len(
                times) == expected_samples, f"Expected {expected_samples} samples, got {len(times)}"

        return times, samples

    def test_with_temporal_average(self):
        """Test recorder with TemporalAverage monitor."""
        self._test_with_monitor(TemporalAverage, period=1.0)

    def test_with_raw(self):
        """Test recorder with Raw monitor."""
        # Raw monitor records at every time step
        dt = 0.1  # simulation dt
        # 5.0/0.1 = 50 samples
        self._test_with_monitor(Raw, period=dt, expected_samples=50)

    def test_with_subsample(self):
        """Test recorder with SubSample monitor."""
        self._test_with_monitor(
            SubSample, period=0.5)  # Should give 10 samples for 5.0s simulation

    def test_with_bold(self):
        """Test recorder with Bold monitor."""
        # Bold typically has longer period (2000ms = 2s default), but we use 2ms for faster testing
        times, samples = self._test_with_monitor(
            Bold, period=2.0, simulation_length=10.)
        # Additional Bold-specific checks
        assert len(times) == 5  # 10s / 2ms = 5 samples
        # Check time points are at expected intervals
        assert np.allclose(np.diff(times), 2.0)  # 2ms intervals

    def test_with_mosaic_simulator(self):
        """Test recorder in context of full mosaic simulator setup."""
        # Create two subnetworks
        subnet1 = Subnetwork(
            name='subnet1',
            model=JansenRit(),
            scheme=HeunDeterministic(dt=0.1),
            nnodes=5
        ).configure()

        subnet2 = Subnetwork(
            name='subnet2',
            model=JansenRit(),
            scheme=HeunDeterministic(dt=0.1),
            nnodes=5
        ).configure()

        # Add monitors to both subnets
        tavg1 = TemporalAverage(period=1.0)
        # Different period to test independence
        tavg2 = TemporalAverage(period=0.5)
        subnet1.add_monitor(tavg1)
        subnet1.monitors[0]._log = True
        subnet2.add_monitor(tavg2)

        assert id(subnet1.monitors) != id(subnet2.monitors)

        # Create network set
        nets = NetworkSet(
            subnets=[subnet1, subnet2],
            projections=[]  # No projections needed for this test
        )

        # Create and run simulator
        sim = Simulator(
            nets=nets,
            simulation_length=10.
        )
        sim.configure()
        sim.run()

        # Verify recorder data from both subnets
        rec1 = subnet1.monitors[0]
        rec2 = subnet2.monitors[0]

        # Check subnet1 recorder (period=1.0)
        t1, y1 = rec1.to_arrays()
        assert len(t1) == 10  # 10 samples (period=1.0, time=10.0)
        assert y1.shape == (10, 4, 5, 1)  # JR has 4 state variables

        # Check subnet2 recorder (period=0.5)
        t2, y2 = rec2.to_arrays()
        assert len(t2) == 20  # 20 samples (period=0.5, time=10.0)
        assert y2.shape == (20, 4, 5, 1)  # JR has 4 state variables

    def test_with_rawvoi(self):
        """Test recorder with RawVoi monitor."""
        times, samples = self._test_with_monitor(
            RawVoi, period=0.1)  # Same period as dt for raw
        assert len(times) == 50  # 5.0/0.1 = 50 samples
        assert np.allclose(np.diff(times), 0.1)  # dt intervals

    def test_with_spatial_average(self):
        """Test recorder with SpatialAverage monitor."""
        # Let _test_with_monitor handle the basic configuration
        times, samples = self._test_with_monitor(SpatialAverage, period=1.0)
        # Basic checks after simulation runs
        assert len(times) == 5  # 5s sim / 1s period
        assert np.allclose(np.diff(times), 1.0)
        # Output shape check: (time, vars, averaged_nodes, modes)
        # Since spatial_mean isn't fully configured, check based on voi and modes
        assert samples.shape[0] == 5
        # Default VOI is usually 1 var for Generic2dOscillator
        assert samples.shape[1] == 1
        # Spatial dim depends on how spatial_mean is configured - needs fix in helper
        # assert samples.shape[2] == ???
        assert samples.shape[3] == 1  # Generic2dOscillator has 1 mode

    def test_with_global_average(self):
        """Test recorder with GlobalAverage monitor."""
        mon = GlobalAverage(period=1.0)
        mon._config_dt(0.1)
        # Shape should be (1, nnodes) for dot product with state[voi, :] which is (nnodes,)
        mon.spatial_mean = np.ones((1, 10)) / 10.0  # Simple averaging matrix
        mon.voi = np.array([0])  # Monitor first state variable
        times, samples = self._test_with_monitor(monitor_instance=mon)
        assert len(times) == 5
        # Global average reduces spatial dimension to 1
        assert samples.shape[2] == 1

    def test_with_afferent_coupling(self):
        """Test recorder with AfferentCoupling monitor."""
        times, samples = self._test_with_monitor(AfferentCoupling, period=0.1)
        assert len(times) == 50  # Raw-like behavior
        assert np.allclose(np.diff(times), 0.1)

    def test_with_afferent_coupling_temporal_average(self):
        """Test recorder with AfferentCouplingTemporalAverage monitor."""
        times, samples = self._test_with_monitor(
            AfferentCouplingTemporalAverage, period=1.0)
        assert len(times) == 5
        assert np.allclose(np.diff(times), 1.0)

    def _setup_projection_monitor(self, monitor_class, sensors_class):
        """Helper to set up projection monitors (EEG/MEG/iEEG)."""
        # Create sensors with 2 locations using the correct class
        sensor_kwargs = {
            'locations': np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
            'labels': np.array(['Sensor1', 'Sensor2'])
        }
        # Add orientations for MEG sensors
        if sensors_class is SensorsMEG:
            # Dummy orientations (2 sensors x 3D vector)
            sensor_kwargs['orientations'] = np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        sensors = sensors_class(**sensor_kwargs)
        sensors.configure()  # Configure sensors

        # Create a mock projection matrix (2 sensors x 4 nodes)
        # In a real scenario, this would come from ProjectionSurfaceXXX.from_file or similar
        projection_data = np.random.rand(sensors.number_of_sensors, 4)

        # Determine the correct Projection class based on the monitor
        if monitor_class is EEG:
            projection_cls = ProjectionSurfaceEEG
        elif monitor_class is MEG:
            projection_cls = ProjectionSurfaceMEG
        elif monitor_class is iEEG:
            projection_cls = ProjectionSurfaceSEEG
        else:
            raise ValueError(
                f"Unsupported monitor class for projection: {monitor_class}")

        # Create a mock projection object
        projection = projection_cls(projection_data=projection_data)

        # Create and configure monitor
        monitor = monitor_class(
            period=1.0, sensors=sensors, projection=projection)
        # dt configuration will happen in _test_with_monitor before adding
        # monitor._config_dt(0.1) # Moved to _test_with_monitor

        return monitor

    def test_with_eeg(self):
        """Test recording with EEG monitor."""
        monitor = self._setup_projection_monitor(EEG, SensorsEEG)
        self._test_with_monitor(monitor_instance=monitor)

    def test_with_meg(self):
        """Test recording with MEG monitor."""
        monitor = self._setup_projection_monitor(MEG, SensorsMEG)
        self._test_with_monitor(monitor_instance=monitor)

    def test_with_ieeg(self):
        """Test recording with iEEG monitor."""
        monitor = self._setup_projection_monitor(iEEG, SensorsInternal)
        self._test_with_monitor(monitor_instance=monitor)

    def test_with_bold_region_roi(self):
        """Test recording with BoldRegionROI monitor."""
        # Create monitor
        monitor = BoldRegionROI(period=2.0)
        # Configure dt *before* compute_hrf and adding to simulator
        # Assuming dt=0.1 from _create_mosaic_simulator
        monitor._config_dt(0.1)
        monitor.compute_hrf()

        # Mock attributes normally set during config_for_sim
        # In a real surface sim, these would be set properly.
        # Here, we need mock values compatible with the test setup (4 nodes).
        mock_region_mapping = np.array(
            [0, 0, 1, 1])  # Map 4 nodes to 2 regions
        monitor.region_mapping = mock_region_mapping
        monitor.no_regions = len(np.unique(mock_region_mapping))
        monitor.voi = slice(None)  # Monitor all variables

        times, samples = self._test_with_monitor(
            monitor_instance=monitor, simulation_length=10.0)

        # Verify number of regions in output samples
        assert samples.shape[2] == monitor.no_regions, \
            f"Sample shape {samples.shape} region dim should match number of ROIs {monitor.no_regions}"


def test_mosaic_recorder_reconfigure_resets_stale_buffers():
    ic = np.array([[[0.1], [0.2]], [[-0.1], [-0.2]]], dtype=np.float64)

    outputs = {}
    for backend in ("cpp", "python"):
        sn = Subnetwork(
            name="ctx",
            model=Generic2dOscillator(),
            scheme=HeunDeterministic(dt=0.1),
            nnodes=2,
        )
        sn.add_monitor(TemporalAverage(period=1.0))
        sim = Simulator(
            nets=NetworkSet(subnets=[sn]),
            simulation_length=5.0,
            backend=backend,
        )
        sim.run(initial_conditions=[ic.copy()])
        t1, y1 = sn.recorded[0]
        assert y1.shape == (5, 1, 2, 1)

        # Growing simulation_length and reconfiguring must reset stale buffers.
        sim.simulation_length = 10.0
        sim.configure()
        assert sn.monitors[0].times is None
        assert sn.monitors[0].samples is None
        assert sn.monitors[0].shape is None

        sim.run(initial_conditions=[ic.copy()])
        t2, y2 = sn.recorded[0]
        assert t2.shape == (10,)
        assert y2.shape == (10, 1, 2, 1)
        outputs[backend] = (t2, y2)

    np.testing.assert_allclose(outputs["python"][0], outputs["cpp"][0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(outputs["python"][1], outputs["cpp"][1], rtol=1e-4, atol=1e-4)


def test_mosaic_recorder_allocates_by_effective_istep_period():
    """Recorder.configure must size num_samples using effective istep * dt when configured."""
    ic = np.array([[[0.1], [0.2]], [[-0.1], [-0.2]]], dtype=np.float64)

    for dt, period, sim_len, expected_n in (
        (0.4, 0.9765625, 4.8, 6),
        (0.1, 0.25, 1.0, 5),
    ):
        results = {}
        for backend in ("python", "numpy_ref"):
            sn = Subnetwork(
                name="ctx",
                model=Generic2dOscillator(),
                scheme=HeunDeterministic(dt=dt),
                nnodes=2,
            )
            sn.add_monitor(TemporalAverage(period=period))
            sim = Simulator(
                nets=NetworkSet(subnets=[sn]),
                simulation_length=sim_len,
                backend=backend,
            ).configure()
            sim.run(initial_conditions=[ic.copy()])
            t_out, y_out = sn.recorded[0]
            assert t_out.shape == (expected_n,), f"{backend} expected {expected_n}, got {t_out.shape}"
            assert y_out.shape == (expected_n, 1, 2, 1)
            results[backend] = (t_out, y_out)

        np.testing.assert_allclose(results["python"][0], results["numpy_ref"][0], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(results["python"][1], results["numpy_ref"][1], rtol=1e-5, atol=1e-5)
