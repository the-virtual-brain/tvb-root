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
Monitors record significant values from the simulation. In their simplest form
they return all the simulated data, Raw(), directly subsampled data, SubSample()
spatially averaged temporally subsampled, GlobalAverage(), or temporally
averaged subsamples, TemporalAverage(). The more elaborate monitors instantiate
a physically realistic measurement process on the simulation, such as EEG, MEG,
and fMRI (BOLD).

Conversion of power of 2 sample-rates(Hz) to Monitor periods(ms)
::

    4096 Hz => 0.244140625 ms
    2048 Hz => 0.48828125 ms
    1024 Hz => 0.9765625 ms
     512 Hz => 1.953125 ms
     256 Hz => 3.90625 ms
     128 Hz => 7.8125 ms


.. moduleauthor:: Stuart A. Knock <Stuart@tvb.invalid>
.. moduleauthor:: Paula Sanz Leon <Paula@tvb.invalid>
.. moduleauthor:: Noelia Montejo <Noelia@tvb.invalid>
.. moduleauthor:: Marmaduke Woodman <marmaduke.woodman@univ-amu.fr>
.. moduleauthor:: Jan Fousek <izaak@mail.muni.cz>

"""

import abc
import numpy

from tvb.datatypes.time_series import (TimeSeries, TimeSeriesRegion, TimeSeriesEEG, TimeSeriesMEG, TimeSeriesSEEG,
                                       TimeSeriesSurface)
from tvb.simulator import noise
import tvb.datatypes.sensors as sensors_module
import tvb.datatypes.projections as projections_module
from tvb.datatypes.region_mapping import RegionMapping
import tvb.datatypes.equations as equations
from tvb.simulator.common import numpy_add_at
from tvb.simulator.backend.ref import ReferenceBackend
from tvb.basic.neotraits.api import HasTraits, TVBEnum, Attr, NArray, Float, EnumAttr, narray_describe
from .backend import ReferenceBackend


class Monitor(HasTraits):
    """
    Abstract base class for monitor implementations.
    """

    period = Float(
        label="Sampling period (ms)",
        default=0.9765625,  # ms. 0.9765625 => 1024Hz #ms, 0.5 => 2000Hz
        doc="""Sampling period in milliseconds, must be an integral multiple
        of integration-step size. As a guide: 2048 Hz => 0.48828125 ms ;  
        1024 Hz => 0.9765625 ms ; 512 Hz => 1.953125 ms.""")

    variables_of_interest = NArray(
        dtype=int,
        label="Model variables to watch",
        doc=("Indices of model's variables of interest (VOI) that this monitor should record. "
             "Note that the indices should start at zero, so that if a model offers VOIs V, W and "
             "V+W, and W is selected, and this monitor should record W, then the correct index is 0."),
        required=False)

    istep = None
    dt = None
    voi = None
    _stock = numpy.empty([])

    def __str__(self):
        clsname = self.__class__.__name__
        return '%s(period=%f, voi=%s)' % (clsname, self.period, self.variables_of_interest.tolist())

    def _config_vois(self, simulator):
        self.voi = self.variables_of_interest
        if self.voi is None or self.voi.size == 0:
            self.voi = numpy.r_[:len(simulator.model.variables_of_interest)]

    def _config_time(self, simulator):
        self._config_dt(simulator.integrator.dt)

    def _config_dt(self, dt):
        self.dt = dt
        self.istep = max(1, ReferenceBackend.iround(self.period / self.dt))

    def config_for_sim(self, simulator):
        """Configure monitor for given simulator.

        Grab the Simulator's integration step size. Set the monitor's variables
        of interest based on the Monitor's 'variables_of_interest' attribute, if
        it was specified, otherwise use the 'variables_of_interest' specified 
        for the Model. Calculate the number of integration steps (isteps)
        between returns by the record method. This method is called from within
        the the Simulator's configure() method.

        """
        self._config_vois(simulator)
        self._config_time(simulator)

    def record(self, step, observed):
        """Record a sample of the observed state at given step.

        This is a final method called by the simulator to obtain samples from a
        monitor instance. Monitor subclasses should not override this method, but
        rather implement the `sample` method.

        """
        return self.sample(step, observed)

    @abc.abstractmethod
    def sample(self, step, state):
        """
        This method provides monitor output, and should be overridden by subclasses.

        """

    def create_time_series(self, connectivity=None, surface=None, region_map=None, region_volume_map=None):
        """
        Create a time series instance that will be populated by this monitor
        :param surface: if present a TimeSeriesSurface is returned
        :param connectivity: if present a TimeSeriesRegion is returned
        Otherwise a plain TimeSeries will be returned
        """
        if surface is not None:
            return TimeSeriesSurface(surface=surface.region_mapping_data.surface,
                                     sample_period=self.period,
                                     title='Surface ' + self.__class__.__name__)
        if connectivity is not None:
            return TimeSeriesRegion(connectivity=connectivity,
                                    region_mapping=region_map,
                                    region_mapping_volume=region_volume_map,
                                    sample_period=self.period,
                                    title='Regions ' + self.__class__.__name__)

        return TimeSeries(sample_period=self.period,
                          title=' ' + self.__class__.__name__)


class BalloonWindkessel(Monitor):
    """Fractional BOLD change (ΔS/S), not HRF convolution.

    Use as a global monitor or per-subnetwork
    :class:`~tvb.simulator.mosaic.recorder.Recorder` on the explicit C++
    backend at SIMD widths 1, 4, 8 and 16, with one source mode. Multiple
    global regional sources require compatible ordered observations and explicit,
    complete disjoint ``node_indices``; their output is in canonical node order.
    A single source retains local order even for permuted indices. Global BW
    samples every master tick after eligible updates, holding slower sources'
    initial or most recent values. The master clock must divide 10 ms; a slower
    source need only have a valid integral cadence. Local Recorders instead use
    eligible source updates on their own physical clock, which must divide 10 ms.
    Both maintain independent per-region and per-lane hemodynamic state.
    ``variables_of_interest`` contains one index into the configured observed
    VOI ordering, not raw state variables or coupling channels. Output axes are
    (time, 1, region, lanes); local Recorders use subnetwork-local region order.
    Times are window midpoints in ms.

    Each complete 10 ms window averages post-step observations independently
    per region. The held drive is ``(mean - drive_baseline) * drive_scale`` in
    s⁻². After the window closes, two 5 ms RK4 steps advance the hemodynamics
    over that same interval, starting from rest on a fresh run. Output averages
    the right-endpoint fractional BOLD values over a complete ``period``; no
    initial or trailing partial sample is emitted.

    The one shared nominal hemodynamic set is: signal decay 0.65 s, flow
    feedback denominator 0.41 s², transit time 0.98 s, Grubb exponent 0.32,
    resting extraction 0.4, intravascular ratio 0.5, frequency offset 40.3 Hz,
    relaxation rate 25 s⁻¹, echo time 0.04 s and resting blood volume fraction
    0.04. These are nominal parameters, not fitted values. Per-region parameter
    lowering is not yet supported; the scalar set is applied independently to
    every region's hemodynamic state.

    Resume with the full compiled-run snapshot and compatible monitor setup.
    Keep legacy global companion monitors configured as before and in the same
    slots; their checkpoints do not fingerprint every configuration setting.
    A failed run is not a whole-simulator rollback: neural state, delays, RNG,
    or other monitors may have advanced. Restore a known-good full snapshot
    or start a fresh run; do not retry from the failed live state.
    """

    period = Float(default=None, label="Sampling period (ms)",
                   doc="A positive integer multiple of 10 ms.")
    variables_of_interest = NArray(dtype=int, label="One observed VOI index")
    drive_baseline = Float(default=None, label="Neural drive baseline (observation units)")
    drive_scale = Float(default=None, label="Signed neural drive gain (s⁻² per observation unit)")

    def _config_dt(self, dt):
        self.istep = self._output_ticks(dt)
        self.dt = dt

    def _output_ticks(self, dt):
        max_ticks = numpy.iinfo(numpy.int32).max
        dt = float(dt)
        if not (0 < dt <= numpy.finfo(numpy.float32).max):
            raise ValueError("BalloonWindkessel source dt must divide 10 ms")
        effective_dt = float(numpy.float32(dt))
        ticks = round(10.0 / effective_dt) if effective_dt else 0
        # Match the native binary32 clock check: correct rounding is required,
        # and neither adjacent integer divisor may round to the same clock.
        if (not 1 <= ticks <= max_ticks
                or numpy.float32(10.0 / ticks) != effective_dt
                or numpy.float32(10.0 / (ticks + 1)) == effective_dt
                or (ticks > 1 and numpy.float32(10.0 / (ticks - 1)) == effective_dt)):
            raise ValueError("BalloonWindkessel source dt must divide 10 ms on the native clock")
        windows = float(self.period) / 10.0
        if numpy.isfinite(windows):
            nearest = round(windows)
            if (1 <= nearest <= max_ticks // ticks
                    and abs(windows - nearest) <= 8 * numpy.spacing(float(nearest))):
                return nearest * ticks
        raise ValueError("BalloonWindkessel period must be a positive multiple of 10 ms within the native tick range")

    def config_for_sim(self, simulator):
        raise NotImplementedError(
            "BalloonWindkessel requires the explicit C++ backend "
            "(as a global monitor or local Recorder); classic Simulator execution is not supported"
        )

    def sample(self, step, state):
        raise NotImplementedError(
            "BalloonWindkessel requires the explicit C++ backend "
            "(as a global monitor or local Recorder); classic Simulator execution is not supported"
        )


def _reject_balloon_windkessel_sweep(*options):
    for option in options:
        values = option if isinstance(option, (list, tuple)) else (option,)
        if any(isinstance(m, BalloonWindkessel) for m in values):
            raise NotImplementedError(
                "BalloonWindkessel is not supported in sweeps via monitor/monitors; "
                "on CppBackend.sweep pass bw={'global': ..., 'local': ...}"
            )


class Raw(Monitor):
    """
    A monitor that records the output raw data from a tvb simulation:
    It collects:

        - all state variables and modes from class :Model:
        - all nodes of a region or surface based 
        - all the integration time steps

    """

    period = Float(default=0.0, label="Sampling period is ignored for Raw Monitor")

    variables_of_interest = NArray(
        dtype=int,
        label="Raw Monitor sees all!!! Resistance is futile...",
        required=False)

    def _config_vois(self, simulator):
        self.voi = numpy.arange(len(simulator.model.variables_of_interest))

    def _config_time(self, simulator):
        self.dt = simulator.integrator.dt
        if self.period != simulator.integrator.dt:
            self.log.debug('Raw period not equal to integration time step, overriding')
        self.period = simulator.integrator.dt
        self.istep = 1

    def sample(self, step, state):
        time = step * self.dt
        return [time, state]


class RawVoi(Raw):
    """
        A monitor that records the output raw data from a tvb simulation:
        It collects:

            - selected state variables of all modes from class :Model:
            - all nodes of a region or surface based
            - all the integration time steps

        """

    def _config_vois(self, simulator):
        self.voi = self.variables_of_interest
        if self.voi is None or self.voi.size == 0:
            self.voi = numpy.r_[:len(simulator.model.variables_of_interest)]

    def sample(self, step, state):
        return super(RawVoi, self).sample(step, state[self.voi])


class SubSample(Monitor):
    """
    Sub-samples or decimates the solution in time.

    """

    def sample(self, step, state):
        if step % self.istep == 0:
            time = step * self.dt
            return [time, state[self.voi, :]]


class DefaultMasks(TVBEnum):
    CORTICAL = "cortical"
    HEMISPHERES = "hemispheres"
    REGION_MAPPING = "region_mapping"


class SpatialAverage(Monitor):
    """
    Monitors the averaged value for the models variable of interest over sets of
    nodes -- defined by spatial_mask. This is primarily intended for use with
    surface simulations, with a default behaviour, when no spatial_mask is
    specified, of using surface.region_mapping in order to reduce a surface
    simulation back to a single average timeseries for each region in the
    associated Connectivity. However, any vector of length nodes containing
    integers, from a set contiguous from zero, specifying the new grouping to
    which each node belongs should work.

    Additionally, this monitor temporally sub-samples the simulation every `istep` 
    integration steps.

    """

    spatial_mask = NArray(  # TODO: Check it's a vector of length Nodes (like region mapping for surface)
        dtype=int,
        label="Spatial Mask",
        required=False,
        doc="""A vector of length==nodes that assigns an index to each node
            specifying the "region" to which it belongs. The default usage is
            for mapping a surface based simulation back to the regions used in 
            its `Long-range Connectivity.`""")

    default_mask = EnumAttr(
        default=DefaultMasks.CORTICAL,
        label="Default Mask",
        required=False,
        doc=("Fallback in case spatial mask is none and no surface provided"
             "to use either connectivity hemispheres or cortical attributes."))

    def _support_bool_mask(self, mask):
        """
        Ensure we support also the case of a boolean mask (eg: connectivity.cortical) with all values being 1,
        by transforming them all to 0.
        Otherwise, the later check not numpy.all(areas == numpy.arange(number_of_areas)) would fail for all regions
        being cortical or in one hemisphere.
        """
        spatial_mask = numpy.array([int(val) for val in mask])
        unique_mask = numpy.unique(spatial_mask)
        if len(unique_mask) == 1 and unique_mask[0] == 1:
            return numpy.zeros(len(spatial_mask), dtype=numpy.int_)
        return spatial_mask

    def config_for_sim(self, simulator):

        # initialize base attributes
        super(SpatialAverage, self).config_for_sim(simulator)
        self.is_default_special_mask = False

        # setup given spatial mask or default to region mapping
        if self.spatial_mask is None:
            self.is_default_special_mask = True
            if simulator.surface is not None:
                self.spatial_mask = simulator.surface.region_mapping
            else:
                conn = simulator.connectivity
                if self.default_mask == DefaultMasks.CORTICAL:
                    self.spatial_mask = self._support_bool_mask(conn.cortical)
                elif self.default_mask == DefaultMasks.HEMISPHERES:
                    self.spatial_mask = self._support_bool_mask(conn.hemispheres)
                else:
                    msg = "Must fill either the Spatial Mask parameter or choose a Default Mask for non-surface" \
                          " simulations when using SpatioTemporal monitor!"
                    raise Exception(msg)

        number_of_nodes = simulator.number_of_nodes
        if self.spatial_mask.size != number_of_nodes:
            msg = "spatial_mask must be a vector of length number_of_nodes."
            raise Exception(msg)

        areas = numpy.unique(self.spatial_mask)
        number_of_areas = len(areas)
        if not numpy.all(areas == numpy.arange(number_of_areas)):
            msg = ("Areas in the spatial_mask must be specified as a "
                   "contiguous set of indices starting from zero.")
            raise Exception(msg)

        self.log.debug("spatial_mask")
        self.log.debug(narray_describe(self.spatial_mask))
        spatial_sum = numpy.zeros((number_of_nodes, number_of_areas))
        spatial_sum[numpy.arange(number_of_nodes), self.spatial_mask] = 1
        spatial_sum = spatial_sum.T
        self.log.debug("spatial_sum")
        self.log.debug(narray_describe(spatial_sum))
        nodes_per_area = numpy.sum(spatial_sum, axis=1)[:, numpy.newaxis]
        self.spatial_mean = spatial_sum / nodes_per_area
        self.log.debug("spatial_mean")
        self.log.debug(narray_describe(self.spatial_mean))

    def sample(self, step, state):
        if step % self.istep == 0:
            time = step * self.dt
            monitored_state = numpy.dot(self.spatial_mean, state[self.voi, :])
            return [time, monitored_state.transpose((1, 0, 2))]

    def create_time_series(self, connectivity=None, surface=None,
                           region_map=None, region_volume_map=None):
        if self.is_default_special_mask:
            return TimeSeriesRegion(sample_period=self.period,
                                    region_mapping=region_map,
                                    region_mapping_volume=region_volume_map,
                                    title='Regions ' + self.__class__.__name__,
                                    connectivity=connectivity)
        else:
            # mask does not correspond to the number of regions
            # let the parent create a plain TimeSeries
            return super(SpatialAverage, self).create_time_series()


class GlobalAverage(Monitor):
    """
    Monitors the averaged value for the model's variables of interest over all
    the nodes at each sampling period. This mainly exists as a "convenience"
    monitor for quickly checking the "global" state of a simulation.

    """

    def sample(self, step, state):
        """Records if integration step corresponds to sampling period."""
        if step % self.istep == 0:
            time = step * self.dt
            data = numpy.mean(state[self.voi, :], axis=1)[:, numpy.newaxis, :]
            return [time, data]

    def create_time_series(self, connectivity=None, surface=None,
                           region_map=None, region_volume_map=None):
        # ignore connectivity and surface and let parent create a TimeSeries
        return super(GlobalAverage, self).create_time_series()


class TemporalAverage(Monitor):
    """
    Monitors the averaged value for the model's variable/s of interest over all
    the nodes at each sampling period. Time steps that are not modulo ``istep``
    are stored temporarily in the ``_stock`` attribute and then that temporary
    store is averaged and returned when time step is modulo ``istep``.

    """

    def _config_time(self, simulator):
        super(TemporalAverage, self)._config_time(simulator)
        self._config_stock(self.voi.shape[0],
                           simulator.number_of_nodes,
                           simulator.model.number_of_modes)

    def _config_stock(self, num_vars, num_nodes, num_modes):
        stock_size = self.istep, num_vars, num_nodes, num_modes
        self.log.debug("Temporal average stock_size is %s" % (str(stock_size),))
        self._stock = numpy.zeros(stock_size)

    def sample(self, step, state):
        """
        Records if integration step corresponds to sampling period, Otherwise
        just update the monitor's stock. When the step corresponds to the sample
        period, the ``_stock`` is averaged over time for return. 

        """
        self._stock[((step % self.istep) - 1), :] = state[self.voi]
        if step % self.istep == 0:
            avg_stock = numpy.mean(self._stock, axis=0)
            time = (step - self.istep / 2.0) * self.dt
            return [time, avg_stock]


class AfferentCoupling(RawVoi):
    """
    A monitor that records the variables_of_interest from node_coupling data from a tvb simulation
    for all the integration time steps.

    """

    variables_of_interest = NArray(
        dtype=int,
        label="Indices of coupling variables to record",
        required=False)

    def _config_vois(self, simulator):
        self.voi = self.variables_of_interest
        if self.voi is None or self.voi.size == 0:
            self.voi = numpy.r_[:len(simulator.model.cvar)]

    def sample(self, step, node_coupling):
        return super(AfferentCoupling, self).sample(step, node_coupling)


class AfferentCouplingTemporalAverage(AfferentCoupling, TemporalAverage):
    """
    Monitors the averaged value for the model's coupling variable/s of interest over all
    the nodes at each sampling period. Time steps that are not modulo ``istep``
    are stored temporarily in the ``_stock`` attribute and then that temporary
    store is averaged and returned when time step is modulo ``istep``.

    """

    period = Float(
        label=Monitor.period.label,
        default=Monitor.period.default,
        doc=Monitor.period.doc,
    )

    def _config_vois(self, simulator):
        AfferentCoupling._config_vois(self, simulator)

    def _config_time(self, simulator):
        TemporalAverage._config_time(self, simulator)

    def sample(self, step, node_coupling):
        return TemporalAverage.sample(self, step, node_coupling)


# mhtodo: this is not a proper superclass but a mixin, it refers to fields that don't exist

class Projection(Monitor):
    """Base class monitor providing lead field support."""

    region_mapping = Attr(
        RegionMapping,
        label="Region Mapping",
        required=False,
        doc="A region mapping specifies how vertices of a surface correspond to given regions in the"
            " connectivity. For iEEG/EEG/MEG monitors, this must be specified when performing a region"
            " simulation but is optional for a surface simulation.")

    obsnoise = Attr(
        noise.Noise,
        label="Observation Noise",
        default=noise.Additive,
        required=False,
        doc="""The monitor's noise source. It incorporates its
        own instance of Numpy's RandomState.""")

    @staticmethod
    def oriented_gain(gain, orient):
        "Apply orientations to gain matrix."
        return (gain.reshape((gain.shape[0], -1, 3)) * orient).sum(axis=-1)

    @classmethod
    def projection_class(cls):
        if hasattr(cls, 'projection'):
            return cls.projection.field_type
        else:
            return projections_module.ProjectionMatrix

    @classmethod
    def from_file(cls, sensors_fname, projection_fname, rm_f_name="regionMapping_16k_76.txt",
                  period=1e3 / 1024.0, **kwds):
        """
        Build Projection-based monitor from sensors and projection files, and
        any extra keyword arguments are passed to the monitor class constructor.

        """
        result = cls(period=period, **kwds)
        result.sensors = cls.sensors.field_type.from_file(sensors_fname)
        result.projection = cls.projection_class().from_file(projection_fname)
        result.region_mapping = RegionMapping.from_file(rm_f_name)
        return result

    def analytic(self, loc, ori):
        "Construct analytic or default set of spatial filters for simulation."
        # this will not be implemented but kept for API uniformity
        raise NotImplementedError(
            "No general purpose analytic formula available for spatial "
            "projection matrices. Please select an appropriate projection "
            "matrix."
        )

    _gain_configuration_done = False

    def config_for_sim(self, simulator):
        "Configure projection matrix monitor for given simulation."

        # method body is not idempotent, so if we've been here before, don't redo
        if self._gain_configuration_done:
            return

        preserve_explicit = bool(getattr(self, "_preserve_explicit_gain", False))
        was_explicit = bool(self._gain_is_explicit)
        super(Projection, self).config_for_sim(simulator)
        self._sim = simulator
        sensors_obj = getattr(self, 'sensors', None)
        if sensors_obj is not None:
            sensors_obj.configure()

        # handle observation noise and configure white/coloured noise
        # pass in access to the: i) dt and ii) sample shape
        if self.obsnoise is not None:
            # configure the noise level
            if self.obsnoise.ntau > 0.0:
                noiseshape = self.sensors.labels[:, numpy.newaxis].shape
                self.obsnoise.configure_coloured(dt=self.dt, shape=noiseshape)
            else:
                self.obsnoise.configure_white(dt=self.dt)

        # handle region vs surface simulation, analytic vs numerical proj, cortical vs subcortical.
        # Compute into local variables first so validation errors leave monitor state clean.
        surf = simulator.surface
        conn = simulator.connectivity
        using_cortical_surface = surf is not None
        n_regions = conn.number_of_regions

        def _validate_gain_2d_and_sensors(g):
            if g.ndim != 2 or g.shape[0] == 0 or g.shape[1] == 0:
                raise ValueError(f"Projection gain must be a non-empty 2D array, got shape {g.shape}.")
            if sensors_obj is not None:
                n_sensors = sensors_obj.number_of_sensors
                if n_sensors and g.shape[0] != n_sensors:
                    raise ValueError(
                        f"Projection gain has {g.shape[0]} rows, but monitor has {n_sensors} sensors."
                    )
                if sensors_obj.usable is not None and sensors_obj.usable.shape != (g.shape[0],):
                    raise ValueError(
                        f"Sensor usable mask shape {sensors_obj.usable.shape} does not match "
                        f"expected 1D shape ({g.shape[0]},)."
                    )

        def _validate_rmap_1d(arr, label):
            arr = numpy.asarray(arr)
            if arr.ndim != 1:
                raise ValueError(f"{label} must be 1D, got shape {arr.shape}.")
            if arr.size > 0:
                if not numpy.issubdtype(arr.dtype, numpy.integer):
                    raise ValueError(f"{label} must have integer dtype, got {arr.dtype}.")
                if arr.min() < 0 or arr.max() >= n_regions:
                    raise ValueError(
                        f"{label} contains out-of-range region indices "
                        f"[{arr.min()}, {arr.max()}] for {n_regions} regions."
                    )
            return arr

        if using_cortical_surface:
            rmap = _validate_rmap_1d(self._reg_map_data(surf.region_mapping), "Surface region mapping")
            n_vertices = surf.vertices.shape[0]
            n_nodes = rmap.size
            if n_nodes < n_vertices:
                raise ValueError(
                    f"Surface region mapping length ({n_nodes}) is smaller than "
                    f"number of surface vertices ({n_vertices})."
                )
            non_cortical_indices = rmap[n_vertices:]
            have_subcortical = len(non_cortical_indices) > 0

            if was_explicit and self._gain is not None:
                gain = numpy.array(self._gain, copy=True)
            elif hasattr(self, 'projection'):
                gain = numpy.array(self.projection.projection_data, copy=True)
            elif self._gain is not None:
                gain = numpy.array(self._gain, copy=True)
            else:
                self.log.debug('Precomputed projection not available, using analytic approximation.')
                gain = self.analytic(loc=surf.vertices, ori=surf.vertex_normals)

            _validate_gain_2d_and_sensors(gain)

            if gain.shape[1] == n_nodes:
                pass
            elif have_subcortical and gain.shape[1] == n_vertices and not preserve_explicit:
                src = conn.centres[non_cortical_indices], conn.orientations[non_cortical_indices]
                sub_gain = self.analytic(*src)
                gain = numpy.hstack((gain, sub_gain))
                self.log.debug('Added subcortical analytic gain, for final shape %s', gain.shape)
            else:
                expected = [f"{n_nodes} node columns"]
                if have_subcortical and not preserve_explicit:
                    expected.append(f"{n_vertices} cortical vertex columns")
                raise ValueError(
                    f"Incompatible surface projection gain shape {gain.shape}; "
                    f"expected {' or '.join(expected)}."
                )
        else:
            # assume all cortical if no info
            if conn.cortical is None or conn.cortical.size == 0:
                conn.cortical = numpy.array([True] * conn.weights.shape[0])
            non_cortical_indices, = numpy.where(~conn.cortical)
            cortical_indices, = numpy.where(conn.cortical)
            if self.region_mapping is None:
                raise Exception("Please specify a region mapping on the EEG/MEG/iEEG monitor when "
                                "performing a region simulation.")
            rmap = _validate_rmap_1d(self._reg_map_data(self.region_mapping), "Region mapping")

            self.log.debug('Projection used in region sim has %d non-cortical regions', non_cortical_indices.size)
            have_subcortical = len(non_cortical_indices) > 0

            is_analytic = False
            if was_explicit and self._gain is not None:
                gain = numpy.array(self._gain, copy=True)
            elif hasattr(self, 'projection'):
                gain = numpy.array(self.projection.projection_data, copy=True)
            elif self._gain is not None:
                gain = numpy.array(self._gain, copy=True)
            else:
                self.log.debug('Precomputed projection not available, using analytic approximation.')
                is_analytic = True
                if cortical_indices.size > 0:
                    gain = self.analytic(
                        loc=conn.centres[cortical_indices],
                        ori=conn.orientations[cortical_indices],
                    )
                else:
                    gain = self.analytic(
                        loc=conn.centres[non_cortical_indices],
                        ori=conn.orientations[non_cortical_indices],
                    )

            _validate_gain_2d_and_sensors(gain)

            if is_analytic:
                if have_subcortical and cortical_indices.size > 0:
                    src = conn.centres[non_cortical_indices], conn.orientations[non_cortical_indices]
                    sub_gain = self.analytic(*src)
                    full_gain = numpy.zeros((gain.shape[0], n_regions))
                    full_gain[:, cortical_indices] = gain
                    full_gain[:, non_cortical_indices] = sub_gain
                    gain = full_gain
                    self.log.debug('Added subcortical analytic gain, for final shape %s', gain.shape)
            else:
                n_cols = gain.shape[1]
                counts = (
                    numpy.bincount(rmap, minlength=n_regions)
                    if rmap.size > 0
                    else numpy.zeros(n_regions, dtype=int)
                )
                is_zero_based_cortical_rmap = (
                    have_subcortical
                    and rmap.size > 0
                    and rmap.max() < cortical_indices.size
                    and not numpy.all(numpy.isin(rmap, cortical_indices))
                    and (
                        numpy.any(counts[non_cortical_indices] > 1)
                        or rmap.size == cortical_indices.size
                    )
                )
                if is_zero_based_cortical_rmap:
                    cortical_rmap = cortical_indices[rmap]
                    has_subcortical_in_rmap = False
                elif have_subcortical:
                    cortical_rmap = rmap[~numpy.isin(rmap, non_cortical_indices)]
                    has_subcortical_in_rmap = cortical_rmap.size < rmap.size
                else:
                    cortical_rmap = rmap
                    has_subcortical_in_rmap = False

                if (preserve_explicit or was_explicit) and n_cols == n_regions:
                    pass
                elif not preserve_explicit and cortical_rmap.size > 0 and n_cols == cortical_rmap.size:
                    reduced_gain = numpy.zeros((gain.shape[0], n_regions))
                    numpy_add_at(reduced_gain.T, cortical_rmap, gain.T)
                    self.log.debug('Region mapping gain shape %s to %s', gain.shape, reduced_gain.shape)
                    gain = reduced_gain
                    if have_subcortical:
                        src = conn.centres[non_cortical_indices], conn.orientations[non_cortical_indices]
                        gain[:, non_cortical_indices] = self.analytic(*src)
                        self.log.debug('Added subcortical analytic gain, for final shape %s', gain.shape)
                elif not preserve_explicit and has_subcortical_in_rmap and n_cols == rmap.size:
                    reduced_gain = numpy.zeros((gain.shape[0], n_regions))
                    numpy_add_at(reduced_gain.T, rmap, gain.T)
                    self.log.debug('Region mapping full gain shape %s to %s', gain.shape, reduced_gain.shape)
                    gain = reduced_gain
                elif n_cols == n_regions:
                    pass
                elif have_subcortical and n_cols == cortical_indices.size and not preserve_explicit:
                    src = conn.centres[non_cortical_indices], conn.orientations[non_cortical_indices]
                    sub_gain = self.analytic(*src)
                    full_gain = numpy.zeros((gain.shape[0], n_regions))
                    full_gain[:, cortical_indices] = gain
                    full_gain[:, non_cortical_indices] = sub_gain
                    gain = full_gain
                    self.log.debug('Added subcortical analytic gain, for final shape %s', gain.shape)
                else:
                    expected = [f"{n_regions} region columns"]
                    if not preserve_explicit:
                        if have_subcortical and cortical_indices.size > 0:
                            expected.append(f"{cortical_indices.size} cortical columns")
                        if cortical_rmap.size > 0:
                            expected.append(f"{cortical_rmap.size} mapped cortical vertex columns")
                        if has_subcortical_in_rmap:
                            expected.append(f"{rmap.size} full mapped vertex+subcortical columns")
                    raise ValueError(
                        f"Incompatible region projection gain shape {gain.shape}; "
                        f"expected {', '.join(expected)}."
                    )

        if sensors_obj is not None and sensors_obj.usable is not None and not sensors_obj.usable.all():
            mask_unusable = ~sensors_obj.usable
            gain[mask_unusable] = 0.0
            self.log.debug('Zeroed gain coefficients for %d unusable sensors', mask_unusable.sum())

        # unconditionally zero NaN/Inf elements; framework not prepared for non-finite values.
        finite_mask = numpy.isfinite(gain)
        gain[~finite_mask] = 0.0
        self.log.debug('Zeroed %d non-finite gain coefficients', (~finite_mask).sum())

        # Commit validated state atomically.
        # Classic configuration can change the source axis and does not always
        # map file data. It is not an explicit assignment of local-region gain.
        if not preserve_explicit:
            self._gain_is_explicit = False
        self._rmap = rmap
        self._gain = gain

        # attrs used for recording
        self._state = numpy.zeros((self._gain.shape[0], len(self.voi)))
        self._period_in_steps = max(1, int(self.period / self.dt))
        self._gain_configuration_done = True
        self.log.debug('State shape %s, period in steps %s', self._state.shape, self._period_in_steps)

        self.log.info('Projection configured gain shape %s', self._gain.shape)

    def configure(self, *args, **kwargs):
        sensors_obj = getattr(self, 'sensors', None)
        if sensors_obj is not None:
            sensors_obj.configure()

    def sample(self, step, state):
        "Record state, returning sample at sampling frequency / period."
        self._state += self.gain.dot(state[self.voi].sum(axis=-1).T)
        if step % self._period_in_steps == 0:
            time = (step - self._period_in_steps / 2.0) * self.dt
            sample = self._state.copy() / self._period_in_steps

            # add observation noise if available
            if self.obsnoise is not None:
                sample += self.obsnoise.generate(shape=sample.shape)

            self._state[:] = 0.0
            return time, sample.T[..., numpy.newaxis]  # for compatibility

    _gain = None
    _gain_is_explicit = False

    @property
    def gain(self):
        if self._gain is None:
            self._gain = self.projection.projection_data
        return self._gain

    @gain.setter
    def gain(self, new_gain):
        self._gain = new_gain
        self._gain_is_explicit = new_gain is not None

    _rmap = None

    def _reg_map_data(self, reg_map):
        return getattr(reg_map, 'array_data', reg_map)

    @property
    def rmap(self):
        "Normalize obtaining reg map vector over various possibilities."
        if self._rmap is None:
            self._rmap = self._reg_map_data(self.region_mapping)
        return self._rmap

    @rmap.setter
    def rmap(self, reg_map):
        self._rmap = self._reg_map_data(reg_map)


class EEG(Projection):
    """
    Forward solution monitor for electroencephalogy (EEG). If a
    precomputed lead field is not available, a single sphere analytic
    formula due to Sarvas 1987 is used.

    **References**:

    .. [Sarvas_1987] Sarvas, J., *Basic mathematical and electromagnetic
        concepts of the biomagnetic inverse problem*, Physics in Medicine and
        Biology, 1987.

    """

    projection = Attr(
        projections_module.ProjectionSurfaceEEG,
        default=None, label='Projection matrix',
        doc='Projection matrix to apply to sources.')

    reference = Attr(
        str, required=False,
        label="EEG Reference",
        doc='EEG Electrode to be used as reference, or "average" to '
            'apply an average reference. If none is provided, the '
            'produced time-series are the idealized or reference-free.')

    sensors = Attr(sensors_module.SensorsEEG, required=True, label="EEG Sensors",
                   doc='Sensors to use for this EEG monitor')

    sigma = Float(
        default=1.0,
        label="Conductivity (w/o projection)",
        doc='When a projection matrix is not used, this provides '
            'the value of conductivity in the formula for the single '
            'sphere approximation of the head (Sarvas 1987).')

    @classmethod
    def from_file(cls, sensors_fname='eeg_brainstorm_65.txt', projection_fname='projection_eeg_65_surface_16k.npy',
                  **kwargs):
        return Projection.from_file.__func__(cls, sensors_fname, projection_fname, **kwargs)

    def config_for_sim(self, simulator):
        super(EEG, self).config_for_sim(simulator)
        self._ref_vec = numpy.zeros((self.sensors.number_of_sensors,))
        if self.reference:
            if self.reference.lower() != 'average':
                sensor_names = self.sensors.labels.tolist()
                self._ref_vec[sensor_names.index(self.reference)] = 1.0
            else:
                self._ref_vec[:] = 1.0 / self.sensors.number_of_sensors
        self._ref_vec_mask = numpy.isfinite(self.gain).all(axis=1)
        self._ref_vec = self._ref_vec[self._ref_vec_mask]

    def analytic(self, loc, ori):
        "Equation 12 of [Sarvas_1987]_"
        # r => sensor positions
        # r_0 => source positions
        # a => vector from sources_to_sensor
        # Q => source unit vectors
        r_0, Q = loc, ori
        center = numpy.mean(r_0, axis=0)[numpy.newaxis,]
        radius = 1.05125 * max(numpy.sqrt(numpy.sum((r_0 - center) ** 2, axis=1)))
        loc = self.sensors.locations.copy()
        sen_dis = numpy.sqrt(numpy.sum((loc) ** 2, axis=1))
        loc = loc / sen_dis[:, numpy.newaxis] * radius + center
        V_r = numpy.zeros((loc.shape[0], r_0.shape[0]))
        for sensor_k in numpy.arange(loc.shape[0]):
            a = loc[sensor_k, :] - r_0
            na = numpy.sqrt(numpy.sum(a ** 2, axis=1))[:, numpy.newaxis]
            V_r[sensor_k, :] = numpy.sum(Q * (a / na ** 3), axis=1) / (4.0 * numpy.pi * self.sigma)
        return V_r

    def sample(self, step, state):
        maybe_sample = super(EEG, self).sample(step, state)
        if maybe_sample is not None:
            time, sample = maybe_sample
            sample -= self._ref_vec.dot(sample[:, self._ref_vec_mask])[:, numpy.newaxis]
            return time, sample.reshape((self.voi.size, -1, 1))

    def create_time_series(self, connectivity=None, surface=None,
                           region_map=None, region_volume_map=None):
        return TimeSeriesEEG(sensors=self.sensors,
                             sample_period=self.period,
                             title=' ' + self.__class__.__name__)


class MEG(Projection):
    "Forward solution monitor for magnetoencephalography (MEG)."

    projection = Attr(
        projections_module.ProjectionSurfaceMEG,
        default=None, label='Projection matrix',
        doc='Projection matrix to apply to sources.')

    sensors = Attr(
        sensors_module.SensorsMEG,
        label="MEG Sensors",
        default=None,
        required=True,
        doc="The set of MEG sensors for which the forward solution will be calculated.")

    @classmethod
    def from_file(cls, sensors_fname='meg_brainstorm_276.txt',
                  projection_fname='projection_meg_276_surface_16k.npy', **kwargs):
        return Projection.from_file.__func__(cls, sensors_fname, projection_fname, **kwargs)

    def analytic(self, loc, ori):
        """Compute single sphere analytic form of MEG lead field.
        Equation 25 of [Sarvas_1987]_."""
        # the magnetic constant = 1.25663706 × 10-6 m kg s-2 A-2  (H/m)
        mu_0 = 1.25663706e-6  # mH/mm
        # r => sensor positions
        # r_0 => source positions
        # a => vector from sources_to_sensor
        # Q => source unit vectors
        r_0, Q = loc, ori
        centre = numpy.mean(r_0, axis=0)[numpy.newaxis, :]
        r_0_c = r_0 - centre
        radius = 1.01 * max(numpy.sqrt(numpy.sum(r_0_c ** 2, axis=1)))
        sensor_locations = self.sensors.locations.copy()
        sen_dis = numpy.sqrt(numpy.sum(sensor_locations ** 2, axis=1))
        sensor_locations = sensor_locations / sen_dis[:, numpy.newaxis] * radius
        B_r = numpy.zeros((sensor_locations.shape[0], r_0.shape[0], 3))
        for sensor_k in numpy.arange(sensor_locations.shape[0]):
            rsk = sensor_locations[sensor_k, :][numpy.newaxis, :]
            a = rsk - r_0_c
            na = numpy.sqrt(numpy.sum(a ** 2, axis=1))[:, numpy.newaxis]
            nr = numpy.sqrt(numpy.sum(rsk ** 2, axis=1))[:, numpy.newaxis]

            F = na * (nr * na + nr ** 2 - numpy.sum(r_0_c * rsk, axis=1)[:, numpy.newaxis])
            adotr = numpy.sum((a / na) * rsk, axis=1)[:, numpy.newaxis]
            delF = (
                (na ** 2 / nr + adotr + 2.0 * na + 2.0 * nr) * rsk
                - (na + 2.0 * nr + adotr) * r_0_c
            )
            q_cross_r0 = numpy.cross(Q, r_0_c)
            q_cross_r0_dot_r = numpy.sum(q_cross_r0 * rsk, axis=1)[:, numpy.newaxis]
            B_r[sensor_k, :] = (mu_0 / (4.0 * numpy.pi * F ** 2)) * (
                F * q_cross_r0 - q_cross_r0_dot_r * delF
            )
        return numpy.sqrt(numpy.sum(B_r ** 2, axis=2))

    def create_time_series(self, connectivity=None, surface=None,
                           region_map=None, region_volume_map=None):
        return TimeSeriesMEG(sensors=self.sensors,
                             sample_period=self.period,
                             title=' ' + self.__class__.__name__)


class iEEG(Projection):
    """Forward solution for intracranial EEG (not ECoG!)."""

    projection = Attr(
        projections_module.ProjectionSurfaceSEEG,
        default=None, label='Projection matrix',
        doc='Projection matrix to apply to sources.')

    sigma = Float(label="conductivity", default=1.0)

    sensors = Attr(
        sensors_module.SensorsInternal,
        label="Internal brain sensors", default=None, required=True,
        doc="The set of SEEG sensors for which the forward solution will be calculated.")

    @classmethod
    def from_file(cls, sensors_fname='seeg_588.txt',
                  projection_fname='projection_seeg_588_surface_16k.npy', **kwargs):
        return Projection.from_file.__func__(cls, sensors_fname, projection_fname, **kwargs)

    def analytic(self, loc, ori):
        r"""Compute the projection matrix -- simple distance weight for now.
        Equation 12 from sarvas1987basic (point dipole in homogeneous space):

             V(r) = 1/(4*pi*\sigma)*Q*(r-r_0)/|r-r_0|^3
        """
        r_0, Q = loc, ori
        V_r = numpy.zeros((self.sensors.locations.shape[0], r_0.shape[0]))
        for sensor_k in numpy.arange(self.sensors.locations.shape[0]):
            a = self.sensors.locations[sensor_k, :] - r_0
            na = numpy.sqrt(numpy.sum(a ** 2, axis=1))[:, numpy.newaxis]
            V_r[sensor_k, :] = numpy.sum(Q * (a / na ** 3), axis=1) / (4.0 * numpy.pi * self.sigma)
        return V_r

    def create_time_series(self, connectivity=None, surface=None,
                           region_map=None, region_volume_map=None):
        return TimeSeriesSEEG(sensors=self.sensors,
                              sample_period=self.period,
                              title=' ' + self.__class__.__name__)


class Bold(Monitor):
    """

    Base class for the Bold monitor.

    **Attributes**

        hrf_kernel: the haemodynamic response function (HRF) used to compute the BOLD (Blood Oxygenation Level Dependent) signal.

        length    : duration of the hrf in seconds.

        period    : the monitor's period

    **References**:

    .. [B_1997] Buxton, R. and Frank, L., *A Model for the Coupling between
        Cerebral Blood Flow and Oxygen Metabolism During Neural Stimulation*,
        17:64-72, 1997.

    .. [Fr_2000] Friston, K., Mechelli, A., Turner, R., and Price, C., *Nonlinear
        Responses in fMRI: The Balloon Model, Volterra Kernels, and Other
        Hemodynamics*, NeuroImage, 12, 466 - 477, 2000.

    .. [Bo_1996] Geoffrey M. Boynton, Stephen A. Engel, Gary H. Glover and David
        J. Heeger (1996). Linear Systems Analysis of Functional Magnetic Resonance
        Imaging in Human V1. J Neurosci 16: 4207-4221

    .. [Po_2000] Alex Polonsky, Randolph Blake, Jochen Braun and David J. Heeger
        (2000). Neuronal activity in human primary visual cortex correlates with
        perception during binocular rivalry. Nature Neuroscience 3: 1153-1159

    .. [Gl_1999] Glover, G. *Deconvolution of Impulse Response in Event-Related BOLD fMRI*.
        NeuroImage 9, 416-429, 1999.

    .. note:: gamma and polonsky are based on the nitime implementation
              http://nipy.org/nitime/api/generated/nitime.fmri.hrf.html

    .. note:: see Tutorial_Exploring_The_Bold_Monitor

    """

    period = Float(
        label="Sampling period (ms)",
        default=2000.0,
        doc="""For the BOLD monitor, sampling period in milliseconds must be
        an integral multiple of 500. Typical measurment interval (repetition
        time TR) is between 1-3 s. If TR is 2s, then Bold period is 2000ms.""")

    hrf_kernel = Attr(
        equations.HRFKernelEquation,
        label="Haemodynamic Response Function",
        default=equations.FirstOrderVolterra(),
        required=True,
        doc="""A tvb.datatypes.equation object which describe the haemodynamic
        response function used to compute the BOLD signal.""")

    hrf_length = Float(
        label="Duration (ms)",
        default=20000.,
        doc="""Duration of the hrf kernel""", )

    _interim_period = None
    _interim_istep = None
    _interim_stock = None
    _stock_steps = None
    _stock_time = None
    _stock_sample_rate = 2 ** -2
    hemodynamic_response_function = None

    def compute_hrf(self):
        """
        Compute the hemodynamic response function.

        """
        self._stock_sample_rate = 2.0 ** -2  # /ms    # NOTE: An integral multiple of dt
        magic_number = self.hrf_length  # * 0.8      # truncates G, volterra kernel, once ~zero
        # Length of history needed for convolution in steps @ _stock_sample_rate
        required_history_length = self._stock_sample_rate * magic_number  # 3840 for tau_s=0.8
        self._stock_steps = numpy.ceil(required_history_length).astype(int)
        stock_time_max = magic_number / 1000.0  # [s]
        stock_time_step = stock_time_max / self._stock_steps  # [s]
        self._stock_time = numpy.arange(self._stock_steps, dtype=float) * stock_time_step  # [s]
        self.log.debug("Bold requires %d steps for HRF kernel convolution", self._stock_steps)
        # Compute the HRF kernel
        G = self.hrf_kernel.evaluate(self._stock_time)
        # Reverse it, need it into the past for matrix-multiply of stock
        G = G[::-1]
        self.hemodynamic_response_function = G[numpy.newaxis, :]
        # Interim stock configuration
        self._interim_period = 1.0 / self._stock_sample_rate  # period in ms
        self._interim_istep = int(round(self._interim_period / self.dt))  # interim period in integration time steps
        self.log.debug('Bold HRF shape %s, interim period & istep %d & %d',
                       self.hemodynamic_response_function.shape, self._interim_period, self._interim_istep)

    def _config_stock(self, num_vars, num_nodes, num_modes):
        """Configure the stock arrays based on state dimensions."""
        sample_shape = (num_vars, num_nodes, num_modes)
        self._interim_stock = numpy.zeros((self._interim_istep,) + sample_shape)
        self._stock = numpy.zeros((self._stock_steps,) + sample_shape)
        self.log.debug("BOLD inner buffer %s %.2f MB" % (
            self._interim_stock.shape, self._interim_stock.nbytes / 2 ** 20))
        self.log.debug("BOLD outer buffer %s %.2f MB" % (
            self._stock.shape, self._stock.nbytes / 2 ** 20))

    def _config_time(self, simulator):
        """Configure time step and stock arrays."""
        super(Bold, self)._config_time(simulator)
        self.compute_hrf()
        self._config_stock(len(self.voi), simulator.number_of_nodes, simulator.model.number_of_modes)

    def config_for_sim(self, simulator):
        """Configure monitor for given simulator."""
        super(Bold, self).config_for_sim(simulator)

    def sample(self, step, state):
        # Update the interim-stock at every step
        self._interim_stock[((step % self._interim_istep) - 1), :] = state[self.voi, :]
        # At stock's period update it with the temporal average of interim-stock
        if step % self._interim_istep == 0:
            avg_interim_stock = numpy.mean(self._interim_stock, axis=0)
            self._stock[((step // self._interim_istep % self._stock_steps) - 1), :] = avg_interim_stock
        # At the monitor's period, apply the heamodynamic response function to
        # the stock and return the resulting BOLD signal.
        if step % self.istep == 0:
            time = step * self.dt
            hrf = numpy.roll(self.hemodynamic_response_function,
                             ((step // self._interim_istep % self._stock_steps) - 1),
                             axis=1)
            if isinstance(self.hrf_kernel, equations.FirstOrderVolterra):
                k1_V0 = self.hrf_kernel.parameters["k_1"] * self.hrf_kernel.parameters["V_0"]
                bold = (numpy.dot(hrf, self._stock.transpose((1, 2, 0, 3))) - 1.0) * k1_V0
            else:
                bold = numpy.dot(hrf, self._stock.transpose((1, 2, 0, 3)))
            bold = bold.reshape(self._stock.shape[1:])
            return [time, bold]


class BoldRegionROI(Bold):
    """
    The BoldRegionROI monitor assumes that it is being used on a surface and
    uses the region mapping of the surface to generate regional signals which
    are the spatial average of all vertices in the region.

    This was originated to compare the results of a Bold monitor with a
    region level simulation with that of an otherwise identical surface
    simulation.

    """

    def config_for_sim(self, simulator):
        super(BoldRegionROI, self).config_for_sim(simulator)
        self.region_mapping = simulator.surface.region_mapping
        self.no_regions = simulator.surface.region_mapping_data.connectivity.number_of_regions

    def sample(self, step, state):
        result = super(BoldRegionROI, self).sample(step, state)
        if result:
            t, data = result
            # TODO use reduceat
            data = numpy.array([data[:, self.region_mapping == i, :].mean(axis=1)
                                for i in range(self.no_regions)])
            data = numpy.swapaxes(data, 0, 1)
            return [t, data]
        else:
            return None

    def create_time_series(self, connectivity=None, surface=None,
                           region_map=None, region_volume_map=None):

        return TimeSeriesRegion(connectivity=connectivity,
                                region_mapping=region_map,
                                region_mapping_volume=region_volume_map,
                                sample_period=self.period,
                                title='Regions ' + self.__class__.__name__)


class ProgressLogger(Monitor):
    """Logs progress of simulation; only for use in console scripts."""

    def __init__(self, **kwargs):
        super(ProgressLogger, self).__init__(**kwargs)

    def config_for_sim(self, simulator):
        self._dt = simulator.integrator.dt
        self._istep = max(1, ReferenceBackend.iround(self.period / self._dt))

    def record(self, step, state):
        try:
            self._last_step
        except:
            self._last_step = step
        if (step - self._last_step) % self._istep == 0:
            self.log.info('step %d time %.4f s', step, step * self._dt / 1e3)

    def sample(self, step, state):
        raise NotImplementedError
