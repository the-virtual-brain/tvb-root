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
Subnetwork building block for mosaic models

A ``Subnetwork`` groups a set of brain regions that share the same dynamical
``Model`` and integration ``Integrator`` (scheme).  Subnetworks are the
primary reusable unit in the mosaic framework: the same subnetwork definition
can be embedded in different ``NetworkSet`` configurations.

Intra-subnetwork connectivity is expressed as ``IntraProjection`` objects
attached to the subnetwork.  Inter-subnetwork coupling is injected by the
parent ``NetworkSet`` via the ``c`` argument of ``step``.

See Also
--------
tvb.simulator.mosaic.network : NetworkSet container
tvb.simulator.mosaic.intra_projection : IntraProjection
"""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
from typing import List
import tvb.basic.neotraits.api as t
from tvb.simulator.models import Model
from tvb.simulator.integrators import Integrator, IntegratorStochastic
from tvb.simulator.monitors import (
    Monitor,
    AfferentCoupling,
    AfferentCouplingTemporalAverage,
    Projection,
    SpatialAverage,
)

from .recorder import Recorder
from .stimulus import Stim


def _configure_spatial_average_monitor(
    monitor, n_nodes: int, surface_region_mapping=None
) -> None:
    """Populate ``SpatialAverage.spatial_mean`` from ``spatial_mask`` or region mapping."""
    if not isinstance(monitor, SpatialAverage):
        return
    if getattr(monitor, "spatial_mean", None) is not None:
        return
    raw_mask = getattr(monitor, "spatial_mask", None)
    if raw_mask is None:
        raw_mask = surface_region_mapping
    if raw_mask is None:
        return
    mask_arr = np.asarray(raw_mask)
    mask = monitor._support_bool_mask(mask_arr) if mask_arr.dtype == bool else mask_arr
    mask = np.asarray(mask, dtype=np.int64).ravel()
    if mask.size == 0 or mask.size != n_nodes:
        raise ValueError(
            f"SpatialAverage spatial_mask length {mask.size} does not match "
            f"number of nodes ({n_nodes})."
        )
    areas = np.unique(mask)
    n_areas = int(areas.size)
    if not np.all(areas == np.arange(n_areas)):
        raise ValueError(
            "SpatialAverage spatial_mask areas must be contiguous integers starting from 0."
        )
    spatial_sum = np.zeros((n_nodes, n_areas), dtype=np.float64)
    spatial_sum[np.arange(n_nodes), mask] = 1.0
    spatial_sum = spatial_sum.T
    monitor.spatial_mean = np.ascontiguousarray(
        spatial_sum / spatial_sum.sum(axis=1, keepdims=True), dtype=np.float64
    )


if not hasattr(Model, "to_pyrates"):
    def _model_to_pyrates(self, *, n_nodes=1, dt=0.1, initial_conditions=None, name=None, path=None):
        """Export this neural mass model to PyRates YAML/Python templates."""
        from tvb.simulator.backend.numpy_ref.pyrates import to_pyrates as _to_pyrates

        return _to_pyrates(
            self,
            n_nodes=n_nodes,
            dt=dt,
            initial_conditions=initial_conditions,
            name=name,
            path=path,
        )

    Model.to_pyrates = _model_to_pyrates
from .base_projection import _deepcopy_mosaic_hastraits
from .intra_projection import IntraProjection
from .local_projection import (
    LocalConnectivityProjection,
    pool_surface_to_rois,
    broadcast_rois_to_surface,
)


class Subnetwork(t.HasTraits):
    """A subnetwork that can be reused across different models.

    A subnetwork represents a group of brain regions that share the same
    dynamical model and integration scheme. It is designed to be reusable
    across different models by separating the dynamics from the connectivity.

    Attributes
    ----------
    name : str
        Name of the subnetwork
    model : Model
        Dynamical model for the subnetwork
    scheme : Integrator
        Integration scheme for the subnetwork
    nnodes : int
        Number of nodes in the subnetwork
    monitors : list
        List of recorders for monitoring simulation data
    stimuli : list
        List of external stimuli applied to this subnetwork
    """

    name: str = t.Attr(str)
    model: Model = t.Attr(Model)
    scheme: Integrator = t.Attr(Integrator)
    monitors: List[Recorder] = t.List(of=Recorder)
    projections: List[IntraProjection] = t.List(of=IntraProjection)
    stimuli: List[Stim] = t.List(of=Stim)
    nnodes: int = t.Int()
    node_indices = t.NArray(
        dtype=int,
        required=False,
        label="Node indices",
        doc="""Indices of this subnetwork's nodes in the global connectome ordering.
        When set on every subnetwork in a NetworkSet, global monitors will emit
        output in original connectome order rather than concatenated subnetwork
        order.  Must satisfy ``len(node_indices) == nnodes``.""",
    )
    local_connectivity = t.Attr(
        field_type=LocalConnectivityProjection,
        required=False,
        default=None,
        label="Local connectivity projection",
        doc="""Optional instantaneous local (surface) connectivity projection
        whose effective CSR matrix is passed as ``local_coupling`` to
        ``model.dfun`` at every integrator stage.""",
    )
    surface_region_mapping = t.NArray(
        dtype=int,
        required=False,
        label="Surface region mapping",
        doc="""Optional 1D integer array of length ``nnodes`` mapping each node
        (cortical vertex or unmapped subcortical ROI) to its macro-scale ROI
        index in ``[0, n_rois)``.""",
    )
    n_rois: int = t.Int(
        default=0,
        required=False,
        label="Number of ROIs",
        doc="""Number of macro-scale ROIs used for surface-to-ROI pooling and
        ROI-to-surface broadcasting when ``surface_region_mapping`` is set.""",
    )
    n_vertices: int = t.Int(
        default=0,
        required=False,
        label="Number of cortical vertices",
        doc="""Number of cortical surface vertices (``<= nnodes``); any
        trailing ``nnodes - n_vertices`` nodes represent unmapped subcortical
        ROIs padded with zero rows/columns in the local connectivity matrix.""",
    )

    def __init__(self, **kwargs):
        """Initialize a Subnetwork, wrapping any raw Monitor objects in Recorders."""
        monitors_arg = kwargs.get("monitors")
        raw_indices = []
        pending_raw = []
        if monitors_arg is not None:
            kept_recorders = []
            for idx, m in enumerate(monitors_arg):
                if isinstance(m, Monitor):
                    raw_indices.append(idx)
                    pending_raw.append(m)
                else:
                    kept_recorders.append(m)
            kwargs["monitors"] = kept_recorders
        super().__init__(**kwargs)
        if pending_raw:
            kept_it = iter(list(self.monitors))
            raw_it = iter(pending_raw)
            total = len(pending_raw) + len(self.monitors)
            raw_set = set(raw_indices)
            self.monitors = []
            for idx in range(total):
                if idx in raw_set:
                    self.add_monitor(next(raw_it))
                else:
                    self.monitors.append(next(kept_it))

    @property
    def recorded(self) -> list:
        """Return list of ``(times, data)`` arrays recorded on this subnetwork."""
        return [rec.to_arrays() for rec in self.monitors]

    def __deepcopy__(self, memodict=None):
        return _deepcopy_mosaic_hastraits(self, memodict)

    def _is_roi_intra_projection(self, proj: IntraProjection) -> bool:
        """Return True if an IntraProjection operates in macro-scale ROI space."""
        return (
            self.surface_region_mapping is not None
            and self.n_rois > 0
            and proj.weights.shape == (self.n_rois, self.n_rois)
        )

    def configure(self, simulation_length=None):
        """Configure the subnetwork's model, local connectivity, intra-projection buffers, and stimuli.

        Calls ``model.configure()`` and then configures the history buffer of
        every ``IntraProjection`` attached to this subnetwork.  When
        ``local_connectivity`` is attached, configures it for ``nnodes`` and
        adopts any unset surface mapping metadata (``surface_region_mapping``,
        ``n_rois``, ``n_vertices``).  When ``simulation_length`` is provided,
        all owned stimuli are configured as well.  Must be called before the
        first integration step.

        Parameters
        ----------
        simulation_length : float or None
            Total simulation duration in milliseconds.  Required for
            configuring stimuli; ignored when the subnetwork has no stimuli.

        Returns
        -------
        Subnetwork
            ``self``, to allow chained calls.
        """
        if self.node_indices is not None and len(self.node_indices) != self.nnodes:
            raise ValueError(
                f"Subnetwork '{self.name}': node_indices length "
                f"{len(self.node_indices)} does not match nnodes={self.nnodes}."
            )
        if self.local_connectivity is not None:
            self.local_connectivity.configure(n_nodes=self.nnodes)
            if (
                self.surface_region_mapping is None
                and self.local_connectivity.region_mapping is not None
            ):
                self.surface_region_mapping = self.local_connectivity.region_mapping
            if self.n_rois == 0 and self.local_connectivity.n_rois > 0:
                self.n_rois = self.local_connectivity.n_rois
            if self.n_vertices == 0 and self.local_connectivity.n_vertices > 0:
                self.n_vertices = self.local_connectivity.n_vertices

        if self.n_vertices < 0 or self.n_vertices > self.nnodes:
            raise ValueError(
                f"Subnetwork '{self.name}': n_vertices ({self.n_vertices}) "
                f"must be in [0, {self.nnodes}]."
            )

        if self.surface_region_mapping is not None:
            rm = np.asarray(self.surface_region_mapping, dtype=int)
            if rm.ndim != 1 or len(rm) != self.nnodes:
                raise ValueError(
                    f"Subnetwork '{self.name}': surface_region_mapping length "
                    f"{len(rm) if rm.ndim == 1 else rm.shape} does not match "
                    f"nnodes={self.nnodes}."
                )
            if self.n_rois <= 0:
                raise ValueError(
                    f"Subnetwork '{self.name}': n_rois must be > 0 when "
                    f"surface_region_mapping is set (got {self.n_rois})."
                )
            if rm.size > 0 and (rm.min() < 0 or rm.max() >= self.n_rois):
                raise ValueError(
                    f"Subnetwork '{self.name}': surface_region_mapping entries "
                    f"must be in [0, {self.n_rois}), got range [{rm.min()}, {rm.max()}]."
                )

        self.model.configure()
        # Give per-region parameters the shape (nnodes, 1), as the classic simulator does.
        if self.nnodes > 1:
            self.model._spatialize_model_parameters(
                SimpleNamespace(surface=None, number_of_nodes=self.nnodes)
            )
        self.scheme._clamped_integration_state_variable_indices = (
            self.scheme.clamped_state_variable_indices
        )
        self.scheme._clamped_integration_state_variable_values = (
            self.scheme.clamped_state_variable_values
        )
        self.scheme.configure_boundaries(self.model)
        if self.model.has_nonint_vars:
            self.scheme.reconfigure_boundaries_and_clamping_for_integration_state_variables(
                self.model
            )
        if isinstance(self.scheme, IntegratorStochastic):
            noise_shape = (self.model.nintvar, self.nnodes, self.model.number_of_modes)
            if self.scheme.noise.ntau > 0.0:
                self.scheme.noise.configure_coloured(self.scheme.dt, noise_shape)
            else:
                self.scheme.noise.configure_white(self.scheme.dt, noise_shape)
        for p in self.projections:
            p: IntraProjection
            # Set model reference for cvar name resolution (if using named cvars)
            if hasattr(p, "set_model_for_cvar_resolution"):
                p.set_model_for_cvar_resolution(self.model)
            proj_n_nodes = (
                self.n_rois if self._is_roi_intra_projection(p) else self.nnodes
            )
            p.configure_buffer(
                self.model.nvar, proj_n_nodes, self.model.number_of_modes
            )
        # Configure owned stimuli
        if simulation_length is not None:
            for stim in self.stimuli:
                stim.configure(simulation_length)
        for rec in self.monitors:
            _configure_spatial_average_monitor(
                rec.monitor,
                self.nnodes,
                surface_region_mapping=self.surface_region_mapping,
            )
        return self

    def add_monitor(self, monitor: Monitor):
        """Attach a monitor and configure it for this subnetwork.

        Converts the ``monitors`` tuple to a list on first call, configures
        the monitor's time step and stock buffer size, and wraps it in a
        ``Recorder`` before appending.

        ``AfferentCoupling`` and ``AfferentCouplingTemporalAverage`` monitors
        are sized according to ``len(model.cvar)`` (coupling variables)
        rather than ``len(model.variables_of_interest)``.

        Parameters
        ----------
        monitor : Monitor
            A TVB ``Monitor`` instance to attach.  It must not yet have been
            configured for a different subnetwork.
        """
        # NOTE default for list is a tuple
        from tvb.simulator.monitors import Raw, RawVoi

        is_raw_point = isinstance(monitor, Raw) and not isinstance(
            monitor, AfferentCouplingTemporalAverage
        )
        mon_period = getattr(monitor, "period", None)
        if not is_raw_point and (mon_period is None or mon_period <= 0):
            raise ValueError(
                f"Subnetwork.add_monitor({type(monitor).__name__}): monitor period "
                f"must be > 0 (got {mon_period!r})."
            )
        recorder = Recorder(monitor=monitor)
        if isinstance(self.monitors, tuple):
            self.monitors = []
        monitor._config_dt(self.scheme.dt)
        if is_raw_point:
            monitor.istep = 1
            monitor.period = float(self.scheme.dt)
        is_afferent = isinstance(monitor, (AfferentCoupling, AfferentCouplingTemporalAverage))
        max_voi = len(self.model.cvar) if is_afferent else len(self.model.variables_of_interest)
        is_plain_raw = isinstance(monitor, Raw) and not isinstance(monitor, RawVoi) and not is_afferent
        voi_src = getattr(monitor, "variables_of_interest", None)
        if not is_plain_raw and voi_src is not None and np.asarray(voi_src).size > 0:
            voi_idx = np.asarray(voi_src, dtype=np.intp).ravel().copy()
            if np.any(voi_idx < 0) or np.any(voi_idx >= max_voi):
                raise ValueError(
                    f"Subnetwork.add_monitor({type(monitor).__name__}): variables_of_interest "
                    f"{voi_idx.tolist()} out of range [0, {max_voi})."
                )
            monitor.voi = voi_idx
        elif getattr(monitor, "voi", None) is None or isinstance(monitor.voi, slice):
            monitor.voi = np.arange(max_voi, dtype=np.intp)
        if isinstance(monitor, Projection):
            if getattr(monitor, "_period_in_steps", None) is None:
                monitor._period_in_steps = int(monitor.istep)
            if getattr(monitor, "_state", None) is None:
                try:
                    gain_arr = monitor.gain
                except AttributeError:
                    gain_arr = getattr(monitor, "_gain", None)
                if gain_arr is not None:
                    n_sens = int(np.asarray(gain_arr).shape[0])
                    monitor._state = np.zeros((n_sens, len(monitor.voi)))
        if hasattr(monitor, "_config_stock"):
            if hasattr(monitor, "compute_hrf") and monitor._interim_istep is None:
                monitor.compute_hrf()
            num_vars = len(monitor.voi) if getattr(monitor, "voi", None) is not None else max_voi
            monitor._config_stock(
                num_vars,
                self.nnodes,
                self.model.number_of_modes,
            )
        elif isinstance(monitor, SpatialAverage):
            rm = self.surface_region_mapping
            if rm is None and self.local_connectivity is not None:
                rm = self.local_connectivity.region_mapping
            _configure_spatial_average_monitor(
                monitor, self.nnodes, surface_region_mapping=rm
            )
        self.monitors.append(recorder)

    @property
    def var_shape(self) -> tuple[int]:
        """Shape of a single state or coupling array (excluding the variable axis).

        Returns
        -------
        tuple of int
            ``(nnodes, number_of_modes)`` — the trailing dimensions of arrays
            with shape ``(nvar, nnodes, modes)``.

        Examples
        --------
        >>> sn = Subnetwork(name='ctx', model=Generic2dOscillator(), ..., nnodes=76)
        >>> sn.var_shape
        (76, 1)
        """
        return self.nnodes, self.model.number_of_modes

    def zero_states(self, dtype=np.float64) -> np.ndarray:
        """Allocate a zeroed state array for this subnetwork.

        Parameters
        ----------
        dtype : numpy dtype, default=np.float64
            Element dtype of the allocated state array.

        Returns
        -------
        ndarray
            Zero array with shape ``(nvar, nnodes, modes)``.
        """
        return np.zeros((self.model.nvar,) + self.var_shape, dtype=dtype)

    def random_states(self, rng=None) -> np.ndarray:
        """Draw random initial conditions from each state variable's range.

        Calls :meth:`~tvb.simulator.models.base.Model.initial` with the
        subnetwork's integration time step and uses ``rng`` as the random
        source, matching the classic TVB simulator's default initialisation.

        Parameters
        ----------
        rng : numpy.random.RandomState or None
            Random number generator.  When *None* the module-level
            ``numpy.random`` is used.

        Returns
        -------
        ndarray
            Array with shape ``(nvar, nnodes, modes)``, each state variable
            drawn uniformly from ``model.state_variable_range``.
        """
        if rng is None:
            rng = np.random
        history_shape = (1, self.model.nvar) + self.var_shape
        return self.model.initial(self.scheme.dt, history_shape, rng)[0]

    def zero_cvars(self, dtype=np.float64) -> np.ndarray:
        """Allocate a zeroed coupling-variable array for this subnetwork.

        Parameters
        ----------
        dtype : numpy dtype, default=np.float64
            Element dtype of the allocated coupling-variable array.

        Returns
        -------
        ndarray
            Zero array with shape ``(ncvar, nnodes, modes)``.
        """
        return np.zeros((self.model.cvar.size,) + self.var_shape, dtype=dtype)

    def init_projection_buffers(self, x: np.ndarray):
        """Initialize history buffers of all intra-projections attached to this subnetwork.

        For intra-projections operating in ROI space, ``x`` is pooled via
        :func:`pool_surface_to_rois` before filling the history buffer.

        Parameters
        ----------
        x : ndarray, shape (nvar, nnodes, modes)
            Initial state array for this subnetwork.
        """
        if not self.projections:
            return
        x_roi = None
        for p in self.projections:
            if self._is_roi_intra_projection(p):
                if x_roi is None:
                    x_roi = pool_surface_to_rois(
                        x, self.surface_region_mapping, self.n_rois
                    )
                src = x_roi
            else:
                src = x
            for t in range(p._horizon):
                p.update_buffer(src, t)

    def update_projection_buffers(self, step: int, nx: np.ndarray):
        """Update history buffers of all attached intra-projections with post-integration state.

        For intra-projections operating in ROI space, ``nx`` is pooled via
        :func:`pool_surface_to_rois` before writing into the history buffer.

        Parameters
        ----------
        step : int
            Current simulation step index.
        nx : ndarray, shape (nvar, nnodes, modes)
            Post-integration state array for this subnetwork.
        """
        if not self.projections:
            return
        nx_roi = None
        for p in self.projections:
            if self._is_roi_intra_projection(p):
                if nx_roi is None:
                    nx_roi = pool_surface_to_rois(
                        nx, self.surface_region_mapping, self.n_rois
                    )
                src = nx_roi
            else:
                src = nx
            p.update_buffer(src, step)

    def cfun(self, step: int, x: np.ndarray) -> np.ndarray:
        """Compute internal coupling within the subnetwork.

        Parameters
        ----------
        step : int
            Current simulation step index.
        x : ndarray
            Current state of the subnetwork (shape [nvar, nnodes, modes]).

        Returns
        -------
        ndarray
            Internal coupling variables for the subnetwork
        """
        internal_c = self.zero_cvars()  # Shape (ncvar, nnodes, nmodes)

        if not self.projections:
            return internal_c  # No internal projections to apply

        # Apply projections using buffers from previous state.
        # Buffer updates happen AFTER integration in NetworkSet.step()
        # to match classic TVB which stores post-integration state.
        x_roi = None
        roi_c = None
        for p in self.projections:
            if self._is_roi_intra_projection(p):
                if x_roi is None:
                    x_roi = pool_surface_to_rois(
                        x, self.surface_region_mapping, self.n_rois
                    )
                if roi_c is None:
                    roi_c = np.zeros(
                        (
                            self.model.cvar.size,
                            self.n_rois,
                            self.model.number_of_modes,
                        ),
                        dtype=internal_c.dtype,
                    )
                p.apply(roi_c, step, self.model.number_of_modes, x_i=x_roi)
            else:
                p.apply(internal_c, step, self.model.number_of_modes, x_i=x)

        if roi_c is not None:
            internal_c += broadcast_rois_to_surface(
                roi_c, self.surface_region_mapping
            )

        return internal_c

    def step(self, step, x, c=None):
        """Advance the subnetwork by one integration time step.

        Computes intra-subnetwork coupling from the projection history buffers
        (``cfun``), adds the externally supplied inter-subnetwork coupling
        ``c``, invokes the integration scheme (passing any attached
        ``local_connectivity.effective_matrix`` as ``local_coupling`` at every
        integrator stage), notifies all attached monitors, and returns the
        new state.

        Parameters
        ----------
        step : int
            Current simulation step index.  Passed to projection buffers for
            delay lookups and to monitors for time-stamping.
        x : ndarray
            Current state array, shape ``(nvar, nnodes, modes)``.
        c : ndarray, optional
            External (inter-subnetwork) coupling array supplied by
            ``NetworkSet.cfun``, shape ``(ncvar, nnodes, modes)``.  When
            *None*, zero external coupling is assumed.

        Returns
        -------
        ndarray
            Next state array with the same shape as ``x``.

        Notes
        -----
        History buffer updates are performed by ``NetworkSet._update_projection_buffers``
        *after* this method returns, so intra-projection buffers still hold
        the pre-integration state during the ``cfun`` call inside this method.
        """
        # Calculate internal coupling first, passing the current step
        internal_c = self.cfun(step, x)
        # Apply stimuli owned by this subnetwork
        for stim in self.stimuli:
            stim_coupling = stim.get_coupling(step)
            internal_c[stim.target_cvar] += stim_coupling
        # Add internal coupling (with stimuli) to external coupling
        total_c = internal_c if c is None else (c + internal_c)
        local_coupling = (
            self.local_connectivity.effective_matrix
            if self.local_connectivity is not None
            else 0.0
        )
        nx = self.scheme.scheme(x, self.model.dfun, total_c, local_coupling, 0.0)
        self.scheme.bound_and_clamp(nx)
        # Record monitored variables
        for monitor in self.monitors:
            # AfferentCoupling monitors need coupling data, not state
            if isinstance(
                monitor.monitor, (AfferentCoupling, AfferentCouplingTemporalAverage)
            ):
                # Use coupling variables for AfferentCoupling monitors
                # total_c is (ncvar, nnodes, modes), matching node_coupling shape
                monitor.record(step, total_c)
            else:
                # Use observed state for other monitors
                monitor.record(step, self.model.observe(nx))
        return nx


    def add_stimulus(self, stimulus, stimulus_cvar=None, **kwargs):
        """Attach an external stimulus or pre-built :class:`Stim` to this subnetwork.

        Convenience method that creates a
        :class:`~tvb.simulator.mosaic.stimulus.Stim` via
        :func:`~tvb.simulator.mosaic.stimulus_utils.create_stimulus` and
        appends it to :attr:`stimuli`.

        Parameters
        ----------
        stimulus : SpatioTemporalPattern
            Spatiotemporal pattern defining the stimulus (e.g.,
            ``StimuliRegion``).
        stimulus_cvar : str or list of str or ndarray of int
            Name(s) or index/indices of the target coupling variable(s)
            that receive the stimulus.
        **kwargs : dict
            Additional arguments passed to :func:`create_stimulus`.
            Can include ``projection_scale``, ``weights``, etc.

        Returns
        -------
        Stim
            The created stimulus.

        Examples
        --------
        >>> from tvb.datatypes import patterns, equations
        >>>
        >>> stim_weights = np.zeros(n_nodes)
        >>> stim_weights[0] = 1.0
        >>> temporal = equations.PulseTrain()
        >>> temporal.parameters['onset'] = 500.0
        >>> stimulus = patterns.StimuliRegion(
        ...     temporal=temporal,
        ...     connectivity=conn,
        ...     weight=stim_weights,
        ... )
        >>> cortex.add_stimulus(
        ...     stimulus=stimulus,
        ...     stimulus_cvar='y0',
        ...     projection_scale=1.0,
        ... )
        """
        # Import here to avoid circular dependency
        from .stimulus import Stim
        from . import stimulus_utils

        if isinstance(stimulus, Stim):
            if stimulus.target is None:
                stimulus.target = self
            elif stimulus.target is not self:
                raise ValueError(
                    f"Stimulus already targets subnetwork {stimulus.target.name!r}, "
                    f"cannot attach to {self.name!r}."
                )
            if isinstance(self.stimuli, tuple):
                self.stimuli = []
            self.stimuli.append(stimulus)
            return stimulus

        if stimulus_cvar is None:
            raise TypeError(
                "add_stimulus() missing required argument: 'stimulus_cvar'"
            )

        stim = stimulus_utils.create_stimulus(
            target_subnet=self,
            stimulus=stimulus,
            stimulus_cvar=stimulus_cvar,
            **kwargs,
        )

        # NOTE default for t.List() is a tuple
        if isinstance(self.stimuli, tuple):
            self.stimuli = []
        self.stimuli.append(stim)
        return stim

    def _visual_rows(self, intra_projs, stims, recs):
        from tvb.basic.repr_html import VisualBlock, peek_trait

        core_pairs = [
            (role, val)
            for role, val in (("Model", peek_trait(self, "model")), ("Integrator", peek_trait(self, "scheme")))
            if val is not None
        ]
        rows = []
        if core_pairs:
            rows.append(
                VisualBlock(
                    "parallel",
                    [v for _, v in core_pairs],
                    names=[r for r, _ in core_pairs],
                    dash_wrapped=False,
                )
            )
        local_conn = peek_trait(self, "local_connectivity")
        for group_title, items in (("Intra-Projections", intra_projs), ("Stimuli", stims), ("Recorders", recs)):
            if group_title == "Stimuli" and local_conn is not None:
                rows.append(local_conn)
            if items:
                rows.append(VisualBlock("parallel", items, title=group_title, status="neutral", dash_wrapped=True))
        return rows

    def _visual_details(self, name, nnodes, n_vertices, n_rois, intra_projs, stims, recs):
        from tvb.basic.repr_html import format_value, peek_trait

        details = {"name": name}
        for key, val in (
            ("nnodes", nnodes),
            ("n_vertices", n_vertices or None),
            ("n_rois", n_rois or None),
            ("intra_projections", len(intra_projs) or None),
            ("stimuli", len(stims) or None),
            ("recorders", len(recs) or None),
        ):
            if val is not None:
                details[key] = val
        node_indices = peek_trait(self, "node_indices")
        if node_indices is not None:
            details["node_indices"] = format_value(node_indices)
        return details

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, peek_trait

        name = peek_trait(self, "name") or "Subnetwork"
        nnodes = peek_trait(self, "nnodes")
        title = f"{name} ({nnodes})" if nnodes is not None else str(name)

        n_vertices = peek_trait(self, "n_vertices", 0) or 0
        n_rois = peek_trait(self, "n_rois", 0) or 0
        sub_parts = [p for cond, p in ((n_vertices, f"{n_vertices} vertices"), (n_rois, f"{n_rois} ROIs")) if cond]

        intra_projs = list(peek_trait(self, "projections") or ())
        stims = list(peek_trait(self, "stimuli") or ())
        recs = list(peek_trait(self, "monitors") or ())

        return VisualBlock(
            "serial",
            self._visual_rows(intra_projs, stims, recs),
            title=title,
            subtitles=", ".join(sub_parts) if sub_parts else None,
            details=self._visual_details(name, nnodes, n_vertices, n_rois, intra_projs, stims, recs),
            status="neutral",
            dash_wrapped=True,
        )
