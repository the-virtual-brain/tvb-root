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
External stimulus for mosaic subnetworks.

Provides :class:`Stim`, which wraps a :class:`~tvb.datatypes.patterns.SpatioTemporalPattern`
and injects it into a target :class:`~tvb.simulator.mosaic.subnetwork.Subnetwork` at each
simulation step via the same coupling interface used by projections.
"""

import copy
import math

import numpy as np
from .base_projection import _deepcopy_mosaic_hastraits
from scipy import sparse as sp
import tvb.basic.neotraits.api as t
from tvb.datatypes.patterns import SpatioTemporalPattern

from .cvar_utils import resolve_target_cvar


class Stim(t.HasTraits):
    """External stimulus injected into a mosaic subnetwork.

    :class:`Stim` wraps a :class:`~tvb.datatypes.patterns.SpatioTemporalPattern` and
    delivers it to a target subnetwork through the same interface used by projections.
    It must be configured before use by calling :meth:`configure`.

    Attributes
    ----------
    stimulus : SpatioTemporalPattern
        Spatiotemporal pattern defining the waveform (e.g., ``StimuliRegion``).
    target : Subnetwork
        Target subnetwork that receives the stimulus.
    target_cvar : ndarray of int
        Integer indices of the target coupling variables that receive the
        stimulus.  String names are resolved to indices in ``__init__``.
    projection_scale : float
        Global scaling factor applied to the stimulus signal.
    weights : scipy.sparse.csr_matrix or None
        Spatial weights matrix of shape ``(n_nodes, n_nodes)``.  When
        ``None`` the raw stimulus output is used without spatial weighting.
        Default: ``None`` (``StimuliRegion`` carries its own spatial pattern).
    dt : float
        Integration time step in milliseconds.  Set from ``target.scheme.dt``
        during :meth:`configure`.
    time : ndarray
        Time vector used by the stimulus pattern; populated by :meth:`configure`.

    See Also
    --------
    stimulus_utils.create_stimulus : Convenience factory for building a :class:`Stim`.
    """

    stimulus = t.Attr(field_type=SpatioTemporalPattern, required=False, default=None)
    target = t.Attr(field_type=t.HasTraits, required=False, default=None)
    target_cvar = t.NArray(dtype=np.int_, required=False, default=None)
    projection_scale = t.Float(default=1.0)
    weights = t.Attr(field_type=sp.csr_matrix, required=False, default=None)
    dt = t.Float(required=False, default=None)
    time = t.NArray(required=False, default=None)

    def __deepcopy__(self, memodict=None):
        copied = _deepcopy_mosaic_hastraits(self, memodict)
        memo = {} if memodict is None else memodict
        if hasattr(self, "_target_cvar_unresolved"):
            copied._target_cvar_unresolved = copy.deepcopy(self._target_cvar_unresolved, memo)
        return copied

    def __init__(self, **kwargs):
        # Resolve cvar names to indices BEFORE calling super().__init__()
        # to avoid type validation errors with string cvar names
        target_cvar_input = kwargs.pop("target_cvar", None)
        target_subnet = kwargs.get("target")

        if target_cvar_input is not None:
            if isinstance(target_cvar_input, str) or (
                isinstance(target_cvar_input, (list, tuple, np.ndarray))
                and len(target_cvar_input) > 0
                and isinstance(target_cvar_input[0], str)
            ):
                # Resolve names to indices
                if target_subnet is None:
                    raise ValueError(
                        "target must be provided to resolve cvar names"
                    )
                target_cvar_resolved = resolve_target_cvar(
                    target_subnet.model, target_cvar_input
                )
            else:
                # Already indices
                target_cvar_resolved = np.atleast_1d(target_cvar_input)

            kwargs["target_cvar"] = target_cvar_resolved

        super().__init__(**kwargs)

        if self.target is not None:
            from .subnetwork import Subnetwork

            if not isinstance(self.target, Subnetwork):
                raise TypeError(
                    f"Stim.target must be a Subnetwork, got {type(self.target)}"
                )

        # Ensure target_cvar is an array when set
        if self.target_cvar is not None:
            self.target_cvar = np.atleast_1d(self.target_cvar)

        # Validate weights is CSR and correct shape
        if self.weights is not None:
            if not isinstance(self.weights, sp.csr_matrix):
                raise TypeError(
                    f"Weights must be provided as a scipy.sparse.csr_matrix, got {type(self.weights)}"
                )
            if self.target is not None and self.weights.shape != (
                self.target.nnodes,
                self.target.nnodes,
            ):
                raise ValueError(
                    f"Weights shape {self.weights.shape} must match target nodes "
                    f"({self.target.nnodes}, {self.target.nnodes})"
                )

    def configure(self, simulation_length: float):
        """Configure the time vector and spatial pattern for the given simulation length.

        Sets ``self.dt`` from the target subnetwork's integrator, builds the
        time vector ``self.time``, and calls ``configure_time`` (and, when
        present, ``configure_space``) on the underlying :attr:`stimulus` pattern
        so it is ready for evaluation.

        Parameters
        ----------
        simulation_length : float
            Total simulation duration in milliseconds.
        """
        from .subnetwork import Subnetwork

        if self.target is None:
            raise ValueError("Stim.target must be set before configure().")
        if not isinstance(self.target, Subnetwork):
            raise TypeError(
                f"Stim.target must be a Subnetwork, got {type(self.target)}"
            )
        if self.stimulus is None:
            raise ValueError("Stim.stimulus must be set before configure().")
        if self.weights is not None and self.weights.shape != (
            self.target.nnodes,
            self.target.nnodes,
        ):
            raise ValueError(
                f"Weights shape {self.weights.shape} must match target nodes "
                f"({self.target.nnodes}, {self.target.nnodes})"
            )

        # Set dt from target's scheme
        self.dt = self.target.scheme.dt

        # Create time vector matching ceil(simulation_length / dt) simulation steps
        n_steps = int(math.ceil(simulation_length / self.dt))
        self.time = np.arange(0, n_steps + 1, dtype=np.float64) * self.dt

        # Configure temporal pattern
        if hasattr(self.stimulus, "configure_time"):
            self.stimulus.configure_time(self.time.reshape((1, -1)))

        # Configure spatial pattern if needed (e.g., StimuliRegion)
        if hasattr(self.stimulus, "configure_space"):
            # StimuliRegion needs configure_space called to set up spatial pattern
            self.stimulus.configure_space()

    def _align_stimulus_spatial_pattern(
        self, temporal_value: np.ndarray, n_nodes: int
    ) -> np.ndarray:
        """Align evaluated stimulus spatial axis to ``n_nodes`` (surface pad or ROI slice)."""
        from tvb.datatypes import patterns

        n_stim = temporal_value.shape[0]
        if n_stim == n_nodes:
            return temporal_value

        if isinstance(self.stimulus, patterns.StimuliSurface) and n_stim < n_nodes:
            n_verts = int(getattr(self.target, "n_vertices", 0) or 0)
            pat_surf = getattr(self.stimulus, "surface", None)
            pat_n_verts = int(getattr(pat_surf, "number_of_vertices", 0) or 0)
            if n_stim == n_verts or n_stim == pat_n_verts:
                padded = np.zeros(
                    (n_nodes,) + temporal_value.shape[1:], dtype=temporal_value.dtype
                )
                padded[:n_stim] = temporal_value
                return padded

        node_indices = getattr(self.target, "node_indices", None)
        node_idx_arr = (
            np.asarray(node_indices, dtype=np.intp).ravel()
            if node_indices is not None
            else None
        )
        if (
            node_idx_arr is not None
            and n_stim > n_nodes
            and node_idx_arr.size == n_nodes
            and int(np.min(node_idx_arr)) >= 0
            and int(np.max(node_idx_arr)) < n_stim
        ):
            return temporal_value[node_idx_arr, :]

        raise ValueError(
            f"Stimulus spatial size {n_stim} != n_nodes ({n_nodes}) "
            "for target subnetwork; set matching node_indices to slice a "
            "full-connectome stimulus."
        )

    def get_coupling(self, step: int) -> np.ndarray:
        """Evaluate the stimulus at the given step and return the coupling contribution.

        Calls ``stimulus(temporal_indices=step)`` to obtain the spatial pattern
        at the current simulation step, optionally applies the sparse
        :attr:`weights` matrix, scales by :attr:`projection_scale`, and
        broadcasts the result to the expected coupling shape.

        Parameters
        ----------
        step : int
            Current simulation step index (0-based).

        Returns
        -------
        ndarray of shape (n_cvar, n_nodes, n_modes)
            Coupling contribution to add to the target subnetwork's coupling
            buffer.  ``n_cvar`` equals ``len(self.target_cvar)``.
        """
        # Get current time (informational only: the pattern is evaluated
        # by ``temporal_indices`` below, so this value is not used.
        # ``dt`` is set by :meth:`configure`; an unconfigured stimulus
        # evaluates by index all the same, so a missing dt must not crash.)
        t = step * self.dt if self.dt is not None else 0.0

        # Evaluate temporal pattern at current time
        # Stimulus(temporal_indices=step) returns spatial pattern at that time
        temporal_value = self.stimulus(temporal_indices=step)

        n_cvar = len(self.target_cvar)
        n_nodes = self.target.nnodes
        temporal_value = self._align_stimulus_spatial_pattern(temporal_value, n_nodes)

        # Apply spatial weights and projection scale
        if self.weights is None:
            scaled_value = self.projection_scale * temporal_value
        else:
            # weights: (n_nodes, n_nodes) @ temporal_value: (n_nodes, 1) -> (n_nodes, 1)
            scaled_value = self.projection_scale * (self.weights @ temporal_value)

        # Tile scaled_value (n_nodes, 1) to (n_cvar, n_nodes, 1)
        coupling = np.tile(scaled_value, (n_cvar, 1, 1))

        return coupling

    def _stim_visual_details(self, stim_pat, pat_name, tgt_name, target_cvar):
        from tvb.basic.repr_html import format_value, peek_trait

        details = {}
        if pat_name:
            details["pattern"] = pat_name
        temporal = peek_trait(stim_pat, "temporal") if stim_pat is not None else None
        if temporal is not None:
            details["temporal"] = temporal.__name__ if isinstance(temporal, type) else type(temporal).__name__
        if tgt_name:
            details["target"] = tgt_name
        if target_cvar is not None:
            details["target_cvar"] = format_value(target_cvar)
        details["projection_scale"] = format_value(peek_trait(self, "projection_scale", 1.0))
        weights = peek_trait(self, "weights")
        if weights is not None:
            details["weights"] = format_value(weights)
        dt = peek_trait(self, "dt")
        if dt is not None:
            details["dt"] = f"{format_value(dt)} ms"
        return details

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, format_value, peek_trait

        stim_pat = peek_trait(self, "stimulus")
        pat_name = type(stim_pat).__name__ if stim_pat is not None else None
        title = f"Stim({pat_name})" if pat_name else "Stim"
        status = ("ready", "Configured") if peek_trait(self, "time") is not None else ("unready", "Unconfigured")

        tgt = peek_trait(self, "target")
        tgt_name = peek_trait(tgt, "name") if tgt is not None else None
        target_cvar = peek_trait(self, "target_cvar")
        subtitle = None
        if tgt_name:
            subtitle = f"\u2192 {tgt_name}[{format_value(target_cvar)}]" if target_cvar is not None else f"\u2192 {tgt_name}"

        return VisualBlock(
            "single",
            (),
            names=title,
            subtitles=subtitle,
            details=self._stim_visual_details(stim_pat, pat_name, tgt_name, target_cvar),
            status=status,
        )
