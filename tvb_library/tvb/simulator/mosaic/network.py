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
Network container for mosaic model

A ``NetworkSet`` collects subnetworks and the projections that couple them,
forming a complete mosaic model.  At each simulation step the network:

1. Reads delayed afferent states from projection history buffers (``cfun``).
2. Delegates integration to each subnetwork (``Subnetwork.step``).
3. Writes the post-integration states back to the projection buffers.

The ``States`` namedtuple provides attribute-style access to per-subnetwork
state arrays so that code such as ``xs.cortex`` is readable throughout the
framework.
"""

from __future__ import annotations

import collections
import numpy as np
import scipy.sparse as sp
import tvb.basic.neotraits.api as t
from tvb.simulator.integrators import IntegratorStochastic
from tvb.simulator.monitors import Monitor
from .subnetwork import Subnetwork
from .inter_projection import InterProjection
from .intra_projection import IntraProjection
from .base_projection import BaseProjection, _deepcopy_mosaic_hastraits
from .coupling import from_classic_coupling
from .cvar_utils import model_coupling_slot_count
from .recorder import Recorder
from .local_projection import (
    pool_surface_to_rois,
    broadcast_rois_to_surface,
)
from . import projection_utils


_COUPLING_SWEEP_ALIASES = (
    "coupling_a",
    "coupling_b",
    "coupling_scale",
    "conduction_speed",
    "cv",
    "midpoint",
    "scale",
    "sigma",
)

_COUPLING_SWEEP_ALIAS_ATTR = {
    "coupling_a": "a",
    "coupling_b": "b",
    "coupling_scale": "a",
    "conduction_speed": "cv",
    "cv": "cv",
    "midpoint": "midpoint",
    "scale": "a",
    "sigma": "sigma",
}

_CFUN_SWEEP_ATTRS = {
    "Linear": ("a", "b"),
    "Scaling": ("a",),
    "Sigmoidal": ("a", "sigma", "midpoint", "cmin", "cmax"),
    "SigmoidalJansenRit": ("a", "e0", "r", "v0", "cmin", "cmax", "midpoint"),
    "Kuramoto": ("a",),
    "Difference": ("a",),
    "HyperbolicTangent": ("a", "midpoint", "sigma", "b"),
    "PreSigmoidal": ("H", "Q", "G", "P", "theta"),
}

# Structural model parameters that change cvar/nvar/n_modes/topology shape
# and cannot be swept in-place (mirrors SweepParamClass.Structural without
# importing any compiled backend).
_STRUCTURAL_MODEL_SWEEP_PARAMS = {
    "Hopfield": frozenset({"dynamic"}),
    "ReducedSetFitzHughNagumo": frozenset({"number_of_modes", "nu", "nv"}),
    "ReducedSetHindmarshRose": frozenset({"number_of_modes", "nu", "nv"}),
}


class NetworkSet(t.HasTraits):
    """A collection of subnetworks and their projections.

    A NetworkSet represents a complete mosaic model by collecting subnetworks
    and defining how they interact through projections.

    Attributes
    ----------
    subnets : list
        List of subnetworks
    projections : list
        List of projections between subnetworks
    States : namedtuple
        Named tuple class for accessing subnetwork states
    """

    subnets: [Subnetwork] = t.List(of=Subnetwork)
    projections: [BaseProjection] = t.List(of=BaseProjection)
    # NOTE dynamically generated namedtuple based on subnetworks
    States: collections.namedtuple = None
    # TODO consider typing this as a tuple[ndarray[float]]?

    def __deepcopy__(self, memodict=None):
        copied = _deepcopy_mosaic_hastraits(self, memodict)
        copied._rebuild_states()
        return copied

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._rebuild_states()

    def _rebuild_states(self):
        """Build or refresh the dynamic ``States`` namedtuple from ``self.subnets``."""
        subnets = getattr(self, "subnets", None) or ()
        names = []
        for sn in subnets:
            name = getattr(sn, "name", None)
            if not name:
                self.States = None
                return
            names.append(name)
        self.States = collections.namedtuple("States", names)
        self.States.shape = property(lambda self: [_.shape for _ in self])

    def _ensure_states(self):
        """Ensure ``self.States`` matches the current ``self.subnets`` names."""
        subnets = getattr(self, "subnets", None) or ()
        expected = tuple(getattr(sn, "name", None) for sn in subnets)
        if any(not n for n in expected):
            raise ValueError(
                "All subnetworks must have a non-empty name before building States."
            )
        if self.States is None or getattr(self.States, "_fields", None) != expected:
            self._rebuild_states()

    @staticmethod
    def _is_roi_source(p: InterProjection) -> bool:
        """Return True if an InterProjection reads ROI-pooled state from a surface source."""
        src = p.source
        return (
            src.surface_region_mapping is not None
            and src.n_rois > 0
            and src.n_rois != src.nnodes
            and p.weights.shape[1] == src.n_rois
        )

    @staticmethod
    def _is_roi_target(p: InterProjection) -> bool:
        """Return True if an InterProjection writes ROI-space coupling to a surface target."""
        tgt = p.target
        return (
            tgt.surface_region_mapping is not None
            and tgt.n_rois > 0
            and tgt.n_rois != tgt.nnodes
            and p.weights.shape[0] == tgt.n_rois
        )

    def _configure_inter_projection(self, p: InterProjection):
        """Configure an InterProjection buffer in ROI space or node space as appropriate."""
        if self._is_roi_source(p) and p.source and p.source.model:
            p._ensure_mode_map()
            BaseProjection.configure(p)
            p.configure_buffer(
                p.source.model.nvar,
                p.source.n_rois,
                p.source.model.number_of_modes,
            )
        else:
            p.configure()

    def configure(self):
        """Configure all inter-subnetwork projections within the network set."""
        self._rebuild_states()
        for p in self.projections:  # These are InterProjection instances
            if isinstance(p, IntraProjection):
                continue
            self._configure_inter_projection(p)
        return self

    def _is_merged_mode(self) -> bool:
        """Return True when global monitor output should use connectome ordering.

        Merged mode is active when every subnetwork has ``node_indices`` set
        *and* all subnetworks expose the same number of variables of interest.
        In this mode ``observe(flat=True)`` places each subnetwork's output at
        its original connectome positions instead of concatenating.
        """
        if not all(sn.node_indices is not None for sn in self.subnets):
            return False
        voi_counts = [len(sn.model.variables_of_interest) for sn in self.subnets]
        return len(set(voi_counts)) == 1

    def zero_states(self, initial_states: list[np.ndarray] = None) -> States:
        """Create zero states or use provided initial states for all subnetworks.

        Parameters
        ----------
        initial_states : list[np.ndarray], optional
            A list of initial state arrays, one for each subnetwork.
            If None, zero states are created.

        Returns
        -------
        States
            Named tuple containing initial states for each subnetwork
        """
        self._ensure_states()
        if initial_states is not None:
            if len(initial_states) != len(self.subnets):
                raise ValueError(
                    f"Number of initial_states ({len(initial_states)}) "
                    f"must match number of subnetworks ({len(self.subnets)})."
                )
            # Ensure each initial_state has the correct shape for its subnetwork
            for i, sn in enumerate(self.subnets):
                expected_shape = (sn.model.nvar,) + sn.var_shape
                if initial_states[i].shape != expected_shape:
                    raise ValueError(
                        f"Initial state for subnetwork '{sn.name}' has shape {initial_states[i].shape}, "
                        f"expected {expected_shape}."
                    )
            return self.States(*initial_states)
        else:
            return self.States(*[_.zero_states() for _ in self.subnets])

    def zero_cvars(self) -> States:
        """Create zero coupling variables for all subnetworks.

        Returns
        -------
        States
            Named tuple containing zero coupling variables for each subnetwork
        """
        self._ensure_states()
        return self.States(*[_.zero_cvars() for _ in self.subnets])

    def random_states(self, rng=None) -> States:
        """Draw random initial conditions for all subnetworks from state variable ranges.

        Delegates to :meth:`~tvb.simulator.mosaic.Subnetwork.random_states`
        for each subnetwork, passing the same ``rng`` instance so a single
        seeded generator produces a reproducible, fully-determined initial
        condition across the whole network.

        Parameters
        ----------
        rng : numpy.random.RandomState or None
            Random number generator.  When *None* the module-level
            ``numpy.random`` is used.

        Returns
        -------
        States
            Named tuple of per-subnetwork initial state arrays, each with
            shape ``(nvar, nnodes, modes)`` drawn from
            ``model.state_variable_range``.
        """
        self._ensure_states()
        return self.States(*[sn.random_states(rng) for sn in self.subnets])

    def observe(self, states: States, flat=False) -> np.ndarray:
        """Compute observations across all subnetworks.

        Parameters
        ----------
        states : States
            Current states of all subnetworks
        flat : bool
            If True, flatten observations into a single array

        Returns
        -------
        ndarray
            Array of observations. When flat=True, returns shape (total_vois, total_nodes, total_modes)
            where subnetwork observations are properly positioned.
        """
        self._ensure_states()
        obs = self.States(
            *[
                sn.model.observe(x).sum(axis=-1)[..., None]
                for sn, x in zip(self.subnets, states)
            ]
        )
        if flat:
            if not self.subnets:
                return np.empty((0, 0, 0))
            total_modes = 1
            if self._is_merged_mode():
                # All subnets carry node_indices and share the same VOI count:
                # place each subnet's observations at its original connectome
                # positions rather than concatenating.
                n_vois = len(self.subnets[0].model.variables_of_interest)
                total_nodes = (
                    max(
                        int(ix)
                        for sn in self.subnets
                        for ix in sn.node_indices
                    )
                    + 1
                )
                result = np.zeros((n_vois, total_nodes, total_modes))
                for sn, ob in zip(self.subnets, obs):
                    result[:, sn.node_indices, :] = ob
            else:
                # Legacy path: stack VOIs and concatenate nodes in subnetwork order.
                total_vois = sum(
                    [len(sn.model.variables_of_interest) for sn in self.subnets]
                )
                total_nodes = sum([sn.nnodes for sn in self.subnets])
                result = np.zeros((total_vois, total_nodes, total_modes))
                voi_offset = 0
                node_offset = 0
                for sn, ob in zip(self.subnets, obs):
                    n_vois = ob.shape[0]
                    n_nodes = ob.shape[1]
                    n_modes = ob.shape[2]
                    result[
                        voi_offset : voi_offset + n_vois,
                        node_offset : node_offset + n_nodes,
                        :n_modes,
                    ] = ob
                    voi_offset += n_vois
                    node_offset += n_nodes
            obs = result
        return obs

    def init_projection_buffers(self, xs: States):
        """Initialize all projection history buffers with initial state.

        Fills the history buffers so that early delay lookups return the
        initial state rather than zeros, matching classic TVB behavior.
        For projections whose source operates in ROI space over a surface
        subnetwork, the initial state is pooled via :func:`pool_surface_to_rois`.

        Parameters
        ----------
        xs : States
            Initial states of all subnetworks.
        """
        # Initialize inter-projection buffers
        pooled_cache = {}
        for p in self.projections:
            if isinstance(p, IntraProjection):
                continue
            src = getattr(xs, p.source.name)
            if self._is_roi_source(p):
                if (
                    p._history_buffer is None
                    or p._history_buffer.shape[1] != p.source.n_rois
                ):
                    self._configure_inter_projection(p)
                if p.source.name not in pooled_cache:
                    pooled_cache[p.source.name] = pool_surface_to_rois(
                        src, p.source.surface_region_mapping, p.source.n_rois
                    )
                src = pooled_cache[p.source.name]
            for t in range(p._horizon):
                p.update_buffer(src, t)

        # Initialize intra-projection buffers
        for sn, x in zip(self.subnets, xs):
            sn.init_projection_buffers(x)

    def cfun(self, step: int, eff: States) -> States:
        """Compute coupling inputs for all subnetworks from projection buffers.

        Reads delayed afferent states from each inter-projection's history
        buffer and accumulates them into per-subnetwork coupling arrays.

        Note that ``eff`` (the current states) is accepted for API symmetry but
        is not used here for delayed source lookups: coupling is read
        exclusively from the pre-filled history buffers so that delays are
        honoured correctly.  However, ``eff`` is forwarded as ``x_i`` to
        projections so that coupling functions like ``Difference`` and
        ``Kuramoto`` can compute expressions that depend on both source and
        target activity.

        Parameters
        ----------
        step : int
            Current simulation step index.  Used to look up the correct
            position in each projection's delay buffer.
        eff : States
            Current states of all subnetworks.  Not used for delayed source
            lookups (those come from history buffers).  Forwarded to
            projections as ``x_i`` when the coupling function needs target
            state.

        Returns
        -------
        States
            Named tuple of coupling variable arrays, one per subnetwork.
            Each array has shape ``(ncvar, nnodes, modes)`` and includes
            contributions from inter-projections.
        """
        aff = self.zero_cvars()
        pooled_tgt_state_cache = {}

        # Process inter-projections (skip intra-projections)
        # Apply projections using buffers from previous state.
        # Buffer updates happen AFTER integration in step() to match classic TVB.
        for p in self.projections:
            if isinstance(p, IntraProjection):
                continue
            tgt = getattr(aff, p.target.name)
            x_i = getattr(eff, p.target.name)
            if self._is_roi_target(p):
                tgt_sn = p.target
                if tgt_sn.name not in pooled_tgt_state_cache:
                    pooled_tgt_state_cache[tgt_sn.name] = pool_surface_to_rois(
                        x_i, tgt_sn.surface_region_mapping, tgt_sn.n_rois
                    )
                x_i_roi = pooled_tgt_state_cache[tgt_sn.name]
                tgt_roi = np.zeros(
                    (
                        tgt_sn.model.cvar.size,
                        tgt_sn.n_rois,
                        tgt_sn.model.number_of_modes,
                    ),
                    dtype=tgt.dtype,
                )
                p.apply(tgt_roi, step, x_i=x_i_roi)
                tgt += broadcast_rois_to_surface(
                    tgt_roi, tgt_sn.surface_region_mapping
                )
            else:
                p.apply(tgt, step, x_i=x_i)

        return aff

    def step(self, step, xs: States) -> States:
        """Advance the entire network by one integration time step.

        Computes inter-subnetwork coupling via ``cfun``, delegates integration
        to each ``Subnetwork.step``, and then updates all projection history
        buffers with the freshly computed states so that subsequent delay
        lookups return correct values.

        Parameters
        ----------
        step : int
            Current simulation step index (1-based, as passed by
            ``Simulator.run``).
        xs : States
            Named tuple of current state arrays, one per subnetwork.
            Each array has shape ``(nvar, nnodes, modes)``.

        Returns
        -------
        States
            Named tuple of next-step state arrays with the same structure
            as ``xs``.
        """
        cs = self.cfun(step, xs)
        nxs = self.zero_states()
        for sn, nx, x, c in zip(self.subnets, nxs, xs, cs):
            nx[:] = sn.step(step, x, c)

        # Update all projection buffers with the NEW (post-integration) states,
        # matching classic TVB which stores state after integration.
        self._update_projection_buffers(step, nxs)

        return nxs

    def _update_projection_buffers(self, step: int, nxs: States):
        """Update all projection history buffers with post-integration states."""
        # Update inter-projection buffers
        pooled_cache = {}
        for p in self.projections:
            if isinstance(p, IntraProjection):
                continue
            src = getattr(nxs, p.source.name)
            if self._is_roi_source(p):
                if p.source.name not in pooled_cache:
                    pooled_cache[p.source.name] = pool_surface_to_rois(
                        src, p.source.surface_region_mapping, p.source.n_rois
                    )
                src = pooled_cache[p.source.name]
            p.update_buffer(src, step)

        # Update intra-projection buffers
        for sn, nx in zip(self.subnets, nxs):
            sn.update_projection_buffers(step, nx)

    def add_projection(
        self, source_name, target_name, source_cvar, target_cvar, **kwargs
    ):
        """Add a projection between subnetworks by name.

        Convenience method to avoid looking up subnetwork objects manually.

        Parameters
        ----------
        source_name : str
            Name of source subnetwork.
        target_name : str
            Name of target subnetwork.
        source_cvar : str or list of str or ndarray of int
            Coupling variables in source (can use names now!).
        target_cvar : str or list of str or ndarray of int
            Coupling variables in target (can use names now!).
        **kwargs : dict
            Additional arguments passed to create_inter_projection.
            Can include connectivity, weights, lengths, cv, dt, scale, etc.

        Returns
        -------
        InterProjection
            The created and configured projection.

        Examples
        --------
        >>> nets.add_projection(
        ...     source_name='cortex',
        ...     target_name='thalamus',
        ...     source_cvar='y0',      # Named cvar!
        ...     target_cvar='V1',      # Named cvar!
        ...     connectivity=conn,
        ...     source_indices=[0, 1, 2],
        ...     target_indices=[3, 4, 5],
        ... )
        """
        # Look up source and target subnetworks by name
        source_subnets = [sn for sn in self.subnets if sn.name == source_name]
        target_subnets = [sn for sn in self.subnets if sn.name == target_name]

        if not source_subnets:
            raise ValueError(
                f"Source subnetwork '{source_name}' not found. "
                f"Available: {[sn.name for sn in self.subnets]}"
            )
        if not target_subnets:
            raise ValueError(
                f"Target subnetwork '{target_name}' not found. "
                f"Available: {[sn.name for sn in self.subnets]}"
            )

        if len(source_subnets) > 1:
            raise ValueError(f"Multiple subnetworks named '{source_name}' found")
        if len(target_subnets) > 1:
            raise ValueError(f"Multiple subnetworks named '{target_name}' found")

        source = source_subnets[0]
        target = target_subnets[0]

        # Create projection using factory function
        proj = projection_utils.create_inter_projection(
            source_subnet=source,
            target_subnet=target,
            source_cvar=source_cvar,
            target_cvar=target_cvar,
            **kwargs,
        )

        # Add to projections list
        if isinstance(self.projections, tuple):
            self.projections = list(self.projections)
        self.projections.append(proj)

        # Auto-configure the projection
        self._configure_inter_projection(proj)

        return proj

    def add_projection_from_connectivity(
        self, source_name, target_name, connectivity, source_cvar, target_cvar, **kwargs
    ):
        """Add a projection using global connectivity data.

        Similar to add_projection, but explicitly uses a connectivity object.
        Useful when you have a full brain connectivity and want to
        create projections between specific regions.

        Parameters
        ----------
        source_name : str
            Name of source subnetwork.
        target_name : str
            Name of target subnetwork.
        connectivity : Connectivity
            Global connectivity matrix containing region information.
        source_cvar : str or list of str or ndarray of int
            Coupling variables in source (can use names now!).
        target_cvar : str or list of str or ndarray of int
            Coupling variables in target (can use names now!).
        **kwargs : dict
            Additional arguments including source_indices and target_indices.

        Returns
        -------
        InterProjection
            The created and configured projection.

        Examples
        --------
        >>> # Cortex to thalamus using global connectivity
        >>> nets.add_projection_from_connectivity(
        ...     source_name='cortex',
        ...     target_name='thalamus',
        ...     connectivity=global_conn,
        ...     source_cvar='y0',
        ...     target_cvar='V1',
        ...     source_indices=[0, 1, 2, 3],
        ...     target_indices=[4, 5, 6, 7],
        ...     scale=1e-4,
        ... )
        """
        # Add connectivity to kwargs for the factory function
        kwargs["connectivity"] = connectivity

        # Use the regular add_projection method
        return self.add_projection(
            source_name=source_name,
            target_name=target_name,
            source_cvar=source_cvar,
            target_cvar=target_cvar,
            **kwargs,
        )

    @staticmethod
    def _validate_node_indices(raw_indices, n_regions: int, subnet_name: str) -> np.ndarray:
        """Validate 1-D integer region indices in ``[0, n_regions)``."""
        if raw_indices is None:
            raise ValueError(
                f"Subnetwork '{subnet_name}' must provide node_indices."
            )
        arr = np.asarray(raw_indices)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(
                f"Subnetwork '{subnet_name}' node_indices must be a non-empty 1-D sequence, "
                f"got shape {arr.shape}."
            )
        if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"Subnetwork '{subnet_name}' node_indices must have integer dtype, "
                f"got {arr.dtype}."
            )
        idx = arr.astype(np.int64)
        if int(idx.min()) < 0 or int(idx.max()) >= n_regions:
            raise ValueError(
                f"Subnetwork '{subnet_name}' node_indices must lie in [0, {n_regions}), "
                f"got range [{int(idx.min())}, {int(idx.max())}]."
            )
        if len(np.unique(idx)) != len(idx):
            raise ValueError(
                f"Subnetwork '{subnet_name}' node_indices contains duplicate indices."
            )
        return idx

    @staticmethod
    def _resolve_coupling_spec(spec, key):
        """Resolve a global or keyed coupling spec, converting classic couplings."""
        if spec is None:
            return None
        if isinstance(spec, dict):
            candidates = [key]
            if isinstance(key, tuple) and len(key) == 2:
                src_name, tgt_name = key
                candidates.extend([
                    f"{src_name}_to_{tgt_name}",
                    f"{src_name}->{tgt_name}",
                ])
            chosen = None
            for cand in candidates:
                if cand in spec:
                    chosen = spec[cand]
                    break
            return from_classic_coupling(chosen)
        return from_classic_coupling(spec)

    @staticmethod
    def _default_projection_cvars(src_model, tgt_model, cfun):
        """Derive compatible default ``(source_cvar, target_cvar)`` arrays."""
        raw_src_cvar = np.asarray(src_model.cvar, dtype=np.int_).copy()
        if getattr(cfun, "n_cvar_in", 1) == 2 and len(raw_src_cvar) == 2:
            return raw_src_cvar, np.array([0], dtype=np.int_)
        n_src_slots = model_coupling_slot_count(src_model)
        n_tgt_slots = model_coupling_slot_count(tgt_model)
        src_cvar = raw_src_cvar[:n_src_slots]
        if len(src_cvar) == n_tgt_slots:
            tgt_cvar = np.arange(n_tgt_slots, dtype=np.int_)
        else:
            tgt_cvar = np.array([0], dtype=np.int_)
        return src_cvar, tgt_cvar

    @classmethod
    def _build_subnet_from_entry(cls, entry, n_regions: int) -> Subnetwork:
        """Normalize and validate one ``from_connectivity`` subnetwork entry."""
        if isinstance(entry, Subnetwork):
            sn = entry
            name = getattr(sn, "name", None)
            if not name:
                raise ValueError("Every Subnetwork must have a non-empty name.")
            if getattr(sn, "model", None) is None or getattr(sn, "scheme", None) is None:
                raise ValueError(
                    f"Subnetwork '{name}' must have both model and scheme set."
                )
            idx = cls._validate_node_indices(
                getattr(sn, "node_indices", None), n_regions, name
            )
            if sn.nnodes == 0:
                sn.nnodes = len(idx)
            elif sn.nnodes != len(idx):
                raise ValueError(
                    f"Subnetwork '{name}': nnodes={sn.nnodes} does not match "
                    f"len(node_indices)={len(idx)}."
                )
            sn.node_indices = idx
            sn.model.configure()
            return sn

        if not isinstance(entry, dict):
            raise TypeError(
                f"subnetworks entries must be Subnetwork or dict, got {type(entry)}"
            )

        missing = [
            k for k in ("name", "node_indices", "model", "scheme")
            if k not in entry or entry[k] is None
        ]
        if missing:
            raise ValueError(f"Subnetwork dict missing required keys: {missing}")

        name = str(entry["name"])
        if not name:
            raise ValueError("Subnetwork dict 'name' must be non-empty.")

        idx = cls._validate_node_indices(entry["node_indices"], n_regions, name)
        if "nnodes" in entry and entry["nnodes"] is not None:
            if int(entry["nnodes"]) != len(idx):
                raise ValueError(
                    f"Subnetwork '{name}': nnodes={entry['nnodes']} does not match "
                    f"len(node_indices)={len(idx)}."
                )

        sn_kwargs = {
            "name": name,
            "model": entry["model"],
            "scheme": entry["scheme"],
            "nnodes": len(idx),
            "node_indices": idx,
        }
        for opt_key in (
            "local_connectivity",
            "surface_region_mapping",
            "n_rois",
            "n_vertices",
        ):
            if opt_key in entry and entry[opt_key] is not None:
                sn_kwargs[opt_key] = entry[opt_key]
        if "projections" in entry and entry["projections"] is not None:
            sn_kwargs["projections"] = list(entry["projections"])
        if "stimuli" in entry and entry["stimuli"] is not None:
            sn_kwargs["stimuli"] = list(entry["stimuli"])

        sn = Subnetwork(**sn_kwargs)
        sn.model.configure()
        sn.scheme.configure()
        for stim in sn.stimuli:
            if getattr(stim, "target", None) is None:
                stim.target = sn
        if "monitors" in entry and entry["monitors"] is not None:
            for mon in entry["monitors"]:
                if isinstance(mon, Recorder):
                    if isinstance(sn.monitors, tuple):
                        sn.monitors = []
                    sn.monitors.append(mon)
                elif isinstance(mon, Monitor):
                    sn.add_monitor(mon)
                else:
                    raise TypeError(
                        f"Subnetwork '{name}' monitor entries must be Monitor or Recorder, "
                        f"got {type(mon)}"
                    )
        return sn

    @staticmethod
    def _slice_connectivity_csr(
        connectivity,
        src_sn: Subnetwork,
        tgt_sn: Subnetwork,
        explicit_w=None,
        explicit_l=None,
    ):
        """Slice ``connectivity`` into CSR ``(weights, lengths)`` in ``[tgt, src]`` order."""
        subset = projection_utils.extract_connectivity_subset(
            connectivity,
            src_sn.node_indices,
            tgt_sn.node_indices,
            use_weights=(explicit_w is None),
            use_lengths=(explicit_l is None),
        )
        w_csr = explicit_w if explicit_w is not None else subset["weights"]
        l_csr = explicit_l if explicit_l is not None else subset["lengths"]
        if not isinstance(w_csr, sp.csr_matrix):
            w_csr = sp.csr_matrix(w_csr)
        if not isinstance(l_csr, sp.csr_matrix):
            l_csr = sp.csr_matrix(l_csr)
        w_csr.eliminate_zeros()
        return w_csr, l_csr

    @staticmethod
    def _append_intra_projection(sn: Subnetwork, proj: IntraProjection):
        """Append an ``IntraProjection`` to ``sn.projections``, converting tuple defaults."""
        if isinstance(sn.projections, tuple):
            sn.projections = []
        sn.projections.append(proj)

    @classmethod
    def _build_default_connectivity_projections(
        cls,
        connectivity,
        subnets: list,
        conduction_speed: float,
        intra_coupling,
        inter_coupling,
    ) -> list:
        """Create intra- and inter-subnetwork projections for all non-empty blocks."""
        inter_projections = []
        for sn in subnets:
            w_csr, l_csr = cls._slice_connectivity_csr(connectivity, sn, sn)
            if w_csr.nnz == 0:
                continue
            cfun = cls._resolve_coupling_spec(intra_coupling, sn.name)
            src_cvar, tgt_cvar = cls._default_projection_cvars(sn.model, sn.model, cfun)
            proj = projection_utils.create_intra_projection(
                subnet=sn,
                source_cvar=src_cvar,
                target_cvar=tgt_cvar,
                weights=w_csr,
                lengths=l_csr,
                cv=conduction_speed,
                dt=sn.scheme.dt,
                coupling=cfun,
            )
            cls._append_intra_projection(sn, proj)

        for src_sn in subnets:
            for tgt_sn in subnets:
                if src_sn is tgt_sn:
                    continue
                w_csr, l_csr = cls._slice_connectivity_csr(connectivity, src_sn, tgt_sn)
                if w_csr.nnz == 0:
                    continue
                cfun = cls._resolve_coupling_spec(
                    inter_coupling, (src_sn.name, tgt_sn.name)
                )
                src_cvar, tgt_cvar = cls._default_projection_cvars(
                    src_sn.model, tgt_sn.model, cfun
                )
                proj = projection_utils.create_inter_projection(
                    source_subnet=src_sn,
                    target_subnet=tgt_sn,
                    source_cvar=src_cvar,
                    target_cvar=tgt_cvar,
                    weights=w_csr,
                    lengths=l_csr,
                    cv=conduction_speed,
                    dt=src_sn.scheme.dt,
                    coupling=cfun,
                )
                inter_projections.append(proj)
        return inter_projections

    @classmethod
    def _build_explicit_connectivity_projections(
        cls,
        connectivity,
        subnet_by_name: dict,
        projections,
        conduction_speed: float,
        intra_coupling,
        inter_coupling,
    ) -> list:
        """Create intra- and inter-subnetwork projections from explicit ``projections`` specs."""
        def _resolve_sn(ref, role: str) -> Subnetwork:
            if isinstance(ref, Subnetwork):
                if ref.name not in subnet_by_name or subnet_by_name[ref.name] is not ref:
                    raise ValueError(
                        f"Projection {role} Subnetwork {ref.name!r} is not in subnetworks."
                    )
                return ref
            key = str(ref)
            if key not in subnet_by_name:
                raise ValueError(
                    f"Projection {role} {key!r} not found in subnetworks "
                    f"{list(subnet_by_name.keys())}."
                )
            return subnet_by_name[key]

        if isinstance(projections, dict):
            normalized_specs = []
            for pair_key, spec in projections.items():
                if not isinstance(spec, dict):
                    raise TypeError(
                        f"Projections dict values must be spec dicts, got {type(spec)}"
                    )
                if isinstance(pair_key, tuple) and len(pair_key) == 2:
                    src_ref, tgt_ref = pair_key
                elif isinstance(pair_key, str) and "->" in pair_key:
                    src_ref, tgt_ref = [p.strip() for p in pair_key.split("->", 1)]
                elif isinstance(pair_key, str) and "_to_" in pair_key:
                    src_ref, tgt_ref = pair_key.split("_to_", 1)
                else:
                    raise ValueError(
                        f"Unsupported projections dict key {pair_key!r}; expected "
                        f"(source, target) tuple or 'src->tgt'."
                    )
                merged = dict(spec)
                merged.setdefault("source", src_ref)
                merged.setdefault("target", tgt_ref)
                normalized_specs.append(merged)
        else:
            normalized_specs = list(projections)

        inter_projections = []
        for spec in normalized_specs:
            if isinstance(spec, InterProjection):
                inter_projections.append(spec)
                continue
            if not isinstance(spec, dict):
                raise TypeError(
                    f"Projection specifications must be dicts or InterProjection, "
                    f"got {type(spec)}"
                )
            if "source" not in spec or "target" not in spec:
                raise ValueError(
                    "Projection specification dict must include 'source' and 'target'."
                )
            src_sn = _resolve_sn(spec["source"], "source")
            tgt_sn = _resolve_sn(spec["target"], "target")
            is_intra = src_sn is tgt_sn

            if "cfun" in spec:
                cfun = from_classic_coupling(spec["cfun"])
            elif "coupling" in spec:
                cfun = from_classic_coupling(spec["coupling"])
            elif is_intra:
                cfun = cls._resolve_coupling_spec(intra_coupling, src_sn.name)
            else:
                cfun = cls._resolve_coupling_spec(
                    inter_coupling, (src_sn.name, tgt_sn.name)
                )

            default_src_cvar, default_tgt_cvar = cls._default_projection_cvars(
                src_sn.model, tgt_sn.model, cfun
            )
            src_cvar = spec.get("source_cvar", default_src_cvar)
            tgt_cvar = spec.get("target_cvar", default_tgt_cvar)
            w_csr, l_csr = cls._slice_connectivity_csr(
                connectivity,
                src_sn,
                tgt_sn,
                explicit_w=spec.get("weights"),
                explicit_l=spec.get("lengths"),
            )
            cv_val = spec.get("cv", conduction_speed)
            dt_val = spec.get("dt", src_sn.scheme.dt)
            scale_val = spec.get("scale", 1.0)
            target_scales_val = spec.get("target_scales", None)

            if is_intra:
                proj = projection_utils.create_intra_projection(
                    subnet=src_sn,
                    source_cvar=src_cvar,
                    target_cvar=tgt_cvar,
                    weights=w_csr,
                    lengths=l_csr,
                    cv=cv_val,
                    dt=dt_val,
                    scale=scale_val,
                    target_scales=target_scales_val,
                    coupling=cfun,
                )
                if spec.get("name") is not None:
                    proj.name = str(spec["name"])
                cls._append_intra_projection(src_sn, proj)
            else:
                proj = projection_utils.create_inter_projection(
                    source_subnet=src_sn,
                    target_subnet=tgt_sn,
                    source_cvar=src_cvar,
                    target_cvar=tgt_cvar,
                    weights=w_csr,
                    lengths=l_csr,
                    cv=cv_val,
                    dt=dt_val,
                    scale=scale_val,
                    target_scales=target_scales_val,
                    mode_map=spec.get("mode_map", None),
                    coupling=cfun,
                )
                if spec.get("name") is not None:
                    proj.name = str(spec["name"])
                inter_projections.append(proj)

        return inter_projections

    @classmethod
    def from_connectivity(
        cls,
        connectivity,
        subnetworks,
        projections=None,
        conduction_speed=None,
        intra_coupling=None,
        inter_coupling=None,
    ) -> "NetworkSet":
        """Build a configured ``NetworkSet`` by slicing a TVB ``Connectivity``.

        Parameters
        ----------
        connectivity : tvb.datatypes.connectivity.Connectivity
            Whole-brain connectivity supplying ``weights`` (in TVB
            ``[target, source]`` convention), ``tract_lengths``, and default
            ``speed``.
        subnetworks : sequence of Subnetwork or dict
            Partition/subset specifications.  Each element is either a
            :class:`Subnetwork` with ``node_indices`` set or a ``dict`` with
            keys ``name``, ``node_indices``, ``model``, ``scheme``, and
            optional ``monitors``, ``stimuli``, ``nnodes``, ``projections``,
            ``local_connectivity``, ``surface_region_mapping``, ``n_rois``,
            and ``n_vertices``.
        projections : sequence or dict, optional
            Optional explicit projection specifications.  When *None*, an
            :class:`IntraProjection` is created for every subnetwork with
            non-empty internal weights, and an :class:`InterProjection` is
            created for every ordered pair of distinct subnetworks with
            non-empty cross weights.  When provided, only the specified
            projections are created (each spec dict may supply ``source``,
            ``target``, ``source_cvar``, ``target_cvar``, ``cfun``/``coupling``,
            ``scale``, ``target_scales``, ``mode_map``, ``cv``, ``dt``,
            ``weights``, ``lengths``, ``name``).
        conduction_speed : float, optional
            Conduction speed in mm/ms.  Defaults to ``float(connectivity.speed[0])``
            (or ``3.0`` if unavailable).
        intra_coupling : Coupling or classic Coupling or dict, optional
            Coupling function for auto-created intra-subnetwork projections (or
            default when omitted in explicit intra specs).  Classic TVB
            couplings are auto-converted via :func:`from_classic_coupling`.
        inter_coupling : Coupling or classic Coupling or dict, optional
            Coupling function for auto-created inter-subnetwork projections (or
            default when omitted in explicit inter specs).  Classic TVB
            couplings are auto-converted via :func:`from_classic_coupling`.

        Returns
        -------
        NetworkSet
            Configured ``NetworkSet`` ready for simulation.
        """
        if connectivity is None or getattr(connectivity, "weights", None) is None:
            raise ValueError("connectivity with non-None weights must be provided.")
        if getattr(connectivity, "number_of_regions", None) in (None, 0):
            if hasattr(connectivity, "configure"):
                connectivity.configure()
        n_regions = int(
            getattr(connectivity, "number_of_regions", None)
            or connectivity.weights.shape[0]
        )
        if conduction_speed is None:
            spd = getattr(connectivity, "speed", None)
            if spd is not None and np.asarray(spd).size > 0:
                conduction_speed = float(np.asarray(spd).ravel()[0])
            else:
                conduction_speed = 3.0
        conduction_speed = float(conduction_speed)
        if not np.isfinite(conduction_speed) or conduction_speed <= 0.0:
            raise ValueError(
                f"conduction_speed must be positive and finite, got {conduction_speed!r}"
            )

        subnetwork_entries = list(subnetworks or ())
        if not subnetwork_entries:
            raise ValueError("subnetworks must be a non-empty sequence.")

        built_subnets = []
        subnet_by_name = {}
        seen_indices = set()

        for entry in subnetwork_entries:
            sn = cls._build_subnet_from_entry(entry, n_regions)
            if sn.name in subnet_by_name:
                raise ValueError(f"Duplicate subnetwork name {sn.name!r}.")
            overlap = seen_indices.intersection(int(i) for i in sn.node_indices)
            if overlap:
                raise ValueError(
                    f"Subnetwork '{sn.name}' node_indices overlap with earlier subnetworks "
                    f"at indices {sorted(overlap)}."
                )
            seen_indices.update(int(i) for i in sn.node_indices)
            subnet_by_name[sn.name] = sn
            built_subnets.append(sn)

        if projections is None:
            inter_projections = cls._build_default_connectivity_projections(
                connectivity,
                built_subnets,
                conduction_speed,
                intra_coupling,
                inter_coupling,
            )
        else:
            inter_projections = cls._build_explicit_connectivity_projections(
                connectivity,
                subnet_by_name,
                projections,
                conduction_speed,
                intra_coupling,
                inter_coupling,
            )

        for sn in built_subnets:
            sn.configure()

        net = cls(subnets=built_subnets, projections=inter_projections)
        net.configure()
        return net

    def available_sweep_params(self, monitors=None, subnet_monitors=None) -> dict:
        """List valid swept-parameter keys for this network set.

        Pure-Python introspection with no compiled-backend imports.

        Parameters
        ----------
        monitors : sequence, optional
            Optional global monitors list; monitors with ``obsnoise`` expose
            ``"<monitor>.obsnoise_scale"``.
        subnet_monitors : mapping, optional
            Optional per-subnetwork monitors mapping; monitors with
            ``obsnoise`` expose ``"<subnet>.<monitor>.obsnoise_scale"`` (or
            ``"<monitor>.obsnoise_scale"`` when uniquely named).

        Returns
        -------
        dict
            Dictionary with keys:

            - ``"coupling"``: sorted list of standard coupling aliases.
            - ``"projection"``: concrete ``"<proj>.<attr>"`` and
              ``"<proj>.scale"`` parameter names for inter- and
              intra-subnetwork projections.
            - ``"model"``: ``"<subnet>.<param>"`` model parameter names.
            - ``"stimulus"``: ``"<subnet>.stim.<idx>.scale"`` stimulus
              scale parameter names.
            - ``"noise"`` (included when at least one subnetwork uses
              :class:`~tvb.simulator.integrators.IntegratorStochastic` or
              monitors carry observation noise):
              ``"<subnet>.noise_scale"``, ``"<subnet>.nsig"``,
              per-integrated-svar ``"<subnet>.nsig.<svar>"``, and
              ``"noise_scale"`` shorthand when unambiguous.
        """
        acc = {
            "coupling": [],
            "projection": [],
            "model": [],
            "stimulus": [],
        }
        noise_params = []
        stoch_subnets = []
        seen_proj = set()
        available_cfun_attrs = set()

        def _add_projection_params(proj_name: str, proj, *, is_inter: bool) -> None:
            cfun = getattr(proj, "cfun", None)
            if cfun is not None:
                cfun_cls = type(cfun).__name__
                known_attrs = _CFUN_SWEEP_ATTRS.get(cfun_cls)
                attrs = (
                    known_attrs
                    if known_attrs is not None
                    else (getattr(cfun, "parameter_names", None) or ())
                )
                for attr in attrs:
                    cfun_match_lists.setdefault(attr, ([], []))[0 if is_inter else 1].append(
                        proj_name
                    )
                    entry = f"{proj_name}.{attr}"
                    if entry not in seen_proj:
                        seen_proj.add(entry)
                        acc["projection"].append(entry)
            scale_entry = f"{proj_name}.scale"
            if scale_entry not in seen_proj:
                seen_proj.add(scale_entry)
                acc["projection"].append(scale_entry)
            lengths = getattr(proj, "lengths", None)
            if (
                getattr(proj, "cv", None) is not None
                and lengths is not None
                and getattr(lengths, "nnz", 0) > 0
                and np.any(lengths.data != 0)
            ):
                available_cfun_attrs.add("cv")
                cv_entry = f"{proj_name}.cv"
                if cv_entry not in seen_proj:
                    seen_proj.add(cv_entry)
                    acc["projection"].append(cv_entry)

        cfun_match_lists = {}
        for sn in getattr(self, "subnets", None) or ():
            model = getattr(sn, "model", None)
            if model is not None:
                structural = set()
                for cls in type(model).__mro__:
                    structural.update(_STRUCTURAL_MODEL_SWEEP_PARAMS.get(cls.__name__, ()))
                p_all = getattr(model, "parameter_names", None)
                g_names = list(getattr(model, "global_parameter_names", None) or ())
                s_names = list(getattr(model, "spatial_parameter_names", None) or ())
                if g_names or s_names:
                    gs = set(g_names) | set(s_names)
                    names = (
                        [p for p in p_all if p in gs]
                        if p_all is not None
                        else g_names + [p for p in s_names if p not in set(g_names)]
                    )
                else:
                    names = p_all or ()
                for p in names:
                    if p in structural:
                        continue
                    acc["model"].append(f"{sn.name}.{p}")
            for si, _stim in enumerate(getattr(sn, "stimuli", None) or ()):
                acc["stimulus"].append(f"{sn.name}.stim.{si}.scale")
            scheme = getattr(sn, "scheme", None)
            if (
                isinstance(scheme, IntegratorStochastic)
                and getattr(scheme, "noise", None) is not None
            ):
                stoch_subnets.append(sn)
                noise_params.append(f"{sn.name}.noise_scale")
                noise_params.append(f"{sn.name}.nsig")
                if model is not None:
                    nonint = set(getattr(model, "non_integrated_variables", None) or ())
                    for sv in (getattr(model, "state_variables", None) or ()):
                        if sv not in nonint:
                            noise_params.append(f"{sn.name}.nsig.{sv}")

        if len(stoch_subnets) == 1:
            noise_params.append("noise_scale")

        from tvb.simulator.backend.mosaic_common import (
            _build_monitor_registry,
            _build_projection_registry,
        )

        if monitors is not None or subnet_monitors is not None:
            mon_reg = _build_monitor_registry(
                monitors=monitors, subnet_monitors=subnet_monitors, network_set=self
            )
            for me in mon_reg:
                if getattr(me["monitor"], "obsnoise", None) is not None:
                    noise_params.append(f"{me['canonical']}.obsnoise_scale")

        registry = _build_projection_registry(self)
        for entry in registry:
            if entry["is_inter"]:
                _add_projection_params(entry["canonical"], entry["proj"], is_inter=True)
        for entry in registry:
            if not entry["is_inter"]:
                _add_projection_params(entry["canonical"], entry["proj"], is_inter=False)

        for attr, (inter_l, intra_l) in cfun_match_lists.items():
            if len(inter_l) == 1 or (len(inter_l) == 0 and len(intra_l) == 1):
                available_cfun_attrs.add(attr)

        acc["coupling"] = [
            alias
            for alias in _COUPLING_SWEEP_ALIASES
            if _COUPLING_SWEEP_ALIAS_ATTR[alias] in available_cfun_attrs
        ]
        if noise_params:
            acc["noise"] = noise_params

        return acc

    def to_pyrates(self, *, initial_conditions=None, name=None, path=None, simulation_length=None):
        """Export this Mosaic ``NetworkSet`` to PyRates YAML/Python templates."""
        from tvb.simulator.backend.numpy_ref.pyrates import to_pyrates

        return to_pyrates(
            self,
            initial_conditions=initial_conditions,
            name=name,
            path=path,
            simulation_length=simulation_length,
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import (
            PlotGallery,
            VisualBlock,
            network_sparsity_spy_html,
            peek_trait,
        )

        subnets = list(peek_trait(self, "subnets") or ())
        projections = list(peek_trait(self, "projections") or ())
        total_nodes = sum(int(peek_trait(sn, "nnodes", 0) or 0) for sn in subnets)

        details = {}
        spy = network_sparsity_spy_html(subnets, projections)
        if spy is not None:
            details["_plots"] = PlotGallery((spy,))
        details["subnetworks"] = len(subnets)
        details["total_nodes"] = total_nodes
        details["inter_projections"] = len(projections)

        sub_parts = [f"{len(subnets)} subnets", f"{total_nodes} nodes"]
        if projections:
            sub_parts.append(f"{len(projections)} projections")

        children = []
        if subnets:
            children.append(
                VisualBlock(
                    "parallel",
                    subnets,
                    dash_wrapped=False,
                )
            )
        if projections:
            children.append(
                VisualBlock(
                    "parallel",
                    projections,
                    title="Inter-Projections",
                    status="neutral",
                    dash_wrapped=True,
                )
            )

        return VisualBlock(
            "serial",
            children,
            title="NetworkSet",
            subtitles=", ".join(sub_parts),
            details=details,
            status="neutral",
            dash_wrapped=True,
            expanded="root" if spy is not None else False,
        )


