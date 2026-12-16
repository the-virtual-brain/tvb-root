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
Inter-subnetwork projection for the mosaic simulator.

An ``InterProjection`` couples state variables from one ``Subnetwork`` to
coupling variables of a *different* ``Subnetwork``.  Unlike
``IntraProjection``, the source and target may have different numbers of
modes, so an explicit ``mode_map`` matrix is supported.

Coupling-variable (cvar) names are resolved to integer indices *eagerly* in
``__init__``, because both the source and target ``Subnetwork`` instances
(and their models) must be fully configured before the projection can be
constructed.
"""

import numpy as np
import tvb.basic.neotraits.api as t

from .base_projection import BaseProjection
from .subnetwork import Subnetwork
from .cvar_utils import (
    resolve_source_cvar,
    resolve_target_cvar,
    validate_cvar_indices,
    validate_target_cvar_indices,
)


def _is_str_cvar_spec(val) -> bool:
    if isinstance(val, (str, np.str_)):
        return True
    if isinstance(val, (list, tuple, np.ndarray)) and not isinstance(val, (str, bytes)):
        seq = (
            list(np.asarray(val, dtype=object).ravel())
            if isinstance(val, np.ndarray)
            else list(val)
        )
        return len(seq) > 0 and any(isinstance(x, (str, np.str_)) for x in seq)
    return False


class InterProjection(BaseProjection):
    """Inter-subnetwork projection: delayed sparse coupling across subnetworks.

    Extends ``BaseProjection`` by holding explicit references to source and
    target ``Subnetwork`` instances and by resolving coupling-variable names
    at construction time (when both subnetworks and their models are already
    available).

    An optional ``mode_map`` matrix scales the contribution of each source
    mode to each target mode after the weighted sum.  When omitted, an
    all-ones matrix of shape ``(n_src_modes, n_tgt_modes)`` is used so that
    every source mode contributes equally to every target mode.

    Attributes
    ----------
    source : Subnetwork
        Source subnetwork whose states are read via the history buffer.
    target : Subnetwork
        Target subnetwork whose coupling-variable array receives the signal.
    mode_map : ndarray of int, shape (n_src_modes, n_tgt_modes), optional
        Linear map from source modes to target modes applied after the
        weighted sum.  Must have shape
        ``(source.model.number_of_modes, target.model.number_of_modes)``
        if provided explicitly.  Defaults to ``np.ones(...)`` (uniform
        contribution across all mode pairs).

    Notes
    -----
    Cvar resolution is *eager*: string cvar names are converted to integer
    indices in ``__init__`` using the model attached to each subnetwork.
    Both subnetworks must therefore be fully initialised before constructing
    an ``InterProjection``.

    See Also
    --------
    BaseProjection : Parent class providing the buffer and delay logic.
    IntraProjection : Coupling within a single subnetwork (identity mode map).
    """

    source: Subnetwork = t.Attr(Subnetwork, required=False, default=None)
    target: Subnetwork = t.Attr(Subnetwork, required=False, default=None)
    mode_map = t.NArray(dtype=np.float64, required=False, default=None)

    def __init__(self, **kwargs):
        """Resolve cvar names eagerly or defer until :meth:`configure`.

        Supports zero-argument construction and post-init assignment: when
        ``source`` or ``target`` (or their models) are not yet attached,
        string ``source_cvar``/``target_cvar`` resolution and ``mode_map``
        initialization are deferred until :meth:`configure`.

        Parameters
        ----------
        **kwargs
            Normally includes ``source``, ``target``, ``weights``,
            ``source_cvar``, and ``target_cvar``, plus optionally ``lengths``,
            ``cv``, ``dt``, ``scale``, ``cfun``, and ``mode_map``.

        Raises
        ------
        ValueError
            If ``mode_map`` is provided but its shape does not equal
            ``(source.model.number_of_modes, target.model.number_of_modes)``.
        """
        object.__setattr__(self, "_pending_source_cvar", None)
        object.__setattr__(self, "_pending_target_cvar", None)

        source_cvar = kwargs.pop('source_cvar', None)
        target_cvar = kwargs.pop('target_cvar', None)

        src = kwargs.get('source')
        tgt = kwargs.get('target')

        pending_src = None
        pending_tgt = None

        # Resolve source cvar names if source model is available, else defer string specs
        if source_cvar is not None:
            if src is not None and getattr(src, 'model', None) is not None:
                source_cvar = resolve_source_cvar(src.model, source_cvar)
                validate_cvar_indices(src.model, source_cvar)
                kwargs['source_cvar'] = source_cvar
            elif _is_str_cvar_spec(source_cvar):
                pending_src = source_cvar
            else:
                kwargs['source_cvar'] = source_cvar

        # Resolve target cvar names if target model is available, else defer string specs
        if target_cvar is not None:
            if tgt is not None and getattr(tgt, 'model', None) is not None:
                target_cvar = resolve_target_cvar(tgt.model, target_cvar)
                kwargs['target_cvar'] = target_cvar
            elif _is_str_cvar_spec(target_cvar):
                pending_tgt = target_cvar
            else:
                kwargs['target_cvar'] = target_cvar
        if (
            kwargs.get('dt') is None
            and src is not None
            and getattr(src, 'scheme', None) is not None
        ):
            kwargs['dt'] = float(src.scheme.dt)

        super().__init__(**kwargs)
        object.__setattr__(self, "_pending_source_cvar", pending_src)
        object.__setattr__(self, "_pending_target_cvar", pending_tgt)

        # Defer default mode_map creation/validation when source or target are missing
        if (
            self.source is not None
            and self.target is not None
            and getattr(self.source, 'model', None) is not None
            and getattr(self.target, 'model', None) is not None
        ):
            self._ensure_mode_map()

    def __setattr__(self, name, value):
        if name == "source_cvar":
            if value is not None and _is_str_cvar_spec(value):
                src = getattr(self, "source", None)
                if src is not None and getattr(src, "model", None) is not None:
                    resolved = resolve_source_cvar(src.model, value)
                    validate_cvar_indices(src.model, resolved)
                    object.__setattr__(self, "_pending_source_cvar", None)
                    return super().__setattr__(name, resolved)
                object.__setattr__(self, "_pending_source_cvar", value)
                return super().__setattr__(name, None)
            object.__setattr__(self, "_pending_source_cvar", None)
        elif name == "target_cvar":
            if value is not None and _is_str_cvar_spec(value):
                tgt = getattr(self, "target", None)
                if tgt is not None and getattr(tgt, "model", None) is not None:
                    resolved = resolve_target_cvar(tgt.model, value)
                    object.__setattr__(self, "_pending_target_cvar", None)
                    return super().__setattr__(name, resolved)
                object.__setattr__(self, "_pending_target_cvar", value)
                return super().__setattr__(name, None)
            object.__setattr__(self, "_pending_target_cvar", None)
        return super().__setattr__(name, value)

    def _resolve_pending_cvars(self):
        pending_src = getattr(self, "_pending_source_cvar", None)
        if pending_src is not None:
            resolved_src = resolve_source_cvar(self.source.model, pending_src)
            validate_cvar_indices(self.source.model, resolved_src)
            object.__setattr__(self, "_pending_source_cvar", None)
            super().__setattr__("source_cvar", resolved_src)
        pending_tgt = getattr(self, "_pending_target_cvar", None)
        if pending_tgt is not None:
            resolved_tgt = resolve_target_cvar(self.target.model, pending_tgt)
            object.__setattr__(self, "_pending_target_cvar", None)
            super().__setattr__("target_cvar", resolved_tgt)

    def _ensure_mode_map(self):
        """Populate default mode_map if None and validate its shape against source/target models."""
        if self.source is None or getattr(self.source, 'model', None) is None:
            raise ValueError(
                "Source subnetwork and its model must be set before configuring InterProjection."
            )
        if self.target is None or getattr(self.target, 'model', None) is None:
            raise ValueError(
                "Target subnetwork and its model must be set before configuring InterProjection."
            )
        expected_shape = (
            self.source.model.number_of_modes,
            self.target.model.number_of_modes,
        )
        if self.mode_map is None:
            self.mode_map = np.ones(expected_shape, dtype=np.float64)
        elif self.mode_map.shape != expected_shape:
            raise ValueError(
                f"Provided mode_map shape {self.mode_map.shape} does not match "
                f"source modes ({self.source.model.number_of_modes}) x "
                f"target modes ({self.target.model.number_of_modes})"
            )

    def configure(self):
        """Finalize weights/delays/mode_map and allocate the history buffer.

        Reads ``nvar``, ``nnodes``, and ``number_of_modes`` from the source
        subnetwork and its model, finalizes any deferred CSR/delay/cvar setup via
        ``BaseProjection.configure()``, populates/validates ``mode_map``, and
        delegates to ``BaseProjection.configure_buffer()``.

        Returns
        -------
        InterProjection
            Returns *self* to allow chained configuration calls.

        Raises
        ------
        ValueError
            If ``source``, ``target``, their models, or required projection
            arrays are not set, or if ``mode_map`` has an invalid shape.
        """
        self._ensure_mode_map()
        self._resolve_pending_cvars()
        super().configure()

        n_vars_src = self.source.model.nvar
        n_nodes_src = self.source.nnodes
        n_modes_src = self.source.model.number_of_modes
        self.configure_buffer(n_vars_src, n_nodes_src, n_modes_src)
        return self

    def apply(self, tgt: np.ndarray, step: int, x_i=None):
        """Apply the inter-subnetwork projection to the target coupling array.

        Delegates to ``BaseProjection.apply()`` with this projection's
        ``mode_map``.  ``configure()`` and at least one prior call to
        ``update_buffer()`` must precede this method.

        Parameters
        ----------
        tgt : ndarray, shape (n_vars_tgt, n_nodes_tgt, n_modes_tgt)
            Target coupling-variable array.  The slices indexed by
            ``target_cvar`` are incremented in-place.
        step : int
            Current time step index passed to ``BaseProjection.apply()``.
        x_i : ndarray, shape (n_vars_tgt, n_nodes_tgt, n_modes_tgt), optional
            Current target subnetwork state, forwarded to
            ``BaseProjection.apply()`` for coupling functions that need
            both source and target activity.
        """
        validate_target_cvar_indices(self.target.model, self.target_cvar)
        target_state_cvar = self.target.model.cvar[self.target_cvar]
        super().apply(
            tgt, step, self.mode_map, x_i=x_i,
            target_state_cvar=target_state_cvar,
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, format_value, peek_trait

        is_configured = getattr(self, "_history_buffer", None) is not None
        status = ("ready", "Configured") if is_configured else ("unready", "Unconfigured")

        src = peek_trait(self, "source")
        tgt = peek_trait(self, "target")
        src_name = (peek_trait(src, "name") if src is not None else None) or "?"
        tgt_name = (peek_trait(tgt, "name") if tgt is not None else None) or "?"
        src_c = self._format_cvar_label(
            peek_trait(self, "source_cvar"), getattr(self, "_pending_source_cvar", None)
        )
        tgt_c = self._format_cvar_label(
            peek_trait(self, "target_cvar"), getattr(self, "_pending_target_cvar", None)
        )
        details = self._projection_visual_details()
        mode_map = peek_trait(self, "mode_map")
        if mode_map is not None:
            details["mode_map"] = format_value(mode_map)

        return VisualBlock(
            "single",
            (),
            names=f"{src_name}[{src_c}] \u2192 {tgt_name}[{tgt_c}]",
            subtitles=self._projection_subtitle(),
            details=details,
            status=status,
        )
