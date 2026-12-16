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
Instantaneous local (surface) connectivity projection and surface-ROI helpers.

This module provides pure-Python/NumPy/SciPy primitives for surface-level
mosaic simulations:

* :func:`pool_surface_to_rois`: averages vertex/subcortical state arrays into
  ROI space, matching ``ReferenceBackend.surface_state_to_rois``.
* :func:`broadcast_rois_to_surface`: broadcasts ROI-space coupling arrays back
  onto surface vertices and unmapped subcortical nodes.
* :class:`LocalConnectivityProjection`: encapsulates the sparse instantaneous
  local connectivity matrix, unmapped-ROI zero padding, and scalar or
  per-vertex ``coupling_strength`` scaling, matching
  ``Cortex.configure()`` and ``Cortex.prepare_local_coupling()``.
"""

import numpy as np
import scipy.sparse as sp
import tvb.basic.neotraits.api as t


def pool_surface_to_rois(
    state: np.ndarray,
    region_mapping: np.ndarray,
    n_rois: int,
) -> np.ndarray:
    """Average surface node states into ROI space.

    Pools an array of shape ``(n_vars, n_nodes, n_modes)`` into
    ``(n_vars, n_rois, n_modes)`` by averaging all nodes mapped to each ROI.
    Matches ``ReferenceBackend.surface_state_to_rois``; any ROI with zero
    mapped nodes evaluates to ``0.0``.

    Parameters
    ----------
    state : ndarray, shape (n_vars, n_nodes, n_modes)
        Surface (vertex + optional unmapped subcortical ROI) state array.
    region_mapping : ndarray of int, shape (n_nodes,)
        ROI index in ``[0, n_rois)`` for each node.
    n_rois : int
        Total number of ROIs.

    Returns
    -------
    ndarray, shape (n_vars, n_rois, n_modes)
        ROI-averaged state array (``float64``).
    """
    state = np.asarray(state)
    if state.ndim != 3:
        raise ValueError(
            f"state must be a 3D array of shape (n_vars, n_nodes, n_modes), "
            f"got shape {state.shape}."
        )
    rm = np.asarray(region_mapping, dtype=np.intp)
    if rm.ndim != 1 or rm.shape[0] != state.shape[1]:
        raise ValueError(
            f"region_mapping must be 1D with length {state.shape[1]}, "
            f"got shape {rm.shape}."
        )
    n_rois = int(n_rois)
    if n_rois <= 0:
        raise ValueError(f"n_rois must be positive, got {n_rois}.")
    if rm.size > 0 and (rm.min() < 0 or rm.max() >= n_rois):
        raise ValueError(
            f"region_mapping entries must be in [0, {n_rois}), "
            f"got range [{rm.min()}, {rm.max()}]."
        )

    n_vars, _, n_modes = state.shape
    region_state = np.zeros((n_rois, n_vars, n_modes), dtype=np.float64)
    np.add.at(region_state, rm, state.transpose((1, 0, 2)))
    counts = np.bincount(rm, minlength=n_rois)
    nonzero = counts > 0
    region_state[nonzero] /= counts[nonzero, np.newaxis, np.newaxis]
    return np.ascontiguousarray(region_state.transpose((1, 0, 2)))


def broadcast_rois_to_surface(
    roi_data: np.ndarray,
    region_mapping: np.ndarray,
) -> np.ndarray:
    """Broadcast ROI-space data to surface nodes using ``region_mapping``.

    Maps an array of shape ``(n_vars, n_rois, n_modes)`` to
    ``(n_vars, n_nodes, n_modes)`` via ``roi_data[:, region_mapping, :]``.

    Parameters
    ----------
    roi_data : ndarray, shape (n_vars, n_rois, n_modes)
        ROI-space array (e.g. long-range coupling per ROI).
    region_mapping : ndarray of int, shape (n_nodes,)
        ROI index in ``[0, n_rois)`` for each surface node.

    Returns
    -------
    ndarray, shape (n_vars, n_nodes, n_modes)
        Broadcast surface-space array.
    """
    roi_data = np.asarray(roi_data)
    if roi_data.ndim != 3:
        raise ValueError(
            f"roi_data must be a 3D array of shape (n_vars, n_rois, n_modes), "
            f"got shape {roi_data.shape}."
        )
    rm = np.asarray(region_mapping, dtype=np.intp)
    if rm.ndim != 1:
        raise ValueError(f"region_mapping must be 1D, got shape {rm.shape}.")
    n_rois = roi_data.shape[1]
    if rm.size > 0 and (rm.min() < 0 or rm.max() >= n_rois):
        raise ValueError(
            f"region_mapping entries must be in [0, {n_rois}), "
            f"got range [{rm.min()}, {rm.max()}]."
        )
    return roi_data[:, rm, :]


class LocalConnectivityProjection(t.HasTraits):
    """Instantaneous sparse local connectivity projection for a surface subnetwork.

    Wraps a sparse cortical local connectivity matrix together with optional
    scalar or per-vertex ``coupling_strength``, cortical vertex count
    ``n_vertices``, and surface-to-ROI ``region_mapping`` metadata.

    Calling :meth:`configure` zero-pads any trailing unmapped subcortical ROI
    rows/columns up to ``n_nodes`` (matching ``Cortex.configure()``) and builds
    the canonical CSR :attr:`effective_matrix` with ``coupling_strength``
    applied (matching ``Cortex.prepare_local_coupling()``).

    Attributes
    ----------
    matrix : scipy.sparse matrix, shape (n_mat, n_mat)
        Sparse local connectivity kernel (CSR, CSC, COO, etc.).
    coupling_strength : ndarray, shape (1,) or (n_vertices,), default [1.0]
        Scalar or per-vertex local coupling scale factor.
    n_vertices : int, default 0
        Number of cortical surface vertices (``<= n_nodes``). Trailing
        ``n_nodes - n_vertices`` nodes represent unmapped subcortical ROIs.
    region_mapping : ndarray of int, shape (n_nodes,), optional
        Mapping from each node (cortical vertex + unmapped subcortical ROI) to
        its ROI index in ``[0, n_rois)``.
    n_rois : int, default 0
        Optional macro-scale ROI count.
    """

    matrix = t.Attr(
        field_type=object,
        required=False,
        default=None,
        label="Local connectivity matrix",
        doc="Sparse square local connectivity matrix of shape (n_mat, n_mat).",
    )
    coupling_strength = t.NArray(
        default=np.array([1.0]),
        required=False,
        label="Local coupling strength",
        doc="Scalar (1,) or per-vertex (n_vertices,) local coupling scaling.",
    )
    n_vertices: int = t.Int(
        default=0,
        required=False,
        label="Number of cortical vertices",
        doc="""Number of cortical vertices (<= n_nodes). Trailing
        n_nodes - n_vertices entries represent unmapped subcortical ROIs
        padded with zero rows and columns.""",
    )
    region_mapping = t.NArray(
        dtype=int,
        required=False,
        label="Region mapping",
        doc="Optional length-n_nodes integer array mapping nodes to [0, n_rois).",
    )
    n_rois: int = t.Int(
        default=0,
        required=False,
        label="Number of ROIs",
        doc="Optional macro-scale ROI count.",
    )

    _effective_matrix = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._effective_matrix = None

    def configure(self, n_nodes: int = None) -> "LocalConnectivityProjection":
        """Validate, pad, and scale the sparse local connectivity matrix.

        Parameters
        ----------
        n_nodes : int, optional
            Target node dimension (cortical vertices plus any unmapped
            subcortical ROIs).  When *None*, inferred as
            ``max(matrix.shape[0], len(region_mapping))`` (or ``matrix.shape[0]``
            when ``region_mapping`` is unset).

        Returns
        -------
        LocalConnectivityProjection
            ``self``, for chained configuration calls.

        Raises
        ------
        ValueError
            If ``matrix`` is missing, non-sparse, non-2D, non-square, larger
            than ``n_nodes``, or if ``coupling_strength`` / ``region_mapping``
            dimensions are inconsistent.
        """
        if self.matrix is None:
            raise ValueError(
                "LocalConnectivityProjection.matrix must be set before configure()."
            )
        if not sp.issparse(self.matrix):
            raise ValueError(
                f"LocalConnectivityProjection.matrix must be a scipy.sparse matrix, "
                f"got {type(self.matrix)}."
            )
        if self.matrix.ndim != 2 or self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError(
                f"LocalConnectivityProjection.matrix must be 2D and square, "
                f"got shape {self.matrix.shape}."
            )

        n_mat = int(self.matrix.shape[0])
        rm = None
        if self.region_mapping is not None:
            rm = np.asarray(self.region_mapping, dtype=int)
            if rm.ndim != 1:
                raise ValueError(
                    f"LocalConnectivityProjection.region_mapping must be 1D, "
                    f"got shape {rm.shape}."
                )

        if n_nodes is None:
            rm_len = int(rm.shape[0]) if rm is not None else 0
            n_nodes = max(n_mat, rm_len)
        else:
            n_nodes = int(n_nodes)

        if n_nodes < 0:
            raise ValueError(f"n_nodes must be non-negative, got {n_nodes}.")
        if n_mat > n_nodes:
            raise ValueError(
                f"LocalConnectivityProjection.matrix dimension ({n_mat}) "
                f"exceeds n_nodes ({n_nodes})."
            )
        if rm is not None and rm.shape[0] != n_nodes:
            raise ValueError(
                f"LocalConnectivityProjection.region_mapping length ({rm.shape[0]}) "
                f"does not match n_nodes ({n_nodes})."
            )
        if self.n_rois < 0:
            raise ValueError(
                f"LocalConnectivityProjection.n_rois must be non-negative, "
                f"got {self.n_rois}."
            )
        if rm is not None and rm.size > 0:
            if rm.min() < 0:
                raise ValueError(
                    f"LocalConnectivityProjection.region_mapping contains "
                    f"negative index {rm.min()}."
                )
            if self.n_rois > 0 and rm.max() >= self.n_rois:
                raise ValueError(
                    f"LocalConnectivityProjection.region_mapping max index "
                    f"({rm.max()}) must be < n_rois ({self.n_rois})."
                )

        if self.n_vertices < 0:
            raise ValueError(
                f"LocalConnectivityProjection.n_vertices must be non-negative, "
                f"got {self.n_vertices}."
            )
        if self.n_vertices > n_nodes:
            raise ValueError(
                f"LocalConnectivityProjection.n_vertices ({self.n_vertices}) "
                f"exceeds n_nodes ({n_nodes})."
            )
        n_verts = int(self.n_vertices) if self.n_vertices > 0 else n_mat

        # Convert to canonical CSR and pad trailing unmapped-ROI rows/cols with zeros.
        mat = sp.csr_matrix(self.matrix, dtype=np.float64)
        if n_mat < n_nodes:
            pad_n = n_nodes - n_mat
            right_pad = sp.csr_matrix((n_mat, pad_n), dtype=np.float64)
            bottom_pad = sp.csr_matrix((pad_n, n_nodes), dtype=np.float64)
            mat = sp.vstack(
                [sp.hstack([mat, right_pad], format="csr"), bottom_pad],
                format="csr",
            )
            mat = sp.csr_matrix(mat, dtype=np.float64)

        # Apply scalar or per-vertex coupling_strength (matching Cortex.prepare_local_coupling).
        if self.coupling_strength is None:
            cs = np.array([1.0], dtype=np.float64)
        else:
            cs = np.asarray(self.coupling_strength, dtype=np.float64).ravel()

        if cs.size == 1:
            eff = sp.csr_matrix(cs[0] * mat, dtype=np.float64)
        elif cs.size == n_verts:
            vec_cs = np.zeros((n_nodes,), dtype=np.float64)
            vec_cs[:n_verts] = cs
            ind = np.arange(n_nodes, dtype=np.intp)
            sp_cs = sp.csr_matrix(
                (vec_cs, (ind, ind)),
                shape=(n_nodes, n_nodes),
                dtype=np.float64,
            )
            eff = sp.csr_matrix(sp_cs @ mat, dtype=np.float64)
        else:
            raise ValueError(
                f"coupling_strength must have size 1 or n_vertices ({n_verts}), "
                f"got size {cs.size}."
            )

        eff.sum_duplicates()
        eff.sort_indices()
        self._effective_matrix = eff
        return self

    @property
    def effective_matrix(self) -> sp.csr_matrix:
        """Canonical CSR matrix with padding and ``coupling_strength`` applied."""
        if self._effective_matrix is None:
            self.configure()
        return self._effective_matrix

    @classmethod
    def from_cortex(cls, cortex, n_nodes: int = None) -> "LocalConnectivityProjection":
        """Construct and configure a ``LocalConnectivityProjection`` from a TVB ``Cortex``.

        Parameters
        ----------
        cortex : tvb.datatypes.cortex.Cortex
            A TVB ``Cortex`` instance.  If ``cortex.local_connectivity`` or its
            sparse matrix has not yet been computed, ``cortex.configure()`` is
            called automatically.
        n_nodes : int, optional
            Total node count (cortical vertices plus unmapped subcortical ROIs).
            When *None*, inferred from ``len(cortex.region_mapping)`` when
            available or ``cortex.local_connectivity.matrix.shape[0]``.

        Returns
        -------
        LocalConnectivityProjection
            Configured projection ready to attach to a ``Subnetwork``.
        """
        lc = getattr(cortex, "local_connectivity", None)
        if lc is None or getattr(lc, "matrix", None) is None:
            cortex.configure()
            lc = cortex.local_connectivity
        elif (
            hasattr(lc.matrix, "size")
            and lc.matrix.size == 0
            and getattr(lc.matrix, "shape", None) == (0, 0)
            and hasattr(cortex, "configure")
        ):
            cortex.configure()
            lc = cortex.local_connectivity

        matrix = lc.matrix

        cs_raw = getattr(cortex, "coupling_strength", None)
        if cs_raw is None:
            cs = np.array([1.0], dtype=np.float64)
        else:
            cs = np.atleast_1d(np.asarray(cs_raw, dtype=np.float64)).copy()

        rm = None
        n_rois = 0
        n_vertices = 0

        rm_data = getattr(cortex, "region_mapping_data", None)
        if rm_data is not None:
            rm = np.asarray(cortex.region_mapping, dtype=int).copy()
            conn = getattr(rm_data, "connectivity", None)
            if conn is not None and getattr(conn, "number_of_regions", None):
                n_rois = int(conn.number_of_regions)
            elif rm.size > 0:
                n_rois = int(rm.max()) + 1
            surface = getattr(rm_data, "surface", None)
            if (
                surface is not None
                and getattr(surface, "number_of_vertices", None) is not None
            ):
                n_vertices = int(cortex.number_of_vertices)
            else:
                n_vertices = int(matrix.shape[0])
        else:
            if hasattr(cortex, "region_mapping") and cortex.region_mapping is not None:
                rm = np.asarray(cortex.region_mapping, dtype=int).copy()
                if rm.size > 0:
                    n_rois = int(rm.max()) + 1
            if (
                hasattr(cortex, "number_of_vertices")
                and cortex.number_of_vertices is not None
            ):
                n_vertices = int(cortex.number_of_vertices)
            else:
                n_vertices = int(matrix.shape[0])

        kwargs = {
            "matrix": matrix,
            "coupling_strength": cs,
            "n_vertices": n_vertices,
            "n_rois": n_rois,
        }
        if rm is not None:
            kwargs["region_mapping"] = rm

        proj = cls(**kwargs)
        proj.configure(n_nodes=n_nodes)
        return proj

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import (
            PlotGallery,
            VisualBlock,
            format_value,
            matrix_heatmap_html,
            peek_trait,
        )

        eff = getattr(self, "_effective_matrix", None)
        is_configured = eff is not None
        status = ("ready", "Configured") if is_configured else ("unready", "Unconfigured")

        matrix = peek_trait(self, "matrix")
        n_vertices = peek_trait(self, "n_vertices", 0) or 0
        n_rois = peek_trait(self, "n_rois", 0) or 0
        coupling_strength = peek_trait(self, "coupling_strength")
        region_mapping = peek_trait(self, "region_mapping")

        subtitle = None
        if matrix is not None and hasattr(matrix, "shape"):
            shape = matrix.shape
            nnz = getattr(matrix, "nnz", None)
            if len(shape) == 2:
                subtitle = f"{shape[0]}\u00d7{shape[1]}"
                if nnz is not None:
                    subtitle += f", nnz={nnz}"

        details = {}
        plot_mat = eff if eff is not None else matrix
        if plot_mat is not None:
            m_plot = matrix_heatmap_html(
                plot_mat,
                title="local_connectivity",
                scale="log1p",
                cmap="viridis",
                display_size=72,
            )
            if m_plot is not None:
                details["_plots"] = PlotGallery((m_plot,))
        if matrix is not None:
            details["matrix"] = format_value(matrix)
        if n_vertices:
            details["n_vertices"] = n_vertices
        if n_rois:
            details["n_rois"] = n_rois
        if coupling_strength is not None:
            details["coupling_strength"] = format_value(coupling_strength)
        if region_mapping is not None:
            details["region_mapping"] = format_value(region_mapping)
        if eff is not None:
            details["effective_matrix"] = format_value(eff)

        return VisualBlock(
            "single",
            (),
            names="LocalConnectivityProjection",
            subtitles=subtitle,
            details=details,
            status=status,
        )
