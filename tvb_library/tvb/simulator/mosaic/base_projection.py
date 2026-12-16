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
Base projection infrastructure for the mosaic simulator.

A projection couples state variables from a source set of nodes to coupling
variables of a target set of nodes, with optional conduction-velocity delays
and a coupling function.  The core mechanism is a circular history buffer
that stores source states and is indexed with per-connection delay offsets.

Mathematical Framework
-----------------------
At each simulation step *t*, the delayed afferent signal contributed by
source node *j* to target node *i* through coupling variable *k* is::

    x_j^k(t - tau_ij)    where tau_ij = round(L_ij / cv / dt)

The total weighted coupling at target node *i* is:

.. math::

    C_i = s \\cdot \\mathrm{post}\\!\\left(
          \\sum_{j} w_{ij}\\,\\mathrm{pre}\\!\\bigl(x_j(t - \\tau_{ij}),
          x_i(t)\\bigr)
          \\right)

where *s* is ``scale``, *w_ij* are the sparse weights, and ``pre`` /
``post`` are optional coupling transformations from the attached
``cfun``.  When ``pre`` is a two-argument function (e.g.  ``Difference``
or ``Kuramoto``), the current target state *x_i* at the coupling
variables is provided as the second argument so that expressions like
``x_j - x_i`` or ``sin(x_j - x_i)`` can be evaluated accurately.

Delays are resolved once at construction time from the sparse ``lengths``
matrix, the conduction velocity ``cv``, and the time step ``dt``.  A small
epsilon is temporarily added to the weight and length matrices to guarantee
a uniform CSR sparsity structure (required for ``np.add.reduceat``), then
removed once the structure is established.
"""

from __future__ import annotations

import copy
import inspect
import math

import numpy as np
from scipy import sparse as sp
import tvb.basic.neotraits.api as t
from tvb.basic.neotraits.ex import TraitFinalAttributeError

from .coupling import Coupling, from_classic_coupling


def _coerce_csr_weights_and_lengths(weights, lengths=None):
    """Coerce dense/sparse weight and length inputs into matching CSR matrices."""
    if isinstance(weights, sp.csr_matrix):
        w_csr = weights
    elif sp.issparse(weights):
        w_csr = weights.tocsr()
    else:
        if isinstance(weights, (str, bytes)):
            raise TypeError(
                f"Weights must be array-like or scipy.sparse matrix, got {type(weights)}"
            )
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 2:
            raise ValueError(f"Weights must be 2D, got shape {w_arr.shape}")
        w_csr = sp.csr_matrix(w_arr)

    if lengths is None:
        l_csr = None
    elif isinstance(lengths, sp.csr_matrix):
        l_csr = lengths
    elif sp.issparse(lengths):
        l_csr = lengths.tocsr()
    elif np.isscalar(lengths) and not isinstance(lengths, (str, bytes, bool)):
        val = float(lengths)
        if math.isclose(val, 0.0, abs_tol=0.0):
            l_csr = sp.csr_matrix(w_csr.shape, dtype=np.float64)
        else:
            l_csr = sp.csr_matrix(
                (
                    np.full(w_csr.nnz, val, dtype=np.float64),
                    w_csr.indices.copy(),
                    w_csr.indptr.copy(),
                ),
                shape=w_csr.shape,
            )
    else:
        if isinstance(lengths, (str, bytes)):
            raise TypeError(
                f"Lengths must be array-like, scalar, or scipy.sparse matrix, got {type(lengths)}"
            )
        l_arr = np.asarray(lengths, dtype=np.float64)
        if l_arr.shape != w_csr.shape:
            raise ValueError(
                f"Lengths shape {l_arr.shape} must match weights shape {w_csr.shape}"
            )
        if w_csr.nnz == 0:
            l_csr = sp.csr_matrix(w_csr.shape, dtype=np.float64)
        else:
            rows = np.repeat(np.arange(w_csr.shape[0]), np.diff(w_csr.indptr))
            sampled = l_arr[rows, w_csr.indices]
            if np.count_nonzero(sampled):
                l_csr = sp.csr_matrix(
                    (sampled, w_csr.indices.copy(), w_csr.indptr.copy()),
                    shape=w_csr.shape,
                    dtype=np.float64,
                )
            else:
                l_csr = sp.csr_matrix(w_csr.shape, dtype=np.float64)

    return w_csr, l_csr


def _deepcopy_mosaic_hastraits(obj, memodict=None):
    """Memoizing ``__deepcopy__`` for Mosaic ``HasTraits`` graphs with circular refs."""
    memo = {} if memodict is None else memodict
    oid = id(obj)
    if oid in memo:
        return memo[oid]
    cls = type(obj)
    copied = cls()
    memo[oid] = copied
    for k in cls.declarative_attrs:
        attr = getattr(obj, k)
        if isinstance(attr, np.ndarray):
            copied_attr = attr.copy()
        else:
            copied_attr = copy.deepcopy(attr, memo)
        try:
            setattr(copied, k, copied_attr)
        except TraitFinalAttributeError:
            pass
    copied.set_title()
    return copied


class _CouplingAttr(t.Attr):
    """Trait attribute coercing classic TVB couplings into Mosaic ``Coupling``."""

    def _validate_set(self, instance, value):
        if value is not None:
            value = from_classic_coupling(value)
        return super()._validate_set(instance, value)


def _csr_equal(a, b) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    return (
        a.shape == b.shape
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.data, b.data)
    )


class BaseProjection(t.HasTraits):
    """Base class for delayed sparse coupling between node sets.

    Encapsulates the core coupling logic shared by both intra- and
    inter-subnetwork projections: CSR-format weight/length validation,
    integer delay computation, a circular history buffer for delayed state
    access, and the weighted-sum-plus-coupling-function pipeline.

    Subclasses supply a ``mode_map`` matrix and optionally store references
    to source/target ``Subnetwork`` objects; this class only manages the
    buffer and the numerical computation.

    Attributes
    ----------
    source_cvar : ndarray of int
        Indices of the coupling variable(s) read from the source state.
    target_cvar : ndarray of int
        Indices of the coupling variable(s) written into the target
        coupling array.
    scale : float, default 1.0
        Global scaling factor applied after the weighted sum.
    weights : scipy.sparse.csr_matrix
        Connectivity weight matrix.  Rows correspond to target nodes,
        columns to source nodes.
    lengths : scipy.sparse.csr_matrix
        Connection-length matrix with the same sparsity structure as
        ``weights``.  Required when delays are desired.
    cv : float, optional
        Conduction velocity (same units as ``lengths``).  Must be
        provided together with ``dt`` when ``lengths`` is non-zero.
    dt : float, optional
        Integration time step.  Must be provided together with ``cv``
        when ``lengths`` is non-zero.
    cfun : Coupling, optional
        Coupling function whose ``pre()`` and ``post()`` methods bracket
        the weighted sum.  When *None* the identity transformation is
        used.

    Notes
    -----
    **Epsilon trick for CSR consistency** — To guarantee that every row
    of the weight matrix has at least one explicit entry (required so
    that ``np.add.reduceat`` with ``weights.indptr[:-1]`` covers all
    target nodes), ``2 * eps`` is temporarily added to column 0 of every
    row.  The matching structural entry is added to ``lengths`` to keep
    their sparsity patterns identical.  Once the sparsity structure is
    established and ``idelays`` has been computed, these epsilon values
    in ``weights.data`` are zeroed, leaving structural zeros in place.

    See Also
    --------
    IntraProjection : Intra-subnetwork projection (identity mode map).
    InterProjection : Inter-subnetwork projection (explicit mode map).
    """

    source_cvar = t.NArray(dtype=np.int_, required=False, default=None)
    target_cvar = t.NArray(dtype=np.int_, required=False, default=None)
    scale: float = t.Float(default=1.0)
    target_scales = t.NArray(
        required=False,
        label="Per-target-cvar scaling",
        doc="""Optional per-target-cvar scale factors.  When set, element *i*
        multiplies the contribution delivered to ``target_cvar[i]`` after mode
        mapping, on top of the global ``scale``.  Must have the same length as
        ``target_cvar``.  When *None* the global ``scale`` alone is used.""",
    )
    weights = t.Attr(sp.csr_matrix, required=False, default=None)
    lengths = t.Attr(sp.csr_matrix, required=False, default=None)
    cv = t.Float(required=False, default=None)
    dt = t.Float(required=False, default=None)
    cfun = _CouplingAttr(Coupling, required=False, default=None)

    # Internal attributes derived in __init__ / configure()
    idelays = t.NArray(dtype=np.int_, required=False, default=None)
    max_delay = t.Int(required=False, default=2)  # Default minimum delay steps

    # Internal attributes for history buffer and mutation tracking
    _history_buffer: np.ndarray | None = None
    _horizon: int = 0
    _csr_initialized: bool = False
    _raw_weights = None
    _raw_lengths = None
    _finalized_w = None
    _finalized_l = None
    _finalized_idelays = None
    _finalized_cv = None
    _finalized_dt = None

    def __deepcopy__(self, memodict=None):
        copied = _deepcopy_mosaic_hastraits(self, memodict)
        memo = {} if memodict is None else memodict
        copied._horizon = self._horizon
        copied._csr_initialized = self._csr_initialized
        copied._history_buffer = self._history_buffer.copy() if self._history_buffer is not None else None
        copied._raw_weights = copy.deepcopy(self._raw_weights, memo)
        copied._raw_lengths = copy.deepcopy(self._raw_lengths, memo)
        copied._finalized_w = copy.deepcopy(self._finalized_w, memo)
        copied._finalized_l = copy.deepcopy(self._finalized_l, memo)
        copied._finalized_idelays = self._finalized_idelays.copy() if self._finalized_idelays is not None else None
        copied._finalized_cv = self._finalized_cv
        copied._finalized_dt = self._finalized_dt
        for attr in ("_pending_source_cvar", "_pending_target_cvar"):
            if hasattr(self, attr):
                object.__setattr__(copied, attr, copy.deepcopy(getattr(self, attr), memo))
        return copied

    def __init__(self, **kwargs):
        """Validate inputs, compute integer delays, and prime the sparsity structure.

        Supports zero-argument construction for deserialization: when
        ``weights`` is omitted (``None``), CSR epsilon padding and delay
        calculation are deferred until :meth:`configure` (or
        :meth:`configure_buffer`) is called after attributes are populated.
        Classic :mod:`tvb.simulator.coupling` instances passed as ``cfun`` are
        automatically converted via :func:`from_classic_coupling`.

        Parameters
        ----------
        **kwargs
            Trait values forwarded to ``HasTraits.__init__``.  Expected keys
            include ``weights``, ``lengths``, ``source_cvar``,
            ``target_cvar``, and optionally ``scale``, ``cv``, ``dt``,
            ``cfun``.

        Raises
        ------
        TypeError
            If ``weights`` or ``lengths`` is not a
            ``scipy.sparse.csr_matrix``, or if ``cfun`` is an unsupported
            coupling object.
        ValueError
            If ``lengths.shape != weights.shape``, or if ``lengths``
            contains non-zero entries but ``cv`` or ``dt`` is not
            provided.
        """
        if "coupling" in kwargs and "cfun" not in kwargs:
            kwargs["cfun"] = kwargs.pop("coupling")
        for key in ("source_cvar", "target_cvar"):
            val = kwargs.get(key)
            if isinstance(val, (int, np.integer)):
                kwargs[key] = np.array([int(val)], dtype=np.int_)
            elif isinstance(val, (list, tuple)) and val and all(
                isinstance(x, (int, np.integer)) for x in val
            ):
                kwargs[key] = np.array(val, dtype=np.int_)
        if "weights" in kwargs and kwargs["weights"] is not None:
            w_csr, l_csr = _coerce_csr_weights_and_lengths(
                kwargs["weights"], kwargs.get("lengths")
            )
            kwargs["weights"] = w_csr
            if "lengths" in kwargs or l_csr is not None:
                kwargs["lengths"] = l_csr
        if "cfun" in kwargs and kwargs["cfun"] is not None:
            kwargs["cfun"] = from_classic_coupling(kwargs["cfun"])
        super().__init__(**kwargs)
        # Initialize buffer and snapshot attributes
        self._history_buffer = None
        self._horizon = 0
        self._csr_initialized = False
        self._raw_weights = None
        self._raw_lengths = None
        self._finalized_w = None
        self._finalized_l = None
        self._finalized_idelays = None
        self._finalized_cv = None
        self._finalized_dt = None

        if self.source_cvar is not None:
            self.source_cvar = np.atleast_1d(self.source_cvar)
        if self.target_cvar is not None:
            self.target_cvar = np.atleast_1d(self.target_cvar)

        if self.weights is not None:
            self._finalize_weights_and_delays()

    def _compute_idelays(self, lengths_csr: sp.csr_matrix, has_nonzero_lengths: bool) -> np.ndarray:
        if self.cv is not None and self.dt is not None and lengths_csr.nnz > 0:
            if lengths_csr.data.size > 0:
                return np.round(lengths_csr.data / self.cv / self.dt).astype(np.int_)
            return np.zeros(self.weights.nnz, dtype=np.int_)
        if has_nonzero_lengths:
            raise ValueError(
                "cv and dt must be provided if lengths are non-zero and non-empty."
            )
        return np.zeros(self.weights.nnz, dtype=np.int_)

    def _snapshot_finalized(self):
        self._finalized_w = self.weights.copy()
        self._finalized_l = self.lengths.copy()
        self._finalized_idelays = self.idelays.copy() if self.idelays is not None else None
        self._finalized_cv = self.cv
        self._finalized_dt = self.dt

    def _finalize_weights_and_delays(self):
        """Validate CSR weights/lengths, harmonize sparsity, and compute integer delays."""
        if not isinstance(self.weights, sp.csr_matrix):
            raise TypeError(
                f"Weights must be provided as a scipy.sparse.csr_matrix, got {type(self.weights)}"
            )
        if self.lengths is not None and not isinstance(self.lengths, sp.csr_matrix):
            raise TypeError(
                f"Lengths must be provided as a scipy.sparse.csr_matrix, got {type(self.lengths)}"
            )
        if self.lengths is not None and self.lengths.shape != self.weights.shape:
            raise ValueError(
                f"Lengths shape {self.lengths.shape} must match weights shape {self.weights.shape}"
            )

        if self.lengths is None:
            self.lengths = sp.csr_matrix(self.weights.shape, dtype=np.float64)

        w_unchanged = self._csr_initialized and _csr_equal(self.weights, self._finalized_w)
        l_unchanged = self._csr_initialized and _csr_equal(self.lengths, self._finalized_l)
        cv_dt_unchanged = (
            self._csr_initialized
            and self.cv == self._finalized_cv
            and self.dt == self._finalized_dt
        )
        idelays_unchanged = (
            self._csr_initialized
            and self.idelays is not None
            and self._finalized_idelays is not None
            and np.array_equal(self.idelays, self._finalized_idelays)
        )

        if w_unchanged and l_unchanged and cv_dt_unchanged and idelays_unchanged:
            self.max_delay = int(np.max(self.idelays)) if self.idelays.size > 0 else 0
            self._horizon = max(1, int(self.max_delay) + 1)
            return

        if w_unchanged and l_unchanged and not cv_dt_unchanged:
            has_nonzero_lengths = bool(np.any(self.lengths.data != 0))
            self.idelays = self._compute_idelays(self.lengths, has_nonzero_lengths)
            self.max_delay = int(np.max(self.idelays)) if self.idelays.size > 0 else 0
            self._horizon = max(1, int(self.max_delay) + 1)
            self._snapshot_finalized()
            return

        # Preserve already-finalized deserialized projections (weights/lengths/idelays loaded from disk)
        if (
            not self._csr_initialized
            and self.idelays is not None
            and self.weights.nnz == self.lengths.nnz == len(self.idelays)
            and np.array_equal(self.weights.indptr, self.lengths.indptr)
            and np.array_equal(self.weights.indices, self.lengths.indices)
            and (self.weights.shape[0] == 0 or np.all(np.diff(self.weights.indptr) > 0))
        ):
            self._raw_weights = self.weights.copy()
            self._raw_lengths = self.lengths.copy()
            self.max_delay = int(np.max(self.idelays)) if self.idelays.size > 0 else 0
            self._horizon = max(1, int(self.max_delay) + 1)
            self._csr_initialized = True
            self._snapshot_finalized()
            return

        if w_unchanged and self._raw_weights is not None:
            w_base = self._raw_weights.copy()
        else:
            w_base = self.weights.copy()
            self._raw_weights = w_base.copy()

        if l_unchanged and self._raw_lengths is not None:
            l_base = self._raw_lengths.copy()
        else:
            l_base = self.lengths.copy()
            self._raw_lengths = l_base.copy()

        w_base.sort_indices()
        l_base.sort_indices()

        has_nonzero_lengths = bool(np.any(l_base.data != 0))
        r, c = w_base.shape
        eps_val = 2 * np.finfo(w_base.dtype).eps
        eps_data = np.full(r, eps_val, dtype=w_base.dtype)
        row_indices = np.arange(r)
        col_indices = np.zeros(r, dtype=int)
        eps_matrix = sp.csr_matrix(
            (eps_data, (row_indices, col_indices)),
            shape=(r, c),
            dtype=w_base.dtype,
        )
        w_harm = w_base + eps_matrix
        w_harm.sort_indices()

        # Apply epsilon to lengths only if lengths are not all zero, to maintain sparsity if L=0
        if has_nonzero_lengths:
            l_harm = l_base + eps_matrix
            l_harm.sort_indices()
        elif w_harm.nnz > 0 and l_base.nnz == 0:
            l_harm = sp.csr_matrix(
                (
                    np.zeros(w_harm.nnz, dtype=l_base.dtype),
                    w_harm.indices.copy(),
                    w_harm.indptr.copy(),
                ),
                shape=w_harm.shape,
            )
        else:
            l_harm = l_base

        # Harmonize sparsity patterns via exact CSR coordinates
        same_sparsity = (
            np.array_equal(w_harm.indptr, l_harm.indptr)
            and np.array_equal(w_harm.indices, l_harm.indices)
        )
        if not same_sparsity:
            w_coo = w_harm.tocoo()
            lengths_full = l_harm.toarray()
            new_data = lengths_full[w_coo.row, w_coo.col].astype(l_base.dtype)
            l_harm = sp.csr_matrix(
                (new_data, (w_coo.row, w_coo.col)),
                shape=w_harm.shape,
            )
            l_harm.sort_indices()

        if not (
            np.array_equal(w_harm.indptr, l_harm.indptr)
            and np.array_equal(w_harm.indices, l_harm.indices)
        ):
            raise ValueError(
                f"Mismatch CSR sparsity: weights nnz={w_harm.nnz}, lengths nnz={l_harm.nnz}"
            )

        # Replace 2*eps placeholder values in weights with structural zeros
        w_harm.data[w_harm.data == eps_val] = 0

        self.weights = w_harm
        self.lengths = l_harm
        self.idelays = self._compute_idelays(self.lengths, has_nonzero_lengths)
        self.max_delay = int(np.max(self.idelays)) if self.idelays.size > 0 else 0
        self._horizon = max(1, int(self.max_delay) + 1)
        self._csr_initialized = True
        self._snapshot_finalized()

    def configure(self):
        """Finalize weights, delays, and horizon, recomputing on post-init edits.

        Returns
        -------
        BaseProjection
            ``self``, for chained configuration calls.
        """
        if self.weights is None:
            raise ValueError(
                f"{type(self).__name__}.weights must be set before configure()."
            )
        if self.source_cvar is None or self.target_cvar is None:
            raise ValueError(
                f"{type(self).__name__}.source_cvar and target_cvar must be set before configure()."
            )
        self.source_cvar = np.atleast_1d(self.source_cvar)
        self.target_cvar = np.atleast_1d(self.target_cvar)

        self._finalize_weights_and_delays()

        if self.target_scales is not None and len(self.target_scales) != len(self.target_cvar):
            raise ValueError(
                f"target_scales length ({len(self.target_scales)}) must equal "
                f"target_cvar length ({len(self.target_cvar)})."
            )

        self._horizon = max(1, int(self.max_delay) + 1)
        return self

    def reset(self, cv=None, dt=None):
        """Update conduction velocity and/or dt and recompute integer delays.

        Parameters
        ----------
        cv : float, optional
            New conduction velocity (if provided).
        dt : float, optional
            New integration time step (if provided).
        """
        if cv is not None:
            cv_f = float(cv)
            if not np.isfinite(cv_f) or cv_f <= 0.0:
                raise ValueError(f"Conduction velocity cv must be finite and > 0, got {cv!r}")
            self.cv = cv_f
        if dt is not None:
            dt_f = float(dt)
            if not np.isfinite(dt_f) or dt_f <= 0.0:
                raise ValueError(f"Time step dt must be finite and > 0, got {dt!r}")
            self.dt = dt_f
        has_nonzero_lengths = (
            self.lengths is not None
            and self.lengths.nnz > 0
            and self.lengths.data.size > 0
            and bool(np.any(self.lengths.data != 0))
        )
        if has_nonzero_lengths:
            if self.cv is None or self.dt is None:
                raise ValueError(
                    "cv and dt must be provided if lengths are non-zero and non-empty."
                )
            if not np.isfinite(float(self.cv)) or float(self.cv) <= 0.0:
                raise ValueError(f"cv must be finite and > 0, got {self.cv!r}")
            if not np.isfinite(float(self.dt)) or float(self.dt) <= 0.0:
                raise ValueError(f"dt must be finite and > 0, got {self.dt!r}")
            self.idelays = np.round(
                self.lengths.data / self.cv / self.dt
            ).astype(np.int_)
        else:
            self.idelays = np.zeros(self.weights.nnz, dtype=np.int_)
        self.max_delay = int(np.max(self.idelays)) if self.idelays.size > 0 else 0
        new_horizon = max(1, self.max_delay + 1)
        if getattr(self, "_history_buffer", None) is not None:
            old_buf = self._history_buffer
            if new_horizon != self._horizon or old_buf.shape[-1] != new_horizon:
                n_vars, n_nodes, n_modes, _ = old_buf.shape
                self._history_buffer = np.zeros(
                    (n_vars, n_nodes, n_modes, new_horizon), dtype=old_buf.dtype
                )
            else:
                old_buf.fill(0.0)
        self._horizon = new_horizon
        self._snapshot_finalized()
        return self

    def configure_buffer(self, n_vars_src: int, n_nodes_src: int, n_modes_src: int):
        """Allocate and zero-initialise the circular history buffer.

        The buffer shape is
        ``(n_vars_src, n_nodes_src, n_modes_src, horizon)`` where
        ``horizon = max_delay + 1``.  A horizon of at least 1 is
        guaranteed so that even a zero-delay projection can store the
        previous step's state.

        Parameters
        ----------
        n_vars_src : int
            Number of state variables in the source (``model.nvar``).
        n_nodes_src : int
            Number of nodes in the source subnetwork.
        n_modes_src : int
            Number of modes in the source model
            (``model.number_of_modes``).
        """
        if self.weights is not None and (not self._csr_initialized or self.idelays is None):
            self._finalize_weights_and_delays()
        if self.source_cvar is not None:
            self.source_cvar = np.atleast_1d(self.source_cvar)
        if self.target_cvar is not None:
            self.target_cvar = np.atleast_1d(self.target_cvar)

        # Validate target_scales length when provided
        if self.target_scales is not None:
            if self.target_cvar is None:
                raise ValueError("target_scales requires target_cvar to be set.")
            if len(self.target_scales) != len(self.target_cvar):
                raise ValueError(
                    f"target_scales length ({len(self.target_scales)}) must equal "
                    f"target_cvar length ({len(self.target_cvar)})."
                )

        # Horizon = max_delay + 1, matching classic TVB n_time
        self._horizon = max(1, int(self.max_delay) + 1)

        buffer_shape = (n_vars_src, n_nodes_src, n_modes_src, self._horizon)
        self._history_buffer = np.zeros(buffer_shape, "f")

    def update_buffer(self, current_src_state: np.ndarray, t: int):
        """Write the current source state into the circular history buffer.

        The slot written is ``t % horizon``, overwriting the state that is
        exactly ``horizon`` steps old.

        Parameters
        ----------
        current_src_state : ndarray, shape (n_vars_src, n_nodes_src, n_modes_src)
            Full source state at the current time step.
        t : int
            Current time step index (used to select the buffer slot).
        """
        buffer_idx = t % self._horizon
        # Store the full state, not just the source_cvar subset
        # Extraction happens in apply() when reading from buffer
        self._history_buffer[..., buffer_idx] = current_src_state

    def apply(
        self, tgt: np.ndarray, t: int, mode_map: np.ndarray, x_i=None,
        target_state_cvar=None,
    ):
        """Compute delayed weighted coupling and accumulate into the target array.

        Reads delayed source states from the internal history buffer,
        applies the sparse weights and optional coupling function, then
        adds the result to the appropriate coupling variables of ``tgt``.

        For each non-zero weight entry *k* connecting source node *j* to
        target node *i*, the delayed state is read from buffer slot
        ``(t - 1 - idelays[k] + horizon) % horizon``.  Using ``t - 1``
        ensures that coupling at step *t* uses the state from step
        ``t - 1 - idelays``, matching the classic TVB delay convention.

        Parameters
        ----------
        tgt : ndarray, shape (n_vars_tgt, n_nodes_tgt, n_modes_tgt)
            Target coupling-variable array.  The slices indexed by
            ``target_cvar`` are incremented in-place.
        t : int
            Current time step index.
        mode_map : ndarray, shape (n_modes_src, n_modes_tgt)
            Linear map from source modes to target modes applied after
            the weighted sum.  For intra-subnetwork coupling this is the
            identity matrix; for inter-subnetwork coupling it may
            re-weight or collapse mode contributions.
        x_i : ndarray, shape (n_vars_tgt, n_nodes_tgt, n_modes_tgt), optional
            Current target subnetwork state.  When provided and the
            coupling function's ``pre()`` method accepts two arguments,
            the target state at the coupling variables is expanded to
            per-edge shape and passed as the second argument to
            ``cfun.pre()``.  This enables coupling functions like
            ``Difference`` and ``Kuramoto`` to compute expressions that
            depend on both source and target activity (e.g.
            ``x_j - x_i`` or ``sin(x_j - x_i)``).

        Raises
        ------
        ValueError
            If ``source_cvar.size`` and ``target_cvar.size`` are both
            greater than 1 and unequal (ambiguous cvar mapping).
        """

        # Calculate time indices into the circular history buffer
        # Shape: (nnz,) where nnz is number of non-zero weights/lengths
        # Use t - 1 to match classic TVB simulator delay model:
        # coupling at step t uses state from step t-1-idelays
        time_indices = (t - 1 - self.idelays + self._horizon) % self._horizon

        # Gather delayed states from the internal history buffer
        # Indexing: [source_cvar_indices, node_indices, mode_indices, time_indices]
        # source_cvar needs shape (n_source_cvar, 1) for broadcasting
        # weights.indices gives the source node indices for each non-zero weight
        # We need all modes from the source, hence ':' for mode dimension
        delayed_states = self._history_buffer[
            self.source_cvar[:, np.newaxis],  # Shape (n_src_cvar, 1)
            self.weights.indices,  # Shape (nnz,) -> Source node indices
            :,  # All source modes
            time_indices,  # Shape (nnz,) -> Time index for each connection
        ]
        # Result shape: (n_src_cvar, nnz, n_src_modes)

        # Apply pre-scaling coupling function per-edge before weighting
        if self.cfun is not None:
            if x_i is not None:
                if "x_i" in inspect.signature(self.cfun.pre).parameters:
                    # Derive per-edge target state from x_i.
                    # In CSR format, for entry ptr the target node (row) can be
                    # recovered from indptr: row_indices[ptr] = row containing ptr.
                    row_indices = np.repeat(
                        np.arange(self.weights.shape[0]),
                        np.diff(self.weights.indptr),
                    )
                    # x_i has shape (n_vars_tgt, n_nodes_tgt, n_modes_tgt).
                    # Extract target state at the coupling variables for each
                    # target node, giving per-edge x_i with shape
                    # (n_tgt_cvar, nnz, n_modes_tgt).
                    state_cvar = (self.target_cvar if target_state_cvar is None
                                  else target_state_cvar)
                    x_i_per_edge = x_i[state_cvar[:, np.newaxis], row_indices, :]
                    # Handle shape mismatch between source and target cvar dims.
                    # When cvar counts match, expand x_i_per_edge to align with
                    # delayed_states along axis 0 for element-wise pre().
                    n_sc = self.source_cvar.size
                    n_tc = self.target_cvar.size
                    if n_sc == n_tc:
                        delayed_states = self.cfun.pre(delayed_states, x_i_per_edge)
                    elif n_sc == 1 and n_tc > 1:
                        # Broadcast single source cvar across multiple target cvars
                        delayed_states = self.cfun.pre(delayed_states, x_i_per_edge)
                    elif n_tc == 1 and n_sc > 1:
                        # Broadcast single target cvar across multiple source cvars
                        delayed_states = self.cfun.pre(delayed_states, x_i_per_edge)
                    else:
                        raise ValueError(
                            f"Cannot pass x_i to pre(): source_cvar size ({n_sc}) "
                            f"and target_cvar size ({n_tc}) are both > 1 and "
                            f"unequal. The shape semantics are ambiguous."
                        )
                else:
                    delayed_states = self.cfun.pre(delayed_states)
            else:
                delayed_states = self.cfun.pre(delayed_states)

        # Detect cvar collapse: when a multi-cvar pre() (e.g. SigmoidalJansenRit
        # or PreSigmoidal in dynamic mode) collapses N source cvars into 1
        # output, the first dimension of delayed_states shrinks.  We record
        # the effective cvar count for the downstream accumulation logic.
        effective_n_src_cvar = delayed_states.shape[0]

        # Apply weights element-wise
        # weights.data has shape (nnz,)
        # Need to reshape weights.data for broadcasting: (1, nnz, 1)
        weighted_delayed = self.weights.data[np.newaxis, :, np.newaxis] * delayed_states
        # Result shape: (n_src_cvar, nnz, n_src_modes)

        # Sum inputs per target node using reduceat
        # self.weights.indptr defines the start/end points for summation over nnz axis
        summed_input = np.add.reduceat(
            weighted_delayed,
            self.weights.indptr[:-1],
            axis=1,  # Sum along the nnz dimension
        )
        # Result shape: (n_src_cvar, n_target_nodes, n_src_modes)
        # Note: n_target_nodes comes from the structure of the CSR matrix (number of rows)

        # Apply post-scaling coupling function if provided
        # Order: post is applied BEFORE scale, giving C_i = scale * post(sum).
        # This matches the docstring convention and the classic TVB order
        # where coupling functions are applied before any projection-specific
        # scaling factor.  For nonlinear post() (e.g., Sigmoidal), the
        # order matters: post(sum) * scale != post(scale * sum).
        if self.cfun is not None:
            summed_input = self.cfun.post(summed_input)

        # Apply scaling factor after post()
        scaled_input = self.scale * summed_input

        # Apply mode mapping
        # mode_map shape: (n_src_modes, n_target_modes)
        # Need matrix multiplication: (n_src_cvar, n_target_nodes, n_src_modes) @ (n_src_modes, n_target_modes)
        # Result shape: (n_src_cvar, n_target_nodes, n_target_modes)
        aff = scaled_input @ mode_map

        # Apply to target coupling variables
        # tgt shape: (n_target_vars, n_target_nodes, n_target_modes)
        # target_cvar shape: (n_target_cvar,)
        # Use effective_n_src_cvar instead of source_cvar.size to handle
        # cvar-collapsing coupling functions (e.g. SigmoidalJansenRit 2→1).
        if self.target_cvar.size == 1:
            # If only one target cvar, sum contributions from all source cvars
            # Sum along axis 0 (source_cvar dimension)
            # Result shape: (n_target_nodes, n_target_modes)
            summed_aff = aff.sum(axis=0)
            if self.target_scales is not None:
                summed_aff = summed_aff * self.target_scales[0]
            # Add to the single target cvar across all nodes/modes
            tgt[self.target_cvar[0], :, :] += summed_aff
        elif effective_n_src_cvar == 1:
            # If only one effective source cvar (possibly collapsed from N),
            # apply its contribution to all target cvars directly.
            # aff has shape (1, n_target_nodes, n_target_modes)
            # Squeeze axis 0 to get shape (n_target_nodes, n_target_modes)
            squeezed_aff = aff.squeeze(axis=0)
            if self.target_scales is not None:
                # target_scales shape (n_target_cvar,) → broadcast over nodes and modes
                squeezed_aff = squeezed_aff * self.target_scales[:, None, None]
            # Add to all target cvars
            tgt[self.target_cvar, :, :] += squeezed_aff
        elif effective_n_src_cvar == self.target_cvar.size:
            # If effective source and target cvars match in number, apply element-wise mapping
            # aff shape: (n_cvar, n_target_nodes, n_target_modes)
            # tgt[target_cvar] shape: (n_cvar, n_target_nodes, n_target_modes)
            if self.target_scales is not None:
                aff = aff * self.target_scales[:, None, None]
            tgt[self.target_cvar, :, :] += aff
        else:
            # Ambiguous case: M effective source cvars to N target cvars
            # Raise error or define specific reduction/broadcasting rule
            raise ValueError(
                f"Unsupported projection: {effective_n_src_cvar} effective source cvars "
                f"to {self.target_cvar.size} target cvars. "
                f"Requires M=1, N=1, or M=N."
            )

    @staticmethod
    def _format_cvar_label(cvar, pending=None) -> str:
        val = pending if pending is not None else cvar
        if val is None:
            return "?"
        if isinstance(val, (str, np.str_)):
            return str(val)
        if isinstance(val, np.ndarray):
            elems = val.ravel().tolist()
            return ",".join(str(x) for x in elems) if elems else "?"
        if isinstance(val, (list, tuple)):
            return ",".join(str(x) for x in val) if val else "?"
        return str(val)

    def _projection_visual_details(self) -> dict:
        from tvb.basic.repr_html import PlotGallery, format_value, matrix_heatmap_html, peek_trait

        details = {}
        weights = peek_trait(self, "weights")
        lengths = peek_trait(self, "lengths")
        cv = peek_trait(self, "cv")
        dt = peek_trait(self, "dt")
        max_delay = peek_trait(self, "max_delay")
        scale = peek_trait(self, "scale", 1.0)
        target_scales = peek_trait(self, "target_scales")
        cfun = peek_trait(self, "cfun")

        plots = []
        if weights is not None:
            w_plot = matrix_heatmap_html(
                weights,
                title="weights",
                scale="log1p",
                cmap="viridis",
                display_size=72,
            )
            if w_plot is not None:
                plots.append(w_plot)
        if lengths is not None:
            l_plot = matrix_heatmap_html(
                lengths,
                title="lengths",
                scale="linear",
                cmap="plasma",
                unit="mm",
                display_size=72,
            )
            if l_plot is not None:
                plots.append(l_plot)
        if plots:
            details["_plots"] = PlotGallery(tuple(plots))

        if weights is not None:
            details["weights"] = format_value(weights)
        if lengths is not None:
            details["lengths"] = format_value(lengths)
        if cv is not None:
            details["cv"] = f"{format_value(cv)} mm/ms"
        if dt is not None:
            details["dt"] = f"{format_value(dt)} ms"
        if max_delay is not None:
            details["max_delay"] = f"{max_delay} steps"
        details["scale"] = format_value(scale)
        if target_scales is not None:
            details["target_scales"] = format_value(target_scales)
        details["cfun"] = type(cfun).__name__ if cfun is not None else "Identity"
        return details

    def _projection_subtitle(self):
        from tvb.basic.repr_html import peek_trait

        parts = []
        weights = peek_trait(self, "weights")
        cfun = peek_trait(self, "cfun")
        if weights is not None and hasattr(weights, "shape"):
            shape = weights.shape
            nnz = getattr(weights, "nnz", None)
            if len(shape) == 2:
                w_str = f"{shape[0]}\u00d7{shape[1]}"
                if nnz is not None:
                    w_str += f", nnz={nnz}"
                parts.append(w_str)
        if cfun is not None:
            parts.append(type(cfun).__name__)
        return " | ".join(parts) if parts else None

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, peek_trait

        is_configured = getattr(self, "_history_buffer", None) is not None
        status = ("ready", "Configured") if is_configured else ("unready", "Unconfigured")
        src_c = self._format_cvar_label(
            peek_trait(self, "source_cvar"), getattr(self, "_pending_source_cvar", None)
        )
        tgt_c = self._format_cvar_label(
            peek_trait(self, "target_cvar"), getattr(self, "_pending_target_cvar", None)
        )
        return VisualBlock(
            "single",
            (),
            names=f"{type(self).__name__}[{src_c} \u2192 {tgt_c}]",
            subtitles=self._projection_subtitle(),
            details=self._projection_visual_details(),
            status=status,
        )
