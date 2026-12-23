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

"""Geodesic distance computation facade backed by TVB's core C++17 module.

Exposes the ``tvb-gdist`` API (``compute_gdist``, ``local_gdist_matrix``,
``distance_matrix_of_selected_points``) plus batched multicore helpers
(``compute_gdist_columns``, ``GeodesicMesh``) powered by
``tvb.simulator.backend.cpp._cpp.gdist``, with graceful fallback to the
external ``gdist`` package when the C++ extension is unavailable.
"""

import hashlib
import math
import threading
import weakref

import numpy as np
import scipy.sparse

GEODESIC_INF = 1e100

_UNAVAILABLE_MSG = (
    "Geodesic distance module is unavailable, cannot compute gdist matrix."
)

_BACKEND_LOCK = threading.Lock()
_BACKEND_INITIALIZED = False
_cpp_gdist = None
_cython_gdist = None
_BACKEND = None
_GeodesicMesh = None


def _ensure_backend():
    """Lazily load the compiled geodesic backend on first use.

    Avoids importing ``tvb.simulator.backend.cpp`` or ``_cpp`` merely when
    importing ``tvb.gdist`` or ``tvb.datatypes.surfaces`` (required so classic
    pure-Python ``Simulator(backend='python')`` runs never load ``_cpp``).
    """
    global _BACKEND_INITIALIZED, _cpp_gdist, _cython_gdist, _BACKEND, _GeodesicMesh, GEODESIC_INF
    if _BACKEND_INITIALIZED:
        return _BACKEND
    with _BACKEND_LOCK:
        if _BACKEND_INITIALIZED:
            return _BACKEND
        try:
            from tvb.simulator.backend.cpp._cpp import gdist as cpp_gdist  # type: ignore[attr-defined]

            _cpp_gdist = cpp_gdist
            GEODESIC_INF = float(cpp_gdist.GEODESIC_INF)
            _GeodesicMesh = cpp_gdist.GeodesicMesh
            _BACKEND = "cpp"
        except (ImportError, AttributeError, OSError):
            try:
                import gdist as cython_gdist  # type: ignore[import-not-found]

                _cython_gdist = cython_gdist
                _BACKEND = "cython"
            except (ImportError, AttributeError, OSError):
                _BACKEND = None
        _BACKEND_INITIALIZED = True
    return _BACKEND


def __getattr__(name: str):
    if name == "GeodesicMesh":
        _ensure_backend()
        return _GeodesicMesh
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_SURFACE_MESH_CACHE_LOCK = threading.Lock()
_SURFACE_MESH_CACHE = weakref.WeakKeyDictionary()


def is_available() -> bool:
    """Return True if a compiled geodesic distance backend is available."""
    return _ensure_backend() is not None


def backend_name():
    """Return active geodesic backend name: ``'cpp'``, ``'cython'``, or ``None``."""
    return _ensure_backend()


def _require_backend() -> str:
    backend = _ensure_backend()
    if backend is None:
        raise RuntimeError(_UNAVAILABLE_MSG)
    return backend


def _as_vertices(vertices) -> np.ndarray:
    arr = np.ascontiguousarray(vertices, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"vertices must have shape (N, 3), got {arr.shape}"
        )
    return arr


def _as_int32_array(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.size == 0 and not isinstance(values, np.ndarray):
        return np.ascontiguousarray(raw, dtype=np.int32)
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(
            f"{name} must contain integer values, got dtype {raw.dtype}"
        )
    if raw.size > 0 and raw.dtype != np.int32:
        i32 = np.iinfo(np.int32)
        if int(raw.min()) < i32.min or int(raw.max()) > i32.max:
            raise IndexError(
                f"{name} contains values outside int32 range [{i32.min}, {i32.max}]"
            )
    return np.ascontiguousarray(raw, dtype=np.int32)


def _as_triangles(triangles) -> np.ndarray:
    arr = _as_int32_array(triangles, "triangles")
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"triangles must have shape (F, 3), got {arr.shape}"
        )
    return arr


def _as_indices(indices, name: str) -> np.ndarray:
    arr = _as_int32_array(indices, name)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D integer array, got shape {arr.shape}")
    return arr


def _check_fallback_inputs(
    verts, tris, is_one_indexed, max_distance, n_threads=0, **indices
):
    """Check inputs before calling the external ``gdist`` fallback.

    The C++ backend validates its inputs, but the external ``gdist`` package
    does not: bad indices or meshes can crash the Python process, and other
    bad values are silently accepted. Raise the same errors as the C++ backend.
    """
    max_distance = float(max_distance)
    if math.isnan(max_distance) or max_distance < 0.0:
        raise ValueError("max_distance must be non-negative (or +inf / GEODESIC_INF)")
    if int(n_threads) < 0:
        raise ValueError("n_threads must be >= 0")
    if not np.all(np.isfinite(verts)):
        raise ValueError("Geodesic mesh vertices contain non-finite coordinates")
    offset = 1 if is_one_indexed else 0
    _check_vertex_indices(tris, verts.shape[0], "triangles", offset)
    for name, arr in indices.items():
        _check_vertex_indices(arr, verts.shape[0], name)
    _check_mesh_topology(verts, tris - offset)


def _check_vertex_indices(arr, n_vertices, name, offset=0):
    if arr is None or arr.size == 0:
        return
    if int(arr.min()) < offset or int(arr.max()) >= n_vertices + offset:
        raise IndexError(f"{name} vertex index out of bounds")


def _check_mesh_topology(verts, faces):
    if faces.size == 0:
        return
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    if np.any((a == b) | (b == c) | (a == c)):
        raise ValueError(
            "triangles contain a degenerate triangle with repeated vertices"
        )
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if counts.max() > 2:
        raise ValueError(
            "mesh is non-manifold: edge shared by more than 2 triangles"
        )
    lengths = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    if not np.all(lengths > 1e-50):
        raise ValueError("Geodesic mesh contains degenerate zero-length edge")


def _csc_from_tuple(data, indices, indptr, n: int) -> scipy.sparse.csc_matrix:
    mat = scipy.sparse.csc_matrix(
        (data, indices, indptr), shape=(n, n), copy=False
    )
    mat.has_sorted_indices = True
    mat.has_canonical_format = True
    return mat


def get_cached_surface_mesh(surface, is_one_indexed: bool = False):
    """Return a cached ``GeodesicMesh`` for ``surface``, rebuilding on mutation."""
    backend = _require_backend()
    if backend != "cpp":
        raise RuntimeError(
            "GeodesicMesh cache requires the core C++ _cpp.gdist backend."
        )
    if surface.vertices is None or surface.triangles is None:
        raise ValueError("Surface vertices and triangles must be set.")

    verts = _as_vertices(surface.vertices)
    tris = _as_triangles(surface.triangles)
    key = (
        verts.shape,
        tris.shape,
        bool(is_one_indexed),
        hashlib.blake2b(memoryview(verts), digest_size=16).digest(),
        hashlib.blake2b(memoryview(tris), digest_size=16).digest(),
    )

    with _SURFACE_MESH_CACHE_LOCK:
        cached = _SURFACE_MESH_CACHE.get(surface)
        if cached is not None and cached[0] == key:
            return cached[1]

    mesh = _cpp_gdist.GeodesicMesh(verts, tris, is_one_indexed=is_one_indexed)

    with _SURFACE_MESH_CACHE_LOCK:
        cached = _SURFACE_MESH_CACHE.get(surface)
        if cached is not None and cached[0] == key:
            return cached[1]
        _SURFACE_MESH_CACHE[surface] = (key, mesh)
    return mesh


def compute_gdist(
    vertices,
    triangles,
    source_indices=None,
    target_indices=None,
    max_distance: float = GEODESIC_INF,
    is_one_indexed: bool = False,
) -> np.ndarray:
    """Compute exact geodesic distance from ``source_indices`` on a triangle mesh."""
    backend = _require_backend()
    verts = _as_vertices(vertices)
    tris = _as_triangles(triangles)
    srcs = None if source_indices is None else _as_indices(source_indices, "source_indices")
    trgs = None if target_indices is None else _as_indices(target_indices, "target_indices")

    if backend == "cpp":
        return _cpp_gdist.compute_gdist(
            verts,
            tris,
            source_indices=srcs,
            target_indices=trgs,
            max_distance=float(max_distance),
            is_one_indexed=bool(is_one_indexed),
        )

    _check_fallback_inputs(
        verts, tris, is_one_indexed, max_distance,
        source_indices=srcs, target_indices=trgs,
    )
    if srcs is None and verts.shape[0] == 0:
        # External gdist defaults the source to vertex 0, which does not
        # exist on an empty mesh; the C++ backend uses no source instead.
        return np.empty(0, dtype=np.float64)
    kwd = {
        "source_indices": srcs,
        "target_indices": trgs,
        "max_distance": float(max_distance),
        "is_one_indexed": bool(is_one_indexed),
    }
    return _cython_gdist.compute_gdist(verts, tris, **kwd)


def compute_gdist_columns(
    vertices,
    triangles,
    focal_indices,
    max_distance: float = GEODESIC_INF,
    is_one_indexed: bool = False,
    *,
    n_threads: int = 0,
) -> np.ndarray:
    """Compute geodesic distance columns for multiple single focal vertices in parallel."""
    backend = _require_backend()
    verts = _as_vertices(vertices)
    tris = _as_triangles(triangles)
    foci = _as_indices(focal_indices, "focal_indices")

    if backend == "cpp":
        return _cpp_gdist.compute_gdist_columns(
            verts,
            tris,
            foci,
            max_distance=float(max_distance),
            is_one_indexed=bool(is_one_indexed),
            n_threads=int(n_threads),
        )

    _check_fallback_inputs(
        verts, tris, is_one_indexed, max_distance, n_threads, focal_indices=foci
    )
    out = np.zeros((verts.shape[0], foci.shape[0]), dtype=np.float64)
    for k, focal in enumerate(foci):
        out[:, k] = _cython_gdist.compute_gdist(
            verts,
            tris,
            source_indices=np.array([focal], dtype=np.int32),
            max_distance=float(max_distance),
            is_one_indexed=bool(is_one_indexed),
        )
    return out


def local_gdist_matrix(
    vertices,
    triangles,
    max_distance: float = GEODESIC_INF,
    is_one_indexed: bool = False,
    *,
    n_threads: int = 0,
) -> scipy.sparse.csc_matrix:
    """Compute sparse CSC matrix of geodesic distances within ``max_distance``."""
    backend = _require_backend()
    verts = _as_vertices(vertices)
    tris = _as_triangles(triangles)

    if backend == "cpp":
        data, indices, indptr, n = _cpp_gdist.local_gdist_matrix_csc(
            verts,
            tris,
            max_distance=float(max_distance),
            is_one_indexed=bool(is_one_indexed),
            n_threads=int(n_threads),
        )
        return _csc_from_tuple(data, indices, indptr, n)

    _check_fallback_inputs(verts, tris, is_one_indexed, max_distance, n_threads)
    return _cython_gdist.local_gdist_matrix(
        verts,
        tris,
        max_distance=float(max_distance),
        is_one_indexed=bool(is_one_indexed),
    )


def distance_matrix_of_selected_points(
    vertices,
    triangles,
    points,
    max_distance: float = GEODESIC_INF,
    is_one_indexed: bool = False,
    *,
    n_threads: int = 0,
) -> scipy.sparse.csc_matrix:
    """Compute symmetric sparse CSC matrix of pairwise distances among ``points``."""
    backend = _require_backend()
    verts = _as_vertices(vertices)
    tris = _as_triangles(triangles)
    pts = _as_indices(points, "points")

    if backend == "cpp":
        data, indices, indptr, n = _cpp_gdist.distance_matrix_of_selected_points_csc(
            verts,
            tris,
            pts,
            max_distance=float(max_distance),
            is_one_indexed=bool(is_one_indexed),
            n_threads=int(n_threads),
        )
        return _csc_from_tuple(data, indices, indptr, n)

    _check_fallback_inputs(
        verts, tris, is_one_indexed, max_distance, n_threads, points=pts
    )
    return _cython_gdist.distance_matrix_of_selected_points(
        verts,
        tris,
        pts,
        max_distance=float(max_distance),
        is_one_indexed=bool(is_one_indexed),
    )


def surface_compute_gdist(
    surface,
    source_indices=None,
    target_indices=None,
    max_distance: float = GEODESIC_INF,
) -> np.ndarray:
    """Compute geodesic distance on a TVB ``Surface`` using its cached mesh when available."""
    backend = _require_backend()
    srcs = None if source_indices is None else _as_indices(source_indices, "source_indices")
    trgs = None if target_indices is None else _as_indices(target_indices, "target_indices")
    if backend == "cpp":
        mesh = get_cached_surface_mesh(surface)
        return mesh.compute_gdist(
            source_indices=srcs,
            target_indices=trgs,
            max_distance=float(max_distance),
        )
    return compute_gdist(
        surface.vertices,
        surface.triangles,
        source_indices=srcs,
        target_indices=trgs,
        max_distance=float(max_distance),
    )


def surface_local_gdist_matrix(
    surface,
    max_distance: float = GEODESIC_INF,
    *,
    n_threads: int = 0,
) -> scipy.sparse.csc_matrix:
    """Compute local geodesic distance CSC matrix on a TVB ``Surface`` using its cached mesh."""
    backend = _require_backend()
    if backend == "cpp":
        mesh = get_cached_surface_mesh(surface)
        data, indices, indptr, n = mesh.local_gdist_matrix_csc(
            max_distance=float(max_distance),
            n_threads=int(n_threads),
        )
        return _csc_from_tuple(data, indices, indptr, n)
    return local_gdist_matrix(
        surface.vertices,
        surface.triangles,
        max_distance=float(max_distance),
        n_threads=int(n_threads),
    )


def surface_compute_gdist_columns(
    surface,
    focal_indices,
    max_distance: float = GEODESIC_INF,
    *,
    n_threads: int = 0,
) -> np.ndarray:
    """Compute geodesic distance columns on a TVB ``Surface`` using its cached mesh."""
    backend = _require_backend()
    foci = _as_indices(focal_indices, "focal_indices")
    if backend == "cpp":
        mesh = get_cached_surface_mesh(surface)
        return mesh.compute_gdist_columns(
            foci,
            max_distance=float(max_distance),
            n_threads=int(n_threads),
        )
    return compute_gdist_columns(
        surface.vertices,
        surface.triangles,
        foci,
        max_distance=float(max_distance),
        n_threads=int(n_threads),
    )


__all__ = [
    "GEODESIC_INF",
    "GeodesicMesh",
    "backend_name",
    "compute_gdist",
    "compute_gdist_columns",
    "distance_matrix_of_selected_points",
    "get_cached_surface_mesh",
    "is_available",
    "local_gdist_matrix",
    "surface_compute_gdist",
    "surface_compute_gdist_columns",
    "surface_local_gdist_matrix",
]
