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

"""Parity, regression, multicore determinism, and cache-safety tests for tvb.gdist."""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse

from tvb import gdist as tvb_gdist
from tvb.datatypes import equations, local_connectivity, patterns, surfaces


def _import_legacy_cython_gdist():
    cython_gdist = pytest.importorskip("gdist")
    if cython_gdist is tvb_gdist:
        pytest.skip("Legacy external Cython gdist module is shadowed")
    return cython_gdist


class _FallbackStub:
    """Stands in for the external gdist package and fails if any call reaches it."""

    def __getattr__(self, name):
        raise AssertionError(f"invalid input reached the gdist fallback ({name})")


@pytest.fixture
def gdist_fallback_stub(monkeypatch):
    monkeypatch.setattr(tvb_gdist, "_ensure_backend", lambda: "cython")
    monkeypatch.setattr(tvb_gdist, "_cython_gdist", _FallbackStub())


def _make_flat_grid_11x11(one_indexed: bool = False):
    """Build an 11x11 flat regular triangular grid (121 vertices, 200 triangles)."""
    xs = 1.5 + 0.2 * np.arange(11, dtype=np.float64)
    ys = -1.0 + 0.2 * np.arange(11, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.column_stack(
        [gx.ravel(), gy.ravel(), np.zeros(121, dtype=np.float64)]
    ).astype(np.float64)
    offset = 1 if one_indexed else 0
    tris = []
    for i in range(10):
        for j in range(10):
            v00 = i * 11 + j + offset
            v01 = v00 + 1
            v10 = (i + 1) * 11 + j + offset
            v11 = v10 + 1
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    triangles = np.asarray(tris, dtype=np.int32)
    return vertices, triangles


def _make_curved_sphere_mesh(subdivisions: int = 3):
    """Build a deterministic closed manifold curved mesh via icosahedron subdivision."""
    phi = (1.0 + np.sqrt(5.0)) * 0.5
    verts = np.array(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )

    verts_list = verts.tolist()
    for _ in range(subdivisions):
        edge_mid = {}
        new_faces = []

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in edge_mid:
                return edge_mid[key]
            va = np.asarray(verts_list[a], dtype=np.float64)
            vb = np.asarray(verts_list[b], dtype=np.float64)
            vm = (va + vb) * 0.5
            vm /= np.linalg.norm(vm)
            idx = len(verts_list)
            verts_list.append(vm.tolist())
            edge_mid[key] = idx
            return idx

        for a, b, c in faces:
            ab = _mid(int(a), int(b))
            bc = _mid(int(b), int(c))
            ca = _mid(int(c), int(a))
            new_faces.extend(
                [
                    [a, ab, ca],
                    [b, bc, ab],
                    [c, ca, bc],
                    [ab, bc, ca],
                ]
            )
        faces = np.asarray(new_faces, dtype=np.int32)

    return np.asarray(verts_list, dtype=np.float64), faces


def _assert_csc_allclose(m_cpp, m_ref, rtol: float = 1e-12, atol: float = 1e-12):
    assert type(m_cpp) is scipy.sparse.csc_matrix
    assert m_cpp.shape == m_ref.shape
    assert m_cpp.has_sorted_indices
    if not m_ref.has_sorted_indices:
        m_ref = m_ref.copy()
        m_ref.sort_indices()
    assert np.array_equal(m_cpp.indptr, m_ref.indptr)
    assert np.array_equal(m_cpp.indices, m_ref.indices)
    np.testing.assert_allclose(m_cpp.data, m_ref.data, rtol=rtol, atol=atol)


def test_cpp_backend_active():
    assert tvb_gdist.is_available()
    assert tvb_gdist.backend_name() == "cpp"
    assert tvb_gdist.GeodesicMesh is not None


def test_importing_gdist_and_surfaces_does_not_eagerly_import_cpp():
    """Importing tvb.gdist or tvb.datatypes.surfaces must not load backend.cpp or _cpp."""
    code = (
        "import sys\n"
        "from tvb import gdist\n"
        "from tvb.datatypes import surfaces, local_connectivity, patterns\n"
        "bad = [m for m in sys.modules if 'backend.cpp' in m or '._cpp' in m or m == '_cpp']\n"
        "assert not bad, f'Unexpected eager C++ imports: {bad}'\n"
        "assert gdist.backend_name() == 'cpp'\n"
        "assert gdist.GeodesicMesh is not None\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_compute_gdist_finite_max_distance_exact_boundary_and_cutoff():
    """Regression: finite max_distance preserves == max_distance and masks > max_distance to inf."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    triangles = np.array([[0, 1, 2], [1, 3, 4], [1, 4, 2]], dtype=np.int32)
    expected = np.array([0.0, 1.0, 1.0, np.inf, np.inf], dtype=np.float64)

    d = tvb_gdist.compute_gdist(
        vertices,
        triangles,
        source_indices=np.array([0], dtype=np.int32),
        max_distance=1.0,
    )
    np.testing.assert_allclose(d, expected, rtol=1e-12, atol=1e-12)
    assert np.array_equal(np.isinf(d), np.isinf(expected))

    surf = surfaces.Surface(vertices=vertices, triangles=triangles)
    surf.configure()
    d_surf = surf.geodesic_distance(np.array([0], dtype=np.int32), max_dist=1.0)
    np.testing.assert_allclose(d_surf, expected, rtol=1e-12, atol=1e-12)
    assert np.array_equal(np.isinf(d_surf), np.isinf(expected))


def test_compute_gdist_finite_max_distance_flat_grid_no_1e100_leak():
    """Regression: unreached vertices under finite max_distance must be np.inf, never 1e100."""
    vertices, triangles = _make_flat_grid_11x11()
    d = tvb_gdist.compute_gdist(
        vertices,
        triangles,
        source_indices=np.array([0], dtype=np.int32),
        max_distance=0.4,
    )
    euclid = np.linalg.norm(vertices - vertices[0], axis=1)
    within = euclid <= 0.4 + 1e-12
    assert np.sum(~within) == 115
    assert np.all(np.isfinite(d[within]))
    assert np.all(d[within] <= 0.4 + 1e-12)
    assert np.all(np.isinf(d[~within]))


@pytest.mark.xfail(
    strict=True,
    reason="Legacy Cython tvb-gdist 2.9.2 bug: distances == max_distance masking",
)
def test_legacy_cython_gdist_finite_max_distance_bug_xfail():
    """Verify the legacy Cython gdist module reproduces the known max_distance bug."""
    cython_gdist = _import_legacy_cython_gdist()
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    triangles = np.array([[0, 1, 2], [1, 3, 4], [1, 4, 2]], dtype=np.int32)
    d = cython_gdist.compute_gdist(
        vertices,
        triangles,
        source_indices=np.array([0], dtype=np.int32),
        max_distance=1.0,
    )
    expected = np.array([0.0, 1.0, 1.0, np.inf, np.inf], dtype=np.float64)
    np.testing.assert_allclose(d, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("one_indexed", [False, True])
def test_parity_flat_grid_against_legacy_cython(one_indexed):
    cython_gdist = _import_legacy_cython_gdist()
    vertices, triangles = _make_flat_grid_11x11(one_indexed=one_indexed)

    # Default source & no targets
    d_cpp = tvb_gdist.compute_gdist(vertices, triangles, is_one_indexed=one_indexed)
    d_cy = cython_gdist.compute_gdist(vertices, triangles, is_one_indexed=one_indexed)
    np.testing.assert_allclose(d_cpp, d_cy, rtol=1e-12, atol=1e-12)

    # Multi-source & explicit targets
    srcs = np.array([1, 60], dtype=np.int32)
    trgs = np.array([2, 15, 90, 120], dtype=np.int32)
    d_cpp = tvb_gdist.compute_gdist(
        vertices, triangles, source_indices=srcs, target_indices=trgs, is_one_indexed=one_indexed
    )
    d_cy = cython_gdist.compute_gdist(
        vertices, triangles, source_indices=srcs, target_indices=trgs, is_one_indexed=one_indexed
    )
    np.testing.assert_allclose(d_cpp, d_cy, rtol=1e-12, atol=1e-12)

    # local_gdist_matrix full & bounded
    for max_dist in (tvb_gdist.GEODESIC_INF, 0.3):
        m_cpp = tvb_gdist.local_gdist_matrix(
            vertices, triangles, max_distance=max_dist, is_one_indexed=one_indexed
        )
        m_cy = cython_gdist.local_gdist_matrix(
            vertices, triangles, max_distance=max_dist, is_one_indexed=one_indexed
        )
        _assert_csc_allclose(m_cpp, m_cy)


def test_parity_curved_sphere_mesh_against_legacy_cython():
    cython_gdist = _import_legacy_cython_gdist()
    vertices, triangles = _make_curved_sphere_mesh(subdivisions=3)

    srcs = np.array([0, 42, 150], dtype=np.int32)
    d_cpp = tvb_gdist.compute_gdist(vertices, triangles, source_indices=srcs)
    d_cy = cython_gdist.compute_gdist(vertices, triangles, source_indices=srcs)
    np.testing.assert_allclose(d_cpp, d_cy, rtol=1e-12, atol=1e-12)

    # Great-circle arc length on unit sphere check as well
    d_single = tvb_gdist.compute_gdist(
        vertices, triangles, source_indices=np.array([0], dtype=np.int32)
    )
    d_single_cy = cython_gdist.compute_gdist(
        vertices, triangles, source_indices=np.array([0], dtype=np.int32)
    )
    np.testing.assert_allclose(d_single, d_single_cy, rtol=1e-12, atol=1e-12)

    m_cpp = tvb_gdist.local_gdist_matrix(vertices, triangles, max_distance=0.8)
    m_cy = cython_gdist.local_gdist_matrix(vertices, triangles, max_distance=0.8)
    _assert_csc_allclose(m_cpp, m_cy)


def test_parity_tvb_surfaces_against_legacy_cython():
    cython_gdist = _import_legacy_cython_gdist()
    pytest.importorskip("tvb_data")

    eeg = surfaces.EEGCap.from_file()
    eeg_v = np.ascontiguousarray(eeg.vertices, dtype=np.float64)
    eeg_t = np.ascontiguousarray(eeg.triangles, dtype=np.int32)
    srcs = np.array([0, 50, 200], dtype=np.int32)
    trgs = np.array([1, 100, 500, 1081], dtype=np.int32)

    np.testing.assert_allclose(
        tvb_gdist.compute_gdist(eeg_v, eeg_t),
        cython_gdist.compute_gdist(eeg_v, eeg_t),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tvb_gdist.compute_gdist(eeg_v, eeg_t, source_indices=srcs),
        cython_gdist.compute_gdist(eeg_v, eeg_t, source_indices=srcs),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tvb_gdist.compute_gdist(eeg_v, eeg_t, source_indices=srcs, target_indices=trgs),
        cython_gdist.compute_gdist(eeg_v, eeg_t, source_indices=srcs, target_indices=trgs),
        rtol=1e-12,
        atol=1e-12,
    )
    _assert_csc_allclose(
        tvb_gdist.local_gdist_matrix(eeg_v, eeg_t),
        cython_gdist.local_gdist_matrix(eeg_v, eeg_t),
    )

    skull = surfaces.BrainSkull.from_file()
    sk_v = np.ascontiguousarray(skull.vertices, dtype=np.float64)
    sk_t = np.ascontiguousarray(skull.triangles, dtype=np.int32)
    np.testing.assert_allclose(
        tvb_gdist.compute_gdist(sk_v, sk_t, source_indices=srcs),
        cython_gdist.compute_gdist(sk_v, sk_t, source_indices=srcs),
        rtol=1e-12,
        atol=1e-12,
    )
    _assert_csc_allclose(
        tvb_gdist.local_gdist_matrix(sk_v, sk_t, max_distance=25.0),
        cython_gdist.local_gdist_matrix(sk_v, sk_t, max_distance=25.0),
    )

    cortex = surfaces.CorticalSurface.from_file()
    cx_v = np.ascontiguousarray(cortex.vertices, dtype=np.float64)
    cx_t = np.ascontiguousarray(cortex.triangles, dtype=np.int32)
    d_cx_cpp = tvb_gdist.compute_gdist(
        cx_v, cx_t, source_indices=np.array([0], dtype=np.int32)
    )
    d_cx_cy = cython_gdist.compute_gdist(
        cx_v, cx_t, source_indices=np.array([0], dtype=np.int32)
    )
    assert np.array_equal(np.isinf(d_cx_cpp), np.isinf(d_cx_cy))
    assert np.any(np.isinf(d_cx_cpp))  # opposite hemisphere is unreachable
    finite_mask = np.isfinite(d_cx_cpp)
    np.testing.assert_allclose(
        d_cx_cpp[finite_mask], d_cx_cy[finite_mask], rtol=1e-12, atol=1e-12
    )

    _assert_csc_allclose(
        tvb_gdist.local_gdist_matrix(cx_v, cx_t, max_distance=25.0),
        cython_gdist.local_gdist_matrix(cx_v, cx_t, max_distance=25.0),
    )


def test_distance_matrix_of_selected_points_parity_and_cutoff():
    cython_gdist = _import_legacy_cython_gdist()

    vertices, triangles = _make_flat_grid_11x11()
    pts = np.array([2, 5, 10, 12, 14, 16], dtype=np.int32)
    m_cpp = tvb_gdist.distance_matrix_of_selected_points(vertices, triangles, pts)
    m_cy = cython_gdist.distance_matrix_of_selected_points(vertices, triangles, pts)
    _assert_csc_allclose(m_cpp, m_cy)
    assert m_cpp.nnz == len(pts) * (len(pts) - 1)

    # Finite cutoff omits entries > max_distance
    m_cut = tvb_gdist.distance_matrix_of_selected_points(
        vertices, triangles, pts, max_distance=0.5
    )
    assert m_cut.has_sorted_indices
    assert m_cut.nnz < m_cpp.nnz
    assert np.all(m_cut.data > 0.0)
    assert np.all(m_cut.data <= 0.5 + 1e-12)
    assert (abs(m_cut - m_cut.T) > 1e-12).nnz == 0

    # CorticalSurface selected points across both hemispheres
    pytest.importorskip("tvb_data")
    cortex = surfaces.CorticalSurface.from_file()
    cx_v = np.ascontiguousarray(cortex.vertices, dtype=np.float64)
    cx_t = np.ascontiguousarray(cortex.triangles, dtype=np.int32)
    # Pick 20 vertices in the first hemisphere so all pairs are finite for cython parity
    cx_pts = np.linspace(0, 4000, 20, dtype=np.int32)
    m_cx_cpp = tvb_gdist.distance_matrix_of_selected_points(cx_v, cx_t, cx_pts)
    m_cx_cy = cython_gdist.distance_matrix_of_selected_points(cx_v, cx_t, cx_pts)
    _assert_csc_allclose(m_cx_cpp, m_cx_cy)


def test_multicore_bitwise_determinism():
    pytest.importorskip("tvb_data")
    eeg = surfaces.EEGCap.from_file()
    v = np.ascontiguousarray(eeg.vertices, dtype=np.float64)
    t = np.ascontiguousarray(eeg.triangles, dtype=np.int32)

    m1 = tvb_gdist.local_gdist_matrix(v, t, max_distance=60.0, n_threads=1)
    m4 = tvb_gdist.local_gdist_matrix(v, t, max_distance=60.0, n_threads=4)
    m0 = tvb_gdist.local_gdist_matrix(v, t, max_distance=60.0, n_threads=0)
    for m_other in (m4, m0):
        assert np.array_equal(m1.indptr, m_other.indptr)
        assert np.array_equal(m1.indices, m_other.indices)
        assert np.array_equal(m1.data, m_other.data)


def test_compute_gdist_columns_and_stimuli_surface_parity():
    pytest.importorskip("tvb_data")
    cortex = surfaces.CorticalSurface.from_file()
    cortex.configure()
    cx_v = np.ascontiguousarray(cortex.vertices, dtype=np.float64)
    cx_t = np.ascontiguousarray(cortex.triangles, dtype=np.int32)

    foci_tris = np.array([0, 100, 2500, 15000, 25000], dtype=np.int32)
    stim = patterns.StimuliSurface(
        surface=cortex,
        spatial=equations.DoubleGaussian(),
        temporal=equations.Gaussian(),
        focal_points_triangles=foci_tris,
    )
    stim.configure()
    stim.configure_space()

    foci_verts = stim.focal_points_surface.astype(np.int32)
    cols_1 = tvb_gdist.compute_gdist_columns(cx_v, cx_t, foci_verts, n_threads=1)
    cols_4 = tvb_gdist.compute_gdist_columns(cx_v, cx_t, foci_verts, n_threads=4)
    assert np.array_equal(cols_1, cols_4)
    assert stim.space.shape == (cortex.number_of_vertices, len(foci_verts))
    assert np.array_equal(stim.space, cols_4)

    for k, f in enumerate(foci_verts):
        single = tvb_gdist.compute_gdist(
            cx_v, cx_t, source_indices=np.array([f], dtype=np.int32)
        )
        assert np.array_equal(cols_1[:, k], single)


def test_surface_mesh_cache_mutation_deepcopy_and_pickle():
    vertices, triangles = _make_flat_grid_11x11()
    surf = surfaces.CorticalSurface(
        vertices=vertices.copy(),
        triangles=triangles.copy(),
        zero_based_triangles=True,
    )
    surf.configure()

    src = np.array([0], dtype=np.int32)
    d1 = surf.geodesic_distance(src)

    # In-place mutation must invalidate the cached GeodesicMesh
    surf.vertices *= 2.0
    d2 = surf.geodesic_distance(src)
    np.testing.assert_allclose(d2, 2.0 * d1, rtol=1e-12, atol=1e-12)

    # deepcopy and pickle must work seamlessly with WeakKeyDictionary cache
    surf_dc = copy.deepcopy(surf)
    np.testing.assert_allclose(surf_dc.geodesic_distance(src), d2, rtol=1e-12, atol=1e-12)

    surf_pk = pickle.loads(pickle.dumps(surf))
    np.testing.assert_allclose(surf_pk.geodesic_distance(src), d2, rtol=1e-12, atol=1e-12)


def test_local_connectivity_compute_parity_with_double_gaussian():
    pytest.importorskip("tvb_data")
    eeg = surfaces.EEGCap.from_file()
    gdist_mat = tvb_gdist.local_gdist_matrix(
        np.ascontiguousarray(eeg.vertices, dtype=np.float64),
        np.ascontiguousarray(eeg.triangles, dtype=np.int32),
        max_distance=40.0,
    )
    eq = equations.DoubleGaussian(
        parameters={
            "amp_1": 1.0,
            "amp_2": -0.5,
            "midpoint_1": 0.0,
            "midpoint_2": 0.0,
            "sigma_1": 10.0,
            "sigma_2": 25.0,
        }
    )

    # Reference formula from pre-migration LocalConnectivity.compute
    ref_gdist = gdist_mat.copy()
    ref_gdist.data = eq.evaluate(ref_gdist.data)
    nv = ref_gdist.shape[0]
    ind = np.arange(nv, dtype=int)
    pos_mask = ref_gdist.data > 0.0
    neg_mask = ref_gdist.data < 0.0
    pos_con = ref_gdist.copy()
    neg_con = ref_gdist.copy()
    pos_con.data[neg_mask] = 0.0
    neg_con.data[pos_mask] = 0.0
    pos_contrib = np.array(pos_con.sum(axis=1)).squeeze()
    neg_contrib = np.array(neg_con.sum(axis=1)).squeeze()
    pos_mean = pos_contrib.mean()
    neg_mean = neg_contrib.mean()
    pos_hf = np.zeros(pos_contrib.shape)
    pos_hf[pos_contrib != 0] = pos_mean / pos_contrib[pos_contrib != 0]
    neg_hf = np.zeros(neg_contrib.shape)
    neg_hf[neg_contrib != 0] = neg_mean / neg_contrib[neg_contrib != 0]
    ref_mat = (
        scipy.sparse.csc_matrix((pos_hf, (ind, ind)), shape=(nv, nv)) * pos_con
        + scipy.sparse.csc_matrix((neg_hf, (ind, ind)), shape=(nv, nv)) * neg_con
    )
    ref_mat.sort_indices()

    lc = local_connectivity.LocalConnectivity(equation=eq)
    lc.matrix_gdist = gdist_mat.copy()
    lc.compute()

    _assert_csc_allclose(lc.matrix, ref_mat, rtol=1e-14, atol=1e-15)


def test_gdist_validation_errors():
    _check_gdist_validation_errors()


def test_gdist_validation_errors_on_fallback(gdist_fallback_stub):
    _check_gdist_validation_errors()


def _check_gdist_validation_errors():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 1.0],
        ],
        dtype=np.float64,
    )
    tri_ok = np.array([[0, 1, 2]], dtype=np.int32)

    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(verts, np.array([[0, 1, 9]], dtype=np.int32))

    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(verts, np.array([[0, 1, 2]], dtype=np.int32), is_one_indexed=True)

    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(
            verts, np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32)
        )

    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(
            verts, tri_ok, source_indices=np.array([-1], dtype=np.int32)
        )

    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(verts[:, :2], tri_ok)

    # Overflowing int64 must raise IndexError instead of silently wrapping to int32
    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(
            verts, tri_ok, source_indices=np.array([2**32], dtype=np.int64)
        )
    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(
            verts, np.array([[0, 1, 2**32]], dtype=np.int64)
        )

    # Float and bool indices/triangles must be rejected rather than truncated
    with pytest.raises(TypeError):
        tvb_gdist.compute_gdist(
            verts, tri_ok, source_indices=np.array([1.7], dtype=np.float64)
        )
    with pytest.raises(TypeError):
        tvb_gdist.compute_gdist(
            verts, tri_ok, source_indices=np.array([True, False], dtype=bool)
        )
    with pytest.raises(TypeError):
        tvb_gdist.compute_gdist(verts, tri_ok.astype(np.float64))

    # Negative n_threads and invalid max_distance
    with pytest.raises(ValueError):
        tvb_gdist.local_gdist_matrix(verts, tri_ok, n_threads=-1)
    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist_columns(verts, tri_ok, [0], n_threads=-2)
    with pytest.raises(ValueError):
        tvb_gdist.distance_matrix_of_selected_points(verts, tri_ok, [0, 1], n_threads=-1)
    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(verts, tri_ok, max_distance=-1.0)
    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(verts, tri_ok, max_distance=float("nan"))


def test_targets_with_finite_max_distance_zero_cutoff_and_empty_inputs():
    vertices, triangles = _make_flat_grid_11x11()
    trgs = np.array([0, 1, 2, 12, 120], dtype=np.int32)

    # Explicit targets + finite max_distance (early-stopping and exact boundary)
    d = tvb_gdist.compute_gdist(
        vertices,
        triangles,
        source_indices=np.array([0], dtype=np.int32),
        target_indices=trgs,
        max_distance=0.4,
    )
    euclid = np.linalg.norm(vertices[trgs] - vertices[0], axis=1)
    expected = np.where(euclid <= 0.4 + 1e-12, euclid, np.inf)
    np.testing.assert_allclose(d, expected, rtol=1e-12, atol=1e-12)
    assert np.array_equal(np.isinf(d), np.isinf(expected))

    # max_distance == 0.0 across APIs
    d0 = tvb_gdist.compute_gdist(
        vertices, triangles, source_indices=[0], max_distance=0.0
    )
    assert d0[0] == 0.0
    assert np.all(np.isinf(d0[1:]))
    assert tvb_gdist.local_gdist_matrix(vertices, triangles, max_distance=0.0).nnz == 0
    assert (
        tvb_gdist.distance_matrix_of_selected_points(
            vertices, triangles, [0, 1, 2], max_distance=0.0
        ).nnz
        == 0
    )

    # Empty inputs
    d_empty_src = tvb_gdist.compute_gdist(vertices, triangles, source_indices=[])
    assert d_empty_src.shape == (121,)
    assert np.all(np.isinf(d_empty_src))
    assert tvb_gdist.compute_gdist(vertices, triangles, target_indices=[]).shape == (0,)
    assert tvb_gdist.compute_gdist_columns(vertices, triangles, []).shape == (121, 0)
    assert (
        tvb_gdist.distance_matrix_of_selected_points(vertices, triangles, []).nnz == 0
    )
    assert (
        tvb_gdist.distance_matrix_of_selected_points(vertices, triangles, [5]).nnz == 0
    )

    # Duplicate selected points return unique symmetric pairwise distances
    m_dup = tvb_gdist.distance_matrix_of_selected_points(
        vertices, triangles, [2, 5, 2, 10, 5]
    )
    m_uniq = tvb_gdist.distance_matrix_of_selected_points(
        vertices, triangles, [2, 5, 10]
    )
    assert m_dup.has_canonical_format
    _assert_csc_allclose(m_dup, m_uniq, rtol=0.0, atol=0.0)


def test_local_connectivity_compute_handles_float32_readonly_equation_output():
    vertices, triangles = _make_flat_grid_11x11()
    gdist_mat = tvb_gdist.local_gdist_matrix(vertices, triangles, max_distance=0.5)

    class Float32ReadOnlyEquation(equations.Gaussian):
        def evaluate(self, var):
            out = super().evaluate(var).astype(np.float32)
            out.setflags(write=False)
            return out

    lc = local_connectivity.LocalConnectivity(equation=Float32ReadOnlyEquation())
    lc.matrix_gdist = gdist_mat.copy()
    lc.compute()
    assert lc.matrix.dtype == np.float64
    assert lc.matrix.has_sorted_indices
    assert lc.matrix.nnz > 0


def test_surfaces_gdist_monkeypatch_is_respected(monkeypatch):
    vertices, triangles = _make_flat_grid_11x11()
    surf = surfaces.CorticalSurface(
        vertices=vertices.copy(),
        triangles=triangles.copy(),
        zero_based_triangles=True,
    )
    surf.configure()

    calls = []

    class FakeGdist:
        def compute_gdist(self, v, t, source_indices=None, **kw):
            calls.append(("compute_gdist", tuple(source_indices)))
            return np.full(v.shape[0], 42.0, dtype=np.float64)

        def local_gdist_matrix(self, v, t, max_distance=1e100):
            calls.append(("local_gdist_matrix", float(max_distance)))
            return scipy.sparse.csc_matrix((v.shape[0], v.shape[0]), dtype=np.float64)

    monkeypatch.setattr(surfaces, "gdist", FakeGdist())

    d = surf.geodesic_distance(np.array([0], dtype=np.int32))
    assert np.all(d == 42.0)

    surf.compute_geodesic_distance_matrix(max_dist=1.5)
    assert surf.geodesic_distance_matrix.nnz == 0

    lc = local_connectivity.LocalConnectivity(surface=surf, cutoff=2.5)
    lc.compute_sparse_matrix()

    stim = patterns.StimuliSurface(
        surface=surf,
        spatial=equations.Gaussian(),
        temporal=equations.Gaussian(),
        focal_points_triangles=np.array([0, 1], dtype=np.int32),
    )
    stim.configure()
    stim.configure_space()
    assert np.all(stim.space == 42.0)
    assert ("local_gdist_matrix", 1.5) in calls
    assert ("local_gdist_matrix", 2.5) in calls


def test_cython_fallback_rejects_bad_input(gdist_fallback_stub):
    """Bad input must raise on the gdist fallback too, never reach external gdist."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    tri_ok = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    tri_bad = np.array([[0, 1, 9]], dtype=np.int32)
    src = np.array([0], dtype=np.int32)
    out_of_range = np.array([7], dtype=np.int32)

    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(verts, tri_bad)
    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(verts, tri_ok, is_one_indexed=True)
    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(
            verts, tri_ok, source_indices=np.array([-1], dtype=np.int32)
        )
    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(verts, tri_ok, source_indices=out_of_range)
    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist(
            verts, tri_ok, source_indices=src, target_indices=out_of_range
        )
    with pytest.raises(IndexError):
        tvb_gdist.compute_gdist_columns(verts, tri_ok, out_of_range)
    with pytest.raises(IndexError):
        tvb_gdist.local_gdist_matrix(verts, tri_bad)
    with pytest.raises(IndexError):
        tvb_gdist.distance_matrix_of_selected_points(verts, tri_ok, out_of_range)
    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(verts, np.array([[0, 1, 1]], dtype=np.int32))
    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(
            verts, np.array([[0, 1, 2], [0, 1, 3], [1, 0, 3]], dtype=np.int32)
        )
    bad = verts.copy()
    bad[2, 0] = np.nan
    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(bad, tri_ok)
    bad = verts.copy()
    bad[3] = bad[1]
    with pytest.raises(ValueError):
        tvb_gdist.compute_gdist(bad, tri_ok)


def test_cython_fallback_empty_mesh_without_sources(gdist_fallback_stub):
    empty = tvb_gdist.compute_gdist(
        np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    )
    assert empty.shape == (0,)


def test_cython_fallback_valid_one_indexed_mesh(monkeypatch):
    cython_gdist = _import_legacy_cython_gdist()
    monkeypatch.setattr(tvb_gdist, "_ensure_backend", lambda: "cython")
    monkeypatch.setattr(tvb_gdist, "_cython_gdist", cython_gdist)
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    tris = np.array([[1, 2, 3], [2, 4, 3]], dtype=np.int32)
    dist = tvb_gdist.compute_gdist(
        verts, tris, source_indices=np.array([0], dtype=np.int32), is_one_indexed=True
    )
    np.testing.assert_allclose(dist, [0.0, 1.0, 1.0, np.sqrt(2.0)])
