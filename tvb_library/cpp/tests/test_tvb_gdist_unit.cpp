// Standalone pure-C++17 unit tests for TVB C++17 Geodesic Engine
// (tvb_gdist.hpp and third_party/geodesic/*).
// Zero Python / nanobind / external test-framework dependencies.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tvb/core/thread_pool.hpp"
#include "tvb/gdist/tvb_gdist.hpp"

namespace {

int g_failures = 0;

struct TestCase {
  const char* name;
  void (*fn)();
};

std::vector<TestCase>& registry() {
  static std::vector<TestCase> r;
  return r;
}

struct TestRegistrar {
  TestRegistrar(const char* name, void (*fn)()) {
    registry().push_back({name, fn});
  }
};

void record_failure(const char* expr, const char* file, int line) {
  std::cerr << "  FAIL " << file << ":" << line << ": " << expr << "\n";
  ++g_failures;
}

#define CHECK(cond)                                         \
  do {                                                      \
    if (!(cond)) record_failure(#cond, __FILE__, __LINE__); \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                             \
  do {                                                                    \
    const double _va = static_cast<double>(a);                            \
    const double _vb = static_cast<double>(b);                            \
    if (!(std::isfinite(_va) && std::isfinite(_vb) &&                     \
          std::fabs(_va - _vb) <= (tol))) {                               \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << ": "       \
                << #a << " (" << _va << ") != " << #b << " (" << _vb      \
                << ") within " << (tol) << "\n";                          \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

#define TEST_CASE(name)                                           \
  static void test_##name();                                      \
  static TestRegistrar reg_##name(#name, &test_##name);           \
  static void test_##name()

struct MeshBuf {
  std::vector<double> vertices;
  std::vector<int32_t> triangles;
  size_t n_verts = 0;
  size_t n_tris = 0;
};

MeshBuf make_flat_grid_11x11(bool one_indexed = false) {
  MeshBuf m;
  m.n_verts = 121;
  m.vertices.reserve(121 * 3);
  for (int i = 0; i < 11; ++i) {
    for (int j = 0; j < 11; ++j) {
      m.vertices.push_back(1.5 + 0.2 * static_cast<double>(i));
      m.vertices.push_back(-1.0 + 0.2 * static_cast<double>(j));
      m.vertices.push_back(0.0);
    }
  }
  const int32_t offset = one_indexed ? 1 : 0;
  m.n_tris = 200;
  m.triangles.reserve(200 * 3);
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      const int32_t v00 = i * 11 + j + offset;
      const int32_t v01 = v00 + 1;
      const int32_t v10 = (i + 1) * 11 + j + offset;
      const int32_t v11 = v10 + 1;
      m.triangles.push_back(v00);
      m.triangles.push_back(v10);
      m.triangles.push_back(v11);
      m.triangles.push_back(v00);
      m.triangles.push_back(v11);
      m.triangles.push_back(v01);
    }
  }
  return m;
}

double lookup_csc(const tvb::gdist::CscMatrixData& csc,
                  int32_t row,
                  int32_t col) {
  const int32_t begin = csc.indptr_i32[static_cast<size_t>(col)];
  const int32_t end = csc.indptr_i32[static_cast<size_t>(col) + 1u];
  for (int32_t p = begin; p < end; ++p) {
    if (csc.indices_i32[static_cast<size_t>(p)] == row) {
      return csc.data[static_cast<size_t>(p)];
    }
  }
  return 0.0;
}

bool csc_equal(const tvb::gdist::CscMatrixData& a,
               const tvb::gdist::CscMatrixData& b) {
  return a.n_rows == b.n_rows && a.n_cols == b.n_cols &&
         a.uses_i64 == b.uses_i64 && a.indptr_i32 == b.indptr_i32 &&
         a.indices_i32 == b.indices_i32 && a.data.size() == b.data.size() &&
         (a.data.empty() ||
          std::memcmp(a.data.data(), b.data.data(),
                      a.data.size() * sizeof(double)) == 0);
}

bool csc_indices_strictly_sorted(const tvb::gdist::CscMatrixData& csc) {
  for (size_t c = 0; c < csc.n_cols; ++c) {
    const int32_t begin = csc.indptr_i32[c];
    const int32_t end = csc.indptr_i32[c + 1u];
    for (int32_t p = begin + 1; p < end; ++p) {
      if (csc.indices_i32[static_cast<size_t>(p - 1)] >=
          csc.indices_i32[static_cast<size_t>(p)]) {
        return false;
      }
    }
  }
  return true;
}

TEST_CASE(flat_grid_compute_and_local_matrix) {
  const MeshBuf buf = make_flat_grid_11x11(false);
  tvb::gdist::GeodesicMesh mesh(
      buf.vertices.data(), buf.n_verts, buf.triangles.data(), buf.n_tris, false);

  const int32_t src = 1;
  const int32_t trg = 2;
  auto d = tvb::gdist::compute_gdist(mesh, &src, 1, &trg, 1, true);
  CHECK(d.size() == 1u);
  CHECK_NEAR(d[0], 0.2, 1e-12);

  // One-indexed triangle mesh
  const MeshBuf buf1 = make_flat_grid_11x11(true);
  tvb::gdist::GeodesicMesh mesh1(buf1.vertices.data(),
                                 buf1.n_verts,
                                 buf1.triangles.data(),
                                 buf1.n_tris,
                                 true);
  const int32_t src1 = 2;
  const int32_t trg1 = 3;
  auto d1 = tvb::gdist::compute_gdist(mesh1, &src1, 1, &trg1, 1, true);
  CHECK(d1.size() == 1u);
  CHECK_NEAR(d1[0], 0.2, 1e-12);

  // Local gdist matrix full & cutoff=0.3
  auto csc_full = tvb::gdist::local_gdist_matrix_csc(
      mesh, tvb::gdist::GEODESIC_INF, 1);
  CHECK(csc_full.n_rows == 121u && csc_full.n_cols == 121u);
  CHECK(csc_full.data.size() == 121u * 120u);
  CHECK(csc_indices_strictly_sorted(csc_full));
  CHECK_NEAR(lookup_csc(csc_full, 1, 0), 0.2, 1e-12);
  CHECK_NEAR(lookup_csc(csc_full, 0, 12), std::sqrt(0.08), 1e-12);

  auto csc_cut = tvb::gdist::local_gdist_matrix_csc(mesh, 0.3, 1);
  CHECK(csc_indices_strictly_sorted(csc_cut));
  for (double v : csc_cut.data) {
    CHECK(v > 0.0 && v <= 0.3 + 1e-15);
  }

  // Selected points
  const std::vector<int32_t> pts = {2, 5, 10, 12, 14, 16};
  auto csc_pts = tvb::gdist::distance_matrix_of_selected_points_csc(
      mesh, pts.data(), pts.size(), tvb::gdist::GEODESIC_INF, 2);
  CHECK(csc_pts.data.size() == 30u);
  CHECK(csc_indices_strictly_sorted(csc_pts));
  for (size_t i = 0; i < pts.size(); ++i) {
    for (size_t j = 0; j < pts.size(); ++j) {
      if (i == j) {
        CHECK(lookup_csc(csc_pts, pts[i], pts[j]) == 0.0);
      } else {
        CHECK_NEAR(lookup_csc(csc_pts, pts[i], pts[j]),
                   lookup_csc(csc_pts, pts[j], pts[i]),
                   1e-12);
        CHECK_NEAR(lookup_csc(csc_pts, pts[i], pts[j]),
                   lookup_csc(csc_full, pts[i], pts[j]),
                   1e-12);
      }
    }
  }
}

TEST_CASE(exact_max_distance_cutoff_regression) {
  const std::vector<double> verts = {
      0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      2.0, 0.0, 0.0,
      1.0, 1.0, 0.0,
  };
  const std::vector<int32_t> tris = {
      0, 1, 2,
      1, 3, 4,
      1, 4, 2,
  };
  tvb::gdist::GeodesicMesh mesh(verts.data(), 5, tris.data(), 3, false);
  const int32_t src = 0;
  auto d = tvb::gdist::compute_gdist(mesh, &src, 1, nullptr, 0, false, 1.0);
  CHECK(d.size() == 5u);
  CHECK_NEAR(d[0], 0.0, 1e-12);
  CHECK_NEAR(d[1], 1.0, 1e-12);
  CHECK_NEAR(d[2], 1.0, 1e-12);
  CHECK(std::isinf(d[3]) && d[3] > 0.0);
  CHECK(std::isinf(d[4]) && d[4] > 0.0);
}

TEST_CASE(disconnected_two_hemispheres_and_isolated_vertices) {
  // Two disconnected triangles (0-1-2 and 3-4-5) + isolated vertex 6
  const std::vector<double> verts = {
      0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      10.0, 0.0, 0.0,
      11.0, 0.0, 0.0,
      10.0, 1.0, 0.0,
      20.0, 0.0, 0.0,
  };
  const std::vector<int32_t> tris = {
      0, 1, 2,
      3, 4, 5,
  };
  tvb::gdist::GeodesicMesh mesh(verts.data(), 7, tris.data(), 2, false);

  const int32_t src0 = 0;
  auto d0 = tvb::gdist::compute_gdist(
      mesh, &src0, 1, nullptr, 0, false, tvb::gdist::GEODESIC_INF);
  CHECK(d0.size() == 7u);
  CHECK_NEAR(d0[0], 0.0, 1e-12);
  CHECK_NEAR(d0[1], 1.0, 1e-12);
  CHECK_NEAR(d0[2], 1.0, 1e-12);
  CHECK(std::isinf(d0[3]));
  CHECK(std::isinf(d0[4]));
  CHECK(std::isinf(d0[5]));
  CHECK(std::isinf(d0[6]));

  // Explicit target including isolated vertex
  const std::vector<int32_t> trgs = {2, 6, 4};
  auto dt = tvb::gdist::compute_gdist(
      mesh, &src0, 1, trgs.data(), trgs.size(), true, tvb::gdist::GEODESIC_INF);
  CHECK(dt.size() == 3u);
  CHECK_NEAR(dt[0], 1.0, 1e-12);
  CHECK(std::isinf(dt[1]));
  CHECK(std::isinf(dt[2]));

  // Isolated vertex as source
  const int32_t src_iso = 6;
  auto di = tvb::gdist::compute_gdist(
      mesh, &src_iso, 1, nullptr, 0, false, tvb::gdist::GEODESIC_INF);
  CHECK_NEAR(di[6], 0.0, 1e-12);
  for (size_t i = 0; i < 6; ++i) {
    CHECK(std::isinf(di[i]));
  }

  auto csc = tvb::gdist::local_gdist_matrix_csc(
      mesh, tvb::gdist::GEODESIC_INF, 2);
  CHECK(csc.data.size() == 12u);  // 2 * (3 * 2) off-diagonal pairs
  CHECK(csc_indices_strictly_sorted(csc));
}

TEST_CASE(error_handling_validation) {
  const std::vector<double> valid_verts = {
      0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      1.0, 1.0, 0.0,
      0.5, 0.5, 1.0,
  };

  auto expects_throw = [](auto&& fn) {
    bool threw = false;
    try {
      fn();
    } catch (const std::exception&) {
      threw = true;
    }
    return threw;
  };

  // Out-of-range vertex index in triangle
  const std::vector<int32_t> bad_oob = {0, 1, 9};
  CHECK(expects_throw([&]() {
    tvb::gdist::GeodesicMesh m(valid_verts.data(), 5, bad_oob.data(), 1, false);
  }));

  // 0 index when is_one_indexed = true
  const std::vector<int32_t> bad_one_idx = {0, 1, 2};
  CHECK(expects_throw([&]() {
    tvb::gdist::GeodesicMesh m(
        valid_verts.data(), 5, bad_one_idx.data(), 1, true);
  }));

  // Degenerate zero-length edge
  const std::vector<double> zero_verts = {
      0.0, 0.0, 0.0,
      0.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
  };
  const std::vector<int32_t> tri1 = {0, 1, 2};
  CHECK(expects_throw([&]() {
    tvb::gdist::GeodesicMesh m(zero_verts.data(), 3, tri1.data(), 1, false);
  }));

  // Non-manifold edge shared by 3 triangles (edge 0-1)
  const std::vector<int32_t> non_manifold = {
      0, 1, 2,
      0, 1, 3,
      0, 1, 4,
  };
  CHECK(expects_throw([&]() {
    tvb::gdist::GeodesicMesh m(
        valid_verts.data(), 5, non_manifold.data(), 3, false);
  }));

  // Negative source / target / OOB indices on valid mesh
  tvb::gdist::GeodesicMesh mesh(valid_verts.data(), 5, tri1.data(), 1, false);
  const int32_t neg_idx = -1;
  const int32_t ok_idx = 0;
  const int32_t oob_idx = 5;
  CHECK(expects_throw([&]() {
    tvb::gdist::compute_gdist(mesh, &neg_idx, 1, nullptr, 0, false);
  }));
  CHECK(expects_throw([&]() {
    tvb::gdist::compute_gdist(mesh, &ok_idx, 1, &oob_idx, 1, true);
  }));
  CHECK(expects_throw([&]() {
    tvb::gdist::compute_gdist(mesh, &ok_idx, 1, nullptr, 0, false, -0.5);
  }));
  CHECK(expects_throw([&]() {
    tvb::gdist::compute_gdist(
        mesh, &ok_idx, 1, nullptr, 0, false,
        std::numeric_limits<double>::quiet_NaN());
  }));
  CHECK(expects_throw([&]() {
    tvb::gdist::local_gdist_matrix_csc(mesh, 1.0, -1);
  }));
  CHECK(expects_throw([&]() {
    tvb::gdist::compute_gdist_columns(mesh, &ok_idx, 1, 1.0, -2);
  }));
  CHECK(expects_throw([&]() {
    tvb::gdist::distance_matrix_of_selected_points_csc(mesh, &ok_idx, 1, 1.0, -1);
  }));
}

TEST_CASE(early_stop_targets_zero_cutoff_empty_and_duplicate_points) {
  // 5-vertex mesh where v1, v2 are at distance 1.0 and v3 (2.0), v4 (sqrt(2)) > 1.0
  const std::vector<double> verts = {
      0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      2.0, 0.0, 0.0,
      1.0, 1.0, 0.0,
      5.0, 0.0, 0.0,  // isolated vertex 5
  };
  const std::vector<int32_t> tris = {
      0, 1, 2,
      1, 3, 4,
      1, 4, 2,
  };
  tvb::gdist::GeodesicMesh mesh(verts.data(), 6, tris.data(), 3, false);

  // Explicit targets + finite max_distance (including exact boundary, beyond cutoff, isolated)
  const int32_t src = 0;
  const std::vector<int32_t> trgs = {0, 1, 2, 3, 4, 5};
  auto dt = tvb::gdist::compute_gdist(mesh, &src, 1, trgs.data(), trgs.size(), true, 1.0);
  CHECK(dt.size() == 6u);
  CHECK_NEAR(dt[0], 0.0, 1e-12);
  CHECK_NEAR(dt[1], 1.0, 1e-12);
  CHECK_NEAR(dt[2], 1.0, 1e-12);
  CHECK(std::isinf(dt[3]));
  CHECK(std::isinf(dt[4]));
  CHECK(std::isinf(dt[5]));

  // max_distance == 0.0
  auto d0 = tvb::gdist::compute_gdist(mesh, &src, 1, nullptr, 0, false, 0.0);
  CHECK(d0.size() == 6u);
  CHECK_NEAR(d0[0], 0.0, 1e-12);
  for (size_t i = 1; i < 6u; ++i) {
    CHECK(std::isinf(d0[i]));
  }
  auto csc0 = tvb::gdist::local_gdist_matrix_csc(mesh, 0.0, 2);
  CHECK(csc0.data.empty());
  CHECK(csc0.indptr_i32.size() == 7u);
  auto pts0 = tvb::gdist::distance_matrix_of_selected_points_csc(
      mesh, trgs.data(), trgs.size(), 0.0, 2);
  CHECK(pts0.data.empty());

  // Empty sources / targets / focal points / empty mesh
  auto d_empty_src = tvb::gdist::compute_gdist(mesh, nullptr, 0, nullptr, 0, false);
  CHECK(d_empty_src.size() == 6u);
  for (double val : d_empty_src) {
    CHECK(std::isinf(val));
  }
  auto d_empty_trg = tvb::gdist::compute_gdist(mesh, &src, 1, nullptr, 0, true);
  CHECK(d_empty_trg.empty());
  auto cols_empty = tvb::gdist::compute_gdist_columns(mesh, nullptr, 0, 1.0, 2);
  CHECK(cols_empty.empty());

  tvb::gdist::GeodesicMesh empty_mesh(nullptr, 0, nullptr, 0, false);
  CHECK(tvb::gdist::local_gdist_matrix_csc(empty_mesh, 1.0, 1).data.empty());

  // Duplicate selected points produce exact symmetric unique distances (no doubling)
  const std::vector<int32_t> dup_pts = {0, 1, 0, 3, 1};
  const std::vector<int32_t> uniq_pts = {0, 1, 3};
  auto m_dup = tvb::gdist::distance_matrix_of_selected_points_csc(
      mesh, dup_pts.data(), dup_pts.size(), tvb::gdist::GEODESIC_INF, 2);
  auto m_uniq = tvb::gdist::distance_matrix_of_selected_points_csc(
      mesh, uniq_pts.data(), uniq_pts.size(), tvb::gdist::GEODESIC_INF, 2);
  CHECK(csc_equal(m_dup, m_uniq));
  CHECK(m_dup.data.size() == 6u);
  CHECK_NEAR(lookup_csc(m_dup, 0, 1), 1.0, 1e-12);
  CHECK_NEAR(lookup_csc(m_dup, 1, 0), 1.0, 1e-12);
}

TEST_CASE(multicore_bitwise_determinism) {
  const MeshBuf buf = make_flat_grid_11x11(false);
  tvb::gdist::GeodesicMesh mesh(
      buf.vertices.data(), buf.n_verts, buf.triangles.data(), buf.n_tris, false);

  const auto csc1 = tvb::gdist::local_gdist_matrix_csc(mesh, 0.75, 1);
  const auto csc4 = tvb::gdist::local_gdist_matrix_csc(mesh, 0.75, 4);
  const auto csc8 = tvb::gdist::local_gdist_matrix_csc(mesh, 0.75, 8);
  CHECK(csc_equal(csc1, csc4));
  CHECK(csc_equal(csc1, csc8));

  // Exercise ThreadPool capping / nested invocation where unscheduled worker slots remain empty
  tvb::core::ThreadPool::global_default().parallel_for(2, 2, [&](int64_t) {
    const auto csc_nested = tvb::gdist::local_gdist_matrix_csc(mesh, 0.75, 8);
    CHECK(csc_equal(csc1, csc_nested));
  });

  const std::vector<int32_t> foci = {0, 12, 35, 60, 88, 120};
  const auto cols1 = tvb::gdist::compute_gdist_columns(
      mesh, foci.data(), foci.size(), tvb::gdist::GEODESIC_INF, 1);
  const auto cols4 = tvb::gdist::compute_gdist_columns(
      mesh, foci.data(), foci.size(), tvb::gdist::GEODESIC_INF, 4);
  CHECK(cols1.size() == 121u * foci.size());
  CHECK(std::memcmp(cols1.data(), cols4.data(), cols1.size() * sizeof(double)) == 0);

  // Verify each column matches single-source compute_gdist bit-for-bit
  for (size_t c = 0; c < foci.size(); ++c) {
    auto single = tvb::gdist::compute_gdist(mesh, &foci[c], 1, nullptr, 0, false);
    for (size_t v = 0; v < 121u; ++v) {
      CHECK(cols1[v * foci.size() + c] == single[v]);
    }
  }

  const auto pts1 = tvb::gdist::distance_matrix_of_selected_points_csc(
      mesh, foci.data(), foci.size(), 1.2, 1);
  const auto pts4 = tvb::gdist::distance_matrix_of_selected_points_csc(
      mesh, foci.data(), foci.size(), 1.2, 4);
  CHECK(csc_equal(pts1, pts4));
}

TEST_CASE(synthetic_meshes_known_analytical_distances) {
  const double kSqrt2 = std::sqrt(2.0);
  const double kSqrt5 = std::sqrt(5.0);

  // 1) Closed unit cube [0, 1]^3 (8 vertices, 12 triangles).
  // Exact polyhedral geodesic distance between any two corners depends only on
  // their L1 (Manhattan) distance h in {0, 1, 2, 3}:
  //   h=0 -> 0,  h=1 -> 1,  h=2 -> sqrt(2),  h=3 -> sqrt(5) (unfolded 2x1 net).
  const std::vector<double> cube_verts = {
      0.0, 0.0, 0.0,  // 0
      1.0, 0.0, 0.0,  // 1
      1.0, 1.0, 0.0,  // 2
      0.0, 1.0, 0.0,  // 3
      0.0, 0.0, 1.0,  // 4
      1.0, 0.0, 1.0,  // 5
      1.0, 1.0, 1.0,  // 6
      0.0, 1.0, 1.0,  // 7
  };
  const std::vector<int32_t> cube_tris = {
      0, 3, 2,  0, 2, 1,  // z = 0
      4, 5, 6,  4, 6, 7,  // z = 1
      0, 1, 5,  0, 5, 4,  // y = 0
      3, 7, 6,  3, 6, 2,  // y = 1
      0, 4, 7,  0, 7, 3,  // x = 0
      1, 2, 6,  1, 6, 5,  // x = 1
  };
  tvb::gdist::GeodesicMesh cube(
      cube_verts.data(), 8, cube_tris.data(), 12, false);
  CHECK(cube.num_vertices() == 8u);
  CHECK(cube.num_triangles() == 12u);
  CHECK(cube.num_edges() == 18u);

  auto cube_expected = [&](size_t a, size_t b) {
    const double l1 = std::fabs(cube_verts[3u * a] - cube_verts[3u * b]) +
                      std::fabs(cube_verts[3u * a + 1u] - cube_verts[3u * b + 1u]) +
                      std::fabs(cube_verts[3u * a + 2u] - cube_verts[3u * b + 2u]);
    const int h = static_cast<int>(std::llround(l1));
    if (h == 0) return 0.0;
    if (h == 1) return 1.0;
    if (h == 2) return kSqrt2;
    return kSqrt5;
  };

  // Single-source from (0, 0, 0) to all 8 corners
  const int32_t src0 = 0;
  const auto d_cube = tvb::gdist::compute_gdist(cube, &src0, 1, nullptr, 0, false);
  CHECK(d_cube.size() == 8u);
  for (size_t v = 0; v < 8u; ++v) {
    CHECK_NEAR(d_cube[v], cube_expected(0, v), 1e-12);
  }

  // All 56 off-diagonal pairs via local_gdist_matrix_csc (1T and 4T)
  const auto cube_csc_1 =
      tvb::gdist::local_gdist_matrix_csc(cube, tvb::gdist::GEODESIC_INF, 1);
  const auto cube_csc_4 =
      tvb::gdist::local_gdist_matrix_csc(cube, tvb::gdist::GEODESIC_INF, 4);
  CHECK(csc_equal(cube_csc_1, cube_csc_4));
  CHECK(cube_csc_1.data.size() == 56u);
  CHECK(csc_indices_strictly_sorted(cube_csc_1));
  for (size_t i = 0; i < 8u; ++i) {
    for (size_t j = 0; j < 8u; ++j) {
      const double got =
          lookup_csc(cube_csc_1, static_cast<int32_t>(i), static_cast<int32_t>(j));
      CHECK_NEAR(got, cube_expected(i, j), 1e-12);
    }
  }

  // Cutoff 1.5 excludes only the 8 opposite-corner pairs (sqrt(5) > 1.5)
  const auto cube_cut = tvb::gdist::local_gdist_matrix_csc(cube, 1.5, 4);
  CHECK(cube_cut.data.size() == 48u);
  for (size_t i = 0; i < 8u; ++i) {
    for (size_t j = 0; j < 8u; ++j) {
      const double exp = cube_expected(i, j);
      const double got =
          lookup_csc(cube_cut, static_cast<int32_t>(i), static_cast<int32_t>(j));
      CHECK_NEAR(got, (exp <= 1.5 ? exp : 0.0), 1e-12);
    }
  }

  // Selected opposite & diagonal corners
  const std::vector<int32_t> cube_pts = {0, 2, 6, 7};
  const auto cube_sel = tvb::gdist::distance_matrix_of_selected_points_csc(
      cube, cube_pts.data(), cube_pts.size(), tvb::gdist::GEODESIC_INF, 4);
  CHECK(cube_sel.data.size() == 12u);
  CHECK_NEAR(lookup_csc(cube_sel, 0, 6), kSqrt5, 1e-12);
  CHECK_NEAR(lookup_csc(cube_sel, 6, 0), kSqrt5, 1e-12);
  CHECK_NEAR(lookup_csc(cube_sel, 0, 2), kSqrt2, 1e-12);
  CHECK_NEAR(lookup_csc(cube_sel, 2, 7), kSqrt2, 1e-12);

  // 2) Non-convex L-shaped planar mesh (3 unit squares, re-entrant corner at (1, 1, 0)).
  // Geodesics crossing the missing quadrant must bend around the re-entrant corner.
  const std::vector<double> l_verts = {
      0.0, 0.0, 0.0,  // 0
      1.0, 0.0, 0.0,  // 1
      2.0, 0.0, 0.0,  // 2
      0.0, 1.0, 0.0,  // 3
      1.0, 1.0, 0.0,  // 4 (re-entrant boundary corner)
      2.0, 1.0, 0.0,  // 5
      0.0, 2.0, 0.0,  // 6
      1.0, 2.0, 0.0,  // 7
  };
  const std::vector<int32_t> l_tris = {
      0, 1, 4,  0, 4, 3,
      1, 2, 5,  1, 5, 4,
      3, 4, 7,  3, 7, 6,
  };
  tvb::gdist::GeodesicMesh l_mesh(l_verts.data(), 8, l_tris.data(), 6, false);

  const std::vector<int32_t> l_foci = {6, 7};
  const auto l_cols = tvb::gdist::compute_gdist_columns(
      l_mesh, l_foci.data(), l_foci.size(), tvb::gdist::GEODESIC_INF, 2);
  CHECK(l_cols.size() == 16u);

  // From v6 = (0, 2, 0)
  const double exp_from_6[8] = {
      2.0,            // v0 = (0, 0)
      kSqrt5,         // v1 = (1, 0) straight inside domain
      2.0 * kSqrt2,   // v2 = (2, 0) through (1, 1)
      1.0,            // v3 = (0, 1)
      kSqrt2,         // v4 = (1, 1)
      kSqrt2 + 1.0,   // v5 = (2, 1) bends around (1, 1)
      0.0,            // v6 = (0, 2)
      1.0,            // v7 = (1, 2)
  };
  // From v7 = (1, 2, 0)
  const double exp_from_7[8] = {
      kSqrt5,         // v0 = (0, 0) straight inside domain
      2.0,            // v1 = (1, 0)
      1.0 + kSqrt2,   // v2 = (2, 0) bends around (1, 1)
      kSqrt2,         // v3 = (0, 1)
      1.0,            // v4 = (1, 1)
      2.0,            // v5 = (2, 1) 90-deg bend around (1, 1), NOT sqrt(2)
      1.0,            // v6 = (0, 2)
      0.0,            // v7 = (1, 2)
  };
  for (size_t v = 0; v < 8u; ++v) {
    CHECK_NEAR(l_cols[v * 2u + 0u], exp_from_6[v], 1e-12);
    CHECK_NEAR(l_cols[v * 2u + 1u], exp_from_7[v], 1e-12);
  }
}

}  // namespace

int main() {
  for (const auto& tc : registry()) {
    std::cout << "[RUN ] " << tc.name << "\n";
    const int before = g_failures;
    tc.fn();
    if (g_failures == before) {
      std::cout << "[PASS] " << tc.name << "\n";
    } else {
      std::cout << "[FAIL] " << tc.name << "\n";
    }
  }
  if (g_failures > 0) {
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "All " << registry().size() << " geodesic C++ unit tests passed.\n";
  return 0;
}
