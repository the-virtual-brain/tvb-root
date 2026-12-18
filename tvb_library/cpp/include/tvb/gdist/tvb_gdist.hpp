// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once

/// @file tvb_gdist.hpp
/// @brief Pure C++17 parallel exact geodesic distance engine (Mitchell-Mount-Papadimitriou 1987).
///
/// Zero Python / nanobind dependencies; compiles cleanly under GCC, Clang,
/// AppleClang, MSVC, and Emscripten wasm32 (1-thread fallback under `__EMSCRIPTEN__`).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../core/thread_pool.hpp"

#if defined(__has_include)
#if __has_include(<geodesic/geodesic_mesh.hpp>)
#include <geodesic/geodesic_algorithm_exact.hpp>
#include <geodesic/geodesic_constants.hpp>
#include <geodesic/geodesic_mesh.hpp>
#else
#include "../../../third_party/geodesic/geodesic_algorithm_exact.hpp"
#include "../../../third_party/geodesic/geodesic_constants.hpp"
#include "../../../third_party/geodesic/geodesic_mesh.hpp"
#endif
#else
#include "../../../third_party/geodesic/geodesic_algorithm_exact.hpp"
#include "../../../third_party/geodesic/geodesic_constants.hpp"
#include "../../../third_party/geodesic/geodesic_mesh.hpp"
#endif

namespace tvb::gdist {

/// @addtogroup tvb_gdist
/// @{

/// Sentinel distance representing unreachable geodesic vertices.
constexpr double GEODESIC_INF = tvb::geodesic_internal::GEODESIC_INF;

namespace detail {

inline size_t checked_mul_size(size_t a, size_t b, const char* ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

inline size_t checked_add_size(size_t a, size_t b, const char* ctx) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::overflow_error(std::string(ctx) + ": size overflow");
  }
  return a + b;
}

inline int resolve_threads(int n_threads) {
  if (n_threads < 0) {
    throw std::invalid_argument("n_threads must be >= 0");
  }
#ifdef __EMSCRIPTEN__
  (void)n_threads;
  return 1;
#else
  if (n_threads > 0) {
    return n_threads;
  }
  return tvb::core::ThreadPool::hardware_threads();
#endif
}

inline double validate_max_distance(double max_distance) {
  if (std::isnan(max_distance) || max_distance < 0.0) {
    throw std::invalid_argument(
        "max_distance must be non-negative (or +inf / GEODESIC_INF)");
  }
  return std::min(max_distance, GEODESIC_INF);
}

inline void validate_vertex_indices(const int32_t* indices,
                                    size_t count,
                                    size_t num_vertices,
                                    const char* name) {
  if (count > 0 && indices == nullptr) {
    throw std::invalid_argument(std::string(name) + " pointer is null");
  }
  for (size_t i = 0; i < count; ++i) {
    const int32_t idx = indices[i];
    if (idx < 0 || static_cast<size_t>(idx) >= num_vertices) {
      throw std::out_of_range(std::string(name) +
                              " vertex index out of bounds");
    }
  }
}

template <typename WorkerFn>
inline void run_parallel_workers(int n_workers, WorkerFn&& fn) {
  tvb::core::ThreadPool::global_default().parallel_workers(
      n_workers, [&](int worker_id, const std::atomic<bool>& failed) {
        fn(worker_id, failed);
      });
}

}  // namespace detail

/// @brief Immutable half-edge triangle mesh built once and safely shared across threads.
/// @ingroup tvb_gdist
/// @note Read-only methods are safe for concurrent `compute_gdist*` worker calls.
class GeodesicMesh {
 public:
  /// @brief Construct a geodesic mesh from packed `(N_v, 3)` vertices and `(N_f, 3)` triangles.
  /// @param vertices Contiguous XYZ vertex coordinates (`3 * num_vertices` doubles).
  /// @param num_vertices Number of mesh vertices.
  /// @param triangles Contiguous vertex index triples (`3 * num_triangles` ints).
  /// @param num_triangles Number of triangular faces.
  /// @param is_one_indexed Whether @p triangles uses 1-based vertex indices.
  GeodesicMesh(const double* vertices,
               size_t num_vertices,
               const int32_t* triangles,
               size_t num_triangles,
               bool is_one_indexed = false)
      : m_is_one_indexed(is_one_indexed) {
    m_mesh.initialize_mesh_data(num_vertices,
                                vertices,
                                num_triangles,
                                triangles,
                                is_one_indexed);
  }

  ~GeodesicMesh() = default;

  GeodesicMesh(const GeodesicMesh&) = delete;
  GeodesicMesh& operator=(const GeodesicMesh&) = delete;
  GeodesicMesh(GeodesicMesh&&) = delete;
  GeodesicMesh& operator=(GeodesicMesh&&) = delete;

  /// @brief Return number of vertices in the mesh.
  size_t num_vertices() const noexcept { return m_mesh.vertices().size(); }
  /// @brief Return number of triangular faces in the mesh.
  size_t num_triangles() const noexcept { return m_mesh.faces().size(); }
  /// @brief Return number of half-edges in the mesh.
  size_t num_edges() const noexcept { return m_mesh.edges().size(); }
  /// @brief Return `true` if input triangle indices were 1-based.
  bool is_one_indexed() const noexcept { return m_is_one_indexed; }

  /// @brief Return underlying internal mesh representation.
  const tvb::geodesic_internal::Mesh& raw() const noexcept { return m_mesh; }

 private:
  tvb::geodesic_internal::Mesh m_mesh;
  bool m_is_one_indexed = false;
};

/// @brief Compressed sparse column (CSC) distance matrix with 32-bit or 64-bit indices.
struct CscMatrixData {
  /// Number of matrix rows (mesh vertices).
  size_t n_rows = 0;
  /// Number of matrix columns (mesh vertices).
  size_t n_cols = 0;
  /// Non-zero geodesic distances in CSC order.
  std::vector<double> data;
  /// 32-bit row indices when `uses_i64 == false` (length `data.size()`).
  std::vector<int32_t> indices_i32;
  /// 32-bit column pointer offsets when `uses_i64 == false` (length `n_cols + 1`).
  std::vector<int32_t> indptr_i32;
  /// 64-bit row indices when `uses_i64 == true` (length `data.size()`).
  std::vector<int64_t> indices_i64;
  /// 64-bit column pointer offsets when `uses_i64 == true` (length `n_cols + 1`).
  std::vector<int64_t> indptr_i64;
  /// `true` when 64-bit index buffers (`indices_i64`/`indptr_i64`) are populated instead of 32-bit.
  bool uses_i64 = false;
};

/// @brief Single-propagation geodesic distance query from @p sources to @p targets
///        (or all mesh vertices when @p has_explicit_targets is `false`).
///
/// Unreachable vertices and distances `> max_distance` are returned as `+inf`.
/// @param mesh Prebuilt immutable geodesic triangle mesh.
/// @param sources Pointer to @p n_sources 0-based source vertex indices.
/// @param n_sources Number of source vertices.
/// @param targets Pointer to @p n_targets 0-based target vertex indices (ignored if @p has_explicit_targets is `false`).
/// @param n_targets Number of target vertices.
/// @param has_explicit_targets Whether to query only @p targets (`true`) or all mesh vertices (`false`).
/// @param max_distance Maximum propagation distance cutoff (`>= 0`, default `GEODESIC_INF`).
/// @return Vector of shortest geodesic distances (`+inf` when unreachable or `> max_distance`).
/// @throws std::invalid_argument On negative `max_distance` or null index arrays.
/// @throws std::out_of_range If any vertex index is out of bounds.
inline std::vector<double> compute_gdist(const GeodesicMesh& mesh,
                                         const int32_t* sources,
                                         size_t n_sources,
                                         const int32_t* targets,
                                         size_t n_targets,
                                         bool has_explicit_targets,
                                         double max_distance = GEODESIC_INF) {
  const double eff_max = detail::validate_max_distance(max_distance);
  const size_t n_verts = mesh.num_vertices();

  detail::validate_vertex_indices(sources, n_sources, n_verts, "source_indices");
  if (has_explicit_targets) {
    detail::validate_vertex_indices(
        targets, n_targets, n_verts, "target_indices");
  }

  const size_t out_count = has_explicit_targets ? n_targets : n_verts;
  if (out_count == 0u) {
    return {};
  }

  const auto& raw_mesh = mesh.raw();
  if (n_sources == 0u) {
    return std::vector<double>(out_count,
                               std::numeric_limits<double>::infinity());
  }

  std::vector<tvb::geodesic_internal::SurfacePoint> all_sources;
  all_sources.reserve(n_sources);
  for (size_t i = 0; i < n_sources; ++i) {
    all_sources.emplace_back(&raw_mesh.vertices()[static_cast<size_t>(sources[i])]);
  }

  tvb::geodesic_internal::GeodesicAlgorithmExact algorithm(&raw_mesh);

  if (has_explicit_targets) {
    std::vector<tvb::geodesic_internal::SurfacePoint> stop_points;
    stop_points.reserve(n_targets);
    for (size_t i = 0; i < n_targets; ++i) {
      stop_points.emplace_back(
          &raw_mesh.vertices()[static_cast<size_t>(targets[i])]);
    }
    algorithm.propagate(all_sources, eff_max, &stop_points);

    std::vector<double> distances(n_targets);
    for (size_t k = 0; k < n_targets; ++k) {
      double d = GEODESIC_INF;
      algorithm.best_source(stop_points[k], d);
      if (!std::isfinite(d) || d >= GEODESIC_INF || d > eff_max) {
        distances[k] = std::numeric_limits<double>::infinity();
      } else {
        distances[k] = d;
      }
    }
    return distances;
  }

  algorithm.propagate(all_sources, eff_max, nullptr);
  std::vector<double> distances(n_verts);
  for (size_t k = 0; k < n_verts; ++k) {
    double d = GEODESIC_INF;
    tvb::geodesic_internal::SurfacePoint pt(&raw_mesh.vertices()[k]);
    algorithm.best_source(pt, d);
    if (!std::isfinite(d) || d >= GEODESIC_INF || d > eff_max) {
      distances[k] = std::numeric_limits<double>::infinity();
    } else {
      distances[k] = d;
    }
  }
  return distances;
}

/// @brief Compute geodesic distance columns in parallel for @p n_cols single focal vertices.
/// @param mesh Prebuilt immutable geodesic triangle mesh.
/// @param focal_sources Pointer to @p n_cols 0-based focal source vertex indices.
/// @param n_cols Number of focal source columns to compute.
/// @param max_distance Maximum propagation distance cutoff (`>= 0`, default `GEODESIC_INF`).
/// @param n_threads Worker thread count (`0` selects hardware concurrency).
/// @return Row-major array of shape `(num_vertices, n_cols)`: `out[v * n_cols + col]`.
/// @throws std::invalid_argument On invalid thread count, `max_distance`, or null pointers.
/// @throws std::out_of_range If any focal vertex index is out of bounds.
inline std::vector<double> compute_gdist_columns(
    const GeodesicMesh& mesh,
    const int32_t* focal_sources,
    size_t n_cols,
    double max_distance = GEODESIC_INF,
    int n_threads = 0) {
  const double eff_max = detail::validate_max_distance(max_distance);
  const int eff_threads = detail::resolve_threads(n_threads);
  const size_t n_verts = mesh.num_vertices();
  detail::validate_vertex_indices(
      focal_sources, n_cols, n_verts, "focal_indices");

  if (n_verts == 0u || n_cols == 0u) {
    return {};
  }

  const size_t total =
      detail::checked_mul_size(n_verts, n_cols, "compute_gdist_columns");
  std::vector<double> out(total);

  const auto& raw_mesh = mesh.raw();
  const int n_workers = static_cast<int>(
      std::min<size_t>(static_cast<size_t>(eff_threads), n_cols));

  std::atomic<size_t> next_col{0u};
  detail::run_parallel_workers(
      n_workers, [&](int /*worker_id*/, const std::atomic<bool>& cancelled) {
        tvb::geodesic_internal::GeodesicAlgorithmExact algorithm(&raw_mesh);
        std::vector<tvb::geodesic_internal::SurfacePoint> src(1u);
        std::vector<double> col_buf(n_verts);
        for (;;) {
          if (cancelled.load(std::memory_order_acquire)) {
            break;
          }
          const size_t col = next_col.fetch_add(1u, std::memory_order_relaxed);
          if (col >= n_cols) {
            break;
          }
          src[0] = tvb::geodesic_internal::SurfacePoint(
              &raw_mesh.vertices()[static_cast<size_t>(focal_sources[col])]);
          algorithm.propagate(src, eff_max, nullptr);
          for (size_t v = 0; v < n_verts; ++v) {
            double d = GEODESIC_INF;
            tvb::geodesic_internal::SurfacePoint pt(&raw_mesh.vertices()[v]);
            algorithm.best_source(pt, d);
            if (!std::isfinite(d) || d >= GEODESIC_INF || d > eff_max) {
              col_buf[v] = std::numeric_limits<double>::infinity();
            } else {
              col_buf[v] = d;
            }
          }
          for (size_t v = 0; v < n_verts; ++v) {
            out[v * n_cols + col] = col_buf[v];
          }
        }
      });

  return out;
}

/// @brief Compute local geodesic distance matrix within @p max_distance in sorted CSC format.
///
/// Produces deterministic bitwise-identical output for any @p n_threads.
/// @param mesh Prebuilt immutable geodesic triangle mesh.
/// @param max_distance Maximum geodesic distance cutoff (`>= 0`, default `GEODESIC_INF`).
/// @param n_threads Worker thread count (`0` selects hardware concurrency).
/// @return Sorted `(num_vertices, num_vertices)` sparse distance matrix in CSC layout.
/// @throws std::invalid_argument On negative `max_distance` or negative `n_threads`.
inline CscMatrixData local_gdist_matrix_csc(const GeodesicMesh& mesh,
                                            double max_distance = GEODESIC_INF,
                                            int n_threads = 0) {
  const double eff_max = detail::validate_max_distance(max_distance);
  const int eff_threads = detail::resolve_threads(n_threads);
  const size_t n_verts = mesh.num_vertices();

  CscMatrixData result;
  result.n_rows = n_verts;
  result.n_cols = n_verts;

  if (n_verts == 0u || eff_max == 0.0) {
    if (n_verts > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      result.uses_i64 = true;
      result.indptr_i64.assign(n_verts + 1u, 0);
    } else {
      result.indptr_i32.assign(n_verts + 1u, 0);
    }
    return result;
  }

  const auto& raw_mesh = mesh.raw();
  const size_t chunk_size = 16u;
  const size_t max_useful_workers = (n_verts + chunk_size - 1u) / chunk_size;
  const int n_workers = static_cast<int>(std::max<size_t>(
      1u, std::min<size_t>(static_cast<size_t>(eff_threads),
                           max_useful_workers)));

  struct RowSpan {
    uint32_t row = 0;
    size_t offset = 0;
    size_t count = 0;
  };

  struct WorkerOutput {
    std::vector<uint32_t> cols_buf;
    std::vector<double> vals_buf;
    std::vector<RowSpan> row_spans;
    std::vector<size_t> col_counts;
  };

  std::vector<WorkerOutput> workers(static_cast<size_t>(n_workers));
  std::atomic<size_t> cursor{0u};

  detail::run_parallel_workers(
      n_workers, [&](int worker_id, const std::atomic<bool>& cancelled) {
    WorkerOutput& wo = workers[static_cast<size_t>(worker_id)];
    wo.col_counts.assign(n_verts, 0u);
    wo.row_spans.reserve((n_verts / static_cast<size_t>(n_workers)) + 32u);

    tvb::geodesic_internal::GeodesicAlgorithmExact algorithm(&raw_mesh);
    std::vector<tvb::geodesic_internal::SurfacePoint> sources(1u);
    std::vector<uint32_t> v_stamp(n_verts, 0u);
    std::vector<double> v_min_dist(n_verts, GEODESIC_INF);
    std::vector<uint32_t> reached_verts;
    reached_verts.reserve(std::min<size_t>(n_verts, 1024u));
    uint32_t cur_gen = 0u;

    for (;;) {
      if (cancelled.load(std::memory_order_acquire)) {
        break;
      }
      const size_t row_begin =
          cursor.fetch_add(chunk_size, std::memory_order_relaxed);
      if (row_begin >= n_verts) {
        break;
      }
      const size_t row_end = std::min(n_verts, row_begin + chunk_size);

      for (size_t k = row_begin; k < row_end; ++k) {
        if (cancelled.load(std::memory_order_acquire)) {
          break;
        }
        sources[0] =
            tvb::geodesic_internal::SurfacePoint(&raw_mesh.vertices()[k]);
        algorithm.propagate(sources, eff_max, nullptr);

        if (++cur_gen == 0u) {
          std::fill(v_stamp.begin(), v_stamp.end(), 0u);
          cur_gen = 1u;
        }
        reached_verts.clear();

        for (uint32_t eid : algorithm.touched_edges()) {
          const tvb::geodesic_internal::Edge& e = raw_mesh.edges()[eid];
          const tvb::geodesic_internal::IntervalList* lst =
              algorithm.edge_interval_list(eid);

          if (const tvb::geodesic_internal::Interval* iv0 =
                  lst->covering_interval(0.0)) {
            const double d0 = iv0->signal(0.0);
            const uint32_t uid = e.v0()->id();
            if (v_stamp[uid] != cur_gen) {
              v_stamp[uid] = cur_gen;
              v_min_dist[uid] = d0;
              reached_verts.push_back(uid);
            } else if (d0 < v_min_dist[uid]) {
              v_min_dist[uid] = d0;
            }
          }

          const double edge_len = e.length();
          if (const tvb::geodesic_internal::Interval* iv1 =
                  lst->covering_interval(edge_len)) {
            const double d1 = iv1->signal(edge_len);
            const uint32_t vid = e.v1()->id();
            if (v_stamp[vid] != cur_gen) {
              v_stamp[vid] = cur_gen;
              v_min_dist[vid] = d1;
              reached_verts.push_back(vid);
            } else if (d1 < v_min_dist[vid]) {
              v_min_dist[vid] = d1;
            }
          }
        }

        const double stop_lim =
            std::min(eff_max, algorithm.propagation_distance_stopped());
        const size_t span_offset = wo.cols_buf.size();
        for (uint32_t vid : reached_verts) {
          const double d = v_min_dist[vid];
          if (vid != static_cast<uint32_t>(k) &&
              d > 0.0 &&
              d < GEODESIC_INF &&
              d <= stop_lim) {
            wo.cols_buf.push_back(vid);
            wo.vals_buf.push_back(d);
            ++wo.col_counts[vid];
          }
        }
        wo.row_spans.push_back(RowSpan{
            static_cast<uint32_t>(k),
            span_offset,
            wo.cols_buf.size() - span_offset,
        });
      }
    }
  });

  // Merge column counts and map row spans by ascending row index.
  struct GlobalSpan {
    int worker = 0;
    size_t offset = 0;
    size_t count = 0;
  };
  std::vector<GlobalSpan> spans_by_row(n_verts);
  std::vector<size_t> total_col_counts(n_verts, 0u);

  for (int w = 0; w < n_workers; ++w) {
    const WorkerOutput& wo = workers[static_cast<size_t>(w)];
    for (size_t c = 0; c < n_verts; ++c) {
      total_col_counts[c] = detail::checked_add_size(
          total_col_counts[c], wo.col_counts[c], "local_gdist_matrix_csc");
    }
    for (const RowSpan& sp : wo.row_spans) {
      spans_by_row[sp.row] = GlobalSpan{w, sp.offset, sp.count};
    }
  }

  size_t nnz = 0;
  for (size_t c = 0; c < n_verts; ++c) {
    nnz = detail::checked_add_size(
        nnz, total_col_counts[c], "local_gdist_matrix_csc");
  }

  const bool use_i64 =
      (nnz > static_cast<size_t>(std::numeric_limits<int32_t>::max())) ||
      (n_verts > static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  result.uses_i64 = use_i64;
  result.data.resize(nnz);

  auto scatter_csc = [&](auto& indptr_vec, auto& indices_vec) {
    using IndexT = typename std::decay_t<decltype(indices_vec)>::value_type;
    indptr_vec.resize(n_verts + 1u);
    indices_vec.resize(nnz);
    std::vector<size_t> write_pos(n_verts);
    size_t acc = 0;
    for (size_t c = 0; c < n_verts; ++c) {
      indptr_vec[c] = static_cast<IndexT>(acc);
      write_pos[c] = acc;
      acc += total_col_counts[c];
    }
    indptr_vec[n_verts] = static_cast<IndexT>(acc);

    for (size_t r = 0; r < n_verts; ++r) {
      const GlobalSpan& gs = spans_by_row[r];
      const WorkerOutput& wo = workers[static_cast<size_t>(gs.worker)];
      for (size_t t = 0; t < gs.count; ++t) {
        const size_t col = static_cast<size_t>(wo.cols_buf[gs.offset + t]);
        const size_t pos = write_pos[col]++;
        indices_vec[pos] = static_cast<IndexT>(r);
        result.data[pos] = wo.vals_buf[gs.offset + t];
      }
    }
  };

  if (use_i64) {
    scatter_csc(result.indptr_i64, result.indices_i64);
  } else {
    scatter_csc(result.indptr_i32, result.indices_i32);
  }

  return result;
}

/// @brief Compute symmetric pairwise geodesic distance matrix among @p points within
///        @p max_distance, returned as a sorted `(N_v, N_v)` CSC matrix.
/// @param mesh Prebuilt immutable geodesic triangle mesh.
/// @param points Pointer to @p n_points 0-based vertex indices (duplicates are deduplicated).
/// @param n_points Number of selected point indices.
/// @param max_distance Maximum geodesic distance cutoff (`>= 0`, default `GEODESIC_INF`).
/// @param n_threads Worker thread count (`0` selects hardware concurrency).
/// @return Sorted symmetric `(num_vertices, num_vertices)` sparse distance matrix in CSC layout.
/// @throws std::invalid_argument On negative `max_distance`, negative `n_threads`, or null @p points.
/// @throws std::out_of_range If any vertex index in @p points is out of bounds.
inline CscMatrixData distance_matrix_of_selected_points_csc(
    const GeodesicMesh& mesh,
    const int32_t* points,
    size_t n_points,
    double max_distance = GEODESIC_INF,
    int n_threads = 0) {
  const double eff_max = detail::validate_max_distance(max_distance);
  const int eff_threads = detail::resolve_threads(n_threads);
  const size_t n_verts = mesh.num_vertices();
  detail::validate_vertex_indices(points, n_points, n_verts, "points");

  CscMatrixData result;
  result.n_rows = n_verts;
  result.n_cols = n_verts;

  // Deduplicate selected points up front while preserving first-seen order so
  // redundant propagations are avoided and pairwise entries are exactly symmetric.
  std::vector<int32_t> unique_points;
  if (n_points > 0u) {
    struct IndexedPoint {
      int32_t vertex;
      size_t order;
    };
    std::vector<IndexedPoint> indexed(n_points);
    for (size_t i = 0; i < n_points; ++i) {
      indexed[i] = IndexedPoint{points[i], i};
    }
    std::sort(indexed.begin(),
              indexed.end(),
              [](const IndexedPoint& a, const IndexedPoint& b) {
                if (a.vertex != b.vertex) {
                  return a.vertex < b.vertex;
                }
                return a.order < b.order;
              });
    std::vector<IndexedPoint> kept;
    kept.reserve(n_points);
    for (const IndexedPoint& ip : indexed) {
      if (kept.empty() || kept.back().vertex != ip.vertex) {
        kept.push_back(ip);
      }
    }
    std::sort(kept.begin(),
              kept.end(),
              [](const IndexedPoint& a, const IndexedPoint& b) {
                return a.order < b.order;
              });
    unique_points.reserve(kept.size());
    for (const IndexedPoint& ip : kept) {
      unique_points.push_back(ip.vertex);
    }
  }

  if (n_verts == 0u || unique_points.size() < 2u || eff_max == 0.0) {
    if (n_verts > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      result.uses_i64 = true;
      result.indptr_i64.assign(n_verts + 1u, 0);
    } else {
      result.indptr_i32.assign(n_verts + 1u, 0);
    }
    return result;
  }

  struct Triplet {
    int32_t col;
    int32_t row;
    double val;
  };

  const size_t n_unique = unique_points.size();
  const size_t n_tasks = n_unique - 1u;
  const int n_workers = static_cast<int>(
      std::min<size_t>(static_cast<size_t>(eff_threads), n_tasks));

  const auto& raw_mesh = mesh.raw();
  std::vector<std::vector<Triplet>> worker_triplets(
      static_cast<size_t>(n_workers));
  std::atomic<size_t> cursor{0u};

  detail::run_parallel_workers(
      n_workers, [&](int worker_id, const std::atomic<bool>& cancelled) {
    auto& local = worker_triplets[static_cast<size_t>(worker_id)];
    tvb::geodesic_internal::GeodesicAlgorithmExact algorithm(&raw_mesh);
    std::vector<tvb::geodesic_internal::SurfacePoint> sources(1u);
    std::vector<tvb::geodesic_internal::SurfacePoint> stop_points;
    stop_points.reserve(n_unique);

    for (;;) {
      if (cancelled.load(std::memory_order_acquire)) {
        break;
      }
      const size_t i = cursor.fetch_add(1u, std::memory_order_relaxed);
      if (i >= n_tasks) {
        break;
      }
      const int32_t src_v = unique_points[i];
      sources[0] = tvb::geodesic_internal::SurfacePoint(
          &raw_mesh.vertices()[static_cast<size_t>(src_v)]);

      stop_points.clear();
      for (size_t j = i + 1u; j < n_unique; ++j) {
        stop_points.emplace_back(
            &raw_mesh.vertices()[static_cast<size_t>(unique_points[j])]);
      }

      algorithm.propagate(sources, eff_max, &stop_points);

      for (size_t j = 0; j < stop_points.size(); ++j) {
        const int32_t dst_v = unique_points[i + 1u + j];
        double d = GEODESIC_INF;
        algorithm.best_source(stop_points[j], d);
        if (std::isfinite(d) && d > 0.0 && d < GEODESIC_INF && d <= eff_max) {
          local.push_back(Triplet{dst_v, src_v, d});
          local.push_back(Triplet{src_v, dst_v, d});
        }
      }
    }
  });

  size_t total_raw = 0u;
  for (const auto& wt : worker_triplets) {
    total_raw = detail::checked_add_size(
        total_raw, wt.size(), "distance_matrix_of_selected_points_csc");
  }

  std::vector<Triplet> all;
  all.reserve(total_raw);
  for (auto& wt : worker_triplets) {
    all.insert(all.end(), wt.begin(), wt.end());
    std::vector<Triplet>().swap(wt);
  }

  std::sort(all.begin(), all.end(), [](const Triplet& a, const Triplet& b) {
    if (a.col != b.col) {
      return a.col < b.col;
    }
    if (a.row != b.row) {
      return a.row < b.row;
    }
    return a.val < b.val;
  });

  const size_t nnz = all.size();
  const bool use_i64 =
      (nnz > static_cast<size_t>(std::numeric_limits<int32_t>::max())) ||
      (n_verts > static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  result.uses_i64 = use_i64;
  result.data.resize(nnz);

  auto fill_csc = [&](auto& indptr_vec, auto& indices_vec) {
    using IndexT = typename std::decay_t<decltype(indices_vec)>::value_type;
    indptr_vec.assign(n_verts + 1u, 0);
    indices_vec.resize(nnz);
    for (size_t i = 0; i < nnz; ++i) {
      indices_vec[i] = static_cast<IndexT>(all[i].row);
      result.data[i] = all[i].val;
      ++indptr_vec[static_cast<size_t>(all[i].col) + 1u];
    }
    for (size_t c = 0; c < n_verts; ++c) {
      indptr_vec[c + 1u] += indptr_vec[c];
    }
  };

  if (use_i64) {
    fill_csc(result.indptr_i64, result.indices_i64);
  } else {
    fill_csc(result.indptr_i32, result.indices_i32);
  }

  return result;
}

/// @}

}  // namespace tvb::gdist
