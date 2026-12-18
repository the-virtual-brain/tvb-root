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

// Nanobind bindings for TVB C++17 geodesic distances (_cpp.gdist).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_gdist.hpp"

namespace nb = nanobind;

namespace tvb::gdist {

namespace {

using VertArray = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig>;
using TriArray = nb::ndarray<nb::numpy, const int32_t, nb::ndim<2>, nb::c_contig>;
using IdxArray = nb::ndarray<nb::numpy, const int32_t, nb::ndim<1>, nb::c_contig>;

template <typename T>
nb::ndarray<nb::numpy, T> vec_to_zero_copy_ndarray(
    std::vector<T>&& vec,
    std::initializer_list<size_t> shape_list) {
  std::vector<size_t> shape(shape_list);
  size_t expected = 1u;
  for (size_t s : shape) {
    if (s != 0u && expected > std::numeric_limits<size_t>::max() / s) {
      throw std::overflow_error("vec_to_zero_copy_ndarray: shape overflow");
    }
    expected *= s;
  }
  if (vec.size() != expected) {
    throw std::invalid_argument(
        "vec_to_zero_copy_ndarray: vector size (" + std::to_string(vec.size()) +
        ") does not match shape product (" + std::to_string(expected) + ")");
  }
  auto heap_vec = std::make_unique<std::vector<T>>(std::move(vec));
  if (heap_vec->empty()) {
    // Ensure data() is non-null even for zero-length ndarrays.
    heap_vec->reserve(1u);
  }
  T* ptr = heap_vec->data();
  nb::capsule owner(heap_vec.get(), [](void* p) noexcept {
    delete static_cast<std::vector<T>*>(p);
  });
  heap_vec.release();
  return nb::ndarray<nb::numpy, T>(ptr, shape.size(), shape.data(), owner);
}

inline void validate_mesh_arrays(const VertArray& vertices,
                                 const TriArray& triangles) {
  if (vertices.shape(1) != 3u) {
    throw std::invalid_argument("vertices must have shape (N, 3)");
  }
  if (triangles.shape(1) != 3u) {
    throw std::invalid_argument("triangles must have shape (F, 3)");
  }
}

nb::tuple csc_to_tuple(CscMatrixData&& csc) {
  const size_t nnz = csc.data.size();
  const size_t n = csc.n_rows;
  auto data_arr = vec_to_zero_copy_ndarray<double>(std::move(csc.data), {nnz});
  if (csc.uses_i64) {
    auto idx_arr =
        vec_to_zero_copy_ndarray<int64_t>(std::move(csc.indices_i64), {nnz});
    auto ptr_arr =
        vec_to_zero_copy_ndarray<int64_t>(std::move(csc.indptr_i64), {n + 1u});
    return nb::make_tuple(
        std::move(data_arr), std::move(idx_arr), std::move(ptr_arr), n);
  }
  auto idx_arr =
      vec_to_zero_copy_ndarray<int32_t>(std::move(csc.indices_i32), {nnz});
  auto ptr_arr =
      vec_to_zero_copy_ndarray<int32_t>(std::move(csc.indptr_i32), {n + 1u});
  return nb::make_tuple(
      std::move(data_arr), std::move(idx_arr), std::move(ptr_arr), n);
}

std::shared_ptr<GeodesicMesh> make_mesh(const VertArray& vertices,
                                        const TriArray& triangles,
                                        bool is_one_indexed) {
  validate_mesh_arrays(vertices, triangles);
  const double* v_ptr = vertices.data();
  const size_t n_verts = vertices.shape(0);
  const int32_t* t_ptr = triangles.data();
  const size_t n_tris = triangles.shape(0);

  nb::gil_scoped_release nogil;
  return std::make_shared<GeodesicMesh>(
      v_ptr, n_verts, t_ptr, n_tris, is_one_indexed);
}

nb::ndarray<nb::numpy, double> mesh_compute_gdist(
    const GeodesicMesh& mesh,
    const std::optional<IdxArray>& source_indices,
    const std::optional<IdxArray>& target_indices,
    double max_distance) {
  const int32_t default_src = 0;
  const int32_t* src_ptr = nullptr;
  size_t n_src = 0u;
  if (source_indices.has_value()) {
    src_ptr = source_indices->data();
    n_src = source_indices->shape(0);
  } else if (mesh.num_vertices() > 0u) {
    src_ptr = &default_src;
    n_src = 1u;
  }

  const bool has_targets = target_indices.has_value();
  const int32_t* trg_ptr = has_targets ? target_indices->data() : nullptr;
  const size_t n_trg = has_targets ? target_indices->shape(0) : 0u;

  std::vector<double> out;
  {
    nb::gil_scoped_release nogil;
    out = compute_gdist(
        mesh, src_ptr, n_src, trg_ptr, n_trg, has_targets, max_distance);
  }
  const size_t n_out = out.size();
  return vec_to_zero_copy_ndarray<double>(std::move(out), {n_out});
}

nb::ndarray<nb::numpy, double> mesh_compute_gdist_columns(
    const GeodesicMesh& mesh,
    const IdxArray& focal_indices,
    double max_distance,
    int n_threads) {
  const int32_t* f_ptr = focal_indices.data();
  const size_t n_cols = focal_indices.shape(0);
  const size_t n_verts = mesh.num_vertices();

  std::vector<double> out;
  {
    nb::gil_scoped_release nogil;
    out = compute_gdist_columns(mesh, f_ptr, n_cols, max_distance, n_threads);
  }
  return vec_to_zero_copy_ndarray<double>(std::move(out), {n_verts, n_cols});
}

nb::tuple mesh_local_gdist_matrix_csc(const GeodesicMesh& mesh,
                                      double max_distance,
                                      int n_threads) {
  CscMatrixData csc;
  {
    nb::gil_scoped_release nogil;
    csc = local_gdist_matrix_csc(mesh, max_distance, n_threads);
  }
  return csc_to_tuple(std::move(csc));
}

nb::tuple mesh_distance_matrix_of_selected_points_csc(const GeodesicMesh& mesh,
                                                      const IdxArray& points,
                                                      double max_distance,
                                                      int n_threads) {
  const int32_t* p_ptr = points.data();
  const size_t n_pts = points.shape(0);
  CscMatrixData csc;
  {
    nb::gil_scoped_release nogil;
    csc = distance_matrix_of_selected_points_csc(
        mesh, p_ptr, n_pts, max_distance, n_threads);
  }
  return csc_to_tuple(std::move(csc));
}

}  // namespace

void bind_gdist_module(nb::module_& m) {
  auto g = m.def_submodule(
      "gdist", "Exact polyhedral geodesic distances (C++17 MMP)");
  g.attr("GEODESIC_INF") = GEODESIC_INF;

  nb::class_<GeodesicMesh>(g, "GeodesicMesh")
      .def(nb::new_(&make_mesh),
           nb::arg("vertices"),
           nb::arg("triangles"),
           nb::arg("is_one_indexed") = false)
      .def_prop_ro("num_vertices", &GeodesicMesh::num_vertices)
      .def_prop_ro("num_triangles", &GeodesicMesh::num_triangles)
      .def_prop_ro("num_edges", &GeodesicMesh::num_edges)
      .def_prop_ro("is_one_indexed", &GeodesicMesh::is_one_indexed)
      .def("compute_gdist",
           &mesh_compute_gdist,
           nb::arg("source_indices") = nb::none(),
           nb::arg("target_indices") = nb::none(),
           nb::arg("max_distance") = GEODESIC_INF)
      .def("compute_gdist_columns",
           &mesh_compute_gdist_columns,
           nb::arg("focal_indices"),
           nb::arg("max_distance") = GEODESIC_INF,
           nb::arg("n_threads") = 0)
      .def("local_gdist_matrix_csc",
           &mesh_local_gdist_matrix_csc,
           nb::arg("max_distance") = GEODESIC_INF,
           nb::arg("n_threads") = 0)
      .def("distance_matrix_of_selected_points_csc",
           &mesh_distance_matrix_of_selected_points_csc,
           nb::arg("points"),
           nb::arg("max_distance") = GEODESIC_INF,
           nb::arg("n_threads") = 0);

  g.def(
      "compute_gdist",
      [](const VertArray& vertices,
         const TriArray& triangles,
         const std::optional<IdxArray>& source_indices,
         const std::optional<IdxArray>& target_indices,
         double max_distance,
         bool is_one_indexed) {
        auto mesh = make_mesh(vertices, triangles, is_one_indexed);
        return mesh_compute_gdist(
            *mesh, source_indices, target_indices, max_distance);
      },
      nb::arg("vertices"),
      nb::arg("triangles"),
      nb::arg("source_indices") = nb::none(),
      nb::arg("target_indices") = nb::none(),
      nb::arg("max_distance") = GEODESIC_INF,
      nb::arg("is_one_indexed") = false);

  g.def(
      "compute_gdist_columns",
      [](const VertArray& vertices,
         const TriArray& triangles,
         const IdxArray& focal_indices,
         double max_distance,
         bool is_one_indexed,
         int n_threads) {
        auto mesh = make_mesh(vertices, triangles, is_one_indexed);
        return mesh_compute_gdist_columns(
            *mesh, focal_indices, max_distance, n_threads);
      },
      nb::arg("vertices"),
      nb::arg("triangles"),
      nb::arg("focal_indices"),
      nb::arg("max_distance") = GEODESIC_INF,
      nb::arg("is_one_indexed") = false,
      nb::arg("n_threads") = 0);

  g.def(
      "local_gdist_matrix_csc",
      [](const VertArray& vertices,
         const TriArray& triangles,
         double max_distance,
         bool is_one_indexed,
         int n_threads) {
        auto mesh = make_mesh(vertices, triangles, is_one_indexed);
        return mesh_local_gdist_matrix_csc(*mesh, max_distance, n_threads);
      },
      nb::arg("vertices"),
      nb::arg("triangles"),
      nb::arg("max_distance") = GEODESIC_INF,
      nb::arg("is_one_indexed") = false,
      nb::arg("n_threads") = 0);

  g.def(
      "distance_matrix_of_selected_points_csc",
      [](const VertArray& vertices,
         const TriArray& triangles,
         const IdxArray& points,
         double max_distance,
         bool is_one_indexed,
         int n_threads) {
        auto mesh = make_mesh(vertices, triangles, is_one_indexed);
        return mesh_distance_matrix_of_selected_points_csc(
            *mesh, points, max_distance, n_threads);
      },
      nb::arg("vertices"),
      nb::arg("triangles"),
      nb::arg("points"),
      nb::arg("max_distance") = GEODESIC_INF,
      nb::arg("is_one_indexed") = false,
      nb::arg("n_threads") = 0);
}

}  // namespace tvb::gdist
