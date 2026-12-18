#pragma once
// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
// Shared nanobind helpers, checked array allocators, zero-copy ndarray
// transfers, and submodule binder declarations for TVB C++ binding TUs.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace tvb {

inline size_t checked_mul_size(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": array size overflow");
  }
  return a * b;
}

template <typename T>
inline nanobind::ndarray<nanobind::numpy, T> make_owned_array(
    const std::vector<size_t> &shape) {
  size_t n = 1u;
  for (size_t s : shape) {
    n = checked_mul_size(n, s, "make_owned_array");
  }
  (void)checked_mul_size(n, sizeof(T), "make_owned_array");
  const size_t alloc_n = std::max<size_t>(1u, n);
  std::unique_ptr<T[]> guard(new T[alloc_n]());
  T *buf = guard.get();
  nanobind::capsule owner(buf,
                          [](void *p) noexcept { delete[] static_cast<T *>(p); });
  guard.release();
  return nanobind::ndarray<nanobind::numpy, T>(buf, shape.size(), shape.data(),
                                               owner);
}

// Transfer ownership of a heap-allocated std::vector<T> into a NumPy ndarray
// without an extra memcpy when the vector size matches the shape product.
template <typename T>
inline nanobind::ndarray<nanobind::numpy, T> make_owned_ndarray(
    std::vector<T> &&vec, const std::vector<size_t> &shape) {
  static_assert(!std::is_same_v<T, bool>,
                "make_owned_ndarray does not support std::vector<bool>");
  size_t expected = 1u;
  for (size_t s : shape) {
    expected = checked_mul_size(expected, s, "make_owned_ndarray");
  }
  (void)checked_mul_size(expected, sizeof(T), "make_owned_ndarray");
  if (vec.size() != expected) {
    throw std::invalid_argument(
        "make_owned_ndarray: vector size (" + std::to_string(vec.size()) +
        ") does not match shape product (" + std::to_string(expected) + ")");
  }
  auto heap_vec = std::make_unique<std::vector<T>>(std::move(vec));
  if (heap_vec->empty()) {
    heap_vec->reserve(1u);
  }
  T *ptr = heap_vec->data();
  nanobind::capsule owner(
      heap_vec.get(),
      [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
  heap_vec.release();
  return nanobind::ndarray<nanobind::numpy, T>(ptr, shape.size(), shape.data(),
                                               owner);
}

}  // namespace tvb

namespace tvb::ir {

// Forward declarations for domain-scoped IR & bifurcation binding TUs.
void bind_models(nanobind::module_ &m_ir);
void bind_sim(nanobind::module_ &m_ir);
void bind_sweep(nanobind::module_ &m_ir);
void bind_features(nanobind::module_ &parent, nanobind::module_ &m_ir);
void bind_adjoint(nanobind::module_ &m_ir);
void bind_fit_optim(nanobind::module_ &parent, nanobind::module_ &m_ir);
void bind_fit_bayes(nanobind::module_ &parent, nanobind::module_ &m_ir);
void bind_bifurcation_module(nanobind::module_ &parent);

namespace nb_detail {

namespace nb = nanobind;

template <typename DstT, typename SrcT>
inline DstT checked_int_cast(SrcT v) {
  if constexpr (std::is_same_v<SrcT, bool>) {
    return v ? static_cast<DstT>(1) : static_cast<DstT>(0);
  } else if constexpr (std::is_signed_v<SrcT> && std::is_signed_v<DstT>) {
    if (static_cast<int64_t>(v) <
            static_cast<int64_t>(std::numeric_limits<DstT>::min()) ||
        static_cast<int64_t>(v) >
            static_cast<int64_t>(std::numeric_limits<DstT>::max())) {
      throw std::out_of_range("integer value out of range for target type");
    }
    return static_cast<DstT>(v);
  } else if constexpr (std::is_unsigned_v<SrcT> && std::is_unsigned_v<DstT>) {
    if (static_cast<uint64_t>(v) >
        static_cast<uint64_t>(std::numeric_limits<DstT>::max())) {
      throw std::out_of_range(
          "unsigned integer value out of range for target type");
    }
    return static_cast<DstT>(v);
  } else if constexpr (std::is_signed_v<SrcT> && std::is_unsigned_v<DstT>) {
    if (v < 0 || static_cast<uint64_t>(v) >
                     static_cast<uint64_t>(std::numeric_limits<DstT>::max())) {
      throw std::out_of_range(
          "integer value out of range for unsigned target type");
    }
    return static_cast<DstT>(v);
  } else {
    // unsigned SrcT -> signed DstT
    if (static_cast<uint64_t>(v) >
        static_cast<uint64_t>(std::numeric_limits<DstT>::max())) {
      throw std::out_of_range(
          "unsigned integer value out of range for signed target type");
    }
    return static_cast<DstT>(v);
  }
}

template <typename SrcT, typename DstT>
inline void copy_int_ndarray_c_order(
    const nb::ndarray<nb::numpy, const SrcT> &arr, std::vector<DstT> &out) {
  const size_t ndim = arr.ndim();
  const size_t total = arr.size();
  out.resize(total);
  if (total == 0) return;

  const SrcT *base = arr.data();
  if (ndim == 0) {
    out[0] = checked_int_cast<DstT>(*base);
    return;
  }

  const int64_t *strides = arr.stride_ptr();
  if (strides == nullptr) {
    if constexpr (std::is_same_v<SrcT, DstT>) {
      std::memcpy(out.data(), base, total * sizeof(DstT));
    } else {
      for (size_t i = 0; i < total; ++i) {
        out[i] = checked_int_cast<DstT>(base[i]);
      }
    }
    return;
  }

  bool is_c = true;
  int64_t expected_stride = 1;
  for (size_t d = ndim; d-- > 0;) {
    if (arr.shape(d) > 1 && strides[d] != expected_stride) {
      is_c = false;
      break;
    }
    expected_stride *= static_cast<int64_t>(arr.shape(d));
  }

  if (is_c) {
    if constexpr (std::is_same_v<SrcT, DstT>) {
      std::memcpy(out.data(), base, total * sizeof(DstT));
    } else {
      for (size_t i = 0; i < total; ++i) {
        out[i] = checked_int_cast<DstT>(base[i]);
      }
    }
    return;
  }

  std::vector<size_t> idx(ndim, 0);
  for (size_t flat = 0; flat < total; ++flat) {
    int64_t elem_off = 0;
    for (size_t d = 0; d < ndim; ++d) {
      elem_off += static_cast<int64_t>(idx[d]) * strides[d];
    }
    out[flat] = checked_int_cast<DstT>(base[elem_off]);
    for (size_t d = ndim; d-- > 0;) {
      if (++idx[d] < arr.shape(d)) break;
      idx[d] = 0;
    }
  }
}

// Copy any strided or contiguous NumPy ndarray in logical row-major (C) order.
template <typename SrcT, typename DstT>
inline void copy_ndarray_c_order(const nb::ndarray<nb::numpy, const SrcT> &arr,
                                 std::vector<DstT> &out,
                                 std::vector<size_t> *shape_out = nullptr) {
  const size_t ndim = arr.ndim();
  if (shape_out != nullptr) {
    shape_out->resize(ndim);
    for (size_t d = 0; d < ndim; ++d) (*shape_out)[d] = arr.shape(d);
  }
  const size_t total = arr.size();
  out.resize(total);
  if (total == 0) return;

  const SrcT *base = arr.data();
  if (ndim == 0) {
    out[0] = static_cast<DstT>(*base);
    return;
  }

  const int64_t *strides = arr.stride_ptr();
  if (strides == nullptr) {
    if constexpr (std::is_same_v<SrcT, DstT>) {
      std::memcpy(out.data(), base, total * sizeof(DstT));
    } else {
      for (size_t i = 0; i < total; ++i) out[i] = static_cast<DstT>(base[i]);
    }
    return;
  }

  bool is_c = true;
  int64_t expected_stride = 1;
  for (size_t d = ndim; d-- > 0;) {
    if (arr.shape(d) > 1 && strides[d] != expected_stride) {
      is_c = false;
      break;
    }
    expected_stride *= static_cast<int64_t>(arr.shape(d));
  }

  if (is_c) {
    if constexpr (std::is_same_v<SrcT, DstT>) {
      std::memcpy(out.data(), base, total * sizeof(DstT));
    } else {
      for (size_t i = 0; i < total; ++i) out[i] = static_cast<DstT>(base[i]);
    }
    return;
  }

  std::vector<size_t> idx(ndim, 0);
  for (size_t flat = 0; flat < total; ++flat) {
    int64_t elem_off = 0;
    for (size_t d = 0; d < ndim; ++d) {
      elem_off += static_cast<int64_t>(idx[d]) * strides[d];
    }
    out[flat] = static_cast<DstT>(base[elem_off]);
    for (size_t d = ndim; d-- > 0;) {
      if (++idx[d] < arr.shape(d)) break;
      idx[d] = 0;
    }
  }
}

inline bool is_non_string_sequence(nb::handle h) {
  return nb::isinstance<nb::sequence>(h) && !nb::isinstance<nb::str>(h) &&
         !nb::isinstance<nb::bytes>(h) && !nb::isinstance<nb::bytearray>(h);
}

template <typename DstT>
inline std::vector<DstT> to_integer_vec(nb::handle h);

template <typename DstT>
inline void flatten_sequence_into(nb::handle h, std::vector<DstT> &out,
                                  int depth = 0) {
  if (depth > 8) {
    throw std::invalid_argument("sequence nesting depth exceeds limit (8)");
  }
  nb::sequence seq = nb::borrow<nb::sequence>(h);
  for (nb::handle item : seq) {
    if (is_non_string_sequence(item) || nb::ndarray_check(item)) {
      if (nb::ndarray_check(item)) {
        if constexpr (std::is_same_v<DstT, double> ||
                      std::is_floating_point_v<DstT>) {
          auto np = nb::module_::import_("numpy");
          const char *dt = std::is_same_v<DstT, double> ? "float64" : "float32";
          nb::object arr_obj =
              np.attr("ascontiguousarray")(item, nb::arg("dtype") = dt);
          if constexpr (std::is_same_v<DstT, double>) {
            nb::ndarray<nb::numpy, const double, nb::c_contig> arr;
            if (!nb::try_cast(arr_obj, arr)) {
              throw std::invalid_argument("expected numeric array or sequence");
            }
            const double *p = arr.data();
            out.reserve(out.size() + arr.size());
            for (size_t i = 0; i < arr.size(); ++i) {
              out.push_back(p[i]);
            }
          } else {
            nb::ndarray<nb::numpy, const float, nb::c_contig> arr;
            if (!nb::try_cast(arr_obj, arr)) {
              throw std::invalid_argument("expected numeric array or sequence");
            }
            const float *p = arr.data();
            out.reserve(out.size() + arr.size());
            for (size_t i = 0; i < arr.size(); ++i) {
              out.push_back(static_cast<DstT>(p[i]));
            }
          }
        } else {
          std::vector<DstT> nested = to_integer_vec<DstT>(item);
          out.insert(out.end(), nested.begin(), nested.end());
        }
      } else {
        flatten_sequence_into<DstT>(item, out, depth + 1);
      }
    } else {
      if constexpr (!std::is_floating_point_v<DstT>) {
        if (nb::isinstance<nb::bool_>(item)) {
          out.push_back(nb::cast<bool>(item) ? static_cast<DstT>(1)
                                             : static_cast<DstT>(0));
          continue;
        }
        int64_t iv = 0;
        if (nb::try_cast(item, iv)) {
          out.push_back(checked_int_cast<DstT>(iv));
          continue;
        }
        uint64_t uv = 0;
        if (nb::try_cast(item, uv)) {
          out.push_back(checked_int_cast<DstT>(uv));
          continue;
        }
        if (nb::isinstance<nb::int_>(item)) {
          throw std::out_of_range("integer value out of range for target type");
        }
        bool bv = false;
        if (nb::try_cast(item, bv)) {
          out.push_back(bv ? static_cast<DstT>(1) : static_cast<DstT>(0));
          continue;
        }
        throw std::invalid_argument(
            "sequence contains incompatible element type");
      } else {
        DstT val{};
        if (!nb::try_cast(item, val)) {
          throw std::invalid_argument(
              "sequence contains incompatible element type");
        }
        out.push_back(val);
      }
    }
  }
}

template <typename SrcT, typename DstT>
inline bool try_copy_fp_ndarray(nb::handle h, std::vector<DstT> &out,
                                std::vector<size_t> *shape_out) {
  nb::ndarray<nb::numpy, const SrcT> arr;
  if (!nb::try_cast(h, arr)) return false;
  copy_ndarray_c_order<SrcT, DstT>(arr, out, shape_out);
  return true;
}

template <typename DstT>
inline std::vector<DstT> to_fp_vec(nb::handle h,
                                   std::vector<size_t> *shape_out = nullptr) {
  std::vector<DstT> out;
  if (shape_out != nullptr) shape_out->clear();
  if (h.is_none()) return out;

  // Fast C-contiguous paths first.
  {
    nb::ndarray<nb::numpy, const DstT, nb::c_contig> arr;
    if (nb::try_cast(h, arr)) {
      if (shape_out != nullptr) {
        shape_out->resize(arr.ndim());
        for (size_t d = 0; d < arr.ndim(); ++d) (*shape_out)[d] = arr.shape(d);
      }
      out.assign(arr.data(), arr.data() + arr.size());
      return out;
    }
  }
  {
    using OtherFP = std::conditional_t<std::is_same_v<DstT, float>, double, float>;
    nb::ndarray<nb::numpy, const OtherFP, nb::c_contig> arr;
    if (nb::try_cast(h, arr)) {
      if (shape_out != nullptr) {
        shape_out->resize(arr.ndim());
        for (size_t d = 0; d < arr.ndim(); ++d) (*shape_out)[d] = arr.shape(d);
      }
      const size_t n = arr.size();
      out.resize(n);
      const OtherFP *p = arr.data();
      for (size_t i = 0; i < n; ++i) out[i] = static_cast<DstT>(p[i]);
      return out;
    }
  }

  // General strided ndarray paths across standard numeric dtypes.
  if (try_copy_fp_ndarray<double, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<float, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<int64_t, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<int32_t, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<uint64_t, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<uint32_t, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<int16_t, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<uint16_t, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<int8_t, DstT>(h, out, shape_out) ||
      try_copy_fp_ndarray<uint8_t, DstT>(h, out, shape_out)) {
    return out;
  }

  // Fallback for exotic NumPy dtypes (e.g. float16) or shaped sequences.
  if (nb::ndarray_check(h) || (shape_out != nullptr && is_non_string_sequence(h))) {
    auto np = nb::module_::import_("numpy");
    const char *dt = std::is_same_v<DstT, double> ? "float64" : "float32";
    nb::object arr_obj =
        np.attr("ascontiguousarray")(h, nb::arg("dtype") = dt);
    nb::ndarray<nb::numpy, const DstT, nb::c_contig> arr;
    if (!nb::try_cast(arr_obj, arr)) {
      throw std::invalid_argument("expected float-compatible array or sequence");
    }
    if (shape_out != nullptr) {
      shape_out->resize(arr.ndim());
      for (size_t d = 0; d < arr.ndim(); ++d) (*shape_out)[d] = arr.shape(d);
    }
    out.assign(arr.data(), arr.data() + arr.size());
    return out;
  }

  if (is_non_string_sequence(h)) {
    flatten_sequence_into<DstT>(h, out);
    return out;
  }

  throw std::invalid_argument("expected float array or sequence");
}

inline std::vector<float> to_float_vec(
    nb::handle h, std::vector<size_t> *shape_out = nullptr) {
  return to_fp_vec<float>(h, shape_out);
}

inline std::vector<double> to_double_vec(
    nb::handle h, std::vector<size_t> *shape_out = nullptr) {
  return to_fp_vec<double>(h, shape_out);
}

template <typename SrcT, typename DstT>
inline bool try_copy_int_ndarray(nb::handle h, std::vector<DstT> &out) {
  nb::ndarray<nb::numpy, const SrcT> arr;
  if (!nb::try_cast(h, arr, /*convert=*/false)) return false;
  copy_int_ndarray_c_order<SrcT, DstT>(arr, out);
  return true;
}

template <typename DstT>
inline std::vector<DstT> to_integer_vec(nb::handle h) {
  std::vector<DstT> out;
  if (h.is_none()) return out;

  // Fast exact-dtype C-contiguous path first (zero dtype coercion).
  {
    nb::ndarray<nb::numpy, const DstT, nb::c_contig> arr;
    if (nb::try_cast(h, arr, /*convert=*/false)) {
      const size_t n = arr.size();
      out.resize(n);
      if (n > 0) std::memcpy(out.data(), arr.data(), n * sizeof(DstT));
      return out;
    }
  }
  // Fast C-contiguous int32/int64 paths (exact dtype only, with range checks).
  {
    nb::ndarray<nb::numpy, const int32_t, nb::c_contig> arr;
    if (nb::try_cast(h, arr, /*convert=*/false)) {
      const size_t n = arr.size();
      out.resize(n);
      const int32_t *p = arr.data();
      for (size_t i = 0; i < n; ++i) out[i] = checked_int_cast<DstT>(p[i]);
      return out;
    }
  }
  {
    nb::ndarray<nb::numpy, const int64_t, nb::c_contig> arr;
    if (nb::try_cast(h, arr, /*convert=*/false)) {
      const size_t n = arr.size();
      out.resize(n);
      const int64_t *p = arr.data();
      for (size_t i = 0; i < n; ++i) out[i] = checked_int_cast<DstT>(p[i]);
      return out;
    }
  }

  // General strided integer / bool ndarray paths.
  if (try_copy_int_ndarray<int32_t, DstT>(h, out) ||
      try_copy_int_ndarray<int64_t, DstT>(h, out) ||
      try_copy_int_ndarray<uint32_t, DstT>(h, out) ||
      try_copy_int_ndarray<uint64_t, DstT>(h, out) ||
      try_copy_int_ndarray<int16_t, DstT>(h, out) ||
      try_copy_int_ndarray<uint16_t, DstT>(h, out) ||
      try_copy_int_ndarray<int8_t, DstT>(h, out) ||
      try_copy_int_ndarray<uint8_t, DstT>(h, out) ||
      try_copy_int_ndarray<bool, DstT>(h, out)) {
    return out;
  }

  if (nb::ndarray_check(h)) {
    throw std::invalid_argument("expected integer ndarray");
  }

  if (is_non_string_sequence(h)) {
    flatten_sequence_into<DstT>(h, out, 0);
    return out;
  }

  throw std::invalid_argument("expected integer array or sequence");
}

inline std::vector<int> to_int_vec(nb::handle h) {
  return to_integer_vec<int>(h);
}

inline std::vector<int32_t> to_i32_vec(nb::handle h) {
  return to_integer_vec<int32_t>(h);
}

inline std::vector<uint8_t> to_u8_vec(nb::handle h) {
  return to_integer_vec<uint8_t>(h);
}

inline std::vector<uint32_t> to_u32_vec(nb::handle h) {
  return to_integer_vec<uint32_t>(h);
}

inline std::vector<uint64_t> to_u64_vec(nb::handle h) {
  return to_integer_vec<uint64_t>(h);
}

template <typename T>
inline std::vector<T> to_obj_vec(nb::handle h) {
  std::vector<T> out;
  if (h.is_none()) return out;
  if (nb::try_cast(h, out)) return out;
  if (!is_non_string_sequence(h)) {
    throw std::invalid_argument("expected a sequence");
  }
  nb::sequence seq = nb::borrow<nb::sequence>(h);
  out.reserve(nb::len(seq));
  for (nb::handle item : seq) {
    T val;
    if (!nb::try_cast(item, val)) {
      throw std::invalid_argument("sequence contains incompatible element type");
    }
    out.push_back(std::move(val));
  }
  return out;
}

inline std::vector<std::string> to_str_vec(nb::handle h) {
  std::vector<std::string> out;
  if (h.is_none()) return out;
  if (nb::try_cast(h, out)) return out;
  if (!is_non_string_sequence(h)) {
    throw std::invalid_argument("expected a sequence of strings");
  }
  nb::sequence seq = nb::borrow<nb::sequence>(h);
  out.reserve(nb::len(seq));
  for (nb::handle item : seq) {
    std::string val;
    if (!nb::try_cast(item, val)) {
      throw std::invalid_argument("sequence contains non-string element");
    }
    out.push_back(std::move(val));
  }
  return out;
}

inline std::vector<std::vector<float>> to_float_vec_list(
    nb::handle h, const char *desc = "initial-state arrays") {
  std::vector<std::vector<float>> out;
  if (h.is_none()) return out;
  if (!is_non_string_sequence(h)) {
    throw std::invalid_argument(std::string("expected a sequence of ") + desc +
                                " or None");
  }
  nb::sequence seq = nb::borrow<nb::sequence>(h);
  out.reserve(nb::len(seq));
  for (nb::handle item : seq) {
    out.push_back(to_float_vec(item));
  }
  return out;
}

inline nb::ndarray<nb::numpy, float> vec_to_f32(
    std::vector<float> &&vec, const std::vector<size_t> &shape) {
  return ::tvb::make_owned_ndarray<float>(std::move(vec), shape);
}

inline nb::ndarray<nb::numpy, float> vec_to_f32(
    const std::vector<float> &vec, const std::vector<size_t> &shape) {
  auto arr = ::tvb::make_owned_array<float>(shape);
  if (vec.size() != static_cast<size_t>(arr.size())) {
    throw std::invalid_argument(
        "vec_to_f32: vector size (" + std::to_string(vec.size()) +
        ") does not match shape product (" + std::to_string(arr.size()) + ")");
  }
  if (!vec.empty()) {
    std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(float));
  }
  return arr;
}

inline nb::ndarray<nb::numpy, double> vec_to_f64(
    std::vector<double> &&vec, const std::vector<size_t> &shape) {
  return ::tvb::make_owned_ndarray<double>(std::move(vec), shape);
}

inline nb::ndarray<nb::numpy, double> vec_to_f64(
    const std::vector<double> &vec, const std::vector<size_t> &shape) {
  auto arr = ::tvb::make_owned_array<double>(shape);
  if (vec.size() != static_cast<size_t>(arr.size())) {
    throw std::invalid_argument(
        "vec_to_f64: vector size (" + std::to_string(vec.size()) +
        ") does not match shape product (" + std::to_string(arr.size()) + ")");
  }
  if (!vec.empty()) {
    std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(double));
  }
  return arr;
}

template <typename DrainOutputT>
inline nb::list drain_to_py(std::vector<DrainOutputT> &&outs) {
  nb::list res;
  for (DrainOutputT &d : outs) {
    if (d.n_emit < 0 || d.n_voi < 0 || d.n_space < 0 || d.n_modes < 0) {
      throw std::runtime_error(
          "drain_to_py: negative monitor output dimension");
    }
    const std::vector<size_t> t_shape = {static_cast<size_t>(d.n_emit)};
    if (d.times.size() != t_shape[0]) {
      throw std::runtime_error(
          "drain_to_py: times length (" + std::to_string(d.times.size()) +
          ") does not match n_emit (" + std::to_string(t_shape[0]) + ")");
    }
    auto t_arr =
        ::tvb::make_owned_ndarray<double>(std::move(d.times), t_shape);

    const std::vector<size_t> d_shape = {
        static_cast<size_t>(d.n_emit), static_cast<size_t>(d.n_voi),
        static_cast<size_t>(d.n_space), static_cast<size_t>(d.n_modes)};
    const size_t d_expected = ::tvb::checked_mul_size(
        static_cast<size_t>(d.n_emit),
        ::tvb::checked_mul_size(
            static_cast<size_t>(d.n_voi),
            ::tvb::checked_mul_size(static_cast<size_t>(d.n_space),
                                    static_cast<size_t>(d.n_modes),
                                    "drain_to_py"),
            "drain_to_py"),
        "drain_to_py");
    if (d.data.size() != d_expected) {
      throw std::runtime_error(
          "drain_to_py: data length (" + std::to_string(d.data.size()) +
          ") does not match shape product (" + std::to_string(d_expected) + ")");
    }
    auto d_arr =
        ::tvb::make_owned_ndarray<float>(std::move(d.data), d_shape);
    res.append(nb::make_tuple(std::move(t_arr), std::move(d_arr)));
  }
  return res;
}

inline bool is_0d_ndarray(nb::handle h) {
  if (!nb::ndarray_check(h)) return false;
  nb::ndarray<> arr;
  if (nb::try_cast(h, arr)) return arr.ndim() == 0;
  if (PyObject *raw_ndim = PyObject_GetAttrString(h.ptr(), "ndim")) {
    nb::object ndim_obj = nb::steal<nb::object>(raw_ndim);
    size_t nd = 1u;
    return nb::try_cast<size_t>(ndim_obj, nd) && nd == 0u;
  }
  PyErr_Clear();
  return false;
}

inline double parse_window_endpoint(nb::handle v) {
  if (nb::isinstance<nb::bool_>(v)) {
    throw std::invalid_argument(
        "windows_ms endpoints must be numeric, not bool");
  }
  if (nb::ndarray_check(v)) {
    nb::ndarray<> arr;
    if (!nb::try_cast(v, arr) || arr.ndim() != 0) {
      throw std::invalid_argument(
          "windows_ms endpoints must be scalar numbers");
    }
  }
  if (PyObject *raw_dt = PyObject_GetAttrString(v.ptr(), "dtype")) {
    nb::object dt = nb::steal<nb::object>(raw_dt);
    if (PyObject *raw_kind = PyObject_GetAttrString(dt.ptr(), "kind")) {
      nb::object kind_obj = nb::steal<nb::object>(raw_kind);
      std::string kind;
      if (nb::try_cast<std::string>(kind_obj, kind) && kind == "b") {
        throw std::invalid_argument(
            "windows_ms endpoints must be numeric, not bool");
      }
    } else {
      PyErr_Clear();
    }
  } else {
    PyErr_Clear();
  }
  if (nb::isinstance<nb::str>(v) || nb::isinstance<nb::bytes>(v) ||
      nb::isinstance<nb::bytearray>(v)) {
    throw std::invalid_argument("windows_ms endpoints must be numeric");
  }
  double out = 0.0;
  if (nb::try_cast<double>(v, out)) {
    return out;
  }
  PyObject *flt = PyNumber_Float(v.ptr());
  if (flt == nullptr) {
    PyErr_Clear();
    throw std::invalid_argument("windows_ms endpoints must be numeric");
  }
  nb::object flt_obj = nb::steal<nb::object>(flt);
  return nb::cast<double>(flt_obj);
}

inline bool py_to_bool_safe(nb::handle h, const char *ctx) {
  bool v = false;
  if (nb::try_cast<bool>(h, v)) return v;
  if (nb::isinstance<nb::str>(h) || nb::isinstance<nb::bytes>(h) ||
      nb::isinstance<nb::bytearray>(h) || nb::ndarray_check(h)) {
    throw std::invalid_argument(std::string(ctx) + ": expected bool");
  }
  const int rc = PyObject_IsTrue(h.ptr());
  if (rc < 0) {
    PyErr_Clear();
    throw std::invalid_argument(std::string(ctx) + ": expected bool");
  }
  return rc != 0;
}

inline int64_t py_to_i64_scalar(nb::handle h, const char *ctx) {
  if (nb::isinstance<nb::bool_>(h)) {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected integer, not bool");
  }
  int64_t iv = 0;
  if (nb::try_cast<int64_t>(h, iv)) return iv;
  if (PyIndex_Check(h.ptr())) {
    PyObject *idx_raw = PyNumber_Index(h.ptr());
    if (idx_raw != nullptr) {
      nb::object idx_obj = nb::steal<nb::object>(idx_raw);
      if (nb::try_cast<int64_t>(idx_obj, iv)) return iv;
      throw std::out_of_range(std::string(ctx) +
                              ": integer out of int64 range");
    }
    PyErr_Clear();
  }
  throw std::invalid_argument(std::string(ctx) + ": expected integer");
}

inline double py_to_f64_scalar(nb::handle h, const char *ctx) {
  if (nb::isinstance<nb::bool_>(h) || nb::isinstance<nb::str>(h) ||
      nb::isinstance<nb::bytes>(h) || nb::isinstance<nb::bytearray>(h)) {
    throw std::invalid_argument(std::string(ctx) + ": expected numeric value");
  }
  if (nb::ndarray_check(h)) {
    nb::ndarray<> arr;
    if (!nb::try_cast(h, arr) || arr.ndim() != 0) {
      throw std::invalid_argument(std::string(ctx) +
                                  ": expected scalar numeric value");
    }
  }
  if (PyObject *raw_dt = PyObject_GetAttrString(h.ptr(), "dtype")) {
    nb::object dt = nb::steal<nb::object>(raw_dt);
    if (PyObject *raw_kind = PyObject_GetAttrString(dt.ptr(), "kind")) {
      nb::object kind_obj = nb::steal<nb::object>(raw_kind);
      std::string kind;
      if (nb::try_cast<std::string>(kind_obj, kind) && kind == "b") {
        throw std::invalid_argument(std::string(ctx) +
                                    ": expected numeric value, not bool");
      }
    } else {
      PyErr_Clear();
    }
  } else {
    PyErr_Clear();
  }
  double val = 0.0;
  if (nb::try_cast<double>(h, val)) return val;
  PyObject *flt = PyNumber_Float(h.ptr());
  if (flt != nullptr) {
    nb::object flt_obj = nb::steal<nb::object>(flt);
    return nb::cast<double>(flt_obj);
  }
  PyErr_Clear();
  throw std::invalid_argument(std::string(ctx) + ": expected numeric value");
}

inline std::vector<size_t> to_size_vec(nb::handle h) {
  if (h.is_none()) return {};
  auto u = to_u64_vec(h);
  std::vector<size_t> out;
  out.reserve(u.size());
  for (uint64_t v : u) {
    out.push_back(checked_int_cast<size_t>(v));
  }
  return out;
}

template <typename Cls, typename T, typename NbCls>
inline void def_opt_rw(NbCls &cls, const char *name,
                       std::optional<T> Cls::*member) {
  cls.def_prop_rw(
      name,
      [member](const Cls &obj) -> std::optional<T> { return obj.*member; },
      [member, name](Cls &obj, nb::handle v) {
        if (v.is_none()) {
          obj.*member = std::nullopt;
          return;
        }
        if constexpr (std::is_same_v<T, bool>) {
          obj.*member = py_to_bool_safe(v, name);
        } else if constexpr (std::is_integral_v<T>) {
          obj.*member = checked_int_cast<T>(py_to_i64_scalar(v, name));
        } else if constexpr (std::is_floating_point_v<T>) {
          obj.*member = static_cast<T>(py_to_f64_scalar(v, name));
        } else {
          obj.*member = nb::cast<T>(v);
        }
      });
}

struct ContigFpView {
  nb::object owner;
  nb::ndarray<nb::numpy, const float, nb::c_contig, nb::device::cpu> arr32;
  nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu> arr64;
  const float *f32 = nullptr;
  const double *f64 = nullptr;
  bool is_f32 = false;
  std::vector<size_t> shape;
  size_t total_elems = 0u;
};

inline ContigFpView extract_contig_fp_view(nb::handle h, const char *ctx) {
  if (h.is_none() || nb::isinstance<nb::bool_>(h) ||
      nb::isinstance<nb::str>(h) || nb::isinstance<nb::bytes>(h) ||
      nb::isinstance<nb::bytearray>(h)) {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected numeric array or sequence");
  }
  ContigFpView out;
  {
    nb::ndarray<nb::numpy, const float, nb::c_contig, nb::device::cpu> arr32;
    if (nb::try_cast(h, arr32, /*convert=*/false)) {
      out.owner = nb::borrow<nb::object>(h);
      out.arr32 = std::move(arr32);
      out.f32 = out.arr32.data();
      out.is_f32 = true;
      out.shape.resize(out.arr32.ndim());
      for (size_t d = 0u; d < out.arr32.ndim(); ++d) {
        out.shape[d] = out.arr32.shape(d);
      }
      out.total_elems = out.arr32.size();
      return out;
    }
  }
  {
    nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu> arr64;
    if (nb::try_cast(h, arr64, /*convert=*/false)) {
      out.owner = nb::borrow<nb::object>(h);
      out.arr64 = std::move(arr64);
      out.f64 = out.arr64.data();
      out.is_f32 = false;
      out.shape.resize(out.arr64.ndim());
      for (size_t d = 0u; d < out.arr64.ndim(); ++d) {
        out.shape[d] = out.arr64.shape(d);
      }
      out.total_elems = out.arr64.size();
      return out;
    }
  }
  auto np = nb::module_::import_("numpy");
  nb::object raw = np.attr("asarray")(h);
  nb::object dt_obj = raw.attr("dtype");
  const std::string kind = nb::cast<std::string>(dt_obj.attr("kind"));
  if (kind != "i" && kind != "u" && kind != "f") {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected real numeric array or sequence");
  }
  const bool preserve_f32 =
      (kind == "f" && nb::cast<size_t>(dt_obj.attr("itemsize")) == 4u);
  if (preserve_f32) {
    nb::object c_arr = np.attr("asarray")(
        raw, nb::arg("dtype") = "float32", nb::arg("order") = "C");
    nb::ndarray<nb::numpy, const float, nb::c_contig, nb::device::cpu> arr32;
    if (!nb::try_cast(c_arr, arr32, /*convert=*/false)) {
      throw std::invalid_argument(std::string(ctx) +
                                  ": expected CPU numeric array or sequence");
    }
    out.owner = std::move(c_arr);
    out.arr32 = std::move(arr32);
    out.f32 = out.arr32.data();
    out.is_f32 = true;
    out.shape.resize(out.arr32.ndim());
    for (size_t d = 0u; d < out.arr32.ndim(); ++d) {
      out.shape[d] = out.arr32.shape(d);
    }
    out.total_elems = out.arr32.size();
    return out;
  }
  nb::object c_arr = np.attr("asarray")(
      raw, nb::arg("dtype") = "float64", nb::arg("order") = "C");
  nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu> arr64;
  if (!nb::try_cast(c_arr, arr64, /*convert=*/false)) {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected CPU numeric array or sequence");
  }
  out.owner = std::move(c_arr);
  out.arr64 = std::move(arr64);
  out.f64 = out.arr64.data();
  out.is_f32 = false;
  out.shape.resize(out.arr64.ndim());
  for (size_t d = 0u; d < out.arr64.ndim(); ++d) {
    out.shape[d] = out.arr64.shape(d);
  }
  out.total_elems = out.arr64.size();
  return out;
}

struct ContigF64View {
  nb::object owner;
  nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu> arr64;
  const double *ptr = nullptr;
  std::vector<size_t> shape;
  size_t total_elems = 0u;
};

inline ContigF64View extract_contig_f64_view(nb::handle h, const char *ctx) {
  ContigF64View out;
  if (h.is_none()) return out;
  if (nb::isinstance<nb::bool_>(h) || nb::isinstance<nb::str>(h) ||
      nb::isinstance<nb::bytes>(h) || nb::isinstance<nb::bytearray>(h)) {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected float64 array or sequence");
  }
  {
    nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu> arr64;
    if (nb::try_cast(h, arr64, /*convert=*/false)) {
      out.owner = nb::borrow<nb::object>(h);
      out.arr64 = std::move(arr64);
      out.ptr = out.arr64.data();
      out.shape.resize(out.arr64.ndim());
      for (size_t d = 0u; d < out.arr64.ndim(); ++d) {
        out.shape[d] = out.arr64.shape(d);
      }
      out.total_elems = out.arr64.size();
      return out;
    }
  }
  auto np = nb::module_::import_("numpy");
  nb::object raw = np.attr("asarray")(h);
  const std::string kind =
      nb::cast<std::string>(raw.attr("dtype").attr("kind"));
  if (kind != "i" && kind != "u" && kind != "f") {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected real numeric array or sequence");
  }
  nb::object c_arr = np.attr("asarray")(
      raw, nb::arg("dtype") = "float64", nb::arg("order") = "C");
  nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu> arr64;
  if (!nb::try_cast(c_arr, arr64, /*convert=*/false)) {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected CPU float64 array or sequence");
  }
  out.owner = std::move(c_arr);
  out.arr64 = std::move(arr64);
  out.ptr = out.arr64.data();
  out.shape.resize(out.arr64.ndim());
  for (size_t d = 0u; d < out.arr64.ndim(); ++d) {
    out.shape[d] = out.arr64.shape(d);
  }
  out.total_elems = out.arr64.size();
  return out;
}

template <typename SpatialReductionT>
inline SpatialReductionT parse_spatial_reduction(nb::handle h) {
  if (h.is_none()) return SpatialReductionT::None;
  SpatialReductionT sr{};
  if (nb::try_cast(h, sr)) return sr;
  if (nb::isinstance<nb::str>(h)) {
    std::string s = nb::cast<std::string>(h);
    size_t start = 0u;
    while (start < s.size() &&
           std::isspace(static_cast<unsigned char>(s[start]))) {
      ++start;
    }
    size_t end = s.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(s[end - 1u]))) {
      --end;
    }
    s = s.substr(start, end - start);
    for (char &ch : s) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (s.empty() || s == "none" || s == "0" ||
        s == "spatialreduction.none") {
      return SpatialReductionT::None;
    }
    if (s == "mean" || s == "region_mean" || s == "regionmean" || s == "1" ||
        s == "spatialreduction.mean") {
      return SpatialReductionT::Mean;
    }
    if (s == "mean_std" || s == "region_mean_std" || s == "regionmeanstd" ||
        s == "2" || s == "spatialreduction.meanstd") {
      return SpatialReductionT::MeanStd;
    }
    if (s == "roi_subset" || s == "roisubset" || s == "3" ||
        s == "spatialreduction.roisubset") {
      return SpatialReductionT::RoiSubset;
    }
  }
  throw std::invalid_argument(
      "spatial_reduction must be None, 'mean', 'mean_std', 'roi_subset', or "
      "SpatialReduction enum");
}

}  // namespace nb_detail

}  // namespace tvb::ir

namespace tvb::cde {
void bind_ml_submodule(nanobind::module_ &m);
void bind_cde_submodule(nanobind::module_ &m);
void bind_infer_submodule(nanobind::module_ &m);
}  // namespace tvb::cde

namespace tvb::gdist {
void bind_gdist_module(nanobind::module_ &m);
}  // namespace tvb::gdist
