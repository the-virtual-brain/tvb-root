// Nanobind bindings for the TVB C++ `_cpp` extension module
// and its typed C++ IR submodule (`_cpp.ir`, Layers 0-3).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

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

#include "../tvb_abi.hpp"
#include "../tvb_balloon_windkessel.hpp"
#include "../tvb_features.hpp"
#include "../tvb_isa_probe.hpp"
#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_dual.hpp"
#include "tvb_enums.hpp"
#include "tvb_equations.hpp"
#include "tvb_feature_registry.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_isa_dispatch.hpp"
#include "tvb_model_ad.hpp"
#include "tvb_model_registry.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_runner.hpp"
#include "tvb_dl_metal_msl.hpp"
#include "tvb_dl_vk_spv.hpp"
#include "tvb_sweep.hpp"
#include "tvb_adjoint.hpp"
#include "tvb_features_ad.hpp"
#include "tvb_optim.hpp"
#include "tvb_stan_model.hpp"
#include "tvb_stan_pathfinder.hpp"
#include "tvb_stan_laplace.hpp"
#include "tvb_stan_nuts.hpp"
#include "tvb_fit_posterior.hpp"
#include "nb_bifurcation.hpp"

namespace nb = nanobind;

namespace tvb {

namespace {

inline size_t checked_mul_size(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": array size overflow");
  }
  return a * b;
}

template <typename T>
nb::ndarray<nb::numpy, T> make_owned_array(const std::vector<size_t> &shape) {
  size_t n = 1u;
  for (size_t s : shape) {
    n = checked_mul_size(n, s, "make_owned_array");
  }
  (void)checked_mul_size(n, sizeof(T), "make_owned_array");
  T *buf = new T[std::max<size_t>(1u, n)]();
  nb::capsule owner(buf,
                    [](void *p) noexcept { delete[] static_cast<T *>(p); });
  return nb::ndarray<nb::numpy, T>(buf, shape.size(), shape.data(), owner);
}

}  // namespace

}  // namespace tvb

namespace tvb::ir {

namespace {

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
void copy_int_ndarray_c_order(const nb::ndarray<nb::numpy, const SrcT> &arr,
                              std::vector<DstT> &out) {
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
void copy_ndarray_c_order(const nb::ndarray<nb::numpy, const SrcT> &arr,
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

bool is_non_string_sequence(nb::handle h) {
  return nb::isinstance<nb::sequence>(h) && !nb::isinstance<nb::str>(h) &&
         !nb::isinstance<nb::bytes>(h) && !nb::isinstance<nb::bytearray>(h);
}

template <typename DstT>
std::vector<DstT> to_integer_vec(nb::handle h);

template <typename DstT>
void flatten_sequence_into(nb::handle h, std::vector<DstT> &out,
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
bool try_copy_fp_ndarray(nb::handle h, std::vector<DstT> &out,
                         std::vector<size_t> *shape_out) {
  nb::ndarray<nb::numpy, const SrcT> arr;
  if (!nb::try_cast(h, arr)) return false;
  copy_ndarray_c_order<SrcT, DstT>(arr, out, shape_out);
  return true;
}

template <typename DstT>
std::vector<DstT> to_fp_vec(nb::handle h,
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

std::vector<float> to_float_vec(nb::handle h,
                                std::vector<size_t> *shape_out = nullptr) {
  return to_fp_vec<float>(h, shape_out);
}

std::vector<double> to_double_vec(nb::handle h,
                                  std::vector<size_t> *shape_out = nullptr) {
  return to_fp_vec<double>(h, shape_out);
}

template <typename SrcT, typename DstT>
bool try_copy_int_ndarray(nb::handle h, std::vector<DstT> &out) {
  nb::ndarray<nb::numpy, const SrcT> arr;
  if (!nb::try_cast(h, arr, /*convert=*/false)) return false;
  copy_int_ndarray_c_order<SrcT, DstT>(arr, out);
  return true;
}

template <typename DstT>
std::vector<DstT> to_integer_vec(nb::handle h) {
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

std::vector<int> to_int_vec(nb::handle h) { return to_integer_vec<int>(h); }

std::vector<int32_t> to_i32_vec(nb::handle h) {
  return to_integer_vec<int32_t>(h);
}

std::vector<uint8_t> to_u8_vec(nb::handle h) {
  return to_integer_vec<uint8_t>(h);
}

std::vector<uint32_t> to_u32_vec(nb::handle h) {
  return to_integer_vec<uint32_t>(h);
}

std::vector<uint64_t> to_u64_vec(nb::handle h) {
  return to_integer_vec<uint64_t>(h);
}

template <typename T>
std::vector<T> to_obj_vec(nb::handle h) {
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

std::vector<std::string> to_str_vec(nb::handle h) {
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

std::vector<std::vector<float>> to_float_vec_list(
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

nb::list drain_to_py(std::vector<DrainOutput> &&outs) {
  nb::list res;
  for (const DrainOutput &d : outs) {
    auto t_arr = make_owned_array<double>({static_cast<size_t>(d.n_emit)});
    if (!d.times.empty()) {
      std::memcpy(t_arr.data(), d.times.data(),
                  d.times.size() * sizeof(double));
    }
    auto d_arr = make_owned_array<float>(
        {static_cast<size_t>(d.n_emit), static_cast<size_t>(d.n_voi),
         static_cast<size_t>(d.n_space), static_cast<size_t>(d.n_modes)});
    if (!d.data.empty()) {
      std::memcpy(d_arr.data(), d.data.data(), d.data.size() * sizeof(float));
    }
    res.append(nb::make_tuple(t_arr, d_arr));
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

bool py_to_bool_safe(nb::handle h, const char *ctx) {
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

int64_t py_to_i64_scalar(nb::handle h, const char *ctx) {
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

double py_to_f64_scalar(nb::handle h, const char *ctx) {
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

std::vector<size_t> to_size_vec(nb::handle h) {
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
void def_opt_rw(NbCls &cls, const char *name, std::optional<T> Cls::*member) {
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

ContigFpView extract_contig_fp_view(nb::handle h, const char *ctx) {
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

ContigF64View extract_contig_f64_view(nb::handle h, const char *ctx) {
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

}  // namespace

void bind_ir_module(nb::module_ &parent) {
  auto m = parent.def_submodule("ir", "Typed C++ IR (Layers 0-3) for TVB C++ v2");
  m.attr("IR_VERSION") = kIrVersion;
  m.def("cpp_executor_supported", &tvb::cpp_executor_supported);

  // -------------------------------------------------------------------------
  // Layer 0: Enums & Model Registry
  // -------------------------------------------------------------------------

  nb::enum_<SpaceKind>(m, "SpaceKind")
      .value("Node", SpaceKind::Node)
      .value("RoiPooled", SpaceKind::RoiPooled);

  nb::enum_<LocalSourceKind>(m, "LocalSourceKind")
      .value("StateVar", LocalSourceKind::StateVar)
      .value("StateDiff", LocalSourceKind::StateDiff)
      .value("LarterBreakspearQV", LocalSourceKind::LarterBreakspearQV);

  nb::enum_<ScientificProfile>(m, "ScientificProfile")
      .value("ClassicCompat", ScientificProfile::ClassicCompat)
      .value("MosaicLegacy", ScientificProfile::MosaicLegacy)
      .value("UnifiedV2", ScientificProfile::UnifiedV2);

  nb::enum_<IntegratorKind>(m, "IntegratorKind")
      .value("Euler", IntegratorKind::Euler)
      .value("EulerStochastic", IntegratorKind::EulerStochastic)
      .value("Heun", IntegratorKind::Heun)
      .value("HeunStochastic", IntegratorKind::HeunStochastic)
      .value("RK4", IntegratorKind::RK4)
      .value("Identity", IntegratorKind::Identity)
      .value("IdentityStochastic", IntegratorKind::IdentityStochastic);

  nb::enum_<CouplingStageMode>(m, "CouplingStageMode")
      .value("OncePerStep", CouplingStageMode::OncePerStep)
      .value("PerStage", CouplingStageMode::PerStage);

  nb::enum_<CouplingKind>(m, "CouplingKind")
      .value("None", CouplingKind::None)
      .value("Linear", CouplingKind::Linear)
      .value("Scaling", CouplingKind::Scaling)
      .value("Sigmoidal", CouplingKind::Sigmoidal)
      .value("Difference", CouplingKind::Difference)
      .value("Kuramoto", CouplingKind::Kuramoto)
      .value("HyperbolicTangent", CouplingKind::HyperbolicTangent)
      .value("SigmoidalJansenRit", CouplingKind::SigmoidalJansenRit)
      .value("PreSigmoidal", CouplingKind::PreSigmoidal)
      .value("SigmoidalJansenRitLegacy", CouplingKind::SigmoidalJansenRitLegacy)
      .value("PreSigmoidalMosaicDynamic",
             CouplingKind::PreSigmoidalMosaicDynamic)
      .value("PreSigmoidalClassicDynamic",
             CouplingKind::PreSigmoidalClassicDynamic);

  nb::enum_<StimTarget>(m, "StimTarget")
      .value("CouplingSlot", StimTarget::CouplingSlot)
      .value("StateDerivative", StimTarget::StateDerivative);

  nb::enum_<ModeReduction>(m, "ModeReduction")
      .value("Sum", ModeReduction::Sum)
      .value("Preserve", ModeReduction::Preserve);

  nb::enum_<SampleMode>(m, "SampleMode")
      .value("Point", SampleMode::Point)
      .value("WindowAverage", SampleMode::WindowAverage)
      .value("ClassicZeroInitWindow", SampleMode::ClassicZeroInitWindow);

  nb::enum_<RngKind>(m, "RngKind")
      .value("Disabled", RngKind::None)
      .value("NumPyMT19937", RngKind::NumPyMT19937)
      .value("Philox4x32", RngKind::Philox4x32);

  nb::enum_<NoiseKind>(m, "NoiseKind")
      .value("Disabled", NoiseKind::None)
      .value("Additive", NoiseKind::Additive)
      .value("Multiplicative", NoiseKind::Multiplicative);

  nb::enum_<EquationKind>(m, "EquationKind")
      .value("Linear", EquationKind::Linear)
      .value("RescaleInterval", EquationKind::RescaleInterval)
      .value("Absolute", EquationKind::Absolute)
      .value("Identity", EquationKind::Identity)
      .value("Logarithm", EquationKind::Logarithm)
      .value("Gaussian", EquationKind::Gaussian)
      .value("DoubleGaussian", EquationKind::DoubleGaussian)
      .value("Sigmoid", EquationKind::Sigmoid)
      .value("GeneralizedSigmoid", EquationKind::GeneralizedSigmoid)
      .value("Sinusoid", EquationKind::Sinusoid)
      .value("Cosine", EquationKind::Cosine)
      .value("Alpha", EquationKind::Alpha)
      .value("PulseTrain", EquationKind::PulseTrain)
      .value("Gamma", EquationKind::Gamma)
      .value("DoubleExponential", EquationKind::DoubleExponential)
      .value("FirstOrderVolterra", EquationKind::FirstOrderVolterra)
      .value("MixtureOfGammas", EquationKind::MixtureOfGammas);

  nb::enum_<MonitorKind>(m, "MonitorKind")
      .value("Raw", MonitorKind::Raw)
      .value("SubSample", MonitorKind::SubSample)
      .value("TemporalAverage", MonitorKind::TemporalAverage)
      .value("GlobalAverage", MonitorKind::GlobalAverage)
      .value("SpatialAverage", MonitorKind::SpatialAverage)
      .value("AfferentCoupling", MonitorKind::AfferentCoupling)
      .value("AfferentCouplingTemporalAverage",
             MonitorKind::AfferentCouplingTemporalAverage)
      .value("Projection", MonitorKind::Projection)
      .value("EEG", MonitorKind::EEG)
      .value("MEG", MonitorKind::MEG)
      .value("iEEG", MonitorKind::iEEG)
      .value("Bold", MonitorKind::Bold)
      .value("BoldRegionROI", MonitorKind::BoldRegionROI)
      .value("BalloonWindkessel", MonitorKind::BalloonWindkessel);

  nb::enum_<MonitorScope>(m, "MonitorScope")
      .value("Local", MonitorScope::Local)
      .value("Global", MonitorScope::Global);

  nb::enum_<VoiOp>(m, "VoiOp")
      .value("Select", VoiOp::Select)
      .value("Sum", VoiOp::Sum)
      .value("Diff", VoiOp::Diff);

  nb::enum_<DelayInterp>(m, "DelayInterp")
      .value("Nearest", DelayInterp::Nearest)
      .value("Linear", DelayInterp::Linear)
      .value("CubicHermite", DelayInterp::CubicHermite);

  nb::enum_<NeuralOdeActivation>(m, "NeuralOdeActivation")
      .value("Tanh", NeuralOdeActivation::Tanh)
      .value("SiLU", NeuralOdeActivation::SiLU)
      .value("LeakyReLU", NeuralOdeActivation::LeakyReLU)
      .value("Softplus", NeuralOdeActivation::Softplus)
      .value("ELU", NeuralOdeActivation::ELU);

  nb::class_<ModelInfo>(m, "ModelInfo")
      .def_ro("id", &ModelInfo::id)
      .def_ro("name", &ModelInfo::name)
      .def_ro("n_svar", &ModelInfo::n_svar)
      .def_ro("n_cvar", &ModelInfo::n_cvar)
      .def_ro("n_parm", &ModelInfo::n_parm)
      .def_ro("n_modes", &ModelInfo::n_modes)
      .def_ro("derived_size", &ModelInfo::derived_size)
      .def_ro("n_lc_channels", &ModelInfo::n_lc_channels)
      .def_ro("is_handwritten", &ModelInfo::is_handwritten)
      .def_ro("svar_names", &ModelInfo::svar_names)
      .def_ro("parm_names", &ModelInfo::parm_names)
      .def_ro("signature", &ModelInfo::signature)
      .def_ro("kernel_def_fingerprint", &ModelInfo::kernel_def_fingerprint);

  m.def("list_models", []() { return ModelRegistry::instance().list_models(); });
  m.def(
      "find_model_by_name",
      [](const std::string &name) -> std::optional<ModelInfo> {
        const ModelInfo *mi = ModelRegistry::instance().find_by_name(name);
        if (mi == nullptr) return std::nullopt;
        return *mi;
      },
      nb::arg("name"));
  m.def(
      "find_model_by_id",
      [](int model_id) -> std::optional<ModelInfo> {
        const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
        if (mi == nullptr) return std::nullopt;
        return *mi;
      },
      nb::arg("model_id"));
  m.def(
      "eval_model_dfun",
      [](int model_id,
         nb::ndarray<const float, nb::c_contig, nb::device::cpu> x,
         nb::ndarray<const float, nb::c_contig, nb::device::cpu> c,
         nb::ndarray<const float, nb::c_contig, nb::device::cpu> params,
         std::optional<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>
             derived,
         std::optional<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>
             lc) {
        const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
        if (mi == nullptr) {
          throw std::invalid_argument(
              "eval_model_dfun: unknown model_id " + std::to_string(model_id));
        }
        if (x.ndim() != 3 || x.shape(0) != static_cast<size_t>(mi->n_svar) ||
            x.shape(2) < 1) {
          throw std::invalid_argument(
              "eval_model_dfun: x must have shape (n_svar, n_node, n_modes>=1)");
        }
        const size_t n_svar_s = x.shape(0);
        const size_t n_node_s = x.shape(1);
        const size_t n_modes_s = x.shape(2);
        if (n_node_s > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            n_modes_s > static_cast<size_t>(std::numeric_limits<int>::max())) {
          throw std::overflow_error("eval_model_dfun: dimension overflow");
        }
        const int n_node = static_cast<int>(n_node_s);
        const int n_modes = static_cast<int>(n_modes_s);
        if (c.ndim() != 3 || c.shape(0) != static_cast<size_t>(mi->n_cvar) ||
            c.shape(1) != n_node_s || c.shape(2) != n_modes_s) {
          throw std::invalid_argument(
              "eval_model_dfun: c must have shape (n_cvar, n_node, n_modes)");
        }
        if (params.ndim() != 2 || params.shape(0) != n_node_s ||
            params.shape(1) != static_cast<size_t>(mi->n_parm)) {
          throw std::invalid_argument(
              "eval_model_dfun: params must have shape (n_node, n_parm)");
        }

        size_t expected_derived =
            static_cast<size_t>(std::max(0, mi->derived_size));
        const bool is_rs_fhn = (mi->name == "ReducedSetFitzHughNagumo");
        const bool is_rs_hr = (mi->name == "ReducedSetHindmarshRose");
        if (is_rs_fhn || is_rs_hr) {
          const size_t nm2 = tvb::checked_mul_size(n_modes_s, n_modes_s,
                                                   "eval_model_dfun: n_modes");
          const size_t vec_part = tvb::checked_mul_size(
              is_rs_fhn ? size_t{6} : size_t{12}, n_modes_s,
              "eval_model_dfun: derived vec");
          const size_t mat_part =
              tvb::checked_mul_size(size_t{3}, nm2, "eval_model_dfun: derived");
          if (vec_part > std::numeric_limits<size_t>::max() - mat_part) {
            throw std::overflow_error("eval_model_dfun: derived overflow");
          }
          expected_derived = vec_part + mat_part;
        }
        const float *derived_ptr = nullptr;
        if (derived.has_value()) {
          if (derived->ndim() != 1) {
            throw std::invalid_argument(
                "eval_model_dfun: derived must be 1D float32 array");
          }
          if (expected_derived == 0) {
            if (derived->size() != 0) {
              throw std::invalid_argument(
                  "eval_model_dfun: derived must be empty when derived_size=0");
            }
          } else if (derived->size() != expected_derived) {
            throw std::invalid_argument(
                "eval_model_dfun: derived length mismatch");
          }
          derived_ptr = derived->size() > 0 ? derived->data() : nullptr;
        } else if (expected_derived > 0 && !((is_rs_fhn || is_rs_hr) && n_modes == 3)) {
          throw std::invalid_argument(
              "eval_model_dfun: derived array required for this model / n_modes");
        }

        const float *lc_ptr = nullptr;
        int n_lc = 0;
        if (lc.has_value()) {
          if (lc->ndim() != 3 || lc->shape(1) != n_node_s ||
              lc->shape(2) != n_modes_s) {
            throw std::invalid_argument(
                "eval_model_dfun: lc must have shape (n_lc, n_node, n_modes)");
          }
          if (mi->n_lc_channels > 0 &&
              lc->shape(0) < static_cast<size_t>(mi->n_lc_channels)) {
            throw std::invalid_argument(
                "eval_model_dfun: lc channel count is smaller than model n_lc_channels");
          }
          if (lc->shape(0) > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("eval_model_dfun: lc channel overflow");
          }
          n_lc = static_cast<int>(lc->shape(0));
          lc_ptr = (n_lc > 0 && n_node > 0) ? lc->data() : nullptr;
        }

        const size_t total = tvb::checked_mul_size(
            n_svar_s,
            tvb::checked_mul_size(n_node_s, n_modes_s, "eval_model_dfun"),
            "eval_model_dfun");
        float *dx = new float[total > 0 ? total : 1]();
        nb::capsule owner(
            dx, [](void *p) noexcept { delete[] static_cast<float *>(p); });
        if (n_node > 0) {
          const tvb::IsaKind isa = tvb::resolve_executor_isa();
          const int ok = tvb::dispatch_dfun_isa_with_isa<1>(
              isa, model_id, n_node, n_modes, mi->n_parm, mi->n_svar,
              mi->n_cvar, x.data(), c.data(), params.data(), derived_ptr,
              lc_ptr, n_lc, dx);
          if (ok == 0) {
            throw std::runtime_error(
                "eval_model_dfun: dispatch failed for model '" + mi->name +
                "'");
          }
        }
        return nb::ndarray<nb::numpy, float, nb::shape<-1, -1, -1>>(
            dx, {n_svar_s, n_node_s, n_modes_s}, owner);
      },
      nb::arg("model_id"), nb::arg("x"), nb::arg("c"), nb::arg("params"),
      nb::arg("derived") = nb::none(), nb::arg("lc") = nb::none());

  // -------------------------------------------------------------------------
  // Layer 1: Declarative IR Specs
  // -------------------------------------------------------------------------

  nb::class_<EquationInfo>(m, "EquationInfo")
      .def_ro("kind", &EquationInfo::kind)
      .def_ro("name", &EquationInfo::name)
      .def_ro("param_names", &EquationInfo::param_names)
      .def_ro("param_defaults", &EquationInfo::param_defaults);

  m.def("list_equations", []() { return list_equations(); });

  nb::class_<EquationSpec>(m, "EquationSpec")
      .def(
          "__init__",
          [](EquationSpec *self, EquationKind kind, nb::object params) {
            EquationSpec tmp;
            tmp.kind = kind;
            if (!params.is_none()) {
              std::vector<double> p = to_double_vec(params);
              if (p.size() > 8u) {
                throw std::invalid_argument(
                    "EquationSpec: params length must be <= 8");
              }
              tmp.params.fill(0.0);
              for (size_t i = 0; i < p.size(); ++i) tmp.params[i] = p[i];
            }
            new (self) EquationSpec(std::move(tmp));
          },
          nb::arg("kind") = EquationKind::Linear,
          nb::arg("params") = nb::none())
      .def_rw("kind", &EquationSpec::kind)
      .def_prop_rw(
          "params",
          [](const EquationSpec &eq) -> nb::object {
            auto arr = make_owned_array<double>({8u});
            std::memcpy(arr.data(), eq.params.data(), 8u * sizeof(double));
            return nb::cast(arr, nb::rv_policy::move);
          },
          [](EquationSpec &eq, nb::handle v) {
            if (v.is_none()) {
              eq.params = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
              return;
            }
            std::vector<double> p = to_double_vec(v);
            if (p.size() > 8u) {
              throw std::invalid_argument(
                  "EquationSpec.params: length must be <= 8");
            }
            eq.params.fill(0.0);
            for (size_t i = 0; i < p.size(); ++i) eq.params[i] = p[i];
          });

  nb::class_<tvb::NumPyMT19937State>(m, "NumPyMT19937State")
      .def(
          "__init__",
          [](tvb::NumPyMT19937State *self, nb::object key, int pos,
             int has_gauss, double cached_gauss) {
            tvb::NumPyMT19937State tmp;
            if (!key.is_none()) {
              std::vector<uint32_t> kv = to_u32_vec(key);
              if (kv.size() != 624u) {
                throw std::invalid_argument(
                    "NumPyMT19937State: key must have length 624");
              }
              std::copy(kv.begin(), kv.end(), tmp.key.begin());
            }
            tmp.pos = pos;
            tmp.has_gauss = has_gauss;
            tmp.cached_gauss = cached_gauss;
            new (self) tvb::NumPyMT19937State(std::move(tmp));
          },
          nb::arg("key") = nb::none(), nb::arg("pos") = 624,
          nb::arg("has_gauss") = 0, nb::arg("cached_gauss") = 0.0)
      .def_prop_rw(
          "key",
          [](const tvb::NumPyMT19937State &st) -> nb::object {
            auto arr = make_owned_array<uint32_t>({624u});
            std::memcpy(arr.data(), st.key.data(), 624u * sizeof(uint32_t));
            return nb::cast(arr, nb::rv_policy::move);
          },
          [](tvb::NumPyMT19937State &st, nb::handle v) {
            std::vector<uint32_t> kv = to_u32_vec(v);
            if (kv.size() != 624u) {
              throw std::invalid_argument(
                  "NumPyMT19937State.key: must have length 624");
            }
            std::copy(kv.begin(), kv.end(), st.key.begin());
          })
      .def_rw("pos", &tvb::NumPyMT19937State::pos)
      .def_rw("has_gauss", &tvb::NumPyMT19937State::has_gauss)
      .def_rw("cached_gauss", &tvb::NumPyMT19937State::cached_gauss);

  nb::class_<NoiseSpec>(m, "NoiseSpec")
      .def(
          "__init__",
          [](NoiseSpec *self, NoiseKind kind, RngKind rng_kind, uint64_t seed,
             std::optional<bool> has_mt_state, nb::object mt_state,
             double ntau, nb::object nsig, nb::object mul_equation,
             nb::object init_eta) {
            NoiseSpec tmp;
            tmp.kind = kind;
            tmp.rng_kind = rng_kind;
            tmp.seed = seed;
            if (!mt_state.is_none()) {
              tmp.mt_state = nb::cast<tvb::NumPyMT19937State>(mt_state);
            }
            tmp.has_mt_state =
                has_mt_state.has_value() ? *has_mt_state : !mt_state.is_none();
            tmp.ntau = ntau;
            tmp.nsig = to_float_vec(nsig);
            if (!mul_equation.is_none()) {
              tmp.mul_equation = nb::cast<EquationSpec>(mul_equation);
            }
            tmp.init_eta = to_double_vec(init_eta);
            new (self) NoiseSpec(std::move(tmp));
          },
          nb::arg("kind") = NoiseKind::None,
          nb::arg("rng_kind") = RngKind::NumPyMT19937,
          nb::arg("seed") = uint64_t{42},
          nb::arg("has_mt_state") = nb::none(),
          nb::arg("mt_state") = nb::none(), nb::arg("ntau") = 0.0,
          nb::arg("nsig") = nb::none(), nb::arg("mul_equation") = nb::none(),
          nb::arg("init_eta") = nb::none())
      .def_rw("kind", &NoiseSpec::kind)
      .def_rw("rng_kind", &NoiseSpec::rng_kind)
      .def_rw("seed", &NoiseSpec::seed)
      .def_rw("has_mt_state", &NoiseSpec::has_mt_state)
      .def_rw("mt_state", &NoiseSpec::mt_state)
      .def_rw("ntau", &NoiseSpec::ntau)
      .def_prop_rw(
          "nsig", [](const NoiseSpec &ns) { return ns.nsig; },
          [](NoiseSpec &ns, nb::handle v) { ns.nsig = to_float_vec(v); })
      .def_rw("mul_equation", &NoiseSpec::mul_equation)
      .def_prop_rw(
          "init_eta", [](const NoiseSpec &ns) { return ns.init_eta; },
          [](NoiseSpec &ns, nb::handle v) { ns.init_eta = to_double_vec(v); });

  nb::class_<VoiTerm>(m, "VoiTerm")
      .def(
          "__init__",
          [](VoiTerm *self, VoiOp op, int a, int b) {
            new (self) VoiTerm{op, a, b};
          },
          nb::arg("op") = VoiOp::Select, nb::arg("a") = 0, nb::arg("b") = 0)
      .def_rw("op", &VoiTerm::op)
      .def_rw("a", &VoiTerm::a)
      .def_rw("b", &VoiTerm::b);

  nb::class_<ChannelSpec>(m, "ChannelSpec")
      .def(
          "__init__",
          [](ChannelSpec *self, nb::object src_cvars, int tgt_cvar,
             float target_scale, int tgt_state_cvar) {
            ChannelSpec tmp;
            tmp.src_cvars = to_int_vec(src_cvars);
            tmp.tgt_cvar = tgt_cvar;
            tmp.target_scale = target_scale;
            tmp.tgt_state_cvar = tgt_state_cvar;
            new (self) ChannelSpec(std::move(tmp));
          },
          nb::arg("src_cvars") = nb::none(), nb::arg("tgt_cvar") = 0,
          nb::arg("target_scale") = 1.0f, nb::arg("tgt_state_cvar") = -1)
      .def_prop_rw(
          "src_cvars", [](const ChannelSpec &c) { return c.src_cvars; },
          [](ChannelSpec &c, nb::handle v) { c.src_cvars = to_int_vec(v); })
      .def_rw("tgt_cvar", &ChannelSpec::tgt_cvar)
      .def_rw("target_scale", &ChannelSpec::target_scale)
      .def_rw("tgt_state_cvar", &ChannelSpec::tgt_state_cvar);

  nb::class_<StimSpec>(m, "StimSpec")
      .def(
          "__init__",
          [](StimSpec *self, StimTarget target, nb::object target_indices,
             nb::object spatial_weights, nb::object discrete_temporal,
             bool continuous_time, bool use_analytic_temporal,
             nb::object temporal_eq, double stim_dt, double stim_t0,
             uint64_t discrete_step_offset) {
            StimSpec tmp;
            tmp.target = target;
            tmp.target_indices = to_int_vec(target_indices);
            tmp.spatial_weights = to_float_vec(spatial_weights);
            tmp.discrete_temporal = to_float_vec(discrete_temporal);
            tmp.continuous_time = continuous_time;
            tmp.use_analytic_temporal = use_analytic_temporal;
            if (!temporal_eq.is_none()) {
              tmp.temporal_eq = nb::cast<EquationSpec>(temporal_eq);
            }
            tmp.stim_dt = stim_dt;
            tmp.stim_t0 = stim_t0;
            tmp.discrete_step_offset = discrete_step_offset;
            new (self) StimSpec(std::move(tmp));
          },
          nb::arg("target") = StimTarget::CouplingSlot,
          nb::arg("target_indices") = nb::none(),
          nb::arg("spatial_weights") = nb::none(),
          nb::arg("discrete_temporal") = nb::none(),
          nb::arg("continuous_time") = false,
          nb::arg("use_analytic_temporal") = false,
          nb::arg("temporal_eq") = nb::none(), nb::arg("stim_dt") = 0.0,
          nb::arg("stim_t0") = 0.0,
          nb::arg("discrete_step_offset") = uint64_t{0})
      .def_rw("target", &StimSpec::target)
      .def_prop_rw(
          "target_indices", [](const StimSpec &s) { return s.target_indices; },
          [](StimSpec &s, nb::handle v) { s.target_indices = to_int_vec(v); })
      .def_prop_rw(
          "spatial_weights",
          [](const StimSpec &s) { return s.spatial_weights; },
          [](StimSpec &s, nb::handle v) {
            s.spatial_weights = to_float_vec(v);
          })
      .def_prop_rw(
          "discrete_temporal",
          [](const StimSpec &s) { return s.discrete_temporal; },
          [](StimSpec &s, nb::handle v) {
            s.discrete_temporal = to_float_vec(v);
          })
      .def_rw("continuous_time", &StimSpec::continuous_time)
      .def_rw("use_analytic_temporal", &StimSpec::use_analytic_temporal)
      .def_rw("temporal_eq", &StimSpec::temporal_eq)
      .def_rw("stim_dt", &StimSpec::stim_dt)
      .def_rw("stim_t0", &StimSpec::stim_t0)
      .def_rw("discrete_step_offset", &StimSpec::discrete_step_offset);

  nb::class_<LocalSourceTerm>(m, "LocalSourceTerm")
      .def(
          "__init__",
          [](LocalSourceTerm *self, LocalSourceKind kind, int svar_a,
             int svar_b) {
            new (self) LocalSourceTerm{kind, svar_a, svar_b};
          },
          nb::arg("kind") = LocalSourceKind::StateVar, nb::arg("svar_a") = 0,
          nb::arg("svar_b") = -1)
      .def_rw("kind", &LocalSourceTerm::kind)
      .def_rw("svar_a", &LocalSourceTerm::svar_a)
      .def_rw("svar_b", &LocalSourceTerm::svar_b);

  nb::class_<LocalCouplingSpec>(m, "LocalCouplingSpec")
      .def(
          "__init__",
          [](LocalCouplingSpec *self, nb::object weights, nb::object indices,
             nb::object indptr, nb::object sources) {
            LocalCouplingSpec tmp;
            tmp.weights = to_float_vec(weights);
            tmp.indices = to_i32_vec(indices);
            tmp.indptr = to_i32_vec(indptr);
            tmp.sources = to_obj_vec<LocalSourceTerm>(sources);
            new (self) LocalCouplingSpec(std::move(tmp));
          },
          nb::arg("weights") = nb::none(), nb::arg("indices") = nb::none(),
          nb::arg("indptr") = nb::none(), nb::arg("sources") = nb::none())
      .def_prop_rw(
          "weights", [](const LocalCouplingSpec &lc) { return lc.weights; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.weights = to_float_vec(v);
          })
      .def_prop_rw(
          "indices", [](const LocalCouplingSpec &lc) { return lc.indices; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.indices = to_i32_vec(v);
          })
      .def_prop_rw(
          "indptr", [](const LocalCouplingSpec &lc) { return lc.indptr; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.indptr = to_i32_vec(v);
          })
      .def_prop_rw(
          "sources", [](const LocalCouplingSpec &lc) { return lc.sources; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.sources = to_obj_vec<LocalSourceTerm>(v);
          });

  nb::class_<SurfaceRegionMapSpec>(m, "SurfaceRegionMapSpec")
      .def(
          "__init__",
          [](SurfaceRegionMapSpec *self, int n_rois, int n_vertices,
             nb::object region_mapping) {
            SurfaceRegionMapSpec tmp;
            tmp.n_rois = n_rois;
            tmp.n_vertices = n_vertices;
            tmp.region_mapping = to_i32_vec(region_mapping);
            new (self) SurfaceRegionMapSpec(std::move(tmp));
          },
          nb::arg("n_rois") = 0, nb::arg("n_vertices") = 0,
          nb::arg("region_mapping") = nb::none())
      .def_rw("n_rois", &SurfaceRegionMapSpec::n_rois)
      .def_rw("n_vertices", &SurfaceRegionMapSpec::n_vertices)
      .def_prop_rw(
          "region_mapping",
          [](const SurfaceRegionMapSpec &sm) { return sm.region_mapping; },
          [](SurfaceRegionMapSpec &sm, nb::handle v) {
            sm.region_mapping = to_i32_vec(v);
          });

  nb::class_<CustomDfunHandle>(m, "CustomDfunHandle")
      .def_static("load", &CustomDfunHandle::load, nb::arg("lib_path"),
                  nb::arg("symbol_name"), nb::arg("model_name"),
                  nb::arg("model_id"), nb::arg("n_svar"), nb::arg("n_cvar"),
                  nb::arg("n_parm"), nb::arg("signature") = "")
      .def_prop_ro("model_name", &CustomDfunHandle::model_name)
      .def_prop_ro("model_id", &CustomDfunHandle::model_id)
      .def_prop_ro("n_svar", &CustomDfunHandle::n_svar)
      .def_prop_ro("n_cvar", &CustomDfunHandle::n_cvar)
      .def_prop_ro("n_parm", &CustomDfunHandle::n_parm)
      .def_prop_ro("signature", &CustomDfunHandle::signature)
      .def_prop_ro("fingerprint", &CustomDfunHandle::fingerprint);

  nb::class_<NeuralOdeSpec>(m, "NeuralOdeSpec")
      .def(
          "__init__",
          [](NeuralOdeSpec *self, int n_svar, int n_cvar, int n_lc, int n_parm,
             nb::object hidden_dims, NeuralOdeActivation activation,
             float leaky_slope, nb::object weights, nb::object parm_names,
             nb::object in_mean, nb::object in_inv_std, nb::object out_scale,
             nb::object out_bias) {
            NeuralOdeSpec tmp;
            tmp.n_svar = n_svar;
            tmp.n_cvar = n_cvar;
            tmp.n_lc = n_lc;
            tmp.n_parm = n_parm;
            tmp.hidden_dims = to_int_vec(hidden_dims);
            tmp.activation = activation;
            tmp.leaky_slope = leaky_slope;
            tmp.weights = to_float_vec(weights);
            if (!parm_names.is_none()) {
              for (nb::handle item : parm_names) {
                tmp.parm_names.push_back(nb::cast<std::string>(item));
              }
            }
            tmp.in_mean = to_float_vec(in_mean);
            tmp.in_inv_std = to_float_vec(in_inv_std);
            tmp.out_scale = to_float_vec(out_scale);
            tmp.out_bias = to_float_vec(out_bias);
            new (self) NeuralOdeSpec(std::move(tmp));
          },
          nb::arg("n_svar") = 0, nb::arg("n_cvar") = 0, nb::arg("n_lc") = 0,
          nb::arg("n_parm") = 0, nb::arg("hidden_dims") = nb::none(),
          nb::arg("activation") = NeuralOdeActivation::SiLU,
          nb::arg("leaky_slope") = 0.01f, nb::arg("weights") = nb::none(),
          nb::arg("parm_names") = nb::none(), nb::arg("in_mean") = nb::none(),
          nb::arg("in_inv_std") = nb::none(), nb::arg("out_scale") = nb::none(),
          nb::arg("out_bias") = nb::none())
      .def_rw("n_svar", &NeuralOdeSpec::n_svar)
      .def_rw("n_cvar", &NeuralOdeSpec::n_cvar)
      .def_rw("n_lc", &NeuralOdeSpec::n_lc)
      .def_rw("n_parm", &NeuralOdeSpec::n_parm)
      .def_prop_rw(
          "hidden_dims", [](const NeuralOdeSpec &s) { return s.hidden_dims; },
          [](NeuralOdeSpec &s, nb::handle v) { s.hidden_dims = to_int_vec(v); })
      .def_rw("activation", &NeuralOdeSpec::activation)
      .def_rw("leaky_slope", &NeuralOdeSpec::leaky_slope)
      .def_prop_rw(
          "weights", [](const NeuralOdeSpec &s) { return s.weights; },
          [](NeuralOdeSpec &s, nb::handle v) { s.weights = to_float_vec(v); })
      .def_rw("parm_names", &NeuralOdeSpec::parm_names)
      .def_prop_rw(
          "in_mean", [](const NeuralOdeSpec &s) { return s.in_mean; },
          [](NeuralOdeSpec &s, nb::handle v) { s.in_mean = to_float_vec(v); })
      .def_prop_rw(
          "in_inv_std", [](const NeuralOdeSpec &s) { return s.in_inv_std; },
          [](NeuralOdeSpec &s, nb::handle v) { s.in_inv_std = to_float_vec(v); })
      .def_prop_rw(
          "out_scale", [](const NeuralOdeSpec &s) { return s.out_scale; },
          [](NeuralOdeSpec &s, nb::handle v) { s.out_scale = to_float_vec(v); })
      .def_prop_rw(
          "out_bias", [](const NeuralOdeSpec &s) { return s.out_bias; },
          [](NeuralOdeSpec &s, nb::handle v) { s.out_bias = to_float_vec(v); });

  nb::class_<SubnetSpec>(m, "SubnetSpec")
      .def(
          "__init__",
          [](SubnetSpec *self, std::string name, std::string model_name,
             int model_id, int n_nodes, int n_modes, double dt,
             IntegratorKind integrator, nb::object params, nb::object sv_lo,
             nb::object sv_hi, nb::object clamp_idx, nb::object clamp_val,
             nb::object voi_specs, nb::object stimuli, nb::object node_indices,
             nb::object local_coupling, nb::object surface_map,
             nb::object derived_data, nb::object noise,
             nb::object state_variable_mask, int min_horizon,
             nb::object custom_kernel, nb::object neural_ode) {
            SubnetSpec tmp;
            tmp.name = std::move(name);
            tmp.model_name = std::move(model_name);
            tmp.model_id = model_id;
            tmp.n_nodes = n_nodes;
            tmp.n_modes = n_modes;
            tmp.dt = dt;
            tmp.integrator = integrator;
            tmp.params = to_float_vec(params);
            tmp.derived_data = to_float_vec(derived_data);
            tmp.sv_lo = to_float_vec(sv_lo);
            tmp.sv_hi = to_float_vec(sv_hi);
            tmp.clamp_idx = to_int_vec(clamp_idx);
            tmp.clamp_val = to_float_vec(clamp_val);
            tmp.voi_specs = to_obj_vec<VoiTerm>(voi_specs);
            tmp.stimuli = to_obj_vec<StimSpec>(stimuli);
            tmp.node_indices = to_i32_vec(node_indices);
            if (!local_coupling.is_none()) {
              tmp.local_coupling = nb::cast<LocalCouplingSpec>(local_coupling);
            }
            if (!surface_map.is_none()) {
              tmp.surface_map = nb::cast<SurfaceRegionMapSpec>(surface_map);
            }
            if (!noise.is_none()) {
              tmp.noise = nb::cast<NoiseSpec>(noise);
            }
            tmp.state_variable_mask = to_u8_vec(state_variable_mask);
            tmp.min_horizon = min_horizon;
            if (!custom_kernel.is_none()) {
              CustomDfunHandle h = nb::cast<CustomDfunHandle>(custom_kernel);
              if (!h.valid()) {
                throw std::invalid_argument(
                    "SubnetSpec: invalid CustomDfunHandle");
              }
              tmp.custom_kernel = std::move(h.desc);
            }
            if (!neural_ode.is_none()) {
              tmp.neural_ode = nb::cast<NeuralOdeSpec>(neural_ode);
            }
            new (self) SubnetSpec(std::move(tmp));
          },
          nb::arg("name") = "", nb::arg("model_name") = "",
          nb::arg("model_id") = -1, nb::arg("n_nodes") = 0,
          nb::arg("n_modes") = 1, nb::arg("dt") = 0.1,
          nb::arg("integrator") = IntegratorKind::Heun,
          nb::arg("params") = nb::none(), nb::arg("sv_lo") = nb::none(),
          nb::arg("sv_hi") = nb::none(), nb::arg("clamp_idx") = nb::none(),
          nb::arg("clamp_val") = nb::none(), nb::arg("voi_specs") = nb::none(),
          nb::arg("stimuli") = nb::none(), nb::arg("node_indices") = nb::none(),
          nb::arg("local_coupling") = nb::none(),
          nb::arg("surface_map") = nb::none(),
          nb::arg("derived_data") = nb::none(), nb::arg("noise") = nb::none(),
          nb::arg("state_variable_mask") = nb::none(),
          nb::arg("min_horizon") = 0, nb::arg("custom_kernel") = nb::none(),
          nb::arg("neural_ode") = nb::none())
      .def_rw("name", &SubnetSpec::name)
      .def_rw("model_name", &SubnetSpec::model_name)
      .def_rw("model_id", &SubnetSpec::model_id)
      .def_rw("n_nodes", &SubnetSpec::n_nodes)
      .def_rw("n_modes", &SubnetSpec::n_modes)
      .def_rw("dt", &SubnetSpec::dt)
      .def_rw("integrator", &SubnetSpec::integrator)
      .def_prop_rw(
          "params", [](const SubnetSpec &s) { return s.params; },
          [](SubnetSpec &s, nb::handle v) { s.params = to_float_vec(v); })
      .def_prop_rw(
          "derived_data", [](const SubnetSpec &s) { return s.derived_data; },
          [](SubnetSpec &s, nb::handle v) { s.derived_data = to_float_vec(v); })
      .def_prop_rw(
          "sv_lo", [](const SubnetSpec &s) { return s.sv_lo; },
          [](SubnetSpec &s, nb::handle v) { s.sv_lo = to_float_vec(v); })
      .def_prop_rw(
          "sv_hi", [](const SubnetSpec &s) { return s.sv_hi; },
          [](SubnetSpec &s, nb::handle v) { s.sv_hi = to_float_vec(v); })
      .def_prop_rw(
          "clamp_idx", [](const SubnetSpec &s) { return s.clamp_idx; },
          [](SubnetSpec &s, nb::handle v) { s.clamp_idx = to_int_vec(v); })
      .def_prop_rw(
          "clamp_val", [](const SubnetSpec &s) { return s.clamp_val; },
          [](SubnetSpec &s, nb::handle v) { s.clamp_val = to_float_vec(v); })
      .def_prop_rw(
          "voi_specs", [](const SubnetSpec &s) { return s.voi_specs; },
          [](SubnetSpec &s, nb::handle v) {
            s.voi_specs = to_obj_vec<VoiTerm>(v);
          })
      .def_prop_rw(
          "stimuli", [](const SubnetSpec &s) { return s.stimuli; },
          [](SubnetSpec &s, nb::handle v) {
            s.stimuli = to_obj_vec<StimSpec>(v);
          })
      .def_prop_rw(
          "node_indices", [](const SubnetSpec &s) { return s.node_indices; },
          [](SubnetSpec &s, nb::handle v) { s.node_indices = to_i32_vec(v); })
      .def_rw("local_coupling", &SubnetSpec::local_coupling)
      .def_rw("surface_map", &SubnetSpec::surface_map)
      .def_rw("noise", &SubnetSpec::noise)
      .def_prop_rw(
          "state_variable_mask",
          [](const SubnetSpec &s) { return s.state_variable_mask; },
          [](SubnetSpec &s, nb::handle v) {
            s.state_variable_mask = to_u8_vec(v);
          })
      .def_rw("min_horizon", &SubnetSpec::min_horizon)
      .def_prop_rw(
          "custom_kernel",
          [](const SubnetSpec &s) -> std::optional<CustomDfunHandle> {
            if (!s.custom_kernel) return std::nullopt;
            return CustomDfunHandle(s.custom_kernel);
          },
          [](SubnetSpec &s, nb::handle v) {
            if (v.is_none()) {
              s.custom_kernel.reset();
              return;
            }
            CustomDfunHandle h = nb::cast<CustomDfunHandle>(v);
            if (!h.valid()) {
              throw std::invalid_argument(
                  "SubnetSpec.custom_kernel: invalid CustomDfunHandle");
            }
            s.custom_kernel = std::move(h.desc);
          })
      .def_prop_rw(
          "neural_ode",
          [](const SubnetSpec &s) -> std::optional<NeuralOdeSpec> {
            return s.neural_ode;
          },
          [](SubnetSpec &s, nb::handle v) {
            if (v.is_none()) {
              s.neural_ode.reset();
              return;
            }
            s.neural_ode = nb::cast<NeuralOdeSpec>(v);
          });

  nb::class_<ProjectionSpec>(m, "ProjectionSpec")
      .def(
          "__init__",
          [](ProjectionSpec *self, std::string name, int src_subnet,
             int tgt_subnet, nb::object weights, nb::object indices,
             nb::object indptr, nb::object idelays, nb::object channels,
             CouplingKind coupling_kind, nb::object coupling_params,
             float scale, nb::object mode_map, SpaceKind src_history_space,
             SpaceKind tgt_state_space, SpaceKind csr_row_space,
             SpaceKind csr_col_space, SpaceKind broadcast_space,
             nb::object lengths, float cv, float cv_min,
             DelayInterp delay_interp) {
            ProjectionSpec tmp;
            tmp.name = std::move(name);
            tmp.src_subnet = src_subnet;
            tmp.tgt_subnet = tgt_subnet;
            tmp.weights = to_float_vec(weights);
            tmp.indices = to_i32_vec(indices);
            tmp.indptr = to_i32_vec(indptr);
            tmp.idelays = to_i32_vec(idelays);
            tmp.lengths = to_float_vec(lengths);
            tmp.cv = cv;
            tmp.cv_min = cv_min;
            tmp.delay_interp = delay_interp;
            tmp.channels = to_obj_vec<ChannelSpec>(channels);
            tmp.coupling_kind = coupling_kind;
            tmp.coupling_params = to_float_vec(coupling_params);
            tmp.scale = scale;
            tmp.mode_map = to_float_vec(mode_map);
            tmp.src_history_space = src_history_space;
            tmp.tgt_state_space = tgt_state_space;
            tmp.csr_row_space = csr_row_space;
            tmp.csr_col_space = csr_col_space;
            tmp.broadcast_space = broadcast_space;
            new (self) ProjectionSpec(std::move(tmp));
          },
          nb::arg("name") = "", nb::arg("src_subnet") = 0,
          nb::arg("tgt_subnet") = 0, nb::arg("weights") = nb::none(),
          nb::arg("indices") = nb::none(), nb::arg("indptr") = nb::none(),
          nb::arg("idelays") = nb::none(), nb::arg("channels") = nb::none(),
          nb::arg("coupling_kind") = CouplingKind::Linear,
          nb::arg("coupling_params") = nb::none(), nb::arg("scale") = 1.0f,
          nb::arg("mode_map") = nb::none(),
          nb::arg("src_history_space") = SpaceKind::Node,
          nb::arg("tgt_state_space") = SpaceKind::Node,
          nb::arg("csr_row_space") = SpaceKind::Node,
          nb::arg("csr_col_space") = SpaceKind::Node,
          nb::arg("broadcast_space") = SpaceKind::Node,
          nb::arg("lengths") = nb::none(), nb::arg("cv") = 0.0f,
          nb::arg("cv_min") = 0.0f,
          nb::arg("delay_interp") = DelayInterp::Nearest)
      .def_rw("name", &ProjectionSpec::name)
      .def_rw("src_subnet", &ProjectionSpec::src_subnet)
      .def_rw("tgt_subnet", &ProjectionSpec::tgt_subnet)
      .def_prop_rw(
          "weights", [](const ProjectionSpec &p) { return p.weights; },
          [](ProjectionSpec &p, nb::handle v) { p.weights = to_float_vec(v); })
      .def_prop_rw(
          "indices", [](const ProjectionSpec &p) { return p.indices; },
          [](ProjectionSpec &p, nb::handle v) { p.indices = to_i32_vec(v); })
      .def_prop_rw(
          "indptr", [](const ProjectionSpec &p) { return p.indptr; },
          [](ProjectionSpec &p, nb::handle v) { p.indptr = to_i32_vec(v); })
      .def_prop_rw(
          "idelays", [](const ProjectionSpec &p) { return p.idelays; },
          [](ProjectionSpec &p, nb::handle v) { p.idelays = to_i32_vec(v); })
      .def_prop_rw(
          "lengths", [](const ProjectionSpec &p) { return p.lengths; },
          [](ProjectionSpec &p, nb::handle v) { p.lengths = to_float_vec(v); })
      .def_rw("cv", &ProjectionSpec::cv)
      .def_rw("cv_min", &ProjectionSpec::cv_min)
      .def_rw("delay_interp", &ProjectionSpec::delay_interp)
      .def_prop_rw(
          "channels", [](const ProjectionSpec &p) { return p.channels; },
          [](ProjectionSpec &p, nb::handle v) {
            p.channels = to_obj_vec<ChannelSpec>(v);
          })
      .def_rw("coupling_kind", &ProjectionSpec::coupling_kind)
      .def_prop_rw(
          "coupling_params",
          [](const ProjectionSpec &p) { return p.coupling_params; },
          [](ProjectionSpec &p, nb::handle v) {
            p.coupling_params = to_float_vec(v);
          })
      .def_rw("scale", &ProjectionSpec::scale)
      .def_prop_rw(
          "mode_map", [](const ProjectionSpec &p) { return p.mode_map; },
          [](ProjectionSpec &p, nb::handle v) {
            p.mode_map = to_float_vec(v);
          })
      .def_rw("src_history_space", &ProjectionSpec::src_history_space)
      .def_rw("tgt_state_space", &ProjectionSpec::tgt_state_space)
      .def_rw("csr_row_space", &ProjectionSpec::csr_row_space)
      .def_rw("csr_col_space", &ProjectionSpec::csr_col_space)
      .def_rw("broadcast_space", &ProjectionSpec::broadcast_space);

  nb::class_<NetworkSpec>(m, "NetworkSpec")
      .def(
          "__init__",
          [](NetworkSpec *self, nb::object subnets, nb::object projections,
             CouplingStageMode coupling_schedule, ScientificProfile profile) {
            NetworkSpec tmp;
            tmp.subnets = to_obj_vec<SubnetSpec>(subnets);
            tmp.projections = to_obj_vec<ProjectionSpec>(projections);
            tmp.coupling_schedule = coupling_schedule;
            tmp.profile = profile;
            new (self) NetworkSpec(std::move(tmp));
          },
          nb::arg("subnets") = nb::none(), nb::arg("projections") = nb::none(),
          nb::arg("coupling_schedule") = CouplingStageMode::OncePerStep,
          nb::arg("profile") = ScientificProfile::MosaicLegacy)
      .def_prop_rw(
          "subnets", [](const NetworkSpec &n) { return n.subnets; },
          [](NetworkSpec &n, nb::handle v) {
            n.subnets = to_obj_vec<SubnetSpec>(v);
          })
      .def_prop_rw(
          "projections", [](const NetworkSpec &n) { return n.projections; },
          [](NetworkSpec &n, nb::handle v) {
            n.projections = to_obj_vec<ProjectionSpec>(v);
          })
      .def_rw("coupling_schedule", &NetworkSpec::coupling_schedule)
      .def_rw("profile", &NetworkSpec::profile);

  nb::class_<MonitorSpec>(m, "MonitorSpec")
      .def(
          "__init__",
          [](MonitorSpec *self, MonitorKind kind, MonitorScope scope,
             int subnet_idx, double period, nb::object voi_indices,
             SampleMode sample_mode, ModeReduction mode_reduction,
             double t0_offset, int spatial_rows, int spatial_cols,
             nb::object spatial_mean, bool post_step,
             bool classic_truncate_period, bool mosaic_legacy_timestamps,
             nb::object gain, int n_sensors, nb::object ref_vec,
             nb::object usable_sensors, nb::object obsnoise,
             nb::object hrf_kernel, int interim_istep, bool hrf_first_order,
             double hrf_k1_v0, nb::object roi_mapping, int n_rois,
             nb::object bw_params, double bw_drive_baseline,
             double bw_drive_scale, bool flush_partial_tail,
             bool use_master_clock) {
            MonitorSpec tmp;
            tmp.kind = kind;
            tmp.scope = scope;
            tmp.subnet_idx = subnet_idx;
            tmp.period = period;
            tmp.voi_indices = to_int_vec(voi_indices);
            tmp.sample_mode = sample_mode;
            tmp.mode_reduction = mode_reduction;
            tmp.t0_offset = t0_offset;
            tmp.spatial_rows = spatial_rows;
            tmp.spatial_cols = spatial_cols;
            tmp.spatial_mean = to_float_vec(spatial_mean);
            tmp.post_step = post_step;
            tmp.classic_truncate_period = classic_truncate_period;
            tmp.mosaic_legacy_timestamps = mosaic_legacy_timestamps;
            tmp.flush_partial_tail = flush_partial_tail;
            tmp.use_master_clock = use_master_clock;
            tmp.gain = to_float_vec(gain);
            tmp.n_sensors = n_sensors;
            tmp.ref_vec = to_float_vec(ref_vec);
            tmp.usable_sensors = to_u8_vec(usable_sensors);
            if (!obsnoise.is_none()) {
              tmp.obsnoise = nb::cast<NoiseSpec>(obsnoise);
            }
            tmp.hrf_kernel = to_double_vec(hrf_kernel);
            tmp.interim_istep = interim_istep;
            tmp.hrf_first_order = hrf_first_order;
            tmp.hrf_k1_v0 = hrf_k1_v0;
            tmp.roi_mapping = to_i32_vec(roi_mapping);
            tmp.n_rois = n_rois;
            tmp.bw_params = to_double_vec(bw_params);
            tmp.bw_drive_baseline = bw_drive_baseline;
            tmp.bw_drive_scale = bw_drive_scale;
            new (self) MonitorSpec(std::move(tmp));
          },
          nb::arg("kind") = MonitorKind::TemporalAverage,
          nb::arg("scope") = MonitorScope::Global, nb::arg("subnet_idx") = 0,
          nb::arg("period") = 1.0, nb::arg("voi_indices") = nb::none(),
          nb::arg("sample_mode") = SampleMode::WindowAverage,
          nb::arg("mode_reduction") = ModeReduction::Sum,
          nb::arg("t0_offset") = 0.0, nb::arg("spatial_rows") = 0,
          nb::arg("spatial_cols") = 0, nb::arg("spatial_mean") = nb::none(),
          nb::arg("post_step") = true,
          nb::arg("classic_truncate_period") = false,
          nb::arg("mosaic_legacy_timestamps") = false,
          nb::arg("gain") = nb::none(), nb::arg("n_sensors") = 0,
          nb::arg("ref_vec") = nb::none(),
          nb::arg("usable_sensors") = nb::none(),
          nb::arg("obsnoise") = nb::none(), nb::arg("hrf_kernel") = nb::none(),
          nb::arg("interim_istep") = 0, nb::arg("hrf_first_order") = false,
          nb::arg("hrf_k1_v0") = 1.0, nb::arg("roi_mapping") = nb::none(),
          nb::arg("n_rois") = 0, nb::arg("bw_params") = nb::none(),
          nb::arg("bw_drive_baseline") = 0.0, nb::arg("bw_drive_scale") = 1.0,
          nb::arg("flush_partial_tail") = false,
          nb::arg("use_master_clock") = false)
      .def_rw("kind", &MonitorSpec::kind)
      .def_rw("scope", &MonitorSpec::scope)
      .def_rw("subnet_idx", &MonitorSpec::subnet_idx)
      .def_rw("period", &MonitorSpec::period)
      .def_prop_rw(
          "voi_indices", [](const MonitorSpec &ms) { return ms.voi_indices; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.voi_indices = to_int_vec(v);
          })
      .def_rw("sample_mode", &MonitorSpec::sample_mode)
      .def_rw("mode_reduction", &MonitorSpec::mode_reduction)
      .def_rw("t0_offset", &MonitorSpec::t0_offset)
      .def_rw("spatial_rows", &MonitorSpec::spatial_rows)
      .def_rw("spatial_cols", &MonitorSpec::spatial_cols)
      .def_prop_rw(
          "spatial_mean", [](const MonitorSpec &ms) { return ms.spatial_mean; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.spatial_mean = to_float_vec(v);
          })
      .def_rw("post_step", &MonitorSpec::post_step)
      .def_rw("classic_truncate_period", &MonitorSpec::classic_truncate_period)
      .def_rw("mosaic_legacy_timestamps",
              &MonitorSpec::mosaic_legacy_timestamps)
      .def_rw("flush_partial_tail", &MonitorSpec::flush_partial_tail)
      .def_rw("use_master_clock", &MonitorSpec::use_master_clock)
      .def_prop_rw(
          "gain", [](const MonitorSpec &ms) { return ms.gain; },
          [](MonitorSpec &ms, nb::handle v) { ms.gain = to_float_vec(v); })
      .def_rw("n_sensors", &MonitorSpec::n_sensors)
      .def_prop_rw(
          "ref_vec", [](const MonitorSpec &ms) { return ms.ref_vec; },
          [](MonitorSpec &ms, nb::handle v) { ms.ref_vec = to_float_vec(v); })
      .def_prop_rw(
          "usable_sensors",
          [](const MonitorSpec &ms) { return ms.usable_sensors; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.usable_sensors = to_u8_vec(v);
          })
      .def_rw("obsnoise", &MonitorSpec::obsnoise)
      .def_prop_rw(
          "hrf_kernel", [](const MonitorSpec &ms) { return ms.hrf_kernel; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.hrf_kernel = to_double_vec(v);
          })
      .def_rw("interim_istep", &MonitorSpec::interim_istep)
      .def_rw("hrf_first_order", &MonitorSpec::hrf_first_order)
      .def_rw("hrf_k1_v0", &MonitorSpec::hrf_k1_v0)
      .def_prop_rw(
          "roi_mapping", [](const MonitorSpec &ms) { return ms.roi_mapping; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.roi_mapping = to_i32_vec(v);
          })
      .def_rw("n_rois", &MonitorSpec::n_rois)
      .def_prop_rw(
          "bw_params", [](const MonitorSpec &ms) { return ms.bw_params; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.bw_params = to_double_vec(v);
          })
      .def_rw("bw_drive_baseline", &MonitorSpec::bw_drive_baseline)
      .def_rw("bw_drive_scale", &MonitorSpec::bw_drive_scale);

  // -------------------------------------------------------------------------
  // Layer 2: Immutable Compiled Plans
  // -------------------------------------------------------------------------

  nb::class_<CompiledSubnet>(m, "CompiledSubnet")
      .def_ro("name", &CompiledSubnet::name)
      .def_ro("model_name", &CompiledSubnet::model_name)
      .def_ro("model_id", &CompiledSubnet::model_id)
      .def_ro("n_nodes", &CompiledSubnet::n_nodes)
      .def_ro("n_modes", &CompiledSubnet::n_modes)
      .def_ro("n_svar", &CompiledSubnet::n_svar)
      .def_ro("n_cvar", &CompiledSubnet::n_cvar)
      .def_ro("n_parm", &CompiledSubnet::n_parm)
      .def_ro("dt", &CompiledSubnet::dt)
      .def_ro("K", &CompiledSubnet::K)
      .def_ro("integrator", &CompiledSubnet::integrator)
      .def_ro("horizon", &CompiledSubnet::horizon)
      .def_ro("H_cap", &CompiledSubnet::H_cap)
      .def_ro("hist_cvars", &CompiledSubnet::hist_cvars)
      .def_ro("hist_space", &CompiledSubnet::hist_space)
      .def_ro("hist_n_nodes", &CompiledSubnet::hist_n_nodes)
      .def_ro("has_local_coupling", &CompiledSubnet::has_local_coupling)
      .def_ro("has_surface_map", &CompiledSubnet::has_surface_map)
      .def_ro("n_rois", &CompiledSubnet::n_rois)
      .def_ro("n_vertices", &CompiledSubnet::n_vertices)
      .def_ro("derived_size", &CompiledSubnet::derived_size)
      .def_ro("derived_data", &CompiledSubnet::derived_data)
      .def_ro("state_variable_mask", &CompiledSubnet::state_variable_mask)
      .def_ro("n_int_svar", &CompiledSubnet::n_int_svar)
      .def_prop_ro("n_voi", [](const CompiledSubnet &sn) {
        return static_cast<int>(sn.voi_specs.size());
      })
      .def_prop_ro(
          "custom_kernel",
          [](const CompiledSubnet &sn) -> std::optional<CustomDfunHandle> {
            if (!sn.custom_kernel) return std::nullopt;
            return CustomDfunHandle(sn.custom_kernel);
          })
      .def_ro("has_neural_ode", &CompiledSubnet::has_neural_ode)
      .def_prop_ro("neural_ode_weights",
                   [](const CompiledSubnet &sn) {
                     return sn.has_neural_ode ? sn.neural_ode.weights
                                              : std::vector<float>{};
                   })
      .def_prop_ro("neural_ode_parm_names",
                   [](const CompiledSubnet &sn) {
                     return sn.has_neural_ode ? sn.neural_ode.parm_names
                                              : std::vector<std::string>{};
                   });

  nb::class_<CompiledProjection>(m, "CompiledProjection")
      .def_ro("name", &CompiledProjection::name)
      .def_ro("src_subnet", &CompiledProjection::src_subnet)
      .def_ro("tgt_subnet", &CompiledProjection::tgt_subnet)
      .def_ro("is_intra", &CompiledProjection::is_intra)
      .def_ro("weights", &CompiledProjection::weights)
      .def_ro("indices", &CompiledProjection::indices)
      .def_ro("indptr", &CompiledProjection::indptr)
      .def_ro("idelays", &CompiledProjection::idelays)
      .def_ro("lengths", &CompiledProjection::lengths)
      .def_ro("cv", &CompiledProjection::cv)
      .def_ro("cv_min", &CompiledProjection::cv_min)
      .def_ro("delay_interp", &CompiledProjection::delay_interp)
      .def_ro("coupling_kind", &CompiledProjection::coupling_kind)
      .def_ro("coupling_params", &CompiledProjection::coupling_params)
      .def_ro("n_coupling_params_spec", &CompiledProjection::n_coupling_params_spec)
      .def_ro("scale", &CompiledProjection::scale);

  nb::class_<CompiledNetwork>(m, "CompiledNetwork")
      .def_ro("ir_version", &CompiledNetwork::ir_version)
      .def_ro("subnets", &CompiledNetwork::subnets)
      .def_ro("projections", &CompiledNetwork::projections)
      .def_prop_ro("n_subnets",
                   [](const CompiledNetwork &net) {
                     return static_cast<int>(net.subnets.size());
                   })
      .def_prop_ro("n_projections",
                   [](const CompiledNetwork &net) {
                     return static_cast<int>(net.projections.size());
                   })
      .def_ro("dt0", &CompiledNetwork::dt0)
      .def_ro("is_multirate", &CompiledNetwork::is_multirate)
      .def_ro("network_hash", &CompiledNetwork::network_hash)
      .def_ro("subnet_kernel_fingerprints",
              &CompiledNetwork::subnet_kernel_fingerprints)
      .def_ro("coupling_schedule", &CompiledNetwork::coupling_schedule)
      .def_ro("profile", &CompiledNetwork::profile);

  nb::class_<CompiledMonitor>(m, "CompiledMonitor")
      .def_ro("kind", &CompiledMonitor::kind)
      .def_ro("scope", &CompiledMonitor::scope)
      .def_ro("subnet_idx", &CompiledMonitor::subnet_idx)
      .def_ro("istep", &CompiledMonitor::istep)
      .def_ro("period", &CompiledMonitor::period)
      .def_ro("clock_dt", &CompiledMonitor::clock_dt)
      .def_ro("cadence_K", &CompiledMonitor::cadence_K)
      .def_ro("voi_indices", &CompiledMonitor::voi_indices)
      .def_ro("n_voi", &CompiledMonitor::n_voi)
      .def_ro("n_space", &CompiledMonitor::n_space)
      .def_ro("n_out_modes", &CompiledMonitor::n_out_modes)
      .def_ro("sample_mode", &CompiledMonitor::sample_mode)
      .def_ro("mode_reduction", &CompiledMonitor::mode_reduction)
      .def_ro("t0_offset", &CompiledMonitor::t0_offset)
      .def_ro("post_step", &CompiledMonitor::post_step)
      .def_ro("flush_partial_tail", &CompiledMonitor::flush_partial_tail)
      .def_ro("n_sensors", &CompiledMonitor::n_sensors)
      .def_ro("interim_istep", &CompiledMonitor::interim_istep)
      .def_ro("n_rois", &CompiledMonitor::n_rois)
      .def_ro("bw_drive_steps", &CompiledMonitor::bw_drive_steps)
      .def_ro("bw_bold_steps", &CompiledMonitor::bw_bold_steps);

  nb::class_<MonitorPlan>(m, "MonitorPlan")
      .def_ro("monitors", &MonitorPlan::monitors)
      .def_ro("plan_hash", &MonitorPlan::plan_hash)
      .def_ro("network", &MonitorPlan::network);

  m.def("compile_network", &compile_network, nb::arg("spec"));
  m.def("plan_monitors", &plan_monitors, nb::arg("net"), nb::arg("specs"));

  // -------------------------------------------------------------------------
  // Layer 3: Runtime (IrCheckpoint & IrRunner)
  // -------------------------------------------------------------------------

  nb::class_<IrCheckpoint>(m, "IrCheckpoint")
      .def_ro("format_version", &IrCheckpoint::format_version)
      .def_ro("ir_version", &IrCheckpoint::ir_version)
      .def_ro("network_hash", &IrCheckpoint::network_hash)
      .def_ro("plan_hash", &IrCheckpoint::plan_hash)
      .def_ro("t_abs", &IrCheckpoint::t_abs)
      .def_ro("stim_step", &IrCheckpoint::stim_step)
      .def_ro("subnet_kernel_fingerprints",
              &IrCheckpoint::subnet_kernel_fingerprints)
      .def("to_bytes",
           [](const IrCheckpoint &ckpt) {
             auto raw = ckpt.to_bytes();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return IrCheckpoint::from_bytes(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));

  nb::class_<BoldMonitorState>(m, "BoldMonitorState")
      .def_prop_ro(
          "hrf_stock",
          [](const BoldMonitorState &st) -> nb::object {
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.hrf_len),
                 static_cast<size_t>(st.n_voi),
                 static_cast<size_t>(st.src_n_nodes),
                 static_cast<size_t>(st.n_modes)});
            if (!st.hrf_stock.empty()) {
              std::memcpy(arr.data(), st.hrf_stock.data(),
                          st.hrf_stock.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          })
      .def_prop_ro(
          "interim_stock",
          [](const BoldMonitorState &st) -> nb::object {
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.interim_istep),
                 static_cast<size_t>(st.n_voi),
                 static_cast<size_t>(st.src_n_nodes),
                 static_cast<size_t>(st.n_modes)});
            if (!st.interim_stock.empty()) {
              std::memcpy(arr.data(), st.interim_stock.data(),
                          st.interim_stock.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          })
      .def_ro("m_step", &BoldMonitorState::m_step)
      .def_ro("interim_count", &BoldMonitorState::interim_count);

  nb::class_<WindowAvgState>(m, "WindowAvgState")
      .def(
          "__init__",
          [](WindowAvgState *self, nb::object accum, int accum_count,
             uint64_t m_step) {
            WindowAvgState tmp;
            tmp.accum = to_double_vec(accum);
            tmp.accum_count = accum_count;
            tmp.m_step = m_step;
            new (self) WindowAvgState(std::move(tmp));
          },
          nb::arg("accum") = nb::none(), nb::arg("accum_count") = 0,
          nb::arg("m_step") = uint64_t{0})
      .def_prop_rw(
          "accum",
          [](const WindowAvgState &st) -> nb::object {
            auto arr = make_owned_array<double>({st.accum.size()});
            if (!st.accum.empty()) {
              std::memcpy(arr.data(), st.accum.data(),
                          st.accum.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          },
          [](WindowAvgState &st, nb::handle v) {
            st.accum = to_double_vec(v);
          })
      .def_rw("accum_count", &WindowAvgState::accum_count)
      .def_rw("m_step", &WindowAvgState::m_step);

  nb::class_<ProjectionMonitorState>(m, "ProjectionMonitorState")
      .def_prop_ro(
          "accum",
          [](const ProjectionMonitorState &st) -> nb::object {
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.n_voi),
                 static_cast<size_t>(st.n_sensors)});
            if (!st.accum.empty()) {
              std::memcpy(arr.data(), st.accum.data(),
                          st.accum.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          })
      .def_ro("accum_count", &ProjectionMonitorState::accum_count)
      .def_ro("m_step", &ProjectionMonitorState::m_step)
      .def_ro("has_mt", &ProjectionMonitorState::has_mt)
      .def_ro("mt_state", &ProjectionMonitorState::mt_state)
      .def_ro("philox_step", &ProjectionMonitorState::philox_step)
      .def_prop_ro(
          "ou_eta",
          [](const ProjectionMonitorState &st) -> nb::object {
            if (st.ou_eta.empty()) {
              auto arr = make_owned_array<double>({size_t{0}});
              return nb::cast(arr, nb::rv_policy::move);
            }
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.n_sensors),
                 static_cast<size_t>(st.n_voi)});
            std::memcpy(arr.data(), st.ou_eta.data(),
                        st.ou_eta.size() * sizeof(double));
            return nb::cast(arr, nb::rv_policy::move);
          });

  nb::class_<IrRunner>(m, "IrRunner")
      .def(nb::init<std::shared_ptr<const CompiledNetwork>,
                    std::shared_ptr<const MonitorPlan>>(),
           nb::arg("net"), nb::arg("plan") = nb::none())
      .def_prop_ro("t_abs", &IrRunner::t_abs)
      .def_prop_ro("stim_step", &IrRunner::stim_step)
      .def("has_terminal_error", &IrRunner::has_terminal_error)
      .def("steps_to_next_emit", &IrRunner::steps_to_next_emit)
      .def_prop_ro("network", &IrRunner::network)
      .def_prop_ro("monitor_plan", &IrRunner::monitor_plan)
      .def(
          "state",
          [](const IrRunner &self, int si) {
            std::vector<float> vec = self.copy_state(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            auto arr = make_owned_array<float>(
                {static_cast<size_t>(sn.n_svar),
                 static_cast<size_t>(sn.n_nodes),
                 static_cast<size_t>(sn.n_modes)});
            if (!vec.empty()) {
              std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(float));
            }
            return arr;
          },
          nb::arg("si"))
      .def(
          "coupling",
          [](const IrRunner &self, int si) {
            std::vector<float> vec = self.copy_coupling(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            auto arr = make_owned_array<float>(
                {static_cast<size_t>(sn.n_cvar),
                 static_cast<size_t>(sn.n_nodes),
                 static_cast<size_t>(sn.n_modes)});
            if (!vec.empty()) {
              std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(float));
            }
            return arr;
          },
          nb::arg("si"))
      .def(
          "hist_ring",
          [](const IrRunner &self, int si) {
            std::vector<float> vec = self.copy_hist_ring(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            auto arr = make_owned_array<float>(
                {sn.hist_cvars.size(), static_cast<size_t>(sn.hist_n_nodes),
                 static_cast<size_t>(sn.n_modes),
                 static_cast<size_t>(sn.H_cap)});
            if (!vec.empty()) {
              std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(float));
            }
            return arr;
          },
          nb::arg("si"))
      .def(
          "set_initial_state",
          [](IrRunner &self, int si, nb::handle x0) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_initial_state: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(x0, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 3 &&
                (shape[0] != static_cast<size_t>(sn.n_svar) ||
                 shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "set_initial_state: 3D x0 shape must be (n_svar, n_nodes, n_modes)");
            }
            self.set_initial_state(si, buf.data(), buf.size());
          },
          nb::arg("si"), nb::arg("x0"))
      .def(
          "set_initial_history",
          [](IrRunner &self, int si, nb::handle hist, nb::handle current_state,
             uint64_t abs_step, uint64_t stim_step_init,
             bool hist_is_cvars_only, bool classic_circular) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_initial_history: subnet index out of range");
            }
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];

            std::vector<size_t> hist_shape;
            std::vector<float> hist_buf = to_float_vec(hist, &hist_shape);
            if (hist_shape.size() != 4) {
              throw std::invalid_argument(
                  "set_initial_history: hist must be 4D with shape (t_hist, n_ch, n_nodes, n_modes)");
            }
            if (hist_shape[0] < 1 ||
                hist_shape[0] >
                    static_cast<size_t>(std::numeric_limits<int>::max())) {
              throw std::invalid_argument(
                  "set_initial_history: t_hist out of range");
            }
            const size_t expected_ch = hist_is_cvars_only
                                           ? sn.hist_cvars.size()
                                           : static_cast<size_t>(sn.n_svar);
            const bool valid_hist_nodes =
                (hist_shape[2] == static_cast<size_t>(sn.hist_n_nodes)) ||
                (sn.hist_space == SpaceKind::RoiPooled &&
                 hist_shape[2] == static_cast<size_t>(sn.n_nodes));
            if (hist_shape[1] != expected_ch || !valid_hist_nodes ||
                hist_shape[3] != static_cast<size_t>(sn.n_modes)) {
              throw std::invalid_argument(
                  "set_initial_history: hist shape mismatch");
            }

            std::vector<size_t> cur_shape;
            std::vector<float> cur_buf = to_float_vec(current_state, &cur_shape);
            const size_t expected_state = static_cast<size_t>(sn.n_svar) *
                                          static_cast<size_t>(sn.n_nodes) *
                                          static_cast<size_t>(sn.n_modes);
            if (cur_shape.size() == 3 &&
                (cur_shape[0] != static_cast<size_t>(sn.n_svar) ||
                 cur_shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 cur_shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "set_initial_history: current_state 3D shape mismatch");
            }
            if (cur_buf.size() != expected_state) {
              throw std::invalid_argument(
                  "set_initial_history: current_state length mismatch");
            }

            self.set_initial_history(
                si, hist_buf.empty() ? nullptr : hist_buf.data(),
                static_cast<int>(hist_shape[0]), hist_is_cvars_only,
                cur_buf.data(), abs_step, stim_step_init, classic_circular,
                static_cast<int>(hist_shape[2]), hist_buf.size(),
                cur_buf.size());
          },
          nb::arg("si"), nb::arg("hist"), nb::arg("current_state"),
          nb::arg("abs_step"), nb::arg("stim_step_init") = uint64_t{0},
          nb::arg("hist_is_cvars_only") = true,
          nb::arg("classic_circular") = false)
      .def(
          "set_live_state",
          [](IrRunner &self, int si, const nb::object &state_obj) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_live_state: subnet index out of range");
            }
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            std::vector<size_t> cur_shape;
            std::vector<float> cur_buf = to_float_vec(state_obj, &cur_shape);
            const size_t expected_state = static_cast<size_t>(sn.n_svar) *
                                          static_cast<size_t>(sn.n_nodes) *
                                          static_cast<size_t>(sn.n_modes);
            if (cur_shape.size() == 3 &&
                (cur_shape[0] != static_cast<size_t>(sn.n_svar) ||
                 cur_shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 cur_shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "IrRunner::set_live_state: 3D state shape mismatch");
            }
            if (cur_buf.size() != expected_state) {
              throw std::invalid_argument(
                  "IrRunner::set_live_state: state length mismatch");
            }
            self.set_live_state(si, cur_buf.data(), cur_buf.size());
          },
          nb::arg("si"), nb::arg("state"))
      .def(
          "export_classic_history",
          [](const IrRunner &self, int si, int n_time) {
            std::vector<float> vec = self.export_classic_history(si, n_time);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            auto arr = make_owned_array<float>(
                {static_cast<size_t>(n_time), sn.hist_cvars.size(),
                 static_cast<size_t>(sn.hist_n_nodes),
                 static_cast<size_t>(sn.n_modes)});
            if (!vec.empty()) {
              std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(float));
            }
            return arr;
          },
          nb::arg("si"), nb::arg("n_time"))
      .def(
          "set_monitor_classic_stock",
          [](IrRunner &self, int mi, nb::handle stock, uint64_t m_step) {
            const auto &mons = self.monitor_plan()->monitors;
            if (mi < 0 || static_cast<size_t>(mi) >= mons.size()) {
              throw std::out_of_range(
                  "IrRunner::set_monitor_classic_stock: monitor index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(stock, &shape);
            const CompiledMonitor &cm = mons[static_cast<size_t>(mi)];
            if (shape.size() == 4 &&
                (shape[0] != static_cast<size_t>(cm.istep) ||
                 shape[1] != static_cast<size_t>(cm.n_voi) ||
                 shape[2] != static_cast<size_t>(cm.n_space) ||
                 shape[3] != static_cast<size_t>(cm.n_out_modes))) {
              throw std::invalid_argument(
                  "set_monitor_classic_stock: 4D stock shape mismatch");
            }
            self.set_monitor_classic_stock(
                mi, buf.empty() ? nullptr : buf.data(), buf.size(), m_step);
          },
          nb::arg("mi"), nb::arg("stock"), nb::arg("m_step"))
      .def(
          "export_monitor_classic_stock",
          [](const IrRunner &self, int mi) {
            std::vector<float> vec = self.export_monitor_classic_stock(mi);
            const CompiledMonitor &cm =
                self.monitor_plan()->monitors[static_cast<size_t>(mi)];
            const size_t n_rows =
                vec.empty() ? size_t{0} : static_cast<size_t>(cm.istep);
            auto arr = make_owned_array<float>(
                {n_rows, static_cast<size_t>(cm.n_voi),
                 static_cast<size_t>(cm.n_space),
                 static_cast<size_t>(cm.n_out_modes)});
            if (!vec.empty()) {
              std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(float));
            }
            return arr;
          },
          nb::arg("mi"))
      .def("set_monitor_window_state", &IrRunner::set_monitor_window_state,
           nb::arg("mi"), nb::arg("state"))
      .def(
          "set_monitor_window_state",
          [](IrRunner &self, int mi, nb::handle accum, int accum_count,
             uint64_t m_step) {
            WindowAvgState st;
            st.accum = to_double_vec(accum);
            st.accum_count = accum_count;
            st.m_step = m_step;
            self.set_monitor_window_state(mi, st);
          },
          nb::arg("mi"), nb::arg("accum"), nb::arg("accum_count"),
          nb::arg("m_step"))
      .def("export_monitor_window_state",
           &IrRunner::export_monitor_window_state, nb::arg("mi"))
      .def(
          "set_monitor_bold_state",
          [](IrRunner &self, int mi, nb::handle hrf_stock,
             nb::handle interim_stock, uint64_t m_step, int interim_count) {
            const auto &mons = self.monitor_plan()->monitors;
            if (mi < 0 || static_cast<size_t>(mi) >= mons.size()) {
              throw std::out_of_range(
                  "IrRunner::set_monitor_bold_state: monitor index out of range");
            }
            const CompiledMonitor &cm = mons[static_cast<size_t>(mi)];
            std::vector<size_t> hrf_shape;
            std::vector<double> hrf_buf = to_double_vec(hrf_stock, &hrf_shape);
            if (hrf_shape.size() == 4 &&
                (hrf_shape[0] != cm.hrf_kernel.size() ||
                 hrf_shape[1] != static_cast<size_t>(cm.n_voi) ||
                 hrf_shape[2] != static_cast<size_t>(cm.src_n_nodes) ||
                 hrf_shape[3] != static_cast<size_t>(cm.n_out_modes))) {
              throw std::invalid_argument(
                  "set_monitor_bold_state: 4D hrf_stock shape mismatch");
            }
            std::vector<size_t> int_shape;
            std::vector<double> int_buf =
                to_double_vec(interim_stock, &int_shape);
            if (int_shape.size() == 4 &&
                (int_shape[0] != static_cast<size_t>(cm.interim_istep) ||
                 int_shape[1] != static_cast<size_t>(cm.n_voi) ||
                 int_shape[2] != static_cast<size_t>(cm.src_n_nodes) ||
                 int_shape[3] != static_cast<size_t>(cm.n_out_modes))) {
              throw std::invalid_argument(
                  "set_monitor_bold_state: 4D interim_stock shape mismatch");
            }
            self.set_monitor_bold_state(
                static_cast<size_t>(mi),
                hrf_buf.empty() ? nullptr : hrf_buf.data(), hrf_buf.size(),
                int_buf.empty() ? nullptr : int_buf.data(), int_buf.size(),
                m_step, interim_count);
          },
          nb::arg("mi"), nb::arg("hrf_stock"), nb::arg("interim_stock"),
          nb::arg("m_step"), nb::arg("interim_count") = -1)
      .def(
          "export_monitor_bold_state",
          [](const IrRunner &self, int mi) {
            if (mi < 0) {
              throw std::out_of_range(
                  "IrRunner::export_monitor_bold_state: monitor index out of range");
            }
            return self.export_monitor_bold_state(static_cast<size_t>(mi));
          },
          nb::arg("mi"))
      .def(
          "set_monitor_projection_state",
          [](IrRunner &self, int mi, nb::handle accum, int accum_count,
             uint64_t m_step, nb::object mt_state, nb::handle ou_eta,
             std::optional<uint64_t> philox_step) {
            const auto &mons = self.monitor_plan()->monitors;
            if (mi < 0 || static_cast<size_t>(mi) >= mons.size()) {
              throw std::out_of_range(
                  "IrRunner::set_monitor_projection_state: monitor index out of range");
            }
            const CompiledMonitor &cm = mons[static_cast<size_t>(mi)];
            std::vector<size_t> acc_shape;
            std::vector<double> acc_buf;
            const double *acc_ptr = nullptr;
            if (!accum.is_none()) {
              acc_buf = to_double_vec(accum, &acc_shape);
              if (acc_shape.size() == 2 &&
                  (acc_shape[0] != static_cast<size_t>(cm.n_voi) ||
                   acc_shape[1] != static_cast<size_t>(cm.n_sensors))) {
                throw std::invalid_argument(
                    "set_monitor_projection_state: 2D accum shape must be (n_voi, n_sensors)");
              }
              acc_ptr = acc_buf.empty() ? nullptr : acc_buf.data();
            }
            tvb::NumPyMT19937State mt_val{};
            const tvb::NumPyMT19937State *mt_ptr = nullptr;
            if (!mt_state.is_none()) {
              mt_val = nb::cast<tvb::NumPyMT19937State>(mt_state);
              mt_ptr = &mt_val;
            }
            std::vector<size_t> eta_shape;
            std::vector<double> eta_buf;
            const double *eta_ptr = nullptr;
            if (!ou_eta.is_none()) {
              eta_buf = to_double_vec(ou_eta, &eta_shape);
              if (eta_shape.size() == 2 &&
                  (eta_shape[0] != static_cast<size_t>(cm.n_sensors) ||
                   eta_shape[1] != static_cast<size_t>(cm.n_voi))) {
                throw std::invalid_argument(
                    "set_monitor_projection_state: 2D ou_eta shape must be (n_sensors, n_voi)");
              }
              eta_ptr = eta_buf.empty() ? nullptr : eta_buf.data();
            }
            self.set_monitor_projection_state(
                static_cast<size_t>(mi), acc_ptr, acc_buf.size(), accum_count,
                m_step, mt_ptr, eta_ptr, eta_buf.size(), philox_step);
          },
          nb::arg("mi"), nb::arg("accum") = nb::none(),
          nb::arg("accum_count") = 0, nb::arg("m_step") = uint64_t{0},
          nb::arg("mt_state") = nb::none(), nb::arg("ou_eta") = nb::none(),
          nb::arg("philox_step") = nb::none())
      .def(
          "export_monitor_projection_state",
          [](const IrRunner &self, int mi) {
            if (mi < 0) {
              throw std::out_of_range(
                  "IrRunner::export_monitor_projection_state: monitor index out of range");
            }
            return self.export_monitor_projection_state(
                static_cast<size_t>(mi));
          },
          nb::arg("mi"))
      .def("get_mt_state", &IrRunner::get_mt_state, nb::arg("si"))
      .def("set_mt_state", &IrRunner::set_mt_state, nb::arg("si"),
           nb::arg("state"))
      .def(
          "get_ou_eta",
          [](const IrRunner &self, int si) {
            std::vector<double> vec = self.copy_ou_eta(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (vec.empty()) {
              return make_owned_array<double>({size_t{0}});
            }
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(sn.n_int_svar),
                 static_cast<size_t>(sn.n_nodes),
                 static_cast<size_t>(sn.n_modes)});
            std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(double));
            return arr;
          },
          nb::arg("si"))
      .def(
          "set_ou_eta",
          [](IrRunner &self, int si, nb::handle eta) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_ou_eta: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<double> buf = to_double_vec(eta, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 3 &&
                (shape[0] != static_cast<size_t>(sn.n_int_svar) ||
                 shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "set_ou_eta: 3D eta shape must be (n_int_svar, n_nodes, n_modes)");
            }
            self.set_ou_eta(si, buf.empty() ? nullptr : buf.data(), buf.size());
          },
          nb::arg("si"), nb::arg("eta"))
      .def(
          "advance",
          [](IrRunner &self, int n_steps, nb::object progress_cb) -> int {
            if (progress_cb.is_none()) {
              nb::gil_scoped_release nogil;
              return self.advance(n_steps);
            }
            if (!nb::isinstance<nb::callable>(progress_cb)) {
              throw std::invalid_argument(
                  "IrRunner.advance: progress_cb must be callable or None");
            }
            auto cb = [&progress_cb](int step_done, int total_steps,
                                     uint64_t cur_t_abs) -> bool {
              nb::gil_scoped_acquire gil;
              nb::object res = progress_cb(step_done, total_steps, cur_t_abs);
              if (nb::isinstance<nb::bool_>(res) && !nb::cast<bool>(res)) {
                return false;
              }
              return true;
            };
            nb::gil_scoped_release nogil;
            return self.advance(n_steps, cb);
          },
          nb::arg("n_steps"), nb::arg("progress_cb") = nb::none())
      .def("reset", &IrRunner::reset)
      .def("finalize_partial_tails", &IrRunner::finalize_partial_tails)
      .def("drain",
           [](IrRunner &self) { return drain_to_py(self.drain()); })
      .def(
          "run",
          [](IrRunner &self, int n_steps) {
            std::vector<DrainOutput> out;
            {
              nb::gil_scoped_release nogil;
              out = self.run(n_steps);
            }
            return drain_to_py(std::move(out));
          },
          nb::arg("n_steps"))
      .def("snapshot", &IrRunner::snapshot)
      .def("restore", &IrRunner::restore, nb::arg("ckpt"))
      .def("restore_neural", &IrRunner::restore_neural, nb::arg("ckpt"));

  // -------------------------------------------------------------------------
  // Layer 3b: Native SIMD + Multi-Threaded SweepRunner (Stage M3b-A)
  // -------------------------------------------------------------------------

  nb::enum_<SweepParamClass>(m, "SweepParamClass")
      .value("LanePatchable", SweepParamClass::LanePatchable)
      .value("DerivedRecompute", SweepParamClass::DerivedRecompute)
      .value("Structural", SweepParamClass::Structural);

  m.def("classify_sweep_param", &classify_sweep_param, nb::arg("model_name"),
        nb::arg("param_name"));
  m.def("_mix_mt_seed", &sweep_detail::mix_mt_seed, nb::arg("base_seed"),
        nb::arg("row"), nb::arg("subnet_idx"), nb::arg("sn_seed"));
  m.def("_philox4x32_sweep_key", &tvb::philox4x32_sweep_key, nb::arg("seed"),
        nb::arg("sweep_idx"));

  nb::enum_<OverrideTarget>(m, "OverrideTarget")
      .value("SubnetParam", OverrideTarget::SubnetParam)
      .value("CouplingParam", OverrideTarget::CouplingParam)
      .value("CouplingScale", OverrideTarget::CouplingScale)
      .value("StimScale", OverrideTarget::StimScale)
      .value("DerivedData", OverrideTarget::DerivedData)
      .value("SubnetNsig", OverrideTarget::SubnetNsig)
      .value("SubnetNoiseScale", OverrideTarget::SubnetNoiseScale)
      .value("MonitorObsNoiseScale", OverrideTarget::MonitorObsNoiseScale)
      .value("ProjectionCv", OverrideTarget::ProjectionCv);

  nb::class_<SweepOverrideSpec>(m, "SweepOverrideSpec")
      .def(
          "__init__",
          [](SweepOverrideSpec *self, OverrideTarget target, int index,
             int param_idx, int node_idx, int stim_idx, nb::object values) {
            SweepOverrideSpec tmp;
            tmp.target = target;
            tmp.index = index;
            tmp.param_idx = param_idx;
            tmp.node_idx = node_idx;
            tmp.stim_idx = stim_idx;
            tmp.values = to_float_vec(values);
            new (self) SweepOverrideSpec(std::move(tmp));
          },
          nb::arg("target") = OverrideTarget::SubnetParam, nb::arg("index") = 0,
          nb::arg("param_idx") = 0, nb::arg("node_idx") = -1,
          nb::arg("stim_idx") = 0, nb::arg("values") = nb::none())
      .def_rw("target", &SweepOverrideSpec::target)
      .def_rw("index", &SweepOverrideSpec::index)
      .def_rw("param_idx", &SweepOverrideSpec::param_idx)
      .def_rw("node_idx", &SweepOverrideSpec::node_idx)
      .def_rw("stim_idx", &SweepOverrideSpec::stim_idx)
      .def_prop_rw(
          "values", [](const SweepOverrideSpec &ov) { return ov.values; },
          [](SweepOverrideSpec &ov, nb::handle v) {
            ov.values = to_float_vec(v);
          });

  nb::enum_<FeatureTier>(m, "FeatureTier")
      .value("Tier1Scalar", FeatureTier::Tier1Scalar)
      .value("Tier1Moments", FeatureTier::Tier1Moments)
      .value("Tier1Peak", FeatureTier::Tier1Peak)
      .value("Tier1Fc", FeatureTier::Tier1Fc)
      .value("Tier2Order", FeatureTier::Tier2Order)
      .value("Tier2Welch", FeatureTier::Tier2Welch)
      .value("Tier2Coherence", FeatureTier::Tier2Coherence)
      .value("Tier2Sbi", FeatureTier::Tier2Sbi)
      .value("FitOnly", FeatureTier::FitOnly);

  nb::class_<FeatureSpec>(m, "FeatureSpec")
      .def_ro("canonical_name", &FeatureSpec::canonical_name)
      .def_prop_ro("name",
                   [](const FeatureSpec &s) { return s.canonical_name; })
      .def_ro("aliases", &FeatureSpec::aliases)
      .def_ro("tier", &FeatureSpec::tier)
      .def_ro("min_space", &FeatureSpec::min_space)
      .def_ro("requires_fs", &FeatureSpec::requires_fs)
      .def_ro("scales_with_fs", &FeatureSpec::scales_with_fs)
      .def_ro("is_welch", &FeatureSpec::is_welch)
      .def_ro("is_coherence", &FeatureSpec::is_coherence)
      .def_ro("is_pair_feature", &FeatureSpec::is_pair_feature)
      .def_ro("is_multi_component", &FeatureSpec::is_multi_component)
      .def_ro("fixed_n_components", &FeatureSpec::fixed_n_components)
      .def_ro("supports_online", &FeatureSpec::supports_online)
      .def_ro("supports_pipeline", &FeatureSpec::supports_pipeline)
      .def_ro("supports_fit_target", &FeatureSpec::supports_fit_target)
      .def_ro("is_differentiable", &FeatureSpec::is_differentiable)
      .def_prop_ro("differentiable_alternative",
                   [](const FeatureSpec &s) -> std::optional<std::string> {
                     if (s.differentiable_alternative.empty()) {
                       return std::nullopt;
                     }
                     return s.differentiable_alternative;
                   });

  nb::class_<tvb::detail::FeatureLayout>(m, "FeatureLayout")
      .def_ro("n_components", &tvb::detail::FeatureLayout::n_components)
      .def_ro("n_freq", &tvb::detail::FeatureLayout::n_freq)
      .def_ro("n_space_out", &tvb::detail::FeatureLayout::n_space_out)
      .def_ro("n_tokens", &tvb::detail::FeatureLayout::n_tokens)
      .def_ro("d_tok", &tvb::detail::FeatureLayout::d_tok)
      .def_ro("is_multi_component",
              &tvb::detail::FeatureLayout::is_multi_component)
      .def_ro("is_psd_raw", &tvb::detail::FeatureLayout::is_psd_raw)
      .def_ro("is_stft_tokens", &tvb::detail::FeatureLayout::is_stft_tokens)
      .def_ro("is_pair_feature", &tvb::detail::FeatureLayout::is_pair_feature)
      .def_ro("per_win", &tvb::detail::FeatureLayout::per_win);

  m.def("list_features", []() { return FeatureRegistry::instance().list_features(); });
  m.def(
      "get_feature_spec",
      [](const std::string &name) -> std::optional<FeatureSpec> {
        const FeatureSpec *sp = FeatureRegistry::instance().find(name);
        if (sp == nullptr) return std::nullopt;
        return *sp;
      },
      nb::arg("name"));
  m.def(
      "canonicalize_feature_name",
      [](const std::string &name) {
        return FeatureRegistry::instance().canonicalize(name);
      },
      nb::arg("name"));
  m.def("feature_aliases", []() {
    nb::dict out;
    for (const auto &kv : FeatureRegistry::instance().aliases_map()) {
      out[nb::str(kv.first.c_str())] = nb::str(kv.second.c_str());
    }
    return out;
  });
  m.def(
      "resolve_welch_window",
      [](int n_samples, int nperseg, int noverlap) {
        return tvb::detail::resolve_welch_window(n_samples, nperseg, noverlap);
      },
      nb::arg("n_samples"), nb::arg("nperseg") = kDefaultWelchNperseg,
      nb::arg("noverlap") = kDefaultWelchNoverlap);
  m.def(
      "resolve_feature_layout",
      [](const std::string &name, int order, int n_sp_eff, size_t n_pairs_eff,
         size_t ns_eff, size_t ng, int max_welch_nfreq, int max_welch_nsel,
         int stft_n_f_tok, int max_stft_tokens, int d_tok) {
        if (order < 0 || order >= std::numeric_limits<int>::max() ||
            n_sp_eff < 0 || max_welch_nfreq < 0 ||
            max_welch_nsel < 0 || stft_n_f_tok < 0 || max_stft_tokens < 0 ||
            d_tok < 0) {
          throw std::invalid_argument(
              "resolve_feature_layout: integer dimensions must be >= 0 and "
              "order < INT_MAX");
        }
        return tvb::detail::resolve_feature_layout(
            name, order, n_sp_eff, n_pairs_eff, ns_eff, ng, max_welch_nfreq,
            max_welch_nsel, stft_n_f_tok, max_stft_tokens, d_tok);
      },
      nb::arg("name"), nb::arg("order") = 4, nb::arg("n_sp_eff") = 1,
      nb::arg("n_pairs_eff") = size_t{0}, nb::arg("ns_eff") = size_t{1},
      nb::arg("ng") = size_t{1}, nb::arg("max_welch_nfreq") = 0,
      nb::arg("max_welch_nsel") = 0, nb::arg("stft_n_f_tok") = 0,
      nb::arg("max_stft_tokens") = 0, nb::arg("d_tok") = 0);

  nb::enum_<tvb::SpatialReduction>(m, "SpatialReduction")
      .value("None", tvb::SpatialReduction::None)
      .value("Mean", tvb::SpatialReduction::Mean)
      .value("MeanStd", tvb::SpatialReduction::MeanStd)
      .value("RoiSubset", tvb::SpatialReduction::RoiSubset);

  auto parse_spatial_reduction = [](nb::handle h) -> tvb::SpatialReduction {
    if (h.is_none()) return tvb::SpatialReduction::None;
    tvb::SpatialReduction sr{};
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
        return tvb::SpatialReduction::None;
      }
      if (s == "mean" || s == "region_mean" || s == "regionmean" || s == "1" ||
          s == "spatialreduction.mean") {
        return tvb::SpatialReduction::Mean;
      }
      if (s == "mean_std" || s == "region_mean_std" || s == "regionmeanstd" ||
          s == "2" || s == "spatialreduction.meanstd") {
        return tvb::SpatialReduction::MeanStd;
      }
      if (s == "roi_subset" || s == "roisubset" || s == "3" ||
          s == "spatialreduction.roisubset") {
        return tvb::SpatialReduction::RoiSubset;
      }
    }
    throw std::invalid_argument(
        "spatial_reduction must be None, 'mean', 'mean_std', 'roi_subset', or "
        "SpatialReduction enum");
  };

  auto parse_windows_ms =
      [](nb::handle h) -> std::vector<std::pair<double, double>> {
    std::vector<std::pair<double, double>> out;
    if (h.is_none()) return out;
    if (is_0d_ndarray(h) || !is_non_string_sequence(h)) {
      throw std::invalid_argument("windows_ms must be a sequence of (start, end)");
    }
    nb::sequence seq = nb::borrow<nb::sequence>(h);
    out.reserve(nb::len(seq));
    for (nb::handle item : seq) {
      if (is_0d_ndarray(item) || !is_non_string_sequence(item) ||
          nb::len(item) != 2) {
        throw std::invalid_argument(
            "each window in windows_ms must be a 2-element (start, end) pair");
      }
      nb::sequence pair = nb::borrow<nb::sequence>(item);
      out.emplace_back(parse_window_endpoint(pair[0]),
                       parse_window_endpoint(pair[1]));
    }
    return out;
  };

  nb::class_<tvb::FeatureParams>(m, "FeatureParams")
      .def(
          "__init__",
          [parse_spatial_reduction, parse_windows_ms](
              tvb::FeatureParams *self, double fs, int bins, int order,
              bool has_band, double lo, double hi, double burn_in_ms,
              nb::object windows_ms, double peak_threshold,
              double peak_min_distance_ms, nb::object sc_tril,
              int fcd_win_samples, int fcd_step_samples, int stft_win_samples,
              int stft_hop_samples, double stft_f_max_hz,
              double fc_shrinkage, int welch_nperseg, int welch_noverlap,
              bool welch_log, double soft_peak_temp,
              nb::object spatial_reduction, nb::object roi_indices) {
            tvb::FeatureParams tmp;
            tmp.fs = fs;
            tmp.bins = bins;
            tmp.order = order;
            tmp.has_band = has_band;
            tmp.lo = lo;
            tmp.hi = hi;
            tmp.burn_in_ms = burn_in_ms;
            tmp.windows_ms = parse_windows_ms(windows_ms);
            tmp.peak_threshold = peak_threshold;
            tmp.peak_min_distance_ms = peak_min_distance_ms;
            if (!sc_tril.is_none()) tmp.sc_tril = to_double_vec(sc_tril);
            tmp.fcd_win_samples = fcd_win_samples;
            tmp.fcd_step_samples = fcd_step_samples;
            tmp.stft_win_samples = stft_win_samples;
            tmp.stft_hop_samples = stft_hop_samples;
            tmp.stft_f_max_hz = stft_f_max_hz;
            tmp.fc_shrinkage = fc_shrinkage;
            tmp.welch_nperseg = welch_nperseg;
            tmp.welch_noverlap = welch_noverlap;
            tmp.welch_log = welch_log;
            tmp.soft_peak_temp = soft_peak_temp;
            tmp.spatial_reduction = parse_spatial_reduction(spatial_reduction);
            if (!roi_indices.is_none()) {
              tmp.roi_indices = to_integer_vec<int32_t>(roi_indices);
            }
            tvb::validate_feature_params(tmp);
            new (self) tvb::FeatureParams(std::move(tmp));
          },
          nb::arg("fs") = 1.0, nb::arg("bins") = 20, nb::arg("order") = 4,
          nb::arg("has_band") = false, nb::arg("lo") = 0.0, nb::arg("hi") = 0.0,
          nb::arg("burn_in_ms") = 0.0, nb::arg("windows_ms") = nb::none(),
          nb::arg("peak_threshold") = 0.0,
          nb::arg("peak_min_distance_ms") = 10.0, nb::arg("sc_tril") = nb::none(),
          nb::arg("fcd_win_samples") = 10, nb::arg("fcd_step_samples") = 2,
          nb::arg("stft_win_samples") = 64, nb::arg("stft_hop_samples") = 32,
          nb::arg("stft_f_max_hz") = 60.0,
          nb::arg("fc_shrinkage") = 0.05,
          nb::arg("welch_nperseg") = 256,
          nb::arg("welch_noverlap") = -1,
          nb::arg("welch_log") = false,
          nb::arg("soft_peak_temp") = 1.0,
          nb::arg("spatial_reduction") = nb::none(),
          nb::arg("roi_indices") = nb::none())
      .def_rw("fs", &tvb::FeatureParams::fs)
      .def_rw("bins", &tvb::FeatureParams::bins)
      .def_rw("order", &tvb::FeatureParams::order)
      .def_rw("has_band", &tvb::FeatureParams::has_band)
      .def_rw("lo", &tvb::FeatureParams::lo)
      .def_rw("hi", &tvb::FeatureParams::hi)
      .def_rw("burn_in_ms", &tvb::FeatureParams::burn_in_ms)
      .def_prop_rw(
          "windows_ms",
          [](const tvb::FeatureParams &p) {
            nb::list lst;
            for (const auto &w : p.windows_ms) {
              lst.append(nb::make_tuple(w.first, w.second));
            }
            return lst;
          },
          [parse_windows_ms](tvb::FeatureParams &p, nb::handle v) {
            p.windows_ms = parse_windows_ms(v);
          })
      .def_rw("peak_threshold", &tvb::FeatureParams::peak_threshold)
      .def_rw("peak_min_distance_ms",
              &tvb::FeatureParams::peak_min_distance_ms)
      .def_prop_rw(
          "sc_tril", [](const tvb::FeatureParams &p) { return p.sc_tril; },
          [](tvb::FeatureParams &p, nb::handle v) {
            p.sc_tril = v.is_none() ? std::vector<double>{} : to_double_vec(v);
          })
      .def_rw("fcd_win_samples", &tvb::FeatureParams::fcd_win_samples)
      .def_rw("fcd_step_samples", &tvb::FeatureParams::fcd_step_samples)
      .def_rw("stft_win_samples", &tvb::FeatureParams::stft_win_samples)
      .def_rw("stft_hop_samples", &tvb::FeatureParams::stft_hop_samples)
      .def_rw("stft_f_max_hz", &tvb::FeatureParams::stft_f_max_hz)
      .def_rw("fc_shrinkage", &tvb::FeatureParams::fc_shrinkage)
      .def_rw("welch_nperseg", &tvb::FeatureParams::welch_nperseg)
      .def_rw("welch_noverlap", &tvb::FeatureParams::welch_noverlap)
      .def_rw("welch_log", &tvb::FeatureParams::welch_log)
      .def_rw("soft_peak_temp", &tvb::FeatureParams::soft_peak_temp)
      .def_prop_rw(
          "spatial_reduction",
          [](const tvb::FeatureParams &p) { return p.spatial_reduction; },
          [parse_spatial_reduction](tvb::FeatureParams &p, nb::handle v) {
            p.spatial_reduction = parse_spatial_reduction(v);
          })
      .def_prop_rw(
          "roi_indices",
          [](const tvb::FeatureParams &p) { return p.roi_indices; },
          [](tvb::FeatureParams &p, nb::handle v) {
            p.roi_indices =
                v.is_none() ? std::vector<int32_t>{} : to_integer_vec<int32_t>(v);
          })
      .def_static(
          "from_options",
          [parse_spatial_reduction, parse_windows_ms](
              nb::object options, nb::object features) -> tvb::FeatureParams {
            bool needs_fs = false;
            std::vector<std::string> feat_strs;
            bool all_strs = true;
            if (!features.is_none()) {
              if (nb::isinstance<nb::str>(features)) {
                feat_strs.push_back(nb::cast<std::string>(features));
              } else {
                for (nb::handle item : features) {
                  if (nb::isinstance<nb::str>(item)) {
                    feat_strs.push_back(nb::cast<std::string>(item));
                  } else {
                    all_strs = false;
                  }
                }
              }
              for (const std::string &fn : feat_strs) {
                const FeatureSpec *sp = FeatureRegistry::instance().find(fn);
                if (sp != nullptr && sp->requires_fs) {
                  needs_fs = true;
                  break;
                }
                const std::string canon =
                    FeatureRegistry::instance().canonicalize(fn);
                const FeatureSpec *sp_c =
                    FeatureRegistry::instance().find(canon);
                if (sp_c != nullptr && sp_c->requires_fs) {
                  needs_fs = true;
                  break;
                }
              }
            }

            if (options.is_none()) {
              tvb::FeatureParams tmp;
              tvb::validate_feature_params(tmp);
              return tmp;
            }
            if (nb::isinstance<tvb::FeatureParams>(options)) {
              tvb::FeatureParams tmp = nb::cast<tvb::FeatureParams>(options);
              if (needs_fs && (!std::isfinite(tmp.fs) || tmp.fs <= 0.0)) {
                throw std::invalid_argument(
                    "fs must be finite and > 0 for spectral/coherence features");
              }
              tvb::validate_feature_params(tmp);
              return tmp;
            }

            auto is_mapping_obj = [](nb::handle h) -> bool {
              if (nb::isinstance<nb::dict>(h)) return true;
              nb::object mapping_cls =
                  nb::module_::import_("collections.abc").attr("Mapping");
              const int r = PyObject_IsInstance(h.ptr(), mapping_cls.ptr());
              if (r < 0) throw nb::python_error();
              return r != 0;
            };
            if (!is_mapping_obj(options)) {
              throw nb::type_error(
                  "options must be a mapping, FeatureParams, or None");
            }

            auto get_opt = [&](const char *key) -> nb::object {
              nb::object py_key = nb::str(key);
              if (nb::isinstance<nb::dict>(options)) {
                nb::dict d = nb::borrow<nb::dict>(options);
                return d.get(py_key, nb::none());
              }
              return options.attr("get")(py_key, nb::none());
            };

            auto py_to_double = [](nb::handle h) -> double {
              double v = 0.0;
              if (!nb::isinstance<nb::bool_>(h) && nb::try_cast<double>(h, v)) {
                return v;
              }
              nb::object float_fn = nb::builtins()["float"];
              return nb::cast<double>(float_fn(h));
            };

            auto py_to_int = [](nb::handle h) -> int {
              int v = 0;
              if (!nb::isinstance<nb::bool_>(h) && nb::try_cast<int>(h, v)) {
                return v;
              }
              nb::object int_fn = nb::builtins()["int"];
              return nb::cast<int>(int_fn(h));
            };

            auto py_to_bool = [](nb::handle h) -> bool {
              bool v = false;
              if (nb::try_cast<bool>(h, v)) return v;
              const int r = PyObject_IsTrue(h.ptr());
              if (r < 0) throw nb::python_error();
              return r != 0;
            };

            auto numeric_equal = [](double a, double b) -> bool {
              if (std::isfinite(a) && std::isfinite(b)) {
                return std::abs(a - b) <= 1e-12;
              }
              return a == b;
            };

            auto resolve_pair_double = [&](const char *canon_key,
                                           const char *alias_key,
                                           double default_val) -> double {
              nb::object c_raw = get_opt(canon_key);
              nb::object a_raw = get_opt(alias_key);
              const bool has_c = !c_raw.is_none();
              const bool has_a = !a_raw.is_none();
              if (has_c && has_a) {
                const double c_val = py_to_double(c_raw);
                const double a_val = py_to_double(a_raw);
                if (!numeric_equal(c_val, a_val)) {
                  throw std::invalid_argument(
                      std::string("Conflicting feature options: ") + canon_key +
                      " vs " + alias_key);
                }
                return c_val;
              }
              if (has_c) return py_to_double(c_raw);
              if (has_a) return py_to_double(a_raw);
              return default_val;
            };

            auto resolve_pair_int = [&](const char *canon_key,
                                        const char *alias_key,
                                        int default_val) -> int {
              nb::object c_raw = get_opt(canon_key);
              nb::object a_raw = get_opt(alias_key);
              const bool has_c = !c_raw.is_none();
              const bool has_a = !a_raw.is_none();
              if (has_c && has_a) {
                const int c_val = py_to_int(c_raw);
                const int a_val = py_to_int(a_raw);
                if (c_val != a_val) {
                  throw std::invalid_argument(
                      std::string("Conflicting feature options: ") + canon_key +
                      " vs " + alias_key);
                }
                return c_val;
              }
              if (has_c) return py_to_int(c_raw);
              if (has_a) return py_to_int(a_raw);
              return default_val;
            };

            auto resolve_pair_bool = [&](const char *canon_key,
                                         const char *alias_key,
                                         bool default_val) -> bool {
              nb::object c_raw = get_opt(canon_key);
              nb::object a_raw = get_opt(alias_key);
              const bool has_c = !c_raw.is_none();
              const bool has_a = !a_raw.is_none();
              if (has_c && has_a) {
                const bool c_val = py_to_bool(c_raw);
                const bool a_val = py_to_bool(a_raw);
                if (c_val != a_val) {
                  throw std::invalid_argument(
                      std::string("Conflicting feature options: ") + canon_key +
                      " vs " + alias_key);
                }
                return c_val;
              }
              if (has_c) return py_to_bool(c_raw);
              if (has_a) return py_to_bool(a_raw);
              return default_val;
            };

            tvb::FeatureParams tmp;

            // band=(lo, hi) -> lo, hi
            bool has_lo = false;
            double lo_val = 0.0;
            bool has_hi = false;
            double hi_val = 0.0;
            nb::object lo_raw = get_opt("lo");
            if (!lo_raw.is_none()) {
              lo_val = py_to_double(lo_raw);
              has_lo = true;
            }
            nb::object hi_raw = get_opt("hi");
            if (!hi_raw.is_none()) {
              hi_val = py_to_double(hi_raw);
              has_hi = true;
            }
            nb::object band_raw = get_opt("band");
            if (!band_raw.is_none()) {
              if (nb::isinstance<nb::str>(band_raw) ||
                  nb::isinstance<nb::bytes>(band_raw) ||
                  nb::isinstance<nb::bytearray>(band_raw)) {
                throw std::invalid_argument(
                    "band option must be a 2-tuple (lo, hi)");
              }
              PyObject *raw_it = PyObject_GetIter(band_raw.ptr());
              if (raw_it == nullptr) {
                if (PyErr_ExceptionMatches(PyExc_TypeError)) {
                  PyErr_Clear();
                  throw std::invalid_argument(
                      "band option must be a 2-tuple (lo, hi)");
                }
                throw nb::python_error();
              }
              nb::iterator it = nb::steal<nb::iterator>(raw_it);
              std::vector<nb::object> band_seq;
              while (it != nb::iterator::sentinel()) {
                band_seq.push_back(nb::borrow<nb::object>(*it));
                ++it;
                if (band_seq.size() > 2u) break;
              }
              if (band_seq.size() != 2u) {
                throw std::invalid_argument(
                    "band option must be a 2-tuple (lo, hi)");
              }
              const double b_lo = py_to_double(band_seq[0]);
              const double b_hi = py_to_double(band_seq[1]);
              if (has_lo) {
                if (!numeric_equal(lo_val, b_lo)) {
                  throw std::invalid_argument(
                      "Conflicting feature options: band[0] vs lo");
                }
              } else {
                lo_val = b_lo;
                has_lo = true;
              }
              if (has_hi) {
                if (!numeric_equal(hi_val, b_hi)) {
                  throw std::invalid_argument(
                      "Conflicting feature options: band[1] vs hi");
                }
              } else {
                hi_val = b_hi;
                has_hi = true;
              }
            }
            nb::object has_band_raw = get_opt("has_band");
            if (!has_band_raw.is_none()) {
              const bool hb = py_to_bool(has_band_raw);
              if (hb && !(has_lo && has_hi)) {
                throw std::invalid_argument(
                    "FeatureParams.from_options: has_band=True requires both "
                    "lo and hi bounds");
              }
              tmp.has_band = hb;
            } else {
              tmp.has_band = (has_lo && has_hi);
            }
            tmp.lo = has_lo ? lo_val : 0.0;
            tmp.hi = has_hi ? hi_val : 0.0;

            // Paired aliases
            tmp.fc_shrinkage = resolve_pair_double(
                "fc_shrinkage", "shrinkage", kDefaultFcShrinkage);
            tmp.welch_nperseg = resolve_pair_int(
                "welch_nperseg", "nperseg", kDefaultWelchNperseg);
            tmp.welch_noverlap = resolve_pair_int(
                "welch_noverlap", "noverlap", kDefaultWelchNoverlap);
            tmp.welch_log = resolve_pair_bool(
                "welch_log", "log_psd", kDefaultWelchLog);

            bool is_surrogates = false;
            nb::object feat_opt = get_opt("feature");
            if (!feat_opt.is_none() && nb::isinstance<nb::str>(feat_opt) &&
                nb::cast<std::string>(feat_opt) == "surrogates") {
              is_surrogates = true;
            }
            if (!is_surrogates && all_strs && feat_strs.size() == 1u &&
                feat_strs[0] == "surrogates") {
              is_surrogates = true;
            }
            if (is_surrogates) {
              nb::object spt_raw = get_opt("soft_peak_temp");
              tmp.soft_peak_temp = spt_raw.is_none()
                                       ? kDefaultSoftPeakTemp
                                       : py_to_double(spt_raw);
            } else {
              tmp.soft_peak_temp = resolve_pair_double(
                  "soft_peak_temp", "temp", kDefaultSoftPeakTemp);
            }

            tmp.fcd_win_samples = resolve_pair_int(
                "fcd_win_samples", "window_len", kDefaultFcdWinSamples);
            tmp.fcd_step_samples = resolve_pair_int(
                "fcd_step_samples", "window_step", kDefaultFcdStepSamples);

            // Remaining scalar / vector / enum fields
            nb::object fs_raw = get_opt("fs");
            if (!fs_raw.is_none()) {
              if (is_mapping_obj(fs_raw)) {
                double sole_fs = 1.0;
                size_t count = 0u;
                nb::object items = fs_raw.attr("items")();
                for (nb::handle kv : items) {
                  nb::sequence pair = nb::borrow<nb::sequence>(kv);
                  const double fval = py_to_double(pair[1]);
                  if (needs_fs && (!std::isfinite(fval) || fval <= 0.0)) {
                    throw std::invalid_argument(
                        "fs must be finite and > 0 for spectral/coherence "
                        "features");
                  }
                  if (count == 0u) sole_fs = fval;
                  ++count;
                }
                if (count != 1u) {
                  throw std::invalid_argument(
                      "FeatureParams.from_options: fs mapping must contain "
                      "exactly one entry (resolve per-monitor fs before "
                      "constructing FeatureParams)");
                }
                tmp.fs = sole_fs;
              } else {
                const double fs_val = py_to_double(fs_raw);
                if (needs_fs && (!std::isfinite(fs_val) || fs_val <= 0.0)) {
                  throw std::invalid_argument(
                      "fs must be finite and > 0 for spectral/coherence "
                      "features");
                }
                tmp.fs = fs_val;
              }
            }

            nb::object bins_raw = get_opt("bins");
            if (!bins_raw.is_none()) tmp.bins = py_to_int(bins_raw);

            nb::object order_raw = get_opt("order");
            if (!order_raw.is_none()) tmp.order = py_to_int(order_raw);

            nb::object burn_raw = get_opt("burn_in_ms");
            if (!burn_raw.is_none()) tmp.burn_in_ms = py_to_double(burn_raw);

            nb::object win_raw = get_opt("windows_ms");
            if (!win_raw.is_none()) tmp.windows_ms = parse_windows_ms(win_raw);

            nb::object pt_raw = get_opt("peak_threshold");
            if (!pt_raw.is_none()) tmp.peak_threshold = py_to_double(pt_raw);

            nb::object pmd_raw = get_opt("peak_min_distance_ms");
            if (!pmd_raw.is_none()) {
              tmp.peak_min_distance_ms = py_to_double(pmd_raw);
            }

            nb::object sc_raw = get_opt("sc_tril");
            if (!sc_raw.is_none()) tmp.sc_tril = to_double_vec(sc_raw);

            nb::object sw_raw = get_opt("stft_win_samples");
            if (!sw_raw.is_none()) tmp.stft_win_samples = py_to_int(sw_raw);

            nb::object sh_raw = get_opt("stft_hop_samples");
            if (!sh_raw.is_none()) tmp.stft_hop_samples = py_to_int(sh_raw);

            nb::object sfm_raw = get_opt("stft_f_max_hz");
            if (!sfm_raw.is_none()) tmp.stft_f_max_hz = py_to_double(sfm_raw);

            tmp.spatial_reduction =
                parse_spatial_reduction(get_opt("spatial_reduction"));

            nb::object roi_raw = get_opt("roi_indices");
            if (!roi_raw.is_none()) {
              tmp.roi_indices = to_integer_vec<int32_t>(roi_raw);
            }

            tvb::validate_feature_params(tmp);
            return tmp;
          },
          nb::arg("options") = nb::none(), nb::arg("features") = nb::none());

  nb::class_<SweepConfig>(m, "SweepConfig")
      .def(
          "__init__",
          [](SweepConfig *self, int n_sweep, int width, int n_threads,
             int n_steps, bool retain_traces, bool shared_noise, nb::object seed,
             nb::object feature_names, nb::object feature_params,
             int feature_monitor_idx, nb::object overrides,
             nb::object initial_states, size_t worker_scratch_budget_bytes,
             nb::object feature_monitor_indices, nb::object row_seeds,
             nb::object has_seed, nb::object device, bool device_explicit,
             int64_t feature_t_start, int64_t feature_t_end) {
            SweepConfig tmp;
            tmp.n_sweep = n_sweep;
            tmp.width = width;
            tmp.n_threads = n_threads;
            tmp.n_steps = n_steps;
            tmp.retain_traces = retain_traces;
            tmp.shared_noise = shared_noise;
            if (!seed.is_none()) {
              tmp.seed = nb::cast<uint64_t>(seed);
              tmp.has_seed = true;
            }
            if (!has_seed.is_none()) {
              tmp.has_seed = nb::cast<bool>(has_seed);
            }
            tmp.row_seeds = to_u64_vec(row_seeds);
            tmp.feature_names = to_str_vec(feature_names);
            if (!feature_params.is_none()) {
              tmp.feature_params = nb::cast<tvb::FeatureParams>(feature_params);
            }
            tmp.feature_monitor_idx = feature_monitor_idx;
            tmp.feature_monitor_indices = to_int_vec(feature_monitor_indices);
            tmp.overrides = to_obj_vec<SweepOverrideSpec>(overrides);
            tmp.initial_states = to_float_vec_list(initial_states);
            tmp.worker_scratch_budget_bytes = worker_scratch_budget_bytes;
            if (!device.is_none()) {
              tmp.device = nb::cast<std::string>(device);
              tmp.device_explicit = true;
            }
            if (device_explicit) {
              tmp.device_explicit = true;
            }
            tmp.feature_t_start = feature_t_start;
            tmp.feature_t_end = feature_t_end;
            new (self) SweepConfig(std::move(tmp));
          },
          nb::arg("n_sweep") = 1, nb::arg("width") = 8,
          nb::arg("n_threads") = 0, nb::arg("n_steps") = 0,
          nb::arg("retain_traces") = true, nb::arg("shared_noise") = false,
          nb::arg("seed") = nb::none(), nb::arg("feature_names") = nb::none(),
          nb::arg("feature_params") = nb::none(),
          nb::arg("feature_monitor_idx") = 0, nb::arg("overrides") = nb::none(),
          nb::arg("initial_states") = nb::none(),
          nb::arg("worker_scratch_budget_bytes") =
              size_t{64ull * 1024ull * 1024ull},
          nb::arg("feature_monitor_indices") = nb::none(),
          nb::arg("row_seeds") = nb::none(), nb::arg("has_seed") = nb::none(),
          nb::arg("device") = nb::none(), nb::arg("device_explicit") = false,
          nb::arg("feature_t_start") = 0, nb::arg("feature_t_end") = -1)
      .def_rw("n_sweep", &SweepConfig::n_sweep)
      .def_rw("width", &SweepConfig::width)
      .def_rw("n_threads", &SweepConfig::n_threads)
      .def_rw("n_steps", &SweepConfig::n_steps)
      .def_rw("retain_traces", &SweepConfig::retain_traces)
      .def_rw("shared_noise", &SweepConfig::shared_noise)
      .def_prop_rw(
          "seed", [](const SweepConfig &cfg) { return cfg.seed; },
          [](SweepConfig &cfg, uint64_t v) {
            cfg.seed = v;
            cfg.has_seed = true;
          })
      .def_rw("has_seed", &SweepConfig::has_seed)
      .def_prop_rw(
          "row_seeds", [](const SweepConfig &cfg) { return cfg.row_seeds; },
          [](SweepConfig &cfg, nb::handle v) { cfg.row_seeds = to_u64_vec(v); })
      .def_prop_rw(
          "feature_names",
          [](const SweepConfig &cfg) { return cfg.feature_names; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.feature_names = to_str_vec(v);
          })
      .def_rw("feature_params", &SweepConfig::feature_params)
      .def_rw("feature_monitor_idx", &SweepConfig::feature_monitor_idx)
      .def_prop_rw(
          "feature_monitor_indices",
          [](const SweepConfig &cfg) { return cfg.feature_monitor_indices; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.feature_monitor_indices = to_int_vec(v);
          })
      .def_prop_rw(
          "overrides", [](const SweepConfig &cfg) { return cfg.overrides; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.overrides = to_obj_vec<SweepOverrideSpec>(v);
          })
      .def_prop_rw(
          "initial_states",
          [](const SweepConfig &cfg) { return cfg.initial_states; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.initial_states = to_float_vec_list(v);
          })
      .def_rw("worker_scratch_budget_bytes",
              &SweepConfig::worker_scratch_budget_bytes)
      .def_prop_rw(
          "device", [](const SweepConfig &cfg) -> nb::object {
            if (cfg.device.empty()) return nb::none();
            return nb::str(cfg.device.c_str());
          },
          [](SweepConfig &cfg, nb::handle v) {
            if (v.is_none()) {
              cfg.device.clear();
              cfg.device_explicit = false;
            } else {
              cfg.device = nb::cast<std::string>(v);
              cfg.device_explicit = true;
            }
          })
      .def_rw("device_explicit", &SweepConfig::device_explicit)
      .def_rw("feature_t_start", &SweepConfig::feature_t_start)
      .def_rw("feature_t_end", &SweepConfig::feature_t_end);

  nb::enum_<SweepDeviceKind>(m, "SweepDeviceKind")
      .value("CpuOpenMP", SweepDeviceKind::CpuOpenMP)
      .value("Vulkan", SweepDeviceKind::Vulkan)
      .value("Metal", SweepDeviceKind::Metal)
      .value("WebGPU", SweepDeviceKind::WebGPU);

  nb::class_<SweepDeviceInfo>(m, "SweepDeviceInfo")
      .def_ro("id", &SweepDeviceInfo::id)
      .def_ro("kind", &SweepDeviceInfo::kind)
      .def_ro("device_index", &SweepDeviceInfo::device_index)
      .def_ro("name", &SweepDeviceInfo::name)
      .def_ro("is_hardware_gpu", &SweepDeviceInfo::is_hardware_gpu)
      .def_ro("is_software_rasterizer", &SweepDeviceInfo::is_software_rasterizer)
      .def_ro("supports_fp64", &SweepDeviceInfo::supports_fp64)
      .def_ro("device_local_bytes", &SweepDeviceInfo::device_local_bytes)
      .def_ro("max_storage_buffer_range",
              &SweepDeviceInfo::max_storage_buffer_range)
      .def_ro("max_memory_alloc_size", &SweepDeviceInfo::max_memory_alloc_size)
      .def_ro("max_shared_memory_bytes",
              &SweepDeviceInfo::max_shared_memory_bytes)
      .def_prop_ro("max_workgroup_count",
                   [](const SweepDeviceInfo &d) {
                     return nb::make_tuple(d.max_workgroup_count[0],
                                           d.max_workgroup_count[1],
                                           d.max_workgroup_count[2]);
                   })
      .def_ro("subgroup_size", &SweepDeviceInfo::subgroup_size);

  m.def("available_devices", &available_sweep_devices);
  m.def("available_sweep_devices", &available_sweep_devices);
  m.def("has_vulkan", &has_vulkan_device);
  m.def("has_vulkan_device", &has_vulkan_device);
  m.def("has_hardware_gpu", &has_hardware_gpu_device);
  m.def("has_hardware_gpu_device", &has_hardware_gpu_device);
  m.def("has_metal", &has_metal_device);
  m.def("has_metal_device", &has_metal_device);
  m.def("has_webgpu", &has_webgpu_device);
  m.def("has_webgpu_device", &has_webgpu_device);
  m.def(
      "encode_crn_seed",
      [](uint64_t base_seed, int64_t n_replicates) -> uint64_t {
        if (n_replicates < 1 || n_replicates > 127) {
          throw std::invalid_argument(
              "n_replicates must be in [1, 127], got " +
              std::to_string(n_replicates));
        }
        return sweep_detail::kCrnSharedBit |
               (static_cast<uint64_t>(n_replicates) << 56) |
               (base_seed & 0x00FFFFFFFFFFFFFFull);
      },
      nb::arg("base_seed"), nb::arg("n_replicates") = 1);

  nb::object gpu_warn_cls;
  {
    PyObject *raw_warn = PyErr_NewException(
        "tvb.simulator.backend.cpp._cpp.ir.TvbGpuAvailableWarning",
        PyExc_UserWarning, nullptr);
    if (raw_warn == nullptr) {
      throw nb::python_error();
    }
    gpu_warn_cls = nb::steal(raw_warn);
    m.attr("TvbGpuAvailableWarning") = gpu_warn_cls;
  }

  auto features_vec_to_py_dict =
      [](const std::vector<SweepFeatureOutput> &fvec) -> nb::dict {
    nb::dict out;
    for (const SweepFeatureOutput &fo : fvec) {
      std::vector<size_t> shape;
      shape.push_back(static_cast<size_t>(fo.n_sweep));
      if (fo.has_windows) {
        shape.push_back(static_cast<size_t>(fo.n_windows));
      }
      if (fo.is_stft_tokens) {
        shape.push_back(static_cast<size_t>(fo.n_tokens));
        shape.push_back(static_cast<size_t>(fo.d_tok));
      } else if (fo.is_psd_raw) {
        shape.push_back(static_cast<size_t>(fo.n_voi));
        shape.push_back(static_cast<size_t>(fo.n_space));
        shape.push_back(static_cast<size_t>(fo.n_modes));
        shape.push_back(static_cast<size_t>(fo.n_freq));
      } else if (fo.is_multi_component) {
        shape.push_back(static_cast<size_t>(fo.n_components));
        shape.push_back(static_cast<size_t>(fo.n_voi));
        shape.push_back(static_cast<size_t>(fo.n_space));
        shape.push_back(static_cast<size_t>(fo.n_modes));
      } else {
        shape.push_back(static_cast<size_t>(fo.n_voi));
        shape.push_back(static_cast<size_t>(fo.n_space));
        shape.push_back(static_cast<size_t>(fo.n_modes));
      }
      auto arr = make_owned_array<double>(shape);
      if (!fo.data.empty()) {
        std::memcpy(arr.data(), fo.data.data(), fo.data.size() * sizeof(double));
      }
      out[nb::str(fo.name.c_str())] = arr;
    }
    return out;
  };

  nb::class_<SweepResult>(m, "SweepResult")
      .def_ro("n_sweep", &SweepResult::n_sweep)
      .def_ro("n_completed", &SweepResult::n_completed)
      .def_ro("width", &SweepResult::width)
      .def_ro("device_used", &SweepResult::device_used)
      .def_ro("device_name", &SweepResult::device_name)
      .def_ro("gpu_batch_size", &SweepResult::gpu_batch_size)
      .def_ro("gpu_hybrid_feature_readback",
              &SweepResult::gpu_hybrid_feature_readback)
      .def_ro("warn_gpu_available", &SweepResult::warn_gpu_available)
      .def_ro("gpu_ds64", &SweepResult::gpu_ds64)
      .def_ro("available_gpu_name", &SweepResult::available_gpu_name)
      .def_prop_ro(
          "monitor_outputs",
          [](const SweepResult &r) {
            nb::list res;
            for (const SweepMonitorOutput &mo : r.monitor_outputs) {
              auto t_arr =
                  make_owned_array<double>({static_cast<size_t>(mo.n_emit)});
              if (!mo.times.empty()) {
                std::memcpy(t_arr.data(), mo.times.data(),
                            mo.times.size() * sizeof(double));
              }
              auto d_arr =
                  mo.retained
                      ? make_owned_array<float>(
                            {static_cast<size_t>(mo.n_sweep),
                             static_cast<size_t>(mo.n_emit),
                             static_cast<size_t>(mo.n_voi),
                             static_cast<size_t>(mo.n_space),
                             static_cast<size_t>(mo.n_modes)})
                      : make_owned_array<float>(
                            {size_t{0}, size_t{0},
                             static_cast<size_t>(mo.n_voi),
                             static_cast<size_t>(mo.n_space),
                             static_cast<size_t>(mo.n_modes)});
              if (!mo.data.empty()) {
                std::memcpy(d_arr.data(), mo.data.data(),
                            mo.data.size() * sizeof(float));
              }
              res.append(nb::make_tuple(t_arr, d_arr));
            }
            return res;
          })
      .def_prop_ro(
          "features",
          [features_vec_to_py_dict](const SweepResult &r) {
            return features_vec_to_py_dict(r.features);
          })
      .def_prop_ro("feature_freqs",
                   [](const SweepResult &r) -> nb::object {
                     auto arr =
                         make_owned_array<double>({r.feature_freqs.size()});
                     if (!r.feature_freqs.empty()) {
                       std::memcpy(arr.data(), r.feature_freqs.data(),
                                   r.feature_freqs.size() * sizeof(double));
                     }
                     return nb::cast(arr, nb::rv_policy::move);
                   })
      .def_prop_ro(
          "monitor_features",
          [features_vec_to_py_dict](const SweepResult &r) {
            nb::list res;
            for (const auto &mf : r.monitor_features) {
              res.append(features_vec_to_py_dict(mf));
            }
            return res;
          })
      .def_prop_ro("monitor_feature_freqs", [](const SweepResult &r) {
        nb::list res;
        for (const auto &ff : r.monitor_feature_freqs) {
          auto arr = make_owned_array<double>({ff.size()});
          if (!ff.empty()) {
            std::memcpy(arr.data(), ff.data(), ff.size() * sizeof(double));
          }
          res.append(arr);
        }
        return res;
      })
      .def_prop_ro("had_non_finite",
                   [](const SweepResult &r) -> nb::object {
                     auto arr = make_owned_array<bool>(
                         {r.had_non_finite.size()});
                     bool *dst = arr.data();
                     for (size_t i = 0; i < r.had_non_finite.size(); ++i) {
                       dst[i] = (r.had_non_finite[i] != 0u);
                     }
                     return nb::cast(arr, nb::rv_policy::move);
                   })
      .def_prop_ro("stft_token_shape",
                   [](const SweepResult &r) {
                     return nb::make_tuple(r.stft_token_shape.first,
                                           r.stft_token_shape.second);
                   })
      .def_prop_ro("monitor_stft_token_shapes", [](const SweepResult &r) {
        nb::list res;
        for (const auto &sh : r.monitor_stft_token_shapes) {
          res.append(nb::make_tuple(sh.first, sh.second));
        }
        return res;
      });

  nb::class_<SweepCheckpoint>(m, "SweepCheckpoint")
      .def_ro("n_sweep", &SweepCheckpoint::n_sweep)
      .def_ro("n_completed", &SweepCheckpoint::n_completed)
      .def_ro("network_hash", &SweepCheckpoint::network_hash)
      .def_ro("plan_hash", &SweepCheckpoint::plan_hash)
      .def_ro("config_hash", &SweepCheckpoint::config_hash)
      .def_ro("sweep_experiment_hash", &SweepCheckpoint::sweep_experiment_hash)
      .def("to_bytes",
           [](const SweepCheckpoint &ckpt) {
             auto raw = ckpt.to_bytes();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return SweepCheckpoint::from_bytes(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));

  nb::class_<SweepRunner>(m, "SweepRunner")
      .def(
          "__init__",
          [gpu_warn_cls](SweepRunner *self,
                         std::shared_ptr<const CompiledNetwork> net,
                         std::shared_ptr<const MonitorPlan> plan,
                         SweepConfig cfg) {
            new (self)
                SweepRunner(std::move(net), std::move(plan), std::move(cfg));
            if (self->should_warn_gpu_available()) {
              PyObject *warn_cls = gpu_warn_cls.is_valid()
                                       ? gpu_warn_cls.ptr()
                                       : PyExc_UserWarning;
              const char *backend_label = "Vulkan";
              const char *device_hint = "vulkan";
              switch (self->available_gpu_kind()) {
                case SweepDeviceKind::Metal:
                  backend_label = "Metal";
                  device_hint = "metal";
                  break;
                case SweepDeviceKind::WebGPU:
                  backend_label = "WebGPU";
                  device_hint = "webgpu";
                  break;
                case SweepDeviceKind::Vulkan:
                case SweepDeviceKind::CpuOpenMP:
                default:
                  backend_label = "Vulkan";
                  device_hint = "vulkan";
                  break;
              }
              const std::string msg =
                  "Parameter sweep running on CPU ('cpu-openmp') by default, "
                  "while hardware GPU '" +
                  self->available_gpu_name() +
                  "' is available via " + backend_label + ". Pass device='" +
                  device_hint +
                  "' or device='auto' (or set TVB_SWEEP_DEVICE=auto) to run on "
                  "GPU, or device='cpu' to silence this warning.";
              if (PyErr_WarnEx(warn_cls, msg.c_str(), 2) < 0) {
                self->~SweepRunner();
                throw nb::python_error();
              }
            }
          },
          nb::arg("net"), nb::arg("plan") = nb::none(),
          nb::arg("config") = SweepConfig{})
      .def_prop_ro("config_hash", &SweepRunner::config_hash)
      .def_prop_ro("sweep_experiment_hash", &SweepRunner::sweep_experiment_hash)
      .def_prop_ro("device_used", &SweepRunner::device_used)
      .def_prop_ro("device_name", &SweepRunner::device_name)
      .def(
          "run",
          [](SweepRunner &self) -> SweepResult {
            auto check_sig = []() {
              nb::gil_scoped_acquire gil;
              if (PyErr_CheckSignals() != 0) {
                throw nb::python_error();
              }
            };
            nb::gil_scoped_release nogil;
            return self.run(check_sig);
          })
      .def(
          "run_groups",
          [](SweepRunner &self, int max_groups) -> int {
            auto check_sig = []() {
              nb::gil_scoped_acquire gil;
              if (PyErr_CheckSignals() != 0) {
                throw nb::python_error();
              }
            };
            nb::gil_scoped_release nogil;
            return self.run_groups(max_groups, check_sig);
          },
          nb::arg("max_groups") = 1)
      .def("reset", &SweepRunner::reset)
      .def("is_done", &SweepRunner::is_done)
      .def("result", &SweepRunner::result)
      .def("snapshot", &SweepRunner::snapshot)
      .def("restore", &SweepRunner::restore, nb::arg("ckpt"));

  m.def(
      "run_gpu_tape",
      [](const std::string &device,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> static_words,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> sim_init_words,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> mf_init_words,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> cmd_meta,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> pc_words,
         uint32_t sim_total_words, uint32_t mf_total_words,
         uint32_t out_total_words, uint32_t flags_total_words) -> nb::dict {
        if (cmd_meta.size() % 4u != 0u) {
          throw std::invalid_argument(
              "cmd_meta total length must be divisible by 4");
        }
        const size_t n_cmds = cmd_meta.size() / 4u;
        if (n_cmds == 0u) {
          throw std::invalid_argument(
              "run_gpu_tape: cmd_meta must contain at least 1 command");
        }
        if (pc_words.size() !=
            tvb::checked_mul_size(n_cmds, size_t{16u}, "run_gpu_tape: pc")) {
          throw std::invalid_argument(
              "pc_words total length must equal n_cmds * 16");
        }
        const uint32_t *meta_chk = cmd_meta.data();
        for (size_t i = 0u; i < n_cmds; ++i) {
          const uint32_t pid = meta_chk[i * 4u + 0u];
          if (pid >= gpu_sweep::kNumDlPipelines) {
            throw std::invalid_argument(
                "run_gpu_tape: command pid out of range [0, 19]: " +
                std::to_string(pid));
          }
        }
        if (static_cast<size_t>(sim_total_words) < sim_init_words.size()) {
          throw std::invalid_argument(
              "run_gpu_tape: sim_total_words < len(sim_init_words)");
        }
        if (static_cast<size_t>(mf_total_words) < mf_init_words.size()) {
          throw std::invalid_argument(
              "run_gpu_tape: mf_total_words < len(mf_init_words)");
        }

        const auto to_vec =
            [](nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> a) {
              std::vector<uint32_t> out;
              if (a.size() > 0u) {
                out.assign(a.data(), a.data() + a.size());
              }
              return out;
            };
        std::vector<uint32_t> st_vec = to_vec(static_words);
        std::vector<uint32_t> sim_vec = to_vec(sim_init_words);
        std::vector<uint32_t> mf_vec = to_vec(mf_init_words);

        SweepBackendSupport sup;
        sup.vulkan_supported = tvb::dl_vk::has_all_dl_spv();
        if (!sup.vulkan_supported) {
          sup.vulkan_reason = "DL SPIR-V shaders unavailable";
        }
        sup.vulkan_probe_diag = gpu_detail::cached_vulkan_probe().diagnostic;
        sup.metal_supported = tvb::dl_metal::has_all_dl_msl();
        if (!sup.metal_supported) {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
          sup.metal_reason = "DL Metal MSL shaders unavailable";
#else
          sup.metal_reason = "Apple Metal is only available on native macOS";
#endif
        }
        sup.webgpu_supported = tvb::ir::webgpu::is_webgpu_available();
        if (!sup.webgpu_supported) {
          sup.webgpu_reason = "WebGPU device unavailable";
        }
        sup.webgpu_probe_diag = tvb::ir::webgpu::probe_webgpu_diagnostic();

        const std::string eff_dev =
            device.empty() ? std::string("auto") : device;
        const std::vector<SweepDeviceInfo> devices = available_sweep_devices();
        const ResolvedSweepDevice resolved = resolve_sweep_device_from_list(
            devices, eff_dev, /*device_explicit_flag=*/true, sup);
        if (resolved.device.kind == SweepDeviceKind::CpuOpenMP) {
          throw std::runtime_error(
              "No GPU backend available for run_gpu_tape (device='" + eff_dev +
              "'); pass device='cpu' in dl.run_tape to use NumPy fallback.");
        }

        auto out_arr = tvb::make_owned_array<float>(
            {static_cast<size_t>(out_total_words)});
        float *out_ptr = out_arr.data();
        const uint32_t *meta_ptr = cmd_meta.data();
        const uint32_t *pc_ptr = pc_words.data();

        auto check_sig = []() {
          nb::gil_scoped_acquire gil;
          if (PyErr_CheckSignals() != 0) {
            throw nb::python_error();
          }
        };

        if (resolved.device.kind == SweepDeviceKind::WebGPU) {
          tvb::ir::webgpu::execute_webgpu_dl_tape(
              resolved, st_vec, sim_vec, mf_vec, meta_ptr, n_cmds, pc_ptr,
              sim_total_words, mf_total_words, out_total_words,
              flags_total_words, out_ptr, check_sig);
        } else {
          nb::gil_scoped_release nogil;
          if (resolved.device.kind == SweepDeviceKind::Metal) {
            tvb::ir::metal::execute_metal_dl_tape(
                resolved, st_vec, sim_vec, mf_vec, meta_ptr, n_cmds, pc_ptr,
                sim_total_words, mf_total_words, out_total_words,
                flags_total_words, out_ptr, check_sig);
          } else if (resolved.device.kind == SweepDeviceKind::Vulkan) {
            execute_vulkan_dl_tape(
                resolved, st_vec, sim_vec, mf_vec, meta_ptr, n_cmds, pc_ptr,
                sim_total_words, mf_total_words, out_total_words,
                flags_total_words, out_ptr, check_sig);
          }
        }

        nb::dict res;
        res["out"] = std::move(out_arr);
        res["device_used"] = resolved.device.id;
        res["device_name"] = resolved.device.name;
        return res;
      },
      nb::arg("device"), nb::arg("static_words"), nb::arg("sim_init_words"),
      nb::arg("mf_init_words"), nb::arg("cmd_meta"), nb::arg("pc_words"),
      nb::arg("sim_total_words"), nb::arg("mf_total_words"),
      nb::arg("out_total_words"), nb::arg("flags_total_words") = 16u);

  // -------------------------------------------------------------------------
  // Forward-Mode Dual Differentiation & Node/Surface Model Jacobians (M1 AD)
  // -------------------------------------------------------------------------

  auto resolve_model_info = [](nb::handle id_or_name) -> const ModelInfo * {
    const ModelRegistry &reg = ModelRegistry::instance();
    if (nb::isinstance<nb::str>(id_or_name)) {
      const std::string name = nb::cast<std::string>(id_or_name);
      const ModelInfo *mi = reg.find_by_name(name);
      if (mi != nullptr) return mi;
      if (name == "MontbrioPazoRoxinLegacy") {
        // Virtual id 0 has its own static descriptor fallback below.
        return nullptr;
      }
      throw std::invalid_argument("Unknown model name: " + name);
    }
    const int mid = nb::cast<int>(id_or_name);
    if (mid == 0) return nullptr;
    const ModelInfo *mi = reg.find_by_id(mid);
    if (mi == nullptr) {
      throw std::invalid_argument("Unknown model_id: " + std::to_string(mid));
    }
    return mi;
  };

  auto extract_model_dims =
      [resolve_model_info](nb::handle id_or_name, int &model_id_out,
                            int &n_svar_out, int &n_cvar_out, int &n_parm_out,
                            int &default_modes_out, int &n_lc_out,
                            std::vector<std::string> &parm_names_out) {
        const ModelInfo *mi = resolve_model_info(id_or_name);
        if (mi == nullptr) {
          model_id_out = 0;
          n_svar_out = 2;
          n_cvar_out = 2;
          n_parm_out = 7;
          default_modes_out = 1;
          n_lc_out = 0;
          parm_names_out = {"tau", "I", "Delta", "J", "eta", "cr", "cv"};
          return;
        }
        model_id_out = mi->id;
        n_svar_out = mi->n_svar;
        n_cvar_out = mi->n_cvar;
        n_parm_out = mi->n_parm;
        default_modes_out = std::max(1, mi->n_modes);
        n_lc_out = mi->n_lc_channels;
        parm_names_out = mi->parm_names;
      };

  auto normalize_dtype_f64 = [](const std::string &dt) -> bool {
    if (dt == "float32" || dt == "f32" || dt == "single") return false;
    if (dt == "float64" || dt == "f64" || dt == "double") return true;
    throw std::invalid_argument(
        "dtype must be 'float32' or 'float64', got '" + dt + "'");
  };

  auto parse_xcp = [](auto scalar_tag,
                      int model_id, int n_svar, int n_cvar, int n_parm,
                      int default_modes, int n_lc, nb::handle x_obj,
                      nb::handle c_obj, nb::handle p_obj,
                      nb::handle drv_obj, nb::handle lc_obj, int &n_node_out,
                      int &n_modes_out, auto &x_vec, auto &c_vec, auto &p_vec,
                      auto &drv_vec, auto &lc_vec, int &eff_n_cvar_out,
                      int &eff_n_parm_out) {
    using Scalar = decltype(scalar_tag);
    std::vector<size_t> x_shape;
    x_vec = to_fp_vec<Scalar>(x_obj, &x_shape);
    if (x_shape.size() < 2 || x_shape.size() > 3 ||
        x_shape[0] != static_cast<size_t>(n_svar)) {
      throw std::invalid_argument(
          "x must have shape (n_svar, n_nodes[, n_modes])");
    }
    n_node_out = static_cast<int>(x_shape[1]);
    n_modes_out =
        (x_shape.size() == 3) ? static_cast<int>(x_shape[2]) : default_modes;
    if (n_node_out <= 0 || n_modes_out <= 0) {
      throw std::invalid_argument("n_nodes and n_modes must be > 0");
    }
    if (x_vec.size() !=
        tvb::checked_mul_size(
            static_cast<size_t>(n_svar),
            tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                  static_cast<size_t>(n_modes_out),
                                  "parse_xcp: x"),
            "parse_xcp: x")) {
      throw std::invalid_argument("x flattened size mismatch");
    }

    eff_n_cvar_out = n_cvar;
    if (!c_obj.is_none()) {
      std::vector<size_t> c_shape;
      c_vec = to_fp_vec<Scalar>(c_obj, &c_shape);
      if (c_shape.size() == 2 && c_shape[1] == static_cast<size_t>(n_node_out) &&
          n_modes_out == 1) {
        eff_n_cvar_out = static_cast<int>(c_shape[0]);
      } else if (c_shape.size() == 3 &&
                 c_shape[1] == static_cast<size_t>(n_node_out) &&
                 c_shape[2] == static_cast<size_t>(n_modes_out)) {
        eff_n_cvar_out = static_cast<int>(c_shape[0]);
      } else {
        throw std::invalid_argument(
            "c must have shape (n_cvar, n_nodes[, n_modes])");
      }
      if (eff_n_cvar_out > n_cvar) {
        throw std::invalid_argument(
            "c leading dimension exceeds model n_cvar");
      }
      if (eff_n_cvar_out < n_cvar) {
        if (eff_n_cvar_out == 1 && n_cvar == 2) {
          c_vec.resize(
              tvb::checked_mul_size(
                  static_cast<size_t>(n_cvar),
                  tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                        static_cast<size_t>(n_modes_out),
                                        "parse_xcp: c"),
                  "parse_xcp: c"),
              Scalar(0));
          eff_n_cvar_out = n_cvar;
        } else {
          throw std::invalid_argument(
              "c leading dimension smaller than model n_cvar");
        }
      }
    } else {
      c_vec.assign(
          tvb::checked_mul_size(
              static_cast<size_t>(n_cvar),
              tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                    static_cast<size_t>(n_modes_out),
                                    "parse_xcp: c"),
              "parse_xcp: c"),
          Scalar(0));
    }

    eff_n_parm_out = n_parm;
    if (!p_obj.is_none()) {
      std::vector<size_t> p_shape;
      std::vector<Scalar> p_raw = to_fp_vec<Scalar>(p_obj, &p_shape);
      if (p_shape.size() == 1) {
        const size_t p_cols = p_shape[0];
        if (model_id == 0 && (p_cols == 6 || p_cols == 7)) {
          eff_n_parm_out = static_cast<int>(p_cols);
        } else if (p_cols != static_cast<size_t>(n_parm)) {
          throw std::invalid_argument("1D params length != n_parm");
        }
        p_vec.resize(tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                           p_cols, "parse_xcp: params"));
        for (int j = 0; j < n_node_out; ++j) {
          std::memcpy(p_vec.data() + static_cast<size_t>(j) * p_cols,
                      p_raw.data(), p_cols * sizeof(Scalar));
        }
      } else if (p_shape.size() == 2 &&
                 p_shape[0] == static_cast<size_t>(n_node_out)) {
        if (model_id == 0 && (p_shape[1] == 6 || p_shape[1] == 7)) {
          eff_n_parm_out = static_cast<int>(p_shape[1]);
        } else if (p_shape[1] != static_cast<size_t>(n_parm)) {
          throw std::invalid_argument("2D params column count != n_parm");
        }
        p_vec = std::move(p_raw);
      } else {
        throw std::invalid_argument(
            "params must have shape (n_parm,) or (n_nodes, n_parm)");
      }
    } else if (n_parm > 0) {
      throw std::invalid_argument(
          "params must not be None for models with n_parm > 0");
    } else {
      p_vec.clear();
    }

    const size_t req_drv = ad::expected_derived_size(model_id, n_modes_out);
    if (!drv_obj.is_none()) {
      drv_vec = to_fp_vec<Scalar>(drv_obj);
      if (req_drv > 0u && drv_vec.size() != req_drv) {
        throw std::invalid_argument(
            "derived size mismatch (expected " + std::to_string(req_drv) +
            ", got " + std::to_string(drv_vec.size()) + ")");
      }
    } else if (req_drv > 0u && !p_vec.empty()) {
      std::vector<double> p0(static_cast<size_t>(eff_n_parm_out));
      for (int k = 0; k < eff_n_parm_out; ++k) {
        p0[static_cast<size_t>(k)] =
            static_cast<double>(p_vec[static_cast<size_t>(k)]);
      }
      std::vector<double> drv_d(req_drv, 0.0);
      if (model_id == 120 && eff_n_parm_out >= 8 && (1500 % n_modes_out) == 0) {
        ad::recompute_rsfhn_derived<double>(p0.data(), n_modes_out, 1500, 1500,
                                            drv_d.data());
      } else if (model_id == 121 && eff_n_parm_out >= 12 &&
                 (1500 % n_modes_out) == 0) {
        ad::recompute_rshr_derived<double>(p0.data(), n_modes_out, 1500, 1500,
                                           true, drv_d.data());
      }
      drv_vec.resize(req_drv);
      for (size_t i = 0u; i < req_drv; ++i) {
        drv_vec[i] = static_cast<Scalar>(drv_d[i]);
      }
    } else {
      drv_vec.clear();
    }

    if (!lc_obj.is_none()) {
      if (n_lc <= 0) {
        throw std::invalid_argument("lc passed for model with n_lc_channels == 0");
      }
      std::vector<size_t> lc_shape;
      lc_vec = to_fp_vec<Scalar>(lc_obj, &lc_shape);
      const bool ok_lc_shape =
          (lc_shape.size() == 3 &&
           lc_shape[0] == static_cast<size_t>(n_lc) &&
           lc_shape[1] == static_cast<size_t>(n_node_out) &&
           lc_shape[2] == static_cast<size_t>(n_modes_out)) ||
          (lc_shape.size() == 2 && n_modes_out == 1 &&
           lc_shape[0] == static_cast<size_t>(n_lc) &&
           lc_shape[1] == static_cast<size_t>(n_node_out));
      if (!ok_lc_shape) {
        throw std::invalid_argument(
            "lc must have shape (n_lc_channels, n_nodes[, n_modes])");
      }
    } else if (n_lc > 0) {
      lc_vec.assign(
          tvb::checked_mul_size(
              static_cast<size_t>(n_lc),
              tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                    static_cast<size_t>(n_modes_out),
                                    "parse_xcp: lc"),
              "parse_xcp: lc"),
          Scalar(0));
    } else {
      lc_vec.clear();
    }
  };

  m.def(
      "is_discrete_param",
      [extract_model_dims](nb::handle id_or_name, const std::string &param) {
        int mid = 0, sv = 0, cv = 0, np = 0, dm = 1, nlc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, sv, cv, np, dm, nlc, pnames);
        return ad::is_discrete_param(mid, param);
      },
      nb::arg("model"), nb::arg("param"));

  m.def(
      "eval_model_jacobian",
      [extract_model_dims, normalize_dtype_f64, parse_xcp](
          nb::handle id_or_name, nb::handle x_obj, nb::object c_obj,
          nb::object p_obj, nb::object drv_obj, nb::object lc_obj,
          const std::string &wrt, const std::string &dtype,
          bool include_derived_jac, int rs_nu, int rs_nv,
          bool rs_corrected_d_p) -> nb::dict {
        int mid = 0, n_svar = 0, n_cvar = 0, n_parm = 0, def_modes = 1,
            n_lc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, n_svar, n_cvar, n_parm, def_modes,
                           n_lc, pnames);
        const bool use_f64 = normalize_dtype_f64(dtype);
        const bool want_all = (wrt == "all");
        const bool want_both = (wrt == "both");
        const bool want_x =
            want_all || want_both || (wrt == "state") || (wrt == "x");
        const bool want_c = want_all || (wrt == "coupling") || (wrt == "c");
        const bool want_p =
            want_all || want_both || (wrt == "params") || (wrt == "p");
        const bool want_lc = want_all || (wrt == "lc");
        if (!want_x && !want_c && !want_p && !want_lc) {
          throw std::invalid_argument(
              "wrt must be one of 'state', 'coupling', 'params', 'lc', "
              "'both', 'all'");
        }
        const bool coupled = ad::is_mode_coupled_model(mid);

        auto run_typed = [&](auto scalar_tag) -> nb::dict {
          using Scalar = decltype(scalar_tag);
          int nn = 0, nm = 1, eff_cv = n_cvar, eff_np = n_parm;
          std::vector<Scalar> xv, cv, pv, drvv, lcv;
          parse_xcp(Scalar{},
              mid, n_svar, n_cvar, n_parm, def_modes, n_lc, x_obj, c_obj,
              p_obj, drv_obj, lc_obj, nn, nm, xv, cv, pv, drvv, lcv, eff_cv,
              eff_np);
          ad::ModelJacobianResult<Scalar> res;
          {
            nb::gil_scoped_release nogil;
            res = ad::compute_model_jacobians<Scalar>(
                mid, nn, nm, n_svar, eff_cv, eff_np, n_lc, xv.data(),
                cv.empty() ? nullptr : cv.data(),
                pv.empty() ? nullptr : pv.data(),
                drvv.empty() ? nullptr : drvv.data(), drvv.size(),
                lcv.empty() ? nullptr : lcv.data(), want_x, want_c, want_p,
                want_lc && !lcv.empty(), &pnames, include_derived_jac, rs_nu,
                rs_nv, rs_corrected_d_p);
          }
          nb::dict out;
          auto dx_arr = make_owned_array<Scalar>(
              {static_cast<size_t>(n_svar), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          if (!res.dx.empty()) {
            std::memcpy(dx_arr.data(), res.dx.data(),
                        res.dx.size() * sizeof(Scalar));
          }
          out["dx"] = dx_arr;
          if (want_x) {
            const size_t flat_s =
                coupled ? tvb::checked_mul_size(static_cast<size_t>(n_svar),
                                                static_cast<size_t>(nm),
                                                "eval_model_jacobian: J_x")
                        : size_t{0};
            std::vector<size_t> shape =
                coupled
                    ? std::vector<size_t>{static_cast<size_t>(nn), flat_s,
                                          flat_s}
                    : std::vector<size_t>{static_cast<size_t>(nn),
                                          static_cast<size_t>(nm),
                                          static_cast<size_t>(n_svar),
                                          static_cast<size_t>(n_svar)};
            auto arr = make_owned_array<Scalar>(shape);
            if (!res.J_x.empty()) {
              std::memcpy(arr.data(), res.J_x.data(),
                          res.J_x.size() * sizeof(Scalar));
            }
            out["J_x"] = arr;
          }
          if (want_c) {
            const size_t flat_s =
                coupled ? tvb::checked_mul_size(static_cast<size_t>(n_svar),
                                                static_cast<size_t>(nm),
                                                "eval_model_jacobian: J_c")
                        : size_t{0};
            const size_t flat_c =
                coupled ? tvb::checked_mul_size(static_cast<size_t>(eff_cv),
                                                static_cast<size_t>(nm),
                                                "eval_model_jacobian: J_c")
                        : size_t{0};
            std::vector<size_t> shape =
                coupled
                    ? std::vector<size_t>{static_cast<size_t>(nn), flat_s,
                                          flat_c}
                    : std::vector<size_t>{static_cast<size_t>(nn),
                                          static_cast<size_t>(nm),
                                          static_cast<size_t>(n_svar),
                                          static_cast<size_t>(eff_cv)};
            auto arr = make_owned_array<Scalar>(shape);
            if (!res.J_c.empty()) {
              std::memcpy(arr.data(), res.J_c.data(),
                          res.J_c.size() * sizeof(Scalar));
            }
            out["J_c"] = arr;
          }
          if (want_p) {
            auto arr = make_owned_array<Scalar>(
                {static_cast<size_t>(nn), static_cast<size_t>(nm),
                 static_cast<size_t>(n_svar), static_cast<size_t>(eff_np)});
            if (!res.J_p.empty()) {
              std::memcpy(arr.data(), res.J_p.data(),
                          res.J_p.size() * sizeof(Scalar));
            }
            out["J_p"] = arr;
          }
          if (want_lc && n_lc > 0 && !lcv.empty()) {
            auto arr = make_owned_array<Scalar>(
                {static_cast<size_t>(nn), static_cast<size_t>(nm),
                 static_cast<size_t>(n_svar), static_cast<size_t>(n_lc)});
            if (!res.J_lc.empty()) {
              std::memcpy(arr.data(), res.J_lc.data(),
                          res.J_lc.size() * sizeof(Scalar));
            }
            out["J_lc"] = arr;
          }
          return out;
        };

        return use_f64 ? run_typed(double{}) : run_typed(float{});
      },
      nb::arg("model"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("derived") = nb::none(),
      nb::arg("lc") = nb::none(), nb::arg("wrt") = "state",
      nb::arg("dtype") = "float32",
      nb::arg("include_derived_jac") = true, nb::arg("rs_nu") = 1500,
      nb::arg("rs_nv") = 1500, nb::arg("rs_corrected_d_p") = true);

  m.def(
      "eval_model_jvp",
      [extract_model_dims, normalize_dtype_f64, parse_xcp](
          nb::handle id_or_name, nb::handle x_obj, nb::object c_obj,
          nb::object p_obj, nb::object tx_obj, nb::object tc_obj,
          nb::object tp_obj, nb::object drv_obj, nb::object t_drv_obj,
          nb::object lc_obj, nb::object tlc_obj, const std::string &dtype,
          bool include_derived_jac, int rs_nu, int rs_nv,
          bool rs_corrected_d_p) {
        int mid = 0, n_svar = 0, n_cvar = 0, n_parm = 0, def_modes = 1,
            n_lc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, n_svar, n_cvar, n_parm, def_modes,
                           n_lc, pnames);
        const bool use_f64 = normalize_dtype_f64(dtype);

        auto run_typed = [&](auto scalar_tag) {
          using Scalar = decltype(scalar_tag);
          int nn = 0, nm = 1, eff_cv = n_cvar, eff_np = n_parm;
          std::vector<Scalar> xv, cv, pv, drvv, lcv;
          parse_xcp(Scalar{},
              mid, n_svar, n_cvar, n_parm, def_modes, n_lc, x_obj, c_obj,
              p_obj, drv_obj, lc_obj, nn, nm, xv, cv, pv, drvv, lcv, eff_cv,
              eff_np);
          std::vector<Scalar> tx, tc, tlc;
          if (!tx_obj.is_none()) {
            std::vector<size_t> sh;
            tx = to_fp_vec<Scalar>(tx_obj, &sh);
            const bool ok_sh =
                (sh.size() == 3 && sh[0] == static_cast<size_t>(n_svar) &&
                 sh[1] == static_cast<size_t>(nn) &&
                 sh[2] == static_cast<size_t>(nm)) ||
                (sh.size() == 2 && nm == 1 &&
                 sh[0] == static_cast<size_t>(n_svar) &&
                 sh[1] == static_cast<size_t>(nn));
            if (!ok_sh || tx.size() != xv.size()) {
              throw std::invalid_argument("eval_model_jvp: tx shape/size mismatch");
            }
          }
          if (!tc_obj.is_none()) {
            std::vector<size_t> sh;
            tc = to_fp_vec<Scalar>(tc_obj, &sh);
            const bool two_d_ok = (sh.size() == 2 && nm == 1 &&
                                   sh[1] == static_cast<size_t>(nn));
            const bool three_d_ok = (sh.size() == 3 &&
                                     sh[1] == static_cast<size_t>(nn) &&
                                     sh[2] == static_cast<size_t>(nm));
            if (!two_d_ok && !three_d_ok) {
              throw std::invalid_argument("eval_model_jvp: tc shape mismatch");
            }
            if (static_cast<int>(sh[0]) < eff_cv &&
                sh[0] == 1 && eff_cv == 2) {
              tc.resize(cv.size(), Scalar(0));
            } else if (tc.size() != cv.size()) {
              throw std::invalid_argument("eval_model_jvp: tc size mismatch");
            }
          }
          std::vector<Scalar> tp;
          if (!tp_obj.is_none()) {
            std::vector<size_t> tp_shape;
            std::vector<Scalar> tp_raw = to_fp_vec<Scalar>(tp_obj, &tp_shape);
            if (tp_shape.size() == 1 &&
                tp_shape[0] == static_cast<size_t>(eff_np)) {
              tp.resize(static_cast<size_t>(nn) * tp_shape[0]);
              for (int j = 0; j < nn; ++j) {
                std::memcpy(tp.data() + static_cast<size_t>(j) * tp_shape[0],
                            tp_raw.data(), tp_shape[0] * sizeof(Scalar));
              }
            } else if (tp_shape.size() == 2 &&
                       tp_shape[0] == static_cast<size_t>(nn) &&
                       tp_shape[1] == static_cast<size_t>(eff_np)) {
              tp = std::move(tp_raw);
            } else {
              throw std::invalid_argument("eval_model_jvp: tp shape mismatch");
            }
          }
          std::vector<Scalar> t_drv = t_drv_obj.is_none()
                                          ? std::vector<Scalar>{}
                                          : to_fp_vec<Scalar>(t_drv_obj);
          if (!t_drv.empty() && t_drv.size() != drvv.size()) {
            throw std::invalid_argument(
                "eval_model_jvp: t_derived size mismatch");
          }
          if (!tlc_obj.is_none()) {
            if (n_lc <= 0) {
              throw std::invalid_argument(
                  "eval_model_jvp: tlc passed for model with n_lc_channels == 0");
            }
            std::vector<size_t> sh;
            tlc = to_fp_vec<Scalar>(tlc_obj, &sh);
            const bool ok_sh =
                (sh.size() == 3 && sh[0] == static_cast<size_t>(n_lc) &&
                 sh[1] == static_cast<size_t>(nn) &&
                 sh[2] == static_cast<size_t>(nm)) ||
                (sh.size() == 2 && nm == 1 &&
                 sh[0] == static_cast<size_t>(n_lc) &&
                 sh[1] == static_cast<size_t>(nn));
            if (!ok_sh || tlc.size() != lcv.size()) {
              throw std::invalid_argument("eval_model_jvp: tlc shape/size mismatch");
            }
          }

          const std::vector<size_t> out_shape = {
              static_cast<size_t>(n_svar), static_cast<size_t>(nn),
              static_cast<size_t>(nm)};
          auto dx_arr = make_owned_array<Scalar>(out_shape);
          auto tdx_arr = make_owned_array<Scalar>(out_shape);
          {
            nb::gil_scoped_release nogil;
            ad::eval_model_jvp<Scalar>(
                mid, nn, nm, n_svar, eff_cv, eff_np, n_lc, xv.data(),
                cv.empty() ? nullptr : cv.data(),
                pv.empty() ? nullptr : pv.data(),
                drvv.empty() ? nullptr : drvv.data(), drvv.size(),
                lcv.empty() ? nullptr : lcv.data(),
                tx.empty() ? nullptr : tx.data(),
                tc.empty() ? nullptr : tc.data(),
                tp.empty() ? nullptr : tp.data(),
                t_drv.empty() ? nullptr : t_drv.data(),
                tlc.empty() ? nullptr : tlc.data(), dx_arr.data(),
                tdx_arr.data(), &pnames, include_derived_jac, rs_nu, rs_nv,
                rs_corrected_d_p);
          }
          return nb::make_tuple(nb::cast(dx_arr, nb::rv_policy::move),
                                nb::cast(tdx_arr, nb::rv_policy::move));
        };

        return use_f64 ? run_typed(double{}) : run_typed(float{});
      },
      nb::arg("model"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("tx") = nb::none(),
      nb::arg("tc") = nb::none(), nb::arg("tp") = nb::none(),
      nb::arg("derived") = nb::none(), nb::arg("t_derived") = nb::none(),
      nb::arg("lc") = nb::none(), nb::arg("tlc") = nb::none(),
      nb::arg("dtype") = "float32",
      nb::arg("include_derived_jac") = true, nb::arg("rs_nu") = 1500,
      nb::arg("rs_nv") = 1500, nb::arg("rs_corrected_d_p") = true);

  m.def(
      "eval_model_vjp",
      [extract_model_dims, parse_xcp](
          nb::handle id_or_name, nb::handle x_obj, nb::object c_obj,
          nb::object p_obj, nb::handle adj_dx_obj, nb::object drv_obj,
          nb::object lc_obj, bool want_x, bool want_c, bool want_p,
          bool want_lc, bool want_derived) -> nb::dict {
        int mid = 0, n_svar = 0, n_cvar = 0, n_parm = 0, def_modes = 1,
            n_lc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, n_svar, n_cvar, n_parm, def_modes,
                           n_lc, pnames);
        int nn = 0, nm = 1, eff_cv = n_cvar, eff_np = n_parm;
        std::vector<float> xv, cv, pv, drvv, lcv;
        parse_xcp(float{},
            mid, n_svar, n_cvar, n_parm, def_modes, n_lc, x_obj, c_obj, p_obj,
            drv_obj, lc_obj, nn, nm, xv, cv, pv, drvv, lcv, eff_cv, eff_np);
        std::vector<size_t> adj_sh;
        std::vector<float> adj_dx = to_float_vec(adj_dx_obj, &adj_sh);
        const bool ok_adj =
            (adj_sh.size() == 3 && adj_sh[0] == static_cast<size_t>(n_svar) &&
             adj_sh[1] == static_cast<size_t>(nn) &&
             adj_sh[2] == static_cast<size_t>(nm)) ||
            (adj_sh.size() == 2 && nm == 1 &&
             adj_sh[0] == static_cast<size_t>(n_svar) &&
             adj_sh[1] == static_cast<size_t>(nn));
        if (!ok_adj || adj_dx.size() != xv.size()) {
          throw std::invalid_argument("eval_model_vjp: adj_dx shape/size mismatch");
        }
        std::vector<float> ax, ac, alc;
        std::vector<double> ap, adrv;
        if (want_x) ax.assign(xv.size(), 0.0f);
        if (want_c) ac.assign(cv.size(), 0.0f);
        if (want_p) ap.assign(pv.size(), 0.0);
        if (want_lc && n_lc > 0 && !lcv.empty()) alc.assign(lcv.size(), 0.0f);
        if (want_derived && !drvv.empty()) adrv.assign(drvv.size(), 0.0);
        {
          nb::gil_scoped_release nogil;
          ad::eval_model_vjp(
              mid, nn, nm, n_svar, eff_cv, eff_np, n_lc, xv.data(),
              cv.empty() ? nullptr : cv.data(),
              pv.empty() ? nullptr : pv.data(),
              drvv.empty() ? nullptr : drvv.data(), drvv.size(),
              lcv.empty() ? nullptr : lcv.data(), adj_dx.data(),
              want_x ? ax.data() : nullptr, want_c ? ac.data() : nullptr,
              want_p ? ap.data() : nullptr,
              (want_lc && !alc.empty()) ? alc.data() : nullptr, &pnames,
              (want_derived && !adrv.empty()) ? adrv.data() : nullptr);
        }
        nb::dict out;
        if (want_x) {
          auto arr = make_owned_array<float>(
              {static_cast<size_t>(n_svar), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          std::memcpy(arr.data(), ax.data(), ax.size() * sizeof(float));
          out["adj_x"] = arr;
        }
        if (want_c) {
          auto arr = make_owned_array<float>(
              {static_cast<size_t>(eff_cv), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          if (!ac.empty()) {
            std::memcpy(arr.data(), ac.data(), ac.size() * sizeof(float));
          }
          out["adj_c"] = arr;
        }
        if (want_p) {
          auto arr = make_owned_array<double>(
              {static_cast<size_t>(nn), static_cast<size_t>(eff_np)});
          if (!ap.empty()) {
            std::memcpy(arr.data(), ap.data(), ap.size() * sizeof(double));
          }
          out["adj_p"] = arr;
        }
        if (want_lc && !alc.empty()) {
          auto arr = make_owned_array<float>(
              {static_cast<size_t>(n_lc), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          std::memcpy(arr.data(), alc.data(), alc.size() * sizeof(float));
          out["adj_lc"] = arr;
        }
        if (want_derived && !adrv.empty()) {
          auto arr = make_owned_array<double>({adrv.size()});
          std::memcpy(arr.data(), adrv.data(), adrv.size() * sizeof(double));
          out["adj_derived"] = arr;
        }
        return out;
      },
      nb::arg("model"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("adj_dx"),
      nb::arg("derived") = nb::none(), nb::arg("lc") = nb::none(),
      nb::arg("want_x") = true, nb::arg("want_c") = true,
      nb::arg("want_p") = true, nb::arg("want_lc") = false,
      nb::arg("want_derived") = false);

  m.def(
      "eval_subnet_jvp",
      [](const CompiledNetwork &net, int subnet_idx, nb::handle x_obj,
                   nb::object c_obj, nb::object tx_obj, nb::object tc_obj,
                   nb::object tp_obj) {
        if (subnet_idx < 0 ||
            static_cast<size_t>(subnet_idx) >= net.subnets.size()) {
          throw std::out_of_range("eval_subnet_jvp: subnet_idx out of range");
        }
        const CompiledSubnet &sn =
            net.subnets[static_cast<size_t>(subnet_idx)];
        const size_t n_x = static_cast<size_t>(sn.n_svar) *
                           static_cast<size_t>(sn.n_nodes) *
                           static_cast<size_t>(sn.n_modes);
        const size_t n_c = static_cast<size_t>(sn.n_cvar) *
                           static_cast<size_t>(sn.n_nodes) *
                           static_cast<size_t>(sn.n_modes);
        std::vector<float> xv = to_float_vec(x_obj);
        if (xv.size() != n_x) {
          throw std::invalid_argument("eval_subnet_jvp: x size mismatch");
        }
        std::vector<float> cv =
            c_obj.is_none() ? std::vector<float>(n_c, 0.0f) : to_float_vec(c_obj);
        if (cv.size() != n_c) {
          throw std::invalid_argument("eval_subnet_jvp: c size mismatch");
        }
        std::vector<float> tx =
            tx_obj.is_none() ? std::vector<float>{} : to_float_vec(tx_obj);
        if (!tx_obj.is_none() && tx.size() != n_x) {
          throw std::invalid_argument("eval_subnet_jvp: tx size mismatch");
        }
        std::vector<float> tc =
            tc_obj.is_none() ? std::vector<float>{} : to_float_vec(tc_obj);
        if (!tc_obj.is_none() && tc.size() != n_c) {
          throw std::invalid_argument("eval_subnet_jvp: tc size mismatch");
        }
        std::vector<float> tp =
            tp_obj.is_none() ? std::vector<float>{} : to_float_vec(tp_obj);
        if (!tp.empty() && tp.size() == static_cast<size_t>(sn.n_parm)) {
          std::vector<float> bc(sn.params.size());
          for (int j = 0; j < sn.n_nodes; ++j) {
            std::memcpy(bc.data() + static_cast<size_t>(j) * sn.n_parm,
                        tp.data(), static_cast<size_t>(sn.n_parm) * sizeof(float));
          }
          tp = std::move(bc);
        }
        if (!tp_obj.is_none() && tp.size() != sn.params.size()) {
          throw std::invalid_argument("eval_subnet_jvp: tp size mismatch");
        }
        std::vector<float> lc_val, dlc_val;
        ad::eval_subnet_local_coupling_jvp(
            sn, xv.data(), tx.empty() ? nullptr : tx.data(),
            tp.empty() ? nullptr : tp.data(), lc_val, dlc_val);
        const std::vector<size_t> out_shape = {
            static_cast<size_t>(sn.n_svar), static_cast<size_t>(sn.n_nodes),
            static_cast<size_t>(sn.n_modes)};
        auto dx_arr = make_owned_array<float>(out_shape);
        auto tdx_arr = make_owned_array<float>(out_shape);
        {
          nb::gil_scoped_release nogil;
          ad::eval_model_jvp<float>(
              sn.model_id, sn.n_nodes, sn.n_modes, sn.n_svar, sn.n_cvar,
              sn.n_parm, sn.n_lc_channels, xv.data(),
              cv.empty() ? nullptr : cv.data(),
              sn.params.empty() ? nullptr : sn.params.data(),
              sn.derived_data.empty() ? nullptr : sn.derived_data.data(),
              sn.derived_data.size(),
              sn.has_local_coupling ? lc_val.data() : nullptr,
              tx.empty() ? nullptr : tx.data(),
              tc.empty() ? nullptr : tc.data(),
              tp.empty() ? nullptr : tp.data(), nullptr,
              sn.has_local_coupling ? dlc_val.data() : nullptr, dx_arr.data(),
              tdx_arr.data());
        }
        return nb::make_tuple(dx_arr, tdx_arr);
      },
      nb::arg("net"), nb::arg("subnet_idx"), nb::arg("x"),
      nb::arg("c") = nb::none(), nb::arg("tx") = nb::none(),
      nb::arg("tc") = nb::none(), nb::arg("tp") = nb::none());

  m.def(
      "recompute_reduced_set_derived",
      [](const std::string &model_name, nb::handle params_obj, int n_modes,
         int nu, int nv, bool corrected_d_p, bool with_jac) -> nb::object {
        if (n_modes <= 0 || n_modes > 1024 || nu <= 0 || nv <= 0 ||
            (nu % n_modes) != 0 || (nv % n_modes) != 0) {
          throw std::invalid_argument(
              "recompute_reduced_set_derived: invalid n_modes/nu/nv");
        }
        std::vector<double> p = to_double_vec(params_obj);
        if (model_name == "ReducedSetFitzHughNagumo") {
          if (p.size() != 8u) {
            throw std::invalid_argument(
                "ReducedSetFitzHughNagumo requires 8 params");
          }
          const size_t drv_sz = 3u * static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(n_modes) +
                                6u * static_cast<size_t>(n_modes);
          if (!with_jac) {
            auto arr = make_owned_array<double>({drv_sz});
            ad::recompute_rsfhn_derived<double>(p.data(), n_modes, nu, nv,
                                                arr.data());
            return nb::cast(arr, nb::rv_policy::move);
          }
          using D8 = ad::Dual<double, 8>;
          std::vector<D8> pd(8u);
          for (size_t k = 0; k < 8u; ++k) {
            pd[k] = D8(p[k]);
            pd[k].dot[k] = 1.0;
          }
          std::vector<D8> dd(drv_sz);
          ad::recompute_rsfhn_derived<D8>(pd.data(), n_modes, nu, nv,
                                          dd.data());
          auto val = make_owned_array<double>({drv_sz});
          auto jac = make_owned_array<double>({drv_sz, size_t{8}});
          for (size_t i = 0; i < drv_sz; ++i) {
            val.data()[i] = dd[i].val;
            for (size_t k = 0; k < 8u; ++k) {
              jac.data()[i * 8u + k] = dd[i].dot[k];
            }
          }
          return nb::make_tuple(nb::cast(val, nb::rv_policy::move),
                                nb::cast(jac, nb::rv_policy::move));
        } else if (model_name == "ReducedSetHindmarshRose") {
          if (p.size() != 12u) {
            throw std::invalid_argument(
                "ReducedSetHindmarshRose requires 12 params");
          }
          const size_t drv_sz = 3u * static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(n_modes) +
                                12u * static_cast<size_t>(n_modes);
          if (!with_jac) {
            auto arr = make_owned_array<double>({drv_sz});
            ad::recompute_rshr_derived<double>(p.data(), n_modes, nu, nv,
                                               corrected_d_p, arr.data());
            return nb::cast(arr, nb::rv_policy::move);
          }
          using D8 = ad::Dual<double, 8>;
          std::vector<D8> pd(12u);
          for (size_t i = 0; i < 12u; ++i) pd[i] = D8(p[i]);
          std::vector<D8> dd(drv_sz);
          auto val = make_owned_array<double>({drv_sz});
          auto jac = make_owned_array<double>({drv_sz, size_t{12}});
          for (size_t base = 0; base < 12u; base += 8u) {
            for (size_t i = 0; i < 12u; ++i) pd[i] = D8(p[i]);
            const size_t chunk = std::min<size_t>(8u, 12u - base);
            for (size_t q = 0; q < chunk; ++q) pd[base + q].dot[q] = 1.0;
            ad::recompute_rshr_derived<D8>(pd.data(), n_modes, nu, nv,
                                           corrected_d_p, dd.data());
            for (size_t i = 0; i < drv_sz; ++i) {
              if (base == 0u) val.data()[i] = dd[i].val;
              for (size_t q = 0; q < chunk; ++q) {
                jac.data()[i * 12u + base + q] = dd[i].dot[q];
              }
            }
          }
          return nb::make_tuple(nb::cast(val, nb::rv_policy::move),
                                nb::cast(jac, nb::rv_policy::move));
        }
        throw std::invalid_argument(
            "recompute_reduced_set_derived: unsupported model '" + model_name +
            "'");
      },
      nb::arg("model"), nb::arg("params"), nb::arg("n_modes") = 3,
      nb::arg("nu") = 1500, nb::arg("nv") = 1500, nb::arg("corrected_d_p") = true,
      nb::arg("with_jac") = false);

  m.def(
      "recompute_epileptor_codim3_arc",
      [](double mu1_start, double mu2_start, double nu_start, double mu1_stop,
         double mu2_stop, double nu_stop, bool with_jac) -> nb::object {
        if (!with_jac) {
          auto val = make_owned_array<double>({size_t{6}});
          ad::recompute_epileptor_codim3_arc<double>(
              mu1_start, mu2_start, nu_start, mu1_stop, mu2_stop, nu_stop,
              val.data());
          return nb::cast(val, nb::rv_policy::move);
        }
        using D8 = ad::Dual<double, 8>;
        D8 in[6] = {D8(mu1_start), D8(mu2_start), D8(nu_start),
                    D8(mu1_stop),  D8(mu2_stop),  D8(nu_stop)};
        for (int k = 0; k < 6; ++k) in[k].dot[k] = 1.0;
        D8 out[6];
        ad::recompute_epileptor_codim3_arc<D8>(in[0], in[1], in[2], in[3],
                                               in[4], in[5], out);
        auto val = make_owned_array<double>({size_t{6}});
        auto jac = make_owned_array<double>({size_t{6}, size_t{6}});
        for (int i = 0; i < 6; ++i) {
          val.data()[i] = out[i].val;
          for (int k = 0; k < 6; ++k) jac.data()[i * 6 + k] = out[i].dot[k];
        }
        return nb::make_tuple(nb::cast(val, nb::rv_policy::move),
                              nb::cast(jac, nb::rv_policy::move));
      },
      nb::arg("mu1_start"), nb::arg("mu2_start"), nb::arg("nu_start"),
      nb::arg("mu1_stop"), nb::arg("mu2_stop"), nb::arg("nu_stop"),
      nb::arg("with_jac") = false);

  // -------------------------------------------------------------------------
  // Bounded-Memory Reverse-Mode Adjoint Engine (M2 / M3)
  // -------------------------------------------------------------------------

  nb::class_<ProjFloatOverride>(m, "ProjFloatOverride")
      .def(
          "__init__",
          [](ProjFloatOverride *self, int proj_idx, nb::handle values) {
            ProjFloatOverride tmp;
            tmp.proj_idx = proj_idx;
            tmp.values = to_float_vec(values);
            new (self) ProjFloatOverride(std::move(tmp));
          },
          nb::arg("proj_idx") = 0, nb::arg("values") = nb::none())
      .def_rw("proj_idx", &ProjFloatOverride::proj_idx)
      .def_prop_rw(
          "values", [](const ProjFloatOverride &o) { return o.values; },
          [](ProjFloatOverride &o, nb::handle v) { o.values = to_float_vec(v); });

  nb::class_<SubnetFloatOverride>(m, "SubnetFloatOverride")
      .def(
          "__init__",
          [](SubnetFloatOverride *self, int subnet_idx, nb::handle values) {
            SubnetFloatOverride tmp;
            tmp.subnet_idx = subnet_idx;
            tmp.values = to_float_vec(values);
            new (self) SubnetFloatOverride(std::move(tmp));
          },
          nb::arg("subnet_idx") = 0, nb::arg("values") = nb::none())
      .def_rw("subnet_idx", &SubnetFloatOverride::subnet_idx)
      .def_prop_rw(
          "values", [](const SubnetFloatOverride &o) { return o.values; },
          [](SubnetFloatOverride &o, nb::handle v) { o.values = to_float_vec(v); });

  nb::class_<DerivedRecomputeSpec>(m, "DerivedRecomputeSpec")
      .def(
          "__init__",
          [](DerivedRecomputeSpec *self, int subnet_idx, int nu, int nv,
             bool corrected_d_p, bool has_codim3_arc, nb::object codim3_arc) {
            DerivedRecomputeSpec tmp;
            tmp.subnet_idx = subnet_idx;
            tmp.nu = nu;
            tmp.nv = nv;
            tmp.corrected_d_p = corrected_d_p;
            tmp.has_codim3_arc = has_codim3_arc;
            if (!codim3_arc.is_none()) {
              std::vector<double> av = to_double_vec(codim3_arc);
              if (av.size() != 6u) {
                throw std::invalid_argument(
                    "DerivedRecomputeSpec: codim3_arc must have length 6");
              }
              std::copy(av.begin(), av.end(), tmp.codim3_arc.begin());
            }
            new (self) DerivedRecomputeSpec(tmp);
          },
          nb::arg("subnet_idx") = 0, nb::arg("nu") = 0, nb::arg("nv") = 0,
          nb::arg("corrected_d_p") = false, nb::arg("has_codim3_arc") = false,
          nb::arg("codim3_arc") = nb::none())
      .def_rw("subnet_idx", &DerivedRecomputeSpec::subnet_idx)
      .def_rw("nu", &DerivedRecomputeSpec::nu)
      .def_rw("nv", &DerivedRecomputeSpec::nv)
      .def_rw("corrected_d_p", &DerivedRecomputeSpec::corrected_d_p)
      .def_rw("has_codim3_arc", &DerivedRecomputeSpec::has_codim3_arc)
      .def_rw("codim3_arc", &DerivedRecomputeSpec::codim3_arc);

  nb::class_<MonitorGainOverride>(m, "MonitorGainOverride")
      .def(
          "__init__",
          [](MonitorGainOverride *self, int monitor_idx, nb::handle gain) {
            MonitorGainOverride tmp;
            tmp.monitor_idx = monitor_idx;
            tmp.gain = to_float_vec(gain);
            new (self) MonitorGainOverride(std::move(tmp));
          },
          nb::arg("monitor_idx") = 0, nb::arg("gain") = nb::none())
      .def_rw("monitor_idx", &MonitorGainOverride::monitor_idx)
      .def_prop_rw(
          "gain", [](const MonitorGainOverride &o) { return o.gain; },
          [](MonitorGainOverride &o, nb::handle v) { o.gain = to_float_vec(v); });

  nb::class_<MonitorHrfOverride>(m, "MonitorHrfOverride")
      .def(
          "__init__",
          [](MonitorHrfOverride *self, int monitor_idx, nb::handle hrf_kernel) {
            MonitorHrfOverride tmp;
            tmp.monitor_idx = monitor_idx;
            tmp.hrf_kernel = to_double_vec(hrf_kernel);
            new (self) MonitorHrfOverride(std::move(tmp));
          },
          nb::arg("monitor_idx") = 0, nb::arg("hrf_kernel") = nb::none())
      .def_rw("monitor_idx", &MonitorHrfOverride::monitor_idx)
      .def_prop_rw(
          "hrf_kernel", [](const MonitorHrfOverride &o) { return o.hrf_kernel; },
          [](MonitorHrfOverride &o, nb::handle v) {
            o.hrf_kernel = to_double_vec(v);
          });

  nb::class_<MonitorBwOverride>(m, "MonitorBwOverride")
      .def(
          "__init__",
          [](MonitorBwOverride *self, int monitor_idx, nb::object params) {
            MonitorBwOverride tmp;
            tmp.monitor_idx = monitor_idx;
            if (!params.is_none()) {
              std::vector<double> pv = to_double_vec(params);
              if (pv.size() != 10u) {
                throw std::invalid_argument(
                    "MonitorBwOverride: params must have length 10");
              }
              std::copy(pv.begin(), pv.end(), tmp.params.begin());
              tmp.has_params = true;
            }
            new (self) MonitorBwOverride(tmp);
          },
          nb::arg("monitor_idx") = 0, nb::arg("params") = nb::none())
      .def_rw("monitor_idx", &MonitorBwOverride::monitor_idx)
      .def_rw("has_params", &MonitorBwOverride::has_params)
      .def_rw("params", &MonitorBwOverride::params);

  nb::class_<InitialHistoryOverride>(m, "InitialHistoryOverride")
      .def(nb::init<>())
      .def(
          "__init__",
          [](InitialHistoryOverride *self, int subnet_idx, nb::handle history,
             int t_hist, bool hist_is_cvars_only, bool classic_circular,
             int hist_n_nodes, uint64_t abs_step, uint64_t stim_step_init) {
            InitialHistoryOverride tmp;
            tmp.subnet_idx = subnet_idx;
            std::vector<size_t> sh;
            tmp.history = to_float_vec(history, &sh);
            if (t_hist == 0 && !sh.empty()) {
              tmp.t_hist = static_cast<int>(sh[0]);
            } else {
              tmp.t_hist = t_hist;
            }
            tmp.hist_is_cvars_only = hist_is_cvars_only;
            tmp.classic_circular = classic_circular;
            tmp.hist_n_nodes = hist_n_nodes;
            tmp.abs_step = abs_step;
            tmp.stim_step_init = stim_step_init;
            new (self) InitialHistoryOverride(std::move(tmp));
          },
          nb::arg("subnet_idx") = 0, nb::arg("history") = nb::none(),
          nb::arg("t_hist") = 0, nb::arg("hist_is_cvars_only") = true,
          nb::arg("classic_circular") = false, nb::arg("hist_n_nodes") = -1,
          nb::arg("abs_step") = uint64_t{0},
          nb::arg("stim_step_init") = uint64_t{0})
      .def_rw("subnet_idx", &InitialHistoryOverride::subnet_idx)
      .def_prop_rw(
          "history", [](const InitialHistoryOverride &o) { return o.history; },
          [](InitialHistoryOverride &o, nb::handle v) {
            o.history = to_float_vec(v);
          })
      .def_rw("t_hist", &InitialHistoryOverride::t_hist)
      .def_rw("hist_is_cvars_only", &InitialHistoryOverride::hist_is_cvars_only)
      .def_rw("classic_circular", &InitialHistoryOverride::classic_circular)
      .def_rw("hist_n_nodes", &InitialHistoryOverride::hist_n_nodes)
      .def_rw("abs_step", &InitialHistoryOverride::abs_step)
      .def_rw("stim_step_init", &InitialHistoryOverride::stim_step_init);

  nb::class_<AdjointMemoryEstimate>(m, "AdjointMemoryEstimate")
      .def_ro("effective_segment_length",
              &AdjointMemoryEstimate::effective_segment_length)
      .def_ro("effective_n_segments",
              &AdjointMemoryEstimate::effective_n_segments)
      .def_ro("effective_n_checkpoints",
              &AdjointMemoryEstimate::effective_n_checkpoints)
      .def_ro("live_bytes", &AdjointMemoryEstimate::live_bytes)
      .def_ro("obs_bytes", &AdjointMemoryEstimate::obs_bytes)
      .def_ro("tape_bytes", &AdjointMemoryEstimate::tape_bytes)
      .def_ro("chk_bytes", &AdjointMemoryEstimate::chk_bytes)
      .def_ro("min_bytes", &AdjointMemoryEstimate::min_bytes)
      .def_ro("total_bytes", &AdjointMemoryEstimate::total_bytes);

  nb::class_<AdjointConfig>(m, "AdjointConfig")
      .def(
          "__init__",
          [](AdjointConfig *self, int n_steps, int burn_in_steps,
             int segment_length, int max_checkpoints,
             size_t worker_scratch_budget_bytes, bool collect_outputs,
             bool collect_final_states, nb::object initial_states,
             nb::object overrides, nb::object proj_weight_overrides,
             nb::object proj_length_overrides, nb::object derived_recompute,
             nb::object monitor_gain_overrides, nb::object monitor_hrf_overrides,
             nb::object monitor_bw_overrides, bool want_grad_initial_states,
             bool want_grad_subnet_params, bool want_grad_coupling_params,
             bool want_grad_coupling_scale, bool want_grad_proj_weights,
             bool want_grad_proj_cv, bool want_grad_proj_lengths,
             bool want_grad_monitor_params, nb::object initial_histories,
             bool want_grad_stim_scales,
             nb::object neural_ode_weight_overrides,
             bool want_grad_neural_ode_weights) {
            AdjointConfig tmp;
            tmp.n_steps = n_steps;
            tmp.burn_in_steps = burn_in_steps;
            tmp.segment_length = segment_length;
            tmp.max_checkpoints = max_checkpoints;
            tmp.worker_scratch_budget_bytes = worker_scratch_budget_bytes;
            tmp.collect_outputs = collect_outputs;
            tmp.collect_final_states = collect_final_states;
            tmp.initial_states = to_float_vec_list(initial_states);
            tmp.initial_histories =
                to_obj_vec<InitialHistoryOverride>(initial_histories);
            tmp.overrides = to_obj_vec<SweepOverrideSpec>(overrides);
            tmp.proj_weight_overrides =
                to_obj_vec<ProjFloatOverride>(proj_weight_overrides);
            tmp.proj_length_overrides =
                to_obj_vec<ProjFloatOverride>(proj_length_overrides);
            tmp.neural_ode_weight_overrides =
                to_obj_vec<SubnetFloatOverride>(neural_ode_weight_overrides);
            tmp.derived_recompute =
                to_obj_vec<DerivedRecomputeSpec>(derived_recompute);
            tmp.monitor_gain_overrides =
                to_obj_vec<MonitorGainOverride>(monitor_gain_overrides);
            tmp.monitor_hrf_overrides =
                to_obj_vec<MonitorHrfOverride>(monitor_hrf_overrides);
            tmp.monitor_bw_overrides =
                to_obj_vec<MonitorBwOverride>(monitor_bw_overrides);
            tmp.want_grad_initial_states = want_grad_initial_states;
            tmp.want_grad_subnet_params = want_grad_subnet_params;
            tmp.want_grad_neural_ode_weights = want_grad_neural_ode_weights;
            tmp.want_grad_coupling_params = want_grad_coupling_params;
            tmp.want_grad_coupling_scale = want_grad_coupling_scale;
            tmp.want_grad_proj_weights = want_grad_proj_weights;
            tmp.want_grad_proj_cv = want_grad_proj_cv;
            tmp.want_grad_proj_lengths = want_grad_proj_lengths;
            tmp.want_grad_monitor_params = want_grad_monitor_params;
            tmp.want_grad_stim_scales = want_grad_stim_scales;
            new (self) AdjointConfig(std::move(tmp));
          },
          nb::arg("n_steps") = 0, nb::arg("burn_in_steps") = 0,
          nb::arg("segment_length") = 64, nb::arg("max_checkpoints") = 0,
          nb::arg("worker_scratch_budget_bytes") =
              size_t{256ULL * 1024ULL * 1024ULL},
          nb::arg("collect_outputs") = true,
          nb::arg("collect_final_states") = true,
          nb::arg("initial_states") = nb::none(),
          nb::arg("overrides") = nb::none(),
          nb::arg("proj_weight_overrides") = nb::none(),
          nb::arg("proj_length_overrides") = nb::none(),
          nb::arg("derived_recompute") = nb::none(),
          nb::arg("monitor_gain_overrides") = nb::none(),
          nb::arg("monitor_hrf_overrides") = nb::none(),
          nb::arg("monitor_bw_overrides") = nb::none(),
          nb::arg("want_grad_initial_states") = true,
          nb::arg("want_grad_subnet_params") = true,
          nb::arg("want_grad_coupling_params") = true,
          nb::arg("want_grad_coupling_scale") = true,
          nb::arg("want_grad_proj_weights") = true,
          nb::arg("want_grad_proj_cv") = true,
          nb::arg("want_grad_proj_lengths") = true,
          nb::arg("want_grad_monitor_params") = true,
          nb::arg("initial_histories") = nb::none(),
          nb::arg("want_grad_stim_scales") = true,
          nb::arg("neural_ode_weight_overrides") = nb::none(),
          nb::arg("want_grad_neural_ode_weights") = true)
      .def_rw("n_steps", &AdjointConfig::n_steps)
      .def_rw("burn_in_steps", &AdjointConfig::burn_in_steps)
      .def_rw("segment_length", &AdjointConfig::segment_length)
      .def_rw("max_checkpoints", &AdjointConfig::max_checkpoints)
      .def_rw("worker_scratch_budget_bytes",
              &AdjointConfig::worker_scratch_budget_bytes)
      .def_rw("collect_outputs", &AdjointConfig::collect_outputs)
      .def_rw("collect_final_states", &AdjointConfig::collect_final_states)
      .def_prop_rw(
          "initial_states",
          [](const AdjointConfig &c) { return c.initial_states; },
          [](AdjointConfig &c, nb::handle v) {
            c.initial_states = to_float_vec_list(v);
          })
      .def_prop_rw(
          "initial_histories",
          [](const AdjointConfig &c) { return c.initial_histories; },
          [](AdjointConfig &c, nb::handle v) {
            c.initial_histories = to_obj_vec<InitialHistoryOverride>(v);
          })
      .def_prop_rw(
          "overrides", [](const AdjointConfig &c) { return c.overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.overrides = to_obj_vec<SweepOverrideSpec>(v);
          })
      .def_prop_rw(
          "proj_weight_overrides",
          [](const AdjointConfig &c) { return c.proj_weight_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.proj_weight_overrides = to_obj_vec<ProjFloatOverride>(v);
          })
      .def_prop_rw(
          "proj_length_overrides",
          [](const AdjointConfig &c) { return c.proj_length_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.proj_length_overrides = to_obj_vec<ProjFloatOverride>(v);
          })
      .def_prop_rw(
          "neural_ode_weight_overrides",
          [](const AdjointConfig &c) { return c.neural_ode_weight_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.neural_ode_weight_overrides =
                to_obj_vec<SubnetFloatOverride>(v);
          })
      .def_prop_rw(
          "derived_recompute",
          [](const AdjointConfig &c) { return c.derived_recompute; },
          [](AdjointConfig &c, nb::handle v) {
            c.derived_recompute = to_obj_vec<DerivedRecomputeSpec>(v);
          })
      .def_prop_rw(
          "monitor_gain_overrides",
          [](const AdjointConfig &c) { return c.monitor_gain_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.monitor_gain_overrides = to_obj_vec<MonitorGainOverride>(v);
          })
      .def_prop_rw(
          "monitor_hrf_overrides",
          [](const AdjointConfig &c) { return c.monitor_hrf_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.monitor_hrf_overrides = to_obj_vec<MonitorHrfOverride>(v);
          })
      .def_prop_rw(
          "monitor_bw_overrides",
          [](const AdjointConfig &c) { return c.monitor_bw_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.monitor_bw_overrides = to_obj_vec<MonitorBwOverride>(v);
          })
      .def_rw("want_grad_initial_states",
              &AdjointConfig::want_grad_initial_states)
      .def_rw("want_grad_subnet_params",
              &AdjointConfig::want_grad_subnet_params)
      .def_rw("want_grad_neural_ode_weights",
              &AdjointConfig::want_grad_neural_ode_weights)
      .def_rw("want_grad_coupling_params",
              &AdjointConfig::want_grad_coupling_params)
      .def_rw("want_grad_coupling_scale",
              &AdjointConfig::want_grad_coupling_scale)
      .def_rw("want_grad_proj_weights", &AdjointConfig::want_grad_proj_weights)
      .def_rw("want_grad_proj_cv", &AdjointConfig::want_grad_proj_cv)
      .def_rw("want_grad_proj_lengths", &AdjointConfig::want_grad_proj_lengths)
      .def_rw("want_grad_monitor_params",
              &AdjointConfig::want_grad_monitor_params)
      .def_rw("want_grad_stim_scales", &AdjointConfig::want_grad_stim_scales);

  auto f64_vec_to_arr = [](const std::vector<double> &v) {
    auto a = make_owned_array<double>({v.size()});
    if (!v.empty()) std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
    return nb::cast(a, nb::rv_policy::move);
  };
  auto f64_vec_list_to_py = [&f64_vec_to_arr](const std::vector<std::vector<double>> &vs) {
    nb::list out;
    for (const auto &v : vs) out.append(f64_vec_to_arr(v));
    return out;
  };

  nb::class_<AdjointResult>(m, "AdjointResult")
      .def_ro("loss", &AdjointResult::loss)
      .def_prop_ro("outputs",
                   [](const AdjointResult &r) {
                     return drain_to_py(std::vector<DrainOutput>(r.outputs));
                   })
      .def_prop_ro("final_states",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t s = 0; s < r.final_states.size(); ++s) {
                       const auto &v = r.final_states[s];
                       if (s < r.subnet_state_shapes.size()) {
                         const auto &sh = r.subnet_state_shapes[s];
                         auto a = make_owned_array<float>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1]),
                              static_cast<size_t>(sh[2])});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(float));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<float>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(float));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_initial_states",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t s = 0; s < r.grad_initial_states.size(); ++s) {
                       const auto &v = r.grad_initial_states[s];
                       if (s < r.subnet_state_shapes.size()) {
                         const auto &sh = r.subnet_state_shapes[s];
                         auto a = make_owned_array<double>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1]),
                              static_cast<size_t>(sh[2])});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<double>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_subnet_params",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t s = 0; s < r.grad_subnet_params.size(); ++s) {
                       const auto &v = r.grad_subnet_params[s];
                       if (s < r.subnet_parm_shapes.size()) {
                         const auto &sh = r.subnet_parm_shapes[s];
                         auto a = make_owned_array<double>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1])});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<double>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_subnet_derived",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_subnet_derived);
                   })
      .def_prop_ro("grad_neural_ode_weights",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_neural_ode_weights);
                   })
      .def_ro("grad_codim3_arcs", &AdjointResult::grad_codim3_arcs)
      .def_prop_ro("grad_coupling_params",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_coupling_params);
                   })
      .def_prop_ro("grad_coupling_scale",
                   [f64_vec_to_arr](const AdjointResult &r) {
                     return f64_vec_to_arr(r.grad_coupling_scale);
                   })
      .def_prop_ro("grad_proj_weights",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_proj_weights);
                   })
      .def_prop_ro("grad_proj_cv",
                   [f64_vec_to_arr](const AdjointResult &r) {
                     return f64_vec_to_arr(r.grad_proj_cv);
                   })
      .def_prop_ro("grad_proj_lengths",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_proj_lengths);
                   })
      .def_prop_ro("grad_stim_scales",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_stim_scales);
                   })
      .def_prop_ro("grad_monitor_gain",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t m = 0; m < r.grad_monitor_gain.size(); ++m) {
                       const auto &v = r.grad_monitor_gain[m];
                       if (m < r.monitor_gain_shapes.size() && !v.empty()) {
                         const auto &sh = r.monitor_gain_shapes[m];
                         auto a = make_owned_array<double>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1])});
                         std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<double>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_monitor_hrf",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_monitor_hrf);
                   })
      .def_prop_ro("grad_monitor_bw_params",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_monitor_bw_params);
                   })
      .def_ro("effective_segment_length", &AdjointResult::effective_segment_length)
      .def_ro("effective_n_segments", &AdjointResult::effective_n_segments)
      .def_ro("effective_n_checkpoints", &AdjointResult::effective_n_checkpoints)
      .def_ro("estimated_live_bytes", &AdjointResult::estimated_live_bytes)
      .def_ro("estimated_obs_bytes", &AdjointResult::estimated_obs_bytes)
      .def_ro("estimated_segment_tape_bytes",
              &AdjointResult::estimated_segment_tape_bytes)
      .def_ro("estimated_checkpoint_slot_bytes",
              &AdjointResult::estimated_checkpoint_slot_bytes)
      .def_ro("estimated_total_bytes", &AdjointResult::estimated_total_bytes)
      .def_ro("forward_steps_executed", &AdjointResult::forward_steps_executed)
      .def_ro("recompute_steps_executed", &AdjointResult::recompute_steps_executed)
      .def_ro("tape_replay_steps_executed",
              &AdjointResult::tape_replay_steps_executed)
      .def_ro("reverse_steps_executed", &AdjointResult::reverse_steps_executed);

  nb::class_<AdjointRunner>(m, "AdjointRunner")
      .def(nb::init<std::shared_ptr<const CompiledNetwork>,
                    std::shared_ptr<const MonitorPlan>, AdjointConfig>(),
           nb::arg("net"), nb::arg("plan") = nb::none(),
           nb::arg("config") = AdjointConfig{})
      .def_static("estimate_memory_bytes", &AdjointRunner::estimate_memory_bytes,
                  nb::arg("net"), nb::arg("plan") = nb::none(),
                  nb::arg("config") = AdjointConfig{})
      .def("forward",
           [](AdjointRunner &self) -> AdjointResult {
             auto check_sig = []() {
               nb::gil_scoped_acquire gil;
               if (PyErr_CheckSignals() != 0) throw nb::python_error();
             };
             nb::gil_scoped_release nogil;
             return self.forward(check_sig);
           })
      .def("backward_from_forward",
           [](AdjointRunner &self, nb::object final_state_cotangents,
              nb::object monitor_cotangents) -> AdjointResult {
             auto fsc = to_float_vec_list(final_state_cotangents);
             auto mc = to_float_vec_list(monitor_cotangents);
             auto check_sig = []() {
               nb::gil_scoped_acquire gil;
               if (PyErr_CheckSignals() != 0) throw nb::python_error();
             };
             nb::gil_scoped_release nogil;
             return self.backward_from_forward(fsc, mc, check_sig);
           },
           nb::arg("final_state_cotangents") = nb::none(),
           nb::arg("monitor_cotangents") = nb::none())
      .def("run_adjoint",
           [](AdjointRunner &self, nb::object final_state_cotangents,
              nb::object monitor_cotangents) -> AdjointResult {
             auto fsc = to_float_vec_list(final_state_cotangents);
             auto mc = to_float_vec_list(monitor_cotangents);
             auto check_sig = []() {
               nb::gil_scoped_acquire gil;
               if (PyErr_CheckSignals() != 0) throw nb::python_error();
             };
             nb::gil_scoped_release nogil;
             return self.run_adjoint(fsc, mc, check_sig);
           },
           nb::arg("final_state_cotangents") = nb::none(),
           nb::arg("monitor_cotangents") = nb::none());

  m.def(
      "run_adjoint",
      [](std::shared_ptr<const CompiledNetwork> net,
         std::shared_ptr<const MonitorPlan> plan, AdjointConfig config,
         nb::object final_state_cotangents,
         nb::object monitor_cotangents) -> AdjointResult {
        auto fsc = to_float_vec_list(final_state_cotangents);
        auto mc = to_float_vec_list(monitor_cotangents);
        auto check_sig = []() {
          nb::gil_scoped_acquire gil;
          if (PyErr_CheckSignals() != 0) throw nb::python_error();
        };
        nb::gil_scoped_release nogil;
        return run_adjoint(std::move(net), std::move(plan), std::move(config),
                           fsc, mc, check_sig);
      },
      nb::arg("net"), nb::arg("plan") = nb::none(),
      nb::arg("config") = AdjointConfig{},
      nb::arg("final_state_cotangents") = nb::none(),
      nb::arg("monitor_cotangents") = nb::none());

  // -------------------------------------------------------------------------
  // M4: Differentiable Features, Losses, Priors, Batch Pool & CppAdamW
  // -------------------------------------------------------------------------
  {
    using tvb::fit::optim::AdjointBatchConfig;
    using tvb::fit::optim::AdjointBatchTask;
    using tvb::fit::optim::BijectorKind;
    using tvb::fit::optim::BijectorSpec;
    using tvb::fit::optim::CppAdamW;

    nb::class_<AdjointBatchTask>(m, "AdjointBatchTask")
        .def(
            "__init__",
            [](AdjointBatchTask *self, AdjointConfig config,
               nb::object final_state_cotangents,
               nb::object monitor_cotangents) {
              AdjointBatchTask tmp;
              tmp.config = std::move(config);
              tmp.final_state_cotangents = to_float_vec_list(
                  final_state_cotangents, "final-state cotangent arrays");
              tmp.monitor_cotangents = to_float_vec_list(monitor_cotangents);
              new (self) AdjointBatchTask(std::move(tmp));
            },
            nb::arg("config"),
            nb::arg("final_state_cotangents") = nb::none(),
            nb::arg("monitor_cotangents") = nb::none())
        .def_rw("config", &AdjointBatchTask::config)
        .def_prop_rw(
            "final_state_cotangents",
            [](const AdjointBatchTask &t) { return t.final_state_cotangents; },
            [](AdjointBatchTask &t, nb::handle v) {
              t.final_state_cotangents = to_float_vec_list(v);
            })
        .def_prop_rw(
            "monitor_cotangents",
            [](const AdjointBatchTask &t) { return t.monitor_cotangents; },
            [](AdjointBatchTask &t, nb::handle v) {
              t.monitor_cotangents = to_float_vec_list(v);
            });

    nb::class_<AdjointBatchConfig>(m, "AdjointBatchConfig")
        .def(nb::init<>())
        .def(
            "__init__",
            [](AdjointBatchConfig *self, size_t pool_memory_budget_bytes,
               int max_workers) {
              AdjointBatchConfig tmp;
              tmp.pool_memory_budget_bytes = pool_memory_budget_bytes;
              tmp.max_workers = max_workers;
              new (self) AdjointBatchConfig(tmp);
            },
            nb::arg("pool_memory_budget_bytes") =
                size_t{1024ull * 1024ull * 1024ull},
            nb::arg("max_workers") = 0)
        .def_rw("pool_memory_budget_bytes",
                &AdjointBatchConfig::pool_memory_budget_bytes)
        .def_rw("max_workers", &AdjointBatchConfig::max_workers);

    auto py_run_adjoint_batch =
        [](std::shared_ptr<const CompiledNetwork> net,
           std::shared_ptr<const MonitorPlan> plan, nb::handle tasks_obj,
           AdjointBatchConfig batch_cfg) -> nb::list {
      auto tasks = to_obj_vec<AdjointBatchTask>(tasks_obj);
      std::vector<AdjointResult> out_vec;
      std::atomic<bool> done{false};
      std::atomic<bool> cancel{false};
      std::exception_ptr worker_exc = nullptr;
      std::thread coord([&]() {
        try {
          out_vec = tvb::fit::optim::run_adjoint_batch(
              net, plan, tasks, batch_cfg, &cancel);
        } catch (...) {
          worker_exc = std::current_exception();
        }
        done.store(true, std::memory_order_release);
      });
      bool aborted_py = false;
      while (!done.load(std::memory_order_acquire)) {
        {
          nb::gil_scoped_release nogil;
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (PyErr_CheckSignals() != 0) {
          cancel.store(true, std::memory_order_release);
          aborted_py = true;
          break;
        }
      }
      {
        nb::gil_scoped_release nogil;
        coord.join();
      }
      if (aborted_py) throw nb::python_error();
      if (worker_exc) std::rethrow_exception(worker_exc);
      nb::list py_out;
      for (AdjointResult &r : out_vec) {
        py_out.append(nb::cast(std::move(r), nb::rv_policy::move));
      }
      return py_out;
    };

    m.def("run_adjoint_batch", py_run_adjoint_batch, nb::arg("net"),
          nb::arg("plan") = nullptr, nb::arg("tasks"),
          nb::arg("batch_config") = AdjointBatchConfig{});

    auto fit = parent.def_submodule(
        "fit", "Differentiable C++ features, priors, batch pool & CppAdamW");
    fit.attr("AdjointBatchTask") = m.attr("AdjointBatchTask");
    fit.attr("AdjointBatchConfig") = m.attr("AdjointBatchConfig");
    fit.def("run_adjoint_batch", py_run_adjoint_batch, nb::arg("net"),
            nb::arg("plan") = nullptr, nb::arg("tasks"),
            nb::arg("batch_config") = AdjointBatchConfig{});

    auto parse_tc = [](nb::handle h, size_t &T, size_t &C,
                       std::vector<size_t> &orig_shape) {
      auto v = to_double_vec(h, &orig_shape);
      if (orig_shape.empty()) {
        T = 1u;
        C = v.size();
        orig_shape = {v.size()};
      } else if (orig_shape.size() == 1u) {
        T = orig_shape[0];
        C = 1u;
      } else {
        T = orig_shape[0];
        C = 1u;
        for (size_t i = 1u; i < orig_shape.size(); ++i) {
          C = tvb::checked_mul_size(C, orig_shape[i], "parse_tc");
        }
      }
      return v;
    };
    auto vec_to_f64_shaped = [](const std::vector<double> &v,
                                const std::vector<size_t> &shape) {
      auto arr = make_owned_array<double>(shape);
      if (!v.empty()) {
        std::memcpy(arr.data(), v.data(), v.size() * sizeof(double));
      }
      return nb::cast(arr, nb::rv_policy::move);
    };
    auto opt_f64_expected = [](nb::object h, size_t expected_len,
                               const char *name) -> std::vector<double> {
      if (h.is_none()) return {};
      std::vector<size_t> sh;
      auto v = to_double_vec(h, &sh);
      if (v.size() != expected_len) {
        throw std::invalid_argument(
            std::string(name) + ": size mismatch (" +
            std::to_string(v.size()) + " vs expected " +
            std::to_string(expected_len) + ")");
      }
      return v;
    };
    auto req_f64_expected = [](nb::handle h, size_t expected_len,
                               const char *name) -> std::vector<double> {
      if (h.is_none()) {
        throw std::invalid_argument(std::string(name) + " must not be None");
      }
      std::vector<size_t> sh;
      auto v = to_double_vec(h, &sh);
      if (v.size() != expected_len) {
        throw std::invalid_argument(
            std::string(name) + ": size mismatch (" +
            std::to_string(v.size()) + " vs expected " +
            std::to_string(expected_len) + ")");
      }
      return v;
    };
    auto req_f64_shaped = [](nb::handle h,
                             const std::vector<size_t> &expected_shape,
                             const char *name) -> std::vector<double> {
      if (h.is_none()) {
        throw std::invalid_argument(std::string(name) + " must not be None");
      }
      std::vector<size_t> sh;
      auto v = to_double_vec(h, &sh);
      size_t expected_len = 1u;
      for (size_t d : expected_shape) {
        expected_len =
            tvb::checked_mul_size(expected_len, d, "req_f64_shaped");
      }
      if (v.size() != expected_len ||
          (!sh.empty() && sh != expected_shape)) {
        throw std::invalid_argument(
            std::string(name) + ": shape mismatch vs input y");
      }
      return v;
    };
    auto opt_f64_shaped = [](nb::object h,
                             const std::vector<size_t> &expected_shape,
                             const char *name) -> std::vector<double> {
      if (h.is_none()) return {};
      std::vector<size_t> sh;
      auto v = to_double_vec(h, &sh);
      size_t expected_len = 1u;
      for (size_t d : expected_shape) {
        expected_len =
            tvb::checked_mul_size(expected_len, d, "opt_f64_shaped");
      }
      if (v.size() != expected_len ||
          (!sh.empty() && sh != expected_shape)) {
        throw std::invalid_argument(
            std::string(name) + ": shape mismatch vs input y");
      }
      return v;
    };

    // Trajectory losses + VJP
    fit.def(
        "loss_mse_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped, opt_f64_shaped](
            nb::handle y_h, nb::handle t_h, nb::object w_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_mse_vjp target");
          auto w = opt_f64_shaped(w_h, sh, "loss_mse_vjp weights");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_mse_vjp(
                y.data(), t.data(), T, C, w.empty() ? nullptr : w.data());
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"),
        nb::arg("weights") = nb::none());

    fit.def(
        "loss_l1_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_l1_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_l1_vjp(y.data(), t.data(), T, C, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-6);

    fit.def(
        "loss_huber_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double delta) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_huber_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res =
                tvb::fit::feat::loss_huber_vjp(y.data(), t.data(), T, C, delta);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("delta") = 1.0);

    fit.def(
        "loss_zscore_mse_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_zscore_mse_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_zscore_mse_vjp(y.data(), t.data(), T, C,
                                                      eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-6);

    fit.def(
        "loss_pearson_corr_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_pearson_corr_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_pearson_corr_vjp(y.data(), t.data(), T,
                                                        C, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-6);

    fit.def(
        "loss_cosine_distance_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_cosine_distance_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_cosine_distance_vjp(y.data(), t.data(),
                                                           T, C, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-8);

    fit.def(
        "loss_envelope_phase_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double w_env, double w_phase,
            double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_envelope_phase_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_envelope_phase_vjp(
                y.data(), t.data(), T, C, w_env, w_phase, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("w_env") = 1.0,
        nb::arg("w_phase") = 1.0, nb::arg("eps") = 1e-6);

    // Features + Pullback
    fit.def(
        "temporal_moments_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, 5u * C, "temporal_moments grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::temporal_moments_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {size_t{5}, C}),
                                g_out);
        },
        nb::arg("y"), nb::arg("grad_feat") = nb::none(), nb::arg("eps") = 1e-6);

    fit.def(
        "smooth_surrogates_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, double temp, double huber_delta,
            double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, 4u * C, "smooth_surrogates grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::smooth_surrogates_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), temp,
                huber_delta, eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {size_t{4}, C}),
                                g_out);
        },
        nb::arg("y"), nb::arg("grad_feat") = nb::none(), nb::arg("temp") = 0.05,
        nb::arg("huber_delta") = 1.0, nb::arg("eps") = 1e-6);

    fit.def(
        "welch_psd_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, size_t nperseg, size_t noverlap, double fs,
            nb::object grad_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const size_t F = nperseg / 2u + 1u;
          auto gp = opt_f64_expected(grad_h, F * C, "welch_psd grad");
          tvb::fit::feat::SpectralResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::welch_psd_vjp(
                y.data(), T, C, nperseg, noverlap, fs,
                gp.empty() ? nullptr : gp.data());
          }
          nb::object g_out =
              gp.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(
              vec_to_f64_shaped(res.freqs, {res.n_freqs}),
              vec_to_f64_shaped(res.psd, {res.n_freqs, C}), g_out);
        },
        nb::arg("y"), nb::arg("nperseg"), nb::arg("noverlap"), nb::arg("fs"),
        nb::arg("grad_psd") = nb::none());

    fit.def(
        "soft_peak_freq_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, size_t nperseg, size_t noverlap, double fs,
            double temp, nb::object grad_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, C, "soft_peak_freq grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::soft_peak_freq_vjp(
                y.data(), T, C, nperseg, noverlap, fs, temp,
                gf.empty() ? nullptr : gf.data());
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {C}), g_out);
        },
        nb::arg("y"), nb::arg("nperseg"), nb::arg("noverlap"), nb::arg("fs"),
        nb::arg("temp") = 1.0, nb::arg("grad_fpeak") = nb::none());

    fit.def(
        "spectral_coherence_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, size_t nperseg, size_t noverlap, double fs,
            nb::object grad_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const size_t F = nperseg / 2u + 1u;
          const size_t M = (C >= 2u) ? (C * (C - 1u) / 2u) : 0u;
          auto gc = opt_f64_expected(grad_h, F * M, "spectral_coherence grad");
          tvb::fit::feat::CoherenceResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::spectral_coherence_vjp(
                y.data(), T, C, nperseg, noverlap, fs,
                gc.empty() ? nullptr : gc.data(), eps);
          }
          nb::object g_out =
              gc.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(
              vec_to_f64_shaped(res.freqs, {res.n_freqs}),
              vec_to_f64_shaped(res.coherence, {res.n_freqs, res.n_pairs}),
              g_out);
        },
        nb::arg("y"), nb::arg("nperseg"), nb::arg("noverlap"), nb::arg("fs"),
        nb::arg("grad_coh") = nb::none(), nb::arg("eps") = 1e-12);

    fit.def(
        "fc_corrcoef_tril_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, bool fisher_z, double shrinkage,
            double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const size_t M = (C >= 2u) ? (C * (C - 1u) / 2u) : 0u;
          auto gf = opt_f64_expected(grad_h, M, "fc_corrcoef_tril grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::fc_corrcoef_tril_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), fisher_z,
                shrinkage, eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {M}), g_out);
        },
        nb::arg("y"), nb::arg("grad_fc") = nb::none(),
        nb::arg("fisher_z") = false, nb::arg("shrinkage") = 0.0,
        nb::arg("eps") = 1e-6);

    fit.def(
        "fc_eigenspectrum_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, C, "fc_eigenspectrum grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::fc_eigenspectrum_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {C}), g_out);
        },
        nb::arg("y"), nb::arg("grad_evals") = nb::none(), nb::arg("eps") = 1e-6);

    fit.def(
        "fcd_wasserstein_loss_vjp",
        [parse_tc, vec_to_f64_shaped](nb::handle y_h, size_t window_len,
                                      size_t window_step, nb::handle tgt_h,
                                      int p_order, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          if (tgt_h.is_none()) {
            throw std::invalid_argument(
                "fcd_wasserstein_loss_vjp target_fcd must not be None");
          }
          auto tgt = to_double_vec(tgt_h);
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::fcd_wasserstein_loss_vjp(
                y.data(), T, C, window_len, window_step, tgt.data(), tgt.size(),
                p_order, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("window_len"), nb::arg("window_step"),
        nb::arg("target_fcd"), nb::arg("p_order") = 2,
        nb::arg("eps") = 1e-6);

    fit.def(
        "kuramoto_sync_vjp",
        [parse_tc, vec_to_f64_shaped](nb::handle y_h,
                                      std::optional<double> grad_mean_r,
                                      std::optional<double> grad_std_r,
                                      double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const bool want_grad =
              grad_mean_r.has_value() || grad_std_r.has_value();
          const double g_mr = grad_mean_r.value_or(0.0);
          const double g_sr = grad_std_r.value_or(0.0);
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::kuramoto_sync_vjp(
                y.data(), T, C, g_mr, g_sr, eps);
          }
          nb::object g_out =
              want_grad ? vec_to_f64_shaped(res.grad_input, sh) : nb::none();
          return nb::make_tuple(vec_to_f64_shaped(res.features, {size_t{2}}),
                                g_out);
        },
        nb::arg("y"), nb::arg("grad_mean_r") = nb::none(),
        nb::arg("grad_std_r") = nb::none(), nb::arg("eps") = 1e-6);

    // Bijectors
    nb::enum_<BijectorKind>(fit, "BijectorKind")
        .value("Identity", BijectorKind::Identity)
        .value("Log", BijectorKind::Log)
        .value("Softplus", BijectorKind::Softplus)
        .value("SigmoidBox", BijectorKind::SigmoidBox)
        .value("SoftplusSigma", BijectorKind::SoftplusSigma);

    nb::class_<BijectorSpec>(fit, "BijectorSpec")
        .def(nb::init<>())
        .def(
            "__init__",
            [](BijectorSpec *self, BijectorKind kind, double lo, double hi,
               double scale) {
              new (self) BijectorSpec{kind, lo, hi, scale};
            },
            nb::arg("kind") = BijectorKind::Identity, nb::arg("lo") = 0.0,
            nb::arg("hi") = 1.0, nb::arg("scale") = 1.0)
        .def_rw("kind", &BijectorSpec::kind)
        .def_rw("lo", &BijectorSpec::lo)
        .def_rw("hi", &BijectorSpec::hi)
        .def_rw("scale", &BijectorSpec::scale);

    fit.def(
        "bijector_forward",
        [vec_to_f64_shaped](nb::handle z_h, nb::handle specs_h) {
          auto z = to_double_vec(z_h);
          auto specs = to_obj_vec<BijectorSpec>(specs_h);
          if (specs.size() != z.size()) {
            throw std::invalid_argument(
                "bijector_forward: z and specs length mismatch");
          }
          std::vector<double> theta(z.size()), jac(z.size());
          tvb::fit::optim::bijector_forward_vec(
              z.data(), specs.data(), z.size(), theta.data(), jac.data());
          return nb::make_tuple(vec_to_f64_shaped(theta, {z.size()}),
                                vec_to_f64_shaped(jac, {z.size()}));
        },
        nb::arg("z"), nb::arg("specs"));

    // Priors
    fit.def(
        "gaussian_prior_nll_grad",
        [vec_to_f64_shaped, req_f64_expected](nb::handle x_h, nb::handle mu_h,
                                              nb::handle sig_h) {
          auto x = to_double_vec(x_h);
          auto mu = req_f64_expected(mu_h, x.size(), "gaussian_prior mu");
          auto sig = req_f64_expected(sig_h, x.size(), "gaussian_prior sigma");
          auto r = tvb::fit::optim::gaussian_prior_nll_grad(
              x.data(), mu.data(), sig.data(), x.size());
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("mu"), nb::arg("sigma"));

    fit.def(
        "laplace_prior_nll_grad",
        [vec_to_f64_shaped, req_f64_expected](nb::handle x_h, nb::handle mu_h,
                                              nb::handle sc_h, double eps) {
          auto x = to_double_vec(x_h);
          auto mu = req_f64_expected(mu_h, x.size(), "laplace_prior mu");
          auto sc = req_f64_expected(sc_h, x.size(), "laplace_prior scale");
          auto r = tvb::fit::optim::laplace_prior_nll_grad(
              x.data(), mu.data(), sc.data(), x.size(), eps);
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("mu"), nb::arg("scale"),
        nb::arg("eps") = 1e-6);

    fit.def(
        "graph_laplacian_prior_nll_grad",
        [vec_to_f64_shaped, req_f64_shaped](nb::handle x_h, nb::handle L_h,
                                            double alpha) {
          auto x = to_double_vec(x_h);
          auto L = req_f64_shaped(L_h, {x.size(), x.size()},
                                  "graph_laplacian L");
          auto r = tvb::fit::optim::graph_laplacian_prior_nll_grad(
              x.data(), L.data(), x.size(), alpha);
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("L"), nb::arg("alpha"));

    fit.def(
        "regularized_horseshoe_collapsed_nll_grad",
        [vec_to_f64_shaped](nb::handle x_h, double tau, double c_slab,
                            double alpha) {
          auto x = to_double_vec(x_h);
          auto r = tvb::fit::optim::regularized_horseshoe_collapsed_nll_grad(
              x.data(), x.size(), tau, c_slab, alpha);
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("tau"), nb::arg("c_slab"),
        nb::arg("alpha") = 1.0);

    fit.def(
        "regularized_horseshoe_joint_nll_grad",
        [vec_to_f64_shaped, req_f64_expected](
            nb::handle dw_h, nb::handle ll_h, double log_tau, double log_c,
            double scale_0, double slab_df, double slab_scale,
            double eps_scale) {
          auto dw = to_double_vec(dw_h);
          auto ll = req_f64_expected(ll_h, dw.size(), "horseshoe log_lambda");
          auto r = tvb::fit::optim::regularized_horseshoe_joint_nll_grad(
              dw.data(), ll.data(), dw.size(), log_tau, log_c, scale_0, slab_df,
              slab_scale, eps_scale);
          return nb::make_tuple(
              r.nll, vec_to_f64_shaped(r.grad_delta_w, {dw.size()}),
              vec_to_f64_shaped(r.grad_log_lambda, {dw.size()}),
              r.grad_log_tau, r.grad_log_c);
        },
        nb::arg("delta_w"), nb::arg("log_lambda"),
        nb::arg("log_tau"), nb::arg("log_c"), nb::arg("scale_0") = 0.1,
        nb::arg("slab_df") = 4.0, nb::arg("slab_scale") = 2.0,
        nb::arg("eps_scale") = 1e-4);

    // Zero-alloc GIL-free CppAdamW
    nb::class_<CppAdamW>(fit, "CppAdamW")
        .def(
            "__init__",
            [](CppAdamW *self, nb::handle init_z, double lr, double beta1,
               double beta2, double eps, double weight_decay,
               double max_grad_norm, uint64_t warmup_steps,
               uint64_t total_steps) {
              new (self) CppAdamW(to_double_vec(init_z), lr, beta1, beta2, eps,
                                  weight_decay, max_grad_norm, warmup_steps,
                                  total_steps);
            },
            nb::arg("initial_z"), nb::arg("lr") = 1e-2, nb::arg("beta1") = 0.9,
            nb::arg("beta2") = 0.999, nb::arg("eps") = 1e-8,
            nb::arg("weight_decay") = 0.0, nb::arg("max_grad_norm") = 0.0,
            nb::arg("warmup_steps") = uint64_t{0},
            nb::arg("total_steps") = uint64_t{0})
        .def_prop_ro("dim", &CppAdamW::dim)
        .def_prop_ro("step_count", &CppAdamW::step_count)
        .def_prop_ro("current_lr", &CppAdamW::current_lr)
        .def_prop_ro("params",
                     [vec_to_f64_shaped](const CppAdamW &opt) {
                       return vec_to_f64_shaped(opt.params(), {opt.dim()});
                     })
        .def_prop_ro("frozen_mask",
                     [](const CppAdamW &opt) {
                       const auto &fm = opt.frozen_mask();
                       auto arr = make_owned_array<uint8_t>({fm.size()});
                       if (!fm.empty()) {
                         std::memcpy(arr.data(), fm.data(), fm.size());
                       }
                       return nb::cast(arr, nb::rv_policy::move);
                     })
        .def("set_params",
             [](CppAdamW &opt, nb::handle z_h) {
               opt.set_params(to_double_vec(z_h));
             })
        .def("freeze",
             [](CppAdamW &opt, nb::handle idx_h) {
               auto iv = to_int_vec(idx_h);
               std::vector<size_t> sv;
               sv.reserve(iv.size());
               for (int idx : iv) {
                 if (idx < 0) throw std::out_of_range("freeze: negative index");
                 sv.push_back(static_cast<size_t>(idx));
               }
               opt.freeze(sv);
             })
        .def("unfreeze",
             [](CppAdamW &opt, nb::handle idx_h) {
               auto iv = to_int_vec(idx_h);
               std::vector<size_t> sv;
               sv.reserve(iv.size());
               for (int idx : iv) {
                 if (idx < 0) {
                   throw std::out_of_range("unfreeze: negative index");
                 }
                 sv.push_back(static_cast<size_t>(idx));
               }
               opt.unfreeze(sv);
             })
        .def("step", [](CppAdamW &opt, nb::handle grad_h) {
          auto g = to_double_vec(grad_h);
          std::pair<double, double> info;
          {
            nb::gil_scoped_release nogil;
            info = opt.step_raw(g.data(), g.size());
          }
          return nb::make_tuple(info.first, info.second);
        });

    // -----------------------------------------------------------------------
    // Tier 2a/2b/2c: Differentiable Targets, Fused Multi-Seed Adjoint & Sweep
    // -----------------------------------------------------------------------
    using tvb::fit::feat::FeatureOptions;
    using tvb::fit::feat::FeatureTargetSpec;
    using tvb::fit::feat::LossKind;
    using tvb::fit::feat::TrajectoryTargetSpec;
    using tvb::fit::optim::FitTargetVariant;
    using tvb::fit::optim::FusedAdjointEvalResult;
    using tvb::fit::optim::FusedAdjointSeedTask;
    using tvb::fit::optim::SweepTargetScoreResult;

    auto parse_loss_kind_obj = [](nb::handle h) -> LossKind {
      LossKind lk{};
      if (nb::try_cast(h, lk)) return lk;
      if (nb::isinstance<nb::str>(h)) {
        return tvb::fit::feat::parse_loss_kind(nb::cast<std::string>(h));
      }
      throw std::invalid_argument("loss must be a LossKind enum or string");
    };

    auto parse_fit_spatial_reduction =
        [parse_spatial_reduction](nb::handle h) -> tvb::SpatialReduction {
      if (h.is_none()) return tvb::SpatialReduction::None;
      tvb::SpatialReduction sr{};
      if (nb::try_cast(h, sr)) return sr;
      if (!nb::isinstance<nb::bool_>(h) && !nb::isinstance<nb::str>(h) &&
          !nb::ndarray_check(h) && PyIndex_Check(h.ptr())) {
        const int64_t iv = py_to_i64_scalar(h, "spatial_reduction");
        switch (iv) {
          case 0:
            return tvb::SpatialReduction::None;
          case 1:
            return tvb::SpatialReduction::Mean;
          case 2:
            return tvb::SpatialReduction::MeanStd;
          case 3:
            return tvb::SpatialReduction::RoiSubset;
          default:
            throw std::invalid_argument(
                "Unsupported SpatialReduction integer value");
        }
      }
      return parse_spatial_reduction(h);
    };

    auto parse_freq_mask_bool =
        [](nb::handle h) -> std::optional<std::vector<uint8_t>> {
      if (h.is_none()) return std::nullopt;
      std::vector<uint8_t> mask = to_u8_vec(h);
      for (uint8_t b : mask) {
        if (b > 1u) {
          throw std::invalid_argument(
              "freq_mask_bool entries must be bool or 0/1");
        }
      }
      return mask;
    };

    auto assign_shaped_f64 = [](std::vector<double> &buf,
                                std::vector<size_t> &shape, nb::handle v,
                                bool allow_none, const char *ctx) {
      if (v.is_none()) {
        if (!allow_none) {
          throw std::invalid_argument(std::string(ctx) + " must not be None");
        }
        buf.clear();
        shape.clear();
        return;
      }
      if (!nb::ndarray_check(v) && !is_non_string_sequence(v)) {
        buf = {py_to_f64_scalar(v, ctx)};
        shape.clear();
        return;
      }
      std::vector<size_t> sh;
      std::vector<double> data = to_double_vec(v, &sh);
      buf = std::move(data);
      shape = std::move(sh);
    };

    auto vec_to_f64_shaped_checked = [vec_to_f64_shaped](
                                         const std::vector<double> &v,
                                         const std::vector<size_t> &shape,
                                         const char *ctx) {
      const std::vector<size_t> eff_sh =
          shape.empty() ? std::vector<size_t>{v.size()} : shape;
      const size_t expected =
          tvb::fit::feat::detail::checked_shape_size(eff_sh, ctx);
      if (v.size() != expected) {
        throw std::invalid_argument(
            std::string(ctx) + ": buffer size (" + std::to_string(v.size()) +
            ") does not match shape product (" + std::to_string(expected) +
            ")");
      }
      return vec_to_f64_shaped(v, eff_sh);
    };

    auto parse_voi_indices = [](nb::handle v) -> std::vector<int64_t> {
      if (v.is_none()) return {};
      if (!nb::ndarray_check(v) && !is_non_string_sequence(v)) {
        return {py_to_i64_scalar(v, "voi_indices")};
      }
      return to_integer_vec<int64_t>(v);
    };

    nb::enum_<LossKind>(fit, "LossKind")
        .value("Mse", LossKind::Mse)
        .value("L1", LossKind::L1)
        .value("Huber", LossKind::Huber)
        .value("ZscoreMse", LossKind::ZscoreMse)
        .value("Pearson", LossKind::Pearson)
        .value("Cosine", LossKind::Cosine)
        .value("EnvelopePhase", LossKind::EnvelopePhase);

    fit.def("parse_loss_kind", &tvb::fit::feat::parse_loss_kind,
            nb::arg("name"));

    auto cls_feat_opt = nb::class_<FeatureOptions>(fit, "FeatureOptions");
    cls_feat_opt.def(nb::init<>())
        .def(
            "__init__",
            [parse_freq_mask_bool, assign_shaped_f64,
             parse_fit_spatial_reduction](
                FeatureOptions *self, std::optional<double> fs,
                std::optional<double> dt, std::optional<double> t_start,
                std::optional<double> t_stop, std::optional<double> lo,
                std::optional<double> hi, nb::object freq_mask_bool,
                nb::object freq_mask_indices, int nperseg, int noverlap,
                bool log_psd, double log_eps, double soft_peak_temp,
                bool detrend_mean, std::optional<std::string> taper,
                bool normalize, int order, bool fisher, double surrogates_temp,
                double huber_delta, std::optional<bool> fisher_z,
                std::optional<double> fc_shrinkage,
                std::optional<bool> fc_matrix, nb::object sc_tril,
                std::optional<int> fcd_win_samples,
                std::optional<int> fcd_step_samples, int fcd_p_order,
                std::optional<double> eps, double loss_delta,
                std::optional<double> loss_eps, nb::object loss_weights,
                nb::object loss_weights_shape, nb::object spatial_reduction,
                nb::object roi_indices) {
              FeatureOptions tmp;
              tmp.fs = fs;
              tmp.dt = dt;
              tmp.t_start = t_start;
              tmp.t_stop = t_stop;
              tmp.lo = lo;
              tmp.hi = hi;
              tmp.freq_mask_bool = parse_freq_mask_bool(freq_mask_bool);
              if (!freq_mask_indices.is_none()) {
                tmp.freq_mask_indices =
                    to_integer_vec<int64_t>(freq_mask_indices);
              }
              tmp.nperseg = nperseg;
              tmp.noverlap = noverlap;
              tmp.log_psd = log_psd;
              tmp.log_eps = log_eps;
              tmp.soft_peak_temp = soft_peak_temp;
              tmp.detrend_mean = detrend_mean;
              tmp.taper = std::move(taper);
              tmp.normalize = normalize;
              tmp.order = order;
              tmp.fisher = fisher;
              tmp.surrogates_temp = surrogates_temp;
              tmp.huber_delta = huber_delta;
              tmp.fisher_z = fisher_z;
              tmp.fc_shrinkage = fc_shrinkage;
              tmp.fc_matrix = fc_matrix;
              if (!sc_tril.is_none()) {
                tmp.sc_tril = to_double_vec(sc_tril);
              }
              tmp.fcd_win_samples = fcd_win_samples;
              tmp.fcd_step_samples = fcd_step_samples;
              tmp.fcd_p_order = fcd_p_order;
              tmp.eps = eps;
              tmp.loss_delta = loss_delta;
              tmp.loss_eps = loss_eps;
              if (!loss_weights.is_none()) {
                assign_shaped_f64(tmp.loss_weights, tmp.loss_weights_shape,
                                  loss_weights, /*allow_none=*/true,
                                  "FeatureOptions.loss_weights");
              }
              if (!loss_weights_shape.is_none()) {
                tmp.loss_weights_shape = to_size_vec(loss_weights_shape);
              }
              tmp.spatial_reduction =
                  parse_fit_spatial_reduction(spatial_reduction);
              if (!roi_indices.is_none()) {
                tmp.roi_indices = to_integer_vec<int64_t>(roi_indices);
              }
              new (self) FeatureOptions(std::move(tmp));
            },
            nb::arg("fs") = nb::none(), nb::arg("dt") = nb::none(),
            nb::arg("t_start") = nb::none(), nb::arg("t_stop") = nb::none(),
            nb::arg("lo") = nb::none(), nb::arg("hi") = nb::none(),
            nb::arg("freq_mask_bool") = nb::none(),
            nb::arg("freq_mask_indices") = nb::none(),
            nb::arg("nperseg") = kDefaultWelchNperseg,
            nb::arg("noverlap") = kDefaultWelchNoverlap,
            nb::arg("log_psd") = kDefaultWelchLog,
            nb::arg("log_eps") = kDefaultLogEps,
            nb::arg("soft_peak_temp") = kDefaultSoftPeakTemp,
            nb::arg("detrend_mean") = true, nb::arg("taper") = nb::none(),
            nb::arg("normalize") = false, nb::arg("order") = 4,
            nb::arg("fisher") = true, nb::arg("surrogates_temp") = 0.05,
            nb::arg("huber_delta") = 1.0, nb::arg("fisher_z") = nb::none(),
            nb::arg("fc_shrinkage") = nb::none(),
            nb::arg("fc_matrix") = nb::none(), nb::arg("sc_tril") = nb::none(),
            nb::arg("fcd_win_samples") = nb::none(),
            nb::arg("fcd_step_samples") = nb::none(),
            nb::arg("fcd_p_order") = 2, nb::arg("eps") = nb::none(),
            nb::arg("loss_delta") = 1.0, nb::arg("loss_eps") = nb::none(),
            nb::arg("loss_weights") = nb::none(),
            nb::arg("loss_weights_shape") = nb::none(),
            nb::arg("spatial_reduction") = nb::none(),
            nb::arg("roi_indices") = nb::none());
    def_opt_rw(cls_feat_opt, "fs", &FeatureOptions::fs);
    def_opt_rw(cls_feat_opt, "dt", &FeatureOptions::dt);
    def_opt_rw(cls_feat_opt, "t_start", &FeatureOptions::t_start);
    def_opt_rw(cls_feat_opt, "t_stop", &FeatureOptions::t_stop);
    def_opt_rw(cls_feat_opt, "lo", &FeatureOptions::lo);
    def_opt_rw(cls_feat_opt, "hi", &FeatureOptions::hi);
    cls_feat_opt
        .def_prop_rw(
            "freq_mask_bool",
            [](const FeatureOptions &o) -> nb::object {
              if (!o.freq_mask_bool.has_value()) return nb::none();
              const auto &v = *o.freq_mask_bool;
              auto arr = make_owned_array<bool>({v.size()});
              bool *dst = arr.data();
              for (size_t i = 0u; i < v.size(); ++i) {
                dst[i] = (v[i] != 0u);
              }
              return nb::cast(arr, nb::rv_policy::move);
            },
            [parse_freq_mask_bool](FeatureOptions &o, nb::handle v) {
              o.freq_mask_bool = parse_freq_mask_bool(v);
            })
        .def_prop_rw(
            "freq_mask_indices",
            [](const FeatureOptions &o) { return o.freq_mask_indices; },
            [](FeatureOptions &o, nb::handle v) {
              if (v.is_none()) {
                o.freq_mask_indices = std::nullopt;
              } else {
                o.freq_mask_indices = to_integer_vec<int64_t>(v);
              }
            })
        .def_rw("nperseg", &FeatureOptions::nperseg)
        .def_rw("noverlap", &FeatureOptions::noverlap)
        .def_rw("log_psd", &FeatureOptions::log_psd)
        .def_rw("log_eps", &FeatureOptions::log_eps)
        .def_rw("soft_peak_temp", &FeatureOptions::soft_peak_temp)
        .def_rw("detrend_mean", &FeatureOptions::detrend_mean);
    def_opt_rw(cls_feat_opt, "taper", &FeatureOptions::taper);
    cls_feat_opt
        .def_rw("normalize", &FeatureOptions::normalize)
        .def_rw("order", &FeatureOptions::order)
        .def_rw("fisher", &FeatureOptions::fisher)
        .def_rw("surrogates_temp", &FeatureOptions::surrogates_temp)
        .def_rw("huber_delta", &FeatureOptions::huber_delta);
    def_opt_rw(cls_feat_opt, "fisher_z", &FeatureOptions::fisher_z);
    def_opt_rw(cls_feat_opt, "fc_shrinkage", &FeatureOptions::fc_shrinkage);
    def_opt_rw(cls_feat_opt, "fc_matrix", &FeatureOptions::fc_matrix);
    cls_feat_opt.def_prop_rw(
        "sc_tril", [](const FeatureOptions &o) { return o.sc_tril; },
        [](FeatureOptions &o, nb::handle v) {
          o.sc_tril = v.is_none() ? std::vector<double>{} : to_double_vec(v);
        });
    def_opt_rw(cls_feat_opt, "fcd_win_samples",
               &FeatureOptions::fcd_win_samples);
    def_opt_rw(cls_feat_opt, "fcd_step_samples",
               &FeatureOptions::fcd_step_samples);
    cls_feat_opt.def_rw("fcd_p_order", &FeatureOptions::fcd_p_order);
    def_opt_rw(cls_feat_opt, "eps", &FeatureOptions::eps);
    cls_feat_opt.def_rw("loss_delta", &FeatureOptions::loss_delta);
    def_opt_rw(cls_feat_opt, "loss_eps", &FeatureOptions::loss_eps);
    cls_feat_opt
        .def_prop_rw(
            "loss_weights",
            [vec_to_f64_shaped_checked](const FeatureOptions &o) -> nb::object {
              if (o.loss_weights.empty() && o.loss_weights_shape.empty()) {
                return nb::none();
              }
              return vec_to_f64_shaped_checked(o.loss_weights,
                                               o.loss_weights_shape,
                                               "FeatureOptions.loss_weights");
            },
            [assign_shaped_f64](FeatureOptions &o, nb::handle v) {
              assign_shaped_f64(o.loss_weights, o.loss_weights_shape, v,
                                /*allow_none=*/true,
                                "FeatureOptions.loss_weights");
            })
        .def_prop_rw(
            "loss_weights_shape",
            [](const FeatureOptions &o) { return o.loss_weights_shape; },
            [](FeatureOptions &o, nb::handle v) {
              o.loss_weights_shape = to_size_vec(v);
            })
        .def_prop_rw(
            "spatial_reduction",
            [](const FeatureOptions &o) { return o.spatial_reduction; },
            [parse_fit_spatial_reduction](FeatureOptions &o, nb::handle v) {
              o.spatial_reduction = parse_fit_spatial_reduction(v);
            })
        .def_prop_rw(
            "roi_indices",
            [](const FeatureOptions &o) { return o.roi_indices; },
            [](FeatureOptions &o, nb::handle v) {
              o.roi_indices = v.is_none() ? std::vector<int64_t>{}
                                          : to_integer_vec<int64_t>(v);
            });

    auto cls_traj_spec =
        nb::class_<TrajectoryTargetSpec>(fit, "TrajectoryTargetSpec");
    cls_traj_spec.def(nb::init<>())
        .def(
            "__init__",
            [assign_shaped_f64, parse_loss_kind_obj](
                TrajectoryTargetSpec *self, nb::object target_data,
                nb::object target_shape, int monitor_idx, nb::object loss,
                double weight, nb::object weights, nb::object weights_shape,
                double delta, double w_env, double w_phase, double eps,
                std::optional<int64_t> voi, std::optional<int64_t> mode) {
              TrajectoryTargetSpec tmp;
              if (!target_data.is_none()) {
                assign_shaped_f64(tmp.target_data, tmp.target_shape,
                                  target_data, /*allow_none=*/false,
                                  "TrajectoryTargetSpec.target_data");
              }
              if (!target_shape.is_none()) {
                tmp.target_shape = to_size_vec(target_shape);
              }
              tmp.monitor_idx = monitor_idx;
              tmp.loss =
                  loss.is_none() ? LossKind::Mse : parse_loss_kind_obj(loss);
              tmp.weight = weight;
              if (!weights.is_none()) {
                assign_shaped_f64(tmp.weights, tmp.weights_shape, weights,
                                  /*allow_none=*/true,
                                  "TrajectoryTargetSpec.weights");
              }
              if (!weights_shape.is_none()) {
                tmp.weights_shape = to_size_vec(weights_shape);
              }
              tmp.delta = delta;
              tmp.w_env = w_env;
              tmp.w_phase = w_phase;
              tmp.eps = eps;
              tmp.voi = voi;
              tmp.mode = mode;
              new (self) TrajectoryTargetSpec(std::move(tmp));
            },
            nb::arg("target_data") = nb::none(),
            nb::arg("target_shape") = nb::none(), nb::arg("monitor_idx") = 0,
            nb::arg("loss") = LossKind::Mse, nb::arg("weight") = 1.0,
            nb::arg("weights") = nb::none(),
            nb::arg("weights_shape") = nb::none(), nb::arg("delta") = 1.0,
            nb::arg("w_env") = 1.0, nb::arg("w_phase") = 1.0,
            nb::arg("eps") = 1e-6, nb::arg("voi") = nb::none(),
            nb::arg("mode") = nb::none())
        .def_prop_rw(
            "target_data",
            [vec_to_f64_shaped_checked](const TrajectoryTargetSpec &s) {
              return vec_to_f64_shaped_checked(
                  s.target_data, s.target_shape,
                  "TrajectoryTargetSpec.target_data");
            },
            [assign_shaped_f64](TrajectoryTargetSpec &s, nb::handle v) {
              assign_shaped_f64(s.target_data, s.target_shape, v,
                                /*allow_none=*/false,
                                "TrajectoryTargetSpec.target_data");
            })
        .def_prop_rw(
            "target_shape",
            [](const TrajectoryTargetSpec &s) { return s.target_shape; },
            [](TrajectoryTargetSpec &s, nb::handle v) {
              s.target_shape = to_size_vec(v);
            })
        .def_rw("monitor_idx", &TrajectoryTargetSpec::monitor_idx)
        .def_prop_rw(
            "loss", [](const TrajectoryTargetSpec &s) { return s.loss; },
            [parse_loss_kind_obj](TrajectoryTargetSpec &s, nb::handle v) {
              s.loss = parse_loss_kind_obj(v);
            })
        .def_rw("weight", &TrajectoryTargetSpec::weight)
        .def_prop_rw(
            "weights",
            [vec_to_f64_shaped_checked](
                const TrajectoryTargetSpec &s) -> nb::object {
              if (s.weights.empty() && s.weights_shape.empty()) {
                return nb::none();
              }
              return vec_to_f64_shaped_checked(
                  s.weights, s.weights_shape, "TrajectoryTargetSpec.weights");
            },
            [assign_shaped_f64](TrajectoryTargetSpec &s, nb::handle v) {
              assign_shaped_f64(s.weights, s.weights_shape, v,
                                /*allow_none=*/true,
                                "TrajectoryTargetSpec.weights");
            })
        .def_prop_rw(
            "weights_shape",
            [](const TrajectoryTargetSpec &s) { return s.weights_shape; },
            [](TrajectoryTargetSpec &s, nb::handle v) {
              s.weights_shape = to_size_vec(v);
            })
        .def_rw("delta", &TrajectoryTargetSpec::delta)
        .def_rw("w_env", &TrajectoryTargetSpec::w_env)
        .def_rw("w_phase", &TrajectoryTargetSpec::w_phase)
        .def_rw("eps", &TrajectoryTargetSpec::eps);
    def_opt_rw(cls_traj_spec, "voi", &TrajectoryTargetSpec::voi);
    def_opt_rw(cls_traj_spec, "mode", &TrajectoryTargetSpec::mode);

    auto cls_feat_spec =
        nb::class_<FeatureTargetSpec>(fit, "FeatureTargetSpec");
    cls_feat_spec.def(nb::init<>())
        .def(
            "__init__",
            [assign_shaped_f64, parse_loss_kind_obj, parse_voi_indices](
                FeatureTargetSpec *self, std::string feature,
                nb::object target_value, nb::object target_shape,
                int monitor_idx, nb::object loss, double weight,
                nb::object options, nb::object voi_indices,
                std::optional<int64_t> mode, nb::object voi) {
              FeatureTargetSpec tmp;
              tmp.feature = std::move(feature);
              if (!target_value.is_none()) {
                assign_shaped_f64(tmp.target_value, tmp.target_shape,
                                  target_value, /*allow_none=*/false,
                                  "FeatureTargetSpec.target_value");
              }
              if (!target_shape.is_none()) {
                tmp.target_shape = to_size_vec(target_shape);
              }
              tmp.monitor_idx = monitor_idx;
              tmp.loss =
                  loss.is_none() ? LossKind::Mse : parse_loss_kind_obj(loss);
              tmp.weight = weight;
              if (!options.is_none()) {
                tmp.options = nb::cast<FeatureOptions>(options);
              }
              if (!voi_indices.is_none() && !voi.is_none()) {
                throw std::invalid_argument(
                    "FeatureTargetSpec: specify at most one of voi_indices or "
                    "voi");
              }
              if (!voi_indices.is_none()) {
                tmp.voi_indices = parse_voi_indices(voi_indices);
              } else if (!voi.is_none()) {
                tmp.voi_indices = parse_voi_indices(voi);
              }
              tmp.mode = mode;
              new (self) FeatureTargetSpec(std::move(tmp));
            },
            nb::arg("feature") = "", nb::arg("target_value") = nb::none(),
            nb::arg("target_shape") = nb::none(), nb::arg("monitor_idx") = 0,
            nb::arg("loss") = LossKind::Mse, nb::arg("weight") = 1.0,
            nb::arg("options") = nb::none(),
            nb::arg("voi_indices") = nb::none(), nb::arg("mode") = nb::none(),
            nb::arg("voi") = nb::none())
        .def_rw("feature", &FeatureTargetSpec::feature)
        .def_prop_rw(
            "target_value",
            [vec_to_f64_shaped_checked](const FeatureTargetSpec &s) {
              return vec_to_f64_shaped_checked(
                  s.target_value, s.target_shape,
                  "FeatureTargetSpec.target_value");
            },
            [assign_shaped_f64](FeatureTargetSpec &s, nb::handle v) {
              assign_shaped_f64(s.target_value, s.target_shape, v,
                                /*allow_none=*/false,
                                "FeatureTargetSpec.target_value");
            })
        .def_prop_rw(
            "target_shape",
            [](const FeatureTargetSpec &s) { return s.target_shape; },
            [](FeatureTargetSpec &s, nb::handle v) {
              s.target_shape = to_size_vec(v);
            })
        .def_rw("monitor_idx", &FeatureTargetSpec::monitor_idx)
        .def_prop_rw(
            "loss", [](const FeatureTargetSpec &s) { return s.loss; },
            [parse_loss_kind_obj](FeatureTargetSpec &s, nb::handle v) {
              s.loss = parse_loss_kind_obj(v);
            })
        .def_rw("weight", &FeatureTargetSpec::weight)
        .def_rw("options", &FeatureTargetSpec::options)
        .def_prop_rw(
            "voi_indices",
            [](const FeatureTargetSpec &s) { return s.voi_indices; },
            [parse_voi_indices](FeatureTargetSpec &s, nb::handle v) {
              s.voi_indices = parse_voi_indices(v);
            })
        .def_prop_rw(
            "voi",
            [](const FeatureTargetSpec &s) -> nb::object {
              if (s.voi_indices.empty()) return nb::none();
              if (s.voi_indices.size() == 1u) return nb::cast(s.voi_indices[0]);
              return nb::cast(s.voi_indices);
            },
            [parse_voi_indices](FeatureTargetSpec &s, nb::handle v) {
              s.voi_indices = parse_voi_indices(v);
            })
        .def(
            "set_voi",
            [parse_voi_indices](FeatureTargetSpec &s, nb::handle v) {
              s.voi_indices = parse_voi_indices(v);
            },
            nb::arg("voi") = nb::none());
    def_opt_rw(cls_feat_spec, "mode", &FeatureTargetSpec::mode);

    // Standalone Tier-2a & Direct Tier-2b Target Evaluators
    fit.def(
        "compute_feature_vjp_2d",
        [parse_tc, vec_to_f64_shaped](nb::handle y_h,
                                      const std::string &feature,
                                      nb::object options_obj,
                                      nb::object grad_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          FeatureOptions opt = options_obj.is_none()
                                   ? FeatureOptions{}
                                   : nb::cast<FeatureOptions>(options_obj);
          const bool has_grad = !grad_h.is_none();
          std::vector<double> gf;
          if (has_grad) {
            if (!nb::ndarray_check(grad_h) &&
                !is_non_string_sequence(grad_h)) {
              gf = {py_to_f64_scalar(grad_h,
                                     "compute_feature_vjp_2d grad_feat")};
            } else {
              std::vector<size_t> gf_sh;
              gf = to_double_vec(grad_h, &gf_sh);
            }
          }
          tvb::fit::feat::FeatureVjp2dResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::compute_feature_vjp_2d(
                feature, y.data(), T, C,
                (has_grad && !gf.empty()) ? gf.data() : nullptr, gf.size(),
                opt);
          }
          if (has_grad && gf.size() != res.features.size()) {
            throw std::invalid_argument(
                "compute_feature_vjp_2d: grad_feat length mismatch for '" +
                feature + "' (" + std::to_string(gf.size()) +
                " vs expected " + std::to_string(res.features.size()) + ")");
          }
          nb::object g_out =
              has_grad ? vec_to_f64_shaped(res.grad_input, sh) : nb::none();
          return nb::make_tuple(
              vec_to_f64_shaped(res.features, res.feat_shape), g_out);
        },
        nb::arg("y"), nb::arg("feature"),
        nb::arg("options") = FeatureOptions{},
        nb::arg("grad_feat") = nb::none());

    fit.def(
        "extract_feature_target",
        [vec_to_f64_shaped](const FeatureTargetSpec &spec, nb::handle data_h,
                            nb::handle times_h) {
          ContigFpView dv =
              extract_contig_fp_view(data_h, "extract_feature_target data");
          ContigF64View tv =
              extract_contig_f64_view(times_h, "extract_feature_target times");
          if (!times_h.is_none() && tv.shape.size() != 1u) {
            throw std::invalid_argument(
                "extract_feature_target: times must be 1D float64 array or "
                "None");
          }
          static constexpr double kEmptyTimesDummy = 0.0;
          const double *t_ptr =
              times_h.is_none()
                  ? nullptr
                  : ((tv.total_elems > 0u) ? tv.ptr : &kEmptyTimesDummy);
          const size_t n_times = times_h.is_none() ? 0u : tv.total_elems;
          tvb::fit::feat::FeatureExtractResult res;
          {
            nb::gil_scoped_release nogil;
            if (dv.is_f32) {
              res = tvb::fit::feat::extract_feature_target(
                  spec, t_ptr, n_times, dv.f32, dv.shape);
            } else {
              res = tvb::fit::feat::extract_feature_target(
                  spec, t_ptr, n_times, dv.f64, dv.shape);
            }
          }
          return vec_to_f64_shaped(res.features, res.shape);
        },
        nb::arg("spec"), nb::arg("data"), nb::arg("times") = nb::none());

    auto eval_with_cotan = [](const ContigFpView &dv, bool compute_grad,
                              auto &&fn) -> nb::tuple {
      if (!compute_grad) {
        double loss = 0.0;
        {
          nb::gil_scoped_release nogil;
          loss = fn(nullptr);
        }
        return nb::make_tuple(loss, nb::none());
      }
      auto cot_arr = make_owned_array<float>(dv.shape);
      float *cot_ptr = (dv.total_elems > 0u) ? cot_arr.data() : nullptr;
      double loss = 0.0;
      {
        nb::gil_scoped_release nogil;
        loss = fn(cot_ptr);
      }
      return nb::make_tuple(loss, nb::cast(cot_arr, nb::rv_policy::move));
    };

    fit.def(
        "eval_feature_target",
        [eval_with_cotan](const FeatureTargetSpec &spec, nb::handle times_h,
                          nb::handle data_h, bool compute_grad) {
          ContigFpView dv =
              extract_contig_fp_view(data_h, "eval_feature_target data");
          ContigF64View tv =
              extract_contig_f64_view(times_h, "eval_feature_target times");
          if (!times_h.is_none() && tv.shape.size() != 1u) {
            throw std::invalid_argument(
                "eval_feature_target: times must be 1D float64 array or None");
          }
          static constexpr double kEmptyTimesDummy = 0.0;
          const double *t_ptr =
              times_h.is_none()
                  ? nullptr
                  : ((tv.total_elems > 0u) ? tv.ptr : &kEmptyTimesDummy);
          const size_t n_times = times_h.is_none() ? 0u : tv.total_elems;
          auto run_eval = [&](float *cot_ptr) -> double {
            if (dv.is_f32) {
              return tvb::fit::feat::eval_feature_target(
                  spec, t_ptr, n_times, dv.f32, dv.shape, cot_ptr);
            }
            return tvb::fit::feat::eval_feature_target(
                spec, t_ptr, n_times, dv.f64, dv.shape, cot_ptr);
          };
          return eval_with_cotan(dv, compute_grad, run_eval);
        },
        nb::arg("spec"), nb::arg("times").none(), nb::arg("data"),
        nb::arg("compute_grad") = true);

    fit.def(
        "eval_trajectory_target",
        [eval_with_cotan](const TrajectoryTargetSpec &spec, nb::handle data_h,
                          bool compute_grad) {
          ContigFpView dv =
              extract_contig_fp_view(data_h, "eval_trajectory_target data");
          auto run_eval = [&](float *cot_ptr) -> double {
            if (dv.is_f32) {
              return tvb::fit::feat::eval_trajectory_target(spec, dv.f32,
                                                            dv.shape, cot_ptr);
            }
            return tvb::fit::feat::eval_trajectory_target(spec, dv.f64,
                                                          dv.shape, cot_ptr);
          };
          return eval_with_cotan(dv, compute_grad, run_eval);
        },
        nb::arg("spec"), nb::arg("data"), nb::arg("compute_grad") = true);

    // Fused Multi-Seed Adjoint & Sweep Target Scoring
    nb::class_<FusedAdjointSeedTask>(fit, "FusedAdjointSeedTask")
        .def(nb::init<>())
        .def(
            "__init__",
            [](FusedAdjointSeedTask *self,
               std::shared_ptr<const CompiledNetwork> net,
               std::shared_ptr<const MonitorPlan> plan, AdjointConfig config,
               nb::object final_state_cotangents) {
              FusedAdjointSeedTask tmp;
              tmp.net = std::move(net);
              tmp.plan = std::move(plan);
              tmp.config = std::move(config);
              tmp.final_state_cotangents = to_float_vec_list(
                  final_state_cotangents, "final-state cotangent arrays");
              new (self) FusedAdjointSeedTask(std::move(tmp));
            },
            nb::arg("net") = nb::none(), nb::arg("plan") = nb::none(),
            nb::arg("config") = AdjointConfig{},
            nb::arg("final_state_cotangents") = nb::none())
        .def_prop_rw(
            "net", [](const FusedAdjointSeedTask &t) { return t.net; },
            [](FusedAdjointSeedTask &t, nb::handle v) {
              t.net = v.is_none()
                          ? std::shared_ptr<const CompiledNetwork>{}
                          : nb::cast<std::shared_ptr<const CompiledNetwork>>(v);
            })
        .def_prop_rw(
            "plan", [](const FusedAdjointSeedTask &t) { return t.plan; },
            [](FusedAdjointSeedTask &t, nb::handle v) {
              t.plan = v.is_none()
                           ? std::shared_ptr<const MonitorPlan>{}
                           : nb::cast<std::shared_ptr<const MonitorPlan>>(v);
            })
        .def_rw("config", &FusedAdjointSeedTask::config)
        .def_prop_rw(
            "final_state_cotangents",
            [](const FusedAdjointSeedTask &t) {
              return t.final_state_cotangents;
            },
            [](FusedAdjointSeedTask &t, nb::handle v) {
              t.final_state_cotangents =
                  to_float_vec_list(v, "final-state cotangent arrays");
            });

    nb::class_<FusedAdjointEvalResult>(fit, "FusedAdjointEvalResult")
        .def_ro("data_loss", &FusedAdjointEvalResult::data_loss)
        .def_prop_ro("target_losses",
                     [vec_to_f64_shaped](const FusedAdjointEvalResult &r) {
                       return vec_to_f64_shaped(r.target_losses,
                                                {r.target_losses.size()});
                     })
        .def_prop_ro("per_seed_losses",
                     [vec_to_f64_shaped](const FusedAdjointEvalResult &r) {
                       return vec_to_f64_shaped(r.per_seed_losses,
                                                {r.per_seed_losses.size()});
                     })
        .def_ro("seed_results", &FusedAdjointEvalResult::seed_results);

    auto extract_fit_targets =
        [](nb::handle targets_h) -> std::vector<FitTargetVariant> {
      std::vector<FitTargetVariant> out;
      if (targets_h.is_none()) return out;
      if (!is_non_string_sequence(targets_h)) {
        throw std::invalid_argument(
            "targets must be a sequence of TrajectoryTargetSpec or "
            "FeatureTargetSpec");
      }
      nb::sequence seq = nb::borrow<nb::sequence>(targets_h);
      out.reserve(nb::len(seq));
      for (nb::handle item : seq) {
        if (nb::isinstance<TrajectoryTargetSpec>(item)) {
          out.emplace_back(nb::cast<TrajectoryTargetSpec>(item));
        } else if (nb::isinstance<FeatureTargetSpec>(item)) {
          out.emplace_back(nb::cast<FeatureTargetSpec>(item));
        } else {
          throw std::invalid_argument(
              "targets elements must be TrajectoryTargetSpec or "
              "FeatureTargetSpec");
        }
      }
      return out;
    };

    fit.def(
        "run_fused_adjoint_targets",
        [extract_fit_targets](std::shared_ptr<const CompiledNetwork> net,
                              std::shared_ptr<const MonitorPlan> plan,
                              nb::handle tasks_h, nb::handle targets_h,
                              bool compute_grad,
                              AdjointBatchConfig batch_cfg) {
          auto tasks = to_obj_vec<FusedAdjointSeedTask>(tasks_h);
          auto targets = extract_fit_targets(targets_h);
          FusedAdjointEvalResult res;
#ifdef __EMSCRIPTEN__
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::optim::run_fused_adjoint_targets(
                std::move(net), std::move(plan), tasks, targets, compute_grad,
                batch_cfg);
          }
#else
          std::atomic<bool> done{false};
          std::atomic<bool> cancel{false};
          std::exception_ptr worker_exc = nullptr;
          std::thread coord([&]() {
            try {
              res = tvb::fit::optim::run_fused_adjoint_targets(
                  net, plan, tasks, targets, compute_grad, batch_cfg, &cancel);
            } catch (...) {
              worker_exc = std::current_exception();
            }
            done.store(true, std::memory_order_release);
          });
          bool aborted_py = false;
          while (!done.load(std::memory_order_acquire)) {
            {
              nb::gil_scoped_release nogil;
              std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (PyErr_CheckSignals() != 0) {
              cancel.store(true, std::memory_order_release);
              aborted_py = true;
              break;
            }
          }
          {
            nb::gil_scoped_release nogil;
            coord.join();
          }
          if (aborted_py) throw nb::python_error();
          if (worker_exc) std::rethrow_exception(worker_exc);
#endif
          return res;
        },
        nb::arg("net").none(), nb::arg("plan").none(), nb::arg("tasks"),
        nb::arg("targets"), nb::arg("compute_grad") = true,
        nb::arg("batch_cfg") = AdjointBatchConfig{});

    nb::class_<SweepTargetScoreResult>(fit, "SweepTargetScoreResult")
        .def_ro("n_sweep", &SweepTargetScoreResult::n_sweep)
        .def_ro("n_targets", &SweepTargetScoreResult::n_targets)
        .def_prop_ro(
            "data_losses",
            [vec_to_f64_shaped_checked](const SweepTargetScoreResult &r) {
              const size_t ns = static_cast<size_t>(std::max(0, r.n_sweep));
              return vec_to_f64_shaped_checked(
                  r.data_losses, {ns}, "SweepTargetScoreResult.data_losses");
            })
        .def_prop_ro(
            "target_losses",
            [vec_to_f64_shaped_checked](const SweepTargetScoreResult &r) {
              const size_t ns = static_cast<size_t>(std::max(0, r.n_sweep));
              const size_t nt = static_cast<size_t>(std::max(0, r.n_targets));
              return vec_to_f64_shaped_checked(
                  r.target_losses, {ns, nt},
                  "SweepTargetScoreResult.target_losses");
            })
        .def_prop_ro("ranking",
                     [](const SweepTargetScoreResult &r) {
                       auto arr =
                           make_owned_array<int64_t>({r.ranking.size()});
                       int64_t *dst = arr.data();
                       for (size_t i = 0u; i < r.ranking.size(); ++i) {
                         dst[i] = checked_int_cast<int64_t>(r.ranking[i]);
                       }
                       return nb::cast(arr, nb::rv_policy::move);
                     })
        .def_ro("best_index", &SweepTargetScoreResult::best_index)
        .def_ro("best_loss", &SweepTargetScoreResult::best_loss);

    fit.def(
        "score_targets_on_sweep",
        [extract_fit_targets](const SweepResult &sweep_result,
                              nb::handle targets_h,
                              std::shared_ptr<const MonitorPlan> plan,
                              int burn_in_steps, int n_steps,
                              int max_workers) {
          auto targets = extract_fit_targets(targets_h);
          SweepTargetScoreResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::optim::score_targets_on_sweep(
                sweep_result, targets, plan.get(), burn_in_steps, n_steps,
                max_workers);
          }
          return res;
        },
        nb::arg("sweep_result"), nb::arg("targets"),
        nb::arg("plan") = nb::none(), nb::arg("burn_in_steps") = 0,
        nb::arg("n_steps") = 0, nb::arg("max_workers") = 0);

    fit.def(
        "neural_ode_deriv_loss_grad",
        [vec_to_f64_shaped](
            const NeuralOdeSpec &spec, nb::handle weights_h, nb::handle x_h,
            nb::handle dx_target_h, nb::object c_h, nb::object params_h,
            nb::object lc_h, nb::object sample_weights_h, double l2_reg) {
          CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
          std::vector<float> w_vec;
          if (!weights_h.is_none()) {
            w_vec = to_float_vec(weights_h);
            if (w_vec.size() != cnode.weights.size()) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: weights length mismatch");
            }
            for (float v : w_vec) {
              if (!std::isfinite(v)) {
                throw std::invalid_argument(
                    "neural_ode_deriv_loss_grad: non-finite weight");
              }
            }
          } else {
            w_vec = cnode.weights;
          }

          const size_t sv = static_cast<size_t>(cnode.desc.n_svar);
          const size_t cv = static_cast<size_t>(cnode.desc.n_cvar);
          const size_t nlc = static_cast<size_t>(cnode.desc.n_lc);
          const size_t np = static_cast<size_t>(cnode.desc.n_parm);

          std::vector<float> x_vec = to_float_vec(x_h);
          if (x_vec.empty() || (x_vec.size() % sv) != 0u) {
            throw std::invalid_argument(
                "neural_ode_deriv_loss_grad: x size must be non-empty multiple of n_svar");
          }
          const size_t n_samples = x_vec.size() / sv;
          if (n_samples > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error(
                "neural_ode_deriv_loss_grad: n_samples overflow");
          }

          std::vector<float> y_vec = to_float_vec(dx_target_h);
          if (y_vec.size() != x_vec.size()) {
            throw std::invalid_argument(
                "neural_ode_deriv_loss_grad: dx_target size must match x");
          }

          std::vector<float> c_vec;
          if (cv > 0u && !c_h.is_none()) {
            c_vec = to_float_vec(c_h);
            if (c_vec.size() != n_samples * cv) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: c size must equal n_samples * n_cvar");
            }
          }
          std::vector<float> p_vec;
          if (np > 0u && !params_h.is_none()) {
            p_vec = to_float_vec(params_h);
            if (p_vec.size() != n_samples * np) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: params size must equal n_samples * n_parm");
            }
          }
          std::vector<float> lc_vec;
          if (nlc > 0u && !lc_h.is_none()) {
            lc_vec = to_float_vec(lc_h);
            if (lc_vec.size() != n_samples * nlc) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: lc size must equal n_samples * n_lc");
            }
          }
          if (!std::isfinite(l2_reg) || l2_reg < 0.0) {
            throw std::invalid_argument(
                "neural_ode_deriv_loss_grad: l2_reg must be finite and >= 0");
          }
          std::vector<float> sw_vec;
          if (!sample_weights_h.is_none()) {
            sw_vec = to_float_vec(sample_weights_h);
            if (sw_vec.size() != n_samples) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: sample_weights size must equal n_samples");
            }
            double wsum_chk = 0.0;
            for (float sw_v : sw_vec) {
              if (!std::isfinite(sw_v) || sw_v < 0.0f) {
                throw std::invalid_argument(
                    "neural_ode_deriv_loss_grad: sample_weights must be finite and >= 0");
              }
              wsum_chk += static_cast<double>(sw_v);
            }
            if (!(wsum_chk > 0.0)) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: sample_weights sum must be > 0");
            }
          }

          std::vector<double> grad(w_vec.size(), 0.0);
          double loss = 0.0;
          {
            nb::gil_scoped_release nogil;
            loss = ::tvb::neural_ode_deriv_mse_vjp(
                &cnode.desc, w_vec.data(), static_cast<int>(n_samples),
                x_vec.data(), c_vec.empty() ? nullptr : c_vec.data(),
                lc_vec.empty() ? nullptr : lc_vec.data(),
                p_vec.empty() ? nullptr : p_vec.data(), y_vec.data(),
                sw_vec.empty() ? nullptr : sw_vec.data(), l2_reg, grad.data());
          }
          return nb::make_tuple(loss, vec_to_f64_shaped(grad, {grad.size()}));
        },
        nb::arg("spec"), nb::arg("weights"), nb::arg("x"),
        nb::arg("dx_target"), nb::arg("c") = nb::none(),
        nb::arg("params") = nb::none(), nb::arg("lc") = nb::none(),
        nb::arg("sample_weights") = nb::none(), nb::arg("l2_reg") = 0.0);

    // -------------------------------------------------------------------------
    // Stan-Derived Pathfinder, Adaptive Multinomial NUTS, Stick-Breaking
    // Simplex, and GIL-Free CppFitPosterior (_cpp.fit)
    // -------------------------------------------------------------------------
    auto vec_to_i32_shaped = [](const std::vector<int32_t> &v,
                                const std::vector<size_t> &shape) {
      size_t expected = 1u;
      for (size_t s : shape) {
        expected = tvb::checked_mul_size(expected, s, "vec_to_i32_shaped");
      }
      if (v.size() != expected) {
        throw std::invalid_argument("vec_to_i32_shaped: shape size mismatch");
      }
      auto arr = make_owned_array<int32_t>(shape);
      if (!v.empty()) {
        std::memcpy(arr.data(), v.data(), v.size() * sizeof(int32_t));
      }
      return nb::cast(arr, nb::rv_policy::move);
    };
    auto vec_to_u8_shaped = [](const std::vector<uint8_t> &v,
                               const std::vector<size_t> &shape) {
      size_t expected = 1u;
      for (size_t s : shape) {
        expected = tvb::checked_mul_size(expected, s, "vec_to_u8_shaped");
      }
      if (v.size() != expected) {
        throw std::invalid_argument("vec_to_u8_shaped: shape size mismatch");
      }
      auto arr = make_owned_array<uint8_t>(shape);
      if (!v.empty()) {
        std::memcpy(arr.data(), v.data(), v.size() * sizeof(uint8_t));
      }
      return nb::cast(arr, nb::rv_policy::move);
    };
    auto vec_to_i64_shaped = [](const std::vector<int64_t> &v,
                                const std::vector<size_t> &shape) {
      size_t expected = 1u;
      for (size_t s : shape) {
        expected = tvb::checked_mul_size(expected, s, "vec_to_i64_shaped");
      }
      if (v.size() != expected) {
        throw std::invalid_argument("vec_to_i64_shaped: shape size mismatch");
      }
      auto arr = make_owned_array<int64_t>(shape);
      if (!v.empty()) {
        std::memcpy(arr.data(), v.data(), v.size() * sizeof(int64_t));
      }
      return nb::cast(arr, nb::rv_policy::move);
    };

    fit.def(
        "bijector_inverse",
        [vec_to_f64_shaped](nb::handle theta_h, nb::handle specs_h) {
          auto theta = to_double_vec(theta_h);
          auto specs = to_obj_vec<BijectorSpec>(specs_h);
          if (specs.size() != theta.size()) {
            throw std::invalid_argument(
                "bijector_inverse: theta and specs length mismatch");
          }
          std::vector<double> z(theta.size());
          tvb::fit::optim::bijector_inverse_vec(
              theta.data(), specs.data(), theta.size(), z.data());
          return vec_to_f64_shaped(z, {z.size()});
        },
        nb::arg("theta"), nb::arg("specs"));

    fit.def(
        "bijector_log_abs_det_jac_and_grad",
        [vec_to_f64_shaped](nb::handle z_h, nb::handle specs_h) {
          auto z = to_double_vec(z_h);
          auto specs = to_obj_vec<BijectorSpec>(specs_h);
          if (specs.size() != z.size()) {
            throw std::invalid_argument(
                "bijector_log_abs_det_jac_and_grad: z and specs length mismatch");
          }
          std::vector<double> grad(z.size(), 0.0);
          const double lj =
              tvb::fit::optim::bijector_log_abs_det_jac_and_grad(
                  z.data(), specs.data(), z.size(), grad.data());
          return nb::make_tuple(lj, vec_to_f64_shaped(grad, {grad.size()}));
        },
        nb::arg("z"), nb::arg("specs"));

    fit.def(
        "stick_breaking_simplex_forward",
        [vec_to_f64_shaped](nb::handle u_h) {
          auto u = to_double_vec(u_h);
          const size_t K = u.size() + 1u;
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_forward: u must be non-empty (K >= 2)");
          }
          std::vector<double> theta(K, 0.0);
          std::vector<double> z_stick(K, 0.0);
          tvb::fit::optim::stick_breaking_simplex_forward(
              u.data(), K, theta.data(), z_stick.data());
          return nb::make_tuple(vec_to_f64_shaped(theta, {K}),
                                vec_to_f64_shaped(z_stick, {K}));
        },
        nb::arg("u"));

    fit.def(
        "stick_breaking_simplex_inverse",
        [vec_to_f64_shaped](nb::handle theta_h, double eps) {
          auto theta = to_double_vec(theta_h);
          const size_t K = theta.size();
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_inverse: theta length must be >= 2");
          }
          std::vector<double> u(K - 1u, 0.0);
          tvb::fit::optim::stick_breaking_simplex_inverse(
              theta.data(), K, u.data(), eps);
          return vec_to_f64_shaped(u, {K - 1u});
        },
        nb::arg("theta"), nb::arg("eps") = 1e-12);

    fit.def(
        "stick_breaking_simplex_vjp",
        [vec_to_f64_shaped, req_f64_expected](nb::handle theta_h,
                                              nb::handle z_stick_h,
                                              nb::handle grad_theta_h) {
          auto theta = to_double_vec(theta_h);
          const size_t K = theta.size();
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_vjp: theta length must be >= 2");
          }
          auto z_stick = req_f64_expected(
              z_stick_h, K, "stick_breaking_simplex_vjp z_stick");
          auto g_th = req_f64_expected(
              grad_theta_h, K, "stick_breaking_simplex_vjp grad_theta");
          std::vector<double> grad_u(K - 1u, 0.0);
          tvb::fit::optim::stick_breaking_simplex_vjp(
              theta.data(), z_stick.data(), g_th.data(), K, grad_u.data());
          return vec_to_f64_shaped(grad_u, {K - 1u});
        },
        nb::arg("theta"), nb::arg("z_stick"), nb::arg("grad_theta"));

    fit.def(
        "stick_breaking_simplex_log_abs_det_jac_and_grad",
        [vec_to_f64_shaped](nb::handle u_h) {
          auto u = to_double_vec(u_h);
          const size_t K = u.size() + 1u;
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_log_abs_det_jac_and_grad: u must be non-empty");
          }
          std::vector<double> grad_u(K - 1u, 0.0);
          const double lj =
              tvb::fit::optim::stick_breaking_simplex_log_abs_det_jac_and_grad(
                  u.data(), K, grad_u.data());
          return nb::make_tuple(lj, vec_to_f64_shaped(grad_u, {K - 1u}));
        },
        nb::arg("u"));

    using tvb::fit::bayes::CppFitPosterior;
    using tvb::fit::bayes::CppFitPosteriorConfig;
    using tvb::fit::bayes::CppFitPriorKind;
    using tvb::fit::bayes::CppFitPriorSpec;
    using tvb::fit::bayes::CppFitSlotKind;
    using tvb::fit::bayes::CppFitSlotSpec;
    using tvb::fit::bayes::LbfgsConfig;
    using tvb::fit::bayes::LbfgsResult;
    using tvb::fit::bayes::LaplaceConfig;
    using tvb::fit::bayes::MetricKind;
    using tvb::fit::bayes::NutsConfig;
    using tvb::fit::bayes::PathfinderConfig;
    using tvb::fit::bayes::PsisResult;
    using LaplaceCppResult = tvb::fit::bayes::LaplaceResult;
    using NutsCppResult = tvb::fit::bayes::NutsResult;
    using PathfinderCppResult = tvb::fit::bayes::PathfinderResult;

    nb::class_<PsisResult>(fit, "PsisResult")
        .def_ro("pareto_k", &PsisResult::pareto_k)
        .def_prop_ro("weights",
                     [vec_to_f64_shaped](const PsisResult &r) {
                       return vec_to_f64_shaped(r.weights, {r.weights.size()});
                     })
        .def_prop_ro("log_weights",
                     [vec_to_f64_shaped](const PsisResult &r) {
                       return vec_to_f64_shaped(r.log_weights,
                                                {r.log_weights.size()});
                     });

    fit.def(
        "psis_smooth_weights",
        [](nb::handle log_ratios_h) {
          auto lr = to_double_vec(log_ratios_h);
          if (lr.empty()) {
            throw std::invalid_argument(
                "psis_smooth_weights: log_ratios must not be empty");
          }
          nb::gil_scoped_release nogil;
          return tvb::fit::bayes::psis_smooth_weights(lr.data(), lr.size());
        },
        nb::arg("log_ratios"));

    nb::enum_<MetricKind>(fit, "MetricKind")
        .value("UnitE", MetricKind::UnitE)
        .value("DiagE", MetricKind::DiagE)
        .value("DenseE", MetricKind::DenseE);

    nb::class_<LbfgsConfig>(fit, "LbfgsConfig")
        .def(nb::init<>())
        .def_rw("max_iters", &LbfgsConfig::max_iters)
        .def_rw("history_size", &LbfgsConfig::history_size)
        .def_rw("init_alpha", &LbfgsConfig::init_alpha)
        .def_rw("tol_obj", &LbfgsConfig::tol_obj)
        .def_rw("tol_rel_obj", &LbfgsConfig::tol_rel_obj)
        .def_rw("tol_grad", &LbfgsConfig::tol_grad)
        .def_rw("tol_rel_grad", &LbfgsConfig::tol_rel_grad)
        .def_rw("tol_param", &LbfgsConfig::tol_param)
        .def_rw("init_radius", &LbfgsConfig::init_radius)
        .def_rw("seed", &LbfgsConfig::seed)
        .def_rw("save_trajectory", &LbfgsConfig::save_trajectory);

    nb::class_<LbfgsResult>(fit, "LbfgsResult")
        .def_prop_ro("u_opt",
                     [vec_to_f64_shaped](const LbfgsResult &r) {
                       return vec_to_f64_shaped(r.u_opt, {r.u_opt.size()});
                     })
        .def_ro("lp", &LbfgsResult::lp)
        .def_ro("grad_norm", &LbfgsResult::grad_norm)
        .def_prop_ro("grad_opt",
                     [vec_to_f64_shaped](const LbfgsResult &r) {
                       return vec_to_f64_shaped(r.grad_opt,
                                                {r.grad_opt.size()});
                     })
        .def_ro("n_iters", &LbfgsResult::n_iters)
        .def_ro("term_code", &LbfgsResult::term_code)
        .def_ro("n_grad_evals", &LbfgsResult::n_grad_evals)
        .def_ro("success", &LbfgsResult::success)
        .def_ro("message", &LbfgsResult::message)
        .def_prop_ro(
            "trajectory_u",
            [vec_to_f64_shaped_checked](const LbfgsResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_u, {size_t{0}, size_t{0}},
                    "LbfgsResult.trajectory_u");
              }
              const size_t d = r.u_opt.size();
              return vec_to_f64_shaped_checked(r.trajectory_u, {t, d},
                                               "LbfgsResult.trajectory_u");
            })
        .def_prop_ro("trajectory_lp",
                     [vec_to_f64_shaped](const LbfgsResult &r) {
                       return vec_to_f64_shaped(r.trajectory_lp,
                                                {r.trajectory_lp.size()});
                     })
        .def_prop_ro(
            "trajectory_grad",
            [vec_to_f64_shaped_checked](const LbfgsResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_grad.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_grad, {size_t{0}, size_t{0}},
                    "LbfgsResult.trajectory_grad");
              }
              const size_t d = r.u_opt.size();
              return vec_to_f64_shaped_checked(r.trajectory_grad, {t, d},
                                               "LbfgsResult.trajectory_grad");
            });

    nb::class_<PathfinderConfig>(fit, "PathfinderConfig")
        .def(nb::init<>())
        .def_rw("num_paths", &PathfinderConfig::num_paths)
        .def_rw("num_draws", &PathfinderConfig::num_draws)
        .def_rw("num_psis_draws", &PathfinderConfig::num_psis_draws)
        .def_rw("num_elbo_draws", &PathfinderConfig::num_elbo_draws)
        .def_rw("max_lbfgs_iters", &PathfinderConfig::max_lbfgs_iters)
        .def_rw("history_size", &PathfinderConfig::history_size)
        .def_rw("init_alpha", &PathfinderConfig::init_alpha)
        .def_rw("tol_obj", &PathfinderConfig::tol_obj)
        .def_rw("tol_rel_obj", &PathfinderConfig::tol_rel_obj)
        .def_rw("tol_grad", &PathfinderConfig::tol_grad)
        .def_rw("tol_rel_grad", &PathfinderConfig::tol_rel_grad)
        .def_rw("tol_param", &PathfinderConfig::tol_param)
        .def_rw("init_radius", &PathfinderConfig::init_radius)
        .def_rw("psis_resample", &PathfinderConfig::psis_resample)
        .def_rw("n_threads", &PathfinderConfig::n_threads)
        .def_rw("seed", &PathfinderConfig::seed);

    nb::class_<PathfinderCppResult>(fit, "PathfinderCppResult")
        .def_ro("dim", &PathfinderCppResult::dim)
        .def_ro("n_out_draws", &PathfinderCppResult::n_out_draws)
        .def_ro("elbo", &PathfinderCppResult::elbo)
        .def_ro("pareto_k", &PathfinderCppResult::pareto_k)
        .def_ro("num_paths_succeeded",
                &PathfinderCppResult::num_paths_succeeded)
        .def_ro("n_grad_evals", &PathfinderCppResult::n_grad_evals)
        .def_ro("n_lp_evals", &PathfinderCppResult::n_lp_evals)
        .def_prop_ro(
            "draws",
            [vec_to_f64_shaped_checked](const PathfinderCppResult &r) {
              const size_t n = static_cast<size_t>(std::max(0, r.n_out_draws));
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.draws, {n, d},
                                               "PathfinderCppResult.draws");
            })
        .def_prop_ro(
            "lp",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.lp, {r.lp.size()});
            })
        .def_prop_ro(
            "lp_approx",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.lp_approx, {r.lp_approx.size()});
            })
        .def_prop_ro(
            "path_elbos",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.path_elbos, {r.path_elbos.size()});
            })
        .def_prop_ro(
            "psis_weights",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.psis_weights,
                                       {r.psis_weights.size()});
            })
        .def_prop_ro(
            "inv_metric_diag",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.inv_metric_diag,
                                       {r.inv_metric_diag.size()});
            })
        .def_prop_ro(
            "inv_metric_dense",
            [vec_to_f64_shaped_checked](const PathfinderCppResult &r) {
              if (r.inv_metric_dense.empty()) {
                return vec_to_f64_shaped_checked(
                    r.inv_metric_dense, {size_t{0}, size_t{0}},
                    "PathfinderCppResult.inv_metric_dense");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.inv_metric_dense, {d, d},
                  "PathfinderCppResult.inv_metric_dense");
            });

    nb::class_<LaplaceConfig>(fit, "LaplaceConfig")
        .def(nb::init<>())
        .def_rw("num_draws", &LaplaceConfig::num_draws)
        .def_rw("calculate_lp", &LaplaceConfig::calculate_lp)
        .def_rw("psis_resample", &LaplaceConfig::psis_resample)
        .def_rw("optimize", &LaplaceConfig::optimize)
        .def_rw("num_starts", &LaplaceConfig::num_starts)
        .def_rw("max_lbfgs_iters", &LaplaceConfig::max_lbfgs_iters)
        .def_rw("history_size", &LaplaceConfig::history_size)
        .def_rw("init_alpha", &LaplaceConfig::init_alpha)
        .def_rw("tol_obj", &LaplaceConfig::tol_obj)
        .def_rw("tol_rel_obj", &LaplaceConfig::tol_rel_obj)
        .def_rw("tol_grad", &LaplaceConfig::tol_grad)
        .def_rw("tol_rel_grad", &LaplaceConfig::tol_rel_grad)
        .def_rw("tol_param", &LaplaceConfig::tol_param)
        .def_rw("init_radius", &LaplaceConfig::init_radius)
        .def_rw("hessian_eps", &LaplaceConfig::hessian_eps)
        .def_rw("eigen_floor", &LaplaceConfig::eigen_floor)
        .def_rw("save_trajectory", &LaplaceConfig::save_trajectory)
        .def_rw("n_threads", &LaplaceConfig::n_threads)
        .def_rw("seed", &LaplaceConfig::seed);

    nb::class_<LaplaceCppResult>(fit, "LaplaceCppResult")
        .def_ro("dim", &LaplaceCppResult::dim)
        .def_ro("lp_mode", &LaplaceCppResult::lp_mode)
        .def_ro("log_det_cov", &LaplaceCppResult::log_det_cov)
        .def_ro("log_evidence", &LaplaceCppResult::log_evidence)
        .def_ro("log_evidence_is", &LaplaceCppResult::log_evidence_is)
        .def_ro("elbo", &LaplaceCppResult::elbo)
        .def_ro("pareto_k", &LaplaceCppResult::pareto_k)
        .def_ro("psis_resampled", &LaplaceCppResult::psis_resampled)
        .def_ro("hessian_regularized", &LaplaceCppResult::hessian_regularized)
        .def_ro("converged", &LaplaceCppResult::converged)
        .def_ro("lbfgs_iters", &LaplaceCppResult::lbfgs_iters)
        .def_ro("lbfgs_term_code", &LaplaceCppResult::lbfgs_term_code)
        .def_ro("num_starts_succeeded",
                &LaplaceCppResult::num_starts_succeeded)
        .def_ro("n_grad_evals", &LaplaceCppResult::n_grad_evals)
        .def_ro("n_lp_evals", &LaplaceCppResult::n_lp_evals)
        .def_prop_ro(
            "u_mode",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.u_mode, {r.u_mode.size()});
            })
        .def_prop_ro(
            "grad_mode",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.grad_mode, {r.grad_mode.size()});
            })
        .def_prop_ro(
            "hessian_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              if (r.hessian_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.hessian_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.hessian_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.hessian_u, {d, d},
                                               "LaplaceCppResult.hessian_u");
            })
        .def_prop_ro(
            "hessian_eigenvalues",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.hessian_eigenvalues,
                                       {r.hessian_eigenvalues.size()});
            })
        .def_prop_ro(
            "cov_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              if (r.cov_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.cov_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.cov_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.cov_u, {d, d},
                                               "LaplaceCppResult.cov_u");
            })
        .def_prop_ro(
            "chol_cov_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              if (r.chol_cov_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.chol_cov_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.chol_cov_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.chol_cov_u, {d, d}, "LaplaceCppResult.chol_cov_u");
            })
        .def_prop_ro(
            "inv_metric_diag",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.inv_metric_diag,
                                       {r.inv_metric_diag.size()});
            })
        .def_prop_ro(
            "draws",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              if (r.draws.empty() || d == 0u) {
                return vec_to_f64_shaped_checked(
                    r.draws, {size_t{0}, d}, "LaplaceCppResult.draws");
              }
              const size_t n = r.draws.size() / d;
              return vec_to_f64_shaped_checked(r.draws, {n, d},
                                               "LaplaceCppResult.draws");
            })
        .def_prop_ro(
            "lp",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.lp, {r.lp.size()});
            })
        .def_prop_ro(
            "lp_approx",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.lp_approx, {r.lp_approx.size()});
            })
        .def_prop_ro(
            "psis_weights",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.psis_weights,
                                       {r.psis_weights.size()});
            })
        .def_prop_ro(
            "trajectory_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.trajectory_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.trajectory_u, {t, d}, "LaplaceCppResult.trajectory_u");
            })
        .def_prop_ro(
            "trajectory_lp",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.trajectory_lp,
                                       {r.trajectory_lp.size()});
            })
        .def_prop_ro(
            "trajectory_grad",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_grad.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_grad, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.trajectory_grad");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.trajectory_grad, {t, d},
                  "LaplaceCppResult.trajectory_grad");
            });

    nb::class_<NutsConfig>(fit, "NutsConfig")
        .def(nb::init<>())
        .def_rw("num_chains", &NutsConfig::num_chains)
        .def_rw("num_warmup", &NutsConfig::num_warmup)
        .def_rw("num_samples", &NutsConfig::num_samples)
        .def_rw("thin", &NutsConfig::thin)
        .def_rw("save_warmup", &NutsConfig::save_warmup)
        .def_rw("metric", &NutsConfig::metric)
        .def_rw("adapt_engaged", &NutsConfig::adapt_engaged)
        .def_rw("adapt_delta", &NutsConfig::adapt_delta)
        .def_rw("adapt_gamma", &NutsConfig::adapt_gamma)
        .def_rw("adapt_kappa", &NutsConfig::adapt_kappa)
        .def_rw("adapt_t0", &NutsConfig::adapt_t0)
        .def_rw("init_buffer", &NutsConfig::init_buffer)
        .def_rw("term_buffer", &NutsConfig::term_buffer)
        .def_rw("window", &NutsConfig::window)
        .def_rw("stepsize", &NutsConfig::stepsize)
        .def_rw("stepsize_jitter", &NutsConfig::stepsize_jitter)
        .def_rw("max_treedepth", &NutsConfig::max_treedepth)
        .def_rw("max_deltaH", &NutsConfig::max_deltaH)
        .def_rw("init_radius", &NutsConfig::init_radius)
        .def_rw("init_max_tries", &NutsConfig::init_max_tries)
        .def_rw("n_threads", &NutsConfig::n_threads)
        .def_rw("seed", &NutsConfig::seed)
        .def_rw("id_offset", &NutsConfig::id_offset)
        .def_rw("diag_jitter", &NutsConfig::diag_jitter);

    nb::class_<NutsCppResult>(fit, "NutsCppResult")
        .def_ro("dim", &NutsCppResult::dim)
        .def_ro("num_chains", &NutsCppResult::num_chains)
        .def_ro("num_warmup_saved", &NutsCppResult::num_warmup_saved)
        .def_ro("num_samples", &NutsCppResult::num_samples)
        .def_ro("total_draws_per_chain", &NutsCppResult::total_draws_per_chain)
        .def_ro("metric", &NutsCppResult::metric)
        .def_prop_ro(
            "draws",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.draws, {c, n, d},
                                               "NutsCppResult.draws");
            })
        .def_prop_ro(
            "log_prob",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.log_prob, {c, n},
                                               "NutsCppResult.log_prob");
            })
        .def_prop_ro(
            "accept_stat",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.accept_stat, {c, n},
                                               "NutsCppResult.accept_stat");
            })
        .def_prop_ro(
            "stepsize_trace",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.stepsize_trace, {c, n},
                                               "NutsCppResult.stepsize_trace");
            })
        .def_prop_ro("treedepth",
                     [vec_to_i32_shaped](const NutsCppResult &r) {
                       const size_t c =
                           static_cast<size_t>(std::max(0, r.num_chains));
                       const size_t n = static_cast<size_t>(
                           std::max(0, r.total_draws_per_chain));
                       return vec_to_i32_shaped(r.treedepth, {c, n});
                     })
        .def_prop_ro("n_leapfrog",
                     [vec_to_i32_shaped](const NutsCppResult &r) {
                       const size_t c =
                           static_cast<size_t>(std::max(0, r.num_chains));
                       const size_t n = static_cast<size_t>(
                           std::max(0, r.total_draws_per_chain));
                       return vec_to_i32_shaped(r.n_leapfrog, {c, n});
                     })
        .def_prop_ro("divergent",
                     [vec_to_u8_shaped](const NutsCppResult &r) {
                       const size_t c =
                           static_cast<size_t>(std::max(0, r.num_chains));
                       const size_t n = static_cast<size_t>(
                           std::max(0, r.total_draws_per_chain));
                       return vec_to_u8_shaped(r.divergent, {c, n});
                     })
        .def_prop_ro(
            "energy",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.energy, {c, n},
                                               "NutsCppResult.energy");
            })
        .def_prop_ro(
            "adapted_stepsize",
            [vec_to_f64_shaped](const NutsCppResult &r) {
              return vec_to_f64_shaped(r.adapted_stepsize,
                                       {r.adapted_stepsize.size()});
            })
        .def_prop_ro(
            "inv_metric",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              if (r.inv_metric.empty()) {
                return vec_to_f64_shaped_checked(
                    r.inv_metric, {size_t{0}}, "NutsCppResult.inv_metric");
              }
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              if (r.metric == MetricKind::DiagE) {
                return vec_to_f64_shaped_checked(
                    r.inv_metric, {c, d}, "NutsCppResult.inv_metric");
              }
              return vec_to_f64_shaped_checked(
                  r.inv_metric, {c, d, d}, "NutsCppResult.inv_metric");
            })
        .def_prop_ro("ebfmi",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.ebfmi, {r.ebfmi.size()});
                     })
        .def_prop_ro("n_divergent",
                     [vec_to_i64_shaped](const NutsCppResult &r) {
                       return vec_to_i64_shaped(r.n_divergent,
                                                {r.n_divergent.size()});
                     })
        .def_prop_ro("n_max_treedepth",
                     [vec_to_i64_shaped](const NutsCppResult &r) {
                       return vec_to_i64_shaped(r.n_max_treedepth,
                                                {r.n_max_treedepth.size()});
                     })
        .def_prop_ro("rhat",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.rhat, {r.rhat.size()});
                     })
        .def_prop_ro("ess_bulk",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.ess_bulk,
                                                {r.ess_bulk.size()});
                     })
        .def_prop_ro("ess_tail",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.ess_tail,
                                                {r.ess_tail.size()});
                     });

    nb::enum_<CppFitSlotKind>(fit, "CppFitSlotKind")
        .value("SubnetParam", CppFitSlotKind::SubnetParam)
        .value("Codim3Arc", CppFitSlotKind::Codim3Arc)
        .value("CouplingParam", CppFitSlotKind::CouplingParam)
        .value("ProjScale", CppFitSlotKind::ProjScale)
        .value("ProjCv", CppFitSlotKind::ProjCv)
        .value("ProjLengths", CppFitSlotKind::ProjLengths)
        .value("NeuralOdeWeights", CppFitSlotKind::NeuralOdeWeights)
        .value("StimScale", CppFitSlotKind::StimScale)
        .value("ProjWeightsDirect", CppFitSlotKind::ProjWeightsDirect)
        .value("ProjWeightsAdditive", CppFitSlotKind::ProjWeightsAdditive)
        .value("ProjWeightsMultiplicative",
               CppFitSlotKind::ProjWeightsMultiplicative)
        .value("InitialState", CppFitSlotKind::InitialState)
        .value("MonGain", CppFitSlotKind::MonGain)
        .value("MonHrf", CppFitSlotKind::MonHrf)
        .value("MonBwVec", CppFitSlotKind::MonBwVec)
        .value("MonBwField", CppFitSlotKind::MonBwField)
        .value("HorseshoeAux", CppFitSlotKind::HorseshoeAux);

    nb::class_<CppFitSlotSpec>(fit, "CppFitSlotSpec")
        .def(nb::init<>())
        .def_rw("kind", &CppFitSlotSpec::kind)
        .def_rw("index", &CppFitSlotSpec::index)
        .def_rw("sub_idx", &CppFitSlotSpec::sub_idx)
        .def_rw("node_idx", &CppFitSlotSpec::node_idx)
        .def_prop_rw(
            "proj_indices",
            [](const CppFitSlotSpec &s) { return s.proj_indices; },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.proj_indices = to_int_vec(v);
            })
        .def_prop_rw(
            "shape", [](const CppFitSlotSpec &s) { return s.shape; },
            [](CppFitSlotSpec &s, nb::handle v) { s.shape = to_int_vec(v); })
        .def_rw("z_start", &CppFitSlotSpec::z_start)
        .def_rw("z_stop", &CppFitSlotSpec::z_stop)
        .def_rw("is_simplex", &CppFitSlotSpec::is_simplex)
        .def_prop_rw(
            "bijectors", [](const CppFitSlotSpec &s) { return s.bijectors; },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.bijectors = to_obj_vec<BijectorSpec>(v);
            })
        .def_prop_rw(
            "frozen_mask",
            [vec_to_u8_shaped](const CppFitSlotSpec &s) {
              return vec_to_u8_shaped(s.frozen_mask, {s.frozen_mask.size()});
            },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.frozen_mask = to_u8_vec(v);
            })
        .def_prop_rw(
            "frozen_theta",
            [vec_to_f64_shaped](const CppFitSlotSpec &s) {
              return vec_to_f64_shaped(s.frozen_theta, {s.frozen_theta.size()});
            },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.frozen_theta = to_double_vec(v);
            })
        .def_prop_rw(
            "base_values",
            [vec_to_f64_shaped](const CppFitSlotSpec &s) {
              return vec_to_f64_shaped(s.base_values, {s.base_values.size()});
            },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.base_values = to_double_vec(v);
            });

    nb::enum_<CppFitPriorKind>(fit, "CppFitPriorKind")
        .value("Gaussian", CppFitPriorKind::Gaussian)
        .value("Laplace", CppFitPriorKind::Laplace)
        .value("GraphLaplacianDense", CppFitPriorKind::GraphLaplacianDense)
        .value("GraphLaplacianCsr", CppFitPriorKind::GraphLaplacianCsr)
        .value("HorseshoeCollapsed", CppFitPriorKind::HorseshoeCollapsed)
        .value("HorseshoeJoint", CppFitPriorKind::HorseshoeJoint)
        .value("InferenceMarginal", CppFitPriorKind::InferenceMarginal);

    nb::class_<CppFitPriorSpec>(fit, "CppFitPriorSpec")
        .def(nb::init<>())
        .def_rw("kind", &CppFitPriorSpec::kind)
        .def_rw("theta_start", &CppFitPriorSpec::theta_start)
        .def_rw("theta_len", &CppFitPriorSpec::theta_len)
        .def_rw("aux_theta_start", &CppFitPriorSpec::aux_theta_start)
        .def_rw("aux_theta_len", &CppFitPriorSpec::aux_theta_len)
        .def_rw("weight", &CppFitPriorSpec::weight)
        .def_prop_rw(
            "vec_a",
            [vec_to_f64_shaped](const CppFitPriorSpec &p) {
              return vec_to_f64_shaped(p.vec_a, {p.vec_a.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) { p.vec_a = to_double_vec(v); })
        .def_prop_rw(
            "vec_b",
            [vec_to_f64_shaped](const CppFitPriorSpec &p) {
              return vec_to_f64_shaped(p.vec_b, {p.vec_b.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) { p.vec_b = to_double_vec(v); })
        .def_prop_rw(
            "csr_indptr",
            [vec_to_i32_shaped](const CppFitPriorSpec &p) {
              return vec_to_i32_shaped(p.csr_indptr, {p.csr_indptr.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) {
              p.csr_indptr = to_i32_vec(v);
            })
        .def_prop_rw(
            "csr_indices",
            [vec_to_i32_shaped](const CppFitPriorSpec &p) {
              return vec_to_i32_shaped(p.csr_indices, {p.csr_indices.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) {
              p.csr_indices = to_i32_vec(v);
            })
        .def_rw("scalar_a", &CppFitPriorSpec::scalar_a)
        .def_rw("scalar_b", &CppFitPriorSpec::scalar_b)
        .def_rw("scalar_c", &CppFitPriorSpec::scalar_c)
        .def_rw("scalar_d", &CppFitPriorSpec::scalar_d)
        .def_rw("infer_spec", &CppFitPriorSpec::infer_spec);

    nb::class_<CppFitPosteriorConfig>(fit, "CppFitPosteriorConfig")
        .def(nb::init<>())
        .def_rw("base_config", &CppFitPosteriorConfig::base_config)
        .def_prop_rw(
            "seed_nets",
            [](const CppFitPosteriorConfig &c) { return c.seed_nets; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.seed_nets =
                  to_obj_vec<std::shared_ptr<const CompiledNetwork>>(v);
            })
        .def_prop_rw(
            "seed_plans",
            [](const CppFitPosteriorConfig &c) { return c.seed_plans; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.seed_plans = to_obj_vec<std::shared_ptr<const MonitorPlan>>(v);
            })
        .def(
            "add_bw_default",
            [req_f64_expected](CppFitPosteriorConfig &c, int mon_idx,
                               nb::handle params_h) {
              auto v = req_f64_expected(params_h, 10u, "bw_default params");
              std::array<double, 10> arr{};
              std::copy(v.begin(), v.end(), arr.begin());
              c.bw_defaults.emplace_back(mon_idx, arr);
            },
            nb::arg("monitor_idx"), nb::arg("params"))
        .def(
            "add_codim3_base_arc",
            [req_f64_expected](CppFitPosteriorConfig &c, int subnet_idx,
                               nb::handle arc_h) {
              auto v = req_f64_expected(arc_h, 6u, "codim3_base_arc");
              std::array<double, 6> arr{};
              std::copy(v.begin(), v.end(), arr.begin());
              c.codim3_base_arcs.emplace_back(subnet_idx, arr);
            },
            nb::arg("subnet_idx"), nb::arg("arc"))
        .def_prop_rw(
            "targets",
            [](const CppFitPosteriorConfig &c) { return c.targets; },
            [extract_fit_targets](CppFitPosteriorConfig &c, nb::handle v) {
              c.targets = extract_fit_targets(v);
            })
        .def_prop_rw(
            "slots", [](const CppFitPosteriorConfig &c) { return c.slots; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.slots = to_obj_vec<CppFitSlotSpec>(v);
            })
        .def_prop_rw(
            "priors", [](const CppFitPosteriorConfig &c) { return c.priors; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.priors = to_obj_vec<CppFitPriorSpec>(v);
            })
        .def_rw("theta_dim", &CppFitPosteriorConfig::theta_dim)
        .def_rw("loss_scale", &CppFitPosteriorConfig::loss_scale)
        .def_rw("pool_memory_budget_bytes",
                &CppFitPosteriorConfig::pool_memory_budget_bytes)
        .def_rw("outer_parallel_workers",
                &CppFitPosteriorConfig::outer_parallel_workers);

    nb::class_<CppFitPosterior>(fit, "CppFitPosterior")
        .def(nb::init<CppFitPosteriorConfig>(), nb::arg("config"))
        .def_prop_ro("dim", &CppFitPosterior::dim)
        .def_prop_ro("theta_dim", &CppFitPosterior::theta_dim)
        .def_prop_ro("loss_scale", &CppFitPosterior::loss_scale)
        .def(
            "u_to_theta",
            [vec_to_f64_shaped, req_f64_expected](const CppFitPosterior &p,
                                                  nb::handle u_h) {
              auto u = req_f64_expected(
                  u_h, static_cast<size_t>(p.dim()), "u_to_theta u");
              std::vector<double> theta(static_cast<size_t>(p.theta_dim()));
              p.u_to_theta(u.data(), theta.data());
              return vec_to_f64_shaped(theta, {theta.size()});
            },
            nb::arg("u"))
        .def(
            "theta_to_u",
            [vec_to_f64_shaped, req_f64_expected](const CppFitPosterior &p,
                                                  nb::handle theta_h) {
              auto th = req_f64_expected(
                  theta_h, static_cast<size_t>(p.theta_dim()), "theta_to_u");
              std::vector<double> u(static_cast<size_t>(p.dim()));
              p.theta_to_u(th.data(), u.data());
              return vec_to_f64_shaped(u, {u.size()});
            },
            nb::arg("theta"))
        .def(
            "u_batch_to_theta",
            [vec_to_f64_shaped_checked](const CppFitPosterior &p,
                                        nb::handle u_batch_h) {
              std::vector<size_t> sh;
              auto u_batch = to_double_vec(u_batch_h, &sh);
              const size_t ad = static_cast<size_t>(p.dim());
              if (sh.size() != 2u || sh[1] != ad) {
                throw std::invalid_argument(
                    "u_batch_to_theta: expected 2D array (N, active_dim)");
              }
              std::vector<double> out =
                  p.u_batch_to_theta(u_batch.data(), sh[0]);
              return vec_to_f64_shaped_checked(
                  out, {sh[0], static_cast<size_t>(p.theta_dim())},
                  "u_batch_to_theta");
            },
            nb::arg("u_batch"))
        .def(
            "eval_log_prob",
            [req_f64_expected](const CppFitPosterior &p, nb::handle u_h) {
              auto u = req_f64_expected(
                  u_h, static_cast<size_t>(p.dim()), "eval_log_prob u");
              double lp = 0.0;
              bool ok = false;
              {
                nb::gil_scoped_release nogil;
                ok = p.eval_log_prob(u.data(), lp);
              }
              return nb::make_tuple(ok, lp);
            },
            nb::arg("u"))
        .def(
            "eval_log_prob_and_grad",
            [vec_to_f64_shaped, req_f64_expected](const CppFitPosterior &p,
                                                  nb::handle u_h) {
              const size_t d = static_cast<size_t>(p.dim());
              auto u = req_f64_expected(
                  u_h, d, "eval_log_prob_and_grad u");
              double lp = 0.0;
              std::vector<double> grad(d, 0.0);
              bool ok = false;
              {
                nb::gil_scoped_release nogil;
                ok = p.eval_log_prob_and_grad(u.data(), lp, grad.data());
              }
              return nb::make_tuple(ok, lp, vec_to_f64_shaped(grad, {d}));
            },
            nb::arg("u"));

    auto parse_u_inits = [](nb::handle h, int D, int max_rows,
                            const char *ctx) -> std::pair<std::vector<double>, int> {
      if (h.is_none()) return {{}, 0};
      if (D <= 0 || max_rows <= 0) {
        throw std::invalid_argument(
            std::string(ctx) + ": expected positive D and max_rows");
      }
      std::vector<size_t> sh;
      std::vector<double> v = to_double_vec(h, &sh);
      const size_t sd = static_cast<size_t>(D);
      if (sh.empty()) {
        if (sd == 1u && v.size() == 1u) return {std::move(v), 1};
        throw std::invalid_argument(std::string(ctx) +
                                    ": expected shape (D,) or (1|N, D)");
      }
      if (sh.size() == 1u) {
        if (v.size() != sd || sh[0] != sd) {
          throw std::invalid_argument(std::string(ctx) +
                                      ": expected length equal to active_dim");
        }
        return {std::move(v), 1};
      }
      if (sh.size() == 2u && sh[1] == sd &&
          (sh[0] == 1u || sh[0] == static_cast<size_t>(max_rows)) &&
          v.size() == sh[0] * sh[1]) {
        return {std::move(v), static_cast<int>(sh[0])};
      }
      throw std::invalid_argument(
          std::string(ctx) + ": expected shape (D,) or (1|N, D)");
    };

    auto parse_inv_metric_init = [](nb::handle h, int D, int num_chains,
                                    MetricKind metric,
                                    const char *ctx) -> std::vector<double> {
      if (h.is_none()) return {};
      if (D <= 0 || num_chains <= 0) {
        throw std::invalid_argument(
            std::string(ctx) + ": expected positive dim and num_chains");
      }
      std::vector<size_t> sh;
      std::vector<double> v = to_double_vec(h, &sh);
      for (double x : v) {
        if (!std::isfinite(x)) {
          throw std::invalid_argument(
              std::string(ctx) + ": inv_metric_init must be finite");
        }
      }
      const size_t sd = static_cast<size_t>(D);
      const size_t sc = static_cast<size_t>(num_chains);
      if (metric == MetricKind::UnitE) {
        if (v.empty()) return {};
        throw std::invalid_argument(
            std::string(ctx) + ": inv_metric_init must be None for UnitE metric");
      }
      if (metric == MetricKind::DiagE) {
        const bool ok_1d = (sh.size() == 1u && sh[0] == sd && v.size() == sd);
        const bool ok_2d = (sh.size() == 2u && sh[1] == sd &&
                            (sh[0] == 1u || sh[0] == sc) &&
                            v.size() == sh[0] * sd);
        if (!ok_1d && !ok_2d) {
          throw std::invalid_argument(
              std::string(ctx) +
              ": DiagE inv_metric_init expected shape (D,) or (1|C, D)");
        }
        return v;
      }
      const bool ok_1d = (sh.size() == 1u && sh[0] == sd && v.size() == sd);
      const bool ok_2d_vec = (sh.size() == 2u && sh[0] == 1u && sh[1] == sd &&
                              v.size() == sd);
      const bool ok_2d_mat =
          (sh.size() == 2u && sh[0] == sd && sh[1] == sd && v.size() == sd * sd);
      const bool ok_3d_mat =
          (sh.size() == 3u && (sh[0] == 1u || sh[0] == sc) &&
           sh[1] == sd && sh[2] == sd && v.size() == sh[0] * sd * sd);
      if (!ok_1d && !ok_2d_vec && !ok_2d_mat && !ok_3d_mat) {
        throw std::invalid_argument(
            std::string(ctx) +
            ": DenseE inv_metric_init expected (D,), (D, D), or (1|C, D, D)");
      }
      return v;
    };

    auto run_interruptible_cpp = [](const CppFitPosterior &post, int outer_w,
                                    auto &&fn) {
#ifdef __EMSCRIPTEN__
      auto view = post.make_execution_view(1, nullptr);
      nb::gil_scoped_release nogil;
      return fn(view, nullptr);
#else
      std::atomic<bool> done{false};
      std::atomic<bool> cancel{false};
      auto view = post.make_execution_view(outer_w, &cancel);
      using R = std::decay_t<decltype(fn(view, &cancel))>;
      R res{};
      std::exception_ptr worker_exc = nullptr;
      std::thread coord([&]() {
        try {
          res = fn(view, &cancel);
        } catch (...) {
          worker_exc = std::current_exception();
        }
        done.store(true, std::memory_order_release);
      });
      bool aborted_py = false;
      while (!done.load(std::memory_order_acquire)) {
        {
          nb::gil_scoped_release nogil;
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (PyErr_CheckSignals() != 0) {
          cancel.store(true, std::memory_order_release);
          aborted_py = true;
          break;
        }
      }
      {
        nb::gil_scoped_release nogil;
        coord.join();
      }
      if (aborted_py) throw nb::python_error();
      if (worker_exc) std::rethrow_exception(worker_exc);
      return res;
#endif
    };

    struct PyCallbackPosterior final : public tvb::fit::bayes::PosteriorModel {
      int dim_ = 0;
      nb::object lp_fn_;
      nb::callable lpg_fn_;
      mutable std::optional<nb::python_error> saved_py_err_;

      PyCallbackPosterior(int d, nb::object lp_fn, nb::callable lpg_fn)
          : dim_(d), lp_fn_(std::move(lp_fn)), lpg_fn_(std::move(lpg_fn)) {
        if (dim_ <= 0) {
          throw std::invalid_argument("PyCallbackPosterior: dim must be > 0");
        }
        if (!PyCallable_Check(lpg_fn_.ptr())) {
          throw std::invalid_argument(
              "PyCallbackPosterior: log_prob_and_grad_fn must be callable");
        }
        if (!lp_fn_.is_none() && !PyCallable_Check(lp_fn_.ptr())) {
          throw std::invalid_argument(
              "PyCallbackPosterior: log_prob_fn must be callable or None");
        }
      }

      int dim() const override { return dim_; }

      [[noreturn]] void capture_and_cancel() const {
        saved_py_err_.emplace();
        throw tvb::fit::bayes::CancelledError(
            "PyCallbackPosterior: Python exception or interrupt");
      }

      void rethrow_if_py_error() const {
        if (saved_py_err_) {
          nb::python_error err = std::move(*saved_py_err_);
          saved_py_err_.reset();
          throw err;
        }
      }

      bool eval_log_prob(const double *u, double &lp_out) const override {
        if (PyErr_CheckSignals() != 0) {
          capture_and_cancel();
        }
        try {
          auto u_arr = make_owned_array<double>({static_cast<size_t>(dim_)});
          std::memcpy(u_arr.data(), u,
                      static_cast<size_t>(dim_) * sizeof(double));
          nb::object out =
              lp_fn_.is_none()
                  ? lpg_fn_(nb::cast(u_arr, nb::rv_policy::move))
                  : nb::borrow<nb::callable>(lp_fn_)(
                        nb::cast(u_arr, nb::rv_policy::move));
          double val = 0.0;
          if (nb::isinstance<nb::tuple>(out) || nb::isinstance<nb::list>(out)) {
            nb::sequence seq = nb::borrow<nb::sequence>(out);
            if (nb::len(seq) < 1u) {
              throw std::invalid_argument(
                  "log_prob callback returned empty sequence");
            }
            val = nb::cast<double>(seq[0]);
          } else {
            val = nb::cast<double>(out);
          }
          if (!std::isfinite(val)) {
            lp_out = -std::numeric_limits<double>::infinity();
            return false;
          }
          lp_out = val;
          return true;
        } catch (nb::python_error &e) {
          saved_py_err_.emplace(std::move(e));
          throw tvb::fit::bayes::CancelledError(
              "PyCallbackPosterior: Python error in log_prob");
        }
      }

      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        if (PyErr_CheckSignals() != 0) {
          capture_and_cancel();
        }
        try {
          auto u_arr = make_owned_array<double>({static_cast<size_t>(dim_)});
          std::memcpy(u_arr.data(), u,
                      static_cast<size_t>(dim_) * sizeof(double));
          nb::object out = lpg_fn_(nb::cast(u_arr, nb::rv_policy::move));
          if (!nb::isinstance<nb::tuple>(out) &&
              !nb::isinstance<nb::list>(out)) {
            throw std::invalid_argument(
                "log_prob_and_grad callback must return (log_prob, grad)");
          }
          nb::sequence seq = nb::borrow<nb::sequence>(out);
          if (nb::len(seq) != 2u) {
            throw std::invalid_argument(
                "log_prob_and_grad callback must return (log_prob, grad)");
          }
          const double lp = nb::cast<double>(seq[0]);
          auto g = to_double_vec(seq[1]);
          if (g.size() != static_cast<size_t>(dim_)) {
            throw std::invalid_argument(
                "log_prob_and_grad callback grad length mismatch");
          }
          if (!std::isfinite(lp)) {
            lp_out = -std::numeric_limits<double>::infinity();
            return false;
          }
          for (double gi : g) {
            if (!std::isfinite(gi)) {
              lp_out = -std::numeric_limits<double>::infinity();
              return false;
            }
          }
          lp_out = lp;
          std::copy(g.begin(), g.end(), grad_out);
          return true;
        } catch (nb::python_error &e) {
          saved_py_err_.emplace(std::move(e));
          throw tvb::fit::bayes::CancelledError(
              "PyCallbackPosterior: Python error in log_prob_and_grad");
        }
      }
    };

    fit.def(
        "run_lbfgs_cpp",
        [req_f64_expected, run_interruptible_cpp](
            const CppFitPosterior &post, const LbfgsConfig &cfg,
            nb::handle u_init_h) {
          std::vector<double> u0;
          if (!u_init_h.is_none()) {
            u0 = req_f64_expected(
                u_init_h, static_cast<size_t>(post.dim()), "run_lbfgs_cpp u0");
          }
          return run_interruptible_cpp(
              post, 1,
              [&](const CppFitPosterior::ExecutionView &view,
                  const std::atomic<bool> *cf) {
                return tvb::fit::bayes::run_lbfgs(
                    view, cfg, u0.empty() ? nullptr : u0.data(), cf);
              });
        },
        nb::arg("posterior"), nb::arg("config") = LbfgsConfig{},
        nb::arg("u_init") = nb::none());

    fit.def(
        "run_pathfinder_cpp",
        [parse_u_inits, run_interruptible_cpp](const CppFitPosterior &post,
                                               const PathfinderConfig &cfg,
                                               nb::handle u_inits_h) {
          if (cfg.n_threads < 0) {
            throw std::invalid_argument(
                "run_pathfinder: n_threads must be >= 0");
          }
          const auto u0_pair = parse_u_inits(
              u_inits_h, post.dim(), cfg.num_paths, "run_pathfinder_cpp u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
#ifndef __EMSCRIPTEN__
          const int hw = std::max<int>(
              1, static_cast<int>(std::thread::hardware_concurrency()));
#else
          const int hw = 1;
#endif
          const int req_w = (cfg.n_threads > 0) ? std::min(cfg.n_threads, cfg.num_paths)
                                              : std::min(hw, cfg.num_paths);
          const int budget_cap = static_cast<int>(std::min<size_t>(
              static_cast<size_t>(std::numeric_limits<int>::max()),
              post.max_budget_outer_workers()));
          const int eff_w = std::max(1, std::min(req_w, budget_cap));
          return run_interruptible_cpp(
              post, eff_w,
              [&](const CppFitPosterior::ExecutionView &view,
                  const std::atomic<bool> *cf) {
                PathfinderConfig cfg_eff = cfg;
                cfg_eff.n_threads = eff_w;
                return tvb::fit::bayes::run_pathfinder(
                    view, cfg_eff, u0.empty() ? nullptr : u0.data(), u0_rows,
                    cf);
              });
        },
        nb::arg("posterior"), nb::arg("config") = PathfinderConfig{},
        nb::arg("u_inits") = nb::none());

    fit.def(
        "run_laplace_cpp",
        [parse_u_inits, run_interruptible_cpp](const CppFitPosterior &post,
                                               const LaplaceConfig &cfg,
                                               nb::handle u_inits_h) {
          if (cfg.n_threads < 0) {
            throw std::invalid_argument("run_laplace: n_threads must be >= 0");
          }
          const int max_rows = cfg.optimize ? std::max(1, cfg.num_starts) : 1;
          const auto u0_pair = parse_u_inits(
              u_inits_h, post.dim(), max_rows, "run_laplace_cpp u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
#ifndef __EMSCRIPTEN__
          const int hw = std::max<int>(
              1, static_cast<int>(std::thread::hardware_concurrency()));
#else
          const int hw = 1;
#endif
          const int draw_tasks =
              (cfg.num_draws > 0 && cfg.calculate_lp) ? cfg.num_draws : 1;
          const int start_tasks = cfg.optimize ? std::max(1, cfg.num_starts) : 1;
          const int max_tasks =
              std::max({start_tasks, std::max(1, post.dim()), draw_tasks});
          const int req_w = (cfg.n_threads > 0)
                                ? std::min(cfg.n_threads, max_tasks)
                                : std::min(hw, max_tasks);
          const int budget_cap = static_cast<int>(std::min<size_t>(
              static_cast<size_t>(std::numeric_limits<int>::max()),
              post.max_budget_outer_workers()));
          const int eff_w = std::max(1, std::min(req_w, budget_cap));
          return run_interruptible_cpp(
              post, eff_w,
              [&](const CppFitPosterior::ExecutionView &view,
                  const std::atomic<bool> *cf) {
                LaplaceConfig cfg_eff = cfg;
                cfg_eff.n_threads = eff_w;
                return tvb::fit::bayes::run_laplace(
                    view, cfg_eff, u0.empty() ? nullptr : u0.data(), u0_rows,
                    cf);
              });
        },
        nb::arg("posterior"), nb::arg("config") = LaplaceConfig{},
        nb::arg("u_inits") = nb::none());

    fit.def(
        "run_nuts_cpp",
        [parse_u_inits, parse_inv_metric_init, run_interruptible_cpp](
            const CppFitPosterior &post, const NutsConfig &cfg,
            nb::handle u_inits_h, nb::handle inv_metric_h) {
          if (cfg.n_threads < 0) {
            throw std::invalid_argument("run_nuts: n_threads must be >= 0");
          }
          const auto u0_pair = parse_u_inits(
              u_inits_h, post.dim(), cfg.num_chains, "run_nuts_cpp u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
          auto inv_m = parse_inv_metric_init(
              inv_metric_h, post.dim(), cfg.num_chains, cfg.metric,
              "run_nuts_cpp");
#ifndef __EMSCRIPTEN__
          const int hw = std::max<int>(
              1, static_cast<int>(std::thread::hardware_concurrency()));
#else
          const int hw = 1;
#endif
          const int req_w =
              (cfg.n_threads > 0) ? std::min(cfg.n_threads, cfg.num_chains)
                                  : std::min(hw, cfg.num_chains);
          const int budget_cap = static_cast<int>(std::min<size_t>(
              static_cast<size_t>(std::numeric_limits<int>::max()),
              post.max_budget_outer_workers()));
          const int eff_w = std::max(1, std::min(req_w, budget_cap));
          return run_interruptible_cpp(
              post, eff_w,
              [&](const CppFitPosterior::ExecutionView &view,
                  const std::atomic<bool> *cf) {
                NutsConfig cfg_eff = cfg;
                cfg_eff.n_threads = eff_w;
                return tvb::fit::bayes::run_nuts(
                    view, cfg_eff, u0.empty() ? nullptr : u0.data(), u0_rows,
                    inv_m.empty() ? nullptr : inv_m.data(), inv_m.size(), cf);
              });
        },
        nb::arg("posterior"), nb::arg("config") = NutsConfig{},
        nb::arg("u_inits") = nb::none(),
        nb::arg("inv_metric_init") = nb::none());

    fit.def(
        "run_lbfgs_py",
        [req_f64_expected](int dim, nb::callable lpg_fn, nb::object lp_fn,
                           const LbfgsConfig &cfg, nb::handle u_init_h) {
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          std::vector<double> u0;
          if (!u_init_h.is_none()) {
            u0 = req_f64_expected(
                u_init_h, static_cast<size_t>(dim), "run_lbfgs_py u_init");
          }
          try {
            return tvb::fit::bayes::run_lbfgs(
                post, cfg, u0.empty() ? nullptr : u0.data(), nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(),
        nb::arg("config") = LbfgsConfig{}, nb::arg("u_init") = nb::none());

    fit.def(
        "run_pathfinder_py",
        [parse_u_inits](int dim, nb::callable lpg_fn, nb::object lp_fn,
                        const PathfinderConfig &cfg, nb::handle u_inits_h) {
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          const auto u0_pair = parse_u_inits(
              u_inits_h, dim, cfg.num_paths, "run_pathfinder_py u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
          PathfinderConfig sync_cfg = cfg;
          sync_cfg.n_threads = 1;
          try {
            return tvb::fit::bayes::run_pathfinder(
                post, sync_cfg, u0.empty() ? nullptr : u0.data(), u0_rows,
                nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(),
        nb::arg("config") = PathfinderConfig{}, nb::arg("u_inits") = nb::none());

    fit.def(
        "run_laplace_py",
        [parse_u_inits](int dim, nb::callable lpg_fn, nb::object lp_fn,
                        const LaplaceConfig &cfg, nb::handle u_inits_h) {
          if (cfg.n_threads < 0) {
            throw std::invalid_argument("run_laplace: n_threads must be >= 0");
          }
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          const int max_rows = cfg.optimize ? std::max(1, cfg.num_starts) : 1;
          const auto u0_pair = parse_u_inits(
              u_inits_h, dim, max_rows, "run_laplace_py u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
          LaplaceConfig sync_cfg = cfg;
          sync_cfg.n_threads = 1;
          try {
            return tvb::fit::bayes::run_laplace(
                post, sync_cfg, u0.empty() ? nullptr : u0.data(), u0_rows,
                nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(),
        nb::arg("config") = LaplaceConfig{}, nb::arg("u_inits") = nb::none());

    fit.def(
        "run_nuts_py",
        [parse_u_inits, parse_inv_metric_init](
            int dim, nb::callable lpg_fn, nb::object lp_fn,
            const NutsConfig &cfg, nb::handle u_inits_h,
            nb::handle inv_metric_h) {
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          const auto u0_pair = parse_u_inits(
              u_inits_h, dim, cfg.num_chains, "run_nuts_py u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
          auto inv_m = parse_inv_metric_init(
              inv_metric_h, dim, cfg.num_chains, cfg.metric, "run_nuts_py");
          NutsConfig sync_cfg = cfg;
          sync_cfg.n_threads = 1;
          try {
            return tvb::fit::bayes::run_nuts(
                post, sync_cfg, u0.empty() ? nullptr : u0.data(), u0_rows,
                inv_m.empty() ? nullptr : inv_m.data(), inv_m.size(), nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(), nb::arg("config") = NutsConfig{},
        nb::arg("u_inits") = nb::none(),
        nb::arg("inv_metric_init") = nb::none());
  }

  // -------------------------------------------------------------------------
  // Tier 2c: Batched FeaturePipeline extraction (_cpp.ir)
  // -------------------------------------------------------------------------
  m.def(
      "extract_pipeline_batch",
      [](nb::handle entries_h, int64_t n_sims, bool has_nan_fill,
         float nan_fill_value, int n_threads) -> nb::dict {
        if (n_sims < 0) {
          throw std::invalid_argument(
              "extract_pipeline_batch: n_sims must be >= 0");
        }
        const size_t n_sims_u = checked_int_cast<size_t>(n_sims);
        if (n_threads < 0) {
          throw std::invalid_argument(
              "extract_pipeline_batch: n_threads must be >= 0");
        }
        if (entries_h.is_none() || !is_non_string_sequence(entries_h)) {
          throw std::invalid_argument(
              "extract_pipeline_batch: entries must be a sequence of dicts");
        }

        nb::sequence seq = nb::borrow<nb::sequence>(entries_h);
        const size_t n_entries = nb::len(seq);
        std::vector<ContigFpView> data_views;
        data_views.reserve(n_entries);
        std::vector<ContigF64View> time_views;
        time_views.reserve(n_entries);
        std::vector<tvb::PipelineBatchEntry> entries;
        entries.reserve(n_entries);

        for (nb::handle item : seq) {
          if (!nb::isinstance<nb::dict>(item)) {
            throw std::invalid_argument(
                "extract_pipeline_batch: each entry must be a dict");
          }
          nb::dict d = nb::borrow<nb::dict>(item);
          auto get_key = [&d](const char *k) -> nb::object {
            return d.get(nb::str(k), nb::none());
          };

          nb::object data_obj = get_key("data");
          if (data_obj.is_none()) {
            throw std::invalid_argument(
                "extract_pipeline_batch: entry missing non-None 'data'");
          }
          ContigFpView dv = extract_contig_fp_view(
              data_obj, "extract_pipeline_batch entry['data']");
          if (dv.shape.size() != 5u) {
            throw std::invalid_argument(
                "extract_pipeline_batch: entry['data'] must be 5D (n_sims, "
                "n_time, n_voi, n_space, n_modes)");
          }
          if (dv.shape[0] != n_sims_u) {
            throw std::invalid_argument(
                "extract_pipeline_batch: entry n_sims mismatch");
          }
          for (size_t ax = 1u; ax < 5u; ++ax) {
            if (dv.shape[ax] >
                static_cast<size_t>(std::numeric_limits<int>::max())) {
              throw std::overflow_error(
                  "extract_pipeline_batch: entry dimension exceeds INT_MAX");
            }
          }

          tvb::PipelineBatchEntry e;
          e.n_sims = n_sims;
          e.n_time = static_cast<int>(dv.shape[1]);
          e.n_voi = static_cast<int>(dv.shape[2]);
          e.n_space = static_cast<int>(dv.shape[3]);
          e.n_modes = static_cast<int>(dv.shape[4]);
          if (dv.total_elems > 0u) {
            if (dv.is_f32) {
              e.data_f32 = dv.f32;
            } else {
              e.data_f64 = dv.f64;
            }
            data_views.push_back(std::move(dv));
          }

          nb::object voi_obj = get_key("voi_indices");
          if (!voi_obj.is_none()) {
            e.voi_indices = to_i32_vec(voi_obj);
          }

          nb::object cof_obj = get_key("check_only_finiteness");
          if (!cof_obj.is_none()) {
            e.check_only_finiteness =
                py_to_bool_safe(cof_obj, "check_only_finiteness");
          }

          nb::object fn_obj = get_key("feature_names");
          if (!fn_obj.is_none()) {
            e.feature_names = to_str_vec(fn_obj);
          }

          nb::object fp_obj = get_key("feature_params");
          if (!fp_obj.is_none()) {
            e.params = nb::cast<tvb::FeatureParams>(fp_obj);
          }

          nb::object ts_obj = get_key("times_shared");
          if (!ts_obj.is_none()) {
            e.times_shared = py_to_bool_safe(ts_obj, "times_shared");
          }

          nb::object tm_obj = get_key("times_ms");
          if (!tm_obj.is_none()) {
            ContigF64View tv = extract_contig_f64_view(
                tm_obj, "extract_pipeline_batch entry['times_ms']");
            if (e.times_shared) {
              if (tv.shape.size() != 1u ||
                  tv.shape[0] != static_cast<size_t>(e.n_time)) {
                throw std::invalid_argument(
                    "extract_pipeline_batch: times_ms must be 1D (n_time,) "
                    "when times_shared=True");
              }
            } else {
              if (tv.shape.size() != 2u || tv.shape[0] != n_sims_u ||
                  tv.shape[1] != static_cast<size_t>(e.n_time)) {
                throw std::invalid_argument(
                    "extract_pipeline_batch: times_ms must be 2D (n_sims, "
                    "n_time) when times_shared=False");
              }
            }
            if (tv.total_elems > 0u) {
              e.times_ms = tv.ptr;
              time_views.push_back(std::move(tv));
            }
          }

          entries.push_back(std::move(e));
        }

        tvb::PipelineBatchResult res;
        {
          nb::gil_scoped_release nogil;
          res = tvb::extract_pipeline_batch(entries, n_sims, has_nan_fill,
                                            nan_fill_value, n_threads);
        }

        const size_t out_n_sims_u = checked_int_cast<size_t>(res.n_sims);
        const size_t fdim_u = checked_int_cast<size_t>(res.feature_dim);
        auto feat_arr = make_owned_array<float>({out_n_sims_u, fdim_u});
        if (!res.features.empty()) {
          std::memcpy(feat_arr.data(), res.features.data(),
                      res.features.size() * sizeof(float));
        }

        auto fin_arr = make_owned_array<bool>({out_n_sims_u});
        bool *fin_dst = fin_arr.data();
        for (size_t i = 0u; i < res.sim_finite.size(); ++i) {
          fin_dst[i] = (res.sim_finite[i] != 0u);
        }

        nb::dict out;
        out["features"] = nb::cast(feat_arr, nb::rv_policy::move);
        out["sim_finite"] = nb::cast(fin_arr, nb::rv_policy::move);
        out["entry_offsets"] = nb::cast(res.entry_offsets);
        out["entry_dims"] = nb::cast(res.entry_dims);
        out["entry_feature_widths"] = nb::cast(res.entry_feature_widths);
        out["feature_names"] = nb::cast(res.feature_names);
        out["stft_token_shape"] =
            res.has_stft_token_shape
                ? nb::object(nb::make_tuple(res.stft_token_shape.first,
                                            res.stft_token_shape.second))
                : nb::none();
        return out;
      },
      nb::arg("entries"), nb::arg("n_sims"), nb::arg("has_nan_fill") = false,
      nb::arg("nan_fill_value") = 0.0f, nb::arg("n_threads") = 0);


  // Standalone NeuralODE forward, VJP, and Dual Jacobian entry points on `_cpp.ir`
  m.def(
      "eval_neural_ode_dfun",
      [](const NeuralOdeSpec &spec,
         nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig> x,
         nb::object c_obj, nb::object params_obj, nb::object lc_obj) {
        CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
        const size_t sv = static_cast<size_t>(cnode.desc.n_svar);
        const size_t cv = static_cast<size_t>(cnode.desc.n_cvar);
        const size_t nlc = static_cast<size_t>(cnode.desc.n_lc);
        const size_t np = static_cast<size_t>(cnode.desc.n_parm);
        if (x.shape(0) != sv || x.shape(1) == 0u || x.shape(2) == 0u) {
          throw std::invalid_argument(
              "eval_neural_ode_dfun: x must have shape (n_svar, n_node>=1, n_modes>=1)");
        }
        const int n_node = static_cast<int>(x.shape(1));
        const int n_modes = static_cast<int>(x.shape(2));
        const size_t nm = x.shape(1) * x.shape(2);

        std::vector<float> c_vec;
        if (cv > 0u && !c_obj.is_none()) {
          c_vec = to_float_vec(c_obj);
          if (c_vec.size() != cv * nm) {
            throw std::invalid_argument(
                "eval_neural_ode_dfun: c size mismatch");
          }
        }
        std::vector<float> p_vec;
        if (np > 0u && !params_obj.is_none()) {
          p_vec = to_float_vec(params_obj);
          if (p_vec.size() == np) {
            std::vector<float> p_full(static_cast<size_t>(n_node) * np);
            for (int j = 0; j < n_node; ++j) {
              std::copy(p_vec.begin(), p_vec.end(),
                        p_full.begin() + static_cast<ptrdiff_t>(j) *
                                             static_cast<ptrdiff_t>(np));
            }
            p_vec = std::move(p_full);
          } else if (p_vec.size() != static_cast<size_t>(n_node) * np) {
            throw std::invalid_argument(
                "eval_neural_ode_dfun: params size mismatch");
          }
        }
        std::vector<float> lc_vec;
        if (nlc > 0u && !lc_obj.is_none()) {
          lc_vec = to_float_vec(lc_obj);
          if (lc_vec.size() != nlc * nm) {
            throw std::invalid_argument(
                "eval_neural_ode_dfun: lc size mismatch");
          }
        }

        auto dx = make_owned_array<float>({sv, x.shape(1), x.shape(2)});
        const float *x_ptr = x.data();
        float *dx_ptr = dx.data();
        {
          nb::gil_scoped_release nogil;
          ::tvb::eval_neural_ode_dfun<1>(
              &cnode.desc, cnode.weights.data(), n_node, n_modes, x_ptr,
              c_vec.empty() ? nullptr : c_vec.data(),
              p_vec.empty() ? nullptr : p_vec.data(),
              lc_vec.empty() ? nullptr : lc_vec.data(), dx_ptr);
        }
        return nb::cast(dx, nb::rv_policy::move);
      },
      nb::arg("spec"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("lc") = nb::none());

  m.def(
      "eval_neural_ode_vjp",
      [](const NeuralOdeSpec &spec,
         nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig> x,
         nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig> adj_dx,
         nb::object c_obj, nb::object params_obj, nb::object lc_obj) {
        CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
        const size_t sv = static_cast<size_t>(cnode.desc.n_svar);
        const size_t cv = static_cast<size_t>(cnode.desc.n_cvar);
        const size_t nlc = static_cast<size_t>(cnode.desc.n_lc);
        const size_t np = static_cast<size_t>(cnode.desc.n_parm);
        if (x.shape(0) != sv || x.shape(1) == 0u || x.shape(2) == 0u) {
          throw std::invalid_argument(
              "eval_neural_ode_vjp: x must have shape (n_svar, n_node>=1, n_modes>=1)");
        }
        if (adj_dx.shape(0) != sv || adj_dx.shape(1) != x.shape(1) ||
            adj_dx.shape(2) != x.shape(2)) {
          throw std::invalid_argument(
              "eval_neural_ode_vjp: adj_dx shape must match x");
        }
        const int n_node = static_cast<int>(x.shape(1));
        const int n_modes = static_cast<int>(x.shape(2));
        const size_t nm = x.shape(1) * x.shape(2);

        std::vector<float> c_vec;
        if (cv > 0u && !c_obj.is_none()) {
          c_vec = to_float_vec(c_obj);
          if (c_vec.size() != cv * nm) {
            throw std::invalid_argument("eval_neural_ode_vjp: c size mismatch");
          }
        }
        std::vector<float> p_vec;
        if (np > 0u && !params_obj.is_none()) {
          p_vec = to_float_vec(params_obj);
          if (p_vec.size() == np) {
            std::vector<float> p_full(static_cast<size_t>(n_node) * np);
            for (int j = 0; j < n_node; ++j) {
              std::copy(p_vec.begin(), p_vec.end(),
                        p_full.begin() + static_cast<ptrdiff_t>(j) *
                                             static_cast<ptrdiff_t>(np));
            }
            p_vec = std::move(p_full);
          } else if (p_vec.size() != static_cast<size_t>(n_node) * np) {
            throw std::invalid_argument(
                "eval_neural_ode_vjp: params size mismatch");
          }
        }
        std::vector<float> lc_vec;
        if (nlc > 0u && !lc_obj.is_none()) {
          lc_vec = to_float_vec(lc_obj);
          if (lc_vec.size() != nlc * nm) {
            throw std::invalid_argument(
                "eval_neural_ode_vjp: lc size mismatch");
          }
        }

        auto adj_x = make_owned_array<float>({sv, x.shape(1), x.shape(2)});
        auto adj_c = make_owned_array<float>({cv, x.shape(1), x.shape(2)});
        auto adj_p = make_owned_array<double>({x.shape(1), np});
        auto adj_lc = make_owned_array<float>({nlc, x.shape(1), x.shape(2)});
        auto adj_w = make_owned_array<double>({cnode.weights.size()});

        const float *x_ptr = x.data();
        const float *adj_dx_ptr = adj_dx.data();
        float *adj_x_ptr = adj_x.data();
        float *adj_c_ptr = cv > 0u ? adj_c.data() : nullptr;
        double *adj_p_ptr = np > 0u ? adj_p.data() : nullptr;
        float *adj_lc_ptr = nlc > 0u ? adj_lc.data() : nullptr;
        double *adj_w_ptr = adj_w.data();
        {
          nb::gil_scoped_release nogil;
          ::tvb::neural_ode_vjp(
              &cnode.desc, cnode.weights.data(), n_node, n_modes, x_ptr,
              c_vec.empty() ? nullptr : c_vec.data(),
              p_vec.empty() ? nullptr : p_vec.data(),
              lc_vec.empty() ? nullptr : lc_vec.data(), adj_dx_ptr,
              adj_x_ptr, adj_c_ptr, adj_p_ptr, adj_lc_ptr, adj_w_ptr);
        }

        nb::dict out;
        out["adj_x"] = nb::cast(adj_x, nb::rv_policy::move);
        out["adj_c"] = nb::cast(adj_c, nb::rv_policy::move);
        out["adj_p"] = nb::cast(adj_p, nb::rv_policy::move);
        out["adj_lc"] = nb::cast(adj_lc, nb::rv_policy::move);
        out["adj_weights"] = nb::cast(adj_w, nb::rv_policy::move);
        return out;
      },
      nb::arg("spec"), nb::arg("x"), nb::arg("adj_dx"),
      nb::arg("c") = nb::none(), nb::arg("params") = nb::none(),
      nb::arg("lc") = nb::none());

  m.def(
      "eval_neural_ode_jacobian",
      [](const NeuralOdeSpec &spec, nb::handle x_h, nb::object c_obj,
         nb::object params_obj, nb::object lc_obj, const std::string &wrt,
         const std::string &dtype) {
        CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
        const bool want_x = (wrt == "state" || wrt == "all");
        const bool want_c = (wrt == "coupling" || wrt == "all");
        const bool want_p = (wrt == "params" || wrt == "all");
        const bool want_lc = (wrt == "local_coupling" || wrt == "all");
        if (!want_x && !want_c && !want_p && !want_lc) {
          throw std::invalid_argument(
              "eval_neural_ode_jacobian: wrt must be 'state', 'coupling', 'params', 'local_coupling', or 'all'");
        }
        const bool use_f64 = (dtype == "float64");
        if (!use_f64 && dtype != "float32") {
          throw std::invalid_argument(
              "eval_neural_ode_jacobian: dtype must be 'float32' or 'float64'");
        }

        const size_t sv = static_cast<size_t>(cnode.desc.n_svar);
        const size_t cv = static_cast<size_t>(cnode.desc.n_cvar);
        const size_t nlc = static_cast<size_t>(cnode.desc.n_lc);
        const size_t np = static_cast<size_t>(cnode.desc.n_parm);

        auto x_shape_obj = nb::getattr(x_h, "shape");
        auto x_shape_tup = nb::cast<std::vector<size_t>>(x_shape_obj);
        if (x_shape_tup.size() != 3u || x_shape_tup[0] != sv ||
            x_shape_tup[1] == 0u || x_shape_tup[2] == 0u) {
          throw std::invalid_argument(
              "eval_neural_ode_jacobian: x must have shape (n_svar, n_node>=1, n_modes>=1)");
        }
        const int n_node = static_cast<int>(x_shape_tup[1]);
        const int n_modes = static_cast<int>(x_shape_tup[2]);
        const size_t nm = x_shape_tup[1] * x_shape_tup[2];

        auto run_typed = [&](auto tag) -> nb::dict {
          using S = decltype(tag);
          auto to_s = [](nb::handle h) -> std::vector<S> {
            auto dv = to_double_vec(h);
            std::vector<S> out(dv.size());
            for (size_t i = 0; i < dv.size(); ++i) out[i] = static_cast<S>(dv[i]);
            return out;
          };
          auto xv = to_s(x_h);
          std::vector<S> cv_vec, pv_vec, lcv_vec;
          if (cv > 0u && !c_obj.is_none()) {
            cv_vec = to_s(c_obj);
            if (cv_vec.size() != cv * nm) {
              throw std::invalid_argument(
                  "eval_neural_ode_jacobian: c size mismatch");
            }
          }
          if (np > 0u && !params_obj.is_none()) {
            pv_vec = to_s(params_obj);
            if (pv_vec.size() == np) {
              std::vector<S> pf(static_cast<size_t>(n_node) * np);
              for (int j = 0; j < n_node; ++j) {
                std::copy(pv_vec.begin(), pv_vec.end(),
                          pf.begin() + static_cast<ptrdiff_t>(j) *
                                           static_cast<ptrdiff_t>(np));
              }
              pv_vec = std::move(pf);
            } else if (pv_vec.size() != static_cast<size_t>(n_node) * np) {
              throw std::invalid_argument(
                  "eval_neural_ode_jacobian: params size mismatch");
            }
          }
          if (nlc > 0u && !lc_obj.is_none()) {
            lcv_vec = to_s(lc_obj);
            if (lcv_vec.size() != nlc * nm) {
              throw std::invalid_argument(
                  "eval_neural_ode_jacobian: lc size mismatch");
            }
          }

          ad::ModelJacobianResult<S> res;
          {
            nb::gil_scoped_release nogil;
            res = ad::eval_neural_ode_jacobian<S>(
                cnode, n_node, n_modes, xv.data(),
                cv_vec.empty() ? nullptr : cv_vec.data(),
                pv_vec.empty() ? nullptr : pv_vec.data(),
                lcv_vec.empty() ? nullptr : lcv_vec.data(), want_x, want_c,
                want_p, want_lc);
          }

          auto pack = [](const std::vector<S> &v,
                         const std::vector<size_t> &sh) {
            auto a = make_owned_array<S>(sh);
            if (!v.empty()) std::memcpy(a.data(), v.data(), v.size() * sizeof(S));
            return nb::cast(a, nb::rv_policy::move);
          };
          nb::dict d;
          d["dx"] = pack(res.dx, {sv, x_shape_tup[1], x_shape_tup[2]});
          if (want_x) d["J_x"] = pack(res.J_x, {x_shape_tup[1], x_shape_tup[2], sv, sv});
          if (want_c) d["J_c"] = pack(res.J_c, {x_shape_tup[1], x_shape_tup[2], sv, cv});
          if (want_p) d["J_p"] = pack(res.J_p, {x_shape_tup[1], x_shape_tup[2], sv, np});
          if (want_lc) d["J_lc"] = pack(res.J_lc, {x_shape_tup[1], x_shape_tup[2], sv, nlc});
          return d;
        };

        if (use_f64) return run_typed(double{});
        return run_typed(float{});
      },
      nb::arg("spec"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("lc") = nb::none(),
      nb::arg("wrt") = "state", nb::arg("dtype") = "float64");
}

}  // namespace tvb::ir

namespace tvb {

namespace {

// ---- Balloon-Windkessel nominal parameters (tvb_balloon_windkessel.hpp) ----

using BwParameters = balloon_windkessel::Parameters;
constexpr std::pair<const char *, double BwParameters::*> bw_parameter_fields[] = {
    {"signal_decay_s", &BwParameters::signal_decay_s},
    {"flow_feedback_s2", &BwParameters::flow_feedback_s2},
    {"transit_time_s", &BwParameters::transit_time_s},
    {"grubb_exponent", &BwParameters::grubb_exponent},
    {"resting_extraction", &BwParameters::resting_extraction},
    {"intravascular_ratio", &BwParameters::intravascular_ratio},
    {"frequency_offset_hz", &BwParameters::frequency_offset_hz},
    {"relaxation_rate_per_s", &BwParameters::relaxation_rate_per_s},
    {"echo_time_s", &BwParameters::echo_time_s},
    {"resting_blood_volume", &BwParameters::resting_blood_volume},
};

nb::dict balloon_windkessel_nominal_params() {
  nb::dict d;
  for (const auto &[name, member] : bw_parameter_fields)
    d[name] = balloon_windkessel::kNominalParameters.*member;
  return d;
}

// ---- Feature extraction bindings (tvb_features.hpp) ------------------------

template <typename T>
nb::dict compute_features_impl(
    nb::ndarray<nb::numpy, const T, nb::ndim<2>, nb::c_contig> ts,
    const std::vector<std::string> &names, double fs, int bins, int order,
    nb::object lo, nb::object hi) {
  const size_t n_series_sz = ts.shape(0);
  const size_t n_time_sz = ts.shape(1);
  if (n_series_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_time_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_features: input dimension exceeds INT_MAX");
  }
  const int n_series = static_cast<int>(n_series_sz);
  const int n_time = static_cast<int>(n_time_sz);
  FeatureParams p;
  p.fs = fs;
  p.bins = bins;
  p.order = order;
  if (!lo.is_none() && !hi.is_none()) {
    p.has_band = true;
    p.lo = nb::cast<double>(lo);
    p.hi = nb::cast<double>(hi);
  }
  const T *ptr = ts.data();
  std::vector<BatchFeatureOutput> res;
  {
    nb::gil_scoped_release nogil;
    res = compute_batch_features<T>(ptr, n_series, n_time, names, p);
  }

  auto copy_checked = [](double *dst, size_t expected_elems,
                         const std::vector<double> &src,
                         const std::string &feat_name,
                         const char *field_name) {
    if (src.size() != expected_elems) {
      throw std::runtime_error(
          "compute_features: output buffer size mismatch for '" + feat_name +
          "' (" + field_name + ": got " + std::to_string(src.size()) +
          ", expected " + std::to_string(expected_elems) + ")");
    }
    if (expected_elems > 0u) {
      std::memcpy(dst, src.data(), expected_elems * sizeof(double));
    }
  };

  nb::dict out;
  for (const auto &bo : res) {
    const int n_sp_out = (bo.n_space_out >= 0) ? bo.n_space_out : n_series;
    if (n_sp_out < 0 || bo.n_freq < 0 || bo.n_components < 0 ||
        bo.n_tokens < 0 || bo.d_tok < 0) {
      throw std::runtime_error(
          "compute_features: negative output dimension for '" + bo.name + "'");
    }
    if (bo.name == "psd_raw") {
      auto freqs_arr =
          make_owned_array<double>({static_cast<size_t>(bo.n_freq)});
      copy_checked(freqs_arr.data(), static_cast<size_t>(freqs_arr.size()),
                   bo.freqs, bo.name, "freqs");
      auto psd_arr = make_owned_array<double>(
          {static_cast<size_t>(n_sp_out), static_cast<size_t>(bo.n_freq)});
      copy_checked(psd_arr.data(), static_cast<size_t>(psd_arr.size()),
                   bo.data, bo.name, "data");
      out[nb::str(bo.name.c_str())] = nb::make_tuple(freqs_arr, psd_arr);
    } else if (bo.is_stft_tokens) {
      auto freqs_arr =
          make_owned_array<double>({static_cast<size_t>(bo.n_freq)});
      copy_checked(freqs_arr.data(), static_cast<size_t>(freqs_arr.size()),
                   bo.freqs, bo.name, "freqs");
      auto tok_arr = make_owned_array<double>(
          {static_cast<size_t>(bo.n_tokens), static_cast<size_t>(bo.d_tok)});
      copy_checked(tok_arr.data(), static_cast<size_t>(tok_arr.size()),
                   bo.data, bo.name, "data");
      out[nb::str(bo.name.c_str())] = nb::make_tuple(freqs_arr, tok_arr);
    } else if (bo.is_multi_component || bo.n_components > 1 ||
               bo.name == "moments" || bo.name == "spectrum_stats" ||
               bo.name == "spectrum_moments") {
      auto arr = make_owned_array<double>(
          {static_cast<size_t>(bo.n_components),
           static_cast<size_t>(n_sp_out)});
      copy_checked(arr.data(), static_cast<size_t>(arr.size()), bo.data,
                   bo.name, "data");
      out[nb::str(bo.name.c_str())] = arr;
    } else {
      auto arr = make_owned_array<double>({static_cast<size_t>(n_sp_out)});
      copy_checked(arr.data(), static_cast<size_t>(arr.size()), bo.data,
                   bo.name, "data");
      out[nb::str(bo.name.c_str())] = arr;
    }
  }
  return out;
}

template <typename T>
nb::dict compute_features_v2_impl(
    nb::ndarray<nb::numpy, const T, nb::ndim<4>, nb::c_contig> ts,
    const std::vector<std::string> &names, const FeatureParams &params,
    nb::object times_ms_obj) {
  const size_t n_outer_sz = ts.shape(0);
  const size_t n_space_sz = ts.shape(1);
  const size_t n_modes_sz = ts.shape(2);
  const size_t n_time_sz = ts.shape(3);
  if (n_outer_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_space_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_modes_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_time_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_features_v2: input dimension exceeds INT_MAX");
  }
  const int n_outer = static_cast<int>(n_outer_sz);
  const int n_space = static_cast<int>(n_space_sz);
  const int n_modes = static_cast<int>(n_modes_sz);
  const int n_time = static_cast<int>(n_time_sz);

  std::vector<double> times_vec;
  if (!times_ms_obj.is_none()) {
    nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig> t_arr;
    if (nb::try_cast(times_ms_obj, t_arr)) {
      times_vec.assign(t_arr.data(), t_arr.data() + t_arr.size());
    } else {
      auto np = nb::module_::import_("numpy");
      nb::object c_arr =
          np.attr("ascontiguousarray")(times_ms_obj, nb::arg("dtype") = "float64");
      nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig> ca =
          nb::cast<
              nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig>>(
              c_arr);
      times_vec.assign(ca.data(), ca.data() + ca.size());
    }
    if (times_vec.size() != n_time_sz) {
      throw std::invalid_argument(
          "compute_features_v2: times_ms length must match time axis");
    }
  }

  const T *ptr = ts.data();
  const double *tptr = times_vec.empty() ? nullptr : times_vec.data();
  std::vector<BatchFeatureOutput> res;
  {
    nb::gil_scoped_release nogil;
    res = compute_batch_features_nd<T>(ptr, n_outer, n_space, n_modes, n_time,
                                       names, params, tptr);
  }

  auto copy_checked = [](double *dst, size_t expected_elems,
                         const std::vector<double> &src,
                         const std::string &feat_name,
                         const char *field_name) {
    if (src.size() != expected_elems) {
      throw std::runtime_error(
          "compute_features_v2: output buffer size mismatch for '" + feat_name +
          "' (" + field_name + ": got " + std::to_string(src.size()) +
          ", expected " + std::to_string(expected_elems) + ")");
    }
    if (expected_elems > 0u) {
      std::memcpy(dst, src.data(), expected_elems * sizeof(double));
    }
  };

  nb::dict out;
  for (const auto &bo : res) {
    const int n_sp_out = (bo.n_space_out >= 0) ? bo.n_space_out : n_space;
    if (n_sp_out < 0 || bo.n_freq < 0 || bo.n_components < 0 ||
        bo.n_tokens < 0 || bo.d_tok < 0 || bo.n_windows < 0) {
      throw std::runtime_error(
          "compute_features_v2: negative output dimension for '" + bo.name +
          "'");
    }
    std::vector<size_t> shape;
    if (bo.has_windows) shape.push_back(static_cast<size_t>(bo.n_windows));

    if (bo.name == "psd_raw") {
      auto freqs_arr = make_owned_array<double>({static_cast<size_t>(bo.n_freq)});
      copy_checked(freqs_arr.data(), static_cast<size_t>(freqs_arr.size()),
                   bo.freqs, bo.name, "freqs");
      shape.push_back(n_outer_sz);
      shape.push_back(static_cast<size_t>(n_sp_out));
      shape.push_back(n_modes_sz);
      shape.push_back(static_cast<size_t>(bo.n_freq));
      auto psd_arr = make_owned_array<double>(shape);
      copy_checked(psd_arr.data(), static_cast<size_t>(psd_arr.size()),
                   bo.data, bo.name, "data");
      out[nb::str(bo.name.c_str())] = nb::make_tuple(freqs_arr, psd_arr);
    } else if (bo.is_stft_tokens) {
      auto freqs_arr = make_owned_array<double>({static_cast<size_t>(bo.n_freq)});
      copy_checked(freqs_arr.data(), static_cast<size_t>(freqs_arr.size()),
                   bo.freqs, bo.name, "freqs");
      shape.push_back(static_cast<size_t>(bo.n_tokens));
      shape.push_back(static_cast<size_t>(bo.d_tok));
      auto tok_arr = make_owned_array<double>(shape);
      copy_checked(tok_arr.data(), static_cast<size_t>(tok_arr.size()),
                   bo.data, bo.name, "data");
      out[nb::str(bo.name.c_str())] = nb::make_tuple(freqs_arr, tok_arr);
    } else if (bo.is_multi_component || bo.n_components > 1 ||
               bo.name == "moments" || bo.name == "spectrum_moments") {
      shape.push_back(static_cast<size_t>(bo.n_components));
      shape.push_back(n_outer_sz);
      shape.push_back(static_cast<size_t>(n_sp_out));
      shape.push_back(n_modes_sz);
      auto arr = make_owned_array<double>(shape);
      copy_checked(arr.data(), static_cast<size_t>(arr.size()), bo.data,
                   bo.name, "data");
      out[nb::str(bo.name.c_str())] = arr;
    } else {
      shape.push_back(n_outer_sz);
      shape.push_back(static_cast<size_t>(n_sp_out));
      shape.push_back(n_modes_sz);
      auto arr = make_owned_array<double>(shape);
      copy_checked(arr.data(), static_cast<size_t>(arr.size()), bo.data,
                   bo.name, "data");
      out[nb::str(bo.name.c_str())] = arr;
    }
  }
  return out;
}

struct py_online_feature_accum {
  int width = 8;
  std::unique_ptr<OnlineFeatureAccum<1>> a1;
  std::unique_ptr<OnlineFeatureAccum<4>> a4;
  std::unique_ptr<OnlineFeatureAccum<8>> a8;
  std::unique_ptr<OnlineFeatureAccum<16>> a16;

  explicit py_online_feature_accum(int width_ = 8) : width(width_) {
    switch (width_) {
      case 1:  a1  = std::make_unique<OnlineFeatureAccum<1>>();  break;
      case 4:  a4  = std::make_unique<OnlineFeatureAccum<4>>();  break;
      case 8:  a8  = std::make_unique<OnlineFeatureAccum<8>>();  break;
      case 16: a16 = std::make_unique<OnlineFeatureAccum<16>>(); break;
      default:
        throw std::invalid_argument(
            "OnlineFeatureAccum width must be one of {1, 4, 8, 16}");
    }
  }

  template <typename F> void dispatch(F &&f) {
    switch (width) {
      case 1:  f(*a1);  break;
      case 4:  f(*a4);  break;
      case 8:  f(*a8);  break;
      case 16: f(*a16); break;
    }
  }

  template <typename F> void dispatch(F &&f) const {
    switch (width) {
      case 1:  f(*a1);  break;
      case 4:  f(*a4);  break;
      case 8:  f(*a8);  break;
      case 16: f(*a16); break;
    }
  }

  void reset(int n_voi, int n_node, double dt_sample = 1.0) {
    dispatch([&](auto &a) { a.reset(n_voi, n_node, dt_sample); });
  }

  template <typename T>
  void update_typed(nb::ndarray<nb::numpy, const T, nb::c_contig> obs_row) {
    dispatch([&](auto &a) {
      const size_t expected = a.num_series();
      if (obs_row.size() != expected)
        throw std::invalid_argument("OnlineFeatureAccum::update: size mismatch");
      a.update(obs_row.data());
    });
  }

  nb::dict finalize(const std::vector<std::string> &names,
                    int order = 4) const {
    nb::dict out;
    dispatch([&](const auto &a) {
      constexpr int W = std::remove_reference_t<decltype(a)>::WIDTH;
      for (const auto &name : names) {
        const int n_comp = OnlineFeatureAccum<W>::feature_components(name, order);
        std::vector<size_t> shape;
        if (name == "moments" || name == "temporal_moments") {
          shape = {(size_t)n_comp, (size_t)a.n_voi, (size_t)a.n_node, (size_t)W};
        } else {
          shape = {(size_t)a.n_voi, (size_t)a.n_node, (size_t)W};
        }
        auto arr = make_owned_array<double>(shape);
        a.finalize_into(name, arr.data(), order);
        out[nb::str(name.c_str())] = arr;
      }
    });
    return out;
  }
};

// Model metadata for the dfuns compiled into this module at build time:
// class name -> {mid, n_parm, n_cvar, n_svar, parm_names, signature}, i.e.
// the same shape dfungen's meta dict has. Read straight from the generated
// table, so Python and the kernels cannot disagree about ids or parameter
// order. Empty when the extension was built without the generated TU.
nb::dict generic_model_table() {
  nb::dict out;
#ifdef TVB_HAVE_BUILTIN_GEN
  const int n = tvb_builtin_count();
  for (int i = 0; i < n; i++) {
    const tvb_gen_entry *e = tvb_builtin_entry(i);
    if (e == nullptr || e->name == nullptr) continue;
    nb::list parm;
    for (int k = 0; k < e->n_parm; k++)
      parm.append(nb::str(e->parm_names[k] ? e->parm_names[k] : ""));
    nb::dict rec;
    rec["mid"] = e->mid;
    rec["n_parm"] = e->n_parm;
    rec["n_cvar"] = e->n_cvar;
    rec["n_svar"] = e->n_svar;
    rec["parm_names"] = parm;
    rec["signature"] = nb::str(e->signature ? e->signature : "");
    out[nb::str(e->name)] = rec;
  }
#endif
  return out;
}

}  // namespace

}  // namespace tvb

namespace tvb::cde {
void bind_cde_and_infer_modules(nanobind::module_ &m);
}  // namespace tvb::cde

namespace tvb::gdist {
void bind_gdist_module(nanobind::module_ &m);
}  // namespace tvb::gdist

NB_MODULE(_cpp, m) {
  m.doc() = "TVB C++ simulator core (typed IR + runtime SIMD kernels)";
  m.def("active_isa", &tvb::active_isa_name);
  m.def("cpp_executor_supported", &tvb::cpp_executor_supported);
  m.def("isa_dot_probe",
        [](nb::ndarray<nb::numpy, const float, nb::c_contig> a,
           nb::ndarray<nb::numpy, const float, nb::c_contig> b) {
          if (a.ndim() != 1 || b.ndim() != 1)
            throw std::invalid_argument(
                "isa_dot_probe expects 1D float32 arrays");
          if (a.shape(0) != b.shape(0))
            throw std::invalid_argument("isa_dot_probe: array length mismatch");
          if (a.shape(0) > (size_t)std::numeric_limits<int>::max())
            throw std::invalid_argument("isa_dot_probe: array too large");
          return tvb::isa_dot_probe_dispatch(a.data(), b.data(),
                                             static_cast<int>(a.shape(0)));
        },
        nb::arg("a"), nb::arg("b"));
  m.def("generic_model_table", &tvb::generic_model_table);
  m.def("balloon_windkessel_nominal_params",
        &tvb::balloon_windkessel_nominal_params);
  m.def("compute_features", &tvb::compute_features_impl<float>,
        nb::arg("ts"), nb::arg("names"), nb::arg("fs") = 1.0,
        nb::arg("bins") = 20, nb::arg("order") = 4,
        nb::arg("lo") = nb::none(), nb::arg("hi") = nb::none());
  m.def("compute_features", &tvb::compute_features_impl<double>,
        nb::arg("ts"), nb::arg("names"), nb::arg("fs") = 1.0,
        nb::arg("bins") = 20, nb::arg("order") = 4,
        nb::arg("lo") = nb::none(), nb::arg("hi") = nb::none());

  nb::class_<tvb::py_online_feature_accum>(m, "OnlineFeatureAccum")
      .def(nb::init<int>(), nb::arg("width") = 8)
      .def("reset", &tvb::py_online_feature_accum::reset,
           nb::arg("n_voi"), nb::arg("n_node"), nb::arg("dt_sample") = 1.0)
      .def("update", &tvb::py_online_feature_accum::update_typed<float>,
           nb::arg("obs_row"))
      .def("update", &tvb::py_online_feature_accum::update_typed<double>,
           nb::arg("obs_row"))
      .def("finalize", &tvb::py_online_feature_accum::finalize,
           nb::arg("names"), nb::arg("order") = 4);

  tvb::ir::bind_ir_module(m);
  // Registered after `bind_ir_module` so `tvb::FeatureParams` is already in
  // nanobind's type registry when the default argument is converted.
  m.def("compute_features_v2", &tvb::compute_features_v2_impl<float>,
        nb::arg("ts"), nb::arg("names"),
        nb::arg("params") = tvb::FeatureParams{}, nb::arg("times_ms") = nb::none());
  m.def("compute_features_v2", &tvb::compute_features_v2_impl<double>,
        nb::arg("ts"), nb::arg("names"),
        nb::arg("params") = tvb::FeatureParams{}, nb::arg("times_ms") = nb::none());

  tvb::cde::bind_cde_and_infer_modules(m);
  tvb::gdist::bind_gdist_module(m);
  tvb::ir::bind_bifurcation_module(m);
}
