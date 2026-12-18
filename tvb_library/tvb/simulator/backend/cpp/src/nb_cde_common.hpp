// Shared nanobind helpers and submodule declarations for ml, cde, and infer.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "tvb/ml.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_enums.hpp"
#include "tvb_infer.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_mc_sampler.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_priors.hpp"

namespace tvb::cde {
namespace nb = nanobind;
namespace detail {

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

template <typename T>
nb::ndarray<nb::numpy, T> make_owned_array(const std::vector<size_t> &shape) {
  size_t n = 1u;
  for (size_t s : shape) n = checked_mul_sz(n, s, "make_owned_array");
  (void)checked_mul_sz(n, sizeof(T), "make_owned_array");
  auto guard = std::make_unique<T[]>(n);
  T *buf = guard.get();
  nb::capsule owner(buf,
                    [](void *p) noexcept { delete[] static_cast<T *>(p); });
  guard.release();
  return nb::ndarray<nb::numpy, T>(buf, shape.size(), shape.data(), owner);
}

template <typename T>
nb::ndarray<nb::numpy, T> vec_to_ndarray(const std::vector<T> &vec,
                                         const std::vector<size_t> &shape) {
  auto arr = make_owned_array<T>(shape);
  if (vec.size() != static_cast<size_t>(arr.size())) {
    throw std::invalid_argument("vec_to_ndarray: vector/shape size mismatch");
  }
  if (!vec.empty()) {
    std::memcpy(arr.data(), vec.data(), vec.size() * sizeof(T));
  }
  return arr;
}

template <typename T>
std::vector<T> extract_fp_array(nb::handle h, std::vector<size_t> &shape_out) {
  shape_out.clear();
  std::vector<T> out;
  if (h.is_none()) return out;

  {
    nb::ndarray<nb::numpy, const T, nb::c_contig> arr;
    if (nb::try_cast(h, arr)) {
      shape_out.resize(arr.ndim());
      for (size_t d = 0; d < arr.ndim(); ++d) shape_out[d] = arr.shape(d);
      out.assign(arr.data(), arr.data() + arr.size());
      return out;
    }
  }
  {
    using OtherFP = std::conditional_t<std::is_same_v<T, float>, double, float>;
    nb::ndarray<nb::numpy, const OtherFP, nb::c_contig> arr;
    if (nb::try_cast(h, arr)) {
      shape_out.resize(arr.ndim());
      for (size_t d = 0; d < arr.ndim(); ++d) shape_out[d] = arr.shape(d);
      out.resize(arr.size());
      const OtherFP *p = arr.data();
      for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<T>(p[i]);
      return out;
    }
  }

  auto np = nb::module_::import_("numpy");
  const char *dt = std::is_same_v<T, double> ? "float64" : "float32";
  nb::object arr_obj = np.attr("ascontiguousarray")(h, nb::arg("dtype") = dt);
  nb::ndarray<nb::numpy, const T, nb::c_contig> arr;
  if (!nb::try_cast(arr_obj, arr)) {
    throw std::invalid_argument("expected numeric array or sequence");
  }
  shape_out.resize(arr.ndim());
  for (size_t d = 0; d < arr.ndim(); ++d) shape_out[d] = arr.shape(d);
  out.assign(arr.data(), arr.data() + arr.size());
  return out;
}

inline void validate_py_int_sequence(nb::handle h, int depth = 0) {
  if (depth > 16) {
    throw std::invalid_argument("sequence nesting depth exceeds limit");
  }
  if (nb::isinstance<nb::bool_>(h) || nb::isinstance<nb::str>(h) ||
      nb::isinstance<nb::bytes>(h) || nb::isinstance<nb::bytearray>(h)) {
    throw std::invalid_argument(
        "expected integer array or sequence, not bool/str/bytes");
  }
  if (nb::ndarray_check(h)) {
    nb::object arr_obj = nb::borrow<nb::object>(h);
    const std::string kind =
        nb::cast<std::string>(arr_obj.attr("dtype").attr("kind"));
    if (kind != "i" && kind != "u") {
      throw std::invalid_argument("expected integer ndarray");
    }
    return;
  }
  if (nb::isinstance<nb::sequence>(h)) {
    nb::sequence seq = nb::borrow<nb::sequence>(h);
    for (nb::handle item : seq) {
      validate_py_int_sequence(item, depth + 1);
    }
    return;
  }
  if (PyObject *raw_dt = PyObject_GetAttrString(h.ptr(), "dtype")) {
    nb::object dt = nb::steal<nb::object>(raw_dt);
    if (PyObject *raw_kind = PyObject_GetAttrString(dt.ptr(), "kind")) {
      nb::object kind_obj = nb::steal<nb::object>(raw_kind);
      std::string kind;
      if (nb::try_cast<std::string>(kind_obj, kind) &&
          (kind == "i" || kind == "u")) {
        return;
      }
      throw std::invalid_argument("expected integer scalar");
    }
    PyErr_Clear();
  } else {
    PyErr_Clear();
  }
  if (!PyIndex_Check(h.ptr())) {
    throw std::invalid_argument("expected integer array or sequence");
  }
}

template <typename DstT>
inline std::vector<DstT> extract_int_array(nb::handle h,
                                           std::vector<size_t> &shape_out,
                                           const char *ctx) {
  static_assert(std::is_same_v<DstT, int64_t> ||
                    std::is_same_v<DstT, uint32_t>,
                "extract_int_array supports int64_t and uint32_t");
  shape_out.clear();
  std::vector<DstT> out;
  if (h.is_none()) return out;

  {
    nb::ndarray<nb::numpy, const DstT, nb::c_contig> arr;
    if (nb::try_cast(h, arr, /*convert=*/false)) {
      shape_out.resize(arr.ndim());
      for (size_t d = 0; d < arr.ndim(); ++d) shape_out[d] = arr.shape(d);
      out.assign(arr.data(), arr.data() + arr.size());
      return out;
    }
  }

  validate_py_int_sequence(h);
  auto np = nb::module_::import_("numpy");
  nb::object raw = np.attr("asarray")(h);
  if (nb::cast<size_t>(raw.attr("size")) == 0u) {
    const char *dt = std::is_same_v<DstT, uint32_t> ? "uint32" : "int64";
    nb::object empty_arr_obj =
        np.attr("ascontiguousarray")(raw, nb::arg("dtype") = dt);
    nb::ndarray<nb::numpy, const DstT, nb::c_contig> arr;
    if (!nb::try_cast(empty_arr_obj, arr, /*convert=*/false)) {
      throw std::invalid_argument(std::string(ctx) +
                                  ": expected integer array or sequence");
    }
    shape_out.resize(arr.ndim());
    for (size_t d = 0; d < arr.ndim(); ++d) shape_out[d] = arr.shape(d);
    return out;
  }

  const std::string kind =
      nb::cast<std::string>(raw.attr("dtype").attr("kind"));
  if (kind == "O") {
    throw std::out_of_range(std::string(ctx) +
                            ": integer value out of 64-bit range");
  }
  if (kind != "i" && kind != "u") {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected integer array or sequence");
  }

  if (kind == "i") {
    nb::object arr_obj =
        np.attr("ascontiguousarray")(raw, nb::arg("dtype") = "int64");
    nb::ndarray<nb::numpy, const int64_t, nb::c_contig> arr;
    if (!nb::try_cast(arr_obj, arr, /*convert=*/false)) {
      throw std::invalid_argument(std::string(ctx) +
                                  ": expected integer array or sequence");
    }
    shape_out.resize(arr.ndim());
    for (size_t d = 0; d < arr.ndim(); ++d) shape_out[d] = arr.shape(d);
    const size_t n = arr.size();
    const int64_t *p = arr.data();
    out.resize(n);
    if constexpr (std::is_same_v<DstT, int64_t>) {
      if (n > 0) std::memcpy(out.data(), p, n * sizeof(int64_t));
    } else {
      for (size_t i = 0; i < n; ++i) {
        if (p[i] < 0 ||
            static_cast<uint64_t>(p[i]) >
                static_cast<uint64_t>(std::numeric_limits<DstT>::max())) {
          throw std::out_of_range(std::string(ctx) +
                                  ": value out of uint32 range");
        }
        out[i] = static_cast<DstT>(p[i]);
      }
    }
    return out;
  }

  nb::object arr_obj =
      np.attr("ascontiguousarray")(raw, nb::arg("dtype") = "uint64");
  nb::ndarray<nb::numpy, const uint64_t, nb::c_contig> arr;
  if (!nb::try_cast(arr_obj, arr, /*convert=*/false)) {
    throw std::invalid_argument(std::string(ctx) +
                                ": expected unsigned integer array or sequence");
  }
  shape_out.resize(arr.ndim());
  for (size_t d = 0; d < arr.ndim(); ++d) shape_out[d] = arr.shape(d);
  const size_t n = arr.size();
  const uint64_t *p = arr.data();
  out.resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (p[i] > static_cast<uint64_t>(std::numeric_limits<DstT>::max())) {
      throw std::out_of_range(std::string(ctx) + ": integer value out of range");
    }
    out[i] = static_cast<DstT>(p[i]);
  }
  return out;
}

inline std::vector<int64_t> extract_i64_array(nb::handle h,
                                              std::vector<size_t> &shape_out) {
  return extract_int_array<int64_t>(h, shape_out, "extract_i64_array");
}

inline std::vector<int32_t> extract_i32_vec(nb::handle h) {
  std::vector<size_t> sh;
  std::vector<int64_t> raw = extract_i64_array(h, sh);
  std::vector<int32_t> out(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] < std::numeric_limits<int32_t>::min() ||
        raw[i] > std::numeric_limits<int32_t>::max()) {
      throw std::out_of_range("int32 value out of range");
    }
    out[i] = static_cast<int32_t>(raw[i]);
  }
  return out;
}

inline std::vector<float> extract_f32_or_u32_bits(nb::handle h) {
  if (h.is_none()) return {};
  {
    nb::ndarray<nb::numpy, const float, nb::c_contig> arr;
    if (nb::try_cast(h, arr, /*convert=*/false)) {
      return std::vector<float>(arr.data(), arr.data() + arr.size());
    }
  }
  {
    nb::ndarray<nb::numpy, const uint32_t, nb::c_contig> arr;
    if (nb::try_cast(h, arr, /*convert=*/false)) {
      std::vector<float> out(arr.size());
      if (!out.empty()) {
        std::memcpy(out.data(), arr.data(), out.size() * sizeof(float));
      }
      return out;
    }
  }
  std::vector<size_t> sh;
  return extract_fp_array<float>(h, sh);
}

inline std::vector<uint32_t> extract_u32_array(nb::handle h,
                                                std::vector<size_t> &shape_out) {
  return extract_int_array<uint32_t>(h, shape_out, "extract_u32_array");
}

inline std::string to_lower_str(std::string s) {
  for (char &ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

inline PermuteKind parse_permute_kind(nb::handle h) {
  if (h.is_none()) return PermuteKind::Alternating;
  PermuteKind pk{};
  if (nb::try_cast(h, pk)) return pk;
  if (nb::isinstance<nb::str>(h)) {
    const std::string s = to_lower_str(nb::cast<std::string>(h));
    if (s == "alternating") return PermuteKind::Alternating;
    if (s == "random") return PermuteKind::Random;
    if (s == "none") return PermuteKind::None;
  }
  throw std::invalid_argument(
      "permute must be PermuteKind or 'alternating'/'random'/'none'");
}

inline AttnType parse_attn_type(nb::handle h) {
  if (h.is_none()) return AttnType::Softmax;
  AttnType at{};
  if (nb::try_cast(h, at)) return at;
  if (nb::isinstance<nb::str>(h)) {
    const std::string s = to_lower_str(nb::cast<std::string>(h));
    if (s == "softmax") return AttnType::Softmax;
    if (s == "linear") return AttnType::Linear;
  }
  throw std::invalid_argument("attn_type must be AttnType or 'softmax'/'linear'");
}

inline CdeKind parse_cde_kind(nb::handle h) {
  if (h.is_none()) return CdeKind::MAF;
  CdeKind ck{};
  if (nb::try_cast(h, ck)) return ck;
  if (nb::isinstance<nb::str>(h)) {
    const std::string s = to_lower_str(nb::cast<std::string>(h));
    if (s == "mdn") return CdeKind::MDN;
    if (s == "maf") return CdeKind::MAF;
    if (s == "nsf") return CdeKind::NSF;
    if (s == "attn_maf" || s == "attnmaf" || s == "attn") {
      return CdeKind::AttnMAF;
    }
  }
  throw std::invalid_argument(
      "est_kind must be CdeKind or 'mdn'/'maf'/'nsf'/'attn_maf'");
}

inline std::vector<int> parse_hidden_dims(nb::handle hd, nb::object hidden_units,
                                   nb::object n_hidden_layers,
                                   std::vector<int> default_dims) {
  if (!hd.is_none()) {
    int single = 0;
    if (nb::try_cast(hd, single)) {
      int nl = 2;
      if (!n_hidden_layers.is_none()) nl = nb::cast<int>(n_hidden_layers);
      if (nl <= 0 || nl > kMaxCdeDim || single <= 0 || single > kMaxCdeDim) {
        throw std::invalid_argument(
            "hidden_dims/n_hidden_layers must be in [1, 65536]");
      }
      return std::vector<int>(static_cast<size_t>(nl), single);
    }
    std::vector<int> out;
    if (!nb::try_cast(hd, out)) {
      const auto iv = extract_i32_vec(hd);
      out.assign(iv.begin(), iv.end());
    }
    for (int h : out) {
      if (h <= 0 || h > kMaxCdeDim) {
        throw std::invalid_argument("hidden_dims entries must be in [1, 65536]");
      }
    }
    return out;
  }
  if (!hidden_units.is_none()) {
    const int hu = nb::cast<int>(hidden_units);
    int nl = 2;
    if (!n_hidden_layers.is_none()) nl = nb::cast<int>(n_hidden_layers);
    if (hu <= 0 || hu > kMaxCdeDim || nl <= 0 || nl > kMaxCdeDim) {
      throw std::invalid_argument(
          "hidden_units and n_hidden_layers must be in [1, 65536]");
    }
    return std::vector<int>(static_cast<size_t>(nl), hu);
  }
  return default_dims;
}

template <typename T>
void extract_attn_bias(nb::handle obj, int seq_len, int n_heads,
                       std::vector<T> &out_vec, int &out_heads) {
  out_vec.clear();
  out_heads = 0;
  if (obj.is_none()) return;
  if (seq_len <= 0 || n_heads <= 0) {
    throw std::invalid_argument(
        "attn_bias requires positive seq_len and n_heads");
  }
  std::vector<size_t> sh;
  out_vec = extract_fp_array<T>(obj, sh);
  if (sh.size() == 2 && sh[0] == static_cast<size_t>(seq_len) &&
      sh[1] == static_cast<size_t>(seq_len)) {
    out_heads = 1;
    return;
  }
  if (sh.size() == 3 &&
      (sh[0] == 1u || sh[0] == static_cast<size_t>(n_heads)) &&
      sh[1] == static_cast<size_t>(seq_len) &&
      sh[2] == static_cast<size_t>(seq_len)) {
    out_heads = static_cast<int>(sh[0]);
    return;
  }
  throw std::invalid_argument(
      "attn_bias must have shape (seq_len, seq_len) or (1|n_heads, seq_len, seq_len)");
}

}  // namespace detail

void bind_ml_submodule(nanobind::module_ &m);
void bind_cde_submodule(nanobind::module_ &m);
void bind_infer_submodule(nanobind::module_ &m);

}  // namespace tvb::cde
