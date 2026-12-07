// Nanobind bindings for the TVB C++ `_cpp` extension module
// and its typed C++ IR submodule (`_cpp.ir`, Layers 0-3).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../tvb_abi.hpp"
#include "../tvb_balloon_windkessel.hpp"
#include "../tvb_features.hpp"
#include "../tvb_isa_probe.hpp"
#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_enums.hpp"
#include "tvb_equations.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_isa_dispatch.hpp"
#include "tvb_model_registry.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_batch_runner.hpp"
#include "tvb_runner.hpp"
#include "tvb_sweep.hpp"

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
  T *buf = new T[n]();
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

std::vector<std::vector<float>> to_float_vec_list(nb::handle h) {
  std::vector<std::vector<float>> out;
  if (h.is_none()) return out;
  if (!is_non_string_sequence(h)) {
    throw std::invalid_argument(
        "expected a sequence of initial-state arrays or None");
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
        if (x.ndim() != 3 || x.shape(2) < 1) {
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
        if (params.ndim() != 2 || params.shape(0) != n_node_s ||
            params.shape(1) != static_cast<size_t>(mi->n_parm)) {
          throw std::invalid_argument(
              "eval_model_dfun: params must have shape (n_node, n_parm)");
        }

        const bool is_ct_mhsa =
            (model_id == tvb::MOD_CT_MHSA && mi->name == "CorticoThalamicMHSA");
        size_t expected_svar = static_cast<size_t>(mi->n_svar);
        size_t expected_cvar = static_cast<size_t>(mi->n_cvar);
        size_t expected_derived =
            static_cast<size_t>(std::max(0, mi->derived_size));
        const bool is_rs_fhn = (mi->name == "ReducedSetFitzHughNagumo");
        const bool is_rs_hr = (mi->name == "ReducedSetHindmarshRose");

        if (is_ct_mhsa) {
          if (n_node <= 0) {
            throw std::invalid_argument(
                "eval_model_dfun: CorticoThalamicMHSA requires n_node >= 1");
          }
          if (mi->n_parm < 16) {
            throw std::invalid_argument(
                "eval_model_dfun: CorticoThalamicMHSA requires n_parm >= 16");
          }
          auto read_int_param = [](float val, const char *pname) -> int {
            const float r = std::round(val);
            if (!std::isfinite(val) || std::abs(val - r) > 1e-5f) {
              throw std::invalid_argument(
                  std::string("eval_model_dfun: CorticoThalamicMHSA ") +
                  pname + " must be an integer");
            }
            return static_cast<int>(r);
          };
          const float *p_ptr = params.data();
          const int H = read_int_param(p_ptr[0], "n_heads");
          const int d_k = read_int_param(p_ptr[1], "d_k");
          const int d_v = read_int_param(p_ptr[2], "d_v");
          const int D = read_int_param(p_ptr[3], "d_model");
          if (H < 1 || H > 32 || d_k < 1 || d_k > 128 || d_v < 1 ||
              d_v > 128 || D < 1 || D > 256) {
            throw std::invalid_argument(
                "eval_model_dfun: CorticoThalamicMHSA dims out of range "
                "(1<=H<=32, 1<=d_k,d_v<=128, 1<=d_model<=256)");
          }
          const bool tau_disc0 = (p_ptr[6] <= 0.0f);
          const bool tau_y_disc0 = (p_ptr[7] <= 0.0f);
          if (tau_disc0 != tau_y_disc0) {
            throw std::invalid_argument(
                "eval_model_dfun: CorticoThalamicMHSA requires tau and tau_y "
                "to be both <= 0 (discrete) or both > 0 (continuous)");
          }
          for (int n = 0; n < n_node; ++n) {
            const size_t base =
                static_cast<size_t>(n) * static_cast<size_t>(mi->n_parm);
            if (n > 0 && (std::abs(p_ptr[base + 0] - p_ptr[0]) > 1e-5f ||
                          std::abs(p_ptr[base + 1] - p_ptr[1]) > 1e-5f ||
                          std::abs(p_ptr[base + 2] - p_ptr[2]) > 1e-5f ||
                          std::abs(p_ptr[base + 3] - p_ptr[3]) > 1e-5f)) {
              throw std::invalid_argument(
                  "eval_model_dfun: CorticoThalamicMHSA structural dims "
                  "[n_heads, d_k, d_v, d_model] must be uniform across nodes");
            }
            const int ak = read_int_param(p_ptr[base + 8], "act_kind");
            if (ak < 0 || ak > 3) {
              throw std::invalid_argument(
                  "eval_model_dfun: CorticoThalamicMHSA act_kind must be in {0, 1, 2, 3}");
            }
            if ((p_ptr[base + 6] <= 0.0f) != tau_disc0 ||
                (p_ptr[base + 7] <= 0.0f) != tau_y_disc0) {
              throw std::invalid_argument(
                  "eval_model_dfun: CorticoThalamicMHSA discrete/continuous sign "
                  "of tau and tau_y must be uniform across nodes");
            }
          }
          const size_t hv_k = tvb::checked_mul_size(
              static_cast<size_t>(H),
              tvb::checked_mul_size(static_cast<size_t>(d_v),
                                    static_cast<size_t>(d_k),
                                    "eval_model_dfun: CT-MHSA d_v*d_k"),
              "eval_model_dfun: CT-MHSA H*d_v*d_k");
          const size_t d_sz = static_cast<size_t>(D);
          const size_t h_plus_2 = static_cast<size_t>(H) + size_t{2};
          if (d_sz > std::numeric_limits<size_t>::max() - h_plus_2 ||
              hv_k > std::numeric_limits<size_t>::max() - (d_sz + h_plus_2)) {
            throw std::overflow_error("eval_model_dfun: CT-MHSA n_svar overflow");
          }
          expected_svar = d_sz + hv_k + h_plus_2;
          expected_cvar = d_sz;
          if (expected_svar >
              static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error(
                "eval_model_dfun: CorticoThalamicMHSA n_svar exceeds INT_MAX");
          }
        }

        if (n_svar_s != expected_svar) {
          throw std::invalid_argument(
              "eval_model_dfun: x must have shape (n_svar, n_node, n_modes>=1)");
        }
        if (c.ndim() != 3 || c.shape(0) != expected_cvar ||
            c.shape(1) != n_node_s || c.shape(2) != n_modes_s) {
          throw std::invalid_argument(
              "eval_model_dfun: c must have shape (n_cvar, n_node, n_modes)");
        }

        if (is_ct_mhsa) {
          if (!derived.has_value() || derived->ndim() != 1 ||
              derived->size() < 1) {
            throw std::invalid_argument(
                "eval_model_dfun: CorticoThalamicMHSA requires explicit 1D "
                "derived array");
          }
          const float flag = derived->data()[0];
          if (!std::isfinite(flag) ||
              (std::abs(flag - 0.0f) > 1e-5f &&
               std::abs(flag - 1.0f) > 1e-5f)) {
            throw std::invalid_argument(
                "eval_model_dfun: CorticoThalamicMHSA derived[0] per_region "
                "flag must be 0.0 or 1.0");
          }
          const float *p_ptr = params.data();
          const size_t H = static_cast<size_t>(std::llround(p_ptr[0]));
          const size_t dk = static_cast<size_t>(std::llround(p_ptr[1]));
          const size_t dv = static_cast<size_t>(std::llround(p_ptr[2]));
          const size_t D = static_cast<size_t>(std::llround(p_ptr[3]));
          const size_t N_w = (flag >= 0.5f) ? n_node_s : size_t{1};
          const size_t proj_per_head = tvb::checked_mul_size(
              size_t{2} * D, dk + dv, "eval_model_dfun: CT-MHSA proj_per_head");
          const size_t w_part = tvb::checked_mul_size(
              tvb::checked_mul_size(N_w, H, "eval_model_dfun: CT-MHSA N_w*H"),
              proj_per_head, "eval_model_dfun: CT-MHSA weight size");
          const size_t a_part = tvb::checked_mul_size(
              H, tvb::checked_mul_size(dk, dk, "eval_model_dfun: CT-MHSA d_k^2"),
              "eval_model_dfun: CT-MHSA A size");
          const size_t vec_part = size_t{4} * D;
          if (w_part > std::numeric_limits<size_t>::max() - a_part ||
              w_part + a_part >
                  std::numeric_limits<size_t>::max() - (vec_part + size_t{1})) {
            throw std::overflow_error(
                "eval_model_dfun: CT-MHSA derived size overflow");
          }
          expected_derived = size_t{1} + w_part + a_part + vec_part;
        } else if (is_rs_fhn || is_rs_hr) {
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
              isa, model_id, n_node, n_modes, mi->n_parm,
              static_cast<int>(expected_svar),
              static_cast<int>(expected_cvar), x.data(), c.data(),
              params.data(), derived_ptr, lc_ptr, n_lc, dx);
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
             nb::object custom_kernel) {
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
          nb::arg("min_horizon") = 0, nb::arg("custom_kernel") = nb::none())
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
             SpaceKind csr_col_space, SpaceKind broadcast_space) {
            ProjectionSpec tmp;
            tmp.name = std::move(name);
            tmp.src_subnet = src_subnet;
            tmp.tgt_subnet = tgt_subnet;
            tmp.weights = to_float_vec(weights);
            tmp.indices = to_i32_vec(indices);
            tmp.indptr = to_i32_vec(indptr);
            tmp.idelays = to_i32_vec(idelays);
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
          nb::arg("broadcast_space") = SpaceKind::Node)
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
          });

  nb::class_<CompiledProjection>(m, "CompiledProjection")
      .def_ro("src_subnet", &CompiledProjection::src_subnet)
      .def_ro("tgt_subnet", &CompiledProjection::tgt_subnet)
      .def_ro("is_intra", &CompiledProjection::is_intra)
      .def_ro("n_csr_rows", &CompiledProjection::n_csr_rows)
      .def_ro("indptr", &CompiledProjection::indptr)
      .def_ro("indices", &CompiledProjection::indices)
      .def_ro("idelays", &CompiledProjection::idelays)
      .def_ro("weights", &CompiledProjection::weights)
      .def_ro("coupling_kind", &CompiledProjection::coupling_kind)
      .def_ro("scale", &CompiledProjection::scale)
      .def_ro("is_contiguous_identity_channels",
              &CompiledProjection::is_contiguous_identity_channels);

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
          "get_svar_slice",
          [](const IrRunner &self, int si, int sv_begin, int sv_end) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::get_svar_slice: subnet index out of range");
            }
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (sv_begin < 0 || sv_begin > sv_end || sv_end > sn.n_svar) {
              throw std::out_of_range(
                  "IrRunner::get_svar_slice: svar range out of range");
            }
            const size_t n_sv = static_cast<size_t>(sv_end - sv_begin);
            auto arr = make_owned_array<float>(
                {n_sv, static_cast<size_t>(sn.n_nodes),
                 static_cast<size_t>(sn.n_modes)});
            self.copy_svar_slice(si, sv_begin, sv_end,
                                 n_sv > 0u ? arr.data() : nullptr,
                                 n_sv * static_cast<size_t>(sn.n_nodes) *
                                     static_cast<size_t>(sn.n_modes));
            return arr;
          },
          nb::arg("si"), nb::arg("sv_begin"), nb::arg("sv_end"))
      .def(
          "set_coupling_drive",
          [](IrRunner &self, int si, nb::handle drive) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_coupling_drive: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(drive, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() != 3 ||
                shape[0] != static_cast<size_t>(sn.n_cvar) ||
                shape[1] != static_cast<size_t>(sn.n_nodes) ||
                shape[2] != static_cast<size_t>(sn.n_modes)) {
              throw std::invalid_argument(
                  "IrRunner::set_coupling_drive: 3D shape must be (n_cvar, n_nodes, n_modes)");
            }
            self.set_coupling_drive(si, buf.empty() ? nullptr : buf.data(),
                                    buf.size());
          },
          nb::arg("si"), nb::arg("drive"))
      .def("clear_coupling_drive", &IrRunner::clear_coupling_drive,
           nb::arg("si"))
      .def(
          "set_node_mask",
          [](IrRunner &self, int si, nb::handle mask) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_node_mask: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(mask, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() != 1 ||
                shape[0] != static_cast<size_t>(sn.n_nodes)) {
              throw std::invalid_argument(
                  "IrRunner::set_node_mask: 1D shape must be (n_nodes,)");
            }
            self.set_node_mask(si, buf.empty() ? nullptr : buf.data(),
                               buf.size());
          },
          nb::arg("si"), nb::arg("mask"))
      .def("clear_node_mask", &IrRunner::clear_node_mask, nb::arg("si"))
      .def(
          "update_derived_data",
          [](IrRunner &self, int si, nb::handle data) {
            std::vector<float> buf = to_float_vec(data);
            self.update_derived_data(si, buf.empty() ? nullptr : buf.data(),
                                     buf.size());
          },
          nb::arg("si"), nb::arg("data"))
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
            if (shape.size() == 3) {
              if (shape[0] != static_cast<size_t>(sn.n_svar) ||
                  shape[1] != static_cast<size_t>(sn.n_nodes) ||
                  shape[2] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "set_initial_state: 3D x0 shape must be (n_svar, n_nodes, n_modes)");
              }
            } else if (shape.size() != 1) {
              throw std::invalid_argument(
                  "set_initial_state: expected 1D or 3D (n_svar, n_nodes, n_modes) x0");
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
            if (cur_shape.size() == 3) {
              if (cur_shape[0] != static_cast<size_t>(sn.n_svar) ||
                  cur_shape[1] != static_cast<size_t>(sn.n_nodes) ||
                  cur_shape[2] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "set_initial_history: current_state 3D shape mismatch");
              }
            } else if (cur_shape.size() != 1) {
              throw std::invalid_argument(
                  "set_initial_history: current_state must be 1D or 3D");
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
            if (cur_shape.size() == 3) {
              if (cur_shape[0] != static_cast<size_t>(sn.n_svar) ||
                  cur_shape[1] != static_cast<size_t>(sn.n_nodes) ||
                  cur_shape[2] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "IrRunner::set_live_state: 3D state shape mismatch");
              }
            } else if (cur_shape.size() != 1) {
              throw std::invalid_argument(
                  "IrRunner::set_live_state: state must be 1D or 3D");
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
            if (shape.size() == 4) {
              if (shape[0] != static_cast<size_t>(cm.istep) ||
                  shape[1] != static_cast<size_t>(cm.n_voi) ||
                  shape[2] != static_cast<size_t>(cm.n_space) ||
                  shape[3] != static_cast<size_t>(cm.n_out_modes)) {
                throw std::invalid_argument(
                    "set_monitor_classic_stock: 4D stock shape mismatch");
              }
            } else if (shape.size() != 1) {
              throw std::invalid_argument(
                  "set_monitor_classic_stock: stock must be 1D or 4D");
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
      .value("DerivedData", OverrideTarget::DerivedData);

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

  nb::class_<tvb::FeatureParams>(m, "FeatureParams")
      .def(
          "__init__",
          [](tvb::FeatureParams *self, double fs, int bins, int order,
             bool has_band, double lo, double hi) {
            tvb::FeatureParams tmp;
            tmp.fs = fs;
            tmp.bins = bins;
            tmp.order = order;
            tmp.has_band = has_band;
            tmp.lo = lo;
            tmp.hi = hi;
            new (self) tvb::FeatureParams(tmp);
          },
          nb::arg("fs") = 1.0, nb::arg("bins") = 20, nb::arg("order") = 4,
          nb::arg("has_band") = false, nb::arg("lo") = 0.0, nb::arg("hi") = 0.0)
      .def_rw("fs", &tvb::FeatureParams::fs)
      .def_rw("bins", &tvb::FeatureParams::bins)
      .def_rw("order", &tvb::FeatureParams::order)
      .def_rw("has_band", &tvb::FeatureParams::has_band)
      .def_rw("lo", &tvb::FeatureParams::lo)
      .def_rw("hi", &tvb::FeatureParams::hi);

  nb::class_<SweepConfig>(m, "SweepConfig")
      .def(
          "__init__",
          [](SweepConfig *self, int n_sweep, int width, int n_threads,
             int n_steps, bool retain_traces, bool shared_noise, nb::object seed,
             nb::object feature_names, nb::object feature_params,
             int feature_monitor_idx, nb::object overrides,
             nb::object initial_states, size_t worker_scratch_budget_bytes,
             nb::object feature_monitor_indices, nb::object row_seeds,
             nb::object has_seed) {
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
          nb::arg("row_seeds") = nb::none(), nb::arg("has_seed") = nb::none())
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
              &SweepConfig::worker_scratch_budget_bytes);

  auto features_vec_to_py_dict =
      [](const std::vector<SweepFeatureOutput> &fvec) -> nb::dict {
    nb::dict out;
    for (const SweepFeatureOutput &fo : fvec) {
      std::vector<size_t> shape;
      if (fo.is_psd_raw) {
        shape = {static_cast<size_t>(fo.n_sweep),
                 static_cast<size_t>(fo.n_voi),
                 static_cast<size_t>(fo.n_space),
                 static_cast<size_t>(fo.n_modes),
                 static_cast<size_t>(fo.n_freq)};
      } else if (fo.is_multi_component) {
        shape = {static_cast<size_t>(fo.n_sweep),
                 static_cast<size_t>(fo.n_components),
                 static_cast<size_t>(fo.n_voi),
                 static_cast<size_t>(fo.n_space),
                 static_cast<size_t>(fo.n_modes)};
      } else {
        shape = {static_cast<size_t>(fo.n_sweep),
                 static_cast<size_t>(fo.n_voi),
                 static_cast<size_t>(fo.n_space),
                 static_cast<size_t>(fo.n_modes)};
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
      .def(nb::init<std::shared_ptr<const CompiledNetwork>,
                    std::shared_ptr<const MonitorPlan>, SweepConfig>(),
           nb::arg("net"), nb::arg("plan") = nb::none(),
           nb::arg("config") = SweepConfig{})
      .def_prop_ro("config_hash", &SweepRunner::config_hash)
      .def_prop_ro("sweep_experiment_hash", &SweepRunner::sweep_experiment_hash)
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

  // -------------------------------------------------------------------------
  // Layer 3c: Persistent Batched SIMD Session Runner (IrBatchRunner)
  // -------------------------------------------------------------------------

  nb::class_<BatchConfig>(m, "BatchConfig")
      .def(nb::init<>())
      .def_rw("batch_size", &BatchConfig::batch_size)
      .def_rw("width", &BatchConfig::width)
      .def_rw("n_threads", &BatchConfig::n_threads)
      .def_rw("seed", &BatchConfig::seed)
      .def_rw("has_seed", &BatchConfig::has_seed)
      .def_rw("shared_noise", &BatchConfig::shared_noise);

  nb::class_<IrBatchRunner>(m, "IrBatchRunner")
      .def(nb::init<std::shared_ptr<const CompiledNetwork>,
                    std::shared_ptr<const MonitorPlan>, BatchConfig>(),
           nb::arg("net"), nb::arg("plan") = nb::none(),
           nb::arg("config") = BatchConfig{})
      .def_prop_ro("network", &IrBatchRunner::network)
      .def_prop_ro("monitor_plan", &IrBatchRunner::monitor_plan)
      .def_prop_ro("config", &IrBatchRunner::config)
      .def_prop_ro("batch_size", &IrBatchRunner::batch_size)
      .def_prop_ro("width", &IrBatchRunner::width)
      .def_prop_ro("t_abs", &IrBatchRunner::t_abs)
      .def_prop_ro("stim_step", &IrBatchRunner::stim_step)
      .def("has_terminal_error", &IrBatchRunner::has_terminal_error)
      .def("reset", &IrBatchRunner::reset)
      .def(
          "set_initial_states",
          [](IrBatchRunner &self, int si, nb::handle x0) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrBatchRunner::set_initial_states: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(x0, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 3) {
              if (shape[0] != static_cast<size_t>(sn.n_svar) ||
                  shape[1] != static_cast<size_t>(sn.n_nodes) ||
                  shape[2] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_initial_states: 3D shape must be (n_svar, n_nodes, n_modes)");
              }
            } else if (shape.size() == 4) {
              if (shape[0] != static_cast<size_t>(self.batch_size()) ||
                  shape[1] != static_cast<size_t>(sn.n_svar) ||
                  shape[2] != static_cast<size_t>(sn.n_nodes) ||
                  shape[3] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_initial_states: 4D shape must be (batch_size, n_svar, n_nodes, n_modes)");
              }
            } else {
              throw std::invalid_argument(
                  "IrBatchRunner::set_initial_states: expected 3D or 4D array");
            }
            self.set_initial_states(si, buf.empty() ? nullptr : buf.data(),
                                    buf.size());
          },
          nb::arg("si"), nb::arg("x0"))
      .def(
          "set_live_states",
          [](IrBatchRunner &self, int si, nb::handle x) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrBatchRunner::set_live_states: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(x, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 3) {
              if (shape[0] != static_cast<size_t>(sn.n_svar) ||
                  shape[1] != static_cast<size_t>(sn.n_nodes) ||
                  shape[2] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_live_states: 3D shape must be (n_svar, n_nodes, n_modes)");
              }
            } else if (shape.size() == 4) {
              if (shape[0] != static_cast<size_t>(self.batch_size()) ||
                  shape[1] != static_cast<size_t>(sn.n_svar) ||
                  shape[2] != static_cast<size_t>(sn.n_nodes) ||
                  shape[3] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_live_states: 4D shape must be (batch_size, n_svar, n_nodes, n_modes)");
              }
            } else {
              throw std::invalid_argument(
                  "IrBatchRunner::set_live_states: expected 3D or 4D array");
            }
            self.set_live_states(si, buf.empty() ? nullptr : buf.data(),
                                 buf.size());
          },
          nb::arg("si"), nb::arg("x"))
      .def(
          "set_coupling_drive",
          [](IrBatchRunner &self, int si, nb::handle drive) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrBatchRunner::set_coupling_drive: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(drive, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 3) {
              if (shape[0] != static_cast<size_t>(sn.n_cvar) ||
                  shape[1] != static_cast<size_t>(sn.n_nodes) ||
                  shape[2] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_coupling_drive: 3D shape must be (n_cvar, n_nodes, n_modes)");
              }
            } else if (shape.size() == 4) {
              if (shape[0] != static_cast<size_t>(self.batch_size()) ||
                  shape[1] != static_cast<size_t>(sn.n_cvar) ||
                  shape[2] != static_cast<size_t>(sn.n_nodes) ||
                  shape[3] != static_cast<size_t>(sn.n_modes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_coupling_drive: 4D shape must be (batch_size, n_cvar, n_nodes, n_modes)");
              }
            } else {
              throw std::invalid_argument(
                  "IrBatchRunner::set_coupling_drive: expected 3D or 4D array");
            }
            self.set_coupling_drive(si, buf.empty() ? nullptr : buf.data(),
                                    buf.size());
          },
          nb::arg("si"), nb::arg("drive"))
      .def("clear_coupling_drive", &IrBatchRunner::clear_coupling_drive,
           nb::arg("si"))
      .def(
          "set_projection_weights_batch",
          [](IrBatchRunner &self, int pi, nb::handle weights) {
            if (pi < 0 ||
                static_cast<size_t>(pi) >= self.network()->projections.size()) {
              throw std::out_of_range(
                  "IrBatchRunner::set_projection_weights_batch: proj index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(weights, &shape);
            const size_t nnz =
                self.network()->projections[static_cast<size_t>(pi)].weights.size();
            if (shape.size() != 2 ||
                shape[0] != static_cast<size_t>(self.batch_size()) ||
                shape[1] != nnz) {
              throw std::invalid_argument(
                  "IrBatchRunner::set_projection_weights_batch: 2D shape must be (batch_size, nnz)");
            }
            self.set_projection_weights_batch(
                pi, buf.empty() ? nullptr : buf.data(), buf.size());
          },
          nb::arg("pi"), nb::arg("weights"))
      .def("clear_projection_weights_batch",
           &IrBatchRunner::clear_projection_weights_batch, nb::arg("pi"))
      .def(
          "set_node_mask",
          [](IrBatchRunner &self, int si, nb::handle mask) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrBatchRunner::set_node_mask: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(mask, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 1) {
              if (shape[0] != static_cast<size_t>(sn.n_nodes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_node_mask: 1D shape must be (n_nodes,)");
              }
            } else if (shape.size() == 2) {
              if (shape[0] != static_cast<size_t>(self.batch_size()) ||
                  shape[1] != static_cast<size_t>(sn.n_nodes)) {
                throw std::invalid_argument(
                    "IrBatchRunner::set_node_mask: 2D shape must be (batch_size, n_nodes)");
              }
            } else {
              throw std::invalid_argument(
                  "IrBatchRunner::set_node_mask: expected 1D or 2D array");
            }
            self.set_node_mask(si, buf.empty() ? nullptr : buf.data(),
                               buf.size());
          },
          nb::arg("si"), nb::arg("mask"))
      .def("clear_node_mask", &IrBatchRunner::clear_node_mask, nb::arg("si"))
      .def(
          "update_derived_data",
          [](IrBatchRunner &self, int si, nb::handle data) {
            std::vector<float> buf = to_float_vec(data);
            self.update_derived_data(si, buf.empty() ? nullptr : buf.data(),
                                     buf.size());
          },
          nb::arg("si"), nb::arg("data"))
      .def(
          "advance",
          [](IrBatchRunner &self, int n_steps) {
            nb::gil_scoped_release nogil;
            return self.advance(n_steps);
          },
          nb::arg("n_steps"))
      .def("drain",
           [](IrBatchRunner &self) {
             std::vector<BatchMonitorOutput> outs = self.drain();
             nb::list res;
             for (const BatchMonitorOutput &bm : outs) {
               auto t_arr =
                   make_owned_array<double>({static_cast<size_t>(bm.n_emit)});
               if (!bm.times.empty()) {
                 std::memcpy(t_arr.data(), bm.times.data(),
                             bm.times.size() * sizeof(double));
               }
               auto d_arr = make_owned_array<float>(
                   {static_cast<size_t>(bm.n_batch),
                    static_cast<size_t>(bm.n_emit),
                    static_cast<size_t>(bm.n_voi),
                    static_cast<size_t>(bm.n_space),
                    static_cast<size_t>(bm.n_modes)});
               if (!bm.data.empty()) {
                 std::memcpy(d_arr.data(), bm.data.data(),
                             bm.data.size() * sizeof(float));
               }
               res.append(nb::make_tuple(t_arr, d_arr));
             }
             return res;
           })
      .def(
          "state",
          [](const IrBatchRunner &self, int si) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrBatchRunner::state: subnet index out of range");
            }
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            const size_t B = static_cast<size_t>(self.batch_size());
            auto arr = make_owned_array<float>(
                {B, static_cast<size_t>(sn.n_svar),
                 static_cast<size_t>(sn.n_nodes),
                 static_cast<size_t>(sn.n_modes)});
            const size_t total = B * static_cast<size_t>(sn.n_svar) *
                                 static_cast<size_t>(sn.n_nodes) *
                                 static_cast<size_t>(sn.n_modes);
            self.copy_states(si, total > 0u ? arr.data() : nullptr, total);
            return arr;
          },
          nb::arg("si"))
      .def(
          "get_svar_slice",
          [](const IrBatchRunner &self, int si, int sv_begin, int sv_end) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrBatchRunner::get_svar_slice: subnet index out of range");
            }
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (sv_begin < 0 || sv_begin > sv_end || sv_end > sn.n_svar) {
              throw std::out_of_range(
                  "IrBatchRunner::get_svar_slice: svar range out of range");
            }
            const size_t B = static_cast<size_t>(self.batch_size());
            const size_t n_sv = static_cast<size_t>(sv_end - sv_begin);
            auto arr = make_owned_array<float>(
                {B, n_sv, static_cast<size_t>(sn.n_nodes),
                 static_cast<size_t>(sn.n_modes)});
            const size_t total = B * n_sv * static_cast<size_t>(sn.n_nodes) *
                                 static_cast<size_t>(sn.n_modes);
            self.copy_svar_slice(si, sv_begin, sv_end,
                                 total > 0u ? arr.data() : nullptr, total);
            return arr;
          },
          nb::arg("si"), nb::arg("sv_begin"), nb::arg("sv_end"));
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

  nb::dict out;
  for (const auto &bo : res) {
    if (bo.name == "psd_raw") {
      auto freqs_arr = make_owned_array<double>({(size_t)bo.n_freq});
      if (!bo.freqs.empty())
        std::memcpy(freqs_arr.data(), bo.freqs.data(),
                    bo.freqs.size() * sizeof(double));
      auto psd_arr =
          make_owned_array<double>({(size_t)n_series, (size_t)bo.n_freq});
      if (!bo.data.empty())
        std::memcpy(psd_arr.data(), bo.data.data(),
                    bo.data.size() * sizeof(double));
      out[nb::str(bo.name.c_str())] = nb::make_tuple(freqs_arr, psd_arr);
    } else if (bo.name == "moments" || bo.name == "spectrum_stats" ||
               bo.name == "spectrum_moments") {
      auto arr = make_owned_array<double>(
          {(size_t)bo.n_components, (size_t)n_series});
      if (!bo.data.empty())
        std::memcpy(arr.data(), bo.data.data(),
                    bo.data.size() * sizeof(double));
      out[nb::str(bo.name.c_str())] = arr;
    } else {
      auto arr = make_owned_array<double>({(size_t)n_series});
      if (!bo.data.empty())
        std::memcpy(arr.data(), bo.data.data(),
                    bo.data.size() * sizeof(double));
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
        if (name == "moments") {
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
}
