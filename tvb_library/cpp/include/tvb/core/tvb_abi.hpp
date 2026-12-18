#pragma once
#ifndef TVB_ABI_HPP_INCLUDED
#define TVB_ABI_HPP_INCLUDED
/// @file tvb_abi.hpp
/// @brief Shared ABI definitions, floating-point contraction guard, and portable
///        ISA detection for the TVB C++ backend.
///
/// Strictly baseline-only header (never `#include` from `tvb_isa_sse42.cpp` or
/// `tvb_isa_avx2.cpp`, to prevent VEX/AVX2 COMDAT symbol leakage into baseline
/// callers). Pure C++17 header (no nanobind / Python dependencies).

#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

/// @addtogroup tvb_core
/// @{

#ifndef TVB_GEN_ENTRY_DEFINED
#define TVB_GEN_ENTRY_DEFINED
extern "C" {
/// @brief C ABI metadata descriptor for a build-time or dynamically generated model kernel.
struct tvb_gen_entry {
  /// Null-terminated model class name.
  const char *name;
  /// Assigned numeric model identifier (`>= 100` for generated models).
  int mid;
  /// Number of scalar model parameters.
  int n_parm;
  /// Number of coupling variables.
  int n_cvar;
  /// Number of state variables.
  int n_svar;
  /// Array of `n_parm` null-terminated parameter names.
  const char *const *parm_names;
  /// Canonical equation/parameter signature string.
  const char *signature;
};
}
#endif

#ifdef TVB_HAVE_BUILTIN_GEN
extern "C" {
/// @brief Evaluate a built-in generated model derivative across SIMD width `Wn`.
/// @param model_id Registered model identifier.
/// @param dx Output derivative buffer `(n_svar, n_node, n_modes, Wn)`.
/// @param x Input state buffer `(n_svar, n_node, n_modes, Wn)`.
/// @param node Node index to evaluate (or batch index depending on kernel).
/// @param mode Mode index to evaluate.
/// @param n_node Total number of nodes.
/// @param n_modes Total number of modes.
/// @param c Coupling input buffer.
/// @param p Parameter buffer.
/// @param n_parm Number of parameters per node.
/// @param Wn SIMD lane width (`1`, `4`, `8`, or `16`).
/// @return `0` on success, non-zero if `model_id` is unknown.
int tvb_builtin_dfun(int model_id, float *dx, const float *x, int node,
                     int mode, int n_node, int n_modes, const float *c,
                     const float *p, int n_parm, int Wn);
/// @brief Return the number of built-in generated models compiled into the binary.
int tvb_builtin_count(void);
/// @brief Return metadata entry at index @p idx (`0 <= idx < tvb_builtin_count()`).
const tvb_gen_entry *tvb_builtin_entry(int idx);
}
#endif

namespace tvb {

/// @brief Target instruction set architecture selected for TVB C++ kernels (`Sse2`, `Sse42`, `Avx2`, `Neon`, `Wasm128`, `Generic`).
enum class IsaKind { Sse2, Sse42, Avx2, Neon, Wasm128, Generic };

/// @brief Probe whether the host x86-64 CPU supports SSE4.2.
/// @return `true` on x86-64 CPUs advertising SSE4.2; `false` otherwise.
inline bool hardware_supports_sse42() {
#if defined(__x86_64__) || defined(_M_X64)
  static const bool supported = []() -> bool {
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, 1, 0);
    return (info[2] & (1 << 20)) != 0;  // ECX bit 20: SSE4.2
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("sse4.2") != 0;
#endif
  }();
  return supported;
#else
  return false;
#endif
}

/// @brief Probe whether the host x86-64 CPU and OS support AVX2, FMA, BMI1, and BMI2.
/// @return `true` when AVX2/FMA/BMI1/BMI2 and OS XSAVE YMM state are available.
inline bool hardware_supports_avx2() {
#if defined(__x86_64__) || defined(_M_X64)
  static const bool supported = []() -> bool {
#if defined(_MSC_VER)
    int info0[4] = {0, 0, 0, 0};
    __cpuidex(info0, 0, 0);
    if (info0[0] < 7) return false;

    int info1[4] = {0, 0, 0, 0};
    __cpuidex(info1, 1, 0);
    // MSVC /arch:AVX2 can emit FMA3 (via UCRT math) as well as BMI1/BMI2.
    const bool has_fma = (info1[2] & (1 << 12)) != 0;      // ECX bit 12: FMA
    const bool has_osxsave = (info1[2] & (1 << 27)) != 0;  // ECX bit 27: OSXSAVE
    const bool has_avx = (info1[2] & (1 << 28)) != 0;      // ECX bit 28: AVX
    if (!has_osxsave || !has_avx || !has_fma) return false;

    // Verify OS saves/restores both XMM (bit 1) and YMM (bit 2) register state.
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;

    int info7[4] = {0, 0, 0, 0};
    __cpuidex(info7, 7, 0);
    const bool has_bmi1 = (info7[1] & (1 << 3)) != 0;  // EBX bit 3: BMI1
    const bool has_avx2 = (info7[1] & (1 << 5)) != 0;  // EBX bit 5: AVX2
    const bool has_bmi2 = (info7[1] & (1 << 8)) != 0;  // EBX bit 8: BMI2
    return has_avx2 && has_bmi1 && has_bmi2;
#else
    __builtin_cpu_init();
    return (__builtin_cpu_supports("avx2") != 0) &&
           (__builtin_cpu_supports("fma") != 0) &&
           (__builtin_cpu_supports("bmi") != 0) &&
           (__builtin_cpu_supports("bmi2") != 0);
#endif
  }();
  return supported;
#else
  return false;
#endif
}

namespace detail {

inline std::string get_force_isa_env() {
#if defined(_MSC_VER)
  char *buf = nullptr;
  size_t len = 0;
  if (_dupenv_s(&buf, &len, "TVB_CPP_FORCE_ISA") != 0 || buf == nullptr) {
    return {};
  }
  std::string val(buf);
  std::free(buf);
  return val;
#else
  const char *val = std::getenv("TVB_CPP_FORCE_ISA");
  return val ? std::string(val) : std::string{};
#endif
}

}  // namespace detail

/// @brief Return the highest hardware-supported @ref IsaKind without env overrides.
inline IsaKind hardware_isa() noexcept {
  static const IsaKind hw = []() noexcept -> IsaKind {
#if defined(__EMSCRIPTEN__)
    return IsaKind::Wasm128;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return IsaKind::Neon;
#elif defined(__x86_64__) || defined(_M_X64)
    if (hardware_supports_avx2()) return IsaKind::Avx2;
    if (hardware_supports_sse42()) return IsaKind::Sse42;
    return IsaKind::Sse2;
#else
    return IsaKind::Generic;
#endif
  }();
  return hw;
}

/// @brief Resolve the active @ref IsaKind, honoring `TVB_CPP_FORCE_ISA` on x86-64.
/// @return Selected @ref IsaKind.
/// @throws std::runtime_error If `TVB_CPP_FORCE_ISA` is unrecognized or unsupported on this CPU.
inline IsaKind detect_isa() {
#if defined(__x86_64__) || defined(_M_X64)
  const std::string forced = detail::get_force_isa_env();
  if (!forced.empty()) {
    if (forced == "avx2") {
      if (!hardware_supports_avx2()) {
        throw std::runtime_error(
            "TVB_CPP_FORCE_ISA=avx2 requested, but host CPU/OS does not "
            "support AVX2");
      }
      return IsaKind::Avx2;
    }
    if (forced == "sse42") {
      if (!hardware_supports_sse42()) {
        throw std::runtime_error(
            "TVB_CPP_FORCE_ISA=sse42 requested, but host CPU/OS does not "
            "support SSE4.2");
      }
      return IsaKind::Sse42;
    }
    throw std::runtime_error(
        "Unknown or unsupported TVB_CPP_FORCE_ISA value '" + forced +
        "' (expected 'sse42' or 'avx2')");
  }
  return hardware_isa();
#else
  return hardware_isa();
#endif
}

/// @brief Return the lowercase canonical name of the active ISA (e.g., `"avx2"`, `"neon"`).
/// @throws std::runtime_error If `detect_isa()` fails on an invalid override.
inline const char *active_isa_name() {
  switch (detect_isa()) {
    case IsaKind::Avx2:    return "avx2";
    case IsaKind::Sse42:   return "sse42";
    case IsaKind::Sse2:    return "sse2";
    case IsaKind::Neon:    return "neon";
    case IsaKind::Wasm128: return "wasm128";
    case IsaKind::Generic: return "generic";
  }
  return "generic";
}

/// @brief Non-throwing capability check for C++ executor support.
///
/// Returns `false` when compiled as a multi-ISA x86_64 binary
/// (`TVB_MULTI_ISA_X86`) and the active ISA resolves to baseline SSE2
/// (or an invalid/unsupported `TVB_CPP_FORCE_ISA` override).
/// @return `true` if a supported SIMD/scalar executor is active.
inline bool cpp_executor_supported() noexcept {
#ifdef TVB_MULTI_ISA_X86
  try {
    const IsaKind isa = detect_isa();
    return isa == IsaKind::Avx2 || isa == IsaKind::Sse42;
  } catch (...) {
    return false;
  }
#else
  return true;
#endif
}

}  // namespace tvb
/// @}

#endif  // TVB_ABI_HPP_INCLUDED
