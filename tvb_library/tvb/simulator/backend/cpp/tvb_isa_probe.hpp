#pragma once
// Baseline-only multi-ISA linkage and dispatch probe for TVB C++ backend.
//
// Proves `-fno-lto -mno-fma` multi-ISA TU linkage on x86_64 (SSE4.2 / AVX2)
// with bit-identical float32 results and safe CPUID dispatch. Never #include
// this header from tvb_isa_sse42.cpp or tvb_isa_avx2.cpp.

#include <cstddef>
#include <stdexcept>

#include "tvb_abi.hpp"

#ifdef TVB_MULTI_ISA_X86
extern "C" {
float tvb_isa_dot_probe_sse42(const float *a, const float *b, size_t n);
float tvb_isa_dot_probe_avx2(const float *a, const float *b, size_t n);
}
#endif

namespace tvb {

inline float isa_dot_probe_baseline(const float *a, const float *b, size_t n) {
  float acc = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float prod = a[i] * b[i];
    acc += prod;
  }
  return acc;
}

inline float isa_dot_probe_baseline(const float *a, const float *b, int n) {
  return isa_dot_probe_baseline(a, b, n > 0 ? static_cast<size_t>(n) : 0u);
}

#ifdef TVB_MULTI_ISA_X86
inline float isa_dot_probe_sse42(const float *a, const float *b, int n) {
  return ::tvb_isa_dot_probe_sse42(a, b, n > 0 ? static_cast<size_t>(n) : 0u);
}

inline float isa_dot_probe_avx2(const float *a, const float *b, int n) {
  return ::tvb_isa_dot_probe_avx2(a, b, n > 0 ? static_cast<size_t>(n) : 0u);
}

inline float isa_dot_probe(const float *a, const float *b, size_t n) {
  switch (detect_isa()) {
    case IsaKind::Avx2:
      return ::tvb_isa_dot_probe_avx2(a, b, n);
    case IsaKind::Sse42:
      return ::tvb_isa_dot_probe_sse42(a, b, n);
    default:
      throw std::runtime_error(
          "TVB C++ multi-ISA x86_64 build requires at least SSE4.2 CPU "
          "support");
  }
}

inline float isa_dot_probe_dispatch(const float *a, const float *b, int n) {
  return isa_dot_probe(a, b, n > 0 ? static_cast<size_t>(n) : 0u);
}
#else
inline float isa_dot_probe(const float *a, const float *b, size_t n) {
  return isa_dot_probe_baseline(a, b, n);
}

inline float isa_dot_probe_dispatch(const float *a, const float *b, int n) {
  return isa_dot_probe_baseline(a, b, n);
}
#endif

}  // namespace tvb
