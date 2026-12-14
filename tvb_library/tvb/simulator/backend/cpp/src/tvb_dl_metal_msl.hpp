#pragma once
// Precompiled Apple Metal 2.3 MSL lookup interface for TVB GPU DL tape kernels.
// All MSL kernels live in the shared dense pipeline ID space 0..19.
// Large MSL shader literals reside in tvb_dl_metal_msl.cpp (compiled only
// on Apple non-Emscripten targets).

#include <cstdint>

namespace tvb::dl_metal {

inline constexpr uint32_t kNumDlPipelines = 20u;

struct MslShaderSpan {
  const char *src = nullptr;
  const char *entry = nullptr;
};

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
inline MslShaderSpan lookup_dl_pid_msl(uint32_t) { return {}; }
inline bool has_all_dl_msl() { return false; }
#else
MslShaderSpan lookup_dl_pid_msl(uint32_t pid);
bool has_all_dl_msl();
#endif

}  // namespace tvb::dl_metal
