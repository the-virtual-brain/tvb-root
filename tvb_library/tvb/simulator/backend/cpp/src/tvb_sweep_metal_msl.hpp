#pragma once
// Precompiled Apple Metal 2.3 MSL lookup interface for TVB GPU parameter sweeps.
// All MSL kernels target ds64 in the shared dense pipeline ID space 0..51.
// Large MSL shader literals reside in tvb_sweep_metal_msl.cpp (compiled only
// on Apple non-Emscripten targets).

#include <cstdint>

namespace tvb::sweep_metal {

inline constexpr uint32_t kNumCoreSweepShaders = 21u;  // 0..17 + 49..51
inline constexpr uint32_t kNumSweepPipelines = 52u;

struct MslShaderSpan {
  const char *src = nullptr;
  const char *entry = nullptr;
};

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
inline MslShaderSpan lookup_sweep_pid_msl(uint32_t) { return {}; }
inline bool has_core_sweep_msl() { return false; }
inline bool has_model_shader_msl(int) { return false; }
#else
MslShaderSpan lookup_sweep_pid_msl(uint32_t pid);
bool has_core_sweep_msl();
bool has_model_shader_msl(int model_id);
#endif

}  // namespace tvb::sweep_metal
