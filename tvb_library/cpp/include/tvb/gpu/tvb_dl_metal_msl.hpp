#pragma once
/// @file tvb_dl_metal_msl.hpp
/// @brief Precompiled Apple Metal 2.3 MSL lookup interface for TVB GPU DL tape kernels.
///
/// All MSL kernels live in the shared dense pipeline ID space `0..19`.
/// Payloads are loaded lazily from `tvb_gpu_shaders.bin` via
/// @ref tvb::gpu::ShaderArchive (implemented in `src/shader_archive.cpp`).

#include <cstdint>

namespace tvb::dl_metal {

/// Total number of DL tape compute pipelines (`0..19`).
inline constexpr uint32_t kNumDlPipelines = 20u;

/// @brief Non-owning view over a Metal MSL shader source and entry point name.
struct MslShaderSpan {
  const char *src = nullptr;
  const char *entry = nullptr;
};

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
/// @brief Look up DL tape Metal MSL shader for pipeline @p pid (stub on non-Apple/WASM).
inline MslShaderSpan lookup_dl_pid_msl(uint32_t) { return {}; }
/// @brief Return `true` if all 20 DL Metal MSL shaders are available.
inline bool has_all_dl_msl() { return false; }
#else
/// @brief Look up DL tape Metal MSL shader for pipeline @p pid (`0..19`).
MslShaderSpan lookup_dl_pid_msl(uint32_t pid);
/// @brief Return `true` if all 20 DL Metal MSL shaders are available in the archive.
bool has_all_dl_msl();
#endif

}  // namespace tvb::dl_metal
