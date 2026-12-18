#pragma once
/// @file tvb_sweep_metal_msl.hpp
/// @brief Precompiled Apple Metal 2.3 MSL lookup interface for TVB GPU parameter sweeps.
///
/// All MSL kernels target `ds64` emulated float64 in the shared dense pipeline
/// ID space `0..51`. Payloads are loaded lazily from `tvb_gpu_shaders.bin` via
/// @ref tvb::gpu::ShaderArchive.

#include <cstdint>

namespace tvb::sweep_metal {

/// Number of core (non-model) sweep shaders (`0..17` + `49..51`).
inline constexpr uint32_t kNumCoreSweepShaders = 21u;  // 0..17 + 49..51
/// Total number of sweep compute pipelines (`0..51`).
inline constexpr uint32_t kNumSweepPipelines = 52u;

/// @brief Non-owning view over a Metal MSL shader source and entry point name.
struct MslShaderSpan {
  const char *src = nullptr;
  const char *entry = nullptr;
};

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
/// @brief Look up sweep Metal MSL shader for pipeline @p pid (stub on non-Apple/WASM).
inline MslShaderSpan lookup_sweep_pid_msl(uint32_t) { return {}; }
/// @brief Return `true` if all core sweep Metal MSL shaders are available.
inline bool has_core_sweep_msl() { return false; }
/// @brief Return `true` if a sweep Metal MSL shader exists for @p model_id.
inline bool has_model_shader_msl(int) { return false; }
#else
/// @brief Look up sweep Metal MSL shader for pipeline @p pid (`0..51`).
MslShaderSpan lookup_sweep_pid_msl(uint32_t pid);
/// @brief Return `true` if all core sweep Metal MSL shaders are available.
bool has_core_sweep_msl();
/// @brief Return `true` if a sweep Metal MSL shader exists for @p model_id.
bool has_model_shader_msl(int model_id);
#endif

}  // namespace tvb::sweep_metal
