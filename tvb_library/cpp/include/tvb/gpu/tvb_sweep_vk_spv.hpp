#pragma once
/// @file tvb_sweep_vk_spv.hpp
/// @brief Precompiled Vulkan 1.1 SPIR-V lookup interface for TVB GPU parameter sweeps.
///
/// All SPIR-V modules target `ds64` (zero `OpCapability Float64`) in a dense
/// pipeline ID space `0..51`. Payloads are loaded lazily from
/// `tvb_gpu_shaders.bin` via @ref tvb::gpu::ShaderArchive.

#include <cstddef>
#include <cstdint>

namespace tvb::sweep_vk {

/// Number of core (non-model) sweep shaders (`0..17` + `49..51`).
inline constexpr uint32_t kNumCoreSweepShaders = 21u;  // 0..17 + 49..51
/// Total number of sweep compute pipelines (`0..51`).
inline constexpr uint32_t kNumSweepPipelines = 52u;

/// @brief Dense pipeline identifiers for core sweep, monitor, and feature Vulkan shaders.
enum class SweepShaderId : int32_t {
  RingInitAndPush = 0,
  RoiPool = 1,
  ProjCsrGeneral = 2,
  ProjPresigDyn = 3,
  LocalCoupling = 4,
  StimApply = 5,
  NoiseGen = 6,
  IntegrateStage = 7,
  MonPoint = 8,
  MonWindowAvg = 9,
  MonHrfBold = 10,
  MonBw = 11,
  MonProj = 12,
  FeatOnlineUpdate = 13,
  FeatOnlineFinalize = 14,
  FeatOrderStats = 15,
  FeatWelchPsd = 16,
  FeatSpectralReduce = 17,
  FeatFcCorr = 49,
  FeatFcdSliding = 50,
  FeatFcdReduce = 51,
};

/// @brief Map a core @ref SweepShaderId to its pipeline index (`-1` if out of range).
inline constexpr int32_t sweep_core_to_pid(SweepShaderId id) {
  const int32_t raw = static_cast<int32_t>(id);
  return ((raw >= 0 && raw < 18) ||
          (raw >= 49 && raw < static_cast<int32_t>(kNumSweepPipelines)))
             ? raw
             : -1;
}

/// @brief Map a built-in @p model_id to its sweep `dfun` pipeline index (`-1` if unmapped).
inline constexpr int32_t sweep_model_id_to_pid(int model_id) {
  switch (model_id) {
    case 0:
      return 18;
    case 10:
      return 19;
    case 11:
      return 20;
    case 12:
      return 21;
    default:
      if (model_id >= 100 && model_id <= 126) {
        return (model_id - 100) + 22;
      }
      return -1;
  }
}

/// @brief Non-owning view over 32-bit SPIR-V words.
struct SpvSpan {
  const uint32_t *words = nullptr;
  size_t word_count = 0u;
};

#if defined(__EMSCRIPTEN__)
/// @brief Look up sweep SPIR-V module for pipeline @p pid (stub under Emscripten).
inline SpvSpan lookup_sweep_pid_spv(uint32_t) { return {}; }
/// @brief Return `true` if a sweep SPIR-V shader exists for @p model_id.
inline bool has_model_shader_spv(int) { return false; }
/// @brief Return `true` if all core sweep SPIR-V shaders are available.
inline bool has_core_sweep_spv() { return false; }
#else
/// @brief Look up sweep SPIR-V module for pipeline @p pid (`0..51`).
SpvSpan lookup_sweep_pid_spv(uint32_t pid);
/// @brief Return `true` if a sweep SPIR-V shader exists for @p model_id.
bool has_model_shader_spv(int model_id);
/// @brief Return `true` if all core sweep SPIR-V shaders are available.
bool has_core_sweep_spv();
#endif

}  // namespace tvb::sweep_vk
