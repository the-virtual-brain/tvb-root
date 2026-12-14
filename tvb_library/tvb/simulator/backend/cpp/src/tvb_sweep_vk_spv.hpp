#pragma once
// Precompiled Vulkan 1.1 SPIR-V lookup interface for TVB GPU parameter sweeps.
// All SPIR-V modules target ds64 (zero OpCapability Float64) in a dense
// pipeline ID space 0..51. Large SPIR-V word arrays reside in
// tvb_sweep_vk_spv.cpp (compiled with LTO disabled).

#include <cstddef>
#include <cstdint>

namespace tvb::sweep_vk {

inline constexpr uint32_t kNumCoreSweepShaders = 21u;  // 0..17 + 49..51
inline constexpr uint32_t kNumSweepPipelines = 52u;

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

inline constexpr int32_t sweep_core_to_pid(SweepShaderId id) {
  const int32_t raw = static_cast<int32_t>(id);
  return ((raw >= 0 && raw < 18) ||
          (raw >= 49 && raw < static_cast<int32_t>(kNumSweepPipelines)))
             ? raw
             : -1;
}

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

struct SpvSpan {
  const uint32_t *words = nullptr;
  size_t word_count = 0u;
};

#if defined(__EMSCRIPTEN__)
inline SpvSpan lookup_sweep_pid_spv(uint32_t) { return {}; }
inline bool has_model_shader_spv(int) { return false; }
inline bool has_core_sweep_spv() { return false; }
#else
SpvSpan lookup_sweep_pid_spv(uint32_t pid);
bool has_model_shader_spv(int model_id);
bool has_core_sweep_spv();
#endif

}  // namespace tvb::sweep_vk
