#pragma once
// Precompiled Vulkan 1.1 SPIR-V lookup interface for TVB GPU parameter sweeps.
// Large SPIR-V word arrays reside in tvb_sweep_vk_spv.cpp (compiled with LTO
// disabled so host compilation stays fast and memory-light).

#include <cstddef>
#include <cstdint>

namespace tvb::sweep_vk {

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
};

struct SpvSpan {
  const uint32_t *words = nullptr;
  size_t word_count = 0u;
};

#if defined(__EMSCRIPTEN__)
inline SpvSpan lookup_sweep_shader_spv(SweepShaderId, bool) { return {}; }
inline SpvSpan lookup_model_shader_spv(int, bool) { return {}; }
inline bool has_model_shader_spv(int) { return false; }
inline bool has_core_sweep_spv() { return false; }
#else
SpvSpan lookup_sweep_shader_spv(SweepShaderId id, bool native_fp64);
SpvSpan lookup_model_shader_spv(int model_id, bool native_fp64);
bool has_model_shader_spv(int model_id);
bool has_core_sweep_spv();
#endif

}  // namespace tvb::sweep_vk
