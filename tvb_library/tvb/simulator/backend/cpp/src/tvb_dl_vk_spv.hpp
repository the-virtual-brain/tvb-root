#pragma once
// Precompiled Vulkan 1.1 SPIR-V lookup interface for TVB GPU DL tape kernels.
// All SPIR-V modules target single-precision compute (zero OpCapability Float64)
// in a dense pipeline ID space 0..19. Large SPIR-V word arrays reside in
// tvb_dl_vk_spv.cpp (compiled with LTO disabled).

#include <cstddef>
#include <cstdint>

namespace tvb::dl_vk {

inline constexpr uint32_t kNumDlPipelines = 20u;

enum class DlShaderId : int32_t {
  ElemUnaryFwdBwd = 0,
  ElemBinaryFwdBwd = 1,
  LayerNormFwd = 2,
  LayerNormBwd = 3,
  SoftmaxCausalFwdBwd = 4,
  MatmulTiled = 5,
  RopeFwdBwd = 6,
  EmbeddingGatherScatterAdd = 7,
  CrossEntropyFwdBwd = 8,
  ReduceSumAxis = 9,
  Transpose2d = 10,
  AdamwStep = 11,
  Conv2d3x3FwdBwd = 12,
  Maxpool2d2x2FwdBwd = 13,
  FoveaPolarGatherScatter = 14,
  ConnKlFwdBwd = 15,
  HazardNllFwdBwd = 16,
  ExpectedRtFwdBwd = 17,
  RlLikFwdBwd = 18,
  BoldBalloonStepFwdBwd = 19,
};

struct SpvSpan {
  const uint32_t *words = nullptr;
  size_t word_count = 0u;
};

#if defined(__EMSCRIPTEN__)
inline SpvSpan lookup_dl_pid_spv(uint32_t) { return {}; }
inline bool has_all_dl_spv() { return false; }
#else
SpvSpan lookup_dl_pid_spv(uint32_t pid);
bool has_all_dl_spv();
#endif

}  // namespace tvb::dl_vk
