#ifndef TVB_SWEEP_METAL_BASE_HPP
#define TVB_SWEEP_METAL_BASE_HPP 1
// Native Apple Metal GPU compute sweep backend interface.
// Uses universal ds64 MSL 2.3 kernels (tvb_sweep_metal_msl.hpp) on the shared
// 7-binding arena ABI (plus dummy _mslBufferSizes at buffer(7)).
// On non-Apple or Emscripten builds, exports non-throwing discovery stubs.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "tvb_compiled_network.hpp"
#include "tvb_dl_metal_msl.hpp"
#include "tvb_gpu_sweep_plan.hpp"
#include "tvb_sweep_metal_msl.hpp"

namespace tvb::ir::metal {

struct MetalDeviceInfo {
  int ordinal = 0;
  std::string name;
  uint64_t max_buffer_length = 0u;
  uint64_t recommended_max_working_set_size = 0u;
  bool has_unified_memory = false;
  bool is_software_rasterizer = false;
  uint32_t max_threadgroup_memory_length = 32768u;
  uint32_t max_threads_per_threadgroup = 64u;
};

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
inline std::vector<MetalDeviceInfo> enumerate_metal_devices() { return {}; }
inline bool is_metal_supported() { return false; }
#else
std::vector<MetalDeviceInfo> enumerate_metal_devices();
bool is_metal_supported();
#endif

inline bool metal_supports_network(const CompiledNetwork &net,
                                   std::string *reason_out = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (reason_out) *reason_out = msg;
    return false;
  };
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (sn.has_neural_ode) {
      return fail("subnet '" + sn.name +
                  "' uses a NeuralODE (not supported on Metal GPU sweep)");
    }
    if (sn.custom_kernel != nullptr) {
      return fail("subnet '" + sn.name +
                  "' uses a custom C++/Python kernel");
    }
    if (gpu_sweep::sweep_model_id_to_pid(sn.model_id) < 0) {
      return fail("no Metal MSL shader for model_id " +
                  std::to_string(sn.model_id) + " on subnet '" + sn.name + "'");
    }
  }
#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
  return fail("Apple Metal backend is only available on native macOS");
#else
  if (!tvb::sweep_metal::has_core_sweep_msl()) {
    return fail("core sweep Metal MSL shaders unavailable");
  }
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (!tvb::sweep_metal::has_model_shader_msl(sn.model_id)) {
      return fail("no Metal MSL shader for model_id " +
                  std::to_string(sn.model_id) + " on subnet '" + sn.name + "'");
    }
  }
  return true;
#endif
}

}  // namespace tvb::ir::metal

#endif  // TVB_SWEEP_METAL_BASE_HPP

#if defined(TVB_SWEEP_HAS_PRECOMPUTED) && \
    !defined(TVB_SWEEP_METAL_PRECOMPUTED_HPP)
#define TVB_SWEEP_METAL_PRECOMPUTED_HPP 1

namespace tvb::ir {
struct ResolvedSweepDevice;
}  // namespace tvb::ir

namespace tvb::ir::metal {

inline bool metal_supports_sweep(const CompiledNetwork &net,
                                 const SweepConfig & /*cfg*/,
                                 std::string *reason_out = nullptr) {
  return metal_supports_network(net, reason_out);
}

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
inline void execute_metal_groups(
    const CompiledNetwork & /*net*/, const MonitorPlan & /*plan*/,
    const SweepConfig & /*cfg*/,
    const sweep_detail::SweepPrecomputed & /*pre*/,
    const ResolvedSweepDevice & /*resolved_dev*/,
    const std::vector<size_t> & /*groups_to_run*/,
    std::vector<uint8_t> & /*completed_groups*/, SweepResult & /*result*/,
    const std::function<void()> & /*check_interrupt_cb*/) {
  throw std::runtime_error(
      "Apple Metal GPU sweep backend is only available on native macOS");
}

inline void execute_metal_dl_tape(
    const ResolvedSweepDevice & /*resolved_dev*/,
    const std::vector<uint32_t> & /*static_words*/,
    const std::vector<uint32_t> & /*sim_init_words*/,
    const std::vector<uint32_t> & /*mf_init_words*/,
    const uint32_t * /*cmd_meta_ptr*/, size_t /*n_cmds*/,
    const uint32_t * /*pc_words_ptr*/, uint32_t /*sim_total_words*/,
    uint32_t /*mf_total_words*/, uint32_t /*out_total_words*/,
    uint32_t /*flags_total_words*/, float * /*out_dst*/,
    const std::function<void()> & /*check_interrupt_cb*/ = {}) {
  throw std::runtime_error(
      "Apple Metal GPU DL tape backend is only available on native macOS");
}
#else
void execute_metal_groups(
    const CompiledNetwork &net, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb);

void execute_metal_dl_tape(
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb = {});
#endif

}  // namespace tvb::ir::metal

#endif  // TVB_SWEEP_HAS_PRECOMPUTED && !TVB_SWEEP_METAL_PRECOMPUTED_HPP
