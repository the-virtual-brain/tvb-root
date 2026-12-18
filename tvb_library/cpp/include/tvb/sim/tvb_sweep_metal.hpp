#ifndef TVB_SWEEP_METAL_BASE_HPP
#define TVB_SWEEP_METAL_BASE_HPP 1
/// @file tvb_sweep_metal.hpp
/// @brief Native Apple Metal GPU compute sweep backend interface.
///
/// Uses universal `ds64` MSL 2.3 kernels (`tvb_sweep_metal_msl.hpp`) on the
/// shared 7-binding arena ABI (plus `_mslBufferSizes` at `buffer(7)`).
/// On non-Apple or Emscripten builds, exports non-throwing discovery stubs.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "tvb_compiled_network.hpp"
#include "../gpu/gpu_context.hpp"
#include "../gpu/tvb_dl_metal_msl.hpp"
#include "tvb_gpu_sweep_plan.hpp"
#include "../gpu/tvb_sweep_metal_msl.hpp"
#include "tvb_sweep_types.hpp"

namespace tvb::ir::metal {

/// Metadata describing an enumerated Apple Metal compute device.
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
/// @cond
/// Enumerate available Metal compute devices on the given GPU context.
inline std::vector<MetalDeviceInfo> enumerate_metal_devices(
    tvb::gpu::GpuContext & /*gpu_ctx*/) {
  return {};
}
/// Enumerate available Metal compute devices on the default GPU context.
inline std::vector<MetalDeviceInfo> enumerate_metal_devices() { return {}; }
/// Return true when Metal compute sweeps are supported on the given GPU context.
inline bool is_metal_supported(tvb::gpu::GpuContext & /*gpu_ctx*/) {
  return false;
}
/// Return true when Metal compute sweeps are supported on the default GPU context.
inline bool is_metal_supported() { return false; }
/// @endcond
#else
/// Enumerate available Metal compute devices on the given GPU context.
std::vector<MetalDeviceInfo> enumerate_metal_devices(
    tvb::gpu::GpuContext &gpu_ctx);
/// Enumerate available Metal compute devices on the default GPU context.
std::vector<MetalDeviceInfo> enumerate_metal_devices();
/// Return true when Metal compute sweeps are supported on the given GPU context.
bool is_metal_supported(tvb::gpu::GpuContext &gpu_ctx);
/// Return true when Metal compute sweeps are supported on the default GPU context.
bool is_metal_supported();
#endif

/// Check whether `net` is supported on the Apple Metal sweep backend (including runtime ExprVm models).
inline bool metal_supports_network(const CompiledNetwork &net,
                                   tvb::gpu::GpuContext &gpu_ctx,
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
    const bool is_builtin_msl =
        (gpu_sweep::sweep_model_id_to_pid(sn.model_id) >= 0);
    bool is_dynamic_expr = false;
    if (!is_builtin_msl && sn.model_id >= kFirstDynamicCustomModelId) {
      is_dynamic_expr =
          (sn.expr_program != nullptr ||
           ModelRegistry::instance().find_expr_program(sn.model_id) != nullptr);
    }
    if (!is_builtin_msl && !is_dynamic_expr) {
      return fail("no Metal MSL shader for model_id " +
                  std::to_string(sn.model_id) + " on subnet '" + sn.name + "'");
    }
  }
#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
  (void)gpu_ctx;
  return fail("Apple Metal backend is only available on native macOS");
#else
  auto arch = gpu_ctx.try_shader_archive_ptr();
  if (arch == nullptr || !arch->has_core_sweep_msl()) {
    return fail("core sweep Metal MSL shaders unavailable");
  }
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (gpu_sweep::sweep_model_id_to_pid(sn.model_id) >= 0) {
      if (!arch->has_model_shader_msl(sn.model_id)) {
        return fail("no Metal MSL shader for model_id " +
                    std::to_string(sn.model_id) + " on subnet '" + sn.name +
                    "'");
      }
    } else {
      const auto expr_prog =
          (sn.model_id >= kFirstDynamicCustomModelId)
              ? (sn.expr_program
                     ? sn.expr_program
                     : ModelRegistry::instance().find_expr_program(sn.model_id))
              : nullptr;
      if (expr_prog == nullptr) {
        return fail("no Metal MSL shader or ExprProgram for model_id " +
                    std::to_string(sn.model_id) + " on subnet '" + sn.name +
                    "'");
      }
    }
  }
  return true;
#endif
}

/// Check whether `net` is supported on the Apple Metal sweep backend using the default GPU context.
inline bool metal_supports_network(const CompiledNetwork &net,
                                   std::string *reason_out = nullptr) {
  return metal_supports_network(net, tvb::gpu::GpuContext::default_context(),
                                reason_out);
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

/// Check whether `net` and `cfg` can execute on Metal using `gpu_ctx`.
inline bool metal_supports_sweep(const CompiledNetwork &net,
                                 const SweepConfig & /*cfg*/,
                                 tvb::gpu::GpuContext &gpu_ctx,
                                 std::string *reason_out = nullptr) {
  return metal_supports_network(net, gpu_ctx, reason_out);
}

/// Check whether `net` and `cfg` can execute on Metal using the default GPU context.
inline bool metal_supports_sweep(const CompiledNetwork &net,
                                 const SweepConfig & /*cfg*/,
                                 std::string *reason_out = nullptr) {
  return metal_supports_network(net, reason_out);
}

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
/// @cond
/// Execute a batch of sweep groups on Metal using `gpu_ctx` (unsupported stub).
inline void execute_metal_groups(
    tvb::gpu::GpuContext & /*gpu_ctx*/, const CompiledNetwork & /*net*/,
    const MonitorPlan & /*plan*/, const SweepConfig & /*cfg*/,
    const sweep_detail::SweepPrecomputed & /*pre*/,
    const ResolvedSweepDevice & /*resolved_dev*/,
    const std::vector<size_t> & /*groups_to_run*/,
    std::vector<uint8_t> & /*completed_groups*/, SweepResult & /*result*/,
    const std::function<void()> & /*check_interrupt_cb*/) {
  throw std::runtime_error(
      "Apple Metal GPU sweep backend is only available on native macOS");
}

/// Execute a batch of sweep groups on Metal using the default GPU context (unsupported stub).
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

/// Execute a DL tape on Metal using `gpu_ctx` (unsupported stub).
inline void execute_metal_dl_tape(
    tvb::gpu::GpuContext & /*gpu_ctx*/,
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

/// Execute a DL tape on Metal using the default GPU context (unsupported stub).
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
/// @endcond
#else
/// Execute a batch of sweep groups on Metal using `gpu_ctx`.
void execute_metal_groups(
    tvb::gpu::GpuContext &gpu_ctx, const CompiledNetwork &net,
    const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb);

/// Execute a batch of sweep groups on Metal using the default GPU context.
void execute_metal_groups(
    const CompiledNetwork &net, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb);

/// Execute a DL tape on Metal using `gpu_ctx`.
void execute_metal_dl_tape(
    tvb::gpu::GpuContext &gpu_ctx, const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb = {});

/// Execute a DL tape on Metal using the default GPU context.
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
