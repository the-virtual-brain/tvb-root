// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
/// @file tvb_sweep_webgpu.hpp
/// @brief Synchronous WebGPU sweep and DL tape backend interface for TVB v2 IR.
///
/// Pure C++17 header (zero Python / nanobind dependencies): communicates with
/// host WebGPU runtimes (e.g., Emscripten browser bridge registered by the Python
/// extension) through @ref tvb::ir::webgpu::webgpu_runtime_hooks(). Without registered hooks,
/// safely reports no WebGPU devices and throws `std::runtime_error` on execution.

#ifndef TVB_SWEEP_WEBGPU_BASE_HPP
#define TVB_SWEEP_WEBGPU_BASE_HPP 1

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../models/tvb_model_registry.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_gpu_sweep_plan.hpp"
#include "tvb_sweep_types.hpp"

namespace tvb::ir::webgpu {

/// Descriptor for a single WebGPU adapter reported by the runtime bridge.
struct WebGpuDeviceInfo {
  int ordinal = 0;
  std::string name;
  uint64_t max_storage_buffer_binding_size = 0u;
  uint64_t max_buffer_size = 0u;
  uint32_t max_workgroup_count_x = 65535u;
  bool is_software_rasterizer = false;
  std::string diagnostic;
};

/// Host-registered callbacks bridging synchronous C++ sweeps to WebGPU.
struct WebGpuRuntimeHooks {
  std::function<std::vector<WebGpuDeviceInfo>()> enumerate_devices;
  std::function<std::string()> probe_diagnostic;
  std::function<void(const gpu_sweep::GpuPreparedBatchPlan &bp,
                     uint32_t *out_dst, uint32_t *flags_dst,
                     uint32_t *mf_dst)>
      run_sweep_batch;
  /// Optional dynamic-shader batch callback receiving emitted WGSL kernels
  /// out-of-line; falls back to `run_sweep_batch` with `bp.dynamic_wgsl_shaders`
  /// populated when unset.
  std::function<void(
      const gpu_sweep::GpuPreparedBatchPlan &bp,
      const std::vector<gpu_sweep::DynamicWgslShader> &dynamic_shaders,
      uint32_t *out_dst, uint32_t *flags_dst, uint32_t *mf_dst)>
      run_sweep_batch_dynamic;
  std::function<void(const gpu_sweep::GpuPreparedBatchPlan &bp, float *out_dst)>
      run_dl_tape_batch;
};

/// Return the mutex protecting concurrent reads/writes to @ref webgpu_runtime_hooks().
inline std::mutex &webgpu_runtime_hooks_mutex() noexcept {
  static std::mutex mu;
  return mu;
}

/// Global mutable hook table populated by an Emscripten/WebGPU host runtime.
/// @note Synchronize concurrent updates with @ref set_webgpu_runtime_hooks()
///       or @ref webgpu_runtime_hooks_mutex().
inline WebGpuRuntimeHooks &webgpu_runtime_hooks() noexcept {
  static WebGpuRuntimeHooks hooks;
  return hooks;
}

/// Atomically replace the registered WebGPU runtime hooks under @ref webgpu_runtime_hooks_mutex().
inline void set_webgpu_runtime_hooks(WebGpuRuntimeHooks hooks) {
  std::lock_guard<std::mutex> lk(webgpu_runtime_hooks_mutex());
  webgpu_runtime_hooks() = std::move(hooks);
}

/// Return a thread-safe snapshot of the currently registered WebGPU runtime hooks.
inline WebGpuRuntimeHooks snapshot_webgpu_runtime_hooks() {
  std::lock_guard<std::mutex> lk(webgpu_runtime_hooks_mutex());
  return webgpu_runtime_hooks();
}

/// Enumerate WebGPU devices exposed by the registered runtime hooks.
inline std::vector<WebGpuDeviceInfo> enumerate_webgpu_devices() {
  const WebGpuRuntimeHooks hooks = snapshot_webgpu_runtime_hooks();
  if (!hooks.enumerate_devices) {
    return {};
  }
  try {
    return hooks.enumerate_devices();
  } catch (const std::exception &) {
    return {};
  }
}

/// Return true if at least one WebGPU adapter is available.
inline bool is_webgpu_available() {
  return !enumerate_webgpu_devices().empty();
}

/// Return a human-readable diagnostic describing WebGPU runtime availability.
inline std::string probe_webgpu_diagnostic() {
  const WebGpuRuntimeHooks hooks = snapshot_webgpu_runtime_hooks();
  if (!hooks.probe_diagnostic) {
    return "WebGPU is only available inside an Emscripten browser runtime";
  }
  try {
    return hooks.probe_diagnostic();
  } catch (const std::exception &e) {
    return e.what();
  }
}

/// Check whether all subnets in `net` are supported by the WebGPU sweep backend
/// (precompiled WGSL models or dynamic `ExprVm` models with WGSL codegen).
inline bool webgpu_supports_network(const CompiledNetwork &net,
                                    std::string *reason_out = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (reason_out) *reason_out = msg;
    return false;
  };
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (sn.has_neural_ode) {
      return fail("subnet '" + sn.name +
                  "' uses a neural ODE (not supported on WebGPU sweep)");
    }
    if (sn.custom_kernel != nullptr) {
      return fail("subnet '" + sn.name +
                  "' uses a custom C++/Python kernel");
    }
    if (gpu_sweep::sweep_model_id_to_pid(sn.model_id) < 0) {
      if (sn.model_id >= kFirstDynamicCustomModelId) {
        if (sn.expr_program != nullptr ||
            ModelRegistry::instance().find_expr_program(sn.model_id) != nullptr) {
          continue;
        }
      }
      return fail("no WGSL shader for model_id " +
                  std::to_string(sn.model_id) + " on subnet '" + sn.name +
                  "'");
    }
  }
  return true;
}

}  // namespace tvb::ir::webgpu

#endif  // TVB_SWEEP_WEBGPU_BASE_HPP

#if defined(TVB_SWEEP_HAS_PRECOMPUTED) && \
    !defined(TVB_SWEEP_WEBGPU_PRECOMPUTED_HPP)
#define TVB_SWEEP_WEBGPU_PRECOMPUTED_HPP 1

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "tvb_gpu_device_types.hpp"
#include "tvb_gpu_sweep_plan.hpp"

namespace tvb::ir::webgpu {

namespace detail {

struct DynWgslCacheKey {
  uint64_t program_hash = 0u;
  int model_id = 0;
  int n_svar = 0;
  int n_cvar = 0;
  int n_parm = 0;
  int n_lc_channels = 0;

  bool operator==(const DynWgslCacheKey &o) const noexcept {
    return program_hash == o.program_hash && model_id == o.model_id &&
           n_svar == o.n_svar && n_cvar == o.n_cvar && n_parm == o.n_parm &&
           n_lc_channels == o.n_lc_channels;
  }
};

struct DynWgslCacheKeyHash {
  size_t operator()(const DynWgslCacheKey &k) const noexcept {
    auto mix = [](uint64_t h, uint64_t v) noexcept {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= (h >> 30);
      h *= 0xbf58476d1ce4e5b9ULL;
      h ^= (h >> 27);
      h *= 0x94d049bb133111ebULL;
      h ^= (h >> 31);
      return h;
    };
    uint64_t h = k.program_hash;
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.model_id)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_svar)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_cvar)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_parm)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_lc_channels)));
    return static_cast<size_t>(h);
  }
};

inline DynWgslCacheKey make_dynamic_wgsl_cache_key(
    const gpu_sweep::DynamicExprModelInfo &dm) noexcept {
  DynWgslCacheKey k;
  k.program_hash = dm.program_hash;
  k.model_id = dm.model_id;
  k.n_svar = dm.n_svar;
  k.n_cvar = dm.n_cvar;
  k.n_parm = dm.n_parm;
  k.n_lc_channels = dm.n_lc_channels;
  return k;
}

inline std::vector<gpu_sweep::DynamicWgslShader> build_dynamic_wgsl_shaders(
    const std::vector<gpu_sweep::DynamicExprModelInfo> &dyn_models) {
  std::vector<gpu_sweep::DynamicWgslShader> out;
  if (dyn_models.empty()) {
    return out;
  }
  constexpr size_t kMaxDynamicWgslCacheEntries = 128u;
  static std::mutex cache_mu;
  static std::unordered_map<DynWgslCacheKey, std::string, DynWgslCacheKeyHash>
      wgsl_cache;
  static std::vector<DynWgslCacheKey> cache_fifo;
  out.reserve(dyn_models.size());
  for (const auto &dm : dyn_models) {
    const DynWgslCacheKey key = make_dynamic_wgsl_cache_key(dm);
    std::string src;
    {
      std::lock_guard<std::mutex> lk(cache_mu);
      auto it = wgsl_cache.find(key);
      if (it != wgsl_cache.end()) {
        src = it->second;
      }
    }
    if (src.empty()) {
      const auto expr_prog =
          dm.expr_program
              ? dm.expr_program
              : ModelRegistry::instance().find_expr_program(dm.model_id);
      if (expr_prog == nullptr) {
        throw std::runtime_error(
            "dynamic ExprVm model_id " + std::to_string(dm.model_id) +
            " missing ExprProgram for WGSL emission");
      }
      src = expr_prog->emit_wgsl_sweep_kernel(
          dm.n_svar, dm.n_cvar, dm.n_parm, dm.n_lc_channels);
      std::lock_guard<std::mutex> lk(cache_mu);
      if (wgsl_cache.find(key) == wgsl_cache.end()) {
        if (wgsl_cache.size() >= kMaxDynamicWgslCacheEntries &&
            !cache_fifo.empty()) {
          wgsl_cache.erase(cache_fifo.front());
          cache_fifo.erase(cache_fifo.begin());
        }
        wgsl_cache.emplace(key, src);
        cache_fifo.push_back(key);
      }
    }
    gpu_sweep::DynamicWgslShader shader;
    shader.pid = dm.pid;
    shader.program_hash = dm.program_hash;
    shader.wgsl_src = std::move(src);
    out.push_back(std::move(shader));
  }
  return out;
}

}  // namespace detail

/// Check whether `net` and `cfg` are supported by the WebGPU sweep backend.
inline bool webgpu_supports_sweep(const CompiledNetwork &net,
                                  const SweepConfig & /*cfg*/,
                                  std::string *reason_out = nullptr) {
  return webgpu_supports_network(net, reason_out);
}

/// Execute the requested parameter-sweep groups synchronously on WebGPU.
inline void execute_webgpu_groups(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  if (groups_to_run.empty()) {
    return;
  }

  const WebGpuRuntimeHooks hooks = snapshot_webgpu_runtime_hooks();
  if (!hooks.run_sweep_batch && !hooks.run_sweep_batch_dynamic) {
    throw std::runtime_error(
        "WebGPU sweep backend is only available inside an Emscripten browser runtime");
  }

  uint64_t max_ssbo = resolved_dev.device.max_storage_buffer_range;
  uint64_t max_alloc = resolved_dev.device.max_memory_alloc_size;
  uint64_t dev_local = resolved_dev.device.device_local_bytes;
  uint32_t max_wg_x = resolved_dev.device.max_workgroup_count[0];
  if (max_ssbo == 0u || max_alloc == 0u) {
    const auto devs = enumerate_webgpu_devices();
    for (const auto &wd : devs) {
      if (resolved_dev.device.device_index < 0 ||
          wd.ordinal == resolved_dev.device.device_index) {
        if (max_ssbo == 0u) max_ssbo = wd.max_storage_buffer_binding_size;
        if (max_alloc == 0u) max_alloc = wd.max_buffer_size;
        if (max_wg_x == 0u) max_wg_x = wd.max_workgroup_count_x;
        break;
      }
    }
  }
  if (max_ssbo == 0u) max_ssbo = 128ull * 1024ull * 1024ull;
  if (max_alloc == 0u) max_alloc = max_ssbo;
  if (dev_local == 0u) dev_local = max_alloc;
  if (max_wg_x == 0u) max_wg_x = 65535u;

  gpu_sweep::execute_gpu_groups_with_runner(
      net, plan, cfg, pre, max_ssbo, max_alloc, dev_local, max_wg_x,
      groups_to_run, completed_groups, result, check_interrupt_cb,
      [&hooks](const gpu_sweep::ArenaPlan & /*ap*/,
               const gpu_sweep::GpuPreparedBatchPlan &bp, uint32_t *out_dst,
               uint32_t *flags_dst, uint32_t *mf_dst) {
        if (bp.dynamic_expr_models.empty()) {
          if (hooks.run_sweep_batch) {
            hooks.run_sweep_batch(bp, out_dst, flags_dst, mf_dst);
          } else {
            const std::vector<gpu_sweep::DynamicWgslShader> empty_dyn;
            hooks.run_sweep_batch_dynamic(bp, empty_dyn, out_dst, flags_dst,
                                          mf_dst);
          }
          return;
        }
        auto dyn_shaders =
            detail::build_dynamic_wgsl_shaders(bp.dynamic_expr_models);
        if (hooks.run_sweep_batch_dynamic) {
          hooks.run_sweep_batch_dynamic(bp, dyn_shaders, out_dst, flags_dst,
                                        mf_dst);
        } else {
          gpu_sweep::GpuPreparedBatchPlan bp_dyn = bp;
          bp_dyn.dynamic_wgsl_shaders = std::move(dyn_shaders);
          hooks.run_sweep_batch(bp_dyn, out_dst, flags_dst, mf_dst);
        }
      },
      /*override_b_cap=*/0u,
      /*prebuilt_ap=*/nullptr);
}

/// Execute a Deep Learning gradient/inference tape batch on WebGPU.
inline void execute_webgpu_dl_tape(
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> & /*check_interrupt_cb*/ = {}) {
  const WebGpuRuntimeHooks hooks = snapshot_webgpu_runtime_hooks();
  if (!hooks.run_dl_tape_batch) {
    throw std::runtime_error(
        "WebGPU DL tape backend is only available inside an Emscripten browser runtime");
  }

  uint32_t max_wg_x = resolved_dev.device.max_workgroup_count[0];
  if (max_wg_x == 0u) {
    max_wg_x = 65535u;
  }

  gpu_sweep::GpuPreparedBatchPlan bp;
  (void)gpu_sweep::build_dl_tape_batch_plan(
      static_words, sim_init_words, mf_init_words, cmd_meta_ptr, n_cmds,
      pc_words_ptr, sim_total_words, mf_total_words, out_total_words,
      flags_total_words, max_wg_x, /*insert_barriers=*/false, bp);

  if (bp.chunks.empty()) {
    if (out_dst != nullptr && out_total_words > 0u) {
      std::fill_n(out_dst, out_total_words, 0.0f);
    }
    return;
  }

  hooks.run_dl_tape_batch(bp, out_dst);
}

}  // namespace tvb::ir::webgpu

#endif  // TVB_SWEEP_HAS_PRECOMPUTED && !TVB_SWEEP_WEBGPU_PRECOMPUTED_HPP
