#pragma once
// Vulkan 1.1 GPU compute executor for TVB v2 IR SweepRunner.
// All Vulkan ABI types live strictly inside `namespace tvb::sweep_vk`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tvb_compiled_network.hpp"
#include "tvb_gpu_device.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_sweep_vk_spv.hpp"
#include "tvb_vk_api.hpp"

namespace tvb::ir {

inline bool vulkan_supports_network(const CompiledNetwork &net,
                                    std::string *reason_out = nullptr) {
#if defined(__EMSCRIPTEN__)
  if (reason_out != nullptr) {
    *reason_out = "Vulkan is unavailable on Emscripten WASM32";
  }
  return false;
#else
  if (!sweep_vk::has_core_sweep_spv()) {
    if (reason_out != nullptr) {
      *reason_out = "Vulkan sweep core SPIR-V shaders are not loaded";
    }
    return false;
  }
  for (const CompiledSubnet &sn : net.subnets) {
    if (sn.has_neural_ode) {
      if (reason_out != nullptr) {
        *reason_out = "subnet '" + sn.name +
                      "' uses NeuralODE (CPU-only; no Vulkan SPIR-V shader)";
      }
      return false;
    }
    if (sn.custom_kernel != nullptr) {
      if (reason_out != nullptr) {
        *reason_out = "subnet '" + sn.name +
                      "' uses a custom runtime CPU kernel";
      }
      return false;
    }
    if (!sweep_vk::has_model_shader_spv(sn.model_id)) {
      if (reason_out != nullptr) {
        *reason_out = "subnet '" + sn.name + "' uses model_id " +
                      std::to_string(sn.model_id) +
                      " without a registered Vulkan SPIR-V shader";
      }
      return false;
    }
  }
  return true;
#endif
}

}  // namespace tvb::ir

#if defined(TVB_SWEEP_HAS_PRECOMPUTED)

namespace tvb::ir {

inline bool vulkan_supports_sweep(const CompiledNetwork &net,
                                  const SweepConfig & /*cfg*/,
                                  std::string *reason_out = nullptr) {
  return vulkan_supports_network(net, reason_out);
}

}  // namespace tvb::ir

#if defined(__EMSCRIPTEN__)
namespace tvb::ir {

inline void execute_vulkan_groups(
    const CompiledNetwork &, const MonitorPlan &, const SweepConfig &,
    const sweep_detail::SweepPrecomputed &, const ResolvedSweepDevice &,
    const std::vector<size_t> &, std::vector<uint8_t> &, SweepResult &,
    const std::function<void()> &) {
  throw std::runtime_error("Vulkan GPU sweeps are unavailable on WASM32");
}

}  // namespace tvb::ir
#else

namespace tvb::ir {
namespace vulkan_detail {

inline uint32_t f32_bits(float v) {
  uint32_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

inline void push_f64_words(std::vector<uint32_t> &dst, double v) {
  uint64_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  dst.push_back(static_cast<uint32_t>(u & 0xFFFFFFFFull));
  dst.push_back(static_cast<uint32_t>(u >> 32));
}

inline void write_f64_words(uint32_t *dst, double v) {
  uint64_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  dst[0] = static_cast<uint32_t>(u & 0xFFFFFFFFull);
  dst[1] = static_cast<uint32_t>(u >> 32);
}

inline double read_f64_words(const uint32_t *src) {
  const uint64_t u = static_cast<uint64_t>(src[0]) |
                     (static_cast<uint64_t>(src[1]) << 32);
  double v = 0.0;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

inline uint32_t align2(uint32_t w) { return (w + 1u) & ~1u; }

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": size_t overflow");
  }
  return a * b;
}

inline uint32_t checked_u32(size_t v, const char *ctx) {
  if (v > static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 16u)) {
    throw std::overflow_error(std::string(ctx) + ": uint32 word offset overflow");
  }
  return static_cast<uint32_t>(v);
}

inline size_t checked_add_sz(size_t a, size_t b, const char *ctx) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::overflow_error(std::string(ctx) + ": size_t overflow");
  }
  return a + b;
}

inline uint32_t checked_mul_u32(size_t a, size_t b, const char *ctx) {
  return checked_u32(checked_mul_sz(a, b, ctx), ctx);
}

inline uint32_t checked_mul3_u32(size_t a, size_t b, size_t c,
                                 const char *ctx) {
  return checked_u32(checked_mul_sz(checked_mul_sz(a, b, ctx), c, ctx), ctx);
}

struct PushConstants {
  uint32_t idx0 = 0u;
  uint32_t idx1 = 0u;
  uint32_t idx2 = 0u;
  uint32_t idx3 = 0u;
  uint32_t u0 = 0u;
  uint32_t u1 = 0u;
  uint32_t f0 = 0u;
  uint32_t f1 = 0u;
  uint32_t u2 = 0u;
  uint32_t u3 = 0u;
};
static_assert(sizeof(PushConstants) == 40u, "PushConstants must be 40 bytes");

struct DirectoryUbo {
  uint32_t dims[4]{};
  uint32_t counts[4]{};
  uint32_t flags[4]{};
  uint32_t tables_off[4]{};
  uint32_t feat_tables_off[4]{};
  uint32_t scratch_off[4]{};
  uint32_t feat_cfg[4]{};
  uint32_t band_bits[4]{};
};
static_assert(sizeof(DirectoryUbo) == 128u, "DirectoryUbo must be 128 bytes");

inline void vk_check(sweep_vk::VkResult r, const char *what) {
  if (r != sweep_vk::VK_SUCCESS) {
    throw std::runtime_error(std::string("Vulkan error in ") + what +
                             " (VkResult=" + std::to_string(static_cast<int>(r)) +
                             ")");
  }
}

struct VkDeviceContext {
  sweep_vk::VkPhysicalDevice pd = nullptr;
  sweep_vk::VkDevice dev = nullptr;
  sweep_vk::VkQueue queue = nullptr;
  uint32_t queue_family = 0u;
  uint32_t max_wg_x = 65535u;
  sweep_vk::VkDeviceSize max_ssbo_range = 128ull * 1024ull * 1024ull;
  sweep_vk::VkDeviceSize max_alloc_size = 256ull * 1024ull * 1024ull;
  sweep_vk::VkDeviceSize dev_local_bytes = 256ull * 1024ull * 1024ull;
  sweep_vk::VkPhysicalDeviceMemoryProperties mem_props{};
  sweep_vk::VkDescriptorSetLayout dsl = sweep_vk::kNullHandle;
  sweep_vk::VkPipelineLayout pipe_layout = sweep_vk::kNullHandle;
  bool native_fp64 = false;

  sweep_vk::PFN_vkGetDeviceQueue fn_get_queue = nullptr;
  sweep_vk::PFN_vkDestroyDevice fn_destroy_dev = nullptr;
  sweep_vk::PFN_vkDeviceWaitIdle fn_wait_idle = nullptr;
  sweep_vk::PFN_vkCreateBuffer fn_create_buf = nullptr;
  sweep_vk::PFN_vkDestroyBuffer fn_destroy_buf = nullptr;
  sweep_vk::PFN_vkGetBufferMemoryRequirements fn_get_buf_reqs = nullptr;
  sweep_vk::PFN_vkAllocateMemory fn_alloc_mem = nullptr;
  sweep_vk::PFN_vkFreeMemory fn_free_mem = nullptr;
  sweep_vk::PFN_vkBindBufferMemory fn_bind_mem = nullptr;
  sweep_vk::PFN_vkMapMemory fn_map_mem = nullptr;
  sweep_vk::PFN_vkUnmapMemory fn_unmap_mem = nullptr;
  sweep_vk::PFN_vkCreateShaderModule fn_create_sm = nullptr;
  sweep_vk::PFN_vkDestroyShaderModule fn_destroy_sm = nullptr;
  sweep_vk::PFN_vkCreateDescriptorSetLayout fn_create_dsl = nullptr;
  sweep_vk::PFN_vkDestroyDescriptorSetLayout fn_destroy_dsl = nullptr;
  sweep_vk::PFN_vkCreatePipelineLayout fn_create_pl = nullptr;
  sweep_vk::PFN_vkDestroyPipelineLayout fn_destroy_pl = nullptr;
  sweep_vk::PFN_vkCreateComputePipelines fn_create_cp = nullptr;
  sweep_vk::PFN_vkDestroyPipeline fn_destroy_pipe = nullptr;
  sweep_vk::PFN_vkCreateDescriptorPool fn_create_dp = nullptr;
  sweep_vk::PFN_vkDestroyDescriptorPool fn_destroy_dp = nullptr;
  sweep_vk::PFN_vkAllocateDescriptorSets fn_alloc_ds = nullptr;
  sweep_vk::PFN_vkUpdateDescriptorSets fn_update_ds = nullptr;
  sweep_vk::PFN_vkCreateCommandPool fn_create_cpool = nullptr;
  sweep_vk::PFN_vkDestroyCommandPool fn_destroy_cpool = nullptr;
  sweep_vk::PFN_vkAllocateCommandBuffers fn_alloc_cb = nullptr;
  sweep_vk::PFN_vkBeginCommandBuffer fn_begin_cb = nullptr;
  sweep_vk::PFN_vkEndCommandBuffer fn_end_cb = nullptr;
  sweep_vk::PFN_vkResetCommandBuffer fn_reset_cb = nullptr;
  sweep_vk::PFN_vkCmdBindPipeline fn_cmd_bind_pipe = nullptr;
  sweep_vk::PFN_vkCmdBindDescriptorSets fn_cmd_bind_ds = nullptr;
  sweep_vk::PFN_vkCmdPushConstants fn_cmd_pc = nullptr;
  sweep_vk::PFN_vkCmdDispatch fn_cmd_dispatch = nullptr;
  sweep_vk::PFN_vkCmdPipelineBarrier fn_cmd_barrier = nullptr;
  sweep_vk::PFN_vkCmdCopyBuffer fn_cmd_copy = nullptr;
  sweep_vk::PFN_vkCmdFillBuffer fn_cmd_fill = nullptr;
  sweep_vk::PFN_vkCreateFence fn_create_fence = nullptr;
  sweep_vk::PFN_vkDestroyFence fn_destroy_fence = nullptr;
  sweep_vk::PFN_vkResetFences fn_reset_fences = nullptr;
  sweep_vk::PFN_vkWaitForFences fn_wait_fences = nullptr;
  sweep_vk::PFN_vkQueueSubmit fn_queue_submit = nullptr;

  std::mutex pipe_mtx;
  std::mutex queue_mtx;
  std::unordered_map<uint64_t, sweep_vk::VkPipeline> pipelines;

  ~VkDeviceContext() {
    if (dev != nullptr) {
      if (fn_wait_idle != nullptr) {
        (void)fn_wait_idle(dev);
      }
      if (fn_destroy_pipe != nullptr) {
        for (auto &kv : pipelines) {
          if (kv.second != sweep_vk::kNullHandle) {
            fn_destroy_pipe(dev, kv.second, nullptr);
          }
        }
      }
      pipelines.clear();
      if (pipe_layout != sweep_vk::kNullHandle &&
          fn_destroy_pl != nullptr) {
        fn_destroy_pl(dev, pipe_layout, nullptr);
      }
      if (dsl != sweep_vk::kNullHandle &&
          fn_destroy_dsl != nullptr) {
        fn_destroy_dsl(dev, dsl, nullptr);
      }
      if (fn_destroy_dev != nullptr) {
        fn_destroy_dev(dev, nullptr);
      }
    }
  }

  sweep_vk::VkPipeline get_pipeline(int shader_id, bool is_model) {
    const uint64_t key =
        (is_model ? 0x100000000ULL : 0ULL) |
        static_cast<uint64_t>(static_cast<uint32_t>(shader_id));
    std::lock_guard<std::mutex> lk(pipe_mtx);
    auto it = pipelines.find(key);
    if (it != pipelines.end()) {
      return it->second;
    }

    sweep_vk::SpvSpan span =
        is_model
            ? sweep_vk::lookup_model_shader_spv(shader_id, native_fp64)
            : sweep_vk::lookup_sweep_shader_spv(
                  static_cast<sweep_vk::SweepShaderId>(shader_id), native_fp64);
    if (span.words == nullptr || span.word_count == 0u) {
      throw std::runtime_error("Missing SPIR-V module for shader id=" +
                               std::to_string(shader_id) +
                               " is_model=" + std::to_string(is_model));
    }

    sweep_vk::VkShaderModuleCreateInfo smci{};
    smci.sType = sweep_vk::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.pNext = nullptr;
    smci.flags = 0u;
    smci.codeSize = span.word_count * sizeof(uint32_t);
    smci.pCode = span.words;

    sweep_vk::VkShaderModule sm = sweep_vk::kNullHandle;
    vk_check(fn_create_sm(dev, &smci, nullptr, &sm), "vkCreateShaderModule");

    sweep_vk::VkPipelineShaderStageCreateInfo stage{};
    stage.sType = sweep_vk::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.pNext = nullptr;
    stage.flags = 0u;
    stage.stage = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = sm;
    stage.pName = "main";
    stage.pSpecializationInfo = nullptr;

    sweep_vk::VkComputePipelineCreateInfo cpci{};
    cpci.sType = sweep_vk::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.pNext = nullptr;
    cpci.flags = 0u;
    cpci.stage = stage;
    cpci.layout = pipe_layout;
    cpci.basePipelineHandle = sweep_vk::kNullHandle;
    cpci.basePipelineIndex = -1;

    sweep_vk::VkPipeline pipe = sweep_vk::kNullHandle;
    const sweep_vk::VkResult pr = fn_create_cp(
        dev, sweep_vk::kNullHandle, 1u, &cpci,
        nullptr, &pipe);
    fn_destroy_sm(dev, sm, nullptr);
    vk_check(pr, "vkCreateComputePipelines");

    pipelines.emplace(key, pipe);
    return pipe;
  }
};

class VulkanContextCache {
 public:
  static VulkanContextCache &instance() {
    // Intentionally heap-allocated process-lifetime singleton: vendor ICDs
    // dlopen()'d inside vkCreateInstance register __cxa_atexit destructors
    // that run LIFO *before* a function-local static cache destructor would,
    // making vkDestroyDevice/vkDestroyInstance unsafe during process exit.
    // Per-sweep buffers/pools/fences are freed synchronously by VulkanSweepSession.
    sweep_vk::VkLibrary &lib = sweep_vk::global_vk_lib();
    (void)lib.load();
    static VulkanContextCache *cache = new VulkanContextCache(lib);
    return *cache;
  }

  std::shared_ptr<VkDeviceContext> get_or_create(int device_index,
                                                 bool native_fp64) {
    std::lock_guard<std::mutex> lk(mtx_);
    ensure_instance_locked();
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(device_index)) << 1u) |
        (native_fp64 ? 1u : 0u);
    auto it = contexts_.find(key);
    if (it != contexts_.end()) {
      return it->second;
    }

    auto ctx = std::make_shared<VkDeviceContext>();
    ctx->native_fp64 = native_fp64;

    uint32_t n_pd = 0u;
    vk_check(fn_enum_pd_(inst_, &n_pd, nullptr),
             "vkEnumeratePhysicalDevices(count)");
    if (device_index < 0 || static_cast<uint32_t>(device_index) >= n_pd) {
      throw std::runtime_error("Vulkan device index out of range: " +
                               std::to_string(device_index));
    }
    std::vector<sweep_vk::VkPhysicalDevice> pds(n_pd);
    vk_check(fn_enum_pd_(inst_, &n_pd, pds.data()),
             "vkEnumeratePhysicalDevices(list)");
    ctx->pd = pds[static_cast<size_t>(device_index)];

    sweep_vk::VkPhysicalDeviceProperties props{};
    fn_get_pd_props_(ctx->pd, &props);
    ctx->max_wg_x = props.limits.maxComputeWorkGroupCount[0];
    ctx->max_ssbo_range = props.limits.maxStorageBufferRange;

    fn_get_pd_mem_(ctx->pd, &ctx->mem_props);
    sweep_vk::VkDeviceSize dl_bytes = 0u;
    for (uint32_t h = 0u; h < ctx->mem_props.memoryHeapCount; ++h) {
      if (ctx->mem_props.memoryHeaps[h].flags &
          sweep_vk::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        dl_bytes += ctx->mem_props.memoryHeaps[h].size;
      }
    }
    if (dl_bytes == 0u && ctx->mem_props.memoryHeapCount > 0u) {
      dl_bytes = ctx->mem_props.memoryHeaps[0].size;
    }
    ctx->dev_local_bytes = dl_bytes;
    ctx->max_alloc_size = dl_bytes;

    if (props.apiVersion >= sweep_vk::kApiVersion11 &&
        fn_get_pd_props2_ != nullptr) {
      sweep_vk::VkPhysicalDeviceMaintenance3Properties m3{};
      m3.sType = sweep_vk::
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
      m3.pNext = nullptr;
      sweep_vk::VkPhysicalDeviceProperties2 p2{};
      p2.sType = sweep_vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      p2.pNext = &m3;
      fn_get_pd_props2_(ctx->pd, &p2);
      if (m3.maxMemoryAllocationSize > 0u) {
        ctx->max_alloc_size = m3.maxMemoryAllocationSize;
      }
    }

    uint32_t n_qf = 0u;
    fn_get_pd_qfam_(ctx->pd, &n_qf, nullptr);
    std::vector<sweep_vk::VkQueueFamilyProperties> qfams(n_qf);
    fn_get_pd_qfam_(ctx->pd, &n_qf, qfams.data());
    int best_qf = -1;
    for (uint32_t q = 0u; q < n_qf; ++q) {
      if (qfams[q].queueCount > 0u &&
          (qfams[q].queueFlags & sweep_vk::VK_QUEUE_COMPUTE_BIT)) {
        if (best_qf < 0) best_qf = static_cast<int>(q);
        if (!(qfams[q].queueFlags & sweep_vk::VK_QUEUE_GRAPHICS_BIT)) {
          best_qf = static_cast<int>(q);
          break;
        }
      }
    }
    if (best_qf < 0) {
      throw std::runtime_error("Vulkan device has no compute queue family");
    }
    ctx->queue_family = static_cast<uint32_t>(best_qf);

    sweep_vk::VkPhysicalDeviceFeatures supported{};
    fn_get_pd_feats_(ctx->pd, &supported);
    if (native_fp64 && supported.shaderFloat64 == sweep_vk::kFalse) {
      throw std::runtime_error(
          "Vulkan device does not support native shaderFloat64");
    }

    sweep_vk::VkPhysicalDeviceFeatures enabled{};
    enabled.shaderFloat64 = native_fp64 ? sweep_vk::kTrue : sweep_vk::kFalse;

    const float q_prio = 1.0f;
    sweep_vk::VkDeviceQueueCreateInfo qci{};
    qci.sType = sweep_vk::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.pNext = nullptr;
    qci.flags = 0u;
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &q_prio;

    sweep_vk::VkDeviceCreateInfo dci{};
    dci.sType = sweep_vk::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = nullptr;
    dci.flags = 0u;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledLayerCount = 0u;
    dci.ppEnabledLayerNames = nullptr;
    dci.enabledExtensionCount = 0u;
    dci.ppEnabledExtensionNames = nullptr;
    dci.pEnabledFeatures = &enabled;

    vk_check(fn_create_dev_(ctx->pd, &dci, nullptr, &ctx->dev),
             "vkCreateDevice");

    auto load_dev = [&](const char *name) -> sweep_vk::PFN_vkVoidFunction {
      sweep_vk::PFN_vkVoidFunction f = fn_get_dev_proc_(ctx->dev, name);
      if (f == nullptr) {
        throw std::runtime_error(std::string("Missing Vulkan device proc ") +
                                 name);
      }
      return f;
    };
    // Load vkDestroyDevice first so ~VkDeviceContext() frees ctx->dev if any
    // subsequent symbol or layout creation throws.
    ctx->fn_destroy_dev = reinterpret_cast<sweep_vk::PFN_vkDestroyDevice>(
        load_dev("vkDestroyDevice"));
    ctx->fn_get_queue =
        reinterpret_cast<sweep_vk::PFN_vkGetDeviceQueue>(load_dev("vkGetDeviceQueue"));
    ctx->fn_wait_idle =
        reinterpret_cast<sweep_vk::PFN_vkDeviceWaitIdle>(load_dev("vkDeviceWaitIdle"));
    ctx->fn_create_buf =
        reinterpret_cast<sweep_vk::PFN_vkCreateBuffer>(load_dev("vkCreateBuffer"));
    ctx->fn_destroy_buf =
        reinterpret_cast<sweep_vk::PFN_vkDestroyBuffer>(load_dev("vkDestroyBuffer"));
    ctx->fn_get_buf_reqs =
        reinterpret_cast<sweep_vk::PFN_vkGetBufferMemoryRequirements>(
            load_dev("vkGetBufferMemoryRequirements"));
    ctx->fn_alloc_mem =
        reinterpret_cast<sweep_vk::PFN_vkAllocateMemory>(load_dev("vkAllocateMemory"));
    ctx->fn_free_mem =
        reinterpret_cast<sweep_vk::PFN_vkFreeMemory>(load_dev("vkFreeMemory"));
    ctx->fn_bind_mem =
        reinterpret_cast<sweep_vk::PFN_vkBindBufferMemory>(load_dev("vkBindBufferMemory"));
    ctx->fn_map_mem =
        reinterpret_cast<sweep_vk::PFN_vkMapMemory>(load_dev("vkMapMemory"));
    ctx->fn_unmap_mem =
        reinterpret_cast<sweep_vk::PFN_vkUnmapMemory>(load_dev("vkUnmapMemory"));
    ctx->fn_create_sm =
        reinterpret_cast<sweep_vk::PFN_vkCreateShaderModule>(load_dev("vkCreateShaderModule"));
    ctx->fn_destroy_sm =
        reinterpret_cast<sweep_vk::PFN_vkDestroyShaderModule>(load_dev("vkDestroyShaderModule"));
    ctx->fn_create_dsl =
        reinterpret_cast<sweep_vk::PFN_vkCreateDescriptorSetLayout>(
            load_dev("vkCreateDescriptorSetLayout"));
    ctx->fn_destroy_dsl =
        reinterpret_cast<sweep_vk::PFN_vkDestroyDescriptorSetLayout>(
            load_dev("vkDestroyDescriptorSetLayout"));
    ctx->fn_create_pl =
        reinterpret_cast<sweep_vk::PFN_vkCreatePipelineLayout>(
            load_dev("vkCreatePipelineLayout"));
    ctx->fn_destroy_pl =
        reinterpret_cast<sweep_vk::PFN_vkDestroyPipelineLayout>(
            load_dev("vkDestroyPipelineLayout"));
    ctx->fn_create_cp =
        reinterpret_cast<sweep_vk::PFN_vkCreateComputePipelines>(
            load_dev("vkCreateComputePipelines"));
    ctx->fn_destroy_pipe =
        reinterpret_cast<sweep_vk::PFN_vkDestroyPipeline>(load_dev("vkDestroyPipeline"));
    ctx->fn_create_dp =
        reinterpret_cast<sweep_vk::PFN_vkCreateDescriptorPool>(
            load_dev("vkCreateDescriptorPool"));
    ctx->fn_destroy_dp =
        reinterpret_cast<sweep_vk::PFN_vkDestroyDescriptorPool>(
            load_dev("vkDestroyDescriptorPool"));
    ctx->fn_alloc_ds =
        reinterpret_cast<sweep_vk::PFN_vkAllocateDescriptorSets>(
            load_dev("vkAllocateDescriptorSets"));
    ctx->fn_update_ds =
        reinterpret_cast<sweep_vk::PFN_vkUpdateDescriptorSets>(
            load_dev("vkUpdateDescriptorSets"));
    ctx->fn_create_cpool =
        reinterpret_cast<sweep_vk::PFN_vkCreateCommandPool>(
            load_dev("vkCreateCommandPool"));
    ctx->fn_destroy_cpool =
        reinterpret_cast<sweep_vk::PFN_vkDestroyCommandPool>(
            load_dev("vkDestroyCommandPool"));
    ctx->fn_alloc_cb =
        reinterpret_cast<sweep_vk::PFN_vkAllocateCommandBuffers>(
            load_dev("vkAllocateCommandBuffers"));
    ctx->fn_begin_cb =
        reinterpret_cast<sweep_vk::PFN_vkBeginCommandBuffer>(
            load_dev("vkBeginCommandBuffer"));
    ctx->fn_end_cb =
        reinterpret_cast<sweep_vk::PFN_vkEndCommandBuffer>(
            load_dev("vkEndCommandBuffer"));
    ctx->fn_reset_cb =
        reinterpret_cast<sweep_vk::PFN_vkResetCommandBuffer>(
            load_dev("vkResetCommandBuffer"));
    ctx->fn_cmd_bind_pipe =
        reinterpret_cast<sweep_vk::PFN_vkCmdBindPipeline>(load_dev("vkCmdBindPipeline"));
    ctx->fn_cmd_bind_ds =
        reinterpret_cast<sweep_vk::PFN_vkCmdBindDescriptorSets>(
            load_dev("vkCmdBindDescriptorSets"));
    ctx->fn_cmd_pc =
        reinterpret_cast<sweep_vk::PFN_vkCmdPushConstants>(load_dev("vkCmdPushConstants"));
    ctx->fn_cmd_dispatch =
        reinterpret_cast<sweep_vk::PFN_vkCmdDispatch>(load_dev("vkCmdDispatch"));
    ctx->fn_cmd_barrier =
        reinterpret_cast<sweep_vk::PFN_vkCmdPipelineBarrier>(
            load_dev("vkCmdPipelineBarrier"));
    ctx->fn_cmd_copy =
        reinterpret_cast<sweep_vk::PFN_vkCmdCopyBuffer>(load_dev("vkCmdCopyBuffer"));
    ctx->fn_cmd_fill =
        reinterpret_cast<sweep_vk::PFN_vkCmdFillBuffer>(load_dev("vkCmdFillBuffer"));
    ctx->fn_create_fence =
        reinterpret_cast<sweep_vk::PFN_vkCreateFence>(load_dev("vkCreateFence"));
    ctx->fn_destroy_fence =
        reinterpret_cast<sweep_vk::PFN_vkDestroyFence>(load_dev("vkDestroyFence"));
    ctx->fn_reset_fences =
        reinterpret_cast<sweep_vk::PFN_vkResetFences>(load_dev("vkResetFences"));
    ctx->fn_wait_fences =
        reinterpret_cast<sweep_vk::PFN_vkWaitForFences>(load_dev("vkWaitForFences"));
    ctx->fn_queue_submit =
        reinterpret_cast<sweep_vk::PFN_vkQueueSubmit>(load_dev("vkQueueSubmit"));

    ctx->fn_get_queue(ctx->dev, ctx->queue_family, 0u, &ctx->queue);

    // 4 storage buffers (0..3) + 1 uniform buffer (4)
    sweep_vk::VkDescriptorSetLayoutBinding bindings[5]{};
    for (uint32_t b = 0u; b < 5u; ++b) {
      bindings[b].binding = b;
      bindings[b].descriptorType =
          (b < 4u) ? sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                   : sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      bindings[b].descriptorCount = 1u;
      bindings[b].stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;
      bindings[b].pImmutableSamplers = nullptr;
    }
    sweep_vk::VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.pNext = nullptr;
    dslci.flags = 0u;
    dslci.bindingCount = 5u;
    dslci.pBindings = bindings;
    vk_check(ctx->fn_create_dsl(ctx->dev, &dslci, nullptr, &ctx->dsl),
             "vkCreateDescriptorSetLayout");

    sweep_vk::VkPushConstantRange pcr{};
    pcr.stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0u;
    pcr.size = sizeof(PushConstants);

    sweep_vk::VkPipelineLayoutCreateInfo plci{};
    plci.sType = sweep_vk::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pNext = nullptr;
    plci.flags = 0u;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &ctx->dsl;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    vk_check(ctx->fn_create_pl(ctx->dev, &plci, nullptr, &ctx->pipe_layout),
             "vkCreatePipelineLayout");

    contexts_.emplace(key, ctx);
    return ctx;
  }

 private:
  explicit VulkanContextCache(sweep_vk::VkLibrary &lib) : lib_(lib) {}

  ~VulkanContextCache() {
    contexts_.clear();
    if (inst_ != nullptr && fn_destroy_inst_ != nullptr) {
      fn_destroy_inst_(inst_, nullptr);
      inst_ = nullptr;
    }
  }

  void ensure_instance_locked() {
    if (inst_ != nullptr) return;
    if (!lib_.load() || lib_.vkGetInstanceProcAddr == nullptr) {
      throw std::runtime_error("Vulkan loader library not available");
    }
    inst_ = sweep_vk::create_vk_instance(lib_.vkGetInstanceProcAddr);
    if (inst_ == nullptr) {
      throw std::runtime_error("Failed to create Vulkan 1.1 instance");
    }

    auto load_i = [&](const char *name) -> sweep_vk::PFN_vkVoidFunction {
      return lib_.vkGetInstanceProcAddr(inst_, name);
    };
    fn_destroy_inst_ =
        reinterpret_cast<sweep_vk::PFN_vkDestroyInstance>(load_i("vkDestroyInstance"));
    fn_enum_pd_ = reinterpret_cast<sweep_vk::PFN_vkEnumeratePhysicalDevices>(
        load_i("vkEnumeratePhysicalDevices"));
    fn_get_pd_props_ = reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceProperties>(
        load_i("vkGetPhysicalDeviceProperties"));
    fn_get_pd_props2_ = reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceProperties2>(
        load_i("vkGetPhysicalDeviceProperties2"));
    fn_get_pd_feats_ = reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceFeatures>(
        load_i("vkGetPhysicalDeviceFeatures"));
    fn_get_pd_qfam_ =
        reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            load_i("vkGetPhysicalDeviceQueueFamilyProperties"));
    fn_get_pd_mem_ =
        reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceMemoryProperties>(
            load_i("vkGetPhysicalDeviceMemoryProperties"));
    fn_create_dev_ =
        reinterpret_cast<sweep_vk::PFN_vkCreateDevice>(load_i("vkCreateDevice"));
    fn_get_dev_proc_ =
        reinterpret_cast<sweep_vk::PFN_vkGetDeviceProcAddr>(load_i("vkGetDeviceProcAddr"));
    if (fn_enum_pd_ == nullptr || fn_create_dev_ == nullptr ||
        fn_get_dev_proc_ == nullptr) {
      if (fn_destroy_inst_ != nullptr) {
        fn_destroy_inst_(inst_, nullptr);
      }
      inst_ = nullptr;
      fn_destroy_inst_ = nullptr;
      throw std::runtime_error("Missing core Vulkan instance symbols");
    }
  }

  sweep_vk::VkLibrary &lib_;
  std::mutex mtx_;
  sweep_vk::VkInstance inst_ = nullptr;
  sweep_vk::PFN_vkDestroyInstance fn_destroy_inst_ = nullptr;
  sweep_vk::PFN_vkEnumeratePhysicalDevices fn_enum_pd_ = nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceProperties fn_get_pd_props_ = nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceProperties2 fn_get_pd_props2_ = nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceFeatures fn_get_pd_feats_ = nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties fn_get_pd_qfam_ = nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceMemoryProperties fn_get_pd_mem_ = nullptr;
  sweep_vk::PFN_vkCreateDevice fn_create_dev_ = nullptr;
  sweep_vk::PFN_vkGetDeviceProcAddr fn_get_dev_proc_ = nullptr;
  std::unordered_map<uint64_t, std::shared_ptr<VkDeviceContext>> contexts_;
};

struct GpuBuffer {
  const VkDeviceContext *ctx = nullptr;
  sweep_vk::VkBuffer buf = sweep_vk::kNullHandle;
  sweep_vk::VkDeviceMemory mem = sweep_vk::kNullHandle;
  sweep_vk::VkDeviceSize size = 0u;
  void *mapped = nullptr;
  bool host_visible = false;

  void release() {
    if (ctx == nullptr) return;
    if (mapped != nullptr && ctx->fn_unmap_mem != nullptr) {
      ctx->fn_unmap_mem(ctx->dev, mem);
      mapped = nullptr;
    }
    if (buf != sweep_vk::kNullHandle &&
        ctx->fn_destroy_buf != nullptr) {
      ctx->fn_destroy_buf(ctx->dev, buf, nullptr);
      buf = sweep_vk::kNullHandle;
    }
    if (mem != sweep_vk::kNullHandle &&
        ctx->fn_free_mem != nullptr) {
      ctx->fn_free_mem(ctx->dev, mem, nullptr);
      mem = sweep_vk::kNullHandle;
    }
    ctx = nullptr;
    size = 0u;
    host_visible = false;
  }

  ~GpuBuffer() { release(); }
  GpuBuffer() = default;
  GpuBuffer(const GpuBuffer &) = delete;
  GpuBuffer &operator=(const GpuBuffer &) = delete;
};

inline int find_mem_type(const sweep_vk::VkPhysicalDeviceMemoryProperties &mp,
                         uint32_t type_bits, uint32_t req_flags,
                         uint32_t pref_flags,
                         bool prefer_non_hv_fallback = false) {
  for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
        (mp.memoryTypes[i].propertyFlags & (req_flags | pref_flags)) ==
            (req_flags | pref_flags)) {
      return static_cast<int>(i);
    }
  }
  if (prefer_non_hv_fallback) {
    // Prefer pure DEVICE_LOCAL VRAM over small uncached BAR1 heaps.
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) != 0u &&
          (mp.memoryTypes[i].propertyFlags &
           (req_flags | sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
              req_flags) {
        return static_cast<int>(i);
      }
    }
  }
  for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
        (mp.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

inline sweep_vk::VkResult create_gpu_buffer(
    const VkDeviceContext &ctx, sweep_vk::VkDeviceSize bytes,
    sweep_vk::VkBufferUsageFlags usage, uint32_t req_mem_flags,
    uint32_t pref_mem_flags, bool map_it, GpuBuffer &out,
    bool require_cached_for_direct_map = false) {
  out.release();
  out.ctx = &ctx;
  out.size = std::max<sweep_vk::VkDeviceSize>(bytes, 64ull);

  sweep_vk::VkBufferCreateInfo bci{};
  bci.sType = sweep_vk::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.pNext = nullptr;
  bci.flags = 0u;
  bci.size = out.size;
  bci.usage = usage;
  bci.sharingMode = sweep_vk::VK_SHARING_MODE_EXCLUSIVE;
  bci.queueFamilyIndexCount = 0u;
  bci.pQueueFamilyIndices = nullptr;

  sweep_vk::VkResult r = ctx.fn_create_buf(ctx.dev, &bci, nullptr, &out.buf);
  if (r != sweep_vk::VK_SUCCESS) {
    out.release();
    return r;
  }

  sweep_vk::VkMemoryRequirements reqs{};
  ctx.fn_get_buf_reqs(ctx.dev, out.buf, &reqs);
  const int mt = find_mem_type(ctx.mem_props, reqs.memoryTypeBits,
                               req_mem_flags, pref_mem_flags,
                               require_cached_for_direct_map);
  if (mt < 0) {
    out.release();
    return sweep_vk::VK_ERROR_FEATURE_NOT_PRESENT;
  }

  sweep_vk::VkMemoryAllocateInfo mai{};
  mai.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.pNext = nullptr;
  mai.allocationSize = reqs.size;
  mai.memoryTypeIndex = static_cast<uint32_t>(mt);

  r = ctx.fn_alloc_mem(ctx.dev, &mai, nullptr, &out.mem);
  if (r != sweep_vk::VK_SUCCESS) {
    out.release();
    return r;
  }

  r = ctx.fn_bind_mem(ctx.dev, out.buf, out.mem, 0u);
  if (r != sweep_vk::VK_SUCCESS) {
    out.release();
    return r;
  }

  const uint32_t prop_flags = ctx.mem_props.memoryTypes[mt].propertyFlags;
  if (require_cached_for_direct_map) {
    constexpr uint32_t kCachedDirectFlags =
        sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        sweep_vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    out.host_visible =
        map_it && ((prop_flags & kCachedDirectFlags) == kCachedDirectFlags);
  } else {
    out.host_visible =
        (prop_flags & sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u;
  }
  if (map_it && out.host_visible) {
    r = ctx.fn_map_mem(ctx.dev, out.mem, 0u, out.size, 0u, &out.mapped);
    if (r != sweep_vk::VK_SUCCESS) {
      out.release();
      return r;
    }
  }
  return sweep_vk::VK_SUCCESS;
}

inline uint32_t feature_code_from_name(const std::string &fn) {
  if (fn == "mean") return 0u;
  if (fn == "var") return 1u;
  if (fn == "std") return 2u;
  if (fn == "min") return 3u;
  if (fn == "max") return 4u;
  if (fn == "rms") return 5u;
  if (fn == "abs_energy") return 6u;
  if (fn == "average_power") return 7u;
  if (fn == "auc") return 8u;
  if (fn == "auc_trapz") return 9u;
  if (fn == "zero_crossing") return 10u;
  if (fn == "burstiness") return 11u;
  if (fn == "moments") return 12u;
  if (fn == "skewness") return 13u;
  if (fn == "kurtosis") return 14u;
  if (fn == "centroid") return 15u;
  if (fn == "median") return 16u;
  if (fn == "mad") return 17u;
  if (fn == "median_abs_dev") return 18u;
  if (fn == "iqr") return 19u;
  if (fn == "entropy") return 20u;
  if (fn == "psd_raw") return 21u;
  if (fn == "spectrum_stats") return 22u;
  if (fn == "spectrum_auc") return 23u;
  if (fn == "spectrum_moments") return 24u;
  return 0xFFFFFFFFu;
}

inline void write_static_eq_block(std::vector<uint32_t> &sw,
                                  const EquationSpec &eq) {
  sw.push_back(static_cast<uint32_t>(eq.kind));
  sw.push_back(0u);
  for (size_t i = 0; i < 8u; ++i) {
    const double v = (i < eq.params.size()) ? eq.params[i] : 0.0;
    push_f64_words(sw, v);
  }
}

struct SubnetLayout {
  uint32_t H_cap = 1u;
  uint32_t mul_eq_off = 0xFFFFFFFFu;
  uint32_t st_hcv_off = 0xFFFFFFFFu;
  uint32_t st_sv_mask_off = 0u;
  uint32_t st_sv_lo_off = 0xFFFFFFFFu;
  uint32_t st_sv_hi_off = 0xFFFFFFFFu;
  uint32_t st_clamp_idx_off = 0xFFFFFFFFu;
  uint32_t st_clamp_val_off = 0xFFFFFFFFu;
  uint32_t st_rmap_off = 0xFFFFFFFFu;
  uint32_t st_inv_roi_off = 0xFFFFFFFFu;
  uint32_t st_roi_ptr_off = 0xFFFFFFFFu;
  uint32_t st_roi_vert_off = 0xFFFFFFFFu;
  uint32_t st_lc_off = 0xFFFFFFFFu;
  uint32_t st_nsig_off = 0xFFFFFFFFu;
  uint32_t stim_start_idx = 0u;

  // Per-row SimArena element counts (multiplied by B_stride to get word off)
  uint32_t x_off = 0u;
  uint32_t xi_off = 0u;
  uint32_t dx_off = 0u;
  uint32_t k2_off = 0u;
  uint32_t k3_off = 0u;
  uint32_t k4_off = 0u;
  uint32_t stim_dx_off = 0xFFFFFFFFu;
  uint32_t c_off = 0u;
  uint32_t c2_off = 0xFFFFFFFFu;
  uint32_t pre_c_off = 0xFFFFFFFFu;
  uint32_t post_c_off = 0xFFFFFFFFu;
  uint32_t p_off = 0u;
  uint32_t derived_off = 0xFFFFFFFFu;
  uint32_t stim_scale_off = 0u;
  uint32_t lc_val_off = 0xFFFFFFFFu;
  uint32_t ring_off = 0xFFFFFFFFu;
  uint32_t noise_off = 0xFFFFFFFFu;
  uint32_t nsig_w_off = 0xFFFFFFFFu;
  uint32_t noise_scale_off = 0xFFFFFFFFu;
  uint32_t ou_eta_off = 0xFFFFFFFFu;
  uint32_t philox_key_off = 0xFFFFFFFFu;
  uint32_t mt_state_off = 0xFFFFFFFFu;

  // Scratch pooled hist buffer in SimArena for hist_is_roi
  uint32_t roi_hist_tmp_off = 0xFFFFFFFFu;
  // Scratch src_xi_roi_buf for stage2 & src_is_roi
  uint32_t src_xi_roi_off = 0xFFFFFFFFu;
  // Scratch tgt_x_roi_buf for has_pre & tgt_state_is_roi (1 cvar * n_rois * n_modes)
  uint32_t tgt_x_roi_off = 0xFFFFFFFFu;

  bool has_sd_stim = false;
  bool noise_active = false;
  bool coloured = false;
  bool has_nsig_ov = false;
  bool has_noise_scale_ov = false;
  RngKind eff_rng_kind = RngKind::None;
  double E = 0.0;
  double sqrt_1_E2 = 0.0;
  double dt_sqrt_lambda = 0.0;
  double sqrt_dt = 0.0;
};

struct ProjLayout {
  uint32_t csc_off = 0xFFFFFFFFu;
  uint32_t indptr_off = 0u;
  uint32_t indices_off = 0u;
  uint32_t weights_off = 0u;
  uint32_t idelays_off = 0u;
  uint32_t lengths_off = 0xFFFFFFFFu;
  uint32_t mode_map_off = 0u;
  uint32_t ch_desc_off = 0u;

  uint32_t cfp_off = 0u;
  uint32_t scale_off = 0u;
  uint32_t cv_w_off = 0xFFFFFFFFu;
  uint32_t idelays_w_off = 0xFFFFFFFFu;
  uint32_t tmp_ps_c0_off = 0xFFFFFFFFu;
  uint32_t roi_c_off = 0xFFFFFFFFu;
  bool has_cv_ov = false;
  bool csr_row_is_roi = false;
  uint32_t cfp_stride_floats = 8u;
};

struct MonLayout {
  uint32_t voi_specs_off = 0u;
  uint32_t gather_off = 0xFFFFFFFFu;
  uint32_t mon_mat_off = 0xFFFFFFFFu;
  uint32_t bwp_off = 0xFFFFFFFFu;
  uint32_t roi_aux_off = 0xFFFFFFFFu;

  uint32_t mf_state_off = 0xFFFFFFFFu;
  uint32_t staging_off = 0xFFFFFFFFu;
  uint32_t out_mon_off = 0xFFFFFFFFu;

  // Sub-offsets within mf_state_off for ProjectionMon (relative to MonFeatArena 0)
  uint32_t proj_pkey_off = 0xFFFFFFFFu;
  uint32_t proj_mt_off = 0xFFFFFFFFu;
  uint32_t proj_eta_off = 0xFFFFFFFFu;
  uint32_t proj_obs_scale_off = 0xFFFFFFFFu;
  RngKind eff_obs_rng = RngKind::None;
  bool has_obs_scale_ov = false;

  uint32_t n_emit = 0u;
  uint32_t n_elem = 0u;
  uint32_t src_elems = 0u;
  bool is_point = false;
  bool is_window_avg = false;
  bool is_bold = false;
  bool is_bw = false;
  bool is_proj = false;
};

struct FeatEntryMeta {
  uint32_t fi = 0u;
  uint32_t fc = 0u;
  uint32_t param0 = 0u;
  uint32_t out_off = 0xFFFFFFFFu;
  uint32_t n_comp = 1u;
  uint32_t n_freq = 0u;
  bool is_psd_raw = false;
  bool is_multi_comp = false;
  bool on_gpu = true;
};

struct FeatSlotLayout {
  uint32_t mi = 0u;
  uint32_t n_series = 0u;
  uint32_t n_emit = 0u;
  int w_start = 0;
  int w_end = 0;
  uint32_t w_len = 0u;
  uint32_t n_freq = 0u;
  bool has_tier1 = false;
  bool has_order = false;
  uint32_t order_mask = 0u;
  bool has_welch = false;
  bool need_hybrid_host = false;
  double dt_samp = 1.0;

  uint32_t mf_online_off = 0xFFFFFFFFu;
  uint32_t mf_ts_off = 0xFFFFFFFFu;
  uint32_t mf_psd_off = 0xFFFFFFFFu;
  uint32_t mf_order_scratch_off = 0xFFFFFFFFu;
  uint32_t st_welch_off = 0xFFFFFFFFu;
  uint32_t feat_entry_base = 0xFFFFFFFFu;
  std::vector<FeatEntryMeta> entries;
};

struct ArenaPlan {
  std::vector<uint32_t> static_words;
  std::vector<SubnetLayout> subnets;
  std::vector<ProjLayout> projs;
  std::vector<MonLayout> mons;
  std::vector<FeatSlotLayout> fslots;

  uint32_t subnet_desc_off = 0u;
  uint32_t proj_desc_off = 0u;
  uint32_t stim_desc_off = 0u;
  uint32_t mon_desc_off = 0u;
  uint32_t feat_slot_desc_off = 0u;
  uint32_t n_total_stims = 0u;

  bool has_hybrid_host_feats = false;
  bool can_skip_zero_c = false;
  bool can_2step_csr = false;
  bool all_subnets_fused_heun = false;
  std::vector<uint8_t> subnet_can_fused_heun;
  std::vector<std::vector<uint8_t>> proj_ch_first_touch;

  // Given B_batch and B_stride (multiple of 16 >= B_batch), computes exact
  // word sizes and sets per-batch offsets on descriptor tables inside `static_words`.
  size_t sim_words_per_lane = 0u;   // elements strided by B_stride
  size_t mf_words_per_lane = 0u;    // elements strided by B_stride
  size_t mf_words_per_row = 0u;     // ts + psd + order_scratch per row in B_batch
  size_t out_words_per_row = 0u;    // traces + features per row in B_batch

  void build_static(const CompiledNetwork &net, const MonitorPlan &plan,
                    const SweepConfig &cfg,
                    const sweep_detail::SweepPrecomputed &pre) {
    const size_t n_sn = net.subnets.size();
    const size_t n_proj = net.projections.size();
    const size_t n_mon = plan.monitors.size();
    const size_t n_fslots =
        pre.unique_feature_names.empty() ? 0u : pre.feature_monitor_indices.size();

    n_total_stims = 0u;
    for (const CompiledSubnet &sn : net.subnets) {
      n_total_stims += static_cast<uint32_t>(sn.stimuli.size());
    }

    subnets.assign(n_sn, SubnetLayout{});
    projs.assign(n_proj, ProjLayout{});
    mons.assign(n_mon, MonLayout{});
    fslots.assign(n_fslots, FeatSlotLayout{});

    // Reserve descriptor header tables
    static_words.clear();
    subnet_desc_off = 0u;
    static_words.resize(n_sn * 64u, 0u);
    proj_desc_off = checked_u32(static_words.size(), "StaticArena proj_desc");
    static_words.resize(static_words.size() + n_proj * 32u, 0u);
    stim_desc_off = checked_u32(static_words.size(), "StaticArena stim_desc");
    static_words.resize(static_words.size() + n_total_stims * 32u, 0u);
    mon_desc_off = checked_u32(static_words.size(), "StaticArena mon_desc");
    static_words.resize(static_words.size() + n_mon * 48u, 0u);
    feat_slot_desc_off = checked_u32(static_words.size(), "StaticArena fs_desc");
    static_words.resize(static_words.size() + n_fslots * 24u, 0u);

    auto append_u32 = [&](const auto &vec) -> uint32_t {
      const uint32_t off = checked_u32(static_words.size(), "StaticArena");
      for (const auto &v : vec) {
        static_words.push_back(static_cast<uint32_t>(v));
      }
      return off;
    };
    auto append_f32 = [&](const std::vector<float> &vec) -> uint32_t {
      const uint32_t off = checked_u32(static_words.size(), "StaticArena");
      for (float v : vec) {
        static_words.push_back(f32_bits(v));
      }
      return off;
    };

    // Subnets & Stimuli static data
    uint32_t stim_cursor = 0u;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      SubnetLayout &sl = subnets[s];
      sl.H_cap = pre.eff_H_cap.empty() ? sn.H_cap : pre.eff_H_cap[s];
      sl.stim_start_idx = stim_cursor;

      sl.noise_active = (pre.subnet_noise_active[s] != 0u);
      sl.eff_rng_kind = pre.subnet_eff_rng_kind[s];
      sl.has_nsig_ov = (pre.subnet_has_nsig_ov[s] != 0u);
      sl.has_noise_scale_ov = (s < pre.subnet_noise_scale_ovs.size() &&
                               !pre.subnet_noise_scale_ovs[s].empty());
      sl.coloured = sl.noise_active && (sn.noise.ntau > 0.0);
      if (sl.noise_active) {
        if (sl.coloured) {
          sl.E = std::exp(-sn.dt / sn.noise.ntau);
          sl.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - sl.E * sl.E));
          sl.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
        } else {
          sl.sqrt_dt = std::sqrt(sn.dt);
        }
      }

      if (sl.noise_active && sn.noise.kind == NoiseKind::Multiplicative) {
        sl.mul_eq_off = checked_u32(static_words.size(), "mul_eq");
        write_static_eq_block(static_words, sn.noise.mul_equation);
      }

      if (!sn.hist_cvars.empty()) {
        sl.st_hcv_off = append_u32(sn.hist_cvars);
      }
      {
        std::vector<uint32_t> mask_u(static_cast<size_t>(sn.n_svar), 1u);
        for (int sv = 0; sv < sn.n_svar; ++sv) {
          if (static_cast<size_t>(sv) < sn.state_variable_mask.size()) {
            mask_u[static_cast<size_t>(sv)] =
                sn.state_variable_mask[static_cast<size_t>(sv)] ? 1u : 0u;
          }
        }
        sl.st_sv_mask_off = append_u32(mask_u);
      }
      if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar)) {
        sl.st_sv_lo_off = append_f32(sn.sv_lo);
      }
      if (sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
        sl.st_sv_hi_off = append_f32(sn.sv_hi);
      }
      if (!sn.clamp_idx.empty()) {
        sl.st_clamp_idx_off = append_u32(sn.clamp_idx);
        sl.st_clamp_val_off = append_f32(sn.clamp_val);
      }
      if (sn.has_surface_map && sn.n_rois > 0 && !sn.region_mapping.empty()) {
        sl.st_rmap_off = append_u32(sn.region_mapping);
        sl.st_inv_roi_off = append_f32(sn.inv_roi_counts);
        // Build ROI CSR vertex list
        std::vector<uint32_t> rptr(static_cast<size_t>(sn.n_rois) + 1u, 0u);
        for (int32_t rm : sn.region_mapping) {
          rptr[static_cast<size_t>(rm) + 1u] += 1u;
        }
        for (int r = 0; r < sn.n_rois; ++r) {
          rptr[static_cast<size_t>(r) + 1u] += rptr[static_cast<size_t>(r)];
        }
        std::vector<uint32_t> rvert(static_cast<size_t>(sn.n_nodes), 0u);
        std::vector<uint32_t> cur = rptr;
        for (int v = 0; v < sn.n_nodes; ++v) {
          const uint32_t rm = static_cast<uint32_t>(sn.region_mapping[static_cast<size_t>(v)]);
          rvert[cur[rm]++] = static_cast<uint32_t>(v);
        }
        sl.st_roi_ptr_off = append_u32(rptr);
        sl.st_roi_vert_off = append_u32(rvert);
      }

      if (sn.has_local_coupling) {
        const uint32_t n_src = static_cast<uint32_t>(sn.lc_sources.size());
        const uint32_t n_rows = static_cast<uint32_t>(sn.n_nodes);
        sl.st_lc_off = checked_u32(static_words.size(), "st_lc");
        static_words.resize(sl.st_lc_off + 7u, 0u);
        const uint32_t indptr_o = append_u32(sn.lc_indptr);
        const uint32_t indices_o = append_u32(sn.lc_indices);
        const uint32_t weights_o = append_f32(sn.lc_weights);
        const uint32_t src_terms_o = checked_u32(static_words.size(), "lc_terms");
        for (const LocalSourceTerm &st : sn.lc_sources) {
          static_words.push_back(static_cast<uint32_t>(st.kind));
          static_words.push_back(static_cast<uint32_t>(st.svar_a));
          static_words.push_back(
              st.svar_b >= 0 ? static_cast<uint32_t>(st.svar_b) : 0u);
        }
        static_words[sl.st_lc_off + 0u] = n_src;
        static_words[sl.st_lc_off + 1u] =
            static_cast<uint32_t>(sn.n_lc_channels);
        static_words[sl.st_lc_off + 2u] = n_rows;
        static_words[sl.st_lc_off + 3u] = indptr_o;
        static_words[sl.st_lc_off + 4u] = indices_o;
        static_words[sl.st_lc_off + 5u] = weights_o;
        static_words[sl.st_lc_off + 6u] = src_terms_o;
      }

      if (sl.noise_active) {
        const size_t expected_nsig =
            static_cast<size_t>(sn.n_svar) * static_cast<size_t>(sn.n_nodes) *
            static_cast<size_t>(sn.n_modes);
        if (sn.noise.nsig_full.size() == expected_nsig) {
          sl.st_nsig_off = append_f32(sn.noise.nsig_full);
        } else {
          std::vector<float> z(expected_nsig, 0.0f);
          sl.st_nsig_off = append_f32(z);
        }
      }

      for (size_t st_local = 0; st_local < sn.stimuli.size(); ++st_local) {
        const CompiledStim &st = sn.stimuli[st_local];
        if (st.target == StimTarget::StateDerivative) {
          sl.has_sd_stim = true;
        }
        const uint32_t st_off = stim_desc_off + stim_cursor * 32u;
        const uint32_t targets_o =
            st.target_indices.empty() ? 0xFFFFFFFFu
                                      : append_u32(st.target_indices);
        const uint32_t spatial_o =
            st.spatial_weights.empty() ? 0xFFFFFFFFu
                                       : append_f32(st.spatial_weights);
        const uint32_t temporal_o =
            st.discrete_temporal.empty() ? 0xFFFFFFFFu
                                         : append_f32(st.discrete_temporal);
        uint32_t eq_p_o = 0xFFFFFFFFu;
        if (st.use_analytic_temporal) {
          static_words.resize(align2(checked_u32(static_words.size(), "st_eq")),
                              0u);
          eq_p_o = checked_u32(static_words.size(), "st_eq");
          for (size_t k = 0; k < 8u; ++k) {
            const double pv =
                (k < st.temporal_eq.params.size()) ? st.temporal_eq.params[k] : 0.0;
            push_f64_words(static_words, pv);
          }
        }
        static_words[st_off + 0u] = static_cast<uint32_t>(s);
        static_words[st_off + 1u] = static_cast<uint32_t>(st.target);
        static_words[st_off + 2u] = static_cast<uint32_t>(st.temporal_eq.kind);
        static_words[st_off + 3u] = st.continuous_time ? 1u : 0u;
        static_words[st_off + 4u] = st.use_analytic_temporal ? 1u : 0u;
        static_words[st_off + 5u] =
            static_cast<uint32_t>(st.target_indices.size());
        static_words[st_off + 6u] =
            static_cast<uint32_t>(st.discrete_temporal.size());
        static_words[st_off + 7u] = static_cast<uint32_t>(sn.n_nodes);
        write_f64_words(&static_words[st_off + 8u], st.stim_t0);
        write_f64_words(&static_words[st_off + 10u], st.stim_dt);
        static_words[st_off + 12u] =
            static_cast<uint32_t>(st.discrete_step_offset & 0xFFFFFFFFull);
        static_words[st_off + 13u] =
            static_cast<uint32_t>(st.discrete_step_offset >> 32);
        static_words[st_off + 14u] = targets_o;
        static_words[st_off + 15u] = spatial_o;
        static_words[st_off + 16u] = temporal_o;
        static_words[st_off + 17u] = eq_p_o;
        static_words[st_off + 18u] = static_cast<uint32_t>(st_local);
        ++stim_cursor;
      }
    }

    // Projections static data
    for (size_t pi = 0; pi < n_proj; ++pi) {
      const CompiledProjection &p = net.projections[pi];
      const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
      ProjLayout &pl = projs[pi];
      pl.has_cv_ov =
          (pi < pre.proj_cv_ovs.size() && !pre.proj_cv_ovs[pi].empty());
      pl.csr_row_is_roi = (p.csr_row_space == SpaceKind::RoiPooled);
      pl.cfp_stride_floats = static_cast<uint32_t>(
          std::max<size_t>(8u, p.coupling_params.size()));

      pl.indptr_off = append_u32(p.indptr);
      pl.indices_off = append_u32(p.indices);
      pl.weights_off = append_f32(p.weights);
      pl.idelays_off = append_u32(p.idelays);
      if (!p.lengths.empty()) {
        pl.lengths_off = append_f32(p.lengths);
      }
      pl.mode_map_off = append_f32(p.mode_map);

      pl.ch_desc_off = checked_u32(static_words.size(), "ch_desc");
      for (const CompiledChannel &ch : p.channels) {
        const uint32_t slot0 =
            ch.hist_cvar_slots.empty()
                ? 0u
                : static_cast<uint32_t>(ch.hist_cvar_slots[0]);
        const uint32_t slot1 =
            (ch.hist_cvar_slots.size() >= 2u)
                ? static_cast<uint32_t>(ch.hist_cvar_slots[1])
                : 0xFFFFFFFFu;
        const uint32_t raw_sv0 =
            ch.src_cvars.empty() ? 0u : static_cast<uint32_t>(ch.src_cvars[0]);
        const uint32_t raw_sv1 =
            (ch.src_cvars.size() >= 2u)
                ? static_cast<uint32_t>(ch.src_cvars[1])
                : 0u;
        static_words.push_back(slot0);
        static_words.push_back(slot1);
        static_words.push_back(static_cast<uint32_t>(ch.tgt_cvar));
        static_words.push_back(ch.tgt_state_cvar >= 0
                                   ? static_cast<uint32_t>(ch.tgt_state_cvar)
                                   : 0u);
        static_words.push_back(f32_bits(ch.target_scale));
        static_words.push_back(raw_sv0);
        static_words.push_back(raw_sv1);
        static_words.push_back(0u);
      }

      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const uint32_t N = static_cast<uint32_t>(p.n_csr_rows);
        const uint32_t nnz =
            p.indptr.empty() ? 0u : static_cast<uint32_t>(p.indptr.back());
        std::vector<uint32_t> csc_indptr(static_cast<size_t>(N) + 1u, 0u);
        for (uint32_t nz = 0u; nz < nnz; ++nz) {
          const uint32_t col = static_cast<uint32_t>(p.indices[nz]);
          if (col < N) csc_indptr[col + 1u] += 1u;
        }
        for (uint32_t j = 0u; j < N; ++j) {
          csc_indptr[j + 1u] += csc_indptr[j];
        }
        std::vector<uint32_t> csc_rows(nnz, 0u);
        std::vector<float> csc_weights(nnz, 0.0f);
        std::vector<uint32_t> csc_orig_nz(nnz, 0u);
        std::vector<uint32_t> diag_nz(N, 0xFFFFFFFFu);
        std::vector<uint32_t> col0_nz(N, 0xFFFFFFFFu);
        std::vector<uint32_t> cur = csc_indptr;
        for (uint32_t i = 0u; i < N; ++i) {
          const uint32_t eb = static_cast<uint32_t>(p.indptr[i]);
          const uint32_t ee = static_cast<uint32_t>(p.indptr[i + 1u]);
          for (uint32_t nz = eb; nz < ee; ++nz) {
            const uint32_t col = static_cast<uint32_t>(p.indices[nz]);
            if (col < N) {
              const uint32_t pos = cur[col]++;
              csc_rows[pos] = i;
              csc_weights[pos] = p.weights[nz];
              csc_orig_nz[pos] = nz;
            }
            if (col == i && diag_nz[i] == 0xFFFFFFFFu) {
              diag_nz[i] = nz;
            }
            if (col == 0u && col0_nz[i] == 0xFFFFFFFFu) {
              col0_nz[i] = nz;
            }
          }
        }
        pl.csc_off = checked_u32(static_words.size(), "csc_hdr");
        static_words.resize(pl.csc_off + 6u, 0u);
        static_words[pl.csc_off + 0u] = append_u32(csc_indptr);
        static_words[pl.csc_off + 1u] = append_u32(csc_rows);
        static_words[pl.csc_off + 2u] = append_f32(csc_weights);
        static_words[pl.csc_off + 3u] = append_u32(csc_orig_nz);
        static_words[pl.csc_off + 4u] = append_u32(diag_nz);
        static_words[pl.csc_off + 5u] = append_u32(col0_nz);
      }

      const uint32_t po = proj_desc_off + static_cast<uint32_t>(pi) * 32u;
      static_words[po + 0u] = static_cast<uint32_t>(p.src_subnet);
      static_words[po + 1u] = static_cast<uint32_t>(p.tgt_subnet);
      static_words[po + 2u] = static_cast<uint32_t>(p.n_csr_rows);
      static_words[po + 3u] = static_cast<uint32_t>(p.coupling_kind);
      static_words[po + 4u] = static_cast<uint32_t>(p.delay_interp);
      static_words[po + 5u] = p.has_pre ? 1u : 0u;
      static_words[po + 6u] = p.is_intra ? 1u : 0u;
      static_words[po + 7u] = pl.csr_row_is_roi ? 1u : 0u;
      static_words[po + 8u] =
          (src.hist_space == SpaceKind::RoiPooled) ? 1u : 0u;
      static_words[po + 9u] =
          (p.tgt_state_space == SpaceKind::RoiPooled) ? 1u : 0u;
      static_words[po + 10u] = static_cast<uint32_t>(p.channels.size());
      static_words[po + 11u] = pl.has_cv_ov ? 1u : 0u;
      static_words[po + 12u] = f32_bits(p.cv);
      static_words[po + 13u] = pl.cfp_stride_floats;
      static_words[po + 14u] =
          p.indptr.empty() ? 0u : static_cast<uint32_t>(p.indptr.back());
      static_words[po + 15u] = pl.csc_off;
      static_words[po + 16u] = pl.indptr_off;
      static_words[po + 17u] = pl.indices_off;
      static_words[po + 18u] = pl.weights_off;
      static_words[po + 19u] = pl.idelays_off;
      static_words[po + 20u] = pl.lengths_off;
      static_words[po + 21u] = pl.mode_map_off;
      static_words[po + 22u] = pl.ch_desc_off;
      static_words[po + 28u] = static_cast<uint32_t>(src.hist_n_nodes);
    }

    // Fast-path eligibility & first-writer tracking for ZeroCoupling elimination,
    // 2-step CSR retrieval, and fused Heun+Model dispatch on GPU.
    {
      bool no_c_stim = true;
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net.subnets[s];
        for (const CompiledStim &st : sn.stimuli) {
          if (st.target == StimTarget::CouplingSlot &&
              !st.target_indices.empty()) {
            no_c_stim = false;
            break;
          }
        }
        if (!no_c_stim) break;
      }

      bool all_proj_csr_ok = true;
      bool all_proj_2step_ok = true;
      for (size_t pi = 0; pi < n_proj; ++pi) {
        const CompiledProjection &p = net.projections[pi];
        const ProjLayout &pl = projs[pi];
        const bool is_presig =
            (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic ||
             p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic);
        if (is_presig || pl.csr_row_is_roi) {
          all_proj_csr_ok = false;
        }
        const bool p2_ok =
            (pi < pre.proj_can_2step.size() && pre.proj_can_2step[pi] != 0u) &&
            !pl.has_cv_ov && (p.delay_interp == DelayInterp::Nearest) &&
            !pl.csr_row_is_roi;
        if (!p2_ok) all_proj_2step_ok = false;
      }

      can_skip_zero_c =
          !pre.disable_fastpath &&
          (net.coupling_schedule == CouplingStageMode::OncePerStep) &&
          !pre.has_pre_step_afferent_mon && !pre.has_post_step_afferent_mon &&
          no_c_stim && all_proj_csr_ok;

      can_2step_csr = can_skip_zero_c && pre.net_can_2step_csr && all_proj_2step_ok;

      subnet_can_fused_heun.assign(n_sn, 0u);
      all_subnets_fused_heun = (n_sn > 0u);
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net.subnets[s];
        const SubnetLayout &sl = subnets[s];
        const bool vk_noise_ok =
            !sl.noise_active ||
            (sn.noise.kind == NoiseKind::Additive &&
             sl.eff_rng_kind == RngKind::Philox4x32 &&
             !sl.has_nsig_ov && !sl.has_noise_scale_ov);
        const bool fused_ok =
            (s < pre.subnet_can_fused_heun.size() &&
             pre.subnet_can_fused_heun[s] != 0u) &&
            vk_noise_ok;
        subnet_can_fused_heun[s] = fused_ok ? 1u : 0u;
        if (!fused_ok) all_subnets_fused_heun = false;
      }

      proj_ch_first_touch.resize(n_proj);
      std::vector<std::vector<uint8_t>> cvar_seen(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        cvar_seen[s].assign(
            static_cast<size_t>(std::max(0, net.subnets[s].n_cvar)), 0u);
      }
      for (size_t pi = 0; pi < n_proj; ++pi) {
        const CompiledProjection &p = net.projections[pi];
        const size_t tgt_s = static_cast<size_t>(p.tgt_subnet);
        proj_ch_first_touch[pi].assign(p.channels.size(), 0u);
        for (size_t ch = 0; ch < p.channels.size(); ++ch) {
          const int tcv = p.channels[ch].tgt_cvar;
          if (tgt_s < cvar_seen.size() && tcv >= 0 &&
              static_cast<size_t>(tcv) < cvar_seen[tgt_s].size() &&
              cvar_seen[tgt_s][static_cast<size_t>(tcv)] == 0u) {
            cvar_seen[tgt_s][static_cast<size_t>(tcv)] = 1u;
            proj_ch_first_touch[pi][ch] = 1u;
          }
        }
      }
    }

    // Monitors static data
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      MonLayout &ml = mons[mi];
      ml.n_emit = static_cast<uint32_t>(pre.mon_n_emit[mi]);
      ml.n_elem = static_cast<uint32_t>(cm.n_voi) *
                  static_cast<uint32_t>(cm.n_space) *
                  static_cast<uint32_t>(cm.n_out_modes);
      ml.src_elems = static_cast<uint32_t>(cm.n_voi) *
                     static_cast<uint32_t>(cm.src_n_nodes) *
                     static_cast<uint32_t>(cm.n_out_modes);

      const bool is_aff = detail::is_afferent_monitor(cm.kind);
      ml.is_bold = detail::is_bold_monitor(cm.kind);
      ml.is_bw = (cm.kind == MonitorKind::BalloonWindkessel);
      ml.is_proj = detail::is_projection_monitor(cm.kind);
      ml.is_point =
          (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
           cm.kind == MonitorKind::AfferentCoupling ||
           ((!ml.is_bold && !ml.is_bw && !ml.is_proj) &&
            cm.sample_mode == SampleMode::Point));
      ml.is_window_avg =
          (!ml.is_point && !ml.is_bold && !ml.is_bw && !ml.is_proj);

      const CompiledSubnet &ref_sn =
          net.subnets[static_cast<size_t>(cm.use_gather_map ? 0 : cm.subnet_idx)];
      ml.voi_specs_off = checked_u32(static_words.size(), "voi_specs");
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int idx = cm.voi_indices[static_cast<size_t>(vi)];
        if (is_aff) {
          static_words.push_back(0u);
          static_words.push_back(static_cast<uint32_t>(idx));
          static_words.push_back(0u);
        } else {
          const VoiTerm &vt = ref_sn.voi_specs[static_cast<size_t>(idx)];
          static_words.push_back(static_cast<uint32_t>(vt.op));
          static_words.push_back(static_cast<uint32_t>(vt.a));
          static_words.push_back(static_cast<uint32_t>(vt.b));
        }
      }

      if (cm.use_gather_map && !cm.gather_map.empty()) {
        std::vector<uint32_t> gbuf(cm.gather_map.size() * 2u, 0u);
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          gbuf[static_cast<size_t>(ge.global_node) * 2u + 0u] =
              static_cast<uint32_t>(ge.subnet_idx);
          gbuf[static_cast<size_t>(ge.global_node) * 2u + 1u] =
              static_cast<uint32_t>(ge.local_node);
        }
        ml.gather_off = append_u32(gbuf);
      }

      if (cm.kind == MonitorKind::SpatialAverage && !cm.spatial_mean.empty()) {
        ml.mon_mat_off = append_f32(cm.spatial_mean);
      } else if (ml.is_bold && !cm.hrf_kernel.empty()) {
        static_words.resize(align2(checked_u32(static_words.size(), "hrf")), 0u);
        ml.mon_mat_off = checked_u32(static_words.size(), "hrf");
        for (double kv : cm.hrf_kernel) {
          push_f64_words(static_words, kv);
        }
      } else if (ml.is_proj && !cm.gain.empty()) {
        ml.mon_mat_off = append_f32(cm.gain);
      }

      if (cm.kind == MonitorKind::BoldRegionROI && cm.n_rois > 0 &&
          !cm.roi_mapping.empty()) {
        // [roi_map[src_nodes], inv_roi[n_space fp64], roi_ptr[n_space+1], roi_vert[src_nodes]]
        ml.roi_aux_off = append_u32(cm.roi_mapping);
        static_words.resize(align2(checked_u32(static_words.size(), "bold_roi")),
                            0u);
        // Wait: mon_hrf_bold.comp assumes tightly packed right after roi_mapping:
        // inv_off = roi_aux_off + src_nodes (NO alignment padding!)
        static_words.resize(ml.roi_aux_off +
                            static_cast<size_t>(cm.src_n_nodes));
        for (int r = 0; r < cm.n_rois; ++r) {
          push_f64_words(static_words, cm.inv_roi_counts[static_cast<size_t>(r)]);
        }
        std::vector<uint32_t> rptr(static_cast<size_t>(cm.n_rois) + 1u, 0u);
        for (int32_t rm : cm.roi_mapping) {
          rptr[static_cast<size_t>(rm) + 1u] += 1u;
        }
        for (int r = 0; r < cm.n_rois; ++r) {
          rptr[static_cast<size_t>(r) + 1u] += rptr[static_cast<size_t>(r)];
        }
        std::vector<uint32_t> rvert(static_cast<size_t>(cm.src_n_nodes), 0u);
        std::vector<uint32_t> cur = rptr;
        for (int v = 0; v < cm.src_n_nodes; ++v) {
          const uint32_t rm = static_cast<uint32_t>(cm.roi_mapping[static_cast<size_t>(v)]);
          rvert[cur[rm]++] = static_cast<uint32_t>(v);
        }
        (void)append_u32(rptr);
        (void)append_u32(rvert);
      } else if (ml.is_bw) {
        static_words.resize(align2(checked_u32(static_words.size(), "bwp")), 0u);
        ml.bwp_off = checked_u32(static_words.size(), "bwp");
        push_f64_words(static_words, cm.bw_params.signal_decay_s);
        push_f64_words(static_words, cm.bw_params.flow_feedback_s2);
        push_f64_words(static_words, cm.bw_params.transit_time_s);
        push_f64_words(static_words, cm.bw_params.grubb_exponent);
        push_f64_words(static_words, cm.bw_params.resting_extraction);
        push_f64_words(static_words, cm.bw_params.intravascular_ratio);
        push_f64_words(static_words, cm.bw_params.frequency_offset_hz);
        push_f64_words(static_words, cm.bw_params.relaxation_rate_per_s);
        push_f64_words(static_words, cm.bw_params.echo_time_s);
        push_f64_words(static_words, cm.bw_params.resting_blood_volume);
      } else if (ml.is_proj) {
        // [ref_vec_off, fin_mask_off, obs_nsig_off, obs_nsig_mode, obs_mul_eq_off]
        ml.roi_aux_off = checked_u32(static_words.size(), "proj_aux");
        static_words.resize(ml.roi_aux_off + 5u, 0xFFFFFFFFu);
        if (cm.kind == MonitorKind::EEG && cm.has_ref_vec &&
            !cm.ref_vec.empty()) {
          static_words[ml.roi_aux_off + 0u] = append_f32(cm.ref_vec);
          std::vector<uint32_t> fm_u(cm.finite_row_mask.size(), 0u);
          for (size_t k = 0; k < cm.finite_row_mask.size(); ++k) {
            fm_u[k] = cm.finite_row_mask[k] ? 1u : 0u;
          }
          static_words[ml.roi_aux_off + 1u] = append_u32(fm_u);
        }
        ml.has_obs_scale_ov = (mi < pre.mon_obsnoise_scale_ovs.size() &&
                               !pre.mon_obsnoise_scale_ovs[mi].empty());
        ml.eff_obs_rng = (cm.obsnoise.rng_kind != RngKind::None)
                             ? cm.obsnoise.rng_kind
                             : (ml.has_obs_scale_ov ? RngKind::Philox4x32
                                                    : RngKind::None);
        const bool has_obs = (cm.obsnoise.kind != NoiseKind::None &&
                              ml.eff_obs_rng != RngKind::None);
        uint32_t nsig_mode = 0u;
        uint32_t nsig_off = 0xFFFFFFFFu;
        uint32_t mul_off = 0xFFFFFFFFu;
        if (has_obs) {
          const size_t nsig_sz = cm.obsnoise.nsig.size();
          const size_t vs_elems = static_cast<size_t>(cm.n_voi) *
                                  static_cast<size_t>(cm.n_sensors);
          if (nsig_sz > 0u) {
            nsig_off = append_f32(cm.obsnoise.nsig);
            if (nsig_sz == 1u) {
              nsig_mode = 4u;
            } else if (nsig_sz == static_cast<size_t>(cm.n_sensors)) {
              nsig_mode = 1u;
            } else if (nsig_sz == static_cast<size_t>(cm.n_voi)) {
              nsig_mode = 2u;
            } else if (nsig_sz == vs_elems) {
              nsig_mode = 3u;
            }
          }
          if (cm.obsnoise.kind == NoiseKind::Multiplicative) {
            mul_off = checked_u32(static_words.size(), "proj_mul");
            write_static_eq_block(static_words, cm.obsnoise.mul_equation);
          }
        }
        static_words[ml.roi_aux_off + 2u] = nsig_off;
        static_words[ml.roi_aux_off + 3u] = nsig_mode;
        static_words[ml.roi_aux_off + 4u] = mul_off;
      }

      const uint32_t mo = mon_desc_off + static_cast<uint32_t>(mi) * 48u;
      static_words[mo + 0u] = static_cast<uint32_t>(cm.kind);
      static_words[mo + 1u] = static_cast<uint32_t>(cm.sample_mode);
      static_words[mo + 2u] = static_cast<uint32_t>(std::max(1, cm.istep));
      static_words[mo + 3u] = cm.cadence_K;
      static_words[mo + 4u] = cm.flush_partial_tail ? 1u : 0u;
      static_words[mo + 5u] = cm.post_step ? 1u : 0u;
      static_words[mo + 6u] = static_cast<uint32_t>(cm.n_voi);
      static_words[mo + 7u] = static_cast<uint32_t>(cm.n_space);
      static_words[mo + 8u] = static_cast<uint32_t>(cm.src_n_nodes);
      static_words[mo + 9u] = static_cast<uint32_t>(cm.n_out_modes);
      static_words[mo + 10u] = static_cast<uint32_t>(cm.mode_reduction);
      static_words[mo + 11u] = cm.use_gather_map ? 1u : 0u;
      static_words[mo + 12u] = static_cast<uint32_t>(cm.subnet_idx);
      static_words[mo + 13u] =
          static_cast<uint32_t>(std::max(1, cm.interim_istep));
      static_words[mo + 14u] = static_cast<uint32_t>(cm.hrf_kernel.size());
      static_words[mo + 15u] = cm.hrf_first_order ? 1u : 0u;
      static_words[mo + 16u] =
          static_cast<uint32_t>(std::max(1, cm.bw_drive_steps));
      static_words[mo + 17u] =
          static_cast<uint32_t>(std::max(1, cm.bw_bold_steps));
      static_words[mo + 18u] = static_cast<uint32_t>(cm.n_sensors);
      static_words[mo + 19u] = cm.has_ref_vec ? 1u : 0u;
      const bool obs_on = ml.is_proj && cm.obsnoise.kind != NoiseKind::None &&
                          ml.eff_obs_rng != RngKind::None;
      static_words[mo + 20u] = obs_on ? 1u : 0u;
      static_words[mo + 21u] = static_cast<uint32_t>(ml.eff_obs_rng);
      static_words[mo + 22u] = static_cast<uint32_t>(cm.obsnoise.kind);
      static_words[mo + 23u] = static_cast<uint32_t>(cm.src_n_modes);
      write_f64_words(&static_words[mo + 24u], cm.bw_drive_baseline);
      write_f64_words(&static_words[mo + 26u], cm.bw_drive_scale);
      write_f64_words(&static_words[mo + 28u], cm.hrf_k1_v0);
      static_words[mo + 30u] = ml.bwp_off;
      if (obs_on) {
        const bool obs_col = (cm.obsnoise.ntau > 0.0);
        const double E = obs_col ? std::exp(-cm.clock_dt / cm.obsnoise.ntau) : 0.0;
        const double s1e2 = obs_col ? std::sqrt(std::max(0.0, 1.0 - E * E)) : 0.0;
        const double dtsl =
            obs_col ? (cm.clock_dt * std::sqrt(1.0 / cm.obsnoise.ntau)) : 0.0;
        const double sqdt = obs_col ? 0.0 : std::sqrt(cm.clock_dt);
        write_f64_words(&static_words[mo + 31u], E);
        write_f64_words(&static_words[mo + 33u], s1e2);
        write_f64_words(&static_words[mo + 35u], dtsl);
        write_f64_words(&static_words[mo + 37u], sqdt);
      }
      static_words[mo + 39u] = ml.voi_specs_off;
      static_words[mo + 40u] = ml.gather_off;
      static_words[mo + 41u] = ml.mon_mat_off;
      static_words[mo + 43u] = ml.n_emit;
      static_words[mo + 46u] = ml.roi_aux_off;
      static_words[mo + 47u] = cfg.retain_traces ? 1u : 0u;
    }

    // Features static data
    has_hybrid_host_feats = false;
    for (size_t slot = 0; slot < n_fslots; ++slot) {
      const int fmi = pre.feature_monitor_indices[slot];
      const CompiledMonitor &fm = plan.monitors[static_cast<size_t>(fmi)];
      FeatSlotLayout &fsl = fslots[slot];
      fsl.mi = static_cast<uint32_t>(fmi);
      fsl.n_series = static_cast<uint32_t>(fm.n_voi) *
                     static_cast<uint32_t>(fm.n_space) *
                     static_cast<uint32_t>(fm.n_out_modes);
      fsl.n_emit = static_cast<uint32_t>(pre.mon_n_emit[static_cast<size_t>(fmi)]);
      fsl.w_start = pre.feat_mon_w_start[slot];
      fsl.w_end = pre.feat_mon_w_end[slot];
      fsl.w_len = static_cast<uint32_t>(pre.feat_mon_w_len[slot]);
      fsl.n_freq = static_cast<uint32_t>(pre.feat_mon_n_freq[slot]);
      fsl.dt_samp =
          (cfg.feature_params.fs > 0.0) ? (1.0 / cfg.feature_params.fs) : 1.0;

      const bool gpu_common_params_ok =
          !pre.has_windows &&
          (cfg.feature_params.burn_in_ms <= 0.0) &&
          (cfg.feature_params.spatial_reduction ==
           tvb::SpatialReduction::None);
      const bool gpu_welch_params_ok =
          (cfg.feature_params.welch_nperseg == 256) &&
          (cfg.feature_params.welch_noverlap < 0);

      for (size_t fi = 0; fi < pre.unique_feature_names.size(); ++fi) {
        const std::string &fn = pre.unique_feature_names[fi];
        FeatEntryMeta meta;
        meta.fi = static_cast<uint32_t>(fi);
        meta.fc = feature_code_from_name(fn);
        const bool is_welch_code = (meta.fc != 0xFFFFFFFFu && meta.fc > 20u);
        meta.on_gpu = gpu_common_params_ok &&
                      (!is_welch_code || gpu_welch_params_ok) &&
                      sweep_detail::is_vulkan_gpu_feature(fn) &&
                      (meta.fc != 0xFFFFFFFFu);
        if (!meta.on_gpu) {
          has_hybrid_host_feats = true;
          fsl.need_hybrid_host = true;
        }
        if (fn == "moments" || fn == "spectrum_moments") {
          meta.param0 = static_cast<uint32_t>(cfg.feature_params.order);
          meta.n_comp = meta.param0 + 1u;
          meta.is_multi_comp = true;
        } else if (fn == "spectrum_stats") {
          meta.n_comp = 3u;
          meta.is_multi_comp = true;
        } else if (fn == "psd_raw") {
          meta.n_freq = fsl.n_freq;
          meta.is_psd_raw = true;
        }
        if (meta.on_gpu) {
          if (meta.fc <= 15u) fsl.has_tier1 = true;
          else if (meta.fc <= 20u) {
            fsl.has_order = true;
            if (meta.fc == 16u) fsl.order_mask |= 1u;
            else if (meta.fc == 17u) fsl.order_mask |= 2u;
            else if (meta.fc == 18u) fsl.order_mask |= 4u;
            else if (meta.fc == 19u) fsl.order_mask |= 8u;
            else if (meta.fc == 20u) fsl.order_mask |= 16u;
          } else {
            fsl.has_welch = true;
          }
        }
        fsl.entries.push_back(meta);
      }

      if (fsl.has_welch && fsl.w_len > 0u) {
        tvb::detail::WelchPlan wp;
        wp.init(static_cast<int>(fsl.w_len), cfg.feature_params.fs);
        const uint32_t M = static_cast<uint32_t>(wp.nperseg);
        const uint32_t L = static_cast<uint32_t>(wp.dft.L);
        const bool is_pow2 = wp.dft.is_pow2;
        uint32_t n_seg = 0u;
        for (int st = 0; st + wp.nperseg <= static_cast<int>(fsl.w_len);
             st += wp.step) {
          ++n_seg;
        }
        fsl.st_welch_off = checked_u32(static_words.size(), "st_welch");
        static_words.push_back(M);
        static_words.push_back(L);
        static_words.push_back(is_pow2 ? 1u : 0u);
        static_words.push_back(n_seg);
        static_words.push_back(static_cast<uint32_t>(wp.step));
        static_words.push_back(static_cast<uint32_t>(wp.n_freq));
        for (double wv : wp.win) push_f64_words(static_words, wv);
        const uint32_t nf = static_cast<uint32_t>(wp.n_freq);
        const uint32_t last_two = ((M & 1u) == 0u) ? (nf - 1u) : nf;
        push_f64_words(static_words, wp.scale);
        for (uint32_t k = 1u; k < last_two; ++k) {
          push_f64_words(static_words, 2.0 * wp.scale);
        }
        if ((M & 1u) == 0u && nf > 1u) {
          push_f64_words(static_words, wp.scale);
        }
        for (double tr : wp.dft.fft.tw_re) push_f64_words(static_words, tr);
        for (double ti : wp.dft.fft.tw_im) push_f64_words(static_words, ti);
        if (!is_pow2) {
          for (double cr : wp.dft.chirp_re) push_f64_words(static_words, cr);
          for (double ci : wp.dft.chirp_im) push_f64_words(static_words, ci);
          for (double br : wp.dft.B_re) push_f64_words(static_words, br);
          for (double bi : wp.dft.B_im) push_f64_words(static_words, bi);
        }
        for (double fr : wp.freqs) push_f64_words(static_words, fr);
      }

      fsl.feat_entry_base = checked_u32(static_words.size(), "feat_entries");
      static_words.resize(fsl.feat_entry_base + fsl.entries.size() * 4u, 0u);
      for (size_t ei = 0; ei < fsl.entries.size(); ++ei) {
        static_words[fsl.feat_entry_base + ei * 4u + 0u] = fsl.entries[ei].fc;
        static_words[fsl.feat_entry_base + ei * 4u + 2u] =
            fsl.entries[ei].param0;
        static_words[fsl.feat_entry_base + ei * 4u + 3u] =
            fsl.entries[ei].on_gpu ? 1u : 0u;
      }

      const uint32_t fo = feat_slot_desc_off + static_cast<uint32_t>(slot) * 24u;
      static_words[fo + 0u] = fsl.mi;
      static_words[fo + 1u] = fsl.n_series;
      static_words[fo + 2u] = fsl.w_len;
      static_words[fo + 3u] = cfg.retain_traces ? 1u : 0u;
      static_words[fo + 4u] = fsl.has_tier1 ? 1u : 0u;
      static_words[fo + 5u] = fsl.has_order ? 1u : 0u;
      static_words[fo + 6u] = fsl.order_mask;
      static_words[fo + 7u] = fsl.has_welch ? 1u : 0u;
      static_words[fo + 8u] =
          static_cast<uint32_t>(std::max(1, cfg.feature_params.bins));
      static_words[fo + 9u] =
          static_cast<uint32_t>(std::max(0, cfg.feature_params.order));
      static_words[fo + 10u] = fsl.n_freq;
      static_words[fo + 11u] = static_cast<uint32_t>(fsl.w_start);
      static_words[fo + 12u] = static_cast<uint32_t>(fsl.w_end);
      static_words[fo + 15u] = fsl.st_welch_off;
      write_f64_words(&static_words[fo + 17u], fsl.dt_samp);
      static_words[fo + 20u] = fsl.feat_entry_base;
      static_words[fo + 21u] = static_cast<uint32_t>(fsl.entries.size());
    }

    // Compute per-lane unit counts for SimArena & MonFeatArena sizing estimation
    sim_words_per_lane = 0u;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = subnets[s];
      const size_t nm = static_cast<size_t>(sn.n_nodes) *
                        static_cast<size_t>(sn.n_modes);
      const size_t hnm = static_cast<size_t>(sn.hist_n_nodes) *
                         static_cast<size_t>(sn.n_modes);
      const size_t state_el = static_cast<size_t>(sn.n_svar) * nm;
      const size_t c_el = static_cast<size_t>(sn.n_cvar) * nm;
      const size_t p_el =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_parm);
      sim_words_per_lane += state_el * 4u;  // x, xi, dx, k2
      if (sn.integrator == IntegratorKind::RK4) sim_words_per_lane += state_el * 2u;
      if (sl.has_sd_stim) sim_words_per_lane += state_el;
      sim_words_per_lane += c_el;
      if (can_2step_csr) sim_words_per_lane += c_el;
      if (pre.has_pre_step_afferent_mon) sim_words_per_lane += c_el;
      if (pre.has_post_step_afferent_mon) sim_words_per_lane += c_el;
      sim_words_per_lane += p_el;
      if (pre.subnet_has_derived[s]) {
        sim_words_per_lane += static_cast<size_t>(pre.subnet_derived_size[s]);
      }
      sim_words_per_lane += sn.stimuli.size();
      if (sn.has_local_coupling) {
        const size_t n_lc = std::max(sn.lc_sources.size(),
                                     static_cast<size_t>(sn.n_lc_channels));
        sim_words_per_lane += n_lc * nm;
      }
      if (!sn.hist_cvars.empty()) {
        sim_words_per_lane += sn.hist_cvars.size() * sl.H_cap * hnm;
        if (sn.hist_space == SpaceKind::RoiPooled) {
          sim_words_per_lane += sn.hist_cvars.size() * hnm;  // roi_hist_tmp
          if (net.coupling_schedule == CouplingStageMode::PerStage) {
            sim_words_per_lane += sn.hist_cvars.size() * hnm;  // src_xi_roi
          }
        }
      }
      if (sn.has_surface_map && sn.n_rois > 0) {
        sim_words_per_lane += static_cast<size_t>(sn.n_rois) *
                              static_cast<size_t>(sn.n_modes);  // tgt_x_roi
      }
      if (sl.noise_active) {
        sim_words_per_lane += state_el;
        if (sl.has_nsig_ov) sim_words_per_lane += state_el;
        if (sl.has_noise_scale_ov) sim_words_per_lane += 1u;
        if (sl.coloured) {
          sim_words_per_lane +=
              static_cast<size_t>(sn.n_int_svar) * nm * 2u;
        }
        if (sl.eff_rng_kind == RngKind::Philox4x32) sim_words_per_lane += 2u;
        else if (sl.eff_rng_kind == RngKind::NumPyMT19937) {
          sim_words_per_lane += 628u;
        }
      }
    }
    for (size_t pi = 0; pi < n_proj; ++pi) {
      const CompiledProjection &p = net.projections[pi];
      const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
      const CompiledSubnet &tgt = net.subnets[static_cast<size_t>(p.tgt_subnet)];
      const ProjLayout &pl = projs[pi];
      sim_words_per_lane += pl.cfp_stride_floats + 1u;
      if (pl.has_cv_ov) {
        sim_words_per_lane +=
            1u + (p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back()));
      }
      if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
        sim_words_per_lane += static_cast<size_t>(src.n_modes);
      } else if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        sim_words_per_lane += static_cast<size_t>(p.n_csr_rows);
      }
      if (pl.csr_row_is_roi) {
        sim_words_per_lane += p.channels.size() *
                              static_cast<size_t>(p.n_csr_rows) *
                              static_cast<size_t>(tgt.n_modes);
      }
    }

    mf_words_per_lane = 0u;
    mf_words_per_row = 0u;
    out_words_per_row = 1u;  // had_non_finite
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      const MonLayout &ml = mons[mi];
      const bool is_feat_mon = !pre.unique_feature_names.empty() &&
                               !pre.mon_to_feat_slots[mi].empty();
      if (is_feat_mon) mf_words_per_lane += ml.n_elem;
      if (ml.is_window_avg) {
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          mf_words_per_lane +=
              static_cast<size_t>(std::max(1, cm.istep)) * ml.n_elem;
        } else {
          mf_words_per_lane += ml.n_elem * 2u;
        }
      } else if (ml.is_bold) {
        mf_words_per_lane +=
            (static_cast<size_t>(std::max(1, cm.interim_istep)) +
             cm.hrf_kernel.size() + 1u) *
            ml.src_elems * 2u;
      } else if (ml.is_bw) {
        mf_words_per_lane += 12u * static_cast<size_t>(cm.n_space) + 1u;
      } else if (ml.is_proj) {
        const size_t vs = static_cast<size_t>(cm.n_voi) *
                          static_cast<size_t>(cm.n_sensors);
        mf_words_per_lane += vs * 6u + 630u + (ml.has_obs_scale_ov ? 1u : 0u);
      }
      if (cfg.retain_traces) {
        out_words_per_row +=
            static_cast<size_t>(ml.n_emit) * static_cast<size_t>(ml.n_elem);
      }
    }
    for (size_t slot = 0; slot < n_fslots; ++slot) {
      const FeatSlotLayout &fsl = fslots[slot];
      if (fsl.has_tier1) {
        mf_words_per_lane += 24u * fsl.n_series + fsl.n_series;
      }
      if (fsl.has_order || fsl.has_welch || fsl.need_hybrid_host) {
        mf_words_per_row += static_cast<size_t>(fsl.n_series) *
                            static_cast<size_t>(fsl.w_len);
      }
      if (fsl.has_order && fsl.w_len > 0u) {
        mf_words_per_row += static_cast<size_t>(fsl.n_series) *
                            (static_cast<size_t>(fsl.w_len) * 2u +
                             static_cast<size_t>(std::max(1, cfg.feature_params.bins)));
      }
      if (fsl.has_welch && fsl.w_len > 0u) {
        mf_words_per_row += static_cast<size_t>(fsl.n_series) *
                            static_cast<size_t>(fsl.n_freq) * 2u;
      }
      for (const FeatEntryMeta &em : fsl.entries) {
        if (!em.on_gpu) continue;
        if (em.is_psd_raw) {
          out_words_per_row +=
              static_cast<size_t>(fsl.n_series) * em.n_freq * 2u;
        } else if (em.is_multi_comp) {
          out_words_per_row +=
              static_cast<size_t>(em.n_comp) * fsl.n_series * 2u;
        } else {
          out_words_per_row += static_cast<size_t>(fsl.n_series) * 2u;
        }
      }
    }
  }

  void layout_batch_arenas(const CompiledNetwork &net, const MonitorPlan &plan,
                           const SweepConfig &cfg,
                           const sweep_detail::SweepPrecomputed &pre,
                           uint32_t B_batch, uint32_t B_stride,
                           size_t &sim_total_words, size_t &mf_total_words,
                           size_t &out_total_words,
                           size_t *mf_init_words_out = nullptr) {
    size_t sim_cur = 0u;
    auto alloc_sim_lane = [&](size_t elems_per_lane) -> uint32_t {
      if (elems_per_lane == 0u) return 0xFFFFFFFFu;
      sim_cur = checked_add_sz(sim_cur, 1u, "SimArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(sim_cur, "SimArena");
      const size_t span =
          checked_mul_sz(elems_per_lane, static_cast<size_t>(B_stride), "SimArena");
      sim_cur = checked_add_sz(sim_cur, span, "SimArena");
      return off;
    };

    for (size_t s = 0; s < net.subnets.size(); ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      SubnetLayout &sl = subnets[s];
      const size_t nm = static_cast<size_t>(sn.n_nodes) *
                        static_cast<size_t>(sn.n_modes);
      const size_t hnm = static_cast<size_t>(sn.hist_n_nodes) *
                         static_cast<size_t>(sn.n_modes);
      const size_t state_el = static_cast<size_t>(sn.n_svar) * nm;
      const size_t c_el = static_cast<size_t>(sn.n_cvar) * nm;
      const size_t p_el =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_parm);

      sl.x_off = alloc_sim_lane(state_el);
      sl.xi_off = alloc_sim_lane(state_el);
      sl.dx_off = alloc_sim_lane(state_el);
      sl.k2_off = alloc_sim_lane(state_el);
      sl.k3_off = (sn.integrator == IntegratorKind::RK4)
                      ? alloc_sim_lane(state_el)
                      : 0xFFFFFFFFu;
      sl.k4_off = (sn.integrator == IntegratorKind::RK4)
                      ? alloc_sim_lane(state_el)
                      : 0xFFFFFFFFu;
      sl.stim_dx_off = sl.has_sd_stim ? alloc_sim_lane(state_el) : 0xFFFFFFFFu;
      sl.c_off = alloc_sim_lane(c_el);
      sl.c2_off = can_2step_csr ? alloc_sim_lane(c_el) : 0xFFFFFFFFu;
      sl.pre_c_off = pre.has_pre_step_afferent_mon ? alloc_sim_lane(c_el) : 0xFFFFFFFFu;
      sl.post_c_off = pre.has_post_step_afferent_mon ? alloc_sim_lane(c_el) : 0xFFFFFFFFu;
      sl.p_off = alloc_sim_lane(p_el);
      sl.derived_off = pre.subnet_has_derived[s]
                           ? alloc_sim_lane(static_cast<size_t>(pre.subnet_derived_size[s]))
                           : 0xFFFFFFFFu;
      sl.stim_scale_off = alloc_sim_lane(sn.stimuli.size());
      sl.lc_val_off = sn.has_local_coupling
                          ? alloc_sim_lane(
                                std::max(sn.lc_sources.size(),
                                         static_cast<size_t>(sn.n_lc_channels)) *
                                nm)
                          : 0xFFFFFFFFu;
      sl.ring_off = !sn.hist_cvars.empty()
                        ? alloc_sim_lane(sn.hist_cvars.size() * sl.H_cap * hnm)
                        : 0xFFFFFFFFu;
      sl.roi_hist_tmp_off = (!sn.hist_cvars.empty() &&
                             sn.hist_space == SpaceKind::RoiPooled)
                                ? alloc_sim_lane(sn.hist_cvars.size() * hnm)
                                : 0xFFFFFFFFu;
      sl.src_xi_roi_off = (!sn.hist_cvars.empty() &&
                           sn.hist_space == SpaceKind::RoiPooled &&
                           net.coupling_schedule == CouplingStageMode::PerStage)
                              ? alloc_sim_lane(sn.hist_cvars.size() * hnm)
                              : 0xFFFFFFFFu;
      sl.tgt_x_roi_off = (sn.has_surface_map && sn.n_rois > 0)
                             ? alloc_sim_lane(static_cast<size_t>(sn.n_rois) *
                                              static_cast<size_t>(sn.n_modes))
                             : 0xFFFFFFFFu;
      sl.noise_off = sl.noise_active ? alloc_sim_lane(state_el) : 0xFFFFFFFFu;
      sl.nsig_w_off = (sl.noise_active && sl.has_nsig_ov)
                          ? alloc_sim_lane(state_el)
                          : 0xFFFFFFFFu;
      sl.noise_scale_off = (sl.noise_active && sl.has_noise_scale_ov)
                               ? alloc_sim_lane(1u)
                               : 0xFFFFFFFFu;
      sl.ou_eta_off = sl.coloured
                          ? alloc_sim_lane(static_cast<size_t>(sn.n_int_svar) *
                                           nm * 2u)
                          : 0xFFFFFFFFu;
      sl.philox_key_off = (sl.noise_active &&
                           sl.eff_rng_kind == RngKind::Philox4x32)
                              ? alloc_sim_lane(2u)
                              : 0xFFFFFFFFu;
      sl.mt_state_off = (sl.noise_active &&
                         sl.eff_rng_kind == RngKind::NumPyMT19937)
                            ? alloc_sim_lane(628u)
                            : 0xFFFFFFFFu;

      const uint32_t so = subnet_desc_off + static_cast<uint32_t>(s) * 64u;
      static_words[so + 0u] = static_cast<uint32_t>(sn.n_svar);
      static_words[so + 1u] = static_cast<uint32_t>(sn.n_cvar);
      static_words[so + 2u] = static_cast<uint32_t>(sn.n_parm);
      static_words[so + 3u] = static_cast<uint32_t>(sn.n_nodes);
      static_words[so + 4u] = static_cast<uint32_t>(sn.n_modes);
      static_words[so + 5u] = static_cast<uint32_t>(sn.hist_n_nodes);
      static_words[so + 6u] = static_cast<uint32_t>(sn.n_rois);
      static_words[so + 7u] = sl.H_cap;
      static_words[so + 8u] = static_cast<uint32_t>(sn.hist_cvars.size());
      static_words[so + 9u] =
          (sn.hist_space == SpaceKind::RoiPooled) ? 1u : 0u;
      static_words[so + 10u] = static_cast<uint32_t>(sn.integrator);
      static_words[so + 11u] = sn.K;
      static_words[so + 12u] = static_cast<uint32_t>(sn.n_int_svar);
      static_words[so + 13u] =
          static_cast<uint32_t>(pre.subnet_derived_size[s]);
      static_words[so + 14u] = static_cast<uint32_t>(sn.n_lc_channels);
      static_words[so + 15u] = sn.has_local_coupling ? 1u : 0u;
      static_words[so + 16u] = static_cast<uint32_t>(sn.stimuli.size());
      static_words[so + 17u] = static_cast<uint32_t>(sn.noise.kind);
      static_words[so + 18u] = static_cast<uint32_t>(sl.eff_rng_kind);
      static_words[so + 19u] = sn.all_svars_integrated ? 1u : 0u;
      static_words[so + 20u] = static_cast<uint32_t>(sn.clamp_idx.size());
      static_words[so + 21u] = static_cast<uint32_t>(sn.model_id);
      static_words[so + 22u] = f32_bits(sn.dt_f32);
      write_f64_words(&static_words[so + 23u], sl.dt_sqrt_lambda);
      write_f64_words(&static_words[so + 25u], sl.E);
      write_f64_words(&static_words[so + 27u], sl.sqrt_1_E2);
      write_f64_words(&static_words[so + 29u], sl.sqrt_dt);
      static_words[so + 31u] = sl.mul_eq_off;
      static_words[so + 32u] = sl.st_hcv_off;
      static_words[so + 33u] = sl.st_sv_mask_off;
      static_words[so + 34u] = sl.st_sv_lo_off;
      static_words[so + 35u] = sl.st_sv_hi_off;
      static_words[so + 36u] = sl.st_clamp_idx_off;
      static_words[so + 37u] = sl.st_clamp_val_off;
      static_words[so + 38u] = sl.st_rmap_off;
      static_words[so + 39u] = sl.st_inv_roi_off;
      static_words[so + 40u] = sl.st_roi_ptr_off;
      static_words[so + 41u] = sl.st_roi_vert_off;
      static_words[so + 42u] = sl.st_lc_off;
      static_words[so + 43u] = sl.st_nsig_off;
      static_words[so + 44u] = sl.stim_start_idx;
      static_words[so + 45u] = sl.x_off;
      static_words[so + 46u] = sl.xi_off;
      static_words[so + 47u] = sl.dx_off;
      static_words[so + 48u] = sl.k2_off;
      static_words[so + 49u] = sl.k3_off;
      static_words[so + 50u] = sl.k4_off;
      static_words[so + 51u] = sl.stim_dx_off;
      static_words[so + 52u] = sl.c_off;
      static_words[so + 53u] = sl.pre_c_off;
      static_words[so + 54u] = sl.post_c_off;
      static_words[so + 55u] = sl.p_off;
      static_words[so + 56u] = sl.derived_off;
      static_words[so + 57u] = sl.stim_scale_off;
      static_words[so + 58u] = sl.lc_val_off;
      static_words[so + 59u] = sl.ring_off;
      static_words[so + 60u] = sl.noise_off;
      static_words[so + 61u] = sl.ou_eta_off;
      static_words[so + 62u] = sl.philox_key_off;
      static_words[so + 63u] = sl.mt_state_off;
    }

    for (size_t pi = 0; pi < net.projections.size(); ++pi) {
      const CompiledProjection &p = net.projections[pi];
      const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
      const CompiledSubnet &tgt = net.subnets[static_cast<size_t>(p.tgt_subnet)];
      ProjLayout &pl = projs[pi];
      pl.cfp_off = alloc_sim_lane(pl.cfp_stride_floats);
      pl.scale_off = alloc_sim_lane(1u);
      if (pl.has_cv_ov) {
        pl.cv_w_off = alloc_sim_lane(1u);
        const size_t nnz = p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back());
        pl.idelays_w_off = alloc_sim_lane(nnz);
      } else {
        pl.cv_w_off = 0xFFFFFFFFu;
        pl.idelays_w_off = 0xFFFFFFFFu;
      }
      if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
        pl.tmp_ps_c0_off = alloc_sim_lane(static_cast<size_t>(src.n_modes));
      } else if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        pl.tmp_ps_c0_off = alloc_sim_lane(static_cast<size_t>(p.n_csr_rows));
      } else {
        pl.tmp_ps_c0_off = 0xFFFFFFFFu;
      }
      pl.roi_c_off = pl.csr_row_is_roi
                         ? alloc_sim_lane(p.channels.size() *
                                          static_cast<size_t>(p.n_csr_rows) *
                                          static_cast<size_t>(tgt.n_modes))
                         : 0xFFFFFFFFu;

      const uint32_t po = proj_desc_off + static_cast<uint32_t>(pi) * 32u;
      static_words[po + 23u] = pl.cfp_off;
      static_words[po + 24u] = pl.scale_off;
      static_words[po + 25u] = pl.cv_w_off;
      static_words[po + 26u] = pl.idelays_w_off;
      static_words[po + 27u] = pl.tmp_ps_c0_off;
    }
    (void)checked_u32(sim_cur, "SimArena end");
    sim_total_words = std::max<size_t>(sim_cur, 16u);

    // MonFeatArena layout
    size_t mf_cur = 0u;
    auto alloc_mf_lane = [&](size_t elems_per_lane) -> uint32_t {
      if (elems_per_lane == 0u) return 0xFFFFFFFFu;
      mf_cur = checked_add_sz(mf_cur, 1u, "MonFeatArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(mf_cur, "MonFeatArena");
      const size_t span = checked_mul_sz(
          elems_per_lane, static_cast<size_t>(B_stride), "MonFeatArena");
      mf_cur = checked_add_sz(mf_cur, span, "MonFeatArena");
      return off;
    };
    auto alloc_mf_flat = [&](size_t total_words) -> uint32_t {
      if (total_words == 0u) return 0xFFFFFFFFu;
      mf_cur = checked_add_sz(mf_cur, 1u, "MonFeatArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(mf_cur, "MonFeatArena");
      mf_cur = checked_add_sz(mf_cur, total_words, "MonFeatArena");
      return off;
    };

    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      MonLayout &ml = mons[mi];
      const bool is_feat_mon = !pre.unique_feature_names.empty() &&
                               !pre.mon_to_feat_slots[mi].empty();
      ml.staging_off = is_feat_mon ? alloc_mf_lane(ml.n_elem) : 0xFFFFFFFFu;
      ml.proj_pkey_off = 0xFFFFFFFFu;
      ml.proj_mt_off = 0xFFFFFFFFu;
      ml.proj_eta_off = 0xFFFFFFFFu;
      ml.proj_obs_scale_off = 0xFFFFFFFFu;

      if (ml.is_window_avg) {
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          ml.mf_state_off = alloc_mf_lane(
              static_cast<size_t>(std::max(1, cm.istep)) * ml.n_elem);
        } else {
          ml.mf_state_off = alloc_mf_lane(ml.n_elem * 2u);
        }
      } else if (ml.is_bold) {
        ml.mf_state_off = alloc_mf_lane(
            (static_cast<size_t>(std::max(1, cm.interim_istep)) +
             cm.hrf_kernel.size() +
             (cm.kind == MonitorKind::BoldRegionROI ? 1u : 0u)) *
            ml.src_elems * 2u);
      } else if (ml.is_bw) {
        ml.mf_state_off = alloc_mf_lane(12u * static_cast<size_t>(cm.n_space) + 1u);
      } else if (ml.is_proj) {
        const size_t vs = static_cast<size_t>(cm.n_voi) *
                          static_cast<size_t>(cm.n_sensors);
        ml.mf_state_off = alloc_mf_lane(vs * 6u + 630u);
        // Sub-offsets strictly match mon_proj.comp lines 44-48 (WITHOUT intermediate padding!)
        const uint32_t bs = B_stride;
        const uint32_t acc_w = static_cast<uint32_t>(vs) * bs * 2u;
        const uint32_t eta_off = ml.mf_state_off + acc_w;
        const uint32_t pkey_off = eta_off + acc_w;
        const uint32_t mt_off = pkey_off + 2u * bs;
        ml.proj_eta_off = eta_off;
        ml.proj_pkey_off = pkey_off;
        ml.proj_mt_off = mt_off;
        if (ml.has_obs_scale_ov) {
          ml.proj_obs_scale_off = alloc_mf_lane(1u);
        }
      } else {
        ml.mf_state_off = 0xFFFFFFFFu;
      }

      const uint32_t mo = mon_desc_off + static_cast<uint32_t>(mi) * 48u;
      static_words[mo + 42u] = ml.mf_state_off;
      static_words[mo + 45u] = ml.staging_off;
    }

    // Monitor initialization prefix stops here; feature slots can be GPU-zeroed.
    const size_t mf_init_words = mf_cur;
    if (mf_init_words_out != nullptr) {
      *mf_init_words_out = mf_init_words;
    }

    for (size_t slot = 0; slot < fslots.size(); ++slot) {
      FeatSlotLayout &fsl = fslots[slot];
      fsl.mf_online_off = fsl.has_tier1
                              ? alloc_mf_lane(24u * fsl.n_series + fsl.n_series)
                              : 0xFFFFFFFFu;
      const size_t total_ser = checked_mul_sz(
          static_cast<size_t>(B_batch), static_cast<size_t>(fsl.n_series),
          "MonFeatArena total_ser");
      fsl.mf_ts_off = (fsl.has_order || fsl.has_welch || fsl.need_hybrid_host)
                          ? alloc_mf_flat(checked_mul_sz(
                                total_ser, static_cast<size_t>(fsl.w_len),
                                "MonFeatArena ts"))
                          : 0xFFFFFFFFu;
      fsl.mf_order_scratch_off =
          (fsl.has_order && fsl.w_len > 0u)
              ? alloc_mf_flat(checked_mul_sz(
                    total_ser,
                    checked_add_sz(
                        checked_mul_sz(static_cast<size_t>(fsl.w_len), 2u,
                                       "MonFeatArena order"),
                        static_cast<size_t>(std::max(1, cfg.feature_params.bins)),
                        "MonFeatArena order"),
                    "MonFeatArena order"))
              : 0xFFFFFFFFu;
      fsl.mf_psd_off = (fsl.has_welch && fsl.w_len > 0u)
                           ? alloc_mf_flat(checked_mul_sz(
                                 total_ser,
                                 checked_mul_sz(static_cast<size_t>(fsl.n_freq),
                                                2u, "MonFeatArena psd"),
                                 "MonFeatArena psd"))
                           : 0xFFFFFFFFu;

      const uint32_t fo = feat_slot_desc_off + static_cast<uint32_t>(slot) * 24u;
      static_words[fo + 13u] = fsl.mf_online_off;
      static_words[fo + 14u] = fsl.mf_ts_off;
      static_words[fo + 19u] = fsl.mf_psd_off;
      static_words[fo + 22u] = fsl.mf_order_scratch_off;
    }
    (void)checked_u32(mf_cur, "MonFeatArena end");
    mf_total_words = std::max<size_t>(mf_cur, 16u);

    // OutArena layout: [0..B_stride): had_non_finite, then monitor traces, then features
    size_t out_cur = static_cast<size_t>(B_stride);
    auto alloc_out = [&](size_t words) -> uint32_t {
      if (words == 0u) return 0xFFFFFFFFu;
      out_cur = checked_add_sz(out_cur, 1u, "OutArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(out_cur, "OutArena");
      out_cur = checked_add_sz(out_cur, words, "OutArena");
      return off;
    };

    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      MonLayout &ml = mons[mi];
      if (cfg.retain_traces && ml.n_emit > 0u && ml.n_elem > 0u) {
        ml.out_mon_off = alloc_out(checked_mul_sz(
            checked_mul_sz(static_cast<size_t>(B_batch),
                           static_cast<size_t>(ml.n_emit), "OutArena mon"),
            static_cast<size_t>(ml.n_elem), "OutArena mon"));
      } else {
        ml.out_mon_off = 0xFFFFFFFFu;
      }
      const uint32_t mo = mon_desc_off + static_cast<uint32_t>(mi) * 48u;
      static_words[mo + 44u] = ml.out_mon_off;
    }

    for (size_t slot = 0; slot < fslots.size(); ++slot) {
      FeatSlotLayout &fsl = fslots[slot];
      for (size_t ei = 0; ei < fsl.entries.size(); ++ei) {
        FeatEntryMeta &em = fsl.entries[ei];
        if (!em.on_gpu || fsl.n_series == 0u) {
          em.out_off = 0xFFFFFFFFu;
        } else if (em.is_psd_raw) {
          em.out_off = alloc_out(checked_mul_sz(
              checked_mul_sz(static_cast<size_t>(B_batch),
                             static_cast<size_t>(fsl.n_series), "OutArena psd"),
              checked_mul_sz(static_cast<size_t>(em.n_freq), 2u, "OutArena psd"),
              "OutArena psd"));
        } else if (em.is_multi_comp) {
          em.out_off = alloc_out(checked_mul_sz(
              checked_mul_sz(static_cast<size_t>(B_batch),
                             static_cast<size_t>(em.n_comp), "OutArena comp"),
              checked_mul_sz(static_cast<size_t>(fsl.n_series), 2u,
                             "OutArena comp"),
              "OutArena comp"));
        } else {
          em.out_off = alloc_out(checked_mul_sz(
              static_cast<size_t>(B_batch),
              checked_mul_sz(static_cast<size_t>(fsl.n_series), 2u,
                             "OutArena feat"),
              "OutArena feat"));
        }
        static_words[fsl.feat_entry_base + ei * 4u + 1u] = em.out_off;
      }
    }
    (void)checked_u32(out_cur, "OutArena end");
    out_total_words = std::max<size_t>(out_cur, 16u);
  }
};

class VulkanSweepSession {
 public:
  VulkanSweepSession(std::shared_ptr<VkDeviceContext> ctx,
                     const CompiledNetwork &net, const MonitorPlan &plan,
                     const SweepConfig &cfg,
                     const sweep_detail::SweepPrecomputed &pre,
                     const ArenaPlan &ap, uint32_t max_rows_to_run)
      : ctx_(std::move(ctx)), net_(net), plan_(plan), cfg_(cfg), pre_(pre), ap_(ap) {
    try {
      subnet_pipes_.resize(net_.subnets.size());
      for (size_t s = 0; s < net_.subnets.size(); ++s) {
        subnet_pipes_[s] =
            ctx_->get_pipeline(net_.subnets[s].model_id, /*is_model=*/true);
      }

      // Create per-session DescriptorPool, DescriptorSet, CommandPool, CommandBuffer, Fence
      sweep_vk::VkDescriptorPoolSize pool_sizes[2]{};
      pool_sizes[0].type = sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      pool_sizes[0].descriptorCount = 4u;
      pool_sizes[1].type = sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      pool_sizes[1].descriptorCount = 1u;

      sweep_vk::VkDescriptorPoolCreateInfo dpci{};
      dpci.sType = sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dpci.pNext = nullptr;
      dpci.flags = 0u;
      dpci.maxSets = 1u;
      dpci.poolSizeCount = 2u;
      dpci.pPoolSizes = pool_sizes;
      vk_check(ctx_->fn_create_dp(ctx_->dev, &dpci, nullptr, &desc_pool_),
               "vkCreateDescriptorPool");

      sweep_vk::VkDescriptorSetAllocateInfo dsai{};
      dsai.sType = sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsai.pNext = nullptr;
      dsai.descriptorPool = desc_pool_;
      dsai.descriptorSetCount = 1u;
      dsai.pSetLayouts = &ctx_->dsl;
      vk_check(ctx_->fn_alloc_ds(ctx_->dev, &dsai, &desc_set_),
               "vkAllocateDescriptorSets");

      sweep_vk::VkCommandPoolCreateInfo cpci{};
      cpci.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      cpci.pNext = nullptr;
      cpci.flags = sweep_vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      cpci.queueFamilyIndex = ctx_->queue_family;
      vk_check(ctx_->fn_create_cpool(ctx_->dev, &cpci, nullptr, &cmd_pool_),
               "vkCreateCommandPool");

      sweep_vk::VkCommandBufferAllocateInfo cbai{};
      cbai.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      cbai.pNext = nullptr;
      cbai.commandPool = cmd_pool_;
      cbai.level = sweep_vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cbai.commandBufferCount = 1u;
      vk_check(ctx_->fn_alloc_cb(ctx_->dev, &cbai, &cmd_buf_),
               "vkAllocateCommandBuffers");

      sweep_vk::VkFenceCreateInfo fci{};
      fci.sType = sweep_vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      fci.pNext = nullptr;
      fci.flags = 0u;
      vk_check(ctx_->fn_create_fence(ctx_->dev, &fci, nullptr, &fence_),
               "vkCreateFence");

      allocate_with_auto_batch(max_rows_to_run);
    } catch (...) {
      release_session_resources();
      throw;
    }
  }

  ~VulkanSweepSession() { release_session_resources(); }

  void release_session_resources() noexcept {
    static_dev_.release();
    static_stage_.release();
    sim_dev_.release();
    sim_stage_.release();
    mf_dev_.release();
    mf_stage_.release();
    out_dev_.release();
    out_stage_.release();
    ubo_buf_.release();
    if (ctx_ != nullptr && ctx_->dev != nullptr) {
      if (fence_ != sweep_vk::kNullHandle && ctx_->fn_destroy_fence != nullptr) {
        ctx_->fn_destroy_fence(ctx_->dev, fence_, nullptr);
        fence_ = sweep_vk::kNullHandle;
      }
      if (cmd_pool_ != sweep_vk::kNullHandle &&
          ctx_->fn_destroy_cpool != nullptr) {
        ctx_->fn_destroy_cpool(ctx_->dev, cmd_pool_, nullptr);
        cmd_pool_ = sweep_vk::kNullHandle;
        cmd_buf_ = nullptr;
      }
      if (desc_pool_ != sweep_vk::kNullHandle &&
          ctx_->fn_destroy_dp != nullptr) {
        ctx_->fn_destroy_dp(ctx_->dev, desc_pool_, nullptr);
        desc_pool_ = sweep_vk::kNullHandle;
        desc_set_ = sweep_vk::kNullHandle;
      }
    }
  }

  uint32_t batch_cap() const { return b_batch_cap_; }
  uint32_t batch_stride() const { return b_stride_cap_; }

  void run_batch(ArenaPlan &ap, const std::vector<size_t> &batch_rows,
                 SweepResult &result,
                 const std::function<void()> &check_interrupt_cb) {
    const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
    if (B_batch == 0u) return;
    if (B_batch > b_batch_cap_) {
      throw std::runtime_error("VulkanSweepSession: batch exceeds allocated cap");
    }

    size_t sim_w = 0u, mf_w = 0u, out_w = 0u, mf_init_w = 0u;
    ap.layout_batch_arenas(net_, plan_, cfg_, pre_, B_batch, b_stride_cap_,
                           sim_w, mf_w, out_w, &mf_init_w);
    if (sim_w * sizeof(uint32_t) > sim_dev_.size ||
        mf_w * sizeof(uint32_t) > mf_dev_.size ||
        out_w * sizeof(uint32_t) > out_dev_.size) {
      throw std::runtime_error(
          "VulkanSweepSession: batch arena exceeds allocated device buffer");
    }
    if ((!mf_dev_.host_visible &&
         mf_init_w * sizeof(uint32_t) > mf_stage_.size) ||
        (!mf_dev_.host_visible && ap.has_hybrid_host_feats &&
         mf_w * sizeof(uint32_t) > mf_stage_.size) ||
        (!out_dev_.host_visible &&
         out_w * sizeof(uint32_t) > out_stage_.size)) {
      throw std::runtime_error(
          "VulkanSweepSession: batch arena exceeds allocated staging buffer");
    }

    const uint32_t ubo_words_sz = sizeof(DirectoryUbo);
    DirectoryUbo ubo{};
    ubo.dims[0] = B_batch;
    ubo.dims[1] = b_stride_cap_;
    ubo.dims[2] = B_batch;
    ubo.dims[3] = static_cast<uint32_t>(net_.subnets.size());
    ubo.counts[0] = static_cast<uint32_t>(net_.projections.size());
    ubo.counts[1] = static_cast<uint32_t>(plan_.monitors.size());
    ubo.counts[2] = static_cast<uint32_t>(ap.fslots.size());
    ubo.counts[3] = static_cast<uint32_t>(cfg_.n_steps);
    ubo.flags[0] = static_cast<uint32_t>(net_.coupling_schedule);
    ubo.flags[1] = static_cast<uint32_t>(net_.profile);
    ubo.flags[2] = 0u;
    ubo.flags[3] = 0u;
    ubo.tables_off[0] = ap.subnet_desc_off;
    ubo.tables_off[1] = ap.proj_desc_off;
    ubo.tables_off[2] = ap.stim_desc_off;
    ubo.tables_off[3] = ap.mon_desc_off;
    ubo.feat_tables_off[0] = ap.feat_slot_desc_off;
    ubo.scratch_off[0] = 0u;  // had_non_finite at word 0 of OutArena
    ubo.feat_cfg[0] = 0u;
    ubo.feat_cfg[1] =
        static_cast<uint32_t>(std::max(1, cfg_.feature_params.bins));
    ubo.feat_cfg[2] =
        static_cast<uint32_t>(std::max(0, cfg_.feature_params.order));
    ubo.feat_cfg[3] = cfg_.feature_params.has_band ? 1u : 0u;
    write_f64_words(&ubo.band_bits[0], cfg_.feature_params.lo);
    write_f64_words(&ubo.band_bits[2], cfg_.feature_params.hi);
    std::memcpy(ubo_buf_.mapped, &ubo, ubo_words_sz);

    // Upload updated StaticArena (since descriptors depend on B_batch / B_stride)
    uint32_t *st_dst = static_cast<uint32_t *>(
        static_dev_.host_visible ? static_dev_.mapped : static_stage_.mapped);
    std::memcpy(st_dst, ap.static_words.data(),
                ap.static_words.size() * sizeof(uint32_t));

    // Populate SimArena on host/staging
    uint32_t *sim_dst = static_cast<uint32_t *>(
        sim_dev_.host_visible ? sim_dev_.mapped : sim_stage_.mapped);
    std::memset(sim_dst, 0, sim_w * sizeof(uint32_t));
    populate_sim_arena(ap, batch_rows, sim_dst);

    // Zero MonFeatArena (only monitor init prefix on staging) & populate initial state
    uint32_t *mf_dst = static_cast<uint32_t *>(
        mf_dev_.host_visible ? mf_dev_.mapped : mf_stage_.mapped);
    const size_t mf_zero_words = mf_dev_.host_visible ? mf_w : mf_init_w;
    if (mf_zero_words > 0u) {
      std::memset(mf_dst, 0, mf_zero_words * sizeof(uint32_t));
    }
    if (mf_init_w > 0u) {
      populate_mon_feat_arena(ap, batch_rows, mf_dst);
    }

    // Zero OutArena on host only when directly host-mapped; discrete GPU zeroes via vkCmdFillBuffer.
    if (out_dev_.host_visible && out_w > 0u) {
      std::memset(out_dev_.mapped, 0, out_w * sizeof(uint32_t));
    }

    // Stage uploads & GPU zero-fills if separate device-local buffers are used
    begin_cmd();
    bool need_copy_barrier = false;
    if (!static_dev_.host_visible) {
      sweep_vk::VkBufferCopy cp{0u, 0u,
                                std::max<sweep_vk::VkDeviceSize>(
                                    ap.static_words.size() * sizeof(uint32_t),
                                    4u)};
      ctx_->fn_cmd_copy(cmd_buf_, static_stage_.buf, static_dev_.buf, 1u, &cp);
      need_copy_barrier = true;
    }
    if (!sim_dev_.host_visible) {
      sweep_vk::VkBufferCopy cp{0u, 0u,
                                std::max<sweep_vk::VkDeviceSize>(
                                    sim_w * sizeof(uint32_t), 4u)};
      ctx_->fn_cmd_copy(cmd_buf_, sim_stage_.buf, sim_dev_.buf, 1u, &cp);
      need_copy_barrier = true;
    }
    if (!mf_dev_.host_visible) {
      if (mf_init_w > 0u) {
        sweep_vk::VkBufferCopy cp{0u, 0u, mf_init_w * sizeof(uint32_t)};
        ctx_->fn_cmd_copy(cmd_buf_, mf_stage_.buf, mf_dev_.buf, 1u, &cp);
        need_copy_barrier = true;
      }
      if (mf_w > mf_init_w) {
        ctx_->fn_cmd_fill(cmd_buf_, mf_dev_.buf,
                          mf_init_w * sizeof(uint32_t),
                          (mf_w - mf_init_w) * sizeof(uint32_t), 0u);
        need_copy_barrier = true;
      }
    }
    if (!out_dev_.host_visible && out_w > 0u) {
      ctx_->fn_cmd_fill(cmd_buf_, out_dev_.buf, 0u, out_w * sizeof(uint32_t),
                        0u);
      need_copy_barrier = true;
    }
    if (need_copy_barrier) {
      transfer_to_compute_barrier();
    }

    // Initial OU eta (when init_eta empty) & ring prefill
    for (size_t s = 0; s < net_.subnets.size(); ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      const uint32_t nm = static_cast<uint32_t>(sn.n_nodes) *
                          static_cast<uint32_t>(sn.n_modes);
      const uint32_t hnm = static_cast<uint32_t>(sn.hist_n_nodes) *
                           static_cast<uint32_t>(sn.n_modes);

      if (sl.noise_active && sl.coloured) {
        const bool use_init_eta = cfg_.row_seeds.empty() && !cfg_.has_seed &&
                                  !sn.noise.init_eta.empty();
        if (!use_init_eta) {
          const uint32_t int_elems =
              static_cast<uint32_t>(sn.n_int_svar) * nm;
          if (int_elems > 0u) {
            PushConstants pc{};
            pc.idx0 = static_cast<uint32_t>(s);
            pc.idx1 = 0xFFFFFFFFu;
            pc.idx2 = 0xFFFFFFFFu;
            pc.u0 = 1u;
            const uint32_t n_threads =
                (sl.eff_rng_kind == RngKind::NumPyMT19937)
                    ? B_batch
                    : (int_elems * B_batch);
            dispatch_core(6u, pc, n_threads);
            compute_barrier();
          }
        }
      }

      if (!sn.hist_cvars.empty()) {
        if (sn.hist_space == SpaceKind::RoiPooled) {
          PushConstants pcr{};
          pcr.idx0 = static_cast<uint32_t>(s);
          pcr.idx1 = sl.x_off;
          pcr.idx2 = sl.roi_hist_tmp_off;
          pcr.u0 = 1u;
          dispatch_core(1u, pcr,
                        static_cast<uint32_t>(sn.hist_cvars.size()) * hnm *
                            B_batch);
          compute_barrier();
        }
        PushConstants pcp{};
        pcp.idx0 = static_cast<uint32_t>(s);
        pcp.idx2 = sl.roi_hist_tmp_off;
        pcp.u0 = 0u;
        dispatch_core(0u, pcp,
                      static_cast<uint32_t>(sn.hist_cvars.size()) * sl.H_cap *
                          hnm * B_batch);
        compute_barrier();
      }
    }

    // Track host-side step/monitor cursors (deterministic schedule identical across rows)
    std::vector<uint64_t> subnet_steps(net_.subnets.size(), 0u);
    std::vector<uint64_t> mon_m_step(plan_.monitors.size(), 0u);
    std::vector<int> mon_accum_cnt(plan_.monitors.size(), 0);
    std::vector<int> mon_bw_drive_cnt(plan_.monitors.size(), 0);
    std::vector<int> mon_bw_endpoints(plan_.monitors.size(), 0);
    std::vector<uint64_t> mon_proj_philox_step(plan_.monitors.size(), 0u);
    std::vector<int> mon_emit_cursor(plan_.monitors.size(), 0);

    uint64_t t_abs = 0u;
    uint64_t stim_step = 0u;
    uint32_t cmd_count = 0u;
    constexpr uint32_t kFlushCmdThreshold = 4096u;
    constexpr int kChunkSteps = 512;
    int steps_since_flush = 0;

    for (int step = 0; step < cfg_.n_steps; ++step) {
      if (ap.can_2step_csr && ap.all_subnets_fused_heun &&
          (step + 1) < cfg_.n_steps) {
        const TwoStepMonMode mon_mode =
            classify_2step_monitors(ap, t_abs, mon_m_step, mon_accum_cnt);
        record_apply_projections_fast(ap, B_batch, t_abs, /*two_step=*/true,
                                      cmd_count);
        if (mon_mode == TwoStepMonMode::ModeA_SkipMid ||
            mon_mode == TwoStepMonMode::ModeB_WinAvg2Step) {
          const bool write_mid = (mon_mode == TwoStepMonMode::ModeB_WinAvg2Step);
          for (size_t s = 0; s < net_.subnets.size(); ++s) {
            const SubnetLayout &sl = ap.subnets[s];
            const uint32_t rslot0 =
                static_cast<uint32_t>(subnet_steps[s] & (sl.H_cap - 1u));
            dispatch_model_fused(
                s, /*stage=*/11u, rslot0, subnet_steps[s] + 1u, sl.c_off,
                sl.c2_off, write_mid, sl.noise_active, B_batch, cmd_count);
            subnet_steps[s] += 2u;
          }
          if (!net_.subnets.empty()) compute_barrier();
          advance_skipped_point_mons(ap, t_abs + 1u, mon_m_step);
          if (mon_mode == TwoStepMonMode::ModeA_SkipMid) {
            record_step_monitors(ap, B_batch, t_abs + 1u, mon_m_step,
                                 mon_accum_cnt, mon_bw_drive_cnt,
                                 mon_bw_endpoints, mon_proj_philox_step,
                                 mon_emit_cursor, cmd_count);
          } else {
            record_step_monitors_mode_b(ap, B_batch, t_abs, mon_m_step,
                                        mon_accum_cnt, mon_bw_drive_cnt,
                                        mon_bw_endpoints, mon_proj_philox_step,
                                        mon_emit_cursor, cmd_count);
          }
        } else {
          // Mode C: reuse single 2-step CSR pass for two 1-step fused kernels
          for (int sub = 0; sub < 2; ++sub) {
            const uint64_t t_sub = t_abs + static_cast<uint64_t>(sub);
            for (size_t s = 0; s < net_.subnets.size(); ++s) {
              const SubnetLayout &sl = ap.subnets[s];
              const uint32_t rslot0 =
                  static_cast<uint32_t>(subnet_steps[s] & (sl.H_cap - 1u));
              const uint32_t cb = (sub == 0) ? sl.c_off : sl.c2_off;
              dispatch_model_fused(
                  s, /*stage=*/10u, rslot0, subnet_steps[s] + 1u, cb, cb,
                  /*write_mid_xi=*/false, sl.noise_active, B_batch, cmd_count);
              subnet_steps[s] += 1u;
            }
            if (!net_.subnets.empty()) compute_barrier();
            record_step_monitors(ap, B_batch, t_sub, mon_m_step, mon_accum_cnt,
                                 mon_bw_drive_cnt, mon_bw_endpoints,
                                 mon_proj_philox_step, mon_emit_cursor,
                                 cmd_count);
          }
        }
        t_abs += 2u;
        stim_step += 2u;
        ++step;
        steps_since_flush += 2;
      } else {
        if (ap.can_skip_zero_c && ap.all_subnets_fused_heun) {
          record_apply_projections_fast(ap, B_batch, t_abs, /*two_step=*/false,
                                        cmd_count);
          for (size_t s = 0; s < net_.subnets.size(); ++s) {
            const SubnetLayout &sl = ap.subnets[s];
            const uint32_t rslot0 =
                static_cast<uint32_t>(subnet_steps[s] & (sl.H_cap - 1u));
            dispatch_model_fused(
                s, /*stage=*/10u, rslot0, subnet_steps[s] + 1u, sl.c_off,
                sl.c_off, /*write_mid_xi=*/false, sl.noise_active, B_batch,
                cmd_count);
            subnet_steps[s] += 1u;
          }
          if (!net_.subnets.empty()) compute_barrier();
        } else if (net_.coupling_schedule == CouplingStageMode::OncePerStep) {
          record_step_once_per_step(ap, B_batch, t_abs, stim_step, subnet_steps,
                                    cmd_count);
        } else {
          record_step_per_stage(ap, B_batch, t_abs, stim_step, subnet_steps,
                                cmd_count);
        }
        record_step_monitors(ap, B_batch, t_abs, mon_m_step, mon_accum_cnt,
                             mon_bw_drive_cnt, mon_bw_endpoints,
                             mon_proj_philox_step, mon_emit_cursor, cmd_count);
        ++t_abs;
        ++stim_step;
        steps_since_flush += 1;
      }

      if (steps_since_flush >= kChunkSteps || cmd_count >= kFlushCmdThreshold) {
        submit_and_wait();
        if (check_interrupt_cb) check_interrupt_cb();
        begin_cmd();
        cmd_count = 0u;
        steps_since_flush = 0;
      }
    }

    // Partial-tail monitor flush
    record_finalize_monitors(ap, B_batch, mon_accum_cnt, mon_emit_cursor,
                             cmd_count);

    // GPU-resident Feature Finalization (all 3 tiers)
    record_feature_finalize(ap, B_batch, cmd_count);

    const bool copy_out = !out_dev_.host_visible;
    const bool copy_mf = ap.has_hybrid_host_feats && !mf_dev_.host_visible;
    const bool direct_host =
        out_dev_.host_visible ||
        (ap.has_hybrid_host_feats && mf_dev_.host_visible);
    if (copy_out || copy_mf) {
      compute_to_transfer_barrier();
      if (copy_out) {
        sweep_vk::VkBufferCopy cp{
            0u, 0u,
            std::max<sweep_vk::VkDeviceSize>(out_w * sizeof(uint32_t), 4u)};
        ctx_->fn_cmd_copy(cmd_buf_, out_dev_.buf, out_stage_.buf, 1u, &cp);
      }
      if (copy_mf) {
        sweep_vk::VkBufferCopy cp{
            0u, 0u,
            std::max<sweep_vk::VkDeviceSize>(mf_w * sizeof(uint32_t), 4u)};
        ctx_->fn_cmd_copy(cmd_buf_, mf_dev_.buf, mf_stage_.buf, 1u, &cp);
      }
      transfer_to_host_barrier();
    }
    if (direct_host) {
      compute_to_host_barrier();
    }
    submit_and_wait();
    if (check_interrupt_cb) check_interrupt_cb();

    // Scatter GPU outputs -> SweepResult
    const uint32_t *out_src = static_cast<const uint32_t *>(
        out_dev_.host_visible ? out_dev_.mapped : out_stage_.mapped);
    const uint32_t *mf_src =
        ap.has_hybrid_host_feats
            ? static_cast<const uint32_t *>(
                  mf_dev_.host_visible ? mf_dev_.mapped : mf_stage_.mapped)
            : nullptr;

    scatter_results(ap, batch_rows, out_src, mf_src, result);
  }

 private:
  void allocate_with_auto_batch(uint32_t max_rows) {
    uint32_t cap = std::max<uint32_t>(1u, std::min<uint32_t>(max_rows, 4096u));
    const size_t min_sb_limit = std::max<size_t>(
        64u, static_cast<size_t>(
                 std::min(ctx_->max_ssbo_range, ctx_->max_alloc_size)));
    const size_t vram_budget = static_cast<size_t>(
        std::max<double>(64.0 * 1024.0 * 1024.0,
                         0.70 * static_cast<double>(ctx_->dev_local_bytes)));
    const size_t st_bytes = std::max<size_t>(
        ap_.static_words.size() * sizeof(uint32_t), 64u);

    ArenaPlan probe_ap = ap_;
    auto try_compute_sizes = [&](uint32_t b, size_t &sim_b, size_t &mf_b,
                                 size_t &mf_init_b, size_t &out_b) -> bool {
      try {
        const uint32_t str = (b + 15u) & ~15u;
        size_t sw = 0u, mw = 0u, ow = 0u, miw = 0u;
        probe_ap = ap_;
        probe_ap.layout_batch_arenas(net_, plan_, cfg_, pre_, b, str, sw, mw,
                                     ow, &miw);
        sim_b = std::max<size_t>(checked_mul_sz(sw, sizeof(uint32_t), "sim_b"),
                                 64u);
        mf_b = std::max<size_t>(checked_mul_sz(mw, sizeof(uint32_t), "mf_b"),
                                64u);
        mf_init_b = std::max<size_t>(
            checked_mul_sz(miw, sizeof(uint32_t), "mf_init_b"), 64u);
        out_b = std::max<size_t>(checked_mul_sz(ow, sizeof(uint32_t), "out_b"),
                                 64u);
        return true;
      } catch (const std::overflow_error &) {
        return false;
      }
    };

    auto fits_limits = [&](uint32_t b) -> bool {
      size_t sim_b = 0u, mf_b = 0u, mf_init_b = 0u, out_b = 0u;
      if (!try_compute_sizes(b, sim_b, mf_b, mf_init_b, out_b)) return false;
      if (st_bytes > min_sb_limit || sim_b > min_sb_limit ||
          mf_b > min_sb_limit || out_b > min_sb_limit) {
        return false;
      }
      return (st_bytes + sim_b + mf_b + out_b) <= vram_budget;
    };

    while (cap > 1u && !fits_limits(cap)) {
      cap = std::max<uint32_t>(1u, cap / 2u);
    }

    while (true) {
      b_batch_cap_ = cap;
      b_stride_cap_ = (cap + 15u) & ~15u;
      size_t sim_b = 0u, mf_b = 0u, mf_init_b = 0u, out_b = 0u;
      if (try_compute_sizes(cap, sim_b, mf_b, mf_init_b, out_b)) {
        const size_t mf_stage_b = ap_.has_hybrid_host_feats ? mf_b : mf_init_b;
        if (try_alloc_all(st_bytes, sim_b, mf_b, mf_stage_b, out_b)) {
          break;
        }
      }
      if (cap == 1u) {
        throw std::runtime_error(
            "VulkanSweepExecutor: unable to allocate Vulkan device buffers even "
            "at B_batch=1");
      }
      cap = std::max<uint32_t>(1u, cap / 2u);
    }

    sweep_vk::VkDescriptorBufferInfo dbis[5]{};
    dbis[0] = {static_dev_.buf, 0u, static_dev_.size};
    dbis[1] = {sim_dev_.buf, 0u, sim_dev_.size};
    dbis[2] = {mf_dev_.buf, 0u, mf_dev_.size};
    dbis[3] = {out_dev_.buf, 0u, out_dev_.size};
    dbis[4] = {ubo_buf_.buf, 0u, ubo_buf_.size};

    sweep_vk::VkWriteDescriptorSet writes[5]{};
    for (uint32_t b = 0u; b < 5u; ++b) {
      writes[b].sType = sweep_vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[b].pNext = nullptr;
      writes[b].dstSet = desc_set_;
      writes[b].dstBinding = b;
      writes[b].dstArrayElement = 0u;
      writes[b].descriptorCount = 1u;
      writes[b].descriptorType =
          (b < 4u) ? sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                   : sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      writes[b].pImageInfo = nullptr;
      writes[b].pBufferInfo = &dbis[b];
      writes[b].pTexelBufferView = nullptr;
    }
    ctx_->fn_update_ds(ctx_->dev, 5u, writes, 0u, nullptr);
  }

  bool try_alloc_all(size_t st_b, size_t sim_b, size_t mf_b, size_t mf_stage_b,
                     size_t out_b) {
    static_dev_.release();
    static_stage_.release();
    sim_dev_.release();
    sim_stage_.release();
    mf_dev_.release();
    mf_stage_.release();
    out_dev_.release();
    out_stage_.release();
    ubo_buf_.release();

    const uint32_t ssbo_use =
        sweep_vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const uint32_t stg_use =
        sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const uint32_t dl_req = sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const uint32_t hv_req = sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const uint32_t cached_bit = sweep_vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const uint32_t dl_pref = hv_req | cached_bit;

    auto fail = [&]() -> bool {
      static_dev_.release();
      static_stage_.release();
      sim_dev_.release();
      sim_stage_.release();
      mf_dev_.release();
      mf_stage_.release();
      out_dev_.release();
      out_stage_.release();
      ubo_buf_.release();
      return false;
    };
    auto ok_res = [](sweep_vk::VkResult r) { return r == sweep_vk::VK_SUCCESS; };

    if (!ok_res(create_gpu_buffer(*ctx_, sizeof(DirectoryUbo),
                                  sweep_vk::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                  hv_req, dl_req, true, ubo_buf_))) {
      return fail();
    }
    if (!ok_res(create_gpu_buffer(*ctx_, st_b, ssbo_use, dl_req, dl_pref, true,
                                  static_dev_, true))) {
      return fail();
    }
    if (!static_dev_.host_visible &&
        !ok_res(create_gpu_buffer(*ctx_, st_b, stg_use, hv_req, cached_bit,
                                  true, static_stage_))) {
      return fail();
    }
    if (!ok_res(create_gpu_buffer(*ctx_, sim_b, ssbo_use, dl_req, dl_pref, true,
                                  sim_dev_, true))) {
      return fail();
    }
    if (!sim_dev_.host_visible &&
        !ok_res(create_gpu_buffer(*ctx_, sim_b, stg_use, hv_req, cached_bit,
                                  true, sim_stage_))) {
      return fail();
    }
    if (!ok_res(create_gpu_buffer(*ctx_, mf_b, ssbo_use, dl_req, dl_pref, true,
                                  mf_dev_, true))) {
      return fail();
    }
    if (!mf_dev_.host_visible &&
        !ok_res(create_gpu_buffer(*ctx_, mf_stage_b, stg_use, hv_req,
                                  cached_bit, true, mf_stage_))) {
      return fail();
    }
    if (!ok_res(create_gpu_buffer(*ctx_, out_b, ssbo_use, dl_req, dl_pref, true,
                                  out_dev_, true))) {
      return fail();
    }
    if (!out_dev_.host_visible &&
        !ok_res(create_gpu_buffer(*ctx_, out_b, stg_use, hv_req, cached_bit,
                                  true, out_stage_))) {
      return fail();
    }
    return true;
  }

  void begin_cmd() {
    sweep_vk::VkCommandBufferBeginInfo bi{};
    bi.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.pNext = nullptr;
    bi.flags = sweep_vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bi.pInheritanceInfo = nullptr;
    vk_check(ctx_->fn_begin_cb(cmd_buf_, &bi), "vkBeginCommandBuffer");
    last_pipe_ = sweep_vk::kNullHandle;
    ds_bound_ = false;
  }

  void submit_and_wait() {
    vk_check(ctx_->fn_end_cb(cmd_buf_), "vkEndCommandBuffer");
    sweep_vk::VkSubmitInfo si{};
    si.sType = sweep_vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = nullptr;
    si.waitSemaphoreCount = 0u;
    si.pWaitSemaphores = nullptr;
    si.pWaitDstStageMask = nullptr;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd_buf_;
    si.signalSemaphoreCount = 0u;
    si.pSignalSemaphores = nullptr;

    {
      std::lock_guard<std::mutex> qlk(ctx_->queue_mtx);
      vk_check(ctx_->fn_queue_submit(ctx_->queue, 1u, &si, fence_),
               "vkQueueSubmit");
    }
    vk_check(ctx_->fn_wait_fences(ctx_->dev, 1u, &fence_, sweep_vk::kTrue,
                                  std::numeric_limits<uint64_t>::max()),
             "vkWaitForFences");
    vk_check(ctx_->fn_reset_fences(ctx_->dev, 1u, &fence_), "vkResetFences");
    vk_check(ctx_->fn_reset_cb(cmd_buf_, 0u), "vkResetCommandBuffer");
  }

  void transfer_to_compute_barrier() {
    sweep_vk::VkMemoryBarrier mb{};
    mb.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.pNext = nullptr;
    mb.srcAccessMask = sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                       sweep_vk::VK_ACCESS_SHADER_WRITE_BIT;
    ctx_->fn_cmd_barrier(cmd_buf_, sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                         sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u,
                         1u, &mb, 0u, nullptr, 0u, nullptr);
  }

  void compute_barrier() {
    sweep_vk::VkMemoryBarrier mb{};
    mb.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.pNext = nullptr;
    mb.srcAccessMask = sweep_vk::VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                       sweep_vk::VK_ACCESS_SHADER_WRITE_BIT;
    ctx_->fn_cmd_barrier(cmd_buf_,
                         sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u,
                         1u, &mb, 0u, nullptr, 0u, nullptr);
  }

  void compute_to_transfer_barrier() {
    sweep_vk::VkMemoryBarrier mb{};
    mb.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.pNext = nullptr;
    mb.srcAccessMask = sweep_vk::VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = sweep_vk::VK_ACCESS_TRANSFER_READ_BIT;
    ctx_->fn_cmd_barrier(cmd_buf_,
                         sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 1u, &mb,
                         0u, nullptr, 0u, nullptr);
  }

  void compute_to_host_barrier() {
    sweep_vk::VkMemoryBarrier mb{};
    mb.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.pNext = nullptr;
    mb.srcAccessMask = sweep_vk::VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = sweep_vk::VK_ACCESS_HOST_READ_BIT;
    ctx_->fn_cmd_barrier(cmd_buf_,
                         sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         sweep_vk::VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &mb,
                         0u, nullptr, 0u, nullptr);
  }

  void transfer_to_host_barrier() {
    sweep_vk::VkMemoryBarrier mb{};
    mb.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.pNext = nullptr;
    mb.srcAccessMask = sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = sweep_vk::VK_ACCESS_HOST_READ_BIT;
    ctx_->fn_cmd_barrier(cmd_buf_, sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                         sweep_vk::VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &mb, 0u,
                         nullptr, 0u, nullptr);
  }

  void bind_and_dispatch(sweep_vk::VkPipeline pipe, const PushConstants &pc,
                         uint32_t wg_x) {
    if (wg_x == 0u) return;
    if (!ds_bound_) {
      ctx_->fn_cmd_bind_ds(cmd_buf_, sweep_vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                           ctx_->pipe_layout, 0u, 1u, &desc_set_, 0u, nullptr);
      ds_bound_ = true;
    }
    if (pipe != last_pipe_) {
      ctx_->fn_cmd_bind_pipe(cmd_buf_, sweep_vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipe);
      last_pipe_ = pipe;
    }
    ctx_->fn_cmd_pc(cmd_buf_, ctx_->pipe_layout,
                    sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                    sizeof(PushConstants), &pc);
    const uint32_t clamped =
        std::min<uint32_t>(wg_x, std::min<uint32_t>(ctx_->max_wg_x, 65535u));
    ctx_->fn_cmd_dispatch(cmd_buf_, clamped, 1u, 1u);
  }

  sweep_vk::VkPipeline get_core_pipe(size_t id) {
    if (core_pipes_[id] == sweep_vk::kNullHandle) {
      core_pipes_[id] = ctx_->get_pipeline(static_cast<int>(id), false);
    }
    return core_pipes_[id];
  }

  void dispatch_core(size_t id, const PushConstants &pc, uint32_t total_threads) {
    if (total_threads == 0u) return;
    const uint32_t wg_x = (total_threads + 63u) / 64u;
    bind_and_dispatch(get_core_pipe(id), pc, wg_x);
  }

  void dispatch_core_workgroups(size_t id, const PushConstants &pc,
                                uint32_t num_wg) {
    bind_and_dispatch(get_core_pipe(id), pc, num_wg);
  }

  void dispatch_model(size_t s, uint32_t stage, uint32_t B_batch) {
    const CompiledSubnet &sn = net_.subnets[s];
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "dispatch_model nm");
    const uint32_t total =
        checked_mul_u32(nm, B_batch, "dispatch_model total");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = stage;
    bind_and_dispatch(subnet_pipes_[s], pc, (total + 63u) / 64u);
  }

  void dispatch_model_fused(size_t s, uint32_t stage, uint32_t ring_slot0,
                            uint64_t step0, uint32_t c0_base, uint32_t c1_base,
                            bool write_mid_xi, bool noise_active,
                            uint32_t B_batch, uint32_t &cmd_count) {
    const CompiledSubnet &sn = net_.subnets[s];
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "dispatch_model_fused nm");
    const uint32_t total =
        checked_mul_u32(nm, B_batch, "dispatch_model_fused total");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = stage;
    pc.idx2 = ring_slot0;
    pc.idx3 = c1_base;
    pc.u0 = static_cast<uint32_t>(step0 & 0xFFFFFFFFull);
    pc.u1 = static_cast<uint32_t>(step0 >> 32);
    pc.u2 = c0_base;
    pc.u3 = (write_mid_xi ? 1u : 0u) | (noise_active ? 2u : 0u);
    bind_and_dispatch(subnet_pipes_[s], pc, (total + 63u) / 64u);
    ++cmd_count;
  }

  void populate_sim_arena(const ArenaPlan &ap,
                          const std::vector<size_t> &batch_rows,
                          uint32_t *sim_dst) {
    const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
    const uint32_t B_stride = b_stride_cap_;

    auto write_f = [&](uint32_t word_off, float v) {
      sim_dst[word_off] = f32_bits(v);
    };

    for (size_t s = 0; s < net_.subnets.size(); ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      const size_t nm =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t state_sz = static_cast<size_t>(sn.n_svar) * nm;

      // 1. Base + overridden p
      for (int n = 0; n < sn.n_nodes; ++n) {
        for (int k = 0; k < sn.n_parm; ++k) {
          const float v = sn.params[static_cast<size_t>(n) * sn.n_parm +
                                    static_cast<size_t>(k)];
          const size_t elem = static_cast<size_t>(n) * sn.n_parm +
                              static_cast<size_t>(k);
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(sl.p_off + static_cast<uint32_t>(elem) * B_stride + b, v);
          }
        }
      }
      for (size_t ov_i : pre_.subnet_param_ovs[s]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        const int n_beg = (ov.node_idx < 0) ? 0 : ov.node_idx;
        const int n_end = (ov.node_idx < 0) ? sn.n_nodes : (ov.node_idx + 1);
        for (uint32_t b = 0u; b < B_batch; ++b) {
          const float v = ov.values[batch_rows[b]];
          for (int n = n_beg; n < n_end; ++n) {
            const size_t elem = static_cast<size_t>(n) * sn.n_parm +
                                static_cast<size_t>(ov.param_idx);
            write_f(sl.p_off + static_cast<uint32_t>(elem) * B_stride + b, v);
          }
        }
      }

      // 2. Derived data
      if (pre_.subnet_has_derived[s] != 0u && sl.derived_off != 0xFFFFFFFFu) {
        const size_t dsz = static_cast<size_t>(pre_.subnet_derived_size[s]);
        for (size_t k = 0; k < sn.derived_data.size(); ++k) {
          const float dv = sn.derived_data[k];
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(sl.derived_off + static_cast<uint32_t>(k) * B_stride + b,
                    dv);
          }
        }
        for (size_t ov_i : pre_.subnet_derived_ovs[s]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          if (ov.values.size() == dsz * static_cast<size_t>(cfg_.n_sweep)) {
            for (uint32_t b = 0u; b < B_batch; ++b) {
              const float *src_r = ov.values.data() + batch_rows[b] * dsz;
              for (size_t k = 0; k < dsz; ++k) {
                write_f(
                    sl.derived_off + static_cast<uint32_t>(k) * B_stride + b,
                    src_r[k]);
              }
            }
          } else if (ov.values.size() == static_cast<size_t>(cfg_.n_sweep) &&
                     ov.param_idx >= 0 &&
                     static_cast<size_t>(ov.param_idx) < dsz) {
            for (uint32_t b = 0u; b < B_batch; ++b) {
              write_f(sl.derived_off +
                          static_cast<uint32_t>(ov.param_idx) * B_stride + b,
                      ov.values[batch_rows[b]]);
            }
          }
        }
      }

      // 3. Stimulus scale
      if (!sn.stimuli.empty()) {
        for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(sl.stim_scale_off + static_cast<uint32_t>(st_i) * B_stride + b,
                    1.0f);
          }
        }
        for (size_t ov_i : pre_.subnet_stim_ovs[s]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(sl.stim_scale_off +
                        static_cast<uint32_t>(ov.stim_idx) * B_stride + b,
                    ov.values[batch_rows[b]]);
          }
        }
      }

      // 4. Initial state x
      if (!cfg_.initial_states.empty() && s < cfg_.initial_states.size() &&
          !cfg_.initial_states[s].empty()) {
        if (cfg_.initial_states[s].size() == state_sz) {
          const float *ic = cfg_.initial_states[s].data();
          for (size_t k = 0; k < state_sz; ++k) {
            for (uint32_t b = 0u; b < B_batch; ++b) {
              write_f(sl.x_off + static_cast<uint32_t>(k) * B_stride + b,
                      ic[k]);
            }
          }
        } else {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            const float *ic =
                cfg_.initial_states[s].data() + batch_rows[b] * state_sz;
            for (size_t k = 0; k < state_sz; ++k) {
              write_f(sl.x_off + static_cast<uint32_t>(k) * B_stride + b,
                      ic[k]);
            }
          }
        }
      }

      // 5. RNG state & optional OU init_eta
      if (sl.noise_active) {
        const bool has_rseeds = !cfg_.row_seeds.empty();
        for (uint32_t b = 0u; b < B_batch; ++b) {
          const size_t row = batch_rows[b];
          uint64_t l_seed = cfg_.seed;
          uint64_t l_sidx = cfg_.shared_noise ? 0u : static_cast<uint64_t>(row);
          if (has_rseeds) {
            l_seed = cfg_.shared_noise ? cfg_.row_seeds[0] : cfg_.row_seeds[row];
            l_sidx = 0u;
          }
          if (sl.eff_rng_kind == RngKind::Philox4x32) {
            const uint64_t key = tvb::philox4x32_sweep_key(l_seed, l_sidx);
            sim_dst[sl.philox_key_off + 0u * B_stride + b] =
                static_cast<uint32_t>(key & 0xFFFFFFFFull);
            sim_dst[sl.philox_key_off + 1u * B_stride + b] =
                static_cast<uint32_t>(key >> 32);
          } else if (sl.eff_rng_kind == RngKind::NumPyMT19937) {
            tvb::NumPyMT19937 mt;
            if (!has_rseeds && !cfg_.has_seed && sn.noise.has_mt_state &&
                (cfg_.n_sweep == 1 || cfg_.shared_noise)) {
              mt.set_state(sn.noise.mt_state);
            } else {
              const uint64_t s0 = has_rseeds ? l_seed : cfg_.seed;
              const uint64_t r0 =
                  has_rseeds ? 0u : (cfg_.shared_noise ? 0u : row);
              mt.seed(sweep_detail::mix_mt_seed(
                  s0, r0, static_cast<uint64_t>(s), sn.noise.seed));
            }
            const tvb::NumPyMT19937State mst = mt.get_state();
            for (size_t k = 0; k < 624u; ++k) {
              sim_dst[sl.mt_state_off + static_cast<uint32_t>(k) * B_stride + b] =
                  mst.key[k];
            }
            sim_dst[sl.mt_state_off + 624u * B_stride + b] =
                static_cast<uint32_t>(mst.pos);
            sim_dst[sl.mt_state_off + 625u * B_stride + b] =
                static_cast<uint32_t>(mst.has_gauss);
            uint64_t cb_bits = 0u;
            std::memcpy(&cb_bits, &mst.cached_gauss, 8);
            sim_dst[sl.mt_state_off + 626u * B_stride + b] =
                static_cast<uint32_t>(cb_bits & 0xFFFFFFFFull);
            sim_dst[sl.mt_state_off + 627u * B_stride + b] =
                static_cast<uint32_t>(cb_bits >> 32);
          }
        }
        if (sl.coloured && !has_rseeds && !cfg_.has_seed &&
            !sn.noise.init_eta.empty()) {
          const size_t int_elems = static_cast<size_t>(sn.n_int_svar) * nm;
          for (size_t k = 0; k < int_elems; ++k) {
            const double ev = sn.noise.init_eta[k];
            for (uint32_t b = 0u; b < B_batch; ++b) {
              write_f64_words(&sim_dst[sl.ou_eta_off +
                                       (static_cast<uint32_t>(k) * B_stride + b) * 2u],
                              ev);
            }
          }
        }
        if (sl.has_nsig_ov && sl.nsig_w_off != 0xFFFFFFFFu) {
          const size_t node_modes =
              static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
          for (size_t k = 0; k < state_sz; ++k) {
            const float base_nv =
                (k < sn.noise.nsig_full.size()) ? sn.noise.nsig_full[k] : 0.0f;
            for (uint32_t b = 0u; b < B_batch; ++b) {
              write_f(sl.nsig_w_off + static_cast<uint32_t>(k) * B_stride + b,
                      base_nv);
            }
          }
          for (size_t ov_i : pre_.subnet_nsig_ovs[s]) {
            const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
            const int sv_beg = (ov.param_idx == -1) ? 0 : ov.param_idx;
            const int sv_end =
                (ov.param_idx == -1) ? sn.n_svar : (ov.param_idx + 1);
            const int nd_beg = (ov.node_idx == -1) ? 0 : ov.node_idx;
            const int nd_end =
                (ov.node_idx == -1) ? sn.n_nodes : (ov.node_idx + 1);
            for (int sv = sv_beg; sv < sv_end; ++sv) {
              for (int nd = nd_beg; nd < nd_end; ++nd) {
                for (int md = 0; md < sn.n_modes; ++md) {
                  const size_t flat_idx =
                      static_cast<size_t>(sv) * node_modes +
                      static_cast<size_t>(nd) * static_cast<size_t>(sn.n_modes) +
                      static_cast<size_t>(md);
                  for (uint32_t b = 0u; b < B_batch; ++b) {
                    write_f(sl.nsig_w_off +
                                static_cast<uint32_t>(flat_idx) * B_stride + b,
                            ov.values[batch_rows[b]]);
                  }
                }
              }
            }
          }
        }
        if (sl.has_noise_scale_ov && sl.noise_scale_off != 0xFFFFFFFFu) {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            float sc = 1.0f;
            for (size_t ov_i : pre_.subnet_noise_scale_ovs[s]) {
              sc *= cfg_.overrides[ov_i].values[batch_rows[b]];
            }
            write_f(sl.noise_scale_off + b, sc);
          }
        }
      }
    }

    // 6. Projections cfp, scale, cv_w, idelays_w
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      const CompiledProjection &p = net_.projections[pi];
      const CompiledSubnet &src = net_.subnets[static_cast<size_t>(p.src_subnet)];
      const ProjLayout &pl = ap.projs[pi];
      for (size_t k = 0; k < p.coupling_params.size(); ++k) {
        const float v = p.coupling_params[k];
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(pl.cfp_off + static_cast<uint32_t>(k) * B_stride + b, v);
        }
      }
      for (size_t ov_i : pre_.proj_param_ovs[pi]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(pl.cfp_off + static_cast<uint32_t>(ov.param_idx) * B_stride + b,
                  ov.values[batch_rows[b]]);
        }
      }
      for (uint32_t b = 0u; b < B_batch; ++b) {
        write_f(pl.scale_off + b, p.scale);
      }
      for (size_t ov_i : pre_.proj_scale_ovs[pi]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(pl.scale_off + b, ov.values[batch_rows[b]]);
        }
      }
      if (pl.has_cv_ov) {
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(pl.cv_w_off + b, p.cv);
        }
        for (size_t ov_i : pre_.proj_cv_ovs[pi]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(pl.cv_w_off + b, ov.values[batch_rows[b]]);
          }
        }
        const size_t nnz = p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back());
        const uint32_t h_cap = pre_.eff_H_cap.empty()
                                   ? src.H_cap
                                   : pre_.eff_H_cap[static_cast<size_t>(p.src_subnet)];
        const uint32_t max_delay = (h_cap > 0u) ? (h_cap - 1u) : 0u;
        for (uint32_t b = 0u; b < B_batch; ++b) {
          float cv_val = p.cv;
          std::memcpy(&cv_val, &sim_dst[pl.cv_w_off + b], sizeof(float));
          for (size_t nz = 0; nz < nnz; ++nz) {
            uint32_t d = static_cast<uint32_t>(p.idelays[nz]);
            if (!p.lengths.empty() && cv_val > 0.0f && src.dt > 0.0) {
              const double dm =
                  static_cast<double>(p.lengths[nz]) /
                  (static_cast<double>(cv_val) * src.dt);
              d = static_cast<uint32_t>(std::max<double>(0.0, std::rint(dm)));
              if (max_delay > 0u && d > max_delay) d = max_delay;
            }
            sim_dst[pl.idelays_w_off + static_cast<uint32_t>(nz) * B_stride + b] = d;
          }
        }
      }
    }
  }

  void populate_mon_feat_arena(const ArenaPlan &ap,
                               const std::vector<size_t> &batch_rows,
                               uint32_t *mf_dst) {
    const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
    const uint32_t B_stride = b_stride_cap_;

    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const MonLayout &ml = ap.mons[mi];
      if (ml.is_bw && ml.mf_state_off != 0xFFFFFFFFu) {
        const uint32_t ns = static_cast<uint32_t>(cm.n_space);
        for (uint32_t r = 0u; r < ns; ++r) {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f64_words(&mf_dst[ml.mf_state_off + ((1u * ns + r) * B_stride + b) * 2u], 1.0);
            write_f64_words(&mf_dst[ml.mf_state_off + ((2u * ns + r) * B_stride + b) * 2u], 1.0);
            write_f64_words(&mf_dst[ml.mf_state_off + ((3u * ns + r) * B_stride + b) * 2u], 1.0);
          }
        }
      }
      if (ml.is_proj && cm.obsnoise.kind != NoiseKind::None &&
          ml.eff_obs_rng != RngKind::None) {
        if (ml.has_obs_scale_ov && ml.proj_obs_scale_off != 0xFFFFFFFFu) {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            float sc = 1.0f;
            for (size_t ov_i : pre_.mon_obsnoise_scale_ovs[mi]) {
              sc *= cfg_.overrides[ov_i].values[batch_rows[b]];
            }
            mf_dst[ml.proj_obs_scale_off + b] = f32_bits(sc);
          }
        }
        const bool has_rseeds = !cfg_.row_seeds.empty();
        const bool has_cfg_seed = cfg_.has_seed;
        const bool reseed_proj = has_rseeds || !cfg_.shared_noise || has_cfg_seed;
        const bool ignore_init_eta = has_rseeds || has_cfg_seed;
        for (uint32_t b = 0u; b < B_batch; ++b) {
          const uint64_t row = static_cast<uint64_t>(batch_rows[b]);
          const uint64_t row_arg = cfg_.shared_noise ? 0u : row;
          uint64_t pkey = 0u;
          tvb::NumPyMT19937 mt;
          if (ml.eff_obs_rng == RngKind::Philox4x32) {
            if (!reseed_proj) {
              pkey = cm.obsnoise.seed;
            } else if (has_rseeds) {
              const uint64_t rseed =
                  cfg_.shared_noise ? cfg_.row_seeds[0]
                                    : cfg_.row_seeds[static_cast<size_t>(row)];
              pkey = tvb::philox4x32_sweep_key(
                  rseed, cm.obsnoise.seed ^ (static_cast<uint64_t>(mi) << 32));
            } else if (has_cfg_seed) {
              pkey = tvb::philox4x32_sweep_key(
                  cfg_.seed, (cm.obsnoise.seed ^ row_arg) ^
                                 (static_cast<uint64_t>(mi) << 32));
            } else {
              pkey = tvb::philox4x32_sweep_key(cm.obsnoise.seed, row);
            }
            mf_dst[ml.proj_pkey_off + 0u * B_stride + b] =
                static_cast<uint32_t>(pkey & 0xFFFFFFFFull);
            mf_dst[ml.proj_pkey_off + 1u * B_stride + b] =
                static_cast<uint32_t>(pkey >> 32);
          } else if (ml.eff_obs_rng == RngKind::NumPyMT19937) {
            if (!reseed_proj || (!has_rseeds && !has_cfg_seed &&
                                 cm.obsnoise.has_mt_state &&
                                 (cfg_.n_sweep == 1 || cfg_.shared_noise))) {
              if (cm.obsnoise.has_mt_state) {
                mt.set_state(cm.obsnoise.mt_state);
              } else {
                mt.seed(sweep_detail::mix_mt_seed(
                    cm.obsnoise.seed, 0u, static_cast<uint64_t>(mi), 0u));
              }
            } else if (has_rseeds) {
              const uint64_t rseed =
                  cfg_.shared_noise ? cfg_.row_seeds[0]
                                    : cfg_.row_seeds[static_cast<size_t>(row)];
              mt.seed(sweep_detail::mix_mt_seed(rseed, 0u,
                                                static_cast<uint64_t>(mi),
                                                cm.obsnoise.seed));
            } else if (has_cfg_seed) {
              mt.seed(sweep_detail::mix_mt_seed(
                  cfg_.seed, row_arg, static_cast<uint64_t>(mi),
                  cm.obsnoise.seed));
            } else {
              mt.seed(sweep_detail::mix_mt_seed(cm.obsnoise.seed, row,
                                                static_cast<uint64_t>(mi), 0u));
            }
            const tvb::NumPyMT19937State mst = mt.get_state();
            for (size_t k = 0; k < 624u; ++k) {
              mf_dst[ml.proj_mt_off + static_cast<uint32_t>(k) * B_stride + b] =
                  mst.key[k];
            }
            mf_dst[ml.proj_mt_off + 624u * B_stride + b] =
                static_cast<uint32_t>(mst.pos);
            mf_dst[ml.proj_mt_off + 625u * B_stride + b] =
                static_cast<uint32_t>(mst.has_gauss);
            uint64_t cb_bits = 0u;
            std::memcpy(&cb_bits, &mst.cached_gauss, 8);
            mf_dst[ml.proj_mt_off + 626u * B_stride + b] =
                static_cast<uint32_t>(cb_bits & 0xFFFFFFFFull);
            mf_dst[ml.proj_mt_off + 627u * B_stride + b] =
                static_cast<uint32_t>(cb_bits >> 32);
          }

          if (cm.obsnoise.ntau > 0.0 && cm.n_sensors > 0 && cm.n_voi > 0) {
            const size_t ns_sz = static_cast<size_t>(cm.n_sensors);
            const size_t nv_sz = static_cast<size_t>(cm.n_voi);
            const size_t vs = ns_sz * nv_sz;
            const bool allow_init_eta = (!reseed_proj) || (!ignore_init_eta);
            if (allow_init_eta && cm.obsnoise.init_eta.size() == vs) {
              for (size_t idx_sv = 0; idx_sv < vs; ++idx_sv) {
                write_f64_words(&mf_dst[ml.proj_eta_off +
                                        (static_cast<uint32_t>(idx_sv) * B_stride + b) * 2u],
                                cm.obsnoise.init_eta[idx_sv]);
              }
            } else if (allow_init_eta && cm.obsnoise.init_eta.size() == ns_sz) {
              for (size_t s_i = 0; s_i < ns_sz; ++s_i) {
                for (size_t v_i = 0; v_i < nv_sz; ++v_i) {
                  const size_t idx_sv = s_i * nv_sz + v_i;
                  write_f64_words(&mf_dst[ml.proj_eta_off +
                                          (static_cast<uint32_t>(idx_sv) * B_stride + b) * 2u],
                                  cm.obsnoise.init_eta[s_i]);
                }
              }
            } else {
              std::vector<double> sens_eta(static_cast<size_t>(cm.n_sensors), 0.0);
              if (ml.eff_obs_rng == RngKind::Philox4x32) {
                mon_detail::fill_philox_normals_f64(
                    sens_eta.data(), static_cast<size_t>(cm.n_sensors), pkey,
                    ~uint64_t{0}, 0x80000000u | cm.monitor_idx);
              } else {
                mt.fill_normals_f64(sens_eta.data(),
                                    static_cast<size_t>(cm.n_sensors));
                // Save updated MT state after initial OU eta draw
                const tvb::NumPyMT19937State mst2 = mt.get_state();
                for (size_t k = 0; k < 624u; ++k) {
                  mf_dst[ml.proj_mt_off + static_cast<uint32_t>(k) * B_stride + b] =
                      mst2.key[k];
                }
                mf_dst[ml.proj_mt_off + 624u * B_stride + b] =
                    static_cast<uint32_t>(mst2.pos);
                mf_dst[ml.proj_mt_off + 625u * B_stride + b] =
                    static_cast<uint32_t>(mst2.has_gauss);
                uint64_t cb_bits = 0u;
                std::memcpy(&cb_bits, &mst2.cached_gauss, 8);
                mf_dst[ml.proj_mt_off + 626u * B_stride + b] =
                    static_cast<uint32_t>(cb_bits & 0xFFFFFFFFull);
                mf_dst[ml.proj_mt_off + 627u * B_stride + b] =
                    static_cast<uint32_t>(cb_bits >> 32);
              }
              for (int s_i = 0; s_i < cm.n_sensors; ++s_i) {
                const double ev = sens_eta[static_cast<size_t>(s_i)];
                for (int v_i = 0; v_i < cm.n_voi; ++v_i) {
                  const uint32_t idx_sv = static_cast<uint32_t>(
                      s_i * cm.n_voi + v_i);
                  write_f64_words(&mf_dst[ml.proj_eta_off +
                                          (idx_sv * B_stride + b) * 2u],
                                  ev);
                }
              }
            }
          }
        }
      }
    }
  }

  void record_zero_coupling(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                            bool post_c, uint32_t &cmd_count) {
    const CompiledSubnet &sn = net_.subnets[s];
    const uint32_t tot = static_cast<uint32_t>(sn.n_cvar) *
                         static_cast<uint32_t>(sn.n_nodes) *
                         static_cast<uint32_t>(sn.n_modes) * B_batch;
    if (tot == 0u) return;
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = 1u;
    pc.u1 = post_c ? 1u : 0u;
    dispatch_core(2u, pc, tot);
    ++cmd_count;
  }

  void record_copy_coupling(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                            bool to_post_c, uint32_t &cmd_count) {
    const CompiledSubnet &sn = net_.subnets[s];
    const uint32_t tot = static_cast<uint32_t>(sn.n_cvar) *
                         static_cast<uint32_t>(sn.n_nodes) *
                         static_cast<uint32_t>(sn.n_modes) * B_batch;
    if (tot == 0u) return;
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = 2u;
    pc.u1 = to_post_c ? 1u : 0u;
    dispatch_core(2u, pc, tot);
    ++cmd_count;
  }

  void record_apply_projection(const ArenaPlan &ap, uint32_t B_batch, size_t pi,
                               uint64_t t_abs_cur, bool stage2,
                               bool write_post_c, uint32_t &cmd_count) {
    const CompiledProjection &p = net_.projections[pi];
    const ProjLayout &pl = ap.projs[pi];
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net_.subnets[src_i];
    const CompiledSubnet &tgt = net_.subnets[tgt_i];
    const SubnetLayout &src_sl = ap.subnets[src_i];
    const SubnetLayout &tgt_sl = ap.subnets[tgt_i];

    const uint32_t H_cap = src_sl.H_cap;
    const uint64_t Hm1 = static_cast<uint64_t>(H_cap - 1u);
    const uint32_t Ksrc = src.K;
    const bool mr_interp = (!stage2) && (Ksrc > 1u) && (!p.is_intra);
    const uint64_t t1 = t_abs_cur + 1u;

    uint32_t base_slot = 0u;
    float mr_alpha = 0.0f;
    if (stage2) {
      base_slot = static_cast<uint32_t>(t_abs_cur & Hm1);
    } else if (mr_interp) {
      base_slot = static_cast<uint32_t>(((t1 - 1u) / Ksrc) & Hm1);
      mr_alpha = static_cast<float>((t1 - 1u) % Ksrc) / static_cast<float>(Ksrc);
    } else {
      const uint64_t intra_base =
          (net_.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      base_slot = static_cast<uint32_t>(intra_base & Hm1);
    }

    if (stage2 && src.hist_space == SpaceKind::RoiPooled &&
        !src.hist_cvars.empty()) {
      const uint32_t hnm = static_cast<uint32_t>(src.hist_n_nodes) *
                           static_cast<uint32_t>(src.n_modes);
      PushConstants pcr{};
      pcr.idx0 = static_cast<uint32_t>(src_i);
      pcr.idx1 = src_sl.xi_off;
      pcr.idx2 = src_sl.src_xi_roi_off;
      pcr.u0 = 1u;
      dispatch_core(1u, pcr,
                    static_cast<uint32_t>(src.hist_cvars.size()) * hnm *
                        B_batch);
      compute_barrier();
      ++cmd_count;
    }

    const bool tgt_state_is_roi =
        (p.has_pre && p.tgt_state_space == SpaceKind::RoiPooled);
    const uint32_t flags_u1 =
        (stage2 ? 1u : 0u) | (write_post_c ? 2u : 0u);
    const uint32_t nm_tgt = checked_mul_u32(static_cast<size_t>(tgt.n_nodes),
                                            static_cast<size_t>(tgt.n_modes),
                                            "proj nm_tgt");

    if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic ||
        p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
      for (size_t ch = 0; ch < p.channels.size(); ++ch) {
        if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
          PushConstants p1{};
          p1.idx0 = static_cast<uint32_t>(pi);
          p1.idx1 = base_slot;
          p1.idx2 = pl.roi_c_off;
          p1.u0 = 1u;
          p1.u1 = flags_u1;
          p1.u2 = mr_interp ? 1u : 0u;
          p1.u3 = src_sl.src_xi_roi_off;
          p1.f0 = f32_bits(mr_alpha);
          p1.f1 = static_cast<uint32_t>(ch);
          dispatch_core(3u, p1,
                        checked_mul_u32(static_cast<size_t>(src.n_modes),
                                        B_batch, "presig mosaic p1"));
          compute_barrier();
          ++cmd_count;

          PushConstants p0 = p1;
          p0.u0 = 0u;
          dispatch_core(3u, p0,
                        checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                         static_cast<size_t>(tgt.n_modes),
                                         B_batch, "presig mosaic p0"));
          compute_barrier();
          ++cmd_count;
        } else {
          PushConstants p0{};
          p0.idx0 = static_cast<uint32_t>(pi);
          p0.idx1 = base_slot;
          p0.idx2 = pl.roi_c_off;
          p0.u0 = 0u;
          p0.u1 = flags_u1;
          p0.u2 = mr_interp ? 1u : 0u;
          p0.u3 = src_sl.src_xi_roi_off;
          p0.f0 = f32_bits(mr_alpha);
          p0.f1 = static_cast<uint32_t>(ch);
          dispatch_core(3u, p0,
                        checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                         static_cast<size_t>(tgt.n_modes),
                                         B_batch, "presig classic p0"));
          compute_barrier();
          ++cmd_count;

          if (tgt.n_cvar >= 2 && p.channels[ch].tgt_cvar == 0) {
            PushConstants p1 = p0;
            p1.u0 = 1u;
            p1.u2 = 1u;
            dispatch_core(
                3u, p1,
                checked_mul_u32(nm_tgt, B_batch, "presig classic p1"));
            compute_barrier();
            ++cmd_count;
          }
        }
      }
      if (pl.csr_row_is_roi) {
        for (size_t ch = 0; ch < p.channels.size(); ++ch) {
          PushConstants p3{};
          p3.idx0 = static_cast<uint32_t>(pi);
          p3.idx2 = pl.roi_c_off;
          p3.u0 = 3u;
          p3.u1 = flags_u1;
          p3.f1 = static_cast<uint32_t>(ch);
          dispatch_core(2u, p3,
                        checked_mul_u32(nm_tgt, B_batch, "presig roi expand"));
          compute_barrier();
          ++cmd_count;
        }
      }
      return;
    }

    for (size_t ch = 0; ch < p.channels.size(); ++ch) {
      if (tgt_state_is_roi) {
        const uint32_t rm = checked_mul_u32(static_cast<size_t>(tgt.n_rois),
                                            static_cast<size_t>(tgt.n_modes),
                                            "proj tgt roi_rm");
        PushConstants pcr{};
        pcr.idx0 = static_cast<uint32_t>(tgt_i);
        pcr.idx1 = stage2 ? tgt_sl.xi_off : tgt_sl.x_off;
        pcr.idx2 = tgt_sl.tgt_x_roi_off;
        pcr.u0 = 0u;
        pcr.u1 =
            static_cast<uint32_t>(std::max(0, p.channels[ch].tgt_state_cvar));
        dispatch_core(1u, pcr, checked_mul_u32(rm, B_batch, "proj tgt roi pool"));
        compute_barrier();
        ++cmd_count;
      }

      PushConstants pc{};
      pc.idx0 = static_cast<uint32_t>(pi);
      pc.idx1 = base_slot;
      pc.idx2 = pl.roi_c_off;
      pc.idx3 = tgt_sl.tgt_x_roi_off;
      pc.u0 = 0u;
      pc.u1 = flags_u1;
      pc.u2 = mr_interp ? 1u : 0u;
      pc.u3 = src_sl.src_xi_roi_off;
      pc.f0 = f32_bits(mr_alpha);
      pc.f1 = static_cast<uint32_t>(ch);
      dispatch_core(2u, pc,
                    checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                     static_cast<size_t>(tgt.n_modes), B_batch,
                                     "proj csr channel"));
      compute_barrier();
      ++cmd_count;

      if (pl.csr_row_is_roi) {
        PushConstants p3{};
        p3.idx0 = static_cast<uint32_t>(pi);
        p3.idx2 = pl.roi_c_off;
        p3.u0 = 3u;
        p3.u1 = flags_u1;
        p3.f1 = static_cast<uint32_t>(ch);
        dispatch_core(2u, p3,
                      checked_mul_u32(nm_tgt, B_batch, "proj roi expand"));
        compute_barrier();
        ++cmd_count;
      }
    }
  }

  void record_coupling_stimuli(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                               uint64_t t_abs_cur, uint64_t stim_step_cur,
                               uint32_t &cmd_count) {
    const CompiledSubnet &sn = net_.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "c_stim nm");
    const uint32_t threads = checked_mul_u32(nm, B_batch, "c_stim threads");
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::CouplingSlot || st.target_indices.empty()) {
        continue;
      }
      const uint64_t idx =
          (st.continuous_time ? t_abs_cur : stim_step_cur) + 1u;
      PushConstants pc{};
      pc.idx0 = sl.stim_start_idx + static_cast<uint32_t>(st_i);
      pc.u0 = static_cast<uint32_t>(idx & 0xFFFFFFFFull);
      pc.u1 = static_cast<uint32_t>(idx >> 32);
      dispatch_core(5u, pc, threads);
      compute_barrier();
      ++cmd_count;
    }
  }

  void record_apply_projections_fast(const ArenaPlan &ap, uint32_t B_batch,
                                     uint64_t t_abs_cur, bool two_step,
                                     uint32_t &cmd_count) {
    if (net_.projections.empty()) return;
    std::vector<std::vector<uint8_t>> wrote_since_barrier(net_.subnets.size());
    for (size_t s = 0; s < net_.subnets.size(); ++s) {
      wrote_since_barrier[s].assign(
          static_cast<size_t>(std::max(0, net_.subnets[s].n_cvar)), 0u);
    }
    bool pending = false;

    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      const CompiledProjection &p = net_.projections[pi];
      const ProjLayout &pl = ap.projs[pi];
      const size_t src_i = static_cast<size_t>(p.src_subnet);
      const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
      const CompiledSubnet &src = net_.subnets[src_i];
      const CompiledSubnet &tgt = net_.subnets[tgt_i];
      const SubnetLayout &src_sl = ap.subnets[src_i];
      const SubnetLayout &tgt_sl = ap.subnets[tgt_i];
      const uint32_t H_cap = src_sl.H_cap;
      const uint64_t Hm1 = static_cast<uint64_t>(H_cap - 1u);
      const uint32_t Ksrc = src.K;
      const uint64_t t1 = t_abs_cur + 1u;
      const bool mr_interp = (!two_step) && (Ksrc > 1u) && (!p.is_intra);

      uint32_t base_slot = 0u;
      float mr_alpha = 0.0f;
      if (mr_interp) {
        base_slot = static_cast<uint32_t>(((t1 - 1u) / Ksrc) & Hm1);
        mr_alpha =
            static_cast<float>((t1 - 1u) % Ksrc) / static_cast<float>(Ksrc);
      } else {
        const uint64_t intra_base =
            (net_.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
             p.is_intra)
                ? (t1 / Ksrc - 2u)
                : ((t1 - 1u) / Ksrc - 1u);
        base_slot = static_cast<uint32_t>(intra_base & Hm1);
      }

      const bool tgt_state_is_roi =
          (!two_step && p.has_pre && p.tgt_state_space == SpaceKind::RoiPooled);
      for (size_t ch = 0; ch < p.channels.size(); ++ch) {
        const size_t tcv = static_cast<size_t>(p.channels[ch].tgt_cvar);
        if (tgt_state_is_roi || wrote_since_barrier[tgt_i][tcv] != 0u) {
          if (pending) {
            compute_barrier();
            for (auto &vec : wrote_since_barrier) {
              std::fill(vec.begin(), vec.end(), 0u);
            }
            pending = false;
          }
        }
        if (tgt_state_is_roi) {
          const uint32_t rm =
              checked_mul_u32(static_cast<size_t>(tgt.n_rois),
                              static_cast<size_t>(tgt.n_modes),
                              "proj_fast tgt roi_rm");
          PushConstants pcr{};
          pcr.idx0 = static_cast<uint32_t>(tgt_i);
          pcr.idx1 = tgt_sl.x_off;
          pcr.idx2 = tgt_sl.tgt_x_roi_off;
          pcr.u0 = 0u;
          pcr.u1 = static_cast<uint32_t>(
              std::max(0, p.channels[ch].tgt_state_cvar));
          dispatch_core(1u, pcr,
                        checked_mul_u32(rm, B_batch, "proj_fast tgt roi pool"));
          compute_barrier();
          ++cmd_count;
        }

        const bool first_touch =
            (pi < ap.proj_ch_first_touch.size() &&
             ch < ap.proj_ch_first_touch[pi].size() &&
             ap.proj_ch_first_touch[pi][ch] != 0u);
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(pi);
        pc.idx1 = base_slot;
        pc.idx2 = two_step ? tgt_sl.c2_off : pl.roi_c_off;
        pc.idx3 = tgt_sl.tgt_x_roi_off;
        pc.u0 = two_step ? 4u : 0u;
        pc.u1 = first_touch ? 4u : 0u;
        pc.u2 = mr_interp ? 1u : 0u;
        pc.u3 = src_sl.src_xi_roi_off;
        pc.f0 = f32_bits(mr_alpha);
        pc.f1 = static_cast<uint32_t>(ch);
        dispatch_core(2u, pc,
                      checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                       static_cast<size_t>(tgt.n_modes),
                                       B_batch, "proj_fast csr channel"));
        ++cmd_count;
        wrote_since_barrier[tgt_i][tcv] = 1u;
        pending = true;
      }
    }
    if (pending) compute_barrier();
  }

  void record_zero_sd_stim(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                           uint32_t &cmd_count, bool emit_barrier = true) {
    const CompiledSubnet &sn = net_.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (!sl.has_sd_stim) return;
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "zero_sd nm");
    PushConstants pz{};
    pz.idx0 = static_cast<uint32_t>(s);
    pz.u0 = 11u;
    dispatch_core(7u, pz,
                  checked_mul3_u32(static_cast<size_t>(sn.n_svar), nm, B_batch,
                                   "zero_sd threads"));
    if (emit_barrier) compute_barrier();
    ++cmd_count;
  }

  bool record_apply_sd_stimuli(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                               uint64_t sub_step, uint64_t stim_step_cur,
                               uint32_t &cmd_count,
                               bool emit_final_barrier = true) {
    const CompiledSubnet &sn = net_.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (!sl.has_sd_stim) return false;
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "sd_stim nm");
    const uint32_t threads = checked_mul_u32(nm, B_batch, "sd_stim threads");
    bool any_sd = false;
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::StateDerivative ||
          st.target_indices.empty()) {
        continue;
      }
      if (any_sd) {
        compute_barrier();
      }
      any_sd = true;
      const uint64_t idx = st.continuous_time ? sub_step : stim_step_cur;
      PushConstants pc{};
      pc.idx0 = sl.stim_start_idx + static_cast<uint32_t>(st_i);
      pc.u0 = static_cast<uint32_t>(idx & 0xFFFFFFFFull);
      pc.u1 = static_cast<uint32_t>(idx >> 32);
      dispatch_core(5u, pc, threads);
      ++cmd_count;
    }
    if (any_sd && emit_final_barrier) {
      compute_barrier();
    }
    return any_sd;
  }

  bool record_state_deriv_stimuli(const ArenaPlan &ap, uint32_t B_batch,
                                  size_t s, uint64_t sub_step,
                                  uint64_t stim_step_cur, uint32_t &cmd_count) {
    if (!ap.subnets[s].has_sd_stim) return false;
    record_zero_sd_stim(ap, B_batch, s, cmd_count, /*emit_barrier=*/true);
    return record_apply_sd_stimuli(ap, B_batch, s, sub_step, stim_step_cur,
                                   cmd_count, /*emit_final_barrier=*/true);
  }

  void record_local_coupling(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                             bool read_xi, uint32_t &cmd_count,
                             bool emit_barrier = true) {
    const CompiledSubnet &sn = net_.subnets[s];
    if (!sn.has_local_coupling) return;
    const size_t n_ch = std::max(sn.lc_sources.size(),
                                 static_cast<size_t>(sn.n_lc_channels));
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "local_coupling nm");
    const uint32_t tot =
        checked_mul3_u32(n_ch, nm, B_batch, "local_coupling tot");
    if (tot == 0u) return;
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = read_xi ? 1u : 0u;
    dispatch_core(4u, pc, tot);
    if (emit_barrier) compute_barrier();
    ++cmd_count;
  }

  void record_noise(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                    uint64_t step_ctr, uint32_t op, uint32_t &cmd_count,
                    bool emit_barrier = true) {
    const CompiledSubnet &sn = net_.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (!sl.noise_active) return;
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "noise nm");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = static_cast<uint32_t>(step_ctr & 0xFFFFFFFFull);
    pc.idx2 = static_cast<uint32_t>(step_ctr >> 32);
    pc.u0 = op;
    pc.u1 = 0u;
    pc.u2 = sl.nsig_w_off;
    pc.u3 = sl.noise_scale_off;
    const uint32_t n_threads =
        (sl.eff_rng_kind == RngKind::NumPyMT19937)
            ? B_batch
            : checked_mul3_u32(static_cast<size_t>(sn.n_svar), nm, B_batch,
                               "noise threads");
    dispatch_core(6u, pc, n_threads);
    if (emit_barrier) compute_barrier();
    ++cmd_count;
  }

  void record_integrate_op(size_t s, uint32_t op, bool use_noise, bool use_sd,
                           uint32_t B_batch, uint32_t &cmd_count,
                           bool emit_barrier = true) {
    const CompiledSubnet &sn = net_.subnets[s];
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "integrate nm");
    const uint32_t tot = checked_mul3_u32(static_cast<size_t>(sn.n_svar), nm,
                                          B_batch, "integrate tot");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = op;
    pc.u1 = use_noise ? 1u : 0u;
    pc.u2 = use_sd ? 1u : 0u;
    dispatch_core(7u, pc, tot);
    if (emit_barrier) compute_barrier();
    ++cmd_count;
  }

  void record_push_ring(const ArenaPlan &ap, uint32_t B_batch, size_t s,
                        uint32_t slot, uint32_t &cmd_count) {
    const CompiledSubnet &sn = net_.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (sn.hist_cvars.empty()) return;
    const uint32_t hnm = checked_mul_u32(static_cast<size_t>(sn.hist_n_nodes),
                                         static_cast<size_t>(sn.n_modes),
                                         "push_ring hnm");
    const uint32_t threads = checked_mul3_u32(sn.hist_cvars.size(), hnm,
                                              B_batch, "push_ring threads");
    if (sn.hist_space == SpaceKind::RoiPooled) {
      PushConstants pcr{};
      pcr.idx0 = static_cast<uint32_t>(s);
      pcr.idx1 = sl.x_off;
      pcr.idx2 = sl.roi_hist_tmp_off;
      pcr.u0 = 1u;
      dispatch_core(1u, pcr, threads);
      compute_barrier();
      ++cmd_count;
    }
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = slot;
    pc.idx2 = sl.roi_hist_tmp_off;
    pc.u0 = 1u;
    pc.u1 = 0u;
    dispatch_core(0u, pc, threads);
    compute_barrier();
    ++cmd_count;
  }

  void record_step_once_per_step(const ArenaPlan &ap, uint32_t B_batch,
                                 uint64_t t_abs_cur, uint64_t stim_step_cur,
                                 std::vector<uint64_t> &subnet_steps,
                                 uint32_t &cmd_count) {
    const size_t n_sn = net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      record_zero_coupling(ap, B_batch, s, false, cmd_count);
    }
    if (n_sn > 0u) compute_barrier();
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      record_apply_projection(ap, B_batch, pi, t_abs_cur, false, false,
                              cmd_count);
    }
    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t s = 0; s < n_sn; ++s) {
      record_coupling_stimuli(ap, B_batch, s, t_abs_cur, stim_step_cur,
                              cmd_count);
      if (pre_.has_pre_step_afferent_mon) {
        record_copy_coupling(ap, B_batch, s, false, cmd_count);
        compute_barrier();
      }
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
        const uint64_t sub_local = t1 / static_cast<uint64_t>(sn.K);
        const bool has_sd = record_state_deriv_stimuli(
            ap, B_batch, s, subnet_steps[s], stim_step_cur, cmd_count);
        if (sl.noise_active) {
          record_noise(ap, B_batch, s, sub_local, 0u, cmd_count);
        }
        switch (sn.integrator) {
          case IntegratorKind::Euler:
          case IntegratorKind::EulerStochastic: {
            record_local_coupling(ap, B_batch, s, false, cmd_count);
            dispatch_model(s, 0u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 0u, sl.noise_active, has_sd, B_batch,
                                cmd_count);
            break;
          }
          case IntegratorKind::Identity:
          case IntegratorKind::IdentityStochastic: {
            record_local_coupling(ap, B_batch, s, false, cmd_count);
            dispatch_model(s, 0u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 1u, sl.noise_active, has_sd, B_batch,
                                cmd_count);
            break;
          }
          case IntegratorKind::Heun:
          case IntegratorKind::HeunStochastic: {
            record_local_coupling(ap, B_batch, s, false, cmd_count);
            dispatch_model(s, 0u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 2u, sl.noise_active, has_sd, B_batch,
                                cmd_count);
            record_local_coupling(ap, B_batch, s, true, cmd_count);
            dispatch_model(s, 1u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 3u, sl.noise_active, has_sd, B_batch,
                                cmd_count);
            break;
          }
          case IntegratorKind::RK4: {
            record_local_coupling(ap, B_batch, s, false, cmd_count);
            dispatch_model(s, 0u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 4u, false, false, B_batch, cmd_count);

            record_local_coupling(ap, B_batch, s, true, cmd_count);
            dispatch_model(s, 2u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 5u, false, false, B_batch, cmd_count);

            record_local_coupling(ap, B_batch, s, true, cmd_count);
            dispatch_model(s, 3u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 6u, false, false, B_batch, cmd_count);

            record_local_coupling(ap, B_batch, s, true, cmd_count);
            dispatch_model(s, 4u, B_batch);
            compute_barrier();
            ++cmd_count;
            record_integrate_op(s, 7u, false, has_sd, B_batch, cmd_count);
            break;
          }
        }
        ++subnet_steps[s];
        const uint32_t slot = static_cast<uint32_t>((subnet_steps[s] - 1u) &
                                                    (sl.H_cap - 1u));
        record_push_ring(ap, B_batch, s, slot, cmd_count);
      } else if (net_.profile == ScientificProfile::MosaicLegacy &&
                 sn.K > 1u && sl.noise_active &&
                 sl.eff_rng_kind == RngKind::NumPyMT19937) {
        record_noise(ap, B_batch, s, 0u, 2u, cmd_count);
      }
    }
  }

  void record_step_per_stage(const ArenaPlan &ap, uint32_t B_batch,
                             uint64_t t_abs_cur, uint64_t stim_step_cur,
                             std::vector<uint64_t> &subnet_steps,
                             uint32_t &cmd_count) {
    const size_t n_sn = net_.subnets.size();
    const uint64_t t1 = t_abs_cur + 1u;
    std::vector<uint8_t> has_sd(n_sn, 0u);

    // Stage 1: zero coupling -> projections -> grouped stimuli/noise/lc -> model -> integrate
    for (size_t s = 0; s < n_sn; ++s) {
      record_zero_coupling(ap, B_batch, s, false, cmd_count);
    }
    if (n_sn > 0u) compute_barrier();
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      record_apply_projection(ap, B_batch, pi, t_abs_cur, false, false,
                              cmd_count);
    }

    bool need_p1a_barrier = false;
    for (size_t s = 0; s < n_sn; ++s) {
      record_coupling_stimuli(ap, B_batch, s, t_abs_cur, stim_step_cur,
                              cmd_count);
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (sl.has_sd_stim) {
        record_zero_sd_stim(ap, B_batch, s, cmd_count, /*emit_barrier=*/false);
        need_p1a_barrier = true;
      }
      if (sl.noise_active) {
        record_noise(ap, B_batch, s, t1, 0u, cmd_count, /*emit_barrier=*/false);
        need_p1a_barrier = true;
      }
      if (sn.has_local_coupling) {
        record_local_coupling(ap, B_batch, s, false, cmd_count,
                              /*emit_barrier=*/false);
        need_p1a_barrier = true;
      }
    }
    if (need_p1a_barrier) compute_barrier();

    for (size_t s = 0; s < n_sn; ++s) {
      if (pre_.has_pre_step_afferent_mon) {
        record_copy_coupling(ap, B_batch, s, false, cmd_count);
      }
      if (ap.subnets[s].has_sd_stim) {
        has_sd[s] = record_apply_sd_stimuli(
                        ap, B_batch, s, subnet_steps[s], stim_step_cur,
                        cmd_count, /*emit_final_barrier=*/false)
                        ? 1u
                        : 0u;
      }
      dispatch_model(s, 0u, B_batch);
      ++cmd_count;
    }
    if (n_sn > 0u) compute_barrier();

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      const uint32_t op1 =
          (sn.integrator == IntegratorKind::Identity ||
           sn.integrator == IntegratorKind::IdentityStochastic)
              ? 10u
              : 2u;
      record_integrate_op(s, op1, sl.noise_active, has_sd[s] != 0u, B_batch,
                          cmd_count, /*emit_barrier=*/false);
    }
    if (n_sn > 0u) compute_barrier();

    // Stage 2: zero coupling -> projections -> grouped lc/c_stim -> Heun model -> integrate -> ring
    for (size_t s = 0; s < n_sn; ++s) {
      record_zero_coupling(ap, B_batch, s, false, cmd_count);
    }
    if (n_sn > 0u) compute_barrier();
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      record_apply_projection(ap, B_batch, pi, t_abs_cur, true, false,
                              cmd_count);
    }

    bool need_p2a_barrier = false;
    for (size_t s = 0; s < n_sn; ++s) {
      record_coupling_stimuli(ap, B_batch, s, t_abs_cur, stim_step_cur,
                              cmd_count);
      const CompiledSubnet &sn = net_.subnets[s];
      if ((sn.integrator == IntegratorKind::Heun ||
           sn.integrator == IntegratorKind::HeunStochastic) &&
          sn.has_local_coupling) {
        record_local_coupling(ap, B_batch, s, true, cmd_count,
                              /*emit_barrier=*/false);
        need_p2a_barrier = true;
      }
    }
    if (need_p2a_barrier) compute_barrier();

    bool any_heun_model = false;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        dispatch_model(s, 1u, B_batch);
        ++cmd_count;
        any_heun_model = true;
      }
    }
    if (any_heun_model) compute_barrier();

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        record_integrate_op(s, 3u, sl.noise_active, has_sd[s] != 0u, B_batch,
                            cmd_count, /*emit_barrier=*/false);
      } else {
        record_integrate_op(s, 9u, false, false, B_batch, cmd_count,
                            /*emit_barrier=*/false);
      }
    }
    if (n_sn > 0u) compute_barrier();

    bool need_roi_pool_bar = false;
    for (size_t s = 0; s < n_sn; ++s) {
      ++subnet_steps[s];
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (!sn.hist_cvars.empty() && sn.hist_space == SpaceKind::RoiPooled) {
        const uint32_t hnm = checked_mul_u32(static_cast<size_t>(sn.hist_n_nodes),
                                             static_cast<size_t>(sn.n_modes),
                                             "push_ring roi hnm");
        const uint32_t threads = checked_mul3_u32(
            sn.hist_cvars.size(), hnm, B_batch, "push_ring roi threads");
        PushConstants pcr{};
        pcr.idx0 = static_cast<uint32_t>(s);
        pcr.idx1 = sl.x_off;
        pcr.idx2 = sl.roi_hist_tmp_off;
        pcr.u0 = 1u;
        dispatch_core(1u, pcr, threads);
        ++cmd_count;
        need_roi_pool_bar = true;
      }
    }
    if (need_roi_pool_bar) compute_barrier();

    bool need_ring_push_bar = false;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (!sn.hist_cvars.empty()) {
        const uint32_t hnm = checked_mul_u32(static_cast<size_t>(sn.hist_n_nodes),
                                             static_cast<size_t>(sn.n_modes),
                                             "push_ring hnm");
        const uint32_t threads = checked_mul3_u32(
            sn.hist_cvars.size(), hnm, B_batch, "push_ring threads");
        const uint32_t slot =
            static_cast<uint32_t>((subnet_steps[s] - 1u) & (sl.H_cap - 1u));
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(s);
        pc.idx1 = slot;
        pc.idx2 = sl.roi_hist_tmp_off;
        pc.u0 = 1u;
        pc.u1 = 0u;
        dispatch_core(0u, pc, threads);
        ++cmd_count;
        need_ring_push_bar = true;
      }
    }
    if (need_ring_push_bar) compute_barrier();
  }

  void record_feat_online_if_in_window(const ArenaPlan &ap, uint32_t B_batch,
                                       size_t mi, int e_idx,
                                       uint32_t &cmd_count) {
    if (pre_.unique_feature_names.empty()) return;
    for (size_t slot : pre_.mon_to_feat_slots[mi]) {
      const FeatSlotLayout &fsl = ap.fslots[slot];
      if (e_idx < fsl.w_start || e_idx >= fsl.w_end) continue;
      if (fsl.n_series == 0u || fsl.w_len == 0u) continue;
      PushConstants pc{};
      pc.idx0 = static_cast<uint32_t>(slot);
      pc.u0 = static_cast<uint32_t>(e_idx - fsl.w_start);
      dispatch_core(13u, pc, fsl.n_series * B_batch);
      compute_barrier();
      ++cmd_count;
    }
  }

  enum class TwoStepMonMode { ModeA_SkipMid, ModeB_WinAvg2Step, ModeC_Split };

  TwoStepMonMode classify_2step_monitors(
      const ArenaPlan &ap, uint64_t t_abs_cur,
      const std::vector<uint64_t> &m_steps,
      const std::vector<int> &accum_cnt) const {
    if (plan_.monitors.empty()) return TwoStepMonMode::ModeA_SkipMid;
    const uint64_t t1 = t_abs_cur + 1u;
    bool has_winavg_2step = false;
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const MonLayout &ml = ap.mons[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      if (ml.is_point) {
        const uint64_t next_ms = m_steps[mi] + 1u;
        if (cm.istep > 1 &&
            (next_ms % static_cast<uint64_t>(cm.istep)) != 0u) {
          continue;
        }
        return TwoStepMonMode::ModeC_Split;
      }
      if (ml.is_window_avg && cm.sample_mode == SampleMode::WindowAverage &&
          cm.cadence_K == 1u &&
          (accum_cnt[mi] + 1) < std::max(1, cm.istep)) {
        has_winavg_2step = true;
        continue;
      }
      return TwoStepMonMode::ModeC_Split;
    }
    return has_winavg_2step ? TwoStepMonMode::ModeB_WinAvg2Step
                            : TwoStepMonMode::ModeA_SkipMid;
  }

  void advance_skipped_point_mons(const ArenaPlan &ap, uint64_t t1,
                                  std::vector<uint64_t> &m_steps) const {
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      if (!ap.mons[mi].is_point) continue;
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      // In ModeA/ModeB only is_point monitors could be skipped on t1.
      m_steps[mi] += 1u;
    }
  }

  void record_single_monitor_tick(const ArenaPlan &ap, uint32_t B_batch,
                                  size_t mi, std::vector<uint64_t> &m_steps,
                                  std::vector<int> &accum_cnt,
                                  std::vector<int> &bw_drive_cnt,
                                  std::vector<int> &bw_endpoints,
                                  std::vector<uint64_t> &proj_philox_step,
                                  std::vector<int> &emit_cursor,
                                  uint32_t &cmd_count) {
    const CompiledMonitor &cm = plan_.monitors[mi];
    const MonLayout &ml = ap.mons[mi];
    if (ml.is_point) {
      ++m_steps[mi];
      if (cm.istep <= 1 ||
          (m_steps[mi] % static_cast<uint64_t>(cm.istep)) == 0u) {
        const int e_idx = emit_cursor[mi];
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(e_idx);
        dispatch_core(8u, pc, ml.n_elem * B_batch);
        compute_barrier();
        ++cmd_count;
        record_feat_online_if_in_window(ap, B_batch, mi, e_idx, cmd_count);
        emit_cursor[mi] += 1;
      }
    } else if (ml.is_window_avg) {
      ++m_steps[mi];
      accum_cnt[mi] += 1;
      if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
        const uint32_t slot = static_cast<uint32_t>(
            (m_steps[mi] - 1u) % static_cast<uint64_t>(std::max(1, cm.istep)));
        const bool ready =
            (m_steps[mi] % static_cast<uint64_t>(std::max(1, cm.istep))) == 0u;
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(emit_cursor[mi]);
        pc.u0 = ready ? 1u : 0u;
        pc.u1 = slot;
        dispatch_core(9u, pc, ml.n_elem * B_batch);
        compute_barrier();
        ++cmd_count;
        if (ready) {
          record_feat_online_if_in_window(ap, B_batch, mi, emit_cursor[mi],
                                          cmd_count);
          emit_cursor[mi] += 1;
        }
      } else {
        const bool ready = (accum_cnt[mi] == std::max(1, cm.istep));
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(emit_cursor[mi]);
        pc.u0 = ready ? 1u : 0u;
        dispatch_core(9u, pc, ml.n_elem * B_batch);
        compute_barrier();
        ++cmd_count;
        if (ready) {
          accum_cnt[mi] = 0;
          record_feat_online_if_in_window(ap, B_batch, mi, emit_cursor[mi],
                                          cmd_count);
          emit_cursor[mi] += 1;
        }
      }
    } else if (ml.is_bold) {
      const int ii = std::max(1, cm.interim_istep);
      const int S = std::max(1, static_cast<int>(cm.hrf_kernel.size()));
      const uint32_t slot_i = static_cast<uint32_t>(accum_cnt[mi] % ii);
      accum_cnt[mi] += 1;
      ++m_steps[mi];
      const bool push_hrf = (accum_cnt[mi] >= ii);
      if (push_hrf) accum_cnt[mi] = 0;
      const int srow =
          static_cast<int>((m_steps[mi] / static_cast<uint64_t>(ii)) %
                           static_cast<uint64_t>(S)) -
          1;
      const uint32_t srow_mod =
          static_cast<uint32_t>((srow < 0) ? (srow + S) : srow);
      const bool emit_ready =
          (m_steps[mi] % static_cast<uint64_t>(std::max(1, cm.istep))) == 0u;

      PushConstants p0{};
      p0.idx0 = static_cast<uint32_t>(mi);
      p0.idx2 = srow_mod;
      p0.u0 = 0u;
      p0.u1 = push_hrf ? 1u : 0u;
      p0.u2 = slot_i;
      dispatch_core(10u, p0, ml.src_elems * B_batch);
      compute_barrier();
      ++cmd_count;

      if (emit_ready) {
        const int e_idx = emit_cursor[mi];
        if (cm.kind == MonitorKind::Bold) {
          PushConstants p1{};
          p1.idx0 = static_cast<uint32_t>(mi);
          p1.idx1 = static_cast<uint32_t>(e_idx);
          p1.idx2 = srow_mod;
          p1.u0 = 1u;
          dispatch_core(10u, p1, ml.src_elems * B_batch);
          compute_barrier();
          ++cmd_count;
        } else {
          PushConstants p2{};
          p2.idx0 = static_cast<uint32_t>(mi);
          p2.idx1 = static_cast<uint32_t>(e_idx);
          p2.idx2 = srow_mod;
          p2.u0 = 2u;
          dispatch_core(10u, p2, ml.src_elems * B_batch);
          compute_barrier();
          ++cmd_count;

          PushConstants p3{};
          p3.idx0 = static_cast<uint32_t>(mi);
          p3.idx1 = static_cast<uint32_t>(e_idx);
          p3.u0 = 3u;
          dispatch_core(10u, p3, ml.n_elem * B_batch);
          compute_barrier();
          ++cmd_count;
        }
        record_feat_online_if_in_window(ap, B_batch, mi, e_idx, cmd_count);
        emit_cursor[mi] += 1;
      }
    } else if (ml.is_bw) {
      const uint32_t total_bw = static_cast<uint32_t>(cm.n_space) * B_batch;
      PushConstants p0{};
      p0.idx0 = static_cast<uint32_t>(mi);
      p0.u0 = 0u;
      dispatch_core(11u, p0, total_bw);
      compute_barrier();
      ++cmd_count;

      bw_drive_cnt[mi] += 1;
      if (bw_drive_cnt[mi] >= std::max(1, cm.bw_drive_steps)) {
        bw_drive_cnt[mi] = 0;
        PushConstants p1{};
        p1.idx0 = static_cast<uint32_t>(mi);
        p1.u0 = 1u;
        dispatch_core(11u, p1, total_bw);
        compute_barrier();
        ++cmd_count;

        bw_endpoints[mi] += 2;
        if (bw_endpoints[mi] >= std::max(1, cm.bw_bold_steps) * 2) {
          bw_endpoints[mi] = 0;
          const int e_idx = emit_cursor[mi];
          PushConstants p2{};
          p2.idx0 = static_cast<uint32_t>(mi);
          p2.idx1 = static_cast<uint32_t>(e_idx);
          p2.u0 = 2u;
          dispatch_core(11u, p2, total_bw);
          compute_barrier();
          ++cmd_count;
          record_feat_online_if_in_window(ap, B_batch, mi, e_idx, cmd_count);
          emit_cursor[mi] += 1;
        }
      }
    } else if (ml.is_proj) {
      const uint32_t n_vs = static_cast<uint32_t>(cm.n_voi) *
                            static_cast<uint32_t>(cm.n_sensors);
      PushConstants p0{};
      p0.idx0 = static_cast<uint32_t>(mi);
      p0.u0 = 0u;
      dispatch_core(12u, p0, n_vs * B_batch);
      compute_barrier();
      ++cmd_count;

      ++m_steps[mi];
      accum_cnt[mi] += 1;
      const bool ready =
          (cm.sample_mode == SampleMode::ClassicZeroInitWindow)
              ? ((m_steps[mi] % static_cast<uint64_t>(std::max(1, cm.istep))) ==
                 0u)
              : (accum_cnt[mi] == std::max(1, cm.istep));
      if (ready) {
        accum_cnt[mi] = 0;
        const int e_idx = emit_cursor[mi];
        PushConstants p1{};
        p1.idx0 = static_cast<uint32_t>(mi);
        p1.u0 = 1u;
        dispatch_core(12u, p1, n_vs * B_batch);
        compute_barrier();
        ++cmd_count;

        if (cm.obsnoise.kind != NoiseKind::None &&
            ml.eff_obs_rng != RngKind::None && n_vs > 0u) {
          PushConstants p3{};
          p3.idx0 = static_cast<uint32_t>(mi);
          p3.idx2 =
              static_cast<uint32_t>(proj_philox_step[mi] & 0xFFFFFFFFull);
          p3.idx3 = static_cast<uint32_t>(proj_philox_step[mi] >> 32);
          p3.u0 = 3u;
          p3.u2 = ml.proj_obs_scale_off;
          const uint32_t obs_threads =
              (ml.eff_obs_rng == RngKind::NumPyMT19937)
                  ? B_batch
                  : (n_vs * B_batch);
          dispatch_core(12u, p3, obs_threads);
          compute_barrier();
          ++cmd_count;
          if (ml.eff_obs_rng == RngKind::Philox4x32) {
            proj_philox_step[mi] += 1u;
          }
        }

        PushConstants p2{};
        p2.idx0 = static_cast<uint32_t>(mi);
        p2.idx1 = static_cast<uint32_t>(e_idx);
        p2.u0 = 2u;
        dispatch_core(12u, p2, n_vs * B_batch);
        compute_barrier();
        ++cmd_count;
        record_feat_online_if_in_window(ap, B_batch, mi, e_idx, cmd_count);
        emit_cursor[mi] += 1;
      }
    }
  }

  void record_step_monitors_mode_b(const ArenaPlan &ap, uint32_t B_batch,
                                   uint64_t t_abs_cur,
                                   std::vector<uint64_t> &m_steps,
                                   std::vector<int> &accum_cnt,
                                   std::vector<int> &bw_drive_cnt,
                                   std::vector<int> &bw_endpoints,
                                   std::vector<uint64_t> &proj_philox_step,
                                   std::vector<int> &emit_cursor,
                                   uint32_t &cmd_count) {
    const uint64_t t1_next = t_abs_cur + 2u;
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const MonLayout &ml = ap.mons[mi];
      if (ml.is_window_avg && cm.sample_mode == SampleMode::WindowAverage &&
          cm.cadence_K == 1u) {
        m_steps[mi] += 2u;
        accum_cnt[mi] += 2;
        const bool ready = (accum_cnt[mi] == std::max(1, cm.istep));
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(emit_cursor[mi]);
        pc.u0 = ready ? 1u : 0u;
        pc.u2 = 1u;  // 2-sample mode reading xi_off (step t) + x_off (step t+1)
        dispatch_core(9u, pc, ml.n_elem * B_batch);
        compute_barrier();
        ++cmd_count;
        if (ready) {
          accum_cnt[mi] = 0;
          record_feat_online_if_in_window(ap, B_batch, mi, emit_cursor[mi],
                                          cmd_count);
          emit_cursor[mi] += 1;
        }
        continue;
      }
      if (cm.cadence_K > 1u &&
          (t1_next % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      record_single_monitor_tick(ap, B_batch, mi, m_steps, accum_cnt,
                                 bw_drive_cnt, bw_endpoints, proj_philox_step,
                                 emit_cursor, cmd_count);
    }
  }

  void record_step_monitors(const ArenaPlan &ap, uint32_t B_batch,
                            uint64_t t_abs_cur, std::vector<uint64_t> &m_steps,
                            std::vector<int> &accum_cnt,
                            std::vector<int> &bw_drive_cnt,
                            std::vector<int> &bw_endpoints,
                            std::vector<uint64_t> &proj_philox_step,
                            std::vector<int> &emit_cursor,
                            uint32_t &cmd_count) {
    if (plan_.monitors.empty()) return;
    if (pre_.has_post_step_afferent_mon) {
      for (size_t s = 0; s < net_.subnets.size(); ++s) {
        record_zero_coupling(ap, B_batch, s, true, cmd_count);
      }
      if (!net_.subnets.empty()) compute_barrier();
      for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
        record_apply_projection(ap, B_batch, pi, t_abs_cur + 1u, false, true,
                                cmd_count);
      }
    }

    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      record_single_monitor_tick(ap, B_batch, mi, m_steps, accum_cnt,
                                 bw_drive_cnt, bw_endpoints, proj_philox_step,
                                 emit_cursor, cmd_count);
    }
  }

  void record_finalize_monitors(const ArenaPlan &ap, uint32_t B_batch,
                                const std::vector<int> &accum_cnt,
                                std::vector<int> &emit_cursor,
                                uint32_t &cmd_count) {
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const MonLayout &ml = ap.mons[mi];
      if (!cm.flush_partial_tail || !ml.is_window_avg ||
          cm.sample_mode != SampleMode::WindowAverage || accum_cnt[mi] <= 0) {
        continue;
      }
      const int e_idx = emit_cursor[mi];
      PushConstants pc{};
      pc.idx0 = static_cast<uint32_t>(mi);
      pc.idx1 = static_cast<uint32_t>(e_idx);
      pc.u0 = 1u;
      pc.u1 = static_cast<uint32_t>(accum_cnt[mi]);
      pc.u2 = 2u;
      dispatch_core(9u, pc, ml.n_elem * B_batch);
      compute_barrier();
      ++cmd_count;
      record_feat_online_if_in_window(ap, B_batch, mi, e_idx, cmd_count);
      emit_cursor[mi] += 1;
    }
  }

  void record_feature_finalize(const ArenaPlan &ap, uint32_t B_batch,
                               uint32_t &cmd_count) {
    if (pre_.unique_feature_names.empty()) return;
    for (size_t slot = 0; slot < ap.fslots.size(); ++slot) {
      const FeatSlotLayout &fsl = ap.fslots[slot];
      if (fsl.n_series == 0u) continue;
      const uint32_t tot = fsl.n_series * B_batch;
      if (fsl.has_tier1) {
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(slot);
        dispatch_core(14u, pc, tot);
        compute_barrier();
        ++cmd_count;
      }
      if (fsl.has_order) {
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(slot);
        dispatch_core(15u, pc, tot);
        compute_barrier();
        ++cmd_count;
      }
      if (fsl.has_welch) {
        if (fsl.w_len > 0u) {
          PushConstants pw{};
          pw.idx0 = static_cast<uint32_t>(slot);
          dispatch_core_workgroups(16u, pw, tot);
          compute_barrier();
          ++cmd_count;
        }
        PushConstants ps{};
        ps.idx0 = static_cast<uint32_t>(slot);
        dispatch_core(17u, ps, tot * std::max<uint32_t>(1u, fsl.n_freq));
        compute_barrier();
        ++cmd_count;
      }
    }
  }

  void scatter_results(const ArenaPlan &ap, const std::vector<size_t> &batch_rows,
                       const uint32_t *out_src, const uint32_t *mf_src,
                       SweepResult &result) {
    const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
    for (uint32_t b = 0u; b < B_batch; ++b) {
      const size_t row = batch_rows[b];
      if (row < result.had_non_finite.size()) {
        result.had_non_finite[row] = (out_src[b] != 0u) ? 1u : 0u;
      }
    }

    if (cfg_.retain_traces) {
      for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
        const MonLayout &ml = ap.mons[mi];
        if (ml.out_mon_off == 0xFFFFFFFFu || ml.n_emit == 0u ||
            ml.n_elem == 0u) {
          continue;
        }
        const size_t row_floats =
            static_cast<size_t>(ml.n_emit) * static_cast<size_t>(ml.n_elem);
        const float *src_base =
            reinterpret_cast<const float *>(out_src + ml.out_mon_off);
        for (uint32_t b = 0u; b < B_batch; ++b) {
          float *dst =
              result.monitor_outputs[mi].data.data() + batch_rows[b] * row_floats;
          std::memcpy(dst, src_base + static_cast<size_t>(b) * row_floats,
                      row_floats * sizeof(float));
        }
      }
    }

    for (size_t slot = 0; slot < ap.fslots.size(); ++slot) {
      const FeatSlotLayout &fsl = ap.fslots[slot];
      auto &slot_feats = result.monitor_features[slot];
      const size_t n_series = static_cast<size_t>(fsl.n_series);

      for (const FeatEntryMeta &em : fsl.entries) {
        if (!em.on_gpu || em.out_off == 0xFFFFFFFFu || n_series == 0u) continue;
        SweepFeatureOutput &fo = slot_feats[em.fi];
        size_t row_elems = n_series;
        if (em.is_psd_raw) row_elems = n_series * static_cast<size_t>(em.n_freq);
        else if (em.is_multi_comp) {
          row_elems = static_cast<size_t>(em.n_comp) * n_series;
        }
        const uint32_t *src_w = out_src + em.out_off;
        for (uint32_t b = 0u; b < B_batch; ++b) {
          const size_t g_row = batch_rows[b];
          double *dst = fo.data.data() + g_row * row_elems;
          for (size_t e = 0; e < row_elems; ++e) {
            dst[e] =
                read_f64_words(src_w + (static_cast<size_t>(b) * row_elems + e) * 2u);
          }
          if (slot == 0u && em.fi < result.features.size()) {
            std::memcpy(result.features[em.fi].data.data() + g_row * row_elems,
                        dst, row_elems * sizeof(double));
          }
        }
      }

      if (fsl.need_hybrid_host && n_series > 0u) {
        std::vector<std::string> hybrid_names;
        std::vector<size_t> hybrid_fis;
        for (const FeatEntryMeta &em : fsl.entries) {
          if (!em.on_gpu) {
            hybrid_names.push_back(pre_.unique_feature_names[em.fi]);
            hybrid_fis.push_back(em.fi);
          }
        }
        if (!hybrid_names.empty()) {
          const CompiledMonitor &fm = plan_.monitors[fsl.mi];
          const auto &mtimes = pre_.mon_times[fsl.mi];
          const double *times_ptr =
              (mtimes.empty() || fsl.w_len == 0u ||
               static_cast<size_t>(fsl.w_start) >= mtimes.size())
                  ? nullptr
                  : (mtimes.data() + fsl.w_start);
          const float *ts_base =
              (mf_src != nullptr && fsl.mf_ts_off != 0xFFFFFFFFu &&
               fsl.w_len > 0u)
                  ? reinterpret_cast<const float *>(mf_src + fsl.mf_ts_off)
                  : nullptr;
          const size_t row_ts_stride =
              n_series * static_cast<size_t>(fsl.w_len);
          for (uint32_t b = 0u; b < B_batch; ++b) {
            const size_t g_row = batch_rows[b];
            const float *row_ts_ptr =
                (ts_base != nullptr)
                    ? (ts_base + static_cast<size_t>(b) * row_ts_stride)
                    : nullptr;
            const auto batch_out = tvb::compute_batch_features_nd<float>(
                row_ts_ptr, fm.n_voi, fm.n_space, fm.n_out_modes,
                static_cast<int>(fsl.w_len), hybrid_names, cfg_.feature_params,
                times_ptr);
            for (size_t hi = 0; hi < hybrid_names.size(); ++hi) {
              const size_t fi = hybrid_fis[hi];
              SweepFeatureOutput &fo = slot_feats[fi];
              const tvb::BatchFeatureOutput &bo = batch_out[hi];
              if (bo.data.empty()) continue;
              const size_t row_elems = bo.data.size();
              std::memcpy(fo.data.data() + g_row * row_elems, bo.data.data(),
                          row_elems * sizeof(double));
              if (slot == 0u && fi < result.features.size()) {
                std::memcpy(
                    result.features[fi].data.data() + g_row * row_elems,
                    bo.data.data(), row_elems * sizeof(double));
              }
            }
          }
        }
      }
    }
  }

  std::shared_ptr<VkDeviceContext> ctx_;
  const CompiledNetwork &net_;
  const MonitorPlan &plan_;
  const SweepConfig &cfg_;
  const sweep_detail::SweepPrecomputed &pre_;
  const ArenaPlan &ap_;

  std::array<sweep_vk::VkPipeline, 18> core_pipes_{};
  std::vector<sweep_vk::VkPipeline> subnet_pipes_;

  sweep_vk::VkDescriptorPool desc_pool_ =
      sweep_vk::kNullHandle;
  sweep_vk::VkDescriptorSet desc_set_ =
      sweep_vk::kNullHandle;
  sweep_vk::VkCommandPool cmd_pool_ =
      sweep_vk::kNullHandle;
  sweep_vk::VkCommandBuffer cmd_buf_ = nullptr;
  sweep_vk::VkFence fence_ = sweep_vk::kNullHandle;

  GpuBuffer static_dev_, static_stage_;
  GpuBuffer sim_dev_, sim_stage_;
  GpuBuffer mf_dev_, mf_stage_;
  GpuBuffer out_dev_, out_stage_;
  GpuBuffer ubo_buf_;

  uint32_t b_batch_cap_ = 1u;
  uint32_t b_stride_cap_ = 16u;
  sweep_vk::VkPipeline last_pipe_ = sweep_vk::kNullHandle;
  bool ds_bound_ = false;
};

}  // namespace vulkan_detail

inline void execute_vulkan_groups(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  if (groups_to_run.empty()) return;

  // Gather active rows grouped by sweep group so group checkpoints remain exact.
  struct GroupSlice {
    size_t group_idx = 0u;
    std::vector<size_t> rows;
  };
  std::vector<GroupSlice> g_slices;
  g_slices.reserve(groups_to_run.size());
  size_t total_rows = 0u;
  for (size_t g : groups_to_run) {
    const size_t base = g * static_cast<size_t>(cfg.width);
    const size_t rem = static_cast<size_t>(cfg.n_sweep) - base;
    const size_t active = std::min<size_t>(static_cast<size_t>(cfg.width), rem);
    GroupSlice gs;
    gs.group_idx = g;
    gs.rows.resize(active);
    for (size_t l = 0u; l < active; ++l) {
      gs.rows[l] = base + l;
    }
    total_rows += active;
    g_slices.push_back(std::move(gs));
  }
  if (total_rows == 0u) return;

  const bool native_fp64 =
      resolved_dev.device.supports_fp64 && !resolved_dev.force_ds64;
  auto ctx = vulkan_detail::VulkanContextCache::instance().get_or_create(
      resolved_dev.device.device_index, native_fp64);

  vulkan_detail::ArenaPlan ap;
  ap.build_static(net, plan, cfg, pre);

  vulkan_detail::VulkanSweepSession session(
      ctx, net, plan, cfg, pre, ap,
      static_cast<uint32_t>(std::min<size_t>(total_rows, 4096u)));

  const uint32_t b_cap = session.batch_cap();
  result.gpu_batch_size = static_cast<int>(b_cap);

  // Batch whole groups together up to b_cap (or split oversized single group across chunks)
  size_t gi = 0u;
  size_t row_off_in_group = 0u;
  while (gi < g_slices.size()) {
    std::vector<size_t> batch_rows;
    std::vector<size_t> finished_groups_in_batch;
    while (gi < g_slices.size()) {
      const GroupSlice &gs = g_slices[gi];
      const size_t rem_in_g = gs.rows.size() - row_off_in_group;
      if (!batch_rows.empty() &&
          batch_rows.size() + rem_in_g > static_cast<size_t>(b_cap)) {
        break;
      }
      const size_t take = std::min<size_t>(rem_in_g,
                                           static_cast<size_t>(b_cap) - batch_rows.size());
      for (size_t k = 0u; k < take; ++k) {
        batch_rows.push_back(gs.rows[row_off_in_group + k]);
      }
      row_off_in_group += take;
      if (row_off_in_group >= gs.rows.size()) {
        finished_groups_in_batch.push_back(gi);
        ++gi;
        row_off_in_group = 0u;
      } else {
        break;
      }
    }

    session.run_batch(ap, batch_rows, result, check_interrupt_cb);

    for (size_t fg : finished_groups_in_batch) {
      const GroupSlice &gs = g_slices[fg];
      completed_groups[gs.group_idx] = 1u;
      result.n_completed += static_cast<int>(gs.rows.size());
    }
  }
}

}  // namespace tvb::ir
#endif  // __EMSCRIPTEN__
#endif  // TVB_SWEEP_HAS_PRECOMPUTED
