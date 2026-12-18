/// @file tvb_sweep_vulkan.hpp
/// @brief Vulkan 1.1 SPIR-V compute backend for batched parameter sweeps and DL tapes.
#ifndef TVB_SWEEP_VULKAN_BASE_HPP
#define TVB_SWEEP_VULKAN_BASE_HPP 1

#include <algorithm>
#include <array>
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
#include "../gpu/gpu_context.hpp"
#include "../gpu/tvb_dl_vk_spv.hpp"
#include "tvb_gpu_device_types.hpp"
#include "tvb_gpu_sweep_plan.hpp"
#include "../gpu/tvb_sweep_vk_spv.hpp"
#include "tvb_sweep_types.hpp"
#include "../gpu/tvb_vk_api.hpp"

namespace tvb::ir {

/// @brief Check whether @p net is supported on the Vulkan 1.1 SPIR-V sweep backend.
/// @ingroup tvb_sim
inline bool vulkan_supports_network(const CompiledNetwork &net,
                                    tvb::gpu::GpuContext &gpu_ctx,
                                    std::string *reason_out = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (reason_out) *reason_out = msg;
    return false;
  };
#if defined(__EMSCRIPTEN__)
  (void)net;
  (void)gpu_ctx;
  return fail("core sweep SPIR-V shaders unavailable");
#else
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (sn.has_neural_ode) {
      return fail("subnet '" + sn.name +
                  "' uses a neural ODE (not supported on Vulkan GPU sweep)");
    }
    if (sn.custom_kernel != nullptr) {
      return fail("subnet '" + sn.name +
                  "' uses a custom C++/Python kernel");
    }
    if (sn.model_id >= kFirstDynamicCustomModelId) {
      if (sn.expr_program != nullptr ||
          ModelRegistry::instance().find_expr_program(sn.model_id) != nullptr) {
        return fail(
            "Vulkan sweep requires precompiled SPIR-V; runtime ExprVm models "
            "are supported on CPU and Metal/WebGPU");
      }
    }
  }
  auto arch = gpu_ctx.try_shader_archive_ptr();
  if (arch == nullptr || !arch->has_core_sweep_spv()) {
    return fail("core sweep SPIR-V shaders unavailable");
  }
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (!arch->has_model_shader_spv(sn.model_id) ||
        tvb::sweep_vk::sweep_model_id_to_pid(sn.model_id) < 0) {
      return fail("no SPIR-V shader for model_id " +
                  std::to_string(sn.model_id) + " on subnet '" + sn.name + "'");
    }
  }
  return true;
#endif
}

/// @brief Check whether @p net is supported on the Vulkan 1.1 SPIR-V sweep backend using the default GPU context.
/// @ingroup tvb_sim
inline bool vulkan_supports_network(const CompiledNetwork &net,
                                    std::string *reason_out = nullptr) {
  return vulkan_supports_network(net, tvb::gpu::GpuContext::default_context(),
                                 reason_out);
}

}  // namespace tvb::ir

#endif  // TVB_SWEEP_VULKAN_BASE_HPP

#if defined(TVB_SWEEP_HAS_PRECOMPUTED) && \
    !defined(TVB_SWEEP_VULKAN_PRECOMPUTED_HPP)
#define TVB_SWEEP_VULKAN_PRECOMPUTED_HPP 1

#include "tvb_gpu_sweep_plan.hpp"

namespace tvb::ir {

/// @brief Check whether @p net and @p cfg can execute on Vulkan using @p gpu_ctx.
/// @ingroup tvb_sim
inline bool vulkan_supports_sweep(const CompiledNetwork &net,
                                  const SweepConfig & /*cfg*/,
                                  tvb::gpu::GpuContext &gpu_ctx,
                                  std::string *reason_out = nullptr) {
  return vulkan_supports_network(net, gpu_ctx, reason_out);
}

/// @brief Check whether @p net and @p cfg can execute on Vulkan using the default GPU context.
/// @ingroup tvb_sim
inline bool vulkan_supports_sweep(const CompiledNetwork &net,
                                  const SweepConfig & /*cfg*/,
                                  std::string *reason_out = nullptr) {
  return vulkan_supports_network(net, reason_out);
}

namespace vulkan_detail {

using ArenaPlan = gpu_sweep::ArenaPlan;

inline constexpr uint32_t kPcStrideBytes = 256u;
inline constexpr uint32_t kUboBytes = 128u;
inline constexpr uint32_t kPcWindowBytes = 64u;
inline constexpr size_t kMinBufferBytes = 64u;
inline constexpr sweep_vk::VkDescriptorType kVkDescriptorTypeUniformBufferDynamic =
    static_cast<sweep_vk::VkDescriptorType>(8);

struct VulkanBuffer {
  sweep_vk::VkBuffer buf{};
  sweep_vk::VkDeviceMemory mem{};
  sweep_vk::VkDeviceSize size = 0u;
  bool host_visible = false;
  bool host_coherent = false;
  void *mapped = nullptr;
};

struct VkDeviceFns {
  sweep_vk::PFN_vkDestroyDevice DestroyDevice = nullptr;
  sweep_vk::PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
  sweep_vk::PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
  sweep_vk::PFN_vkCreateBuffer CreateBuffer = nullptr;
  sweep_vk::PFN_vkDestroyBuffer DestroyBuffer = nullptr;
  sweep_vk::PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements =
      nullptr;
  sweep_vk::PFN_vkAllocateMemory AllocateMemory = nullptr;
  sweep_vk::PFN_vkFreeMemory FreeMemory = nullptr;
  sweep_vk::PFN_vkBindBufferMemory BindBufferMemory = nullptr;
  sweep_vk::PFN_vkMapMemory MapMemory = nullptr;
  sweep_vk::PFN_vkUnmapMemory UnmapMemory = nullptr;
  sweep_vk::PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
  sweep_vk::PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges =
      nullptr;
  sweep_vk::PFN_vkCreateShaderModule CreateShaderModule = nullptr;
  sweep_vk::PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
  sweep_vk::PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
  sweep_vk::PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout =
      nullptr;
  sweep_vk::PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
  sweep_vk::PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
  sweep_vk::PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
  sweep_vk::PFN_vkDestroyPipeline DestroyPipeline = nullptr;
  sweep_vk::PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
  sweep_vk::PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
  sweep_vk::PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
  sweep_vk::PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
  sweep_vk::PFN_vkCreateCommandPool CreateCommandPool = nullptr;
  sweep_vk::PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
  sweep_vk::PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
  sweep_vk::PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
  sweep_vk::PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
  sweep_vk::PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
  sweep_vk::PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
  sweep_vk::PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
  sweep_vk::PFN_vkCmdDispatch CmdDispatch = nullptr;
  sweep_vk::PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
  sweep_vk::PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
  sweep_vk::PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
  sweep_vk::PFN_vkCreateFence CreateFence = nullptr;
  sweep_vk::PFN_vkDestroyFence DestroyFence = nullptr;
  sweep_vk::PFN_vkResetFences ResetFences = nullptr;
  sweep_vk::PFN_vkWaitForFences WaitForFences = nullptr;
  sweep_vk::PFN_vkQueueSubmit QueueSubmit = nullptr;

  void load(sweep_vk::PFN_vkGetDeviceProcAddr gdpa, sweep_vk::VkDevice dev) {
    auto get = [&](auto &dst, const char *name) {
      using FnT = std::remove_reference_t<decltype(dst)>;
      dst = reinterpret_cast<FnT>(gdpa(dev, name));
      if (dst == nullptr) {
        throw std::runtime_error(std::string("missing Vulkan device proc ") +
                                 name);
      }
    };
    get(DestroyDevice, "vkDestroyDevice");
    get(GetDeviceQueue, "vkGetDeviceQueue");
    get(DeviceWaitIdle, "vkDeviceWaitIdle");
    get(CreateBuffer, "vkCreateBuffer");
    get(DestroyBuffer, "vkDestroyBuffer");
    get(GetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    get(AllocateMemory, "vkAllocateMemory");
    get(FreeMemory, "vkFreeMemory");
    get(BindBufferMemory, "vkBindBufferMemory");
    get(MapMemory, "vkMapMemory");
    get(UnmapMemory, "vkUnmapMemory");
    get(FlushMappedMemoryRanges, "vkFlushMappedMemoryRanges");
    get(InvalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges");
    get(CreateShaderModule, "vkCreateShaderModule");
    get(DestroyShaderModule, "vkDestroyShaderModule");
    get(CreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    get(DestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    get(CreatePipelineLayout, "vkCreatePipelineLayout");
    get(DestroyPipelineLayout, "vkDestroyPipelineLayout");
    get(CreateComputePipelines, "vkCreateComputePipelines");
    get(DestroyPipeline, "vkDestroyPipeline");
    get(CreateDescriptorPool, "vkCreateDescriptorPool");
    get(DestroyDescriptorPool, "vkDestroyDescriptorPool");
    get(AllocateDescriptorSets, "vkAllocateDescriptorSets");
    get(UpdateDescriptorSets, "vkUpdateDescriptorSets");
    get(CreateCommandPool, "vkCreateCommandPool");
    get(DestroyCommandPool, "vkDestroyCommandPool");
    get(AllocateCommandBuffers, "vkAllocateCommandBuffers");
    get(BeginCommandBuffer, "vkBeginCommandBuffer");
    get(EndCommandBuffer, "vkEndCommandBuffer");
    get(ResetCommandBuffer, "vkResetCommandBuffer");
    get(CmdBindPipeline, "vkCmdBindPipeline");
    get(CmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    get(CmdDispatch, "vkCmdDispatch");
    get(CmdPipelineBarrier, "vkCmdPipelineBarrier");
    get(CmdCopyBuffer, "vkCmdCopyBuffer");
    get(CmdFillBuffer, "vkCmdFillBuffer");
    get(CreateFence, "vkCreateFence");
    get(DestroyFence, "vkDestroyFence");
    get(ResetFences, "vkResetFences");
    get(WaitForFences, "vkWaitForFences");
    get(QueueSubmit, "vkQueueSubmit");
  }
};

struct VkDeviceContext;
class VulkanSweepSession;

struct VkDeviceContext {
  sweep_vk::VkInstance instance = nullptr;
  sweep_vk::VkPhysicalDevice phys = nullptr;
  sweep_vk::VkDevice device = nullptr;
  uint32_t queue_family = 0u;
  sweep_vk::VkQueue queue = nullptr;
  sweep_vk::VkDescriptorSetLayout dsl{};
  sweep_vk::VkPipelineLayout pipe_layout{};
  std::array<sweep_vk::VkPipeline, gpu_sweep::kNumSweepPipelines> pipelines{};
  std::array<sweep_vk::VkPipeline, tvb::dl_vk::kNumDlPipelines> dl_pipelines{};
  std::mutex pipeline_mu;
  std::mutex exec_mu;

  sweep_vk::VkPhysicalDeviceProperties props{};
  sweep_vk::VkPhysicalDeviceMemoryProperties mem_props{};
  sweep_vk::VkLibrary *vk_lib = nullptr;
  VkDeviceFns vk{};
  std::shared_ptr<tvb::gpu::ShaderArchive> shader_archive;
  std::unique_ptr<VulkanSweepSession> dl_session_;

  sweep_vk::PFN_vkDestroyInstance pfnDestroyInstance = nullptr;
  sweep_vk::PFN_vkEnumeratePhysicalDevices pfnEnumeratePhysicalDevices =
      nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceProperties pfnGetPhysicalDeviceProperties =
      nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceMemoryProperties
      pfnGetPhysicalDeviceMemoryProperties = nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties
      pfnGetPhysicalDeviceQueueFamilyProperties = nullptr;
  sweep_vk::PFN_vkCreateDevice pfnCreateDevice = nullptr;
  sweep_vk::PFN_vkGetDeviceProcAddr pfnGetDeviceProcAddr = nullptr;

  VkDeviceContext() = default;
  VkDeviceContext(const VkDeviceContext &) = delete;
  VkDeviceContext &operator=(const VkDeviceContext &) = delete;

  inline ~VkDeviceContext();

  // Caller must hold `exec_mu`.
  inline VulkanSweepSession &get_or_create_dl_session();

  template <typename Fn>
  Fn load_inst_fn(const char *name) const {
    return reinterpret_cast<Fn>(vk_lib->vkGetInstanceProcAddr(instance, name));
  }

  void init(int device_index,
            std::shared_ptr<tvb::gpu::ShaderArchive> arch = nullptr) {
    shader_archive = std::move(arch);
    vk_lib = &sweep_vk::global_vk_lib();
    if (!vk_lib->load()) {
      throw std::runtime_error("Vulkan loader library not available");
    }
    instance = sweep_vk::create_vk_instance(vk_lib->vkGetInstanceProcAddr);
    if (instance == nullptr) {
      throw std::runtime_error("failed to create Vulkan instance");
    }

    pfnDestroyInstance =
        load_inst_fn<sweep_vk::PFN_vkDestroyInstance>("vkDestroyInstance");
    pfnEnumeratePhysicalDevices =
        load_inst_fn<sweep_vk::PFN_vkEnumeratePhysicalDevices>(
            "vkEnumeratePhysicalDevices");
    pfnGetPhysicalDeviceProperties =
        load_inst_fn<sweep_vk::PFN_vkGetPhysicalDeviceProperties>(
            "vkGetPhysicalDeviceProperties");
    pfnGetPhysicalDeviceMemoryProperties =
        load_inst_fn<sweep_vk::PFN_vkGetPhysicalDeviceMemoryProperties>(
            "vkGetPhysicalDeviceMemoryProperties");
    pfnGetPhysicalDeviceQueueFamilyProperties =
        load_inst_fn<sweep_vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            "vkGetPhysicalDeviceQueueFamilyProperties");
    pfnCreateDevice =
        load_inst_fn<sweep_vk::PFN_vkCreateDevice>("vkCreateDevice");
    pfnGetDeviceProcAddr =
        load_inst_fn<sweep_vk::PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");

    if (!pfnEnumeratePhysicalDevices || !pfnGetPhysicalDeviceProperties ||
        !pfnGetPhysicalDeviceMemoryProperties ||
        !pfnGetPhysicalDeviceQueueFamilyProperties || !pfnCreateDevice ||
        !pfnGetDeviceProcAddr) {
      throw std::runtime_error(
          "Vulkan instance missing required physical device entry points");
    }

    uint32_t dev_count = 0u;
    sweep_vk::check_vk(
        pfnEnumeratePhysicalDevices(instance, &dev_count, nullptr),
        "vkEnumeratePhysicalDevices(count)");
    if (dev_count == 0u) {
      throw std::runtime_error("no Vulkan physical devices found");
    }
    if (device_index < 0 || static_cast<uint32_t>(device_index) >= dev_count) {
      throw std::runtime_error("invalid Vulkan physical device index " +
                               std::to_string(device_index));
    }
    std::vector<sweep_vk::VkPhysicalDevice> phys_list(dev_count);
    sweep_vk::check_vk(
        pfnEnumeratePhysicalDevices(instance, &dev_count, phys_list.data()),
        "vkEnumeratePhysicalDevices(list)");
    phys = phys_list[static_cast<size_t>(device_index)];

    pfnGetPhysicalDeviceProperties(phys, &props);
    pfnGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    if (props.limits.minUniformBufferOffsetAlignment > kPcStrideBytes) {
      throw std::runtime_error(
          "Vulkan device '" + std::string(props.deviceName) +
          "' minUniformBufferOffsetAlignment (" +
          std::to_string(props.limits.minUniformBufferOffsetAlignment) +
          ") exceeds 256-byte dynamic PushConstants stride");
    }

    uint32_t qf_count = 0u;
    pfnGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<sweep_vk::VkQueueFamilyProperties> qfs(qf_count);
    pfnGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    bool found_qf = false;
    for (uint32_t i = 0u; i < qf_count; ++i) {
      if (qfs[i].queueCount > 0u &&
          (qfs[i].queueFlags & sweep_vk::VK_QUEUE_COMPUTE_BIT) != 0u) {
        queue_family = i;
        found_qf = true;
        break;
      }
    }
    if (!found_qf) {
      throw std::runtime_error(
          "Vulkan device has no compute-capable queue family");
    }

    const float q_prio = 1.0f;
    sweep_vk::VkDeviceQueueCreateInfo qci{};
    qci.sType = sweep_vk::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &q_prio;

    sweep_vk::VkPhysicalDeviceFeatures enabled_feats{};
    sweep_vk::VkDeviceCreateInfo dci{};
    dci.sType = sweep_vk::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &enabled_feats;

    sweep_vk::check_vk(pfnCreateDevice(phys, &dci, nullptr, &device),
                       "vkCreateDevice");
    vk.load(pfnGetDeviceProcAddr, device);

    vk.GetDeviceQueue(device, queue_family, 0u, &queue);

    // 7-binding ABI matching tvb_arena.wgsl:
    //   0..4: STORAGE_BUFFER (static, sim, mf, out, flags)
    //   5:    UNIFORM_BUFFER (DirectoryUbo, 128 B)
    //   6:    UNIFORM_BUFFER_DYNAMIC (PushConstants, 64 B window at 256 B slots)
    std::array<sweep_vk::VkDescriptorSetLayoutBinding, 7> bindings{};
    for (uint32_t b = 0u; b < 5u; ++b) {
      bindings[b].binding = b;
      bindings[b].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[b].descriptorCount = 1u;
      bindings[b].stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[5].binding = 5u;
    bindings[5].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[5].descriptorCount = 1u;
    bindings[5].stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[6].binding = 6u;
    bindings[6].descriptorType = kVkDescriptorTypeUniformBufferDynamic;
    bindings[6].descriptorCount = 1u;
    bindings[6].stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;

    sweep_vk::VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType =
        sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = static_cast<uint32_t>(bindings.size());
    dslci.pBindings = bindings.data();
    sweep_vk::check_vk(
        vk.CreateDescriptorSetLayout(device, &dslci, nullptr, &dsl),
        "vkCreateDescriptorSetLayout");

    sweep_vk::VkPipelineLayoutCreateInfo plci{};
    plci.sType = sweep_vk::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 0u;
    plci.pPushConstantRanges = nullptr;
    sweep_vk::check_vk(
        vk.CreatePipelineLayout(device, &plci, nullptr, &pipe_layout),
        "vkCreatePipelineLayout");
  }

  uint32_t find_memory_type(uint32_t type_bits,
                            sweep_vk::VkMemoryPropertyFlags required,
                            sweep_vk::VkMemoryPropertyFlags preferred) const {
    uint32_t fallback = UINT32_MAX;
    const sweep_vk::VkMemoryPropertyFlags both = required | preferred;
    for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) == 0u) continue;
      const auto flags = mem_props.memoryTypes[i].propertyFlags;
      if ((flags & both) == both) return i;
      if (fallback == UINT32_MAX && (flags & required) == required) {
        fallback = i;
      }
    }
    return fallback;
  }

  VulkanBuffer create_buffer(sweep_vk::VkDeviceSize bytes,
                             sweep_vk::VkBufferUsageFlags usage,
                             sweep_vk::VkMemoryPropertyFlags req_props,
                             sweep_vk::VkMemoryPropertyFlags pref_props,
                             bool map_persistent) const {
    const sweep_vk::VkDeviceSize alloc_bytes =
        std::max<sweep_vk::VkDeviceSize>(bytes, kMinBufferBytes);

    VulkanBuffer out{};
    out.size = alloc_bytes;

    sweep_vk::VkBufferCreateInfo bci{};
    bci.sType = sweep_vk::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_bytes;
    bci.usage = usage;
    bci.sharingMode = sweep_vk::VK_SHARING_MODE_EXCLUSIVE;
    sweep_vk::check_vk(vk.CreateBuffer(device, &bci, nullptr, &out.buf),
                       "vkCreateBuffer");

    sweep_vk::VkMemoryRequirements mem_req{};
    vk.GetBufferMemoryRequirements(device, out.buf, &mem_req);
    const uint32_t mem_idx =
        find_memory_type(mem_req.memoryTypeBits, req_props, pref_props);
    if (mem_idx == UINT32_MAX) {
      vk.DestroyBuffer(device, out.buf, nullptr);
      throw std::runtime_error("no suitable Vulkan memory type for buffer");
    }
    const auto chosen_flags = mem_props.memoryTypes[mem_idx].propertyFlags;
    out.host_visible =
        (chosen_flags & sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u;
    out.host_coherent =
        (chosen_flags & sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;

    sweep_vk::VkMemoryAllocateInfo mai{};
    mai.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mem_req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vk.AllocateMemory(device, &mai, nullptr, &out.mem) !=
        sweep_vk::VK_SUCCESS) {
      vk.DestroyBuffer(device, out.buf, nullptr);
      throw std::runtime_error("vkAllocateMemory failed (" +
                               std::to_string(mem_req.size) + " bytes)");
    }
    if (vk.BindBufferMemory(device, out.buf, out.mem, 0u) !=
        sweep_vk::VK_SUCCESS) {
      vk.FreeMemory(device, out.mem, nullptr);
      vk.DestroyBuffer(device, out.buf, nullptr);
      throw std::runtime_error("vkBindBufferMemory failed");
    }
    if (map_persistent && out.host_visible) {
      const sweep_vk::VkResult mr = vk.MapMemory(
          device, out.mem, 0u, sweep_vk::kWholeSize, 0u, &out.mapped);
      if (mr != sweep_vk::VK_SUCCESS) {
        out.mapped = nullptr;
        destroy_buffer(out);
        sweep_vk::check_vk(mr, "vkMapMemory");
      }
    }
    return out;
  }

  void destroy_buffer(VulkanBuffer &b) const {
    if (b.mapped != nullptr && b.mem != sweep_vk::VkDeviceMemory{}) {
      vk.UnmapMemory(device, b.mem);
      b.mapped = nullptr;
    }
    if (b.buf != sweep_vk::VkBuffer{}) {
      vk.DestroyBuffer(device, b.buf, nullptr);
      b.buf = sweep_vk::VkBuffer{};
    }
    if (b.mem != sweep_vk::VkDeviceMemory{}) {
      vk.FreeMemory(device, b.mem, nullptr);
      b.mem = sweep_vk::VkDeviceMemory{};
    }
    b.size = 0u;
    b.host_visible = false;
    b.host_coherent = false;
  }

  void flush_buffer(const VulkanBuffer &b) const {
    if (!b.host_visible || b.host_coherent || b.mapped == nullptr) return;
    sweep_vk::VkMappedMemoryRange rng{};
    rng.sType = sweep_vk::VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    rng.memory = b.mem;
    rng.offset = 0u;
    rng.size = sweep_vk::kWholeSize;
    sweep_vk::check_vk(vk.FlushMappedMemoryRanges(device, 1u, &rng),
                       "vkFlushMappedMemoryRanges");
  }

  void invalidate_buffer(const VulkanBuffer &b) const {
    if (!b.host_visible || b.host_coherent || b.mapped == nullptr) return;
    sweep_vk::VkMappedMemoryRange rng{};
    rng.sType = sweep_vk::VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    rng.memory = b.mem;
    rng.offset = 0u;
    rng.size = sweep_vk::kWholeSize;
    sweep_vk::check_vk(vk.InvalidateMappedMemoryRanges(device, 1u, &rng),
                       "vkInvalidateMappedMemoryRanges");
  }

  template <typename SpanT>
  sweep_vk::VkPipeline compile_compute_pipeline(const SpanT &spv,
                                                const char *kind,
                                                uint32_t pid) {
    if (spv.words == nullptr || spv.word_count == 0u) {
      throw std::runtime_error(std::string("missing SPIR-V blob for ") + kind +
                               " pipeline pid " + std::to_string(pid));
    }

    sweep_vk::VkShaderModuleCreateInfo smci{};
    smci.sType = sweep_vk::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.word_count * sizeof(uint32_t);
    smci.pCode = spv.words;
    sweep_vk::VkShaderModule mod{};
    sweep_vk::check_vk(vk.CreateShaderModule(device, &smci, nullptr, &mod),
                       "vkCreateShaderModule");

    sweep_vk::VkComputePipelineCreateInfo cpci{};
    cpci.sType = sweep_vk::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType =
        sweep_vk::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = pipe_layout;

    sweep_vk::VkPipeline pipe{};
    const sweep_vk::VkResult pr = vk.CreateComputePipelines(
        device, sweep_vk::VkPipelineCache{}, 1u, &cpci, nullptr, &pipe);
    vk.DestroyShaderModule(device, mod, nullptr);
    sweep_vk::check_vk(pr, "vkCreateComputePipelines");
    return pipe;
  }

  void ensure_pipelines(uint64_t used_pids_mask) {
    std::lock_guard<std::mutex> lk(pipeline_mu);
    std::shared_ptr<tvb::gpu::ShaderArchive> arch = shader_archive;
    for (uint32_t pid = 0u; pid < gpu_sweep::kNumSweepPipelines; ++pid) {
      if (((used_pids_mask >> pid) & 1ULL) == 0ULL) continue;
      if (pipelines[pid] != sweep_vk::VkPipeline{}) continue;
      if (arch == nullptr) {
        arch = tvb::gpu::ShaderArchive::try_default_archive();
      }
      const tvb::gpu::ArchiveSpvSpan spv =
          (arch != nullptr) ? arch->lookup_sweep_spv(pid)
                            : tvb::gpu::ArchiveSpvSpan{};
      pipelines[pid] = compile_compute_pipeline(spv, "sweep", pid);
    }
  }

  void ensure_dl_pipelines(uint32_t used_dl_mask) {
    std::lock_guard<std::mutex> lk(pipeline_mu);
    std::shared_ptr<tvb::gpu::ShaderArchive> arch = shader_archive;
    for (uint32_t pid = 0u; pid < tvb::dl_vk::kNumDlPipelines; ++pid) {
      if (((used_dl_mask >> pid) & 1u) == 0u) continue;
      if (dl_pipelines[pid] != sweep_vk::VkPipeline{}) continue;
      if (arch == nullptr) {
        arch = tvb::gpu::ShaderArchive::try_default_archive();
      }
      const tvb::gpu::ArchiveSpvSpan spv =
          (arch != nullptr) ? arch->lookup_dl_spv(pid)
                            : tvb::gpu::ArchiveSpvSpan{};
      dl_pipelines[pid] = compile_compute_pipeline(spv, "DL", pid);
    }
  }

  uint64_t device_local_bytes() const {
    uint64_t total = 0u;
    for (uint32_t i = 0u; i < mem_props.memoryHeapCount; ++i) {
      if ((mem_props.memoryHeaps[i].flags &
           sweep_vk::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
        total += static_cast<uint64_t>(mem_props.memoryHeaps[i].size);
      }
    }
    return total;
  }

  uint64_t max_ssbo_range() const {
    return static_cast<uint64_t>(props.limits.maxStorageBufferRange);
  }

  uint64_t max_alloc_size() const {
    const uint64_t dl = device_local_bytes();
    return dl > 0u ? dl : max_ssbo_range();
  }
};

class VulkanSweepSession {
 public:
  explicit VulkanSweepSession(VkDeviceContext &ctx) : ctx_(ctx) { init(); }

  explicit VulkanSweepSession(std::shared_ptr<VkDeviceContext> ctx_owner)
      : ctx_owner_(std::move(ctx_owner)), ctx_(*ctx_owner_) {
    init();
  }

 private:
  void init() {
    try {
      sweep_vk::VkDescriptorPoolSize pool_sizes[3]{};
      pool_sizes[0].type = sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      pool_sizes[0].descriptorCount = 5u;
      pool_sizes[1].type = sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      pool_sizes[1].descriptorCount = 1u;
      pool_sizes[2].type = kVkDescriptorTypeUniformBufferDynamic;
      pool_sizes[2].descriptorCount = 1u;

      sweep_vk::VkDescriptorPoolCreateInfo dpci{};
      dpci.sType = sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dpci.maxSets = 1u;
      dpci.poolSizeCount = 3u;
      dpci.pPoolSizes = pool_sizes;
      sweep_vk::check_vk(
          ctx_.vk.CreateDescriptorPool(ctx_.device, &dpci, nullptr, &desc_pool_),
          "vkCreateDescriptorPool");

      sweep_vk::VkDescriptorSetAllocateInfo dsai{};
      dsai.sType = sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsai.descriptorPool = desc_pool_;
      dsai.descriptorSetCount = 1u;
      dsai.pSetLayouts = &ctx_.dsl;
      sweep_vk::check_vk(
          ctx_.vk.AllocateDescriptorSets(ctx_.device, &dsai, &desc_set_),
          "vkAllocateDescriptorSets");

      sweep_vk::VkCommandPoolCreateInfo cpci{};
      cpci.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      cpci.flags = sweep_vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      cpci.queueFamilyIndex = ctx_.queue_family;
      sweep_vk::check_vk(
          ctx_.vk.CreateCommandPool(ctx_.device, &cpci, nullptr, &cmd_pool_),
          "vkCreateCommandPool");

      sweep_vk::VkCommandBufferAllocateInfo cbai{};
      cbai.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      cbai.commandPool = cmd_pool_;
      cbai.level = sweep_vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cbai.commandBufferCount = 1u;
      sweep_vk::check_vk(
          ctx_.vk.AllocateCommandBuffers(ctx_.device, &cbai, &cmd_buf_),
          "vkAllocateCommandBuffers");

      sweep_vk::VkFenceCreateInfo fci{};
      fci.sType = sweep_vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      sweep_vk::check_vk(ctx_.vk.CreateFence(ctx_.device, &fci, nullptr, &fence_),
                         "vkCreateFence");

      ubo_dev_ = ctx_.create_buffer(
          kUboBytes,
          sweep_vk::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
              sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false);

      const sweep_vk::VkDeviceSize pc_bytes =
          static_cast<sweep_vk::VkDeviceSize>(gpu_sweep::kMaxCmdsPerChunk) *
          kPcStrideBytes;
      const sweep_vk::VkBufferUsageFlags pc_usage =
          sweep_vk::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
          sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      try {
        pc_dev_ = ctx_.create_buffer(
            pc_bytes, pc_usage,
            sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
      } catch (const std::exception &) {
        pc_dev_ = ctx_.create_buffer(
            pc_bytes, pc_usage, sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0u, false);
        pc_stage_ = ctx_.create_buffer(
            pc_bytes, sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0u, true);
      }
    } catch (...) {
      cleanup();
      throw;
    }
  }

 public:
  VulkanSweepSession(const VulkanSweepSession &) = delete;
  VulkanSweepSession &operator=(const VulkanSweepSession &) = delete;

  void cleanup() noexcept {
    if (ctx_.device != nullptr) {
      if (ctx_.vk.DeviceWaitIdle) ctx_.vk.DeviceWaitIdle(ctx_.device);
      if (fence_ != sweep_vk::VkFence{} && ctx_.vk.DestroyFence) {
        ctx_.vk.DestroyFence(ctx_.device, fence_, nullptr);
        fence_ = sweep_vk::VkFence{};
      }
      if (desc_pool_ != sweep_vk::VkDescriptorPool{} &&
          ctx_.vk.DestroyDescriptorPool) {
        ctx_.vk.DestroyDescriptorPool(ctx_.device, desc_pool_, nullptr);
        desc_pool_ = sweep_vk::VkDescriptorPool{};
      }
      if (cmd_pool_ != sweep_vk::VkCommandPool{} &&
          ctx_.vk.DestroyCommandPool) {
        ctx_.vk.DestroyCommandPool(ctx_.device, cmd_pool_, nullptr);
        cmd_pool_ = sweep_vk::VkCommandPool{};
        cmd_buf_ = nullptr;
      }
      ctx_.destroy_buffer(static_dev_);
      ctx_.destroy_buffer(sim_dev_);
      ctx_.destroy_buffer(mf_dev_);
      ctx_.destroy_buffer(out_dev_);
      ctx_.destroy_buffer(flags_dev_);
      ctx_.destroy_buffer(ubo_dev_);
      ctx_.destroy_buffer(pc_dev_);
      ctx_.destroy_buffer(pc_stage_);
      ctx_.destroy_buffer(upload_stage_);
      ctx_.destroy_buffer(read_stage_);
    }
  }

  ~VulkanSweepSession() { cleanup(); }

  void run_batch(const gpu_sweep::ArenaPlan & /*ap*/,
                 const gpu_sweep::GpuPreparedBatchPlan &bp,
                 uint32_t *out_dst, uint32_t *flags_dst, uint32_t *mf_dst,
                 const std::function<void()> &check_interrupt_cb,
                 bool is_dl = false, uint32_t used_dl_mask = 0u) {
    if (bp.chunks.empty()) {
      if (out_dst != nullptr && bp.out_total_words > 0u) {
        std::fill_n(out_dst, bp.out_total_words, 0u);
      }
      if (flags_dst != nullptr && bp.flags_total_words > 0u) {
        std::fill_n(flags_dst, bp.flags_total_words, 0u);
      }
      if (mf_dst != nullptr && bp.mf_total_words > 0u) {
        std::fill_n(mf_dst, bp.mf_total_words, 0u);
      }
      return;
    }

    if (bp.ubo_words.size() * sizeof(uint32_t) != kUboBytes) {
      throw std::runtime_error("unexpected DirectoryUbo size");
    }
    if (bp.sim_init_words.size() > bp.sim_total_words) {
      throw std::invalid_argument(
          "Vulkan plan sim_init_words exceeds sim_total_words");
    }
    if (bp.mf_init_words.size() > bp.mf_total_words) {
      throw std::invalid_argument(
          "Vulkan plan mf_init_words exceeds mf_total_words");
    }

    if (is_dl) {
      ctx_.ensure_dl_pipelines(used_dl_mask);
    } else {
      ctx_.ensure_pipelines(bp.used_pids_mask);
    }

    const sweep_vk::VkDeviceSize max_ssbo = ctx_.max_ssbo_range();
    auto check_ssbo_limit = [&](const char *label,
                                sweep_vk::VkDeviceSize req_bytes) {
      if (max_ssbo > 0u && req_bytes > max_ssbo) {
        throw std::runtime_error(
            std::string("Vulkan storage buffer '") + label + "' (" +
            std::to_string(req_bytes) +
            " B) exceeds maxStorageBufferRange (" +
            std::to_string(max_ssbo) + " B)");
      }
    };

    const sweep_vk::VkDeviceSize static_bytes =
        std::max<sweep_vk::VkDeviceSize>(
            bp.static_words.size() * sizeof(uint32_t), kMinBufferBytes);
    check_ssbo_limit("static", static_bytes);
    if (static_dev_.buf == sweep_vk::VkBuffer{} ||
        static_dev_.size < static_bytes) {
      ctx_.destroy_buffer(static_dev_);
      static_dev_ = ctx_.create_buffer(
          static_bytes,
          sweep_vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
              sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false);
      static_uploaded_ = false;
      desc_dirty_ = true;
    }
    if (!static_uploaded_ || uploaded_static_words_ != bp.static_words) {
      if (!bp.static_words.empty()) {
        upload_sync(static_dev_, bp.static_words.data(),
                    bp.static_words.size() * sizeof(uint32_t));
      }
      uploaded_static_words_ = bp.static_words;
      static_uploaded_ = true;
    }

    auto ensure_ssbo = [&](const char *label, VulkanBuffer &buf,
                           size_t req_words,
                           sweep_vk::VkBufferUsageFlags extra_usage) {
      const sweep_vk::VkDeviceSize req_bytes =
          std::max<sweep_vk::VkDeviceSize>(req_words * sizeof(uint32_t),
                                           kMinBufferBytes);
      check_ssbo_limit(label, req_bytes);
      if (buf.buf == sweep_vk::VkBuffer{} || buf.size < req_bytes) {
        ctx_.destroy_buffer(buf);
        buf = ctx_.create_buffer(
            req_bytes,
            sweep_vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra_usage,
            sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false);
        desc_dirty_ = true;
      }
    };

    ensure_ssbo("sim", sim_dev_, bp.sim_total_words, 0u);
    ensure_ssbo("mf", mf_dev_, bp.mf_total_words,
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    ensure_ssbo("out", out_dev_, bp.out_total_words,
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    ensure_ssbo("flags", flags_dev_, bp.flags_total_words,
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

    if (desc_dirty_) {
      update_descriptor_set();
      desc_dirty_ = false;
    }

    const size_t ubo_off = 0u;
    const size_t sim_off = align_up(ubo_off + kUboBytes, 256u);
    const size_t sim_bytes = bp.sim_init_words.size() * sizeof(uint32_t);
    const size_t mf_off = align_up(sim_off + sim_bytes, 256u);
    const size_t mf_init_bytes = bp.mf_init_words.size() * sizeof(uint32_t);
    const size_t upload_total = std::max<size_t>(mf_off + mf_init_bytes, 256u);
    ensure_upload_stage(upload_total);

    if (bp.ubo_words.size() * sizeof(uint32_t) != kUboBytes) {
      throw std::runtime_error("unexpected DirectoryUbo size");
    }
    auto *up_ptr = static_cast<uint8_t *>(upload_stage_.mapped);
    std::memcpy(up_ptr + ubo_off, bp.ubo_words.data(), kUboBytes);
    if (sim_bytes > 0u) {
      std::memcpy(up_ptr + sim_off, bp.sim_init_words.data(), sim_bytes);
    }
    if (mf_init_bytes > 0u) {
      std::memcpy(up_ptr + mf_off, bp.mf_init_words.data(), mf_init_bytes);
    }
    ctx_.flush_buffer(upload_stage_);

    const size_t out_bytes = bp.out_total_words * sizeof(uint32_t);
    const size_t flags_read_words =
        (flags_dst != nullptr)
            ? std::min<size_t>(bp.b_stride, bp.flags_total_words)
            : 0u;
    const size_t flags_read_bytes = flags_read_words * sizeof(uint32_t);
    const size_t mf_read_bytes =
        bp.need_hybrid_host_mf_readback
            ? (bp.mf_total_words * sizeof(uint32_t))
            : 0u;
    const size_t read_out_off = 0u;
    const size_t read_flags_off = align_up(read_out_off + out_bytes, 256u);
    const size_t read_mf_off =
        align_up(read_flags_off + flags_read_bytes, 256u);
    const size_t read_total =
        std::max<size_t>(read_mf_off + mf_read_bytes, 256u);
    ensure_read_stage(read_total);

    for (size_t c = 0u; c < bp.chunks.size(); ++c) {
      const auto &chunk = bp.chunks[c];
      if (chunk.n_cmds > gpu_sweep::kMaxCmdsPerChunk) {
        throw std::runtime_error("chunk command count exceeds kMaxCmdsPerChunk");
      }
      if ((chunk.cmd_meta.size() % 4u) != 0u ||
          chunk.cmd_meta.size() < static_cast<size_t>(chunk.n_cmds) * 4u) {
        throw std::runtime_error("Vulkan chunk cmd_meta malformed or truncated");
      }
      if (chunk.pc_words.size() < static_cast<size_t>(chunk.n_cmds) * 16u) {
        throw std::runtime_error("Vulkan chunk pc_words truncated");
      }

      if (chunk.n_cmds > 0u) {
        VulkanBuffer &pc_host = pc_dev_.host_visible ? pc_dev_ : pc_stage_;
        auto *pc_ptr = static_cast<uint8_t *>(pc_host.mapped);
        for (uint32_t i = 0u; i < chunk.n_cmds; ++i) {
          std::memcpy(pc_ptr + static_cast<size_t>(i) * kPcStrideBytes,
                      &chunk.pc_words[static_cast<size_t>(i) * 16u],
                      kPcWindowBytes);
        }
        ctx_.flush_buffer(pc_host);
      }

      sweep_vk::check_vk(ctx_.vk.ResetCommandBuffer(cmd_buf_, 0u),
                         "vkResetCommandBuffer");
      sweep_vk::VkCommandBufferBeginInfo cbbi{};
      cbbi.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      cbbi.flags = sweep_vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      sweep_vk::check_vk(ctx_.vk.BeginCommandBuffer(cmd_buf_, &cbbi),
                         "vkBeginCommandBuffer");

      bool need_transfer_to_compute = false;
      if (c == 0u) {
        auto copy_stage = [&](sweep_vk::VkBuffer dst, size_t src_off,
                              size_t bytes) {
          if (bytes == 0u) return;
          sweep_vk::VkBufferCopy reg{};
          reg.srcOffset = static_cast<sweep_vk::VkDeviceSize>(src_off);
          reg.dstOffset = 0u;
          reg.size = static_cast<sweep_vk::VkDeviceSize>(bytes);
          ctx_.vk.CmdCopyBuffer(cmd_buf_, upload_stage_.buf, dst, 1u, &reg);
        };
        copy_stage(ubo_dev_.buf, ubo_off, kUboBytes);
        copy_stage(sim_dev_.buf, sim_off, sim_bytes);
        const size_t sim_total_bytes = bp.sim_total_words * sizeof(uint32_t);
        if (sim_total_bytes > sim_bytes) {
          ctx_.vk.CmdFillBuffer(
              cmd_buf_, sim_dev_.buf,
              static_cast<sweep_vk::VkDeviceSize>(sim_bytes),
              static_cast<sweep_vk::VkDeviceSize>(sim_total_bytes - sim_bytes),
              0u);
        }
        copy_stage(mf_dev_.buf, mf_off, mf_init_bytes);

        const size_t mf_total_bytes = bp.mf_total_words * sizeof(uint32_t);
        if (mf_total_bytes > mf_init_bytes) {
          ctx_.vk.CmdFillBuffer(
              cmd_buf_, mf_dev_.buf,
              static_cast<sweep_vk::VkDeviceSize>(mf_init_bytes),
              static_cast<sweep_vk::VkDeviceSize>(mf_total_bytes -
                                                  mf_init_bytes),
              0u);
        }
        if (out_bytes > 0u) {
          ctx_.vk.CmdFillBuffer(
              cmd_buf_, out_dev_.buf, 0u,
              static_cast<sweep_vk::VkDeviceSize>(out_bytes), 0u);
        }
        const size_t flags_total_bytes =
            bp.flags_total_words * sizeof(uint32_t);
        if (flags_total_bytes > 0u) {
          ctx_.vk.CmdFillBuffer(
              cmd_buf_, flags_dev_.buf, 0u,
              static_cast<sweep_vk::VkDeviceSize>(flags_total_bytes), 0u);
        }
        need_transfer_to_compute = true;
      }

      if (!pc_dev_.host_visible && chunk.n_cmds > 0u) {
        sweep_vk::VkBufferCopy pc_copy{};
        pc_copy.srcOffset = 0u;
        pc_copy.dstOffset = 0u;
        pc_copy.size = static_cast<sweep_vk::VkDeviceSize>(chunk.n_cmds) *
                       kPcStrideBytes;
        ctx_.vk.CmdCopyBuffer(cmd_buf_, pc_stage_.buf, pc_dev_.buf, 1u,
                              &pc_copy);
        need_transfer_to_compute = true;
      }

      if (need_transfer_to_compute) {
        emit_memory_barrier(
            sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                sweep_vk::VK_ACCESS_SHADER_WRITE_BIT |
                sweep_vk::VK_ACCESS_UNIFORM_READ_BIT);
      }

      uint32_t bound_pid = UINT32_MAX;
      for (uint32_t i = 0u; i < chunk.n_cmds; ++i) {
        const size_t mbase = static_cast<size_t>(i) * 4u;
        const uint32_t pid = chunk.cmd_meta[mbase + 0u];
        const uint32_t wg_x = chunk.cmd_meta[mbase + 1u];
        const uint32_t cmd_slot = chunk.cmd_meta[mbase + 2u];
        const uint32_t flags = chunk.cmd_meta[mbase + 3u];
        if ((flags & gpu_sweep::kCmdBarrierBefore) != 0u) {
          emit_memory_barrier(sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              sweep_vk::VK_ACCESS_SHADER_WRITE_BIT,
                              sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                                  sweep_vk::VK_ACCESS_SHADER_WRITE_BIT);
        }
        if (wg_x == 0u) continue;
        if (cmd_slot >= gpu_sweep::kMaxCmdsPerChunk) {
          throw std::runtime_error(
              "Vulkan command slot exceeds kMaxCmdsPerChunk");
        }
        if (pid != bound_pid) {
          sweep_vk::VkPipeline target_pipe{};
          if (is_dl) {
            if (pid >= tvb::dl_vk::kNumDlPipelines ||
                ctx_.dl_pipelines[pid] == sweep_vk::VkPipeline{}) {
              throw std::runtime_error("DL pipeline pid " + std::to_string(pid) +
                                       " not initialized");
            }
            target_pipe = ctx_.dl_pipelines[pid];
          } else {
            if (pid >= gpu_sweep::kNumSweepPipelines ||
                ctx_.pipelines[pid] == sweep_vk::VkPipeline{}) {
              throw std::runtime_error("Sweep pipeline pid " +
                                       std::to_string(pid) + " not initialized");
            }
            target_pipe = ctx_.pipelines[pid];
          }
          ctx_.vk.CmdBindPipeline(
              cmd_buf_, sweep_vk::VK_PIPELINE_BIND_POINT_COMPUTE, target_pipe);
          bound_pid = pid;
        }
        const uint32_t dyn_off = cmd_slot * kPcStrideBytes;
        ctx_.vk.CmdBindDescriptorSets(
            cmd_buf_, sweep_vk::VK_PIPELINE_BIND_POINT_COMPUTE,
            ctx_.pipe_layout, 0u, 1u, &desc_set_, 1u, &dyn_off);
        ctx_.vk.CmdDispatch(cmd_buf_, wg_x, 1u, 1u);
      }

      const bool last_chunk = (c + 1u == bp.chunks.size());
      if (last_chunk) {
        emit_memory_barrier(sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            sweep_vk::VK_ACCESS_SHADER_WRITE_BIT,
                            sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                            sweep_vk::VK_ACCESS_TRANSFER_READ_BIT);
        auto copy_read = [&](sweep_vk::VkBuffer src, size_t dst_off,
                             size_t bytes) {
          if (bytes == 0u) return;
          sweep_vk::VkBufferCopy reg{};
          reg.srcOffset = 0u;
          reg.dstOffset = static_cast<sweep_vk::VkDeviceSize>(dst_off);
          reg.size = static_cast<sweep_vk::VkDeviceSize>(bytes);
          ctx_.vk.CmdCopyBuffer(cmd_buf_, src, read_stage_.buf, 1u, &reg);
        };
        copy_read(out_dev_.buf, read_out_off, out_bytes);
        copy_read(flags_dev_.buf, read_flags_off, flags_read_bytes);
        copy_read(mf_dev_.buf, read_mf_off, mf_read_bytes);

        emit_memory_barrier(sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                            sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                            sweep_vk::VK_PIPELINE_STAGE_HOST_BIT,
                            sweep_vk::VK_ACCESS_HOST_READ_BIT);
      }

      sweep_vk::check_vk(ctx_.vk.EndCommandBuffer(cmd_buf_),
                         "vkEndCommandBuffer");
      submit_and_wait();
      if (!last_chunk && check_interrupt_cb) check_interrupt_cb();
    }

    ctx_.invalidate_buffer(read_stage_);
    const auto *rd_ptr = static_cast<const uint8_t *>(read_stage_.mapped);
    if (out_dst != nullptr && out_bytes > 0u) {
      std::memcpy(out_dst, rd_ptr + read_out_off, out_bytes);
    }
    if (flags_dst != nullptr) {
      if (flags_read_bytes > 0u) {
        std::memcpy(flags_dst, rd_ptr + read_flags_off, flags_read_bytes);
      }
      if (bp.flags_total_words > flags_read_words) {
        std::fill(flags_dst + flags_read_words, flags_dst + bp.flags_total_words,
                  0u);
      }
    }
    if (mf_dst != nullptr && mf_read_bytes > 0u) {
      std::memcpy(mf_dst, rd_ptr + read_mf_off, mf_read_bytes);
    }
  }

 private:
  static size_t align_up(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
  }

  void ensure_upload_stage(size_t req_bytes) {
    const sweep_vk::VkDeviceSize bytes =
        std::max<sweep_vk::VkDeviceSize>(req_bytes, kMinBufferBytes);
    if (upload_stage_.size >= bytes) return;
    ctx_.destroy_buffer(upload_stage_);
    upload_stage_ = ctx_.create_buffer(
        bytes, sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0u, true);
  }

  void ensure_read_stage(size_t req_bytes) {
    const sweep_vk::VkDeviceSize bytes =
        std::max<sweep_vk::VkDeviceSize>(req_bytes, kMinBufferBytes);
    if (read_stage_.size >= bytes) return;
    ctx_.destroy_buffer(read_stage_);
    read_stage_ = ctx_.create_buffer(
        bytes, sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            sweep_vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        true);
  }

  void upload_sync(VulkanBuffer &dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    ensure_upload_stage(bytes);
    std::memcpy(upload_stage_.mapped, src, bytes);
    ctx_.flush_buffer(upload_stage_);

    sweep_vk::check_vk(ctx_.vk.ResetCommandBuffer(cmd_buf_, 0u),
                       "vkResetCommandBuffer(static)");
    sweep_vk::VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = sweep_vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    sweep_vk::check_vk(ctx_.vk.BeginCommandBuffer(cmd_buf_, &cbbi),
                       "vkBeginCommandBuffer(static)");
    sweep_vk::VkBufferCopy reg{};
    reg.srcOffset = 0u;
    reg.dstOffset = 0u;
    reg.size = static_cast<sweep_vk::VkDeviceSize>(bytes);
    ctx_.vk.CmdCopyBuffer(cmd_buf_, upload_stage_.buf, dst.buf, 1u, &reg);
    emit_memory_barrier(sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                        sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                        sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        sweep_vk::VK_ACCESS_SHADER_READ_BIT);
    sweep_vk::check_vk(ctx_.vk.EndCommandBuffer(cmd_buf_),
                       "vkEndCommandBuffer(static)");
    submit_and_wait();
  }

  void emit_memory_barrier(sweep_vk::VkPipelineStageFlags src_stage,
                           sweep_vk::VkAccessFlags src_access,
                           sweep_vk::VkPipelineStageFlags dst_stage,
                           sweep_vk::VkAccessFlags dst_access) const {
    sweep_vk::VkMemoryBarrier mb{};
    mb.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    ctx_.vk.CmdPipelineBarrier(cmd_buf_, src_stage, dst_stage, 0u, 1u, &mb, 0u,
                               nullptr, 0u, nullptr);
  }

  void submit_and_wait() const {
    sweep_vk::check_vk(ctx_.vk.ResetFences(ctx_.device, 1u, &fence_),
                       "vkResetFences");
    sweep_vk::VkSubmitInfo si{};
    si.sType = sweep_vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd_buf_;
    sweep_vk::check_vk(ctx_.vk.QueueSubmit(ctx_.queue, 1u, &si, fence_),
                       "vkQueueSubmit");
    sweep_vk::check_vk(
        ctx_.vk.WaitForFences(ctx_.device, 1u, &fence_, sweep_vk::kTrue,
                              (std::numeric_limits<uint64_t>::max)()),
        "vkWaitForFences");
  }

  void update_descriptor_set() const {
    std::array<sweep_vk::VkDescriptorBufferInfo, 7> infos{};
    infos[0].buffer = static_dev_.buf;
    infos[0].offset = 0u;
    infos[0].range = sweep_vk::kWholeSize;

    infos[1].buffer = sim_dev_.buf;
    infos[1].offset = 0u;
    infos[1].range = sweep_vk::kWholeSize;

    infos[2].buffer = mf_dev_.buf;
    infos[2].offset = 0u;
    infos[2].range = sweep_vk::kWholeSize;

    infos[3].buffer = out_dev_.buf;
    infos[3].offset = 0u;
    infos[3].range = sweep_vk::kWholeSize;

    infos[4].buffer = flags_dev_.buf;
    infos[4].offset = 0u;
    infos[4].range = sweep_vk::kWholeSize;

    infos[5].buffer = ubo_dev_.buf;
    infos[5].offset = 0u;
    infos[5].range = kUboBytes;

    infos[6].buffer = pc_dev_.buf;
    infos[6].offset = 0u;
    infos[6].range = kPcWindowBytes;

    std::array<sweep_vk::VkWriteDescriptorSet, 7> writes{};
    for (uint32_t i = 0u; i < 7u; ++i) {
      writes[i].sType = sweep_vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = desc_set_;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      if (i < 5u) {
        writes[i].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      } else if (i == 5u) {
        writes[i].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      } else {
        writes[i].descriptorType = kVkDescriptorTypeUniformBufferDynamic;
      }
      writes[i].pBufferInfo = &infos[i];
    }
    ctx_.vk.UpdateDescriptorSets(ctx_.device,
                                 static_cast<uint32_t>(writes.size()),
                                 writes.data(), 0u, nullptr);
  }

  std::shared_ptr<VkDeviceContext> ctx_owner_;
  VkDeviceContext &ctx_;
  sweep_vk::VkDescriptorPool desc_pool_{};
  sweep_vk::VkDescriptorSet desc_set_{};
  sweep_vk::VkCommandPool cmd_pool_{};
  sweep_vk::VkCommandBuffer cmd_buf_ = nullptr;
  sweep_vk::VkFence fence_{};

  VulkanBuffer static_dev_{};
  VulkanBuffer sim_dev_{};
  VulkanBuffer mf_dev_{};
  VulkanBuffer out_dev_{};
  VulkanBuffer flags_dev_{};
  VulkanBuffer ubo_dev_{};
  VulkanBuffer pc_dev_{};
  VulkanBuffer pc_stage_{};
  VulkanBuffer upload_stage_{};
  VulkanBuffer read_stage_{};

  std::vector<uint32_t> uploaded_static_words_;
  bool static_uploaded_ = false;
  bool desc_dirty_ = true;
};

inline VkDeviceContext::~VkDeviceContext() {
  // Destroy the persistent DL session cleanly before vkDestroyDevice.
  dl_session_.reset();
  if (device != nullptr) {
    if (vk.DeviceWaitIdle) vk.DeviceWaitIdle(device);
    for (auto &p : pipelines) {
      if (p != sweep_vk::VkPipeline{} && vk.DestroyPipeline) {
        vk.DestroyPipeline(device, p, nullptr);
        p = sweep_vk::VkPipeline{};
      }
    }
    for (auto &p : dl_pipelines) {
      if (p != sweep_vk::VkPipeline{} && vk.DestroyPipeline) {
        vk.DestroyPipeline(device, p, nullptr);
        p = sweep_vk::VkPipeline{};
      }
    }
    if (pipe_layout != sweep_vk::VkPipelineLayout{} &&
        vk.DestroyPipelineLayout) {
      vk.DestroyPipelineLayout(device, pipe_layout, nullptr);
      pipe_layout = sweep_vk::VkPipelineLayout{};
    }
    if (dsl != sweep_vk::VkDescriptorSetLayout{} &&
        vk.DestroyDescriptorSetLayout) {
      vk.DestroyDescriptorSetLayout(device, dsl, nullptr);
      dsl = sweep_vk::VkDescriptorSetLayout{};
    }
    if (vk.DestroyDevice) {
      vk.DestroyDevice(device, nullptr);
    }
    device = nullptr;
  }
  if (instance != nullptr && pfnDestroyInstance != nullptr) {
    pfnDestroyInstance(instance, nullptr);
    instance = nullptr;
  }
}

inline VulkanSweepSession &VkDeviceContext::get_or_create_dl_session() {
  if (!dl_session_) {
    dl_session_ = std::make_unique<VulkanSweepSession>(*this);
  }
  return *dl_session_;
}

class VulkanContextCache {
 public:
  explicit VulkanContextCache(
      std::shared_ptr<tvb::gpu::ShaderArchive> archive = nullptr)
      : archive_(std::move(archive)) {}

  std::shared_ptr<VkDeviceContext> get_or_create(int device_index) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = contexts_.find(device_index);
    if (it != contexts_.end()) return it->second;
    auto ctx = std::make_shared<VkDeviceContext>();
    ctx->init(device_index, archive_);
    contexts_.emplace(device_index, ctx);
    return ctx;
  }

 private:
  std::mutex mu_;
  std::shared_ptr<tvb::gpu::ShaderArchive> archive_;
  std::unordered_map<int, std::shared_ptr<VkDeviceContext>> contexts_;
};

inline std::shared_ptr<VulkanContextCache> vulkan_context_cache(
    tvb::gpu::GpuContext &gpu_ctx = tvb::gpu::GpuContext::default_context()) {
  // Attach to GpuContext (whose default_context() is heap-allocated for
  // process lifetime): vendor ICDs dlopen()'d inside vkCreateInstance register
  // __cxa_atexit destructors that run LIFO *before* static destructors,
  // making vkDestroyDevice/vkDestroyInstance unsafe during process exit.
  // Per-sweep buffers/pools/fences are freed synchronously by VulkanSweepSession.
  (void)sweep_vk::global_vk_lib();
  return gpu_ctx.get_or_create_vulkan_cache([&]() {
    return std::make_shared<VulkanContextCache>(
        gpu_ctx.try_shader_archive_ptr());
  });
}

}  // namespace vulkan_detail

/// @brief Execute a batch of sweep groups on Vulkan using @p gpu_ctx.
/// @ingroup tvb_sim
inline void execute_vulkan_groups(
    tvb::gpu::GpuContext &gpu_ctx, const CompiledNetwork &net,
    const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  if (groups_to_run.empty()) return;

  const int dev_idx = resolved_dev.device.device_index;
  if (dev_idx < 0) {
    throw std::runtime_error("no Vulkan device resolved for sweep execution");
  }
  auto ctx =
      vulkan_detail::vulkan_context_cache(gpu_ctx)->get_or_create(dev_idx);

  const uint64_t max_ssbo = ctx->max_ssbo_range();
  const uint64_t dev_local =
      resolved_dev.device.device_local_bytes > 0u
          ? resolved_dev.device.device_local_bytes
          : ctx->device_local_bytes();
  const uint64_t max_alloc =
      resolved_dev.device.max_memory_alloc_size > 0u
          ? resolved_dev.device.max_memory_alloc_size
          : ctx->max_alloc_size();
  const uint32_t max_wg_x =
      ctx->props.limits.maxComputeWorkGroupCount[0] > 0u
          ? ctx->props.limits.maxComputeWorkGroupCount[0]
          : 65535u;

  std::lock_guard<std::mutex> exec_lk(ctx->exec_mu);
  vulkan_detail::VulkanSweepSession session(*ctx);
  gpu_sweep::execute_gpu_groups_with_runner(
      net, plan, cfg, pre, max_ssbo, max_alloc, dev_local, max_wg_x,
      groups_to_run, completed_groups, result, check_interrupt_cb,
      [&](const gpu_sweep::ArenaPlan &ap,
          const gpu_sweep::GpuPreparedBatchPlan &bp, uint32_t *out_dst,
          uint32_t *flags_dst, uint32_t *mf_dst) {
        session.run_batch(ap, bp, out_dst, flags_dst, mf_dst,
                          check_interrupt_cb);
      },
      /*override_b_cap=*/0u,
      /*prebuilt_ap=*/nullptr);
}

/// @brief Execute a batch of sweep groups on Vulkan using the default GPU context.
/// @ingroup tvb_sim
inline void execute_vulkan_groups(
    const CompiledNetwork &net, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  execute_vulkan_groups(tvb::gpu::GpuContext::default_context(), net, plan, cfg,
                        pre, resolved_dev, groups_to_run, completed_groups,
                        result, check_interrupt_cb);
}

/// @brief Execute a generic 20-op DL forward/backward command tape on Vulkan using @p gpu_ctx.
/// @ingroup tvb_sim
/// @param gpu_ctx GPU context owning the shader archive and device caches.
/// @param resolved_dev Target resolved Vulkan device.
/// @param static_words Packed static arena words.
/// @param sim_init_words Initial simulation arena words.
/// @param mf_init_words Initial monitor/feature arena words.
/// @param cmd_meta_ptr Pointer to command metadata `[pid, wg_x, cmd_idx, flags]` tuples.
/// @param n_cmds Number of commands in the tape.
/// @param pc_words_ptr Pointer to 16-word push-constant blocks per command.
/// @param sim_total_words Total size of SimArena in 32-bit words.
/// @param mf_total_words Total size of MonFeatArena in 32-bit words.
/// @param out_total_words Total size of OutArena in 32-bit words.
/// @param flags_total_words Total size of FlagsArena in 32-bit words.
/// @param out_dst Host output float buffer of length `out_total_words` (or `nullptr`).
/// @param check_interrupt_cb Optional cancellation callback.
/// @throws std::runtime_error If DL SPIR-V shaders or Vulkan device are unavailable.
inline void execute_vulkan_dl_tape(
    tvb::gpu::GpuContext &gpu_ctx, const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb = {}) {
  auto arch = gpu_ctx.try_shader_archive_ptr();
  if (arch == nullptr || !arch->has_all_dl_spv()) {
    throw std::runtime_error("DL SPIR-V shaders unavailable");
  }
  const int dev_idx = resolved_dev.device.device_index;
  if (dev_idx < 0) {
    throw std::runtime_error("no Vulkan device resolved for DL tape execution");
  }
  auto ctx =
      vulkan_detail::vulkan_context_cache(gpu_ctx)->get_or_create(dev_idx);
  const uint32_t max_wg_x =
      ctx->props.limits.maxComputeWorkGroupCount[0] > 0u
          ? ctx->props.limits.maxComputeWorkGroupCount[0]
          : 65535u;

  gpu_sweep::GpuPreparedBatchPlan bp;
  const uint32_t used_dl_mask = gpu_sweep::build_dl_tape_batch_plan(
      static_words, sim_init_words, mf_init_words, cmd_meta_ptr, n_cmds,
      pc_words_ptr, sim_total_words, mf_total_words, out_total_words,
      flags_total_words, max_wg_x, /*insert_barriers=*/true, bp);

  std::vector<uint32_t> out_words(out_total_words, 0u);
  gpu_sweep::ArenaPlan dummy_ap;
  std::lock_guard<std::mutex> exec_lk(ctx->exec_mu);
  vulkan_detail::VulkanSweepSession &session = ctx->get_or_create_dl_session();
  session.run_batch(dummy_ap, bp,
                    out_words.empty() ? nullptr : out_words.data(), nullptr,
                    nullptr, check_interrupt_cb, /*is_dl=*/true, used_dl_mask);
  if (out_dst != nullptr && out_total_words > 0u) {
    std::memcpy(out_dst, out_words.data(),
                static_cast<size_t>(out_total_words) * sizeof(float));
  }
}

/// @brief Execute a generic 20-op DL forward/backward command tape on Vulkan using the default GPU context.
/// @ingroup tvb_sim
/// @param resolved_dev Target resolved Vulkan device.
/// @param static_words Packed static arena words.
/// @param sim_init_words Initial simulation arena words.
/// @param mf_init_words Initial monitor/feature arena words.
/// @param cmd_meta_ptr Pointer to command metadata `[pid, wg_x, cmd_idx, flags]` tuples.
/// @param n_cmds Number of commands in the tape.
/// @param pc_words_ptr Pointer to 16-word push-constant blocks per command.
/// @param sim_total_words Total size of SimArena in 32-bit words.
/// @param mf_total_words Total size of MonFeatArena in 32-bit words.
/// @param out_total_words Total size of OutArena in 32-bit words.
/// @param flags_total_words Total size of FlagsArena in 32-bit words.
/// @param out_dst Host output float buffer of length `out_total_words` (or `nullptr`).
/// @param check_interrupt_cb Optional cancellation callback.
/// @throws std::runtime_error If DL SPIR-V shaders or Vulkan device are unavailable.
inline void execute_vulkan_dl_tape(
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb = {}) {
  execute_vulkan_dl_tape(tvb::gpu::GpuContext::default_context(), resolved_dev,
                         static_words, sim_init_words, mf_init_words,
                         cmd_meta_ptr, n_cmds, pc_words_ptr, sim_total_words,
                         mf_total_words, out_total_words, flags_total_words,
                         out_dst, check_interrupt_cb);
}

}  // namespace tvb::ir

#endif  // TVB_SWEEP_HAS_PRECOMPUTED && !TVB_SWEEP_VULKAN_PRECOMPUTED_HPP
