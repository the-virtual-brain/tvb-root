#pragma once
/// @file tvb_gpu_device.hpp
/// @brief Device enumeration, capability probing, and selection policy for TVB
///        v2 IR parameter sweeps across CPU (OpenMP/SIMD), Vulkan 1.1 compute,
///        native Apple Metal 2.3 compute, and browser WebGPU (Emscripten).

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_compiled_network.hpp"
#include "../gpu/gpu_context.hpp"
#include "tvb_gpu_device_types.hpp"
#include "../gpu/tvb_vk_api.hpp"

#include "tvb_sweep_metal.hpp"
#include "tvb_sweep_webgpu.hpp"

namespace tvb::ir {

namespace gpu_detail {

inline std::string trim_lower_ascii(const std::string &s) {
  size_t b = 0u;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
    ++b;
  }
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) {
    --e;
  }
  std::string out;
  out.reserve(e - b);
  for (size_t i = b; i < e; ++i) {
    out.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(s[i]))));
  }
  return out;
}

inline bool is_software_vk_device(const char *name_cstr,
                                  uint32_t vk_device_type) {
  if (vk_device_type ==
      static_cast<uint32_t>(sweep_vk::VK_PHYSICAL_DEVICE_TYPE_CPU)) {
    return true;
  }
  const std::string lower =
      trim_lower_ascii(name_cstr != nullptr ? std::string(name_cstr) : "");
  return lower.find("llvmpipe") != std::string::npos ||
         lower.find("lavapipe") != std::string::npos ||
         lower.find("swiftshader") != std::string::npos ||
         lower.find("microsoft basic render") != std::string::npos ||
         lower.find("warp") != std::string::npos;
}

inline int vk_device_type_rank(uint32_t vk_device_type) {
  switch (vk_device_type) {
    case static_cast<uint32_t>(sweep_vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU):
      return 4;
    case static_cast<uint32_t>(
        sweep_vk::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU):
      return 3;
    case static_cast<uint32_t>(sweep_vk::VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU):
      return 2;
    case static_cast<uint32_t>(sweep_vk::VK_PHYSICAL_DEVICE_TYPE_OTHER):
      return 1;
    default:
      return 0;
  }
}

inline bool parse_nonneg_int(const std::string &s, int &out) {
  if (s.empty()) return false;
  uint64_t val = 0u;
  for (char ch : s) {
    if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
    val = val * 10u + static_cast<uint64_t>(ch - '0');
    if (val > 1000000ull) return false;
  }
  out = static_cast<int>(val);
  return true;
}

inline int select_best_vk_candidate(const std::vector<SweepDeviceInfo> &devices,
                                    bool require_hardware) {
  int best_idx = -1;
  for (size_t i = 0u; i < devices.size(); ++i) {
    const SweepDeviceInfo &d = devices[i];
    if (d.kind != SweepDeviceKind::Vulkan) continue;
    if (d.vk_api_version < sweep_vk::kApiVersion11) continue;
    if (d.compute_queue_family < 0) continue;
    if (require_hardware && !d.is_hardware_gpu) continue;
    if (best_idx < 0) {
      best_idx = static_cast<int>(i);
      continue;
    }
    const SweepDeviceInfo &cur = devices[static_cast<size_t>(best_idx)];
    const int hw_d = d.is_hardware_gpu ? 1 : 0;
    const int hw_c = cur.is_hardware_gpu ? 1 : 0;
    if (hw_d != hw_c) {
      if (hw_d > hw_c) best_idx = static_cast<int>(i);
      continue;
    }
    const int rd = vk_device_type_rank(d.vk_device_type);
    const int rc = vk_device_type_rank(cur.vk_device_type);
    if (rd != rc) {
      if (rd > rc) best_idx = static_cast<int>(i);
      continue;
    }
    if (d.device_local_bytes > cur.device_local_bytes) {
      best_idx = static_cast<int>(i);
    }
  }
  return best_idx;
}

inline int select_best_simple_gpu_candidate(
    const std::vector<SweepDeviceInfo> &devices, SweepDeviceKind kind,
    bool require_hardware) {
  int best_idx = -1;
  for (size_t i = 0u; i < devices.size(); ++i) {
    const SweepDeviceInfo &d = devices[i];
    if (d.kind != kind) continue;
    if (require_hardware && !d.is_hardware_gpu) continue;
    if (best_idx < 0) {
      best_idx = static_cast<int>(i);
      continue;
    }
    const SweepDeviceInfo &cur = devices[static_cast<size_t>(best_idx)];
    const int hw_d = d.is_hardware_gpu ? 1 : 0;
    const int hw_c = cur.is_hardware_gpu ? 1 : 0;
    if (hw_d != hw_c) {
      if (hw_d > hw_c) best_idx = static_cast<int>(i);
      continue;
    }
    if (d.device_local_bytes > cur.device_local_bytes) {
      best_idx = static_cast<int>(i);
    }
  }
  return best_idx;
}

inline int select_best_auto_hw_candidate(
    const std::vector<SweepDeviceInfo> &devices, bool vk_ok, bool mtl_ok,
    bool wg_ok) {
  // Prioritize the platform-native GPU backend first, then fall back to any
  // other supported hardware GPU present in `devices`. In real runs
  // `available_sweep_devices()` only enumerates backends supported on the
  // current platform, while unit tests can exercise mock device lists
  // uniformly across Linux, macOS, Windows, and Emscripten WASM32.
#if defined(__EMSCRIPTEN__)
  if (wg_ok) {
    const int wg = select_best_simple_gpu_candidate(
        devices, SweepDeviceKind::WebGPU, /*require_hardware=*/true);
    if (wg >= 0) return wg;
  }
  if (vk_ok) {
    const int vk = select_best_vk_candidate(devices, /*require_hardware=*/true);
    if (vk >= 0) return vk;
  }
  if (mtl_ok) {
    const int mtl = select_best_simple_gpu_candidate(
        devices, SweepDeviceKind::Metal, /*require_hardware=*/true);
    if (mtl >= 0) return mtl;
  }
  return -1;
#elif defined(__APPLE__)
  if (mtl_ok) {
    const int mtl = select_best_simple_gpu_candidate(
        devices, SweepDeviceKind::Metal, /*require_hardware=*/true);
    if (mtl >= 0) return mtl;
  }
  if (vk_ok) {
    const int vk = select_best_vk_candidate(devices, /*require_hardware=*/true);
    if (vk >= 0) return vk;
  }
  if (wg_ok) {
    const int wg = select_best_simple_gpu_candidate(
        devices, SweepDeviceKind::WebGPU, /*require_hardware=*/true);
    if (wg >= 0) return wg;
  }
  return -1;
#else
  if (vk_ok) {
    const int vk = select_best_vk_candidate(devices, /*require_hardware=*/true);
    if (vk >= 0) return vk;
  }
  if (mtl_ok) {
    const int mtl = select_best_simple_gpu_candidate(
        devices, SweepDeviceKind::Metal, /*require_hardware=*/true);
    if (mtl >= 0) return mtl;
  }
  if (wg_ok) {
    const int wg = select_best_simple_gpu_candidate(
        devices, SweepDeviceKind::WebGPU, /*require_hardware=*/true);
    if (wg >= 0) return wg;
  }
  return -1;
#endif
}

struct VulkanProbeResult {
  std::vector<SweepDeviceInfo> devices;
  std::string diagnostic;
};

inline VulkanProbeResult probe_vulkan_devices_uncached() {
  VulkanProbeResult res;
#if defined(__EMSCRIPTEN__)
  res.diagnostic = "Vulkan is unavailable under Emscripten WASM32";
#else
  sweep_vk::VkLibrary &lib = sweep_vk::global_vk_lib();
  if (!lib.load()) {
    res.diagnostic = "could not load Vulkan runtime library";
    return res;
  }
  sweep_vk::PFN_vkGetInstanceProcAddr gipa = lib.vkGetInstanceProcAddr;
  sweep_vk::VkInstance inst = sweep_vk::create_vk_instance(gipa);
  if (inst == nullptr) {
    res.diagnostic = "vkCreateInstance failed (check Vulkan ICD configuration)";
    return res;
  }

  auto destroy_i = reinterpret_cast<sweep_vk::PFN_vkDestroyInstance>(
      gipa(inst, "vkDestroyInstance"));
  auto enum_p = reinterpret_cast<sweep_vk::PFN_vkEnumeratePhysicalDevices>(
      gipa(inst, "vkEnumeratePhysicalDevices"));
  auto get_p = reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceProperties>(
      gipa(inst, "vkGetPhysicalDeviceProperties"));
  auto get_p2 = reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceProperties2>(
      gipa(inst, "vkGetPhysicalDeviceProperties2"));
  auto get_f = reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceFeatures>(
      gipa(inst, "vkGetPhysicalDeviceFeatures"));
  auto get_m =
      reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceMemoryProperties>(
          gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
  auto get_q =
      reinterpret_cast<sweep_vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
          gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));

  if (enum_p == nullptr || get_p == nullptr || get_f == nullptr ||
      get_m == nullptr || get_q == nullptr) {
    res.diagnostic = "missing core Vulkan instance physical-device entrypoints";
  } else {
    uint32_t count = 0u;
    const sweep_vk::VkResult er = enum_p(inst, &count, nullptr);
    if (er != sweep_vk::VK_SUCCESS) {
      res.diagnostic = "vkEnumeratePhysicalDevices failed (VkResult=" +
                       std::to_string(er) + ")";
    } else if (count == 0u) {
      res.diagnostic = "vkEnumeratePhysicalDevices returned 0 physical devices";
    } else {
      std::vector<sweep_vk::VkPhysicalDevice> pds(count, nullptr);
      const sweep_vk::VkResult er2 = enum_p(inst, &count, pds.data());
      if (er2 != sweep_vk::VK_SUCCESS) {
        res.diagnostic =
            "vkEnumeratePhysicalDevices data query failed (VkResult=" +
            std::to_string(er2) + ")";
      } else {
        uint32_t skipped_no_compute = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
          sweep_vk::VkPhysicalDeviceProperties props{};
          sweep_vk::VkPhysicalDeviceFeatures feats{};
          sweep_vk::VkPhysicalDeviceMemoryProperties mem{};
          get_p(pds[i], &props);
          get_f(pds[i], &feats);
          (void)feats;
          get_m(pds[i], &mem);

          uint32_t qcount = 0u;
          get_q(pds[i], &qcount, nullptr);
          int compute_qf = -1;
          if (qcount > 0u) {
            std::vector<sweep_vk::VkQueueFamilyProperties> qfams(qcount);
            get_q(pds[i], &qcount, qfams.data());
            for (uint32_t q = 0u; q < qcount; ++q) {
              if ((qfams[q].queueFlags & sweep_vk::VK_QUEUE_COMPUTE_BIT) &&
                  qfams[q].queueCount > 0u) {
                compute_qf = static_cast<int>(q);
                if (!(qfams[q].queueFlags & sweep_vk::VK_QUEUE_GRAPHICS_BIT)) {
                  break;
                }
              }
            }
          }
          if (compute_qf < 0) {
            ++skipped_no_compute;
            continue;
          }

          uint64_t dl_bytes = 0u;
          for (uint32_t h = 0u; h < mem.memoryHeapCount; ++h) {
            if (mem.memoryHeaps[h].flags &
                sweep_vk::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
              dl_bytes += static_cast<uint64_t>(mem.memoryHeaps[h].size);
            }
          }
          if (dl_bytes == 0u && mem.memoryHeapCount > 0u) {
            dl_bytes = static_cast<uint64_t>(mem.memoryHeaps[0].size);
          }

          uint64_t max_alloc = dl_bytes;
          uint32_t subgroup_sz = 32u;
          if (props.apiVersion >= sweep_vk::kApiVersion11 &&
              get_p2 != nullptr) {
            sweep_vk::VkPhysicalDeviceMaintenance3Properties m3{};
            m3.sType = sweep_vk::
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
            m3.pNext = nullptr;

            sweep_vk::VkPhysicalDeviceSubgroupProperties sg{};
            sg.sType = sweep_vk::
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            sg.pNext = &m3;

            sweep_vk::VkPhysicalDeviceProperties2 p2{};
            p2.sType = sweep_vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sg;
            get_p2(pds[i], &p2);
            if (sg.subgroupSize > 0u) {
              subgroup_sz = sg.subgroupSize;
            }
            if (m3.maxMemoryAllocationSize > 0u) {
              max_alloc = static_cast<uint64_t>(m3.maxMemoryAllocationSize);
            }
          }

          SweepDeviceInfo info;
          info.id = "vulkan:" + std::to_string(i);
          info.kind = SweepDeviceKind::Vulkan;
          info.device_index = static_cast<int>(i);
          info.name = props.deviceName;
          info.vk_device_type = static_cast<uint32_t>(props.deviceType);
          info.vk_api_version = props.apiVersion;
          info.is_software_rasterizer = is_software_vk_device(
              props.deviceName, static_cast<uint32_t>(props.deviceType));
          info.is_hardware_gpu = !info.is_software_rasterizer;
          // All GPU sweep shaders target universal ds64 emulation.
          info.supports_fp64 = false;
          info.device_local_bytes = dl_bytes;
          info.max_storage_buffer_range =
              static_cast<uint64_t>(props.limits.maxStorageBufferRange);
          info.max_memory_alloc_size = max_alloc;
          info.max_shared_memory_bytes = props.limits.maxComputeSharedMemorySize;
          info.max_workgroup_count = {props.limits.maxComputeWorkGroupCount[0],
                                      props.limits.maxComputeWorkGroupCount[1],
                                      props.limits.maxComputeWorkGroupCount[2]};
          info.subgroup_size = subgroup_sz;
          info.compute_queue_family = compute_qf;
          res.devices.push_back(std::move(info));
        }
        if (res.devices.empty()) {
          res.diagnostic = "found " + std::to_string(count) +
                           " physical device(s), but " +
                           std::to_string(skipped_no_compute) +
                           " lacked a compute queue family";
        }
      }
    }
  }
  if (destroy_i != nullptr) destroy_i(inst, nullptr);
#endif
  return res;
}

/// Return cached Vulkan physical-device probe results stored on `gpu_ctx`.
inline std::shared_ptr<const VulkanProbeResult> cached_vulkan_probe(
    tvb::gpu::GpuContext &gpu_ctx = tvb::gpu::GpuContext::default_context()) {
  return gpu_ctx.get_or_create_extra_cache<VulkanProbeResult>(
      "vulkan_probe_cache", []() {
        return std::make_shared<VulkanProbeResult>(
            probe_vulkan_devices_uncached());
      });
}

/// Enumerate Vulkan 1.1 compute devices using the probe cache on `gpu_ctx`.
inline std::vector<SweepDeviceInfo> probe_vulkan_devices(
    tvb::gpu::GpuContext &gpu_ctx = tvb::gpu::GpuContext::default_context()) {
  return cached_vulkan_probe(gpu_ctx)->devices;
}

inline bool is_platform_unavail_reason(const std::string &reason) {
  return reason.find("only available on") != std::string::npos ||
         reason.find("unavailable") != std::string::npos;
}

inline bool resolve_gpu_backend_spec(
    const std::vector<SweepDeviceInfo> &devices, const std::string &raw_spec,
    const std::string &norm, const std::string &prefix,
    const std::string &label, SweepDeviceKind kind, bool net_supported,
    const std::string &unsupported_reason, const std::string &probe_diag,
    ResolvedSweepDevice &res) {
  const std::string ds64_alias = prefix + "-ds64";
  const std::string idx_prefix = prefix + ":";
  const bool is_bare = (norm == prefix || norm == ds64_alias);
  const bool is_indexed = (norm.rfind(idx_prefix, 0) == 0);
  if (!is_bare && !is_indexed) {
    return false;
  }

  bool want_ds64 = (norm == ds64_alias);
  int ord = -1;
  if (is_indexed) {
    std::string rest = norm.substr(idx_prefix.size());
    const size_t colon = rest.find(':');
    if (colon != std::string::npos) {
      const std::string suffix = rest.substr(colon + 1u);
      if (suffix != "ds64") {
        throw std::invalid_argument("Unsupported " + label +
                                    " device modifier in '" + raw_spec +
                                    "'; expected ':ds64'");
      }
      want_ds64 = true;
      rest = rest.substr(0u, colon);
    } else if (rest.size() > 5u &&
               rest.compare(rest.size() - 5u, 5u, "-ds64") == 0) {
      want_ds64 = true;
      rest = rest.substr(0u, rest.size() - 5u);
    }
    if (!parse_nonneg_int(rest, ord)) {
      throw std::invalid_argument("Invalid " + label + " device specifier '" +
                                  raw_spec + "'");
    }
  }

  bool has_any_of_kind = false;
  for (const auto &d : devices) {
    if (d.kind == kind) {
      has_any_of_kind = true;
      break;
    }
  }

  if (!net_supported &&
      (has_any_of_kind || !is_platform_unavail_reason(unsupported_reason))) {
    std::string msg = "Requested device='" + raw_spec +
                      "', but network uses features/models not supported on " +
                      label + " GPU";
    if (!unsupported_reason.empty()) {
      msg += " (" + unsupported_reason + ")";
    }
    throw std::invalid_argument(msg);
  }

  const std::string &eff_diag =
      !probe_diag.empty() ? probe_diag : unsupported_reason;

  if (is_bare) {
    const int idx = (kind == SweepDeviceKind::Vulkan)
                        ? select_best_vk_candidate(devices,
                                                   /*require_hardware=*/false)
                        : select_best_simple_gpu_candidate(
                              devices, kind, /*require_hardware=*/false);
    if (idx < 0) {
      std::string msg = "Requested device='" + raw_spec + "', but no " + label +
                        " compute device is available";
      if (!eff_diag.empty()) {
        msg += " (" + eff_diag + ")";
      }
      throw std::runtime_error(msg);
    }
    res.device = devices[static_cast<size_t>(idx)];
    res.force_ds64 = want_ds64;
    res.use_ds64 = true;
    return true;
  }

  for (const auto &d : devices) {
    if (d.kind == kind && d.device_index == ord) {
      if (kind == SweepDeviceKind::Vulkan &&
          (d.vk_api_version < sweep_vk::kApiVersion11 ||
           d.compute_queue_family < 0)) {
        throw std::runtime_error(
            "Requested device '" + raw_spec +
            "' does not meet Vulkan 1.1 compute requirements");
      }
      res.device = d;
      res.force_ds64 = want_ds64;
      res.use_ds64 = true;
      return true;
    }
  }
  std::string msg =
      "Requested " + label + " device '" + raw_spec + "' not found";
  if (!eff_diag.empty()) {
    msg += " (" + eff_diag + ")";
  }
  throw std::runtime_error(msg);
}

}  // namespace gpu_detail

/// @brief Enumerate all CPU and GPU sweep devices visible through @p gpu_ctx.
/// @ingroup tvb_sim
/// @param gpu_ctx GPU execution context used for Metal/Vulkan probing and caching.
/// @return List of discovered @ref SweepDeviceInfo descriptors (always includes CPU OpenMP).
inline std::vector<SweepDeviceInfo> available_sweep_devices(
    tvb::gpu::GpuContext &gpu_ctx) {
  std::vector<SweepDeviceInfo> out;
  SweepDeviceInfo cpu;
  cpu.id = "cpu-openmp";
  cpu.kind = SweepDeviceKind::CpuOpenMP;
  cpu.device_index = -1;
  cpu.name = "CPU OpenMP";
  cpu.is_hardware_gpu = false;
  cpu.is_software_rasterizer = false;
  cpu.supports_fp64 = true;
  out.push_back(std::move(cpu));

  for (const auto &md : metal::enumerate_metal_devices(gpu_ctx)) {
    SweepDeviceInfo info;
    info.id = "metal:" + std::to_string(md.ordinal);
    info.kind = SweepDeviceKind::Metal;
    info.device_index = md.ordinal;
    info.name = md.name.empty() ? "Metal GPU" : md.name;
    info.is_software_rasterizer = md.is_software_rasterizer;
    info.is_hardware_gpu = !md.is_software_rasterizer;
    info.supports_fp64 = false;
    info.device_local_bytes = (md.recommended_max_working_set_size > 0u)
                                  ? md.recommended_max_working_set_size
                                  : md.max_buffer_length;
    info.max_storage_buffer_range = md.max_buffer_length;
    info.max_memory_alloc_size = md.max_buffer_length;
    info.max_shared_memory_bytes = (md.max_threadgroup_memory_length > 0u)
                                       ? md.max_threadgroup_memory_length
                                       : 32768u;
    info.max_workgroup_count = {65535u, 65535u, 65535u};
    info.subgroup_size = 32u;
    out.push_back(std::move(info));
  }

  std::vector<SweepDeviceInfo> vk_devs = gpu_detail::probe_vulkan_devices(gpu_ctx);
  for (auto &d : vk_devs) {
    out.push_back(std::move(d));
  }

  for (const auto &wd : webgpu::enumerate_webgpu_devices()) {
    SweepDeviceInfo info;
    info.id = "webgpu:" + std::to_string(wd.ordinal);
    info.kind = SweepDeviceKind::WebGPU;
    info.device_index = wd.ordinal;
    info.name = wd.name.empty() ? "WebGPU" : wd.name;
    info.is_software_rasterizer = wd.is_software_rasterizer;
    info.is_hardware_gpu = !wd.is_software_rasterizer;
    info.supports_fp64 = false;
    info.device_local_bytes = (wd.max_buffer_size > 0u)
                                  ? wd.max_buffer_size
                                  : wd.max_storage_buffer_binding_size;
    info.max_storage_buffer_range = wd.max_storage_buffer_binding_size;
    info.max_memory_alloc_size = wd.max_buffer_size;
    info.max_shared_memory_bytes = 16384u;
    info.max_workgroup_count = {
        wd.max_workgroup_count_x > 0u ? wd.max_workgroup_count_x : 65535u,
        65535u, 65535u};
    info.subgroup_size = 32u;
    out.push_back(std::move(info));
  }

  return out;
}

/// @brief Enumerate all CPU and GPU sweep devices visible on the default GPU context.
/// @ingroup tvb_sim
/// @return List of discovered @ref SweepDeviceInfo descriptors.
inline std::vector<SweepDeviceInfo> available_sweep_devices() {
  return available_sweep_devices(tvb::gpu::GpuContext::default_context());
}

/// @brief Return `true` if at least one Vulkan 1.1 compute device is available on @p gpu_ctx.
/// @ingroup tvb_sim
/// @param gpu_ctx GPU execution context used for device probing.
/// @return `true` when at least one Vulkan 1.1 device with a compute queue is present.
inline bool has_vulkan_device(tvb::gpu::GpuContext &gpu_ctx) {
  for (const SweepDeviceInfo &d : available_sweep_devices(gpu_ctx)) {
    if (d.kind == SweepDeviceKind::Vulkan &&
        d.vk_api_version >= sweep_vk::kApiVersion11 &&
        d.compute_queue_family >= 0) {
      return true;
    }
  }
  return false;
}

/// @brief Return `true` if at least one Vulkan 1.1 compute device is available on the default GPU context.
/// @ingroup tvb_sim
/// @return `true` when at least one Vulkan 1.1 compute device is available.
inline bool has_vulkan_device() {
  return has_vulkan_device(tvb::gpu::GpuContext::default_context());
}

/// @brief Return `true` if Apple Metal compute is supported on @p gpu_ctx.
/// @ingroup tvb_sim
/// @param gpu_ctx GPU execution context owning the shader archive and Metal cache.
/// @return `true` when Metal devices and core MSL sweep shaders are available.
inline bool has_metal_device(tvb::gpu::GpuContext &gpu_ctx) {
  return metal::is_metal_supported(gpu_ctx);
}

/// @brief Return `true` if Apple Metal compute is supported on the default GPU context.
/// @ingroup tvb_sim
/// @return `true` when Metal devices and core MSL sweep shaders are available.
inline bool has_metal_device() { return metal::is_metal_supported(); }

/// @brief Return `true` if browser WebGPU compute is available.
/// @ingroup tvb_sim
/// @return `true` when registered WebGPU runtime hooks report at least one adapter.
inline bool has_webgpu_device() { return webgpu::is_webgpu_available(); }

/// @brief Return `true` if any non-software hardware GPU compute device is available on @p gpu_ctx.
/// @ingroup tvb_sim
/// @param gpu_ctx GPU execution context used for device probing.
/// @return `true` when a hardware GPU device supporting Vulkan 1.1, Metal, or WebGPU is present.
inline bool has_hardware_gpu_device(tvb::gpu::GpuContext &gpu_ctx) {
  for (const SweepDeviceInfo &d : available_sweep_devices(gpu_ctx)) {
    if (d.is_hardware_gpu &&
        (d.kind != SweepDeviceKind::Vulkan ||
         (d.vk_api_version >= sweep_vk::kApiVersion11 &&
          d.compute_queue_family >= 0))) {
      return true;
    }
  }
  return false;
}

/// @brief Return `true` if any non-software hardware GPU compute device is available on the default GPU context.
/// @ingroup tvb_sim
/// @return `true` when a supported hardware GPU compute device is present.
inline bool has_hardware_gpu_device() {
  return has_hardware_gpu_device(tvb::gpu::GpuContext::default_context());
}

/// @brief Resolve a sweep device specifier against a pre-enumerated device list.
/// @ingroup tvb_sim
/// @param devices Candidate device list (typically from @ref available_sweep_devices).
/// @param device_arg User/caller device specifier (`""`, `"auto"`, `"cpu"`, `"metal[:idx]"`, `"vulkan[:idx]"`, `"webgpu[:idx]"`).
/// @param device_explicit_flag Whether the caller explicitly requested a device (suppresses `TVB_SWEEP_DEVICE` and GPU advisory warnings when empty).
/// @param support Per-backend network support flags and diagnostic messages.
/// @return Resolved @ref ResolvedSweepDevice descriptor.
/// @throws std::invalid_argument If @p device_arg is malformed, unsupported, or the network uses features unsupported by the requested backend.
/// @throws std::runtime_error If the requested GPU backend or device index is unavailable.
inline ResolvedSweepDevice resolve_sweep_device_from_list(
    const std::vector<SweepDeviceInfo> &devices, const std::string &device_arg,
    bool device_explicit_flag, const SweepBackendSupport &support) {
  ResolvedSweepDevice res;

  SweepDeviceInfo cpu_fallback;
  bool found_cpu = false;
  for (const auto &d : devices) {
    if (d.kind == SweepDeviceKind::CpuOpenMP) {
      cpu_fallback = d;
      found_cpu = true;
      break;
    }
  }
  if (!found_cpu) {
    cpu_fallback.id = "cpu-openmp";
    cpu_fallback.kind = SweepDeviceKind::CpuOpenMP;
    cpu_fallback.name = "CPU OpenMP";
    cpu_fallback.supports_fp64 = true;
  }

  const int best_hw_supported = gpu_detail::select_best_auto_hw_candidate(
      devices, support.vulkan_supported, support.metal_supported,
      support.webgpu_supported);
  const int best_hw_any =
      gpu_detail::select_best_auto_hw_candidate(devices, true, true, true);
  const int best_hw_info =
      (best_hw_supported >= 0) ? best_hw_supported : best_hw_any;
  if (best_hw_info >= 0) {
    const SweepDeviceInfo &hw = devices[static_cast<size_t>(best_hw_info)];
    res.available_gpu_name = hw.name;
    res.available_gpu_kind = hw.kind;
  }

  std::string raw_spec = device_arg;
  std::string norm = gpu_detail::trim_lower_ascii(raw_spec);
  bool eff_explicit = device_explicit_flag;

  if (norm.empty() && device_explicit_flag) {
    // Callers like CompiledCppSim._run_wide set device_explicit=true and leave
    // device="" (meaning CPU without warning).
    norm = "cpu-openmp";
  } else if (norm.empty()) {
    const char *env = std::getenv("TVB_SWEEP_DEVICE");
    if (env != nullptr) {
      std::string env_norm = gpu_detail::trim_lower_ascii(env);
      if (!env_norm.empty()) {
        raw_spec = env;
        norm = env_norm;
        eff_explicit = true;
      }
    }
  } else {
    eff_explicit = true;
  }

  if (norm.empty()) {
    norm = "cpu-openmp";
  }

  res.device_explicit = eff_explicit;

  if (norm == "cpu" || norm == "cpu-openmp") {
    res.device = cpu_fallback;
    res.use_ds64 = false;
    res.should_warn_gpu_available = !eff_explicit && best_hw_supported >= 0;
    return res;
  }

  if (norm == "auto") {
    if (best_hw_supported >= 0) {
      res.device = devices[static_cast<size_t>(best_hw_supported)];
      res.use_ds64 = true;
      return res;
    }
    res.device = cpu_fallback;
    res.use_ds64 = false;
    return res;
  }

  if (gpu_detail::resolve_gpu_backend_spec(
          devices, raw_spec, norm, "metal", "Metal", SweepDeviceKind::Metal,
          support.metal_supported, support.metal_reason,
          support.metal_probe_diag, res)) {
    return res;
  }

  if (gpu_detail::resolve_gpu_backend_spec(
          devices, raw_spec, norm, "vulkan", "Vulkan", SweepDeviceKind::Vulkan,
          support.vulkan_supported, support.vulkan_reason,
          support.vulkan_probe_diag, res)) {
    return res;
  }

  if (gpu_detail::resolve_gpu_backend_spec(
          devices, raw_spec, norm, "webgpu", "WebGPU", SweepDeviceKind::WebGPU,
          support.webgpu_supported, support.webgpu_reason,
          support.webgpu_probe_diag, res)) {
    return res;
  }

  throw std::invalid_argument(
      "Unsupported sweep device '" + raw_spec +
      "'; expected 'auto', 'cpu', 'cpu-openmp', 'vulkan', 'vulkan:<index>', "
      "'metal', 'metal:<index>', 'webgpu', or 'webgpu:<index>'.");
}

/// @brief Resolve a sweep device specifier against a pre-enumerated device list.
/// @ingroup tvb_sim
/// @param devices Candidate device list.
/// @param device_arg Device specifier string.
/// @param device_explicit_flag Whether the device was explicitly specified by the caller.
/// @param vulkan_net_supported Uniform GPU backend support flag applied across GPU backends.
/// @param unsupported_reason Diagnostic reason when @p vulkan_net_supported is `false`.
/// @param vulkan_probe_diag Vulkan runtime probe diagnostic string.
/// @return Resolved @ref ResolvedSweepDevice descriptor.
/// @throws std::invalid_argument If @p device_arg is malformed or unsupported.
/// @throws std::runtime_error If the requested GPU device is unavailable.
inline ResolvedSweepDevice resolve_sweep_device_from_list(
    const std::vector<SweepDeviceInfo> &devices, const std::string &device_arg,
    bool device_explicit_flag, bool vulkan_net_supported,
    const std::string &unsupported_reason = "",
    const std::string &vulkan_probe_diag = "") {
  SweepBackendSupport sup;
  sup.vulkan_supported = vulkan_net_supported;
  sup.vulkan_reason = unsupported_reason;
  sup.vulkan_probe_diag = vulkan_probe_diag;
  sup.metal_supported = vulkan_net_supported;
  sup.metal_reason = unsupported_reason;
  sup.webgpu_supported = vulkan_net_supported;
  sup.webgpu_reason = unsupported_reason;
  return resolve_sweep_device_from_list(devices, device_arg,
                                        device_explicit_flag, sup);
}

/// @brief Resolve a sweep device specifier using devices enumerated on @p gpu_ctx.
/// @ingroup tvb_sim
/// @param gpu_ctx GPU execution context used for device enumeration.
/// @param device_arg Device specifier string.
/// @param device_explicit_flag Whether the device was explicitly specified by the caller.
/// @param support Per-backend network support flags and diagnostics.
/// @return Resolved @ref ResolvedSweepDevice descriptor.
/// @throws std::invalid_argument If @p device_arg is malformed or unsupported.
/// @throws std::runtime_error If the requested GPU device is unavailable.
inline ResolvedSweepDevice resolve_sweep_device(
    tvb::gpu::GpuContext &gpu_ctx, const std::string &device_arg,
    bool device_explicit_flag, const SweepBackendSupport &support) {
  return resolve_sweep_device_from_list(available_sweep_devices(gpu_ctx),
                                        device_arg, device_explicit_flag,
                                        support);
}

/// @brief Resolve a sweep device specifier using devices enumerated on the default GPU context.
/// @ingroup tvb_sim
/// @param device_arg Device specifier string.
/// @param device_explicit_flag Whether the device was explicitly specified by the caller.
/// @param support Per-backend network support flags and diagnostics.
/// @return Resolved @ref ResolvedSweepDevice descriptor.
/// @throws std::invalid_argument If @p device_arg is malformed or unsupported.
/// @throws std::runtime_error If the requested GPU device is unavailable.
inline ResolvedSweepDevice resolve_sweep_device(
    const std::string &device_arg, bool device_explicit_flag,
    const SweepBackendSupport &support) {
  return resolve_sweep_device(tvb::gpu::GpuContext::default_context(),
                              device_arg, device_explicit_flag, support);
}

}  // namespace tvb::ir
