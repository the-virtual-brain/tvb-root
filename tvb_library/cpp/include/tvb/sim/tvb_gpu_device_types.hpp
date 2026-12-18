// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once

/// @file tvb_gpu_device_types.hpp
/// @brief Lightweight value descriptors shared between GPU sweep device selection
///        and individual GPU backend execution headers (Vulkan, Metal, WebGPU)
///        without creating circular includes.

#include <array>
#include <cstdint>
#include <string>

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

/// @brief Execution device family selected for parameter sweeps.
/// @ingroup tvb_sim
enum class SweepDeviceKind : int32_t {
  CpuOpenMP = 0,  ///< Multi-threaded CPU OpenMP / SIMD execution backend.
  Vulkan = 1,     ///< Vulkan 1.1 SPIR-V compute backend.
  Metal = 2,      ///< Native Apple Metal 2.3 MSL compute backend.
  WebGPU = 3,     ///< Browser WebGPU (Emscripten) WGSL compute backend.
};

/// @brief Hardware capabilities and identifier for an available sweep compute device.
/// @ingroup tvb_sim
struct SweepDeviceInfo {
  std::string id = "cpu-openmp";              ///< Canonical device identifier (e.g., `"cpu-openmp"`, `"vulkan:0"`, `"metal:0"`).
  SweepDeviceKind kind = SweepDeviceKind::CpuOpenMP;  ///< Execution backend family.
  int device_index = -1;                      ///< Backend-local ordinal (`-1` for CPU).
  std::string name = "CPU OpenMP";            ///< Human-readable adapter or CPU name.
  bool is_hardware_gpu = false;               ///< `true` for discrete/integrated hardware GPUs (excludes software rasterizers).
  bool is_software_rasterizer = false;        ///< `true` for CPU-emulated GPU drivers (e.g., SwiftShader, llvmpipe).
  bool supports_fp64 = true;                  ///< `true` if native IEEE-754 binary64 arithmetic is supported.
  uint64_t device_local_bytes = 0u;           ///< Device-local VRAM / working-set budget in bytes.
  uint64_t max_storage_buffer_range = 0u;     ///< Maximum storage buffer binding size in bytes.
  uint64_t max_memory_alloc_size = 0u;        ///< Maximum single device memory allocation in bytes.
  uint32_t max_shared_memory_bytes = 0u;      ///< Maximum workgroup/threadgroup shared memory in bytes.
  std::array<uint32_t, 3> max_workgroup_count{0u, 0u, 0u};  ///< Hardware compute dispatch workgroup limits `(x, y, z)`.
  uint32_t subgroup_size = 0u;                ///< Native subgroup/SIMD lane width.
  uint32_t vk_device_type = 0u;               ///< Raw `VkPhysicalDeviceType` value for Vulkan devices.
  uint32_t vk_api_version = 0u;               ///< Encoded Vulkan API version supported by the physical device.
  int compute_queue_family = -1;              ///< Selected Vulkan compute queue family index (`-1` if N/A).
};

/// @brief Device resolution outcome including `ds64` emulation flags and fallback hints.
/// @ingroup tvb_sim
struct ResolvedSweepDevice {
  SweepDeviceInfo device;                     ///< Selected compute device descriptor.
  bool force_ds64 = false;                    ///< `true` when `:ds64` modifier was explicitly requested.
  bool use_ds64 = false;                      ///< `true` when double-single (`ds64`) GPU arithmetic is active.
  bool device_explicit = false;               ///< `true` when the caller or `TVB_SWEEP_DEVICE` specified a device.
  bool should_warn_gpu_available = false;     ///< `true` when defaulting to CPU despite a supported hardware GPU.
  std::string available_gpu_name;             ///< Name of the best available hardware GPU (for advisory warnings).
  SweepDeviceKind available_gpu_kind = SweepDeviceKind::CpuOpenMP;  ///< Backend kind of @ref available_gpu_name.
};

/// @brief Summary of compiled/runtime GPU backend support and probe diagnostics.
/// @ingroup tvb_sim
struct SweepBackendSupport {
  bool vulkan_supported = true;               ///< `true` if the target network can run on Vulkan.
  std::string vulkan_reason;                  ///< Reason string when @ref vulkan_supported is `false`.
  std::string vulkan_probe_diag;              ///< Runtime Vulkan ICD probe diagnostic message.
  bool metal_supported = true;                ///< `true` if the target network can run on Apple Metal.
  std::string metal_reason;                   ///< Reason string when @ref metal_supported is `false`.
  std::string metal_probe_diag;               ///< Runtime Metal probe diagnostic message.
  bool webgpu_supported = true;               ///< `true` if the target network can run on WebGPU.
  std::string webgpu_reason;                  ///< Reason string when @ref webgpu_supported is `false`.
  std::string webgpu_probe_diag;              ///< Runtime WebGPU probe diagnostic message.
};

/// @}

}  // namespace tvb::ir
