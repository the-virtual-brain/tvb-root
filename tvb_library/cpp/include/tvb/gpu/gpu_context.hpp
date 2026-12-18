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
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once

/// @file gpu_context.hpp
/// @brief Explicit GPU execution context owning a @ref tvb::gpu::ShaderArchive and lazy
///        backend device state/caches (Metal, Vulkan, etc.), plus a
///        process-lifetime heap-allocated `default_context()` singleton for
///        safe Cocoa/Vulkan ICD teardown.

#include "shader_archive.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <typeindex>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace tvb::gpu {

/// @addtogroup tvb_gpu
/// @{

/// @brief Explicit GPU execution context owning a ShaderArchive and lazy backend
///        device state/caches (Metal, Vulkan, probe results, etc.).
/// @ingroup tvb_gpu
/// @note Thread-safe via internal mutexes for lazy backend cache initialization.
class GpuContext {
 public:
  /// @brief Construct a GPU context optionally bound to @p archive.
  explicit GpuContext(std::shared_ptr<ShaderArchive> archive = nullptr)
      : archive_(std::move(archive)) {}

  ~GpuContext() = default;

  GpuContext(const GpuContext &) = delete;
  GpuContext &operator=(const GpuContext &) = delete;

  /// Return the process-lifetime heap-allocated default GPU context singleton.
  // Heap-allocated process-lifetime singleton avoids Cocoa/Metal XPC and
  // Vulkan vendor ICD __cxa_atexit destructor ordering hazards at process exit.
  static GpuContext &default_context() {
    static GpuContext *ctx = new GpuContext();
    return *ctx;
  }

  /// Return the attached ShaderArchive, lazily loading the default archive if unset.
  std::shared_ptr<ShaderArchive> shader_archive_ptr() {
    std::lock_guard<std::mutex> lk(archive_mu_);
    if (archive_ == nullptr) {
      archive_ = ShaderArchive::default_archive_shared();
    }
    return archive_;
  }

  /// Return the attached ShaderArchive or nullptr if no default archive is available.
  std::shared_ptr<ShaderArchive> try_shader_archive_ptr() noexcept {
    std::lock_guard<std::mutex> lk(archive_mu_);
    if (archive_ == nullptr) {
      archive_ = ShaderArchive::try_default_archive();
    }
    return archive_;
  }

  /// @brief Return reference to the attached ShaderArchive, lazily loading if unset.
  ShaderArchive &shader_archive() { return *shader_archive_ptr(); }

  /// Replace the ShaderArchive and reset all cached backend device/pipeline state.
  void set_shader_archive(std::shared_ptr<ShaderArchive> archive) {
    std::shared_ptr<ShaderArchive> old_archive;
    std::shared_ptr<void> old_metal;
    std::shared_ptr<void> old_vulkan;
    std::unordered_map<std::string, ExtraCacheEntry> old_extra;
    {
      std::scoped_lock lk(archive_mu_, backend_mu_);
      old_archive = std::move(archive_);
      archive_ = std::move(archive);
      old_metal = std::move(metal_cache_);
      old_vulkan = std::move(vulkan_cache_);
      old_extra = std::move(extra_caches_);
      extra_caches_.clear();
    }
  }

  /// Clear all lazily initialized backend device, probe, and pipeline caches.
  void reset_caches() {
    std::shared_ptr<void> old_metal;
    std::shared_ptr<void> old_vulkan;
    std::unordered_map<std::string, ExtraCacheEntry> old_extra;
    {
      std::lock_guard<std::mutex> lk(backend_mu_);
      old_metal = std::move(metal_cache_);
      old_vulkan = std::move(vulkan_cache_);
      old_extra = std::move(extra_caches_);
      extra_caches_.clear();
    }
  }

  /// Lazily construct or retrieve the Metal backend cache bound to this context.
  template <typename Factory>
  auto get_or_create_metal_cache(Factory &&factory)
      -> std::shared_ptr<typename std::invoke_result_t<Factory>::element_type> {
    using T = typename std::invoke_result_t<Factory>::element_type;
    {
      std::lock_guard<std::mutex> lk(backend_mu_);
      if (metal_cache_ != nullptr) {
        return std::static_pointer_cast<T>(metal_cache_);
      }
    }
    std::shared_ptr<T> created = factory();
    std::shared_ptr<T> winner;
    {
      std::lock_guard<std::mutex> lk(backend_mu_);
      if (metal_cache_ == nullptr) {
        metal_cache_ = created;
      }
      winner = std::static_pointer_cast<T>(metal_cache_);
    }
    return winner;
  }

  /// Lazily construct or retrieve the Vulkan backend cache bound to this context.
  template <typename Factory>
  auto get_or_create_vulkan_cache(Factory &&factory)
      -> std::shared_ptr<typename std::invoke_result_t<Factory>::element_type> {
    using T = typename std::invoke_result_t<Factory>::element_type;
    {
      std::lock_guard<std::mutex> lk(backend_mu_);
      if (vulkan_cache_ != nullptr) {
        return std::static_pointer_cast<T>(vulkan_cache_);
      }
    }
    std::shared_ptr<T> created = factory();
    std::shared_ptr<T> winner;
    {
      std::lock_guard<std::mutex> lk(backend_mu_);
      if (vulkan_cache_ == nullptr) {
        vulkan_cache_ = created;
      }
      winner = std::static_pointer_cast<T>(vulkan_cache_);
    }
    return winner;
  }

  /// Lazily construct or retrieve a typed extra cache entry keyed by `key`.
  /// @throws std::logic_error If `key` is already bound to a different cached type `T`.
  template <typename T, typename Factory>
  std::shared_ptr<T> get_or_create_extra_cache(const std::string &key,
                                               Factory &&factory) {
    const std::type_index req_type(typeid(T));
    {
      std::lock_guard<std::mutex> lk(backend_mu_);
      const auto it = extra_caches_.find(key);
      if (it != extra_caches_.end()) {
        if (it->second.type != req_type) {
          throw std::logic_error(
              "GpuContext::get_or_create_extra_cache: type mismatch for key '" +
              key + "'");
        }
        return std::static_pointer_cast<T>(it->second.ptr);
      }
    }
    using RetT = std::decay_t<std::invoke_result_t<Factory>>;
    std::shared_ptr<T> created;
    if constexpr (std::is_same_v<RetT, std::shared_ptr<T>>) {
      created = factory();
    } else {
      created = std::make_shared<T>(factory());
    }
    std::shared_ptr<T> winner;
    {
      std::lock_guard<std::mutex> lk(backend_mu_);
      const auto it = extra_caches_.find(key);
      if (it != extra_caches_.end()) {
        if (it->second.type != req_type) {
          throw std::logic_error(
              "GpuContext::get_or_create_extra_cache: type mismatch for key '" +
              key + "'");
        }
        winner = std::static_pointer_cast<T>(it->second.ptr);
      } else {
        extra_caches_.emplace(key, ExtraCacheEntry{created, req_type});
        winner = created;
      }
    }
    return winner;
  }

  /// Lazily construct or retrieve arbitrary shared backend state keyed by `key`.
  template <typename Factory>
  auto get_or_create_backend_state(const std::string &key, Factory &&factory)
      -> std::shared_ptr<typename std::invoke_result_t<Factory>::element_type> {
    using T = typename std::invoke_result_t<Factory>::element_type;
    return get_or_create_extra_cache<T>(key, std::forward<Factory>(factory));
  }

 private:
  struct ExtraCacheEntry {
    std::shared_ptr<void> ptr;
    std::type_index type = std::type_index(typeid(void));
  };

  std::mutex archive_mu_;
  std::mutex backend_mu_;
  std::shared_ptr<ShaderArchive> archive_;
  std::shared_ptr<void> metal_cache_;
  std::shared_ptr<void> vulkan_cache_;
  std::unordered_map<std::string, ExtraCacheEntry> extra_caches_;
};

/// @brief Return the TVB GPU IR ABI version number.
/// @ingroup tvb_gpu
/// @return Current IR ABI version constant (`tvb::ir::kIrVersion`).
uint32_t gpu_abi_version() noexcept;

/// @brief Return `true` if core sweep shaders (SPIR-V or Metal MSL) are available.
/// @ingroup tvb_gpu
/// @return `true` when core sweep SPIR-V or Metal MSL kernels are available in the default archive.
bool gpu_has_core_sweep_shaders() noexcept;

/// @brief Return `true` if @p gpu_ctx has a loaded ShaderArchive with core sweep shaders.
/// @ingroup tvb_gpu
/// @param gpu_ctx GPU execution context whose shader archive is inspected.
/// @return `true` when @p gpu_ctx holds a valid archive with core sweep SPIR-V or Metal MSL shaders.
bool gpu_has_core_sweep_shaders(GpuContext &gpu_ctx) noexcept;

/// @}

}  // namespace tvb::gpu
