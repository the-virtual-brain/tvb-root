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

/// @file execution_context.hpp
/// @brief Freestanding execution context for TVB C++ engine operations
///        (threading, cooperative cancellation, progress reporting, scratch
///        budget, and preferred GPU device selection). Zero Python / nanobind dependencies.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "errors.hpp"
#include "thread_pool.hpp"

namespace tvb {

/// @addtogroup tvb_core
/// @{

namespace gpu {
class GpuContext;
}  // namespace gpu

/// @brief Severity level for structured diagnostics emitted via ExecutionContext.
enum class DiagnosticLevel : int32_t {
  /// Informational message.
  Info = 0,
  /// Non-fatal warning condition.
  Warning = 1,
  /// Error condition.
  Error = 2,
};

/// @brief Structured diagnostic record delivered to `diagnostic_callback`.
struct DiagnosticEvent {
  /// Severity level of the diagnostic.
  DiagnosticLevel level = DiagnosticLevel::Info;
  /// Short machine-readable diagnostic code.
  std::string code;
  /// Human-readable diagnostic message.
  std::string message;
};

/// @brief Runtime policy and resource handle passed to freestanding TVB engines.
/// @ingroup tvb_core
/// @note Thread-safe to share read-only across concurrent workers (`cancel_flag` is atomic).
struct ExecutionContext {
  /// Requested worker thread count (`0` uses hardware concurrency).
  int n_threads = 0;
  /// Optional external atomic flag polled for cooperative cancellation.
  const std::atomic<bool> *cancel_flag = nullptr;
  /// Optional progress callback invoked with `(completed, total)` work units.
  std::function<void(uint64_t, uint64_t)> progress_callback;
  /// Optional structured diagnostic sink.
  std::function<void(const DiagnosticEvent &)> diagnostic_callback;
  /// Soft scratch memory budget in bytes (default 64 MiB).
  size_t scratch_budget_bytes = 64ull * 1024ull * 1024ull;
  /// Optional preferred GPU backend/device identifier (e.g., `"vulkan"`, `"metal"`).
  std::string preferred_gpu_device;
  /// Optional custom thread pool; falls back to `ThreadPool::global_default()`.
  std::shared_ptr<core::ThreadPool> thread_pool;
  /// Optional non-owning GPU context handle for device-backed operations.
  gpu::GpuContext *gpu_context = nullptr;

  /// @brief Check whether cooperative cancellation has been requested.
  /// @return `true` if `cancel_flag` is non-null and set to `true`.
  bool is_cancelled() const noexcept {
    return cancel_flag != nullptr &&
           cancel_flag->load(std::memory_order_relaxed);
  }

  /// @brief Throw @ref CancelledError if cancellation has been requested.
  /// @param msg Optional exception message.
  /// @throws CancelledError When `is_cancelled()` returns `true`.
  void throw_if_cancelled(const char *msg = "TVB operation cancelled") const {
    if (is_cancelled()) {
      throw CancelledError(msg);
    }
  }

  /// @brief Emit a structured diagnostic event if `diagnostic_callback` is set.
  /// @param lvl Diagnostic severity level.
  /// @param code Machine-readable diagnostic code.
  /// @param msg Human-readable message text.
  void emit_diagnostic(DiagnosticLevel lvl, std::string code,
                       std::string msg) const {
    if (diagnostic_callback) {
      DiagnosticEvent ev;
      ev.level = lvl;
      ev.code = std::move(code);
      ev.message = std::move(msg);
      diagnostic_callback(ev);
    }
  }

  /// @brief Return the effective thread pool (`thread_pool` or global default).
  /// @return Reference to the active @ref core::ThreadPool.
  core::ThreadPool &effective_pool() const {
    return thread_pool ? *thread_pool : core::ThreadPool::global_default();
  }

  /// @brief Execute @p fn across `[0, n_items)` using the effective thread pool.
  /// @tparam Fn Callable taking `int64_t` item index.
  /// @param n_items Total number of work items.
  /// @param fn Per-item functor.
  /// @param on_poll Optional cooperative polling callback (e.g., for cancellation).
  template <typename Fn>
  void parallel_for(int64_t n_items, Fn &&fn,
                    const std::function<void()> &on_poll = nullptr) const {
    effective_pool().parallel_for(n_items, n_threads, std::forward<Fn>(fn),
                                  on_poll);
  }
};

/// @}

}  // namespace tvb
