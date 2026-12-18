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
// When using The Virtual Brain for scientific publications, please cite it as
// explained here: https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once

/// @file thread_pool.hpp
/// @brief Unified C++17 persistent thread pool with nested-parallelism recursion
///        guard and cooperative polling/cancellation support. Zero Python / nanobind deps.

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>

#ifndef __EMSCRIPTEN__
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#endif

namespace tvb::core {

/// @addtogroup tvb_core
/// @{

/// @brief Persistent queued worker pool for parallel TVB execution.
/// @ingroup tvb_core
///
/// Automatically guards against nested worker oversubscription and falls back
/// to single-threaded execution under Emscripten.
/// @note Thread-safe for concurrent `parallel_for` / `parallel_workers` submissions.
class ThreadPool {
 public:
  /// @brief Construct a thread pool with @p n_threads workers (`0` selects hardware threads).
  /// @param n_threads Requested worker thread count.
  explicit ThreadPool(int n_threads = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;
  ThreadPool(ThreadPool &&) = delete;
  ThreadPool &operator=(ThreadPool &&) = delete;

  /// @brief Return the process-wide default thread pool singleton.
  static ThreadPool &global_default();
  /// @brief Return `true` if the calling thread is a pool worker (prevents nested fan-out).
  static bool in_worker_thread() noexcept;
  /// @brief Return detected hardware thread count (at least `1`).
  static int hardware_threads() noexcept;

  /// @brief Return the configured worker thread count of this pool.
  int num_threads() const noexcept { return num_threads_; }

  /// @brief Invoke @p fn concurrently across active worker slots.
  /// @details Actual worker invocation count is `std::min(requested_workers, num_threads())`,
  ///          clamped to `1` (`worker_id == 0`) when invoked from inside a pool worker
  ///          (`in_worker_thread()`), when `num_threads() <= 1`, or under Emscripten.
  ///          No-op if @p requested_workers `<= 0` or @p fn is empty.
  /// @param requested_workers Desired upper bound on concurrent worker invocations.
  /// @param fn Worker callback receiving `(worker_id, failed_flag)`.
  /// @param on_poll Optional cooperative polling callback invoked while waiting.
  void parallel_workers(
      int requested_workers,
      const std::function<void(int worker_id,
                               const std::atomic<bool> &failed)> &fn,
      const std::function<void()> &on_poll = nullptr);

  /// @brief Execute @p fn over `[0, n_items)` using up to @p max_workers threads.
  /// @param n_items Total number of work items.
  /// @param max_workers Maximum worker count (`<= 0` uses pool size).
  /// @param fn Per-item callback receiving item index.
  /// @param on_poll Optional cooperative polling callback invoked while waiting.
  void parallel_for(
      int64_t n_items,
      int max_workers,
      const std::function<void(int64_t idx)> &fn,
      const std::function<void()> &on_poll = nullptr);

 private:
#ifndef __EMSCRIPTEN__
  void ensure_workers_started();
  void worker_loop();

  std::once_flag start_once_;
  std::vector<std::thread> workers_;
  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::deque<std::function<void()>> tasks_;
  bool stop_ = false;
#endif
  int num_threads_ = 1;
};

/// @}

}  // namespace tvb::core
