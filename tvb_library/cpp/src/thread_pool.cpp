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

#include "tvb/core/thread_pool.hpp"

#include <algorithm>
#include <chrono>
#include <exception>

namespace tvb::core {

namespace {

thread_local int g_pool_depth = 0;

struct PoolDepthGuard {
  PoolDepthGuard() noexcept { ++g_pool_depth; }
  ~PoolDepthGuard() noexcept { --g_pool_depth; }
  PoolDepthGuard(const PoolDepthGuard &) = delete;
  PoolDepthGuard &operator=(const PoolDepthGuard &) = delete;
};

}  // namespace

int ThreadPool::hardware_threads() noexcept {
#ifdef __EMSCRIPTEN__
  return 1;
#else
  const unsigned hc = std::thread::hardware_concurrency();
  return (hc > 0u) ? static_cast<int>(hc) : 1;
#endif
}

ThreadPool::ThreadPool(int n_threads)
#ifdef __EMSCRIPTEN__
    : num_threads_(1) {
  (void)n_threads;
}
#else
    : num_threads_(n_threads > 0 ? n_threads : hardware_threads()) {
  if (num_threads_ < 1) num_threads_ = 1;
}
#endif

ThreadPool::~ThreadPool() {
#ifndef __EMSCRIPTEN__
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    stop_ = true;
  }
  queue_cv_.notify_all();
  for (std::thread &th : workers_) {
    if (th.joinable()) {
      th.join();
    }
  }
#endif
}

ThreadPool &ThreadPool::global_default() {
  static ThreadPool *const instance = new ThreadPool(0);
  // Intentional leak-on-exit avoids static destruction ordering races with
  // worker threads inside shared libraries / Python atexit teardown:
  // workers are joined deterministically when an owned ThreadPool destructs,
  // while global_default stays alive safely across module unload order.
  return *instance;
}

bool ThreadPool::in_worker_thread() noexcept {
  return g_pool_depth > 0;
}

#ifndef __EMSCRIPTEN__
void ThreadPool::ensure_workers_started() {
  std::call_once(start_once_, [&]() {
    if (num_threads_ <= 1) return;
    workers_.reserve(static_cast<size_t>(num_threads_));
    try {
      for (int i = 0; i < num_threads_; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stop_ = true;
      }
      queue_cv_.notify_all();
      for (std::thread &th : workers_) {
        if (th.joinable()) th.join();
      }
      workers_.clear();
      {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stop_ = false;
      }
      throw;
    }
  });
}

void ThreadPool::worker_loop() {
  for (;;) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lk(queue_mu_);
      queue_cv_.wait(lk, [&]() { return stop_ || !tasks_.empty(); });
      if (stop_ && tasks_.empty()) {
        return;
      }
      task = std::move(tasks_.front());
      tasks_.pop_front();
    }
    if (task) {
      PoolDepthGuard depth_guard;
      task();
    }
  }
}
#endif

void ThreadPool::parallel_workers(
    int requested_workers,
    const std::function<void(int worker_id,
                             const std::atomic<bool> &failed)> &fn,
    const std::function<void()> &on_poll) {
  if (!fn || requested_workers <= 0) return;

#ifdef __EMSCRIPTEN__
  (void)requested_workers;
  PoolDepthGuard depth_guard;
  std::atomic<bool> failed{false};
  if (on_poll) on_poll();
  fn(0, failed);
  return;
#else
  if (in_worker_thread() || requested_workers <= 1 || num_threads_ <= 1) {
    PoolDepthGuard depth_guard;
    std::atomic<bool> failed{false};
    if (on_poll) on_poll();
    fn(0, failed);
    return;
  }

  ensure_workers_started();
  if (on_poll) on_poll();
  const int n_workers = std::min(requested_workers, num_threads_);

  struct BatchState {
    std::atomic<int> remaining{0};
    std::atomic<bool> failed{false};
    std::mutex err_mtx;
    std::exception_ptr first_err = nullptr;
    std::mutex done_mtx;
    std::condition_variable done_cv;
  };

  BatchState state;
  const bool run_inline_slot0 = !static_cast<bool>(on_poll);
  const int first_enqueued = run_inline_slot0 ? 1 : 0;

  std::exception_ptr push_err = nullptr;
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    int pushed = 0;
    try {
      for (int wid = first_enqueued; wid < n_workers; ++wid) {
        tasks_.emplace_back([&, wid]() {
          try {
            fn(wid, state.failed);
          } catch (...) {
            state.failed.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> elk(state.err_mtx);
            if (!state.first_err) state.first_err = std::current_exception();
          }
          {
            std::lock_guard<std::mutex> dlk(state.done_mtx);
            if (state.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
              state.done_cv.notify_one();
            }
          }
        });
        ++pushed;
      }
    } catch (...) {
      state.failed.store(true, std::memory_order_release);
      push_err = std::current_exception();
    }
    state.remaining.store(pushed, std::memory_order_release);
  }
  queue_cv_.notify_all();
  if (push_err) {
    std::unique_lock<std::mutex> lk(state.done_mtx);
    state.done_cv.wait(lk, [&]() {
      return state.remaining.load(std::memory_order_acquire) == 0;
    });
    std::rethrow_exception(push_err);
  }

  std::exception_ptr poll_err = nullptr;
  if (run_inline_slot0) {
    try {
      PoolDepthGuard depth_guard;
      fn(0, state.failed);
    } catch (...) {
      state.failed.store(true, std::memory_order_release);
      std::lock_guard<std::mutex> elk(state.err_mtx);
      if (!state.first_err) state.first_err = std::current_exception();
    }
    std::unique_lock<std::mutex> lk(state.done_mtx);
    state.done_cv.wait(lk, [&]() {
      return state.remaining.load(std::memory_order_acquire) == 0;
    });
  } else {
    std::unique_lock<std::mutex> lk(state.done_mtx);
    while (state.remaining.load(std::memory_order_acquire) > 0) {
      state.done_cv.wait_for(lk, std::chrono::milliseconds(10), [&]() {
        return state.remaining.load(std::memory_order_acquire) == 0;
      });
      if (state.remaining.load(std::memory_order_acquire) == 0) break;
      lk.unlock();
      try {
        on_poll();
      } catch (...) {
        state.failed.store(true, std::memory_order_release);
        poll_err = std::current_exception();
        lk.lock();
        state.done_cv.wait(lk, [&]() {
          return state.remaining.load(std::memory_order_acquire) == 0;
        });
        break;
      }
      lk.lock();
    }
  }

  if (poll_err) std::rethrow_exception(poll_err);
  if (state.first_err) std::rethrow_exception(state.first_err);
#endif
}

void ThreadPool::parallel_for(
    int64_t n_items,
    int max_workers,
    const std::function<void(int64_t idx)> &fn,
    const std::function<void()> &on_poll) {
  if (n_items <= 0 || !fn) return;
  const int eff_cap = (max_workers > 0) ? max_workers : num_threads_;
  const int want = static_cast<int>(
      std::min<int64_t>(std::max(1, eff_cap), n_items));
  if (want <= 1 || in_worker_thread() || num_threads_ <= 1) {
    PoolDepthGuard depth_guard;
    for (int64_t i = 0; i < n_items; ++i) {
      if (on_poll) on_poll();
      fn(i);
    }
    return;
  }

  std::atomic<int64_t> cursor{0};
  parallel_workers(
      want,
      [&](int /*worker_id*/, const std::atomic<bool> &failed) {
        for (;;) {
          if (failed.load(std::memory_order_acquire)) break;
          const int64_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
          if (idx >= n_items) break;
          fn(idx);
        }
      },
      on_poll);
}

}  // namespace tvb::core
