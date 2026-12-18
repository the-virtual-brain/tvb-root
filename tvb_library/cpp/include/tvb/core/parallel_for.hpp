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
/// @file parallel_for.hpp
/// @brief Pure C++17 work-queue `parallel_for` helper delegating to `tvb::core::ThreadPool`.

#include <cstdint>
#include <utility>

#include "thread_pool.hpp"

namespace tvb::core {

/// @addtogroup tvb_core
/// @{

/// @brief Resolve effective thread count (`n_threads > 0` or hardware threads; `1` under Emscripten).
/// @param n_threads Requested thread count (`<= 0` selects hardware concurrency).
/// @return Positive worker thread count.
inline int resolve_threads(int n_threads) {
  if (n_threads > 0) {
#ifdef __EMSCRIPTEN__
    return 1;
#else
    return n_threads;
#endif
  }
  return ThreadPool::hardware_threads();
}

/// @brief Execute @p fn over `[0, n_items)` using at most @p n_threads workers.
/// @tparam Fn Callable accepting `int64_t` index.
/// @param n_items Number of work items (no-op if `<= 0`).
/// @param n_threads Maximum worker threads (`<= 0` uses hardware concurrency).
/// @param fn Per-index callable.
template <typename Fn>
inline void parallel_for_index(int64_t n_items, int n_threads, Fn &&fn) {
  if (n_items <= 0) return;
  const int eff = resolve_threads(n_threads);
  ThreadPool::global_default().parallel_for(n_items, eff,
                                            std::forward<Fn>(fn));
}

/// @}

}  // namespace tvb::core
