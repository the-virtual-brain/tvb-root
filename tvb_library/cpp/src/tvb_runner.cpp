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

#include "tvb/sim/tvb_runner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "tvb/core/compensated_math.hpp"
#include "tvb/core/tvb_abi.hpp"
#include "tvb/core/tvb_rng.hpp"
#include "tvb/models/tvb_dfuns.hpp"
#include "tvb/models/tvb_equations.hpp"
#include "tvb/models/tvb_isa_dispatch.hpp"
#include "tvb/sim/tvb_coupling.hpp"
#include "sim_projection_helpers.hpp"

namespace tvb::ir {

namespace runner_detail {

template <typename FnInt, typename FnUnmasked>
inline void for_int_ranges(const CompiledSubnet &sn, size_t n,
                           size_t node_modes, FnInt &&fn_int,
                           FnUnmasked &&fn_unmasked) {
  if (sn.all_svars_integrated) {
    fn_int(size_t{0}, n);
    return;
  }
  for (int sv = 0; sv < sn.n_svar; ++sv) {
    const size_t beg = static_cast<size_t>(sv) * node_modes;
    const size_t end = beg + node_modes;
    if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
      fn_int(beg, end);
    } else {
      fn_unmasked(beg, end);
    }
  }
}

template <typename Fn>
inline void dispatch_comp_sd_nz(bool comp_f32, const float *sd, const float *nz,
                                Fn &&fn) {
  auto call = [&](auto c_tag) {
    if (sd && nz) {
      fn(c_tag, std::true_type{}, std::true_type{});
    } else if (sd) {
      fn(c_tag, std::true_type{}, std::false_type{});
    } else if (nz) {
      fn(c_tag, std::false_type{}, std::true_type{});
    } else {
      fn(c_tag, std::false_type{}, std::false_type{});
    }
  };
  if (comp_f32) {
    call(std::true_type{});
  } else {
    call(std::false_type{});
  }
}

template <bool CompF32, bool HasSd, bool HasNz>
inline void euler_commit_range(size_t beg, size_t end, float dt, float *x,
                               float *comp, const float *dx, const float *sd,
                               const float *nz) {
  for (size_t k = beg; k < end; ++k) {
    float delta;
    if constexpr (HasSd && HasNz) {
      delta = dt * (dx[k] + sd[k]) + nz[k];
    } else if constexpr (HasSd) {
      delta = dt * (dx[k] + sd[k]);
    } else if constexpr (HasNz) {
      delta = dt * dx[k] + nz[k];
    } else {
      delta = dt * dx[k];
    }
    if constexpr (CompF32) {
      tvb::math::compensated_add_f32(x[k], comp[k], delta);
    } else {
      x[k] += delta;
    }
  }
}

template <bool CompF32, bool HasSd, bool HasNz>
inline void stage1_predict_range(size_t beg, size_t end, float dt,
                                 const float *x, const float *comp, float *xi,
                                 const float *dx, const float *sd,
                                 const float *nz) {
  for (size_t k = beg; k < end; ++k) {
    float base;
    if constexpr (CompF32) {
      base = tvb::math::compensated_value_f32(x[k], comp[k]);
    } else {
      base = x[k];
    }
    if constexpr (HasSd && HasNz) {
      xi[k] = base + dt * (dx[k] + sd[k]) + nz[k];
    } else if constexpr (HasSd) {
      xi[k] = base + dt * (dx[k] + sd[k]);
    } else if constexpr (HasNz) {
      xi[k] = base + dt * dx[k] + nz[k];
    } else {
      xi[k] = base + dt * dx[k];
    }
  }
}

template <bool CompF32, bool HasSd, bool HasNz>
inline void heun_correct_range(size_t beg, size_t end, float dt, float *x,
                               float *comp, const float *dx, const float *dxi,
                               const float *sd, const float *nz) {
  for (size_t k = beg; k < end; ++k) {
    float delta;
    if constexpr (HasSd && HasNz) {
      delta = dt * 0.5f * (dx[k] + dxi[k]) + nz[k] + dt * sd[k];
    } else if constexpr (HasSd) {
      delta = dt * 0.5f * (dx[k] + dxi[k]) + dt * sd[k];
    } else if constexpr (HasNz) {
      delta = dt * 0.5f * (dx[k] + dxi[k]) + nz[k];
    } else {
      delta = dt * 0.5f * (dx[k] + dxi[k]);
    }
    if constexpr (CompF32) {
      tvb::math::compensated_add_f32(x[k], comp[k], delta);
    } else {
      x[k] += delta;
    }
  }
}

template <bool HasSd, bool HasNz>
inline void identity_assign_range(size_t beg, size_t end, float *dst,
                                  float *comp_to_zero, const float *dx,
                                  const float *sd, const float *nz) {
  for (size_t k = beg; k < end; ++k) {
    if constexpr (HasSd && HasNz) {
      dst[k] = dx[k] + nz[k] + sd[k];
    } else if constexpr (HasSd) {
      dst[k] = dx[k] + sd[k];
    } else if constexpr (HasNz) {
      dst[k] = dx[k] + nz[k];
    } else {
      dst[k] = dx[k];
    }
  }
  if (comp_to_zero != nullptr) {
    std::fill(comp_to_zero + beg, comp_to_zero + end, 0.0f);
  }
}

inline void rk4_predict_stage(const CompiledSubnet &sn, size_t n,
                              size_t node_modes, bool comp_f32, float step_dt,
                              const float *x, const float *comp,
                              const float *k_in, float *xi) {
  for_int_ranges(
      sn, n, node_modes,
      [&](size_t beg, size_t end) {
        if (comp_f32) {
          for (size_t k = beg; k < end; ++k) {
            xi[k] = tvb::math::compensated_value_f32(x[k], comp[k]) +
                    step_dt * k_in[k];
          }
        } else {
          for (size_t k = beg; k < end; ++k) xi[k] = x[k] + step_dt * k_in[k];
        }
      },
      [&](size_t beg, size_t end) { std::copy(x + beg, x + end, xi + beg); });
}

inline void rk4_commit_stage(const CompiledSubnet &sn, size_t n,
                             size_t node_modes, bool comp_f32, float dt,
                             const float *dx, const float *k2, const float *k3,
                             const float *k4, const float *sd, float *x,
                             float *comp) {
  const float dt6 = dt / 6.0f;
  for_int_ranges(
      sn, n, node_modes,
      [&](size_t beg, size_t end) {
        dispatch_comp_sd_nz(comp_f32, sd, nullptr,
                            [&](auto c_tag, auto sd_tag, auto /*nz_tag*/) {
          constexpr bool C = decltype(c_tag)::value;
          constexpr bool S = decltype(sd_tag)::value;
          for (size_t k = beg; k < end; ++k) {
            const float rk =
                dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]);
            float delta;
            if constexpr (S) {
              delta = rk + dt * sd[k];
            } else {
              delta = rk;
            }
            if constexpr (C) {
              tvb::math::compensated_add_f32(x[k], comp[k], delta);
            } else {
              x[k] += delta;
            }
          }
        });
      },
      [](size_t, size_t) {});
}

inline void run_stage1_predictor(const CompiledSubnet &sn, size_t n,
                                 size_t node_modes, bool comp_f32, float dt,
                                 const float *x, const float *comp, float *xi,
                                 const float *dx, const float *sd,
                                 const float *nz) {
  const bool is_id = (sn.integrator == IntegratorKind::Identity ||
                      sn.integrator == IntegratorKind::IdentityStochastic);
  for_int_ranges(
      sn, n, node_modes,
      [&](size_t beg, size_t end) {
        dispatch_comp_sd_nz(comp_f32, sd, nz,
                            [&](auto c_tag, auto sd_tag, auto nz_tag) {
          constexpr bool C = decltype(c_tag)::value;
          constexpr bool S = decltype(sd_tag)::value;
          constexpr bool N = decltype(nz_tag)::value;
          if (is_id) {
            identity_assign_range<S, N>(beg, end, xi, nullptr, dx, sd, nz);
          } else {
            stage1_predict_range<C, S, N>(beg, end, dt, x, comp, xi, dx, sd,
                                          nz);
          }
        });
      },
      [&](size_t beg, size_t end) { std::copy(x + beg, x + end, xi + beg); });
}

inline void run_heun_corrector(const CompiledSubnet &sn, size_t n,
                               size_t node_modes, bool comp_f32, float dt,
                               float *x, float *comp, const float *dx,
                               const float *dxi, const float *sd,
                               const float *nz) {
  for_int_ranges(
      sn, n, node_modes,
      [&](size_t beg, size_t end) {
        dispatch_comp_sd_nz(comp_f32, sd, nz,
                            [&](auto c_tag, auto sd_tag, auto nz_tag) {
          heun_correct_range<decltype(c_tag)::value, decltype(sd_tag)::value,
                             decltype(nz_tag)::value>(beg, end, dt, x, comp, dx,
                                                      dxi, sd, nz);
        });
      },
      [](size_t, size_t) {});
}

inline void run_euler_commit(const CompiledSubnet &sn, size_t n,
                             size_t node_modes, bool comp_f32, float dt,
                             float *x, float *comp, const float *dx,
                             const float *sd, const float *nz) {
  for_int_ranges(
      sn, n, node_modes,
      [&](size_t beg, size_t end) {
        dispatch_comp_sd_nz(comp_f32, sd, nz,
                            [&](auto c_tag, auto sd_tag, auto nz_tag) {
          euler_commit_range<decltype(c_tag)::value, decltype(sd_tag)::value,
                             decltype(nz_tag)::value>(beg, end, dt, x, comp, dx,
                                                      sd, nz);
        });
      },
      [](size_t, size_t) {});
}

inline void zero_identity_comp(const CompiledSubnet &sn, size_t n,
                               size_t node_modes, float *comp) {
  if (comp == nullptr) return;
  for_int_ranges(
      sn, n, node_modes,
      [&](size_t beg, size_t end) { std::fill(comp + beg, comp + end, 0.0f); },
      [](size_t, size_t) {});
}

template <typename T, typename = void>
struct has_steps_to_next_emit_1arg : std::false_type {};
template <typename T>
struct has_steps_to_next_emit_1arg<
    T, std::void_t<decltype(std::declval<const T &>().steps_to_next_emit(
           uint64_t{1}))>> : std::true_type {};

template <typename T, typename = void>
struct has_steps_to_next_emit_2arg : std::false_type {};
template <typename T>
struct has_steps_to_next_emit_2arg<
    T, std::void_t<decltype(std::declval<const T &>().steps_to_next_emit(
           std::declval<const CompiledMonitor &>(), uint64_t{1}))>>
    : std::true_type {};

inline int monitor_steps_to_next_emit(const MonitorEngine &eng,
                                      const CompiledMonitor &cm,
                                      uint64_t next_tick_1based) {
  const uint64_t next_m_tick_1based = monitor_engine_m_step(eng) + 1u;
  const int rem_m_raw = std::visit(
      [&](const auto &m) -> int {
        using T = std::decay_t<decltype(m)>;
        if constexpr (has_steps_to_next_emit_2arg<T>::value) {
          return std::max(1, m.steps_to_next_emit(cm, next_m_tick_1based));
        } else if constexpr (has_steps_to_next_emit_1arg<T>::value) {
          return std::max(1, m.steps_to_next_emit(next_m_tick_1based));
        } else {
          return 1;
        }
      },
      eng);
  const uint64_t K = static_cast<uint64_t>(std::max<uint32_t>(1u, cm.cadence_K));
  const uint64_t m_rem = static_cast<uint64_t>(std::max(1, rem_m_raw));
  const uint64_t to_next_active = (K - 1u) - ((next_tick_1based - 1u) % K);
  const uint64_t max_int = static_cast<uint64_t>(std::numeric_limits<int>::max());
  const uint64_t base_steps = to_next_active + 1u;
  if (base_steps >= max_int || (m_rem - 1u) > (max_int - base_steps) / K) {
    return std::numeric_limits<int>::max();
  }
  const uint64_t master_steps = base_steps + (m_rem - 1u) * K;
  return static_cast<int>(std::max<uint64_t>(1u, master_steps));
}

}  // namespace runner_detail

IrRunner::IrRunner(std::shared_ptr<const CompiledNetwork> net,
                    std::shared_ptr<const MonitorPlan> plan) : net_(std::move(net)) {
    exec_isa_ = tvb::resolve_executor_isa();
    if (!net_) {
      throw std::invalid_argument("IrRunner: network must not be null");
    }
    if (plan) {
      if (!plan->network || plan->network->network_hash != net_->network_hash) {
        throw std::invalid_argument(
            "IrRunner: MonitorPlan does not match CompiledNetwork");
      }
      plan_ = std::move(plan);
    } else {
      plan_ = plan_monitors(net_, {});
    }

    const size_t n_sn = net_->subnets.size();
    states_.resize(n_sn);
    state_comps_.resize(n_sn);
    dx_.resize(n_sn);
    xi_.resize(n_sn);
    dxi_.resize(n_sn);
    rk_k2_.resize(n_sn);
    rk_k3_.resize(n_sn);
    rk_k4_.resize(n_sn);
    stim_dx_.resize(n_sn);
    noise_buf_.resize(n_sn);
    noise_rt_.resize(n_sn);
    coupling_.resize(n_sn);
    hist_rings_.resize(n_sn);
    subnet_steps_.assign(n_sn, 0u);

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t hist_node_modes =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t state_sz = static_cast<size_t>(sn.n_svar) * node_modes;
      const size_t c_sz = static_cast<size_t>(sn.n_cvar) * node_modes;
      const size_t ring_sz =
          sn.hist_cvars.size() * hist_node_modes * static_cast<size_t>(sn.H_cap);

      states_[s].assign(state_sz, 0.0f);
      if (sn.effective_compensated_f32) {
        state_comps_[s].assign(state_sz, 0.0f);
      }
      dx_[s].assign(state_sz, 0.0f);
      xi_[s].assign(state_sz, 0.0f);
      dxi_[s].assign(state_sz, 0.0f);
      if (sn.integrator == IntegratorKind::RK4) {
        rk_k2_[s].assign(state_sz, 0.0f);
        rk_k3_[s].assign(state_sz, 0.0f);
        rk_k4_[s].assign(state_sz, 0.0f);
      }
      stim_dx_[s].assign(state_sz, 0.0f);
      coupling_[s].assign(c_sz, 0.0f);
      hist_rings_[s].assign(ring_sz, 0.0f);

      init_noise_runtime(s);
    }

    init_monitors();
  }

bool IrRunner::has_terminal_error() const {
    BusyGuard guard(busy_);
    return terminal_error_;
  }

uint64_t IrRunner::t_abs() const {
    BusyGuard guard(busy_);
    return t_abs_;
  }

uint64_t IrRunner::stim_step() const {
    BusyGuard guard(busy_);
    return stim_step_;
  }

const std::vector<float> & IrRunner::state(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("state");
    check_subnet_idx(si, "state");
    return states_[static_cast<size_t>(si)];
  }

std::vector<float> IrRunner::copy_state(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_state");
    check_subnet_idx(si, "copy_state");
    return states_[static_cast<size_t>(si)];
  }

const std::vector<float> & IrRunner::coupling(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("coupling");
    check_subnet_idx(si, "coupling");
    return coupling_[static_cast<size_t>(si)];
  }

std::vector<float> IrRunner::copy_coupling(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_coupling");
    check_subnet_idx(si, "copy_coupling");
    return coupling_[static_cast<size_t>(si)];
  }

const std::vector<float> & IrRunner::hist_ring(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("hist_ring");
    check_subnet_idx(si, "hist_ring");
    return hist_rings_[static_cast<size_t>(si)];
  }

std::vector<float> IrRunner::copy_hist_ring(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_hist_ring");
    check_subnet_idx(si, "copy_hist_ring");
    return hist_rings_[static_cast<size_t>(si)];
  }

uint64_t IrRunner::subnet_step(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("subnet_step");
    check_subnet_idx(si, "subnet_step");
    return subnet_steps_[static_cast<size_t>(si)];
  }

tvb::NumPyMT19937State IrRunner::get_mt_state(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("get_mt_state");
    check_subnet_idx(si, "get_mt_state");
    return noise_rt_[static_cast<size_t>(si)].mt.get_state();
  }

void IrRunner::set_mt_state(int si, const tvb::NumPyMT19937State &st) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_mt_state");
    check_subnet_idx(si, "set_mt_state");
    if (!detail::is_valid_mt_state(st)) {
      throw std::invalid_argument(
          "IrRunner::set_mt_state: invalid NumPyMT19937State");
    }
    const size_t s = static_cast<size_t>(si);
    noise_rt_[s].mt.set_state(st);
    noise_rt_[s].dirty = false;
  }

const std::vector<double> & IrRunner::get_ou_eta(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("get_ou_eta");
    check_subnet_idx(si, "get_ou_eta");
    return noise_rt_[static_cast<size_t>(si)].ou_eta;
  }

std::vector<double> IrRunner::copy_ou_eta(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_ou_eta");
    check_subnet_idx(si, "copy_ou_eta");
    return noise_rt_[static_cast<size_t>(si)].ou_eta;
  }

void IrRunner::set_ou_eta(int si, const double *data, size_t len) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_ou_eta");
    check_subnet_idx(si, "set_ou_eta");
    const size_t s = static_cast<size_t>(si);
    auto &eta = noise_rt_[s].ou_eta;
    if (len != eta.size()) {
      throw std::invalid_argument("IrRunner::set_ou_eta: length mismatch");
    }
    if (len > 0u && data == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_ou_eta: data must not be null");
    }
    for (size_t i = 0; i < len; ++i) {
      if (!std::isfinite(data[i])) {
        throw std::invalid_argument(
            "IrRunner::set_ou_eta: entries must be finite");
      }
    }
    if (len > 0u) {
      std::copy(data, data + len, eta.begin());
    }
    noise_rt_[s].dirty = false;
  }

void IrRunner::reset() {
    BusyGuard guard(busy_);
    const size_t n_sn = net_->subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(states_[s].begin(), states_[s].end(), 0.0f);
      if (!state_comps_[s].empty()) {
        std::fill(state_comps_[s].begin(), state_comps_[s].end(), 0.0f);
      }
      std::fill(dx_[s].begin(), dx_[s].end(), 0.0f);
      std::fill(xi_[s].begin(), xi_[s].end(), 0.0f);
      std::fill(dxi_[s].begin(), dxi_[s].end(), 0.0f);
      std::fill(rk_k2_[s].begin(), rk_k2_[s].end(), 0.0f);
      std::fill(rk_k3_[s].begin(), rk_k3_[s].end(), 0.0f);
      std::fill(rk_k4_[s].begin(), rk_k4_[s].end(), 0.0f);
      std::fill(stim_dx_[s].begin(), stim_dx_[s].end(), 0.0f);
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
      if (s < pre_step_coupling_.size()) {
        std::fill(pre_step_coupling_[s].begin(), pre_step_coupling_[s].end(), 0.0f);
      }
      if (s < post_coupling_.size()) {
        std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
      }
      std::fill(hist_rings_[s].begin(), hist_rings_[s].end(), 0.0f);
      subnet_steps_[s] = 0u;
      init_noise_runtime(s);
    }
    t_abs_ = 0u;
    stim_step_ = 0u;
    has_stepped_ = false;
    terminal_error_ = false;
    pending_tail_flush_ = false;
    reset_monitors(0u);
  }

void IrRunner::set_live_state(int si, const float *x, size_t len) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_live_state");
    check_subnet_idx(si, "set_live_state");
    const size_t s = static_cast<size_t>(si);
    if (x == nullptr) {
      throw std::invalid_argument("IrRunner::set_live_state: x must not be null");
    }
    if (len != states_[s].size()) {
      throw std::invalid_argument("IrRunner::set_live_state: state length mismatch");
    }
    std::copy(x, x + len, states_[s].begin());
    if (!state_comps_[s].empty()) {
      std::fill(state_comps_[s].begin(), state_comps_[s].end(), 0.0f);
    }
  }

void IrRunner::set_initial_state(int si, const float *x0, size_t len) {
    BusyGuard guard(busy_);
    if (terminal_error_ || has_stepped_ || t_abs_ != 0u) {
      throw std::logic_error(
          "IrRunner::set_initial_state: requires t_abs == 0 and no terminal error (call reset() first)");
    }
    check_subnet_idx(si, "set_initial_state");
    const size_t s = static_cast<size_t>(si);
    if (x0 == nullptr) {
      throw std::invalid_argument("set_initial_state: x0 must not be null");
    }
    if (len != states_[s].size()) {
      throw std::invalid_argument("set_initial_state: length mismatch");
    }
    std::copy(x0, x0 + len, states_[s].begin());
    if (!state_comps_[s].empty()) {
      std::fill(state_comps_[s].begin(), state_comps_[s].end(), 0.0f);
    }
    prefill_ring_from_state(s);
    std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    if (s < pre_step_coupling_.size()) {
      std::fill(pre_step_coupling_[s].begin(), pre_step_coupling_[s].end(), 0.0f);
    }
    if (s < post_coupling_.size()) {
      std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
    }
    if (noise_rt_[s].dirty) {
      init_noise_runtime(s);
    }
    subnet_steps_[s] = 0u;
    reset_monitors(0u);
  }

void IrRunner::set_initial_history(int si, const float *hist, int t_hist,
                           bool hist_is_cvars_only, const float *current_state,
                           uint64_t abs_step, uint64_t stim_step_init,
                           bool classic_circular,
                           int hist_n_nodes_in,
                           size_t hist_len,
                           size_t current_state_len) {
    BusyGuard guard(busy_);
    if (terminal_error_ || has_stepped_ ||
        (t_abs_ != 0u && t_abs_ != abs_step)) {
      throw std::logic_error(
          "IrRunner::set_initial_history: requires t_abs == 0 and no terminal error (call reset() first)");
    }
    if (abs_step >= std::numeric_limits<uint64_t>::max() - 2u) {
      throw std::invalid_argument(
          "set_initial_history: abs_step near uint64_t::max");
    }
    check_subnet_idx(si, "set_initial_history");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (t_hist < 1) {
      throw std::invalid_argument("set_initial_history: t_hist must be >= 1");
    }
    if (current_state == nullptr) {
      throw std::invalid_argument(
          "set_initial_history: current_state must not be null");
    }
    if (current_state_len != static_cast<size_t>(-1) &&
        current_state_len != states_[s].size()) {
      throw std::invalid_argument(
          "set_initial_history: current_state buffer length mismatch");
    }
    if (!sn.hist_cvars.empty() && hist == nullptr) {
      throw std::invalid_argument("set_initial_history: hist must not be null");
    }
    const int n_nodes_in = (hist_n_nodes_in < 0) ? sn.hist_n_nodes : hist_n_nodes_in;
    const bool valid_nodes_in =
        (n_nodes_in == sn.hist_n_nodes) ||
        (sn.hist_space == SpaceKind::RoiPooled && n_nodes_in == sn.n_nodes);
    if (!valid_nodes_in) {
      throw std::invalid_argument(
          "set_initial_history: hist_n_nodes_in mismatch");
    }
    const size_t n_hc = sn.hist_cvars.size();
    const int n_var_in =
        hist_is_cvars_only ? static_cast<int>(n_hc) : sn.n_svar;
    const size_t in_node_modes =
        static_cast<size_t>(n_nodes_in) * static_cast<size_t>(sn.n_modes);
    const size_t t_stride = static_cast<size_t>(n_var_in) * in_node_modes;
    const size_t expected_hist_len =
        detail::checked_mul(static_cast<size_t>(t_hist), t_stride,
                            "set_initial_history: hist_len");
    if (hist_len != static_cast<size_t>(-1) && hist_len < expected_hist_len) {
      throw std::invalid_argument(
          "set_initial_history: hist buffer shorter than required shape");
    }
    const bool need_pool =
        (sn.hist_space == SpaceKind::RoiPooled &&
         n_nodes_in == sn.n_nodes && sn.n_nodes != sn.hist_n_nodes);

    std::copy(current_state, current_state + states_[s].size(),
              states_[s].begin());
    if (!state_comps_[s].empty()) {
      std::fill(state_comps_[s].begin(), state_comps_[s].end(), 0.0f);
    }
    prefill_ring_from_state(s);

    const uint64_t sub_step = abs_step / static_cast<uint64_t>(sn.K);
    const uint64_t Hm1 = static_cast<uint64_t>(sn.H_cap - 1u);
    if (n_hc > 0u) {
      const size_t hist_node_modes =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const int n_load = std::min<int>(t_hist, static_cast<int>(sn.H_cap));
      float *ring = hist_rings_[s].data();
      if (need_pool) {
        roi_tmp_buf_.resize(hist_node_modes);
      }

      const uint64_t th = static_cast<uint64_t>(t_hist);
      for (int d = 0; d < n_load; ++d) {
        int h_idx = 0;
        if (classic_circular) {
          const uint64_t r_sub = sub_step % th;
          const uint64_t r_d = static_cast<uint64_t>(d) % th;
          const uint64_t mod =
              (r_sub >= r_d) ? (r_sub - r_d) : (th - (r_d - r_sub));
          h_idx = static_cast<int>(mod);
        } else {
          h_idx = t_hist - 1 - d;
        }
        const uint32_t ring_slot = static_cast<uint32_t>(
            (sub_step - 1u - static_cast<uint64_t>(d)) & Hm1);
        const float *t_base = hist + static_cast<size_t>(h_idx) * t_stride;
        for (size_t c = 0; c < n_hc; ++c) {
          const int in_var =
              hist_is_cvars_only ? static_cast<int>(c) : sn.hist_cvars[c];
          const float *src_ptr =
              t_base + static_cast<size_t>(in_var) * in_node_modes;
          const float *write_ptr = src_ptr;
          if (need_pool) {
            pool_plane_to_roi(sn, src_ptr, roi_tmp_buf_.data());
            write_ptr = roi_tmp_buf_.data();
          }
          for (size_t nm = 0; nm < hist_node_modes; ++nm) {
            ring[(c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap) +
                 ring_slot] = write_ptr[nm];
          }
        }
      }
    }

    std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    if (s < pre_step_coupling_.size()) {
      std::fill(pre_step_coupling_[s].begin(), pre_step_coupling_[s].end(), 0.0f);
    }
    if (s < post_coupling_.size()) {
      std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
    }
    if (noise_rt_[s].dirty) {
      init_noise_runtime(s);
    }
    if (t_abs_ == 0u && abs_step > 0u) {
      for (size_t k = 0; k < subnet_steps_.size(); ++k) {
        subnet_steps_[k] =
            abs_step / static_cast<uint64_t>(net_->subnets[k].K);
      }
    }
    t_abs_ = abs_step;
    stim_step_ = stim_step_init;
    subnet_steps_[s] = sub_step;
    reset_monitors(abs_step);
  }

std::vector<float> IrRunner::export_classic_history(int si, int n_time) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_classic_history");
    check_subnet_idx(si, "export_classic_history");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (n_time < 1 || n_time > static_cast<int>(sn.H_cap)) {
      throw std::invalid_argument(
          "export_classic_history: n_time must be in [1, H_cap]");
    }
    const size_t n_hc = sn.hist_cvars.size();
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t t_stride = n_hc * hist_node_modes;
    std::vector<float> out(static_cast<size_t>(n_time) * t_stride, 0.0f);
    if (n_hc == 0u) return out;

    const uint64_t cur_s = subnet_steps_[s];
    const uint64_t Hm1 = static_cast<uint64_t>(sn.H_cap - 1u);
    const float *ring = hist_rings_[s].data();

    for (int d = 0; d < n_time; ++d) {
      int64_t c_slot = (static_cast<int64_t>(cur_s) -
                        static_cast<int64_t>(d)) %
                       static_cast<int64_t>(n_time);
      if (c_slot < 0) c_slot += static_cast<int64_t>(n_time);
      const uint32_t ring_slot = static_cast<uint32_t>(
          (cur_s - 1u - static_cast<uint64_t>(d)) & Hm1);
      float *t_dst = out.data() + static_cast<size_t>(c_slot) * t_stride;
      for (size_t c = 0; c < n_hc; ++c) {
        float *dst_ptr = t_dst + c * hist_node_modes;
        for (size_t nm = 0; nm < hist_node_modes; ++nm) {
          dst_ptr[nm] =
              ring[(c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap) +
                   ring_slot];
        }
      }
    }
    return out;
  }

void IrRunner::set_monitor_classic_stock(int mi, const float *stock, size_t len,
                                 uint64_t m_step) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_classic_stock");
    check_monitor_idx(mi, "set_monitor_classic_stock");
    auto *wm = std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mi)]);
    if (wm == nullptr) {
      throw std::invalid_argument(
          "set_monitor_classic_stock: monitor does not use ClassicZeroInitWindow");
    }
    wm->set_classic_stock(stock, len, m_step);
  }

std::vector<float> IrRunner::export_monitor_classic_stock(int mi) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_classic_stock");
    check_monitor_idx(mi, "export_monitor_classic_stock");
    const auto *wm =
        std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mi)]);
    if (wm == nullptr) {
      return {};
    }
    return wm->export_classic_stock();
  }

void IrRunner::set_monitor_window_state(int mon_idx, const WindowAvgState &st) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_window_state");
    check_monitor_idx(mon_idx, "set_monitor_window_state");
    auto *wm =
        std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mon_idx)]);
    if (wm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_window_state: monitor is not a WindowAvgMon");
    }
    const CompiledMonitor &cm =
        plan_->monitors[static_cast<size_t>(mon_idx)];
    if (cm.sample_mode != SampleMode::WindowAverage) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_window_state: monitor does not use WindowAverage");
    }
    if (st.accum_count < 0 || st.accum_count >= cm.istep) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_window_state: accum_count out of range");
    }
    wm->set_window_state(st);
  }

WindowAvgState IrRunner::export_monitor_window_state(int mon_idx) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_window_state");
    check_monitor_idx(mon_idx, "export_monitor_window_state");
    const auto *wm =
        std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mon_idx)]);
    if (wm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::export_monitor_window_state: monitor is not a WindowAvgMon");
    }
    return wm->export_window_state();
  }

int IrRunner::steps_to_next_emit() const {
    BusyGuard guard(busy_);
    require_not_terminal_error("steps_to_next_emit");
    if (mon_engines_.empty()) {
      return 1;
    }
    const uint64_t next_tick_1based = t_abs_ + 1u;
    int min_steps = std::numeric_limits<int>::max();
    for (size_t mi = 0; mi < mon_engines_.size(); ++mi) {
      const int s = runner_detail::monitor_steps_to_next_emit(
          mon_engines_[mi], plan_->monitors[mi], next_tick_1based);
      if (s < min_steps) {
        min_steps = s;
      }
    }
    return std::max(1, min_steps);
  }

void IrRunner::set_monitor_bold_state(size_t mon_idx, const double *hrf_stock,
                              size_t hrf_len, const double *interim_stock,
                              size_t interim_len, uint64_t m_step,
                              int interim_count) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_bold_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::set_monitor_bold_state: monitor index out of range");
    }
    auto *bm = std::get_if<HrfBoldMon>(&mon_engines_[mon_idx]);
    if (bm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_bold_state: monitor is not Bold/BoldRegionROI");
    }
    bm->set_bold_state(hrf_stock, hrf_len, interim_stock, interim_len, m_step,
                       interim_count);
  }

void IrRunner::set_monitor_bold_state(size_t mon_idx, const float *hrf_stock,
                              size_t hrf_len, const float *interim_stock,
                              size_t interim_len, uint64_t m_step,
                              int interim_count) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_bold_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::set_monitor_bold_state: monitor index out of range");
    }
    auto *bm = std::get_if<HrfBoldMon>(&mon_engines_[mon_idx]);
    if (bm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_bold_state: monitor is not Bold/BoldRegionROI");
    }
    bm->set_bold_state(hrf_stock, hrf_len, interim_stock, interim_len, m_step,
                       interim_count);
  }

BoldMonitorState IrRunner::export_monitor_bold_state(size_t mon_idx) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_bold_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::export_monitor_bold_state: monitor index out of range");
    }
    const auto *bm = std::get_if<HrfBoldMon>(&mon_engines_[mon_idx]);
    if (bm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::export_monitor_bold_state: monitor is not Bold/BoldRegionROI");
    }
    const CompiledMonitor &cm = plan_->monitors[mon_idx];
    BoldMonitorState out;
    out.hrf_stock = bm->export_bold_stock();
    out.interim_stock = bm->export_interim_stock();
    out.m_step = bm->step();
    out.interim_count = bm->interim_count();
    out.hrf_len = static_cast<int>(cm.hrf_kernel.size());
    out.interim_istep = cm.interim_istep;
    out.n_voi = cm.n_voi;
    out.src_n_nodes = cm.src_n_nodes;
    out.n_modes = cm.n_out_modes;
    return out;
  }

void IrRunner::set_monitor_projection_state(
      size_t mon_idx, const double *accum, size_t accum_len, int accum_count,
      uint64_t m_step, const tvb::NumPyMT19937State *mt_state,
      const double *ou_eta, size_t ou_eta_len,
      std::optional<uint64_t> philox_step) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_projection_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::set_monitor_projection_state: monitor index out of range");
    }
    auto *pm = std::get_if<ProjectionMon>(&mon_engines_[mon_idx]);
    if (pm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_projection_state: monitor is not Projection/EEG/MEG/iEEG");
    }
    if (mt_state != nullptr && !detail::is_valid_mt_state(*mt_state)) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_projection_state: invalid NumPyMT19937State");
    }
    pm->set_projection_state(accum, accum_len, accum_count, m_step, mt_state,
                             ou_eta, ou_eta_len);
    if (philox_step.has_value()) {
      pm->philox_step = *philox_step;
    }
  }

ProjectionMonitorState IrRunner::export_monitor_projection_state(size_t mon_idx) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_projection_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::export_monitor_projection_state: monitor index out of range");
    }
    const auto *pm = std::get_if<ProjectionMon>(&mon_engines_[mon_idx]);
    if (pm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::export_monitor_projection_state: monitor is not Projection/EEG/MEG/iEEG");
    }
    const CompiledMonitor &cm = plan_->monitors[mon_idx];
    ProjectionMonitorState out;
    out.accum = pm->export_accum();
    out.accum_count = pm->accum_count;
    out.m_step = pm->m_step;
    out.has_mt = pm->has_obsnoise && (pm->obs_rng_kind == RngKind::NumPyMT19937);
    if (out.has_mt) {
      out.mt_state = pm->get_mt_state();
    }
    out.philox_step = pm->philox_step;
    out.ou_eta = pm->export_ou_eta();
    out.n_voi = cm.n_voi;
    out.n_sensors = cm.n_sensors;
    return out;
  }

int IrRunner::advance(
      int n_steps,
      const std::function<bool(int, int, uint64_t)> &progress_cb) {
    BusyGuard guard(busy_);
    require_not_terminal_error("advance");
    return advance_unlocked(n_steps, progress_cb);
  }

std::vector<DrainOutput> IrRunner::drain() {
    BusyGuard guard(busy_);
    return drain_unlocked();
  }

void IrRunner::finalize_partial_tails() {
    BusyGuard guard(busy_);
    require_not_terminal_error("finalize_partial_tails");
    pending_tail_flush_ = true;
  }

std::vector<DrainOutput> IrRunner::run(int n_steps) {
    BusyGuard guard(busy_);
    require_not_terminal_error("run");
    const int done = advance_unlocked(n_steps, nullptr);
    if (done > 0 && done == n_steps) {
      pending_tail_flush_ = true;
    }
    return drain_unlocked();
  }

IrCheckpoint IrRunner::snapshot() const {
    BusyGuard guard(busy_);
    require_not_terminal_error("snapshot");
    IrCheckpoint ckpt;
    ckpt.format_version = IrCheckpoint::kFormatVersion;
    ckpt.ir_version = net_->ir_version;
    ckpt.network_hash = net_->network_hash;
    ckpt.plan_hash = plan_->plan_hash;
    ckpt.t_abs = t_abs_;
    ckpt.stim_step = stim_step_;
    ckpt.subnet_kernel_fingerprints = net_->subnet_kernel_fingerprints;
    ckpt.states = states_;
    ckpt.hist_rings = hist_rings_;
    ckpt.subnet_steps = subnet_steps_;
    bool has_any_comp = false;
    for (const auto &cv : state_comps_) {
      if (!cv.empty()) {
        has_any_comp = true;
        break;
      }
    }
    if (has_any_comp) {
      ckpt.state_comps = state_comps_;
    }

    const size_t n_sn = net_->subnets.size();
    ckpt.subnet_noises.resize(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      auto &dst = ckpt.subnet_noises[s];
      dst.has_noise_rt = noise_rt_[s].active;
      if (noise_rt_[s].active) {
        dst.mt_state = noise_rt_[s].mt.get_state();
        dst.ou_eta = noise_rt_[s].ou_eta;
      }
    }

    const size_t n_mon = mon_engines_.size();
    ckpt.monitor_blobs.resize(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      ckpt.monitor_blobs[m] = monitor_engine_to_bytes(mon_engines_[m]);
    }
    ckpt.monitor_outputs = mon_outputs_;
    return ckpt;
  }

void IrRunner::restore(const IrCheckpoint &ckpt) {
    BusyGuard guard(busy_);
    if (ckpt.format_version != IrCheckpoint::kFormatVersion) {
      throw std::invalid_argument("IrRunner::restore: unsupported format_version");
    }
    if (ckpt.ir_version != net_->ir_version) {
      throw std::invalid_argument("IrRunner::restore: ir_version mismatch");
    }
    if (ckpt.network_hash != net_->network_hash) {
      throw std::invalid_argument("IrRunner::restore: network_hash mismatch");
    }
    if (ckpt.plan_hash != plan_->plan_hash) {
      throw std::invalid_argument("IrRunner::restore: plan_hash mismatch");
    }
    if (ckpt.t_abs >= std::numeric_limits<uint64_t>::max() - 2u) {
      throw std::invalid_argument(
          "IrRunner::restore: ckpt.t_abs near uint64_t::max");
    }
    if (ckpt.subnet_kernel_fingerprints != net_->subnet_kernel_fingerprints) {
      throw std::invalid_argument(
          "IrRunner::restore: subnet_kernel_fingerprints mismatch");
    }
    const size_t n_sn = net_->subnets.size();
    if (ckpt.states.size() != n_sn || ckpt.hist_rings.size() != n_sn ||
        ckpt.subnet_steps.size() != n_sn ||
        ckpt.subnet_noises.size() != n_sn) {
      throw std::invalid_argument("IrRunner::restore: subnet count mismatch");
    }
    if (!ckpt.state_comps.empty()) {
      if (ckpt.state_comps.size() != n_sn) {
        throw std::invalid_argument(
            "IrRunner::restore: state_comps subnet count mismatch");
      }
      for (size_t s = 0; s < n_sn; ++s) {
        if (!ckpt.state_comps[s].empty() &&
            ckpt.state_comps[s].size() != states_[s].size()) {
          throw std::invalid_argument(
              "IrRunner::restore: state_comps size mismatch");
        }
        for (float v : ckpt.state_comps[s]) {
          if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "IrRunner::restore: state_comps contains non-finite value");
          }
        }
      }
    }
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      const uint64_t expected_sub_step =
          ckpt.t_abs / static_cast<uint64_t>(sn.K);
      if (ckpt.subnet_steps[s] != expected_sub_step) {
        throw std::invalid_argument(
            "IrRunner::restore: subnet_step inconsistent with t_abs and cadence K");
      }
      if (ckpt.states[s].size() != states_[s].size()) {
        throw std::invalid_argument("IrRunner::restore: state size mismatch");
      }
      if (ckpt.hist_rings[s].size() != hist_rings_[s].size()) {
        throw std::invalid_argument("IrRunner::restore: hist_ring size mismatch");
      }
      const auto &snz = ckpt.subnet_noises[s];
      if (snz.has_noise_rt != noise_rt_[s].active) {
        throw std::invalid_argument(
            "IrRunner::restore: subnet noise runtime flag mismatch");
      }
      if (snz.has_noise_rt) {
        if (!detail::is_valid_mt_state(snz.mt_state)) {
          throw std::invalid_argument(
              "IrRunner::restore: invalid subnet NumPyMT19937State");
        }
        if (snz.ou_eta.size() != noise_rt_[s].ou_eta.size()) {
          throw std::invalid_argument(
              "IrRunner::restore: subnet ou_eta size mismatch");
        }
        for (double e : snz.ou_eta) {
          if (!std::isfinite(e)) {
            throw std::invalid_argument(
                "IrRunner::restore: nonfinite subnet ou_eta");
          }
        }
      }
    }

    const size_t n_mon = mon_engines_.size();
    if (ckpt.monitor_blobs.size() != n_mon) {
      throw std::invalid_argument("IrRunner::restore: monitor count mismatch");
    }
    std::vector<MonitorEngine> loaded_mons;
    loaded_mons.reserve(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const auto &blob = ckpt.monitor_blobs[m];
      MonitorEngine eng = monitor_engine_from_bytes(
          cm, blob.empty() ? nullptr : blob.data(), blob.size());
      const uint64_t expected_m_step =
          ckpt.t_abs / static_cast<uint64_t>(cm.cadence_K);
      if (monitor_engine_m_step(eng) != expected_m_step) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor m_step inconsistent with t_abs and cadence K");
      }
      if (const auto *wm = std::get_if<WindowAvgMon>(&eng)) {
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          if (wm->accum_count != 0) {
            throw std::invalid_argument(
                "IrRunner::restore: ClassicZeroInitWindow accum_count must be 0");
          }
        } else if (wm->accum_count < 0 || wm->accum_count >= cm.istep) {
          throw std::invalid_argument(
              "IrRunner::restore: WindowAvgMon accum_count out of range");
        }
      } else if (const auto *pm = std::get_if<ProjectionMon>(&eng)) {
        if (pm->accum_count < 0 || pm->accum_count >= cm.istep) {
          throw std::invalid_argument(
              "IrRunner::restore: ProjectionMon accum_count out of range");
        }
        if (pm->has_obsnoise && pm->obs_rng_kind == RngKind::NumPyMT19937 &&
            !detail::is_valid_mt_state(pm->get_mt_state())) {
          throw std::invalid_argument(
              "IrRunner::restore: invalid ProjectionMon NumPyMT19937State");
        }
      } else if (const auto *bm = std::get_if<BwMon>(&eng)) {
        if (cm.bw_drive_steps > 0 &&
            bm->closed_10ms >
                bm->m_step / static_cast<uint64_t>(cm.bw_drive_steps)) {
          throw std::invalid_argument(
              "IrRunner::restore: BwMon closed_10ms exceeds elapsed drive windows");
        }
      }
      loaded_mons.push_back(std::move(eng));
    }

    if (ckpt.monitor_outputs.size() != n_mon) {
      throw std::invalid_argument(
          "IrRunner::restore: monitor_outputs count mismatch");
    }
    std::vector<DrainOutput> loaded_outputs(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const DrainOutput &src_mo = ckpt.monitor_outputs[m];
      if (src_mo.n_emit < 0 || src_mo.n_voi != cm.n_voi ||
          src_mo.n_space != cm.n_space || src_mo.n_modes != cm.n_out_modes) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor_outputs shape mismatch");
      }
      if (src_mo.times.size() != static_cast<size_t>(src_mo.n_emit)) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor_outputs times length mismatch");
      }
      const size_t sample_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.n_voi),
                              static_cast<size_t>(cm.n_space),
                              "IrRunner::restore: mon_out sample_elems"),
          static_cast<size_t>(cm.n_out_modes),
          "IrRunner::restore: mon_out sample_elems");
      const size_t expected_data = detail::checked_mul(
          static_cast<size_t>(src_mo.n_emit), sample_elems,
          "IrRunner::restore: mon_out data size");
      if (src_mo.data.size() != expected_data) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor_outputs data length mismatch");
      }
      loaded_outputs[m] = src_mo;
    }

    // Stage all allocations before mutating any member (atomic commit).
    auto next_states = ckpt.states;
    std::vector<std::vector<float>> next_state_comps(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      if (!state_comps_[s].empty()) {
        if (!ckpt.state_comps.empty() && !ckpt.state_comps[s].empty()) {
          next_state_comps[s] = ckpt.state_comps[s];
        } else {
          next_state_comps[s].assign(states_[s].size(), 0.0f);
        }
      }
    }
    auto next_hist_rings = ckpt.hist_rings;
    auto next_subnet_steps = ckpt.subnet_steps;
    std::vector<std::vector<double>> next_ou_etas(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        next_ou_etas[s] = ckpt.subnet_noises[s].ou_eta;
      }
    }

    // All validation and allocations passed; commit non-throwingly.
    t_abs_ = ckpt.t_abs;
    stim_step_ = ckpt.stim_step;
    states_ = std::move(next_states);
    state_comps_ = std::move(next_state_comps);
    hist_rings_ = std::move(next_hist_rings);
    subnet_steps_ = std::move(next_subnet_steps);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        noise_rt_[s].mt.set_state(ckpt.subnet_noises[s].mt_state);
        noise_rt_[s].ou_eta = std::move(next_ou_etas[s]);
        noise_rt_[s].dirty = true;
      }
    }
    mon_engines_ = std::move(loaded_mons);
    mon_outputs_ = std::move(loaded_outputs);
    for (auto &cvec : coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : pre_step_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : post_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    terminal_error_ = false;
    has_stepped_ = true;
    pending_tail_flush_ = false;
  }

void IrRunner::restore_neural(const IrCheckpoint &ckpt) {
    BusyGuard guard(busy_);
    if (ckpt.format_version != IrCheckpoint::kFormatVersion) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: unsupported format_version");
    }
    if (ckpt.ir_version != net_->ir_version) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: ir_version mismatch");
    }
    if (ckpt.network_hash != net_->network_hash) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: network_hash mismatch");
    }
    if (ckpt.t_abs >= std::numeric_limits<uint64_t>::max() - 2u) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: ckpt.t_abs near uint64_t::max");
    }
    if (ckpt.subnet_kernel_fingerprints != net_->subnet_kernel_fingerprints) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: subnet_kernel_fingerprints mismatch");
    }
    const size_t n_sn = net_->subnets.size();
    if (ckpt.states.size() != n_sn || ckpt.hist_rings.size() != n_sn ||
        ckpt.subnet_steps.size() != n_sn ||
        ckpt.subnet_noises.size() != n_sn) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: subnet count mismatch");
    }
    if (!ckpt.state_comps.empty()) {
      if (ckpt.state_comps.size() != n_sn) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: state_comps subnet count mismatch");
      }
      for (size_t s = 0; s < n_sn; ++s) {
        if (!ckpt.state_comps[s].empty() &&
            ckpt.state_comps[s].size() != states_[s].size()) {
          throw std::invalid_argument(
              "IrRunner::restore_neural: state_comps size mismatch");
        }
        for (float v : ckpt.state_comps[s]) {
          if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "IrRunner::restore_neural: state_comps contains non-finite value");
          }
        }
      }
    }
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      const uint64_t expected_sub_step =
          ckpt.t_abs / static_cast<uint64_t>(sn.K);
      if (ckpt.subnet_steps[s] != expected_sub_step) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: subnet_step inconsistent with t_abs and cadence K");
      }
      if (ckpt.states[s].size() != states_[s].size()) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: state size mismatch");
      }
      if (ckpt.hist_rings[s].size() != hist_rings_[s].size()) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: hist_ring size mismatch");
      }
      const auto &snz = ckpt.subnet_noises[s];
      if (snz.has_noise_rt != noise_rt_[s].active) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: subnet noise runtime flag mismatch");
      }
      if (snz.has_noise_rt) {
        if (!detail::is_valid_mt_state(snz.mt_state)) {
          throw std::invalid_argument(
              "IrRunner::restore_neural: invalid subnet NumPyMT19937State");
        }
        if (snz.ou_eta.size() != noise_rt_[s].ou_eta.size()) {
          throw std::invalid_argument(
              "IrRunner::restore_neural: subnet ou_eta size mismatch");
        }
        for (double e : snz.ou_eta) {
          if (!std::isfinite(e)) {
            throw std::invalid_argument(
                "IrRunner::restore_neural: nonfinite subnet ou_eta");
          }
        }
      }
    }

    // Stage all allocations before mutating any member (atomic commit).
    auto next_states = ckpt.states;
    std::vector<std::vector<float>> next_state_comps(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      if (!state_comps_[s].empty()) {
        if (!ckpt.state_comps.empty() && !ckpt.state_comps[s].empty()) {
          next_state_comps[s] = ckpt.state_comps[s];
        } else {
          next_state_comps[s].assign(states_[s].size(), 0.0f);
        }
      }
    }
    auto next_hist_rings = ckpt.hist_rings;
    auto next_subnet_steps = ckpt.subnet_steps;
    std::vector<std::vector<double>> next_ou_etas(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        next_ou_etas[s] = ckpt.subnet_noises[s].ou_eta;
      }
    }
    const size_t n_mon = plan_->monitors.size();
    std::vector<MonitorEngine> next_mons(n_mon);
    std::vector<DrainOutput> next_outputs(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const uint64_t init_step =
          ckpt.t_abs / static_cast<uint64_t>(cm.cadence_K);
      reset_monitor_engine(next_mons[m], cm, init_step);
      next_outputs[m] = init_drain_output(cm);
    }

    // All validation and allocations passed; commit non-throwingly.
    t_abs_ = ckpt.t_abs;
    stim_step_ = ckpt.stim_step;
    states_ = std::move(next_states);
    state_comps_ = std::move(next_state_comps);
    hist_rings_ = std::move(next_hist_rings);
    subnet_steps_ = std::move(next_subnet_steps);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        noise_rt_[s].mt.set_state(ckpt.subnet_noises[s].mt_state);
        noise_rt_[s].ou_eta = std::move(next_ou_etas[s]);
        noise_rt_[s].dirty = true;
      }
    }
    mon_engines_ = std::move(next_mons);
    mon_outputs_ = std::move(next_outputs);
    for (auto &cvec : coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : pre_step_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : post_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    terminal_error_ = false;
    has_stepped_ = true;
    pending_tail_flush_ = false;
  }

void IrRunner::require_not_terminal_error(const char *ctx) const {
    if (terminal_error_) {
      throw std::runtime_error(
          std::string("IrRunner::") + ctx +
          ": runner is in a terminal failure state after an aborted step");
    }
  }

int IrRunner::advance_unlocked(
      int n_steps,
      const std::function<bool(int, int, uint64_t)> &progress_cb) {
    if (n_steps < 0) {
      throw std::invalid_argument("IrRunner::advance: n_steps must be >= 0");
    }
    if (n_steps > 0) {
      pending_tail_flush_ = false;
    }
    for (int step = 0; step < n_steps; ++step) {
      try {
        if (net_->coupling_schedule == CouplingStageMode::OncePerStep) {
          step_once_per_step();
        } else {
          step_per_stage();
        }
        step_monitors();
      } catch (...) {
        terminal_error_ = true;
        throw;
      }
      ++t_abs_;
      ++stim_step_;
      has_stepped_ = true;
      if (progress_cb && !progress_cb(step + 1, n_steps, t_abs_)) {
        return step + 1;
      }
    }
    return n_steps;
  }

std::vector<DrainOutput> IrRunner::drain_unlocked() {
    std::vector<DrainOutput> out = std::move(mon_outputs_);
    reset_drain_buffers();
    if (pending_tail_flush_) {
      pending_tail_flush_ = false;
      for (size_t mi = 0; mi < mon_engines_.size(); ++mi) {
        const CompiledMonitor &cm = plan_->monitors[mi];
        if (cm.flush_partial_tail) {
          finalize_monitor_engine(mon_engines_[mi], cm, out[mi]);
        }
      }
    }
    return out;
  }

void IrRunner::check_subnet_idx(int si, const char *ctx) const {
    if (si < 0 || static_cast<size_t>(si) >= net_->subnets.size()) {
      throw std::out_of_range(std::string("IrRunner::") + ctx +
                              ": subnet index out of range");
    }
  }

void IrRunner::check_monitor_idx(int mi, const char *ctx) const {
    if (mi < 0 || static_cast<size_t>(mi) >= mon_engines_.size()) {
      throw std::out_of_range(std::string("IrRunner::") + ctx +
                              ": monitor index out of range");
    }
  }

void IrRunner::init_noise_runtime(size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    SubnetNoiseRuntime &rt = noise_rt_[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t state_sz = static_cast<size_t>(sn.n_svar) * node_modes;

    rt.active = detail::is_stochastic_integrator(sn.integrator) &&
                sn.noise.kind != NoiseKind::None &&
                sn.noise.rng_kind != RngKind::None;
    rt.dirty = false;
    rt.ou_eta.clear();
    rt.E = 0.0;
    rt.sqrt_1_E2 = 0.0;
    rt.dt_sqrt_lambda = 0.0;
    rt.sqrt_dt = 0.0;

    if (!rt.active) {
      noise_buf_[s].clear();
      return;
    }

    noise_buf_[s].assign(state_sz, 0.0f);
    if (sn.noise.rng_kind == RngKind::NumPyMT19937) {
      if (sn.noise.has_mt_state) {
        rt.mt.set_state(sn.noise.mt_state);
      } else {
        rt.mt.seed(static_cast<uint32_t>(sn.noise.seed));
      }
    }

    if (sn.noise.ntau > 0.0) {
      rt.E = std::exp(-sn.dt / sn.noise.ntau);
      rt.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - rt.E * rt.E));
      rt.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
      const size_t int_elems = static_cast<size_t>(sn.n_int_svar) * node_modes;
      rt.ou_eta.resize(int_elems, 0.0);
      if (!sn.noise.init_eta.empty()) {
        rt.ou_eta = sn.noise.init_eta;
      } else if (int_elems > 0u) {
        if (sn.noise.rng_kind == RngKind::NumPyMT19937) {
          rt.mt.fill_normals_f64(rt.ou_eta.data(), int_elems);
        } else if (sn.noise.rng_kind == RngKind::Philox4x32) {
          size_t k = 0u;
          while (k < int_elems) {
            const auto z = tvb::philox4x32_subnet_normals(
                sn.noise.seed, 0u, static_cast<uint32_t>(s), ~uint64_t{0},
                static_cast<uint32_t>(k >> 2));
            for (int q = 0; q < 4 && k < int_elems; ++q, ++k) {
              rt.ou_eta[k] = static_cast<double>(z[static_cast<size_t>(q)]);
            }
          }
        }
      }
    } else {
      rt.sqrt_dt = std::sqrt(sn.dt);
    }
  }

void IrRunner::generate_subnet_noise(size_t s, const float *x_cur,
                             uint64_t subnet_local_step) {
    const CompiledSubnet &sn = net_->subnets[s];
    SubnetNoiseRuntime &rt = noise_rt_[s];
    if (!rt.active) return;

    rt.dirty = true;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    float *out = noise_buf_[s].data();
    const bool coloured = (sn.noise.ntau > 0.0);
    const bool is_mul = (sn.noise.kind == NoiseKind::Multiplicative);
    const bool use_mt = (sn.noise.rng_kind == RngKind::NumPyMT19937);

    std::array<float, 4> philox_quad{};
    size_t elem_idx = 0u;

    for (int sv = 0; sv < sn.n_svar; ++sv) {
      const size_t sv_base = static_cast<size_t>(sv) * node_modes;
      if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) {
        std::fill_n(out + sv_base, node_modes, 0.0f);
        continue;
      }
      for (int node = 0; node < sn.n_nodes; ++node) {
        for (int mode = 0; mode < sn.n_modes; ++mode) {
          const size_t flat_idx =
              sv_base +
              static_cast<size_t>(node) * static_cast<size_t>(sn.n_modes) +
              static_cast<size_t>(mode);
          double z = 0.0;
          if (use_mt) {
            z = rt.mt.next_gauss();
          } else {
            if ((elem_idx & 3u) == 0u) {
              philox_quad = tvb::philox4x32_subnet_normals(
                  sn.noise.seed, 0u, static_cast<uint32_t>(s),
                  subnet_local_step, static_cast<uint32_t>(elem_idx >> 2));
            }
            z = static_cast<double>(philox_quad[elem_idx & 3u]);
          }

          double dw = 0.0;
          if (coloured) {
            const double eta = rt.ou_eta[elem_idx] * rt.E + rt.sqrt_1_E2 * z;
            rt.ou_eta[elem_idx] = eta;
            dw = rt.dt_sqrt_lambda * eta;
          } else {
            dw = rt.sqrt_dt * z;
          }

          double g =
              std::sqrt(2.0 * static_cast<double>(sn.noise.nsig_full[flat_idx]));
          if (is_mul) {
            g *= eval_equation(sn.noise.mul_equation,
                               static_cast<double>(x_cur[flat_idx]));
          }
          out[flat_idx] = static_cast<float>(g * dw);
          ++elem_idx;
        }
      }
    }
  }

void IrRunner::init_monitors() {
    const size_t n_mon = plan_->monitors.size();
    mon_engines_.clear();
    mon_engines_.reserve(n_mon);
    has_pre_step_afferent_mon_ = false;
    has_post_step_afferent_mon_ = false;
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      mon_engines_.push_back(make_monitor_engine(cm));
      if (detail::is_afferent_monitor(cm.kind)) {
        if (cm.post_step) {
          has_post_step_afferent_mon_ = true;
        } else {
          has_pre_step_afferent_mon_ = true;
        }
      }
    }
    const size_t n_sn = net_->subnets.size();
    if (has_pre_step_afferent_mon_) {
      pre_step_coupling_.resize(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        pre_step_coupling_[s].assign(coupling_[s].size(), 0.0f);
      }
    } else {
      pre_step_coupling_.clear();
    }
    if (has_post_step_afferent_mon_) {
      post_coupling_.resize(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        post_coupling_[s].assign(coupling_[s].size(), 0.0f);
      }
    } else {
      post_coupling_.clear();
    }
    reset_drain_buffers();
  }

void IrRunner::reset_monitors(uint64_t abs_step) {
    for (size_t m = 0; m < mon_engines_.size(); ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const uint64_t init_step =
          abs_step / static_cast<uint64_t>(cm.cadence_K);
      reset_monitor_engine(mon_engines_[m], cm, init_step);
    }
    reset_drain_buffers();
  }

void IrRunner::reset_drain_buffers() {
    const size_t n_mon = plan_->monitors.size();
    mon_outputs_.clear();
    mon_outputs_.resize(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      mon_outputs_[m] = init_drain_output(plan_->monitors[m]);
    }
  }

void IrRunner::pool_plane_to_roi(const CompiledSubnet &sn, const float *plane,
                         float *roi_out) const {
    proj_detail::pool_plane_to_roi_f32(sn, plane, roi_out, roi_acc_buf_);
  }

void IrRunner::pool_svar_to_roi(size_t s, const float *x_ptr, int sv,
                        float *roi_out) const {
    proj_detail::pool_svar_to_roi_f32(net_->subnets[s], x_ptr, sv, roi_out,
                                      roi_acc_buf_);
  }

void IrRunner::prefill_ring_from_state(size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *x = states_[s].data();
    float *ring = hist_rings_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes);
    }
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes;
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        float *dst =
            ring + (c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap);
        std::fill_n(dst, sn.H_cap, src[nm]);
      }
    }
  }

void IrRunner::push_state_to_ring(size_t s, uint32_t slot) {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *x = states_[s].data();
    float *ring = hist_rings_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes);
    }
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes;
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        ring[(c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap) + slot] =
            src[nm];
      }
    }
  }

void IrRunner::apply_constraints(size_t s, float *target) {
    const CompiledSubnet &sn = net_->subnets[s];
    float *comp = (target == states_[s].data() && !state_comps_[s].empty())
                      ? state_comps_[s].data()
                      : nullptr;
    if (sn.custom_kernel == nullptr) {
      if (comp != nullptr) {
        const size_t state_sz = states_[s].size();
        clamp_pre_buf_.resize(state_sz);
        std::copy(target, target + state_sz, clamp_pre_buf_.data());
        tvb::clamp_dispatch<1>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
        for (size_t k = 0; k < state_sz; ++k) {
          if (target[k] != clamp_pre_buf_[k]) {
            comp[k] = 0.0f;
          }
        }
      } else {
        tvb::clamp_dispatch<1>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
      }
    }
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar) &&
        sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const float lo = sn.sv_lo[static_cast<size_t>(sv)];
        const float hi = sn.sv_hi[static_cast<size_t>(sv)];
        const bool has_lo = std::isfinite(lo);
        const bool has_hi = std::isfinite(hi);
        if (!has_lo && !has_hi) continue;
        float *base = target + static_cast<size_t>(sv) * node_modes;
        float *comp_base =
            comp ? (comp + static_cast<size_t>(sv) * node_modes) : nullptr;
        for (size_t k = 0; k < node_modes; ++k) {
          const float orig = base[k];
          float v = orig;
          if (has_lo && v < lo) v = lo;
          if (has_hi && v > hi) v = hi;
          base[k] = v;
          if (comp_base &&
              (v != orig || (has_lo && v == lo) || (has_hi && v == hi))) {
            comp_base[k] = 0.0f;
          }
        }
      }
    }
    if (!sn.clamp_idx.empty()) {
      for (size_t ci = 0; ci < sn.clamp_idx.size(); ++ci) {
        const int sv = sn.clamp_idx[ci];
        float *dst = target + static_cast<size_t>(sv) * node_modes;
        const float *src = sn.clamp_val.data() + ci * node_modes;
        std::copy(src, src + node_modes, dst);
        if (comp != nullptr) {
          float *comp_dst = comp + static_cast<size_t>(sv) * node_modes;
          std::fill(comp_dst, comp_dst + node_modes, 0.0f);
        }
      }
    }
  }

void IrRunner::eval_dfun(size_t s, float *dx_out, const float *x_in) const {
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.has_local_coupling) {
      eval_local_coupling_channels(sn, x_in, lc_src_buf_, lc_val_buf_);
    }
    const float *derived =
        sn.derived_data.empty() ? nullptr : sn.derived_data.data();
    const float *lc = sn.has_local_coupling ? lc_val_buf_.data() : nullptr;
    const int n_lc = sn.has_local_coupling ? sn.n_lc_channels : 0;
    const float *c_ptr = coupling_[s].empty() ? nullptr : coupling_[s].data();
    const float *p_ptr = sn.params.empty() ? nullptr : sn.params.data();
    if (sn.has_neural_ode) {
      tvb::eval_neural_ode_dfun_with_isa<1>(
          exec_isa_, &sn.neural_ode.desc, sn.neural_ode.weights.data(),
          sn.n_nodes, sn.n_modes, x_in, c_ptr, p_ptr, lc, dx_out);
      return;
    }
    if (sn.custom_kernel != nullptr && sn.custom_kernel->fn != nullptr) {
      const tvb::tvb_generic_fn_t fn = sn.custom_kernel->fn;
      for (int j = 0; j < sn.n_nodes; ++j) {
        for (int m = 0; m < sn.n_modes; ++m) {
          if (!fn(sn.model_id, dx_out, x_in, j, m, sn.n_nodes, sn.n_modes,
                  c_ptr, p_ptr, sn.n_parm, 1)) {
            throw std::runtime_error(
                "IrRunner::eval_dfun: custom kernel rejected model_id " +
                std::to_string(sn.model_id));
          }
        }
      }
      return;
    }
    if (sn.expr_program != nullptr) {
      sn.expr_program->eval_simd<1>(dx_out, x_in, sn.n_nodes, sn.n_modes, c_ptr,
                                    p_ptr, sn.n_parm, lc, n_lc, 1, sn.n_cvar);
      return;
    }
    const int handled = tvb::eval_dfun_with_isa<1>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_modes, sn.n_parm, sn.n_svar,
        sn.n_cvar, x_in, c_ptr, p_ptr, derived, lc, n_lc, dx_out);
    if (handled == 0) {
      throw std::runtime_error("IrRunner::eval_dfun: unknown model_id " +
                               std::to_string(sn.model_id));
    }
  }

bool IrRunner::eval_stim_amp(const CompiledStim &st, uint64_t idx,
                            float &amp_out) {
    if (st.use_analytic_temporal) {
      const double t_eval = st.stim_t0 + static_cast<double>(idx) * st.stim_dt;
      amp_out = static_cast<float>(eval_equation(st.temporal_eq, t_eval));
      return amp_out != 0.0f;
    }
    if (idx < st.discrete_step_offset) return false;
    const uint64_t rel_idx = idx - st.discrete_step_offset;
    if (rel_idx >= st.discrete_temporal.size()) return false;
    amp_out = st.discrete_temporal[static_cast<size_t>(rel_idx)];
    return amp_out != 0.0f;
  }

void IrRunner::apply_coupling_stimuli(size_t s, uint64_t t_abs_cur,
                              uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.stimuli.empty()) return;
    float *c_dst = coupling_[s].data();
    for (const CompiledStim &st : sn.stimuli) {
      if (st.target != StimTarget::CouplingSlot) continue;
      const uint64_t idx =
          (st.continuous_time ? t_abs_cur : stim_step_cur) + 1u;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      for (int cv : st.target_indices) {
        float *cv_base = c_dst + static_cast<size_t>(cv) *
                                     static_cast<size_t>(sn.n_nodes) *
                                     static_cast<size_t>(sn.n_modes);
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          float *row = cv_base + static_cast<size_t>(j) *
                                     static_cast<size_t>(sn.n_modes);
          for (int m = 0; m < sn.n_modes; ++m) row[m] += add;
        }
      }
    }
  }

bool IrRunner::compute_state_deriv_stimuli(size_t s, uint64_t subnet_abs_step_0based,
                                   uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_->subnets[s];
    bool has_any = false;
    for (const CompiledStim &st : sn.stimuli) {
      if (st.target != StimTarget::StateDerivative) continue;
      const uint64_t idx =
          st.continuous_time ? subnet_abs_step_0based : stim_step_cur;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      if (!has_any) {
        std::fill(stim_dx_[s].begin(), stim_dx_[s].end(), 0.0f);
        has_any = true;
      }
      for (int sv : st.target_indices) {
        float *sv_base = stim_dx_[s].data() +
                         static_cast<size_t>(sv) *
                             static_cast<size_t>(sn.n_nodes) *
                             static_cast<size_t>(sn.n_modes);
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          float *row = sv_base + static_cast<size_t>(j) *
                                     static_cast<size_t>(sn.n_modes);
          for (int m = 0; m < sn.n_modes; ++m) row[m] += add;
        }
      }
    }
    return has_any;
  }

void IrRunner::apply_projection(const CompiledProjection &p, uint64_t t_abs_cur,
                        bool stage2,
                        std::vector<std::vector<float>> *dst_coupling) {
    proj_detail::ScalarProjectionScratch scratch{
        &roi_acc_buf_,
        &src_xi_roi_buf_,
        &tgt_x_roi_buf_,
        &roi_c_buf_,
        &ps_theta_col_buf_,
        &ps_c0_buf_,
        &gthr_buf_,
        &xi_tgt_buf_,
        &cx_buf_,
        &cx_comp_buf_,
        &v_buf_,
        &diag_ps_buf_,
    };
    proj_detail::apply_scalar_projection(
        *net_, p, t_abs_cur, stage2, hist_rings_, xi_, states_,
        dst_coupling != nullptr ? *dst_coupling : coupling_, scratch,
        /*allow_kahan_csr=*/true);
  }

void IrRunner::integrate_subnet_once_per_step(size_t s, uint64_t subnet_local_step) {
    const CompiledSubnet &sn = net_->subnets[s];
    const float dt = sn.dt_f32;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t n = states_[s].size();
    float *x = states_[s].data();
    float *dx = dx_[s].data();
    float *xi = xi_[s].data();
    float *dxi = dxi_[s].data();

    const bool has_sd_stim =
        compute_state_deriv_stimuli(s, subnet_steps_[s], stim_step_);
    const float *sd = has_sd_stim ? stim_dx_[s].data() : nullptr;

    const float *nz = nullptr;
    if (noise_rt_[s].active) {
      generate_subnet_noise(s, x, subnet_local_step);
      nz = noise_buf_[s].data();
    }

    const bool comp_f32 = sn.effective_compensated_f32;
    float *comp = comp_f32 ? state_comps_[s].data() : nullptr;

    switch (sn.integrator) {
      case IntegratorKind::Euler:
      case IntegratorKind::EulerStochastic: {
        eval_dfun(s, dx, x);
        runner_detail::run_euler_commit(sn, n, node_modes, comp_f32, dt, x,
                                        comp, dx, sd, nz);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Heun:
      case IntegratorKind::HeunStochastic: {
        eval_dfun(s, dx, x);
        runner_detail::run_stage1_predictor(sn, n, node_modes, comp_f32, dt, x,
                                            comp, xi, dx, sd, nz);
        apply_constraints(s, xi);
        eval_dfun(s, dxi, xi);
        runner_detail::run_heun_corrector(sn, n, node_modes, comp_f32, dt, x,
                                          comp, dx, dxi, sd, nz);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::RK4: {
        const float dt2 = 0.5f * dt;
        float *k2 = rk_k2_[s].data();
        float *k3 = rk_k3_[s].data();
        float *k4 = rk_k4_[s].data();

        eval_dfun(s, dx, x);
        runner_detail::rk4_predict_stage(sn, n, node_modes, comp_f32, dt2, x,
                                         comp, dx, xi);
        apply_constraints(s, xi);

        eval_dfun(s, k2, xi);
        runner_detail::rk4_predict_stage(sn, n, node_modes, comp_f32, dt2, x,
                                         comp, k2, xi);
        apply_constraints(s, xi);

        eval_dfun(s, k3, xi);
        runner_detail::rk4_predict_stage(sn, n, node_modes, comp_f32, dt, x,
                                         comp, k3, xi);
        apply_constraints(s, xi);

        eval_dfun(s, k4, xi);
        runner_detail::rk4_commit_stage(sn, n, node_modes, comp_f32, dt, dx, k2,
                                        k3, k4, sd, x, comp);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Identity:
      case IntegratorKind::IdentityStochastic: {
        eval_dfun(s, dx, x);
        runner_detail::for_int_ranges(
            sn, n, node_modes,
            [&](size_t beg, size_t end) {
              runner_detail::dispatch_comp_sd_nz(
                  false, sd, nz, [&](auto, auto sd_tag, auto nz_tag) {
                    runner_detail::identity_assign_range<
                        decltype(sd_tag)::value, decltype(nz_tag)::value>(
                        beg, end, x, comp, dx, sd, nz);
                  });
            },
            [](size_t, size_t) {});
        apply_constraints(s, x);
        break;
      }
    }
  }

void IrRunner::step_once_per_step() {
    const size_t n_sn = net_->subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    }
    for (const CompiledProjection &p : net_->projections) {
      apply_projection(p, t_abs_, /*stage2=*/false);
    }
    const uint64_t t1 = t_abs_ + 1u;
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_, stim_step_);
      if (has_pre_step_afferent_mon_) {
        std::copy(coupling_[s].begin(), coupling_[s].end(),
                  pre_step_coupling_[s].begin());
      }
      const CompiledSubnet &sn = net_->subnets[s];
      if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
        const uint64_t subnet_local_step = t1 / static_cast<uint64_t>(sn.K);
        integrate_subnet_once_per_step(s, subnet_local_step);
        ++subnet_steps_[s];
        const uint32_t slot = static_cast<uint32_t>(
            (subnet_steps_[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
        push_state_to_ring(s, slot);
      } else if (net_->profile == ScientificProfile::MosaicLegacy &&
                 sn.K > 1u && noise_rt_[s].active &&
                 sn.noise.rng_kind == RngKind::NumPyMT19937) {
        // Multi-dt Rule 11 (MosaicLegacy): draw and discard normals on off-ticks
        // so NumPyMT19937 advances on every master tick just like v1.
        const size_t n_discard =
            static_cast<size_t>(sn.n_int_svar) *
            static_cast<size_t>(sn.n_nodes) *
            static_cast<size_t>(sn.n_modes);
        noise_rt_[s].dirty = true;
        for (size_t k = 0; k < n_discard; ++k) {
          (void)noise_rt_[s].mt.next_gauss();
        }
      }
    }
  }

void IrRunner::step_per_stage() {
    const size_t n_sn = net_->subnets.size();
    std::vector<uint8_t> has_sd(n_sn, 0u);
    const uint64_t t1 = t_abs_ + 1u;

    // Stage 1: coupling from committed history at t_abs_.
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    }
    for (const CompiledProjection &p : net_->projections) {
      apply_projection(p, t_abs_, /*stage2=*/false);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_, stim_step_);
      if (has_pre_step_afferent_mon_) {
        std::copy(coupling_[s].begin(), coupling_[s].end(),
                  pre_step_coupling_[s].begin());
      }
      const CompiledSubnet &sn = net_->subnets[s];
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t n = states_[s].size();
      const float *x = states_[s].data();
      float *dx = dx_[s].data();
      float *xi = xi_[s].data();

      const bool sd_flag =
          compute_state_deriv_stimuli(s, subnet_steps_[s], stim_step_);
      has_sd[s] = sd_flag ? 1u : 0u;
      const float *sd = sd_flag ? stim_dx_[s].data() : nullptr;

      const float *nz = nullptr;
      if (noise_rt_[s].active) {
        generate_subnet_noise(s, x, t1);  // single-rate: K == 1 -> t1 / K == t1
        nz = noise_buf_[s].data();
      }

      eval_dfun(s, dx, x);
      const bool comp_f32 = sn.effective_compensated_f32;
      const float *comp = comp_f32 ? state_comps_[s].data() : nullptr;
      runner_detail::run_stage1_predictor(sn, n, node_modes, comp_f32,
                                          sn.dt_f32, x, comp, xi, dx, sd, nz);
      apply_constraints(s, xi);
    }

    // Stage 2: coupling from predictors `xi` (for idelay == 0) and shifted
    // history (for idelay > 0).
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    }
    for (const CompiledProjection &p : net_->projections) {
      apply_projection(p, t_abs_, /*stage2=*/true);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_, stim_step_);
      const CompiledSubnet &sn = net_->subnets[s];
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t n = states_[s].size();
      float *x = states_[s].data();
      const float *dx = dx_[s].data();
      const float *xi = xi_[s].data();
      float *dxi = dxi_[s].data();
      const float *sd = has_sd[s] ? stim_dx_[s].data() : nullptr;
      const float *nz = noise_rt_[s].active ? noise_buf_[s].data() : nullptr;
      const bool comp_f32 = sn.effective_compensated_f32;
      float *comp = comp_f32 ? state_comps_[s].data() : nullptr;

      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        eval_dfun(s, dxi, xi);
        runner_detail::run_heun_corrector(sn, n, node_modes, comp_f32,
                                          sn.dt_f32, x, comp, dx, dxi, sd, nz);
        apply_constraints(s, x);
      } else if (comp_f32 &&
                 (sn.integrator == IntegratorKind::Euler ||
                  sn.integrator == IntegratorKind::EulerStochastic)) {
        runner_detail::run_euler_commit(sn, n, node_modes, /*comp_f32=*/true,
                                        sn.dt_f32, x, comp, dx, sd, nz);
        apply_constraints(s, x);
      } else {
        std::copy(xi, xi + n, x);
        if (comp_f32 &&
            (sn.integrator == IntegratorKind::Identity ||
             sn.integrator == IntegratorKind::IdentityStochastic)) {
          runner_detail::zero_identity_comp(sn, n, node_modes, comp);
        }
      }

      ++subnet_steps_[s];
      const uint32_t slot = static_cast<uint32_t>(
          (subnet_steps_[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
      push_state_to_ring(s, slot);
    }
  }

float IrRunner::eval_voi_mode(size_t s, const VoiTerm &vt, int local_node,
                      int mode) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t nm =
        static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
        static_cast<size_t>(mode);
    const float *x = states_[s].data();
    const float va = x[static_cast<size_t>(vt.a) * node_modes + nm];
    if (vt.op == VoiOp::Select) return va;
    const float vb = x[static_cast<size_t>(vt.b) * node_modes + nm];
    return (vt.op == VoiOp::Sum) ? (va + vb) : (va - vb);
  }

float IrRunner::observe_node_value(size_t s, int voi_idx, int local_node,
                           ModeReduction red, int out_mode) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const VoiTerm &vt = sn.voi_specs[static_cast<size_t>(voi_idx)];
    if (red == ModeReduction::Preserve) {
      return eval_voi_mode(s, vt, local_node, out_mode);
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += eval_voi_mode(s, vt, local_node, m);
    }
    return sum;
  }

float IrRunner::observe_cvar_value(size_t s, int cvar_idx, int local_node,
                           ModeReduction red, int out_mode,
                           bool post_step) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *c =
        (post_step ? post_coupling_[s] : pre_step_coupling_[s]).data();
    const size_t base = static_cast<size_t>(cvar_idx) * node_modes +
                        static_cast<size_t>(local_node) *
                            static_cast<size_t>(sn.n_modes);
    if (red == ModeReduction::Preserve) {
      return c[base + static_cast<size_t>(out_mode)];
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += c[base + static_cast<size_t>(m)];
    }
    return sum;
  }

void IrRunner::observe_monitor_sample(const CompiledMonitor &cm,
                              std::vector<float> &sample_out) {
    // AfferentCoupling / AfferentCouplingTemporalAverage:
    //   shape (n_voi, src_n_nodes, n_out_modes) where n_space == src_n_nodes.
    if (detail::is_afferent_monitor(cm.kind)) {
      const size_t sample_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(sample_elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int cvar_idx = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_cvar_value(s, cvar_idx, j, cm.mode_reduction, om,
                                     cm.post_step);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(ge.global_node)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_cvar_value(static_cast<size_t>(ge.subnet_idx),
                                     cvar_idx, ge.local_node, cm.mode_reduction,
                                     om, cm.post_step);
            }
          }
        }
      }
      return;
    }

    // Node-space source observation:
    //   Raw, SubSample, TemporalAverage, Bold, BoldRegionROI,
    //   BalloonWindkessel, Projection, EEG, MEG, iEEG.
    //   Output buffer shape: (n_voi, src_n_nodes, n_out_modes).
    if (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
        cm.kind == MonitorKind::TemporalAverage ||
        detail::is_bold_monitor(cm.kind) ||
        cm.kind == MonitorKind::BalloonWindkessel ||
        detail::is_projection_monitor(cm.kind)) {
      const size_t src_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(src_elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_node_value(s, src_v, j, cm.mode_reduction, om);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(ge.global_node)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                     ge.local_node, cm.mode_reduction, om);
            }
          }
        }
      }
      return;
    }

    const size_t sample_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
        static_cast<size_t>(cm.n_out_modes);
    sample_out.assign(sample_elems, 0.0f);

    if (cm.kind == MonitorKind::GlobalAverage) {
      const double inv_n = 1.0 / static_cast<double>(cm.src_n_nodes);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
        for (int om = 0; om < cm.n_out_modes; ++om) {
          double acc = 0.0;
          if (!cm.use_gather_map) {
            const size_t s = static_cast<size_t>(cm.subnet_idx);
            for (int j = 0; j < cm.src_n_nodes; ++j) {
              acc += static_cast<double>(
                  observe_node_value(s, src_v, j, cm.mode_reduction, om));
            }
          } else {
            for (const GlobalGatherEntry &ge : cm.gather_map) {
              acc += static_cast<double>(
                  observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                     ge.local_node, cm.mode_reduction, om));
            }
          }
          sample_out[static_cast<size_t>(vi) * static_cast<size_t>(cm.n_out_modes) +
                     static_cast<size_t>(om)] = static_cast<float>(acc * inv_n);
        }
      }
      return;
    }

    // SpatialAverage: gather (n_voi, src_n_nodes, n_out_modes) then dot with spatial_mean.
    const size_t node_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
        static_cast<size_t>(cm.n_out_modes);
    node_obs_buf_.assign(node_elems, 0.0f);
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
      if (!cm.use_gather_map) {
        const size_t s = static_cast<size_t>(cm.subnet_idx);
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            node_obs_buf_[(static_cast<size_t>(vi) *
                               static_cast<size_t>(cm.src_n_nodes) +
                           static_cast<size_t>(j)) *
                              static_cast<size_t>(cm.n_out_modes) +
                          static_cast<size_t>(om)] =
                observe_node_value(s, src_v, j, cm.mode_reduction, om);
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            node_obs_buf_[(static_cast<size_t>(vi) *
                               static_cast<size_t>(cm.src_n_nodes) +
                           static_cast<size_t>(ge.global_node)) *
                              static_cast<size_t>(cm.n_out_modes) +
                          static_cast<size_t>(om)] =
                observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                   ge.local_node, cm.mode_reduction, om);
          }
        }
      }
    }

    for (int vi = 0; vi < cm.n_voi; ++vi) {
      for (int area = 0; area < cm.spatial_rows; ++area) {
        const float *w_row = cm.spatial_mean.data() +
                             static_cast<size_t>(area) *
                                 static_cast<size_t>(cm.spatial_cols);
        for (int om = 0; om < cm.n_out_modes; ++om) {
          double acc = 0.0;
          for (int j = 0; j < cm.spatial_cols; ++j) {
            const float w = w_row[static_cast<size_t>(j)];
            if (w == 0.0f) continue;
            const float nv =
                node_obs_buf_[(static_cast<size_t>(vi) *
                                   static_cast<size_t>(cm.src_n_nodes) +
                               static_cast<size_t>(j)) *
                                  static_cast<size_t>(cm.n_out_modes) +
                              static_cast<size_t>(om)];
            acc += static_cast<double>(w) * static_cast<double>(nv);
          }
          sample_out[(static_cast<size_t>(vi) *
                          static_cast<size_t>(cm.n_space) +
                      static_cast<size_t>(area)) *
                         static_cast<size_t>(cm.n_out_modes) +
                     static_cast<size_t>(om)] = static_cast<float>(acc);
        }
      }
    }
  }

void IrRunner::step_monitors() {
    const size_t n_mon = plan_->monitors.size();
    if (n_mon == 0u) return;

    mon_prev_emit_.resize(n_mon);
    mon_prev_times_.resize(n_mon);
    mon_prev_data_.resize(n_mon);
    for (size_t mi = 0; mi < n_mon; ++mi) {
      mon_prev_emit_[mi] = mon_outputs_[mi].n_emit;
      mon_prev_times_[mi] = mon_outputs_[mi].times.size();
      mon_prev_data_[mi] = mon_outputs_[mi].data.size();
    }

    try {
      if (has_post_step_afferent_mon_) {
        for (size_t s = 0; s < post_coupling_.size(); ++s) {
          std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
        }
        for (const CompiledProjection &p : net_->projections) {
          apply_projection(p, t_abs_ + 1u, /*stage2=*/false, &post_coupling_);
        }
      }

      const uint64_t t1 = t_abs_ + 1u;
      for (size_t mi = 0; mi < n_mon; ++mi) {
        const CompiledMonitor &cm = plan_->monitors[mi];
        if (cm.cadence_K > 1u &&
            (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
          continue;
        }

        if (const auto *pm = std::get_if<PointMon>(&mon_engines_[mi])) {
          if (cm.istep > 1 &&
              ((pm->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
            record_monitor_engine(mon_engines_[mi], cm, nullptr,
                                  mon_outputs_[mi]);
            continue;
          }
        }

        observe_monitor_sample(cm, mon_sample_buf_);
        record_monitor_engine(mon_engines_[mi], cm, mon_sample_buf_.data(),
                              mon_outputs_[mi]);
      }
    } catch (...) {
      // Roll back any emissions appended by earlier monitors during this
      // aborted tick so drain() only observes cleanly committed ticks 1..N-1.
      for (size_t mi = 0; mi < n_mon; ++mi) {
        mon_outputs_[mi].n_emit = mon_prev_emit_[mi];
        mon_outputs_[mi].times.resize(mon_prev_times_[mi]);
        mon_outputs_[mi].data.resize(mon_prev_data_[mi]);
      }
      terminal_error_ = true;
      throw;
    }
  }

}  // namespace tvb::ir
