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

#include "tvb/core/thread_pool.hpp"
#include "tvb/sim/tvb_sweep.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "tvb/core/compensated_math.hpp"
#include "tvb/core/tvb_abi.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/core/tvb_rng.hpp"
#include "tvb/models/tvb_dfuns.hpp"
#include "tvb/models/tvb_equations.hpp"
#include "tvb/models/tvb_isa_dispatch.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/sim/tvb_compiled_network.hpp"
#include "tvb/sim/tvb_coupling.hpp"
#include "tvb/sim/tvb_features.hpp"
#include "tvb/sim/tvb_monitor_engines.hpp"
#include "tvb/sim/tvb_monitor_plan.hpp"
#include "tvb/sim/tvb_sweep_types.hpp"

#include "sim_projection_helpers.hpp"
#include "tvb_sweep_internal.hpp"

namespace tvb::ir {

namespace sweep_detail {

tvb::IsaKind resolve_sweep_executor_isa() {
  return tvb::resolve_executor_isa();
}

// ---------------------------------------------------------------------------
// SIMD Integration & Projection Helpers
// ---------------------------------------------------------------------------

template <typename FnInt, typename FnUnmasked>
inline void sweep_for_int_ranges(const CompiledSubnet &sn, size_t n, size_t nmw,
                                 FnInt &&fn_int, FnUnmasked &&fn_unmasked) {
  if (sn.all_svars_integrated) {
    fn_int(size_t{0}, n);
    return;
  }
  for (int sv = 0; sv < sn.n_svar; ++sv) {
    const size_t beg = static_cast<size_t>(sv) * nmw;
    const size_t end = beg + nmw;
    if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
      fn_int(beg, end);
    } else {
      fn_unmasked(beg, end);
    }
  }
}

template <typename Fn>
inline void sweep_dispatch_comp_sd_nz(bool comp_f32, const float *sd,
                                      const float *nz, Fn &&fn) {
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
inline void sweep_euler_commit_range(size_t beg, size_t end, float dt, float *x,
                                     float *comp, const float *dx,
                                     const float *sd, const float *nz) {
  if constexpr (CompF32) {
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
      tvb::math::compensated_add_f32(x[k], comp[k], delta);
    }
  } else if constexpr (HasSd && HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * (dx[k] + sd[k]) + nz[k];
    }
  } else if constexpr (HasSd) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * (dx[k] + sd[k]);
    }
  } else if constexpr (HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * dx[k] + nz[k];
    }
  } else {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * dx[k];
    }
  }
}

template <bool CompF32, bool HasSd, bool HasNz>
inline void sweep_stage1_predict_range(size_t beg, size_t end, float dt,
                                       const float *x, const float *comp,
                                       float *xi, const float *dx,
                                       const float *sd, const float *nz) {
  if constexpr (CompF32) {
    for (size_t k = beg; k < end; ++k) {
      const float xb = tvb::math::compensated_value_f32(x[k], comp[k]);
      if constexpr (HasSd && HasNz) {
        xi[k] = xb + dt * (dx[k] + sd[k]) + nz[k];
      } else if constexpr (HasSd) {
        xi[k] = xb + dt * (dx[k] + sd[k]);
      } else if constexpr (HasNz) {
        xi[k] = xb + dt * dx[k] + nz[k];
      } else {
        xi[k] = xb + dt * dx[k];
      }
    }
  } else if constexpr (HasSd && HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      xi[k] = x[k] + dt * (dx[k] + sd[k]) + nz[k];
    }
  } else if constexpr (HasSd) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      xi[k] = x[k] + dt * (dx[k] + sd[k]);
    }
  } else if constexpr (HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      xi[k] = x[k] + dt * dx[k] + nz[k];
    }
  } else {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      xi[k] = x[k] + dt * dx[k];
    }
  }
}

template <bool CompF32, bool HasSd, bool HasNz>
inline void sweep_heun_correct_range(size_t beg, size_t end, float dt, float *x,
                                     float *comp, const float *dx,
                                     const float *dxi, const float *sd,
                                     const float *nz) {
  if constexpr (CompF32) {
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
      tvb::math::compensated_add_f32(x[k], comp[k], delta);
    }
  } else if constexpr (HasSd && HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k] + dt * sd[k];
    }
  } else if constexpr (HasSd) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * 0.5f * (dx[k] + dxi[k]) + dt * sd[k];
    }
  } else if constexpr (HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k];
    }
  } else {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) {
      x[k] += dt * 0.5f * (dx[k] + dxi[k]);
    }
  }
}

template <bool HasSd, bool HasNz>
inline void sweep_identity_assign_range(size_t beg, size_t end, float *dst,
                                        float *comp_to_zero, const float *dx,
                                        const float *sd, const float *nz) {
  if constexpr (HasSd && HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) dst[k] = dx[k] + nz[k] + sd[k];
  } else if constexpr (HasSd) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) dst[k] = dx[k] + sd[k];
  } else if constexpr (HasNz) {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) dst[k] = dx[k] + nz[k];
  } else {
#pragma omp simd
    for (size_t k = beg; k < end; ++k) dst[k] = dx[k];
  }
  if (comp_to_zero != nullptr) {
    std::fill(comp_to_zero + beg, comp_to_zero + end, 0.0f);
  }
}

inline void sweep_rk4_predict_stage(const CompiledSubnet &sn, size_t n,
                                    size_t nmw, bool comp_f32, float step_dt,
                                    const float *x, const float *comp,
                                    const float *k_in, float *xi) {
  sweep_for_int_ranges(
      sn, n, nmw,
      [&](size_t beg, size_t end) {
        if (comp_f32) {
          for (size_t k = beg; k < end; ++k) {
            xi[k] = tvb::math::compensated_value_f32(x[k], comp[k]) +
                    step_dt * k_in[k];
          }
        } else {
#pragma omp simd
          for (size_t k = beg; k < end; ++k) xi[k] = x[k] + step_dt * k_in[k];
        }
      },
      [&](size_t beg, size_t end) { std::copy(x + beg, x + end, xi + beg); });
}

inline void sweep_rk4_commit_stage(const CompiledSubnet &sn, size_t n,
                                   size_t nmw, bool comp_f32, float dt,
                                   const float *dx, const float *k2,
                                   const float *k3, const float *k4,
                                   const float *sd, float *x, float *comp) {
  const float dt6 = dt / 6.0f;
  sweep_for_int_ranges(
      sn, n, nmw,
      [&](size_t beg, size_t end) {
        sweep_dispatch_comp_sd_nz(comp_f32, sd, nullptr,
                                  [&](auto c_tag, auto sd_tag, auto) {
          constexpr bool C = decltype(c_tag)::value;
          constexpr bool S = decltype(sd_tag)::value;
          if constexpr (C) {
            for (size_t k = beg; k < end; ++k) {
              const float rk =
                  dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]);
              float delta;
              if constexpr (S) {
                delta = rk + dt * sd[k];
              } else {
                delta = rk;
              }
              tvb::math::compensated_add_f32(x[k], comp[k], delta);
            }
          } else if constexpr (S) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              x[k] +=
                  dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]) +
                  dt * sd[k];
            }
          } else {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              x[k] += dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]);
            }
          }
        });
      },
      [](size_t, size_t) {});
}

inline void sweep_run_stage1_predictor(const CompiledSubnet &sn, size_t n,
                                       size_t nmw, bool comp_f32, float dt,
                                       const float *x, const float *comp,
                                       float *xi, const float *dx,
                                       const float *sd, const float *nz) {
  const bool is_id = (sn.integrator == IntegratorKind::Identity ||
                      sn.integrator == IntegratorKind::IdentityStochastic);
  sweep_for_int_ranges(
      sn, n, nmw,
      [&](size_t beg, size_t end) {
        sweep_dispatch_comp_sd_nz(comp_f32, sd, nz,
                                  [&](auto c_tag, auto sd_tag, auto nz_tag) {
          constexpr bool C = decltype(c_tag)::value;
          constexpr bool S = decltype(sd_tag)::value;
          constexpr bool N = decltype(nz_tag)::value;
          if (is_id) {
            sweep_identity_assign_range<S, N>(beg, end, xi, nullptr, dx, sd,
                                              nz);
          } else {
            sweep_stage1_predict_range<C, S, N>(beg, end, dt, x, comp, xi, dx,
                                                sd, nz);
          }
        });
      },
      [&](size_t beg, size_t end) { std::copy(x + beg, x + end, xi + beg); });
}

inline void sweep_run_heun_corrector(const CompiledSubnet &sn, size_t n,
                                     size_t nmw, bool comp_f32, float dt,
                                     float *x, float *comp, const float *dx,
                                     const float *dxi, const float *sd,
                                     const float *nz) {
  sweep_for_int_ranges(
      sn, n, nmw,
      [&](size_t beg, size_t end) {
        sweep_dispatch_comp_sd_nz(comp_f32, sd, nz,
                                  [&](auto c_tag, auto sd_tag, auto nz_tag) {
          sweep_heun_correct_range<decltype(c_tag)::value,
                                   decltype(sd_tag)::value,
                                   decltype(nz_tag)::value>(
              beg, end, dt, x, comp, dx, dxi, sd, nz);
        });
      },
      [](size_t, size_t) {});
}

inline void sweep_run_euler_commit(const CompiledSubnet &sn, size_t n,
                                   size_t nmw, bool comp_f32, float dt,
                                   float *x, float *comp, const float *dx,
                                   const float *sd, const float *nz) {
  sweep_for_int_ranges(
      sn, n, nmw,
      [&](size_t beg, size_t end) {
        sweep_dispatch_comp_sd_nz(comp_f32, sd, nz,
                                  [&](auto c_tag, auto sd_tag, auto nz_tag) {
          sweep_euler_commit_range<decltype(c_tag)::value,
                                   decltype(sd_tag)::value,
                                   decltype(nz_tag)::value>(
              beg, end, dt, x, comp, dx, sd, nz);
        });
      },
      [](size_t, size_t) {});
}

inline void sweep_zero_identity_comp(const CompiledSubnet &sn, size_t n,
                                     size_t nmw, float *comp) {
  if (comp == nullptr) return;
  sweep_for_int_ranges(
      sn, n, nmw,
      [&](size_t beg, size_t end) { std::fill(comp + beg, comp + end, 0.0f); },
      [](size_t, size_t) {});
}

template <int W>
inline void scatter_roi_rows_add_w(int nn_tgt, int nmt,
                                   const std::vector<int> &region_mapping,
                                   const float *roi_c, float *out) {
  const size_t nmtw = static_cast<size_t>(nmt) * static_cast<size_t>(W);
  for (int v = 0; v < nn_tgt; ++v) {
    const int r = region_mapping[static_cast<size_t>(v)];
    const float *src_r = roi_c + static_cast<size_t>(r) * nmtw;
    float *dst_v = out + static_cast<size_t>(v) * nmtw;
#pragma omp simd
    for (size_t k = 0; k < nmtw; ++k) dst_v[k] += src_r[k];
  }
}

template <int W>
inline void copy_lane_values_padded(const float *src_values, size_t base_row,
                                    int active_lanes, float *dst) {
  for (int l = 0; l < active_lanes; ++l) {
    dst[l] = src_values[base_row + static_cast<size_t>(l)];
  }
  for (int l = active_lanes; l < W; ++l) {
    dst[l] = dst[0];
  }
}

// ---------------------------------------------------------------------------
// SweepWorkerState<W>: SIMD W-lane parameter sweep worker state
// ---------------------------------------------------------------------------

template <int W>
class SweepWorkerState {
  static_assert(W == 1 || W == 4 || W == 8 || W == 16,
                "SweepWorkerState<W> requires W in {1, 4, 8, 16}");

 public:
  SweepWorkerState(const CompiledNetwork &net, const MonitorPlan &plan,
                   const SweepConfig &cfg, const SweepPrecomputed &pre,
                   tvb::IsaKind exec_isa)
      : net_(net), plan_(plan), cfg_(cfg), pre_(pre), exec_isa_(exec_isa) {
    const size_t n_sn = net_.subnets.size();
    subnets_.resize(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      SubnetWork &sw = subnets_[s];
      const size_t node_modes = detail::checked_mul(
          static_cast<size_t>(sn.n_nodes), static_cast<size_t>(sn.n_modes),
          "SweepWorkerState: node_modes");
      const size_t hist_node_modes = detail::checked_mul(
          static_cast<size_t>(sn.hist_n_nodes), static_cast<size_t>(sn.n_modes),
          "SweepWorkerState: hist_node_modes");
      const size_t state_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                              "SweepWorkerState: state"),
          static_cast<size_t>(W), "SweepWorkerState: state_w");
      const size_t c_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_cvar), node_modes,
                              "SweepWorkerState: c"),
          static_cast<size_t>(W), "SweepWorkerState: c_w");
      const size_t p_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_nodes),
                              static_cast<size_t>(sn.n_parm),
                              "SweepWorkerState: p"),
          static_cast<size_t>(W), "SweepWorkerState: p_w");
      const uint32_t h_cap =
          pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
      const size_t ring_w = detail::checked_mul(
          detail::checked_mul(
              detail::checked_mul(sn.hist_cvars.size(), hist_node_modes,
                                  "SweepWorkerState: ring cvars"),
              static_cast<size_t>(h_cap), "SweepWorkerState: ring H_cap"),
          static_cast<size_t>(W), "SweepWorkerState: ring_w");

      sw.x.assign(state_w, 0.0f);
      if (sn.effective_compensated_f32) {
        sw.x_comp.assign(state_w, 0.0f);
      }
      sw.dx.assign(state_w, 0.0f);
      sw.xi.assign(state_w, 0.0f);
      sw.dxi.assign(state_w, 0.0f);
      if (sn.integrator == IntegratorKind::RK4) {
        sw.rk_k2.assign(state_w, 0.0f);
        sw.rk_k3.assign(state_w, 0.0f);
        sw.rk_k4.assign(state_w, 0.0f);
      }
      sw.stim_dx.assign(state_w, 0.0f);
      sw.c.assign(c_w, 0.0f);
      if (pre_.net_can_2step_csr) {
        sw.c2.assign(c_w, 0.0f);
      }
      if (pre_.has_pre_step_afferent_mon) {
        sw.pre_step_c.assign(c_w, 0.0f);
      }
      if (pre_.has_post_step_afferent_mon) {
        sw.post_c.assign(c_w, 0.0f);
      }
      sw.p.assign(p_w, 0.0f);
      // Pre-broadcast base subnet params once; overrides patch in setup_group.
      for (int n = 0; n < sn.n_nodes; ++n) {
        for (int k = 0; k < sn.n_parm; ++k) {
          const float val =
              sn.params[static_cast<size_t>(n) * static_cast<size_t>(sn.n_parm) +
                        static_cast<size_t>(k)];
          float *dst = sw.p.data() +
                       (static_cast<size_t>(n) * static_cast<size_t>(sn.n_parm) +
                        static_cast<size_t>(k)) *
                           static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = val;
        }
      }

      if (pre_.subnet_has_derived[s] != 0u) {
        const size_t dsz = static_cast<size_t>(pre_.subnet_derived_size[s]);
        const size_t derived_w = detail::checked_mul(
            dsz, static_cast<size_t>(W), "SweepWorkerState: derived_w");
        sw.derived.assign(derived_w, 0.0f);
        if (!sn.derived_data.empty()) {
          for (size_t k = 0; k < sn.derived_data.size(); ++k) {
            const float dv = sn.derived_data[k];
            for (int l = 0; l < W; ++l) {
              sw.derived[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                  dv;
            }
          }
        }
      }

      sw.ring.assign(ring_w, 0.0f);
      sw.stim_scale.assign(
          detail::checked_mul(sn.stimuli.size(), static_cast<size_t>(W),
                              "SweepWorkerState: stim_scale"),
          1.0f);

      if (sn.has_local_coupling) {
        const size_t n_lc = std::max(
            sn.lc_sources.size(),
            static_cast<size_t>(std::max(0, sn.n_lc_channels)));
        const size_t nmw = detail::checked_mul(
            node_modes, static_cast<size_t>(W), "SweepWorkerState: lc nmw");
        sw.lc_src_buf.assign(nmw, 0.0f);
        sw.lc_val_buf.assign(
            detail::checked_mul(n_lc, nmw, "SweepWorkerState: lc_val_buf"),
            0.0f);
      }

      sw.noise_active = (pre_.subnet_noise_active[s] != 0u);
      sw.has_nsig_ov = (pre_.subnet_has_nsig_ov[s] != 0u);
      sw.eff_rng_kind = pre_.subnet_eff_rng_kind[s];
      sw.noise_scale.fill(1.0f);
      if (sw.noise_active) {
        sw.noise_buf.assign(state_w, 0.0f);
        const size_t state_sz =
            static_cast<size_t>(sn.n_svar) * node_modes;
        if (sw.has_nsig_ov) {
          sw.g_base_w.assign(state_w, 0.0);
        } else {
          sw.noise_g_base.resize(state_sz);
          for (size_t fi = 0; fi < state_sz; ++fi) {
            const float ns =
                (fi < sn.noise.nsig_full.size()) ? sn.noise.nsig_full[fi] : 0.0f;
            sw.noise_g_base[fi] = std::sqrt(2.0 * static_cast<double>(ns));
          }
        }
        if (sn.noise.ntau > 0.0) {
          sw.E = std::exp(-sn.dt / sn.noise.ntau);
          sw.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - sw.E * sw.E));
          sw.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
          const size_t int_elems = detail::checked_mul(
              static_cast<size_t>(sn.n_int_svar), node_modes,
              "SweepWorkerState: int_elems");
          sw.ou_eta.assign(
              detail::checked_mul(int_elems, static_cast<size_t>(W),
                                  "SweepWorkerState: ou_eta"),
              0.0);
        } else {
          sw.sqrt_dt = std::sqrt(sn.dt);
          if (!sw.has_nsig_ov) {
            sw.noise_g_white_f32.resize(state_sz);
            for (size_t fi = 0; fi < state_sz; ++fi) {
              sw.noise_g_white_f32[fi] =
                  static_cast<float>(sw.noise_g_base[fi] * sw.sqrt_dt);
            }
          }
        }
      }
    }

    const size_t n_proj = net_.projections.size();
    projs_.resize(n_proj);
    for (size_t pi = 0; pi < n_proj; ++pi) {
      const CompiledProjection &p = net_.projections[pi];
      ProjWork &pw = projs_[pi];
      const size_t n_cfp = std::max<size_t>(8u, p.coupling_params.size());
      pw.cfp.assign(detail::checked_mul(n_cfp, static_cast<size_t>(W),
                                        "SweepWorkerState: cfp"),
                    0.0f);
      for (size_t k = 0; k < p.coupling_params.size(); ++k) {
        const float v = p.coupling_params[k];
        for (int l = 0; l < W; ++l) {
          pw.cfp[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = v;
        }
      }
      pw.scale.fill(p.scale);
      pw.cv_w.fill(p.cv);
      pw.has_cv_override =
          (pi < pre_.proj_cv_ovs.size() && !pre_.proj_cv_ovs[pi].empty());
      if (pw.has_cv_override) {
        const size_t n_edges = p.weights.size();
        pw.idelays_w.assign(detail::checked_mul(n_edges, static_cast<size_t>(W),
                                                "SweepWorkerState: idelays_w"),
                            0u);
      }
    }

    const size_t n_mon = plan_.monitors.size();
    mon_engines_.resize(n_mon);
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const bool force_obs_rng = !pre_.mon_obsnoise_scale_ovs[mi].empty();
      for (int l = 0; l < W; ++l) {
        MonitorEngine &eng = mon_engines_[mi][static_cast<size_t>(l)];
        eng = make_monitor_engine(cm, force_obs_rng);
        if (auto *bw = std::get_if<BwMon>(&eng)) {
          bw->poison_on_error = true;
        }
      }
    }
    emit_cursors_.assign(n_mon, 0);

    // Feature buffers: strictly request-driven, per requested feature monitor!
    if (!pre_.unique_feature_names.empty()) {
      const size_t n_fslots = pre_.feature_monitor_indices.size();
      const size_t n_win = static_cast<size_t>(pre_.n_windows);
      const bool has_sr = (cfg_.feature_params.spatial_reduction !=
                           tvb::SpatialReduction::None);
      if (!pre_.needs_tier2) {
        // Tier-1 online path: ZERO time-series storage!
        online_accums_.resize(n_fslots);
        peak_accums_.resize(n_fslots);
        cov_accums_.resize(n_fslots);
        online_obs_rows_.resize(n_fslots);
        spatial_obs_rows_.resize(n_fslots);
        for (size_t slot = 0; slot < n_fslots; ++slot) {
          const int fmi = pre_.feature_monitor_indices[slot];
          const CompiledMonitor &fm =
              plan_.monitors[static_cast<size_t>(fmi)];
          const size_t n_series_raw = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                  static_cast<size_t>(fm.n_space),
                                  "SweepWorkerState: feat n_series_raw"),
              static_cast<size_t>(fm.n_out_modes),
              "SweepWorkerState: feat n_series_raw");
          online_obs_rows_[slot].assign(
              detail::checked_mul(n_series_raw, static_cast<size_t>(W),
                                  "SweepWorkerState: online_obs_row"),
              0.0f);
          if (has_sr) {
            const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
            const size_t n_series_eff = detail::checked_mul(
                detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                    static_cast<size_t>(n_sp_eff),
                                    "SweepWorkerState: feat n_series_eff"),
                static_cast<size_t>(fm.n_out_modes),
                "SweepWorkerState: feat n_series_eff");
            spatial_obs_rows_[slot].assign(
                detail::checked_mul(n_series_eff, static_cast<size_t>(W),
                                    "SweepWorkerState: spatial_obs_row"),
                0.0f);
          }
          if (pre_.has_t1_stats) online_accums_[slot].resize(n_win);
          if (pre_.has_peaks) peak_accums_[slot].resize(n_win);
          if (pre_.has_fc) cov_accums_[slot].resize(n_win);
        }
      } else if (!cfg_.retain_traces) {
        // Tier-2 without trace retention: reusable per-worker (W * n_series_eff, n_emit)
        // buffer per feature monitor (validated against worker_scratch_budget_bytes).
        worker_ts_bufs_.resize(n_fslots);
        size_t max_eff_elems = 0u;
        for (size_t slot = 0; slot < n_fslots; ++slot) {
          const int fmi = pre_.feature_monitor_indices[slot];
          const CompiledMonitor &fm =
              plan_.monitors[static_cast<size_t>(fmi)];
          const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
          const size_t n_series_eff = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                  static_cast<size_t>(n_sp_eff),
                                  "SweepWorkerState: feat n_series_eff"),
              static_cast<size_t>(fm.n_out_modes),
              "SweepWorkerState: feat n_series_eff");
          if (n_series_eff > max_eff_elems) max_eff_elems = n_series_eff;
          const size_t w_len = static_cast<size_t>(pre_.feat_mon_w_len[slot]);
          const size_t elems = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(W), n_series_eff,
                                  "SweepWorkerState: worker_ts_buf"),
              w_len, "SweepWorkerState: worker_ts_buf");
          worker_ts_bufs_[slot].assign(elems, 0.0f);
        }
        if (has_sr && max_eff_elems > 0u) {
          lane_reduced_buf_.assign(max_eff_elems, 0.0f);
        }
      } else {
        // Tier-2 with trace retention: single-row transpose scratch (n_series, w_len).
        row_ts_bufs_.resize(n_fslots);
        for (size_t slot = 0; slot < n_fslots; ++slot) {
          const int fmi = pre_.feature_monitor_indices[slot];
          const CompiledMonitor &fm =
              plan_.monitors[static_cast<size_t>(fmi)];
          const size_t n_series = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                  static_cast<size_t>(fm.n_space),
                                  "SweepWorkerState: feat n_series"),
              static_cast<size_t>(fm.n_out_modes),
              "SweepWorkerState: feat n_series");
          const size_t w_len = static_cast<size_t>(pre_.feat_mon_w_len[slot]);
          row_ts_bufs_[slot].assign(
              detail::checked_mul(n_series, w_len,
                                  "SweepWorkerState: row_ts_buf"),
              0.0f);
        }
      }
    }
  }

  void check_lane_states_finite(int active_lanes) {
    const size_t n_sn = net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      const float *x = subnets_[s].x.data();
      const size_t n_elems = subnets_[s].x.size() / static_cast<size_t>(W);
      for (int l = 0; l < active_lanes; ++l) {
        if (lane_nonfinite_[static_cast<size_t>(l)]) continue;
        for (size_t k = 0; k < n_elems; ++k) {
          if (!std::isfinite(x[k * static_cast<size_t>(W) +
                               static_cast<size_t>(l)])) {
            lane_nonfinite_[static_cast<size_t>(l)] = 1u;
            break;
          }
        }
      }
    }
  }

  bool run_group(size_t base_row, int active_lanes, SweepResult &result,
                 const std::atomic<bool> *cancel_flag = nullptr,
                 const std::function<void()> *check_interrupt_cb = nullptr) {
    setup_group(base_row, active_lanes);

    uint64_t t_abs = 0u;
    uint64_t stim_step = 0u;
    const bool single_step_fused_ok =
        (net_.coupling_schedule == CouplingStageMode::OncePerStep) &&
        !pre_.disable_fastpath && !pre_.has_pre_step_afferent_mon &&
        !pre_.has_post_step_afferent_mon &&
        std::all_of(pre_.subnet_can_fused_heun.begin(),
                    pre_.subnet_can_fused_heun.end(),
                    [](uint8_t f) { return f != 0u; });

    for (int step = 0; step < cfg_.n_steps; ++step) {
      if ((step & 255) == 0 || ((step + 1) & 255) == 0) {
        if (cancel_flag != nullptr &&
            cancel_flag->load(std::memory_order_acquire)) {
          return false;
        }
        if (check_interrupt_cb != nullptr && *check_interrupt_cb) {
          (*check_interrupt_cb)();
        }
      }

      if (pre_.net_can_2step_csr && (step + 1) < cfg_.n_steps) {
        const size_t n_sn = net_.subnets.size();
        for (size_t s = 0; s < n_sn; ++s) {
          std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
          std::fill(subnets_[s].c2.begin(), subnets_[s].c2.end(), 0.0f);
        }
        for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
          apply_projection_2step(pi, t_abs);
        }

        const bool all_fused = std::all_of(
            pre_.subnet_can_fused_heun.begin(),
            pre_.subnet_can_fused_heun.end(), [](uint8_t f) { return f != 0u; });
        if (all_fused) {
          const bool store_mid_xi = monitors_need_state_at_next_tick(t_abs);
          for (size_t s = 0; s < n_sn; ++s) {
            run_subnet_heun_fused(s, /*n_sub=*/2, store_mid_xi);
          }
          step_monitors(t_abs, base_row, active_lanes, result,
                        /*read_from_xi=*/true);
          step_monitors(t_abs + 1u, base_row, active_lanes, result,
                        /*read_from_xi=*/false);
        } else {
          for (int sub = 0; sub < 2; ++sub) {
            const uint64_t t_sub = t_abs + static_cast<uint64_t>(sub);
            const uint64_t s_sub = stim_step + static_cast<uint64_t>(sub);
            for (size_t s = 0; s < n_sn; ++s) {
              if (sub == 1) {
                subnets_[s].c.swap(subnets_[s].c2);
              }
              if (pre_.subnet_can_fused_heun[s] != 0u) {
                run_subnet_heun_fused(s, /*n_sub=*/1, /*store_mid_xi=*/false);
              } else {
                const CompiledSubnet &sn = net_.subnets[s];
                integrate_subnet_once_per_step(s, t_sub + 1u, s_sub);
                record_subnet_nonfinite(s);
                ++subnets_[s].subnet_step;
                const uint32_t h_cap =
                    pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
                const uint32_t slot = static_cast<uint32_t>(
                    (subnets_[s].subnet_step - 1u) &
                    static_cast<uint64_t>(h_cap - 1u));
                push_state_to_ring(s, slot);
              }
            }
            step_monitors(t_sub, base_row, active_lanes, result,
                          /*read_from_xi=*/false);
          }
        }
        t_abs += 2u;
        stim_step += 2u;
        ++step;
        continue;
      }

      if (single_step_fused_ok) {
        const size_t n_sn = net_.subnets.size();
        for (size_t s = 0; s < n_sn; ++s) {
          std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
        }
        for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
          apply_projection(pi, t_abs, /*stage2=*/false,
                           /*write_post_c=*/false);
        }
        for (size_t s = 0; s < n_sn; ++s) {
          run_subnet_heun_fused(s, /*n_sub=*/1, /*store_mid_xi=*/false);
        }
      } else if (net_.coupling_schedule == CouplingStageMode::OncePerStep) {
        step_once_per_step(t_abs, stim_step);
      } else {
        step_per_stage(t_abs, stim_step);
      }
      step_monitors(t_abs, base_row, active_lanes, result,
                    /*read_from_xi=*/false);
      ++t_abs;
      ++stim_step;
    }

    finalize_monitors(base_row, active_lanes, result);
    for (int l = 0; l < active_lanes; ++l) {
      if (base_row + static_cast<size_t>(l) < result.had_non_finite.size()) {
        result.had_non_finite[base_row + static_cast<size_t>(l)] =
            lane_nonfinite_[static_cast<size_t>(l)];
      }
    }

    if (!pre_.unique_feature_names.empty()) {
      finalize_group_features(base_row, active_lanes, result);
    }
    return true;
  }

 private:
  struct SubnetWork {
    std::vector<float> x;
    std::vector<float> x_comp;
    std::vector<float> dx;
    std::vector<float> xi;
    std::vector<float> dxi;
    std::vector<float> rk_k2;
    std::vector<float> rk_k3;
    std::vector<float> rk_k4;
    std::vector<float> stim_dx;
    std::vector<float> c;
    std::vector<float> c2;
    std::vector<float> pre_step_c;
    std::vector<float> post_c;
    std::vector<float> p;
    std::vector<float> derived;
    std::vector<float> ring;
    std::vector<float> stim_scale;
    std::vector<float> lc_src_buf;
    std::vector<float> lc_val_buf;

    uint64_t subnet_step = 0u;

    // Noise runtime
    bool noise_active = false;
    bool has_nsig_ov = false;
    RngKind eff_rng_kind = RngKind::None;
    std::vector<float> noise_buf;
    std::vector<double> g_base_w;
    std::array<float, W> noise_scale{};
    std::vector<float> noise_g_white_f32;
    std::vector<double> noise_g_base;
    std::vector<double> ou_eta;
    std::array<tvb::NumPyMT19937, W> mt_lanes;
    std::array<uint64_t, W> lane_seed{};
    std::array<uint64_t, W> lane_sweep_idx{};
    bool group_shared_philox = false;
    double E = 0.0;
    double sqrt_1_E2 = 0.0;
    double dt_sqrt_lambda = 0.0;
    double sqrt_dt = 0.0;
  };

  struct ProjWork {
    std::vector<float> cfp;
    std::array<float, W> scale{};
    std::array<float, W> cv_w{};
    bool has_cv_override = false;
    std::vector<uint32_t> idelays_w;
  };

  // ------------------------- Group Setup Helpers --------------------------

  void setup_subnet_overrides(size_t s, size_t base_row, int active_lanes) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];

    // 1. Patch SubnetParam overrides (padded lanes copy lane 0).
    for (size_t ov_i : pre_.subnet_param_ovs[s]) {
      const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
      const int p_idx = ov.param_idx;
      const int n_beg = (ov.node_idx == -1) ? 0 : ov.node_idx;
      const int n_end = (ov.node_idx == -1) ? sn.n_nodes : (ov.node_idx + 1);
      for (int n = n_beg; n < n_end; ++n) {
        float *dst = sw.p.data() +
                     (static_cast<size_t>(n) * static_cast<size_t>(sn.n_parm) +
                      static_cast<size_t>(p_idx)) *
                         static_cast<size_t>(W);
        copy_lane_values_padded<W>(ov.values.data(), base_row, active_lanes,
                                   dst);
      }
    }

    // 2. Patch DerivedData overrides (padded lanes copy lane 0).
    if (!pre_.subnet_derived_ovs[s].empty()) {
      const size_t dsz = static_cast<size_t>(pre_.subnet_derived_size[s]);
      for (size_t ov_i : pre_.subnet_derived_ovs[s]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        for (int l = 0; l < active_lanes; ++l) {
          const float *src_d =
              ov.values.data() + (base_row + static_cast<size_t>(l)) * dsz;
          for (size_t k = 0; k < dsz; ++k) {
            sw.derived[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                src_d[k];
          }
        }
        for (int l = active_lanes; l < W; ++l) {
          for (size_t k = 0; k < dsz; ++k) {
            sw.derived[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                sw.derived[k * static_cast<size_t>(W)];
          }
        }
      }
    }

    // 3. Patch StimScale overrides (padded lanes copy lane 0).
    if (!sn.stimuli.empty()) {
      std::fill(sw.stim_scale.begin(), sw.stim_scale.end(), 1.0f);
      for (size_t ov_i : pre_.subnet_stim_ovs[s]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        float *dst = sw.stim_scale.data() +
                     static_cast<size_t>(ov.stim_idx) * static_cast<size_t>(W);
        copy_lane_values_padded<W>(ov.values.data(), base_row, active_lanes,
                                   dst);
      }
    }
  }

  void setup_subnet_initial_state(size_t s, size_t base_row, int active_lanes) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    const size_t state_sz = static_cast<size_t>(sn.n_svar) *
                            static_cast<size_t>(sn.n_nodes) *
                            static_cast<size_t>(sn.n_modes);
    if (cfg_.initial_states.empty() || cfg_.initial_states[s].empty()) {
      std::fill(sw.x.begin(), sw.x.end(), 0.0f);
    } else if (cfg_.initial_states[s].size() == state_sz) {
      const float *ic = cfg_.initial_states[s].data();
      for (size_t k = 0; k < state_sz; ++k) {
        float *dst = sw.x.data() + k * static_cast<size_t>(W);
        const float v = ic[k];
        for (int l = 0; l < W; ++l) dst[l] = v;
      }
    } else {
      for (int l = 0; l < W; ++l) {
        const size_t row =
            (l < active_lanes) ? (base_row + static_cast<size_t>(l)) : base_row;
        const float *ic = cfg_.initial_states[s].data() + row * state_sz;
        for (size_t k = 0; k < state_sz; ++k) {
          sw.x[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = ic[k];
        }
      }
    }
    prefill_ring_from_state(s);
    if (!sw.x_comp.empty()) {
      std::fill(sw.x_comp.begin(), sw.x_comp.end(), 0.0f);
    }
    std::fill(sw.c.begin(), sw.c.end(), 0.0f);
    if (pre_.has_pre_step_afferent_mon) {
      std::fill(sw.pre_step_c.begin(), sw.pre_step_c.end(), 0.0f);
    }
    if (pre_.has_post_step_afferent_mon) {
      std::fill(sw.post_c.begin(), sw.post_c.end(), 0.0f);
    }
  }

  void setup_subnet_noise(size_t s, size_t base_row, int active_lanes) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    if (!sw.noise_active) return;

    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t state_sz = static_cast<size_t>(sn.n_svar) * node_modes;
    if (sw.has_nsig_ov) {
      for (size_t k = 0; k < state_sz; ++k) {
        const double base_nsig = (k < sn.noise.nsig_full.size())
                                     ? static_cast<double>(sn.noise.nsig_full[k])
                                     : 0.0;
        const double g0 = std::sqrt(2.0 * base_nsig);
        double *dst = sw.g_base_w.data() + k * static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) dst[l] = g0;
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
              double *dst =
                  sw.g_base_w.data() + flat_idx * static_cast<size_t>(W);
              for (int l = 0; l < active_lanes; ++l) {
                const double nv = static_cast<double>(
                    ov.values[base_row + static_cast<size_t>(l)]);
                dst[l] = std::sqrt(2.0 * (nv > 0.0 ? nv : 0.0));
              }
              for (int l = active_lanes; l < W; ++l) {
                dst[l] = dst[0];
              }
            }
          }
        }
      }
    }

    sw.noise_scale.fill(1.0f);
    for (size_t ov_i : pre_.subnet_noise_scale_ovs[s]) {
      const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
      for (int l = 0; l < active_lanes; ++l) {
        sw.noise_scale[static_cast<size_t>(l)] *=
            ov.values[base_row + static_cast<size_t>(l)];
      }
      for (int l = active_lanes; l < W; ++l) {
        sw.noise_scale[static_cast<size_t>(l)] = sw.noise_scale[0];
      }
    }

    const bool has_row_seeds = !cfg_.row_seeds.empty();
    const bool cfg_crn_active = sweep_detail::is_crn_seed(cfg_.seed);
    bool all_lanes_stream0 = true;
    for (int l = 0; l < W; ++l) {
      const size_t row =
          (l < active_lanes) ? (base_row + static_cast<size_t>(l)) : base_row;
      const sweep_detail::SweepRowSeed rs =
          sweep_detail::resolve_sweep_row_seed(cfg_, static_cast<uint64_t>(row));
      if (sw.eff_rng_kind == RngKind::Philox4x32 && !has_row_seeds &&
          !cfg_.has_seed && !cfg_crn_active) {
        sw.lane_seed[static_cast<size_t>(l)] = sn.noise.seed;
      } else {
        sw.lane_seed[static_cast<size_t>(l)] = rs.base_seed;
      }
      sw.lane_sweep_idx[static_cast<size_t>(l)] = rs.eff_row;
      if (sw.eff_rng_kind == RngKind::NumPyMT19937) {
        if (!has_row_seeds && !cfg_crn_active && !cfg_.has_seed &&
            sn.noise.has_mt_state && (cfg_.n_sweep == 1 || cfg_.shared_noise)) {
          sw.mt_lanes[static_cast<size_t>(l)].set_state(sn.noise.mt_state);
        } else {
          sw.mt_lanes[static_cast<size_t>(l)].seed(sweep_detail::mix_mt_seed(
              rs.base_seed, rs.eff_row, static_cast<uint64_t>(s),
              sn.noise.seed));
        }
      }
      if (sw.lane_seed[static_cast<size_t>(l)] != sw.lane_seed[0] ||
          sw.lane_sweep_idx[static_cast<size_t>(l)] != 0u) {
        all_lanes_stream0 = false;
      }
    }
    sw.group_shared_philox = all_lanes_stream0;

    if (sn.noise.ntau > 0.0) {
      const size_t int_elems = static_cast<size_t>(sn.n_int_svar) * node_modes;
      if (!has_row_seeds && !cfg_.has_seed && !cfg_crn_active &&
          !sn.noise.init_eta.empty()) {
        for (size_t k = 0; k < int_elems; ++k) {
          const double e = sn.noise.init_eta[k];
          double *dst = sw.ou_eta.data() + k * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = e;
        }
      } else if (int_elems > 0u) {
        if (sw.eff_rng_kind == RngKind::NumPyMT19937) {
          for (int l = 0; l < W; ++l) {
            auto &mt = sw.mt_lanes[static_cast<size_t>(l)];
            for (size_t k = 0; k < int_elems; ++k) {
              sw.ou_eta[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                  mt.next_gauss();
            }
          }
        } else if (sw.eff_rng_kind == RngKind::Philox4x32) {
          if (sw.group_shared_philox) {
            size_t k = 0u;
            while (k < int_elems) {
              const auto z = tvb::philox4x32_subnet_normals(
                  sw.lane_seed[0], 0u, static_cast<uint32_t>(s), ~uint64_t{0},
                  static_cast<uint32_t>(k >> 2));
              for (int q = 0; q < 4 && k < int_elems; ++q, ++k) {
                const double zv = static_cast<double>(z[static_cast<size_t>(q)]);
                double *dst = sw.ou_eta.data() + k * static_cast<size_t>(W);
                for (int l = 0; l < W; ++l) dst[l] = zv;
              }
            }
          } else {
            for (int l = 0; l < W; ++l) {
              const uint64_t lseed = sw.lane_seed[static_cast<size_t>(l)];
              const uint64_t sidx = sw.lane_sweep_idx[static_cast<size_t>(l)];
              size_t k = 0u;
              while (k < int_elems) {
                const auto z = tvb::philox4x32_subnet_normals(
                    lseed, sidx, static_cast<uint32_t>(s), ~uint64_t{0},
                    static_cast<uint32_t>(k >> 2));
                for (int q = 0; q < 4 && k < int_elems; ++q, ++k) {
                  sw.ou_eta[k * static_cast<size_t>(W) +
                            static_cast<size_t>(l)] =
                      static_cast<double>(z[static_cast<size_t>(q)]);
                }
              }
            }
          }
        }
      }
    }
  }

  void setup_projection_overrides(size_t base_row, int active_lanes) {
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      ProjWork &pw = projs_[pi];
      for (size_t ov_i : pre_.proj_param_ovs[pi]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        float *dst = pw.cfp.data() +
                     static_cast<size_t>(ov.param_idx) * static_cast<size_t>(W);
        copy_lane_values_padded<W>(ov.values.data(), base_row, active_lanes,
                                   dst);
      }
      for (size_t ov_i : pre_.proj_scale_ovs[pi]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        copy_lane_values_padded<W>(ov.values.data(), base_row, active_lanes,
                                   pw.scale.data());
      }
      if (pw.has_cv_override) {
        const CompiledProjection &p = net_.projections[pi];
        const CompiledSubnet &src =
            net_.subnets[static_cast<size_t>(p.src_subnet)];
        for (size_t ov_i : pre_.proj_cv_ovs[pi]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          copy_lane_values_padded<W>(ov.values.data(), base_row, active_lanes,
                                     pw.cv_w.data());
        }
        const size_t n_edges = p.lengths.size();
        const double inv_dt = 1.0 / src.dt;
        for (size_t e = 0; e < n_edges; ++e) {
          const double len = static_cast<double>(p.lengths[e]);
          uint32_t *dst_d = pw.idelays_w.data() + e * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) {
            const double raw_d =
                len / static_cast<double>(pw.cv_w[static_cast<size_t>(l)]) *
                inv_dt;
            if (raw_d > 0.0) {
              const double fl = std::floor(raw_d);
              const double frac = raw_d - fl;
              const double rounded =
                  (frac > 0.5 || (frac == 0.5 && std::fmod(fl, 2.0) != 0.0))
                      ? (fl + 1.0)
                      : fl;
              dst_d[l] = static_cast<uint32_t>(rounded);
            } else {
              dst_d[l] = 0u;
            }
          }
        }
      }
    }
  }

  void setup_monitor_engines(size_t base_row, int active_lanes) {
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const bool force_obs_rng = !pre_.mon_obsnoise_scale_ovs[mi].empty();
      emit_cursors_[mi] = 0;
      for (int l = 0; l < active_lanes; ++l) {
        MonitorEngine &eng = mon_engines_[mi][static_cast<size_t>(l)];
        reset_monitor_engine(eng, cm, 0u, force_obs_rng);
        if (auto *bw = std::get_if<BwMon>(&eng)) {
          bw->poison_on_error = true;
        }
        auto *pm = std::get_if<ProjectionMon>(&eng);
        if (pm == nullptr) continue;

        pm->obsnoise_scale = 1.0;
        for (size_t ov_i : pre_.mon_obsnoise_scale_ovs[mi]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          pm->obsnoise_scale *=
              static_cast<double>(ov.values[base_row + static_cast<size_t>(l)]);
        }
        if (!pm->has_obsnoise) continue;

        const uint64_t row =
            static_cast<uint64_t>(base_row + static_cast<size_t>(l));
        const bool has_rseeds = !cfg_.row_seeds.empty();
        const bool has_cfg_seed = cfg_.has_seed;
        const sweep_detail::SweepRowSeed rs =
            sweep_detail::resolve_sweep_row_seed(cfg_, row);
        const bool row_crn_active = rs.crn_active;
        const bool reseed_proj =
            has_rseeds || !cfg_.shared_noise || has_cfg_seed || row_crn_active;
        if (!reseed_proj) continue;

        const bool ignore_init_eta =
            has_rseeds || has_cfg_seed || row_crn_active;
        auto reinit_proj_ou_eta = [&]() {
          if (cm.obsnoise.ntau > 0.0 &&
              (ignore_init_eta || cm.obsnoise.init_eta.empty()) &&
              !pm->ou_eta.empty()) {
            const size_t n_sens = static_cast<size_t>(cm.n_sensors);
            std::vector<double> sens_eta(n_sens, 0.0);
            if (pm->obs_rng_kind == RngKind::Philox4x32) {
              mon_detail::fill_philox_normals_f64(
                  sens_eta.data(), n_sens, pm->philox_key, ~uint64_t{0},
                  0x80000000u | cm.monitor_idx);
            } else if (pm->obs_rng_kind == RngKind::NumPyMT19937) {
              pm->mt_rng.fill_normals_f64(sens_eta.data(), n_sens);
            }
            for (int s_i = 0; s_i < cm.n_sensors; ++s_i) {
              const double e = sens_eta[static_cast<size_t>(s_i)];
              for (int v_i = 0; v_i < cm.n_voi; ++v_i) {
                pm->ou_eta[static_cast<size_t>(s_i) *
                               static_cast<size_t>(cm.n_voi) +
                           static_cast<size_t>(v_i)] = e;
              }
            }
          }
        };
        if (pm->obs_rng_kind == RngKind::Philox4x32) {
          if (has_rseeds || has_cfg_seed || row_crn_active) {
            pm->philox_key = tvb::philox4x32_sweep_key(
                rs.base_seed, (cm.obsnoise.seed ^ rs.eff_row) ^
                                  (static_cast<uint64_t>(mi) << 32));
          } else {
            pm->philox_key =
                tvb::philox4x32_sweep_key(cm.obsnoise.seed, row);
          }
          pm->philox_step = 0u;
          reinit_proj_ou_eta();
        } else if (pm->obs_rng_kind == RngKind::NumPyMT19937 &&
                   (has_rseeds || has_cfg_seed || row_crn_active ||
                    !(cm.obsnoise.has_mt_state &&
                      (cfg_.n_sweep == 1 || cfg_.shared_noise)))) {
          if (has_rseeds || has_cfg_seed || row_crn_active) {
            pm->mt_rng.seed(sweep_detail::mix_mt_seed(
                rs.base_seed, rs.eff_row, static_cast<uint64_t>(mi),
                cm.obsnoise.seed));
          } else {
            pm->mt_rng.seed(sweep_detail::mix_mt_seed(
                cm.obsnoise.seed, row, static_cast<uint64_t>(mi), 0u));
          }
          reinit_proj_ou_eta();
        }
      }
    }
  }

  void setup_tier1_feature_accums() {
    if (pre_.unique_feature_names.empty() || pre_.needs_tier2) return;
    const double dt_samp =
        (std::isfinite(cfg_.feature_params.fs) && cfg_.feature_params.fs > 0.0)
            ? (1.0 / cfg_.feature_params.fs)
            : 1.0;
    const size_t n_win = static_cast<size_t>(pre_.n_windows);
    for (size_t slot = 0; slot < pre_.feature_monitor_indices.size(); ++slot) {
      const CompiledMonitor &fm =
          plan_.monitors[static_cast<size_t>(pre_.feature_monitor_indices[slot])];
      const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
      const size_t n_nodes_modes = detail::checked_mul(
          static_cast<size_t>(std::max(0, n_sp_eff)),
          static_cast<size_t>(std::max(0, fm.n_out_modes)),
          "SweepRunner: feature n_space * n_out_modes");
      if (n_nodes_modes >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "SweepRunner: feature n_space * n_out_modes exceeds int::max");
      }
      for (size_t wi = 0; wi < n_win; ++wi) {
        if (pre_.has_t1_stats) {
          online_accums_[slot][wi].reset(
              fm.n_voi, static_cast<int>(n_nodes_modes), dt_samp);
        }
        if (pre_.has_peaks) {
          peak_accums_[slot][wi].reset(
              fm.n_voi, static_cast<int>(n_nodes_modes),
              cfg_.feature_params.peak_threshold,
              cfg_.feature_params.peak_min_distance_ms);
        }
        if (pre_.has_fc) {
          cov_accums_[slot][wi].reset(fm.n_voi, n_sp_eff, fm.n_out_modes);
        }
      }
    }
  }

  void setup_group(size_t base_row, int active_lanes) {
    lane_nonfinite_.fill(0u);
    const size_t n_sn = net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      subnets_[s].subnet_step = 0u;
      setup_subnet_overrides(s, base_row, active_lanes);
      setup_subnet_initial_state(s, base_row, active_lanes);
      setup_subnet_noise(s, base_row, active_lanes);
    }
    setup_projection_overrides(base_row, active_lanes);
    setup_monitor_engines(base_row, active_lanes);
    setup_tier1_feature_accums();
  }

  // Pool (n_nodes, n_modes, W) state plane to (n_rois, n_modes, W).
  void pool_plane_to_roi_w(const CompiledSubnet &sn, const float *plane,
                           float *roi_out) {
    const int n_rois = sn.n_rois;
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t roi_mw = static_cast<size_t>(n_rois) *
                          static_cast<size_t>(n_modes) * static_cast<size_t>(W);
    roi_acc_buf_.assign(roi_mw, 0.0);
    for (int v = 0; v < n_nodes; ++v) {
      const int r = sn.region_mapping[static_cast<size_t>(v)];
      const float *src_row =
          plane + static_cast<size_t>(v) * static_cast<size_t>(n_modes) *
                      static_cast<size_t>(W);
      double *dst_row =
          roi_acc_buf_.data() + static_cast<size_t>(r) *
                                    static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(W);
      const size_t mw = static_cast<size_t>(n_modes) * static_cast<size_t>(W);
      for (size_t k = 0; k < mw; ++k) {
        dst_row[k] += static_cast<double>(src_row[k]);
      }
    }
    for (int r = 0; r < n_rois; ++r) {
      const double inv =
          static_cast<double>(sn.inv_roi_counts[static_cast<size_t>(r)]);
      const double *src_row =
          roi_acc_buf_.data() + static_cast<size_t>(r) *
                                    static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(W);
      float *dst_row =
          roi_out + static_cast<size_t>(r) * static_cast<size_t>(n_modes) *
                        static_cast<size_t>(W);
      const size_t mw = static_cast<size_t>(n_modes) * static_cast<size_t>(W);
      for (size_t k = 0; k < mw; ++k) {
        dst_row[k] = static_cast<float>(src_row[k] * inv);
      }
    }
  }

  void pool_svar_to_roi_w(size_t s, const float *x_ptr, int sv,
                          float *roi_out) {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    pool_plane_to_roi_w(sn, x_ptr + static_cast<size_t>(sv) * nmw, roi_out);
  }

  void prefill_ring_from_state(size_t s) {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    SubnetWork &sw = subnets_[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes * static_cast<size_t>(W));
    }
    const float *x = sw.x.data();
    float *ring = sw.ring.data();
    const uint32_t h_cap =
        pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi_w(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes * static_cast<size_t>(W);
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        const float *src_v = src + nm * static_cast<size_t>(W);
        float *dst_base =
            ring + (c * hist_node_modes + nm) * static_cast<size_t>(h_cap) *
                       static_cast<size_t>(W);
        for (uint32_t slot = 0; slot < h_cap; ++slot) {
          float *dst =
              dst_base + static_cast<size_t>(slot) * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = src_v[l];
        }
      }
    }
  }

  void push_state_to_ring(size_t s, uint32_t slot) {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    SubnetWork &sw = subnets_[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes * static_cast<size_t>(W));
    }
    const uint32_t h_cap =
        pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
    const float *x = sw.x.data();
    float *ring = sw.ring.data();
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi_w(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes * static_cast<size_t>(W);
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        const float *src_v = src + nm * static_cast<size_t>(W);
        float *dst = ring + ((c * hist_node_modes + nm) *
                                 static_cast<size_t>(h_cap) +
                             static_cast<size_t>(slot)) *
                                static_cast<size_t>(W);
#pragma omp simd
        for (int l = 0; l < W; ++l) dst[l] = src_v[l];
      }
    }
  }

  void generate_subnet_noise(size_t s, const float *x_cur,
                             uint64_t subnet_local_step,
                             float *out_override = nullptr) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    if (!sw.noise_active) return;

    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    float *out = (out_override != nullptr) ? out_override : sw.noise_buf.data();
    const bool coloured = (sn.noise.ntau > 0.0);
    const bool is_mul = (sn.noise.kind == NoiseKind::Multiplicative);
    if (is_mul && x_cur == nullptr) {
      throw std::invalid_argument(
          "SweepWorkerState::generate_subnet_noise: multiplicative noise requires non-null state x_cur");
    }
    const bool use_mt = (sw.eff_rng_kind == RngKind::NumPyMT19937);

    // Pure float32 fast path for white additive Philox4x32 noise (no per-lane nsig override).
    if (!coloured && !is_mul && !use_mt && !sw.has_nsig_ov &&
        sn.all_svars_integrated) {
      const uint32_t c0 =
          static_cast<uint32_t>(subnet_local_step & 0xFFFFFFFFull);
      const uint32_t c1 = static_cast<uint32_t>(subnet_local_step >> 32);
      const uint32_t c3 = static_cast<uint32_t>(s);
      const size_t total_elems = static_cast<size_t>(sn.n_svar) * node_modes;
      const size_t n_full = total_elems >> 2;
      const size_t n_tail = total_elems & 3u;
      const size_t n_blocks = n_full + (n_tail > 0u ? 1u : 0u);
      if (sw.group_shared_philox) {
        const uint64_t k = tvb::philox4x32_sweep_key(sw.lane_seed[0], 0u);
        const std::array<uint32_t, 2> key = {
            static_cast<uint32_t>(k & 0xFFFFFFFFull),
            static_cast<uint32_t>(k >> 32)};
        for (size_t blk = 0; blk < n_blocks; ++blk) {
          const auto quad = tvb::philox4x32_normals(
              {c0, c1, static_cast<uint32_t>(blk), c3}, key);
          const size_t base_e = blk << 2;
          const size_t n_q = (blk < n_full) ? 4u : n_tail;
          for (size_t q = 0; q < n_q; ++q) {
            const float gw = sw.noise_g_white_f32[base_e + q];
            float *dst = out + (base_e + q) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst[l] = gw * sw.noise_scale[static_cast<size_t>(l)] * quad[q];
            }
          }
        }
      } else {
        std::array<std::array<uint32_t, 2>, W> keys{};
        for (int l = 0; l < W; ++l) {
          const uint64_t k = tvb::philox4x32_sweep_key(
              sw.lane_seed[static_cast<size_t>(l)],
              sw.lane_sweep_idx[static_cast<size_t>(l)]);
          keys[static_cast<size_t>(l)] = {
              static_cast<uint32_t>(k & 0xFFFFFFFFull),
              static_cast<uint32_t>(k >> 32)};
        }
        for (size_t blk = 0; blk < n_blocks; ++blk) {
          const std::array<uint32_t, 4> ctr = {
              c0, c1, static_cast<uint32_t>(blk), c3};
          std::array<std::array<float, 4>, W> quads{};
          for (int l = 0; l < W; ++l) {
            quads[static_cast<size_t>(l)] =
                tvb::philox4x32_normals(ctr, keys[static_cast<size_t>(l)]);
          }
          const size_t base_e = blk << 2;
          const size_t n_q = (blk < n_full) ? 4u : n_tail;
          for (size_t q = 0; q < n_q; ++q) {
            const float gw = sw.noise_g_white_f32[base_e + q];
            float *dst = out + (base_e + q) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst[l] = gw * sw.noise_scale[static_cast<size_t>(l)] *
                       quads[static_cast<size_t>(l)][q];
            }
          }
        }
      }
      return;
    }

    std::array<std::array<float, 4>, W> philox_quads{};
    std::array<float, 4> shared_quad{};
    size_t elem_idx = 0u;

    for (int sv = 0; sv < sn.n_svar; ++sv) {
      const size_t sv_base = static_cast<size_t>(sv) * node_modes;
      if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) {
        std::fill_n(out + sv_base * static_cast<size_t>(W),
                    node_modes * static_cast<size_t>(W), 0.0f);
        continue;
      }
      for (int node = 0; node < sn.n_nodes; ++node) {
        for (int mode = 0; mode < sn.n_modes; ++mode) {
          const size_t flat_idx =
              sv_base +
              static_cast<size_t>(node) * static_cast<size_t>(sn.n_modes) +
              static_cast<size_t>(mode);
          const double g_base_scalar =
              sw.has_nsig_ov ? 0.0 : sw.noise_g_base[flat_idx];
          const double *g_base_lane =
              sw.has_nsig_ov
                  ? (sw.g_base_w.data() + flat_idx * static_cast<size_t>(W))
                  : nullptr;

          if (!use_mt && (elem_idx & 3u) == 0u) {
            const uint32_t qidx = static_cast<uint32_t>(elem_idx >> 2);
            if (sw.group_shared_philox) {
              shared_quad = tvb::philox4x32_subnet_normals(
                  sw.lane_seed[0], 0u, static_cast<uint32_t>(s),
                  subnet_local_step, qidx);
            } else {
              for (int l = 0; l < W; ++l) {
                philox_quads[static_cast<size_t>(l)] =
                    tvb::philox4x32_subnet_normals(
                        sw.lane_seed[static_cast<size_t>(l)],
                        sw.lane_sweep_idx[static_cast<size_t>(l)],
                        static_cast<uint32_t>(s), subnet_local_step, qidx);
              }
            }
          }

          float *dst = out + flat_idx * static_cast<size_t>(W);
          const float *xw =
              (x_cur != nullptr) ? (x_cur + flat_idx * static_cast<size_t>(W))
                                 : nullptr;
          double *eta_p =
              coloured ? (sw.ou_eta.data() + elem_idx * static_cast<size_t>(W))
                       : nullptr;

          for (int l = 0; l < W; ++l) {
            double z = 0.0;
            if (use_mt) {
              z = sw.mt_lanes[static_cast<size_t>(l)].next_gauss();
            } else if (sw.group_shared_philox) {
              z = static_cast<double>(shared_quad[elem_idx & 3u]);
            } else {
              z = static_cast<double>(
                  philox_quads[static_cast<size_t>(l)][elem_idx & 3u]);
            }

            double dw = 0.0;
            if (coloured) {
              const double eta = eta_p[l] * sw.E + sw.sqrt_1_E2 * z;
              eta_p[l] = eta;
              dw = sw.dt_sqrt_lambda * eta;
            } else {
              dw = sw.sqrt_dt * z;
            }

            double g =
                (g_base_lane != nullptr ? g_base_lane[l] : g_base_scalar) *
                static_cast<double>(sw.noise_scale[static_cast<size_t>(l)]);
            if (is_mul) {
              g *= eval_equation(sn.noise.mul_equation,
                                 static_cast<double>(xw[l]));
            }
            dst[l] = static_cast<float>(g * dw);
          }
          ++elem_idx;
        }
      }
    }
  }

  void eval_local_coupling_w(size_t s, const float *x_in) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t node_modes =
        static_cast<size_t>(n_nodes) * static_cast<size_t>(n_modes);
    const size_t nmw = node_modes * static_cast<size_t>(W);
    const size_t n_lc = sn.lc_sources.size();
    std::fill(sw.lc_val_buf.begin(), sw.lc_val_buf.end(), 0.0f);

    for (size_t ch = 0; ch < n_lc; ++ch) {
      const LocalSourceTerm &term = sn.lc_sources[ch];
      if (term.kind == LocalSourceKind::StateVar) {
        const float *src_a = x_in + static_cast<size_t>(term.svar_a) * nmw;
        std::copy(src_a, src_a + nmw, sw.lc_src_buf.begin());
      } else if (term.kind == LocalSourceKind::StateDiff) {
        const float *src_a = x_in + static_cast<size_t>(term.svar_a) * nmw;
        const float *src_b = x_in + static_cast<size_t>(term.svar_b) * nmw;
#pragma omp simd
        for (size_t k = 0; k < nmw; ++k) {
          sw.lc_src_buf[k] = src_a[k] - src_b[k];
        }
      } else if (term.kind == LocalSourceKind::LarterBreakspearQV) {
        const float *src_v = x_in + static_cast<size_t>(term.svar_a) * nmw;
        for (int v = 0; v < n_nodes; ++v) {
          const float *pk = sw.p.data() + static_cast<size_t>(v) *
                                              static_cast<size_t>(sn.n_parm) *
                                              static_cast<size_t>(W);
          for (int m = 0; m < n_modes; ++m) {
            const size_t off = (static_cast<size_t>(v) *
                                    static_cast<size_t>(n_modes) +
                                static_cast<size_t>(m)) *
                               static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              const double VT = static_cast<double>(pk[25 * W + l]);
              const double d_V = static_cast<double>(pk[26 * W + l]);
              const double QV_max = static_cast<double>(pk[29 * W + l]);
              const double V =
                  static_cast<double>(src_v[off + static_cast<size_t>(l)]);
              sw.lc_src_buf[off + static_cast<size_t>(l)] = static_cast<float>(
                  0.5 * QV_max * (1.0 + std::tanh((V - VT) / d_V)));
            }
          }
        }
      }

      float *dst_ch = sw.lc_val_buf.data() + ch * nmw;
      for (int v = 0; v < n_nodes; ++v) {
        const int i0 = sn.lc_indptr[static_cast<size_t>(v)];
        const int i1 = sn.lc_indptr[static_cast<size_t>(v + 1)];
        for (int m = 0; m < n_modes; ++m) {
          double acc[W];
          for (int l = 0; l < W; ++l) acc[l] = 0.0;
          for (int nz = i0; nz < i1; ++nz) {
            const int col = sn.lc_indices[static_cast<size_t>(nz)];
            const double w =
                static_cast<double>(sn.lc_weights[static_cast<size_t>(nz)]);
            const float *src_c =
                sw.lc_src_buf.data() +
                (static_cast<size_t>(col) * static_cast<size_t>(n_modes) +
                 static_cast<size_t>(m)) *
                    static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              acc[l] += w * static_cast<double>(src_c[l]);
            }
          }
          float *dst_v =
              dst_ch + (static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
                        static_cast<size_t>(m)) *
                           static_cast<size_t>(W);
           for (int l = 0; l < W; ++l) dst_v[l] = static_cast<float>(acc[l]);
        }
      }
    }
  }

  void eval_dfun(size_t s, float *dx_out, const float *x_in) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    if (sn.has_local_coupling) {
      eval_local_coupling_w(s, x_in);
    }
    const float *derived =
        (pre_.subnet_has_derived[s] != 0u) ? sw.derived.data() : nullptr;
    const float *lc = sn.has_local_coupling ? sw.lc_val_buf.data() : nullptr;
    const int n_lc = sn.has_local_coupling ? sn.n_lc_channels : 0;
    const float *p_ptr = sw.p.empty() ? nullptr : sw.p.data();
    const float *c_ptr = sw.c.empty() ? nullptr : sw.c.data();
    if (sn.has_neural_ode) {
      tvb::eval_neural_ode_dfun_with_isa<W>(
          exec_isa_, &sn.neural_ode.desc, sn.neural_ode.weights.data(),
          sn.n_nodes, sn.n_modes, x_in, c_ptr, p_ptr, lc, dx_out);
      return;
    }
    if (sn.custom_kernel != nullptr && sn.custom_kernel->fn != nullptr) {
      const tvb::tvb_generic_fn_t fn = sn.custom_kernel->fn;
      for (int j = 0; j < sn.n_nodes; ++j) {
        for (int m = 0; m < sn.n_modes; ++m) {
          if (!fn(sn.model_id, dx_out, x_in, j, m, sn.n_nodes, sn.n_modes,
                  c_ptr, p_ptr, sn.n_parm, W)) {
            throw std::runtime_error(
                "SweepWorkerState::eval_dfun: custom kernel rejected model_id " +
                std::to_string(sn.model_id));
          }
        }
      }
      return;
    }
    if (sn.expr_program != nullptr) {
      sn.expr_program->eval_simd<W>(dx_out, x_in, sn.n_nodes, sn.n_modes, c_ptr,
                                    p_ptr, sn.n_parm, lc, n_lc, W, sn.n_cvar);
      return;
    }
    const int handled = tvb::eval_dfun_with_isa<W>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_modes, sn.n_parm, sn.n_svar,
        sn.n_cvar, x_in, c_ptr, p_ptr, derived, lc, n_lc, dx_out);
    if (handled == 0) {
      throw std::runtime_error(
          "SweepWorkerState::eval_dfun: unknown model_id " +
          std::to_string(sn.model_id));
    }
  }

  void apply_constraints(size_t s, float *target) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    float *comp = (target == sw.x.data() && !sw.x_comp.empty())
                      ? sw.x_comp.data()
                      : nullptr;
    if (sn.custom_kernel == nullptr) {
      if (comp != nullptr) {
        const size_t state_w = sw.x.size();
        clamp_pre_buf_.resize(state_w);
        std::copy(target, target + state_w, clamp_pre_buf_.data());
        tvb::clamp_dispatch<W>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
        for (size_t k = 0; k < state_w; ++k) {
          if (target[k] != clamp_pre_buf_[k]) {
            comp[k] = 0.0f;
          }
        }
      } else {
        tvb::clamp_dispatch<W>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
      }
    }
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t stride = node_modes * static_cast<size_t>(W);
    if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar) &&
        sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const float lo = sn.sv_lo[static_cast<size_t>(sv)];
        const float hi = sn.sv_hi[static_cast<size_t>(sv)];
        const bool has_lo = std::isfinite(lo);
        const bool has_hi = std::isfinite(hi);
        if (!has_lo && !has_hi) continue;
        float *base = target + static_cast<size_t>(sv) * stride;
        float *comp_base =
            comp ? (comp + static_cast<size_t>(sv) * stride) : nullptr;
        for (size_t k = 0; k < stride; ++k) {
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
        float *dst_sv = target + static_cast<size_t>(sv) * stride;
        const float *src_cv = sn.clamp_val.data() + ci * node_modes;
        for (size_t nm = 0; nm < node_modes; ++nm) {
          const float v = src_cv[nm];
          float *dst = dst_sv + nm * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = v;
        }
        if (comp != nullptr) {
          float *comp_sv = comp + static_cast<size_t>(sv) * stride;
          std::fill(comp_sv, comp_sv + stride, 0.0f);
        }
      }
    }
  }

  static bool eval_stim_amp(const CompiledStim &st, uint64_t idx,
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

  void apply_coupling_stimuli(size_t s, uint64_t t_abs_cur,
                              uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_.subnets[s];
    if (sn.stimuli.empty()) return;
    SubnetWork &sw = subnets_[s];
    float *c_dst = sw.c.data();
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::CouplingSlot) continue;
      const uint64_t idx =
          (st.continuous_time ? t_abs_cur : stim_step_cur) + 1u;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      const float *sc = sw.stim_scale.data() + st_i * static_cast<size_t>(W);
      for (int cv : st.target_indices) {
        float *cv_base = c_dst + static_cast<size_t>(cv) * nmw;
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          for (int m = 0; m < sn.n_modes; ++m) {
            float *dst = cv_base +
                         (static_cast<size_t>(j) * static_cast<size_t>(sn.n_modes) +
                          static_cast<size_t>(m)) *
                             static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] += add * sc[l];
          }
        }
      }
    }
  }

  bool compute_state_deriv_stimuli(size_t s, uint64_t subnet_abs_step_0based,
                                   uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_.subnets[s];
    if (sn.stimuli.empty()) return false;
    SubnetWork &sw = subnets_[s];
    bool has_any = false;
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::StateDerivative) continue;
      const uint64_t idx =
          st.continuous_time ? subnet_abs_step_0based : stim_step_cur;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      if (!has_any) {
        std::fill(sw.stim_dx.begin(), sw.stim_dx.end(), 0.0f);
        has_any = true;
      }
      const float *sc = sw.stim_scale.data() + st_i * static_cast<size_t>(W);
      for (int sv : st.target_indices) {
        float *sv_base = sw.stim_dx.data() + static_cast<size_t>(sv) * nmw;
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          for (int m = 0; m < sn.n_modes; ++m) {
            float *dst = sv_base +
                         (static_cast<size_t>(j) * static_cast<size_t>(sn.n_modes) +
                          static_cast<size_t>(m)) *
                             static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] += add * sc[l];
          }
        }
      }
    }
    return has_any;
  }

  bool monitors_need_state_at_next_tick(uint64_t t_abs_cur) const {
    if (plan_.monitors.empty()) return false;
    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      if (const auto *pm0 = std::get_if<PointMon>(&mon_engines_[mi][0])) {
        if (cm.istep > 1 &&
            ((pm0->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
          continue;
        }
      }
      return true;
    }
    return false;
  }

  void run_subnet_heun_fused(size_t s, int n_sub, bool store_mid_xi) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    const uint32_t h_cap =
        pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
    const uint32_t ring_slot0 = static_cast<uint32_t>(
        sw.subnet_step & static_cast<uint64_t>(h_cap - 1u));
    const float *nz0 = nullptr;
    const float *nz1 = nullptr;
    if (sw.noise_active) {
      if (sn.noise.kind == NoiseKind::Multiplicative) {
        throw std::invalid_argument(
            "SweepWorkerState::run_subnet_heun_fused: multiplicative noise cannot use fused Heun path");
      }
      generate_subnet_noise(s, nullptr, sw.subnet_step + 1u,
                            sw.noise_buf.data());
      nz0 = sw.noise_buf.data();
      if (n_sub == 2) {
        generate_subnet_noise(s, nullptr, sw.subnet_step + 2u, sw.dxi.data());
        nz1 = sw.dxi.data();
      }
    }
    const float *sv_lo = sn.sv_lo.size() == static_cast<size_t>(sn.n_svar)
                             ? sn.sv_lo.data()
                             : nullptr;
    const float *sv_hi = sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)
                             ? sn.sv_hi.data()
                             : nullptr;
    const int n_clamp = static_cast<int>(sn.clamp_idx.size());
    const int *clamp_idx = n_clamp > 0 ? sn.clamp_idx.data() : nullptr;
    const float *clamp_val = n_clamp > 0 ? sn.clamp_val.data() : nullptr;
    const int n_hc = static_cast<int>(sn.hist_cvars.size());
    const int *hist_cvars = n_hc > 0 ? sn.hist_cvars.data() : nullptr;
    float *ring_ptr = sw.ring.empty() ? nullptr : sw.ring.data();
    const float *c0_ptr = sw.c.empty() ? nullptr : sw.c.data();
    const float *c1_ptr =
        (n_sub == 2 && !sw.c2.empty()) ? sw.c2.data() : c0_ptr;
    const float *p_ptr = sw.p.empty() ? nullptr : sw.p.data();

    const int ok = tvb::eval_heun_fused_with_isa<W>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_parm, sn.n_svar, sn.n_cvar,
        sn.dt_f32, n_sub, h_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi ? 1 : 0, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val,
        sw.x.data(), sw.xi.data(), c0_ptr, c1_ptr, p_ptr, nz0, nz1, ring_ptr,
        lane_nonfinite_.data());
    if (ok == 0) {
      throw std::runtime_error(
          "SweepWorkerState::run_subnet_heun_fused: unsupported model_id " +
          std::to_string(sn.model_id));
    }
    sw.subnet_step += static_cast<uint64_t>(n_sub);
  }

  void apply_projection_2step(size_t pi, uint64_t t_abs_cur) {
    const CompiledProjection &p = net_.projections[pi];
    const ProjWork &pw = projs_[pi];
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net_.subnets[src_i];
    const CompiledSubnet &tgt = net_.subnets[tgt_i];
    const SubnetWork &src_w = subnets_[src_i];
    SubnetWork &tgt_w = subnets_[tgt_i];

    const float *src_ring = src_w.ring.data();
    float *tgt_c0 = tgt_w.c.data();
    float *tgt_c1 = tgt_w.c2.data();

    const uint32_t src_H_cap =
        pre_.eff_H_cap.empty() ? src.H_cap : pre_.eff_H_cap[src_i];
    const uint64_t Hm1 = static_cast<uint64_t>(src_H_cap - 1u);
    const uint32_t Hm1_u32 = src_H_cap - 1u;
    const uint64_t t0_base = t_abs_cur - 1u;

    const int n_rows = p.n_csr_rows;
    const int n_src_ring = src.hist_n_nodes;
    const int nn_tgt = tgt.n_nodes;
    const int nms = src.n_modes;
    const int nmt = tgt.n_modes;
    const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
    const int cfun_id = static_cast<int>(p.coupling_kind);
    const float *cfp = pw.cfp.data();

    for (const CompiledChannel &ch : p.channels) {
      const size_t out_off = static_cast<size_t>(ch.tgt_cvar) *
                             static_cast<size_t>(nn_tgt) *
                             static_cast<size_t>(nmt) * static_cast<size_t>(W);
      float *out0 = tgt_c0 + out_off;
      float *out1 = tgt_c1 + out_off;
      const size_t n_scv = ch.src_cvars.size();

      if (nms == 1 && nmt == 1 && n_scv == 1u) {
        const float *sbuf =
            src_ring + static_cast<size_t>(ch.hist_cvar_slots[0]) *
                           static_cast<size_t>(n_src_ring) *
                           static_cast<size_t>(src_H_cap) *
                           static_cast<size_t>(W);
        float ts_scale[W];
        const float common_ts = ch.target_scale * p.mode_map[0];
        for (int l = 0; l < W; ++l) {
          ts_scale[l] = pw.scale[static_cast<size_t>(l)] * common_ts;
        }
        if (roi_rows) {
          roi_c_buf_.resize(static_cast<size_t>(n_rows) *
                            static_cast<size_t>(W));
          roi_c2_buf_.resize(static_cast<size_t>(n_rows) *
                             static_cast<size_t>(W));
        }
        for (int j = 0; j < n_rows; ++j) {
          float cx0[W];
          float cx1[W];
          for (int l = 0; l < W; ++l) {
            cx0[l] = 0.0f;
            cx1[l] = 0.0f;
          }
          const int i0 = p.indptr[static_cast<size_t>(j)];
          const int i1 = p.indptr[static_cast<size_t>(j + 1)];
          if (tgt.effective_compensated_f32 && (i1 - i0) > 32) {
            tvb::math::KahanAccumulatorF32 kx0[W];
            tvb::math::KahanAccumulatorF32 kx1[W];
            for (int nz = i0; nz < i1; ++nz) {
              const uint64_t d =
                  static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)]);
              const uint32_t slot0 = static_cast<uint32_t>((t0_base - d) & Hm1);
              const uint32_t slot1 = (slot0 + 1u) & Hm1_u32;
              const int src_node = p.indices[static_cast<size_t>(nz)];
              const float wgt = p.weights[static_cast<size_t>(nz)];
              const float *src_base = sbuf + static_cast<size_t>(src_node) *
                                                 static_cast<size_t>(src_H_cap) *
                                                 static_cast<size_t>(W);
              const float *b0 =
                  src_base + static_cast<size_t>(slot0) * static_cast<size_t>(W);
              const float *b1 =
                  src_base + static_cast<size_t>(slot1) * static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) {
                kx0[l].add(wgt * b0[l]);
                kx1[l].add(wgt * b1[l]);
              }
            }
            for (int l = 0; l < W; ++l) {
              cx0[l] = kx0[l].value();
              cx1[l] = kx1[l].value();
            }
          } else {
            for (int nz = i0; nz < i1; ++nz) {
              const uint64_t d =
                  static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)]);
              const uint32_t slot0 = static_cast<uint32_t>((t0_base - d) & Hm1);
              const uint32_t slot1 = (slot0 + 1u) & Hm1_u32;
              const int src_node = p.indices[static_cast<size_t>(nz)];
              const float wgt = p.weights[static_cast<size_t>(nz)];
              const float *src_base = sbuf + static_cast<size_t>(src_node) *
                                                 static_cast<size_t>(src_H_cap) *
                                                 static_cast<size_t>(W);
              const float *b0 =
                  src_base + static_cast<size_t>(slot0) * static_cast<size_t>(W);
              const float *b1 =
                  src_base + static_cast<size_t>(slot1) * static_cast<size_t>(W);
#pragma omp simd
              for (int l = 0; l < W; ++l) {
                cx0[l] += wgt * b0[l];
                cx1[l] += wgt * b1[l];
              }
            }
          }
          tvb::cfun_post<W>(cfun_id, cx0, cfp);
          tvb::cfun_post<W>(cfun_id, cx1, cfp);
          if (roi_rows) {
            float *dst0 = roi_c_buf_.data() +
                          static_cast<size_t>(j) * static_cast<size_t>(W);
            float *dst1 = roi_c2_buf_.data() +
                          static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst0[l] = ts_scale[l] * cx0[l];
              dst1[l] = ts_scale[l] * cx1[l];
            }
          } else {
            float *dst0 =
                out0 + static_cast<size_t>(j) * static_cast<size_t>(W);
            float *dst1 =
                out1 + static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst0[l] += ts_scale[l] * cx0[l];
              dst1[l] += ts_scale[l] * cx1[l];
            }
          }
        }
        if (roi_rows) {
          scatter_roi_rows_add_w<W>(nn_tgt, 1, tgt.region_mapping,
                                    roi_c_buf_.data(), out0);
          scatter_roi_rows_add_w<W>(nn_tgt, 1, tgt.region_mapping,
                                    roi_c2_buf_.data(), out1);
        }
        continue;
      }

      // General !has_pre 2-step path (multi-mode or multi-cvar)
      const size_t nms_w = static_cast<size_t>(nms) * static_cast<size_t>(W);
      if (cx_buf_.size() < nms_w) cx_buf_.resize(nms_w);
      if (cx1_buf_.size() < nms_w) cx1_buf_.resize(nms_w);
      if (roi_rows) {
        const size_t rc_sz = static_cast<size_t>(n_rows) *
                             static_cast<size_t>(nmt) * static_cast<size_t>(W);
        roi_c_buf_.resize(rc_sz);
        roi_c2_buf_.resize(rc_sz);
      }

      for (int j = 0; j < n_rows; ++j) {
        std::fill_n(cx_buf_.data(), nms_w, 0.0f);
        std::fill_n(cx1_buf_.data(), nms_w, 0.0f);
        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        if (tgt.effective_compensated_f32 && (i1 - i0) > 32) {
          kahan_cx0_buf_.resize(nms_w);
          kahan_cx1_buf_.resize(nms_w);
          for (auto &ka : kahan_cx0_buf_) ka.reset();
          for (auto &ka : kahan_cx1_buf_) ka.reset();
          for (int nz = i0; nz < i1; ++nz) {
            const uint64_t d =
                static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)]);
            const uint32_t slot0 = static_cast<uint32_t>((t0_base - d) & Hm1);
            const uint32_t slot1 = (slot0 + 1u) & Hm1_u32;
            const int src_node = p.indices[static_cast<size_t>(nz)];
            const float wgt = p.weights[static_cast<size_t>(nz)];
            for (int m = 0; m < nms; ++m) {
              auto *kx0_m = kahan_cx0_buf_.data() +
                            static_cast<size_t>(m) * static_cast<size_t>(W);
              auto *kx1_m = kahan_cx1_buf_.data() +
                            static_cast<size_t>(m) * static_cast<size_t>(W);
              for (size_t cv = 0; cv < n_scv; ++cv) {
                const size_t hslot =
                    static_cast<size_t>(ch.hist_cvar_slots[cv]);
                const size_t base =
                    ((hslot * static_cast<size_t>(n_src_ring) +
                      static_cast<size_t>(src_node)) *
                         static_cast<size_t>(nms) +
                     static_cast<size_t>(m)) *
                    static_cast<size_t>(src_H_cap);
                const float *b0 =
                    src_ring +
                    (base + static_cast<size_t>(slot0)) * static_cast<size_t>(W);
                const float *b1 =
                    src_ring +
                    (base + static_cast<size_t>(slot1)) * static_cast<size_t>(W);
                for (int l = 0; l < W; ++l) {
                  kx0_m[l].add(wgt * b0[l]);
                  kx1_m[l].add(wgt * b1[l]);
                }
              }
            }
          }
          for (size_t idx = 0; idx < nms_w; ++idx) {
            cx_buf_[idx] = kahan_cx0_buf_[idx].value();
            cx1_buf_[idx] = kahan_cx1_buf_[idx].value();
          }
        } else {
          for (int nz = i0; nz < i1; ++nz) {
            const uint64_t d =
                static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)]);
            const uint32_t slot0 = static_cast<uint32_t>((t0_base - d) & Hm1);
            const uint32_t slot1 = (slot0 + 1u) & Hm1_u32;
            const int src_node = p.indices[static_cast<size_t>(nz)];
            const float wgt = p.weights[static_cast<size_t>(nz)];
            for (int m = 0; m < nms; ++m) {
              float *cx0_m = cx_buf_.data() +
                             static_cast<size_t>(m) * static_cast<size_t>(W);
              float *cx1_m = cx1_buf_.data() +
                             static_cast<size_t>(m) * static_cast<size_t>(W);
              for (size_t cv = 0; cv < n_scv; ++cv) {
                const size_t hslot =
                    static_cast<size_t>(ch.hist_cvar_slots[cv]);
                const size_t base =
                    ((hslot * static_cast<size_t>(n_src_ring) +
                      static_cast<size_t>(src_node)) *
                         static_cast<size_t>(nms) +
                     static_cast<size_t>(m)) *
                    static_cast<size_t>(src_H_cap);
                const float *b0 =
                    src_ring +
                    (base + static_cast<size_t>(slot0)) * static_cast<size_t>(W);
                const float *b1 =
                    src_ring +
                    (base + static_cast<size_t>(slot1)) * static_cast<size_t>(W);
#pragma omp simd
                for (int l = 0; l < W; ++l) {
                  cx0_m[l] += wgt * b0[l];
                  cx1_m[l] += wgt * b1[l];
                }
              }
            }
          }
        }

        for (int m = 0; m < nms; ++m) {
          tvb::cfun_post<W>(
              cfun_id,
              cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W),
              cfp);
          tvb::cfun_post<W>(
              cfun_id,
              cx1_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W),
              cfp);
        }

        for (int mt = 0; mt < nmt; ++mt) {
          float acc0[W], acc1[W];
          for (int l = 0; l < W; ++l) {
            acc0[l] = 0.0f;
            acc1[l] = 0.0f;
          }
          for (int m = 0; m < nms; ++m) {
            const float mm =
                p.mode_map[static_cast<size_t>(m) * static_cast<size_t>(nmt) +
                           static_cast<size_t>(mt)];
            const float *cx0_m =
                cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
            const float *cx1_m =
                cx1_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              acc0[l] += cx0_m[l] * mm;
              acc1[l] += cx1_m[l] * mm;
            }
          }
          const size_t el_off =
              (static_cast<size_t>(j) * static_cast<size_t>(nmt) +
               static_cast<size_t>(mt)) *
              static_cast<size_t>(W);
          if (roi_rows) {
            float *dst0 = roi_c_buf_.data() + el_off;
            float *dst1 = roi_c2_buf_.data() + el_off;
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              const float sc =
                  pw.scale[static_cast<size_t>(l)] * ch.target_scale;
              dst0[l] = sc * acc0[l];
              dst1[l] = sc * acc1[l];
            }
          } else {
            float *dst0 = out0 + el_off;
            float *dst1 = out1 + el_off;
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              const float sc =
                  pw.scale[static_cast<size_t>(l)] * ch.target_scale;
              dst0[l] += sc * acc0[l];
              dst1[l] += sc * acc1[l];
            }
          }
        }
      }

      if (roi_rows) {
        scatter_roi_rows_add_w<W>(nn_tgt, nmt, tgt.region_mapping,
                                  roi_c_buf_.data(), out0);
        scatter_roi_rows_add_w<W>(nn_tgt, nmt, tgt.region_mapping,
                                  roi_c2_buf_.data(), out1);
      }
    }
  }

  // ------------------------- Projection Helpers (W-wide) ------------------

  struct SweepProjContext {
    const CompiledProjection &p;
    const ProjWork &pw;
    const CompiledSubnet &src;
    const CompiledSubnet &tgt;
    const float *src_ring = nullptr;
    const float *src_xi = nullptr;
    const float *src_xi_roi = nullptr;
    const float *tgt_x = nullptr;
    uint64_t t_abs_cur = 0u;
    bool stage2 = false;
    bool interp = false;
    bool has_delay_interp = false;
    bool src_is_roi = false;
    bool roi_rows = false;
    uint32_t src_H_cap = 1u;
    uint64_t Hm1 = 0u;
    uint32_t Ksrc = 1u;
    int n_rows = 0;
    int n_src_ring = 0;
    int nn_tgt = 0;
    int nms = 1;
    int nmt = 1;
    ScientificProfile profile = ScientificProfile::ClassicCompat;
  };

  static void read_src_w(const SweepProjContext &ctx, int src_node, int m,
                         int raw_sv, int hslot, uint32_t d, float *dst_w) {
    if (ctx.stage2 && d == 0u) {
      const float *ptr =
          ctx.src_is_roi
              ? (ctx.src_xi_roi +
                 ((static_cast<size_t>(hslot) *
                       static_cast<size_t>(ctx.n_src_ring) +
                   static_cast<size_t>(src_node)) *
                      static_cast<size_t>(ctx.nms) +
                  static_cast<size_t>(m)) *
                     static_cast<size_t>(W))
              : (ctx.src_xi +
                 ((static_cast<size_t>(raw_sv) *
                       static_cast<size_t>(ctx.src.n_nodes) +
                   static_cast<size_t>(src_node)) *
                      static_cast<size_t>(ctx.nms) +
                  static_cast<size_t>(m)) *
                     static_cast<size_t>(W));
      for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
      return;
    }

    const size_t base =
        ((static_cast<size_t>(hslot) * static_cast<size_t>(ctx.n_src_ring) +
          static_cast<size_t>(src_node)) *
             static_cast<size_t>(ctx.nms) +
         static_cast<size_t>(m)) *
        static_cast<size_t>(ctx.src_H_cap);
    if (ctx.interp) {
      const proj_detail::InterpRingSlots sl =
          proj_detail::resolve_ring_slots_interp(ctx.Ksrc, ctx.t_abs_cur,
                                                 ctx.Hm1, d);
      const float alpha = static_cast<float>(sl.alpha);
      const float *b0 =
          ctx.src_ring + (base + static_cast<size_t>(sl.s0)) *
                             static_cast<size_t>(W);
      const float *b1 =
          ctx.src_ring + (base + static_cast<size_t>(sl.s1)) *
                             static_cast<size_t>(W);
#pragma omp simd
      for (int l = 0; l < W; ++l) dst_w[l] = b0[l] + alpha * (b1[l] - b0[l]);
      return;
    }
    const uint32_t slot = proj_detail::resolve_ring_slot_noninterp(
        ctx.profile, ctx.stage2, ctx.p.is_intra, ctx.Ksrc, ctx.t_abs_cur,
        ctx.Hm1, d);
    const float *ptr =
        ctx.src_ring + (base + static_cast<size_t>(slot)) *
                           static_cast<size_t>(W);
    for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
  }

  static void read_src_edge_w(const SweepProjContext &ctx, int src_node, int m,
                              int raw_sv, int hslot, int nz, float *dst_w) {
    if (!ctx.has_delay_interp && !ctx.pw.has_cv_override) {
      read_src_w(ctx, src_node, m, raw_sv, hslot,
                 static_cast<uint32_t>(ctx.p.idelays[static_cast<size_t>(nz)]),
                 dst_w);
      return;
    }
    if (!ctx.has_delay_interp && ctx.pw.has_cv_override) {
      float tmp[W];
      const uint32_t *d_ptr = ctx.pw.idelays_w.data() +
                              static_cast<size_t>(nz) * static_cast<size_t>(W);
      for (int l = 0; l < W; ++l) {
        read_src_w(ctx, src_node, m, raw_sv, hslot, d_ptr[l], tmp);
        dst_w[l] = tmp[l];
      }
      return;
    }
    if (!ctx.pw.has_cv_override && ctx.p.cv <= 0.0f) {
      read_src_w(ctx, src_node, m, raw_sv, hslot,
                 static_cast<uint32_t>(ctx.p.idelays[static_cast<size_t>(nz)]),
                 dst_w);
      return;
    }
    const double len =
        static_cast<double>(ctx.p.lengths[static_cast<size_t>(nz)]);
    const uint32_t d_fallback =
        (static_cast<size_t>(nz) < ctx.p.idelays.size())
            ? static_cast<uint32_t>(ctx.p.idelays[static_cast<size_t>(nz)])
            : 0u;
    for (int l = 0; l < W; ++l) {
      const double cv_l =
          static_cast<double>(ctx.pw.cv_w[static_cast<size_t>(l)]);
      if (cv_l <= 0.0) {
        float tap_w[W];
        read_src_w(ctx, src_node, m, raw_sv, hslot, d_fallback, tap_w);
        dst_w[l] = tap_w[l];
        continue;
      }
      dst_w[l] = proj_detail::sample_delay_interp_f32(
          ctx.p.delay_interp, len, cv_l, ctx.src.dt, [&](uint32_t dc) {
            float tap_w[W];
            read_src_w(ctx, src_node, m, raw_sv, hslot, dc, tap_w);
            return tap_w[l];
          });
    }
  }

  void apply_presigmoidal_classic_dynamic_w(const SweepProjContext &ctx,
                                            const CompiledChannel &ch,
                                            float *tgt_c, float *out) {
    const int N = ctx.n_rows;
    const float *cfp = ctx.pw.cfp.data();
    float tmp0[W], tmp1[W];
    ps_theta_col_buf_.resize(static_cast<size_t>(N) *
                             static_cast<size_t>(ctx.nms));
    ps_c0_buf_.resize(static_cast<size_t>(N) * static_cast<size_t>(ctx.nms));
    diag_ps_buf_.resize(static_cast<size_t>(N));

    for (int l = 0; l < W; ++l) {
      const double H = static_cast<double>(cfp[0 * W + l]);
      const double Q = static_cast<double>(cfp[1 * W + l]);
      const double G = static_cast<double>(cfp[2 * W + l]);
      const double P = static_cast<double>(cfp[3 * W + l]);
      const bool globalT = (cfp[5 * W + l] != 0.0f);

      if (globalT) {
        std::fill(ps_theta_col_buf_.begin(), ps_theta_col_buf_.end(), 0.0f);
        for (int j = 0; j < N; ++j) {
          const int i0 = ctx.p.indptr[static_cast<size_t>(j)];
          const int i1 = ctx.p.indptr[static_cast<size_t>(j + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            if (ctx.p.indices[static_cast<size_t>(nz)] == 0) {
              for (int m = 0; m < ctx.nms; ++m) {
                read_src_edge_w(ctx, 0, m, ch.src_cvars[1],
                                ch.hist_cvar_slots[1], nz, tmp1);
                ps_theta_col_buf_[static_cast<size_t>(j) *
                                      static_cast<size_t>(ctx.nms) +
                                  static_cast<size_t>(m)] = tmp1[l];
              }
              break;
            }
          }
        }
      }

      std::fill(ps_c0_buf_.begin(), ps_c0_buf_.end(), 0.0f);
      for (int k = 0; k < N; ++k) {
        if (globalT) {
          const double thr0 = static_cast<double>(
              ps_theta_col_buf_[static_cast<size_t>(k) *
                                static_cast<size_t>(ctx.nms)]);
          diag_ps_buf_[static_cast<size_t>(k)] =
              static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
        } else {
          diag_ps_buf_[static_cast<size_t>(k)] = static_cast<float>(H * Q);
        }
      }

      for (int i = 0; i < N; ++i) {
        const int i0 = ctx.p.indptr[static_cast<size_t>(i)];
        const int i1 = ctx.p.indptr[static_cast<size_t>(i + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const int j = ctx.p.indices[static_cast<size_t>(nz)];
          const float w = ctx.p.weights[static_cast<size_t>(nz)];
          for (int m = 0; m < ctx.nms; ++m) {
            read_src_edge_w(ctx, j, m, ch.src_cvars[0], ch.hist_cvar_slots[0],
                            nz, tmp0);
            const double x0 = static_cast<double>(tmp0[l]);
            double thr = 0.0;
            if (globalT) {
              thr = static_cast<double>(
                  ps_theta_col_buf_[static_cast<size_t>(j) *
                                        static_cast<size_t>(ctx.nms) +
                                    static_cast<size_t>(m)]);
            } else {
              read_src_edge_w(ctx, j, m, ch.src_cvars[1], ch.hist_cvar_slots[1],
                              nz, tmp1);
              thr = static_cast<double>(tmp1[l]);
            }
            const float a_ij =
                static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
            ps_c0_buf_[static_cast<size_t>(j) * static_cast<size_t>(ctx.nms) +
                       static_cast<size_t>(m)] += w * a_ij;
            if (i == j && m == 0) {
              diag_ps_buf_[static_cast<size_t>(i)] = a_ij;
            }
          }
        }
      }

      if (globalT && N > 0) {
        double sum_a = 0.0;
        for (int k = 0; k < N; ++k) {
          sum_a += static_cast<double>(diag_ps_buf_[static_cast<size_t>(k)]);
        }
        std::fill(diag_ps_buf_.begin(), diag_ps_buf_.end(),
                  static_cast<float>(sum_a / static_cast<double>(N)));
      }

      const float c_scale =
          ctx.pw.scale[static_cast<size_t>(l)] * ch.target_scale;
      if (ctx.roi_rows) {
        roi_c_scalar_buf_.resize(static_cast<size_t>(N) *
                                 static_cast<size_t>(ctx.nmt));
        for (int r = 0; r < N; ++r) {
          proj_detail::scatter_mode_mapped_row_f32(
              r, ctx.nms, ctx.nmt,
              ps_c0_buf_.data() +
                  static_cast<size_t>(r) * static_cast<size_t>(ctx.nms),
              ctx.p.mode_map.data(), c_scale, /*roi_rows=*/true,
              roi_c_scalar_buf_.data(), nullptr);
        }
        for (int v = 0; v < ctx.nn_tgt; ++v) {
          const int r = ctx.tgt.region_mapping[static_cast<size_t>(v)];
          for (int mt = 0; mt < ctx.nmt; ++mt) {
            out[(static_cast<size_t>(v) * static_cast<size_t>(ctx.nmt) +
                 static_cast<size_t>(mt)) *
                    static_cast<size_t>(W) +
                static_cast<size_t>(l)] +=
                roi_c_scalar_buf_[static_cast<size_t>(r) *
                                      static_cast<size_t>(ctx.nmt) +
                                  static_cast<size_t>(mt)];
          }
        }
      } else {
        for (int r = 0; r < N; ++r) {
          for (int mt = 0; mt < ctx.nmt; ++mt) {
            float acc = 0.0f;
            for (int m = 0; m < ctx.nms; ++m) {
              acc += ps_c0_buf_[static_cast<size_t>(r) *
                                    static_cast<size_t>(ctx.nms) +
                                static_cast<size_t>(m)] *
                     ctx.p.mode_map[static_cast<size_t>(m) *
                                        static_cast<size_t>(ctx.nmt) +
                                    static_cast<size_t>(mt)];
            }
            out[(static_cast<size_t>(r) * static_cast<size_t>(ctx.nmt) +
                 static_cast<size_t>(mt)) *
                    static_cast<size_t>(W) +
                static_cast<size_t>(l)] += c_scale * acc;
          }
        }
      }

      if (ctx.tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
        float *out_c1 = tgt_c + static_cast<size_t>(ctx.nn_tgt) *
                                    static_cast<size_t>(ctx.nmt) *
                                    static_cast<size_t>(W);
        const int limit = ctx.roi_rows ? ctx.nn_tgt : N;
        for (int idx = 0; idx < limit; ++idx) {
          const int r =
              ctx.roi_rows ? ctx.tgt.region_mapping[static_cast<size_t>(idx)]
                           : idx;
          const float v1 = c_scale * diag_ps_buf_[static_cast<size_t>(r)];
          for (int mt = 0; mt < ctx.nmt; ++mt) {
            out_c1[(static_cast<size_t>(idx) * static_cast<size_t>(ctx.nmt) +
                    static_cast<size_t>(mt)) *
                       static_cast<size_t>(W) +
                   static_cast<size_t>(l)] += v1;
          }
        }
      }
    }
  }

  void compute_mosaic_global_threshold_w(const SweepProjContext &ctx,
                                         const CompiledChannel &ch) {
    gthr_buf_.assign(static_cast<size_t>(ctx.nms) * static_cast<size_t>(W),
                     0.0f);
    const int nnz_total = ctx.p.indptr.empty() ? 0 : ctx.p.indptr.back();
    if (nnz_total <= 0) return;
    float tmp_w[W];
    for (int nz = 0; nz < nnz_total; ++nz) {
      const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
      for (int m = 0; m < ctx.nms; ++m) {
        read_src_edge_w(ctx, src_node, m, ch.src_cvars[1],
                        ch.hist_cvar_slots[1], nz, tmp_w);
        float *gt = gthr_buf_.data() +
                    static_cast<size_t>(m) * static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) gt[l] += tmp_w[l];
      }
    }
    const float inv = 1.0f / static_cast<float>(nnz_total);
    for (float &v : gthr_buf_) v *= inv;
  }

  void apply_fast_nearest_1d_w(const SweepProjContext &ctx,
                               const CompiledChannel &ch, float *out) {
    const int cfun_id = static_cast<int>(ctx.p.coupling_kind);
    const float *cfp = ctx.pw.cfp.data();
    const float *sbuf =
        ctx.src_ring + static_cast<size_t>(ch.hist_cvar_slots[0]) *
                           static_cast<size_t>(ctx.n_src_ring) *
                           static_cast<size_t>(ctx.src_H_cap) *
                           static_cast<size_t>(W);
    float ts_scale[W];
    const float common_ts = ch.target_scale * ctx.p.mode_map[0];
    for (int l = 0; l < W; ++l) {
      ts_scale[l] = ctx.pw.scale[static_cast<size_t>(l)] * common_ts;
    }
    if (ctx.roi_rows) {
      roi_c_buf_.resize(static_cast<size_t>(ctx.n_rows) *
                        static_cast<size_t>(W));
    }
    for (int j = 0; j < ctx.n_rows; ++j) {
      float cx[W];
      for (int l = 0; l < W; ++l) cx[l] = 0.0f;
      const int i0 = ctx.p.indptr[static_cast<size_t>(j)];
      const int i1 = ctx.p.indptr[static_cast<size_t>(j + 1)];
      if (ctx.tgt.effective_compensated_f32 && (i1 - i0) > 32) {
        tvb::math::KahanAccumulatorF32 kx[W];
        for (int nz = i0; nz < i1; ++nz) {
          const uint32_t slot = static_cast<uint32_t>(
              (ctx.t_abs_cur - 1u -
               static_cast<uint64_t>(ctx.p.idelays[static_cast<size_t>(nz)])) &
              ctx.Hm1);
          const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
          const float wgt = ctx.p.weights[static_cast<size_t>(nz)];
          const float *b =
              sbuf + (static_cast<size_t>(src_node) *
                          static_cast<size_t>(ctx.src_H_cap) +
                      static_cast<size_t>(slot)) *
                         static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) kx[l].add(wgt * b[l]);
        }
        for (int l = 0; l < W; ++l) cx[l] = kx[l].value();
      } else {
        for (int nz = i0; nz < i1; ++nz) {
          const uint32_t slot = static_cast<uint32_t>(
              (ctx.t_abs_cur - 1u -
               static_cast<uint64_t>(ctx.p.idelays[static_cast<size_t>(nz)])) &
              ctx.Hm1);
          const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
          const float wgt = ctx.p.weights[static_cast<size_t>(nz)];
          const float *b =
              sbuf + (static_cast<size_t>(src_node) *
                          static_cast<size_t>(ctx.src_H_cap) +
                      static_cast<size_t>(slot)) *
                         static_cast<size_t>(W);
#pragma omp simd
          for (int l = 0; l < W; ++l) cx[l] += wgt * b[l];
        }
      }
      tvb::cfun_post<W>(cfun_id, cx, cfp);
      if (ctx.roi_rows) {
        float *dst = roi_c_buf_.data() +
                     static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
        for (int l = 0; l < W; ++l) dst[l] = ts_scale[l] * cx[l];
      } else {
        float *dst = out + static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
        for (int l = 0; l < W; ++l) dst[l] += ts_scale[l] * cx[l];
      }
    }
    if (ctx.roi_rows) {
      scatter_roi_rows_add_w<W>(ctx.nn_tgt, 1, ctx.tgt.region_mapping,
                                roi_c_buf_.data(), out);
    }
  }

  void apply_general_channel_w(const SweepProjContext &ctx,
                               const CompiledChannel &ch, bool any_gT,
                               float *out) {
    const int cfun_id = static_cast<int>(ctx.p.coupling_kind);
    const float *cfp = ctx.pw.cfp.data();
    const size_t n_scv = ch.src_cvars.size();
    const size_t n_v = std::max<size_t>(n_scv, 2u);
    if (xi_tgt_buf_.size() <
        static_cast<size_t>(ctx.nmt) * static_cast<size_t>(W)) {
      xi_tgt_buf_.resize(static_cast<size_t>(ctx.nmt) *
                         static_cast<size_t>(W));
    }
    if (cx_buf_.size() <
        static_cast<size_t>(ctx.nms) * static_cast<size_t>(W)) {
      cx_buf_.resize(static_cast<size_t>(ctx.nms) * static_cast<size_t>(W));
    }
    if (v_buf_.size() < n_v * static_cast<size_t>(W)) {
      v_buf_.resize(n_v * static_cast<size_t>(W));
    }

    const bool tgt_state_is_roi =
        (ctx.p.has_pre && ctx.p.tgt_state_space == SpaceKind::RoiPooled);
    if (tgt_state_is_roi) {
      tgt_x_roi_buf_.resize(static_cast<size_t>(ctx.tgt.n_rois) *
                            static_cast<size_t>(ctx.nmt) *
                            static_cast<size_t>(W));
      pool_svar_to_roi_w(static_cast<size_t>(ctx.p.tgt_subnet), ctx.tgt_x,
                         ch.tgt_state_cvar, tgt_x_roi_buf_.data());
    }
    if (ctx.roi_rows) {
      roi_c_buf_.resize(static_cast<size_t>(ctx.n_rows) *
                        static_cast<size_t>(ctx.nmt) * static_cast<size_t>(W));
    }

    for (int j = 0; j < ctx.n_rows; ++j) {
      if (ctx.p.has_pre) {
        const size_t nmtw =
            static_cast<size_t>(ctx.nmt) * static_cast<size_t>(W);
        const float *src_xi_row =
            tgt_state_is_roi
                ? (tgt_x_roi_buf_.data() + static_cast<size_t>(j) * nmtw)
                : (ctx.tgt_x +
                   (static_cast<size_t>(ch.tgt_state_cvar) *
                        static_cast<size_t>(ctx.nn_tgt) +
                    static_cast<size_t>(j)) *
                       nmtw);
        std::copy(src_xi_row, src_xi_row + nmtw, xi_tgt_buf_.begin());
      }
      const size_t nms_w =
          static_cast<size_t>(ctx.nms) * static_cast<size_t>(W);
      std::fill_n(cx_buf_.data(), nms_w, 0.0f);

      const int i0 = ctx.p.indptr[static_cast<size_t>(j)];
      const int i1 = ctx.p.indptr[static_cast<size_t>(j + 1)];
      const bool use_kahan =
          ctx.tgt.effective_compensated_f32 && ((i1 - i0) > 32);
      if (use_kahan) {
        kahan_cx0_buf_.resize(nms_w);
        for (auto &ka : kahan_cx0_buf_) ka.reset();
      }

      for (int nz = i0; nz < i1; ++nz) {
        const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
        const float wgt = ctx.p.weights[static_cast<size_t>(nz)];
        for (int m = 0; m < ctx.nms; ++m) {
          std::fill_n(v_buf_.data(), n_v * static_cast<size_t>(W), 0.0f);
          for (size_t cv = 0; cv < n_scv; ++cv) {
            read_src_edge_w(ctx, src_node, m, ch.src_cvars[cv],
                            ch.hist_cvar_slots[cv], nz,
                            v_buf_.data() + cv * static_cast<size_t>(W));
          }
          if (ctx.p.has_pre) {
            if (any_gT) {
              for (int l = 0; l < W; ++l) {
                if (cfp[5 * W + l] != 0.0f) {
                  v_buf_[static_cast<size_t>(W) + static_cast<size_t>(l)] =
                      gthr_buf_[static_cast<size_t>(m) *
                                    static_cast<size_t>(W) +
                                static_cast<size_t>(l)];
                }
              }
            }
            const int xi_m = (m < ctx.nmt) ? m : 0;
            tvb::cfun_pre<W>(
                cfun_id, v_buf_.data(), cfp,
                xi_tgt_buf_.data() +
                    static_cast<size_t>(xi_m) * static_cast<size_t>(W));
            if (use_kahan) {
              auto *kx_m = kahan_cx0_buf_.data() +
                           static_cast<size_t>(m) * static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) {
                kx_m[l].add(wgt * v_buf_[static_cast<size_t>(l)]);
              }
            } else {
              float *cx_m = cx_buf_.data() +
                            static_cast<size_t>(m) * static_cast<size_t>(W);
#pragma omp simd
              for (int l = 0; l < W; ++l) {
                cx_m[l] += wgt * v_buf_[static_cast<size_t>(l)];
              }
            }
          } else if (use_kahan) {
            auto *kx_m = kahan_cx0_buf_.data() +
                         static_cast<size_t>(m) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              float acc = 0.0f;
              for (size_t cv = 0; cv < n_scv; ++cv) {
                acc += v_buf_[cv * static_cast<size_t>(W) +
                              static_cast<size_t>(l)];
              }
              kx_m[l].add(wgt * acc);
            }
          } else {
            float *cx_m = cx_buf_.data() +
                          static_cast<size_t>(m) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              float acc = 0.0f;
              for (size_t cv = 0; cv < n_scv; ++cv) {
                acc += v_buf_[cv * static_cast<size_t>(W) +
                              static_cast<size_t>(l)];
              }
              cx_m[l] += wgt * acc;
            }
          }
        }
      }
      if (use_kahan) {
        for (size_t idx = 0; idx < nms_w; ++idx) {
          cx_buf_[idx] = kahan_cx0_buf_[idx].value();
        }
      }

      for (int m = 0; m < ctx.nms; ++m) {
        tvb::cfun_post<W>(
            cfun_id,
            cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W),
            cfp);
      }

      for (int mt = 0; mt < ctx.nmt; ++mt) {
        float acc_w[W];
        for (int l = 0; l < W; ++l) acc_w[l] = 0.0f;
        for (int m = 0; m < ctx.nms; ++m) {
          const float mm =
              ctx.p.mode_map[static_cast<size_t>(m) *
                                 static_cast<size_t>(ctx.nmt) +
                             static_cast<size_t>(mt)];
          const float *cx_m =
              cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
#pragma omp simd
          for (int l = 0; l < W; ++l) acc_w[l] += cx_m[l] * mm;
        }
        if (ctx.roi_rows) {
          float *dst = roi_c_buf_.data() +
                       (static_cast<size_t>(j) * static_cast<size_t>(ctx.nmt) +
                        static_cast<size_t>(mt)) *
                           static_cast<size_t>(W);
#pragma omp simd
          for (int l = 0; l < W; ++l) {
            dst[l] = ctx.pw.scale[static_cast<size_t>(l)] * ch.target_scale *
                     acc_w[l];
          }
        } else {
          float *dst = out +
                       (static_cast<size_t>(j) * static_cast<size_t>(ctx.nmt) +
                        static_cast<size_t>(mt)) *
                           static_cast<size_t>(W);
#pragma omp simd
          for (int l = 0; l < W; ++l) {
            dst[l] += ctx.pw.scale[static_cast<size_t>(l)] * ch.target_scale *
                      acc_w[l];
          }
        }
      }
    }

    if (ctx.roi_rows) {
      scatter_roi_rows_add_w<W>(ctx.nn_tgt, ctx.nmt, ctx.tgt.region_mapping,
                                roi_c_buf_.data(), out);
    }
  }

  void apply_projection(size_t pi, uint64_t t_abs_cur, bool stage2,
                        bool write_post_c = false) {
    const CompiledProjection &p = net_.projections[pi];
    const ProjWork &pw = projs_[pi];
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net_.subnets[src_i];
    const CompiledSubnet &tgt = net_.subnets[tgt_i];
    const SubnetWork &src_w = subnets_[src_i];
    SubnetWork &tgt_w = subnets_[tgt_i];

    const uint32_t src_H_cap =
        pre_.eff_H_cap.empty() ? src.H_cap : pre_.eff_H_cap[src_i];
    const bool src_is_roi = (src.hist_space == SpaceKind::RoiPooled);
    if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
      const size_t roi_mw = static_cast<size_t>(src.hist_n_nodes) *
                            static_cast<size_t>(src.n_modes) *
                            static_cast<size_t>(W);
      src_xi_roi_buf_.resize(src.hist_cvars.size() * roi_mw);
      for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
        pool_svar_to_roi_w(src_i, src_w.xi.data(), src.hist_cvars[c],
                           src_xi_roi_buf_.data() + c * roi_mw);
      }
    }

    const SweepProjContext ctx{
        p,
        pw,
        src,
        tgt,
        src_w.ring.data(),
        src_w.xi.data(),
        src_xi_roi_buf_.data(),
        stage2 ? tgt_w.xi.data() : tgt_w.x.data(),
        t_abs_cur,
        stage2,
        (!stage2) && (src.K > 1u) && (!p.is_intra),
        (p.delay_interp != DelayInterp::Nearest && !p.lengths.empty() &&
         src.dt > 0.0),
        src_is_roi,
        (p.csr_row_space == SpaceKind::RoiPooled),
        src_H_cap,
        static_cast<uint64_t>(src_H_cap - 1u),
        src.K,
        p.n_csr_rows,
        src.hist_n_nodes,
        tgt.n_nodes,
        src.n_modes,
        tgt.n_modes,
        net_.profile,
    };

    float *tgt_c = write_post_c ? tgt_w.post_c.data() : tgt_w.c.data();
    const float *cfp = pw.cfp.data();

    for (const CompiledChannel &ch : p.channels) {
      float *out = tgt_c + static_cast<size_t>(ch.tgt_cvar) *
                               static_cast<size_t>(ctx.nn_tgt) *
                               static_cast<size_t>(ctx.nmt) *
                               static_cast<size_t>(W);
      const size_t n_scv = ch.src_cvars.size();

      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        apply_presigmoidal_classic_dynamic_w(ctx, ch, tgt_c, out);
        continue;
      }

      const bool is_ps_mosaic_dyn =
          (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
      bool any_gT = false;
      if (is_ps_mosaic_dyn && n_scv >= 2u) {
        for (int l = 0; l < W; ++l) {
          if (cfp[5 * W + l] != 0.0f) {
            any_gT = true;
            break;
          }
        }
      }
      if (any_gT) {
        compute_mosaic_global_threshold_w(ctx, ch);
      }

      if (!stage2 && !pw.has_cv_override && !ctx.has_delay_interp &&
          ctx.nms == 1 && ctx.nmt == 1 && !p.has_pre && n_scv == 1u &&
          ctx.Ksrc == 1u) {
        apply_fast_nearest_1d_w(ctx, ch, out);
        continue;
      }

      apply_general_channel_w(ctx, ch, any_gT, out);
    }
  }

  void integrate_subnet_once_per_step(size_t s, uint64_t subnet_local_step,
                                      uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    const float dt = sn.dt_f32;
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    const size_t n = sw.x.size();
    float *x = sw.x.data();
    float *dx = sw.dx.data();
    float *xi = sw.xi.data();
    float *dxi = sw.dxi.data();

    const bool has_sd =
        compute_state_deriv_stimuli(s, sw.subnet_step, stim_step_cur);
    const float *sd = has_sd ? sw.stim_dx.data() : nullptr;

    const float *nz = nullptr;
    if (sw.noise_active) {
      generate_subnet_noise(s, x, subnet_local_step);
      nz = sw.noise_buf.data();
    }

    const bool comp_f32 = sn.effective_compensated_f32;
    float *comp = comp_f32 ? sw.x_comp.data() : nullptr;

    switch (sn.integrator) {
      case IntegratorKind::Euler:
      case IntegratorKind::EulerStochastic: {
        eval_dfun(s, dx, x);
        sweep_run_euler_commit(sn, n, nmw, comp_f32, dt, x, comp, dx, sd, nz);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Heun:
      case IntegratorKind::HeunStochastic: {
        eval_dfun(s, dx, x);
        sweep_run_stage1_predictor(sn, n, nmw, comp_f32, dt, x, comp, xi, dx,
                                   sd, nz);
        apply_constraints(s, xi);
        eval_dfun(s, dxi, xi);
        sweep_run_heun_corrector(sn, n, nmw, comp_f32, dt, x, comp, dx, dxi, sd,
                                 nz);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::RK4: {
        const float dt2 = 0.5f * dt;
        float *k2 = sw.rk_k2.data();
        float *k3 = sw.rk_k3.data();
        float *k4 = sw.rk_k4.data();

        eval_dfun(s, dx, x);
        sweep_rk4_predict_stage(sn, n, nmw, comp_f32, dt2, x, comp, dx, xi);
        apply_constraints(s, xi);

        eval_dfun(s, k2, xi);
        sweep_rk4_predict_stage(sn, n, nmw, comp_f32, dt2, x, comp, k2, xi);
        apply_constraints(s, xi);

        eval_dfun(s, k3, xi);
        sweep_rk4_predict_stage(sn, n, nmw, comp_f32, dt, x, comp, k3, xi);
        apply_constraints(s, xi);

        eval_dfun(s, k4, xi);
        sweep_rk4_commit_stage(sn, n, nmw, comp_f32, dt, dx, k2, k3, k4, sd, x,
                               comp);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Identity:
      case IntegratorKind::IdentityStochastic: {
        eval_dfun(s, dx, x);
        sweep_for_int_ranges(
            sn, n, nmw,
            [&](size_t beg, size_t end) {
              sweep_dispatch_comp_sd_nz(
                  false, sd, nz, [&](auto, auto sd_tag, auto nz_tag) {
                    sweep_identity_assign_range<decltype(sd_tag)::value,
                                                decltype(nz_tag)::value>(
                        beg, end, x, comp, dx, sd, nz);
                  });
            },
            [](size_t, size_t) {});
        apply_constraints(s, x);
        break;
      }
    }
  }

  void record_subnet_nonfinite(size_t s) {
    const auto &x = subnets_[s].x;
    const size_t n = x.size();
    int any_bad = 0;
    for (size_t k = 0; k < n; ++k) {
      if (!std::isfinite(x[k])) {
        any_bad = 1;
        break;
      }
    }
    if (any_bad == 0) return;
    for (size_t k = 0; k < n; k += static_cast<size_t>(W)) {
      for (int l = 0; l < W; ++l) {
        if (!std::isfinite(x[k + static_cast<size_t>(l)])) {
          lane_nonfinite_[static_cast<size_t>(l)] = 1u;
        }
      }
    }
  }

  void step_once_per_step(uint64_t t_abs_cur, uint64_t stim_step_cur) {
    const size_t n_sn = net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      apply_projection(pi, t_abs_cur, /*stage2=*/false, /*write_post_c=*/false);
    }
    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      if (pre_.has_pre_step_afferent_mon) {
        std::copy(subnets_[s].c.begin(), subnets_[s].c.end(),
                  subnets_[s].pre_step_c.begin());
      }
      const CompiledSubnet &sn = net_.subnets[s];
      if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
        const uint64_t subnet_local_step = t1 / static_cast<uint64_t>(sn.K);
        integrate_subnet_once_per_step(s, subnet_local_step, stim_step_cur);
        record_subnet_nonfinite(s);
        ++subnets_[s].subnet_step;
        const uint32_t h_cap =
            pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
        const uint32_t slot = static_cast<uint32_t>(
            (subnets_[s].subnet_step - 1u) &
            static_cast<uint64_t>(h_cap - 1u));
        push_state_to_ring(s, slot);
      } else if (net_.profile == ScientificProfile::MosaicLegacy &&
                 sn.K > 1u && subnets_[s].noise_active &&
                 pre_.subnet_eff_rng_kind[s] == RngKind::NumPyMT19937) {
        // Multi-dt Rule 11 (MosaicLegacy): draw and discard normals on off-ticks
        // so NumPyMT19937 advances on every master tick just like v1.
        const size_t n_discard =
            static_cast<size_t>(sn.n_int_svar) *
            static_cast<size_t>(sn.n_nodes) *
            static_cast<size_t>(sn.n_modes);
        for (int l = 0; l < W; ++l) {
          auto &mt = subnets_[s].mt_lanes[static_cast<size_t>(l)];
          for (size_t k = 0; k < n_discard; ++k) {
            (void)mt.next_gauss();
          }
        }
      }
    }
  }

  void step_per_stage(uint64_t t_abs_cur, uint64_t stim_step_cur) {
    const size_t n_sn = net_.subnets.size();
    has_sd_buf_.assign(n_sn, 0u);
    const uint64_t t1 = t_abs_cur + 1u;

    // Stage 1
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      apply_projection(pi, t_abs_cur, /*stage2=*/false, /*write_post_c=*/false);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      if (pre_.has_pre_step_afferent_mon) {
        std::copy(subnets_[s].c.begin(), subnets_[s].c.end(),
                  subnets_[s].pre_step_c.begin());
      }
      const CompiledSubnet &sn = net_.subnets[s];
      SubnetWork &sw = subnets_[s];
      const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                         static_cast<size_t>(sn.n_modes) *
                         static_cast<size_t>(W);
      const size_t n = sw.x.size();
      const float *x = sw.x.data();
      float *dx = sw.dx.data();
      float *xi = sw.xi.data();

      const bool sd_flag =
          compute_state_deriv_stimuli(s, sw.subnet_step, stim_step_cur);
      has_sd_buf_[s] = sd_flag ? 1u : 0u;
      const float *sd = sd_flag ? sw.stim_dx.data() : nullptr;

      const float *nz = nullptr;
      if (sw.noise_active) {
        generate_subnet_noise(s, x, t1);
        nz = sw.noise_buf.data();
      }

      eval_dfun(s, dx, x);
      const bool comp_f32 = sn.effective_compensated_f32;
      const float *comp = comp_f32 ? sw.x_comp.data() : nullptr;
      sweep_run_stage1_predictor(sn, n, nmw, comp_f32, sn.dt_f32, x, comp, xi,
                                 dx, sd, nz);
      apply_constraints(s, xi);
    }

    // Stage 2
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      apply_projection(pi, t_abs_cur, /*stage2=*/true, /*write_post_c=*/false);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      const CompiledSubnet &sn = net_.subnets[s];
      SubnetWork &sw = subnets_[s];
      const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                         static_cast<size_t>(sn.n_modes) *
                         static_cast<size_t>(W);
      const size_t n = sw.x.size();
      float *x = sw.x.data();
      const float *dx = sw.dx.data();
      const float *xi = sw.xi.data();
      float *dxi = sw.dxi.data();
      const float *sd = has_sd_buf_[s] ? sw.stim_dx.data() : nullptr;
      const float *nz = sw.noise_active ? sw.noise_buf.data() : nullptr;

      const bool comp_f32 = sn.effective_compensated_f32;
      float *comp = comp_f32 ? sw.x_comp.data() : nullptr;

      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        eval_dfun(s, dxi, xi);
        sweep_run_heun_corrector(sn, n, nmw, comp_f32, sn.dt_f32, x, comp, dx,
                                 dxi, sd, nz);
        apply_constraints(s, x);
      } else if (comp_f32 &&
                 (sn.integrator == IntegratorKind::Euler ||
                  sn.integrator == IntegratorKind::EulerStochastic)) {
        sweep_run_euler_commit(sn, n, nmw, /*comp_f32=*/true, sn.dt_f32, x,
                               comp, dx, sd, nz);
        apply_constraints(s, x);
      } else {
        std::copy(xi, xi + n, x);
        if (comp_f32 &&
            (sn.integrator == IntegratorKind::Identity ||
             sn.integrator == IntegratorKind::IdentityStochastic)) {
          sweep_zero_identity_comp(sn, n, nmw, comp);
        }
      }
      record_subnet_nonfinite(s);

      ++sw.subnet_step;
      const uint32_t h_cap =
          pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
      const uint32_t slot = static_cast<uint32_t>(
          (sw.subnet_step - 1u) & static_cast<uint64_t>(h_cap - 1u));
      push_state_to_ring(s, slot);
    }
  }

  float eval_voi_mode_lane(size_t s, const VoiTerm &vt, int local_node,
                           int mode, int lane, bool read_from_xi = false) const {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t nm =
        static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
        static_cast<size_t>(mode);
    const float *x =
        (read_from_xi ? subnets_[s].xi : subnets_[s].x).data();
    const float va =
        x[(static_cast<size_t>(vt.a) * node_modes + nm) *
              static_cast<size_t>(W) +
          static_cast<size_t>(lane)];
    if (vt.op == VoiOp::Select) return va;
    const float vb =
        x[(static_cast<size_t>(vt.b) * node_modes + nm) *
              static_cast<size_t>(W) +
          static_cast<size_t>(lane)];
    return (vt.op == VoiOp::Sum) ? (va + vb) : (va - vb);
  }

  float observe_node_value_lane(size_t s, int voi_idx, int local_node,
                                ModeReduction red, int out_mode, int lane,
                                bool read_from_xi = false) const {
    const CompiledSubnet &sn = net_.subnets[s];
    const VoiTerm &vt = sn.voi_specs[static_cast<size_t>(voi_idx)];
    if (red == ModeReduction::Preserve) {
      return eval_voi_mode_lane(s, vt, local_node, out_mode, lane,
                                read_from_xi);
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += eval_voi_mode_lane(s, vt, local_node, m, lane, read_from_xi);
    }
    return sum;
  }

  float observe_cvar_value_lane(size_t s, int cvar_idx, int local_node,
                                ModeReduction red, int out_mode, bool post_step,
                                int lane) const {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *c =
        (post_step ? subnets_[s].post_c : subnets_[s].pre_step_c).data();
    const size_t base = static_cast<size_t>(cvar_idx) * node_modes +
                        static_cast<size_t>(local_node) *
                            static_cast<size_t>(sn.n_modes);
    if (red == ModeReduction::Preserve) {
      return c[(base + static_cast<size_t>(out_mode)) * static_cast<size_t>(W) +
               static_cast<size_t>(lane)];
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += c[(base + static_cast<size_t>(m)) * static_cast<size_t>(W) +
               static_cast<size_t>(lane)];
    }
    return sum;
  }

  void observe_monitor_sample_lane(const CompiledMonitor &cm, int lane,
                                   std::vector<float> &sample_out,
                                   bool read_from_xi = false) {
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
                  observe_cvar_value_lane(s, cvar_idx, j, cm.mode_reduction, om,
                                          cm.post_step, lane);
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
                  observe_cvar_value_lane(static_cast<size_t>(ge.subnet_idx),
                                          cvar_idx, ge.local_node,
                                          cm.mode_reduction, om, cm.post_step,
                                          lane);
            }
          }
        }
      }
      return;
    }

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
                  observe_node_value_lane(s, src_v, j, cm.mode_reduction, om,
                                          lane, read_from_xi);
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
                  observe_node_value_lane(static_cast<size_t>(ge.subnet_idx),
                                          src_v, ge.local_node,
                                          cm.mode_reduction, om, lane,
                                          read_from_xi);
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
              acc += static_cast<double>(observe_node_value_lane(
                  s, src_v, j, cm.mode_reduction, om, lane, read_from_xi));
            }
          } else {
            for (const GlobalGatherEntry &ge : cm.gather_map) {
              acc += static_cast<double>(observe_node_value_lane(
                  static_cast<size_t>(ge.subnet_idx), src_v, ge.local_node,
                  cm.mode_reduction, om, lane, read_from_xi));
            }
          }
          sample_out[static_cast<size_t>(vi) *
                         static_cast<size_t>(cm.n_out_modes) +
                     static_cast<size_t>(om)] = static_cast<float>(acc * inv_n);
        }
      }
      return;
    }

    // SpatialAverage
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
                observe_node_value_lane(s, src_v, j, cm.mode_reduction, om,
                                        lane, read_from_xi);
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
                observe_node_value_lane(static_cast<size_t>(ge.subnet_idx),
                                        src_v, ge.local_node, cm.mode_reduction,
                                        om, lane, read_from_xi);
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

  void step_monitors(uint64_t t_abs_cur, size_t base_row, int active_lanes,
                     SweepResult &result, bool read_from_xi = false) {
    if (plan_.monitors.empty()) return;

    if (pre_.has_post_step_afferent_mon) {
      for (size_t s = 0; s < net_.subnets.size(); ++s) {
        std::fill(subnets_[s].post_c.begin(), subnets_[s].post_c.end(), 0.0f);
      }
      for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
        apply_projection(pi, t_abs_cur + 1u, /*stage2=*/false,
                         /*write_post_c=*/true);
      }
    }

    const uint64_t t1 = t_abs_cur + 1u;
    const bool have_features = !pre_.unique_feature_names.empty();
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }

      // Skip observation for PointMon on non-emitting ticks.
      if (const auto *pm0 = std::get_if<PointMon>(&mon_engines_[mi][0])) {
        if (cm.istep > 1 &&
            ((pm0->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
          for (int l = 0; l < active_lanes; ++l) {
            tmp_drain_.times.clear();
            tmp_drain_.data.clear();
            tmp_drain_.n_emit = 0;
            record_monitor_engine(mon_engines_[mi][static_cast<size_t>(l)], cm,
                                  nullptr, tmp_drain_);
          }
          continue;
        }
      }

      const auto &fslots = pre_.mon_to_feat_slots[mi];
      const bool is_feat_mon = have_features && !fslots.empty();
      const size_t sample_elems = static_cast<size_t>(cm.n_voi) *
                                  static_cast<size_t>(cm.n_space) *
                                  static_cast<size_t>(cm.n_out_modes);
      const size_t n_emit = static_cast<size_t>(pre_.mon_n_emit[mi]);
      const size_t e_idx = static_cast<size_t>(emit_cursors_[mi]);
      const bool has_sr =
          (cfg_.feature_params.spatial_reduction != tvb::SpatialReduction::None);
      bool emitted_any = false;

      for (int l = 0; l < active_lanes; ++l) {
        observe_monitor_sample_lane(cm, l, mon_sample_buf_, read_from_xi);
        tmp_drain_.times.clear();
        tmp_drain_.data.clear();
        tmp_drain_.n_emit = 0;
        record_monitor_engine(mon_engines_[mi][static_cast<size_t>(l)], cm,
                              mon_sample_buf_.data(), tmp_drain_);
        if (tmp_drain_.n_emit > 0) {
          emitted_any = true;
          handle_emitted_lane(mi, fslots, is_feat_mon, has_sr, cm, l,
                              base_row, e_idx, n_emit, sample_elems, result);
        }
      }

      if (emitted_any) {
        flush_emitted_group(mi, fslots, is_feat_mon, has_sr, cm, active_lanes,
                            e_idx, sample_elems);
        emit_cursors_[mi] += 1;
      }
    }
  }

  void handle_emitted_lane(size_t mi, const std::vector<size_t> &fslots,
                           bool is_feat_mon, bool has_sr,
                           const CompiledMonitor &cm, int l, size_t base_row,
                           size_t e_idx, size_t n_emit, size_t sample_elems,
                           SweepResult &result) {
    if (!lane_nonfinite_[static_cast<size_t>(l)]) {
      for (float v : tmp_drain_.data) {
        if (!std::isfinite(v)) {
          lane_nonfinite_[static_cast<size_t>(l)] = 1u;
          break;
        }
      }
    }
    if (cfg_.retain_traces && sample_elems > 0u) {
      const size_t row = base_row + static_cast<size_t>(l);
      float *dst = result.monitor_outputs[mi].data.data() +
                   (row * n_emit + e_idx) * sample_elems;
      std::memcpy(dst, tmp_drain_.data.data(), sample_elems * sizeof(float));
    }
    if (is_feat_mon && sample_elems > 0u) {
      for (size_t slot : fslots) {
        const int w_start = pre_.feat_mon_w_start[slot];
        const int w_end = pre_.feat_mon_w_end[slot];
        if (static_cast<int>(e_idx) < w_start ||
            static_cast<int>(e_idx) >= w_end) {
          continue;
        }
        if (pre_.needs_tier2 && !cfg_.retain_traces) {
          const size_t w_len = static_cast<size_t>(pre_.feat_mon_w_len[slot]);
          const size_t t_rel = e_idx - static_cast<size_t>(w_start);
          const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
          const size_t eff_elems = static_cast<size_t>(cm.n_voi) *
                                   static_cast<size_t>(n_sp_eff) *
                                   static_cast<size_t>(cm.n_out_modes);
          const float *src_lane = tmp_drain_.data.data();
          if (has_sr) {
            tvb::detail::reduce_obs_row_spatial<1>(
                tmp_drain_.data.data(), cm.n_voi, cm.n_space, cm.n_out_modes,
                cfg_.feature_params, lane_reduced_buf_.data());
            src_lane = lane_reduced_buf_.data();
          }
          float *lane_base = worker_ts_bufs_[slot].data() +
                             static_cast<size_t>(l) * eff_elems * w_len;
          for (size_t s_idx = 0; s_idx < eff_elems; ++s_idx) {
            lane_base[s_idx * w_len + t_rel] = src_lane[s_idx];
          }
        } else if (!pre_.needs_tier2) {
          for (size_t s_idx = 0; s_idx < sample_elems; ++s_idx) {
            online_obs_rows_[slot][s_idx * static_cast<size_t>(W) +
                                   static_cast<size_t>(l)] =
                tmp_drain_.data[s_idx];
          }
        }
      }
    }
  }

  void flush_emitted_group(size_t mi, const std::vector<size_t> &fslots,
                           bool is_feat_mon, bool has_sr,
                           const CompiledMonitor &cm, int active_lanes,
                           size_t e_idx, size_t sample_elems) {
    if (!(is_feat_mon && !pre_.needs_tier2)) return;
    const double t_ms =
        (e_idx < pre_.mon_times[mi].size()) ? pre_.mon_times[mi][e_idx] : 0.0;
    const size_t n_win = static_cast<size_t>(pre_.n_windows);

    for (size_t slot : fslots) {
      if (static_cast<int>(e_idx) < pre_.feat_mon_w_start[slot] ||
          static_cast<int>(e_idx) >= pre_.feat_mon_w_end[slot]) {
        continue;
      }
      if (active_lanes < W && sample_elems > 0u) {
        for (size_t s_idx = 0; s_idx < sample_elems; ++s_idx) {
          const float v0 =
              online_obs_rows_[slot][s_idx * static_cast<size_t>(W)];
          for (int l = active_lanes; l < W; ++l) {
            online_obs_rows_[slot][s_idx * static_cast<size_t>(W) +
                                   static_cast<size_t>(l)] = v0;
          }
        }
      }
      const float *eff_ptr = online_obs_rows_[slot].data();
      if (has_sr) {
        tvb::detail::reduce_obs_row_spatial<W>(
            online_obs_rows_[slot].data(), cm.n_voi, cm.n_space, cm.n_out_modes,
            cfg_.feature_params, spatial_obs_rows_[slot].data());
        eff_ptr = spatial_obs_rows_[slot].data();
      }
      for (size_t wi = 0; wi < n_win; ++wi) {
        if (t_ms >= pre_.win_start_ms[wi] && t_ms < pre_.win_end_ms[wi]) {
          if (pre_.has_t1_stats) online_accums_[slot][wi].update(eff_ptr);
          if (pre_.has_peaks) peak_accums_[slot][wi].update(eff_ptr, t_ms);
          if (pre_.has_fc) cov_accums_[slot][wi].update(eff_ptr);
        }
      }
    }
  }

  void finalize_monitors(size_t base_row, int active_lanes,
                         SweepResult &result) {
    if (plan_.monitors.empty()) return;
    const bool have_features = !pre_.unique_feature_names.empty();
    const bool has_sr =
        (cfg_.feature_params.spatial_reduction != tvb::SpatialReduction::None);
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (!cm.flush_partial_tail) continue;

      const auto &fslots = pre_.mon_to_feat_slots[mi];
      const bool is_feat_mon = have_features && !fslots.empty();
      const size_t sample_elems = static_cast<size_t>(cm.n_voi) *
                                  static_cast<size_t>(cm.n_space) *
                                  static_cast<size_t>(cm.n_out_modes);
      const size_t n_emit = static_cast<size_t>(pre_.mon_n_emit[mi]);
      const size_t e_idx = static_cast<size_t>(emit_cursors_[mi]);
      bool emitted_any = false;

      for (int l = 0; l < active_lanes; ++l) {
        tmp_drain_.times.clear();
        tmp_drain_.data.clear();
        tmp_drain_.n_emit = 0;
        finalize_monitor_engine(mon_engines_[mi][static_cast<size_t>(l)], cm,
                                tmp_drain_);
        if (tmp_drain_.n_emit > 0) {
          emitted_any = true;
          handle_emitted_lane(mi, fslots, is_feat_mon, has_sr, cm, l,
                              base_row, e_idx, n_emit, sample_elems, result);
        }
      }

      if (emitted_any) {
        flush_emitted_group(mi, fslots, is_feat_mon, has_sr, cm, active_lanes,
                            e_idx, sample_elems);
        emit_cursors_[mi] += 1;
      }
    }
  }

  void finalize_group_features_for_slot(size_t slot, size_t base_row,
                                        int active_lanes, SweepResult &result) {
    const int fmi = pre_.feature_monitor_indices[slot];
    const CompiledMonitor &fm = plan_.monitors[static_cast<size_t>(fmi)];
    const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
    const size_t n_series_raw = static_cast<size_t>(fm.n_voi) *
                                static_cast<size_t>(fm.n_space) *
                                static_cast<size_t>(fm.n_out_modes);
    const size_t n_series_eff = static_cast<size_t>(fm.n_voi) *
                                static_cast<size_t>(n_sp_eff) *
                                static_cast<size_t>(fm.n_out_modes);
    const int n_emit = pre_.mon_n_emit[static_cast<size_t>(fmi)];
    const size_t n_win = static_cast<size_t>(pre_.n_windows);
    const int w_start = pre_.feat_mon_w_start[slot];
    const int w_len = pre_.feat_mon_w_len[slot];
    auto &slot_feats = result.monitor_features[slot];

    auto mirror_primary = [&](size_t fi, size_t row_elems) {
      if (slot == 0u && fi < result.features.size() && row_elems > 0u) {
        std::memcpy(
            result.features[fi].data.data() + base_row * row_elems,
            slot_feats[fi].data.data() + base_row * row_elems,
            static_cast<size_t>(active_lanes) * row_elems * sizeof(double));
      }
    };

    if (!pre_.needs_tier2) {
      // Tier-1 online path (stats, peaks, FC accumulators).
      for (size_t fi = 0; fi < slot_feats.size(); ++fi) {
        SweepFeatureOutput &fo = slot_feats[fi];
        const size_t row_elems =
            (fo.n_sweep > 0) ? (fo.data.size() / static_cast<size_t>(fo.n_sweep))
                             : 0u;
        const size_t win_elems = (n_win > 0u) ? (row_elems / n_win) : 0u;

        if (tvb::detail::is_fc_feature(fo.name)) {
          for (size_t wi = 0; wi < n_win; ++wi) {
            for (int l = 0; l < active_lanes; ++l) {
              const size_t row = base_row + static_cast<size_t>(l);
              if (win_elems > 0u) {
                cov_accums_[slot][wi].finalize_lane_into(
                    fo.name, l, fo.data.data() + row * row_elems + wi * win_elems,
                    cfg_.feature_params.sc_tril,
                    cfg_.feature_params.fc_shrinkage);
              }
            }
          }
        } else if (tvb::detail::is_peak_feature(fo.name)) {
          const size_t total_w = n_series_eff * static_cast<size_t>(W);
          online_tmp_.resize(total_w);
          for (size_t wi = 0; wi < n_win; ++wi) {
            peak_accums_[slot][wi].finalize_into(fo.name, online_tmp_.data());
            for (int l = 0; l < active_lanes; ++l) {
              const size_t row = base_row + static_cast<size_t>(l);
              double *dst = fo.data.data() + row * row_elems + wi * win_elems;
              for (size_t s = 0; s < n_series_eff; ++s) {
                dst[s] = online_tmp_[s * static_cast<size_t>(W) +
                                     static_cast<size_t>(l)];
              }
            }
          }
        } else {
          const size_t n_comp = static_cast<size_t>(fo.n_components);
          const size_t total_w = n_series_eff * static_cast<size_t>(W);
          online_tmp_.resize(n_comp * total_w);
          for (size_t wi = 0; wi < n_win; ++wi) {
            online_accums_[slot][wi].finalize_into(fo.name, online_tmp_.data(),
                                                   cfg_.feature_params.order);
            for (int l = 0; l < active_lanes; ++l) {
              const size_t row = base_row + static_cast<size_t>(l);
              for (size_t c = 0; c < n_comp; ++c) {
                double *dst = fo.data.data() + row * row_elems +
                              wi * win_elems + c * n_series_eff;
                const double *src = online_tmp_.data() + c * total_w;
                for (size_t s = 0; s < n_series_eff; ++s) {
                  dst[s] =
                      src[s * static_cast<size_t>(W) + static_cast<size_t>(l)];
                }
              }
            }
          }
        }
        mirror_primary(fi, row_elems);
      }
      return;
    }

    const auto &mtimes_slot = pre_.mon_times[static_cast<size_t>(fmi)];
    const double *times_ptr =
        (mtimes_slot.empty() || w_len <= 0 ||
         static_cast<size_t>(w_start) >= mtimes_slot.size())
            ? nullptr
            : (mtimes_slot.data() + w_start);

    if (!cfg_.retain_traces) {
      // Tier-2 without trace retention: spatial reduction was already applied
      // while streaming into worker_ts_bufs_[slot] as (active_lanes, n_series_eff, w_len).
      tvb::FeatureParams fp_post = cfg_.feature_params;
      fp_post.spatial_reduction = tvb::SpatialReduction::None;
      fp_post.roi_indices.clear();
      const size_t w_len_sz = static_cast<size_t>(w_len);
      for (int l = 0; l < active_lanes; ++l) {
        const size_t row = base_row + static_cast<size_t>(l);
        const float *lane_ptr =
            (worker_ts_bufs_[slot].empty() || w_len == 0 || n_series_eff == 0u)
                ? nullptr
                : (worker_ts_bufs_[slot].data() +
                   static_cast<size_t>(l) * n_series_eff * w_len_sz);
        const auto batch = tvb::compute_batch_features_nd<float>(
            lane_ptr, fm.n_voi, n_sp_eff, fm.n_out_modes, w_len,
            pre_.unique_feature_names, fp_post, times_ptr);
        for (size_t fi = 0; fi < slot_feats.size(); ++fi) {
          SweepFeatureOutput &fo = slot_feats[fi];
          const tvb::BatchFeatureOutput &bo = batch[fi];
          if (bo.data.empty()) continue;
          const size_t row_elems = bo.data.size();
          std::memcpy(fo.data.data() + row * row_elems, bo.data.data(),
                      row_elems * sizeof(double));
          if (slot == 0u && fi < result.features.size()) {
            std::memcpy(result.features[fi].data.data() + row * row_elems,
                        bo.data.data(), row_elems * sizeof(double));
          }
        }
      }
      return;
    }

    // Tier-2 with retain_traces == true: transpose one row at a time from
    // mon_data[fmi] to keep worker scratch tiny.
    if (n_series_raw > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument(
          "SweepWorkerState::finalize_group_features: n_series exceeds int max");
    }
    const SweepMonitorOutput &mo =
        result.monitor_outputs[static_cast<size_t>(fmi)];
    const size_t n_emit_sz = static_cast<size_t>(n_emit);
    const size_t w_start_sz = static_cast<size_t>(w_start);
    const size_t w_len_sz = static_cast<size_t>(w_len);
    auto &row_ts = row_ts_bufs_[slot];
    for (int l = 0; l < active_lanes; ++l) {
      const size_t row = base_row + static_cast<size_t>(l);
      if (w_len > 0 && n_series_raw > 0u) {
        const float *src_row = mo.data.data() + row * n_emit_sz * n_series_raw;
        for (size_t t = 0; t < w_len_sz; ++t) {
          const float *src_t = src_row + (w_start_sz + t) * n_series_raw;
          for (size_t s = 0; s < n_series_raw; ++s) {
            row_ts[s * w_len_sz + t] = src_t[s];
          }
        }
      }
      const auto batch = tvb::compute_batch_features_nd<float>(
          row_ts.empty() ? nullptr : row_ts.data(), fm.n_voi, fm.n_space,
          fm.n_out_modes, w_len, pre_.unique_feature_names,
          cfg_.feature_params, times_ptr);
      for (size_t fi = 0; fi < slot_feats.size(); ++fi) {
        SweepFeatureOutput &fo = slot_feats[fi];
        const tvb::BatchFeatureOutput &bo = batch[fi];
        if (bo.data.empty()) continue;
        const size_t row_elems = bo.data.size();
        std::memcpy(fo.data.data() + row * row_elems, bo.data.data(),
                    row_elems * sizeof(double));
        if (slot == 0u && fi < result.features.size()) {
          std::memcpy(result.features[fi].data.data() + row * row_elems,
                      bo.data.data(), row_elems * sizeof(double));
        }
      }
    }
  }

  void finalize_group_features(size_t base_row, int active_lanes,
                               SweepResult &result) {
    for (size_t slot = 0; slot < pre_.feature_monitor_indices.size(); ++slot) {
      finalize_group_features_for_slot(slot, base_row, active_lanes, result);
    }
  }

  const CompiledNetwork &net_;
  const MonitorPlan &plan_;
  const SweepConfig &cfg_;
  const SweepPrecomputed &pre_;
  tvb::IsaKind exec_isa_{};

  std::vector<SubnetWork> subnets_;
  std::vector<ProjWork> projs_;
  std::vector<std::array<MonitorEngine, W>> mon_engines_;
  std::vector<int> emit_cursors_;
  std::array<uint8_t, W> lane_nonfinite_{};

  // Reusable per-worker scratch (zero steady-state heap allocations).
  std::vector<uint8_t> has_sd_buf_;
  std::vector<double> roi_acc_buf_;
  std::vector<float> roi_tmp_buf_;
  std::vector<float> src_xi_roi_buf_;
  std::vector<float> tgt_x_roi_buf_;
  std::vector<float> roi_c_buf_;
  std::vector<float> roi_c2_buf_;
  std::vector<float> roi_c_scalar_buf_;
  std::vector<float> ps_theta_col_buf_;
  std::vector<float> ps_c0_buf_;
  std::vector<float> diag_ps_buf_;
  std::vector<float> gthr_buf_;
  std::vector<float> xi_tgt_buf_;
  std::vector<float> cx_buf_;
  std::vector<float> cx1_buf_;
  std::vector<tvb::math::KahanAccumulatorF32> kahan_cx0_buf_;
  std::vector<tvb::math::KahanAccumulatorF32> kahan_cx1_buf_;
  std::vector<float> clamp_pre_buf_;
  std::vector<float> v_buf_;
  std::vector<float> node_obs_buf_;
  std::vector<float> mon_sample_buf_;
  DrainOutput tmp_drain_;

  // Feature accumulators / scratch (per requested feature monitor slot).
  std::vector<std::vector<tvb::OnlineFeatureAccum<W>>> online_accums_;
  std::vector<std::vector<tvb::OnlinePeakAccum<W>>> peak_accums_;
  std::vector<std::vector<tvb::OnlineCovAccum<W>>> cov_accums_;
  std::vector<std::vector<float>> online_obs_rows_;
  std::vector<std::vector<float>> spatial_obs_rows_;
  std::vector<float> lane_reduced_buf_;
  std::vector<double> online_tmp_;
  std::vector<std::vector<float>> worker_ts_bufs_;
  std::vector<std::vector<float>> row_ts_bufs_;
};

}  // namespace sweep_detail

template <int W>
void SweepRunner::execute_groups(const std::vector<size_t> &groups_to_run,
                                 const std::function<void()> &check_interrupt_cb) {
#ifdef __EMSCRIPTEN__
  sweep_detail::SweepWorkerState<W> ws(*net_, *plan_, cfg_, pre_, exec_isa_);
  for (size_t g : groups_to_run) {
    if (check_interrupt_cb) check_interrupt_cb();
    const size_t base = g * static_cast<size_t>(W);
    const int active = group_active_lanes(g);
    bool ok = false;
    try {
      ok = ws.run_group(base, active, result_, nullptr,
                        check_interrupt_cb ? &check_interrupt_cb : nullptr);
    } catch (...) {
      zero_group_outputs(g);
      throw;
    }
    if (ok) {
      completed_groups_[g] = 1u;
      result_.n_completed += active;
      done_.store(result_.n_completed == cfg_.n_sweep,
                  std::memory_order_release);
    } else {
      zero_group_outputs(g);
    }
  }
#else
  int effective_threads = cfg_.n_threads;
  if (effective_threads == 0) {
    effective_threads = tvb::core::ThreadPool::hardware_threads();
  }
  const size_t n_workers = std::min<size_t>(
      static_cast<size_t>(effective_threads), groups_to_run.size());

  if (n_workers <= 1u || tvb::core::ThreadPool::in_worker_thread()) {
    sweep_detail::SweepWorkerState<W> ws(*net_, *plan_, cfg_, pre_, exec_isa_);
    for (size_t g : groups_to_run) {
      if (check_interrupt_cb) check_interrupt_cb();
      const size_t base = g * static_cast<size_t>(W);
      const int active = group_active_lanes(g);
      bool ok = false;
      try {
        ok = ws.run_group(base, active, result_, nullptr,
                          check_interrupt_cb ? &check_interrupt_cb : nullptr);
      } catch (...) {
        zero_group_outputs(g);
        throw;
      }
      if (ok) {
        completed_groups_[g] = 1u;
        result_.n_completed += active;
        done_.store(result_.n_completed == cfg_.n_sweep,
                    std::memory_order_release);
      } else {
        zero_group_outputs(g);
      }
    }
    return;
  }

  std::atomic<size_t> cursor{0u};
  std::vector<uint8_t> ran_ok(groups_to_run.size(), 0u);
  std::exception_ptr rethrow_err = nullptr;
  try {
    tvb::core::ThreadPool &pool =
        (cfg_.thread_pool != nullptr)
            ? *cfg_.thread_pool
            : tvb::core::ThreadPool::global_default();
    pool.parallel_workers(
        static_cast<int>(n_workers),
        [&](int /*worker_id*/, const std::atomic<bool> &failed) {
          sweep_detail::SweepWorkerState<W> ws(*net_, *plan_, cfg_, pre_,
                                               exec_isa_);
          while (!failed.load(std::memory_order_acquire)) {
            const size_t slot =
                cursor.fetch_add(1u, std::memory_order_relaxed);
            if (slot >= groups_to_run.size()) break;
            const size_t g = groups_to_run[slot];
            const size_t base = g * static_cast<size_t>(W);
            const int active = group_active_lanes(g);
            if (ws.run_group(base, active, result_, &failed, nullptr)) {
              ran_ok[slot] = 1u;
            }
          }
        },
        check_interrupt_cb);
  } catch (...) {
    rethrow_err = std::current_exception();
  }

  for (size_t slot = 0; slot < groups_to_run.size(); ++slot) {
    const size_t g = groups_to_run[slot];
    if (ran_ok[slot] != 0u) {
      completed_groups_[g] = 1u;
      result_.n_completed += group_active_lanes(g);
    } else {
      zero_group_outputs(g);
    }
  }
  done_.store(result_.n_completed == cfg_.n_sweep, std::memory_order_release);
  if (rethrow_err) {
    std::rethrow_exception(rethrow_err);
  }
#endif
}

template void SweepRunner::execute_groups<1>(const std::vector<size_t> &,
                                             const std::function<void()> &);
template void SweepRunner::execute_groups<4>(const std::vector<size_t> &,
                                             const std::function<void()> &);
template void SweepRunner::execute_groups<8>(const std::vector<size_t> &,
                                             const std::function<void()> &);
template void SweepRunner::execute_groups<16>(const std::vector<size_t> &,
                                              const std::function<void()> &);

}  // namespace tvb::ir
