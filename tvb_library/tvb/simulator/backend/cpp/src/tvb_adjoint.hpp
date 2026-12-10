#pragma once
// Pure C++17 Bounded-Memory Reverse-Mode Adjoint Engine (Block-Revolve + Ring
// Overwrite Undo Tape + FP32-Mixed Master Accumulation) for TVB C++ v2 IR.
// Zero Python / nanobind dependencies.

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
#include <utility>
#include <variant>
#include <vector>

#include "../tvb_coupling.hpp"
#include "../tvb_dfuns.hpp"
#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_dual.hpp"
#include "tvb_enums.hpp"
#include "tvb_equations.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_isa_dispatch.hpp"
#include "tvb_model_ad.hpp"
#include "tvb_model_registry.hpp"
#include "tvb_monitor_ad.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_sweep.hpp"

namespace tvb::ir {

// ---------------------------------------------------------------------------
// Configuration, Parameter Patches, and Result Structures
// ---------------------------------------------------------------------------

struct ProjFloatOverride {
  int proj_idx = 0;
  std::vector<float> values;
};

struct SubnetFloatOverride {
  int subnet_idx = 0;
  std::vector<float> values;
};

struct DerivedRecomputeSpec {
  int subnet_idx = 0;
  int nu = 0;
  int nv = 0;
  bool corrected_d_p = false;
  bool has_codim3_arc = false;
  std::array<double, 6> codim3_arc{};  // mu1_start, mu2_start, nu_start, mu1_stop, mu2_stop, nu_stop
};

struct MonitorGainOverride {
  int monitor_idx = 0;
  std::vector<float> gain;  // (n_sensors, src_n_nodes)
};

struct MonitorHrfOverride {
  int monitor_idx = 0;
  std::vector<double> hrf_kernel;
};

struct MonitorBwOverride {
  int monitor_idx = 0;
  std::array<double, 10> params{};
  bool has_params = false;
};

struct InitialHistoryOverride {
  int subnet_idx = 0;
  std::vector<float> history;  // flattened (t_hist, n_var, n_nodes_in, n_modes)
  int t_hist = 0;
  bool hist_is_cvars_only = true;
  bool classic_circular = false;
  int hist_n_nodes = -1;       // -1 => sn.hist_n_nodes
  uint64_t abs_step = 0u;
  uint64_t stim_step_init = 0u;
};

struct AdjointMemoryEstimate {
  int effective_segment_length = 0;
  int effective_n_segments = 0;
  int effective_n_checkpoints = 0;
  size_t live_bytes = 0;
  size_t obs_bytes = 0;
  size_t tape_bytes = 0;
  size_t chk_bytes = 0;
  size_t min_bytes = 0;
  size_t total_bytes = 0;
};

struct AdjointConfig {
  int n_steps = 0;
  int burn_in_steps = 0;
  int segment_length = 64;   // <= 0 selects auto L in [32, 256]
  int max_checkpoints = 0;   // <= 0 fills remaining worker_scratch_budget_bytes
  size_t worker_scratch_budget_bytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB

  bool collect_outputs = true;
  bool collect_final_states = true;

  std::vector<std::vector<float>> initial_states;
  std::vector<InitialHistoryOverride> initial_histories;
  std::vector<SweepOverrideSpec> overrides;
  std::vector<ProjFloatOverride> proj_weight_overrides;
  std::vector<ProjFloatOverride> proj_length_overrides;
  std::vector<SubnetFloatOverride> neural_ode_weight_overrides;
  std::vector<DerivedRecomputeSpec> derived_recompute;

  // M3 monitor parameter overrides
  std::vector<MonitorGainOverride> monitor_gain_overrides;
  std::vector<MonitorHrfOverride> monitor_hrf_overrides;
  std::vector<MonitorBwOverride> monitor_bw_overrides;

  bool want_grad_initial_states = true;
  bool want_grad_subnet_params = true;
  bool want_grad_neural_ode_weights = true;
  bool want_grad_coupling_params = true;
  bool want_grad_coupling_scale = true;
  bool want_grad_proj_weights = true;
  bool want_grad_proj_cv = true;
  bool want_grad_proj_lengths = true;
  bool want_grad_monitor_params = true;
  bool want_grad_stim_scales = true;
};

struct AdjointResult {
  double loss = 0.0;
  std::vector<DrainOutput> outputs;
  std::vector<std::vector<float>> final_states;

  std::vector<std::vector<double>> grad_initial_states;
  std::vector<std::vector<double>> grad_subnet_params;
  std::vector<std::vector<double>> grad_subnet_derived;
  std::vector<std::vector<double>> grad_neural_ode_weights;
  std::vector<std::array<double, 6>> grad_codim3_arcs;

  std::vector<std::vector<double>> grad_coupling_params;
  std::vector<double> grad_coupling_scale;
  std::vector<std::vector<double>> grad_proj_weights;
  std::vector<double> grad_proj_cv;
  std::vector<std::vector<double>> grad_proj_lengths;

  std::vector<std::vector<double>> grad_stim_scales;

  std::vector<std::vector<double>> grad_monitor_gain;
  std::vector<std::vector<double>> grad_monitor_hrf;
  std::vector<std::vector<double>> grad_monitor_bw_params;

  std::vector<std::array<int, 3>> subnet_state_shapes;
  std::vector<std::array<int, 2>> subnet_parm_shapes;
  std::vector<std::array<int, 2>> monitor_gain_shapes;

  // Memory & schedule diagnostics
  int effective_segment_length = 0;
  int effective_n_segments = 0;
  int effective_n_checkpoints = 0;
  size_t estimated_live_bytes = 0;
  size_t estimated_obs_bytes = 0;
  size_t estimated_segment_tape_bytes = 0;
  size_t estimated_checkpoint_slot_bytes = 0;
  size_t estimated_total_bytes = 0;
  uint64_t forward_steps_executed = 0;
  uint64_t recompute_steps_executed = 0;
  uint64_t tape_replay_steps_executed = 0;
  uint64_t reverse_steps_executed = 0;
};

// ---------------------------------------------------------------------------
// Coupling & Revolve Helpers (Pure Header-Only AD Utilities)
// ---------------------------------------------------------------------------

namespace ad_detail {

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

inline size_t checked_add_sz(size_t a, size_t b, const char *ctx) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::invalid_argument(std::string(ctx) + ": size overflow");
  }
  return a + b;
}

// Saturating binomial coefficient C(n, k) capped at (1ULL << 60).
inline uint64_t binom_sat(uint64_t n, uint64_t k) {
  if (k > n) return 0ULL;
  if (k == 0ULL || k == n) return 1ULL;
  if (k > n - k) k = n - k;
  constexpr uint64_t kCap = (1ULL << 60);
  uint64_t res = 1ULL;
  for (uint64_t i = 1ULL; i <= k; ++i) {
    const uint64_t num = n - k + i;
    if (res > kCap / num) {
      // Fall back to exact double check before saturating to avoid losing small divides
      const long double nxt =
          static_cast<long double>(res) * static_cast<long double>(num) /
          static_cast<long double>(i);
      if (nxt >= static_cast<long double>(kCap)) return kCap;
      res = static_cast<uint64_t>(std::llround(nxt));
    } else {
      res = (res * num) / i;
      if (res >= kCap) return kCap;
    }
  }
  return res;
}

// Exact Griewank-Walther binomial split b in [1, m - 1] for `m >= 2` segments
// given `c >= 2` total slots (1 held anchor at seg_beg + `c - 1` free slots).
inline int gw_binomial_split(int m, int c) {
  if (m <= 1) return 0;
  if (c <= 1) return 1;
  if (c >= m) return 1;

  // Find smallest repetition budget r >= 1 with binom(c + r, c) >= m.
  uint64_t r = 1ULL;
  const uint64_t mu = static_cast<uint64_t>(m);
  const uint64_t cu = static_cast<uint64_t>(c);
  while (binom_sat(cu + r, cu) < mu && r < 1000000ULL) {
    ++r;
  }

  const uint64_t b_lo =
      std::max<uint64_t>(1ULL, binom_sat(cu + r - 2ULL, cu));
  const uint64_t b_hi =
      std::min<uint64_t>(mu - 1ULL, binom_sat(cu + r - 1ULL, cu));
  const uint64_t right_prev = binom_sat(cu + r - 2ULL, cu - 1ULL);
  uint64_t b = (mu > right_prev) ? (mu - right_prev) : 1ULL;
  if (b < b_lo) b = b_lo;
  if (b > b_hi) b = b_hi;
  if (b < 1ULL) b = 1ULL;
  if (b >= mu) b = mu - 1ULL;
  return static_cast<int>(b);
}

template <typename Scalar>
inline void cfun_pre_ad(int id, Scalar *v, const Scalar *p, const Scalar *xi) {
  using ::tvb::ad::tvb_ad_exp;
  using ::tvb::ad::tvb_ad_sin;
  using ::tvb::ad::tvb_ad_tanh;
  switch (id) {
    case 3:  // Difference: v0 - xi
      v[0] = v[0] - xi[0];
      break;
    case 4:  // Kuramoto: sin(v0 - xi)
      v[0] = tvb_ad_sin(v[0] - xi[0]);
      break;
    case 5:  // HyperbolicTangent: a * (1 + tanh((b*v0 - midpoint) / sigma))
      v[0] = p[0] * (Scalar(1.0) +
                     tvb_ad_tanh((p[3] * v[0] - p[1]) / p[2]));
      break;
    case 6:  // SigmoidalJansenRit: cmin + (cmax - cmin) / (1 + exp(r*(midpoint - (v0 - v1))))
      v[0] = p[4] + (p[5] - p[4]) /
                        (Scalar(1.0) +
                         tvb_ad_exp(p[2] * (p[6] - (v[0] - v[1]))));
      break;
    case 7:  // PreSigmoidal static: H * (Q + tanh(G * (P * v0 - theta)))
      v[0] = p[0] * (p[1] + tvb_ad_tanh(p[2] * (p[3] * v[0] - p[4])));
      break;
    case 8:  // SigmoidalJansenRitLegacy: a * 2 * c / (1 + exp(r * (x0 - v0)))
      v[0] = (p[0] * Scalar(2.0) * p[1]) /
             (Scalar(1.0) + tvb_ad_exp(p[2] * (p[3] - v[0])));
      break;
    case 9:   // PreSigmoidalMosaicDynamic: H * (Q + tanh(G * (P * v0 - v1)))
    case 10:  // PreSigmoidalClassicDynamic
      v[0] = p[0] * (p[1] + tvb_ad_tanh(p[2] * (p[3] * v[0] - v[1])));
      break;
    default:
      break;
  }
}

template <typename Scalar>
inline void cfun_post_ad(int id, Scalar &cx, const Scalar *p) {
  using ::tvb::ad::tvb_ad_exp;
  switch (id) {
    case 0:  // Linear: a * cx + b
      cx = p[0] * cx + p[1];
      break;
    case 1:  // Scaling: a * cx
    case 3:  // Difference: a * cx
    case 6:  // SigmoidalJansenRit: a * cx
      cx = p[0] * cx;
      break;
    case 2:  // Sigmoidal: cmin + (cmax - cmin) / (1 + exp(-a*(cx - midpoint)/sigma))
      cx = p[3] + (p[4] - p[3]) /
                      (Scalar(1.0) +
                       tvb_ad_exp(-p[0] * (cx - p[2]) / p[1]));
      break;
    case 4:  // Kuramoto: a * inv_N * cx
      cx = p[0] * p[1] * cx;
      break;
    default:  // 5, 7, 8, 9, 10, -1: identity
      break;
  }
}

template <int W>
inline void eval_constraints_with_mask(const CompiledSubnet &sn, float *target,
                                       std::vector<uint64_t> *mask_words) {
  const size_t node_modes =
      static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
  const size_t n = static_cast<size_t>(sn.n_svar) * node_modes;
  const size_t n_words = (n + 63u) / 64u;
  if (mask_words != nullptr) {
    mask_words->assign(n_words, ~uint64_t{0});
    if (n > 0u && (n & 63u) != 0u) {
      (*mask_words)[n_words - 1u] = (uint64_t{1} << (n & 63u)) - 1u;
    }
  }
  auto clear_bit = [&](size_t idx) {
    if (mask_words != nullptr) {
      (*mask_words)[idx >> 6] &= ~(uint64_t{1} << (idx & 63u));
    }
  };

  if (sn.custom_kernel == nullptr) {
    if (sn.model_id == tvb::MOD_MPR) {
      for (size_t k = 0; k < node_modes; ++k) {
        if (target[k] <= 0.0f) {
          target[k] = 0.0f;
          clear_bit(k);
        }
      }
    } else {
      tvb::clamp_dispatch<1>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
    }
  }
  if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar) &&
      sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
    for (int sv = 0; sv < sn.n_svar; ++sv) {
      const float lo = sn.sv_lo[static_cast<size_t>(sv)];
      const float hi = sn.sv_hi[static_cast<size_t>(sv)];
      const bool has_lo = std::isfinite(lo);
      const bool has_hi = std::isfinite(hi);
      if (!has_lo && !has_hi) continue;
      const size_t base_off = static_cast<size_t>(sv) * node_modes;
      float *base = target + base_off;
      for (size_t k = 0; k < node_modes; ++k) {
        if (has_lo && has_hi && lo == hi) {
          base[k] = lo;
          clear_bit(base_off + k);
          continue;
        }
        float v = base[k];
        if (has_lo && v < lo) {
          v = lo;
          clear_bit(base_off + k);
        } else if (has_hi && v > hi) {
          v = hi;
          clear_bit(base_off + k);
        }
        base[k] = v;
      }
    }
  }
  if (!sn.clamp_idx.empty()) {
    for (size_t ci = 0; ci < sn.clamp_idx.size(); ++ci) {
      const int sv = sn.clamp_idx[ci];
      const size_t base_off = static_cast<size_t>(sv) * node_modes;
      float *dst = target + base_off;
      const float *src = sn.clamp_val.data() + ci * node_modes;
      for (size_t k = 0; k < node_modes; ++k) {
        dst[k] = src[k];
        clear_bit(base_off + k);
      }
    }
  }
}

inline void apply_clamp_mask_adj(size_t n, const uint64_t *mask_words,
                                 double *adj) {
  if (mask_words == nullptr || adj == nullptr) return;
  for (size_t k = 0; k < n; ++k) {
    if (((mask_words[k >> 6] >> (k & 63u)) & uint64_t{1}) == 0u) {
      adj[k] = 0.0;
    }
  }
}

}  // namespace ad_detail

// ---------------------------------------------------------------------------
// Monitor Adjoint Hook (M2 supports PointMon & WindowAvgMon; M3 extends)
// ---------------------------------------------------------------------------

namespace mon_ad {

// Monitor Adjoint types brought into tvb::ir via tvb_monitor_ad.hpp

}  // namespace mon_ad

// ---------------------------------------------------------------------------
// Stripped Checkpoint Slot & Pre-Allocated Micro-Segment Undo Tape
// ---------------------------------------------------------------------------

struct AdjointCheckpointSlot {
  bool valid = false;
  int seg_idx = -1;
  uint64_t t_abs = 0u;
  uint64_t stim_step = 0u;
  std::vector<std::vector<float>> states;
  std::vector<std::vector<float>> hist_rings;
  std::vector<uint64_t> subnet_steps;
  std::vector<uint8_t> has_noise;
  std::vector<tvb::NumPyMT19937State> mt_states;
  std::vector<std::vector<double>> ou_etas;
  std::vector<std::vector<uint8_t>> monitor_blobs;
  std::vector<int> emit_cursors;
};

struct StepSubnetRecord {
  bool active = false;
  uint32_t ring_slot = 0u;
  std::vector<float> x_pre;
  std::vector<float> c_stage1;
  std::vector<float> c_stage2;  // PerStage only
  std::vector<float> xi1;       // Heun / RK4 / PerStage
  std::vector<float> xi2;       // RK4
  std::vector<float> xi3;       // RK4
  std::vector<float> nz;        // active noise
  std::vector<float> dw;        // active Multiplicative noise only
  std::vector<float> ring_prev_slot;
  std::vector<uint64_t> mask_x;
  std::vector<uint64_t> mask_xi1;
  std::vector<uint64_t> mask_xi2;
  std::vector<uint64_t> mask_xi3;
};

struct StepRecord {
  uint64_t t_abs = 0u;
  uint64_t stim_step = 0u;
  std::vector<StepSubnetRecord> subnets;
  std::vector<mon_ad::MonitorStepRecord> mons;
};

// ---------------------------------------------------------------------------
// AdjointRunner: Bounded-Memory Forward + Binomial-Revolve Reverse Executor
// ---------------------------------------------------------------------------

class AdjointRunner {
 public:
  explicit AdjointRunner(std::shared_ptr<const CompiledNetwork> net,
                         std::shared_ptr<const MonitorPlan> plan = nullptr,
                         AdjointConfig cfg = AdjointConfig{})
      : base_net_(std::move(net)), cfg_(std::move(cfg)) {
    if (!base_net_) {
      throw std::invalid_argument("AdjointRunner: network must not be null");
    }
    if (plan) {
      if (!plan->network ||
          plan->network->network_hash != base_net_->network_hash) {
        throw std::invalid_argument(
            "AdjointRunner: MonitorPlan does not match CompiledNetwork");
      }
      base_plan_ = std::move(plan);
    } else {
      base_plan_ = plan_monitors(base_net_, {});
    }
    exec_isa_ = tvb::resolve_executor_isa();
    validate_and_prepare();
  }

  const CompiledNetwork &working_network() const { return work_net_; }
  const MonitorPlan &working_plan() const { return work_plan_; }
  size_t estimated_total_bytes() const noexcept { return est_total_bytes_; }

  const AdjointResult &forward(
      const std::function<void()> &check_signals = nullptr) {
    BusyGuard guard(busy_);
    run_initial_forward(check_signals);
    return result_;
  }

  AdjointResult run_adjoint(
      const std::vector<std::vector<float>> &final_state_cotangents = {},
      const std::vector<std::vector<float>> &monitor_cotangents = {},
      const std::function<void()> &check_signals = nullptr) {
    BusyGuard guard(busy_);
    run_initial_forward(check_signals);
    validate_cotangents(final_state_cotangents, monitor_cotangents);
    run_reverse_revolve(final_state_cotangents, monitor_cotangents,
                        check_signals);
    return result_;
  }

  AdjointResult backward_from_forward(
      const std::vector<std::vector<float>> &final_state_cotangents = {},
      const std::vector<std::vector<float>> &monitor_cotangents = {},
      const std::function<void()> &check_signals = nullptr) {
    BusyGuard guard(busy_);
    if (!forward_done_) {
      throw std::logic_error(
          "AdjointRunner::backward_from_forward: call forward() first");
    }
    validate_cotangents(final_state_cotangents, monitor_cotangents);
    run_reverse_revolve(final_state_cotangents, monitor_cotangents,
                        check_signals);
    return result_;
  }

  static AdjointMemoryEstimate estimate_memory_bytes(
      const std::shared_ptr<const CompiledNetwork> &net,
      const std::shared_ptr<const MonitorPlan> &plan,
      const AdjointConfig &cfg) {
    if (!net) {
      throw std::invalid_argument(
          "AdjointRunner::estimate_memory_bytes: network must not be null");
    }
    std::shared_ptr<const MonitorPlan> eff_plan = plan;
    if (eff_plan) {
      if (!eff_plan->network ||
          eff_plan->network->network_hash != net->network_hash) {
        throw std::invalid_argument(
            "AdjointRunner::estimate_memory_bytes: MonitorPlan does not match CompiledNetwork");
      }
    } else {
      eff_plan = plan_monitors(net, {});
    }
    validate_config_shapes(*net, *eff_plan, cfg, nullptr, nullptr);
    const size_t n_sn = net->subnets.size();
    const size_t n_pr = net->projections.size();
    std::vector<uint32_t> h_caps(n_sn, 4u);
    for (size_t s = 0; s < n_sn; ++s) h_caps[s] = net->subnets[s].H_cap;
    std::vector<float> cvs(n_pr, 0.0f);
    std::vector<uint8_t> has_cv_ov(n_pr, 0u);
    std::vector<uint8_t> has_len_ov(n_pr, 0u);
    std::vector<const std::vector<float> *> len_ptrs(n_pr, nullptr);
    for (size_t p = 0; p < n_pr; ++p) {
      cvs[p] = net->projections[p].cv;
      if (!net->projections[p].lengths.empty()) {
        len_ptrs[p] = &net->projections[p].lengths;
      }
    }
    for (const SweepOverrideSpec &ov : cfg.overrides) {
      if (ov.target == OverrideTarget::ProjectionCv && !ov.values.empty()) {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_pr) {
          throw std::invalid_argument(
              "AdjointRunner: ProjectionCv projection index out of range");
        }
        if (!std::isfinite(ov.values[0]) || ov.values[0] <= 0.0f) {
          throw std::invalid_argument("AdjointRunner: ProjectionCv must be > 0");
        }
        cvs[static_cast<size_t>(ov.index)] = ov.values[0];
        has_cv_ov[static_cast<size_t>(ov.index)] = 1u;
      }
    }
    for (const ProjFloatOverride &pl : cfg.proj_length_overrides) {
      if (pl.proj_idx < 0 || static_cast<size_t>(pl.proj_idx) >= n_pr) {
        throw std::invalid_argument(
            "AdjointRunner: proj_length_overrides proj_idx out of range");
      }
      len_ptrs[static_cast<size_t>(pl.proj_idx)] = &pl.values;
      has_len_ov[static_cast<size_t>(pl.proj_idx)] = 1u;
    }
    for (size_t p = 0; p < n_pr; ++p) {
      const CompiledProjection &pr = net->projections[p];
      if (has_cv_ov[p] != 0u &&
          (len_ptrs[p] == nullptr ||
           len_ptrs[p]->size() != pr.weights.size())) {
        throw std::invalid_argument(
            "AdjointRunner: ProjectionCv override requires projection lengths of size nnz");
      }
      const CompiledSubnet &src = net->subnets[static_cast<size_t>(pr.src_subnet)];
      if (pr.delay_interp == DelayInterp::Nearest) {
        if ((has_cv_ov[p] != 0u || has_len_ov[p] != 0u) &&
            len_ptrs[p] != nullptr && !len_ptrs[p]->empty() &&
            cvs[p] > 0.0f && src.dt > 0.0) {
          uint64_t req_cap = h_caps[static_cast<size_t>(pr.src_subnet)];
          for (float lv : *len_ptrs[p]) {
            if (!std::isfinite(lv) || lv < 0.0f) {
              throw std::invalid_argument(
                  "AdjointRunner: proj_length_overrides must be finite and >= 0");
            }
            const double raw_d = std::floor(
                static_cast<double>(lv) /
                    (static_cast<double>(cvs[p]) * src.dt) +
                0.5);
            if (!std::isfinite(raw_d) || raw_d < 0.0 ||
                raw_d > static_cast<double>(1u << 26)) {
              throw std::invalid_argument(
                  "AdjointRunner: projection delay out of supported range");
            }
            const uint64_t d = static_cast<uint64_t>(raw_d);
            req_cap = std::max<uint64_t>(req_cap, d + 2ull);
          }
          if (req_cap > h_caps[static_cast<size_t>(pr.src_subnet)]) {
            h_caps[static_cast<size_t>(pr.src_subnet)] =
                detail::next_pow2_u32(req_cap);
          }
        } else if (!pr.idelays.empty()) {
          uint64_t req_cap = h_caps[static_cast<size_t>(pr.src_subnet)];
          for (int32_t dv : pr.idelays) {
            if (dv > 0) {
              req_cap = std::max<uint64_t>(
                  req_cap, static_cast<uint64_t>(dv) + 2ull);
            }
          }
          if (req_cap > h_caps[static_cast<size_t>(pr.src_subnet)]) {
            h_caps[static_cast<size_t>(pr.src_subnet)] =
                detail::next_pow2_u32(req_cap);
          }
        }
      } else if (len_ptrs[p] != nullptr && !len_ptrs[p]->empty() &&
                 cvs[p] > 0.0f && src.dt > 0.0) {
        const uint64_t margin =
            (pr.delay_interp == DelayInterp::CubicHermite)
                ? 2ull
                : ((pr.delay_interp == DelayInterp::Linear) ? 1ull : 0ull);
        uint64_t req_cap = h_caps[static_cast<size_t>(pr.src_subnet)];
        for (float lv : *len_ptrs[p]) {
          if (!std::isfinite(lv) || lv < 0.0f) {
            throw std::invalid_argument(
                "AdjointRunner: proj_length_overrides must be finite and >= 0");
          }
          const double tau =
              static_cast<double>(lv) /
              (static_cast<double>(cvs[p]) * src.dt);
          if (!std::isfinite(tau) || tau < 0.0 ||
              std::floor(tau) > static_cast<double>(1u << 26)) {
            throw std::invalid_argument(
                "AdjointRunner: DelayInterp tap exceeds supported range");
          }
          const uint64_t k_max =
              static_cast<uint64_t>(std::floor(tau)) + margin;
          req_cap = std::max<uint64_t>(req_cap, k_max + 2ull);
        }
        if (req_cap > h_caps[static_cast<size_t>(pr.src_subnet)]) {
          h_caps[static_cast<size_t>(pr.src_subnet)] =
              detail::next_pow2_u32(req_cap);
        }
      }
    }
    return compute_memory_estimate_with_hcaps(*net, *eff_plan, cfg, h_caps);
  }

 private:
  struct BusyGuard {
    std::atomic<bool> &flag;
    explicit BusyGuard(std::atomic<bool> &f) : flag(f) {
      if (flag.exchange(true, std::memory_order_acq_rel)) {
        throw std::runtime_error(
            "AdjointRunner is already executing (concurrent or re-entrant call rejected)");
      }
    }
    ~BusyGuard() { flag.store(false, std::memory_order_release); }
    BusyGuard(const BusyGuard &) = delete;
    BusyGuard &operator=(const BusyGuard &) = delete;
  };
  struct SubnetNoiseRuntime {
    bool active = false;
    tvb::NumPyMT19937 mt{42u};
    std::vector<double> ou_eta;
    double E = 0.0;
    double sqrt_1_E2 = 0.0;
    double dt_sqrt_lambda = 0.0;
    double sqrt_dt = 0.0;
  };

  static void validate_config_shapes(
      const CompiledNetwork &net, const MonitorPlan &plan,
      const AdjointConfig &cfg, uint64_t *init_abs_out,
      uint64_t *init_stim_out) {
    if (cfg.n_steps < 0) {
      throw std::invalid_argument("AdjointRunner: n_steps must be >= 0");
    }
    if (cfg.burn_in_steps < 0 || cfg.burn_in_steps > cfg.n_steps) {
      throw std::invalid_argument(
          "AdjointRunner: burn_in_steps must be in [0, n_steps]");
    }
    if (cfg.max_checkpoints < 0) {
      throw std::invalid_argument(
          "AdjointRunner: max_checkpoints must be >= 0");
    }

    const size_t n_sn = net.subnets.size();
    if (!cfg.initial_states.empty()) {
      if (cfg.initial_states.size() != n_sn) {
        throw std::invalid_argument(
            "AdjointRunner: initial_states subnet count mismatch");
      }
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net.subnets[s];
        const size_t expected = static_cast<size_t>(sn.n_svar) *
                                static_cast<size_t>(sn.n_nodes) *
                                static_cast<size_t>(sn.n_modes);
        if (cfg.initial_states[s].size() != expected) {
          throw std::invalid_argument(
              "AdjointRunner: initial_states[" + std::to_string(s) +
              "] size mismatch");
        }
        for (float v : cfg.initial_states[s]) {
          if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "AdjointRunner: initial_states contains non-finite value");
          }
        }
      }
    }

    uint64_t abs_step_common = 0u;
    uint64_t stim_step_common = 0u;
    bool have_abs = false;
    std::vector<uint8_t> seen_hist(n_sn, 0u);
    for (const InitialHistoryOverride &ih : cfg.initial_histories) {
      if (ih.subnet_idx < 0 || static_cast<size_t>(ih.subnet_idx) >= n_sn) {
        throw std::invalid_argument(
            "AdjointRunner: initial_histories subnet_idx out of range");
      }
      const size_t s = static_cast<size_t>(ih.subnet_idx);
      if (seen_hist[s] != 0u) {
        throw std::invalid_argument(
            "AdjointRunner: duplicate initial_histories for subnet " +
            std::to_string(s));
      }
      seen_hist[s] = 1u;
      if (ih.t_hist < 1) {
        throw std::invalid_argument(
            "AdjointRunner: initial_histories t_hist must be >= 1");
      }
      const uint64_t max_init =
          std::numeric_limits<uint64_t>::max() -
          static_cast<uint64_t>(cfg.n_steps) - 2u;
      if (ih.abs_step >= max_init || ih.stim_step_init >= max_init) {
        throw std::invalid_argument(
            "AdjointRunner: initial_histories step + n_steps overflows uint64_t");
      }
      if (!have_abs) {
        abs_step_common = ih.abs_step;
        stim_step_common = ih.stim_step_init;
        have_abs = true;
      } else if (ih.abs_step != abs_step_common ||
                 ih.stim_step_init != stim_step_common) {
        throw std::invalid_argument(
            "AdjointRunner: all initial_histories must share abs_step and stim_step_init");
      }
      const CompiledSubnet &sn = net.subnets[s];
      const int n_nodes_in =
          (ih.hist_n_nodes < 0) ? sn.hist_n_nodes : ih.hist_n_nodes;
      const bool valid_nodes_in =
          (n_nodes_in == sn.hist_n_nodes) ||
          (sn.hist_space == SpaceKind::RoiPooled && n_nodes_in == sn.n_nodes);
      if (!valid_nodes_in) {
        throw std::invalid_argument(
            "AdjointRunner: initial_histories hist_n_nodes mismatch");
      }
      const int n_var_in = ih.hist_is_cvars_only
                               ? static_cast<int>(sn.hist_cvars.size())
                               : sn.n_svar;
      const size_t expected = ad_detail::checked_mul_sz(
          static_cast<size_t>(ih.t_hist),
          ad_detail::checked_mul_sz(
              static_cast<size_t>(n_var_in),
              ad_detail::checked_mul_sz(static_cast<size_t>(n_nodes_in),
                                        static_cast<size_t>(sn.n_modes),
                                        "initial_histories"),
              "initial_histories"),
          "initial_histories");
      if (ih.history.size() != expected) {
        throw std::invalid_argument(
            "AdjointRunner: initial_histories history size mismatch");
      }
      for (float v : ih.history) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "AdjointRunner: initial_histories contains non-finite value");
        }
      }
    }
    if (init_abs_out != nullptr) *init_abs_out = abs_step_common;
    if (init_stim_out != nullptr) *init_stim_out = stim_step_common;
    (void)plan;
  }

  static AdjointMemoryEstimate compute_memory_estimate_with_hcaps(
      const CompiledNetwork &net, const MonitorPlan &plan,
      const AdjointConfig &cfg, const std::vector<uint32_t> &h_caps) {
    const size_t n_sn = net.subnets.size();
    const size_t n_pr = net.projections.size();
    const size_t n_mon = plan.monitors.size();
    uint64_t init_abs = 0u;
    if (!cfg.initial_histories.empty()) {
      init_abs = cfg.initial_histories[0].abs_step;
    }

    int L = 1;
    int n_seg = 0;
    if (cfg.n_steps > 0) {
      if (cfg.segment_length > 0) {
        L = std::min(cfg.segment_length, cfg.n_steps);
      } else {
        L = std::min(cfg.n_steps, 64);
        if (L < 32 && cfg.n_steps >= 32) L = 32;
        if (L > 256) L = 256;
      }
      n_seg = (cfg.n_steps + L - 1) / L;
    }

    size_t B_live = 0u;
    size_t B_chk = sizeof(AdjointCheckpointSlot);
    size_t B_step = sizeof(StepRecord);

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const uint32_t H_cap_s = (s < h_caps.size()) ? h_caps[s] : sn.H_cap;
      const size_t nm = ad_detail::checked_mul_sz(
          static_cast<size_t>(sn.n_nodes), static_cast<size_t>(sn.n_modes), "nm");
      const size_t hist_nm = ad_detail::checked_mul_sz(
          static_cast<size_t>(sn.hist_n_nodes), static_cast<size_t>(sn.n_modes), "hist_nm");
      const size_t state_sz =
          ad_detail::checked_mul_sz(static_cast<size_t>(sn.n_svar), nm, "state_sz");
      const size_t c_sz =
          ad_detail::checked_mul_sz(static_cast<size_t>(sn.n_cvar), nm, "c_sz");
      const size_t ring_slice =
          ad_detail::checked_mul_sz(sn.hist_cvars.size(), hist_nm, "ring_slice");
      const size_t ring_sz = ad_detail::checked_mul_sz(
          ring_slice, static_cast<size_t>(H_cap_s), "ring_sz");
      const size_t parm_sz = ad_detail::checked_mul_sz(
          static_cast<size_t>(sn.n_nodes), static_cast<size_t>(sn.n_parm), "parm_sz");
      const bool rk4 = (sn.integrator == IntegratorKind::RK4);
      const bool nz_act = detail::is_stochastic_integrator(sn.integrator) &&
                          sn.noise.kind != NoiseKind::None &&
                          sn.noise.rng_kind != RngKind::None;
      const bool nz_mul = nz_act && (sn.noise.kind == NoiseKind::Multiplicative);
      const bool need_xi =
          rk4 || (sn.integrator == IntegratorKind::Heun) ||
          (sn.integrator == IntegratorKind::HeunStochastic) ||
          (net.coupling_schedule == CouplingStageMode::PerStage);

      // Working net copy buffers + live float32 states/stages + double adjoints.
      const size_t node_w_sz =
          sn.has_neural_ode ? sn.neural_ode.weights.size() : 0u;
      const size_t f32_work =
          parm_sz + static_cast<size_t>(sn.derived_size) + sn.lc_weights.size() +
          node_w_sz;
      const size_t f32_live_cnt = ad_detail::checked_add_sz(
          f32_work,
          ad_detail::checked_add_sz(
              ad_detail::checked_mul_sz(state_sz, rk4 ? 8u : 5u, "B_live"),
              ad_detail::checked_add_sz(
                  ad_detail::checked_mul_sz(c_sz, 3u, "B_live"),
                  ring_sz + (nz_act ? state_sz : 0u) + (nz_mul ? state_sz : 0u),
                  "B_live"),
              "B_live"),
          "B_live");
      const size_t sd_adj_cnt =
          (cfg.want_grad_stim_scales && !sn.stimuli.empty()) ? state_sz : 0u;
      const size_t f64_live_cnt = ad_detail::checked_add_sz(
          ad_detail::checked_mul_sz(state_sz, rk4 ? 9u : 6u, "B_live"),
          c_sz + ring_sz + parm_sz + static_cast<size_t>(sn.derived_size) +
              (cfg.want_grad_neural_ode_weights ? node_w_sz : 0u) +
              (cfg.want_grad_stim_scales ? sn.stimuli.size() : 0u) + sd_adj_cnt,
          "B_live");
      B_live = ad_detail::checked_add_sz(
          B_live, ad_detail::checked_mul_sz(f32_live_cnt, sizeof(float), "B_live"), "B_live");
      B_live = ad_detail::checked_add_sz(
          B_live, ad_detail::checked_mul_sz(f64_live_cnt, sizeof(double), "B_live"), "B_live");

      B_chk = ad_detail::checked_add_sz(
          B_chk, ad_detail::checked_mul_sz(state_sz + ring_sz, sizeof(float), "B_chk"), "B_chk");
      if (nz_act) {
        B_chk = ad_detail::checked_add_sz(
            B_chk, sizeof(tvb::NumPyMT19937State), "B_chk");
        if (sn.noise.ntau > 0.0) {
          B_chk = ad_detail::checked_add_sz(
              B_chk,
              ad_detail::checked_mul_sz(
                  ad_detail::checked_mul_sz(static_cast<size_t>(sn.n_int_svar), nm, "B_chk"),
                  sizeof(double), "B_chk"),
              "B_chk");
        }
      }

      size_t step_f32 =
          ad_detail::checked_add_sz(state_sz, c_sz + ring_slice, "B_step");
      if (net.coupling_schedule == CouplingStageMode::PerStage) {
        step_f32 = ad_detail::checked_add_sz(step_f32, c_sz, "B_step");
      }
      if (need_xi) {
        step_f32 = ad_detail::checked_add_sz(
            step_f32, ad_detail::checked_mul_sz(state_sz, rk4 ? 3u : 1u, "B_step"), "B_step");
      }
      if (nz_act) {
        step_f32 = ad_detail::checked_add_sz(step_f32, state_sz, "B_step");
        if (nz_mul) {
          step_f32 = ad_detail::checked_add_sz(step_f32, state_sz, "B_step");
        }
      }
      const size_t n_words = (state_sz + 63u) / 64u;
      const size_t n_masks = 1u + (rk4 ? 3u : (need_xi ? 1u : 0u));
      const size_t step_bytes_s = ad_detail::checked_add_sz(
          sizeof(StepSubnetRecord),
          ad_detail::checked_add_sz(
              ad_detail::checked_mul_sz(step_f32, sizeof(float), "B_step"),
              ad_detail::checked_mul_sz(
                  ad_detail::checked_mul_sz(n_words, n_masks, "B_step"),
                  sizeof(uint64_t), "B_step"),
              "B_step"),
          "B_step");
      B_step = ad_detail::checked_add_sz(B_step, step_bytes_s, "B_step");
    }

    bool any_pre_aff = false;
    bool any_post_aff = false;
    for (size_t mi = 0; mi < n_mon; ++mi) {
      if (detail::is_afferent_monitor(plan.monitors[mi].kind)) {
        if (plan.monitors[mi].post_step) any_post_aff = true;
        else any_pre_aff = true;
      }
    }
    if (any_pre_aff || any_post_aff) {
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net.subnets[s];
        const size_t c_sz = ad_detail::checked_mul_sz(
            static_cast<size_t>(sn.n_cvar),
            ad_detail::checked_mul_sz(static_cast<size_t>(sn.n_nodes),
                                      static_cast<size_t>(sn.n_modes), "B_live"),
            "B_live");
        const size_t mult = (any_pre_aff ? 1u : 0u) + (any_post_aff ? 1u : 0u);
        B_live = ad_detail::checked_add_sz(
            B_live,
            ad_detail::checked_mul_sz(mult * c_sz, sizeof(float) + sizeof(double), "B_live"),
            "B_live");
      }
    }

    for (size_t p = 0; p < n_pr; ++p) {
      const CompiledProjection &cp = net.projections[p];
      const size_t work_proj_bytes = ad_detail::checked_add_sz(
          ad_detail::checked_mul_sz(cp.weights.size() + cp.lengths.size(),
                                    sizeof(float), "B_live"),
          ad_detail::checked_mul_sz(cp.indices.size() + cp.indptr.size() + cp.idelays.size(),
                                    sizeof(int32_t), "B_live"),
          "B_live");
      B_live = ad_detail::checked_add_sz(B_live, work_proj_bytes, "B_live");
      const size_t w_grad_cnt = cfg.want_grad_proj_weights ? cp.weights.size() : 0u;
      const size_t len_grad_cnt = cfg.want_grad_proj_lengths ? cp.lengths.size() : 0u;
      const size_t p_f64 = cp.n_coupling_params_spec + 2u + w_grad_cnt + len_grad_cnt;
      B_live = ad_detail::checked_add_sz(
          B_live, ad_detail::checked_mul_sz(p_f64, sizeof(double), "B_live"), "B_live");
    }

    size_t B_obs = 0u;
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      const size_t s_elems = ad_detail::checked_mul_sz(
          static_cast<size_t>(cm.n_voi),
          ad_detail::checked_mul_sz(static_cast<size_t>(cm.n_space),
                                    static_cast<size_t>(cm.n_out_modes), "B_obs"),
          "B_obs");
      const size_t src_elems = ad_detail::checked_mul_sz(
          static_cast<size_t>(cm.n_voi),
          ad_detail::checked_mul_sz(static_cast<size_t>(cm.src_n_nodes),
                                    static_cast<size_t>(cm.n_out_modes), "B_obs"),
          "B_obs");
      B_step = ad_detail::checked_add_sz(B_step, sizeof(mon_ad::MonitorStepRecord), "B_step");
      if (cm.kind == MonitorKind::TemporalAverage ||
          cm.kind == MonitorKind::GlobalAverage ||
          cm.kind == MonitorKind::SpatialAverage ||
          cm.kind == MonitorKind::AfferentCouplingTemporalAverage) {
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          B_chk = ad_detail::checked_add_sz(
              B_chk,
              ad_detail::checked_mul_sz(
                  ad_detail::checked_mul_sz(static_cast<size_t>(cm.istep), s_elems, "B_chk"),
                  sizeof(float), "B_chk") + 64u,
              "B_chk");
        } else if (cm.sample_mode == SampleMode::WindowAverage) {
          B_chk = ad_detail::checked_add_sz(
              B_chk, ad_detail::checked_mul_sz(s_elems, sizeof(double), "B_chk") + 64u,
              "B_chk");
        }
      } else if (detail::is_bold_monitor(cm.kind)) {
        const size_t S = std::max<size_t>(1u, cm.hrf_kernel.size());
        const size_t ii = static_cast<size_t>(std::max(1, cm.interim_istep));
        const size_t hist_bytes = ad_detail::checked_mul_sz(
            ad_detail::checked_mul_sz(S + ii, src_elems, "B_bold"),
            sizeof(double), "B_bold");
        B_chk = ad_detail::checked_add_sz(B_chk, hist_bytes + 64u, "B_chk");
        B_live = ad_detail::checked_add_sz(
            B_live, hist_bytes + S * sizeof(double), "B_live");
        B_step = ad_detail::checked_add_sz(
            B_step, ad_detail::checked_mul_sz(2u * src_elems, sizeof(double), "B_step") + 64u,
            "B_step");
      } else if (cm.kind == MonitorKind::BalloonWindkessel) {
        const size_t bw_bytes =
            ad_detail::checked_mul_sz(s_elems, sizeof(BwNodeState), "B_bw");
        B_chk = ad_detail::checked_add_sz(B_chk, bw_bytes + 64u, "B_chk");
        B_live = ad_detail::checked_add_sz(
            B_live, ad_detail::checked_mul_sz(s_elems, 6u * sizeof(double), "B_live") +
                        10u * sizeof(double),
            "B_live");
        B_step = ad_detail::checked_add_sz(B_step, bw_bytes + 64u, "B_step");
      } else if (detail::is_projection_monitor(cm.kind)) {
        B_chk = ad_detail::checked_add_sz(
            B_chk, ad_detail::checked_mul_sz(s_elems, sizeof(double), "B_chk") + 128u,
            "B_chk");
        if (cm.obsnoise.kind != NoiseKind::None &&
            cm.obsnoise.rng_kind != RngKind::None) {
          B_chk = ad_detail::checked_add_sz(
              B_chk,
              sizeof(tvb::NumPyMT19937State) +
                  ad_detail::checked_mul_sz(s_elems, sizeof(double), "B_chk"),
              "B_chk");
          if (cm.obsnoise.kind == NoiseKind::Multiplicative) {
            B_step = ad_detail::checked_add_sz(
                B_step,
                ad_detail::checked_mul_sz(2u * s_elems, sizeof(double), "B_step") + 32u,
                "B_step");
          }
        }
        B_live = ad_detail::checked_add_sz(
            B_live,
            ad_detail::checked_add_sz(
                ad_detail::checked_mul_sz(cm.gain.size(), sizeof(float), "B_live"),
                ad_detail::checked_mul_sz(cm.gain.size() + src_elems, sizeof(double), "B_live"),
                "B_live"),
            "B_live");
      }
      B_live = ad_detail::checked_add_sz(
          B_live, ad_detail::checked_mul_sz(s_elems, 3u * sizeof(double), "B_live") + 128u,
          "B_live");

      if (cfg.collect_outputs && cfg.n_steps > 0) {
        const uint64_t period_ticks =
            (cm.kind == MonitorKind::BalloonWindkessel)
                ? (static_cast<uint64_t>(std::max<uint32_t>(1u, cm.cadence_K)) *
                   static_cast<uint64_t>(std::max(1, cm.bw_drive_steps)) *
                   static_cast<uint64_t>(std::max(1, cm.bw_bold_steps)))
                : (static_cast<uint64_t>(std::max<uint32_t>(1u, cm.cadence_K)) *
                   static_cast<uint64_t>(std::max(1, cm.istep)));
        const uint64_t t_end = init_abs + static_cast<uint64_t>(cfg.n_steps);
        const uint64_t burn_end = init_abs + static_cast<uint64_t>(cfg.burn_in_steps);
        const uint64_t est_emit =
            ((t_end / std::max<uint64_t>(1u, period_ticks)) -
             (burn_end / std::max<uint64_t>(1u, period_ticks))) + 1u;
        const size_t one_emit_bytes = ad_detail::checked_add_sz(
            sizeof(double),
            ad_detail::checked_mul_sz(s_elems, sizeof(float), "B_obs"),
            "B_obs");
        B_obs = ad_detail::checked_add_sz(
            B_obs,
            ad_detail::checked_mul_sz(static_cast<size_t>(est_emit), one_emit_bytes, "B_obs"),
            "B_obs");
      }
    }

    const size_t B_tape =
        (n_seg > 0)
            ? ad_detail::checked_mul_sz(static_cast<size_t>(L), B_step, "B_tape")
            : 0u;
    const size_t B_base = ad_detail::checked_add_sz(
        ad_detail::checked_add_sz(B_live, B_obs, "B_total"), B_tape, "B_total");
    const size_t min_chks = (n_seg > 0) ? 1u : 0u;
    const size_t B_min = ad_detail::checked_add_sz(
        B_base, ad_detail::checked_mul_sz(min_chks, B_chk, "B_min"), "B_min");

    if (B_min > cfg.worker_scratch_budget_bytes) {
      throw std::invalid_argument(
          "AdjointRunner: minimum memory requirement (" +
          std::to_string(B_min) + " B) exceeds worker_scratch_budget_bytes (" +
          std::to_string(cfg.worker_scratch_budget_bytes) + " B)");
    }

    int C = 0;
    if (n_seg > 0) {
      const size_t B_rem = cfg.worker_scratch_budget_bytes - B_base;
      const size_t C_fit =
          std::max<size_t>(1u, B_rem / std::max<size_t>(1u, B_chk));
      C = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_seg), C_fit));
      if (cfg.max_checkpoints > 0 && cfg.max_checkpoints < C) {
        C = cfg.max_checkpoints;
      }
      if (C < 1) C = 1;
    }

    AdjointMemoryEstimate est;
    est.effective_segment_length = L;
    est.effective_n_segments = n_seg;
    est.effective_n_checkpoints = C;
    est.live_bytes = B_live;
    est.obs_bytes = B_obs;
    est.tape_bytes = B_tape;
    est.chk_bytes = B_chk;
    est.min_bytes = B_min;
    est.total_bytes =
        B_base + ad_detail::checked_mul_sz(static_cast<size_t>(C), B_chk, "B_total");
    return est;
  }

  void validate_and_prepare() {
    validate_config_shapes(*base_net_, *base_plan_, cfg_,
                           &init_abs_step_, &init_stim_step_);

    // Clone mutable working CompiledNetwork & MonitorPlan so overrides never
    // mutate shared immutable IR graphs.
    work_net_ = *base_net_;
    work_plan_ = *base_plan_;
    apply_runtime_overrides();

    const size_t n_sn = work_net_.subnets.size();
    const size_t n_mon = work_plan_.monitors.size();
    std::vector<uint32_t> h_caps(n_sn, 4u);
    for (size_t s = 0; s < n_sn; ++s) h_caps[s] = work_net_.subnets[s].H_cap;

    const AdjointMemoryEstimate est =
        compute_memory_estimate_with_hcaps(work_net_, work_plan_, cfg_, h_caps);
    post_burn_emit_counts_.assign(n_mon, 0);
    recompute_emit_cursor_.assign(n_mon, 0);

    eff_L_ = est.effective_segment_length;
    eff_n_seg_ = est.effective_n_segments;
    eff_C_ = est.effective_n_checkpoints;
    est_live_bytes_ = est.live_bytes;
    est_obs_bytes_ = est.obs_bytes;
    est_tape_bytes_ = est.tape_bytes;
    est_chk_bytes_ = est.chk_bytes;
    est_total_bytes_ = est.total_bytes;

    allocate_working_storage();
  }

  void apply_runtime_overrides() {
    const size_t n_sn = work_net_.subnets.size();
    const size_t n_pr = work_net_.projections.size();
    const size_t n_mon = work_plan_.monitors.size();
    recompute_steps_executed_ = 0u;
    tape_replay_steps_executed_ = 0u;
    reverse_steps_executed_ = 0u;

    derived_specs_.assign(n_sn, std::nullopt);
    for (const DerivedRecomputeSpec &dr : cfg_.derived_recompute) {
      if (dr.subnet_idx < 0 || static_cast<size_t>(dr.subnet_idx) >= n_sn) {
        throw std::invalid_argument(
            "AdjointRunner: derived_recompute subnet_idx out of range");
      }
      derived_specs_[static_cast<size_t>(dr.subnet_idx)] = dr;
    }

    std::vector<uint8_t> has_cv_override(n_pr, 0u);
    std::vector<uint8_t> has_length_override(n_pr, 0u);
    for (const SweepOverrideSpec &ov : cfg_.overrides) {
      if (ov.values.empty()) {
        throw std::invalid_argument(
            "AdjointRunner: SweepOverrideSpec values must be non-empty");
      }
      for (float v : ov.values) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "AdjointRunner: override contains non-finite value");
        }
      }
      switch (ov.target) {
        case OverrideTarget::SubnetParam: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::invalid_argument(
                "AdjointRunner: SubnetParam subnet index out of range");
          }
          CompiledSubnet &sn = work_net_.subnets[static_cast<size_t>(ov.index)];
          if (ov.param_idx < 0 || ov.param_idx >= sn.n_parm) {
            throw std::invalid_argument(
                "AdjointRunner: SubnetParam param_idx out of range");
          }
          if (ov.node_idx < 0) {
            if (ov.values.size() == 1u) {
              for (int j = 0; j < sn.n_nodes; ++j) {
                sn.params[static_cast<size_t>(j) * sn.n_parm +
                          static_cast<size_t>(ov.param_idx)] = ov.values[0];
              }
            } else if (ov.values.size() == static_cast<size_t>(sn.n_nodes)) {
              for (int j = 0; j < sn.n_nodes; ++j) {
                sn.params[static_cast<size_t>(j) * sn.n_parm +
                          static_cast<size_t>(ov.param_idx)] =
                    ov.values[static_cast<size_t>(j)];
              }
            } else {
              throw std::invalid_argument(
                  "AdjointRunner: SubnetParam values size must be 1 or n_nodes");
            }
          } else {
            if (ov.node_idx >= sn.n_nodes) {
              throw std::invalid_argument(
                  "AdjointRunner: SubnetParam node_idx out of range");
            }
            sn.params[static_cast<size_t>(ov.node_idx) * sn.n_parm +
                      static_cast<size_t>(ov.param_idx)] = ov.values[0];
          }
          break;
        }
        case OverrideTarget::CouplingParam: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_pr) {
            throw std::invalid_argument(
                "AdjointRunner: CouplingParam projection index out of range");
          }
          CompiledProjection &pr =
              work_net_.projections[static_cast<size_t>(ov.index)];
          if (ov.param_idx < 0 ||
              static_cast<size_t>(ov.param_idx) >= pr.n_coupling_params_spec) {
            throw std::invalid_argument(
                "AdjointRunner: CouplingParam param_idx out of range");
          }
          pr.coupling_params[static_cast<size_t>(ov.param_idx)] = ov.values[0];
          break;
        }
        case OverrideTarget::CouplingScale: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_pr) {
            throw std::invalid_argument(
                "AdjointRunner: CouplingScale projection index out of range");
          }
          work_net_.projections[static_cast<size_t>(ov.index)].scale =
              ov.values[0];
          break;
        }
        case OverrideTarget::StimScale: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::invalid_argument(
                "AdjointRunner: StimScale subnet index out of range");
          }
          CompiledSubnet &sn = work_net_.subnets[static_cast<size_t>(ov.index)];
          const CompiledSubnet &base_sn =
              base_net_->subnets[static_cast<size_t>(ov.index)];
          if (ov.stim_idx < 0 ||
              static_cast<size_t>(ov.stim_idx) >= sn.stimuli.size()) {
            throw std::invalid_argument(
                "AdjointRunner: StimScale stim_idx out of range");
          }
          const auto &base_sw =
              base_sn.stimuli[static_cast<size_t>(ov.stim_idx)].spatial_weights;
          auto &dst_sw =
              sn.stimuli[static_cast<size_t>(ov.stim_idx)].spatial_weights;
          const float scale_v = ov.values[0];
          for (size_t k = 0; k < dst_sw.size(); ++k) {
            dst_sw[k] = base_sw[k] * scale_v;
          }
          break;
        }
        case OverrideTarget::DerivedData: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::invalid_argument(
                "AdjointRunner: DerivedData subnet index out of range");
          }
          CompiledSubnet &sn = work_net_.subnets[static_cast<size_t>(ov.index)];
          if (ov.values.size() != sn.derived_data.size()) {
            throw std::invalid_argument(
                "AdjointRunner: DerivedData size mismatch");
          }
          sn.derived_data = ov.values;
          break;
        }
        case OverrideTarget::ProjectionCv: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_pr) {
            throw std::invalid_argument(
                "AdjointRunner: ProjectionCv projection index out of range");
          }
          CompiledProjection &pr =
              work_net_.projections[static_cast<size_t>(ov.index)];
          if (!std::isfinite(ov.values[0]) || ov.values[0] <= 0.0f) {
            throw std::invalid_argument(
                "AdjointRunner: ProjectionCv must be > 0");
          }
          pr.cv = ov.values[0];
          has_cv_override[static_cast<size_t>(ov.index)] = 1u;
          break;
        }
      }
    }

    for (const ProjFloatOverride &pw : cfg_.proj_weight_overrides) {
      if (pw.proj_idx < 0 || static_cast<size_t>(pw.proj_idx) >= n_pr) {
        throw std::invalid_argument(
            "AdjointRunner: proj_weight_overrides proj_idx out of range");
      }
      CompiledProjection &pr =
          work_net_.projections[static_cast<size_t>(pw.proj_idx)];
      if (pw.values.size() != pr.weights.size()) {
        throw std::invalid_argument(
            "AdjointRunner: proj_weight_overrides length mismatch");
      }
      for (float v : pw.values) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "AdjointRunner: proj_weight_overrides non-finite");
        }
      }
      pr.weights = pw.values;
    }

    for (const ProjFloatOverride &pl : cfg_.proj_length_overrides) {
      if (pl.proj_idx < 0 || static_cast<size_t>(pl.proj_idx) >= n_pr) {
        throw std::invalid_argument(
            "AdjointRunner: proj_length_overrides proj_idx out of range");
      }
      CompiledProjection &pr =
          work_net_.projections[static_cast<size_t>(pl.proj_idx)];
      if (pl.values.size() != pr.weights.size()) {
        throw std::invalid_argument(
            "AdjointRunner: proj_length_overrides length mismatch");
      }
      for (float v : pl.values) {
        if (!std::isfinite(v) || v < 0.0f) {
          throw std::invalid_argument(
              "AdjointRunner: proj_length_overrides must be finite and >= 0");
        }
      }
      pr.lengths = pl.values;
      has_length_override[static_cast<size_t>(pl.proj_idx)] = 1u;
    }

    for (const SubnetFloatOverride &nw : cfg_.neural_ode_weight_overrides) {
      if (nw.subnet_idx < 0 || static_cast<size_t>(nw.subnet_idx) >= n_sn) {
        throw std::invalid_argument(
            "AdjointRunner: neural_ode_weight_overrides subnet_idx out of range");
      }
      CompiledSubnet &sn = work_net_.subnets[static_cast<size_t>(nw.subnet_idx)];
      if (!sn.has_neural_ode) {
        throw std::invalid_argument(
            "AdjointRunner: neural_ode_weight_overrides targets non-NeuralODE subnet");
      }
      if (nw.values.size() != sn.neural_ode.weights.size()) {
        throw std::invalid_argument(
            "AdjointRunner: neural_ode_weight_overrides length mismatch");
      }
      for (float v : nw.values) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "AdjointRunner: neural_ode_weight_overrides non-finite");
        }
      }
      sn.neural_ode.weights = nw.values;
    }

    // Recompute integer delays or dynamically grow H_cap after cv / length changes.
    for (size_t p_idx = 0; p_idx < n_pr; ++p_idx) {
      CompiledProjection &pr = work_net_.projections[p_idx];
      if (has_cv_override[p_idx] != 0u &&
          pr.lengths.size() != pr.weights.size()) {
        throw std::invalid_argument(
            "AdjointRunner: ProjectionCv override requires projection lengths of size nnz");
      }
      CompiledSubnet &src = work_net_.subnets[static_cast<size_t>(pr.src_subnet)];
      if (!pr.lengths.empty() && pr.cv > 0.0f && src.dt > 0.0) {
        const uint64_t margin =
            (pr.delay_interp == DelayInterp::CubicHermite)
                ? 2ull
                : ((pr.delay_interp == DelayInterp::Linear) ? 1ull : 0ull);
        uint64_t req_cap = src.H_cap;
        if (pr.delay_interp == DelayInterp::Nearest) {
          if (has_cv_override[p_idx] != 0u ||
              has_length_override[p_idx] != 0u) {
            pr.idelays.resize(pr.lengths.size());
            for (size_t nz = 0; nz < pr.lengths.size(); ++nz) {
              const double raw_d = std::floor(
                  static_cast<double>(pr.lengths[nz]) /
                      (static_cast<double>(pr.cv) * src.dt) +
                  0.5);
              if (!std::isfinite(raw_d) || raw_d < 0.0 ||
                  raw_d > static_cast<double>(1u << 26)) {
                throw std::invalid_argument(
                    "AdjointRunner: projection delay out of supported range");
              }
              const int32_t d = static_cast<int32_t>(raw_d);
              pr.idelays[nz] = d;
              req_cap =
                  std::max<uint64_t>(req_cap, static_cast<uint64_t>(d) + 2ull);
            }
          } else {
            for (int32_t d : pr.idelays) {
              if (d >= 0) {
                req_cap = std::max<uint64_t>(req_cap,
                                             static_cast<uint64_t>(d) + 2ull);
              }
            }
          }
        } else {
          for (size_t nz = 0; nz < pr.lengths.size(); ++nz) {
            const double tau =
                static_cast<double>(pr.lengths[nz]) /
                (static_cast<double>(pr.cv) * src.dt);
            if (!std::isfinite(tau) || tau < 0.0 ||
                std::floor(tau) > static_cast<double>(1u << 26)) {
              throw std::invalid_argument(
                  "AdjointRunner: DelayInterp tap exceeds supported range");
            }
            const uint64_t k_max =
                static_cast<uint64_t>(std::floor(tau)) + margin;
            req_cap = std::max<uint64_t>(req_cap, k_max + 2ull);
          }
        }
        if (req_cap > src.H_cap) {
          src.H_cap = detail::next_pow2_u32(req_cap);
          if (req_cap > 0u && src.H_cap >= 2u) {
            src.horizon = std::max<int32_t>(
                src.horizon, static_cast<int32_t>(req_cap - 2ull));
          }
        }
      }
    }

    // Recompute DerivedData / EpileptorCodim3 arc if requested.
    for (size_t s = 0; s < n_sn; ++s) {
      if (!derived_specs_[s].has_value()) continue;
      const DerivedRecomputeSpec &dr = *derived_specs_[s];
      CompiledSubnet &sn = work_net_.subnets[s];
      if (sn.model_name == "ReducedSetFitzHughNagumo" && dr.nu > 0 && dr.nv > 0) {
        std::vector<double> p0(static_cast<size_t>(sn.n_parm));
        for (int k = 0; k < sn.n_parm; ++k) p0[k] = static_cast<double>(sn.params[k]);
        std::vector<double> drv_d(static_cast<size_t>(sn.derived_size));
        ad::recompute_rsfhn_derived<double>(p0.data(), sn.n_modes, dr.nu, dr.nv,
                                            drv_d.data());
        sn.derived_data.resize(drv_d.size());
        for (size_t i = 0; i < drv_d.size(); ++i) {
          sn.derived_data[i] = static_cast<float>(drv_d[i]);
        }
      } else if (sn.model_name == "ReducedSetHindmarshRose" && dr.nu > 0 && dr.nv > 0) {
        std::vector<double> p0(static_cast<size_t>(sn.n_parm));
        for (int k = 0; k < sn.n_parm; ++k) p0[k] = static_cast<double>(sn.params[k]);
        std::vector<double> drv_d(static_cast<size_t>(sn.derived_size));
        ad::recompute_rshr_derived<double>(p0.data(), sn.n_modes, dr.nu, dr.nv,
                                           dr.corrected_d_p, drv_d.data());
        sn.derived_data.resize(drv_d.size());
        for (size_t i = 0; i < drv_d.size(); ++i) {
          sn.derived_data[i] = static_cast<float>(drv_d[i]);
        }
      } else if (sn.model_name == "EpileptorCodim3" && dr.has_codim3_arc &&
                 sn.n_parm >= 13) {
        std::array<double, 6> ef{};
        ad::recompute_epileptor_codim3_arc<double>(
            dr.codim3_arc[0], dr.codim3_arc[1], dr.codim3_arc[2],
            dr.codim3_arc[3], dr.codim3_arc[4], dr.codim3_arc[5], ef.data());
        for (int j = 0; j < sn.n_nodes; ++j) {
          for (int k = 0; k < 6; ++k) {
            sn.params[static_cast<size_t>(j) * sn.n_parm + 7u + k] =
                static_cast<float>(ef[static_cast<size_t>(k)]);
          }
        }
      }
    }

    // M3 monitor parameter overrides
    for (const MonitorGainOverride &mg : cfg_.monitor_gain_overrides) {
      if (mg.monitor_idx < 0 || static_cast<size_t>(mg.monitor_idx) >= n_mon) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_gain_overrides monitor_idx out of range");
      }
      CompiledMonitor &cm = work_plan_.monitors[static_cast<size_t>(mg.monitor_idx)];
      if (!detail::is_projection_monitor(cm.kind)) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_gain_overrides requires Projection/EEG/MEG/iEEG monitor");
      }
      if (mg.gain.size() != cm.gain.size()) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_gain_overrides gain size mismatch");
      }
      for (float v : mg.gain) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "AdjointRunner: monitor_gain_overrides contains non-finite value");
        }
      }
      for (int s = 0; s < cm.n_sensors; ++s) {
        const bool usable =
            cm.usable_row_mask.empty() ||
            cm.usable_row_mask[static_cast<size_t>(s)] != 0u;
        const size_t row_off =
            static_cast<size_t>(s) * static_cast<size_t>(cm.src_n_nodes);
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          cm.gain[row_off + static_cast<size_t>(j)] =
              usable ? mg.gain[row_off + static_cast<size_t>(j)] : 0.0f;
        }
        if (!(cm.kind == MonitorKind::EEG &&
              work_net_.profile == ScientificProfile::ClassicCompat)) {
          if (static_cast<size_t>(s) < cm.finite_row_mask.size()) {
            cm.finite_row_mask[static_cast<size_t>(s)] = usable ? 1u : 0u;
          }
        }
      }
      if (cm.kind == MonitorKind::EEG && !cm.ref_vec.empty()) {
        cm.has_ref_vec = false;
        for (size_t s = 0; s < cm.ref_vec.size(); ++s) {
          if (s < cm.finite_row_mask.size() && cm.finite_row_mask[s] != 0u &&
              cm.ref_vec[s] != 0.0f) {
            cm.has_ref_vec = true;
          }
        }
      }
    }
    for (const MonitorHrfOverride &mh : cfg_.monitor_hrf_overrides) {
      if (mh.monitor_idx < 0 || static_cast<size_t>(mh.monitor_idx) >= n_mon) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_hrf_overrides monitor_idx out of range");
      }
      CompiledMonitor &cm = work_plan_.monitors[static_cast<size_t>(mh.monitor_idx)];
      if (!detail::is_bold_monitor(cm.kind)) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_hrf_overrides requires Bold/BoldRegionROI monitor");
      }
      if (mh.hrf_kernel.size() != cm.hrf_kernel.size()) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_hrf_overrides kernel length mismatch");
      }
      for (double w : mh.hrf_kernel) {
        if (!std::isfinite(w)) {
          throw std::invalid_argument(
              "AdjointRunner: monitor_hrf_overrides contains non-finite value");
        }
      }
      cm.hrf_kernel = mh.hrf_kernel;
    }
    for (const MonitorBwOverride &mb : cfg_.monitor_bw_overrides) {
      if (mb.monitor_idx < 0 || static_cast<size_t>(mb.monitor_idx) >= n_mon) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_bw_overrides monitor_idx out of range");
      }
      if (mb.has_params) {
        CompiledMonitor &cm = work_plan_.monitors[static_cast<size_t>(mb.monitor_idx)];
        if (cm.kind != MonitorKind::BalloonWindkessel) {
          throw std::invalid_argument(
              "AdjointRunner: monitor_bw_overrides requires BalloonWindkessel monitor");
        }
        const auto &p = mb.params;
        const tvb::balloon_windkessel::Parameters cand{
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]};
        if (!tvb::balloon_windkessel::detail::valid_parameters(cand)) {
          throw std::invalid_argument(
              "AdjointRunner: invalid BalloonWindkessel parameters");
        }
        cm.bw_params = cand;
      }
    }
  }

  void allocate_working_storage() {
    const size_t n_sn = work_net_.subnets.size();
    const size_t n_pr = work_net_.projections.size();
    const size_t n_mon = work_plan_.monitors.size();
    recompute_steps_executed_ = 0u;
    tape_replay_steps_executed_ = 0u;
    reverse_steps_executed_ = 0u;
    const bool per_stage =
        (work_net_.coupling_schedule == CouplingStageMode::PerStage);

    states_.resize(n_sn);
    dx_.resize(n_sn);
    xi_.resize(n_sn);
    dxi_.resize(n_sn);
    rk_k2_.resize(n_sn);
    rk_k3_.resize(n_sn);
    rk_k4_.resize(n_sn);
    stim_dx_.resize(n_sn);
    noise_buf_.resize(n_sn);
    dw_buf_.resize(n_sn);
    noise_rt_.resize(n_sn);
    coupling_.resize(n_sn);
    hist_rings_.resize(n_sn);
    subnet_steps_.assign(n_sn, 0u);

    adj_states_.resize(n_sn);
    adj_x_pre_.resize(n_sn);
    adj_xi_.resize(n_sn);
    adj_dx_.resize(n_sn);
    adj_dxi_.resize(n_sn);
    adj_k2_.resize(n_sn);
    adj_k3_.resize(n_sn);
    adj_k4_.resize(n_sn);
    adj_nz_.resize(n_sn);
    adj_coupling_.resize(n_sn);
    adj_hist_rings_.resize(n_sn);
    adj_lc_.resize(n_sn);

    grad_subnet_params_.resize(n_sn);
    grad_subnet_derived_.resize(n_sn);
    grad_neural_ode_weights_.resize(n_sn);
    grad_codim3_arcs_.assign(n_sn, {});
    grad_stim_scales_.resize(n_sn);
    size_t max_state_sz = 0u;

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = work_net_.subnets[s];
      const size_t nm =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t hist_nm =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t state_sz = static_cast<size_t>(sn.n_svar) * nm;
      const size_t c_sz = static_cast<size_t>(sn.n_cvar) * nm;
      const size_t ring_sz =
          sn.hist_cvars.size() * hist_nm * static_cast<size_t>(sn.H_cap);

      states_[s].assign(state_sz, 0.0f);
      dx_[s].assign(state_sz, 0.0f);
      xi_[s].assign(state_sz, 0.0f);
      dxi_[s].assign(state_sz, 0.0f);
      if (sn.integrator == IntegratorKind::RK4) {
        rk_k2_[s].assign(state_sz, 0.0f);
        rk_k3_[s].assign(state_sz, 0.0f);
        rk_k4_[s].assign(state_sz, 0.0f);
        adj_k2_[s].assign(state_sz, 0.0);
        adj_k3_[s].assign(state_sz, 0.0);
        adj_k4_[s].assign(state_sz, 0.0);
      }
      stim_dx_[s].assign(state_sz, 0.0f);
      coupling_[s].assign(c_sz, 0.0f);
      hist_rings_[s].assign(ring_sz, 0.0f);

      adj_states_[s].assign(state_sz, 0.0);
      adj_x_pre_[s].assign(state_sz, 0.0);
      adj_xi_[s].assign(state_sz, 0.0);
      adj_dx_[s].assign(state_sz, 0.0);
      adj_dxi_[s].assign(state_sz, 0.0);
      adj_nz_[s].assign(state_sz, 0.0);
      adj_coupling_[s].assign(c_sz, 0.0);
      adj_hist_rings_[s].assign(ring_sz, 0.0);
      if (sn.has_local_coupling && sn.n_lc_channels > 0) {
        adj_lc_[s].assign(static_cast<size_t>(sn.n_lc_channels) * nm, 0.0f);
      }

      grad_subnet_params_[s].assign(
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_parm), 0.0);
      grad_subnet_derived_[s].assign(static_cast<size_t>(sn.derived_size), 0.0);
      grad_neural_ode_weights_[s].assign(
          (sn.has_neural_ode && cfg_.want_grad_neural_ode_weights)
              ? sn.neural_ode.weights.size()
              : 0u,
          0.0);
      grad_stim_scales_[s].assign(
          cfg_.want_grad_stim_scales ? sn.stimuli.size() : 0u, 0.0);
      if (state_sz > max_state_sz) max_state_sz = state_sz;
    }
    adj_sd_buf_.reserve(max_state_sz);

    grad_coupling_params_.resize(n_pr);
    grad_coupling_scale_.assign(n_pr, 0.0);
    grad_proj_weights_.resize(n_pr);
    grad_proj_cv_.assign(n_pr, 0.0);
    grad_proj_lengths_.resize(n_pr);
    for (size_t p = 0; p < n_pr; ++p) {
      const CompiledProjection &cp = work_net_.projections[p];
      grad_coupling_params_[p].assign(cp.n_coupling_params_spec, 0.0);
      if (cfg_.want_grad_proj_weights) {
        grad_proj_weights_[p].assign(cp.weights.size(), 0.0);
      }
      if (cfg_.want_grad_proj_lengths) {
        grad_proj_lengths_[p].assign(cp.lengths.size(), 0.0);
      }
    }

    // Monitor engines and output/adjoint storage.
    mon_engines_.clear();
    mon_engines_.reserve(n_mon);
    mon_outputs_.resize(n_mon);
    mon_ad_.resize(n_mon);
    mon_step_active_.assign(n_mon, 0u);
    has_pre_step_afferent_mon_ = false;
    has_post_step_afferent_mon_ = false;
    grad_monitor_gain_.resize(n_mon);
    grad_monitor_hrf_.resize(n_mon);
    grad_monitor_bw_params_.resize(n_mon);

    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = work_plan_.monitors[mi];
      mon_engines_.push_back(make_monitor_engine(cm));
      mon_outputs_[mi] = init_drain_output(cm);

      if (detail::is_afferent_monitor(cm.kind)) {
        if (cm.post_step) has_post_step_afferent_mon_ = true;
        else has_pre_step_afferent_mon_ = true;
      }

      const size_t s_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
          static_cast<size_t>(cm.n_out_modes);
      const size_t src_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      auto &mad = mon_ad_[mi];
      mad = mon_ad::MonitorAdjointState{};
      if (std::holds_alternative<PointMon>(mon_engines_[mi])) {
        mad.kind_tag = 0;
      } else if (std::holds_alternative<WindowAvgMon>(mon_engines_[mi])) {
        mad.kind_tag = 1;
        mad.adj_win_accum.assign(s_elems, 0.0);
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          mad.adj_classic_stock.assign(
              static_cast<size_t>(cm.istep) * s_elems, 0.0);
        }
      } else if (std::holds_alternative<HrfBoldMon>(mon_engines_[mi])) {
        mad.kind_tag = 2;
        const size_t S = std::max<size_t>(1u, cm.hrf_kernel.size());
        const size_t ii = static_cast<size_t>(std::max(1, cm.interim_istep));
        mad.adj_hrf_stock.assign(S * src_elems, 0.0);
        mad.adj_interim_stock.assign(ii * src_elems, 0.0);
        grad_monitor_hrf_[mi].assign(S, 0.0);
      } else if (std::holds_alternative<BwMon>(mon_engines_[mi])) {
        mad.kind_tag = 3;
        mad.adj_bw_ode.assign(static_cast<size_t>(cm.n_space), {0.0, 0.0, 0.0, 0.0});
        mad.adj_bw_bold_sum.assign(static_cast<size_t>(cm.n_space), 0.0);
        mad.adj_bw_drive.assign(static_cast<size_t>(cm.n_space), 0.0);
        grad_monitor_bw_params_[mi].assign(10u, 0.0);
      } else if (std::holds_alternative<ProjectionMon>(mon_engines_[mi])) {
        mad.kind_tag = 4;
        mad.adj_proj_accum.assign(s_elems, 0.0);
        grad_monitor_gain_[mi].assign(cm.gain.size(), 0.0);
      }
    }

    if (has_pre_step_afferent_mon_) {
      pre_step_coupling_.resize(n_sn);
      adj_pre_coupling_.resize(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        pre_step_coupling_[s].assign(coupling_[s].size(), 0.0f);
        adj_pre_coupling_[s].assign(coupling_[s].size(), 0.0);
      }
    } else {
      pre_step_coupling_.clear();
      adj_pre_coupling_.clear();
    }
    if (has_post_step_afferent_mon_) {
      post_coupling_.resize(n_sn);
      adj_post_coupling_.resize(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        post_coupling_[s].assign(coupling_[s].size(), 0.0f);
        adj_post_coupling_[s].assign(coupling_[s].size(), 0.0);
      }
    } else {
      post_coupling_.clear();
      adj_post_coupling_.clear();
    }

    // Pre-allocate checkpoints (`eff_C_`) and micro-segment tape (`eff_L_`).
    checkpoints_.resize(static_cast<size_t>(eff_C_));
    for (AdjointCheckpointSlot &slot : checkpoints_) {
      slot.states.resize(n_sn);
      slot.hist_rings.resize(n_sn);
      slot.subnet_steps.assign(n_sn, 0u);
      slot.has_noise.assign(n_sn, 0u);
      slot.mt_states.resize(n_sn);
      slot.ou_etas.resize(n_sn);
      slot.monitor_blobs.resize(n_mon);
      slot.emit_cursors.assign(n_mon, 0);
      for (size_t s = 0; s < n_sn; ++s) {
        slot.states[s].assign(states_[s].size(), 0.0f);
        slot.hist_rings[s].assign(hist_rings_[s].size(), 0.0f);
      }
    }

    segment_tape_.resize(static_cast<size_t>(eff_L_));
    for (StepRecord &rec : segment_tape_) {
      rec.subnets.resize(n_sn);
      rec.mons.resize(n_mon);
      for (size_t mi = 0; mi < n_mon; ++mi) {
        const CompiledMonitor &cm = work_plan_.monitors[mi];
        auto &mr = rec.mons[mi];
        mr = mon_ad::MonitorStepRecord{};
        if (detail::is_bold_monitor(cm.kind)) {
          const size_t src_elems =
              static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
              static_cast<size_t>(cm.n_out_modes);
          mr.interim_prev_row.assign(src_elems, 0.0);
          mr.hrf_prev_row.assign(src_elems, 0.0);
        } else if (cm.kind == MonitorKind::BalloonWindkessel) {
          mr.bw_pre_nodes.resize(static_cast<size_t>(cm.n_space));
        } else if (detail::is_projection_monitor(cm.kind) &&
                   cm.obsnoise.kind == NoiseKind::Multiplicative &&
                   cm.obsnoise.rng_kind != RngKind::None) {
          const size_t s_elems =
              static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
              static_cast<size_t>(cm.n_out_modes);
          mr.proj_pre_noise.assign(s_elems, 0.0);
          mr.proj_raw_nz.assign(s_elems, 0.0);
        }
      }
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = work_net_.subnets[s];
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const size_t hist_nm =
            static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
        const size_t state_sz = states_[s].size();
        const size_t c_sz = coupling_[s].size();
        const size_t ring_slice = sn.hist_cvars.size() * hist_nm;
        const bool rk4 = (sn.integrator == IntegratorKind::RK4);
        const bool need_xi =
            rk4 || (sn.integrator == IntegratorKind::Heun) ||
            (sn.integrator == IntegratorKind::HeunStochastic) || per_stage;
        const bool nz_act = detail::is_stochastic_integrator(sn.integrator) &&
                            sn.noise.kind != NoiseKind::None &&
                            sn.noise.rng_kind != RngKind::None;
        const bool nz_mul =
            nz_act && (sn.noise.kind == NoiseKind::Multiplicative);

        StepSubnetRecord &sr = rec.subnets[s];
        sr.x_pre.assign(state_sz, 0.0f);
        sr.c_stage1.assign(c_sz, 0.0f);
        if (per_stage) sr.c_stage2.assign(c_sz, 0.0f);
        if (need_xi) sr.xi1.assign(state_sz, 0.0f);
        if (rk4) {
          sr.xi2.assign(state_sz, 0.0f);
          sr.xi3.assign(state_sz, 0.0f);
        }
        if (nz_act) {
          sr.nz.assign(state_sz, 0.0f);
          if (nz_mul) sr.dw.assign(state_sz, 0.0f);
        }
        sr.ring_prev_slot.assign(ring_slice, 0.0f);
        const size_t n_words = (state_sz + 63u) / 64u;
        sr.mask_x.assign(n_words, 0u);
        if (need_xi) sr.mask_xi1.assign(n_words, 0u);
        if (rk4) {
          sr.mask_xi2.assign(n_words, 0u);
          sr.mask_xi3.assign(n_words, 0u);
        }
      }
    }

    // Track partial tail emissions from forward pass when flush_partial_tail active.
    partial_tail_emitted_.assign(n_mon, false);
    partial_tail_count_.assign(n_mon, 0);
    fixed_hist_slot_mask_.resize(n_sn);
    has_sd_buf_.assign(n_sn, 0u);
  }

  // ------------------------- Noise Initialization -------------------------

  void init_noise_runtime(size_t s) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    SubnetNoiseRuntime &rt = noise_rt_[s];
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t state_sz = static_cast<size_t>(sn.n_svar) * nm;

    rt.active = detail::is_stochastic_integrator(sn.integrator) &&
                sn.noise.kind != NoiseKind::None &&
                sn.noise.rng_kind != RngKind::None;
    rt.ou_eta.clear();
    rt.E = 0.0;
    rt.sqrt_1_E2 = 0.0;
    rt.dt_sqrt_lambda = 0.0;
    rt.sqrt_dt = 0.0;

    if (!rt.active) {
      noise_buf_[s].clear();
      dw_buf_[s].clear();
      return;
    }

    noise_buf_[s].assign(state_sz, 0.0f);
    if (sn.noise.kind == NoiseKind::Multiplicative) {
      dw_buf_[s].assign(state_sz, 0.0f);
    } else {
      dw_buf_[s].clear();
    }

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
      const size_t int_elems = static_cast<size_t>(sn.n_int_svar) * nm;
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

  void generate_subnet_noise(size_t s, const float *x_cur,
                             uint64_t subnet_local_step) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    SubnetNoiseRuntime &rt = noise_rt_[s];
    if (!rt.active) return;

    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    float *out = noise_buf_[s].data();
    float *dw_out =
        (sn.noise.kind == NoiseKind::Multiplicative && !dw_buf_[s].empty())
            ? dw_buf_[s].data()
            : nullptr;
    const bool coloured = (sn.noise.ntau > 0.0);
    const bool is_mul = (sn.noise.kind == NoiseKind::Multiplicative);
    const bool use_mt = (sn.noise.rng_kind == RngKind::NumPyMT19937);

    std::array<float, 4> philox_quad{};
    size_t elem_idx = 0u;

    for (int sv = 0; sv < sn.n_svar; ++sv) {
      const size_t sv_base = static_cast<size_t>(sv) * nm;
      if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) {
        std::fill_n(out + sv_base, nm, 0.0f);
        if (dw_out) std::fill_n(dw_out + sv_base, nm, 0.0f);
        continue;
      }
      for (int node = 0; node < sn.n_nodes; ++node) {
        for (int mode = 0; mode < sn.n_modes; ++mode) {
          const size_t flat_idx =
              sv_base + static_cast<size_t>(node) * static_cast<size_t>(sn.n_modes) +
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
          if (dw_out) dw_out[flat_idx] = static_cast<float>(dw);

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

  // ---------------------- Ring & ROI Pooling Helpers ----------------------

  void pool_plane_to_roi(const CompiledSubnet &sn, const float *plane,
                         float *roi_out) const {
    const int n_rois = sn.n_rois;
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t roi_modes =
        static_cast<size_t>(n_rois) * static_cast<size_t>(n_modes);
    roi_acc_buf_.assign(roi_modes, 0.0);
    for (int v = 0; v < n_nodes; ++v) {
      const int r = sn.region_mapping[static_cast<size_t>(v)];
      const float *src_row =
          plane + static_cast<size_t>(v) * static_cast<size_t>(n_modes);
      double *dst_row =
          roi_acc_buf_.data() + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
      for (int m = 0; m < n_modes; ++m) {
        dst_row[m] += static_cast<double>(src_row[m]);
      }
    }
    for (int r = 0; r < n_rois; ++r) {
      const double inv =
          static_cast<double>(sn.inv_roi_counts[static_cast<size_t>(r)]);
      const double *src_row =
          roi_acc_buf_.data() + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
      float *dst_row =
          roi_out + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
      for (int m = 0; m < n_modes; ++m) {
        dst_row[m] = static_cast<float>(src_row[m] * inv);
      }
    }
  }

  void pool_svar_to_roi(size_t s, const float *x_ptr, int sv,
                        float *roi_out) const {
    const CompiledSubnet &sn = work_net_.subnets[s];
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    pool_plane_to_roi(sn, x_ptr + static_cast<size_t>(sv) * nm, roi_out);
  }

  void scatter_roi_adj_to_svar(const CompiledSubnet &sn, const double *adj_roi,
                               double *adj_svar_plane) const {
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    for (int v = 0; v < n_nodes; ++v) {
      const int r = sn.region_mapping[static_cast<size_t>(v)];
      const double inv =
          static_cast<double>(sn.inv_roi_counts[static_cast<size_t>(r)]);
      const double *src_r =
          adj_roi + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
      double *dst_v =
          adj_svar_plane + static_cast<size_t>(v) * static_cast<size_t>(n_modes);
      for (int m = 0; m < n_modes; ++m) {
        dst_v[m] += src_r[m] * inv;
      }
    }
  }

  void prefill_ring_from_state(size_t s) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_nm =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *x = states_[s].data();
    float *ring = hist_rings_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) roi_tmp_buf_.resize(hist_nm);
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * nm;
      }
      for (size_t i = 0; i < hist_nm; ++i) {
        float *dst = ring + (c * hist_nm + i) * static_cast<size_t>(sn.H_cap);
        std::fill_n(dst, sn.H_cap, src[i]);
      }
    }
  }

  void push_state_to_ring(size_t s, uint32_t slot, float *save_prev_slot) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_nm =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *x = states_[s].data();
    float *ring = hist_rings_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) roi_tmp_buf_.resize(hist_nm);
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * nm;
      }
      for (size_t i = 0; i < hist_nm; ++i) {
        const size_t off = (c * hist_nm + i) * static_cast<size_t>(sn.H_cap) + slot;
        if (save_prev_slot != nullptr) {
          save_prev_slot[c * hist_nm + i] = ring[off];
        }
        ring[off] = src[i];
      }
    }
  }

  void undo_push_state_to_ring(size_t s, uint32_t slot,
                               const float *prev_slot_vals) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_nm =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    float *ring = hist_rings_[s].data();
    double *adj_ring = adj_hist_rings_[s].data();
    double *adj_x = adj_states_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) roi_adj_tmp_buf_.resize(hist_nm);

    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      for (size_t i = 0; i < hist_nm; ++i) {
        const size_t off = (c * hist_nm + i) * static_cast<size_t>(sn.H_cap) + slot;
        const double g = adj_ring[off];
        adj_ring[off] = 0.0;
        ring[off] = prev_slot_vals[c * hist_nm + i];
        if (pool_roi) {
          roi_adj_tmp_buf_[i] = g;
        } else {
          adj_x[static_cast<size_t>(sv) * nm + i] += g;
        }
      }
      if (pool_roi) {
        scatter_roi_adj_to_svar(sn, roi_adj_tmp_buf_.data(),
                                adj_x + static_cast<size_t>(sv) * nm);
      }
    }
  }

  void drain_initial_ring_adjoint(size_t s) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_nm =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    double *adj_ring = adj_hist_rings_[s].data();
    double *adj_x0 = adj_states_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) roi_adj_tmp_buf_.resize(hist_nm);

    const auto *fixed_mask =
        (s < fixed_hist_slot_mask_.size() && !fixed_hist_slot_mask_[s].empty())
            ? &fixed_hist_slot_mask_[s]
            : nullptr;

    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      for (size_t i = 0; i < hist_nm; ++i) {
        double sum_g = 0.0;
        const size_t base = (c * hist_nm + i) * static_cast<size_t>(sn.H_cap);
        for (uint32_t slot = 0u; slot < sn.H_cap; ++slot) {
          if (fixed_mask == nullptr || (*fixed_mask)[slot] == 0u) {
            sum_g += adj_ring[base + slot];
          }
          adj_ring[base + slot] = 0.0;
        }
        if (pool_roi) {
          roi_adj_tmp_buf_[i] = sum_g;
        } else {
          adj_x0[static_cast<size_t>(sv) * nm + i] += sum_g;
        }
      }
      if (pool_roi) {
        scatter_roi_adj_to_svar(sn, roi_adj_tmp_buf_.data(),
                                adj_x0 + static_cast<size_t>(sv) * nm);
      }
    }
  }

  // ----------------------- Forward Dfun & Stimuli -------------------------

  void eval_dfun(size_t s, float *dx_out, const float *x_in,
                 const float *c_in) const {
    const CompiledSubnet &sn = work_net_.subnets[s];
    if (sn.has_local_coupling) {
      eval_local_coupling_channels(sn, x_in, lc_src_buf_, lc_val_buf_);
    }
    const float *derived =
        sn.derived_data.empty() ? nullptr : sn.derived_data.data();
    const float *lc = sn.has_local_coupling ? lc_val_buf_.data() : nullptr;
    const int n_lc = sn.has_local_coupling ? sn.n_lc_channels : 0;
    const float *p_ptr = sn.params.empty() ? nullptr : sn.params.data();
    if (sn.has_neural_ode) {
      tvb::eval_neural_ode_dfun_with_isa<1>(
          exec_isa_, &sn.neural_ode.desc, sn.neural_ode.weights.data(),
          sn.n_nodes, sn.n_modes, x_in, c_in, p_ptr, lc, dx_out);
      return;
    }
    if (sn.custom_kernel != nullptr && sn.custom_kernel->fn != nullptr) {
      const tvb::tvb_generic_fn_t fn = sn.custom_kernel->fn;
      for (int j = 0; j < sn.n_nodes; ++j) {
        for (int m = 0; m < sn.n_modes; ++m) {
          if (!fn(sn.model_id, dx_out, x_in, j, m, sn.n_nodes, sn.n_modes,
                  c_in, p_ptr, sn.n_parm, 1)) {
            throw std::runtime_error(
                "AdjointRunner::eval_dfun: custom kernel failed");
          }
        }
      }
      return;
    }
    const int handled = tvb::eval_dfun_with_isa<1>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_modes, sn.n_parm, sn.n_svar,
        sn.n_cvar, x_in, c_in, p_ptr, derived, lc, n_lc, dx_out);
    if (handled == 0) {
      throw std::runtime_error(
          "AdjointRunner::eval_dfun: unsupported model_id " +
          std::to_string(sn.model_id));
    }
  }

  void eval_dfun_vjp(size_t s, const float *x_in, const float *c_in,
                     const double *adj_dx_in, double *adj_x_out,
                     double *adj_c_out) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    if (sn.custom_kernel != nullptr) {
      throw std::invalid_argument(
          "AdjointRunner: differentiation through custom C kernels is not supported");
    }
    const size_t x_sz = states_[s].size();
    const size_t c_sz = coupling_[s].size();
    if (sn.has_local_coupling) {
      eval_local_coupling_channels(sn, x_in, lc_src_buf_, lc_val_buf_);
      std::fill(adj_lc_[s].begin(), adj_lc_[s].end(), 0.0f);
    }

    tmp_adj_dx_f32_.resize(x_sz);
    for (size_t k = 0; k < x_sz; ++k) {
      tmp_adj_dx_f32_[k] = static_cast<float>(adj_dx_in[k]);
    }
    tmp_adj_x_f32_.assign(x_sz, 0.0f);
    tmp_adj_c_f32_.assign(c_sz, 0.0f);

    const float *derived =
        sn.derived_data.empty() ? nullptr : sn.derived_data.data();
    const float *lc = sn.has_local_coupling ? lc_val_buf_.data() : nullptr;
    const int n_lc = sn.has_local_coupling ? sn.n_lc_channels : 0;
    const float *p_ptr = sn.params.empty() ? nullptr : sn.params.data();
    const bool need_codim3_p =
        derived_specs_[s].has_value() && derived_specs_[s]->has_codim3_arc &&
        sn.model_name == "EpileptorCodim3";
    double *adj_p =
        (cfg_.want_grad_subnet_params || need_codim3_p) &&
                !grad_subnet_params_[s].empty()
            ? grad_subnet_params_[s].data()
            : nullptr;
    double *adj_drv =
        (!grad_subnet_derived_[s].empty()) ? grad_subnet_derived_[s].data()
                                           : nullptr;
    float *adj_lc_ptr =
        (sn.has_local_coupling && !adj_lc_[s].empty()) ? adj_lc_[s].data()
                                                       : nullptr;

    if (sn.has_neural_ode) {
      double *adj_w = (cfg_.want_grad_neural_ode_weights &&
                       !grad_neural_ode_weights_[s].empty())
                          ? grad_neural_ode_weights_[s].data()
                          : nullptr;
      tvb::neural_ode_vjp(
          &sn.neural_ode.desc, sn.neural_ode.weights.data(), sn.n_nodes,
          sn.n_modes, x_in, c_in, p_ptr, lc, tmp_adj_dx_f32_.data(),
          tmp_adj_x_f32_.data(), c_sz > 0u ? tmp_adj_c_f32_.data() : nullptr,
          adj_p, adj_lc_ptr, adj_w);
    } else {
      ad::eval_model_vjp(
          sn.model_id, sn.n_nodes, sn.n_modes, sn.n_svar, sn.n_cvar, sn.n_parm,
          n_lc, x_in, c_in, p_ptr, derived, sn.derived_data.size(), lc,
          tmp_adj_dx_f32_.data(), tmp_adj_x_f32_.data(),
          c_sz > 0u ? tmp_adj_c_f32_.data() : nullptr, adj_p, adj_lc_ptr, nullptr,
          adj_drv);
    }

    if (sn.has_local_coupling && adj_lc_ptr != nullptr) {
      ad::eval_subnet_local_coupling_vjp(sn, x_in, adj_lc_ptr,
                                         tmp_adj_x_f32_.data(), adj_p);
    }

    if (adj_x_out != nullptr) {
      for (size_t k = 0; k < x_sz; ++k) {
        adj_x_out[k] += static_cast<double>(tmp_adj_x_f32_[k]);
      }
    }
    if (adj_c_out != nullptr) {
      for (size_t k = 0; k < c_sz; ++k) {
        adj_c_out[k] += static_cast<double>(tmp_adj_c_f32_[k]);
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
    const CompiledSubnet &sn = work_net_.subnets[s];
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

  bool compute_state_deriv_stimuli(size_t s, uint64_t subnet_abs_step_0based,
                                   uint64_t stim_step_cur) {
    const CompiledSubnet &sn = work_net_.subnets[s];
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

  void accumulate_coupling_stimuli_vjp(size_t s, uint64_t t_abs_cur,
                                       uint64_t stim_step_cur,
                                       const double *adj_c) {
    if (!cfg_.want_grad_stim_scales || s >= grad_stim_scales_.size() ||
        grad_stim_scales_[s].empty() || adj_c == nullptr) {
      return;
    }
    const CompiledSubnet &sn = work_net_.subnets[s];
    const CompiledSubnet &base_sn = base_net_->subnets[s];
    for (size_t st_i = 0u; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::CouplingSlot) continue;
      const uint64_t idx =
          (st.continuous_time ? t_abs_cur : stim_step_cur) + 1u;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      const CompiledStim &base_st = base_sn.stimuli[st_i];
      double g_acc = 0.0;
      for (int cv : st.target_indices) {
        const double *cv_base =
            adj_c + static_cast<size_t>(cv) * static_cast<size_t>(sn.n_nodes) *
                        static_cast<size_t>(sn.n_modes);
        for (int j = 0; j < sn.n_nodes; ++j) {
          const double w_base =
              static_cast<double>(base_st.spatial_weights[static_cast<size_t>(j)]) *
              static_cast<double>(amp);
          const double *row =
              cv_base + static_cast<size_t>(j) * static_cast<size_t>(sn.n_modes);
          for (int m = 0; m < sn.n_modes; ++m) g_acc += w_base * row[m];
        }
      }
      grad_stim_scales_[s][st_i] += g_acc;
    }
  }

  void accumulate_state_deriv_stimuli_vjp(size_t s,
                                          uint64_t subnet_abs_step_0based,
                                          uint64_t stim_step_cur,
                                          const double *adj_sd) {
    if (!cfg_.want_grad_stim_scales || s >= grad_stim_scales_.size() ||
        grad_stim_scales_[s].empty() || adj_sd == nullptr) {
      return;
    }
    const CompiledSubnet &sn = work_net_.subnets[s];
    const CompiledSubnet &base_sn = base_net_->subnets[s];
    for (size_t st_i = 0u; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::StateDerivative) continue;
      const uint64_t idx =
          st.continuous_time ? subnet_abs_step_0based : stim_step_cur;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      const CompiledStim &base_st = base_sn.stimuli[st_i];
      double g_acc = 0.0;
      for (int sv : st.target_indices) {
        if (!sn.all_svars_integrated &&
            sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) {
          continue;
        }
        const double *sv_base =
            adj_sd + static_cast<size_t>(sv) * static_cast<size_t>(sn.n_nodes) *
                         static_cast<size_t>(sn.n_modes);
        for (int j = 0; j < sn.n_nodes; ++j) {
          const double w_base =
              static_cast<double>(base_st.spatial_weights[static_cast<size_t>(j)]) *
              static_cast<double>(amp);
          const double *row =
              sv_base + static_cast<size_t>(j) * static_cast<size_t>(sn.n_modes);
          for (int m = 0; m < sn.n_modes; ++m) g_acc += w_base * row[m];
        }
      }
      grad_stim_scales_[s][st_i] += g_acc;
    }
  }

  void accumulate_stim_sd_masked(size_t s, const CompiledSubnet &sn,
                                 uint64_t sub_step_0, uint64_t stim_step_cur,
                                 const double *adj_vec_a,
                                 const double *adj_vec_b, double scale) {
    if (!cfg_.want_grad_stim_scales || s >= grad_stim_scales_.size() ||
        grad_stim_scales_[s].empty()) {
      return;
    }
    const size_t n = states_[s].size();
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    adj_sd_buf_.assign(n, 0.0);
    auto fill_range = [&](size_t beg, size_t end) {
      if (adj_vec_b != nullptr) {
        for (size_t k = beg; k < end; ++k) {
          adj_sd_buf_[k] = scale * (adj_vec_a[k] + adj_vec_b[k]);
        }
      } else {
        for (size_t k = beg; k < end; ++k) {
          adj_sd_buf_[k] = scale * adj_vec_a[k];
        }
      }
    };
    if (sn.all_svars_integrated) {
      fill_range(size_t{0}, n);
    } else {
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) continue;
        const size_t beg = static_cast<size_t>(sv) * nm;
        fill_range(beg, beg + nm);
      }
    }
    accumulate_state_deriv_stimuli_vjp(s, sub_step_0, stim_step_cur,
                                       adj_sd_buf_.data());
  }

  // ---------------------- Projections: Forward & VJP ----------------------

  void apply_projection(const CompiledProjection &p, uint64_t t_abs_cur,
                        bool stage2,
                        std::vector<std::vector<float>> *dst_coupling = nullptr) {
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = work_net_.subnets[src_i];
    const CompiledSubnet &tgt = work_net_.subnets[tgt_i];

    const float *src_ring = hist_rings_[src_i].data();
    const float *src_xi = xi_[src_i].data();
    const float *tgt_x = stage2 ? xi_[tgt_i].data() : states_[tgt_i].data();
    float *tgt_c =
        (dst_coupling != nullptr ? (*dst_coupling)[tgt_i] : coupling_[tgt_i])
            .data();

    const uint64_t Hm1 = static_cast<uint64_t>(src.H_cap - 1u);
    const uint32_t Ksrc = src.K;
    const bool interp = (!stage2) && (Ksrc > 1u) && (!p.is_intra);
    const bool has_delay_interp =
        (p.delay_interp != DelayInterp::Nearest && !p.lengths.empty() &&
         p.cv > 0.0f && src.dt > 0.0);
    const uint64_t t1 = t_abs_cur + 1u;

    const int n_rows = p.n_csr_rows;
    const int n_src_ring = src.hist_n_nodes;
    const int nn_tgt = tgt.n_nodes;
    const int nms = src.n_modes;
    const int nmt = tgt.n_modes;
    const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
    const bool src_is_roi = (src.hist_space == SpaceKind::RoiPooled);
    const int cfun_id = static_cast<int>(p.coupling_kind);
    const float *cfp = p.coupling_params.data();

    if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
      const size_t roi_modes =
          static_cast<size_t>(n_src_ring) * static_cast<size_t>(nms);
      src_xi_roi_buf_.resize(src.hist_cvars.size() * roi_modes);
      for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
        pool_svar_to_roi(src_i, src_xi, src.hist_cvars[c],
                         src_xi_roi_buf_.data() + c * roi_modes);
      }
    }

    auto read_src_val = [&](int src_node, int m, int raw_sv, int hslot,
                            uint32_t d) -> float {
      if (stage2) {
        if (d == 0u) {
          if (src_is_roi) {
            return src_xi_roi_buf_[(static_cast<size_t>(hslot) *
                                        static_cast<size_t>(n_src_ring) +
                                    static_cast<size_t>(src_node)) *
                                       static_cast<size_t>(nms) +
                                   static_cast<size_t>(m)];
          }
          return src_xi[(static_cast<size_t>(raw_sv) *
                             static_cast<size_t>(src.n_nodes) +
                         static_cast<size_t>(src_node)) *
                            static_cast<size_t>(nms) +
                        static_cast<size_t>(m)];
        }
        const uint32_t slot =
            static_cast<uint32_t>((t_abs_cur - static_cast<uint64_t>(d)) & Hm1);
        return src_ring[((static_cast<size_t>(hslot) *
                              static_cast<size_t>(n_src_ring) +
                          static_cast<size_t>(src_node)) *
                             static_cast<size_t>(nms) +
                         static_cast<size_t>(m)) *
                            static_cast<size_t>(src.H_cap) +
                        slot];
      }
      const size_t base =
          ((static_cast<size_t>(hslot) * static_cast<size_t>(n_src_ring) +
            static_cast<size_t>(src_node)) *
               static_cast<size_t>(nms) +
           static_cast<size_t>(m)) *
          static_cast<size_t>(src.H_cap);
      if (interp) {
        const uint64_t ii = (t1 - 1u) / Ksrc - static_cast<uint64_t>(d);
        const uint32_t s0 = static_cast<uint32_t>((ii - 1u) & Hm1);
        const uint32_t s1 = static_cast<uint32_t>(ii & Hm1);
        const float alpha = (d == 0u)
                                ? 0.0f
                                : static_cast<float>((t1 - 1u) % Ksrc) /
                                      static_cast<float>(Ksrc);
        const float b0 = src_ring[base + s0];
        const float b1 = src_ring[base + s1];
        return b0 + alpha * (b1 - b0);
      }
      const uint64_t intra_base =
          (work_net_.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      const uint32_t slot = static_cast<uint32_t>(
          (intra_base - static_cast<uint64_t>(d)) & Hm1);
      return src_ring[base + slot];
    };

    auto read_src_edge = [&](int src_node, int m, int raw_sv, int hslot,
                             int nz) -> float {
      if (!has_delay_interp) {
        return read_src_val(
            src_node, m, raw_sv, hslot,
            static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]));
      }
      const double tau =
          static_cast<double>(p.lengths[static_cast<size_t>(nz)]) /
          (static_cast<double>(p.cv) * src.dt);
      const int64_t k0 = static_cast<int64_t>(std::floor(tau));
      const double a = tau - static_cast<double>(k0);
      auto tap = [&](int64_t d_tap) -> float {
        const uint32_t dc = (d_tap > 0) ? static_cast<uint32_t>(d_tap) : 0u;
        return read_src_val(src_node, m, raw_sv, hslot, dc);
      };
      if (p.delay_interp == DelayInterp::Linear) {
        return static_cast<float>((1.0 - a) * tap(k0) + a * tap(k0 + 1));
      }
      const float ym1 = tap(k0 - 1);
      const float y0 = tap(k0);
      const float y1 = tap(k0 + 1);
      const float y2 = tap(k0 + 2);
      const double a2 = a * a;
      const double a3 = a2 * a;
      const double wm1 = -0.5 * a + a2 - 0.5 * a3;
      const double w0 = 1.0 - 2.5 * a2 + 1.5 * a3;
      const double w1 = 0.5 * a + 2.0 * a2 - 1.5 * a3;
      const double w2 = -0.5 * a2 + 0.5 * a3;
      return static_cast<float>(wm1 * ym1 + w0 * y0 + w1 * y1 + w2 * y2);
    };

    for (const CompiledChannel &ch : p.channels) {
      float *out = tgt_c + static_cast<size_t>(ch.tgt_cvar) *
                               static_cast<size_t>(nn_tgt) *
                               static_cast<size_t>(nmt);
      const size_t n_scv = ch.src_cvars.size();

      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const double H = static_cast<double>(cfp[0]);
        const double Q = static_cast<double>(cfp[1]);
        const double G = static_cast<double>(cfp[2]);
        const double P = static_cast<double>(cfp[3]);
        const bool globalT = (cfp[5] != 0.0f);
        const int N = n_rows;

        if (globalT) {
          ps_theta_col_buf_.assign(
              static_cast<size_t>(N) * static_cast<size_t>(nms), 0.0f);
          for (int j = 0; j < N; ++j) {
            const int i0 = p.indptr[static_cast<size_t>(j)];
            const int i1 = p.indptr[static_cast<size_t>(j + 1)];
            for (int nz = i0; nz < i1; ++nz) {
              if (p.indices[static_cast<size_t>(nz)] == 0) {
                for (int m = 0; m < nms; ++m) {
                  ps_theta_col_buf_[static_cast<size_t>(j) * nms + m] =
                      read_src_edge(0, m, ch.src_cvars[1],
                                    ch.hist_cvar_slots[1], nz);
                }
                break;
              }
            }
          }
        }
        ps_c0_buf_.assign(static_cast<size_t>(N) * nms, 0.0f);
        diag_ps_buf_.assign(static_cast<size_t>(N), 0.0f);
        for (int k = 0; k < N; ++k) {
          if (globalT) {
            const double thr0 =
                static_cast<double>(ps_theta_col_buf_[static_cast<size_t>(k) * nms]);
            diag_ps_buf_[static_cast<size_t>(k)] =
                static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
          } else {
            diag_ps_buf_[static_cast<size_t>(k)] = static_cast<float>(H * Q);
          }
        }
        for (int i = 0; i < N; ++i) {
          const int i0 = p.indptr[static_cast<size_t>(i)];
          const int i1 = p.indptr[static_cast<size_t>(i + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const int j = p.indices[static_cast<size_t>(nz)];
            const float w = p.weights[static_cast<size_t>(nz)];
            for (int m = 0; m < nms; ++m) {
              const double x0 = static_cast<double>(
                  read_src_edge(j, m, ch.src_cvars[0], ch.hist_cvar_slots[0], nz));
              const double thr =
                  globalT
                      ? static_cast<double>(
                            ps_theta_col_buf_[static_cast<size_t>(j) * nms + m])
                      : static_cast<double>(read_src_edge(
                            j, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz));
              const float a_ij =
                  static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
              ps_c0_buf_[static_cast<size_t>(j) * nms + m] += w * a_ij;
              if (i == j && m == 0) diag_ps_buf_[static_cast<size_t>(i)] = a_ij;
            }
          }
        }
        if (globalT && N > 0) {
          double sum_a = 0.0;
          for (int k = 0; k < N; ++k) sum_a += diag_ps_buf_[static_cast<size_t>(k)];
          std::fill(diag_ps_buf_.begin(), diag_ps_buf_.end(),
                    static_cast<float>(sum_a / static_cast<double>(N)));
        }
        const float c_scale = p.scale * ch.target_scale;
        if (roi_rows) {
          roi_c_buf_.resize(static_cast<size_t>(N) * nmt);
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              float acc = 0.0f;
              for (int m = 0; m < nms; ++m) {
                acc += ps_c0_buf_[static_cast<size_t>(r) * nms + m] *
                       p.mode_map[static_cast<size_t>(m) * nmt + mt];
              }
              roi_c_buf_[static_cast<size_t>(r) * nmt + mt] = c_scale * acc;
            }
          }
          for (int v = 0; v < nn_tgt; ++v) {
            const int r = tgt.region_mapping[static_cast<size_t>(v)];
            for (int mt = 0; mt < nmt; ++mt) {
              out[static_cast<size_t>(v) * nmt + mt] +=
                  roi_c_buf_[static_cast<size_t>(r) * nmt + mt];
            }
          }
        } else {
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              float acc = 0.0f;
              for (int m = 0; m < nms; ++m) {
                acc += ps_c0_buf_[static_cast<size_t>(r) * nms + m] *
                       p.mode_map[static_cast<size_t>(m) * nmt + mt];
              }
              out[static_cast<size_t>(r) * nmt + mt] += c_scale * acc;
            }
          }
        }
        if (tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
          float *out_c1 = tgt_c + static_cast<size_t>(nn_tgt) * nmt;
          if (roi_rows) {
            for (int v = 0; v < nn_tgt; ++v) {
              const int r = tgt.region_mapping[static_cast<size_t>(v)];
              const float v1 = c_scale * diag_ps_buf_[static_cast<size_t>(r)];
              for (int mt = 0; mt < nmt; ++mt) {
                out_c1[static_cast<size_t>(v) * nmt + mt] += v1;
              }
            }
          } else {
            for (int r = 0; r < N; ++r) {
              const float v1 = c_scale * diag_ps_buf_[static_cast<size_t>(r)];
              for (int mt = 0; mt < nmt; ++mt) {
                out_c1[static_cast<size_t>(r) * nmt + mt] += v1;
              }
            }
          }
        }
        continue;
      }

      const bool is_ps_mosaic_dyn =
          (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
      const bool any_gT = is_ps_mosaic_dyn && (cfp[5] != 0.0f) && (n_scv >= 2u);
      if (any_gT) {
        gthr_buf_.assign(static_cast<size_t>(nms), 0.0f);
        const int nnz_total = p.indptr.empty() ? 0 : p.indptr.back();
        if (nnz_total > 0) {
          for (int nz = 0; nz < nnz_total; ++nz) {
            const int src_node = p.indices[static_cast<size_t>(nz)];
            for (int m = 0; m < nms; ++m) {
              gthr_buf_[static_cast<size_t>(m)] += read_src_edge(
                  src_node, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz);
            }
          }
          const float inv = 1.0f / static_cast<float>(nnz_total);
          for (int m = 0; m < nms; ++m) gthr_buf_[static_cast<size_t>(m)] *= inv;
        }
      }

      if (!stage2 && !has_delay_interp && nms == 1 && nmt == 1 && !p.has_pre &&
          n_scv == 1u && Ksrc == 1u) {
        const float *sbuf =
            src_ring + static_cast<size_t>(ch.hist_cvar_slots[0]) *
                           static_cast<size_t>(n_src_ring) *
                           static_cast<size_t>(src.H_cap);
        const float ts_scale = p.scale * ch.target_scale * p.mode_map[0];
        if (roi_rows) roi_c_buf_.resize(static_cast<size_t>(n_rows));
        for (int j = 0; j < n_rows; ++j) {
          float cx = 0.0f;
          const int i0 = p.indptr[static_cast<size_t>(j)];
          const int i1 = p.indptr[static_cast<size_t>(j + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const uint32_t slot = static_cast<uint32_t>(
                (t_abs_cur - 1u -
                 static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)])) &
                Hm1);
            const int src_node = p.indices[static_cast<size_t>(nz)];
            cx += p.weights[static_cast<size_t>(nz)] *
                  sbuf[static_cast<size_t>(src_node) *
                           static_cast<size_t>(src.H_cap) +
                       slot];
          }
          tvb::cfun_post<1>(cfun_id, &cx, cfp);
          if (roi_rows) {
            roi_c_buf_[static_cast<size_t>(j)] = ts_scale * cx;
          } else {
            out[static_cast<size_t>(j)] += ts_scale * cx;
          }
        }
        if (roi_rows) {
          for (int v = 0; v < nn_tgt; ++v) {
            out[static_cast<size_t>(v)] +=
                roi_c_buf_[static_cast<size_t>(tgt.region_mapping[static_cast<size_t>(v)])];
          }
        }
        continue;
      }

      if (xi_tgt_buf_.size() < static_cast<size_t>(nmt))
        xi_tgt_buf_.resize(static_cast<size_t>(nmt));
      if (cx_buf_.size() < static_cast<size_t>(nms))
        cx_buf_.resize(static_cast<size_t>(nms));
      const size_t n_v = std::max<size_t>(n_scv, 2u);
      if (v_buf_.size() < n_v) v_buf_.resize(n_v);

      int tgt_hist_slot = -1;
      if (p.has_pre && work_net_.profile == ScientificProfile::ClassicCompat &&
          p.is_intra && !stage2 && Ksrc == 1u) {
        for (size_t hc = 0; hc < src.hist_cvars.size(); ++hc) {
          if (src.hist_cvars[hc] == ch.tgt_state_cvar) {
            tgt_hist_slot = static_cast<int>(hc);
            break;
          }
        }
      }
      const bool use_hist_xi = (tgt_hist_slot >= 0);
      const bool tgt_state_is_roi =
          (p.has_pre && !use_hist_xi &&
           p.tgt_state_space == SpaceKind::RoiPooled);
      if (tgt_state_is_roi) {
        tgt_x_roi_buf_.resize(static_cast<size_t>(tgt.n_rois) * nmt);
        pool_svar_to_roi(tgt_i, tgt_x, ch.tgt_state_cvar, tgt_x_roi_buf_.data());
      }
      if (roi_rows) roi_c_buf_.resize(static_cast<size_t>(n_rows) * nmt);

      for (int j = 0; j < n_rows; ++j) {
        if (p.has_pre) {
          if (use_hist_xi) {
            for (int m = 0; m < nmt; ++m) {
              xi_tgt_buf_[m] = read_src_val(j, m, ch.tgt_state_cvar, tgt_hist_slot, 0u);
            }
          } else if (tgt_state_is_roi) {
            for (int m = 0; m < nmt; ++m) {
              xi_tgt_buf_[m] = tgt_x_roi_buf_[static_cast<size_t>(j) * nmt + m];
            }
          } else {
            for (int m = 0; m < nmt; ++m) {
              xi_tgt_buf_[m] = tgt_x[(static_cast<size_t>(ch.tgt_state_cvar) *
                                          static_cast<size_t>(nn_tgt) +
                                      static_cast<size_t>(j)) *
                                         nmt +
                                     m];
            }
          }
        }
        std::fill_n(cx_buf_.data(), static_cast<size_t>(nms), 0.0f);
        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const float wgt = p.weights[static_cast<size_t>(nz)];
          for (int m = 0; m < nms; ++m) {
            std::fill_n(v_buf_.data(), n_v, 0.0f);
            for (size_t cv = 0; cv < n_scv; ++cv) {
              v_buf_[cv] = read_src_edge(src_node, m, ch.src_cvars[cv],
                                         ch.hist_cvar_slots[cv], nz);
            }
            if (p.has_pre) {
              if (any_gT) v_buf_[1] = gthr_buf_[m];
              const int xi_m = (m < nmt) ? m : 0;
              tvb::cfun_pre<1>(cfun_id, v_buf_.data(), cfp, &xi_tgt_buf_[xi_m]);
              cx_buf_[m] += wgt * v_buf_[0];
            } else {
              float acc = 0.0f;
              for (size_t cv = 0; cv < n_scv; ++cv) acc += v_buf_[cv];
              cx_buf_[m] += wgt * acc;
            }
          }
        }
        for (int m = 0; m < nms; ++m) {
          tvb::cfun_post<1>(cfun_id, &cx_buf_[m], cfp);
        }
        for (int mt = 0; mt < nmt; ++mt) {
          float acc = 0.0f;
          for (int m = 0; m < nms; ++m) {
            acc += cx_buf_[m] * p.mode_map[static_cast<size_t>(m) * nmt + mt];
          }
          if (roi_rows) {
            roi_c_buf_[static_cast<size_t>(j) * nmt + mt] =
                p.scale * ch.target_scale * acc;
          } else {
            out[static_cast<size_t>(j) * nmt + mt] +=
                p.scale * ch.target_scale * acc;
          }
        }
      }
      if (roi_rows) {
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          for (int mt = 0; mt < nmt; ++mt) {
            out[static_cast<size_t>(v) * nmt + mt] +=
                roi_c_buf_[static_cast<size_t>(r) * nmt + mt];
          }
        }
      }
    }
  }

  void apply_projection_vjp(size_t p_idx, const CompiledProjection &p,
                            uint64_t t_abs_cur, bool stage2,
                            const std::vector<std::vector<double>> &adj_c_src,
                            std::vector<std::vector<double>> &adj_tgt_x_dst) {
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = work_net_.subnets[src_i];
    const CompiledSubnet &tgt = work_net_.subnets[tgt_i];

    const float *src_ring = hist_rings_[src_i].data();
    const float *src_xi = xi_[src_i].data();
    const float *tgt_x = stage2 ? xi_[tgt_i].data() : states_[tgt_i].data();

    double *adj_src_ring = adj_hist_rings_[src_i].data();
    double *adj_src_xi = adj_xi_[src_i].data();
    double *adj_tgt_x = adj_tgt_x_dst[tgt_i].data();
    const double *adj_tgt_c = adj_c_src[tgt_i].data();

    const uint64_t Hm1 = static_cast<uint64_t>(src.H_cap - 1u);
    const uint32_t Ksrc = src.K;
    const bool interp = (!stage2) && (Ksrc > 1u) && (!p.is_intra);
    const bool has_delay_interp =
        (p.delay_interp != DelayInterp::Nearest && !p.lengths.empty() &&
         p.cv > 0.0f && src.dt > 0.0);
    const uint64_t t1 = t_abs_cur + 1u;

    const int n_rows = p.n_csr_rows;
    const int n_src_ring = src.hist_n_nodes;
    const int nn_tgt = tgt.n_nodes;
    const int nms = src.n_modes;
    const int nmt = tgt.n_modes;
    const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
    const bool src_is_roi = (src.hist_space == SpaceKind::RoiPooled);
    const int cfun_id = static_cast<int>(p.coupling_kind);
    const float *cfp = p.coupling_params.data();
    const size_t np_spec = p.n_coupling_params_spec;

    const bool want_cv = cfg_.want_grad_proj_cv && has_delay_interp;
    const bool want_len =
        cfg_.want_grad_proj_lengths && has_delay_interp &&
        !grad_proj_lengths_[p_idx].empty();
    const bool want_w =
        cfg_.want_grad_proj_weights && !grad_proj_weights_[p_idx].empty();
    const bool want_scale = cfg_.want_grad_coupling_scale;
    const bool want_cp = cfg_.want_grad_coupling_params && np_spec > 0u;

    if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
      const size_t roi_modes =
          static_cast<size_t>(n_src_ring) * static_cast<size_t>(nms);
      src_xi_roi_buf_.resize(src.hist_cvars.size() * roi_modes);
      adj_src_xi_roi_buf_.assign(src.hist_cvars.size() * roi_modes, 0.0);
      for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
        pool_svar_to_roi(src_i, src_xi, src.hist_cvars[c],
                         src_xi_roi_buf_.data() + c * roi_modes);
      }
    }

    auto read_src_val = [&](int src_node, int m, int raw_sv, int hslot,
                            uint32_t d) -> double {
      if (stage2) {
        if (d == 0u) {
          if (src_is_roi) {
            return static_cast<double>(
                src_xi_roi_buf_[(static_cast<size_t>(hslot) * n_src_ring +
                                 static_cast<size_t>(src_node)) *
                                    nms +
                                m]);
          }
          return static_cast<double>(
              src_xi[(static_cast<size_t>(raw_sv) * src.n_nodes +
                      static_cast<size_t>(src_node)) *
                         nms +
                     m]);
        }
        const uint32_t slot =
            static_cast<uint32_t>((t_abs_cur - static_cast<uint64_t>(d)) & Hm1);
        return static_cast<double>(
            src_ring[((static_cast<size_t>(hslot) * n_src_ring +
                       static_cast<size_t>(src_node)) *
                          nms +
                      m) *
                         static_cast<size_t>(src.H_cap) +
                     slot]);
      }
      const size_t base =
          ((static_cast<size_t>(hslot) * n_src_ring +
            static_cast<size_t>(src_node)) *
               nms +
           m) *
          static_cast<size_t>(src.H_cap);
      if (interp) {
        const uint64_t ii = (t1 - 1u) / Ksrc - static_cast<uint64_t>(d);
        const uint32_t s0 = static_cast<uint32_t>((ii - 1u) & Hm1);
        const uint32_t s1 = static_cast<uint32_t>(ii & Hm1);
        const double alpha = (d == 0u)
                                 ? 0.0
                                 : static_cast<double>((t1 - 1u) % Ksrc) /
                                       static_cast<double>(Ksrc);
        const double b0 = static_cast<double>(src_ring[base + s0]);
        const double b1 = static_cast<double>(src_ring[base + s1]);
        return b0 + alpha * (b1 - b0);
      }
      const uint64_t intra_base =
          (work_net_.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      const uint32_t slot = static_cast<uint32_t>(
          (intra_base - static_cast<uint64_t>(d)) & Hm1);
      return static_cast<double>(src_ring[base + slot]);
    };

    auto push_src_val_adj = [&](int src_node, int m, int raw_sv, int hslot,
                                uint32_t d, double g) {
      if (g == 0.0) return;
      if (stage2) {
        if (d == 0u) {
          if (src_is_roi) {
            adj_src_xi_roi_buf_[(static_cast<size_t>(hslot) * n_src_ring +
                                 static_cast<size_t>(src_node)) *
                                    nms +
                                m] += g;
          } else {
            adj_src_xi[(static_cast<size_t>(raw_sv) * src.n_nodes +
                        static_cast<size_t>(src_node)) *
                           nms +
                       m] += g;
          }
          return;
        }
        const uint32_t slot =
            static_cast<uint32_t>((t_abs_cur - static_cast<uint64_t>(d)) & Hm1);
        adj_src_ring[((static_cast<size_t>(hslot) * n_src_ring +
                       static_cast<size_t>(src_node)) *
                          nms +
                      m) *
                         static_cast<size_t>(src.H_cap) +
                     slot] += g;
        return;
      }
      const size_t base =
          ((static_cast<size_t>(hslot) * n_src_ring +
            static_cast<size_t>(src_node)) *
               nms +
           m) *
          static_cast<size_t>(src.H_cap);
      if (interp) {
        const uint64_t ii = (t1 - 1u) / Ksrc - static_cast<uint64_t>(d);
        const uint32_t s0 = static_cast<uint32_t>((ii - 1u) & Hm1);
        const uint32_t s1 = static_cast<uint32_t>(ii & Hm1);
        const double alpha = (d == 0u)
                                 ? 0.0
                                 : static_cast<double>((t1 - 1u) % Ksrc) /
                                       static_cast<double>(Ksrc);
        adj_src_ring[base + s0] += (1.0 - alpha) * g;
        adj_src_ring[base + s1] += alpha * g;
        return;
      }
      const uint64_t intra_base =
          (work_net_.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      const uint32_t slot = static_cast<uint32_t>(
          (intra_base - static_cast<uint64_t>(d)) & Hm1);
      adj_src_ring[base + slot] += g;
    };

    auto read_src_edge = [&](int src_node, int m, int raw_sv, int hslot,
                             int nz) -> double {
      if (!has_delay_interp) {
        return read_src_val(
            src_node, m, raw_sv, hslot,
            static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]));
      }
      const double tau =
          static_cast<double>(p.lengths[static_cast<size_t>(nz)]) /
          (static_cast<double>(p.cv) * src.dt);
      const int64_t k0 = static_cast<int64_t>(std::floor(tau));
      const double a = tau - static_cast<double>(k0);
      auto tap = [&](int64_t d_tap) -> double {
        const uint32_t dc = (d_tap > 0) ? static_cast<uint32_t>(d_tap) : 0u;
        return read_src_val(src_node, m, raw_sv, hslot, dc);
      };
      if (p.delay_interp == DelayInterp::Linear) {
        return (1.0 - a) * tap(k0) + a * tap(k0 + 1);
      }
      const double ym1 = tap(k0 - 1);
      const double y0 = tap(k0);
      const double y1 = tap(k0 + 1);
      const double y2 = tap(k0 + 2);
      const double a2 = a * a;
      const double a3 = a2 * a;
      const double wm1 = -0.5 * a + a2 - 0.5 * a3;
      const double w0 = 1.0 - 2.5 * a2 + 1.5 * a3;
      const double w1 = 0.5 * a + 2.0 * a2 - 1.5 * a3;
      const double w2 = -0.5 * a2 + 0.5 * a3;
      return wm1 * ym1 + w0 * y0 + w1 * y1 + w2 * y2;
    };

    auto push_src_edge_adj = [&](int src_node, int m, int raw_sv, int hslot,
                                 int nz, double g) {
      if (g == 0.0) return;
      if (!has_delay_interp) {
        push_src_val_adj(
            src_node, m, raw_sv, hslot,
            static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]), g);
        return;
      }
      const double tau =
          static_cast<double>(p.lengths[static_cast<size_t>(nz)]) /
          (static_cast<double>(p.cv) * src.dt);
      const int64_t k0 = static_cast<int64_t>(std::floor(tau));
      const double a = tau - static_cast<double>(k0);
      auto tap = [&](int64_t d_tap) -> double {
        const uint32_t dc = (d_tap > 0) ? static_cast<uint32_t>(d_tap) : 0u;
        return read_src_val(src_node, m, raw_sv, hslot, dc);
      };
      auto push_tap = [&](int64_t d_tap, double w_tap) {
        const uint32_t dc = (d_tap > 0) ? static_cast<uint32_t>(d_tap) : 0u;
        push_src_val_adj(src_node, m, raw_sv, hslot, dc, g * w_tap);
      };
      double dy_dtau = 0.0;
      if (p.delay_interp == DelayInterp::Linear) {
        push_tap(k0, 1.0 - a);
        push_tap(k0 + 1, a);
        if (want_cv || want_len) dy_dtau = tap(k0 + 1) - tap(k0);
      } else {
        const double a2 = a * a;
        const double a3 = a2 * a;
        push_tap(k0 - 1, -0.5 * a + a2 - 0.5 * a3);
        push_tap(k0, 1.0 - 2.5 * a2 + 1.5 * a3);
        push_tap(k0 + 1, 0.5 * a + 2.0 * a2 - 1.5 * a3);
        push_tap(k0 + 2, -0.5 * a2 + 0.5 * a3);
        if (want_cv || want_len) {
          const double ym1 = tap(k0 - 1), y0 = tap(k0), y1 = tap(k0 + 1),
                       y2 = tap(k0 + 2);
          dy_dtau = (-0.5 + 2.0 * a - 1.5 * a2) * ym1 +
                    (-5.0 * a + 4.5 * a2) * y0 +
                    (0.5 + 4.0 * a - 4.5 * a2) * y1 +
                    (-a + 1.5 * a2) * y2;
        }
      }
      if (want_cv) {
        grad_proj_cv_[p_idx] +=
            g * dy_dtau * (-tau / static_cast<double>(p.cv));
      }
      if (want_len) {
        grad_proj_lengths_[p_idx][static_cast<size_t>(nz)] +=
            g * dy_dtau / (static_cast<double>(p.cv) * src.dt);
      }
    };

    // Dual<double, 8> evaluator for cfun_pre / cfun_post derivatives.
    using D8 = ad::Dual<double, 8>;

    for (size_t ch_idx = p.channels.size(); ch_idx-- > 0;) {
      const CompiledChannel &ch = p.channels[ch_idx];
      const double *adj_out =
          adj_tgt_c + static_cast<size_t>(ch.tgt_cvar) * nn_tgt * nmt;
      const size_t n_scv = ch.src_cvars.size();

      // Special case: two-output PreSigmoidalClassicDynamic
      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const int N = n_rows;
        const double H = static_cast<double>(cfp[0]);
        const double Q = static_cast<double>(cfp[1]);
        const double G = static_cast<double>(cfp[2]);
        const double P = static_cast<double>(cfp[3]);
        const bool globalT = (cfp[5] != 0.0f);
        const double c_scale =
            static_cast<double>(p.scale) * static_cast<double>(ch.target_scale);

        if (globalT) {
          ps_theta_col_buf_.assign(static_cast<size_t>(N) * nms, 0.0f);
          for (int j = 0; j < N; ++j) {
            const int i0 = p.indptr[static_cast<size_t>(j)];
            const int i1 = p.indptr[static_cast<size_t>(j + 1)];
            for (int nz = i0; nz < i1; ++nz) {
              if (p.indices[static_cast<size_t>(nz)] == 0) {
                for (int m = 0; m < nms; ++m) {
                  ps_theta_col_buf_[static_cast<size_t>(j) * nms + m] =
                      static_cast<float>(read_src_edge(
                          0, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz));
                }
                break;
              }
            }
          }
        }
        ps_c0_buf_.assign(static_cast<size_t>(N) * nms, 0.0f);
        diag_ps_buf_.assign(static_cast<size_t>(N), 0.0f);
        has_self_diag_buf_.assign(static_cast<size_t>(N), 0u);
        auto &has_self_diag = has_self_diag_buf_;
        for (int k = 0; k < N; ++k) {
          const double thr0 =
              globalT ? static_cast<double>(ps_theta_col_buf_[static_cast<size_t>(k) * nms])
                      : 0.0;
          diag_ps_buf_[static_cast<size_t>(k)] =
              static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
        }
        for (int i = 0; i < N; ++i) {
          const int i0 = p.indptr[static_cast<size_t>(i)];
          const int i1 = p.indptr[static_cast<size_t>(i + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const int j = p.indices[static_cast<size_t>(nz)];
            const double w = static_cast<double>(p.weights[static_cast<size_t>(nz)]);
            for (int m = 0; m < nms; ++m) {
              const double x0 = read_src_edge(j, m, ch.src_cvars[0],
                                              ch.hist_cvar_slots[0], nz);
              const double thr =
                  globalT
                      ? static_cast<double>(
                            ps_theta_col_buf_[static_cast<size_t>(j) * nms + m])
                      : read_src_edge(j, m, ch.src_cvars[1],
                                      ch.hist_cvar_slots[1], nz);
              const float a_ij =
                  static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
              ps_c0_buf_[static_cast<size_t>(j) * nms + m] +=
                  static_cast<float>(w * a_ij);
              if (i == j && m == 0) {
                diag_ps_buf_[static_cast<size_t>(i)] = a_ij;
                has_self_diag[static_cast<size_t>(i)] = 1u;
              }
            }
          }
        }
        double mean_diag = 0.0;
        if (globalT && N > 0) {
          for (int k = 0; k < N; ++k) mean_diag += diag_ps_buf_[k];
          mean_diag /= static_cast<double>(N);
        }

        // Backward from out (c0) and out_c1 (diag_ps)
        adj_ps_c0_buf_.assign(static_cast<size_t>(N) * nms, 0.0);
        adj_diag_ps_buf_.assign(static_cast<size_t>(N), 0.0);
        adj_theta_col_buf_.assign(static_cast<size_t>(N) * nms, 0.0);
        auto &adj_ps_c0 = adj_ps_c0_buf_;
        auto &adj_diag_ps = adj_diag_ps_buf_;
        auto &adj_theta_col = adj_theta_col_buf_;

        if (roi_rows) {
          roi_adj_buf_.assign(static_cast<size_t>(N) * nmt, 0.0);
          for (int v = 0; v < nn_tgt; ++v) {
            const int r = tgt.region_mapping[static_cast<size_t>(v)];
            for (int mt = 0; mt < nmt; ++mt) {
              roi_adj_buf_[static_cast<size_t>(r) * nmt + mt] +=
                  adj_out[static_cast<size_t>(v) * nmt + mt];
            }
          }
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              const double g = roi_adj_buf_[static_cast<size_t>(r) * nmt + mt];
              if (g == 0.0) continue;
              double sum_m = 0.0;
              for (int m = 0; m < nms; ++m) {
                const double mm = static_cast<double>(
                    p.mode_map[static_cast<size_t>(m) * nmt + mt]);
                adj_ps_c0[static_cast<size_t>(r) * nms + m] += g * c_scale * mm;
                sum_m += ps_c0_buf_[static_cast<size_t>(r) * nms + m] * mm;
              }
              if (want_scale) {
                grad_coupling_scale_[p_idx] +=
                    g * static_cast<double>(ch.target_scale) * sum_m;
              }
            }
          }
        } else {
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              const double g = adj_out[static_cast<size_t>(r) * nmt + mt];
              if (g == 0.0) continue;
              double sum_m = 0.0;
              for (int m = 0; m < nms; ++m) {
                const double mm = static_cast<double>(
                    p.mode_map[static_cast<size_t>(m) * nmt + mt]);
                adj_ps_c0[static_cast<size_t>(r) * nms + m] += g * c_scale * mm;
                sum_m += ps_c0_buf_[static_cast<size_t>(r) * nms + m] * mm;
              }
              if (want_scale) {
                grad_coupling_scale_[p_idx] +=
                    g * static_cast<double>(ch.target_scale) * sum_m;
              }
            }
          }
        }

        if (tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
          const double *adj_c1 = adj_tgt_c + static_cast<size_t>(nn_tgt) * nmt;
          double total_c1_g = 0.0;
          if (roi_rows) {
            for (int v = 0; v < nn_tgt; ++v) {
              const int r = tgt.region_mapping[static_cast<size_t>(v)];
              for (int mt = 0; mt < nmt; ++mt) {
                const double g = adj_c1[static_cast<size_t>(v) * nmt + mt];
                if (g == 0.0) continue;
                if (globalT) {
                  total_c1_g += g;
                } else {
                  adj_diag_ps[static_cast<size_t>(r)] += g * c_scale;
                  if (want_scale) {
                    grad_coupling_scale_[p_idx] +=
                        g * static_cast<double>(ch.target_scale) *
                        static_cast<double>(diag_ps_buf_[static_cast<size_t>(r)]);
                  }
                }
              }
            }
          } else {
            for (int r = 0; r < N; ++r) {
              for (int mt = 0; mt < nmt; ++mt) {
                const double g = adj_c1[static_cast<size_t>(r) * nmt + mt];
                if (g == 0.0) continue;
                if (globalT) {
                  total_c1_g += g;
                } else {
                  adj_diag_ps[static_cast<size_t>(r)] += g * c_scale;
                  if (want_scale) {
                    grad_coupling_scale_[p_idx] +=
                        g * static_cast<double>(ch.target_scale) *
                        static_cast<double>(diag_ps_buf_[static_cast<size_t>(r)]);
                  }
                }
              }
            }
          }
          if (globalT && N > 0 && total_c1_g != 0.0) {
            const double per_k = total_c1_g * c_scale / static_cast<double>(N);
            for (int k = 0; k < N; ++k) adj_diag_ps[static_cast<size_t>(k)] += per_k;
            if (want_scale) {
              grad_coupling_scale_[p_idx] +=
                  total_c1_g * static_cast<double>(ch.target_scale) * mean_diag;
            }
          }
        }

        // Backprop diag_a default entries (where !has_self_diag[k])
        for (int k = 0; k < N; ++k) {
          if (has_self_diag[static_cast<size_t>(k)]) continue;
          const double ga = adj_diag_ps[static_cast<size_t>(k)];
          if (ga == 0.0) continue;
          const double thr0 =
              globalT ? static_cast<double>(ps_theta_col_buf_[static_cast<size_t>(k) * nms])
                      : 0.0;
          const double u = G * (0.0 - thr0);
          const double th = std::tanh(u);
          const double sech2 = 1.0 - th * th;
          if (globalT) {
            adj_theta_col[static_cast<size_t>(k) * nms] += ga * H * sech2 * (-G);
          }
          if (want_cp) {
            if (np_spec > 0u) grad_coupling_params_[p_idx][0] += ga * (Q + th);
            if (np_spec > 1u) grad_coupling_params_[p_idx][1] += ga * H;
            if (np_spec > 2u) grad_coupling_params_[p_idx][2] += ga * H * sech2 * (-thr0);
          }
        }

        // Backprop edge contributions a_ij
        for (int i = 0; i < N; ++i) {
          const int i0 = p.indptr[static_cast<size_t>(i)];
          const int i1 = p.indptr[static_cast<size_t>(i + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const int j = p.indices[static_cast<size_t>(nz)];
            const double w = static_cast<double>(p.weights[static_cast<size_t>(nz)]);
            for (int m = 0; m < nms; ++m) {
              const double gc = adj_ps_c0[static_cast<size_t>(j) * nms + m];
              const double gd =
                  (i == j && m == 0) ? adj_diag_ps[static_cast<size_t>(i)] : 0.0;
              const double g_a = w * gc + gd;
              if (g_a == 0.0 && (!want_w || gc == 0.0)) continue;
              const double x0 = read_src_edge(j, m, ch.src_cvars[0],
                                              ch.hist_cvar_slots[0], nz);
              const double thr =
                  globalT
                      ? static_cast<double>(
                            ps_theta_col_buf_[static_cast<size_t>(j) * nms + m])
                      : read_src_edge(j, m, ch.src_cvars[1],
                                      ch.hist_cvar_slots[1], nz);
              const double u = G * (P * x0 - thr);
              const double th = std::tanh(u);
              const double sech2 = 1.0 - th * th;
              const double a_ij = H * (Q + th);
              if (want_w && gc != 0.0) {
                grad_proj_weights_[p_idx][static_cast<size_t>(nz)] += gc * a_ij;
              }
              if (g_a != 0.0) {
                push_src_edge_adj(j, m, ch.src_cvars[0], ch.hist_cvar_slots[0], nz,
                                  g_a * H * sech2 * G * P);
                if (globalT) {
                  adj_theta_col[static_cast<size_t>(j) * nms + m] +=
                      g_a * H * sech2 * (-G);
                } else {
                  push_src_edge_adj(j, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz,
                                    g_a * H * sech2 * (-G));
                }
                if (want_cp) {
                  if (np_spec > 0u) grad_coupling_params_[p_idx][0] += g_a * (Q + th);
                  if (np_spec > 1u) grad_coupling_params_[p_idx][1] += g_a * H;
                  if (np_spec > 2u) {
                    grad_coupling_params_[p_idx][2] += g_a * H * sech2 * (P * x0 - thr);
                  }
                  if (np_spec > 3u) {
                    grad_coupling_params_[p_idx][3] += g_a * H * sech2 * (G * x0);
                  }
                }
              }
            }
          }
        }

        if (globalT) {
          for (int j = 0; j < N; ++j) {
            const int i0 = p.indptr[static_cast<size_t>(j)];
            const int i1 = p.indptr[static_cast<size_t>(j + 1)];
            for (int nz = i0; nz < i1; ++nz) {
              if (p.indices[static_cast<size_t>(nz)] == 0) {
                for (int m = 0; m < nms; ++m) {
                  push_src_edge_adj(
                      0, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz,
                      adj_theta_col[static_cast<size_t>(j) * nms + m]);
                }
                break;
              }
            }
          }
        }
        continue;
      }

      // Standard coupling channel VJP
      const bool is_ps_mosaic_dyn =
          (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
      const bool any_gT = is_ps_mosaic_dyn && (cfp[5] != 0.0f) && (n_scv >= 2u);
      const int nnz_total = p.indptr.empty() ? 0 : p.indptr.back();
      adj_gthr_buf_.assign(static_cast<size_t>(nms), 0.0);
      auto &adj_gthr = adj_gthr_buf_;
      if (any_gT) {
        gthr_buf_.assign(static_cast<size_t>(nms), 0.0f);
        if (nnz_total > 0) {
          for (int nz = 0; nz < nnz_total; ++nz) {
            const int src_node = p.indices[static_cast<size_t>(nz)];
            for (int m = 0; m < nms; ++m) {
              gthr_buf_[m] += static_cast<float>(read_src_edge(
                  src_node, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz));
            }
          }
          const float inv = 1.0f / static_cast<float>(nnz_total);
          for (int m = 0; m < nms; ++m) gthr_buf_[m] *= inv;
        }
      }

      int tgt_hist_slot = -1;
      if (p.has_pre && work_net_.profile == ScientificProfile::ClassicCompat &&
          p.is_intra && !stage2 && Ksrc == 1u) {
        for (size_t hc = 0; hc < src.hist_cvars.size(); ++hc) {
          if (src.hist_cvars[hc] == ch.tgt_state_cvar) {
            tgt_hist_slot = static_cast<int>(hc);
            break;
          }
        }
      }
      const bool use_hist_xi = (tgt_hist_slot >= 0);
      const bool tgt_state_is_roi =
          (p.has_pre && !use_hist_xi &&
           p.tgt_state_space == SpaceKind::RoiPooled);
      if (tgt_state_is_roi) {
        tgt_x_roi_buf_.resize(static_cast<size_t>(tgt.n_rois) * nmt);
        pool_svar_to_roi(tgt_i, tgt_x, ch.tgt_state_cvar, tgt_x_roi_buf_.data());
      }

      if (roi_rows) {
        roi_adj_buf_.assign(static_cast<size_t>(n_rows) * nmt, 0.0);
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          for (int mt = 0; mt < nmt; ++mt) {
            roi_adj_buf_[static_cast<size_t>(r) * nmt + mt] +=
                adj_out[static_cast<size_t>(v) * nmt + mt];
          }
        }
      }
      if (tgt_state_is_roi) {
        adj_tgt_x_roi_buf_.assign(static_cast<size_t>(tgt.n_rois) * nmt, 0.0);
      }

      const double c_scale =
          static_cast<double>(p.scale) * static_cast<double>(ch.target_scale);
      adj_cx_buf_.assign(static_cast<size_t>(nms), 0.0);
      cx_pre_d_buf_.assign(static_cast<size_t>(nms), 0.0);
      cx_post_d_buf_.assign(static_cast<size_t>(nms), 0.0);
      xi_tgt_d_buf_.assign(static_cast<size_t>(nmt), 0.0);
      adj_xi_tgt_buf_.assign(static_cast<size_t>(nmt), 0.0);
      const size_t n_v = std::max<size_t>(n_scv, 2u);
      v_d_buf_.assign(n_v, 0.0);
      auto &adj_cx = adj_cx_buf_;
      auto &cx_pre_d = cx_pre_d_buf_;
      auto &cx_post_d = cx_post_d_buf_;
      auto &xi_tgt_d = xi_tgt_d_buf_;
      auto &adj_xi_tgt = adj_xi_tgt_buf_;
      auto &v_d = v_d_buf_;

      for (int j = 0; j < n_rows; ++j) {
        // Quick skip if row j receives zero cotangent
        bool row_nonzero = false;
        for (int mt = 0; mt < nmt; ++mt) {
          const double g =
              roi_rows ? roi_adj_buf_[static_cast<size_t>(j) * nmt + mt]
                       : adj_out[static_cast<size_t>(j) * nmt + mt];
          if (g != 0.0) {
            row_nonzero = true;
            break;
          }
        }
        if (!row_nonzero) continue;

        if (p.has_pre) {
          for (int m = 0; m < nmt; ++m) {
            if (use_hist_xi) {
              xi_tgt_d[m] = read_src_val(j, m, ch.tgt_state_cvar, tgt_hist_slot, 0u);
            } else if (tgt_state_is_roi) {
              xi_tgt_d[m] = static_cast<double>(
                  tgt_x_roi_buf_[static_cast<size_t>(j) * nmt + m]);
            } else {
              xi_tgt_d[m] = static_cast<double>(
                  tgt_x[(static_cast<size_t>(ch.tgt_state_cvar) * nn_tgt +
                         static_cast<size_t>(j)) *
                            nmt +
                        m]);
            }
          }
        }

        // Recompute row j's cx_pre (and full post output if want_scale).
        std::fill(cx_pre_d.begin(), cx_pre_d.end(), 0.0);
        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const double wgt = static_cast<double>(p.weights[static_cast<size_t>(nz)]);
          for (int m = 0; m < nms; ++m) {
            std::fill(v_d.begin(), v_d.end(), 0.0);
            for (size_t cv = 0; cv < n_scv; ++cv) {
              v_d[cv] = read_src_edge(src_node, m, ch.src_cvars[cv],
                                      ch.hist_cvar_slots[cv], nz);
            }
            if (p.has_pre) {
              if (any_gT) v_d[1] = static_cast<double>(gthr_buf_[m]);
              std::array<double, 8> p_d{};
              for (size_t k = 0; k < 8u && k < p.coupling_params.size(); ++k) {
                p_d[k] = static_cast<double>(cfp[k]);
              }
              const int xi_m = (m < nmt) ? m : 0;
              double xi_scalar = xi_tgt_d[xi_m];
              ad_detail::cfun_pre_ad<double>(cfun_id, v_d.data(), p_d.data(),
                                             &xi_scalar);
              cx_pre_d[m] += wgt * v_d[0];
            } else {
              double acc = 0.0;
              for (size_t cv = 0; cv < n_scv; ++cv) acc += v_d[cv];
              cx_pre_d[m] += wgt * acc;
            }
          }
        }

        // Evaluate cfun_post via Dual<double, 8>: slots [0]=cx, [1..7]=p[0..6]
        std::fill(adj_cx.begin(), adj_cx.end(), 0.0);
        std::fill(cx_post_d.begin(), cx_post_d.end(), 0.0);
        for (int m = 0; m < nms; ++m) {
          D8 cx_ad(cx_pre_d[m]);
          cx_ad.dot[0] = 1.0;
          std::array<D8, 8> p_ad{};
          for (size_t k = 0; k < 7u && k < p.coupling_params.size(); ++k) {
            p_ad[k] = D8(static_cast<double>(cfp[k]));
            p_ad[k].dot[1u + k] = 1.0;
          }
          if (p.coupling_params.size() > 7u) {
            p_ad[7] = D8(static_cast<double>(cfp[7]));
          }
          ad_detail::cfun_post_ad<D8>(cfun_id, cx_ad, p_ad.data());
          cx_post_d[m] = cx_ad.val;

          // Pull adj_out through mode_map & scale
          double adj_post_m = 0.0;
          for (int mt = 0; mt < nmt; ++mt) {
            const double g =
                roi_rows ? roi_adj_buf_[static_cast<size_t>(j) * nmt + mt]
                         : adj_out[static_cast<size_t>(j) * nmt + mt];
            const double mm = static_cast<double>(
                p.mode_map[static_cast<size_t>(m) * nmt + mt]);
            adj_post_m += g * c_scale * mm;
          }
          adj_cx[m] = adj_post_m * cx_ad.dot[0];
          if (want_cp) {
            for (size_t k = 0; k < np_spec && k < 7u; ++k) {
              grad_coupling_params_[p_idx][k] += adj_post_m * cx_ad.dot[1u + k];
            }
          }
        }
        if (want_scale) {
          for (int mt = 0; mt < nmt; ++mt) {
            const double g =
                roi_rows ? roi_adj_buf_[static_cast<size_t>(j) * nmt + mt]
                         : adj_out[static_cast<size_t>(j) * nmt + mt];
            double acc = 0.0;
            for (int m = 0; m < nms; ++m) {
              acc += cx_post_d[m] *
                     static_cast<double>(
                         p.mode_map[static_cast<size_t>(m) * nmt + mt]);
            }
            grad_coupling_scale_[p_idx] +=
                g * static_cast<double>(ch.target_scale) * acc;
          }
        }

        // Backprop edges of row j
        std::fill(adj_xi_tgt.begin(), adj_xi_tgt.end(), 0.0);
        for (int nz = i0; nz < i1; ++nz) {
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const double wgt = static_cast<double>(p.weights[static_cast<size_t>(nz)]);
          for (int m = 0; m < nms; ++m) {
            const double adj_c = adj_cx[m];
            if (adj_c == 0.0) continue;
            std::fill(v_d.begin(), v_d.end(), 0.0);
            for (size_t cv = 0; cv < n_scv; ++cv) {
              v_d[cv] = read_src_edge(src_node, m, ch.src_cvars[cv],
                                      ch.hist_cvar_slots[cv], nz);
            }
            if (p.has_pre) {
              if (any_gT) v_d[1] = static_cast<double>(gthr_buf_[m]);
              // Pack active inputs into Dual<double, 8> depending on cfun_id
              // Note: some cfun_pre depend on p[0..6] (<=7 params) + v0, v1, xi_m.
              // Using two 8-lane passes separates state vars (v0, v1, xi) cleanly from params!
              const int xi_m = (m < nmt) ? m : 0;
              double val_pre = 0.0;
              {
                // Pass 1: derivatives w.r.t. v0 (slot 0), v1/xi (slot 1), xi (slot 2)
                std::array<D8, 2> v_ad{D8(v_d[0]), D8(v_d[1])};
                v_ad[0].dot[0] = 1.0;
                v_ad[1].dot[1] = 1.0;
                D8 xi_ad(xi_tgt_d[xi_m]);
                xi_ad.dot[2] = 1.0;
                std::array<D8, 8> p_ad{};
                for (size_t k = 0; k < 8u && k < p.coupling_params.size(); ++k) {
                  p_ad[k] = D8(static_cast<double>(cfp[k]));
                }
                ad_detail::cfun_pre_ad<D8>(cfun_id, v_ad.data(), p_ad.data(), &xi_ad);
                val_pre = v_ad[0].val;
                if (want_w) {
                  grad_proj_weights_[p_idx][static_cast<size_t>(nz)] +=
                      adj_c * val_pre;
                }
                const double g_pre = adj_c * wgt;
                if (n_scv >= 1u) {
                  push_src_edge_adj(src_node, m, ch.src_cvars[0],
                                    ch.hist_cvar_slots[0], nz,
                                    g_pre * v_ad[0].dot[0]);
                }
                if (any_gT) {
                  adj_gthr[m] += g_pre * v_ad[0].dot[1];
                } else if (n_scv >= 2u) {
                  push_src_edge_adj(src_node, m, ch.src_cvars[1],
                                    ch.hist_cvar_slots[1], nz,
                                    g_pre * v_ad[0].dot[1]);
                }
                adj_xi_tgt[xi_m] += g_pre * v_ad[0].dot[2];
              }
              if (want_cp) {
                std::array<D8, 2> v_ad{D8(v_d[0]), D8(v_d[1])};
                D8 xi_ad(xi_tgt_d[xi_m]);
                std::array<D8, 8> p_ad{};
                for (size_t k = 0; k < 8u && k < p.coupling_params.size(); ++k) {
                  p_ad[k] = D8(static_cast<double>(cfp[k]));
                  p_ad[k].dot[k] = 1.0;
                }
                ad_detail::cfun_pre_ad<D8>(cfun_id, v_ad.data(), p_ad.data(), &xi_ad);
                const double g_pre = adj_c * wgt;
                for (size_t k = 0; k < np_spec && k < 8u; ++k) {
                  grad_coupling_params_[p_idx][k] += g_pre * v_ad[0].dot[k];
                }
              }
            } else {
              double sum_v = 0.0;
              for (size_t cv = 0; cv < n_scv; ++cv) sum_v += v_d[cv];
              if (want_w) {
                grad_proj_weights_[p_idx][static_cast<size_t>(nz)] += adj_c * sum_v;
              }
              const double g_edge = adj_c * wgt;
              for (size_t cv = 0; cv < n_scv; ++cv) {
                push_src_edge_adj(src_node, m, ch.src_cvars[cv],
                                  ch.hist_cvar_slots[cv], nz, g_edge);
              }
            }
          }
        }

        if (p.has_pre) {
          for (int m = 0; m < nmt; ++m) {
            const double g = adj_xi_tgt[m];
            if (g == 0.0) continue;
            if (use_hist_xi) {
              push_src_val_adj(j, m, ch.tgt_state_cvar, tgt_hist_slot, 0u, g);
            } else if (tgt_state_is_roi) {
              adj_tgt_x_roi_buf_[static_cast<size_t>(j) * nmt + m] += g;
            } else {
              adj_tgt_x[(static_cast<size_t>(ch.tgt_state_cvar) * nn_tgt +
                         static_cast<size_t>(j)) *
                            nmt +
                        m] += g;
            }
          }
        }
      }

      if (any_gT && nnz_total > 0) {
        const double inv = 1.0 / static_cast<double>(nnz_total);
        for (int nz = 0; nz < nnz_total; ++nz) {
          const int src_node = p.indices[static_cast<size_t>(nz)];
          for (int m = 0; m < nms; ++m) {
            if (adj_gthr[m] == 0.0) continue;
            push_src_edge_adj(src_node, m, ch.src_cvars[1],
                              ch.hist_cvar_slots[1], nz, adj_gthr[m] * inv);
          }
        }
      }

      if (tgt_state_is_roi) {
        scatter_roi_adj_to_svar(
            tgt, adj_tgt_x_roi_buf_.data(),
            adj_tgt_x + static_cast<size_t>(ch.tgt_state_cvar) * nn_tgt * nmt);
      }
    }

    if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
      const size_t roi_modes =
          static_cast<size_t>(n_src_ring) * static_cast<size_t>(nms);
      const size_t src_nm =
          static_cast<size_t>(src.n_nodes) * static_cast<size_t>(nms);
      for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
        const int sv = src.hist_cvars[c];
        scatter_roi_adj_to_svar(
            src, adj_src_xi_roi_buf_.data() + c * roi_modes,
            adj_src_xi + static_cast<size_t>(sv) * src_nm);
      }
    }
  }

  // ----------------------- Step Forward (With / Without Tape) -------------

  void integrate_subnet_once_per_step(size_t s, uint64_t subnet_local_step,
                                      StepSubnetRecord *rec) {
    const CompiledSubnet &sn = work_net_.subnets[s];
    const float dt = sn.dt_f32;
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t n = states_[s].size();
    float *x = states_[s].data();
    float *dx = dx_[s].data();
    float *xi = xi_[s].data();
    float *dxi = dxi_[s].data();

    if (rec != nullptr) {
      std::copy(x, x + n, rec->x_pre.begin());
      std::copy(coupling_[s].begin(), coupling_[s].end(), rec->c_stage1.begin());
    }

    const bool has_sd_stim =
        compute_state_deriv_stimuli(s, subnet_steps_[s], stim_step_);
    const float *sd = has_sd_stim ? stim_dx_[s].data() : nullptr;

    const float *nz = nullptr;
    if (noise_rt_[s].active) {
      generate_subnet_noise(s, x, subnet_local_step);
      nz = noise_buf_[s].data();
      if (rec != nullptr) {
        std::copy(nz, nz + n, rec->nz.begin());
        if (!rec->dw.empty()) {
          std::copy(dw_buf_[s].begin(), dw_buf_[s].end(), rec->dw.begin());
        }
      }
    }

    auto for_int_ranges = [&](auto &&fn_int, auto &&fn_unmasked) {
      if (sn.all_svars_integrated) {
        fn_int(size_t{0}, n);
        return;
      }
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const size_t beg = static_cast<size_t>(sv) * nm;
        const size_t end = beg + nm;
        if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
          fn_int(beg, end);
        } else {
          fn_unmasked(beg, end);
        }
      }
    };
    auto noop_unmasked = [](size_t, size_t) {};
    auto copy_x_to_xi = [&](size_t beg, size_t end) {
      std::copy(x + beg, x + end, xi + beg);
    };
    const float *c_in = coupling_[s].empty() ? nullptr : coupling_[s].data();

    switch (sn.integrator) {
      case IntegratorKind::Euler:
      case IntegratorKind::EulerStochastic: {
        eval_dfun(s, dx, x, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) {
                x[k] += dt * (dx[k] + (sd ? sd[k] : 0.0f)) + (nz ? nz[k] : 0.0f);
              }
            },
            noop_unmasked);
        ad_detail::eval_constraints_with_mask<1>(
            sn, x, rec ? &rec->mask_x : nullptr);
        break;
      }
      case IntegratorKind::Heun:
      case IntegratorKind::HeunStochastic: {
        eval_dfun(s, dx, x, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) {
                xi[k] =
                    x[k] + dt * (dx[k] + (sd ? sd[k] : 0.0f)) + (nz ? nz[k] : 0.0f);
              }
            },
            copy_x_to_xi);
        ad_detail::eval_constraints_with_mask<1>(
            sn, xi, rec ? &rec->mask_xi1 : nullptr);
        if (rec != nullptr) std::copy(xi, xi + n, rec->xi1.begin());
        eval_dfun(s, dxi, xi, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) {
                x[k] += dt * 0.5f * (dx[k] + dxi[k]) + (nz ? nz[k] : 0.0f) +
                        (sd ? dt * sd[k] : 0.0f);
              }
            },
            noop_unmasked);
        ad_detail::eval_constraints_with_mask<1>(
            sn, x, rec ? &rec->mask_x : nullptr);
        break;
      }
      case IntegratorKind::RK4: {
        const float dt2 = 0.5f * dt;
        const float dt6 = dt / 6.0f;
        float *k2 = rk_k2_[s].data();
        float *k3 = rk_k3_[s].data();
        float *k4 = rk_k4_[s].data();

        eval_dfun(s, dx, x, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * dx[k];
            },
            copy_x_to_xi);
        ad_detail::eval_constraints_with_mask<1>(
            sn, xi, rec ? &rec->mask_xi1 : nullptr);
        if (rec != nullptr) std::copy(xi, xi + n, rec->xi1.begin());

        eval_dfun(s, k2, xi, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * k2[k];
            },
            copy_x_to_xi);
        ad_detail::eval_constraints_with_mask<1>(
            sn, xi, rec ? &rec->mask_xi2 : nullptr);
        if (rec != nullptr) std::copy(xi, xi + n, rec->xi2.begin());

        eval_dfun(s, k3, xi, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt * k3[k];
            },
            copy_x_to_xi);
        ad_detail::eval_constraints_with_mask<1>(
            sn, xi, rec ? &rec->mask_xi3 : nullptr);
        if (rec != nullptr) std::copy(xi, xi + n, rec->xi3.begin());

        eval_dfun(s, k4, xi, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) {
                x[k] += dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]) +
                        (sd ? dt * sd[k] : 0.0f);
              }
            },
            noop_unmasked);
        ad_detail::eval_constraints_with_mask<1>(
            sn, x, rec ? &rec->mask_x : nullptr);
        break;
      }
      case IntegratorKind::Identity:
      case IntegratorKind::IdentityStochastic: {
        eval_dfun(s, dx, x, c_in);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) {
                x[k] = dx[k] + (nz ? nz[k] : 0.0f) + (sd ? sd[k] : 0.0f);
              }
            },
            noop_unmasked);
        ad_detail::eval_constraints_with_mask<1>(
            sn, x, rec ? &rec->mask_x : nullptr);
        break;
      }
    }
  }

  void step_forward(StepRecord *rec, bool record_outputs) {
    const size_t n_sn = work_net_.subnets.size();
    const uint64_t t1 = t_abs_ + 1u;
    if (rec != nullptr) {
      rec->t_abs = t_abs_;
      rec->stim_step = stim_step_;
    }

    if (work_net_.coupling_schedule == CouplingStageMode::OncePerStep) {
      for (size_t s = 0; s < n_sn; ++s) {
        std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
      }
      for (const CompiledProjection &p : work_net_.projections) {
        apply_projection(p, t_abs_, /*stage2=*/false);
      }
      for (size_t s = 0; s < n_sn; ++s) {
        apply_coupling_stimuli(s, t_abs_, stim_step_);
        if (has_pre_step_afferent_mon_) {
          std::copy(coupling_[s].begin(), coupling_[s].end(),
                    pre_step_coupling_[s].begin());
        }
        const CompiledSubnet &sn = work_net_.subnets[s];
        StepSubnetRecord *sr = rec ? &rec->subnets[s] : nullptr;
        if (sr != nullptr) sr->active = false;
        if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
          if (sr != nullptr) sr->active = true;
          const uint64_t local_step = t1 / static_cast<uint64_t>(sn.K);
          integrate_subnet_once_per_step(s, local_step, sr);
          ++subnet_steps_[s];
          const uint32_t slot = static_cast<uint32_t>(
              (subnet_steps_[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
          if (sr != nullptr) sr->ring_slot = slot;
          push_state_to_ring(s, slot, sr ? sr->ring_prev_slot.data() : nullptr);
        } else if (work_net_.profile == ScientificProfile::MosaicLegacy &&
                   sn.K > 1u && noise_rt_[s].active &&
                   sn.noise.rng_kind == RngKind::NumPyMT19937) {
          const size_t n_discard =
              static_cast<size_t>(sn.n_int_svar) *
              static_cast<size_t>(sn.n_nodes) *
              static_cast<size_t>(sn.n_modes);
          for (size_t k = 0; k < n_discard; ++k) {
            (void)noise_rt_[s].mt.next_gauss();
          }
        }
      }
    } else {
      // PerStage (single-rate)
      has_sd_buf_.assign(n_sn, 0u);
      auto &has_sd = has_sd_buf_;
      for (size_t s = 0; s < n_sn; ++s) {
        std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
      }
      for (const CompiledProjection &p : work_net_.projections) {
        apply_projection(p, t_abs_, /*stage2=*/false);
      }
      for (size_t s = 0; s < n_sn; ++s) {
        apply_coupling_stimuli(s, t_abs_, stim_step_);
        if (has_pre_step_afferent_mon_) {
          std::copy(coupling_[s].begin(), coupling_[s].end(),
                    pre_step_coupling_[s].begin());
        }
        const CompiledSubnet &sn = work_net_.subnets[s];
        const float dt = sn.dt_f32;
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const size_t n = states_[s].size();
        float *x = states_[s].data();
        float *dx = dx_[s].data();
        float *xi = xi_[s].data();
        StepSubnetRecord *sr = rec ? &rec->subnets[s] : nullptr;
        if (sr != nullptr) {
          sr->active = true;
          std::copy(x, x + n, sr->x_pre.begin());
          std::copy(coupling_[s].begin(), coupling_[s].end(),
                    sr->c_stage1.begin());
        }

        const bool sd_flag =
            compute_state_deriv_stimuli(s, subnet_steps_[s], stim_step_);
        has_sd[s] = sd_flag ? 1u : 0u;
        const float *sd = sd_flag ? stim_dx_[s].data() : nullptr;
        const float *nz = nullptr;
        if (noise_rt_[s].active) {
          generate_subnet_noise(s, x, t1);
          nz = noise_buf_[s].data();
          if (sr != nullptr) {
            std::copy(nz, nz + n, sr->nz.begin());
            if (!sr->dw.empty()) {
              std::copy(dw_buf_[s].begin(), dw_buf_[s].end(), sr->dw.begin());
            }
          }
        }
        eval_dfun(s, dx, x, coupling_[s].empty() ? nullptr : coupling_[s].data());
        auto stage1_range = [&](size_t beg, size_t end) {
          if (sn.integrator == IntegratorKind::Identity ||
              sn.integrator == IntegratorKind::IdentityStochastic) {
            for (size_t k = beg; k < end; ++k) {
              xi[k] = dx[k] + (nz ? nz[k] : 0.0f) + (sd ? sd[k] : 0.0f);
            }
          } else {
            for (size_t k = beg; k < end; ++k) {
              xi[k] = x[k] + dt * (dx[k] + (sd ? sd[k] : 0.0f)) +
                      (nz ? nz[k] : 0.0f);
            }
          }
        };
        if (sn.all_svars_integrated) {
          stage1_range(0u, n);
        } else {
          for (int sv = 0; sv < sn.n_svar; ++sv) {
            const size_t beg = static_cast<size_t>(sv) * nm;
            const size_t end = beg + nm;
            if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
              stage1_range(beg, end);
            } else {
              std::copy(x + beg, x + end, xi + beg);
            }
          }
        }
        ad_detail::eval_constraints_with_mask<1>(
            sn, xi, sr ? &sr->mask_xi1 : nullptr);
        if (sr != nullptr) std::copy(xi, xi + n, sr->xi1.begin());
      }

      for (size_t s = 0; s < n_sn; ++s) {
        std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
      }
      for (const CompiledProjection &p : work_net_.projections) {
        apply_projection(p, t_abs_, /*stage2=*/true);
      }
      for (size_t s = 0; s < n_sn; ++s) {
        apply_coupling_stimuli(s, t_abs_, stim_step_);
        const CompiledSubnet &sn = work_net_.subnets[s];
        const float dt = sn.dt_f32;
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const size_t n = states_[s].size();
        float *x = states_[s].data();
        const float *dx = dx_[s].data();
        const float *xi = xi_[s].data();
        float *dxi = dxi_[s].data();
        const float *sd = has_sd[s] ? stim_dx_[s].data() : nullptr;
        const float *nz = noise_rt_[s].active ? noise_buf_[s].data() : nullptr;
        StepSubnetRecord *sr = rec ? &rec->subnets[s] : nullptr;
        if (sr != nullptr) {
          std::copy(coupling_[s].begin(), coupling_[s].end(),
                    sr->c_stage2.begin());
        }
        if (sn.integrator == IntegratorKind::Heun ||
            sn.integrator == IntegratorKind::HeunStochastic) {
          eval_dfun(s, dxi, xi,
                    coupling_[s].empty() ? nullptr : coupling_[s].data());
          auto stage2_range = [&](size_t beg, size_t end) {
            for (size_t k = beg; k < end; ++k) {
              x[k] += dt * 0.5f * (dx[k] + dxi[k]) + (nz ? nz[k] : 0.0f) +
                      (sd ? dt * sd[k] : 0.0f);
            }
          };
          if (sn.all_svars_integrated) {
            stage2_range(0u, n);
          } else {
            for (int sv = 0; sv < sn.n_svar; ++sv) {
              if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) continue;
              const size_t beg = static_cast<size_t>(sv) * nm;
              stage2_range(beg, beg + nm);
            }
          }
          ad_detail::eval_constraints_with_mask<1>(
              sn, x, sr ? &sr->mask_x : nullptr);
        } else {
          std::copy(xi, xi + n, x);
        }
        ++subnet_steps_[s];
        const uint32_t slot = static_cast<uint32_t>(
            (subnet_steps_[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
        if (sr != nullptr) sr->ring_slot = slot;
        push_state_to_ring(s, slot, sr ? sr->ring_prev_slot.data() : nullptr);
      }
    }

    step_monitors_forward(t1, rec, record_outputs);
    ++t_abs_;
    ++stim_step_;
  }

  // ----------------------- Forward Monitor Observation --------------------

  float eval_voi_mode(size_t s, const VoiTerm &vt, int local_node,
                      int mode) const {
    const CompiledSubnet &sn = work_net_.subnets[s];
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t off =
        static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
        static_cast<size_t>(mode);
    const float *x = states_[s].data();
    const float va = x[static_cast<size_t>(vt.a) * nm + off];
    if (vt.op == VoiOp::Select) return va;
    const float vb = x[static_cast<size_t>(vt.b) * nm + off];
    return (vt.op == VoiOp::Sum) ? (va + vb) : (va - vb);
  }

  float observe_node_value(size_t s, int voi_idx, int local_node,
                           ModeReduction red, int out_mode) const {
    const CompiledSubnet &sn = work_net_.subnets[s];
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

  void observe_monitor_sample(const CompiledMonitor &cm,
                              std::vector<float> &sample_out) {
    if (detail::is_afferent_monitor(cm.kind)) {
      const size_t sample_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(sample_elems, 0.0f);
      auto observe_cvar = [&](size_t s, int cvar_idx, int local_node,
                              ModeReduction red, int out_mode,
                              bool post_step) -> float {
        const CompiledSubnet &sn = work_net_.subnets[s];
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const float *c =
            (post_step ? post_coupling_[s] : pre_step_coupling_[s]).data();
        const size_t base =
            static_cast<size_t>(cvar_idx) * nm +
            static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes);
        if (red == ModeReduction::Preserve) {
          return c[base + static_cast<size_t>(out_mode)];
        }
        float sum = 0.0f;
        for (int m = 0; m < sn.n_modes; ++m) sum += c[base + m];
        return sum;
      };
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int cvar_idx = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                             cm.n_out_modes +
                         om] = observe_cvar(s, cvar_idx, j, cm.mode_reduction,
                                            om, cm.post_step);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes +
                          ge.global_node) *
                             cm.n_out_modes +
                         om] =
                  observe_cvar(static_cast<size_t>(ge.subnet_idx), cvar_idx,
                               ge.local_node, cm.mode_reduction, om,
                               cm.post_step);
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
              sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                             cm.n_out_modes +
                         om] =
                  observe_node_value(s, src_v, j, cm.mode_reduction, om);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes +
                          ge.global_node) *
                             cm.n_out_modes +
                         om] =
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
          sample_out[static_cast<size_t>(vi) * cm.n_out_modes + om] =
              static_cast<float>(acc * inv_n);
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
            node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                              cm.n_out_modes +
                          om] =
                observe_node_value(s, src_v, j, cm.mode_reduction, om);
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes +
                           ge.global_node) *
                              cm.n_out_modes +
                          om] =
                observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                   ge.local_node, cm.mode_reduction, om);
          }
        }
      }
    }
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      for (int area = 0; area < cm.spatial_rows; ++area) {
        const float *w_row = cm.spatial_mean.data() +
                             static_cast<size_t>(area) * cm.spatial_cols;
        for (int om = 0; om < cm.n_out_modes; ++om) {
          double acc = 0.0;
          for (int j = 0; j < cm.spatial_cols; ++j) {
            const float w = w_row[static_cast<size_t>(j)];
            if (w == 0.0f) continue;
            const float nv =
                node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                  cm.n_out_modes +
                              om];
            acc += static_cast<double>(w) * static_cast<double>(nv);
          }
          sample_out[(static_cast<size_t>(vi) * cm.n_space + area) *
                         cm.n_out_modes +
                     om] = static_cast<float>(acc);
        }
      }
    }
  }

  void scatter_monitor_sample_vjp(const CompiledMonitor &cm,
                                  const double *adj_sample) {
    if (detail::is_afferent_monitor(cm.kind)) {
      auto accum_cvar_mode = [&](size_t s, int cvar_idx, int local_node,
                                 int mode, double g, bool post_step) {
        if (g == 0.0) return;
        const CompiledSubnet &sn = work_net_.subnets[s];
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const size_t off =
            static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
            static_cast<size_t>(mode);
        double *ac = (post_step ? adj_post_coupling_[s] : adj_pre_coupling_[s]).data();
        ac[static_cast<size_t>(cvar_idx) * nm + off] += g;
      };
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int cvar_idx = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          const int sn_modes = work_net_.subnets[s].n_modes;
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              const double g =
                  adj_sample[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                 cm.n_out_modes +
                             om];
              if (g == 0.0) continue;
              if (cm.mode_reduction == ModeReduction::Preserve) {
                accum_cvar_mode(s, cvar_idx, j, om, g, cm.post_step);
              } else {
                for (int m = 0; m < sn_modes; ++m) {
                  accum_cvar_mode(s, cvar_idx, j, m, g, cm.post_step);
                }
              }
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            const size_t s = static_cast<size_t>(ge.subnet_idx);
            const int sn_modes = work_net_.subnets[s].n_modes;
            for (int om = 0; om < cm.n_out_modes; ++om) {
              const double g =
                  adj_sample[(static_cast<size_t>(vi) * cm.src_n_nodes +
                              ge.global_node) *
                                 cm.n_out_modes +
                             om];
              if (g == 0.0) continue;
              if (cm.mode_reduction == ModeReduction::Preserve) {
                accum_cvar_mode(s, cvar_idx, ge.local_node, om, g, cm.post_step);
              } else {
                for (int m = 0; m < sn_modes; ++m) {
                  accum_cvar_mode(s, cvar_idx, ge.local_node, m, g, cm.post_step);
                }
              }
            }
          }
        }
      }
      return;
    }

    const size_t node_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
        static_cast<size_t>(cm.n_out_modes);
    adj_node_obs_buf_.assign(node_elems, 0.0);

    if (cm.kind == MonitorKind::SpatialAverage) {
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        for (int area = 0; area < cm.spatial_rows; ++area) {
          const float *w_row = cm.spatial_mean.data() +
                               static_cast<size_t>(area) * cm.spatial_cols;
          for (int om = 0; om < cm.n_out_modes; ++om) {
            const double g =
                adj_sample[(static_cast<size_t>(vi) * cm.n_space + area) *
                               cm.n_out_modes +
                           om];
            if (g == 0.0) continue;
            for (int j = 0; j < cm.spatial_cols; ++j) {
              const float w = w_row[static_cast<size_t>(j)];
              if (w == 0.0f) continue;
              adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                    cm.n_out_modes +
                                om] += g * static_cast<double>(w);
            }
          }
        }
      }
    } else if (cm.kind == MonitorKind::GlobalAverage) {
      const double inv_n = 1.0 / static_cast<double>(cm.src_n_nodes);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        for (int om = 0; om < cm.n_out_modes; ++om) {
          const double g = adj_sample[static_cast<size_t>(vi) * cm.n_out_modes + om] * inv_n;
          if (g == 0.0) continue;
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                  cm.n_out_modes +
                              om] = g;
          }
        }
      }
    } else {
      std::copy(adj_sample, adj_sample + node_elems, adj_node_obs_buf_.begin());
    }

    auto accum_voi_mode = [&](size_t s, const VoiTerm &vt, int local_node,
                              int mode, double g) {
      if (g == 0.0) return;
      const CompiledSubnet &sn = work_net_.subnets[s];
      const size_t nm =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t off =
          static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
          static_cast<size_t>(mode);
      double *ax = adj_states_[s].data();
      ax[static_cast<size_t>(vt.a) * nm + off] += g;
      if (vt.op == VoiOp::Sum) {
        ax[static_cast<size_t>(vt.b) * nm + off] += g;
      } else if (vt.op == VoiOp::Diff) {
        ax[static_cast<size_t>(vt.b) * nm + off] -= g;
      }
    };

    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
      if (!cm.use_gather_map) {
        const size_t s = static_cast<size_t>(cm.subnet_idx);
        const VoiTerm &vt = work_net_.subnets[s].voi_specs[static_cast<size_t>(src_v)];
        const int sn_modes = work_net_.subnets[s].n_modes;
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            const double g =
                adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                      cm.n_out_modes +
                                  om];
            if (g == 0.0) continue;
            if (cm.mode_reduction == ModeReduction::Preserve) {
              accum_voi_mode(s, vt, j, om, g);
            } else {
              for (int m = 0; m < sn_modes; ++m) {
                accum_voi_mode(s, vt, j, m, g);
              }
            }
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          const size_t s = static_cast<size_t>(ge.subnet_idx);
          const VoiTerm &vt = work_net_.subnets[s].voi_specs[static_cast<size_t>(src_v)];
          const int sn_modes = work_net_.subnets[s].n_modes;
          for (int om = 0; om < cm.n_out_modes; ++om) {
            const double g =
                adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes +
                                   ge.global_node) *
                                      cm.n_out_modes +
                                  om];
            if (g == 0.0) continue;
            if (cm.mode_reduction == ModeReduction::Preserve) {
              accum_voi_mode(s, vt, ge.local_node, om, g);
            } else {
              for (int m = 0; m < sn_modes; ++m) {
                accum_voi_mode(s, vt, ge.local_node, m, g);
              }
            }
          }
        }
      }
    }
  }

  void step_monitors_forward(uint64_t t1, StepRecord *rec,
                             bool record_outputs) {
    const size_t n_mon = work_plan_.monitors.size();
    if (n_mon == 0u) return;
    if (has_post_step_afferent_mon_) {
      for (size_t s = 0; s < post_coupling_.size(); ++s) {
        std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
      }
      for (const CompiledProjection &p : work_net_.projections) {
        apply_projection(p, t1, /*stage2=*/false, &post_coupling_);
      }
    }
    const bool post_burn =
        (t1 > init_abs_step_ + static_cast<uint64_t>(cfg_.burn_in_steps));
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = work_plan_.monitors[mi];
      mon_ad::MonitorStepRecord *mrec = rec ? &rec->mons[mi] : nullptr;
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        if (mrec != nullptr) mrec->emit_idx = -1;
        continue;
      }

      if (mrec != nullptr) {
        mon_ad::capture_pre_step_monitor_undo(mon_engines_[mi], cm, mrec);
      }

      const int prev_emit = mon_outputs_[mi].n_emit;
      if (const auto *pm = std::get_if<PointMon>(&mon_engines_[mi])) {
        if (cm.istep > 1 &&
            ((pm->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
          record_monitor_engine(mon_engines_[mi], cm, nullptr,
                                mon_outputs_[mi]);
        } else {
          observe_monitor_sample(cm, mon_sample_buf_);
          record_monitor_engine(mon_engines_[mi], cm, mon_sample_buf_.data(),
                                mon_outputs_[mi]);
        }
      } else {
        observe_monitor_sample(cm, mon_sample_buf_);
        if (mrec != nullptr) {
          if (const auto *proj_m = std::get_if<ProjectionMon>(&mon_engines_[mi])) {
            mon_ad::capture_pre_proj_mul_nz(
                *proj_m, cm, mon_sample_buf_.data(),
                std::max(1, cm.n_out_modes), *mrec);
          }
        }
        record_monitor_engine(mon_engines_[mi], cm, mon_sample_buf_.data(),
                              mon_outputs_[mi]);
        if (mrec != nullptr) {
          if (const auto *proj_m = std::get_if<ProjectionMon>(&mon_engines_[mi])) {
            mon_ad::finalize_post_proj_mul_nz(*proj_m, cm, *mrec);
          }
        }
      }

      if (record_outputs) {
        if (mon_outputs_[mi].n_emit > prev_emit && !post_burn) {
          const size_t s_elems =
              static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
              static_cast<size_t>(cm.n_out_modes);
          mon_outputs_[mi].n_emit = prev_emit;
          mon_outputs_[mi].times.resize(static_cast<size_t>(prev_emit));
          mon_outputs_[mi].data.resize(static_cast<size_t>(prev_emit) * s_elems);
        } else if (mon_outputs_[mi].n_emit > prev_emit && post_burn) {
          post_burn_emit_counts_[mi] = mon_outputs_[mi].n_emit;
        }
      } else {
        const bool did_emit = (mon_outputs_[mi].n_emit > prev_emit);
        if (did_emit) {
          const size_t s_elems =
              static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
              static_cast<size_t>(cm.n_out_modes);
          mon_outputs_[mi].n_emit = prev_emit;
          mon_outputs_[mi].times.resize(static_cast<size_t>(prev_emit));
          mon_outputs_[mi].data.resize(static_cast<size_t>(prev_emit) * s_elems);
        }
        if (mrec != nullptr) {
          mrec->emit_idx =
              (did_emit && post_burn) ? (recompute_emit_cursor_[mi]++) : -1;
          std::visit(
              [mrec](const auto &e) { mrec->m_step_after = e.m_step; },
              mon_engines_[mi]);
        } else if (did_emit && post_burn) {
          if (in_initial_forward_) {
            post_burn_emit_counts_[mi] += 1;
          } else {
            ++recompute_emit_cursor_[mi];
          }
        }
      }
    }
  }

  void step_monitors_backward(
      const StepRecord &rec,
      const std::vector<std::vector<float>> &monitor_cotangents) {
    const uint64_t t1 = rec.t_abs + 1u;
    const size_t n_mon = work_plan_.monitors.size();
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = work_plan_.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      const size_t s_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
          static_cast<size_t>(cm.n_out_modes);
      if (s_elems == 0u) continue;
      const bool has_cotan =
          mi < monitor_cotangents.size() && !monitor_cotangents[mi].empty();
      const mon_ad::MonitorStepRecord &mrec = rec.mons[mi];
      const int emit_idx = mrec.emit_idx;
      const uint64_t m_step_after = mrec.m_step_after;

      auto &mad = mon_ad_[mi];
      if (mad.kind_tag == 0) {
        // PointMon
        if (emit_idx < 0 || !has_cotan) continue;
        adj_mon_sample_buf_.resize(s_elems);
        const float *src =
            monitor_cotangents[mi].data() + static_cast<size_t>(emit_idx) * s_elems;
        for (size_t k = 0; k < s_elems; ++k) {
          adj_mon_sample_buf_[k] = static_cast<double>(src[k]);
        }
        scatter_monitor_sample_vjp(cm, adj_mon_sample_buf_.data());
      } else if (mad.kind_tag == 1) {
        // WindowAvgMon
        const int istep = std::max(1, cm.istep);
        const double inv = 1.0 / static_cast<double>(istep);
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          const uint64_t rem = m_step_after % static_cast<uint64_t>(istep);
          const size_t slot =
              (rem == 0u) ? static_cast<size_t>(istep - 1)
                          : static_cast<size_t>(rem - 1u);
          if (emit_idx >= 0 && has_cotan) {
            const float *src = monitor_cotangents[mi].data() +
                               static_cast<size_t>(emit_idx) * s_elems;
            for (int r = 0; r < istep; ++r) {
              double *row =
                  mad.adj_classic_stock.data() + static_cast<size_t>(r) * s_elems;
              for (size_t k = 0; k < s_elems; ++k) {
                row[k] += static_cast<double>(src[k]) * inv;
              }
            }
          }
          double *slot_row = mad.adj_classic_stock.data() + slot * s_elems;
          adj_mon_sample_buf_.assign(slot_row, slot_row + s_elems);
          std::fill_n(slot_row, s_elems, 0.0);
          scatter_monitor_sample_vjp(cm, adj_mon_sample_buf_.data());
        } else {
          const bool closed_window = ((mrec.pre_count + 1) == istep);
          if (closed_window) {
            if (emit_idx >= 0 && has_cotan) {
              const float *src = monitor_cotangents[mi].data() +
                                 static_cast<size_t>(emit_idx) * s_elems;
              for (size_t k = 0; k < s_elems; ++k) {
                mad.adj_win_accum[k] = static_cast<double>(src[k]) * inv;
              }
            } else {
              std::fill(mad.adj_win_accum.begin(), mad.adj_win_accum.end(), 0.0);
            }
          }
          scatter_monitor_sample_vjp(cm, mad.adj_win_accum.data());
        }
      } else if (mad.kind_tag == 2) {
        // HrfBoldMon (Bold / BoldRegionROI)
        auto *hb = std::get_if<HrfBoldMon>(&mon_engines_[mi]);
        const int ii = std::max(1, cm.interim_istep);
        const int S = static_cast<int>(cm.hrf_kernel.size());
        const size_t src_elems =
            static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
            static_cast<size_t>(cm.n_out_modes);
        const bool want_hrf = cfg_.want_grad_monitor_params &&
                              !grad_monitor_hrf_[mi].empty();

        // Step 3 VJP: HRF convolution emit
        if (emit_idx >= 0 && has_cotan) {
          const float *cot = monitor_cotangents[mi].data() +
                             static_cast<size_t>(emit_idx) * s_elems;
          const int r =
              static_cast<int>((m_step_after / static_cast<uint64_t>(ii)) %
                               static_cast<uint64_t>(S)) -
              1;
          const double fo_scale = cm.hrf_first_order ? cm.hrf_k1_v0 : 1.0;
          if (cm.kind == MonitorKind::Bold) {
            for (size_t e = 0; e < src_elems; ++e) {
              const double ge = static_cast<double>(cot[e]) * fo_scale;
              if (ge == 0.0) continue;
              for (int q = 0; q < S; ++q) {
                int hk = (q - r) % S;
                if (hk < 0) hk += S;
                mad.adj_hrf_stock[static_cast<size_t>(q) * src_elems + e] +=
                    ge * cm.hrf_kernel[static_cast<size_t>(hk)];
                if (want_hrf) {
                  grad_monitor_hrf_[mi][static_cast<size_t>(hk)] +=
                      ge * hb->hrf_stock[static_cast<size_t>(q) * src_elems + e];
                }
              }
            }
          } else {
            // BoldRegionROI
            for (int v = 0; v < cm.n_voi; ++v) {
              for (int node = 0; node < cm.src_n_nodes; ++node) {
                const int roi = cm.roi_mapping[static_cast<size_t>(node)];
                const double inv_cnt = cm.inv_roi_counts[static_cast<size_t>(roi)];
                for (int m = 0; m < cm.n_out_modes; ++m) {
                  const size_t out_off =
                      (static_cast<size_t>(v) * cm.n_rois + roi) *
                          cm.n_out_modes +
                      m;
                  const size_t e =
                      (static_cast<size_t>(v) * cm.src_n_nodes + node) *
                          cm.n_out_modes +
                      m;
                  const double ge =
                      static_cast<double>(cot[out_off]) * inv_cnt * fo_scale;
                  if (ge == 0.0) continue;
                  for (int q = 0; q < S; ++q) {
                    int hk = (q - r) % S;
                    if (hk < 0) hk += S;
                    mad.adj_hrf_stock[static_cast<size_t>(q) * src_elems + e] +=
                        ge * cm.hrf_kernel[static_cast<size_t>(hk)];
                    if (want_hrf) {
                      grad_monitor_hrf_[mi][static_cast<size_t>(hk)] +=
                          ge * hb->hrf_stock[static_cast<size_t>(q) * src_elems + e];
                    }
                  }
                }
              }
            }
          }
        }

        // Step 2 VJP: undo push to hrf_stock[hrf_push_row] & restore primal row
        if (mrec.did_push_hrf) {
          const double inv_ii = 1.0 / static_cast<double>(ii);
          const size_t row_off = mrec.hrf_push_row * src_elems;
          for (size_t e = 0; e < src_elems; ++e) {
            const double gh = mad.adj_hrf_stock[row_off + e];
            mad.adj_hrf_stock[row_off + e] = 0.0;
            hb->hrf_stock[row_off + e] = mrec.hrf_prev_row[e];
            if (gh != 0.0) {
              const double add = gh * inv_ii;
              for (int q = 0; q < ii; ++q) {
                mad.adj_interim_stock[static_cast<size_t>(q) * src_elems + e] +=
                    add;
              }
            }
          }
        }

        // Step 1 VJP: scatter adj_interim_stock[slot_i] -> adj_states_, restore & zero
        const size_t slot_i = static_cast<size_t>(mrec.pre_count % ii);
        const size_t slot_off = slot_i * src_elems;
        adj_mon_sample_buf_.resize(src_elems);
        for (size_t e = 0; e < src_elems; ++e) {
          adj_mon_sample_buf_[e] = mad.adj_interim_stock[slot_off + e];
          mad.adj_interim_stock[slot_off + e] = 0.0;
          hb->interim_stock[slot_off + e] = mrec.interim_prev_row[e];
        }
        scatter_monitor_sample_vjp(cm, adj_mon_sample_buf_.data());
      } else if (mad.kind_tag == 3) {
        // BwMon (BalloonWindkessel)
        const size_t n = static_cast<size_t>(cm.n_space);
        if (mrec.did_bw_10ms) {
          const int output_endpoints = cm.bw_bold_steps * BwMon::kSubsteps;
          if (mrec.did_bw_ready) {
            if (emit_idx >= 0 && has_cotan) {
              const float *cot = monitor_cotangents[mi].data() +
                                 static_cast<size_t>(emit_idx) * n;
              const double inv_ep = 1.0 / static_cast<double>(output_endpoints);
              for (size_t r = 0; r < n; ++r) {
                mad.adj_bw_bold_sum[r] = static_cast<double>(cot[r]) * inv_ep;
              }
            } else {
              std::fill(mad.adj_bw_bold_sum.begin(),
                        mad.adj_bw_bold_sum.end(), 0.0);
            }
          }

          const bool want_bwp = cfg_.want_grad_monitor_params &&
                                !grad_monitor_bw_params_[mi].empty();
          const double d_steps = static_cast<double>(std::max(1, cm.bw_drive_steps));
          const double drive_jac = cm.bw_drive_scale / d_steps;
          const auto &bp = cm.bw_params;
          const std::array<double, 10> bp_vec = {
              bp.signal_decay_s,      bp.flow_feedback_s2,   bp.transit_time_s,
              bp.grubb_exponent,      bp.resting_extraction, bp.intravascular_ratio,
              bp.frequency_offset_hz, bp.relaxation_rate_per_s, bp.echo_time_s,
              bp.resting_blood_volume,
          };
          auto *bw = std::get_if<BwMon>(&mon_engines_[mi]);
          for (size_t r = 0; r < n; ++r) {
            const BwNodeState &pre = mrec.bw_pre_nodes[r];
            // Reconstruct the 10 ms calibrated drive using live sample / current bw state
            // Note: we can inspect sample directly if drive_sum is insufficient!
            // Actually observe_monitor_sample reads post-step states_[s] which matches
            // the tick that closed this 10 ms window!
            if (r == 0u) observe_monitor_sample(cm, mon_sample_buf_);
            const double mean =
                (pre.drive_sum + static_cast<double>(mon_sample_buf_[r])) / d_steps;
            const double drive = (mean - cm.bw_drive_baseline) * cm.bw_drive_scale;

            const double g_s = mad.adj_bw_ode[r][0];
            const double g_f = mad.adj_bw_ode[r][1];
            const double g_v = mad.adj_bw_ode[r][2];
            const double g_q = mad.adj_bw_ode[r][3];
            const double g_sum = mad.adj_bw_bold_sum[r];

            using D8 = ad::Dual<double, 8>;
            // Pass 1: [0..3]=pre.ode, [4]=drive, [5..7]=bp_vec[0..2]
            mon_ad::BwStateAd<D8> st1{
                D8(pre.ode.signal), D8(pre.ode.inflow),
                D8(pre.ode.volume), D8(pre.ode.deoxy)};
            st1.signal.dot[0] = 1.0;
            st1.inflow.dot[1] = 1.0;
            st1.volume.dot[2] = 1.0;
            st1.deoxy.dot[3] = 1.0;
            D8 drv1(drive);
            drv1.dot[4] = 1.0;
            std::array<D8, 10> p1;
            for (int k = 0; k < 10; ++k) {
              p1[k] = D8(bp_vec[static_cast<size_t>(k)]);
              if (k < 3) p1[k].dot[5 + k] = 1.0;
            }
            D8 bsum1(pre.bold_sum);
            mon_ad::bw_advance_10ms_ad<D8>(st1, p1.data(), drv1, BwMon::kSubsteps,
                                           bsum1);
            auto accum_lane = [&](int lane) -> double {
              return g_s * st1.signal.dot[lane] + g_f * st1.inflow.dot[lane] +
                     g_v * st1.volume.dot[lane] + g_q * st1.deoxy.dot[lane] +
                     g_sum * bsum1.dot[lane];
            };
            for (int a = 0; a < 4; ++a) {
              mad.adj_bw_ode[r][static_cast<size_t>(a)] = accum_lane(a);
            }
            mad.adj_bw_drive[r] = accum_lane(4) * drive_jac;
            if (want_bwp) {
              for (int k = 0; k < 3; ++k) {
                grad_monitor_bw_params_[mi][static_cast<size_t>(k)] +=
                    accum_lane(5 + k);
              }
              // Pass 2: bp_vec[3..9] (7 params -> lanes 0..6)
              mon_ad::BwStateAd<D8> st2{
                  D8(pre.ode.signal), D8(pre.ode.inflow),
                  D8(pre.ode.volume), D8(pre.ode.deoxy)};
              D8 drv2(drive);
              std::array<D8, 10> p2;
              for (int k = 0; k < 10; ++k) {
                p2[k] = D8(bp_vec[static_cast<size_t>(k)]);
                if (k >= 3) p2[k].dot[k - 3] = 1.0;
              }
              D8 bsum2(pre.bold_sum);
              mon_ad::bw_advance_10ms_ad<D8>(st2, p2.data(), drv2,
                                             BwMon::kSubsteps, bsum2);
              for (int k = 3; k < 10; ++k) {
                const int lane = k - 3;
                grad_monitor_bw_params_[mi][static_cast<size_t>(k)] +=
                    g_s * st2.signal.dot[lane] + g_f * st2.inflow.dot[lane] +
                    g_v * st2.volume.dot[lane] + g_q * st2.deoxy.dot[lane] +
                    g_sum * bsum2.dot[lane];
              }
            }
            if (bw != nullptr) bw->nodes[r] = pre;
          }
        }
        scatter_monitor_sample_vjp(cm, mad.adj_bw_drive.data());
      } else if (mad.kind_tag == 4) {
        // ProjectionMon (Projection, EEG, MEG, iEEG)
        const int n_voi = cm.n_voi;
        const int n_nodes = cm.src_n_nodes;
        const int n_sensors = cm.n_sensors;
        const int out_modes = std::max(1, cm.n_out_modes);
        const int istep = std::max(1, cm.istep);
        const bool closed_window =
            (cm.sample_mode == SampleMode::ClassicZeroInitWindow)
                ? ((m_step_after % static_cast<uint64_t>(istep)) == 0u)
                : ((mrec.pre_count + 1) == istep);

        if (closed_window) {
          if (emit_idx >= 0 && has_cotan) {
            const float *cot = monitor_cotangents[mi].data() +
                               static_cast<size_t>(emit_idx) * s_elems;
            adj_mon_sample_buf_.resize(s_elems);
            for (size_t k = 0; k < s_elems; ++k) {
              adj_mon_sample_buf_[k] = static_cast<double>(cot[k]);
            }
            // Undo EEG reference subtraction
            if (cm.kind == MonitorKind::EEG && cm.has_ref_vec) {
              for (int v = 0; v < n_voi; ++v) {
                double *sv = adj_mon_sample_buf_.data() +
                             static_cast<size_t>(v) * n_sensors;
                double sum_g = 0.0;
                for (int s = 0; s < n_sensors; ++s) sum_g += sv[s];
                for (int s = 0; s < n_sensors; ++s) {
                  if (cm.finite_row_mask[static_cast<size_t>(s)] != 0u) {
                    sv[s] -= static_cast<double>(cm.ref_vec[static_cast<size_t>(s)]) *
                             sum_g;
                  }
                }
              }
            }
            // Undo multiplicative obsnoise derivative if applicable
            if (mrec.did_proj_mul_nz) {
              using D1 = ad::Dual<double, 1>;
              for (int s = 0; s < n_sensors; ++s) {
                for (int v = 0; v < n_voi; ++v) {
                  const size_t idx_vs = static_cast<size_t>(v) * n_sensors + s;
                  const size_t idx_sv = static_cast<size_t>(s) * n_voi + v;
                  const double g_sig =
                      mon_ad::projection_obsnoise_sigma(cm, s, v);
                  D1 xd(mrec.proj_pre_noise[idx_vs]);
                  xd.dot[0] = 1.0;
                  const D1 ed = eval_equation_ad<D1>(cm.obsnoise.mul_equation, xd);
                  adj_mon_sample_buf_[idx_vs] *=
                      (1.0 + g_sig * ed.dot[0] * mrec.proj_raw_nz[idx_sv]);
                }
              }
            }
            const double inv_istep = 1.0 / static_cast<double>(istep);
            for (size_t k = 0; k < s_elems; ++k) {
              mad.adj_proj_accum[k] = adj_mon_sample_buf_[k] * inv_istep;
            }
          } else {
            std::fill(mad.adj_proj_accum.begin(), mad.adj_proj_accum.end(), 0.0);
          }
        }

        const bool want_gain =
            cfg_.want_grad_monitor_params && !grad_monitor_gain_[mi].empty();
        if (want_gain) {
          observe_monitor_sample(cm, mon_sample_buf_);
        }
        const size_t node_elems =
            static_cast<size_t>(n_voi) * static_cast<size_t>(n_nodes) *
            static_cast<size_t>(out_modes);
        adj_mon_sample_buf_.assign(node_elems, 0.0);
        for (int v = 0; v < n_voi; ++v) {
          const double *aacc_v =
              mad.adj_proj_accum.data() + static_cast<size_t>(v) * n_sensors;
          for (int s = 0; s < n_sensors; ++s) {
            const double ga = aacc_v[s];
            if (ga == 0.0) continue;
            const bool usable_s =
                cm.usable_row_mask.empty() ||
                cm.usable_row_mask[static_cast<size_t>(s)] != 0u;
            const float *gs = cm.gain.data() + static_cast<size_t>(s) * n_nodes;
            for (int j = 0; j < n_nodes; ++j) {
              const float g = gs[j];
              if (want_gain && usable_s) {
                double x_sum = 0.0;
                const float *sj =
                    mon_sample_buf_.data() +
                    (static_cast<size_t>(v) * n_nodes + j) * out_modes;
                for (int m = 0; m < out_modes; ++m) {
                  x_sum += static_cast<double>(sj[m]);
                }
                grad_monitor_gain_[mi][static_cast<size_t>(s) * n_nodes + j] +=
                    ga * x_sum;
              }
              if (g != 0.0f) {
                double *dst =
                    adj_mon_sample_buf_.data() +
                    (static_cast<size_t>(v) * n_nodes + j) * out_modes;
                const double add = ga * static_cast<double>(g);
                for (int m = 0; m < out_modes; ++m) dst[m] += add;
              }
            }
          }
        }
        scatter_monitor_sample_vjp(cm, adj_mon_sample_buf_.data());
      }
    }
  }

  // ----------------------- Reverse One Master Tick ------------------------

  void reverse_one_tick(
      const StepRecord &rec,
      const std::vector<std::vector<float>> &monitor_cotangents) {
    const size_t n_sn = work_net_.subnets.size();

    // 1. Reverse monitors (seeds adj_states_[s] at t1 = rec.t_abs + 1).
    if (has_pre_step_afferent_mon_) {
      for (size_t s = 0; s < n_sn; ++s) {
        std::fill(adj_pre_coupling_[s].begin(), adj_pre_coupling_[s].end(), 0.0);
      }
    }
    if (has_post_step_afferent_mon_) {
      for (size_t s = 0; s < n_sn; ++s) {
        std::fill(adj_post_coupling_[s].begin(), adj_post_coupling_[s].end(), 0.0);
      }
    }
    step_monitors_backward(rec, monitor_cotangents);

    // 1b. Pull back post_step AfferentCoupling projections BEFORE undoing ring/states.
    if (has_post_step_afferent_mon_) {
      for (size_t p_idx = work_net_.projections.size(); p_idx-- > 0;) {
        apply_projection_vjp(p_idx, work_net_.projections[p_idx], rec.t_abs + 1u,
                             /*stage2=*/false, adj_post_coupling_, adj_states_);
      }
    }

    // 2. Undo push_state_to_ring & move adj_hist_rings_[s][slot] -> adj_states_[s].
    for (size_t s = 0; s < n_sn; ++s) {
      const StepSubnetRecord &sr = rec.subnets[s];
      if (sr.active) {
        undo_push_state_to_ring(s, sr.ring_slot, sr.ring_prev_slot.data());
      }
    }

    // 3. Reverse integration stages and cross-subnet projections.
    if (work_net_.coupling_schedule == CouplingStageMode::OncePerStep) {
      for (size_t s = 0; s < n_sn; ++s) {
        std::fill(adj_coupling_[s].begin(), adj_coupling_[s].end(), 0.0);
        const StepSubnetRecord &sr = rec.subnets[s];
        if (!sr.active) {
          // Inactive multirate subnet: state stayed equal to x_pre.
          std::copy(adj_states_[s].begin(), adj_states_[s].end(),
                    adj_x_pre_[s].begin());
          std::fill(adj_states_[s].begin(), adj_states_[s].end(), 0.0);
          continue;
        }

        const CompiledSubnet &sn = work_net_.subnets[s];
        const size_t n = states_[s].size();
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const double dt = static_cast<double>(sn.dt_f32);
        const uint64_t sub_step_0 =
            (rec.t_abs + 1u) / static_cast<uint64_t>(sn.K) - 1u;
        const float *c_ptr =
            sr.c_stage1.empty() ? nullptr : sr.c_stage1.data();

        // Restore pre-step state so downstream projection VJP sees exact x_pre.
        std::copy(sr.x_pre.begin(), sr.x_pre.end(), states_[s].begin());

        std::fill(adj_x_pre_[s].begin(), adj_x_pre_[s].end(), 0.0);
        std::fill(adj_dx_[s].begin(), adj_dx_[s].end(), 0.0);
        std::fill(adj_nz_[s].begin(), adj_nz_[s].end(), 0.0);

        ad_detail::apply_clamp_mask_adj(n, sr.mask_x.data(), adj_states_[s].data());

        auto for_int_ranges = [&](auto &&fn_int, auto &&fn_unmasked) {
          if (sn.all_svars_integrated) {
            fn_int(size_t{0}, n);
            return;
          }
          for (int sv = 0; sv < sn.n_svar; ++sv) {
            const size_t beg = static_cast<size_t>(sv) * nm;
            const size_t end = beg + nm;
            if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
              fn_int(beg, end);
            } else {
              fn_unmasked(beg, end);
            }
          }
        };
        auto pass_unmasked_x = [&](size_t beg, size_t end) {
          for (size_t k = beg; k < end; ++k) adj_x_pre_[s][k] += adj_states_[s][k];
        };

        switch (sn.integrator) {
          case IntegratorKind::Euler:
          case IntegratorKind::EulerStochastic: {
            accumulate_stim_sd_masked(s, sn, sub_step_0, rec.stim_step,
                                      adj_states_[s].data(), nullptr, dt);
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    const double g = adj_states_[s][k];
                    adj_x_pre_[s][k] += g;
                    adj_dx_[s][k] += dt * g;
                    adj_nz_[s][k] += g;
                  }
                },
                pass_unmasked_x);
            eval_dfun_vjp(s, sr.x_pre.data(), c_ptr, adj_dx_[s].data(),
                          adj_x_pre_[s].data(), adj_coupling_[s].data());
            break;
          }
          case IntegratorKind::Heun:
          case IntegratorKind::HeunStochastic: {
            std::fill(adj_xi_[s].begin(), adj_xi_[s].end(), 0.0);
            std::fill(adj_dxi_[s].begin(), adj_dxi_[s].end(), 0.0);
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    const double g = adj_states_[s][k];
                    adj_x_pre_[s][k] += g;
                    adj_dx_[s][k] += 0.5 * dt * g;
                    adj_dxi_[s][k] += 0.5 * dt * g;
                    adj_nz_[s][k] += g;
                  }
                },
                pass_unmasked_x);
            eval_dfun_vjp(s, sr.xi1.data(), c_ptr, adj_dxi_[s].data(),
                          adj_xi_[s].data(), adj_coupling_[s].data());
            ad_detail::apply_clamp_mask_adj(n, sr.mask_xi1.data(),
                                            adj_xi_[s].data());
            accumulate_stim_sd_masked(s, sn, sub_step_0, rec.stim_step,
                                      adj_states_[s].data(),
                                      adj_xi_[s].data(), dt);
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    const double g = adj_xi_[s][k];
                    adj_x_pre_[s][k] += g;
                    adj_dx_[s][k] += dt * g;
                    adj_nz_[s][k] += g;
                  }
                },
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) adj_x_pre_[s][k] += adj_xi_[s][k];
                });
            eval_dfun_vjp(s, sr.x_pre.data(), c_ptr, adj_dx_[s].data(),
                          adj_x_pre_[s].data(), adj_coupling_[s].data());
            break;
          }
          case IntegratorKind::RK4: {
            const double dt2 = 0.5 * dt;
            const double dt6 = dt / 6.0;
            accumulate_stim_sd_masked(s, sn, sub_step_0, rec.stim_step,
                                      adj_states_[s].data(), nullptr, dt);
            std::fill(adj_k2_[s].begin(), adj_k2_[s].end(), 0.0);
            std::fill(adj_k3_[s].begin(), adj_k3_[s].end(), 0.0);
            std::fill(adj_k4_[s].begin(), adj_k4_[s].end(), 0.0);
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    const double g = adj_states_[s][k];
                    adj_x_pre_[s][k] += g;
                    adj_dx_[s][k] += dt6 * g;
                    adj_k2_[s][k] += 2.0 * dt6 * g;
                    adj_k3_[s][k] += 2.0 * dt6 * g;
                    adj_k4_[s][k] += dt6 * g;
                  }
                },
                pass_unmasked_x);

            // Stage 4: k4 = dfun(xi3)
            std::fill(adj_xi_[s].begin(), adj_xi_[s].end(), 0.0);
            eval_dfun_vjp(s, sr.xi3.data(), c_ptr, adj_k4_[s].data(),
                          adj_xi_[s].data(), adj_coupling_[s].data());
            ad_detail::apply_clamp_mask_adj(n, sr.mask_xi3.data(),
                                            adj_xi_[s].data());
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    adj_x_pre_[s][k] += adj_xi_[s][k];
                    adj_k3_[s][k] += dt * adj_xi_[s][k];
                  }
                },
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) adj_x_pre_[s][k] += adj_xi_[s][k];
                });

            // Stage 3: k3 = dfun(xi2)
            std::fill(adj_xi_[s].begin(), adj_xi_[s].end(), 0.0);
            eval_dfun_vjp(s, sr.xi2.data(), c_ptr, adj_k3_[s].data(),
                          adj_xi_[s].data(), adj_coupling_[s].data());
            ad_detail::apply_clamp_mask_adj(n, sr.mask_xi2.data(),
                                            adj_xi_[s].data());
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    adj_x_pre_[s][k] += adj_xi_[s][k];
                    adj_k2_[s][k] += dt2 * adj_xi_[s][k];
                  }
                },
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) adj_x_pre_[s][k] += adj_xi_[s][k];
                });

            // Stage 2: k2 = dfun(xi1)
            std::fill(adj_xi_[s].begin(), adj_xi_[s].end(), 0.0);
            eval_dfun_vjp(s, sr.xi1.data(), c_ptr, adj_k2_[s].data(),
                          adj_xi_[s].data(), adj_coupling_[s].data());
            ad_detail::apply_clamp_mask_adj(n, sr.mask_xi1.data(),
                                            adj_xi_[s].data());
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    adj_x_pre_[s][k] += adj_xi_[s][k];
                    adj_dx_[s][k] += dt2 * adj_xi_[s][k];
                  }
                },
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) adj_x_pre_[s][k] += adj_xi_[s][k];
                });

            // Stage 1: k1 = dfun(x_pre)
            eval_dfun_vjp(s, sr.x_pre.data(), c_ptr, adj_dx_[s].data(),
                          adj_x_pre_[s].data(), adj_coupling_[s].data());
            break;
          }
          case IntegratorKind::Identity:
          case IntegratorKind::IdentityStochastic: {
            accumulate_stim_sd_masked(s, sn, sub_step_0, rec.stim_step,
                                      adj_states_[s].data(), nullptr, 1.0);
            for_int_ranges(
                [&](size_t beg, size_t end) {
                  for (size_t k = beg; k < end; ++k) {
                    const double g = adj_states_[s][k];
                    adj_dx_[s][k] += g;
                    adj_nz_[s][k] += g;
                  }
                },
                pass_unmasked_x);
            eval_dfun_vjp(s, sr.x_pre.data(), c_ptr, adj_dx_[s].data(),
                          adj_x_pre_[s].data(), adj_coupling_[s].data());
            break;
          }
        }

        // Multiplicative SDE state derivative from adj_nz -> adj_x_pre
        if (!sr.dw.empty()) {
          using D1 = ad::Dual<double, 1>;
          for (size_t k = 0; k < n; ++k) {
            if (adj_nz_[s][k] == 0.0 || sr.dw[k] == 0.0f) continue;
            const double amp =
                std::sqrt(2.0 * static_cast<double>(sn.noise.nsig_full[k]));
            D1 xd(static_cast<double>(sr.x_pre[k]));
            xd.dot[0] = 1.0;
            const D1 ed = eval_equation_ad<D1>(sn.noise.mul_equation, xd);
            adj_x_pre_[s][k] +=
                adj_nz_[s][k] * amp * ed.dot[0] * static_cast<double>(sr.dw[k]);
          }
        }
        std::fill(adj_states_[s].begin(), adj_states_[s].end(), 0.0);
      }

      // Projection VJP consumes adj_coupling_, writing into adj_hist_rings_ & adj_x_pre_.
      if (has_pre_step_afferent_mon_) {
        for (size_t s = 0; s < n_sn; ++s) {
          for (size_t k = 0; k < adj_coupling_[s].size(); ++k) {
            adj_coupling_[s][k] += adj_pre_coupling_[s][k];
          }
        }
      }
      for (size_t s = 0; s < n_sn; ++s) {
        accumulate_coupling_stimuli_vjp(
            s, rec.t_abs, rec.stim_step,
            adj_coupling_[s].empty() ? nullptr : adj_coupling_[s].data());
      }
      for (size_t p_idx = work_net_.projections.size(); p_idx-- > 0;) {
        apply_projection_vjp(p_idx, work_net_.projections[p_idx], rec.t_abs,
                             /*stage2=*/false, adj_coupling_, adj_x_pre_);
      }
      for (size_t s = 0; s < n_sn; ++s) {
        adj_states_[s] = adj_x_pre_[s];
      }
    } else {
      // PerStage reverse: Stage 2 barrier -> Projections(stage2) -> Stage 1 barrier -> Projections(stage1)
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = work_net_.subnets[s];
        const StepSubnetRecord &sr = rec.subnets[s];
        const size_t n = states_[s].size();
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const double dt = static_cast<double>(sn.dt_f32);

        std::copy(sr.x_pre.begin(), sr.x_pre.end(), states_[s].begin());
        std::copy(sr.xi1.begin(), sr.xi1.end(), xi_[s].begin());

        std::fill(adj_coupling_[s].begin(), adj_coupling_[s].end(), 0.0);
        std::fill(adj_x_pre_[s].begin(), adj_x_pre_[s].end(), 0.0);
        std::fill(adj_xi_[s].begin(), adj_xi_[s].end(), 0.0);
        std::fill(adj_dx_[s].begin(), adj_dx_[s].end(), 0.0);
        std::fill(adj_dxi_[s].begin(), adj_dxi_[s].end(), 0.0);
        std::fill(adj_nz_[s].begin(), adj_nz_[s].end(), 0.0);

        if (sn.integrator == IntegratorKind::Heun ||
            sn.integrator == IntegratorKind::HeunStochastic) {
          ad_detail::apply_clamp_mask_adj(n, sr.mask_x.data(),
                                          adj_states_[s].data());
          accumulate_stim_sd_masked(s, sn, rec.t_abs, rec.stim_step,
                                    adj_states_[s].data(), nullptr, dt);
          for (int sv = 0; sv < sn.n_svar; ++sv) {
            const size_t beg = static_cast<size_t>(sv) * nm;
            const size_t end = beg + nm;
            if (sn.all_svars_integrated ||
                sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
              for (size_t k = beg; k < end; ++k) {
                const double g = adj_states_[s][k];
                adj_x_pre_[s][k] += g;
                adj_dx_[s][k] += 0.5 * dt * g;
                adj_dxi_[s][k] += 0.5 * dt * g;
                adj_nz_[s][k] += g;
              }
            } else {
              for (size_t k = beg; k < end; ++k) adj_x_pre_[s][k] += adj_states_[s][k];
            }
          }
          const float *c2 = sr.c_stage2.empty() ? nullptr : sr.c_stage2.data();
          eval_dfun_vjp(s, sr.xi1.data(), c2, adj_dxi_[s].data(),
                        adj_xi_[s].data(), adj_coupling_[s].data());
        } else {
          // Identity / Euler in PerStage: x_post = xi1
          std::copy(adj_states_[s].begin(), adj_states_[s].end(),
                    adj_xi_[s].begin());
        }
        std::fill(adj_states_[s].begin(), adj_states_[s].end(), 0.0);
      }

      // Cross-subnet Stage 2 projection barrier (accumulates into adj_xi_ & adj_hist_rings_)
      for (size_t s = 0; s < n_sn; ++s) {
        accumulate_coupling_stimuli_vjp(
            s, rec.t_abs, rec.stim_step,
            adj_coupling_[s].empty() ? nullptr : adj_coupling_[s].data());
      }
      for (size_t p_idx = work_net_.projections.size(); p_idx-- > 0;) {
        apply_projection_vjp(p_idx, work_net_.projections[p_idx], rec.t_abs,
                             /*stage2=*/true, adj_coupling_, adj_xi_);
      }

      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = work_net_.subnets[s];
        const StepSubnetRecord &sr = rec.subnets[s];
        const size_t n = states_[s].size();
        const size_t nm =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        const double dt = static_cast<double>(sn.dt_f32);

        std::fill(adj_coupling_[s].begin(), adj_coupling_[s].end(), 0.0);
        ad_detail::apply_clamp_mask_adj(n, sr.mask_xi1.data(),
                                        adj_xi_[s].data());

        const bool is_id =
            (sn.integrator == IntegratorKind::Identity ||
             sn.integrator == IntegratorKind::IdentityStochastic);
        accumulate_stim_sd_masked(s, sn, rec.t_abs, rec.stim_step,
                                  adj_xi_[s].data(), nullptr, is_id ? 1.0 : dt);
        for (int sv = 0; sv < sn.n_svar; ++sv) {
          const size_t beg = static_cast<size_t>(sv) * nm;
          const size_t end = beg + nm;
          if (sn.all_svars_integrated ||
              sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
            if (is_id) {
              for (size_t k = beg; k < end; ++k) {
                adj_dx_[s][k] += adj_xi_[s][k];
                adj_nz_[s][k] += adj_xi_[s][k];
              }
            } else {
              for (size_t k = beg; k < end; ++k) {
                const double g = adj_xi_[s][k];
                adj_x_pre_[s][k] += g;
                adj_dx_[s][k] += dt * g;
                adj_nz_[s][k] += g;
              }
            }
          } else {
            for (size_t k = beg; k < end; ++k) adj_x_pre_[s][k] += adj_xi_[s][k];
          }
        }

        if (!sr.dw.empty()) {
          using D1 = ad::Dual<double, 1>;
          for (size_t k = 0; k < n; ++k) {
            if (adj_nz_[s][k] == 0.0 || sr.dw[k] == 0.0f) continue;
            const double amp =
                std::sqrt(2.0 * static_cast<double>(sn.noise.nsig_full[k]));
            D1 xd(static_cast<double>(sr.x_pre[k]));
            xd.dot[0] = 1.0;
            const D1 ed = eval_equation_ad<D1>(sn.noise.mul_equation, xd);
            adj_x_pre_[s][k] +=
                adj_nz_[s][k] * amp * ed.dot[0] * static_cast<double>(sr.dw[k]);
          }
        }

        const float *c1 = sr.c_stage1.empty() ? nullptr : sr.c_stage1.data();
        eval_dfun_vjp(s, sr.x_pre.data(), c1, adj_dx_[s].data(),
                      adj_x_pre_[s].data(), adj_coupling_[s].data());
      }

      // Cross-subnet Stage 1 projection barrier
      if (has_pre_step_afferent_mon_) {
        for (size_t s = 0; s < n_sn; ++s) {
          for (size_t k = 0; k < adj_coupling_[s].size(); ++k) {
            adj_coupling_[s][k] += adj_pre_coupling_[s][k];
          }
        }
      }
      for (size_t s = 0; s < n_sn; ++s) {
        accumulate_coupling_stimuli_vjp(
            s, rec.t_abs, rec.stim_step,
            adj_coupling_[s].empty() ? nullptr : adj_coupling_[s].data());
      }
      for (size_t p_idx = work_net_.projections.size(); p_idx-- > 0;) {
        apply_projection_vjp(p_idx, work_net_.projections[p_idx], rec.t_abs,
                             /*stage2=*/false, adj_coupling_, adj_x_pre_);
      }
      for (size_t s = 0; s < n_sn; ++s) {
        adj_states_[s] = adj_x_pre_[s];
      }
    }
  }

  // ------------------ Checkpointing & Binomial Revolve --------------------

  void save_checkpoint(int slot_idx, int seg_idx) {
    AdjointCheckpointSlot &slot = checkpoints_[static_cast<size_t>(slot_idx)];
    slot.valid = true;
    slot.seg_idx = seg_idx;
    slot.t_abs = t_abs_;
    slot.stim_step = stim_step_;
    const size_t n_sn = work_net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::copy(states_[s].begin(), states_[s].end(), slot.states[s].begin());
      std::copy(hist_rings_[s].begin(), hist_rings_[s].end(),
                slot.hist_rings[s].begin());
      slot.subnet_steps[s] = subnet_steps_[s];
      slot.has_noise[s] = noise_rt_[s].active ? 1u : 0u;
      if (noise_rt_[s].active) {
        slot.mt_states[s] = noise_rt_[s].mt.get_state();
        slot.ou_etas[s] = noise_rt_[s].ou_eta;
      }
    }
    const size_t n_mon = work_plan_.monitors.size();
    for (size_t m = 0; m < n_mon; ++m) {
      slot.monitor_blobs[m] = monitor_engine_to_bytes(mon_engines_[m]);
    }
    slot.emit_cursors =
        in_initial_forward_ ? post_burn_emit_counts_ : recompute_emit_cursor_;
  }

  void restore_checkpoint(int slot_idx, int expected_seg_idx) {
    const AdjointCheckpointSlot &slot =
        checkpoints_[static_cast<size_t>(slot_idx)];
    if (!slot.valid) {
      throw std::logic_error("AdjointRunner::restore_checkpoint: invalid slot");
    }
    if (slot.seg_idx != expected_seg_idx) {
      throw std::logic_error(
          "AdjointRunner::restore_checkpoint: checkpoint segment mismatch (expected " +
          std::to_string(expected_seg_idx) + ", got " +
          std::to_string(slot.seg_idx) + ")");
    }
    t_abs_ = slot.t_abs;
    stim_step_ = slot.stim_step;
    const size_t n_sn = work_net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::copy(slot.states[s].begin(), slot.states[s].end(),
                states_[s].begin());
      std::copy(slot.hist_rings[s].begin(), slot.hist_rings[s].end(),
                hist_rings_[s].begin());
      subnet_steps_[s] = slot.subnet_steps[s];
      if (noise_rt_[s].active && slot.has_noise[s] != 0u) {
        noise_rt_[s].mt.set_state(slot.mt_states[s]);
        noise_rt_[s].ou_eta = slot.ou_etas[s];
      }
    }
    const size_t n_mon = work_plan_.monitors.size();
    for (size_t m = 0; m < n_mon; ++m) {
      mon_engines_[m] = monitor_engine_from_bytes(
          work_plan_.monitors[m], slot.monitor_blobs[m].data(),
          slot.monitor_blobs[m].size());
    }

    recompute_emit_cursor_ = slot.emit_cursors;
  }

  void plan_root_spine_segments(std::vector<int> &spine_segs_out) const {
    spine_segs_out.clear();
    if (eff_n_seg_ <= 0 || eff_C_ <= 0) return;
    spine_segs_out.push_back(0);
    int cur_beg = 0;
    int avail = eff_C_;
    while (avail > 1 && (eff_n_seg_ - cur_beg) > 1) {
      const int b = ad_detail::gw_binomial_split(eff_n_seg_ - cur_beg, avail);
      cur_beg += b;
      spine_segs_out.push_back(cur_beg);
      --avail;
    }
  }

  void run_initial_forward(const std::function<void()> &check_signals) {
    const size_t n_sn = work_net_.subnets.size();
    const size_t n_mon = work_plan_.monitors.size();
    t_abs_ = init_abs_step_;
    stim_step_ = init_stim_step_;
    forward_steps_executed_ = 0u;
    recompute_steps_executed_ = 0u;
    tape_replay_steps_executed_ = 0u;
    reverse_steps_executed_ = 0u;
    spine_dirty_ = false;

    for (size_t s = 0; s < n_sn; ++s) {
      if (!cfg_.initial_states.empty()) {
        std::copy(cfg_.initial_states[s].begin(), cfg_.initial_states[s].end(),
                  states_[s].begin());
      } else {
        std::fill(states_[s].begin(), states_[s].end(), 0.0f);
      }
      subnet_steps_[s] = init_abs_step_ / static_cast<uint64_t>(work_net_.subnets[s].K);
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
      if (has_pre_step_afferent_mon_) {
        std::fill(pre_step_coupling_[s].begin(), pre_step_coupling_[s].end(), 0.0f);
      }
      if (has_post_step_afferent_mon_) {
        std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
      }
      init_noise_runtime(s);
      prefill_ring_from_state(s);
      fixed_hist_slot_mask_[s].assign(work_net_.subnets[s].H_cap, 0u);
    }

    for (const InitialHistoryOverride &ih : cfg_.initial_histories) {
      const size_t s = static_cast<size_t>(ih.subnet_idx);
      const CompiledSubnet &sn = work_net_.subnets[s];
      const size_t n_hc = sn.hist_cvars.size();
      if (n_hc == 0u) continue;
      const uint64_t sub_step = ih.abs_step / static_cast<uint64_t>(sn.K);
      const uint64_t Hm1 = static_cast<uint64_t>(sn.H_cap - 1u);
      const int n_nodes_in =
          (ih.hist_n_nodes < 0) ? sn.hist_n_nodes : ih.hist_n_nodes;
      const int n_var_in = ih.hist_is_cvars_only
                               ? static_cast<int>(n_hc)
                               : sn.n_svar;
      const size_t in_node_modes =
          static_cast<size_t>(n_nodes_in) * static_cast<size_t>(sn.n_modes);
      const size_t t_stride = static_cast<size_t>(n_var_in) * in_node_modes;
      const size_t hist_node_modes =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const bool need_pool =
          (sn.hist_space == SpaceKind::RoiPooled &&
           n_nodes_in == sn.n_nodes && sn.n_nodes != sn.hist_n_nodes);
      if (need_pool) roi_tmp_buf_.resize(hist_node_modes);
      const int n_load = std::min<int>(ih.t_hist, static_cast<int>(sn.H_cap));
      const uint64_t th = static_cast<uint64_t>(ih.t_hist);
      float *ring = hist_rings_[s].data();
      for (int d = 0; d < n_load; ++d) {
        int h_idx = 0;
        if (ih.classic_circular) {
          const uint64_t r_sub = sub_step % th;
          const uint64_t r_d = static_cast<uint64_t>(d) % th;
          const uint64_t mod =
              (r_sub >= r_d) ? (r_sub - r_d) : (th - (r_d - r_sub));
          h_idx = static_cast<int>(mod);
        } else {
          h_idx = ih.t_hist - 1 - d;
        }
        const uint32_t ring_slot = static_cast<uint32_t>(
            (sub_step - 1u - static_cast<uint64_t>(d)) & Hm1);
        fixed_hist_slot_mask_[s][ring_slot] = 1u;
        const float *t_base =
            ih.history.data() + static_cast<size_t>(h_idx) * t_stride;
        for (size_t c = 0; c < n_hc; ++c) {
          const int in_var =
              ih.hist_is_cvars_only ? static_cast<int>(c) : sn.hist_cvars[c];
          const float *src_ptr =
              t_base + static_cast<size_t>(in_var) * in_node_modes;
          const float *write_ptr = src_ptr;
          if (need_pool) {
            pool_plane_to_roi(sn, src_ptr, roi_tmp_buf_.data());
            write_ptr = roi_tmp_buf_.data();
          }
          for (size_t nm_i = 0; nm_i < hist_node_modes; ++nm_i) {
            ring[(c * hist_node_modes + nm_i) * static_cast<size_t>(sn.H_cap) +
                 ring_slot] = write_ptr[nm_i];
          }
        }
      }
    }

    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = work_plan_.monitors[m];
      mon_engines_[m] = make_monitor_engine(cm);
      if (init_abs_step_ > 0u) {
        const uint64_t init_m_step =
            init_abs_step_ / static_cast<uint64_t>(std::max<uint32_t>(1u, cm.cadence_K));
        reset_monitor_engine(mon_engines_[m], cm, init_m_step);
      }
      mon_outputs_[m] = init_drain_output(cm);
      post_burn_emit_counts_[m] = 0;
      recompute_emit_cursor_[m] = 0;
      partial_tail_emitted_[m] = false;
      partial_tail_count_[m] = 0;
    }

    plan_root_spine_segments(root_spine_segs_);
    size_t spine_idx = 0u;

    in_initial_forward_ = true;
    for (int g = 0; g < eff_n_seg_; ++g) {
      if (spine_idx < root_spine_segs_.size() &&
          root_spine_segs_[spine_idx] == g) {
        save_checkpoint(static_cast<int>(spine_idx), g);
        ++spine_idx;
      }
      const int t_beg = g * eff_L_;
      const int t_end = std::min(cfg_.n_steps, (g + 1) * eff_L_);
      for (int t = t_beg; t < t_end; ++t) {
        if (check_signals && (t & 63) == 0) check_signals();
        step_forward(nullptr, cfg_.collect_outputs);
        ++forward_steps_executed_;
      }
    }
    in_initial_forward_ = false;

    // Handle optional partial tail flush when n_steps > burn_in_steps.
    if (cfg_.n_steps > cfg_.burn_in_steps) {
      for (size_t m = 0; m < n_mon; ++m) {
        const CompiledMonitor &cm = work_plan_.monitors[m];
        if (!cm.flush_partial_tail) continue;
        if (const auto *wm = std::get_if<WindowAvgMon>(&mon_engines_[m])) {
          if (wm->sample_mode_ != SampleMode::ClassicZeroInitWindow &&
              wm->accum_count > 0) {
            partial_tail_emitted_[m] = true;
            partial_tail_count_[m] = wm->accum_count;
            post_burn_emit_counts_[m] += 1;
            if (cfg_.collect_outputs) {
              finalize_monitor_engine(mon_engines_[m], cm, mon_outputs_[m]);
            }
          }
        }
      }
    }

    // Snapshot forward result fields early (preserving for backward).
    result_ = AdjointResult{};
    result_.subnet_state_shapes.resize(n_sn);
    result_.subnet_parm_shapes.resize(n_sn);
    result_.monitor_gain_shapes.resize(n_mon);
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = work_net_.subnets[s];
      result_.subnet_state_shapes[s] = {sn.n_svar, sn.n_nodes, sn.n_modes};
      result_.subnet_parm_shapes[s] = {sn.n_nodes, sn.n_parm};
    }
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = work_plan_.monitors[m];
      result_.monitor_gain_shapes[m] = {cm.n_sensors, cm.src_n_nodes};
    }
    if (cfg_.collect_outputs) {
      result_.outputs = std::move(mon_outputs_);
      mon_outputs_.resize(n_mon);
      for (size_t m = 0; m < n_mon; ++m) {
        mon_outputs_[m] = init_drain_output(work_plan_.monitors[m]);
      }
    }
    if (cfg_.collect_final_states) {
      result_.final_states = states_;
    }
    result_.effective_segment_length = eff_L_;
    result_.effective_n_segments = eff_n_seg_;
    result_.effective_n_checkpoints = eff_C_;
    result_.estimated_live_bytes = est_live_bytes_;
    result_.estimated_obs_bytes = est_obs_bytes_;
    result_.estimated_segment_tape_bytes = est_tape_bytes_;
    result_.estimated_checkpoint_slot_bytes = est_chk_bytes_;
    result_.estimated_total_bytes = est_total_bytes_;
    result_.forward_steps_executed = forward_steps_executed_;
    forward_done_ = true;
  }

  void advance_segment_no_tape(int seg_idx,
                               const std::function<void()> &check_signals) {
    const int t_beg = seg_idx * eff_L_;
    const int t_end = std::min(cfg_.n_steps, (seg_idx + 1) * eff_L_);
    for (int t = t_beg; t < t_end; ++t) {
      if (check_signals && (t & 63) == 0) check_signals();
      step_forward(nullptr, /*record_outputs=*/false);
      ++forward_steps_executed_;
      ++recompute_steps_executed_;
    }
  }

  void tape_and_reverse_segment(
      int seg_idx, const std::vector<std::vector<float>> &monitor_cotangents,
      const std::function<void()> &check_signals) {
    const int t_beg = seg_idx * eff_L_;
    const int t_end = std::min(cfg_.n_steps, (seg_idx + 1) * eff_L_);
    const int n_loc = t_end - t_beg;
    for (int k = 0; k < n_loc; ++k) {
      if (check_signals && (k & 63) == 0) check_signals();
      step_forward(&segment_tape_[static_cast<size_t>(k)],
                   /*record_outputs=*/false);
      ++forward_steps_executed_;
      ++tape_replay_steps_executed_;
    }
    for (int k = n_loc; k-- > 0;) {
      if (check_signals && (k & 63) == 0) check_signals();
      reverse_one_tick(segment_tape_[static_cast<size_t>(k)],
                       monitor_cotangents);
      ++reverse_steps_executed_;
    }
  }

  void revolve_subrange(
      int seg_beg, int seg_end, int anchor_slot, std::vector<int> &free_slots,
      const std::vector<std::vector<float>> &monitor_cotangents,
      const std::function<void()> &check_signals) {
    const int m = seg_end - seg_beg;
    if (m <= 0) return;
    if (m == 1) {
      restore_checkpoint(anchor_slot, seg_beg);
      tape_and_reverse_segment(seg_beg, monitor_cotangents, check_signals);
      return;
    }
    if (free_slots.empty()) {
      for (int g = seg_end - 1; g >= seg_beg; --g) {
        restore_checkpoint(anchor_slot, seg_beg);
        for (int f = seg_beg; f < g; ++f) {
          advance_segment_no_tape(f, check_signals);
        }
        tape_and_reverse_segment(g, monitor_cotangents, check_signals);
      }
      return;
    }

    const int total_avail = 1 + static_cast<int>(free_slots.size());
    const int b = ad_detail::gw_binomial_split(m, total_avail);
    const int mid = seg_beg + b;
    const int new_slot = free_slots.back();
    free_slots.pop_back();

    restore_checkpoint(anchor_slot, seg_beg);
    for (int f = seg_beg; f < mid; ++f) {
      advance_segment_no_tape(f, check_signals);
    }
    save_checkpoint(new_slot, mid);

    revolve_subrange(mid, seg_end, new_slot, free_slots, monitor_cotangents,
                     check_signals);

    free_slots.push_back(new_slot);
    revolve_subrange(seg_beg, mid, anchor_slot, free_slots, monitor_cotangents,
                     check_signals);
  }

  void validate_cotangents(
      const std::vector<std::vector<float>> &final_state_cotangents,
      const std::vector<std::vector<float>> &monitor_cotangents) const {
    const size_t n_sn = work_net_.subnets.size();
    if (!final_state_cotangents.empty() &&
        final_state_cotangents.size() != n_sn) {
      throw std::invalid_argument(
          "AdjointRunner: final_state_cotangents subnet count mismatch");
    }
    for (size_t s = 0; s < final_state_cotangents.size(); ++s) {
      if (!final_state_cotangents[s].empty() &&
          final_state_cotangents[s].size() != states_[s].size()) {
        throw std::invalid_argument(
            "AdjointRunner: final_state_cotangents[" + std::to_string(s) +
            "] size mismatch");
      }
    }
    const size_t n_mon = work_plan_.monitors.size();
    if (!monitor_cotangents.empty() && monitor_cotangents.size() != n_mon) {
      throw std::invalid_argument(
          "AdjointRunner: monitor_cotangents monitor count mismatch");
    }
    for (size_t mi = 0; mi < monitor_cotangents.size(); ++mi) {
      if (monitor_cotangents[mi].empty()) continue;
      const CompiledMonitor &cm = work_plan_.monitors[mi];
      const size_t s_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
          static_cast<size_t>(cm.n_out_modes);
      const size_t expected =
          static_cast<size_t>(post_burn_emit_counts_[mi]) * s_elems;
      if (monitor_cotangents[mi].size() != expected) {
        throw std::invalid_argument(
            "AdjointRunner: monitor_cotangents[" + std::to_string(mi) +
            "] length mismatch (expected " + std::to_string(expected) +
            ", got " + std::to_string(monitor_cotangents[mi].size()) + ")");
      }
    }
  }

  void run_reverse_revolve(
      const std::vector<std::vector<float>> &final_state_cotangents,
      const std::vector<std::vector<float>> &monitor_cotangents,
      const std::function<void()> &check_signals) {
    const size_t n_sn = work_net_.subnets.size();
    const size_t n_pr = work_net_.projections.size();
    const size_t n_mon = work_plan_.monitors.size();
    recompute_steps_executed_ = 0u;
    tape_replay_steps_executed_ = 0u;
    reverse_steps_executed_ = 0u;

    // Zero all adjoint & gradient accumulators.
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(adj_states_[s].begin(), adj_states_[s].end(), 0.0);
      std::fill(adj_x_pre_[s].begin(), adj_x_pre_[s].end(), 0.0);
      std::fill(adj_xi_[s].begin(), adj_xi_[s].end(), 0.0);
      std::fill(adj_coupling_[s].begin(), adj_coupling_[s].end(), 0.0);
      std::fill(adj_hist_rings_[s].begin(), adj_hist_rings_[s].end(), 0.0);
      std::fill(grad_subnet_params_[s].begin(), grad_subnet_params_[s].end(), 0.0);
      std::fill(grad_subnet_derived_[s].begin(), grad_subnet_derived_[s].end(), 0.0);
      std::fill(grad_neural_ode_weights_[s].begin(),
                grad_neural_ode_weights_[s].end(), 0.0);
      std::fill(grad_stim_scales_[s].begin(), grad_stim_scales_[s].end(), 0.0);
      grad_codim3_arcs_[s].fill(0.0);
      if (s < final_state_cotangents.size() &&
          !final_state_cotangents[s].empty()) {
        for (size_t k = 0; k < adj_states_[s].size(); ++k) {
          adj_states_[s][k] =
              static_cast<double>(final_state_cotangents[s][k]);
        }
      }
    }
    for (size_t p = 0; p < n_pr; ++p) {
      std::fill(grad_coupling_params_[p].begin(), grad_coupling_params_[p].end(), 0.0);
      grad_coupling_scale_[p] = 0.0;
      std::fill(grad_proj_weights_[p].begin(), grad_proj_weights_[p].end(), 0.0);
      grad_proj_cv_[p] = 0.0;
      std::fill(grad_proj_lengths_[p].begin(), grad_proj_lengths_[p].end(), 0.0);
    }
    for (size_t mi = 0; mi < n_mon; ++mi) {
      auto &mad = mon_ad_[mi];
      std::fill(mad.adj_win_accum.begin(), mad.adj_win_accum.end(), 0.0);
      std::fill(mad.adj_classic_stock.begin(), mad.adj_classic_stock.end(), 0.0);
      std::fill(mad.adj_hrf_stock.begin(), mad.adj_hrf_stock.end(), 0.0);
      std::fill(mad.adj_interim_stock.begin(), mad.adj_interim_stock.end(), 0.0);
      std::fill(mad.adj_bw_ode.begin(), mad.adj_bw_ode.end(),
                std::array<double, 4>{0.0, 0.0, 0.0, 0.0});
      std::fill(mad.adj_bw_bold_sum.begin(), mad.adj_bw_bold_sum.end(), 0.0);
      std::fill(mad.adj_bw_drive.begin(), mad.adj_bw_drive.end(), 0.0);
      std::fill(mad.adj_proj_accum.begin(), mad.adj_proj_accum.end(), 0.0);
      std::fill(grad_monitor_gain_[mi].begin(), grad_monitor_gain_[mi].end(), 0.0);
      std::fill(grad_monitor_hrf_[mi].begin(), grad_monitor_hrf_[mi].end(), 0.0);
      std::fill(grad_monitor_bw_params_[mi].begin(),
                grad_monitor_bw_params_[mi].end(), 0.0);
      // Seed partial-tail flush cotangent if forward flushed partial tail!
      if (partial_tail_emitted_[mi] && mi < monitor_cotangents.size() &&
          !monitor_cotangents[mi].empty()) {
        const CompiledMonitor &cm = work_plan_.monitors[mi];
        const size_t s_elems =
            static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
            static_cast<size_t>(cm.n_out_modes);
        const int last_idx = post_burn_emit_counts_[mi] - 1;
        if (last_idx >= 0 && partial_tail_count_[mi] > 0) {
          const double inv = 1.0 / static_cast<double>(partial_tail_count_[mi]);
          const float *src = monitor_cotangents[mi].data() +
                             static_cast<size_t>(last_idx) * s_elems;
          for (size_t k = 0; k < s_elems; ++k) {
            mad.adj_win_accum[k] = static_cast<double>(src[k]) * inv;
          }
        }
      }
    }

    recompute_emit_cursor_.assign(n_mon, 0);

    // Reverse top spine segments saved during initial forward pass!
    if (eff_n_seg_ > 0) {
      const size_t n_spine = root_spine_segs_.size();
      if (spine_dirty_ && n_spine > 1u) {
        restore_checkpoint(0, 0);
        size_t spine_idx = 1u;
        const int last_spine = root_spine_segs_.back();
        for (int g = 0; g <= last_spine; ++g) {
          if (g > 0 && spine_idx < n_spine &&
              root_spine_segs_[spine_idx] == g) {
            save_checkpoint(static_cast<int>(spine_idx), g);
            ++spine_idx;
            if (spine_idx >= n_spine) break;
          }
          advance_segment_no_tape(g, check_signals);
        }
      }
      spine_dirty_ = (n_spine > 1u && eff_n_seg_ > eff_C_);
      std::vector<int> free_slots;
      // Unused slots beyond n_spine go directly into free_slots.
      for (int s = static_cast<int>(n_spine); s < eff_C_; ++s) {
        free_slots.push_back(s);
      }
      for (size_t k = n_spine; k-- > 0;) {
        const int seg_beg = root_spine_segs_[k];
        const int seg_end =
            (k + 1u < n_spine) ? root_spine_segs_[k + 1u] : eff_n_seg_;
        revolve_subrange(seg_beg, seg_end, static_cast<int>(k), free_slots,
                         monitor_cotangents, check_signals);
        free_slots.push_back(static_cast<int>(k));
      }
    }

    // Drain t = 0 prefill_ring_from_state residuals into adj_states_ (= adj_x0).
    for (size_t s = 0; s < n_sn; ++s) {
      drain_initial_ring_adjoint(s);
    }

    // Propagate DerivedRecompute gradients if configured.
    for (size_t s = 0; s < n_sn; ++s) {
      if (!derived_specs_[s].has_value()) continue;
      const DerivedRecomputeSpec &dr = *derived_specs_[s];
      const CompiledSubnet &sn = work_net_.subnets[s];
      using D8 = ad::Dual<double, 8>;

      if (sn.model_name == "ReducedSetFitzHughNagumo" && dr.nu > 0 &&
          dr.nv > 0 && !grad_subnet_derived_[s].empty()) {
        std::vector<D8> pd(static_cast<size_t>(sn.n_parm));
        for (int k = 0; k < sn.n_parm; ++k) {
          pd[k] = D8(static_cast<double>(sn.params[k]));
          if (k < 8) pd[k].dot[k] = 1.0;
        }
        std::vector<D8> dd(static_cast<size_t>(sn.derived_size));
        ad::recompute_rsfhn_derived<D8>(pd.data(), sn.n_modes, dr.nu, dr.nv,
                                        dd.data());
        for (size_t d = 0; d < dd.size(); ++d) {
          const double gd = grad_subnet_derived_[s][d];
          if (gd == 0.0) continue;
          for (int k = 0; k < sn.n_parm && k < 8; ++k) {
            grad_subnet_params_[s][static_cast<size_t>(k)] += gd * dd[d].dot[k];
          }
        }
      } else if (sn.model_name == "ReducedSetHindmarshRose" && dr.nu > 0 &&
                 dr.nv > 0 && !grad_subnet_derived_[s].empty()) {
        std::vector<D8> pd(static_cast<size_t>(sn.n_parm));
        std::vector<D8> dd(static_cast<size_t>(sn.derived_size));
        for (int base = 0; base < sn.n_parm; base += 8) {
          for (int k = 0; k < sn.n_parm; ++k) {
            pd[k] = D8(static_cast<double>(sn.params[k]));
          }
          for (int q = 0; q < 8 && (base + q) < sn.n_parm; ++q) {
            pd[base + q].dot[q] = 1.0;
          }
          ad::recompute_rshr_derived<D8>(pd.data(), sn.n_modes, dr.nu, dr.nv,
                                         dr.corrected_d_p, dd.data());
          for (size_t d = 0; d < dd.size(); ++d) {
            const double gd = grad_subnet_derived_[s][d];
            if (gd == 0.0) continue;
            for (int q = 0; q < 8 && (base + q) < sn.n_parm; ++q) {
              grad_subnet_params_[s][static_cast<size_t>(base + q)] +=
                  gd * dd[d].dot[q];
            }
          }
        }
      } else if (sn.model_name == "EpileptorCodim3" && dr.has_codim3_arc &&
                 sn.n_parm >= 13) {
        std::array<D8, 6> ad_arc;
        for (int q = 0; q < 6; ++q) {
          ad_arc[q] = D8(dr.codim3_arc[q]);
          ad_arc[q].dot[q] = 1.0;
        }
        std::array<D8, 6> ef{};
        ad::recompute_epileptor_codim3_arc<D8>(
            ad_arc[0], ad_arc[1], ad_arc[2], ad_arc[3], ad_arc[4], ad_arc[5],
            ef.data());
        for (int j = 0; j < sn.n_nodes; ++j) {
          for (int k = 0; k < 6; ++k) {
            const double g =
                grad_subnet_params_[s][static_cast<size_t>(j) * sn.n_parm + 7u + k];
            if (g == 0.0) continue;
            for (int q = 0; q < 6; ++q) {
              grad_codim3_arcs_[s][q] += g * ef[k].dot[q];
            }
          }
        }
      }
    }

    // Populate AdjointResult.
    result_.grad_initial_states =
        cfg_.want_grad_initial_states ? adj_states_ : std::vector<std::vector<double>>{};
    result_.grad_subnet_params =
        cfg_.want_grad_subnet_params ? grad_subnet_params_
                                     : std::vector<std::vector<double>>{};
    result_.grad_subnet_derived = grad_subnet_derived_;
    result_.grad_neural_ode_weights =
        cfg_.want_grad_neural_ode_weights ? grad_neural_ode_weights_
                                          : std::vector<std::vector<double>>{};
    result_.grad_codim3_arcs = grad_codim3_arcs_;
    result_.grad_coupling_params =
        cfg_.want_grad_coupling_params ? grad_coupling_params_
                                       : std::vector<std::vector<double>>{};
    result_.grad_coupling_scale =
        cfg_.want_grad_coupling_scale ? grad_coupling_scale_
                                      : std::vector<double>{};
    result_.grad_proj_weights =
        cfg_.want_grad_proj_weights ? grad_proj_weights_
                                    : std::vector<std::vector<double>>{};
    result_.grad_proj_cv =
        cfg_.want_grad_proj_cv ? grad_proj_cv_ : std::vector<double>{};
    result_.grad_proj_lengths =
        cfg_.want_grad_proj_lengths ? grad_proj_lengths_
                                    : std::vector<std::vector<double>>{};
    result_.grad_stim_scales =
        cfg_.want_grad_stim_scales ? grad_stim_scales_
                                   : std::vector<std::vector<double>>{};
    result_.grad_monitor_gain =
        cfg_.want_grad_monitor_params ? grad_monitor_gain_
                                      : std::vector<std::vector<double>>{};
    result_.grad_monitor_hrf =
        cfg_.want_grad_monitor_params ? grad_monitor_hrf_
                                      : std::vector<std::vector<double>>{};
    result_.grad_monitor_bw_params =
        cfg_.want_grad_monitor_params ? grad_monitor_bw_params_
                                      : std::vector<std::vector<double>>{};
    result_.forward_steps_executed = forward_steps_executed_;
    result_.recompute_steps_executed = recompute_steps_executed_;
    result_.tape_replay_steps_executed = tape_replay_steps_executed_;
    result_.reverse_steps_executed = reverse_steps_executed_;
  }

  // ------------------------- Member Variables -----------------------------

  std::shared_ptr<const CompiledNetwork> base_net_;
  std::shared_ptr<const MonitorPlan> base_plan_;
  AdjointConfig cfg_;
  tvb::IsaKind exec_isa_{};

  CompiledNetwork work_net_;
  MonitorPlan work_plan_;
  std::vector<std::optional<DerivedRecomputeSpec>> derived_specs_;

  int eff_L_ = 1;
  int eff_n_seg_ = 0;
  int eff_C_ = 0;
  size_t est_live_bytes_ = 0;
  size_t est_obs_bytes_ = 0;
  size_t est_tape_bytes_ = 0;
  size_t est_chk_bytes_ = 0;
  size_t est_total_bytes_ = 0;

  bool forward_done_ = false;
  bool spine_dirty_ = false;
  uint64_t init_abs_step_ = 0u;
  uint64_t init_stim_step_ = 0u;
  mutable std::atomic<bool> busy_{false};
  uint64_t t_abs_ = 0u;
  uint64_t stim_step_ = 0u;
  uint64_t forward_steps_executed_ = 0u;
  uint64_t recompute_steps_executed_ = 0u;
  uint64_t tape_replay_steps_executed_ = 0u;
  uint64_t reverse_steps_executed_ = 0u;

  std::vector<std::vector<float>> states_, dx_, xi_, dxi_, rk_k2_, rk_k3_,
      rk_k4_, stim_dx_, noise_buf_, dw_buf_, coupling_, hist_rings_;
  std::vector<SubnetNoiseRuntime> noise_rt_;
  std::vector<uint64_t> subnet_steps_;

  std::vector<std::vector<double>> adj_states_, adj_x_pre_, adj_xi_, adj_dx_,
      adj_dxi_, adj_k2_, adj_k3_, adj_k4_, adj_nz_, adj_coupling_,
      adj_hist_rings_;
  std::vector<std::vector<float>> adj_lc_;

  std::vector<std::vector<double>> grad_subnet_params_, grad_subnet_derived_,
      grad_neural_ode_weights_;
  std::vector<std::array<double, 6>> grad_codim3_arcs_;
  std::vector<std::vector<double>> grad_coupling_params_, grad_proj_weights_,
      grad_proj_lengths_;
  std::vector<double> grad_coupling_scale_, grad_proj_cv_;
  std::vector<std::vector<double>> grad_stim_scales_;
  std::vector<std::vector<double>> grad_monitor_gain_, grad_monitor_hrf_,
      grad_monitor_bw_params_;
  std::vector<double> adj_sd_buf_;

  bool has_pre_step_afferent_mon_ = false;
  bool has_post_step_afferent_mon_ = false;
  std::vector<std::vector<float>> pre_step_coupling_, post_coupling_;
  std::vector<std::vector<double>> adj_pre_coupling_, adj_post_coupling_;

  std::vector<MonitorEngine> mon_engines_;
  std::vector<DrainOutput> mon_outputs_;
  std::vector<mon_ad::MonitorAdjointState> mon_ad_;
  std::vector<uint8_t> mon_step_active_;
  std::vector<int> post_burn_emit_counts_;
  std::vector<int> recompute_emit_cursor_;
  std::vector<bool> partial_tail_emitted_;
  std::vector<int> partial_tail_count_;
  bool in_initial_forward_ = false;

  std::vector<int> root_spine_segs_;
  std::vector<AdjointCheckpointSlot> checkpoints_;
  std::vector<StepRecord> segment_tape_;
  AdjointResult result_;

  // Reusable scratch buffers
  mutable std::vector<double> roi_acc_buf_;
  mutable std::vector<float> roi_tmp_buf_;
  mutable std::vector<double> roi_adj_tmp_buf_;
  mutable std::vector<float> lc_src_buf_, lc_val_buf_;
  std::vector<float> src_xi_roi_buf_, tgt_x_roi_buf_, roi_c_buf_,
      ps_theta_col_buf_, ps_c0_buf_, gthr_buf_, xi_tgt_buf_, cx_buf_, v_buf_,
      diag_ps_buf_, node_obs_buf_, mon_sample_buf_;
  std::vector<double> adj_src_xi_roi_buf_, adj_tgt_x_roi_buf_, roi_adj_buf_,
      adj_node_obs_buf_, adj_mon_sample_buf_;
  std::vector<float> tmp_adj_dx_f32_, tmp_adj_x_f32_, tmp_adj_c_f32_;
  std::vector<std::vector<uint8_t>> fixed_hist_slot_mask_;
  std::vector<uint8_t> has_sd_buf_, has_self_diag_buf_;
  std::vector<double> adj_ps_c0_buf_, adj_diag_ps_buf_, adj_theta_col_buf_,
      adj_gthr_buf_, adj_cx_buf_, cx_pre_d_buf_, cx_post_d_buf_,
      xi_tgt_d_buf_, adj_xi_tgt_buf_, v_d_buf_;
};

inline AdjointResult run_adjoint(
    std::shared_ptr<const CompiledNetwork> net,
    std::shared_ptr<const MonitorPlan> plan = nullptr,
    AdjointConfig cfg = AdjointConfig{},
    const std::vector<std::vector<float>> &final_state_cotangents = {},
    const std::vector<std::vector<float>> &monitor_cotangents = {},
    const std::function<void()> &check_signals = nullptr) {
  AdjointRunner runner(std::move(net), std::move(plan), std::move(cfg));
  return runner.run_adjoint(final_state_cotangents, monitor_cotangents,
                            check_signals);
}

}  // namespace tvb::ir
