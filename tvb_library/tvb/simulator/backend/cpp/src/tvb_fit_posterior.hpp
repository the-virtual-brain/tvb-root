#pragma once
// -*- coding: utf-8 -*-
//
// Pure C++17 Adapter Exposing a TVB FitProblem Specification (Bijectors,
// Stick-Breaking Simplex Lowering, Priors, Multi-Seed Adjoint Targets)
// as a Thread-Safe, GIL-Free Stan `PosteriorModel`.
//
// Zero Python / nanobind dependencies; WASM32-safe.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <thread>
#endif

#include "tvb_adjoint.hpp"
#include "tvb_fit_targets.hpp"
#include "tvb_optim.hpp"
#include "tvb_priors.hpp"
#include "tvb_stan_model.hpp"

namespace tvb::fit::bayes {

enum class CppFitSlotKind : int {
  SubnetParam = 0,
  Codim3Arc = 1,
  CouplingParam = 2,
  ProjScale = 3,
  ProjCv = 4,
  ProjLengths = 5,
  NeuralOdeWeights = 6,
  StimScale = 7,
  ProjWeightsDirect = 8,
  ProjWeightsAdditive = 9,
  ProjWeightsMultiplicative = 10,
  InitialState = 11,
  MonGain = 12,
  MonHrf = 13,
  MonBwVec = 14,
  MonBwField = 15,
  HorseshoeAux = 16,
};

struct CppFitSlotSpec {
  CppFitSlotKind kind = CppFitSlotKind::SubnetParam;
  int index = 0;
  int sub_idx = 0;
  int node_idx = -1;
  std::vector<int> proj_indices;
  std::vector<int> shape;
  int z_start = 0;
  int z_stop = 0;
  bool is_simplex = false;
  std::vector<tvb::fit::optim::BijectorSpec> bijectors;
  std::vector<uint8_t> frozen_mask;
  std::vector<double> frozen_theta;
  std::vector<double> base_values;
};

enum class CppFitPriorKind : int {
  Gaussian = 0,
  Laplace = 1,
  GraphLaplacianDense = 2,
  GraphLaplacianCsr = 3,
  HorseshoeCollapsed = 4,
  HorseshoeJoint = 5,
  InferenceMarginal = 6,
};

struct CppFitPriorSpec {
  CppFitPriorKind kind = CppFitPriorKind::Gaussian;
  int theta_start = 0;
  int theta_len = 0;
  int aux_theta_start = -1;
  int aux_theta_len = 0;
  double weight = 1.0;
  std::vector<double> vec_a;
  std::vector<double> vec_b;
  std::vector<int32_t> csr_indptr;
  std::vector<int32_t> csr_indices;
  double scalar_a = 0.0;
  double scalar_b = 0.0;
  double scalar_c = 0.0;
  double scalar_d = 0.0;
  tvb::infer::PriorSpec1D infer_spec{};
};

struct CppFitPosteriorConfig {
  tvb::ir::AdjointConfig base_config;
  std::vector<std::shared_ptr<const tvb::ir::CompiledNetwork>> seed_nets;
  std::vector<std::shared_ptr<const tvb::ir::MonitorPlan>> seed_plans;
  std::vector<std::pair<int, std::array<double, 10>>> bw_defaults;
  std::vector<std::pair<int, std::array<double, 6>>> codim3_base_arcs;
  std::vector<tvb::fit::optim::FitTargetVariant> targets;
  std::vector<CppFitSlotSpec> slots;
  std::vector<CppFitPriorSpec> priors;
  int theta_dim = 0;
  double loss_scale = 1.0;
  size_t pool_memory_budget_bytes = 1024ull * 1024ull * 1024ull;
  int outer_parallel_workers = 1;
};

namespace fit_post_detail {

inline bool is_cancelled(const std::atomic<bool> *flag) {
  return flag != nullptr && flag->load(std::memory_order_relaxed);
}

inline std::array<double, 10> default_bw_params() {
  const auto &p = tvb::balloon_windkessel::kNominalParameters;
  return {p.signal_decay_s,        p.flow_feedback_s2,
          p.transit_time_s,        p.grubb_exponent,
          p.resting_extraction,    p.intravascular_ratio,
          p.frequency_offset_hz,   p.relaxation_rate_per_s,
          p.echo_time_s,           p.resting_blood_volume};
}

inline tvb::balloon_windkessel::Parameters to_bw_parameters(
    const std::array<double, 10> &a) {
  return tvb::balloon_windkessel::Parameters{
      a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9]};
}

inline bool to_finite_f32(double x, float &out) {
  if (!std::isfinite(x) ||
      std::fabs(x) >
          static_cast<double>(std::numeric_limits<float>::max())) {
    return false;
  }
  const float f = static_cast<float>(x);
  if (!std::isfinite(f)) return false;
  out = f;
  return true;
}

inline void validate_bijector_spec(const tvb::fit::optim::BijectorSpec &b) {
  using Kind = tvb::fit::optim::BijectorKind;
  switch (b.kind) {
    case Kind::Identity:
    case Kind::Log:
      return;
    case Kind::Softplus:
      if (!std::isfinite(b.lo)) {
        throw std::invalid_argument(
            "CppFitPosterior: Softplus bijector lo must be finite");
      }
      return;
    case Kind::SigmoidBox: {
      const double span = b.hi - b.lo;
      if (!std::isfinite(b.lo) || !std::isfinite(b.hi) ||
          !std::isfinite(span) || !(span > 0.0)) {
        throw std::invalid_argument(
            "CppFitPosterior: SigmoidBox requires finite lo < hi and finite span");
      }
      return;
    }
    case Kind::SoftplusSigma:
      if (!std::isfinite(b.lo) ||
          !(b.scale > 0.0 && std::isfinite(b.scale))) {
        throw std::invalid_argument(
            "CppFitPosterior: SoftplusSigma requires finite lo and scale > 0");
      }
      return;
    default:
      throw std::invalid_argument(
          "CppFitPosterior: unknown BijectorKind in slot");
  }
}

inline void broadcast_or_check(const std::vector<double> &src, size_t n,
                               const char *ctx, std::vector<double> &dst) {
  if (src.size() == 1u) {
    dst.assign(n, src[0]);
  } else if (src.size() == n) {
    dst = src;
  } else {
    throw std::invalid_argument(std::string(ctx) +
                                ": prior parameter size mismatch");
  }
}

}  // namespace fit_post_detail

// GIL-free PosteriorModel wrapping a full TVB FitProblem:
//   log_prob(u) = -loss_scale * data_loss(theta(u))
//                 - prior_loss(theta(u))
//                 + log |det d(theta)/d(u)|
// where Simplex slots use Stan's stick-breaking transform (K -> K - 1).
class CppFitPosterior : public PosteriorModel {
 public:
  explicit CppFitPosterior(CppFitPosteriorConfig cfg)
      : cfg_(std::move(cfg)) {
    if (cfg_.theta_dim <= 0) {
      throw std::invalid_argument("CppFitPosterior: theta_dim must be > 0");
    }
    if (!std::isfinite(cfg_.loss_scale) || cfg_.loss_scale < 0.0) {
      throw std::invalid_argument(
          "CppFitPosterior: loss_scale must be finite >= 0");
    }
    if (cfg_.outer_parallel_workers < 1) {
      throw std::invalid_argument(
          "CppFitPosterior: outer_parallel_workers must be >= 1");
    }
    if (cfg_.pool_memory_budget_bytes == 0u) {
      throw std::invalid_argument(
          "CppFitPosterior: pool_memory_budget_bytes must be > 0");
    }
    if (!cfg_.targets.empty() && cfg_.seed_nets.empty()) {
      throw std::invalid_argument(
          "CppFitPosterior: seed_nets must be non-empty when targets are present");
    }
    if (cfg_.seed_nets.size() != cfg_.seed_plans.size()) {
      throw std::invalid_argument(
          "CppFitPosterior: seed_nets and seed_plans size mismatch");
    }
    for (size_t i = 0u; i < cfg_.seed_nets.size(); ++i) {
      if (!cfg_.seed_nets[i] || !cfg_.seed_plans[i]) {
        throw std::invalid_argument(
            "CppFitPosterior: seed network/plan entry must not be null");
      }
    }

    std::vector<uint8_t> covered(static_cast<size_t>(cfg_.theta_dim), 0u);
    int u_cursor = 0;
    for (size_t si = 0u; si < cfg_.slots.size(); ++si) {
      const auto &sl = cfg_.slots[si];
      if (sl.z_start < 0 || sl.z_stop < sl.z_start ||
          sl.z_stop > cfg_.theta_dim) {
        throw std::invalid_argument(
            "CppFitPosterior: slot z_start/z_stop out of range");
      }
      const int len = sl.z_stop - sl.z_start;
      if (len == 0) {
        throw std::invalid_argument("CppFitPosterior: empty slot");
      }
      for (int j = sl.z_start; j < sl.z_stop; ++j) {
        if (covered[static_cast<size_t>(j)] != 0u) {
          throw std::invalid_argument(
              "CppFitPosterior: overlapping slot slices");
        }
        covered[static_cast<size_t>(j)] = 1u;
      }

      const bool has_frozen = !sl.frozen_mask.empty();
      if (has_frozen && sl.frozen_mask.size() != static_cast<size_t>(len)) {
        throw std::invalid_argument(
            "CppFitPosterior: frozen_mask length mismatch");
      }
      if (!sl.base_values.empty() &&
          (sl.kind == CppFitSlotKind::ProjWeightsAdditive ||
           sl.kind == CppFitSlotKind::ProjWeightsMultiplicative)) {
        if (sl.base_values.size() != static_cast<size_t>(len)) {
          throw std::invalid_argument(
              "CppFitPosterior: base_values length mismatch");
        }
        for (double bv : sl.base_values) {
          if (!std::isfinite(bv)) {
            throw std::invalid_argument(
                "CppFitPosterior: base_values contains non-finite value");
          }
        }
      }

      if (sl.kind == CppFitSlotKind::Codim3Arc) {
        has_codim3_slots_ = true;
      }

      if (sl.is_simplex) {
        if (len < 2) {
          throw std::invalid_argument(
              "CppFitPosterior: simplex slot length must be >= 2");
        }
        bool any_frozen = false;
        bool all_frozen = has_frozen;
        if (has_frozen) {
          for (uint8_t f : sl.frozen_mask) {
            if (f != 0u) any_frozen = true;
            if (f == 0u) all_frozen = false;
          }
        }
        if (any_frozen && !all_frozen) {
          throw std::invalid_argument(
              "CppFitPosterior: simplex slot cannot be partially frozen");
        }
        if (all_frozen) {
          if (sl.frozen_theta.size() != static_cast<size_t>(len)) {
            throw std::invalid_argument(
                "CppFitPosterior: frozen_theta missing for frozen simplex slot");
          }
          double sum_s = 0.0;
          for (int j = 0; j < len; ++j) {
            const double fj = sl.frozen_theta[static_cast<size_t>(j)];
            if (!std::isfinite(fj) || fj < 0.0) {
              throw std::invalid_argument(
                  "CppFitPosterior: frozen simplex entry must be finite >= 0");
            }
            sum_s += fj;
            frozen_entries_.push_back(FrozenEntry{sl.z_start + j, fj});
          }
          if (!(sum_s > 0.0) || std::fabs(sum_s - 1.0) > 1e-3) {
            throw std::invalid_argument(
                "CppFitPosterior: frozen simplex must sum to 1");
          }
        } else {
          SimplexBlock blk;
          blk.z_start = sl.z_start;
          blk.K = len;
          blk.u_start = u_cursor;
          simplex_blocks_.push_back(blk);
          u_cursor += (len - 1);
        }
        continue;
      }

      if (sl.bijectors.size() != static_cast<size_t>(len)) {
        throw std::invalid_argument(
            "CppFitPosterior: bijectors length must match slot size");
      }
      for (const auto &b : sl.bijectors) {
        fit_post_detail::validate_bijector_spec(b);
      }
      if (any_nonzero(sl.frozen_mask) &&
          sl.frozen_theta.size() != static_cast<size_t>(len)) {
        throw std::invalid_argument(
            "CppFitPosterior: frozen_theta length mismatch");
      }

      for (int j = 0; j < len; ++j) {
        const bool is_frz =
            has_frozen && (sl.frozen_mask[static_cast<size_t>(j)] != 0u);
        if (is_frz) {
          const double fj = sl.frozen_theta[static_cast<size_t>(j)];
          if (!std::isfinite(fj)) {
            throw std::invalid_argument(
                "CppFitPosterior: frozen_theta contains non-finite value");
          }
          frozen_entries_.push_back(FrozenEntry{sl.z_start + j, fj});
        } else {
          scalar_u_idx_.push_back(u_cursor++);
          scalar_th_idx_.push_back(sl.z_start + j);
          scalar_specs_.push_back(sl.bijectors[static_cast<size_t>(j)]);
        }
      }
    }

    active_dim_ = u_cursor;
    if (active_dim_ <= 0) {
      throw std::invalid_argument(
          "CppFitPosterior: active unconstrained dimension must be > 0");
    }

    // Validate slot bounds against every seed network and monitor plan.
    for (size_t si = 0u; si < cfg_.seed_nets.size(); ++si) {
      const auto &net = *cfg_.seed_nets[si];
      const auto &plan = *cfg_.seed_plans[si];
      for (const auto &sl : cfg_.slots) {
        const int len = sl.z_stop - sl.z_start;
        switch (sl.kind) {
          case CppFitSlotKind::SubnetParam: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.subnets.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: SubnetParam index out of range");
            }
            const auto &sn = net.subnets[static_cast<size_t>(sl.index)];
            if (sl.sub_idx < 0 || sl.sub_idx >= sn.n_parm) {
              throw std::invalid_argument(
                  "CppFitPosterior: SubnetParam sub_idx out of range");
            }
            if (sl.node_idx == -1) {
              if (len != 1) {
                throw std::invalid_argument(
                    "CppFitPosterior: global SubnetParam requires len == 1");
              }
            } else if (sl.node_idx == -2) {
              if (len != sn.n_nodes) {
                throw std::invalid_argument(
                    "CppFitPosterior: regional SubnetParam len != n_nodes");
              }
            } else if (sl.node_idx < 0 || sl.node_idx >= sn.n_nodes ||
                       len != 1) {
              throw std::invalid_argument(
                  "CppFitPosterior: node SubnetParam node_idx/len invalid");
            }
            break;
          }
          case CppFitSlotKind::Codim3Arc: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.subnets.size() ||
                sl.sub_idx < 0 || sl.sub_idx >= 6 || len != 1) {
              throw std::invalid_argument(
                  "CppFitPosterior: Codim3Arc slot out of range");
            }
            break;
          }
          case CppFitSlotKind::CouplingParam: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.projections.size() ||
                len != 1) {
              throw std::invalid_argument(
                  "CppFitPosterior: CouplingParam projection index or len invalid");
            }
            const auto &pr = net.projections[static_cast<size_t>(sl.index)];
            const size_t max_cp = (pr.n_coupling_params_spec > 0u)
                                      ? pr.n_coupling_params_spec
                                      : pr.coupling_params.size();
            if (sl.sub_idx < 0 || static_cast<size_t>(sl.sub_idx) >= max_cp) {
              throw std::invalid_argument(
                  "CppFitPosterior: CouplingParam sub_idx out of range");
            }
            break;
          }
          case CppFitSlotKind::ProjScale: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.projections.size() ||
                len != 1) {
              throw std::invalid_argument(
                  "CppFitPosterior: ProjScale index or len invalid");
            }
            break;
          }
          case CppFitSlotKind::ProjCv: {
            if (len != 1) {
              throw std::invalid_argument(
                  "CppFitPosterior: ProjCv requires len == 1");
            }
            if (sl.proj_indices.empty()) {
              if (sl.index < 0 ||
                  static_cast<size_t>(sl.index) >= net.projections.size()) {
                throw std::invalid_argument(
                    "CppFitPosterior: ProjCv index out of range");
              }
            } else {
              for (int pi : sl.proj_indices) {
                if (pi < 0 ||
                    static_cast<size_t>(pi) >= net.projections.size()) {
                  throw std::invalid_argument(
                      "CppFitPosterior: ProjCv proj_indices entry out of range");
                }
              }
            }
            break;
          }
          case CppFitSlotKind::ProjLengths: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.projections.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: ProjLengths index out of range");
            }
            const auto &pr = net.projections[static_cast<size_t>(sl.index)];
            if (static_cast<size_t>(len) != pr.lengths.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: ProjLengths length mismatch");
            }
            break;
          }
          case CppFitSlotKind::NeuralOdeWeights: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.subnets.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: NeuralOdeWeights index out of range");
            }
            const auto &sn = net.subnets[static_cast<size_t>(sl.index)];
            if (!sn.has_neural_ode ||
                static_cast<size_t>(len) != sn.neural_ode.weights.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: NeuralOdeWeights invalid or length mismatch");
            }
            break;
          }
          case CppFitSlotKind::StimScale: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.subnets.size() ||
                len != 1) {
              throw std::invalid_argument(
                  "CppFitPosterior: StimScale subnet index or len invalid");
            }
            const auto &sn = net.subnets[static_cast<size_t>(sl.index)];
            if (sl.sub_idx < 0 ||
                static_cast<size_t>(sl.sub_idx) >= sn.stimuli.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: StimScale stim_idx out of range");
            }
            break;
          }
          case CppFitSlotKind::ProjWeightsDirect:
          case CppFitSlotKind::ProjWeightsAdditive:
          case CppFitSlotKind::ProjWeightsMultiplicative: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.projections.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: ProjWeights index out of range");
            }
            const auto &pr = net.projections[static_cast<size_t>(sl.index)];
            if (static_cast<size_t>(len) != pr.weights.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: ProjWeights length mismatch");
            }
            break;
          }
          case CppFitSlotKind::InitialState: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= net.subnets.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: InitialState subnet index out of range");
            }
            const auto &sn = net.subnets[static_cast<size_t>(sl.index)];
            const size_t expected_x0 = static_cast<size_t>(sn.n_svar) *
                                       static_cast<size_t>(sn.n_nodes) *
                                       static_cast<size_t>(sn.n_modes);
            if (static_cast<size_t>(len) != expected_x0) {
              throw std::invalid_argument(
                  "CppFitPosterior: InitialState length mismatch");
            }
            break;
          }
          case CppFitSlotKind::MonGain: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= plan.monitors.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: MonGain monitor index out of range");
            }
            if (static_cast<size_t>(len) !=
                plan.monitors[static_cast<size_t>(sl.index)].gain.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: MonGain length mismatch");
            }
            break;
          }
          case CppFitSlotKind::MonHrf: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= plan.monitors.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: MonHrf monitor index out of range");
            }
            if (static_cast<size_t>(len) !=
                plan.monitors[static_cast<size_t>(sl.index)]
                    .hrf_kernel.size()) {
              throw std::invalid_argument(
                  "CppFitPosterior: MonHrf length mismatch");
            }
            break;
          }
          case CppFitSlotKind::MonBwVec: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= plan.monitors.size() ||
                len < 1 || len > 10) {
              throw std::invalid_argument(
                  "CppFitPosterior: MonBwVec monitor index or len invalid");
            }
            break;
          }
          case CppFitSlotKind::MonBwField: {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= plan.monitors.size() ||
                sl.sub_idx < 0 || sl.sub_idx >= 10 || len != 1) {
              throw std::invalid_argument(
                  "CppFitPosterior: MonBwField monitor index/field invalid");
            }
            break;
          }
          case CppFitSlotKind::HorseshoeAux:
            break;
        }
      }

      for (const auto &kv : cfg_.bw_defaults) {
        if (kv.first < 0 ||
            static_cast<size_t>(kv.first) >= plan.monitors.size()) {
          throw std::invalid_argument(
              "CppFitPosterior: bw_defaults monitor index out of range");
        }
        if (!tvb::balloon_windkessel::detail::valid_parameters(
                fit_post_detail::to_bw_parameters(kv.second))) {
          throw std::invalid_argument(
              "CppFitPosterior: invalid bw_defaults BalloonWindkessel parameters");
        }
      }
      for (const auto &kv : cfg_.codim3_base_arcs) {
        if (kv.first < 0 ||
            static_cast<size_t>(kv.first) >= net.subnets.size()) {
          throw std::invalid_argument(
              "CppFitPosterior: codim3_base_arcs subnet index out of range");
        }
        for (double v : kv.second) {
          if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "CppFitPosterior: codim3_base_arcs contains non-finite entry");
          }
        }
      }
      if (!cfg_.targets.empty()) {
        const auto base_est = tvb::ir::AdjointRunner::estimate_memory_bytes(
            cfg_.seed_nets[si], cfg_.seed_plans[si], cfg_.base_config);
        if (base_est.total_bytes > cfg_.pool_memory_budget_bytes) {
          throw std::invalid_argument(
              "CppFitPosterior: baseline adjoint memory exceeds pool_memory_budget_bytes");
        }
        max_base_seed_bytes_ = std::max(max_base_seed_bytes_, base_est.total_bytes);
      }
    }

    // Pre-validate all prior bounds, sparsity structures, and hyperparameters.
    for (const auto &pr : cfg_.priors) {
      if (pr.theta_start < 0 || pr.theta_len <= 0 ||
          pr.theta_start + pr.theta_len > cfg_.theta_dim) {
        throw std::invalid_argument(
            "CppFitPosterior: prior slice out of range");
      }
      if (!std::isfinite(pr.weight) || pr.weight < 0.0) {
        throw std::invalid_argument(
            "CppFitPosterior: prior weight must be finite >= 0");
      }
      const size_t n = static_cast<size_t>(pr.theta_len);
      if (pr.kind == CppFitPriorKind::Gaussian) {
        std::vector<double> mu, sig;
        fit_post_detail::broadcast_or_check(pr.vec_a, n, "Gaussian mean", mu);
        fit_post_detail::broadcast_or_check(pr.vec_b, n, "Gaussian std", sig);
        for (size_t k = 0u; k < n; ++k) {
          if (!std::isfinite(mu[k]) || !(sig[k] > 0.0 && std::isfinite(sig[k]))) {
            throw std::invalid_argument(
                "CppFitPosterior: Gaussian prior requires finite mean and std > 0");
          }
        }
      } else if (pr.kind == CppFitPriorKind::Laplace) {
        std::vector<double> loc, sc;
        fit_post_detail::broadcast_or_check(pr.vec_a, n, "Laplace loc", loc);
        fit_post_detail::broadcast_or_check(pr.vec_b, n, "Laplace scale", sc);
        if (!(pr.scalar_a > 0.0 && std::isfinite(pr.scalar_a))) {
          throw std::invalid_argument(
              "CppFitPosterior: Laplace prior eps must be finite > 0");
        }
        for (size_t k = 0u; k < n; ++k) {
          if (!std::isfinite(loc[k]) || !(sc[k] > 0.0 && std::isfinite(sc[k]))) {
            throw std::invalid_argument(
                "CppFitPosterior: Laplace prior requires finite loc and scale > 0");
          }
        }
      } else if (pr.kind == CppFitPriorKind::GraphLaplacianDense) {
        if (pr.vec_a.size() != n * n) {
          throw std::invalid_argument(
              "CppFitPosterior: dense graph Laplacian matrix size mismatch");
        }
        if (!(pr.scalar_a >= 0.0 && std::isfinite(pr.scalar_a))) {
          throw std::invalid_argument(
              "CppFitPosterior: dense graph Laplacian alpha must be finite >= 0");
        }
        for (double v : pr.vec_a) {
          if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "CppFitPosterior: dense graph Laplacian contains non-finite entry");
          }
        }
      } else if (pr.kind == CppFitPriorKind::GraphLaplacianCsr) {
        if (pr.csr_indptr.size() != n + 1u ||
            pr.csr_indices.size() != pr.vec_b.size()) {
          throw std::invalid_argument(
              "CppFitPosterior: CSR graph Laplacian buffer size mismatch");
        }
        if (!(pr.scalar_a >= 0.0 && std::isfinite(pr.scalar_a))) {
          throw std::invalid_argument(
              "CppFitPosterior: CSR graph Laplacian alpha must be finite >= 0");
        }
        if (pr.csr_indptr[0] != 0 ||
            static_cast<size_t>(pr.csr_indptr[n]) != pr.csr_indices.size()) {
          throw std::invalid_argument(
              "CppFitPosterior: CSR graph Laplacian indptr endpoints invalid");
        }
        for (size_t i = 0u; i < n; ++i) {
          if (pr.csr_indptr[i] < 0 ||
              pr.csr_indptr[i] > pr.csr_indptr[i + 1u]) {
            throw std::invalid_argument(
                "CppFitPosterior: CSR graph Laplacian indptr must be non-decreasing");
          }
        }
        for (size_t p = 0u; p < pr.csr_indices.size(); ++p) {
          const int32_t j = pr.csr_indices[p];
          if (j < 0 || static_cast<size_t>(j) >= n ||
              !std::isfinite(pr.vec_b[p])) {
            throw std::invalid_argument(
                "CppFitPosterior: CSR graph Laplacian index/value out of range");
          }
        }
      } else if (pr.kind == CppFitPriorKind::HorseshoeCollapsed) {
        if (!(pr.scalar_a > 0.0 && std::isfinite(pr.scalar_a)) ||
            !(pr.scalar_b > 0.0 && std::isfinite(pr.scalar_b)) ||
            !(pr.scalar_c >= 0.0 && std::isfinite(pr.scalar_c))) {
          throw std::invalid_argument(
              "CppFitPosterior: HorseshoeCollapsed hyperparameters invalid");
        }
      } else if (pr.kind == CppFitPriorKind::HorseshoeJoint) {
        if (pr.aux_theta_start < 0 ||
            pr.aux_theta_len != pr.theta_len + 2 ||
            pr.aux_theta_start + pr.aux_theta_len > cfg_.theta_dim ||
            !(pr.scalar_a > 0.0 && std::isfinite(pr.scalar_a)) ||
            !(pr.scalar_b > 0.0 && std::isfinite(pr.scalar_b)) ||
            !(pr.scalar_c > 0.0 && std::isfinite(pr.scalar_c)) ||
            !(pr.scalar_d > 0.0 && std::isfinite(pr.scalar_d))) {
          throw std::invalid_argument(
              "CppFitPosterior: joint horseshoe slice or hyperparameters invalid");
        }
      } else if (pr.kind == CppFitPriorKind::InferenceMarginal) {
        pr.infer_spec.validate(false);
      } else {
        throw std::invalid_argument("CppFitPosterior: unknown prior kind");
      }
    }
  }

  class ExecutionView final : public PosteriorModel {
   public:
    ExecutionView(const CppFitPosterior &post, int outer_workers,
                  const std::atomic<bool> *cancel_flag)
        : post_(post),
          outer_workers_(std::max(1, outer_workers)),
          cancel_flag_(cancel_flag) {}

    int dim() const override { return post_.dim(); }

    bool eval_log_prob(const double *u, double &lp_out) const override {
      return post_.eval_with_context(u, lp_out, nullptr, outer_workers_,
                                     cancel_flag_);
    }

    bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                double *grad_out) const override {
      if (grad_out == nullptr) {
        throw std::invalid_argument(
            "CppFitPosterior::ExecutionView::eval_log_prob_and_grad: null grad_out");
      }
      return post_.eval_with_context(u, lp_out, grad_out, outer_workers_,
                                     cancel_flag_);
    }

   private:
    const CppFitPosterior &post_;
    int outer_workers_ = 1;
    const std::atomic<bool> *cancel_flag_ = nullptr;
  };

  ExecutionView make_execution_view(
      int outer_workers, const std::atomic<bool> *cancel_flag) const {
    return ExecutionView(*this, outer_workers, cancel_flag);
  }

  size_t max_budget_outer_workers() const noexcept {
    if (cfg_.targets.empty() || cfg_.seed_nets.empty() || max_base_seed_bytes_ == 0u) {
      return std::numeric_limits<size_t>::max();
    }
    return std::max<size_t>(
        size_t{1}, cfg_.pool_memory_budget_bytes / max_base_seed_bytes_);
  }

  int dim() const override { return active_dim_; }
  int theta_dim() const noexcept { return cfg_.theta_dim; }
  double loss_scale() const noexcept { return cfg_.loss_scale; }

  void u_to_theta(const double *u, double *theta_out) const {
    if (u == nullptr || theta_out == nullptr) {
      throw std::invalid_argument(
          "CppFitPosterior::u_to_theta: null buffer");
    }
    if (!u_to_theta_impl(u, theta_out, nullptr, nullptr, nullptr, nullptr,
                         nullptr)) {
      throw std::invalid_argument(
          "CppFitPosterior::u_to_theta: non-finite u or transform output");
    }
  }

  void theta_to_u(const double *theta, double *u_out) const {
    if (theta == nullptr || u_out == nullptr) {
      throw std::invalid_argument(
          "CppFitPosterior::theta_to_u: null buffer");
    }
    const size_t n_sc = scalar_specs_.size();
    if (n_sc > 0u) {
      std::vector<double> th_sc(n_sc);
      std::vector<double> u_sc(n_sc);
      for (size_t i = 0u; i < n_sc; ++i) {
        th_sc[i] = theta[static_cast<size_t>(scalar_th_idx_[i])];
      }
      tvb::fit::optim::bijector_inverse_vec(th_sc.data(), scalar_specs_.data(),
                                            n_sc, u_sc.data());
      for (size_t i = 0u; i < n_sc; ++i) {
        u_out[static_cast<size_t>(scalar_u_idx_[i])] = u_sc[i];
      }
    }
    for (const auto &blk : simplex_blocks_) {
      tvb::fit::optim::stick_breaking_simplex_inverse(
          theta + blk.z_start, static_cast<size_t>(blk.K), u_out + blk.u_start);
    }
  }

  std::vector<double> u_batch_to_theta(const double *u_batch,
                                       size_t n_rows) const {
    if (n_rows > 0u && u_batch == nullptr) {
      throw std::invalid_argument(
          "CppFitPosterior::u_batch_to_theta: null u_batch");
    }
    std::vector<double> out(n_rows * static_cast<size_t>(cfg_.theta_dim), 0.0);
    for (size_t r = 0u; r < n_rows; ++r) {
      u_to_theta(u_batch + r * static_cast<size_t>(active_dim_),
                 out.data() + r * static_cast<size_t>(cfg_.theta_dim));
    }
    return out;
  }

  bool eval_log_prob(const double *u, double &lp_out) const override {
    return eval_with_context(u, lp_out, nullptr, cfg_.outer_parallel_workers,
                             nullptr);
  }

  bool eval_log_prob_and_grad(const double *u, double &lp_out,
                              double *grad_out) const override {
    if (grad_out == nullptr) {
      throw std::invalid_argument(
          "CppFitPosterior::eval_log_prob_and_grad: null grad_out");
    }
    return eval_with_context(u, lp_out, grad_out, cfg_.outer_parallel_workers,
                             nullptr);
  }

 private:
  struct SimplexBlock {
    int z_start = 0;
    int K = 0;
    int u_start = 0;
  };

  struct FrozenEntry {
    int theta_idx = 0;
    double value = 0.0;
  };

  static bool any_nonzero(const std::vector<uint8_t> &v) {
    for (uint8_t b : v) {
      if (b != 0u) return true;
    }
    return false;
  }

  bool u_to_theta_impl(const double *u, double *theta_out,
                       std::vector<double> *dth_du_scalar_out,
                       std::vector<double> *grad_logjac_scalar_out,
                       std::vector<double> *grad_logjac_simplex_u_out,
                       std::vector<double> *z_stick_buf_out,
                       double *log_jac_out) const {
    for (int d = 0; d < active_dim_; ++d) {
      if (!std::isfinite(u[d])) return false;
    }
    std::fill(theta_out, theta_out + cfg_.theta_dim, 0.0);
    for (const auto &fe : frozen_entries_) {
      theta_out[static_cast<size_t>(fe.theta_idx)] = fe.value;
    }

    double total_log_jac = 0.0;
    const size_t n_sc = scalar_specs_.size();
    if (n_sc > 0u) {
      std::vector<double> u_sc(n_sc);
      std::vector<double> th_sc(n_sc);
      std::vector<double> dth_sc(n_sc);
      for (size_t i = 0u; i < n_sc; ++i) {
        u_sc[i] = u[static_cast<size_t>(scalar_u_idx_[i])];
      }
      tvb::fit::optim::bijector_forward_vec(u_sc.data(), scalar_specs_.data(),
                                            n_sc, th_sc.data(), dth_sc.data());
      for (size_t i = 0u; i < n_sc; ++i) {
        if (!std::isfinite(th_sc[i]) || !std::isfinite(dth_sc[i])) return false;
        theta_out[static_cast<size_t>(scalar_th_idx_[i])] = th_sc[i];
      }
      if (dth_du_scalar_out != nullptr) *dth_du_scalar_out = std::move(dth_sc);

      const bool need_lj =
          (log_jac_out != nullptr) || (grad_logjac_scalar_out != nullptr);
      if (need_lj) {
        std::vector<double> g_lj(n_sc, 0.0);
        const double lj_sc =
            tvb::fit::optim::bijector_log_abs_det_jac_and_grad(
                u_sc.data(), scalar_specs_.data(), n_sc,
                (grad_logjac_scalar_out != nullptr) ? g_lj.data() : nullptr);
        if (!std::isfinite(lj_sc)) return false;
        total_log_jac += lj_sc;
        if (grad_logjac_scalar_out != nullptr) {
          for (double v : g_lj) {
            if (!std::isfinite(v)) return false;
          }
          *grad_logjac_scalar_out = std::move(g_lj);
        }
      }
    }

    size_t total_simplex_th = 0u;
    for (const auto &blk : simplex_blocks_) {
      total_simplex_th += static_cast<size_t>(blk.K);
    }
    if (z_stick_buf_out != nullptr) {
      z_stick_buf_out->assign(total_simplex_th, 0.0);
    }
    if (grad_logjac_simplex_u_out != nullptr) {
      grad_logjac_simplex_u_out->assign(static_cast<size_t>(active_dim_), 0.0);
    }

    const bool need_sp_lj =
        (log_jac_out != nullptr) || (grad_logjac_simplex_u_out != nullptr);
    size_t stick_off = 0u;
    for (const auto &blk : simplex_blocks_) {
      double *z_ptr = (z_stick_buf_out != nullptr && blk.K > 0)
                          ? (z_stick_buf_out->data() + stick_off)
                          : nullptr;
      tvb::fit::optim::stick_breaking_simplex_forward(
          u + blk.u_start, static_cast<size_t>(blk.K), theta_out + blk.z_start,
          z_ptr);
      if (need_sp_lj) {
        double *glj_ptr =
            (grad_logjac_simplex_u_out != nullptr)
                ? (grad_logjac_simplex_u_out->data() + blk.u_start)
                : nullptr;
        const double lj_sp =
            tvb::fit::optim::stick_breaking_simplex_log_abs_det_jac_and_grad(
                u + blk.u_start, static_cast<size_t>(blk.K), glj_ptr);
        if (!std::isfinite(lj_sp)) return false;
        total_log_jac += lj_sp;
        if (glj_ptr != nullptr) {
          for (int j = 0; j < blk.K - 1; ++j) {
            if (!std::isfinite(glj_ptr[j])) return false;
          }
        }
      }
      stick_off += static_cast<size_t>(blk.K);
    }

    if (log_jac_out != nullptr) *log_jac_out = total_log_jac;
    return true;
  }

  bool build_seed_config(
      const double *theta, bool compute_grad,
      tvb::ir::AdjointConfig &cfg_out,
      std::vector<std::vector<double>> &eff_weights_out,
      std::vector<std::vector<uint8_t>> &mult_masks_out) const {
    cfg_out = cfg_.base_config;
    cfg_out.collect_outputs = !cfg_.targets.empty();
    cfg_out.collect_final_states = false;

    if (!compute_grad) {
      cfg_out.want_grad_initial_states = false;
      cfg_out.want_grad_subnet_params = false;
      cfg_out.want_grad_neural_ode_weights = false;
      cfg_out.want_grad_coupling_params = false;
      cfg_out.want_grad_coupling_scale = false;
      cfg_out.want_grad_proj_weights = false;
      cfg_out.want_grad_proj_cv = false;
      cfg_out.want_grad_proj_lengths = false;
      cfg_out.want_grad_monitor_params = false;
      cfg_out.want_grad_stim_scales = false;
    }

    // Track per-monitor BW vector overrides when MonBwField/MonBwVec slots apply.
    std::vector<std::pair<int, std::array<double, 10>>> bw_accum;
    auto get_bw_entry = [&](int mon_idx) -> std::array<double, 10> & {
      for (auto &kv : bw_accum) {
        if (kv.first == mon_idx) return kv.second;
      }
      std::array<double, 10> init = fit_post_detail::default_bw_params();
      for (const auto &d : cfg_.bw_defaults) {
        if (d.first == mon_idx) {
          init = d.second;
          break;
        }
      }
      bw_accum.emplace_back(mon_idx, init);
      return bw_accum.back().second;
    };

    std::vector<std::pair<int, std::array<double, 6>>> codim3_accum;
    if (has_codim3_slots_) {
      codim3_accum = cfg_.codim3_base_arcs;
    }

    eff_weights_out.resize(cfg_.slots.size());
    mult_masks_out.resize(cfg_.slots.size());

    for (size_t si = 0u; si < cfg_.slots.size(); ++si) {
      const auto &sl = cfg_.slots[si];
      const double *th = theta + sl.z_start;
      const int len = sl.z_stop - sl.z_start;

      switch (sl.kind) {
        case CppFitSlotKind::SubnetParam: {
          if (compute_grad) cfg_out.want_grad_subnet_params = true;
          tvb::ir::SweepOverrideSpec ov;
          ov.target = tvb::ir::OverrideTarget::SubnetParam;
          ov.index = sl.index;
          ov.param_idx = sl.sub_idx;
          ov.node_idx = (sl.node_idx >= 0) ? sl.node_idx : -1;
          ov.stim_idx = 0;
          ov.values.resize(static_cast<size_t>(len));
          for (int k = 0; k < len; ++k) {
            if (!fit_post_detail::to_finite_f32(
                    th[k], ov.values[static_cast<size_t>(k)])) {
              return false;
            }
          }
          cfg_out.overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::Codim3Arc: {
          if (compute_grad) cfg_out.want_grad_subnet_params = true;
          if (!std::isfinite(th[0])) return false;
          std::array<double, 6> *arc_ptr = nullptr;
          for (auto &kv : codim3_accum) {
            if (kv.first == sl.index) {
              arc_ptr = &kv.second;
              break;
            }
          }
          if (arc_ptr == nullptr) {
            codim3_accum.emplace_back(sl.index, std::array<double, 6>{});
            arc_ptr = &codim3_accum.back().second;
          }
          if (sl.sub_idx >= 0 && sl.sub_idx < 6) {
            (*arc_ptr)[static_cast<size_t>(sl.sub_idx)] = th[0];
          }
          break;
        }
        case CppFitSlotKind::CouplingParam: {
          if (compute_grad) cfg_out.want_grad_coupling_params = true;
          float fval = 0.0f;
          if (!fit_post_detail::to_finite_f32(th[0], fval)) return false;
          tvb::ir::SweepOverrideSpec ov;
          ov.target = tvb::ir::OverrideTarget::CouplingParam;
          ov.index = sl.index;
          ov.param_idx = sl.sub_idx;
          ov.node_idx = -1;
          ov.stim_idx = 0;
          ov.values = {fval};
          cfg_out.overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::ProjScale: {
          if (compute_grad) cfg_out.want_grad_coupling_scale = true;
          float fval = 0.0f;
          if (!fit_post_detail::to_finite_f32(th[0], fval)) return false;
          tvb::ir::SweepOverrideSpec ov;
          ov.target = tvb::ir::OverrideTarget::CouplingScale;
          ov.index = sl.index;
          ov.param_idx = 0;
          ov.node_idx = -1;
          ov.stim_idx = 0;
          ov.values = {fval};
          cfg_out.overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::ProjCv: {
          if (compute_grad) cfg_out.want_grad_proj_cv = true;
          float fval = 0.0f;
          if (!(th[0] > 0.0) || !fit_post_detail::to_finite_f32(th[0], fval) ||
              !(fval > 0.0f)) {
            return false;
          }
          if (sl.proj_indices.empty()) {
            tvb::ir::SweepOverrideSpec ov;
            ov.target = tvb::ir::OverrideTarget::ProjectionCv;
            ov.index = sl.index;
            ov.values = {fval};
            cfg_out.overrides.push_back(std::move(ov));
          } else {
            for (int pi : sl.proj_indices) {
              tvb::ir::SweepOverrideSpec ov;
              ov.target = tvb::ir::OverrideTarget::ProjectionCv;
              ov.index = pi;
              ov.values = {fval};
              cfg_out.overrides.push_back(std::move(ov));
            }
          }
          break;
        }
        case CppFitSlotKind::ProjLengths: {
          if (compute_grad) cfg_out.want_grad_proj_lengths = true;
          tvb::ir::ProjFloatOverride ov;
          ov.proj_idx = sl.index;
          ov.values.resize(static_cast<size_t>(len));
          for (int k = 0; k < len; ++k) {
            if (th[k] < 0.0 ||
                !fit_post_detail::to_finite_f32(
                    th[k], ov.values[static_cast<size_t>(k)])) {
              return false;
            }
          }
          cfg_out.proj_length_overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::NeuralOdeWeights: {
          if (compute_grad) cfg_out.want_grad_neural_ode_weights = true;
          tvb::ir::SubnetFloatOverride ov;
          ov.subnet_idx = sl.index;
          ov.values.resize(static_cast<size_t>(len));
          for (int k = 0; k < len; ++k) {
            if (!fit_post_detail::to_finite_f32(
                    th[k], ov.values[static_cast<size_t>(k)])) {
              return false;
            }
          }
          cfg_out.neural_ode_weight_overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::StimScale: {
          if (compute_grad) cfg_out.want_grad_stim_scales = true;
          float fval = 0.0f;
          if (!fit_post_detail::to_finite_f32(th[0], fval)) return false;
          tvb::ir::SweepOverrideSpec ov;
          ov.target = tvb::ir::OverrideTarget::StimScale;
          ov.index = sl.index;
          ov.param_idx = 0;
          ov.node_idx = -1;
          ov.stim_idx = sl.sub_idx;
          ov.values = {fval};
          cfg_out.overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::ProjWeightsDirect:
        case CppFitSlotKind::ProjWeightsAdditive:
        case CppFitSlotKind::ProjWeightsMultiplicative: {
          if (compute_grad) cfg_out.want_grad_proj_weights = true;
          auto &we = eff_weights_out[si];
          we.resize(static_cast<size_t>(len));
          tvb::ir::ProjFloatOverride ov;
          ov.proj_idx = sl.index;
          ov.values.resize(static_cast<size_t>(len));
          if (sl.kind == CppFitSlotKind::ProjWeightsDirect) {
            for (int k = 0; k < len; ++k) {
              we[static_cast<size_t>(k)] = th[k];
              if (!fit_post_detail::to_finite_f32(
                      th[k], ov.values[static_cast<size_t>(k)])) {
                return false;
              }
            }
          } else if (sl.kind == CppFitSlotKind::ProjWeightsAdditive) {
            for (int k = 0; k < len; ++k) {
              const double base =
                  (static_cast<size_t>(k) < sl.base_values.size())
                      ? sl.base_values[static_cast<size_t>(k)]
                      : 0.0;
              const double w = base + th[k];
              we[static_cast<size_t>(k)] = w;
              if (!fit_post_detail::to_finite_f32(
                      w, ov.values[static_cast<size_t>(k)])) {
                return false;
              }
            }
          } else {
            auto &mk = mult_masks_out[si];
            mk.resize(static_cast<size_t>(len));
            for (int k = 0; k < len; ++k) {
              const double base =
                  (static_cast<size_t>(k) < sl.base_values.size())
                      ? sl.base_values[static_cast<size_t>(k)]
                      : 0.0;
              const bool in_range = (th[k] >= -20.0 && th[k] <= 20.0);
              const double tc = std::max(-20.0, std::min(20.0, th[k]));
              const double w = base * std::exp(tc);
              we[static_cast<size_t>(k)] = w;
              mk[static_cast<size_t>(k)] = in_range ? uint8_t{1} : uint8_t{0};
              if (!fit_post_detail::to_finite_f32(
                      w, ov.values[static_cast<size_t>(k)])) {
                return false;
              }
            }
          }
          cfg_out.proj_weight_overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::InitialState: {
          if (compute_grad) cfg_out.want_grad_initial_states = true;
          if (sl.index < 0) return false;
          if (static_cast<size_t>(sl.index) >= cfg_out.initial_states.size()) {
            cfg_out.initial_states.resize(static_cast<size_t>(sl.index) + 1u);
          }
          auto &st = cfg_out.initial_states[static_cast<size_t>(sl.index)];
          st.resize(static_cast<size_t>(len));
          for (int k = 0; k < len; ++k) {
            if (!fit_post_detail::to_finite_f32(
                    th[k], st[static_cast<size_t>(k)])) {
              return false;
            }
          }
          break;
        }
        case CppFitSlotKind::MonGain: {
          if (compute_grad) cfg_out.want_grad_monitor_params = true;
          tvb::ir::MonitorGainOverride ov;
          ov.monitor_idx = sl.index;
          ov.gain.resize(static_cast<size_t>(len));
          for (int k = 0; k < len; ++k) {
            if (!fit_post_detail::to_finite_f32(
                    th[k], ov.gain[static_cast<size_t>(k)])) {
              return false;
            }
          }
          cfg_out.monitor_gain_overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::MonHrf: {
          if (compute_grad) cfg_out.want_grad_monitor_params = true;
          for (int k = 0; k < len; ++k) {
            if (!std::isfinite(th[k])) return false;
          }
          tvb::ir::MonitorHrfOverride ov;
          ov.monitor_idx = sl.index;
          ov.hrf_kernel.assign(th, th + len);
          cfg_out.monitor_hrf_overrides.push_back(std::move(ov));
          break;
        }
        case CppFitSlotKind::MonBwVec: {
          if (compute_grad) cfg_out.want_grad_monitor_params = true;
          auto &bp = get_bw_entry(sl.index);
          const int copy_n = std::min(len, 10);
          for (int k = 0; k < copy_n; ++k) {
            if (!std::isfinite(th[k])) return false;
            bp[static_cast<size_t>(k)] = th[k];
          }
          break;
        }
        case CppFitSlotKind::MonBwField: {
          if (compute_grad) cfg_out.want_grad_monitor_params = true;
          auto &bp = get_bw_entry(sl.index);
          if (sl.sub_idx >= 0 && sl.sub_idx < 10) {
            if (!std::isfinite(th[0])) return false;
            bp[static_cast<size_t>(sl.sub_idx)] = th[0];
          }
          break;
        }
        case CppFitSlotKind::HorseshoeAux:
          break;
      }
    }

    for (const auto &kv : bw_accum) {
      if (!tvb::balloon_windkessel::detail::valid_parameters(
              fit_post_detail::to_bw_parameters(kv.second))) {
        return false;
      }
      tvb::ir::MonitorBwOverride ov;
      ov.monitor_idx = kv.first;
      ov.params = kv.second;
      ov.has_params = true;
      cfg_out.monitor_bw_overrides.push_back(std::move(ov));
    }

    if (has_codim3_slots_) {
      std::vector<tvb::ir::DerivedRecomputeSpec> filtered;
      filtered.reserve(cfg_out.derived_recompute.size() + codim3_accum.size());
      for (const auto &dr : cfg_out.derived_recompute) {
        if (!dr.has_codim3_arc) filtered.push_back(dr);
      }
      for (const auto &kv : codim3_accum) {
        tvb::ir::DerivedRecomputeSpec dr;
        dr.subnet_idx = kv.first;
        dr.has_codim3_arc = true;
        dr.codim3_arc = kv.second;
        filtered.push_back(dr);
      }
      cfg_out.derived_recompute = std::move(filtered);
    }

    return true;
  }

  void accumulate_adjoint_theta_grad(
      const tvb::ir::AdjointResult &adj,
      const std::vector<std::vector<double>> &eff_weights,
      const std::vector<std::vector<uint8_t>> &mult_masks,
      double scale, double *grad_theta) const {
    for (size_t si = 0u; si < cfg_.slots.size(); ++si) {
      const auto &sl = cfg_.slots[si];
      double *g_sl = grad_theta + sl.z_start;
      const int len = sl.z_stop - sl.z_start;

      switch (sl.kind) {
        case CppFitSlotKind::SubnetParam: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_subnet_params.size() ||
              static_cast<size_t>(sl.index) >= adj.subnet_parm_shapes.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_subnet_params index out of range");
          }
          const auto &mat = adj.grad_subnet_params[static_cast<size_t>(sl.index)];
          const int n_nodes =
              adj.subnet_parm_shapes[static_cast<size_t>(sl.index)][0];
          const int n_params =
              adj.subnet_parm_shapes[static_cast<size_t>(sl.index)][1];
          if (sl.sub_idx < 0 || sl.sub_idx >= n_params ||
              mat.size() < static_cast<size_t>(n_nodes) * static_cast<size_t>(n_params)) {
            throw std::runtime_error(
                "CppFitPosterior: grad_subnet_params inner shape out of range");
          }
          if (sl.node_idx == -1) {
            double s = 0.0;
            for (int n = 0; n < n_nodes; ++n) {
              s += mat[static_cast<size_t>(n) * n_params + sl.sub_idx];
            }
            g_sl[0] += scale * s;
          } else if (sl.node_idx == -2) {
            if (len > n_nodes) {
              throw std::runtime_error(
                  "CppFitPosterior: regional grad_subnet_params length mismatch");
            }
            for (int n = 0; n < len; ++n) {
              g_sl[n] += scale * mat[static_cast<size_t>(n) * n_params + sl.sub_idx];
            }
          } else {
            if (sl.node_idx < 0 || sl.node_idx >= n_nodes) {
              throw std::runtime_error(
                  "CppFitPosterior: grad_subnet_params node_idx out of range");
            }
            g_sl[0] += scale * mat[static_cast<size_t>(sl.node_idx) * n_params +
                                   sl.sub_idx];
          }
          break;
        }
        case CppFitSlotKind::Codim3Arc: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_codim3_arcs.size() ||
              sl.sub_idx < 0 || sl.sub_idx >= 6) {
            throw std::runtime_error(
                "CppFitPosterior: grad_codim3_arcs index out of range");
          }
          g_sl[0] +=
              scale * adj.grad_codim3_arcs[static_cast<size_t>(sl.index)]
                                          [static_cast<size_t>(sl.sub_idx)];
          break;
        }
        case CppFitSlotKind::CouplingParam: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_coupling_params.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_coupling_params index out of range");
          }
          const auto &gv =
              adj.grad_coupling_params[static_cast<size_t>(sl.index)];
          if (sl.sub_idx < 0 || static_cast<size_t>(sl.sub_idx) >= gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_coupling_params sub_idx out of range");
          }
          g_sl[0] += scale * gv[static_cast<size_t>(sl.sub_idx)];
          break;
        }
        case CppFitSlotKind::ProjScale: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_coupling_scale.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_coupling_scale index out of range");
          }
          g_sl[0] += scale * adj.grad_coupling_scale[static_cast<size_t>(sl.index)];
          break;
        }
        case CppFitSlotKind::ProjCv: {
          if (sl.proj_indices.empty()) {
            if (sl.index < 0 ||
                static_cast<size_t>(sl.index) >= adj.grad_proj_cv.size()) {
              throw std::runtime_error(
                  "CppFitPosterior: grad_proj_cv index out of range");
            }
            g_sl[0] += scale * adj.grad_proj_cv[static_cast<size_t>(sl.index)];
          } else {
            for (int pi : sl.proj_indices) {
              if (pi < 0 || static_cast<size_t>(pi) >= adj.grad_proj_cv.size()) {
                throw std::runtime_error(
                    "CppFitPosterior: grad_proj_cv proj_indices entry out of range");
              }
              g_sl[0] += scale * adj.grad_proj_cv[static_cast<size_t>(pi)];
            }
          }
          break;
        }
        case CppFitSlotKind::ProjLengths: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_proj_lengths.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_proj_lengths index out of range");
          }
          const auto &gv = adj.grad_proj_lengths[static_cast<size_t>(sl.index)];
          if (static_cast<size_t>(len) > gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_proj_lengths length mismatch");
          }
          for (int k = 0; k < len; ++k) g_sl[k] += scale * gv[static_cast<size_t>(k)];
          break;
        }
        case CppFitSlotKind::NeuralOdeWeights: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >=
                  adj.grad_neural_ode_weights.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_neural_ode_weights index out of range");
          }
          const auto &gv =
              adj.grad_neural_ode_weights[static_cast<size_t>(sl.index)];
          if (static_cast<size_t>(len) > gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_neural_ode_weights length mismatch");
          }
          for (int k = 0; k < len; ++k) g_sl[k] += scale * gv[static_cast<size_t>(k)];
          break;
        }
        case CppFitSlotKind::StimScale: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_stim_scales.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_stim_scales index out of range");
          }
          const auto &gv = adj.grad_stim_scales[static_cast<size_t>(sl.index)];
          if (sl.sub_idx < 0 || static_cast<size_t>(sl.sub_idx) >= gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_stim_scales stim_idx out of range");
          }
          g_sl[0] += scale * gv[static_cast<size_t>(sl.sub_idx)];
          break;
        }
        case CppFitSlotKind::ProjWeightsDirect:
        case CppFitSlotKind::ProjWeightsAdditive: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_proj_weights.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_proj_weights index out of range");
          }
          const auto &gv = adj.grad_proj_weights[static_cast<size_t>(sl.index)];
          if (static_cast<size_t>(len) > gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_proj_weights length mismatch");
          }
          for (int k = 0; k < len; ++k) g_sl[k] += scale * gv[static_cast<size_t>(k)];
          break;
        }
        case CppFitSlotKind::ProjWeightsMultiplicative: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_proj_weights.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_proj_weights index out of range");
          }
          const auto &gv = adj.grad_proj_weights[static_cast<size_t>(sl.index)];
          const auto &we = eff_weights[si];
          const auto &mk = mult_masks[si];
          if (static_cast<size_t>(len) > gv.size() ||
              static_cast<size_t>(len) > we.size() ||
              static_cast<size_t>(len) > mk.size()) {
            throw std::runtime_error(
                "CppFitPosterior: multiplicative grad_proj_weights length mismatch");
          }
          for (int k = 0; k < len; ++k) {
            const size_t uk = static_cast<size_t>(k);
            if (mk[uk] != 0u) g_sl[k] += scale * gv[uk] * we[uk];
          }
          break;
        }
        case CppFitSlotKind::InitialState: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_initial_states.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_initial_states index out of range");
          }
          const auto &gv = adj.grad_initial_states[static_cast<size_t>(sl.index)];
          if (static_cast<size_t>(len) > gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_initial_states length mismatch");
          }
          for (int k = 0; k < len; ++k) g_sl[k] += scale * gv[static_cast<size_t>(k)];
          break;
        }
        case CppFitSlotKind::MonGain: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_monitor_gain.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_gain index out of range");
          }
          const auto &gv = adj.grad_monitor_gain[static_cast<size_t>(sl.index)];
          if (static_cast<size_t>(len) > gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_gain length mismatch");
          }
          for (int k = 0; k < len; ++k) g_sl[k] += scale * gv[static_cast<size_t>(k)];
          break;
        }
        case CppFitSlotKind::MonHrf: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >= adj.grad_monitor_hrf.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_hrf index out of range");
          }
          const auto &gv = adj.grad_monitor_hrf[static_cast<size_t>(sl.index)];
          if (static_cast<size_t>(len) > gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_hrf length mismatch");
          }
          for (int k = 0; k < len; ++k) g_sl[k] += scale * gv[static_cast<size_t>(k)];
          break;
        }
        case CppFitSlotKind::MonBwVec: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >=
                  adj.grad_monitor_bw_params.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_bw_params index out of range");
          }
          const auto &gv =
              adj.grad_monitor_bw_params[static_cast<size_t>(sl.index)];
          if (static_cast<size_t>(len) > gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_bw_params length mismatch");
          }
          for (int k = 0; k < len; ++k) g_sl[k] += scale * gv[static_cast<size_t>(k)];
          break;
        }
        case CppFitSlotKind::MonBwField: {
          if (sl.index < 0 ||
              static_cast<size_t>(sl.index) >=
                  adj.grad_monitor_bw_params.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_bw_params index out of range");
          }
          const auto &gv =
              adj.grad_monitor_bw_params[static_cast<size_t>(sl.index)];
          if (sl.sub_idx < 0 || static_cast<size_t>(sl.sub_idx) >= gv.size()) {
            throw std::runtime_error(
                "CppFitPosterior: grad_monitor_bw_params field out of range");
          }
          g_sl[0] += scale * gv[static_cast<size_t>(sl.sub_idx)];
          break;
        }
        case CppFitSlotKind::HorseshoeAux:
          break;
      }
    }
  }

  bool eval_priors(const double *theta, double &prior_loss_out,
                   double *grad_theta_out) const {
    double total = 0.0;
    for (const auto &pr : cfg_.priors) {
      const double *x = theta + pr.theta_start;
      const size_t n = static_cast<size_t>(pr.theta_len);
      const double w = pr.weight;
      switch (pr.kind) {
        case CppFitPriorKind::Gaussian: {
          std::vector<double> mu, sig;
          fit_post_detail::broadcast_or_check(pr.vec_a, n, "Gaussian mean", mu);
          fit_post_detail::broadcast_or_check(pr.vec_b, n, "Gaussian std", sig);
          const auto r = tvb::fit::optim::gaussian_prior_nll_grad(
              x, mu.data(), sig.data(), n);
          if (!std::isfinite(r.nll)) return false;
          total += w * r.nll;
          if (grad_theta_out != nullptr) {
            for (size_t k = 0u; k < n; ++k) {
              if (!std::isfinite(r.grad[k])) return false;
              grad_theta_out[static_cast<size_t>(pr.theta_start) + k] +=
                  w * r.grad[k];
            }
          }
          break;
        }
        case CppFitPriorKind::Laplace: {
          std::vector<double> loc, sc;
          fit_post_detail::broadcast_or_check(pr.vec_a, n, "Laplace loc", loc);
          fit_post_detail::broadcast_or_check(pr.vec_b, n, "Laplace scale", sc);
          const auto r = tvb::fit::optim::laplace_prior_nll_grad(
              x, loc.data(), sc.data(), n, pr.scalar_a);
          if (!std::isfinite(r.nll)) return false;
          total += w * r.nll;
          if (grad_theta_out != nullptr) {
            for (size_t k = 0u; k < n; ++k) {
              if (!std::isfinite(r.grad[k])) return false;
              grad_theta_out[static_cast<size_t>(pr.theta_start) + k] +=
                  w * r.grad[k];
            }
          }
          break;
        }
        case CppFitPriorKind::GraphLaplacianDense: {
          const auto r = tvb::fit::optim::graph_laplacian_prior_nll_grad(
              x, pr.vec_a.data(), n, pr.scalar_a);
          if (!std::isfinite(r.nll)) return false;
          total += w * r.nll;
          if (grad_theta_out != nullptr) {
            for (size_t k = 0u; k < n; ++k) {
              if (!std::isfinite(r.grad[k])) return false;
              grad_theta_out[static_cast<size_t>(pr.theta_start) + k] +=
                  w * r.grad[k];
            }
          }
          break;
        }
        case CppFitPriorKind::GraphLaplacianCsr: {
          const double alpha = pr.scalar_a;
          std::vector<double> lx(n, 0.0);
          std::vector<double> ltx(n, 0.0);
          double quad = 0.0;
          for (size_t i = 0u; i < n; ++i) {
            const int32_t beg = pr.csr_indptr[i];
            const int32_t end = pr.csr_indptr[i + 1u];
            double row_acc = 0.0;
            for (int32_t p = beg; p < end; ++p) {
              const size_t j = static_cast<size_t>(pr.csr_indices[static_cast<size_t>(p)]);
              const double v = pr.vec_b[static_cast<size_t>(p)];
              row_acc += v * x[j];
              ltx[j] += v * x[i];
            }
            lx[i] = row_acc;
            quad += x[i] * row_acc;
          }
          const double nll = 0.5 * alpha * quad;
          if (!std::isfinite(nll)) return false;
          total += w * nll;
          if (grad_theta_out != nullptr) {
            for (size_t i = 0u; i < n; ++i) {
              const double gi = 0.5 * alpha * (lx[i] + ltx[i]);
              if (!std::isfinite(gi)) return false;
              grad_theta_out[static_cast<size_t>(pr.theta_start) + i] += w * gi;
            }
          }
          break;
        }
        case CppFitPriorKind::HorseshoeCollapsed: {
          const auto r = tvb::fit::optim::regularized_horseshoe_collapsed_nll_grad(
              x, n, pr.scalar_a, pr.scalar_b, pr.scalar_c);
          if (!std::isfinite(r.nll)) return false;
          total += w * r.nll;
          if (grad_theta_out != nullptr) {
            for (size_t k = 0u; k < n; ++k) {
              if (!std::isfinite(r.grad[k])) return false;
              grad_theta_out[static_cast<size_t>(pr.theta_start) + k] +=
                  w * r.grad[k];
            }
          }
          break;
        }
        case CppFitPriorKind::HorseshoeJoint: {
          const double *aux = theta + pr.aux_theta_start;
          const auto r = tvb::fit::optim::regularized_horseshoe_joint_nll_grad(
              x, aux, n, aux[n], aux[n + 1u], pr.scalar_a, pr.scalar_b,
              pr.scalar_c, pr.scalar_d);
          if (!std::isfinite(r.nll)) return false;
          total += w * r.nll;
          if (grad_theta_out != nullptr) {
            for (size_t k = 0u; k < n; ++k) {
              if (!std::isfinite(r.grad_delta_w[k]) ||
                  !std::isfinite(r.grad_log_lambda[k])) {
                return false;
              }
              grad_theta_out[static_cast<size_t>(pr.theta_start) + k] +=
                  w * r.grad_delta_w[k];
              grad_theta_out[static_cast<size_t>(pr.aux_theta_start) + k] +=
                  w * r.grad_log_lambda[k];
            }
            if (!std::isfinite(r.grad_log_tau) ||
                !std::isfinite(r.grad_log_c)) {
              return false;
            }
            grad_theta_out[static_cast<size_t>(pr.aux_theta_start) + n] +=
                w * r.grad_log_tau;
            grad_theta_out[static_cast<size_t>(pr.aux_theta_start) + n + 1u] +=
                w * r.grad_log_c;
          }
          break;
        }
        case CppFitPriorKind::InferenceMarginal: {
          for (size_t k = 0u; k < n; ++k) {
            double nll_k = 0.0;
            double grad_k = 0.0;
            pr.infer_spec.physical_nll_and_grad(x[k], w, nll_k, grad_k);
            if (!std::isfinite(nll_k) || !std::isfinite(grad_k)) return false;
            total += nll_k;
            if (grad_theta_out != nullptr) {
              grad_theta_out[static_cast<size_t>(pr.theta_start) + k] += grad_k;
            }
          }
          break;
        }
      }
    }
    if (!std::isfinite(total)) return false;
    prior_loss_out = total;
    return true;
  }

  bool eval_with_context(const double *u, double &lp_out, double *grad_out,
                         int outer_workers,
                         const std::atomic<bool> *cflag) const {
    if (fit_post_detail::is_cancelled(cflag)) {
      throw CancelledError("CppFitPosterior: cancelled");
    }
    if (u == nullptr) {
      throw std::invalid_argument("CppFitPosterior: null u pointer");
    }

    const bool want_grad = (grad_out != nullptr);
    std::vector<double> theta(static_cast<size_t>(cfg_.theta_dim), 0.0);
    std::vector<double> dth_du_scalar;
    std::vector<double> glj_scalar;
    std::vector<double> glj_simplex_u;
    std::vector<double> z_stick_buf;
    double log_jac = 0.0;

    if (!u_to_theta_impl(
            u, theta.data(), want_grad ? &dth_du_scalar : nullptr,
            want_grad ? &glj_scalar : nullptr,
            want_grad ? &glj_simplex_u : nullptr,
            want_grad ? &z_stick_buf : nullptr, &log_jac)) {
      lp_out = -std::numeric_limits<double>::infinity();
      return false;
    }

    std::vector<double> neg_grad_theta;
    if (want_grad) {
      neg_grad_theta.assign(static_cast<size_t>(cfg_.theta_dim), 0.0);
    }

    double prior_loss = 0.0;
    if (!eval_priors(theta.data(), prior_loss,
                     want_grad ? neg_grad_theta.data() : nullptr)) {
      lp_out = -std::numeric_limits<double>::infinity();
      return false;
    }

    double data_loss = 0.0;
    if (!cfg_.targets.empty()) {
      std::vector<std::vector<double>> eff_weights;
      std::vector<std::vector<uint8_t>> mult_masks;
      tvb::ir::AdjointConfig seed_cfg;
      if (!build_seed_config(theta.data(), want_grad, seed_cfg, eff_weights,
                             mult_masks)) {
        lp_out = -std::numeric_limits<double>::infinity();
        return false;
      }

      const size_t n_seeds = cfg_.seed_nets.size();
      std::vector<tvb::fit::optim::FusedAdjointSeedTask> tasks;
      tasks.reserve(n_seeds);
      size_t per_worker_bytes = 1u;
      for (size_t i = 0u; i < n_seeds; ++i) {
        const auto est = tvb::ir::AdjointRunner::estimate_memory_bytes(
            cfg_.seed_nets[i], cfg_.seed_plans[i], seed_cfg);
        per_worker_bytes = std::max<size_t>(per_worker_bytes, est.total_bytes);
        tvb::fit::optim::FusedAdjointSeedTask t;
        t.net = cfg_.seed_nets[i];
        t.plan = cfg_.seed_plans[i];
        t.config = seed_cfg;
        tasks.push_back(std::move(t));
      }

      const size_t outer_w = static_cast<size_t>(
          std::max(1, std::max(cfg_.outer_parallel_workers, outer_workers)));
      const size_t outer_budget =
          std::max<size_t>(1u, cfg_.pool_memory_budget_bytes / outer_w);
      if (per_worker_bytes > outer_budget) {
        lp_out = -std::numeric_limits<double>::infinity();
        return false;
      }
      const size_t mem_cap = std::max<size_t>(1u, outer_budget / per_worker_bytes);
#ifndef __EMSCRIPTEN__
      const size_t hw = std::max<size_t>(1u, std::thread::hardware_concurrency());
#else
      const size_t hw = 1u;
#endif
      const size_t inner_cap = std::max<size_t>(1u, hw / outer_w);
      const size_t n_workers =
          std::max<size_t>(1u, std::min({n_seeds, mem_cap, inner_cap}));

      tvb::fit::optim::AdjointBatchConfig bcfg;
      bcfg.pool_memory_budget_bytes = outer_budget;
      bcfg.max_workers = static_cast<int>(n_workers);

      tvb::fit::optim::FusedAdjointEvalResult fused;
      try {
        fused = tvb::fit::optim::run_fused_adjoint_targets(
            cfg_.seed_nets[0], cfg_.seed_plans[0], tasks, cfg_.targets,
            want_grad, bcfg, cflag);
      } catch (const CancelledError &) {
        throw;
      } catch (const std::runtime_error &) {
        if (fit_post_detail::is_cancelled(cflag)) {
          throw CancelledError("CppFitPosterior: cancelled");
        }
        throw;
      }

      data_loss = fused.data_loss;
      if (!std::isfinite(data_loss)) {
        lp_out = -std::numeric_limits<double>::infinity();
        return false;
      }

      if (want_grad) {
        const double inv_n_scaled =
            cfg_.loss_scale / static_cast<double>(n_seeds);
        for (const auto &sr : fused.seed_results) {
          accumulate_adjoint_theta_grad(sr, eff_weights, mult_masks,
                                        inv_n_scaled, neg_grad_theta.data());
        }
      }
    }

    const double lp = -cfg_.loss_scale * data_loss - prior_loss + log_jac;
    if (!std::isfinite(lp)) {
      lp_out = -std::numeric_limits<double>::infinity();
      return false;
    }

    if (want_grad) {
      for (size_t i = 0u; i < scalar_specs_.size(); ++i) {
        const double neg_g =
            neg_grad_theta[static_cast<size_t>(scalar_th_idx_[i])] *
            dth_du_scalar[i];
        const double g = -neg_g + glj_scalar[i];
        if (!std::isfinite(g)) {
          lp_out = -std::numeric_limits<double>::infinity();
          return false;
        }
        grad_out[scalar_u_idx_[i]] = g;
      }

      size_t stick_off = 0u;
      std::vector<double> tmp_gu;
      for (const auto &blk : simplex_blocks_) {
        tmp_gu.resize(static_cast<size_t>(blk.K - 1));
        tvb::fit::optim::stick_breaking_simplex_vjp(
            theta.data() + blk.z_start, z_stick_buf.data() + stick_off,
            neg_grad_theta.data() + blk.z_start, static_cast<size_t>(blk.K),
            tmp_gu.data());
        for (int j = 0; j < blk.K - 1; ++j) {
          const double g =
              -tmp_gu[static_cast<size_t>(j)] +
              glj_simplex_u[static_cast<size_t>(blk.u_start + j)];
          if (!std::isfinite(g)) {
            lp_out = -std::numeric_limits<double>::infinity();
            return false;
          }
          grad_out[blk.u_start + j] = g;
        }
        stick_off += static_cast<size_t>(blk.K);
      }
    }

    lp_out = lp;
    return true;
  }

  CppFitPosteriorConfig cfg_;
  int active_dim_ = 0;
  bool has_codim3_slots_ = false;
  size_t max_base_seed_bytes_ = 0u;
  std::vector<int> scalar_u_idx_;
  std::vector<int> scalar_th_idx_;
  std::vector<tvb::fit::optim::BijectorSpec> scalar_specs_;
  std::vector<SimplexBlock> simplex_blocks_;
  std::vector<FrozenEntry> frozen_entries_;
};

}  // namespace tvb::fit::bayes
