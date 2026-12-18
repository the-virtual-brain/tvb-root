#pragma once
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
/// @file tvb_shooting_posterior.hpp
/// @brief Pure C++17 GIL-free multiple-shooting @ref tvb::fit::bayes::PosteriorModel.
///
/// Reuses @ref tvb::fit::bayes::CppFitPosterior parameter mapping/priors and persistent
/// per-window @ref tvb::ir::AdjointRunner workspaces + worker threads for
/// zero-allocation multi-window optimization and Stan NUTS / Pathfinder / Laplace inference.
/// Zero Python / nanobind dependencies.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_fit_posterior.hpp"

namespace tvb::fit::bayes {

/// @addtogroup tvb_fit
/// @{

/// @brief Configuration for constructing a @ref CppShootingPosterior across time windows.
struct CppShootingPosteriorConfig {
  /// Base adjoint configuration shared across windows.
  tvb::ir::AdjointConfig base_config;
  /// Per-window compiled networks (`size == n_windows`).
  std::vector<std::shared_ptr<const tvb::ir::CompiledNetwork>> window_nets;
  /// Per-window monitor plans (`size == n_windows`).
  std::vector<std::shared_ptr<const tvb::ir::MonitorPlan>> window_plans;
  /// Per-window fitting targets (`size == n_windows`).
  std::vector<std::vector<tvb::fit::optim::FitTargetVariant>> window_targets;
  /// Shared physical parameter slot mappings.
  std::vector<CppFitSlotSpec> param_slots;
  /// Prior terms evaluated on constrained physical parameters.
  std::vector<CppFitPriorSpec> priors;
  /// Constrained physical parameter vector length (excluding shooting states).
  int param_theta_dim = 0;
  /// Number of shooting windows (`>= 1`).
  int n_windows = 1;
  /// Total flattened initial state dimensionality across subnets per window.
  int state_flat_dim = 0;
  /// Per-subnet flattened initial state element counts (`sum == state_flat_dim`).
  std::vector<int> subnet_state_sizes;
  /// Quadratic penalty weight on inter-window state continuity defects.
  double continuity_weight = 10.0;
  /// Quadratic penalty weight anchoring window-0 initial state to @ref x0_anchor.
  double anchor_x0_weight = 0.0;
  /// Reference initial state vector `[state_flat_dim]` when `anchor_x0_weight > 0`.
  std::vector<double> x0_anchor;
  /// Freeze window-0 initial state to @ref frozen_x0_win0 when `true`.
  bool freeze_x0 = false;
  /// Fixed window-0 initial state `[state_flat_dim]` used when `freeze_x0 == true`.
  std::vector<double> frozen_x0_win0;
  /// Likelihood / data-loss scaling multiplier.
  double loss_scale = 1.0;
  /// Include bijector `log |det J|` term in log-posterior when `true`.
  bool include_bijector_log_jac = true;
  /// Total memory budget in bytes for pooled window adjoint runners.
  size_t pool_memory_budget_bytes = 1024ull * 1024ull * 1024ull;
  /// Nominal number of concurrent outer chain/path workers.
  int outer_parallel_workers = 1;
  /// Optional cap on inner per-window worker threads (`0` = auto).
  int max_workers = 0;
  /// Default Balloon-Windkessel parameters per monitor index.
  std::vector<std::pair<int, std::array<double, 10>>> bw_defaults;
  /// Default 6D codim-3 arcs per subnet index.
  std::vector<std::pair<int, std::array<double, 6>>> codim3_base_arcs;
};

/// @brief Thread-safe multiple-shooting @ref PosteriorModel over parameters and window initial states.
class CppShootingPosterior : public PosteriorModel {
 public:
  /// @brief Construct multiple-shooting posterior model from @p cfg (validating windows, slots, and priors).
  explicit CppShootingPosterior(CppShootingPosteriorConfig cfg);
  /// @brief Destroy posterior model and release owned window runner pools.
  ~CppShootingPosterior();

  /// @brief Lightweight execution view binding outer parallelism and cancellation to this posterior.
  class ExecutionView final : public PosteriorModel {
   public:
    /// @brief Bind execution view to @p post with @p outer_workers and optional @p cancel_flag.
    ExecutionView(const CppShootingPosterior &post, int outer_workers,
                  const std::atomic<bool> *cancel_flag)
        : post_(post),
          outer_workers_(std::max(1, outer_workers)),
          cancel_flag_(cancel_flag) {}

    int dim() const override { return post_.dim(); }
    bool has_f32_primal() const noexcept override { return true; }

    bool eval_log_prob(const double *u, double &lp_out) const override {
      return post_.eval_with_context(u, lp_out, nullptr, outer_workers_,
                                     cancel_flag_);
    }

    bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                double *grad_out) const override {
      if (grad_out == nullptr) {
        throw std::invalid_argument(
            "CppShootingPosterior::ExecutionView: null grad_out");
      }
      return post_.eval_with_context(u, lp_out, grad_out, outer_workers_,
                                     cancel_flag_);
    }

   private:
    const CppShootingPosterior &post_;
    int outer_workers_ = 1;
    const std::atomic<bool> *cancel_flag_ = nullptr;
  };

  /// @brief Create an @ref ExecutionView with explicit outer worker count and cancellation flag.
  ExecutionView make_execution_view(
      int outer_workers, const std::atomic<bool> *cancel_flag) const;

  /// @brief Return maximum outer worker count allowed by `pool_memory_budget_bytes`.
  size_t max_budget_outer_workers() const noexcept;

  /// @brief Unconstrained active parameter + shooting-state dimensionality.
  int dim() const override { return active_dim_; }
  /// @brief Full constrained physical parameter + shooting-state vector size.
  int theta_dim() const noexcept { return full_z_dim_; }
  /// @brief Active parameter dimensionality excluding shooting states.
  int param_active_dim() const noexcept;
  /// @brief Return configured log-likelihood scaling factor.
  double loss_scale() const noexcept { return cfg_.loss_scale; }
  bool has_f32_primal() const noexcept override { return true; }

  /// @brief Total workspace buffer reallocations across shooting pool slots.
  uint64_t total_workspace_reallocs() const;

  /// @brief Map unconstrained vector @p u to constrained physical parameters and window states.
  void u_to_theta(const double *u, double *theta_full_out) const;

  /// @brief Map physical parameters and window states @p theta_full to unconstrained vector @p u_out.
  void theta_to_u(const double *theta_full, double *u_out) const;

  /// @brief Batch-convert `[n_rows, dim()]` unconstrained draws to physical parameters/states.
  std::vector<double> u_batch_to_theta(const double *u_batch,
                                       size_t n_rows) const;

  /// @brief Evaluate shooting log-posterior at unconstrained @p u.
  bool eval_log_prob(const double *u, double &lp_out) const override;

  /// @brief Evaluate shooting log-posterior and exact gradient wrt @p u.
  bool eval_log_prob_and_grad(const double *u, double &lp_out,
                              double *grad_out) const override;

 private:
  struct ShootingPoolSlot;

  static CppFitPosteriorConfig make_param_config(
      const CppShootingPosteriorConfig &scfg);

  bool eval_with_context(const double *u, double &lp_out, double *grad_out,
                         int outer_workers,
                         const std::atomic<bool> *cflag) const;

  CppShootingPosteriorConfig cfg_;
  std::unique_ptr<CppFitPosterior> param_post_;
  int active_state_dim_ = 0;
  int active_dim_ = 0;
  int full_z_dim_ = 0;
  size_t max_base_win_bytes_ = 0u;
  mutable std::mutex pool_mu_;
  mutable std::vector<std::unique_ptr<ShootingPoolSlot>> pool_slots_;
  mutable std::vector<size_t> free_pool_indices_;
};

/// @}

}  // namespace tvb::fit::bayes
