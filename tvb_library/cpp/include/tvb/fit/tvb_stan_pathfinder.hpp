#pragma once
// -*- coding: utf-8 -*-
//
/// @file tvb_stan_pathfinder.hpp
/// @brief Pure C++17 Stan-derived L-BFGS optimizer (strong Wolfe line search),
///        Pareto Smoothed Importance Sampling (PSIS / Zhang-Stephens 2009),
///        and single-/multi-path Pathfinder (Zhang et al. 2022).
///
/// Adapted from `stan-dev/stan` (BSD-3-Clause); see
/// `third_party/stan/THIRD_PARTY_LICENSES.md`. Zero Python / nanobind / Eigen /
/// Boost / TBB dependencies; WASM32-safe.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "tvb_stan_model.hpp"

namespace tvb::fit::bayes {

/// @addtogroup tvb_fit
/// @{

/// @brief Normalized importance weights and Pareto-k diagnostic from @ref psis_smooth_weights.
struct PsisResult {
  /// Normalized weights summing to `1.0`.
  std::vector<double> weights;      // normalized weights summing to 1.0
  /// Smoothed, truncated log weights (`<= 0`).
  std::vector<double> log_weights;  // smoothed, truncated log weights (<= 0)
  /// Fitted generalized Pareto tail shape diagnostic `k`.
  double pareto_k = std::numeric_limits<double>::quiet_NaN();
};

/// @brief Compute Pareto Smoothed Importance Sampling weights (Vehtari et al. 2024).
/// @param log_ratios Unnormalized log importance weights of length @p n.
/// @param n Number of importance draws.
/// @return @ref PsisResult containing normalized weights, log weights, and `pareto_k`.
PsisResult psis_smooth_weights(const double *log_ratios, size_t n);

/// @brief Configuration for strong-Wolfe L-BFGS optimization (@ref run_lbfgs).
struct LbfgsConfig {
  /// Maximum L-BFGS iterations.
  int max_iters = 200;
  /// Limited-memory secant pair history size.
  int history_size = 5;
  /// Initial line-search step length.
  double init_alpha = 1e-3;
  /// Absolute objective change tolerance.
  double tol_obj = 1e-12;
  /// Relative objective change tolerance.
  double tol_rel_obj = 1e4;
  /// Absolute gradient norm tolerance.
  double tol_grad = 1e-8;
  /// Relative gradient norm tolerance.
  double tol_rel_grad = 1e3;
  /// Parameter step norm tolerance.
  double tol_param = 1e-8;
  /// Initialization jitter radius around `u_init` / origin.
  double init_radius = 0.0;
  /// Deterministic Philox4x32 RNG seed.
  uint64_t seed = 0u;
  /// Record parameter, objective, and gradient trajectory when `true`.
  bool save_trajectory = false;
};

/// @brief Solution and optional optimization trajectory returned by @ref run_lbfgs.
struct LbfgsResult {
  /// Optimal unconstrained parameter vector `[D]`.
  std::vector<double> u_opt;
  /// Objective `log p(u_opt)` at termination.
  double lp = 0.0;
  /// Euclidean gradient norm at termination.
  double grad_norm = 0.0;
  /// Gradient `grad_u log p(u_opt)` at termination `[D]`.
  std::vector<double> grad_opt;
  /// Number of L-BFGS iterations executed.
  int n_iters = 0;
  /// Convergence/termination status code.
  int term_code = 0;
  /// Total objective+gradient evaluations executed.
  uint64_t n_grad_evals = 0u;
  /// `true` if optimization reached a finite state without failure.
  bool success = false;
  /// Human-readable termination message.
  std::string message;
  /// Recorded iterate trajectory `[T, D]` when `save_trajectory == true`.
  std::vector<double> trajectory_u;     // row-major [T, D] when save_trajectory=true
  /// Recorded `log p(u_t)` trajectory `[T]`.
  std::vector<double> trajectory_lp;    // [T]
  /// Recorded `grad_u log p(u_t)` trajectory `[T, D]`.
  std::vector<double> trajectory_grad;  // row-major [T, D], grad_u log p(u_t)
};

/// @brief Maximize `log p(u)` on @p model using strong-Wolfe L-BFGS.
/// @param model Unconstrained @ref PosteriorModel.
/// @param cfg L-BFGS configuration options.
/// @param u_init Optional starting point `[dim]` (null uses `init_radius` / origin).
/// @param cancel_flag Optional cooperative cancellation flag.
/// @return @ref LbfgsResult containing optimum, diagnostics, and optional trajectory.
LbfgsResult run_lbfgs(const PosteriorModel &model, const LbfgsConfig &cfg,
                             const double *u_init = nullptr,
                             const std::atomic<bool> *cancel_flag = nullptr);

/// @brief Configuration for single- or multi-path Pathfinder variational inference.
struct PathfinderConfig {
  /// Number of independent optimization paths.
  int num_paths = 4;
  /// Total output draws emitted after multi-path pooling/resampling.
  int num_draws = 1000;
  /// Candidate draws generated per path for ELBO/PSIS evaluation.
  int num_psis_draws = 1000;
  /// Monte Carlo draws per iterate for quasi-Newton ELBO estimation.
  int num_elbo_draws = 25;
  /// Maximum L-BFGS iterations per path.
  int max_lbfgs_iters = 200;
  /// L-BFGS inverse-Hessian history length.
  int history_size = 5;
  /// Initial line-search step length.
  double init_alpha = 1e-3;
  /// Absolute objective tolerance.
  double tol_obj = 1e-12;
  /// Relative objective tolerance.
  double tol_rel_obj = 1e4;
  /// Absolute gradient norm tolerance.
  double tol_grad = 1e-8;
  /// Relative gradient norm tolerance.
  double tol_rel_grad = 1e3;
  /// Parameter step norm tolerance.
  double tol_param = 1e-8;
  /// Unconstrained initialization jitter radius.
  double init_radius = 2.0;
  /// Resample candidate draws using PSIS importance weights when `true`.
  bool psis_resample = true;
  /// Worker thread count across paths (`0` uses default).
  int n_threads = 0;
  /// Deterministic Philox4x32 master seed.
  uint64_t seed = 0u;
};

/// @brief Posterior draws, ELBOs, PSIS weights, and inverse-metric estimates from @ref run_pathfinder.
struct PathfinderResult {
  /// Output draws `[n_out_draws, D]` row-major.
  std::vector<double> draws;             // [n_out_draws, D] row-major
  /// Target `log p(u)` at draws `[n_out_draws]`.
  std::vector<double> lp;                // [n_out_draws]
  /// Variational approximation `log q(u)` at draws `[n_out_draws]`.
  std::vector<double> lp_approx;         // [n_out_draws]
  /// Winning-path or pooled ELBO estimate.
  double elbo = -std::numeric_limits<double>::infinity();
  /// Per-path peak ELBO estimates `[num_paths]`.
  std::vector<double> path_elbos;        // [num_paths]
  /// PSIS Pareto-k diagnostic across candidate draws.
  double pareto_k = std::numeric_limits<double>::quiet_NaN();
  /// PSIS importance weights `[n_candidate_draws]`.
  std::vector<double> psis_weights;      // [n_candidate_draws]
  /// Estimated diagonal inverse mass matrix `[D]` (for NUTS warm-start).
  std::vector<double> inv_metric_diag;   // [D]
  /// Estimated dense inverse mass matrix `[D, D]` when `D <= 512`.
  std::vector<double> inv_metric_dense;  // [D*D] when D <= 512
  /// Unconstrained parameter dimensionality `D`.
  int dim = 0;
  /// Number of emitted output draws.
  int n_out_draws = 0;
  /// Number of paths that completed cleanly.
  int num_paths_succeeded = 0;
  /// Total gradient evaluations across all paths.
  uint64_t n_grad_evals = 0u;
  /// Total primal log-prob evaluations across ELBO and PSIS scoring.
  uint64_t n_lp_evals = 0u;
};

/// @brief Run single- or multi-path Pathfinder variational approximation on @p model.
/// @param model Unconstrained @ref PosteriorModel.
/// @param cfg Pathfinder configuration options.
/// @param u_inits Optional per-path initial states `[u_inits_rows, dim]` row-major.
/// @param u_inits_rows Number of rows in @p u_inits.
/// @param cancel_flag Optional cooperative cancellation flag.
/// @return @ref PathfinderResult containing draws, ELBOs, PSIS weights, and inverse-metric estimates.
PathfinderResult run_pathfinder(
    const PosteriorModel &model, const PathfinderConfig &cfg,
    const double *u_inits = nullptr, int u_inits_rows = 0,
    const std::atomic<bool> *cancel_flag = nullptr);

/// @}

}  // namespace tvb::fit::bayes
