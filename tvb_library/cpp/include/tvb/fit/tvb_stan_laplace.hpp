#pragma once
// -*- coding: utf-8 -*-
//
/// @file tvb_stan_laplace.hpp
/// @brief Pure C++17 Stan-derived mode-centered Laplace posterior approximation
///        with central finite-difference Hessian, eigen-regularized Cholesky
///        covariance, evidence estimation, and Importance/PSIS diagnostics.
///
/// Adapted from `stan-dev/stan` & `stan-dev/math` (BSD-3-Clause); see
/// `third_party/stan/THIRD_PARTY_LICENSES.md`. Zero Python / nanobind / Eigen /
/// Boost / TBB dependencies; WASM32-safe.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "tvb_stan_model.hpp"
#include "tvb_stan_pathfinder.hpp"

namespace tvb::fit::bayes {

/// @addtogroup tvb_fit
/// @{

/// @brief Configuration for mode-centered Laplace approximation (@ref run_laplace).
struct LaplaceConfig {
  /// Number of Gaussian/PSIS posterior draws to emit.
  int num_draws = 1000;
  /// Evaluate exact target `log p(u)` at each draw when `true`.
  bool calculate_lp = true;
  /// Apply PSIS importance resampling when `true`.
  bool psis_resample = false;
  /// Run multi-start L-BFGS mode search before Hessian estimation when `true`.
  bool optimize = true;
  /// Number of L-BFGS optimization starts.
  int num_starts = 1;
  /// Maximum L-BFGS iterations per start.
  int max_lbfgs_iters = 500;
  /// L-BFGS limited-memory history size.
  int history_size = 5;
  /// Initial L-BFGS step size.
  double init_alpha = 1e-3;
  /// Absolute objective change tolerance.
  double tol_obj = 1e-12;
  /// Relative objective change tolerance.
  double tol_rel_obj = 1e4;
  /// Absolute gradient norm tolerance.
  double tol_grad = 1e-8;
  /// Relative gradient change tolerance.
  double tol_rel_grad = 1e3;
  /// Parameter step norm tolerance.
  double tol_param = 1e-8;
  /// Initialization jitter radius around `u_inits` / origin.
  double init_radius = 0.0;
  /// Central finite-difference step size for Hessian estimation.
  double hessian_eps = 1e-3;
  /// Scale `hessian_eps` automatically when `model.has_f32_primal()` is `true`.
  bool auto_scale_f32 = true;
  /// Minimum eigenvalue floor applied to `-H` for positive-definiteness.
  double eigen_floor = 1e-8;
  /// Record L-BFGS iterate trajectory when `true`.
  bool save_trajectory = false;
  /// Worker thread count (`0` uses default).
  int n_threads = 0;
  /// Deterministic Philox4x32 master seed.
  uint64_t seed = 0u;
};

/// @brief Mode, regularized Gaussian covariance, log-evidence, and posterior draws from @ref run_laplace.
struct LaplaceResult {
  /// Unconstrained parameter dimensionality `D`.
  int dim = 0;
  /// Unconstrained MAP mode `[D]`.
  std::vector<double> u_mode;               // [D]
  /// Log-posterior evaluated at `u_mode`.
  double lp_mode = 0.0;                     // log p(u_mode)
  /// Gradient of log-posterior at `u_mode` `[D]`.
  std::vector<double> grad_mode;            // [D], grad_u log p(u_mode)
  /// Row-major Hessian `[D, D]` of `log p(u)` at `u_mode`.
  std::vector<double> hessian_u;            // row-major [D, D], d^2/du^2 log p(u_mode)
  /// Descending eigenvalues of `-hessian_u` prior to clamping `[D]`.
  std::vector<double> hessian_eigenvalues;  // descending eigenvalues of (-hessian_u) before clamping [D]
  /// Positive-definite covariance approximation `(-hessian_u)^-1` `[D, D]`.
  std::vector<double> cov_u;                // row-major [D, D], PD approx (-hessian_u)^-1
  /// Lower-triangular Cholesky factor `L` with `cov_u = L L^T` `[D, D]`.
  std::vector<double> chol_cov_u;           // row-major [D, D], lower triangular L with cov_u = L L^T
  /// Diagonal inverse metric `max(1e-12, diag(cov_u))` `[D]`.
  std::vector<double> inv_metric_diag;      // max(1e-12, diag(cov_u)) [D]
  /// `log det(cov_u) = 2 * sum_i log L_{ii}`.
  double log_det_cov = 0.0;                 // log det(cov_u) = 2 * sum_i log L_{ii}
  /// Laplace log-marginal likelihood estimate.
  double log_evidence = 0.0;                // lp_mode + 0.5*D*log(2*pi) + 0.5*log_det_cov
  /// Importance-sampled log-evidence estimate (`NaN` if `calculate_lp == false`).
  double log_evidence_is = std::numeric_limits<double>::quiet_NaN();
  /// Variational ELBO estimate of the Gaussian approximation.
  double elbo = std::numeric_limits<double>::quiet_NaN();
  /// PSIS Pareto-k tail diagnostic (`NaN` if `calculate_lp == false`).
  double pareto_k = std::numeric_limits<double>::quiet_NaN();
  /// Whether PSIS importance resampling was performed.
  bool psis_resampled = false;
  /// Whether any eigenvalue of `-hessian_u` was clamped to `eigen_floor`.
  bool hessian_regularized = false;
  /// `true` iff L-BFGS met a convergence tolerance.
  bool converged = false;                   // true iff L-BFGS met a tolerance (not max_lbfgs_iters or optimize=false)
  /// L-BFGS iterations executed for the winning start.
  int lbfgs_iters = 0;
  /// L-BFGS termination status code.
  int lbfgs_term_code = 0;
  /// Number of optimization starts that produced a finite mode.
  int num_starts_succeeded = 0;
  /// Unconstrained Gaussian/PSIS draws `[M_out, D]` row-major.
  std::vector<double> draws;                // row-major [M_out, D]
  /// Exact target `log p(u)` at draws (`NaN` if `calculate_lp == false`).
  std::vector<double> lp;                   // [M_out] (NaN if calculate_lp=false)
  /// Gaussian approximation `log q(u)` at draws.
  std::vector<double> lp_approx;            // [M_out]
  /// PSIS importance weights `[M_out]`.
  std::vector<double> psis_weights;         // [M_out]
  /// Recorded L-BFGS parameter trajectory `[T, D]` when `save_trajectory == true`.
  std::vector<double> trajectory_u;         // row-major [T, D] when save_trajectory=true
  /// Recorded L-BFGS log-posterior trajectory `[T]`.
  std::vector<double> trajectory_lp;        // [T]
  /// Recorded L-BFGS gradient trajectory `[T, D]`.
  std::vector<double> trajectory_grad;      // row-major [T, D]
  /// Total gradient evaluations across optimization and Hessian estimation.
  uint64_t n_grad_evals = 0u;
  /// Total primal log-prob evaluations across sampling and line searches.
  uint64_t n_lp_evals = 0u;
};

/// @brief Run mode-centered Laplace approximation on @p model.
/// @param model Unconstrained @ref PosteriorModel.
/// @param cfg Laplace configuration options.
/// @param u_inits Optional initial starting points `[u_inits_rows, dim]` row-major.
/// @param u_inits_rows Number of rows in @p u_inits.
/// @param cancel_flag Optional atomic cooperative cancellation flag.
/// @return @ref LaplaceResult containing mode, covariance, evidence, and draws.
LaplaceResult run_laplace(
    const PosteriorModel &model, const LaplaceConfig &cfg,
    const double *u_inits = nullptr, int u_inits_rows = 0,
    const std::atomic<bool> *cancel_flag = nullptr);

/// @}

}  // namespace tvb::fit::bayes
