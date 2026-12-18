#pragma once
// -*- coding: utf-8 -*-
//
/// @file tvb_stan_nuts.hpp
/// @brief Pure C++17 Stan-derived adaptive multinomial NUTS Hamiltonian Monte Carlo
///        (Betancourt 2017; Hoffman & Gelman 2014) with UnitE/DiagE/DenseE metrics,
///        Nesterov dual-averaging stepsize adaptation, three-stage windowed metric
///        adaptation, Welford estimators, E-BFMI, and split-Rhat / rank-normalized ESS.
///
/// Adapted from `stan-dev/stan` and `stan-dev/math` (BSD-3-Clause); see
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

/// @brief Euclidean Hamiltonian mass-matrix parameterization for NUTS.
enum class MetricKind : int {
  UnitE = 0,   ///< Identity mass matrix.
  DiagE = 1,   ///< Diagonal adapted inverse mass matrix.
  DenseE = 2,  ///< Full dense adapted inverse mass matrix.
};

/// @brief Configuration for adaptive multinomial NUTS (@ref run_nuts).
struct NutsConfig {
  /// Number of independent Markov chains.
  int num_chains = 4;
  /// Number of adaptation/warmup iterations per chain.
  int num_warmup = 1000;
  /// Number of post-warmup sampling iterations per chain.
  int num_samples = 1000;
  /// Thinning interval for saved draws (`>= 1`).
  int thin = 1;
  /// Retain thinned warmup draws in output when `true`.
  bool save_warmup = false;
  /// Euclidean metric parameterization (`UnitE`, `DiagE`, or `DenseE`).
  MetricKind metric = MetricKind::DenseE;
  /// Enable stepsize and metric adaptation during warmup when `true`.
  bool adapt_engaged = true;
  /// Target Metropolis acceptance probability for dual averaging.
  double adapt_delta = 0.8;
  /// Dual-averaging regularization scale `gamma`.
  double adapt_gamma = 0.05;
  /// Dual-averaging step-size schedule exponent `kappa`.
  double adapt_kappa = 0.75;
  /// Dual-averaging iteration offset `t0`.
  double adapt_t0 = 10.0;
  /// Initial fast stepsize-adaptation buffer length.
  int init_buffer = 75;
  /// Terminal fast stepsize-adaptation buffer length.
  int term_buffer = 50;
  /// Initial slow metric-adaptation window length.
  int window = 25;
  /// Initial leapfrog stepsize (fixed stepsize when `adapt_engaged == false`).
  double stepsize = 1.0;
  /// Uniform jitter fraction applied to leapfrog stepsize `[0, 1]`.
  double stepsize_jitter = 0.0;
  /// Maximum binary tree depth (`2^max_treedepth` leapfrog steps max).
  int max_treedepth = 10;
  /// Hamiltonian energy error threshold marking a divergent transition.
  double max_deltaH = 1000.0;
  /// Initialization jitter radius in unconstrained space.
  double init_radius = 2.0;
  /// Maximum retry attempts per chain during unconstrained initialization.
  int init_max_tries = 100;
  /// Worker thread count across chains (`0` uses default).
  int n_threads = 0;
  /// Deterministic Philox4x32 master seed.
  uint64_t seed = 0u;
  /// Chain stream ID offset added to chain index.
  uint64_t id_offset = 1u;
  /// Diagonal jitter added during metric regularization.
  double diag_jitter = 1e-8;
};

/// @brief Multi-chain draws, adapted metrics, and convergence diagnostics from @ref run_nuts.
struct NutsResult {
  /// Unconstrained parameter dimensionality `D`.
  int dim = 0;
  /// Number of chains run.
  int num_chains = 0;
  /// Saved warmup draws per chain.
  int num_warmup_saved = 0;
  /// Saved post-warmup draws per chain.
  int num_samples = 0;
  /// Total saved draws per chain (`num_warmup_saved + num_samples`).
  int total_draws_per_chain = 0;
  /// Metric parameterization used.
  MetricKind metric = MetricKind::DenseE;

  /// Row-major draws `[num_chains, total_draws_per_chain, dim]`.
  std::vector<double> draws;
  /// Row-major log-posterior `[num_chains, total_draws_per_chain]`.
  std::vector<double> log_prob;
  /// Mean tree acceptance statistic `[num_chains, total_draws_per_chain]`.
  std::vector<double> accept_stat;
  /// Per-draw leapfrog stepsize `[num_chains, total_draws_per_chain]`.
  std::vector<double> stepsize_trace;
  /// Per-draw NUTS tree depth `[num_chains, total_draws_per_chain]`.
  std::vector<int32_t> treedepth;
  /// Per-draw leapfrog step count `[num_chains, total_draws_per_chain]`.
  std::vector<int32_t> n_leapfrog;
  /// Per-draw divergence flag `[num_chains, total_draws_per_chain]`.
  std::vector<uint8_t> divergent;
  /// Per-draw Hamiltonian energy `[num_chains, total_draws_per_chain]`.
  std::vector<double> energy;

  /// Per-chain final adapted stepsize `[num_chains]`.
  std::vector<double> adapted_stepsize;
  /// Final inverse mass matrix per chain (`UnitE`: empty, `DiagE`: `[C*D]`, `DenseE`: `[C*D*D]`).
  std::vector<double> inv_metric;

  /// Per-chain post-warmup diagnostics `[num_chains]`.
  std::vector<double> ebfmi;
  /// Post-warmup divergent transition counts per chain `[num_chains]`.
  std::vector<int64_t> n_divergent;
  /// Post-warmup max-treedepth hit counts per chain `[num_chains]`.
  std::vector<int64_t> n_max_treedepth;

  /// Multi-chain post-warmup split R-hat `[dim]`.
  std::vector<double> rhat;
  /// Multi-chain post-warmup bulk ESS `[dim]`.
  std::vector<double> ess_bulk;
  /// Multi-chain post-warmup tail ESS `[dim]`.
  std::vector<double> ess_tail;
};

/// @brief Run multi-chain adaptive multinomial NUTS sampling on @p model.
/// @param model Unconstrained @ref PosteriorModel.
/// @param cfg NUTS configuration options.
/// @param u_inits Optional initial states `[u_inits_rows, dim]` row-major.
/// @param u_inits_rows Number of rows in @p u_inits.
/// @param inv_metric_init Optional pre-adapted inverse mass matrix (`DiagE` or `DenseE`).
/// @param inv_metric_init_size Number of doubles in @p inv_metric_init.
/// @param cancel_flag Optional cooperative cancellation flag.
/// @return @ref NutsResult containing chains, adapted metrics, and R-hat/ESS diagnostics.
NutsResult run_nuts(
    const PosteriorModel &model, const NutsConfig &cfg = NutsConfig{},
    const double *u_inits = nullptr, int u_inits_rows = 0,
    const double *inv_metric_init = nullptr, size_t inv_metric_init_size = 0,
    const std::atomic<bool> *cancel_flag = nullptr);

/// @}

}  // namespace tvb::fit::bayes
