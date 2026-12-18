#pragma once
// -*- coding: utf-8 -*-
//
/// @file tvb_fit_posterior.hpp
/// @brief Pure C++17 adapter exposing a TVB `FitProblem` specification
///        (bijectors, stick-breaking simplex lowering, priors, multi-seed
///        adjoint targets) as a thread-safe, GIL-free Stan @ref tvb::fit::bayes::PosteriorModel.
///
/// Zero Python / nanobind dependencies; WASM32-safe.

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
#include <variant>
#include <vector>


#include "tvb_adjoint.hpp"
#include "tvb_fit_targets.hpp"
#include "tvb_optim.hpp"
#include "tvb_priors.hpp"
#include "tvb_stan_model.hpp"

namespace tvb::fit::bayes {

/// @addtogroup tvb_fit
/// @{

/// @brief Target component kind mapped by a @ref tvb::fit::bayes::CppFitSlotSpec parameter block.
enum class CppFitSlotKind : int {
  SubnetParam = 0,               ///< Subnetwork model parameter (global, node, or regional).
  Codim3Arc = 1,                 ///< 6-parameter codimension-3 model arc.
  CouplingParam = 2,             ///< Projection coupling parameter.
  ProjScale = 3,                 ///< Scalar projection gain multiplier.
  ProjCv = 4,                    ///< Projection conduction velocity (m/s).
  ProjLengths = 5,               ///< Edge-wise tract lengths matrix.
  NeuralOdeWeights = 6,          ///< Neural ODE weight vector.
  StimScale = 7,                 ///< Stimulus amplitude scale.
  ProjWeightsDirect = 8,         ///< Direct structural connectivity matrix override.
  ProjWeightsAdditive = 9,       ///< Additive offset to base structural connectivity.
  ProjWeightsMultiplicative = 10,///< Positive multiplicative scale on non-zero structural edges.
  InitialState = 11,             ///< Subnet initial state vector.
  MonGain = 12,                  ///< Monitor observation gain matrix.
  MonHrf = 13,                   ///< BOLD HRF convolution kernel.
  MonBwVec = 14,                 ///< Full 10-parameter Balloon-Windkessel vector.
  MonBwField = 15,               ///< Single Balloon-Windkessel parameter field.
  HorseshoeAux = 16,             ///< Auxiliary hyperparameter slice for joint regularized horseshoe.
};

/// @brief Mapping from unconstrained coordinates `u` to a network/monitor parameter slot.
struct CppFitSlotSpec {
  /// Target component category.
  CppFitSlotKind kind = CppFitSlotKind::SubnetParam;
  /// Target subnet, projection, or monitor index.
  int index = 0;
  /// Sub-index (parameter, coupling-param, stimulus, or BW field index).
  int sub_idx = 0;
  /// Node index (`-1` global, `-2` regional vector, `>= 0` single node).
  int node_idx = -1;
  /// Optional multi-projection indices for shared `ProjCv` slots.
  std::vector<int> proj_indices;
  /// Logical tensor shape of the slot slice.
  std::vector<int> shape;
  /// Inclusive start index in the constrained `theta` vector.
  int z_start = 0;
  /// Exclusive stop index in the constrained `theta` vector.
  int z_stop = 0;
  /// Whether this slot uses Stan stick-breaking simplex parameterization (`K -> K - 1`).
  bool is_simplex = false;
  /// Per-element bijector transforms (length `z_stop - z_start`, unused for simplex).
  std::vector<tvb::fit::optim::BijectorSpec> bijectors;
  /// Optional per-element freeze flags (`1` = fixed to @ref frozen_theta).
  std::vector<uint8_t> frozen_mask;
  /// Fixed physical values for frozen elements.
  std::vector<double> frozen_theta;
  /// Base values used by additive/multiplicative projection weight slots.
  std::vector<double> base_values;
};

/// @brief Prior penalty family supported by @ref tvb::fit::bayes::CppFitPriorSpec.
enum class CppFitPriorKind : int {
  Gaussian = 0,             ///< Independent Gaussian prior.
  Laplace = 1,              ///< Smoothed Laplace prior.
  GraphLaplacianDense = 2,  ///< Quadratic graph-Laplacian prior (dense matrix).
  GraphLaplacianCsr = 3,    ///< Quadratic graph-Laplacian prior (CSR sparse matrix).
  HorseshoeCollapsed = 4,   ///< Collapsed regularized horseshoe penalty.
  HorseshoeJoint = 5,       ///< Joint log-space regularized horseshoe with auxiliary scales.
  InferenceMarginal = 6,    ///< Exact 1D `tvb::infer::PriorSpec1D` marginal prior.
};

/// @brief Prior term specification evaluated in constrained `theta` (or auxiliary) space.
struct CppFitPriorSpec {
  /// Prior penalty family.
  CppFitPriorKind kind = CppFitPriorKind::Gaussian;
  /// Start index in `theta`.
  int theta_start = 0;
  /// Number of constrained elements covered by this prior.
  int theta_len = 0;
  /// Start index of auxiliary slice for `HorseshoeJoint`.
  int aux_theta_start = -1;
  /// Length of auxiliary slice for `HorseshoeJoint` (`theta_len + 2`).
  int aux_theta_len = 0;
  /// Non-negative prior multiplier.
  double weight = 1.0;
  /// Primary coefficient vector (mean/loc/dense Laplacian).
  std::vector<double> vec_a;
  /// Secondary coefficient vector (std/scale/CSR values).
  std::vector<double> vec_b;
  /// CSR row pointer array for `GraphLaplacianCsr`.
  std::vector<int32_t> csr_indptr;
  /// CSR column index array for `GraphLaplacianCsr`.
  std::vector<int32_t> csr_indices;
  /// First scalar hyperparameter (`eps`, `alpha`, `tau`, or `scale_0`).
  double scalar_a = 0.0;
  /// Second scalar hyperparameter (`c_slab` or `slab_df`).
  double scalar_b = 0.0;
  /// Third scalar hyperparameter (`alpha` or `slab_scale`).
  double scalar_c = 0.0;
  /// Fourth scalar hyperparameter (`eps_scale` for `HorseshoeJoint`).
  double scalar_d = 0.0;
  /// 1D inference prior specification for `InferenceMarginal`.
  tvb::infer::PriorSpec1D infer_spec{};
};

/// @brief Configuration for constructing a @ref CppFitPosterior instance.
struct CppFitPosteriorConfig {
  /// Base adjoint configuration shared across seed tasks.
  tvb::ir::AdjointConfig base_config;
  /// Compiled networks per seed (`size == seed_plans.size()`).
  std::vector<std::shared_ptr<const tvb::ir::CompiledNetwork>> seed_nets;
  /// Monitor plans per seed (`size == seed_nets.size()`).
  std::vector<std::shared_ptr<const tvb::ir::MonitorPlan>> seed_plans;
  /// Default Balloon-Windkessel parameters per monitor index.
  std::vector<std::pair<int, std::array<double, 10>>> bw_defaults;
  /// Default 6D codim-3 arcs per subnet index.
  std::vector<std::pair<int, std::array<double, 6>>> codim3_base_arcs;
  /// Differentiable fitting targets evaluated on each seed trajectory.
  std::vector<tvb::fit::optim::FitTargetVariant> targets;
  /// Parameter slot mappings covering `[0, theta_dim)`.
  std::vector<CppFitSlotSpec> slots;
  /// Prior penalty terms evaluated in constrained `theta` space.
  std::vector<CppFitPriorSpec> priors;
  /// Full constrained physical parameter dimensionality.
  int theta_dim = 0;
  /// Data-loss scaling multiplier.
  double loss_scale = 1.0;
  /// Include bijector `log |det J|` term in log-posterior when `true`.
  bool include_bijector_log_jac = true;
  /// Total memory budget in bytes for pooled seed adjoint runners.
  size_t pool_memory_budget_bytes = 1024ull * 1024ull * 1024ull;
  /// Nominal number of concurrent outer chain/path workers.
  int outer_parallel_workers = 1;
};

/// @brief Thread-safe, GIL-free Stan @ref PosteriorModel backed by multi-seed @ref tvb::ir::AdjointRunner pools.
class CppFitPosterior : public PosteriorModel {
 public:
  /// @brief Construct posterior model from @p cfg (validating slots, priors, and targets).
  explicit CppFitPosterior(CppFitPosteriorConfig cfg);

  /// @brief Lightweight execution view binding outer parallelism and cancellation to this posterior.
  class ExecutionView final : public PosteriorModel {
   public:
    /// @brief Bind execution view to @p post with @p outer_workers and optional @p cancel_flag.
    ExecutionView(const CppFitPosterior &post, int outer_workers,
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

  /// @brief Create an @ref ExecutionView with explicit outer worker count and cancellation flag.
  ExecutionView make_execution_view(
      int outer_workers, const std::atomic<bool> *cancel_flag) const;

  /// @brief Return maximum outer worker count permitted by `pool_memory_budget_bytes`.
  size_t max_budget_outer_workers() const noexcept;

  /// @brief Active unconstrained parameter dimensionality `D`.
  int dim() const override { return active_dim_; }
  bool has_f32_primal() const noexcept override { return true; }
  /// @brief Full constrained physical parameter dimensionality.
  int theta_dim() const noexcept { return cfg_.theta_dim; }
  /// @brief Data-loss scaling multiplier.
  double loss_scale() const noexcept { return cfg_.loss_scale; }

  /// @brief Total workspace buffer reallocations across all pooled adjoint runners.
  uint64_t total_workspace_reallocs() const;

  /// @brief Transform unconstrained @p u to constrained physical @p theta_out.
  void u_to_theta(const double *u, double *theta_out) const;

  /// @brief Inverse-transform constrained @p theta to unconstrained @p u_out.
  void theta_to_u(const double *theta, double *u_out) const;

  /// @brief Batch-transform `[n_rows, dim()]` unconstrained draws to physical parameters.
  std::vector<double> u_batch_to_theta(const double *u_batch,
                                       size_t n_rows) const;

  /// @brief Evaluate `log p(u)` across prior and multi-seed adjoint targets.
  bool eval_log_prob(const double *u, double &lp_out) const override;

  /// @brief Evaluate `log p(u)` and exact gradient `grad_u log p(u)`.
  bool eval_log_prob_and_grad(const double *u, double &lp_out,
                              double *grad_out) const override;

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

  static bool any_nonzero(const std::vector<uint8_t> &v);

  bool u_to_theta_impl(const double *u, double *theta_out,
                       std::vector<double> *dth_du_scalar_out,
                       std::vector<double> *grad_logjac_scalar_out,
                       std::vector<double> *grad_logjac_simplex_u_out,
                       std::vector<double> *z_stick_buf_out,
                       double *log_jac_out) const;

  bool build_seed_config(
      const double *theta, bool compute_grad,
      tvb::ir::AdjointConfig &cfg_out,
      std::vector<std::vector<double>> &eff_weights_out,
      std::vector<std::vector<uint8_t>> &mult_masks_out) const;

  void accumulate_adjoint_theta_grad(
      const tvb::ir::AdjointResult &adj,
      const std::vector<std::vector<double>> &eff_weights,
      const std::vector<std::vector<uint8_t>> &mult_masks,
      double scale, double *grad_theta) const;

  bool eval_priors(const double *theta, double &prior_loss_out,
                   double *grad_theta_out) const;

  bool eval_with_context(const double *u, double &lp_out, double *grad_out,
                         int outer_workers,
                         const std::atomic<bool> *cflag) const;

  friend class CppShootingPosterior;

  CppFitPosteriorConfig cfg_;
  int active_dim_ = 0;
  bool has_codim3_slots_ = false;
  bool has_delay_changing_slots_ = false;
  size_t max_base_seed_bytes_ = 0u;
  mutable std::mutex pool_mu_;
  mutable std::vector<std::unique_ptr<tvb::fit::optim::FusedAdjointRunnerPool>>
      pool_slots_;
  mutable std::vector<size_t> free_pool_indices_;
  std::vector<int> scalar_u_idx_;
  std::vector<int> scalar_th_idx_;
  std::vector<tvb::fit::optim::BijectorSpec> scalar_specs_;
  std::vector<SimplexBlock> simplex_blocks_;
  std::vector<FrozenEntry> frozen_entries_;
};

/// @}

}  // namespace tvb::fit::bayes
