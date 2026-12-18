#pragma once
/// @file tvb_optim.hpp
/// @brief Pure C++17 parameter bijectors, native priors, regularized horseshoe
///        penalties, bounded worker batch pool (`run_adjoint_batch`), and
///        zero-alloc GIL-free @ref tvb::fit::optim::CppAdamW optimizer.
///
/// Zero Python / nanobind dependencies. Do not include from multi-ISA kernel TUs.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <variant>
#include <vector>

#include "../core/errors.hpp"
#include "../core/thread_pool.hpp"
#include "tvb_adjoint.hpp"
#include "tvb_fit_targets.hpp"

namespace tvb::fit::optim {

/// @addtogroup tvb_fit
/// @{

// ---------------------------------------------------------------------------
// 1. Parameter Bijectors (Double Precision)
// ---------------------------------------------------------------------------

/// @brief Scalar parameter bijector transform family mapping `R <-> constrained domain`.
enum class BijectorKind : int {
  Identity = 0,       ///< Unconstrained identity map `theta = z`.
  Log = 1,            ///< Exponential transform `theta = exp(z) > 0`.
  Softplus = 2,       ///< Shifted softplus `theta = lo + softplus(z) > lo`.
  SigmoidBox = 3,     ///< Bounded interval map `theta = lo + (hi - lo) * sigmoid(z)`.
  SoftplusSigma = 4,  ///< Scaled softplus `theta = lo + scale * softplus(z / scale)`.
};

/// @brief Scalar bijector specification (`kind`, bounds `[lo, hi]`, and `scale`).
struct BijectorSpec {
  /// Transform family.
  BijectorKind kind = BijectorKind::Identity;
  /// Lower domain bound (used by `Softplus`, `SigmoidBox`, `SoftplusSigma`).
  double lo = 0.0;
  /// Upper domain bound (used by `SigmoidBox`).
  double hi = 1.0;
  /// Positive curvature scale (used by `SoftplusSigma`).
  double scale = 1.0;
};

/// @brief Overflow-safe logistic sigmoid `1 / (1 + exp(-z))`.
/// @param z Unconstrained real scalar.
/// @return Sigmoid value in `[0, 1]`.
double sigmoid_stable(double z);

/// @brief Overflow-safe softplus `log(1 + exp(z))`.
/// @param z Unconstrained real scalar.
/// @return Positive softplus value.
double softplus_stable(double z);

/// @brief Numerically stable inverse softplus `log(exp(y) - 1)`.
/// @param y Positive constrained value (`> 0`).
/// @return Unconstrained inverse value.
double inv_softplus_stable(double y);

/// @brief Apply forward bijector transforms element-wise from @p z to @p theta_out (and optional @p dtheta_dz_out).
/// @param z Unconstrained input vector `[n]`.
/// @param specs Per-element bijector specifications `[n]`.
/// @param n Vector length.
/// @param theta_out Output constrained parameters `[n]`.
/// @param dtheta_dz_out Optional output elementwise derivatives `dtheta/dz` `[n]` (or `nullptr`).
void bijector_forward_vec(const double *z, const BijectorSpec *specs,
                                 size_t n, double *theta_out,
                                 double *dtheta_dz_out);

/// @brief Apply inverse bijector transforms element-wise from @p theta to @p z_out.
/// @param theta Constrained input vector `[n]`.
/// @param specs Per-element bijector specifications `[n]`.
/// @param n Vector length.
/// @param z_out Output unconstrained parameters `[n]`.
void bijector_inverse_vec(const double *theta, const BijectorSpec *specs,
                                 size_t n, double *z_out);

/// @brief Compute `sum_i log |dtheta_i / dz_i|` and optional gradient `d(ladj)/dz_i`.
/// @param z Unconstrained input vector `[n]`.
/// @param specs Per-element bijector specifications `[n]`.
/// @param n Vector length.
/// @param grad_z_out Optional output gradient `[n]` (or `nullptr`).
/// @return Total log-absolute-determinant Jacobian.
double bijector_log_abs_det_jac_and_grad(const double *z,
                                                 const BijectorSpec *specs,
                                                 size_t n,
                                                 double *grad_z_out);

/// @brief Stick-breaking simplex forward map `u in R^{K-1} -> theta in Delta^{K-1}` (`K >= 2`).
/// @param u Unconstrained coordinates `[K - 1]`.
/// @param K Simplex dimension (`>= 2`).
/// @param theta_out Output simplex probabilities `[K]` summing to `1`.
/// @param z_stick_out Optional intermediate stick-breaking fractions `[K]` (or `nullptr`).
void stick_breaking_simplex_forward(const double *u, size_t K,
                                           double *theta_out,
                                           double *z_stick_out = nullptr);

/// @brief Stick-breaking simplex inverse map `theta in Delta^{K-1} -> u in R^{K-1}`.
/// @param theta Input simplex probabilities `[K]`.
/// @param K Simplex dimension (`>= 2`).
/// @param u_out Output unconstrained coordinates `[K - 1]`.
/// @param eps Boundary clamping floor against `0`/`1` division.
void stick_breaking_simplex_inverse(const double *theta, size_t K,
                                           double *u_out,
                                           double eps = 1e-12);

/// @brief Reverse-mode vector-Jacobian product through stick-breaking simplex transform.
/// @param theta Simplex probabilities `[K]`.
/// @param z_stick Intermediate stick-breaking fractions `[K]` from forward pass.
/// @param grad_theta Upstream cotangent wrt @p theta `[K]`.
/// @param K Simplex dimension (`>= 2`).
/// @param grad_u_out Output gradient wrt unconstrained `u` `[K - 1]`.
void stick_breaking_simplex_vjp(const double *theta,
                                       const double *z_stick,
                                       const double *grad_theta, size_t K,
                                       double *grad_u_out);

/// @brief Compute stick-breaking simplex log-abs-det-Jacobian and optional gradient wrt @p u.
/// @param u Unconstrained coordinates `[K - 1]`.
/// @param K Simplex dimension (`>= 2`).
/// @param grad_u_out Optional output gradient `[K - 1]` (or `nullptr`).
/// @return Log-absolute-determinant Jacobian.
double stick_breaking_simplex_log_abs_det_jac_and_grad(
    const double *u, size_t K, double *grad_u_out);

/// @brief Negative log-prior value and gradient returned by native prior evaluators.
struct PriorGradResult {
  /// Scalar negative log-prior value.
  double nll = 0.0;
  /// Gradient vector wrt input parameters.
  std::vector<double> grad;
};

/// @brief Evaluate independent Gaussian prior NLL and gradient.
/// @param x Parameter vector `[n]`.
/// @param mu Mean vector `[n]`.
/// @param sigma Positive standard deviation vector `[n]`.
/// @param n Parameter dimensionality.
/// @return @ref PriorGradResult containing NLL and gradient `[n]`.
PriorGradResult gaussian_prior_nll_grad(const double *x,
                                               const double *mu,
                                               const double *sigma,
                                               size_t n);

/// @brief Evaluate smoothed Laplace prior NLL and gradient (`sqrt((x - mu)^2 + eps^2)`).
/// @param x Parameter vector `[n]`.
/// @param mu Location vector `[n]`.
/// @param scale Positive scale vector `[n]`.
/// @param n Parameter dimensionality.
/// @param eps Smoothing floor (`> 0`).
/// @return @ref PriorGradResult containing NLL and gradient `[n]`.
PriorGradResult laplace_prior_nll_grad(const double *x,
                                              const double *mu,
                                              const double *scale, size_t n,
                                              double eps = 1e-6);

/// @brief Evaluate quadratic graph-Laplacian smoothness prior `0.5 * alpha * x^T L x`.
/// @param x Parameter vector `[n]`.
/// @param L_row_major Symmetric graph Laplacian matrix `[n, n]` row-major.
/// @param n Matrix dimension.
/// @param alpha Non-negative smoothness multiplier.
/// @return @ref PriorGradResult containing NLL and gradient `[n]`.
PriorGradResult graph_laplacian_prior_nll_grad(
    const double *x, const double *L_row_major, size_t n, double alpha);

/// @brief Collapsed regularized horseshoe penalty NLL and gradient.
/// @param x Parameter vector `[n]`.
/// @param n Parameter dimensionality.
/// @param tau Global shrinkage scale (`> 0`).
/// @param c_slab Regularization slab scale (`> 0`).
/// @param alpha Overall penalty multiplier (`>= 0`).
/// @return @ref PriorGradResult containing NLL and gradient `[n]`.
PriorGradResult regularized_horseshoe_collapsed_nll_grad(
    const double *x, size_t n, double tau, double c_slab, double alpha = 1.0);

/// @brief Log-space regularized horseshoe joint NLL and gradients over `(delta_w, log_lambda, log_tau, log_c)`.
struct HorseshoeJointResult {
  /// Joint negative log-prior value.
  double nll = 0.0;
  /// Gradient wrt `delta_w` `[n]`.
  std::vector<double> grad_delta_w;
  /// Gradient wrt `log_lambda` `[n]`.
  std::vector<double> grad_log_lambda;
  /// Gradient wrt `log_tau`.
  double grad_log_tau = 0.0;
  /// Gradient wrt `log_c`.
  double grad_log_c = 0.0;
};

/// @brief Evaluate log-space, underflow-proof regularized horseshoe joint NLL and gradients.
/// @param delta_w Weight deviations `[n]`.
/// @param log_lambda Local log-scales `[n]`.
/// @param n Parameter dimensionality.
/// @param log_tau Global log-shrinkage scale.
/// @param log_c Slab log-scale.
/// @param scale_0 Global Half-Cauchy scale (`tau_0`).
/// @param slab_df Slab Student-t degrees of freedom.
/// @param slab_scale Slab Student-t scale.
/// @param eps_scale Numerical variance floor.
/// @return @ref HorseshoeJointResult containing NLL and all partial derivatives.
HorseshoeJointResult regularized_horseshoe_joint_nll_grad(
    const double *delta_w, const double *log_lambda, size_t n, double log_tau,
    double log_c, double scale_0 = 0.1, double slab_df = 4.0,
    double slab_scale = 2.0, double eps_scale = 1e-4);

/// @brief Single task specification for @ref run_adjoint_batch.
struct AdjointBatchTask {
  /// Adjoint simulation and gradient configuration.
  tvb::ir::AdjointConfig config;
  /// Per-subnet terminal state cotangents.
  std::vector<std::vector<float>> final_state_cotangents;
  /// Per-monitor output cotangents.
  std::vector<std::vector<float>> monitor_cotangents;
};

/// @brief Memory-budget and concurrency limits for @ref run_adjoint_batch.
struct AdjointBatchConfig {
  /// Soft total memory budget across worker runners (default 1 GiB).
  size_t pool_memory_budget_bytes = 1024ull * 1024ull * 1024ull;  // 1 GiB
  /// Maximum concurrent workers (`0` selects `hardware_concurrency` capped by memory).
  int max_workers = 0;  // 0 = auto hardware_concurrency capped by memory
};

/// @brief Execute a batch of adjoint sensitivity tasks bounded by @p batch_cfg memory budget.
/// @param net Shared compiled brain network.
/// @param plan Optional shared monitor plan.
/// @param tasks Batch of adjoint sensitivity tasks.
/// @param batch_cfg Memory budget and worker concurrency configuration.
/// @param cancel_flag Optional cooperative cancellation flag.
/// @return Vector of @ref tvb::ir::AdjointResult aligned with @p tasks.
std::vector<tvb::ir::AdjointResult> run_adjoint_batch(
    std::shared_ptr<const tvb::ir::CompiledNetwork> net,
    std::shared_ptr<const tvb::ir::MonitorPlan> plan,
    const std::vector<AdjointBatchTask> &tasks,
    const AdjointBatchConfig &batch_cfg = AdjointBatchConfig{},
    const std::atomic<bool> *cancel_flag = nullptr);

/// @brief Zero-allocation GIL-free AdamW optimizer with cosine/warmup LR and per-parameter freezing.
class CppAdamW {
 public:
  /// @brief Construct AdamW state initialized at @p initial_z.
  /// @param initial_z Initial parameter vector.
  /// @param lr Base learning rate (`>= 0`).
  /// @param beta1 Exponential decay rate for first moment (`[0, 1)`).
  /// @param beta2 Exponential decay rate for second moment (`[0, 1)`).
  /// @param eps Numerical denominator stabilizer (`> 0`).
  /// @param weight_decay Decoupled weight decay coefficient (`>= 0`).
  /// @param max_grad_norm Global L2 gradient clipping norm (`0` disables clipping).
  /// @param warmup_steps Linear LR warmup steps.
  /// @param total_steps Total steps for cosine decay (`<= warmup_steps` disables decay).
  CppAdamW(std::vector<double> initial_z, double lr = 1e-2, double beta1 = 0.9,
           double beta2 = 0.999, double eps = 1e-8, double weight_decay = 0.0,
           double max_grad_norm = 0.0, uint64_t warmup_steps = 0u,
           uint64_t total_steps = 0u);

  /// @brief Parameter vector dimensionality.
  size_t dim() const { return z_.size(); }
  /// @brief Completed optimizer step count.
  uint64_t step_count() const { return step_idx_; }
  /// @brief Scheduled learning rate at the current step.
  double current_lr() const { return compute_lr(step_idx_); }
  /// @brief Current parameter vector.
  const std::vector<double> &params() const { return z_; }
  /// @brief Per-parameter freeze flags (`1` = frozen).
  const std::vector<uint8_t> &frozen_mask() const { return frozen_; }

  /// @brief Overwrite current parameter values without resetting Adam moments.
  /// @param z Replacement parameter vector matching @ref dim().
  void set_params(const std::vector<double> &z);

  /// @brief Freeze updates for @p indices.
  /// @param indices Zero-based parameter indices to freeze.
  void freeze(const std::vector<size_t> &indices);

  /// @brief Unfreeze updates for @p indices.
  /// @param indices Zero-based parameter indices to unfreeze.
  void unfreeze(const std::vector<size_t> &indices);

  /// @brief Perform one in-place step from raw @p grad buffer (zero heap allocation).
  /// @param grad Input gradient buffer `[dim()]`.
  /// @param len Length of @p grad (must equal `dim()`).
  /// @return Pair `{pre_clip_grad_norm, effective_lr}`.
  std::pair<double, double> step_raw(const double *grad, size_t len);

 private:
  double compute_lr(uint64_t t) const;

  std::vector<double> z_;
  std::vector<double> m_;
  std::vector<double> v_;
  std::vector<uint64_t> param_steps_;
  std::vector<uint8_t> frozen_;
  double lr_;
  double beta1_;
  double beta2_;
  double eps_;
  double weight_decay_;
  double max_grad_norm_;
  uint64_t warmup_steps_;
  uint64_t total_steps_;
  uint64_t step_idx_ = 0u;
};

// ---------------------------------------------------------------------------
// 5. Fused Multi-Seed Adjoint Target Evaluation & Sweep Scoring
// ---------------------------------------------------------------------------

/// @brief Polymorphic fitting target variant (trajectory or differentiable feature target).
using FitTargetVariant =
    std::variant<tvb::fit::feat::TrajectoryTargetSpec,
                 tvb::fit::feat::FeatureTargetSpec>;

/// @brief Per-seed adjoint task for @ref run_fused_adjoint_targets and @ref FusedAdjointRunnerPool.
struct FusedAdjointSeedTask {
  /// Optional per-seed compiled network override.
  std::shared_ptr<const tvb::ir::CompiledNetwork> net;   // optional per-seed override
  /// Optional per-seed monitor plan override.
  std::shared_ptr<const tvb::ir::MonitorPlan> plan;      // optional per-seed override
  /// Per-seed adjoint simulation and override configuration.
  tvb::ir::AdjointConfig config;
  /// Optional per-subnet terminal state cotangents.
  std::vector<std::vector<float>> final_state_cotangents;
};

/// @brief Mean data loss, per-target losses, and per-seed adjoint results from fused evaluation.
struct FusedAdjointEvalResult {
  /// Mean total data loss across all seeds.
  double data_loss = 0.0;
  /// Per-target loss averaged across seeds `[targets.size()]`.
  std::vector<double> target_losses;    // mean across seeds, length targets.size()
  /// Per-seed summed data losses `[tasks.size()]`.
  std::vector<double> per_seed_losses;  // length tasks.size()
  /// Full adjoint results (including gradients when `compute_grad == true`) `[tasks.size()]`.
  std::vector<tvb::ir::AdjointResult> seed_results;
};

/// @brief Ranked target-loss scores across all parameter points in a sweep.
struct SweepTargetScoreResult {
  /// Number of parameter points in the sweep.
  int n_sweep = 0;
  /// Number of fitting targets evaluated per sweep point.
  int n_targets = 0;
  /// Total summed data loss per sweep point `[n_sweep]`.
  std::vector<double> data_losses;     // length n_sweep
  /// Per-target losses `[n_sweep, n_targets]` row-major.
  std::vector<double> target_losses;   // row-major (n_sweep, n_targets)
  /// Sweep indices sorted ascending by @ref data_losses (non-finite last).
  std::vector<size_t> ranking;         // length n_sweep (ascending, non-finite last)
  /// Sweep index achieving minimum loss (`ranking[0]`).
  size_t best_index = 0u;
  /// Minimum loss value (`data_losses[best_index]`).
  double best_loss = 0.0;
};

namespace optim_detail {

inline int target_monitor_idx(const FitTargetVariant &tgt) {
  return std::visit([](const auto &t) { return t.monitor_idx; }, tgt);
}

inline void validate_fit_target_spec(const FitTargetVariant &tgt,
                                     size_t n_monitors) {
  std::visit(
      [&](const auto &t) {
        if (t.monitor_idx < 0 ||
            static_cast<size_t>(t.monitor_idx) >= n_monitors) {
          throw std::invalid_argument(
              "FitTargetVariant: monitor_idx out of range");
        }
        if (!std::isfinite(t.weight)) {
          throw std::invalid_argument("FitTargetVariant: weight must be finite");
        }
        using SpecT = std::decay_t<decltype(t)>;
        if constexpr (std::is_same_v<SpecT, tvb::fit::feat::TrajectoryTargetSpec>) {
          (void)tvb::fit::feat::detail::resolve_explicit_shape(
              t.target_data, t.target_shape, "TrajectoryTarget.target_data");
          tvb::fit::feat::detail::check_all_finite(
              t.target_data,
              "TrajectoryTarget.target_data contains non-finite values");
        } else {
          tvb::fit::feat::detail::reject_if_non_differentiable_feature(t.feature);
          if (t.loss == tvb::fit::feat::LossKind::EnvelopePhase) {
            throw std::invalid_argument(
                "Unsupported FeatureTarget loss 'envelope_phase'");
          }
          if (t.feature == "fcd" || t.feature == "fcd_wasserstein") {
            if (t.loss != tvb::fit::feat::LossKind::Mse) {
              throw std::invalid_argument(
                  "FeatureTarget('" + t.feature +
                  "') uses built-in 1D Wasserstein loss and only supports default loss='mse' (configure fcd_p_order=1 or 2)");
            }
            if (!t.options.loss_weights.empty() ||
                !t.options.loss_weights_shape.empty()) {
              throw std::invalid_argument(
                  "FeatureTarget('" + t.feature +
                  "') does not support loss_weights");
            }
          }
          (void)tvb::fit::feat::detail::resolve_explicit_shape(
              t.target_value, t.target_shape, "FeatureTarget.target_value");
          tvb::fit::feat::detail::check_all_finite(
              t.target_value,
              "FeatureTarget.target_value contains non-finite values");
        }
      },
      tgt);
}

inline double eval_fit_target(const FitTargetVariant &tgt, const double *times,
                              size_t n_times, const float *data,
                              const std::vector<size_t> &data_shape,
                              float *cot_out) {
  return std::visit(
      [&](const auto &t) -> double {
        using SpecT = std::decay_t<decltype(t)>;
        if constexpr (std::is_same_v<SpecT, tvb::fit::feat::TrajectoryTargetSpec>) {
          return tvb::fit::feat::eval_trajectory_target(t, data, data_shape,
                                                        cot_out);
        } else {
          return tvb::fit::feat::eval_feature_target(t, times, n_times, data,
                                                     data_shape, cot_out);
        }
      },
      tgt);
}

}  // namespace optim_detail

/// @brief Evaluate multi-seed adjoint data loss and parameter/state gradients against @p targets.
/// @param net Shared base compiled network (used when task omits `net`).
/// @param plan Shared base monitor plan (used when task omits `plan`).
/// @param tasks Seed task list.
/// @param targets Fitting targets evaluated on every seed.
/// @param compute_grad Run reverse-mode adjoint pass when `true`.
/// @param batch_cfg Memory budget and worker concurrency configuration.
/// @param cancel_flag Optional cooperative cancellation flag.
/// @return Aggregated @ref FusedAdjointEvalResult.
FusedAdjointEvalResult run_fused_adjoint_targets(
    std::shared_ptr<const tvb::ir::CompiledNetwork> net,
    std::shared_ptr<const tvb::ir::MonitorPlan> plan,
    const std::vector<FusedAdjointSeedTask> &tasks,
    const std::vector<FitTargetVariant> &targets, bool compute_grad = true,
    const AdjointBatchConfig &batch_cfg = AdjointBatchConfig{},
    const std::atomic<bool> *cancel_flag = nullptr);

/// @brief Score @p targets across all candidate trajectories in @p sweep_result and rank ascending.
/// @param sweep_result Output from `tvb::ir::SweepRunner`.
/// @param targets Fitting targets to evaluate per sweep point.
/// @param plan Optional monitor plan used to reconstruct timestamps when omitted from sweep output.
/// @param burn_in_steps Burn-in step count when @p plan is provided.
/// @param n_steps Total step count when @p plan is provided.
/// @param max_workers Maximum worker threads (`0` uses hardware concurrency).
/// @return @ref SweepTargetScoreResult with per-point losses and sorted ranking.
SweepTargetScoreResult score_targets_on_sweep(
    const tvb::ir::SweepResult &sweep_result,
    const std::vector<FitTargetVariant> &targets,
    const tvb::ir::MonitorPlan *plan = nullptr, int burn_in_steps = 0,
    int n_steps = 0, int max_workers = 0);

namespace optim_detail {

void run_single_task_with_runner(
    std::unique_ptr<tvb::ir::AdjointRunner> &runner_slot,
    const std::shared_ptr<const tvb::ir::CompiledNetwork> &net,
    const std::shared_ptr<const tvb::ir::MonitorPlan> &plan,
    const FusedAdjointSeedTask &task,
    const std::vector<FitTargetVariant> &targets,
    bool compute_grad,
    const std::atomic<bool> *cancel_flag,
    double &seed_loss_out,
    std::vector<double> &tgt_losses_out,
    tvb::ir::AdjointResult &adj_res_out);

}  // namespace optim_detail

/// @brief Persistent thread + @ref tvb::ir::AdjointRunner workspace pool for multi-seed or
///        multi-window evaluations (eliminates per-step heap and thread allocation).
class FusedAdjointRunnerPool {
 public:
  /// @brief Construct a runner pool bound to @p nets and @p plans.
  /// @param nets Per-slot compiled network pointers (`nets.size() == plans.size()`).
  /// @param plans Per-slot monitor plan pointers.
  /// @param n_workers Initial worker thread cap (`>= 1`).
  /// @throws std::invalid_argument If `nets.size() != plans.size()`.
  FusedAdjointRunnerPool(
      std::vector<std::shared_ptr<const tvb::ir::CompiledNetwork>> nets,
      std::vector<std::shared_ptr<const tvb::ir::MonitorPlan>> plans,
      size_t n_workers = 1u);

  FusedAdjointRunnerPool(const FusedAdjointRunnerPool &) = delete;
  FusedAdjointRunnerPool &operator=(const FusedAdjointRunnerPool &) = delete;

  /// @brief Default destructor.
  ~FusedAdjointRunnerPool() = default;

  /// @brief Return number of runner slots in the pool.
  size_t size() const noexcept { return runners_.size(); }

  /// @brief Update maximum parallel worker threads for subsequent evaluations.
  /// @param n_workers Maximum concurrent workers (clamped to `>= 1`).
  void set_max_workers(size_t n_workers) noexcept {
    max_workers_ = std::max<size_t>(1u, n_workers);
  }

  /// @brief Return cumulative workspace buffer reallocations across all pooled runners.
  uint64_t total_workspace_reallocs() const noexcept;

  /// @brief Evaluate all @p tasks against a shared @p targets list in parallel.
  /// @param tasks Seed task list matching `size()`.
  /// @param targets Shared fitting targets evaluated for every task.
  /// @param compute_grad Run reverse-mode adjoint pass when `true`.
  /// @param cancel_flag Optional cooperative cancellation flag.
  /// @param out Output evaluation result populated in place.
  /// @throws std::invalid_argument If `tasks.size() != size()`.
  void eval_shared_targets(
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<FitTargetVariant> &targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      FusedAdjointEvalResult &out);

  /// @brief Evaluate each task against its corresponding target list in @p per_task_targets.
  /// @param tasks Seed task list matching `size()`.
  /// @param per_task_targets Per-task target lists matching `size()`.
  /// @param compute_grad Run reverse-mode adjoint pass when `true`.
  /// @param cancel_flag Optional cooperative cancellation flag.
  /// @param out Output evaluation result populated in place.
  /// @throws std::invalid_argument If `tasks.size() != size()` or `per_task_targets.size() != size()`.
  void eval_per_task_targets(
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<std::vector<FitTargetVariant>> &per_task_targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      FusedAdjointEvalResult &out);

 private:
  void run_task_idx(
      size_t i,
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<FitTargetVariant> *shared_targets,
      const std::vector<std::vector<FitTargetVariant>> *per_task_targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      std::vector<std::vector<double>> &tgt_mat,
      FusedAdjointEvalResult &out);

  void eval_impl(
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<FitTargetVariant> *shared_targets,
      const std::vector<std::vector<FitTargetVariant>> *per_task_targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      FusedAdjointEvalResult &out);

  std::vector<std::shared_ptr<const tvb::ir::CompiledNetwork>> nets_;
  std::vector<std::shared_ptr<const tvb::ir::MonitorPlan>> plans_;
  std::vector<std::unique_ptr<tvb::ir::AdjointRunner>> runners_;
  std::vector<uint64_t> prev_runner_reallocs_;
  std::atomic<uint64_t> cached_reallocs_{0u};
  size_t max_workers_ = 1u;
  std::vector<std::vector<double>> job_tgt_mat_;
};

// ---------------------------------------------------------------------------
// 6. GIL-Free C++ AdamW Optimization Loop over PosteriorModel
// ---------------------------------------------------------------------------

/// @brief Configuration for GIL-free C++ AdamW optimization via @ref run_adamw_on_model.
struct CppAdamWRunConfig {
  /// Base learning rate.
  double lr = 1e-2;
  /// Adam first-moment decay factor.
  double beta1 = 0.9;
  /// Adam second-moment decay factor.
  double beta2 = 0.999;
  /// Adam denominator stabilizer.
  double eps = 1e-8;
  /// Decoupled weight decay coefficient.
  double weight_decay = 0.0;
  /// Global gradient clipping norm (`0` disables clipping).
  double max_grad_norm = 10.0;
  /// Linear LR warmup steps.
  int warmup_steps = 0;
  /// Total cosine schedule steps (`0` uses `n_steps`).
  int total_steps = 100;
  /// Number of optimization iterations to execute.
  int n_steps = 100;
  /// Restore best-loss parameter iterate at termination when `true`.
  bool restore_best = true;
  /// Relative objective convergence tolerance.
  double tol = 1e-9;
  /// Optional per-parameter gradient/LR multipliers `[dim]`.
  std::vector<double> lr_multipliers;
};

/// @brief Best parameters, loss trajectory, and gradient norms returned by @ref run_adamw_on_model.
struct CppAdamWRunResult {
  /// Optimized parameter vector `[dim]`.
  std::vector<double> z_opt;
  /// Final (or best) negative log-posterior loss.
  double loss = 0.0;
  /// Per-step loss history.
  std::vector<double> history_loss;
  /// Per-step pre-clip gradient norm history.
  std::vector<double> history_grad_norm;
  /// Number of iterations executed.
  int n_iter = 0;
  /// `true` iff final loss is finite.
  bool success = false;
};

/// @brief Run AdamW optimization directly on a @ref tvb::fit::bayes::PosteriorModel (maximizing `log_prob`).
/// @param model Target @ref tvb::fit::bayes::PosteriorModel.
/// @param cfg AdamW hyperparameters and schedule configuration.
/// @param z0 Initial unconstrained parameter vector `[z0_len]`.
/// @param z0_len Length of @p z0 (must equal `model.dim()`).
/// @param cancel_flag Optional cooperative cancellation flag.
/// @return @ref CppAdamWRunResult containing optimum and optimization trace.
/// @throws std::invalid_argument On invalid dimension, `z0`, `n_steps`, or `lr_multipliers`.
/// @throws tvb::CancelledError If @p cancel_flag is triggered.
/// @throws std::runtime_error If objective evaluation returns non-finite values.
template <typename ModelT>
inline CppAdamWRunResult run_adamw_on_model(
    const ModelT &model, const CppAdamWRunConfig &cfg, const double *z0,
    size_t z0_len, const std::atomic<bool> *cancel_flag = nullptr) {
  const size_t dim = static_cast<size_t>(model.dim());
  if (dim == 0u || z0 == nullptr || z0_len != dim) {
    throw std::invalid_argument("run_adamw_on_model: invalid dim or z0");
  }
  if (cfg.n_steps < 0) {
    throw std::invalid_argument("run_adamw_on_model: n_steps must be >= 0");
  }
  const int eff_total = (cfg.total_steps > 0) ? cfg.total_steps : cfg.n_steps;

  std::vector<double> cur_z(z0, z0 + dim);
  std::vector<double> grad(dim, 0.0);
  std::vector<double> mult(dim, 1.0);
  if (!cfg.lr_multipliers.empty()) {
    if (cfg.lr_multipliers.size() != dim) {
      throw std::invalid_argument(
          "run_adamw_on_model: lr_multipliers length mismatch");
    }
    mult = cfg.lr_multipliers;
  }

  CppAdamW opt(cur_z, cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay,
               cfg.max_grad_norm, static_cast<uint64_t>(std::max(0, cfg.warmup_steps)),
               static_cast<uint64_t>(std::max(0, eff_total)));

  CppAdamWRunResult res;
  double best_loss = std::numeric_limits<double>::infinity();
  std::vector<double> best_z = cur_z;
  bool took_step = false;
  double last_loss = 0.0;

  for (int step_i = 0; step_i < cfg.n_steps; ++step_i) {
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
      throw tvb::CancelledError("run_adamw_on_model: cancelled");
    }
    const auto &pvec = opt.params();
    std::copy(pvec.begin(), pvec.end(), cur_z.begin());
    double lp = 0.0;
    const bool ok = model.eval_log_prob_and_grad(cur_z.data(), lp, grad.data());
    if (!ok || !std::isfinite(lp)) {
      throw std::runtime_error(
          "run_adamw_on_model: non-finite objective during optimization");
    }
    const double loss = -lp;
    last_loss = loss;
    for (size_t d = 0u; d < dim; ++d) {
      grad[d] = -grad[d];
    }
    res.history_loss.push_back(loss);
    if (loss < best_loss) {
      best_loss = loss;
      best_z = cur_z;
    }
    if (res.history_loss.size() >= 2u) {
      const double prev_l = res.history_loss[res.history_loss.size() - 2u];
      if (std::fabs(loss - prev_l) <= cfg.tol * std::max(1.0, std::fabs(loss))) {
        double gsq = 0.0;
        for (double gi : grad) gsq += gi * gi;
        const double gn = std::sqrt(gsq);
        if (gn < 1e-6) {
          res.history_grad_norm.push_back(gn);
          break;
        }
      }
    }
    if (!cfg.lr_multipliers.empty()) {
      for (size_t d = 0u; d < dim; ++d) grad[d] *= mult[d];
    }
    const auto step_ret = opt.step_raw(grad.data(), dim);
    res.history_grad_norm.push_back(step_ret.first);
    took_step = true;
  }

  const auto &pvec_end = opt.params();
  std::copy(pvec_end.begin(), pvec_end.end(), cur_z.begin());
  if (took_step || res.history_loss.empty()) {
    double lp_post = 0.0;
    if (model.eval_log_prob(cur_z.data(), lp_post) && std::isfinite(lp_post)) {
      const double loss_post = -lp_post;
      last_loss = loss_post;
      if (loss_post < best_loss) {
        best_loss = loss_post;
        best_z = cur_z;
      }
    }
  }

  res.z_opt = (cfg.restore_best && std::isfinite(best_loss)) ? best_z : cur_z;
  res.loss = (cfg.restore_best && std::isfinite(best_loss)) ? best_loss : last_loss;
  res.n_iter = static_cast<int>(res.history_loss.size());
  res.success = std::isfinite(res.loss);
  return res;
}

/// @}

}  // namespace tvb::fit::optim
