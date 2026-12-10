#pragma once
// Pure C++17 Bijectors, Native Priors, Regularized Horseshoe, Bounded Worker
// Batch Pool (run_adjoint_batch), and Zero-Alloc GIL-Free CppAdamW.
// Zero Python / nanobind dependencies.  DO NOT include from B15 multi-ISA TUs.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include "tvb_adjoint.hpp"

namespace tvb::fit::optim {

// ---------------------------------------------------------------------------
// 1. Parameter Bijectors (Double Precision)
// ---------------------------------------------------------------------------

enum class BijectorKind : int {
  Identity = 0,
  Log = 1,
  Softplus = 2,
  SigmoidBox = 3,
  SoftplusSigma = 4,
};

struct BijectorSpec {
  BijectorKind kind = BijectorKind::Identity;
  double lo = 0.0;
  double hi = 1.0;
  double scale = 1.0;
};

inline double sigmoid_stable(double z) {
  if (z >= 0.0) {
    return 1.0 / (1.0 + std::exp(-z));
  }
  const double e = std::exp(z);
  return e / (1.0 + e);
}

inline double softplus_stable(double z) {
  if (z > 30.0) return z;
  if (z < -30.0) return std::exp(z);
  return std::log1p(std::exp(z));
}

inline double inv_softplus_stable(double y) {
  if (y <= 0.0) throw std::invalid_argument("inv_softplus requires y > 0");
  if (y > 30.0) return y;
  return std::log(std::expm1(y));
}

inline void bijector_forward_vec(const double *z, const BijectorSpec *specs,
                                 size_t n, double *theta_out,
                                 double *dtheta_dz_out) {
  constexpr double kLogMin = -80.0;
  constexpr double kLogMax = 80.0;
  for (size_t i = 0u; i < n; ++i) {
    const BijectorSpec &b = specs[i];
    const double zi = z[i];
    if (std::isnan(zi)) {
      throw std::invalid_argument("bijector_forward: z must not contain NaN");
    }
    switch (b.kind) {
      case BijectorKind::Identity:
        if (!std::isfinite(zi)) {
          throw std::invalid_argument("bijector_forward: non-finite z");
        }
        theta_out[i] = zi;
        if (dtheta_dz_out) dtheta_dz_out[i] = 1.0;
        break;
      case BijectorKind::Log: {
        const bool in_range = (zi >= kLogMin && zi <= kLogMax);
        const double zc = std::clamp(zi, kLogMin, kLogMax);
        const double ez = std::exp(zc);
        theta_out[i] = ez;
        if (dtheta_dz_out) dtheta_dz_out[i] = in_range ? ez : 0.0;
        break;
      }
      case BijectorKind::Softplus: {
        if (!std::isfinite(zi)) {
          throw std::invalid_argument("bijector_forward: non-finite z");
        }
        if (!std::isfinite(b.lo)) {
          throw std::invalid_argument("bijector_forward: Softplus lo must be finite");
        }
        const double sp = softplus_stable(zi);
        theta_out[i] = b.lo + sp;
        if (dtheta_dz_out) dtheta_dz_out[i] = sigmoid_stable(zi);
        break;
      }
      case BijectorKind::SigmoidBox: {
        if (!std::isfinite(b.lo) || !std::isfinite(b.hi) || !(b.hi > b.lo)) {
          throw std::invalid_argument(
              "bijector_forward: SigmoidBox requires finite lo < hi");
        }
        const double s = sigmoid_stable(zi);
        const double span = b.hi - b.lo;
        theta_out[i] = b.lo + span * s;
        if (dtheta_dz_out) dtheta_dz_out[i] = span * s * (1.0 - s);
        break;
      }
      case BijectorKind::SoftplusSigma: {
        if (!std::isfinite(zi)) {
          throw std::invalid_argument("bijector_forward: non-finite z");
        }
        if (!std::isfinite(b.lo) || !(b.scale > 0.0 && std::isfinite(b.scale))) {
          throw std::invalid_argument(
              "bijector_forward: SoftplusSigma requires finite lo and scale > 0");
        }
        const double sp = softplus_stable(zi);
        theta_out[i] = b.lo + b.scale * sp;
        if (dtheta_dz_out) dtheta_dz_out[i] = b.scale * sigmoid_stable(zi);
        break;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Native Negative Log-Priors + Exact Analytical Gradients
// ---------------------------------------------------------------------------

struct PriorGradResult {
  double nll = 0.0;
  std::vector<double> grad;
};

inline PriorGradResult gaussian_prior_nll_grad(const double *x,
                                               const double *mu,
                                               const double *sigma,
                                               size_t n) {
  PriorGradResult res;
  res.grad.assign(n, 0.0);
  double nll = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double s = sigma[i];
    if (!(s > 0.0 && std::isfinite(s))) {
      throw std::invalid_argument("gaussian_prior: sigma must be finite and > 0");
    }
    const double d = x[i] - mu[i];
    const double inv_s2 = 1.0 / (s * s);
    nll += 0.5 * d * d * inv_s2;
    res.grad[i] = d * inv_s2;
  }
  res.nll = nll;
  return res;
}

inline PriorGradResult laplace_prior_nll_grad(const double *x,
                                              const double *mu,
                                              const double *scale, size_t n,
                                              double eps = 1e-6) {
  if (!(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("laplace_prior: eps must be finite and > 0");
  }
  PriorGradResult res;
  res.grad.assign(n, 0.0);
  double nll = 0.0;
  const double eps2 = eps * eps;
  for (size_t i = 0u; i < n; ++i) {
    const double b = scale[i];
    if (!(b > 0.0 && std::isfinite(b))) {
      throw std::invalid_argument("laplace_prior: scale must be finite and > 0");
    }
    const double d = x[i] - mu[i];
    const double s = std::sqrt(d * d + eps2);
    nll += (s - eps) / b;
    res.grad[i] = (d / s) / b;
  }
  res.nll = nll;
  return res;
}

inline PriorGradResult graph_laplacian_prior_nll_grad(
    const double *x, const double *L_row_major, size_t n, double alpha) {
  if (!(alpha >= 0.0 && std::isfinite(alpha))) {
    throw std::invalid_argument(
        "graph_laplacian_prior: alpha must be finite and >= 0");
  }
  PriorGradResult res;
  res.grad.assign(n, 0.0);
  double quad = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    double lx = 0.0;
    double ltx = 0.0;
    for (size_t j = 0u; j < n; ++j) {
      lx += L_row_major[i * n + j] * x[j];
      ltx += L_row_major[j * n + i] * x[j];
    }
    quad += x[i] * lx;
    res.grad[i] = 0.5 * alpha * (lx + ltx);
  }
  res.nll = 0.5 * alpha * quad;
  return res;
}

// Collapsed / marginalized regularized horseshoe-style penalty:
//   sum_i [ alpha * log(1 + x_i^2 / (2 * tau^2)) + x_i^2 / (2 * c^2) ]
inline PriorGradResult regularized_horseshoe_collapsed_nll_grad(
    const double *x, size_t n, double tau, double c_slab, double alpha = 1.0) {
  if (!(tau > 0.0 && std::isfinite(tau)) ||
      !(c_slab > 0.0 && std::isfinite(c_slab)) ||
      !(alpha >= 0.0 && std::isfinite(alpha))) {
    throw std::invalid_argument(
        "regularized_horseshoe_collapsed: tau, c_slab > 0 and alpha >= 0 required");
  }
  PriorGradResult res;
  res.grad.assign(n, 0.0);
  const double inv_2tau2 = 1.0 / (2.0 * tau * tau);
  const double inv_c2 = 1.0 / (c_slab * c_slab);
  double nll = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double xi = x[i];
    const double u = xi * xi * inv_2tau2;
    nll += alpha * std::log1p(u) + 0.5 * xi * xi * inv_c2;
    res.grad[i] =
        alpha * (2.0 * xi * inv_2tau2) / (1.0 + u) + xi * inv_c2;
  }
  res.nll = nll;
  return res;
}

// Log-space, underflow-proof Regularized Horseshoe joint penalty with positive
// scale floor `eps_scale`:
//   var_eff = (tau^{-2} lambda_e^{-2} + c^{-2})^{-1} + eps_scale^2 > 0
// which keeps NLL strictly bounded below and immune to Neal's funnel & 0*inf NaNs.
struct HorseshoeJointResult {
  double nll = 0.0;
  std::vector<double> grad_delta_w;
  std::vector<double> grad_log_lambda;
  double grad_log_tau = 0.0;
  double grad_log_c = 0.0;
};

inline HorseshoeJointResult regularized_horseshoe_joint_nll_grad(
    const double *delta_w, const double *log_lambda, size_t n, double log_tau,
    double log_c, double scale_0 = 0.1, double slab_df = 4.0,
    double slab_scale = 2.0, double eps_scale = 1e-4) {
  if (!(scale_0 > 0.0 && std::isfinite(scale_0)) ||
      !(slab_df > 0.0 && std::isfinite(slab_df)) ||
      !(slab_scale > 0.0 && std::isfinite(slab_scale)) ||
      !(eps_scale > 0.0 && std::isfinite(eps_scale)) ||
      !std::isfinite(log_tau) || !std::isfinite(log_c)) {
    throw std::invalid_argument(
        "regularized_horseshoe_joint: invalid finite/positive hyperparameters");
  }
  HorseshoeJointResult res;
  res.grad_delta_w.assign(n, 0.0);
  res.grad_log_lambda.assign(n, 0.0);

  const double eps2 = eps_scale * eps_scale;
  const double b = 2.0 * log_c;
  double nll = 0.0;

  for (size_t e = 0u; e < n; ++e) {
    const double ll = log_lambda[e];
    const double w = delta_w[e];
    if (!std::isfinite(ll) || !std::isfinite(w)) {
      throw std::invalid_argument(
          "regularized_horseshoe_joint: delta_w and log_lambda must be finite");
    }

    const double a = 2.0 * (log_tau + ll);
    const double m_ab = std::max(-a, -b);
    const double neg_a_shift = std::clamp(-a - m_ab, -700.0, 0.0);
    const double neg_b_shift = std::clamp(-b - m_ab, -700.0, 0.0);
    const double log_prec =
        m_ab + std::log(std::exp(neg_a_shift) + std::exp(neg_b_shift));
    const double log_var_raw = -log_prec;
    const double var_raw =
        (log_var_raw < -740.0) ? 0.0 : std::exp(log_var_raw);
    const double var_eff = var_raw + eps2;
    const double inv_var = 1.0 / var_eff;

    // -log p(w | tau, lam, c; eps_scale)
    nll += 0.5 * std::log(var_eff) + 0.5 * w * w * inv_var;
    res.grad_delta_w[e] = w * inv_var;

    const double d_nll_d_var =
        0.5 * (inv_var - w * w * inv_var * inv_var);
    const double sig_a = sigmoid_stable(b - a);
    const double sig_b = 1.0 - sig_a;
    const double d_common = 2.0 * d_nll_d_var * var_raw;
    res.grad_log_lambda[e] += d_common * sig_a;
    res.grad_log_tau += d_common * sig_a;
    res.grad_log_c += d_common * sig_b;

    // Half-Cauchy prior on lambda_e ~ C+(0, 1) with Jacobian:
    //   log(1 + exp(2*ll)) - ll = |ll| + log1p(exp(-2*|ll|))
    const double abs_ll = std::abs(ll);
    nll += abs_ll + std::log1p(std::exp(-2.0 * abs_ll));
    res.grad_log_lambda[e] += std::tanh(ll);
  }

  // Half-Cauchy prior on tau ~ C+(0, scale_0): log(s0) + |u| + log1p(exp(-2*|u|))
  const double u_tau = log_tau - std::log(scale_0);
  const double abs_utau = std::abs(u_tau);
  nll += std::log(scale_0) + abs_utau + std::log1p(std::exp(-2.0 * abs_utau));
  res.grad_log_tau += std::tanh(u_tau);

  // Inv-Gamma prior on c^2 ~ InvGamma(slab_df/2, slab_df*slab_scale^2/2) with Jacobian c^2:
  //   slab_df * log_c + 0.5 * slab_df * slab_scale^2 * exp(-2 * log_c)
  const double num = slab_df * slab_scale * slab_scale;
  const double neg2c = std::clamp(-2.0 * log_c, -700.0, 700.0);
  const double inv_c2 = std::exp(neg2c);
  nll += slab_df * log_c + 0.5 * num * inv_c2;
  res.grad_log_c += slab_df - num * inv_c2;

  res.nll = nll;
  return res;
}

// ---------------------------------------------------------------------------
// 3. Bounded-Memory Worker Pool (run_adjoint_batch)
// ---------------------------------------------------------------------------

struct AdjointBatchTask {
  tvb::ir::AdjointConfig config;
  std::vector<std::vector<float>> final_state_cotangents;
  std::vector<std::vector<float>> monitor_cotangents;
};

struct AdjointBatchConfig {
  size_t pool_memory_budget_bytes = 1024ull * 1024ull * 1024ull;  // 1 GiB
  int max_workers = 0;  // 0 = auto hardware_concurrency capped by memory
};

inline std::vector<tvb::ir::AdjointResult> run_adjoint_batch(
    std::shared_ptr<const tvb::ir::CompiledNetwork> net,
    std::shared_ptr<const tvb::ir::MonitorPlan> plan,
    const std::vector<AdjointBatchTask> &tasks,
    const AdjointBatchConfig &batch_cfg = AdjointBatchConfig{},
    const std::atomic<bool> *cancel_flag = nullptr) {
  std::vector<tvb::ir::AdjointResult> results(tasks.size());
  if (tasks.empty()) return results;
  if (!net) {
    throw std::invalid_argument("run_adjoint_batch: network must not be null");
  }
  if (batch_cfg.max_workers < 0) {
    throw std::invalid_argument("run_adjoint_batch: max_workers must be >= 0");
  }

  // Probe estimated per-worker memory across ALL tasks via zero-alloc
  // static estimator (enforcing pool_memory_budget_bytes before any allocation).
  size_t max_worker_bytes = 1u;
  for (size_t i = 0u; i < tasks.size(); ++i) {
    const auto est = tvb::ir::AdjointRunner::estimate_memory_bytes(
        net, plan, tasks[i].config);
    max_worker_bytes = std::max<size_t>(max_worker_bytes, est.total_bytes);
  }
  if (max_worker_bytes > batch_cfg.pool_memory_budget_bytes) {
    throw std::runtime_error(
        "run_adjoint_batch: single worker scratch (" +
        std::to_string(max_worker_bytes) +
        " B) exceeds pool_memory_budget_bytes (" +
        std::to_string(batch_cfg.pool_memory_budget_bytes) + " B)");
  }

  const size_t hw = std::max<size_t>(1u, std::thread::hardware_concurrency());
  const size_t mem_cap =
      std::max<size_t>(1u, batch_cfg.pool_memory_budget_bytes / max_worker_bytes);
  const size_t req = (batch_cfg.max_workers > 0)
                         ? static_cast<size_t>(batch_cfg.max_workers)
                         : hw;
  const size_t n_workers = std::max<size_t>(
      1u, std::min({req, hw, mem_cap, tasks.size()}));

  auto check_cancel = [cancel_flag]() {
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
      throw std::runtime_error("run_adjoint_batch: cancelled");
    }
  };

  if (n_workers == 1u) {
    for (size_t i = 0u; i < tasks.size(); ++i) {
      check_cancel();
      tvb::ir::AdjointRunner runner(net, plan, tasks[i].config);
      results[i] = runner.run_adjoint(tasks[i].final_state_cotangents,
                                      tasks[i].monitor_cotangents,
                                      check_cancel);
    }
    return results;
  }

  std::atomic<size_t> next_idx{0u};
  std::exception_ptr first_exc = nullptr;
  std::atomic<bool> has_exc{false};

  std::vector<std::thread> threads;
  threads.reserve(n_workers);
  try {
    for (size_t w = 0u; w < n_workers; ++w) {
      threads.emplace_back([&]() {
        try {
          while (!has_exc.load(std::memory_order_relaxed)) {
            if (cancel_flag != nullptr &&
                cancel_flag->load(std::memory_order_relaxed)) {
              throw std::runtime_error("run_adjoint_batch: cancelled");
            }
            const size_t idx =
                next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            tvb::ir::AdjointRunner runner(net, plan, tasks[idx].config);
            results[idx] = runner.run_adjoint(
                tasks[idx].final_state_cotangents,
                tasks[idx].monitor_cotangents, check_cancel);
          }
        } catch (...) {
          bool expected = false;
          if (has_exc.compare_exchange_strong(expected, true)) {
            first_exc = std::current_exception();
          }
        }
      });
    }
  } catch (...) {
    has_exc.store(true, std::memory_order_relaxed);
    for (auto &t : threads) {
      if (t.joinable()) t.join();
    }
    throw;
  }
  for (auto &t : threads) t.join();
  if (first_exc) std::rethrow_exception(first_exc);
  return results;
}

// ---------------------------------------------------------------------------
// 4. Zero-Alloc GIL-Free CppAdamW Optimizer (Double Master Weights & Moments)
// ---------------------------------------------------------------------------

class CppAdamW {
 public:
  CppAdamW(std::vector<double> initial_z, double lr = 1e-2, double beta1 = 0.9,
           double beta2 = 0.999, double eps = 1e-8, double weight_decay = 0.0,
           double max_grad_norm = 0.0, uint64_t warmup_steps = 0u,
           uint64_t total_steps = 0u)
      : z_(std::move(initial_z)),
        m_(z_.size(), 0.0),
        v_(z_.size(), 0.0),
        param_steps_(z_.size(), uint64_t{0}),
        frozen_(z_.size(), uint8_t{0}),
        lr_(lr),
        beta1_(beta1),
        beta2_(beta2),
        eps_(eps),
        weight_decay_(weight_decay),
        max_grad_norm_(max_grad_norm),
        warmup_steps_(warmup_steps),
        total_steps_(total_steps) {
    if (!(lr_ >= 0.0 && std::isfinite(lr_)) ||
        !(beta1_ >= 0.0 && beta1_ < 1.0 && std::isfinite(beta1_)) ||
        !(beta2_ >= 0.0 && beta2_ < 1.0 && std::isfinite(beta2_)) ||
        !(eps_ > 0.0 && std::isfinite(eps_)) ||
        !(weight_decay_ >= 0.0 && std::isfinite(weight_decay_)) ||
        !(max_grad_norm_ >= 0.0 && std::isfinite(max_grad_norm_))) {
      throw std::invalid_argument("CppAdamW: invalid hyperparameters");
    }
    for (double zi : z_) {
      if (!std::isfinite(zi)) {
        throw std::invalid_argument("CppAdamW: initial_z must be finite");
      }
    }
  }

  size_t dim() const { return z_.size(); }
  uint64_t step_count() const { return step_idx_; }
  double current_lr() const { return compute_lr(step_idx_); }
  const std::vector<double> &params() const { return z_; }
  const std::vector<uint8_t> &frozen_mask() const { return frozen_; }

  void set_params(const std::vector<double> &z) {
    if (z.size() != z_.size()) {
      throw std::invalid_argument("CppAdamW::set_params: size mismatch");
    }
    for (double zi : z) {
      if (!std::isfinite(zi)) {
        throw std::invalid_argument("CppAdamW::set_params: z must be finite");
      }
    }
    std::copy(z.begin(), z.end(), z_.begin());
  }

  void freeze(const std::vector<size_t> &indices) {
    for (size_t idx : indices) {
      if (idx >= frozen_.size()) {
        throw std::out_of_range("CppAdamW::freeze index out of range");
      }
      frozen_[idx] = 1u;
    }
  }

  void unfreeze(const std::vector<size_t> &indices) {
    for (size_t idx : indices) {
      if (idx >= frozen_.size()) {
        throw std::out_of_range("CppAdamW::unfreeze index out of range");
      }
      frozen_[idx] = 0u;
    }
  }

  // In-place step from raw double* gradient (zero heap allocation).
  // Returns {pre_clip_grad_norm, effective_lr}.
  std::pair<double, double> step_raw(const double *grad, size_t len) {
    const size_t n = z_.size();
    if (len != n || (n > 0u && grad == nullptr)) {
      throw std::invalid_argument("CppAdamW::step_raw: gradient length mismatch");
    }
    double max_abs = 0.0;
    for (size_t i = 0u; i < n; ++i) {
      if (frozen_[i] != 0u) continue;
      const double gi = grad[i];
      if (!std::isfinite(gi)) {
        throw std::runtime_error("CppAdamW: non-finite gradient encountered");
      }
      const double ag = std::abs(gi);
      if (ag > max_abs) max_abs = ag;
    }
    double grad_norm = 0.0;
    if (max_abs > 0.0) {
      double scaled_sq = 0.0;
      for (size_t i = 0u; i < n; ++i) {
        if (frozen_[i] != 0u) continue;
        const double q = grad[i] / max_abs;
        scaled_sq += q * q;
      }
      grad_norm = max_abs * std::sqrt(scaled_sq);
    }
    ++step_idx_;
    double clip_scale = 1.0;
    if (max_grad_norm_ > 0.0 && grad_norm > max_grad_norm_) {
      clip_scale = max_grad_norm_ / grad_norm;
    }

    const double lr_t = compute_lr(step_idx_);

    for (size_t i = 0u; i < n; ++i) {
      if (frozen_[i] != 0u) continue;
      const uint64_t pi_step = ++param_steps_[i];
      const double bc1 =
          1.0 - std::pow(beta1_, static_cast<double>(pi_step));
      const double bc2 =
          1.0 - std::pow(beta2_, static_cast<double>(pi_step));
      const double g = grad[i] * clip_scale;
      m_[i] = beta1_ * m_[i] + (1.0 - beta1_) * g;
      v_[i] = beta2_ * v_[i] + (1.0 - beta2_) * (g * g);
      const double m_hat = m_[i] / bc1;
      const double v_hat = v_[i] / bc2;
      if (weight_decay_ > 0.0) {
        z_[i] *= (1.0 - lr_t * weight_decay_);
      }
      z_[i] -= lr_t * m_hat / (std::sqrt(v_hat) + eps_);
    }
    return {grad_norm, lr_t};
  }

 private:
  double compute_lr(uint64_t t) const {
    if (t == 0u) return (warmup_steps_ > 0u) ? 0.0 : lr_;
    if (warmup_steps_ > 0u && t <= warmup_steps_) {
      return lr_ * static_cast<double>(t) / static_cast<double>(warmup_steps_);
    }
    if (total_steps_ > warmup_steps_) {
      const double prog =
          std::min(1.0, static_cast<double>(t - 1u - warmup_steps_) /
                            static_cast<double>(total_steps_ - warmup_steps_));
      constexpr double kPi = 3.1415926535897932384626433832795;
      return lr_ * 0.5 * (1.0 + std::cos(kPi * prog));
    }
    return lr_;
  }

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

}  // namespace tvb::fit::optim
