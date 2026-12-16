#pragma once
// Pure C++17 Bijectors, Native Priors, Regularized Horseshoe, Bounded Worker
// Batch Pool (run_adjoint_batch), and Zero-Alloc GIL-Free CppAdamW.
// Zero Python / nanobind dependencies.  DO NOT include from B15 multi-ISA TUs.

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
#ifndef __EMSCRIPTEN__
#include <thread>
#endif
#include <variant>
#include <vector>

#include "tvb_adjoint.hpp"
#include "tvb_fit_targets.hpp"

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

inline void bijector_inverse_vec(const double *theta, const BijectorSpec *specs,
                                 size_t n, double *z_out) {
  if (n > 0u && (theta == nullptr || specs == nullptr || z_out == nullptr)) {
    throw std::invalid_argument("bijector_inverse: null buffer");
  }
  for (size_t i = 0u; i < n; ++i) {
    const BijectorSpec &b = specs[i];
    const double ti = theta[i];
    if (!std::isfinite(ti)) {
      throw std::invalid_argument("bijector_inverse: theta must be finite");
    }
    switch (b.kind) {
      case BijectorKind::Identity:
        z_out[i] = ti;
        break;
      case BijectorKind::Log: {
        constexpr double kEps = 1e-12;
        z_out[i] = std::log(std::max(ti, kEps));
        break;
      }
      case BijectorKind::Softplus: {
        if (!std::isfinite(b.lo)) {
          throw std::invalid_argument(
              "bijector_inverse: Softplus lo must be finite");
        }
        const double y = std::max(ti - b.lo, 1e-8);
        z_out[i] = inv_softplus_stable(y);
        break;
      }
      case BijectorKind::SigmoidBox: {
        const double span = b.hi - b.lo;
        if (!std::isfinite(b.lo) || !std::isfinite(b.hi) ||
            !std::isfinite(span) || !(span > 0.0)) {
          throw std::invalid_argument(
              "bijector_inverse: SigmoidBox requires finite lo < hi and finite span");
        }
        constexpr double kEps = 1e-7;
        const double u = std::clamp((ti - b.lo) / span, kEps, 1.0 - kEps);
        z_out[i] = std::log(u / (1.0 - u));
        break;
      }
      case BijectorKind::SoftplusSigma: {
        if (!std::isfinite(b.lo) || !(b.scale > 0.0 && std::isfinite(b.scale))) {
          throw std::invalid_argument(
              "bijector_inverse: SoftplusSigma requires finite lo and scale > 0");
        }
        const double y = std::max((ti - b.lo) / b.scale, 1e-8);
        z_out[i] = inv_softplus_stable(y);
        break;
      }
      default:
        throw std::invalid_argument("bijector_inverse: unknown BijectorKind");
    }
  }
}

// Compute sum_i log |dtheta_i / dz_i| and optional gradient d(ladj)/dz_i.
inline double bijector_log_abs_det_jac_and_grad(const double *z,
                                                 const BijectorSpec *specs,
                                                 size_t n,
                                                 double *grad_z_out) {
  if (n > 0u && (z == nullptr || specs == nullptr)) {
    throw std::invalid_argument(
        "bijector_log_abs_det_jac_and_grad: null buffer");
  }
  constexpr double kLogMin = -80.0;
  constexpr double kLogMax = 80.0;
  double ladj = 0.0;
  bool out_of_range = false;
  for (size_t i = 0u; i < n; ++i) {
    const BijectorSpec &b = specs[i];
    const double zi = z[i];
    if (!std::isfinite(zi)) {
      throw std::invalid_argument(
          "bijector_log_abs_det_jac_and_grad: z must be finite");
    }
    switch (b.kind) {
      case BijectorKind::Identity:
        if (grad_z_out) grad_z_out[i] = 0.0;
        break;
      case BijectorKind::Log: {
        if (zi < kLogMin || zi > kLogMax) {
          out_of_range = true;
          if (grad_z_out) grad_z_out[i] = 0.0;
        } else {
          ladj += zi;
          if (grad_z_out) grad_z_out[i] = 1.0;
        }
        break;
      }
      case BijectorKind::Softplus: {
        if (!std::isfinite(b.lo)) {
          throw std::invalid_argument(
              "bijector_log_abs_det_jac_and_grad: Softplus lo must be finite");
        }
        ladj += -softplus_stable(-zi);
        if (grad_z_out) grad_z_out[i] = sigmoid_stable(-zi);
        break;
      }
      case BijectorKind::SigmoidBox: {
        const double span = b.hi - b.lo;
        if (!std::isfinite(b.lo) || !std::isfinite(b.hi) ||
            !std::isfinite(span) || !(span > 0.0)) {
          throw std::invalid_argument(
              "bijector_log_abs_det_jac_and_grad: SigmoidBox requires finite lo < hi and finite span");
        }
        ladj += std::log(span) - softplus_stable(-zi) - softplus_stable(zi);
        if (grad_z_out) grad_z_out[i] = 1.0 - 2.0 * sigmoid_stable(zi);
        break;
      }
      case BijectorKind::SoftplusSigma: {
        if (!std::isfinite(b.lo) || !(b.scale > 0.0 && std::isfinite(b.scale))) {
          throw std::invalid_argument(
              "bijector_log_abs_det_jac_and_grad: SoftplusSigma requires finite lo and scale > 0");
        }
        ladj += std::log(b.scale) - softplus_stable(-zi);
        if (grad_z_out) grad_z_out[i] = sigmoid_stable(-zi);
        break;
      }
      default:
        throw std::invalid_argument(
            "bijector_log_abs_det_jac_and_grad: unknown BijectorKind");
    }
  }
  if (out_of_range) {
    if (grad_z_out != nullptr) std::fill(grad_z_out, grad_z_out + n, 0.0);
    return -std::numeric_limits<double>::infinity();
  }
  return ladj;
}

// Ported from Stan Math (stan-dev/math, BSD-3-Clause):
// stan/math/prim/fun/simplex_constrain.hpp (stick-breaking logit transform).
// Stick-breaking simplex transform: u in R^{K-1} <-> theta in Delta^{K-1} (K >= 2).
inline void stick_breaking_simplex_forward(const double *u, size_t K,
                                           double *theta_out,
                                           double *z_stick_out = nullptr) {
  if (K < 2u || u == nullptr || theta_out == nullptr) {
    throw std::invalid_argument(
        "stick_breaking_simplex_forward: require K >= 2 and non-null buffers");
  }
  double r = 1.0;
  for (size_t k = 0u; k < K - 1u; ++k) {
    const double uk = u[k];
    if (!std::isfinite(uk)) {
      throw std::invalid_argument(
          "stick_breaking_simplex_forward: u must be finite");
    }
    const double mk = static_cast<double>(K - 1u - k);
    const double vk = uk - std::log(mk);
    const double zk = sigmoid_stable(vk);
    if (z_stick_out != nullptr) z_stick_out[k] = zk;
    theta_out[k] = r * zk;
    r *= (1.0 - zk);
  }
  theta_out[K - 1u] = r;
}

inline void stick_breaking_simplex_inverse(const double *theta, size_t K,
                                           double *u_out,
                                           double eps = 1e-12) {
  if (K < 2u || theta == nullptr || u_out == nullptr ||
      !(eps > 0.0 && eps < 0.5 && std::isfinite(eps))) {
    throw std::invalid_argument(
        "stick_breaking_simplex_inverse: require K >= 2, valid eps, and non-null buffers");
  }
  double sum = 0.0;
  std::vector<double> p(K);
  for (size_t k = 0u; k < K; ++k) {
    if (!std::isfinite(theta[k]) || theta[k] < 0.0) {
      throw std::invalid_argument(
          "stick_breaking_simplex_inverse: theta entries must be finite >= 0");
    }
    p[k] = std::max(theta[k], eps);
    sum += p[k];
  }
  if (!(sum > 0.0 && std::isfinite(sum))) {
    throw std::invalid_argument(
        "stick_breaking_simplex_inverse: simplex sum must be > 0");
  }
  for (size_t k = 0u; k < K; ++k) p[k] /= sum;

  double r = 1.0;
  for (size_t k = 0u; k < K - 1u; ++k) {
    const double mk = static_cast<double>(K - 1u - k);
    const double zk = std::clamp(p[k] / std::max(r, eps), eps, 1.0 - eps);
    u_out[k] = std::log(zk) - std::log(1.0 - zk) + std::log(mk);
    r = std::max(r - p[k], eps);
  }
}

inline void stick_breaking_simplex_vjp(const double *theta,
                                       const double *z_stick,
                                       const double *grad_theta, size_t K,
                                       double *grad_u_out) {
  if (K < 2u || theta == nullptr || z_stick == nullptr ||
      grad_theta == nullptr || grad_u_out == nullptr) {
    throw std::invalid_argument(
        "stick_breaking_simplex_vjp: require K >= 2 and non-null buffers");
  }
  double r_bar = grad_theta[K - 1u];
  for (size_t k = K - 1u; k-- > 0u;) {
    const double zk = z_stick[k];
    const double gk = grad_theta[k];
    grad_u_out[k] = theta[k] * (1.0 - zk) * (gk - r_bar);
    r_bar = gk * zk + r_bar * (1.0 - zk);
  }
}

inline double stick_breaking_simplex_log_abs_det_jac_and_grad(
    const double *u, size_t K, double *grad_u_out) {
  if (K < 2u || u == nullptr) {
    throw std::invalid_argument(
        "stick_breaking_simplex_log_abs_det_jac_and_grad: require K >= 2 and non-null u");
  }
  double ladj = 0.0;
  for (size_t k = 0u; k < K - 1u; ++k) {
    const double uk = u[k];
    if (!std::isfinite(uk)) {
      throw std::invalid_argument(
          "stick_breaking_simplex_log_abs_det_jac_and_grad: u must be finite");
    }
    const double mk = static_cast<double>(K - 1u - k);
    const double vk = uk - std::log(mk);
    const double zk = sigmoid_stable(vk);
    ladj += -softplus_stable(-vk) - mk * softplus_stable(vk);
    if (grad_u_out != nullptr) {
      grad_u_out[k] = 1.0 - static_cast<double>(K - k) * zk;
    }
  }
  return ladj;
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

  auto check_cancel = [cancel_flag]() {
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
      throw std::runtime_error("run_adjoint_batch: cancelled");
    }
  };

#ifndef __EMSCRIPTEN__
  const size_t hw = std::max<size_t>(1u, std::thread::hardware_concurrency());
  const size_t mem_cap =
      std::max<size_t>(1u, batch_cfg.pool_memory_budget_bytes / max_worker_bytes);
  const size_t req = (batch_cfg.max_workers > 0)
                         ? static_cast<size_t>(batch_cfg.max_workers)
                         : hw;
  const size_t n_workers = std::max<size_t>(
      1u, std::min({req, hw, mem_cap, tasks.size()}));

  if (n_workers > 1u) {
    std::atomic<size_t> next_idx{0u};
    std::exception_ptr first_exc = nullptr;
    std::atomic<bool> has_exc{false};

    auto worker_cancel = [&]() {
      if (has_exc.load(std::memory_order_relaxed)) {
        throw std::runtime_error("run_adjoint_batch: sibling worker failed");
      }
      check_cancel();
    };

    std::vector<std::thread> threads;
    threads.reserve(n_workers);
    try {
      for (size_t w = 0u; w < n_workers; ++w) {
        threads.emplace_back([&]() {
          try {
            while (!has_exc.load(std::memory_order_relaxed)) {
              check_cancel();
              const size_t idx =
                  next_idx.fetch_add(1u, std::memory_order_relaxed);
              if (idx >= tasks.size()) break;
              tvb::ir::AdjointRunner runner(net, plan, tasks[idx].config);
              results[idx] = runner.run_adjoint(
                  tasks[idx].final_state_cotangents,
                  tasks[idx].monitor_cotangents, worker_cancel);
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
#endif

  for (size_t i = 0u; i < tasks.size(); ++i) {
    check_cancel();
    tvb::ir::AdjointRunner runner(net, plan, tasks[i].config);
    results[i] = runner.run_adjoint(tasks[i].final_state_cotangents,
                                    tasks[i].monitor_cotangents,
                                    check_cancel);
  }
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

// ---------------------------------------------------------------------------
// 5. Fused Multi-Seed Adjoint Target Evaluation & Sweep Scoring
// ---------------------------------------------------------------------------

using FitTargetVariant =
    std::variant<tvb::fit::feat::TrajectoryTargetSpec,
                 tvb::fit::feat::FeatureTargetSpec>;

struct FusedAdjointSeedTask {
  std::shared_ptr<const tvb::ir::CompiledNetwork> net;   // optional per-seed override
  std::shared_ptr<const tvb::ir::MonitorPlan> plan;      // optional per-seed override
  tvb::ir::AdjointConfig config;
  std::vector<std::vector<float>> final_state_cotangents;
};

struct FusedAdjointEvalResult {
  double data_loss = 0.0;
  std::vector<double> target_losses;    // mean across seeds, length targets.size()
  std::vector<double> per_seed_losses;  // length tasks.size()
  std::vector<tvb::ir::AdjointResult> seed_results;
};

struct SweepTargetScoreResult {
  int n_sweep = 0;
  int n_targets = 0;
  std::vector<double> data_losses;     // length n_sweep
  std::vector<double> target_losses;   // row-major (n_sweep, n_targets)
  std::vector<size_t> ranking;         // length n_sweep (ascending, non-finite last)
  size_t best_index = 0u;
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

inline FusedAdjointEvalResult run_fused_adjoint_targets(
    std::shared_ptr<const tvb::ir::CompiledNetwork> net,
    std::shared_ptr<const tvb::ir::MonitorPlan> plan,
    const std::vector<FusedAdjointSeedTask> &tasks,
    const std::vector<FitTargetVariant> &targets, bool compute_grad = true,
    const AdjointBatchConfig &batch_cfg = AdjointBatchConfig{},
    const std::atomic<bool> *cancel_flag = nullptr) {
  FusedAdjointEvalResult out_res;
  out_res.target_losses.assign(targets.size(), 0.0);
  if (tasks.empty()) return out_res;
  if (batch_cfg.max_workers < 0) {
    throw std::invalid_argument(
        "run_fused_adjoint_targets: max_workers must be >= 0");
  }

  std::vector<std::shared_ptr<const tvb::ir::CompiledNetwork>> eff_nets(
      tasks.size());
  std::vector<std::shared_ptr<const tvb::ir::MonitorPlan>> eff_plans(
      tasks.size());
  std::shared_ptr<const tvb::ir::MonitorPlan> fallback_base_plan;

  size_t max_worker_bytes = 1u;
  for (size_t i = 0u; i < tasks.size(); ++i) {
    eff_nets[i] = tasks[i].net ? tasks[i].net : net;
    if (!eff_nets[i]) {
      throw std::invalid_argument(
          "run_fused_adjoint_targets: network must not be null");
    }
    if (tasks[i].plan) {
      eff_plans[i] = tasks[i].plan;
    } else if (tasks[i].net && plan) {
      throw std::invalid_argument(
          "run_fused_adjoint_targets: tasks[" + std::to_string(i) +
          "].plan must be provided when overriding tasks[i].net with a non-null base plan");
    } else if (!tasks[i].net && plan) {
      eff_plans[i] = plan;
    } else if (!tasks[i].net) {
      if (!fallback_base_plan) {
        fallback_base_plan = tvb::ir::plan_monitors(eff_nets[i], {});
      }
      eff_plans[i] = fallback_base_plan;
    } else {
      eff_plans[i] = tvb::ir::plan_monitors(eff_nets[i], {});
    }

    const size_t n_mon = eff_plans[i]->monitors.size();
    for (const auto &tgt : targets) {
      optim_detail::validate_fit_target_spec(tgt, n_mon);
    }

    tvb::ir::AdjointConfig probe_cfg = tasks[i].config;
    if (!targets.empty()) probe_cfg.collect_outputs = true;
    const auto est = tvb::ir::AdjointRunner::estimate_memory_bytes(
        eff_nets[i], eff_plans[i], probe_cfg);
    max_worker_bytes = std::max<size_t>(max_worker_bytes, est.total_bytes);
  }

  if (max_worker_bytes > batch_cfg.pool_memory_budget_bytes) {
    throw std::runtime_error(
        "run_fused_adjoint_targets: single worker scratch (" +
        std::to_string(max_worker_bytes) +
        " B) exceeds pool_memory_budget_bytes (" +
        std::to_string(batch_cfg.pool_memory_budget_bytes) + " B)");
  }

#ifndef __EMSCRIPTEN__
  const size_t hw = std::max<size_t>(1u, std::thread::hardware_concurrency());
  const size_t mem_cap =
      std::max<size_t>(1u, batch_cfg.pool_memory_budget_bytes / max_worker_bytes);
  const size_t req = (batch_cfg.max_workers > 0)
                         ? static_cast<size_t>(batch_cfg.max_workers)
                         : hw;
  const size_t n_workers =
      std::max<size_t>(1u, std::min({req, hw, mem_cap, tasks.size()}));
#endif

  auto check_cancel = [cancel_flag]() {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_relaxed)) {
      throw std::runtime_error("run_fused_adjoint_targets: cancelled");
    }
  };

  out_res.per_seed_losses.assign(tasks.size(), 0.0);
  out_res.seed_results.resize(tasks.size());
  std::vector<std::vector<double>> per_seed_tlosses(
      tasks.size(), std::vector<double>(targets.size(), 0.0));

  auto run_one = [&](size_t idx, const auto &cancel_cb) {
    cancel_cb();
    tvb::ir::AdjointConfig eff_cfg = tasks[idx].config;
    if (!targets.empty()) eff_cfg.collect_outputs = true;
    tvb::ir::AdjointRunner runner(eff_nets[idx], eff_plans[idx], eff_cfg);
    const auto &fwd = runner.forward(cancel_cb);

    double seed_loss = 0.0;
    std::vector<std::vector<float>> mon_cotans;
    if (compute_grad) {
      mon_cotans.resize(eff_plans[idx]->monitors.size());
    }
    auto &seed_tl = per_seed_tlosses[idx];
    for (size_t ti = 0u; ti < targets.size(); ++ti) {
      const int mi_i = optim_detail::target_monitor_idx(targets[ti]);
      if (mi_i < 0 || static_cast<size_t>(mi_i) >= fwd.outputs.size()) {
        throw std::runtime_error(
            "run_fused_adjoint_targets: target monitor index out of range of forward outputs");
      }
      const size_t mi = static_cast<size_t>(mi_i);
      const auto &out = fwd.outputs[mi];
      if (out.n_emit < 0 || out.n_voi < 0 || out.n_space < 0 ||
          out.n_modes < 0) {
        throw std::runtime_error(
            "run_fused_adjoint_targets: negative monitor output dimension");
      }
      const std::vector<size_t> dshape = {
          static_cast<size_t>(out.n_emit),
          static_cast<size_t>(out.n_voi),
          static_cast<size_t>(out.n_space),
          static_cast<size_t>(out.n_modes),
      };
      const size_t expected_elems = tvb::fit::feat::detail::checked_shape_size(
          dshape, "run_fused_adjoint_targets: monitor output");
      if (out.data.size() != expected_elems) {
        throw std::runtime_error(
            "run_fused_adjoint_targets: monitor output buffer size mismatch");
      }
      float *cot_ptr = nullptr;
      if (compute_grad) {
        auto &mc = mon_cotans[mi];
        if (mc.empty() && !out.data.empty()) {
          mc.assign(out.data.size(), 0.0f);
        }
        cot_ptr = mc.empty() ? nullptr : mc.data();
      }
      const double tl = optim_detail::eval_fit_target(
          targets[ti], out.times.data(), out.times.size(), out.data.data(),
          dshape, cot_ptr);
      seed_tl[ti] = tl;
      seed_loss += tl;
    }

    tvb::ir::AdjointResult adj_res;
    if (compute_grad) {
      adj_res = runner.backward_from_forward(
          tasks[idx].final_state_cotangents, mon_cotans, cancel_cb);
    } else {
      adj_res = fwd;
    }
    adj_res.loss = seed_loss;
    if (!tasks[idx].config.collect_outputs) {
      adj_res.outputs.clear();
      adj_res.outputs.shrink_to_fit();
    }
    out_res.per_seed_losses[idx] = seed_loss;
    out_res.seed_results[idx] = std::move(adj_res);
  };

#ifndef __EMSCRIPTEN__
  if (n_workers > 1u) {
    std::atomic<size_t> next_idx{0u};
    std::exception_ptr first_exc = nullptr;
    std::atomic<bool> has_exc{false};
    auto worker_cancel = [&]() {
      if (has_exc.load(std::memory_order_relaxed)) {
        throw std::runtime_error(
            "run_fused_adjoint_targets: sibling worker failed");
      }
      check_cancel();
    };
    std::vector<std::thread> threads;
    threads.reserve(n_workers);
    try {
      for (size_t w = 0u; w < n_workers; ++w) {
        threads.emplace_back([&]() {
          try {
            while (!has_exc.load(std::memory_order_relaxed)) {
              check_cancel();
              const size_t idx =
                  next_idx.fetch_add(1u, std::memory_order_relaxed);
              if (idx >= tasks.size()) break;
              run_one(idx, worker_cancel);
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
  } else
#endif
  {
    for (size_t idx = 0u; idx < tasks.size(); ++idx) {
      run_one(idx, check_cancel);
    }
  }

  const double inv_n = 1.0 / static_cast<double>(tasks.size());
  double sum_loss = 0.0;
  for (size_t idx = 0u; idx < tasks.size(); ++idx) {
    sum_loss += out_res.per_seed_losses[idx];
    for (size_t ti = 0u; ti < targets.size(); ++ti) {
      out_res.target_losses[ti] += per_seed_tlosses[idx][ti];
    }
  }
  out_res.data_loss = sum_loss * inv_n;
  for (size_t ti = 0u; ti < targets.size(); ++ti) {
    out_res.target_losses[ti] *= inv_n;
  }
  return out_res;
}

inline SweepTargetScoreResult score_targets_on_sweep(
    const tvb::ir::SweepResult &sweep_result,
    const std::vector<FitTargetVariant> &targets,
    const tvb::ir::MonitorPlan *plan = nullptr, int burn_in_steps = 0,
    int n_steps = 0, int max_workers = 0) {
  if (max_workers < 0) {
    throw std::invalid_argument(
        "score_targets_on_sweep: max_workers must be >= 0");
  }
  if (burn_in_steps < 0) {
    throw std::invalid_argument(
        "score_targets_on_sweep: burn_in_steps must be >= 0");
  }
  const int n_sw = std::min(sweep_result.n_sweep, sweep_result.n_completed);
  if (n_sw <= 0) {
    throw std::invalid_argument(
        "score_targets_on_sweep: empty sweep (n_completed == 0)");
  }

  SweepTargetScoreResult res;
  res.n_sweep = n_sw;
  res.n_targets = static_cast<int>(targets.size());
  res.data_losses.assign(static_cast<size_t>(n_sw), 0.0);
  res.target_losses.assign(
      tvb::detail::checked_mul(static_cast<size_t>(n_sw), targets.size(),
                               "score_targets_on_sweep: target_losses"),
      0.0);
  res.ranking.resize(static_cast<size_t>(n_sw));
  std::iota(res.ranking.begin(), res.ranking.end(), size_t{0});

  if (targets.empty()) {
    for (size_t ri = 0u; ri < static_cast<size_t>(n_sw); ++ri) {
      if (ri < sweep_result.had_non_finite.size() &&
          sweep_result.had_non_finite[ri] != 0u) {
        res.data_losses[ri] = std::numeric_limits<double>::infinity();
      }
    }
  } else {
    const size_t n_mon = sweep_result.monitor_outputs.size();
    struct MonSliceInfo {
      bool used = false;
      size_t e_start = 0u;
      size_t n_emit_post = 0u;
      size_t sample_elems = 0u;
      size_t row_elems = 0u;
      const double *times_ptr = nullptr;
      size_t n_times = 0u;
      std::vector<size_t> dshape;
    };
    std::vector<MonSliceInfo> mon_info(n_mon);

    for (const auto &tgt : targets) {
      optim_detail::validate_fit_target_spec(tgt, n_mon);
      const size_t mi =
          static_cast<size_t>(optim_detail::target_monitor_idx(tgt));
      if (mon_info[mi].used) continue;
      const auto &mo = sweep_result.monitor_outputs[mi];
      if (!mo.retained || (mo.n_emit > 0 && mo.data.empty())) {
        throw std::invalid_argument(
            "score_targets_on_sweep: monitor trace not retained for monitor " +
            std::to_string(mi));
      }
      if (mo.n_sweep < n_sw || mo.n_emit < 0 || mo.n_voi <= 0 ||
          mo.n_space <= 0 || mo.n_modes <= 0) {
        throw std::invalid_argument(
            "score_targets_on_sweep: invalid SweepMonitorOutput shape");
      }
      if (plan != nullptr) {
        if (mi >= plan->monitors.size()) {
          throw std::invalid_argument(
              "score_targets_on_sweep: monitor index out of range of MonitorPlan");
        }
        const auto &cm = plan->monitors[mi];
        if (mo.n_voi != cm.n_voi || mo.n_space != cm.n_space ||
            mo.n_modes != cm.n_out_modes) {
          throw std::invalid_argument(
              "score_targets_on_sweep: SweepMonitorOutput shape does not match MonitorPlan for monitor " +
              std::to_string(mi));
        }
      }
      const size_t sample_elems = tvb::detail::checked_mul(
          tvb::detail::checked_mul(static_cast<size_t>(mo.n_voi),
                                   static_cast<size_t>(mo.n_space),
                                   "score_targets_on_sweep: sample_elems"),
          static_cast<size_t>(mo.n_modes),
          "score_targets_on_sweep: sample_elems");
      const size_t row_elems = tvb::detail::checked_mul(
          static_cast<size_t>(mo.n_emit), sample_elems,
          "score_targets_on_sweep: row_elems");
      const size_t min_data_elems = tvb::detail::checked_mul(
          static_cast<size_t>(n_sw), row_elems,
          "score_targets_on_sweep: data buffer size");
      if (mo.data.size() < min_data_elems) {
        throw std::invalid_argument(
            "score_targets_on_sweep: SweepMonitorOutput data buffer truncated");
      }

      size_t e_start = 0u;
      if (burn_in_steps > 0 && mo.n_emit > 0) {
        if (plan == nullptr || mi >= plan->monitors.size()) {
          throw std::invalid_argument(
              "score_targets_on_sweep: burn_in_steps > 0 requires valid MonitorPlan");
        }
        const auto &cm = plan->monitors[mi];
        const uint64_t pticks =
            (cm.kind == tvb::ir::MonitorKind::BalloonWindkessel)
                ? (static_cast<uint64_t>(std::max<uint32_t>(1u, cm.cadence_K)) *
                   static_cast<uint64_t>(std::max(1, cm.bw_drive_steps)) *
                   static_cast<uint64_t>(std::max(1, cm.bw_bold_steps)))
                : (static_cast<uint64_t>(std::max<uint32_t>(1u, cm.cadence_K)) *
                   static_cast<uint64_t>(std::max(1, cm.istep)));
        e_start = static_cast<size_t>(mo.n_emit);
        for (int e = 0; e < mo.n_emit; ++e) {
          uint64_t cs = static_cast<uint64_t>(e + 1) * pticks;
          if (cm.flush_partial_tail && n_steps > 0) {
            cs = std::min<uint64_t>(cs, static_cast<uint64_t>(n_steps));
          }
          if (cs > static_cast<uint64_t>(burn_in_steps)) {
            e_start = static_cast<size_t>(e);
            break;
          }
        }
      }
      const size_t n_emit_post =
          static_cast<size_t>(mo.n_emit) - e_start;
      const bool has_t =
          (!mo.times.empty() &&
           mo.times.size() == static_cast<size_t>(mo.n_emit));

      mon_info[mi].used = true;
      mon_info[mi].e_start = e_start;
      mon_info[mi].n_emit_post = n_emit_post;
      mon_info[mi].sample_elems = sample_elems;
      mon_info[mi].row_elems = row_elems;
      mon_info[mi].times_ptr = has_t ? (mo.times.data() + e_start) : nullptr;
      mon_info[mi].n_times = has_t ? n_emit_post : 0u;
      mon_info[mi].dshape = {
          n_emit_post,
          static_cast<size_t>(mo.n_voi),
          static_cast<size_t>(mo.n_space),
          static_cast<size_t>(mo.n_modes),
      };
    }

    auto score_row = [&](size_t ri) {
      if (ri < sweep_result.had_non_finite.size() &&
          sweep_result.had_non_finite[ri] != 0u) {
        res.data_losses[ri] = std::numeric_limits<double>::infinity();
        for (size_t ti = 0u; ti < targets.size(); ++ti) {
          res.target_losses[ri * targets.size() + ti] =
              std::numeric_limits<double>::infinity();
        }
        return;
      }
      double row_sum = 0.0;
      for (size_t ti = 0u; ti < targets.size(); ++ti) {
        const size_t mi =
            static_cast<size_t>(optim_detail::target_monitor_idx(targets[ti]));
        const auto &mo = sweep_result.monitor_outputs[mi];
        const auto &info = mon_info[mi];
        const float *row_ptr = mo.data.data() + ri * info.row_elems +
                               info.e_start * info.sample_elems;
        const double tl = optim_detail::eval_fit_target(
            targets[ti], info.times_ptr, info.n_times, row_ptr, info.dshape,
            nullptr);
        res.target_losses[ri * targets.size() + ti] = tl;
        row_sum += tl;
      }
      res.data_losses[ri] = row_sum;
    };

#ifndef __EMSCRIPTEN__
    const size_t hw = std::max<size_t>(1u, std::thread::hardware_concurrency());
    const size_t req =
        (max_workers > 0) ? static_cast<size_t>(max_workers) : hw;
    const size_t n_workers =
        std::max<size_t>(1u, std::min({req, hw, static_cast<size_t>(n_sw)}));

    if (n_workers > 1u) {
      std::atomic<size_t> next_ri{0u};
      std::exception_ptr first_exc = nullptr;
      std::atomic<bool> has_exc{false};
      std::vector<std::thread> threads;
      threads.reserve(n_workers);
      try {
        for (size_t w = 0u; w < n_workers; ++w) {
          threads.emplace_back([&]() {
            try {
              while (!has_exc.load(std::memory_order_relaxed)) {
                const size_t ri =
                    next_ri.fetch_add(1u, std::memory_order_relaxed);
                if (ri >= static_cast<size_t>(n_sw)) break;
                score_row(ri);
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
    } else
#endif
    {
      for (size_t ri = 0u; ri < static_cast<size_t>(n_sw); ++ri) {
        score_row(ri);
      }
    }
  }

  std::stable_sort(res.ranking.begin(), res.ranking.end(),
                   [&](size_t a, size_t b) {
                     const double la = std::isfinite(res.data_losses[a])
                                           ? res.data_losses[a]
                                           : std::numeric_limits<double>::infinity();
                     const double lb = std::isfinite(res.data_losses[b])
                                           ? res.data_losses[b]
                                           : std::numeric_limits<double>::infinity();
                     return la < lb;
                   });
  res.best_index = res.ranking[0];
  res.best_loss = res.data_losses[res.best_index];
  return res;
}

}  // namespace tvb::fit::optim
