// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#include "tvb/core/errors.hpp"
#include "tvb/core/thread_pool.hpp"
#include "tvb/fit/tvb_adjoint.hpp"
#include "tvb/fit/tvb_features_ad.hpp"
#include "tvb/fit/tvb_fit_posterior.hpp"
#include "tvb/fit/tvb_fit_targets.hpp"
#include "tvb/fit/tvb_optim.hpp"
#include "tvb/fit/tvb_priors.hpp"
#include "tvb/fit/tvb_shooting_posterior.hpp"
#include "tvb/fit/tvb_stan_laplace.hpp"
#include "tvb/fit/tvb_stan_model.hpp"
#include "tvb/fit/tvb_stan_nuts.hpp"
#include "tvb/fit/tvb_stan_pathfinder.hpp"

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

namespace tvb::fit {

uint32_t fit_abi_version() noexcept {
  return ::tvb::ir::kIrVersion;
}

}  // namespace tvb::fit

namespace tvb::fit::optim {

double sigmoid_stable(double z) {
  if (z >= 0.0) {
    return 1.0 / (1.0 + std::exp(-z));
  }
  const double e = std::exp(z);
  return e / (1.0 + e);
}

double softplus_stable(double z) {
  if (z > 30.0) return z;
  if (z < -30.0) return std::exp(z);
  return std::log1p(std::exp(z));
}

double inv_softplus_stable(double y) {
  if (y <= 0.0) throw std::invalid_argument("inv_softplus requires y > 0");
  if (y > 30.0) return y;
  return std::log(std::expm1(y));
}

void bijector_forward_vec(const double *z, const BijectorSpec *specs,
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

void bijector_inverse_vec(const double *theta, const BijectorSpec *specs,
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

double bijector_log_abs_det_jac_and_grad(const double *z,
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

void stick_breaking_simplex_forward(const double *u, size_t K,
                                           double *theta_out,
                                           double *z_stick_out) {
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

void stick_breaking_simplex_inverse(const double *theta, size_t K,
                                           double *u_out,
                                           double eps) {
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

void stick_breaking_simplex_vjp(const double *theta,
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

double stick_breaking_simplex_log_abs_det_jac_and_grad(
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

PriorGradResult gaussian_prior_nll_grad(const double *x,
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

PriorGradResult laplace_prior_nll_grad(const double *x,
                                              const double *mu,
                                              const double *scale, size_t n,
                                              double eps) {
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

PriorGradResult graph_laplacian_prior_nll_grad(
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

PriorGradResult regularized_horseshoe_collapsed_nll_grad(
    const double *x, size_t n, double tau, double c_slab, double alpha) {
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

HorseshoeJointResult regularized_horseshoe_joint_nll_grad(
    const double *delta_w, const double *log_lambda, size_t n, double log_tau,
    double log_c, double scale_0, double slab_df,
    double slab_scale, double eps_scale) {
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

std::vector<tvb::ir::AdjointResult> run_adjoint_batch(
    std::shared_ptr<const tvb::ir::CompiledNetwork> net,
    std::shared_ptr<const tvb::ir::MonitorPlan> plan,
    const std::vector<AdjointBatchTask> &tasks,
    const AdjointBatchConfig &batch_cfg,
    const std::atomic<bool> *cancel_flag) {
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
      throw tvb::CancelledError("run_adjoint_batch: cancelled");
    }
  };

  const size_t hw = static_cast<size_t>(tvb::core::ThreadPool::global_default().num_threads());
  const size_t mem_cap =
      std::max<size_t>(1u, batch_cfg.pool_memory_budget_bytes / max_worker_bytes);
  const size_t req = (batch_cfg.max_workers > 0)
                         ? static_cast<size_t>(batch_cfg.max_workers)
                         : hw;
  const size_t n_workers = std::max<size_t>(
      1u, std::min({req, hw, mem_cap, tasks.size()}));

  if (n_workers > 1u) {
    tvb::core::ThreadPool::global_default().parallel_for(
        static_cast<int64_t>(tasks.size()), static_cast<int>(n_workers),
        [&](int64_t idx_i) {
          const size_t idx = static_cast<size_t>(idx_i);
          check_cancel();
          tvb::ir::AdjointRunner runner(net, plan, tasks[idx].config);
          results[idx] = runner.run_adjoint(
              tasks[idx].final_state_cotangents,
              tasks[idx].monitor_cotangents, check_cancel);
        });
    return results;
  }

  for (size_t i = 0u; i < tasks.size(); ++i) {
    check_cancel();
    tvb::ir::AdjointRunner runner(net, plan, tasks[i].config);
    results[i] = runner.run_adjoint(tasks[i].final_state_cotangents,
                                    tasks[i].monitor_cotangents,
                                    check_cancel);
  }
  return results;
}

FusedAdjointEvalResult run_fused_adjoint_targets(
    std::shared_ptr<const tvb::ir::CompiledNetwork> net,
    std::shared_ptr<const tvb::ir::MonitorPlan> plan,
    const std::vector<FusedAdjointSeedTask> &tasks,
    const std::vector<FitTargetVariant> &targets, bool compute_grad,
    const AdjointBatchConfig &batch_cfg,
    const std::atomic<bool> *cancel_flag) {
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

  const size_t hw = static_cast<size_t>(tvb::core::ThreadPool::global_default().num_threads());
  const size_t mem_cap =
      std::max<size_t>(1u, batch_cfg.pool_memory_budget_bytes / max_worker_bytes);
  const size_t req = (batch_cfg.max_workers > 0)
                         ? static_cast<size_t>(batch_cfg.max_workers)
                         : hw;
  const size_t n_workers =
      std::max<size_t>(1u, std::min({req, hw, mem_cap, tasks.size()}));

  auto check_cancel = [cancel_flag]() {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_relaxed)) {
      throw tvb::CancelledError("run_fused_adjoint_targets: cancelled");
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

  if (n_workers > 1u) {
    tvb::core::ThreadPool::global_default().parallel_for(
        static_cast<int64_t>(tasks.size()), static_cast<int>(n_workers),
        [&](int64_t idx_i) { run_one(static_cast<size_t>(idx_i), check_cancel); });
  } else {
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

SweepTargetScoreResult score_targets_on_sweep(
    const tvb::ir::SweepResult &sweep_result,
    const std::vector<FitTargetVariant> &targets,
    const tvb::ir::MonitorPlan *plan, int burn_in_steps,
    int n_steps, int max_workers) {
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

    const size_t hw = static_cast<size_t>(tvb::core::ThreadPool::global_default().num_threads());
    const size_t req =
        (max_workers > 0) ? static_cast<size_t>(max_workers) : hw;
    const size_t n_workers =
        std::max<size_t>(1u, std::min({req, hw, static_cast<size_t>(n_sw)}));

    if (n_workers > 1u) {
      tvb::core::ThreadPool::global_default().parallel_for(
          static_cast<int64_t>(n_sw), static_cast<int>(n_workers),
          [&](int64_t ri_i) { score_row(static_cast<size_t>(ri_i)); });
    } else {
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
    tvb::ir::AdjointResult &adj_res_out) {
  auto check_cancel = [&]() {
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
      throw tvb::CancelledError("run_fused_adjoint_targets: cancelled");
    }
  };
  check_cancel();

  const size_t n_tgt = targets.size();
  tgt_losses_out.assign(n_tgt, 0.0);
  tvb::ir::AdjointConfig eff_cfg = task.config;
  if (!targets.empty()) eff_cfg.collect_outputs = true;
  if (!runner_slot || runner_slot->base_network().get() != net.get() ||
      runner_slot->base_plan().get() != plan.get()) {
    runner_slot = std::make_unique<tvb::ir::AdjointRunner>(net, plan, eff_cfg);
  } else {
    runner_slot->reset_with_config(eff_cfg);
  }

  tvb::ir::AdjointResult fwd = runner_slot->forward(check_cancel);
  const size_t n_mon = fwd.outputs.size();
  std::vector<std::vector<float>> mon_cots(n_mon);
  if (compute_grad) {
    for (size_t mi = 0u; mi < n_mon; ++mi) {
      mon_cots[mi].assign(fwd.outputs[mi].data.size(), 0.0f);
    }
  }

  double seed_loss = 0.0;
  for (size_t ti = 0u; ti < n_tgt; ++ti) {
    const FitTargetVariant &tgt = targets[ti];
    const int mi_i = target_monitor_idx(tgt);
    if (mi_i < 0 || static_cast<size_t>(mi_i) >= n_mon) {
      throw std::out_of_range(
          "run_fused_adjoint_targets: target monitor index out of range of forward outputs");
    }
    const size_t mi = static_cast<size_t>(mi_i);
    const auto &mo = fwd.outputs[mi];
    if (mo.n_emit < 0 || mo.n_voi < 0 || mo.n_space < 0 || mo.n_modes < 1) {
      throw std::invalid_argument(
          "run_fused_adjoint_targets: negative monitor output dimension");
    }
    const std::vector<size_t> dshape = {
        static_cast<size_t>(mo.n_emit),
        static_cast<size_t>(mo.n_voi),
        static_cast<size_t>(mo.n_space),
        static_cast<size_t>(mo.n_modes),
    };
    const size_t expected_elems = tvb::fit::feat::detail::checked_shape_size(
        dshape, "run_fused_adjoint_targets: monitor output");
    if (mo.data.size() != expected_elems) {
      throw std::invalid_argument(
          "run_fused_adjoint_targets: monitor output buffer size mismatch");
    }
    float *cot_ptr = compute_grad ? mon_cots[mi].data() : nullptr;
    const double l = eval_fit_target(
        tgt, mo.times.data(), mo.times.size(), mo.data.data(), dshape, cot_ptr);
    tgt_losses_out[ti] = l;
    seed_loss += l;
  }
  seed_loss_out = seed_loss;

  if (compute_grad) {
    adj_res_out = runner_slot->backward_from_forward(
        task.final_state_cotangents, mon_cots, check_cancel);
  } else {
    adj_res_out = std::move(fwd);
  }
  adj_res_out.loss = seed_loss;
  if (!task.config.collect_outputs) {
    adj_res_out.outputs.clear();
    adj_res_out.outputs.shrink_to_fit();
  }
}

}  // namespace optim_detail

CppAdamW::CppAdamW(std::vector<double> initial_z, double lr, double beta1,
           double beta2, double eps, double weight_decay,
           double max_grad_norm, uint64_t warmup_steps,
           uint64_t total_steps) : z_(std::move(initial_z)),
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

void CppAdamW::set_params(const std::vector<double> &z) {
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

void CppAdamW::freeze(const std::vector<size_t> &indices) {
    for (size_t idx : indices) {
      if (idx >= frozen_.size()) {
        throw std::out_of_range("CppAdamW::freeze index out of range");
      }
      frozen_[idx] = 1u;
    }
  }

void CppAdamW::unfreeze(const std::vector<size_t> &indices) {
    for (size_t idx : indices) {
      if (idx >= frozen_.size()) {
        throw std::out_of_range("CppAdamW::unfreeze index out of range");
      }
      frozen_[idx] = 0u;
    }
  }

std::pair<double, double> CppAdamW::step_raw(const double *grad, size_t len) {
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

double CppAdamW::compute_lr(uint64_t t) const {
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

FusedAdjointRunnerPool::FusedAdjointRunnerPool(
      std::vector<std::shared_ptr<const tvb::ir::CompiledNetwork>> nets,
      std::vector<std::shared_ptr<const tvb::ir::MonitorPlan>> plans,
      size_t n_workers)
    : nets_(std::move(nets)),
      plans_(std::move(plans)),
      max_workers_(std::max<size_t>(1u, n_workers)) {
    if (nets_.size() != plans_.size()) {
      throw std::invalid_argument(
          "FusedAdjointRunnerPool: nets and plans size mismatch");
    }
    runners_.resize(nets_.size());
    prev_runner_reallocs_.assign(nets_.size(), 0u);
  }

uint64_t FusedAdjointRunnerPool::total_workspace_reallocs() const noexcept {
    return cached_reallocs_.load(std::memory_order_acquire);
  }

void FusedAdjointRunnerPool::eval_shared_targets(
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<FitTargetVariant> &targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      FusedAdjointEvalResult &out) {
    if (tasks.size() != runners_.size()) {
      throw std::invalid_argument(
          "FusedAdjointRunnerPool::eval_shared_targets: task count mismatch");
    }
    eval_impl(tasks, &targets, nullptr, compute_grad, cancel_flag, out);
  }

void FusedAdjointRunnerPool::eval_per_task_targets(
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<std::vector<FitTargetVariant>> &per_task_targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      FusedAdjointEvalResult &out) {
    if (tasks.size() != runners_.size() ||
        per_task_targets.size() != runners_.size()) {
      throw std::invalid_argument(
          "FusedAdjointRunnerPool::eval_per_task_targets: count mismatch");
    }
    eval_impl(tasks, nullptr, &per_task_targets, compute_grad, cancel_flag,
              out);
  }

void FusedAdjointRunnerPool::run_task_idx(
      size_t i,
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<FitTargetVariant> *shared_targets,
      const std::vector<std::vector<FitTargetVariant>> *per_task_targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      std::vector<std::vector<double>> &tgt_mat,
      FusedAdjointEvalResult &out) {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_relaxed)) {
      throw tvb::CancelledError("run_fused_adjoint_targets: cancelled");
    }
    const auto &tgts = (shared_targets != nullptr)
                           ? *shared_targets
                           : (*per_task_targets)[i];
    const auto &net_i = tasks[i].net ? tasks[i].net : nets_[i];
    const auto &plan_i = tasks[i].plan ? tasks[i].plan : plans_[i];
    const tvb::ir::AdjointRunner *prev_ptr = runners_[i].get();
    const uint64_t prev_cnt = prev_runner_reallocs_[i];
    struct ReallocGuard {
      FusedAdjointRunnerPool *self;
      size_t idx;
      const tvb::ir::AdjointRunner *prev_p;
      uint64_t prev_c;
      ~ReallocGuard() {
        const tvb::ir::AdjointRunner *cur = self->runners_[idx].get();
        if (cur != nullptr) {
          const uint64_t base = (cur == prev_p) ? prev_c : 0u;
          const uint64_t now = cur->workspace_realloc_count();
          if (now > base) {
            self->cached_reallocs_.fetch_add(now - base,
                                             std::memory_order_relaxed);
          }
          self->prev_runner_reallocs_[idx] = now;
        }
      }
    } realloc_guard{this, i, prev_ptr, prev_cnt};
    optim_detail::run_single_task_with_runner(
        runners_[i], net_i, plan_i, tasks[i], tgts, compute_grad,
        cancel_flag, out.per_seed_losses[i], tgt_mat[i],
        out.seed_results[i]);
  }

void FusedAdjointRunnerPool::eval_impl(
      const std::vector<FusedAdjointSeedTask> &tasks,
      const std::vector<FitTargetVariant> *shared_targets,
      const std::vector<std::vector<FitTargetVariant>> *per_task_targets,
      bool compute_grad,
      const std::atomic<bool> *cancel_flag,
      FusedAdjointEvalResult &out) {
    const size_t n_tasks = tasks.size();
    out.per_seed_losses.assign(n_tasks, 0.0);
    out.seed_results.resize(n_tasks);
    job_tgt_mat_.resize(n_tasks);

    const size_t eff_workers = std::min(max_workers_, n_tasks);
    if (eff_workers > 1u && n_tasks > 1u) {
      tvb::core::ThreadPool::global_default().parallel_for(
          static_cast<int64_t>(n_tasks), static_cast<int>(eff_workers),
          [&](int64_t i) {
            run_task_idx(static_cast<size_t>(i), tasks, shared_targets,
                         per_task_targets, compute_grad, cancel_flag,
                         job_tgt_mat_, out);
          });
    } else {
      for (size_t i = 0u; i < n_tasks; ++i) {
        run_task_idx(i, tasks, shared_targets, per_task_targets, compute_grad,
                     cancel_flag, job_tgt_mat_, out);
      }
    }

    if (shared_targets != nullptr) {
      const size_t n_tgt = shared_targets->size();
      out.target_losses.assign(n_tgt, 0.0);
      double total = 0.0;
      const double inv_n = n_tasks > 0u ? (1.0 / static_cast<double>(n_tasks)) : 0.0;
      for (size_t i = 0u; i < n_tasks; ++i) {
        total += out.per_seed_losses[i];
        for (size_t ti = 0u; ti < n_tgt; ++ti) {
          out.target_losses[ti] += job_tgt_mat_[i][ti];
        }
      }
      out.data_loss = total * inv_n;
      for (size_t ti = 0u; ti < n_tgt; ++ti) {
        out.target_losses[ti] *= inv_n;
      }
    } else {
      out.target_losses.clear();
      double total = 0.0;
      for (double v : out.per_seed_losses) total += v;
      out.data_loss = total;
    }
  }

}  // namespace tvb::fit::optim
