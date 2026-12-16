#pragma once
// -*- coding: utf-8 -*-
//
// Pure C++17 Stan-Derived Adaptive Multinomial NUTS Hamiltonian Monte Carlo
// (Betancourt 2017; Hoffman & Gelman 2014) with UnitE/DiagE/DenseE Metrics,
// Nesterov Dual-Averaging Stepsize Adaptation, Three-Stage Windowed Metric
// Adaptation, Welford Estimators, E-BFMI, and Split-Rhat / Rank-Normalized ESS.
//
// Adapted from stan-dev/stan and stan-dev/math (BSD-3-Clause):
//   - src/stan/mcmc/hmc/base_hmc.hpp
//   - src/stan/mcmc/hmc/integrators/expl_leapfrog.hpp
//   - src/stan/mcmc/hmc/hamiltonians/{unit_e,diag_e,dense_e}_metric.hpp
//   - src/stan/mcmc/hmc/nuts/{base_nuts,adapt_*_e_nuts}.hpp
//   - src/stan/mcmc/{stepsize,windowed,var,covar}_adaptation.hpp
//   - stan/math/prim/fun/welford_{var,covar}_estimator.hpp
// See third_party/stan/THIRD_PARTY_LICENSES.md for full provenance and terms.
//
// Zero Python / nanobind / Eigen / Boost / TBB dependencies; WASM32-safe.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_infer.hpp"
#include "tvb_linalg.hpp"
#include "tvb_stan_model.hpp"

namespace tvb::fit::bayes {

enum class MetricKind : int {
  UnitE = 0,
  DiagE = 1,
  DenseE = 2,
};

struct NutsConfig {
  int num_chains = 4;
  int num_warmup = 1000;
  int num_samples = 1000;
  int thin = 1;
  bool save_warmup = false;
  MetricKind metric = MetricKind::DenseE;
  bool adapt_engaged = true;
  double adapt_delta = 0.8;
  double adapt_gamma = 0.05;
  double adapt_kappa = 0.75;
  double adapt_t0 = 10.0;
  int init_buffer = 75;
  int term_buffer = 50;
  int window = 25;
  double stepsize = 1.0;
  double stepsize_jitter = 0.0;
  int max_treedepth = 10;
  double max_deltaH = 1000.0;
  double init_radius = 2.0;
  int init_max_tries = 100;
  int n_threads = 0;
  uint64_t seed = 0u;
  uint64_t id_offset = 1u;
  double diag_jitter = 1e-8;
};

struct NutsResult {
  int dim = 0;
  int num_chains = 0;
  int num_warmup_saved = 0;
  int num_samples = 0;
  int total_draws_per_chain = 0;
  MetricKind metric = MetricKind::DenseE;

  // Row-major [num_chains, total_draws_per_chain, dim].
  std::vector<double> draws;
  // Row-major [num_chains, total_draws_per_chain].
  std::vector<double> log_prob;
  std::vector<double> accept_stat;
  std::vector<double> stepsize_trace;
  std::vector<int32_t> treedepth;
  std::vector<int32_t> n_leapfrog;
  std::vector<uint8_t> divergent;
  std::vector<double> energy;

  // Per-chain final adapted stepsize [num_chains].
  std::vector<double> adapted_stepsize;
  // Final inverse mass matrix per chain:
  //   UnitE: empty, DiagE: [num_chains * dim], DenseE: [num_chains * dim * dim].
  std::vector<double> inv_metric;

  // Per-chain post-warmup diagnostics [num_chains].
  std::vector<double> ebfmi;
  std::vector<int64_t> n_divergent;
  std::vector<int64_t> n_max_treedepth;

  // Multi-chain post-warmup convergence diagnostics [dim].
  std::vector<double> rhat;
  std::vector<double> ess_bulk;
  std::vector<double> ess_tail;
};

namespace nuts_detail {

inline double dot_vec(const double *a, const double *b, int D) {
  double s = 0.0;
  for (int i = 0; i < D; ++i) s += a[i] * b[i];
  return s;
}

inline double log_sum_exp_pair(double a, double b) {
  if (a == -std::numeric_limits<double>::infinity()) return b;
  if (b == -std::numeric_limits<double>::infinity()) return a;
  if (a > b) return a + std::log1p(std::exp(b - a));
  return b + std::log1p(std::exp(a - b));
}

inline void check_cancelled(const std::atomic<bool> *cancel_flag,
                            const std::atomic<bool> *stop_flag = nullptr) {
  if ((cancel_flag != nullptr &&
       cancel_flag->load(std::memory_order_relaxed)) ||
      (stop_flag != nullptr &&
       stop_flag->load(std::memory_order_relaxed))) {
    throw CancelledError("run_nuts: cancelled");
  }
}

struct HmcPoint {
  std::vector<double> q;
  std::vector<double> p;
  double V = 0.0;           // Potential energy: -log_prob(q).
  std::vector<double> g;    // Potential gradient: -grad log_prob(q).

  explicit HmcPoint(int D = 0)
      : q(static_cast<size_t>(D), 0.0),
        p(static_cast<size_t>(D), 0.0),
        g(static_cast<size_t>(D), 0.0) {}
};

inline void copy_hmc_point(const HmcPoint &src, HmcPoint &dst) {
  std::copy(src.q.begin(), src.q.end(), dst.q.begin());
  std::copy(src.p.begin(), src.p.end(), dst.p.begin());
  dst.V = src.V;
  std::copy(src.g.begin(), src.g.end(), dst.g.begin());
}

// Euclidean kinetic energy metric covering UnitE, DiagE, and DenseE.
class EuclideanMetric {
 public:
  EuclideanMetric(int D, MetricKind kind, double diag_jitter)
      : D_(D), kind_(kind), diag_jitter_(diag_jitter) {
    if (kind_ == MetricKind::DiagE) {
      inv_diag_.assign(static_cast<size_t>(D_), 1.0);
      inv_sqrt_diag_.assign(static_cast<size_t>(D_), 1.0);
    } else if (kind_ == MetricKind::DenseE) {
      inv_dense_.assign(static_cast<size_t>(D_) * D_, 0.0);
      chol_lower_.assign(static_cast<size_t>(D_) * D_, 0.0);
      chol_upper_.assign(static_cast<size_t>(D_) * D_, 0.0);
      for (int i = 0; i < D_; ++i) {
        inv_dense_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_lower_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_upper_[static_cast<size_t>(i) * D_ + i] = 1.0;
      }
    }
    tmp_p_.assign(static_cast<size_t>(D_), 0.0);
  }

  MetricKind kind() const noexcept { return kind_; }
  int dim() const noexcept { return D_; }

  void set_diag_metric(const double *inv_m) {
    if (kind_ != MetricKind::DiagE) return;
    for (int i = 0; i < D_; ++i) {
      double v = inv_m[i];
      if (!std::isfinite(v) || !(v > 0.0)) v = 1.0;
      v = std::max(v, diag_jitter_);
      inv_diag_[static_cast<size_t>(i)] = v;
      inv_sqrt_diag_[static_cast<size_t>(i)] = 1.0 / std::sqrt(v);
    }
  }

  void set_dense_metric(const double *inv_m) {
    if (kind_ == MetricKind::DiagE) {
      std::vector<double> diag(static_cast<size_t>(D_));
      for (int i = 0; i < D_; ++i) {
        diag[static_cast<size_t>(i)] = inv_m[static_cast<size_t>(i) * D_ + i];
      }
      set_diag_metric(diag.data());
      return;
    }
    if (kind_ != MetricKind::DenseE) return;
    const size_t dd = static_cast<size_t>(D_) * D_;
    std::vector<double> sym(dd);
    bool finite_ok = true;
    for (int i = 0; i < D_; ++i) {
      for (int j = i; j < D_; ++j) {
        double v = 0.5 * (inv_m[static_cast<size_t>(i) * D_ + j] +
                          inv_m[static_cast<size_t>(j) * D_ + i]);
        if (!std::isfinite(v)) {
          finite_ok = false;
          break;
        }
        if (i == j) v = std::max(v, diag_jitter_);
        sym[static_cast<size_t>(i) * D_ + j] = v;
        sym[static_cast<size_t>(j) * D_ + i] = v;
      }
      if (!finite_ok) break;
    }
    if (!finite_ok || !tvb::cde::linalg::llt_cholesky_regularized(
                          D_, sym.data(), chol_lower_.data())) {
      std::fill(inv_dense_.begin(), inv_dense_.end(), 0.0);
      std::fill(chol_lower_.begin(), chol_lower_.end(), 0.0);
      std::fill(chol_upper_.begin(), chol_upper_.end(), 0.0);
      for (int i = 0; i < D_; ++i) {
        inv_dense_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_lower_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_upper_[static_cast<size_t>(i) * D_ + i] = 1.0;
      }
      return;
    }
    inv_dense_ = std::move(sym);
    // Keep effective inv_dense = L * L^T if Cholesky jitter was added.
    for (int i = 0; i < D_; ++i) {
      for (int j = 0; j < D_; ++j) {
        chol_upper_[static_cast<size_t>(j) * D_ + i] =
            chol_lower_[static_cast<size_t>(i) * D_ + j];
      }
    }
    tvb::cde::linalg::gemm_nt(D_, D_, D_, chol_lower_.data(), D_,
                              chol_lower_.data(), D_, inv_dense_.data(), D_);
  }

  // Sample p ~ N(0, M) where M = inv_metric^{-1}.
  void sample_p(PhiloxStream &rng, std::vector<double> &p) {
    if (kind_ == MetricKind::UnitE) {
      for (int i = 0; i < D_; ++i) {
        p[static_cast<size_t>(i)] = rng.standard_normal();
      }
    } else if (kind_ == MetricKind::DiagE) {
      for (int i = 0; i < D_; ++i) {
        p[static_cast<size_t>(i)] =
            inv_sqrt_diag_[static_cast<size_t>(i)] * rng.standard_normal();
      }
    } else {
      for (int i = 0; i < D_; ++i) {
        tmp_p_[static_cast<size_t>(i)] = rng.standard_normal();
      }
      // Solve L^T * p = z so Cov(p) = L^{-T} L^{-1} = (L L^T)^{-1} = M.
      tvb::cde::linalg::trsv_upper(D_, chol_upper_.data(), D_, tmp_p_.data(),
                                   p.data());
    }
  }

  // Kinetic energy T(p) = 0.5 * p^T * M^{-1} * p.
  double T(const std::vector<double> &p) const {
    if (kind_ == MetricKind::UnitE) {
      return 0.5 * dot_vec(p.data(), p.data(), D_);
    } else if (kind_ == MetricKind::DiagE) {
      double acc = 0.0;
      for (int i = 0; i < D_; ++i) {
        const double pi = p[static_cast<size_t>(i)];
        acc += pi * inv_diag_[static_cast<size_t>(i)] * pi;
      }
      return 0.5 * acc;
    } else {
      // w = L^T * p -> ||w||^2 = p^T * (L L^T) * p = p^T * M^{-1} * p.
      double acc = 0.0;
      for (int i = 0; i < D_; ++i) {
        double wi = 0.0;
        const double *row = chol_upper_.data() + static_cast<size_t>(i) * D_;
        for (int j = i; j < D_; ++j) {
          wi += row[j] * p[static_cast<size_t>(j)];
        }
        acc += wi * wi;
      }
      return 0.5 * acc;
    }
  }

  // Sharp momentum: dtau/dp = M^{-1} * p.
  void dtau_dp(const std::vector<double> &p, std::vector<double> &out) const {
    if (kind_ == MetricKind::UnitE) {
      std::copy(p.begin(), p.end(), out.begin());
    } else if (kind_ == MetricKind::DiagE) {
      for (int i = 0; i < D_; ++i) {
        out[static_cast<size_t>(i)] =
            inv_diag_[static_cast<size_t>(i)] * p[static_cast<size_t>(i)];
      }
    } else {
      for (int i = 0; i < D_; ++i) {
        const double *row = inv_dense_.data() + static_cast<size_t>(i) * D_;
        out[static_cast<size_t>(i)] = dot_vec(row, p.data(), D_);
      }
    }
  }

  // dq += eps * M^{-1} * p.
  void advance_q(std::vector<double> &q, const std::vector<double> &p,
                 double eps) const {
    if (kind_ == MetricKind::UnitE) {
      for (int i = 0; i < D_; ++i) {
        q[static_cast<size_t>(i)] += eps * p[static_cast<size_t>(i)];
      }
    } else if (kind_ == MetricKind::DiagE) {
      for (int i = 0; i < D_; ++i) {
        q[static_cast<size_t>(i)] +=
            eps * inv_diag_[static_cast<size_t>(i)] *
            p[static_cast<size_t>(i)];
      }
    } else {
      for (int i = 0; i < D_; ++i) {
        const double *row = inv_dense_.data() + static_cast<size_t>(i) * D_;
        q[static_cast<size_t>(i)] += eps * dot_vec(row, p.data(), D_);
      }
    }
  }

  const std::vector<double> &inv_diag() const noexcept { return inv_diag_; }
  const std::vector<double> &inv_dense() const noexcept { return inv_dense_; }

 private:
  int D_ = 0;
  MetricKind kind_ = MetricKind::DenseE;
  double diag_jitter_ = 1e-8;
  std::vector<double> inv_diag_;
  std::vector<double> inv_sqrt_diag_;
  std::vector<double> inv_dense_;
  std::vector<double> chol_lower_;
  std::vector<double> chol_upper_;
  std::vector<double> tmp_p_;
};

// Evaluate potential V = -log_prob and g = -grad log_prob. Non-finite or
// out-of-domain states map cleanly to V = +inf without throwing.
inline bool eval_potential(const PosteriorModel &model, HmcPoint &z,
                           std::vector<double> &grad_lp_buf,
                           const std::atomic<bool> *cancel_flag,
                           const std::atomic<bool> *stop_flag = nullptr) {
  check_cancelled(cancel_flag, stop_flag);
  const int D = model.dim();
  double lp = 0.0;
  const bool ok = model.eval_log_prob_and_grad(z.q.data(), lp, grad_lp_buf.data());
  if (!ok || !std::isfinite(lp)) {
    z.V = std::numeric_limits<double>::infinity();
    std::fill(z.g.begin(), z.g.end(), 0.0);
    return false;
  }
  for (int i = 0; i < D; ++i) {
    if (!std::isfinite(grad_lp_buf[static_cast<size_t>(i)])) {
      z.V = std::numeric_limits<double>::infinity();
      std::fill(z.g.begin(), z.g.end(), 0.0);
      return false;
    }
  }
  z.V = -lp;
  for (int i = 0; i < D; ++i) {
    z.g[static_cast<size_t>(i)] = -grad_lp_buf[static_cast<size_t>(i)];
  }
  return true;
}

inline double compute_H(const HmcPoint &z, const EuclideanMetric &metric) {
  const double v = z.V;
  if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
  const double t = metric.T(z.p);
  if (!std::isfinite(t)) return std::numeric_limits<double>::infinity();
  return v + t;
}

// Explicit symplectic leapfrog step of size `epsilon` (may be negative).
inline void expl_leapfrog(HmcPoint &z, const PosteriorModel &model,
                          const EuclideanMetric &metric, double epsilon,
                          std::vector<double> &grad_lp_buf,
                          const std::atomic<bool> *cancel_flag,
                          const std::atomic<bool> *stop_flag = nullptr) {
  const int D = model.dim();
  const double half_eps = 0.5 * epsilon;
  for (int i = 0; i < D; ++i) {
    z.p[static_cast<size_t>(i)] -= half_eps * z.g[static_cast<size_t>(i)];
  }
  metric.advance_q(z.q, z.p, epsilon);
  if (!eval_potential(model, z, grad_lp_buf, cancel_flag, stop_flag)) {
    return;
  }
  for (int i = 0; i < D; ++i) {
    z.p[static_cast<size_t>(i)] -= half_eps * z.g[static_cast<size_t>(i)];
  }
}

class StepsizeAdaptation {
 public:
  StepsizeAdaptation(double delta, double gamma, double kappa, double t0)
      : delta_(delta), gamma_(gamma), kappa_(kappa), t0_(t0) {
    restart();
  }

  void set_mu(double mu) noexcept { mu_ = mu; }

  void restart() noexcept {
    counter_ = 0.0;
    s_bar_ = 0.0;
    x_bar_ = 0.0;
  }

  void learn_stepsize(double &epsilon, double adapt_stat) {
    ++counter_;
    if (adapt_stat > 1.0) adapt_stat = 1.0;
    if (adapt_stat < 0.0 || !std::isfinite(adapt_stat)) adapt_stat = 0.0;

    const double eta = 1.0 / (counter_ + t0_);
    s_bar_ = (1.0 - eta) * s_bar_ + eta * (delta_ - adapt_stat);

    const double x = mu_ - s_bar_ * std::sqrt(counter_) / gamma_;
    const double x_eta = std::pow(counter_, -kappa_);
    x_bar_ = (1.0 - x_eta) * x_bar_ + x_eta * x;

    // Guard against extreme dual-averaging stepsize overflow/underflow.
    const double clamped_x = std::max(-30.0, std::min(16.0, x));
    epsilon = std::exp(clamped_x);
  }

  void complete_adaptation(double &epsilon) const noexcept {
    if (counter_ > 0.0) {
      const double clamped_x = std::max(-30.0, std::min(16.0, x_bar_));
      epsilon = std::exp(clamped_x);
    }
  }

 private:
  double counter_ = 0.0;
  double s_bar_ = 0.0;
  double x_bar_ = 0.0;
  double mu_ = 0.5;
  double delta_ = 0.8;
  double gamma_ = 0.05;
  double kappa_ = 0.75;
  double t0_ = 10.0;
};

class WindowedAdaptation {
 public:
  void set_window_params(int num_warmup, int init_buffer, int term_buffer,
                         int base_window) {
    num_warmup_ = std::max(0, num_warmup);
    if (num_warmup_ < 20) {
      adapt_init_buffer_ = num_warmup_;
      adapt_term_buffer_ = 0;
      adapt_base_window_ = 0;
      restart();
      return;
    }
    const int64_t total_win = static_cast<int64_t>(init_buffer) +
                              static_cast<int64_t>(base_window) +
                              static_cast<int64_t>(term_buffer);
    if (total_win > num_warmup_) {
      adapt_init_buffer_ = static_cast<int>(0.15 * num_warmup_);
      adapt_term_buffer_ = static_cast<int>(0.10 * num_warmup_);
      adapt_base_window_ =
          num_warmup_ - (adapt_init_buffer_ + adapt_term_buffer_);
      restart();
      return;
    }
    adapt_init_buffer_ = init_buffer;
    adapt_term_buffer_ = term_buffer;
    adapt_base_window_ = base_window;
    restart();
  }

  void restart() noexcept {
    adapt_window_counter_ = 0;
    adapt_window_size_ = adapt_base_window_;
    adapt_next_window_ = adapt_init_buffer_ + adapt_window_size_ - 1;
  }

  bool adaptation_window() const noexcept {
    return (adapt_window_counter_ >= adapt_init_buffer_) &&
           (adapt_window_counter_ < num_warmup_ - adapt_term_buffer_) &&
           (adapt_window_counter_ != num_warmup_);
  }

  bool end_adaptation_window() const noexcept {
    return (adapt_window_counter_ == adapt_next_window_) &&
           (adapt_window_counter_ != num_warmup_) && (adapt_window_size_ > 0);
  }

  void step_counter() noexcept { ++adapt_window_counter_; }

  void compute_next_window() noexcept {
    if (adapt_next_window_ == num_warmup_ - adapt_term_buffer_ - 1) return;
    adapt_window_size_ *= 2;
    adapt_next_window_ = adapt_window_counter_ + adapt_window_size_;
    if (adapt_next_window_ == num_warmup_ - adapt_term_buffer_ - 1) return;
    const int next_window_boundary =
        adapt_next_window_ + 2 * adapt_window_size_;
    if (next_window_boundary >= num_warmup_ - adapt_term_buffer_) {
      adapt_next_window_ = num_warmup_ - adapt_term_buffer_ - 1;
    }
  }

 private:
  int num_warmup_ = 0;
  int adapt_init_buffer_ = 0;
  int adapt_term_buffer_ = 0;
  int adapt_base_window_ = 0;
  int adapt_window_counter_ = 0;
  int adapt_next_window_ = 0;
  int adapt_window_size_ = 0;
};

class WelfordVarEstimator {
 public:
  explicit WelfordVarEstimator(int D)
      : D_(D), m_(static_cast<size_t>(D), 0.0),
        m2_(static_cast<size_t>(D), 0.0) {}

  void restart() noexcept {
    n_ = 0;
    std::fill(m_.begin(), m_.end(), 0.0);
    std::fill(m2_.begin(), m2_.end(), 0.0);
  }

  void add_sample(const double *q) noexcept {
    ++n_;
    const double inv_n = 1.0 / static_cast<double>(n_);
    for (int i = 0; i < D_; ++i) {
      const double delta = q[i] - m_[static_cast<size_t>(i)];
      m_[static_cast<size_t>(i)] += delta * inv_n;
      m2_[static_cast<size_t>(i)] += (q[i] - m_[static_cast<size_t>(i)]) * delta;
    }
  }

  int64_t num_samples() const noexcept { return n_; }

  void shrunk_variance(std::vector<double> &var_out) const {
    var_out.assign(static_cast<size_t>(D_), 1.0);
    if (n_ < 2) return;
    const double n_d = static_cast<double>(n_);
    const double s_sample = n_d / ((n_d + 5.0) * (n_d - 1.0));
    const double s_shrink = 1e-3 * (5.0 / (n_d + 5.0));
    for (int i = 0; i < D_; ++i) {
      var_out[static_cast<size_t>(i)] =
          s_sample * m2_[static_cast<size_t>(i)] + s_shrink;
    }
  }

 private:
  int D_ = 0;
  int64_t n_ = 0;
  std::vector<double> m_;
  std::vector<double> m2_;
};

class WelfordCovarEstimator {
 public:
  explicit WelfordCovarEstimator(int D)
      : D_(D),
        m_(static_cast<size_t>(D), 0.0),
        delta_(static_cast<size_t>(D), 0.0),
        m2_(static_cast<size_t>(D) * D, 0.0) {}

  void restart() noexcept {
    n_ = 0;
    std::fill(m_.begin(), m_.end(), 0.0);
    std::fill(m2_.begin(), m2_.end(), 0.0);
  }

  void add_sample(const double *q) noexcept {
    ++n_;
    const double inv_n = 1.0 / static_cast<double>(n_);
    for (int i = 0; i < D_; ++i) {
      delta_[static_cast<size_t>(i)] = q[i] - m_[static_cast<size_t>(i)];
    }
    for (int i = 0; i < D_; ++i) {
      m_[static_cast<size_t>(i)] += delta_[static_cast<size_t>(i)] * inv_n;
    }
    for (int i = 0; i < D_; ++i) {
      const double d_after_i = q[i] - m_[static_cast<size_t>(i)];
      double *row = m2_.data() + static_cast<size_t>(i) * D_;
      for (int j = 0; j <= i; ++j) {
        row[j] += delta_[static_cast<size_t>(j)] * d_after_i;
      }
    }
  }

  int64_t num_samples() const noexcept { return n_; }

  void shrunk_covariance(std::vector<double> &cov_out) const {
    const size_t dd = static_cast<size_t>(D_) * D_;
    cov_out.assign(dd, 0.0);
    if (n_ < 2) {
      for (int i = 0; i < D_; ++i) cov_out[static_cast<size_t>(i) * D_ + i] = 1.0;
      return;
    }
    const double n_d = static_cast<double>(n_);
    const double s_sample = n_d / ((n_d + 5.0) * (n_d - 1.0));
    const double s_shrink = 1e-3 * (5.0 / (n_d + 5.0));
    for (int i = 0; i < D_; ++i) {
      for (int j = 0; j < i; ++j) {
        const double c = s_sample * m2_[static_cast<size_t>(i) * D_ + j];
        cov_out[static_cast<size_t>(i) * D_ + j] = c;
        cov_out[static_cast<size_t>(j) * D_ + i] = c;
      }
      cov_out[static_cast<size_t>(i) * D_ + i] =
          s_sample * m2_[static_cast<size_t>(i) * D_ + i] + s_shrink;
    }
  }

 private:
  int D_ = 0;
  int64_t n_ = 0;
  std::vector<double> m_;
  std::vector<double> delta_;
  std::vector<double> m2_;
};

// Single-chain Stan Multinomial NUTS state and transition logic.
class NutsChainRunner {
 public:
  NutsChainRunner(const PosteriorModel &model, const NutsConfig &cfg,
                  int chain_idx, const double *u_init,
                  const double *inv_m_init, size_t inv_m_size,
                  const std::atomic<bool> *cancel_flag,
                  const std::atomic<bool> *stop_flag = nullptr)
      : model_(model),
        cfg_(cfg),
        D_(model.dim()),
        rng_(cfg.seed,
             0x4E55545300000000ull ^
                 (cfg.id_offset + static_cast<uint64_t>(chain_idx))),
        metric_(D_, cfg.metric, cfg.diag_jitter),
        z_(D_),
        z_init_(D_),
        z_fwd_(D_),
        z_bck_(D_),
        z_sample_(D_),
        z_propose_(D_),
        p_fwd_fwd_(static_cast<size_t>(D_), 0.0),
        p_sharp_fwd_fwd_(static_cast<size_t>(D_), 0.0),
        p_fwd_bck_(static_cast<size_t>(D_), 0.0),
        p_sharp_fwd_bck_(static_cast<size_t>(D_), 0.0),
        p_bck_fwd_(static_cast<size_t>(D_), 0.0),
        p_sharp_bck_fwd_(static_cast<size_t>(D_), 0.0),
        p_bck_bck_(static_cast<size_t>(D_), 0.0),
        p_sharp_bck_bck_(static_cast<size_t>(D_), 0.0),
        rho_(static_cast<size_t>(D_), 0.0),
        rho_fwd_(static_cast<size_t>(D_), 0.0),
        rho_bck_(static_cast<size_t>(D_), 0.0),
        rho_extended_(static_cast<size_t>(D_), 0.0),
        stepsize_adapt_(cfg.adapt_delta, cfg.adapt_gamma, cfg.adapt_kappa,
                        cfg.adapt_t0),
        var_est_(D_),
        covar_est_(D_),
        grad_lp_buf_(static_cast<size_t>(D_), 0.0),
        cancel_flag_(cancel_flag),
        stop_flag_(stop_flag) {
    tree_scratch_.reserve(static_cast<size_t>(cfg_.max_treedepth + 1));
    for (int i = 0; i <= cfg_.max_treedepth; ++i) {
      tree_scratch_.emplace_back(D_);
    }
    if (cfg_.metric == MetricKind::DiagE) {
      adapt_metric_buf_.assign(static_cast<size_t>(D_), 1.0);
    } else if (cfg_.metric == MetricKind::DenseE) {
      adapt_metric_buf_.assign(static_cast<size_t>(D_) * D_, 0.0);
    }

    nom_epsilon_ = cfg_.stepsize;
    epsilon_ = cfg_.stepsize;

    if (inv_m_init != nullptr && inv_m_size > 0) {
      if (cfg_.metric == MetricKind::DiagE) {
        metric_.set_diag_metric(inv_m_init);
      } else if (cfg_.metric == MetricKind::DenseE) {
        if (inv_m_size == static_cast<size_t>(D_)) {
          std::vector<double> dense(static_cast<size_t>(D_) * D_, 0.0);
          for (int i = 0; i < D_; ++i) {
            dense[static_cast<size_t>(i) * D_ + i] = inv_m_init[i];
          }
          metric_.set_dense_metric(dense.data());
        } else {
          metric_.set_dense_metric(inv_m_init);
        }
      }
    }

    initialize_unconstrained(model_, u_init, cfg_.init_radius,
                             cfg_.init_max_tries, rng_, z_.q.data(), nullptr,
                             nullptr);
    if (!eval_potential(model_, z_, grad_lp_buf_, cancel_flag_, stop_flag_)) {
      throw InitializationError(
          "run_nuts: initial point failed finite potential evaluation");
    }

    if (cfg_.adapt_engaged || nom_epsilon_ <= 0.0) {
      if (nom_epsilon_ <= 0.0) nom_epsilon_ = 1.0;
      nom_epsilon_ = std::min(nom_epsilon_, 1e7);
      init_stepsize();
    }
    if (cfg_.adapt_engaged) {
      stepsize_adapt_.set_mu(std::log(10.0) + std::log(nom_epsilon_));
      windowed_adapt_.set_window_params(cfg_.num_warmup, cfg_.init_buffer,
                                        cfg_.term_buffer, cfg_.window);
    }
  }

  void run_chain(std::vector<double> &draws_out,
                 std::vector<double> &lp_out,
                 std::vector<double> &accept_out,
                 std::vector<double> &stepsize_out,
                 std::vector<int32_t> &treedepth_out,
                 std::vector<int32_t> &n_leapfrog_out,
                 std::vector<uint8_t> &divergent_out,
                 std::vector<double> &energy_out) {
    const int n_kept_warmup = cfg_.save_warmup ? cfg_.num_warmup : 0;
    const int n_total = n_kept_warmup + cfg_.num_samples;
    draws_out.resize(static_cast<size_t>(n_total) * D_);
    lp_out.resize(static_cast<size_t>(n_total));
    accept_out.resize(static_cast<size_t>(n_total));
    stepsize_out.resize(static_cast<size_t>(n_total));
    treedepth_out.resize(static_cast<size_t>(n_total));
    n_leapfrog_out.resize(static_cast<size_t>(n_total));
    divergent_out.resize(static_cast<size_t>(n_total));
    energy_out.resize(static_cast<size_t>(n_total));

    int save_idx = 0;

    // Warmup phase (always 1 transition per warmup iteration, matching Stan).
    for (int w = 0; w < cfg_.num_warmup; ++w) {
      check_cancelled(cancel_flag_, stop_flag_);
      const TransitionStats st = transition(cfg_.adapt_engaged);
      if (cfg_.adapt_engaged) {
        adapt_step(st.accept_stat);
      }
      if (cfg_.save_warmup) {
        record_draw(save_idx++, st, draws_out, lp_out, accept_out,
                    stepsize_out, treedepth_out, n_leapfrog_out, divergent_out,
                    energy_out);
      }
    }

    if (cfg_.adapt_engaged) {
      stepsize_adapt_.complete_adaptation(nom_epsilon_);
    }

    // Sampling phase with optional thinning.
    const int thin = std::max(1, cfg_.thin);
    for (int s = 0; s < cfg_.num_samples; ++s) {
      TransitionStats st{};
      for (int t = 0; t < thin; ++t) {
        check_cancelled(cancel_flag_, stop_flag_);
        st = transition(/*adapt=*/false);
      }
      record_draw(save_idx++, st, draws_out, lp_out, accept_out, stepsize_out,
                  treedepth_out, n_leapfrog_out, divergent_out, energy_out);
    }
  }

  double adapted_stepsize() const noexcept { return nom_epsilon_; }
  const EuclideanMetric &metric() const noexcept { return metric_; }

 private:
  struct TransitionStats {
    double log_prob = 0.0;
    double accept_stat = 0.0;
    double stepsize = 0.0;
    int32_t treedepth = 0;
    int32_t n_leapfrog = 0;
    uint8_t divergent = 0;
    double energy = 0.0;
  };

  void record_draw(int idx, const TransitionStats &st,
                   std::vector<double> &draws_out,
                   std::vector<double> &lp_out,
                   std::vector<double> &accept_out,
                   std::vector<double> &stepsize_out,
                   std::vector<int32_t> &treedepth_out,
                   std::vector<int32_t> &n_leapfrog_out,
                   std::vector<uint8_t> &divergent_out,
                   std::vector<double> &energy_out) const {
    const size_t uidx = static_cast<size_t>(idx);
    double *dst = draws_out.data() + uidx * D_;
    std::copy(z_.q.begin(), z_.q.end(), dst);
    lp_out[uidx] = st.log_prob;
    accept_out[uidx] = st.accept_stat;
    stepsize_out[uidx] = st.stepsize;
    treedepth_out[uidx] = st.treedepth;
    n_leapfrog_out[uidx] = st.n_leapfrog;
    divergent_out[uidx] = st.divergent;
    energy_out[uidx] = st.energy;
  }

  bool compute_criterion(const std::vector<double> &p_sharp_minus,
                         const std::vector<double> &p_sharp_plus,
                         const std::vector<double> &rho) const {
    return dot_vec(p_sharp_plus.data(), rho.data(), D_) > 0.0 &&
           dot_vec(p_sharp_minus.data(), rho.data(), D_) > 0.0;
  }

  void init_stepsize() {
    if (nom_epsilon_ <= 0.0 || !std::isfinite(nom_epsilon_)) {
      return;
    }
    nom_epsilon_ = std::min(nom_epsilon_, 1e7);
    copy_hmc_point(z_, z_init_);
    const double target_log_accept = std::log(0.8);

    auto single_step_deltaH = [&](double eps) -> double {
      copy_hmc_point(z_init_, z_);
      metric_.sample_p(rng_, z_.p);
      const double H0 = compute_H(z_, metric_);
      expl_leapfrog(z_, model_, metric_, eps, grad_lp_buf_, cancel_flag_,
                    stop_flag_);
      const double h = compute_H(z_, metric_);
      if (!std::isfinite(h) || !std::isfinite(H0)) {
        return -std::numeric_limits<double>::infinity();
      }
      return H0 - h;
    };

    const double delta0 = single_step_deltaH(nom_epsilon_);
    const int direction = (delta0 > target_log_accept) ? 1 : -1;

    for (int iter = 0; iter < 100; ++iter) {
      const double delta_H = single_step_deltaH(nom_epsilon_);
      if (direction == 1 && !(delta_H > target_log_accept)) break;
      if (direction == -1 && !(delta_H < target_log_accept)) break;

      nom_epsilon_ = (direction == 1) ? (2.0 * nom_epsilon_)
                                      : (0.5 * nom_epsilon_);
      if (nom_epsilon_ > 1e7) {
        nom_epsilon_ = 1e7;
        break;
      }
      if (nom_epsilon_ < 1e-16) {
        nom_epsilon_ = 1e-16;
        break;
      }
    }
    copy_hmc_point(z_init_, z_);
  }

  void sample_stepsize(bool adapt) {
    epsilon_ = nom_epsilon_;
    if (!adapt && cfg_.stepsize_jitter > 0.0 && cfg_.stepsize_jitter < 1.0) {
      const double u = 2.0 * rng_.uniform01() - 1.0;
      epsilon_ *= (1.0 + cfg_.stepsize_jitter * u);
    }
  }

  void adapt_step(double accept_stat) {
    stepsize_adapt_.learn_stepsize(nom_epsilon_, accept_stat);
    if (cfg_.metric == MetricKind::UnitE) {
      return;
    }
    if (windowed_adapt_.adaptation_window()) {
      if (cfg_.metric == MetricKind::DiagE) {
        var_est_.add_sample(z_.q.data());
      } else {
        covar_est_.add_sample(z_.q.data());
      }
    }
    if (windowed_adapt_.end_adaptation_window()) {
      windowed_adapt_.compute_next_window();
      if (cfg_.metric == MetricKind::DiagE) {
        if (var_est_.num_samples() >= 2) {
          var_est_.shrunk_variance(adapt_metric_buf_);
          metric_.set_diag_metric(adapt_metric_buf_.data());
        }
        var_est_.restart();
      } else if (cfg_.metric == MetricKind::DenseE) {
        if (covar_est_.num_samples() >= 2) {
          covar_est_.shrunk_covariance(adapt_metric_buf_);
          metric_.set_dense_metric(adapt_metric_buf_.data());
        }
        covar_est_.restart();
      }
      nom_epsilon_ = std::min(nom_epsilon_, 1e7);
      init_stepsize();
      stepsize_adapt_.set_mu(std::log(10.0) + std::log(nom_epsilon_));
      stepsize_adapt_.restart();
    }
    windowed_adapt_.step_counter();
  }

  bool build_tree(int depth, HmcPoint &z_propose,
                  std::vector<double> &p_sharp_beg,
                  std::vector<double> &p_sharp_end,
                  std::vector<double> &rho, std::vector<double> &p_beg,
                  std::vector<double> &p_end, double H0, double sign,
                  int &n_leapfrog, double &log_sum_weight,
                  double &sum_metro_prob) {
    if (depth == 0) {
      expl_leapfrog(z_, model_, metric_, sign * epsilon_, grad_lp_buf_,
                    cancel_flag_, stop_flag_);
      ++n_leapfrog;

      const double h = compute_H(z_, metric_);
      if (!std::isfinite(H0) || !std::isfinite(h) ||
          (h - H0) > cfg_.max_deltaH) {
        divergent_ = true;
      }

      if (std::isfinite(H0) && std::isfinite(h)) {
        const double log_w = H0 - h;
        log_sum_weight = log_sum_exp_pair(log_sum_weight, log_w);
        sum_metro_prob += (log_w > 0.0) ? 1.0 : std::exp(log_w);
      }

      copy_hmc_point(z_, z_propose);
      metric_.dtau_dp(z_.p, p_sharp_beg);
      std::copy(p_sharp_beg.begin(), p_sharp_beg.end(), p_sharp_end.begin());

      for (int i = 0; i < D_; ++i) {
        rho[static_cast<size_t>(i)] += z_.p[static_cast<size_t>(i)];
      }
      std::copy(z_.p.begin(), z_.p.end(), p_beg.begin());
      std::copy(p_beg.begin(), p_beg.end(), p_end.begin());

      return !divergent_;
    }

    TreeLevelScratch &lvl = tree_scratch_[static_cast<size_t>(depth)];
    double log_sum_weight_init = -std::numeric_limits<double>::infinity();
    std::fill(lvl.p_init_end.begin(), lvl.p_init_end.end(), 0.0);
    std::fill(lvl.p_sharp_init_end.begin(), lvl.p_sharp_init_end.end(), 0.0);
    std::fill(lvl.rho_init.begin(), lvl.rho_init.end(), 0.0);

    const bool valid_init = build_tree(
        depth - 1, z_propose, p_sharp_beg, lvl.p_sharp_init_end, lvl.rho_init,
        p_beg, lvl.p_init_end, H0, sign, n_leapfrog, log_sum_weight_init,
        sum_metro_prob);
    if (!valid_init) return false;

    double log_sum_weight_final = -std::numeric_limits<double>::infinity();
    std::fill(lvl.p_final_beg.begin(), lvl.p_final_beg.end(), 0.0);
    std::fill(lvl.p_sharp_final_beg.begin(), lvl.p_sharp_final_beg.end(), 0.0);
    std::fill(lvl.rho_final.begin(), lvl.rho_final.end(), 0.0);

    const bool valid_final = build_tree(
        depth - 1, lvl.z_propose_final, lvl.p_sharp_final_beg, p_sharp_end,
        lvl.rho_final, lvl.p_final_beg, p_end, H0, sign, n_leapfrog,
        log_sum_weight_final, sum_metro_prob);
    if (!valid_final) return false;

    const double log_sum_weight_subtree =
        log_sum_exp_pair(log_sum_weight_init, log_sum_weight_final);
    log_sum_weight = log_sum_exp_pair(log_sum_weight, log_sum_weight_subtree);

    if (log_sum_weight_final > log_sum_weight_subtree) {
      copy_hmc_point(lvl.z_propose_final, z_propose);
    } else if (std::isfinite(log_sum_weight_final) &&
               std::isfinite(log_sum_weight_subtree)) {
      const double accept_prob =
          std::exp(log_sum_weight_final - log_sum_weight_subtree);
      if (rng_.uniform01() < accept_prob) {
        copy_hmc_point(lvl.z_propose_final, z_propose);
      }
    }

    for (int i = 0; i < D_; ++i) {
      const size_t ui = static_cast<size_t>(i);
      const double rs = lvl.rho_init[ui] + lvl.rho_final[ui];
      lvl.rho_subtree[ui] = rs;
      rho[ui] += rs;
    }

    bool persist_criterion =
        compute_criterion(p_sharp_beg, p_sharp_end, lvl.rho_subtree);

    for (int i = 0; i < D_; ++i) {
      const size_t ui = static_cast<size_t>(i);
      lvl.rho_subtree[ui] = lvl.rho_init[ui] + lvl.p_final_beg[ui];
    }
    persist_criterion &=
        compute_criterion(p_sharp_beg, lvl.p_sharp_final_beg, lvl.rho_subtree);

    for (int i = 0; i < D_; ++i) {
      const size_t ui = static_cast<size_t>(i);
      lvl.rho_subtree[ui] = lvl.rho_final[ui] + lvl.p_init_end[ui];
    }
    persist_criterion &=
        compute_criterion(lvl.p_sharp_init_end, p_sharp_end, lvl.rho_subtree);

    return persist_criterion;
  }

  TransitionStats transition(bool adapt) {
    sample_stepsize(adapt);
    metric_.sample_p(rng_, z_.p);
    // z_.V and z_.g are already valid for z_.q from initialization / previous step.
    const double H0 = compute_H(z_, metric_);

    copy_hmc_point(z_, z_fwd_);
    copy_hmc_point(z_, z_bck_);
    copy_hmc_point(z_, z_sample_);
    copy_hmc_point(z_, z_propose_);

    std::copy(z_.p.begin(), z_.p.end(), p_fwd_fwd_.begin());
    metric_.dtau_dp(z_.p, p_sharp_fwd_fwd_);

    std::copy(z_.p.begin(), z_.p.end(), p_fwd_bck_.begin());
    std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
              p_sharp_fwd_bck_.begin());
    std::copy(z_.p.begin(), z_.p.end(), p_bck_fwd_.begin());
    std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
              p_sharp_bck_fwd_.begin());
    std::copy(z_.p.begin(), z_.p.end(), p_bck_bck_.begin());
    std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
              p_sharp_bck_bck_.begin());

    std::copy(z_.p.begin(), z_.p.end(), rho_.begin());
    std::fill(rho_fwd_.begin(), rho_fwd_.end(), 0.0);
    std::fill(rho_bck_.begin(), rho_bck_.end(), 0.0);
    std::fill(rho_extended_.begin(), rho_extended_.end(), 0.0);

    double log_sum_weight = 0.0;
    int n_leapfrog = 0;
    double sum_metro_prob = 0.0;

    depth_ = 0;
    divergent_ = !std::isfinite(H0);

    while (!divergent_ && depth_ < cfg_.max_treedepth) {
      std::fill(rho_fwd_.begin(), rho_fwd_.end(), 0.0);
      std::fill(rho_bck_.begin(), rho_bck_.end(), 0.0);
      double log_sum_weight_subtree = -std::numeric_limits<double>::infinity();
      bool valid_subtree = false;

      if (rng_.uniform01() > 0.5) {
        copy_hmc_point(z_fwd_, z_);
        std::copy(rho_.begin(), rho_.end(), rho_bck_.begin());
        std::copy(p_fwd_fwd_.begin(), p_fwd_fwd_.end(), p_bck_fwd_.begin());
        std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
                  p_sharp_bck_fwd_.begin());

        valid_subtree = build_tree(
            depth_, z_propose_, p_sharp_fwd_bck_, p_sharp_fwd_fwd_, rho_fwd_,
            p_fwd_bck_, p_fwd_fwd_, H0, 1.0, n_leapfrog, log_sum_weight_subtree,
            sum_metro_prob);
        copy_hmc_point(z_, z_fwd_);
      } else {
        copy_hmc_point(z_bck_, z_);
        std::copy(rho_.begin(), rho_.end(), rho_fwd_.begin());
        std::copy(p_bck_bck_.begin(), p_bck_bck_.end(), p_fwd_bck_.begin());
        std::copy(p_sharp_bck_bck_.begin(), p_sharp_bck_bck_.end(),
                  p_sharp_fwd_bck_.begin());

        valid_subtree = build_tree(
            depth_, z_propose_, p_sharp_bck_fwd_, p_sharp_bck_bck_, rho_bck_,
            p_bck_fwd_, p_bck_bck_, H0, -1.0, n_leapfrog, log_sum_weight_subtree,
            sum_metro_prob);
        copy_hmc_point(z_, z_bck_);
      }

      if (!valid_subtree) break;

      ++depth_;

      if (log_sum_weight_subtree > log_sum_weight) {
        copy_hmc_point(z_propose_, z_sample_);
      } else if (std::isfinite(log_sum_weight_subtree) &&
                 std::isfinite(log_sum_weight)) {
        const double accept_prob =
            std::exp(log_sum_weight_subtree - log_sum_weight);
        if (rng_.uniform01() < accept_prob) {
          copy_hmc_point(z_propose_, z_sample_);
        }
      }

      log_sum_weight = log_sum_exp_pair(log_sum_weight, log_sum_weight_subtree);

      for (int i = 0; i < D_; ++i) {
        const size_t ui = static_cast<size_t>(i);
        rho_[ui] = rho_bck_[ui] + rho_fwd_[ui];
      }

      bool persist_criterion =
          compute_criterion(p_sharp_bck_bck_, p_sharp_fwd_fwd_, rho_);

      for (int i = 0; i < D_; ++i) {
        const size_t ui = static_cast<size_t>(i);
        rho_extended_[ui] = rho_bck_[ui] + p_fwd_bck_[ui];
      }
      persist_criterion &=
          compute_criterion(p_sharp_bck_bck_, p_sharp_fwd_bck_, rho_extended_);

      for (int i = 0; i < D_; ++i) {
        const size_t ui = static_cast<size_t>(i);
        rho_extended_[ui] = rho_fwd_[ui] + p_bck_fwd_[ui];
      }
      persist_criterion &=
          compute_criterion(p_sharp_bck_fwd_, p_sharp_fwd_fwd_, rho_extended_);

      if (!persist_criterion) break;
    }

    copy_hmc_point(z_sample_, z_);

    TransitionStats stats;
    stats.log_prob = -z_.V;
    stats.accept_stat =
        (n_leapfrog > 0) ? (sum_metro_prob / static_cast<double>(n_leapfrog))
                         : 0.0;
    stats.stepsize = epsilon_;
    stats.treedepth = static_cast<int32_t>(depth_);
    stats.n_leapfrog = static_cast<int32_t>(n_leapfrog);
    stats.divergent = divergent_ ? uint8_t{1} : uint8_t{0};
    stats.energy = compute_H(z_, metric_);
    return stats;
  }

  struct TreeLevelScratch {
    HmcPoint z_propose_final;
    std::vector<double> p_init_end;
    std::vector<double> p_sharp_init_end;
    std::vector<double> rho_init;
    std::vector<double> p_final_beg;
    std::vector<double> p_sharp_final_beg;
    std::vector<double> rho_final;
    std::vector<double> rho_subtree;

    explicit TreeLevelScratch(int D)
        : z_propose_final(D),
          p_init_end(static_cast<size_t>(D), 0.0),
          p_sharp_init_end(static_cast<size_t>(D), 0.0),
          rho_init(static_cast<size_t>(D), 0.0),
          p_final_beg(static_cast<size_t>(D), 0.0),
          p_sharp_final_beg(static_cast<size_t>(D), 0.0),
          rho_final(static_cast<size_t>(D), 0.0),
          rho_subtree(static_cast<size_t>(D), 0.0) {}
  };

  const PosteriorModel &model_;
  const NutsConfig &cfg_;
  int D_ = 0;
  PhiloxStream rng_;
  EuclideanMetric metric_;
  HmcPoint z_;
  HmcPoint z_init_;
  HmcPoint z_fwd_;
  HmcPoint z_bck_;
  HmcPoint z_sample_;
  HmcPoint z_propose_;
  std::vector<double> p_fwd_fwd_;
  std::vector<double> p_sharp_fwd_fwd_;
  std::vector<double> p_fwd_bck_;
  std::vector<double> p_sharp_fwd_bck_;
  std::vector<double> p_bck_fwd_;
  std::vector<double> p_sharp_bck_fwd_;
  std::vector<double> p_bck_bck_;
  std::vector<double> p_sharp_bck_bck_;
  std::vector<double> rho_;
  std::vector<double> rho_fwd_;
  std::vector<double> rho_bck_;
  std::vector<double> rho_extended_;
  std::vector<TreeLevelScratch> tree_scratch_;
  std::vector<double> adapt_metric_buf_;
  StepsizeAdaptation stepsize_adapt_;
  WindowedAdaptation windowed_adapt_;
  WelfordVarEstimator var_est_;
  WelfordCovarEstimator covar_est_;
  std::vector<double> grad_lp_buf_;
  const std::atomic<bool> *cancel_flag_ = nullptr;
  const std::atomic<bool> *stop_flag_ = nullptr;

  double nom_epsilon_ = 1.0;
  double epsilon_ = 1.0;
  int depth_ = 0;
  bool divergent_ = false;
};

inline double compute_chain_ebfmi(const double *energies, int n) {
  if (n < 2) return std::numeric_limits<double>::quiet_NaN();
  double mean = 0.0;
  for (int i = 0; i < n; ++i) mean += energies[i];
  mean /= static_cast<double>(n);

  double var_sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = energies[i] - mean;
    var_sum += d * d;
  }
  if (!(var_sum > 0.0) || !std::isfinite(var_sum)) return 0.0;

  double diff_sum = 0.0;
  for (int i = 1; i < n; ++i) {
    const double d = energies[i] - energies[i - 1];
    diff_sum += d * d;
  }
  return diff_sum / var_sum;
}

}  // namespace nuts_detail

// Run multi-chain adaptive multinomial NUTS HMC on `model`.
// Optionally warm-started from initial unconstrained states `u_inits`
// ([1, D] or [num_chains, D]) and `inv_metric_init` (empty, [D], [num_chains*D],
// [D*D], or [num_chains*D*D]).
inline NutsResult run_nuts(
    const PosteriorModel &model, const NutsConfig &cfg = NutsConfig{},
    const double *u_inits = nullptr, int u_inits_rows = 0,
    const double *inv_metric_init = nullptr, size_t inv_metric_init_size = 0,
    const std::atomic<bool> *cancel_flag = nullptr) {
  const int D = model.dim();
  if (D <= 0) {
    throw std::invalid_argument("run_nuts: model.dim() must be > 0");
  }
  if (cfg.num_chains <= 0 || cfg.num_warmup < 0 || cfg.num_samples < 0 ||
      cfg.thin <= 0 || cfg.max_treedepth <= 0) {
    throw std::invalid_argument(
        "run_nuts: invalid num_chains, num_warmup, num_samples, thin, or max_treedepth");
  }
  if (!std::isfinite(cfg.adapt_delta) || cfg.adapt_delta <= 0.0 ||
      cfg.adapt_delta >= 1.0) {
    throw std::invalid_argument("run_nuts: adapt_delta must be in (0, 1)");
  }
  if (!std::isfinite(cfg.adapt_gamma) || cfg.adapt_gamma <= 0.0 ||
      !std::isfinite(cfg.adapt_kappa) || cfg.adapt_kappa <= 0.0 ||
      !std::isfinite(cfg.adapt_t0) || cfg.adapt_t0 <= 0.0) {
    throw std::invalid_argument(
        "run_nuts: adapt_gamma, adapt_kappa, and adapt_t0 must be > 0");
  }
  if (cfg.init_buffer < 0 || cfg.term_buffer < 0 || cfg.window <= 0) {
    throw std::invalid_argument("run_nuts: invalid window parameters");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0 ||
      cfg.init_max_tries <= 0) {
    throw std::invalid_argument(
        "run_nuts: invalid init_radius or init_max_tries");
  }
  if (!std::isfinite(cfg.stepsize) || cfg.stepsize < 0.0) {
    throw std::invalid_argument("run_nuts: stepsize must be finite >= 0");
  }
  if (!std::isfinite(cfg.stepsize_jitter) || cfg.stepsize_jitter < 0.0 ||
      cfg.stepsize_jitter >= 1.0) {
    throw std::invalid_argument(
        "run_nuts: stepsize_jitter must be in [0, 1)");
  }
  if (!std::isfinite(cfg.max_deltaH) || !(cfg.max_deltaH > 0.0)) {
    throw std::invalid_argument("run_nuts: max_deltaH must be finite > 0");
  }
  if (!std::isfinite(cfg.diag_jitter) || cfg.diag_jitter < 0.0) {
    throw std::invalid_argument("run_nuts: diag_jitter must be finite >= 0");
  }
  if (u_inits != nullptr && u_inits_rows != 1 &&
      u_inits_rows != cfg.num_chains) {
    throw std::invalid_argument(
        "run_nuts: u_inits_rows must be 1 or num_chains");
  }
  if (inv_metric_init != nullptr && inv_metric_init_size > 0) {
    const size_t sd = static_cast<size_t>(D);
    const size_t sc = static_cast<size_t>(cfg.num_chains);
    bool valid_size = false;
    if (cfg.metric == MetricKind::UnitE) {
      valid_size = (inv_metric_init_size == 0);
    } else if (cfg.metric == MetricKind::DiagE) {
      valid_size = (inv_metric_init_size == sd ||
                    inv_metric_init_size == sc * sd);
    } else {
      valid_size = (inv_metric_init_size == sd ||
                    inv_metric_init_size == sd * sd ||
                    inv_metric_init_size == sc * sd * sd);
    }
    if (!valid_size) {
      throw std::invalid_argument(
          "run_nuts: inv_metric_init size does not match metric kind and dim");
    }
  }

  const int C = cfg.num_chains;
  const int n_kept_warmup = cfg.save_warmup ? cfg.num_warmup : 0;
  const int total_per_chain = n_kept_warmup + cfg.num_samples;
  const size_t metric_stride =
      (cfg.metric == MetricKind::UnitE)
          ? 0u
          : ((cfg.metric == MetricKind::DiagE)
                 ? static_cast<size_t>(D)
                 : static_cast<size_t>(D) * D);

  NutsResult res;
  res.dim = D;
  res.num_chains = C;
  res.num_warmup_saved = n_kept_warmup;
  res.num_samples = cfg.num_samples;
  res.total_draws_per_chain = total_per_chain;
  res.metric = cfg.metric;

  const size_t total_draws = static_cast<size_t>(C) * total_per_chain;
  res.draws.resize(total_draws * D);
  res.log_prob.resize(total_draws);
  res.accept_stat.resize(total_draws);
  res.stepsize_trace.resize(total_draws);
  res.treedepth.resize(total_draws);
  res.n_leapfrog.resize(total_draws);
  res.divergent.resize(total_draws);
  res.energy.resize(total_draws);

  res.adapted_stepsize.resize(static_cast<size_t>(C));
  res.inv_metric.resize(static_cast<size_t>(C) * metric_stride);
  res.ebfmi.resize(static_cast<size_t>(C),
                   std::numeric_limits<double>::quiet_NaN());
  res.n_divergent.resize(static_cast<size_t>(C), 0);
  res.n_max_treedepth.resize(static_cast<size_t>(C), 0);

  std::vector<std::exception_ptr> chain_errors(static_cast<size_t>(C));
  std::atomic<bool> any_failed{false};
  const int n_threads = (cfg.n_threads > 0) ? std::min(cfg.n_threads, C) : C;

  tvb::infer::infer_detail::parallel_for_index(
      C, n_threads, [&](int64_t chain_i64) {
        const int c = static_cast<int>(chain_i64);
        try {
          nuts_detail::check_cancelled(cancel_flag, &any_failed);
          const double *u_row = nullptr;
          if (u_inits != nullptr) {
            const int row_idx = (u_inits_rows == 1) ? 0 : c;
            u_row = u_inits + static_cast<size_t>(row_idx) * D;
          }

          const double *inv_m_ptr = nullptr;
          size_t inv_m_len = 0u;
          if (inv_metric_init != nullptr && inv_metric_init_size > 0 &&
              cfg.metric != MetricKind::UnitE) {
            if (cfg.metric == MetricKind::DiagE) {
              inv_m_len = static_cast<size_t>(D);
              inv_m_ptr = (inv_metric_init_size == inv_m_len)
                              ? inv_metric_init
                              : (inv_metric_init +
                                 static_cast<size_t>(c) * inv_m_len);
            } else {
              const size_t sd = static_cast<size_t>(D);
              const size_t dd = sd * sd;
              if (inv_metric_init_size == sd) {
                inv_m_len = sd;
                inv_m_ptr = inv_metric_init;
              } else {
                inv_m_len = dd;
                inv_m_ptr = (inv_metric_init_size == dd)
                                ? inv_metric_init
                                : (inv_metric_init +
                                   static_cast<size_t>(c) * dd);
              }
            }
          }

          nuts_detail::NutsChainRunner runner(model, cfg, c, u_row, inv_m_ptr,
                                              inv_m_len, cancel_flag,
                                              &any_failed);

          std::vector<double> c_draws, c_lp, c_acc, c_eps, c_energy;
          std::vector<int32_t> c_td, c_nlf;
          std::vector<uint8_t> c_div;
          runner.run_chain(c_draws, c_lp, c_acc, c_eps, c_td, c_nlf, c_div,
                           c_energy);

          const size_t chain_off =
              static_cast<size_t>(c) * total_per_chain;
          std::copy(c_draws.begin(), c_draws.end(),
                    res.draws.begin() + chain_off * D);
          std::copy(c_lp.begin(), c_lp.end(),
                    res.log_prob.begin() + chain_off);
          std::copy(c_acc.begin(), c_acc.end(),
                    res.accept_stat.begin() + chain_off);
          std::copy(c_eps.begin(), c_eps.end(),
                    res.stepsize_trace.begin() + chain_off);
          std::copy(c_td.begin(), c_td.end(),
                    res.treedepth.begin() + chain_off);
          std::copy(c_nlf.begin(), c_nlf.end(),
                    res.n_leapfrog.begin() + chain_off);
          std::copy(c_div.begin(), c_div.end(),
                    res.divergent.begin() + chain_off);
          std::copy(c_energy.begin(), c_energy.end(),
                    res.energy.begin() + chain_off);

          res.adapted_stepsize[static_cast<size_t>(c)] =
              runner.adapted_stepsize();
          if (cfg.metric == MetricKind::DiagE) {
            const auto &m = runner.metric().inv_diag();
            std::copy(m.begin(), m.end(),
                      res.inv_metric.begin() +
                          static_cast<size_t>(c) * metric_stride);
          } else if (cfg.metric == MetricKind::DenseE) {
            const auto &m = runner.metric().inv_dense();
            std::copy(m.begin(), m.end(),
                      res.inv_metric.begin() +
                          static_cast<size_t>(c) * metric_stride);
          }

          if (cfg.num_samples > 0) {
            int64_t n_div = 0;
            int64_t n_mtd = 0;
            for (int s = 0; s < cfg.num_samples; ++s) {
              const size_t idx = static_cast<size_t>(n_kept_warmup + s);
              if (c_div[idx] != 0) ++n_div;
              if (c_td[idx] >= cfg.max_treedepth) ++n_mtd;
            }
            res.n_divergent[static_cast<size_t>(c)] = n_div;
            res.n_max_treedepth[static_cast<size_t>(c)] = n_mtd;
            res.ebfmi[static_cast<size_t>(c)] =
                nuts_detail::compute_chain_ebfmi(
                    c_energy.data() + n_kept_warmup, cfg.num_samples);
          }
        } catch (...) {
          any_failed.store(true, std::memory_order_relaxed);
          chain_errors[static_cast<size_t>(c)] = std::current_exception();
        }
      });

  // Prioritize CancelledError if any chain was cooperatively cancelled.
  std::exception_ptr first_non_cancel;
  for (int c = 0; c < C; ++c) {
    if (!chain_errors[static_cast<size_t>(c)]) continue;
    try {
      std::rethrow_exception(chain_errors[static_cast<size_t>(c)]);
    } catch (const CancelledError &) {
      throw;
    } catch (...) {
      if (!first_non_cancel) first_non_cancel = chain_errors[static_cast<size_t>(c)];
    }
  }
  if (first_non_cancel) {
    std::rethrow_exception(first_non_cancel);
  }

  if (cfg.num_samples >= 4) {
    const double *post_draws = res.draws.data();
    std::vector<double> packed_post;
    if (n_kept_warmup > 0) {
      packed_post.resize(static_cast<size_t>(C) * cfg.num_samples * D);
      for (int c = 0; c < C; ++c) {
        const double *src = res.draws.data() +
                            (static_cast<size_t>(c) * total_per_chain +
                             n_kept_warmup) *
                                D;
        double *dst =
            packed_post.data() + static_cast<size_t>(c) * cfg.num_samples * D;
        std::copy(src, src + static_cast<size_t>(cfg.num_samples) * D, dst);
      }
      post_draws = packed_post.data();
    }
    res.rhat = tvb::infer::rhat(post_draws, C, cfg.num_samples, D);
    res.ess_bulk = tvb::infer::ess_bulk(post_draws, C, cfg.num_samples, D);
    res.ess_tail = tvb::infer::ess_tail(post_draws, C, cfg.num_samples, D);
  } else {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    res.rhat.assign(static_cast<size_t>(D), qnan);
    res.ess_bulk.assign(static_cast<size_t>(D), qnan);
    res.ess_tail.assign(static_cast<size_t>(D), qnan);
  }

  return res;
}

}  // namespace tvb::fit::bayes
