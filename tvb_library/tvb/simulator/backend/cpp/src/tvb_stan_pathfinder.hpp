#pragma once
// -*- coding: utf-8 -*-
//
// Pure C++17 Stan-Derived L-BFGS Optimizer (Strong Wolfe Line Search),
// Pareto Smoothed Importance Sampling (PSIS / Zhang-Stephens 2009),
// and Single-/Multi-Path Pathfinder (Zhang et al. 2022).
//
// Adapted from stan-dev/stan (BSD-3-Clause):
//   - src/stan/optimization/{lbfgs_update,bfgs_linesearch,bfgs}.hpp
//   - src/stan/services/pathfinder/{psis,single,multi}.hpp
// See third_party/stan/THIRD_PARTY_LICENSES.md for full provenance and terms.
//
// Zero Python / nanobind / Eigen / Boost / TBB dependencies; WASM32-safe.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_infer.hpp"
#include "tvb_linalg.hpp"
#include "tvb_stan_model.hpp"

namespace tvb::fit::bayes {

namespace pf_detail {

inline double dot_vec(const double *a, const double *b, int D) {
  double s = 0.0;
  for (int i = 0; i < D; ++i) s += a[i] * b[i];
  return s;
}

inline double sq_norm_vec(const double *a, int D) {
  return dot_vec(a, a, D);
}

inline double norm_vec(const double *a, int D) {
  return std::sqrt(sq_norm_vec(a, D));
}

inline double cubic_interp(double df0, double x1, double f1, double df1,
                           double lo_x, double hi_x) {
  if (!(std::fabs(x1) > 0.0) || !std::isfinite(x1) || !std::isfinite(f1) ||
      !std::isfinite(df0) || !std::isfinite(df1)) {
    return 0.5 * (lo_x + hi_x);
  }
  const double c3 = (-12.0 * f1 + 6.0 * x1 * (df0 + df1)) / (x1 * x1 * x1);
  const double c2 = -(4.0 * df0 + 2.0 * df1) / x1 + 6.0 * f1 / (x1 * x1);
  const double c1 = df0;

  double min_f = lo_x * (lo_x * (lo_x * c3 / 3.0 + c2) / 2.0 + c1);
  double min_x = lo_x;

  const double hi_f = hi_x * (hi_x * (hi_x * c3 / 3.0 + c2) / 2.0 + c1);
  if (hi_f < min_f) {
    min_f = hi_f;
    min_x = hi_x;
  }

  const double disc = c2 * c2 - 2.0 * c1 * c3;
  if (std::fabs(c3) > 1e-30 && disc >= 0.0 && std::isfinite(disc)) {
    const double t_s = std::sqrt(disc);
    const double roots[2] = {-(c2 + t_s) / c3, -(c2 - t_s) / c3};
    for (double s : roots) {
      if (std::isfinite(s) && lo_x < s && s < hi_x) {
        const double tmp_f = s * (s * (s * c3 / 3.0 + c2) / 2.0 + c1);
        if (tmp_f < min_f) {
          min_f = tmp_f;
          min_x = s;
        }
      }
    }
  } else if (std::fabs(c2) > 1e-30) {
    const double s = -c1 / c2;
    if (std::isfinite(s) && lo_x < s && s < hi_x) {
      const double tmp_f = s * (s * (s * c3 / 3.0 + c2) / 2.0 + c1);
      if (tmp_f < min_f) {
        min_f = tmp_f;
        min_x = s;
      }
    }
  }
  return std::isfinite(min_x) ? min_x : 0.5 * (lo_x + hi_x);
}

template <typename NegLpGradFn>
inline int wolfe_ls_zoom(double &alpha, std::vector<double> &new_x,
                         double &new_f, std::vector<double> &new_df,
                         NegLpGradFn &func, const std::vector<double> &x,
                         double f, double dfp, double c1dfp, double c2dfp,
                         const std::vector<double> &p, double alo, double alo_f,
                         double alo_dfp, double ahi, double ahi_f,
                         double ahi_dfp, double min_range) {
  const int D = static_cast<int>(x.size());
  int it_num = 0;
  constexpr int kMaxZoomIts = 64;
  while (it_num < kMaxZoomIts) {
    ++it_num;
    if (std::fabs(alo - ahi) < min_range || std::nextafter(alo, ahi) == ahi) {
      return 1;
    }
    if (it_num % 5 == 0) {
      alpha = 0.5 * (alo + ahi);
    } else {
      const double d1 =
          alo_dfp + ahi_dfp - 3.0 * (alo_f - ahi_f) / (alo - ahi);
      const double disc = d1 * d1 - alo_dfp * ahi_dfp;
      if (disc >= 0.0 && std::isfinite(disc)) {
        double d2 = std::sqrt(disc);
        if (ahi < alo) d2 = -d2;
        const double denom = ahi_dfp - alo_dfp + 2.0 * d2;
        alpha = (std::fabs(denom) > 1e-30)
                    ? (ahi - (ahi - alo) * (ahi_dfp + d2 - d1) / denom)
                    : (0.5 * (alo + ahi));
      } else {
        alpha = 0.5 * (alo + ahi);
      }
      const double lo_m = std::min(alo, ahi) + 0.01 * std::fabs(alo - ahi);
      const double hi_m = std::max(alo, ahi) - 0.01 * std::fabs(alo - ahi);
      if (!std::isfinite(alpha) || alpha < lo_m || alpha > hi_m) {
        alpha = 0.5 * (alo + ahi);
      }
    }

    for (int d = 0; d < D; ++d) {
      new_x[static_cast<size_t>(d)] =
          x[static_cast<size_t>(d)] + alpha * p[static_cast<size_t>(d)];
    }
    while (func(new_x, new_f, new_df) != 0) {
      const double alpha_prev = alpha;
      alpha = 0.5 * (alpha + std::min(alo, ahi));
      if (std::fabs(std::min(alo, ahi) - alpha) < min_range ||
          alpha == alpha_prev) {
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        new_x[static_cast<size_t>(d)] =
            x[static_cast<size_t>(d)] + alpha * p[static_cast<size_t>(d)];
      }
    }
    const double new_dfp = dot_vec(new_df.data(), p.data(), D);
    if ((new_f > f + alpha * c1dfp) || (new_f >= alo_f)) {
      ahi = alpha;
      ahi_f = new_f;
      ahi_dfp = new_dfp;
    } else {
      if (std::fabs(new_dfp) <= -c2dfp) return 0;
      if (new_dfp * (ahi - alo) >= 0.0) {
        ahi = alo;
        ahi_f = alo_f;
        ahi_dfp = alo_dfp;
      }
      alo = alpha;
      alo_f = new_f;
      alo_dfp = new_dfp;
    }
    (void)dfp;
  }
  return 1;
}

template <typename NegLpGradFn>
inline int wolfe_line_search(NegLpGradFn &func, double &alpha,
                             std::vector<double> &x1, double &func_val,
                             std::vector<double> &grad_x1,
                             const std::vector<double> &p,
                             const std::vector<double> &x0, double f0,
                             const std::vector<double> &grad_x0, double c1,
                             double c2, double min_alpha, int max_ls_its,
                             int max_ls_restarts) {
  const int D = static_cast<int>(x0.size());
  const double dfp = dot_vec(grad_x0.data(), p.data(), D);
  if (!(dfp < 0.0) || !std::isfinite(dfp)) return 1;
  const double c1dfp = c1 * dfp;
  const double c2dfp = c2 * dfp;

  double alpha0 = 0.0;
  double alpha1 = alpha;
  double prev_f = f0;
  std::vector<double> prev_df = grad_x0;
  double prev_dfp = dfp;

  int nits = 0;
  int ls_restarts = 0;
  for (;;) {
    if (nits >= max_ls_its) return 1;
    for (int d = 0; d < D; ++d) {
      x1[static_cast<size_t>(d)] =
          x0[static_cast<size_t>(d)] + alpha1 * p[static_cast<size_t>(d)];
    }
    const int ret = func(x1, func_val, grad_x1);
    if (ret != 0) {
      if (ls_restarts >= max_ls_restarts) return 1;
      alpha1 = 0.5 * (alpha0 + alpha1);
      ++ls_restarts;
      continue;
    }
    ls_restarts = 0;

    const double new_dfp = dot_vec(grad_x1.data(), p.data(), D);
    if ((func_val > f0 + alpha1 * c1dfp) || (func_val >= prev_f && nits > 0)) {
      return wolfe_ls_zoom(alpha, x1, func_val, grad_x1, func, x0, f0, dfp,
                           c1dfp, c2dfp, p, alpha0, prev_f, prev_dfp, alpha1,
                           func_val, new_dfp, 1e-16);
    }
    if (std::fabs(new_dfp) <= -c2dfp) {
      alpha = alpha1;
      return 0;
    }
    if (new_dfp >= 0.0) {
      return wolfe_ls_zoom(alpha, x1, func_val, grad_x1, func, x0, f0, dfp,
                           c1dfp, c2dfp, p, alpha1, func_val, new_dfp, alpha0,
                           prev_f, prev_dfp, 1e-16);
    }

    alpha0 = alpha1;
    prev_f = func_val;
    std::swap(prev_df, grad_x1);
    prev_dfp = new_dfp;
    alpha1 *= 10.0;
    ++nits;
  }
}

class LbfgsHistory {
 public:
  explicit LbfgsHistory(size_t max_len = 5u)
      : cap_(std::max<size_t>(1u, max_len)) {}

  void clear() {
    entries_.clear();
    gammak_ = 1.0;
  }

  size_t size() const { return entries_.size(); }

  double update(const std::vector<double> &yk, const std::vector<double> &sk,
                bool reset = false) {
    const int D = static_cast<int>(yk.size());
    const double skyk = dot_vec(sk.data(), yk.data(), D);
    const double y_sq = sq_norm_vec(yk.data(), D);
    if (reset) {
      clear();
    }
    if (!(skyk > 1e-30 && std::isfinite(skyk)) ||
        !(y_sq > 1e-30 && std::isfinite(y_sq))) {
      gammak_ = 1.0;
      return 1.0;
    }
    const double b0_fact = reset ? (y_sq / skyk) : 1.0;
    gammak_ = skyk / y_sq;
    if (entries_.size() == cap_) {
      entries_.erase(entries_.begin());
    }
    Entry e;
    e.rho = 1.0 / skyk;
    e.y = yk;
    e.s = sk;
    entries_.push_back(std::move(e));
    return b0_fact;
  }

  void search_direction(std::vector<double> &pk,
                        const std::vector<double> &gk) const {
    const int D = static_cast<int>(gk.size());
    pk.resize(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
    const size_t n = entries_.size();
    if (n == 0u) return;

    std::vector<double> alphas(n, 0.0);
    for (size_t i = n; i-- > 0u;) {
      const Entry &e = entries_[i];
      const double a = e.rho * dot_vec(e.s.data(), pk.data(), D);
      alphas[i] = a;
      for (int d = 0; d < D; ++d) {
        pk[static_cast<size_t>(d)] -= a * e.y[static_cast<size_t>(d)];
      }
    }
    for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] *= gammak_;
    for (size_t i = 0u; i < n; ++i) {
      const Entry &e = entries_[i];
      const double b = e.rho * dot_vec(e.y.data(), pk.data(), D);
      const double diff = alphas[i] - b;
      for (int d = 0; d < D; ++d) {
        pk[static_cast<size_t>(d)] += diff * e.s[static_cast<size_t>(d)];
      }
    }
  }

 private:
  struct Entry {
    double rho = 1.0;
    std::vector<double> y;
    std::vector<double> s;
  };
  size_t cap_;
  double gammak_ = 1.0;
  std::vector<Entry> entries_;
};

// Curvature ring buffer for Pathfinder's factored inverse Hessian approximation.
struct CurvePair {
  std::vector<double> s;
  std::vector<double> y;
};

inline bool check_curve(const std::vector<double> &yk,
                        const std::vector<double> &sk) {
  const int D = static_cast<int>(yk.size());
  const double dk = dot_vec(yk.data(), sk.data(), D);
  if (!(dk > 1e-30) || !std::isfinite(dk)) return false;
  const double y_sq = sq_norm_vec(yk.data(), D);
  const double theta_k = std::fabs(y_sq / dk);
  return std::isfinite(theta_k) && (theta_k <= 1e12);
}

inline void form_diag(std::vector<double> &alpha, const std::vector<double> &yk,
                      const std::vector<double> &sk) {
  const int D = static_cast<int>(alpha.size());
  double y_alpha_y = 0.0;
  double y_s = 0.0;
  double s_inv_alpha_s = 0.0;
  for (int d = 0; d < D; ++d) {
    const double ad = alpha[static_cast<size_t>(d)];
    const double yd = yk[static_cast<size_t>(d)];
    const double sd = sk[static_cast<size_t>(d)];
    y_alpha_y += ad * yd * yd;
    y_s += yd * sd;
    s_inv_alpha_s += (sd * sd) / ad;
  }
  if (!(y_alpha_y > 1e-30) || !(y_s > 1e-30) || !(s_inv_alpha_s > 1e-30) ||
      !std::isfinite(y_alpha_y) || !std::isfinite(y_s) ||
      !std::isfinite(s_inv_alpha_s)) {
    return;
  }
  const double ratio = y_alpha_y / s_inv_alpha_s;
  std::vector<double> next_alpha(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    const double ad = alpha[static_cast<size_t>(d)];
    const double yd = yk[static_cast<size_t>(d)];
    const double sd = sk[static_cast<size_t>(d)];
    const double s_over_a = sd / ad;
    const double denom = y_alpha_y / ad + yd * yd - ratio * s_over_a * s_over_a;
    if (!(denom > 1e-30) || !std::isfinite(denom)) {
      return;
    }
    const double val = y_s / denom;
    if (!(val > 1e-16 && val < 1e16) || !std::isfinite(val)) {
      return;
    }
    next_alpha[static_cast<size_t>(d)] = val;
  }
  alpha.swap(next_alpha);
}

struct TaylorApprox {
  int dim = 0;
  int rank = 0;                  // 2 * J for sparse
  bool use_full = true;          // dense (2J >= D) vs sparse (2J < D)
  double log_det_chol = 0.0;     // log |det H_k^{1/2}|
  std::vector<double> x_center;  // [D]
  std::vector<double> L_lower;   // [D*D] if use_full, [rank*rank] if sparse
  std::vector<double> Qk;        // [D*rank] row-major if !use_full
  std::vector<double> alpha;     // [D]
  std::vector<double> sqrt_alpha;// [D] precomputed sqrt(alpha)
};

inline bool build_taylor_approx(
    const std::vector<CurvePair> &history, const std::vector<double> &alpha,
    const std::vector<double> &point_est, const std::vector<double> &grad_est,
    TaylorApprox &out) {
  const int D = static_cast<int>(point_est.size());
  const int J = static_cast<int>(history.size());
  out.dim = D;
  out.alpha = alpha;
  out.sqrt_alpha.resize(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    out.sqrt_alpha[static_cast<size_t>(d)] =
        std::sqrt(std::max(0.0, alpha[static_cast<size_t>(d)]));
  }

  if (J <= 0) {
    // Isotropic fallback when L-BFGS terminates before recording a curvature pair.
    out.use_full = true;
    out.rank = D;
    out.L_lower.assign(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
    out.x_center.resize(static_cast<size_t>(D));
    double ld = 0.0;
    for (int d = 0; d < D; ++d) {
      const double ad = std::max(1e-12, alpha[static_cast<size_t>(d)]);
      const double sd = std::sqrt(ad);
      out.L_lower[static_cast<size_t>(d) * D + d] = sd;
      ld += std::log(sd);
      out.x_center[static_cast<size_t>(d)] =
          point_est[static_cast<size_t>(d)] - ad * grad_est[static_cast<size_t>(d)];
    }
    out.log_det_chol = ld;
    out.Qk.clear();
    return true;
  }

  // Build R_k [J, J] upper triangular: R_k[i, j] = S_i^T Y_j for i <= j.
  std::vector<double> Rk(static_cast<size_t>(J) * static_cast<size_t>(J), 0.0);
  std::vector<double> Dk(static_cast<size_t>(J), 0.0);
  for (int i = 0; i < J; ++i) {
    for (int j = i; j < J; ++j) {
      const double val = dot_vec(history[static_cast<size_t>(i)].s.data(),
                                 history[static_cast<size_t>(j)].y.data(), D);
      Rk[static_cast<size_t>(i) * J + j] = val;
    }
    const double di = Rk[static_cast<size_t>(i) * J + i];
    if (!(di > 1e-30) || !std::isfinite(di)) return false;
    Dk[static_cast<size_t>(i)] = di;
  }

  // Solve R_k * X = S^T -> Z = -R_k^{-1} S^T [J, D] row-major.
  std::vector<double> Z(static_cast<size_t>(J) * static_cast<size_t>(D), 0.0);
  std::vector<double> col_rhs(static_cast<size_t>(J));
  std::vector<double> col_sol(static_cast<size_t>(J));
  for (int d = 0; d < D; ++d) {
    for (int i = 0; i < J; ++i) {
      col_rhs[static_cast<size_t>(i)] = -history[static_cast<size_t>(i)].s[static_cast<size_t>(d)];
    }
    tvb::cde::linalg::trsv_upper(J, Rk.data(), col_rhs.data(), col_sol.data());
    for (int i = 0; i < J; ++i) {
      if (!std::isfinite(col_sol[static_cast<size_t>(i)])) return false;
      Z[static_cast<size_t>(i) * D + d] = col_sol[static_cast<size_t>(i)];
    }
  }

  // C = Y^T * diag(alpha) * Y + diag(D_k) [J, J] symmetric.
  std::vector<double> C(static_cast<size_t>(J) * static_cast<size_t>(J), 0.0);
  for (int i = 0; i < J; ++i) {
    for (int j = i; j < J; ++j) {
      double acc = 0.0;
      for (int d = 0; d < D; ++d) {
        acc += alpha[static_cast<size_t>(d)] *
               history[static_cast<size_t>(i)].y[static_cast<size_t>(d)] *
               history[static_cast<size_t>(j)].y[static_cast<size_t>(d)];
      }
      if (i == j) acc += Dk[static_cast<size_t>(i)];
      C[static_cast<size_t>(i) * J + j] = acc;
      C[static_cast<size_t>(j) * J + i] = acc;
    }
  }

  if (2 * J >= D) {
    // Dense Taylor approximation (Stan single.hpp:taylor_approximation_dense)
    // H_k = diag(alpha) + diag(alpha) * Y * Z + Z^T * Y^T * diag(alpha) + Z^T * C * Z
    // Note (Y^T * diag(alpha)) is [J, D]: AY[i, d] = alpha[d] * Y_{d, i}.
    std::vector<double> AY(static_cast<size_t>(J) * static_cast<size_t>(D), 0.0);
    for (int i = 0; i < J; ++i) {
      for (int d = 0; d < D; ++d) {
        AY[static_cast<size_t>(i) * D + d] =
            alpha[static_cast<size_t>(d)] *
            history[static_cast<size_t>(i)].y[static_cast<size_t>(d)];
      }
    }
    // CZ = C * Z [J, D], plus AY -> Tmat = AY + C * Z [J, D]
    std::vector<double> Tmat(static_cast<size_t>(J) * static_cast<size_t>(D), 0.0);
    tvb::cde::linalg::gemm_nn<double>(J, D, J, C.data(), Z.data(), Tmat.data());
    for (size_t k = 0u; k < Tmat.size(); ++k) Tmat[k] += AY[k];

    // Hk = AY^T * Z + Z^T * Tmat + diag(alpha) [D, D]
    std::vector<double> Hk(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
    tvb::cde::linalg::gemm_tn<double>(D, D, J, AY.data(), Z.data(), Hk.data());
    tvb::cde::linalg::gemm_tn<double>(D, D, J, Z.data(), Tmat.data(), Hk.data(),
                                      nullptr, 1.0, 1.0);
    for (int d = 0; d < D; ++d) {
      Hk[static_cast<size_t>(d) * D + d] += alpha[static_cast<size_t>(d)];
    }
    for (int i = 0; i < D; ++i) {
      for (int j = i + 1; j < D; ++j) {
        const double avg = 0.5 * (Hk[static_cast<size_t>(i) * D + j] +
                                  Hk[static_cast<size_t>(j) * D + i]);
        Hk[static_cast<size_t>(i) * D + j] = avg;
        Hk[static_cast<size_t>(j) * D + i] = avg;
      }
    }

    out.use_full = true;
    out.rank = D;
    out.L_lower.assign(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
    if (!tvb::cde::linalg::llt_cholesky_regularized(D, Hk.data(),
                                                    out.L_lower.data())) {
      return false;
    }
    double ld = 0.0;
    for (int d = 0; d < D; ++d) {
      const double ldd = out.L_lower[static_cast<size_t>(d) * D + d];
      if (!(ldd > 0.0) || !std::isfinite(ldd)) return false;
      ld += std::log(ldd);
    }
    out.log_det_chol = ld;
    out.Qk.clear();

    // x_center = point_est - H_k * grad_est
    out.x_center.resize(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) {
      const double hg =
          dot_vec(Hk.data() + static_cast<size_t>(i) * D, grad_est.data(), D);
      out.x_center[static_cast<size_t>(i)] =
          point_est[static_cast<size_t>(i)] - hg;
      if (!std::isfinite(out.x_center[static_cast<size_t>(i)])) return false;
    }
    return true;
  }

  // Sparse low-rank Taylor approximation (2*J < D)
  const int rank = 2 * J;
  std::vector<double> sqrt_alpha(static_cast<size_t>(D));
  std::vector<double> inv_sqrt_alpha(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    sqrt_alpha[static_cast<size_t>(d)] = std::sqrt(alpha[static_cast<size_t>(d)]);
    inv_sqrt_alpha[static_cast<size_t>(d)] = 1.0 / sqrt_alpha[static_cast<size_t>(d)];
  }

  // Wk [D, 2J] row-major: cols 0..J-1 are sqrt(alpha) * Y, cols J..2J-1 are Z^T / sqrt(alpha)
  std::vector<double> Wk(static_cast<size_t>(D) * static_cast<size_t>(rank), 0.0);
  for (int d = 0; d < D; ++d) {
    const double sa = sqrt_alpha[static_cast<size_t>(d)];
    const double isa = inv_sqrt_alpha[static_cast<size_t>(d)];
    double *row = Wk.data() + static_cast<size_t>(d) * static_cast<size_t>(rank);
    for (int j = 0; j < J; ++j) {
      row[j] = sa * history[static_cast<size_t>(j)].y[static_cast<size_t>(d)];
      row[J + j] = isa * Z[static_cast<size_t>(j) * D + d];
    }
  }

  std::vector<double> Qk(static_cast<size_t>(D) * static_cast<size_t>(rank), 0.0);
  std::vector<double> Rbar(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  tvb::cde::linalg::householder_qr_thin(D, rank, Wk.data(), Qk.data(), Rbar.data());

  // Mkbar [2J, 2J] = [[0, I], [I, C]]
  std::vector<double> Mkbar(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  for (int i = 0; i < J; ++i) {
    Mkbar[static_cast<size_t>(i) * rank + (J + i)] = 1.0;
    Mkbar[static_cast<size_t>(J + i) * rank + i] = 1.0;
    for (int j = 0; j < J; ++j) {
      Mkbar[static_cast<size_t>(J + i) * rank + (J + j)] =
          C[static_cast<size_t>(i) * J + j];
    }
  }

  // P = Rbar * Mkbar * Rbar^T + I_rank
  std::vector<double> RM(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  tvb::cde::linalg::gemm_nn<double>(rank, rank, rank, Rbar.data(), Mkbar.data(),
                                    RM.data());
  std::vector<double> P(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  tvb::cde::linalg::gemm_nt<double>(rank, rank, rank, RM.data(), Rbar.data(),
                                    P.data());
  for (int i = 0; i < rank; ++i) {
    P[static_cast<size_t>(i) * rank + i] += 1.0;
  }
  for (int i = 0; i < rank; ++i) {
    for (int j = i + 1; j < rank; ++j) {
      const double avg = 0.5 * (P[static_cast<size_t>(i) * rank + j] +
                                P[static_cast<size_t>(j) * rank + i]);
      P[static_cast<size_t>(i) * rank + j] = avg;
      P[static_cast<size_t>(j) * rank + i] = avg;
    }
  }

  out.use_full = false;
  out.rank = rank;
  out.L_lower.assign(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  if (!tvb::cde::linalg::llt_cholesky_regularized(rank, P.data(),
                                                  out.L_lower.data())) {
    return false;
  }
  double ld = 0.0;
  for (int i = 0; i < rank; ++i) {
    const double lii = out.L_lower[static_cast<size_t>(i) * rank + i];
    if (!(lii > 0.0) || !std::isfinite(lii)) return false;
    ld += std::log(lii);
  }
  for (int d = 0; d < D; ++d) {
    ld += 0.5 * std::log(alpha[static_cast<size_t>(d)]);
  }
  out.log_det_chol = ld;
  out.Qk = std::move(Qk);

  // x_center = x_k - (alpha*g + alpha*(Y * (Z*g)) + Z^T*(Y^T*(alpha*g) + C*(Z*g)))
  std::vector<double> zg(static_cast<size_t>(J), 0.0);
  for (int j = 0; j < J; ++j) {
    zg[static_cast<size_t>(j)] =
        dot_vec(Z.data() + static_cast<size_t>(j) * D, grad_est.data(), D);
  }
  std::vector<double> ag(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    ag[static_cast<size_t>(d)] =
        alpha[static_cast<size_t>(d)] * grad_est[static_cast<size_t>(d)];
  }
  std::vector<double> inner_j(static_cast<size_t>(J), 0.0);
  for (int j = 0; j < J; ++j) {
    double acc = dot_vec(history[static_cast<size_t>(j)].y.data(), ag.data(), D);
    for (int k = 0; k < J; ++k) {
      acc += C[static_cast<size_t>(j) * J + k] * zg[static_cast<size_t>(k)];
    }
    inner_j[static_cast<size_t>(j)] = acc;
  }

  out.x_center.resize(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    double y_zg_d = 0.0;
    double zt_in_d = 0.0;
    for (int j = 0; j < J; ++j) {
      y_zg_d += history[static_cast<size_t>(j)].y[static_cast<size_t>(d)] *
                zg[static_cast<size_t>(j)];
      zt_in_d += Z[static_cast<size_t>(j) * D + d] * inner_j[static_cast<size_t>(j)];
    }
    const double step_d = ag[static_cast<size_t>(d)] +
                          alpha[static_cast<size_t>(d)] * y_zg_d + zt_in_d;
    out.x_center[static_cast<size_t>(d)] = point_est[static_cast<size_t>(d)] - step_d;
    if (!std::isfinite(out.x_center[static_cast<size_t>(d)])) return false;
  }
  return true;
}

inline void sample_taylor_draw(const TaylorApprox &ta, const double *u_std,
                               double *x_out, double &lp_approx_out) {
  constexpr double kLogTwoPi = 1.837877066409345483560659472811;
  const int D = ta.dim;
  const double sq_u = sq_norm_vec(u_std, D);
  lp_approx_out =
      -ta.log_det_chol - 0.5 * (sq_u + static_cast<double>(D) * kLogTwoPi);

  if (ta.use_full) {
    for (int i = 0; i < D; ++i) {
      double acc = ta.x_center[static_cast<size_t>(i)];
      const double *l_row = ta.L_lower.data() + static_cast<size_t>(i) * D;
      for (int j = 0; j <= i; ++j) acc += l_row[j] * u_std[j];
      x_out[i] = acc;
    }
    return;
  }

  const int r = ta.rank;
  constexpr int kStackRankMax = 64;
  std::array<double, kStackRankMax> qtu_stack{};
  std::array<double, kStackRankMax> lmq_stack{};
  std::vector<double> qtu_heap;
  std::vector<double> lmq_heap;
  double *qtu = nullptr;
  double *lmq = nullptr;
  if (r <= kStackRankMax) {
    qtu = qtu_stack.data();
    lmq = lmq_stack.data();
  } else {
    qtu_heap.assign(static_cast<size_t>(r), 0.0);
    lmq_heap.assign(static_cast<size_t>(r), 0.0);
    qtu = qtu_heap.data();
    lmq = lmq_heap.data();
  }
  for (int d = 0; d < D; ++d) {
    const double ud = u_std[d];
    const double *q_row = ta.Qk.data() + static_cast<size_t>(d) * r;
    for (int j = 0; j < r; ++j) qtu[j] += q_row[j] * ud;
  }
  for (int i = 0; i < r; ++i) {
    const double *l_row = ta.L_lower.data() + static_cast<size_t>(i) * r;
    double acc = 0.0;
    for (int j = 0; j <= i; ++j) {
      const double lij = (i == j) ? (l_row[j] - 1.0) : l_row[j];
      acc += lij * qtu[j];
    }
    lmq[i] = acc;
  }
  for (int d = 0; d < D; ++d) {
    const double *q_row = ta.Qk.data() + static_cast<size_t>(d) * r;
    const double q_lmq = dot_vec(q_row, lmq, r);
    x_out[d] = ta.x_center[static_cast<size_t>(d)] +
               ta.sqrt_alpha[static_cast<size_t>(d)] * (q_lmq + u_std[d]);
  }
}

// Compute diagonal (and optional D x D dense) covariance implied by TaylorApprox.
inline void taylor_covariance(const TaylorApprox &ta,
                              std::vector<double> &diag_out,
                              std::vector<double> *dense_out = nullptr) {
  const int D = ta.dim;
  diag_out.assign(static_cast<size_t>(D), 0.0);
  if (dense_out != nullptr) {
    dense_out->assign(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
  }
  if (ta.use_full) {
    for (int i = 0; i < D; ++i) {
      const double *li = ta.L_lower.data() + static_cast<size_t>(i) * D;
      double dval = 0.0;
      for (int k = 0; k <= i; ++k) dval += li[k] * li[k];
      diag_out[static_cast<size_t>(i)] = std::max(1e-12, dval);
      if (dense_out != nullptr) {
        (*dense_out)[static_cast<size_t>(i) * D + i] = diag_out[static_cast<size_t>(i)];
        for (int j = 0; j < i; ++j) {
          const double *lj = ta.L_lower.data() + static_cast<size_t>(j) * D;
          double cov_ij = 0.0;
          for (int k = 0; k <= j; ++k) cov_ij += li[k] * lj[k];
          (*dense_out)[static_cast<size_t>(i) * D + j] = cov_ij;
          (*dense_out)[static_cast<size_t>(j) * D + i] = cov_ij;
        }
      }
    }
    return;
  }

  // Sparse covariance: diag(alpha)^{1/2} * (I + Qk * (L_P * L_P^T - I) * Qk^T) * diag(alpha)^{1/2}
  const int r = ta.rank;
  std::vector<double> P_m_I(static_cast<size_t>(r) * static_cast<size_t>(r), 0.0);
  for (int i = 0; i < r; ++i) {
    const double *li = ta.L_lower.data() + static_cast<size_t>(i) * r;
    for (int j = 0; j <= i; ++j) {
      const double *lj = ta.L_lower.data() + static_cast<size_t>(j) * r;
      double acc = 0.0;
      for (int k = 0; k <= j; ++k) acc += li[k] * lj[k];
      if (i == j) acc -= 1.0;
      P_m_I[static_cast<size_t>(i) * r + j] = acc;
      P_m_I[static_cast<size_t>(j) * r + i] = acc;
    }
  }
  std::vector<double> QP(static_cast<size_t>(D) * static_cast<size_t>(r), 0.0);
  tvb::cde::linalg::gemm_nn<double>(D, r, r, ta.Qk.data(), P_m_I.data(), QP.data());
  for (int i = 0; i < D; ++i) {
    const double ai = ta.alpha[static_cast<size_t>(i)];
    const double qpq = dot_vec(QP.data() + static_cast<size_t>(i) * r,
                               ta.Qk.data() + static_cast<size_t>(i) * r, r);
    diag_out[static_cast<size_t>(i)] = std::max(1e-12, ai * (1.0 + qpq));
  }
  if (dense_out != nullptr) {
    tvb::cde::linalg::gemm_nt<double>(D, D, r, QP.data(), ta.Qk.data(),
                                      dense_out->data());
    for (int i = 0; i < D; ++i) {
      const double sai = std::sqrt(ta.alpha[static_cast<size_t>(i)]);
      for (int j = 0; j < D; ++j) {
        const double saj = std::sqrt(ta.alpha[static_cast<size_t>(j)]);
        const double base = (*dense_out)[static_cast<size_t>(i) * D + j] +
                            (i == j ? 1.0 : 0.0);
        (*dense_out)[static_cast<size_t>(i) * D + j] = sai * base * saj;
      }
    }
  }
}

inline std::pair<double, double> gpd_fit_eb(const double *x_asc, size_t N,
                                            size_t min_grid_pts = 30u) {
  constexpr double kPrior = 3.0;
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  if (N < 5u || x_asc == nullptr) return {kNan, kNan};
  size_t q_idx = static_cast<size_t>(
      std::floor(static_cast<double>(N) / 4.0 + 0.5));
  if (q_idx > 0u) --q_idx;
  if (q_idx >= N) q_idx = N - 1u;
  const double x0 = x_asc[0];
  const double x_qt = x_asc[q_idx];
  const double x_max = x_asc[N - 1u];
  if (!(x_qt > x0) || !(x_max > 0.0) || !std::isfinite(x0) ||
      !std::isfinite(x_qt) || !std::isfinite(x_max)) {
    return {kNan, kNan};
  }
  double mean_x = 0.0;
  for (size_t i = 0u; i < N; ++i) mean_x += x_asc[i];
  mean_x /= static_cast<double>(N);
  if (!(mean_x > 0.0) || !std::isfinite(mean_x)) return {kNan, kNan};

  const size_t M = min_grid_pts +
                   static_cast<size_t>(std::floor(std::sqrt(static_cast<double>(N))));
  std::vector<double> theta(M);
  std::vector<double> l_theta(M);
  const double inv_x_max = 1.0 / x_max;
  const double denom_qt = kPrior * x_qt;
  for (size_t m = 0u; m < M; ++m) {
    const double th =
        inv_x_max +
        (1.0 - std::sqrt(static_cast<double>(M) / (static_cast<double>(m) + 0.5))) /
            denom_qt;
    theta[m] = th;
    if (std::fabs(th) < 1e-12) {
      l_theta[m] = -static_cast<double>(N) * (std::log(mean_x) + 1.0);
      continue;
    }
    double k_sum = 0.0;
    for (size_t i = 0u; i < N; ++i) {
      const double u = -th * x_asc[i];
      if (!(u > -1.0)) return {kNan, kNan};
      k_sum += std::log1p(u);
    }
    const double km = k_sum / static_cast<double>(N);
    if (std::fabs(km) < 1e-15 || !std::isfinite(km)) {
      l_theta[m] = -static_cast<double>(N) * (std::log(mean_x) + 1.0);
    } else {
      const double ratio = -th / km;
      if (!(ratio > 0.0) || !std::isfinite(ratio)) return {kNan, kNan};
      l_theta[m] = static_cast<double>(N) * (std::log(ratio) - km - 1.0);
    }
  }
  const double lse = tvb::cde::linalg::logsumexp(l_theta.data(), static_cast<int>(M));
  if (!std::isfinite(lse)) return {kNan, kNan};

  double theta_hat = 0.0;
  for (size_t m = 0u; m < M; ++m) {
    theta_hat += theta[m] * std::exp(l_theta[m] - lse);
  }
  if (!std::isfinite(theta_hat)) return {kNan, kNan};

  double k = 0.0;
  double sigma = mean_x;
  if (std::fabs(theta_hat) >= 1e-15) {
    double k_sum = 0.0;
    for (size_t i = 0u; i < N; ++i) {
      const double u = -theta_hat * x_asc[i];
      if (!(u > -1.0)) return {kNan, kNan};
      k_sum += std::log1p(u);
    }
    k = k_sum / static_cast<double>(N);
    sigma = -k / theta_hat;
  }
  constexpr double kShrinkN = 10.0;
  const double n_d = static_cast<double>(N);
  const double k_weighted = (k * n_d + kShrinkN * 0.5) / (n_d + kShrinkN);
  if (!std::isfinite(sigma) || !(sigma > 0.0) || !std::isfinite(k_weighted)) {
    return {kNan, kNan};
  }
  return {sigma, k_weighted};
}

}  // namespace pf_detail

// ---------------------------------------------------------------------------
// Public PSIS Types & Function
// ---------------------------------------------------------------------------

struct PsisResult {
  std::vector<double> weights;      // normalized weights summing to 1.0
  std::vector<double> log_weights;  // smoothed, truncated log weights (<= 0)
  double pareto_k = std::numeric_limits<double>::quiet_NaN();
};

// Pareto Smoothed Importance Sampling (Vehtari et al. 2024; Stan psis.hpp).
inline PsisResult psis_smooth_weights(const double *log_ratios, size_t n) {
  if (n == 0u || log_ratios == nullptr) {
    throw std::invalid_argument(
        "psis_smooth_weights: require non-empty log_ratios");
  }

  double max_lr = -std::numeric_limits<double>::infinity();
  size_t n_finite = 0u;
  for (size_t i = 0u; i < n; ++i) {
    const double v = log_ratios[i];
    if (std::isfinite(v)) {
      ++n_finite;
      if (v > max_lr) max_lr = v;
    } else if (std::isnan(v) || v > 0.0) {
      throw std::invalid_argument(
          "psis_smooth_weights: log_ratios contains NaN or +Inf");
    }
  }
  if (n_finite == 0u) {
    throw std::runtime_error(
        "psis_smooth_weights: all importance log-ratios are non-finite");
  }

  PsisResult out;
  out.log_weights.resize(n);
  for (size_t i = 0u; i < n; ++i) {
    out.log_weights[i] = std::isfinite(log_ratios[i])
                             ? (log_ratios[i] - max_lr)
                             : -std::numeric_limits<double>::infinity();
  }

  const size_t tail_len = static_cast<size_t>(std::floor(
      std::min(0.2 * static_cast<double>(n_finite),
               3.0 * std::sqrt(static_cast<double>(n_finite)))));

  if (tail_len >= 5u && n_finite > tail_len + 1u) {
    std::vector<std::pair<double, size_t>> finite_items;
    finite_items.reserve(n_finite);
    for (size_t i = 0u; i < n; ++i) {
      if (std::isfinite(out.log_weights[i])) {
        finite_items.emplace_back(out.log_weights[i], i);
      }
    }
    const size_t k_top = tail_len + 1u;
    const size_t split = finite_items.size() - k_top;
    std::nth_element(finite_items.begin(),
                     finite_items.begin() + static_cast<ptrdiff_t>(split),
                     finite_items.end(),
                     [](const auto &a, const auto &b) {
                       return a.first < b.first;
                     });
    std::sort(finite_items.begin() + static_cast<ptrdiff_t>(split),
              finite_items.end(),
              [](const auto &a, const auto &b) {
                return a.first < b.first;
              });

    const double cutoff = finite_items[split].first;
    const double lw_min = finite_items[split + 1u].first;
    const double lw_max = finite_items.back().first;
    if ((lw_max - lw_min) > std::numeric_limits<double>::min() * 10.0) {
      const double exp_cutoff = std::exp(cutoff);
      std::vector<double> x_tail(tail_len);
      for (size_t i = 0u; i < tail_len; ++i) {
        x_tail[i] = std::exp(finite_items[split + 1u + i].first) - exp_cutoff;
      }
      const auto fit = pf_detail::gpd_fit_eb(x_tail.data(), tail_len);
      const double sigma = fit.first;
      const double k = fit.second;
      out.pareto_k = k;
      if (std::isfinite(k) && std::isfinite(sigma) && sigma > 0.0) {
        for (size_t i = 0u; i < tail_len; ++i) {
          const double p = (static_cast<double>(i) + 0.5) /
                           static_cast<double>(tail_len);
          const double q =
              (std::fabs(k) < 1e-12)
                  ? (-sigma * std::log1p(-p))
                  : (sigma * std::expm1(-k * std::log1p(-p)) / k);
          const double sm = std::log(std::max(1e-300, q + exp_cutoff));
          out.log_weights[finite_items[split + 1u + i].second] = sm;
        }
      }
    }
  }

  out.weights.resize(n);
  double w_sum = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    if (std::isfinite(out.log_weights[i])) {
      if (out.log_weights[i] > 0.0) out.log_weights[i] = 0.0;
      const double w = std::exp(out.log_weights[i]);
      out.weights[i] = w;
      w_sum += w;
    } else {
      out.weights[i] = 0.0;
    }
  }
  if (!(w_sum > 0.0) || !std::isfinite(w_sum)) {
    throw std::runtime_error(
        "psis_smooth_weights: importance weight normalization failed");
  }
  const double inv_sum = 1.0 / w_sum;
  for (size_t i = 0u; i < n; ++i) out.weights[i] *= inv_sum;
  return out;
}

// ---------------------------------------------------------------------------
// L-BFGS MAP Optimizer Config & Result
// ---------------------------------------------------------------------------

struct LbfgsConfig {
  int max_iters = 200;
  int history_size = 5;
  double init_alpha = 1e-3;
  double tol_obj = 1e-12;
  double tol_rel_obj = 1e4;
  double tol_grad = 1e-8;
  double tol_rel_grad = 1e3;
  double tol_param = 1e-8;
  double init_radius = 0.0;
  uint64_t seed = 0u;
  bool save_trajectory = false;
};

struct LbfgsResult {
  std::vector<double> u_opt;
  double lp = 0.0;
  double grad_norm = 0.0;
  std::vector<double> grad_opt;
  int n_iters = 0;
  int term_code = 0;
  uint64_t n_grad_evals = 0u;
  bool success = false;
  std::string message;
  std::vector<double> trajectory_u;     // row-major [T, D] when save_trajectory=true
  std::vector<double> trajectory_lp;    // [T]
  std::vector<double> trajectory_grad;  // row-major [T, D], grad_u log p(u_t)
};

inline LbfgsResult run_lbfgs(const PosteriorModel &model, const LbfgsConfig &cfg,
                             const double *u_init = nullptr,
                             const std::atomic<bool> *cancel_flag = nullptr) {
  const int D = model.dim();
  if (D <= 0) throw std::invalid_argument("run_lbfgs: dim must be > 0");
  if (cfg.max_iters <= 0 || cfg.history_size <= 0) {
    throw std::invalid_argument(
        "run_lbfgs: max_iters and history_size must be > 0");
  }
  if (!std::isfinite(cfg.init_alpha) || !(cfg.init_alpha > 0.0)) {
    throw std::invalid_argument("run_lbfgs: init_alpha must be finite > 0");
  }
  if (!std::isfinite(cfg.tol_obj) || cfg.tol_obj < 0.0 ||
      !std::isfinite(cfg.tol_rel_obj) || cfg.tol_rel_obj < 0.0 ||
      !std::isfinite(cfg.tol_grad) || cfg.tol_grad < 0.0 ||
      !std::isfinite(cfg.tol_rel_grad) || cfg.tol_rel_grad < 0.0 ||
      !std::isfinite(cfg.tol_param) || cfg.tol_param < 0.0) {
    throw std::invalid_argument("run_lbfgs: tolerances must be finite >= 0");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0) {
    throw std::invalid_argument(
        "run_lbfgs: init_radius must be finite >= 0");
  }

  auto check_cancel = [cancel_flag]() {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_relaxed)) {
      throw CancelledError("run_lbfgs: cancelled");
    }
  };

  PhiloxStream rng(cfg.seed, 0x4C424647ull);
  std::vector<double> xk(static_cast<size_t>(D));
  std::vector<double> gk(static_cast<size_t>(D));
  double lp0 = 0.0;
  uint64_t n_gevals = 0u;
  initialize_unconstrained(model, u_init, cfg.init_radius, 100, rng, xk.data(),
                           &lp0, gk.data(), &n_gevals);
  double fk = -lp0;
  for (int d = 0; d < D; ++d) gk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];

  std::vector<double> traj_u;
  std::vector<double> traj_lp;
  std::vector<double> traj_grad;
  auto record_traj = [&](const std::vector<double> &x_cur, double f_cur,
                         const std::vector<double> &g_neg_cur) {
    if (!cfg.save_trajectory) return;
    traj_u.insert(traj_u.end(), x_cur.begin(), x_cur.end());
    traj_lp.push_back(-f_cur);
    const size_t offset = traj_grad.size();
    traj_grad.resize(offset + static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) {
      traj_grad[offset + static_cast<size_t>(d)] =
          -g_neg_cur[static_cast<size_t>(d)];
    }
  };
  record_traj(xk, fk, gk);

  auto func = [&](const std::vector<double> &u, double &f_out,
                  std::vector<double> &g_out) -> int {
    check_cancel();
    ++n_gevals;
    double lp_val = 0.0;
    if (!model.eval_log_prob_and_grad(u.data(), lp_val, g_out.data())) {
      return 1;
    }
    f_out = -lp_val;
    if (!std::isfinite(f_out)) return 2;
    for (int d = 0; d < D; ++d) {
      const double gi = -g_out[static_cast<size_t>(d)];
      if (!std::isfinite(gi)) return 3;
      g_out[static_cast<size_t>(d)] = gi;
    }
    return 0;
  };

  std::vector<double> pk(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];

  std::vector<double> xk_1(static_cast<size_t>(D));
  std::vector<double> gk_1(static_cast<size_t>(D));
  std::vector<double> pk_1(static_cast<size_t>(D));
  std::vector<double> sk(static_cast<size_t>(D));
  std::vector<double> yk(static_cast<size_t>(D));
  double fk_1 = fk;
  double alpha = cfg.init_alpha;
  double alphak_1 = cfg.init_alpha;
  pf_detail::LbfgsHistory qn(static_cast<size_t>(cfg.history_size));

  int ret = 0;
  int it_num = 0;
  const double eps_m = std::numeric_limits<double>::epsilon();

  if (pf_detail::norm_vec(gk.data(), D) < cfg.tol_grad) {
    ret = 30;  // TERM_ABSGRAD
  }

  while (ret == 0) {
    check_cancel();
    ++it_num;
    int reset_b = (it_num == 1) ? 1 : 0;

    for (;;) {
      if (reset_b != 0) {
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      } else if (pf_detail::dot_vec(pk.data(), gk.data(), D) >= 0.0) {
        reset_b = 2;
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      }
      if (it_num > 1 && reset_b != 2) {
        const double df0_prev = pf_detail::dot_vec(gk_1.data(), pk_1.data(), D);
        const double df1_cur = pf_detail::dot_vec(gk.data(), pk_1.data(), D);
        const double ci = pf_detail::cubic_interp(df0_prev, alphak_1, fk - fk_1,
                                                  df1_cur, 1e-12, 1.0);
        alpha = std::min(1.0, 1.01 * ci);
        if (!(alpha > 0.0) || !std::isfinite(alpha)) alpha = cfg.init_alpha;
      } else {
        alpha = cfg.init_alpha;
      }

      const int ls_ret = pf_detail::wolfe_line_search(
          func, alpha, xk_1, fk_1, gk_1, pk, xk, fk, gk, 1e-4, 0.9, 1e-12, 20,
          10);
      if (ls_ret != 0) {
        if (reset_b != 0) {
          ret = -1;
          break;
        }
        reset_b = 2;
        continue;
      }
      break;
    }

    if (ret == -1) break;

    std::swap(fk, fk_1);
    xk.swap(xk_1);
    gk.swap(gk_1);
    pk.swap(pk_1);
    record_traj(xk, fk, gk);

    for (int d = 0; d < D; ++d) {
      sk[static_cast<size_t>(d)] =
          xk[static_cast<size_t>(d)] - xk_1[static_cast<size_t>(d)];
      yk[static_cast<size_t>(d)] =
          gk[static_cast<size_t>(d)] - gk_1[static_cast<size_t>(d)];
    }

    const double grad_norm = pf_detail::norm_vec(gk.data(), D);
    const double step_norm = pf_detail::norm_vec(sk.data(), D);

    if (reset_b != 0) {
      const double b0_fact = qn.update(yk, sk, true);
      for (int d = 0; d < D; ++d) pk_1[static_cast<size_t>(d)] /= b0_fact;
      alphak_1 = alpha * b0_fact;
    } else {
      qn.update(yk, sk, false);
      alphak_1 = alpha;
    }
    qn.search_direction(pk, gk);
    if (!(pf_detail::dot_vec(pk.data(), gk.data(), D) < 0.0)) {
      qn.clear();
      for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
    }

    const double rel_obj = std::fabs(fk_1 - fk) /
                           std::max({std::fabs(fk_1), std::fabs(fk), 1.0});
    const double rel_grad =
        -pf_detail::dot_vec(pk.data(), gk.data(), D) / std::max(std::fabs(fk), 1.0);

    if (std::fabs(fk_1 - fk) < cfg.tol_obj) {
      ret = 20;
    } else if (grad_norm < cfg.tol_grad) {
      ret = 30;
    } else if (step_norm < cfg.tol_param) {
      ret = 10;
    } else if (it_num >= cfg.max_iters) {
      ret = 40;
    } else if (rel_obj < cfg.tol_rel_obj * eps_m) {
      ret = 21;
    } else if (rel_grad < cfg.tol_rel_grad * eps_m) {
      ret = 31;
    }
  }

  LbfgsResult res;
  res.grad_opt.resize(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    res.grad_opt[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
  }
  res.u_opt = std::move(xk);
  res.lp = -fk;
  res.grad_norm = pf_detail::norm_vec(gk.data(), D);
  res.n_iters = it_num;
  res.term_code = ret;
  res.n_grad_evals = n_gevals;
  res.success = (ret > 0);
  res.message = (ret == 40) ? "L-BFGS reached max_iters"
                : ((ret > 0) ? "L-BFGS converged"
                             : "L-BFGS line search terminated");
  if (cfg.save_trajectory) {
    res.trajectory_u = std::move(traj_u);
    res.trajectory_lp = std::move(traj_lp);
    res.trajectory_grad = std::move(traj_grad);
  }
  return res;
}

// ---------------------------------------------------------------------------
// Pathfinder Config & Result
// ---------------------------------------------------------------------------

struct PathfinderConfig {
  int num_paths = 4;
  int num_draws = 1000;
  int num_psis_draws = 1000;
  int num_elbo_draws = 25;
  int max_lbfgs_iters = 200;
  int history_size = 5;
  double init_alpha = 1e-3;
  double tol_obj = 1e-12;
  double tol_rel_obj = 1e4;
  double tol_grad = 1e-8;
  double tol_rel_grad = 1e3;
  double tol_param = 1e-8;
  double init_radius = 2.0;
  bool psis_resample = true;
  int n_threads = 0;
  uint64_t seed = 0u;
};

struct PathfinderResult {
  std::vector<double> draws;             // [n_out_draws, D] row-major
  std::vector<double> lp;                // [n_out_draws]
  std::vector<double> lp_approx;         // [n_out_draws]
  double elbo = -std::numeric_limits<double>::infinity();
  std::vector<double> path_elbos;        // [num_paths]
  double pareto_k = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> psis_weights;      // [n_candidate_draws]
  std::vector<double> inv_metric_diag;   // [D]
  std::vector<double> inv_metric_dense;  // [D*D] when D <= 512
  int dim = 0;
  int n_out_draws = 0;
  int num_paths_succeeded = 0;
  uint64_t n_grad_evals = 0u;
  uint64_t n_lp_evals = 0u;
};

namespace pf_detail {

struct SinglePathOutput {
  bool ok = false;
  bool full_elbo = false;
  double elbo = -std::numeric_limits<double>::infinity();
  std::vector<double> draws;      // [num_draws, D]
  std::vector<double> lp;         // [num_draws]
  std::vector<double> lp_approx;  // [num_draws]
  std::vector<double> lp_ratios;  // [num_draws]
  TaylorApprox taylor;
  uint64_t n_grad_evals = 0u;
  uint64_t n_lp_evals = 0u;
};

inline SinglePathOutput run_single_pathfinder(
    const PosteriorModel &model, const PathfinderConfig &cfg, int path_idx,
    const double *u_init_opt, const std::atomic<bool> *cancel_flag,
    const std::atomic<bool> *stop_flag = nullptr) {
  const int D = model.dim();
  SinglePathOutput out;
  auto check_cancel = [cancel_flag, stop_flag]() {
    if ((cancel_flag != nullptr &&
         cancel_flag->load(std::memory_order_relaxed)) ||
        (stop_flag != nullptr &&
         stop_flag->load(std::memory_order_relaxed))) {
      throw CancelledError("run_pathfinder: cancelled");
    }
  };

  PhiloxStream rng(
      cfg.seed, 0x5041544800000000ull | static_cast<uint64_t>(path_idx + 1));
  std::vector<double> xk(static_cast<size_t>(D));
  std::vector<double> gk(static_cast<size_t>(D));
  double lp0 = 0.0;
  try {
    initialize_unconstrained(model, u_init_opt, cfg.init_radius, 100, rng,
                             xk.data(), &lp0, gk.data());
  } catch (const InitializationError &) {
    return out;
  } catch (const std::domain_error &) {
    return out;
  }
  double fk = -lp0;
  for (int d = 0; d < D; ++d) gk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];

  uint64_t n_gevals = 1u;
  uint64_t n_lpevals = 0u;
  auto func = [&](const std::vector<double> &u, double &f_out,
                  std::vector<double> &g_out) -> int {
    check_cancel();
    ++n_gevals;
    double lp_val = 0.0;
    if (!model.eval_log_prob_and_grad(u.data(), lp_val, g_out.data())) {
      return 1;
    }
    f_out = -lp_val;
    if (!std::isfinite(f_out)) return 2;
    for (int d = 0; d < D; ++d) {
      const double gi = -g_out[static_cast<size_t>(d)];
      if (!std::isfinite(gi)) return 3;
      g_out[static_cast<size_t>(d)] = gi;
    }
    return 0;
  };

  std::vector<double> pk(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
  std::vector<double> xk_1(static_cast<size_t>(D));
  std::vector<double> gk_1(static_cast<size_t>(D));
  std::vector<double> pk_1(static_cast<size_t>(D));
  std::vector<double> sk(static_cast<size_t>(D));
  std::vector<double> yk(static_cast<size_t>(D));
  double fk_1 = fk;
  double alpha_ls = cfg.init_alpha;
  double alphak_1 = cfg.init_alpha;

  pf_detail::LbfgsHistory qn(static_cast<size_t>(cfg.history_size));
  std::vector<CurvePair> pf_hist;
  pf_hist.reserve(static_cast<size_t>(cfg.history_size));
  std::vector<double> alpha_diag(static_cast<size_t>(D), 1.0);

  TaylorApprox best_taylor;
  double best_elbo = -std::numeric_limits<double>::infinity();
  bool have_best = false;
  TaylorApprox fallback_taylor;
  double fallback_elbo = -std::numeric_limits<double>::infinity();
  bool have_fallback = false;

  std::vector<double> elbo_u_std(static_cast<size_t>(D));
  std::vector<double> elbo_x_draw(static_cast<size_t>(D));
  auto eval_elbo = [&](const TaylorApprox &ta, double &elbo_full_out,
                       double &elbo_partial_out) -> bool {
    const int K = cfg.num_elbo_draws;
    double sum_ratio = 0.0;
    int n_fin = 0;
    for (int m = 0; m < K; ++m) {
      check_cancel();
      for (int d = 0; d < D; ++d) {
        elbo_u_std[static_cast<size_t>(d)] = rng.standard_normal();
      }
      double lq = 0.0;
      sample_taylor_draw(ta, elbo_u_std.data(), elbo_x_draw.data(), lq);
      double lp_val = 0.0;
      ++n_lpevals;
      if (model.eval_log_prob(elbo_x_draw.data(), lp_val) &&
          std::isfinite(lp_val) && std::isfinite(lq)) {
        sum_ratio += (lp_val - lq);
        ++n_fin;
      }
    }
    if (n_fin == 0) {
      elbo_full_out = -std::numeric_limits<double>::infinity();
      elbo_partial_out = -std::numeric_limits<double>::infinity();
      return false;
    }
    elbo_partial_out = sum_ratio / static_cast<double>(n_fin);
    elbo_full_out = (n_fin == K)
                        ? elbo_partial_out
                        : -std::numeric_limits<double>::infinity();
    return n_fin == K;
  };

  int ret = 0;
  int it_num = 0;
  const double eps_m = std::numeric_limits<double>::epsilon();

  // If already at mode before taking an L-BFGS step, seed an initial Taylor approx.
  if (norm_vec(gk.data(), D) < cfg.tol_grad) {
    TaylorApprox ta;
    if (build_taylor_approx(pf_hist, alpha_diag, xk, gk, ta)) {
      double e_full = 0.0, e_part = 0.0;
      if (eval_elbo(ta, e_full, e_part)) {
        best_elbo = e_full;
        best_taylor = std::move(ta);
        have_best = true;
      } else if (std::isfinite(e_part)) {
        fallback_elbo = e_part;
        fallback_taylor = std::move(ta);
        have_fallback = true;
      }
    }
    ret = 30;
  }

  while (ret == 0) {
    check_cancel();
    ++it_num;
    int reset_b = (it_num == 1) ? 1 : 0;

    for (;;) {
      if (reset_b != 0) {
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      } else if (dot_vec(pk.data(), gk.data(), D) >= 0.0) {
        reset_b = 2;
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      }
      if (it_num > 1 && reset_b != 2) {
        const double df0_prev = dot_vec(gk_1.data(), pk_1.data(), D);
        const double df1_cur = dot_vec(gk.data(), pk_1.data(), D);
        const double ci =
            cubic_interp(df0_prev, alphak_1, fk - fk_1, df1_cur, 1e-12, 1.0);
        alpha_ls = std::min(1.0, 1.01 * ci);
        if (!(alpha_ls > 0.0) || !std::isfinite(alpha_ls)) {
          alpha_ls = cfg.init_alpha;
        }
      } else {
        alpha_ls = cfg.init_alpha;
      }

      const int ls_ret = wolfe_line_search(
          func, alpha_ls, xk_1, fk_1, gk_1, pk, xk, fk, gk, 1e-4, 0.9, 1e-12,
          20, 10);
      if (ls_ret != 0) {
        if (reset_b != 0) {
          ret = -1;
          break;
        }
        reset_b = 2;
        continue;
      }
      break;
    }

    if (ret == -1) break;

    std::swap(fk, fk_1);
    xk.swap(xk_1);
    gk.swap(gk_1);
    pk.swap(pk_1);

    for (int d = 0; d < D; ++d) {
      sk[static_cast<size_t>(d)] =
          xk[static_cast<size_t>(d)] - xk_1[static_cast<size_t>(d)];
      yk[static_cast<size_t>(d)] =
          gk[static_cast<size_t>(d)] - gk_1[static_cast<size_t>(d)];
    }

    if (check_curve(yk, sk)) {
      form_diag(alpha_diag, yk, sk);
      if (pf_hist.size() == static_cast<size_t>(cfg.history_size)) {
        pf_hist.erase(pf_hist.begin());
      }
      pf_hist.push_back(CurvePair{sk, yk});
    }

    if (!pf_hist.empty()) {
      TaylorApprox ta;
      if (build_taylor_approx(pf_hist, alpha_diag, xk, gk, ta)) {
        double e_full = 0.0, e_part = 0.0;
        if (eval_elbo(ta, e_full, e_part)) {
          if (!have_best || e_full > best_elbo) {
            best_elbo = e_full;
            best_taylor = std::move(ta);
            have_best = true;
          }
        } else if (std::isfinite(e_part) &&
                   (!have_fallback || e_part > fallback_elbo)) {
          fallback_elbo = e_part;
          fallback_taylor = std::move(ta);
          have_fallback = true;
        }
      }
    }

    if (reset_b != 0) {
      const double b0_fact = qn.update(yk, sk, true);
      for (int d = 0; d < D; ++d) pk_1[static_cast<size_t>(d)] /= b0_fact;
      alphak_1 = alpha_ls * b0_fact;
    } else {
      qn.update(yk, sk, false);
      alphak_1 = alpha_ls;
    }
    qn.search_direction(pk, gk);
    if (!(dot_vec(pk.data(), gk.data(), D) < 0.0)) {
      qn.clear();
      for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
    }

    const double grad_norm = norm_vec(gk.data(), D);
    const double step_norm = norm_vec(sk.data(), D);
    const double rel_obj = std::fabs(fk_1 - fk) /
                           std::max({std::fabs(fk_1), std::fabs(fk), 1.0});
    const double rel_grad =
        -dot_vec(pk.data(), gk.data(), D) / std::max(std::fabs(fk), 1.0);

    if (std::fabs(fk_1 - fk) < cfg.tol_obj) {
      ret = 20;
    } else if (grad_norm < cfg.tol_grad) {
      ret = 30;
    } else if (step_norm < cfg.tol_param) {
      ret = 10;
    } else if (it_num >= cfg.max_lbfgs_iters) {
      ret = 40;
    } else if (rel_obj < cfg.tol_rel_obj * eps_m) {
      ret = 21;
    } else if (rel_grad < cfg.tol_rel_grad * eps_m) {
      ret = 31;
    }
  }

  bool used_full_elbo = have_best;
  if (!have_best && have_fallback) {
    best_elbo = fallback_elbo;
    best_taylor = std::move(fallback_taylor);
    have_best = true;
  }
  if (!have_best) {
    TaylorApprox ta;
    if (build_taylor_approx(pf_hist, alpha_diag, xk, gk, ta)) {
      double e_full = 0.0, e_part = 0.0;
      if (eval_elbo(ta, e_full, e_part)) {
        used_full_elbo = true;
        best_elbo = e_full;
      } else {
        best_elbo = e_part;
      }
      best_taylor = std::move(ta);
      have_best = std::isfinite(best_elbo);
    }
  }
  if (!have_best) {
    return out;
  }

  const int M = cfg.num_draws;
  out.draws.resize(static_cast<size_t>(M) * static_cast<size_t>(D));
  out.lp.resize(static_cast<size_t>(M));
  out.lp_approx.resize(static_cast<size_t>(M));
  out.lp_ratios.resize(static_cast<size_t>(M));
  std::vector<double> u_std(static_cast<size_t>(D));
  int n_finite_final_draws = 0;
  for (int m = 0; m < M; ++m) {
    check_cancel();
    for (int d = 0; d < D; ++d) {
      u_std[static_cast<size_t>(d)] = rng.standard_normal();
    }
    double lq = 0.0;
    double *dst = out.draws.data() + static_cast<size_t>(m) * D;
    sample_taylor_draw(best_taylor, u_std.data(), dst, lq);
    double lp_val = -std::numeric_limits<double>::infinity();
    ++n_lpevals;
    if (!model.eval_log_prob(dst, lp_val) || !std::isfinite(lp_val)) {
      lp_val = -std::numeric_limits<double>::infinity();
    }
    const bool draw_fin = std::isfinite(lp_val) && std::isfinite(lq);
    if (draw_fin) ++n_finite_final_draws;
    out.lp[static_cast<size_t>(m)] = lp_val;
    out.lp_approx[static_cast<size_t>(m)] = lq;
    out.lp_ratios[static_cast<size_t>(m)] =
        draw_fin ? (lp_val - lq)
                 : -std::numeric_limits<double>::infinity();
  }
  if (n_finite_final_draws == 0) {
    return out;
  }

  out.ok = true;
  out.full_elbo = used_full_elbo;
  out.elbo = best_elbo;
  out.taylor = std::move(best_taylor);
  out.n_grad_evals = n_gevals;
  out.n_lp_evals = n_lpevals;
  return out;
}

}  // namespace pf_detail

// Multi-Path Pathfinder with PSIS resampling and metric estimation.
// `u_inits`: optional pointer to either [D] (single center) or [num_paths, D]
// per-path centers (when `u_inits_rows == cfg.num_paths`, path p uses row p).
inline PathfinderResult run_pathfinder(
    const PosteriorModel &model, const PathfinderConfig &cfg,
    const double *u_inits = nullptr, int u_inits_rows = 0,
    const std::atomic<bool> *cancel_flag = nullptr) {
  const int D = model.dim();
  if (D <= 0) throw std::invalid_argument("run_pathfinder: dim must be > 0");
  if (cfg.num_paths <= 0 || cfg.num_draws <= 0 || cfg.num_psis_draws <= 0 ||
      cfg.num_elbo_draws <= 0 || cfg.max_lbfgs_iters <= 0 ||
      cfg.history_size <= 0) {
    throw std::invalid_argument(
        "run_pathfinder: path/draw/iter/history counts must be > 0");
  }
  if (!std::isfinite(cfg.init_alpha) || !(cfg.init_alpha > 0.0)) {
    throw std::invalid_argument(
        "run_pathfinder: init_alpha must be finite > 0");
  }
  if (!std::isfinite(cfg.tol_obj) || cfg.tol_obj < 0.0 ||
      !std::isfinite(cfg.tol_rel_obj) || cfg.tol_rel_obj < 0.0 ||
      !std::isfinite(cfg.tol_grad) || cfg.tol_grad < 0.0 ||
      !std::isfinite(cfg.tol_rel_grad) || cfg.tol_rel_grad < 0.0 ||
      !std::isfinite(cfg.tol_param) || cfg.tol_param < 0.0) {
    throw std::invalid_argument(
        "run_pathfinder: tolerances must be finite >= 0");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0) {
    throw std::invalid_argument(
        "run_pathfinder: init_radius must be finite >= 0");
  }
  if (u_inits != nullptr && u_inits_rows != 1 &&
      u_inits_rows != cfg.num_paths) {
    throw std::invalid_argument(
        "run_pathfinder: u_inits_rows must be 1 or num_paths");
  }

  std::vector<pf_detail::SinglePathOutput> path_outs(
      static_cast<size_t>(cfg.num_paths));
  std::vector<std::exception_ptr> path_errors(
      static_cast<size_t>(cfg.num_paths));
  std::atomic<bool> any_failed{false};

  tvb::infer::infer_detail::parallel_for_index(
      cfg.num_paths, cfg.n_threads, [&](int64_t p) {
        try {
          if ((cancel_flag != nullptr &&
               cancel_flag->load(std::memory_order_relaxed)) ||
              any_failed.load(std::memory_order_relaxed)) {
            throw CancelledError("run_pathfinder: cancelled");
          }
          const double *u0 = nullptr;
          if (u_inits != nullptr) {
            const int row = (u_inits_rows == cfg.num_paths) ? static_cast<int>(p) : 0;
            u0 = u_inits + static_cast<size_t>(row) * D;
          }
          path_outs[static_cast<size_t>(p)] = pf_detail::run_single_pathfinder(
              model, cfg, static_cast<int>(p), u0, cancel_flag, &any_failed);
        } catch (...) {
          any_failed.store(true, std::memory_order_relaxed);
          path_errors[static_cast<size_t>(p)] = std::current_exception();
        }
      });

  std::exception_ptr first_non_cancel;
  for (int p = 0; p < cfg.num_paths; ++p) {
    if (!path_errors[static_cast<size_t>(p)]) continue;
    try {
      std::rethrow_exception(path_errors[static_cast<size_t>(p)]);
    } catch (const CancelledError &) {
      throw;
    } catch (...) {
      if (!first_non_cancel) first_non_cancel = path_errors[static_cast<size_t>(p)];
    }
  }
  if (first_non_cancel) {
    std::rethrow_exception(first_non_cancel);
  }

  PathfinderResult res;
  res.dim = D;
  res.path_elbos.assign(static_cast<size_t>(cfg.num_paths),
                        -std::numeric_limits<double>::infinity());

  std::vector<int> ok_indices;
  int best_path = -1;
  bool best_is_full = false;
  double best_path_elbo = -std::numeric_limits<double>::infinity();
  for (int p = 0; p < cfg.num_paths; ++p) {
    const auto &po = path_outs[static_cast<size_t>(p)];
    res.n_grad_evals += po.n_grad_evals;
    res.n_lp_evals += po.n_lp_evals;
    if (po.ok) {
      res.path_elbos[static_cast<size_t>(p)] = po.elbo;
      ok_indices.push_back(p);
      if (best_path < 0 ||
          (po.full_elbo && !best_is_full) ||
          (po.full_elbo == best_is_full && po.elbo > best_path_elbo)) {
        best_path = p;
        best_is_full = po.full_elbo;
        best_path_elbo = po.elbo;
      }
    }
  }
  res.num_paths_succeeded = static_cast<int>(ok_indices.size());
  if (ok_indices.empty()) {
    throw std::runtime_error(
        "run_pathfinder: all Pathfinder paths failed to initialize or converge");
  }
  res.elbo = best_path_elbo;

  const size_t n_ok = ok_indices.size();
  const size_t M = static_cast<size_t>(cfg.num_draws);
  const size_t S = n_ok * M;

  std::vector<double> pool_draws(S * static_cast<size_t>(D));
  std::vector<double> pool_lp(S);
  std::vector<double> pool_lp_approx(S);
  std::vector<double> pool_ratios(S);

  for (size_t i = 0u; i < n_ok; ++i) {
    const auto &po = path_outs[static_cast<size_t>(ok_indices[i])];
    std::copy(po.draws.begin(), po.draws.end(),
              pool_draws.data() + i * M * static_cast<size_t>(D));
    std::copy(po.lp.begin(), po.lp.end(), pool_lp.data() + i * M);
    std::copy(po.lp_approx.begin(), po.lp_approx.end(),
              pool_lp_approx.data() + i * M);
    std::copy(po.lp_ratios.begin(), po.lp_ratios.end(),
              pool_ratios.data() + i * M);
  }

  PsisResult psis = psis_smooth_weights(pool_ratios.data(), S);
  res.pareto_k = psis.pareto_k;
  res.psis_weights = std::move(psis.weights);

  // Compute PSIS-weighted metric estimate (shrunk toward I; fallback to best Taylor)
  double sum_w2 = 0.0;
  for (double w : res.psis_weights) sum_w2 += w * w;
  const double n_eff = (sum_w2 > 0.0) ? (1.0 / sum_w2) : 0.0;

  constexpr int kMaxDenseMetricDim = 512;
  if (n_eff >= 5.0 && S >= 2u) {
    std::vector<double> w_mean(static_cast<size_t>(D), 0.0);
    for (size_t s = 0u; s < S; ++s) {
      const double ws = res.psis_weights[s];
      if (ws == 0.0) continue;
      const double *row = pool_draws.data() + s * static_cast<size_t>(D);
      for (int d = 0; d < D; ++d) w_mean[static_cast<size_t>(d)] += ws * row[d];
    }
    const double n_corr = n_eff / (n_eff - 1.0);
    const double shrink_a = n_eff / (n_eff + 5.0);
    const double shrink_b = 1e-3 * (5.0 / (n_eff + 5.0));

    res.inv_metric_diag.assign(static_cast<size_t>(D), 0.0);
    for (size_t s = 0u; s < S; ++s) {
      const double ws = res.psis_weights[s];
      if (ws == 0.0) continue;
      const double *row = pool_draws.data() + s * static_cast<size_t>(D);
      for (int d = 0; d < D; ++d) {
        const double dv = row[d] - w_mean[static_cast<size_t>(d)];
        res.inv_metric_diag[static_cast<size_t>(d)] += ws * dv * dv;
      }
    }
    for (int d = 0; d < D; ++d) {
      const double v_emp = n_corr * res.inv_metric_diag[static_cast<size_t>(d)];
      res.inv_metric_diag[static_cast<size_t>(d)] =
          std::max(1e-12, shrink_a * v_emp + shrink_b);
    }

    if (D <= kMaxDenseMetricDim) {
      res.inv_metric_dense.assign(
          static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
      for (size_t s = 0u; s < S; ++s) {
        const double ws = res.psis_weights[s];
        if (ws == 0.0) continue;
        const double *row = pool_draws.data() + s * static_cast<size_t>(D);
        for (int i = 0; i < D; ++i) {
          const double dvi = ws * (row[i] - w_mean[static_cast<size_t>(i)]);
          double *cov_i = res.inv_metric_dense.data() + static_cast<size_t>(i) * D;
          for (int j = 0; j <= i; ++j) {
            cov_i[j] += dvi * (row[j] - w_mean[static_cast<size_t>(j)]);
          }
        }
      }
      for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
          double v = shrink_a * n_corr *
                     res.inv_metric_dense[static_cast<size_t>(i) * D + j];
          if (i == j) v = std::max(1e-12, v + shrink_b);
          res.inv_metric_dense[static_cast<size_t>(i) * D + j] = v;
          res.inv_metric_dense[static_cast<size_t>(j) * D + i] = v;
        }
      }
    }
  } else {
    const auto &best_ta = path_outs[static_cast<size_t>(best_path)].taylor;
    pf_detail::taylor_covariance(
        best_ta, res.inv_metric_diag,
        (D <= kMaxDenseMetricDim) ? &res.inv_metric_dense : nullptr);
  }

  if (cfg.psis_resample) {
    std::vector<double> cdf(S);
    double acc = 0.0;
    for (size_t s = 0u; s < S; ++s) {
      acc += res.psis_weights[s];
      cdf[s] = acc;
    }
    const int n_out = cfg.num_psis_draws;
    res.n_out_draws = n_out;
    res.draws.resize(static_cast<size_t>(n_out) * static_cast<size_t>(D));
    res.lp.resize(static_cast<size_t>(n_out));
    res.lp_approx.resize(static_cast<size_t>(n_out));

    PhiloxStream resamp_rng(cfg.seed, 0x50534953ull);
    for (int i = 0; i < n_out; ++i) {
      const size_t idx = resamp_rng.categorical_cdf(cdf.data(), S);
      const double *src = pool_draws.data() + idx * static_cast<size_t>(D);
      double *dst = res.draws.data() + static_cast<size_t>(i) * D;
      std::copy(src, src + D, dst);
      res.lp[static_cast<size_t>(i)] = pool_lp[idx];
      res.lp_approx[static_cast<size_t>(i)] = pool_lp_approx[idx];
    }
  } else {
    res.n_out_draws = static_cast<int>(S);
    res.draws = std::move(pool_draws);
    res.lp = std::move(pool_lp);
    res.lp_approx = std::move(pool_lp_approx);
  }

  return res;
}

}  // namespace tvb::fit::bayes
