#pragma once
// -*- coding: utf-8 -*-
//
// Pure C++17 Stan-Derived Mode-Centered Laplace Posterior Approximation
// with Central Finite-Difference Hessian, Eigen-Regularized Cholesky
// Covariance, Evidence Estimation, and Importance/PSIS Diagnostics.
//
// Adapted from stan-dev/stan & stan-dev/math (BSD-3-Clause):
//   - src/stan/services/optimize/laplace_sample.hpp
//   - stan/math/rev/functor/finite_diff_hessian_auto.hpp
// See third_party/stan/THIRD_PARTY_LICENSES.md for full provenance and terms.
//
// Zero Python / nanobind / Eigen / Boost / TBB dependencies; WASM32-safe.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_infer.hpp"
#include "tvb_linalg.hpp"
#include "tvb_stan_model.hpp"
#include "tvb_stan_pathfinder.hpp"

namespace tvb::fit::bayes {

struct LaplaceConfig {
  int num_draws = 1000;
  bool calculate_lp = true;
  bool psis_resample = false;
  bool optimize = true;
  int num_starts = 1;
  int max_lbfgs_iters = 500;
  int history_size = 5;
  double init_alpha = 1e-3;
  double tol_obj = 1e-12;
  double tol_rel_obj = 1e4;
  double tol_grad = 1e-8;
  double tol_rel_grad = 1e3;
  double tol_param = 1e-8;
  double init_radius = 0.0;
  double hessian_eps = 1e-3;
  double eigen_floor = 1e-8;
  bool save_trajectory = false;
  int n_threads = 0;
  uint64_t seed = 0u;
};

struct LaplaceResult {
  int dim = 0;
  std::vector<double> u_mode;               // [D]
  double lp_mode = 0.0;                     // log p(u_mode)
  std::vector<double> grad_mode;            // [D], grad_u log p(u_mode)
  std::vector<double> hessian_u;            // row-major [D, D], d^2/du^2 log p(u_mode)
  std::vector<double> hessian_eigenvalues;  // descending eigenvalues of (-hessian_u) before clamping [D]
  std::vector<double> cov_u;                // row-major [D, D], PD approx (-hessian_u)^-1
  std::vector<double> chol_cov_u;           // row-major [D, D], lower triangular L with cov_u = L L^T
  std::vector<double> inv_metric_diag;      // max(1e-12, diag(cov_u)) [D]
  double log_det_cov = 0.0;                 // log det(cov_u) = 2 * sum_i log L_{ii}
  double log_evidence = 0.0;                // lp_mode + 0.5*D*log(2*pi) + 0.5*log_det_cov
  double log_evidence_is = std::numeric_limits<double>::quiet_NaN();
  double elbo = std::numeric_limits<double>::quiet_NaN();
  double pareto_k = std::numeric_limits<double>::quiet_NaN();
  bool psis_resampled = false;
  bool hessian_regularized = false;
  bool converged = false;                   // true iff L-BFGS met a tolerance (not max_lbfgs_iters or optimize=false)
  int lbfgs_iters = 0;
  int lbfgs_term_code = 0;
  int num_starts_succeeded = 0;
  std::vector<double> draws;                // row-major [M_out, D]
  std::vector<double> lp;                   // [M_out] (NaN if calculate_lp=false)
  std::vector<double> lp_approx;            // [M_out]
  std::vector<double> psis_weights;         // [M_out]
  std::vector<double> trajectory_u;         // row-major [T, D] when save_trajectory=true
  std::vector<double> trajectory_lp;        // [T]
  std::vector<double> trajectory_grad;      // row-major [T, D]
  uint64_t n_grad_evals = 0u;
  uint64_t n_lp_evals = 0u;
};

namespace laplace_detail {

constexpr double kLog2Pi = 1.83787706640934548356;

struct SiblingAbort {};

inline void check_cancel(const std::atomic<bool> *cancel_flag) {
  if (cancel_flag != nullptr &&
      cancel_flag->load(std::memory_order_relaxed)) {
    throw CancelledError("run_laplace: cancelled");
  }
}

inline void check_sibling_abort(const std::atomic<bool> *any_failed) {
  if (any_failed != nullptr &&
      any_failed->load(std::memory_order_relaxed)) {
    throw SiblingAbort{};
  }
}

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": allocation size overflow");
  }
  return a * b;
}

template <typename Fn>
inline void run_parallel_checked(int n_items, int n_threads,
                                 const std::atomic<bool> *cancel_flag,
                                 Fn &&fn) {
  if (n_items <= 0) return;
  std::vector<std::exception_ptr> errors(static_cast<size_t>(n_items));
  std::atomic<bool> any_failed{false};

  tvb::infer::infer_detail::parallel_for_index(
      n_items, n_threads, [&](int64_t idx_i64) {
        const size_t idx = static_cast<size_t>(idx_i64);
        try {
          check_cancel(cancel_flag);
          check_sibling_abort(&any_failed);
          fn(idx_i64, any_failed);
        } catch (const SiblingAbort &) {
          // Another worker already recorded the primary exception.
        } catch (...) {
          any_failed.store(true, std::memory_order_relaxed);
          errors[idx] = std::current_exception();
        }
      });

  std::exception_ptr first_non_cancel;
  for (int i = 0; i < n_items; ++i) {
    if (!errors[static_cast<size_t>(i)]) continue;
    try {
      std::rethrow_exception(errors[static_cast<size_t>(i)]);
    } catch (const CancelledError &) {
      throw;
    } catch (...) {
      if (!first_non_cancel) first_non_cancel = errors[static_cast<size_t>(i)];
    }
  }
  if (first_non_cancel) {
    std::rethrow_exception(first_non_cancel);
  }
}

struct StartOutput {
  bool ok = false;
  bool is_fatal = false;
  LbfgsResult lbfgs;
  std::exception_ptr err;
};

inline bool all_finite(const double *ptr, size_t n) {
  for (size_t i = 0u; i < n; ++i) {
    if (!std::isfinite(ptr[i])) return false;
  }
  return true;
}

inline double compute_log_mean_exp(const double *vals, size_t n,
                                   size_t n_finite) {
  if (n == 0u || n_finite == 0u) {
    return -std::numeric_limits<double>::infinity();
  }
  double max_v = -std::numeric_limits<double>::infinity();
  for (size_t i = 0u; i < n; ++i) {
    if (std::isfinite(vals[i]) && vals[i] > max_v) {
      max_v = vals[i];
    }
  }
  if (!std::isfinite(max_v)) return -std::numeric_limits<double>::infinity();
  double sum_exp = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    if (std::isfinite(vals[i])) {
      sum_exp += std::exp(vals[i] - max_v);
    }
  }
  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    return -std::numeric_limits<double>::infinity();
  }
  return max_v + std::log(sum_exp) - std::log(static_cast<double>(n));
}

}  // namespace laplace_detail

inline LaplaceResult run_laplace(
    const PosteriorModel &model, const LaplaceConfig &cfg,
    const double *u_inits = nullptr, int u_inits_rows = 0,
    const std::atomic<bool> *cancel_flag = nullptr) {
  const int D = model.dim();
  if (D <= 0) {
    throw std::invalid_argument("run_laplace: model.dim() must be > 0");
  }
  if (cfg.num_draws < 0) {
    throw std::invalid_argument("run_laplace: num_draws must be >= 0");
  }
  if (cfg.psis_resample && !cfg.calculate_lp) {
    throw std::invalid_argument(
        "run_laplace: psis_resample=true requires calculate_lp=true");
  }
  if (cfg.num_starts <= 0 || cfg.max_lbfgs_iters <= 0 || cfg.history_size <= 0) {
    throw std::invalid_argument(
        "run_laplace: num_starts, max_lbfgs_iters, and history_size must be > 0");
  }
  if (!std::isfinite(cfg.init_alpha) || !(cfg.init_alpha > 0.0)) {
    throw std::invalid_argument("run_laplace: init_alpha must be finite > 0");
  }
  if (!std::isfinite(cfg.tol_obj) || cfg.tol_obj < 0.0 ||
      !std::isfinite(cfg.tol_rel_obj) || cfg.tol_rel_obj < 0.0 ||
      !std::isfinite(cfg.tol_grad) || cfg.tol_grad < 0.0 ||
      !std::isfinite(cfg.tol_rel_grad) || cfg.tol_rel_grad < 0.0 ||
      !std::isfinite(cfg.tol_param) || cfg.tol_param < 0.0) {
    throw std::invalid_argument("run_laplace: tolerances must be finite >= 0");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0) {
    throw std::invalid_argument("run_laplace: init_radius must be finite >= 0");
  }
  if (!std::isfinite(cfg.hessian_eps) || !(cfg.hessian_eps > 0.0)) {
    throw std::invalid_argument("run_laplace: hessian_eps must be finite > 0");
  }
  if (!std::isfinite(cfg.eigen_floor) || !(cfg.eigen_floor > 0.0)) {
    throw std::invalid_argument("run_laplace: eigen_floor must be finite > 0");
  }
  if (cfg.n_threads < 0) {
    throw std::invalid_argument("run_laplace: n_threads must be >= 0");
  }
  if (u_inits == nullptr && u_inits_rows != 0) {
    throw std::invalid_argument(
        "run_laplace: u_inits_rows must be 0 when u_inits is null");
  }
  if (u_inits != nullptr && u_inits_rows != 1 &&
      (!cfg.optimize || u_inits_rows != cfg.num_starts)) {
    throw std::invalid_argument(
        "run_laplace: u_inits must have 1 row (or num_starts rows when optimize=true)");
  }
  const size_t sd = static_cast<size_t>(D);
  if (u_inits != nullptr) {
    const size_t total_u0 = laplace_detail::checked_mul_sz(
        static_cast<size_t>(u_inits_rows), sd, "run_laplace u_inits");
    if (!laplace_detail::all_finite(u_inits, total_u0)) {
      throw std::invalid_argument(
          "run_laplace: u_inits contains non-finite values");
    }
  }

  laplace_detail::check_cancel(cancel_flag);
  const int eff_threads = (cfg.n_threads > 0) ? cfg.n_threads : 0;

  LaplaceResult res;
  res.dim = D;

  // -------------------------------------------------------------------------
  // Step 1: Locate mode via (optional multi-start) L-BFGS or direct evaluation
  // -------------------------------------------------------------------------
  if (cfg.optimize) {
    std::vector<laplace_detail::StartOutput> start_outs(
        static_cast<size_t>(cfg.num_starts));

    std::atomic<bool> any_fatal{false};
    tvb::infer::infer_detail::parallel_for_index(
        cfg.num_starts, eff_threads, [&](int64_t s_i64) {
          const int s = static_cast<int>(s_i64);
          auto &out = start_outs[static_cast<size_t>(s)];
          try {
            laplace_detail::check_cancel(cancel_flag);
            laplace_detail::check_sibling_abort(&any_fatal);
            LbfgsConfig lcfg;
            lcfg.max_iters = cfg.max_lbfgs_iters;
            lcfg.history_size = cfg.history_size;
            lcfg.init_alpha = cfg.init_alpha;
            lcfg.tol_obj = cfg.tol_obj;
            lcfg.tol_rel_obj = cfg.tol_rel_obj;
            lcfg.tol_grad = cfg.tol_grad;
            lcfg.tol_rel_grad = cfg.tol_rel_grad;
            lcfg.tol_param = cfg.tol_param;
            lcfg.save_trajectory = cfg.save_trajectory;
            lcfg.seed = (s == 0) ? cfg.seed
                                 : (cfg.seed + static_cast<uint64_t>(s) *
                                                   0x9E3779B97F4A7C15ull);
            const double *u0_ptr = nullptr;
            if (u_inits != nullptr) {
              const int row = (u_inits_rows == cfg.num_starts) ? s : 0;
              u0_ptr = u_inits + static_cast<size_t>(row) * sd;
            }
            const bool multi_fallback_radius =
                (s > 0 && (u_inits == nullptr || u_inits_rows == 1) &&
                 !(cfg.init_radius > 0.0));
            lcfg.init_radius =
                multi_fallback_radius ? 2.0 : cfg.init_radius;

            out.lbfgs = run_lbfgs(model, lcfg, u0_ptr, cancel_flag);
            out.ok = std::isfinite(out.lbfgs.lp) &&
                     laplace_detail::all_finite(out.lbfgs.u_opt.data(), sd) &&
                     laplace_detail::all_finite(out.lbfgs.grad_opt.data(), sd);
          } catch (const laplace_detail::SiblingAbort &) {
            // Another worker already recorded the fatal exception.
          } catch (const CancelledError &) {
            any_fatal.store(true, std::memory_order_relaxed);
            out.is_fatal = true;
            out.err = std::current_exception();
          } catch (const InitializationError &) {
            out.err = std::current_exception();
          } catch (const std::domain_error &) {
            out.err = std::current_exception();
          } catch (...) {
            any_fatal.store(true, std::memory_order_relaxed);
            out.is_fatal = true;
            out.err = std::current_exception();
          }
        });

    std::exception_ptr first_fatal;
    for (const auto &out : start_outs) {
      if (!out.err) continue;
      try {
        std::rethrow_exception(out.err);
      } catch (const CancelledError &) {
        throw;
      } catch (...) {
        if (out.is_fatal && !first_fatal) {
          first_fatal = out.err;
        }
      }
    }
    if (first_fatal) {
      std::rethrow_exception(first_fatal);
    }

    int best_s = -1;
    for (int s = 0; s < cfg.num_starts; ++s) {
      const auto &out = start_outs[static_cast<size_t>(s)];
      res.n_grad_evals += out.lbfgs.n_grad_evals;
      if (!out.ok) continue;
      ++res.num_starts_succeeded;
      if (best_s < 0) {
        best_s = s;
      } else {
        const auto &cur = start_outs[static_cast<size_t>(best_s)].lbfgs;
        const bool out_conv = out.lbfgs.success && (out.lbfgs.term_code != 40);
        const bool cur_conv = cur.success && (cur.term_code != 40);
        if (out.lbfgs.lp > cur.lp + 1e-12 ||
            (std::fabs(out.lbfgs.lp - cur.lp) <= 1e-12 &&
             ((out_conv && !cur_conv) ||
              (out_conv == cur_conv &&
               out.lbfgs.grad_norm < cur.grad_norm)))) {
          best_s = s;
        }
      }
    }

    if (best_s < 0) {
      for (const auto &out : start_outs) {
        if (out.err) std::rethrow_exception(out.err);
      }
      throw std::runtime_error(
          "run_laplace: all L-BFGS mode-finding starts failed");
    }

    auto &best = start_outs[static_cast<size_t>(best_s)].lbfgs;
    res.u_mode = std::move(best.u_opt);
    res.lp_mode = best.lp;
    res.grad_mode = std::move(best.grad_opt);
    res.converged = best.success && (best.term_code != 40);
    res.lbfgs_iters = best.n_iters;
    res.lbfgs_term_code = best.term_code;
    if (cfg.save_trajectory) {
      res.trajectory_u = std::move(best.trajectory_u);
      res.trajectory_lp = std::move(best.trajectory_lp);
      res.trajectory_grad = std::move(best.trajectory_grad);
    }
  } else {
    PhiloxStream init_rng(cfg.seed, 0x4C415049ull);
    res.u_mode.resize(sd);
    res.grad_mode.resize(sd);
    uint64_t init_evals = 0u;
    initialize_unconstrained(model, u_inits, cfg.init_radius, 100, init_rng,
                             res.u_mode.data(), &res.lp_mode,
                             res.grad_mode.data(), &init_evals);
    res.n_grad_evals += init_evals;
    res.converged = false;
    res.lbfgs_iters = 0;
    res.lbfgs_term_code = 0;
    res.num_starts_succeeded = 1;
    if (cfg.save_trajectory) {
      res.trajectory_u = res.u_mode;
      res.trajectory_lp = {res.lp_mode};
      res.trajectory_grad = res.grad_mode;
    }
  }

  // -------------------------------------------------------------------------
  // Step 2: Central finite-difference Hessian of log p(u) around u_mode
  //         (Stan finite_diff_hessian_auto.hpp symmetrized formula in 2D)
  // -------------------------------------------------------------------------
  const size_t dd = laplace_detail::checked_mul_sz(sd, sd, "run_laplace hessian");
  std::vector<double> diff_cols(dd, 0.0);
  std::vector<uint64_t> col_evals(sd, 0u);

  laplace_detail::run_parallel_checked(
      D, eff_threads, cancel_flag,
      [&](int64_t j_i64, std::atomic<bool> &any_failed) {
        const int j = static_cast<int>(j_i64);
        std::vector<double> u_work = res.u_mode;
        std::vector<double> g_plus(sd);
        std::vector<double> g_minus(sd);
        const double u_center_j = res.u_mode[static_cast<size_t>(j)];
        const double h_base =
            cfg.hessian_eps * std::max(1.0, std::fabs(u_center_j));

        bool found_pair = false;
        bool has_last_plus = false;
        bool has_last_minus = false;
        double last_plus_h = 0.0;
        double last_minus_h = 0.0;
        std::vector<double> g_plus_last(sd);
        std::vector<double> g_minus_last(sd);

        double *col_out = diff_cols.data() + static_cast<size_t>(j) * sd;
        uint64_t n_ev = 0u;

        constexpr int kMaxHalvings = 5;
        double h = h_base;
        for (int attempt = 0; attempt < kMaxHalvings; ++attempt) {
          laplace_detail::check_cancel(cancel_flag);
          laplace_detail::check_sibling_abort(&any_failed);
          const double u_p = u_center_j + h;
          const double u_m = u_center_j - h;
          const double two_h = u_p - u_m;
          if (!(two_h > 0.0) || !std::isfinite(u_p) || !std::isfinite(u_m)) {
            h *= 0.5;
            continue;
          }

          double lp_p = 0.0;
          u_work[static_cast<size_t>(j)] = u_p;
          ++n_ev;
          const bool ok_p =
              model.eval_log_prob_and_grad(u_work.data(), lp_p, g_plus.data()) &&
              std::isfinite(lp_p) &&
              laplace_detail::all_finite(g_plus.data(), sd);

          laplace_detail::check_cancel(cancel_flag);
          laplace_detail::check_sibling_abort(&any_failed);
          double lp_m = 0.0;
          u_work[static_cast<size_t>(j)] = u_m;
          ++n_ev;
          const bool ok_m =
              model.eval_log_prob_and_grad(u_work.data(), lp_m, g_minus.data()) &&
              std::isfinite(lp_m) &&
              laplace_detail::all_finite(g_minus.data(), sd);

          u_work[static_cast<size_t>(j)] = u_center_j;

          if (ok_p && ok_m) {
            const double inv_2h = 1.0 / two_h;
            for (int i = 0; i < D; ++i) {
              col_out[i] = (g_plus[static_cast<size_t>(i)] -
                            g_minus[static_cast<size_t>(i)]) *
                           inv_2h;
            }
            found_pair = true;
            break;
          }
          if (ok_p) {
            has_last_plus = true;
            last_plus_h = u_p - u_center_j;
            g_plus_last = g_plus;
          }
          if (ok_m) {
            has_last_minus = true;
            last_minus_h = u_center_j - u_m;
            g_minus_last = g_minus;
          }
          h *= 0.5;
        }

        if (!found_pair) {
          if (has_last_plus &&
              (!has_last_minus || last_plus_h <= last_minus_h)) {
            const double inv_h = 1.0 / last_plus_h;
            for (int i = 0; i < D; ++i) {
              col_out[i] = (g_plus_last[static_cast<size_t>(i)] -
                            res.grad_mode[static_cast<size_t>(i)]) *
                           inv_h;
            }
          } else if (has_last_minus) {
            const double inv_h = 1.0 / last_minus_h;
            for (int i = 0; i < D; ++i) {
              col_out[i] = (res.grad_mode[static_cast<size_t>(i)] -
                            g_minus_last[static_cast<size_t>(i)]) *
                           inv_h;
            }
          } else {
            col_evals[static_cast<size_t>(j)] = n_ev;
            throw std::runtime_error(
                "run_laplace: finite-difference Hessian failed on coordinate " +
                std::to_string(j));
          }
        }
        col_evals[static_cast<size_t>(j)] = n_ev;
      });

  for (uint64_t ev : col_evals) res.n_grad_evals += ev;

  res.hessian_u.resize(dd);
  std::vector<double> neg_H(dd);
  for (int i = 0; i < D; ++i) {
    const double hii = diff_cols[static_cast<size_t>(i) * sd + i];
    if (!std::isfinite(hii)) {
      throw std::runtime_error(
          "run_laplace: non-finite entry in finite-difference Hessian");
    }
    res.hessian_u[static_cast<size_t>(i) * sd + i] = hii;
    neg_H[static_cast<size_t>(i) * sd + i] = -hii;
    for (int j = i + 1; j < D; ++j) {
      const double hij =
          0.5 * (diff_cols[static_cast<size_t>(j) * sd + i] +
                 diff_cols[static_cast<size_t>(i) * sd + j]);
      if (!std::isfinite(hij)) {
        throw std::runtime_error(
            "run_laplace: non-finite entry in finite-difference Hessian");
      }
      res.hessian_u[static_cast<size_t>(i) * sd + j] = hij;
      res.hessian_u[static_cast<size_t>(j) * sd + i] = hij;
      neg_H[static_cast<size_t>(i) * sd + j] = -hij;
      neg_H[static_cast<size_t>(j) * sd + i] = -hij;
    }
  }

  // -------------------------------------------------------------------------
  // Step 3: Eigendecomposition, spectral flooring, covariance, Cholesky, Z
  // -------------------------------------------------------------------------
  res.hessian_eigenvalues.resize(sd);
  std::vector<double> evecs(dd);
  tvb::cde::linalg::symmetric_jacobi_eigen_desc(
      D, neg_H.data(), res.hessian_eigenvalues.data(), evecs.data());

  std::vector<double> inv_evals(sd);
  res.hessian_regularized = false;
  for (int k = 0; k < D; ++k) {
    const double ev = res.hessian_eigenvalues[static_cast<size_t>(k)];
    if (!std::isfinite(ev)) {
      throw std::runtime_error(
          "run_laplace: non-finite eigenvalue in Hessian eigendecomposition");
    }
    double clamped = ev;
    if (ev < cfg.eigen_floor) {
      clamped = cfg.eigen_floor;
      res.hessian_regularized = true;
    }
    inv_evals[static_cast<size_t>(k)] = 1.0 / clamped;
  }

  res.cov_u.assign(dd, 0.0);
  for (int i = 0; i < D; ++i) {
    for (int j = i; j < D; ++j) {
      double s = 0.0;
      for (int k = 0; k < D; ++k) {
        s += evecs[static_cast<size_t>(i) * sd + k] *
             inv_evals[static_cast<size_t>(k)] *
             evecs[static_cast<size_t>(j) * sd + k];
      }
      res.cov_u[static_cast<size_t>(i) * sd + j] = s;
      res.cov_u[static_cast<size_t>(j) * sd + i] = s;
    }
  }

  res.chol_cov_u.assign(dd, 0.0);
  double chol_jitter = 0.0;
  if (!tvb::cde::linalg::llt_cholesky_regularized(
          D, res.cov_u.data(), res.chol_cov_u.data(), &chol_jitter)) {
    throw std::runtime_error(
        "run_laplace: Cholesky factorization of posterior covariance failed");
  }
  if (chol_jitter > 0.0) {
    res.hessian_regularized = true;
    for (int i = 0; i < D; ++i) {
      res.cov_u[static_cast<size_t>(i) * sd + i] += chol_jitter;
    }
  }

  double log_det = 0.0;
  res.inv_metric_diag.resize(sd);
  for (int i = 0; i < D; ++i) {
    const double lii = res.chol_cov_u[static_cast<size_t>(i) * sd + i];
    if (!std::isfinite(lii) || !(lii > 0.0)) {
      throw std::runtime_error(
          "run_laplace: non-positive Cholesky diagonal in covariance factor");
    }
    log_det += 2.0 * std::log(lii);
    res.inv_metric_diag[static_cast<size_t>(i)] =
        std::max(1e-12, res.cov_u[static_cast<size_t>(i) * sd + i]);
  }
  res.log_det_cov = log_det;
  res.log_evidence = res.lp_mode +
                     0.5 * static_cast<double>(D) * laplace_detail::kLog2Pi +
                     0.5 * res.log_det_cov;

  if (cfg.num_draws == 0) {
    return res;
  }

  // -------------------------------------------------------------------------
  // Step 4: Deterministic MVN draws + optional parallel lp + IS / PSIS
  // -------------------------------------------------------------------------
  const size_t M = static_cast<size_t>(cfg.num_draws);
  const size_t md = laplace_detail::checked_mul_sz(M, sd, "run_laplace draws");
  std::vector<double> draws_all(md);
  std::vector<double> lp_approx_all(M);
  const double log_q_norm =
      -0.5 * static_cast<double>(D) * laplace_detail::kLog2Pi -
      0.5 * res.log_det_cov;

  PhiloxStream draw_rng(cfg.seed, 0x4C41504Cull);
  std::vector<double> z_buf(sd);
  for (size_t s = 0u; s < M; ++s) {
    double sq_z = 0.0;
    for (int j = 0; j < D; ++j) {
      const double zj = draw_rng.standard_normal();
      z_buf[static_cast<size_t>(j)] = zj;
      sq_z += zj * zj;
    }
    double *dst = draws_all.data() + s * sd;
    for (int i = 0; i < D; ++i) {
      double acc = res.u_mode[static_cast<size_t>(i)];
      const double *l_row = res.chol_cov_u.data() + static_cast<size_t>(i) * sd;
      for (int j = 0; j <= i; ++j) {
        acc += l_row[j] * z_buf[static_cast<size_t>(j)];
      }
      dst[i] = acc;
    }
    lp_approx_all[s] = log_q_norm - 0.5 * sq_z;
  }

  if (!cfg.calculate_lp) {
    res.draws = std::move(draws_all);
    res.lp.assign(M, std::numeric_limits<double>::quiet_NaN());
    res.lp_approx = std::move(lp_approx_all);
    res.psis_weights.assign(M, 1.0 / static_cast<double>(M));
    return res;
  }

  std::vector<double> lp_all(M, -std::numeric_limits<double>::infinity());
  std::vector<uint64_t> draw_evals(M, 0u);

  laplace_detail::run_parallel_checked(
      cfg.num_draws, eff_threads, cancel_flag,
      [&](int64_t s_i64, std::atomic<bool> &) {
        const size_t s = static_cast<size_t>(s_i64);
        double lp_val = -std::numeric_limits<double>::infinity();
        const double *u_s = draws_all.data() + s * sd;
        const bool ok = model.eval_log_prob(u_s, lp_val);
        draw_evals[s] = 1u;
        lp_all[s] = (ok && std::isfinite(lp_val))
                        ? lp_val
                        : -std::numeric_limits<double>::infinity();
      });

  for (uint64_t ev : draw_evals) res.n_lp_evals += ev;

  std::vector<double> log_ratios(M);
  size_t n_finite = 0u;
  double sum_finite_lr = 0.0;
  for (size_t s = 0u; s < M; ++s) {
    if (std::isfinite(lp_all[s]) && std::isfinite(lp_approx_all[s])) {
      const double lr = lp_all[s] - lp_approx_all[s];
      if (std::isfinite(lr)) {
        log_ratios[s] = lr;
        sum_finite_lr += lr;
        ++n_finite;
        continue;
      }
    }
    log_ratios[s] = -std::numeric_limits<double>::infinity();
  }

  if (n_finite == 0u) {
    res.log_evidence_is = -std::numeric_limits<double>::infinity();
    res.elbo = -std::numeric_limits<double>::infinity();
    res.pareto_k = std::numeric_limits<double>::infinity();
    res.psis_weights.assign(M, 1.0 / static_cast<double>(M));
    res.draws = std::move(draws_all);
    res.lp = std::move(lp_all);
    res.lp_approx = std::move(lp_approx_all);
    return res;
  }

  res.log_evidence_is =
      laplace_detail::compute_log_mean_exp(log_ratios.data(), M, n_finite);
  res.elbo = (n_finite == M)
                 ? (sum_finite_lr / static_cast<double>(M))
                 : -std::numeric_limits<double>::infinity();

  PsisResult psis = psis_smooth_weights(log_ratios.data(), M);
  res.pareto_k = psis.pareto_k;
  res.psis_weights = std::move(psis.weights);

  if (cfg.psis_resample) {
    std::vector<double> cdf(M);
    double acc = 0.0;
    for (size_t s = 0u; s < M; ++s) {
      acc += res.psis_weights[s];
      cdf[s] = acc;
    }
    res.draws.resize(md);
    res.lp.resize(M);
    res.lp_approx.resize(M);

    PhiloxStream resamp_rng(cfg.seed, 0x50534953ull);
    for (size_t i = 0u; i < M; ++i) {
      const size_t idx = resamp_rng.categorical_cdf(cdf.data(), M);
      const double *src = draws_all.data() + idx * sd;
      double *dst = res.draws.data() + i * sd;
      std::copy(src, src + D, dst);
      res.lp[i] = lp_all[idx];
      res.lp_approx[i] = lp_approx_all[idx];
    }
    res.psis_resampled = true;
  } else {
    res.draws = std::move(draws_all);
    res.lp = std::move(lp_all);
    res.lp_approx = std::move(lp_approx_all);
    res.psis_resampled = false;
  }

  return res;
}

}  // namespace tvb::fit::bayes
