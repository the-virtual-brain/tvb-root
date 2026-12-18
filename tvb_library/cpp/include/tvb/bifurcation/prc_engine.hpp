#pragma once
// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
/// @file prc_engine.hpp
/// @brief Pure C++17 batched Malkin adjoint Infinitesimal Phase Response Curve (iPRC)
///        engine using forward-mode `Dual<double>` exact Jacobians from
///        `tvb_model_node_ad.hpp`.
///
/// ZERO Python / nanobind / JS / Emscripten dependencies — safe for both native
/// multi-threaded execution and standalone WASM builds.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/thread_pool.hpp"
#include "../models/tvb_model_node_ad.hpp"

namespace tvb::ir::bifurcation {
/// @addtogroup tvb_bifurcation
/// @{

/// @brief Configuration for Malkin adjoint iPRC computation.
struct PrcConfig {
  /// Number of uniform phase samples in `[0, 2*pi)`.
  int n_phase = 128;
  /// Maximum backward period-relaxation cycles.
  int n_relax_cycles = 48;
  /// Cycle-to-cycle convergence tolerance on adjoint state `Z`.
  double tol = 1e-7;
};

/// @brief Output of Malkin adjoint iPRC computation along a periodic orbit.
struct PrcResult {
  /// Angular frequency `2 * pi / period`.
  double omega = 0.0;
  /// Limit-cycle period `T`.
  double period = 0.0;
  /// State dimension `n_svar`.
  int n_svar = 0;
  /// Number of phase grid points.
  int n_phase = 0;
  /// Final cycle-to-cycle max-norm drift of `Z`.
  double max_cycle_drift = 0.0;
  /// Phase grid `[0, 2*pi)` of length `n_phase`.
  std::vector<double> phases;
  /// Resampled periodic orbit `(n_phase, n_svar)` row-major.
  std::vector<double> orbit;
  /// Adjoint iPRC vectors `(n_phase, n_svar)` satisfying `<Z, f> = omega`.
  std::vector<double> Z;
  /// Euclidean norm `||Z(\theta_k)||_2` at each phase point.
  std::vector<double> Z_norm;
};

namespace detail {

constexpr double kPrcTwoPi = 6.283185307179586476925286766559005768;

// Resample a uniform periodic orbit (orbit_n_pts, ndim) on [0, T) onto
// n_fine points on [0, T) using a C^2 periodic cubic spline solved via
// Sherman-Morrison + Thomas algorithm in O(orbit_n_pts * ndim).
inline void resample_periodic_cubic(const double *orbit_flat, int orbit_n_pts,
                                    int ndim, int n_fine,
                                    std::vector<double> &out_fine) {
  const size_t M = static_cast<size_t>(orbit_n_pts);
  const size_t N = static_cast<size_t>(ndim);
  const size_t F = static_cast<size_t>(n_fine);
  out_fine.resize(F * N);

  // Thomas LU decomposition of tridiagonal matrix T:
  //   T[0,0] = 3, T[M-1,M-1] = 3, T[i,i] = 4 (0 < i < M-1), off-diag = 1.
  // Cyclic matrix A = T + u * u^T with u = [1, 0, ..., 0, 1]^T.
  std::vector<double> c_prime(M, 0.0);
  std::vector<double> inv_diag(M, 0.0);
  {
    double b0 = 3.0;
    inv_diag[0] = 1.0 / b0;
    c_prime[0] = 1.0 * inv_diag[0];
    for (size_t i = 1; i + 1u < M; ++i) {
      const double denom = 4.0 - c_prime[i - 1u];
      inv_diag[i] = 1.0 / denom;
      c_prime[i] = inv_diag[i];
    }
    const double denom_last = 3.0 - c_prime[M - 2u];
    inv_diag[M - 1u] = 1.0 / denom_last;
  }

  auto solve_T = [&](const std::vector<double> &rhs, std::vector<double> &x) {
    x.resize(M);
    x[0] = rhs[0] * inv_diag[0];
    for (size_t i = 1; i < M; ++i) {
      x[i] = (rhs[i] - x[i - 1u]) * inv_diag[i];
    }
    for (size_t ii = M - 1u; ii-- > 0;) {
      x[ii] -= c_prime[ii] * x[ii + 1u];
    }
  };

  std::vector<double> u_vec(M, 0.0);
  u_vec[0] = 1.0;
  u_vec[M - 1u] = 1.0;
  std::vector<double> z2;
  solve_T(u_vec, z2);
  const double sm_denom = 1.0 + z2[0] + z2[M - 1u];

  std::vector<double> rhs(M, 0.0);
  std::vector<double> z1;
  std::vector<double> second_deriv(M * N, 0.0);

  for (size_t d = 0; d < N; ++d) {
    for (size_t i = 0; i < M; ++i) {
      const size_t im = (i == 0u) ? (M - 1u) : (i - 1u);
      const size_t ip = (i + 1u == M) ? 0u : (i + 1u);
      const double ym = orbit_flat[im * N + d];
      const double y0 = orbit_flat[i * N + d];
      const double yp = orbit_flat[ip * N + d];
      rhs[i] = 6.0 * (ym - 2.0 * y0 + yp);
    }
    solve_T(rhs, z1);
    const double alpha = (z1[0] + z1[M - 1u]) / sm_denom;
    for (size_t i = 0; i < M; ++i) {
      second_deriv[i * N + d] = z1[i] - alpha * z2[i];
    }
  }

  const double m_over_f = static_cast<double>(M) / static_cast<double>(F);
  for (size_t k = 0; k < F; ++k) {
    const double pos = static_cast<double>(k) * m_over_f;
    const double fl = std::floor(pos);
    const size_t i0 = static_cast<size_t>(fl) % M;
    const size_t i1 = (i0 + 1u == M) ? 0u : (i0 + 1u);
    const double t = std::min(1.0, std::max(0.0, pos - fl));
    const double omt = 1.0 - t;
    const double c0 = (omt * omt * omt - omt) / 6.0;
    const double c1 = (t * t * t - t) / 6.0;
    for (size_t d = 0; d < N; ++d) {
      const double y0 = orbit_flat[i0 * N + d];
      const double y1 = orbit_flat[i1 * N + d];
      const double m0 = second_deriv[i0 * N + d];
      const double m1 = second_deriv[i1 * N + d];
      out_fine[k * N + d] = omt * y0 + t * y1 + c0 * m0 + c1 * m1;
    }
  }
}

inline void mat_transpose_vec(const double *J_rm, const double *v,
                              double *out, size_t n) {
  for (size_t j = 0; j < n; ++j) out[j] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double vi = v[i];
    const double *row = J_rm + i * n;
    for (size_t j = 0; j < n; ++j) {
      out[j] += row[j] * vi;
    }
  }
}

inline double prc_dot(const double *a, const double *b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

}  // namespace detail

/// @brief Compute the Malkin adjoint iPRC `Z(\theta)` for a periodic orbit `orbit_flat`
///        of shape `(orbit_n_pts, n_svar)` sampled over `[0, T)`.
///
/// Solves `dZ/dtau = +J(x(T - tau))^T Z` backward over up to `cfg.n_relax_cycles`
/// periods with RK4 on a `4 * n_phase` fine grid, renormalizing at each period
/// and enforcing pointwise `<Z(theta_k), f(x(theta_k))> = omega`.
/// @param ctx Single-node evaluation context defining the ODE right-hand side.
/// @param orbit_flat Flattened periodic orbit samples `(orbit_n_pts, n_svar)`.
/// @param orbit_n_pts Number of time samples along one period (`>= 2`).
/// @param period Positive finite oscillation period `T`.
/// @param cfg Solver configuration (`n_phase`, `n_relax_cycles`, `tol`).
/// @return Computed iPRC, resampled orbit, phase grid, and convergence metadata.
/// @throws std::invalid_argument Or `std::runtime_error` on invalid dimensions or non-finite orbit/Jacobians.
inline PrcResult compute_adjoint_prc(const ad::NodeEvalContext &ctx,
                                     const std::vector<double> &orbit_flat,
                                     int orbit_n_pts, double period,
                                     const PrcConfig &cfg = {}) {
  const int ndim = ctx.ndim();
  if (ndim < 1) {
    throw std::invalid_argument("compute_adjoint_prc: n_svar (ndim) must be >= 1");
  }
  if (orbit_n_pts < 8) {
    throw std::invalid_argument("compute_adjoint_prc: orbit_n_pts must be >= 8");
  }
  if (!std::isfinite(period) || period <= 0.0) {
    throw std::invalid_argument("compute_adjoint_prc: period must be finite and > 0");
  }
  if (cfg.n_phase < 4 ||
      cfg.n_phase > std::numeric_limits<int>::max() / 4) {
    throw std::invalid_argument(
        "compute_adjoint_prc: cfg.n_phase must be in [4, INT_MAX / 4]");
  }
  if (cfg.n_relax_cycles < 1) {
    throw std::invalid_argument("compute_adjoint_prc: cfg.n_relax_cycles must be >= 1");
  }
  if (!std::isfinite(cfg.tol) || cfg.tol < 0.0) {
    throw std::invalid_argument("compute_adjoint_prc: cfg.tol must be finite and >= 0");
  }

  auto checked_mul_sz = [](size_t a, size_t b, const char *msg) -> size_t {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
      throw std::overflow_error(msg);
    }
    return a * b;
  };
  const size_t N = static_cast<size_t>(ndim);
  const size_t expected_sz = checked_mul_sz(
      static_cast<size_t>(orbit_n_pts), N,
      "compute_adjoint_prc: orbit_n_pts * n_svar overflow");
  if (orbit_flat.size() != expected_sz) {
    throw std::invalid_argument(
        "compute_adjoint_prc: orbit_flat size (" +
        std::to_string(orbit_flat.size()) + ") != orbit_n_pts * n_svar (" +
        std::to_string(expected_sz) + ")");
  }
  for (size_t i = 0; i < expected_sz; ++i) {
    if (!std::isfinite(orbit_flat[i])) {
      throw std::invalid_argument("compute_adjoint_prc: orbit_flat contains non-finite value");
    }
  }

  const int n_fine = 4 * cfg.n_phase;
  const size_t F = static_cast<size_t>(n_fine);
  std::vector<double> x_fine;
  detail::resample_periodic_cubic(orbit_flat.data(), orbit_n_pts, ndim, n_fine,
                                  x_fine);

  const size_t n_nn =
      checked_mul_sz(N, N, "compute_adjoint_prc: N * N overflow");
  const size_t f_n =
      checked_mul_sz(F, N, "compute_adjoint_prc: F * N overflow");
  const size_t f_nn =
      checked_mul_sz(F, n_nn, "compute_adjoint_prc: F * N * N overflow");
  std::vector<double> f_fine(f_n, 0.0);
  std::vector<double> J_fine(f_nn, 0.0);
  for (size_t m = 0; m < F; ++m) {
    const double *xm = x_fine.data() + m * N;
    double *fm = f_fine.data() + m * N;
    double *Jm = J_fine.data() + m * N * N;
    ad::eval_single_node_jac(ctx, xm, nullptr, nullptr, 0, fm, Jm, nullptr);
    for (size_t d = 0; d < N; ++d) {
      if (!std::isfinite(fm[d])) {
        throw std::runtime_error("compute_adjoint_prc: non-finite RHS along orbit");
      }
    }
    for (size_t idx = 0; idx < N * N; ++idx) {
      if (!std::isfinite(Jm[idx])) {
        throw std::runtime_error("compute_adjoint_prc: non-finite Jacobian along orbit");
      }
    }
  }

  const double *f0 = f_fine.data();
  const double f0_norm2 = detail::prc_dot(f0, f0, N);
  if (!(f0_norm2 > 1e-24)) {
    throw std::runtime_error(
        "compute_adjoint_prc: ||f(x(0))||^2 is near zero; cannot normalize PRC");
  }

  const double omega = detail::kPrcTwoPi / period;
  const int n_sub = 2 * cfg.n_phase;
  const double h_step = period / static_cast<double>(n_sub);
  const double half_h = 0.5 * h_step;
  const double h6 = h_step / 6.0;

  // Initialize Z_0 = f(x(0)) / ||f(x(0))||^2.
  std::vector<double> Z_cur(N, 0.0);
  std::vector<double> Z_prev_0(N, 0.0);
  for (size_t d = 0; d < N; ++d) {
    Z_cur[d] = f0[d] / f0_norm2;
    Z_prev_0[d] = omega * Z_cur[d];
  }

  std::vector<double> k1(N), k2(N), k3(N), k4(N), z_tmp(N);
  std::vector<double> Z_cycle(static_cast<size_t>(cfg.n_phase) * N, 0.0);
  std::vector<double> Z_prev_cycle(static_cast<size_t>(cfg.n_phase) * N, 0.0);

  double max_cycle_drift = std::numeric_limits<double>::infinity();
  for (int cycle = 0; cycle < cfg.n_relax_cycles; ++cycle) {
    // Integrate dZ/d\tau = +J(x(T - \tau))^T Z backward from m = n_fine to 0.
    for (int s = n_sub - 1; s >= 0; --s) {
      const size_t m_start = static_cast<size_t>(2 * (s + 1)) % F;
      const size_t m_mid = static_cast<size_t>(2 * s + 1);
      const size_t m_end = static_cast<size_t>(2 * s);

      const double *J_start = J_fine.data() + m_start * N * N;
      const double *J_mid = J_fine.data() + m_mid * N * N;
      const double *J_end = J_fine.data() + m_end * N * N;

      detail::mat_transpose_vec(J_start, Z_cur.data(), k1.data(), N);

      for (size_t d = 0; d < N; ++d) z_tmp[d] = Z_cur[d] + half_h * k1[d];
      detail::mat_transpose_vec(J_mid, z_tmp.data(), k2.data(), N);

      for (size_t d = 0; d < N; ++d) z_tmp[d] = Z_cur[d] + half_h * k2[d];
      detail::mat_transpose_vec(J_mid, z_tmp.data(), k3.data(), N);

      for (size_t d = 0; d < N; ++d) z_tmp[d] = Z_cur[d] + h_step * k3[d];
      detail::mat_transpose_vec(J_end, z_tmp.data(), k4.data(), N);

      for (size_t d = 0; d < N; ++d) {
        Z_cur[d] += h6 * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
        if (!std::isfinite(Z_cur[d])) {
          throw std::runtime_error(
              "compute_adjoint_prc: non-finite adjoint state during backward RK4");
        }
      }

      if ((s & 1) == 0) {
        const size_t k_out = static_cast<size_t>(s / 2);
        std::copy(Z_cur.begin(), Z_cur.end(),
                  Z_cycle.begin() + static_cast<ptrdiff_t>(k_out * N));
      }
    }

    // Renormalize by dividing out <Z(0), f(x(0))> / omega.
    const double dot0 = detail::prc_dot(Z_cur.data(), f0, N);
    const double scale = dot0 / omega;
    if (!std::isfinite(scale) || std::fabs(scale) <= 1e-24) {
      throw std::runtime_error(
          "compute_adjoint_prc: degenerate adjoint normalization (<Z, f0> ~ 0)");
    }
    const double inv_scale = 1.0 / scale;
    for (size_t d = 0; d < N; ++d) Z_cur[d] *= inv_scale;
    for (size_t i = 0; i < Z_cycle.size(); ++i) Z_cycle[i] *= inv_scale;

    double drift = 0.0;
    if (cycle == 0) {
      for (size_t d = 0; d < N; ++d) {
        drift = std::max(drift, std::fabs(Z_cur[d] - Z_prev_0[d]));
      }
    } else {
      for (size_t i = 0; i < Z_cycle.size(); ++i) {
        drift = std::max(drift, std::fabs(Z_cycle[i] - Z_prev_cycle[i]));
      }
    }
    max_cycle_drift = drift;
    Z_prev_cycle = Z_cycle;

    if (cycle >= 1 && max_cycle_drift < cfg.tol) {
      break;
    }
  }

  PrcResult res;
  res.omega = omega;
  res.period = period;
  res.n_svar = ndim;
  res.n_phase = cfg.n_phase;
  res.max_cycle_drift = max_cycle_drift;

  const size_t P = static_cast<size_t>(cfg.n_phase);
  res.phases.resize(P);
  res.orbit.resize(P * N);
  res.Z = std::move(Z_cycle);
  res.Z_norm.resize(P);

  const double dtheta = detail::kPrcTwoPi / static_cast<double>(cfg.n_phase);
  for (size_t k = 0; k < P; ++k) {
    res.phases[k] = dtheta * static_cast<double>(k);
    const size_t m = k * 4u;
    const double *xk = x_fine.data() + m * N;
    const double *fk = f_fine.data() + m * N;
    double *ok = res.orbit.data() + k * N;
    double *zk = res.Z.data() + k * N;

    std::copy(xk, xk + N, ok);

    // Enforce exact pointwise Malkin normalization: <Z, f> = omega.
    const double fn2 = detail::prc_dot(fk, fk, N);
    if (fn2 > 1e-24) {
      const double zf = detail::prc_dot(zk, fk, N);
      const double corr = (omega - zf) / fn2;
      for (size_t d = 0; d < N; ++d) {
        zk[d] += corr * fk[d];
      }
    }
    res.Z_norm[k] = std::sqrt(detail::prc_dot(zk, zk, N));
  }

  return res;
}

/// @brief Batched Malkin adjoint iPRC computation across multiple parameter/orbit items.
///
/// Executes thread-parallel natively when `items > 1`, and sequentially under
/// `__EMSCRIPTEN__` or for single-item batches.
/// @param ctxs Per-item single-node evaluation contexts.
/// @param orbits Per-item flattened periodic orbit arrays.
/// @param orbit_n_pts Per-item sample counts.
/// @param periods Per-item oscillation periods.
/// @param cfg Shared PRC solver configuration.
/// @return Vector of `PrcResult`, one per input item.
/// @throws std::invalid_argument If input vector lengths differ.
inline std::vector<PrcResult> compute_adjoint_prc_batch(
    const std::vector<ad::NodeEvalContext> &ctxs,
    const std::vector<std::vector<double>> &orbits,
    const std::vector<int> &orbit_n_pts, const std::vector<double> &periods,
    const PrcConfig &cfg = {}) {
  const size_t n_items = ctxs.size();
  if (orbits.size() != n_items || orbit_n_pts.size() != n_items ||
      periods.size() != n_items) {
    throw std::invalid_argument(
        "compute_adjoint_prc_batch: input vectors must have identical length");
  }
  std::vector<PrcResult> results(n_items);
  if (n_items == 0u) return results;

  if (n_items > 1u) {
    const int hw = tvb::core::ThreadPool::global_default().num_threads();
    const int n_threads = static_cast<int>(
        std::min<size_t>(n_items, static_cast<size_t>(std::max(1, hw))));
    if (n_threads > 1) {
      tvb::core::ThreadPool::global_default().parallel_for(
          static_cast<int64_t>(n_items), n_threads,
          [&](int64_t idx) {
            const size_t i = static_cast<size_t>(idx);
            results[i] = compute_adjoint_prc(
                ctxs[i], orbits[i], orbit_n_pts[i], periods[i], cfg);
          });
      return results;
    }
  }

  for (size_t i = 0; i < n_items; ++i) {
    results[i] =
        compute_adjoint_prc(ctxs[i], orbits[i], orbit_n_pts[i], periods[i], cfg);
  }
  return results;
}

/// @brief Return ABI version compiled into `prc_engine`.
/// @return Packed monotonic ABI version integer.
uint32_t prc_engine_abi_version() noexcept;

/// @}
}  // namespace tvb::ir::bifurcation
