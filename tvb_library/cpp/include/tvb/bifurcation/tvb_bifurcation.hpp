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
/// @file tvb_bifurcation.hpp
/// @brief Pure C++17 bifurcation and continuation engine for TVB Neural Mass Models.
///
/// ZERO Python / nanobind / JS / Emscripten dependencies — compiled into both
/// the native `_cpp` extension and standalone `tvb_dyn_core.wasm`.
/// Provides a thread-safe real non-symmetric eigensolver (Osborne balancing +
/// Householder Hessenberg + Francis double-shift QR), multi-start damped Newton
/// equilibrium finding (`find_equilibria_node`), and hardened AUTO2000
/// continuation (`run_auto2000_node`, `run_auto2000_custom`).

#include <algorithm>
#include <array>
#include <cmath>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../models/tvb_model_node_ad.hpp"

#if defined(__has_include)
#if __has_include(<auto_c.h>)
#include <auto_f2c.h>
#include <auto_c.h>
#include <auto2000_runtime.h>
#else
#include "../../../third_party/auto2000/include/auto_f2c.h"
#include "../../../third_party/auto2000/include/auto_c.h"
#include "../../../third_party/auto2000/include/auto2000_runtime.h"
#endif
#else
#include "../../../third_party/auto2000/include/auto_f2c.h"
#include "../../../third_party/auto2000/include/auto_c.h"
#include "../../../third_party/auto2000/include/auto2000_runtime.h"
#endif

namespace tvb::ir::bifurcation {
/// @addtogroup tvb_bifurcation
/// @{

// ===========================================================================
// Dense Linear Algebra & Thread-Safe Real Non-Symmetric Eigensolver
// ===========================================================================

namespace detail {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 6.283185307179586476925286766559005768;

inline double dot_vec(const double *a, const double *b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

inline double l2_norm(const double *v, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += v[i] * v[i];
  return std::sqrt(s);
}

inline double linf_norm(const double *v, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) {
    const double av = std::fabs(v[i]);
    if (av > m) m = av;
  }
  return m;
}

inline bool all_finite(const double *v, int n) {
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(v[i])) return false;
  }
  return true;
}

}  // namespace detail

/// @brief Partial-pivoting dense linear solver `A * x = b` (`A` row-major `n x n`).
/// @param n Matrix dimension (`> 0`).
/// @param A_row_major Input matrix of size `n * n` in row-major order.
/// @param b Right-hand side vector of length `n`.
/// @param x Solution vector of length `n`.
/// @param pivot_tol Minimum absolute pivot magnitude before declaring singularity.
/// @return `true` on success, `false` if singular or non-finite.
inline bool solve_linear_system(int n, const double *A_row_major,
                                const double *b, double *x,
                                double pivot_tol = 1e-15) {
  if (n <= 0 || A_row_major == nullptr || b == nullptr || x == nullptr) {
    return false;
  }
  const size_t N = static_cast<size_t>(n);
  std::vector<double> M(N * (N + 1u));
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      const double v = A_row_major[i * N + j];
      if (!std::isfinite(v)) return false;
      M[i * (N + 1u) + j] = v;
    }
    if (!std::isfinite(b[i])) return false;
    M[i * (N + 1u) + N] = b[i];
  }

  for (size_t k = 0; k < N; ++k) {
    size_t piv = k;
    double max_v = std::fabs(M[k * (N + 1u) + k]);
    for (size_t i = k + 1u; i < N; ++i) {
      const double v = std::fabs(M[i * (N + 1u) + k]);
      if (v > max_v) {
        max_v = v;
        piv = i;
      }
    }
    if (!(max_v > pivot_tol)) return false;
    if (piv != k) {
      for (size_t j = k; j <= N; ++j) {
        std::swap(M[k * (N + 1u) + j], M[piv * (N + 1u) + j]);
      }
    }
    const double inv_diag = 1.0 / M[k * (N + 1u) + k];
    for (size_t i = k + 1u; i < N; ++i) {
      const double factor = M[i * (N + 1u) + k] * inv_diag;
      if (factor == 0.0) continue;
      for (size_t j = k + 1u; j <= N; ++j) {
        M[i * (N + 1u) + j] -= factor * M[k * (N + 1u) + j];
      }
    }
  }

  for (size_t ii = N; ii-- > 0;) {
    double sum = M[ii * (N + 1u) + N];
    for (size_t j = ii + 1u; j < N; ++j) {
      sum -= M[ii * (N + 1u) + j] * x[j];
    }
    const double diag = M[ii * (N + 1u) + ii];
    if (!(std::fabs(diag) > pivot_tol)) return false;
    x[ii] = sum / diag;
    if (!std::isfinite(x[ii])) return false;
  }
  return true;
}

/// @brief Compute unit-norm right nullvector of a nearly-singular `n x n`
///        row-major matrix via complete-pivoting LU.
/// @param n Matrix dimension (`> 0`).
/// @param A_row_major Input matrix of size `n * n` in row-major order.
/// @return Unit-norm right nullvector of length `max(0, n)`.
inline std::vector<double> null_vector_complete_pivoting(
    int n, const double *A_row_major) {
  std::vector<double> v(static_cast<size_t>(std::max(0, n)), 0.0);
  if (n <= 0 || A_row_major == nullptr) return v;
  if (n == 1) {
    v[0] = 1.0;
    return v;
  }
  const size_t N = static_cast<size_t>(n);
  std::vector<double> M(A_row_major, A_row_major + N * N);
  std::vector<size_t> col_perm(N);
  for (size_t j = 0; j < N; ++j) col_perm[j] = j;

  for (size_t k = 0; k + 1u < N; ++k) {
    size_t piv_r = k;
    size_t piv_c = k;
    double max_v = 0.0;
    for (size_t i = k; i < N; ++i) {
      for (size_t j = k; j < N; ++j) {
        const double av = std::fabs(M[i * N + j]);
        if (av > max_v) {
          max_v = av;
          piv_r = i;
          piv_c = j;
        }
      }
    }
    if (!(max_v > 1e-15)) break;
    if (piv_r != k) {
      for (size_t j = 0; j < N; ++j) {
        std::swap(M[k * N + j], M[piv_r * N + j]);
      }
    }
    if (piv_c != k) {
      for (size_t i = 0; i < N; ++i) {
        std::swap(M[i * N + k], M[i * N + piv_c]);
      }
      std::swap(col_perm[k], col_perm[piv_c]);
    }
    const double inv_diag = 1.0 / M[k * N + k];
    for (size_t i = k + 1u; i < N; ++i) {
      const double factor = M[i * N + k] * inv_diag;
      for (size_t j = k + 1u; j < N; ++j) {
        M[i * N + j] -= factor * M[k * N + j];
      }
    }
  }

  std::vector<double> y(N, 0.0);
  y[N - 1u] = 1.0;
  for (size_t ii = N - 1u; ii-- > 0;) {
    double sum = 0.0;
    for (size_t j = ii + 1u; j < N; ++j) {
      sum -= M[ii * N + j] * y[j];
    }
    const double diag = M[ii * N + ii];
    y[ii] = (std::fabs(diag) > 1e-14) ? (sum / diag) : 0.0;
  }

  double norm2 = 0.0;
  for (size_t j = 0; j < N; ++j) {
    v[col_perm[j]] = y[j];
    norm2 += y[j] * y[j];
  }
  const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 1.0;
  for (size_t j = 0; j < N; ++j) v[j] *= inv_norm;
  return v;
}

/// @brief Thread-safe real non-symmetric matrix eigensolver.
///
/// Executes:
/// 1. Osborne radix-2 diagonal balancing (preserves exact eigenvalues)
/// 2. Householder similarity reduction to upper Hessenberg form
/// 3. Francis double-shift QR with Wilkinson + EISPACK exceptional shifts
/// @param n Matrix dimension (`>= 0`).
/// @param A_row_major Input matrix `A_row_major[i * n + j]` (`n x n` real, row-major).
/// @param wr Output eigenvalue real parts (`0..n-1`).
/// @param wi Output eigenvalue imaginary parts (`0..n-1`); conjugate pairs appear
///           consecutively with positive imaginary part first.
/// @return `true` if all eigenvalues converged cleanly.
inline bool compute_real_eigenvalues(int n, const double *A_row_major,
                                     std::vector<double> &wr,
                                     std::vector<double> &wi) {
  wr.clear();
  wi.clear();
  if (n <= 0) return true;
  if (A_row_major == nullptr) return false;

  const size_t N = static_cast<size_t>(n);
  wr.assign(N, std::numeric_limits<double>::quiet_NaN());
  wi.assign(N, std::numeric_limits<double>::quiet_NaN());

  double max_abs = 0.0;
  for (size_t idx = 0; idx < N * N; ++idx) {
    const double v = A_row_major[idx];
    if (!std::isfinite(v)) return false;
    const double av = std::fabs(v);
    if (av > max_abs) max_abs = av;
  }

  if (n == 1) {
    wr[0] = A_row_major[0];
    wi[0] = 0.0;
    return true;
  }
  if (max_abs == 0.0) {
    wr.assign(N, 0.0);
    wi.assign(N, 0.0);
    return true;
  }

  // Scale extreme-magnitude matrices into well-conditioned range to prevent
  // intermediate overflow/underflow in 2x2 discriminants, balancing, and QR.
  double global_scale = 1.0;
  if (max_abs > 1e150 || max_abs < 1e-150) {
    global_scale = max_abs;
  }
  const double inv_global_scale = 1.0 / global_scale;

  if (n == 2) {
    const double a00 = A_row_major[0] * inv_global_scale;
    const double a01 = A_row_major[1] * inv_global_scale;
    const double a10 = A_row_major[2] * inv_global_scale;
    const double a11 = A_row_major[3] * inv_global_scale;
    const double p = 0.5 * (a00 - a11);
    const double q = p * p + a01 * a10;
    const double tr = a11 + p;
    if (q >= 0.0) {
      const double z = std::sqrt(q);
      wr[0] = (tr + z) * global_scale;
      wi[0] = 0.0;
      wr[1] = (tr - z) * global_scale;
      wi[1] = 0.0;
    } else {
      const double z = std::sqrt(-q);
      wr[0] = tr * global_scale;
      wi[0] = z * global_scale;
      wr[1] = tr * global_scale;
      wi[1] = -z * global_scale;
    }
    return std::isfinite(wr[0]) && std::isfinite(wi[0]) &&
           std::isfinite(wr[1]) && std::isfinite(wi[1]);
  }

  std::vector<double> H(N * N);
  for (size_t idx = 0; idx < N * N; ++idx) {
    H[idx] = A_row_major[idx] * inv_global_scale;
  }
  auto at = [&](int r, int c) -> double & {
    return H[static_cast<size_t>(r) * N + static_cast<size_t>(c)];
  };

  // Step 1: Osborne diagonal balancing (radix = 2, matching EISPACK balanc)
  // Guarded against Inf overflow and subnormal underflow on extreme scales.
  {
    constexpr double kRadix = 2.0;
    constexpr double kSqrdx = kRadix * kRadix;
    constexpr double kMaxF = 1e150;
    constexpr double kMinF = 1e-150;
    constexpr double kMaxC = std::numeric_limits<double>::max() / (kSqrdx * 4.0);
    constexpr double kMinC = std::numeric_limits<double>::min() * (kSqrdx * 4.0);
    bool converged = false;
    for (int sweep = 0; sweep < 64 && !converged; ++sweep) {
      converged = true;
      for (int i = 0; i < n; ++i) {
        double c = 0.0;
        double r = 0.0;
        for (int j = 0; j < n; ++j) {
          if (j == i) continue;
          c += std::fabs(at(j, i));
          r += std::fabs(at(i, j));
        }
        if (!(c > 0.0 && r > 0.0 && std::isfinite(c) && std::isfinite(r))) {
          continue;
        }
        const double s = c + r;
        if (!std::isfinite(s)) continue;
        double g = r / kRadix;
        double f = 1.0;
        while (g > 0.0 && c < g && f < kMaxF && c < kMaxC) {
          f *= kRadix;
          c *= kSqrdx;
        }
        g = r * kRadix;
        while (std::isfinite(g) && c > g && f > kMinF && c > kMinC) {
          f /= kRadix;
          c /= kSqrdx;
        }
        if (std::isfinite(f) && f > 0.0 && ((c + r) / f) < 0.95 * s) {
          const double inv_f = 1.0 / f;
          bool safe = std::isfinite(inv_f);
          for (int j = 0; j < n && safe; ++j) {
            if (!std::isfinite(at(i, j) * inv_f) ||
                !std::isfinite(at(j, i) * f)) {
              safe = false;
            }
          }
          if (safe) {
            converged = false;
            for (int j = 0; j < n; ++j) at(i, j) *= inv_f;
            for (int j = 0; j < n; ++j) at(j, i) *= f;
          }
        }
      }
    }
  }

  // Step 2: Householder similarity reduction to upper Hessenberg form
  std::vector<double> house_u(N, 0.0);
  for (int k = 0; k < n - 2; ++k) {
    double scale = 0.0;
    for (int i = k + 1; i < n; ++i) scale += std::fabs(at(i, k));
    if (scale == 0.0) continue;

    const int len = n - k - 1;
    double norm2 = 0.0;
    for (int i = 0; i < len; ++i) {
      const double ui = at(k + 1 + i, k) / scale;
      house_u[static_cast<size_t>(i)] = ui;
      norm2 += ui * ui;
    }
    double norm = std::sqrt(norm2);
    if (house_u[0] >= 0.0) norm = -norm;
    house_u[0] -= norm;

    double u2 = 0.0;
    for (int i = 0; i < len; ++i) {
      u2 += house_u[static_cast<size_t>(i)] * house_u[static_cast<size_t>(i)];
    }
    if (u2 <= 1e-30) continue;
    const double inv_u2 = 2.0 / u2;

    // Left multiply: H[k+1:n, k:n] -= (2/u^2) * u * (u^T H)
    for (int j = k; j < n; ++j) {
      double s = 0.0;
      for (int i = 0; i < len; ++i) {
        s += house_u[static_cast<size_t>(i)] * at(k + 1 + i, j);
      }
      s *= inv_u2;
      for (int i = 0; i < len; ++i) {
        at(k + 1 + i, j) -= s * house_u[static_cast<size_t>(i)];
      }
    }
    // Right multiply: H[0:n, k+1:n] -= (2/u^2) * (H u) * u^T
    for (int i = 0; i < n; ++i) {
      double s = 0.0;
      for (int j = 0; j < len; ++j) {
        s += at(i, k + 1 + j) * house_u[static_cast<size_t>(j)];
      }
      s *= inv_u2;
      for (int j = 0; j < len; ++j) {
        at(i, k + 1 + j) -= s * house_u[static_cast<size_t>(j)];
      }
    }
    // Clean exact zeros below subdiagonal
    for (int i = k + 2; i < n; ++i) at(i, k) = 0.0;
  }

  // Step 3: Francis double-shift QR iteration
  double norm_h = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = std::max(0, i - 1); j < n; ++j) {
      norm_h += std::fabs(at(i, j));
    }
  }
  const double eps = std::numeric_limits<double>::epsilon();  // ~2.22e-16

  int nn = n - 1;
  int out_idx = 0;
  int iter = 0;
  int total_iter = 0;
  const int max_total_iter = std::max(120, 60 * n);

  while (nn >= 0 && total_iter < max_total_iter) {
    int l = nn;
    while (l > 0) {
      double s = std::fabs(at(l - 1, l - 1)) + std::fabs(at(l, l));
      if (s == 0.0) s = (norm_h > 0.0) ? norm_h : 1.0;
      if (std::fabs(at(l, l - 1)) <= eps * s) {
        at(l, l - 1) = 0.0;
        break;
      }
      --l;
    }

    if (l == nn) {
      // 1x1 block deflated
      wr[static_cast<size_t>(out_idx)] = at(nn, nn);
      wi[static_cast<size_t>(out_idx)] = 0.0;
      ++out_idx;
      --nn;
      iter = 0;
    } else if (l == nn - 1) {
      // 2x2 block deflated
      const double p = 0.5 * (at(nn - 1, nn - 1) - at(nn, nn));
      const double q = p * p + at(nn, nn - 1) * at(nn - 1, nn);
      const double tr = at(nn, nn) + p;
      if (q >= 0.0) {
        const double z = std::sqrt(q);
        wr[static_cast<size_t>(out_idx)] = tr + z;
        wi[static_cast<size_t>(out_idx)] = 0.0;
        wr[static_cast<size_t>(out_idx + 1)] = tr - z;
        wi[static_cast<size_t>(out_idx + 1)] = 0.0;
      } else {
        const double z = std::sqrt(-q);
        wr[static_cast<size_t>(out_idx)] = tr;
        wi[static_cast<size_t>(out_idx)] = z;
        wr[static_cast<size_t>(out_idx + 1)] = tr;
        wi[static_cast<size_t>(out_idx + 1)] = -z;
      }
      out_idx += 2;
      nn -= 2;
      iter = 0;
    } else {
      ++iter;
      ++total_iter;
      double s = 0.0;
      double t = 0.0;
      if (iter % 10 == 0) {
        // Exceptional Wilkinson / EISPACK shift
        const double ad =
            std::fabs(at(nn, nn - 1)) + std::fabs(at(nn - 1, nn - 2));
        if ((iter / 10) % 2 == 1) {
          s = 1.5 * ad;
          t = 0.4375 * ad * ad;
        } else {
          s = 1.5 * ad;
          t = ad * ad;
        }
      } else {
        const double a = at(nn - 1, nn - 1);
        const double b = at(nn, nn);
        s = a + b;
        t = a * b - at(nn - 1, nn) * at(nn, nn - 1);
      }

      // Look for two consecutive small subdiagonal elements
      int m = nn - 2;
      double p = 0.0, q = 0.0, r = 0.0;
      for (; m >= l; --m) {
        const double hmm = at(m, m);
        const double r1 = at(m + 1, m);
        p = hmm * (hmm - s) + t + at(m, m + 1) * r1;
        q = r1 * (hmm + at(m + 1, m + 1) - s);
        r = r1 * at(m + 2, m + 1);
        const double sc = std::fabs(p) + std::fabs(q) + std::fabs(r);
        if (sc > 0.0) {
          p /= sc;
          q /= sc;
          r /= sc;
        }
        if (m == l) break;
        const double lhs =
            std::fabs(at(m, m - 1)) * (std::fabs(q) + std::fabs(r));
        const double rhs =
            std::fabs(p) *
            (std::fabs(at(m - 1, m - 1)) + std::fabs(hmm) +
             std::fabs(at(m + 1, m + 1)));
        if (lhs <= eps * rhs) break;
      }

      for (int i = m + 2; i <= nn; ++i) {
        at(i, i - 2) = 0.0;
        if (i > m + 2) at(i, i - 3) = 0.0;
      }

      // Double QR step involving rows l..nn and columns m..nn
      for (int k = m; k < nn; ++k) {
        const bool not_last = (k != nn - 1);
        if (k != m) {
          p = at(k, k - 1);
          q = at(k + 1, k - 1);
          r = not_last ? at(k + 2, k - 1) : 0.0;
        }
        const double x = std::fabs(p) + std::fabs(q) + std::fabs(r);
        if (x == 0.0) continue;
        p /= x;
        q /= x;
        r /= x;
        double ss = std::sqrt(p * p + q * q + r * r);
        if (p < 0.0) ss = -ss;
        if (k != m) {
          at(k, k - 1) = -ss * x;
        } else if (l != m) {
          at(k, k - 1) = -at(k, k - 1);
        }
        p += ss;
        const double xx = p / ss;
        const double yy = q / ss;
        const double zz = r / ss;
        q /= p;
        r /= p;

        // Row modification
        for (int j = k; j < n; ++j) {
          double pp = at(k, j) + q * at(k + 1, j);
          if (not_last) {
            pp += r * at(k + 2, j);
            at(k + 2, j) -= pp * zz;
          }
          at(k + 1, j) -= pp * yy;
          at(k, j) -= pp * xx;
        }
        // Column modification
        const int lim = std::min(nn, k + 3);
        for (int i = 0; i <= lim; ++i) {
          double pp = xx * at(i, k) + yy * at(i, k + 1);
          if (not_last) {
            pp += zz * at(i, k + 2);
            at(i, k + 2) -= pp * r;
          }
          at(i, k + 1) -= pp * q;
          at(i, k) -= pp;
        }
      }
    }
  }

  if (out_idx != n) return false;
  if (global_scale != 1.0) {
    for (size_t i = 0; i < N; ++i) {
      wr[i] *= global_scale;
      wi[i] *= global_scale;
    }
  }
  for (size_t i = 0; i < N; ++i) {
    if (!std::isfinite(wr[i]) || !std::isfinite(wi[i])) return false;
  }
  return true;
}

// ===========================================================================
// Equilibrium Finding & Stability Classification
// ===========================================================================

/// @brief Equilibrium point located by @ref find_equilibria_node with eigenvalues and stability.
struct EquilibriumPoint {
  std::vector<double> u;         ///< Equilibrium state vector (`ndim`).
  double residual_norm = 0.0;    ///< Euclidean residual norm `||f(u)||_2`.
  std::vector<double> eig_real;  ///< Real parts of Jacobian eigenvalues.
  std::vector<double> eig_imag;  ///< Imaginary parts of Jacobian eigenvalues.
  std::string stability;         ///< Stability classification label.
  bool stable = false;           ///< True if `n_unstable == 0` and all eigenvalues converged.
  int n_unstable = 0;            ///< Number of eigenvalues with positive real part.
};

/// @brief Options controlling multi-start damped Newton equilibrium search.
struct FindEquilibriaOptions {
  /// Optional per-variable `[lo, hi]` bounds (length `ndim`).
  std::vector<std::pair<double, double>> bounds;
  /// Explicit initial guesses (each length `ndim`).
  std::vector<std::vector<double>> initial_guesses;
  int n_starts = 64;          ///< Number of random LHS/Sobol multi-start seeds.
  int max_iter = 60;          ///< Maximum damped Newton iterations per seed.
  double tol = 1e-10;         ///< Residual convergence tolerance `||f(u)||_2`.
  double merge_tol = 1e-5;    ///< Euclidean deduplication distance between equilibria.
  uint64_t seed = 42;         ///< Deterministic PRNG seed for multi-start sampling.
};

/// @brief Linearized stability classification summary from Jacobian eigenvalues.
struct StabilitySummary {
  std::string label;     ///< Human-readable classification label (e.g. `"stable_focus"`, `"saddle"`).
  bool stable = false;   ///< True if `n_unstable == 0` and no non-finite eigenvalues.
  int n_unstable = 0;    ///< Count of eigenvalues with `Re(lambda) > zero_tol`.
};

/// @brief Classify equilibrium stability from complex eigenvalue pairs `(wr, wi)`.
/// @param wr Real parts of eigenvalues.
/// @param wi Imaginary parts of eigenvalues (matching `wr.size()`).
/// @param zero_tol Threshold below which `|Re(lambda)|` is treated as marginal/zero.
/// @return Classification label, boolean stability flag, and unstable eigenvalue count.
inline StabilitySummary classify_equilibrium_stability(
    const std::vector<double> &wr, const std::vector<double> &wi,
    double zero_tol = 1e-7) {
  StabilitySummary out;
  if (wr.empty() || wr.size() != wi.size()) {
    out.label = "unknown";
    return out;
  }
  int n_pos = 0;
  int n_neg = 0;
  int n_zero = 0;
  bool has_imag = false;
  for (size_t i = 0; i < wr.size(); ++i) {
    if (!std::isfinite(wr[i]) || !std::isfinite(wi[i])) {
      out.label = "unknown";
      return out;
    }
    if (wr[i] > zero_tol) {
      ++n_pos;
    } else if (wr[i] < -zero_tol) {
      ++n_neg;
    } else {
      ++n_zero;
    }
    if (std::fabs(wi[i]) > zero_tol) {
      has_imag = true;
    }
  }
  out.n_unstable = n_pos;
  out.stable = (n_pos == 0 && n_zero == 0);
  if (n_pos > 0 && n_neg > 0) {
    out.label = "saddle";
  } else if (n_pos == 0 && n_neg > 0) {
    out.label = has_imag ? "stable_focus" : "stable_node";
  } else if (n_pos > 0 && n_neg == 0) {
    out.label = has_imag ? "unstable_focus" : "unstable_node";
  } else {
    out.label = "center";
  }
  return out;
}

namespace detail {

inline double halton_value(uint64_t index, uint64_t base) {
  double f = 1.0;
  double r = 0.0;
  uint64_t i = index;
  while (i > 0u) {
    f /= static_cast<double>(base);
    r += f * static_cast<double>(i % base);
    i /= base;
  }
  return r;
}

inline uint64_t splitmix64(uint64_t &state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline double splitmix_u01(uint64_t &state) {
  return static_cast<double>(splitmix64(state) >> 11) *
         (1.0 / 9007199254740992.0);
}

inline uint64_t nth_prime(size_t idx) {
  static constexpr std::array<uint64_t, 32> kPrimes = {
      2,  3,  5,  7,  11, 13, 17, 19, 23, 29, 31,  37,  41,  43,  47,  53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131};
  return kPrimes[idx % kPrimes.size()];
}

inline bool damped_newton_step_lm(int n, const double *J, const double *f,
                                  double *du) {
  const size_t N = static_cast<size_t>(n);
  std::vector<double> neg_f(N);
  for (size_t i = 0; i < N; ++i) neg_f[i] = -f[i];
  if (solve_linear_system(n, J, neg_f.data(), du, 1e-13)) {
    return true;
  }
  // Fallback: Tikhonov-damped normal equations (J^T J + lambda I) du = -J^T f
  std::vector<double> JTJ(N * N, 0.0);
  std::vector<double> rhs(N, 0.0);
  double diag_scale = 0.0;
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      double s = 0.0;
      for (size_t k = 0; k < N; ++k) s += J[k * N + i] * J[k * N + j];
      JTJ[i * N + j] = s;
    }
    diag_scale = std::max(diag_scale, JTJ[i * N + i]);
    double rs = 0.0;
    for (size_t k = 0; k < N; ++k) rs -= J[k * N + i] * f[k];
    rhs[i] = rs;
  }
  const double lam = std::max(1e-8, 1e-6 * diag_scale);
  for (size_t i = 0; i < N; ++i) JTJ[i * N + i] += lam;
  return solve_linear_system(n, JTJ.data(), rhs.data(), du, 1e-15);
}

}  // namespace detail

/// @brief Locate unique equilibrium points for @p ctx via multi-start damped Newton iteration.
/// @param ctx Single-node evaluation context.
/// @param opts Multi-start Newton bounds, seeds, and convergence tolerances.
/// @return Deduplicated vector of equilibria with eigenvalues and stability classifications.
/// @throws std::invalid_argument If `ndim <= 0` or `opts` dimensions mismatch.
inline std::vector<EquilibriumPoint> find_equilibria_node(
    const ad::NodeEvalContext &ctx, const FindEquilibriaOptions &opts = {}) {
  const int ndim = ctx.ndim();
  if (ndim <= 0) {
    throw std::invalid_argument("find_equilibria_node: ndim must be > 0");
  }
  const size_t N = static_cast<size_t>(ndim);

  // Build effective bounds (actual constraints) and finite sampling box.
  std::vector<double> lo_bound(N, -std::numeric_limits<double>::infinity());
  std::vector<double> hi_bound(N, std::numeric_limits<double>::infinity());
  std::vector<double> sample_lo(N, -10.0);
  std::vector<double> sample_hi(N, 10.0);

  if (!opts.bounds.empty()) {
    if (opts.bounds.size() != N) {
      throw std::invalid_argument(
          "find_equilibria_node: bounds length (" +
          std::to_string(opts.bounds.size()) + ") != ndim (" +
          std::to_string(N) + ")");
    }
    for (size_t i = 0; i < N; ++i) {
      double lo = opts.bounds[i].first;
      double hi = opts.bounds[i].second;
      if (lo > hi) std::swap(lo, hi);
      lo_bound[i] = lo;
      hi_bound[i] = hi;
      const bool fin_lo = std::isfinite(lo);
      const bool fin_hi = std::isfinite(hi);
      if (fin_lo && fin_hi) {
        sample_lo[i] = lo;
        sample_hi[i] = hi;
      } else if (fin_lo) {
        sample_lo[i] = lo;
        sample_hi[i] = lo + 20.0;
      } else if (fin_hi) {
        sample_lo[i] = hi - 20.0;
        sample_hi[i] = hi;
      } else {
        sample_lo[i] = -10.0;
        sample_hi[i] = 10.0;
      }
    }
  }

  // Assemble deterministic multi-start guesses:
  // 1) Explicit initial_guesses
  // 2) Box midpoint (when n_starts > 0)
  // 3) Cranley-Patterson shifted Halton sequence inside [sample_lo, sample_hi]
  std::vector<std::vector<double>> starts;
  starts.reserve(opts.initial_guesses.size() +
                 static_cast<size_t>(std::max(0, opts.n_starts)));
  for (const auto &g : opts.initial_guesses) {
    if (g.size() != N) {
      throw std::invalid_argument(
          "find_equilibria_node: initial_guess length != ndim");
    }
    starts.push_back(g);
  }

  if (opts.n_starts > 0) {
    std::vector<double> mid(N);
    for (size_t i = 0; i < N; ++i) {
      mid[i] = 0.5 * (sample_lo[i] + sample_hi[i]);
    }
    starts.push_back(std::move(mid));

    uint64_t rng = opts.seed ^ 0x517cc1b727220a95ULL;
    std::vector<double> shift(N);
    for (size_t i = 0; i < N; ++i) shift[i] = detail::splitmix_u01(rng);

    for (int s = 1; s < opts.n_starts; ++s) {
      std::vector<double> pt(N);
      const uint64_t h_idx = static_cast<uint64_t>(s);
      for (size_t i = 0; i < N; ++i) {
        double h = detail::halton_value(h_idx, detail::nth_prime(i)) + shift[i];
        if (h >= 1.0) h -= 1.0;
        pt[i] = sample_lo[i] + h * (sample_hi[i] - sample_lo[i]);
      }
      starts.push_back(std::move(pt));
    }
  }

  auto clamp_to_bounds = [&](std::vector<double> &u) {
    for (size_t i = 0; i < N; ++i) {
      if (std::isfinite(lo_bound[i]) && u[i] < lo_bound[i]) u[i] = lo_bound[i];
      if (std::isfinite(hi_bound[i]) && u[i] > hi_bound[i]) u[i] = hi_bound[i];
    }
  };

  auto within_bounds = [&](const std::vector<double> &u) -> bool {
    const double eps_b = 1e-6;
    for (size_t i = 0; i < N; ++i) {
      if (!std::isfinite(u[i])) return false;
      if (std::isfinite(lo_bound[i]) && u[i] < lo_bound[i] - eps_b) return false;
      if (std::isfinite(hi_bound[i]) && u[i] > hi_bound[i] + eps_b) return false;
    }
    return true;
  };

  std::vector<double> f(N), f_trial(N), J(N * N), du(N), u_trial(N);
  std::vector<EquilibriumPoint> results;

  const int max_iter = std::max(1, opts.max_iter);
  const double tol = std::max(1e-15, opts.tol);
  const double merge_tol = std::max(0.0, opts.merge_tol);

  for (const auto &start : starts) {
    std::vector<double> u = start;
    clamp_to_bounds(u);

    bool converged = false;
    double res_norm = std::numeric_limits<double>::infinity();

    for (int it = 0; it < max_iter; ++it) {
      try {
        ad::eval_single_node_jac(ctx, u.data(), nullptr, nullptr, 0, f.data(),
                                 J.data(), nullptr);
      } catch (...) {
        break;
      }
      if (!detail::all_finite(f.data(), ndim) ||
          !detail::all_finite(J.data(), ndim * ndim)) {
        break;
      }

      const double res_inf = detail::linf_norm(f.data(), ndim);
      res_norm = detail::l2_norm(f.data(), ndim);
      if (res_inf <= tol && res_norm <= tol * std::sqrt(static_cast<double>(N))) {
        converged = true;
        break;
      }

      if (!detail::damped_newton_step_lm(ndim, J.data(), f.data(), du.data())) {
        break;
      }
      if (!detail::all_finite(du.data(), ndim)) break;

      // Limit single-step excursion so exponential/rational models don't blow up
      const double step_norm = detail::l2_norm(du.data(), ndim);
      double max_step = 0.0;
      for (size_t i = 0; i < N; ++i) {
        const double span = std::max(1.0, sample_hi[i] - sample_lo[i]);
        max_step = std::max(max_step, span);
      }
      const double cap = 5.0 * max_step;
      if (step_norm > cap && step_norm > 0.0) {
        const double sc = cap / step_norm;
        for (size_t i = 0; i < N; ++i) du[i] *= sc;
      }

      // Backtracking Armijo line search
      double alpha = 1.0;
      bool accepted = false;
      for (int ls = 0; ls < 14; ++ls) {
        for (size_t i = 0; i < N; ++i) {
          u_trial[i] = u[i] + alpha * du[i];
        }
        clamp_to_bounds(u_trial);
        bool eval_ok = true;
        try {
          ad::eval_single_node_f(ctx, u_trial.data(), nullptr, f_trial.data());
        } catch (...) {
          eval_ok = false;
        }
        if (eval_ok && detail::all_finite(f_trial.data(), ndim)) {
          const double trial_norm = detail::l2_norm(f_trial.data(), ndim);
          if (trial_norm < (1.0 - 1e-4 * alpha) * res_norm ||
              detail::linf_norm(f_trial.data(), ndim) <= tol) {
            u = u_trial;
            res_norm = trial_norm;
            accepted = true;
            break;
          }
        }
        alpha *= 0.5;
      }
      if (!accepted) break;
      if (detail::linf_norm(f_trial.data(), ndim) <= tol) {
        converged = true;
        break;
      }
    }

    if (!converged || !within_bounds(u)) continue;

    // Final exact verification & Jacobian evaluation at converged root
    try {
      ad::eval_single_node_jac(ctx, u.data(), nullptr, nullptr, 0, f.data(),
                               J.data(), nullptr);
    } catch (...) {
      continue;
    }
    if (!detail::all_finite(f.data(), ndim) ||
        !detail::all_finite(J.data(), ndim * ndim)) {
      continue;
    }
    res_norm = detail::l2_norm(f.data(), ndim);
    if (detail::linf_norm(f.data(), ndim) > tol * 10.0) continue;

    // Deduplicate against already-found equilibria
    int dup_idx = -1;
    for (size_t k = 0; k < results.size(); ++k) {
      double d2 = 0.0;
      for (size_t i = 0; i < N; ++i) {
        const double diff = u[i] - results[k].u[i];
        d2 += diff * diff;
      }
      if (std::sqrt(d2) <= merge_tol) {
        dup_idx = static_cast<int>(k);
        break;
      }
    }
    if (dup_idx >= 0) {
      if (res_norm < results[static_cast<size_t>(dup_idx)].residual_norm) {
        std::vector<double> wr, wi;
        compute_real_eigenvalues(ndim, J.data(), wr, wi);
        const StabilitySummary st = classify_equilibrium_stability(wr, wi);
        EquilibriumPoint &ep = results[static_cast<size_t>(dup_idx)];
        ep.u = u;
        ep.residual_norm = res_norm;
        ep.eig_real = std::move(wr);
        ep.eig_imag = std::move(wi);
        ep.stability = st.label;
        ep.stable = st.stable;
        ep.n_unstable = st.n_unstable;
      }
      continue;
    }

    std::vector<double> wr, wi;
    compute_real_eigenvalues(ndim, J.data(), wr, wi);
    const StabilitySummary st = classify_equilibrium_stability(wr, wi);

    EquilibriumPoint ep;
    ep.u = std::move(u);
    ep.residual_norm = res_norm;
    ep.eig_real = std::move(wr);
    ep.eig_imag = std::move(wi);
    ep.stability = st.label;
    ep.stable = st.stable;
    ep.n_unstable = st.n_unstable;
    results.push_back(std::move(ep));
  }

  std::sort(results.begin(), results.end(),
            [](const EquilibriumPoint &a, const EquilibriumPoint &b) {
              return a.u < b.u;
            });
  return results;
}

// ===========================================================================
// AUTO2000 Continuation Types & Type-Code Decoding
// ===========================================================================

/// @brief Decode an AUTO2000 `itp` special-point code into its symbolic type label (e.g., `"LP"`, `"HB"`).
/// @param itp Integer AUTO2000 point-type code.
/// @return Short type string (`"BP"`, `"LP"`, `"HB"`, `"LPC"`, `"PD"`, `"TR"`, `"GH"`, `"UZ"`, etc.).
inline std::string decode_auto_itp(int itp) {
  if (itp == 1) return "BP";
  if (itp == 2) return "LP";
  if (itp == 3) return "HB";
  if (itp == 4) return "RG";
  if (itp == 5) return "LPC";
  if (itp == 6) return "BPC";
  if (itp == 7) return "PD";
  if (itp == 8) return "TR";
  if (itp == 9) return "EP";
  if (itp == -32) return "GH";
  if (itp < 0) {
    const int base = std::abs(itp) % 10;
    if (base == 4) return "UZ";
    if (base == 9) return "MX";
    return std::to_string(itp);
  }
  if (itp >= 10) {
    const int base = itp % 10;
    if (base == 1) return "BP";
    if (base == 2) return "LP";
    if (base == 3) return "HB";
    if (base == 4) return "RG";
    if (base == 5) return "LPC";
    if (base == 6) return "BPC";
    if (base == 7) return "PD";
    if (base == 8) return "TR";
    if (base == 9) return "EP";
  }
  return std::to_string(itp);
}

/// @brief Special bifurcation or stopping point detected along a continuation branch.
struct SpecialPointData {
  int lab = 0;                   ///< AUTO2000 label index (`LAB`).
  int itp = 0;                   ///< AUTO2000 point-type code (`ITP`).
  std::string ty;                ///< Decoded bifurcation type label (e.g. `"LP"`, `"HB"`, `"BT"`, `"GH"`).
  double par1 = 0.0;             ///< Value of primary continuation parameter `par[icp[0]]`.
  double par2 = 0.0;             ///< Value of secondary continuation parameter `par[icp[1]]`.
  double period = 0.0;           ///< Oscillation period `T` for limit-cycle branches (`par[10]`).
  std::vector<double> u;         ///< State vector of length `ndim`.
  std::vector<double> u1_based;  ///< Raw AUTO solution vector `u[0..nar-1]` (`u[0] = t`).
  std::vector<double> par;       ///< Full AUTO parameter array (length `NPARX = 150`).

  // BVP / LC collocation mesh payload (for seamless LC/LPC/PD/TR/HOM restarts)
  bool has_mesh = false;         ///< True when a collocation BVP mesh payload is populated.
  int nar = 0;                   ///< AUTO BVP augmented state dimension (`ndim + 1`).
  int ntst = 0;                  ///< Number of mesh intervals in BVP collocation.
  int ncol = 0;                  ///< Number of collocation points per mesh interval.
  int ntpl = 0;                  ///< Total number of collocation time points (`ntst * ncol + 1`).
  int nfpr = 0;                  ///< Number of free AUTO continuation parameters.
  std::vector<int> icp;          ///< Free parameter indices used at this point (length `nfpr`).
  std::vector<double> rldot;     ///< Parameter tangent components along branch (length `nfpr`).
  std::vector<double> t;         ///< Normalized mesh time grid in `[0, 1]` (length `ntpl`).
  std::vector<double> ups;       ///< Collocation state values, flat `(ntpl, nar - 1)` row-major.
  std::vector<double> udotps;    ///< Collocation state derivatives, flat `(ntpl, nar - 1)` row-major.
};

/// @brief Sampled point along an equilibrium or limit-cycle continuation branch.
struct BranchPoint {
  double par1 = 0.0;             ///< Primary continuation parameter value.
  double par2 = 0.0;             ///< Secondary continuation parameter value (if 2-parameter).
  double period = 0.0;           ///< Orbit period `T` for periodic branches.
  std::vector<double> u;         ///< Equilibrium state `u`, or limit-cycle per-coordinate `u_max`.
  std::vector<double> u_min;     ///< Limit-cycle per-coordinate `u_min` (empty for equilibria).
  std::vector<double> eig_real;  ///< Real parts of linearized Jacobian / Floquet eigenvalues.
  std::vector<double> eig_imag;  ///< Imaginary parts of linearized eigenvalues.
  bool has_stability = false;    ///< True when stability eigenvalues were computed at this point.
  bool stable = false;           ///< Linear stability flag at this branch point.
  int n_unstable = 0;            ///< Number of unstable eigenvalues / Floquet multipliers.
};

/// @brief AUTO2000 continuation configuration and restart parameters.
struct ContinuationConfig {
  int ips = 1;       ///< Problem type (`1`: equilibrium AE, `2`: periodic orbit LC, `9`: homoclinic).
  int irs = 0;       ///< Restart label (`0` for cold start, nonzero with `restart_sp`).
  int ilp = 1;       ///< Fold detection flag (`1` enabled, `0` disabled).
  int isw = 1;       ///< Branch-switching / continuation mode (`1`: 1D, `2`/`-2`: 2D or branch switch).
  int isp = 2;       ///< Bifurcation/special-point detection level (`0` off, `2` full).
  int nmx = 200;     ///< Maximum continuation steps along the branch.
  int npr = 200;     ///< Step interval for outputting regular solution points.
  int ntst = 50;     ///< Number of BVP collocation mesh intervals.
  int ncol = 4;      ///< Number of collocation points per interval.
  int iad = 3;       ///< Adaptive mesh adaptation interval.
  int iads = 1;      ///< Step-size adaptation interval.
  int itmx = 8;      ///< Maximum Newton-chord iterations per step.
  int itnw = 5;      ///< Maximum Newton iterations before step-size halving.
  int nwtn = 3;      ///< Iterations using full Jacobian before chord reuse.

  double ds = 0.05;     ///< Signed initial pseudo-arclength step size.
  double dsmin = 1e-4;  ///< Minimum allowed pseudo-arclength step size.
  double dsmax = 0.2;   ///< Maximum allowed pseudo-arclength step size.
  double rl0 = -1e30;   ///< Lower bound on primary continuation parameter `par[icp[0]]`.
  double rl1 = 1e30;    ///< Upper bound on primary continuation parameter `par[icp[0]]`.
  double a0 = -1e30;    ///< Lower bound on L2 solution norm.
  double a1 = 1e30;     ///< Upper bound on L2 solution norm.
  double epsl = 1e-7;   ///< Relative convergence tolerance for continuation parameters.
  double epsu = 1e-7;   ///< Relative convergence tolerance for state variables.
  double epss = 1e-5;   ///< Convergence tolerance for special-point location.

  bool use_analytic_jac = true;  ///< Use analytic AD/custom Jacobian when available.
  bool detect_codim2 = true;     ///< Evaluate CP, BT, GH, ZH, and HH codim-2 test functions on 2D branches.

  /// Optional explicit AUTO2000 `ICP` indices (`0`-based into AUTO `par[]`);
  /// leave empty to auto-select based on `(ips, isw, active_param_indices)`.
  std::vector<int> icp;

  /// Optional user-defined zero/stopping parameter indices (`0`-based into AUTO `par[]`).
  std::vector<int> iuz;
  /// Target threshold values corresponding 1-to-1 with `iuz`.
  std::vector<double> vuz;

  /// Model parameter indices (1 or 2 entries) mapped to `par[0]`, `par[1]` in `run_auto2000_node`.
  std::vector<int> active_param_indices;

  /// Starting equilibrium state vector (length `ndim`) when `irs == 0`.
  std::vector<double> u0;

  /// Initial AUTO `par[]` values when `irs == 0` in `run_auto2000_custom`.
  std::vector<double> par0;

  /// Whether `restart_sp` holds a valid restart equilibrium or BVP special point.
  bool has_restart_sp = false;
  /// Restart special-point payload used when `has_restart_sp == true`.
  SpecialPointData restart_sp;
};

/// @brief Output branch points, detected special points, and diagnostics from AUTO2000.
struct ContinuationResult {
  int ips = 1;                                    ///< Effective AUTO2000 problem type (`IPS`).
  int isw = 1;                                    ///< Effective AUTO2000 branch switch (`ISW`).
  bool is_2d = false;                             ///< True if continuation ran in 2-parameter mode.
  std::vector<BranchPoint> points;                ///< Sampled points along the computed branch.
  std::vector<SpecialPointData> special_points;   ///< Detected bifurcations, folds, and stopping points.
  std::string error;                              ///< Non-empty error message if continuation failed cleanly.
  std::exception_ptr captured_exc;                ///< Captured callback exception, if any.
};

/// @brief User-supplied custom ODE right-hand side callback for @ref run_auto2000_custom.
/// @ingroup tvb_bifurcation
using CustomFuncFn =
    std::function<void(int ndim, const double *u, const double *par, double *f)>;

/// @brief User-supplied custom Jacobian callback for @ref run_auto2000_custom.
/// @ingroup tvb_bifurcation
using CustomJacFn = std::function<void(
    int ndim, const double *u, const int *icp, const double *par, int ijac,
    double *f, double *dfdu_col_major, double *dfdp_col_major)>;

// ===========================================================================
// Internal AUTO2000 Runner, Stability & Codim-2 Test Functions (CP/BT/GH/ZH/HH)
// ===========================================================================

namespace detail {

// Same-thread re-entrancy guard (AUTO2000 uses thread-local state and is not
// re-entrant on the same thread).
struct Auto2000ReentrancyGuard {
  static bool &in_progress() {
    thread_local bool active = false;
    return active;
  }

  Auto2000ReentrancyGuard() {
    if (in_progress()) {
      throw std::runtime_error("AUTO2000 continuation is not re-entrant");
    }
    in_progress() = true;
  }

  ~Auto2000ReentrancyGuard() { in_progress() = false; }

  Auto2000ReentrancyGuard(const Auto2000ReentrancyGuard &) = delete;
  Auto2000ReentrancyGuard &operator=(const Auto2000ReentrancyGuard &) = delete;
};

// Classify stability of a branch point from AUTO2000 eigenvalues (IPS=1) or
// Floquet multipliers (IPS=2). Excludes the trivial Floquet multiplier closest
// to (1, 0) for IPS=2.
inline void classify_branch_point_stability(int ips, int isw, BranchPoint &pt) {
  pt.has_stability = false;
  pt.stable = false;
  pt.n_unstable = 0;
  if (std::abs(isw) == 2 || pt.eig_real.empty()) return;

  const size_t m = pt.eig_real.size();
  if (ips == 1 || ips == 0) {
    int n_u = 0;
    for (size_t i = 0; i < m; ++i) {
      if (pt.eig_real[i] > 1e-6) ++n_u;
    }
    pt.has_stability = true;
    pt.n_unstable = n_u;
    pt.stable = (n_u == 0);
  } else if (ips == 2) {
    size_t trivial_idx = 0;
    double best_dist = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < m; ++i) {
      const double d = std::hypot(pt.eig_real[i] - 1.0, pt.eig_imag[i]);
      if (d < best_dist) {
        best_dist = d;
        trivial_idx = i;
      }
    }
    int n_u = 0;
    for (size_t i = 0; i < m; ++i) {
      if (i == trivial_idx) continue;
      const double mag = std::hypot(pt.eig_real[i], pt.eig_imag[i]);
      if (mag > 1.0 + 1e-5) ++n_u;
    }
    pt.has_stability = true;
    pt.n_unstable = n_u;
    pt.stable = (n_u == 0);
  }
}

using EvalFFn = std::function<void(const double *u, double p0, double p1, double *f)>;
using EvalJFn = std::function<void(const double *u, double p0, double p1, double *J_row_major)>;

inline void deriv2a(const EvalFFn &eval_f, int n, const double *x, double p0,
                    double p1, const double *u, double *out) {
  double max_x = 1.0;
  for (int i = 0; i < n; ++i) max_x = std::max(max_x, std::fabs(x[i]));
  const double h = 1e-4 * max_x;
  const size_t N = static_cast<size_t>(n);
  std::vector<double> f0(N), fp(N), fm(N), xp(N), xm(N);
  eval_f(x, p0, p1, f0.data());
  for (size_t i = 0; i < N; ++i) {
    xp[i] = x[i] + h * u[i];
    xm[i] = x[i] - h * u[i];
  }
  eval_f(xp.data(), p0, p1, fp.data());
  eval_f(xm.data(), p0, p1, fm.data());
  const double inv_h2 = 1.0 / (h * h);
  for (size_t i = 0; i < N; ++i) {
    out[i] = (fp[i] - 2.0 * f0[i] + fm[i]) * inv_h2;
  }
}

inline void deriv2b(const EvalFFn &eval_f, int n, const double *x, double p0,
                    double p1, const double *u, const double *v, double *out) {
  double max_x = 1.0;
  for (int i = 0; i < n; ++i) max_x = std::max(max_x, std::fabs(x[i]));
  const double h = 1e-4 * max_x;
  const size_t N = static_cast<size_t>(n);
  std::vector<double> xpp(N), xpm(N), xmp(N), xmm(N);
  std::vector<double> fpp(N), fpm(N), fmp(N), fmm(N);
  for (size_t i = 0; i < N; ++i) {
    xpp[i] = x[i] + h * (u[i] + v[i]);
    xpm[i] = x[i] + h * (u[i] - v[i]);
    xmp[i] = x[i] - h * (u[i] - v[i]);
    xmm[i] = x[i] - h * (u[i] + v[i]);
  }
  eval_f(xpp.data(), p0, p1, fpp.data());
  eval_f(xpm.data(), p0, p1, fpm.data());
  eval_f(xmp.data(), p0, p1, fmp.data());
  eval_f(xmm.data(), p0, p1, fmm.data());
  const double inv_4h2 = 0.25 / (h * h);
  for (size_t i = 0; i < N; ++i) {
    out[i] = (fpp[i] - fpm[i] - fmp[i] + fmm[i]) * inv_4h2;
  }
}

inline void deriv3a(const EvalFFn &eval_f, int n, const double *x, double p0,
                    double p1, const double *u, double *out) {
  double max_x = 1.0;
  for (int i = 0; i < n; ++i) max_x = std::max(max_x, std::fabs(x[i]));
  const double h = 5e-3 * max_x;
  const size_t N = static_cast<size_t>(n);
  std::vector<double> xp1(N), xm1(N), xp2(N), xm2(N);
  std::vector<double> fp1(N), fm1(N), fp2(N), fm2(N);
  for (size_t i = 0; i < N; ++i) {
    xp1[i] = x[i] + h * u[i];
    xm1[i] = x[i] - h * u[i];
    xp2[i] = x[i] + 2.0 * h * u[i];
    xm2[i] = x[i] - 2.0 * h * u[i];
  }
  eval_f(xp1.data(), p0, p1, fp1.data());
  eval_f(xm1.data(), p0, p1, fm1.data());
  eval_f(xp2.data(), p0, p1, fp2.data());
  eval_f(xm2.data(), p0, p1, fm2.data());
  const double inv_2h3 = 0.5 / (h * h * h);
  for (size_t i = 0; i < N; ++i) {
    out[i] = (fp2[i] - 2.0 * fp1[i] + 2.0 * fm1[i] - fm2[i]) * inv_2h3;
  }
}

inline bool compute_first_lyapunov(const EvalFFn &eval_f, int n,
                                   const double *x, double p0, double p1,
                                   double omega, const double *J,
                                   double &l1_out) {
  if (!(omega > 1e-6)) return false;
  const size_t N = static_cast<size_t>(n);
  const size_t N2 = 2u * N;
  std::vector<double> Mq(N2 * N2, 0.0);
  std::vector<double> Mp(N2 * N2, 0.0);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      Mq[i * N2 + j] = J[i * N + j];
      Mq[(N + i) * N2 + (N + j)] = J[i * N + j];
      Mp[i * N2 + j] = J[j * N + i];
      Mp[(N + i) * N2 + (N + j)] = J[j * N + i];
    }
    Mq[i * N2 + (N + i)] = omega;
    Mq[(N + i) * N2 + i] = -omega;
    Mp[i * N2 + (N + i)] = -omega;
    Mp[(N + i) * N2 + i] = omega;
  }

  const std::vector<double> q_vec =
      null_vector_complete_pivoting(static_cast<int>(N2), Mq.data());
  const std::vector<double> p_vec =
      null_vector_complete_pivoting(static_cast<int>(N2), Mp.data());

  const double *qR = q_vec.data();
  const double *qI = q_vec.data() + N;
  std::vector<double> pR(p_vec.begin(), p_vec.begin() + static_cast<ptrdiff_t>(N));
  std::vector<double> pI(p_vec.begin() + static_cast<ptrdiff_t>(N), p_vec.end());

  const double re_pq = dot_vec(pR.data(), qR, n) + dot_vec(pI.data(), qI, n);
  const double im_pq = dot_vec(pR.data(), qI, n) - dot_vec(pI.data(), qR, n);
  const double denom = re_pq * re_pq + im_pq * im_pq;
  if (!(denom > 1e-20)) return false;

  for (size_t i = 0; i < N; ++i) {
    const double pr = pR[i];
    const double pi = pI[i];
    pR[i] = (pr * re_pq - pi * im_pq) / denom;
    pI[i] = (pi * re_pq + pr * im_pq) / denom;
  }

  std::vector<double> a(N), b(N), c(N), ab_sum(N), r(N);
  deriv2a(eval_f, n, x, p0, p1, qR, a.data());
  deriv2a(eval_f, n, x, p0, p1, qI, b.data());
  deriv2b(eval_f, n, x, p0, p1, qR, qI, c.data());
  for (size_t i = 0; i < N; ++i) ab_sum[i] = a[i] + b[i];
  if (!solve_linear_system(n, J, ab_sum.data(), r.data(), 1e-14)) return false;

  std::vector<double> Ms(N2 * N2, 0.0);
  std::vector<double> rhs_s(N2, 0.0);
  std::vector<double> s_vec(N2, 0.0);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      Ms[i * N2 + j] = -J[i * N + j];
      Ms[(N + i) * N2 + (N + j)] = -J[i * N + j];
    }
    Ms[i * N2 + (N + i)] = -2.0 * omega;
    Ms[(N + i) * N2 + i] = 2.0 * omega;
    rhs_s[i] = a[i] - b[i];
    rhs_s[N + i] = 2.0 * c[i];
  }
  if (!solve_linear_system(static_cast<int>(N2), Ms.data(), rhs_s.data(),
                           s_vec.data(), 1e-14)) {
    return false;
  }
  const double *sR = s_vec.data();
  const double *sI = s_vec.data() + N;

  std::vector<double> bQrR(N), bQrI(N);
  deriv2b(eval_f, n, x, p0, p1, qR, r.data(), bQrR.data());
  deriv2b(eval_f, n, x, p0, p1, qI, r.data(), bQrI.data());
  const double sigma =
      dot_vec(pR.data(), bQrR.data(), n) + dot_vec(pI.data(), bQrI.data(), n);

  std::vector<double> bqRsR(N), bqIsI(N), bqRsI(N), bqIsR(N);
  deriv2b(eval_f, n, x, p0, p1, qR, sR, bqRsR.data());
  deriv2b(eval_f, n, x, p0, p1, qI, sI, bqIsI.data());
  deriv2b(eval_f, n, x, p0, p1, qR, sI, bqRsI.data());
  deriv2b(eval_f, n, x, p0, p1, qI, sR, bqIsR.data());
  const double delta = dot_vec(pR.data(), bqRsR.data(), n) +
                       dot_vec(pR.data(), bqIsI.data(), n) +
                       dot_vec(pI.data(), bqRsI.data(), n) -
                       dot_vec(pI.data(), bqIsR.data(), n);

  std::vector<double> c1(N), c2(N), q_plus(N), q_minus(N), c_plus(N), c_minus(N);
  deriv3a(eval_f, n, x, p0, p1, qR, c1.data());
  deriv3a(eval_f, n, x, p0, p1, qI, c2.data());
  for (size_t i = 0; i < N; ++i) {
    q_plus[i] = qR[i] + qI[i];
    q_minus[i] = qR[i] - qI[i];
  }
  deriv3a(eval_f, n, x, p0, p1, q_plus.data(), c_plus.data());
  deriv3a(eval_f, n, x, p0, p1, q_minus.data(), c_minus.data());

  std::vector<double> reC(N), imC(N);
  for (size_t i = 0; i < N; ++i) {
    reC[i] = c1[i] + (c_plus[i] + c_minus[i] - 2.0 * c1[i]) / 6.0;
    imC[i] = c2[i] + (c_plus[i] - c_minus[i] - 2.0 * c2[i]) / 6.0;
  }
  const double gamma =
      dot_vec(pR.data(), reC.data(), n) + dot_vec(pI.data(), imC.data(), n);
  const double l1 = (gamma - 2.0 * sigma + delta) / (2.0 * omega);
  if (!std::isfinite(l1)) return false;
  l1_out = l1;
  return true;
}

inline void align_vec(std::vector<double> &v, const std::vector<double> &prev) {
  if (prev.size() != v.size()) return;
  double d = 0.0;
  for (size_t i = 0; i < v.size(); ++i) d += v[i] * prev[i];
  if (d < 0.0) {
    for (double &x : v) x = -x;
  }
}

// Detect and label codim-2 points (CP, BT, GH, ZH, HH) on 2D LP/HB curves.
inline void detect_codim2_special_points(
    const AutoData &data, int ndim, int p1_slot, int p2_slot,
    const SpecialPointData &restart_sp, const EvalFFn &eval_f,
    const EvalJFn &eval_j, const std::vector<BranchPoint> &points,
    std::vector<SpecialPointData> &special_points) {
  const int r_itp = restart_sp.itp;
  const bool is_lp2 = (r_itp == 2 || std::abs(r_itp) / 10 == 2);
  const bool is_hb2 = (r_itp == 3 || std::abs(r_itp) / 10 == 3);
  if ((!is_lp2 && !is_hb2) || points.size() < 2u || data.u == nullptr) return;
  const size_t slot1 =
      (p1_slot >= 0 && p1_slot < NPARX) ? static_cast<size_t>(p1_slot) : 0u;
  const size_t slot2 =
      (p2_slot >= 0 && p2_slot < NPARX) ? static_cast<size_t>(p2_slot) : 1u;

  const size_t N = static_cast<size_t>(ndim);
  const size_t num_u = points.size();

  struct Diag {
    std::vector<double> x;
    double p0 = 0.0;
    double p1 = 0.0;
    double psi_bt = 0.0;
    double psi_cp = 0.0;
    double zh_prod = 1.0;
    bool has_complex_rem = false;
    double omega = 0.0;
    double abs_omega = 0.0;
    bool has_l1 = false;
    double l1 = 0.0;
    double non_hopf_det = 1.0;
    int n_non_hopf_real_pos = 0;
    double hh_prod = 1.0;
    bool has_second_complex = false;
  };

  std::vector<Diag> diag(num_u);
  std::vector<double> prev_v, prev_w;
  std::vector<double> J(N * N), JT(N * N), d2v(N), wr, wi;

  for (size_t k = 0; k < num_u; ++k) {
    Diag &d = diag[k];
    d.x = points[k].u;
    d.p0 = points[k].par1;
    d.p1 = points[k].par2;
    eval_j(d.x.data(), d.p0, d.p1, J.data());
    const bool eig_ok = compute_real_eigenvalues(ndim, J.data(), wr, wi);

    if (is_lp2) {
      std::vector<double> v(N, 0.0);
      double v_norm2 = 0.0;
      if (data.iap.ndim >= 2 * ndim) {
        for (size_t j = 0; j < N; ++j) {
          v[j] = data.u[k][N + j];
          v_norm2 += v[j] * v[j];
        }
      }
      if (v_norm2 > 1e-20) {
        const double inv = 1.0 / std::sqrt(v_norm2);
        for (size_t j = 0; j < N; ++j) v[j] *= inv;
      } else {
        v = null_vector_complete_pivoting(ndim, J.data());
      }
      align_vec(v, prev_v);
      prev_v = v;

      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) JT[i * N + j] = J[j * N + i];
      }
      std::vector<double> w = null_vector_complete_pivoting(ndim, JT.data());
      align_vec(w, prev_w);
      prev_w = w;

      d.psi_bt = dot_vec(w.data(), v.data(), ndim);
      deriv2a(eval_f, ndim, d.x.data(), d.p0, d.p1, v.data(), d2v.data());
      d.psi_cp = 0.5 * dot_vec(w.data(), d2v.data(), ndim);

      if (ndim >= 3 && eig_ok && wr.size() == N) {
        size_t zero_idx = 0;
        double best_mag = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < N; ++i) {
          const double mag = std::hypot(wr[i], wi[i]);
          if (mag < best_mag) {
            best_mag = mag;
            zero_idx = i;
          }
        }
        std::vector<size_t> rem;
        for (size_t i = 0; i < N; ++i) {
          if (i == zero_idx) continue;
          rem.push_back(i);
          if (wi[i] > 1e-5) d.has_complex_rem = true;
        }
        double prod = 1.0;
        for (size_t a = 0; a < rem.size(); ++a) {
          for (size_t b = a + 1u; b < rem.size(); ++b) {
            prod *= (wr[rem[a]] + wr[rem[b]]);
          }
        }
        d.zh_prod = prod;
      }
    } else if (is_hb2) {
      const double rom =
          (data.iap.ndim >= 3 * ndim + 1) ? data.u[k][3u * N] : 0.0;
      d.omega = (std::fabs(rom) > 1e-12) ? (1.0 / rom) : 0.0;
      d.abs_omega = std::fabs(d.omega);
      if (d.abs_omega > 1e-4) {
        d.has_l1 = compute_first_lyapunov(eval_f, ndim, d.x.data(), d.p0, d.p1,
                                          d.abs_omega, J.data(), d.l1);
      }

      if (ndim >= 3 && eig_ok && wr.size() == N) {
        std::vector<bool> used(N, false);
        for (double sgn : {1.0, -1.0}) {
          int best_i = -1;
          double best_d = std::numeric_limits<double>::infinity();
          for (size_t i = 0; i < N; ++i) {
            if (used[i]) continue;
            const double dist = std::hypot(wr[i], wi[i] - sgn * d.abs_omega);
            if (dist < best_d) {
              best_d = dist;
              best_i = static_cast<int>(i);
            }
          }
          if (best_i >= 0) used[static_cast<size_t>(best_i)] = true;
        }
        std::vector<size_t> rem_complex;
        for (size_t i = 0; i < N; ++i) {
          if (used[i]) continue;
          if (std::fabs(wi[i]) < 1e-6) {
            d.non_hopf_det *= wr[i];
            if (wr[i] > 0.0) ++d.n_non_hopf_real_pos;
          } else if (wi[i] > 1e-5) {
            d.has_second_complex = true;
            rem_complex.push_back(i);
          }
        }
        if (!rem_complex.empty()) {
          double hh = 1.0;
          for (size_t idx : rem_complex) hh *= wr[idx];
          d.hh_prod = hh;
        }
      }
    }
  }

  int next_lab = 1;
  for (const auto &sp : special_points) {
    if (sp.lab >= next_lab) next_lab = sp.lab + 1;
  }

  auto is_codim2_ty = [](const std::string &ty) {
    return ty == "CP" || ty == "BT" || ty == "GH" || ty == "ZH" || ty == "HH";
  };

  auto upsert_codim2 = [&](const std::string &ty, const std::vector<double> &x,
                           double p0, double p1, double omega_opt) {
    SpecialPointData *best_sp = nullptr;
    double best_dist = std::numeric_limits<double>::infinity();
    for (auto &sp : special_points) {
      if (sp.ty == "EP" || sp.ty == "MX" || sp.ty == "UZ" || sp.ty == "RG" ||
          is_codim2_ty(sp.ty)) {
        continue;
      }
      const double dist = std::hypot(sp.par1 - p0, sp.par2 - p1);
      if (dist < best_dist) {
        best_dist = dist;
        best_sp = &sp;
      }
    }
    const double tol = 0.05 * std::max(1.0, std::hypot(p0, p1));
    if (best_sp != nullptr && best_dist < tol) {
      best_sp->ty = ty;
      return;
    }
    SpecialPointData sp;
    if (is_lp2) {
      sp.itp = (ty == "CP") ? 22 : 23;
    } else {
      sp.itp = (ty == "GH") ? 32 : (ty == "BT" ? 31 : 33);
    }
    sp.ty = ty;
    sp.lab = next_lab++;
    sp.par1 = p0;
    sp.par2 = p1;
    sp.par = restart_sp.par;
    if (sp.par.size() < static_cast<size_t>(NPARX)) {
      sp.par.resize(static_cast<size_t>(NPARX), 0.0);
    }
    sp.par[slot1] = p0;
    sp.par[slot2] = p1;
    if (omega_opt > 1e-6) {
      sp.period = kTwoPi / omega_opt;
      sp.par[10] = sp.period;
    } else {
      sp.period = sp.par[10];
    }
    sp.u = x;
    sp.u1_based.resize(N + 1u, 0.0);
    for (size_t j = 0; j < N; ++j) sp.u1_based[j + 1u] = x[j];
    sp.nar = static_cast<int>(N + 1u);
    special_points.push_back(std::move(sp));
  };

  auto interp_pt = [&](size_t k0, size_t k1, double alpha,
                       std::vector<double> &x_out, double &p0_out,
                       double &p1_out) {
    const double t = std::min(1.0, std::max(0.0, alpha));
    x_out.resize(N);
    for (size_t j = 0; j < N; ++j) {
      x_out[j] = (1.0 - t) * diag[k0].x[j] + t * diag[k1].x[j];
    }
    p0_out = (1.0 - t) * diag[k0].p0 + t * diag[k1].p0;
    p1_out = (1.0 - t) * diag[k0].p1 + t * diag[k1].p1;
  };

  std::vector<double> ix;
  double ip0 = 0.0, ip1 = 0.0;

  if (is_lp2) {
    for (size_t k = 1; k < num_u; ++k) {
      const Diag &a = diag[k - 1u];
      const Diag &b = diag[k];
      const bool cp_cross =
          (a.psi_cp * b.psi_cp < 0.0) ||
          (std::fabs(b.psi_cp) < 1e-9 && std::fabs(a.psi_cp) > 1e-9);
      const bool bt_cross =
          (a.psi_bt * b.psi_bt < 0.0) ||
          (std::fabs(b.psi_bt) < 1e-9 && std::fabs(a.psi_bt) > 1e-9);
      if (cp_cross) {
        const double denom = b.psi_cp - a.psi_cp;
        const double alpha =
            (std::fabs(denom) > 1e-15) ? (-a.psi_cp / denom) : 0.5;
        interp_pt(k - 1u, k, alpha, ix, ip0, ip1);
        upsert_codim2("CP", ix, ip0, ip1, 0.0);
      } else if (bt_cross) {
        const double denom = b.psi_bt - a.psi_bt;
        const double alpha =
            (std::fabs(denom) > 1e-15) ? (-a.psi_bt / denom) : 0.5;
        interp_pt(k - 1u, k, alpha, ix, ip0, ip1);
        upsert_codim2("BT", ix, ip0, ip1, 0.0);
      }
      if (ndim >= 3 && a.has_complex_rem && b.has_complex_rem &&
          a.zh_prod * b.zh_prod < 0.0) {
        const double denom = b.zh_prod - a.zh_prod;
        const double alpha =
            (std::fabs(denom) > 1e-15) ? (-a.zh_prod / denom) : 0.5;
        interp_pt(k - 1u, k, alpha, ix, ip0, ip1);
        upsert_codim2("ZH", ix, ip0, ip1, 0.0);
      }
    }
    for (auto &sp : special_points) {
      if (is_codim2_ty(sp.ty)) continue;
      if (sp.itp == 22) {
        sp.ty = "CP";
      } else if (sp.itp == 21 || sp.itp == 23) {
        if (sp.u.size() == N) {
          eval_j(sp.u.data(), sp.par1, sp.par2, J.data());
          if (compute_real_eigenvalues(ndim, J.data(), wr, wi)) {
            int near_zero = 0;
            bool imag_pair = false;
            for (size_t i = 0; i < wr.size(); ++i) {
              if (std::hypot(wr[i], wi[i]) < 1e-2) ++near_zero;
              if (ndim >= 3 && std::fabs(wr[i]) < 1e-2 && std::fabs(wi[i]) > 1e-2) {
                imag_pair = true;
              }
            }
            if (near_zero >= 2) {
              sp.ty = "BT";
            } else if (imag_pair) {
              sp.ty = "ZH";
            }
          }
        }
      }
    }
  } else if (is_hb2) {
    for (size_t k = 1; k < num_u; ++k) {
      const Diag &a = diag[k - 1u];
      const Diag &b = diag[k];
      if (a.omega * b.omega < 0.0) {
        const double denom = b.omega - a.omega;
        const double alpha =
            (std::fabs(denom) > 1e-15) ? (-a.omega / denom) : 0.5;
        interp_pt(k - 1u, k, alpha, ix, ip0, ip1);
        upsert_codim2("BT", ix, ip0, ip1, 0.0);
      }
      if (a.has_l1 && b.has_l1 && a.l1 * b.l1 < 0.0) {
        const double denom = b.l1 - a.l1;
        const double alpha = (std::fabs(denom) > 1e-15) ? (-a.l1 / denom) : 0.5;
        interp_pt(k - 1u, k, alpha, ix, ip0, ip1);
        const double t_alpha = std::min(1.0, std::max(0.0, alpha));
        const double om =
            (1.0 - t_alpha) * a.abs_omega + t_alpha * b.abs_omega;
        upsert_codim2("GH", ix, ip0, ip1, om);
      }
      if (ndim >= 3 && a.n_non_hopf_real_pos != b.n_non_hopf_real_pos &&
          a.abs_omega > 1e-4 && b.abs_omega > 1e-4) {
        const double denom = b.non_hopf_det - a.non_hopf_det;
        const double alpha =
            (std::fabs(denom) > 1e-15) ? (-a.non_hopf_det / denom) : 0.5;
        interp_pt(k - 1u, k, alpha, ix, ip0, ip1);
        const double t_alpha = std::min(1.0, std::max(0.0, alpha));
        const double om =
            (1.0 - t_alpha) * a.abs_omega + t_alpha * b.abs_omega;
        upsert_codim2("ZH", ix, ip0, ip1, om);
      }
      if (ndim >= 4 && a.has_second_complex && b.has_second_complex &&
          a.hh_prod * b.hh_prod < 0.0) {
        const double denom = b.hh_prod - a.hh_prod;
        const double alpha =
            (std::fabs(denom) > 1e-15) ? (-a.hh_prod / denom) : 0.5;
        interp_pt(k - 1u, k, alpha, ix, ip0, ip1);
        const double t_alpha = std::min(1.0, std::max(0.0, alpha));
        const double om =
            (1.0 - t_alpha) * a.abs_omega + t_alpha * b.abs_omega;
        upsert_codim2("HH", ix, ip0, ip1, om);
      }
    }
    // Check if HB2 terminated near BT (omega -> 0) without crossing 0
    bool has_bt = false;
    for (const auto &sp : special_points) {
      if (sp.ty == "BT") {
        has_bt = true;
        break;
      }
    }
    if (!has_bt) {
      double peak_omega = 0.0;
      for (const auto &d : diag) peak_omega = std::max(peak_omega, d.abs_omega);
      const Diag *cand = nullptr;
      if (diag.back().abs_omega < 0.15 &&
          diag.back().abs_omega < 0.15 * peak_omega) {
        cand = &diag.back();
      } else if (diag.front().abs_omega < 0.15 &&
                 diag.front().abs_omega < 0.15 * peak_omega) {
        cand = &diag.front();
      }
      if (cand != nullptr) {
        eval_j(cand->x.data(), cand->p0, cand->p1, J.data());
        if (compute_real_eigenvalues(ndim, J.data(), wr, wi)) {
          int small_count = 0;
          for (size_t i = 0; i < wr.size(); ++i) {
            if (std::hypot(wr[i], wi[i]) < 0.2) ++small_count;
          }
          if (small_count >= 2) {
            upsert_codim2("BT", cand->x, cand->p0, cand->p1, 0.0);
          }
        }
      }
    }
    for (auto &sp : special_points) {
      if (is_codim2_ty(sp.ty)) continue;
      if (sp.itp == 31 || sp.itp == 33) {
        if (sp.u.size() == N) {
          eval_j(sp.u.data(), sp.par1, sp.par2, J.data());
          if (compute_real_eigenvalues(ndim, J.data(), wr, wi)) {
            int near_zero = 0;
            bool imag_pair = false;
            for (size_t i = 0; i < wr.size(); ++i) {
              if (std::hypot(wr[i], wi[i]) < 1e-2) ++near_zero;
              if (ndim >= 3 && std::fabs(wr[i]) < 1e-2 && std::fabs(wi[i]) > 1e-2) {
                imag_pair = true;
              }
            }
            if (near_zero >= 2) {
              sp.ty = "BT";
            } else if (imag_pair) {
              sp.ty = "ZH";
            }
          }
        }
      }
    }
  }
}

struct AutoDataGuard {
  AutoData &data;
  int pre_sp_len = 0;
  bool trapped = false;

  explicit AutoDataGuard(AutoData &d) : data(d) {
    auto2000_alloc_track_begin();
  }
  ~AutoDataGuard() {
    auto2000_clear_callbacks();
    // Safety clamp in case AUTO() aborted before reallocating Data.sp.
    if (trapped && data.par == nullptr && data.sp_len > pre_sp_len) {
      data.sp_len = pre_sp_len;
    }
    CleanupParams(&data);
    CleanupSolution(&data);
    CleanupSpecialPoints(&data);
    auto2000_reset_globals();
    auto2000_alloc_track_end();
  }
};

#if defined(__GNUC__) || defined(__clang__)
#  define TVB_AUTO2000_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#  define TVB_AUTO2000_NOINLINE __declspec(noinline)
#else
#  define TVB_AUTO2000_NOINLINE
#endif

// Pure-POD trap wrapper: ensures zero non-trivial C++ objects are live on the
// setjmp frame or any frame unwound across by longjmp() in auto2000_trap_abort().
TVB_AUTO2000_NOINLINE inline bool invoke_auto2000_trapped(
    AutoData *data, int &out_trap_code) {
  jmp_buf env;
  auto2000_trap_push(&env);
  if (setjmp(env) == 0) {
    AUTO(data);
    auto2000_trap_leave();
    return true;
  }
  out_trap_code = auto2000_last_error_code();
  auto2000_trap_leave();
  return false;
}

#undef TVB_AUTO2000_NOINLINE

inline void seed_restart_sp_into_data(AutoData &data, int orig_ndim,
                                      const SpecialPointData &sp,
                                      const std::vector<int> &active_icp) {
  integer ipar0[NPARX];
  for (int i = 0; i < NPARX; ++i) ipar0[i] = i;

  std::array<doublereal, NPARX> par_buf{};
  const size_t npar_copy =
      std::min<size_t>(sp.par.size(), static_cast<size_t>(NPARX));
  for (size_t i = 0; i < npar_copy; ++i) par_buf[i] = sp.par[i];

  const int lab = (sp.lab > 0) ? sp.lab : 1;

  if (sp.has_mesh) {
    const int sp_ntst = sp.ntst;
    const int sp_ncol = sp.ncol;
    if (sp_ntst <= 0) {
      throw std::invalid_argument("restart_sp: ntst must be > 0 for mesh restart");
    }
    if (sp_ncol < 2 || sp_ncol > 7) {
      throw std::invalid_argument(
          "restart_sp: ncol must be in [2, 7] for mesh restart");
    }
    if (sp_ntst > (std::numeric_limits<int>::max() - 1) / sp_ncol) {
      throw std::invalid_argument("restart_sp: ntst * ncol + 1 overflows int");
    }
    const int ntpl = sp_ntst * sp_ncol + 1;
    if (sp.ntpl > 0 && sp.ntpl != ntpl) {
      throw std::invalid_argument(
          "restart_sp: ntpl (" + std::to_string(sp.ntpl) +
          ") != ntst * ncol + 1 (" + std::to_string(ntpl) + ")");
    }
    const int nar =
        (sp.nar > 0)
            ? sp.nar
            : ((sp.u1_based.size() > 1u)
                   ? static_cast<int>(sp.u1_based.size())
                   : (orig_ndim + 1));
    if (nar < 2) {
      throw std::invalid_argument("restart_sp: nar must be >= 2");
    }
    const int sp_ndim = nar - 1;

    std::vector<doublereal> u1_buf(static_cast<size_t>(nar), 0.0);
    if (!sp.u1_based.empty()) {
      const size_t nc = std::min(u1_buf.size(), sp.u1_based.size());
      for (size_t i = 0; i < nc; ++i) u1_buf[i] = sp.u1_based[i];
    } else if (!sp.u.empty()) {
      const size_t nc = std::min(static_cast<size_t>(sp_ndim), sp.u.size());
      for (size_t i = 0; i < nc; ++i) u1_buf[i + 1u] = sp.u[i];
    }

    std::vector<integer> sp_icp;
    if (!sp.icp.empty()) {
      sp_icp.assign(sp.icp.begin(), sp.icp.end());
    } else {
      sp_icp.assign(active_icp.begin(), active_icp.end());
    }
    const int eff_nfpr =
        (sp.nfpr > 0) ? sp.nfpr : std::max<int>(1, static_cast<int>(sp_icp.size()));
    if (eff_nfpr < 1 || eff_nfpr > NPARX) {
      throw std::invalid_argument(
          "restart_sp: nfpr must be in [1, " + std::to_string(NPARX) + "]");
    }
    if (static_cast<int>(sp_icp.size()) < eff_nfpr) {
      sp_icp.resize(static_cast<size_t>(eff_nfpr), 0);
    }
    for (int m = 0; m < eff_nfpr; ++m) {
      const integer k = sp_icp[static_cast<size_t>(m)];
      if (k < 0 || k >= NPARX) {
        throw std::invalid_argument(
            "restart_sp: icp[" + std::to_string(m) + "] = " +
            std::to_string(k) + " out of range [0, " + std::to_string(NPARX) +
            ")");
      }
    }

    std::vector<doublereal> rldot_buf(static_cast<size_t>(eff_nfpr), 0.0);
    for (size_t i = 0; i < std::min(rldot_buf.size(), sp.rldot.size()); ++i) {
      rldot_buf[i] = sp.rldot[i];
    }

    // Pack ups_flat strictly as (sp_ntst * sp_ncol + 1) * nar (col 0 = t, cols 1..sp_ndim = u)
    const size_t ntpl_sz = static_cast<size_t>(ntpl);
    const size_t nar_sz = static_cast<size_t>(nar);
    const size_t sp_ndim_sz = static_cast<size_t>(sp_ndim);
    const size_t expected_ups_with_t = ntpl_sz * nar_sz;
    const size_t expected_ups_no_t = ntpl_sz * sp_ndim_sz;
    if (sp.ups.size() != expected_ups_with_t &&
        sp.ups.size() != expected_ups_no_t) {
      throw std::invalid_argument(
          "restart_sp: ups length (" + std::to_string(sp.ups.size()) +
          ") must be ntpl*sp_ndim (" + std::to_string(expected_ups_no_t) +
          ") or ntpl*nar (" + std::to_string(expected_ups_with_t) + ")");
    }
    std::vector<doublereal> ups_flat(expected_ups_with_t, 0.0);
    if (sp.ups.size() == expected_ups_with_t) {
      std::memcpy(ups_flat.data(), sp.ups.data(),
                  ups_flat.size() * sizeof(doublereal));
    } else {
      if (!sp.t.empty() && sp.t.size() != ntpl_sz) {
        throw std::invalid_argument(
            "restart_sp: t length (" + std::to_string(sp.t.size()) +
            ") != ntpl (" + std::to_string(ntpl_sz) + ")");
      }
      for (size_t r = 0; r < ntpl_sz; ++r) {
        ups_flat[r * nar_sz] =
            !sp.t.empty()
                ? sp.t[r]
                : (static_cast<double>(r) /
                   static_cast<double>(std::max<size_t>(1u, ntpl_sz - 1u)));
        for (size_t c = 0; c < sp_ndim_sz; ++c) {
          ups_flat[r * nar_sz + 1u + c] = sp.ups[r * sp_ndim_sz + c];
        }
      }
    }

    // Pack udotps_flat strictly as (sp_ntst * sp_ncol + 1) * sp_ndim
    std::vector<doublereal> udotps_flat(expected_ups_no_t, 0.0);
    if (!sp.udotps.empty()) {
      if (sp.udotps.size() != expected_ups_no_t) {
        throw std::invalid_argument(
            "restart_sp: udotps length (" + std::to_string(sp.udotps.size()) +
            ") != ntpl*sp_ndim (" + std::to_string(expected_ups_no_t) + ")");
      }
      std::memcpy(udotps_flat.data(), sp.udotps.data(),
                  udotps_flat.size() * sizeof(doublereal));
    }

    const integer saved_ndim = data.iap.ndim;
    const integer saved_ntst = data.iap.ntst;
    const integer saved_ncol = data.iap.ncol;
    const integer saved_nicp = data.iap.nicp;
    const int saved_npar = data.npar;

    data.iap.ndim = sp_ndim;
    data.iap.ntst = sp_ntst;
    data.iap.ncol = sp_ncol;
    data.iap.nicp = eff_nfpr;

    CreateSpecialPoint(&data, sp.itp, lab, u1_buf.data(), NPARX, ipar0,
                       par_buf.data(), sp_icp.data(), ups_flat.data(),
                       udotps_flat.data(), rldot_buf.data());

    data.iap.ndim = saved_ndim;
    data.iap.ntst = saved_ntst;
    data.iap.ncol = saved_ncol;
    data.iap.nicp = saved_nicp;
    data.npar = saved_npar;
  } else {
    if (sp.nar > 0 && sp.nar < 2) {
      throw std::invalid_argument("restart_sp: nar must be >= 2");
    }
    for (size_t m = 0; m < sp.icp.size(); ++m) {
      if (sp.icp[m] < 0 || sp.icp[m] >= NPARX) {
        throw std::invalid_argument(
            "restart_sp: icp[" + std::to_string(m) + "] = " +
            std::to_string(sp.icp[m]) + " out of range [0, " +
            std::to_string(NPARX) + ")");
      }
    }
    const int nar =
        (sp.u1_based.size() > 1u) ? static_cast<int>(sp.u1_based.size())
                                  : (orig_ndim + 1);
    if (nar < 2) {
      throw std::invalid_argument("restart_sp: nar must be >= 2");
    }
    const int sp_ndim = nar - 1;
    std::vector<doublereal> u1_buf(static_cast<size_t>(nar), 0.0);
    if (!sp.u1_based.empty()) {
      const size_t nc = std::min(u1_buf.size(), sp.u1_based.size());
      for (size_t i = 0; i < nc; ++i) u1_buf[i] = sp.u1_based[i];
    } else if (!sp.u.empty()) {
      const size_t nc = std::min(static_cast<size_t>(sp_ndim), sp.u.size());
      for (size_t i = 0; i < nc; ++i) u1_buf[i + 1u] = sp.u[i];
    }

    const integer saved_ndim = data.iap.ndim;
    const int saved_npar = data.npar;
    data.iap.ndim = sp_ndim;
    CreateSpecialPoint(&data, sp.itp, lab, u1_buf.data(), NPARX, ipar0,
                       par_buf.data(), data.icp, nullptr, nullptr, nullptr);
    data.iap.ndim = saved_ndim;
    data.npar = saved_npar;
  }
}

struct AutoCallbackBridge {
  Auto2000FuncCb func_cb = nullptr;
  void *user_ctx = nullptr;
  std::exception_ptr captured_exc;
};

// Core single-stage AUTO2000 runner using thread-local AUTO2000 state.
inline ContinuationResult run_auto2000_single_stage(
    int orig_ndim, int npar_model, const ContinuationConfig &cfg,
    const Auto2000Callbacks &cbs, std::exception_ptr &captured_exc,
    const EvalFFn &codim2_eval_f, const EvalJFn &codim2_eval_j) {
  ContinuationResult res;
  res.ips = cfg.ips;
  res.isw = cfg.isw;

  // Upfront validation of ContinuationConfig bounds before touching AUTO2000 state
  if (orig_ndim <= 0) {
    throw std::invalid_argument("AUTO2000 config: ndim must be > 0");
  }
  if (cfg.nmx <= 0) {
    throw std::invalid_argument("AUTO2000 config: nmx must be > 0");
  }
  if (cfg.npr < 0) {
    throw std::invalid_argument("AUTO2000 config: npr must be >= 0");
  }
  if (cfg.ntst <= 0) {
    throw std::invalid_argument("AUTO2000 config: ntst must be > 0");
  }
  if (cfg.ncol < 2 || cfg.ncol > 7) {
    throw std::invalid_argument("AUTO2000 config: ncol must be in [2, 7]");
  }
  if (cfg.itmx <= 0) {
    throw std::invalid_argument("AUTO2000 config: itmx must be > 0");
  }
  if (cfg.itnw <= 0) {
    throw std::invalid_argument("AUTO2000 config: itnw must be > 0");
  }
  if (cfg.iuz.size() != cfg.vuz.size()) {
    throw std::invalid_argument(
        "AUTO2000 config: iuz and vuz must have the same length");
  }
  for (size_t i = 0; i < cfg.iuz.size(); ++i) {
    if (cfg.iuz[i] <= -NPARX || cfg.iuz[i] >= NPARX) {
      throw std::invalid_argument(
          "AUTO2000 config: |iuz[" + std::to_string(i) + "]| must be < " +
          std::to_string(NPARX));
    }
  }

  // Determine effective ISW (fixed-period 2D LC continuation from non-5/6/7/8
  // restart point requires ips=2, isw=1, icp=[0, 1]).
  int effective_isw = cfg.isw;
  if (cfg.ips == 2 && std::abs(cfg.isw) == 2 && cfg.has_restart_sp) {
    const int ritp = cfg.restart_sp.itp;
    const int rpref = std::abs(ritp) / 10;
    const bool is_lc_bif =
        (ritp == 5 || ritp == 6 || ritp == 7 || ritp == 8 || rpref == 5 ||
         rpref == 6 || rpref == 7 || rpref == 8);
    if (!is_lc_bif) {
      effective_isw = 1;
    }
  }
  res.isw = effective_isw;

  // Determine active ICP vector
  std::vector<int> active_icp = cfg.icp;
  if (active_icp.empty()) {
    if (cfg.ips == 2) {
      if (std::abs(effective_isw) == 2) {
        active_icp = {0, 1, 10};
      } else if (std::abs(cfg.isw) == 2 || cfg.active_param_indices.size() >= 2u) {
        active_icp = {0, 1};
      } else {
        active_icp = {0, 10};
      }
    } else {
      if (std::abs(effective_isw) == 2) {
        active_icp = {0, 1};
      } else {
        active_icp = {0};
      }
    }
  }
  if (active_icp.empty() || active_icp.size() > static_cast<size_t>(NPARX)) {
    throw std::invalid_argument(
        "AUTO2000 config: icp length must be in [1, " + std::to_string(NPARX) +
        "]");
  }
  for (size_t i = 0; i < active_icp.size(); ++i) {
    if (active_icp[i] < 0 || active_icp[i] >= NPARX) {
      throw std::invalid_argument(
          "AUTO2000 config: icp[" + std::to_string(i) + "] = " +
          std::to_string(active_icp[i]) + " out of range [0, " +
          std::to_string(NPARX) + ")");
    }
  }
  const bool is_lc = (cfg.ips != 1 && cfg.ips != 0);
  const bool is_2d =
      (std::abs(cfg.isw) == 2) ||
      (is_lc && active_icp.size() >= 2u && active_icp[1] != 10);
  res.is_2d = is_2d;

  auto2000_reset_globals();
  auto2000_clear_error();

  AutoData data;
  BlankData(&data);
  AutoDataGuard guard(data);
  DefaultData(&data);

  // Free default icp allocated by DefaultData before setting ours
  if (data.icp != nullptr) {
    FREE(data.icp);
    data.icp = nullptr;
  }

  data.iap.ndim = orig_ndim;
  data.iap.ips = cfg.ips;
  data.iap.ilp = cfg.ilp;
  data.iap.isw = effective_isw;
  data.iap.isp = cfg.isp;
  data.iap.nmx = cfg.nmx;
  data.iap.npr = cfg.npr;
  data.iap.ntst = cfg.ntst;
  data.iap.ncol = cfg.ncol;
  data.iap.iad = cfg.iad;
  data.iap.iads = cfg.iads;
  data.iap.itmx = cfg.itmx;
  data.iap.itnw = cfg.itnw;
  data.iap.nwtn = cfg.nwtn;
  data.iap.jac = cfg.use_analytic_jac ? 1 : 0;
  data.iap.nicp = static_cast<integer>(active_icp.size());
  data.iap.nuzr = static_cast<integer>(
      std::min(cfg.iuz.size(), cfg.vuz.size()));
  data.npar = std::max(11, npar_model);
  data.verbosity = 0;

  data.rap.ds = cfg.ds;
  data.rap.dsmin = cfg.dsmin;
  data.rap.dsmax = cfg.dsmax;
  data.rap.rl0 = cfg.rl0;
  data.rap.rl1 = cfg.rl1;
  data.rap.a0 = cfg.a0;
  data.rap.a1 = cfg.a1;
  data.rap.epsl = cfg.epsl;
  data.rap.epsu = cfg.epsu;
  data.rap.epss = cfg.epss;

  const size_t nicp_alloc = std::max<size_t>(1u, active_icp.size());
  data.icp = static_cast<integer *>(MALLOC(nicp_alloc * sizeof(integer)));
  for (size_t i = 0; i < active_icp.size(); ++i) {
    data.icp[i] = static_cast<integer>(active_icp[i]);
  }

  if (data.iap.nuzr > 0) {
    const size_t nuz = static_cast<size_t>(data.iap.nuzr);
    data.iuz = static_cast<integer *>(MALLOC(nuz * sizeof(integer)));
    data.vuz = static_cast<doublereal *>(MALLOC(nuz * sizeof(doublereal)));
    for (size_t i = 0; i < nuz; ++i) {
      data.iuz[i] = static_cast<integer>(cfg.iuz[i]);
      data.vuz[i] = static_cast<doublereal>(cfg.vuz[i]);
    }
  }

  // Seed starting / restart special point into data.sp
  int pre_num_sp = 0;
  if (cfg.has_restart_sp) {
    seed_restart_sp_into_data(data, orig_ndim, cfg.restart_sp, active_icp);
    pre_num_sp = data.num_sp;
    const int sp_lab = (cfg.restart_sp.lab > 0) ? cfg.restart_sp.lab : 1;
    data.iap.irs = (cfg.irs > 0) ? cfg.irs : sp_lab;
  } else if (cfg.irs == 0) {
    // Standard start from (u0, par0)
    std::vector<doublereal> u1(static_cast<size_t>(orig_ndim) + 1u, 0.0);
    for (size_t i = 0;
         i < std::min<size_t>(cfg.u0.size(), static_cast<size_t>(orig_ndim));
         ++i) {
      u1[i + 1u] = cfg.u0[i];
    }
    std::array<doublereal, NPARX> par0{};
    for (size_t i = 0;
         i < std::min<size_t>(cfg.par0.size(), static_cast<size_t>(NPARX));
         ++i) {
      par0[i] = cfg.par0[i];
    }
    integer ipar0[NPARX];
    for (int i = 0; i < NPARX; ++i) ipar0[i] = i;
    const int saved_npar = data.npar;
    CreateSpecialPoint(&data, 9, 1, u1.data(), NPARX, ipar0, par0.data(),
                       data.icp, nullptr, nullptr, nullptr);
    data.npar = saved_npar;
    data.iap.irs = 1;
    pre_num_sp = data.num_sp;
  } else {
    // Explicit irs > 0 with no restart_sp: AUTO() will cleanly trap
    // AUTO2000_ERR_RESTART_NOT_FOUND.
    data.iap.irs = cfg.irs;
    pre_num_sp = 0;
  }
  guard.pre_sp_len = data.sp_len;

  auto2000_set_callbacks(&cbs);

  int trap_code = AUTO2000_OK;
  if (!invoke_auto2000_trapped(&data, trap_code)) {
    guard.trapped = true;
    if (captured_exc) {
      res.captured_exc = captured_exc;
      try {
        std::rethrow_exception(captured_exc);
      } catch (const std::exception &e) {
        res.error = e.what();
      } catch (...) {
        res.error = "Unhandled exception inside AUTO2000 callback";
      }
    } else {
      const char *msg = auto2000_last_error();
      res.error = (msg != nullptr && msg[0] != '\0')
                      ? std::string(msg)
                      : ("AUTO2000 aborted with error code " +
                         std::to_string(trap_code));
    }
    return res;
  }

  // Extract branch points
  const int num_u = data.num_u;
  res.points.reserve(static_cast<size_t>(std::max(0, num_u)));
  const double base_par2 =
      cfg.has_restart_sp
          ? ((cfg.restart_sp.par.size() > 1u) ? cfg.restart_sp.par[1] : 0.0)
          : ((cfg.par0.size() > 1u) ? cfg.par0[1] : 0.0);
  const double base_period =
      cfg.has_restart_sp
          ? ((cfg.restart_sp.par.size() > 10u) ? cfg.restart_sp.par[10] : 0.0)
          : ((cfg.par0.size() > 10u) ? cfg.par0[10] : 0.0);

  for (int k = 0; k < num_u; ++k) {
    BranchPoint pt;
    pt.par1 = (data.par != nullptr && data.iap.nicp >= 1) ? data.par[k][0] : 0.0;
    pt.par2 = base_par2;
    pt.period = base_period;
    if (data.par != nullptr && data.iap.nicp >= 2) {
      if (active_icp.size() >= 2u && active_icp[1] == 10) {
        pt.period = data.par[k][1];
      } else {
        pt.par2 = data.par[k][1];
      }
    }
    if (data.par != nullptr && data.iap.nicp >= 3 && active_icp.size() >= 3u &&
        active_icp[2] == 10) {
      pt.period = data.par[k][2];
    }

    pt.u.resize(static_cast<size_t>(orig_ndim), 0.0);
    if (is_lc) {
      pt.u_min.resize(static_cast<size_t>(orig_ndim), 0.0);
      if (data.usm != nullptr && data.usm[0] != nullptr) {
        for (int j = 0; j < orig_ndim; ++j) {
          pt.u[static_cast<size_t>(j)] = data.usm[0][k][j];
        }
      }
      if (data.usm != nullptr && data.usm[1] != nullptr) {
        for (int j = 0; j < orig_ndim; ++j) {
          pt.u_min[static_cast<size_t>(j)] = data.usm[1][k][j];
        }
      }
    } else if (data.u != nullptr) {
      for (int j = 0; j < orig_ndim; ++j) {
        pt.u[static_cast<size_t>(j)] = data.u[k][j];
      }
      // On HB2 curves, compute period from rom = u[3*orig_ndim]
      if (std::abs(effective_isw) == 2 && cfg.has_restart_sp &&
          (cfg.restart_sp.itp == 3 || std::abs(cfg.restart_sp.itp) / 10 == 3) &&
          data.iap.ndim >= 3 * orig_ndim + 1) {
        const double rom = data.u[k][3 * orig_ndim];
        if (std::isfinite(rom) && std::fabs(rom) > 1e-12) {
          pt.period = kTwoPi * std::fabs(rom);
        }
      }
    }

    if (data.ev != nullptr) {
      for (int j = 0; j < orig_ndim; ++j) {
        const double r = data.ev[k][j].r;
        const double im = data.ev[k][j].i;
        if (std::isfinite(r) && std::isfinite(im)) {
          pt.eig_real.push_back(r);
          pt.eig_imag.push_back(im);
        }
      }
    }
    classify_branch_point_stability(cfg.ips, effective_isw, pt);
    res.points.push_back(std::move(pt));
  }

  // Extract special points produced by THIS continuation run (skip pre-seeded sp[0])
  for (int i = pre_num_sp; i < data.num_sp; ++i) {
    const AutoSPData &raw = data.sp[i];
    SpecialPointData sp;
    sp.lab = raw.lab;
    sp.itp = raw.itp;
    sp.ty = decode_auto_itp(raw.itp);
    sp.nar = raw.nar;
    sp.ntst = raw.ntst;
    sp.ncol = raw.ncol;
    sp.ntpl = raw.ntpl;
    sp.nfpr = raw.nfpr;

    const int nparx = (raw.nparx > 0 && raw.nparx <= NPARX) ? raw.nparx : NPARX;
    sp.par.assign(static_cast<size_t>(NPARX), 0.0);
    for (int p = 0; p < nparx; ++p) sp.par[static_cast<size_t>(p)] = raw.par[p];

    const int p1_slot = (!active_icp.empty() && active_icp[0] >= 0 &&
                         active_icp[0] < NPARX)
                            ? active_icp[0]
                            : 0;
    const int p2_slot = (active_icp.size() >= 2u && active_icp[1] != 10 &&
                         active_icp[1] >= 0 && active_icp[1] < NPARX)
                            ? active_icp[1]
                            : 1;
    sp.par1 = sp.par[static_cast<size_t>(p1_slot)];
    sp.par2 = sp.par[static_cast<size_t>(p2_slot)];
    sp.period = sp.par[10];

    if (raw.u != nullptr && raw.nar > 0) {
      sp.u1_based.assign(raw.u, raw.u + raw.nar);
      const int nu_copy = std::min(orig_ndim, std::max(0, raw.nar - 1));
      sp.u.resize(static_cast<size_t>(nu_copy));
      for (int j = 0; j < nu_copy; ++j) {
        sp.u[static_cast<size_t>(j)] = raw.u[j + 1];
      }
    }

    if (raw.ups != nullptr && raw.ntpl > 0 && raw.nar > 1) {
      sp.has_mesh = true;
      const int sp_ndim = raw.nar - 1;
      if (raw.icp != nullptr && raw.nfpr > 0) {
        sp.icp.assign(raw.icp, raw.icp + raw.nfpr);
      }
      if (raw.rldot != nullptr && raw.nfpr > 0) {
        sp.rldot.assign(raw.rldot, raw.rldot + raw.nfpr);
      }
      sp.t.resize(static_cast<size_t>(raw.ntpl));
      sp.ups.resize(static_cast<size_t>(raw.ntpl) * static_cast<size_t>(sp_ndim));
      for (int r = 0; r < raw.ntpl; ++r) {
        sp.t[static_cast<size_t>(r)] = raw.ups[r][0];
        for (int c = 0; c < sp_ndim; ++c) {
          sp.ups[static_cast<size_t>(r) * static_cast<size_t>(sp_ndim) +
                 static_cast<size_t>(c)] = raw.ups[r][c + 1];
        }
      }
      if (raw.udotps != nullptr) {
        sp.udotps.resize(static_cast<size_t>(raw.ntpl) *
                         static_cast<size_t>(sp_ndim));
        for (int r = 0; r < raw.ntpl; ++r) {
          for (int c = 0; c < sp_ndim; ++c) {
            sp.udotps[static_cast<size_t>(r) * static_cast<size_t>(sp_ndim) +
                      static_cast<size_t>(c)] = raw.udotps[r][c];
          }
        }
      }
    }

    res.special_points.push_back(std::move(sp));
  }

  // Codim-2 detection on 2D LP / HB curves
  if (cfg.detect_codim2 && (cfg.ips == 1 || cfg.ips == 0) &&
      std::abs(effective_isw) == 2 && cfg.has_restart_sp && codim2_eval_f &&
      codim2_eval_j) {
    const int p1_slot = (!active_icp.empty() && active_icp[0] >= 0 &&
                         active_icp[0] < NPARX)
                            ? active_icp[0]
                            : 0;
    const int p2_slot = (active_icp.size() >= 2u && active_icp[1] != 10 &&
                         active_icp[1] >= 0 && active_icp[1] < NPARX)
                            ? active_icp[1]
                            : 1;
    detect_codim2_special_points(data, orig_ndim, p1_slot, p2_slot,
                                 cfg.restart_sp, codim2_eval_f, codim2_eval_j,
                                 res.points, res.special_points);
  }

  return res;
}

// Two-stage wrapper handling automatic 2D LC bifurcation startup (LPC/BPC/PD/TR)
inline ContinuationResult run_auto2000_impl(
    int orig_ndim, int npar_model, const ContinuationConfig &cfg,
    const Auto2000Callbacks &cbs, std::exception_ptr &captured_exc,
    const EvalFFn &codim2_eval_f, const EvalJFn &codim2_eval_j) {
  if (cfg.ips == 2 && std::abs(cfg.isw) == 2 && cfg.has_restart_sp) {
    const int ritp = cfg.restart_sp.itp;
    if (ritp == 5 || ritp == 6 || ritp == 7 || ritp == 8) {
      // Stage 1: generate extended starting data for LPC/BPC/PD/TR
      ContinuationConfig s1 = cfg;
      s1.ilp = 0;
      s1.isw = 2;
      s1.isp = 0;
      s1.nmx = 10;
      s1.npr = 10;
      s1.ds = (std::fabs(cfg.ds) > 0.0) ? std::fabs(cfg.ds) : 0.05;
      s1.rl0 = -1e30;
      s1.rl1 = 1e30;
      s1.iuz.clear();
      s1.vuz.clear();
      s1.detect_codim2 = false;

      ContinuationResult stage1 = run_auto2000_single_stage(
          orig_ndim, npar_model, s1, cbs, captured_exc, nullptr, nullptr);
      if (!stage1.error.empty()) return stage1;

      const int target_itp = ritp * 10 + 9;
      const SpecialPointData *prep_sp = nullptr;
      for (const auto &sp : stage1.special_points) {
        if (sp.itp == target_itp) {
          prep_sp = &sp;
          break;
        }
      }
      if (prep_sp == nullptr && !stage1.special_points.empty()) {
        prep_sp = &stage1.special_points.back();
      }
      if (prep_sp == nullptr) {
        ContinuationResult err_res;
        err_res.ips = cfg.ips;
        err_res.isw = cfg.isw;
        err_res.is_2d = true;
        err_res.error =
            "Failed to generate 2D LC starting data for itp=" +
            std::to_string(ritp);
        return err_res;
      }

      // Stage 2: continue from generated extended starting point
      ContinuationConfig s2 = cfg;
      s2.restart_sp = *prep_sp;
      s2.has_restart_sp = true;
      s2.irs = prep_sp->lab;
      return run_auto2000_single_stage(orig_ndim, npar_model, s2, cbs,
                                       captured_exc, codim2_eval_f,
                                       codim2_eval_j);
    }
  }

  return run_auto2000_single_stage(orig_ndim, npar_model, cfg, cbs,
                                   captured_exc, codim2_eval_f,
                                   codim2_eval_j);
}

struct NodeAutoUserData {
  const ad::NodeEvalContext *ctx = nullptr;
  std::vector<int> active_param_indices;  // mapped to par[0], par[1], ...
  std::vector<double> p_work;
  std::vector<double> dfdu_rm;
  std::vector<double> dfdp_rm;
  std::exception_ptr *captured_exc = nullptr;
};

inline int node_auto_func_cb(int ndim, const double *u, const int * /*icp*/,
                             const double *par, int ijac, double *f,
                             double *dfdu, double *dfdp, void *user_data) {
  auto *ud = static_cast<NodeAutoUserData *>(user_data);
  bool failed = false;
  try {
    const ad::NodeEvalContext &ctx = *ud->ctx;
    const size_t n_act = ud->active_param_indices.size();
    if (!ud->p_work.empty()) {
      std::memcpy(ud->p_work.data(), ctx.base_params.data(),
                  ud->p_work.size() * sizeof(double));
    }
    for (size_t m = 0; m < n_act; ++m) {
      const int pidx = ud->active_param_indices[m];
      if (pidx >= 0 && static_cast<size_t>(pidx) < ud->p_work.size()) {
        ud->p_work[static_cast<size_t>(pidx)] = par[m];
      }
    }
    const double *p_ptr = ud->p_work.empty() ? nullptr : ud->p_work.data();

    if (ijac >= 2 && dfdp != nullptr) {
      std::memset(dfdp, 0,
                  static_cast<size_t>(ndim) * static_cast<size_t>(NPARX) *
                      sizeof(double));
    }

    if (ijac == 0 || (dfdu == nullptr && dfdp == nullptr)) {
      ad::eval_single_node_f(ctx, u, p_ptr, f);
    } else if (ijac == 1 || dfdp == nullptr || n_act == 0u) {
      ad::eval_single_node_jac(ctx, u, p_ptr, nullptr, 0, f, ud->dfdu_rm.data(),
                               nullptr);
      if (dfdu != nullptr) {
        for (int i = 0; i < ndim; ++i) {
          for (int j = 0; j < ndim; ++j) {
            dfdu[i + j * ndim] =
                ud->dfdu_rm[static_cast<size_t>(i) * static_cast<size_t>(ndim) +
                            static_cast<size_t>(j)];
          }
        }
      }
    } else {
      // ijac == 2: compute f, dfdu, and dfdp for all active parameter slots
      ad::eval_single_node_jac(ctx, u, p_ptr, ud->active_param_indices.data(),
                               static_cast<int>(n_act), f, ud->dfdu_rm.data(),
                               ud->dfdp_rm.data());
      if (dfdu != nullptr) {
        for (int i = 0; i < ndim; ++i) {
          for (int j = 0; j < ndim; ++j) {
            dfdu[i + j * ndim] =
                ud->dfdu_rm[static_cast<size_t>(i) * static_cast<size_t>(ndim) +
                            static_cast<size_t>(j)];
          }
        }
      }
      if (dfdp != nullptr) {
        for (size_t m = 0; m < n_act; ++m) {
          for (int i = 0; i < ndim; ++i) {
            dfdp[i + static_cast<int>(m) * ndim] =
                ud->dfdp_rm[static_cast<size_t>(i) * n_act + m];
          }
        }
      }
    }
  } catch (...) {
    if (ud != nullptr && ud->captured_exc != nullptr) {
      *ud->captured_exc = std::current_exception();
    }
    failed = true;
  }
  if (failed) {
    auto2000_trap_abort(AUTO2000_ERR_CALLBACK,
                        "Exception in TVB node AUTO2000 func callback");
    return -1;
  }
  return 0;
}

using CustomFuncFn = tvb::ir::bifurcation::CustomFuncFn;
using CustomJacFn = tvb::ir::bifurcation::CustomJacFn;

struct CustomAutoUserData {
  CustomFuncFn func;
  CustomJacFn jac;
  std::exception_ptr *captured_exc = nullptr;
};

inline int custom_auto_func_cb(int ndim, const double *u, const int *icp,
                               const double *par, int ijac, double *f,
                               double *dfdu, double *dfdp, void *user_data) {
  auto *ud = static_cast<CustomAutoUserData *>(user_data);
  bool failed = false;
  try {
    if (ijac > 0 && ud->jac) {
      ud->jac(ndim, u, icp, par, ijac, f, dfdu, dfdp);
    } else {
      ud->func(ndim, u, par, f);
    }
  } catch (...) {
    if (ud != nullptr && ud->captured_exc != nullptr) {
      *ud->captured_exc = std::current_exception();
    }
    failed = true;
  }
  if (failed) {
    auto2000_trap_abort(AUTO2000_ERR_CALLBACK,
                        "Exception in custom AUTO2000 func callback");
    return -1;
  }
  return 0;
}

}  // namespace detail

// ===========================================================================
// Public AUTO2000 Continuation Entry Points
// ===========================================================================

/// @brief Run AUTO2000 continuation on a single-node model defined by @p ctx.
/// @param ctx Single-node evaluation context defining the ODE and parameter baseline.
/// @param cfg_in Continuation configuration, active parameters, and optional restart payload.
/// @return Continuation branch points, detected special points, and error status.
/// @throws std::invalid_argument Or `std::out_of_range` if `ctx` or `cfg_in` is invalid.
inline ContinuationResult run_auto2000_node(const ad::NodeEvalContext &ctx,
                                            const ContinuationConfig &cfg_in) {
  const int ndim = ctx.ndim();
  if (ndim <= 0) {
    throw std::invalid_argument("run_auto2000_node: ndim must be > 0");
  }

  ContinuationConfig cfg = cfg_in;
  const int max_pidx = static_cast<int>(ctx.base_params.size());
  for (int pidx : cfg.active_param_indices) {
    if (pidx < 0 || pidx >= max_pidx) {
      throw std::out_of_range(
          "run_auto2000_node: active_param_index " + std::to_string(pidx) +
          " out of range [0, " + std::to_string(max_pidx) + ")");
    }
  }
  if (cfg.active_param_indices.size() > 10u) {
    throw std::invalid_argument(
        "run_auto2000_node: at most 10 active parameters supported (par[10] is "
        "reserved for period T)");
  }
  for (size_t i = 0; i < cfg.icp.size(); ++i) {
    const int k = cfg.icp[i];
    if (k < 0 || k >= NPARX) {
      throw std::invalid_argument(
          "run_auto2000_node: icp[" + std::to_string(i) + "] = " +
          std::to_string(k) + " out of range [0, " + std::to_string(NPARX) +
          ")");
    }
    if (k < 10 && !cfg.active_param_indices.empty() &&
        static_cast<size_t>(k) >= cfg.active_param_indices.size()) {
      throw std::invalid_argument(
          "run_auto2000_node: icp[" + std::to_string(i) + "] = " +
          std::to_string(k) + " exceeds active_param_indices size (" +
          std::to_string(cfg.active_param_indices.size()) + ")");
    }
  }

  // Populate par0 from ctx.base_params for active parameter indices when irs == 0
  if (!cfg.has_restart_sp && cfg.irs == 0) {
    if (cfg.par0.size() < static_cast<size_t>(NPARX)) {
      cfg.par0.resize(static_cast<size_t>(NPARX), 0.0);
    }
    for (size_t m = 0; m < cfg.active_param_indices.size(); ++m) {
      cfg.par0[m] =
          ctx.base_params[static_cast<size_t>(cfg.active_param_indices[m])];
    }
  } else if (cfg.has_restart_sp) {
    // Ensure restart_sp.par has the current base value of the 2nd active
    // parameter when switching from a 1D branch (e.g., LP/HB) into 2D!
    if (cfg.restart_sp.par.size() < static_cast<size_t>(NPARX)) {
      cfg.restart_sp.par.resize(static_cast<size_t>(NPARX), 0.0);
    }
    const int ritp = cfg.restart_sp.itp;
    const bool is_1d_seed_into_2d =
        (cfg.active_param_indices.size() >= 2u) &&
        ((cfg.ips == 1 && std::abs(cfg.isw) == 2 && (ritp == 1 || ritp == 2 || ritp == 3)) ||
         (cfg.ips == 2 && (std::abs(cfg.isw) == 2 || cfg.isw == 1) &&
          (ritp == 4 || ritp == 5 || ritp == 6 || ritp == 7 || ritp == 8 ||
           ritp == 9 || ritp == -4 || ritp == -9)));
    if (is_1d_seed_into_2d) {
      cfg.restart_sp.par[1] =
          ctx.base_params[static_cast<size_t>(cfg.active_param_indices[1])];
    }
  }

  std::exception_ptr captured_exc;
  detail::NodeAutoUserData ud;
  ud.ctx = &ctx;
  ud.active_param_indices = cfg.active_param_indices;
  ud.p_work = ctx.base_params;
  ud.dfdu_rm.resize(static_cast<size_t>(ndim) * static_cast<size_t>(ndim), 0.0);
  ud.dfdp_rm.resize(
      static_cast<size_t>(ndim) *
          std::max<size_t>(1u, cfg.active_param_indices.size()),
      0.0);
  ud.captured_exc = &captured_exc;

  Auto2000Callbacks cbs{};
  cbs.func = &detail::node_auto_func_cb;
  cbs.user_data = &ud;

  const size_t node_p1_slot =
      (!cfg.icp.empty() && cfg.icp[0] >= 0 && cfg.icp[0] != 10 &&
       static_cast<size_t>(cfg.icp[0]) < cfg.active_param_indices.size())
          ? static_cast<size_t>(cfg.icp[0])
          : 0u;
  const size_t node_p2_slot =
      (cfg.icp.size() >= 2u && cfg.icp[1] >= 0 && cfg.icp[1] != 10 &&
       static_cast<size_t>(cfg.icp[1]) < cfg.active_param_indices.size())
          ? static_cast<size_t>(cfg.icp[1])
          : 1u;

  auto build_pw = [&](double p0, double p1) {
    std::vector<double> pw = ctx.base_params;
    if (node_p1_slot < cfg.active_param_indices.size()) {
      pw[static_cast<size_t>(cfg.active_param_indices[node_p1_slot])] = p0;
    }
    if (node_p2_slot < cfg.active_param_indices.size()) {
      pw[static_cast<size_t>(cfg.active_param_indices[node_p2_slot])] = p1;
    }
    return pw;
  };

  // Codim-2 helpers using exact single-node f and Dual<double> Jacobian
  detail::EvalFFn codim2_f = [&](const double *u, double p0, double p1,
                                 double *f_out) {
    std::vector<double> pw = build_pw(p0, p1);
    ad::eval_single_node_f(ctx, u, pw.empty() ? nullptr : pw.data(), f_out);
  };
  detail::EvalJFn codim2_j = [&](const double *u, double p0, double p1,
                                 double *J_rm) {
    std::vector<double> pw = build_pw(p0, p1);
    ad::eval_single_node_jac(ctx, u, pw.empty() ? nullptr : pw.data(), nullptr,
                             0, nullptr, J_rm, nullptr);
  };

  detail::Auto2000ReentrancyGuard reentrancy_guard;
  return detail::run_auto2000_impl(ndim, 11, cfg, cbs, captured_exc, codim2_f,
                                   codim2_j);
}

/// @brief Run AUTO2000 continuation on a user-supplied custom ODE callback @p func and optional @p jac.
/// @brief Run AUTO2000 continuation using user-supplied ODE right-hand side and optional Jacobian callbacks.
/// @param ndim Positive system state dimension.
/// @param func User right-hand side callback `f(ndim, u, par, f_out)`.
/// @param cfg_in Continuation configuration and initial parameters.
/// @param jac Optional analytic Jacobian callback; falls back to finite differences when null.
/// @return Continuation branch points, detected special points, and error status.
/// @throws std::invalid_argument If `ndim <= 0` or `func` is empty.
inline ContinuationResult run_auto2000_custom(
    int ndim, const CustomFuncFn &func,
    const ContinuationConfig &cfg_in,
    const CustomJacFn &jac = nullptr) {
  if (ndim <= 0) {
    throw std::invalid_argument("run_auto2000_custom: ndim must be > 0");
  }
  if (!func) {
    throw std::invalid_argument("run_auto2000_custom: func must be non-null");
  }

  ContinuationConfig cfg = cfg_in;
  cfg.use_analytic_jac = static_cast<bool>(jac) && cfg_in.use_analytic_jac;

  std::exception_ptr captured_exc;
  detail::CustomAutoUserData ud;
  ud.func = func;
  ud.jac = jac;
  ud.captured_exc = &captured_exc;

  Auto2000Callbacks cbs{};
  cbs.func = &detail::custom_auto_func_cb;
  cbs.user_data = &ud;

  const size_t custom_p1_slot =
      (!cfg.icp.empty() && cfg.icp[0] >= 0 && cfg.icp[0] < NPARX)
          ? static_cast<size_t>(cfg.icp[0])
          : 0u;
  const size_t custom_p2_slot =
      (cfg.icp.size() >= 2u && cfg.icp[1] != 10 && cfg.icp[1] >= 0 &&
       cfg.icp[1] < NPARX)
          ? static_cast<size_t>(cfg.icp[1])
          : 1u;

  // Codim-2 helpers using custom func (and central finite-diff Jacobian if jac
  // is not provided)
  detail::EvalFFn codim2_f = [&](const double *u, double p0, double p1,
                                 double *f_out) {
    std::array<double, NPARX> p{};
    if (cfg.has_restart_sp) {
      for (size_t i = 0;
           i < std::min<size_t>(cfg.restart_sp.par.size(),
                                static_cast<size_t>(NPARX));
           ++i) {
        p[i] = cfg.restart_sp.par[i];
      }
    }
    p[custom_p1_slot] = p0;
    p[custom_p2_slot] = p1;
    func(ndim, u, p.data(), f_out);
  };
  detail::EvalJFn codim2_j = [&](const double *u, double p0, double p1,
                                 double *J_rm) {
    const size_t N = static_cast<size_t>(ndim);
    std::vector<double> xp(u, u + N), xm(u, u + N), fp(N), fm(N);
    for (size_t j = 0; j < N; ++j) {
      const double h = 1e-6 * std::max(1.0, std::fabs(u[j]));
      xp[j] = u[j] + h;
      xm[j] = u[j] - h;
      codim2_f(xp.data(), p0, p1, fp.data());
      codim2_f(xm.data(), p0, p1, fm.data());
      const double inv2h = 0.5 / h;
      for (size_t i = 0; i < N; ++i) {
        J_rm[i * N + j] = (fp[i] - fm[i]) * inv2h;
      }
      xp[j] = u[j];
      xm[j] = u[j];
    }
  };

  detail::Auto2000ReentrancyGuard reentrancy_guard;
  return detail::run_auto2000_impl(ndim, 11, cfg, cbs, captured_exc, codim2_f,
                                   codim2_j);
}

/// @}
}  // namespace tvb::ir::bifurcation
